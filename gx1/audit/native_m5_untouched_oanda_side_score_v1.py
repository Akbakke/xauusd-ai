"""Score a frozen native whole-bar SIDE month against the two frozen references."""

import numpy as np

from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import TIMEFRAMES, binary_summary, digest
from gx1.audit.native_m5_price_fact_whole_h1_bar_readout_v1 import _earliest_certified_by_bar
from gx1.audit.native_m5_price_fact_whole_h1_persistence_v1 import STATE_ORDER, STRUCTURAL_UNAVAILABLE
from gx1.contracts.market_state_native_m5_targets_v1 import TICK_NS, fully_future_state_contract
from gx1.contracts.native_future_state_provider_hlc_v1 import TRAIN_UPPER_NS


SCHEMA = "gx1_native_m5_untouched_oanda_whole_bar_side_score_v1"

# The frozen year-contrast arm also fit 2025. The following six months were used for DEV.
# These bounds only reject overlap. They never admit a source or unseal TEST.
REUSED_DEV_END_NS = int(np.datetime64("2026-07-01", "ns").astype(np.int64))


def _need(ok, reason):
    if not ok:
        raise ValueError("UNTOUCHED_OANDA_SIDE_" + reason)


def validate_study_start(start_ns):
    _need(start_ns >= TRAIN_UPPER_NS, "CANDIDATE_FIT")
    _need(start_ns >= REUSED_DEV_END_NS, "REUSED_DEV")


def _validate_calendar(start_ns, end_ns, maturity_cutoff_ns):
    _need(all(type(value) is int and 0 < value <= np.iinfo(np.int64).max
              and value % TICK_NS == 0 for value in (start_ns, end_ns, maturity_cutoff_ns))
          and start_ns < end_ns <= maturity_cutoff_ns, "CALENDAR")
    start = np.datetime64(start_ns, "ns").astype("datetime64[M]")
    _need(start.astype("datetime64[ns]").astype(np.int64) == start_ns
          and (start + 1).astype("datetime64[ns]").astype(np.int64) == end_ns, "ONE_UTC_MONTH")
    validate_study_start(start_ns)


def _array(packet, key, dtype, shape):
    value = packet[key]
    _need(isinstance(value, np.ndarray) and value.dtype == dtype and value.shape == shape, "ARRAY:" + key)
    return value


def _logit(p):
    return np.log(p) - np.log1p(-p)


def validate_past_state(issue, states, available):
    shape = (len(issue), len(TIMEFRAMES))
    _need(isinstance(states, np.ndarray) and states.dtype == np.int8 and states.shape == shape
          and isinstance(available, np.ndarray) and available.dtype == np.int64 and available.shape == shape
          and np.all((states >= 0) & (states < len(STATE_ORDER))), "PAST_STATE_LAYOUT")
    observed = states != STRUCTURAL_UNAVAILABLE
    _need(np.all((available > 0) == observed) and np.all(available <= issue[:, None]),
          "CAUSAL_FORECAST_INPUTS")


def score_month(issued, fits, *, start_ns, end_ns, maturity_cutoff_ns, load_outcomes):
    """Score held logits after freezing all three arms on the same issuance axis.

    The caller verifies the sealed forecast, matched source, pre-score fits and
    authenticated month before invoking this function. The deferred loader
    verifies physical TEST exclusion and the DEV observation certificates,
    then returns the canonical A/C/S masks and matching target arrays.
    """
    _validate_calendar(start_ns, end_ns, maturity_cutoff_ns)

    issue = issued["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and issue.size > 0 and start_ns <= issue[0] <= issue[-1] < end_ns
          and np.all(np.diff(issue) > 0) and np.all(issue % TICK_NS == 0), "ISSUE_AXIS")
    source = _array(issued, "source_rows", np.int64, issue.shape)
    _need(np.all(source >= 0) and np.all(np.diff(source) > 0), "SOURCE_AXIS")
    shape = (len(issue), len(TIMEFRAMES))
    logits = _array(issued, "side_logits", np.float32, shape)
    states = _array(issued, "past_state", np.int8, shape)
    available = _array(issued, "past_state_available_ns", np.int64, shape)
    _need(np.isfinite(logits).all(), "FINITE_SIDE_LOGITS")
    validate_past_state(issue, states, available)
    fit_end = fits["FIT_exclusive_cutoff_ns"]
    _need(type(fit_end) is int and 0 < fit_end <= start_ns
          and set(fits["table"]) == set(TIMEFRAMES), "FROZEN_FITS")

    # Freeze the exact candidate and reference bytes before outcomes can be read.
    issue, source, logits = issue.copy(), source.copy(), logits.copy()
    priors, persistence = {}, {}
    for col, tf in enumerate(TIMEFRAMES):
        cell = fits["table"][tf]
        prior = cell["P_UP"]
        rates = cell["state_rates"]
        _need(type(prior) is float and 0 < prior < 1 and set(rates) == set(STATE_ORDER),
              "FROZEN_PRIOR:" + tf)
        p = np.array([rates[state]["P_UP"] for state in STATE_ORDER], dtype=np.float64)
        _need(np.all((p > 0) & (p < 1)), "FROZEN_PERSISTENCE:" + tf)
        priors[tf] = prior
        persistence[tf] = _logit(p[states[:, col]])

    outcomes = load_outcomes()
    _need(np.array_equal(_array(outcomes, "issue_ns", np.int64, issue.shape), issue)
          and np.array_equal(_array(outcomes, "source_rows", np.int64, source.shape), source), "OUTCOME_JOIN")
    starts = _array(outcomes, "target_start_ns", np.int64, shape)
    valid = _array(outcomes, "validity_ns", np.int64, shape)
    active = _array(outcomes, "activity", np.bool_, shape)
    up = _array(outcomes, "side_up", np.bool_, shape)
    a, c, side = (_array(outcomes, key, np.bool_, shape) for key in ("A", "C", "S"))
    _need(not np.any((c & ~(a & active)) | (side & ~c) | (up & ~side)), "CERTIFIED_MASKS")
    _need(not np.any(a & ((starts < issue[:, None]) | (valid <= starts)
                          | (valid >= maturity_cutoff_ns))), "OUTCOME_MATURITY")

    clock = fully_future_state_contract()
    _need(clock["timeframes"] == list(TIMEFRAMES), "NATIVE_TIMEFRAMES")
    by_tf = {}
    for col, tf in enumerate(TIMEFRAMES):
        # Unobserved cells can have sentinel timestamps. Check every known bar, including quiet ones.
        observed = a[:, col]
        bar = starts[observed, col]
        duration = clock["tf_duration_ns"][tf]
        origin = clock["tf_origin_ns"][tf]
        _need(np.all((bar - origin) % duration == 0)
              and np.all(valid[observed, col] - bar == duration), "NATIVE_BAR_CLOCK:" + tf)
        known = side[:, col]
        # A real month may have no certified side in a sparsely supported TF.
        if known.any():
            chosen, bars, _ = _earliest_certified_by_bar(issue, starts[:, col], up[:, col], known)
        else:
            chosen = bars = np.empty(0, dtype=np.int64)
        prior = priors[tf]
        arms = {"candidate": logits[chosen, col],
                "prior": np.full(len(chosen), _logit(prior), dtype=np.float64),
                "causal_persistence": persistence[tf][chosen]}
        by_tf[tf] = {
            "physical_target_bars": len(bars),
            "certified_issues": int(known.sum()),
            "quiet_issues": int((a[:, col] & ~active[:, col]).sum()),
            "activity_unknown_issues": int((~a[:, col]).sum()),
            "active_observation_unknown_issues": int((a[:, col] & active[:, col] & ~c[:, col]).sum()),
            "active_side_unknown_issues": int((c[:, col] & ~known).sum()),
            "matched_axes": {"issue_ns_sha256": digest(issue[chosen]),
                             "source_rows_sha256": digest(source[chosen]),
                             "target_start_ns_sha256": digest(bars)},
            "scores": {name: binary_summary(values, up[chosen, col], train_positive_prior=prior)
                       for name, values in arms.items()},
        }
    return {"schema_version": SCHEMA, "issue_count": len(issue),
            "interval_ns": [start_ns, end_ns], "maturity_cutoff_ns": maturity_cutoff_ns,
            "per_TF": by_tf}


def score_archive(forecast, *, expected_ref, fits, start_ns, end_ns, maturity_cutoff_ns, load_outcomes):
    """Open a separately registered forecast and verify its bytes before loading labels."""
    from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected

    _need(forecast["arrays"] == expected_ref, "INDEPENDENT_FORECAST_REFERENCE")
    _validate_calendar(start_ns, end_ns, maturity_cutoff_ns)
    keys = ("issue_ns", "source_rows", "side_logits", "past_state", "past_state_available_ns")
    issued = decode_selected(expected_ref, forecast["array_headers"], keys)
    return score_month(issued, fits, start_ns=start_ns, end_ns=end_ns,
                       maturity_cutoff_ns=maturity_cutoff_ns, load_outcomes=load_outcomes)
