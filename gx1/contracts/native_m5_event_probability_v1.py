"""Observable event labels and evidence requirements. No fit, trading or clock authority."""

import numpy as np
from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as hit

UNKNOWN = -1
HORIZONS = tuple(range(5, 1441, 5))
ORDER = ("first_high", "first_low", "same_M5_unknown_intrabar")
ADVERSE = ("strictly_below", "straddles", "at_or_above")
BINARY = ("no", "yes")
COMPARABLE = (
    "fit_lower_ns",
    "fit_cutoff_ns",
    "fit_rows",
    "visit_axis_sha256",
    "target_sha256",
    "timeframes",
    "horizons",
    "epochs",
    "batch_rows",
    "updates",
    "seed",
    "objective_sha256",
    "optimizer_sha256",
    "stopping_rule_sha256",
    "tuning_budget_sha256",
    "compute_budget_sha256",
    "common_evaluation_sha256",
)


def need(ok, why):
    if not ok:
        raise ValueError("M5_EVENT_" + why)


def specification():
    return hit.source._seal(
        dict(
            schema="native_m5_event_probabilities_v1",
            horizon_minutes=list(HORIZONS),
            canonical_source=hit.source.contract(HORIZONS)["contract_sha256"],
            clock="manifest weekly closure only, no daily or holiday restoration",
            first_passage=hit._definition(HORIZONS),
            threshold_atr=hit.THRESHOLD,
            order=list(ORDER),
            order_mask="full known horizon, canonical first occurrences, same bar retained as distinct outcome",
            late=list(BINARY),
            late_mask="known bar in each half, first maximum or minimum after floor(h/2)",
            hazard=list(BINARY),
            hazard_mask="each side on declared open known prefixes through exact hit inclusive, censor on first unknown",
            adverse=list(ADVERSE),
            adverse_mask="full path, per side before first extreme, separate at first exact hit",
            adverse_probability_bounds="P(lower >= x) <= P(actual >= x) <= P(upper >= x) at x=0.5 issue ATR14",
            unknown=UNKNOWN,
            loss="conditional categorical log score and Brier on observed cells, report each head and lead separately; hazard log score summed per at-risk path",
            future_information_as_input=False,
            training_authorized=False,
            TEST_authorized=False,
        )
    )


def bounds(lower, upper, known, x=hit.THRESHOLD):
    """Class 1 deliberately leaves the unobservable interval unresolved."""
    need(
        np.isfinite(x)
        and x > 0
        and lower.shape == upper.shape == known.shape
        and known.dtype == np.bool_,
        "BOUND_AXES",
    )
    need(
        (
            np.isfinite(upper[known])
            & (upper[known] >= lower[known])
            & (lower[known] >= 0)
        ).all(),
        "ADVERSE_INTERVAL",
    )
    return np.where(
        known, np.where(upper < x, 0, np.where(lower >= x, 2, 1)), UNKNOWN
    ).astype(np.int8)


def classify(facts, opened):
    y = facts["target_atr"]
    known = facts["target_mask"][..., 1]
    peak = facts["first_peak_available_ns"]
    issue = facts["issue_ns"]
    need(
        y.shape == (len(issue), len(HORIZONS), 7)
        and peak.shape == (*known.shape, 2)
        and opened.shape == known.shape
        and opened.dtype == np.bool_,
        "AXES",
    )
    need(
        np.array_equal(
            facts["target_mask"][..., 1:],
            np.broadcast_to(known[..., None], y[..., 1:].shape),
        ),
        "COMMON_SUPPORT",
    )
    need(
        (facts["atr_asof_available_ns"][known.any(1)] <= issue[known.any(1)]).all(),
        "ASOF_ATR",
    )
    k = np.arange(1, len(HORIZONS) + 1) // 2
    before = np.maximum(k - 1, 0)
    obs = facts["observed_bars"]
    split = issue[:, None] + k * hit.TICK_NS
    mature = (
        known
        & (k > 0)
        & known[:, before]
        & (obs[:, before] > 0)
        & (obs > obs[:, before])
    )
    need(
        (
            (peak[known] > np.broadcast_to(issue[:, None], known.shape)[known, None])
            & (peak[known] <= facts["endpoint_ns"][known, None])
        ).all(),
        "EXTREME_CLOCK",
    )
    order = np.where(
        known,
        np.where(
            peak[..., 0] < peak[..., 1], 0, np.where(peak[..., 0] > peak[..., 1], 1, 2)
        ),
        UNKNOWN,
    ).astype(np.int8)
    ledger = hit.derive_prefix_ledger_arrays(
        facts, horizon_minutes=HORIZONS, declared_open=opened
    )
    result = {"order": order}
    lead = np.arange(1, len(HORIZONS) + 1)
    for i, side in enumerate(("up", "down")):
        c = 1 + 3 * i
        result["late_" + side] = np.where(mature, peak[..., i] > split, UNKNOWN).astype(
            np.int8
        )
        result["adverse_" + side] = bounds(y[..., c + 1], y[..., c + 2], known)
        event = ledger["event_lead"][:, i]
        risk = opened & (lead <= ledger["risk_end_lead"][:, i, None])
        need(not (risk & ~known).any(), "UNOBSERVED_EXPOSURE")
        hazard = np.where(risk, lead == event[:, None], UNKNOWN).astype(np.int8)
        need(
            np.array_equal((hazard == 1).sum(1), (event > 0).astype(int)), "HIT_IN_RISK"
        )
        result["hazard_" + side] = hazard
        mark = ledger["risk_mark_atr"][:, i]
        result["at_hit_" + side] = bounds(mark[:, 0], mark[:, 1], event > 0)
    return result, ledger


def conditional_scores(labels, probabilities):
    """Proper scores for the observed outcome classes only. Last axis holds classes."""
    p = np.asarray(probabilities, dtype=np.float64)
    need(
        p.shape[:-1] == labels.shape
        and p.shape[-1] in (2, 3)
        and np.issubdtype(labels.dtype, np.integer)
        and ((labels >= UNKNOWN) & (labels < p.shape[-1])).all(),
        "CLASS_DOMAIN",
    )
    need(
        np.isfinite(p).all()
        and (p >= 0).all()
        and (p <= 1).all()
        and np.allclose(p.sum(-1), 1, rtol=0, atol=1e-7),
        "PROBABILITIES",
    )
    use = labels != UNKNOWN
    actual = labels[use]
    forecast = p[use]
    log = np.zeros(labels.shape, float)
    brier = np.zeros_like(log)
    with np.errstate(divide="ignore"):
        log[use] = -np.log(forecast[np.arange(len(actual)), actual])
    brier[use] = ((forecast - np.eye(p.shape[-1])[actual]) ** 2).sum(1)
    return use, log, brier


def comparison(a, b):
    """Only affirmative equality on every declared identity can support an architecture claim."""

    def valid(k, v):
        if k.endswith("_sha256"):
            return (
                type(v) is str
                and len(v) == 64
                and all(c in "0123456789abcdef" for c in v)
            )
        if k == "timeframes":
            return v == ["M5", "M15", "H1", "H4", "D1"]
        if k == "horizons":
            return v == list(HORIZONS)
        return type(v) is int and v > 0

    missing = [k for k in COMPARABLE if any(not valid(k, x.get(k)) for x in (a, b))]
    mismatch = [k for k in COMPARABLE if k not in missing and a[k] != b[k]]
    for x in (a, b):
        if "fit_lower_ns" not in missing and "fit_cutoff_ns" not in missing:
            need(
                x["fit_lower_ns"] < x["fit_cutoff_ns"] <= hit.TEST_START_NS,
                "PRETEST_ONLY",
            )
    return dict(eligible=not (missing or mismatch), missing=missing, different=mismatch)


def require_matched_training(a, b):
    status = comparison(a, b)
    need(status["eligible"], "UNMATCHED_TRAINING_OR_BUDGET")
    return status


def net_gate(candidate, flat, hold, long):
    numbers = np.asarray([candidate, flat, hold, long], dtype=float)
    need(np.isfinite(numbers).all() and flat == 0, "NET_COMPARATORS")
    deltas = dict(
        zip(("FLAT", "HOLD", "LONG"), (numbers[0] - numbers[1:]).tolist(), strict=True)
    )
    return dict(net=float(candidate), increment=deltas, passes=min(deltas.values()) > 0)
