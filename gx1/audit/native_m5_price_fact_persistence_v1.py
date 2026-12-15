"""Frozen directional persistence for the selected native M5 price leads."""

from hashlib import sha256

import numpy as np

from gx1.audit import native_m5_price_fact_order_scores_v1 as scores
from gx1.contracts import market_state_native_m5_targets_v1 as native
from gx1.contracts import native_m5_price_fact_targets_v1 as targets
from gx1.contracts.market_state_five_endpoint_contract_v1 import LEAD_MINUTES
from gx1.contracts.native_m5_price_fact_frozen_eval_v1 import TRAIN_UPPER_NS


SCHEMA = "gx1_native_m5_price_fact_persistence_v1"
RECIPE = "exact_backward_close_sign_one_TRAIN_prior_pseudocount_UNKNOWN_uses_TRAIN_prior"
STATE_ORDER = ("DOWN", "EXACT_ZERO", "UP", "UNKNOWN")
DOWN, EXACT_ZERO, UP, UNKNOWN = range(len(STATE_ORDER))
LEAD_COLUMNS = tuple(targets.PRICE_FACT_HORIZONS.index(lead) for lead in LEAD_MINUTES)
PROJECTED_KEYS = (*scores.AXES, "issue_close_price", "backward_side")
FIT_AXIS_KEYS = ("rows", "fit_cutoff_ns", *(key + "_sha256" for key in scores.AXES))
MATRIX_SHAPE = (len(LEAD_MINUTES), len(STATE_ORDER))


def _issue_axis(issue):
    scores.need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
                and len(issue) > 0 and np.all(issue > 0) and np.all(issue % native.TICK_NS == 0)
                and np.all(np.diff(issue) > 0), "PERSISTENCE_ISSUE_AXIS")


def project_backward_states(close_ns, source_rows, close_price, issue_ns, *, source_upper_ns):
    """Join exactly observed closes at issue and issue minus lead on an admitted source axis."""
    _issue_axis(issue_ns)
    scores.need(type(source_upper_ns) is int and source_upper_ns % native.TICK_NS == 0
                and issue_ns[-1] < source_upper_ns, "PERSISTENCE_SOURCE_CUTOFF")
    scores.need(isinstance(close_ns, np.ndarray) and close_ns.dtype == np.int64 and close_ns.ndim == 1
                and isinstance(source_rows, np.ndarray) and source_rows.dtype == np.int64
                and isinstance(close_price, np.ndarray) and close_price.dtype == np.float64
                and close_ns.shape == source_rows.shape == close_price.shape, "PERSISTENCE_SOURCE_HEADERS")
    stop = int(np.searchsorted(close_ns, issue_ns[-1], side="right"))
    clock, source, price = close_ns[:stop], source_rows[:stop], close_price[:stop]
    _issue_axis(clock)
    scores.need(np.all(source >= 0) and np.all(np.diff(source) > 0), "PERSISTENCE_SOURCE_PREFIX_AXES")

    at = np.searchsorted(clock, issue_ns)
    scores.need(np.all(at < stop) and np.array_equal(clock[at], issue_ns), "PERSISTENCE_EXACT_ISSUE")
    close = price[at]
    scores.need(np.isfinite(close).all() and np.all(close > 0), "PERSISTENCE_ISSUE_CLOSE")
    state = np.full((len(issue_ns), len(LEAD_MINUTES)), UNKNOWN, dtype=np.int8)
    for j, lead in enumerate(LEAD_MINUTES):
        earlier = issue_ns - lead * 60_000_000_000
        index = np.searchsorted(clock, earlier)
        exact = clock[index] == earlier
        past = price[index[exact]]
        scores.need(np.isfinite(past).all() and np.all(past > 0), "PERSISTENCE_BACKWARD_CLOSE")
        current = close[exact]
        state[exact, j] = np.where(current < past, DOWN, np.where(current == past, EXACT_ZERO, UP))
    return {key: native._owned(value) for key, value in zip(
        PROJECTED_KEYS, (issue_ns, source[at], close, state), strict=True,
    )}


def _projected_rows(projected):
    scores.need(type(projected) is dict and set(projected) == set(PROJECTED_KEYS), "PERSISTENCE_PROJECTION_KEYS")
    issue, source, close, state = (projected[key] for key in PROJECTED_KEYS)
    _issue_axis(issue)
    scores.need(isinstance(source, np.ndarray) and source.dtype == np.int64 and source.shape == issue.shape
                and np.all(source >= 0) and np.all(np.diff(source) > 0)
                and isinstance(close, np.ndarray) and close.dtype == np.float64 and close.shape == issue.shape
                and np.isfinite(close).all() and np.all(close > 0)
                and isinstance(state, np.ndarray) and state.dtype == np.int8
                and state.shape == (len(issue), len(LEAD_MINUTES))
                and np.all((state >= DOWN) & (state <= UNKNOWN)), "PERSISTENCE_PROJECTION_AXES")
    return len(issue)


def _train_reference(stats):
    targets._sealed(stats, "PERSISTENCE_TRAIN_STATS_SEAL")
    scores.need(stats["schema_version"] == targets.PRICE_FACT_SCHEMA + "_FIT_statistics"
                and type(stats["rows"]) is int and stats["rows"] > 0
                and stats["fit_cutoff_ns"] == TRAIN_UPPER_NS
                and type(stats.get("TEST_rows")) is int and stats["TEST_rows"] == 0
                and stats.get("SCORE_statistics") is False, "PERSISTENCE_TRAIN_STATISTICS")
    classes = np.asarray(stats["class_counts_down_zero_up"])
    prior = np.asarray(stats["prior_probability_float64"][scores.UP], dtype=np.float64)
    width = len(targets.PRICE_FACT_HORIZONS)
    scores.need(classes.dtype.kind in "iu" and classes.shape == (width, len(targets.PRICE_FACT_CLASS_ORDER))
                and np.all((classes >= 0) & (classes <= stats["rows"]))
                and np.all(classes.sum(axis=1) <= stats["rows"]) and prior.shape == (width,),
                "PERSISTENCE_TRAIN_SUPPORT")
    selected = classes[list(LEAD_COLUMNS)]
    expected = (selected[:, UP] + 1) / (selected[:, DOWN] + selected[:, UP] + 2)
    prior = prior[list(LEAD_COLUMNS)]
    scores.need(np.array_equal(prior, expected) and np.all((prior > 0) & (prior < 1)),
                "PERSISTENCE_EXACT_TRAIN_SIDE_PRIOR")
    return selected, prior


def _probabilities(known, up, prior):
    result = (up + prior[:, None]) / (known + 1)
    result[:, UNKNOWN] = prior
    return result


def fit_price_persistence(projected, truth, fit_statistics):
    """Fit on the mature original TRAIN axis after caller authentication of its truth payload."""
    classes, prior = _train_reference(fit_statistics)
    rows = _projected_rows(projected)
    scores.need(rows == targets._headers(truth) == fit_statistics["rows"]
                and all(np.array_equal(projected[key], truth[key]) for key in PROJECTED_KEYS[:-1])
                and all(sha256(truth[key].tobytes()).hexdigest() == fit_statistics[key + "_sha256"]
                        for key in scores.AXES), "PERSISTENCE_EXACT_TRAIN_AXIS")

    known = np.zeros(MATRIX_SHAPE, dtype=np.int64)
    up = np.zeros_like(known)
    zero = np.zeros(len(LEAD_MINUTES), dtype=np.int64)
    chunk_rows = targets.PRICE_FACT_MAX_CHUNK_ROWS
    for left in range(0, rows, chunk_rows):
        take = slice(left, left + chunk_rows)
        facts = targets.require_price_fact_truth(scores._slice_truth(truth, take), fold_upper_ns=TRAIN_UPPER_NS)
        net = facts["net_change_bps"][:, LEAD_COLUMNS]
        observed = facts["net_price_known"][:, LEAD_COLUMNS]
        zero += (observed & (net == 0)).sum(axis=0)
        for j, state in enumerate(projected["backward_side"][take].T):
            nonzero = observed[:, j] & (net[:, j] != 0)
            known[j] += np.bincount(state[nonzero], minlength=len(STATE_ORDER))
            up[j] += np.bincount(state[nonzero & (net[:, j] > 0)], minlength=len(STATE_ORDER))
    nonzero_count, up_count = known.sum(axis=1), up.sum(axis=1)
    scores.need(np.array_equal(np.column_stack((nonzero_count - up_count, zero, up_count)), classes)
                and np.array_equal((up_count + 1) / (nonzero_count + 2), prior), "PERSISTENCE_MATCHED_TRAIN_CLASSES")

    return targets._seal({
        "schema": SCHEMA,
        "recipe": RECIPE,
        "lead_minutes": list(LEAD_MINUTES),
        "state_order": list(STATE_ORDER),
        "fit_statistics_sha256": fit_statistics["contract_sha256"],
        **{key: fit_statistics[key] for key in FIT_AXIS_KEYS},
        "known_nonzero_counts": known.tolist(),
        "up_counts": up.tolist(),
        "prior_probability_float64": prior.tolist(),
        "probability_up_given_nonzero_float64": _probabilities(known, up, prior).tolist(),
    })


def predict_price_persistence(frozen, projected, original, fit_statistics):
    """Replace only the five conditional-UP logits, with neither truth nor refit."""
    classes, prior = _train_reference(fit_statistics)
    targets._sealed(frozen, "PERSISTENCE_FROZEN_SEAL")
    scores.need(frozen["schema"] == SCHEMA and frozen["recipe"] == RECIPE
                and frozen["lead_minutes"] == list(LEAD_MINUTES) and frozen["state_order"] == list(STATE_ORDER)
                and frozen["fit_statistics_sha256"] == fit_statistics["contract_sha256"]
                and all(frozen[key] == fit_statistics[key] for key in FIT_AXIS_KEYS)
                and np.array_equal(frozen["prior_probability_float64"], prior), "PERSISTENCE_FROZEN_IDENTITY")
    known, up = (np.asarray(frozen[key]) for key in ("known_nonzero_counts", "up_counts"))
    scores.need(known.shape == up.shape == MATRIX_SHAPE and known.dtype.kind in "iu" and up.dtype.kind in "iu"
                and np.all((known >= 0) & (known <= fit_statistics["rows"]))
                and np.all((up >= 0) & (up <= known)) and np.array_equal(up.sum(axis=1), classes[:, UP])
                and np.array_equal(known.sum(axis=1), classes[:, DOWN] + classes[:, UP]),
                "PERSISTENCE_FROZEN_STATE_COUNTS")
    probability = np.asarray(frozen["probability_up_given_nonzero_float64"], dtype=np.float64)
    scores.need(np.array_equal(probability, _probabilities(known, up, prior))
                and np.all((probability > 0) & (probability < 1)), "PERSISTENCE_FROZEN_STATE_RATES")

    rows = _projected_rows(projected)
    scores.need(all(isinstance(original[key], np.ndarray) and original[key].dtype == np.int64
                    and np.array_equal(original[key], projected[key]) for key in scores.AXES),
                "PERSISTENCE_EXACT_ORIGINAL_AXES")
    scores._price_logits(original, (rows, len(targets.PRICE_FACT_HORIZONS)))
    selected = probability[np.arange(len(LEAD_MINUTES)), projected["backward_side"]]
    up_logit = original[scores.UP].copy()
    up_logit[:, LEAD_COLUMNS] = (np.log(selected) - np.log1p(-selected)).astype(np.float32)
    return {**original, scores.UP: up_logit}
