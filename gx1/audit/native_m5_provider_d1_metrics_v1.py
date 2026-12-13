"""Provider-D1 probability references and matched issue/bar-weighted scores."""

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score

from gx1.audit import native_m5_h1_dynamic_linear_v1 as native_metrics


HEADS = ("activity", "side")
ARMS = ("prior", "persistence", "candidate")
REFERENCES = ARMS[:2]
STATES = native_metrics._PERSISTENCE_STATES
STRENGTH = native_metrics._PERSISTENCE_PRIOR_STRENGTH
SIDE_METRICS = {"NLL": -1, "Brier": -1, "positive_AP": 1, "negative_AP": 1, "positive_AUC": 1}
YEARS = ("2023", "2024", "2025")
MONTHS = tuple(f"2026-{month:02d}" for month in range(1, 6))


def _require(ok, key):
    if not ok:
        raise ValueError("PROVIDER_D1_METRICS_" + key)


def bar_weights(target_start_ns, mask):
    """Give each distinct eligible provider bar unit mass without combining labels."""
    starts = target_start_ns
    _require(isinstance(starts, np.ndarray) and starts.ndim == 1 and starts.dtype == np.int64
             and isinstance(mask, np.ndarray) and mask.shape == starts.shape and mask.dtype == np.bool_
             and np.all(starts[mask] >= 0), "BAR_WEIGHT_AXES")
    bar, inverse, counts = np.unique(starts[mask], return_inverse=True, return_counts=True)
    weights = np.zeros(len(starts), dtype=np.float64)
    weights[mask] = 1.0 / counts[inverse]
    _require(np.allclose(np.bincount(inverse, weights=weights[mask]), np.ones(len(bar)),
                         rtol=1e-12, atol=1e-12), "UNIT_WEIGHT_PER_PROVIDER_BAR")
    return weights


def _truth_arrays(truth):
    starts = truth["target_start_ns"]
    keys = ("mature", "activity_known", "activity", "side_known", "side_up")
    _require(isinstance(starts, np.ndarray) and starts.ndim == 1 and starts.dtype == np.int64
             and all(isinstance(truth[key], np.ndarray) and truth[key].shape == starts.shape
                     and truth[key].dtype == np.bool_ for key in keys), "EXACT_PROVIDER_TRUTH_AXES")
    mature, activity_known, activity, side_known, up = (truth[k] for k in keys)
    _require(np.all(starts[mature] >= 0) and not np.any(activity_known & ~mature)
             and not np.any(activity & ~activity_known)
             and not np.any(side_known & ~(activity_known & activity)) and not np.any(up & ~side_known),
             "CANONICAL_PROVIDER_OBSERVABILITY")
    return starts, mature, activity_known, activity, side_known, up


def _current_states(current, rows):
    _require(isinstance(current, np.ndarray) and current.shape == (rows,) and current.dtype.kind in "iu"
             and np.all((current >= 0) & (current < len(STATES))), "EXACT_CURRENT_D1_STATE")
    return current.astype(np.intp, copy=False)


def _weighted_reference(states, known, y, weights):
    known_at = states[known]
    positive = y[known]
    mass = weights[known]
    _require(positive.any() and (~positive).any(), "BOTH_KNOWN_PREFIX_CLASSES")
    known_mass = np.bincount(known_at, weights=mass, minlength=len(STATES))
    positive_mass = np.bincount(known_at[positive], weights=mass[positive], minlength=len(STATES))
    issue_counts = np.bincount(known_at, minlength=len(STATES))
    issue_positive = np.bincount(known_at[positive], minlength=len(STATES))
    prior = float(positive_mass.sum() / known_mass.sum())
    probabilities = (positive_mass + STRENGTH * prior) / (known_mass + STRENGTH)
    probabilities[STATES.index("UNKNOWN")] = prior
    return {"prior_probability": prior, "known_issue_rows": int(known.sum()),
            "positive_issue_rows": int(positive.sum()), "known_equivalent_bars": float(known_mass.sum()),
            "positive_equivalent_bars": float(positive_mass.sum()),
            "persistence": {
                label: {"known_equivalent_bars": float(n), "positive_equivalent_bars": float(k),
                        "known_issue_rows": int(n_row), "positive_issue_rows": int(k_row),
                        "positive_probability": float(p)}
                for label, n, k, n_row, k_row, p in
                zip(STATES, known_mass, positive_mass, issue_counts, issue_positive, probabilities)
            }}


def fit_references(current, truth):
    """Return fit-only references, row labels, and independent per-head weights."""
    starts, _, activity_known, activity, side_known, up = _truth_arrays(truth)
    states = _current_states(current, len(starts))
    labels = np.column_stack((activity, up))
    weights = np.column_stack((bar_weights(starts, activity_known), bar_weights(starts, side_known)))
    ref = {head: _weighted_reference(states, known, labels[:, i], weights[:, i])
           for i, (head, known) in enumerate(zip(HEADS, (activity_known, side_known)))}
    return {"weighting": "equal_provider_bar_per_known_head", "prior_strength_equivalent_bars": STRENGTH,
            "state_axis": list(STATES), **ref}, labels, weights


def reference_logits(current, reference):
    """Return F64 prior and own-state persistence logits, in activity/side order."""
    states = _current_states(current, len(current))
    _require(reference["weighting"] == "equal_provider_bar_per_known_head"
             and reference["prior_strength_equivalent_bars"] == STRENGTH
             and reference["state_axis"] == list(STATES), "EXACT_BAR_REFERENCE_LAW")
    prior_logits = np.empty((len(states), len(HEADS)), dtype=np.float64)
    persistence_logits = np.empty_like(prior_logits)
    for j, head in enumerate(HEADS):
        ref = reference[head]
        prior = ref["prior_probability"]
        transitions = ref["persistence"]
        _require(0.0 < prior < 1.0 and set(transitions) == set(STATES), "VALID_HEAD_PRIOR:" + head)
        total = sum(ref["persistence"][label]["known_equivalent_bars"] for label in STATES)
        positives = sum(ref["persistence"][label]["positive_equivalent_bars"] for label in STATES)
        _require(np.isclose(total, ref["known_equivalent_bars"], rtol=1e-12, atol=1e-12)
                 and np.isclose(positives, ref["positive_equivalent_bars"], rtol=1e-12, atol=1e-12)
                 and np.isclose(positives, prior * total, rtol=1e-12, atol=1e-12), "FROZEN_PRIOR_MASS:" + head)
        per_state = []
        for state in STATES:
            item = transitions[state]
            n, k, p = (item[key] for key in ("known_equivalent_bars", "positive_equivalent_bars", "positive_probability"))
            expected = prior if state == "UNKNOWN" else (k + STRENGTH * prior) / (n + STRENGTH)
            _require(0 <= k <= n and 0 < p < 1 and p == expected, "EXACT_FROZEN_PERSISTENCE:" + state)
            per_state.append(p)
        prior_logits[:, j] = logit(prior)
        persistence_logits[:, j] = logit(np.asarray(per_state))[states]
    return prior_logits, persistence_logits


def _known_bar_summary(starts, known, positive):
    bar, inverse, counts = np.unique(starts[known], return_inverse=True, return_counts=True)
    up = np.bincount(inverse[positive[known]], minlength=len(bar))
    mixed = (up > 0) & (up < counts)
    return {"known_issue_rows": int(known.sum()), "known_provider_bars": len(bar),
            "positive_issue_rows": int(np.count_nonzero(known & positive)),
            "negative_issue_rows": int(np.count_nonzero(known & ~positive)),
            "provider_bars_with_positive_label": int(np.count_nonzero(up > 0)),
            "provider_bars_with_negative_label": int(np.count_nonzero(counts > up)),
            "provider_bars_with_discordant_known_labels": int(mixed.sum()),
            "issue_rows_on_provider_bars_with_discordant_known_labels": int(counts[mixed].sum())}


def _proper(loss, error, weights):
    mass = float(weights.sum())
    if mass == 0.0:
        return {"NLL": None, "Brier": None, "NLL_sum": None, "Brier_sum": None, "weight": mass}
    nll, brier = float(np.dot(weights, loss)), float(np.dot(weights, error))
    _require(np.isfinite([nll, brier]).all(), "FINITE_PROPER_SCORE")
    return {"NLL": nll / mass, "Brier": brier / mass, "NLL_sum": nll, "Brier_sum": brier, "weight": mass}


def _binary(z, y, weight, known):
    logits, truth, mass = z[known], y[known], weight[known]
    loss = np.logaddexp(0.0, np.where(truth, -logits, logits))
    brier = (expit(logits) - truth) ** 2
    # With only one observed class, a perfect AP is not identification of ranking.
    both = truth.any() and (~truth).any()
    return {**_proper(loss, brier, mass), "known": len(truth),
            "positive": int(truth.sum()), "negative": len(truth) - int(truth.sum()),
            "positive_AP": float(average_precision_score(truth, logits, sample_weight=mass)) if both else None,
            "negative_AP": float(average_precision_score(~truth, -logits, sample_weight=mass)) if both else None,
            "positive_AUC": float(roc_auc_score(truth, logits, sample_weight=mass)) if both else None}


def _joint(logits, quiet, side_known, up, weight):
    resolved = quiet | side_known
    if not resolved.any():
        return None
    act, side = logits[resolved].T
    log_active = -np.logaddexp(0.0, -act)
    log_proba = np.column_stack((-np.logaddexp(0.0, act),
                                 log_active - np.logaddexp(0.0, side),
                                 log_active - np.logaddexp(0.0, -side)))
    y = np.where(quiet[resolved], 0, np.where(up[resolved], 2, 1))
    loss = -log_proba[np.arange(len(y)), y]
    brier = np.square(np.exp(log_proba) - np.eye(3)[y]).sum(axis=1)
    return {**_proper(loss, brier, weight[resolved]), "known": len(y),
            "class_order": ["QUIET", "DOWN", "UP"], "class_counts": np.bincount(y, minlength=3).tolist()}


def _gain(left, right, orientations):
    return {key: sign * (left[key] - right[key]) if left[key] is not None and right[key] is not None else None
            for key, sign in orientations.items()}


def _score_weighting(predictions, activity_known, active, side_known, up, weights):
    activity_weight, side_weight, joint_weight = weights
    quiet = activity_known & ~active
    arms = {
        arm: {"activity": _binary(logits[:, 0], active, activity_weight, activity_known),
              "side": _binary(logits[:, 1], up, side_weight, side_known),
              "joint": _joint(logits, quiet, side_known, up, joint_weight)}
        for arm, logits in predictions.items()
    }
    candidate = arms["candidate"]
    gains = {
        arm: {**{head: _gain(candidate[head], arms[arm][head], SIDE_METRICS) for head in HEADS},
              "joint": _gain(candidate["joint"], arms[arm]["joint"], {"NLL": -1, "Brier": -1})
                       if candidate["joint"] is not None else None}
        for arm in REFERENCES
    }
    return {"arms": arms, "gains": gains}


def score_provider(truth, predictions):
    """Score exactly paired ACT/QUIET and UP/DOWN logits with two weighting laws."""
    starts, mature, activity_known, active, side_known, up = _truth_arrays(truth)
    _require(set(predictions) == set(ARMS) and all(isinstance(arr, np.ndarray)
             and arr.shape == (len(starts), len(HEADS)) and arr.dtype == np.float64 and np.isfinite(arr).all()
             for arr in predictions.values()), "EXACT_MATCHED_TWO_HEAD_FORECASTS")
    quiet = activity_known & ~active
    resolved = quiet | side_known
    support = {
        "rows": len(starts), "mature": int(mature.sum()), "unique_mature_provider_bars": len(np.unique(starts[mature])),
        "UP": int(np.count_nonzero(side_known & up)), "DOWN": int(np.count_nonzero(side_known & ~up)),
        "QUIET": int(quiet.sum()), "activity_UNKNOWN": int(np.count_nonzero(~activity_known)),
        "active_side_UNKNOWN": int(np.count_nonzero(active & ~side_known)),
        "activity_UNKNOWN_among_mature": int(np.count_nonzero(mature & ~activity_known)),
        "activity": _known_bar_summary(starts, activity_known, active),
        "side": _known_bar_summary(starts, side_known, up),
        "joint_known_issues": int(resolved.sum()),
        "joint_known_provider_bars": len(np.unique(starts[resolved])),
    }
    _require(sum(support[k] for k in ("UP", "DOWN", "QUIET", "activity_UNKNOWN", "active_side_UNKNOWN")) == len(starts),
             "EXHAUSTIVE_FASIT_SUPPORT")
    bar_w = tuple(bar_weights(starts, mask) for mask in (activity_known, side_known, resolved))
    issue_w = (np.ones(len(starts), dtype=np.float64),) * 3
    return {"support": support,
            "issue_weighted": _score_weighting(predictions, activity_known, active, side_known, up, issue_w),
            "equal_provider_bar": _score_weighting(predictions, activity_known, active, side_known, up, bar_w)}


def _period_pass(period):
    gains = period["equal_provider_bar"]["gains"]
    matched = {head: {arm: all(gains[arm][head][k] is not None and gains[arm][head][k] > 0.0
                              for k in SIDE_METRICS) for arm in REFERENCES} for head in HEADS}
    return {"strict_all_five_side_metrics_by_head_and_reference": matched,
            "winner": all(all(control.values()) for control in matched.values())}


def qualify_provider(historical, later=None):
    """Equal-bar gates require both heads and both references in each declared period."""
    _require(set(historical) == set(YEARS), "EXACT_HISTORICAL_PERIODS")
    by_year = {year: _period_pass(historical[year]) for year in YEARS}
    historical_winner = all(period["winner"] for period in by_year.values())
    result = {"historical_winner": historical_winner, "historical_by_year": by_year,
              "later": None, "later_winner": None, "winner": False,
              "primary_weighting": "equal_provider_bar_per_known_head"}
    if later is None:
        return result
    _require(set(later) == {"pooled", "monthly"} and set(later["monthly"]) == set(MONTHS), "EXACT_LATER_PERIODS")
    pooled = _period_pass(later["pooled"])
    monthly_wins = {}
    for head in HEADS:
        monthly_wins[head] = {}
        for arm in REFERENCES:
            wins = []
            for month in MONTHS:
                gains = later["monthly"][month]["equal_provider_bar"]["gains"][arm][head]
                nll, brier = gains["NLL"], gains["Brier"]
                if nll is not None and brier is not None and nll > 0.0 and brier > 0.0:
                    wins.append(month)
            monthly_wins[head][arm] = wins
    majority = all(len(wins) >= 3 for arm_results in monthly_wins.values() for wins in arm_results.values())
    later_winner = pooled["winner"] and majority
    result["later"] = {"pooled": pooled, "months_with_both_proper_improvements_by_head_and_reference": monthly_wins,
                       "monthly_majority_winner": majority, "winner": later_winner}
    result["later_winner"] = later_winner
    result["winner"] = historical_winner and later_winner
    return result
