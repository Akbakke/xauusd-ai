"""Matched conditional-side scores for the two representations of provider D1."""

import numpy as np
from scipy.special import expit

from gx1.audit import native_m5_provider_d1_metrics_v1 as metrics


ARMS = (*metrics.REFERENCES, "genuine", "native")


def _require(condition, key):
    if not condition:
        raise ValueError("PROVIDER_D1_SIDE_SCORE_" + key)


def _score(z, y, weights, known):
    score = metrics._binary(z, y, weights, known)
    margin = dict.fromkeys(("mean_probability", "positive_fraction", "mean_probability_error",
                            "mean_signed_logit"))
    if score["known"]:
        logits, labels, mass = z[known], y[known], weights[known]
        probability = float(np.average(expit(logits), weights=mass))
        prevalence = float(np.average(labels, weights=mass))
        signed_logit = np.where(labels, logits, -logits)
        margin.update(mean_probability=probability, positive_fraction=prevalence,
                      mean_probability_error=probability - prevalence,
                      mean_signed_logit=float(np.average(signed_logit, weights=mass)))
        _require(np.isfinite(list(margin.values())).all(), "FINITE_SCORE_MARGINS")
    return {**score, **margin}


def score_side(window, prior, persistence, genuine, native, *, activity_logit=None):
    """Score the same observed provider side with unit issue and unit bar mass.

    The optional original activity logit is shared by both representations and
    scored once on its own mask. A known active bar with unknown side can
    contribute to activity but has no conditional-side score.
    """
    starts, mature, activity_known, active, side_known, up = metrics._truth_arrays(window)
    logits = dict(zip(ARMS, (prior, persistence, genuine, native)))
    checked = list(logits.values())
    if activity_logit is not None:
        checked.append(activity_logit)
    _require(all(isinstance(z, np.ndarray) and z.shape == starts.shape and z.dtype == np.float64
                 and np.isfinite(z).all() for z in checked), "EXACT_MATCHED_F64_LOGITS")

    support = {
        "rows": len(starts), "mature": int(mature.sum()),
        "unique_mature_provider_bars": len(np.unique(starts[mature])),
        "UP": int(up.sum()), "DOWN": int(np.count_nonzero(side_known & ~up)),
        "QUIET": int(np.count_nonzero(activity_known & ~active)),
        "activity_UNKNOWN": int(np.count_nonzero(~activity_known)),
        "active_side_UNKNOWN": int(np.count_nonzero(active & ~side_known)),
        "activity_UNKNOWN_among_mature": int(np.count_nonzero(mature & ~activity_known)),
        "activity": metrics._known_bar_summary(starts, activity_known, active),
        "side": metrics._known_bar_summary(starts, side_known, up),
    }
    classes = ("UP", "DOWN", "QUIET", "activity_UNKNOWN", "active_side_UNKNOWN")
    _require(sum(support[key] for key in classes) == len(starts), "EXHAUSTIVE_SUPPORT")

    issue_weights = np.ones(len(starts), dtype=np.float64)
    provider_weights = metrics.bar_weights(starts, side_known)
    weightings = {
        "issue_weighted": issue_weights,
        "equal_provider_bar": provider_weights,
    }
    report = {"support": support}
    for weighting, weights in weightings.items():
        arms = {name: _score(z, up, weights, side_known) for name, z in logits.items()}
        comparisons = {
            "native": (*metrics.REFERENCES, "genuine"),
            "genuine": metrics.REFERENCES,
        }
        gains = {arm: {ref: metrics._gain(arms[arm], arms[ref], metrics.SIDE_METRICS) for ref in references}
                 for arm, references in comparisons.items()}
        result = {"arms": arms, "gains": gains}
        if activity_logit is not None:
            weights = (issue_weights if weighting == "issue_weighted"
                       else metrics.bar_weights(starts, activity_known))
            result["shared_activity"] = _score(activity_logit, active, weights, activity_known)
        report[weighting] = result
    return report
