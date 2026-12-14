"""Compare two D1 label definitions on the same frozen side forecasts."""

import numpy as np
from scipy.special import expit

from gx1.audit import native_m5_provider_d1_metrics_v1 as provider


SOURCE = "gx1/audit/native_m5_d1_frozen_label_swap_v1.py"
SOURCES = (
    SOURCE,
    "gx1/audit/native_m5_provider_d1_metrics_v1.py",
    "gx1/audit/native_m5_h1_dynamic_linear_v1.py",
    "tests/test_native_m5_d1_frozen_label_swap_v1.py",
)
PROPER = ("NLL", "Brier")
IDENTITY_TOLERANCE = 1e-12


def need(ok, detail):
    if not ok:
        raise ValueError("D1_FROZEN_LABEL_SWAP_" + detail)


def contract():
    return {
        "arms": ["candidate", "persistence", "prior_if_bound"],
        "rolling_full": "Archived known active rolling side, equal issue weight.",
        "rolling_common": "Rolling labels on the common known active side of both targets.",
        "provider_common": "Next complete provider D1 bar labels on the identical common rows.",
        "common_weightings": ["issue", "provider_bar"],
        "bar_weighting": "Each verified provider bar has unit sum on the span's common rows, with individual issue labels retained.",
        "side_metrics": list(provider.SIDE_METRICS),
        "proper_gain_sign": "Positive favors the frozen candidate over its frozen rolling reference.",
        "identity": {
            "NLL": "(provider_up - rolling_up) * (candidate_logit - reference_logit)",
            "Brier": "2 * (provider_up - rolling_up) * (candidate_probability - reference_probability)",
            "numeric_tolerance": IDENTITY_TOLERANCE,
        },
        "full_QUIET_and_UNKNOWN": "Count separately upstream on the whole relevant population.",
        "fit_calls": 0,
        "native_forwards": 0,
        "test_data_used": False,
    }


def _scores(logits, up, known, weights=None):
    if weights is None:
        arms = {name: provider.native_metrics._binary(z[known], up[known]) for name, z in logits.items()}
        mass = float(np.count_nonzero(known))
    else:
        arms = {name: provider._binary(z, up, weights, known) for name, z in logits.items()}
        mass = float(weights.sum())
    scores = {k: provider._gain(arms["candidate"], value, provider.SIDE_METRICS)
              for k, value in arms.items() if k != "candidate"}
    return {"arms": arms, "gains": scores, "weight": mass}


def _row_losses(z, p, up):
    return {"NLL": np.logaddexp(0.0, np.where(up, -z, z)), "Brier": (p - up) ** 2}


def _agreement_account(rolling, next_bar, expected, weights, mask, total):
    mass = float(weights[mask].sum())
    rolling_total = float(np.dot(weights[mask], rolling[mask]))
    provider_total = float(np.dot(weights[mask], next_bar[mask]))
    shift_total = float(np.dot(weights[mask], expected[mask]))
    return {
        "rows": int(np.count_nonzero(mask)), "weight": mass,
        "rolling_gain": rolling_total / mass if mass else None,
        "provider_gain": provider_total / mass if mass else None,
        "gain_shift_within_group": shift_total / mass if mass else None,
        "gain_shift_contribution_to_common": shift_total / total if total else None,
    }


def _identity(logits, rolling, next_bar, weights, rolling_score, provider_score):
    agreeing = rolling == next_bar
    labels_delta = next_bar.astype(np.int8) - rolling
    probabilities = {name: expit(z) for name, z in logits.items()}
    rolling_losses = {name: _row_losses(z, probabilities[name], rolling) for name, z in logits.items()}
    provider_losses = {name: _row_losses(z, probabilities[name], next_bar) for name, z in logits.items()}
    total = float(weights.sum())
    results = {}
    for name in rolling_score["gains"]:
        formula = {
            "NLL": labels_delta * (logits["candidate"] - logits[name]),
            "Brier": 2.0 * labels_delta * (probabilities["candidate"] - probabilities[name]),
        }
        results[name] = {}
        for metric in PROPER:
            former_gain = rolling_losses[name][metric] - rolling_losses["candidate"][metric]
            latter_gain = provider_losses[name][metric] - provider_losses["candidate"][metric]
            direct_shift = latter_gain - former_gain
            expected = formula[metric]
            need(np.isfinite(direct_shift).all() and np.isfinite(expected).all()
                 and np.allclose(direct_shift, expected, rtol=IDENTITY_TOLERANCE, atol=IDENTITY_TOLERANCE),
                 "EXACT_PER_ROW_PROPER_GAIN_IDENTITY:" + metric)
            reported_rolling = rolling_score["gains"][name][metric]
            reported_provider = provider_score["gains"][name][metric]
            shift = float(np.dot(weights, expected) / total) if total else None
            direct = reported_provider - reported_rolling if total else None
            need(not total or np.isclose(direct, shift, rtol=IDENTITY_TOLERANCE, atol=IDENTITY_TOLERANCE),
                 "EXACT_AGGREGATE_PROPER_GAIN_IDENTITY:" + metric)
            results[name][metric] = {
                "rolling_gain": reported_rolling, "provider_gain": reported_provider,
                "provider_minus_rolling_gain": direct, "identity_gain_shift": shift,
                "max_abs_row_identity_residual": float(np.max(np.abs(direct_shift - expected), initial=0.0)),
                "agreement": _agreement_account(former_gain, latter_gain, expected, weights, agreeing, total),
                "disagreement": _agreement_account(former_gain, latter_gain, expected, weights, ~agreeing, total),
            }
    return results


def score_label_swap(logits, rolling_up, rolling_known, provider_up, provider_known, provider_rows):
    """Score one span using externally proven same-issue labels and provider identities."""
    masks = (rolling_up, rolling_known, provider_up, provider_known)
    need(isinstance(provider_rows, np.ndarray) and provider_rows.ndim == 1 and provider_rows.dtype == np.int64
         and all(isinstance(mask, np.ndarray) and mask.shape == provider_rows.shape and mask.dtype == np.bool_
                 for mask in masks), "EXACT_BOOLEAN_LABEL_AND_BAR_AXES")
    need(isinstance(logits, dict) and set(logits) in (
             {"candidate", "persistence"}, {"candidate", "persistence", "prior"})
         and all(isinstance(z, np.ndarray) and z.shape == provider_rows.shape and z.dtype == np.float64
                 and np.isfinite(z).all() for z in logits.values()), "EXACT_FINITE_FROZEN_LOGIT_AXES")

    common = rolling_known & provider_known
    need(np.all(provider_rows[common] > 0), "VERIFIED_PROVIDER_BAR_ON_COMMON_SUPPORT")
    bar_weights = provider.bar_weights(provider_rows, common)
    rolling_full = _scores(logits, rolling_up, rolling_known)
    rolling_common = {"issue": _scores(logits, rolling_up, common),
                      "provider_bar": _scores(logits, rolling_up, common, bar_weights)}
    provider_common = {"issue": _scores(logits, provider_up, common),
                       "provider_bar": _scores(logits, provider_up, common, bar_weights)}

    common_logits = {name: z[common] for name, z in logits.items()}
    roll, next_bar = rolling_up[common], provider_up[common]
    common_bars = provider_rows[common]
    agreeing = roll == next_bar
    support = {
        "rows": len(common),
        "rolling_known": int(np.count_nonzero(rolling_known)),
        "provider_known": int(np.count_nonzero(provider_known)),
        "only_rolling_known": int(np.count_nonzero(rolling_known & ~provider_known)),
        "only_provider_known": int(np.count_nonzero(provider_known & ~rolling_known)),
        "neither_known": int(np.count_nonzero(~rolling_known & ~provider_known)),
        "common_known": len(roll),
        "common_provider_bars": len(np.unique(common_bars)),
        "agreement": {"rows": int(np.count_nonzero(agreeing)), "provider_bars": len(np.unique(common_bars[agreeing]))},
        "disagreement": {"rows": int(np.count_nonzero(~agreeing)), "provider_bars": len(np.unique(common_bars[~agreeing])),
                         "rolling_UP_provider_DOWN": int(np.count_nonzero(roll & ~next_bar)),
                         "rolling_DOWN_provider_UP": int(np.count_nonzero(~roll & next_bar))},
    }
    weighting = {"issue": np.ones(len(roll), dtype=np.float64), "provider_bar": bar_weights[common]}
    return {
        "support": support,
        "rolling_full": {"issue": rolling_full}, "rolling_common": rolling_common, "provider_common": provider_common,
        "identity": {key: _identity(common_logits, roll, next_bar, weights, rolling_common[key], provider_common[key])
                     for key, weights in weighting.items()},
        "fit_calls": 0, "native_forwards": 0, "test_data_used": False,
    }
