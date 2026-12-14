"""Partition paired raw-logit AUC into same-code and different-code pairs."""

from math import fsum

import numpy as np

from gx1.audit import native_future_state_accuracy_bias_metrics_v1 as original


SOURCE = "gx1/audit/native_m5_frozen_conditional_rank_v1.py"
SOURCES = (
    SOURCE,
    "gx1/audit/native_future_state_accuracy_bias_metrics_v1.py",
    "tests/test_native_m5_frozen_conditional_rank_v1.py",
)
CODE_LIMIT = 3125
ROUND_OFF = 1e-12


def need(ok, detail):
    if not ok:
        raise ValueError("FROZEN_CONDITIONAL_RANK_" + detail)


def contract():
    return {
        "population": "Caller-authenticated identical known active side rows and causal current-state codes.",
        "causal_code_range": [0, CODE_LIMIT - 1],
        "pair_weight": "Product of the positive and negative row weights.",
        "rows": "Finite F64 raw logits; exact numerical equality counts as a tie.",
        "credit": "One for an UP row with a larger logit than a DOWN row, one half for a tie.",
        "within": "Positive/negative pairs with identical current-state codes.",
        "between": "All pairs with different current-state codes, computed as full minus within.",
        "delta_contribution_denominator": "Full pair mass for both components.",
        "roundoff_tolerance": ROUND_OFF,
        "fit_calls": 0,
        "test_data_used": False,
    }


def _pair_credit(z, y, w):
    order = np.argsort(z, kind="stable")
    scores, labels, weights = z[order], y[order], w[order]
    ties = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1]
    positive = np.add.reduceat(weights * labels, ties)
    negative = np.add.reduceat(weights * ~labels, ties)
    lower_negative = np.r_[0.0, np.cumsum(negative[:-1])]
    return float(np.dot(positive, lower_negative)), float(np.dot(positive, negative))


def _nonnegative_difference(whole, part):
    diff = whole - part
    need(diff >= 0.0 or np.isclose(whole, part, rtol=ROUND_OFF, atol=0.0),
         "WITHIN_CANNOT_EXCEED_FULL")
    return max(0.0, diff)


def _part(pairs, strict, ties):
    need(np.isfinite([pairs, strict, ties]).all()
         and (strict + ties <= pairs or np.isclose(strict + ties, pairs, rtol=ROUND_OFF, atol=0.0)),
         "FINITE_VALID_PAIR_CREDIT")
    credit = strict + 0.5 * ties
    return {"pair_mass": pairs, "strict_win_mass": strict, "tie_mass": ties,
            "auc_credit_mass": credit, "auc": min(1.0, credit / pairs) if pairs else None}


def decompose_rank(logits, y, codes, weights):
    """Compute paired conditional rank accounts without constructing positive/negative pairs."""
    need(isinstance(y, np.ndarray) and y.ndim == 1 and y.dtype == np.bool_
         and isinstance(codes, np.ndarray) and codes.shape == y.shape and codes.dtype == np.int64
         and np.all((codes >= 0) & (codes < CODE_LIMIT)), "EXACT_BOOLEAN_LABELS_AND_INT64_CODES")
    need(isinstance(weights, np.ndarray) and weights.shape == y.shape and weights.dtype == np.float64
         and np.isfinite(weights).all() and np.all(weights > 0), "EXACT_POSITIVE_F64_WEIGHTS")
    need(isinstance(logits, dict) and bool(logits)
         and all(isinstance(name, str) and name and isinstance(z, np.ndarray)
                 and z.shape == y.shape and z.dtype == np.float64 and np.isfinite(z).all()
                 for name, z in logits.items()), "EXACT_FINITE_F64_LOGITS")

    order = np.argsort(codes, kind="stable")
    boundaries = np.flatnonzero(codes[order[1:]] != codes[order[:-1]]) + 1
    groups = np.split(order, boundaries) if len(order) else []
    comparable = []
    within_masses = []
    for ix in groups:
        truth, w = y[ix], weights[ix]
        if truth.any() and (~truth).any():
            comparable.append((ix, truth, w))
            within_masses.append(float(w[truth].sum() * w[~truth].sum()))
    positive = float(weights[y].sum())
    negative = float(weights[~y].sum())
    full_mass = positive * negative
    need(np.isfinite(full_mass) and (full_mass > 0 or not (y.any() and (~y).any())),
         "REPRESENTABLE_FULL_PAIR_MASS")
    within_mass = fsum(within_masses)
    between_mass = _nonnegative_difference(full_mass, within_mass)

    arms = {}
    for name, z in logits.items():
        full_strict, full_ties = _pair_credit(z, y, weights) if full_mass else (0.0, 0.0)
        within = [_pair_credit(z[ix], truth, w) for ix, truth, w in comparable]
        within_strict = fsum(strict for strict, _ in within)
        within_ties = fsum(ties for _, ties in within)
        full = _part(full_mass, full_strict, full_ties)
        pooled_reference = original._review_weighted_auc(z, y, weights)
        need(pooled_reference is None if full["auc"] is None else
             pooled_reference is not None and np.isclose(full["auc"], pooled_reference, rtol=ROUND_OFF, atol=ROUND_OFF),
             "EXACT_POOLED_AUC_REPLAY:" + name)
        between_strict = _nonnegative_difference(full_strict, within_strict)
        between_ties = _nonnegative_difference(full_ties, within_ties)
        if not between_mass:
            need(np.isclose(full_strict, within_strict, rtol=ROUND_OFF, atol=0.0)
                 and np.isclose(full_ties, within_ties, rtol=ROUND_OFF, atol=0.0), "NO_CREDIT_WITHOUT_BETWEEN_PAIRS")
            between_strict = between_ties = 0.0
        arms[name] = {
            "full": full, "within": _part(within_mass, within_strict, within_ties),
            "between": _part(between_mass, between_strict, between_ties),
        }

    report = {
        "support": {
            "rows": len(y), "positive_rows": int(y.sum()), "negative_rows": int((~y).sum()),
            "positive_weight": positive, "negative_weight": negative,
            "distinct_codes": len(groups), "comparable_codes": len(comparable),
            "full_pair_mass": full_mass, "within_pair_mass": within_mass, "between_pair_mass": between_mass,
        },
        "arms": arms, "fit_calls": 0, "test_data_used": False,
    }
    if {"candidate", "reference"} <= arms.keys():
        candidate, reference = arms["candidate"], arms["reference"]
        deltas = {}
        for part in ("full", "within", "between"):
            gain = candidate[part]["auc_credit_mass"] - reference[part]["auc_credit_mass"]
            pairs = candidate[part]["pair_mass"]
            deltas[part] = {"auc_delta": gain / pairs if pairs else None,
                            "contribution_to_full_auc_delta": gain / full_mass if full_mass else None}
        report["delta_vs_reference"] = deltas
    return report
