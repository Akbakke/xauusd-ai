import numpy as np

from gx1.audit.native_m5_price_fact_order_scores_v1 import (
    NONZERO,
    UP,
    _june_review,
    score_price_arm,
)


def test_compact_score_ignores_unknown_and_counts_exact_zero_and_ties():
    y = np.full((5, 288), np.nan)
    y[:4, 0] = [-1, 1, 0, -1]
    nonzero, up = np.zeros_like(y, dtype=np.float32), np.zeros_like(y, dtype=np.float32)
    nonzero[:4, 0] = [8, 8, -8, 8]
    up[:4, 0] = [-8, 8, 0, 0]
    fit = {
        "mean_bps_float64": [0.0] * 288,
        "prior_probability_float64": {NONZERO: [0.75] * 288, UP: [0.5] * 288},
    }
    truth = {"net_change_bps": y, "net_price_known": ~np.isnan(y)}
    score = score_price_arm(truth, fit, {NONZERO: nonzero, UP: up})
    prior = score_price_arm(truth, fit)
    assert score["known"] == 4
    assert score["unknown"] == y.size - 4
    assert score["actual_DOWN_ZERO_UP"] == [2, 1, 1]
    assert score["choices_DOWN_ZERO_UP_tie"] == [1, 1, 1, 1]
    assert score["comparable_pairs"] == 2 == prior["comparable_pairs"]
    assert score["pair_weighted_UP_AUC"] == 1.0
    assert score["per_lead"]["10"] == {"known": 0, "pairs": 0, "UP_AUC": None}
    assert prior["pair_weighted_UP_AUC"] == 0.5
    assert score["NLL"] < prior["NLL"]
    assert score["Brier"] < prior["Brier"]
    assert _june_review(score, prior, prior)["all_predeclared_june_criteria_passed"] is True
    assert _june_review(prior, prior, prior)["all_predeclared_june_criteria_passed"] is False


def test_auc_excludes_zero_and_gives_half_credit_to_a_raw_logit_tie():
    y = np.full((5, 288), np.nan)
    y[:4, 0] = [-1, 1, 0, -1]
    nonzero, up = np.ones_like(y, dtype=np.float32), np.zeros_like(y, dtype=np.float32)
    up[:4, 0] = [-3, 1, 100, 1]
    score = score_price_arm(
        {"net_change_bps": y, "net_price_known": ~np.isnan(y)}, {}, {NONZERO: nonzero, UP: up}
    )
    assert score["comparable_pairs"] == 2
    assert score["pair_weighted_UP_AUC"] == 0.75
