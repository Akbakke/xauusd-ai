import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from gx1.audit import native_m5_d1_frozen_label_swap_v1 as swap


def _fixture():
    logits = {
        "candidate": np.asarray([-0.3, -0.2, 2.0, -0.8, 1.3, 0.2, -0.2, 0.2]),
        "persistence": np.asarray([-0.1, 0.3, -0.8, -0.8, 0.4, -0.8, 0.3, -0.8]),
        "prior": np.full(8, 0.15),
    }
    rolling_up = np.asarray([1, 0, 1, 0, 1, 0, 0, 0], dtype=np.bool_)
    rolling_known = np.asarray([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.bool_)
    provider_up = np.asarray([1, 1, 0, 0, 1, 0, 0, 0], dtype=np.bool_)
    provider_known = np.asarray([1, 1, 1, 1, 1, 0, 1, 0], dtype=np.bool_)
    provider_rows = np.asarray([11, 11, 11, 22, 33, -1, 44, -1], dtype=np.int64)
    return logits, rolling_up, rolling_known, provider_up, provider_known, provider_rows


def test_d1_swap_holds_forecasts_and_support_exact_and_replays_full_rolling_score():
    args = _fixture()
    logits, rolling_up, rolling_known, provider_up, provider_known, _ = args
    before = {k: z.copy() for k, z in logits.items()}
    report = swap.score_label_swap(*args)
    assert report["support"] == {
        "rows": 8, "rolling_known": 6, "provider_known": 6,
        "only_rolling_known": 1, "only_provider_known": 1, "neither_known": 1,
        "common_known": 5, "common_provider_bars": 3,
        "agreement": {"rows": 3, "provider_bars": 3},
        "disagreement": {"rows": 2, "provider_bars": 1, "rolling_UP_provider_DOWN": 1, "rolling_DOWN_provider_UP": 1},
    }
    original = report["rolling_full"]["issue"]
    assert set(report["rolling_full"]) == {"issue"}
    assert original["weight"] == 6
    for name, z in logits.items():
        np.testing.assert_array_equal(z, before[name])
        assert original["arms"][name] == swap.provider.native_metrics._binary(z[rolling_known], rolling_up[rolling_known])

    common = rolling_known & provider_known
    z = logits["candidate"][common]
    weights = np.array([1/3, 1/3, 1/3, 1.0, 1.0])
    for key, labels in (("rolling_common", rolling_up), ("provider_common", provider_up)):
        score = report[key]["provider_bar"]
        truth = labels[common]
        assert score["weight"] == 3.0 and report[key]["issue"]["weight"] == 5.0
        candidate = score["arms"]["candidate"]
        assert candidate["positive_AUC"] == roc_auc_score(truth, z, sample_weight=weights)
        assert candidate["positive_AP"] == average_precision_score(truth, z, sample_weight=weights)
        assert candidate["negative_AP"] == average_precision_score(~truth, -z, sample_weight=weights)


def test_exact_label_identity_and_agreement_contributions_under_both_weightings():
    logits, rolling, known, provider, provider_known, bars = _fixture()
    report = swap.score_label_swap(logits, rolling, known, provider, provider_known, bars)
    delta = provider[:5].astype(int) - rolling[:5]
    agreed = delta == 0
    z = logits["candidate"][:5]
    for weighting, weights in (("issue", np.ones(5)), ("provider_bar", np.array([1/3, 1/3, 1/3, 1.0, 1.0]))):
        for name, metrics in report["identity"][weighting].items():
            other = logits[name][:5]
            expected = {"NLL": delta * (z - other), "Brier": 2.0 * delta * (expit(z) - expit(other))}
            for metric, q in metrics.items():
                shift = np.average(expected[metric], weights=weights)
                assert q["identity_gain_shift"] == pytest.approx(shift)
                assert q["provider_minus_rolling_gain"] == pytest.approx(shift)
                assert q["agreement"]["weight"] == pytest.approx(weights[agreed].sum())
                assert q["agreement"]["gain_shift_contribution_to_common"] == 0
                assert q["disagreement"]["gain_shift_contribution_to_common"] == pytest.approx(shift)
                assert q["max_abs_row_identity_residual"] < 1e-12


def test_empty_or_single_side_support_retains_null_rank_and_validates_bar_ids():
    logits, rolling, known, provider, provider_known, bars = _fixture()
    no_provider = np.zeros_like(provider_known)
    blank = swap.score_label_swap(logits, rolling, known, provider, no_provider, np.full_like(bars, -1))
    assert blank["support"]["common_known"] == 0
    assert blank["provider_common"]["provider_bar"]["arms"]["candidate"]["positive_AUC"] is None
    assert blank["identity"]["issue"]["persistence"]["NLL"]["identity_gain_shift"] is None

    one_side = np.arange(len(bars)) == 0
    single = swap.score_label_swap(logits, rolling, known, provider, one_side, bars)
    assert single["support"]["common_known"] == 1
    assert single["provider_common"]["issue"]["arms"]["candidate"]["positive_AP"] is None
    assert single["identity"]["provider_bar"]["persistence"]["Brier"]["identity_gain_shift"] == 0

    wrong_bars = bars.copy()
    wrong_bars[0] = 0
    with pytest.raises(ValueError, match="VERIFIED_PROVIDER_BAR_ON_COMMON_SUPPORT"):
        swap.score_label_swap(logits, rolling, known, provider, provider_known, wrong_bars)
    with pytest.raises(ValueError, match="EXACT_FINITE_FROZEN_LOGIT_AXES"):
        swap.score_label_swap({**logits, "candidate": logits["candidate"].astype(np.float32)},
                              rolling, known, provider, provider_known, bars)
