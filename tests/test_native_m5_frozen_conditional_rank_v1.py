import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from gx1.audit import native_m5_frozen_conditional_rank_v1 as rank


def _brute(logits, y, codes, weights, part):
    masses = [0.0, 0.0, 0.0]
    for i in np.flatnonzero(y):
        for j in np.flatnonzero(~y):
            if part == "within" and codes[i] != codes[j]:
                continue
            if part == "between" and codes[i] == codes[j]:
                continue
            w = weights[i] * weights[j]
            masses[0] += w
            masses[1] += w * (logits[i] > logits[j])
            masses[2] += w * (logits[i] == logits[j])
    return masses


@pytest.mark.parametrize("weights", [np.ones(8), np.array([0.25, 1.0, 0.25, 0.25, 0.5, 0.25, 0.5, 1.0])])
def test_pair_parts_match_weighted_brute_force_and_raw_f64_ties(weights):
    y = np.asarray([True, False, False, True, False, True, False, False])
    codes = np.asarray([3124, 99, 3124, 99, 0, 99, 99, 0], dtype=np.int64)
    logits = {
        "candidate": np.asarray([0.0, -0.0, np.nextafter(0.0, 1.0), -1.0, -3.0, 1.0, 1.0, -2.0]),
        "reference": np.asarray([0.2, 0.3, 0.2, 0.3, -0.4, 0.3, 0.3, -0.4]),
    }
    result = rank.decompose_rank(logits, y, codes, weights)
    assert result["support"]["distinct_codes"] == 3
    assert result["support"]["comparable_codes"] == 2
    for name, z in logits.items():
        arms = result["arms"][name]
        for key, part in arms.items():
            pairs, strict, ties = _brute(z, y, codes, weights, key)
            assert part["pair_mass"] == pytest.approx(pairs)
            assert part["strict_win_mass"] == pytest.approx(strict)
            assert part["tie_mass"] == pytest.approx(ties)
            assert part["auc"] == pytest.approx((strict + 0.5 * ties) / pairs)
        assert arms["full"]["auc"] == pytest.approx(roc_auc_score(y, z, sample_weight=weights))
        assert arms["full"]["auc_credit_mass"] == pytest.approx(
            arms["within"]["auc_credit_mass"] + arms["between"]["auc_credit_mass"])
    delta = result["delta_vs_reference"]
    assert delta["full"]["auc_delta"] == pytest.approx(
        delta["within"]["contribution_to_full_auc_delta"] + delta["between"]["contribution_to_full_auc_delta"])


def test_single_class_groups_give_no_within_auc_and_constant_state_gives_no_between_auc():
    logits = {"candidate": np.array([0.9, 0.1, 0.4]), "reference": np.zeros(3)}
    y = np.array([True, False, False])
    weights = np.array([1.0, 0.4, 0.6])
    distinct = rank.decompose_rank(logits, y, np.array([1, 2, 2], dtype=np.int64), weights)
    assert distinct["arms"]["candidate"]["within"]["auc"] is None
    assert distinct["arms"]["candidate"]["between"]["auc"] == distinct["arms"]["candidate"]["full"]["auc"] == 1.0
    assert distinct["delta_vs_reference"]["within"]["contribution_to_full_auc_delta"] == 0.0
    same = rank.decompose_rank(logits, y, np.zeros(3, dtype=np.int64), weights)
    assert same["arms"]["candidate"]["between"]["auc"] is None
    assert same["arms"]["reference"]["within"]["auc"] == same["arms"]["reference"]["full"]["auc"] == 0.5
    no_down = rank.decompose_rank(logits, np.ones_like(y), np.zeros(3, dtype=np.int64), weights)
    assert no_down["arms"]["candidate"]["full"]["auc"] is None
    assert no_down["delta_vs_reference"]["full"]["auc_delta"] is None


def test_reject_invalid_axes_before_decomposition():
    logits = {"candidate": np.array([0.9, 0.1])}
    y = np.array([True, False])
    codes = np.array([1, 2], dtype=np.int64)
    with pytest.raises(ValueError, match="EXACT_POSITIVE_F64_WEIGHTS"):
        rank.decompose_rank(logits, y, codes, np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="EXACT_BOOLEAN_LABELS_AND_INT64_CODES"):
        rank.decompose_rank(logits, y, codes + 3125, np.ones(2))
    with pytest.raises(ValueError, match="EXACT_FINITE_F64_LOGITS"):
        rank.decompose_rank({"candidate": logits["candidate"].astype(np.float32)}, y, codes, np.ones(2))
