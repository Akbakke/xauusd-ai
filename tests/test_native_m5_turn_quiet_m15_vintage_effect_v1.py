import copy
import json

import pytest

from gx1.audit import native_m5_turn_quiet_m15_vintage_effect_v1 as effect


def _group(known, positive, losses, *, ranks=False, probabilities=True):
    support = {"known_count": known, "positive_count": positive, "negative_count": known - positive,
               "unknown_count": 7}
    arms = {}
    for index, (arm, value) in enumerate(zip(effect.ARMS, (*losses, 0.5, 0.4))):
        cell = {"NLL_sum": known * value if known else None, "Brier_sum": known * value / 2 if known else None}
        if probabilities:
            cell["probability_sum"] = known * (0.30 + index / 20) if known else None
        if ranks:
            cell.update(AUC=0.50 + index / 25 if known else None,
                        positive_AP=0.25 if known else None, negative_AP=0.55 if known else None)
        arms[arm] = cell
    return {"support": support, "arms": arms}


def _month(month, known, losses, *, probabilities=True):
    frame = {"native_query_minutes": 15}
    for head in effect.HEADS:
        all_leads = _group(known * 4, known * 2, losses, probabilities=probabilities)
        native = _group(known, known // 2, losses[::-1], ranks=True, probabilities=probabilities)
        native["by_issue_mode"] = {
            "UP": _group(known // 2, known // 4, losses, ranks=True, probabilities=probabilities),
            "DOWN": _group(known // 4, known // 8, losses, ranks=True, probabilities=probabilities),
            "UNKNOWN": _group(known // 4, known // 8, losses, ranks=True, probabilities=probabilities)
            if head == "QUIET" else _group(0, 0, losses, ranks=True),
        }
        frame[head] = {"pooled": all_leads, "native_query": native}
    return {"rows": 32, "month": month, "timeframes": {"M15": frame}}


def test_factorial_effects_reconstruct_total_without_adding_interaction_again():
    result = effect.aggregate({"2026-01": _month("2026-01", 8, (0.5, 0.4, 0.3, 0.1))})
    value = result["months"]["2026-01"]["first_turn"]["pooled"]
    nll = value["effects"]["NLL"]
    assert nll == pytest.approx({"new_new_minus_old_old": -0.4, "baseline_effect": -0.25,
                                 "residual_effect": -0.15, "interaction": -0.1})
    assert nll["baseline_effect"] + nll["residual_effect"] == pytest.approx(nll["new_new_minus_old_old"])
    assert value["effects"]["Brier"]["interaction"] == pytest.approx(-0.05)
    assert value["observed_rate"] == 0.5
    assert value["arms"][effect.CROSSED_ARMS[0]]["mean_probability_minus_observed"] == pytest.approx(-0.2)
    assert value["effects"]["mean_probability"]["new_new_minus_old_old"] == pytest.approx(0.15)
    json.dumps(result, allow_nan=False)


def test_cross_month_proper_scores_weight_known_counts_and_keep_monthly_ranks():
    jan = _month("2026-01", 8, (0.5, 0.4, 0.3, 0.1))
    feb = _month("2026-02", 24, (0.1, 0.2, 0.3, 0.2))
    result = effect.aggregate({"2026-02": feb, "2026-01": jan})
    assert tuple(result["months"]) == ("2026-01", "2026-02")
    pooled = result["pooled"]["QUIET"]
    arm = effect.CROSSED_ARMS[-1]
    assert pooled["pooled"]["support"]["known_count"] == 128
    assert pooled["pooled"]["arms"][arm]["NLL_sum"] == pytest.approx(22.4)
    assert pooled["pooled"]["arms"][arm]["NLL"] == pytest.approx(0.175)
    assert pooled["native_query"]["support"]["known_count"] == 32
    assert pooled["native_query"]["arms"][arm]["NLL"] == pytest.approx(0.2)
    assert "AUC" not in pooled["native_query"]["arms"][arm]
    query = result["months"]["2026-01"]["QUIET"]["native_query"]
    assert query["arms"][arm]["AUC"] == pytest.approx(0.62)
    assert query["by_issue_mode"]["UP"]["arms"][arm]["positive_AP"] == 0.25
    assert query["by_issue_mode"]["DOWN"]["arms"][arm]["negative_AP"] == 0.55
    assert query["by_issue_mode"]["UNKNOWN"]["support"]["known_count"] == 2


def test_no_support_and_optional_probability_are_not_converted_into_zero_scores():
    jan = _month("2026-01", 0, (0.5, 0.4, 0.3, 0.1))
    feb = _month("2026-02", 24, (0.1, 0.2, 0.3, 0.2), probabilities=False)
    result = effect.aggregate({"2026-01": jan, "2026-02": feb})
    arm = effect.CROSSED_ARMS[0]
    none = result["months"]["2026-01"]["first_turn"]["native_query"]
    assert none["observed_rate"] is None and none["effects"] == {}
    assert none["arms"][arm]["NLL"] is None and none["arms"][arm]["AUC"] is None
    pooled = result["pooled"]["first_turn"]["pooled"]
    assert pooled["arms"][arm]["NLL"] == pytest.approx(0.1)
    assert "mean_probability" not in pooled["arms"][arm]
    assert "mean_probability" not in pooled["effects"]


def test_rejects_invalid_common_support_or_missing_variant():
    original = _month("2026-01", 8, (0.5, 0.4, 0.3, 0.1))
    bad = copy.deepcopy(original)
    bad["timeframes"]["M15"]["first_turn"]["pooled"]["support"]["negative_count"] += 1
    with pytest.raises(ValueError, match="EXACT_SHARED_SUPPORT"):
        effect.aggregate({"2026-01": bad})
    bad = copy.deepcopy(original)
    del bad["timeframes"]["M15"]["QUIET"]["native_query"]["arms"][effect.CROSSED_ARMS[2]]
    with pytest.raises(ValueError, match="EXACT_ARMS"):
        effect.aggregate({"2026-01": bad})
