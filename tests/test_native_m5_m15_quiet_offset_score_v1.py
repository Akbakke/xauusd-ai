import copy
import json

import numpy as np
import pytest

from gx1.audit import native_m5_m15_quiet_offset_score_v1 as replay
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as original
from tests.test_native_m5_turn_quiet_readout_score_v1 import TICK, _case


def test_same_quiet_masks_and_archive_with_offsets(monkeypatch):
    labels, reference, eta = _case()
    monkeypatch.setattr(original.prior, "CHUNK", 2)
    archived = original.score_targets(labels, reference, eta)["timeframes"]["M15"]["QUIET"]
    offsets = {"native": np.full(288, -0.37), "own_state": np.linspace(-0.5, 0.5, 288)}
    result = replay.score_scope({key: labels[key] for key in replay.SCORE_KEYS}, reference,
                                eta["quiet"][:, replay.TF_INDEX], offsets)
    assert replay.verify_archived(result, archived) == 1743
    quiet = result["QUIET"]
    native = quiet["native_query"]
    assert native["by_issue_mode"]["UNKNOWN"]["support"]["known_count"] == 1
    assert native["offset_rank_parity"]["native"]["exact_rank_metrics"]
    assert native["offset_rank_parity"]["own_state"]["exact_rank_metrics"]
    assert native["arms"]["offset_native"]["mean_probability"] < native["arms"]["native"]["mean_probability"]
    assert quiet["pooled"]["support"]["known_count"] == sum(
        row["support"]["known_count"] for row in quiet["by_lead_minutes"].values())
    json.dumps(result, allow_nan=False)


def test_rank_tie_coalescence_is_explicit_and_strict_order_cannot_reverse():
    frozen = np.array([0., np.finfo(np.float64).eps])
    adjusted = frozen + 1e16
    y = np.array([False, True])
    scores = original.existing._binary
    parity = replay._rank_parity(frozen, adjusted, scores(frozen, y), scores(adjusted, y))
    assert parity == {"strict_order_preserved": True, "merged_adjacent_score_boundaries": 1,
                      "exact_rank_metrics": False}
    with pytest.raises(ValueError, match="OFFSET_CHANGED_STRICT_RANK"):
        replay._rank_parity(frozen, frozen[::-1], scores(frozen, y), scores(frozen[::-1], y))


def test_historical_scope_can_span_month_boundaries():
    labels, ref, eta = _case()
    start = int(np.datetime64("2025-01-31T23:55", "ns").astype(np.int64))
    labels["issue_ns"] = start + TICK * np.arange(len(labels["issue_ns"]))
    ref["fit_axis"] = {"last_target_maturity_ns": start - 2 * TICK, "fit_cutoff_ns": start - TICK}
    offsets = {name: np.zeros(288, dtype=np.float64) for name in replay.OFFSET_ARMS}
    result = replay.score_scope(labels, ref, eta["quiet"][:, replay.TF_INDEX], offsets)
    assert result["rows"] == len(labels["issue_ns"])
    assert result["QUIET"]["pooled"]["arms"]["offset_native"] == result["QUIET"]["pooled"]["arms"]["native"]


def _entry(n, gain, with_rank):
    arms = {}
    for arm in replay.ARMS:
        cost = 0.4 - gain if arm == "offset_native" else 0.4
        arms[arm] = {"NLL": cost, "Brier": cost / 2, "NLL_sum": n * cost,
                     "Brier_sum": n * cost / 2, "probability_sum": n * 0.5}
        if with_rank:
            rank = 0.7 if arm in ("native", "offset_native") else 0.5
            arms[arm].update(AUC=rank, positive_AP=rank, negative_AP=rank)
    return {"support": {"known_count": n, "unknown_count": 0, "positive_count": n // 2,
                        "negative_count": n // 2}, "arms": arms}


def _reports(gains):
    months = {}
    for month, gain in zip(replay.MONTHS, gains):
        day = int(np.datetime64(month + "-02", "ns").astype(np.int64))
        native = _entry(8, gain, True)
        native["by_issue_mode"] = {side: _entry(4, gain, True) for side in ("UP", "DOWN")}
        months[month] = {"rows": 8, "first_issue_ns": day, "last_issue_ns": day + 7 * TICK,
                         "QUIET": {"pooled": _entry(80, gain, False), "native_query": native}}
    combined = {"rows": 40, "first_issue_ns": months[replay.MONTHS[0]]["first_issue_ns"],
                "last_issue_ns": months[replay.MONTHS[-1]]["last_issue_ns"],
                "QUIET": {"pooled": _entry(400, np.mean(gains), False),
                          "native_query": _entry(40, np.mean(gains), True)}}
    combined["QUIET"]["native_query"]["by_issue_mode"] = {
        side: _entry(20, np.mean(gains), True) for side in ("UP", "DOWN")}
    return months, combined


def test_gate_needs_month_consistency_and_both_start_side_ranks():
    months, pooled = _reports([0.1, 0.1, 0.1, -0.01, -0.01])
    decision = replay.development_gate(months, pooled)
    assert decision["qualified"]
    assert decision["proper"]["native_query"]["native"]["months_passed"] == 3
    tie = copy.deepcopy(pooled)
    tie["QUIET"]["native_query"]["by_issue_mode"]["DOWN"]["arms"]["offset_native"]["negative_AP"] = 0.5
    decision = replay.development_gate(months, tie)
    assert decision["proper_pass"] and not decision["rank_pass"] and not decision["qualified"]
    months, pooled = _reports([0.2, 0.2, -0.01, -0.01, -0.01])
    decision = replay.development_gate(months, pooled)
    assert decision["proper"]["pooled"]["offset_own_state"]["pooled"]["pass"]
    assert decision["proper"]["pooled"]["offset_own_state"]["months_passed"] == 2
    assert not decision["qualified"]


def test_gate_fails_on_mismatched_exact_aggregate():
    months, pooled = _reports([0.1] * 5)
    pooled["QUIET"]["pooled"]["arms"]["native"]["Brier_sum"] += 1
    with pytest.raises(ValueError, match="EXACT_POOLED_SUM"):
        replay.development_gate(months, pooled)
