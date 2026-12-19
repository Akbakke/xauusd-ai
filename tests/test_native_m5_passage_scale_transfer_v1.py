"""Synthetic TRAIN clocks and fixed logits only."""

import copy
import json

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_scale_transfer_v1 as d


def _tape(prices, missing=()):
    tick = d.a.base.BAR
    start = int(np.datetime64("2021-02-01", "ns").astype(np.int64))
    starts = start + np.arange(len(prices), dtype=np.int64) * tick
    keep = ~np.isin(np.arange(len(prices)), missing)
    return d.a.base.path_targets.native.build_native_m5_targets(
        starts[keep],
        prices[keep],
        source_ref={"path": "/synthetic/MANIFEST.json", "sha256": "a" * 64},
        cutoff_ns=d.a.base.FIT_END,
    )


def test_unit_scale_changes_at_close_only():
    prices = np.tile([100.0, 100.5, 99.5, 100.0], (350, 1))
    prices[215, 1] = 113.0  # The M5, M15 and H1 bars all close at 18:00.
    tape = _tape(prices)
    for tf in d.SCALES:
        atr = d.a.first._issue_atr(tape, tape.issue_ns[214:217], tf)
        assert atr[0] == 1 and atr[1] == atr[2] and atr[1] > 1


@pytest.fixture(scope="module")
def cohort():
    prices = np.tile([100.0, 100.5, 99.5, 100.0], (1080, 1))
    ids = np.arange(204, 804, 60)
    prices[ids, 3] += [0.1, -0.1, 0.1, 0, 0, 0, -0.1, 0, 0, 0]
    prices[ids[[0, 2, 5, 7]] + 2, 1] = 105.0
    prices[ids[1] + 3, 2] = 95.0
    prices[ids[[2, 6]] + 2, 2] = 95.0
    # Missing anchor, gap after a known hit, gap before an outcome.
    missing = [ids[3] + 1, ids[6] + 3, ids[8] + 3]
    tape = _tape(prices, missing)
    rows = ids - np.searchsorted(missing, ids)
    issue = tape.issue_ns[rows]
    pack = dict(
        issue_ns=issue,
        source_rows=tape.source_row[rows],
        current_sign=(np.sign(prices[ids, 3] - 100) + 1).astype(np.int8),
    )
    clock = d.a.clock(issue)
    labels = {
        name: d.a.first.competing_passage(
            tape, pack, d.a.base.FIT_END, delay=1, unit_atr_tf=tf
        )
        for name, tf in (("control", None), ("M15", "M15"), ("H1", "H1"))
    }
    expected = {k: d.a.scale_summary(pack, z, clock) for k, z in labels.items()}
    index = dict(visited=np.arange(6), unvisited=np.arange(6, 10))
    logits = {}
    for part, ids in index.items():
        flat = torch.zeros((len(ids), 287, 4), dtype=torch.float32)
        positive = flat.clone()
        positive[:, :, 1] = 1.0
        logits[part] = dict(compact=positive, sequence=flat)
    logits["visited"]["compact"][:, :, 1] = torch.tensor([2, 1, 3, 1, 0.2, 2])[:, None]
    return tape, pack, clock, labels["control"], expected, index, logits


def test_frozen_transfer_partitions_ranks_gaps_and_ties(cohort):
    out = d.transfer(*cohort)
    json.dumps(out, allow_nan=False)
    for name in ("control", *d.SCALES):
        assert out["support"][name]["rows"] == 10
        assert (
            out["support"][name]["row_masks_sha256"]
            == cohort[4][name]["row_masks_sha256"]
        )
    for tf in d.SCALES:
        track = out["visited"][tf]
        assert list(track) == ["10", "15", "20", "25", "30", "45", "60", "120", "240"]
        assert track["10"]["scores"]["compact"]["hit_time_spearman"] is None
        row = track["15"]
        assert row["rows"] == row["forecastable"] == 6
        assert row["up"] == 2 and row["down"] == row["same_bar"] == 1
        assert row["unknown"] == row["no_hit"] == 1
        assert row["timed_hits"] == 4 and row["peak_rows"] == 5
        assert row["common"] == row["last"] == 2
        assert row["always_up"] == row["always_down"] == 1
        full, tie = row["scores"]["compact"], row["scores"]["sequence"]
        assert full["forecast_up"] == 6 and full["common_correct"] == 1
        assert full["unique_side_auc"] == full["common_side_auc"] == 1
        assert full["hit_auc"] == 1
        assert full["hit_time_spearman"] > 0
        assert tie["forecast_ties"] == 6 and tie["common_ties"] == 2
        assert tie["common_correct"] == 0 and tie["peak_atr_spearman"] is None
        assert tie["common_side_auc"] == tie["hit_auc"] == 0.5
        other = out["unvisited"][tf]["15"]
        assert other["rows"] == 4 and other["unknown"] == 1
        assert other["peak_rows"] == 2 and other["timed_hits"] == 2
        assert other["common"] == 1
        assert other["scores"]["compact"]["common_side_auc"] is None


@pytest.mark.parametrize("name", ("control", "M15", "H1"))
def test_full_scale_support_must_match_before_scoring(cohort, name):
    expected = copy.deepcopy(cohort[4])
    expected[name]["row_masks_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="TRANSFER_SUPPORT_" + name):
        d.transfer(*cohort[:4], expected, *cohort[5:])


def test_bad_indices_last_or_logits_rejected(cohort):
    tape, pack, _, _, _, index, logits = cohort
    with pytest.raises(ValueError, match="TRANSFER_OVERLAP"):
        d.transfer(*cohort[:5], dict(index, unvisited=np.array([5, 7, 8, 9])), logits)
    with pytest.raises(ValueError, match="TRANSFER_INDEX"):
        d.transfer(*cohort[:5], dict(index, visited=index["visited"][::-1]), logits)
    with pytest.raises(ValueError, match="TRANSFER_LAST"):
        d.transfer(tape, dict(pack, current_sign=np.ones(10)), *cohort[2:])
    bad = copy.deepcopy(logits)
    bad["unvisited"]["compact"][0, 0, 1] = torch.nan
    with pytest.raises(ValueError, match="TRANSFER_LOGITS"):
        d.transfer(*cohort[:6], bad)
