"""Only synthetic clocks, rows and logits are used in these tests."""

from copy import deepcopy
import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_compact_timing_v1 as t
from tests.test_native_m5_passage_compact_m5_v1 import make_model


def toy():
    p = np.array([0.7, 0.35, 0.6, 0.8, 0.15, 0.4])
    z = np.log(p / (1 - p))
    up = np.array([True, False, True, False, True, False])
    lead = np.array([2, 2, 2, 3, 12, 5])
    base = dict(original=t.dm.forecast_stats(z, up), rows=len(up), up=int(up.sum()))
    return p, z, up, lead, base


def test_first_and_later_must_use_one_retrospective_level():
    p, z, up, lead, base = toy()
    split = t.month(z, up, lead, base["original"])
    assert t.validate(split, base)
    gain = np.square(p.mean() - up) - np.square(p - up)
    for name, ids in (("first", lead == 2), ("later", lead > 2)):
        assert split[name]["gain_sum"] == pytest.approx(gain[ids].sum())
        assert split[name]["score"]["brier"] == pytest.approx(
            np.mean(np.square(p[ids] - up[ids]))
        )
        assert split[name]["gain_sum"] != pytest.approx(
            (np.square(p[ids].mean() - up[ids]) - np.square(p[ids] - up[ids])).sum()
        )
    changed = t.month(z, up, lead[::-1], base["original"])
    assert changed != split
    assert t.validate(changed, base)


@pytest.mark.parametrize("bad", [1, 0, 13, 288, 2.5])
def test_bad_lead(bad):
    _, z, u, lead, base = toy()
    with pytest.raises(ValueError, match="TIMING_ORIGINAL"):
        t.month(z, u, np.r_[bad, lead[1:]], base["original"])


@pytest.mark.parametrize("case", ["score", "count", "sum", "loss", "call"])
def test_reconciliation_stops_on_changed_result(case):
    _, z, u, lead, base = toy()
    with pytest.raises(ValueError, match="TIMING_"):
        out = t.month(-z if case == "score" else z, u, lead, base["original"])
        if case == "count":
            out["later"]["rows"] += 1
        if case == "call":
            out["first"]["score"]["positive"] += 1
        if case == "sum":
            out["later"]["cross_sum"] += 0.01
        if case == "loss":
            out["first"]["score"]["brier"] += 0.01
        t.validate(out, base)


def test_empty_late_group_does_not_get_an_auc():
    _, z, u, lead, base = toy()
    split = t.month(z, u, np.full_like(lead, 2), base["original"])
    assert t.validate(split, base)
    assert split["later"]["score"]["auc"] is None
    assert split["later"]["rows"] == 0 and split["later"]["gain_sum"] == 0
    with pytest.raises(ValueError, match="TIMING_SUPPORT"):
        t.aggregate({"2021-02": split}, "later")


def test_calendar_keeps_partial_first_quarter_and_same_draws():
    _, z, u, lead, base = toy()
    row = t.month(z, u, lead, base["original"])
    months = {k: deepcopy(row) for k in t.m.b.MONTHS[1:]}
    months["2021-02"] = t.month(z, u, lead[::-1], base["original"])
    summary = t.summarize(months)
    assert summary["first"]["rows"] == 47 * 3
    assert summary["first"]["years"]["2021"]["rows"] == 11 * 3
    assert summary["later"]["years"]["2023"]["rows"] == 12 * 3
    total = sum(v["gain_sum"] for v in row.values()) / 6
    assert summary["combined_interval"] == pytest.approx([total, total])
    assert sum(summary[g]["contribution"] for g in t.GROUPS) == pytest.approx(total)
    del months["2022-07"]
    with pytest.raises(ValueError, match="TIMING_MONTHS"):
        t.summarize(months)


@torch.no_grad()
def test_score_at_hour_never_needs_a_label_and_preserves_partial_batch():
    model = make_model()
    values = np.zeros((517, t.a.base.WIDTH), np.float32)
    values[:, 4] = np.arange(517) / 517
    clock = torch.ones(517, 288, dtype=torch.bool)
    clock[1, :] = False
    out, calls = t.predict(model, {"values": values}, clock, [1], "cpu")
    assert calls == 2 and np.array_equal(out["index"], np.r_[0:256, 512:517])
    wanted = []
    for ids in (slice(0, 256), slice(512, 517)):
        logits = model(torch.from_numpy(values[ids]))
        scores, _ = t.dm.issue_scores(logits, clock[ids])
        wanted.append(scores[:, t.dm.side.MINUTES.index(60)])
    assert np.array_equal(out["score"], np.concatenate(wanted), equal_nan=True)
    assert np.isnan(out["score"][1])
