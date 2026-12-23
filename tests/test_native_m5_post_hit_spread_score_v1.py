"""Frozen comparison safeguards on synthetic data only."""

import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_spread_score_v1 as j
from tests import test_native_m5_post_hit_ten_initial_v1 as full


@pytest.mark.parametrize("dry", [True, False])
def test_protected_route(monkeypatch, tmp_path, dry):
    monkeypatch.setattr(full, "j", j)
    full.test_protected_route(monkeypatch, tmp_path, dry)


@torch.no_grad()
def test_companion_forecast():
    model, provider, _, clock = full.synthetic()
    rows = np.arange(len(clock))
    model.readout.close_bias.view(-1, 3)[0, 1] = 0.25
    model.readout.close_bias.view(-1, 3)[1, 2] = 0.5
    control, _ = j.scored.forecast(model, provider, rows, clock)
    pred, _ = j.scored.forecast(model, provider, rows, clock, short=True)
    old = {k.replace("history", "recent"): v.copy() for k, v in control.items()}
    old["recent_prior"] = np.zeros(len(rows))
    j.verify_control(old, pred, 0)
    assert np.allclose(pred["short"], [0.25, -0.5], rtol=0, atol=1e-7)
    old["recent_first"][0, 0] += 1e-10
    with pytest.raises(ValueError, match="SPREAD_CONTROL_DRIFT"):
        j.verify_control(old, pred, 0)


def test_short_maturity_and_ties():
    d = dict(
        short_side=np.array([[1, 2], [2, 1], [-1, 2], [0, 0]]),
        control_short=np.array([[0, -1], [-1, 1], [1, -1], [1, -1]]),
        spread_short=np.array([[1, -1], [-1, 1], [1, 1], [1, -1]]),
    )
    z = j.short_report(d)
    assert z["5"]["history"]["n"] == 2 and z["5"]["recent"]["ties"] == 1
    assert z["5"]["recent"]["balanced"] == 0.5 and z["5"]["history"]["balanced"] == 1
    assert z["10"]["history"]["balanced"] == 0.75 and z["10"]["recent"]["balanced"] == 1


def test_locked_gates():
    y = np.array([True, True, False, False])
    left = j.scored.score.binary(np.array([1.0, 1.0, -1.0, -1.0]), y)
    right = j.scored.score.binary(np.array([1.0, 1.0, 1.0, -1.0]), y)
    path = dict(first_n=4, ordered_n=4, competing_nll=0.5, opposite_brier=[0.1, 0.1])
    d = dict(history=left, recent=right, history_prior=right)
    report = dict(direction=d, path=dict(history=path, recent=path))
    months = {str(y) + "-01": report for y in j.YEARS}
    group = dict(report=report, support={k: dict(supported=True) for k in j.ARMS})
    pages = {k: dict(all=group) for k in j.pool.WINDOWS}
    short = {k: {"5": d, "10": d} for k in pages}
    holm = dict(cells={}, worsening=[])
    assert j.decision(pages, months, short, holm)["status"] == "TRAIN_ONLY"
    short["2024"]["5"] = dict(history=right, recent=left)
    assert j.decision(pages, months, short, holm)["stops"] == ["2024_short_5"]
    short["2024"]["5"] = d
    report["path"]["history"] = dict(path, opposite_brier=[0.11, 0.1])
    assert j.decision(pages, months, short, holm)["stops"] == [
        "2024_up_down",
        "pooled_up_down",
    ]
    report["path"]["history"] = path
    holm["worsening"] = [["2023", "session", "brier"]]
    assert j.decision(pages, months, short, holm)["stops"] == ["holm_worsening"]
    holm.update(worsening=[], cells={"2022": {"g": {"brier": None}}})
    assert j.decision(pages, months, short, holm)["status"] == "INCONCLUSIVE"


def test_paired_pipeline(monkeypatch):
    arrays, masks = {}, {}
    for y in j.YEARS:
        lo, hi, _ = j.a.base.year_bounds(y)
        n = 720
        issue = np.linspace(lo, hi - 1_000_000, n, dtype=np.int64)
        gap = np.tile([-0.2, 0.2, 0.2, -0.2], n // 4)
        side = np.tile([2, 1, 2, 1], n // 4)
        data = dict(
            issue=issue,
            side=side,
            issued=np.ones(n, bool),
            state=np.zeros(n, int),
            event=np.zeros(n, int),
            short_side=np.column_stack([side, side]),
            history_prior=gap * 0,
            recent_prior=gap * 0,
            pcontrast=gap,
            spread_short=np.column_stack([gap, gap]),
            control_short=np.column_stack([gap, gap]),
        )
        for k in j.ARMS:
            data[k] = gap
            data[k + "_first"] = np.full((n, 4), 0.25)
            data[k + "_turn"] = np.full((n, 2), 0.1)
        arrays[str(y)] = data
        masks[str(y)] = dict(all=data["issued"])
    count, adjust = j.holm.risk_counts, j.holm.adjust
    monkeypatch.setattr(
        j.holm, "risk_counts", lambda x, y: count(x, y, draws=j.blocks.DRAWS)
    )
    monkeypatch.setattr(
        j.holm, "adjust", lambda x, y: adjust(x, y, draws=j.blocks.DRAWS)
    )
    out = j.compare(arrays, masks)
    assert out["decision"]["status"] == "REJECT"
    assert len(out["months"]) == 36 and out["holm"]["family"] == 20
    assert out["delta"]["pooled"]["balanced"]["point"] == 0
