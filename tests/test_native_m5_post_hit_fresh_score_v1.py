"""Frozen fresh-hour readout on synthetic M5 issues only."""

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_post_hit_fresh_metrics_v1 as metrics
from gx1.audit import native_m5_post_hit_fresh_score_v1 as score
from gx1.models.native_m5_fresh_first_v1 import FreshFirst
from tests import test_native_m5_post_hit_ten_initial_v1 as full


@pytest.mark.parametrize("dry", [True, False])
def test_protected_route(monkeypatch, tmp_path, dry):
    monkeypatch.setattr(full, "j", score)
    full.test_protected_route(monkeypatch, tmp_path, dry)


@torch.no_grad()
def test_frozen_forecast_uses_current_m5_and_preserves_old_outputs(monkeypatch):
    model, provider, _, clock = full.synthetic()
    model.width = 9
    rows = np.arange(len(clock))
    x = provider.gather(rows, max_rows=256)["seq_x"]
    provider.gather = lambda rows, max_rows: {"seq_x": x[rows]}

    def forward(seq_x):
        hidden = seq_x[:, None] + torch.arange(5)[None, :, None]
        return model.readout(seq_x), hidden

    monkeypatch.setattr(model, "forward", forward)
    reference, _ = score.scored.forecast(model, provider, rows, clock, short=True)
    model.readout.fresh = FreshFirst(9, torch.tensor([1, 1])).eval()
    model.readout.fresh.weight[0, 0] = 1
    control, calls = score.forecast(model, provider, rows, clock, shared=False)
    assert calls == 1 and not model._forward_hooks
    for key, value in reference.items():
        np.testing.assert_array_equal(control[key], value)
    assert control["fresh"].dtype == np.float64
    np.testing.assert_array_equal(control["fresh"], x[:, 0])
    x[-1, 0] += 4
    trial, _ = score.forecast(model, provider, rows, clock, shared=True)
    np.testing.assert_array_equal(trial["fresh"][:-1], control["fresh"][:-1])
    assert trial["fresh"][-1] == x[-1, 0] != control["fresh"][-1]
    with pytest.raises(ValueError):
        score.forecast(model.train(), provider, rows, clock, shared=True)
    assert not model._forward_hooks


def test_only_complete_unique_firsts_and_strict_up_calls():
    state = np.arange(-1, 6)
    gap = np.array([50, 50, 1, 0, -1, -1, 50]) * np.log(3)
    panel = metrics.panel(
        state, np.column_stack([gap, gap]), 0.5, np.zeros(7, int), np.arange(7)
    )
    assert (panel["incomplete"], panel["n"], panel["up"], panel["down"]) == (1, 4, 2, 2)
    assert panel["occurrence"] == {"up": 4, "down": 4}
    arm = panel["shared"]
    assert (arm["calls_up"], arm["ties"], arm["up_bias"]) == (1, 1, -0.25)
    assert (arm["recall_up"], arm["recall_down"], arm["balanced"]) == (0.5, 1.0, 0.75)
    assert arm["brier"] == pytest.approx(0.234375)
    assert arm["ece"] == pytest.approx(0.3125)
    assert panel["prior"]["brier"] == pytest.approx(0.25)
    assert not panel["supported"]


def test_support_and_precommitted_stops():
    state = np.tile([1, 2, 3, 4], 100)
    past = np.tile([-1, -1, 1, 1], 100)
    logits = np.tile([[1.0, 2.0], [-1.0, -2.0], [1.0, 2.0], [1.5, -2.0]], (100, 1))
    week = np.repeat(np.arange(8), 50)
    good = metrics.panel(state, logits, 0.5, past, week)
    assert good["supported"] and good["control"]["calls_up"] == 300
    assert all(
        v["supported"] and v["up"] == v["down"] == 100 for v in good["after"].values()
    )
    assert good["after"]["up"]["opposite"] == 200
    assert good["after"]["down"]["opposite"] == 100
    assert not metrics.panel(state[2:], logits[2:], 0.5, past[2:], week[2:])[
        "supported"
    ]
    short = metrics.panel(state, logits, 0.5, past, week % 7)
    assert not short["supported"]
    years = ("2022", "2023", "2024")
    pages = {y: {"all": good} for y in (*years, "pooled")}
    months = {f"{y}-{m:02d}": good for y in years for m in range(1, 13)}
    weights = metrics.blocks.draws(8, np.random.default_rng(7), 16)
    bounds = metrics.paired_bounds(
        state, logits, np.full(len(state), 0.5), week, weights
    )
    for loss in ("brier", "log_loss"):
        for target, suffix in (("prior", "_vs_prior"), ("control", "")):
            assert bounds[loss + suffix]["point"] == pytest.approx(
                good["shared"][loss] - good[target][loss]
            )
    assert metrics.decision(pages, months, bounds)["status"] == "TRAIN_ONLY"
    for name in bounds:
        bad = {**bounds, name: dict(upper95=0.0)}
        assert metrics.decision(pages, months, bad)["status"] == "FAIL"
    past[-1] = 0
    thin = metrics.panel(state, logits, 0.5, past, week)
    assert thin["supported"] and not thin["after"]["up"]["supported"]
    pages["2023"]["all"] = thin
    assert metrics.decision(pages, months, bounds)["status"] == "UNRESOLVED"
    pages["2023"]["all"] = short
    assert metrics.decision(pages, months, bounds)["status"] == "UNRESOLVED"


def test_old_heads_may_tie_but_must_not_deteriorate():
    side = score.scored.score.binary(np.array([1.0, -1.0]), np.array([True, False]))
    path = dict(first_n=2, ordered_n=2, competing_nll=0.4, opposite_brier=[0.1, 0.1])
    direction = dict(history=side, recent=side, history_prior=side)
    report = dict(direction=direction, path=dict(history=path, recent=path))
    pages = {
        y: dict(all=dict(report=report)) for y in ("2022", "2023", "2024", "pooled")
    }
    months = {f"{y}-01": report for y in (2022, 2023, 2024)}
    holm = dict(worsening=[], cells={})
    good = score.preserve(pages, months, holm)
    assert not good["stops"] and not good["missing"]
    for drift in (
        dict(competing_nll=0.41),
        dict(opposite_brier=[0.11, 0.1]),
        dict(opposite_brier=[0.1, 0.11]),
    ):
        report["path"]["history"] = dict(path, **drift)
        assert score.preserve(pages, months, holm)["stops"]
    report["path"]["history"] = path
    direction["history"] = dict(side, brier=side["brier"] + 0.001)
    assert score.preserve(pages, months, holm)["stops"]
    direction["history"] = side
    holm["worsening"] = [["2024", "trend", "brier"]]
    assert score.preserve(pages, months, holm)["stops"]
