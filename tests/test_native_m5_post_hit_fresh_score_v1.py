"""Frozen fresh-hour readout on synthetic M5 issues only."""

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_post_hit_fresh_metrics_v1 as metrics
from gx1.audit import native_m5_post_hit_fresh_score_v1 as score
from gx1.audit import native_m5_post_hit_h1_prefix_v1 as h1_prefix
from gx1.audit import native_m5_post_hit_h1_score_v1 as h1
from gx1.audit import native_m5_post_hit_h1_t75_score_v1 as t75
from gx1.audit import native_m5_post_hit_h1_t75_equal_paths_v1 as equal_paths
from gx1.audit import native_m5_post_hit_h1_t75_equal_probe_v1 as equal_probe
from gx1.audit import native_m5_post_hit_h1_t75_equal_score_v1 as equal
from gx1.audit import native_m5_post_hit_h1_t75_first_score_v1 as first
from gx1.audit import native_m5_post_hit_h1_t75_replay_v1 as replay
from gx1.models.native_m5_fresh_first_v1 import FreshFirst, FreshTouch
from tests import test_native_m5_post_hit_ten_initial_v1 as full


@pytest.mark.parametrize(
    "job",
    [score, h1, t75, replay, equal, equal_probe, equal_paths, first],
    ids=["m5", "h1", "h1_t75", "t75_replay", "t75_equal", "t75_equal_probe", "t75_equal_paths", "t75_first"],
)
@pytest.mark.parametrize("dry", [True, False])
def test_protected_route(monkeypatch, tmp_path, dry, job):
    monkeypatch.setattr(full, "j", job)
    full.test_protected_route(monkeypatch, tmp_path, dry)


def test_h1_score_binds_own_target_and_terminals(monkeypatch):
    assert h1.NAME == "M5_FIRST_PASSAGE_POST_HIT_H1_SCORE_20261224_001"
    assert h1.ROOT == score.h.EVIDENCE / h1.NAME != score.ROOT
    assert h1.FILES == score.FILES and h1.PLAN != score.PLAN
    assert tuple(h1.TERMINALS) == ("h1fresh23r", "h1fresh24r")
    assert h1.PARENT == dict(
        path=str(score.h.EVIDENCE / score.fit.run.ROLES["h1fresh24r"] / "TERMINAL.json"),
        sha256=h1.TERMINALS["h1fresh24r"],
    )
    assert (
        h1.protocol()["target"] == h1_prefix.protocol()["side"] != score.protocol()["target"]
    )
    monkeypatch.setattr(score, "plan", lambda *, job: job)
    assert h1.plan() is h1


@pytest.mark.parametrize("wrong", ["terminal", "evaluation", "initial_result"])
def test_h1_score_rejects_m5_binding(monkeypatch, wrong):
    terminal = dict(sha256=h1.TERMINALS["h1fresh23r"])
    gates = dict(fresh_first_gate="m5", h1_first_gate="h1")
    ev = dict(
        post_hit_h1fresh23r=dict(terminal=terminal),
        post_hit_h1_initial=dict(result="h1_start"),
    )
    goal = dict(direction_program=dict(decade=gates), evidence=ev)
    tr = dict(
        post_hit_recipe=score.train.recipe(True), evaluation="h1", initial_result="h1_start"
    )
    if wrong == "terminal":
        terminal["sha256"] = score.TERMINALS["fresh23r"]
    else:
        tr[wrong] = "m5" if wrong == "evaluation" else "m5_start"
    plan = dict(full_epoch=True, trajectory=tr)
    result = dict(full_epoch=True, selection=False, scaling_authorized=False)
    folds = {"2022": dict(plan=dict(inputs=dict(archive="same")))}
    monkeypatch.setattr(score, "read", lambda ref: ref)
    monkeypatch.setattr(score.plans, "receipt", lambda *args: (plan, result, None))
    with pytest.raises(ValueError, match="FRESH_SCORE_EPOCH"):
        score.matched({}, goal, folds, {}, {}, [], job=h1)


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
    padded, calls = score.forecast(model, provider, rows, clock, shared=False, fixed=True)
    assert calls == 3 and not model._forward_hooks
    for k in control:
        np.testing.assert_array_equal(padded[k], control[k])
    x[-1, 0] += 4
    trial, _ = score.forecast(model, provider, rows, clock, shared=True)
    np.testing.assert_array_equal(trial["fresh"][:-1], control["fresh"][:-1])
    assert trial["fresh"][-1] == x[-1, 0] != control["fresh"][-1]
    model.readout.fresh = FreshTouch(9, torch.tensor([[1, 1], [1, 1]])).eval()
    model.readout.fresh.weight[0, 1] = 1
    model.readout.fresh.weight[1, 0] = -1
    for shared in (False, True):
        forecast, calls = score.forecast(model, provider, rows, clock, shared=shared)
        assert calls == 1 and not model._forward_hooks
        np.testing.assert_array_equal(forecast["fresh"], np.column_stack([x[:, 1], -x[:, 0]]))
        padded, calls = score.forecast(model, provider, rows, clock, shared=shared, fixed=True)
        assert calls == 2 and not model._forward_hooks
        for k in forecast:
            np.testing.assert_array_equal(padded[k], forecast[k])
    with pytest.raises(ValueError):
        score.forecast(model.train(), provider, rows, clock, shared=True)
    assert not model._forward_hooks


def test_h1_t75_score_rejects_wrong_distance_and_previous_head(monkeypatch):
    _, roles, tag = score._campaign(t75)
    assert roles == ("h1t7523r", "h1t7524r") and tag == "h1_t75"
    assert t75.REFERENCE["path"] == str(h1.ROOT / "TERMINAL.json")
    assert t75.FIT["sha256"] == t75.TERMINALS[roles[-1]]
    assert t75.PARENT["path"] == str(t75.h.EVIDENCE / t75.STOP / "GUARD_STOP.json")
    assert t75.NAME != t75.STOP
    assert t75.protocol()["target"] != h1.protocol()["target"]
    assert t75.protocol()["recipe"] == score.train.recipe(True, touch=True)
    gate = dict(h1_t75_fit_gate="fixed")
    ev = dict(
        post_hit_h1t7523r=dict(terminal=dict(sha256=t75.TERMINALS[roles[0]])),
        post_hit_h1_t75_initial=dict(result="smaller"),
    )
    goal = dict(direction_program=dict(decade=gate), evidence=ev)
    folds = {"2022": dict(plan=dict(inputs=dict(archive="same")))}
    result = dict(full_epoch=True, selection=False, scaling_authorized=False)
    tr = dict(post_hit_recipe=t75.protocol()["recipe"], evaluation="fixed", initial_result="smaller")
    monkeypatch.setattr(score, "read", lambda ref: ref)
    for override in (dict(initial_result="original"), dict(post_hit_recipe=score.train.recipe(True))):
        plan = dict(full_epoch=True, trajectory=dict(tr, **override))
        monkeypatch.setattr(score.plans, "receipt", lambda *args: (plan, result, None))
        with pytest.raises(ValueError, match="FRESH_SCORE_EPOCH"):
            score.matched({}, goal, folds, {}, {}, [], job=t75)


def test_t75_equal_keeps_preissued_rows_and_gates(monkeypatch):
    assert score._campaign(equal) == (equal, ("h1t75eq23r", "h1t75eq24r"), "h1_t75_equal")
    assert score._gate("h1_t75_equal") == "h1_t75_equal_fit_gate"
    assert equal.REFERENCE["path"] == str(t75.ROOT / "TERMINAL.json")
    assert equal.protocol()["equal_start"] and equal.CALLS == 1670
    assert equal.protocol()["target"] == t75.protocol()["target"]
    old = dict(rows=np.arange(3), issue=np.arange(3) * 5, shared_fresh=np.ones((3, 2)))
    monkeypatch.setattr(score.a, "load_named", lambda ref, guard, keys: old)
    p = dict(inputs=dict(previous_2022="prior"))
    assert equal.reference_logits(p, {}, "2022", old["rows"], old["issue"]) is old["shared_fresh"]
    for row, time in ((old["rows"][::-1], old["issue"]), (old["rows"], old["issue"] + 5)):
        with pytest.raises(ValueError, match="T75_EQUAL_ISSUE"):
            equal.reference_logits(p, {}, "2022", row, time)
    ok = dict(stops=[], missing=[])
    failure = dict(stops=["2024_accuracy"], missing=[])
    monkeypatch.setattr(equal.metrics, "decision", lambda *args: ok)
    monkeypatch.setattr(equal.metrics, "start_verdict", lambda pages: failure)
    fresh = dict(pages={}, months={}, bounds={}, decision=ok)
    starts = dict(pages={}, **failure)
    verdict = score.decision(fresh, ok, equal.metrics, starts)
    assert verdict["stops"] == ["start_2024_accuracy"] and verdict["status"] == "FAIL"
    with pytest.raises(ValueError, match="FRESH_SCORE_STARTS"):
        score.decision(fresh, ok, equal.metrics, dict(pages={}, **ok))


@torch.no_grad()
def test_t75_equal_probe_separates_offsets_and_direction():
    assert equal_probe.parent is equal
    head = FreshTouch(2, torch.tensor([[3, 1], [3, 1]])).eval()
    head.bias.copy_(torch.tensor([0.25, -0.25]))
    saved = np.array([[-1.0, 1.0], [-0.75, -0.75], [0.5, -0.5]])
    report = equal_probe.decompose(head, saved)
    for key, bias, values in (("up", 0.25, saved[:, 0]), ("down", -0.25, saved[:, 1])):
        side = report[key]
        assert side["prior"] == pytest.approx(-np.log(3))
        assert side["bias"] == bias and side["fixed"] == pytest.approx(side["prior"] + bias)
        assert side["residual_mean"] == pytest.approx(values.mean() - side["fixed"])
    gap = report["difference"]
    assert gap["prior"] == 0 and gap["bias"] == gap["fixed"] == 0.5
    assert gap["mean"] == pytest.approx(-1 / 3)
    assert gap["residual_mean"] == pytest.approx(-5 / 6)
    assert (gap["rows"], gap["positive"], gap["ties"]) == (3, 1, 1)
    assert (gap["residual_positive"], gap["residual_negative"]) == (1, 2)
    with pytest.raises(ValueError):
        equal_probe.decompose(head, saved * np.nan)
    with pytest.raises(ValueError):
        equal_probe.decompose(FreshTouch(2, torch.tensor([[3, 1], [2, 2]])).eval(), saved)


def test_t75_equal_paths_exchanges_only_the_selected_triple():
    output = torch.arange(256 * 2 * 3, dtype=torch.float32).reshape(256, 2, 3)
    original = output.clone()
    for slot in range(48):
        expected = original.clone()
        expected[3 + 3 * slot : 6 + 3 * slot] = original[147:150]
        result = equal_paths.exchange(output, slot)
        assert torch.equal(result, expected) and torch.equal(output, original)
    for batch, slot in ((output, -1), (output, 48), (output[:-1], 0)):
        with pytest.raises(ValueError):
            equal_paths.exchange(batch, slot)


def test_t75_equal_paths_restores_attention_after_exception():
    mha = torch.backends.mha
    initial = mha.get_fastpath_enabled()
    try:
        mha.set_fastpath_enabled(True)
        assert mha.get_fastpath_enabled()
        with pytest.raises(RuntimeError, match="interrupted"):
            with equal_paths.slow_attention():
                assert not mha.get_fastpath_enabled()
                raise RuntimeError("interrupted")
        assert mha.get_fastpath_enabled()
    finally:
        mha.set_fastpath_enabled(initial)


def test_t75_equal_paths_parallel_swaps_and_causal_donors():
    from types import SimpleNamespace

    j = equal_paths
    p = SimpleNamespace(issue_ns=np.arange(15) * (j.WEEK // 2), input_ready=np.ones(15, dtype=bool))
    p.input_ready[5] = False
    assert j.donors(p, np.array([3, 7, 13])).tolist() == [1, 4, 11]
    with pytest.raises(ValueError):
        j.donors(p, np.array([1, 7, 13]))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            names = j.probe.MODEL_NATIVE_TRAINING_SPECIALISTS
            self.backbone = SimpleNamespace(
                specialist_encoder={k: torch.nn.Identity() for k in names},
                mtf_family_encoder={k: torch.nn.Identity() for k in names},
            )
            self.readout = SimpleNamespace(fresh=lambda x, shared: torch.cat([x, -x], dim=1))

        def forward(self, value):
            parts = [m(value) for m in self.backbone.specialist_encoder.values()]
            for _ in range(5):
                parts.extend(m(value) for m in self.backbone.mtf_family_encoder.values())
            return None, sum(parts)

    x = torch.zeros(256, 1, 1)
    x[147:150] = 2
    trial, effects = j.intervene(Model().eval(), {"value": x}, True)
    assert len(effects) == 48
    assert all(row == dict(changed=3, up=2.0, down=2.0, difference=4.0) for row in effects.values())
    assert not trial[:3].any() and not trial[150:].any()
    assert (trial[3:147, 0] == 2).all() and (trial[147:150, 0] == 96).all()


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


def test_h1_recheck_uses_the_preissued_close_after_the_first_touch():
    issue = np.arange(8, dtype=np.int64) * score.hour.task.BAR
    first = np.array([[2, 4], [1, 0], [0, 1], [1, 0], [0, 0], [1, 1], [1, 0], [0, 1]])
    z = dict(
        state=np.array([3, 1, 2, 1, 0, 5, 1, 2], np.int8),
        seen=np.ones((8, 12), bool),
        first=first,
    )
    z["seen"][6, -1] = False
    logits = np.array([[1, 1], [1, -1], [1, 0], [1, 1], [1, 1], [1, 1], [1, 1], [1, -1]])
    r = h1.rechecks(issue, logits, z)
    # Issues 0 and 1 share one UP event. Recheck at 2, never at the later low.
    a, b = r["up_down"], r["down_up"]
    assert (a["origins"], a["opposite_first"], a["distinct_rechecks"]) == (3, 2, 1)
    assert a["control"] == dict(first=2, second=0, both=0)
    assert a["shared"] == dict(first=1, second=2, both=1)
    assert (b["origins"], b["in_year"], b["opposite_first"]) == (2, 1, 1)
    assert b["shared"]["both"] == 1 and b["control"]["both"] == 0
    z["seen"][2, 0] = False
    assert h1.rechecks(issue, logits, z)["up_down"]["opposite_first"] == 0
    issue[2:] += score.hour.task.BAR
    with pytest.raises(ValueError, match="H1_PAIR_TIME"):
        h1.rechecks(issue, logits, z)


def test_t75_replay_requires_exact_neighbours_and_reproduces_only_known_tie():
    a = np.array([[1e-6, 0.0]])
    sample = replay.compare(a + 1e-7, a)
    assert 0 < sample["probability_error"] < 1e-7
    item = dict(tail=sample, neighbours=sample, original_single=replay.compare(a * 0, a))
    pages = {"2024": {"control": item}}
    assert replay.decision(pages)["stops"] == ["2024_control_neighbours"]
    item["neighbours"] = replay.compare(a, a)
    assert not replay.decision(pages)["stops"]
    assert replay.decision({"2022": {"shared": item}})["stops"] == ["2022_shared_original_single"]
    for other in (-a, a * 0, a + 2e-5):
        item["tail"] = replay.compare(other, a)
        assert replay.decision(pages)["stops"] == ["2024_control_tail"]
    with pytest.raises(ValueError, match="T75_REPLAY_LOGITS"):
        replay.compare(a * np.nan, a)


def test_t75_replay_uses_only_earlier_neighbours_and_the_closest_pair():
    torch = replay.torch
    b = replay.a.B
    rows = np.arange(b, 3 * b + 5)
    history = np.arange(b)
    calls, inputs = [], []

    class Provider:
        def gather(self, indices, *, max_rows):
            assert len(indices) <= max_rows == b
            calls.append(indices.copy())
            return dict(x=indices[:, None, None])

    class Identity(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stub = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            assert not torch.is_grad_enabled()
            inputs.append(x[:, 0, 0].numpy())
            return None, x

        @property
        def readout(self):
            return self

        def fresh(self, x, shared):
            return torch.cat([x - b - 7.25, torch.zeros_like(x)], dim=1)

    expected = np.column_stack([rows - b - 7.25, np.zeros(len(rows))])
    tests, n = replay.isolate(Identity().eval(), Provider(), rows, history, expected, True)
    assert n == len(calls) == 10 and all(x["logit_error"] == 0 for x in tests.values())
    assert len(inputs[0]) == 1 and all(len(v) == b for v in inputs[1:])
    for i, batch, single in zip((0, len(rows) // 2, 7, len(rows) - 1), calls[2:9:2], inputs[1:9:2], strict=True):
        assert len(batch) == b and batch[i % b] == rows[i]
        assert np.all(np.delete(batch, i % b) < rows[0])
        assert (single == rows[i]).all()
    assert np.array_equal(inputs[-1][:5], rows[-5:])
    assert np.all(inputs[-1][5:] == rows[-5])
    with pytest.raises(ValueError, match="TOUCH_FIXED_SIZE"):
        score.fixed_touches(Identity(), Provider(), rows[:1], shared=True)


def test_ordered_first_ties_are_misses_at_both_origins():
    gap = np.array([0., 1., 0., -1.])
    up = np.array([False, True, True, False])
    old = metrics.arm(gap, up, np.arange(4))
    new = metrics.arm(gap, up, np.arange(4), strict=True)
    assert old["correct"] == 3 and new["correct"] == 2 and new["ties"] == 2
    assert new["recall_down"] == new["recall_up"] == new["balanced"] == 0.5
    assert new["support"]["down"]["calls"]["n"] == 1
    assert new["reliability"]["down"]["call_bias"] == -0.25
    issue = np.arange(4) * first.turns.BAR
    targets = dict(seen=np.ones((4, 12), bool), state=np.array([2, 1, 2, 1]),
                   first=np.array([[0, 1], [1, 0], [0, 1], [1, 0]]))
    pairs = h1.rechecks(issue, np.column_stack((gap, gap)), targets, strict=True)
    assert pairs["up_down"]["shared"] == dict(first=1, second=0, both=0)
    assert pairs["down_up"]["shared"] == dict(first=0, second=1, both=0)


def test_ordered_first_fixed_padding_rejects_cross_row_leak(monkeypatch):
    model, provider, _, clock = full.synthetic()
    model.readout.fresh = FreshFirst(9, torch.tensor([1, 1])).eval()
    rows = np.arange(len(clock))
    monkeypatch.setattr(score, "fixed_touches",
                        lambda model, provider, rows, shared, pad_index=0: np.full(len(rows), pad_index))
    with torch.no_grad(), pytest.raises(ValueError, match="FIRST75_PADDING_INVARIANCE"):
        score.forecast(model, provider, rows, clock, shared=True, fixed=True)


def test_ordered_first_binds_actual_campaign_and_frozen_references():
    assert score._campaign(first) == (first, ("h1t75f23r", "h1t75f24r"), "h1_t75_first")
    assert score._gate("h1_t75_first") == "h1_t75_first_fit_gate"
    assert first.protocol()["fixed_first"] and first.CALLS == 1676
    assert first.protocol()["recipe"] == score.train.recipe(True)
    assert first.protocol()["target"] != h1.protocol()["target"]
    assert first.PARENT["sha256"] == first.TERMINALS["h1t75f24r"]


def test_ordered_first_requires_both_benchmarks_and_latest_window():
    def panel():
        shared = dict(accuracy=.53, balanced=.53, up_bias=.01, recall_up=.53, recall_down=.53, supported=True)
        old = dict(accuracy=.51, balanced=.51, up_bias=.02, recall_up=.5, recall_down=.52, supported=True)
        pair = dict(n=100, shared=6, net=5, delta=dict(lo=.001))
        return dict(shared=shared, reference=old, first=dict(delta=dict(lo=.005)),
                    pairs=dict(turns=pair.copy(), continuation=pair.copy()))
    pages = {y: {name: panel() for name in ("equal", "net")} for y in score.pool.WINDOWS}
    assert first.benchmark_gate(pages)["stops"] == []
    pages["pooled"]["equal"]["first"]["delta"]["lo"] = 0
    pages["2024"]["net"]["pairs"]["turns"]["shared"] = 5
    pages["2024"]["net"]["shared"]["recall_down"] = .51
    pages["2024"]["equal"]["pairs"]["continuation"]["shared"] = 4
    result = first.benchmark_gate(pages)
    assert result["stops"] == ["2024_equal_continuation", "2024_net_recall_down", "2024_net_turns", "pooled_equal_interval"]
    pages["2024"]["net"]["pairs"]["turns"]["delta"] = None
    assert first.benchmark_gate(pages)["missing"] == ["2024_net_turns"]

def test_ordered_first_reconciles_prior_hour_and_marginal_on_the_same_clocks(monkeypatch):
    # Each fold has two disjoint runs of consecutive M5 issues and a gap between them.
    arrays, masks, logits, targets, old, pairs, pages = {}, {}, {}, {}, {}, {}, {}
    times, closes = [], []
    for y in first.score.metrics.YEARS:
        lo = first.score.a.base.year_bounds(int(y))[0]
        issue = lo + (np.r_[np.arange(20), np.arange(20) + 60 * 288] + 12) * first.turns.BAR
        # Gap boundaries have no known side, and linked clocks must be inside this year.
        state = np.tile([1, 2, 2, 1], 10)
        state[[19, 39]] = 0
        z = targets[y] = dict(seen=np.ones((40, 12), bool), state=state,
                               first=np.column_stack((state == 1, state == 2)).astype(int))
        old[y] = np.column_stack((np.ones(40), np.zeros(40)))
        logits[y] = np.column_stack((-np.ones(40), np.where(state == 1, 1., -1.)))
        pairs[y] = h1.rechecks(issue, np.stack((old[y], old[y]), 1), z, marginal=True)
        times.append(issue)
        closes.append(np.arange(40) + 100.)
        arrays[y] = dict(issue=issue, rows=np.arange(40) + 40 * (len(times) - 1))
        masks[y] = dict(all=np.ones(40, bool))
    # Net is positive when twelve consecutive moves are available.
    prices = np.tile(np.concatenate(closes)[:, None], (1, 4))
    for key, n in (("2022", 1), ("2023", 1), ("2024", 1), ("pooled", 3)):
        pages[key] = dict(contexts=dict(all=dict(first=[14 * n, 6 * n, 6 * n])))
    monkeypatch.setattr(first, "read", lambda r: r)
    p = dict(h1_t75_equal_score=dict(rolling_pairs=pairs), h1_t75_turns=dict(pages=pages))
    bench = first.compare(p, arrays, masks, logits, targets, old, np.concatenate(times), prices)
    report = bench["pages"]["pooled"]
    assert report["net"]["first"]["n"] == 42 and report["equal"]["first"]["n"] == 114
    assert report["net"]["first"]["shared"] == 42 and report["equal"]["first"]["shared"] == 114
    assert report["net"]["pairs"]["turns"]["shared"] == 18
    assert report["net"]["pairs"]["continuation"]["shared"] == 18
    assert "2024_net_support" in bench["decision"]["missing"]
    assert "2022_matched_calls" in bench["decision"]["missing"]
    first.h.encoded(bench)
    pages["2022"]["contexts"]["all"]["first"][0] += 1
    with pytest.raises(ValueError, match="FIRST75_GROUP"):
        first.compare(p, arrays, masks, logits, targets, old, np.concatenate(times), prices)
