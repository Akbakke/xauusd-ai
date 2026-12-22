"""Synthetic invariants for clock-matched marginal head transfer."""

import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_clock_grad_v1 as j
from tests import test_native_m5_post_hit_ten_initial_v1 as full


@pytest.mark.parametrize("dry", [True, False])
def test_exact_route(monkeypatch, tmp_path, dry):
    monkeypatch.setattr(full, "j", j)
    full.test_protected_route(monkeypatch, tmp_path, dry)


@pytest.mark.parametrize("year", j.YEARS)
def test_maturity_embargo_and_year_end(year):
    lo, hi = (j.pair.init.warm.cut_ns(i) for i in (year, year + 1))
    t = np.arange(lo, hi - j.DAY, j.DAY // 288)
    ranges = list(j.schedule(t, year))
    assert len(ranges) == 26
    previous = lo - 1
    for a, b in ranges:
        assert previous < t[a.start] < t[a.stop - 1] + j.DAY < t[b.start]
        previous = t[b.stop - 1] + j.DAY
    assert previous < hi
    with pytest.raises(ValueError, match="EMBARGO"):
        list(j.schedule(t[:100], year))


def test_pair_degree_without_outcomes_and_exact_three_way_gradient():
    issue = j.pair.init.warm.cut_ns(2024) + np.arange(6) * j.DAY + 8 * j.DAY // 24
    edges = j.capacity(issue, np.array([True] * 5 + [False]), np.array([1, 1, 1, 1, -1, 1]))
    assert len(edges[0]) == 6 and np.allclose(edges[2], 1 / 3)
    x = torch.tensor([[i, 1.0] for i in range(6)], dtype=torch.float64)
    s = np.array([1, 2, 0, -1, 2, -1])
    theta = torch.tensor([[0.1, -0.2], [0.3, 0.1], [-0.2, 0.3]], dtype=torch.float64, requires_grad=True)
    logits = x @ theta.T
    prob = logits.softmax(-1).detach().numpy()
    main, extra, report = j.gradients(x, prob, s, edges)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor(s), ignore_index=-1, reduction="sum")
    gap = logits[:, 1] - logits[:, 2]
    aug = 2 * torch.nn.functional.softplus(gap[1] - gap[0]) / 3
    expected = torch.autograd.grad((loss + aug) / (6 * 288), theta)[0]
    torch.testing.assert_close(main + extra, expected, atol=1e-14, rtol=0)
    assert (
        report["opposite"] == 1
        and report["rows"] == 2
        and report["effective_weight"] == pytest.approx(1 / 3)
    )
    assert not extra[0].any() and not extra[:, -1].any() and theta.grad is None
    s[s == 2] = 1
    _, empty, r = j.gradients(x, prob, s, edges)
    assert r["opposite"] == 0 and not empty.any()


def test_adam_displacements_do_not_change_parameters_or_moments():
    gen = torch.Generator().manual_seed(17)
    theta = torch.randn((3, 7), generator=gen) * 0.1
    m = torch.randn((3, 7), generator=gen) * 1e-5
    v = m.square() + 1e-9
    original = [t.clone() for t in (theta, m, v)]
    x = torch.randn((10, 7), generator=gen, dtype=torch.float64)
    g = torch.randn((3, 7), generator=gen) * 1e-5
    d = torch.zeros_like(g)
    d[1, 0] = 1e-4
    d[2, 0] = -1e-4
    a, b, deriv = j.effects((theta, m, v, 831), x, g, d)
    assert not np.array_equal(a, b)
    torch.testing.assert_close(torch.from_numpy(deriv), -2 * x[:, 0] * d[1, 0].double())
    for old, new in zip(original, (theta, m, v), strict=True):
        assert torch.equal(old, new)
    with pytest.raises(ValueError, match="HEAD_NORM"):
        j.effects((theta, m, v, 831), x, g + 1, d)


def test_full_synthetic_year_probe_changes_do_not_touch_source(monkeypatch):
    rng = np.random.default_rng(45)
    t = np.arange(j.pair.init.warm.cut_ns(2024), j.pair.init.warm.cut_ns(2025) - j.DAY, j.DAY // 24)
    n = len(t)
    x = torch.from_numpy(np.column_stack([rng.normal(size=(n, 4)), np.ones(n)]))
    raw = rng.normal(size=n) / 50
    y = rng.integers(1, 3, n)
    logits = np.column_stack([np.full(n, -5.0), raw, np.zeros(n)])
    prob = np.exp(logits)
    d = dict(
        issue=t,
        context=np.ones((n, 5, 3)),
        issued=np.ones(n, bool),
        side=y,
        probs=prob / prob.sum(1, keepdims=True),
        recent=raw,
        history=raw.copy(),
        pcontrast=raw.copy(),
        recent_prior=np.zeros(n),
        state=rng.integers(1, 7, n),
    )
    state = (torch.zeros(3, 5), torch.zeros(3, 5), torch.full((3, 5), 1e-9), 554)
    with torch.no_grad():
        probe, plans = j.transfer(d, x, state, 2024)
        assert len(plans) == 26
        _, idx = next(j.schedule(t, 2024))
        y[idx] = 3 - y[idx]
        changed, later = j.transfer(d, x, state, 2024)
    for k in ("trial", "control", "original"):
        assert np.array_equal(probe[k], changed[k])
    assert plans[0]["opposite"] == later[0]["opposite"]
    page = j.summary(probe, j.blocks.draws(26, rng, 30))
    assert page["support"]["trial"]["supported"]
    assert set(page["scores"]) == {"original", "control", "trial", "pcontrast", "history", "recent_prior"}
    assert set(page["delta"]) == set(j.previous.METRICS)
    assert page["rows"] == 26 * 6 * 24
    verify_serialization(page, plans, probe)


def verify_serialization(page, plans, probe):
    import json

    assert all(type(v["source_rows"]) is int and v["source_rows"] == 144 for v in plans)
    pages = {k: page for k in j.pool.WINDOWS}
    months = {}
    for m, sl in j.w._issue_months(probe["issue"], 2024).items():
        mask = probe["side"][sl] > 0
        months[m] = {
            k: j.scored.score.binary(probe[k][sl][mask], probe["side"][sl][mask] == 1)
            for k in ("original", "control", "trial")
        }
    result = dict(pages=pages, cycles={"2024": plans}, decision=j.verdict(pages), months=months)
    assert json.loads(j.h.encoded(result)) == result
    plans[0]["source_rows"] = np.int64(plans[0]["source_rows"])
    with pytest.raises(TypeError, match="int64"):
        j.h.encoded(result)


def test_second_plan_is_distinct_from_sealed_predecessor():
    assert j.PARENT_NAME.endswith("_001") and j.NAME.endswith("_002")
    assert j.PARENT["path"] == str(j.h.EVIDENCE / j.PARENT_NAME / "TERMINAL.json")
    assert j.PARENT_NAME != j.previous.NAME
    assert j.REFERENCE["path"] == str(j.previous.ROOT / "TERMINAL.json")


def test_readout_moments_use_parameter_names_and_exact_lead(monkeypatch):
    import json
    from types import SimpleNamespace

    keys = ("close_bias", "close_weight")
    rows = j.H * 3
    manifest = dict(owners={"sequence": ["readout." + k for k in keys]}, cursor=276, contract={})
    payload = {"manifest": np.frombuffer(json.dumps(manifest).encode(), dtype=np.uint8)}
    head = SimpleNamespace()
    for i, key in enumerate(keys):
        values = np.arange(rows, dtype=np.float32)
        if i:
            values = np.repeat(values[:, None], 128, axis=1)
        setattr(head, key, torch.from_numpy(values))
        payload["sequence_model_readout__" + key] = values
        prefix = f"sequence_adam_{i}_"
        payload[prefix + "step"] = np.array(276.0)
        payload[prefix + "exp_avg"] = values + 100 * i
        payload[prefix + "exp_avg_sq"] = np.square(values)
    checkpoint = j.pair.pcfit.source(2022)[0].CHECKPOINT
    arm = dict(steps=276, key="2022_recent", plan="plan", result="result")
    records = dict(plan=dict(trajectory={}), result=dict(outputs={checkpoint: dict(array_headers=payload)}))
    monkeypatch.setattr(j, "read", records.__getitem__)
    monkeypatch.setattr(j.a, "load_named", lambda binding, guard, fields: payload)
    fold = dict(arms=dict(recent=arm), weights=dict(recent=j.w.digest(payload)))
    args = (dict(inputs={"2022_recent_final": None}), {}, fold, 2022, SimpleNamespace(readout=head))
    theta, first, second, step = j.state(*args)
    assert step == 276 and theta.shape == (3, 129)
    assert first[0, 0] == 133 and first[-1, -1] == 35 and second[1, 7] == 34**2
    payload["sequence_adam_0_step"] = np.array(275.0)
    fold["weights"]["recent"] = j.w.digest(payload)
    with pytest.raises(ValueError, match="CLOCK_GRAD_OWNER"):
        j.state(*args)


def test_all_years_and_ordered_events_must_hold():
    def window():
        return dict(
            support={k: dict(supported=True) for k in ("trial", "control")},
            subsets={k: dict(up=0.7, down=0.7, ordered=0.7) for k in ("control", "trial")},
            delta={
                k: dict(point=1, lo=0.1, hi=2)
                if k in ("auc", "balanced")
                else dict(point=-1, lo=-2, hi=-0.1)
                for k in j.previous.METRICS
            },
        )

    pages = {k: window() for k in j.pool.WINDOWS}
    assert not j.verdict(pages)["stops"]
    pages["2022"]["subsets"]["trial"]["ordered"] += 1e-10
    pages["2024"]["delta"]["auc"]["lo"] = 0.0
    pages["pooled"]["delta"]["log_loss"] = None
    assert j.verdict(pages)["stops"] == ["2022_ordered", "2024_auc_interval", "pooled_log_loss_unknown"]
