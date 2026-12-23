"""Consistency checks for the frozen incoming AdamW control."""

import numpy as np
import torch
import pytest
from gx1.audit import native_m5_post_hit_clock_moments_v1 as j


def test_marginal_equivalence_and_mask():
    rng = np.random.default_rng(23)
    x = torch.from_numpy(np.column_stack([rng.normal(size=(144, 5)), np.ones(144)]))
    target = rng.integers(-1, 3, 144)
    prob = rng.dirichlet([1, 3, 3], len(target))
    edges = np.arange(72), np.arange(72, 144), np.ones(72)
    g, _, _ = j.prior.gradients(x, prob, target, edges)
    torch.testing.assert_close(j.marginal(x, prob, target), g, rtol=0, atol=1e-14)
    assert not j.marginal(x, prob, np.full_like(target, -1)).any()


def test_zero_gradient_is_not_noop_with_incoming_moment():
    x = torch.eye(3, dtype=torch.float64)
    zero = torch.zeros((3, 3), dtype=torch.float32)
    m = zero.clone()
    m[1, 2] = 1e-4
    v = m.square()
    state = (zero, m, v, 831)
    delta = j.proposal(state, zero, x)
    assert delta[2] < 0 and delta[0] == delta[1] == 0
    assert not j.proposal((zero, zero, v, 831), zero, x).any()
    assert j.proposal((zero, zero, v, 831), m, x)[2] < 0
    assert m[1, 2].item() == pytest.approx(1e-4)


def test_report_and_additive_differences():
    rng = np.random.default_rng(712)
    ids = np.repeat(np.arange(26), 60)
    n = len(ids)
    d = {k: rng.normal(size=n) for k in (*j.KEYS, "history", "pcontrast", "recent_prior")}
    d.update(week=ids, state=rng.integers(1, 7, n), side=rng.integers(-1, 3, n))
    page = j.report(d, j.blocks.draws(26, rng, 32))
    j.verify(page["scores"], dict(original=page["scores"]["original"], control=page["scores"]["ordinary"]))
    for k in j.prior.previous.METRICS:
        a, b, c = (page["changes"][key]["delta"][k]["point"] for key in ("carry", "current", "total"))
        assert abs(a + b - c) < 1e-12
    j.h.encoded(page)
    assert j.decision({k: page for k in j.pool.WINDOWS})["status"] == "FAIL"
    with pytest.raises(ValueError, match="CARRY_REPLAY"):
        j.verify(page["scores"], dict(original=page["scores"]["original"], control=page["scores"]["carry"]))


def test_centered_contrast_preserves_unknown_and_equality_derivatives():
    rng = np.random.default_rng(91)
    side = np.array([1, 1, 2, 1, 0, -1])
    prob = rng.dirichlet([2, 3, 5], len(side))
    x = torch.eye(len(side), dtype=torch.float64)
    ordinary = j.marginal(x, prob, side)
    before = ordinary.clone()
    step, rec = j.centered_step(x, prob, side, ordinary)
    # Differentiate the conditional loss through deviations from the source mean gap.
    logits = torch.from_numpy(prob).log().requires_grad_()
    eq = torch.logsumexp(logits[:, 1:], 1) - logits[:, 0]
    known = side >= 0
    active = side > 0
    gap = logits[active, 1] - logits[active, 2]
    mean = gap.mean()
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    loss = bce(eq[known], torch.from_numpy(active[known]).double(), reduction="sum")
    loss += bce(gap - mean + mean.detach(), torch.from_numpy(side[active] == 1).double(), reduction="sum")
    expected = torch.autograd.grad(loss / (len(side) * j.prior.H), logits)[0].T
    torch.testing.assert_close(step, expected, rtol=0, atol=1e-15)
    assert torch.equal(before, ordinary) and torch.equal(step[0], before[0])
    assert torch.equal(step[:, -2:], ordinary[:, -2:]) and not step[:, -1].any()
    assert rec["pairs"] == 4 and rec["shift_norm"] > 0 and rec["derivative_error"] < 1e-15
    assert not torch.equal(step, ordinary)
    with pytest.raises(ValueError, match="CENTER_DERIVATIVE"):
        j.centered_step(x, prob, side, ordinary + 1e-3)
    for bad in (np.full_like(side, -1), np.maximum(side, 0).clip(max=1), np.array([1, 2, 2, 0, -2, 0])):
        with pytest.raises(ValueError, match="CENTER_SUPPORT"):
            j.centered_step(x, prob, bad, ordinary)


def test_centered_trial_rejects_lost_recall_even_if_joint_accuracy_improves():
    rng = np.random.default_rng(304)
    ids = np.repeat(np.arange(26), 60)
    n = len(ids)
    truth = np.tile([1, 2], n // 2)
    d = {k: rng.normal(size=n) for k in ("original", "history", "pcontrast", "recent_prior")}
    d.update(week=ids, state=rng.integers(1, 7, n), side=truth, issued=np.ones(n, bool))
    d["control"] = np.where(truth == 1, 0.1, np.where(ids % 3, 0.2, -0.1))
    d["trial"] = np.where((truth == 1) & (ids != 0), 0.5, -0.5)
    page = j.prior.summary(d, j.blocks.draws(26, rng, 32))
    pages = {k: page for k in j.pool.WINDOWS}
    assert page["scores"]["trial"]["correct"] > page["scores"]["control"]["correct"]
    assert "2024_recall_up" in j.center_decision(pages)["stops"]
    masks = dict(all=ids >= 0, **{str(i): ids == i for i in range(49)})
    groups = j.center_groups(d, masks)
    assert groups["all"]["trial"]["supported"]
    assert not groups["0"]["control"]["supported"] and groups["48"]["trial"]["n"] == 0
    assert groups["all"]["trial"]["correct"] == page["scores"]["trial"]["correct"]
    assert not j.center_decision(pages)["status"].startswith("LOCAL")
    j.h.encoded(groups)


def test_projected_step_uses_schedule_and_preserves_bias_and_orthogonal_signal():
    x = torch.tensor([[1.0, 3.0, 1.0], [3.0, -3.0, 1.0], [6.0, 2.0, 1.0]], dtype=torch.float64)
    delta = torch.tensor([0.3, 0.4, -0.1], dtype=torch.float64)
    on = np.array([True, True, False])
    out, rec = j.projected_step(delta, x, on)
    assert torch.equal(out, torch.tensor([0.0, 0.4, -0.1], dtype=torch.float64))
    assert rec["source_weight_move"] == pytest.approx(0.6) and rec["issued"] == 2
    assert torch.equal(delta, torch.tensor([0.3, 0.4, -0.1], dtype=torch.float64))
    with pytest.raises(ValueError, match="PROJECT_SUPPORT"):
        j.projected_step(delta, x, on & False)
    with pytest.raises(ValueError, match="PROJECT_MEAN"):
        j.projected_step(delta, x * torch.tensor([0.0, 0.0, 1.0]), on)


@pytest.mark.parametrize("project", [False, True])
def test_centered_probes_use_only_earlier_sources_and_match_frozen_control(project):
    rng = np.random.default_rng(523)
    year = 2024
    g = j.prior
    t = np.arange(g.pair.init.warm.cut_ns(year), g.pair.init.warm.cut_ns(year + 1) - g.DAY, g.DAY // 24)
    n = len(t)
    h = rng.normal(size=(n, 4))
    x = torch.from_numpy(np.column_stack([h, np.ones(n)]))
    theta = torch.zeros(3, 5)
    theta[1, 0] = 0.01
    gap = (x @ theta[1].double()).numpy()
    p = np.exp(np.column_stack([np.full(n, -5.0), gap, np.zeros(n)]))
    d = dict(
        issue=t,
        side=rng.integers(1, 3, n),
        context=np.ones((n, 5, 3)),
        issued=np.ones(n, bool),
        probs=p / p.sum(1, keepdims=True),
        recent=gap,
        history=gap,
        pcontrast=gap,
        recent_prior=np.zeros(n),
        state=rng.integers(1, 7, n),
    )
    state = theta, torch.zeros_like(theta), torch.full_like(theta, 1e-9), 831
    frozen, cycles = g.transfer(d, x, state, year)
    data = dict(hidden=h, probs=d["probs"])
    log = []
    result = j.replay(d, data, state, year, cycles, log, project=project)
    assert len(log) == 26 and all(r["issued" if project else "pairs"] == 144 for r in log)
    assert np.allclose(result["ordinary"], frozen["control"], rtol=0, atol=1e-14)
    assert np.any(result["trial"] != result["ordinary"])
    j.h.encoded(log)
    for _, sl in g.schedule(t, year):
        d["side"][sl] = 3 - d["side"][sl]
    changed = j.replay(d, data, state, year, cycles, [], project=project)
    assert np.array_equal(result["trial"], changed["trial"])
    cycles[-1]["last_probe_ns"] += 1
    with pytest.raises(ValueError, match="CENTER_CLOCK"):
        j.replay(d, data, state, year, cycles, [], project=project)


def test_year_end_contrast_replays_the_final_fold_and_is_invariant_to_shared_logits():
    from gx1.audit import native_m5_post_hit_annual_head_v1 as ann

    rng = np.random.default_rng(19)
    x = rng.normal(size=(55, 128))
    heads = np.vstack([np.zeros(129), rng.normal(0, 0.002, size=(3, 129))])
    base = -0.03
    gap = x @ heads[-1, :-1] + heads[-1, -1] + base
    logits = np.column_stack([np.zeros(len(x)), gap, np.zeros(len(x))]) + rng.normal(size=(len(x), 1))
    p = np.exp(logits)
    p /= p.sum(1, keepdims=True)
    terms, meta = ann.decompose(x, base, heads, gap, p)
    aug = np.column_stack([x, np.ones(len(x))])
    np.testing.assert_allclose(terms, np.diff(aug @ heads.T, axis=1), atol=1e-14)
    assert meta["telescope"] < 1e-14
    with pytest.raises(ValueError, match="ANNUAL_REPLAY"):
        ann.decompose(x, base, heads, gap + 1e-3, p)
    with pytest.raises(ValueError, match="ANNUAL_REPLAY"):
        ann.decompose(x, base, heads, gap, p[:, [0, 2, 1]])
    with pytest.raises(ValueError, match="ANNUAL_SHAPE"):
        ann.decompose(x, base, heads[1:], gap, p)


def test_yearly_offset_and_class_separation_have_different_masks():
    from gx1.audit import native_m5_post_hit_annual_head_v1 as ann

    week = np.repeat(np.arange(12), 50)
    side = np.tile([1, 2, 0, -1, -1], len(week) // 5)
    issued = np.tile([True] * 4 + [False], len(week) // 5)
    # A missing target still gets a scheduled forecast. An unscheduled row has no weight.
    last = np.tile([4.0, 2.0, 1.0, 5.0, -1000.0], len(week) // 5)
    terms = np.column_stack([np.full(len(week), -1.0), np.full(len(week), 0.5), last])
    d = dict(issued=issued, side=side, recent=terms.sum(1) - 0.25)
    wt = ann.blocks.draws(12, np.random.default_rng(12), 64)
    report = ann.panel(d, terms, -0.25, np.ones(len(week), bool), week, wt)
    assert report["means"] == [-1, 0.5, 3] and report["separation"] == [0, 0, 2]
    assert report["n"] == 480 and report["up"] == report["down"] == 120
    assert report["margin"] == report["interval"]["lo"] == 1.25
    assert ann.panel(d, terms, -0.25, week < 7, week, wt)["interval"] is None
    assert ann.panel(d, terms, -0.25, week < 0, week, wt)["n"] == 0
    ann.h.encoded(report)


def test_annual_dominance_requires_both_multiyear_folds_all_months_and_regimes():
    from gx1.audit import native_m5_post_hit_annual_head_v1 as ann

    pages = {
        y: dict(
            months={f"{y}-{m:02}": dict(n=300, margin=0.3) for m in range(1, 13)},
            groups={k: dict(interval=dict(lo=0.1)) for k in ann.PRIMARY},
        )
        for y in ("2023", "2024")
    }
    assert ann.verdict(pages)["status"] == "FIXED_FEATURE_DOMINANCE_ONLY"
    pages["2023"]["groups"]["regime_transition"]["interval"] = None
    assert ann.verdict(pages)["status"] == "UNRESOLVED"
    pages["2024"]["months"]["2024-04"]["margin"] = 0
    pages["2024"]["groups"]["all"]["interval"]["lo"] = -0.2
    assert ann.verdict(pages) == dict(
        status="FAIL", stops=["2024-04", "2024_all"], missing=["2023_regime_transition"]
    )


@pytest.mark.parametrize("sign", [1, -1])
def test_last_year_attenuation_envelope_contains_all_strict_recall_preserving_calls(sign):
    from gx1.audit import native_m5_post_hit_annual_head_v1 as ann

    # One possible rescue. Two simultaneous losses close the admissible interval.
    gap = np.array([1.0, 2.0, 1.0, 2.0, 1.0, -1.0, -4.0]) * sign
    z = np.array([2.0, 4.0, 4.0, 4.0, 1.0, -2.0, 0.0]) * sign
    up = np.array([True, True, False, False, False, True, False])
    if sign < 0:
        up = ~up
    c = ann.call_bound(gap, z, up)
    assert c == dict(
        excess=2 * sign, possible_recovery=1, at_risk=2, false_at_risk=2, reduction_cap=1, floor=1
    )

    def hits(g):
        return int((up & (g > 0)).sum()), int((~up & (g < 0)).sum())

    before = hits(gap)
    for t in np.arange(101) / 100:
        g = gap - t * z
        if (g != 0).all() and all(i >= j for i, j in zip(hits(g), before, strict=True)):
            assert abs(int((g > 0).sum()) - int(up.sum())) >= c["floor"]
    with pytest.raises(ValueError, match="LIMIT_GAP"):
        ann.call_bound(gap * 0, z, up)


def test_annual_loss_slope_matches_finite_difference_and_rejects_wrong_bound():
    from gx1.audit import native_m5_post_hit_annual_head_v1 as ann

    slots = np.repeat(np.arange(26), 60)
    rng = np.random.default_rng(2424)
    n = len(slots)
    d = dict(side=rng.integers(-1, 3, n), recent=rng.normal(size=n), state=rng.integers(1, 7, n))
    z = rng.normal(0.4, 0.1, n)
    weights = ann.blocks.draws(26, rng, 32)
    tab = ann.limit_panel(d, z, slots, weights, None)
    known = d["side"] > 0

    def nll(t):
        x = d["recent"] - t * z
        return np.logaddexp(0.0, np.where(d["side"] == 1, -x, x))[known].mean()

    eps = 1e-4
    assert tab["total"]["point"] == pytest.approx((nll(eps) - nll(-eps)) / (2 * eps), abs=1e-9)
    assert tab["curvature"] == pytest.approx((nll(eps) - 2 * nll(0) + nll(-eps)) / eps**2, abs=1e-7)
    with pytest.raises(ValueError, match="LIMIT_BOUNDS"):
        ann.limit_panel(d, z, slots, weights, dict(attenuate_up=9.0, alt_up=9.0))
    ann.h.encoded(tab)


def test_hourly_uses_only_the_frozen_exact_issued_predecessor_and_keeps_gaps():
    from gx1.audit import native_m5_post_hit_annual_head_v1 as ann

    t = np.array([0, 5, 10, 60, 65, 70, 125, 190, 250], dtype=np.int64) * 60_000_000_000
    issued = np.array([True, False, True, True, True, False, True, True, True])
    gap = np.array([0.1, 0.2, 0.3, 0.4, 0.5, -0.6, -0.7, -0.8, 0.9])
    x, w = np.zeros((len(t), 128)), np.zeros(128)
    w[-1] = 2
    x[:, -1] = (gap + 0.25) / 2
    trial, c = ann.hourly(t, issued, gap, x, w, 3)
    assert (c["scheduled"], c["paired"], c["missing"], c["unscheduled_lag"]) == (5, 3, 1, 1)
    np.testing.assert_allclose(trial, [0.1, 0.2, 0.3, 0.3, 0.5, -0.6, -1.2, -0.8, 1.7])
    np.testing.assert_array_equal(gap, [0.1, 0.2, 0.3, 0.4, 0.5, -0.6, -0.7, -0.8, 0.9])
    x[-1, -1] += 1
    with pytest.raises(ValueError, match="HOUR_PROJECTION"):
        ann.hourly(t, issued, gap, x, w)
    t[-1] = t[-2]
    with pytest.raises(ValueError, match="HOUR_INPUT"):
        ann.hourly(t, issued, gap, x, w)


def test_hourly_zero_or_missing_lower_auc_bound_cannot_pass(monkeypatch):
    from gx1.audit import native_m5_post_hit_annual_head_v1 as ann

    monkeypatch.setattr(
        ann.price, "price_verdict", lambda *a: dict(status="DIAGNOSTIC_ONLY", stops=[], missing=[])
    )
    pages = {k: {"all": dict(auc_change=dict(lo=0.001))} for k in ("2024", "pooled")}
    assert ann.hour_decision(pages, {})["status"] == "DIAGNOSTIC_ONLY"
    pages["2024"]["all"]["auc_change"] = None
    assert ann.hour_decision(pages, {})["status"] == "UNRESOLVED"
    pages["pooled"]["all"]["auc_change"]["lo"] = 0
    assert ann.hour_decision(pages, {}) == dict(
        status="FAIL", stops=["pooled_auc_interval"], missing=["2024_auc_interval"]
    )


@pytest.mark.parametrize("dry", [True, False])
def test_annual_step_guarded_route(monkeypatch, tmp_path, dry):
    from tests import test_native_m5_post_hit_ten_initial_v1 as route
    from gx1.audit.native_m5_post_hit_annual_head_v1 import AnnualStep

    monkeypatch.setattr(route, "j", AnnualStep)
    route.test_protected_route(monkeypatch, tmp_path, dry)


def test_change_in_both_orders_and_missing_coverage():
    from gx1.audit import native_m5_post_hit_annual_head_v1 as ann

    job = ann.AnnualStep
    slots = np.repeat(np.arange(12), 24)
    n = len(slots)
    before = np.zeros((n, 128))
    after = before.copy()
    after[:, 0] = 1
    weights = np.zeros((2, 129))
    weights[:, 0] = [-0.125, 0.125]
    weights[1, -1] = 0.5
    v, err = job.changes(before, after, weights, 0.25, np.full(n, 0.25), np.full(n, 0.875))
    assert err == 0 and np.all(v == [0.625, 0.75, -0.125, 0.5, 0.125])
    with pytest.raises(ValueError, match="STEP_REPLAY"):
        job.changes(before, after, weights, 0.25, np.full(n, 0.25), np.full(n, 0.9))
    d = dict(issued=np.ones(n, bool), side=np.tile([1, 2], n // 2))
    wt = ann.blocks.draws(12, np.random.default_rng(4), 32)
    page = job.attribution(d, v, d["issued"], slots, wt)
    assert page["interval"]["lo"] == 0.375
    effects = {k: page for k in (*ann.PRIMARY, "month")}
    result = {y: dict(effects=dict(effects), months={"month": {}}) for y in ("2023", "2024")}
    assert job.decision(result)["status"] == "READOUT_DOMINATES_BOTH_ORDERS"
    result["2024"]["effects"]["all"] = job.attribution(d, v, slots < 7, slots, wt)
    assert job.decision(result)["status"] == "UNRESOLVED"
    result["2023"]["effects"]["month"] = dict(n=4, margin=0)
    assert job.decision(result) == dict(status="FAIL", stops=["month"], missing=["2024_all"])


def test_penultimate_restore_uses_the_matched_state_and_cursor(monkeypatch):
    from gx1.audit import native_m5_post_hit_paired22_v1 as pair
    from types import SimpleNamespace

    key = "2024_recent"
    arm = dict(key=key, plan="fit", result="result", steps=831)
    plan = dict(
        years=[2024], arms=dict(recent=arm), weights=dict(recent="after"), inputs=dict(recent="final_file")
    )
    state = dict(arrays="earlier_file", array_headers={"rng_cuda": {}, "model": {}})
    out = dict(
        cursor=831,
        final_sha256="after",
        annual_sha256={"2022": "prev"},
        outputs={"PAIRED_STATE_2022.npz": state},
    )
    train = dict(starts="start", trajectory={}, schedule=[dict(year=2023, batches=277)])
    rec = dict(start=dict(starts={key: {}}), fit=train, result=out)
    monkeypatch.setattr(pair, "read", rec.__getitem__)
    model = torch.nn.Linear(1, 1)
    model.readout = SimpleNamespace(close_base=torch.zeros(288, 3))
    monkeypatch.setattr(pair.init.cold, "restore", lambda *a: (model, None))
    monkeypatch.setattr(pair.w, "optimizer", lambda *a: None)
    monkeypatch.setattr(pair.w, "digest", lambda d: "prev" if "rng_cuda" in d else "data")
    log = []

    def load(binding, guard, keys):
        log.append(binding)
        return {"rng_cuda": 0, "model": 1}

    monkeypatch.setattr(pair.a, "load_named", load)
    monkeypatch.setattr(pair.w, "restore", lambda m, o, a, s, c, d: log.append(s))
    monkeypatch.setattr(
        pair.score.check, "intact", lambda state, tr, step, checksum: log.append((step, checksum))
    )
    pair.restore(plan, {}, None, "recent", penultimate=True)
    assert log == ["earlier_file", 554, (554, "prev")]
    out["cursor"] = 554
    with pytest.raises(ValueError, match="PAIRED_PENULTIMATE"):
        pair.restore(plan, {}, None, "recent", penultimate=True)
    out["cursor"] = 831
    out["annual_sha256"]["2022"] = "after"
    with pytest.raises(ValueError, match="PAIRED_STATE"):
        pair.restore(plan, {}, None, "recent", penultimate=True)


def test_signal_counts_only_within_month_pairs_and_preserves_paired_weights():
    from gx1.audit import native_m5_post_hit_annual_head_v1 as ann

    # Unequal months, large month offsets, missing and equal outcomes.
    side = np.tile([1, 1, 1, 2, 1, 2, 2, 0, -1], 104)
    month = np.tile([0, 0, 0, 0, 1, 1, 1, 0, 1], 104)
    slots = np.repeat(np.arange(104) % 13, 9)
    w = np.array([np.ones(13), np.arange(13), np.arange(13)[::-1]])
    delta = (side == 1) * (1 + month + slots / 10)
    old = 1000 * month + (side == 1)
    x = np.column_stack((old, old + delta, delta, delta * 0.75, delta * 0.25, delta * 0.6, delta * 0.4))
    x[side <= 0] = np.nan
    a = ann.separation(side, x, month, slots, w, np.ones(len(side), bool))
    assert a["pairs"] == 5 * 104**2 and a["weeks"] == [13, 13]
    for k, z in enumerate((1.6, 2.6)):
        assert a["months"][k][2] == pytest.approx(z)
    assert a["months"][2] is None
    assert a["intervals"]["history"]["point"] == pytest.approx(1)
    draws = 1.4 + np.average(np.arange(13)[None, :].repeat(3, 0) / 10, axis=1, weights=w)
    for k, z in ann.blocks.summary(2, draws, test=False).items():
        if z is not None:
            assert a["intervals"]["total_change"][k] == pytest.approx(z)
    assert ann.separation(side, x, month, slots, w, side == 1)["intervals"] is None
    w[0] = 0
    assert ann.separation(side, x, month, slots, w, side > 0)["intervals"] is None
    with pytest.raises(ValueError, match="SIGNAL_IDENTITIES"):
        x[:, 3] += delta
        ann.separation(side, x, month, slots, w[1:], side > 0)


def test_signal_decision_needs_each_order_year_and_regime():
    from gx1.audit import native_m5_post_hit_annual_head_v1 as ann

    def full():
        return dict(
            counts=[[100, 100]] * 12,
            intervals={k: dict(point=0.3, lo=0.1) for k in ann.signal_protocol()["columns"]},
        )

    pages = {y: dict(groups={k: full() for k in ann.PRIMARY}) for y in ("2023", "2024")}
    assert all(v["status"] == "CONSISTENT" for v in ann.signal_decision(pages).values())
    pages["2024"]["groups"]["all"]["intervals"]["readout_final"]["lo"] = 0
    pages["2023"]["groups"]["regime_trend_down"]["intervals"]["hidden_early"]["point"] = -0.01
    assert all(v["status"] == "FAIL" for v in ann.signal_decision(pages).values())
    pages["2023"]["groups"]["regime_trend_down"]["intervals"] = None
    assert ann.signal_decision(pages)["hidden"]["status"] == "UNRESOLVED"
    pages["2023"]["groups"]["regime_trend_down"] = full()
    pages["2024"]["groups"]["all"]["counts"][1] = [99, 100]
    assert ann.signal_decision(pages)["hidden"]["status"] == "UNRESOLVED"
