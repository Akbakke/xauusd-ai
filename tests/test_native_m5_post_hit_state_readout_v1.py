import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_state_readout_v1 as r


def test_current_unknown_quiet_and_positive_before_censoring():
    def col(*v):
        return np.array(v, bool)[:, None]

    d = dict(
        issued=np.array([1, 1, 1, 1, 0], bool),
        current_activity_known=col(0, 1, 1, 1, 1),
        current_activity=col(0, 0, 1, 1, 1),
        current_direction_known=col(1, 1, 1, 0, 1),
        current_up=col(1, 1, 0, 0, 1),
        state_activity_known=col(0, 1, 1, 1, 1),
        state_activity=col(0, 0, 1, 1, 1),
        state_direction_known=col(0, 1, 1, 0, 1),
        state_up=col(0, 1, 0, 0, 1),
        turn_known=col(1, 0, 1, 0, 1),
        turn=col(1, 0, 0, 0, 1),
    )
    assert r.cells(d, 0).tolist() == [2, 5, 7, 6, 8]
    targets = r.labels(d, 0)
    assert [np.flatnonzero(mask).tolist() for mask, y in targets.values()] == [
        [1, 2, 3],
        [2],
        [0, 2],
    ]
    use, y, p = r.market({k: np.zeros((5, 2)) for k in r.TASKS}, targets)
    assert y.tolist() == [1, 0] and np.flatnonzero(use).tolist() == [1, 2]
    np.testing.assert_allclose(p, np.broadcast_to([0.25, 0.50, 0.25], p.shape))
    d["state_up"][:] = True
    assert r.cells(d, 0).tolist() == [2, 5, 7, 6, 8]


def test_fit_control_gradient_and_holdout_isolation():
    rng = np.random.default_rng(329)
    t = (
        np.arange("2024-01-01", "2024-12-29", dtype="datetime64[h]")
        .astype("datetime64[ns]")
        .astype(np.int64)
    )
    fit, later = r.prior.split(t, 2024)
    x = rng.normal(size=(len(t), 128))
    y = rng.uniform(size=len(t)) < 0.4
    ids = rng.integers(3, 9, size=len(t))
    ck, record = r.fit_cell(ids[fit], x[fit], y[fit])
    assert (
        t[fit][-1] + r.prior.DAY < t[later][0]
        and t[fit.stop] + r.prior.DAY == t[later][0]
    )
    for cell in range(9):
        values = y[fit][ids[fit] == cell]
        assert np.exp(ck[cell]) == pytest.approx(
            (1 + values.sum()) / (1 + (~values).sum())
        )
    g = r.predict(ids, x, ck)
    np.testing.assert_array_equal(g[:, 0], ck[ids])
    grad = (
        x[fit].T @ (1 / (1 + np.exp(-g[fit, 1])) - y[fit]) / fit.stop
        + record["ridge"] * ck[9:]
    )
    assert abs(grad).max() < 1e-9
    y[fit.stop :] = ~y[fit.stop :]
    assert np.array_equal(r.fit_cell(ids[fit], x[fit], y[fit])[0], ck)
    with pytest.raises(ValueError, match="RESIDUAL_FIT_AXIS"):
        r.fit_cell(ids[fit], x[fit], np.zeros(fit.stop, bool))


def test_paired_support_and_counts():
    d = np.array([-1.0, 2.0, 4.0])
    result = r.paired(d, np.array([0, 0, 1]), np.array([[2, 0], [0, 2], [1, 1]]))
    assert result["delta"] == pytest.approx(5 / 3)
    np.testing.assert_allclose(
        result["ci"], np.percentile([0.5, 4.0, 5 / 3], [2.5, 97.5])
    )
    y = np.tile([False, True], 130)
    gap = np.where(y, 1.0, -1.0)
    assert r.side_counts(gap, y, np.arange(len(y)) // 10)["supported"]
    assert not r.side_counts(abs(gap), y, np.arange(len(y)) // 10)["supported"]


def test_full_state_comparison_and_gate():
    n = 520
    y = np.tile([0, 0, 1, 1], 130).astype(bool)
    a = np.tile([0, 1], 260).astype(bool)
    known = np.ones(n, bool)
    d = dict(
        issued=known,
        state_activity_known=known[:, None],
        state_activity=a[:, None],
        state_direction_known=known[:, None],
        state_up=y[:, None],
        current_direction_known=known[:, None],
        current_up=y[:, None],
        turn_known=known[:, None],
        turn=y[:, None],
    )
    for k in r.TASKS:
        gap = np.where(a if k == "activity" else y, 1.0, -1.0)
        d["M5" + k] = np.column_stack((np.roll(gap, 2 if k == "side" else 1), gap))
        d["M5" + k + "_unseen"] = ~known
    week = np.arange(n) // 20
    model = r.panel(d, 0, "M5", (week, week, np.ones((4, 26))))
    assert model["market"]["counts"] == [130, 260, 130]
    assert model["market"]["log"]["delta"] < 0 and model["side"]["trial"]["auc"] == 1
    assert model["market"]["correct"][1] == n
    counts = r.directions(d, 0, "M5", known, week)
    pages = {key: dict.fromkeys(r.SCALES, model) for key in r.pool.WINDOWS}
    months = {
        f"{yr}-{m:02}": dict.fromkeys(r.SCALES, counts)
        for yr in r.prior.grad.YEARS
        for m in range(7, 13)
    }
    assert r.decision(pages, months)["status"] == "TRAIN_ONLY"
    model["side"]["unseen"] = 1
    assert r.decision(pages, months)["status"] == "UNRESOLVED"
    model["turn"]["brier"]["ci"][1] = 0.1
    assert "2024_D1_turn_brier" in r.decision(pages, months)["stops"]


def test_four_step_rejection_and_fixed_longer_solve():
    rng = np.random.default_rng(603)
    x = rng.normal(size=(4096, 128))
    x[:, 0] *= 5.0
    y = x[:, 0] + rng.normal(size=len(x)) > 0
    ids = np.zeros(len(y), int)
    logit = np.log(y.sum() + 1.0) - np.log((~y).sum() + 1.0)
    with pytest.raises(ValueError, match="RESIDUAL_CONVERGENCE"):
        r.solver.fit(x, y, np.ones(len(y)), np.full(len(y), logit))
    ck, trace = r.fit_cell(ids, x, y)
    assert len(trace["objective"]) == r.STEPS + 1 == 13
    assert trace["max_gradient_at_four"] >= 1e-9 > trace["max_gradient"]
    assert (np.diff(trace["objective"]) <= 1e-12).all()
    assert np.isfinite(ck).all()


def test_real_checkpoint_roundtrip_and_full_assessment(tmp_path, monkeypatch):
    import json

    rng = np.random.default_rng(27)
    p = dict(
        role=r.ROLE,
        output_root=str(tmp_path),
        output_names=[r.CK],
        trajectory=dict(recipe=r.recipe()),
        folds={},
        inputs={},
        updates_per_arm=12,
        selection=False,
        dev_scored=False,
        TEST_authorized=False,
        full_epoch=False,
        scaling_authorized=False,
    )
    files = {}
    guard = dict(physical_payload_opens=[], denied_attempts=[])
    for year, name in zip(r.prior.grad.YEARS, r.prior.grad.FILES, strict=True):
        key = str(year)
        t = (
            np.arange(f"{year}-01-01", f"{year}-12-28", dtype="datetime64[4h]")
            .astype("datetime64[ns]")
            .astype(np.int64)
        )
        n = len(t)
        rows = np.arange(n)
        d = files[key] = dict(
            issue=t, rows=rows, recent=np.zeros(n), issued=np.ones(n, bool)
        )
        files[name] = dict(
            issue=t,
            rows=rows,
            hidden=rng.normal(size=(n, 128)),
            probs=np.full((n, 3), 1.0 / 3),
        )
        for field in (
            "current_activity",
            "current_up",
            "state_activity",
            "state_up",
            "turn",
        ):
            d[field] = rng.random((n, 5)) < 0.5
        for field in (
            "state_activity_known",
            "state_direction_known",
            "current_activity_known",
            "current_direction_known",
            "turn_known",
        ):
            d[field] = np.ones((n, 5), bool)
        d["current_direction_known"][::13] = False
        d["continuous"] = d["current_direction_known"].copy()
        d["context"] = rng.uniform(-0.9, 0.9, (n, 5, 3))
        p["folds"][key] = dict(
            file=key, axis=key, plan=dict(cuts={}, limits={}), result=dict(table=year)
        )
    p["inputs"] = {k: dict(path=k) for k in files}
    real_load = r.a.load_named

    def load(binding, guard, keys):
        path = binding["path"]
        guard["physical_payload_opens"].append(path)
        if path in files:
            return files[path]
        expected = {r.CK: 45, r.PAIR: 30, r.DI_CK: 15, r.PRICE_CK: 3}
        assert len(keys) == expected[path.rsplit("/", 1)[-1]] and all(
            k.startswith("beta_") for k in keys
        )
        return real_load(binding, guard, keys)

    monkeypatch.setattr(r.a, "load_named", load)
    monkeypatch.setattr(r, "read", lambda v: v)
    monkeypatch.setattr(r.state, "states", lambda p, g: None)
    monkeypatch.setattr(r.state, "align", lambda s, d: d.copy())
    monkeypatch.setattr(r.state.decade, "year_axis", lambda key, *args: key)
    monkeypatch.setattr(r.pool.scored, "tables", lambda d, year: year)
    monkeypatch.setattr(
        r.blocks,
        "masks",
        lambda raw, *args: ((str(i) if i else "all", raw["issued"]) for i in range(50)),
    )
    stratified = r.pool.stratified
    monkeypatch.setattr(r.pool, "stratified", lambda axes: stratified(axes, 100))
    out = r.measure(p, guard)
    assert out["optimizer_updates"] == 540 and not out["sequence_updates"]
    assert len(out["outputs"][r.CK]["array_headers"]) == len(out["trace"]) == 45
    assert len(out["months"]) == 18 and all(m[-2:] >= "07" for m in out["months"])
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    p.update(
        role=r.ORIENT,
        output_names=[r.PAIR],
        trajectory=dict(recipe=r.recipe(r.ORIENT)),
        previous_result=out,
    )
    p["inputs"][r.CK] = out["outputs"][r.CK]["arrays"]
    paired = r.measure(p, dict(physical_payload_opens=[], denied_attempts=[]))
    assert paired["optimizer_updates"] == 360 and len(paired["trace"]) == 30
    assert paired["axis"] == out["axis"] and len(paired["months"]) == 18
    assert json.loads(json.dumps(paired, allow_nan=False)) == paired
    for key, panels in paired["pages"].items():
        for tf, page in panels.items():
            old = out["pages"][key][tf]
            assert page["side"]["n"] == old["side"]["n"]
            assert page["switches"]["unknown_start"] > 0
            assert page["activity"]["control"] == old["activity"]["trial"]
            assert page["turn"]["trial"] == old["turn"]["trial"]
            assert page["switches"]["n"] == page["side"]["matched"]["n"]
    from gx1.audit import native_m5_post_hit_side_prior_v1 as side

    monkeypatch.setattr(side, "read", lambda x: x)
    monkeypatch.setattr(side.h, "current_live_boot", lambda: "test")
    p.update(state_result=out, parent_result=paired, expected_boot="test")
    p["inputs"][r.PAIR] = paired["outputs"][r.PAIR]["arrays"]
    stable = side.measure(p, dict(physical_payload_opens=[], denied_attempts=[]))
    assert not stable["optimizer_updates"] and not stable["model_forwards"]
    for arm in ("control", "trial"):
        copy = stable["branches"][arm]
        assert (
            copy["pages"]["2024"]["M5"]["side"]["control"]
            == paired["pages"]["2024"]["M5"]["side"][arm]
        )
        assert len(copy["months"]) == 18
    assert json.loads(json.dumps(stable, allow_nan=False)) == stable
    p.update(
        role=r.DIRECT,
        trajectory=dict(recipe=r.recipe(r.DIRECT)),
        output_names=[r.DI_CK],
    )
    direct = side.fit_direct(p, dict(physical_payload_opens=[], denied_attempts=[]))
    assert direct["optimizer_updates"] == 180 and len(direct["trace"]) == 15
    assert direct["axis"] == paired["axis"]
    assert json.loads(json.dumps(direct, allow_nan=False)) == direct
    assert len(direct["months"]) == 18
    for key, panels in direct["pages"].items():
        for tf, page in panels.items():
            assert (
                page["side"]["control"] == paired["pages"][key][tf]["side"]["control"]
            )

    from gx1.audit import native_m5_post_hit_di_close_v1 as close

    monkeypatch.setattr(close, "read", lambda x: x)
    p.update(parent_result=direct, oriented_result=paired)
    p["inputs"][r.DI_CK] = direct["outputs"][r.DI_CK]["arrays"]
    for yr in p["folds"]:
        d = files[yr]
        n = len(d["issue"])
        d.update(
            side=rng.integers(1, 3, n),
            pcontrast=rng.normal(size=n),
            recent_first=np.full((n, 4), 0.25),
            recent_turn=np.full((n, 2), 0.125),
            event=np.ones(n, int),
            state=np.ones(n, int),
        )
        d["side"][::9] = 0
        d["side"][1::9] = -1

    real_fit = r.solver.fit

    def no_fit(*args, **kwargs):
        pytest.fail("Unexpected fit in a frozen comparison")

    monkeypatch.setattr(r.solver, "fit", no_fit)
    replay = close.measure(p, dict(physical_payload_opens=[], denied_attempts=[]))
    assert (
        replay["optimizer_updates"] == replay["model_forwards"] == 0
        and len(replay["months"]) == 18
    )
    assert replay["axis"] == direct["axis"]
    # No rows is unresolved too. Zero coverage must not count as a pass.
    from copy import deepcopy

    empty = deepcopy(replay["pages"]["2022"]["all"])
    empty["n"] = 0
    for arm in close.ARMS:
        empty["arms"][arm]["counts"]["supported"] = False
    replay["pages"]["2022"]["1"] = empty
    assert "2022_1" in close.verdict(replay["pages"], replay["months"])["missing"]
    replay["pages"]["2022"]["1"] = replay["pages"]["2022"]["2"]
    for k in ("2022", "2023", "2024"):
        d = files[k]
        sel = d["issue"] >= np.datetime64(k + "-07-01", "ns").astype(np.int64)
        got = replay["pages"][k]["all"]
        assert got["equal"] == int((d["side"][sel] == 0).sum())
        assert got["unknown"] == int((d["side"][sel] == -1).sum())
        assert (
            got["n"]
            == int((d["side"][sel] > 0).sum())
            > direct["pages"][k]["M5"]["side"]["n"]
        )
        for loss in close.LOSSES:
            assert got["paired"]["control"][loss]["delta"] == pytest.approx(
                got["arms"]["trial"][loss] - got["arms"]["control"][loss]
            )
    assert json.loads(json.dumps(replay, allow_nan=False)) == replay
    assert replay["decision"] == close.verdict(
        json.loads(json.dumps(replay["pages"], sort_keys=True)), replay["months"]
    )
    monkeypatch.setattr(r.solver, "fit", real_fit)
    p.update(
        previous_result=replay,
        role=r.PRICE,
        trajectory=dict(recipe=r.recipe(r.PRICE)),
        output_names=[r.PRICE_CK],
        inputs={k: p["inputs"][k] for k in p["folds"]},
    )
    price = close.fit_price(p, dict(physical_payload_opens=[], denied_attempts=[]))
    assert (
        price["optimizer_updates"] == 36
        and price["sequence_updates"] == 0
        and len(price["trace"]) == 3
    )
    assert json.loads(json.dumps(price, allow_nan=False)) == price
    for y, entry in p["folds"].items():
        a = price["pages"][y]["all"]
        assert a["arms"]["control"] == replay["pages"][y]["all"]["arms"]["recent"]
        assert a["path"] == replay["pages"][y]["all"]["path"]
        n = price["axis"][y]["fit"]
        assert price["trace"]["beta_" + y]["rows"] == int(
            (files[y]["side"][:n] > 0).sum()
        )
    assert price["pages"]["pooled"]["all"]["ordered"]["n"] == 0
    price["pages"]["2024"]["all"]["ordered"] = dict(n=3, control=2, trial=1)
    assert (
        "2024_ordered" in close.price_verdict(price["pages"], price["months"])["stops"]
    )
    (tmp_path / r.PRICE_CK).unlink()
    (tmp_path / r.DI_CK).unlink()
    # JSON publication sorts dictionary keys. A replay must give identical reasons.
    for label in ("z_group", "a_group"):
        paired["regimes"]["2024"]["M5"][label] = dict(
            control=dict(supported=True, balanced=0.51, brier=0.23, log_loss=0.67),
            trial=dict(supported=True, balanced=0.49, brier=0.24, log_loss=0.68),
        )

    def verdict(data):
        return r.decision(data["pages"], data["months"], data["regimes"])

    before = verdict(paired)
    assert "2024_M5_group_z_group" in before["stops"]
    assert before == verdict(json.loads(json.dumps(paired, sort_keys=True)))
    (tmp_path / r.PAIR).unlink()
    (tmp_path / r.CK).unlink()


def test_orient_matches_independent_continuation_and_freezes_unknown():
    rng = np.random.default_rng(65)
    n = 4096
    x = rng.normal(size=(n, 128))
    ids = rng.integers(9, size=n)
    y = rng.random(n) < 0.4
    up = ids % 3 == 2
    known = ids % 3 != 0
    old, _ = r.fit_cell(ids, x, y)
    c, t, ct, tt = r.orient_fit(ids[known], x[known], y[known], up[known])
    assert ct["rows"] == tt["rows"] == int(known.sum())
    assert np.array_equal(c[:9][ids[known]], old[:9][ids[known]])
    continuation, _ = r.fit_cell(ids[known], x[known], y[known] == up[known])
    pred = r.orient_predict(ids, x, old, c, t)
    np.testing.assert_allclose(
        pred[known, 1] * np.where(up[known], 1, -1),
        r.predict(ids[known], x[known], continuation)[:, 1],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_array_equal(pred[~known, 0], pred[~known, 1])
    np.testing.assert_array_equal(pred[~known, 0], r.predict(ids, x, old)[~known, 1])
    with pytest.raises(ValueError, match="OREAD_KNOWN"):
        r.orient_fit(ids, x, y, up)
    with pytest.raises(ValueError, match="OREAD_KNOWN"):
        r.orient_fit(ids[known], x[known], y[known], ~up[known])
    t[1] += 0.1
    with pytest.raises(ValueError, match="OREAD_SAME_PRIOR"):
        r.orient_predict(ids, x, old, c, t)


def test_issued_switches_are_not_first_reversals():
    known = np.ones((6, 1), bool)
    d = dict(
        issued=known[:, 0],
        state_activity_known=known,
        state_activity=known,
        state_direction_known=known,
        current_direction_known=known,
        current_up=np.array([1, 1, 1, 0, 0, 0], bool)[:, None],
        state_up=np.array([1, 0, 0, 0, 1, 1], bool)[:, None],
        turn_known=known,
        turn=known,
        continuous=known,
        M5side=np.array([[1, -1], [1, -1], [1, 1], [-1, -1], [-1, 1], [-1, 1.0]]),
    )
    v = r.switches(d, 0, "M5")
    assert v["changed"] == 4 and v["observed_first"] == 6 and v["returned"] == 2
    assert v["trial"]["correct_switch"] == 3 and v["trial"]["wrong_switch"] == 1
    assert v["control"]["correct_switch"] == v["control"]["wrong_switch"] == 0


def test_center_prior_preserves_contrast_and_does_not_infer_missing_cells():
    from gx1.audit import native_m5_post_hit_side_prior_v1 as side

    ids = np.arange(9)
    prior = np.array([0.0, 0.8, 0.9, 0.7, -0.8, 1.2, 0.5, 0.3, 0.7])
    shift, level = side.center(ids, prior, [1, 1, 1, 1, 0, 100, 1, 100, 1])
    np.testing.assert_allclose(shift, [0, 0, 0, 0, 0, 0, 0, 0.5, 0.5])
    assert level["quiet"] is None
    centered = prior - shift
    assert centered[8] == pytest.approx(-centered[7])
    assert centered[8] - centered[7] == pytest.approx(prior[8] - prior[7])
    assert np.array_equal(
        shift[::-1], side.center(ids[::-1], prior, [1, 1, 1, 1, 0, 1, 1, 1, 100])[0]
    )


def test_direct_di_frozen_start_and_independent_equation():
    from gx1.audit import native_m5_post_hit_side_prior_v1 as side

    rng = np.random.default_rng(23)
    n = 1024
    x = rng.uniform(-1, 1, (n, 5))
    issued = rng.random(n) > 0.2
    known = rng.random(n) > 0.3
    use = issued & known
    y = x[:, 0] + rng.normal(size=n) > 0
    offset = rng.normal(size=n)
    ck, tr = side.direct_fit(x, issued, use, y, offset)
    mu, sd, beta = np.split(ck, 3)
    np.testing.assert_allclose(mu, x[issued].mean(0))
    np.testing.assert_allclose(sd, x[issued].std(0))
    shifted = x.copy()
    shifted[~issued] = 100.0
    np.testing.assert_array_equal(
        side.direct_fit(shifted, issued, use, y, offset)[0], ck
    )
    z = (x[use] - mu) / sd
    pred = side.direct_predict(x, known, offset, ck)
    np.testing.assert_array_equal(pred[:, 0], offset)
    np.testing.assert_array_equal(pred[~known, 1], offset[~known])
    np.testing.assert_allclose(pred[use, 1], offset[use] + z @ beta)
    prob = 1 / (1 + np.exp(-pred[use, 1]))
    p0 = 1 / (1 + np.exp(-offset[use]))
    ridge = np.mean((p0 * (1 - p0))[:, None] * z**2)
    assert tr["ridge"] == pytest.approx(ridge)
    np.testing.assert_allclose(
        z.T @ (prob - y[use]) / len(z) + ridge * beta, 0, atol=1e-9
    )


def test_close_transfer_keeps_equal_unknown_and_unscheduled_distinct():
    from gx1.audit import native_m5_post_hit_di_close_v1 as close

    n = 9
    side = np.array([-1, -1, 0, 1, 2, 1, 2, 1, 2])
    gap = np.array([-9.0, 9.0, 1.0, 2.0, -2.0, 0.0, -1.0, -1.0, 1.0])
    d = dict(
        side=side,
        issued=np.arange(n) > 0,
        state=np.zeros(n, int),
        event=np.zeros(n, int),
        recent_first=np.full((n, 4), 0.25),
        recent_turn=np.zeros((n, 2)),
        **{k: gap for k in close.ARMS},
    )
    take = np.ones(n, bool)
    result = close.close_panel(d, take, np.arange(n))
    assert [result[k] for k in ("unscheduled", "unknown", "equal", "n")] == [1, 1, 1, 6]
    t = result["arms"]["trial"]
    assert t["ties"] == 1 and t["correct"] == 3 and t["up"] == 3
    assert t["counts"]["up"]["correct"] == 1 and t["counts"]["down"]["correct"] == 2
    assert not t["counts"]["supported"]
    d["issued"][4] = False
    with pytest.raises(ValueError, match="DI_CLOSE_COVERAGE"):
        close.close_panel(d, take, np.arange(n))
