"""Synthetic controls for exact bank recovery and the wide v1 objective."""

from io import BytesIO
import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from gx1.audit import native_m5_hybrid_encoders_v1 as enc
from gx1.audit import native_m5_hybrid_v1 as model
from gx1.audit import native_m5_hybrid_wide_v1 as wide


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    with threadpool_limits(1):
        yield


@pytest.mark.parametrize("kind,width", [("MultiRocket", 2016), ("HYDRA", 512)])
def test_exact_v1_columns_and_no_future_leakage(kind, width):
    rng = np.random.default_rng(753)
    ns = np.arange(330, dtype=np.int64) * enc.M5_NS
    ns[242:] += 576 * enc.M5_NS
    c = 2000. + rng.normal(size=len(ns)).cumsum()
    o = c + rng.normal(size=len(ns))
    p = np.column_stack((o, np.maximum(c, o) + .2, np.minimum(c, o) - .7, c))
    p[134] = c[134]
    x = enc.channels(ns, p)
    fit, later = np.arange(100, 237), np.arange(248, 315)
    prefix = enc.Prefix(x, ns, fit, int(ns[242]))
    state = enc.fit(prefix, kind)
    frozen = enc.digest(state)
    a, b = enc.encode(state, x, fit), enc.encode(state, x, later)
    train, score, proof = wide.project(state, prefix, x, later, a, b)
    assert proof["state_sha"] == frozen and proof["raw_width"] == width
    assert proof["train_max_abs"] == proof["score_max_abs"] == 0
    json.dumps([proof, wide.recipe()], allow_nan=False)
    for idx, expected, z in ((fit, a, train), (later, b, score)):
        assert z.dtype == np.float32 and z.shape == (len(idx), width)
        np.testing.assert_array_equal(wide.replay_projection(z, state["projection"]), expected)
        raw = np.vstack([enc._raw(state, enc._batch(x, ids)) for ids in enc._chunks(idx)])
        active = state["scale"] > 0
        if kind == "HYDRA":
            assert (raw == 0).any() and (z[raw == 0] == 0).all()
            active = active & (raw != 0)
        exact = np.divide(raw-state["mean"], state["scale"], out=np.zeros_like(raw), where=active)
        np.testing.assert_array_equal(z, exact)
    changed = p.copy()
    cut = later[17] + 1
    changed[cut:] *= np.linspace(.9, 1.1, len(x)-cut)[:, None]
    xx = enc.channels(ns, changed)
    tr, sc, _ = wide.project(state, prefix, xx, later, a, enc.encode(state, xx, later))
    np.testing.assert_array_equal(tr, train)
    np.testing.assert_array_equal(sc[:18], score[:18])
    assert not np.array_equal(sc[18:], score[18:]) and frozen == enc.digest(state)
    for control in (a, b):
        original = control[-1, -1]
        control[-1, -1] += .01
        with pytest.raises(ValueError, match="REPLAY"):
            wide.project(state, prefix, x, later, a, b)
        control[-1, -1] = original
    with pytest.raises(ValueError, match="PREFIX"):
        wide.project(state, prefix, x, later - 20, a, b)
    with pytest.raises(ValueError, match="STATE"):
        wide.project(dict(state, target=np.zeros(len(a))), prefix, x, later, a, b)


def test_v1_objectives_masks_support_and_chunked_prediction():
    rng = np.random.default_rng(1440)
    n = wide.ROWS + 73
    x = rng.normal(size=(n, 96)).astype(np.float32)
    x[:, 1] = 0
    x[:, 2] = x[:, 3]
    x[:, 4] = x[:, 3] + .00001*x[:, 5]
    parts = x[:, :64].copy(), x[:, 64:].copy()
    s = rng.integers(-1, 6, n)
    issue = np.arange(n, dtype=np.int64) * model.DAY
    reference, v1 = model.readout(x, s, issue)
    ck, traces = wide.readout(parts, s, issue)
    for key in ("mu", "sd", "prior", "offset"):
        np.testing.assert_array_equal(ck[key], reference[key])
    y, use = model.labels(s)
    start = wide.gradients(parts, s)
    assert start["support"] == use.sum(0).tolist()
    z = (x - ck["mu"]) / ck["sd"]
    for k, head in enumerate(model.HEADS):
        t = traces[head]
        assert not t["reserve"] and 0 < t["steps"] <= model.MAX_STEPS
        assert t["n"] == v1[head]["n"] and t["positive"] == v1[head]["positive"]
        sel = use[:, k]
        value, g = model.binary_objective(ck["beta"][:, k], z[sel], y[sel, k], ck["offset"][k])
        assert value == pytest.approx(t["final"], abs=1e-13)
        assert value == pytest.approx(v1[head]["final"], abs=1e-9)
        assert np.abs(g).max() == pytest.approx(t["max_gradient"], abs=1e-12)
        assert max(t["max_gradient"], t["conditioned_max_gradient"]) < 1e-5
        g0 = x[sel].astype(float).T @ (ck["prior"][k] - y[sel, k]) / sel.sum()
        assert start["gradient"][k] == pytest.approx(np.linalg.norm(g0), abs=1e-12)
        assert start["initial_loss"][k] == pytest.approx(v1[head]["initial"], abs=1e-12)
    buf = BytesIO()
    np.savez(buf, **ck)
    buf.seek(0)
    with np.load(buf, allow_pickle=False) as restored:
        q, p = wide.predict(parts, restored)
    np.testing.assert_allclose(q, model.predict(x, ck)[0], atol=1e-14, rtol=0)
    np.testing.assert_allclose(q, model.predict(x, reference)[0], atol=1e-5, rtol=0)
    np.testing.assert_allclose(p.sum(1), 1, atol=model.EPS)
    np.testing.assert_allclose(wide.predict(x[-1:], ck)[0], q[-1:], atol=1e-14)


def test_sparse_head_reserve_conditional_masks_and_design_limits():
    rng = np.random.default_rng(559)
    s = np.tile(np.arange(-1, 6), 160)
    s[np.flatnonzero(s == 5)[:61]] = 0
    n = len(s)
    x = rng.normal(size=(n, 320)).astype(np.float32)
    issue = np.arange(n, dtype=np.int64) * model.DAY
    ck, traces = wide.readout(x, s, issue)
    # J has only 99 positives. Both follow-ups have exactly width observations.
    assert [k for k in model.HEADS if traces[k]["reserve"]] == ["J", "Rup", "Rdown"]
    assert np.all(ck["beta"][:, (1, 3, 4)] == 0)
    q, _ = wide.predict(x[:2], ck)
    for k in (1, 3, 4):
        np.testing.assert_allclose(q[:, k], ck["prior"][k])
    with pytest.raises(ValueError, match="DESIGN"):
        wide.readout(x[:320], s[:320], issue[:320])
    with pytest.raises(ValueError, match="DESIGN"):
        wide.readout(x, s, issue[::-1])
    with pytest.raises(ValueError, match="INPUT"):
        wide.predict((x, x[1:]), ck)
    with pytest.raises(ValueError, match="BUDGET"):
        wide.predict(np.zeros((1, wide.MAX_WIDTH + 1)), ck)
    x[-1, 0] = np.inf
    with pytest.raises(ValueError, match="DESIGN"):
        wide.readout(x, s, issue)


def test_cholesky_is_initial_hessian_with_ridge_in_original_units():
    rng = np.random.default_rng(349)
    a = rng.normal(size=(wide.ROWS + 11, 90))
    a[:, 3:] = a[:, :1] + .005 * a[:, 3:]
    truth = rng.random(len(a)) < .1
    prior = .1
    offset = np.log(prior / (1-prior))
    L = wide._factor(a, prior)
    expected = model.RIDGE * np.eye(a.shape[1]) + prior*(1-prior) * (a.T @ a) / len(a)
    np.testing.assert_allclose(L @ L.T, expected, rtol=1e-12, atol=1e-12)
    beta, proof = wide._solve(a, truth, prior, offset)
    assert proof["steps"] <= 50 and proof["initial_gradient"] > 0
    loss, gradient = model.binary_objective(beta, a, truth, offset)
    assert loss < proof["initial"] and np.abs(gradient).max() < 1e-5
