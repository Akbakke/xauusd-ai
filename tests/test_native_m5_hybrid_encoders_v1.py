"""Synthetic encoder regressions; no XAUUSD input, fit admission or viability claim."""

from io import BytesIO

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_hybrid_encoders_v1 as enc


def _data(n=470):
    rng = np.random.default_rng(71)
    clock = np.arange(n, dtype=np.int64) * enc.M5_NS
    clock[170:] += 576 * enc.M5_NS
    close = 2000. + rng.normal(size=n).cumsum()
    opened = close + rng.normal(size=n)
    high = np.maximum(close, opened) + rng.random(n)
    low = np.minimum(close, opened) - rng.random(n)
    ohlc = np.stack([opened, high, low, close], axis=1)
    ohlc[165] = 1997.
    return clock, ohlc


@pytest.fixture(scope="module")
def data():
    clock, prices = _data()
    ids = np.arange(100, 165, dtype=np.int64)
    x = enc.channels(clock, prices)
    cutoff = int(clock[164] + 289 * enc.M5_NS)
    return enc.Prefix(x, clock, ids, cutoff), x, clock, prices


def _reload(model):
    b = BytesIO()
    np.savez(b, **model)
    b.seek(0)
    with np.load(b, allow_pickle=False) as archive:
        result = dict(archive.items())
    assert enc.digest(model) == enc.digest(result)
    return result


def test_channel_semantics_and_gaps(data):
    _, x, clock, p = data
    assert np.isnan(x[0]).all()
    assert np.isfinite(x[1:]).all()
    o, h, low, c = p[164]
    expected = np.arcsinh(1e4*np.log(np.array([
        c/p[163, 3], o/p[163, 3], c/o, h/low, h/max(o,c), min(o,c)/low])))
    np.testing.assert_allclose(x[164, :6], expected)
    assert x[164, 6] == pytest.approx(2*(c-low)/(h-low)-1)
    assert x[165, 6] == x[165, 9] == 0 and x[164, 9] == 1
    assert x[170, 8] == 0 and x[169, 8] == 1
    assert x[170, 7] == pytest.approx(np.log(577))
    assert clock[170]-clock[169] == enc.M5_NS * 577


def test_clock_and_maturity_fail_closed(data):
    p, x, clock, prices = data
    for value in [np.nan, 0., -1., np.inf]:
        invalid = prices.copy()
        invalid[11, 3] = value
        with pytest.raises(ValueError, match="PRICE"):
            enc.channels(clock, invalid)
    invalid = prices.copy()
    invalid[99, 1] = prices[99, 2]
    with pytest.raises(ValueError, match="OHLC"):
        enc.channels(clock, invalid)
    duplicate = clock.copy()
    duplicate[34] = duplicate[33]
    with pytest.raises(ValueError, match="CLOCK"):
        enc.channels(duplicate, prices)
    for idx in [np.array([95, 96]), np.array([99, 99]), np.array([101, 100]), np.array([999])]:
        with pytest.raises(ValueError, match="WINDOW"):
            enc.Prefix(x, clock, idx, int(p.meta["cutoff_ns"]))
    with pytest.raises(ValueError, match="WINDOW"):
        enc.Prefix(np.column_stack((x, x[:, -1])), clock, p.idx, int(p.meta["cutoff_ns"]))
    with pytest.raises(ValueError, match="MATURITY"):
        enc.Prefix(x, clock, p.idx, int(clock[164] + enc.M5_NS * 288))
    with pytest.raises(ValueError, match="MATURITY"):
        enc.Prefix(x, clock, np.append(p.idx, 171), int(p.meta["cutoff_ns"]))
    assert len(p.x) == p.idx[-1]+1 and not p.x.flags.writeable


def test_ts_alignment_and_hierarchical_loss(data):
    p, *_ = data
    x = enc._batch(p.x, p.idx[:3])
    a, b, ma, mb, k = enc._views(x, 0)
    assert torch.equal(a[:, -k:], b[:, :k])
    assert not torch.equal(ma[:, -k:], mb[:, :k])
    z = torch.eye(4)[None]
    assert enc._contrast(z, z) < enc._contrast(z, z.roll(1, dims=1))
    left = torch.zeros(3, 4, 8, requires_grad=True)
    right = torch.zeros_like(left)
    # Every instance has 2*B-1 equiprobable alternatives at all 3 levels.
    expected = .5*(3*np.log(5)+np.log(7)+np.log(3))/3
    assert enc._loss(left, right).item() == pytest.approx(expected)


def test_mechanics_roundtrip_and_identical_start(data):
    p, x, clock, prices = data
    initial = enc.ts_stage(p, "INITIAL")
    warm = _reload(enc.ts_stage(p, "WARM"))
    cold = enc.ts_stage(p, "COLD", warm)
    assert initial["initial_sha"] == warm["initial_sha"] == cold["initial_sha"]
    assert initial["updates"] == 0 and warm["updates"] == 2 and cold["updates"] == 1
    assert warm["expected_cold_sha"] == cold["verified_cold_sha"]
    assert warm["first_gradient"] > 0 and cold["first_gradient"] > 0
    bad = dict(warm, expected_cold_sha=np.array("not_the_saved_digest"))
    with pytest.raises(ValueError, match="COLD_REPLAY"):
        enc.ts_stage(p, "COLD", bad)
    with pytest.raises(ValueError, match="INFERENCE"):
        enc.encode(cold, x, p.idx)
    changed = prices.copy()
    changed[100] *= 1.5
    other = enc.Prefix(enc.channels(clock, changed), clock, p.idx, int(p.meta["cutoff_ns"]))
    with pytest.raises(ValueError, match="COLD_PREFIX"):
        enc.ts_stage(other, "COLD", warm)
    assert np.array_equal(np.sort(np.concatenate(enc._batches(p.idx))), p.idx)


def test_exact_multiple_pooling_and_hydra_competition():
    raw = torch.tensor([[[-1., 1., 2., 0., 5.], [0., -3., -1., 0., 0.]]])
    np.testing.assert_allclose(enc._pools(raw).numpy(), [[.6, 2, 8/3, 7/3, 0, 0, 0, -1]])
    v = torch.arange(8, dtype=torch.float32).reshape(1, 8, 1).repeat(1, 4, 5)
    z = enc._hydra(v).reshape(4, 16)
    assert torch.allclose(z[:, 7], torch.full((4,), np.sqrt(35), dtype=z.dtype))
    assert torch.allclose(z[:, 8], torch.full((4,), np.sqrt(5), dtype=z.dtype))
    assert z.count_nonzero() == 8


@pytest.mark.parametrize("kind", ["S0", "S", "MultiRocket", "HYDRA"])
def test_future_mutation_single_batch_serialization_and_input_effect(data, kind):
    p, x, clock, prices = data
    model = enc.fit(p, kind)
    checksum = enc.digest(model)
    frozen = _reload(model)
    assert model["input_sha"] == p.meta["input_sha"]
    assert model["clock_sha"] == p.meta["clock_sha"]
    assert model["last_ns"].item() == clock[p.idx[-1]]
    assert model["updates"] == (3 if kind == "S" else 0)
    if kind == "S":
        assert model["examples"] == len(p.idx)
        ref = enc.fit(p, "S0")
        assert model["initial_sha"] == ref["initial_sha"]
        assert not np.array_equal(model["net_first.weight"], ref["net_first.weight"])
    if kind in enc.DILATIONS:
        assert model["projection"].shape == (enc.WIDTHS[kind], 64)
        np.testing.assert_allclose(model["projection"].T @ model["projection"],
                                   np.eye(64), atol=1e-6)
    if kind == "MultiRocket":
        for key in (k for k in model if k.startswith("source_")):
            assert np.isin(model[key], p.idx).all()

    t = 209
    one = np.array([t], dtype=np.int64)
    many = np.arange(191, 265, dtype=np.int64)
    assert clock[t] >= p.meta["cutoff_ns"]
    a = enc.encode(model, x, one)
    b = enc.encode(frozen, x, many)
    assert a.shape == (1, 64 if kind in enc.DILATIONS else 128)
    np.testing.assert_allclose(a[0], b[t-many[0]], atol=2e-5, rtol=2e-5)
    changed = prices.copy()
    changed[t+1:] *= np.linspace(.7, 1.3, len(x)-t-1)[:, None]
    other = enc.channels(clock, changed)
    np.testing.assert_array_equal(x[:t+1], other[:t+1])
    np.testing.assert_array_equal(a, enc.encode(frozen, other, one))
    changed[t] *= 1.1
    assert not np.allclose(a, enc.encode(model, enc.channels(clock, changed), one))
    assert enc.digest(model) == checksum == enc.digest(frozen)


def test_endpoint_matches_clock_and_original_masks(data):
    p, *_ = data
    x = enc._batch(p.x, p.idx[:6])
    sizes = set()
    for step in range(100):
        old_a, old_b, old_ma, old_mb, size = enc._views(x, step)
        a, b, ma, mb, k = enc._views(x, step, endpoint=True)
        sizes.add(k)
        left = old_a.shape[1] - size
        tail = old_b.shape[1] - size
        assert k == size and tail > 0 and left > 0
        assert a.shape == old_a.shape and torch.equal(b, old_b)
        assert torch.equal(a, x[:, tail:]) and torch.equal(b, x[:, left:])
        assert torch.equal(a[:, -k:], b[:, -k:]) and torch.equal(a[:, -1], x[:, -1])
        assert torch.equal(old_ma[:, -k:], ma[:, -k:])
        assert torch.equal(old_mb[:, :k], mb[:, -k:])
        for old, new in ((old_ma, ma), (old_mb, mb)):
            assert torch.equal(old.sum(1), new.sum(1))
        if tail < left:
            assert torch.equal(old_ma[:, tail:left], ma[:, :left-tail])
        if k < tail:
            assert torch.equal(old_mb[:, k:tail], mb[:, k:tail])
    assert sorted(sizes) == enc.endpoint_recipe()["sizes"]


def test_endpoint_instrumented_gradients_and_cold(data, monkeypatch):
    p, *_ = data
    init = enc.ts_stage(p, "INITIAL", endpoint=True)
    assert enc.digest(init) == enc.digest(enc.ts_stage(p, "INITIAL"))
    # Same two updates, independent uninstrumented forward/backward.
    net = enc._initial()
    opt = torch.optim.AdamW(net.parameters(), lr=enc.LR, weight_decay=enc.DECAY)
    expected, actual = [], []
    for step, ids in enumerate(enc._batches(p.idx)[:2]):
        a, b, ma, mb, k = enc._views(enc._batch(p.x, ids), step, endpoint=True)
        opt.zero_grad(set_to_none=True)
        enc._loss(net(a, ma)[:, -k:], net(b, mb)[:, -k:]).backward()
        expected.append([v.grad.clone() for v in net.parameters()])
        opt.step()
    original = torch.nn.utils.clip_grad_norm_

    def capture(params, *args, **kwargs):
        params = list(params)
        actual.append([v.grad.clone() for v in params])
        return original(params, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(torch.nn.utils, "clip_grad_norm_", capture)
        warm = _reload(enc.ts_stage(p, "WARM", endpoint=True))
    assert len(actual) == len(expected) == int(warm["updates"]) == 2
    assert all(torch.equal(a,b) for step, want in zip(actual, expected, strict=True)
               for a,b in zip(step, want, strict=True))
    cold = enc.ts_stage(p, "COLD", warm, endpoint=True)
    assert cold["verified_cold_sha"] == warm["expected_cold_sha"] == enc.digest(enc._state(net,opt))
    np.testing.assert_array_equal(warm["endpoint_last_block"], cold["endpoint_first_block"])
    assert cold["updates"] == 1
    with pytest.raises(ValueError, match="COLD_ALIGNMENT"):
        enc.ts_stage(p, "COLD", warm)


def test_endpoint_counts_and_causal_encode(data):
    p, x, clock, prices = data
    state = _reload(enc.ts_stage(p, "FIT", endpoint=True))
    np.testing.assert_array_equal(state["endpoint_offsets"], np.arange(-11, 1))
    assert state["endpoint_original_direct"][-1] == 0
    assert (state["endpoint_direct"] == len(p.idx)).all()
    assert (state["endpoint_hidden_grad"] == len(p.idx)).all()
    assert (state["endpoint_visible"] > 0).all()
    np.testing.assert_array_equal(state["endpoint_visible"], state["endpoint_input_grad"])
    assert state["endpoint_visible"].shape == (2, 12)
    assert state["endpoint_first_sizes"].sum() == state["endpoint_last_sizes"].sum() == 1
    t = 209
    single = np.array([t])
    changed = prices.copy()
    changed[t+1:] *= 1.1
    z = enc.encode(state, x, single)
    np.testing.assert_array_equal(z, enc.encode(state, enc.channels(clock, changed), single))
    np.testing.assert_allclose(z[0], enc.encode(state, x, np.arange(t-30, t+1))[-1],
                               rtol=2e-5, atol=2e-5)
    changed[t] *= 1.1
    assert not np.allclose(z, enc.encode(state, enc.channels(clock, changed), single))


@pytest.mark.parametrize("endpoint", [False, True])
def test_two_epoch_continuation_requires_matching_first_fit(data, endpoint):
    p, *_ = data
    first = _reload(enc.ts_stage(p, "FIT", endpoint=endpoint))
    def run(state):
        return enc.ts_stage(p, "FIT", endpoint=endpoint, epochs=2, first_fit=state)
    second = _reload(run(first))
    assert second["updates"] == 2*first["updates"]
    assert second["examples"] == 2*len(p.idx)
    assert second["epoch_loss"][0] == first["average_loss"]
    assert second["epoch_loss"].mean() == pytest.approx(second["average_loss"])
    assert second["first_sha"] == enc.digest({k:v for k,v in first.items() if k.startswith("net_")})
    assert second["endpoint_direct"][-1] == (2*len(p.idx) if endpoint else 0)
    assert not np.array_equal(first["net_last.weight"], second["net_last.weight"])
    assert np.array_equal(np.concatenate(enc._batches(p.idx, second=True)),
                          np.random.default_rng(enc.SEED+1).permutation(p.idx))
    with pytest.raises(ValueError, match="FIRST_REPLAY"):
        run(dict(first, **{"net_last.weight": first["net_last.weight"] + .1}))
    for bad in (dict(first, updates=np.array(0)), dict(first, initial_sha=np.array("wrong")),
                dict(first, clock_sha=np.array("wrong"))):
        with pytest.raises(ValueError, match="FIRST_FIT"):
            run(bad)
    with pytest.raises(ValueError, match="FIRST_FIT"):
        enc.ts_stage(p, "FIT", endpoint=not endpoint, epochs=2, first_fit=first)
    for stage, epochs, proof in (("WARM",2,first), ("FIT",3,first), ("FIT",2,None), ("FIT",1,first)):
        with pytest.raises(ValueError, match="EPOCHS"):
            enc.ts_stage(p, stage, endpoint=endpoint, epochs=epochs, first_fit=proof)
