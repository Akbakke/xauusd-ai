"""Bounded synthetic tests. No market data or GPU setup."""
from io import BytesIO

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_hybrid_original_ts_v1 as ts


@pytest.fixture(autouse=True)
def _fork():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(33)
        yield


def _data(n=10):
    x = np.random.default_rng(900).normal(size=(320,n)).astype(np.float32)
    x[:,9] = np.arange(len(x)) % 2
    return x, np.arange(200,234,dtype=np.int64)


def _roundtrip(state):
    buf = BytesIO()
    np.savez(buf, **state)
    buf.seek(0)
    with np.load(buf,allow_pickle=False) as file:
        result = dict(file.items())
    assert ts.price.digest(result) == ts.price.digest(state)
    return result


def test_architecture_and_gradient_against_unsliced_convolutions(monkeypatch):
    net = ts._Network(10).eval()
    assert sum(p.numel() for p in net.parameters()) == 637824
    assert [z.a.dilation[0] for z in net.blocks] == [2**i for i in range(11)]
    assert len(net.blocks)==11 and net.blocks[-1].skip.kernel_size == (1,)
    assert net.dropout.p == .1 and net.blocks[-1].b.out_channels == 320
    assert ts.recipe()["widths"] == [64]*10+[320]
    x = torch.randn(2,17,10,requires_grad=True)
    v = torch.randn(2,17,320)
    def compare():
        net.zero_grad(set_to_none=True)
        x.grad = None
        y = net(x)
        (y*v).mean().backward()
        return [y.detach(), x.grad, *(p.grad for p in net.parameters())]
    fast = compare()
    assert net.blocks[-1].a.weight.grad[..., (0,2)].count_nonzero() == 0
    assert net.blocks[-1].a.weight.grad[..., 1].count_nonzero() > 0
    monkeypatch.setattr(ts, "_conv", lambda layer, value: layer(value))
    for a,b in zip(fast,compare(),strict=True):
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)


@pytest.mark.parametrize("length", [96,192])
def test_views_are_aligned_and_channel_independent(length):
    x = torch.arange(length,dtype=torch.float32)[None,:,None].repeat(8,1,10)
    seen = set()
    for step in range(16):
        a,b,k = ts._views(x,step)
        other = ts._views(x.repeat(1,1,2),step)
        assert 2 <= k == other[2] <= length
        assert torch.equal(a[0][:,-k:], b[0][:,:k])
        assert np.array_equal(a[2]+a[0].size(1)-k,b[2])
        for v,w in zip((a,b),other[:2],strict=True):
            assert torch.equal(v[1],w[1]) and np.array_equal(v[2],w[2])
            assert 0 <= v[2].min() and v[2].max() + v[0].size(1) <= length
        seen.update(b[2].tolist())
    assert len(seen)>1


def test_objective_gradient_matches_independent_owner():
    a,b = [torch.randn(5,19,7,requires_grad=True) for _ in range(2)]
    x,y = ts._hierarchy(a,b),ts.price._loss(a,b)
    torch.testing.assert_close(x,y,rtol=2e-6,atol=1e-7)
    for lhs,rhs in zip(torch.autograd.grad(x,(a,b)),torch.autograd.grad(y,(a,b)),strict=True):
        torch.testing.assert_close(lhs,rhs,rtol=2e-6,atol=1e-7)


def test_masked_reconstruction_cannot_see_current_prices():
    x, _ = _data()
    z = torch.from_numpy(x[:96][None].copy())
    other = z.clone()
    other[:, -1, :7] += 1.
    net = ts._Network(10).eval()
    head = torch.nn.Linear(320,7)
    loss, latent = ts._market(net, head, z)
    _, changed = ts._market(net, head, other)
    assert torch.equal(latent, changed)
    loss.backward()
    assert z.grad[:, -1].count_nonzero() == 0
    assert z.grad[:, :-1].count_nonzero() > 0 and latent.grad.count_nonzero() > 0
    # Location is undefined on a true zero span.
    z = torch.from_numpy(x[1:97][None].copy())
    assert z[0,-1,9] == 0
    other = z.clone()
    other[:, -1, 6] += 1.
    assert torch.equal(ts._market(net,head,z)[0],ts._market(net,head,other)[0])


def test_swa_mechanics_and_cold_replay():
    x,idx = _data()
    kw = dict(length=96,device="cpu",market=True)
    initial = ts.stage(x,idx,mode="INITIAL",**kw)
    warm = _roundtrip(ts.stage(x,idx,mode="WARM",**kw))
    cold = ts.stage(x,idx,mode="COLD",warm=warm,**kw)
    assert initial["initial_sha"] == warm["initial_sha"] == cold["initial_sha"]
    assert warm["expected_cold_sha"] == cold["verified_cold_sha"]
    assert warm["swa_count"] == cold["swa_count"] == 3 and warm["saved_count"] == 2
    assert warm["updates"] == 2 and warm["examples"] == 34 and cold["updates"] == 1
    assert warm["market_grad"] > 0 and warm["masked_input_grad"] == 0
    for k in initial:
        if k.startswith("net_"):
            expected = .5*(initial[k]+warm["live_"+k[4:]])
            np.testing.assert_allclose(warm[k], expected, atol=1e-7, rtol=1e-6)
    with pytest.raises(ValueError,match="COLD_REPLAY"):
        ts.stage(x,idx,mode="COLD",warm=dict(warm,expected_cold_sha=np.array("invalid")),**kw)
    with pytest.raises(ValueError,match="COLD_BINDING"):
        ts.stage(x,idx,mode="COLD",warm=warm,device="cpu",length=96)


@pytest.mark.parametrize("length,n,compact", [(96,10,False),(192,10,False),(96,14,False),(96,10,True)])
def test_frozen_inference_and_future_mutation(length,n,compact):
    x, idx = _data(n)
    idx = idx[:5]
    cfg = dict(device="cpu",length=length)
    init = ts.stage(x,idx,mode="INITIAL",compact=compact,**cfg)
    fit = _roundtrip(ts.stage(x,idx,mode="FIT",compact=compact,**cfg))
    assert init["initial_sha"] == fit["initial_sha"]
    assert fit["examples"] == len(idx) and fit["updates"] == 1 and fit["swa_count"] == 2
    assert fit["first_gradient"] > 0 and fit["loss"] > 0
    assert (fit["input_grad"] <= fit["visible"]).all()
    assert (fit["hidden_grad"] <= fit["direct"]).all()
    before = ts.price.digest(fit)
    t = np.array([270])
    a = ts.encode(fit,x,t,**cfg)
    batch = ts.encode(fit,x,np.arange(265,275),**cfg)
    x[271:] *= -4
    future = ts.encode(fit,x,t,**cfg)
    zero = ts.encode(init,x,t,**cfg)
    for name in ("last","pool","initial"):
        assert a[name].shape == (1,128 if compact else 320) and a[name].dtype==np.float32
        np.testing.assert_array_equal(a[name],future[name])
        np.testing.assert_allclose(a[name][0],batch[name][5],rtol=2e-5,atol=2e-5)
    only = ts.encode(fit,x,t,outputs=("last",),**cfg)
    assert list(only) == ["last"]
    np.testing.assert_array_equal(a["last"],only["last"])
    np.testing.assert_array_equal(a["initial"],zero["last"])
    assert not np.array_equal(a["last"],a["initial"])
    x[270,0] += 10
    assert not np.array_equal(a["last"],ts.encode(fit,x,t,**cfg)["last"])
    assert ts.price.digest(fit) == before


def test_bad_indices_and_unsupported_stages():
    x,idx = _data()
    for bad in (np.array([95,100]),idx[::-1],np.array([110,110])):
        with pytest.raises(ValueError,match="ROWS"):
            ts.stage(x,bad,mode="FIT",device="cpu",length=96)
    x[199,0] = np.nan
    with pytest.raises(ValueError,match="PREFIX"):
        ts.stage(x,idx,mode="INITIAL",device="cpu",length=96)


def test_same_view_digest_and_no_rng_leak():
    x, idx = _data()
    seed = torch.get_rng_state()
    config = dict(length=96,mode="FIT",device="cpu")
    plain = ts.stage(x, idx[:5], **config)
    compact = ts.stage(x, idx[:5], compact=True, **config)
    market = ts.stage(x, idx[:5], market=True, **config)
    assert plain["views_sha"] == compact["views_sha"] == market["views_sha"]
    assert plain["initial_sha"] == market["initial_sha"]
    assert market["decoder_parameters"] == 2247
    assert plain["contrastive_loss"] == market["contrastive_loss"]
    assert torch.equal(seed,torch.get_rng_state())


@pytest.mark.parametrize("length", [2, 17, 96, 192])
def test_linear_form_keeps_original_parameters_and_gradients(monkeypatch, length):
    torch.manual_seed(417)
    net = ts._Network(10).eval()
    x = torch.randn(2, length, 10, requires_grad=True)
    v = torch.randn(2, length, 320)
    def run():
        y = net(x)
        grads = torch.autograd.grad((v*y).mean(), (x, *net.parameters()))
        return (y, *grads)
    # Native CPU convolution with explicit full padding is the independent reference.
    monkeypatch.setattr(ts, "_conv", lambda layer, z: layer(z))
    expected = run()
    monkeypatch.setattr(ts, "_conv", ts._linear_conv)
    actual = run()
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
