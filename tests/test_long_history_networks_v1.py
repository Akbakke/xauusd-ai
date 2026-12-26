"""Networks see only the past, can learn a planted signal, and the readout equals a direct ridge."""

import numpy as np
import pytest
import torch

from gx1.audit import long_history_networks_v1 as nets
from tests.test_native_m5_selective_direction_v1 import bars

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def small(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(nets, "STEPS", (1, 3))
    monkeypatch.setattr(nets, "FIRST", 5800)
    monkeypatch.setattr(nets, "TS_BATCH", 16)


def test_future_bars_do_not_matter():
    data = bars(7000)
    changed = data.copy()
    changed.loc[6501:, ["open", "high", "low", "close"]] *= 1.5
    changed.loc[6501:, "volume"] += 500
    t = torch.arange(6400, 6501)
    one, two = (nets.Market(d, CPU, 6300) for d in (data, changed))
    for j in range(2):
        assert torch.equal(one.window(t, j), two.window(t, j))
    assert torch.equal(one.f[t], two.f[t])
    w = one.window(t, 1)
    assert w.shape == (101, 64, 5) and (w[:, -1, 0] == 0).all()  # last step is the issue bar itself
    lc = np.log(data.close.to_numpy())
    vol = nets.banks.inputs(data)[1]
    np.testing.assert_allclose(w[5, -3, 0].item(), (lc[6405 - 6] - lc[6405]) / (vol[6405] * 3**0.5) / 4, rtol=1e-4)


def test_transformer_learns_a_visible_signal_and_marks_epochs(monkeypatch):
    monkeypatch.setattr(nets, "BATCH", 64)
    monkeypatch.setattr(nets, "WARMUP", 5)
    monkeypatch.setattr(nets, "WIDTH", 32)
    monkeypatch.setattr(nets, "LAYERS", 1)
    monkeypatch.setattr(nets, "RATE", 3e-3)
    market = nets.Market(bars(9000), CPU, 6300)
    side = np.where(market.x[0, :, 0].numpy() > 0, 1, -1)
    out = nets.fit_transformer(market, side, np.arange(5800, 8000), np.arange(8300, 8800), 1, epochs=(1, 3))
    assert sorted(out) == [1, 3] and nets.banks.auc(out[3], side[8300:8800] > 0) > 0.9


def test_ts2vec_loss_falls_and_views_align():
    market = nets.Market(bars(9000), CPU, 6300)
    net, opt = nets.new_encoder(CPU)
    before = [p.clone() for p in net.parameters()]
    start, end = nets.continue_ts2vec(net, opt, market, 8000, 60, 1)
    assert end < start and any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))
    same = torch.randn(4, 8, 16)
    same = 5 * same / same.norm(dim=-1, keepdim=True)
    assert nets.hierarchy(same, same) < nets.hierarchy(same, same.roll(1, 1))


def test_readout_matches_direct_ridge():
    market = nets.Market(bars(9000), CPU, 6300)
    net, _ = nets.new_encoder(CPU)
    side = np.random.default_rng(1).choice([-1, 1], 9000)
    fit, score = np.arange(5800, 7800), np.arange(8100, 8200)
    x, z = (torch.cat(list(nets.embed(net, market, r))).double().numpy() for r in (fit, score))
    mean, sd = x.mean(0), x.std(0)
    a = (x - mean) / sd
    y = side[fit].astype(float)
    direct = (z - mean) / sd @ np.linalg.solve(a.T @ a / len(a) + 0.3 * np.eye(a.shape[1]), a.T @ (y - y.mean()) / len(a))
    np.testing.assert_allclose(nets.readout(net, market, side, [fit], score)[0.3], 0.5 + 0.5 * (direct + y.mean()), atol=1e-3)


def test_each_session_gets_its_own_readout():
    market = nets.Market(bars(9000), CPU, 6300)
    net, _ = nets.new_encoder(CPU)
    side, part = np.random.default_rng(1).choice([-1, 1], 9000), np.arange(9000) % 3
    fit, score = np.arange(5800, 7800), np.arange(8100, 8190)
    whole = nets.session_readout(net, market, side, part, [fit], score)[3.0]
    other = np.where(part == 1, -side, side)  # changes one session's outcomes only
    again = nets.session_readout(net, market, other, part, [fit], score)[3.0]
    assert np.array_equal(whole == again, part[score] != 1)
