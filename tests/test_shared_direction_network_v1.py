"""The shared network learns only from the past, survives a restart exactly and never sees a scored year."""

import numpy as np
import pytest
import torch

from gx1.audit import long_history_networks_v1 as nets
from gx1.audit import shared_direction_network_v1 as shared
from tests.test_native_m5_selective_direction_v1 import bars

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def small(monkeypatch):
    torch.set_num_threads(1)
    for owner in (nets, shared):
        monkeypatch.setattr(owner, "STEPS", (1, 3))
        monkeypatch.setattr(owner, "FIRST", 5800)
    monkeypatch.setattr(shared, "BATCH", 64)
    monkeypatch.setattr(shared, "WARMUP", 5)
    monkeypatch.setattr(shared, "RATE", 3e-3)
    monkeypatch.setitem(shared.VARIANTS, "SHARED", (32, 1, 4, True))
    monkeypatch.setitem(shared.VARIANTS, "PLAIN", (32, 1, 4, False))


@pytest.fixture(scope="module")
def data():
    return bars(9000)


def world(data, side=None):
    market = nets.Market(data, CPU, 6300)
    if side is None:
        side = np.where(market.x[0, :, 0].numpy() > 0, 1, -1).astype(np.int8)
        side[np.random.default_rng(3).random(len(side)) < 0.4] = 0
    rows = {2015: np.arange(7600, 7900), 2016: np.arange(8200, 8500), 2017: np.arange(8600, 8800)}
    return market, side, np.ones(len(data), bool), rows


def forecasts(folder, variant="SHARED"):
    return {y: torch.load(folder / f"{variant}_1_{y}.pt", weights_only=True)["p"].numpy() for y in (2015, 2016, 2017)}


def go(data, out, resume=None, side=None, variant="SHARED", years=(2015, 2016, 2017), passes=4):
    out.mkdir()
    market, side, resolved, rows = world(data, side)
    shared.train(market, data, side, resolved, rows, variant, 1, out, resume, years, passes)
    return side, rows


def test_learns_a_visible_signal_with_and_without_the_first_stage(data, tmp_path):
    for variant in ("SHARED", "PLAIN"):
        side, rows = go(data, tmp_path / variant, variant=variant, passes=12)
        p, s = forecasts(tmp_path / variant, variant)[2016], side[rows[2016]]
        assert nets.banks.auc(p[s != 0], s[s != 0] > 0) > 0.8


def test_outcomes_after_the_purge_line_change_nothing_before(data, tmp_path):
    side, rows = go(data, tmp_path / "a")
    other = side.copy()
    other[rows[2016][0] - 288:] *= -1
    go(data, tmp_path / "b", side=other)
    a, b = forecasts(tmp_path / "a"), forecasts(tmp_path / "b")
    assert np.array_equal(a[2015], b[2015]) and np.array_equal(a[2016], b[2016]) and not np.array_equal(a[2017], b[2017])


def test_later_prices_change_no_earlier_forecast(data, tmp_path):
    side, _ = go(data, tmp_path / "a", years=(2015,))
    changed = data.copy()
    changed.loc[7900:, ["open", "high", "low", "close"]] *= 1.5
    go(changed, tmp_path / "b", side=side, years=(2015,))
    one, two = (torch.load(tmp_path / k / "SHARED_1_2015.pt", weights_only=True)["p"] for k in "ab")
    assert torch.equal(one, two)


def test_restart_equals_an_unbroken_run(data, tmp_path):
    go(data, tmp_path / "whole")
    go(data, tmp_path / "part")
    for y in (2016, 2017):
        (tmp_path / "part" / f"SHARED_1_{y}.pt").unlink()
    go(data, tmp_path / "rest", resume=tmp_path / "part")
    whole = forecasts(tmp_path / "whole")
    for y in (2016, 2017):
        rest = torch.load(tmp_path / "rest" / f"SHARED_1_{y}.pt", weights_only=True)["p"].numpy()
        assert np.array_equal(whole[y], rest)
    with pytest.raises(ValueError, match="RESUME_OTHER_SETTINGS"):
        go(data, tmp_path / "wrong", resume=tmp_path / "part", passes=6)


def test_updates_draw_new_and_old_rows_equally_and_only_before_the_line():
    years, side = np.repeat(np.arange(2010, 2020), 1000), np.tile([1, 0, -1, 0], 2500)
    usable, rng = np.arange(7700), np.random.default_rng(1)
    first = shared.year_draws(2015, 2015, usable[:4700], years, side, rng, 6)
    later = shared.year_draws(2018, 2015, usable, years, side, rng, 6)
    assert len(first) == 6 and len(later) == 3
    for pick in later:
        assert len(np.unique(pick)) == len(pick) and pick.max() < 7700
        assert (years[pick] >= 2016).sum() == (years[pick] < 2016).sum()
        assert 2 < (side[pick] != 0).sum() / (side[pick] == 0).sum() < 4


def test_hidden_patches_are_not_visible():
    net = shared.Shared(61, (32, 1, 4, True), 64, 4, 5).eval()
    w = [torch.randn(8, 64, 5) for _ in range(2)]
    seen = {}
    net.body.register_forward_hook(lambda m, i, o: seen.setdefault("z", []).append(i[0].detach()))
    for scale in (1.0, 9.0):
        torch.manual_seed(5)
        net.fill_loss([v * scale for v in w])
    same = (seen["z"][0] == seen["z"][1]).all(-1)
    torch.manual_seed(5)
    gone = torch.rand(8, 32) < shared.FILL_HIDDEN
    assert torch.equal(same[:, 2:], gone) and same[:, :2].all()


def test_helper_answers_are_scaled_later_prices(data):
    truth = shared.outcomes(data, np.zeros(len(data), np.int8), np.ones(len(data), bool), CPU)
    lc, vol = nets.banks.inputs(data)
    np.testing.assert_allclose(truth["moves"][7000, 1].item(), np.clip((lc[7048] - lc[7000]) / vol[7000] / 48**0.5, -5, 5), rtol=1e-5)
