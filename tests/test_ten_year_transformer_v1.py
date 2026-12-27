"""The ten-year run splits time without overlap, sees both ways alike, stops early and keeps the best pass."""

import numpy as np
import pandas as pd
import pytest
import torch

from gx1.audit import long_history_networks_v1 as nets
from gx1.audit import ten_year_transformer_test_v1 as final
from gx1.audit import window_comparison_v1 as windows
from tests.test_native_m5_selective_direction_v1 import bars

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def small(monkeypatch):
    torch.set_num_threads(1)
    for name, v in dict(STEPS=(1, 3), FIRST=5800, BATCH=64, WARMUP=5, WIDTH=32, LAYERS=1).items():
        monkeypatch.setattr(nets, name, v)


def test_training_validation_and_test_do_not_meet():
    t = pd.DataFrame(dict(time=pd.date_range("2014-12-01", "2026-06-30 23:00", freq="h", tz="UTC").as_unit("ns")))
    fit, valid, test = nets.ten_split(t)
    day = [(str(t.time[r[0]])[:10], str(t.time[r[-1]])[:10]) for r in (fit, valid, test)]
    assert day[0][1] < "2025-12-31" and day[1][0] == "2026-01-01" and day[1][1] < "2026-04-01" and day[2] == ("2026-04-01", "2026-06-30")
    assert valid[0] - fit[-1] > nets.model.PURGE_BARS and test[0] - valid[-1] > nets.model.PURGE_BARS


def test_turned_view_is_the_view_of_a_turned_market():
    data = bars(7000)
    other = data.copy()
    other["open"], other["close"], other["high"], other["low"] = 4e6 / data.open, 4e6 / data.close, 4e6 / data.low, 4e6 / data.high
    one, two = (nets.BothWays(d, CPU, 6300) for d in (data, other))
    t = torch.arange(6400, 6480)
    yes = torch.ones(len(t), dtype=torch.bool)
    for a, b in zip(one.view(t, yes)[0], two.view(t, ~yes)[0]):
        torch.testing.assert_close(a, b, atol=2e-3, rtol=2e-3)
    assert torch.equal(one.view(t, yes)[1], one.g[t]) and torch.equal(one.view(t, ~yes)[1], one.f[t])


@pytest.mark.parametrize("variant", list(nets.TEN_YEARS))
def test_learns_a_visible_signal_and_ignores_undecided_rows(monkeypatch, variant):
    monkeypatch.setattr(nets, "TEN_YEARS", {k: {**v, "rate": 3e-3, **(dict(width=48, layers=2, heads=2) if "width" in v else {})} for k, v in nets.TEN_YEARS.items()})
    market = nets.bars_seen(bars(9000), CPU, 6300, nets.TEN_YEARS[variant])
    side = np.where(market.now[0][:, 0].numpy() > 0, 1, -1)
    sides = np.stack([side, side], 1)
    sides[::3, 0] = 0
    valid = np.arange(8300, 8800)
    weights, p, best, log = nets.fit_ten_years(market, sides, np.arange(5800, 8000), valid, 1, variant, 3, 3)
    assert min(nets.judged(p, sides[valid])[1]) > 0.9 and log[best - 1]["valid_loss"] == min(x["valid_loss"] for x in log)
    net = nets.TwoAnswers(market.f.shape[1], nets.TEN_YEARS[variant])
    net.load_state_dict(weights)
    np.testing.assert_allclose(nets.chances(net, market, valid, nets.TEN_YEARS[variant]["flip"]), p, atol=1e-6)


def test_a_step_in_parts_is_the_same_step(monkeypatch):
    base = dict(dropout=0.0, rate=1e-3, decay=0.2, flip=True)
    monkeypatch.setattr(nets, "TEN_YEARS", dict(WHOLE=base, PARTS=dict(base, part=256)))
    market = nets.BothWays(bars(9000), CPU, 6300)
    sides = np.random.default_rng(1).choice([-1, 0, 1], (9000, 2))
    a, b = (nets.fit_ten_years(market, sides, np.arange(5800, 7400), np.arange(8300, 8500), 1, v, 1, 1) for v in ("WHOLE", "PARTS"))
    np.testing.assert_allclose(a[1], b[1], atol=1e-4)
    assert abs(a[3][0]["train_loss"] - b[3][0]["train_loss"]) < 1e-3


def test_stops_early_on_noise():
    market = nets.bars_seen(bars(9000), CPU, 6300, nets.TEN_YEARS["ASKED"])
    sides = np.random.default_rng(1).choice([-1, 1], (9000, 2))
    *_, best, log = nets.fit_ten_years(market, sides, np.arange(5800, 6800), np.arange(8300, 8800), 1, "ASKED", 30, 2)
    assert len(log) == best + 2 < 30


def test_a_stopped_training_goes_on_as_if_nothing_happened(tmp_path):
    market = nets.bars_seen(bars(9000), CPU, 6300, nets.TEN_YEARS["CALM"])
    sides = np.random.default_rng(1).choice([-1, 1], (9000, 2))
    args = market, sides, np.arange(5800, 6400), np.arange(8300, 8500), 1, "CALM", 3, 3
    whole = nets.fit_ten_years(*args)
    part = nets.fit_ten_years(*args, until=0)
    assert isinstance(part, dict) and len(part["log"]) == 1
    torch.save(part, tmp_path / "UNFINISHED.pt")
    rest = nets.fit_ten_years(*args, saved=torch.load(tmp_path / "UNFINISHED.pt", weights_only=True))
    assert whole[2] == rest[2] and [x["valid_loss"] for x in whole[3]] == [x["valid_loss"] for x in rest[3]]
    np.testing.assert_array_equal(whole[1], rest[1])


def test_chart_bars_are_the_bars_on_the_chart(monkeypatch):
    monkeypatch.setattr(nets, "STEPS", (1, 3, 12, 48, 276))
    data = bars(12000, start="2024-02-20")  # over the change to summer time in New York
    seen = nets.ChartBars(data, CPU, 9000, 8)
    log = {k: np.log(data[k].to_numpy()) for k in ("open", "high", "low", "close")}
    vol = nets.banks.inputs(data)[1]
    local = data.time.dt.tz_convert("America/New_York").dt.tz_localize(None) + pd.Timedelta(hours=7)
    keys = [data.time, data.time.dt.floor("15min"), data.time.dt.floor("h"), local.dt.floor("4h"), local.dt.floor("D")]
    for j, (m, key) in enumerate(zip(nets.STEPS, keys)):
        key = key.reset_index(drop=True)
        names = key.drop_duplicates().tolist()
        for t in (9000, 9001, 10007, 11999):
            at = names.index(key[t])
            w = seen.window(torch.tensor([t]), j)[0].numpy()
            assert w.shape == (8, 6)
            for s in range(8):
                rows = np.flatnonzero((key == names[at - 7 + s]).to_numpy())
                rows, before = rows[rows <= t], rows[0] - 1
                e, top, floor = rows[-1], log["high"][rows].max(), log["low"][rows].min()
                want = [(log["close"][e] - log["close"][t]) / (vol[t] * m**0.5) / 4, (log["close"][e] - log["close"][before]) / (vol[e] * m**0.5),
                        (top - floor) / (vol[e] * m**0.5), (2 * log["close"][e] - top - floor) / (top - floor)]
                np.testing.assert_allclose(w[s, :4], want, atol=1e-3, rtol=1e-3)
                assert w[s, 5] == (1 if s < 7 else np.float32(min(len(rows) / m, 1)))


def test_chart_bars_see_no_future_and_turn_over(monkeypatch):
    monkeypatch.setattr(nets, "STEPS", (1, 3, 12))
    data = bars(8000)
    changed = data.copy()
    changed.loc[7001:, ["open", "high", "low", "close"]] *= 1.5
    changed.loc[7001:, "volume"] += 500
    other = data.copy()
    other["open"], other["close"], other["high"], other["low"] = 4e6 / data.open, 4e6 / data.close, 4e6 / data.low, 4e6 / data.high
    one, two, three = (nets.ChartBars(d, CPU, 6300, 16) for d in (data, changed, other))
    t = torch.arange(6900, 7001)
    yes = torch.ones(len(t), dtype=torch.bool)
    for a, b, c, d in zip(one.view(t, ~yes)[0], two.view(t, ~yes)[0], one.view(t, yes)[0], three.view(t, ~yes)[0]):
        assert torch.equal(a, b)
        torch.testing.assert_close(c, d, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("name", list(nets.WINDOWS))
def test_every_window_can_be_taught(monkeypatch, name):
    monkeypatch.setattr(nets, "WINDOWS", {k: {**v, "rate": 3e-3, "dropout": 0.1} for k, v in nets.WINDOWS.items()})
    data = bars(9000)
    how = nets.WINDOWS[name]
    market = nets.bars_seen(data, CPU, 6300, how)
    move = np.r_[0, np.diff(np.log(data.close.to_numpy()))]
    sides = np.repeat(np.where(move > 0, 1, -1)[:, None], 2, 1)
    valid = np.arange(8300, 8700)
    weights, p, best, log = nets.fit_ten_years(market, sides, np.arange(5800, 8000), valid, 1, name, 3, 3)
    assert min(nets.judged(p, sides[valid])[1]) > 0.85


def test_the_final_networks_see_the_window_that_won():
    assert {v["chart"] for v in nets.TEN_YEARS.values()} == {64} and nets.WINDOWS["CHART_64"] == nets.TEN_YEARS["CALM"] and nets.WINDOWS["ROLLING_64"]["chart"] is None


def test_windows_are_judged_before_2026():
    t = pd.DataFrame(dict(time=pd.date_range("2014-12-01", "2025-12-31 23:00", freq="h", tz="UTC").as_unit("ns")))
    fit, valid, rest = nets.ten_split(t, nets.WINDOW_SPLIT)
    assert t.time[fit[-1]] < pd.Timestamp("2023-12-31", tz="UTC") and t.time[valid[0]].year == 2024 and t.time[valid[-1]].year == 2025 and len(rest) == 0


def test_window_scores_and_choice():
    rng = np.random.default_rng(3)
    sides, week = rng.choice([-1, 0, 1], (4000, 2)), np.arange(4000) // 100
    good, bad = np.where(sides > 0, 0.6, 0.4), np.full((4000, 2), 0.5)
    mean, low, high = windows.difference(good, bad, sides, week)
    assert abs(mean - (nets.judged(good, sides)[0] - nets.judged(bad, sides)[0])) < 1e-4 and low <= mean <= high < 0
    assert windows.chosen(dict(ROLLING_64=dict(loss=0.1), CHART_32=dict(loss=0.3), CHART_64=dict(loss=0.2), TREES=dict(loss=0.0))) == "CHART_64"


def test_verdict():
    assert final.verdict(0.55, 60, 52, 58, 0.1, 0.0, 40) == "PASSED"
    assert final.verdict(0.55, 60, 48, 58, 0.1, 0.0, 40) == final.verdict(0.55, 57, 52, 58, 0.1, 0.0, 40) == final.verdict(0.55, 60, 52, 58, 0.1, 0.2, 40) == "UNCLEAR"
    assert final.verdict(0.49, 60, 52, 58, 0.1, 0.0, 40) == final.verdict(0.55, 60, 52, 58, -0.1, -0.2, 40) == final.verdict(0.55, 0, 0, 58, 0.0, 0.0, 0) == "FAILED"
