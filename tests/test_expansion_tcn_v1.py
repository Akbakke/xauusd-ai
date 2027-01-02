"""The network reads the eight hours before T in order, never a bar from T on, and does not care which way the market went. Invented prices only."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
import torch

from gx1.audit import expansion_tcn_v1 as net, long_history_networks_v1 as networks
from gx1.features import new_york, unrest_v1
from gx1.gbdt import data
from gx1.labels import clean_expansion as label
from gx1.models import clean_expansion as trees, regime_hmm

CPU, FIVE = torch.device("cpu"), pd.Timedelta("5min")
SILVER = pd.Timestamp("2012-04-01", tz="UTC")  # its first price


def tape(start, end, seed=1, silver=SILVER):
    """Gold bars on a grid of 1/64 dollar, so that the market upside down is exact, and log closes of four other markets by the end of the bar."""
    rng = np.random.default_rng(seed)
    time = pd.date_range(start, end, freq="5min", tz="UTC", inclusive="left")
    ny = time.tz_convert(new_york.ZONE)
    time = time[~((ny.hour == 17) | (ny.dayofweek == 5) | ((ny.dayofweek == 4) & (ny.hour >= 17)) | ((ny.dayofweek == 6) & (ny.hour < 17)))]
    n = len(time)
    wild = np.repeat(np.exp(rng.normal(0, 0.6, n // 24 + 1)), 24)[:n]
    grid = lambda v: np.round(v * 64) / 64  # noqa: E731
    close = 2048 + grid(np.cumsum(rng.normal(0, 0.6, n) * wild) * 0.3)
    opened = np.r_[2048, close[:-1]]
    high, low = np.maximum(opened, close) + grid(rng.exponential(0.3, n) * wild), np.minimum(opened, close) - grid(rng.exponential(0.3, n) * wild)
    bars = pd.DataFrame(dict(time=time, open=opened, high=high, low=low, close=close))
    markets = {m: pd.Series(np.cumsum(rng.normal(0, 1e-4, n)), time + FIVE)[rng.random(n) > 0.02] for m in net.MARKETS}
    return bars, markets | dict(silver=markets["silver"][silver:])


def given(rows, seed=2):
    """Invented fields and hours."""
    rng, n = np.random.default_rng(seed), len(rows)
    x = pd.DataFrame(dict(ny_minute=new_york.minute(rows.time), to_cpi=rng.integers(0, 90, n) * 5, since_cpi=rng.integers(1, 200, n) * 5, calm_field=rng.normal(3, 2, n), holes=np.where(rng.random(n) < 0.3, np.nan, rng.normal(size=n))), dtype="float32")
    known = pd.date_range(rows.time.iloc[0] - pd.Timedelta("30D"), rows.time.iloc[-1], freq="1h")
    return x, pd.DataFrame(dict(known=known, x=np.repeat(rng.normal(0, 0.4, len(known) // 30 + 1), 30)[: len(known)] + rng.normal(0, 0.2, len(known))))


@pytest.fixture(scope="module", autouse=True)
def threads():
    torch.set_num_threads(2)


@pytest.fixture(scope="module")
def spring():
    """Five months with the starts, the fields and the market on the device."""
    bars, markets = tape("2012-01-02", "2012-06-01")
    atr = data.atr(bars)
    rows = label.rows(bars, atr)
    return bars, markets, atr, rows, *given(rows), net.Market(bars, atr, rows, markets, CPU)


@pytest.fixture
def quick(monkeypatch):
    for name, value in dict(BATCH=128, RATE=5e-3, AVERAGE=0.95, PASSES=3).items():
        monkeypatch.setattr(net, name, value)


def opinion(inputs, seed=5):
    """A network that has learned nothing and still answers something."""
    torch.manual_seed(seed)
    made = net.Network(inputs.fields.shape[1], [0.0] * 4)
    torch.nn.init.normal_(made.out.weight)
    return made


def up(n):
    return torch.ones(n)


# What it sees


def test_every_step_is_what_the_chart_shows(spring):
    bars, markets, atr, rows, *_, market = spring
    hour, usual_of = new_york.minute(bars.time) * 2 * np.pi / 1440, {}
    for m, s in markets.items():
        now, before = (s.reindex(s.index.union(t)).ffill(limit=None).reindex(t) for t in (bars.time + FIVE, bars.time))
        age = [pd.Series(s.index, s.index).reindex(s.index.union(t)).ffill().reindex(t) for t in (bars.time + FIVE, bars.time)]
        fresh = ((bars.time + FIVE).to_numpy() - age[0].to_numpy() <= pd.Timedelta("20min")) & (bars.time.to_numpy() - age[1].to_numpy() <= pd.Timedelta("20min"))
        usual_of[m] = np.where(fresh, now.to_numpy() - before.to_numpy(), np.nan)
    for i in (6000, 6001, 9000, len(rows) - 1):
        last, unit = rows["at"][i] - 1, atr[rows["at"][i] - 1]
        seen = pd.DataFrame(market.steps(torch.tensor([i]), up(1))[0].numpy(), columns=net.NAMES)
        assert bars.time[last] + FIVE == rows.time[i] and len(seen) == 96
        for back in (0, 1, 50, 95):
            b, before, s = bars.iloc[last - back], bars.iloc[last - back - 1], seen.iloc[95 - back]
            want = dict(range=np.log((b.high - b.low) / unit + 0.02), move=(b.close - before.close) / unit, length=abs(b.close - before.close) / unit, path=(b.close - bars.close[last]) / unit,
                        gap=float(b.time - before.time > FIVE), sine=np.sin(hour[last - back]), cosine=np.cos(hour[last - back]))
            for m, v in usual_of.items():
                past = v[last - 5519 : last + 1]
                usual, one = np.sqrt(np.nanmean(past**2)), v[last - back]
                there = np.isfinite(past).sum() >= 2760 and np.isfinite(one)
                want |= {m: np.log(abs(one) / usual + 0.05) if there else np.nan, f"{m}_missing": float(not there)}
            np.testing.assert_allclose(s[list(want)].to_numpy(float), list(want.values()), atol=2e-4, err_msg=str((i, back)))
    assert seen.silver_missing.all() == (i < 6002)  # its first price is from April, and its usual takes two weeks more


def test_a_forecast_does_not_change_when_everything_from_t_on_does(spring):
    bars, markets, atr, rows, x, hours, market = spring
    learn = np.arange(3000)
    inputs = net.Inputs(market, rows, x, hours, learn)
    made = opinion(inputs)
    for i in (5000, 7777, len(rows) - 5):
        at, now = rows["at"][i], rows.time[i]
        other = bars.copy()
        other.loc[at:, ["open", "high", "low", "close"]] = other.loc[at:, ["open", "high", "low", "close"]] * 1.5 + 7
        later = {m: s + np.where(s.index > now, 0.3, 0) for m, s in markets.items()}
        new = net.Inputs(net.Market(other, data.atr(other), rows, later, CPU), rows, x, hours, learn)
        assert torch.equal(net.forecast(made, new, [i - 1, i]), net.forecast(made, inputs, [i - 1, i]))
        assert not torch.equal(net.forecast(made, new, [i + 1]), net.forecast(made, inputs, [i + 1]))  # five or 25 minutes later the change is seen


def test_the_market_upside_down_gives_the_same_forecast(spring):
    bars, markets, atr, rows, x, hours, market = spring
    over = bars.assign(open=4096 - bars.open, high=4096 - bars.low, low=4096 - bars.high, close=4096 - bars.close)
    one, two = (net.Inputs(m, rows, x, hours, np.arange(4000)) for m in (market, net.Market(over, atr, rows, {m: -s for m, s in markets.items()}, CPU)))
    made, pick = opinion(one), torch.arange(6000, 6200)
    assert torch.equal(net.forecast(made, one, pick), net.forecast(made, two, pick))
    made.eval()
    with torch.no_grad():
        assert (made(*one(pick, up(200))) - made(*one(pick, -up(200)))).abs().min(0).values.max() > 0  # one way alone does care
        assert torch.equal(made(*one(pick, -up(200))), made(*two(pick, up(200))))


def test_the_first_morning_never_reads_the_end_of_the_tape(spring):
    *_, rows, _, _, market = spring
    assert rows["at"][0] < 96
    seen = market.steps(torch.tensor([0]), up(1))[0]
    early = 95 - (int(rows["at"][0]) - 1)
    assert torch.equal(seen[:early, :3], seen[early].expand(early, -1)[:, :3]) and seen[early, 0].isfinite()


def test_fields_are_scaled_by_the_rows_that_are_learned_from():
    n = 400
    x = pd.DataFrame(dict(a=np.r_[np.random.default_rng(1).normal(5, 2, 200), np.full(200, 1e6)], holes=[np.nan, 1.0, 3.0, 5.0] * 100, to_cpi=[0, 30, 55, np.nan] * 100, since_cpi=[5, 1440, 35, 60] * 100, still=[2.0] * 200 + [9.0] * 200,
                          late=[np.nan] * 200 + [1.0] * 200), dtype="float32")
    minutes = np.tile([60, 60, 55, 60], 100)
    v = net.known(x, minutes, np.arange(200))[0]
    assert v.shape == (n, 2 * 6 + 2) and v.dtype == np.float32 and np.isfinite(v).all()
    np.testing.assert_allclose([v[:200, 0].mean(), v[:200, 0].std()], [0, 1], atol=0.02)
    assert (v[200:, 0] == 5).all()
    np.testing.assert_allclose(v[:4, 1], np.array([0, -2, 0, 2]) / np.sqrt(8 / 3), rtol=1e-5)
    since = np.log1p([5, 1440, 35, 60])
    np.testing.assert_allclose(v[:4, 3], (since - since.mean()) / since.std(), rtol=1e-4)
    assert not v[:, [4, 5]].any()  # stood still or was never there while learning
    missing, due, now = v[:, 6:12], v[:, 12], v[:, 13]
    assert missing[:4, 1].tolist() == [1, 0, 0, 0] and missing[:4, 2].tolist() == [0, 0, 0, 1] and not missing[:, [0, 3, 4, 5]].any()
    assert due[:4].tolist() == [1, 1, 0, 0] and now[:4].tolist() == [1, 0, 0, 0]  # after 55 minutes the short window is over


def test_a_market_that_was_never_there_while_learning_says_nothing_later(spring):
    bars, markets, atr, rows, x, hours, market = spring
    early = np.flatnonzero((rows.end < SILVER).to_numpy())
    silent = net.Market(bars, atr, rows, {**markets, "silver": markets["silver"] * 3 + np.arange(len(markets["silver"])) % 7}, CPU)
    one, two = (net.Inputs(m, rows, x, hours, early) for m in (market, silent))
    late = [len(rows) - 1, len(rows) - 50]
    assert not torch.equal(market.steps(torch.tensor(late), up(2)).nan_to_num(), silent.steps(torch.tensor(late), up(2)).nan_to_num())
    assert torch.equal(one(torch.tensor(late), up(2))[0], two(torch.tensor(late), up(2))[0])
    whole = one(torch.as_tensor(early[:: len(early) // 500]), up(1))[0].flatten(0, 1)
    spread = whole.std(0)
    assert spread[[net.NAMES.index(n) for n in ("range", "move", "path", "length", "euro")]].sub(1).abs().max() < 0.25 and not whole[:, net.NAMES.index("silver_missing")].any()


def test_half_hours_and_short_windows_have_their_own_vector(spring):
    *_, rows, x, hours, market = spring
    slot = net.Inputs(market, rows, x, hours, np.arange(2000)).slot.numpy()
    local = rows.time.dt.tz_convert(new_york.ZONE)
    np.testing.assert_array_equal(slot % 48, local.dt.hour * 2 + (local.dt.minute >= 30))
    np.testing.assert_array_equal(slot >= 48, rows.bars == 11)


# The network


def test_a_step_never_sees_a_later_one_and_the_last_sees_all():
    torch.manual_seed(1)
    body = torch.nn.Sequential(torch.nn.Linear(len(net.NAMES), net.WIDTH), *(net.Look(d) for d in net.DILATIONS)).eval()
    steps = torch.randn(2, 96, len(net.NAMES))
    other = steps.clone()
    other[:, 60:] += 1
    one, two = body(steps), body(other)
    assert torch.equal(one[:, :60], two[:, :60]) and not torch.equal(one[:, 60], two[:, 60])
    steps.requires_grad_()
    body(steps)[:, -1].sum().backward()
    assert (steps.grad.abs().sum(-1) > 0).all()


def test_the_loss_is_log_loss_and_half_the_pinball():
    rng = np.random.default_rng(1)
    out, clean, size = rng.normal(size=(50, 4)), rng.integers(0, 2, 50), rng.normal(size=50)
    p = 1 / (1 + np.exp(-out[:, 0]))
    pinball = np.mean([[(q if s > v else q - 1) * (s - v) for q, v in zip((0.5, 0.75, 0.9), o[1:])] for s, o in zip(size, out)])
    want = -np.mean(np.where(clean, np.log(p), np.log(1 - p))) + 0.5 * pinball
    assert float(net.lost(*(torch.tensor(v, dtype=torch.float32) for v in (out, clean, size)))) == pytest.approx(want, rel=1e-5)


def test_it_begins_with_what_is_usual(spring):
    *_, rows, x, hours, market = spring
    inputs, learn = net.Inputs(market, rows, x, hours, np.arange(4000)), np.arange(4000)
    clean, size = torch.zeros(len(rows)), torch.arange(len(rows)).float()
    clean[:400] = 1
    out = net.forecast(net.teach(inputs, clean, size, learn, 1, 0)[0], inputs, [5000])[0]
    np.testing.assert_allclose(out, [np.log(0.1 / 0.9), 1999.5, 2999.25, 3599.1], rtol=2e-3)


def test_a_forecast_is_told_in_full_precision(spring, monkeypatch):
    """The card learns in half precision. Told that way, 192 different log odds were all there were for 9,427 starts."""
    *_, rows, x, hours, market = spring
    inputs = net.Inputs(market, rows, x, hours, np.arange(4000))
    made, pick = opinion(inputs), np.arange(5000, 5400)
    plain = net.forecast(made, inputs, pick)
    monkeypatch.setattr(net, "half", lambda device: torch.autocast("cpu", torch.bfloat16))
    assert torch.equal(net.forecast(made, inputs, pick), plain) and len(plain[:, 0].unique()) > 390


def test_learning_step_by_step(spring, monkeypatch):
    """The same two passes by hand: whole passes in a new order, half of the starts upside down, AdamW with decay on the tables only, and the slow average of the weights."""
    *_, rows, x, hours, market = spring
    monkeypatch.setattr(net, "DROPOUT", 0.0)
    monkeypatch.setattr(net, "BATCH", 128)
    rng, learn = np.random.default_rng(1), np.arange(1000, 1300)
    clean, size = (torch.tensor(v.astype(np.float32)) for v in (rng.integers(0, 2, len(rows)), rng.normal(size=len(rows))))
    inputs = net.Inputs(market, rows, x, hours, learn)
    got = dict(net.teach(inputs, clean, size, learn, 7, 2)[0].named_parameters())
    torch.manual_seed(7)
    share = (clean[learn].sum().item() + 1) / (len(learn) + 2)
    made = net.Network(inputs.fields.shape[1], [np.log(share / (1 - share)), *np.quantile(size[learn].double(), (0.5, 0.75, 0.9))])
    now = {k: v.detach().clone() for k, v in made.named_parameters()}
    slow, first, second = dict(now), *({k: torch.zeros_like(v) for k, v in now.items()} for _ in range(2))
    order, step = torch.Generator().manual_seed(7), 0
    for _ in range(2):
        for some in torch.randperm(300, generator=order).split(128):
            pick, step = learn[some.numpy()], step + 1
            way = torch.where(torch.randint(2, (len(pick),), generator=order) == 1, -1.0, 1.0)
            weights = {k: v.clone().requires_grad_() for k, v in now.items()}
            out = torch.func.functional_call(made, weights, inputs(torch.as_tensor(pick), way))
            slope = dict(zip(weights, torch.autograd.grad(net.lost(out, clean[pick], size[pick]), list(weights.values()))))
            less = min(1.0, 1 / (sum(float((g**2).sum()) for g in slope.values()) ** 0.5 + 1e-6))
            for k, g in slope.items():
                first[k], second[k] = 0.9 * first[k] + 0.1 * g * less, 0.999 * second[k] + 0.001 * (g * less) ** 2
                now[k] = now[k] * (1 - 1e-5 * (now[k].ndim > 1)) - 1e-3 * first[k] / (1 - 0.9**step) / ((second[k] / (1 - 0.999**step)).sqrt() + 1e-8)
                slow[k] = slow[k] + (now[k] - slow[k]) * (1 - step / (step + 10))
    assert step == 6 and max(float((slow[k] - v).abs().max()) for k, v in got.items()) < 5e-6 and float((slow["out.weight"]).abs().max()) > 1e-3


def test_order_in_time_is_found_where_no_field_shows_it(quick):
    """Blocks of twelve bars are loud or quiet by chance. The move is clean when the hour before the last was louder than the last one. Together they are as loud either way."""
    rng, bars = np.random.default_rng(3), tape("2012-01-02", "2012-05-01")[0]
    n = len(bars)
    loud = np.repeat(rng.choice([0.5, 2.0], n // 12 + 1), 12)[:n] * rng.uniform(0.8, 1.25, n)
    bars = bars.assign(open=2048.0, close=2048.0, high=2048 + loud, low=2048 - loud)
    markets = {m: pd.Series(rng.normal(0, 1e-4, n).cumsum(), bars.time + FIVE) for m in net.MARKETS}
    atr = np.full(n, 8.0)
    rows = label.rows(bars, atr).iloc[30:].reset_index(drop=True)
    x, hours = given(rows)
    at = rows["at"].to_numpy()[:, None]
    near, far = (np.log(loud[at - np.arange(a, a + 12)]).mean(1) for a in (1, 13))
    clean, size = torch.tensor((far > near).astype(np.float32)), torch.tensor((near + rng.normal(0, 0.1, len(rows))).astype(np.float32))
    learn, test = np.arange(0, 6000, 2), np.arange(6200, len(rows))
    inputs = net.Inputs(net.Market(bars, atr, rows, markets, CPU), rows, x, hours, learn)
    made, told = net.teach(inputs, clean, size, learn, 1, 4, test)
    out = net.forecast(made, inputs, test)
    assert roc_auc_score(clean[test], out[:, 0]) > 0.9 and len(told) == 4 and told[-1] < told[0]
    assert np.corrcoef(out[:, 1], size[test])[0, 1] > 0.8 and ((size[test][:, None] < out[:, 1:]).float().mean(0) - torch.tensor([0.5, 0.75, 0.9])).abs().max() < 0.15
    backwards = lambda pick, way: (lambda s, f, t: (s.flip(1), f, t))(*inputs(pick, way))  # noqa: E731
    backwards.device = CPU
    assert roc_auc_score(clean[test], net.forecast(made, backwards, test)[:, 0]) < 0.75  # the same numbers in another order say less


# The walk


@pytest.fixture(scope="module")
def years():
    """Two and a half years with every 37th start, so that it is quick."""
    bars, markets = tape("2009-06-01", "2012-01-01", 4, pd.Timestamp("2011-03-01", tz="UTC"))
    atr = data.atr(bars)
    rows = label.rows(bars, atr).iloc[40::37].reset_index(drop=True)
    return rows, *given(rows), bars, atr, markets


def test_the_walk_learns_from_the_years_before_and_nothing_else(years, quick, monkeypatch):
    rows, x, hours, bars, atr, markets = years
    asked, real = [], regime_hmm.fields
    monkeypatch.setattr(regime_hmm, "fields", lambda h, until, times: asked.append(until) or real(h, until, times))
    score, size, notes = net.walk(rows, x, hours, bars, atr, range(2010, 2012), 1, CPU, markets)
    year = rows.time.dt.year.to_numpy()
    assert score.dtype == size.dtype == np.float32 and size.shape == (len(rows), 3)
    np.testing.assert_array_equal(np.isfinite(score), year >= 2010)
    assert np.isfinite(size[year >= 2010]).all() and np.isnan(size[year < 2010]).all() and (np.diff(size[year >= 2010]) >= 0).all()
    folds = trees.folds(rows, [2010, 2011])
    assert asked == [rows.end[part].max() for f in folds for part in (f.fit, f.learn)]
    assert list(notes) == [2010, 2011] and all(1 <= v["passes"] <= 3 and v["learn"] == len(f.learn) for v, f in zip(notes.values(), folds))
    other, late = rows.copy(), (rows.end > rows.end[folds[1].learn].max()).to_numpy()
    answers = other.loc[late, ["size", "clean"]].to_numpy()
    other.loc[late, ["size", "clean"]] = np.c_[answers[::-1, 0] * 3, 1 - answers[:, 1]]
    again = net.walk(other, x, hours, bars, atr, [2011], 1, CPU, markets)[0]
    np.testing.assert_array_equal(again[year == 2011], score[year == 2011])  # the answers of the year itself change nothing, and a fold does not depend on the one before
    assert np.isnan(again[year == 2010]).all()


def test_the_pass_with_the_lowest_loss_is_used_and_sizes_are_logs_in_order(years, monkeypatch):
    rows, x, hours, bars, atr, markets = years
    rows, asked = rows.assign(size=np.r_[0.0, rows["size"][1:]]), []
    monkeypatch.setattr(net, "teach", lambda inputs, clean, size, learn, seed, passes, stop=None: asked.append((clean, size, learn, passes, stop)) or (passes, [0.9, 0.7, 0.8]))
    monkeypatch.setattr(net, "forecast", lambda made, inputs, pick: torch.tensor([[float(made), 3, 1, 2]]).expand(len(pick), -1))
    score, size, notes = net.walk(rows, x, hours, bars, atr, [2011], 1, CPU, markets)
    fold, = trees.folds(rows, [2011])
    assert (score[fold.test] == 2).all() and (size[fold.test] == [1, 2, 3]).all() and notes[2011]["passes"] == 2
    assert [(len(a[2]), a[3], a[4] is not None) for a in asked] == [(len(fold.fit), 12, True), (len(fold.learn), 2, False)]
    np.testing.assert_allclose(asked[1][1], np.log(np.maximum(rows["size"], 0.01)), rtol=1e-5)
    np.testing.assert_array_equal(asked[1][0], rows.clean)


def test_a_run_writes_its_forecasts_and_says_nothing_of_how_good_they_are(years, quick, monkeypatch, tmp_path, capsys):
    rows, x, hours, bars, atr, markets = years
    ends = []
    monkeypatch.setattr(trees, "ready", lambda end: ends.append(end) or trees.Ready(bars, atr, rows, x, hours))
    monkeypatch.setattr(unrest_v1, "outside_prices", lambda: markets)
    monkeypatch.setattr(net.checked, "code", lambda: {"a": "b"})
    net.run((2010, 2010), 2, tmp_path, CPU, "2011-01-01")
    saved, page = np.load(tmp_path / "NET_2.npz"), json.loads((tmp_path / "NET_2.json").read_text())
    assert set(saved) == {"at", "score", "size"} and np.array_equal(saved["at"], rows["at"]) and len(saved["score"]) == len(rows) and np.isfinite(saved["score"]).sum() == (rows.time.dt.year == 2010).sum()
    assert ends == ["2011-01-01"] and page["seed"] == 2 and page["years"] == [2010, 2010] and page["how"]["length"] == 96 and page["source"] == {"a": "b"}
    assert set(page["notes"]["2010"]) == {"passes", "fit", "stop", "learn", "test", "seconds"} and "loss" not in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        net.run((2010, 2010), 2, tmp_path, CPU, "2011-01-01")


@pytest.mark.parametrize("words, end", [(["--years", "2010-2026", "--seed", "3"], "2026-07-01"), (["--years", "2012-2014", "--seed", "1"], "2015-01-01")])
def test_the_guarded_way_in(words, end, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(net, "run", lambda *a: asked.append(a))
    call = ["x", "--device", "cuda", "--out-dir", str(tmp_path / "new")]
    monkeypatch.setattr(sys, "argv", [*call, "--kind", "expansion", *words])
    networks.main()
    first, last = map(int, words[1].split("-"))
    assert asked == [((first, last), int(words[3]), tmp_path / "new", torch.device("cuda"), end)] and (tmp_path / "new").is_dir()
    for wrong in (["--kind", "joined", "--variant", "WALK", "--seed", "1", "--years", "2010-2026"], ["--kind", "expansion", "--seed", "1", "--years", "2009-2026"], ["--kind", "expansion", "--years", "2010-2026"],
                  ["--kind", "expansion", "--seed", "1", "--years", "2010-2026", "--rehearse"]):
        monkeypatch.setattr(sys, "argv", [*call[:-1], str(tmp_path / "other"), *wrong])
        with pytest.raises(ValueError):
            networks.main()
    assert len(asked) == 1 and not (tmp_path / "other").exists()
