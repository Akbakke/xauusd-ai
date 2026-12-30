"""The selective direction model must not see the future, and its log must not be rewritable."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run


def bars(n=4000, seed=1, start="2024-01-02"):
    rng = np.random.default_rng(seed)
    close = 2000 * np.exp(np.cumsum(rng.normal(0, 5e-4, n)))
    open_ = np.r_[2000, close[:-1]]
    wick = np.abs(rng.normal(0, 0.4, (2, n)))
    return pd.DataFrame(dict(time=pd.date_range(start, periods=n, freq="5min", tz="UTC"), open=open_,
                             high=np.maximum(open_, close) + wick[0], low=np.minimum(open_, close) - wick[1],
                             close=close, volume=rng.integers(1, 500, n)))


def flat(n=400):
    """Quiet market: every bar spans exactly one dollar around 2000."""
    return bars(n).assign(open=2000.0, close=2000.0, high=2000.5, low=1999.5)


def test_features_and_barrier_are_identical_without_the_future():
    full = bars()
    x, reach = model.features(full), model.h1_atr(full)
    for cut in (700, 2501, 3999):  # also in the middle of an hour and a day
        past = full.iloc[:cut]
        pd.testing.assert_frame_equal(model.features(past), x.iloc[:cut], check_exact=True)
        np.testing.assert_array_equal(model.h1_atr(past), reach[:cut])


def test_feature_values_match_a_slow_direct_calculation():
    b = bars(9000, seed=4)
    x = model.features(b)
    o, h, low, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
    lc = np.log(c)

    def slow_ema(span, i):
        value = lc[0]
        for v in lc[1 : i + 1]:
            value += 2 / (span + 1) * (v - value)
        return value

    def noise(m, i):
        return np.sqrt(np.mean([(lc[k] - lc[k - 1]) ** 2 for k in range(i - m + 1, i + 1)]))

    for i in (6000, 7345, 8999):
        assert x.ret12[i] == pytest.approx((lc[i] - lc[i - 12]) / (noise(276, i) * 12**0.5), rel=1e-4)
        for tf, m in (("m5", 1), ("m15", 3), ("h1", 12), ("h4", 48), ("d1", 276)):
            true = [(max(h[k], c[k - 1]) - min(low[k], c[k - 1])) / c[k] for k in range(i - 14 * m + 1, i + 1)]
            atr = np.mean(true) * np.sqrt(m)
            assert x[f"ema20_{tf}"][i] == pytest.approx((lc[i] - slow_ema(20 * m, i)) / atr, rel=1e-3, abs=1e-4)
            moves = [lc[k] - lc[k - m] for k in range(i - 14 * m + 1, i + 1)]
            up, down = sum(v for v in moves if v > 0), -sum(v for v in moves if v < 0)
            assert x[f"rsi_{tf}"][i] == pytest.approx(up / (up + down), rel=1e-4)
            top, floor = max(h[i - 20 * m + 1 : i + 1]), min(low[i - 20 * m + 1 : i + 1])
            assert x[f"donch_{tf}"][i] == pytest.approx((c[i] - floor) / (top - floor), rel=1e-4)
            top, floor = max(h[i - m + 1 : i + 1]), min(low[i - m + 1 : i + 1])
            assert x[f"body_{tf}"][i] == pytest.approx((c[i] - o[i - m + 1]) / (top - floor), rel=1e-4, abs=1e-6)
            assert x[f"clv_{tf}"][i] == pytest.approx((c[i] - floor) / (top - floor), rel=1e-4)
        day = b.time.dt.floor("D")
        before = b[day == day[i] - pd.Timedelta("1D")]
        assert x.pdh[i] == pytest.approx((c[i] - before.high.max()) / c[i] / noise(276, i), rel=1e-4, abs=1e-5)
        assert x.dow[i] == b.time[i].dayofweek


def test_h1_atr_uses_only_the_last_closed_hour():
    b = flat()
    b.loc[120:131, "high"] = 2050.0  # the hour 10:00-10:55
    atr = model.h1_atr(b)
    assert np.allclose(atr[12:131], 1.0) and atr[131] > 4  # known when the 10:55 bar closes


def test_first_side_order_ambiguity_and_gap():
    i, reach = 200, 0.75
    up, down, both, gap = flat(), flat(), flat(), flat()
    up.loc[i + 3, "high"], up.loc[i + 4, "low"] = 2000 + reach, 1990
    down.loc[i + 12, "low"] = 2000 - reach
    both.loc[i + 2, ["high", "low"]] = 2001, 1999
    gap.loc[i + 3, "high"] = 2001
    gap.loc[i + 5:, "time"] += pd.Timedelta("1h")
    assert [int(model.first_side(b)[0][i]) for b in (up, down, both, gap, flat())] == [1, -1, 0, 0, 0]
    assert not model.first_side(gap)[1][i] and model.first_side(up)[1][i]
    assert model.first_side(down)[0][i - 1] == 0  # thirteen bars away
    assert not model.first_side(up)[1][-12:].any()


def test_fit_rows_are_purged_and_respect_the_window():
    n = 60_000
    years, side = np.repeat([2020, 2021, 2022], n // 3), np.ones(n, np.int8)
    side[::7] = 0
    rows = model.fit_rows(years, side, 40_000, 2021)
    assert rows.min() > model.WARMUP_BARS and rows.max() < 40_000 - model.HORIZON
    assert set(years[rows]) == {2021} and side[rows].all()


def test_limits_come_from_the_year_before():
    rng = np.random.default_rng(3)
    years = np.repeat(np.array(list(run.YEARS)), 6000)
    rows = {y: np.flatnonzero(years == y) for y in run.YEARS}
    f = {y: (rows[y], rng.uniform(0.3, 0.7, 6000)) for y in run.YEARS}
    side, ok, week = np.where(rng.random(len(years)) < 0.5, 1, -1), np.ones(len(years), bool), np.arange(len(years)) // 1400
    before = run.report(f, side, ok, years, week)
    f[2026] = (rows[2026], np.where(np.arange(6000) % 2, 0.99, 0.01))
    after = run.report(f, side, ok, years, week)
    assert after["surest_2_percent"]["2026"]["calls"] == 6000  # not capped by its own year
    assert before["surest_2_percent"]["2025"] == after["surest_2_percent"]["2025"]


def test_call_is_up_down_or_unsure():
    limits = dict(SURE_10=0.1, SURE_2=0.2)
    assert [model.call(p, limits) for p in (0.5, 0.59, 0.65, 0.25)] == ["UNSURE", "UNSURE", "UP", "DOWN"]
    assert model.tier([0.5, 0.65, 0.25], limits).tolist() == [0, 1, 2]


@pytest.mark.parametrize("damage", ["order", "grid", "high", "nan", "naive"])
def test_bad_bars_are_refused(damage):
    b = bars(50)
    if damage == "order":
        b = b.iloc[::-1]
    elif damage == "grid":
        b["time"] += pd.Timedelta("1min")
    elif damage == "high":
        b.loc[5, "high"] = 1.0
    elif damage == "nan":
        b.loc[5, "close"] = np.nan
    else:
        b["time"] = b.time.dt.tz_localize(None)
    with pytest.raises(ValueError, match="SELECTIVE_DIRECTION_"):
        model.check_bars(b)


class Fixed:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, x):
        return np.array([[1 - self.p, self.p]] * len(x))


def frozen(root, p=0.7):
    import io

    import joblib
    import sklearn

    root.mkdir()
    buffer = io.BytesIO()
    joblib.dump({"a": Fixed(p), "b": Fixed(p)}, buffer)
    weights = run.publish(root / "MODEL.joblib", buffer.getvalue())
    run.publish(root / "MANIFEST.json", json.dumps(dict(
        schema="gx1_selective_direction_v1", model=weights, sklearn=sklearn.__version__,
        features=list(model.features(bars(50)).columns), limits=dict(SURE_10=0.1, SURE_2=0.3),
        source={Path(model.__file__).name: run.sha(Path(model.__file__).read_bytes())})).encode())
    return root


def known(b):
    return int(model.clock(b)[-1]) + model.BAR_NS


def test_issue_in_time_then_score_without_rewriting(tmp_path):
    root, log, full = frozen(tmp_path / "m"), tmp_path / "LOG.jsonl", bars(1200)
    for cut in (1000, 1001, 1190):
        now = full.iloc[:cut]
        entry = run.issue(root, now, log, known(now) + 1)
        assert entry["call"] == "UP" and entry["tier"] == 1 and entry["issued_ns"] > entry["known_ns"]
        with pytest.raises(ValueError, match="ALREADY_ISSUED"):
            run.issue(root, now, log, known(now) + 2)
    side, resolved, _ = model.first_side(full)
    got, rows = run.score(full, log)["result"], [999, 1000]
    assert resolved[rows].all() and got["every_bar"]["calls"] == 3 and got["every_bar"]["waiting"] == 1
    assert got["every_bar"]["reached"] == int((side[rows] != 0).sum())
    assert got["every_bar"]["correct"] == int((side[rows] == 1).sum())
    assert got["surest_10_percent"]["calls"] == 3 and got["surest_2_percent"]["calls"] == 0


@pytest.mark.parametrize("delay", [-1, model.BAR_NS, 10 * model.BAR_NS])
def test_late_or_early_forecast_is_refused(tmp_path, delay):
    b, log = bars(1000), tmp_path / "LOG.jsonl"
    with pytest.raises(ValueError, match="NOT_IN_TIME"):
        run.issue(frozen(tmp_path / "m"), b, log, known(b) + delay)
    assert not log.exists()


def test_changed_log_price_or_model_is_refused(tmp_path):
    root, log, full = frozen(tmp_path / "m"), tmp_path / "LOG.jsonl", bars(1100)
    for cut in (1000, 1001):
        run.issue(root, full.iloc[:cut], log, known(full.iloc[:cut]))
    changed = full.copy()
    changed.loc[999, ["close", "high"]] += 5
    with pytest.raises(ValueError, match="PRICE_CHANGED"):
        run.score(changed, log)
    original = log.read_bytes()
    log.write_bytes(original.replace(b'"call": "UP"', b'"call": "DOWN"', 1))
    with pytest.raises(ValueError, match="LOG_CHAIN"):
        run.score(full, log)
    log.write_bytes(original)
    (root / "MODEL.joblib").write_bytes(b"other")
    with pytest.raises(ValueError, match="MODEL_IDENTITY"):
        run.issue(root, full.iloc[:1002], log, known(full.iloc[:1002]))


def test_later_bars_must_join_the_tape(tmp_path):
    full = bars(300)
    tape, path = full.iloc[:200], tmp_path / "later.parquet"
    full.iloc[190:].to_parquet(path)
    pd.testing.assert_frame_equal(run.extend(tape, path), full)
    far = full.iloc[200:].copy()
    far["time"] += pd.Timedelta("5D")
    far.to_parquet(path)
    with pytest.raises(ValueError, match="MISSING_BARS"):
        run.extend(tape, path)
    full.iloc[200:].assign(complete=False).to_parquet(path)
    with pytest.raises(ValueError, match="COMPLETE_BARS"):
        run.extend(tape, path)


def test_sealed_prices_are_refused_before_one_of_them_is_read(tmp_path):
    full = bars(300)
    full["time"] += pd.Timestamp("2026-07-01", tz="UTC") - full.time.iloc[250]
    broken = full.iloc[190:].copy()
    broken.loc[broken.index[-1], "high"] = 0.0  # looking at this price would stop on something else
    broken.to_parquet(tmp_path / "later.parquet")
    with pytest.raises(ValueError, match="SEALED_PRICES"):
        run.extend(full.iloc[:200], tmp_path / "later.parquet")


def test_no_minute_data_network_or_orders_in_source():
    text = Path(model.__file__).read_text() + Path(run.__file__).read_text()
    for word in ("M1_NATIVE", "requests", "urllib", "oanda_client", "submit"):
        assert word not in text
    assert run.TAPE.name.startswith("XAU_M5_NATIVE_") and run.TAPE_END == pd.Timestamp("2026-07-01", tz="UTC")
