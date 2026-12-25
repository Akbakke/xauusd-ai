"""Synthetic CPU witnesses for raw recomputation and differentiable T1 replay."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from gx1.audit import native_m5_hybrid_foundation_v1 as f
from gx1.features.technical_indicators_v1 import classic_ema, wilder_atr, wilder_rsi
from gx1.features.swing_structure_v1 import compute_swing_structure_features


def _price(n):
    rng = np.random.default_rng(981)
    cl = 2000 + rng.normal(size=n).cumsum()
    opening = np.r_[cl[0], cl[:-1]]
    return np.column_stack(
        (
            opening,
            np.maximum(opening, cl) + rng.uniform(0.05, 0.3, n),
            np.minimum(opening, cl) - rng.uniform(0.15, 0.55, n),
            cl,
        )
    )


@pytest.mark.parametrize("tf", list(f.GRID))
def test_closed_nonempty_gap_and_suffix(tf):
    duration, offset = (v * 60 * 10**9 for v in f.GRID[tf])
    tick = np.arange(1, 10 * 288, dtype=np.int64) * f.BAR
    tick = tick[(tick < 3 * f.DAY) | (tick >= 6 * f.DAY)]
    px = _price(len(tick))
    at = 7 * f.DAY + f.BAR
    end, price = f.bars(tick, px, tf)
    px[tick > at] *= 1.35
    alt, changed = f.bars(tick, px, tf)
    assert np.array_equal(end, alt) and np.array_equal(
        price[end <= at], changed[end <= at]
    )
    assert (np.diff(end) > duration).any() and np.all((end - offset) % duration == 0)
    t = end[np.searchsorted(end, at, "right") - 1]
    group = (tick > t - duration) & (tick <= t)
    a, h, lows, c = px[group].T
    assert np.array_equal(price[end == t][0], [a[0], max(h), min(lows), c[-1]])
    assert t <= at < t + duration


def test_bad_raw_raises_before_use():
    t = np.array([1, 1, 2]) * f.BAR
    with pytest.raises((ValueError, RuntimeError), match="FOUNDATION_SOURCE"):
        f.bars(t, _price(3), "M5")
    x = _price(3)
    x[0, 2] = x[0, 1] + 1
    with pytest.raises((ValueError, RuntimeError), match="FOUNDATION_SOURCE"):
        f.bars(np.arange(3) * f.BAR, x, "M5")


def test_wilder_ema_swing_mask_and_causality():
    n = 600
    t = (1 + np.arange(n)) * f.BAR
    x = _price(n)
    x[255, :] = x[255, 3]
    _, h, low, cl = x.T
    idx = np.arange(219, 501)
    out, rsi, atr = f.witnesses(t, x, idx)
    assert np.array_equal(
        wilder_atr(*map(pd.Series, (h, low, cl)), 14).to_numpy()[idx], atr
    )
    assert np.array_equal(wilder_rsi(pd.Series(cl), 14).to_numpy()[idx], rsi)
    for n in (20, 50, 100, 200):
        e = classic_ema(pd.Series(cl), n).to_numpy()
        lag = 5 if n <= 50 else 20
        assert np.array_equal(out[f"ema{n}_slope_atr"], (e[idx] - e[idx - lag]) / atr)
        assert np.array_equal(out[f"ema{n}_dist_atr"], (cl[idx] - e[idx]) / atr)
    owner = compute_swing_structure_features(h, low, cl, include_v29_additions=True)
    for name in (
        "bars_since_swing_high",
        "bars_since_swing_low",
        "dist_last_swing_high_atr",
        "dist_last_swing_low_atr",
    ):
        assert np.array_equal(owner[name][idx], out["swing_" + name].astype(np.float32))
    assert not out["close_range_observed"][idx == 255].item()
    for name in (
        "close_distance_below_high_range_fraction",
        "mtf_candle_raw_body_signed_range",
        "mtf_candle_raw_upper_wick_share",
        "mtf_candle_raw_lower_wick_share",
    ):
        assert out[name][idx == 255].item() == 0
    assert np.array_equal(
        np.flatnonzero(out["session_change_flag"]),
        np.flatnonzero(
            np.isin(
                idx + 1, [7 * 12, 12 * 12, 16 * 12, 22 * 12, 31 * 12, 36 * 12, 40 * 12]
            )
        ),
    )
    x[501:] *= 1.7
    alt, _, _ = f.witnesses(t, x, idx)
    assert all(np.array_equal(v, alt[k]) for k, v in out.items())


def test_unavailable_history_equal_prices_and_daily():
    assert f._pivot(np.array([1, 2, 4, 3, 2, 4, 4, 1])).tolist() == [
        -1,
        -1,
        -1,
        -1,
        2,
        2,
        2,
        2,
    ]
    atr, rsi = f._oscillators(np.full((20, 4), 100.0))
    assert np.isnan(atr[:13]).all() and not atr[13:].any()
    assert np.isnan(rsi[:14]).all() and (rsi[14:] == 50).all()
    cl = _price(40)[:, 3]
    d = f._daily(cl, np.array([20, 21]))
    assert set(d) == set(f.DAILY)
    np.testing.assert_allclose(d[f.DAILY[-1]][0], np.diff(np.log(cl[:21])).std(ddof=1))
    assert d[f.DAILY[2]][1] == np.log(cl[21]) - np.log(cl[1])
    with pytest.raises((ValueError, RuntimeError), match="DAILY_PREFIX"):
        f._daily(cl, np.array([19]))


def _provider(monkeypatch):
    # Sparse real-time geometry. Each bin contains actual observations only.
    n = 560 * 6
    ticks = 22 * f.DAY // 24 + np.arange(n) * (f.DAY // 6) + f.BAR
    px = _price(n)
    rows = np.arange(n - 60, n)
    monkeypatch.setattr(f.t.decade, "PRIOR", rows[0])
    monkeypatch.setattr(f.t.decade, "STOP", n)
    profile, _, exact = f.t.donors._layout()
    fields = profile["physical_field_names"]
    surfaces = {
        k: np.zeros((n, len(fields[k])), np.float32) for k in ("signal", "ctx_cont")
    }
    surfaces["d1_technical_binding"] = {"external_macro_sources_read": False}
    provider = SimpleNamespace(
        profile=profile,
        surfaces=surfaces,
        issue_ns=ticks,
        input_ready=np.ones(n, bool),
        _feature_positions=lambda x: x,
        tf_times={},
        tf_source_rows={},
        tf_tails={},
        tf_values={},
    )
    book = dict(
        rows=rows,
        issue=ticks[rows],
        last_input_ns=ticks[rows],
        ohlc=px[rows],
        tf_known=np.ones((len(rows), 5), bool),
        tf_closed_ns=np.empty((len(rows), 5), np.int64),
    )
    for j, tf in enumerate(f.GRID):
        ends, prices = f.bars(ticks, px, tf)
        at = np.searchsorted(ends, ticks, side="right") - 1
        pos = at[rows]
        ix = np.arange(pos[0] - f.native.WINDOWS[tf] + 1, pos[-1] + 1)
        raw, rsi, atr = f.witnesses(ends, prices, ix)
        loc = pos - ix[0]
        if tf in ("M5", "H1"):
            book[tf.lower() + "_atr"] = atr[loc]
        provider.tf_times[tf] = ends[ix] - f.GRID[tf][0] * 60 * 10**9
        provider.tf_source_rows[tf] = ix
        provider.tf_tails[tf] = at - ix[0]
        matrix = provider.tf_values[tf] = np.zeros(
            (len(ix), len(fields["mtf"])), np.float32
        )
        for name, x in raw.items():
            matrix[:, fields["mtf"].index(name)] = x
        for i, col in exact[tf]:
            if fields["mtf"][col] in raw:
                surfaces["signal"][rows, i] = matrix[loc, col]
        ctx = {tf.lower() + "_rsi14_canon_v2": rsi}
        if tf == "D1":
            ctx.update(f._daily(prices[:, 3], ix))
        for k, v in ctx.items():
            surfaces["signal"][rows, fields["signal"].index("ctx_cont." + k)] = v[loc]
            surfaces["ctx_cont"][rows, fields["ctx_cont"].index(k)] = v[loc]
        book["tf_closed_ns"][:, j] = ends[pos]
    return provider, ticks, px, book


def test_all_families_all_clocks_and_detect_one_corrupt_historical_input(monkeypatch):
    provider, ticks, px, book = _provider(monkeypatch)
    result = f.audit(provider, ticks, px, book)
    assert all(
        not page["mismatches"] and all(page["families"].values())
        for page in result.values()
    )
    field = "ema200_slope_atr"
    j = provider.profile["physical_field_names"]["mtf"].index(field)
    provider.tf_values["D1"][0, j] += 0.1
    result = f.audit(provider, ticks, px, book)
    assert result["D1"]["mismatches"][field]["mismatches"] == 1
    assert f.decision(result, {})["status"] == "UNRESOLVED"
    book["tf_closed_ns"][-1, 1] += f.BAR
    with pytest.raises((RuntimeError, ValueError), match="FOUNDATION_CLOSED_M15"):
        f.audit(provider, ticks, px, book)


def _state():
    rng = np.random.default_rng(7)
    a = dict(
        mu=rng.normal(size=128),
        sd=np.linspace(0.5, 2, 128),
        offset=np.arange(5) * 0.01,
        prior=np.full(5, 0.5),
        beta=rng.normal(size=(128, 5)) * 0.01,
    )
    return f._ck({"readout_" + k: v for k, v in a.items()}, f.ex.enc.digest(a))


def test_t1_U_exact_and_differentiable():
    ck = _state()
    x = np.random.default_rng(2024).normal(size=(3, 128)).astype(np.float32)
    z = torch.tensor(x, requires_grad=True)
    u = f._u(z, ck)
    prob = f.ex.model.predict(x, ck)[0][:, 2]
    np.testing.assert_allclose(u.detach().numpy(), prob, rtol=0, atol=1e-14)
    gradient = torch.autograd.grad(u.sum(), z)[0].numpy()
    expected = (prob * (1 - prob))[:, None] * ck["beta"][:, 2] / ck["sd"]
    np.testing.assert_allclose(gradient, expected, rtol=1e-6)
    assert np.all(gradient != 0)
    with pytest.raises((ValueError, RuntimeError), match="FOUNDATION_READOUT"):
        f._ck({"readout_" + k: v for k, v in ck.items()}, "wrong")


def test_all_48_individual_encoder_swaps_and_14_raw_groups(monkeypatch):
    routes = f.t.donors._layout()[1]
    families = list(f.t.donors._layout()[0]["local_specialists"])
    monkeypatch.setattr(f.t.donors, "_check", lambda *_: None)
    monkeypatch.setattr(f.t.donors, "replace", lambda a, b, key: b)

    def branch():
        return torch.nn.ModuleDict({k: torch.nn.Identity() for k in families})

    m = SimpleNamespace(
        backbone=SimpleNamespace(
            specialist_encoder=branch(), mtf_family_encoder=branch()
        )
    )

    def emit(model, batch):
        x = torch.from_numpy(batch["x"])[:, None, None]
        values = [
            module(x)
            for branch in [model.backbone.specialist_encoder]
            + [model.backbone.mtf_family_encoder] * 5
            for module in branch.values()
        ]
        hidden = torch.cat(values, dim=2)[:, 0]
        return torch.nn.functional.pad(hidden, (0, 80)).numpy(), None

    monkeypatch.setattr(f.t, "emit", emit)
    x = {"x": np.arange(1, 4, dtype=np.float32)}
    donor = {"x": -x["x"]}
    _, control, raw, sites = f._swaps(m, x, donor, _state())
    assert control.shape == (3, 5) and set(raw) == set(routes) and len(raw) == 14
    assert set(sites) == f.t.probe.FAMILIES and len(sites) == 48
    assert all(
        site["encoder_changed"] == site["changed"] == 3 for site in sites.values()
    )
    json.dumps([raw, sites], allow_nan=False)


def test_input_only_clock_uses_strict_maturity_without_targets(monkeypatch):
    cut = np.datetime64("2022-01-01", "ns").astype(np.int64)
    stamp = cut + np.array([-f.DAY-f.BAR, -f.DAY, -f.BAR, 0, f.BAR])
    book = dict(issue=stamp, year=np.array([2021]*3+[2022]*2))
    monkeypatch.setattr(f.ex, "COUNTS", {2022: (1, 2)})
    a, b = f._input_origin(book, 2022)
    assert a.tolist() == [0] and b.tolist() == [3, 4]
    assert set(book) == {"year", "issue"}
