"""Checks of what the ten-year transformer is given, recomputed another way on the real prices. Test answers are not read.

One group per call: DATA, TIDSRAMMER, CHART, TALL, FASIT or MODELL. OK or FEIL is a verdict, INFO a measurement.
Three limits were corrected after the first run on 27 December 2026, when the cause was known: Saturday bars exist only in
2011-2013, before the training, the daily pause began at 17:15 in 2015, and the turned fields differ by rounding.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gx1.audit import long_history_networks_v1 as nets
from gx1.audit.ten_year_transformer_test_v1 import finished
from gx1.audit import longer_horizon_study_v1 as horizons
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.models import native_m5_selective_direction_v2 as second
from gx1.scripts import run_selective_direction_v1 as run

PART = sys.argv[1]
torch.set_num_threads(4)
CPU = torch.device("cpu")
M5 = 300 * 10**9
TF = ("M5", "M15", "H1", "H4", "D1")


def check(name, ok, note=""):
    print(("INFO " if ok is None else "OK   " if ok else "FEIL ") + PART + " | " + name + " | " + str(note), flush=True)


bars = run.load_tape()
fit, valid, test = nets.ten_split(bars)
rng = np.random.default_rng(5)
t = bars.time.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
o, h, lo_, c, v = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
lc, n, use = np.log(c), len(c), np.r_[fit, valid]
gap = np.diff(t)
ny = bars.time.dt.tz_convert("America/New_York")

if PART == "DATA":
    r = np.arange(fit[0], n)
    check("tid går alltid framover, ingen doble barer", (gap > 0).all(), n)
    check("alle barer starter på et helt femminutt", (t % M5 == 0).all())
    check("high er høyest og low er lavest", ((h >= np.maximum(o, c)) & (lo_ <= np.minimum(o, c))).all())
    check("ingen tomme eller null-priser", np.isfinite(np.c_[o, h, lo_, c]).all() and min(lo_) > 0)
    check("volum er aldri negativt eller tomt", np.isfinite(v).all() and v.min() >= 0, f"null volum: {(v == 0).sum()}")
    check("ingen priser etter 30. juni 2026", bars.time.iloc[-1] < pd.Timestamp("2026-07-01", tz="UTC"), bars.time.iloc[-1])
    check("ingen barer på lørdag (New York)", not (ny.dt.dayofweek == 5).to_numpy()[fit[0] :].any(), f"{int((ny.dt.dayofweek == 5).sum())} før 2015")
    per = bars.time.dt.year.value_counts().sort_index()
    check("hvert år 2015-2025 er fullt", per.loc[2015:2025].min() > 68000, dict(per.loc[2015:2025]))
    g = gap[fit[0] :]
    small = (g > M5) & (g < 40 * 60 * 10**9)
    check("hull på 10-40 minutter", None, f"{small.sum()} hull, {(g[small] / M5 - 1).sum():.0f} barer av {len(g)}")
    at = ny.iloc[fit[0] : -1].reset_index(drop=True)[(g >= 45 * 60 * 10**9) & (g <= 90 * 60 * 10**9)]
    q = ((at.dt.hour == 16) | ((at.dt.year == 2015) & (at.dt.hour == 17))).mean()
    check("den daglige pausen følger New York kl. 17 sommer og vinter", q > 0.95, f"{100 * q:.1f} % av {len(at)}")
    raw = pd.concat([pd.read_parquet(run.TAPE / f"year={y}/part-000.parquet", columns=["time", "bid_close", "ask_close"]) for y in range(2010, 2027)], ignore_index=True)
    check("ask er alltid over bid", (raw.ask_close > raw.bid_close).mean() > 0.9999, f"{int((raw.ask_close <= raw.bid_close).sum())} unntak")
    check("sluttprisen er midt mellom bid og ask", np.abs((raw.ask_close + raw.bid_close) / 2 - c).max() < 0.011, np.abs((raw.ask_close + raw.bid_close) / 2 - c).max())
    same = pd.Series(c[r])
    k = (same != same.shift()).cumsum().value_counts().max()
    check("ingen fryste priser over 1 time", k <= 12, f"lengste rekke like sluttkurser: {k}")
    mv = np.abs(np.diff(lc))[fit[0] :]
    typical = pd.Series(mv).rolling(2000, min_periods=100).median().shift(1).to_numpy()
    back = np.r_[np.abs(lc[fit[0] + 2 :] - lc[fit[0] : -2]), 1]
    bad = (mv > 25 * typical) & (back < 0.15 * mv)
    check("falske prishopp som straks går tilbake", bad.sum() < 20, int(bad.sum()))
    first = (ny.dt.dayofweek == 4) & (ny.dt.day <= 7) & (bars.time.dt.year >= 2015)
    size = pd.Series((h - lo_) / c)[first].groupby(ny[first].dt.strftime("%H:%M")).mean()
    check(
        "klokka stemmer: amerikansk jobbrapport slår ut i baren 08:30, ikke 08:25",
        size["08:30"] > 3 * size["08:25"] and size["08:30"] > size["08:35"],
        f"{size['08:30'] / size['08:25']:.1f} ganger større",
    )
    jump = np.abs(o[1:] - c[:-1]) / c[:-1]
    run_on = gap == M5
    check("åpning henger sammen med forrige slutt", np.quantile(jump[run_on], 0.99) < 5e-4, f"99 % under {1e4 * np.quantile(jump[run_on], 0.99):.1f} promille/10")

if PART == "TIDSRAMMER":
    market = nets.BothWays(bars, CPU, int(fit[-1]) + 1)
    pick = np.sort(rng.choice(use, 400, replace=False))
    T = torch.as_tensor(pick)
    r2 = np.r_[0, np.diff(lc) ** 2]
    lv = np.log1p(v)

    def vol(e):
        return np.sqrt(r2[e - 5519 : e + 1].mean())

    for j, m in enumerate((1, 3, 12, 48, 276)):
        w = market.window(T, j).numpy()
        worst = np.zeros(4)
        for i, a in enumerate(pick):
            for s in (0, 1, 31, 62, 63):
                e = a - (63 - s) * m
                inside = slice(e - m + 1, e + 1)
                unit = vol(e) * m**0.5
                top, low = np.log(h[inside].max()), np.log(lo_[inside].min())
                want = [
                    np.clip((lc[e] - lc[a]) / (vol(a) * m**0.5), -30, 30) / 4,
                    np.clip((lc[e] - lc[e - m]) / unit, -10, 10),
                    min((top - low) / unit, 10),
                    (2 * lc[e] - top - low) / (top - low) if top > low else 0,
                ]
                worst = np.maximum(worst, np.abs(np.array(want) - w[i, s, :4]))
        check(f"{TF[j]}: avstand, bevegelse, størrelse og plass i baren regnet ut for hånd", worst.max() < 2e-3, f"største avvik {worst.max():.1e}")
        roll = pd.Series(lv).rolling(m).mean().to_numpy()
        bad = max(abs(np.clip((roll[a] - roll[a - 5519 : a + 1].mean()) / roll[a - 5519 : a + 1].std(ddof=1), -10, 10) - w[i, 63, 4]) for i, a in enumerate(pick[:150]))
        check(f"{TF[j]}: volum regnet ut for hånd", bad < 5e-3, f"{bad:.1e}")
        check(f"{TF[j]}: siste steg slutter nøyaktig i nå-baren", (w[:, 63, 0] == 0).all())
        e = use[:, None] - np.arange(64) * m
        full = (t[e] - t[e - m + 1] == (m - 1) * M5).mean()
        back = (t[use] - t[use - 64 * m]) / 3.6e12
        check(f"{TF[j]}: steg uten pause eller hull inni, og hvor langt bakover", None, f"{100 * full:.1f} % hele, ser median {np.median(back):.0f} timer")
        if m in (3, 12, 48):
            on = ((t[use] + M5) % (m * M5) == 0).mean()
            check(f"{TF[j]}: nå-øyeblikk der barene er de samme som på chartet", None, f"{100 * on:.0f} %")
    a = int(valid[3000])
    keep = torch.arange(a - 50, a + 1)
    for name, lo, hi, equal in (("endret framtid endrer ingenting", a + 1, n, True), ("endret siste bar endrer alle tidsrammer", a, a + 1, False)):
        d = bars.copy()
        d.loc[lo : hi - 1, ["open", "high", "low", "close"]] *= 1.03
        d.loc[lo : hi - 1, "volume"] += 900
        other = nets.BothWays(d, CPU, int(fit[-1]) + 1)
        q = keep if equal else keep[-1:]
        res = [torch.equal(market.window(q, j), other.window(q, j)) for j in range(5)]
        check(name + " (vinduer)", all(res) if equal else not any(res))
        check(name + " (61 tall)", torch.equal(market.f[q], other.f[q]) == equal)
    check("første treningsrad har full historie på alle tidsrammer", fit[0] - 64 * 276 - 5520 > 0, f"rad {fit[0]}, trenger {64 * 276 + 5520}")
    clip = [(market.x[j][torch.as_tensor(use)].abs() >= 10).float().mean().item() for j in range(5)]
    check("nesten ingen verdier kuttes", max(clip) < 0.01, [f"{100 * k:.2f} %" for k in clip])

if PART == "CHART":
    seen = nets.ChartBars(bars, CPU, int(fit[-1]) + 1, 64)
    r2 = np.r_[0, np.diff(lc) ** 2]
    lv = np.log1p(v)
    r0 = fit[0] - 90 * 288
    local = (ny.dt.tz_localize(None) + pd.Timedelta(hours=7)).reset_index(drop=True)
    utc = bars.time.reset_index(drop=True)
    pick = np.sort(rng.choice(use, 250, replace=False))
    keys = (utc, utc.dt.floor("15min"), utc.dt.floor("h"), local.dt.floor("4h"), local.dt.floor("D"))
    for j, (m, key) in enumerate(zip((1, 3, 12, 48, 276), keys)):
        key = key.astype("int64").to_numpy()
        names = np.unique(key[r0:])
        start = r0 + np.searchsorted(key[r0:], names)
        stop = r0 + np.searchsorted(key[r0:], names, side="right")
        worst = np.zeros(6)
        w = seen.window(torch.as_tensor(pick), j).numpy()
        for i, a in enumerate(pick):
            at = np.searchsorted(names, key[a])
            for s in (0, 1, 31, 61, 62, 63):
                k = at - 63 + s
                b, e = start[k], min(stop[k] - 1, a)
                top, low = np.log(h[b : e + 1].max()), np.log(lo_[b : e + 1].min())
                unit = np.sqrt(r2[e - 5519 : e + 1].mean() * m)
                now = np.sqrt(r2[a - 5519 : a + 1].mean() * m)
                lately = lv[e - 5519 : e + 1]
                want = [
                    np.clip((lc[e] - lc[a]) / now, -30, 30) / 4,
                    np.clip((lc[e] - lc[b - 1]) / unit, -10, 10),
                    min((top - low) / unit, 10),
                    (2 * lc[e] - top - low) / (top - low) if top > low else 0,
                    np.clip((lv[b : e + 1].mean() - lately.mean()) / lately.std(ddof=1), -10, 10),
                    1 if s < 63 else min((e - b + 1) / m, 1),
                ]
                worst = np.maximum(worst, np.abs(np.array(want) - w[i, s]))
        check(f"{TF[j]}: ekte chartbarer regnet ut for hånd, også den som er under dannelse", worst.max() < 3e-3, f"største avvik {worst.max():.1e}")
        size = pd.Series(stop - start)[1:-1]
        check(f"{TF[j]}: M5-barer i hver bar", None, f"vanligst {int(size.mode()[0])}, {100 * (size == size.mode()[0]).mean():.0f} % er slik")
    begin = local.iloc[np.r_[np.flatnonzero(np.diff(keys[4].astype("int64")) != 0) + 1]] - pd.Timedelta(hours=7)
    begin = begin[begin.dt.year >= 2016]
    check("D1 begynner når New York åpner igjen etter kl. 17", begin.dt.hour.isin([17, 18]).mean() > 0.98, begin.dt.strftime("%H:%M").value_counts().head(3).to_dict())
    a = int(valid[3000])
    d = bars.copy()
    d.loc[a + 1 :, ["open", "high", "low", "close"]] *= 1.03
    d.loc[a + 1 :, "volume"] += 900
    other = nets.ChartBars(d, CPU, int(fit[-1]) + 1, 64)
    keep = torch.arange(a - 300, a + 1)
    check("chartbarer: endret framtid endrer ingenting", all(torch.equal(seen.window(keep, j), other.window(keep, j)) for j in range(5)))
    check("256 barer finnes for første treningsrad på alle tidsrammer", min(int(k[fit[0]]) for k in seen.number) > 256, [int(k[fit[0]]) for k in seen.number])

if PART == "TALL":
    x = second.features(bars)
    X = x.to_numpy()
    check("61 tall, bare fra gullprisen", x.shape[1] == 61, ", ".join(x.columns[:70]))
    check("tomme tall i trening og validering", np.isnan(X[use]).mean() < 1e-3, f"{100 * np.isnan(X[use]).mean():.3f} %")
    check("ingen tall er konstante", (np.nanstd(X[fit], 0) > 0).all())
    for a in (int(fit[200000]), int(valid[8000])):
        cut = second.features(bars.iloc[: a + 1].copy()).to_numpy()[-1]
        check(f"tallene blir like når framtiden slettes ({str(bars.time[a])[:16]})", np.allclose(cut, X[a], atol=2e-4, rtol=1e-3, equal_nan=True))
    pick = np.sort(rng.choice(use, 300, replace=False))
    prev = np.r_[c[0], c[:-1]]
    tr = (np.maximum(h, prev) - np.minimum(lo_, prev)) / c
    from scipy.signal import lfilter

    for tf, m in (("m5", 1), ("m15", 3), ("h1", 12), ("h4", 48), ("d1", 276)):
        bad = []
        for span in (20, 50, 200):
            k = 2 / (span * m + 1)
            ema = lfilter([k], [1, k - 1], lc, zi=[(1 - k) * lc[0]])[0]
            bad += [abs((lc[a] - ema[a]) / (tr[a - 14 * m + 1 : a + 1].mean() * m**0.5) - x[f"ema{span}_{tf}"][a]) for a in pick]
        mv = np.r_[np.full(m, np.nan), lc[m:] - lc[:-m]]
        rsi = [abs(np.clip(q, 0, None).sum() / np.abs(q).sum() - x[f"rsi_{tf}"][a]) for a in pick for q in [mv[a - 14 * m + 1 : a + 1]]]
        don = [abs((c[a] - lo_[a - 20 * m + 1 : a + 1].min()) / (h[a - 20 * m + 1 : a + 1].max() - lo_[a - 20 * m + 1 : a + 1].min()) - x[f"donch_{tf}"][a]) for a in pick]
        check(f"{tf.upper()}: EMA 20/50/200, RSI og kanal regnet ut for hånd", max(max(bad), max(rsi), max(don)) < 5e-3, f"{max(bad):.1e} {max(rsi):.1e} {max(don):.1e}")
    hh = bars.time.dt.hour + bars.time.dt.minute / 60
    check("klokkeslett og ukedag stemmer", np.allclose(x.hs, np.sin(hh * np.pi / 12), atol=1e-5) and (x.dow == bars.time.dt.dayofweek).all())
    day = bars.time.dt.floor("D")
    day = day.where(day.dt.dayofweek != 6, day + pd.Timedelta("1D"))
    code = pd.factorize(day)[0]
    start = np.r_[np.flatnonzero(np.r_[True, np.diff(code) > 0]), n]
    vv = np.sqrt((pd.Series(lc).diff() ** 2).rolling(276).mean().to_numpy())
    bad = [abs((c[a] - h[start[code[a] - 1] : start[code[a]]].max()) / c[a] / vv[a] - x.pdh[a]) for a in pick]
    check("gårsdagens topp er fra forrige handelsdag", max(bad) < 1e-2, f"{max(bad):.1e}")
    hour = t // (12 * M5)
    st = np.r_[np.flatnonzero(np.r_[True, np.diff(hour) > 0]), n]
    H = np.array([h[a:b].max() for a, b in zip(st, st[1:])])
    L = np.array([lo_[a:b].min() for a, b in zip(st, st[1:])])
    C = c[st[1:] - 1]
    P = np.r_[np.nan, C[:-1]]
    TR = np.fmax(H - L, np.fmax(abs(H - P), abs(L - P)))
    A = lfilter([1 / 14], [1, -13 / 14], TR, zi=[13 / 14 * TR[0]])[0]
    end = (hour[st[:-1]] + 1) * 12 * M5
    got = model.h1_atr(bars)
    bad = [abs(A[np.searchsorted(end, t[a] + M5, side="right") - 1] - got[a]) for a in pick]
    check("H1-ATR bruker bare ferdige timer", max(bad) < 1e-6, f"{max(bad):.1e}")
    early = X[nets.FIRST : fit[-1] + 1]
    market = nets.BothWays(bars, CPU, int(fit[-1]) + 1)
    mid = np.nanmedian(early, 0)
    sp = np.nanpercentile(early, 75, 0) - np.nanpercentile(early, 25, 0)
    check("skalaen er laget bare av tall fra før 2026", np.allclose(np.nan_to_num((X[valid] - mid) / sp).clip(-5, 5), market.f[torch.as_tensor(valid)].numpy(), atol=1e-3))
    f = market.f.numpy()
    a, b = (abs(f[fit]) >= 5).mean(0), (abs(f[valid]) >= 5).mean(0)
    k = np.argsort(b - a)[::-1][:3]
    check("2026 ligger innenfor det modellen har lært av", b.max() < 0.1, "; ".join(f"{x.columns[i]} {100 * a[i]:.1f}->{100 * b[i]:.1f} % kuttet" for i in k))
    up = bars.copy()
    s = 1000.0
    up["open"], up["close"], up["high"], up["low"] = s * s / o, s * s / c, s * s / lo_, s * s / h
    other = nets.BothWays(up, CPU, int(fit[-1]) + 1)
    T = torch.as_tensor(pick)
    W = market.view(T, torch.ones(len(T), dtype=torch.bool))[0]
    dif = max((W[j] - other.window(T, j)).abs().max().item() for j in range(5))
    check("speilvendt marked er riktig speilet (vinduer)", dif < 5e-3, f"{dif:.1e}")
    fx = second.features(up).to_numpy()[pick]
    q = second.turned(x).to_numpy()[pick]
    d = min(np.corrcoef(np.nan_to_num(fx[:, i]), np.nan_to_num(q[:, i]))[0, 1] for i in range(61))
    check("speilvendt marked er riktig speilet (61 tall)", d > 0.99, f"laveste samsvar {d:.4f}")

if PART == "FASIT":
    sides = nets.two_sides(bars)
    atr = model.h1_atr(bars)
    names = ("1 time", "4 timer")
    for j, (hz, size) in enumerate(((12, 0.75), (48, 1.5))):
        bad = 0
        for a in rng.choice(use, 4000, replace=False):
            top, low, s = c[a] + size * atr[a], c[a] - size * atr[a], 0
            for k in range(a + 1, a + hz + 1):
                u, d = h[k] >= top, lo_[k] <= low
                if u or d:
                    s = 0 if u and d else 1 if u else -1
                    break
            bad += s != sides[a, j]
        check(f"{names[j]}: fasit regnet ut for hånd på 4 000 rader", bad == 0, f"{bad} avvik")
        s = sides[:, j]
        check(
            f"{names[j]}: omtrent like mange opp som ned",
            abs((s[fit] > 0).sum() / (s[fit] != 0).sum() - 0.5) < 0.05,
            f"opp i trening {100 * (s[fit] > 0).sum() / (s[fit] != 0).sum():.1f} %, validering {100 * (s[valid] > 0).sum() / (s[valid] != 0).sum():.1f} %",
        )
        check(f"{names[j]}: andel med tydelig svar", None, f"trening {100 * (s[fit] != 0).mean():.0f} %, validering {100 * (s[valid] != 0).mean():.0f} %")
        long = (t[use + hz] - t[use]) > hz * M5
        week = (t[use + hz] - t[use]) > 24 * 3600 * 10**9
        on = s[use] != 0
        check(f"{names[j]}: svar som går over en pause", None, f"daglig pause eller hull {100 * long[on].mean():.1f} %, derav helg {100 * week[on].mean():.1f} %")
    ends = bars.copy()
    a = int(valid[4000])
    ends.loc[a + 49 :, ["open", "high", "low", "close"]] *= 2
    check("fasit ser aldri lenger enn fire timer fram", (nets.two_sides(ends)[a - 3000 : a + 1] == sides[a - 3000 : a + 1]).all())
    q = horizons.spread(bars)
    check("bevegelsen er mye større enn spreaden (4 timer)", np.median(1.5 * atr[valid] / q[valid]) > 10, f"{np.median(1.5 * atr[valid] / q[valid]):.0f} ganger")
    x = second.features(bars)
    X = np.nan_to_num(x.to_numpy())
    on = valid[sides[valid, 1] != 0]
    every = [(max(k, 1 - k), x.columns[i]) for i in range(61) for k in [nets.banks.auc(X[on, i], sides[on, 1] > 0)]]
    tr = fit[::7]
    tr = tr[sides[tr, 1] != 0]
    lone = [(max(k, 1 - k), x.columns[i]) for i in range(61) for k in [nets.banks.auc(X[tr, i], sides[tr, 1] > 0)]]
    check("ingen enkelt-tall avslører svaret (juks ville gitt over 0,65)", max(lone)[0] < 0.65, f"best i trening {max(lone)[1]} {max(lone)[0]:.3f}")
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB

    y = sides[tr, 1] > 0
    fake = HGB(max_iter=60, random_state=1).fit(X[tr], rng.permutation(y))
    k = nets.banks.auc(fake.predict_proba(X[on])[:, 1], sides[on, 1] > 0)
    check("stokket fasit gir ingen evne", abs(k - 0.5) < 0.04, f"{k:.3f}")
    real = HGB(max_iter=60, random_state=1).fit(X[tr], y)
    check("ekte fasit gir evne på samme måte", None, f"{nets.banks.auc(real.predict_proba(X[on])[:, 1], sides[on, 1] > 0):.3f}")
    yr = bars.time.dt.year.to_numpy()
    check("trening er bare 2015-2025", set(yr[fit]) == set(range(2015, 2026)), len(fit))
    check("validering er bare januar-mars 2026", set(yr[valid]) == {2026} and set(bars.time.dt.month.to_numpy()[valid]) == {1, 2, 3}, len(valid))
    check("test er bare april-juni 2026", set(yr[test]) == {2026} and set(bars.time.dt.month.to_numpy()[test]) == {4, 5, 6}, len(test))
    check("ingen rad er i to deler", not (set(fit) & set(valid) or set(valid) & set(test)))
    check("siste treningssvar er kjent før valideringen starter", fit[-1] + 48 < valid[0] and valid[-1] + 48 < test[0], f"{valid[0] - fit[-1] - 1} barer luft")

if PART == "MODELL":
    R = Path("/home/andre2/GX1_RUNS/TEN_YEARS_CHART")
    sides = nets.two_sides(bars)
    market = nets.bars_seen(bars, CPU, int(fit[-1]) + 1, nets.TEN_YEARS["CALM"])
    code = run.sha(Path(nets.__file__).read_bytes())
    P = {}
    for v_ in ("ASKED_1", "ASKED_2", "CALM_1", "CALM_2"):
        F = finished(R, *v_.split("_"))
        note = json.loads((F / "RUN.json").read_text())
        z = np.load(F / "VALID.npz")
        P[v_] = z["p"]
        log = note["log"]
        loss = [q["valid_loss"] for q in log]
        check(f"{v_}: trent med koden som er låst, testen ikke lest", note["source_sha256"] == code and note["test_read"] is False)
        check(
            f"{v_}: beste epoke er valgt, stopp etter fem uten bedring",
            note["best_pass"] == int(np.argmin(loss)) + 1 and len(loss) == min(note["best_pass"] + 5, 30),
            f"epoke {note['best_pass']} av {len(loss)}",
        )
        check(f"{v_}: riktige valideringsrader", np.array_equal(z["rows"], valid))
        check(f"{v_}: bedre enn myntkast på validering", min(loss) < np.log(2), f"{min(loss)} mot 0.69315")
        flip = nets.TEN_YEARS[v_[:-2]]["flip"]
        net = nets.TwoAnswers(61, nets.TEN_YEARS[v_[:-2]])
        net.load_state_dict(torch.load(F / "WEIGHTS.pt", weights_only=True))
        some = valid[::6]
        p = nets.chances(net, market, some, False)
        s = sides[some]
        q = nets.chances(net, market, some[::5], flip)
        check(f"{v_}: lagret modell gir samme svar igjen", np.abs(q - z["p"][::30]).max() < 0.02, f"{np.abs(q - z['p'][::30]).max():.4f}")
        base = nets.judged(p, s)
        T = torch.as_tensor(some)
        mix = torch.as_tensor(rng.permutation(len(some)))

        def lose(change):
            out = []
            with torch.no_grad():
                win, f = market.view(T, torch.zeros(len(T), dtype=torch.bool))
                win, f = change([w.clone() for w in win], f.clone())
                for i in range(0, len(T), 512):
                    out.append(torch.sigmoid(net([w[i : i + 512] for w in win], f[i : i + 512])))
            return nets.judged(torch.cat(out).numpy().astype(float), s)[1]

        note = [f"alt {base[1]}"]
        for j in range(5):
            note.append(f"uten {TF[j]} {lose(lambda w, f, j=j: ([w[k][mix] if k == j else w[k] for k in range(5)], f))}")

        def old(w, f):
            for k in range(5):
                w[k][:, :32] = w[k][mix][:, :32]
            return w, f

        note += [f"uten eldste halvdel {lose(old)}", f"uten de 61 tallene {lose(lambda w, f: (w, f[mix]))}", f"uten alle barer {lose(lambda w, f: ([k[mix] for k in w], f))}"]
        check(f"{v_}: hva den bruker (evne 1t/4t, 0,5 = myntkast)", None, "; ".join(note))
        turn = lose(lambda w, f: ([k.flip(1) for k in w], f))
        check(f"{v_}: evne når barene spilles baklengs", None, f"{turn} mot {base[1]}")
    x = second.features(bars)
    on = sides[valid, 1] != 0
    y = sides[valid, 1][on] > 0
    check(
        "enkle regler på samme måneder (4 t)", None, "; ".join(f"{k} {nets.banks.auc(np.nan_to_num(x[k].to_numpy())[valid][on], y):.3f}" for k in ("ret12", "ret48", "ema50_h1", "ema50_h4", "rsi_h1"))
    )
    check("utgavene er delvis enige", None, f"samvariasjon {np.corrcoef(P['ASKED_1'][:, 1], P['CALM_1'][:, 1])[0, 1]:.2f}")
