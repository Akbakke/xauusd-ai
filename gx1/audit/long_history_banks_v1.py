"""MultiRocket and HYDRA on the full 2010-2026H1 M5 history, judged like the selective direction model.

PLAN, fixed before any score was read:
- Same target, tape, yearly walk-forward, two training windows, confidence limits and hit rules
  as gx1.scripts.run_selective_direction_v1. Every fit ends 288 bars before the forecast year.
- Kernels run over M5, M15, H1, H4 and D1 steps ending at the issue bar, on log price and its
  change, scaled by past volatility. Thresholds come from 2010-2014 inputs without labels.
- Ridge strength is chosen per year from earlier forecast years only (highest AUC).
- Primary: BOTH and TREES+BOTH against TREES. Success needs a higher hit rate in the surest
  10 percent with a week-block 95 percent interval above zero for the paired difference, and no
  period (2016-21, 2022-24, 2025-26H1) below TREES. Everything else is description.
- 2025-2026H1 is reused DEV. No TEST, M1, external data, orders or economics.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import multiprocessing
from pathlib import Path
import tempfile
import time

import numpy as np

from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

STEPS = (1, 3, 12, 48, 276)
DILATIONS = (1, 2, 4, 7)
WINDOW = 64
SEED = 20261226
GROUPS, PER_GROUP = 8, 8
STRENGTH = (0.03, 0.3, 3.0, 30.0)
HISTORY = 276 * (WINDOW + 8 * 7 + 1) + 5520
FIRST = HISTORY + 1
BIAS_YEARS = (2011, 2014)
WORKERS = 4
_SHARED = {}


def kernels():
    """84 MiniRocket kernels (three weights of 2, six of -1) and zero-mean random HYDRA kernels."""
    fixed = np.full((84, 9), -1.0, np.float32)
    for i, at in enumerate(combinations(range(9), 3)):
        fixed[i, list(at)] = 2.0
    draw = np.random.default_rng(SEED).normal(size=(GROUPS * PER_GROUP, 9)).astype(np.float32)
    draw -= draw.mean(1, keepdims=True)
    return fixed / np.sqrt(18), draw / np.sqrt((draw**2).sum(1, keepdims=True))


def inputs(bars):
    lc = np.log(bars.close.to_numpy(float))
    r2 = np.r_[0.0, np.diff(lc) ** 2]
    total = np.cumsum(r2)
    vol = np.full(len(lc), np.nan)
    vol[5520:] = np.sqrt((total[5520:] - total[:-5520]) / 5520)
    return lc, vol


def convolve(z, weights, gap):
    """Causal: output at bar t uses t, t-gap, ..., t-8*gap. z is a 1-d tensor."""
    import torch

    out = torch.nn.functional.conv1d(z[None, None], weights.flip(1)[:, None], dilation=gap)
    return torch.nn.functional.pad(out[0], (8 * gap, 0))


def pooled(values, step):
    """Mean over WINDOW positions t, t-step, ... for every bar t (needs that much history)."""
    import torch

    k, n = values.shape
    extra = (-n) % step
    v = torch.nn.functional.pad(values.double(), (extra, 0)).view(k, -1, step)
    total = v.cumsum(1)
    total[:, WINDOW:] = total[:, WINDOW:] - total[:, :-WINDOW].clone()
    return (total.reshape(k, -1)[:, extra:] / WINDOW).float()


def responses(lc, vol, a, b):
    """Yield (bank, kernel responses) for bars a..b with full history in front."""
    import torch

    start = a - HISTORY + 5520
    price = lc[start:b]
    v = torch.from_numpy(vol[start:b].astype(np.float32))
    fixed, draw = (torch.from_numpy(k) for k in kernels())
    for step in STEPS:
        level = torch.from_numpy((price - price[0]).astype(np.float64)).double()
        change = torch.zeros_like(level)
        change[step:] = level[step:] - level[:-step]
        for name, series in (("level", level), ("change", change)):
            for d in DILATIONS:
                for bank, w in (("rocket", fixed), ("hydra", draw)):
                    # Double precision first: price levels are large against five-minute moves.
                    y = (convolve(series, w.double(), step * d) / (v * np.sqrt(step))).float()
                    yield (bank, step, name, d), torch.nan_to_num(y)


def thresholds(lc, vol, a, b):
    """One unlabelled quantile per fixed kernel, from the early years only."""
    share = (np.arange(84) * 0.6180339887 % 1) * 0.8 + 0.1
    out = {}
    for key, y in responses(lc, vol, a, b):
        if key[0] == "rocket":
            sample = y[:, -(b - a) :: 37].numpy()
            out[key] = np.array([np.quantile(s, q) for s, q in zip(sample, share)], np.float32)
    return out


def _threshold_year(span):
    return thresholds(_SHARED["lc"], _SHARED["vol"], *span)


def bank(lc, vol, a, b, cut, dtype=np.float32):
    """Feature matrix for bars a..b, plus which columns belong to which bank."""
    import torch

    columns = len(STEPS) * 2 * len(DILATIONS) * (2 * 84 + 2 * GROUPS * PER_GROUP)
    out, owner = np.empty((b - a, columns), dtype), []
    for key, y in responses(lc, vol, a, b):
        if key[0] == "rocket":
            above = y - torch.from_numpy(cut[key])[:, None]
            stats = [(above > 0).float(), above.clamp(min=0)]
        else:
            g = y.view(GROUPS, PER_GROUP, -1)
            top, low = g.max(1, keepdim=True), g.min(1, keepdim=True)
            stats = [torch.zeros_like(g).scatter_(1, top.indices, top.values.clamp(min=0)).view_as(y),
                     torch.zeros_like(g).scatter_(1, low.indices, 1.0).view_as(y)]
        for s in stats:
            got = pooled(s, key[1])[:, -(b - a) :].numpy()
            model.need(np.isfinite(got).all() and np.abs(got).max() < 6e4, "BANK")  # fits half precision
            out[:, len(owner) : len(owner) + len(got)] = got.T
            owner += [key[0]] * len(got)
    model.need(len(owner) == columns, "BANK_COLUMNS")
    return out, np.array(owner)


class Sums:
    """Running second moments, so every yearly refit uses all allowed rows exactly."""

    def __init__(self, x, y):
        self.n, self.y, self.yy = len(x), float(y.sum()), None
        self.x, self.xy, self.xx = x.sum(0, dtype=np.float64), x.T.astype(np.float64) @ y, (x.T @ x).astype(np.float32)

    @staticmethod
    def add(items):
        out = object.__new__(Sums)
        out.n, out.y, out.x, out.xy = (sum(getattr(i, k) for i in items) for k in ("n", "y", "x", "xy"))
        out.xx = items[0].xx.astype(np.float64)
        for i in items[1:]:
            out.xx += i.xx
        return out


def ridge(s, use, strengths):
    """Standardized ridge. Returns {strength: (coefficients on raw columns, intercept)}."""
    from scipy.linalg import cho_factor, cho_solve

    mean = s.x[use] / s.n
    g = s.xx[np.ix_(use, use)] / s.n - np.outer(mean, mean)
    sd = np.sqrt(np.clip(np.diag(g), 0, None))
    live = sd > 1e-6
    inverse = np.where(live, 1 / np.where(live, sd, 1), 0)
    g *= inverse[:, None]
    g *= inverse[None]
    c = (s.xy[use] / s.n - mean * s.y / s.n) * inverse
    out, at = {}, np.arange(len(g))
    for strength in strengths:
        g[at, at] = np.where(live, 1.0, 0.0) + strength
        beta = cho_solve(cho_factor(g, lower=True, check_finite=False), c, check_finite=False) * inverse
        out[strength] = beta, s.y / s.n - mean @ beta
    return out


def auc(score, up):
    order = np.argsort(score, kind="stable")
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    n1 = up.sum()
    return float((rank[up].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(up) - n1)))


def choose(scores, side, year):
    """Strength with the best AUC over earlier forecast years. The first year has no earlier one."""
    if year == run.YEARS[0]:
        return STRENGTH[2]
    earlier = [y for y in run.YEARS if y < year]

    def value(k):
        got = []
        for y in earlier:
            rows, s = scores[y][0], scores[y][1][k]
            hit = side[rows] != 0
            got.append(auc(s[hit], side[rows][hit] > 0))
        return np.mean(got)

    return max(STRENGTH, key=value)


def paired(one, two, side, resolved, years, week, tier, span):
    """Hit rate of one minus two at the same tier. Weeks are resampled together."""
    sums = []
    for forecasts in (one, two):
        rows, ok = [], []
        for y in range(max(span[0], 2016), span[1] + 1):
            before_rows, before = forecasts[y - 1]
            limits = model.cutoffs(before[resolved[before_rows]])
            r, p = forecasts[y]
            pick = (model.tier(p, limits) >= tier) & resolved[r] & (side[r] != 0)
            rows.append(r[pick])
            ok.append(np.where(p[pick] > 0.5, 1, -1) == side[r[pick]])
        r, ok = np.concatenate(rows), np.concatenate(ok)
        size = week.max() + 1
        sums.append((np.bincount(week[r], ok, size), np.bincount(week[r], minlength=size)))
    live = np.flatnonzero(sums[0][1] + sums[1][1])
    draw = np.random.default_rng(2).integers(0, len(live), (2000, len(live)))
    rate = [100 * h[live][draw].sum(1) / np.maximum(n[live][draw].sum(1), 1) for h, n in sums]
    point = [100 * h.sum() / n.sum() for h, n in sums]
    low, high = np.percentile(rate[0] - rate[1], [2.5, 97.5])
    return dict(difference=round(point[0] - point[1], 2), week_block_95=[round(float(low), 2), round(float(high), 2)])


def summary(forecasts, side, resolved, years, week):
    spans = {"all": (2016, 2026), **run.PERIODS}
    out = {}
    for name, f in forecasts.items():
        page = run.report(f, side, resolved, years, week)
        out[name] = {t: {k: {q: v[q] for q in ("reached", "hit_percent", "up_calls_percent", "up_actual_percent") if q in v}
                         for k, v in page[t].items() if k in spans} for t in page}
        out[name]["auc"] = {}
        for k, (a, b) in spans.items():
            pairs = [(f[y][1][side[f[y][0]] != 0], side[f[y][0]][side[f[y][0]] != 0] > 0) for y in range(a, b + 1)]
            out[name]["auc"][k] = round(float(np.mean([auc(*p) for p in pairs])), 4)
        if name != "TREES":
            out[name]["minus_TREES"] = {
                t: {k: paired(f, forecasts["TREES"], side, resolved, years, week, level, s) for k, s in spans.items()}
                for t, level in (("every_bar", 0), ("surest_10_percent", 1), ("surest_2_percent", 2))}
    return out


def blend(one, two):
    """Equal weight after dividing by each model's 2015 spread. Nothing later sets the scale."""
    scale = [np.std(f[2015][1] - 0.5) for f in (one, two)]
    out = {}
    for y in run.YEARS:
        model.need(np.array_equal(one[y][0], two[y][0]), "BLEND_ROWS")
        out[y] = one[y][0], 0.5 + 0.01 * ((one[y][1] - 0.5) / scale[0] + (two[y][1] - 0.5) / scale[1])
    return out


def _year_file(year):
    return _SHARED["scratch"] / f"X_{year}.npy"


def _sum_file(year):
    return _SHARED["scratch"] / f"S_{year}.npz"


def _build_year(year):
    """One year's features (half precision, used for fitting and scoring alike) and its second moments."""
    g = _SHARED
    rows, began = g["rows"][year], time.time()
    x, owner = bank(g["lc"], g["vol"], rows[0], rows[-1] + 1, g["cut"], np.float16)
    model.need(len(x) == len(rows), "BANK_ROWS")
    if year >= run.YEARS[0]:
        np.save(_year_file(year), x)
    fit = (g["side"][rows] != 0) & (rows < rows[-1] + 1 - model.PURGE_BARS)
    shape, x = x.shape, x[fit]
    s = Sums(x.astype(np.float32), g["side"][rows][fit].astype(np.float64))
    np.savez(_sum_file(year), n=s.n, y=s.y, x=s.x, xy=s.xy, xx=s.xx)
    print("built", year, shape, int(fit.sum()), round(time.time() - began), flush=True)
    return owner


def _load_sums(year):
    out = object.__new__(Sums)
    with np.load(_sum_file(year)) as z:
        out.n, out.y, out.x, out.xy, out.xx = int(z["n"]), float(z["y"]), z["x"], z["xy"], z["xx"]
    return out


def _score_year(job):
    window, year = job
    g, began, length, total = _SHARED, time.time(), model.WINDOWS[job[0]], None
    for y in g["rows"]:
        if y < year and (length is None or y >= year - length):
            one = _load_sums(y)
            total = Sums.add([one]) if total is None else Sums.add([total, one])
    x, out = np.load(_year_file(year), mmap_mode="r"), {}
    for name, use in g["sets"].items():
        fits = ridge(total, use, STRENGTH)
        beta = np.stack([fits[k][0] for k in STRENGTH], 1).astype(np.float32)
        parts = [x[a : a + 4000][:, use].astype(np.float32) @ beta for a in range(0, len(x), 4000)]
        p = np.concatenate(parts).astype(np.float64)
        out[name] = {k: 0.5 + 0.5 * (p[:, i] + fits[k][1]) for i, k in enumerate(STRENGTH)}
    print("scored", window, year, total.n, round(time.time() - began), flush=True)
    return out


def measure(out, only):
    began = time.time()
    out.mkdir(parents=True, exist_ok=False)
    bars = run.load_tape()
    side, resolved, _ = model.first_side(bars)
    years, week = bars.time.dt.year.to_numpy(), (model.clock(bars) // 10**9 // 86400 + 3) // 7
    week, at = week - week.min(), np.arange(len(bars))
    trees = None if only else run.walk_forward(model.features(bars).to_numpy(), side, years)
    print("trees", round(time.time() - began), flush=True)
    import torch

    torch.set_num_threads(1)
    lc, vol = inputs(bars)
    rows = {y: np.flatnonzero((years == y) & (at >= FIRST)) for y in range(2010, 2027)}
    fork = multiprocessing.get_context("fork")
    with tempfile.TemporaryDirectory(dir=out, prefix="scratch_") as scratch:
        _SHARED.update(lc=lc, vol=vol, side=side, rows={y: r for y, r in rows.items() if len(r)}, scratch=Path(scratch))
        span = [(int(np.searchsorted(years, y)), int(np.searchsorted(years, y + 1))) for y in range(BIAS_YEARS[0], BIAS_YEARS[1] + 1)]
        # Median over the four early years of each kernel's quantile: one fixed, unlabelled threshold.
        with ProcessPoolExecutor(WORKERS, mp_context=fork) as pool:
            found = list(pool.map(_threshold_year, span[:1] if only else span))
        _SHARED["cut"] = {k: np.median([f[k] for f in found], axis=0).astype(np.float32) for k in found[0]}
        print("thresholds", round(time.time() - began), flush=True)
        with ProcessPoolExecutor(WORKERS, mp_context=fork) as pool:
            owner = list(pool.map(_build_year, (2014, 2015) if only else _SHARED["rows"]))[0]
        _SHARED["sets"] = {"ROCKET": np.flatnonzero(owner == "rocket"), "HYDRA": np.flatnonzero(owner == "hydra"),
                           "BOTH": np.arange(len(owner))}
        if only:
            _SHARED["rows"] = {y: rows[y] for y in (2014, 2015)}
            _score_year(("five_years", 2015))
            print("rehearsal done", len(owner), round(time.time() - began), flush=True)
            return
        jobs = [(w, y) for y in run.YEARS for w in model.WINDOWS]
        with ProcessPoolExecutor(WORKERS, mp_context=fork) as pool:
            done = dict(zip(jobs, pool.map(_score_year, jobs)))
    scores = {n: {y: (rows[y], {k: np.mean([done[w, y][n][k] for w in model.WINDOWS], axis=0) for k in STRENGTH})
                  for y in run.YEARS} for n in _SHARED["sets"]}
    chosen = {n: {y: choose(scores[n], side, y) for y in run.YEARS} for n in scores}
    forecasts = {"TREES": trees}
    for name in scores:
        forecasts[name] = {y: (scores[name][y][0], scores[name][y][1][chosen[name][y]]) for y in run.YEARS}
    forecasts["TREES+BOTH"] = blend(trees, forecasts["BOTH"])
    np.savez(out / "FORECASTS.npz", rows=np.concatenate([trees[y][0] for y in run.YEARS]),
             **{k.replace("+", "_"): np.concatenate([f[y][1] for y in run.YEARS]) for k, f in forecasts.items()})
    result = dict(plan=__doc__, source_sha256=run.sha(Path(__file__).read_bytes()), columns=len(owner), chosen=chosen,
                  result=summary(forecasts, side, resolved, years, week), seconds=round(time.time() - began))
    run.publish(out / "RESULT.json", (json.dumps(result, indent=1) + "\n").encode())
    print("seconds", result["seconds"], "chosen", chosen, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rehearse", action="store_true", help="time one small slice, prints no scores")
    a = parser.parse_args()
    measure(a.out, a.rehearse)
