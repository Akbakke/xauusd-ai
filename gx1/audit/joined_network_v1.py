"""One network that reads five charts together, in order, and learns how far the price goes. Run through long_history_networks_v1 --kind joined.

The user, 29 December 2026: set up the joined network. What no earlier network was given:
- 64 steps on each of M5, M15, H1, H4 and D1. Every step is a whole picture (joined_bars_v1): RSI, EMAs, place, swings, volatility and
  unusual volume on all five charts at that same moment, the known levels, the clock, and the candle of the chart being read.
- Every step also says how long ago it was, on one scale for all charts, so H1 and H4 at the same hour can be recognised as such.
- The answer is the size of the move, close[t+H] - open[t+1] in H1 ATR, so a large move counts more than a small one. It is learned for
  15 and 30 minutes, 1 and 4 hours together. Only 1 and 4 hours are judged.
- The market is also learned upside down, and a forecast is half the difference between the two ways of seeing it.
- The 61 fields of today's trees are left out: earlier networks leaned on them and hardly read the bars.

KNOWN   real pictures with made-up answers, where the truth is known. Settings and the number of passes are chosen here, and only here
WALK    for every year from 2016 to June 2026 a new network learns on everything before it. The last three months before the year are
        kept out and only set the limit for the surest 10 percent
joined_network_report_v1 holds the locked demands and judges.
"""

from dataclasses import asdict, dataclass
import json
import math
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from gx1.audit import long_history_networks_v1 as networks
from gx1.audit.long_history_networks_v1 import half
from gx1 import data as sealed
from gx1.data import checked, gold
from gx1.features import joined_bars_v1 as joined, new_york
from gx1.gbdt import config, data, evaluate, labels, pipeline
from gx1.labels import net_move
from gx1.models import native_m5_selective_direction_v1 as model, native_m5_selective_direction_v2 as second
from gx1.scripts import run_selective_direction_v1 as tape
from gx1.setups import close_model

HORIZONS = close_model.HORIZONS  # 15m, 30m, 1h, 4h
LENGTH = 64  # the choice of window_comparison_v1
SCALE_END = "2014-01-01"  # the spread of every input is measured before this day, once
SEEDS = (1, 2, 3)
MOST = 3.0  # moves beyond three units count as three. A unit is one H1 ATR at one hour, and grows with the root of time
GAP = 96  # bars left empty between two parts: the longest horizon and 48 more, as in gx1.gbdt
BATCH, AVERAGE = 1024, 0.999
WAVES = torch.logspace(math.log10(0.5), math.log10(32), 8)  # how finely the age of a step is told
CONTENT = len(joined.NAMES) + len(joined.SHAPE) + 1  # the picture, the candle and how far the price then was from now
INPUTS = CONTENT + 2 * len(WAVES) + len(joined.FRAMES)


@dataclass(frozen=True)
class How:
    """Everything that was tried on made-up answers. One pass is every third bar, the next pass takes the bars beside them."""

    width: int = 128
    layers: int = 3
    heads: int = 8
    dropout: float = 0.3
    rate: float = 1e-4
    decay: float = 0.2
    body: str = "NOW"  # NOW: transformer, the answer is read from the newest step of the five charts. START: from a token of its own, as in earlier networks. FILTER: see Filter
    steps: int = 63  # earlier steps per chart drawn at random for each batch while learning. All are used in a forecast
    noise: float = 0.0  # added to every number while learning: half of it follows a number through all steps, half is new in each step
    columns: float = 0.0  # share of the numbers taken away while learning, a new choice for every row
    sides: bool = False  # every number is also shown as which side of the usual it is on, so a line like zero is seen sharply
    members: int = 1  # networks that begin differently, each learned by itself. Their mean is the forecast, as with the trees of a forest


FEW, SMALL = dict(steps=31), dict(width=64, layers=2, heads=4, steps=31)
TRIED = {
    "START": How(body="START"),
    "NOW": How(),
    "SLOW": How(rate=3e-5),
    "FEW": How(**FEW),
    "NOISE": How(**FEW, noise=0.5),
    "COLUMNS": How(**FEW, columns=0.3),
    "SMALL": How(**SMALL),
    "SMALL_NOISE": How(**SMALL, noise=0.5, columns=0.3),
    "FILTER": How(body="FILTER", width=64, layers=2),
    "FILTER_NOISE": How(body="FILTER", width=64, layers=2, noise=0.5, columns=0.3),
    "FILTER_FAST": How(body="FILTER", width=64, layers=2, noise=0.5, columns=0.3, rate=3e-4),
    "FILTER_SLOW": How(body="FILTER", width=64, layers=2, rate=3e-5),
    "FILTER_SMALL": How(body="FILTER", width=32, layers=1),
    "FILTER_HARD": How(body="FILTER", width=64, layers=2, dropout=0.5, decay=1.0, noise=1.0, columns=0.5),
    "SIDES": How(body="FILTER", width=32, layers=1, sides=True),
    "MANY": How(body="FILTER", width=32, layers=1, members=8),
    "MANY_SIDES": How(body="FILTER", width=32, layers=1, members=8, sides=True),
    "MANY_TINY": How(body="FILTER", width=16, layers=1, members=8, sides=True),
}
CHOSEN = ("MANY", 3)  # way of learning and number of passes, taken from KNOWN only and locked before WALK


@dataclass(frozen=True)
class Fold:
    name: str
    fit: np.ndarray
    before: np.ndarray
    test: np.ndarray


class Market:
    """Pictures and candles both ways up on the device. Steps are gathered by the number of the M5 bar that ended them."""

    def __init__(self, bars, device):
        x, shapes, charts = joined.pictures(bars)
        self.first = joined.first_ready(x, charts, LENGTH)
        early = np.arange(self.first, int((bars.time < pd.Timestamp(SCALE_END, tz="UTC")).sum()))
        model.need(len(early) > 0, "SCALE_ROWS")
        middle, spread = joined.scales(x, joined.NAMES_TURNED, early)
        x = np.nan_to_num((x - middle) / spread)
        parts = []
        for s in shapes:
            middle, spread = joined.scales(s, joined.SHAPE_TURNED, early)
            parts.append(np.nan_to_num((s - middle) / spread))
        s = np.stack(parts)
        put = lambda v: torch.from_numpy(np.ascontiguousarray(v)).to(device)  # noqa: E731
        self.x = put(np.stack([x, joined.turned(x, joined.NAMES_TURNED)]))
        self.s = put(np.stack([s, joined.turned(s, joined.SHAPE_TURNED)]).astype(np.float32))
        self.close = put(np.log(bars.close.to_numpy(float)))
        self.atr = put(np.nan_to_num(np.stack([c.atr for c in charts]), nan=1.0).astype(np.float32))
        self.number, self.last = [put(c.k) for c in charts], [put(c.last) for c in charts]
        self.back = torch.arange(LENGTH - 1, 0, -1, device=device)
        self.waves, self.name = WAVES.to(device), torch.eye(len(charts), device=device)
        self.device = device

    def steps(self, t, backs=None):
        """(rows, charts, steps): the M5 bar that ended each step. The last step is the bar being formed at t."""
        backs = backs or [self.back] * len(self.last)
        return torch.stack([torch.cat([self.last[j][self.number[j][t][:, None] - backs[j]], t[:, None]], 1) for j in range(len(self.last))], 1)

    def view(self, t, flip, backs=None):
        """Everything the network sees at bars `t`, upside down where `flip` is one."""
        at, way = self.steps(t, backs), flip[:, None, None]
        chart = torch.arange(at.shape[1], device=self.device)[None, :, None]
        level = torch.arcsinh((self.close[at] - self.close[t][:, None, None]).float() / self.atr[chart, t[:, None, None]]) * (1 - 2 * way)
        age = torch.log1p((t[:, None, None] - at).float())[..., None] * self.waves
        return torch.cat([self.x[way, at], self.s[way, chart, at], level[..., None], torch.sin(age), torch.cos(age), self.name[None, :, None].expand(len(t), -1, at.shape[2], -1)], -1)


class Read(nn.Module):
    """One small network reads every step, whichever chart it is from."""

    def __init__(self, how):
        super().__init__()
        self.sides, w = how.sides, how.width
        self.net = nn.Sequential(nn.Linear(INPUTS + CONTENT * how.sides, 2 * w), nn.GELU(), nn.Linear(2 * w, w))

    def forward(self, steps):
        return self.net(torch.cat([steps, torch.tanh(4 * steps[..., :CONTENT])], -1) if self.sides else steps)


class Joined(nn.Module):
    """A transformer lets every step look at all others."""

    def __init__(self, how, answers=len(HORIZONS)):
        super().__init__()
        self.how, w = how, how.width
        self.read = Read(how)
        self.start = nn.Parameter(torch.randn(1, 1, w) * 0.02) if how.body == "START" else None
        layer = nn.TransformerEncoderLayer(w, how.heads, 2 * w, how.dropout, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, how.layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, answers))
        nn.init.zeros_(self.out[1].weight), nn.init.zeros_(self.out[1].bias)  # it begins without an opinion

    def forward(self, steps):
        z, long = self.read(steps).flatten(1, 2), steps.shape[2]
        if self.start is not None:
            return self.out(self.body(torch.cat([self.start.expand(len(z), -1, -1), z], 1))[:, 0])
        return self.out(self.body(z)[:, long - 1 :: long].mean(1))


class Filter(nn.Module):
    """Order in time is built in: every place back in time has its own weight, learned for each chart. What a number did over the 64 steps is then
    one weighted sum, and need not be found by attention. The five charts meet in the last layers, and in every step, which shows them all."""

    def __init__(self, how, answers=len(HORIZONS)):
        super().__init__()
        self.how, w, charts = how, how.width, len(joined.FRAMES)
        self.read = Read(how)
        self.time = nn.ParameterList(nn.Parameter(torch.randn(charts, LENGTH, LENGTH) * 0.1 / math.sqrt(LENGTH)) for _ in range(how.layers))
        self.norm = nn.ModuleList(nn.LayerNorm(w) for _ in range(how.layers))
        self.each = nn.ModuleList(nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.GELU(), nn.Dropout(how.dropout), nn.Linear(2 * w, w)) for _ in range(how.layers))
        self.drop = nn.Dropout(how.dropout)
        self.meet = nn.Sequential(nn.LayerNorm(charts * w), nn.Linear(charts * w, 2 * w), nn.GELU(), nn.Dropout(how.dropout))
        self.out = nn.Sequential(nn.LayerNorm(2 * w), nn.Linear(2 * w, answers))
        nn.init.zeros_(self.out[1].weight), nn.init.zeros_(self.out[1].bias)

    def forward(self, steps):
        z = self.read(steps)
        for time_, norm, each in zip(self.time, self.norm, self.each):
            z = z + self.drop(torch.einsum("bjtw,jst->bjsw", norm(z), time_))
            z = z + self.drop(each(z))
        return self.out(self.meet(z[:, :, -1].flatten(1)))


class Together(nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, steps):
        return torch.stack([n(steps) for n in self.nets]).mean(0)


def fresh(how, answers=len(HORIZONS)):
    model.need(how.body != "FILTER" or how.steps == LENGTH - 1, "FILTER_NEEDS_ALL_STEPS")
    return (Filter if how.body == "FILTER" else Joined)(how, answers)


def answers(bars, atr):
    """The move to every horizon in units, clipped, and NaN where it is not known."""
    size = [close_model.outcome(bars, atr, n).size / math.sqrt(n / 12) for n in HORIZONS.values()]
    return np.stack(size, 1).clip(-MOST, MOST).astype(np.float32)


@torch.no_grad()
def forecast(net, market, rows, change=None):
    """Half the difference between the market as it is and upside down. `change` may spoil the input, to see what is missed."""
    net.eval()
    out = []
    for t in torch.as_tensor(rows, device=market.device).split(2048 if market.device.type == "cuda" else 256):
        with half(market.device):
            both = [net((change or (lambda v: v))(market.view(t, torch.full_like(t, way)))).float() for way in (0, 1)]
        out.append((both[0] - both[1]) / 2)
    p = torch.cat(out).cpu().numpy()
    model.need(np.isfinite(p).all(), "FINITE_NETWORK")
    return p


def blurred(v, how, order):
    """Harder to recognise, so that a week cannot be remembered by its numbers. The age and the chart stay as they are."""
    if how.noise:
        lasting, fresh = (torch.randn(shape, generator=order, device=v.device) for shape in ((len(v), 1, 1, CONTENT), (*v.shape[:3], CONTENT)))
        v = torch.cat([v[..., :CONTENT] + how.noise * math.sqrt(0.5) * (lasting + fresh), v[..., CONTENT:]], -1)
    if how.columns:
        kept = torch.rand((len(v), 1, 1, CONTENT), generator=order, device=v.device) >= how.columns
        v = torch.cat([v[..., :CONTENT] * kept, v[..., CONTENT:]], -1)
    return v


def teach(market, y, fit, seed, how, passes, score):
    """Learns `how.members` networks. Returns the mean forecasts for `score` after each of `passes`, the networks together, the unit of each answer and a log."""
    parts = [teach_one(market, y, fit, 100 * seed + m, how, passes, score) for m in range(how.members)]
    return {n: np.mean([p[0][n] for p in parts], 0) for n in parts[0][0]}, Together([p[1] for p in parts]), *parts[0][2:]


def teach_one(market, y, fit, seed, how, passes, score):
    """Learns on `fit` for `passes[-1]` passes. Returns the forecasts for `score` after each of `passes`, and the last network. The one used is a slow average of the weights."""
    device = market.device
    torch.manual_seed(seed)
    net, kept = (fresh(how, y.shape[1]).to(device) for _ in range(2))
    kept.load_state_dict(net.state_dict())
    groups = [dict(params=[p for p in net.parameters() if (p.ndim > 1) == big], weight_decay=how.decay * big) for big in (True, False)]
    opt = torch.optim.AdamW(groups, lr=how.rate, fused=device.type == "cuda")
    unit = np.sqrt(np.nanmean(y[fit] ** 2, 0))
    truth = torch.from_numpy((y / unit).astype(np.float32)).to(device)
    rows, order, out, step, log = torch.as_tensor(fit, device=device), torch.Generator(device).manual_seed(seed), {}, 0, []
    rising = -(-len(rows[::3]) // BATCH)  # the rate rises through the first pass, so a pass means the same with three years as with fifteen
    for n in range(1, passes[-1] + 1):
        net.train()
        began, some = time.time(), rows[(n - 1) % 3 :: 3]
        lost = []
        for pick in torch.randperm(len(some), generator=order, device=device).split(BATCH):
            step += 1
            for group in opt.param_groups:
                group["lr"] = how.rate * min(1.0, step / rising)
            t = some[pick]
            flip = torch.randint(2, (len(t),), generator=order, device=device)
            backs = None if how.steps >= LENGTH - 1 else [torch.randperm(LENGTH - 1, generator=order, device=device)[: how.steps].sort(descending=True).values + 1 for _ in market.last]
            with half(device):
                guess = net(blurred(market.view(t, flip, backs), how, order))
            want = truth[t] * (1 - 2 * flip)[:, None]
            on = torch.isfinite(want)
            loss = (((guess.float() - torch.nan_to_num(want)) ** 2) * on).sum(0) / on.sum(0).clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(kept.parameters()), list(net.parameters()), 1 - min(AVERAGE, step / (step + 10)))
            lost.append(loss.detach())
        log.append(dict(done=n, loss=[round(float(v), 4) for v in torch.stack(lost).mean(0)], seconds=round(time.time() - began, 1)))
        model.need(np.isfinite(log[-1]["loss"]).all(), "FINITE_LOSS")
        if n in passes:
            out[n] = forecast(kept, market, score) * unit
    return out, kept, unit, log


def folds(bars, first, begin, end, months=12, before=3):
    """Learn on everything before, leave a gap, set limits on three months, leave a gap, forecast."""
    at = lambda day: int((bars.time < day).sum())  # noqa: E731
    begin, end = pd.Timestamp(begin, tz="UTC"), pd.Timestamp(end, tz="UTC")
    while begin < end:
        stop = min(begin + pd.DateOffset(months=months), end)
        limit = begin - pd.DateOffset(months=before)
        yield Fold(str(begin.date()), np.arange(first, at(limit) - GAP), np.arange(at(limit), at(begin) - GAP), np.arange(at(begin), at(stop)))
        begin = stop


def correlation(p, y):
    """Without the means: a forecast that only knows that gold rose scores nothing."""
    on = np.isfinite(y)
    return float(np.corrcoef(p[on], y[on])[0, 1])


PLANTED = ("TOGETHER", "ORDER", "VOLUME", "LEVEL", "CLOCK")


def planted(bars, y, rows, strength, shift=70000):
    """Answers we know, made from the real bars. The noise is the real moves of about a year before, so neighbours hang together as they do in truth.

    TOGETHER  the way of EMA50 on H4, when RSI on H1 points the other way
    ORDER     up when RSI on H1 was higher 17-32 closed bars ago than 33-56 bars ago. The newest picture tells little of it, so it must be read from the steps
    VOLUME    against the change of the newest hour, when more is traded than is usual at that time
    LEVEL     the way of a break of yesterday's high or low, for one hour after it
    CLOCK     the way of EMA20 on M15, between 08 and 12 in New York only
    Every part turns with the market, and none can be read from one number at one moment. Returns the five parts, their sum and the answers.
    """
    x, _, charts = joined.pictures(bars)
    v = {n: np.nan_to_num(x[:, joined.NAMES.index(n)]).astype(float) for n in ("rsi_h1", "ema50_h4", "volume_h1", "ema20_m15", "above_yesterday_high", "above_yesterday_low")}
    hour, day = charts[2], charts[4].k
    total = np.r_[0, np.cumsum(v["rsi_h1"][hour.last])]
    mean = lambda near, far: (total[np.maximum(hour.k - near + 1, 0)] - total[np.maximum(hour.k - far, 0)]) / (far - near + 1)  # noqa: E731
    order = np.sign(mean(17, 32) - mean(33, 56))
    fresh = lambda now: now & ~np.r_[np.zeros(12, bool), now[:-12]]  # noqa: E731
    lasted = np.r_[np.zeros(12, bool), day[12:] == day[:-12]]  # yesterday was the same day an hour ago
    change = np.r_[np.zeros(12), charts[0].close[12:] - charts[0].close[:-12]]
    clock = bars.time.dt.tz_convert("America/New_York").dt.hour.to_numpy()
    s = np.stack([np.where(v["rsi_h1"] * v["ema50_h4"] < 0, np.sign(v["ema50_h4"]), 0), order, np.where(v["volume_h1"] > 0, -np.sign(change), 0),
                  (fresh(v["above_yesterday_high"] > 0) * 1.0 - fresh(v["above_yesterday_low"] < 0)) * lasted, np.where((clock >= 8) & (clock < 12), np.sign(v["ema20_m15"]), 0)], 1)
    s = s / s[rows].std(0)
    s = np.c_[s, s.sum(1) / s[rows].sum(1).std()]
    noise = np.roll(y[:, 2:], shift, 0)
    noise = noise / np.nanstd(noise[rows], 0)
    return s, (noise * math.sqrt(1 - strength**2) + strength * s[:, -1:]).astype(np.float32)


SPOILED = ("BACKWARDS", "ONLY_NOW", *joined.GROUPS)


def spoiled(kind):
    """The same input with something taken away. The newest step of every chart, which is the present, always keeps its place."""
    if kind == "BACKWARDS":  # the closed steps of every chart in opposite order, each place keeping its age
        return lambda v: torch.cat([torch.cat([v[:, :, :-1, :CONTENT].flip(2), v[:, :, -1:, :CONTENT]], 2), v[..., CONTENT:]], -1)
    if kind == "ONLY_NOW":  # the closed steps are there, but show nothing but the usual
        return lambda v: torch.cat([torch.cat([torch.zeros_like(v[:, :, :-1, :CONTENT]), v[:, :, -1:, :CONTENT]], 2), v[..., CONTENT:]], -1)
    gone = torch.tensor([n.startswith(joined.GROUPS[kind]) for n in joined.NAMES] + [False] * (INPUTS - len(joined.NAMES)))
    return lambda v: v.masked_fill(gone.to(v.device), 0.0)


def ready(end, device):
    if end > "2026-07-01":
        raise SystemExit("SEALED_PRICES")
    bars = joined.without_weekends(data.load(end, "2010-01-01"))
    return bars, Market(bars, device), answers(bars, data.atr(bars))


def source():
    """Fingerprints of the code that decides the inputs, the answers, the learning, the trees and the verdict."""
    from gx1.audit import joined_network_report_v1 as report
    from gx1.features import level_tests_v1

    return checked.code(sys.modules[__name__], report, level_tests_v1, networks, joined, close_model, config, data, evaluate, labels, pipeline, model, second, tape, sealed, checked, gold, new_york, net_move)


def publish(out, name, content):
    with open(out / name, "x") as handle:
        handle.write(json.dumps(content, indent=1) + "\n")


STRENGTHS = (0.1, 0.05)  # correlation between the best possible forecast and the answer. The real one is thought to be about as weak as the last


def known(names, years, seed, out, device, strengths=STRENGTHS, passes=(1, 2, 3, 4, 6, 9)):
    """How much of the made-up truth of two years is found by learning on everything before them, for every way of learning in `names`."""
    began, code = time.time(), source()
    bars, market, y = ready(f"{years[1] + 1}-01-01", device)
    fold = next(folds(bars, market.first, f"{years[1] - 1}-01-01", f"{years[1] + 1}-01-01", months=24, before=0))
    some, told = fold.test[::5], {}
    for name in names:
        for strength in strengths:
            s, made = planted(bars, y, fold.fit, strength, 70000 + 1009 * seed)
            tell = lambda p: [round(correlation(p.mean(1), s[some, k]), 3) for k in (-1, *range(len(PLANTED)))]  # noqa: E731
            seen, net, _, log = teach(market, made, fold.fit, seed, TRIED[name], passes, some)
            np.savez(out / f"KNOWN_{name}_{strength}_{seed}.npz", rows=some, **{str(n): p for n, p in seen.items()})
            told[f"{name} {strength}"] = dict(after={n: tell(p) for n, p in seen.items()}, spoiled={k: tell(forecast(net, market, some, spoiled(k))) for k in SPOILED[:2]}, log=log)
            print("done", name, strength, {n: v for n, v in told[f"{name} {strength}"]["after"].items()}, told[f"{name} {strength}"]["spoiled"], "loss", log[-1]["loss"], "seconds", round(time.time() - began), flush=True)
    publish(out, "RUN.json", dict(plan=__doc__, columns=["all", *PLANTED], found=told, tried={n: asdict(TRIED[n]) for n in names}, years=years, learned=len(fold.fit), seed=seed, source=code, seconds=round(time.time() - began)))


def run(what, years, seed, out, device):
    """`what` is WALK, or KNOWN:names, and if wanted :strengths and :most passes."""
    torch.backends.cuda.matmul.allow_tf32 = True
    kind, *more = what.split(":")
    if kind == "KNOWN":
        strengths = [float(v) for v in more[1].split(",")] if len(more) > 1 else STRENGTHS
        return known(more[0].split(","), years, seed, out, device, strengths, [n for n in (1, 2, 3, 4, 6, 9, 14, 20, 30) if n <= int((more + [9])[2 if len(more) > 2 else -1])])
    model.need(what == "WALK" and CHOSEN is not None and years[0] >= 2016, "NOT_CHOSEN")
    began, code, (name, passes) = time.time(), source(), CHOSEN
    bars, market, y = ready("2026-07-01", device)
    print("loaded", len(bars), "bars, first", market.first, "seconds", round(time.time() - began), flush=True)
    for fold in folds(bars, market.first, f"{years[0]}-01-01", min(f"{years[1] + 1}-01-01", "2026-07-01")):
        seen, net, unit, log = teach(market, y, fold.fit, seed, TRIED[name], (passes,), np.r_[fold.before, fold.test])
        some = fold.test[::4]
        missed = {k: forecast(net, market, some, spoiled(k)) * unit for k in SPOILED}
        np.savez(out / f"FOLD_{fold.name}_{seed}.npz", before=fold.before, test=fold.test, p=seen[passes], some=some, **missed)
        torch.save(dict(weights={k: v.cpu() for k, v in net.state_dict().items()}, unit=unit.tolist()), out / f"WEIGHTS_{fold.name}_{seed}.pt")
        print("done", fold.name, "learned", len(fold.fit), "loss", log[-1]["loss"], "seconds", round(time.time() - began), flush=True)
    model.need(code == source(), "CODE_CHANGED_WHILE_LEARNING")
    publish(out, "RUN.json", dict(plan=__doc__, kind=kind, seed=seed, chosen=CHOSEN, how=asdict(TRIED[name]), years=years, source=code, weights=sum(p.numel() for p in net.parameters()),
                                  seconds=round(time.time() - began), peak_mib=torch.cuda.max_memory_reserved() >> 20))
