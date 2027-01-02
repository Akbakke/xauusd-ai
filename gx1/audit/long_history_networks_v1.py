"""Transformer and TS2Vec trained on the 2010-2026H1 M5 history for several epochs, yearly walk-forward.

PLAN, fixed before any score was read:
- Same target, tape, rows, purge, confidence limits and hit rules as run_selective_direction_v1.
- Input: 64 past steps on each of M5, M15, H1, H4 and D1, ending at the issue bar, plus the same 61 features.
- TRANSFORMER: for each forecast year a fresh network learns the first side on every decided row
  since 2010 and is scored after 1, 2, 3, 5, 8 and 12 epochs. The epoch count used in a year is
  the one with the best AUC over earlier forecast years. Two seeds are averaged.
- TS2VEC: self-supervised on 2010-2014 inputs, then continued each year on inputs up to the year
  before. Never sees labels. Ridge readout as in long_history_banks_v1, but one readout per UTC
  session, because a linear readout without a clock cannot learn that trend matters mostly at night.
  UNTRAINED is the same encoder without training and the same readout.
- Success as in long_history_banks_v1: better hit rate than TREES in the surest 10 percent with a
  paired week-block interval above zero, and no period below TREES.
- 2025-2026H1 is reused DEV. No TEST, M1, external data, orders or economics.
"""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gx1.audit import long_history_banks_v1 as banks
from gx1.audit.long_history_report_v1 import SESSIONS, session
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

STEPS, LENGTH, CHANNELS, PATCH = banks.STEPS, 64, 5, 4
EPOCHS = (1, 2, 3, 5, 8, 12)
SEEDS = (1, 2)
FIRST = banks.FIRST
WIDTH, LAYERS, HEADS, DROPOUT = 128, 4, 4, 0.1
BATCH, RATE, DECAY, WARMUP, AVERAGE = 1024, 3e-4, 0.05, 300, 0.999
TS_FIRST_STEPS, TS_YEAR_STEPS, TS_BATCH = 6000, 1500, 256


class Market:
    """Every channel at bar t uses bars up to t only. Windows are gathered by index on the device."""

    def __init__(self, bars, device, fit_end):
        import pandas as pd

        lc, vol = banks.inputs(bars)
        high, low = (np.log(bars[k].to_numpy(float)) for k in ("high", "low"))
        volume = pd.Series(np.log1p(bars.volume.to_numpy(float)))
        self.level = torch.from_numpy(lc).to(device)
        self.vol = torch.from_numpy(np.nan_to_num(vol, nan=1.0).astype(np.float32)).to(device)
        rows = []
        for m in STEPS:
            unit = vol * np.sqrt(m)
            top, floor = pd.Series(high).rolling(m).max().to_numpy(), pd.Series(low).rolling(m).min().to_numpy()
            change = np.r_[np.full(m, np.nan), lc[m:] - lc[:-m]]
            span = top - floor
            place = np.divide(2 * lc - top - floor, span, out=np.zeros_like(span), where=span > 0)
            amount = volume.rolling(m).mean()
            amount = (amount - amount.rolling(5520).mean()) / amount.rolling(5520).std()
            rows.append(np.stack([change / unit, span / unit, place, amount.to_numpy()], 1))
        x = np.nan_to_num(np.stack(rows), nan=0.0, posinf=0.0, neginf=0.0).clip(-10, 10).astype(np.float32)
        self.x = torch.from_numpy(x).to(device)
        f = model.features(bars).to_numpy()
        early = f[FIRST:fit_end]
        mid, spread = np.nanmedian(early, 0), np.nanpercentile(early, 75, 0) - np.nanpercentile(early, 25, 0)
        f = np.nan_to_num((f - mid) / np.where(spread > 0, spread, 1)).clip(-5, 5).astype(np.float32)
        self.f = torch.from_numpy(f).to(device)
        self.back = torch.arange(LENGTH - 1, -1, -1, device=device)

    def window(self, t, j):
        """(batch, LENGTH, CHANNELS) for timeframe j, oldest first, last entry is bar t."""
        at = t[:, None] - self.back * STEPS[j]
        level = (self.level[at] - self.level[t][:, None]).float() / (self.vol[t][:, None] * math.sqrt(STEPS[j]))
        return torch.cat([level.clamp(-30, 30)[..., None] / 4, self.x[j][at]], -1)


def half(device):
    return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")


class Transformer(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.patch = nn.ModuleList(nn.Linear(PATCH * CHANNELS, WIDTH) for _ in STEPS)
        count = LENGTH // PATCH
        self.place = nn.Parameter(torch.randn(1, len(STEPS) * count + 2, WIDTH) * 0.02)
        self.start = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.known = nn.Sequential(nn.Linear(features, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        layer = nn.TransformerEncoderLayer(WIDTH, HEADS, 4 * WIDTH, DROPOUT, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1))

    def forward(self, windows, f):
        n = len(f)
        parts = [p(w.reshape(n, -1, PATCH * CHANNELS)) for p, w in zip(self.patch, windows)]
        z = torch.cat([self.start.expand(n, -1, -1), self.known(f)[:, None], *parts], 1) + self.place
        return self.out(self.body(z)[:, 0])[:, 0]


def predict(net, market, rows):
    net.eval()
    out = []
    with torch.no_grad(), half(market.level.device):
        for t in torch.as_tensor(rows, device=market.level.device).split(4096):
            out.append(net([market.window(t, j) for j in range(len(STEPS))], market.f[t]).float())
    return torch.sigmoid(torch.cat(out)).cpu().numpy().astype(np.float64)


def fit_transformer(market, side, fit, score, seed, epochs=EPOCHS):
    """Forecasts for score rows after each epoch mark, from a running average of the weights."""
    device = market.level.device
    torch.manual_seed(seed)
    net, kept = (Transformer(market.f.shape[1]).to(device) for _ in range(2))
    kept.load_state_dict(net.state_dict())
    slow = [p for p in net.parameters() if p.ndim > 1]
    fast = [p for p in net.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=slow, weight_decay=DECAY), dict(params=fast, weight_decay=0.0)], lr=RATE)
    rows, up = torch.as_tensor(fit, device=device), torch.as_tensor((side[fit] > 0).astype(np.float32), device=device)
    order, step, out = torch.Generator(device).manual_seed(seed), 0, {}
    for epoch in range(1, max(epochs) + 1):
        net.train()
        for pick in torch.randperm(len(rows), generator=order, device=device).split(BATCH):
            step += 1
            for group in opt.param_groups:
                group["lr"] = RATE * min(1.0, step / WARMUP)
            t = rows[pick]
            with half(device):
                logit = net([market.window(t, j) for j in range(len(STEPS))], market.f[t])
            loss = F.binary_cross_entropy_with_logits(logit.float(), up[pick])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                keep = min(AVERAGE, step / (step + 10))
                torch._foreach_lerp_(list(kept.parameters()), list(net.parameters()), 1 - keep)
        if epoch in epochs:
            out[epoch] = predict(kept, market, score)
            model.need(np.isfinite(out[epoch]).all(), "FINITE_NETWORK")
    return out


class Encoder(nn.Module):
    """TS2Vec: linear input, latent masking, six dilated residual blocks. One network for all timeframes."""

    def __init__(self, hidden=64, width=128, depth=6, channels=None, dropout=0.0):
        super().__init__()
        self.first, self.frame = nn.Linear(channels or CHANNELS, hidden), nn.Embedding(len(STEPS), hidden)
        self.blocks = nn.ModuleList(nn.Sequential(nn.GELU(), nn.Conv1d(hidden, hidden, 3, dilation=2**i, padding=2**i),
                                                  nn.GELU(), nn.Conv1d(hidden, hidden, 3, dilation=2**i, padding=2**i))
                                    for i in range(depth))
        self.last, self.forget = nn.Conv1d(hidden, width, 1), nn.Dropout(dropout)

    def forward(self, x, j, mask=None):
        z = self.first(x)
        if mask is not None:
            z = z * mask
        z = (z + self.frame.weight[j]).transpose(1, 2)
        for block in self.blocks:
            z = z + block(z)
        return self.forget(self.last(z).transpose(1, 2))


def contrast(a, b):
    """Each position must recognise its other view among all other entries of the first axis pair."""
    n = a.shape[1]
    v = torch.cat([a, b], 1)
    logits = v @ v.transpose(1, 2)
    at = torch.arange(2 * n, device=v.device)
    logits = logits.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=v.device), -torch.inf)
    return F.cross_entropy(logits.flatten(0, 1), ((at + n) % (2 * n)).repeat(len(v)))


def hierarchy(a, b):
    total, levels = 0.0, 0
    while True:
        total, levels = total + 0.5 * contrast(a.transpose(0, 1), b.transpose(0, 1)), levels + 1
        if a.shape[1] == 1:
            return total / levels
        total = total + 0.5 * contrast(a, b)
        a, b = (F.max_pool1d(v.transpose(1, 2), 2).transpose(1, 2) for v in (a, b))


def continue_ts2vec(net, opt, market, last_row, steps, seed):
    """Unlabelled inputs only, all strictly before the purge in front of the forecast year."""
    device, gen = market.level.device, torch.Generator().manual_seed(seed)
    net.train()
    losses = []
    for step in range(steps):
        t = torch.randint(FIRST, last_row, (TS_BATCH,), generator=gen).to(device)
        x = market.window(t, step % len(STEPS))
        size = int(torch.randint(8, LENGTH + 1, (), generator=gen))
        left = int(torch.randint(0, LENGTH - size + 1, (), generator=gen))
        a0 = int(torch.randint(0, left + 1, (), generator=gen))
        b1 = int(torch.randint(left + size, LENGTH + 1, (), generator=gen))
        masks = [torch.rand(len(t), k, 1, device=device) < 0.5 for k in (left + size - a0, b1 - left)]
        with half(device):
            a = net(x[:, a0 : left + size], step % len(STEPS), masks[0])[:, -size:]
            b = net(x[:, left:b1], step % len(STEPS), masks[1])[:, :size]
        loss = hierarchy(a.float(), b.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        losses.append(loss.detach())
    return [round(float(torch.stack(part).mean()), 4) for part in (losses[: steps // 10], losses[-(steps // 10) :])]


@torch.no_grad()
def embed(net, market, rows):
    net.eval()
    for t in torch.as_tensor(rows, device=market.level.device).split(4096):
        parts = []
        with half(market.level.device):
            for j in range(len(STEPS)):
                z = net(market.window(t, j), j)
                parts += [z[:, -1], z.amax(1)]
        yield torch.cat(parts, 1).float()


@torch.no_grad()
def readout(net, market, side, fits, score):
    """Ridge on frozen vectors, solved from exact second moments. Windows are averaged as in the tree model."""
    out = {k: 0.0 for k in banks.STRENGTH}
    for fit in fits:
        n, at, y = len(fit), 0, torch.as_tensor(side[fit].astype(np.float64), device=market.level.device)
        sx = sxy = sxx = 0.0
        for z in embed(net, market, fit):
            z = z.double()
            sx, sxy, sxx, at = sx + z.sum(0), sxy + z.T @ y[at : at + len(z)], sxx + z.T @ z, at + len(z)
        mean = sx / n
        cov = sxx / n - torch.outer(mean, mean)
        sd = cov.diagonal().clamp(min=0).sqrt()
        inv = torch.where(sd > 1e-6, 1 / sd.clamp(min=1e-6), 0.0)
        cov, c = cov * inv[:, None] * inv, (sxy / n - mean * y.mean()) * inv
        beta = {k: torch.linalg.solve(cov + k * torch.eye(len(cov), device=cov.device, dtype=cov.dtype), c) * inv
                for k in banks.STRENGTH}
        parts = {k: [] for k in beta}
        for z in embed(net, market, score):
            for k, b in beta.items():
                parts[k].append((z.double() - mean) @ b)
        for k in beta:
            out[k] = out[k] + (0.5 + 0.5 * (torch.cat(parts[k]) + y.mean())).cpu().numpy() / len(fits)
    return out


def new_encoder(device):
    torch.manual_seed(banks.SEED)
    net = Encoder().to(device)
    return net, torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)


def session_readout(net, market, side, part, fits, score):
    """One ridge readout per session, put back in the order of the score rows."""
    out = {k: np.full(len(score), np.nan) for k in banks.STRENGTH}
    for i in range(len(SESSIONS)):
        here = part[score] == i
        for k, p in readout(net, market, side, [f[part[f] == i] for f in fits], score[here]).items():
            out[k][here] = p
    model.need(all(np.isfinite(p).all() for p in out.values()), "FINITE_READOUT")
    return out


class BothWays(Market):
    """Market with the 61 fields of version 2, and the same moments with the market upside down."""

    SIGN = (-1.0, -1.0, 1.0, -1.0, 1.0)  # level, change, range, place in range, volume

    def __init__(self, bars, device, fit_end):
        from gx1.models import native_m5_selective_direction_v2 as second

        super().__init__(bars, device, fit_end)
        x = second.features(bars)
        early = x.to_numpy()[FIRST:fit_end]
        mid, spread = np.nanmedian(early, 0), np.nanpercentile(early, 75, 0) - np.nanpercentile(early, 25, 0)
        self.f, self.g = (torch.from_numpy(np.nan_to_num((v - mid) / np.where(spread > 0, spread, 1)).clip(-5, 5).astype(np.float32)).to(device)
                          for v in (x.to_numpy(), second.turned(x).to_numpy()))
        self.sign = torch.tensor(self.SIGN, device=device)

    def view(self, t, flip):
        """Windows and fields, turned upside down where `flip` is true."""
        turn = torch.where(flip[:, None, None], self.sign, 1.0)
        return [self.window(t, j) * turn for j in range(len(STEPS))], torch.where(flip[:, None], self.g[t], self.f[t])


def chart_number(bars, m):
    """Which chart bar each M5 bar belongs to. M15 and H1 follow the clock, H4 and D1 start at 17:00 in New York as on a gold chart."""
    if m <= 12:
        key = model.clock(bars) // (m * model.BAR_NS)
    else:
        local = bars.time.dt.tz_convert("America/New_York").dt.tz_localize(None).astype("datetime64[ns]").astype("int64").to_numpy()
        key = (local + 7 * 12 * model.BAR_NS) // (m // 48 * 48 * model.BAR_NS if m == 48 else 288 * model.BAR_NS)
    return np.r_[0, np.cumsum(np.diff(key) != 0)]


class ChartBars(BothWays):
    """The bars a trader sees: closed M5, M15, H1, H4 and D1 bars, and last the bar being formed, up to the issue moment.

    Channels as in Market, and how much of the bar is done.
    """

    SIGN = (*BothWays.SIGN, 1.0)

    def __init__(self, bars, device, fit_end, length):
        import pandas as pd

        super().__init__(bars, device, fit_end)
        lc, vol = banks.inputs(bars)
        high, low = (np.log(bars[k].to_numpy(float)) for k in ("high", "low"))
        volume = pd.Series(np.log1p(bars.volume.to_numpy(float)))
        usual, swing = volume.rolling(5520).mean().to_numpy(), volume.rolling(5520).std().to_numpy()
        self.x, self.closed, self.now, self.number = None, [], [], []
        for m in STEPS:
            k = chart_number(bars, m)
            g, last = pd.DataFrame(dict(h=high, l=low, v=volume)).groupby(k), np.flatnonzero(np.r_[np.diff(k) > 0, True])
            top, floor, rows = g.h.cummax().to_numpy(), g.l.cummin().to_numpy(), g.cumcount().to_numpy() + 1
            before = np.r_[np.nan, lc[last]][k]  # close of the chart bar before
            unit, span = vol * np.sqrt(m), top - floor
            place = np.divide(2 * lc - top - floor, span, out=np.zeros_like(span), where=span > 0)
            amount = (g.v.cumsum().to_numpy() / rows - usual) / swing
            x = np.stack([(lc - before) / unit, span / unit, place, amount], 1)
            x = np.c_[np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).clip(-10, 10), np.minimum(rows / m, 1)].astype(np.float32)
            done = x[last].copy()
            done[:, 4] = 1
            self.closed.append((torch.from_numpy(lc[last]).to(device), torch.from_numpy(done).to(device)))
            self.now.append(torch.from_numpy(x).to(device))
            self.number.append(torch.from_numpy(k).to(device))
        self.back = torch.arange(length - 1, 0, -1, device=device)

    def window(self, t, j):
        """(batch, length, 6) for timeframe j, oldest first. The last bar is the one being formed at bar t."""
        at = self.number[j][t][:, None] - self.back
        level, x = self.closed[j]
        level = (level[at] - self.level[t][:, None]).float() / (self.vol[t][:, None] * math.sqrt(STEPS[j]))
        level = torch.cat([level, torch.zeros_like(level[:, :1])], 1)
        return torch.cat([level.clamp(-30, 30)[..., None] / 4, torch.cat([x[at], self.now[j][t][:, None]], 1)], -1)


class TwoAnswers(nn.Module):
    """The same kind of transformer in a chosen size, with one answer for one hour and one for four hours."""

    def __init__(self, features, how):
        super().__init__()
        width, layers, heads, dropout = how.get("width", WIDTH), how.get("layers", LAYERS), how.get("heads", HEADS), how["dropout"]
        self.wide = PATCH * (CHANNELS + (how.get("chart") is not None))
        self.patch = nn.ModuleList(nn.Linear(self.wide, width) for _ in STEPS)
        self.place = nn.Parameter(torch.randn(1, len(STEPS) * ((how.get("chart") or LENGTH) // PATCH) + 2, width) * 0.02)
        self.start = nn.Parameter(torch.zeros(1, 1, width))
        self.known = nn.Sequential(nn.Linear(features, width), nn.GELU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    def forward(self, windows, f):
        n = len(f)
        parts = [p(w.reshape(n, -1, self.wide)) for p, w in zip(self.patch, windows)]
        z = torch.cat([self.start.expand(n, -1, -1), self.known(f)[:, None], *parts], 1) + self.place
        return self.out(self.body(z)[:, 0])


class DeepAnswers(nn.Module):
    """TS2Vec reads every bar of the five charts, a transformer puts the charts together. Everything is taught together."""

    def __init__(self, features, how):
        super().__init__()
        width, out = WIDTH, how["encoder"]["width"]
        self.encoder = Encoder(**how["encoder"], channels=CHANNELS + 1)
        self.join = nn.Linear(2 * out, width)
        self.place = nn.Parameter(torch.randn(1, len(STEPS) * (how["chart"] // PATCH) + 2, width) * 0.02)
        self.start = nn.Parameter(torch.zeros(1, 1, width))
        self.known = nn.Sequential(nn.Linear(features, width), nn.GELU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(width, HEADS, 4 * width, how["dropout"], "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, how["layers"], enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    def forward(self, windows, f):
        parts = []
        for j, w in enumerate(windows):  # the last and the strongest answer of every four bars
            z = self.encoder(w, j).unflatten(1, (-1, PATCH))
            parts.append(self.join(torch.cat([z[:, :, -1], z.amax(2)], -1)))
        z = torch.cat([self.start.expand(len(f), -1, -1), self.known(f)[:, None], *parts], 1) + self.place
        return self.out(self.body(z)[:, 0])


def network(features, how):
    return (DeepAnswers if "encoder" in how else TwoAnswers)(features, how)


# ASKED is the earlier transformer. CALM also learns the market upside down, with more dropout and slower steps. LARGE is CALM in a
# network with about seventeen times as many weights. All see 64 chart bars per timeframe, the choice of window_comparison_v1.
TEN_YEARS = dict(ASKED=dict(chart=64, dropout=0.1, rate=3e-4, decay=0.05, flip=False), CALM=dict(chart=64, dropout=0.3, rate=1e-4, decay=0.2, flip=True),
                 LARGE=dict(chart=64, dropout=0.3, rate=1e-4, decay=0.2, flip=True, width=384, layers=8, heads=6, part=256))
# Which bars and how many, compared before the ten-year run and judged on 2024-2025 only. `chart` is the number of chart bars per
# timeframe, ROLLING_64 the earlier input. Everything else is CALM.
WINDOW_SPLIT = ("2015-01-01", "2024-01-01", "2026-01-01")
WINDOWS = dict(ROLLING_64=dict(chart=None), CHART_32=dict(chart=32), CHART_64=dict(chart=64), CHART_128=dict(chart=128, part=512), CHART_256=dict(chart=256, part=256))
WINDOWS = {k: {**TEN_YEARS["CALM"], **v} for k, v in WINDOWS.items()}
# TS2Vec on the winning chart bars, on the same rows and years as WINDOWS. TS_DEEP begins from an encoder taught for DEEP_PASSES
# passes on bars without answers, TS_PLAIN is the same network without that. The encoder learns direction too, at a third of the rate.
DEEP = {k: dict(chart=64, dropout=0.3, rate=1e-4, decay=0.2, flip=True, layers=4, part=512, slow_encoder=1 / 3 if k == "TS_DEEP" else 1.0,
                encoder=dict(hidden=128, width=320, depth=7, dropout=0.1)) for k in ("TS_DEEP", "TS_PLAIN")}
DEEP_PASSES, DEEP_BATCH, DEEP_RATE = 30, 256, 1e-3
WINDOW_EPOCHS, WINDOW_PATIENCE = 15, 3
TEN_EPOCHS, PATIENCE = 30, 5
JOB_SECONDS = 3300  # the guard ends a job after one hour
TEN_SPLIT = ("2015-01-01", "2026-01-01", "2026-04-01")  # training, validation and test begin


def bars_seen(bars, device, fit_end, how):
    return ChartBars(bars, device, fit_end, how["chart"]) if how.get("chart") else BothWays(bars, device, fit_end)


def ten_split(bars, split=TEN_SPLIT):
    """Rows for training 2015-2025, validation January-March 2026 and test April-June 2026, one purge apart."""
    start, valid, test = (int((bars.time < day).sum()) for day in split)
    return np.arange(max(start, FIRST), valid - model.PURGE_BARS), np.arange(valid, test - model.PURGE_BARS), np.arange(test, len(bars))


def two_sides(bars):
    from gx1.audit import longer_horizon_study_v1 as horizons

    return np.stack([horizons.first_reach(bars, *horizons.HORIZONS[h])[0] for h in ("ONE_HOUR", "FOUR_HOURS")], 1)


@torch.no_grad()
def chances(net, market, rows, flip):
    """Chance of up per row and horizon. With `flip` the mean of both ways of seeing the market."""
    net.eval()
    out = []
    with half(market.level.device):
        for t in torch.as_tensor(rows, device=market.level.device).split(4096 if market.level.device.type == "cuda" else 512):
            no = torch.zeros(len(t), dtype=torch.bool, device=t.device)
            p = torch.sigmoid(net(*market.view(t, no)).float())
            out.append((p + 1 - torch.sigmoid(net(*market.view(t, ~no)).float())) / 2 if flip else p)
    return torch.cat(out).cpu().numpy().astype(np.float64)


def judged(p, sides):
    """Mean log loss over the two horizons on decided rows, and the ranking score of each."""
    loss, rank = [], []
    for j in range(2):
        on = sides[:, j] != 0
        q, up = p[on, j].clip(1e-6, 1 - 1e-6), sides[on, j] > 0
        loss.append(float(-np.where(up, np.log(q), np.log(1 - q)).mean()))
        rank.append(round(banks.auc(q, up), 4))
    return float(np.mean(loss)), rank


def teach_encoder(market, rows, seed, how, passes=DEEP_PASSES, saved=None, until=None):
    """TS2Vec on chart bars without any answer. One pass is as many draws as there are rows, on each of the five charts, half of them upside down.

    Two overlapping cuts of the same window with different bars hidden must be described alike, and unlike other windows and moments.
    Stops at `until` like fit_ten_years. Returns the slow average of the weights and the log.
    """
    device = market.level.device
    torch.manual_seed(seed)
    net, kept = (Encoder(**how["encoder"], channels=CHANNELS + 1).to(device) for _ in range(2))
    kept.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=DEEP_RATE, weight_decay=0.01)
    rows, order, near, log = torch.as_tensor(rows, device=device), torch.Generator(device).manual_seed(seed), torch.Generator().manual_seed(seed), []
    steps, length, step = max(len(rows) // DEEP_BATCH, 1) * len(STEPS), how["chart"], 0
    if saved is not None:
        net.load_state_dict(saved["net"]), kept.load_state_dict(saved["kept"]), opt.load_state_dict(saved["opt"])
        order.set_state(saved["order"]), near.set_state(saved["near"]), torch.set_rng_state(saved["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda"], device)
        step, log = saved["step"], saved["log"]
    for epoch in range(len(log) + 1, passes + 1):
        if until is not None and log and time.time() + 1.1 * max(x["seconds"] for x in log) > until:
            return dict(net=net.state_dict(), kept=kept.state_dict(), opt=opt.state_dict(), order=order.get_state(), near=near.get_state(), rng=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.zeros(1), step=step, log=log)
        net.train()
        lost, began = [], time.time()
        for i in range(steps):
            j, step = i % len(STEPS), step + 1
            for group in opt.param_groups:
                group["lr"] = DEEP_RATE * min(1.0, step / WARMUP) * (0.05 + 0.95 * (1 + math.cos(math.pi * step / (steps * passes))) / 2)
            t = rows[torch.randint(len(rows), (DEEP_BATCH,), generator=order, device=device)]
            turn = torch.where(torch.rand(len(t), generator=order, device=device) < 0.5, 1.0, 0.0)[:, None, None]
            x = market.window(t, j)
            x = x * (turn * market.sign + 1 - turn)
            size = int(torch.randint(8, length + 1, (), generator=near))
            left = int(torch.randint(0, length - size + 1, (), generator=near))
            a0, b1 = int(torch.randint(0, left + 1, (), generator=near)), int(torch.randint(left + size, length + 1, (), generator=near))
            masks = [torch.rand(len(t), k, 1, device=device) < 0.5 for k in (left + size - a0, b1 - left)]
            with half(device):
                a, b = net(x[:, a0 : left + size], j, masks[0])[:, -size:], net(x[:, left:b1], j, masks[1])[:, :size]
            loss = hierarchy(a.float(), b.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(kept.parameters()), list(net.parameters()), 1 - min(AVERAGE, step / (step + 10)))
            lost.append(loss.detach())
        log.append(dict(epoch=epoch, loss=round(float(torch.stack(lost).mean()), 4), directions=directions(kept, market, rows), seconds=round(time.time() - began, 1)))
        model.need(np.isfinite(log[-1]["loss"]), "FINITE_ENCODER")
        print("done", log[-1], flush=True)
    return {k: v.detach().cpu().clone() for k, v in kept.state_dict().items()}, log


@torch.no_grad()
def directions(net, market, rows):
    """How many independent directions the last vector uses on each chart. Near one means the encoder has collapsed."""
    net.eval()
    out, t = [], rows[:: max(len(rows) // 2048, 1)]
    for j in range(len(STEPS)):
        v = torch.linalg.svdvals((z := net(market.window(t, j), j)[:, -1].float()) - z.mean(0)) ** 2
        out.append(round(float(v.sum() ** 2 / (v**2).sum()), 1))
    return out


def fit_ten_years(market, sides, fit, valid, seed, variant, epochs=TEN_EPOCHS, patience=PATIENCE, saved=None, until=None, encoder=None):
    """Up to `epochs` passes. Stops when validation loss has not improved for `patience` passes and keeps the best.

    When the next pass would not end before `until`, everything needed to go on is returned instead, and given back as `saved`.
    """
    device, how = market.level.device, {**TEN_YEARS, **WINDOWS, **DEEP}[variant]
    torch.manual_seed(seed)
    net, kept = (network(market.f.shape[1], how).to(device) for _ in range(2))
    if encoder is not None:
        net.encoder.load_state_dict(encoder)
    kept.load_state_dict(net.state_dict())
    groups = [dict(params=[p for k, p in net.named_parameters() if (p.ndim > 1) == big and k.startswith("encoder.") == inside], weight_decay=how["decay"] * big, scale=how.get("slow_encoder", 1.0) if inside else 1.0)
              for inside in (False, True) for big in (True, False)]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=how["rate"])
    fit = fit[(sides[fit] != 0).any(1)]
    rows, side = torch.as_tensor(fit, device=device), torch.as_tensor(sides[fit].astype(np.float32), device=device)
    order, step, log, best, state = torch.Generator(device).manual_seed(seed), 0, [], (np.inf, 0), None
    if saved is not None:
        net.load_state_dict(saved["net"]), kept.load_state_dict(saved["kept"]), opt.load_state_dict(saved["opt"])
        order.set_state(saved["order"]), torch.set_rng_state(saved["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda"], device)
        step, log, best, state = saved["step"], saved["log"], tuple(saved["best"]), (saved["weights"], saved["p"].numpy())
    for epoch in range(len(log) + 1, epochs + 1):
        if until is not None and log and time.time() + 1.1 * max(x["seconds"] for x in log) > until:
            return dict(net=net.state_dict(), kept=kept.state_dict(), opt=opt.state_dict(), order=order.get_state(), rng=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.zeros(1), step=step, log=log, best=list(best), weights=state[0], p=torch.from_numpy(state[1]))
        net.train()
        total, began = [], time.time()
        for pick in torch.randperm(len(rows), generator=order, device=device).split(BATCH):
            step += 1
            for group in opt.param_groups:
                group["lr"] = how["rate"] * min(1.0, step / WARMUP) * group["scale"]
            flip = torch.rand(len(pick), generator=order, device=device) < (0.5 if how["flip"] else 0.0)
            truth = side[pick] * torch.where(flip, -1.0, 1.0)[:, None]
            on = (truth != 0).float()
            share = on / on.sum(0).clamp(min=1) / 2
            opt.zero_grad(set_to_none=True)
            for part in torch.arange(len(pick), device=device).split(how.get("part", BATCH)):  # same step, less memory
                with half(device):
                    logit = net(*market.view(rows[pick[part]], flip[part]))
                loss = (F.binary_cross_entropy_with_logits(logit.float(), (truth[part] > 0).float(), reduction="none") * share[part]).sum()
                loss.backward()
                total.append(loss.detach())
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                keep = min(AVERAGE, step / (step + 10))
                torch._foreach_lerp_(list(kept.parameters()), list(net.parameters()), 1 - keep)
        p = chances(kept, market, valid, how["flip"])
        model.need(np.isfinite(p).all(), "FINITE_NETWORK")
        lost, rank = judged(p, sides[valid])
        log.append(dict(epoch=epoch, train_loss=round(float(torch.stack(total).sum()) / -(-len(rows) // BATCH), 4), valid_loss=round(lost, 5), valid_auc=rank, seconds=round(time.time() - began, 1)))
        print("done", log[-1], flush=True)
        if lost < best[0]:
            best, state = (lost, epoch), ({k: v.detach().cpu().clone() for k, v in kept.state_dict().items()}, p)
        elif epoch - best[1] >= patience:
            break
    return state[0], state[1], best[1], log


def ten_years(a, device, began):
    """The user's order of 27 December 2026: ten years, up to 30 passes with early stopping, nothing but gold's own prices."""
    windows = a.kind != "ten_years"  # comparisons on 2024-2025, which never see 2026
    how, passes = {**TEN_YEARS, **WINDOWS, **DEEP}[a.variant], (WINDOW_EPOCHS, WINDOW_PATIENCE) if windows else (TEN_EPOCHS, PATIENCE)
    bars = run.load_tape()
    if windows:
        bars = bars[bars.time < WINDOW_SPLIT[2]]
    fit, valid, test = ten_split(bars, WINDOW_SPLIT if windows else TEN_SPLIT)
    torch.backends.cuda.matmul.allow_tf32 = True
    sides, market = two_sides(bars), bars_seen(bars, device, int(fit[-1]) + 1, how)
    print("loaded", round(time.time() - began), "rows", len(fit), len(valid), len(test), flush=True)
    if a.kind == "encoder":
        rows = fit[::40] if a.rehearse else fit
        saved = torch.load(a.resume / "UNFINISHED.pt", map_location="cpu", weights_only=True) if a.resume else None
        done = teach_encoder(market, rows, a.seed, how, 2 if a.rehearse else DEEP_PASSES, saved, None if a.rehearse else began + JOB_SECONDS)
        if a.rehearse:
            return
        if isinstance(done, dict):
            torch.save(done, a.out_dir / "UNFINISHED.pt")
            print("unfinished after pass", len(done["log"]), flush=True)
            return
        torch.save(done[0], a.out_dir / "WEIGHTS.pt")
        run.publish(a.out_dir / "RUN.json", (json.dumps(dict(
            plan=teach_encoder.__doc__, settings=how, kind=a.kind, seed=a.seed, split=WINDOW_SPLIT, passes=DEEP_PASSES, log=done[1], test_read=False, source_sha256=run.sha(Path(__file__).read_bytes()),
            seconds=round(time.time() - began), peak_mib=torch.cuda.max_memory_reserved() >> 20), indent=1) + "\n").encode())
        return
    encoder = torch.load(a.encoder / "WEIGHTS.pt", map_location="cpu", weights_only=True) if a.encoder else None
    if a.rehearse:
        fit = fit[::40]
    if a.rehearse:  # two short passes with a stop and a restart between them
        a.resume = a.out_dir
        torch.save(fit_ten_years(market, sides, fit, valid, a.seed, a.variant, 2, 1, until=0, encoder=encoder), a.out_dir / "UNFINISHED.pt")
    saved = torch.load(a.resume / "UNFINISHED.pt", map_location="cpu", weights_only=True) if a.resume else None
    done = fit_ten_years(market, sides, fit, valid, a.seed, a.variant, *((2, 1) if a.rehearse else passes), saved=saved, until=None if a.rehearse else began + JOB_SECONDS, encoder=encoder)
    if a.rehearse:
        return
    if isinstance(done, dict):
        torch.save(done, a.out_dir / "UNFINISHED.pt")
        print("unfinished after pass", len(done["log"]), flush=True)
        return
    weights, p, best, log = done
    torch.save(weights, a.out_dir / "WEIGHTS.pt")
    np.savez(a.out_dir / "VALID.npz", rows=valid, p=p)
    run.publish(a.out_dir / "RUN.json", (json.dumps(dict(
        plan=ten_years.__doc__, variant=a.variant, settings=how, kind=a.kind, encoder=str(a.encoder), seed=a.seed, split=WINDOW_SPLIT if windows else TEN_SPLIT, passes=len(log), best_pass=best, log=log, test_read=False,
        source_sha256=run.sha(Path(__file__).read_bytes()), seconds=round(time.time() - began), peak_mib=torch.cuda.max_memory_reserved() >> 20), indent=1) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["cuda"], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--kind", choices=["transformer", "ts2vec", "shared", "ten_years", "windows", "encoder", "deep", "joined", "expansion", "steady", "frozen"], required=True)
    parser.add_argument("--years", required=True, help="first-last forecast year, for example 2015-2018. frozen: the day it is learned until, for example 2026-07-01")
    parser.add_argument("--rehearse", action="store_true", help="time a short slice, saves and prints no scores")
    parser.add_argument("--variant", help="shared: see shared_direction_network_v1. ten_years: ASKED, CALM or LARGE. windows: see WINDOWS. joined: WALK, or KNOWN: and names from joined_network_v1.TRIED")
    parser.add_argument("--seed", type=int, choices=(*SEEDS, 3), help="shared, ten_years, and joined, expansion and steady, which have three")
    parser.add_argument("--resume", type=Path, help="shared: folder with the years already saved. ten_years: folder with UNFINISHED.pt")
    parser.add_argument("--encoder", type=Path, help="deep: folder of a finished encoder, for TS_DEEP")
    a = parser.parse_args()
    began, device = time.time(), torch.device(a.device)
    if a.kind == "frozen":
        from gx1.audit import expansion_tcn_v1 as expansion
        from gx1.models import steady_expansion as steady

        model.need(a.seed in expansion.SEEDS and not (a.variant or a.rehearse or a.resume), "FROZEN_ARGUMENTS")
        a.out_dir.mkdir(parents=True, exist_ok=False)
        return expansion.keep(a.years, a.seed, a.out_dir, device, steady, steady.NO_MARKETS)
    first, last = map(int, a.years.split("-"))
    model.need((2010 if a.kind in ("expansion", "steady") else run.YEARS[0]) <= first <= last <= run.YEARS[-1], "YEARS")
    if a.kind in ("expansion", "steady"):
        from gx1.audit import expansion_tcn_v1 as expansion
        from gx1.models import steady_expansion as steady

        model.need(a.seed in expansion.SEEDS and not (a.variant or a.rehearse or a.resume), "EXPANSION_ARGUMENTS")
        a.out_dir.mkdir(parents=True, exist_ok=False)
        return expansion.run((first, last), a.seed, a.out_dir, device, min(f"{last + 1}-01-01", "2026-07-01"), *((steady, steady.NO_MARKETS) if a.kind == "steady" else ()))
    if a.kind == "joined":
        from gx1.audit import joined_network_v1 as five

        model.need(a.variant and a.seed in five.SEEDS, "JOINED_ARGUMENTS")
        a.out_dir.mkdir(parents=True, exist_ok=False)
        return five.run(a.variant, (first, last), a.seed, a.out_dir, device)
    if a.kind == "ten_years":
        model.need(a.variant in TEN_YEARS and a.seed in SEEDS and first == last == 2026, "TEN_YEARS_ARGUMENTS")
        a.out_dir.mkdir(parents=True, exist_ok=False)
        return ten_years(a, device, began)
    if a.kind in ("encoder", "deep"):
        model.need(a.variant in DEEP and a.seed in SEEDS and (first, last) == (2024, 2025) and (a.encoder is not None) == (a.kind == "deep" and a.variant == "TS_DEEP"), "DEEP_ARGUMENTS")
        a.out_dir.mkdir(parents=True, exist_ok=False)
        return ten_years(a, device, began)
    if a.kind == "windows":
        model.need(a.variant in WINDOWS and a.seed in SEEDS and (first, last) == (2024, 2025), "WINDOWS_ARGUMENTS")
        a.out_dir.mkdir(parents=True, exist_ok=False)
        return ten_years(a, device, began)
    a.out_dir.mkdir(parents=True, exist_ok=False)
    bars = run.load_tape()
    side, resolved, _ = model.first_side(bars)
    years, at, part = bars.time.dt.year.to_numpy(), np.arange(len(bars)), session(bars)
    market = Market(bars, device, int(np.searchsorted(years, 2015)) - model.PURGE_BARS)
    rows = {y: np.flatnonzero((years == y) & (at > model.WARMUP_BARS)) for y in run.YEARS}

    def fit(y, since):
        return np.flatnonzero((at >= FIRST) & (at < rows[y][0] - model.PURGE_BARS) & (side != 0) & (years >= since))

    print("loaded", round(time.time() - began), flush=True)
    if a.rehearse:
        some, few, t = fit(2026, 2010)[::10], rows[2015][:8192], [time.time()]
        fit_transformer(market, side, some, few[:1], 1, epochs=(1,))
        t.append(time.time())
        net, opt = new_encoder(device)
        loss = continue_ts2vec(net, opt, market, int(rows[2015][0]) - model.PURGE_BARS, 200, 1)
        t.append(time.time())
        session_readout(net, market, side, part, [some], few)
        t.append(time.time())
        print(json.dumps(dict(fit_rows=len(some), all_rows={y: len(fit(y, 2010)) for y in run.YEARS}, loss=loss,
                              seconds=dict(zip(("transformer_epoch", "ts2vec_200", "readout"), np.diff(t).round(1).tolist())),
                              peak_mib=torch.cuda.max_memory_reserved() >> 20)), flush=True)
        return
    if a.kind == "shared":
        from gx1.audit import shared_direction_network_v1 as shared

        model.need(a.variant in shared.VARIANTS and a.seed in SEEDS and first == run.YEARS[0], "SHARED_ARGUMENTS")
        shared.train(market, bars, side, resolved, rows, a.variant, a.seed, a.out_dir, a.resume, range(first, last + 1))
        run.publish(a.out_dir / "RUN.json", (json.dumps(dict(
            plan=shared.__doc__, variant=a.variant, seed=a.seed, passes=shared.PASSES, source_sha256=shared.source(),
            resume=str(a.resume), seconds=round(time.time() - began), peak_mib=torch.cuda.max_memory_reserved() >> 20),
            indent=1) + "\n").encode())
        return
    saved, notes = {}, {}
    if a.kind == "ts2vec":
        net, opt = new_encoder(device)
        plain, _ = new_encoder(device)
    for y in range(run.YEARS[0] if a.kind == "ts2vec" else first, last + 1):
        if a.kind == "transformer":
            for seed in SEEDS:
                for epoch, p in fit_transformer(market, side, fit(y, 2010), rows[y], seed).items():
                    saved[f"{y}|TRANSFORMER|{epoch}|{seed}"] = p
        else:
            steps = TS_FIRST_STEPS if y == run.YEARS[0] else TS_YEAR_STEPS
            notes[y] = continue_ts2vec(net, opt, market, int(rows[y][0]) - model.PURGE_BARS, steps, y)
            if y >= first:
                fits = [fit(y, 2010 if k is None else y - k) for k in model.WINDOWS.values()]
                for name, encoder in (("TS2VEC", net), ("UNTRAINED", plain)):
                    for strength, p in session_readout(encoder, market, side, part, fits, rows[y]).items():
                        saved[f"{y}|{name}|{strength}"] = p
        print("done", y, round(time.time() - began), notes.get(y, ""), flush=True)
    with open(a.out_dir / "SCORES.npz", "xb") as handle:
        np.savez(handle, **saved, **{f"{y}|rows": rows[y] for y in range(first, last + 1)})
    run.publish(a.out_dir / "RUN.json", (json.dumps(dict(
        plan=__doc__, kind=a.kind, years=a.years, source_sha256=run.sha(Path(__file__).read_bytes()), ts2vec_loss=notes,
        seconds=round(time.time() - began), peak_mib=torch.cuda.max_memory_reserved() >> 20), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
