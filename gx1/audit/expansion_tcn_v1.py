"""A small convolution network that reads the last eight hours bar by bar and tells the chance of a large, clean hour. Size without direction. Run through long_history_networks_v1 --kind expansion.

Part of `phase_1d_v1`. It is given all that the trees are given, and the order of what happened besides.

STEPS    the last 96 M5 bars that had closed at T. Gold: how long the bar was, its move from the close before with and without the sign, and how far that close was from the last one, all in the
         H1 ATR known at T, then whether time was lost before the bar, and the clock in New York. Note, silver, yen and euro: how far each went in the same five minutes, against its own usual
         over the last 20 trading days at T. Never which way
FIELDS   every field of FULL with the regimes of the fold, and a learned vector for each half hour of the day and length of window
STILL    a number that never changed in the rows that are learned from, such as silver before October 2015, says nothing in the forecast either. Its weights would be pure chance
BODY     convolutions that look 1, 2, 4, 8, 16 and 32 bars back and twice as far, never ahead. The last step is joined with the fields
ANSWER   log odds of `clean`, and the quantiles of log(size)
SIGN     the answer has no direction. While learning each start is turned upside down half of the time, and a forecast is the mean of both ways
PASSES   the number with the lowest loss on `stop` after learning on `fit`. Then a new network learns on all of `learn` for as long. The one used is a slow average of the weights

Nothing that is written or printed says how well it went: that is for the judge.
"""

import json
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from gx1.audit.long_history_networks_v1 import half
from gx1.data import checked, need, outside
from gx1.features import new_york, unrest_v1
from gx1.models import clean_expansion as trees, regime_hmm

MARKETS = unrest_v1.MARKETS
GOLD = ("range", "move", "length", "path", "gap", "sine", "cosine")
NAMES = (*GOLD, *MARKETS, *(f"{m}_missing" for m in MARKETS))
SIGNED = [NAMES.index(n) for n in ("move", "path")]
PLAIN = [i for i, n in enumerate(NAMES) if n in ("gap", "sine", "cosine") or n.endswith("_missing")]  # kept as they are
QUANTILES, SEEDS = trees.QUANTILES, trees.SEEDS  # one for each run
LENGTH, DILATIONS, WIDTH, SLOT, DROPOUT = 96, (1, 2, 4, 8, 16, 32), 32, 16, 0.2
PASSES, BATCH, RATE, DECAY, AVERAGE = 12, 1024, 1e-3, 1e-2, 0.999
USUAL, LATE = 5520, "20min"  # moves in 20 trading days, and the oldest close of another market that still counts as now


class Market:
    """The bars on the device. What a start sees is gathered by the number of its bar, so no row has a copy."""

    def __init__(self, bars, atr, rows, markets, device):
        close, opened = bars.close.to_numpy(float), pd.DatetimeIndex(bars.time)
        clock = new_york.minute(bars.time) * 2 * np.pi / 1440
        moves = np.stack([outside.seen(markets[m], opened + outside.FIVE, LATE) - outside.seen(markets[m], opened, LATE) for m in MARKETS], 1)
        usual = np.sqrt((pd.DataFrame(moves) ** 2).rolling(USUAL, min_periods=USUAL // 2).mean().to_numpy())
        gap = np.r_[False, opened[1:] - opened[:-1] > outside.FIVE]
        table = np.c_[bars.high.to_numpy(float) - bars.low.to_numpy(float), np.r_[0.0, np.diff(close)], gap, np.sin(clock), np.cos(clock), np.abs(moves)]
        put = lambda v, kind=np.float32: torch.from_numpy(np.asarray(v).astype(kind)).to(device)  # noqa: E731
        self.bars, self.close, self.atr, self.usual = put(table), put(close, np.float64), put(atr), put(np.where(usual > 0, usual, np.nan))
        self.last, self.device = put(rows["at"].to_numpy() - 1, np.int64), device
        self.back = torch.arange(LENGTH - 1, -1, -1, device=device)

    def steps(self, pick, way):
        """(rows, LENGTH, NAMES) of the starts `pick`, oldest first, with the market upside down where `way` is -1. NaN where a market was shut."""
        last = self.last[pick]
        at = (last[:, None] - self.back).clamp(min=0)  # on the first morning of all, the first bar stands for those before it
        bar, unit, way = self.bars[at], self.atr[last][:, None], way[:, None]
        move, path = bar[..., 1] / unit, (self.close[at] - self.close[last][:, None]).float() / unit
        others = torch.log(bar[..., 5:] / self.usual[last][:, None] + 0.05)
        gold = torch.stack([torch.log(bar[..., 0] / unit + 0.02), move * way, move.abs(), path * way], -1)
        return torch.cat([gold, bar[..., 2:5], others, others.isnan().float()], -1)


def known(x, minutes, learn, scale=None):
    """FIELDS as numbers about one wide, measured on the rows `learn` only, or on the `scale` that was measured earlier: the fields, which of them are missing, and which releases are due
    within the window and right now. Gives the scale too."""
    v, due = x.astype(float), x.filter(regex="^to_").to_numpy()
    far = [n for n in v if n.startswith(("to_", "since_"))]
    v[far] = np.log1p(v[far])
    flags = np.c_[v.isna(), due < np.asarray(minutes)[:, None], due == 0]
    if scale is None:
        past, some = v.iloc[learn], flags[learn]
        spread = past.std(ddof=0)
        scale = dict(middle=past.mean().to_numpy(), spread=spread.where(spread > 1e-6, np.inf).to_numpy(), kept=some.any(0) & ~some.all(0))
    v = ((v - scale["middle"]) / scale["spread"]).fillna(0.0).clip(-5, 5)
    return np.c_[v.to_numpy(), flags & scale["kept"]].astype(np.float32), scale


class Inputs:
    """All that the network is given for a start, with every scale measured on the rows `learn`, or given: the `scale` of an earlier one."""

    def __init__(self, market, rows, x, hours, learn, scale=None):
        regime = {} if hours is None else regime_hmm.fields(hours, rows.end.iloc[learn].max(), rows.time)
        x = x.reset_index(drop=True).assign(**{n: regime[n].to_numpy() for n in regime})
        self.market, self.device = market, market.device
        fields, of_fields = known(x, 5 * rows.bars.to_numpy(), learn, scale)
        self.fields = torch.from_numpy(fields).to(self.device)
        self.slot = torch.from_numpy((x.ny_minute.to_numpy() // 30 + 48 * (rows.bars.to_numpy() == 11)).astype(np.int64)).to(self.device)
        if scale is not None:
            self.middle, self.spread, self.scale = *(torch.from_numpy(scale[k]).to(self.device) for k in ("step_middle", "step_spread")), scale
            return
        some = torch.as_tensor(np.random.default_rng(0).choice(learn, min(len(learn), 4096), replace=False), device=self.device)
        v = market.steps(some, torch.ones(len(some), device=self.device)).flatten(0, 1).double()
        middle = v.nanmean(0)
        middle[SIGNED] = 0
        spread = ((v - middle) ** 2).nanmean(0).sqrt()
        still = ~(spread > 1e-4)  # also when it was never there
        middle[PLAIN], spread[PLAIN] = 0, 1
        spread[still] = torch.inf
        self.middle, self.spread = middle.nan_to_num().float(), spread.float()
        self.scale = of_fields | dict(step_middle=self.middle.cpu().numpy(), step_spread=self.spread.cpu().numpy())

    def __call__(self, pick, way):
        steps = (self.market.steps(pick, way) - self.middle) / self.spread
        return steps.nan_to_num().clamp(-10, 10), self.fields[pick], self.slot[pick]


class Look(nn.Module):
    """Each step is told what stood one and two times `back` bars before it, and never what came after."""

    def __init__(self, back):
        super().__init__()
        self.back, self.norm, self.drop = back, nn.LayerNorm(WIDTH), nn.Dropout(DROPOUT)
        self.past, self.mix = nn.Conv1d(WIDTH, WIDTH, 3, dilation=back), nn.Linear(WIDTH, WIDTH)

    def forward(self, z):
        past = self.past(F.pad(self.norm(z).transpose(1, 2), (2 * self.back, 0))).transpose(1, 2)
        return z + self.drop(self.mix(F.gelu(past)))


class Network(nn.Module):
    """`start`: the answers it gives before it has learned anything."""

    def __init__(self, fields, start):
        super().__init__()
        self.read, self.looks = nn.Linear(len(NAMES), WIDTH), nn.Sequential(*(Look(d) for d in DILATIONS))
        self.slot = nn.Embedding(96, SLOT)
        self.known = nn.Sequential(nn.Linear(fields + SLOT, 2 * WIDTH), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(2 * WIDTH, WIDTH))
        self.join = nn.Sequential(nn.LayerNorm(2 * WIDTH), nn.Linear(2 * WIDTH, 2 * WIDTH), nn.GELU(), nn.Dropout(DROPOUT))
        self.out = nn.Linear(2 * WIDTH, len(start))
        nn.init.zeros_(self.out.weight)
        self.out.bias.data = torch.as_tensor(start, dtype=torch.float32)

    def forward(self, steps, fields, slot):
        z = self.looks(self.read(steps))[:, -1]
        return self.out(self.join(torch.cat([z, self.known(torch.cat([fields, self.slot(slot)], 1))], 1)))


def lost(out, clean, size):
    """Log loss of `clean` and half the mean pinball loss of the quantiles of log(size)."""
    miss, q = size[:, None] - out[:, 1:], torch.tensor(QUANTILES, device=out.device)
    return F.binary_cross_entropy_with_logits(out[:, 0], clean) + 0.5 * torch.maximum(q * miss, (q - 1) * miss).mean()


@torch.no_grad()
def forecast(net, inputs, rows):
    """(rows, 4): log odds and quantiles, the mean of the market as it was and upside down. In full precision: in half, log odds near -2 come in steps of 1/64 and many starts are told the same."""
    net.eval()
    out = []
    for pick in torch.as_tensor(rows, device=inputs.device).split(4096):
        way = torch.ones(len(pick), device=inputs.device)
        out.append((net(*inputs(pick, way)) + net(*inputs(pick, -way))) / 2)
    return torch.cat(out)


def teach(inputs, clean, size, learn, seed, passes, stop=None):
    """Learns on the rows `learn`. Gives the slow average of the weights, and the loss on `stop` after each pass when those rows are given. `clean` and `size` are the answers of every row."""
    device = inputs.device
    torch.manual_seed(seed)
    share = (clean[learn].sum() + 1) / (len(learn) + 2)
    start = [math.log(share / (1 - share)), *torch.quantile(size[learn].double().cpu(), torch.tensor(QUANTILES, dtype=torch.float64)).tolist()]
    net, kept = (Network(inputs.fields.shape[1], start).to(device) for _ in range(2))
    kept.load_state_dict(net.state_dict())
    groups = [dict(params=[p for p in net.parameters() if (p.ndim > 1) == big], weight_decay=DECAY * big) for big in (True, False)]
    opt, order = torch.optim.AdamW(groups, lr=RATE, fused=device.type == "cuda"), torch.Generator(device).manual_seed(seed)
    learn, told, step = torch.as_tensor(learn, device=device), [], 0
    for _ in range(passes):
        net.train()
        for some in torch.randperm(len(learn), generator=order, device=device).split(BATCH):
            pick, step = learn[some], step + 1
            way = 1 - 2.0 * torch.randint(2, (len(pick),), generator=order, device=device)
            with half(device):
                out = net(*inputs(pick, way))
            opt.zero_grad(set_to_none=True)
            lost(out.float(), clean[pick], size[pick]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(kept.parameters()), list(net.parameters()), 1 - min(AVERAGE, step / (step + 10)))
        if stop is not None:
            told.append(float(lost(forecast(kept, inputs, stop), clean[stop], size[stop])))
    return kept, told


def learned(market, rows, x, hours, fold, seed):
    """The network that learned on all of `learn`, what it is given, and how many passes `stop` asked for."""
    clean, size = (torch.from_numpy(v.to_numpy(np.float32)).to(market.device) for v in (rows.clean, np.log(rows["size"].clip(lower=trees.SMALLEST))))
    told = teach(Inputs(market, rows, x, hours, fold.fit), clean, size, fold.fit, seed, PASSES, fold.stop)[1]
    need(np.isfinite(told).all(), f"FINITE_LOSS {fold.year}")
    passes, inputs = 1 + int(np.argmin(told)), Inputs(market, rows, x, hours, fold.learn)
    return teach(inputs, clean, size, fold.learn, seed, passes)[0], inputs, passes


def answers(net, inputs, rows):
    """Raw log odds and the quantiles of log(size) of some rows. Quantiles that cross change places."""
    out = forecast(net, inputs, rows).cpu().numpy()
    need(np.isfinite(out).all(), "FINITE_FORECAST")
    return out[:, 0], np.sort(out[:, 1:], 1)


def walk(rows, x, hours, bars, atr, years, seed, device, markets=None):
    """Yearly walk-forward with the folds of the trees. Gives the raw log odds and the quantiles of log(size) of every row, NaN where not tested, and for each year how many passes it took."""
    market = Market(bars, atr, rows, unrest_v1.outside_prices() if markets is None else markets, device)
    score, sizes, notes = np.full(len(rows), np.nan, np.float32), np.full((len(rows), len(QUANTILES)), np.nan, np.float32), {}
    for fold in trees.folds(rows, years):
        began = time.time()
        net, inputs, passes = learned(market, rows, x, hours, fold, seed)
        score[fold.test], sizes[fold.test] = answers(net, inputs, fold.test)
        notes[int(fold.year)] = dict(passes=passes, fit=len(fold.fit), stop=len(fold.stop), learn=len(fold.learn), test=len(fold.test), seconds=round(time.time() - began, 1))
        print("done", fold.year, notes[int(fold.year)], flush=True)
    return score, sizes, notes


def keep(end, seed, out, device, question, markets):
    """One network, learned on what ended five days or more before `end`, for times that are still to come. Writes FROZEN_<seed>.npz with the weights and every scale, and FROZEN_<seed>.json."""
    began, ready, code = time.time(), question.ready(end), checked.code()
    fold = trees.fold(ready.rows, pd.Timestamp(end, tz="UTC"), asked=False)
    net, inputs, passes = learned(Market(ready.bars, ready.atr, ready.rows, markets, device), ready.rows, ready.x, ready.hours, fold, seed)
    with open(out / f"FROZEN_{seed}.npz", "xb") as handle:
        np.savez(handle, **{f"weight {k}": v.cpu().numpy() for k, v in net.state_dict().items()}, **{f"scale {k}": v for k, v in inputs.scale.items()})
    note = dict(plan=__doc__, question=question.__name__, seed=seed, end=str(end), passes=passes, learn=len(fold.learn), fit=len(fold.fit), stop=len(fold.stop), last=str(ready.rows.end.iloc[fold.learn].max()),
                source=code, seconds=round(time.time() - began))
    with open(out / f"FROZEN_{seed}.json", "x") as handle:
        handle.write(json.dumps(note, indent=1) + "\n")
    print("kept", {k: note[k] for k in ("seed", "end", "passes", "learn", "seconds")}, flush=True)


def told(path, ready, device, markets):
    """The raw log odds and the quantiles of log(size) that a kept network gives each row of `ready`. Nothing is learned or measured."""
    kept = np.load(path)
    weight, scale = ({k.split(" ", 1)[1]: kept[k] for k in kept.files if k.startswith(kind)} for kind in ("weight ", "scale "))
    inputs = Inputs(Market(ready.bars, ready.atr, ready.rows, markets, device), ready.rows, ready.x, ready.hours, None, scale)
    net = Network(inputs.fields.shape[1], [0.0] * (1 + len(QUANTILES))).to(device)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in weight.items()})
    return answers(net, inputs, np.arange(len(ready.rows)))


def run(years, seed, out, device, end, question=trees, markets=None):
    """Every year from `years[0]` to `years[1]` with prices before `end`. Writes NET_<seed>.npz, one line per row of `question.ready(end)` with its `at`, and NET_<seed>.json.
    With `question` steady_expansion everything in H1 ATR above is in its ruler, there is no regime, and the empty `markets` say nothing, as STILL tells."""
    began, ready = time.time(), question.ready(end)
    code = checked.code()
    print("loaded", len(ready.bars), "bars,", len(ready.rows), "rows, seconds", round(time.time() - began), flush=True)
    score, size, notes = walk(ready.rows, ready.x, ready.hours, ready.bars, ready.atr, range(years[0], years[1] + 1), seed, device, markets)
    with open(out / f"NET_{seed}.npz", "xb") as handle:
        np.savez(handle, at=ready.rows["at"], score=score, size=size)
    how = dict(length=LENGTH, dilations=DILATIONS, width=WIDTH, slot=SLOT, dropout=DROPOUT, passes=PASSES, batch=BATCH, rate=RATE, decay=DECAY, average=AVERAGE, quantiles=QUANTILES, steps=NAMES)
    with open(out / f"NET_{seed}.json", "x") as handle:
        handle.write(json.dumps(dict(plan=__doc__, question=question.__name__, seed=seed, years=list(years), end=str(end), how=how, notes=notes, source=code, seconds=round(time.time() - began),
                                     peak_mib=torch.cuda.max_memory_reserved() >> 20 if device.type == "cuda" else None), indent=1) + "\n")
