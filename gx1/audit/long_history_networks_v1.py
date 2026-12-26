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

    def __init__(self, hidden=64, width=128, depth=6):
        super().__init__()
        self.first, self.frame = nn.Linear(CHANNELS, hidden), nn.Embedding(len(STEPS), hidden)
        self.blocks = nn.ModuleList(nn.Sequential(nn.GELU(), nn.Conv1d(hidden, hidden, 3, dilation=2**i, padding=2**i),
                                                  nn.GELU(), nn.Conv1d(hidden, hidden, 3, dilation=2**i, padding=2**i))
                                    for i in range(depth))
        self.last = nn.Conv1d(hidden, width, 1)

    def forward(self, x, j, mask=None):
        z = self.first(x)
        if mask is not None:
            z = z * mask
        z = (z + self.frame.weight[j]).transpose(1, 2)
        for block in self.blocks:
            z = z + block(z)
        return self.last(z).transpose(1, 2)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["cuda"], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--kind", choices=["transformer", "ts2vec", "shared"], required=True)
    parser.add_argument("--years", required=True, help="first-last forecast year, for example 2015-2018")
    parser.add_argument("--rehearse", action="store_true", help="time a short slice, saves and prints no scores")
    parser.add_argument("--variant", help="shared only: see shared_direction_network_v1")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="shared only")
    parser.add_argument("--resume", type=Path, help="shared only: folder with the years already saved")
    a = parser.parse_args()
    began, device = time.time(), torch.device(a.device)
    first, last = map(int, a.years.split("-"))
    model.need(run.YEARS[0] <= first <= last <= run.YEARS[-1], "YEARS")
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
