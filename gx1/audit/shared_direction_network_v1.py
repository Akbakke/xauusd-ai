"""One shared direction network: learns price structure first, then direction, and is carried from year to year.

PLAN, fixed before any score of this network was read:
- Same tape, target, rows, purge, inputs, confidence limits and hit rules as long_history_networks_v1.
- Stage 1, 2010-2014 inputs only: half of all price patches on five timeframes are hidden and must be
  filled in. The 61 features are hidden too, since they would give the answer away. No outcomes are used.
- Stage 2: first side within the hour is the main task. Small helper tasks on the same rows: does either
  side get hit, and the scaled price change after 12 and 48 bars. Only first side is ever judged.
- Neighbouring bars share most of their outcome (about 465,000 decided rows act like 56,000), so each pass
  draws half of the decided rows and a sixth of the quiet rows.
- 2015 is trained from 2010-2014. Each later year continues from the year before, on the two newest years
  and equally many draws from all older years. Weights are saved after every year.
- PASSES is the only number taken from an earlier run: twice the best epoch count of TRANSFORMER in
  forecast year 2015, which sets confidence limits and is never judged. Updates use half as many passes.
- SHARED is the primary candidate. PLAIN skips stage 1. LARGE is SHARED with six times the weights.
- Success: SHARED beats both TREES and TRANSFORMER in the surest 10 percent, paired week-block interval
  above zero against TREES, and no period below TREES. 2025-2026H1 is reused DEV. No TEST, M1, external
  data, orders or economics.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gx1.audit import long_history_banks_v1 as banks
from gx1.models import native_m5_selective_direction_v1 as model

STEPS, FIRST = banks.STEPS, banks.FIRST
VARIANTS = {"SHARED": (128, 4, 4, True), "PLAIN": (128, 4, 4, False), "LARGE": (256, 6, 8, True)}
PASSES = 6  # best epoch count of TRANSFORMER in 2015 was 3
DECIDED_SHARE, QUIET_SHARE = 1 / 2, 1 / 6
FILL_PASSES, FILL_HIDDEN = 6, 0.5
HELPER_BARS = (12, 48)
HIT_WEIGHT, MOVE_WEIGHT = 0.3, 0.1
BATCH, RATE, DECAY, WARMUP, AVERAGE, DROPOUT = 1024, 3e-4, 0.05, 100, 0.99, 0.1


def need(ok, reason):
    if not ok:
        raise ValueError("SHARED_DIRECTION_" + reason)


class Shared(nn.Module):
    def __init__(self, features, shape, length, patch, channels):
        super().__init__()
        width, layers, heads, _ = shape
        self.size, self.count = patch * channels, length // patch
        self.patch = nn.ModuleList(nn.Linear(self.size, width) for _ in STEPS)
        self.place = nn.Parameter(torch.randn(1, len(STEPS) * self.count + 2, width) * 0.02)
        self.start, self.hidden = (nn.Parameter(torch.randn(1, 1, width) * 0.02) for _ in range(2))
        self.known = nn.Sequential(nn.Linear(features, width), nn.GELU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, DROPOUT, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.answer = nn.Linear(width, 2 + len(HELPER_BARS))  # first side, any hit, later price changes
        self.fill = nn.ModuleList(nn.Linear(width, self.size) for _ in STEPS)

    def tokens(self, windows):
        return [p(w.reshape(len(w), -1, self.size)) for p, w in zip(self.patch, windows)]

    def forward(self, windows, f):
        z = torch.cat([self.start.expand(len(f), -1, -1), self.known(f)[:, None], *self.tokens(windows)], 1)
        return self.answer(self.norm(self.body(z + self.place)[:, 0]))

    def fill_loss(self, windows):
        """Error on hidden patches only."""
        n = len(windows[0])
        z = torch.cat(self.tokens(windows), 1)
        gone = torch.rand(z.shape[:2], device=z.device) < FILL_HIDDEN
        z = torch.where(gone[..., None], self.hidden.to(z.dtype), z)
        z = torch.cat([self.start.expand(n, -1, -1), self.hidden.expand(n, -1, -1), z], 1) + self.place
        z = self.norm(self.body(z)[:, 2:]).split(self.count, 1)
        guess = torch.cat([g(v) for g, v in zip(self.fill, z)], 1).float()
        truth = torch.cat([w.reshape(n, -1, self.size) for w in windows], 1)
        return F.smooth_l1_loss(guess, truth, reduction="none").mean(-1)[gone].mean()


def half(device):
    return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")


def outcomes(bars, side, resolved, device):
    """Everything here lies after the issue bar and is used as an answer only."""
    lc, vol = banks.inputs(bars)
    moves = np.zeros((len(lc), len(HELPER_BARS)), np.float32)
    for i, h in enumerate(HELPER_BARS):
        moves[:-h, i] = np.nan_to_num((lc[h:] - lc[:-h]) / (vol[:-h] * math.sqrt(h)), nan=0, posinf=0, neginf=0).clip(-5, 5)
    need(max(HELPER_BARS) < model.PURGE_BARS, "HELPER_PURGE")
    return dict(side=torch.from_numpy(side.astype(np.float32)).to(device), moves=torch.from_numpy(moves).to(device))


def losses(out, side, moves):
    sure = side != 0
    one = F.binary_cross_entropy_with_logits(out[sure, 0], (side[sure] > 0).float())
    hit = F.binary_cross_entropy_with_logits(out[:, 1], sure.float())
    return one + HIT_WEIGHT * hit + MOVE_WEIGHT * F.smooth_l1_loss(out[:, 2:], moves), one.detach()


class Learner:
    """Network, slow average and optimizer that together move from year to year."""

    def __init__(self, market, variant, seed):
        from gx1.audit import long_history_networks_v1 as nets

        torch.manual_seed(seed)
        self.market, self.variant, self.seed, self.device = market, variant, seed, market.level.device
        size = (market.f.shape[1], VARIANTS[variant], nets.LENGTH, nets.PATCH, nets.CHANNELS)
        self.net, self.kept = Shared(*size).to(self.device), Shared(*size).to(self.device)
        self.kept.load_state_dict(self.net.state_dict())
        slow, fast = ([p for p in self.net.parameters() if (p.ndim > 1) == big] for big in (True, False))
        self.opt = torch.optim.AdamW([dict(params=slow, weight_decay=DECAY), dict(params=fast, weight_decay=0.0)],
                                     lr=RATE, fused=self.device.type == "cuda")

    def windows(self, t):
        return [self.market.window(t, j) for j in range(len(STEPS))]

    def run(self, draws, loss_of):
        """One stage: short warm-up, then the rate falls evenly to a tenth. Returns early and late loss."""
        steps = [t for rows in draws for t in rows.split(BATCH) if len(t) >= BATCH // 4]
        need(len(steps) > 0, "NO_STEPS")
        self.net.train()
        log = []
        for i, t in enumerate(steps):
            for group in self.opt.param_groups:
                group["lr"] = RATE * min(1.0, (i + 1) / WARMUP) * (1 - 0.9 * i / len(steps))
            loss, shown = loss_of(t)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(self.kept.parameters()), list(self.net.parameters()), 1 - min(AVERAGE, (i + 1) / (i + 11)))
            log.append(shown)
        log, part = torch.stack(log), max(len(log) // 10, 1)
        need(bool(torch.isfinite(log).all()), "LOSS")
        return dict(steps=len(log), first=round(float(log[:part].mean()), 4), last=round(float(log[-part:].mean()), 4))

    def fill(self, rows, rng):
        def loss_of(t):
            with half(self.device):
                loss = self.net.fill_loss(self.windows(t))
            return loss, loss.detach()

        rows = [rng.permutation(rows)[: len(rows) // 3] for _ in range(FILL_PASSES)]
        return self.run([torch.as_tensor(r, device=self.device) for r in rows], loss_of)

    def learn(self, draws, truth):
        def loss_of(t):
            with half(self.device):
                out = self.net(self.windows(t), self.market.f[t])
            return losses(out.float(), truth["side"][t], truth["moves"][t])

        return self.run([torch.as_tensor(r, device=self.device) for r in draws], loss_of)

    @torch.no_grad()
    def forecast(self, rows):
        self.kept.eval()
        out = []
        for t in torch.as_tensor(rows, device=self.device).split(4096):
            with half(self.device):
                out.append(self.kept(self.windows(t), self.market.f[t])[:, 0].float())
        p = torch.sigmoid(torch.cat(out)).cpu().numpy().astype(np.float64)
        need(np.isfinite(p).all(), "FORECAST")
        return p

    def state(self):
        return dict(net=self.net.state_dict(), kept=self.kept.state_dict(), opt=self.opt.state_dict())

    def load(self, state):
        for k in ("net", "kept", "opt"):
            getattr(self, k).load_state_dict(state[k])


def draw(rows, side, rng):
    """One pass: fresh random share of decided and quiet rows, in random order."""
    share = np.where(side[rows] != 0, DECIDED_SHARE, QUIET_SHARE)
    return rng.permutation(rows[rng.random(len(rows)) < share])


def year_draws(year, first_year, usable, years, side, rng, passes):
    """First forecast year: all history, all passes. Later: two newest years plus as many older rows, half the passes."""
    if year == first_year:
        return [draw(usable, side, rng) for _ in range(passes)]
    new, old = usable[years[usable] >= year - 2], usable[years[usable] < year - 2]
    out = []
    for _ in range(max(passes // 2, 1)):
        fresh = draw(new, side, rng)
        again = draw(old, side, rng)[: len(fresh)]
        out.append(rng.permutation(np.r_[fresh, again]))
    return out


def source():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def save(path, content):
    temporary = path.with_suffix(".partial")
    torch.save(content, temporary)
    os.replace(temporary, path)


def train(market, bars, side, resolved, rows, variant, seed, out, resume=None, years_to_do=None, passes=None):
    """Forecast every year with weights that never saw it. Restarts from the newest saved year in `resume`."""
    passes = passes or PASSES
    need(passes > 0 and variant in VARIANTS, "SETTINGS")
    years, at, todo = bars.time.dt.year.to_numpy(), np.arange(len(bars)), list(years_to_do or rows)
    truth, learner = outcomes(bars, side, resolved, market.level.device), Learner(market, variant, seed)
    bind = dict(variant=variant, seed=seed, passes=passes, source=source(), first=todo[0])
    done = {}
    for path in sorted(resume.glob(f"{variant}_{seed}_*.pt")) if resume else []:
        done[int(path.stem.split("_")[-1])] = path
    if done:
        need(sorted(done) == todo[: len(done)], "RESUME_YEARS")
        kept = torch.load(done[max(done)], map_location=market.level.device, weights_only=True)
        need(kept["bind"] == bind, "RESUME_OTHER_SETTINGS")
        learner.load(kept["state"])
    for year in todo[len(done):]:
        began, rng = time.time(), np.random.default_rng([seed, year])
        torch.manual_seed(1000 * seed + year)
        last = rows[year][0] - model.PURGE_BARS
        usable = np.flatnonzero((at >= FIRST) & (at < last) & resolved)
        note = {}
        if year == todo[0] and VARIANTS[variant][3]:
            note["fill"] = learner.fill(np.arange(FIRST, last), rng)
        note["learn"] = learner.learn(year_draws(year, todo[0], usable, years, side, rng, passes), truth)
        p = learner.forecast(rows[year])
        note["seconds"] = round(time.time() - began)
        save(out / f"{variant}_{seed}_{year}.pt", dict(bind=bind, state=learner.state(), note=json.dumps(note),
                                                      rows=torch.from_numpy(rows[year].copy()), p=torch.from_numpy(p)))
        print("done", variant, seed, year, note, flush=True)
