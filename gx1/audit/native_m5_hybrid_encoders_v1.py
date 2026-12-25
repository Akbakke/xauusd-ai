"""Bounded CPU price encoders for the six-outcome TRAIN comparison.

Independent compact implementations. Method references:
https://github.com/zhihanyue/ts2vec (aligned contextual views, two losses)
https://github.com/ChangWeiTan/MultiRocket (multiple pools on raw and diff)
https://arxiv.org/abs/2203.13652 (grouped soft-max and hard-min counts)
No target argument, feature selection, launch authority or implicit fit at inference.
"""

from hashlib import sha256
from itertools import combinations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEED, LENGTH, BATCH, TRAIN_BATCH = 20261225, 96, 64, 32
M5_NS = 300_000_000_000
COLUMNS = ("cc", "oc", "body", "span", "upper", "lower", "location",
           "elapsed", "continuous", "range_known")
DILATIONS = {"MultiRocket": (1, 3, 11), "HYDRA": (1, 2, 4, 8)}
WIDTHS = {"MultiRocket": 2016, "HYDRA": 512}
DEPTH = (1, 2, 4, 8, 16)
CROPS = (16, 32, 48)
LR, DECAY = .001, .01


def recipe():
    return dict(
        seed=SEED, channels=list(COLUMNS), observed_m5=LENGTH, previous_close_required=True,
        scaling="asinh(1e4 log ratio), location [-1,1] neutral 0 only with range mask, "
                "log elapsed M5 periods, explicit continuity and positive range",
        prefix="all qualified issues strictly before cutoff minus 24h, no outcome filter",
        inference_batch=BATCH,
        S=dict(width=16, residual_dilations=list(DEPTH), output=128, pool="max over bounded history",
               overlap=list(CROPS), keep=.5, instance_weight=.5, temporal_weight=.5,
               optimizer="AdamW", lr=LR, weight_decay=DECAY, betas=[.9, .999], eps=1e-8,
               epochs=1, batch=TRAIN_BATCH, warm_updates=2, cold_updates=1,
               differences="compact channels and depth, shared crop boundaries within batch, "
                           "fixed overlap choices, no dropout or moving average"),
        S0="same zero-update encoder", raw_width=WIDTHS.copy(),
        dilations={k: list(v) for k, v in DILATIONS.items()},
        MultiRocket="84 length-9 kernels, log-uniform channel subsets, alternating valid/same, "
                    "one TRAIN quantile per kernel and dilation, PPV, longest strict run, "
                    "mean positive excess above threshold, mean positive index",
        HYDRA="4 groups of 8 per raw/diff bank and dilation, zero-mean unit L1 kernels, "
              "signed sqrt soft max and hard min, zero-preserving standardization",
        compression="separate full TRAIN moments, constant columns inactive, balanced fixed "
                    "signed orthonormal projection to 64 per bank; concatenate only after transform")


def _check(condition, why):
    if not condition:
        raise ValueError("HYBRID_ENCODER_" + why)


def _clock(close_ns):
    a = np.asarray(close_ns)
    _check(a.ndim == 1 and a.dtype == np.int64 and len(a) > LENGTH
           and (a % M5_NS == 0).all() and (np.diff(a) > 0).all(), "CLOCK")
    return a


def channels(close_ns, ohlc):
    """One observed row per close. Returns across breaks retain the elapsed clock."""
    t, p = _clock(close_ns), np.asarray(ohlc, dtype=np.float64)
    _check(p.shape == (len(t), 4) and np.isfinite(p).all() and (p > 0).all(), "PRICE")
    o, h, low, c = p.T
    top, bottom = np.maximum(c, o), np.minimum(c, o)
    _check((h >= top).all() and (low <= bottom).all(), "OHLC")
    out = np.empty((len(t), len(COLUMNS)), dtype=np.float32)
    out[0] = np.nan  # no previous price or interval; never a usable channel row
    ratios = np.stack([c[1:] / c[:-1], o[1:] / c[:-1], (c/o)[1:],
                       (h/low)[1:], (h/top)[1:], (bottom/low)[1:]], axis=1)
    out[1:, :6] = np.arcsinh(1e4 * np.log(ratios))
    out[1:, 6] = np.divide((c-low) - (h-c), h-low, where=h>low, out=np.zeros_like(c))[1:]
    dt = np.diff(t)
    out[1:, 7] = np.log(dt / M5_NS)
    out[1:, 8] = dt == M5_NS
    out[1:, 9] = h[1:] > low[1:]
    _check(np.isfinite(out[1:]).all(), "CHANNELS")
    return out


def _indices(x, indices):
    idx = np.asarray(indices)
    _check(x.ndim == 2 and x.shape[1] == len(COLUMNS) and x.dtype == np.float32
           and idx.ndim == 1 and idx.dtype == np.int64 and len(idx)
           and idx.min() >= LENGTH and idx.max() < len(x) and (np.diff(idx) > 0).all(),
           "WINDOW")
    return idx


def _batch(x, idx):
    a = x[idx[:, None] + np.arange(1 - LENGTH, 1)]
    _check(np.isfinite(a).all(), "NONFINITE")
    return torch.from_numpy(a)


def digest(arrays):
    m = sha256()
    for key, value in sorted(arrays.items()):
        a = np.asarray(value)
        _check(not a.dtype.hasobject, "DTYPE")
        m.update(repr((key, a.shape, a.dtype.str)).encode())
        m.update(a.tobytes())
    return m.hexdigest()


class Prefix:
    """Bind each fitted transform to its clock and observed inputs, exclude future bytes."""
    def __init__(self, x, close_ns, train_indices, cutoff_ns):
        clock, idx = _clock(close_ns), _indices(x, train_indices)
        _check(len(x) == len(clock) and isinstance(cutoff_ns, (int, np.integer))
               and clock[idx[-1]] < int(cutoff_ns) - 288 * M5_NS, "MATURITY")
        end = idx[-1] + 1
        self.x, self.idx = x[:end].copy(), idx.copy()
        self.x.flags.writeable = self.idx.flags.writeable = False
        self.meta = dict(seed=np.array(SEED), train_rows=np.array(len(idx)),
                         cutoff_ns=np.array(cutoff_ns), last_ns=clock[idx[-1]:end].copy(),
                         first_ns=clock[idx[:1]], clock_sha=np.array(digest({"issue": clock[idx]})),
                         input_sha=np.array(digest({"t": clock[:end], "x": self.x, "rows": idx})))


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(len(COLUMNS), 16)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.GELU(), nn.Conv1d(16, 16, 3, dilation=d, padding=d),
                          nn.GELU(), nn.Conv1d(16, 16, 3, dilation=d, padding=d))
            for d in DEPTH)
        self.last = nn.Linear(16, 128)

    def forward(self, x, mask=None):
        z = self.first(x)
        if mask is not None:
            z = z * mask
        z = z.transpose(1, 2)
        for block in self.blocks:
            z = z + block(z)
        return self.last(z.transpose(1, 2))


def _initial():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        return _Encoder()


def _contrast(a, b):
    # Independent class problem per anchor, omit self, target its aligned other view.
    n = a.shape[1]
    v = torch.cat((a, b), 1)
    logits = v @ v.transpose(1, 2)
    anchors = torch.arange(2*n)
    logits[:, anchors, anchors] = -torch.inf
    target = ((anchors + n) % (2*n)).repeat(len(a))
    return F.cross_entropy(logits.flatten(0, 1), target)


def _loss(a, b):
    terms = []
    while True:
        inst = _contrast(a.transpose(0, 1), b.transpose(0, 1))
        if a.shape[1] == 1:
            terms.append(.5 * inst)
            break
        terms.append(.5 * (inst + _contrast(a, b)))
        a, b = (F.max_pool1d(v.transpose(1, 2), 2).transpose(1, 2) for v in (a, b))
    return torch.stack(terms).mean()


def _views(x, step):
    gen = torch.Generator().manual_seed(SEED + step)
    size = CROPS[int(torch.randint(len(CROPS), (), generator=gen))]
    left = int(torch.randint(1, LENGTH-size, (), generator=gen))
    a, b = x[:, :left+size], x[:, left:]
    ma, mb = (torch.rand(*v.shape[:2], 1, generator=gen) < .5 for v in (a, b))
    return a, b, ma, mb, size


def _restore(model, net):
    names = {k.removeprefix("net_"): torch.from_numpy(v) for k, v in model.items()
             if k.startswith("net_")}
    net.load_state_dict(names, strict=True)


def _state(net, opt):
    result = {"net_"+k: p.detach().numpy().copy() for k, p in net.state_dict().items()}
    if opt is not None:
        for name, p in net.named_parameters():
            for key, value in opt.state[p].items():
                result[key+"_"+name] = value.detach().numpy().copy()
    return result


def _batches(idx):
    # Shuffle only inside the qualified prefix. Avoid losing a singleton tail.
    rows = np.random.default_rng(SEED).permutation(idx)
    chunks = list(np.split(rows, np.arange(TRAIN_BATCH, len(rows), TRAIN_BATCH)))
    if len(chunks[-1]) == 1:
        chunks[-2], chunks[-1] = chunks[-2][:-1], rows[-2:]
    return chunks


def ts_stage(prefix, stage, warm=None):
    """WARM records step 1 + expected step-2 state. COLD independently replays step 2.
    FIT always starts from seed, never from either mechanics state.
    """
    _check(stage in ("INITIAL", "WARM", "COLD", "FIT") and (stage == "COLD") == (warm is not None)
           and len(prefix.idx) >= 2, "STAGE")
    net = _initial()
    initial = _state(net, None)
    out = dict(prefix.meta, kind=np.array("S0" if stage == "INITIAL" else "S"),
               stage=np.array(stage), initial_sha=np.array(digest(initial)),
               parameters=np.array(sum(p.numel() for p in net.parameters())), updates=np.array(0))
    if stage == "INITIAL":
        return dict(out, **initial)

    opt = torch.optim.AdamW(net.parameters(), lr=LR, betas=(.9, .999), eps=1e-8, weight_decay=DECAY)
    batches = _batches(prefix.idx)
    start, stop = int(stage == "COLD"), len(batches) if stage == "FIT" else 2
    _check(stop <= len(batches), "MECHANICS_ROWS")
    if warm is not None:
        _check(warm["stage"] == "WARM" and warm["initial_sha"] == out["initial_sha"]
               and all(np.array_equal(warm[k], v) for k, v in prefix.meta.items()), "COLD_PREFIX")
        _restore(warm, net)
        for name, p in net.named_parameters():
            opt.state[p] = {k: torch.from_numpy(warm[k+"_"+name].copy())
                            for k in ("step", "exp_avg", "exp_avg_sq")}

    seen, total = 0, 0.
    for step in range(start, stop):
        x = _batch(prefix.x, batches[step])
        a, b, ma, mb, size = _views(x, step)
        opt.zero_grad(set_to_none=True)
        loss = _loss(net(a, ma)[:, -size:], net(b, mb)[:, :size])
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
        _check(torch.isfinite(loss) and grad_norm > 0, "GRADIENT")
        if step == start:
            _check(all(p.grad is not None and p.grad.count_nonzero() for p in net.parameters()),
                   "DISCONNECTED")
            out.update(first_loss=np.array(loss.item()), first_gradient=np.array(grad_norm.item()))
        opt.step()
        seen += len(x)
        total += loss.item() * len(x)
        if stage == "WARM" and step == 0:
            out.update(_state(net, opt))
    final = _state(net, opt if stage != "FIT" else None)
    _check(all(np.isfinite(v).all() for v in final.values())
           and digest(_state(net, None)) != str(out["initial_sha"]), "UPDATE")
    if stage == "WARM":
        out["expected_cold_sha"] = np.array(digest(final))
    else:
        if stage == "COLD":
            _check(digest(final) == str(warm["expected_cold_sha"]), "COLD_REPLAY")
            out["verified_cold_sha"] = warm["expected_cold_sha"].copy()
        else:
            _check(seen == len(prefix.idx), "COVERAGE")
        out.update(final)
    out.update(updates=np.array(stop-start), examples=np.array(seen), average_loss=np.array(total/seen))
    return out


def _rocket_weights(rng):
    # All 84 distinct zero-sum permutations of three +2 and six -1 weights.
    result = np.zeros((84, len(COLUMNS), 9), dtype=np.float32)
    for row, peaks in enumerate(combinations(range(9), 3)):
        count = int(2 ** rng.uniform(0, np.log2(10)))
        selected = rng.choice(len(COLUMNS), count, replace=False)
        kernel = np.full(9, -1.)
        kernel[list(peaks)] = 2.
        result[row, selected] = kernel
    return result


def _hydra_weights(rng):
    weights = rng.standard_normal((4, 8, len(COLUMNS), 9))
    weights -= weights.mean(axis=-1, keepdims=True)
    weights /= np.abs(weights).sum(axis=(2, 3), keepdims=True)
    return weights.reshape(32, len(COLUMNS), 9).astype(np.float32)


def _responses(x, weights, dilation, diff):
    if diff:
        x = x.diff(dim=1)
    # Explicit unit-stride rows so the same taps are used for a singleton or batch.
    padded = F.pad(x.transpose(1, 2), (4*dilation, 4*dilation))
    taps = padded.unfold(2, 8*dilation+1, 1)[..., ::dilation]
    features = taps.transpose(1, 2).flatten(2)
    return F.linear(features, torch.from_numpy(weights).flatten(1)).transpose(1, 2)


def _pools(response):
    n = response.shape[-1]
    positive = response > 0
    count = positive.sum(-1)
    position = torch.arange(n)
    last_false = torch.where(positive, -1, position).cummax(-1).values
    longest = (position - last_false).amax(-1)
    mean = response.relu().sum(-1) / count.clamp_min(1)
    center = torch.where(count > 0, (positive * position).sum(-1)/count.clamp_min(1), -1.)
    return torch.stack((count/n, longest, mean, center), dim=-1).flatten(1)


def _rocket(response, thresholds, dilation, i):
    v = response - torch.from_numpy(thresholds)[None, :, None]
    p = 4*dilation
    return torch.cat((_pools(v[:, i%2::2]), _pools(v[:, 1-i%2::2, p:-p])), 1)


def _hydra(response):
    v = response.reshape(len(response), 4, 8, -1)
    maxima, winners = v.max(2)
    counts = v.new_zeros(len(v), 4, 8)
    soft = counts.scatter_add(2, winners, maxima)
    hard = counts.scatter_add(2, v.argmin(2), torch.ones_like(maxima))
    return torch.cat((soft.sign()*soft.abs().sqrt(), hard.sqrt()), 2).flatten(1)


def _banks(kind):
    for diff in (False, True):
        for i, d in enumerate(DILATIONS[kind]):
            yield diff, i, d, f"{int(diff)}_{d}"


def _raw(model, x):
    kind, parts = str(model["kind"]), []
    for diff, i, d, key in _banks(kind):
        response = _responses(x, model["weights_"+key], d, diff)
        if kind == "MultiRocket":
            parts.append(_rocket(response, model["threshold_"+key], d, i))
        else:
            parts.append(_hydra(response))
    return torch.cat(parts, 1).numpy()


def _chunks(idx):
    for start in range(0, len(idx), BATCH):
        yield idx[start:start+BATCH]


def _fit_bank(prefix, kind):
    width = WIDTHS[kind]
    model = dict(prefix.meta, kind=np.array(kind), stage=np.array("FIT"),
                 updates=np.array(0), raw_width=np.array(width))
    rng = np.random.default_rng(SEED)
    for diff, _, d, key in _banks(kind):
        if kind == "HYDRA":
            model["weights_"+key] = _hydra_weights(rng)
        else:
            weights = model["weights_"+key] = _rocket_weights(rng)
            ids = model["source_"+key] = rng.choice(prefix.idx, size=84)
            q = (np.arange(1, 85) * ((np.sqrt(5)+1)/2)) % 1
            r = _responses(_batch(prefix.x, ids), weights, d, diff)
            sampled = r[torch.arange(84), torch.arange(84)].numpy()
            model["threshold_"+key] = np.array([np.quantile(row, prob)
                                                for row, prob in zip(sampled, q, strict=True)],
                                               dtype=np.float32)
    # Population moments over every eligible window without storing a wide train matrix.
    n, mean, m2 = 0, np.zeros(width), np.zeros(width)
    for ids in _chunks(prefix.idx):
        z = _raw(model, _batch(prefix.x, ids)).astype(np.float64)
        delta = z.mean(0) - mean
        m2 += len(z) * (z.var(0) + delta**2 * n / (n+len(z)))
        mean += delta * len(z) / (n+len(z))
        n += len(z)
    scale = np.sqrt(m2/n)
    _check(n == len(prefix.idx) and np.isfinite(scale).all()
           and (scale > 0).sum() >= 64, "SCALING")
    buckets = rng.permutation(width) % 64
    signs = rng.choice([-1, 1], size=width)
    projection = np.zeros((width, 64), np.float32)
    projection[np.arange(width), buckets] = signs / np.sqrt(np.bincount(buckets)[buckets])
    model.update(mean=mean, scale=scale, projection=projection)
    return model


def fit(prefix, kind):
    """Independent fit per admitted branch and year. No gradient updates for S0 or banks."""
    _check(isinstance(prefix, Prefix) and kind in ("S0", "S", *DILATIONS), "KIND")
    if kind in DILATIONS:
        return _fit_bank(prefix, kind)
    return ts_stage(prefix, "INITIAL" if kind == "S0" else "FIT")


@torch.inference_mode()
def encode(model, x, indices):
    """Mode-independent bounded batches. No aggregation across issue times."""
    idx = _indices(x, indices)
    kind = str(model["kind"])
    _check(kind in ("S0", "S", *DILATIONS) and model["seed"] == SEED
           and model["stage"] == ("INITIAL" if kind == "S0" else "FIT"), "INFERENCE")
    net = None
    if kind in ("S0", "S"):
        net = _initial().eval().requires_grad_(False)
        _restore(model, net)
    result = np.empty((len(idx), 128 if net is not None else 64), dtype=np.float32)
    for i, ids in enumerate(_chunks(idx)):
        batch = _batch(x, ids)
        if net is not None:
            out = net(batch).amax(1).numpy()
        else:
            raw = _raw(model, batch)
            active = model["scale"] > 0
            if kind == "HYDRA":
                active = active & (raw != 0)
            z = np.divide(raw - model["mean"], model["scale"],
                          out=np.zeros_like(raw), where=active)
            out = z @ model["projection"]
        result[i*BATCH:i*BATCH+len(ids)] = out
    _check(np.isfinite(result).all(), "REPRESENTATION")
    return result
