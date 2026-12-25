"""Original TS2Vec architecture for bounded, chronological GX1 research.
Method and defaults: https://github.com/zhihanyue/ts2vec (models and ts2vec.py).
The optional masked price reconstruction is a separate GX1 intervention.
No outcome, training boundary selection, artifact publication or launch authority.
"""
import os
from hashlib import sha256

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel

from gx1.audit import native_m5_hybrid_encoders_v1 as price


SEED, BATCH = price.SEED, price.TRAIN_BATCH
WIDTH, OUTPUT, DEPTH, DROP, EVAL_BATCH = 64, 320, 10, .1, 128
LENGTHS = (96, 192)
COMPACT = (16, 5, 128)
OFFSETS = np.arange(-11, 1, dtype=np.int64)


def recipe():
    return dict(
        origin="https://github.com/zhihanyue/ts2vec", seed=SEED, batch=BATCH,
        length=list(LENGTHS), widths=[WIDTH]*DEPTH+[OUTPUT], kernel=3,
        compact="Same full residual architecture with 5 hidden 16-channel blocks and a final "
                "projected residual block of width 128. Same batches, views, binomial masks, "
                "dropout rate and step seeds. Activation masks differ in channel count.",
        dilations=[2**i for i in range(DEPTH+1)], dropout=DROP,
        architecture="Two pre-activation GELU convolutions per residual block. "
                     "Final 1x1 projected skip. Center tap only when dilation >= sequence length.",
        objective="Aligned overlaps sampled uniformly from 2..L, independent left and right "
                  "extensions, per-example shift, independent Bernoulli(.5) masks after projection. "
                  "Equal instance and temporal log-softmax losses, unit zero, dyadic max hierarchy.",
        optimizer="AdamW", lr=price.LR, weight_decay=price.DECAY, betas=[.9,.999], eps=1e-8,
        epochs=1, inference_batch=EVAL_BATCH, precision="FP32, deterministic, no TF32",
        average="SWA of initial encoder and every optimizer step. No BN. Eval dropout off.",
        adaptations="B32, fixed TRAIN row permutation, retain final partial batch, per-step local "
                    "NumPy and PyTorch seeds seed+step. Reject nonfinite observations instead of padding.",
        market="Separate intervention only. Add unit-weight mean squared reconstruction error of "
               "the first seven historical price channels at t. Exclude location on zero span. "
               "The encoder sees the closed history with the entire last observation masked.",
        diagnostics="Positions t-11 to t. Paired latent gradients and observed input gradients "
                    "are separate. Masked reconstruction is counted separately from both views.")


def _need(value, reason):
    if not value:
        raise ValueError("GX1_ORIGINAL_TS_" + reason)


def _linear_conv(layer, x):
    """Evaluate the same channel-first convolution using one GEMM on closed windows."""
    v = x.transpose(1, 2)
    n = v.size(1)
    d = layer.dilation[0]
    if layer.kernel_size == (1,):
        weight = layer.weight[..., 0]
    elif d >= n:
        weight = layer.weight[..., 1].contiguous()
    else:
        pad = v.new_zeros((v.size(0), d, v.size(2)))
        before = torch.cat((pad, v[:, :-d]), 1)
        after = torch.cat((v[:, d:], pad), 1)
        v = torch.cat((before, v, after), -1)
        weight = layer.weight.transpose(1, 2).reshape(layer.out_channels, -1)
    return F.linear(v, weight, layer.bias).transpose(1, 2)


def _conv(layer, x):
    if x.is_cuda:
        return _linear_conv(layer, x)
    # For length L and d>=L all off-center taps multiply zero padding.
    # Slicing the original trainable weight retains zero gradients at those taps.
    if layer.dilation[0] >= x.size(-1):
        return F.conv1d(x, layer.weight[:, :, 1:2].contiguous(), layer.bias)
    return layer(x)


class _Residual(nn.Module):
    def __init__(self, level, width=WIDTH, depth=DEPTH, output=OUTPUT):
        super().__init__()
        dilation = 2**level
        dim = output if level == depth else width
        self.a = nn.Conv1d(width, dim, 3, padding=dilation, dilation=dilation)
        self.b = nn.Conv1d(dim, dim, 3, padding=dilation, dilation=dilation)
        self.skip = nn.Conv1d(width, dim, 1) if level == depth else nn.Identity()

    def forward(self, x):
        z = _conv(self.a, F.gelu(x))
        skip = _conv(self.skip, x) if isinstance(self.skip, nn.Conv1d) else x
        return skip + _conv(self.b, F.gelu(z))


class _Network(nn.Module):
    def __init__(self, channels, compact=False):
        super().__init__()
        width, depth, self.output = COMPACT if compact else (WIDTH, DEPTH, OUTPUT)
        self.project = nn.Linear(channels, width)
        self.blocks = nn.Sequential(*(_Residual(i, width, depth, self.output) for i in range(depth+1)))
        self.dropout = nn.Dropout(DROP)

    def forward(self, x, mask=None):
        z = self.project(x)
        if mask is not None:
            z = z * mask.unsqueeze(-1)
        return self.dropout(self.blocks(z.transpose(1,2))).transpose(1,2)


def _device(device):
    d = torch.device(device)
    _need(d.type in ("cpu","cuda") and torch.get_default_dtype() == torch.float32
          and not torch.is_autocast_enabled(d.type), "PRECISION")
    if d.type == "cuda":
        _need(torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
              and torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
              and not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
              and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
              and d.index in (None, 0) and torch.cuda.current_device() == 0, "CUDA_RUNTIME")
    return d


def _rows(x, idx, length):
    idx = np.asarray(idx)
    _need(length in LENGTHS and x.ndim == 2 and x.shape[1] > 0 and x.dtype == np.float32
          and idx.dtype == np.int64 and idx.ndim == 1 and len(idx) > 0
          and idx[0] >= length and idx[-1] < len(x) and (np.diff(idx)>0).all(), "ROWS")
    return idx


def _windows(x, idx, length, device):
    z = x[idx[:,None] + np.arange(1-length, 1)]
    _need(np.isfinite(z).all(), "INPUT")
    return torch.from_numpy(z).to(device)


def _views(x, step, proof=None):
    # Shift both views together for each series. The overlap is the suffix of
    # one and the prefix of the other, never aligned by relative batch position.
    n, length, _ = x.shape
    rng = np.random.default_rng(SEED+step)
    k = int(rng.integers(2, length+1))
    begin = int(rng.integers(length-k+1))
    end = begin+k
    low, high = int(rng.integers(begin+1)), int(rng.integers(end, length+1))
    shift = rng.integers(-low, length-high+1, size=n)
    if proof is not None:
        proof.update(np.array([step, n, length, k, begin, end, low, high], np.int64).tobytes())
        proof.update(shift.tobytes())
    def crop(start, stop):
        origin = shift + start
        indices = origin[:,None] + np.arange(stop-start)
        visible = rng.binomial(1, .5, size=indices.shape).astype(bool)
        if proof is not None:
            proof.update(visible.tobytes())
        v = x[torch.arange(n,device=x.device)[:,None], torch.from_numpy(indices).to(x.device)]
        return v.requires_grad_(), torch.from_numpy(visible).to(x.device), origin
    return crop(low, end), crop(begin, high), k


def _aligned_loss(a, b):
    # Exclude self and read the two matched diagonals directly, without CUDA NLLLoss.
    n = a.size(1)
    joined = torch.cat((a,b), 1)
    score = joined @ joined.transpose(1,2)
    score.diagonal(dim1=1,dim2=2).fill_(-torch.inf)
    logp = F.log_softmax(score, dim=-1)
    return -.5*(logp.diagonal(n, 1, 2).mean() + logp.diagonal(-n, 1, 2).mean())


def _hierarchy(a, b):
    losses = []
    while True:
        u = _aligned_loss(a.transpose(0,1), b.transpose(0,1))
        if a.shape[1] == 1:
            losses.append(.5*u)
            return torch.stack(losses).mean()
        losses.append(.5*(u+_aligned_loss(a,b)))
        a, b = (F.max_pool1d(z.transpose(1,2), 2).transpose(1,2) for z in (a,b))


def _market(net, head, x):
    # Mask the whole endpoint. No intrabar values from t may predict one another.
    visible = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
    visible[:, -1] = False
    target = x[:, -1, :7].detach()
    known = torch.ones_like(target, dtype=torch.bool)
    known[:, 6] = x[:, -1, 9] == 1
    latent = net(x.requires_grad_(), visible)[:, -1]
    latent.retain_grad()
    err = (head(latent) - target).square()
    return (err * known).sum()/known.sum(), latent


def _arrays(module, prefix):
    return {prefix+k: v.detach().cpu().numpy().copy() for k,v in module.state_dict().items()}


def _load(module, state, prefix):
    params = {k[len(prefix):]: torch.from_numpy(v) for k,v in state.items() if k.startswith(prefix)}
    module.load_state_dict(params, strict=True)


def _save(net, avg, head, opt=None):
    out = _arrays(avg.module, "net_")
    out["saved_count"] = np.array(int(avg.n_averaged))
    if head is not None:
        out.update(_arrays(head, "head_"))
    if opt is not None:
        out.update(_arrays(net, "live_"))
        for i, p in enumerate(opt.param_groups[0]["params"]):
            for key, v in opt.state[p].items():
                out[f"adam_{i}_{key}"] = v.detach().cpu().numpy().copy()
    return out


def _restore(warm, out, net, avg, head, opt):
    _need(warm["mode"] == "WARM" and warm["saved_count"] == 2
          and all(np.array_equal(warm[k],v) for k,v in out.items() if k != "mode"), "COLD_BINDING")
    _load(net, warm, "live_")
    _load(avg.module, warm, "net_")
    avg.n_averaged.fill_(int(warm["saved_count"]))
    if head is not None:
        _load(head, warm, "head_")
    for i,p in enumerate(opt.param_groups[0]["params"]):
        opt.state[p] = {k: torch.from_numpy(warm[f"adam_{i}_{k}"].copy()).to("cpu" if k == "step" else p.device)
                        for k in ("step", "exp_avg", "exp_avg_sq")}


def _contact(view, z, origin, positions):
    x, mask, start = view
    indices = positions[None,None,:] - np.stack((start,origin))[:,:,None]
    original, hidden = torch.from_numpy(indices).to(x.device).unbind(0)
    def match(values, idx):
        observed = (idx >= 0) & (idx < values.size(1))
        return (values.gather(1,idx.clamp(0,values.size(1)-1)) & observed).sum(0)
    return torch.stack((match(mask,original), match((z.grad!=0).any(-1),hidden),
                        match((x.grad!=0).any(-1),original)))


def stage(x, idx, *, length, mode, device, warm=None, market=False, compact=False):
    """idx is the integrator's mature TRAIN prefix on the raw M5 axis."""
    idx = _rows(x, idx, length)
    d = _device(device)
    _need(len(idx) >= 2 and mode in ("INITIAL","WARM","COLD","FIT")
          and (mode == "COLD") == (warm is not None) and type(market) is bool
          and type(compact) is bool and not (compact and market), "MODE")
    fragment = np.ascontiguousarray(x[idx[0]+1-length:idx[-1]+1])
    _need(np.isfinite(fragment).all(), "PREFIX")
    if market:
        _need(x.shape[1] >= 10 and np.isin(x[idx,9], [0.,1.]).all(), "MARKET_CHANNELS")
    with torch.random.fork_rng(devices=[0] if d.type == "cuda" else []):
        torch.random.default_generator.manual_seed(SEED)
        net = _Network(x.shape[1], compact).to(d)
        head = nn.Linear(OUTPUT,7).to(d) if market else None
        avg = AveragedModel(net)
        avg.update_parameters(net)
        out = dict(mode=np.array(mode), market=np.array(market), seed=np.array(SEED),
                   compact=np.array(compact), output=np.array(net.output),
                   length=np.array(length), channels=np.array(x.shape[1]), train_rows=np.array(len(idx)),
                   input_sha=np.array(sha256(memoryview(fragment)).hexdigest()),
                   index_sha=np.array(price.digest(dict(idx=idx))),
                   initial_sha=np.array(price.digest(_arrays(net, "net_"))),
                   parameters=np.array(sum(p.numel() for p in net.parameters())),
                   decoder_parameters=np.array(0 if head is None else sum(p.numel() for p in head.parameters())))
        if mode == "INITIAL":
            out.update(_save(net, avg, head))
            out.update(updates=np.array(0), examples=np.array(0), swa_count=np.array(1))
            return out
        return _train(x, idx, net, avg, head, warm, out, mode, d, length)


def _train(x, idx, net, avg, head, warm, out, mode, device, length):
    params = list(net.parameters()) + ([] if head is None else list(head.parameters()))
    opt = torch.optim.AdamW(params, lr=price.LR, weight_decay=price.DECAY, betas=(.9,.999), eps=1e-8)
    batches = price._batches(idx)
    start, stop = int(mode=="COLD"), len(batches) if mode=="FIT" else 2
    _need(stop <= len(batches), "STEPS")
    if warm is not None:
        _restore(warm, out, net, avg, head, opt)
    nr, totals = 0, np.zeros(3)
    direct = np.zeros(12, np.int64)
    contact = torch.zeros((2,3,12), dtype=torch.int64, device=device)
    market_grad = torch.zeros(2, dtype=torch.int64, device=device)
    rng = torch.cuda.default_generators[0] if device.type=="cuda" else torch.random.default_generator
    positions = length-1 + OFFSETS
    proof = sha256()
    for step in range(start, stop):
        rng.manual_seed(SEED+step)
        rows = batches[step]
        z = _windows(x, rows, length, device)
        proof.update(rows.tobytes())
        a, b, k = _views(z, step, proof)
        opt.zero_grad(set_to_none=True)
        left = net(a[0], a[1])[:, -k:]
        right = net(b[0], b[1])[:, :k]
        left.retain_grad()
        right.retain_grad()
        contrast = _hierarchy(left,right)
        recon = contrast.new_zeros(())
        if head is not None:
            recon, latent = _market(net, head, z)
        loss = contrast + recon
        loss.backward()
        norm = nn.utils.get_total_norm([p.grad for p in params], error_if_nonfinite=True)
        values = torch.stack([loss.detach(),contrast.detach(),recon.detach(),norm]).cpu().numpy()
        _need(np.isfinite(values).all() and values[-1] > 0, "GRADIENT")
        with torch.no_grad():
            origin = b[2]
            direct += ((positions >= origin[:,None]) & (positions < origin[:,None]+k)).sum(0)
            contact[0] += _contact(a,left,origin,positions)
            contact[1] += _contact(b,right,origin,positions)
            if head is not None:
                market_grad[0] += (latent.grad!=0).any(-1).sum()
                market_grad[1] += (z.grad[:, -1]!=0).any(-1).sum()
            if step == start:
                out.update(first_loss=np.array(values[0]), first_gradient=np.array(values[3]))
        opt.step()
        avg.update_parameters(net)
        nr += len(rows)
        totals += values[:3].astype(np.float64)*len(rows)
        if mode == "WARM" and step == 0:
            out.update(_save(net,avg,head,opt))
    final = _save(net,avg,head,opt if mode!="FIT" else None)
    _need(all(np.isfinite(v).all() for v in final.values())
          and price.digest(_arrays(avg.module,"net_")) != str(out["initial_sha"]), "UPDATE")
    if mode == "WARM":
        out["expected_cold_sha"] = np.array(price.digest(final))
    else:
        if mode == "COLD":
            _need(price.digest(final) == str(warm["expected_cold_sha"]), "COLD_REPLAY")
            out["verified_cold_sha"] = warm["expected_cold_sha"].copy()
        else:
            _need(nr == len(idx), "COVERAGE")
        out.update(final)
    counters = contact.cpu().numpy()
    visible, hidden, reached = (counters[:,j].copy() for j in range(3))
    _need((hidden <= direct).all() and (reached <= visible).all(), "CONTACT")
    if head is not None:
        _need(market_grad[0] > 0 and market_grad[1] == 0, "MASKED_RECONSTRUCTION")
    out.update(updates=np.array(stop-start), examples=np.array(nr), last_loss=np.array(values[0]),
               last_gradient=np.array(values[-1]), loss=np.array(totals[0]/nr), swa_count=np.array(int(avg.n_averaged)),
               contrastive_loss=np.array(totals[1]/nr), reconstruction_loss=np.array(totals[2]/nr),
               views_sha=np.array(proof.hexdigest()), direct=direct, visible=visible,
               hidden_grad=hidden, input_grad=reached,
               market_grad=np.array(int(market_grad[0])), masked_input_grad=np.array(int(market_grad[1])))
    return out


@torch.inference_mode()
def encode(state, x, idx, *, length, device, outputs=("last","pool","initial")):
    """Three bounded 320-vectors, no dropout and no cross-issue statistics."""
    d = _device(device)
    idx = _rows(x, idx, length)
    _need(outputs and len(set(outputs)) == len(outputs) and set(outputs) <= {"last","pool","initial"},
          "OUTPUT_NAMES")
    _need(state["mode"] in ("INITIAL","FIT") and state["seed"] == SEED
          and state["length"] == length and state["channels"] == x.shape[1]
          and state["swa_count"] == state["saved_count"] == state["updates"]+1, "INFERENCE")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        initial = _Network(x.shape[1], bool(state["compact"])).eval()
        _need(price.digest(_arrays(initial,"net_")) == state["initial_sha"]
              and initial.output == state["output"], "INITIAL")
        if "initial" in outputs:
            initial.to(d)
        if "last" in outputs or "pool" in outputs:
            trained = _Network(x.shape[1], bool(state["compact"])).eval()
            _load(trained,state,"net_")
            trained.to(d)
    out = {k:np.empty((len(idx),initial.output), np.float32) for k in outputs}
    for i in range(0,len(idx),EVAL_BATCH):
        take = slice(i,i+EVAL_BATCH)
        batch = _windows(x,idx[take],length,d)
        if "last" in outputs or "pool" in outputs:
            learned = trained(batch)
            if "last" in outputs:
                out["last"][take] = learned[:, -1].contiguous().cpu().numpy()
            if "pool" in outputs:
                out["pool"][take] = learned.amax(1).cpu().numpy()
        if "initial" in outputs:
            out["initial"][take] = initial(batch)[:, -1].contiguous().cpu().numpy()
    _need(all(np.isfinite(v).all() for v in out.values()), "OUTPUT")
    return out
