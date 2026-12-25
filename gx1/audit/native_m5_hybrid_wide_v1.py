"""Uncompressed v1 price-bank controls on mature TRAIN, CPU only.

Recover the exact pre-projection values once per bank. A tuple of banks
can share their saved FP32 columns without allocating another full copy.
The readout uses v1 units, masks, prior, ridge, solver and convergence
checks. Only the numerical coordinates of the optimizer change.
"""

import numpy as np
import torch
from scipy.linalg import cholesky, solve_triangular
from scipy.linalg.blas import dsyrk
from threadpoolctl import threadpool_limits

from gx1.audit import native_m5_hybrid_compression_v1 as compression
from gx1.audit import native_m5_hybrid_encoders_v1 as enc
from gx1.audit import native_m5_hybrid_v1 as model


ROWS, COLS = 2048, 64
MAX_FIT, MAX_SCORE = 212420, 70943
MAX_WIDTH = 128 + 2016 + 512


def recipe():
    return dict(
        banks=dict(enc.WIDTHS), compression=None, projection_replay_max_abs_exclusive=compression.LIMIT,
        input="All scaled v1 FP32 features before projection. Keep zero mask and constant columns.",
        fit="Same full TRAIN centering and population SD as v1, then one exact mask per head.",
        solver="v1 L-BFGS-B from zero on v=L.T @ beta. Lower L from Cholesky of initial "
               "Hessian ridge*I + prior*(1-prior)*Z.T@Z/n on this head's rows. "
               "Loss and ridge always evaluated in original beta coordinates.",
        heads=list(model.HEADS), ridge=model.RIDGE, max_steps=model.MAX_STEPS,
        max_gradient_exclusive=1e-5, min_class=100, min_weeks=8,
        cpu_threads=1, raw_batch=enc.BATCH, row_batch=ROWS, stat_columns=COLS,
        max_rows=MAX_FIT, max_later=MAX_SCORE, max_width=MAX_WIDTH,
        max_design_bytes=MAX_FIT * MAX_WIDTH * 8,
    )


def _need(ok, why):
    if not ok:
        raise ValueError("HYBRID_WIDE_" + why)


@torch.inference_mode()
def project(state, prefix, x, ix, old_train, old_score):
    """Remove only the projection. Require v1 reconstruction on every row."""
    later = enc._indices(x, ix)
    width = compression._bind(state, prefix, x, later)
    _need(len(prefix.idx) <= MAX_FIT and len(later) <= MAX_SCORE, "BUDGET")
    frozen = enc.digest(state)

    def recover(features, idx, old):
        result = np.empty((len(idx), width), np.float32)
        worst = 0.
        for start, z, error in compression._replay(state, features, idx, old):
            _need(np.isfinite(z).all(), "BANK")
            result[start:start + len(z)] = z
            worst = max(worst, error)
        return result, worst

    with threadpool_limits(1):
        _need(torch.get_num_threads() == 1, "THREADS")
        train, a = recover(prefix.x, prefix.idx, old_train)
        score, b = recover(x, later, old_score)
    _need(frozen == enc.digest(state), "FROZEN")
    return train, score, dict(
        kind=str(state["kind"]), state_sha=frozen, raw_width=width,
        active_columns=int(np.count_nonzero(state["scale"])),
        train_rows=len(train), score_rows=len(score), train_max_abs=a, score_max_abs=b,
        train_bytes=train.nbytes, score_bytes=score.nbytes,
        last_train_ns=int(prefix.meta["last_ns"].item()), cutoff_ns=int(prefix.meta["cutoff_ns"]),
    )


def replay_projection(z, projection):
    """Recreate either frozen 64-column control at its original batch geometry."""
    _need(z.ndim == 2 and z.dtype == projection.dtype == np.float32
          and projection.shape == (z.shape[1], 64), "PROJECTION")
    out = np.empty((len(z), 64), np.float32)
    with threadpool_limits(1, "blas"):
        for i in range(0, len(z), enc.BATCH):
            out[i:i + enc.BATCH] = z[i:i + enc.BATCH] @ projection
    _need(np.isfinite(out).all(), "CONTROL")
    return out


def _parts(x):
    banks = (x,) if isinstance(x, np.ndarray) else tuple(x)
    _need(banks and all(isinstance(v, np.ndarray) and v.ndim == 2
                        and v.dtype in (np.float32, np.float64) and v.shape[1] > 0
                        and len(v) == len(banks[0]) for v in banks), "INPUT")
    n, width = len(banks[0]), sum(v.shape[1] for v in banks)
    _need(0 < n <= MAX_FIT and width <= MAX_WIDTH, "BUDGET")
    return banks, n, width


def _stats(parts):
    # The v1 population SD can otherwise create a second full FP64 temporary.
    stats = [model.standardized(v[:, i:i + COLS]) for v in parts
             for i in range(0, v.shape[1], COLS)]
    return tuple(np.concatenate(a) for a in zip(*stats, strict=True))


def _block(parts, select, dest):
    col = 0
    for v in parts:
        dest[:, col:col + v.shape[1]] = v[select]
        col += v.shape[1]


def gradients(x, state):
    """Same initial raw-design loss and mask check as the v1 experiment."""
    parts, n, width = _parts(x)
    y, mask = model.labels(state)
    _need(n == len(y), "ROWS")
    with threadpool_limits(1), torch.enable_grad():
        offset = torch.logit(torch.from_numpy(model.prior(state)))
        logits = offset.repeat(n, 1).requires_grad_()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, torch.from_numpy(y).double(), reduction="none")
        value = (loss * torch.from_numpy(mask)).sum(0) / torch.from_numpy(mask.sum(0))
        value.sum().backward()
        _need(np.array_equal(logits.grad.numpy() != 0, mask), "MASK")
        g = torch.zeros((width, len(model.HEADS)), dtype=torch.float64)
        work = np.empty((min(n, ROWS), width), np.float64)
        for i in range(0, n, ROWS):
            sl = slice(i, min(n, i + ROWS))
            block = work[:sl.stop-i]
            _block(parts, sl, block)
            g += torch.from_numpy(block).T @ logits.grad[sl]
        _need(torch.isfinite(g).all() and (g.abs().sum(0) > 0).all(), "GRADIENT")
        return dict(initial_loss=value.detach().tolist(), gradient=g.norm(dim=0).tolist(),
                    support=mask.sum(0).tolist())


def _design(parts, indices, mu, sd):
    # Only one supported head's matrix lives at once.
    design = np.empty((len(indices), len(mu)), np.float64)
    for i in range(0, len(indices), ROWS):
        block = design[i:i + ROWS]
        _block(parts, indices[i:i + ROWS], block)
        block -= mu
        block /= sd
    return design


def _factor(design, prior):
    width = design.shape[1]
    h = np.zeros((width, width), np.float64, order="F")
    weight = prior * (1 - prior) / len(design)
    for i in range(0, len(design), ROWS):
        h = dsyrk(weight, design[i:i + ROWS].T, beta=1., c=h, lower=1, overwrite_c=1)
    h[np.diag_indices(width)] += model.RIDGE
    return cholesky(h, lower=True, overwrite_a=True)


def _solve(design, truth, prior, offset):
    L = _factor(design, prior)
    start = np.zeros(design.shape[1], np.float64)

    def unpack(v):
        return solve_triangular(L, v, lower=True, trans="T", check_finite=False)

    def objective(v):
        loss, gradient = model.binary_objective(unpack(v), design, truth, offset)
        return loss, solve_triangular(L, gradient, lower=True, check_finite=False)

    v, proof = model.solve(objective, start)
    beta = unpack(v)
    # Verify stationarity and the actual improvement in original v1 units.
    final, gradient = model.binary_objective(beta, design, truth, offset)
    initial, first = model.binary_objective(start, design, truth, offset)
    raw = float(np.abs(gradient).max())
    _need(final == proof["final"] < initial == proof["initial"]
          and raw < 1e-5 and np.isfinite(beta).all(), "STATIONARITY")
    return beta, dict(proof, conditioned_initial_gradient=proof["initial_gradient"],
                      conditioned_max_gradient=proof["max_gradient"],
                      initial_gradient=float(np.linalg.norm(first)), max_gradient=raw)


def readout(tr, state_labels, issue):
    """Return the same coefficient schema and trace fields as model.readout."""
    parts, n, width = _parts(tr)
    y, use = model.labels(state_labels)
    _need(n > width and n == len(y) == len(issue) and issue.dtype == np.int64
          and np.all(np.diff(issue) > 0), "DESIGN")
    base = model.prior(state_labels)
    offset = np.log(base) - np.log1p(-base)
    beta = np.zeros((width, len(model.HEADS)))
    weeks = (issue // model.DAY + 3) // 7
    traces = {}
    with threadpool_limits(1, "blas"):
        mu, sd = _stats(parts)
        for k, head in enumerate(model.HEADS):
            ids = np.flatnonzero(use[:, k])
            truth = y[ids, k]
            supported = len(ids) > width and all(
                v.sum() >= 100 and len(np.unique(weeks[ids[v]])) >= 8 for v in (truth, ~truth))
            trace = traces[head] = dict(n=len(ids), positive=int(truth.sum()),
                                        prior=float(base[k]), reserve=not supported)
            if supported:
                beta[:, k], proof = _solve(_design(parts, ids, mu, sd), truth, base[k], offset[k])
                trace.update(proof)
    return dict(mu=mu, sd=sd, offset=offset, beta=beta, prior=base), traces


def predict(x, ck):
    parts, n, width = _parts(x)
    _need(ck["beta"].shape == (width, len(model.HEADS)), "PREDICT")
    q = np.empty((n, len(model.HEADS)), np.float64)
    work = np.empty((min(n, ROWS), width), np.float64)
    with threadpool_limits(1, "blas"):
        for i in range(0, n, ROWS):
            sl = slice(i, min(n, i + ROWS))
            block = work[:sl.stop-i]
            _block(parts, sl, block)
            q[sl] = model.predict(block, ck)[0]
    return q, model.law(q)
