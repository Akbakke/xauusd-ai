"""Replace only the 64-column compression of a frozen v1 price bank.

The original encoder owns the raw filters, thresholds, zero handling and
scales. Only the covariance uses a mean correction. Both compressors receive
the same FP32 inputs and apply a linear projection without whitening.
"""

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.linalg.blas import dsyr, dsyrk
from threadpoolctl import threadpool_limits

from gx1.audit import native_m5_hybrid_encoders_v1 as enc


AXES, GRAM_BATCH, LIMIT = 64, 2048, 1e-6


def recipe():
    return dict(
        banks=dict(enc.WIDTHS),
        columns=AXES,
        fit="Each bank separately on the exact mature v1 TRAIN prefix. No labels.",
        operation="Same v1 scaled FP32 features @ top 64 TRAIN covariance axes. "
                  "Center covariance only, preserve HYDRA zeros, no whitening.",
        covariance="FP64 lower Gram / n minus outer product of TRAIN mean",
        solver="scipy.linalg.eigh evr, descending, largest absolute loading positive",
        min_relative_eigenvalue=1e-12,
        max_orthogonality_error_exclusive=LIMIT,
        v1_max_abs_exclusive=LIMIT,
        raw_batch=enc.BATCH,
        gram_batch=GRAM_BATCH,
        raw_passes=dict(train=2, score=1),
        cpu_threads=1,
    )


def _need(ok, why):
    if not ok:
        raise ValueError("HYBRID_COMPRESSION_" + why)


def _bind(state, prefix, x, later):
    kind = str(state["kind"])
    _need(kind in enc.WIDTHS and str(state["stage"]) == "FIT"
          and int(state["updates"]) == 0, "BANK")
    width = enc.WIDTHS[kind]
    _need(isinstance(prefix, enc.Prefix) and len(prefix.idx) > AXES
          and all(np.array_equal(state[k], v) for k, v in prefix.meta.items())
          and int(prefix.meta["last_ns"].item()) + 288 * enc.M5_NS < int(prefix.meta["cutoff_ns"])
          and later[0] > prefix.idx[-1]
          and np.array_equal(prefix.x, x[:len(prefix.x)], equal_nan=True), "PREFIX")
    allowed = set(prefix.meta) | {"kind", "stage", "updates", "raw_width", "mean", "scale", "projection"}
    for _, _, _, key in enc._banks(kind):
        allowed.add("weights_" + key)
        if kind == "MultiRocket":
            allowed.update(("threshold_" + key, "source_" + key))
            source = state["source_" + key]
            _need(source.shape == (84,) and np.isin(source, prefix.idx).all(), "THRESHOLD_SOURCE")
    _need(state.keys() == allowed and int(state["raw_width"]) == width
          and state["mean"].shape == state["scale"].shape == (width,)
          and np.isfinite(state["mean"]).all() and np.isfinite(state["scale"]).all()
          and (state["scale"] >= 0).all() and np.count_nonzero(state["scale"]) >= AXES
          and state["projection"].shape == (width, AXES)
          and state["projection"].dtype == np.float32, "STATE")
    return width


def _replay(state, x, idx, old):
    """Match enc.encode's exact batch geometry, arithmetic and sparse mask."""
    _need(old.shape == (len(idx), AXES) and old.dtype == np.float32, "REFERENCE")
    active = state["scale"] > 0
    sparse = str(state["kind"]) == "HYDRA"
    for i, ids in enumerate(enc._chunks(idx)):
        raw = enc._raw(state, enc._batch(x, ids))
        mask = active & (raw != 0) if sparse else active
        z = np.divide(raw - state["mean"], state["scale"], out=np.zeros_like(raw), where=mask)
        start = i * enc.BATCH
        error = float(np.max(np.abs(z @ state["projection"] - old[start:start + len(ids)])))
        _need(error < LIMIT, "REPLAY")
        yield start, z, error


def _fit(state, prefix, old_train, width):
    # Hold only one wide block and the lower triangle of its accumulated Gram.
    n = len(prefix.idx)
    gram = np.zeros((width, width), dtype=np.float64, order="F")
    total = np.zeros(width, np.float64)
    work = np.empty((min(n, GRAM_BATCH), width), np.float64)
    error = 0.
    for start, z, delta in _replay(state, prefix.x, prefix.idx, old_train):
        error = max(error, delta)
        i = start % GRAM_BATCH
        stop = i + len(z)
        work[i:stop] = z
        if stop == GRAM_BATCH or start + len(z) == n:
            block = work[:stop]
            total += block.sum(axis=0)
            gram = dsyrk(1., block.T, beta=1., c=gram, lower=1, overwrite_c=1)
    center = total / n
    gram /= n
    gram = dsyr(-1., center, a=gram, lower=1, overwrite_a=1)
    variance = float(np.trace(gram))
    values, vectors = eigh(gram, lower=True, overwrite_a=True, driver="evr",
                           subset_by_index=(width - AXES, width - 1))
    _need(variance > 0 and values[0] > values[-1] * 1e-12, "RANK")
    axes = vectors[:, ::-1]
    pivots = np.argmax(np.abs(axes), axis=0)
    axes *= np.sign(axes[pivots, np.arange(AXES)])
    projection = np.ascontiguousarray(axes, dtype=np.float32)
    q = projection.astype(np.float64)
    orthogonality = float(np.abs(q.T @ q - np.eye(AXES)).max())
    _need(orthogonality < LIMIT, "ORTHOGONALITY")
    ck = dict(prefix.meta, kind=state["kind"].copy(), state_sha=np.array(enc.digest(state)),
              center=center, eigenvalues=values[::-1].copy(), projection=projection,
              total_variance=np.array(variance))
    return ck, error, orthogonality


def project(state, ck, x, indices):
    """Replay with the fitted axes and the bound, unmodified v1 encoder."""
    _need(str(ck["state_sha"]) == enc.digest(state)
          and ck["projection"].shape == state["projection"].shape, "BINDING")
    with threadpool_limits(1):
        return enc.encode(dict(state, projection=ck["projection"]), x, indices)


def _fraction(z, variance):
    # Sum of population variances in the actual stored 64 coordinates.
    mean = z.mean(0, dtype=np.float64)
    moment = np.einsum("ij,ij->", z, z, dtype=np.float64) / len(z)
    return float((moment - mean @ mean) / variance)


@torch.inference_mode()
def fit_project(state, prefix, x, later_indices, old_train, old_score):
    """Caller binds the later UTC clock. No score values enter the fitted state."""
    later = enc._indices(x, later_indices)
    width = _bind(state, prefix, x, later)
    original = enc.digest(state)
    with threadpool_limits(1):
        _need(torch.get_num_threads() == 1 and GRAM_BATCH % enc.BATCH == 0, "RUNTIME")
        ck, train_error, orthogonality = _fit(state, prefix, old_train, width)
        frozen = enc.digest(ck)
        train = project(state, ck, prefix.x, prefix.idx)
        score = np.empty((len(later), AXES), np.float32)
        score_error = 0.
        for start, z, error in _replay(state, x, later, old_score):
            score_error = max(score_error, error)
            score[start:start + len(z)] = z @ ck["projection"]
        _need(np.isfinite(score).all() and original == enc.digest(state)
              and frozen == enc.digest(ck), "FROZEN")
        variance = float(ck["total_variance"])
        pca = _fraction(train, variance)
        old = _fraction(old_train, variance)
        _need(0 <= old <= pca + LIMIT and pca <= 1 + LIMIT
              and abs(pca - ck["eigenvalues"].sum()/variance) < LIMIT, "VARIANCE")
    proof = dict(kind=str(state["kind"]), state_sha=original, checkpoint_sha=frozen,
                 train_rows=len(train), score_rows=len(score), raw_width=width,
                 last_train_ns=int(prefix.meta["last_ns"].item()),
                 cutoff_ns=int(prefix.meta["cutoff_ns"]),
                 train_max_abs=train_error, score_max_abs=score_error,
                 v1_variance_fraction=old, pca_variance_fraction=pca,
                 orthogonality_error=orthogonality)
    return train, score, ck, proof
