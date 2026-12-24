"""Ex-post within-year partial correlation on matched TRAIN windows."""

import numpy as np

from gx1.audit import native_m5_post_hit_ten_blocks_v1 as blocks


def partial(x, y, controls, years, slots, weights):
    """Project out four common controls after removing each year's own mean per draw."""
    arrays = x, y, controls, years, slots, weights
    blocks.need(
        all(isinstance(v, np.ndarray) and v.dtype.kind in "biuf" and np.isfinite(v).all() for v in arrays)
        and x.ndim == 1
        and x.shape == y.shape == years.shape == slots.shape
        and controls.shape == (len(x), 4)
        and years.dtype.kind in "iu"
        and slots.dtype.kind in "iu"
        and weights.ndim == 2
        and len(weights)
        and (weights >= 0).all()
        and ((slots >= 0) & (slots < weights.shape[1])).all(),
        "SEMIVAR_INPUT",
    )
    if not len(x):
        return None

    data = np.column_stack((controls, x, y)).astype(np.float64)
    gram = np.zeros((len(weights) + 1, 6, 6))
    for year in np.unique(years):
        take = years == year
        cols, ids = np.unique(slots[take], return_inverse=True)
        # Translate before forming moments to avoid cancellation for large annual offsets.
        a = data[take]
        a -= a[0].copy()
        a -= a.mean(0)
        data[take] = a
        v = np.column_stack((np.ones(len(a)), a))
        moments = np.column_stack([np.bincount(ids, u * w) for u in v.T for w in v.T])
        # The first matrix is the unweighted sample. Remaining matrices are paired draws.
        raw = np.vstack((moments.sum(0), weights[:, cols] @ moments)).reshape(-1, 7, 7)
        mass = raw[:, :1, :1]
        if not (mass > 0).all():
            return None
        gram += raw[:, 1:, 1:] - raw[:, 1:, :1] * raw[:, :1, 1:] / mass

    # Use common units for numerical stability. Keep all controls and reject singular draws.
    scale = np.linalg.norm(data, axis=0)
    if not (scale > 0).all() or not np.isfinite(scale).all():
        return None
    gram /= scale[:, None] * scale[None, :]
    zz, zw = gram[:, :4, :4], gram[:, :4, 4:]
    tol = len(x) * np.finfo(float).eps
    if not np.isfinite(gram).all() or (np.linalg.eigvalsh(zz)[:, 0] <= tol).any():
        return None
    residual = gram[:, 4:, 4:] - zw.transpose(0, 2, 1) @ np.linalg.solve(zz, zw)
    variances = residual.diagonal(axis1=1, axis2=2)
    if not np.isfinite(residual).all() or not (variances > tol).all():
        return None
    rho = residual[:, 0, 1] / np.sqrt(variances.prod(1))

    # Independent point check on the original rows. No coefficients leave this diagnostic.
    data /= scale
    z, w = data[:, :4], data[:, 4:]
    beta, _, rank, _ = np.linalg.lstsq(z, w, rcond=None)
    if rank != 4:
        return None
    u, v = (w - z @ beta).T
    denominator = np.linalg.norm(u) * np.linalg.norm(v)
    if not np.isfinite(denominator) or denominator <= 0:
        return None
    check = (u @ v) / denominator
    blocks.need(abs(rho[0] - check) <= 1e-10, "SEMIVAR_PARTIAL_PARITY")
    return blocks.summary(rho[0], rho[1:], test=False)
