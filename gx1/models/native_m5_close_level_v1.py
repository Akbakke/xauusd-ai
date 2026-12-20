"""A strictly past, forecast-only reference for the +60 conditional side."""

import numpy as np
from gx1.models import native_m5_post_hit_v1 as path

need = path.need
MINUTE = 60_000_000_000
WEEK = 7 * 24 * 60 * MINUTE
AT = path.risk.HORIZONS.index(60)


def gap_from_history(issue, issued, residual):
    """Average the *raw* side residual on [t-7d,t). Use no observed outcomes.

    Pass the previous week of raw history on restart. A scheduled closure
    makes a forecast ineligible as history even if a logit was calculated.
    """
    need(
        issue.ndim == 1
        and issue.dtype == np.int64
        and len(issue) > 0
        and issue[0] > WEEK
        and (np.diff(issue) > 0).all()
        and (issue % (5 * MINUTE) == 0).all()
        and issued.shape == residual.shape == issue.shape
        and issued.dtype == bool
        and residual.dtype == np.float64
        and np.isfinite(residual).all(),
        "LEVEL_CLOCK",
    )
    start = np.searchsorted(issue, issue - WEEK)
    seen = np.r_[0, issued.cumsum()]
    count = seen[:-1] - seen[start]
    acc = np.r_[0.0, np.where(issued, residual, 0.0).cumsum()]
    drift = np.divide(
        acc[:-1] - acc[start], count, out=np.zeros_like(residual), where=count > 0
    )
    need(np.isfinite(drift).all(), "LEVEL_REFERENCE")
    return drift, count


def replace_side(probs, gap):
    """Keep equality and all non-directional probability mass at this lead."""
    need(
        probs.shape == (len(gap), 3)
        and gap.ndim == 1
        and np.isfinite(gap).all()
        and np.isfinite(probs).all()
        and (probs >= 0).all()
        and np.allclose(probs.sum(1), 1, atol=1e-12, rtol=0),
        "LEVEL_MASS",
    )
    sides = np.stack([gap, -gap], 1)
    p = np.exp(-np.logaddexp(0.0, -sides))
    corrected = np.c_[probs[:, 0], probs[:, 1:].sum(1, keepdims=True) * p]
    need(
        np.array_equal(probs[:, 0], corrected[:, 0])
        and np.allclose(corrected.sum(1), 1, atol=1e-12, rtol=0),
        "LEVEL_EQUAL",
    )
    return corrected


def forecast(issue, issued, raw, prior, probs):
    """Only the close gap changes. Threshold and raw INITIAL prior stay fixed."""
    need(
        np.isfinite(prior) and raw.shape == issue.shape and raw.dtype == np.float64,
        "LEVEL_RAW",
    )
    need(
        probs.shape == (len(issue), 3)
        and (probs[:, 1:] > 0).all()
        and np.allclose(
            np.log(probs[:, 1]) - np.log(probs[:, 2]), raw, atol=1e-12, rtol=0
        ),
        "LEVEL_LOG_ODDS",
    )
    drift, count = gap_from_history(issue, issued, raw - prior)
    fixed = raw - drift
    updated = replace_side(probs, fixed)
    updated[drift == 0] = probs[drift == 0]
    return fixed, updated, drift, count


def without_direct_global(raw, probs, components):
    """Suppress the direct global term in the +60 log odds only.

    The same issue's actual LayerNorm statistics and GELU gates are fixed.
    Indirect context in the base and fused branches is retained.
    """
    need(
        raw.ndim == 1
        and raw.dtype == np.float64
        and np.isfinite(raw).all()
        and components.shape == (len(raw), 5)
        and components.dtype == np.float64
        and np.isfinite(components).all()
        and probs.shape == (len(raw), 3)
        and (probs[:, 1:] > 0).all()
        and np.allclose(
            np.log(probs[:, 1]) - np.log(probs[:, 2]), raw, rtol=0, atol=1e-12
        ),
        "CONTEXT_DIRECT_INPUT",
    )
    gap = raw - components[:, 3]
    corrected = replace_side(probs, gap)
    corrected[components[:, 3] == 0] = probs[components[:, 3] == 0]
    return gap, corrected


def innovations(issue, issued, raw, global_part, prior):
    """Two strictly past centered log odds components at the +60 readout."""
    need(
        raw.shape == global_part.shape == issue.shape
        and raw.dtype == global_part.dtype == np.float64
        and np.isfinite(prior),
        "CONTRAST_AXES",
    )
    components = np.column_stack((global_part, raw - global_part - prior))
    out = []
    for col in components.T:
        drift, count = gap_from_history(issue, issued, col)
        out.append(np.where(count > 0, col - drift, 0.0))
    return np.column_stack(out), count


def conditional_close(features, coefficients, prior, probs):
    """No intercept fit. The zero vector reproduces the TRAIN prior for side."""
    need(
        features.shape == (len(probs), 2)
        and coefficients.shape == (2,)
        and np.isfinite(prior)
        and np.isfinite(features).all()
        and np.isfinite(coefficients).all(),
        "CONTRAST_INPUTS",
    )
    gap = prior + features @ coefficients
    p = replace_side(probs, gap)
    need(
        np.array_equal(p[:, 0], probs[:, 0])
        and np.allclose(gap, np.log(p[:, 1]) - np.log(p[:, 2]), atol=1e-12, rtol=0),
        "CONTRAST_PROBABILITY",
    )
    return gap, p
