"""Leave one fused encoder output block out of the existing M15 first-turn readout."""

from types import SimpleNamespace

import numpy as np

from gx1.audit import native_m5_turn_m15_block_score_v1 as scoring
from gx1.audit import native_m5_turn_quiet_readout_fit_v1 as readout


SOURCE = "gx1/audit/native_m5_turn_m15_block_contrast_v1.py"
SCHEMA = "gx1_native_m5_turn_m15_block_contrast_v1"
TIMEFRAMES = readout.TIMEFRAMES
TF = "M15"
TF_INDEX = TIMEFRAMES.index(TF)
BLOCK_WIDTH = 128
WIDTH = len(TIMEFRAMES) * BLOCK_WIDTH
ARMS = ("all", *(f"without_{tf}" for tf in TIMEFRAMES))


def _need(ok, field):
    if not ok:
        raise ValueError("TURN_M15_BLOCK_CONTRAST_" + field)


def project(x, rows, cell):
    """Use the frozen standardizer and readout on the entire archived ordered axis.

    A masked arm sets one fused block to zero following standardization. Its
    effect concerns the five fused representation outputs feeding the M15
    readout, including any cross-timeframe information already encoded there.
    """
    _need(isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[1] == WIDTH, "EXACT_FIVE_FUSED_BLOCKS")
    fit = cell["fit"]
    authoritative = readout.predict_residual(x, rows, fit)["turn_hazard"][:, TF_INDEX]
    full = np.ascontiguousarray(authoritative)
    scaler = SimpleNamespace(mean_=np.asarray(fit["prefix"]["mean"], dtype=np.float64),
                             scale_=np.asarray(fit["prefix"]["scale"], dtype=np.float64))
    weight = np.asarray(fit["coefficients"], dtype=np.float64)[:, TF_INDEX]
    blocks = np.zeros((WIDTH, len(TIMEFRAMES)), dtype=np.float64)
    for i in range(len(TIMEFRAMES)):
        positions = slice(i * BLOCK_WIDTH, (i + 1) * BLOCK_WIDTH)
        blocks[positions, i] = weight[positions]
    # Dot products with a zero coefficient slice are exactly the requested
    # intervention on the standardized features, with no extra input copies.
    weights = np.concatenate((weight[:, None] - blocks, blocks), axis=1)
    projected = np.empty((len(rows), 2 * len(TIMEFRAMES)), dtype=np.float64)
    gamma = WIDTH * (np.finfo(np.float64).eps / 2)
    gamma /= 1.0 - gamma
    maximum_error = 0.0
    for take in readout.base._blocks(len(rows)):
        values = readout.features._standardize(x, rows[take], scaler).astype(np.float64)
        result = values @ weights
        masked, contributions = np.split(result, 2, axis=1)
        scale = np.abs(values) @ np.abs(weight)
        total_error = np.abs(contributions.sum(axis=1) - full[take])
        pair_error = np.abs(masked + contributions - full[take, None])
        error = np.maximum(total_error, pair_error.max(axis=1))
        # Each product, either full or partitioned, is bounded by gamma_640
        # times its absolute product sum. Allow for summing the block totals.
        tolerance = 4.0 * gamma * scale + np.finfo(np.float64).tiny
        _need(np.isfinite(result).all() and np.isfinite(scale).all() and np.all(error <= tolerance),
              "FROZEN_LINEAR_PROJECTION_CLOSURE")
        projected[take] = result
        maximum_error = max(maximum_error, float(error.max()))
    masked, contributions = np.split(projected, 2, axis=1)
    return {
        "eta_by_arm": {"all": full, **{arm: masked[:, j] for j, arm in enumerate(ARMS[1:])}},
        "block_eta": {tf: contributions[:, j] for j, tf in enumerate(TIMEFRAMES)},
        "full_eta_owner_max_abs": 0.0,
        "projection_closure_max_abs": maximum_error,
    }


def _eta_axes(eta_by_arm):
    _need(set(eta_by_arm) == set(ARMS), "EXACT_LEAVE_ONE_OUT_ARMS")
    all_eta = eta_by_arm["all"]
    _need(isinstance(all_eta, np.ndarray) and all_eta.ndim == 1 and len(all_eta) > 0
          and all(isinstance(v, np.ndarray) and v.dtype == np.float64 and v.shape == all_eta.shape
                  and np.isfinite(v).all() for v in eta_by_arm.values()), "EXACT_FINITE_ETA_AXES")
    return all_eta


def block_effects(eta_by_arm, mask=None):
    """Describe the omitted block's exact readout effect on selected issues."""
    full = _eta_axes(eta_by_arm)
    if mask is None:
        mask = np.ones(len(full), dtype=np.bool_)
    _need(isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.shape == full.shape,
          "EXACT_EFFECT_SUPPORT")
    n = int(mask.sum())
    summaries = {}
    for tf, arm in zip(TIMEFRAMES, ARMS[1:]):
        contribution = full[mask] - eta_by_arm[arm][mask]
        summaries[tf] = {
            "rows": n,
            "mean": float(contribution.mean()) if n else None,
            "variance": float(contribution.var()) if n else None,
            "rms": float(np.sqrt(np.mean(np.square(contribution)))) if n else None,
        }
    return summaries


def analyze(labels, cell, archived, eta_by_arm):
    """Score one frozen month and require the untouched arm to replay its archive."""
    _need(len(_eta_axes(eta_by_arm)) == len(labels["issue_ns"]) == archived["rows"], "EXACT_MONTH_SCORE_ROWS")
    issue = labels["issue_ns"]
    month = issue[[0, -1]].astype("datetime64[ns]").astype("datetime64[M]")
    _need(month[0] == month[1], "EXACT_SINGLE_CALENDAR_MONTH")
    report = scoring.score_month(labels, cell["reference"], eta_by_arm)
    checks = scoring.verify_archived(report, archived["timeframes"][TF]["first_turn"])
    direction_known = labels["issue_direction_known"][:, TF_INDEX]
    return {**report, "schema_version": SCHEMA, "month": str(month[0]), "archived_replay_checks": checks,
            "block_eta": {"all_issues": block_effects(eta_by_arm),
                          "known_start_direction": block_effects(eta_by_arm, direction_known)}}
