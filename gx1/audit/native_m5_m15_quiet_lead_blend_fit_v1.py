"""Add frozen per-lead M15 QUIET blend weights to the prior band comparison."""

from copy import deepcopy

import numpy as np

from gx1.audit import native_m5_m15_quiet_blend_fit_v1 as blend


SOURCE = "gx1/audit/native_m5_m15_quiet_lead_blend_fit_v1.py"
SCHEMA = "gx1_native_m5_m15_quiet_lead_blend_fit_v1"
HORIZONS = blend.HORIZONS
BAND_ENDS = blend.BAND_ENDS
SCORE_KEYS = blend.SCORE_KEYS


def _need(ok, field):
    if not ok:
        raise ValueError("M15_QUIET_LEAD_BLEND_FIT_" + field)


def _same_f64(actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    return a.dtype == b.dtype == np.float64 and a.shape == b.shape and a.tobytes() == b.tobytes()


def _check_certificate(weight, witness, count):
    _need(type(weight) is float and np.isfinite(weight) and 0.0 <= weight <= 1.0,
          "EXACT_FROZEN_WEIGHT")
    _need(witness["known_cells"] == count and witness["KKT_certified"] is True
          and np.isfinite([witness["KKT_residual"], witness["KKT_tolerance"]]).all()
          and 0.0 <= witness["KKT_residual"] <= witness["KKT_tolerance"]
          and witness["penalty"] == 0.5 * blend.L2 * weight * weight, "EXACT_FROZEN_KKT_WITNESS")
    status = witness["status"]
    if not count:
        _need(weight == 0.0 and status == "UNSUPPORTED_NO_KNOWN" and witness["supported"] is False
              and witness["converged"] is False, "EXACT_UNSUPPORTED_BAND")
    else:
        _need(witness["supported"] is witness["converged"] is True
              and ((weight == 0.0 and status in ("FLAT_ZERO_WEIGHT", "LOWER_BOUNDARY"))
                   or (weight == 1.0 and status == "UPPER_BOUNDARY")
                   or (0.0 < weight < 1.0 and status == "INTERIOR")), "EXACT_FROZEN_KKT_LOCATION")


def _check_band(frozen_band, frozen_slope, support, axis):
    fields = ("timeframe", "horizons_minutes", "rows", "first_issue_ns", "last_issue_ns",
              "fit_lower_ns", "fit_upper_exclusive_ns", "support", "slopes")
    _need(frozen_band["schema_version"] == blend.SCHEMA
          and frozen_band["l2_lambda_on_sum_nll"] == blend.L2
          and all(frozen_band[key] == frozen_slope[key] for key in fields)
          and all(frozen_band[key] == value for key, value in axis.items())
          and _same_f64(frozen_band["anchors"], frozen_slope["anchors"])
          and set(frozen_band["offsets"]) == set(frozen_slope["offsets"])
          and all(_same_f64(frozen_band["offsets"][arm], offsets)
                  for arm, offsets in frozen_slope["offsets"].items()), "EXACT_FROZEN_BAND_PARENT")
    _need(tuple(frozen_band["band_ends"]) == BAND_ENDS
          and len(frozen_band["band_weights"]) == len(frozen_band["fit"]["bands"]) == len(BAND_ENDS),
          "EXACT_CANONICAL_BANDS")
    count = support["known"]
    _check_certificate(frozen_band["global_weight"], frozen_band["fit"]["global"], int(count.sum()))
    stops = np.r_[0, np.searchsorted(HORIZONS, BAND_ENDS, side="right")]
    for weight, witness, low, high in zip(frozen_band["band_weights"], frozen_band["fit"]["bands"],
                                          stops[:-1], stops[1:]):
        _check_certificate(weight, witness, int(count[low:high].sum()))


def fit(labels, reference, eta, frozen_slope_fit, frozen_band_fit):
    """Fit the same penalized scalar weight once for each of the 288 leads."""
    issue, states, table = blend.LEVEL._inputs(labels, reference, eta)
    support, offsets, anchors, slopes, axis = blend._parent(frozen_slope_fit, issue, labels["source_rows"])
    _check_band(frozen_band_fit, frozen_slope_fit, support, axis)
    state, native, ends = blend._design(labels, states, table, eta, offsets, anchors, slopes, support)
    weights, witnesses = [], []
    for low, high in zip(ends[:-1], ends[1:]):
        take = slice(low, high)
        weight, witness = blend._weight(state[take], native[take])
        weights.append(weight)
        witnesses.append(witness)

    result = deepcopy(frozen_band_fit)
    result["schema_version"] = SCHEMA
    result["band_fit_schema_version"] = blend.SCHEMA
    result["lead_weights"] = weights
    result["fit"]["leads"] = witnesses
    return result
