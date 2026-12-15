"""Separated TRAIN fit and frozen June scoring for the AUX0 diagnostic readout."""

import numpy as np

from gx1.audit import native_m5_price_fact_frozen_side_readout_v1 as readout
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_order_scores_v1 import AXES, NONZERO, UP, need
from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as june
from gx1.contracts import native_m5_price_fact_targets_v1 as targets
from gx1.contracts.native_m5_low_adverse_gradient_diagnosis_v1 import PRICE_TRAIN_ROWS


FIT_INPUTS = ("train_hidden", "train_truth")
SCORE_INPUTS = ("june_hidden", "june_truth", "june_original")
HIDDEN_KEYS = (*AXES, "hidden")
TRUTH_KEYS = tuple(targets.PRICE_FACT_ARRAY_DTYPES)
ORIGINAL_KEYS = (*AXES, UP, NONZERO)
TRAIN_ROWS = PRICE_TRAIN_ROWS
JUNE_ROWS = june.REGISTERED_ROWS
WEEK_START = np.datetime64("1970-01-05", "D")
WEEK_LENGTH = np.timedelta64(7, "D")


def _header(header, shape, dtype):
    return header["shape"] == list(shape) and header["dtype"] == dtype


def _prepare(inputs, metadata, names, rows):
    need(set(inputs) == set(names)
         and set(metadata) == {"fit_statistics", *(name + "_headers" for name in names)},
         "EXACT_READOUT_STAGE_INPUTS")
    stats = targets._sealed(metadata["fit_statistics"], "READOUT_TRAIN_STATS")
    need(stats["schema_version"] == targets.PRICE_FACT_SCHEMA + "_FIT_statistics"
         and stats["rows"] == TRAIN_ROWS and stats["fit_cutoff_ns"] == june.TRAIN_UPPER_NS,
         "MATCHED_READOUT_TRAIN_STATISTICS")
    hidden, truth = (metadata[name + "_headers"] for name in names[:2])
    need(set(hidden) == set(HIDDEN_KEYS) and set(TRUTH_KEYS) <= set(truth)
         and all(hidden[key] == truth[key] and _header(truth[key], (rows,), "<i8") for key in AXES)
         and all(_header(truth[key], targets._shape(key, rows), dtype)
                 for key, dtype in targets.PRICE_FACT_ARRAY_DTYPES.items()),
         "MATCHED_READOUT_AXIS_HEADERS")
    height, width = hidden["hidden"]["shape"]
    need(type(width) is int and width > 0 and _header(hidden["hidden"], (rows, width), "<f4")
         and height == rows, "EXACT_READOUT_HIDDEN_HEADER")
    return stats, width


def fit(inputs, metadata):
    """Read only TRAIN hidden and facts and return the sealed, fixed five-lead fit."""
    stats, _ = _prepare(inputs, metadata, FIT_INPUTS, TRAIN_ROWS)
    need(all(metadata["train_truth_headers"][key]["sha256"] == stats[key + "_sha256"] for key in AXES),
         "MATCHED_READOUT_TRAIN_STATISTICS_AXIS")
    captured = decode_selected(inputs["train_hidden"], metadata["train_hidden_headers"], HIDDEN_KEYS)
    truth = decode_selected(inputs["train_truth"], metadata["train_truth_headers"], TRUTH_KEYS)
    return readout.fit_side(captured, truth, stats)


def score(inputs, metadata, frozen_fit):
    """Authenticate the frozen TRAIN fit, then score the exact registered June axes."""
    stats, width = _prepare(inputs, metadata, SCORE_INPUTS, JUNE_ROWS)
    targets._sealed(frozen_fit, "READOUT_FROZEN_TRAIN_FIT")
    fitted = frozen_fit["fit"]
    prefix = fitted["prefix"]
    coefficients = np.asarray(fitted["coefficients"], dtype=np.float64)
    mean, scale = (np.asarray(prefix[key], dtype=np.float64) for key in ("mean", "scale"))
    need(frozen_fit["schema"] == readout.SCHEMA and frozen_fit["lead_minutes"] == list(readout.LEAD_MINUTES)
         and frozen_fit["fit_statistics_sha256"] == stats["contract_sha256"]
         and fitted["fit"]["converged"] is True and prefix["rows"] == TRAIN_ROWS
         and set(fitted["fit"]["heads"]) == {str(lead) for lead in readout.LEAD_MINUTES}
         and coefficients.shape == (width, len(readout.LEAD_MINUTES))
         and mean.shape == scale.shape == (width,)
         and np.isfinite(coefficients).all() and np.isfinite(mean).all()
         and np.isfinite(scale).all() and np.all(scale > 0),
         "AUTHENTICATED_FIXED_READOUT_BEFORE_SCORE_PAYLOADS")
    headers = metadata["june_original_headers"]
    need(set(ORIGINAL_KEYS) <= set(headers)
         and all(headers[key] == metadata["june_truth_headers"][key] for key in AXES)
         and all(_header(headers[key], (JUNE_ROWS, len(targets.PRICE_FACT_HORIZONS)), "<f4") for key in (UP, NONZERO)),
         "MATCHED_JUNE_ORIGINAL_HEADERS")

    captured = decode_selected(inputs["june_hidden"], metadata["june_hidden_headers"], HIDDEN_KEYS)
    truth = decode_selected(inputs["june_truth"], metadata["june_truth_headers"], TRUTH_KEYS)
    original = decode_selected(inputs["june_original"], headers, ORIGINAL_KEYS)
    arms = readout.score_side(frozen_fit, captured, truth, original, stats)

    days = truth["issue_ns"].astype("datetime64[ns]").astype("datetime64[D]")
    mondays = WEEK_START + ((days - WEEK_START) // WEEK_LENGTH) * WEEK_LENGTH
    boundaries = np.r_[0, np.flatnonzero(mondays[1:] != mondays[:-1]) + 1, len(mondays)]
    weeks = {}
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        by_week = ({key: values[left:right] for key, values in pack.items()} for pack in (captured, truth, original))
        weeks[str(mondays[left])] = {
            "rows": int(right - left),
            "arms": readout.score_side(frozen_fit, *by_week, stats),
        }
    return {
        "frozen_fit_sha256": frozen_fit["contract_sha256"],
        "lead_minutes": list(readout.LEAD_MINUTES),
        "rows": len(days),
        "arms": arms,
        "weeks": weeks,
    }
