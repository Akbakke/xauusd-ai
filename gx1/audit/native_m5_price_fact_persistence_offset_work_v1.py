"""Matched AUX0 readout with frozen causal persistence as its only changed offset."""

from hashlib import sha256
import re

import numpy as np
from scipy.special import logit

from gx1.audit import native_m5_price_fact_frozen_side_readout_v1 as readout
from gx1.audit import native_m5_price_fact_order_scores_v1 as scores
from gx1.audit import native_m5_price_fact_persistence_v1 as persistence
from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as june
from gx1.contracts import native_m5_price_fact_targets_v1 as targets

LEAD_MINUTES, LEAD_COLUMNS = readout.LEAD_MINUTES, readout.LEAD_COLUMNS
SCHEMA = "gx1_native_m5_price_fact_persistence_offset_readout_v1"
residual = readout.residual


def _digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _persistence_rates(frozen, statistics):
    classes, prior = persistence._train_reference(statistics)
    targets._sealed(frozen, "PERSISTENCE_OFFSET_RATE_SEAL")
    scores.need(frozen["schema"] == persistence.SCHEMA and frozen["recipe"] == persistence.RECIPE
                and frozen["lead_minutes"] == list(LEAD_MINUTES)
                and frozen["state_order"] == list(persistence.STATE_ORDER)
                and frozen["fit_statistics_sha256"] == statistics["contract_sha256"]
                and all(frozen[key] == statistics[key] for key in persistence.FIT_AXIS_KEYS)
                and np.array_equal(frozen["prior_probability_float64"], prior), "PERSISTENCE_OFFSET_RATE_IDENTITY")
    known, up = (np.asarray(frozen[key]) for key in ("known_nonzero_counts", "up_counts"))
    scores.need(known.shape == up.shape == persistence.MATRIX_SHAPE and known.dtype.kind in "iu"
                and up.dtype.kind in "iu" and np.all((known >= 0) & (known <= statistics["rows"]))
                and np.all((up >= 0) & (up <= known)) and np.array_equal(up.sum(axis=1), classes[:, persistence.UP])
                and np.array_equal(known.sum(axis=1), classes[:, persistence.DOWN] + classes[:, persistence.UP]),
                "PERSISTENCE_OFFSET_STATE_COUNTS")
    rates = np.asarray(frozen["probability_up_given_nonzero_float64"], dtype=np.float64)
    scores.need(np.array_equal(rates, persistence._probabilities(known, up, prior))
                and np.all((rates > 0) & (rates < 1)), "PERSISTENCE_OFFSET_STATE_RATES")
    return rates, known, up


def fit(captured, truth, fit_statistics, frozen_persistence, projected_train):
    """Fit the canonical five-lead residual solver on original mature TRAIN rows."""
    values = readout._matched_hidden(captured, truth, lower=1, upper=june.TRAIN_UPPER_NS)
    rates, state_known, state_up = _persistence_rates(frozen_persistence, fit_statistics)
    scores.need(persistence._projected_rows(projected_train) == len(values) == fit_statistics["rows"]
                and all(np.array_equal(projected_train[key], truth[key]) for key in persistence.PROJECTED_KEYS[:-1])
                and all(_digest(truth[key]) == fit_statistics[key + "_sha256"] for key in scores.AXES),
                "PERSISTENCE_OFFSET_EXACT_TRAIN_AXES")
    net = truth["net_change_bps"][:, LEAD_COLUMNS]
    known = truth["net_price_known"][:, LEAD_COLUMNS] & (net != 0)
    up = net > 0
    state = projected_train["backward_side"]
    for column, past in enumerate(state.T):
        observed = known[:, column]
        positive = observed & up[:, column]
        states = len(persistence.STATE_ORDER)
        scores.need(np.array_equal(np.bincount(past[observed], minlength=states), state_known[column])
                    and np.array_equal(np.bincount(past[positive], minlength=states), state_up[column]),
                    "PERSISTENCE_OFFSET_MATCHED_TRAIN_SUPPORT")

    offset = logit(rates[np.arange(len(LEAD_MINUTES)), state])
    fitted = residual._fit(values, np.arange(len(values)), offset, up, known)
    witness = fitted["fit"]
    scores.need(witness["converged"] is True, "CERTIFIED_PERSISTENCE_OFFSET_FIT")
    witness["heads"] = {str(lead): witness["heads"][slot]
                        for lead, slot in zip(LEAD_MINUTES, residual.optimizer.TIMEFRAMES, strict=True)}
    del witness["solver"]["timeframes"]
    return targets._seal({
        "schema": SCHEMA,
        "lead_minutes": list(LEAD_MINUTES),
        "fit_statistics_sha256": fit_statistics["contract_sha256"],
        "frozen_persistence_sha256": frozen_persistence["contract_sha256"],
        **{key: fit_statistics[key] for key in persistence.FIT_AXIS_KEYS},
        "TRAIN_backward_side_sha256": _digest(state),
        "TRAIN_offset_logit_sha256": _digest(offset),
        "fit": fitted,
    })


def _forecast_logits(forecast, original, frozen_persistence):
    scores.need(type(forecast) is dict and forecast.get("lead_minutes") == list(LEAD_MINUTES)
                and forecast.get("TRAIN_persistence_sha256") == frozen_persistence["contract_sha256"]
                and type(forecast.get("june_outcome_rows_read")) is int and forecast["june_outcome_rows_read"] == 0,
                "PERSISTENCE_OFFSET_PRETRUTH_FORECAST_IDENTITY")
    proof = forecast["axis_proof"]
    row_keys = ("native_rows", "eligible_close_rows", "excluded_at_cutoff_rows",
                "native_source_row_start", "native_source_row_stop_exclusive", "source_upper_ns")
    scores.need(type(proof) is dict and all(type(proof.get(key)) is int for key in row_keys)
                and type(proof.get("native_close_sha256")) is str
                and re.fullmatch("[0-9a-f]{64}", proof["native_close_sha256"])
                and proof["source_upper_ns"] == june.UPPER_NS
                and proof["native_rows"] == proof["eligible_close_rows"] + 1
                and proof["excluded_at_cutoff_rows"] == 1
                and proof["native_source_row_stop_exclusive"]
                == proof["native_source_row_start"] + proof["eligible_close_rows"]
                and 0 <= proof["native_source_row_start"] <= original["source_rows"][0]
                and original["source_rows"][-1] < proof["native_source_row_stop_exclusive"],
                "PERSISTENCE_OFFSET_NATIVE_FORECAST_PROOF")
    stored = np.asarray(forecast["up_logit_float32"])
    scores.need(stored.dtype.kind == "f" and stored.shape == (len(original["issue_ns"]), len(LEAD_MINUTES))
                and np.isfinite(stored).all() and np.all(np.abs(stored) <= np.finfo(np.float32).max),
                "PERSISTENCE_OFFSET_FORECAST_SHAPE")
    logits = stored.astype(np.float32)
    scores.need(np.array_equal(logits, stored) and _digest(logits) == forecast.get("up_logit_sha256"),
                "PERSISTENCE_OFFSET_FORECAST_BITS")
    return logits


def predict(frozen, captured, original, fit_statistics, frozen_persistence, forecast):
    """Add the frozen residual to the archived pretruth June UP offsets."""
    _persistence_rates(frozen_persistence, fit_statistics)
    targets._sealed(frozen, "PERSISTENCE_OFFSET_FIT_SEAL")
    scores.need(frozen["schema"] == SCHEMA and frozen["lead_minutes"] == list(LEAD_MINUTES)
                and frozen["fit_statistics_sha256"] == fit_statistics["contract_sha256"]
                and frozen["frozen_persistence_sha256"] == frozen_persistence["contract_sha256"]
                and all(frozen[key] == fit_statistics[key] for key in persistence.FIT_AXIS_KEYS)
                and frozen["fit"]["fit"]["converged"] is True, "PERSISTENCE_OFFSET_FIT_IDENTITY")
    issue, source = (original[key] for key in scores.AXES)
    persistence._issue_axis(issue)
    values = captured["hidden"]
    scores.need(june.LOWER_NS <= issue[0] <= issue[-1] < june.UPPER_NS
                and isinstance(source, np.ndarray) and source.dtype == np.int64 and source.shape == issue.shape
                and np.all(np.diff(source) > 0) and readout._same_axes(captured, original)
                and isinstance(values, np.ndarray) and values.dtype == np.float32 and values.ndim == 2
                and values.shape[0] == len(issue) and values.shape[1] > 0 and np.isfinite(values).all(),
                "PERSISTENCE_OFFSET_MATCHED_JUNE_AXES")
    scores._price_logits(original, (len(issue), len(targets.PRICE_FACT_HORIZONS)))
    offset = _forecast_logits(forecast, original, frozen_persistence)
    updated = offset + residual._correction(values, np.arange(len(values)), frozen["fit"])
    scores.need(updated.shape == offset.shape and np.isfinite(updated).all()
                and np.all(np.abs(updated) <= np.finfo(np.float32).max), "PERSISTENCE_OFFSET_FINITE_CORRECTION")
    candidate = original[scores.UP].copy()
    candidate[:, LEAD_COLUMNS] = updated
    return {**original, scores.UP: candidate}
