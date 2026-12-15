"""Seal a frozen Jan–May AUX0 comparison before opening V3 price outcomes."""

from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from scipy.special import logit

from gx1.audit import native_m5_h1_m5_later_dev_v1 as later
from gx1.audit import native_m5_price_fact_frozen_side_readout_v1 as readout
from gx1.audit import native_m5_price_fact_frozen_side_readout_work_v1 as readout_work
from gx1.audit import native_m5_price_fact_later_persistence_work_v1 as causal
from gx1.audit import native_m5_price_fact_order_scores_v1 as scores
from gx1.audit import native_m5_price_fact_persistence_offset_work_v1 as offset
from gx1.audit import native_m5_price_fact_persistence_v1 as persistence
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.contracts import native_m5_price_fact_targets_v1 as targets


ROWS, WIDTH = 28_335, 128
LEAD_MINUTES, LEAD_COLUMNS = readout.LEAD_MINUTES, readout.LEAD_COLUMNS
LEAD_NS = np.asarray(LEAD_MINUTES, dtype=np.int64) * 60_000_000_000
AXES, UP, NONZERO = scores.AXES, scores.UP, scores.NONZERO
FORECAST_INPUTS = ("later_capture", "causal_packet")
SCORE_INPUTS = ("native_close",)
CAPTURE_KEYS = (*AXES, "hidden", UP, NONZERO)
METADATA = (
    "capture_axis", "capture_headers", "causal_headers", "fit_statistics",
    "original_reader", "offset_reader", "frozen_persistence", "native_metadata",
)
UP_ARMS = {
    "original": "original_up_logit",
    "prior_readout": "prior_readout_up_logit",
    "offset_readout": "offset_readout_up_logit",
    "persistence": "persistence_up_logit",
    "same_nonzero_prior": "same_nonzero_prior_up_logit",
}
PRIOR_KEYS = ("full_prior_up_probability", "full_prior_nonzero_probability")
FORECAST_KEYS = (*persistence.PROJECTED_KEYS, NONZERO, *UP_ARMS.values(), *PRIOR_KEYS)


def _digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _header(value, shape, dtype):
    return (type(value) is dict and set(value) == {"shape", "dtype", "sha256"}
            and value["shape"] == list(shape) and value["dtype"] == dtype
            and isinstance(value["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", value["sha256"]) is not None)


def _metadata(metadata):
    scores.need(set(metadata) == set(METADATA), "LATER_SCORE_METADATA")
    axis = metadata["capture_axis"]
    capture = metadata["capture_headers"]
    causal_headers = metadata["causal_headers"]
    dense_shape = (ROWS, len(targets.PRICE_FACT_HORIZONS))
    scores.need(set(axis) == {"rows", *(key + "_sha256" for key in AXES)} and axis["rows"] == ROWS
                and set(capture) == set(CAPTURE_KEYS) and set(causal_headers) == set(persistence.PROJECTED_KEYS)
                and all(_header(capture[key], (ROWS,), "<i8") and causal_headers[key] == capture[key]
                        and capture[key]["sha256"] == axis[key + "_sha256"] for key in AXES)
                and _header(capture["hidden"], (ROWS, WIDTH), "<f4")
                and all(_header(capture[key], dense_shape, "<f4") for key in (UP, NONZERO))
                and _header(causal_headers["issue_close_price"], (ROWS,), "<f8")
                and _header(causal_headers["backward_side"], (ROWS, len(LEAD_MINUTES)), "|i1"),
                "LATER_SCORE_MATCHED_ARCHIVE_HEADERS")

    stats = metadata["fit_statistics"]
    rates, _, _ = offset._persistence_rates(metadata["frozen_persistence"], stats)
    original = targets._sealed(metadata["original_reader"], "LATER_SCORE_PRIOR_READER")
    adjusted = targets._sealed(metadata["offset_reader"], "LATER_SCORE_OFFSET_READER")
    for reader, schema in ((original, readout.SCHEMA), (adjusted, offset.SCHEMA)):
        fitted = reader["fit"]
        prefix = fitted["prefix"]
        scale = np.asarray(prefix["scale"], dtype=np.float64)
        mean = np.asarray(prefix["mean"], dtype=np.float64)
        coefficients = np.asarray(fitted["coefficients"], dtype=np.float64)
        scores.need(reader["schema"] == schema and reader["lead_minutes"] == list(LEAD_MINUTES)
                    and reader["fit_statistics_sha256"] == stats["contract_sha256"]
                    and fitted["fit"]["converged"] is True and prefix["rows"] == readout_work.TRAIN_ROWS
                    and set(fitted["fit"]["heads"]) == {str(lead) for lead in LEAD_MINUTES}
                    and coefficients.shape == (WIDTH, len(LEAD_MINUTES)) and np.isfinite(coefficients).all()
                    and scale.shape == mean.shape == (WIDTH,) and np.isfinite(mean).all()
                    and np.isfinite(scale).all() and np.all(scale > 0), "LATER_SCORE_CERTIFIED_FROZEN_READER")
    scores.need(adjusted["frozen_persistence_sha256"] == metadata["frozen_persistence"]["contract_sha256"]
                and all(adjusted[key] == stats[key] for key in persistence.FIT_AXIS_KEYS)
                and original["fit"]["prefix"] == adjusted["fit"]["prefix"]
                and original["fit"]["fit"]["solver"] == adjusted["fit"]["fit"]["solver"],
                "LATER_SCORE_SAME_SCALER_SOLVER_AND_PERSISTENCE")
    probabilities = stats["prior_probability_float64"]
    up_prior, nonzero_prior = (np.asarray(probabilities[key], dtype=np.float64)[list(LEAD_COLUMNS)]
                              for key in (UP, NONZERO))
    scores.need(np.all((up_prior > 0) & (up_prior < 1))
                and np.all((nonzero_prior > 0) & (nonzero_prior < 1)), "LATER_SCORE_FULL_PRIOR")
    return {"capture_axis": axis, "causal_headers": causal_headers,
            "native": causal.native_metadata(metadata["native_metadata"]),
            "rates": rates, "up_prior": up_prior, "nonzero_prior": nonzero_prior}


def _bindings(inputs, roles, prepared):
    scores.need(set(inputs) == set(roles), "LATER_SCORE_EXACT_STAGE_INPUTS")
    for ref in inputs.values():
        targets._ref(ref)
    paths = [inputs[key]["path"] for key in roles]
    scores.need(len(set(paths)) == len(paths)
                and all(Path(inputs[key]["path"]).suffix == ".npz" for key in FORECAST_INPUTS if key in inputs)
                and ("native_close" not in inputs or inputs["native_close"] == prepared["native"]["native_close"]),
                "LATER_SCORE_PHYSICAL_ROLES")


def prepare(inputs, metadata):
    """Qualify exact roles and frozen metadata without opening any payload."""
    prepared = _metadata(metadata)
    _bindings(inputs, (*FORECAST_INPUTS, *SCORE_INPUTS), prepared)
    return prepared


def _axis(projected, expected):
    n = persistence._projected_rows(projected)
    issue = projected["issue_ns"]
    _, mature = later._monthly_maturity(issue, int(LEAD_NS[-1]))
    actual = {"rows": n, **{key + "_sha256": _digest(projected[key]) for key in AXES}}
    scores.need(actual == expected and mature.all(), "LATER_SCORE_EXACT_MATURE_AXIS")
    return actual


def _persistence_logits(prepared, backward_side):
    selected = prepared["rates"][np.arange(len(LEAD_MINUTES)), backward_side]
    return (np.log(selected) - np.log1p(-selected)).astype(np.float32)


def forecast(inputs, metadata):
    """Produce all six fixed arms using only a capture and an admitted causal packet."""
    scores.need(set(inputs) == set(FORECAST_INPUTS), "LATER_SCORE_FORECAST_ROLES")
    prepared = _metadata(metadata)
    _bindings(inputs, FORECAST_INPUTS, prepared)
    captured = decode_selected(inputs["later_capture"], metadata["capture_headers"], CAPTURE_KEYS)
    projected = decode_selected(inputs["causal_packet"], metadata["causal_headers"], persistence.PROJECTED_KEYS)
    _axis(projected, prepared["capture_axis"])
    hidden = captured["hidden"]
    scores.need(readout._same_axes(captured, projected) and np.isfinite(hidden).all(), "LATER_SCORE_MATCHED_CAUSAL_CAPTURE")
    scores._price_logits(captured, (ROWS, len(targets.PRICE_FACT_HORIZONS)))
    rows = np.arange(ROWS)
    prior_logit = logit(prepared["up_prior"])
    anchored = _persistence_logits(prepared, projected["backward_side"])
    output = {
        **projected,
        NONZERO: captured[NONZERO][:, LEAD_COLUMNS],
        "original_up_logit": captured[UP][:, LEAD_COLUMNS],
        "prior_readout_up_logit": (readout.residual._correction(hidden, rows, metadata["original_reader"]["fit"])
                                  + prior_logit).astype(np.float32),
        "offset_readout_up_logit": (readout.residual._correction(hidden, rows, metadata["offset_reader"]["fit"])
                                   + anchored).astype(np.float32),
        "persistence_up_logit": anchored,
        "same_nonzero_prior_up_logit": np.broadcast_to(prior_logit.astype(np.float32), anchored.shape).copy(),
        "full_prior_up_probability": prepared["up_prior"],
        "full_prior_nonzero_probability": prepared["nonzero_prior"],
    }
    output = {key: np.ascontiguousarray(value) for key, value in output.items()}
    _verify_forecast(output, prepared)
    return output


def _verify_forecast(forecasts, prepared):
    scores.need(set(forecasts) == set(FORECAST_KEYS), "LATER_SCORE_SEALED_FORECAST_INVENTORY")
    projected = {key: forecasts[key] for key in persistence.PROJECTED_KEYS}
    actual = _axis(projected, prepared["capture_axis"])
    scores.need(all(_digest(projected[key]) == prepared["causal_headers"][key]["sha256"]
                    for key in ("issue_close_price", "backward_side")), "LATER_SCORE_SEALED_CAUSAL_PACKET")
    shape = (ROWS, len(LEAD_MINUTES))
    scores.need(all(isinstance(forecasts[key], np.ndarray) and forecasts[key].dtype.str == "<f4"
                    and forecasts[key].shape == shape and np.isfinite(forecasts[key]).all()
                    for key in (NONZERO, *UP_ARMS.values()))
                and all(isinstance(forecasts[key], np.ndarray) and forecasts[key].dtype.str == "<f8"
                        and np.array_equal(forecasts[key], prepared[prior])
                        for key, prior in zip(PRIOR_KEYS, ("up_prior", "nonzero_prior"), strict=True)),
                "LATER_SCORE_SEALED_FORECAST_HEADERS")
    persistence_bits = _persistence_logits(prepared, projected["backward_side"])
    prior = logit(prepared["up_prior"]).astype(np.float32)
    scores.need(np.array_equal(persistence_bits.view(np.uint32), forecasts["persistence_up_logit"].view(np.uint32))
                and np.array_equal(np.broadcast_to(prior, shape).view(np.uint32),
                                   forecasts["same_nonzero_prior_up_logit"].view(np.uint32)),
                "LATER_SCORE_SEALED_OFFSET_BITS")
    return actual


def project_truth(clock, source_rows, close_price, issue_ns, *, source_upper_ns):
    """Project exact raw price outcomes on the fixed five leads within each month."""
    persistence._issue_axis(clock)
    persistence._issue_axis(issue_ns)
    month, mature = later._monthly_maturity(issue_ns, int(LEAD_NS[-1]))
    scores.need(source_upper_ns == later.UPPER_NS and clock[-1] < source_upper_ns and mature.all()
                and source_rows.dtype == np.int64 and source_rows.shape == clock.shape
                and np.all(source_rows >= 0) and np.all(np.diff(source_rows) == 1)
                and close_price.dtype == np.float64 and close_price.shape == clock.shape
                and np.isfinite(close_price).all() and np.all(close_price > 0), "LATER_SCORE_MONTHLY_MATURITY_AND_SOURCE")
    where = np.searchsorted(clock, issue_ns)
    scores.need(np.all(where < len(clock)) and np.array_equal(clock[where], issue_ns), "LATER_SCORE_EXACT_ISSUE_CLOSE")
    origins = close_price[where]
    endpoint = issue_ns[:, None] + LEAD_NS
    at = np.searchsorted(clock, endpoint)
    safe = np.minimum(at, len(clock) - 1)
    cutoffs = np.asarray(later.MONTH_EDGES, dtype=np.int64)[month]
    known = (at < len(clock)) & (clock[safe] == endpoint) & (endpoint < cutoffs[:, None])
    net = np.full(known.shape, np.nan, dtype=np.float64)
    rows, leads = np.nonzero(known)
    base = origins[rows]
    net[rows, leads] = 10000. * (close_price[safe[rows, leads]] - base) / base
    scores.need(np.isfinite(net[known]).all(), "LATER_SCORE_FINITE_KNOWN_PRICE_CHANGES")
    return {"issue_ns": issue_ns, "source_rows": source_rows[where], "issue_close_price": origins,
            "net_change_bps": net, "net_price_known": known}


def _price_metrics(facts, statistics, logits=None):
    values = scores.score_price_arm(facts, statistics, logits, lead_minutes=LEAD_MINUTES)
    for lead in LEAD_MINUTES:
        per_lead = scores.score_price_arm(facts, statistics, logits, lead_minutes=(lead,))
        values["per_lead"][str(lead)].update({key: per_lead[key] for key in ("NLL", "Brier", "mean_P_UP")})
    return values


def _metrics(truth, forecasts, fit_statistics):
    # The canonical scorer indexes 288 columns. Only the five measured columns
    # are adapted here, and no score is requested for the unused columns.
    shape = (len(truth["issue_ns"]), len(targets.PRICE_FACT_HORIZONS))
    net, known = np.full(shape, np.nan), np.zeros(shape, dtype=np.bool_)
    net[:, LEAD_COLUMNS], known[:, LEAD_COLUMNS] = truth["net_change_bps"], truth["net_price_known"]
    facts = {"net_change_bps": net, "net_price_known": known}
    logits = {key: np.zeros(shape, dtype=np.float32) for key in (UP, NONZERO)}
    logits[NONZERO][:, LEAD_COLUMNS] = forecasts[NONZERO]
    result = {}
    for arm, key in UP_ARMS.items():
        logits[UP][:, LEAD_COLUMNS] = forecasts[key]
        result[arm] = _price_metrics(facts, fit_statistics, logits)
    result["full_prior"] = _price_metrics(facts, fit_statistics)
    return result


def _group_scores(keys, truth, forecasts, stats):
    boundaries = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
    result = {}
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        part = slice(left, right)
        sliced_truth = {key: value[part] for key, value in truth.items()}
        sliced_forecasts = {key: value[part] for key, value in forecasts.items() if key not in PRIOR_KEYS}
        result[str(keys[left])] = {"rows": int(right - left), "arms": _metrics(sliced_truth, sliced_forecasts, stats)}
    return result


def score(inputs, metadata, forecasts):
    """Score the caller's durable FORECAST readback after the raw-input gate opens."""
    scores.need(set(inputs) == set(SCORE_INPUTS), "LATER_SCORE_OUTCOME_ROLES")
    prepared = _metadata(metadata)
    _bindings(inputs, SCORE_INPUTS, prepared)
    axis = _verify_forecast(forecasts, prepared)
    issue = forecasts["issue_ns"]
    last_endpoint = int(issue[-1]) + int(LEAD_NS[-1])
    clock, source, close, proof = causal.load_v3_close(inputs["native_close"], prepared["native"],
                                                       through_ns=last_endpoint)
    projected = persistence.project_backward_states(clock, source, close, issue, source_upper_ns=later.UPPER_NS)
    scores.need(all(_digest(projected[key]) == _digest(forecasts[key]) for key in persistence.PROJECTED_KEYS),
                "LATER_SCORE_V3_CAUSAL_PACKET_PARITY")
    truth = project_truth(clock, source, close, issue, source_upper_ns=later.UPPER_NS)
    days = issue.astype("datetime64[ns]").astype("datetime64[D]")
    month = days.astype("datetime64[M]")
    monday = readout_work.WEEK_START + ((days - readout_work.WEEK_START) // readout_work.WEEK_LENGTH) * readout_work.WEEK_LENGTH
    month_weeks = np.char.add(np.char.add(month.astype(str), "/"), monday.astype(str))
    stats = metadata["fit_statistics"]
    return {
        "lead_minutes": list(LEAD_MINUTES), "rows": len(issue), "axis_proof": axis, "native_prefix": proof,
        "pooled": _metrics(truth, forecasts, stats),
        "months": _group_scores(month, truth, forecasts, stats),
        "weeks": _group_scores(month_weeks, truth, forecasts, stats),
        "QUIET": "missing_no_matched_native_state_forecast_and_truth_for_raw_price_arms",
        "fit_calls": 0, "optimizer_updates": 0, "test_data_used": False, "reused_development_only": True,
    }
