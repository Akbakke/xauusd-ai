"""Two-head probabilities on a fixed 2019 fit and four later 2020 quarters."""

from hashlib import sha256
import json
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.preprocessing import StandardScaler

from gx1.audit import native_m5_five_tf_feature_residual_model_v1 as residual
from gx1.audit import native_m5_h1_dynamic_linear_v1 as metrics


SCHEMA = "gx1_native_m5_early_development_model_v1"
TIMEFRAMES = residual.TIMEFRAMES
LEAD_MINUTES = (5, 15, 60, 240, 1440)
FEATURE_WIDTH = 2947
HOUR_NS = 3_600_000_000_000
MATURITY_NS = 24 * HOUR_NS
FIT_START_NS = int(np.datetime64("2019-01-01", "ns").astype(np.int64))
QUARTERS = ("2020-Q1", "2020-Q2", "2020-Q3", "2020-Q4")
QUARTER_EDGES_NS = np.array(
    ("2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01", "2021-01-01"),
    dtype="datetime64[ns]",
).astype(np.int64)
FIT_CUTOFF_NS = int(QUARTER_EDGES_NS[0])
STATE_FIELDS = ("activity", "activity_known", "direction", "direction_known")
LABEL_KEYS = ("issue_ns", "source_rows", *(f"{prefix}_{key}" for prefix in ("current", "state") for key in STATE_FIELDS))
TASKS = ("activity", "side")
ARMS = ("prior", "persistence", "candidate")
SIDE_METRICS = ("NLL", "Brier", "positive_AUC", "negative_AUC", "positive_AP", "negative_AP")


def annual_bounds(fit_year):
    _need(type(fit_year) is int and fit_year in (2019, 2021, 2022, 2023, 2024), "REGISTERED_HISTORICAL_FIT_YEAR")
    fit_start = int(np.datetime64(f"{fit_year}-01-01", "ns").astype(np.int64))
    year = fit_year + 1
    edges = np.array([f"{year}-01-01", f"{year}-04-01", f"{year}-07-01", f"{year}-10-01",
                      f"{year+1}-01-01"], dtype="datetime64[ns]").astype(np.int64)
    return fit_start, edges


def _need(condition, field):
    if not condition:
        raise ValueError("EARLY_DEVELOPMENT_" + field)


def _seal(document):
    content = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(content).hexdigest()


def _inputs(values, labels, *, current_only=False):
    _need(isinstance(values, np.ndarray) and values.dtype == np.float32 and values.ndim == 2
          and values.shape[1] == FEATURE_WIDTH and values.flags.c_contiguous and len(values) > 0,
          "EXACT_F32_FEATURE_MATRIX")
    _need(all(np.isfinite(values[take]).all() for take in residual._blocks(len(values))), "FINITE_FEATURES")
    issue, source = (labels[key] for key in LABEL_KEYS[:2])
    _need(all(isinstance(axis, np.ndarray) and axis.dtype == np.int64 and axis.shape == (len(values),)
              and np.all(np.diff(axis) > 0) for axis in (issue, source))
          and int(source[0]) >= 0 and np.all(issue % HOUR_NS == 0), "EXACT_ORDERED_UTC_HOURLY_AXIS")

    columns = {}
    for prefix in (("current",) if current_only else ("current", "state")):
        activity, activity_known, direction, direction_known = (labels[f"{prefix}_{key}"] for key in STATE_FIELDS)
        _need(all(isinstance(a, np.ndarray) and a.shape == (len(values), len(TIMEFRAMES))
                  and a.dtype == dtype for a, dtype in zip(
                      (activity, activity_known, direction, direction_known), (np.bool_, np.bool_, np.int8, np.bool_)))
              and not np.any(activity & ~activity_known)
              and np.array_equal(direction_known, direction != 0)
              and np.all(np.abs(direction.astype(np.int16)) <= 1), "EXACT_STATE_MASKS:" + prefix)
        columns.update({f"{prefix}_{key}": row for key, row in zip(
            ("activity", "activity_known", "up", "direction_known"),
            (activity, activity_known, direction == 1, direction_known))})
    states = np.column_stack([
        metrics._current_state({key: columns[key][:, i] for key in columns if key.startswith("current_")})
        for i in range(len(TIMEFRAMES))
    ])
    if current_only:
        return issue, source, states, None
    masks = [metrics._masks({key: columns[key][:, i] for key in columns if key.startswith("state_")}, slice(None))
             for i in range(len(TIMEFRAMES))]
    return issue, source, states, masks


def _axis_report(issue, source):
    return {
        "rows": len(issue), "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[-1]),
        "last_target_maturity_ns": int(issue[-1]) + MATURITY_NS,
        "first_source_row": int(source[0]), "last_source_row": int(source[-1]),
        "issue_ns_sha256": metrics.digest(issue), "source_rows_sha256": metrics.digest(source),
    }


def _scaler(values, known_rows):
    _need(bool(known_rows.any()), "KNOWN_FIT_ANTECEDENTS")
    scaler = StandardScaler()
    for take in residual._blocks(len(values)):
        if known_rows[take].any():
            scaler.partial_fit(values[take][known_rows[take]])
    _need(scaler.n_samples_seen_ == int(known_rows.sum())
          and np.isfinite(scaler.mean_).all() and np.isfinite(scaler.scale_).all() and np.all(scaler.scale_ > 0),
          "FIT_ONLY_STANDARD_SCALER")
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "known_fit_antecedent_rows": int(known_rows.sum())}


def _scaled(values, scaler):
    mean, scale = (np.asarray(scaler[key], dtype=np.float64) for key in ("mean", "scale"))
    _need(mean.shape == scale.shape == (FEATURE_WIDTH,) and np.isfinite(mean).all()
          and np.isfinite(scale).all() and np.all(scale > 0), "FINITE_FROZEN_SCALER")
    design = np.empty(values.shape, dtype=np.float32)
    for take in residual._blocks(len(values)):
        block = values[take].astype(np.float64)
        block -= mean
        block /= scale
        design[take] = block
        _need(np.isfinite(design[take]).all(), "FINITE_STANDARDIZED_FEATURES")
    return design


def _references(state, positive, known, supported):
    prior, transition, cells = [], [], {}
    for i, tf in enumerate(TIMEFRAMES):
        state_count = len(metrics._PERSISTENCE_STATES)
        total = np.bincount(state[known[:, i], i], minlength=state_count)
        hits = np.bincount(state[known[:, i] & positive[:, i], i], minlength=state_count)
        probability = (int(hits.sum()) + 1) / (int(total.sum()) + 2)
        strength = metrics._PERSISTENCE_PRIOR_STRENGTH
        probabilities = (hits + strength * probability) / (total + strength)
        probabilities[0] = probability
        if not supported[i]:
            probabilities[:] = probability
        prior.append(probability)
        transition.append(probabilities.tolist())
        cells[tf] = {name: {"known": int(n), "positive": int(k), "probability": float(p)}
                     for name, n, k, p in zip(metrics._PERSISTENCE_STATES, total, hits, probabilities)}
    return {"prior_probability": prior, "persistence_probability": transition, "counts_by_start": cells}


def _offsets(reference, states):
    prior = np.asarray(reference["prior_probability"], dtype=np.float64)
    table = np.asarray(reference["persistence_probability"], dtype=np.float64)
    _need(prior.shape == (len(TIMEFRAMES),)
          and table.shape == (len(TIMEFRAMES), len(metrics._PERSISTENCE_STATES))
          and np.all((prior > 0) & (prior < 1)) and np.all((table > 0) & (table < 1)),
          "FROZEN_LAPLACE_REFERENCE")
    return np.broadcast_to(logit(prior), states.shape), logit(table)[np.arange(len(TIMEFRAMES)), states]


def _resolve_abnormal_f64(design, base, positive, known, coefficients, active, start):
    """Recheck the unchanged convex problem in F64 after an abnormal F32 line search."""
    recipe = residual.solver_contract()
    counts = known.sum(axis=0)
    shape = coefficients.shape

    def check_time():
        _need(monotonic() - start < recipe["deadline_seconds"], "F64_RECOVERY_DEADLINE")

    def objective(vector):
        coef = vector.reshape(shape)
        nll, _, grad = residual._certificate(design, base, positive, known, counts, coef, check_time)
        return float(nll.sum() + 0.5 * residual.L2 * np.dot(vector, vector)), grad.ravel()

    result = minimize(objective, coefficients.ravel(), jac=True, method=recipe["method"],
                      options={"gtol": recipe["working_gradient_tolerance"],
                               "ftol": recipe["relative_objective_tolerance"],
                               "maxiter": recipe["max_iterations"], "maxls": recipe["max_line_search"]})
    coef = result.x.reshape(shape)
    nll, _, grad = residual._certificate(design, base, positive, known, counts, coef, check_time)
    norms = np.max(np.abs(grad), axis=0)
    _need(result.success and np.isfinite(nll).all()
          and np.all(norms <= recipe["certified_gradient_tolerance"]), "F64_RECOVERY_CONVERGENCE")
    return coef, {TIMEFRAMES[j]: {"converged": True, "normalized_gradient_inf_norm": float(norm),
                                "NLL": float(loss), "gradient_certificate_passed": True,
                                "working_precision_recovery": "F64_AFTER_ABNORMAL_F32_LINE_SEARCH"}
                  for j, norm, loss in zip(active, norms, nll)}


def _fit_supported(design, offset, positive, known, active):
    """Use the same residual objective on supported columns when width is below five."""
    start = monotonic()
    shape = (design.shape[1], len(active))
    pos = positive[:, active]
    observed = known[:, active]
    base = np.where(observed, offset[:, active], 0)
    counts = observed.sum(axis=0)
    recipe = residual.solver_contract()

    def objective(vector):
        _need(monotonic() - start < recipe["deadline_seconds"] - recipe["certificate_reserve_seconds"],
              "WORKING_FIT_DEADLINE")
        coef = vector.reshape(shape)
        loss, error = residual._terms(base + design @ coef.astype(np.float32), pos, observed)
        grad = (design.T @ (error / counts).astype(np.float32)).astype(np.float64) + residual.L2 * coef
        value = (loss / counts).sum() + 0.5 * residual.L2 * np.dot(vector, vector)
        return float(value), grad.ravel()

    result = minimize(objective, np.zeros(np.prod(shape), dtype=np.float64),
                      jac=True, method=recipe["method"], options={
                          "gtol": recipe["working_gradient_tolerance"],
                          "ftol": recipe["relative_objective_tolerance"],
                          "maxiter": recipe["max_iterations"], "maxls": recipe["max_line_search"],
                      })
    coef = result.x.reshape(shape)
    gradient = np.zeros_like(coef)
    nll = np.zeros(len(active), dtype=np.float64)
    for take in residual._blocks(len(design)):
        _need(monotonic() - start < recipe["deadline_seconds"], "CERTIFICATE_DEADLINE")
        block = design[take].astype(np.float64)
        loss, error = residual._terms(base[take] + block @ coef, pos[take], observed[take])
        gradient += block.T @ error
        nll += loss
    norms = np.max(np.abs(gradient / counts + residual.L2 * coef), axis=0)
    if not result.success and result.status == 2:
        return _resolve_abnormal_f64(design, base, pos, observed, coef, active, start)
    _need(monotonic() - start < recipe["deadline_seconds"] and np.isfinite(nll).all()
          and result.success and np.all(norms <= recipe["certified_gradient_tolerance"]),
          "SUPPORTED_HEAD_F64_CONVERGENCE")
    return coef, {TIMEFRAMES[j]: {"converged": True, "normalized_gradient_inf_norm": float(norm),
                                "NLL": float(loss / n), "gradient_certificate_passed": True}
                  for j, norm, loss, n in zip(active, norms, nll, counts)}


def _fit_task(design, state, positive, known):
    counts = known.sum(axis=0)
    hits = (known & positive).sum(axis=0)
    supported = (hits > 0) & (hits < counts)
    reference = _references(state, positive, known, supported)
    _, offset = _offsets(reference, state)
    coefficients = np.zeros((FEATURE_WIDTH, len(TIMEFRAMES)), dtype=np.float64)
    certificates = {}
    if supported.all():
        start = monotonic()
        coefficients, proof = residual.fit_residual(design, offset, positive, known)
        if not proof["optimizer_success"] and proof["optimizer_status"] == 2 and proof["certificate_status"] == "COMPLETE":
            coefficients, certificates = _resolve_abnormal_f64(
                design, np.where(known, offset, 0.), positive, known, coefficients, np.arange(len(TIMEFRAMES)), start)
        else:
            _need(proof["converged"] is True, "EXACT_FIVE_HEAD_F64_CONVERGENCE")
            keys = ("converged", "normalized_gradient_inf_norm", "NLL", "gradient_certificate_passed")
            certificates = {tf: {key: cell[key] for key in keys} for tf, cell in proof["heads"].items()}
    elif supported.any():
        active = np.flatnonzero(supported)
        coef, certificates = _fit_supported(design, offset, positive, known, active)
        coefficients[:, active] = coef
    for i, tf in enumerate(TIMEFRAMES):
        support = {"known": int(counts[i]), "positive": int(hits[i]), "negative": int(counts[i] - hits[i])}
        if supported[i]:
            certificates[tf] = {**certificates[tf], **support, "status": "F64_CERTIFIED"}
        else:
            status = "NO_KNOWN_OUTCOMES" if counts[i] == 0 else "SINGLE_KNOWN_CLASS"
            certificates[tf] = {**support, "status": status + "_LAPLACE_PRIOR_ONLY",
                                "converged": False, "normalized_gradient_inf_norm": None}
    return {"reference": reference, "coefficients": coefficients.tolist(),
            "coefficients_sha256": residual.coefficient_sha256(coefficients), "heads": certificates}


def fit(values, train_arrays, *, fit_year=2019):
    """Freeze fit-only scalers, references and converged coefficients on mature 2019."""
    issue, source, state, masks = _inputs(values, train_arrays)
    fit_start, edges = annual_bounds(fit_year)
    fit_cutoff = int(edges[0])
    _need(int(issue[0]) >= fit_start and int(issue[-1]) + MATURITY_NS < fit_cutoff, "MATURE_ANNUAL_FIT_ONLY")
    active, quiet, side, up = (np.column_stack(series) for series in zip(*masks))
    activity_known = active | quiet
    scaler = _scaler(values, activity_known.any(axis=1))
    design = _scaled(values, scaler)
    tasks = {"activity": _fit_task(design, state, active, activity_known),
             "side": _fit_task(design, state, up, side)}
    issued = [cell["normalized_gradient_inf_norm"] for task in tasks.values()
              for cell in task["heads"].values() if cell["converged"]]
    document = {
        "schema_version": SCHEMA, "timeframes": list(TIMEFRAMES), "lead_minutes": list(LEAD_MINUTES),
        "fit_start_ns": fit_start, "fit_cutoff_ns": fit_cutoff, "fit_axis": _axis_report(issue, source),
        "scaler": scaler, "tasks": tasks, "maximum_certified_gradient_inf_norm": max(issued, default=None),
        "all_supported_heads_converged": True, "test_data_used": False,
    }
    return {**document, "frozen_sha256": _seal(document)}


def _summarize(predictions, masks, take):
    targets = {}
    for i, tf in enumerate(TIMEFRAMES):
        scores = {name: metrics._summarize((predictions["activity"][name][:, i], predictions["side"][name][:, i]),
                                          masks[i], take) for name in ARMS}
        gains = {}
        for name in ARMS[:2]:
            reference, candidate = scores[name]["side"], scores["candidate"]["side"]
            gains[name] = {key: (None if reference[key] is None or candidate[key] is None else
                                 (reference[key] - candidate[key] if key in SIDE_METRICS[:2]
                                  else candidate[key] - reference[key])) for key in SIDE_METRICS}
        targets[tf] = {"support": metrics._support(masks[i], take), "arms": scores, "side_gains": gains}
    return targets


def _require_frozen(fitted, fit_year):
    start, edges = annual_bounds(fit_year)
    _need(fitted["fit_start_ns"] == start and fitted["schema_version"] == SCHEMA and fitted["all_supported_heads_converged"] is True
          and fitted["test_data_used"] is False and fitted["fit_cutoff_ns"] == int(edges[0])
          and fitted["frozen_sha256"] == _seal({k: v for k, v in fitted.items() if k != "frozen_sha256"}),
          "EXACT_FROZEN_FIT")


def predict_current(fitted, values, current_arrays, *, fit_year, side_residual_scales):
    """Apply the frozen five-TF model without requiring future target arrays."""
    _require_frozen(fitted, fit_year)
    _, _, state, _ = _inputs(values, current_arrays, current_only=True)
    return _predictions(fitted, values, state, side_residual_scales=side_residual_scales)


def score(fitted, values, labels, *, m15_residual_scale=None, side_residual_scales=None, fit_year=2019):
    """Apply one authenticated freeze, pooling only mature 2020 quarter observations."""
    _, edges = annual_bounds(fit_year)
    quarter_names = tuple(f"{fit_year+1}-Q{i}" for i in range(1,5))
    _require_frozen(fitted, fit_year)
    issue, source, state, masks = _inputs(values, labels)
    quarter = np.searchsorted(edges, issue, side="right") - 1
    _need(np.array_equal(np.unique(quarter), np.arange(len(quarter_names)))
          and np.all(issue + MATURITY_NS < edges[quarter + 1])
          and int(source[0]) > fitted["fit_axis"]["last_source_row"], "MATURE_2020_QUARTER_AXES")
    predictions = _predictions(fitted, values, state, m15_residual_scale=m15_residual_scale,
                               side_residual_scales=side_residual_scales)
    pooled = _summarize(predictions, masks, slice(None))
    quarters = {name: {"axis": _axis_report(issue[quarter == i], source[quarter == i]),
                       "timeframes": _summarize(predictions, masks, quarter == i)}
                for i, name in enumerate(quarter_names)}
    return {"schema_version": SCHEMA, "frozen_sha256": fitted["frozen_sha256"], "score_axis": _axis_report(issue, source),
            "pooled": {"timeframes": pooled}, "quarters": quarters, "fit_calls": 0, "test_data_used": False}


def _predictions(fitted, values, state, *, m15_residual_scale=None, side_residual_scales=None):
    design = _scaled(values, fitted["scaler"])
    predictions = {}
    for name in TASKS:
        task = fitted["tasks"][name]
        prior, persistence = _offsets(task["reference"], state)
        coefficients = np.asarray(task["coefficients"], dtype=np.float64)
        _need(task["coefficients_sha256"] == residual.coefficient_sha256(coefficients), "EXACT_COEFFICIENTS:" + name)
        predictions[name] = {"prior": prior, "persistence": persistence,
                             "candidate": residual.predict_residual(design, persistence, coefficients)}
    if side_residual_scales is not None:
        _need(m15_residual_scale is None and set(side_residual_scales) == set(TIMEFRAMES),
              "EXACT_FIVE_SIDE_RESIDUAL_SCALES")
    elif m15_residual_scale is not None:
        side_residual_scales = {"M15": m15_residual_scale}
    for tf, scale in (side_residual_scales or {}).items():
        _need(type(scale) is float and 0. <= scale <= 1., "FIXED_SIDE_RESIDUAL_SCALE")
        i = TIMEFRAMES.index(tf)
        side = predictions["side"]
        z = side["candidate"][:, i]
        base = side["persistence"][:, i]
        if scale != 1.:
            z[:] = base + scale * (z - base)
    return predictions
