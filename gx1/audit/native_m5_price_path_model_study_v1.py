"""Bounded matched research worker. No CLI, admission, publication or forecast authority.

The orchestrator owns source qualification, IO firewall, hardware/process caps,
physical immutable checkpoints and launch. A technical checkpoint is never a
scientific initializer. All five TF axes survive unsupported fitted coordinates.
"""
from __future__ import annotations

import copy
import hashlib
import resource
import time

import numpy as np
import torch

from gx1.audit import native_future_state_oof_prefix_data_v1 as prefix
from gx1.audit import native_m5_price_path_dataset_v1 as dataset
from gx1.audit.native_m5_price_path_research_v1 import read, ref
from gx1.models import native_m5_price_path_research_v1 as models

SCHEMA = "gx1_native_m5_price_path_model_study_v1"
KINDS = ("linear_logistic", "tcn", "patch", "lightgbm")
ROLES = ("feature_qualification", "initial", "warm", "cold", "scientific")


def need(ok, reason):
    if not bool(ok):
        raise ValueError("PRICE_PATH_STUDY_" + reason)


def _rss():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _subset(targets, indices):
    result = {"issue_ns": targets["issue_ns"], "target_contract_sha256": targets["target_contract_sha256"]}
    for group in ("regression", "event"):
        selected = indices[group]
        result[group + "_names"] = tuple(targets[group + "_names"][i] for i in selected)
        for suffix in ("", "_mask", "_available_ns"):
            result[group + suffix] = np.ascontiguousarray(targets[group + suffix][:, selected])
    return result


def supported_heads(targets, *, cutoff_ns):
    """Classify from complete own FIT only; never invent unknown/one-class heads."""
    models._targets(targets)
    need(type(cutoff_ns) is int and np.all(targets["issue_ns"] < cutoff_ns), "FIT_CUTOFF")
    status, active = {}, {"regression": [], "event": []}
    for group in ("regression", "event"):
        status[group] = []
        mask = targets[group + "_mask"]
        need(np.all(targets[group + "_available_ns"][mask] < cutoff_ns), "FIT_MATURITY")
        for j, name in enumerate(targets[group + "_names"]):
            y = targets[group][:, j][mask[:, j]].astype(np.float64)
            row = {"name": name, "FIT_known": len(y), "FIT_unknown": len(mask) - len(y)}
            if not len(y):
                row["status"] = "UNKNOWN_NO_FIT_SUPPORT"
            elif group == "regression":
                rms = float(np.sqrt(np.mean(y * y)))
                row.update(FIT_mean=float(y.mean()), FIT_RMS=rms)
                row["status"] = "SUPPORTED" if np.isfinite(rms) and rms > 0 else "DEGENERATE_ZERO_RMS"
            else:
                positive = int(y.sum()); row.update(FIT_positive=positive, FIT_negative=len(y)-positive,
                                                     empirical_FIT_positive_probability=positive/len(y))
                row["status"] = "SUPPORTED" if 0 < positive < len(y) else "DEGENERATE_ONE_CLASS"
            if row["status"] == "SUPPORTED": active[group].append(j)
            status[group].append(row)
    result = {"status": status, "active": active, "no_fitted_prior_for_unsupported": True}
    return {**result, "head_profile_sha256": models._sha(result)}


def prepare_fold(plan, *, shared_provider=None):
    """Authenticate new tasks on the exact old certified population before updates."""
    need(plan.get("fold_id") in prefix.FOLDS, "FOLD")
    checked = prefix.metadata(plan["inputs"]["old_fold_manifest"])
    old = checked["manifest_value"]; norm = checked["normalization"]
    need(old["fold_id"] == plan["fold_id"], "OLD_FOLD")
    cache = prefix._owners()[3]
    provider = cache.load_snapshot(old["source_snapshot"]) if shared_provider is None else shared_provider
    need(provider.input_binding(norm) == old["input_binding"], "EXACT_OLD_INPUT_NORMALIZATION")
    populations, certificates = {}, {}
    for population in ("fit", "score"):
        binding = plan["inputs"][population + "_population_certificate"]
        certificate = read(binding); descriptor = old[population]
        need(certificate["schema_version"] == dataset.SCHEMA + "_population_certificate"
             and certificate["fold_id"] == old["fold_id"]
             and certificate["population_role"] == population.upper()
             and certificate["source_snapshot"] == old["source_snapshot"]
             and certificate["source_dataset"] == old["source_dataset"]
             and certificate["original_arrays"] == descriptor["arrays"]
             and certificate["original_certificate"] == descriptor["certificate"]
             and certificate["TEST_rows"] == 0 and certificate["M1_used"] is False, "TARGET_ORIGINAL_POPULATION")
        for key in ("rows", "lower_ns", "upper_ns", "issue_ns_sha256", "source_rows_sha256"):
            need(certificate[key] == descriptor[key], "EXACT_OLD_AXIS_" + key)
        targets = dataset.load_model_targets(binding)
        schema = read(certificate["model_schema"])
        need(schema == dataset.model_schema(old["fold_id"], certificate["levels"])
             and schema["timeframes"] == list(models.TF)
             and len(targets["regression_names"]) == 35 and len(targets["event_names"]) == 40
             and targets["target_contract_sha256"] == certificate["target_contract_sha256"], "ALL_TF_TASK_SCHEMA")
        issue = targets["issue_ns"]
        need(len(issue) == descriptor["rows"] and models._array_sha(issue) == descriptor["issue_ns_sha256"]
             and np.all((issue >= descriptor["lower_ns"]) & (issue < descriptor["upper_ns"])), "EXACT_OLD_ISSUE_AXIS")
        positions = np.searchsorted(provider.issue_ns, issue).astype(np.int64)
        need(np.all(positions < len(provider.issue_ns)), "PROVIDER_AXIS_BOUNDS")
        source_rows = provider.source_row[positions]
        need(np.array_equal(provider.issue_ns[positions], issue) and provider.input_ready[positions].all()
             and source_rows.dtype == np.int64
             and models._array_sha(source_rows) == descriptor["source_rows_sha256"], "EXACT_PROVIDER_SOURCE_ROWS")
        for group in ("regression", "event"):
            mask = targets[group + "_mask"]
            need(np.all(targets[group + "_available_ns"][mask] < descriptor["upper_ns"]), "OWN_POPULATION_MATURITY")
        populations[population] = {"targets": targets, "source_rows": source_rows.copy(),
                                   "rows": np.arange(len(issue), dtype=np.int64)}
        certificates[population] = certificate
    need(certificates["fit"]["model_schema"] == certificates["score"]["model_schema"], "ONE_FOLD_HEAD_SEMANTICS")
    heads = supported_heads(populations["fit"]["targets"], cutoff_ns=old["fit"]["upper_ns"])
    for population in populations.values(): population["active_targets"] = _subset(population["targets"], heads["active"])
    fit = populations["fit"]
    stats = models.fit_stats(fit["active_targets"], fit["rows"], cutoff_ns=old["fit"]["upper_ns"]) if any(heads["active"].values()) else None
    view = models.contract(norm["execution_profile"])
    identity = {"fold_id": old["fold_id"], "inputs": {key: copy.deepcopy(plan["inputs"][key]) for key in
                   ("old_fold_manifest", "fit_population_certificate", "score_population_certificate")},
        "populations": {p: {k: old[p][k] for k in ("rows", "lower_ns", "upper_ns", "issue_ns_sha256", "source_rows_sha256")} for p in populations},
        "target_contract_sha256": fit["targets"]["target_contract_sha256"],
        "view_contract_sha256": view["contract_sha256"], "normalization_sha256": norm["contract_sha256"],
        "head_profile_sha256": heads["head_profile_sha256"], "fit_stats_sha256": stats["stats_sha256"] if stats else None,
        "recipe_sha256": models.recipe()["recipe_sha256"]}
    return {"identity": {**identity, "identity_sha256": models._sha(identity)}, "provider": provider,
            "normalization": norm, "view": view, "populations": populations, "heads": heads,
            "stats": stats, "certificates": certificates, "feature_gathers": 0, "feature_rows": 0,
            "feature_archive_decodes": int(shared_provider is None),
            "target_support_scan_passes": 1, "target_statistics_passes": int(stats is not None), "event_prior_fit_passes": int(bool(heads["active"]["event"])),
            "regression_loss_scale_fit_passes": int(bool(heads["active"]["regression"]))}


def _plan(plan, prepared, role):
    need(plan.get("role") == role and role in ROLES and plan.get("kind") in KINDS
         and plan.get("fold_id") == prepared["identity"]["fold_id"], "EXACT_STAGE")
    for key in ("old_fold_manifest", "fit_population_certificate", "score_population_certificate"):
        need(plan["inputs"][key] == prepared["identity"]["inputs"][key], "STAGE_INPUT_IDENTITY")
    need(plan.get("device") in ("cpu", "cuda"), "EXPLICIT_DEVICE")
    need(plan["kind"] != "lightgbm" or plan["device"] == "cpu", "GBDT_CPU_ONLY")


def attach_qualified_views(prepared, qualification_ref, bindings):
    """Reuse immutable own-normalized F32 views; never refit or infer categories."""
    qualification = read(qualification_ref)
    need(qualification["identity"] == prepared["identity"] and qualification["full_population_checked"] is True
         and type(bindings) is dict and set(bindings) == {"fit", "score"}, "CACHED_VIEW_IDENTITY")
    views = {}
    for population in ("fit", "score"):
        entry = bindings[population]
        need(set(entry) == {"flat", "category"}, "CACHED_VIEW_BINDINGS")
        for binding in entry.values(): need(ref(binding["path"]) == binding, "CACHED_VIEW_BYTES")
        flat = np.load(entry["flat"]["path"], mmap_mode="r", allow_pickle=False)
        category = np.load(entry["category"]["path"], mmap_mode="r", allow_pickle=False)
        expected = qualification["populations"][population]
        need(isinstance(flat, np.memmap) and flat.dtype == np.float32 and list(flat.shape) == expected["shape"]
             and category.dtype == np.int64 and category.shape == (len(flat), len(prepared["view"]["ctx_cat_names"])),
             "CACHED_VIEW_AXES")
        h = hashlib.sha256()
        for start in range(0, len(flat), models.BATCH_ROWS): h.update(flat[start:start+models.BATCH_ROWS].tobytes())
        need(h.hexdigest() == expected["flat_array_sha256"], "CACHED_VIEW_ARRAY_SHA")
        views[population] = (flat, category)
    prepared["qualified_views"] = views
    prepared["qualified_view_bindings"] = copy.deepcopy(bindings)


def _reader(prepared, population):
    data = prepared["populations"][population]
    def gather(rows):
        rows = np.asarray(rows)
        need(rows.dtype == np.int64 and rows.ndim == 1 and 0 < len(rows) <= models.BATCH_ROWS
             and rows.min() >= 0 and rows.max() < len(data["rows"]) and len(np.unique(rows)) == len(rows), "BOUNDED_FEATURE_ROWS")
        if "qualified_views" in prepared:
            flat, category = prepared["qualified_views"][population]
            part = np.array(flat[rows], dtype=np.float32, copy=True)
            shape = prepared["view"]["sequence_shape"]; width = int(np.prod(shape))
            value = {"flat_f32": part, "sequence_f32": part[:, :width].reshape(len(rows), *shape),
                "static_onehot_f32": part[:, width:], "static_cat_i64": np.array(category[rows], copy=True),
                "contract_sha256": prepared["view"]["contract_sha256"],
                "normalization_sha256": prepared["normalization"]["contract_sha256"]}
        else:
            packet = prepared["provider"].gather(data["source_rows"][rows], max_rows=models.BATCH_ROWS)
            value = models.take(packet, profile_binding=prepared["view"]["profile_binding"], input_normalization=prepared["normalization"])
        models._view(value, prepared["view"], prepared["normalization"]["contract_sha256"])
        prepared["feature_gathers"] += 1; prepared["feature_rows"] += len(rows)
        return value
    return gather


def qualify_features(plan, prepared, *, view_writer=None):
    """Stream all certified rows once; optional caller-owned F32 cache writer."""
    _plan(plan, prepared, "feature_qualification")
    need(view_writer is None or callable(view_writer), "VIEW_WRITER")
    started = time.monotonic(); result = {}
    for population, data in prepared["populations"].items():
        sha = hashlib.sha256(); reader = _reader(prepared, population); maximum_bytes = 0
        for start in range(0, len(data["rows"]), models.BATCH_ROWS):
            rows = data["rows"][start:start+models.BATCH_ROWS]; view = reader(rows)
            flat = view["flat_f32"]; sha.update(flat.tobytes()); maximum_bytes = max(maximum_bytes, sum(v.nbytes for v in view.values() if isinstance(v, np.ndarray)))
            if view_writer is not None: view_writer(population, rows.copy(), view)
        result[population] = {"rows": len(data["rows"]), "shape": [len(data["rows"]), prepared["view"]["flat_width"]],
                              "dtype": "<f4", "flat_array_sha256": sha.hexdigest(), "maximum_returned_view_bytes": maximum_bytes}
    return {"schema_version": SCHEMA + "_feature_qualification", "identity": prepared["identity"],
            "populations": result, "full_population_checked": True, "peak_RSS_bytes": _rss(),
            "seconds": time.monotonic()-started, "normalization_fits": 0, "model_fits": 0, "optimizer_updates": 0,
            "target_support_scan_passes": prepared["target_support_scan_passes"],
            "target_statistics_passes": prepared["target_statistics_passes"],
            "event_prior_fit_passes": prepared["event_prior_fit_passes"],
            "regression_loss_scale_fit_passes": prepared["regression_loss_scale_fit_passes"],
            "coverage": prepared["view"]["history_loss"], "full_native_equal_information_claim": False}


def _factory(model):
    value = {"kind": model.kind, "model_sha256": models.state_proof(model.state_dict()),
             "RNG_sha256": models.state_proof(models._rng()), "stats_sha256": model.stats["stats_sha256"],
             "view_contract_sha256": model.view_contract["contract_sha256"],
             "normalization_sha256": model.normalization_sha256,
             "module_modes": {name: part.training for name, part in model.named_modules()}, "optimizer_updates": 0}
    return {**value, "factory_sha256": models._sha(value)}


def _initial_reference(plan, prepared, model, initial):
    need(type(initial) is dict and initial.get("role") == "initial" and initial.get("complete") is True
         and initial.get("kind") == plan["kind"] and initial.get("identity") == prepared["identity"]
         and initial.get("optimizer_updates") == 0 and initial.get("full_FIT_rows") == len(prepared["populations"]["fit"]["rows"])
         and initial.get("factory") == _factory(model), "OWN_COMPLETED_INITIAL_FACTORY")


def primitive_predictions(prepared, population, predictions):
    """Prediction validity denotes fitted heads, independent of later outcome masks."""
    data = prepared["populations"][population]; t = data["targets"]; n = len(t["issue_ns"])
    out = {"issue_ns": t["issue_ns"].copy(), "source_rows": data["source_rows"].copy(),
           "regression_names": t["regression_names"], "event_names": t["event_names"],
           "regression": np.full(t["regression"].shape, np.nan, np.float64),
           "event_logits": np.full(t["event"].shape, np.nan, np.float64),
           "regression_prediction_valid": np.zeros(t["regression"].shape, np.bool_),
           "event_prediction_valid": np.zeros(t["event"].shape, np.bool_),
           "identity": copy.deepcopy(prepared["identity"]), "head_status": copy.deepcopy(prepared["heads"]["status"])}
    for group, key in (("regression", "regression"), ("event", "event_logits")):
        selected = prepared["heads"]["active"][group]; value = predictions[key]
        need(value.dtype == np.float64 and value.shape == (n, len(selected)) and np.isfinite(value).all(), "PRIMITIVE_PREDICTION_AXES")
        out[key][:, selected] = value; out[group + "_prediction_valid"][:, selected] = True
    return out


def _build(plan, prepared):
    need(prepared["stats"] is not None, "NO_SUPPORTED_FIT_TASKS")
    return models.build_model(plan["kind"], profile_binding=prepared["view"]["profile_binding"],
                              stats=prepared["stats"], normalization_sha256=prepared["normalization"]["contract_sha256"], device=plan["device"])


def _process_identity():
    from gx1.audit.qualify_native_m5_full_gc_direction_v1 import future_cpu_process_identity
    return future_cpu_process_identity()


def _stopped(identity):
    from gx1.audit.qualify_native_m5_full_gc_direction_v1 import future_cpu_parent_stopped
    future_cpu_parent_stopped(identity)


def _step(model, optimizer, prepared, rows):
    model.train(); optimizer.zero_grad(set_to_none=True)
    view = _reader(prepared, "fit")(rows)
    output = model(*models._tensors(model, view))
    loss, support = models.masked_loss(output, prepared["populations"]["fit"]["active_targets"], rows, model.stats)
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), models.recipe()["gradient_clip_norm"], error_if_nonfinite=True)
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    need(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "FINITE_TECHNICAL_STATE")
    return {"row_indices_sha256": models._array_sha(rows), "source_rows_sha256": models._array_sha(prepared["populations"]["fit"]["source_rows"][rows]),
            "rows": len(rows), "view_sha256": models._array_sha(view["flat_f32"]), "loss": float(loss.detach()), "support": support}


def _checkpoint(model, optimizer, cursor):
    return models.checkpoint(model, optimizer, cursor=cursor, curves=[])


def _gbdt_inputs(plan, prepared, flat_features):
    need(type(flat_features) is dict and set(flat_features) == {"fit", "score"}, "GBDT_QUALIFIED_F32_VIEWS_REQUIRED")
    qualification = read(plan["inputs"]["feature_qualification"])
    review = read(plan["inputs"]["gbdt_capacity_review"])
    need(qualification["identity"] == prepared["identity"] and qualification["full_population_checked"] is True
         and review["identity_sha256"] == prepared["identity"]["identity_sha256"]
         and review["feature_qualification"] == plan["inputs"]["feature_qualification"]
         and review["kind"] == "lightgbm"
         and review["recipe_sha256"] == models.recipe()["recipe_sha256"]
         and review["full_FIT_memory_measured"] is True and review["passed"] is True
         and type(review["peak_RSS_bytes"]) is int and 0 < review["peak_RSS_bytes"] < review["memory_limit_bytes"] <= 12*1024**3,
         "GBDT_MEASURED_CAPACITY_REQUIRED")
    for population, array in flat_features.items():
        binding = plan["inputs"][population + "_view_array"]
        need(ref(binding["path"]) == binding and isinstance(array, np.memmap) and array.mode == "r"
             and str(array.filename) == binding["path"] and array.dtype == np.float32
             and list(array.shape) == qualification["populations"][population]["shape"], "GBDT_FILE_BACKED_F32")
        sha = hashlib.sha256()
        for start in range(0, len(array), models.BATCH_ROWS):
            part = array[start:start+models.BATCH_ROWS]; need(np.isfinite(part).all(), "GBDT_FINITE_VIEW"); sha.update(part.tobytes())
        need(sha.hexdigest() == qualification["populations"][population]["flat_array_sha256"], "GBDT_SAME_QUALIFIED_VIEW")
    return flat_features


def run_stage(plan, prepared, *, initial_reference=None, resume_checkpoint=None, expected_next_proof=None, flat_features=None):
    """One exact role. Returned states/arrays require orchestrator immutable publication."""
    role = plan.get("role"); _plan(plan, prepared, role)
    need(role != "feature_qualification", "USE_QUALIFY_FEATURES")
    need(resume_checkpoint is None if role != "cold" else resume_checkpoint is not None, "COLD_ONLY_TECHNICAL_RESUME")
    need(plan["kind"] != "lightgbm" or role == "scientific", "GBDT_SCIENTIFIC_ONLY_MEASURED_CAPACITY")
    start = time.monotonic(); gathers = prepared["feature_gathers"]
    fit = prepared["populations"]["fit"]; rows = fit["rows"]; reader = _reader(prepared, "fit")
    base = {"schema_version": SCHEMA + "_result", "identity": copy.deepcopy(prepared["identity"]),
            "kind": plan["kind"], "role": role, "head_status": copy.deepcopy(prepared["heads"]["status"]),
            "research_only": True, "forecast_authority": False, "normalization_fits": 0, "score_driven_selection": False,
            "target_support_scan_passes": prepared["target_support_scan_passes"],
            "target_statistics_passes": prepared["target_statistics_passes"],
            "event_prior_fit_passes": prepared["event_prior_fit_passes"],
            "regression_loss_scale_fit_passes": prepared["regression_loss_scale_fit_passes"]}
    need(prepared["stats"] is not None, "NO_SUPPORTED_FIT_TASKS")
    if plan["kind"] == "lightgbm":
        matrices = _gbdt_inputs(plan, prepared, flat_features)
        stats = prepared["stats"]
        probability = np.asarray(stats["event_positive_probability"], np.float64)
        initial_prediction = {"regression": np.broadcast_to(np.asarray(stats["regression_mean"], np.float64),
                                              (len(rows), len(stats["regression_names"]))),
                              "event_logits": np.broadcast_to(np.log(probability)-np.log1p(-probability),
                                              (len(rows), len(stats["event_names"])))}
        initial_metrics = models.score_predictions(initial_prediction, fit["active_targets"], rows, stats)
        state = models.fit_lightgbm(matrices["fit"], fit["active_targets"], rows, cutoff_ns=prepared["identity"]["populations"]["fit"]["upper_ns"],
                 view_contract=prepared["view"], normalization_sha256=prepared["normalization"]["contract_sha256"])
        fit_prediction = models.predict_lightgbm(state, matrices["fit"])
        prediction = models.predict_lightgbm(state, matrices["score"])
        result = {"state": state, "model_fits": state["model_fits"], "optimizer_updates": 0,
                  "whole_FIT_INITIAL_metrics": initial_metrics,
                  "whole_FIT_metrics": models.score_predictions(fit_prediction, fit["active_targets"], rows, state["stats"]),
                  "boost_rounds_per_fitted_head": models.recipe()["lightgbm"]["boost_rounds"],
                  "SCORE_predictions": primitive_predictions(prepared, "score", prediction),
                  "initial_reference_scope": "own FIT mean/prior only; fixed-round boosters have no neural factory INITIAL", "complete": True}
    elif role == "initial":
        model = _build(plan, prepared); before = _factory(model)
        prediction = models.predict_model(model, reader, rows)
        metrics = models.score_predictions(prediction, fit["active_targets"], rows, prepared["stats"])
        need(before == _factory(model), "INITIAL_NONMUTATION")
        result = {"factory": before, "full_FIT_rows": len(rows), "metrics": metrics, "optimizer_updates": 0,
                  "full_FIT_predictions": primitive_predictions(prepared, "fit", prediction), "complete": True}
    elif role in ("warm", "cold"):
        need(len(rows) > models.BATCH_ROWS and len(rows) % models.BATCH_ROWS > 0, "REAL_TECHNICAL_TAIL")
        first = rows[:models.BATCH_ROWS]; tail = rows[-(len(rows) % models.BATCH_ROWS):]
        if role == "warm":
            model = _build(plan, prepared); _initial_reference(plan, prepared, model, initial_reference)
            optimizer = models._optimizer(model)
            steps = [_step(model, optimizer, prepared, take) for take in (first, tail)]
            cp2 = _checkpoint(model, optimizer, 2); third = _step(model, optimizer, prepared, first)
            cp3 = _checkpoint(model, optimizer, 3)
            result = {"checkpoint": cp2, "checkpoint_proof": models.state_proof(cp2), "next_checkpoint_proof": models.state_proof(cp3),
                      "next_step": third, "steps": steps, "process_identity": _process_identity(),
                      "optimizer_updates": 3, "technical_only": True, "complete": True}
        else:
            need(type(expected_next_proof) is dict and expected_next_proof["identity"] == prepared["identity"]
                 and expected_next_proof["kind"] == plan["kind"] and expected_next_proof["role"] == "warm"
                 and expected_next_proof["complete"] is True
                 and expected_next_proof["checkpoint_proof"] == models.state_proof(resume_checkpoint)
                 and resume_checkpoint["kind"] == plan["kind"]
                 and resume_checkpoint["cursor"] == 2 and resume_checkpoint["curves"] == [], "OWN_TECHNICAL_CHECKPOINT")
            need(expected_next_proof["process_identity"] != _process_identity(), "SEPARATE_COLD_PROCESS")
            _stopped(expected_next_proof["process_identity"])
            model, optimizer = models.restore_checkpoint(resume_checkpoint, profile_binding=prepared["view"]["profile_binding"],
                stats=prepared["stats"], normalization_sha256=prepared["normalization"]["contract_sha256"], device=plan["device"])
            need(models.state_proof(_checkpoint(model, optimizer, 2)) == expected_next_proof["checkpoint_proof"], "EXACT_RESTORED_STATE")
            third = _step(model, optimizer, prepared, first); cp3 = _checkpoint(model, optimizer, 3)
            need(models.state_proof(cp3) == expected_next_proof["next_checkpoint_proof"] and third == expected_next_proof["next_step"], "EXACT_NEXT_STEP")
            result = {"checkpoint": cp3, "checkpoint_proof": models.state_proof(cp3), "next_step": third,
                      "optimizer_updates": 1, "separate_stopped_parent_verified": True, "technical_only": True, "complete": True}
    else:
        def observe(model, stats):
            before = _factory(model); _initial_reference(plan, prepared, model, initial_reference)
            need(stats == prepared["stats"] and before == _factory(model), "FACTORY_OBSERVER_NONMUTATION")
        trained = models.fit_model(plan["kind"], reader, fit["active_targets"], rows,
            cutoff_ns=prepared["identity"]["populations"]["fit"]["upper_ns"], profile_binding=prepared["view"]["profile_binding"],
            normalization_sha256=prepared["normalization"]["contract_sha256"], device=plan["device"], factory_observer=observe)
        need(trained["complete_two_passes"] and trained["curves"][0]["metrics"] == initial_reference["metrics"], "SAME_WHOLE_FIT_INITIAL_CURVE")
        prediction = models.predict_model(trained["model"], _reader(prepared, "score"), prepared["populations"]["score"]["rows"])
        result = {"checkpoint": trained["checkpoint"], "checkpoint_proof": trained["checkpoint_proof"],
                  "curves": trained["curves"], "optimizer_updates": trained["optimizer_updates"],
                  "SCORE_predictions": primitive_predictions(prepared, "score", prediction), "complete": True}
    if role == "scientific":
        base["target_statistics_passes"] += 1
        base["event_prior_fit_passes"] += int(bool(prepared["heads"]["active"]["event"]))
        base["regression_loss_scale_fit_passes"] += int(bool(prepared["heads"]["active"]["regression"]))
    return {**base, **result, "seconds": time.monotonic()-start, "peak_RSS_bytes": _rss(),
            "feature_gathers": prepared["feature_gathers"]-gathers}


def task_gradient_panel(prepared, model, rows, *, training):
    """Explicit bounded panel; no extra optimizer update or automatic fit-stage pass."""
    rows = np.asarray(rows)
    need(rows.dtype == np.int64 and 0 < len(rows) <= models.BATCH_ROWS, "BOUNDED_GRADIENT_PANEL")
    need(model.stats == prepared["stats"] and model.view_contract == prepared["view"]
         and model.normalization_sha256 == prepared["normalization"]["contract_sha256"], "OWN_GRADIENT_MODEL")
    return models.task_gradients(model, _reader(prepared, "fit"), prepared["populations"]["fit"]["active_targets"], rows, training=training)
