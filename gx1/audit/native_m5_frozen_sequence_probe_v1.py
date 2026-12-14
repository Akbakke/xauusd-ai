"""Frozen native history-order and actual input-contact witness."""

import ast
import hashlib
from pathlib import Path
import random
import subprocess
import time

import numpy as np

from gx1.audit import native_m5_anchored_sequence_order_v1 as order
from gx1.audit import native_m5_five_tf_direction_links_v1 as links
from gx1.audit import native_m5_price_fact_order_host_v1 as host
from gx1.audit import native_m5_full_direction_study_v1 as legacy
from gx1.audit import native_future_state_training_v1 as training
from gx1.audit import build_native_m5_ta_feature_cache_v1 as cache
from gx1.models import native_m5_conditional_direction_v1 as model_owner


ORIGINAL_NAME = "NATIVE_FULL_DIRECTION_CUDA_SCI_20261203_003"
ORIGINAL = host.EVIDENCE / ORIGINAL_NAME
ORIGINAL_COMMIT = "1fa86db91ab39faa83ae2cf159716b7f8825e5e4"
ORIGINAL_CUTOFF = 1640995200000000000
CURSOR = 1416
YEAR = 2023
CONTACT_ROWS = 16
OLD_PATH = "gx1/models/native_m5_conditional_direction_v1.py"
BODY_PATH = "gx1/models/entry_v10/entry_v10_ctx_hybrid_transformer.py"
UNCHANGED = tuple(dict.fromkeys((
    BODY_PATH, cache.__name__.replace(".", "/") + ".py",
    "gx1/contracts/market_state_ta_integrated_model_v1.py",
    "gx1/contracts/market_state_native_m5_feature_inputs_v1.py",
)))
SOURCE_PARTS = {
    OLD_PATH: ("build_relative_path_model", "relative_path_model_contract",
               "NativeConditionalDirectionModel", "NativeRelativePathMeanModel",
               "REPRESENTATION_PARAMETER_ROOTS"),
    "gx1/audit/native_future_state_training_v1.py": ("position", "checkpoint_proof"),
}
SOURCES = tuple(dict.fromkeys((
    "gx1/audit/native_m5_frozen_sequence_probe_v1.py",
    "gx1/audit/native_m5_anchored_sequence_order_v1.py",
    "tests/test_native_m5_anchored_sequence_order_v1.py",
    "gx1/audit/native_m5_full_direction_study_v1.py",
    "gx1/audit/qualify_native_m5_full_gc_direction_v1.py",
    *UNCHANGED, *SOURCE_PARTS, links.MODULE, *links.baseline.SOURCES,
)))


def pinned(path, sha):
    return {"path": str(path), "sha256": sha}


ORIGINAL_REFS = {
    "plan": pinned(ORIGINAL.with_name(ORIGINAL_NAME + "_PLAN.json"), "52c8c537830203dffa2288acab8ac4a928d8be16fc37a0780df349c7c0f660b9"),
    "terminal": pinned(ORIGINAL / "TERMINAL.json", "8c23d73f7a56764ad9ed746578e668da243d3a046a3d9438c2f2b10cb19b6f05"),
    "result": pinned(ORIGINAL / "RESULT.json", "cb2ee86610af871fff05379b58765458523ad26f4fc31b0b04454d96ac573b03"),
    "SOURCE_manifest": pinned(ORIGINAL.with_name(ORIGINAL_NAME + "_SOURCE_MANIFEST.json"), "9136b33ee64800fd255a700991edb1623f80186d010dc44716ebf6dd5f3ec9ab"),
    "SOURCE_receipt": pinned(ORIGINAL.with_name(ORIGINAL_NAME + "_SOURCE_RECEIPT.json"), "83647d09c6c8881e06f72ad503607f6f783ca125675da27132e7cc230fb5a0b5"),
    "FINAL_manifest": pinned(ORIGINAL.with_name(ORIGINAL_NAME + "_FINAL_MANIFEST.json"), "7d428641509e931e1016188d0aa5a663afe64e16c71861bbdc3dcf812aa0e0d9"),
    "FINAL_receipt": pinned(ORIGINAL.with_name(ORIGINAL_NAME + "_FINAL_RECEIPT.json"), "dfa48dee5d8bb1dbce90a32da8a4a1e19bad4286c37df801c26e852048ee5c0f"),
}


def need(ok, detail):
    if not ok:
        raise ValueError("NATIVE_FROZEN_SEQUENCE_PROBE_" + detail)


def _ast_parts(text, keys):
    tree = ast.parse(text)
    parts = {}
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in keys:
            need(name not in parts, "DISTINCT_SOURCE_OWNER:" + name)
            parts[name] = ast.dump(node, include_attributes=False)
    need(set(parts) == set(keys), "EXACT_SOURCE_DECLARATIONS")
    return parts


def _verify_original_source(plan):
    for rel in UNCHANGED:
        need(host.file_ref(host.REPO / rel)["sha256"] == plan["source_owners"][rel],
             "UNCHANGED_ORIGINAL_NATIVE_OWNER:" + rel)
    for rel, keys in SOURCE_PARTS.items():
        older = subprocess.check_output(
            ["git", "show", f"{ORIGINAL_COMMIT}:{rel}"], cwd=host.REPO)
        need(hashlib.sha256(older).hexdigest() == plan["source_owners"][rel]
             and _ast_parts(older.decode(), keys) == _ast_parts((host.REPO / rel).read_text(), keys),
             "UNCHANGED_ORIGINAL_STATE_METHODS:" + rel)


def bindings():
    p, t, result = (host.read(ORIGINAL_REFS[key]) for key in ("plan", "terminal", "result"))
    final = result["checkpoints"]["FINAL1416"]
    score = result["SCORE_predictions"]
    rolling = links.data.input_refs()
    need(t["plan"] == result["plan"] == ORIGINAL_REFS["plan"] and t["result"] == ORIGINAL_REFS["result"]
         and t["claim"] == result["claim"] and t["status"] == "COMPLETE" and t["exit_code"] == 0
         and t["test_data_used"] is result["TEST_accessed"] is False and result["source_unchanged"] is True
         and p["source_commit"] == ORIGINAL_COMMIT and p["model_function"] == "native_relative_path_mean"
         and "variant" not in p and p["schedule"]["logical_batches"] == result["counts"]["optimizer_updates"] == CURSOR
         and result["counts"]["model_restores"] == 0 and p["TEST_read_allowed"] is p["M1_used"] is p["GC_used"] is False
         and p["inputs"]["feature_archive"] == rolling["feature_archive"]
         and p["inputs"]["source_snapshot"] == rolling["feature_snapshot"], "COMPLETED_CHRONOLOGICAL_ORIGINAL")
    return {"original": ORIGINAL_REFS, "checkpoint_receipt": final["receipt"], "rolling": rolling,
            "payloads": {"checkpoint": final["checkpoint"], "old_score": score["arrays"],
                         "features": rolling["feature_archive"], "rolling_targets": rolling["direction_path_target_arrays"]}}


def _archive_members(plan, result, bound):
    for label in ("SOURCE", "FINAL"):
        manifest_ref = bound["original"][label + "_manifest"]
        m, r = host.read(manifest_ref), host.read(bound["original"][label + "_receipt"])
        need(m["plan"] == r["plan"] == bound["original"]["plan"] and m["label"] == r["label"] == label
             and r["manifest_sha256"] == manifest_ref["sha256"] and len(m["files"]) == r["members_verified"]
             and r["independent_member_readback"] is True and r["F_FULLFSYNC"] is True,
             "ORIGINAL_ARCHIVE_ATTESTATION:" + label)
        members = {f["path"]: f["sha256"] for f in m["files"]}
        required = [bound["original"]["plan"]]
        if label == "SOURCE":
            required += [plan["inputs"][key] for key in ("normalization", "input_binding", "source_snapshot",
                                                         "task_contract", "relative_fit_certificate", "relative_fit_statistics")]
        else:
            required += [bound["original"]["terminal"], bound["original"]["result"], result["claim"],
                         bound["checkpoint_receipt"], bound["payloads"]["checkpoint"], bound["payloads"]["old_score"]]
        need(all(members.get(ref["path"]) == ref["sha256"] for ref in required), "ORIGINAL_MEMBERS:" + label)


def prepare(bound):
    """Read only the archived metadata, with no model, arrays or checkpoint load."""
    need(bound == bindings(), "EXACT_BOUND_INPUT_REFS")
    plan, result = (host.read(bound["original"][key]) for key in ("plan", "result"))
    _archive_members(plan, result, bound)
    _verify_original_source(plan)
    docs = {key: host.read(plan["inputs"][key])
            for key in ("normalization", "input_binding", "task_contract", "relative_fit_certificate", "relative_fit_statistics")}
    spec = model_owner.relative_path_model_contract(
        input_normalization=docs["normalization"], input_binding=docs["input_binding"],
        architecture=plan["architecture"], task_contract=docs["task_contract"],
        target_certificate=docs["relative_fit_certificate"], fit_statistics=docs["relative_fit_statistics"])
    receipt = host.read(bound["checkpoint_receipt"])
    score = result["SCORE_predictions"]
    fit = docs["normalization"]["fit_population"]
    need(receipt["checkpoint"] == bound["payloads"]["checkpoint"] and receipt["plan"] == bound["original"]["plan"]
         and receipt["cursor"] == CURSOR and receipt["scientific_only"] is True
         and receipt["qualification_weights_used"] is False
         and fit["last_issue_ns"] < fit["cutoff_ns"] == ORIGINAL_CUTOFF == spec["fit_cutoff_ns"]
         and spec == plan["metadata"]["model_contract"] == result["metadata_identity"]["model_contract"]
         and score["model_contract_sha256"] == spec["contract_sha256"] and score["population_role"] == "SCORE"
         and score["rows"] == plan["metadata"]["SCORE_rows"] and score["array_headers"]["issue_ns"]["sha256"]
         == plan["metadata"]["SCORE_issue_ns_sha256"], "ORIGINAL_FIT_CUTOFF_AND_MODEL")
    cert, _ = links.data.validate_input_metadata(bound["rolling"])
    return {"bound": bound, "plan": plan, "docs": docs, "spec": spec, "checkpoint_receipt": receipt,
            "score": score, "cert": cert, "trajectory": result["trajectory"]}


def _restore(prepared):
    import torch
    from gx1.audit.qualify_native_m5_full_gc_direction_v1 import state_sha

    plan, docs = prepared["plan"], prepared["docs"]
    random.seed(plan["seed"])
    np.random.seed(plan["seed"])
    torch.random.default_generator.manual_seed(plan["seed"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    need(not torch.cuda.is_initialized(), "CPU_EXACT_ENVIRONMENT")
    model = model_owner.build_relative_path_model(
        input_normalization=docs["normalization"], input_binding=docs["input_binding"],
        architecture=plan["architecture"], task_contract=docs["task_contract"],
        target_certificate=docs["relative_fit_certificate"], fit_statistics=docs["relative_fit_statistics"],
        device=torch.device("cpu"))
    ref = prepared["bound"]["payloads"]["checkpoint"]
    need(host.file_ref(Path(ref["path"])) == ref, "PHYSICAL_CHECKPOINT_BYTES")
    saved = torch.load(ref["path"], map_location="cpu", weights_only=True)
    expected = prepared["checkpoint_receipt"]["proof"]
    need(saved["producer"]["original_plan"] == prepared["bound"]["original"]["plan"]
         and saved["producer"]["lane"] == "scientific"
         and saved["trajectory"] == prepared["trajectory"]
         and saved["trajectory"]["model_contract"] == prepared["spec"]
         and saved["position"] == training.position(plan["schedule"], CURSOR)
         and training.checkpoint_proof(saved) == expected, "EXACT_CHECKPOINT_TREE")
    model.load_state_dict(saved["model_state"], strict=True)
    need(state_sha(model.state_dict()) == expected["model_state"], "EXACT_STRICT_MODEL_STATE")
    return model.eval()


def _hidden(model, raw):
    import torch
    from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import model_finite_check_scope

    with torch.autocast(device_type="cpu", enabled=False), model_finite_check_scope("grouped"):
        return model.backbone(**{key: torch.from_numpy(value) for key, value in raw.items()},
                              research_representation_only=True, research_timeframe_representations=True)


def _call_shapes(model, raw):
    local = {name: [] for name in model.backbone.specialist_proj}
    mtf = {name: [] for name in model.backbone.mtf_family_proj}
    need(len(local) == len(mtf) == 8, "SAME_EIGHT_NATIVE_SPECIALISTS")
    handles = []
    for seen, modules in ((local, model.backbone.specialist_proj), (mtf, model.backbone.mtf_family_proj)):
        for name, module in modules.items():
            def record(_module, inputs, *, source=seen[name]):
                source.append(list(inputs[0].shape))
            handles.append(module.register_forward_pre_hook(record))
    try:
        hidden = _hidden(model, raw)["entry_q_timeframe_hidden"]
    finally:
        for handle in handles:
            handle.remove()
    rows = len(raw["snap_x"])
    local_axis = list(raw["seq_x"].shape[:2])
    mtf_axis = [list(raw[name].shape[:2]) for name in order.SEQUENCE_KEYS[1:]]
    need(all([shape[:2] for shape in trace] == [local_axis] for trace in local.values())
         and all([shape[:2] for shape in trace] == mtf_axis for trace in mtf.values())
         and tuple(hidden.shape) == (rows, 5, model.research_objective["d_model"]),
         "ACTUAL_FAMILY_AND_TIMEFRAME_CONTACT")
    return hidden, {"local": local, "mtf": mtf}


def _difference(left, right):
    delta = left.numpy().astype(np.float64) - right.numpy().astype(np.float64)
    return {"rms_by_output_tf": np.sqrt(np.square(delta).mean(axis=(0, 2))).tolist(),
            "max_abs_by_output_tf": np.abs(delta).max(axis=(0, 2)).tolist(),
            "changed_float_values_by_output_tf": np.count_nonzero(delta, axis=(0, 2)).tolist()}


def measure(prepared):
    import torch
    from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import model_finite_check_scope

    started = time.monotonic()
    bound = prepared["bound"]
    provider = cache.load_snapshot(bound["rolling"]["feature_snapshot"])
    targets = links.load_five_tf_data(bound["rolling"], prepared["cert"])
    source = targets["source_rows"]
    issue = targets["issue_ns"]
    score_ref = prepared["score"]
    original = legacy.decode_npz(score_ref["arrays"], score_ref["array_headers"])
    need(provider.input_binding(prepared["docs"]["normalization"]) == prepared["docs"]["input_binding"],
         "EXACT_AUTHENTIC_PROVIDER_NORMALIZER")
    n = prepared["plan"]["schedule"]["readout_batch_rows"]
    lower, upper = links._axis(YEAR)
    take = np.flatnonzero((issue >= lower) & (issue < upper - links.PURGE_NS))[:n]
    need(len(take) == n and len(original["issue_ns"]) == score_ref["rows"]
         and original["issue_ns"][0] >= ORIGINAL_CUTOFF
         and np.array_equal(provider.issue_ns[original["source_rows"][:n]], original["issue_ns"][:n])
         and np.array_equal(provider.issue_ns[source[take]], issue[take]), "MATCHED_PRETEST_ISSUE_AXES")
    hydrated = time.monotonic()
    model = _restore(prepared)
    restored = time.monotonic()
    before = legacy.cpu_state(model)

    start = time.monotonic()
    old_raw = provider.gather(original["source_rows"][:n], max_rows=n)
    raw = provider.gather(source[take], max_rows=n)
    gathered = time.monotonic()
    raw_hashes = {key: links.data._digest(value) for key, value in raw.items()}
    calls = 0

    def count_forward(_module, _args):
        nonlocal calls
        calls += 1
        need(calls <= 12, "FIXED_FORWARD_BUDGET")

    counter = model.backbone.register_forward_pre_hook(count_forward)
    with torch.inference_mode(), counter:
        old = _hidden(model, old_raw)["entry_q_timeframe_hidden"]
        with torch.autocast(device_type="cpu", enabled=False), model_finite_check_scope("grouped"):
            archived_path = model(**{key: torch.from_numpy(value) for key, value in old_raw.items()})
        same = model.readout(old[:, 0])
        need(torch.equal(same, archived_path["relative_path_mean_atr"])
             and bool(archived_path["relative_path_prediction_valid"].all())
             and bool(original["relative_path_prediction_valid"][:n].all()),
             "EXACT_SAME_CPU_NATIVE_HEAD_REPLAY")
        cuda_difference = np.abs(same.numpy().astype(np.float64) - original["relative_path_mean_atr"][:n])
        began = time.monotonic()
        ordered, families = _call_shapes(model, raw)
        ordered_seconds = time.monotonic() - began
        changed_raw = order.reverse_history(raw, order.SEQUENCE_KEYS)
        began = time.monotonic()
        reversed_hidden = _hidden(model, changed_raw)["entry_q_timeframe_hidden"]
        reversed_seconds = time.monotonic() - began
        repeated = _hidden(model, raw)["entry_q_timeframe_hidden"]
        need(torch.equal(ordered, repeated), "EXACT_CANONICAL_REPEAT")
        small_raw = {key: value[:CONTACT_ROWS] for key, value in raw.items()}
        small = _hidden(model, small_raw)["entry_q_timeframe_hidden"]
        by_lane = {}
        for lane in order.SEQUENCE_KEYS:
            changed = _hidden(model, order.reverse_history(small_raw, lane))["entry_q_timeframe_hidden"]
            by_lane[lane] = _difference(small, changed)
    need(calls == 12 and legacy.cpu_state(model) == before
         and {key: links.data._digest(value) for key, value in raw.items()} == raw_hashes,
         "EXACT_NO_MODEL_OR_RAW_MUTATION")
    from gx1.audit import native_m5_h1_dynamic_linear_v1 as masks
    support = {tf: masks._support(masks._masks({k: targets[k][:, i] for k in masks._LABELS}, take), slice(None))
               for i, tf in enumerate(links.TIMEFRAMES)}
    return {"engine": "canonical technical-only CPU float32 native frozen encoder",
            "original_fit_cutoff_ns": ORIGINAL_CUTOFF, "reference_2022_rows": n, "rolling_2023_rows": n,
            "isolated_lane_rows": CONTACT_ROWS, "rolling_issue_ns_sha256": links.data._digest(issue[take]),
            "rolling_source_rows_sha256": links.data._digest(source[take]), "rolling_support": support,
            "raw_packet_hashes": raw_hashes, "family_projection_input_shapes": families,
            "same_cpu_original_head_replay_bit_exact": True, "same_cpu_rolling_repeat_bit_exact": True,
            "original_2022_archived_CUDA_absolute_delta": {"mean": float(cuda_difference.mean()),
                                                         "max": float(cuda_difference.max())},
            "all_six_lanes": _difference(ordered, reversed_hidden), "by_input_lane": by_lane,
            "timeframes": list(links.TIMEFRAMES), "payload_preparation_seconds": hydrated - started,
            "strict_restore_seconds": restored - hydrated, "two_native_gathers_seconds": gathered - start,
            "ordered_B96_seconds": ordered_seconds, "reversed_B96_seconds": reversed_seconds,
            "native_forwards": calls, "fit_calls": 0, "normalization_fits": 0, "optimizer_constructions": 0,
            "exact_unchanged_model_and_input": True, "rolling_probabilities_scored": False,
            "test_data_used": False, "seconds": time.monotonic() - started}
