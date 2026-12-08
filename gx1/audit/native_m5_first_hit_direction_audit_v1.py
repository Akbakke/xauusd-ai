"""One-use CPU-only first-hit first-side ranking audit.

No-hit is not FLAT. First-side order requires two-sided prefix evidence.
Calendar-only marginal CDF contrast is a ranking score, not P(first UP).
The completed activity/direction decomposition helpers remain for reuse/tests.
"""
from __future__ import annotations
import sys
if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    _DIRECTION_FIREWALL = install_native_m5_direction_io_firewall()
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
from datetime import datetime, timezone
import numpy as np
from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as targets
from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import exact_auc
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_audit_execution, require_capped_lock_ancestry
from gx1.contracts.immutable_event_authority_v1 import _publish_bytes, _unique_json_object, _reject_json_constant, _finite_json_float

REPO = Path("/home/andre2/src/GX1_CURRENT")
EVIDENCE = Path("/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001")
POLICY = REPO / "NEXT_RUN_POLICY.json"
SELF = "gx1/audit/native_m5_first_hit_direction_audit_v1.py"
TEST = "tests/test_native_m5_first_hit_direction_audit_v1.py"
SCHEMA = "gx1_native_m5_first_hit_first_side_audit_v1"
NAME = "M5_FIRST_HIT_FIRST_SIDE_AUDIT_20261207_001"
SCOPE = {"path": str(EVIDENCE / "M5_FIRST_HIT_FIRST_SIDE_SOURCE_SCOPE_20261207_001.json"),
         "sha256": "400d58bb2c30854ed95c9ac72c4d3a7f4ac9c89d840db62d7462160259682147"}
HORIZONS = list(range(5, 241, 5))
BATCH = 96
FLAGS = ("training_enabled", "native_training_enabled", "full_epoch_training_allowed",
         "full_val_allowed", "native_launch_authorized", "exit_training_and_evaluation_this_wave")
LOGITS = "m5_first_hit_hazard_logits"
VALID = "m5_first_hit_prediction_valid"
MARKS = "m5_first_hit_risk_mean_atr"
PRED_KEYS = ("issue_ns", "source_rows", LOGITS, VALID)
BINARY = (".npz", ".npy", ".pt", ".parquet", ".safetensors")
REFERENCES = ("model_F32", "own_INITIAL_F32", "frozen_TRAIN_F64_constant")
JSON_INPUTS = ("scope_authorization", "task_contract", "fit_statistics", "initial_result", "initial_terminal",
               "train_plan", "train_result", "train_terminal", "train_certificate",
               "dev_plan", "dev_result", "dev_terminal", "dev_certificate", "dev_evaluation_contract")
NPZ_INPUTS = ("train_prediction", "train_targets", "dev_prediction", "dev_targets")
INPUTS = set(JSON_INPUTS + NPZ_INPUTS)
COUNT_COLUMNS = ("rows", "common_known", "UP_only", "DOWN_only", "both", "neither",
                 "UP_known_DOWN_unknown", "UP_unknown_DOWN_known", "both_unknown")
ERROR_COLUMNS = ("sum_two_marginal_Brier", "activity_SSE", "direction_contrast_SSE")
REQUIRED_OWNERS = {SELF, TEST, "gx1/audit/native_future_state_accuracy_bias_metrics_v1.py", "gx1/contracts/native_m5_first_hit_opportunity_targets_v1.py",
                   "gx1/contracts/native_m5_horizon_path_targets_v1.py",
                   "gx1/contracts/market_state_native_m5_targets_v1.py",
                   "gx1/features/htf_features.py", "gx1/features/technical_indicators_v1.py",
                   "gx1/contracts/xau_tape_provenance_v1.py",
                   "gx1/contracts/gx1_capped_execution_v1.py",
                   "gx1/contracts/immutable_event_authority_v1.py",
                   "gx1/contracts/native_m5_direction_io_firewall_v1.py"}


def need(ok, reason):
    if not bool(ok):
        raise RuntimeError("FIRST_HIT_DIRECTION_AUDIT_" + reason)


def typed(value):
    need(type(value) is dict and set(value) == {"path", "sha256"}
         and type(value["path"]) is str and Path(value["path"]).is_absolute()
         and type(value["sha256"]) is str and re.fullmatch("[0-9a-f]{64}", value["sha256"]), "TYPED_REF")
    return value


def ref(path):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and path.resolve() == path, "CANONICAL_FILE")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return {"path": str(path), "sha256": h.hexdigest()}


def read(binding):
    typed(binding)
    need(Path(binding["path"]).suffix == ".json" and ref(binding["path"]) == binding, "JSON_SHA")
    value = json.loads(Path(binding["path"]).read_text(), object_pairs_hook=_unique_json_object,
                       parse_constant=_reject_json_constant, parse_float=_finite_json_float)
    need(type(value) is dict, "JSON_OBJECT")
    return value


def publish(root, name, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path = Path(root) / name
    _publish_bytes(path, raw)
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def digest(array):
    need(isinstance(array, np.ndarray) and array.flags.c_contiguous and not array.dtype.hasobject, "ARRAY_STORAGE")
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def build_plan(*, inputs, source_owners, source_qualification, source_commit, existing_input_physical_backup, seconds):
    """Metadata-only constructor; root supplies every reference and explicit time budget."""
    need(type(seconds) is int and seconds > 0, "EXPLICIT_SECONDS")
    return {"schema_version": SCHEMA + "_plan", "name": NAME, "stage": NAME.lower(),
            "output_root": str(EVIDENCE / NAME), "inputs": inputs, "source_commit": source_commit,
            "source_owners": source_owners, "source_owner_count": len(source_owners),
            "operator": {"path": str(REPO / SELF), "sha256": source_owners[SELF]},
            "source_qualification": source_qualification,
            "existing_input_physical_backup": existing_input_physical_backup,
            "execution": {"class": "audit", "memory": "4G", "swap": "512M",
                          "numerical_threads": 1, "batch_rows": BATCH, "seconds": seconds},
            "physical_io": {"NPZ_archive_decodes": 4, "NPZ_arrays_decoded": 26,
                            "NPZ_file_SHA_checks": 8, "binary_opens": 12},
            "training_authorized": False, "TEST_authorized": False,
            "threshold_or_model_selection": False, "no_hit_is_FLAT": False}


def source_bookend(plan):
    git = lambda *args: subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()
    need(git("branch", "--show-current") == "work/gx1-current"
         and git("rev-parse", "HEAD") == plan["source_commit"], "CURRENT_HEAD")
    dirty = set(git("diff", "--name-only").splitlines()) | set(git("diff", "--cached", "--name-only").splitlines())
    need(dirty <= {"CURRENT_HANDOVER.md", "NEXT_RUN_POLICY.json"}, "FROZEN_SOURCE")
    for key, sha in plan["source_owners"].items():
        need(not Path(key).is_absolute() and ".." not in Path(key).parts
             and ref(REPO / key)["sha256"] == sha, "SOURCE_SHA:" + key)


def physical(backups, required):
    """Same receipt/membership predicates as the existing path-study physical owner."""
    members = set()
    need(type(backups) is dict and backups, "PHYSICAL_PAIRS")
    for pair in backups.values():
        need(type(pair) is dict and set(pair) == {"receipt", "manifest"}, "PHYSICAL_PAIR")
        receipt, manifest = (read(pair[key]) for key in ("receipt", "manifest"))
        need(receipt["manifest_sha256"] == pair["manifest"]["sha256"]
             and receipt["plan"] == manifest["plan"]
             and type(receipt["members_verified"]) is int
             and receipt["members_verified"] == len(manifest["files"])
             and all(receipt.get(key) is True for key in
                     ("separate_mac_disk", "F_FULLFSYNC", "independent_member_readback")), "PHYSICAL_RECEIPT")
        members.update((value["path"], value["sha256"]) for value in manifest["files"])
    need(all((value["path"], value["sha256"]) in members for value in required), "PHYSICAL_MEMBERS")


def require_parent_input_bindings(plan, docs):
    mappings = {
        "train": {"task_contract": "task_contract", "target_certificate": "train_certificate",
                  "target_arrays": "train_targets", "fit_statistics": "fit_statistics",
                  "initial_result": "initial_result", "initial_terminal": "initial_terminal"},
        "dev": {"task_contract": "task_contract", "target_certificate": "train_certificate",
                "fit_statistics": "fit_statistics", "initial_result": "initial_result",
                "initial_terminal": "initial_terminal", "eval_certificate": "dev_certificate",
                "eval_arrays": "dev_targets", "eval_contract": "dev_evaluation_contract"}}
    for population, mapping in mappings.items():
        for original_key, audit_key in mapping.items():
            need(docs[population + "_plan"]["inputs"][original_key] == plan["inputs"][audit_key],
                 "PARENT_INPUT_LINEAGE:" + population + ":" + original_key)
    need(docs["initial_terminal"]["plan"] == docs["initial_result"]["plan"]
         == docs["dev_plan"]["inputs"]["recipe_reference"], "INITIAL_PLAN_LINEAGE")


def validate_documents(plan, docs):
    require_parent_input_bindings(plan, docs)
    task, cert, stats = targets.require_model_data(docs["task_contract"], docs["train_certificate"], docs["fit_statistics"])
    need(task["horizon_minutes"] == HORIZONS and task["rows"] == 354550
         and task["nominal_batch_rows"] == BATCH, "TRAIN_TASK")
    initial, terminal = docs["initial_result"], docs["initial_terminal"]
    spec = initial["factory"]["model_contract"]
    targets._sealed(spec, "INITIAL_MODEL_SEAL")
    need(initial["complete"] is True and initial["role"] == "initial" and initial["test_data_used"] is False
         and initial["factory"]["authority"] == "INITIAL_ONLY_NOT_SCIENCE_INITIALIZER"
         and initial["readout"]["actual_device_raw_logits_and_marks_match_factory_exactly"] is True
         and terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
         and terminal["result"] == plan["inputs"]["initial_result"] and terminal["claim"] == initial["claim"]
         and spec["task_contract_sha256"] == task["contract_sha256"]
         and spec["target_certificate_sha256"] == cert["contract_sha256"]
         and spec["fit_statistics_sha256"] == stats["contract_sha256"]
         and spec["factory_latent_bias_float32"] == stats["factory_latent_bias_float32"], "OWN_INITIAL_F32")
    for population in ("train", "dev"):
        result, end, parent = (docs[population + suffix] for suffix in ("_result", "_terminal", "_plan"))
        need(result["complete"] is True and end["status"] == "COMPLETE" and end["exit_code"] == 0
             and end["result"] == plan["inputs"][population + "_result"]
             and end["claim"] == result["claim"] and end["plan"] == result["plan"] == plan["inputs"][population + "_plan"]
             and result["source_unchanged"] is True and result["test_data_used"] is False
             and parent["metadata"]["model_contract"] == spec, "COMPLETE_PARENT:" + population)
    train = docs["train_result"]["TRAIN_FINAL"]["prediction"]
    dev = docs["dev_result"]["prediction"]
    need(docs["train_plan"]["role"] == "scientific" and docs["train_result"]["one_epoch_completed"] is True
         and docs["dev_result"]["role"] == "frozen" and docs["dev_result"]["rows"] == 6024
         and docs["dev_result"]["population_role"] == "DEV_JUNE2026"
         and docs["dev_result"]["training_performed"] is False
         and docs["dev_result"]["TRAIN_statistics_modified"] is False
         and docs["dev_result"]["state_RNG_modes_outside_preserved"] is True, "PARENT_ROLES")
    devcert = targets._sealed(docs["dev_certificate"], "DEV_CERTIFICATE_SEAL")
    evaluation = targets._sealed(docs["dev_evaluation_contract"], "DEV_EVALUATION_SEAL")
    need(devcert["population_role"] == evaluation["population_role"] == "DEV_JUNE2026"
         and devcert["evaluation_contract"] == evaluation
         and devcert["evaluation_contract_sha256"] == evaluation["contract_sha256"]
         and evaluation["fit_target_certificate"] == cert
         and evaluation["fit_task_contract_sha256"] == task["contract_sha256"]
         and evaluation["fit_statistics_contract_sha256"] == stats["contract_sha256"]
         and devcert["rows"] == 6024 and devcert["horizon_minutes"] == HORIZONS
         and devcert["side_order"] == ["UP", "DOWN"]
         and devcert["observation_cutoff_ns"] == targets.TEST_START_NS
         and evaluation["June_is_reused_development"] is True, "HONEST_DEV_IDENTITY")
    for population, prediction, certificate in (("train", train, cert), ("dev", dev, devcert)):
        need(prediction["arrays"] == plan["inputs"][population + "_prediction"]
             and certificate["source_ref"] == plan["inputs"][population + "_targets"], "EXACT_POPULATION_INPUTS")
        headers = prediction["array_headers"]
        need(set(headers) == set(PRED_KEYS) | {MARKS}, "PREDICTION_KEYS")
        n = certificate["rows"]
        for key in headers:
            shape = [n] if key in ("issue_ns", "source_rows") else [n, 48, 2, 2] if key == MARKS else [n, 48, 2]
            dtype = "<i8" if key in ("issue_ns", "source_rows") else "|b1" if key == VALID else "<f4"
            value = headers[key]
            need(set(value) == {"shape", "dtype", "sha256"} and value["shape"] == shape and value["dtype"] == dtype
                 and re.fullmatch("[0-9a-f]{64}", value["sha256"]), "PREDICTION_HEADER")
        need(headers["issue_ns"]["sha256"] == certificate["issue_ns_sha256"]
             and headers["source_rows"]["sha256"] == certificate["source_rows_sha256"], "PREDICTION_TARGET_AXES")
    return {"train": (train["array_headers"], cert), "dev": (dev["array_headers"], devcert)}


def install_payload_guard(plan):
    allowed = {plan["inputs"][key]["path"] for key in NPZ_INPUTS}
    state = {"enabled": False, "denied_attempts": 0, "binary_opens": 0}
    need(not any(key == "torch" or key.startswith(("torch.", "gx1.models", "tensorflow", "jax", "sklearn"))
                 for key in sys.modules), "NO_MODEL_IMPORT")
    def audit(event, args):
        if event == "import" and args and (args[0] == "torch" or args[0].startswith(("torch.", "gx1.models", "tensorflow", "jax", "sklearn"))):
            raise PermissionError("FIRST_HIT_DIRECTION_AUDIT_MODEL_IMPORT")
        if event != "open" or not args or isinstance(args[0], int):
            return
        try:
            path = os.fsdecode(os.fspath(args[0]))
        except TypeError:
            return
        if Path(path).suffix.lower() not in BINARY:
            return
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        writing = isinstance(mode, str) and any(char in mode for char in "wa+x")
        writing |= isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if not state["enabled"] or path not in allowed or writing:
            state["denied_attempts"] += 1
            raise PermissionError("FIRST_HIT_DIRECTION_AUDIT_UNBOUND_PAYLOAD:" + path)
        state["binary_opens"] += 1
    sys.addaudithook(audit)
    return state


def inspect(path, sha256, *, preflight):
    binding = typed({"path": str(path), "sha256": sha256})
    need(Path.cwd() == REPO and Path(sys.executable).absolute() == REPO / ".venv/bin/python", "EXACT_CURRENT_PYTHON")
    plan = read(binding)
    need(plan["schema_version"] == SCHEMA + "_plan" and plan["name"] == NAME and plan["stage"] == NAME.lower()
         and Path(path) == EVIDENCE / (NAME + "_PLAN.json") and plan["output_root"] == str(EVIDENCE / NAME)
         and set(plan["inputs"]) == INPUTS and set(plan["source_owners"]) >= REQUIRED_OWNERS
         and plan["source_owner_count"] == len(plan["source_owners"])
         and plan["operator"] == {"path": str(REPO / SELF), "sha256": plan["source_owners"][SELF]}
         and all(plan[key] is False for key in ("training_authorized", "TEST_authorized", "threshold_or_model_selection", "no_hit_is_FLAT")), "EXACT_PLAN")
    need(plan["execution"] == {"class": "audit", "memory": "4G", "swap": "512M", "numerical_threads": 1,
                              "batch_rows": BATCH, "seconds": plan["execution"]["seconds"]}
         and type(plan["execution"]["seconds"]) is int and plan["execution"]["seconds"] > 0, "EXPLICIT_EXECUTION")
    need(plan["physical_io"] == {"NPZ_archive_decodes": 4, "NPZ_arrays_decoded": 26, "NPZ_file_SHA_checks": 8, "binary_opens": 12}, "EXACT_IO")
    need(not Path(plan["output_root"]).exists(), "FRESH_OUTPUT_ROOT")
    expected_argv = ["--plan-json", str(path), "--plan-sha256", sha256] + (["--preflight"] if preflight else [])
    need(Path(sys.argv[0]).absolute() == REPO / SELF and sys.argv[1:] == expected_argv, "EXACT_CLI")
    guard = install_payload_guard(plan)
    source_bookend(plan)
    docs = {key: read(plan["inputs"][key]) for key in JSON_INPUTS}
    scope = docs["scope_authorization"]
    need(plan["inputs"]["scope_authorization"] == SCOPE
         and scope["schema_version"] == "gx1_first_hit_first_side_source_scope_v1" and scope["name"] == NAME
         and scope["source_preparation_and_focused_CPU_tests_authorized"] is True
         and scope["horizon_minutes"] == HORIZONS and scope["references"] == list(REFERENCES)
         and all(scope[key] is False for key in ("actual_payload_execution_authorized",
                 "NN_or_checkpoint_or_feature_or_rawprice_or_fit_authorized", "TEST_authorized")), "SOURCE_SCOPE")
    for pop, prefix in (("TRAIN", "train"), ("DEV_JUNE2026", "dev")):
        need(scope["populations"][pop]["prediction"] == plan["inputs"][prefix + "_prediction"]
             and scope["populations"][pop]["result"] == plan["inputs"][prefix + "_result"], "SCOPE_POPULATION_BYTES")
    q = read(plan["source_qualification"])
    need(q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["operator"] == plan["operator"]
         and q["source_commit"] == plan["source_commit"] and q["scope_authorization"] == plan["inputs"]["scope_authorization"]
         and q["source_owner_scopes"][SCHEMA] == plan["source_owners"], "SCOPED_SOURCE_Q")
    metadata = validate_documents(plan, docs)
    physical(plan["existing_input_physical_backup"], [plan["inputs"][key] for key in NPZ_INPUTS])
    policy_ref = ref(POLICY)
    policy = read(policy_ref)
    gate = policy[plan["stage"]]
    work = policy["current_work"]["direction_low_adverse_work"]
    need(all(policy.get(key) is False for key in FLAGS) and gate["plan"] == binding
         and gate["source_qualification"] == plan["source_qualification"]
         and gate["status"] == ("PREPARED_NOT_ADMITTED" if preflight else "ADMITTED_ONE_USE")
         and gate["execution_authorized"] is (not preflight)
         and all(gate[key] is False for key in ("training_authorized", "TEST_authorized", "relaunch_authorized"))
         and all(type(gate[key]) is int and gate[key] == value for key, value in
                 {"max_invocations": 1, "claimed_invocations": 0, "completed_invocations": 0, "remaining_invocations": int(not preflight)}.items()), "EXACT_ONE_USE_GATE")
    if preflight:
        need(work["active_stage"] is None and work["active_plan"] is None and work["prepared_plan"] == binding, "PREPARED_WORK")
    else:
        need(work["active_stage"] == plan["stage"] and work["active_plan"] == binding and work["prepared_plan"] is None
             and gate["SOURCE_backup_verified"] is True, "ADMITTED_WORK")
        physical({"SOURCE": gate["SOURCE_backup"]},
                 [binding, plan["source_qualification"], plan["operator"]]
                 + [plan["inputs"][key] for key in JSON_INPUTS]
                 + [{"path": str(REPO / key), "sha256": value} for key, value in plan["source_owners"].items()])
    execution = require_capped_cpu_audit_execution()
    lock = require_capped_lock_ancestry()
    need(execution["memory_max"] == 4 * 1024**3 and execution["swap"] == 512 * 1024**2
         and execution["numerical_threads"] == 1, "EXACT_CPU_CAP")
    metadata_refs = [plan["inputs"][key] for key in JSON_INPUTS] + [plan["source_qualification"]]
    metadata_refs += [value for pair in plan["existing_input_physical_backup"].values() for value in pair.values()]
    if not preflight:
        metadata_refs += list(gate["SOURCE_backup"].values())
    return binding, plan, docs, metadata, policy_ref, guard, {"execution": execution, "lock": lock, "metadata_refs": metadata_refs}


def load_arrays(binding, headers, keys, counts):
    need(ref(binding["path"]) == binding, "NPZ_BEFORE_SHA")
    counts["NPZ_file_SHA_checks"] += 1
    with np.load(binding["path"], allow_pickle=False) as archive:
        need(len(archive.files) == len(set(archive.files)) and set(archive.files) == set(headers), "ARCHIVE_KEYS")
        arrays = {}
        for key in keys:
            value = archive[key]
            header = headers[key]
            need(value.dtype.str == header["dtype"] and list(value.shape) == header["shape"]
                 and digest(value) == header["sha256"], "DECODED_ARRAY:" + key)
            arrays[key] = value
    counts["NPZ_archive_decodes"] += 1
    counts["NPZ_arrays_decoded"] += len(keys)
    return arrays


def cdf_from_logits(logits, issue_ns):
    need(isinstance(logits, np.ndarray) and logits.dtype == np.float32 and logits.shape == (len(issue_ns), 48, 2)
         and np.isfinite(logits).all(), "F32_LOGITS")
    opened = targets.declared_open_mask(issue_ns, HORIZONS)
    log_survival = np.cumsum(np.where(opened[:, :, None], -np.logaddexp(0., logits.astype(np.float64)), 0.), axis=1)
    return -np.expm1(log_survival), opened


def occurrence_labels(ledger, lead):
    need(type(lead) is int and 1 <= lead <= 48, "LEAD")
    end, event, seen = (ledger[key] for key in ("risk_end_lead", "event_lead", "first_observed_positive_lead"))
    positive = (seen > 0) & (seen <= lead)
    negative = (end >= lead) & ((event == 0) | (event > lead))
    need(not np.any(positive & negative), "DISJOINT_LABEL_EVIDENCE")
    return positive, positive | negative


def _empty():
    return {"counts": np.zeros((48, len(COUNT_COLUMNS)), np.int64),
            "squared_error_sums": {key: np.zeros((48, 3), np.float64) for key in REFERENCES}}


def _add(target, packet):
    target["counts"] += packet["counts"]
    for key in REFERENCES:
        target["squared_error_sums"][key] += packet["squared_error_sums"][key]


def score_packet(ledger, forecasts):
    need(set(forecasts) == set(REFERENCES), "THREE_REFERENCES")
    n = len(ledger["issue_ns"])
    for p in forecasts.values():
        need(p.dtype == np.float64 and p.shape == (n, 48, 2) and np.isfinite(p).all()
             and np.all((p >= 0) & (p <= 1)), "CDF_DOMAIN")
    out = _empty()
    for j in range(48):
        positive, known = occurrence_labels(ledger, j + 1)
        common = known.all(axis=1)
        up, down = positive[:, 0], positive[:, 1]
        c = out["counts"][j]
        c[:] = [n, int(common.sum()), int((common & up & ~down).sum()), int((common & ~up & down).sum()),
                int((common & up & down).sum()), int((common & ~up & ~down).sum()),
                int((known[:, 0] & ~known[:, 1]).sum()), int((~known[:, 0] & known[:, 1]).sum()),
                int((~known[:, 0] & ~known[:, 1]).sum())]
        truth = positive[common].astype(np.float64)
        a, d = truth.sum(axis=1) / 2, (truth[:, 0] - truth[:, 1]) / 2
        for key, probability in forecasts.items():
            p = probability[common, j]
            ea = p.sum(axis=1) / 2 - a
            ed = (p[:, 0] - p[:, 1]) / 2 - d
            marginal = np.square(p - truth).sum(dtype=np.float64)
            activity, direction = np.square(ea).sum(dtype=np.float64), np.square(ed).sum(dtype=np.float64)
            bound = 8 * np.finfo(np.float64).eps * max(len(truth), 1) * max(1., abs(marginal), abs(2 * (activity + direction)))
            need(abs(marginal - 2 * (activity + direction)) <= bound, "BRIER_DECOMPOSITION_CLOSURE")
            out["squared_error_sums"][key][j] = (marginal, activity, direction)
    return out


def _finish(packet, *, means):
    out = {"counts": packet["counts"].tolist(),
           "squared_error_sums": {key: value.tolist() for key, value in packet["squared_error_sums"].items()}}
    if means:
        counts = packet["counts"][:, 1]
        out["means"] = {}
        for key, values in packet["squared_error_sums"].items():
            out["means"][key] = [[float(row[0] / (2 * count)), float(row[1] / count), float(row[2] / count)]
                                  if count else [None, None, None] for row, count in zip(values, counts)]
    return out


def audit_population(prediction, ledger, stats, initial):
    need(set(prediction) == set(PRED_KEYS) and np.array_equal(prediction["issue_ns"], ledger["issue_ns"])
         and np.array_equal(prediction["source_rows"], ledger["source_rows"]), "EXACT_PAYLOAD_AXES")
    need(prediction[VALID].dtype == np.bool_ and prediction[VALID].shape == prediction[LOGITS].shape
         and bool(prediction[VALID].all()), "ALL_GENUINE_PREDICTIONS_VALID")
    prior = np.asarray(stats["hazard_probability_float64"], np.float64)
    initial_z = np.asarray(initial["factory_latent_bias_float32"], np.float32)[:, :, 0].astype(np.float64)
    need(prior.shape == initial_z.shape == (48, 2) and np.all((prior > 0) & (prior < 1))
         and np.isfinite(initial_z).all(), "FROZEN_REFERENCE_DOMAIN")
    total = _empty()
    blocks = {"day_UTC": {}, "week_start_Monday_UTC": {}}
    for left in range(0, len(ledger["issue_ns"]), BATCH):
        right = min(left + BATCH, len(ledger["issue_ns"]))
        batch = {key: value[left:right] for key, value in ledger.items()}
        cdf, opened = cdf_from_logits(prediction[LOGITS][left:right], batch["issue_ns"])
        clock = opened[:, :, None]
        p32 = -np.expm1(np.cumsum(np.where(clock, -np.logaddexp(0., initial_z[None]), 0.), axis=1))
        p64 = -np.expm1(np.cumsum(np.where(clock, np.log1p(-prior[None]), 0.), axis=1))
        forecasts = dict(zip(REFERENCES, (cdf, p32, p64)))
        _add(total, score_packet(batch, forecasts))
        days = batch["issue_ns"].astype("datetime64[ns]").astype("datetime64[D]").astype(np.int64)
        for block_name, ids in (("day_UTC", days), ("week_start_Monday_UTC", days - (days + 3) % 7)):
            for block_id in np.unique(ids):
                selected = ids == block_id
                label = str(np.datetime64("1970-01-01") + np.timedelta64(int(block_id), "D"))
                packet = score_packet({key: value[selected] for key, value in batch.items()},
                                      {key: value[selected] for key, value in forecasts.items()})
                if label not in blocks[block_name]:
                    blocks[block_name][label] = _empty()
                _add(blocks[block_name][label], packet)
    for grouped in blocks.values():
        combined = _empty()
        for packet in grouped.values():
            _add(combined, packet)
        need(np.array_equal(combined["counts"], total["counts"]), "BLOCK_COUNT_CLOSURE")
        for key in REFERENCES:
            expected, actual = total["squared_error_sums"][key], combined["squared_error_sums"][key]
            bound = 8 * np.finfo(np.float64).eps * len(ledger["issue_ns"]) * np.maximum(1., np.maximum(np.abs(expected), np.abs(actual)))
            need(np.all(np.abs(expected - actual) <= bound), "BLOCK_ERROR_CLOSURE")
    return {"rows": len(ledger["issue_ns"]), "horizon_minutes": HORIZONS, "side_order": ["UP", "DOWN"],
            "count_columns": list(COUNT_COLUMNS), "error_sum_columns": list(ERROR_COLUMNS),
            "mean_columns": ["mean_two_marginal_Brier", "activity_MSE", "direction_contrast_MSE"],
            "common_known_same_for_all_references": True, "no_hit_is_FLAT": False,
            "CDF_clock": "declared_weekly_OPEN_from_issue_and_lead_never_future_masks",
            "score_scope": "per_horizon_double_side_observed_cohort_no_unconditional_calibration_claim",
            "CI_or_independent_samples_claimed": False, "pooled": _finish(total, means=True),
            "blocks": {key: {label: _finish(packet, means=False) for label, packet in sorted(values.items())}
                       for key, values in blocks.items()}}



FIRST_SIDE_COUNT_COLUMNS = ("rows", "first_side_known", "first_UP", "first_DOWN", "known_no_hit",
                            "same_bar_both_order_UNKNOWN", "other_order_UNKNOWN")
FIRST_SIDE_STRATA = ("known_only_one_occurrence", "later_both_occurrence", "other_side_occurrence_UNKNOWN")


def first_side_labels(ledger, lead):
    """Use the shared target authority for the previously audited exact formula."""
    need(type(lead) is int and 1 <= lead <= 48, "LEAD")
    return targets.first_side_labels(ledger, lead)


def _first_side_report(ledger, scores, *, include_strata, include_risk):
    n = len(ledger["issue_ns"])
    need(set(scores) == set(REFERENCES), "THREE_REFERENCES")
    for value in scores.values():
        need(value.dtype == np.float64 and value.shape == (n, 48) and np.isfinite(value).all()
             and np.all((value >= -1) & (value <= 1)), "CDF_CONTRAST_DOMAIN")
    counts = []
    auc = {key: [] for key in REFERENCES}
    strata_out = {name: {"counts": [], "coverage_of_all_rows": [], "AUC": {key: [] for key in REFERENCES}}
                  for name in FIRST_SIDE_STRATA} if include_strata else {}
    risk = []
    for j in range(48):
        up, down, no_hit, same_bar, other_unknown, strata = first_side_labels(ledger, j + 1)
        first_known = up | down
        count = int(first_known.sum())
        counts.append([n, count, int(up.sum()), int(down.sum()), int(no_hit.sum()),
                       int(same_bar.sum()), int(other_unknown.sum())])
        for key in REFERENCES:
            auc[key].append(exact_auc(scores[key][first_known, j], up[first_known]))
        for name, result in strata_out.items():
            selected = strata[name]
            size = int(selected.sum())
            result["counts"].append([size, int(up[selected].sum()), int(down[selected].sum())])
            result["coverage_of_all_rows"].append(size / n if n else None)
            for key in REFERENCES:
                result["AUC"][key].append(exact_auc(scores[key][selected, j], up[selected]))
        if include_risk:
            by_side = []
            for side, selected in enumerate((up, down)):
                marks = ledger["risk_mark_atr"][selected, side]
                need(np.isfinite(marks).all() and np.all(marks[:, 0] >= 0)
                     and np.all(marks[:, 1] >= marks[:, 0]), "FIRST_SIDE_RISK_BOUNDS")
                by_side.append({"count": len(marks), "sum_bounds_atr": marks.sum(axis=0).tolist(),
                    "mean_bounds_atr": marks.mean(axis=0).tolist() if len(marks) else [None, None],
                    "min_bounds_atr": marks.min(axis=0).tolist() if len(marks) else [None, None],
                    "max_bounds_atr": marks.max(axis=0).tolist() if len(marks) else [None, None]})
            risk.append(by_side)
    result = {"counts": counts, "coverage_of_all_rows": [row[1] / n if n else None for row in counts],
              "AUC": auc}
    if include_strata:
        result["strata"] = strata_out
    if include_risk:
        result["descriptive_first_side_prehit_MAE_bounds"] = risk
    return result


def audit_first_side_population(prediction, ledger, stats, initial):
    need(set(prediction) == set(PRED_KEYS) and np.array_equal(prediction["issue_ns"], ledger["issue_ns"])
         and np.array_equal(prediction["source_rows"], ledger["source_rows"]), "EXACT_PAYLOAD_AXES")
    need(prediction[VALID].dtype == np.bool_ and prediction[VALID].shape == prediction[LOGITS].shape
         and bool(prediction[VALID].all()), "ALL_GENUINE_PREDICTIONS_VALID")
    prior = np.asarray(stats["hazard_probability_float64"], np.float64)
    initial_z = np.asarray(initial["factory_latent_bias_float32"], np.float32)[:, :, 0].astype(np.float64)
    need(prior.shape == initial_z.shape == (48, 2) and np.all((prior > 0) & (prior < 1))
         and np.isfinite(initial_z).all(), "FROZEN_REFERENCE_DOMAIN")
    n = len(ledger["issue_ns"])
    scores = {key: np.empty((n, 48), np.float64) for key in REFERENCES}
    for left in range(0, n, BATCH):
        right = min(left + BATCH, n)
        cdf, opened = cdf_from_logits(prediction[LOGITS][left:right], ledger["issue_ns"][left:right])
        clock = opened[:, :, None]
        p32 = -np.expm1(np.cumsum(np.where(clock, -np.logaddexp(0., initial_z[None]), 0.), axis=1))
        p64 = -np.expm1(np.cumsum(np.where(clock, np.log1p(-prior[None]), 0.), axis=1))
        for key, value in zip(REFERENCES, (cdf, p32, p64)):
            scores[key][left:right] = value[:, :, 0] - value[:, :, 1]
    pooled = _first_side_report(ledger, scores, include_strata=True, include_risk=True)
    blocks = {"day_UTC": {}, "week_start_Monday_UTC": {}}
    days = ledger["issue_ns"].astype("datetime64[ns]").astype("datetime64[D]").astype(np.int64)
    for block_name, ids in (("day_UTC", days), ("week_start_Monday_UTC", days - (days + 3) % 7)):
        combined = np.zeros((48, len(FIRST_SIDE_COUNT_COLUMNS)), np.int64)
        block_ids, starts, sizes = np.unique(ids, return_index=True, return_counts=True)
        for block_id, start, size in zip(block_ids, starts, sizes):
            selected = slice(int(start), int(start + size))
            need(np.all(ids[selected] == block_id), "CONTIGUOUS_UTC_BLOCK")
            label = str(np.datetime64("1970-01-01") + np.timedelta64(int(block_id), "D"))
            packet = _first_side_report({key: value[selected] for key, value in ledger.items()},
                {key: value[selected] for key, value in scores.items()}, include_strata=False, include_risk=False)
            blocks[block_name][label] = packet
            combined += np.asarray(packet["counts"], np.int64)
        need(np.array_equal(combined, np.asarray(pooled["counts"], np.int64)), "FIRST_SIDE_BLOCK_COUNT_CLOSURE")
    return {"rows": n, "horizon_minutes": HORIZONS, "side_order": ["UP", "DOWN"],
            "count_columns": list(FIRST_SIDE_COUNT_COLUMNS),
            "stratum_count_columns": ["first_side_known", "first_UP", "first_DOWN"],
            "strata_are_descriptive_future_outcomes_not_selection_rules": True,
            "risk_mark_order": ["lower", "upper"], "risk_is_descriptive_never_cohort_filter": True,
            "same_first_side_known_cohort_for_all_references": True,
            "ranking_score": "calendar_only_CDF_UP_minus_CDF_DOWN_not_P_first_UP",
            "CDF_clock": "declared_weekly_OPEN_from_issue_and_lead_never_future_masks",
            "cross_side_independence_assumed": False, "no_hit_is_FLAT": False,
            "AUC_owner": "gx1.audit.native_future_state_accuracy_bias_metrics_v1.exact_auc",
            "AUC_ties": "exact_equal_score_half_credit", "absent_class_AUC": None,
            "CI_or_independent_samples_claimed": False, "pooled": pooled, "blocks": blocks}


def audit_truth_objective_coverage(ledger, state, path, *, cutoff_ns):
    """Describe existing truth support versus first-side supervision membership."""
    from gx1.contracts.native_future_state_provider_hlc_v1 import all_tf_provider_hlc_state_contract

    spec = all_tf_provider_hlc_state_contract()
    need(spec["schema_version"] == "gx1_native_m5_fully_future_state_dataset_v3_all_tf_provider_hlc",
         "TRUTH_COVERAGE_V3_HLC_CONTRACT")
    state_keys = {"issue_ns", "activity_known", "activity", "side_known", "side_up",
                  "state_window_complete", "state_hlc_observed", "provider_hlc_observed",
                  "target_start_ns", "validity_ns"}
    path_keys = {"issue_ns", "source_rows", "horizon_minutes", "endpoint_ns",
                 "terminal_observed", "terminal_move_price", "path_observed", "mfe_price",
                 "pre_mfe_mae_lower_price", "pre_mfe_mae_upper_price"}
    need(type(ledger) is dict and set(ledger) == set(targets.TARGET_KEYS)
         and type(state) is dict and set(state) == state_keys
         and type(path) is dict and set(path) == path_keys, "TRUTH_COVERAGE_EXACT_FIELDS")
    issue = ledger["issue_ns"]
    need(isinstance(issue, np.ndarray) and issue.dtype.str == "<i8"
         and issue.ndim == 1 and len(issue) > 0, "TRUTH_COVERAGE_ISSUE_STORAGE")
    n = len(issue)
    lower = int(np.datetime64("2021-01-01", "ns").astype(np.int64))
    upper = int(np.datetime64("2026-01-01", "ns").astype(np.int64))
    need(type(cutoff_ns) is int and lower < cutoff_ns <= upper
         and cutoff_ns % targets.TICK_NS == 0, "TRUTH_COVERAGE_TRAIN_CUTOFF")
    targets.validate_prefix_ledger_arrays(
        ledger, expected_rows=n, horizon_minutes=HORIZONS, lower_ns=lower,
        observation_cutoff_ns=cutoff_ns, issue_ns_sha256=digest(issue),
        source_rows_sha256=digest(ledger["source_rows"]))
    timeframes = spec["timeframes"]
    durations = np.asarray([spec["tf_duration_ns"][tf] for tf in timeframes], np.int64)
    raw_horizons = [5, 15, 60, 240, 1440]
    need(timeframes == ["M5", "M15", "H1", "H4", "D1"]
         and durations.tolist() == [v * 60_000_000_000 for v in raw_horizons],
         "TRUTH_COVERAGE_NATIVE_DURATIONS")
    for name, arrays, keys in (("STATE", state, state_keys), ("PATH", path, path_keys)):
        for key in keys:
            axis = key in ("issue_ns", "source_rows")
            sided = key in ("mfe_price", "pre_mfe_mae_lower_price", "pre_mfe_mae_upper_price")
            shape = [n] if axis else [5] if key == "horizon_minutes" else [n, 5, 2] if sided else [n, 5]
            integer = axis or key in ("horizon_minutes", "endpoint_ns", "target_start_ns", "validity_ns")
            floating = key in ("terminal_move_price", "mfe_price", "pre_mfe_mae_lower_price", "pre_mfe_mae_upper_price")
            dtype = "<i8" if integer else "<f8" if floating else "|b1"
            value = arrays[key]
            need(isinstance(value, np.ndarray) and value.dtype.str == dtype
                 and list(value.shape) == shape and value.flags.c_contiguous,
                 "TRUTH_COVERAGE_" + name + "_STORAGE:" + key)
    need(np.array_equal(state["issue_ns"], issue) and np.array_equal(path["issue_ns"], issue)
         and np.array_equal(path["source_rows"], ledger["source_rows"]),
         "TRUTH_COVERAGE_EXACT_JOIN_AXES")
    need(path["horizon_minutes"].tolist() == raw_horizons
         and np.array_equal(path["endpoint_ns"], issue[:, None] + durations[None]),
         "TRUTH_COVERAGE_ISSUE_PATH_ENDPOINTS")
    activity_known, activity, side_known, side_up = (
        state[k] for k in ("activity_known", "activity", "side_known", "side_up"))
    whole, observed, provider = (state[k] for k in (
        "state_window_complete", "state_hlc_observed", "provider_hlc_observed"))
    need(np.array_equal(observed, whole | provider)
         and not np.any(provider[:, 0])
         and np.all(~side_known | (activity_known & activity & observed))
         and np.all(~(activity_known & ~activity) | observed),
         "TRUTH_COVERAGE_EXISTING_V3_KNOWN_FACTS")
    starts, ends = state["target_start_ns"], state["validity_ns"]
    valid_window = ((starts >= issue[:, None]) & (ends > starts)
                    & (ends - starts == durations[None]) & (ends < cutoff_ns))
    need(np.all(~(activity_known | side_known | observed) | valid_window),
         "TRUTH_COVERAGE_KNOWN_NATIVE_WINDOW_AVAILABILITY")
    terminal, full_path = path["terminal_observed"], path["path_observed"]
    need(np.all(~(terminal | full_path) | (path["endpoint_ns"] < cutoff_ns))
         and np.isfinite(path["terminal_move_price"][terminal]).all(),
         "TRUTH_COVERAGE_KNOWN_TERMINAL")
    mfe, lo, hi = (path[k] for k in (
        "mfe_price", "pre_mfe_mae_lower_price", "pre_mfe_mae_upper_price"))
    need(np.isfinite(mfe[full_path]).all() and np.isfinite(lo[full_path]).all()
         and np.isfinite(hi[full_path]).all() and np.all(lo[full_path] >= 0)
         and np.all(hi[full_path] >= lo[full_path]), "TRUTH_COVERAGE_KNOWN_PATH_AND_BOUNDS")
    first_up, first_known = targets.first_side_supervision(ledger, HORIZONS)
    years = issue.astype("datetime64[ns]").astype("datetime64[Y]").astype(np.int64) + 1970
    need(np.all((years >= 2021) & (years <= 2025)), "TRUTH_COVERAGE_TRAIN_YEARS")
    cohorts = {"pooled": np.ones(n, bool),
               **{str(year): years == year for year in range(2021, 2026)}}
    partitions = {name: [] for name in cohorts}
    for j in range(48):
        up, down, no_hit, same_bar, unknown, _ = targets.first_side_labels(ledger, j + 1)
        need(np.array_equal(up, first_up[:, j])
             and np.array_equal(up | down, first_known[:, j]), "TRUTH_COVERAGE_CANONICAL_MASKS")
        for name, cohort in cohorts.items():
            row = [int(np.count_nonzero(cohort & value))
                   for value in (up, down, no_hit, same_bar, unknown)]
            need(sum(row) == int(cohort.sum()), "TRUTH_COVERAGE_PARTITION_CLOSURE")
            partitions[name].append(row)

    def fact(mask, cohort, j, *, native):
        selected = mask & cohort
        rows = int(selected.sum())
        known = first_known[selected].sum(axis=0, dtype=np.int64)
        matched = raw_horizons[j] if j < 4 else None
        value = {"rows": rows,
                 "all48_first_side_membership": np.column_stack((known, rows - known)).tolist(),
                 "matched_issue_duration_membership": None if matched is None else {
                     "horizon_minutes": matched,
                     "first_side_known": int(known[matched // 5 - 1]),
                     "first_side_not_known": rows - int(known[matched // 5 - 1])}}
        if native:
            value["unique_native_target_start_ns"] = int(np.unique(starts[selected, j]).size)
        return value

    reports = {}
    for name, cohort in cohorts.items():
        by_tf = {}
        for j, tf in enumerate(timeframes):
            state_facts = {
                "activity_known": activity_known[:, j],
                "ACTIVE": activity_known[:, j] & activity[:, j],
                "FLAT": activity_known[:, j] & ~activity[:, j],
                "side_known": side_known[:, j],
                "UP": side_known[:, j] & side_up[:, j],
                "DOWN": side_known[:, j] & ~side_up[:, j],
                "native_M5_window_complete": whole[:, j],
                "provider_hlc_observed": provider[:, j],
                "state_hlc_observed": observed[:, j],
                "provider_restored_without_native_complete": provider[:, j] & ~whole[:, j]}
            terminal_j, path_j = terminal[:, j], full_path[:, j]
            moves = path["terminal_move_price"][:, j]
            path_facts = {"terminal_known": terminal_j,
                          "terminal_UP": terminal_j & (moves > 0),
                          "terminal_zero": terminal_j & (moves == 0),
                          "terminal_DOWN": terminal_j & (moves < 0),
                          "path_known": path_j}
            for side, label in enumerate(("UP", "DOWN")):
                values = mfe[:, j, side]
                path_facts.update({
                    "signed_MFE_" + label + "_positive": path_j & (values > 0),
                    "signed_MFE_" + label + "_zero": path_j & (values == 0),
                    "signed_MFE_" + label + "_negative": path_j & (values < 0)})
            geometry = cohort & valid_window[:, j]
            delays = starts[geometry, j] - issue[geometry]
            equal = (starts[:, j] == issue) & (ends[:, j] == path["endpoint_ns"][:, j])
            by_tf[tf] = {
                "issue_duration_minutes": raw_horizons[j],
                "matched_first_side_horizon_minutes": raw_horizons[j] if j < 4 else None,
                "native_window_geometry": {
                    "available_metadata_rows": int(geometry.sum()),
                    "target_start_equals_issue_rows": int(np.count_nonzero(geometry & (starts[:, j] == issue))),
                    "target_start_after_issue_rows": int(np.count_nonzero(geometry & (starts[:, j] > issue))),
                    "minimum_target_start_delay_ns": int(delays.min()) if len(delays) else None,
                    "maximum_target_start_delay_ns": int(delays.max()) if len(delays) else None,
                    "state_equals_issue_anchored_RAW_window_rows": int(np.count_nonzero(geometry & equal)),
                    "state_differs_from_issue_anchored_RAW_window_rows": int(np.count_nonzero(geometry & ~equal))},
                "state_facts": {key: fact(mask, cohort, j, native=True) for key, mask in state_facts.items()},
                "issue_path_facts": {key: fact(mask, cohort, j, native=False) for key, mask in path_facts.items()},
                "pre_MFE_MAE_price_bounds": {
                    "known_path_rows": int(np.count_nonzero(cohort & path_j)),
                    "validated_side_cells": 2 * int(np.count_nonzero(cohort & path_j)),
                    "finite_0_le_lower_le_upper": True}}
        reports[name] = {"rows": int(cohort.sum()), "first_side_partition": partitions[name],
                         "timeframes": by_tf}
    need(sum(reports[str(y)]["rows"] for y in range(2021, 2026)) == n,
         "TRUTH_COVERAGE_YEAR_PARTITION")
    return {
        "schema_version": "gx1_first_side_truth_objective_coverage_v1",
        "population_role": "TRAIN", "rows": n, "cutoff_ns": cutoff_ns,
        "issue_ns_sha256": digest(issue), "source_rows_sha256": digest(ledger["source_rows"]),
        "state_contract_sha256": spec["contract_sha256"],
        "first_side_horizon_minutes": list(HORIZONS), "raw_horizon_minutes": raw_horizons,
        "side_order": ["UP", "DOWN"],
        "first_side_partition_columns": ["UP", "DOWN", "known_no_hit", "same_bar_order_UNKNOWN", "other_order_UNKNOWN"],
        "membership_columns": ["first_side_known", "first_side_not_known"],
        "first_side_supervision_headers": {
            key: {"shape": list(value.shape), "dtype": value.dtype.str, "sha256": digest(value)}
            for key, value in (("first_UP", first_up), ("first_side_known", first_known))},
        "membership_is_truth_agreement": False, "no_hit_or_unknown_is_FLAT": False,
        "future_outcome_filter": False, "new_labels_thresholds_or_fits": False,
        "repeated_TF_issues_are_independent_native_bars": False,
        "pooled": reports["pooled"],
        "years": {str(y): reports[str(y)] for y in range(2021, 2026)}}


def run(path, sha256, *, preflight=False):
    binding, plan, docs, metadata, policy_ref, guard, execution = inspect(path, sha256, preflight=preflight)
    if preflight:
        return {"status": "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL", "plan": binding, **execution}
    root = Path(plan["output_root"])
    root.mkdir()
    claim = publish(root, "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": execution,
                                        "pid": os.getpid(), "observed_utc": datetime.now(timezone.utc).isoformat()})
    counts = {key: 0 for key in plan["physical_io"]}
    guard["enabled"] = True
    def stop(signum, frame):
        raise RuntimeError("AUDIT_STOP_SIGNAL_" + str(signum))
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(plan["execution"]["seconds"])
    try:
        reports = {}
        for population in ("train", "dev"):
            headers, certificate = metadata[population]
            prediction = load_arrays(plan["inputs"][population + "_prediction"], headers, PRED_KEYS, counts)
            ledger = load_arrays(plan["inputs"][population + "_targets"], certificate["array_headers"], targets.TARGET_KEYS, counts)
            if population == "train":
                targets.validate_arrays(ledger, docs["task_contract"])
            else:
                targets.validate_prefix_ledger_arrays(ledger, expected_rows=certificate["rows"], horizon_minutes=HORIZONS,
                    lower_ns=certificate["lower_ns"], observation_cutoff_ns=certificate["observation_cutoff_ns"],
                    issue_ns_sha256=certificate["issue_ns_sha256"], source_rows_sha256=certificate["source_rows_sha256"])
            reports["TRAIN" if population == "train" else "DEV_JUNE2026"] = audit_first_side_population(
                prediction, ledger, docs["fit_statistics"], docs["initial_result"]["factory"]["model_contract"])
            del prediction, ledger
        for key in NPZ_INPUTS:
            need(ref(plan["inputs"][key]["path"]) == plan["inputs"][key], "NPZ_AFTER_SHA")
            counts["NPZ_file_SHA_checks"] += 1
        counts["binary_opens"] = guard["binary_opens"]
        need(counts == plan["physical_io"] and guard["denied_attempts"] == 0, "EXACT_PHYSICAL_IO")
        need(ref(path) == binding and ref(POLICY) == policy_ref, "PLAN_POLICY_BOOKENDS")
        for value in execution["metadata_refs"]:
            need(ref(value["path"]) == value, "INPUT_JSON_BOOKEND")
        source_bookend(plan)
        result = publish(root, "RESULT.json", {"schema_version": SCHEMA + "_result", "plan": binding, "claim": claim,
            "reports": reports, "counts": counts, "source_unchanged": True, "policy_unchanged": True,
            "all_input_bookends": True, "model_imports": 0, "NN_forwards": 0, "fits": 0,
            "test_data_used": False, "training_performed": False, "June_is_reused_development": True,
            "direction_or_FLAT_or_economic_edge_qualified": False})
        terminal = {"status": "COMPLETE", "exit_code": 0, "plan": binding, "claim": claim, "result": result,
                    "source_unchanged": True, "test_data_used": False}
        publish(root, "TERMINAL.json", terminal)
        return terminal
    except BaseException as exc:
        publish(root, "TERMINAL.json", {"status": "FAILED_CONSUMED", "exit_code": 1, "plan": binding, "claim": claim,
                "counts": counts, "error_type": type(exc).__name__, "error": str(exc), "test_data_used": False})
        raise
    finally:
        signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.plan_json, args.plan_sha256, preflight=args.preflight), sort_keys=True))


if __name__ == "__main__":
    main()
