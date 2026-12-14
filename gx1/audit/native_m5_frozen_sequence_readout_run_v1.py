"""Run the offline native readout behind the existing boot and capped CPU admission."""

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    DIRECTION_IO = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_five_tf_feature_residual_v1 as feature
from gx1.audit import native_m5_frozen_sequence_readout_v1 as readout

host, shared, authority = feature.host, feature.shared, feature.authority
paired, axes = readout.paired, readout.axes
BOOT = authority.FROZEN_SEQUENCE_READOUT_BOOT
NAME, KEY = BOOT.name, BOOT.name.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
CACHE_NAME = Path(BOOT.previous_terminal["path"]).parent.name
CACHE_ARCHIVES = {
    label: {"path": str(shared.archive_paths(label, name=CACHE_NAME)[2]), "sha256": sha}
    for label, sha in (("SOURCE", "77ae86fd8511013c1f95923aeca8c773a81143d1d44be9b60eb00b6caa1db42f"),
                       ("FINAL", "f5d7b55c951024ac260e83f1c2938920f6c39ac432c1642f0b0319a8989290ae"))
}
PREFLIGHT_PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT"
MEMORY = "12G"
DEADLINE = 660


def capture_binding():
    end = host.read(BOOT.previous_terminal)
    ref = end["result"]
    result = host.read(ref)
    readout.need(end["status"] == "COMPLETE" and end["exit_code"] == 0
                 and end["claim"] == result["claim"] and end["plan"] == result["plan"]
                 and end["source_unchanged"] is True
                 and end["test_data_used"] is result["test_data_used"] is False
                 and result["native_forwards"] == 2436
                 and result["fit_calls"] == result["target_payloads_opened"] == 0
                 and result["exact_unchanged_model_RNG_and_modes"] is True
                 and result["validated_previous_cuda_anchor"]["cuda_order_effect_summary_exact"] is True
                 and {k: v["rows"] for k, v in result["cohorts"].items()} == axes.COHORT_ROWS
                 and set(result["representations"]) == set(axes.COHORT_ROWS), "EXACT_COMPLETE_CAPTURE")
    capture_root = Path(ref["path"]).parent / "REPRESENTATIONS"
    for cohort, output in result["representations"].items():
        readout.need(set(output) == set(readout.ARMS), "EXACT_CAPTURE_ARMS")
        for arm, descriptor in output.items():
            path = capture_root / f"{cohort}_{arm.upper()}.npy"
            readout.need(Path(descriptor["file"]["path"]) == path and not path.is_symlink()
                         and path.is_file() and path.resolve() == path
                         and path.stat().st_size == descriptor["file_bytes"]
                         and descriptor["shape"] == [axes.COHORT_ROWS[cohort], 5, readout.WIDTH]
                         and descriptor["dtype"] == "<f4", "EXACT_CAPTURE_DESCRIPTOR")
    for label, receipt in CACHE_ARCHIVES.items():
        proof = host.read(receipt)
        readout.need(proof["plan"] == end["plan"] and proof["label"] == label
                     and proof["name"] == CACHE_NAME and proof["independent_member_readback"] is True
                     and proof["fsync_file_and_parent"] is True, "EXACT_CAPTURE_ARCHIVE_RECEIPT")
    return {"result": ref, "archives": CACHE_ARCHIVES, "cohorts": result["cohorts"],
            "representations": result["representations"]}


def scope():
    files = tuple(dict.fromkeys((*readout.SOURCES, __file__, authority.__file__,
                                 "tests/test_native_m5_frozen_sequence_readout_v1.py",
                                 "gx1/contracts/native_m5_direction_io_firewall_v1.py",
                                 "gx1/contracts/gx1_capped_execution_v1.py", "scripts/gx1_capped_run.sh")))
    capture = capture_binding()
    return {"schema_version": KEY, "role": "offline_cpu_matched_frozen_native_sequence_readout",
            "source_commit": host.git("rev-parse", "HEAD"),
            "sources": [host.file_ref(host.REPO / path) for path in files],
            "postmortem": capture["result"], "parent_result": capture["result"],
            "parent_terminal": BOOT.previous_terminal, "target_inputs": feature.links.data.input_refs(),
            "bound": paired.base.bindings(), "capture": capture, "readout": readout.contract(),
            "maximum_fits": 6, "deadline_seconds": DEADLINE, "invocations": 1, "memory": MEMORY,
            "swap": "512M", "TEST_authorized": False, "native_training_authorized": False,
            "budget_basis": "Six 75 s fit bounds with exact warm replay in the existing 660 s CPU budget. "
                            "Previous paired run measured 295 s and 10.27 GiB with wider contrasts."}


def build_plan(scope_ref, quality, boot):
    expected = host.read(scope_ref, SCOPE)
    proof = host.read(quality, BOOT.qual_path)
    readout.need(expected == scope() and proof["scope"] == scope_ref
                 and proof["source_commit"] == expected["source_commit"]
                 and proof["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
                 and proof["cases_passed"] > 0 and proof["real_models_or_data_loaded"] is False,
                 "EXACT_SOURCE_QUALIFICATION")
    return {**expected, "scope": scope_ref, "source_qualification": quality, "boot": boot}


def payload_guard():
    """A fresh process opens only frozen TRAIN inputs until the immutable fit is verified."""
    state = {"allowed": set(), "open_counts": {}, "denied": 0}
    suffixes = (".npy", ".npz", ".pt", ".parquet", ".safetensors")
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def audit(event, args):
        if event != "open" or not args or isinstance(args[0], int):
            return
        path = os.fsdecode(os.fspath(args[0]))
        filename = Path(path).name.lower()
        if not any(filename.endswith(suffix) or suffix + "." in filename for suffix in suffixes):
            return
        if path not in state["allowed"] or args[2] & write_flags:
            state["denied"] += 1
            raise PermissionError("FROZEN_NATIVE_SEQUENCE_READOUT_SEALED_PAYLOAD:" + path)
        state["open_counts"][path] = state["open_counts"].get(path, 0) + 1

    sys.addaudithook(audit)
    return state


def cache_files(capture, cohort):
    return [value["file"] for value in capture["representations"][cohort].values()]


def open_cohort(capture, cohort, labels, positions):
    physical = {key: labels[key][positions] for key in ("issue_ns", "source_rows")}
    geometry = capture["cohorts"][cohort]
    readout.need(len(physical["issue_ns"]) == geometry["rows"]
                 and all(feature.links.data._digest(value) == geometry[key + "_sha256"]
                         for key, value in physical.items()), "PHYSICAL_CACHE_AND_LABEL_CLOCK:" + cohort)
    matrices = {}
    for arm, descriptor in capture["representations"][cohort].items():
        ref = descriptor["file"]
        path = Path(ref["path"])
        readout.need(host.file_ref(path) == ref, "EXACT_MAPPED_CAPTURE_BYTES:" + arm)
        matrices[arm] = np.load(path, mmap_mode="r", allow_pickle=False)
    return physical, matrices


def operation(binding, preflight):
    guard = payload_guard()
    plan, policy, _, _, cap = shared.inspect_cpu_study(
        binding, preflight, boot_context=BOOT, build_expected_plan=build_plan)
    readout.need(cap["memory_max"] == 12 * 1024**3 and cap["swap"] == 512 * 1024**2,
                 "EXACT_CAPPED_CPU_MEMORY")
    prepared = paired.base.prepare(plan["bound"])
    clocks = axes.prepare(axes.bindings())
    readout.need(not guard["open_counts"] and guard["denied"] == 0, "PREFLIGHT_WITH_NO_PAYLOADS")
    if preflight:
        return {"status": PREFLIGHT_PASS, "plan": binding, "execution": cap}
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap})
    started = time.monotonic()

    def timeout(_sig, _frame):
        raise TimeoutError("FROZEN_NATIVE_SEQUENCE_READOUT_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    terminal = feature.links.baseline.terminal_document
    try:
        refs = plan["bound"]
        capture = plan["capture"]
        historical = [refs["payloads"][key] for key in ("TRAIN_target", "features")] + cache_files(capture, "HISTORY")
        development = [refs["payloads"]["DEV_tape"]] + cache_files(capture, "LATER")
        guard["allowed"] = {item["path"] for item in historical}
        train = feature.links.load_five_tf_data(refs["train_inputs"], prepared["train"])
        warm, geometry = paired.projection.load_features(refs["train_inputs"], train["issue_ns"], train["source_rows"])
        rows = np.flatnonzero(axes._history_union(train["issue_ns"], clocks["folds"]))
        positions, cubes = open_cohort(capture, "HISTORY", train, rows)
        fitted = readout.fit_history(prepared, train, warm, geometry, positions, cubes, capture["result"])
        del train, warm, cubes, positions, rows
        readout.need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == 0,
                     "ONLY_HISTORY_INPUTS_BEFORE_FREEZE")
        readout.need(fitted["test_data_used"] is False and fitted["fit_calls"] == plan["maximum_fits"],
                     "EXACT_OFFLINE_FIT_BUDGET")
        frozen = host.publish(ROOT / "FROZEN_FITS.json", fitted)
        fitted = host.read(frozen)
        readout.validate_frozen(prepared, fitted, capture["result"])
        history_opens = dict(guard["open_counts"])
        guard["allowed"] = {item["path"] for item in development + [refs["payloads"]["features"]]}
        dev, coverage = paired.base.later.load_later_labels(refs["later_inputs"], prepared["dev"], all_timeframes=True)
        warm, geometry = paired.projection.load_features(refs["train_inputs"], dev["issue_ns"], dev["source_rows"], later=True)
        positions, cubes = open_cohort(capture, "LATER", dev, np.flatnonzero(dev["score_mature"]))
        scored = readout.score_later(prepared, dev, coverage, warm, geometry, positions, cubes, capture["result"], fitted)
        del dev, warm, cubes, positions
        readout.need(scored["test_data_used"] is False and scored["later_fit_calls"] == 0
                     and host.file_ref(ROOT / "FROZEN_FITS.json") == frozen and guard["denied"] == 0
                     and DIRECTION_IO["denied_attempts"] == 0, "EXACT_NO_REFIT_AND_IMMUTABLE_FIT")
        guard["allowed"].update(item["path"] for item in historical)
        readout.need(set(guard["open_counts"]) == guard["allowed"]
                     and all(host.file_ref(Path(item["path"])) == item for item in historical + development),
                     "ALL_READONLY_PAYLOAD_BOOKENDS")
        authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                       source_qualification=plan["source_qualification"], context=BOOT)
        host.head_clear(plan["source_commit"])
        readout.need(host.file_ref(host.POLICY) == policy and host.file_ref(PLAN) == binding,
                     "FROZEN_PLAN_AND_POLICY")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        readout.need(0 < peak <= cap["memory_max"], "MEASURED_CAPPED_MEMORY")
        result = host.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "frozen_fit": frozen,
                              "historical": fitted["historical"], "later": scored, "history_opens": history_opens,
                              "payload_opens": guard["open_counts"], "fit_calls": fitted["fit_calls"],
                              "job_cgroup_peak_before_report_bytes": peak, "seconds": time.monotonic() - started,
                              "source_unchanged": True, "test_data_used": False})
        end = terminal(binding, claim, result=result)
    except BaseException as exc:
        host.publish(ROOT / "TERMINAL.json", terminal(binding, claim, error=exc))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(ROOT / "TERMINAL.json", end)


def archive_phase(binding, label):
    host.capped()
    plan = host.read(binding, PLAN)
    host.head_clear(plan["source_commit"])
    if label == "SOURCE":
        refs = [binding, *plan["sources"], plan["scope"], plan["source_qualification"], plan["postmortem"],
                *authority.boot_archive_refs(plan["boot"], context=BOOT), *CACHE_ARCHIVES.values()]
        refs.extend(plan["bound"][key] for key in ("later_plan", "later_terminal", "warm_plan", "warm_terminal"))
        refs = list({item["path"]: item for item in refs}.values())
    else:
        term = host.file_ref(ROOT / "TERMINAL.json")
        end = host.read(term)
        policy = host.read(end["claim"])["policy"]
        readout.need(host.file_ref(host.POLICY) == policy, "EXACT_CLAIM_POLICY")
        gate = host.read(policy)[KEY]
        refs = [binding, term, end["claim"], policy, gate["SOURCE_backup"], host.file_ref(PREFLIGHT),
                host.file_ref(RUN_LOG)]
        if end["status"] == "COMPLETE":
            refs.extend([end["result"], host.read(end["result"])["frozen_fit"]])
        elif (ROOT / "FROZEN_FITS.json").is_file():
            refs.append(host.file_ref(ROOT / "FROZEN_FITS.json"))
    return shared.archive_phase(label, binding, refs, boot_context=BOOT)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("inspect-pre", "dispatch", "inspect-post", "preflight", "run", "SOURCE", "FINAL"))
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.phase in ("inspect-pre", "dispatch", "inspect-post"):
        ref = {"path": str(BOOT.scope_path), "sha256": args.sha256}
        scoped = host.read(ref, BOOT.scope_path)
        result = authority.boot_phase(args.phase, ref, scoped["source_commit"], host.capped(), context=BOOT)
    else:
        ref = {"path": str(PLAN), "sha256": args.sha256}
        result = archive_phase(ref, args.phase) if args.phase.isupper() else operation(ref, args.phase == "preflight")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
