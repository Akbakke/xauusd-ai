"""Capped replay of five mean-replaced blocks in the immutable native readout."""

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

from gx1.audit import native_m5_frozen_sequence_block_effect_v1 as effect
from gx1.audit import native_m5_frozen_sequence_readout_run_v1 as prior
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution

host, shared, authority = prior.host, prior.shared, prior.authority
readout, paired, axes = prior.readout, prior.paired, prior.axes
feature, review, model = readout.feature, readout.review, readout.model
NAME = "M5_FROZEN_NATIVE_SEQUENCE_BLOCK_EFFECT_20261214_001"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT"
DEADLINE = 420
PARENT_TERMINAL = {"path": str(prior.ROOT / "TERMINAL.json"),
                   "sha256": "b4924e91f6e6ba3ff9cc317d3de41c63d03c5a60a8c80ac8acf2e73fbccd7b37"}
PARENT_ARCHIVES = {
    name: {"path": str(shared.archive_paths(name, name=prior.NAME)[2]), "sha256": sha}
    for name, sha in (("SOURCE", "0760d1658394bd64c4e8fd917770a946dde3e147eeacbf68dbf68137d226243a"),
                      ("FINAL", "59c236401cfad30750fecfb15588457afa535870437712661efc7289d0afc65d"))
}
COMPARATORS = (*review.REFERENCES, paired.WARM)


def need(ok, label):
    if not ok:
        raise ValueError("FROZEN_SEQUENCE_BLOCK_EFFECT_" + label)


def parent_binding():
    terminal = host.read(PARENT_TERMINAL)
    result = host.read(terminal["result"])
    plan = host.read(terminal["plan"])
    capture = prior.capture_binding()
    need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0 and terminal["source_unchanged"] is True
         and terminal["plan"] == result["plan"] and terminal["claim"] == result["claim"]
         and terminal["test_data_used"] is result["test_data_used"] is False and result["fit_calls"] == 6
         and result["later"]["later_fit_calls"] == 0 and result["later"]["exact_archived_warm_and_reference_scores_replayed"]
         and plan["bound"] == paired.base.bindings() and plan["capture"] == capture,
         "EXACT_ARCHIVED_COMPLETE_READOUT")
    return {"terminal": PARENT_TERMINAL, "result": terminal["result"], "plan": terminal["plan"],
            "frozen_fit": result["frozen_fit"], **PARENT_ARCHIVES}, plan, capture


def plan_document():
    commit = host.git("rev-parse", "HEAD")
    host.head_clear(commit)
    qref = host.file_ref(QUALIFICATION)
    quality = host.read(qref, QUALIFICATION)
    need(quality["source_commit"] == commit and quality["focused_cases_passed"] > 0
         and quality["real_payloads_opened"] is False, "EXACT_SOURCE_QUALIFICATION")
    parent, original, capture = parent_binding()
    sources = tuple(dict.fromkeys((*effect.SOURCES,
        "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py",
        Path(__file__).resolve().relative_to(host.REPO).as_posix(),
        "gx1/contracts/native_m5_direction_io_firewall_v1.py", "gx1/contracts/gx1_capped_execution_v1.py",
        "scripts/gx1_capped_run.sh")))
    return {"schema_version": KEY, "source_commit": commit, "source_qualification": qref,
            "sources": [host.file_ref(host.REPO / filename) for filename in sources],
            "parent": parent, "bound": original["bound"], "capture": capture,
            "intervention": effect.contract(),
            "arms": list(readout.ARMS), "block_and_target_timeframes": list(model.TIMEFRAMES),
            "historical_folds": list(paired.YEARS), "later_months": list(model.LATER_MONTHS),
            "comparison": "Per-arm exact full replay and paired known-side scores against "
                          "each mean-replaced projection and the four fixed references. No selection.",
            "deadline_seconds": DEADLINE, "class": "producer", "memory": "12G", "swap": "512M",
            "fit_authorized": False, "TEST_authorized": False, "maximum_invocations": 1}


def validate_policy(policy, plan, binding, preflight):
    work = policy["current_work"]
    current = work["direction_low_adverse_work"]
    gate = policy[KEY]
    original = policy[prior.KEY]
    need(all(policy[k] is False for k in host.FLAGS) and current["TEST_authorized"] is False
         and original["status"] == "COMPLETE_CONSUMED"
         and all(original[k] == plan["parent"][k] for k in ("plan", "terminal", "result"))
         and work["latest_terminal"] == original["terminal"]
         and gate["fit_authorized"] is gate["TEST_authorized"] is gate["relaunch_authorized"] is False
         and gate["plan"] == binding and gate["execution_authorized"] is not preflight
         and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
         and gate["remaining_invocations"] == int(not preflight), "EXACT_CLOSED_FIT_POLICY")
    for status in (work, current):
        need(status["prepared_plan"] == (binding if preflight else None)
             and status["active_plan"] == (None if preflight else binding)
             and status["active_stage"] == (None if preflight else KEY), "EXACT_WORK_STAGE")
    return gate


def compare(logits, masks, section, full, expected, arm):
    need(full["support"] == expected["support"] == model.metrics._support(masks, section)
         and full["arms"]["candidate"] == expected["arms"][arm]
         and all(full["arms"][key] == expected["arms"][key] for key in review.REFERENCES)
         and paired._same_support(full["arms"]["candidate"], expected["arms"][paired.WARM]),
         "EXACT_FULL_REPLAY_AND_FIXED_QUIET")
    _, _, known, up = masks
    known = known[section]
    up = up[section][known]
    full_score = full["arms"]["candidate"]["side"]
    need(model.metrics._binary(logits[effect.FULL][section][known], up) == full_score, "EXACT_SIDE_SCORE_PATH")
    result = {}
    for block in effect.BLOCKS:
        candidate = model.metrics._binary(logits[block][section][known], up)
        result[block] = {"full_minus_omission": model._gains(full_score, candidate, model.SIDE_METRICS),
                         "omission_vs_reference": {key: model._gains(candidate, expected["arms"][key]["side"],
                                                                      model.SIDE_METRICS) for key in COMPARATORS}}
    return {"support": expected["support"], "full_vs_reference": {
        key: model._gains(full_score, expected["arms"][key]["side"], model.SIDE_METRICS) for key in COMPARATORS},
        "without": result}


def score_history(prepared, clocks, capture, fitted, expected):
    refs = prepared["bindings"]
    data = feature.links.load_five_tf_data(refs["train_inputs"], prepared["train"])
    warm, geometry = paired.projection.load_features(refs["train_inputs"], data["issue_ns"], data["source_rows"])
    need(geometry == prepared["warm"]["geometry"], "EXACT_HISTORICAL_FEATURE_GEOMETRY")
    positions = np.flatnonzero(axes._history_union(data["issue_ns"], clocks["folds"]))
    physical, cubes = prior.open_cohort(capture, "HISTORY", data, positions)
    flat = readout._matched_arrays(physical, cubes, data, positions)
    folds = {}
    for year in paired.YEARS:
        fold = review.bound_fold(data, prepared["state"], year)
        rows = np.searchsorted(positions, fold["score"])
        need(np.array_equal(positions[rows], fold["score"]), "EXACT_HISTORICAL_SCORE_ROWS")
        residual = feature.frozen_fold_feature_residual(warm, fold["score"], prepared["warm"],
                                                        prepared["starts"], year)
        reference = review._score_feature_bound(data, fold, year, residual)
        need(reference == prepared["warm"]["scores"]["folds"][year]["scores"], "EXACT_WARM_HISTORICAL_REPLAY")
        arms = {}
        for alias, arm in zip(paired.ARMS, readout.ARMS):
            variants = effect.block_corrections(flat[alias], rows, fitted["fits"][year][arm])
            full = review._score_feature_bound(data, fold, year, residual + variants[effect.FULL])["targets"]
            logits = {block: fold["score_offset"] + (residual + values) for block, values in variants.items()}
            arms[arm] = {tf: compare({block: values[:, i] for block, values in logits.items()},
                                     fold["heads"][tf]["score_masks"], slice(None), full[tf],
                                     expected[year]["targets"][tf], arm)
                         for i, tf in enumerate(model.TIMEFRAMES)}
        folds[year] = arms
    return folds


def score_development(prepared, capture, fitted, expected):
    refs = prepared["bindings"]
    data, coverage = paired.base.later.load_later_labels(refs["later_inputs"], prepared["dev"], all_timeframes=True)
    warm, geometry = paired.projection.load_features(refs["train_inputs"], data["issue_ns"], data["source_rows"], later=True)
    mature = np.flatnonzero(data["score_mature"])
    physical, cubes = prior.open_cohort(capture, "LATER", data, mature)
    flat = readout._matched_arrays(physical, cubes, data, mature)
    residual, vintage = feature.frozen_later_residual(warm, geometry, prepared["warm"])
    need(coverage == prepared["archived"]["data_coverage"] and geometry == prepared["archived"]["feature_geometry"]
         and vintage == fitted["frozen_base_vintage"], "EXACT_LATER_BOUNDARY_AND_VINTAGE")
    original = prepared["later_state"]["scores"]
    baseline = review.score_frozen_feature_later(data, prepared["state"], original, residual)
    need(baseline == prepared["archived"]["scores"], "EXACT_WARM_LATER_REPLAY")
    issue_months = data["issue_ns"][mature].astype("datetime64[ns]").astype("datetime64[M]")
    month_masks = {month: issue_months == np.datetime64(month, "M") for month in model.LATER_MONTHS}
    labels = [{k: data[k][:, i] for k in model.metrics._LABELS} for i in range(len(model.TIMEFRAMES))]
    masks = [model.metrics._masks(columns, mature) for columns in labels]
    state = np.column_stack([model.metrics._current_state({
        key: values[mature] for key, values in columns.items() if key.startswith("current_")
    }) for columns in labels])
    codes = np.ravel_multi_index(state.T, model.CODE_SHAPE)
    offsets = np.column_stack([prepared["tables"][tf]["side_by_code"][codes] for tf in model.TIMEFRAMES])
    arms = {}
    for alias, arm in zip(paired.ARMS, readout.ARMS):
        variants = effect.block_corrections(flat[alias], np.arange(len(mature)), fitted["fits"][readout.FROZEN_FOLD][arm])
        added = np.zeros_like(residual)
        added[mature] = variants[effect.FULL]
        full = review.score_frozen_feature_later(data, prepared["state"], original, residual + added)["targets"]
        logits = {block: offsets + (residual[mature] + values) for block, values in variants.items()}
        report = {}
        for i, tf in enumerate(model.TIMEFRAMES):
            cols = {block: values[:, i] for block, values in logits.items()}
            report[tf] = {"pooled": compare(cols, masks[i], slice(None), full[tf]["pooled"], expected[tf]["pooled"], arm),
                          "monthly": {month: compare(cols, masks[i], mask, full[tf]["monthly"][month],
                                                     expected[tf]["monthly"][month], arm)
                                      for month, mask in month_masks.items()}}
        arms[arm] = report
    return arms


def operation(binding, preflight):
    guard = prior.payload_guard()
    cap = require_capped_cpu_research_producer_execution()
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_ENVIRONMENT")
    plan = host.read(binding, PLAN)
    need(plan == plan_document() and not ROOT.exists() and not ROOT.is_symlink(), "EXACT_FRESH_PLAN")
    policy = host.file_ref(host.POLICY)
    gate = validate_policy(host.read(policy), plan, binding, preflight)
    shared.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    for label in PARENT_ARCHIVES:
        shared.archive_verified(plan["parent"][label], plan["parent"]["plan"], label, name=prior.NAME)
    prepared = paired.base.prepare(plan["bound"])
    clocks = axes.prepare(axes.bindings())
    fitted = host.read(plan["parent"]["frozen_fit"])
    result = host.read(plan["parent"]["result"])
    capture = plan["capture"]
    need(readout.validate_frozen(prepared, fitted, capture["result"]) == result["later"]["fit_sha256"]
         and not guard["open_counts"] and guard["denied"] == 0, "IMMUTABLE_FIT_WITH_PAYLOADS_CLOSED")
    boot = host.current_live_boot()
    if preflight:
        return {"status": PASS, "plan": binding, "execution": cap, "boot": boot}
    proof = host.read(gate["preflight"], PREFLIGHT)
    need(proof["status"] == PASS and proof["plan"] == binding and proof["boot"] == boot, "EXACT_PREFLIGHT_AND_BOOT")
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap, "boot": boot})
    terminal = feature.links.baseline.terminal_document
    started = time.monotonic()

    def timeout(_sig, _frame):
        raise TimeoutError("FROZEN_SEQUENCE_BLOCK_EFFECT_DEADLINE")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    try:
        payloads = plan["bound"]["payloads"]
        historical = [payloads["TRAIN_target"], payloads["features"], *prior.cache_files(capture, "HISTORY")]
        development = [payloads["DEV_tape"], payloads["features"], *prior.cache_files(capture, "LATER")]
        guard["allowed"] = {item["path"] for item in historical}
        history = score_history(prepared, clocks, capture, fitted, result["historical"])
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == 0, "HISTORY_ONLY_FIRST")
        history_opens = dict(guard["open_counts"])
        guard["allowed"] = {item["path"] for item in development}
        later = score_development(prepared, capture, fitted, result["later"]["targets"])
        guard["allowed"].update(item["path"] for item in historical)
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(host.file_ref(Path(item["path"])) == item for item in historical + development),
             "READ_ONLY_PAYLOAD_BOOKENDS")
        refs = plan["parent"]
        need(host.file_ref(Path(refs["frozen_fit"]["path"])) == refs["frozen_fit"]
             and plan == plan_document() and host.file_ref(host.POLICY) == policy
             and host.current_live_boot() == boot, "EXACT_UNCHANGED_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_MEMORY")
        outcome = host.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "historical": history, "later": later,
            "history_opens": history_opens, "payload_opens": guard["open_counts"], "exact_full_replayed_by_arm_and_period": True,
            "fit_calls": 0, "native_forwards": 0, "test_data_used": False, "seconds": time.monotonic() - started,
            "job_cgroup_peak_bytes": peak})
        end = terminal(binding, claim, result=outcome)
    except BaseException as exc:
        host.publish(ROOT / "TERMINAL.json", terminal(binding, claim, error=exc))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    return host.publish(ROOT / "TERMINAL.json", end)


def archive_phase(binding, label):
    host.capped()
    plan = host.read(binding, PLAN)
    need(plan == plan_document(), "EXACT_ARCHIVE_PLAN")
    if label == "SOURCE":
        refs = [binding, plan["source_qualification"], *plan["sources"], *plan["parent"].values()]
    else:
        term = host.file_ref(ROOT / "TERMINAL.json")
        end = host.read(term)
        policy = host.read(end["claim"])["policy"]
        need(end["plan"] == binding and end["test_data_used"] is False and host.file_ref(host.POLICY) == policy,
             "EXACT_ARCHIVE_TERMINAL")
        gate = host.read(policy)[KEY]
        refs = [binding, term, end["claim"], policy, gate["SOURCE_backup"], host.file_ref(PREFLIGHT), host.file_ref(RUN_LOG)]
        if end["status"] == "COMPLETE":
            refs.append(end["result"])
    members = {host.typed(ref): ref for ref in refs}
    return authority.write_local_archive(NAME, KEY, label, binding, members, paths=shared.archive_paths(label, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("preflight", "run", "SOURCE", "FINAL"))
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    ref = {"path": str(PLAN), "sha256": args.sha256}
    result = archive_phase(ref, args.phase) if args.phase.isupper() else operation(ref, args.phase == "preflight")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
