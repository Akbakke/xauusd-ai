"""One capped, no-fit D1 replay with matched rolling and provider outcomes."""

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

from gx1.audit import native_m5_d1_frozen_label_swap_v1 as swap
from gx1.audit import native_m5_d1_h4_observability_v1 as observability
from gx1.audit import native_m5_frozen_sequence_block_effect_run_v1 as previous
from gx1.audit import native_m5_provider_d1_probability_v1 as provider
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution

host, shared, authority = previous.host, previous.shared, previous.authority
readout, paired, axes = previous.readout, previous.paired, previous.axes
feature, review, model, truth = previous.feature, previous.review, previous.model, provider.truth
NAME = "M5_D1_FROZEN_LABEL_SWAP_20261214_001"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT"
D1 = model.TIMEFRAMES.index("D1")
ORDERED = "ordered"
DEADLINE = 300
BLOCK = {
    "terminal": {"path": str(previous.ROOT / "TERMINAL.json"),
                 "sha256": "8a7494b9945580de1856cb8764002b642845cffbc4cc444c129150a818ab88c4"},
    "result": {"path": str(previous.ROOT / "RESULT.json"),
               "sha256": "14994f74e5323b0ebf6568f182b0fbb20b324ab856f20619888a8473db810e90"},
    "SOURCE": {"path": str(shared.archive_paths("SOURCE", name=previous.NAME)[2]),
               "sha256": "2381dad2d8e953f0f5ae7a43c10609ef5d831f1caf7181f330ef85d9b2c0bee3"},
    "FINAL": {"path": str(shared.archive_paths("FINAL", name=previous.NAME)[2]),
              "sha256": "24c6b443c25a29cb5245a81d2f4de4d9106ddc6aada0d5c8e32369a0473d49e1"},
}
COVERAGE_NAME = Path(provider.COVERAGE["path"]).parent.name
COVERAGE = {
    "result": provider.COVERAGE,
    "terminal": {"path": str(Path(provider.COVERAGE["path"]).with_name("TERMINAL.json")),
                 "sha256": "56a469ffd45f205e71d6da75ff3118e8f4dca9dfe09d4fbf8f3327bc75387855"},
    "SOURCE": {"path": str(shared.archive_paths("SOURCE", name=COVERAGE_NAME)[2]),
               "sha256": "22b8379253f5fac5603175b58b41be402cf9e567a1c5a7dd45b095424ffd4c42"},
    "FINAL": {"path": str(shared.archive_paths("FINAL", name=COVERAGE_NAME)[2]),
              "sha256": "9ba9a94e271972fdd318c3edf5d51a4c2343b96b3b6561a4e88c4b41af3054f1"},
}


def need(ok, label):
    if not ok:
        raise ValueError("D1_FROZEN_LABEL_SWAP_" + label)


def inputs():
    readout_ref, readout_plan, capture = previous.parent_binding()
    block = host.read(BLOCK["terminal"])
    comparison = host.read(BLOCK["result"])
    coverage_end = host.read(COVERAGE["terminal"])
    coverage = host.read(COVERAGE["result"])
    for end, result, refs in ((block, comparison, BLOCK), (coverage_end, coverage, COVERAGE)):
        need(end["status"] == "COMPLETE" and end["exit_code"] == 0 and end["source_unchanged"] is True
             and end["result"] == refs["result"] and end["plan"] == result["plan"]
             and end["claim"] == result["claim"] and end["test_data_used"] is result["test_data_used"] is False,
             "EXACT_PREDECESSOR")
    block_plan, coverage_plan = host.read(block["plan"]), host.read(coverage_end["plan"])
    need(block_plan["parent"] == readout_ref and block_plan["capture"] == capture
         and comparison["exact_full_replayed_by_arm_and_period"] is True
         and comparison["fit_calls"] == comparison["native_forwards"] == 0
         and coverage_plan["train_target_inputs"] == readout_plan["target_inputs"]
         and coverage_plan["provider_d1_inputs"] == truth.provider_d1_inputs(), "EXACT_MATCHED_DATA_OWNERS")
    return readout_ref, readout_plan["bound"], capture, coverage_plan["provider_d1_inputs"]


def plan_document():
    commit = host.git("rev-parse", "HEAD")
    host.head_clear(commit)
    qref = host.file_ref(QUALIFICATION)
    proof = host.read(qref, QUALIFICATION)
    need(proof["source_commit"] == commit and proof["focused_cases_passed"] > 0
         and proof["real_payloads_opened"] is False, "EXACT_SOURCE_QUALIFICATION")
    original, bound, capture, provider_inputs = inputs()
    sources = tuple(dict.fromkeys((*readout.SOURCES, *observability.SOURCES, *provider.SOURCES, *swap.SOURCES,
        Path(__file__).resolve().relative_to(host.REPO).as_posix(),
        "gx1/audit/native_m5_frozen_sequence_block_effect_run_v1.py",
        "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py",
        "gx1/contracts/native_m5_direction_io_firewall_v1.py", "gx1/contracts/gx1_capped_execution_v1.py",
        "scripts/gx1_capped_run.sh")))
    return {"schema_version": KEY, "source_commit": commit, "source_qualification": qref,
            "sources": [host.file_ref(host.REPO / filename) for filename in sources],
            "parent": BLOCK, "coverage": COVERAGE, "readout": original, "bound": bound, "capture": capture,
            "provider_inputs": provider_inputs, "historical_folds": list(paired.YEARS),
            "later_months": list(model.LATER_MONTHS), "fixed_arm": ORDERED,
            "diagnosis": "Original rolling D1 on the full support, same forecasts on common support, "
                         "then swap outcomes only on that common support. Equal issue and equal authenticated UTC22 provider bar.",
            "metric_contract": swap.contract(), "deadline_seconds": DEADLINE,
            "class": "producer", "memory": "12G", "swap": "512M",
            "fit_authorized": False, "TEST_authorized": False, "maximum_invocations": 1}


def validate_policy(policy, plan, binding, preflight):
    work = policy["current_work"]
    current = work["direction_low_adverse_work"]
    gate = policy[KEY]
    old = policy[previous.KEY]
    physical = policy[COVERAGE_NAME.lower()]
    need(all(policy[k] is False for k in host.FLAGS) and current["TEST_authorized"] is False
         and old["status"] == physical["status"] == "COMPLETE_CONSUMED"
         and all(old[k] == plan["parent"][k] and physical[k] == plan["coverage"][k] for k in ("terminal", "result"))
         and work["latest_terminal"] == old["terminal"] and gate["plan"] == binding
         and gate["fit_authorized"] is gate["TEST_authorized"] is gate["relaunch_authorized"] is False
         and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
         and gate["execution_authorized"] is not preflight and gate["remaining_invocations"] == int(not preflight),
         "EXACT_CLOSED_FIT_POLICY")
    for node in (work, current):
        need(node["prepared_plan"] == (binding if preflight else None)
             and node["active_plan"] == (None if preflight else binding)
             and node["active_stage"] == (None if preflight else KEY), "EXACT_WORK_STAGE")
    return gate


def ordered_cache(capture, cohort, data, positions):
    sliced = capture["representations"][cohort][ORDERED]
    restricted = {**capture, "representations": {cohort: {ORDERED: sliced}}}
    _, arrays = previous.prior.open_cohort(restricted, cohort, data, positions)
    values = arrays[ORDERED]
    need(values.shape == tuple(sliced["shape"]) and values.dtype == np.dtype("<f4")
         and values.flags.c_contiguous and not values.flags.writeable, "EXACT_ORDERED_READ_ONLY_CACHE")
    return values.reshape(len(positions), -1)


def score_period(logits, masks, window, expected, support):
    known, up = masks[2:]
    need(model.metrics._support(masks, slice(None)) == expected["support"], "EXACT_ORIGINAL_ROLLING_SUPPORT")
    for arm, values in logits.items():
        archived = expected["arms"][ORDERED if arm == "candidate" else arm]["side"]
        need(model.metrics._binary(values[known], up[known]) == archived, "EXACT_ORIGINAL_ROLLING_SCORE:" + arm)
    provider._coverage_guard(window, support)
    common = known & window["side_known"]
    disagree = int(np.count_nonzero(common & (up != window["side_up"])))
    need(int(common.sum()) == support["among_both_known_active_sides_agree"] + disagree
         and disagree == support["among_both_known_active_sides_disagree"], "EXACT_COMMON_SIDE_ROWS_AND_DISAGREEMENTS")
    scored = swap.score_label_swap(logits, up, known, window["side_up"], window["side_known"], window["target_start_ns"])
    digest = feature.links.data._digest
    return {"truth": support, "scores": scored,
            "common_axis_sha256": {key: digest(window[key][common])
                                   for key in ("issue_ns", "source_rows", "target_start_ns")},
            "frozen_logit_sha256": {key: digest(values) for key, values in logits.items()}}


def provider_data(plan, role, data, meta, archived):
    values = truth.load_provider_d1(plan["provider_inputs"][role], role, meta[role])
    need(truth.compare_provider_d1(role, data, values) == archived[role], "EXACT_PAIRED_OUTCOME_CONTINGENCY:" + role)
    return truth.bind_provider_d1(role, data, values)


def historical(plan, prepared, clocks, fitted, expected, meta, archived):
    refs = prepared["bindings"]
    data = feature.links.load_five_tf_data(refs["train_inputs"], prepared["train"])
    aligned = provider_data(plan, "TRAIN", data, meta, archived)
    warm, geometry = paired.projection.load_features(refs["train_inputs"], data["issue_ns"], data["source_rows"])
    need(geometry == prepared["warm"]["geometry"], "EXACT_HISTORICAL_FEATURE_GEOMETRY")
    positions = np.flatnonzero(axes._history_union(data["issue_ns"], clocks["folds"]))
    native = ordered_cache(plan["capture"], "HISTORY", data, positions)
    result = {}
    for year, bounds in truth.provider_score_windows("TRAIN").items():
        fold = review.bound_fold(data, prepared["state"], year)
        window = truth.provider_fold_slice(data["issue_ns"], aligned, *bounds)
        rows = np.searchsorted(positions, fold["score"])
        need(np.array_equal(window["rows"], fold["score"]) and np.array_equal(positions[rows], fold["score"]),
             "EXACT_THREE_HISTORICAL_AXES")
        head = fold["heads"]["D1"]
        warm_values = feature.frozen_fold_feature_residual(warm, fold["score"], prepared["warm"],
                                                          prepared["starts"], year)
        values = paired._correction(native, rows, fitted["fits"][year][ORDERED])
        logits = {"candidate": head["score_offset"] + (warm_values[:, D1] + values[:, D1]),
                  **{name: head["references"][name][1] for name in ("persistence", "prior")}}
        result[year] = score_period(logits, head["score_masks"], window, expected[year]["targets"]["D1"],
                                    archived["TRAIN"]["by_score_period"][year])
    return result


def pooled_support(months):
    first = next(iter(months.values()))
    report = {}
    for key, value in first.items():
        if isinstance(value, dict):
            report[key] = {name: sum(m[key][name] for m in months.values()) for name in value}
        elif isinstance(value, list):
            report[key] = np.sum([m[key] for m in months.values()], axis=0).tolist()
        else:
            report[key] = sum(m[key] for m in months.values())
    return report


def development(plan, prepared, fitted, expected, meta, archived):
    refs = prepared["bindings"]
    data, coverage = paired.base.later.load_later_labels(refs["later_inputs"], prepared["dev"], all_timeframes=True)
    aligned = provider_data(plan, "DEV", data, meta, archived)
    by_month = archived["DEV"]["by_score_period"]
    windows, pool = provider.later_windows(data, aligned, by_month)
    rows = pool["rows"]
    warm, geometry = paired.projection.load_features(refs["train_inputs"], data["issue_ns"], data["source_rows"], later=True)
    native = ordered_cache(plan["capture"], "LATER", data, rows)
    residual, vintage = feature.frozen_later_residual(warm, geometry, prepared["warm"])
    need(coverage == prepared["archived"]["data_coverage"] and geometry == prepared["archived"]["feature_geometry"]
         and vintage == fitted["frozen_base_vintage"], "EXACT_LATER_BOUNDARY_AND_VINTAGE")
    values = paired._correction(native, np.arange(len(rows)), fitted["fits"][readout.FROZEN_FOLD][ORDERED])
    labels = {key: data[key][:, D1] for key in model.metrics._LABELS}
    masks = model.metrics._masks(labels, rows)
    states = np.column_stack([model.metrics._current_state({
        key: data[key][rows, i] for key in model.metrics._LABELS if key.startswith("current_")
    }) for i in range(len(model.TIMEFRAMES))])
    code = np.ravel_multi_index(states.T, model.CODE_SHAPE)
    table = prepared["tables"]["D1"]
    logits = {"candidate": table["side_by_code"][code] + (residual[rows, D1] + values[:, D1]),
              "persistence": table["side_persistence"][states[:, D1]],
              "prior": np.full(len(rows), table["side_prior"])}
    archive = expected["D1"]
    pooled = score_period(logits, masks, pool, archive["pooled"], pooled_support(by_month))
    monthly = {}
    for month, window in windows.items():
        region = np.searchsorted(rows, window["rows"])
        need(np.array_equal(rows[region], window["rows"]), "EXACT_MONTHLY_ROW_IDENTITY")
        monthly[month] = score_period({k: v[region] for k, v in logits.items()}, tuple(m[region] for m in masks),
                                      window, archive["monthly"][month], by_month[month])
    return {"pooled": pooled, "monthly": monthly}


def operation(binding, preflight):
    guard = previous.prior.payload_guard()
    cap = require_capped_cpu_research_producer_execution()
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_ENVIRONMENT")
    plan = host.read(binding, PLAN)
    need(plan == plan_document() and not ROOT.exists() and not ROOT.is_symlink(), "EXACT_FRESH_PLAN")
    policy = host.file_ref(host.POLICY)
    gate = validate_policy(host.read(policy), plan, binding, preflight)
    shared.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    for name, refs in ((previous.NAME, BLOCK), (COVERAGE_NAME, COVERAGE), (previous.prior.NAME, plan["readout"])):
        parent_plan = host.read(refs["terminal"])["plan"]
        for label in ("SOURCE", "FINAL"):
            shared.archive_verified(refs[label], parent_plan, label, name=name)
    prepared = paired.base.prepare(plan["bound"])
    clocks = axes.prepare(axes.bindings())
    fitted = host.read(plan["readout"]["frozen_fit"])
    expected = host.read(plan["readout"]["result"])
    archived = host.read(COVERAGE["result"])["scores"]["paired_D1_truth"]
    meta = {role: truth.validate_provider_d1_inputs(refs, role) for role, refs in plan["provider_inputs"].items()}
    need(readout.validate_frozen(prepared, fitted, plan["capture"]["result"]) == expected["later"]["fit_sha256"]
         and not guard["open_counts"] and guard["denied"] == 0, "EXACT_FROZEN_METADATA_WITH_PAYLOADS_CLOSED")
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
        raise TimeoutError("D1_FROZEN_LABEL_SWAP_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    try:
        refs = plan["bound"]["payloads"]
        cache = plan["capture"]["representations"]
        earlier = [refs["TRAIN_target"], refs["features"], cache["HISTORY"][ORDERED]["file"],
                   plan["provider_inputs"]["TRAIN"]["arrays"]]
        late = [refs["DEV_tape"], refs["features"], cache["LATER"][ORDERED]["file"],
                plan["provider_inputs"]["DEV"]["arrays"]]
        guard["allowed"] = {item["path"] for item in earlier}
        history = historical(plan, prepared, clocks, fitted, expected["historical"], meta, archived)
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == 0, "HISTORY_ONLY_FIRST")
        history_opens = dict(guard["open_counts"])
        guard["allowed"] = {item["path"] for item in late}
        later = development(plan, prepared, fitted, expected["later"]["targets"], meta, archived)
        guard["allowed"].update(item["path"] for item in earlier)
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(host.file_ref(Path(item["path"])) == item for item in earlier + late), "READ_ONLY_PAYLOADS")
        frozen = plan["readout"]["frozen_fit"]
        need(host.file_ref(Path(frozen["path"])) == frozen and plan == plan_document()
             and host.file_ref(host.POLICY) == policy and host.current_live_boot() == boot, "EXACT_UNCHANGED_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_MEMORY")
        result = host.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "historical": history, "later": later,
            "history_opens": history_opens, "payload_opens": guard["open_counts"], "exact_archived_rolling_replayed": True,
            "exact_archived_target_contingencies_replayed": True, "fit_calls": 0, "native_forwards": 0,
            "test_data_used": False, "seconds": time.monotonic() - started, "job_cgroup_peak_bytes": peak})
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
    need(plan == plan_document(), "EXACT_ARCHIVE_PLAN")
    if label == "SOURCE":
        refs = [binding, plan["source_qualification"], *plan["sources"], *plan["readout"].values(),
                *BLOCK.values(), *COVERAGE.values()]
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
