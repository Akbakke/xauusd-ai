"""One matched M15 QUIET fit changing only the known lead support."""

import argparse
import json
import signal
import time
from pathlib import Path

if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    DIRECTION_IO = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_m15_quiet_full_lead_fit_v1 as control
from gx1.audit import native_m5_m15_quiet_offset_run_v1 as baseline

h, readout, authority, shared, score = baseline.h, baseline.readout, baseline.authority, baseline.shared, baseline.score
archive = baseline.attribution
BOOT = authority.M15_QUIET_FULL_LEAD_BOOT
NAME, KEY = BOOT.name, BOOT.name.lower()
ROOT = h.EVIDENCE / NAME
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PLAN = ROOT.with_name(NAME + "_PLAN.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
FREEZE = ROOT / "FROZEN_FIT.json"
M15 = baseline.M15
FIT_ROWS, WIDTH = 212_508, 640
FIT_SECONDS = 180
ASSESSMENTS = ("pooled", "native_query")
RANK = ("AUC", "positive_AP", "negative_AP")
PROPER = ("NLL", "Brier")
TESTS = (
    "tests/test_native_m5_m15_quiet_full_lead_fit_v1.py",
    "tests/test_native_m5_m15_quiet_full_lead_run_v1.py",
    "tests/test_native_m5_turn_quiet_readout_score_v1.py",
    "tests/test_native_m5_m15_quiet_offset_score_v1.py",
    "tests/test_native_m5_turn_quiet_readout_fit_v1.py",
)
SOURCES = tuple(dict.fromkeys((
    "gx1/audit/native_m5_m15_quiet_full_lead_run_v1.py",
    "gx1/audit/native_m5_m15_quiet_full_lead_fit_v1.py",
    *baseline.SOURCES, *readout.readout_sources(), *TESTS,
)))


def need(ok, detail):
    if not ok:
        raise ValueError("M15_QUIET_FULL_LEAD_" + detail)


def scope_document():
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    previous = h.read(BOOT.previous_terminal)
    source = h.read(archive.PARENT_TERMINAL)
    old = h.read(source["plan"])
    refs = readout.inputs()
    member_refs = h.read(h.read(archive.PARENT_FINAL)["manifest"])["members"]
    need(previous["status"] == source["status"] == "COMPLETE"
         and previous["source_unchanged"] is source["source_unchanged"] is True
         and previous["test_data_used"] is source["test_data_used"] is False
         and old["inputs"] == refs and all(any(all(item[k] == v for k, v in exact.items())
                 for item in member_refs) for exact in (archive.FROZEN_FIT, source["result"])),
         "AUTHENTIC_COMPARATOR")
    fits = h.read(archive.FROZEN_FIT)
    need(readout.validate_frozen(fits, source["plan"], refs), "FROZEN_COMPARATOR_CONVERGED")
    cell = fits["fits"][readout.LAST]
    need(cell["fit_rows"] == FIT_ROWS and cell["fit"]["fit"]["feature_width"] == WIDTH, "EXACT_FIT_GEOMETRY")
    matrices = refs["capture"]["representations"]
    return {
        "schema_version": KEY, "source_commit": commit,
        "sources": [h.file_ref(h.REPO / name) for name in SOURCES],
        "inputs": refs, "target_inputs": old["target_inputs"], "axes_inputs": old["axes_inputs"],
        "fit_payloads": [refs["history_target"], matrices["HISTORY"]["ordered"]["file"]],
        "later_payloads": [refs["later_target"], matrices["LATER"]["ordered"]["file"]],
        "parent_terminal": BOOT.previous_terminal, "parent_result": previous["result"],
        "original_readout_plan": source["plan"], "original_readout_result": source["result"],
        "frozen_native_readout": archive.FROZEN_FIT, "fit_axis": cell["reference"]["fit_axis"],
        "fit_law": "Single M15 QUIET no-intercept 640-coordinate feature residual, archived 2025 prefix and scaler, "
                   "original activity mask and own-state offset. Change only 9 anchors to all 288 known issue-leads. "
                   "Mean Bernoulli log loss plus 0.5 squared coefficient norm, zero start and F64 certificate.",
        "decision": "Frozen comparison on held maturity-purged 2025 then reused January-May 2026. Require both "
                    "proper scores at +15 and pooled and all +15 rank scores versus anchor, prior and own-state, "
                    "including UP and DOWN starts for +15 scores. Replication at least three of five months "
                    "against each comparator. UNKNOWN separately. No independent confirmation or selection.",
        "fit_seconds": FIT_SECONDS, "deadline_seconds": 660,
        "class": "producer", "memory": "12G", "swap": "512M", "invocations": 1,
        "native_training_authorized": False, "TEST_authorized": False,
    }


def build_plan(scope_ref, qualification, boot):
    scope, q = h.read(scope_ref, SCOPE), h.read(qualification, BOOT.qual_path)
    need(scope == scope_document() and q["scope"] == scope_ref and q["source_commit"] == scope["source_commit"]
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and q["real_models_or_data_loaded"] is False, "EXACT_SOURCE_QUALIFICATION")
    return {**scope, "scope": scope_ref, "source_qualification": qualification, "boot": boot}


def history_inputs(plan):
    refs = plan["inputs"]
    cert = h.read(refs["history_certificate"])
    labels = archive.replay.load_arrays(refs["history_target"], cert["array_headers"], baseline.KEYS)
    issue, source = labels["issue_ns"], labels["source_rows"]
    digest = readout.frozen_io.axis._digest
    need(len(issue) == cert["rows"] and digest(issue) == cert["issue_ns_sha256"]
         and digest(source) == cert["source_rows_sha256"], "PHYSICAL_HISTORY_AXIS")
    axes = readout.capture.axes
    folds = axes.prepare(plan["axes_inputs"])["folds"]
    job = folds[readout.LAST]
    positions = np.flatnonzero(axes._history_union(issue, folds))
    start, stop = np.searchsorted(issue, (axes.donor.ORIGINAL_CUTOFF, job["fit_end_exclusive_ns"]))
    low, high = np.searchsorted(issue, (job["score_start_ns"], job["score_end_exclusive_ns"]))
    fit_rows, score_rows = np.arange(start, stop), np.arange(low, high)
    cached, held = (np.searchsorted(positions, part) for part in (fit_rows, score_rows))
    need(len(fit_rows) == FIT_ROWS and len(score_rows) == job["score_rows"]
         and np.array_equal(positions[cached], fit_rows) and np.array_equal(positions[held], score_rows)
         and issue[fit_rows[-1]] + readout.PURGE_NS < job["score_start_ns"] <= issue[score_rows[0]],
         "MATURE_FIT_AND_HELD_AXIS")
    latent = readout.cache_io.ordered_cache(refs["capture"], "HISTORY", labels, positions)
    fit_labels = {key: value[start:stop] for key, value in labels.items()}
    held_labels = {key: value[low:high] for key, value in labels.items()}
    return latent, cached, fit_labels, held, held_labels


def changed_cell(cell, fit):
    original = cell["fit"]
    coefficients = np.asarray(original["coefficients"], dtype=np.float64)
    column = readout.model.HEAD_ORDER.index(("quiet", "M15"))
    changed = np.asarray(fit["coefficients"], dtype=np.float64)
    need(fit["converged"] is True and changed.shape == (WIDTH,) and np.isfinite(changed).all()
         and readout.model.base.coefficient_sha256(changed) == fit["coefficients_sha256"], "CONVERGED_FROZEN_FIT")
    coefficients[:, column] = changed
    coefficient_sha = readout.model.base.coefficient_sha256(coefficients)
    return {**cell, "fit": {**original, "coefficients": coefficients.tolist(),
                          "fit": {**original["fit"], "coefficients_sha256": coefficient_sha}}}


def compare(labels, reference, anchor_eta, full_eta, expected):
    offsets = {arm: [0.0] * len(score.HORIZONS) for arm in score.OFFSET_ARMS}
    anchor = score.score_scope(labels, reference, anchor_eta, offsets)
    checks = score.verify_archived(anchor, expected)
    full = score.score_scope(labels, reference, full_eta, offsets)["QUIET"]
    anchor = anchor["QUIET"]
    results = {}
    for scope, a, b in (
        *((scope, anchor[scope], full[scope]) for scope in ASSESSMENTS),
        *((f"native_{mode}", anchor["native_query"]["by_issue_mode"][mode],
           full["native_query"]["by_issue_mode"][mode]) for mode in ("UP", "DOWN", "UNKNOWN")),
    ):
        need(a["support"] == b["support"] and all(a["arms"][arm] == b["arms"][arm]
             for arm in ("prefix_prior", "own_state")), "FROZEN_REFERENCE_AND_SUPPORT:" + scope)
        results[scope] = {"support": a["support"], "full_lead": b["arms"]["native"],
                          "references": {arm: a["arms"][arm] for arm in score.FIXED}}
    by_lead = {lead: {"support": cell["support"], "full_lead": cell["arms"]["native"]}
               for lead, cell in full["by_lead_minutes"].items()}
    return {"scores": results, "full_lead_by_lead_minutes": by_lead, "archive_checks": checks}


def passes(comparison, arm):
    for name in ("pooled", "native_query", "native_UP", "native_DOWN"):
        comparison_cell = comparison["scores"][name]
        candidate, reference = comparison_cell["full_lead"], comparison_cell["references"][arm]
        for metric in PROPER if name == "pooled" else (*PROPER, *RANK):
            a, b = candidate[metric], reference[metric]
            if a is None or b is None or (a >= b if metric in PROPER else a <= b):
                return False
    return True


def score_later(plan, original, updated, archived):
    refs = plan["inputs"]
    metadata = h.read(refs["later_result"])
    labels = archive.replay.load_arrays(refs["later_target"], metadata["target_archive"]["array_headers"],
                                       baseline.KEYS)
    issue = labels["issue_ns"]
    use = np.arange(len(issue), dtype=np.int64)
    latent = readout.cache_io.ordered_cache(refs["capture"], "LATER", labels, use)
    months, mature = readout.later._monthly_maturity(issue, readout.PURGE_NS)
    need(mature.all() and len(issue) == metadata["capture_axis"]["rows"] == baseline.LATER_ROWS,
         "EXACT_MATURE_LATER_AXIS")
    anchor, full = (baseline.residual(latent, use, cell) for cell in (original, updated))
    support = metadata["support_by_month"]
    pooled = compare(labels, original["reference"], anchor, full, archived["pooled"]["timeframes"]["M15"]["QUIET"])
    reports = {}
    for index, month in enumerate(readout.later.MONTHS, start=1):
        take = months == index
        need(int(take.sum()) == support[month]["issues"], "EXACT_MATURE_MONTH:" + month)
        reports[month] = compare({k: v[take] for k, v in labels.items()}, original["reference"],
                                 anchor[take], full[take], archived["months"][month]["timeframes"]["M15"]["QUIET"])
    return {"pooled": pooled, "months": reports}


def operation(binding, preflight):
    guard = readout.capture.payload_guard()
    plan, policy, _, _, cap = shared.inspect_cpu_study(binding, preflight, boot_context=BOOT,
                                                        build_expected_plan=build_plan)
    gate = h.read(policy)[KEY]
    need(all(gate[key] == plan[key] for key in ("fit_payloads", "later_payloads"))
         and gate["scientific_fit_authorized"] is not preflight and gate["selection_authorized"] is False
         and not guard["open_counts"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0,
         "CLOSED_PAYLOAD_AND_EXACT_ADMISSION")
    shared.archive_verified(archive.PARENT_FINAL, plan["original_readout_plan"], "FINAL", name=readout.NAME)
    if preflight:
        return h.publish(PREFLIGHT, {"status": readout.PASS, "plan": binding, "execution": cap, "payload_opens": 0})
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap})

    def timeout(_sig, _frame):
        raise TimeoutError("M15_QUIET_FULL_LEAD_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    started = time.monotonic()
    try:
        original = h.read(plan["frozen_native_readout"])["fits"][readout.LAST]
        guard["allowed"] = {ref["path"] for ref in plan["fit_payloads"]}
        latent, rows, fit_labels, held, held_labels = history_inputs(plan)
        fit = control.fit(latent, rows, fit_labels, original, deadline_seconds=plan["fit_seconds"])
        before_later = dict(guard["open_counts"])
        need(set(before_later) == guard["allowed"] and guard["denied"] == 0, "HISTORY_ONLY_BEFORE_FREEZE")
        updated = changed_cell(original, fit)
        freeze = h.publish(FREEZE, {"plan": binding, "claim": claim, "fit": fit, "axis": plan["fit_axis"],
                                    "test_data_used": False, "original_freeze": plan["frozen_native_readout"]})
        saved = h.read(freeze, FREEZE)
        need(saved["fit"] == fit, "EXACT_FIT_READBACK")
        archived = h.read(plan["original_readout_result"])
        historical = compare(held_labels, original["reference"], baseline.residual(latent, held, original),
                             baseline.residual(latent, held, updated),
                             archived["historical"][readout.LAST]["timeframes"]["M15"]["QUIET"])
        del latent, fit_labels, held_labels
        guard["allowed"] = {ref["path"] for ref in plan["later_payloads"]}
        later = score_later(plan, original, updated, archived["later"])
        opened = (*plan["fit_payloads"], *plan["later_payloads"])
        guard["allowed"] = {ref["path"] for ref in opened}
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(h.file_ref(Path(ref["path"])) == ref for ref in opened)
             and h.file_ref(PLAN) == binding and h.file_ref(h.POLICY) == policy and h.file_ref(FREEZE) == freeze,
             "INPUT_PLAN_POLICY_BOOKENDS")
        authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                       source_qualification=plan["source_qualification"], context=BOOT)
        h.head_clear(plan["source_commit"])
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "CAPPED_PEAK")
        decisions = {arm: {"historical_pass": passes(historical, arm), "pooled_pass": passes(later["pooled"], arm),
                           "months_passed": [m for m, report in later["months"].items() if passes(report, arm)]}
                     for arm in score.FIXED}
        qualified = all(d["historical_pass"] and d["pooled_pass"] and len(d["months_passed"]) >= 3
                        for d in decisions.values())
        result = h.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "freeze": freeze,
            "historical": historical, "later": later, "decisions": decisions, "reused_dev_qualified": qualified,
            "fit_calls": 1, "later_fit_calls": 0,
            "native_forwards": 0, "native_fit_calls": 0, "test_data_used": False, "payload_opens": guard["open_counts"],
            "history_opens": before_later, "seconds": time.monotonic() - started, "job_cgroup_peak_bytes": peak})
        end = readout.terminal.terminal_document(binding, claim, result=result)
    except BaseException as error:
        h.publish(ROOT / "TERMINAL.json", readout.terminal.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return h.publish(ROOT / "TERMINAL.json", end)


def archive_phase(binding, phase):
    h.capped()
    plan = h.read(binding, PLAN)
    h.head_clear(plan["source_commit"])
    if phase == "SOURCE":
        refs = [binding, plan["scope"], plan["source_qualification"], *plan["sources"], archive.PARENT_FINAL,
                *authority.boot_archive_refs(plan["boot"], context=BOOT)]
    else:
        ref = h.file_ref(ROOT / "TERMINAL.json")
        end = h.read(ref)
        policy = h.read(end["claim"])["policy"]
        need(end["plan"] == binding and end["test_data_used"] is False and h.file_ref(h.POLICY) == policy,
             "EXACT_TERMINAL_POLICY")
        gate = h.read(policy)[KEY]
        refs = [binding, ref, end["claim"], policy, gate["SOURCE_backup"], gate["preflight"], h.file_ref(RUN_LOG)]
        if FREEZE.is_file():
            refs.append(h.file_ref(FREEZE))
        if end["status"] == "COMPLETE":
            refs.append(end["result"])
    members = {h.typed(ref): ref for ref in refs}
    need(len(members) == len(refs), "EXACT_ARCHIVE_MEMBERS")
    return authority.write_local_archive(NAME, KEY, phase, binding, members, shared.archive_paths(phase, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    host_phases = ("inspect-pre", "dispatch", "inspect-post")
    parser.add_argument("phase", choices=("scope", "host-scope", *host_phases, "plan", "SOURCE", "preflight", "run", "FINAL"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    phase = args.phase
    if phase in ("preflight", "run"):
        result = operation({"path": str(PLAN), "sha256": args.sha256}, phase == "preflight")
    elif phase in ("SOURCE", "FINAL"):
        result = archive_phase({"path": str(PLAN), "sha256": args.sha256}, phase)
    else:
        cap = h.capped()
        commit = h.git("rev-parse", "HEAD")
        h.head_clear(commit)
        if phase == "scope":
            result = h.publish(SCOPE, scope_document())
        elif phase == "host-scope":
            q = h.file_ref(BOOT.qual_path)
            need(h.read(q)["scope"] == h.file_ref(SCOPE), "EXACT_SCOPE_QUALIFICATION")
            result = h.publish(BOOT.scope_path, authority.build_scope(commit, q, context=BOOT))
        elif phase in host_phases:
            result = authority.boot_phase(phase, {"path": str(BOOT.scope_path), "sha256": args.sha256},
                                          commit, cap, context=BOOT)
        else:
            scope_ref, q, boot = (h.file_ref(p) for p in (SCOPE, BOOT.qual_path, BOOT.post_path))
            authority.require_current_boot(boot, source_commit=commit, source_qualification=q, context=BOOT)
            result = h.publish(PLAN, build_plan(scope_ref, q, boot))
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
