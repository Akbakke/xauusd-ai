"""One matched M15 QUIET fit changing only the known lead support."""

import argparse
import json
import signal
import time
from dataclasses import dataclass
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
NATIVE_TESTS = (*TESTS, "tests/test_native_m5_m15_quiet_native_lead_score_v1.py")
NATIVE_SOURCES = (*SOURCES, "gx1/audit/native_m5_m15_quiet_native_lead_score_v1.py", NATIVE_TESTS[-1])
FULL_FINAL = archive.replay.ref(NAME + "_FINAL.receipt.json",
    "4d8cb2366b863735bf26ca712edeacac5e8ddc12046ae3db39761fefb5e090ec")
FULL_FREEZE = archive.replay.ref(NAME + "/FROZEN_FIT.json",
    "a2b0de51a12474cb5c3e47dd74f1d34bfa4a73e2162c47d42e47a953645cbbe3")

AFFINE_TESTS = (*NATIVE_TESTS, "tests/test_native_m5_m15_quiet_affine_v1.py")
AFFINE_SOURCES = (*NATIVE_SOURCES, "gx1/audit/native_m5_m15_quiet_affine_v1.py",
                  "gx1/audit/native_m5_h4_probability_calibration_v1.py",
                  "gx1/models/native_frozen_logit_calibration_v1.py", AFFINE_TESTS[-1])
NATIVE_NAME = authority.M15_QUIET_NATIVE_LEAD_BOOT.name
NATIVE_FINAL = archive.replay.ref(NATIVE_NAME + "_FINAL.receipt.json",
    "c1e03b982c0423ba8a511b5936afb0e986440e83cb87834fe175266e627ae8fe")
NATIVE_FREEZE = archive.replay.ref(NATIVE_NAME + "/FROZEN_FIT.json",
    "1d7e6d588ac85e01a95101e38177e962c9c964e88c7d2f2d58e46d216ade1b3f")
LEGACY_NAME = authority.M15_QUIET_SLOPE_BOOT.name
LEGACY_FINAL = archive.replay.ref(LEGACY_NAME + "_FINAL.receipt.json",
    "a0d85036371f2366032c01f4a861bbe9cf9fd09dc774daf3244790ce1c35a238")
LEGACY_RESULT = archive.replay.ref(LEGACY_NAME + "/RESULT.json",
    "6f2571cfd5d8fdeafd2f2781865c3e77d4e55465cc2f0701cdaf8045f9996205")


@dataclass(frozen=True)
class Study:
    boot: authority.BootContext
    native_lead_only: bool = False
    affine_calibration: bool = False

    @property
    def root(self):
        return h.EVIDENCE / self.boot.name

    @property
    def key(self):
        return self.boot.name.lower()

    def file(self, suffix):
        return self.root.with_name(self.boot.name + "_" + suffix)


ALL_LEADS = Study(BOOT)
NATIVE_LEAD = Study(authority.M15_QUIET_NATIVE_LEAD_BOOT, native_lead_only=True)
NATIVE_AFFINE = Study(authority.M15_QUIET_NATIVE_AFFINE_BOOT, affine_calibration=True)


def need(ok, detail):
    if not ok:
        raise ValueError("M15_QUIET_FULL_LEAD_" + detail)


def scope_document(study=ALL_LEADS):
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    previous = h.read(study.boot.previous_terminal)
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
    sources = AFFINE_SOURCES if study.affine_calibration else NATIVE_SOURCES if study.native_lead_only else SOURCES
    scope = {
        "schema_version": study.key, "source_commit": commit,
        "sources": [h.file_ref(h.REPO / name) for name in sources],
        "inputs": refs, "target_inputs": old["target_inputs"], "axes_inputs": old["axes_inputs"],
        "fit_payloads": [refs["history_target"], matrices["HISTORY"]["ordered"]["file"]],
        "later_payloads": [refs["later_target"], matrices["LATER"]["ordered"]["file"]],
        "parent_terminal": study.boot.previous_terminal, "parent_result": previous["result"],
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

    if study.native_lead_only:
        parent_plan = h.read(previous["plan"])
        final = h.read(FULL_FINAL)
        manifest = h.read(final["manifest"])
        need(final["plan"] == manifest["plan"] == previous["plan"]
             and all(sum(all(member[k] == v for k, v in exact.items()) for member in manifest["members"]) == 1
                     for exact in (FULL_FREEZE, previous["result"], study.boot.previous_terminal))
             and all(parent_plan[k] == scope[k] for k in ("inputs", "fit_axis", "axes_inputs", "fit_payloads",
                  "later_payloads", "frozen_native_readout", "original_readout_result")),
             "EXACT_ALL_LEAD_PARENT")
        scope.update(
            all_lead_final=FULL_FINAL, all_lead_freeze=FULL_FREEZE, fitted_lead_minutes=[15],
            fit_law="Fit only the +15 minute M15 QUIET residual on the identical mature 2025 prefix with the "
                    "frozen five-TF scaler, activity mask, own-state offset, mean Bernoulli log loss and L2=1. "
                    "Use the previous all-288 coefficient on the other 287 horizons.",
            decision="Require held 2025 and pooled reused January-May proper-score gains at +15 and across all "
                     "288 leads and +15 rank gains in pooled, UP and DOWN against each frozen comparison. "
                     "At least three of five months against each of anchor, all-288, prior and own state. "
                     "Report UNKNOWN separately. No selection or independent qualification.",
            fit_seconds=75,
        )
    if study.affine_calibration:
        parent_plan = h.read(previous["plan"])
        final, legacy = map(h.read, (NATIVE_FINAL, LEGACY_FINAL))
        native_manifest, legacy_manifest = (h.read(x["manifest"]) for x in (final, legacy))
        need(final["plan"] == native_manifest["plan"] == previous["plan"]
             and all(sum(all(member[k] == v for k, v in exact.items()) for member in native_manifest["members"]) == 1
                     for exact in (NATIVE_FREEZE, previous["result"], study.boot.previous_terminal))
             and all(parent_plan[k] == scope[k] for k in ("inputs", "fit_axis", "axes_inputs", "fit_payloads",
                  "later_payloads", "frozen_native_readout", "original_readout_result"))
             and parent_plan["fitted_lead_minutes"] == [15]
             and legacy["plan"] == legacy_manifest["plan"]
             and sum(all(member[k] == v for k, v in LEGACY_RESULT.items())
                     for member in legacy_manifest["members"]) == 1, "EXACT_AFFINE_COMPARATORS")
        scope.update(
            structural_fit_axis=scope["fit_axis"],
            fit_axis={"first_issue_inclusive_ns": baseline.FIT_LOWER_NS,
                      "last_issue_exclusive_ns": baseline.FIT_END_NS, "rows": baseline.FIT_ROWS},
            native_final=NATIVE_FINAL, native_freeze=NATIVE_FREEZE, legacy_final=LEGACY_FINAL,
            legacy_result=LEGACY_RESULT, legacy_plan=legacy["plan"], fitted_lead_minutes=[15],
            fit_law="Fit nested intercept-only and positive affine logit maps on known mature 2025 OOF "
                    "activity with unpenalized issue-mean Bernoulli log loss for the frozen structural "
                    "and own-state +15 M15 QUIET logits separately. All 287 other leads frozen.",
            decision="Gate only the affine contrast on later pooled and three of five months. Require +15 "
                     "proper and ranking gains within pooled, UP and DOWN vs four frozen baseline arms, "
                     "the matched affine own state and both archived slope references. Require both "
                     "all-288 proper gains vs raw and matched affine-own baselines. Require exact rank "
                     "parity and proper gains vs the same structural logits without calibration. "
                     "UNKNOWN reported, no substitution or selection. 2025 is calibration only.",
        )
    return scope


def build_plan(scope_ref, qualification, boot, *, study=ALL_LEADS):
    scope, q = h.read(scope_ref, study.file("SCOPE.json")), h.read(qualification, study.boot.qual_path)
    need(scope == scope_document(study) and q["scope"] == scope_ref and q["source_commit"] == scope["source_commit"]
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


def passes(comparison, arm, *, whole_curve=True, rank_parity=False):
    scopes = ("native_query", "native_UP", "native_DOWN")
    if whole_curve:
        scopes = ("pooled", *scopes)
    for name in scopes:
        comparison_cell = comparison["scores"][name]
        candidate, reference = comparison_cell["full_lead"], comparison_cell["references"][arm]
        for metric in PROPER if name == "pooled" else (*PROPER, *RANK):
            a, b = candidate[metric], reference[metric]
            if a is None or b is None:
                return False
            if metric in PROPER:
                if a >= b:
                    return False
            elif (a != b if rank_parity else a <= b):
                return False
    return True


def compare_readouts(labels, reference, etas, archived):
    if len(etas) == 2:
        return compare(labels, reference, *etas, archived["timeframes"]["M15"]["QUIET"])
    from gx1.audit import native_m5_m15_quiet_native_lead_score_v1 as native_score

    anchor, updated, all_lead = etas
    return native_score.compare(labels, reference, anchor, all_lead, updated, archived)


def later_cache_inputs(plan):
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
    return labels, latent, use, months, metadata["support_by_month"]


def score_later(plan, original, updated, archived, *, all_lead=None):
    labels, latent, use, months, support = later_cache_inputs(plan)
    cells = (original, updated) if all_lead is None else (original, updated, all_lead)
    etas = tuple(baseline.residual(latent, use, cell) for cell in cells)
    pooled = compare_readouts(labels, original["reference"], etas, archived["pooled"])
    reports = {}
    for index, month in enumerate(readout.later.MONTHS, start=1):
        take = months == index
        need(int(take.sum()) == support[month]["issues"], "EXACT_MATURE_MONTH:" + month)
        reports[month] = compare_readouts({k: v[take] for k, v in labels.items()}, original["reference"],
                                          tuple(eta[take] for eta in etas), archived["months"][month])
    return {"pooled": pooled, "months": reports}


def affine_control(plan, binding, claim, freeze_path, guard, original):
    from gx1.audit import native_m5_m15_quiet_affine_v1 as calibration

    archived = h.read(plan["parent_result"])
    native = h.read(plan["native_freeze"], NATIVE_LEAD.root / "FROZEN_FIT.json")
    legacy = h.read(plan["legacy_result"])
    need(native["axis"] == plan["structural_fit_axis"] and native["changed_lead_minutes"] == 15
         and native["original_freeze"] == plan["frozen_native_readout"]
         and archived["freeze"] == plan["native_freeze"] and archived["plan"] == native["plan"]
         and legacy["plan"] == plan["legacy_plan"]
         and archived["test_data_used"] is native["test_data_used"] is legacy["test_data_used"] is False,
         "EXACT_FROZEN_AFFINE_INPUTS")
    frozen_cell = changed_cell(original, native["fit"])
    reference = original["reference"]
    latent, _, fit_labels, held, history_labels = history_inputs(plan)
    del fit_labels
    fit_axis = plan["fit_axis"]
    issue = history_labels["issue_ns"]
    need(len(issue) == fit_axis["rows"] and issue[0] >= fit_axis["first_issue_inclusive_ns"]
         and issue[-1] < fit_axis["last_issue_exclusive_ns"], "EXACT_MATURE_2025_OOF")
    eta = baseline.residual(latent, held, frozen_cell)
    del latent
    fits = calibration.fit(history_labels, reference, eta, archived["historical"])
    before_later = dict(guard["open_counts"])
    need(set(before_later) == guard["allowed"] and guard["denied"] == 0, "HISTORY_ONLY_BEFORE_FREEZE")
    frozen = {"plan": binding, "claim": claim, "fit": fits, "axis": fit_axis,
              "test_data_used": False, "original_freeze": plan["native_freeze"], "changed_lead_minutes": 15}
    freeze = h.publish(freeze_path, frozen)
    need(h.read(freeze, freeze_path) == frozen, "EXACT_FIT_READBACK")
    historical = calibration.compare(history_labels, reference, eta, fits, archived["historical"],
                                     legacy["fit_scope"]["history_score"])
    del history_labels
    guard["allowed"] = {ref["path"] for ref in plan["later_payloads"]}
    labels, latent, use, months, support = later_cache_inputs(plan)
    eta = baseline.residual(latent, use, frozen_cell)
    reports = {}
    for index, month in enumerate(readout.later.MONTHS, start=1):
        take = months == index
        need(int(take.sum()) == support[month]["issues"], "EXACT_MATURE_MONTH:" + month)
        reports[month] = calibration.compare({key: v[take] for key, v in labels.items()}, reference, eta[take], fits,
                                              archived["later"]["months"][month], legacy["later"]["months"][month])
    pooled = calibration.compare(labels, reference, eta, fits, archived["later"]["pooled"], legacy["later"]["pooled"])
    return freeze, before_later, historical, {"pooled": pooled, "months": reports}


def operation(binding, preflight, study=ALL_LEADS):
    guard = readout.capture.payload_guard()

    def expected_plan(scope, qualification, boot):
        return build_plan(scope, qualification, boot, study=study)

    plan, policy, _, _, cap = shared.inspect_cpu_study(binding, preflight, boot_context=study.boot,
                                                        build_expected_plan=expected_plan)
    gate = h.read(policy)[study.key]
    root, freeze_path = study.root, study.root / "FROZEN_FIT.json"
    need(all(gate[key] == plan[key] for key in ("fit_payloads", "later_payloads"))
         and gate["scientific_fit_authorized"] is not preflight and gate["selection_authorized"] is False
         and not guard["open_counts"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0,
         "CLOSED_PAYLOAD_AND_EXACT_ADMISSION")
    shared.archive_verified(archive.PARENT_FINAL, plan["original_readout_plan"], "FINAL", name=readout.NAME)
    if study.native_lead_only:
        previous = h.read(study.boot.previous_terminal)
        shared.archive_verified(plan["all_lead_final"], previous["plan"], "FINAL", name=NAME)
    if study.affine_calibration:
        previous = h.read(study.boot.previous_terminal)
        shared.archive_verified(plan["native_final"], previous["plan"], "FINAL", name=NATIVE_NAME)
        shared.archive_verified(plan["legacy_final"], plan["legacy_plan"], "FINAL", name=LEGACY_NAME)
    if preflight:
        return h.publish(study.file("PREFLIGHT.json"), {"status": readout.PASS, "plan": binding,
                                                      "execution": cap, "payload_opens": 0})
    root.mkdir()
    claim = h.publish(root / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap})

    def timeout(_sig, _frame):
        raise TimeoutError("M15_QUIET_FULL_LEAD_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    started = time.monotonic()
    try:
        original = h.read(plan["frozen_native_readout"])["fits"][readout.LAST]
        guard["allowed"] = {ref["path"] for ref in plan["fit_payloads"]}
        if study.affine_calibration:
            freeze, before_later, historical, later = affine_control(plan, binding, claim, freeze_path, guard, original)
        else:
            latent, rows, fit_labels, held, held_labels = history_inputs(plan)
            fit = control.fit(latent, rows, fit_labels, original, deadline_seconds=plan["fit_seconds"],
                              native_lead_only=study.native_lead_only)
            before_later = dict(guard["open_counts"])
            need(set(before_later) == guard["allowed"] and guard["denied"] == 0, "HISTORY_ONLY_BEFORE_FREEZE")
            updated = changed_cell(original, fit)
            frozen = {"plan": binding, "claim": claim, "fit": fit, "axis": plan["fit_axis"],
                      "test_data_used": False, "original_freeze": plan["frozen_native_readout"]}
            if study.native_lead_only:
                need(fit["schema_version"] == control.NATIVE_LEAD_SCHEMA
                     and fit["fitted_lead_minutes"] == plan["fitted_lead_minutes"], "EXACT_NATIVE_FIT_LAW")
                frozen.update(all_lead_freeze=plan["all_lead_freeze"], changed_lead_minutes=15)
            freeze = h.publish(freeze_path, frozen)
            need(h.read(freeze, freeze_path) == frozen, "EXACT_FIT_READBACK")
            all_lead = None
            if study.native_lead_only:
                parent = h.read(plan["all_lead_freeze"], FREEZE)
                previous = h.read(study.boot.previous_terminal)
                archived = h.read(plan["parent_result"])
                need(parent["plan"] == archived["plan"] == previous["plan"]
                     and archived["freeze"] == plan["all_lead_freeze"]
                     and parent["axis"] == plan["fit_axis"]
                     and parent["original_freeze"] == plan["frozen_native_readout"]
                     and parent["test_data_used"] is archived["test_data_used"] is False,
                     "FROZEN_ALL_LEAD_REFERENCE")
                all_lead = changed_cell(original, parent["fit"])
                expected = archived["historical"]
            else:
                archived = h.read(plan["original_readout_result"])
                expected = archived["historical"][readout.LAST]
            cells = (original, updated) if all_lead is None else (original, updated, all_lead)
            etas = tuple(baseline.residual(latent, held, cell) for cell in cells)
            historical = compare_readouts(held_labels, original["reference"], etas, expected)
            del latent, fit_labels, held_labels
            guard["allowed"] = {ref["path"] for ref in plan["later_payloads"]}
            later = score_later(plan, original, updated, archived["later"], all_lead=all_lead)
        opened = (*plan["fit_payloads"], *plan["later_payloads"])
        guard["allowed"] = {ref["path"] for ref in opened}
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(h.file_ref(Path(ref["path"])) == ref for ref in opened)
             and h.file_ref(study.file("PLAN.json")) == binding and h.file_ref(h.POLICY) == policy
             and h.file_ref(freeze_path) == freeze,
             "INPUT_PLAN_POLICY_BOOKENDS")
        authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                       source_qualification=plan["source_qualification"], context=study.boot)
        h.head_clear(plan["source_commit"])
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "CAPPED_PEAK")
        if study.affine_calibration:
            competitors = (*score.FIXED, "all_288", "structural_raw", "affine_own_state",
                           "legacy_slope_native", "legacy_slope_own_state")
        else:
            competitors = (*score.FIXED, "all_288") if study.native_lead_only else score.FIXED
        decisions = {}
        for arm in competitors:
            whole_curve = not arm.startswith("legacy_slope_")
            parity = arm == "structural_raw"
            decisions[arm] = {
                "historical_pass": None if study.affine_calibration else passes(historical, arm),
                "pooled_pass": passes(later["pooled"], arm, whole_curve=whole_curve, rank_parity=parity),
                "months_passed": [m for m, report in later["months"].items()
                                  if passes(report, arm, whole_curve=whole_curve, rank_parity=parity)],
            }
        qualified = all(d["historical_pass"] is not False and d["pooled_pass"] and len(d["months_passed"]) >= 3
                        for d in decisions.values())
        result = h.publish(root / "RESULT.json", {"plan": binding, "claim": claim, "freeze": freeze,
            "historical": historical, "later": later, "decisions": decisions, "reused_dev_qualified": qualified,
            "fit_calls": int(not study.affine_calibration), "calibration_arm_fit_calls": 2 * int(study.affine_calibration),
            "later_fit_calls": 0,
            "native_forwards": 0, "native_fit_calls": 0, "test_data_used": False, "payload_opens": guard["open_counts"],
            "history_opens": before_later, "seconds": time.monotonic() - started, "job_cgroup_peak_bytes": peak})
        end = readout.terminal.terminal_document(binding, claim, result=result)
    except BaseException as error:
        h.publish(root / "TERMINAL.json", readout.terminal.terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return h.publish(root / "TERMINAL.json", end)


def archive_phase(binding, phase, study=ALL_LEADS):
    h.capped()
    root = study.root
    freeze_path = root / "FROZEN_FIT.json"
    plan = h.read(binding, study.file("PLAN.json"))
    h.head_clear(plan["source_commit"])
    if phase == "SOURCE":
        refs = [binding, plan["scope"], plan["source_qualification"], *plan["sources"], archive.PARENT_FINAL,
                *authority.boot_archive_refs(plan["boot"], context=study.boot)]
        if study.native_lead_only:
            refs.append(plan["all_lead_final"])
        if study.affine_calibration:
            refs.extend((plan["native_final"], plan["legacy_final"]))
    else:
        ref = h.file_ref(root / "TERMINAL.json")
        end = h.read(ref)
        policy = h.read(end["claim"])["policy"]
        need(end["plan"] == binding and end["test_data_used"] is False and h.file_ref(h.POLICY) == policy,
             "EXACT_TERMINAL_POLICY")
        gate = h.read(policy)[study.key]
        refs = [binding, ref, end["claim"], policy, gate["SOURCE_backup"], gate["preflight"],
                h.file_ref(study.file("RUN.log"))]
        if freeze_path.is_file():
            refs.append(h.file_ref(freeze_path))
        if end["status"] == "COMPLETE":
            refs.append(end["result"])
    members = {h.typed(ref): ref for ref in refs}
    need(len(members) == len(refs), "EXACT_ARCHIVE_MEMBERS")
    return authority.write_local_archive(study.boot.name, study.key, phase, binding, members,
                                         shared.archive_paths(phase, name=study.boot.name))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    host_phases = ("inspect-pre", "dispatch", "inspect-post")
    parser.add_argument("phase", choices=("scope", "host-scope", *host_phases, "plan", "SOURCE", "preflight", "run", "FINAL"))
    parser.add_argument("--sha256")
    studies = parser.add_mutually_exclusive_group()
    studies.add_argument("--native-lead-only", action="store_true")
    studies.add_argument("--calibrate-native-lead", action="store_true")
    args = parser.parse_args()
    study = NATIVE_AFFINE if args.calibrate_native_lead else NATIVE_LEAD if args.native_lead_only else ALL_LEADS
    boot_context = study.boot
    plan_path = study.file("PLAN.json")
    scope_path = study.file("SCOPE.json")
    phase = args.phase
    if phase in ("preflight", "run"):
        result = operation({"path": str(plan_path), "sha256": args.sha256}, phase == "preflight", study)
    elif phase in ("SOURCE", "FINAL"):
        result = archive_phase({"path": str(plan_path), "sha256": args.sha256}, phase, study)
    else:
        cap = h.capped()
        commit = h.git("rev-parse", "HEAD")
        h.head_clear(commit)
        if phase == "scope":
            result = h.publish(scope_path, scope_document(study))
        elif phase == "host-scope":
            q = h.file_ref(boot_context.qual_path)
            need(h.read(q)["scope"] == h.file_ref(scope_path), "EXACT_SCOPE_QUALIFICATION")
            result = h.publish(boot_context.scope_path, authority.build_scope(commit, q, context=boot_context))
        elif phase in host_phases:
            result = authority.boot_phase(phase, {"path": str(boot_context.scope_path), "sha256": args.sha256},
                                          commit, cap, context=boot_context)
        else:
            scope_ref, q, boot = (h.file_ref(p) for p in (scope_path, boot_context.qual_path, boot_context.post_path))
            authority.require_current_boot(boot, source_commit=commit, source_qualification=q, context=boot_context)
            result = h.publish(plan_path, build_plan(scope_ref, q, boot, study=study))
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
