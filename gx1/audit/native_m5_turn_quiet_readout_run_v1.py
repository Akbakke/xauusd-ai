"""One matched CPU readout for first-turn and QUIET on the frozen five-TF cache."""

import argparse
import hashlib
import json
import signal
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    DIRECTION_IO = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_d1_frozen_label_swap_run_v1 as cache_io
from gx1.audit import native_m5_frozen_sequence_readout_run_v1 as capture
from gx1.audit import native_m5_h1_dynamic_linear_campaign_v1 as terminal
from gx1.audit import native_m5_h1_m5_later_dev_v1 as later
from gx1.audit import native_m5_later_full_day_targets_run_v1 as late_targets
from gx1.audit import native_m5_turn_quiet_readout_fit_v1 as model
from gx1.audit import native_m5_turn_quiet_readout_loss_v1 as loss
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as scorer
from gx1.audit import native_m5_turn_quiet_reference_run_v1 as frozen_io
from gx1.audit import native_m5_turn_quiet_reference_v1 as reference
from gx1.contracts import market_state_native_m5_targets_v1 as target

host, authority, shared = frozen_io.host, frozen_io.authority, frozen_io.shared
BOOT = authority.TURN_QUIET_READOUT_BOOT
NAME, KEY = BOOT.name, BOOT.name.lower()
ROOT = host.EVIDENCE / NAME
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PLAN = ROOT.with_name(NAME + "_PLAN.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT"
TRAIN = "M5_DIRECTION_FULL_DAY_DATA_20261210_001"
LATER_FINAL = frozen_io.ref(late_targets.NAME + "_FINAL.receipt.json",
                            "262ff362fc4d2741cbef016fd09cc84cae7e861a359c63f4ba77e253481aaee2")
TRAIN_TERMINAL = frozen_io.ref(TRAIN + "/TERMINAL.json",
                               "89e45f75b265d3cb04d94080bf84bc3a44c02b70146bab385e6a2dd50363b54b")
TRAIN_FINAL = frozen_io.ref(TRAIN + "_FINAL_RECEIPT.json",
                            "e3a4754feff68912ecf263b320df1abe55109963e215f4f019cb935f5dbf689d")
YEARS = ("2023", "2024", "2025")
LAST = YEARS[-1]
MINUTE_NS = 60_000_000_000
PURGE_NS = target.DIRECTION_PATH_STATE_HORIZONS[-1] * MINUTE_NS
FAST_SOURCES = (
    "gx1/audit/native_m5_turn_quiet_readout_fit_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_loss_v1.py",
    "gx1/audit/native_m5_turn_quiet_readout_score_v1.py",
    "tests/test_native_m5_turn_quiet_readout_fit_v1.py",
    "tests/test_native_m5_turn_quiet_readout_loss_v1.py",
    "tests/test_native_m5_turn_quiet_readout_score_v1.py",
)


def need(ok, why):
    if not ok:
        raise ValueError("TURN_QUIET_READOUT_" + why)


def digest(value):
    return hashlib.sha256(host.encoded(value)).hexdigest()


def readout_sources():
    files = (*late_targets.SOURCES, *FAST_SOURCES,
             "gx1/audit/native_m5_turn_quiet_readout_run_v1.py",
             "gx1/audit/native_m5_turn_quiet_reference_v1.py",
             "gx1/audit/native_m5_d1_frozen_label_swap_run_v1.py",
             "gx1/audit/native_m5_five_tf_feature_residual_v1.py",
             "gx1/audit/native_m5_five_tf_feature_residual_model_v1.py")
    return list(dict.fromkeys(files))


def inputs():
    train_out, members, train_meta = frozen_io.read_parent(TRAIN, TRAIN_TERMINAL, TRAIN_FINAL)
    outs = train_out["outputs"]
    train = host.read(outs["direction_path_target_certificate"])
    training_archive = outs["direction_path_target_arrays"]
    need(all(members[item["path"]] == item for item in (outs["direction_path_target_certificate"], training_archive))
         and train["TEST_rows"] == 0 and train["M1_used"] is False
         and train["target_arrays"] == training_archive
         and train["target_contract"] == target.direction_path_target_contract(), "AUTHENTIC_TRAIN_TARGETS")

    old = host.read(BOOT.previous_terminal)
    dev = host.read(old["result"])
    proof = host.read(LATER_FINAL)
    manifest = host.read(proof["manifest"])
    output = dev["target_archive"]
    frozen = capture.capture_binding()
    received = frozen["cohorts"]["LATER"]
    expected = {"rows": received["rows"],
                **{key + "_sha256": received[key + "_sha256"] for key in ("issue_ns", "source_rows")}}
    need(old["status"] == "COMPLETE" and old["exit_code"] == 0 and old["source_unchanged"] is True
         and old["test_data_used"] is dev["test_data_used"] is False
         and old["plan"] == dev["plan"] == proof["plan"] == manifest["plan"]
         and old["claim"] == dev["claim"] and dev["fit_calls"] == dev["native_forwards"] == 0
         and sum(all(member[k] == v for k, v in output["arrays"].items()) for member in manifest["members"]) == 1
         and dev["target_contract"] == train["target_contract"]
         and dev["capture_axis"] == expected and dev["coverage"]["exact_native_query_parity"] is True
         and dev["coverage"]["exclusive_month_cutoffs"] is True, "AUTHENTIC_FROZEN_LATER_TARGETS")
    return {"history_target": training_archive, "history_certificate": outs["direction_path_target_certificate"],
            "history_meta": train_meta, "capture": frozen,
            "later_target": output["arrays"], "later_result": old["result"],
            "later_terminal": BOOT.previous_terminal, "later_FINAL": LATER_FINAL}


def scope_document():
    refs = inputs()
    axes_refs = capture.axes.bindings()
    clocks = capture.axes.prepare(axes_refs)
    need(tuple(sorted(clocks["folds"])) == YEARS and capture.axes.donor.ORIGINAL_CUTOFF == capture.axes.links._axis(2022)[0],
         "THREE_FIXED_POST_DONOR_FOLDS")
    return {"schema_version": KEY, "source_commit": host.git("rev-parse", "HEAD"),
            "sources": [host.file_ref(host.REPO / p) for p in readout_sources()],
            "target_inputs": axes_refs["rolling"], "axes_inputs": axes_refs, "inputs": refs,
            "parent_terminal": BOOT.previous_terminal, "parent_result": refs["later_result"],
            "fit": "Three separate donor-disjoint TRAIN-prefix transforms with strict +1440 maturity. "
                   "Only the ordered 2021-donor cache with concatenated M5 through D1 (640 values). "
                   "One no-intercept ridge residual per TF and task; all hyperparameters fixed.",
            "reference": "Conditional current-state versus prefix-global risk/quiet prior on identical mature TRAIN. "
                         "Turn uses discrete proportional cumulative hazard through all 288 bins; QUIET "
                         "uses shared logit slope learned on the existing fixed lead anchors.",
            "quiet_anchor_minutes": list(loss.QUIET_ANCHORS_MINUTES), "solver": model.solver_contract(),
            "scoring": "Full 288 proper scores with exact support; native-query ranking for both classes and "
                       "first-turn starting mode split. January–May reused DEV uses 2025 fit vintage, "
                       "loaded only after three fits and earlier evidence freeze. Unsupported heads reported separately.",
            "decision": "Each head needs certified fit, strict pooled NLL/Brier gains and strict native-query AUC/AP gains "
                        "versus both references, separately for eventual first turns from UP and DOWN where applicable. "
                        "Full qualification requires three historical folds and at least three later months per head. "
                        "Single-class and unsupported cells cannot qualify. Report no economic pass on reused DEV.",
            "native_training_authorized": False, "TEST_authorized": False,
            "class": "producer", "memory": "12G", "swap": "512M", "invocations": 1, "deadline_seconds": 660}


def build_plan(scope_ref, quality, boot):
    saved = host.read(scope_ref, SCOPE)
    q = host.read(quality, BOOT.qual_path)
    need(saved == scope_document() and q["scope"] == scope_ref and q["source_commit"] == saved["source_commit"]
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and q["cases_passed"] > 0 and q["real_models_or_data_loaded"] is False, "QUALIFIED_SCOPE")
    return {**saved, "scope": scope_ref, "source_qualification": quality, "boot": boot}


def fit_history(refs, clocks):
    cert = host.read(refs["history_certificate"])
    keys = tuple(dict.fromkeys((*reference.FIT_KEYS, *scorer.SCORE_KEYS)))
    labels = frozen_io.load_arrays(refs["history_target"], cert["array_headers"], keys)
    issue, rows = labels["issue_ns"], labels["source_rows"]
    need(len(issue) == cert["rows"] and frozen_io.axis._digest(issue) == cert["issue_ns_sha256"]
         and frozen_io.axis._digest(rows) == cert["source_rows_sha256"], "EXACT_TRAIN_PHYSICAL_AXIS")
    jobs = clocks["folds"]
    positions = np.flatnonzero(capture.axes._history_union(issue, jobs))
    x = cache_io.ordered_cache(refs["capture"], "HISTORY", labels, positions)
    donor = capture.axes.donor.ORIGINAL_CUTOFF
    ifit = int(np.searchsorted(issue, donor))
    fits, historical = {}, {}
    for year in YEARS:
        job = jobs[year]
        stop = int(np.searchsorted(issue, job["fit_end_exclusive_ns"]))
        low = int(np.searchsorted(issue, job["score_start_ns"]))
        high = int(np.searchsorted(issue, job["score_end_exclusive_ns"]))
        fit_rows, score_rows = np.arange(ifit, stop), np.arange(low, high)
        x_fit, x_score = (np.searchsorted(positions, ax) for ax in (fit_rows, score_rows))
        need(len(fit_rows) > 0 and len(score_rows) == job["score_rows"]
             and np.array_equal(positions[x_fit], fit_rows) and np.array_equal(positions[x_score], score_rows)
             and issue[fit_rows[-1]] + PURGE_NS < job["score_start_ns"]
             and issue[fit_rows[0]] >= donor, "EXACT_MATURE_CACHE_FOLDS:" + year)
        truth = {key: value[ifit:stop] for key, value in labels.items()}
        baseline = reference.fit_reference(truth, job["score_start_ns"])
        need(baseline["fit_axis"]["common_mature_issue_rows"] == len(fit_rows), "REFERENCE_ON_MATCHED_PREFIX")
        fitted = model.fit_prefix(x, x_fit, truth, baseline)
        observed = {key: value[low:high] for key, value in labels.items()}
        history_eta = model.predict_residual(x, x_score, fitted)
        historical[year] = scorer.score_targets(observed, baseline, history_eta)
        fits[year] = {"fit": fitted, "reference": baseline,
                      "fit_rows": len(fit_rows), "score_rows": len(score_rows), "cutoff_ns": job["score_start_ns"],
                      "score_end_exclusive_ns": job["score_end_exclusive_ns"]}
    return fits, historical


def validate_frozen(fits, binding, refs):
    need(fits["plan"] == binding and fits["inputs_sha256"] == digest(refs)
         and set(fits["fits"]) == set(YEARS) and fits["frozen_vintage"] == LAST and fits["test_data_used"] is False,
         "EXACT_FROZEN_MATCHED_FITS")
    for year, cell in fits["fits"].items():
        axis = cell["reference"]["fit_axis"]
        need(axis["common_mature_issue_rows"] == cell["fit"]["prefix"]["rows"] == cell["fit_rows"]
             and axis["last_target_maturity_ns"] < axis["fit_cutoff_ns"] == cell["cutoff_ns"],
             "FOLD_FIT_AND_REFERENCE_COMPATIBLE:" + year)
    return all(cell["fit"]["fit"]["supported_heads_converged"] is True for cell in fits["fits"].values())


def score_later(refs, fit):
    parent = host.read(refs["later_result"])
    label_file = parent["target_archive"]
    labels = frozen_io.load_arrays(refs["later_target"], label_file["array_headers"], scorer.SCORE_KEYS)
    issue = labels["issue_ns"]
    selected = np.arange(len(issue), dtype=np.int64)
    x = cache_io.ordered_cache(refs["capture"], "LATER", labels, selected)
    month, mature = later._monthly_maturity(issue, PURGE_NS)
    need(mature.all() and len(issue) == parent["capture_axis"]["rows"], "EXACT_MATURE_LATER_COHORT")
    eta = model.predict_residual(x, selected, fit["fit"])
    months = {}
    for index, key in enumerate(later.MONTHS, start=1):
        take = month == index
        need(int(take.sum()) == parent["support_by_month"][key]["issues"], "EXACT_LATER_MONTH:" + key)
        months[key] = scorer.score_targets({key: value[take] for key, value in labels.items()}, fit["reference"],
                                          {key: value[take] for key, value in eta.items()})
    return {"pooled": scorer.score_targets(labels, fit["reference"], eta), "months": months,
            "frozen_vintage": LAST, "test_data_used": False}


def _rank_pass(report, ref):
    a, b = (report["arms"][arm] for arm in ("candidate", ref))
    lower, higher = ("NLL", "Brier"), ("AUC", "positive_AP", "negative_AP")
    return all(a[k] is not None and b[k] is not None and a[k] < b[k] for k in lower) and all(
        a[k] is not None and b[k] is not None and a[k] > b[k] for k in higher)


def decisions(outcome, fits):
    def passed(scope, tf, head, ref):
        report = scope["timeframes"][tf][head]
        native = report["native_query"]
        pooled = report["pooled"]["candidate_gain_vs_reference"][ref]
        return (all(pooled[k] is not None and pooled[k] > 0 for k in ("NLL", "Brier"))
                and _rank_pass(native, ref)
                and (head != "first_turn" or all(_rank_pass(by_mode, ref)
                                               for by_mode in native["by_issue_mode"].values())))

    result = {}
    for tf in target.TIMEFRAMES:
        cells = {}
        for head, model_head in (("first_turn", "turn_hazard"), ("QUIET", "quiet")):
            by_ref = {}
            supported = {year: fits[year]["fit"]["fit"]["heads"][model_head][tf]["converged"] for year in YEARS}
            for ref in ("prefix_prior", "own_state"):
                train = {year: supported[year] and passed(outcome["historical"][year], tf, head, ref) for year in YEARS}
                late = outcome["later"]
                pooled = late is not None and supported[LAST] and passed(late["pooled"], tf, head, ref)
                months = [] if late is None or not supported[LAST] else [m for m, score in late["months"].items()
                                                                       if passed(score, tf, head, ref)]
                by_ref[ref] = {"historical_pass": train, "later_pooled_pass": pooled, "later_months_passed": months,
                               "passes": all(train.values()) and pooled and len(months) >= 3}
            cells[head] = {"references": by_ref, "convergence_by_fold": supported,
                           "qualified_reused_dev": all(check["passes"] for check in by_ref.values())}
        result[tf] = cells
    return result


def operation(binding, preflight):
    guard = capture.payload_guard()
    plan, policy, _, _, cap = shared.inspect_cpu_study(binding, preflight, boot_context=BOOT,
                                                        build_expected_plan=build_plan)
    refs = plan["inputs"]
    prev = host.read(BOOT.previous_terminal)
    shared.archive_verified(LATER_FINAL, prev["plan"], "FINAL", name=late_targets.NAME)
    clocks = capture.axes.prepare(plan["axes_inputs"])
    need(refs == inputs() and not guard["open_counts"] and guard["denied"] == 0, "PREFLIGHT_PAYLOAD_CLOSED")
    if preflight:
        return {"status": PASS, "plan": binding, "execution": cap}
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap})

    def timeout(_sig, _frame):
        raise TimeoutError("TURN_QUIET_READOUT_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    began = time.monotonic()
    try:
        matrices = refs["capture"]["representations"]
        earlier = [refs["history_target"], matrices["HISTORY"]["ordered"]["file"]]
        downstream = [refs["later_target"], matrices["LATER"]["ordered"]["file"]]
        guard["allowed"] = {item["path"] for item in earlier}
        fits, historical = fit_history(refs, clocks)
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == 0, "HISTORY_ONLY_BEFORE_FREEZE")
        frozen = host.publish(ROOT / "FROZEN_FITS.json", {"plan": binding, "claim": claim, "inputs_sha256": digest(refs),
            "fits": fits, "frozen_vintage": LAST, "test_data_used": False})
        saved = host.read(frozen)
        ready = validate_frozen(saved, binding, refs)
        before_later = dict(guard["open_counts"])
        later_out = None
        opened = earlier
        if ready:
            guard["allowed"] = {item["path"] for item in downstream}
            later_out = score_later(refs, saved["fits"][LAST])
            opened += downstream
        need(set(guard["open_counts"]) == {item["path"] for item in opened}
             and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0, "EXACT_HISTORICAL_AND_LATER_PAYLOADS")
        guard["allowed"] = {item["path"] for item in opened}
        need(all(host.file_ref(Path(item["path"])) == item for item in opened), "EXACT_PAYLOAD_BOOKENDS")
        authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                       source_qualification=plan["source_qualification"], context=BOOT)
        host.head_clear(plan["source_commit"])
        need(host.file_ref(host.POLICY) == policy and host.file_ref(PLAN) == binding
             and host.file_ref(ROOT / "FROZEN_FITS.json") == frozen, "EXACT_FROZEN_PLAN_AND_FITS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_CAPPED_MEMORY")
        outcome = {"plan": binding, "claim": claim, "frozen_fit": frozen, "historical": historical,
                   "later": later_out, "supported_heads_converged": ready, "later_opened": ready,
                   "history_opens": before_later, "payload_opens": guard["open_counts"],
                   "native_forwards": 0, "native_fit_calls": 0, "later_fit_calls": 0, "test_data_used": False,
                   "seconds": time.monotonic() - began, "job_cgroup_peak_bytes": peak}
        outcome["decision"] = decisions(outcome, fits)
        result = host.publish(ROOT / "RESULT.json", outcome)
        end = terminal.terminal_document(binding, claim, result=result)
    except BaseException as error:
        host.publish(ROOT / "TERMINAL.json", terminal.terminal_document(binding, claim, error=error))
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
        inputs = plan["inputs"]
        refs = [binding, plan["scope"], plan["source_qualification"], *plan["sources"],
                *authority.boot_archive_refs(plan["boot"], context=BOOT), *inputs["history_meta"],
                inputs["history_certificate"], inputs["capture"]["result"], *inputs["capture"]["archives"].values(),
                inputs["later_terminal"], inputs["later_result"], inputs["later_FINAL"]]
    else:
        term = host.file_ref(ROOT / "TERMINAL.json")
        end = host.read(term)
        policy = host.read(end["claim"])["policy"]
        need(end["plan"] == binding and end["test_data_used"] is False and host.file_ref(host.POLICY) == policy,
             "EXACT_ARCHIVE_TERMINAL")
        gate = host.read(policy)[KEY]
        refs = [binding, term, end["claim"], policy, gate["SOURCE_backup"], gate["preflight"], host.file_ref(RUN_LOG)]
        output = ROOT / "FROZEN_FITS.json"
        if output.is_file():
            refs.append(host.file_ref(output))
        if end["status"] == "COMPLETE":
            refs.append(end["result"])
    return authority.write_local_archive(NAME, KEY, label, binding, {host.typed(r): r for r in refs},
                                         shared.archive_paths(label, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    boot_phases = ("inspect-pre", "dispatch", "inspect-post")
    parser.add_argument("phase", choices=(*boot_phases, "preflight", "run", "SOURCE", "FINAL"))
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.phase in boot_phases:
        ref = {"path": str(BOOT.scope_path), "sha256": args.sha256}
        result = authority.boot_phase(args.phase, ref, host.git("rev-parse", "HEAD"), host.capped(), context=BOOT)
    else:
        ref = {"path": str(PLAN), "sha256": args.sha256}
        result = archive_phase(ref, args.phase) if args.phase.isupper() else operation(ref, args.phase == "preflight")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
