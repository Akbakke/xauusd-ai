"""One boot-qualified offline comparison of two provider-D1 side representations."""

import argparse
import json
from pathlib import Path
import signal
import time

if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    DIRECTION_IO = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_d1_frozen_label_swap_run_v1 as swap
from gx1.audit import native_m5_d1_provider_side_score_v1 as scoring
from gx1.audit import native_m5_d1_provider_side_solver_v1 as solver
from gx1.audit import native_m5_provider_d1_side_review_v1 as old_provider

host, shared, authority = swap.host, swap.shared, swap.authority
paired, axes, provider, truth = swap.paired, swap.axes, swap.provider, swap.truth
metrics = provider.metrics
BOOT = authority.D1_PROVIDER_SIDE_CONTRAST_BOOT
NAME, KEY = BOOT.name, BOOT.name.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
PREFLIGHT_PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT"
ARMS = ("genuine", "native")
LABEL_SWAP_FINAL = {"path": str(shared.archive_paths("FINAL", name=swap.NAME)[2]),
                    "sha256": "dc8448a9be2dc8c4038456cc9a95ac6c7d737b9739a294a3802ca0d90b565329"}


def need(ok, label):
    if not ok:
        raise ValueError("D1_PROVIDER_SIDE_CONTRAST_" + label)


def bindings():
    latest = host.read(BOOT.previous_terminal)
    outcome = host.read(latest["result"])
    readout, bound, capture, provider_inputs = swap.inputs()
    prior = old_provider.PARENT_REFS
    old_plan, old_end, old_score = (host.read(prior[key]) for key in ("plan", "terminal", "result"))
    need(latest["status"] == old_end["status"] == "COMPLETE" and latest["exit_code"] == old_end["exit_code"] == 0
         and latest["test_data_used"] is outcome["test_data_used"] is old_end["test_data_used"] is old_score["test_data_used"] is False
         and latest["plan"] == outcome["plan"] and latest["claim"] == outcome["claim"]
         and outcome["exact_archived_rolling_replayed"] and outcome["exact_archived_target_contingencies_replayed"]
         and outcome["fit_calls"] == outcome["native_forwards"] == 0
         and old_end["plan"] == old_score["plan"] == prior["plan"] and old_end["claim"] == old_score["claim"]
         and old_end["result"] == prior["result"] and old_end["source_unchanged"] is old_score["source_unchanged"] is True
         and old_plan["target_inputs"] == bound["train_inputs"] and old_plan["later_inputs"] == bound["later_inputs"]
         and old_plan["provider_inputs"] == provider_inputs and old_plan["provider_coverage"] == provider.COVERAGE
         and old_score["later_fit_calls"] == old_score["native_model_forwards"] == 0, "EXACT_COMPLETE_PARENTS")
    archived_scope = host.read(outcome["plan"])
    need(archived_scope["readout"] == readout and archived_scope["capture"] == capture
         and archived_scope["provider_inputs"] == provider_inputs, "SAME_INPUT_SCOPE")
    return {"bound": bound, "capture": capture, "provider_inputs": provider_inputs,
            "fixed_activity": prior, "label_swap": {"result": latest["result"], "plan": latest["plan"],
                                                   "terminal": BOOT.previous_terminal, "FINAL": LABEL_SWAP_FINAL},
            "coverage": swap.COVERAGE}


def scope():
    names = tuple(dict.fromkeys((*provider.SOURCES, *swap.readout.SOURCES, *solver.SOURCES,
        "gx1/audit/native_m5_d1_provider_side_score_v1.py", "tests/test_native_m5_d1_provider_side_score_v1.py",
        Path(__file__).resolve().relative_to(host.REPO).as_posix(),
        "gx1/audit/native_m5_d1_frozen_label_swap_run_v1.py", "gx1/audit/native_m5_frozen_sequence_block_effect_run_v1.py",
        "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py", "gx1/audit/native_m5_provider_d1_side_review_v1.py",
        "gx1/audit/native_m5_h1_linear_host_v1.py", "gx1/contracts/native_m5_direction_io_firewall_v1.py",
        "gx1/contracts/gx1_capped_execution_v1.py", "scripts/gx1_capped_run.sh")))
    refs = bindings()
    return {"schema_version": KEY, "role": "offline_matched_provider_d1_side_representations",
            "source_commit": host.git("rev-parse", "HEAD"), "sources": [host.file_ref(host.REPO / file) for file in names],
            "postmortem": refs["label_swap"]["result"], "parent_result": refs["label_swap"]["result"],
            "parent_terminal": BOOT.previous_terminal, "target_inputs": refs["bound"]["train_inputs"], "inputs": refs,
            "fit_arms": {"genuine": "2947 projected original five-timeframe features",
                         "native": "640 ordered frozen donor latents from all five fused output tokens"},
            "fit_lower_ns": axes.donor.ORIGINAL_CUTOFF,
            "side_target": "Known active OPP/NED on the next fully future complete UTC22 provider D1 bar.",
            "fit_law": "Same mature post-donor side rows. Equal weight per known provider bar; "
                       "fit-prefix normalization and fold-frozen provider prior and own-state persistence.",
            "activity": "Exact archived provider 002 candidate logits for activity and QUIET, common to every new arm.",
            "solver": solver.solver_contract(), "historical_folds": list(metrics.YEARS),
            "later_months": list(metrics.MONTHS), "later_fit_fold": "2025",
            "decision": "Both sides of every pair must converge before later data opens. All five bar-weighted side gains "
                        "strictly positive in all three historical folds and pooled reused DEV. Require log loss and Brier "
                        "positive in at least three later months per comparator. Utility versus references and native "
                        "increment versus genuine are separate predeclared comparisons.",
            "maximum_fits": 6, "deadline_seconds": 660, "invocations": 1, "memory": "12G", "swap": "512M",
            "TEST_authorized": False, "native_training_authorized": False}


def build_plan(scope_ref, quality_ref, boot):
    saved = host.read(scope_ref, SCOPE)
    quality = host.read(quality_ref, BOOT.qual_path)
    need(saved == scope() and quality["scope"] == scope_ref and quality["source_commit"] == saved["source_commit"]
         and quality["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and quality["cases_passed"] > 0
         and quality["real_models_or_data_loaded"] is False, "EXACT_SOURCE_QUALIFICATION")
    return {**saved, "scope": scope_ref, "source_qualification": quality_ref, "boot": boot}


def frozen_activity(X, own, window, fitted, expected):
    forecasts = provider.predict_one(X, own, window, fitted)
    need(host.encoded(metrics.score_provider(window, forecasts)) == host.encoded(expected),
         "ARCHIVED_ACTIVITY_PARENT_REPLAY")
    return forecasts["candidate"][:, 0]


def fit_one(X, native, positions, own, window, old_fitted):
    idx = window["rows"]
    known = window["side_known"]
    rows = idx[known]
    native_rows = np.searchsorted(positions, rows)
    need(len(rows) and np.array_equal(positions[native_rows], rows), "EXACT_PAIRED_PREFIX_POSITIONS")
    bars = window["target_start_ns"]
    weights = metrics.bar_weights(bars, known)
    side = metrics._weighted_reference(own[idx], known, window["side_up"], weights)
    reference = {**old_fitted["references"], "side": side}
    _, persist = metrics.reference_logits(own[idx], reference)
    fit_args = (persist[known, 1], window["side_up"][known], bars[known])
    fits = {"genuine": solver.fit_side(X, rows, *fit_args), "native": solver.fit_side(native, native_rows, *fit_args)}
    digest = provider.links.data._digest
    return {"references": reference, "fits": fits, "prefix": {"issued_rows": len(idx), "known_side_rows": len(rows),
             "known_side_bars": int(np.unique(bars[known]).size), "fit_issue_sha256": digest(window["issue_ns"][known]),
             "fit_source_rows_sha256": digest(window["source_rows"][known]), "fit_bar_weights_sha256": digest(weights[known])}}


def logits(X, native, positions, own, window, fitted):
    rows = window["rows"]
    native_rows = np.searchsorted(positions, rows)
    need(np.array_equal(positions[native_rows], rows), "EXACT_PAIRED_SCORING_POSITIONS")
    prior, persist = metrics.reference_logits(own[rows], fitted["references"])
    return {"prior": prior[:, 1], "persistence": persist[:, 1],
            "genuine": persist[:, 1] + solver.predict_side(X, rows, fitted["fits"]["genuine"]),
            "native": persist[:, 1] + solver.predict_side(native, native_rows, fitted["fits"]["native"])}


def fit_history(plan, prepared, clocks, archived, provider_meta, coverage):
    refs = plan["inputs"]
    arrays = provider.links.load_five_tf_data(refs["bound"]["train_inputs"], prepared["train"])
    aligned = swap.provider_data(refs, "TRAIN", arrays, provider_meta, coverage)
    X, geometry = provider.features.load_features(refs["bound"]["train_inputs"], arrays["issue_ns"], arrays["source_rows"])
    need(geometry == archived["train_geometry"], "EXACT_TRAIN_GENUINE_PROJECTION")
    positions = np.flatnonzero(axes._history_union(arrays["issue_ns"], clocks["folds"]))
    native = swap.ordered_cache(refs["capture"], "HISTORY", arrays, positions)
    own = provider._current_d1(arrays)
    fits, history = {}, {}
    for year, (lo, hi) in truth.provider_score_windows("TRAIN").items():
        fit = truth.provider_fold_slice(arrays["issue_ns"], aligned, axes.donor.ORIGINAL_CUTOFF, lo)
        score = truth.provider_fold_slice(arrays["issue_ns"], aligned, lo, hi)
        provider._coverage_guard(score, coverage["TRAIN"]["by_score_period"][year])
        old = archived["fits"][year]
        activity = frozen_activity(X, own, score, old, archived["historical"][year])
        fits[year] = fit_one(X, native, positions, own, fit, old)
        for arm in ARMS:
            print(json.dumps({"fold": year, "arm": arm, "fit": fits[year]["fits"][arm]["fit"]["converged"]}), flush=True)
        if all(entry["fit"]["converged"] for entry in fits[year]["fits"].values()):
            history[year] = scoring.score_side(score, **logits(X, native, positions, own, score, fits[year]),
                                                activity_logit=activity)
        else:
            history[year] = {"score_status": "PAIR_NOT_CONVERGED"}
    doc = {"fits": fits, "historical": history, "fit_calls": len(fits) * len(ARMS),
           "inputs_sha256": paired._digest(refs), "test_data_used": False}
    return {**doc, "sha256": paired._digest(doc)}


def validate_frozen(fitted, refs):
    need(fitted["sha256"] == paired._digest({k: v for k, v in fitted.items() if k != "sha256"})
         and fitted["inputs_sha256"] == paired._digest(refs) and fitted["test_data_used"] is False
         and fitted["fit_calls"] == 6 and set(fitted["fits"]) == set(fitted["historical"]) == set(metrics.YEARS)
         and all(set(entry["fits"]) == set(ARMS) and
                 all(entry["fits"][arm]["fit"]["converged"] is True for arm in ARMS)
                 for entry in fitted["fits"].values()), "ALL_FROZEN_PAIRS_CONVERGED_BEFORE_LATER")


def score_later(plan, prepared, archived, provider_meta, coverage, fitted):
    refs = plan["inputs"]
    validate_frozen(fitted, refs)
    arrays, physical = provider.later.load_later_labels(refs["bound"]["later_inputs"], prepared["dev"], all_timeframes=True)
    need(physical == prepared["archived"]["data_coverage"], "EXACT_PROVIDER_DEVELOPMENT_SCOPE")
    aligned = swap.provider_data(refs, "DEV", arrays, provider_meta, coverage)
    X, geometry = provider.features.load_features(refs["bound"]["train_inputs"], arrays["issue_ns"],
                                                  arrays["source_rows"], later=True)
    need(geometry == archived["later_geometry"], "EXACT_LATER_GENUINE_PROJECTION")
    own = provider._current_d1(arrays)
    months, pooled = provider.later_windows(arrays, aligned, coverage["DEV"]["by_score_period"])
    positions = pooled["rows"]
    native = swap.ordered_cache(refs["capture"], "LATER", arrays, positions)
    old = archived["fits"]["2025"]
    frozen = fitted["fits"]["2025"]
    cached = logits(X, native, positions, own, pooled, frozen)
    activity = frozen_activity(X, own, pooled, old, archived["later"]["pooled"])
    reports = {"pooled": scoring.score_side(pooled, **cached, activity_logit=activity), "monthly": {}}
    for month, window in months.items():
        rows = np.searchsorted(positions, window["rows"])
        need(np.array_equal(positions[rows], window["rows"]), "EXACT_MONTHLY_SUPPORT")
        activity = frozen_activity(X, own, window, old, archived["later"]["monthly"][month])
        reports["monthly"][month] = scoring.score_side(window, **{key: value[rows] for key, value in cached.items()},
                                                       activity_logit=activity)
    return reports


def decision(history, later):
    def measure(arm, reference):
        def gain(scope, keys):
            g = scope["equal_provider_bar"]["gains"][arm][reference]
            return all(g[k] is not None and g[k] > 0 for k in keys)
        by_year = {year: gain(scope, metrics.SIDE_METRICS) for year, scope in history.items()}
        pooled = gain(later["pooled"], metrics.SIDE_METRICS)
        months = [m for m, scope in later["monthly"].items() if gain(scope, ("NLL", "Brier"))]
        qualifies = all(by_year.values()) and pooled and len(months) >= 3
        return {"historical_all_side_metrics": by_year, "later_pooled_all_side_metrics": pooled,
                "later_months_both_proper_gains": months, "qualified": qualifies}
    utility = {arm: {ref: measure(arm, ref) for ref in metrics.REFERENCES} for arm in ARMS}
    contrast = measure("native", "genuine")
    return {"against_prior_and_persistence": utility, "native_vs_genuine": contrast,
            "predictive_utility": {arm: all(v["qualified"] for v in results.values()) for arm, results in utility.items()},
            "native_representation_qualified": contrast["qualified"] and all(x["qualified"] for x in utility["native"].values())}


def operation(binding, preflight):
    guard = swap.previous.prior.payload_guard()
    plan, policy, _, _, cap = shared.inspect_cpu_study(binding, preflight, boot_context=BOOT,
                                                       build_expected_plan=build_plan)
    refs = plan["inputs"]
    old_meta = refs["fixed_activity"]
    archived = host.read(old_meta["result"])
    for label in ("SOURCE", "FINAL"):
        shared.archive_verified(old_meta[label], old_meta["plan"], label, name=provider.NAME)
    shared.archive_verified(LABEL_SWAP_FINAL, refs["label_swap"]["plan"], "FINAL", name=swap.NAME)
    coverage = host.read(refs["coverage"]["result"])["scores"]["paired_D1_truth"]
    prepared = paired.base.prepare(refs["bound"])
    clocks = axes.prepare(axes.bindings())
    provider_meta = {role: truth.validate_provider_d1_inputs(value, role)
                     for role, value in refs["provider_inputs"].items()}
    need(paired._digest(archived["fits"]["2025"]) == archived["frozen_2025_fold_sha256"]
         and not guard["open_counts"] and guard["denied"] == 0, "EXACT_ACTIVITY_VINTAGE_AND_PAYLOAD_CLOSURE")
    if preflight:
        return {"status": PREFLIGHT_PASS, "plan": binding, "execution": cap}
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap})
    began = time.monotonic()
    terminal = provider.links.baseline.terminal_document

    def timeout(_sig, _frame):
        raise TimeoutError("D1_PROVIDER_SIDE_CONTRAST_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    try:
        bits = refs["bound"]["payloads"]
        cache = refs["capture"]["representations"]
        history = [bits["TRAIN_target"], bits["features"], cache["HISTORY"]["ordered"]["file"],
                   refs["provider_inputs"]["TRAIN"]["arrays"]]
        development = [bits["DEV_tape"], bits["features"], cache["LATER"]["ordered"]["file"],
                       refs["provider_inputs"]["DEV"]["arrays"]]
        guard["allowed"] = {item["path"] for item in history}
        fitted = fit_history(plan, prepared, clocks, archived, provider_meta, coverage)
        need(fitted["fit_calls"] == plan["maximum_fits"] == 6 and fitted["test_data_used"] is False
             and set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == 0, "HISTORY_ONLY_EXACT_FIT_BUDGET")
        frozen = host.publish(ROOT / "FROZEN_FITS.json", fitted)
        fitted = host.read(frozen)
        validate_frozen(fitted, refs)
        history_opens = dict(guard["open_counts"])
        guard["allowed"] = {item["path"] for item in development}
        later = score_later(plan, prepared, archived, provider_meta, coverage, fitted)
        guard["allowed"].update(item["path"] for item in history)
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(host.file_ref(Path(item["path"])) == item for item in history + development), "EXACT_READ_ONLY_PAYLOAD_BOOKENDS")
        authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                       source_qualification=plan["source_qualification"], context=BOOT)
        host.head_clear(plan["source_commit"])
        need(host.file_ref(host.POLICY) == policy and host.file_ref(PLAN) == binding
             and host.file_ref(ROOT / "FROZEN_FITS.json") == frozen, "EXACT_IMMUTABLE_FIT_AND_PLAN")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_CAPPED_MEMORY")
        result = host.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "frozen_fit": frozen,
            "historical": fitted["historical"], "later": later, "decision": decision(fitted["historical"], later),
            "history_opens": history_opens, "payload_opens": guard["open_counts"], "fit_calls": fitted["fit_calls"],
            "later_fit_calls": 0, "activity_fit_calls": 0, "native_forwards": 0, "test_data_used": False,
            "job_cgroup_peak_bytes": peak, "seconds": time.monotonic() - began})
        completed = terminal(binding, claim, result=result)
    except BaseException as exc:
        host.publish(ROOT / "TERMINAL.json", terminal(binding, claim, error=exc))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(ROOT / "TERMINAL.json", completed)


def archive_phase(binding, label):
    host.capped()
    plan = host.read(binding, PLAN)
    host.head_clear(plan["source_commit"])
    if label == "SOURCE":
        refs = [binding, *plan["sources"], plan["scope"], plan["source_qualification"], plan["postmortem"],
                *authority.boot_archive_refs(plan["boot"], context=BOOT)]
        for role in ("fixed_activity", "coverage", "label_swap"):
            refs.extend(plan["inputs"][role].values())
        refs = list({item["path"]: item for item in refs}.values())
    else:
        ref = host.file_ref(ROOT / "TERMINAL.json")
        end = host.read(ref)
        policy = host.read(end["claim"])["policy"]
        need(end["plan"] == binding and end["test_data_used"] is False and host.file_ref(host.POLICY) == policy,
             "EXACT_ARCHIVE_TERMINAL")
        gate = host.read(policy)[KEY]
        refs = [binding, ref, end["claim"], policy, gate["SOURCE_backup"], host.file_ref(PREFLIGHT), host.file_ref(RUN_LOG)]
        if end["status"] == "COMPLETE":
            refs.append(end["result"])
        fitted = ROOT / "FROZEN_FITS.json"
        if fitted.is_file():
            refs.append(host.file_ref(fitted))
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
