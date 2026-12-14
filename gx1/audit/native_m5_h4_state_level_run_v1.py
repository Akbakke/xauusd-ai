"""Fit an own-state H4 level adjustment on frozen native 2025 forecasts."""

import argparse
import json
from pathlib import Path
import signal
import time

if __name__ == "__main__":
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    DIRECTION_IO = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_frozen_rank_review_run_v1 as rank_review
from gx1.audit import native_m5_h4_state_level_v1 as state_level
from gx1.audit import native_m5_provider_d1_metrics_v1 as weighted

host, shared, authority = rank_review.host, rank_review.shared, rank_review.authority
readout, paired, axes, feature = rank_review.readout, rank_review.paired, rank_review.axes, rank_review.feature
review, model = rank_review.review, rank_review.model
BOOT = authority.H4_STATE_LEVEL_BOOT
NAME, KEY = BOOT.name, BOOT.name.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
PREFLIGHT_PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT"
H4 = model.TIMEFRAMES.index("H4")
FIT_FOLD = "2025"
RAW = "ordered"
PROPER = ("NLL", "Brier")
RANK = ("positive_AUC", "positive_AP", "negative_AP")
REFERENCES = ("prior", "persistence", "newton")
VARIANTS = (state_level.GLOBAL, state_level.STATE)
PARENT_FINAL = {"path": str(shared.archive_paths("FINAL", name=rank_review.NAME)[2]),
                "sha256": "d3fe6de9e12cfd990dd29289606967b67bfd3b2572d1031e43c0e03616e594c9"}


def need(ok, label):
    if not ok:
        raise ValueError("H4_NATIVE_STATE_LEVEL_" + label)


def bindings():
    end = host.read(BOOT.previous_terminal)
    result = host.read(end["result"])
    original, bound, capture, _ = rank_review.data_owner.inputs()
    previous = host.read(end["plan"])
    need(end["status"] == "COMPLETE" and end["exit_code"] == 0 and end["source_unchanged"] is True
         and end["claim"] == result["claim"] and end["plan"] == result["plan"]
         and end["test_data_used"] is result["test_data_used"] is False
         and result["exact_archived_side_scores_replayed"] is True and result["fit_calls"] == result["native_forwards"] == 0
         and previous["inputs"]["original"] == original and previous["inputs"]["bound"] == bound
         and previous["inputs"]["capture"] == capture, "EXACT_CLOSED_DIAGNOSTIC_AND_READOUT")
    return {"diagnostic": {"terminal": BOOT.previous_terminal, "plan": end["plan"], "result": end["result"],
                           "FINAL": PARENT_FINAL}, "original": original, "bound": bound, "capture": capture}


def scope():
    refs = bindings()
    sources = tuple(dict.fromkeys((*readout.SOURCES, *state_level.SOURCES,
        Path(__file__).resolve().relative_to(host.REPO).as_posix(),
        "gx1/audit/native_m5_frozen_rank_review_run_v1.py",
        "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py",
        "gx1/audit/native_m5_frozen_sequence_block_effect_run_v1.py",
        "gx1/audit/native_m5_d1_frozen_label_swap_run_v1.py",
        "gx1/audit/native_m5_h1_linear_host_v1.py",
        "gx1/audit/native_m5_provider_d1_metrics_v1.py",
        "gx1/contracts/native_m5_direction_io_firewall_v1.py",
        "gx1/contracts/gx1_capped_execution_v1.py", "scripts/gx1_capped_run.sh")))
    return {"schema_version": KEY, "role": "offline_cpu_ordered_native_h4_state_level",
            "source_commit": host.git("rev-parse", "HEAD"),
            "sources": [host.file_ref(host.REPO / path) for path in sources],
            "postmortem": refs["diagnostic"]["result"], "parent_result": refs["diagnostic"]["result"],
            "parent_terminal": BOOT.previous_terminal, "target_inputs": refs["bound"]["train_inputs"],
            "inputs": refs, "map": state_level.contract(),
            "fit_scope": "Exactly the mature known H4 sides of 2025, ordered native plus archived warm and Newton. "
                         "Only current own H4 state at issuance, with all five streams in the frozen score.",
            "later_scope": "Frozen 2025 vintage and both calibrated maps, January–May 2026 reused development, no refit.",
            "decision": "Primary equal-issue joint proper and ranking comparison against fold-frozen prior, "
                        "persistence and Newton. Require strict pooled gains on all five side metrics, and at least "
                        "three months with both proper gains versus each reference. Preserve all pooled raw rank "
                        "metrics. Separately test state adjustment vs common offset on pooled proper scores and "
                        "at least three months; report equal UTC H4 blocks without selection.",
            "deadline_seconds": 300, "invocations": 1, "memory": "12G", "swap": "512M",
            "native_training_authorized": False, "TEST_authorized": False}


def build_plan(scope_ref, qualification, boot):
    saved = host.read(scope_ref, SCOPE)
    proof = host.read(qualification, BOOT.qual_path)
    need(saved == scope() and proof["scope"] == scope_ref and proof["source_commit"] == saved["source_commit"]
         and proof["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and proof["cases_passed"] > 0 and proof["real_models_or_data_loaded"] is False, "EXACT_SOURCE_QUALIFICATION")
    return {**saved, "scope": scope_ref, "source_qualification": qualification, "boot": boot}


def exact_heads(logits, masks, activity, archived):
    need(model.metrics._support(masks, slice(None)) == archived["support"], "EXACT_ARCHIVED_SUPPORT")
    for key, values in logits.items():
        need(model._summarize(activity[key], values, masks) == archived["arms"][key],
             "EXACT_ARCHIVED_H4_SCORES:" + key)


def fit_history(prepared, inputs, clocks, trained, original):
    bound = inputs["bound"]
    train = feature.links.load_five_tf_data(bound["train_inputs"], prepared["train"])
    X, geometry = paired.projection.load_features(bound["train_inputs"], train["issue_ns"], train["source_rows"])
    need(geometry == prepared["warm"]["geometry"], "EXACT_HISTORICAL_FEATURE_GEOMETRY")
    positions = np.flatnonzero(axes._history_union(train["issue_ns"], clocks["folds"]))
    native = rank_review.data_owner.ordered_cache(inputs["capture"], "HISTORY", train, positions)
    fold = review.bound_fold(train, prepared["state"], FIT_FOLD)
    rows = fold["score"]
    selected = np.searchsorted(positions, rows)
    need(np.array_equal(positions[selected], rows), "EXACT_HANDOVER_FIT_AXIS")
    issue = train["issue_ns"][rows]
    own = rank_review.state_columns(train, rows)[:, H4]
    correction = paired._correction(native, selected, trained["fits"][FIT_FOLD][RAW])[:, H4]
    warm = feature.frozen_fold_feature_residual(X, rows, prepared["warm"], prepared["starts"], FIT_FOLD)[:, H4]
    head = fold["heads"]["H4"]
    refs = head["references"]
    logits = {key: value[1] for key, value in refs.items()}
    logits.update(warm_features=logits["newton"] + warm, ordered=logits["newton"] + (warm + correction))
    activities = {key: value[0] for key, value in refs.items()}
    activities.update(warm_features=activities["newton"], ordered=activities["newton"])
    masks = head["score_masks"]
    exact_heads(logits, masks, activities, original["historical"][FIT_FOLD]["targets"]["H4"])
    known, up = masks[2:]
    cutoff = paired.base.later.LOWER_NS
    maturity = int(issue[known][-1]) + feature.links.PURGE_NS
    need(int(known.sum()) == 56835 and maturity < cutoff and fold["score_end_exclusive_ns"] + feature.links.PURGE_NS == cutoff,
         "EXACT_MATURE_KNOWN_2025_CALIBRATION_POPULATION")
    adjustment = state_level.fit_state_levels(issue[known], logits[RAW][known], up[known], own[known])
    result = {"map": adjustment, "known_calibration_rows": int(known.sum()), "source_cutoff_exclusive_ns": cutoff,
              "latest_target_maturity_ns": maturity, "source_inputs_sha256": paired._digest(inputs),
              "native_fit_sha256": trained["sha256"], "base_readout_exact": True, "test_data_used": False}
    return {**result, "sha256": paired._digest(result)}


def validate_freeze(fitted, inputs, trained):
    need(fitted["sha256"] == paired._digest({k: v for k, v in fitted.items() if k != "sha256"})
         and fitted["source_inputs_sha256"] == paired._digest(inputs)
         and fitted["native_fit_sha256"] == trained["sha256"] and fitted["known_calibration_rows"] == 56835
         and fitted["latest_target_maturity_ns"] < fitted["source_cutoff_exclusive_ns"] == paired.base.later.LOWER_NS
         and fitted["base_readout_exact"] is True and fitted["test_data_used"] is False, "EXACT_FROZEN_CALIBRATION")
    need(state_level.validate_frozen(fitted["map"]) == fitted["map"]["sha256"], "EXACT_SCALAR_FIT_CERTIFICATE")


def score_period(issue, own, raw, up, masks, logits, activity, expected):
    exact_heads(raw, masks, activity, expected)
    changed = {arm: model._summarize(activity[RAW], logits[arm], masks) for arm in VARIANTS}
    for values in changed.values():
        need(paired._same_support(values, expected["arms"][RAW]), "UNCHANGED_ACTIVITY_AND_QUIET_MARGINAL")
    side = masks[2]
    rows = issue[side]
    y = up[side]
    known = {key: value[side] for key, value in logits.items()}
    _, positions, sizes = np.unique(rows // (240 * rank_review.MINUTE_NS), return_inverse=True, return_counts=True)
    weights = 1.0 / sizes[positions]
    by_issue = {key: model.metrics._binary(value, y) for key, value in known.items()}
    by_block = {key: weighted._binary(value, y, weights, np.ones(len(y), dtype=bool)) for key, value in known.items()}
    def compare(scores):
        return {arm: {ref: model._gains(scores[arm], scores[ref], model.SIDE_METRICS)
                      for ref in (*REFERENCES, "warm_features", RAW, state_level.GLOBAL) if ref != arm}
                for arm in VARIANTS}
    witnesses = {arm: state_level.rank_witness(known[RAW], known[arm], own[side]) for arm in VARIANTS}
    return {"support": expected["support"], "rank_witness": witnesses,
            "issue": {"arms": by_issue, "gains": compare(by_issue)},
            "equal_utc_H4_blocks": {"arms": by_block, "gains": compare(by_block)}}


def decisions(pooled, monthly):
    def gains(report, arm, ref, keys, minimum):
        data = report["issue"]["gains"][arm][ref]
        return all(data[k] is not None and minimum(data[k]) for k in keys)
    result = {}
    for arm in VARIANTS:
        references = {ref: gains(pooled, arm, ref, model.SIDE_METRICS, lambda v: v > 0)
                      for ref in REFERENCES}
        months = {ref: [name for name, scope in monthly.items()
                        if gains(scope, arm, ref, PROPER, lambda v: v > 0)]
                  for ref in (*REFERENCES, RAW)}
        rank_ok = gains(pooled, arm, RAW, RANK, lambda v: v >= 0)
        result[arm] = {"all_pooled_metrics_by_reference": references, "months_both_proper_scores": months,
                       "all_pooled_rank_metrics_preserved_vs_raw": rank_ok,
                       "qualified": all(references.values()) and all(len(months[ref]) >= 3 for ref in REFERENCES)
                                    and rank_ok}
    result["state_increment_over_global"] = {
        "both_pooled_proper": gains(pooled, state_level.STATE, state_level.GLOBAL, PROPER, lambda v: v > 0),
        "months_both_proper": [name for name, scope in monthly.items()
                               if gains(scope, state_level.STATE, state_level.GLOBAL, PROPER, lambda v: v > 0)]}
    return result


def score_later(prepared, inputs, trained, original, fitted):
    validate_freeze(fitted, inputs, trained)
    bound = inputs["bound"]
    a, coverage = paired.base.later.load_later_labels(bound["later_inputs"], prepared["dev"], all_timeframes=True)
    X, geometry = paired.projection.load_features(bound["train_inputs"], a["issue_ns"], a["source_rows"], later=True)
    rows = np.flatnonzero(a["score_mature"])
    native = rank_review.data_owner.ordered_cache(inputs["capture"], "LATER", a, rows)
    residual, vintage = feature.frozen_later_residual(X, geometry, prepared["warm"])
    need(geometry == prepared["archived"]["feature_geometry"] and coverage == prepared["archived"]["data_coverage"]
         and vintage == trained["frozen_base_vintage"], "EXACT_LATER_SOURCE_VINTAGE")
    states = rank_review.state_columns(a, rows)
    codes = np.ravel_multi_index(states.T, model.CODE_SHAPE)
    own, issue = states[:, H4], a["issue_ns"][rows]
    table = prepared["tables"]["H4"]
    raw = {"newton": table["side_by_code"][codes], "persistence": table["side_persistence"][own],
           "prior": np.full(len(rows), table["side_prior"])}
    correction = paired._correction(native, np.arange(len(native)), trained["fits"][FIT_FOLD][RAW])[:, H4]
    bare = residual[rows, H4]
    raw.update(warm_features=raw["newton"] + bare, ordered=raw["newton"] + (bare + correction))
    calibrated = {**raw, **state_level.apply_state_levels(raw[RAW], own, fitted["map"])}
    activity = {"prior": np.full(len(rows), table["activity_prior"]),
                **{arm: table["activity_persistence"][own] for arm in ("persistence", "newton", "warm_features", RAW)}}
    masks = model.metrics._masks({key: a[key][:, H4] for key in model.metrics._LABELS}, rows)
    expected = original["later"]["targets"]["H4"]
    pooled = score_period(issue, own, raw, masks[3], masks, calibrated, activity, expected["pooled"])
    months = {}
    for month in model.LATER_MONTHS:
        span = issue.astype("datetime64[ns]").astype("datetime64[M]") == np.datetime64(month, "M")
        months[month] = score_period(issue[span], own[span], {k: v[span] for k, v in raw.items()},
            masks[3][span], tuple(m[span] for m in masks), {k: v[span] for k, v in calibrated.items()},
            {k: v[span] for k, v in activity.items()}, expected["monthly"][month])
    return {"pooled": pooled, "monthly": months, "decision": decisions(pooled, months),
            "later_fit_calls": 0, "test_data_used": False}


def operation(binding, preflight):
    guard = rank_review.data_owner.previous.prior.payload_guard()
    plan, policy, _, _, cap = shared.inspect_cpu_study(binding, preflight, boot_context=BOOT, build_expected_plan=build_plan)
    inputs = plan["inputs"]
    shared.archive_verified(PARENT_FINAL, inputs["diagnostic"]["plan"], "FINAL", name=rank_review.NAME)
    for label in ("SOURCE", "FINAL"):
        shared.archive_verified(inputs["original"][label], inputs["original"]["plan"], label,
                                name=rank_review.data_owner.previous.prior.NAME)
    prepared = paired.base.prepare(inputs["bound"])
    clocks = axes.prepare(axes.bindings())
    original = host.read(inputs["original"]["result"])
    trained = host.read(inputs["original"]["frozen_fit"])
    need(readout.validate_frozen(prepared, trained, inputs["capture"]["result"]) == original["later"]["fit_sha256"]
         and guard["denied"] == 0 and not guard["open_counts"], "EXACT_NO_PAYLOAD_PREFLIGHT")
    if preflight:
        return {"status": PREFLIGHT_PASS, "plan": binding, "execution": cap}
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap})
    began = time.monotonic()
    terminal = feature.links.baseline.terminal_document

    def timeout(_sig, _frame):
        raise TimeoutError("H4_NATIVE_STATE_LEVEL_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    try:
        p = inputs["bound"]["payloads"]
        cache = inputs["capture"]["representations"]
        history = [p["TRAIN_target"], p["features"], cache["HISTORY"]["ordered"]["file"]]
        later = [p["DEV_tape"], p["features"], cache["LATER"]["ordered"]["file"]]
        guard["allowed"] = {item["path"] for item in history}
        fitted = fit_history(prepared, inputs, clocks, trained, original)
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == 0, "HISTORY_ONLY_BEFORE_FREEZE")
        sealed = host.publish(ROOT / "FROZEN_MAP.json", fitted)
        fitted = host.read(sealed)
        validate_freeze(fitted, inputs, trained)
        before_later = dict(guard["open_counts"])
        guard["allowed"] = {item["path"] for item in later}
        outcome = score_later(prepared, inputs, trained, original, fitted)
        guard["allowed"].update(item["path"] for item in history)
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(host.file_ref(Path(item["path"])) == item for item in history + later), "READONLY_PAYLOAD_BOOKENDS")
        authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                       source_qualification=plan["source_qualification"], context=BOOT)
        host.head_clear(plan["source_commit"])
        need(host.file_ref(host.POLICY) == policy and host.file_ref(PLAN) == binding
             and host.file_ref(ROOT / "FROZEN_MAP.json") == sealed, "EXACT_FROZEN_PLAN_AND_MAP")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_CAPPED_MEMORY")
        result = host.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "frozen_map": sealed,
            "evaluation": outcome, "history_opens": before_later, "payload_opens": guard["open_counts"],
            "native_forwards": 0, "native_fit_calls": 0, "test_data_used": False,
            "job_cgroup_peak_bytes": peak, "seconds": time.monotonic() - began})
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
                *authority.boot_archive_refs(plan["boot"], context=BOOT), *plan["inputs"]["original"].values(),
                *plan["inputs"]["diagnostic"].values()]
        refs = list({item["path"]: item for item in refs}.values())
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
        frozen = ROOT / "FROZEN_MAP.json"
        if frozen.is_file():
            refs.append(host.file_ref(frozen))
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
