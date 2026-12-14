"""Bound offline attribution of frozen direction ranking inside and across causal states."""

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

from gx1.audit import native_m5_d1_frozen_label_swap_run_v1 as data_owner
from gx1.audit import native_m5_d1_provider_side_contrast_run_v1 as provider_parent
from gx1.audit import native_m5_frozen_conditional_rank_v1 as rank
from gx1.audit import native_m5_provider_d1_frozen_conditional_rank_v1 as provider_rank
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution

host, shared, authority = data_owner.host, data_owner.shared, data_owner.authority
readout, paired, axes = data_owner.readout, data_owner.paired, data_owner.axes
feature, review, model = data_owner.feature, data_owner.review, data_owner.model
NAME = "M5_FROZEN_CONDITIONAL_RANK_REVIEW_20261214_002"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT"
PARENT_TERMINAL = {"path": str(provider_parent.ROOT / "TERMINAL.json"),
                   "sha256": "e2c2341a3d8b9b8cb5ee7404beb66c365ca2d26e2350a31f45122371e48e2530"}
PARENT_RESULT = {"path": str(provider_parent.ROOT / "RESULT.json"),
                 "sha256": "52101c981b30f44fc4ecd260b0e82c82a7a5466087d350a760fd7b528143c9a2"}
PARENT_FINAL = {"path": str(shared.archive_paths("FINAL", name=provider_parent.NAME)[2]),
                "sha256": "c347d85c19719ba0a08aee88ebcb473418b554e39e7c7c053acf4cfbc1777f3c"}
MINUTE_NS = feature.links.baseline.MINUTE_NS


def need(ok, label):
    if not ok:
        raise ValueError("FROZEN_CONDITIONAL_RANK_REVIEW_" + label)


def inputs():
    terminal = host.read(PARENT_TERMINAL)
    provider = host.read(PARENT_RESULT)
    original, bound, capture, provider_inputs = data_owner.inputs()
    need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0 and terminal["source_unchanged"] is True
         and terminal["plan"] == provider["plan"] and terminal["claim"] == provider["claim"]
         and terminal["result"] == PARENT_RESULT and provider["test_data_used"] is terminal["test_data_used"] is False
         and provider["fit_calls"] == 6 and provider["native_forwards"] == provider["later_fit_calls"] == 0,
         "EXACT_COMPLETE_PROVIDER_PREDECESSOR")
    return {"parent": {"terminal": PARENT_TERMINAL, "plan": terminal["plan"], "result": PARENT_RESULT,
                       "FINAL": PARENT_FINAL, "frozen_fit": provider["frozen_fit"]},
            "original": original, "bound": bound, "capture": capture, "provider_inputs": provider_inputs}


def plan_document():
    commit = host.git("rev-parse", "HEAD")
    host.head_clear(commit)
    qref = host.file_ref(QUALIFICATION)
    quality = host.read(qref, QUALIFICATION)
    need(quality["source_commit"] == commit and quality["focused_cases_passed"] > 0
         and quality["real_payloads_opened"] is False, "EXACT_SOURCE_QUALIFICATION")
    files = tuple(dict.fromkeys((*readout.SOURCES, *rank.SOURCES, *provider_rank.SOURCES,
        Path(__file__).resolve().relative_to(host.REPO).as_posix(),
        "gx1/audit/native_m5_d1_frozen_label_swap_run_v1.py",
        "gx1/audit/native_m5_frozen_sequence_block_effect_run_v1.py",
        "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py",
        "gx1/contracts/native_m5_direction_io_firewall_v1.py", "gx1/contracts/gx1_capped_execution_v1.py",
        "scripts/gx1_capped_run.sh")))
    return {"schema_version": KEY, "source_commit": commit, "source_qualification": qref,
            "sources": [host.file_ref(host.REPO / file) for file in files], "inputs": inputs(),
            "intervention": "No changes to logits. Partition identical opposite-side pairs by whether "
                            "their issue-time own state, or separately all five state codes, are identical.",
            "arms": "Same own-state compares ordered against frozen persistence. Same five-state compares "
                    "ordered and genuine against frozen Newton, and ordered against genuine.",
            "weights": "Rolling: equal issue and unit total known-side weight per UTC-aligned target-length block. "
                       "Provider D1: equal issue and one unit per verified provider target bar.",
            "chronology": {"folds": list(paired.YEARS), "later_months": list(model.LATER_MONTHS), "later_fit_vintage": "2025"},
            "conditional_H4_loss": "Exact state-level softplus loss, within-state Jensen cost and label/logit covariance.",
            "deadline_seconds": 360, "class": "producer", "memory": "12G", "swap": "512M",
            "fit_authorized": False, "TEST_authorized": False, "maximum_invocations": 1}


def validate_policy(policy, plan, binding, preflight):
    work = policy["current_work"]
    current = work["direction_low_adverse_work"]
    gate = policy[KEY]
    parent = policy[provider_parent.KEY]
    need(all(policy[k] is False for k in host.FLAGS) and current["TEST_authorized"] is False
         and parent["status"] == "COMPLETE_CONSUMED" and work["latest_terminal"] == PARENT_TERMINAL
         and all(parent[k] == plan["inputs"]["parent"][k] for k in ("plan", "result", "terminal"))
         and gate["plan"] == binding and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
         and gate["execution_authorized"] is not preflight and gate["remaining_invocations"] == int(not preflight)
         and gate["fit_authorized"] is gate["TEST_authorized"] is gate["relaunch_authorized"] is False,
         "EXACT_CLOSED_FIT_POLICY")
    for item in (work, current):
        need(item["prepared_plan"] == (binding if preflight else None)
             and item["active_plan"] == (None if preflight else binding)
             and item["active_stage"] == (None if preflight else KEY), "EXACT_WORK_STAGE")
    return gate


def state_columns(arrays, rows):
    return np.column_stack([model.metrics._current_state({
        key: arrays[key][rows, i] for key in model.metrics._LABELS if key.startswith("current_")
    }) for i in range(len(model.TIMEFRAMES))]).astype(np.int64, copy=False)


def conditional_loss(logits, up, codes, weights):
    _, cells = np.unique(codes, return_inverse=True)
    mass = np.bincount(cells, weights=weights)
    def means(value):
        return np.bincount(cells, weights=weights * value) / mass
    event = means(up)
    result = {}
    for arm, logit in logits.items():
        z = means(logit)
        level = float(np.average(np.logaddexp(0, z) - event * z, weights=mass))
        dispersion = float(np.average(means(np.logaddexp(0, logit)) - np.logaddexp(0, z), weights=mass))
        covariance = float(np.average(means(logit * up) - z * event, weights=mass))
        loss = float(np.average(np.logaddexp(0, np.where(up, -logit, logit)), weights=weights))
        need(np.isclose(loss, level + dispersion - covariance, rtol=1e-12, atol=1e-12), "EXACT_CONDITIONAL_NLL")
        result[arm] = {"NLL": loss, "state_mean_level": level, "within_state_dispersion_cost": dispersion,
                       "within_state_label_logit_covariance_credit": covariance}
    return result


def rank_scope(issue, state, logits, masks, expected, tf):
    known, up = masks[2:]
    need(expected["support"] == model.metrics._support(masks, slice(None)), "EXACT_FULL_DIRECTIONS_SUPPORT")
    scores = {arm: values[known] for arm, values in logits.items()}
    for arm, values in scores.items():
        need(model.metrics._binary(values, up[known]) == expected["arms"][arm]["side"],
             "EXACT_ARCHIVED_ROLLING_SIDE:" + tf + ":" + arm)
    own = state[known, model.TIMEFRAMES.index(tf)]
    code = np.ravel_multi_index(state[known].T, model.CODE_SHAPE).astype(np.int64, copy=False)
    span_ns = feature.links.LEADS[tf] * MINUTE_NS
    _, where, size = np.unique(issue[known] // span_ns, return_inverse=True, return_counts=True)
    weights = {"issue": np.ones(len(code), dtype=np.float64), "equal_utc_target_blocks": 1.0 / size[where]}
    result = {"support": expected["support"]}
    for name, weight in weights.items():
        compare_own = {"candidate": scores["ordered"], "reference": scores["persistence"]}
        compare_full_state = {"candidate": scores["ordered"], "reference": scores["newton"],
                              "warm_features": scores["warm_features"]}
        stacked = {"own_state": rank.decompose_rank(compare_own, up[known], own, weight),
                   "five_state_code": rank.decompose_rank(compare_full_state, up[known], code, weight)}
        for groups in stacked.values():
            within = groups["arms"]["reference"]["within"]["auc"]
            need(within is None or np.isclose(within, 0.5, rtol=0, atol=1e-12), "EXACT_TIED_CONDITIONAL_BASELINE")
        if tf == "H4":
            stacked["H4_five_state_conditional_loss"] = conditional_loss(scores, up[known], code, weight)
        result[name] = stacked
    return result


def history_score(prepared, fitted, arrays, X, native, positions, archived):
    report = {}
    for year in paired.YEARS:
        fold = review.bound_fold(arrays, prepared["state"], year)
        rows = fold["score"]
        selected = np.searchsorted(positions, rows)
        need(np.array_equal(positions[selected], rows), "EXACT_FOLD_POSITION")
        states = state_columns(arrays, rows)
        warm = feature.frozen_fold_feature_residual(X, rows, prepared["warm"], prepared["starts"], year)
        correction = paired._correction(native, selected, fitted["fits"][year]["ordered"])
        targets = {}
        for i, tf in enumerate(model.TIMEFRAMES):
            head = fold["heads"][tf]
            persistence, newton = (head["references"][key][1] for key in ("persistence", "newton"))
            logits = {"ordered": newton + (warm[:, i] + correction[:, i]), "warm_features": newton + warm[:, i],
                      "newton": newton, "persistence": persistence}
            targets[tf] = rank_scope(arrays["issue_ns"][rows], states, logits, head["score_masks"],
                                     archived[year]["targets"][tf], tf)
        report[year] = targets
    return report


def later_score(prepared, fitted, arrays, X, geometry, native, positions, archived):
    warm, vintage = feature.frozen_later_residual(X, geometry, prepared["warm"])
    need(vintage == fitted["frozen_base_vintage"], "EXACT_LATER_FROZEN_VINTAGE")
    correction = paired._correction(native, np.arange(len(positions)), fitted["fits"]["2025"]["ordered"])
    states = state_columns(arrays, positions)
    codes = np.ravel_multi_index(states.T, model.CODE_SHAPE)
    issue = arrays["issue_ns"][positions]
    months = issue.astype("datetime64[ns]").astype("datetime64[M]")
    out = {}
    for i, tf in enumerate(model.TIMEFRAMES):
        masks = model.metrics._masks({key: arrays[key][:, i] for key in model.metrics._LABELS}, positions)
        table = prepared["tables"][tf]
        offset = table["side_by_code"][codes]
        logits = {"ordered": offset + (warm[positions, i] + correction[:, i]),
                  "warm_features": offset + warm[positions, i], "newton": offset,
                  "persistence": table["side_persistence"][states[:, i]]}
        out[tf] = {"pooled": rank_scope(issue, states, logits, masks, archived[tf]["pooled"], tf), "monthly": {}}
        for month in model.LATER_MONTHS:
            span = months == np.datetime64(month, "M")
            out[tf]["monthly"][month] = rank_scope(issue[span], states[span],
                {a: z[span] for a, z in logits.items()}, tuple(m[span] for m in masks),
                archived[tf]["monthly"][month], tf)
    return out


def operation(binding, preflight):
    guard = data_owner.previous.prior.payload_guard()
    cap = require_capped_cpu_research_producer_execution()
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_ENVIRONMENT")
    plan = host.read(binding, PLAN)
    need(plan == plan_document() and not ROOT.exists() and not ROOT.is_symlink(), "EXACT_FRESH_PLAN")
    policy = host.file_ref(host.POLICY)
    gate = validate_policy(host.read(policy), plan, binding, preflight)
    shared.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    refs = plan["inputs"]
    shared.archive_verified(PARENT_FINAL, refs["parent"]["plan"], "FINAL", name=provider_parent.NAME)
    prepared = paired.base.prepare(refs["bound"])
    clock = axes.prepare(axes.bindings())
    fitted = host.read(refs["original"]["frozen_fit"])
    archived = host.read(refs["original"]["result"])
    provider = provider_rank.prepare_provider()
    need(readout.validate_frozen(prepared, fitted, refs["capture"]["result"]) == archived["later"]["fit_sha256"]
         and provider["provider_inputs"] == refs["provider_inputs"]
         and not guard["open_counts"] and guard["denied"] == 0, "EXACT_MODELS_WITH_PAYLOADS_CLOSED")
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
        raise TimeoutError("FROZEN_CONDITIONAL_RANK_REVIEW_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    try:
        bits = refs["bound"]["payloads"]
        reference_cache = refs["capture"]["representations"]
        earlier = [bits["TRAIN_target"], bits["features"], reference_cache["HISTORY"]["ordered"]["file"],
                   refs["provider_inputs"]["TRAIN"]["arrays"]]
        late = [bits["DEV_tape"], bits["features"], reference_cache["LATER"]["ordered"]["file"],
                refs["provider_inputs"]["DEV"]["arrays"]]
        guard["allowed"] = {item["path"] for item in earlier}
        train = feature.links.load_five_tf_data(refs["bound"]["train_inputs"], prepared["train"])
        X, geometry = paired.projection.load_features(refs["bound"]["train_inputs"], train["issue_ns"], train["source_rows"])
        need(geometry == prepared["warm"]["geometry"], "EXACT_HISTORICAL_PROJECTION")
        rows = np.flatnonzero(axes._history_union(train["issue_ns"], clock["folds"]))
        native = data_owner.ordered_cache(refs["capture"], "HISTORY", train, rows)
        history = history_score(prepared, fitted, train, X, native, rows, archived["historical"])
        d1_history = provider_rank.replay_provider(provider, train, X, native, rows, "TRAIN")
        del train, X, native, rows
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == 0, "HISTORY_ONLY_FIRST")
        train_opens = dict(guard["open_counts"])
        guard["allowed"] = {item["path"] for item in late}
        dev, coverage = paired.base.later.load_later_labels(refs["bound"]["later_inputs"], prepared["dev"], all_timeframes=True)
        X, geometry = paired.projection.load_features(refs["bound"]["train_inputs"], dev["issue_ns"], dev["source_rows"], later=True)
        need(coverage == prepared["archived"]["data_coverage"] and geometry == prepared["archived"]["feature_geometry"],
             "EXACT_LATER_PROJECTION_AND_SUPPORT")
        rows = np.flatnonzero(dev["score_mature"])
        native = data_owner.ordered_cache(refs["capture"], "LATER", dev, rows)
        later = later_score(prepared, fitted, dev, X, geometry, native, rows, archived["later"]["targets"])
        d1_later = provider_rank.replay_provider(provider, dev, X, native, rows, "DEV")
        guard["allowed"].update(item["path"] for item in earlier)
        need(set(guard["open_counts"]) == guard["allowed"] and guard["denied"] == DIRECTION_IO["denied_attempts"] == 0
             and all(host.file_ref(Path(item["path"])) == item for item in earlier + late), "EXACT_READONLY_PAYLOADS")
        need(plan == plan_document() and host.file_ref(host.POLICY) == policy and host.current_live_boot() == boot,
             "EXACT_UNCHANGED_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "MEASURED_MEMORY")
        result = host.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim, "historical": history, "later": later,
            "provider_D1": {"historical": d1_history, "later": d1_later}, "history_opens": train_opens,
            "payload_opens": guard["open_counts"], "exact_archived_side_scores_replayed": True,
            "fit_calls": 0, "native_forwards": 0, "test_data_used": False, "seconds": time.monotonic() - started,
            "job_cgroup_peak_bytes": peak})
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
        refs = [binding, plan["source_qualification"], *plan["sources"], *plan["inputs"]["original"].values(),
                *plan["inputs"]["parent"].values()]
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
