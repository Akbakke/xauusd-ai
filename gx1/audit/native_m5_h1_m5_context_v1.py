"""One exact CPU control of causal M5 context added to H1 persistence."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logit

from gx1.audit import native_m5_h1_dynamic_linear_v1 as metrics

from gx1.audit import native_m5_h1_direction_postmortem_v1 as audit
from gx1.audit import native_m5_h1_dynamic_linear_campaign_v1 as prior
from gx1.audit import native_m5_h1_dynamic_linear_data_v1 as data
from gx1.audit import native_m5_h1_linear_host_v1 as authority
from gx1.audit import native_m5_price_fact_order_host_v1 as host
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution

NAME = "M5_H1_M5_CONTEXT_20261213_001"
KEY = NAME.lower()
POLICY_KEY = "h1_m5_context_control"
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUAL = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
HOST_SCOPE = ROOT.with_name(NAME + "_HOST_SCOPE.json")
AUDIT_TERMINAL = {"path": str(audit.ROOT / "TERMINAL.json"),
                  "sha256": "f8c331f623b7227aaf336ca1c1e0bb926208be1985d5baa9fd8e8c03f48a5da5"}
AUDIT_RESULT = {"path": str(audit.ROOT / "RESULT.json"),
                "sha256": "95e3f4ec450ed668be0ebc5bff8fd4ba0d8f242cf8af8e5e480c4973b9213dbd"}
PRIOR_BOOT = {"path": str(authority.POST_PATH),
              "sha256": "4ddb4af59ab2077d9f098676e0dda5904de243eb159b26c0626d7ec62174395c"}
MODULE = "gx1/audit/native_m5_h1_m5_context_v1.py"
SOURCES = tuple(dict.fromkeys((MODULE, *audit.EVIDENCE_PATHS)))


def require(ok, issue):
    if not ok:
        raise ValueError("H1_M5_CONTEXT_" + issue)


def context():
    return authority.BootContext(name=NAME, policy_key=POLICY_KEY,
                                 previous_terminal=AUDIT_TERMINAL, previous_boot=PRIOR_BOOT)


def scope():
    audited = host.read(AUDIT_TERMINAL)
    result = host.read(AUDIT_RESULT)
    p = host.read(audited["plan"])
    require(audited["status"] == "COMPLETE" and audited["result"] == AUDIT_RESULT
            and audited["test_data_used"] is False and result["fit_calls"] == result["TEST_rows"] == 0,
            "EXACT_NO_FIT_MOTIVATION")
    return {
        "schema_version": KEY, "role": "offline_cpu_h1_m5_conditional_reference",
        "source_commit": host.git("rev-parse", "HEAD"),
        "sources": [host.file_ref(host.REPO / x) for x in SOURCES],
        "postmortem": AUDIT_RESULT, "postmortem_terminal": AUDIT_TERMINAL,
        "parent_result": p["parent_result"], "parent_terminal": p["parent_terminal"],
        "target_inputs": data.input_refs(), "years": list(prior.YEARS),
        "clock": "expanding 2021 start; 2023, 2024, 2025 score years; both cutoff purges 60 minutes",
        "candidate": "same H1 activity probabilities and H1 side prior; H1 known active-side strata split by causal current M5 active side. Count-based posterior mean with one H1 baseline pseudo-observation. Outside supported cells, unchanged H1 persistence.",
        "gate": "Side NLL and Brier lower, UP AP, DOWN AP and AUC higher, joint NLL/Brier lower versus both controls in every year. Candidate activity and QUIET probabilities identical to H1 persistence. Reused development only.",
        "invocations": 1, "deadline_seconds": 180, "memory": "12G", "swap": "512M",
        "TEST_authorized": False, "native_training_authorized": False,
    }


def build_plan(scope_ref, quality, boot):
    s = host.read(scope_ref, SCOPE)
    q = host.read(quality, QUAL)
    require(s == scope() and q["scope"] == scope_ref and q["source_commit"] == s["source_commit"]
            and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
            and q["cases_passed"] > 0 and q["real_models_or_data_loaded"] is False, "SOURCE_QUALIFIED")
    return {**s, "scope": scope_ref, "source_qualification": quality, "boot": boot}


def archive_paths(label, *, name=NAME):
    prefix = host.EVIDENCE / (name + "_" + label)
    return tuple(prefix.with_suffix(ext) for ext in (".tar.gz", ".manifest.json", ".receipt.json"))


def archive_verified(ref, plan_ref, label, *, name=NAME):
    target, manifest, receipt = archive_paths(label, name=name)
    proof = host.read(ref, receipt)
    m = host.read(proof["manifest"], manifest)
    require(proof["archive"] == host.file_ref(target)
            and proof["name"] == m["name"] == name and proof["plan"] == m["plan"] == plan_ref
            and proof["label"] == m["label"] == label and proof["members_verified"] == len(m["members"])
            and proof["fsync_file_and_parent"] is proof["independent_member_readback"] is True
            and proof["storage_scope"] == "local_3090" and proof["separate_disk"] is False, "ARCHIVE_PROOF")


def archive_phase(label, binding, refs, *, boot_context=None):
    route = context() if boot_context is None else boot_context
    name = route.name
    root = host.EVIDENCE / name
    plan_path = root.with_name(name + "_PLAN.json")
    plan = host.read(binding, plan_path)
    members = {host.typed(ref): ref for ref in refs}
    require(len(members) == len(refs) and members.get(plan_path) == binding
            and all((p.is_relative_to(host.REPO) or p.is_relative_to(host.EVIDENCE)) and p.suffix
                    in {".json", ".py", ".md", ".sh", ".log"} for p in members), "ARCHIVE_INVENTORY")
    if label == "SOURCE":
        required = [*plan["sources"], plan["scope"], plan["source_qualification"], plan["postmortem"], route.previous_terminal,
                    *authority.boot_archive_refs(plan["boot"], context=route)]
    else:
        terminal = host.read(members[root / "TERMINAL.json"], root / "TERMINAL.json")
        require(terminal["plan"] == binding and terminal["test_data_used"] is False, "ARCHIVE_TERMINAL")
        required = [terminal["claim"]]
        if terminal["status"] == "COMPLETE":
            required.append(terminal["result"])
    require(all(members.get(Path(r["path"])) == r for r in required), "ARCHIVE_REQUIRED")
    return authority.write_local_archive(name, name.lower(), label, binding, members, archive_paths(label, name=name))


def inspect(binding, preflight):
    return inspect_cpu_study(binding, preflight, boot_context=context(), build_expected_plan=build_plan)


def inspect_cpu_study(binding, preflight, *, boot_context, build_expected_plan):
    name = boot_context.name
    key = name.lower()
    root = host.EVIDENCE / name
    plan_path = root.with_name(name + "_PLAN.json")
    cap = require_capped_cpu_research_producer_execution()
    require(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_ENV")
    plan = host.read(binding, plan_path)
    host.head_clear(plan["source_commit"])
    require(plan == build_expected_plan(plan["scope"], plan["source_qualification"], plan["boot"])
            and not root.exists() and not root.is_symlink(), "EXACT_FRESH_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    policy = host.read(policy_ref, host.POLICY)
    w = policy["current_work"]
    n = w["direction_low_adverse_work"]
    state = n[boot_context.policy_key]
    gate = policy[key]
    require(all(policy.get(k) is (not preflight if k == "training_enabled" else False) for k in prior.FLAGS)
            and n["TEST_authorized"] is False and w["latest_terminal"] == boot_context.previous_terminal
            and state["plan"] == gate["plan"] == binding and state["qualification"] == plan["source_qualification"]
            and state["boot"] == plan["boot"] and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
            and gate["execution_authorized"] is not preflight and gate["remaining_invocations"] == int(not preflight)
            and gate["TEST_authorized"] is gate["native_training_authorized"] is gate["relaunch_authorized"] is False,
            "EXACT_CPU_ONLY_ADMISSION")
    if preflight:
        require(w["prepared_plan"] == n["prepared_plan"] == binding
                and w["active_plan"] is n["active_plan"] is None, "CLOSED_PREFLIGHT")
    else:
        pre = host.read(gate["preflight"])
        require(pre["status"] == "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT" and pre["plan"] == binding
                and w["active_plan"] == n["active_plan"] == binding
                and w["active_stage"] == n["active_stage"] == key, "LIVE_PREFLIGHT")
    archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=name)
    cert, _ = data.validate_input_metadata(plan["target_inputs"])
    authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                   source_qualification=plan["source_qualification"], context=boot_context)
    old = host.read(plan["parent_result"])
    end = host.read(plan["parent_terminal"])
    require(end["result"] == plan["parent_result"] and end["plan"] == old["plan"]
            and end["test_data_used"] is old["test_data_used"] is False, "FROZEN_CONTROL")
    return plan, policy_ref, cert, old, cap


SIDE_STATES = tuple(metrics._PERSISTENCE_STATES.index(name) for name in ("DOWN", "UP"))
SHRINKAGE = 1.0
LOWER_IS_BETTER = {"side": ("NLL", "Brier"), "joint": ("NLL", "Brier")}
HIGHER_IS_BETTER = {"side": ("positive_AP", "negative_AP", "positive_AUC")}


def _require(ok, field):
    if not ok:
        raise ValueError("H1_M5_PREFIX_" + field)


def _refine(positive, fit_h1, fit_m5, score_h1, score_m5, base, h1_transitions):
    """For each observed active-side pair use (k + p_h1) / (n + 1)."""
    estimate = base.copy()
    cells = []
    for h1 in SIDE_STATES:
        h1_name = metrics._PERSISTENCE_STATES[h1]
        h1_probability = h1_transitions[h1_name]["positive_probability"]
        for m5 in SIDE_STATES:
            take = (fit_h1 == h1) & (fit_m5 == m5)
            known = int(take.sum())
            up = int(np.count_nonzero(take & positive))
            score = (score_h1 == h1) & (score_m5 == m5)
            probability = (up + SHRINKAGE * h1_probability) / (known + SHRINKAGE)
            if known:
                estimate[score] = logit(probability)
            cells.append({"H1": h1_name, "M5": metrics._PERSISTENCE_STATES[m5],
                          "prefix_known": known, "prefix_UP": up, "score_rows": int(score.sum()),
                          "probability_UP": probability, "H1_probability_UP": h1_probability})
    return estimate, cells


def _gains(candidate, baseline):
    """Positive paired gain always favors the candidate. Preserve absent rank support."""
    gains = {}
    for direction, heads in ((-1, LOWER_IS_BETTER), (1, HIGHER_IS_BETTER)):
        for head, keys in heads.items():
            for metric in keys:
                actual, baseline_score = candidate[head][metric], baseline[head][metric]
                gains[f"{head}.{metric}"] = (direction * (actual - baseline_score)
                                             if actual is not None and baseline_score is not None else None)
    return gains


def _summaries(predictions, masks, span):
    arms = {key: metrics._summarize(value, masks, span) for key, value in predictions.items()}
    candidate, persistence = (arms[key] for key in ("candidate", "persistence"))
    _require(candidate["activity"] == persistence["activity"]
             and candidate["joint"]["one_vs_rest"]["QUIET"] == persistence["joint"]["one_vs_rest"]["QUIET"],
             "EXACT_ACTIVITY_AND_QUIET_MARGINAL")
    return arms, {key: _gains(candidate, arms[key]) for key in ("prior", "persistence")}


def _fold(a, h1, m5, fit, score, weeks, old):
    active, quiet, side, up = metrics._masks(a, fit)
    score_masks = metrics._masks(a, score)
    base = {}
    for key, band, target in (("activity", active | quiet, active), ("side", side, up)):
        base[key] = metrics._prior_and_persistence(target[band], h1[fit][band], h1[score])
        _require(all(old["fit"][key][k] == v for k, v in base[key][2].items()), "FROZEN_FIT_REFERENCE")
    activity_prior, activity_persistence, _ = base["activity"]
    side_prior, side_persistence, side_reference = base["side"]
    nested, cells = _refine(up[side], h1[fit][side], m5[fit][side], h1[score], m5[score],
                            side_persistence, side_reference["persistence"])
    predictions = {"candidate": (activity_persistence, nested),
                   "persistence": (activity_persistence, side_persistence), "prior": (activity_prior, side_prior)}
    support = metrics._support(score_masks, slice(None))
    arms, comparisons = _summaries(predictions, score_masks, slice(None))
    _require(support == old["support"] and all(arms[k] == old["arms"][k] for k in ("prior", "persistence")),
             "FROZEN_ANNUAL_SUPPORT_AND_REFERENCE")
    boundaries = np.r_[0, np.flatnonzero(weeks[1:] != weeks[:-1]) + 1, len(weeks)]
    blocks = []
    pairs = list(zip(boundaries[:-1], boundaries[1:]))
    _require(len(pairs) == len(old["blocks"]), "FROZEN_WEEK_COUNT")
    for (lo, hi), former in zip(pairs, old["blocks"]):
        span = slice(lo, hi)
        block_support = metrics._support(score_masks, span)
        block_arms, gains = _summaries(predictions, score_masks, span)
        _require(int(weeks[lo]) == former["block_id"] and block_support == former["support"]
                 and all(block_arms[k] == former["arms"][k] for k in ("prior", "persistence")),
                 "FROZEN_WEEKLY_SUPPORT_AND_REFERENCE")
        blocks.append({"block_id": int(weeks[lo]), "support": block_support, "arms": block_arms, "gains": gains})
    passes = all(all(gain is not None and gain > 0 for gain in arm.values()) for arm in comparisons.values())
    return {"cells": cells, "support": support, "arms": arms, "gains": comparisons, "blocks": blocks,
            "strict_gains_over_both_references": passes}


def evaluate(a, old_parent):
    """Evaluate only the already registered expanding folds from authenticated H1 arrays."""
    issue = a["issue_ns"]
    _require(issue.ndim == 1 and issue.dtype == np.int64 and len(issue) > 0
             and (issue[1:] > issue[:-1]).all(), "ISSUE_CLOCK")
    _require(old_parent["test_data_used"] is False and old_parent["data_evidence"]["TEST_rows"] == 0,
             "PRE_TEST_PARENT")
    _require(old_parent["data_evidence"]["rows"] == len(issue)
             and set(old_parent["folds"]) == {str(y) for y in prior.YEARS}, "FROZEN_BASE_POPULATION")
    for key in metrics._LABELS:
        shape = (len(issue), 2) if key.startswith("current_") else (len(issue),)
        _require(a[key].shape == shape and a[key].dtype == np.bool_, "STATE_LAYOUT:" + key)
    h1, m5 = (metrics._current_state({key: a[key][:, i] for key in metrics._LABELS
                                       if key.startswith("current_")}) for i in (0, 1))
    week = (issue - 4 * prior.DAY_NS) // (7 * prior.DAY_NS)
    folds = {}
    for year in prior.YEARS:
        fit, score, limits = prior.split_rows(issue, year)
        parent = old_parent["folds"][str(year)]
        _require(limits == parent["clock"] and len(fit) == parent["fit_rows"]
                 and len(score) == parent["score_rows"], "FROZEN_ANNUAL_CLOCK")
        folds[str(year)] = {
            **_fold(a, h1, m5, fit, score, week[score], parent),
            "clock": limits, "fit_rows": len(fit), "score_rows": len(score),
        }
    qualifies = all(f["strict_gains_over_both_references"] for f in folds.values())
    return {"schema_version": "gx1_h1_m5_prefix_estimator_v1", "folds": folds,
            "all_development_gains_qualified": qualifies, "independent_development_used": False,
            "test_data_used": False, "estimator": "nested_H1_M5_side_counts_one_H1_pseudo_observation"}


def run(binding, preflight):
    plan, policy, cert, old, cap = inspect(binding, preflight)
    if preflight:
        return {"status": "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT", "plan": binding, "execution": cap}
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap,
                                              "observed_utc": host.stamp()})
    began = time.monotonic()
    terminal = {"plan": binding, "claim": claim, "test_data_used": False}
    import signal

    def deadline(_sig, _frame):
        raise TimeoutError("H1_M5_CONTEXT_DEADLINE")

    handler = signal.signal(signal.SIGALRM, deadline)
    signal.alarm(plan["deadline_seconds"])
    try:
        ref = plan["target_inputs"]["direction_path_target_arrays"]
        payload_opens = prior._payload_guard({"target": ref})
        tables, _, _ = audit._load(plan["target_inputs"], cert)
        audit._validate(tables, cert)
        result = evaluate(tables, old)
        authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                       source_qualification=plan["source_qualification"], context=context())
        require(plan == build_plan(plan["scope"], plan["source_qualification"], plan["boot"])
                and host.file_ref(host.POLICY) == policy and host.file_ref(PLAN) == binding
                and host.file_ref(Path(ref["path"])) == ref, "BOOKENDS")
        ref = host.publish(ROOT / "RESULT.json", {
            "plan": binding, "claim": claim, "scores": result, "seconds": time.monotonic() - began,
            "payload_opens": payload_opens, "test_data_used": False, "native_training": False,
            "model_forwards": 0, "source_unchanged": True, "economic_edge_proven": False,
        })
        terminal.update(status="COMPLETE", result=ref, exit_code=0, source_unchanged=True)
    except BaseException as error:
        terminal.update(status="FAILED_CONSUMED", exit_code=1, error_type=type(error).__name__,
                        error=str(error), source_unchanged=None)
        host.publish(ROOT / "TERMINAL.json", terminal)
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(ROOT / "TERMINAL.json", terminal)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("inspect-pre", "dispatch", "inspect-post", "SOURCE", "FINAL", "preflight", "run"))
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--refs-sha256")
    args = parser.parse_args()
    if args.phase in ("inspect-pre", "dispatch", "inspect-post", "SOURCE", "FINAL"):
        cap = host.capped()
        if args.phase in ("SOURCE", "FINAL"):
            binding = {"path": str(PLAN), "sha256": args.sha256}
            path = ROOT.with_name(NAME + "_" + args.phase + "_ARCHIVE_REFS.json")
            refs = host.read({"path": str(path), "sha256": args.refs_sha256}, path)
            require(refs["plan"] == binding and refs["label"] == args.phase, "ARCHIVE_CONFIG")
            value = archive_phase(args.phase, binding, refs["refs"])
        else:
            value = authority.boot_phase(args.phase, {"path": str(HOST_SCOPE), "sha256": args.sha256},
                                         host.git("rev-parse", "HEAD"), cap, context=context())
    else:
        value = run({"path": str(PLAN), "sha256": args.sha256}, args.phase == "preflight")
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
