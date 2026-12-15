"""One data-only preparation for the prebound 2019/2020 technical study."""

import argparse
import time

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_early_development_features_v1 as features
from gx1.audit import native_m5_early_development_targets_v1 as targets
from gx1.audit import native_m5_full_direction_study_v1 as study
from gx1.audit import native_m5_h1_linear_host_v1 as archive
from gx1.audit import native_m5_h1_m5_context_v1 as context
from gx1.audit import native_m5_price_fact_frozen_eval_v1 as frozen
from gx1.audit import native_m5_price_fact_order_host_v1 as host
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution

import numpy as np

NAME = "M5_EARLY_DEV_DATA_20261215_001"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUAL = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
LOG = ROOT.with_name(NAME + "_RUN.log")
OUTPUTS = ("FIT.npz", "DEV_INPUTS.npz")
FIT_LABELS = (
    "state_activity", "state_activity_known", "state_direction", "state_direction_known",
    "current_activity", "current_activity_known", "current_direction", "current_direction_known",
)


def need(condition, detail):
    if not condition:
        raise ValueError("EARLY_DEVELOPMENT_DATA_" + detail)


def prebound(qualification):
    q = host.read(qualification, QUAL)
    host.head_clear(q["source_commit"])
    need(q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and q["cases_passed"] >= 1 and q["real_numerical_data_opened"] is False, "SOURCE_QUALIFICATION")
    f, t = features.bindings(), targets.bindings()
    features.inspect(f)
    targets.inspect(t)
    need(features.PARTITION_BOUNDS == targets.FOLD_EDGES_NS, "FIXED_FOLD_EDGES")
    inputs = {"feature_archive": f["feature_archive"], **t}
    inputs.update({f"feature_raw_{i}": ref for i, ref in enumerate(f["raw_inputs"])})
    inputs.update({f"feature_parent_{i}": ref for i, ref in enumerate(f["metadata_inputs"])})
    return {
        "name": NAME, "source_commit": q["source_commit"], "qualification": qualification,
        "inputs": inputs, "feature_bindings": f, "target_bindings": t,
        "output_root": str(ROOT), "output_names": list(OUTPUTS),
        "authority": "one_data_preparation_only", "max_invocations": 1,
        "fit_calls": 0, "model_calls": 0, "score_rows_read": 0, "test_data_used": False,
        "design": {
            "timeframes": list(targets.TIMEFRAMES), "lead_minutes": list(targets.LEAD_MINUTES),
            "technical_columns": features.FEATURE_WIDTH, "utc_issue_hour_stride": 1,
            "fold_edges_ns": list(features.PARTITION_BOUNDS),
            "maturity": "issue plus 1440 minutes strictly before upper fold edge",
            "fit_labels": ["2019 only", *FIT_LABELS], "2020_archive": "features and axes only",
            "assessment": "previously used historical development",
            "later_fit": "one 2019 pooled fold-local fit, freeze before opening 2020 outcomes",
            "later_comparisons": ["Laplace fit prior", "fit-calibrated own-state persistence"],
            "later_readout": "five leads, pooled and four quarters, activity, conditional side and joint proper scores, "
                             "UP and DOWN ranking, QUIET and UNKNOWN support",
            "later_criterion": "report per timeframe, compare both baselines on log loss, Brier and UP/DOWN rank, "
                               "require same sign on pooled and all scored quarters for a stable win",
        },
    }


def policy(binding, *, active):
    ref = host.file_ref(host.POLICY)
    p = host.read(ref)
    lane = p[KEY]
    current = p["current_work"]
    work = current["direction_low_adverse_work"]
    need(all(p.get(flag) is False for flag in (*host.FLAGS, "tf32_allowed"))
         and all(lane[k] is False for k in ("TEST_authorized", "training_authorized"))
         and work["TEST_authorized"] is False and lane["plan"] == binding
         and lane["remaining_invocations"] == 1, "CLOSED_POLICY")
    if active:
        need(lane["state"] == "ACTIVE" and current["active_plan"] == work["active_plan"] == binding
             and current["active_stage"] == KEY and lane["preflight"] == host.file_ref(PREFLIGHT),
             "EXACT_ACTIVE_PLAN")
    else:
        need(lane["state"] == "PREPARED" and current["active_plan"] is work["active_plan"] is None
             and current["prepared_plan"] == binding, "EXACT_PREPARED_PLAN")
    return ref, lane


def bundle(label, binding, members):
    return archive.write_local_archive(NAME, KEY, label, binding,
                                       {host.typed(ref): ref for ref in members},
                                       context.archive_paths(label, name=NAME))


def execution_proof():
    proof = require_capped_cpu_research_producer_execution()
    need(proof["memory_max"] == proof["memory_high"] == 12 * 1024**3
         and proof["swap"] == 512 * 1024**2 and proof["pids"] == 64
         and proof["cpu_affinity"] == list(range(8)) and proof["numerical_threads"] == 1,
         "EXACT_CAPPED_PRODUCER")
    return proof


def run(plan, binding, guard):
    proof = execution_proof()
    policy_ref, lane = policy(binding, active=True)
    context.archive_verified(lane["source_archive"], binding, "SOURCE", name=NAME)
    preflight = host.read(lane["preflight"], PREFLIGHT)
    need(preflight["plan"] == binding and preflight["status"] == "READY_DATA_ONLY"
         and preflight["physical_payload_opens"] == {}, "PREFLIGHT")
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy_ref,
                         "preflight": lane["preflight"], "source_archive": lane["source_archive"],
                         "execution": proof, "remaining_invocations": 0, "claimed_utc": host.stamp()})
    start = time.monotonic()
    try:
        guard["enabled"] = True
        print("Projecting five technical timeframes", flush=True)
        arrays, feature_report = features.project(features.inspect(plan["feature_bindings"]))
        print("Authenticating archive and gathering 2019 labels", flush=True)
        tape = targets.open_archive(plan["target_bindings"], targets.inspect(plan["target_bindings"]))
        partition = arrays["partition"]
        train = partition == 0
        fit = {key: np.ascontiguousarray(value[train]) for key, value in arrays.items()}
        dev = {key: np.ascontiguousarray(value[~train]) for key, value in arrays.items()}
        truth = targets.gather(tape, fit["issue_ns"], fit["source_rows"], fold_upper_ns=targets.FOLD_EDGES_NS[1])
        for index in range(1, len(features.PARTITIONS)):
            use = dev["partition"] == index
            # This validates the source join and causal current state only.
            targets.gather_current(tape, dev["issue_ns"][use], dev["source_rows"][use],
                                   fold_upper_ns=targets.FOLD_EDGES_NS[index + 1])
        del tape
        fit.update({key: truth[key] for key in FIT_LABELS})
        print("Publishing and reading back FIT and label-free DEV inputs", flush=True)
        fit_ref = study._publish_direction_path_npz(ROOT, OUTPUTS[0], fit)
        dev_ref = study._publish_direction_path_npz(ROOT, OUTPUTS[1], dev)
        fit_summary = {
            "rows": len(fit["issue_ns"]), "first_issue_ns": int(fit["issue_ns"][0]),
            "last_issue_ns": int(fit["issue_ns"][-1]),
            "observed": truth["endpoint_observed"].sum(axis=0).tolist(),
            "up": (truth["state_direction"] == 1).sum(axis=0).tolist(),
            "down": (truth["state_direction"] == -1).sum(axis=0).tolist(),
            "quiet": (truth["state_activity_known"] & ~truth["state_activity"]).sum(axis=0).tolist(),
            "unknown_activity": (~truth["state_activity_known"]).sum(axis=0).tolist(),
            "unknown_side_when_active": (truth["state_activity_known"] & truth["state_activity"]
                                         & ~truth["state_direction_known"]).sum(axis=0).tolist(),
        }
        guard["enabled"] = False
        host.head_clear(plan["source_commit"])
        need(host.file_ref(host.POLICY) == policy_ref and not guard["denied_attempts"]
             and not FIREWALL["denied_attempts"], "SOURCE_OR_PAYLOAD_BOUNDARY")
        result = host.publish(ROOT / "RESULT.json", {
            "status": "COMPLETE_EARLY_DEVELOPMENT_DATA", "plan": binding, "claim": claim,
            "feature_report": feature_report, "fit_arrays": fit_ref, "dev_input_arrays": dev_ref,
            "fit_support": fit_summary, "dev_input_rows": len(dev["issue_ns"]),
            "score_outcome_rows_gathered": 0, "normalization_fits": 0, "model_fits": 0,
            "source_unchanged": True, "test_data_used": False, "payload": guard,
        })
    except Exception as exc:
        guard["enabled"] = False
        host.publish(ROOT / "TERMINAL.json", {
            "status": "ABORTED", "plan": binding, "claim": claim, "failure": str(exc),
            "exit_code": 1, "remaining_invocations": 0, "relaunch_allowed": False,
            "test_data_used": False, "payload": guard, "wall_seconds": time.monotonic() - start,
        })
        raise
    return host.publish(ROOT / "TERMINAL.json", {
        "status": "COMPLETE", "plan": binding, "claim": claim, "result": result,
        "exit_code": 0, "remaining_invocations": 0, "relaunch_allowed": False,
        "source_unchanged": True, "test_data_used": False, "wall_seconds": time.monotonic() - start,
    })


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("plan", "preflight", "run", "final"))
    args = parser.parse_args()
    if args.phase != "run":
        host.capped()
    if args.phase == "plan":
        guard = frozen._price_fact_dev_payload_guard({"inputs": {}, "output_root": str(ROOT), "output_names": []})
        q = host.file_ref(QUAL)
        plan = prebound(q)
        need(not guard["denied_attempts"], "METADATA_ONLY_PLAN")
        print(host.publish(PLAN, plan))
        return
    binding = host.file_ref(PLAN)
    plan = host.read(binding, PLAN)
    guard = frozen._price_fact_dev_payload_guard(plan)
    need(prebound(plan["qualification"]) == plan, "EXACT_PLAN")
    if args.phase == "preflight":
        policy(binding, active=False)
        need(not ROOT.exists() and not guard["denied_attempts"], "FRESH_OUTPUT")
        evidence = host.publish(PREFLIGHT, {"status": "READY_DATA_ONLY", "plan": binding,
                                "physical_payload_opens": guard["physical_payload_opens"],
                                "test_data_used": False})
        print(evidence)
        print(bundle("SOURCE", binding, (binding, plan["qualification"], evidence)))
    elif args.phase == "run":
        print(run(plan, binding, guard))
    else:
        terminal_ref = host.file_ref(ROOT / "TERMINAL.json")
        terminal = host.read(terminal_ref)
        need(terminal["plan"] == binding and terminal["test_data_used"] is False
             and terminal["exit_code"] in (0, 1) and terminal["remaining_invocations"] == 0,
             "CLOSED_TERMINAL")
        members = [binding, terminal["claim"], terminal_ref, host.file_ref(LOG)]
        if terminal["exit_code"] == 0:
            result = host.read(terminal["result"], ROOT / "RESULT.json")
            need(result["score_outcome_rows_gathered"] == result["model_fits"] == 0, "DATA_ONLY_RESULT")
            members.append(terminal["result"])
        print(bundle("FINAL", binding, members))


if __name__ == "__main__":
    main()
