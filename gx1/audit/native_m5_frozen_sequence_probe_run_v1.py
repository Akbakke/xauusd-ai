"""One capped no-update probe of the retained native encoder using genuine bars."""

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

from gx1.audit import native_m5_frozen_sequence_probe_v1 as probe
from gx1.audit import native_m5_h1_m5_context_v1 as archive
from gx1.audit import native_m5_h1_linear_host_v1 as authority
from gx1.audit import native_m5_low_adverse_frozen_eval_v1 as frozen_io
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution


h = probe.host
NAME = "M5_FROZEN_NATIVE_SEQUENCE_PROBE_20261214_002"
KEY = NAME.lower()
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
PREFLIGHT_PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL"
PREVIOUS_NAME = "M5_FROZEN_NATIVE_SEQUENCE_PROBE_20261214_001"
PREVIOUS = probe.pinned(h.EVIDENCE / PREVIOUS_NAME / "TERMINAL.json",
                       "ae615952ec60838d950abb8bfdf17ad42f25a8bdb6ac2d3d43705a998b55d778")
PREVIOUS_FINAL = probe.pinned(archive.archive_paths("FINAL", name=PREVIOUS_NAME)[2],
                             "675edd4931eb42f2829ffc7496e8a6dbb4329611b6c5c65a8afc6275823cd921")


def read_only_payloads(payloads, root):
    return frozen_io.payload_guard({"inputs": payloads, "payload_keys": tuple(payloads),
                                    "output_root": str(root), "output_names": ()})


def plan_document():
    commit = h.git("rev-parse", "HEAD")
    h.head_clear(commit)
    qualification = h.file_ref(QUALIFICATION)
    parsed = h.read(qualification, QUALIFICATION)
    probe.need(parsed["source_commit"] == commit and parsed["real_payloads_opened"] is False
               and parsed["focused_tests_passed"] > 0, "SCOPED_SOURCE_QUALIFIED")
    previous = h.read(PREVIOUS)
    bound = probe.bindings()
    blocked = "H1_DYNAMIC_LINEAR_SEALED_PAYLOAD_BOUNDARY:" + bound["payloads"]["checkpoint"]["path"]
    probe.need(previous["status"] == "FAILED_CONSUMED" and previous["error"] == blocked
               and previous["test_data_used"] is False, "EXACT_PREVIOUS_PRE_FORWARD_BLOCKER")
    source = tuple(dict.fromkeys((*probe.SOURCES, Path(__file__).resolve().relative_to(h.REPO).as_posix(),
                                  "scripts/gx1_capped_run.sh", "gx1/contracts/gx1_capped_execution_v1.py",
                                  "gx1/audit/native_m5_low_adverse_frozen_eval_v1.py")))
    return {
        "schema_version": KEY, "source_commit": commit, "source_qualification": qualification,
        "sources": [h.file_ref(h.REPO / path) for path in source], "bound": bound,
        "predecessor": PREVIOUS, "predecessor_FINAL": PREVIOUS_FINAL, "purpose": "Strictly restore one 2021-fitted native body; measure original and reversed earlier-history input contact, same-CPU repeat and forward cost on genuine mature rows.",
        "row_scope": "Original first B96 2022 SCORE archive (relative means and axes only); first mature B96 of 2023 rolling score axis and identical first 16 for independent lane contrasts.",
        "acceptance": "Strict native architecture/normalizer/state, all eight local and eight by five native projections, exact latest anchors, nonmutating repeated CPU readout. Archived CUDA head output deltas are descriptive.",
        "max_native_forwards": 12, "deadline_seconds": 300, "maximum_invocations": 1,
        "class": "producer", "memory": "12G", "swap": "512M", "fit_authorized": False, "TEST_authorized": False,
    }


def validate_policy(policy, plan_ref, preflight):
    gate = policy[KEY]
    work = policy["current_work"]
    current = work["direction_low_adverse_work"]
    probe.need(all(policy[f] is False for f in h.FLAGS)
               and current["TEST_authorized"] is False and work["latest_terminal"] == PREVIOUS
               and gate["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
               and gate["execution_authorized"] is not preflight
               and gate["remaining_invocations"] == int(not preflight)
               and gate["plan"] == plan_ref
               and gate["fit_authorized"] is gate["TEST_authorized"] is gate["relaunch_authorized"] is False,
               "EXACT_CLOSED_FIT_POLICY")
    for node in (work, current):
        probe.need(node["prepared_plan"] == (plan_ref if preflight else None)
                   and node["active_plan"] == (None if preflight else plan_ref)
                   and node["active_stage"] == (None if preflight else KEY), "EXACT_WORK_STAGE")
    return gate


def run(binding, preflight):
    cap = require_capped_cpu_research_producer_execution()
    plan = h.read(binding, PLAN)
    probe.need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
               and plan == plan_document() and not ROOT.exists() and not ROOT.is_symlink(),
               "EXACT_FRESH_CPU_PLAN")
    policy = h.file_ref(h.POLICY)
    gate = validate_policy(h.read(policy), binding, preflight)
    archive.archive_verified(gate["SOURCE_backup"], binding, "SOURCE", name=NAME)
    archive.archive_verified(PREVIOUS_FINAL, h.read(PREVIOUS)["plan"], "FINAL", name=PREVIOUS_NAME)
    prepared = probe.prepare(plan["bound"])
    if preflight:
        return {"status": PREFLIGHT_PASS, "plan": binding, "execution": cap}
    proof = h.read(gate["preflight"], PREFLIGHT)
    probe.need(proof["status"] == PREFLIGHT_PASS and proof["plan"] == binding, "AUTHENTIC_PREFLIGHT")
    ROOT.mkdir()
    claim = h.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap,
                                          "observed_utc": h.stamp()})
    start = time.monotonic()
    doc = probe.links.baseline.terminal_document

    def timeout(_sig, _frame):
        raise TimeoutError("FROZEN_NATIVE_SEQUENCE_PROBE_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    try:
        payloads = plan["bound"]["payloads"]
        guard = read_only_payloads(payloads, ROOT)
        summary = probe.measure(prepared)
        probe.need(summary["test_data_used"] is False and summary["fit_calls"] == summary["normalization_fits"]
                   == summary["optimizer_constructions"] == 0 and summary["native_forwards"] == plan["max_native_forwards"],
                   "EXACT_NO_FIT_EXECUTION")
        opens = guard["physical_payload_opens"]
        probe.need(guard["denied_attempts"] == 0 and set(opens) == {ref["path"] for ref in payloads.values()}
                   and all(opens.get(ref["path"], 0) > 0 and h.file_ref(Path(ref["path"])) == ref
                       for ref in payloads.values()) and h.file_ref(h.POLICY) == policy
                   and plan_document() == plan, "EXACT_SOURCE_PAYLOAD_POLICY_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        result = h.publish(ROOT / "RESULT.json", {**summary, "plan": binding, "claim": claim, "payload_opens": opens,
                                                "job_seconds": time.monotonic() - start, "cgroup_peak_bytes": peak})
        terminal = doc(binding, claim, result=result)
    except BaseException as exc:
        h.publish(ROOT / "TERMINAL.json", doc(binding, claim, error=exc))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return h.publish(ROOT / "TERMINAL.json", terminal)


def archive_phase(binding, label):
    h.capped()
    plan = h.read(binding, PLAN)
    probe.need(plan == plan_document(), "EXACT_ARCHIVE_SCOPE")
    if label == "SOURCE":
        refs = [binding, plan["source_qualification"], *plan["sources"],
                plan["predecessor"], plan["predecessor_FINAL"], *plan["bound"]["original"].values(),
                plan["bound"]["checkpoint_receipt"]]
    else:
        term = h.file_ref(ROOT / "TERMINAL.json")
        terminal = h.read(term)
        policy = h.read(terminal["claim"])["policy"]
        probe.need(terminal["plan"] == binding and terminal["test_data_used"] is False
                   and h.file_ref(h.POLICY) == policy, "AUTHENTIC_TERMINAL_POLICY")
        gate = h.read(policy)[KEY]
        refs = [binding, term, terminal["claim"], policy, h.file_ref(PREFLIGHT),
                gate["SOURCE_backup"], h.file_ref(RUN_LOG)]
        if terminal["status"] == "COMPLETE":
            refs.append(terminal["result"])
    members = {h.typed(ref): ref for ref in refs}
    probe.need(len(members) == len(refs), "EXACT_DISTINCT_ARCHIVE_MEMBERS")
    return authority.write_local_archive(NAME, KEY, label, binding, members, archive.archive_paths(label, name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("preflight", "run", "SOURCE", "FINAL"))
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    binding = {"path": str(PLAN), "sha256": args.sha256}
    result = archive_phase(binding, args.phase) if args.phase.isupper() else run(binding, args.phase == "preflight")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
