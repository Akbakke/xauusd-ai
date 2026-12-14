"""One boot-qualified five-timeframe history-order comparison on frozen forecasts."""

import argparse
import json
from pathlib import Path
import signal
import time

from gx1.audit import native_m5_five_tf_feature_residual_v1 as feature
from gx1.audit import native_m5_five_tf_history_order_v1 as order

host, shared, authority = feature.host, feature.shared, feature.authority
BOOT = authority.FIVE_TF_HISTORY_ORDER_BOOT
NAME, KEY = BOOT.name, BOOT.name.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
PREFLIGHT = ROOT.with_name(NAME + "_PREFLIGHT.json")
RUN_LOG = ROOT.with_name(NAME + "_RUN.log")
PREFLIGHT_PASS = "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT"


def require(condition, detail):
    if not condition:
        raise ValueError("FIVE_TF_HISTORY_ORDER_" + detail)


def scope():
    path = Path(__file__).resolve().relative_to(host.REPO).as_posix()
    sources = tuple(dict.fromkeys((*order.SOURCES, path, "scripts/gx1_capped_run.sh",
                                   "tests/test_native_m5_five_tf_history_contrasts_v1.py",
                                   "gx1/contracts/gx1_capped_execution_v1.py")))
    prior = host.read(BOOT.previous_terminal)
    require(prior["status"] == "COMPLETE" and prior["test_data_used"] is False, "EXACT_PREVIOUS_TERMINAL")
    return {
        "schema_version": KEY, "role": "offline_cpu_matched_five_timeframe_history_order",
        "source_commit": host.git("rev-parse", "HEAD"), "sources": [host.file_ref(host.REPO / name) for name in sources],
        "postmortem": prior["result"], "parent_result": prior["result"], "parent_terminal": BOOT.previous_terminal,
        "target_inputs": feature.links.data.input_refs(), "bound": order.bindings(),
        "history_order": order.contract(),
        "clock": "Mature expanding prefixes for 2023–2025 matched scores; freeze both 2025 additions before January–May 2026 reused DEV scoring.",
        "maximum_fits": 6, "budget_basis": "6 × 75 s optimizer bounds, 98.6 s archived replay, and 111.4 s for added projection, normalization and bookends.",
        "deadline_seconds": 660, "invocations": 1, "memory": "12G", "swap": "512M",
        "TEST_authorized": False, "native_training_authorized": False,
    }


def build_plan(scope_ref, quality, boot):
    saved = host.read(scope_ref, SCOPE)
    proof = host.read(quality, BOOT.qual_path)
    require(saved == scope() and proof["scope"] == scope_ref
            and proof["source_commit"] == saved["source_commit"]
            and proof["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
            and proof["cases_passed"] > 0 and proof["real_models_or_data_loaded"] is False,
            "EXACT_SOURCE_QUALIFICATION")
    return {**saved, "scope": scope_ref, "source_qualification": quality, "boot": boot}


def operation(binding, preflight):
    plan, policy, _, _, cap = shared.inspect_cpu_study(
        binding, preflight, boot_context=BOOT, build_expected_plan=build_plan)
    prepared = order.prepare(plan["bound"])
    if preflight:
        return {"status": PREFLIGHT_PASS, "plan": binding, "execution": cap}
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap})
    began = time.monotonic()
    terminal_document = feature.links.baseline.terminal_document

    def timeout(_sig, _frame):
        raise TimeoutError("FIVE_TF_HISTORY_ORDER_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    try:
        payloads = plan["bound"]["payloads"]
        opened = feature.links.baseline._payload_guard(payloads)
        fitted = order.fit_history(prepared)
        require(fitted["test_data_used"] is False and fitted["fit_calls"] == plan["maximum_fits"],
                "EXACT_OFFLINE_FIT_BUDGET")
        later_tape = payloads["DEV_tape"]["path"]
        require(later_tape not in opened, "FREEZE_BEFORE_DEV_OPEN")
        frozen_bytes = host.encoded(fitted)
        outcome = order.score_later(prepared, fitted)
        require(host.encoded(fitted) == frozen_bytes
                and outcome["test_data_used"] is False and outcome["later_fit_calls"] == 0
                and all(opened.get(ref["path"], 0) > 0 and host.file_ref(Path(ref["path"])) == ref
                        for ref in payloads.values()), "SAME_FROZEN_PAYLOADS")
        authority.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                       source_qualification=plan["source_qualification"], context=BOOT)
        host.head_clear(plan["source_commit"])
        require(host.file_ref(host.POLICY) == policy and host.file_ref(PLAN) == binding,
                "FROZEN_PLAN_AND_POLICY")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        require(0 < peak <= cap["memory_max"], "MEASURED_CAPPED_MEMORY")
        result = host.publish(ROOT / "RESULT.json", {"plan": binding, "claim": claim,
                                                    "job_cgroup_peak_before_report_bytes": peak,
                                                    "historical": fitted, "later": outcome,
                                                    "payload_opens": opened, "test_data_used": False,
                                                    "seconds": time.monotonic() - began})
        terminal = terminal_document(binding, claim, result=result)
    except BaseException as error:
        host.publish(ROOT / "TERMINAL.json", terminal_document(binding, claim, error=error))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(ROOT / "TERMINAL.json", terminal)


def archive_phase(binding, label):
    host.capped()
    plan = host.read(binding, PLAN)
    host.head_clear(plan["source_commit"])
    if label == "SOURCE":
        refs = [binding, *plan["sources"], plan["scope"], plan["source_qualification"],
                plan["postmortem"], *authority.boot_archive_refs(plan["boot"], context=BOOT)]
        refs.extend(plan["bound"][k] for k in ("later_plan", "later_terminal", "warm_plan", "warm_terminal"))
    else:
        term = host.file_ref(ROOT / "TERMINAL.json")
        terminal = host.read(term)
        policy = host.read(terminal["claim"])["policy"]
        require(host.file_ref(host.POLICY) == policy, "EXACT_CLAIM_POLICY")
        gate = host.read(policy)[KEY]
        refs = [binding, term, terminal["claim"], policy, gate["SOURCE_backup"],
                host.file_ref(PREFLIGHT), host.file_ref(RUN_LOG)]
        if terminal["status"] == "COMPLETE":
            refs.append(terminal["result"])
    return shared.archive_phase(label, binding, refs, boot_context=BOOT)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("phase", choices=("inspect-pre", "dispatch", "inspect-post", "preflight", "run", "SOURCE", "FINAL"))
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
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
