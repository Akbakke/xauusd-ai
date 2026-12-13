"""One bounded five-timeframe side fit with a matched persistence offset."""

import argparse
import json
from pathlib import Path
import signal
import time

from gx1.audit import native_m5_five_tf_direction_links_v1 as links
from gx1.audit import native_m5_five_tf_probability_model_v1 as estimator
from gx1.audit import native_m5_d1_quiet_support_v1 as quiet
from gx1.audit import native_m5_h1_m5_context_v1 as shared
from gx1.audit import native_m5_h1_linear_host_v1 as authority
from gx1.audit import native_m5_price_fact_order_host_v1 as host

BOOT = authority.FIVE_TF_PROBABILITY_BOOT
NAME = BOOT.name
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
SCOPE = ROOT.with_name(NAME + "_SCOPE.json")
AUDIT_RESULT = {"path": str(links.ROOT / "RESULT.json"),
                "sha256": "8f977b05d7edbbfadb26f537b96c6256bc33ed412cd67bcea5a5cca50b8ec4b8"}
SOURCES = tuple(dict.fromkeys((
    "gx1/audit/native_m5_five_tf_probability_v1.py",
    "gx1/audit/native_m5_five_tf_probability_model_v1.py",
    "gx1/audit/native_m5_d1_quiet_support_v1.py",
    "gx1/audit/native_m5_five_tf_direction_links_v1.py", shared.MODULE, *shared.SOURCES,
    "gx1/contracts/entry_direction_probability_reference_v1.py",
    "gx1/contracts/xau_tape_provenance_v1.py",
)))


def require(ok, issue):
    if not ok:
        raise ValueError("FIVE_TF_PROBABILITY_" + issue)


def scope():
    terminal = host.read(BOOT.previous_terminal)
    result = host.read(AUDIT_RESULT)
    evidence = result["review"]
    require(terminal["result"] == AUDIT_RESULT and terminal["status"] == "COMPLETE"
            and terminal["test_data_used"] is result["test_data_used"] is False
            and evidence["timeframes"] == list(links.TIMEFRAMES) and len(evidence["links"]) == 20
            and evidence["common_maturity_purge_minutes"] == 1440, "EXACT_LINK_MEASUREMENT")
    return {
        "schema_version": KEY, "role": "offline_cpu_five_timeframe_matched_probability_reference",
        "source_commit": host.git("rev-parse", "HEAD"),
        "sources": [host.file_ref(host.REPO / p) for p in SOURCES],
        "postmortem": AUDIT_RESULT, "postmortem_terminal": BOOT.previous_terminal,
        "parent_result": AUDIT_RESULT, "parent_terminal": BOOT.previous_terminal,
        "target_inputs": links.data.input_refs(), "d1_support_inputs": quiet.d1_support_inputs(),
        "target_queries_minutes": evidence["target_leads_minutes"],
        "years": list(links.baseline.YEARS),
        "clock": "expanding 2021 start; 2023, 2024, 2025 score years; common 1440-minute maturity in fit and score",
        "model": "Within each target's current state, add four regularized categorical context contributions to the frozen own-timeframe persistence side logit. Known QUIET and active-side UNKNOWN retain separate contributions. Activity UNKNOWN context adds zero. Activity forecast is held at own-TF persistence.",
        "comparison": "Same scored support for candidate, fryst prefix prior and own-TF persistence. Compare side NLL, Brier, AUC and both AP plus joint NLL and Brier when supported. Fixed zero-contribution ablation per other timeframe; no refit or selection.",
        "decision": "All five targets must show converged side gains over both controls across each year before five-TF directional qualification. Joint/QUIET support is separate. No independent or economic claim follows.",
        "invocations": 1, "deadline_seconds": 240, "memory": "12G", "swap": "512M",
        "TEST_authorized": False, "native_training_authorized": False,
    }


def build_plan(scope_ref, quality, boot):
    s = host.read(scope_ref, SCOPE)
    q = host.read(quality, BOOT.qual_path)
    require(s == scope() and q["scope"] == scope_ref and q["source_commit"] == s["source_commit"]
            and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
            and q["cases_passed"] > 0 and q["real_models_or_data_loaded"] is False, "SOURCE_QUALIFIED")
    return {**s, "scope": scope_ref, "source_qualification": quality, "boot": boot}


def archive_paths(label):
    return shared.archive_paths(label, name=NAME)


def archive_verified(ref, plan_ref, label):
    shared.archive_verified(ref, plan_ref, label, name=NAME)


def run(binding, preflight):
    p, policy, cert, old, cap = shared.inspect_cpu_study(
        binding, preflight, boot_context=BOOT, build_expected_plan=build_plan)
    state_cert = quiet.validate_d1_support_inputs(p["d1_support_inputs"])
    if preflight:
        return {"status": "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT", "plan": binding, "execution": cap}
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy, "execution": cap,
                                              "observed_utc": host.stamp()})
    began = time.monotonic()
    terminal = {"plan": binding, "claim": claim, "test_data_used": False}

    def timeout(_sig, _frame):
        raise TimeoutError("FIVE_TF_PROBABILITY_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(p["deadline_seconds"])
    try:
        target_ref = p["target_inputs"]["direction_path_target_arrays"]
        state_ref = p["d1_support_inputs"]["state_tape"]
        opens = links.baseline._payload_guard({"target": target_ref, "state_tape": state_ref})
        arrays = links.load_five_tf_data(p["target_inputs"], cert)
        windows = {str(year): (links._axis(year)[0], links._axis(year)[1] - links.PURGE_NS)
                   for year in p["years"]}
        d1 = quiet.analyze_d1_quiet_support(p["d1_support_inputs"], state_cert, arrays, windows)
        scores = estimator.evaluate(arrays)
        for year, fold in scores["folds"].items():
            measured = old["review"]["years"][year]
            require(fold["score_rows"] == measured["score_rows"]
                    and fold["score_end_exclusive_ns"] == measured["score_issue_end_exclusive_ns"]
                    and all(t["score_support"] == measured["timeframe_support"][tf]["future"]
                            for tf, t in fold["targets"].items()), "MATCHED_MEASURED_FOLD_SUPPORT")
        authority.require_current_boot(p["boot"], source_commit=p["source_commit"],
                                       source_qualification=p["source_qualification"], context=BOOT)
        require(p == build_plan(p["scope"], p["source_qualification"], p["boot"])
                and host.file_ref(host.POLICY) == policy and host.file_ref(PLAN) == binding
                and all(opens.get(r["path"], 0) and host.file_ref(Path(r["path"])) == r
                        for r in (target_ref, state_ref)), "BOOKENDS")
        result = host.publish(ROOT / "RESULT.json", {
            "plan": binding, "claim": claim, "scores": scores, "d1_quiet": d1, "seconds": time.monotonic() - began,
            "payload_opens": opens, "test_data_used": False, "native_training": False,
            "native_model_forwards": 0, "source_unchanged": True, "economic_edge_proven": False,
        })
        terminal.update(status="COMPLETE", result=result, exit_code=0, source_unchanged=True)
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
    if args.phase in ("preflight", "run"):
        value = run({"path": str(PLAN), "sha256": args.sha256}, args.phase == "preflight")
    else:
        cap = host.capped()
        if args.phase in ("SOURCE", "FINAL"):
            binding = {"path": str(PLAN), "sha256": args.sha256}
            path = ROOT.with_name(NAME + "_" + args.phase + "_ARCHIVE_REFS.json")
            refs = host.read({"path": str(path), "sha256": args.refs_sha256}, path)
            require(refs["plan"] == binding and refs["label"] == args.phase, "ARCHIVE_CONFIG")
            value = shared.archive_phase(args.phase, binding, refs["refs"], boot_context=BOOT)
        else:
            value = authority.boot_phase(args.phase, {"path": str(BOOT.scope_path), "sha256": args.sha256},
                                         host.git("rev-parse", "HEAD"), cap, context=BOOT)
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
