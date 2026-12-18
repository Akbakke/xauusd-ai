"""Freeze the one 2019 fit before separately admitted scoring of 2020."""

import argparse
import time

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_early_development_data_run_v1 as data
from gx1.audit import native_m5_early_development_model_v1 as model

host, archive, context, targets = data.host, data.archive, data.context, data.targets
read, ref, need = host.read, host.file_ref, data.need
BOOT = archive.EARLY_DEV_FIT_REQUALIFIED_BOOT
NAMES = {"fit": BOOT.name, "score": "M5_EARLY_DEV_SCORE_20261218_001"}
CALIBRATION = False
ORIGINAL_FIT = NAMES["fit"]
ORIGINAL_SCORE = NAMES["score"]
DATA_TERMINAL = archive.EARLY_DEV_FIT_BOOT.previous_terminal
DATA_FINAL = {"path": str(context.archive_paths("FINAL", name=data.NAME)[2]),
              "sha256": "007d2c517adffdc8883e165399a865e2386175480f5ed41e5aa26d4d2723f77d"}


def select_calibration():
    global BOOT, NAMES, CALIBRATION
    BOOT = archive.EARLY_DEV_CALIBRATION_BOOT
    NAMES = {"fit": BOOT.name, "score": "M5_EARLY_DEV_CALIBRATION_SCORE_20261218_001"}
    CALIBRATION = True


def path(stage, suffix=""):
    return host.EVIDENCE / (NAMES[stage] + suffix)


def fit_parent(name=None):
    name = NAMES["fit"] if name is None else name
    root = host.EVIDENCE / name
    terminal_ref = ref(root / "TERMINAL.json")
    terminal = read(terminal_ref)
    final = ref(root.with_name(name + "_FINAL.receipt.json"))
    context.archive_verified(final, terminal["plan"], "FINAL", name=name)
    need(terminal["status"] == "COMPLETE" and terminal["test_data_used"] is False
         and terminal["exit_code"] == 0 and terminal["remaining_invocations"] == 0, "FROZEN_FIT_PARENT")
    fit = read(terminal["result"], root / "FROZEN_FIT.json")
    frozen_fit = fit["frozen"]
    need(fit["plan"] == terminal["plan"] and fit["claim"] == terminal["claim"]
         and fit["fit_calls"] == 1 and fit["score_outcome_rows_gathered"] == 0
         and fit["test_data_used"] is frozen_fit["test_data_used"] is False
         and frozen_fit["all_supported_heads_converged"] is True
         and frozen_fit["frozen_sha256"] == model._seal({k: v for k, v in frozen_fit.items() if k != "frozen_sha256"}),
         "AUTHENTIC_FROZEN_FIT_BEFORE_SCORE")
    if CALIBRATION and name == NAMES["fit"]:
        from gx1.audit import native_m5_early_development_calibration_v1 as calibration
        calibration.verify(fit["calibration"], frozen_fit)
    return {"terminal": terminal_ref, "frozen_fit": terminal["result"], "final": final}


def plan(stage):
    name = NAMES[stage]
    qualification = ref(BOOT.qual_path)
    q = read(qualification)
    host.head_clear(q["source_commit"])
    need(q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and q["real_models_or_data_loaded"] is False and q["cases_passed"] > 0, "FIT_SOURCE_QUALIFICATION")
    terminal = read(DATA_TERMINAL)
    context.archive_verified(DATA_FINAL, terminal["plan"], "FINAL", name=data.NAME)
    prepared = read(terminal["result"], data.ROOT / "RESULT.json")
    need(terminal["status"] == "COMPLETE" and prepared["score_outcome_rows_gathered"] == prepared["model_fits"] == 0
         and prepared["test_data_used"] is False, "DATA_PARENT")
    result = {
        "name": name, "stage": stage, "qualification": qualification, "source_commit": q["source_commit"],
        "output_root": str(path(stage)), "output_names": [], "data_terminal": DATA_TERMINAL,
        "data_final": DATA_FINAL, "max_invocations": 1, "test_data_used": False,
        "design": read(terminal["plan"])["design"], "native_training_authorized": False,
        "research_fit_calls": int(stage == "fit"),
    }
    if stage == "fit":
        boot = ref(BOOT.post_path)
        archive.require_current_boot(boot, source_commit=q["source_commit"],
                                     source_qualification=qualification, context=BOOT)
        result.update(boot=boot, inputs={"fit": prepared["fit_arrays"]["arrays"]})
    else:
        fit = fit_parent()
        result.update(fit=fit, inputs={"dev": prepared["dev_input_arrays"]["arrays"], **targets.bindings()})
        targets.inspect(targets.bindings())
    if CALIBRATION:
        from gx1.audit import native_m5_early_development_calibration_v1 as calibration
        former = fit_parent(ORIGINAL_FIT)
        need(former["terminal"]["sha256"] == "3f69c97277a5fc1be5e65adc295bb0e6b37788ce53fd7bd479d7bbaf63f0beb7",
             "EXACT_ORIGINAL_FIT_PARENT")
        result["calibration"] = {"method": calibration.METHOD, "calibration_start_ns": calibration.START,
                                 "original_fit": former}
        if stage == "score":
            old_terminal = ref(host.EVIDENCE / ORIGINAL_SCORE / "TERMINAL.json")
            old = read(old_terminal)
            need(old_terminal == BOOT.previous_terminal and old["status"] == "COMPLETE"
                 and old["test_data_used"] is False, "EXACT_ORIGINAL_SCORE_PARENT")
            old_final = ref(host.EVIDENCE / (ORIGINAL_SCORE + "_FINAL.receipt.json"))
            context.archive_verified(old_final, old["plan"], "FINAL", name=ORIGINAL_SCORE)
            result["calibration"]["original_score"] = {"terminal": old_terminal, "result": old["result"],
                                                       "final": old_final}
    return result


def policy(stage, binding, active):
    key = NAMES[stage].lower()
    policy_ref = ref(host.POLICY)
    p = read(policy_ref)
    current = p["current_work"]
    work = current["direction_low_adverse_work"]
    lane = work[key]
    need(lane == p[key] and lane["plan"] == binding and lane["remaining_invocations"] == 1
         and all(p.get(flag) is False for flag in (*host.FLAGS, "tf32_allowed"))
         and work["TEST_authorized"] is lane["TEST_authorized"] is lane["training_authorized"] is False,
         "FIT_SCORE_CLOSED_POLICY")
    need(lane["research_fit_authorized"] is (active and stage == "fit")
         and lane["execution_authorized"] is active, "EXACT_STAGE_AUTHORITY")
    if active:
        need(lane["state"] == "ACTIVE" and current["active_plan"] == work["active_plan"] == binding
             and current["active_stage"] == key and lane["preflight"] == ref(path(stage, "_PREFLIGHT.json")),
             "FIT_SCORE_ACTIVE")
    else:
        need(lane["state"] == "PREPARED" and current["active_plan"] is work["active_plan"] is None
             and current["prepared_plan"] == binding, "FIT_SCORE_PREPARED")
    return policy_ref, lane


def bundle(stage, label, binding, members):
    return archive.write_local_archive(NAMES[stage], NAMES[stage].lower(), label, binding,
                                       {host.typed(item): item for item in members},
                                       context.archive_paths(label, name=NAMES[stage]))


def load(binding, names):
    input_path = host.typed(binding)
    need(ref(input_path) == binding, "EXACT_INPUT_ARCHIVE")
    with np.load(input_path, allow_pickle=False) as arrays:
        need(len(arrays.files) == len(names) and set(arrays.files) == set(names), "EXACT_INPUT_MEMBERS")
        return {key: arrays[key] for key in names}


def fit(p):
    arrays = load(p["inputs"]["fit"], ("values", "partition", *model.LABEL_KEYS))
    need(np.all(arrays.pop("partition") == 0), "FIT_2019_ONLY")
    values = arrays.pop("values")
    if CALIBRATION:
        from gx1.audit import native_m5_early_development_calibration_v1 as calibration
        original = read(p["calibration"]["original_fit"]["frozen_fit"])["frozen"]
        return {"frozen": original, "calibration": calibration.fit(values, arrays, original),
                "score_outcome_rows_gathered": 0, "fit_calls": 1, "calibration_fits": 1}
    return {"frozen": model.fit(values, arrays), "score_outcome_rows_gathered": 0, "fit_calls": 1}


def score(p):
    fit_doc = read(p["fit"]["frozen_fit"])
    frozen = fit_doc["frozen"]
    if CALIBRATION:
        from gx1.audit import native_m5_early_development_calibration_v1 as calibration
        calibration.verify(fit_doc["calibration"], frozen)
    arrays = load(p["inputs"]["dev"], ("values", "partition", "issue_ns", "source_rows"))
    pointer = np.searchsorted(model.QUARTER_EDGES_NS, arrays["issue_ns"], side="right")
    need(np.array_equal(arrays["partition"], pointer)
         and np.array_equal(np.unique(pointer), np.arange(1, 5)), "FOUR_EXACT_QUARTERS")
    tape = targets.open_archive(targets.bindings())
    quarters = [targets.gather(tape, arrays["issue_ns"][pointer == index],
                               arrays["source_rows"][pointer == index], fold_upper_ns=upper)
                for index, upper in enumerate(targets.FOLD_EDGES_NS[2:], start=1)]
    labels = {key: np.concatenate([quarter[key] for quarter in quarters]) for key in model.LABEL_KEYS}
    evidence = model.score(frozen, arrays["values"], labels)
    result = {"readout": evidence, "score_outcome_rows_gathered": len(labels["issue_ns"]), "fit_calls": 0}
    if CALIBRATION:
        original = read(p["calibration"]["original_score"]["result"])
        need(original["readout"] == evidence, "EXACT_ORIGINAL_2020_CONTROL")
        calibrated = model.score(frozen, arrays["values"], labels, m15_residual_scale=fit_doc["calibration"]["scale"])
        pairs = [(evidence["pooled"], calibrated["pooled"]), *
                 zip(evidence["quarters"].values(), calibrated["quarters"].values(), strict=True)]
        for first, second in pairs:
            for tf in model.TIMEFRAMES:
                a, b = first["timeframes"][tf], second["timeframes"][tf]
                if tf != "M15":
                    need(a == b, "UNCHANGED_OTHER_TIMEFRAMES")
                else:
                    need(a["support"] == b["support"] and all(a["arms"][arm] == b["arms"][arm]
                         for arm in ("prior", "persistence")), "MATCHED_M15_REFERENCES")
        result.update(calibrated=calibrated, calibration=fit_doc["calibration"], calibration_fits=0,
                      exact_original_control_reproduced=True)
    return result


def run(stage, p, binding, guard):
    proof = data.execution_proof()
    policy_ref, lane = policy(stage, binding, True)
    context.archive_verified(lane["source_archive"], binding, "SOURCE", name=NAMES[stage])
    pre = read(lane["preflight"], path(stage, "_PREFLIGHT.json"))
    need(pre["plan"] == binding and pre["status"] == "READY" and pre["physical_payload_opens"] == {},
         "FIT_SCORE_PREFLIGHT")
    root = path(stage)
    root.mkdir()
    claim = host.publish(root / "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": proof,
                         "preflight": lane["preflight"], "source_archive": lane["source_archive"],
                         "remaining_invocations": 0, "claimed_utc": host.stamp()})
    start = time.monotonic()
    try:
        guard["enabled"] = True
        print("Fitting the 2019 freeze" if stage == "fit" else "Scoring all four frozen 2020 quarters", flush=True)
        evidence = fit(p) if stage == "fit" else score(p)
        guard["enabled"] = False
        host.head_clear(p["source_commit"])
        need(ref(host.POLICY) == policy_ref and not guard["denied_attempts"]
             and not FIREWALL["denied_attempts"], "FIT_SCORE_BOOKEND")
        result = host.publish(root / ("FROZEN_FIT.json" if stage == "fit" else "RESULT.json"), {
            **evidence, "plan": binding, "claim": claim, "source_unchanged": True,
            "test_data_used": False, "payload": guard,
        })
    except Exception as exc:
        guard["enabled"] = False
        host.publish(root / "TERMINAL.json", {"status": "ABORTED", "plan": binding, "claim": claim,
                     "remaining_invocations": 0, "relaunch_allowed": False, "exit_code": 1,
                     "test_data_used": False, "failure": str(exc), "payload": guard,
                     "wall_seconds": time.monotonic() - start})
        raise
    return host.publish(root / "TERMINAL.json", {"status": "COMPLETE", "plan": binding, "claim": claim,
                        "remaining_invocations": 0, "relaunch_allowed": False, "exit_code": 0,
                        "source_unchanged": True, "test_data_used": False, "result": result,
                        "wall_seconds": time.monotonic() - start})


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("phase", choices=("scope", "inspect-pre", "dispatch", "inspect-post",
                                          "plan", "preflight", "run", "final"))
    parser.add_argument("--calibration", action="store_true")
    args = parser.parse_args()
    if args.calibration:
        select_calibration()
    stage, phase = args.stage, args.phase
    binary_guard = data.frozen._price_fact_dev_payload_guard
    if phase != "run":
        cap = host.capped()
    if phase in ("scope", "inspect-pre", "dispatch", "inspect-post"):
        need(stage == "fit", "REBOOT_FIT_ONLY")
        guard = binary_guard({"inputs": {}, "output_root": str(path(stage)), "output_names": []})
        q = ref(BOOT.qual_path)
        commit = read(q)["source_commit"]
        host.head_clear(commit)
        if phase == "scope":
            print(host.publish(BOOT.scope_path, archive.build_scope(commit, q, context=BOOT)))
        else:
            print(archive.boot_phase(phase, ref(BOOT.scope_path), commit, cap, context=BOOT))
        return
    if phase == "plan":
        guard = binary_guard({"inputs": {}, "output_root": str(path(stage)), "output_names": []})
        print(host.publish(path(stage, "_PLAN.json"), plan(stage)))
        return
    binding = ref(path(stage, "_PLAN.json"))
    p = read(binding)
    guard = binary_guard(p)
    need(p == plan(stage), "EXACT_FIT_SCORE_PLAN")
    if phase == "preflight":
        policy(stage, binding, False)
        need(not path(stage).exists() and not guard["denied_attempts"], "FIT_SCORE_FRESH_OUTPUT")
        pre = host.publish(path(stage, "_PREFLIGHT.json"), {"plan": binding, "status": "READY",
                           "physical_payload_opens": guard["physical_payload_opens"], "test_data_used": False})
        quality = read(p["qualification"])
        members = [binding, p["qualification"], pre, DATA_TERMINAL, DATA_FINAL, *quality["sources"]]
        members.extend(archive.boot_archive_refs(p["boot"], context=BOOT) if stage == "fit"
                       else p["fit"].values())
        if CALIBRATION:
            members.extend(p["calibration"]["original_fit"].values())
            if stage == "score":
                members.extend(p["calibration"]["original_score"].values())
        print(pre)
        print(bundle(stage, "SOURCE", binding, list({item["path"]: item for item in members}.values())))
    elif phase == "run":
        print(run(stage, p, binding, guard))
    else:
        terminal = ref(path(stage) / "TERMINAL.json")
        t = read(terminal)
        need(t["plan"] == binding and t["test_data_used"] is False and t["remaining_invocations"] == 0,
             "FIT_SCORE_TERMINAL")
        members = [binding, terminal, t["claim"], ref(path(stage, "_RUN.log"))]
        if t["exit_code"] == 0:
            members.append(t["result"])
        print(bundle(stage, "FINAL", binding, members))


if __name__ == "__main__":
    main()
