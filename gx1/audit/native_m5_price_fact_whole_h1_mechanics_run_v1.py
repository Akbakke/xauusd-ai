"""One-use signed whole-H1 mechanics and matched chronological TRAIN pass."""

import argparse
import os
from pathlib import Path
import re
import signal
import sys
import time

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

    FIREWALL = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_price_fact_centered_up_june_inputs_v1 as centered_june
from gx1.audit import native_m5_price_fact_centered_up_mechanics_run_v1 as established
from gx1.contracts import native_m5_price_fact_order_execution_v1 as control

host, core, guards, boot = established.host, established.core, established.guards, established.boot
ARCHIVE, capture, archived = established.ARCHIVE, established.capture, established.archived
PREFIX, LIMITS, PREFLIGHT_PASS = established.PREFIX, established.LIMITS, established.PREFLIGHT_PASS
PUBLIC_OUTPUTS = established.PUBLIC_OUTPUTS
SCHEMA = "gx1_whole_h1_two_process_mechanics_v1"
METHOD = "whole_provider_H1_certified_S_only_v1"
BATCHES = (1, 2, 228, 3693)
WITNESSES = ("earliest_mixed_full_batch", "second_earliest_mixed_full_batch", "earliest_empty_full_batch", "final_tail")
WARM_NAME = "M5_PRICE_FACT_AUX0_WHOLE_H1_WARM_20261216_001"
COLD_NAME = "M5_PRICE_FACT_AUX0_WHOLE_H1_COLD_20261216_001"
SUPPORT_NAME = "M5_PRICE_FACT_AUX0_WHOLE_H1_SUPPORT_20261216_002"
SUPPORT = {
    "plan": centered_june.pin(SUPPORT_NAME + "_PLAN.json", "f919b290c6eaa7c6f4b9dfda71b8f5e43730552d33f08d1bf784283134e337ea"),
    "terminal": centered_june.pin(SUPPORT_NAME + "/TERMINAL.json", "04a0083f30d8a481484c98c538a21fe01c5dd2e6e844e6fb4a21f43b78bdab73"),
    "result": centered_june.pin(SUPPORT_NAME + "/RESULT.json", "97a391e726330c8114abaeb614717e4f41cf6db4f46df8d9ca951809a23505ea"),
    "final": centered_june.pin(SUPPORT_NAME + "_FINAL.receipt.json", "aaa3fb5b85904ff64972d2c08ad39d281fd3998df29d7ecbe3a2c324234a116d"),
}
RUNTIME_REFERENCE = centered_june.SCIENCE["plan"]
SCI_LIMITS = {**LIMITS, "MAX_WALL_SECONDS": 45030, "MODEL_MAX_WALL_SECONDS": 45000}
CONFLICT_SCOUT_LIMITS = {**LIMITS, "MAX_WALL_SECONDS": 4500, "MODEL_MAX_WALL_SECONDS": 4470}
SCI002_LIMITS = {**SCI_LIMITS, "GPU_MAX_POWER_LIMIT_W": 160}
YEAR_LIMITS = {**LIMITS, "GPU_MAX_POWER_LIMIT_W": 160}
YEAR_VISITS = (0, 1476, 1477)
YEAR_SCI_VISITS = 5171
YEAR_CAPSULES = {"warm": ("CURSOR002", "REFERENCE_CURSOR003"), "cold": ("REPLAYED_CURSOR003",)}
YEAR_DATA_KEY = "m5_whole_h1_year_contrast_data_20261216_003"
SCI_ROWS, SCI_VISITS, SCI_H1_UPDATES = 354550, 3694, 3680
SCI_CURSOR_NAMES = tuple(f"CURSOR{cursor:06d}" for cursor in range(256, SCI_VISITS, 256))
SCI_FINAL = f"FINAL{SCI_VISITS:06d}"
SCI_COLD_FINAL = centered_june.pin(
    COLD_NAME + "_FINAL.receipt.json", "d3292025087a62861a9bb0a9fdd89f17be524f8e1ae03bcf8feab518a632a069"
)
SCI_COLD_RESULT = centered_june.pin(
    COLD_NAME + "/RESULT.json", "2ac82c0e9865c16a7259e0a3502c4e56b24a33460d26b4e4cc77fe71010a44d3"
)


class Stage(established.Stage):
    @property
    def scientific(self):
        return self.role == "scientific"

    @property
    def year_boundary(self):
        return self.name in (boot.WHOLE_H1_YEAR_WARM_NAME, boot.WHOLE_H1_YEAR_COLD_NAME)

    @property
    def year_arm(self):
        return {boot.WHOLE_H1_YEAR_EARLIER_NAME: "earlier", boot.WHOLE_H1_YEAR_REPEAT_NAME: "repeat",
                **boot.FIVE_SIDE_YEAR_ARMS}.get(self.name)

    @property
    def five_side_year(self):
        return self.name in boot.FIVE_SIDE_YEAR_ARMS

    @property
    def five_side_year_recovery(self):
        return self.name == boot.FIVE_SIDE_YEAR_RESUME_NAME

    @property
    def year_scientific(self):
        return self.year_arm is not None

    @property
    def conflict_scout(self):
        return self.name == boot.WHOLE_H1_CONFLICT_SCOUT_NAME

    @property
    def five_side_scout(self):
        return self.name == boot.WHOLE_FIVE_TF_SIDE_SCOUT_NAME

    @property
    def five_side_replay(self):
        return self.name == boot.WHOLE_FIVE_TF_SIDE_REPLAY_NAME

    @property
    def bounded_continuation(self):
        return self.conflict_scout or self.five_side_scout or self.five_side_replay

    @property
    def limits(self):
        if self.bounded_continuation:
            return CONFLICT_SCOUT_LIMITS
        if self.year_scientific:
            return SCI002_LIMITS
        if self.year_boundary:
            return YEAR_LIMITS
        if self == SCI002:
            return SCI002_LIMITS
        return SCI_LIMITS if self.scientific else LIMITS

    @property
    def context(self):
        if self.five_side_year:
            return boot.five_side_year_boot(self.name)
        if self.five_side_replay:
            return boot.whole_five_tf_side_replay_boot()
        if self.five_side_scout:
            return boot.whole_five_tf_side_scout_boot()
        if self.conflict_scout:
            return boot.whole_h1_conflict_scout_boot()
        if self.year_scientific:
            return boot.whole_h1_year_earlier_boot() if self.year_arm == "earlier" else boot.whole_h1_year_repeat_boot()
        if self.year_boundary:
            return boot.WHOLE_H1_YEAR_WARM_BOOT if self.role == "warm" else boot.whole_h1_year_cold_boot()
        if self == SCI002:
            return boot.WHOLE_H1_SCI_RECOVERY_BOOT
        if self.scientific:
            return boot.WHOLE_H1_SCI_BOOT
        return boot.WHOLE_H1_WARM_BOOT if self.role == "warm" else boot.whole_h1_cold_boot()

    @property
    def outputs(self):
        if self.five_side_year:
            from gx1.audit import native_m5_five_side_year_work_v1 as year

            forecasts = year.FORECASTS[-1:] if self.five_side_year_recovery else year.FORECASTS
            capsules = year.CAPSULES[-1:] if self.five_side_year_recovery else year.CAPSULES
            return [*PUBLIC_OUTPUTS, *forecasts,
                    *(name + suffix for name in capsules for suffix in (".pt", "_RECEIPT.json"))]
        if self.five_side_replay:
            from gx1.audit import native_m5_five_side_replay_work_v1 as replay

            return [*PUBLIC_OUTPUTS, replay.REPLAY_FIT, replay.REPLAY_SCORE,
                    replay.CAPSULE + ".pt", replay.CAPSULE + "_RECEIPT.json"]
        if self.five_side_scout:
            from gx1.audit import native_m5_five_side_pair_work_v1 as five

            return [*PUBLIC_OUTPUTS, five.BASELINE_FIT, five.FIVE_FIT, five.FIVE_SCORE,
                    five.CAPSULE + ".pt", five.CAPSULE + "_RECEIPT.json"]
        if self.conflict_scout:
            from gx1.audit import native_m5_whole_h1_conflict_pair_work_v1 as pair

            return [*PUBLIC_OUTPUTS, pair.BASELINE_FORECAST, pair.PROJECTED_FORECAST,
                    pair.CAPSULE + ".pt", pair.CAPSULE + "_RECEIPT.json"]
        if self.year_scientific:
            from gx1.audit import native_m5_whole_h1_year_scientific_work_v1 as year

            capsules = year.CAPSULES
            outputs = [*PUBLIC_OUTPUTS, "TRAIN_FINAL.npz"]
        elif self.scientific:
            capsules = (*SCI_CURSOR_NAMES, SCI_FINAL)
            outputs = [*PUBLIC_OUTPUTS, "TRAIN_FINAL.npz"]
        else:
            if self.year_boundary:
                capsules = YEAR_CAPSULES[self.role]
            else:
                capsules = ("CURSOR001", "REFERENCE_CURSOR004") if self.role == "warm" else ("REPLAYED_CURSOR004",)
            outputs = PUBLIC_OUTPUTS
        return [*outputs, *(name + suffix for name in capsules for suffix in (".pt", "_RECEIPT.json"))]

    @property
    def updates(self):
        if self.bounded_continuation:
            from gx1.audit import native_m5_whole_h1_conflict_pair_work_v1 as pair

            return pair.STOP - pair.START
        if self.five_side_year_recovery:
            return SCI_VISITS
        if self.year_scientific:
            return YEAR_SCI_VISITS
        if self.year_boundary:
            return 3 if self.role == "warm" else 1
        if self.scientific:
            return SCI_VISITS
        return len(BATCHES) if self.role == "warm" else len(BATCHES) - 1


WARM = Stage("warm", WARM_NAME, WARM_NAME.lower())
COLD = Stage("cold", COLD_NAME, COLD_NAME.lower())
SCI = Stage("scientific", boot.WHOLE_H1_SCI_NAME, boot.WHOLE_H1_SCI_NAME.lower())
SCI002 = Stage("scientific", boot.WHOLE_H1_SCI_RECOVERY_NAME, boot.WHOLE_H1_SCI_RECOVERY_NAME.lower())
YEAR_WARM = Stage("warm", boot.WHOLE_H1_YEAR_WARM_NAME, boot.WHOLE_H1_YEAR_WARM_NAME.lower())
YEAR_COLD = Stage("cold", boot.WHOLE_H1_YEAR_COLD_NAME, boot.WHOLE_H1_YEAR_COLD_NAME.lower())
YEAR_EARLIER = Stage("scientific", boot.WHOLE_H1_YEAR_EARLIER_NAME, boot.WHOLE_H1_YEAR_EARLIER_NAME.lower())
YEAR_REPEAT = Stage("scientific", boot.WHOLE_H1_YEAR_REPEAT_NAME, boot.WHOLE_H1_YEAR_REPEAT_NAME.lower())
CONFLICT_SCOUT = Stage("scientific", boot.WHOLE_H1_CONFLICT_SCOUT_NAME, boot.WHOLE_H1_CONFLICT_SCOUT_NAME.lower())
FIVE_SIDE_SCOUT = Stage("scientific", boot.WHOLE_FIVE_TF_SIDE_SCOUT_NAME, boot.WHOLE_FIVE_TF_SIDE_SCOUT_NAME.lower())
FIVE_SIDE_REPLAY = Stage("scientific", boot.WHOLE_FIVE_TF_SIDE_REPLAY_NAME, boot.WHOLE_FIVE_TF_SIDE_REPLAY_NAME.lower())
FIVE_SIDE_YEAR_EARLIER = Stage("scientific", boot.FIVE_SIDE_YEAR_EARLIER_NAME, boot.FIVE_SIDE_YEAR_EARLIER_NAME.lower())
FIVE_SIDE_YEAR_REPEAT = Stage("scientific", boot.FIVE_SIDE_YEAR_REPEAT_NAME, boot.FIVE_SIDE_YEAR_REPEAT_NAME.lower())
FIVE_SIDE_YEAR_RESUME = Stage("scientific", boot.FIVE_SIDE_YEAR_RESUME_NAME, boot.FIVE_SIDE_YEAR_RESUME_NAME.lower())
STAGES = {stage.name: stage for stage in (WARM, COLD, SCI, SCI002, YEAR_WARM, YEAR_COLD, YEAR_EARLIER, YEAR_REPEAT,
                                        CONFLICT_SCOUT, FIVE_SIDE_SCOUT, FIVE_SIDE_REPLAY, FIVE_SIDE_YEAR_EARLIER, FIVE_SIDE_YEAR_REPEAT,
                                        FIVE_SIDE_YEAR_RESUME)}


def need(condition, detail):
    if not condition:
        raise ValueError("WHOLE_H1_MECHANICS_" + detail)


def source_refs(stage=None):
    sources = {ref["path"]: ref for ref in established.source_refs()}
    for relative in (
        "gx1/audit/native_m5_price_fact_whole_h1_mechanics_run_v1.py",
        "gx1/audit/native_m5_price_fact_whole_h1_mechanics_v1.py",
        "gx1/audit/native_m5_price_fact_whole_h1_mechanics_work_v1.py",
        "gx1/audit/native_m5_price_fact_whole_h1_support_v1.py",
        "gx1/contracts/market_state_ta_integrated_objective_v1.py",
        "gx1/contracts/native_m5_low_adverse_targets_v1.py",
        "gx1/models/native_m5_low_adverse_mean_v1.py",
        "tests/test_gx1_capped_run_contract.py",
        "tests/test_native_m5_price_fact_whole_h1_mechanics_v1.py",
        "tests/test_native_m5_price_fact_whole_h1_mechanics_work_v1.py",
        "tests/test_native_m5_price_fact_whole_h1_support_v1.py",
    ):
        ref = host.file_ref(host.REPO / relative)
        sources[ref["path"]] = ref
    if stage is not None and stage.scientific:
        for relative in (
            "gx1/audit/native_m5_price_fact_whole_h1_train_work_v1.py",
            "gx1/audit/native_m5_price_fact_whole_h1_scientific_scores_v1.py",
            "tests/test_native_m5_price_fact_whole_h1_train_work_v1.py",
            "tests/test_native_m5_price_fact_whole_h1_scientific_scores_v1.py",
        ):
            ref = host.file_ref(host.REPO / relative)
            sources[ref["path"]] = ref
    if stage == SCI002:
        for relative in (
            "tests/test_gx1_capped_execution.py",
            "tests/test_native_m5_h1_linear_host_whole_h1_recovery_v1.py",
            "tests/test_native_m5_price_fact_whole_h1_recovery_route_v1.py",
        ):
            ref = host.file_ref(host.REPO / relative)
            sources[ref["path"]] = ref
    if stage is not None and (stage.year_boundary or stage.year_scientific):
        for relative in (
            "gx1/audit/native_m5_whole_h1_year_boundary_work_v1.py",
            "gx1/audit/native_m5_whole_h1_year_boundary_power_v1.py",
            "gx1/audit/native_m5_whole_h1_year_contrast_packets_v1.py",
            "gx1/audit/native_m5_early_train_axis_qualification_v1.py",
            "gx1/audit/native_m5_whole_h1_year_contrast_visits_v1.py",
            "gx1/audit/native_m5_price_fact_whole_h1_train_work_v1.py",
            "tests/test_native_m5_whole_h1_year_boundary_route_v1.py",
            "tests/test_native_future_state_training_optimizer_membership_v1.py",
            "tests/test_native_m5_whole_h1_year_contrast_packets_v1.py",
        ):
            ref = host.file_ref(host.REPO / relative)
            sources[ref["path"]] = ref
    if stage is not None and stage.year_scientific:
        for relative in ("gx1/audit/native_m5_whole_h1_year_scientific_work_v1.py",
                         "tests/test_native_m5_whole_h1_year_scientific_route_v1.py"):
            ref = host.file_ref(host.REPO / relative)
            sources[ref["path"]] = ref
    if stage is not None and stage.five_side_year:
        for relative in ("gx1/audit/native_m5_five_side_year_work_v1.py",
                         "gx1/audit/native_m5_price_fact_whole_h1_bar_readout_v1.py",
                         "gx1/contracts/gx1_capped_execution_v1.py",
                         "gx1/audit/native_m5_whole_h1_conflict_pair_work_v1.py",
                         "tests/test_native_m5_five_side_year_work_v1.py",
                         "tests/test_gx1_capped_run_native_year_contract.py"):
            ref = host.file_ref(host.REPO / relative)
            sources[ref["path"]] = ref
    if stage is not None and (stage.five_side_scout or stage.five_side_replay or stage.five_side_year):
        for relative in ("gx1/audit/native_m5_five_side_pair_work_v1.py",
                         "gx1/audit/native_future_state_training_v1.py",
                         "tests/test_native_future_state_training_optimizer_membership_v1.py",
                         "tests/test_native_m5_five_side_pair_v1.py"):
            ref = host.file_ref(host.REPO / relative)
            sources[ref["path"]] = ref
    if stage is not None and stage.five_side_replay:
        for relative in ("gx1/audit/native_m5_five_side_replay_work_v1.py",
                         "gx1/audit/native_m5_horizon_path_study_v1.py",
                         "tests/test_native_m5_five_side_replay_v1.py"):
            ref = host.file_ref(host.REPO / relative)
            sources[ref["path"]] = ref
    if stage is not None and stage.bounded_continuation:
        for relative in ("gx1/audit/native_m5_whole_h1_conflict_pair_work_v1.py",
                         "gx1/audit/native_m5_h1_linear_host_v1.py",
                         "gx1/audit/native_m5_price_fact_whole_h1_bar_readout_v1.py",
                         "tests/test_native_m5_whole_h1_conflict_pair_v1.py"):
            ref = host.file_ref(host.REPO / relative)
            sources[ref["path"]] = ref
    return list(sources.values())


def _support_witnesses(report):
    witnesses = tuple(report[name] for name in WITNESSES)
    need(tuple(row["canonical_batch"] for row in witnesses) == BATCHES, "EXACT_WHOLE_H1_CENSUS_BATCHES")
    return witnesses


def _year_warm_capsules(inputs):
    measured = host.read(inputs["warm_result"])["measured"]
    boundary = host.read(inputs["warm_boundary_receipt"])
    reference = host.read(inputs["warm_reference_receipt"])
    need(measured["role"] == "warm" and measured["test_data_used"] is False
         and measured["counts"]["optimizer_updates"] == 3
         and [step["canonical_batch"] for step in measured["steps"]] == list(YEAR_VISITS)
         and measured["checkpoints"]["CURSOR002"]["receipt_document"] == boundary
         and measured["checkpoints"]["REFERENCE_CURSOR003"]["receipt_document"] == reference
         and boundary["plan"] == reference["plan"] == inputs["warm_plan"]
         and boundary["checkpoint"] == inputs["warm_checkpoint"]
         and (boundary["cursor"], reference["cursor"]) == (2, 3)
         and boundary["selected_canonical_batches"] == reference["selected_canonical_batches"] == list(YEAR_VISITS)
         and set(boundary["proof"]) == set(reference["proof"]) == capture.frozen.FULL10,
         "EXACT_YEAR_WARM_BOUNDARY_AND_REFERENCE")
    return {"plan": inputs["warm_plan"], "measured": measured, "boundary": boundary, "reference": reference}


def _year_inputs(stage):
    from gx1.audit import native_m5_whole_h1_year_contrast_packets_v1 as packets

    inputs, parents = packets.bindings()
    packets.prepare(inputs)
    parents = [*parents, RUNTIME_REFERENCE, SUPPORT["result"]]
    if stage.year_scientific:
        from gx1.audit import native_m5_price_fact_whole_h1_scientific_scores_v1 as scores

        policy = host.read(host.file_ref(host.POLICY), host.POLICY)
        prerequisites = (YEAR_COLD,) if stage == YEAR_EARLIER else (YEAR_COLD, YEAR_EARLIER)
        for predecessor in prerequisites:
            lane = policy[predecessor.key]
            need(lane["state"] == "COMPLETE_CONSUMED" and lane["remaining_invocations"] == 0
                 and lane["execution_authorized"] is lane["training_authorized"] is False, "CLOSED_YEAR_PREREQUISITE")
            prior, _, refs = archived.source_receipts(predecessor.name, lane["terminal"], lane["FINAL_backup"])
            need(prior["optimizer_updates"] == predecessor.updates, "EXACT_YEAR_PREREQUISITE_BUDGET")
            _require_measurement(predecessor, prior["measured"])
            parents.extend(refs)
        need(lane["terminal"] == stage.context.previous_terminal, "EXACT_YEAR_PREDECESSOR_TERMINAL")
        score_inputs, score_parents = scores.input_bindings()
        need(not score_inputs, "FROZEN_SCORE_METADATA_ONLY")
        parents.extend(score_parents)
        if stage == YEAR_REPEAT:
            inputs = {key: inputs[key] for key in packets.ORIGINAL_ROLES}
    if stage == YEAR_COLD:
        inputs = {key: ref for key, ref in inputs.items() if not key.startswith("earlier_")}
        previous = host.read(host.file_ref(host.POLICY), host.POLICY)[YEAR_WARM.key]
        need(previous["state"] == "COMPLETE_CONSUMED" and previous["remaining_invocations"] == 0
             and previous["execution_authorized"] is previous["training_authorized"] is False
             and previous["terminal"] == stage.context.previous_terminal, "EXACT_CONSUMED_YEAR_WARM")
        report, members, refs = archived.source_receipts(YEAR_WARM.name, previous["terminal"], previous["FINAL_backup"])
        capsules = report["measured"]["checkpoints"]
        boundary, reference = (capsules[name] for name in YEAR_CAPSULES["warm"])
        centered_june.members_include(members, boundary["checkpoint"], boundary["receipt"], reference["receipt"])
        inputs.update(warm_plan=previous["plan"], warm_result=previous["result"], warm_checkpoint=boundary["checkpoint"],
                      warm_boundary_receipt=boundary["receipt"], warm_reference_receipt=reference["receipt"])
        _year_warm_capsules(inputs)
        parents.extend((*refs, boundary["receipt"], reference["receipt"]))
    unique = {ref["path"]: ref for ref in parents}
    need(all(unique[ref["path"]] == ref for ref in parents), "EXACT_YEAR_PARENT_HASHES")
    return inputs, list(unique.values())


def inputs_for(stage):
    """Preboot-checkable archived metadata. No runtime collector or payload opens."""
    if stage.five_side_year:
        from gx1.audit import native_m5_five_side_year_work_v1 as year

        if stage.five_side_year_recovery:
            resume, archived_stop = boot.five_side_year_recovery_refs()
            policy = host.read(host.file_ref(host.POLICY), host.POLICY)
            stopped = policy[FIVE_SIDE_YEAR_REPEAT.key]
            need(stopped == policy["current_work"]["direction_low_adverse_work"][FIVE_SIDE_YEAR_REPEAT.key]
                 and stopped["state"] == "FAILED_CONSUMED" and stopped["remaining_invocations"] == 0
                 and all(stopped[key] is False for key in ("TEST_authorized", "execution_authorized",
                                                           "training_authorized", "relaunch_allowed"))
                 and stopped["terminal"] == boot.FIVE_SIDE_YEAR_STOP
                 and stopped["guard_stop_archive"] == boot.FIVE_SIDE_YEAR_STOP_ARCHIVE
                 and stopped["retained_prefix_cursor"] == 1477, "EXACT_CONSUMED_REPEAT_GUARD_STOP")
            inputs, parents = year.recovery_bindings(resume)
            parents = [*parents, RUNTIME_REFERENCE, *archived_stop]
            unique = {ref["path"]: ref for ref in parents}
            need(all(unique[ref["path"]] == ref for ref in parents), "EXACT_FIVE_SIDE_RECOVERY_PARENT_HASHES")
            return inputs, list(unique.values())
        inputs, parents = year.bindings(stage.year_arm)
        previous = STAGES[boot.FIVE_SIDE_YEAR_PREDECESSOR[stage.name]]
        policy = host.read(host.file_ref(host.POLICY), host.POLICY)
        lane = policy[previous.key]
        need(lane["state"] == "COMPLETE_CONSUMED" and lane["remaining_invocations"] == 0
             and lane["terminal"] == stage.context.previous_terminal
             and all(lane[flag] is False for flag in ("TEST_authorized", "execution_authorized",
                                                       "training_authorized", "relaunch_allowed")),
             "EXACT_FIVE_SIDE_YEAR_CONSUMED_PREDECESSOR")
        result, _, refs = archived.source_receipts(previous.name, lane["terminal"], lane["FINAL_backup"])
        need(result["optimizer_updates"] == previous.updates and result["test_data_used"] is False,
             "EXACT_FIVE_SIDE_YEAR_PREDECESSOR_BUDGET")
        _require_measurement(previous, result["measured"])
        parents = [*parents, RUNTIME_REFERENCE, *refs]
        unique = {ref["path"]: ref for ref in parents}
        need(all(unique[ref["path"]] == ref for ref in parents), "EXACT_FIVE_SIDE_YEAR_PARENT_HASHES")
        return inputs, list(unique.values())
    if stage.bounded_continuation:
        if stage.five_side_replay:
            from gx1.audit import native_m5_five_side_replay_work_v1 as pair
        elif stage.five_side_scout:
            from gx1.audit import native_m5_five_side_pair_work_v1 as pair
        else:
            from gx1.audit import native_m5_whole_h1_conflict_pair_work_v1 as pair

        inputs, parents, _ = pair.bindings()
        unique = {ref["path"]: ref for ref in parents}
        need(all(unique[ref["path"]] == ref for ref in parents), "EXACT_CONFLICT_SCOUT_PARENT_HASHES")
        return inputs, list(unique.values())
    if stage.year_boundary or stage.year_scientific:
        return _year_inputs(stage)
    result, _, refs = archived.source_receipts(SUPPORT_NAME, SUPPORT["terminal"], SUPPORT["final"])
    support_plan = host.read(SUPPORT["plan"])
    aux0, _ = control.control_metadata()
    native = aux0["inputs"]
    report = result["whole_h1_support"]
    witnesses = _support_witnesses(report)
    support_terminal = host.read(SUPPORT["terminal"])
    need(support_terminal["plan"] == result["plan"] == SUPPORT["plan"] and support_terminal["result"] == SUPPORT["result"]
         and result["TRAIN_only"] is True and result["test_data_used"] is report["test_data_used"] is False
         and result["NN_forwards"] == result["fit_calls"] == result["optimizer_updates"] == 0
         and report["rows"] == support_plan["rows"] == 354550
         and report["batches"] == 3694 and report["batch_rows"] == 96 and report["tail_rows"] == 22
         and support_plan["inputs"]["joint_train_truth"] == native["target_arrays"]
         and all(row["known_both_sides"] is (index < 2) for index, row in enumerate(witnesses)),
         "EXACT_ARCHIVED_WHOLE_H1_SUPPORT")
    inputs = {"aux0_plan": control.CONTROL["plan"], "support_plan": SUPPORT["plan"],
              "support_result": SUPPORT["result"], "support_terminal": SUPPORT["terminal"],
              "feature_archive": native["feature_archive"], "train_truth": native["price_fact_target_arrays"],
              "joint_train_truth": native["target_arrays"]}
    parents = [*refs, *control.CONTROL.values(), RUNTIME_REFERENCE,
               *[native[k] for k in ("initial_plan", "initial_result", "initial_terminal", "target_certificate",
                                     "task_contract", "fit_statistics", "price_fact_target_certificate",
                                     "price_fact_task_contract", "price_fact_fit_statistics", "feature_snapshot",
                                     "normalization", "input_binding")]]
    if stage == WARM or stage.scientific:
        initial = host.read(native["initial_result"])
        need(initial["readout"]["prediction"]["arrays"] == native["initial_prediction"], "EXACT_ORIGINAL_FACTORY_PREDICTION")
        inputs["initial_prediction"] = native["initial_prediction"]
    else:
        lane = host.read(host.file_ref(host.POLICY), host.POLICY)[WARM.key]
        need(lane["state"] == "COMPLETE_CONSUMED" and lane["terminal"] == stage.context.previous_terminal
             and lane["remaining_invocations"] == 0 and lane["execution_authorized"] is False
             and lane["training_authorized"] is False, "EXACT_COMPLETED_OWN_WARM")
        warm_result, members, warm_refs = archived.source_receipts(WARM.name, lane["terminal"], lane["FINAL_backup"])
        terminal = host.read(lane["terminal"])
        need(terminal["plan"] == lane["plan"] and warm_result["role"] == "warm"
             and warm_result["optimizer_updates"] == WARM.updates, "EXACT_WARM_RESULT_WORK")
        checkpoints = warm_result["measured"]["checkpoints"]
        first, reference = (checkpoints[label] for label in ("CURSOR001", "REFERENCE_CURSOR004"))
        for label, item, cursor in (("CURSOR001", first, 1), ("REFERENCE_CURSOR004", reference, len(BATCHES))):
            receipt = host.read(item["receipt"], WARM.root / (label + "_RECEIPT.json"))
            need(item["checkpoint"]["path"] == str(WARM.root / (label + ".pt"))
                 and receipt["checkpoint"] == item["checkpoint"] and receipt["plan"] == terminal["plan"]
                 and receipt["cursor"] == cursor and receipt["selected_canonical_batches"] == list(BATCHES)
                 and set(receipt["proof"]) == capture.frozen.FULL10, "EXACT_ARCHIVED_WARM_FULL10")
            centered_june.members_include(members, item["checkpoint"], item["receipt"])
        inputs.update(warm_plan=terminal["plan"], warm_result=terminal["result"],
                      warm_terminal=lane["terminal"], warm_checkpoint=first["checkpoint"])
        parents.extend([*warm_refs, first["receipt"], reference["receipt"]])
    if stage.scientific:
        from gx1.audit import native_m5_price_fact_whole_h1_scientific_scores_v1 as scores

        cold, _, cold_refs = archived.source_receipts(COLD_NAME, stage.context.previous_terminal, SCI_COLD_FINAL)
        cold_term = host.read(stage.context.previous_terminal)
        need(cold_term["result"] == SCI_COLD_RESULT and cold["optimizer_updates"] == 3 and cold["test_data_used"] is False
             and cold["measured"]["method"] == METHOD
             and cold["measured"]["cold_parity"] == {
                 "fresh_process": True, "full10_bitexact": True, "outside_bitexact": True, "step_history_exact": True,
             }, "EXACT_WHOLE_H1_COLD_GRADIENT_AND_REPLAY_EVIDENCE")
        score_inputs, score_parents = scores.input_bindings()
        need(not set(score_inputs).intersection(inputs), "DISJOINT_TRAIN_SCORE_INPUT_ROLES")
        inputs.update(score_inputs)
        parents.extend([*cold_refs, *score_parents])
    if stage == SCI002:
        parents.extend((boot.WHOLE_H1_SCI_RECOVERY_STOP, boot.WHOLE_H1_SCI_RECOVERY_FINAL,
                        boot.WHOLE_H1_SCI_RECOVERY_CLAIM))
    unique = {ref["path"]: ref for ref in parents}
    need(all(unique[ref["path"]] == ref for ref in parents), "EXACT_PARENT_HASHES")
    return inputs, list(unique.values())


def qualification(stage):
    binding = host.file_ref(stage.qualification)
    qualified = host.read(binding, stage.qualification)
    host.head_clear(qualified["source_commit"])
    need(qualified["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and qualified["real_models_or_data_loaded"] is False
         and qualified["cases_passed"] > 0 and qualified["route_tests_passed"] is True
         and qualified["sources"] == source_refs(stage), "EXACT_SOURCE_AND_PROTECTED_ROUTE_QUALIFICATION")
    return binding, qualified


def _method(stage):
    if stage.five_side_year:
        from gx1.audit import native_m5_five_side_year_work_v1 as year

        return year.RECOVERY_METHOD if stage.five_side_year_recovery else year.METHOD
    if stage.five_side_replay:
        from gx1.audit import native_m5_five_side_replay_work_v1 as replay

        return replay.METHOD
    if stage.five_side_scout:
        from gx1.audit import native_m5_five_side_pair_work_v1 as five

        return five.METHOD
    if stage.conflict_scout:
        from gx1.audit import native_m5_whole_h1_conflict_pair_work_v1 as pair

        return pair.METHOD
    return METHOD


def _scope(stage):
    if stage.five_side_year_recovery:
        return {"year_arm": "repeat", "TRAIN_only": True, "optimizer_updates": SCI_VISITS,
                "frozen_TRAIN_scoring_rows": 70922, "restored_logical_cursor": 1477,
                "logical_total_optimizer_updates": YEAR_SCI_VISITS,
                "certified_side_supervision": ["M5", "M15", "H1", "H4", "D1"]}
    if stage.five_side_year:
        return {"year_arm": stage.year_arm, "TRAIN_only": True, "optimizer_updates": YEAR_SCI_VISITS,
                "frozen_TRAIN_scoring_rows": 70922, "prefix_price_optimizer_updates": 1477,
                "certified_side_supervision": ["M5", "M15", "H1", "H4", "D1"]}
    if stage.five_side_replay:
        from gx1.audit import native_m5_five_side_pair_work_v1 as five

        return {"original_checkpoint_cursor": five.pair.STOP, "replay_logical_stop_cursor": 768,
                "repeated_canonical_fit_batches": [five.pair.START, five.pair.STOP],
                "optimizer_updates": stage.updates, "TRAIN_score_UTC_issue_months": list(five.pair.SCORE_MONTHS),
                "certified_side_supervision": list(five.TIMEFRAMES), "new_TRAIN_rows": 0,
                "reuses_native_fit_and_Q1_baselines": True, "TRAIN_only": True}
    if stage.five_side_scout:
        from gx1.audit import native_m5_five_side_pair_work_v1 as five

        return {"original_checkpoint_cursor": five.pair.START, "baseline_borrowed_cursor": five.pair.STOP,
                "optimizer_updates": stage.updates, "TRAIN_score_UTC_issue_months": list(five.pair.SCORE_MONTHS),
                "certified_side_supervision": list(five.TIMEFRAMES), "reuses_native_Q1_predictions": True,
                "TRAIN_only": True}
    if stage.conflict_scout:
        from gx1.audit import native_m5_whole_h1_conflict_pair_work_v1 as pair

        return {"original_checkpoint_cursor": pair.START, "baseline_borrowed_cursor": pair.STOP,
                "optimizer_updates": stage.updates, "TRAIN_score_UTC_issue_months": list(pair.SCORE_MONTHS),
                "TRAIN_only": True}
    if stage.year_scientific:
        return {"year_arm": stage.year_arm, "TRAIN_only": True,
                "optimizer_updates": YEAR_SCI_VISITS, "frozen_TRAIN_scoring_rows": SCI_ROWS}
    if stage.year_boundary:
        return {"warm_batch_order": list(YEAR_VISITS), "replay_batch_order": list(YEAR_VISITS[-1:]),
                "optimizer_updates": stage.updates, "TRAIN_only": True}
    if stage.scientific:
        return {"TRAIN_only": True, "chronological_train_passes": 1, "TRAIN_rows": SCI_ROWS,
                "batch_rows": 96, "tail_rows": 22, "optimizer_updates": SCI_VISITS, "H1_optimizer_updates": SCI_H1_UPDATES,
                "frozen_TRAIN_scoring_rows": SCI_ROWS, "strict_prefix_restore_cursor": 256}
    return {"warm_batch_order": list(BATCHES), "replay_batch_order": list(BATCHES[1:]),
            "optimizer_updates": stage.updates, "TRAIN_only": True}


def _execution(stage):
    limits = stage.limits
    return {"class": "trainer", "memory": "20G", "swap": "512M", "guard_limits": limits,
            "outer_seconds": limits["MAX_WALL_SECONDS"], "internal_seconds": limits["MODEL_MAX_WALL_SECONDS"]}


def _recovery_profile(stage, runtime):
    path = stage.sidecar("_160W_PROFILE.json")
    ref = host.file_ref(path)
    proof = host.read(ref, path)
    need(proof["schema_version"] == "gx1_whole_h1_recovery_160w_profile_v1"
         and proof["status"] == "PASS_SCOPED_LIVE_160W_BASELINE_ON_DISK_RESTORED"
         and proof["configured_power_limit_w"] == stage.limits["GPU_MAX_POWER_LIMIT_W"]
         and proof["original_disk_configuration_restored"] is True
         and proof["physical_windows_boot_id"] == runtime["physical_windows_boot_id"]
         and proof["gpu_uuid"] == runtime["gpu"]["uuid"], "EXACT_RECOVERY_HARDWARE_PROFILE")
    return ref


def _year_profile(stage, runtime):
    path = stage.sidecar("_160W_PROFILE.json")
    binding = host.file_ref(path)
    proof = host.read(binding, path)
    need(proof["schema_version"] == "gx1_whole_h1_year_boundary_160w_profile_v1"
         and proof["status"] == "PASS_SCOPED_LIVE_160W_BASELINE_ON_DISK_RESTORED"
         and proof["plan_name"] == stage.name
         and proof["configured_power_limit_w"] == stage.limits["GPU_MAX_POWER_LIMIT_W"]
         and proof["original_disk_configuration_restored"] is True
         and proof["physical_windows_boot_id"] == runtime["physical_windows_boot_id"]
         and proof["gpu_uuid"] == runtime["gpu"]["uuid"], "EXACT_YEAR_HARDWARE_PROFILE")
    return binding


def build_plan(stage):
    from gx1.audit import native_m5_price_fact_whole_h1_mechanics_work_v1 as worker

    qualification_ref, qualified = qualification(stage)
    context = stage.context
    commit = qualified["source_commit"]
    post_ref = host.file_ref(context.post_path)
    post = boot.require_current_boot(post_ref, source_commit=commit, source_qualification=qualification_ref, context=context)
    runtime_ref = host.file_ref(stage.runtime)
    runtime = host.read(runtime_ref, stage.runtime)
    core.future_cuda_require_runtime(runtime)
    prior = host.read(RUNTIME_REFERENCE)["metadata"]["runtime"]
    need(context.name == stage.name and context.policy_key == stage.key
         and runtime["source_commit"] == commit
         and all(runtime[key] == post["after"][key] for key in ("physical_windows_boot_id", "wsl_boot_id"))
         and runtime["physical_windows_boot_id"] > post["before"]["physical_windows_boot_id"]
         and all(runtime[key] == prior[key] for key in ("gpu", "library_versions")), "EXACT_NEW_PHYSICAL_BOOT_RUNTIME")
    inputs, parents = inputs_for(stage)
    need(worker.METHOD == METHOD, "EXACT_WHOLE_H1_WORKER")
    if stage.bounded_continuation:
        pass  # inputs_for already authenticated the original scientific binding.
    elif stage.scientific and not stage.year_scientific:
        from gx1.audit import native_m5_price_fact_whole_h1_train_work_v1 as train

        train.prepare(inputs)
    elif not (stage.year_boundary or stage.year_scientific):
        worker.prepare(inputs, role=stage.role)
    recovery = {}
    if stage.year_boundary or stage.year_scientific:
        profile = _year_profile(stage, runtime)
        parents.append(profile)
        recovery["hardware_profile"] = profile
    elif stage == SCI002:
        profile = _recovery_profile(stage, runtime)
        parents.append(profile)
        recovery["hardware_profile"] = profile
    sources = qualified["sources"]
    return {**recovery, "schema_version": SCHEMA, "name": stage.name, "role": stage.role, "source_commit": commit,
            "source_qualification": qualification_ref, "sources": sources,
            "source_owners": {str(Path(ref["path"]).relative_to(host.REPO)): ref["sha256"] for ref in sources},
            "reboot": post_ref, "runtime_proof": runtime_ref, "metadata": {"runtime": runtime},
            "previous_terminal": context.previous_terminal, "parents": parents, "inputs": inputs,
            "output_root": str(stage.root), "output_names": stage.outputs, "routing": _method(stage),
            "model_function": "native_m5_price_fact_full_day", "training_objective": {"auxiliary_loss_weight": 0.0},
            "scope": _scope(stage), "execution": _execution(stage), "maximum_invocations": 1,
            "scientific_fit_authorized": stage.scientific, "TEST_authorized": False}


def _launch_stage(path, digest):
    plan = host.read(archived.ref(path, digest))
    stage = STAGES.get(plan["name"])
    need(stage is not None and plan["role"] == stage.role and Path(path) == stage.plan
         and plan["output_root"] == str(stage.root)
         and plan["schema_version"] == SCHEMA and plan["routing"] == _method(stage) and plan["scope"] == _scope(stage)
         and plan["output_names"] == stage.outputs and plan["execution"] == _execution(stage)
         and type(plan["maximum_invocations"]) is int and plan["maximum_invocations"] == 1
         and plan["scientific_fit_authorized"] is stage.scientific and plan["TEST_authorized"] is False,
         "EXACT_SIGNED_LAUNCHER_PLAN")
    return stage


def launch_facts(path, digest):
    """Route only the exact immutable whole-H1 plans through the signed cap."""
    stage = _launch_stage(path, digest)
    return stage.role, stage.limits["MAX_WALL_SECONDS"], stage.limits["MODEL_MAX_WALL_SECONDS"]


def policy_binding(stage, policy, plan, binding, *, active):
    if not stage.scientific:
        return established.policy_binding(stage, policy, plan, binding, active=active)
    current = policy["current_work"]
    work = current["direction_low_adverse_work"]
    lane = work[stage.key]
    enabled = {"training_enabled"} if stage.bounded_continuation else {"training_enabled", "full_epoch_training_allowed"}
    need(lane == policy[stage.key] and lane["plan"] == binding
         and lane["state"] == ("ACTIVE" if active else "PREPARED")
         and all(lane[key] is active for key in ("training_authorized", "execution_authorized",
                                                "research_fit_authorized", "scientific_fit_authorized"))
         and lane["TEST_authorized"] is work["TEST_authorized"] is False and lane["relaunch_allowed"] is False
         and type(lane["remaining_invocations"]) is int and lane["remaining_invocations"] == 1
         and all(policy[flag] is (active if flag in enabled else False)
                 for flag in host.FLAGS)
         and policy["tf32_allowed"] is False and current["latest_terminal"] == plan["previous_terminal"]
         and plan["scope"] == _scope(stage), "EXACT_SCIENTIFIC_TRAIN_ONLY_POLICY")
    need(all(node["prepared_plan"] == (None if active else binding)
             and node["active_plan"] == (binding if active else None)
             and node["active_stage"] == (stage.key if active else None) for node in (current, work)), "EXACT_STAGE_OWNERS")
    if stage == SCI002:
        prior = work[SCI.key]
        need(prior == policy[SCI.key] and prior["state"] == "FAILED_CONSUMED"
             and type(prior["remaining_invocations"]) is int and prior["remaining_invocations"] == 0
             and prior["guard_stop"] == boot.WHOLE_H1_SCI_RECOVERY_STOP
             and prior["failed_FINAL_receipt"] == boot.WHOLE_H1_SCI_RECOVERY_FINAL
             and prior["claim"] == boot.WHOLE_H1_SCI_RECOVERY_CLAIM
             and prior["terminal"] is prior["result"] is None and prior["checkpoint_count"] == 0
             and all(prior[key] is False for key in ("training_authorized", "execution_authorized",
                                                     "research_fit_authorized", "scientific_fit_authorized",
                                                     "relaunch_allowed", "TEST_authorized")), "EXACT_CONSUMED_SCI001")
    return lane


def execution_proof(stage, binding, preflight):
    expected = {PREFIX: "true", PREFIX + "_ROLE": stage.role, PREFIX + "_PLAN_JSON": str(stage.plan),
                PREFIX + "_PLAN_SHA256": binding["sha256"], "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
                "GX1_POWER_BENCHMARK_SCOPE_JSON": "", "GX1_POWER_BENCHMARK_SCOPE_SHA256": ""}
    expected.update({"GX1_TRAINER_" + key: str(value) for key, value in stage.limits.items()})
    args = ["--plan-json", str(stage.plan), "--plan-sha256", binding["sha256"]]
    if preflight:
        args.append("--preflight")
    need(sys.dont_write_bytecode and Path(sys.executable).absolute() == host.REPO / ".venv/bin/python"
         and Path(sys.argv[0]).resolve() == Path(__file__).resolve() and sys.argv[1:] == args
         and all(os.environ.get(key) == value for key, value in expected.items())
         and all(key in expected or value in ("", "false") for key, value in os.environ.items() if key.startswith("GX1_NATIVE_"))
         and not FIREWALL["denied_attempts"], "EXACT_GUARDED_TRAIN_EXECUTABLE")
    return guards.require_guarded_cuda_trainer_execution()


def _require_measurement(stage, measured):
    if stage.five_side_year_recovery:
        from gx1.audit import native_m5_five_side_year_work_v1 as year

        counts = measured["counts"]
        resume, _ = boot.five_side_year_recovery_refs()
        need(measured["year_arm"] == "repeat" and measured["method"] == year.METHOD
             and measured["recovery_method"] == year.RECOVERY_METHOD and measured["resume"] == resume
             and measured["start_cursor"] == 1477 and measured["new_fit_rows"] == SCI_ROWS
             and measured["new_price_optimizer_steps"] == SCI_VISITS
             and measured["price_optimizer_steps"] == YEAR_SCI_VISITS
             and measured["prefix_forecast_bitexact"] is measured["strict_prefix_restore_verified"]
             is measured["strict_final_restore_verified"] is True
             and measured["TRAIN_only"] is True and measured["test_data_used"] is False
             and set(measured["scores"]) == {"prefix_2025", "final_2025"}
             and measured["side_optimizer_steps"] == {"M5": 5171, "M15": 5171, "H1": 5150, "H4": 4762, "D1": 3890}
             and counts["optimizer_updates"] == counts["backward_calls"] == counts["logical_batches_consumed"] == SCI_VISITS
             and counts["NN_forwards"] == counts["provider_packet_gathers"] == 5172
             and counts["forward_rows"] == 496394 and counts["score_calls"] == 2
             and counts["checkpoint_writes"] == counts["checkpoint_readbacks"] == 1
             and counts["checkpoint_loads"] == counts["model_restores"] == 2,
             "EXACT_FIVE_SIDE_YEAR_RECOVERY_BUDGET")
        return counts
    if stage.five_side_year:
        counts = measured["counts"]
        side_steps = ({"M5": 5171, "M15": 5171, "H1": 5154, "H4": 4757, "D1": 3806} if stage.year_arm == "earlier"
                      else {"M5": 5171, "M15": 5171, "H1": 5150, "H4": 4762, "D1": 3890})
        need(measured["year_arm"] == stage.year_arm and measured["method"] == _method(stage)
             and measured["price_optimizer_steps"] == YEAR_SCI_VISITS
             and measured["strict_prefix_restore_verified"] is measured["strict_final_restore_verified"] is True
             and measured["TRAIN_only"] is True and measured["test_data_used"] is False
             and set(measured["scores"]) == {"prefix_2025", "final_2025"}
             and measured["side_optimizer_steps"] == side_steps
             and counts["optimizer_updates"] == counts["backward_calls"] == counts["logical_batches_consumed"] == stage.updates
             and counts["NN_forwards"] == counts["provider_packet_gathers"] == 6649
             and counts["forward_rows"] == 638119 and counts["score_calls"] == 2
             and counts["checkpoint_writes"] == counts["checkpoint_readbacks"] == counts["model_restores"] == 2,
             "EXACT_FIVE_SIDE_YEAR_NATIVE_BUDGET")
        return counts
    if stage.five_side_replay:
        from gx1.audit import native_m5_five_side_pair_work_v1 as five

        counts = measured["counts"]
        need(measured["method"] == _method(stage) and measured["replay_cursor"] == [512, 768]
             and measured["fit_batches"] == [five.pair.START, five.pair.STOP]
             and measured["fit_issue_rows"] == 24576 and measured["score_issue_rows"] == 17627
             and measured["score_months"] == list(five.pair.SCORE_MONTHS)
             and set(measured["scores"]) == {"fit", "score"}
             and measured["TRAIN_only"] is True and measured["test_data_used"] is False and measured["DEV_rows"] == 0
             and measured["strict_candidate_restore_verified"] is measured["strict_parent_restore_verified"] is True
             and measured["extra_head_optimizer_updates"] == {"M5": 256, "M15": 256, "H4": 236, "D1": 185}
             and counts["optimizer_updates"] == counts["backward_calls"] == counts["logical_batches_consumed"] == stage.updates
             and counts["model_constructions"] == counts["optimizer_constructions"] == counts["checkpoint_writes"] == 1
             and counts["checkpoint_loads"] == counts["model_restores"] == counts["score_calls"] == 2
             and counts["NN_forwards"] == 696 and counts["forward_rows"] == 66779 and counts["autograd_grad_calls"] == 0,
             "EXACT_FIVE_SIDE_REPLAY_NATIVE_BUDGET")
        return counts
    if stage.five_side_scout:
        from gx1.audit import native_m5_five_side_pair_work_v1 as five

        counts = measured["counts"]
        need(measured["method"] == five.METHOD and measured["fit_batches"] == [five.pair.START, five.pair.STOP]
             and measured["fit_issue_rows"] == 24576 and measured["score_issue_rows"] == 17627
             and measured["score_months"] == list(five.pair.SCORE_MONTHS)
             and set(measured["scores"]) == {"fit", "score"}
             and measured["TRAIN_only"] is True and measured["test_data_used"] is False and measured["DEV_rows"] == 0
             and measured["strict_candidate_restore_verified"] is True
             and measured["extra_head_optimizer_updates"] == {"M5": 256, "M15": 256, "H4": 236, "D1": 185}
             and counts["optimizer_updates"] == counts["backward_calls"] == counts["logical_batches_consumed"] == stage.updates
             and counts["model_constructions"] == counts["optimizer_constructions"] == counts["checkpoint_writes"] == 1
             and counts["checkpoint_loads"] == counts["model_restores"] == counts["score_calls"] == 3
             and counts["NN_forwards"] == 952 and counts["forward_rows"] == 91355 and counts["autograd_grad_calls"] == 8,
             "EXACT_FIVE_SIDE_SCOUT_NATIVE_BUDGET")
        return counts
    if stage.conflict_scout:
        from gx1.audit import native_m5_whole_h1_conflict_pair_work_v1 as pair

        counts = measured["counts"]
        need(measured["method"] == pair.METHOD and measured["fit_batches"] == [pair.START, pair.STOP]
             and measured["score_months"] == list(pair.SCORE_MONTHS)
             and measured["score_distinct_H1_bars"] == pair.SCORE_DISTINCT_BARS
             and set(measured["scores"]) == {"baseline", "projected"}
             and measured["TRAIN_only"] is True and measured["test_data_used"] is False
             and measured["DEV_rows"] == 0 and measured["strict_candidate_restore_verified"] is True
             and counts["optimizer_updates"] == counts["backward_calls"] == counts["logical_batches_consumed"] == stage.updates
             and counts["model_constructions"] == counts["optimizer_constructions"] == counts["checkpoint_writes"] == 1
             and counts["model_restores"] == counts["checkpoint_loads"] == 3 and counts["score_calls"] == 2,
             "EXACT_CONFLICT_SCOUT_NATIVE_BUDGET")
        return counts
    if stage.year_scientific:
        from gx1.audit import native_m5_whole_h1_year_scientific_work_v1 as year

        counts = measured["counts"]
        earlier = stage.year_arm == "earlier"
        expected = {"model_fits": 1, "model_constructions": 1, "optimizer_constructions": 1,
                    "NN_forwards": 8865, "provider_packet_gathers": 8865, "forward_rows": 850825,
                    "backward_calls": YEAR_SCI_VISITS, "optimizer_updates": YEAR_SCI_VISITS,
                    "context_loads": 2 if earlier else 1, "feature_archive_decodes": 2 if earlier else 1,
                    "feature_arrays_decoded": 54 if earlier else 27, "score_calls": 1,
                    "checkpoint_loads": 1, "model_restores": 1, "initial_prediction_archive_decodes": 0,
                    "checkpoint_writes": len(year.CAPSULES), "checkpoint_readbacks": len(year.CAPSULES)}
        need(all(counts[key] == count for key, count in expected.items())
             and measured["price_optimizer_steps"] == YEAR_SCI_VISITS
             and measured["h1_optimizer_steps"] == year.ARMS[stage.year_arm][1]
             and measured["year_arm"] == stage.year_arm and measured["method"] == METHOD
             and measured["strict_prefix_restore_verified"] is True
             and measured["strict_prefix_restore"]["cursor"] == 256
             and set(measured["checkpoints"]) == set(year.CAPSULES)
             and measured["TRAIN_only"] is True and measured["test_data_used"] is False,
             "EXACT_YEAR_SCIENTIFIC_NATIVE_BUDGET")
        return counts
    if stage.year_boundary:
        warm = stage == YEAR_WARM
        counts = measured["counts"]
        need(measured["role"] == stage.role and measured["method"] == METHOD
             and measured["fit_calls"] == 0 and measured["test_data_used"] is False
             and [step["canonical_batch"] for step in measured["steps"]] == list(YEAR_VISITS)
             and [step["rows"] for step in measured["steps"]] == [96, 29, 96]
             and [step["h1_optimizer_step"] for step in measured["steps"]] == [1, 2, 3]
             and counts["NN_forwards"] == counts["backward_calls"] == counts["optimizer_updates"] == stage.updates
             and counts["provider_packet_gathers"] == stage.updates and counts["forward_rows"] == (221 if warm else 96)
             and counts["context_loads"] == counts["feature_archive_decodes"] == (2 if warm else 1)
             and counts["feature_arrays_decoded"] == (54 if warm else 27)
             and counts["initial_prediction_archive_decodes"] == counts["initial_prediction_arrays_decoded"] == 0
             and counts["autograd_grad_calls"] == 2 * stage.updates
             and counts["model_constructions"] == counts["optimizer_constructions"] == 1
             and counts["checkpoint_loads"] == counts["model_restores"] == int(not warm)
             and counts["checkpoint_writes"] == counts["checkpoint_readbacks"]
             == counts["checkpoint_prepublication_roundtrips"] == (2 if warm else 1)
             and tuple(measured["checkpoints"]) == YEAR_CAPSULES[stage.role]
             and measured["cold_parity"] == (None if warm else {
                 "fresh_process": True, "full10_bitexact": True, "outside_bitexact": True,
                 "step_history_exact": True, "restore_cursor": 2, "replay_cursor": 3,
             }), "EXACT_YEAR_BOUNDARY_NATIVE_BUDGET")
        return counts
    if stage.scientific:
        counts = measured["counts"]
        expected = {"NN_forwards": 2 * SCI_VISITS, "forward_rows": 2 * SCI_ROWS, "backward_calls": SCI_VISITS,
                    "optimizer_updates": SCI_VISITS, "model_constructions": 1, "optimizer_constructions": 1,
                    "checkpoint_loads": 1, "model_restores": 1}
        need(all(counts[key] == value for key, value in expected.items())
             and measured["price_optimizer_steps"] == SCI_VISITS and measured["h1_optimizer_steps"] == SCI_H1_UPDATES
             and measured["strict_prefix_restore_verified"] is True and measured["strict_prefix_restore"]["cursor"] == 256
             and set(measured["checkpoints"]) == {*SCI_CURSOR_NAMES, SCI_FINAL}
             and measured["TRAIN_only"] is True and measured["test_data_used"] is False,
             "EXACT_FULL_TRAIN_AND_FROZEN_SCORING_BUDGET")
        return counts
    warm = stage == WARM
    counts, steps = measured["counts"], measured["steps"]
    expected = {"NN_forwards": 5 if warm else 3, "forward_rows": 406 if warm else 214,
                "autograd_grad_calls": 7 if warm else 5, "backward_calls": stage.updates,
                "optimizer_updates": stage.updates, "model_constructions": 1, "optimizer_constructions": 1,
                "checkpoint_loads": int(not warm), "model_restores": int(not warm)}
    need(measured["role"] == stage.role and measured["method"] == METHOD
         and measured["fit_calls"] == 0 and measured["test_data_used"] is False
         and tuple(row["canonical_batch"] for row in steps) == BATCHES
         and all(row["optimizer_update_applied"] is True for row in steps)
         and all(counts[key] == value for key, value in expected.items())
         and measured["initial_prediction_accessed"] is warm and measured["initial_forward"]["exact_logits"] is True,
         "EXACT_BOUNDED_STEP_AND_FACTORY_BUDGET")
    support = host.read(SUPPORT["result"])["whole_h1_support"]
    h1_updates = 0
    for logical, (step, witness) in enumerate(zip(steps, _support_witnesses(support), strict=True)):
        h1_updates += int(step["canonical_batch"] != 228)
        need(step["logical_index"] == logical
             and step["price_optimizer_step"] == logical + 1 and step["h1_optimizer_step"] == h1_updates
             and step["h1_support"] == {name: row["rows"] for name, row in witness["support"].items()}
             and step["rows"] == witness["train_offset_stop_exclusive"] - witness["train_offset_start"]
             and all(step[key + "_sha256"] == witness[key + "_sha256"] for key in ("issue_ns", "source_rows"))
             and step["h1_state_preserved_without_support"] is (True if step["canonical_batch"] == 228 else None),
             "EXACT_ARCHIVED_STEP_MASK_AND_ZERO_SUPPORT_H1_STATE")
    parity = {"fresh_process": True, "full10_bitexact": True, "outside_bitexact": True, "step_history_exact": True}
    need(measured["cold_parity"] == (None if warm else parity), "EXACT_SEPARATE_PROCESS_FULL10_PARITY")
    return counts


def run(stage, binding, preflight):
    from gx1.audit import native_m5_price_fact_whole_h1_mechanics_work_v1 as worker

    cap = execution_proof(stage, binding, preflight)
    monitor = capture.monitor_path(os.environ["GX1_TRAINER_GUARD_LOG_PATH"], stage)
    plan = host.read(binding, stage.plan)
    guard = capture.frozen._price_fact_dev_payload_guard(plan)
    need(plan == build_plan(stage) and not stage.root.exists() and not stage.root.is_symlink(), "EXACT_FRESH_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    lane = policy_binding(stage, host.read(policy_ref), plan, binding, active=not preflight)
    ARCHIVE.archive_verified(lane["SOURCE_backup"], binding, "SOURCE", name=stage.name)
    live = core.collect_future_cuda_runtime_metadata()
    core.future_cuda_runtime_matches(plan["metadata"]["runtime"], live)
    power_scope = {"plan_value": plan, "live_runtime": live}
    if stage.year_scientific:
        power_proof = guards.require_whole_h1_year_scientific_power_proof
    elif stage.year_boundary:
        power_proof = guards.require_whole_h1_year_boundary_power_proof
    elif stage == SCI002:
        power_proof = guards.require_whole_h1_scientific_recovery_power_proof
    else:
        power_proof = guards._native_ta_accuracy_bias_evaluation_power_proof
    before = power_proof(power_scope)
    cap = {**cap, "guard_log_path": str(monitor), "power_proof_before": before}
    need(not guard["physical_payload_opens"] and not guard["denied_attempts"] and not FIREWALL["denied_attempts"],
         "NO_PAYLOAD_PREFLIGHT")
    if preflight:
        return host.publish(stage.preflight, {"status": PREFLIGHT_PASS, "plan": binding, "execution": cap})
    pref = host.read(lane["preflight"], stage.preflight)
    preflight_power = pref["execution"]["power_proof_before"]
    need(pref["status"] == PREFLIGHT_PASS and pref["plan"] == binding
         and preflight_power["exact_power_verified_before_NN"] is True
         and preflight_power["target_power_limit_w"] == stage.limits["GPU_MAX_POWER_LIMIT_W"]
         and preflight_power["gpu_uuid"] == live["gpu"]["uuid"], "EXACT_SIGNED_PREFLIGHT")
    stage.root.mkdir()
    claim = host.publish(stage.root / "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": cap,
                                                      "remaining_invocations": 0, "observed_utc": host.stamp()})
    terminal = {"plan": binding, "claim": claim, "remaining_invocations": 0, "relaunch_allowed": False,
                "test_data_used": False}
    start = time.monotonic()

    def deadline(_signum, _frame):
        raise TimeoutError("WHOLE_H1_MECHANICS_DEADLINE")

    handler = signal.signal(signal.SIGALRM, deadline)
    signal.alarm(stage.limits["MODEL_MAX_WALL_SECONDS"])
    try:
        guard["enabled"] = True
        arguments = {"runtime": live, "binding": binding, "root": stage.root, "source_owners": plan["source_owners"]}
        if stage.five_side_year:
            from gx1.audit import native_m5_five_side_year_work_v1 as year

            if stage.five_side_year_recovery:
                resume, _ = boot.five_side_year_recovery_refs()
                measured = year.resume_repeat(plan["inputs"], resume=resume, **arguments)
            else:
                measured = year.run(plan["inputs"], arm=stage.year_arm, **arguments)
        elif stage.five_side_replay:
            from gx1.audit import native_m5_five_side_replay_work_v1 as replay

            measured = replay.run(plan["inputs"], **arguments)
        elif stage.five_side_scout:
            from gx1.audit import native_m5_five_side_pair_work_v1 as five

            measured = five.run(plan["inputs"], **arguments)
        elif stage.conflict_scout:
            from gx1.audit import native_m5_whole_h1_conflict_pair_work_v1 as pair

            measured = pair.run(plan["inputs"], **arguments)
        elif stage.year_scientific:
            from gx1.audit import native_m5_whole_h1_year_contrast_packets_v1 as packets
            from gx1.audit import native_m5_whole_h1_year_scientific_work_v1 as year

            full_inputs, _ = packets.bindings()
            measured = year.run(full_inputs, arm=stage.year_arm, support_ref=SUPPORT["result"], **arguments)
        elif stage.year_boundary:
            from gx1.audit import native_m5_whole_h1_year_boundary_work_v1 as year
            from gx1.audit import native_m5_whole_h1_year_contrast_packets_v1 as packets

            full_inputs, _ = packets.bindings()
            warm = _year_warm_capsules(plan["inputs"]) if stage == YEAR_COLD else None
            measured = year.run(full_inputs, visit_schedule=packets.VISITS, support_ref=SUPPORT["result"],
                                warm=warm, **arguments)
        elif stage.scientific:
            from gx1.audit import native_m5_price_fact_whole_h1_train_work_v1 as train

            measured = train.run(plan["inputs"], **arguments)
        else:
            measured = worker.run(plan["inputs"], role=stage.role, **arguments)
        counts = _require_measurement(stage, measured)
        guard["enabled"] = False
        expected = {ref["path"] for ref in plan["inputs"].values() if Path(ref["path"]).suffix in {".npz", ".pt"}}
        expected.update(str(stage.root / name) for name in stage.outputs if Path(name).suffix in {".npz", ".pt"})
        need(set(guard["physical_payload_opens"]) == expected and not guard["denied_attempts"]
             and not FIREWALL["denied_attempts"] and {path.name for path in stage.root.iterdir()}
             == set(stage.outputs) - {"RESULT.json", "TERMINAL.json"}, "EXACT_PAYLOAD_AND_OUTPUT_BOUNDARY")
        after = power_proof(power_scope)
        need(host.file_ref(host.POLICY) == policy_ref and host.file_ref(stage.plan) == binding
             and plan == build_plan(stage), "EXACT_RUNTIME_AND_SOURCE_BOOKENDS")
        result = host.publish(stage.root / "RESULT.json", {
            "plan": binding, "claim": claim, "role": stage.role, "measured": measured, "runtime": live,
            "optimizer_updates": counts["optimizer_updates"], "payload_guard": guard, "power_proof_before": before,
            "power_proof_after": after, "test_data_used": False, "job_seconds": time.monotonic() - start,
        })
    except BaseException as error:
        guard["enabled"] = False
        host.publish(stage.root / "TERMINAL.json", {
            **terminal, "exit_code": 1, "status": "FAILED_CONSUMED", "result": None,
            "error_type": type(error).__name__, "error": str(error), "payload_guard": guard,
        })
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(stage.root / "TERMINAL.json", {
        **terminal, "exit_code": 0, "status": "COMPLETE", "result": result, "source_unchanged": True,
    })


def archive_phase(stage, label):
    host.capped()
    need(label in ("SOURCE", "FINAL"), "EXACT_ARCHIVE_PHASE")
    binding = host.file_ref(stage.plan)
    plan = host.read(binding, stage.plan)
    need(plan == build_plan(stage), "EXACT_ARCHIVE_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    lane = policy_binding(stage, host.read(policy_ref), plan, binding, active=label == "FINAL")
    boot_paths = set()
    if label == "SOURCE":
        boot_refs = boot.boot_archive_refs(plan["reboot"], context=stage.context)
        boot_paths = {Path(ref["path"]) for ref in boot_refs}
        refs = [binding, plan["source_qualification"], plan["runtime_proof"], *plan["sources"], *plan["parents"], *boot_refs]
    else:
        term_ref = host.file_ref(stage.root / "TERMINAL.json")
        term = host.read(term_ref)
        claim = host.read(term["claim"])
        need(term["plan"] == claim["plan"] == binding and claim["policy"] == policy_ref
             and term["status"] in ("COMPLETE", "FAILED_CONSUMED") and term["test_data_used"] is False,
             "EXACT_TERMINAL_ARCHIVE")
        monitor = capture.monitor_path(claim["execution"]["guard_log_path"], stage)
        capture.guarded.monitor_exit(monitor, term["status"] == "COMPLETE")
        refs = [binding, term_ref, term["claim"], policy_ref, lane["preflight"], lane["SOURCE_backup"],
                host.file_ref(stage.log), host.file_ref(monitor)]
        complete = term["status"] == "COMPLETE"
        if complete:
            refs.append(term["result"])
        capsules = {}
        for name in stage.outputs:
            path = stage.root / name
            if name not in PUBLIC_OUTPUTS and (complete or path.exists() or path.is_symlink()):
                capsules[name] = host.file_ref(path)
        origin = plan["inputs"]["warm_plan"] if stage in (COLD, YEAR_COLD) else binding
        for name, ref in capsules.items():
            if name.endswith("_RECEIPT.json"):
                receipt = host.read(ref, stage.root / name)
                checkpoint_name = name.removesuffix("_RECEIPT.json") + ".pt"
                checkpoint = receipt["checkpoint"]
                need(receipt["plan"] == origin and checkpoint["path"] == str(stage.root / checkpoint_name)
                     and (checkpoint_name not in capsules or capsules[checkpoint_name] == checkpoint),
                     "EXACT_PUBLISHED_CAPSULE_RECEIPT")
        refs.extend(capsules.values())
    members = {host.typed(ref): ref for ref in refs}
    need(all(members[Path(ref["path"])] == ref for ref in refs)
         and all(path.suffix in {".json", ".py", ".sh", ".log"}
                 or (path.suffix == ".ps1" and path in boot_paths)
                 or (label == "FINAL" and path.parent == stage.root and path.name in stage.outputs)
                 for path in members), "EXACT_ARCHIVE_SCOPE")
    return capture.storage.write_local_archive(stage.name, stage.key, label, binding, members,
                                                ARCHIVE.archive_paths(label, name=stage.name))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--plan-json", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    need(re.fullmatch("[0-9a-f]{64}", args.plan_sha256) is not None, "PLAN_SHA")
    stage = _launch_stage(args.plan_json, args.plan_sha256)
    print(run(stage, archived.ref(args.plan_json, args.plan_sha256), args.preflight), flush=True)


if __name__ == "__main__":
    main()
