"""One-use CPU diagnostics for frozen AUX0 TRAIN and development outputs."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    if not sys.dont_write_bytecode or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("AUX0_LATER_EXACT_CPU_PROCESS")
    FIREWALL = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_h1_linear_host_v1 as storage
from gx1.audit import native_m5_price_fact_centered_up_june_inputs_v1 as centered_june
from gx1.audit import native_m5_price_fact_centered_up_level_rank_v1 as level_rank
from gx1.audit import native_m5_price_fact_centered_up_cross_inputs_v1 as cross_june
from gx1.audit import native_m5_price_fact_centered_up_train_head_inputs_v1 as train_head
from gx1.audit import native_m5_h1_m5_context_v1 as archive
from gx1.audit import native_m5_price_fact_frozen_eval_v1 as binary
from gx1.audit import native_m5_price_fact_frozen_side_readout_run_v1 as readout
from gx1.audit import native_m5_price_fact_order_host_v1 as host


@dataclass(frozen=True)
class Stage:
    name: str
    output: str | None

    @property
    def key(self):
        return self.name.lower()

    @property
    def root(self):
        return host.EVIDENCE / self.name

    def sidecar(self, suffix):
        return self.root.with_name(self.name + suffix)

    @property
    def plan(self):
        return self.sidecar("_PLAN.json")

    @property
    def preflight(self):
        return self.sidecar("_PREFLIGHT.json")

    @property
    def qualification(self):
        return self.sidecar("_SOURCE_QUALIFICATION.json")

    @property
    def log(self):
        return self.sidecar("_RUN.log")


DATA = Stage("M5_PRICE_FACT_AUX0_LATER_PERSISTENCE_DATA_20261215_001", "CAUSAL_PACKET.npz")
SCORE = Stage("M5_PRICE_FACT_AUX0_LATER_READOUT_SCORE_20261215_002", "FORECAST.npz")
ATTRIBUTE = Stage("M5_PRICE_FACT_AUX0_LATER_STATE_ATTRIBUTION_20261215_001", None)
GRADIENT = Stage("M5_PRICE_FACT_AUX0_TRAIN_UP_GRADIENT_20261215_001", None)
BATCH_SUPPORT = Stage("M5_PRICE_FACT_AUX0_TRAIN_UP_BATCH_SUPPORT_20261215_001", None)
CENTERED_JUNE_SCORE = Stage(centered_june.SCORE, None)
LEVEL_RANK = Stage(level_rank.NAME, None)
FIVE_SIDE_PRIOR_LEVEL = Stage("M5_FIVE_SIDE_PRIOR_LEVEL_20261216_001", None)
CROSS_JUNE_SCORE = Stage(cross_june.SCORE, None)
TRAIN_HEAD_SCORE = Stage(train_head.SCORE, None)
PAIRWISE_JUNE = Stage("M5_PRICE_FACT_AUX0_PAIRWISE_UP_JUNE_20261216_001", "FORECAST.npz")
WHOLE_H1_SUPPORT = Stage("M5_PRICE_FACT_AUX0_WHOLE_H1_SUPPORT_20261216_002", None)
WHOLE_H1_PROVIDER_METADATA = (
    {"path": "/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_TARGET_QUALIFICATION_20261125_001/FUTURE_STATE_HLC_DATASET001.json",
     "sha256": "a2090061047f9befcca7befcf645aa9084e51cd2922b66836db2014efcba089d"},
    {"path": "/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_TARGET_QUALIFICATION_20261125_001/ALL_TF_PROVIDER_HLC_CERTIFICATE001.json",
     "sha256": "5d2df9f7ade9e29cd8dca17bb1d9b1ed7dd5ec88b6adc0c4a7bcb7153591bd2c"},
)
WHOLE_H1_PREDECESSOR = {
    "path": str(PAIRWISE_JUNE.root / "TERMINAL.json"),
    "sha256": "73043f37ba50c72909d076b4e3f3fb4c9d10ff8825c619bf32206ea64d926400",
}
WHOLE_H1_SOURCE_REJECTED = {
    "path": str(host.EVIDENCE / "M5_PRICE_FACT_AUX0_WHOLE_H1_SUPPORT_20261216_001_SOURCE_REJECTED.json"),
    "sha256": "26fc5fa8df59c7e3295ccbde102a3fe61bd2dff68d6cfab18896d587ea3024d0",
}
STAGES = {"data": DATA, "score": SCORE, "attribute": ATTRIBUTE, "gradient": GRADIENT, "batch_support": BATCH_SUPPORT,
          "centered_june_score": CENTERED_JUNE_SCORE, "level_rank": LEVEL_RANK, "cross_june_score": CROSS_JUNE_SCORE,
          "train_head_score": TRAIN_HEAD_SCORE, "pairwise_june": PAIRWISE_JUNE,
          "whole_h1_support": WHOLE_H1_SUPPORT, "five_side_prior_level": FIVE_SIDE_PRIOR_LEVEL}
FAILED_SCORE_NAME = "M5_PRICE_FACT_AUX0_LATER_READOUT_SCORE_20261215_001"
CAPTURE_NAME = "M5_PRICE_FACT_AUX0_SIDE_CAPTURE_CUDA_LATER_20261215_001"
FIT_REFS = {
    "original_reader": ("fit", "f2474c2029039b9d434313276cd7bf12b059e280308ce05689c508e901af6d17",
                        "505c98358c78341c9afaaf8be719ba5ea21a2df93bd819bbe2909be45c9a5845"),
    "offset_reader": ("offset_fit", "a8b3043d89ef1dc0ae53431e34e9e044aa62c0488ebf7393ecc56012777c30c4",
                      "4c3b3bb25e607d2237c442019a1a423b923b18bca771284d5bbb339db3fd6c16"),
    "frozen_persistence": ("persistence", "214f78097037688f74d94c9d74d1a96b25b03fd0825dd304c847ca1f84038def",
                           "b867e697d9914e9605aba2ebfdf29e4b3048846134ba16f22745e084b5c5da67"),
}
SOURCES_DATA = (
    "gx1/audit/native_m5_price_fact_later_readout_run_v1.py",
    "gx1/audit/native_m5_price_fact_later_persistence_work_v1.py",
    "gx1/audit/native_m5_price_fact_persistence_dev_work_v1.py",
    "gx1/audit/native_m5_price_fact_persistence_work_v1.py",
    "gx1/audit/native_m5_price_fact_persistence_v1.py",
    "gx1/audit/native_m5_h1_m5_later_dev_v1.py",
    "gx1/audit/native_m5_low_adverse_data_v1.py",
    "gx1/audit/native_m5_price_fact_data_v1.py",
    "gx1/audit/native_m5_price_fact_order_scores_v1.py",
    "gx1/contracts/native_m5_price_fact_targets_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_eval_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_side_readout_run_v1.py",
    "gx1/audit/native_m5_full_direction_study_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/audit/native_m5_h1_m5_context_v1.py",
    "gx1/audit/native_m5_price_fact_order_host_v1.py",
    "gx1/contracts/market_state_five_endpoint_contract_v1.py",
    "gx1/contracts/native_m5_direction_io_firewall_v1.py",
    "gx1/contracts/gx1_capped_execution_v1.py",
    "scripts/gx1_capped_run.sh",
    "tests/test_native_m5_price_fact_later_persistence_work_v1.py",
)
SOURCES_SCORE = (
    "gx1/audit/native_m5_price_fact_later_score_work_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_side_readout_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_side_readout_work_v1.py",
    "gx1/audit/native_m5_price_fact_persistence_offset_work_v1.py",
    "gx1/audit/native_m5_five_tf_feature_residual_model_v1.py",
    "gx1/audit/native_m5_five_tf_history_order_v1.py",
    "tests/test_native_m5_price_fact_later_score_work_v1.py",
)


def need(ok, detail):
    if not ok:
        raise ValueError("AUX0_LATER_" + detail)


def source_refs(stage):
    if stage == FIVE_SIDE_PRIOR_LEVEL:
        leaves = (
            "gx1/audit/native_m5_five_side_prior_level_v1.py",
            "gx1/audit/native_m5_five_side_pair_work_v1.py",
            "gx1/audit/native_m5_price_fact_whole_h1_bar_readout_v1.py",
            "gx1/audit/native_m5_whole_h1_conflict_pair_work_v1.py",
            "tests/test_native_m5_five_side_prior_level_v1.py",
        )
        return [*source_refs(WHOLE_H1_SUPPORT), *(host.file_ref(host.REPO / leaf) for leaf in leaves)]
    if stage == WHOLE_H1_SUPPORT:
        leaves = (
            "gx1/audit/native_m5_price_fact_later_readout_run_v1.py",
            "gx1/audit/native_m5_price_fact_whole_h1_support_v1.py",
            "gx1/audit/native_m5_low_adverse_data_v1.py",
            "gx1/audit/native_future_state_accuracy_bias_metrics_v1.py",
            "gx1/audit/native_m5_price_fact_order_host_v1.py",
            "gx1/audit/native_m5_h1_linear_host_v1.py",
            "gx1/audit/native_m5_h1_m5_context_v1.py",
            "gx1/audit/native_m5_price_fact_frozen_side_readout_run_v1.py",
            "gx1/audit/native_m5_price_fact_frozen_eval_v1.py",
            "gx1/contracts/native_m5_low_adverse_targets_v1.py",
            "gx1/contracts/market_state_native_m5_targets_v1.py",
            "gx1/contracts/market_state_ta_integrated_objective_v1.py",
            "gx1/contracts/native_future_state_provider_hlc_v1.py",
            "gx1/contracts/native_m5_price_fact_order_execution_v1.py",
            "gx1/contracts/native_m5_direction_io_firewall_v1.py",
            "gx1/contracts/gx1_capped_execution_v1.py",
            "scripts/gx1_capped_run.sh",
            "tests/test_native_m5_price_fact_whole_h1_support_v1.py",
        )
        return [host.file_ref(host.REPO / leaf) for leaf in leaves]
    if stage == PAIRWISE_JUNE:
        leaves = (
            "gx1/audit/native_m5_price_fact_pairwise_up_june_inputs_v1.py",
            "gx1/audit/native_m5_price_fact_pairwise_up_june_worker_v1.py",
            "gx1/audit/native_m5_price_fact_pairwise_up_june_scores_v1.py",
            "gx1/audit/native_m5_price_fact_centered_up_june_capture_v1.py",
            "gx1/audit/native_m5_price_fact_study_v1.py",
            "gx1/audit/native_m5_price_fact_centered_up_cross_inputs_v1.py",
            "gx1/audit/native_m5_price_fact_centered_up_cross_scores_v1.py",
            "gx1/audit/native_m5_price_fact_frozen_side_readout_run_v1.py",
            "gx1/audit/native_m5_price_fact_frozen_side_readout_work_v1.py",
            "gx1/audit/native_m5_price_fact_persistence_v1.py",
            "gx1/audit/native_m5_low_adverse_data_v1.py",
            "gx1/audit/native_future_state_accuracy_bias_metrics_v1.py",
            "gx1/contracts/native_m5_price_fact_targets_v1.py",
            "gx1/contracts/native_m5_price_fact_frozen_eval_v1.py",
            "gx1/contracts/native_m5_price_fact_order_execution_v1.py",
            "gx1/contracts/native_m5_low_adverse_gradient_diagnosis_v1.py",
            "tests/test_native_m5_price_fact_pairwise_up_june_inputs_v1.py",
            "tests/test_native_m5_price_fact_pairwise_up_june_worker_v1.py",
            "tests/test_native_m5_price_fact_pairwise_up_june_scores_v1.py",
        )
        return [*source_refs(CENTERED_JUNE_SCORE), *(host.file_ref(host.REPO / leaf) for leaf in leaves)]
    if stage == TRAIN_HEAD_SCORE:
        leaves = (
            "gx1/audit/native_m5_price_fact_centered_up_train_head_inputs_v1.py",
            "gx1/audit/native_m5_price_fact_centered_up_train_head_scores_v1.py",
            "gx1/audit/native_m5_price_fact_centered_up_level_rank_v1.py",
            "gx1/audit/native_future_state_accuracy_bias_metrics_v1.py",
            "gx1/audit/native_m5_low_adverse_data_v1.py",
            "tests/test_native_m5_price_fact_centered_up_train_head_scores_v1.py",
        )
        return [*source_refs(CENTERED_JUNE_SCORE), *(host.file_ref(host.REPO / leaf) for leaf in leaves)]
    if stage == CROSS_JUNE_SCORE:
        leaves = (
            "gx1/audit/native_m5_price_fact_centered_up_cross_inputs_v1.py",
            "gx1/audit/native_m5_price_fact_centered_up_cross_scores_v1.py",
            "gx1/audit/native_m5_price_fact_centered_up_level_rank_v1.py",
            "gx1/audit/native_future_state_accuracy_bias_metrics_v1.py",
            "tests/test_native_m5_price_fact_centered_up_cross_scores_v1.py",
        )
        return [*source_refs(CENTERED_JUNE_SCORE), *(host.file_ref(host.REPO / leaf) for leaf in leaves)]
    if stage == LEVEL_RANK:
        leaves = (
            "gx1/audit/native_m5_price_fact_centered_up_level_rank_v1.py",
            "gx1/contracts/native_m5_price_fact_order_execution_v1.py",
            "gx1/audit/native_m5_low_adverse_data_v1.py",
            "gx1/audit/native_future_state_accuracy_bias_metrics_v1.py",
            "tests/test_native_m5_price_fact_centered_up_level_rank_v1.py",
        )
        return [*source_refs(CENTERED_JUNE_SCORE), *(host.file_ref(host.REPO / leaf) for leaf in leaves)]
    if stage == CENTERED_JUNE_SCORE:
        leaves = (
            "gx1/audit/native_m5_price_fact_later_readout_run_v1.py",
            "gx1/audit/native_m5_price_fact_centered_up_june_inputs_v1.py",
            "gx1/audit/native_m5_price_fact_centered_up_june_scores_v1.py",
            "gx1/audit/native_m5_price_fact_order_scores_v1.py",
            "gx1/audit/native_m5_price_fact_persistence_dev_work_v1.py",
            "gx1/audit/native_m5_price_fact_frozen_eval_v1.py",
            "gx1/audit/native_m5_turn_quiet_score_v1.py",
            "gx1/audit/native_m5_full_direction_study_v1.py",
            "gx1/audit/native_m5_h1_linear_host_v1.py",
            "gx1/audit/native_m5_h1_m5_context_v1.py",
            "gx1/audit/native_m5_price_fact_order_host_v1.py",
            "tests/test_native_m5_price_fact_centered_up_june_scores_v1.py",
            "gx1/contracts/native_m5_direction_io_firewall_v1.py",
            "gx1/contracts/gx1_capped_execution_v1.py",
            "scripts/gx1_capped_run.sh",
        )
        return [host.file_ref(host.REPO / leaf) for leaf in leaves]
    leaves = SOURCES_DATA + (SOURCES_SCORE if stage != DATA else ())
    if stage == BATCH_SUPPORT:
        leaves += (
            "gx1/audit/native_m5_price_fact_train_up_batch_support_v1.py",
            "tests/test_native_m5_price_fact_train_up_batch_support_v1.py",
        )
    if stage == GRADIENT:
        leaves += (
            "gx1/audit/native_m5_price_fact_train_up_gradient_v1.py",
            "tests/test_native_m5_price_fact_train_up_gradient_v1.py",
        )
    if stage == ATTRIBUTE:
        leaves += (
            "gx1/audit/native_m5_price_fact_causal_state_attribution_v1.py",
            "tests/test_native_m5_price_fact_causal_state_attribution_v1.py",
        )
    return [host.file_ref(host.REPO / leaf) for leaf in leaves]


def ref(path, digest):
    return {"path": str(path), "sha256": digest}


def source_receipts(case, terminal_ref, final_ref):
    """Authenticate terminal and immutable manifest in a metadata-only phase."""
    terminal = host.read(terminal_ref, host.EVIDENCE / case / "TERMINAL.json")
    claim = host.read(terminal["claim"])
    result = host.read(terminal["result"])
    need(terminal["exit_code"] == 0 and terminal["status"] == "COMPLETE"
         and terminal["remaining_invocations"] == 0 and terminal["relaunch_allowed"] is False
         and terminal["source_unchanged"] is True and terminal["test_data_used"] is result["test_data_used"] is False
         and terminal["plan"] == claim["plan"] == result["plan"] and result["claim"] == terminal["claim"],
         "CONSUMED_SOURCE_TERMINAL")
    _, manifest_path, receipt_path = archive.archive_paths("FINAL", name=case)
    archive_proof = host.read(final_ref, receipt_path)
    manifest_ref = archive_proof["manifest"]
    manifest = host.read(manifest_ref, manifest_path)
    need(archive_proof["name"] == manifest["name"] == case and archive_proof["label"] == manifest["label"] == "FINAL"
         and archive_proof["plan"] == manifest["plan"] == terminal["plan"]
         and archive_proof["fsync_file_and_parent"] is archive_proof["independent_member_readback"] is True
         and archive_proof["storage_scope"] == "local_3090" and archive_proof["members_verified"] == len(manifest["members"]),
         "AUTHENTIC_FINAL_MANIFEST")
    members = {item["path"]: item["sha256"] for item in manifest["members"]}
    need(all(members.get(binding["path"]) == binding["sha256"] for binding in
             (terminal_ref, terminal["claim"], terminal["result"], terminal["plan"])), "COMPLETE_ARCHIVE_LINEAGE")
    refs = (terminal_ref, terminal["plan"], terminal["claim"], terminal["result"], final_ref, manifest_ref)
    return result, members, refs


def capture_inputs():
    capture_root = host.EVIDENCE / CAPTURE_NAME
    terminal_ref = ref(capture_root / "TERMINAL.json", "12f878de0804c95fd8995a5ea63a4ddb3b7f635f398471e60976852719bcd104")
    final_ref = ref(archive.archive_paths("FINAL", name=CAPTURE_NAME)[2],
                    "4bb4a7c26b3cabba15feca0ae663d6e5f6ca72f2128fefcd563c1e832740da6b")
    result, members, refs = source_receipts(CAPTURE_NAME, terminal_ref, final_ref)
    capture = result["capture"]
    measured = result["measured"]
    need(measured["rows"] == 28335 and measured["tail_rows"] == 15 and measured["forwards"] == 296
         and measured["target_arrays_decoded"] == measured["updates"] == measured["fit_calls"] == 0
         and measured["exact_backbone_and_up_input_bytes"] is measured["same_forward_original_price_logits"] is True
         and members.get(capture["arrays"]["path"]) == capture["arrays"]["sha256"], "EXACT_LATER_CAPTURE")
    manifest_ref = readout.PERSISTENCE_MANIFEST
    native = host.read(manifest_ref)
    part = Path(manifest_ref["path"]).parent / "year=2026" / "part-000.parquet"
    inputs = {"later_capture": capture["arrays"], "native_close": ref(part, native["year_sha256"]["year=2026"])}
    metadata = {"capture": capture, "native_manifest_ref": manifest_ref, "native_manifest": native}
    return inputs, metadata, (*refs, manifest_ref), terminal_ref


def score_metadata(inputs, metadata, parents, q):
    result, members, refs = source_receipts(DATA.name, q["data_terminal"], q["data_final"])
    packet = result["packet"]
    need(members.get(packet["arrays"]["path"]) == packet["arrays"]["sha256"]
         and result["fit_calls"] == result["optimizer_updates"] == result["forward_price_lookups"] == 0,
         "EXACT_CAUSAL_PACKET_PARENT")
    native_metadata = {key: metadata[key] for key in ("native_manifest_ref", "native_manifest")}
    axis = {key + "_sha256": metadata["capture"]["array_headers"][key]["sha256"] for key in ("issue_ns", "source_rows")}
    values = {"capture_axis": {"rows": 28335, **axis}, "capture_headers": metadata["capture"]["array_headers"],
              "causal_headers": packet["array_headers"], "native_metadata": native_metadata,
              "fit_statistics": host.read(readout.PERSISTENCE_STATS)}
    for key, (owner, terminal_sha, final_sha) in FIT_REFS.items():
        name = readout.NAMES[owner]
        terminal_ref = ref(readout.path(owner) / "TERMINAL.json", terminal_sha)
        archive_ref = ref(archive.archive_paths("FINAL", name=name)[2], final_sha)
        fit, _, fit_refs = source_receipts(name, terminal_ref, archive_ref)
        need(fit["june_outcome_rows"] == 0 and fit["fit_calls"] == int(owner != "persistence"), "FROZEN_TRAIN_ONLY_READER")
        values[key] = fit["frozen"]
        parents += fit_refs
    need(values["offset_reader"]["frozen_persistence_sha256"] == values["frozen_persistence"]["contract_sha256"],
         "MATCHED_FROZEN_PERSISTENCE_OFFSET")
    inputs = {**inputs, "causal_packet": packet["arrays"]}
    previous = ref(host.EVIDENCE / FAILED_SCORE_NAME / "TERMINAL.json",
                   "58fbe475d3536459b05d3f9bd637823279916597a95ca7b20e4ecda484dc2ab3")
    failed_final = ref(archive.archive_paths("FINAL", name=FAILED_SCORE_NAME)[2],
                       "ead470df145f7383008b54ba385519e6f0bc8fe0db8026975fb4f6ea293641fe")
    failed = host.read(previous)
    failed_archive = host.read(failed_final)
    failed_plan = host.read(failed["plan"])
    need(failed["status"] == "FAILED_CONSUMED" and failed["remaining_invocations"] == 0
         and failed["relaunch_allowed"] is failed["test_data_used"] is False
         and failed["error"] == "FULL_DIRECTION_STUDY_DIRECTION_PATH_NPZ_FORTRAN_ONLY:net_price_nonzero_logit"
         and set(failed["payload"]["physical_payload_opens"]) == {inputs[key]["path"] for key in ("later_capture", "causal_packet")}
         and failed["payload"]["denied_attempts"] == 0 and failed_archive["plan"] == failed["plan"]
         and failed_plan["inputs"] == inputs and failed_plan["metadata"] == values,
         "FAILED_SERIALIZATION_WITH_IDENTICAL_SCIENTIFIC_BINDING")
    return inputs, values, (*parents, *refs, readout.PERSISTENCE_STATS, previous, failed_final, failed["plan"]), previous


def attribution_inputs():
    prior = ref(SCORE.root / "TERMINAL.json",
                "4188f8e65eb57b5948f12fc7fc32141db638fd4cb6eb3caf530f8e2758e56e36")
    final = ref(archive.archive_paths("FINAL", name=SCORE.name)[2],
                "a73e57c88e7ec5a1c9b7d4180dcdb2542d3e4d30fa155b6b93fae4dd0e554ebb")
    result, members, parents = source_receipts(SCORE.name, prior, final)
    sealed = host.read(result["forecast"], SCORE.root / "FORECAST.json")
    score_plan = host.read(result["plan"], SCORE.plan)
    prediction = sealed["prediction"]
    native = score_plan["inputs"]["native_close"]
    need(sealed["prediction"] == result["prediction"] and sealed["claim"] == result["claim"]
         and sealed["plan"] == result["plan"] and sealed["rows"] == result["score"]["rows"] == 28335
         and sealed["outcome_payload_opens"] == 0 and native["path"] not in sealed["paths_before_outcomes"]
         and all(members.get(ref["path"]) == ref["sha256"] for ref in (result["forecast"], prediction["arrays"])),
         "AUTHENTIC_PRIOR_FORECAST_BEFORE_OUTCOME")
    metadata = {"score_metadata": score_plan["metadata"], "forecast_headers": prediction["array_headers"],
                "reference": result["score"]}
    return {"forecast": prediction["arrays"], "native_close": native}, metadata, (
        *parents, result["forecast"], readout.PERSISTENCE_MANIFEST), prior


def train_gradient_inputs():
    from gx1.audit import native_m5_price_fact_frozen_side_readout_work_v1 as train_reader
    from gx1.audit.native_m5_price_fact_order_scores_v1 import AXES, UP

    capture, capture_members, capture_refs = source_receipts(
        readout.PARENT_NAME, readout.BOOT.previous_terminal, readout.PARENT_FINAL)
    captured = capture["capture"]["train"]
    cohort = capture["measured"]["cohorts"]["train"]
    fit, _, fit_refs = source_receipts(readout.NAMES["fit"], ref(readout.path("fit") / "TERMINAL.json", FIT_REFS["original_reader"][1]),
                                        ref(archive.archive_paths("FINAL", name=readout.NAMES["fit"])[2],
                                            FIT_REFS["original_reader"][2]))
    original_fit = host.read(fit["plan"])
    stats, width = train_reader._prepare(original_fit["inputs"], original_fit["metadata"],
                                         train_reader.FIT_INPUTS, train_reader.TRAIN_ROWS)
    need(captured["arrays"] == original_fit["inputs"]["train_hidden"]
         and captured["array_headers"] == original_fit["metadata"]["train_hidden_headers"]
         and capture_members.get(captured["arrays"]["path"]) == captured["arrays"]["sha256"]
         and cohort["rows"] == train_reader.TRAIN_ROWS and cohort["tail_rows"] == 22 and cohort["forwards"] == 3694
         and all(cohort[key + "_sha256"] == captured["array_headers"][key]["sha256"] for key in AXES)
         and capture["measured"]["exact_backbone_and_up_input_bytes"] is True
         and capture["measured"]["updates"] == capture["measured"]["fit_calls"] == 0
         and width == 128, "GRADIENT_TRAIN_HIDDEN_SOURCE")

    case = "M5_PRICE_FACT_AUX0_SCI_20261212_005"
    terminal_ref = ref(host.EVIDENCE / case / "TERMINAL.json",
                       "748214d8fd0fe84b7d5fb5b51f2d9dd88b7c6732a286129e672c3517fe60ae0b")
    terminal = host.read(terminal_ref)
    scientific = host.read(terminal["result"])
    final_ref = ref(host.EVIDENCE / (case + "_FINAL_RECEIPT.json"),
                    "47fcfc79e55d5148abcbd1c95f4d828efdd49c5dc626b088ec30bfcd98db3927")
    final = host.read(final_ref)
    manifest_ref = ref(host.EVIDENCE / (case + "_FINAL_MANIFEST.json"), final["manifest_sha256"])
    manifest = host.read(manifest_ref)
    saved = scientific["TRAIN_FINAL"]
    prediction = saved["prediction"]
    members = {row["path"]: row["sha256"] for row in manifest["files"]}
    need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0 and terminal["source_unchanged"] is True
         and terminal["test_data_used"] is scientific["test_data_used"] is False
         and terminal["plan"] == scientific["plan"] and terminal["claim"] == scientific["claim"]
         and scientific["complete"] is True and scientific["SCORE_rows"] == 0
         and saved["all_TRAIN_issues_scored"] is True and saved["all_raw_published_arrays_finite"] is True
         and scientific["checkpoints"]["FINAL003694"]["checkpoint"] == capture["measured"]["restore_proof"]["checkpoint"]
         and scientific["trajectory"]["schedule"]["batch_rows"] == stats["nominal_batch_rows"] == 96
         and capture["runtime"]["gpu"] == scientific["runtime"]["gpu"]
         and saved["price_fact_metrics"]["fit_statistics_sha256"] == stats["contract_sha256"]
         and final["storage_scope"] == "local_3090" and final["independent_member_readback"] is True
         and final["run_id"] == manifest["run_id"] == case and final["label"] == manifest["label"] == "FINAL"
         and all(members.get(binding["path"]) == binding["sha256"] for binding in
                 (terminal_ref, terminal["result"], prediction["arrays"])), "GRADIENT_AUTHENTIC_TRAIN_LOGITS")

    headers = original_fit["metadata"]["train_truth_headers"]
    predicted = prediction["array_headers"]
    need(all(predicted[key] == captured["array_headers"][key] == headers[key]
             and headers[key]["sha256"] == stats[key + "_sha256"] for key in AXES)
         and predicted[UP]["shape"] == [train_reader.TRAIN_ROWS, 288] and predicted[UP]["dtype"] == "<f4",
         "GRADIENT_MATCHED_TRAIN_AXES")
    prior = ref(ATTRIBUTE.root / "TERMINAL.json",
                "a774eebb94f96594bee98ca37e560f41ec6fb4c76b4a124495552c5d4164f0b4")
    attribution, _, attribution_refs = source_receipts(ATTRIBUTE.name, prior,
        ref(archive.archive_paths("FINAL", name=ATTRIBUTE.name)[2],
            "acf7b143096aa175c66e500187d079217b1b56d7d4dbf1cdc4742fcef01788d4"))
    need(attribution["attribution"]["reproduced_consumed_score_per_lead"] is True, "GRADIENT_CURRENT_PREDECESSOR")
    inputs = {**original_fit["inputs"], "train_prediction": prediction["arrays"]}
    metadata = {**original_fit["metadata"], "train_prediction_headers": predicted,
                "gradient_units": "mean_over_known_nonzero_conditional_UP_not_optimizer_step",
                "checkpoint_lineage": scientific["checkpoints"]["FINAL003694"]["checkpoint"],
                "shared_train_issue_axis": stats["issue_ns_sha256"]}
    parents = (*capture_refs, *fit_refs, *attribution_refs, terminal_ref, terminal["result"], terminal["plan"],
               final_ref, manifest_ref, readout.PERSISTENCE_STATS)
    return inputs, metadata, parents, prior


def measure_train_gradient(inputs, metadata):
    import numpy as np
    from gx1.audit import native_m5_price_fact_train_up_gradient_v1 as gradient
    from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
    from gx1.audit.native_m5_price_fact_order_scores_v1 import AXES, UP
    from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS

    leads = gradient.LEAD_MINUTES
    indices = tuple(PRICE_FACT_HORIZONS.index(lead) for lead in leads)
    captured = decode_selected(inputs["train_hidden"], metadata["train_hidden_headers"], (*AXES, "hidden"))
    predicted = decode_selected(inputs["train_prediction"], metadata["train_prediction_headers"], (*AXES, UP))
    need(all(np.array_equal(captured[key], predicted[key]) for key in AXES), "GRADIENT_ACTUAL_LOGIT_AXIS")
    logits = np.ascontiguousarray(predicted[UP][:, indices])
    del predicted
    truth = decode_selected(inputs["train_truth"], metadata["train_truth_headers"], (*AXES, "net_change_bps", "net_price_known"))
    need(all(np.array_equal(captured[key], truth[key]) for key in AXES), "GRADIENT_ACTUAL_TRUTH_AXIS")
    net = np.ascontiguousarray(truth["net_change_bps"][:, indices])
    known = np.ascontiguousarray(truth["net_price_known"][:, indices])
    del truth

    report = gradient.analyze(captured["hidden"], logits, net, known, captured["issue_ns"], leads)
    stats = metadata["fit_statistics"]
    need(report["rows"] == stats["rows"], "GRADIENT_FULL_TRAIN")
    for lead, column in zip(leads, indices, strict=True):
        panel = report["per_lead"][str(lead)]
        need(panel["known"] == stats["known_counts"][column]
             and [panel[key] for key in ("DOWN", "EXACT_ZERO", "UP")] == stats["class_counts_down_zero_up"][column]
             and panel["UNKNOWN"] == report["rows"] - panel["known"], "GRADIENT_EXACT_TRAIN_TRUTH_SUPPORT")
    return report


def batch_support_inputs():
    from gx1.contracts.market_state_five_endpoint_contract_v1 import LEAD_MINUTES
    from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS

    terminal = ref(GRADIENT.root / "TERMINAL.json",
                   "9af295509743625388b7ac8224e2e50457e70abacfd73796d4c02f0e200dad25")
    final = ref(archive.archive_paths("FINAL", name=GRADIENT.name)[2],
                "c85e1e19d078b7a318710fe6ae863030fa35f1110a69be335123ea102c241a33")
    result, _, parents = source_receipts(GRADIENT.name, terminal, final)
    previous_plan = host.read(result["plan"], GRADIENT.plan)
    stats = previous_plan["metadata"]["fit_statistics"]
    need(result["TRAIN_only"] is True and result["gradient"]["rows"] == stats["rows"] == 354550
         and result["NN_forwards"] == result["optimizer_updates"] == result["fit_calls"] == 0
         and result["gradient"]["lead_minutes"] == list(LEAD_MINUTES), "B96_MATCHED_TRAIN_PARENT")

    scientific_ref = ref(host.EVIDENCE / "M5_PRICE_FACT_AUX0_SCI_20261212_005" / "RESULT.json",
                         "ee1ca61783b78f89709bbc8555c6188a6d1206a9ffa89db3d6c598fa17fc9be3")
    need(scientific_ref in previous_plan["parents"], "B96_AUTHENTIC_SCI_PARENT")
    scientific = host.read(scientific_ref)
    steps = scientific["steps"]
    schedule = scientific["trajectory"]["schedule"]
    need(scientific["test_data_used"] is False and scientific["SCORE_rows"] == 0
         and len(steps) == schedule["batches_per_pass"] == 3694 and schedule["batch_rows"] == 96
         and schedule["tail_rows"] == 22
         and all(row["logical_index"] == row["canonical_batch"] == i
                 and row["rows"] == (22 if i == len(steps) - 1 else 96)
                 and row["optimizer_update_applied"] is schedule["update_flags"][i]
                 for i, row in enumerate(steps)), "EXACT_ORIGINAL_B96_BATCH_ORDER")
    indices = tuple(PRICE_FACT_HORIZONS.index(lead) for lead in LEAD_MINUTES)
    batch_proof = [{"rows": row["rows"], "issue_ns_sha256": row["issue_ns_sha256"],
                    "source_rows_sha256": row["source_rows_sha256"],
                    "known": [row["price_known_counts"][column] for column in indices]} for row in steps]
    metadata = {"truth_headers": previous_plan["metadata"]["train_truth_headers"], "fit_statistics": stats,
                "batch_proof": batch_proof, "lead_minutes": list(LEAD_MINUTES), "batch_rows": 96, "tail_rows": 22}
    return {"train_truth": previous_plan["inputs"]["train_truth"]}, metadata, (
        *parents, scientific_ref, readout.PERSISTENCE_STATS), terminal


def measure_batch_support(inputs, metadata):
    import numpy as np
    from gx1.audit import native_m5_price_fact_train_up_batch_support_v1 as support
    from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
    from gx1.audit.native_m5_price_fact_order_scores_v1 import AXES
    from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS

    truth = decode_selected(inputs["train_truth"], metadata["truth_headers"], (*AXES, "net_change_bps", "net_price_known"))
    leads = metadata["lead_minutes"]
    indices = tuple(PRICE_FACT_HORIZONS.index(lead) for lead in leads)
    net = np.ascontiguousarray(truth.pop("net_change_bps")[:, indices])
    known = np.ascontiguousarray(truth.pop("net_price_known")[:, indices])
    for start, batch in zip(range(0, len(net), metadata["batch_rows"]), metadata["batch_proof"], strict=True):
        part = slice(start, min(start + metadata["batch_rows"], len(net)))
        need(batch["rows"] == part.stop - part.start
             and all(binary.digest(truth[key][part]) == batch[key + "_sha256"] for key in AXES)
             and known[part].sum(axis=0).tolist() == batch["known"], "EXACT_B96_AXIS_AND_KNOWN_COUNTS")
    report = support.analyze(net, known, truth["issue_ns"], leads)
    stats = metadata["fit_statistics"]
    need(report["rows"] == stats["rows"] and report["batches"] == len(metadata["batch_proof"])
         and report["batch_rows"] == metadata["batch_rows"] and report["tail_rows"] == metadata["tail_rows"],
         "EXACT_B96_REPORT_COUNTS")
    for lead, column in zip(leads, indices, strict=True):
        cell = report["leads"][str(lead)]
        need(cell["known"] == stats["known_counts"][column]
             and [cell[key] for key in ("DOWN", "EXACT_ZERO", "UP")] == stats["class_counts_down_zero_up"][column]
             and cell["UNKNOWN"] == report["rows"] - cell["known"], "EXACT_B96_FULL_TRAIN_SUPPORT")
    mixed = report["earliest_full_mixed_all_leads"]
    if mixed is not None:
        proof = metadata["batch_proof"][mixed["batch_index"]]
        need(proof["rows"] == metadata["batch_rows"]
             and [mixed["leads"][str(lead)]["known"] for lead in leads] == proof["known"],
             "EXACT_LABEL_ONLY_MIXED_BATCH")
        mixed["issue_ns_sha256"] = proof["issue_ns_sha256"]
        mixed["source_rows_sha256"] = proof["source_rows_sha256"]
    return report


def plan_document(stage):
    from gx1.audit import native_m5_price_fact_later_persistence_work_v1 as data

    qualified = host.file_ref(stage.qualification)
    q = host.read(qualified)
    host.head_clear(q["source_commit"])
    need(q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["real_models_or_data_loaded"] is False
         and q["cases_passed"] > 0 and q["sources"] == source_refs(stage), "EXACT_SOURCE_QUALIFICATION")
    if stage == FIVE_SIDE_PRIOR_LEVEL:
        from gx1.audit import native_m5_five_side_prior_level_v1 as five_level

        inputs, metadata, parents, predecessor = five_level.bindings()
        need(stage.name == five_level.NAME and inputs == q["exact_inputs"], "EXACT_FROZEN_PRIOR_LEVEL_INPUTS")
    elif stage == WHOLE_H1_SUPPORT:
        from gx1.audit import native_m5_price_fact_whole_h1_support_v1 as whole_h1

        inputs, metadata, parents = whole_h1.bindings()
        predecessor = WHOLE_H1_PREDECESSOR
        previous = host.read(predecessor)
        need(inputs == q["exact_inputs"] and set(inputs) == {"joint_train_truth"}
             and previous["status"] == "COMPLETE" and previous["test_data_used"] is False
             and previous["remaining_invocations"] == 0, "QUALIFIED_WHOLE_H1_TRAIN_TARGET")
        rejected = host.read(WHOLE_H1_SOURCE_REJECTED)
        need(rejected["status"] == "SUPERSEDED_BEFORE_CLAIM" and rejected["payloads_opened"] == 0
             and rejected["claim_present"] is rejected["relaunch_allowed"] is rejected["test_data_used"] is False
             and tuple(rejected["external_PROVIDER_HLC_JSON_refs"]) == WHOLE_H1_PROVIDER_METADATA
             and all(ref in parents for ref in WHOLE_H1_PROVIDER_METADATA), "EXACT_WHOLE_H1_PROVIDER_ARCHIVE_ROLES")
        parents = [*parents, predecessor, WHOLE_H1_SOURCE_REJECTED]
    elif stage == PAIRWISE_JUNE:
        from gx1.audit import native_m5_price_fact_pairwise_up_june_inputs_v1 as pairwise

        inputs, metadata, parents = pairwise.bindings()
        predecessor = pairwise.TRAIN_TERMINAL
        need(inputs == q["exact_inputs"]
             and set(inputs) == {"june_hidden", "sci005_forecast", "june_truth"}
             and len({ref["path"] for ref in inputs.values()}) == 3,
             "QUALIFIED_PAIRWISE_JUNE_ROLES")
    elif stage == TRAIN_HEAD_SCORE:
        predecessor = q["previous_terminal"]
        inputs, metadata, parents = train_head.score_bindings(predecessor, q["capture_final"])
    elif stage == CROSS_JUNE_SCORE:
        predecessor = q["previous_terminal"]
        inputs, metadata, parents = cross_june.score_bindings(predecessor, q["capture_final"])
    elif stage == LEVEL_RANK:
        inputs, metadata, parents, predecessor = level_rank.bindings(q)
    elif stage == CENTERED_JUNE_SCORE:
        predecessor = q["previous_terminal"]
        inputs, metadata, parents = centered_june.score_bindings(predecessor, q["capture_final"])
    elif stage == BATCH_SUPPORT:
        inputs, metadata, parents, predecessor = batch_support_inputs()
    elif stage == GRADIENT:
        inputs, metadata, parents, predecessor = train_gradient_inputs()
    elif stage == ATTRIBUTE:
        from gx1.audit import native_m5_price_fact_causal_state_attribution_v1 as attribution

        inputs, metadata, parents, predecessor = attribution_inputs()
        attribution.prepare(inputs, metadata)
    else:
        inputs, metadata, parents, predecessor = capture_inputs()
    if stage == SCORE:
        from gx1.audit import native_m5_price_fact_later_score_work_v1 as compare

        inputs, metadata, parents, predecessor = score_metadata(inputs, metadata, parents, q)
        compare.prepare(inputs, metadata)
    elif stage == DATA:
        data.prepare(inputs, metadata)
    need(predecessor == q["previous_terminal"], "EXACT_PREDECESSOR")
    rows = (level_rank.ROWS if stage in (LEVEL_RANK, TRAIN_HEAD_SCORE, WHOLE_H1_SUPPORT)
            else centered_june.ROWS if stage in (CENTERED_JUNE_SCORE, CROSS_JUNE_SCORE, PAIRWISE_JUNE)
            else metadata["fit_statistics"]["rows"] if stage in (GRADIENT, BATCH_SUPPORT)
            else metadata["rows"] if stage == FIVE_SIDE_PRIOR_LEVEL else 28335)
    evaluation = {} if stage != PAIRWISE_JUNE else {"evaluation": {
        "primary": "within_UTC_week_pair_weighted_AUC_1440",
        "primary_baseline": "frozen_causal_persistence",
        "fixed_controls": ["all_five_leads", "conditional_NLL", "conditional_Brier", "frozen_TRAIN_prior",
                           "frozen_SCI005", "ordinary_frozen_head", "exclude_first_UTC_week_sensitivity",
                           "within_week_equal_persistence_score", "separate_EXACT_ZERO_UNKNOWN_QUIET"],
        "reused_development_only": True,
    }}
    return {"name": stage.name, "source_commit": q["source_commit"], "source_qualification": qualified,
            "sources": q["sources"], "previous_terminal": predecessor, "parents": list(parents),
            "inputs": inputs, "metadata": metadata, "output_root": str(stage.root), "output_names": [] if stage.output is None else [stage.output],
            "execution": {"class": "audit", "memory": "4G", "swap": "512M", "CUDA_VISIBLE_DEVICES": ""},
            "rows": rows,
            "maximum_invocations": 1, "fit_authorized": False, "TEST_authorized": False, **evaluation}


def lane_binding(policy, stage, binding, plan, *, active):
    current = policy["current_work"]
    work = current["direction_low_adverse_work"]
    lane = policy[stage.key]
    need(lane == work[stage.key] and lane["plan"] == binding and lane["execution_authorized"] is active
         and lane["state"] == ("ACTIVE" if active else "PREPARED")
         and type(lane["remaining_invocations"]) is int and lane["remaining_invocations"] == 1
         and lane["training_authorized"] is lane["research_fit_authorized"] is lane["TEST_authorized"]
         is work["TEST_authorized"] is False and lane["relaunch_allowed"] is False
         and all(policy.get(flag) is False for flag in readout.CLOSED_FLAGS)
         and current["latest_terminal"] == plan["previous_terminal"], "ONE_USE_POLICY")
    need(all(node["active_stage"] == (stage.key if active else None)
             and node["active_plan"] == (binding if active else None)
             and node["prepared_plan"] == (None if active else binding) for node in (current, work)), "EXACT_STAGE_OWNER")
    return lane


def bundle(stage, label, binding, refs):
    members = {host.typed(ref): ref for ref in refs}
    need(all(members[Path(ref["path"])] == ref for ref in refs) and members[stage.plan] == binding,
         "CONSISTENT_ARCHIVE_ROLES")
    for path, reference in members.items():
        if path.suffix == ".npz":
            need(label == "FINAL" and path == stage.root / stage.output, "ONLY_STAGE_FINAL_BINARY")
        else:
            need(path.suffix in {".json", ".py", ".sh", ".log"}
                 and (path.is_relative_to(host.REPO) or path.is_relative_to(host.EVIDENCE)
                      or reference == readout.PERSISTENCE_MANIFEST
                      or (stage in (WHOLE_H1_SUPPORT, FIVE_SIDE_PRIOR_LEVEL) and label == "SOURCE"
                          and reference in WHOLE_H1_PROVIDER_METADATA)), "ARCHIVE_SCOPE")
    return storage.write_local_archive(stage.name, stage.key, label, binding, members,
                                       archive.archive_paths(label, name=stage.name))


def freeze_forecast(stage, binding, claim, guard, inputs, metadata):
    from gx1.audit import native_m5_price_fact_later_score_work_v1 as compare

    early = {key: inputs[key] for key in ("later_capture", "causal_packet")}
    allowed = [ref["path"] for ref in early.values()]
    guard["active_inputs"] = allowed
    return publish_forecast(stage, binding, claim, guard, compare.forecast(early, metadata), allowed)


def publish_forecast(stage, binding, claim, guard, packet, allowed):
    import numpy as np

    from gx1.audit import native_m5_full_direction_study_v1 as npz

    guard["active_inputs"] = []
    need(set(guard["physical_payload_opens"]) == set(allowed)
         and not guard["denied_attempts"] and not FIREWALL["denied_attempts"], "ONLY_CAUSAL_FORECAST_INPUTS")
    forecast = npz._publish_direction_path_npz(stage.root, stage.output, packet)
    seal = host.publish(stage.root / "FORECAST.json", {
        "plan": binding, "claim": claim, "prediction": forecast, "rows": len(packet["issue_ns"]),
        "paths_before_outcomes": list(guard["physical_payload_opens"]),
        "outcome_payload_opens": 0, "observed_utc": host.stamp(),
    })
    sealed = host.read(seal)
    prediction = sealed["prediction"]
    need(sealed["claim"] == claim and sealed["plan"] == binding and prediction == forecast
         and host.file_ref(stage.root / stage.output) == prediction["arrays"], "SEALED_FORECAST")
    with np.load(stage.root / stage.output, allow_pickle=False) as archive:
        need(len(archive.files) == len(packet) and set(archive.files) == set(packet), "EXACT_FROZEN_ARMS")
        persisted = {key: archive[key] for key in archive.files}
    need(npz._direction_path_npz_array_headers(persisted) == prediction["array_headers"]
         and not guard["denied_attempts"] and not FIREWALL["denied_attempts"]
         and set(guard["physical_payload_opens"]) == set(allowed) | {str(stage.root / stage.output)},
         "FORECAST_BITS_VERIFIED_BEFORE_OUTCOMES")
    return seal, prediction, persisted


def cross_score_work(inputs, metadata, guard):
    import numpy as np

    from gx1.audit import native_m5_price_fact_centered_up_cross_scores_v1 as scores
    from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected

    forecast_path = inputs["cross"]["path"]
    guard["active_inputs"] = [forecast_path]
    packet = decode_selected(inputs["cross"], metadata["cross_headers"], scores.PACKET_KEYS)
    need(set(guard["physical_payload_opens"]) == {forecast_path}, "CROSS_FORECAST_BEFORE_OUTCOME")
    sealed = host.read(metadata["persistence_forecast"])
    persistence = np.asarray(sealed["up_logit_float32"], dtype=np.float32)
    need(binary.digest(persistence) == sealed["up_logit_sha256"]
         and tuple(sealed["lead_minutes"]) == centered_june.LEADS and sealed["june_outcome_rows_read"] == 0,
         "CROSS_FROZEN_CAUSAL_PERSISTENCE")
    guard["active_inputs"] = [inputs["truth"]["path"]]
    truth = decode_selected(inputs["truth"], metadata["truth_headers"], scores.TRUTH_KEYS)
    report = scores.score(packet, truth, persistence)
    previous = host.read(metadata["june_comparison"])["score"]["conditional_side"]
    level = host.read(metadata["level_rank_comparison"])["diagnostic"]["June"]["within_week_equal_persistence_score"]
    diagonal = (("sci_head_sci_hidden", "sci005"), ("centered_head_centered_hidden", "centered_up"))
    for lead, cell in report["per_lead"].items():
        whole = previous["per_lead"][lead]
        weekly = previous["within_week_AUC"]["per_lead"][lead]
        equal = level[lead]
        need(cell["pooled"]["comparable_pairs"] == whole["support"]["comparable_pairs"]
             and cell["within_week"]["comparable_pairs"] == weekly["comparable_pairs"]
             and cell["within_week_equal_persistence_score"]["comparable_pairs"] == equal["comparable_pairs"]
             and all(cell["pooled"]["arms"][arm] == whole["arms"][old]["AUC"]
                     and cell["within_week"]["arms"][arm] == weekly["arms"][old]
                     and cell["within_week_equal_persistence_score"]["arms"][arm] == equal["arms"][old]
                     for arm, old in diagonal), "CROSS_EXACT_ARCHIVED_DIAGONAL_AUC")
        need(all(cell["support"][key] == whole["support"][key] for key in ("DOWN", "UP", "EXACT_ZERO", "UNKNOWN")),
             "CROSS_EXACT_ARCHIVED_OUTCOME_SUPPORT")
    return {**report, "historical_diagonal_scores_exact": True}


def train_head_score_work(inputs, metadata, guard):
    import numpy as np

    from gx1.audit import native_m5_price_fact_centered_up_train_head_scores_v1 as scores
    from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected

    forecast = inputs["head_forecast"]
    guard["active_inputs"] = [forecast["path"]]
    packet = decode_selected(forecast, metadata["head_forecast_headers"],
                             ("issue_ns", "source_rows", "sci_head_sci_hidden", "centered_head_sci_hidden"))
    need(set(guard["physical_payload_opens"]) == {forecast["path"]}, "TRAIN_HEAD_FORECAST_BEFORE_OUTCOME")
    guard["active_inputs"] = [inputs["train_truth"]["path"]]
    truth = decode_selected(inputs["train_truth"], metadata["train_truth_headers"],
                            ("issue_ns", "source_rows", "net_change_bps", "net_price_known"))
    for key in ("net_change_bps", "net_price_known"):
        truth[key] = np.ascontiguousarray(truth[key][:, level_rank.COLUMNS])
    report = scores.score(packet, truth, host.read(metadata["price_statistics"]))
    scores.require_sci005_replay(report, host.read(metadata["level_rank_comparison"])["diagnostic"]["TRAIN"])
    return {**report, "archived_sci005_scores_exact": True}


def pairwise_june_work(stage, binding, claim, plan, guard):
    from gx1.audit import native_m5_price_fact_pairwise_up_june_scores_v1 as scores
    from gx1.audit import native_m5_price_fact_pairwise_up_june_worker_v1 as pairwise
    from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected

    inputs, metadata = plan["inputs"], plan["metadata"]
    early = {key: inputs[key] for key in ("june_hidden", "sci005_forecast")}
    packet, measured = pairwise.forecast(early, metadata, guard)
    allowed = [ref["path"] for ref in early.values()]
    seal, output, persisted = publish_forecast(stage, binding, claim, guard, packet, allowed)
    truth_ref = inputs["june_truth"]
    guard["active_inputs"] = [truth_ref["path"]]
    truth = decode_selected(truth_ref, metadata["june_truth_headers"],
                            ("issue_ns", "source_rows", "net_change_bps", "net_price_known"))
    guard["active_inputs"] = []
    reference = host.read(metadata["archived_june"])["score"]
    equal = host.read(metadata["archived_equal_persistence"])["diagnostic"]["June"]["within_week_equal_persistence_score"]
    persistence = persisted.pop("persistence")
    report = scores.score(persisted, truth, persistence, fit_statistics=metadata["fit_statistics"],
                          archived_june=reference, archived_equal_persistence=equal)
    need(report["rows"] == measured["rows"] == plan["rows"]
         and report["historical_reference_replay_exact"] is report["historical_equal_persistence_replay_exact"] is True
         and report["primary"]["lead_minutes"] == 1440
         and report["primary"]["metric"] == plan["evaluation"]["primary"].removesuffix("_1440")
         and measured["head_affine_calls"] == 126 and measured["packets"] == 63 and measured["tail_rows"] == 72
         and measured["fit_calls"] == measured["NN_forwards"] == measured["optimizer_updates"]
         == measured["optimizer_constructions"] == measured["june_outcome_arrays_decoded"] == 0
         and measured["test_data_used"] is report["test_data_used"] is False, "EXACT_PAIRWISE_JUNE_REPLAY")
    return {"forecast": seal, "prediction": output, "score": report, "measured": measured, "NN_forwards": 0}


def execute(stage, binding, plan, policy_ref, cap, guard):
    from gx1.audit import native_m5_full_direction_study_v1 as npz

    stage.root.mkdir()
    claim = host.publish(stage.root / "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": cap,
                                                     "observed_utc": host.stamp(), "remaining_invocations": 0})
    terminal = {"plan": binding, "claim": claim, "remaining_invocations": 0, "relaunch_allowed": False,
                "test_data_used": False}
    start = time.monotonic()
    try:
        guard["enabled"] = True
        inputs, metadata = plan["inputs"], plan["metadata"]
        if stage == DATA:
            from gx1.audit import native_m5_price_fact_later_persistence_work_v1 as data

            packet, proof = data.materialize(inputs, metadata)
            need(proof["rows"] == plan["rows"] and proof["test_data_used"] is False
                 and proof["forward_endpoint_lookups"] == proof["outcome_rows_read"] == proof["fit_calls"] == 0
                 and proof["last_close_ns"] == proof["requested_through_ns"] == proof["last_issue_ns"]
                 and proof["capture_members_decoded"] == ["issue_ns", "source_rows"], "CAUSAL_PACKET_WITHOUT_OUTCOMES")
            output = npz._publish_direction_path_npz(stage.root, stage.output, packet)
            body = {"packet": output, "causal_proof": proof, "forward_price_lookups": proof["forward_endpoint_lookups"]}
        elif stage == SCORE:
            from gx1.audit import native_m5_price_fact_later_score_work_v1 as compare

            seal, output, packet = freeze_forecast(stage, binding, claim, guard, inputs, metadata)
            guard["active_inputs"] = [inputs["native_close"]["path"]]
            report = compare.score({"native_close": inputs["native_close"]}, metadata, packet)
            need(report["rows"] == plan["rows"] and report["test_data_used"] is False
                 and report["fit_calls"] == report["optimizer_updates"] == 0
                 and report["axis_proof"] == metadata["capture_axis"]
                 and set(report["pooled"]) == set(compare.UP_ARMS) | {"full_prior"}, "EXACT_PAIRED_SCORE")
            body = {"forecast": seal, "prediction": output, "score": report}
        elif stage == ATTRIBUTE:
            from gx1.audit import native_m5_price_fact_causal_state_attribution_v1 as attribution

            guard["active_inputs"] = [inputs["forecast"]["path"]]
            forecasts = attribution.prepare_forecast(inputs["forecast"], metadata)
            need(set(guard["physical_payload_opens"]) == {inputs["forecast"]["path"]}
                 and not guard["denied_attempts"] and not FIREWALL["denied_attempts"], "CONSUMED_FORECAST_ONLY")
            guard["active_inputs"] = [inputs["native_close"]["path"]]
            report = attribution.attribute(inputs["native_close"], metadata, forecasts)
            need(report["rows"] == plan["rows"] and report["fit_calls"] == report["optimizer_updates"] == 0
                 and report["test_data_used"] is False, "EXACT_STATE_ATTRIBUTION")
            body = {"attribution": report}
        elif stage == CENTERED_JUNE_SCORE:
            report = centered_june.score_work(inputs, metadata, guard)
            need(report["rows"] == plan["rows"] and report["test_data_used"] is False
                 and report["fit_calls"] == report["optimizer_updates"] == 0
                 and report["historical_reference_replay_exact"] is True, "EXACT_CENTERED_JUNE_SCORE")
            body = {"score": report, "capture": metadata["candidate_capture"], "NN_forwards": 0}
        elif stage == PAIRWISE_JUNE:
            body = pairwise_june_work(stage, binding, claim, plan, guard)
        elif stage == TRAIN_HEAD_SCORE:
            report = train_head_score_work(inputs, metadata, guard)
            need(report["rows"] == plan["rows"] and report["archived_sci005_scores_exact"] is True,
                 "EXACT_TRAIN_HEAD_SCORE")
            body = {"score": report, "capture": metadata["candidate_capture"], "NN_forwards": 0, "TRAIN_only": True}
        elif stage == CROSS_JUNE_SCORE:
            report = cross_score_work(inputs, metadata, guard)
            need(report["rows"] == plan["rows"] and report["historical_diagonal_scores_exact"] is True,
                 "EXACT_CROSS_JUNE_SCORE")
            body = {"score": report, "capture": metadata["candidate_capture"], "NN_forwards": 0}
        elif stage == LEVEL_RANK:
            report = level_rank.run(inputs, metadata, guard, stage.root, binding, claim)
            need(report["rows_TRAIN"] == plan["rows"] and report["rows_June"] == centered_june.ROWS
                 and report["june_original_scores_replayed"] is True and report["test_data_used"] is False
                 and report["forward_calls"] == report["fit_calls"] == report["optimizer_updates"] == 0,
                 "EXACT_PAIRED_LEVEL_RANK")
            body = {"diagnostic": report, "NN_forwards": 0}
        elif stage == FIVE_SIDE_PRIOR_LEVEL:
            from gx1.audit import native_m5_five_side_prior_level_v1 as five_level

            report = five_level.run(inputs, metadata, guard, stage.root, binding, claim)
            need(report["rows"] == plan["rows"] and report["fit_calls"] == report["NN_forwards"] == 0
                 and report["outcome_opened_after_forecast_seal"] is True and report["test_data_used"] is False,
                 "EXACT_FIVE_SIDE_PRIOR_LEVEL")
            body = {"diagnostic": report, "TRAIN_only": True, "NN_forwards": 0}
        elif stage == WHOLE_H1_SUPPORT:
            from gx1.audit import native_m5_price_fact_whole_h1_support_v1 as whole_h1

            report = whole_h1.measure(inputs, metadata, guard)
            need(report["rows"] == plan["rows"] and report["test_data_used"] is False
                 and report["tf_index"] == 2 and report["target_mask"] == "state__side_known"
                 and report["fit_calls"] == report["model_forwards"] == report["optimizer_updates"]
                 == report["score_calls"] == 0, "EXACT_WHOLE_H1_TRAIN_SUPPORT")
            body = {"whole_h1_support": report, "TRAIN_only": True, "NN_forwards": 0,
                    "model_or_checkpoint_opens": 0}
        elif stage == GRADIENT:
            body = {"gradient": measure_train_gradient(inputs, metadata), "TRAIN_only": True,
                    "NN_forwards": 0, "model_or_checkpoint_opens": 0}
        else:
            body = {"batch_support": measure_batch_support(inputs, metadata), "TRAIN_only": True,
                    "NN_forwards": 0, "model_or_checkpoint_opens": 0}
        guard["enabled"] = False
        expected = {ref["path"] for ref in plan["inputs"].values()}
        expected.update(str(stage.root / name) for name in plan["output_names"])
        need(set(guard["physical_payload_opens"]) == expected and not guard["denied_attempts"]
             and not FIREWALL["denied_attempts"] and host.file_ref(host.POLICY) == policy_ref
             and plan == plan_document(stage), "EXACT_PAYLOAD_AND_SOURCE_BOOKENDS")
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        need(0 < peak <= cap["memory_max"], "VERIFIED_CGROUP_PEAK")
        result = host.publish(stage.root / "RESULT.json", {
            **body, "plan": binding, "claim": claim, "fit_calls": 0, "optimizer_updates": 0, "test_data_used": False,
            "reused_development_only": stage not in (GRADIENT, BATCH_SUPPORT, TRAIN_HEAD_SCORE, WHOLE_H1_SUPPORT, FIVE_SIDE_PRIOR_LEVEL), "payload": guard, "peak_memory_bytes": peak,
            "elapsed_seconds": time.monotonic() - start,
        })
    except BaseException as exc:
        guard["enabled"] = False
        host.publish(stage.root / "TERMINAL.json", {
            **terminal, "status": "FAILED_CONSUMED", "exit_code": 1, "error_type": type(exc).__name__,
            "error": str(exc), "payload": guard,
        })
        raise
    return host.publish(stage.root / "TERMINAL.json", {
        **terminal, "status": "COMPLETE", "exit_code": 0, "source_unchanged": True, "result": result,
    })


def finish(stage, binding, policy_ref, lane, guard):
    terminal_ref = host.file_ref(stage.root / "TERMINAL.json")
    terminal = host.read(terminal_ref)
    claim = host.read(terminal["claim"])
    need(terminal["plan"] == claim["plan"] == binding and claim["policy"] == policy_ref
         and terminal["remaining_invocations"] == 0 and terminal["test_data_used"] is False
         and terminal["status"] in ("COMPLETE", "FAILED_CONSUMED"), "EXACT_FINAL_TERMINAL")
    refs = [binding, terminal_ref, terminal["claim"], policy_ref, lane["preflight"], lane["SOURCE_backup"],
            host.file_ref(stage.log)]
    if terminal["status"] == "COMPLETE":
        result = host.read(terminal["result"])
        refs.append(terminal["result"])
        if stage.output is not None:
            output = result["packet" if stage == DATA else "prediction"]["arrays"]
            need(output["path"] == str(stage.root / stage.output), "EXACT_FINAL_OUTPUT")
            refs.append(output)
    if stage == LEVEL_RANK:
        for key, file in (("train_level", level_rank.LEVEL_SEAL), ("june_adjustment", level_rank.JUNE_SEAL)):
            path = stage.root / file
            if terminal["status"] == "COMPLETE" or path.is_file():
                seal = host.file_ref(path)
                records = host.read(seal, path)
                need(records["claim"] == terminal["claim"] and records["plan"] == binding
                     and (terminal["status"] != "COMPLETE" or result["diagnostic"][key] == seal),
                     "EXACT_FINAL_LEVEL_RANK_SEAL")
                refs.append(seal)
    if stage == FIVE_SIDE_PRIOR_LEVEL:
        from gx1.audit import native_m5_five_side_prior_level_v1 as five_level

        for key, file in (("level", five_level.LEVEL_SEAL), ("forecast", five_level.FORECAST_SEAL)):
            path = stage.root / file
            if terminal["status"] == "COMPLETE" or path.is_file():
                seal = host.file_ref(path)
                records = host.read(seal, path)
                need(records["claim"] == terminal["claim"] and records["plan"] == binding
                     and (terminal["status"] != "COMPLETE" or result["diagnostic"][key] == seal),
                     "EXACT_FINAL_FIVE_SIDE_LEVEL_SEAL")
                refs.append(seal)
    seal_path = stage.root / "FORECAST.json"
    if stage in (SCORE, PAIRWISE_JUNE) and (terminal["status"] == "COMPLETE" or seal_path.is_file()):
        seal = host.file_ref(seal_path)
        forecast = host.read(seal)
        need(forecast["claim"] == terminal["claim"] and forecast["plan"] == binding
             and (terminal["status"] != "COMPLETE" or result["forecast"] == seal), "EXACT_FINAL_FORECAST")
        refs.extend((seal, forecast["prediction"]["arrays"]))
    elif stage == PAIRWISE_JUNE and (stage.root / stage.output).is_file():
        guard.update(enabled=True, active_inputs=[])
        refs.append(host.file_ref(stage.root / stage.output))
    guard.update(enabled=True, active_inputs=[])
    return bundle(stage, "FINAL", binding, refs)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage", choices=tuple(STAGES))
    parser.add_argument("phase", choices=("plan", "SOURCE", "preflight", "run", "FINAL"))
    args = parser.parse_args()
    stage, phase = STAGES[args.stage], args.phase
    need(Path(sys.executable).absolute() == host.REPO / ".venv/bin/python", "CANONICAL_PYTHON")
    cap = host.capped()
    if phase == "plan":
        binary._price_fact_dev_payload_guard({"inputs": {}, "output_root": str(stage.root), "output_names": []})
        result = host.publish(stage.plan, plan_document(stage))
    else:
        binding = host.file_ref(stage.plan)
        plan = host.read(binding, stage.plan)
        guard = binary._price_fact_dev_payload_guard(plan)
        need(plan == plan_document(stage), "EXACT_PLAN_REBUILD")
        policy_ref = host.file_ref(host.POLICY)
        lane = lane_binding(host.read(policy_ref), stage, binding, plan, active=phase in ("run", "FINAL"))
        if phase == "SOURCE":
            result = bundle(stage, phase, binding, [binding, plan["source_qualification"],
                                                    *plan["sources"], *plan["parents"]])
        elif phase == "FINAL":
            result = finish(stage, binding, policy_ref, lane, guard)
        else:
            need(not stage.root.exists() and not stage.root.is_symlink(), "FRESH_ONE_USE_STAGE")
            archive.archive_verified(lane["SOURCE_backup"], binding, "SOURCE", name=stage.name)
            need(not guard["physical_payload_opens"] and not guard["denied_attempts"]
                 and not FIREWALL["denied_attempts"], "ZERO_BINARY_PREFLIGHT")
            if phase == "preflight":
                result = host.publish(stage.preflight, {"plan": binding, "status": "READY", "execution": cap,
                                                        "physical_payload_opens": {}, "test_data_used": False})
            else:
                proof = host.read(lane["preflight"], stage.preflight)
                need(proof["plan"] == binding and proof["status"] == "READY" and proof["physical_payload_opens"] == {},
                     "PREFLIGHT_BOUND_TO_PLAN")
                result = execute(stage, binding, plan, policy_ref, cap, guard)
    print(result, flush=True)


if __name__ == "__main__":
    main()
