"""One-use stages for the frozen AUX0 readout and matched references."""

import argparse
import os
from pathlib import Path
import sys
import time

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    if not sys.dont_write_bytecode or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("AUX0_READER_EXACT_CPU_PROCESS")
    FIREWALL = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_h1_linear_host_v1 as boot_owner
from gx1.audit import native_m5_h1_m5_context_v1 as archive
from gx1.audit import native_m5_price_fact_frozen_eval_v1 as binary_owner
from gx1.audit import native_m5_price_fact_frozen_side_readout_work_v1 as worker
from gx1.audit import native_m5_price_fact_order_host_v1 as host
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution

BOOT = boot_owner.AUX0_SIDE_READOUT_FIT_BOOT
OFFSET_BOOT = boot_owner.AUX0_PERSISTENCE_OFFSET_FIT_BOOT
PAIRWISE_BOOT = boot_owner.PAIRWISE_UP_FIT_BOOT
FIT_BOOTS = {"fit": BOOT, "offset_fit": OFFSET_BOOT, "pairwise_fit": PAIRWISE_BOOT}
PAIRWISE_FORECAST = "TRAIN_FORECAST.npz"
PAIRWISE_HEADS = "FROZEN_HEADS.json"
PAIRWISE_ARCHIVED_TRAIN = {
    "path": str(host.EVIDENCE / "M5_PRICE_FACT_AUX0_CENTERED_UP_TRAIN_HEAD_SCORE_20261216_001" / "RESULT.json"),
    "sha256": "7974d396fe61e07188657261f338b2e334ff772f9789eac148f16f9249a61f06",
}
NAMES = {
    "fit": BOOT.name,
    "score": "M5_PRICE_FACT_AUX0_SIDE_READOUT_SCORE_20261215_001",
    "persistence": "M5_PRICE_FACT_AUX0_TRAIN_PERSISTENCE_20261215_001",
    "persistence_dev": "M5_PRICE_FACT_AUX0_PERSISTENCE_JUNE_DEV_20261215_001",
    "offset_fit": OFFSET_BOOT.name,
    "pairwise_fit": PAIRWISE_BOOT.name,
    "offset_dev": "M5_PRICE_FACT_AUX0_PERSISTENCE_OFFSET_JUNE_DEV_20261215_001",
}
PARENT_NAME = Path(BOOT.previous_terminal["path"]).parent.name
PARENT_FINAL = {"path": str(archive.archive_paths("FINAL", name=PARENT_NAME)[2]),
                "sha256": "002298505b3675d74ee5d8dd7107db609fe1dc672baf7d4928cb1c4ecd836b5a"}
SOURCE_PATHS = (
    "gx1/audit/native_m5_price_fact_frozen_side_readout_run_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_side_readout_work_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_side_readout_v1.py",
    "gx1/audit/native_m5_price_fact_order_scores_v1.py",
    "gx1/audit/native_m5_five_tf_history_order_v1.py",
    "gx1/audit/native_m5_five_tf_feature_residual_model_v1.py",
    "gx1/audit/native_m5_low_adverse_data_v1.py",
    "gx1/audit/native_m5_price_fact_frozen_eval_v1.py",
    "gx1/audit/native_m5_h1_linear_host_v1.py",
    "gx1/audit/native_m5_aux0_codex_identity_261212_v1.py",
    "gx1/audit/native_m5_aux0_defender_identity_261110_v1.py",
    "gx1/audit/native_m5_price_fact_order_codex_identity_v1.py",
    "gx1/audit/native_m5_h1_m5_context_v1.py",
    "gx1/audit/native_m5_price_fact_order_host_v1.py",
    "gx1/contracts/native_m5_price_fact_targets_v1.py",
    "gx1/contracts/gx1_capped_execution_v1.py",
    "gx1/contracts/native_m5_direction_io_firewall_v1.py",
    "scripts/gx1_capped_run.sh",
    "tests/test_native_m5_price_fact_frozen_side_readout_work_v1.py",
)
PERSISTENCE_SOURCE_PATHS = (
    "gx1/audit/build_native_m5_direction_targets_v1.py",
    "gx1/contracts/entry_model_native_input_normalization_v1.py",
    "gx1/contracts/market_state_five_endpoint_contract_v1.py",
    "gx1/contracts/xau_tape_provenance_v1.py",
    "gx1/audit/native_m5_price_fact_persistence_v1.py",
    "gx1/audit/native_m5_price_fact_persistence_work_v1.py",
    "tests/test_native_m5_price_fact_persistence_v1.py",
    "tests/test_native_m5_price_fact_persistence_work_v1.py",
)
PERSISTENCE_DEV_SOURCE_PATHS = (
    "gx1/audit/native_m5_price_fact_data_v1.py",
    "gx1/audit/native_m5_price_fact_persistence_dev_work_v1.py",
    "tests/test_native_m5_price_fact_persistence_dev_work_v1.py",
)
OFFSET_SOURCE_PATHS = (
    "gx1/audit/native_m5_price_fact_persistence_offset_work_v1.py",
    "tests/test_native_m5_price_fact_persistence_offset_work_v1.py",
)
PAIRWISE_SOURCE_PATHS = (
    "gx1/audit/native_m5_price_fact_pairwise_up_math_v1.py",
    "gx1/audit/native_m5_price_fact_pairwise_up_worker_v1.py",
    "gx1/audit/native_m5_price_fact_pairwise_up_scores_v1.py",
    "gx1/audit/native_m5_price_fact_centered_up_train_head_inputs_v1.py",
    "gx1/audit/native_m5_price_fact_centered_up_cross_inputs_v1.py",
    "gx1/audit/native_m5_price_fact_centered_up_june_inputs_v1.py",
    "gx1/audit/native_m5_price_fact_centered_up_june_scores_v1.py",
    "gx1/audit/native_m5_price_fact_centered_up_train_head_scores_v1.py",
    "gx1/audit/native_m5_price_fact_centered_up_level_rank_v1.py",
    "gx1/audit/native_future_state_accuracy_bias_metrics_v1.py",
    "gx1/audit/native_m5_full_direction_study_v1.py",
    "gx1/audit/native_m5_price_fact_persistence_v1.py",
    "gx1/audit/native_m5_price_fact_train_up_gradient_v1.py",
    "gx1/audit/qualify_native_m5_full_gc_direction_v1.py",
    "gx1/contracts/native_m5_price_fact_execution_v1.py",
    "gx1/contracts/native_m5_price_fact_objective_v1.py",
    "gx1/contracts/native_m5_price_fact_order_execution_v1.py",
    "gx1/contracts/market_state_five_endpoint_contract_v1.py",
    "tests/test_native_m5_price_fact_pairwise_up_math_v1.py",
    "tests/test_native_m5_price_fact_pairwise_up_worker_v1.py",
    "tests/test_native_m5_price_fact_pairwise_up_scores_v1.py",
)
OFFSET_PARENT_FINAL = {
    "path": str(archive.archive_paths("FINAL", name=NAMES["persistence_dev"])[2]),
    "sha256": "581d29e195baa8bf95fbb9e99b2f2ce190e249b9b0e0d607ee617e28d3d73665",
}
OFFSET_FORECAST = {
    "path": str(host.EVIDENCE / NAMES["persistence_dev"] / "FORECAST.json"),
    "sha256": "7b10086e10c3b1c071f45efabf5c7acf922601a6f6e02c778f8de150df788d0a",
}
PERSISTENCE_DEV_PARENT = {
    "path": str(host.EVIDENCE / NAMES["persistence"] / "TERMINAL.json"),
    "sha256": "214f78097037688f74d94c9d74d1a96b25b03fd0825dd304c847ca1f84038def",
}
PERSISTENCE_DEV_FINAL = {
    "path": str(archive.archive_paths("FINAL", name=NAMES["persistence"])[2]),
    "sha256": "b867e697d9914e9605aba2ebfdf29e4b3048846134ba16f22745e084b5c5da67",
}
PERSISTENCE_SCORE_PARENT = {
    "path": str(host.EVIDENCE / NAMES["score"] / "TERMINAL.json"),
    "sha256": "4908582725c86d9c23db56bc28fb7887b11e7017ec14b3fbc1a9bd61ab906169",
}
PERSISTENCE_SCORE_FINAL = {
    "path": str(archive.archive_paths("FINAL", name=NAMES["score"])[2]),
    "sha256": "9a70b2a37901346c69b62cd4bfe53e0ad7eae028b27822a635b384a8684edf55",
}
PERSISTENCE_TASK = {
    "path": str(host.EVIDENCE / "M5_PRICE_FACT_FULL_DAY_DATA_20261210_001" / "PRICE_FACT_TASK_CONTRACT.json"),
    "sha256": "477f23bc8168d340a5baca0d758947be17fd755aa623681d0539e76597e166bb",
}
PERSISTENCE_STATS = {
    "path": str(host.EVIDENCE / "M5_PRICE_FACT_FULL_DAY_DATA_20261210_001" / "PRICE_FACT_FIT_STATISTICS.json"),
    "sha256": "779b55de5bd9e456242c28e5c727055c907b3b9540b108321dffddaaa7ffbea2",
}
PERSISTENCE_MANIFEST = {
    "path": "/home/andre2/GX1_DATA/data/native_xau/XAU_M5_NATIVE_2009_20260701_PAIR_WEEKCLOSED_20260927/MANIFEST.json",
    "sha256": "ca0012e5e30f7808876d666fe4d32e3fb873fddb6fc6178bd47b97eb89194cca",
}
PERSISTENCE_NORMALIZATION = {
    "path": "/home/andre2/GX1_RUNS/NATIVE_M5_TECHNICAL_ONLY_CACHE_20261129_001/NORMALIZATION.json",
    "sha256": "d9483e66e2db7575feb237aa2d3479216aa512938a43d242629a333b73f01157",
}
CLOSED_FLAGS = (*host.FLAGS, "tf32_allowed")


def require(ok, detail):
    if not ok:
        raise ValueError("AUX0_READER_" + detail)


def path(stage, suffix=""):
    return host.EVIDENCE / (NAMES[stage] + suffix)


def source_refs(stage="fit"):
    leaves = SOURCE_PATHS
    if stage == "pairwise_fit":
        leaves += PAIRWISE_SOURCE_PATHS
    if stage in ("persistence", "persistence_dev", "offset_fit", "offset_dev"):
        leaves += PERSISTENCE_SOURCE_PATHS
    if stage in ("persistence_dev", "offset_fit", "offset_dev"):
        leaves += PERSISTENCE_DEV_SOURCE_PATHS
    if stage in ("offset_fit", "offset_dev"):
        leaves += OFFSET_SOURCE_PATHS
    return [host.file_ref(host.REPO / leaf) for leaf in leaves]


def qualification(stage="fit"):
    if stage == "pairwise_fit":
        dest = PAIRWISE_BOOT.qual_path
    elif stage in ("offset_fit", "offset_dev"):
        dest = OFFSET_BOOT.qual_path
    else:
        dest = path(stage, "_SOURCE_QUALIFICATION.json") if stage in ("persistence", "persistence_dev") else BOOT.qual_path
    ref = host.file_ref(dest)
    value = host.read(ref, dest)
    host.head_clear(value["source_commit"])
    require(value["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
            and value["real_models_or_data_loaded"] is False and value["cases_passed"] > 0
            and value["sources"] == source_refs(stage), "EXACT_QUALIFICATION")
    return ref, value


def capture_parent():
    terminal = host.read(BOOT.previous_terminal)
    require(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
            and terminal["test_data_used"] is False and terminal["source_unchanged"] is True, "CAPTURE_PARENT")
    archive.archive_verified(PARENT_FINAL, terminal["plan"], "FINAL", name=PARENT_NAME)
    result, plan = host.read(terminal["result"]), host.read(terminal["plan"])
    m = result["measured"]
    require(result["plan"] == terminal["plan"] and result["claim"] == terminal["claim"]
            and m["exact_archived_june_cuda_logits"] is True and m["updates"] == m["fit_calls"] == m["june_outcome_arrays_decoded"] == 0
            and result["test_data_used"] is False and m["june_archive_logits_checked_rows"] == 6024, "LABEL_FREE_CAPTURE")
    return terminal, result, plan


def fit_parent():
    terminal_ref = host.file_ref(path("fit") / "TERMINAL.json")
    terminal = host.read(terminal_ref)
    final = host.file_ref(archive.archive_paths("FINAL", name=NAMES["fit"])[2])
    archive.archive_verified(final, terminal["plan"], "FINAL", name=NAMES["fit"])
    require(terminal["status"] == "COMPLETE" and terminal["test_data_used"] is False
            and terminal["exit_code"] == 0 and terminal["remaining_invocations"] == 0, "COMPLETED_FROZEN_FIT")
    frozen = host.read(terminal["result"], path("fit") / "FROZEN_FIT.json")
    require(frozen["plan"] == terminal["plan"] and frozen["claim"] == terminal["claim"]
            and frozen["fit_calls"] == 1 and frozen["june_outcome_rows"] == 0
            and frozen["test_data_used"] is False, "FIT_FROZEN_BEFORE_JUNE")
    return {"terminal": terminal_ref, "frozen_fit": terminal["result"], "final": final}


def persistence_plan():
    from gx1.audit import native_m5_price_fact_persistence_work_v1 as persistence

    qualified, q = qualification("persistence")
    terminal = host.read(PERSISTENCE_SCORE_PARENT)
    require(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
            and terminal["remaining_invocations"] == 0 and terminal["test_data_used"] is False,
            "PERSISTENCE_COMPLETED_SCORE_PARENT")
    archive.archive_verified(PERSISTENCE_SCORE_FINAL, terminal["plan"], "FINAL", name=NAMES["score"])
    fitted = fit_parent()
    score = host.read(terminal["plan"])
    fit_plan_ref = host.read(fitted["terminal"])["plan"]
    fit_plan = host.read(fit_plan_ref)
    task = host.read(PERSISTENCE_TASK)
    stats = host.read(PERSISTENCE_STATS)
    refs = task["source_refs"]
    cert_ref = refs["price_fact_target_certificate"]
    cert = host.read(cert_ref)
    require(score["fit"] == fitted and fit_plan["metadata"]["fit_statistics"] == stats
            and fit_plan["inputs"]["train_truth"] == refs["price_fact_target_arrays"] == cert["target_arrays"]
            and PERSISTENCE_TASK in fit_plan["parents"] and PERSISTENCE_STATS in fit_plan["parents"]
            and refs["native_source"] == PERSISTENCE_MANIFEST, "PERSISTENCE_EXACT_TRAIN_LINEAGE")
    inputs = {"train_truth": cert["target_arrays"]}
    metadata = {
        "native_manifest_ref": PERSISTENCE_MANIFEST,
        "native_manifest": host.read(PERSISTENCE_MANIFEST),
        "normalization": host.read(PERSISTENCE_NORMALIZATION),
        "price_fact_target_certificate": cert,
        "price_fact_task_contract": task,
        "price_fact_fit_statistics": stats,
    }
    persistence.prepare(inputs, metadata)
    return {
        "name": NAMES["persistence"], "stage": "persistence", "source_commit": q["source_commit"],
        "qualification": qualified, "sources": q["sources"],
        "parents": [PERSISTENCE_SCORE_PARENT, PERSISTENCE_SCORE_FINAL, terminal["plan"], *fitted.values(),
                    fit_plan_ref, PERSISTENCE_TASK, PERSISTENCE_STATS, cert_ref,
                    PERSISTENCE_MANIFEST, PERSISTENCE_NORMALIZATION],
        "previous_terminal": PERSISTENCE_SCORE_PARENT,
        "output_root": str(path("persistence")), "output_names": [], "maximum_invocations": 1,
        "native_training_authorized": False, "test_data_used": False, "research_fit_calls": 0,
        "reference_materializations": 1, "inputs": inputs, "metadata": metadata,
    }


def persistence_dev_plan():
    from gx1.audit import native_m5_price_fact_persistence_dev_work_v1 as dev

    qualified, q = qualification("persistence_dev")
    terminal = host.read(PERSISTENCE_DEV_PARENT)
    archive.archive_verified(PERSISTENCE_DEV_FINAL, terminal["plan"], "FINAL", name=NAMES["persistence"])
    result = host.read(terminal["result"], path("persistence") / "RESULT.json")
    require(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
            and terminal["remaining_invocations"] == 0 and terminal["test_data_used"] is False
            and result["plan"] == terminal["plan"] and result["claim"] == terminal["claim"]
            and result["reference_materializations"] == 1 and result["fit_calls"] == result["june_outcome_rows"] == 0
            and result["optimizer_updates"] == 0 and result["test_data_used"] is False,
            "PERSISTENCE_DEV_EXACT_FROZEN_PARENT")
    parent = host.read(terminal["plan"])
    score_terminal = host.read(PERSISTENCE_SCORE_PARENT)
    archive.archive_verified(PERSISTENCE_SCORE_FINAL, score_terminal["plan"], "FINAL", name=NAMES["score"])
    score_plan = host.read(score_terminal["plan"])
    comparison = host.read(score_terminal["result"])
    require(parent["previous_terminal"] == PERSISTENCE_SCORE_PARENT and score_terminal["status"] == "COMPLETE"
            and score_terminal["exit_code"] == 0 and score_terminal["test_data_used"] is False
            and comparison["june_outcome_rows"] == 6024 and comparison["fit_calls"] == 0
            and comparison["test_data_used"] is False
            and comparison["plan"] == score_terminal["plan"] and comparison["claim"] == score_terminal["claim"]
            and score_plan["metadata"]["fit_statistics"] == parent["metadata"]["price_fact_fit_statistics"],
            "PERSISTENCE_DEV_PAIRED_SCORE_LINEAGE")
    manifest = host.read(PERSISTENCE_MANIFEST)
    part = Path(PERSISTENCE_MANIFEST["path"]).parent / "year=2026" / "part-000.parquet"
    inputs = {
        "native_close": {"path": str(part), "sha256": manifest["year_sha256"]["year=2026"]},
        "june_original": score_plan["inputs"]["june_original"],
        "june_truth": score_plan["inputs"]["june_truth"],
    }
    metadata = {
        "native_manifest_ref": PERSISTENCE_MANIFEST, "native_manifest": manifest,
        "fit_statistics": score_plan["metadata"]["fit_statistics"], "frozen_persistence": result["frozen"],
        "original_headers": score_plan["metadata"]["june_original_headers"],
        "truth_headers": score_plan["metadata"]["june_truth_headers"],
        "reference_readout": comparison["readout"],
    }
    dev.prepare(inputs, metadata)
    return {
        "name": NAMES["persistence_dev"], "stage": "persistence_dev", "source_commit": q["source_commit"],
        "qualification": qualified, "sources": q["sources"],
        "parents": [PERSISTENCE_DEV_PARENT, PERSISTENCE_DEV_FINAL, terminal["plan"], terminal["result"],
                    PERSISTENCE_SCORE_PARENT, PERSISTENCE_SCORE_FINAL, score_terminal["plan"],
                    score_terminal["result"], PERSISTENCE_MANIFEST, PERSISTENCE_STATS],
        "previous_terminal": PERSISTENCE_DEV_PARENT,
        "output_root": str(path("persistence_dev")), "output_names": [], "maximum_invocations": 1,
        "native_training_authorized": False, "test_data_used": False, "research_fit_calls": 0,
        "inputs": inputs, "metadata": metadata,
    }


def offset_reference_chain():
    """Read only the exact consumed sources needed for the one-factor offset contrast."""
    dev_term = host.read(OFFSET_BOOT.previous_terminal)
    archive.archive_verified(OFFSET_PARENT_FINAL, dev_term["plan"], "FINAL", name=NAMES["persistence_dev"])
    dev_result = host.read(dev_term["result"])
    dev_plan = host.read(dev_term["plan"])
    forecast = host.read(OFFSET_FORECAST)
    persist_term = host.read(PERSISTENCE_DEV_PARENT)
    archive.archive_verified(PERSISTENCE_DEV_FINAL, persist_term["plan"], "FINAL", name=NAMES["persistence"])
    persist_result = host.read(persist_term["result"])
    persist_plan = host.read(persist_term["plan"])
    old_fit = fit_parent()
    old_fit_plan_ref = host.read(old_fit["terminal"])["plan"]
    old_fit_plan = host.read(old_fit_plan_ref)
    old_sources = {ref["path"]: ref for ref in old_fit_plan["sources"]}
    for leaf in ("native_m5_five_tf_history_order_v1.py", "native_m5_five_tf_feature_residual_model_v1.py"):
        solver = host.REPO / "gx1" / "audit" / leaf
        require(host.file_ref(solver) == old_sources[str(solver)], "OFFSET_SAME_SOLVER_SOURCE")
    old_reader = host.read(old_fit["frozen_fit"])["frozen"]
    score_term = host.read(PERSISTENCE_SCORE_PARENT)
    archive.archive_verified(PERSISTENCE_SCORE_FINAL, score_term["plan"], "FINAL", name=NAMES["score"])
    score_plan = host.read(score_term["plan"])
    require(dev_term["status"] == persist_term["status"] == score_term["status"] == "COMPLETE"
            and dev_term["exit_code"] == persist_term["exit_code"] == score_term["exit_code"] == 0
            and dev_term["test_data_used"] is persist_term["test_data_used"] is score_term["test_data_used"] is False
            and dev_result["forecast"] == OFFSET_FORECAST and dev_result["plan"] == forecast["plan"] == dev_term["plan"]
            and dev_result["claim"] == forecast["claim"] == dev_term["claim"]
            and forecast["june_outcome_rows_read"] == persist_result["june_outcome_rows"] == 0
            and dev_plan["previous_terminal"] == PERSISTENCE_DEV_PARENT
            and persist_result["frozen"] == dev_plan["metadata"]["frozen_persistence"]
            and forecast["TRAIN_persistence_sha256"] == persist_result["frozen"]["contract_sha256"]
            and dev_plan["inputs"]["june_original"]["path"] in forecast["payload_paths_before_truth"]
            and all(dev_plan["inputs"][key] == score_plan["inputs"][key] for key in ("june_original", "june_truth"))
            and dev_plan["metadata"]["original_headers"] == score_plan["metadata"]["june_original_headers"]
            and dev_plan["metadata"]["truth_headers"] == score_plan["metadata"]["june_truth_headers"]
            and old_fit_plan["inputs"]["train_truth"] == persist_plan["inputs"]["train_truth"]
            and score_plan["fit"] == old_fit, "OFFSET_IMMUTABLE_MATCHED_ARMS")
    parents = [
        OFFSET_BOOT.previous_terminal, OFFSET_PARENT_FINAL, dev_term["plan"], dev_term["result"], OFFSET_FORECAST,
        PERSISTENCE_DEV_PARENT, persist_term["plan"], persist_term["result"],
        PERSISTENCE_DEV_FINAL,
        *old_fit.values(), old_fit_plan_ref, PERSISTENCE_SCORE_PARENT, PERSISTENCE_SCORE_FINAL, score_term["plan"],
    ]
    return parents, old_fit_plan, old_reader, persist_plan, dev_plan, score_plan


def offset_fit_parent():
    terminal_ref = host.file_ref(path("offset_fit") / "TERMINAL.json")
    terminal = host.read(terminal_ref)
    final = host.file_ref(archive.archive_paths("FINAL", name=NAMES["offset_fit"])[2])
    archive.archive_verified(final, terminal["plan"], "FINAL", name=NAMES["offset_fit"])
    fitted = host.read(terminal["result"], path("offset_fit") / "FROZEN_FIT.json")
    require(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0 and terminal["test_data_used"] is False
            and terminal["remaining_invocations"] == 0 and fitted["plan"] == terminal["plan"]
            and fitted["claim"] == terminal["claim"] and fitted["fit_calls"] == 1 and fitted["june_outcome_rows"] == 0,
            "OFFSET_COMPLETED_FIT")
    return terminal_ref, terminal["result"], final


def offset_plan(stage):
    from gx1.audit import native_m5_price_fact_persistence_work_v1 as persistence

    qualified, q = qualification(stage)
    parents, old_fit, old_reader, persist_plan, dev_plan, score_plan = offset_reference_chain()
    body = {"name": NAMES[stage], "stage": stage, "source_commit": q["source_commit"],
            "qualification": qualified, "sources": q["sources"], "parents": parents,
            "output_root": str(path(stage)), "output_names": [], "maximum_invocations": 1,
            "native_training_authorized": False, "test_data_used": False,
            "research_fit_calls": int(stage == "offset_fit")}
    frozen_persistence = dev_plan["metadata"]["frozen_persistence"]
    if stage == "offset_fit":
        train_meta = persist_plan["metadata"]
        persistence.prepare({"train_truth": old_fit["inputs"]["train_truth"]}, train_meta)
        worker._prepare(old_fit["inputs"], old_fit["metadata"], worker.FIT_INPUTS, worker.TRAIN_ROWS)
        require(train_meta["price_fact_fit_statistics"] == old_fit["metadata"]["fit_statistics"]
                and train_meta["price_fact_target_certificate"]["array_headers"] == old_fit["metadata"]["train_truth_headers"],
                "OFFSET_EXACT_TRAIN_METADATA")
        boot = host.file_ref(OFFSET_BOOT.post_path)
        boot_owner.require_current_boot(boot, source_commit=q["source_commit"], source_qualification=qualified,
                                       context=OFFSET_BOOT)
        parents.extend((*persist_plan["parents"], *boot_owner.boot_archive_refs(boot, context=OFFSET_BOOT)))
        return {**body, "previous_terminal": OFFSET_BOOT.previous_terminal, "boot": boot,
                "inputs": old_fit["inputs"],
                "metadata": {**old_fit["metadata"], "persistence_TRAIN": train_meta, "original_reader": old_reader,
                             "frozen_persistence": frozen_persistence}}
    terminal_ref, frozen, final = offset_fit_parent()
    fit_plan = host.read(host.read(terminal_ref)["plan"])
    require(fit_plan["source_commit"] == q["source_commit"]
            and fit_plan["metadata"]["fit_statistics"] == score_plan["metadata"]["fit_statistics"]
            and fit_plan["metadata"]["frozen_persistence"] == frozen_persistence, "OFFSET_FIT_SCORE_LINEAGE")
    worker._prepare(score_plan["inputs"], score_plan["metadata"], worker.SCORE_INPUTS, worker.JUNE_ROWS)
    parents.extend((terminal_ref, frozen, final, host.read(terminal_ref)["plan"]))
    return {**body, "previous_terminal": terminal_ref, "frozen_fit": frozen, "persistence_forecast": OFFSET_FORECAST,
            "inputs": score_plan["inputs"],
            "metadata": {**score_plan["metadata"], "frozen_persistence": frozen_persistence,
                         "reference_readout": dev_plan["metadata"]["reference_readout"]}}


def pairwise_plan():
    from gx1.audit import native_m5_price_fact_pairwise_up_worker_v1 as pair

    stage = "pairwise_fit"
    qualified, q = qualification(stage)
    inputs, metadata, parents = pair.bindings()
    pair.prepare(inputs, metadata)
    require(q["exact_inputs"] == inputs and q["previous_terminal"] == PAIRWISE_BOOT.previous_terminal,
            "PAIRWISE_QUALIFIED_TRAIN_ROLES")
    predecessor = host.read(PAIRWISE_BOOT.previous_terminal)
    require(predecessor["result"] == PAIRWISE_ARCHIVED_TRAIN
            and predecessor["status"] == "COMPLETE" and predecessor["test_data_used"] is False
            and predecessor["remaining_invocations"] == 0, "PAIRWISE_PRIOR_REPLAY_PROOF")
    boot = host.file_ref(PAIRWISE_BOOT.post_path)
    boot_owner.require_current_boot(boot, source_commit=q["source_commit"],
                                   source_qualification=qualified, context=PAIRWISE_BOOT)
    return {
        "name": NAMES[stage], "stage": stage, "source_commit": q["source_commit"],
        "qualification": qualified, "sources": q["sources"], "boot": boot,
        "parents": [*parents, PAIRWISE_ARCHIVED_TRAIN, *boot_owner.boot_archive_refs(boot, context=PAIRWISE_BOOT)],
        "previous_terminal": PAIRWISE_BOOT.previous_terminal,
        "output_root": str(path(stage)), "output_names": [PAIRWISE_FORECAST], "maximum_invocations": 1,
        "native_training_authorized": False, "test_data_used": False, "research_fit_calls": 2,
        "TRAIN_rows": 354550, "optimizer_updates_per_arm": 3694, "tail_rows": 22,
        "fit_profile": "CPU_F32_frozen_SCI005_hidden_five_INITIAL_UP_rows",
        "primary_score": "within_UTC_TRAIN_month_AUC_1440",
        "fixed_controls": ["all_five_leads", "months_won_lost_tied", "conditional_NLL", "conditional_Brier",
                           "frozen_TRAIN_prior", "frozen_SCI005", "exact_outcome_support"],
        "inputs": inputs, "metadata": metadata,
    }


def plan_document(stage):
    if stage == "pairwise_fit":
        return pairwise_plan()
    if stage in ("offset_fit", "offset_dev"):
        return offset_plan(stage)
    if stage == "persistence_dev":
        return persistence_dev_plan()
    if stage == "persistence":
        return persistence_plan()
    qualified, q = qualification(stage)
    terminal, result, capture = capture_parent()
    parents = [BOOT.previous_terminal, PARENT_FINAL, terminal["result"], terminal["plan"]]
    aux = host.read(capture["inputs"]["aux0_plan"])
    stats_ref = aux["inputs"]["price_fact_fit_statistics"]
    stats = host.read(stats_ref)
    parents.extend((capture["inputs"]["aux0_plan"], stats_ref))
    doc = {"name": NAMES[stage], "stage": stage, "source_commit": q["source_commit"],
           "qualification": qualified, "sources": q["sources"], "parents": parents,
           "output_root": str(path(stage)), "output_names": [], "maximum_invocations": 1,
           "native_training_authorized": False, "test_data_used": False,
           "research_fit_calls": int(stage == "fit")}
    if stage == "fit":
        task_ref = aux["inputs"]["price_fact_task_contract"]
        task = host.read(task_ref)
        train = result["capture"]["train"]
        require(capture["inputs"]["train_truth"] == aux["inputs"]["price_fact_target_arrays"]
                and task["rows"] == stats["rows"] == 354550
                and all(train["array_headers"][k] == task["array_headers"][k] for k in ("issue_ns", "source_rows")),
                "EXACT_REGISTERED_TRAIN_COHORT")
        boot = host.file_ref(BOOT.post_path)
        boot_owner.require_current_boot(boot, source_commit=q["source_commit"], source_qualification=qualified, context=BOOT)
        parents.extend((task_ref, *boot_owner.boot_archive_refs(boot, context=BOOT)))
        return {**doc, "previous_terminal": BOOT.previous_terminal, "boot": boot,
                "inputs": {"train_hidden": train["arrays"], "train_truth": capture["inputs"]["train_truth"]},
                "metadata": {"train_hidden_headers": train["array_headers"], "train_truth_headers": task["array_headers"],
                             "fit_statistics": stats}}
    fitted = fit_parent()
    parent_plan = host.read(host.read(fitted["terminal"])["plan"])
    require(parent_plan["metadata"]["fit_statistics"] == stats and parent_plan["source_commit"] == q["source_commit"],
            "FROZEN_FIT_SAME_SOURCE_AND_PRIOR")
    gate_ref = capture["inputs"]["gate_plan"]
    references = host.read(gate_ref)["inputs"]
    june_meta = host.read(references["june_result"])
    june_certificate = host.read(references["june_certificate"])
    original = june_meta["matched_ablation"]["prediction"]
    june = result["capture"]["june"]
    require(june_meta["target_arrays"] == june_certificate["target_arrays"] == references["june_truth"]
            and june_meta["target_certificate"] == references["june_certificate"]
            and original["arrays"] == references["june_aux0_prediction"] == capture["inputs"]["june_aux0_prediction"]
            and june_meta["rows"] == june_certificate["rows"] == 6024
            and june_meta["test_data_used"] is False and june_certificate["TEST_rows"] == 0
            and all(june["array_headers"][k] == original["array_headers"][k] == june_certificate["array_headers"][k]
                    for k in ("issue_ns", "source_rows")), "EXACT_MATCHED_JUNE_COHORT")
    parents.extend((*fitted.values(), gate_ref, references["june_result"], references["june_certificate"]))
    return {**doc, "previous_terminal": fitted["terminal"], "fit": fitted,
            "inputs": {"june_hidden": june["arrays"], "june_truth": references["june_truth"],
                       "june_original": original["arrays"]},
            "metadata": {"june_hidden_headers": june["array_headers"], "june_truth_headers": june_certificate["array_headers"],
                         "june_original_headers": original["array_headers"], "fit_statistics": stats}}


def policy_binding(policy, binding, plan, *, active):
    key = NAMES[plan["stage"]].lower()
    current = policy["current_work"]
    work = current["direction_low_adverse_work"]
    lane = policy[key]
    require(lane == work[key] and lane["plan"] == binding and type(lane["remaining_invocations"]) is int
            and lane["remaining_invocations"] == 1 and lane["execution_authorized"] is active
            and lane["state"] == ("ACTIVE" if active else "PREPARED")
            and lane["research_fit_authorized"] is (active and plan["stage"] in FIT_BOOTS)
            and all(policy.get(flag) is False for flag in CLOSED_FLAGS)
            and lane["training_authorized"] is lane["TEST_authorized"] is work["TEST_authorized"] is False
            and current["latest_terminal"] == plan["previous_terminal"], "EXACT_ONE_USE_POLICY")
    require(all(owner["prepared_plan"] == (None if active else binding)
                and owner["active_plan"] == (binding if active else None)
                and owner["active_stage"] == (key if active else None) for owner in (current, work)), "EXACT_STAGE_OWNERS")
    return lane


def bundle(stage, label, binding, refs):
    members = {host.typed(ref): ref for ref in refs}
    external = ()
    if stage in ("persistence", "offset_fit"):
        external = (PERSISTENCE_MANIFEST, PERSISTENCE_NORMALIZATION)
    elif stage == "persistence_dev":
        external = (PERSISTENCE_MANIFEST,)
    forecast_output = path(stage) / PAIRWISE_FORECAST if stage == "pairwise_fit" and label == "FINAL" else None
    require(len(members) == len(refs) and binding in refs and all(
        (p.suffix in {".json", ".py", ".sh", ".log"} or p == forecast_output)
        and (p.is_relative_to(host.REPO) or p.is_relative_to(host.EVIDENCE) or ref in external)
        for p, ref in members.items()), "EXACT_METADATA_ARCHIVE_REFS")
    return boot_owner.write_local_archive(NAMES[stage], NAMES[stage].lower(), label, binding, members,
                                          archive.archive_paths(label, name=NAMES[stage]))


def _freeze_forecast(root, plan, binding, claim, guard, forecast_paths, prediction, proof):
    from hashlib import sha256

    import numpy as np

    from gx1.audit import native_m5_price_fact_persistence_v1 as persistence
    from gx1.audit.native_m5_price_fact_order_scores_v1 import UP

    require(set(guard["physical_payload_opens"]) == set(forecast_paths)
            and guard["denied_attempts"] == 0 and not FIREWALL["denied_attempts"], "DEV_FORECAST_INPUTS_BEFORE_TRUTH")
    selected = np.ascontiguousarray(prediction[UP][:, persistence.LEAD_COLUMNS])
    digest = sha256(selected.tobytes()).hexdigest()
    frozen_ref = host.publish(root / "FORECAST.json", {
        "plan": binding, "claim": claim, "observed_utc": host.stamp(), "lead_minutes": list(persistence.LEAD_MINUTES),
        "TRAIN_persistence_sha256": plan["metadata"]["frozen_persistence"]["contract_sha256"],
        "axis_proof": proof, "payload_paths_before_truth": forecast_paths, "up_logit_sha256": digest,
        "up_logit_float32": selected.tolist(), "june_outcome_rows_read": 0,
    })
    frozen = host.read(frozen_ref)
    persisted = np.asarray(frozen["up_logit_float32"], dtype=np.float32)
    require(frozen["up_logit_sha256"] == digest == sha256(persisted.tobytes()).hexdigest()
            and persisted.shape == selected.shape, "DEV_FORECAST_DURABLE_BITS")
    actual = prediction[UP].copy()
    actual[:, persistence.LEAD_COLUMNS] = persisted
    return frozen_ref, {**prediction, UP: actual}


def _score_persistence_dev(root, plan, binding, claim, guard):
    from gx1.audit import native_m5_price_fact_persistence_dev_work_v1 as dev

    inputs, metadata = plan["inputs"], plan["metadata"]
    forecast_inputs = {key: inputs[key] for key in dev.FORECAST_INPUTS}
    forecast_paths = [ref["path"] for ref in forecast_inputs.values()]
    guard["active_inputs"] = forecast_paths
    projected, original, prediction, proof = dev.predict(forecast_inputs, metadata)
    frozen_ref, prediction = _freeze_forecast(root, plan, binding, claim, guard, forecast_paths, prediction, proof)
    truth_input = {"june_truth": inputs["june_truth"]}
    guard["active_inputs"] = [inputs["june_truth"]["path"]]
    pooled, weeks = dev.score(truth_input, metadata, projected, original, prediction)
    return {"forecast": frozen_ref, "persistence": pooled, "weeks": weeks,
            "fit_calls": 0, "optimizer_updates": 0, "june_outcome_rows": 6024,
            "reused_development_only": True}


def _fit_persistence_offset(plan):
    from gx1.audit import native_m5_price_fact_persistence_offset_work_v1 as offset
    from gx1.audit import native_m5_price_fact_persistence_work_v1 as persistence

    inputs, metadata = plan["inputs"], plan["metadata"]
    captured = worker.decode_selected(inputs["train_hidden"], metadata["train_hidden_headers"], worker.HIDDEN_KEYS)
    truth, states, proof = persistence.project_train({"train_truth": inputs["train_truth"]}, metadata["persistence_TRAIN"])
    fitted = offset.fit(captured, truth, metadata["fit_statistics"], metadata["frozen_persistence"], states)
    old, new = metadata["original_reader"]["fit"], fitted["fit"]
    require(new["prefix"] == old["prefix"] and new["fit"]["solver"] == old["fit"]["solver"]
            and set(new["fit"]["heads"]) == set(old["fit"]["heads"])
            and all(all(new["fit"]["heads"][lead][key] == old["fit"]["heads"][lead][key]
                        for key in ("known", "UP", "DOWN")) for lead in old["fit"]["heads"]),
            "OFFSET_EXACT_ORIGINAL_SCALER_SOLVER_AND_SUPPORT")
    return {"frozen": fitted, "TRAIN_axis": proof, "same_scaler_solver_and_support": True,
            "fit_calls": 1, "optimizer_updates": 0, "june_outcome_rows": 0}


def _score_offset_dev(root, plan, binding, claim, guard):
    from gx1.audit import native_m5_price_fact_persistence_dev_work_v1 as dev
    from gx1.audit import native_m5_price_fact_persistence_offset_work_v1 as offset

    inputs, metadata = plan["inputs"], plan["metadata"]
    forecast_paths = [inputs[key]["path"] for key in ("june_hidden", "june_original")]
    guard["active_inputs"] = forecast_paths
    captured = worker.decode_selected(inputs["june_hidden"], metadata["june_hidden_headers"], worker.HIDDEN_KEYS)
    original = worker.decode_selected(inputs["june_original"], metadata["june_original_headers"], worker.ORIGINAL_KEYS)
    fitted = host.read(plan["frozen_fit"])["frozen"]
    forecast = host.read(plan["persistence_forecast"])
    prediction = offset.predict(fitted, captured, original, metadata["fit_statistics"],
                                metadata["frozen_persistence"], forecast)
    evidence = {"persistence_forecast": plan["persistence_forecast"], "frozen_fit_sha256": fitted["contract_sha256"],
                "axes": {key: metadata["june_original_headers"][key] for key in worker.AXES}}
    frozen_ref, prediction = _freeze_forecast(root, plan, binding, claim, guard, forecast_paths, prediction, evidence)
    guard["active_inputs"] = [inputs["june_truth"]["path"]]
    truth = worker.decode_selected(inputs["june_truth"], metadata["june_truth_headers"], worker.TRUTH_KEYS)
    pooled, weeks = dev.paired_june_scores(truth, original, prediction, metadata["fit_statistics"],
                                          metadata["reference_readout"], arm_name="offset_readout")
    return {"forecast": frozen_ref, "offset_readout": pooled, "weeks": weeks, "fit_calls": 0,
            "optimizer_updates": 0, "june_outcome_rows": 6024, "reused_development_only": True}


def _fit_pairwise(root, plan, binding, claim, guard):
    from gx1.audit import native_m5_full_direction_study_v1 as npz
    from gx1.audit import native_m5_price_fact_pairwise_up_scores_v1 as scores
    from gx1.audit import native_m5_price_fact_pairwise_up_worker_v1 as pair

    packet, truth, fitted, measured = pair.fit(plan["inputs"], plan["metadata"], guard)
    require(measured["rows"] == plan["TRAIN_rows"] and measured["tail_rows"] == plan["tail_rows"]
            and measured["batches_per_arm"] == plan["optimizer_updates_per_arm"]
            and measured["optimizer_updates"] == dict.fromkeys(("ordinary", "pairwise"), plan["optimizer_updates_per_arm"])
            and measured["fit_calls"] == plan["research_fit_calls"] == 2 and measured["cpu_threads"] == 1
            and measured["NN_forwards"] == measured["june_outcome_rows_read"] == 0
            and measured["test_data_used"] is False, "PAIRWISE_EXACT_UPDATE_BUDGET")
    expected = {ref["path"] for ref in plan["inputs"].values()}
    require(set(guard["physical_payload_opens"]) == expected and not guard["denied_attempts"]
            and not FIREWALL["denied_attempts"], "PAIRWISE_EXACT_TRAIN_ROLES")
    guard["active_inputs"] = []
    forecast = npz._publish_direction_path_npz(root, PAIRWISE_FORECAST, packet)
    frozen = host.publish(root / PAIRWISE_HEADS, {
        "claim": claim, "plan": binding, "heads": fitted, "measured": measured, "prediction": forecast,
        "TRAIN_only": True, "scoring_started": False,
    })
    require(host.read(frozen)["prediction"] == forecast and forecast["arrays"] == host.file_ref(root / PAIRWISE_FORECAST),
            "PAIRWISE_FROZEN_BEFORE_SCORE")
    persisted = worker.decode_selected(forecast["arrays"], forecast["array_headers"], tuple(packet))
    historical = host.read(PAIRWISE_ARCHIVED_TRAIN)["score"]
    comparison = scores.score(persisted, truth, plan["metadata"]["fit_statistics"], archived_train=historical)
    require(comparison["rows"] == plan["TRAIN_rows"] and comparison["archived_sci005_scores_exact"] is True
            and comparison["test_data_used"] is False, "PAIRWISE_EXACT_TRAIN_ROWS_AND_REFERENCE")
    return {"forecast": forecast, "frozen_heads": frozen, "score": comparison, "measured": measured,
            "fit_calls": plan["research_fit_calls"], "NN_forwards": 0, "TRAIN_only": True, "june_outcome_rows": 0}


def _execute(stage, binding, plan, policy_ref, cap, guard):
    root = path(stage)
    expected = {
        "fit": worker.FIT_INPUTS, "score": worker.SCORE_INPUTS, "persistence": ("train_truth",),
        "persistence_dev": ("native_close", "june_original", "june_truth"),
        "offset_fit": worker.FIT_INPUTS, "offset_dev": worker.SCORE_INPUTS,
        "pairwise_fit": ("initial_checkpoint", "train_hidden", "train_truth", "sci005_forecast"),
    }[stage]
    require(set(plan["inputs"]) == set(expected) and len({ref["path"] for ref in plan["inputs"].values()})
            == len(expected), "EXACT_STAGE_PAYLOAD_SET")
    if stage in FIT_BOOTS:
        boot_owner.require_current_boot(plan["boot"], source_commit=plan["source_commit"],
                                        source_qualification=plan["qualification"], context=FIT_BOOTS[stage])
    root.mkdir()
    claim = host.publish(root / "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": cap,
                                               "remaining_invocations": 0, "observed_utc": host.stamp()})
    start = time.monotonic()
    try:
        guard["enabled"] = True
        if stage == "fit":
            frozen = worker.fit(plan["inputs"], plan["metadata"])
            body = {"frozen": frozen, "fit_calls": 1, "june_outcome_rows": 0}
        elif stage == "score":
            frozen = host.read(plan["fit"]["frozen_fit"])["frozen"]
            body = {"readout": worker.score(plan["inputs"], plan["metadata"], frozen),
                    "fit_calls": 0, "june_outcome_rows": 6024}
        elif stage == "persistence_dev":
            body = _score_persistence_dev(root, plan, binding, claim, guard)
        elif stage == "pairwise_fit":
            body = _fit_pairwise(root, plan, binding, claim, guard)
        elif stage == "offset_fit":
            body = _fit_persistence_offset(plan)
        elif stage == "offset_dev":
            body = _score_offset_dev(root, plan, binding, claim, guard)
        else:
            from gx1.audit import native_m5_price_fact_persistence_work_v1 as persistence

            frozen, axis_proof = persistence.materialize(plan["inputs"], plan["metadata"])
            body = {"frozen": frozen, "TRAIN_axis": axis_proof, "reference_materializations": 1,
                    "fit_calls": 0, "june_outcome_rows": 0, "optimizer_updates": 0}
        expected_opens = {ref["path"] for ref in plan["inputs"].values()}
        expected_opens.update(str(root / name) for name in plan["output_names"])
        guard["enabled"] = False
        require(not guard["denied_attempts"] and not FIREWALL["denied_attempts"]
                and set(guard["physical_payload_opens"]) == expected_opens
                and host.file_ref(host.POLICY) == policy_ref and plan == plan_document(stage),
                "EXACT_STAGE_PAYLOAD_AND_SOURCE_BOOKENDS")
        name = "FROZEN_FIT.json" if stage in FIT_BOOTS else "RESULT.json"
        peak = int((Path(cap["cgroup_path"]) / "memory.peak").read_text())
        require(0 < peak <= cap["memory_max"], "MEASURED_CGROUP_PEAK")
        result = host.publish(root / name, {**body, "plan": binding, "claim": claim,
                              "source_unchanged": True, "test_data_used": False, "payload": guard,
                              "peak_memory_bytes": peak, "elapsed_seconds": time.monotonic() - start})
    except BaseException as exc:
        guard["enabled"] = False
        host.publish(root / "TERMINAL.json", {"plan": binding, "claim": claim, "status": "FAILED_CONSUMED",
                     "exit_code": 1, "remaining_invocations": 0, "relaunch_allowed": False,
                     "test_data_used": False, "error_type": type(exc).__name__, "error": str(exc), "payload": guard})
        raise
    return host.publish(root / "TERMINAL.json", {"plan": binding, "claim": claim, "result": result,
                         "status": "COMPLETE", "exit_code": 0, "remaining_invocations": 0,
                         "relaunch_allowed": False, "source_unchanged": True, "test_data_used": False})


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("stage", choices=tuple(NAMES))
    p.add_argument("phase", choices=("scope", "inspect-pre", "dispatch", "inspect-post", "plan", "SOURCE", "preflight", "run", "FINAL"))
    args = p.parse_args()
    stage, phase = args.stage, args.phase
    if stage == "pairwise_fit":
        require(Path(sys.executable).absolute() == host.REPO / ".venv/bin/python", "PAIRWISE_CANONICAL_PYTHON")
    cap = require_capped_cpu_research_producer_execution() if phase == "run" and (
        stage in FIT_BOOTS or stage == "score"
    ) else host.capped()
    if phase in ("scope", "inspect-pre", "dispatch", "inspect-post"):
        require(stage in FIT_BOOTS, "BOOT_ONLY_FOR_FIT")
        context = FIT_BOOTS[stage]
        binary_owner._price_fact_dev_payload_guard({"inputs": {}, "output_root": str(path(stage)), "output_names": []})
        qref, q = qualification(stage)
        if phase == "scope":
            if stage == "pairwise_fit":
                from gx1.audit import native_m5_price_fact_pairwise_up_worker_v1 as pair

                inputs, metadata, _ = pair.bindings()
                pair.prepare(inputs, metadata)
                require(q["exact_inputs"] == inputs and q["previous_terminal"] == context.previous_terminal,
                        "PAIRWISE_QUALIFIED_TRAIN_ROLES")
            result = host.publish(context.scope_path, boot_owner.build_scope(q["source_commit"], qref, context=context))
        else:
            result = boot_owner.boot_phase(phase, host.file_ref(context.scope_path), q["source_commit"], cap, context=context)
    elif phase == "plan":
        binary_owner._price_fact_dev_payload_guard({"inputs": {}, "output_root": str(path(stage)), "output_names": []})
        result = host.publish(path(stage, "_PLAN.json"), plan_document(stage))
    else:
        binding = host.file_ref(path(stage, "_PLAN.json"))
        plan = host.read(binding, path(stage, "_PLAN.json"))
        guard = binary_owner._price_fact_dev_payload_guard(plan)
        require(plan == plan_document(stage), "EXACT_PLAN_REBUILD")
        policy_ref = host.file_ref(host.POLICY)
        lane = policy_binding(host.read(policy_ref), binding, plan, active=phase in ("run", "FINAL"))
        if phase == "SOURCE":
            refs = [binding, plan["qualification"], *plan["sources"], *plan["parents"]]
            unique = {ref["path"]: ref for ref in refs}
            require(all(unique[ref["path"]] == ref for ref in refs), "CONSISTENT_SOURCE_REFS")
            result = bundle(stage, phase, binding, list(unique.values()))
        elif phase == "FINAL":
            terminal_ref = host.file_ref(path(stage) / "TERMINAL.json")
            terminal = host.read(terminal_ref)
            claim = host.read(terminal["claim"])
            require(terminal["plan"] == claim["plan"] == binding and claim["policy"] == policy_ref
                    and terminal["remaining_invocations"] == 0 and terminal["test_data_used"] is False
                    and terminal["status"] in ("COMPLETE", "FAILED_CONSUMED"), "EXACT_ARCHIVE_TERMINAL")
            refs = [binding, terminal_ref, terminal["claim"], policy_ref, lane["preflight"],
                    lane["SOURCE_backup"], host.file_ref(path(stage, "_RUN.log"))]
            if terminal["status"] == "COMPLETE":
                refs.append(terminal["result"])
            if stage in ("persistence_dev", "offset_dev"):
                forecast_path = path(stage) / "FORECAST.json"
                if terminal["status"] == "COMPLETE" or forecast_path.exists():
                    forecast = host.file_ref(forecast_path)
                    require(host.read(forecast)["claim"] == terminal["claim"]
                            and (terminal["status"] != "COMPLETE" or host.read(terminal["result"])["forecast"] == forecast),
                            "DEV_ARCHIVE_EXACT_FORECAST")
                    refs.append(forecast)
            if stage == "pairwise_fit":
                heads = path(stage) / PAIRWISE_HEADS
                if terminal["status"] == "COMPLETE" or heads.is_file():
                    frozen = host.file_ref(heads)
                    records = host.read(frozen, heads)
                    require(records["claim"] == terminal["claim"] and records["plan"] == binding
                            and (terminal["status"] != "COMPLETE" or
                                 host.read(terminal["result"])["frozen_heads"] == frozen), "PAIRWISE_ARCHIVE_HEADS")
                    refs.extend((frozen, records["prediction"]["arrays"]))
                    guard.update(enabled=True, active_inputs=[])
                elif (path(stage) / PAIRWISE_FORECAST).is_file():
                    guard.update(enabled=True, active_inputs=[])
                    refs.append(host.file_ref(path(stage) / PAIRWISE_FORECAST))
            result = bundle(stage, phase, binding, refs)
        else:
            require(not path(stage).exists() and not path(stage).is_symlink(), "FRESH_STAGE")
            archive.archive_verified(lane["SOURCE_backup"], binding, "SOURCE", name=NAMES[stage])
            if phase == "preflight":
                require(not guard["physical_payload_opens"] and not guard["denied_attempts"], "ZERO_BINARY_PREFLIGHT")
                result = host.publish(path(stage, "_PREFLIGHT.json"), {"plan": binding, "status": "READY",
                                      "physical_payload_opens": {}, "test_data_used": False})
            else:
                proof = host.read(lane["preflight"], path(stage, "_PREFLIGHT.json"))
                require(proof["plan"] == binding and proof["status"] == "READY"
                        and proof["physical_payload_opens"] == {}, "EXACT_PREFLIGHT")
                result = _execute(stage, binding, plan, policy_ref, cap, guard)
    print(result, flush=True)


if __name__ == "__main__":
    main()
