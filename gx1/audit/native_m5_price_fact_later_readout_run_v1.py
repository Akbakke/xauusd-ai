"""One-use CPU stages for the frozen AUX0 January–May comparison."""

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
STAGES = {"data": DATA, "score": SCORE, "attribute": ATTRIBUTE}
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
    leaves = SOURCES_DATA + (SOURCES_SCORE if stage != DATA else ())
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


def plan_document(stage):
    from gx1.audit import native_m5_price_fact_later_persistence_work_v1 as data

    qualified = host.file_ref(stage.qualification)
    q = host.read(qualified)
    host.head_clear(q["source_commit"])
    need(q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["real_models_or_data_loaded"] is False
         and q["cases_passed"] > 0 and q["sources"] == source_refs(stage), "EXACT_SOURCE_QUALIFICATION")
    if stage == ATTRIBUTE:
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
    return {"name": stage.name, "source_commit": q["source_commit"], "source_qualification": qualified,
            "sources": q["sources"], "previous_terminal": predecessor, "parents": list(parents),
            "inputs": inputs, "metadata": metadata, "output_root": str(stage.root), "output_names": [] if stage.output is None else [stage.output],
            "execution": {"class": "audit", "memory": "4G", "swap": "512M", "CUDA_VISIBLE_DEVICES": ""},
            "rows": 28335, "maximum_invocations": 1, "fit_authorized": False, "TEST_authorized": False}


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
                      or reference == readout.PERSISTENCE_MANIFEST), "ARCHIVE_SCOPE")
    return storage.write_local_archive(stage.name, stage.key, label, binding, members,
                                       archive.archive_paths(label, name=stage.name))


def freeze_forecast(stage, binding, claim, guard, inputs, metadata):
    import numpy as np
    from gx1.audit import native_m5_full_direction_study_v1 as npz
    from gx1.audit import native_m5_price_fact_later_score_work_v1 as compare

    early = {key: inputs[key] for key in ("later_capture", "causal_packet")}
    allowed = [ref["path"] for ref in early.values()]
    guard["active_inputs"] = allowed
    packet = compare.forecast(early, metadata)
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
        else:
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
            "reused_development_only": True, "payload": guard, "peak_memory_bytes": peak,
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
    if stage == SCORE and (stage.root / "FORECAST.json").is_file():
        seal = host.file_ref(stage.root / "FORECAST.json")
        forecast = host.read(seal)
        need(forecast["claim"] == terminal["claim"] and forecast["plan"] == binding
             and (terminal["status"] != "COMPLETE" or result["forecast"] == seal), "EXACT_FINAL_FORECAST")
        refs.extend((seal, forecast["prediction"]["arrays"]))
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
