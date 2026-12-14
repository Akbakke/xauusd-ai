"""Atomic label-free CUDA representation capture for the frozen native sequence donor."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import time

import numpy as np

from gx1.audit import native_m5_frozen_sequence_cache_axes_v1 as axes_owner
from gx1.audit import native_m5_frozen_sequence_cuda_measure_v1 as measured
from gx1.audit import native_m5_frozen_sequence_cuda_probe_run_v1 as cuda_probe
from gx1.audit import native_m5_frozen_sequence_probe_v1 as donor
from gx1.contracts.immutable_event_authority_v1 import _fsync_directory, _publish_file_noreplace


h = donor.host
ARMS = ("ordered", "anchored_reversed")
COHORTS = ("HISTORY", "LATER")
DTYPE = np.dtype("<f4")
CUDA_RESULT = donor.pinned(cuda_probe.ROOT / "RESULT.json",
                           "4616591bea2e46518b7a37bd311ae57baf53d1a107a753740ad0851138c1931b")
CUDA_TERMINAL = donor.pinned(cuda_probe.ROOT / "TERMINAL.json",
                             "4c68b9432de24322022a8fffb325e1ea62a2f2c267431c8717ae7a54a4b497dd")
CUDA_SOURCE = donor.pinned(cuda_probe.cpu.archive.archive_paths("SOURCE", name=cuda_probe.NAME)[2],
                           "27c13598223cdc006139aca5c26d71fdcf6fca52595e70b4cfa186db07165e92")
CUDA_FINAL = donor.pinned(cuda_probe.cpu.archive.archive_paths("FINAL", name=cuda_probe.NAME)[2],
                          "f513bd5e29bebb5f07d88cd16102100fd247bf93f7bcabaf10530b3433645ef6")
SOURCES = tuple(dict.fromkeys((
    *measured.SOURCES,
    *axes_owner.SOURCES,
    "gx1/audit/native_m5_frozen_sequence_cuda_probe_run_v1.py",
    "gx1/audit/native_m5_frozen_sequence_cache_v1.py",
    "gx1/contracts/immutable_event_authority_v1.py",
)))


def need(ok, detail):
    if not ok:
        raise ValueError("FROZEN_NATIVE_SEQUENCE_CACHE_" + detail)


def output_paths(root):
    """Exact four stage writes and the corresponding four published read paths."""
    root = Path(root)
    filenames = tuple(f"{cohort}_{arm.upper()}.npy" for cohort in COHORTS for arm in ARMS)
    return {
        "staging": tuple(root / ".representations.staging" / name for name in filenames),
        "final": tuple(root / "REPRESENTATIONS" / name for name in filenames),
    }


def bindings():
    original = donor.bindings()
    return {"donor": original, "axes": axes_owner.bindings(),
            "cuda_result": CUDA_RESULT, "cuda_terminal": CUDA_TERMINAL,
            "cuda_source": CUDA_SOURCE, "cuda_final": CUDA_FINAL,
            "payloads": {key: original["payloads"][key] for key in ("checkpoint", "features")}}


def prepare(bound):
    """Validate accepted metadata only. No feature, checkpoint, score or target payload opens."""
    need(bound == bindings(), "EXACT_BOUND_INPUT_REFS")
    original = donor.prepare(bound["donor"])
    axis_source = axes_owner.prepare(bound["axes"])
    cuda = h.read(CUDA_RESULT)
    terminal = h.read(CUDA_TERMINAL)
    plan = h.read(terminal["plan"])
    need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
         and terminal["result"] == CUDA_RESULT and terminal["claim"] == cuda["claim"]
         and terminal["plan"] == cuda["plan"] and plan["bound"] == bound["donor"]
         and terminal["test_data_used"] is cuda["test_data_used"] is cuda["rolling_probabilities_scored"] is False
         and cuda["fit_calls"] == cuda["normalization_fits"] == cuda["optimizer_constructions"] == 0
         and cuda["exact_unchanged_model_RNG_modes_and_raw_inputs"] is True
         and cuda["cpu_witness_raw_packet_bytes_exact"] is True
         and cuda["reference_2022_archived_cuda_delta"]["bitwise_equal"] is True
         and cuda["checkpoint_state_sha256"] == original["checkpoint_receipt"]["proof"]["model_state"],
         "EXACT_ACCEPTED_CUDA_DONOR")
    for label, ref in (("SOURCE", CUDA_SOURCE), ("FINAL", CUDA_FINAL)):
        cuda_probe.cpu.archive.archive_verified(ref, terminal["plan"], label, name=cuda_probe.NAME)
    cuda_owner = measured.cuda_owner
    cuda_owner.future_cuda_require_runtime(cuda["runtime"])
    evidence = measured.contract(original)
    need(plan["probe"] == evidence and cuda["rolling_2023_batch_rows"] == evidence["rolling_batch_rows"]
         and all(cuda["timings_by_batch_and_arm"][str(evidence["rolling_batch_rows"][-1])][arm]["exact_repeat"]
                 is True for arm in ARMS),
         "EXACT_B256_PARITY_PROBE")
    return {"bound": bound, "donor": original, "axes": axis_source, "cuda": cuda, "probe_contract": evidence}


def contract(prepared):
    """Pure cache plan extent derived from the validated donor, axes and CUDA witness."""
    rows = axes_owner.COHORT_ROWS
    batch = prepared["probe_contract"]["rolling_batch_rows"][-1]
    width = prepared["donor"]["spec"]["d_model"]
    timeframes = list(donor.links.TIMEFRAMES)
    packets = {cohort: (rows[cohort] + batch - 1) // batch for cohort in COHORTS}
    shape = {cohort: [rows[cohort], len(timeframes), width] for cohort in COHORTS}
    return {
        "schema_version": "gx1_frozen_native_sequence_cache_v1",
        "batch_rows": batch, "packet_counts": packets,
        "max_native_forwards": sum(packets.values()) * len(ARMS),
        "cohort_rows": {cohort: rows[cohort] for cohort in COHORTS},
        "history_seam_ns": donor.links._axis(donor.YEAR)[0], "history_seam_row": axes_owner.HISTORY_2023_FIRST_ROW,
        "packet_scope": "fixed contiguous packets, including short tails; split HISTORY at the first 2023 issue",
        "timeframes": timeframes, "cache_dtype": DTYPE.str, "shapes": shape, "arms": list(ARMS),
        "raw_array_bytes": sum(int(np.prod(s)) for s in shape.values()) * len(ARMS) * DTYPE.itemsize,
        "consumer_anchor": "2023 first CUDA witness B256 packet; original B96 host hashes, B256 axes and order delta",
        "checkpoint_state_sha256": prepared["cuda"]["checkpoint_state_sha256"],
        "device": prepared["probe_contract"]["device"],
        "max_reserved_bytes": prepared["probe_contract"]["cuda_peak_reserved_bytes_max"],
        "label_payloads_authorized": False, "fit_authorized": False, "test_data_used": False,
    }


@contextmanager
def _stage_matrix(path, shape):
    """Write a C-order .npy header and size-provision its exact raw range once."""
    with path.open("x+b") as fh:
        np.lib.format.write_array_header_2_0(fh, {"descr": DTYPE.str, "fortran_order": False, "shape": shape})
        offset = fh.tell()
        fh.truncate(offset + int(np.prod(shape)) * DTYPE.itemsize)
        values = np.memmap(fh, dtype=DTYPE, mode="r+", offset=offset, shape=shape, order="C")
        try:
            yield values
            values.flush()
            os.fsync(fh.fileno())
        finally:
            values._mmap.close()


def _verify_matrix(path, shape, expected_data_hash):
    """Read stage bytes once and verify header, finite data and physical size before publication."""
    need(path.is_file() and not path.is_symlink(), "REGULAR_STAGE_FILE")
    full = hashlib.sha256()
    data = hashlib.sha256()
    logical_bytes = int(np.prod(shape)) * DTYPE.itemsize
    with path.open("rb") as fh:
        need(np.lib.format.read_magic(fh) == (2, 0), "EXACT_NPY_VERSION")
        actual_shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
        offset = fh.tell()
        need(actual_shape == shape and fortran is False and dtype == DTYPE
             and os.fstat(fh.fileno()).st_size == offset + logical_bytes, "EXACT_NPY_HEADER_AND_SIZE")
        fh.seek(0)
        header = fh.read(offset)
        need(len(header) == offset, "COMPLETE_HEADER_READBACK")
        full.update(header)
        remaining = logical_bytes
        while remaining:
            chunk = fh.read(min(remaining, 1024 * 1024))
            need(bool(chunk) and len(chunk) % DTYPE.itemsize == 0
                 and bool(np.isfinite(np.frombuffer(chunk, dtype=DTYPE)).all()), "COMPLETE_FINITE_NPY_PAYLOAD")
            remaining -= len(chunk)
            full.update(chunk)
            data.update(chunk)
        need(fh.read(1) == b"" and data.hexdigest() == expected_data_hash, "EXACT_NPY_PAYLOAD_READBACK")
    return {"shape": list(shape), "dtype": DTYPE.str, "array_sha256": data.hexdigest(),
            "file_bytes": offset + logical_bytes, "file_sha256": full.hexdigest()}


def _spans(axis, cohort, scope):
    count = scope["cohort_rows"][cohort]
    if cohort == "HISTORY":
        seam = int(np.searchsorted(axis["issue_ns"], scope["history_seam_ns"]))
        need(seam == scope["history_seam_row"] and 0 < seam <= count - scope["batch_rows"],
             "VALID_2023_ANCHOR_SEAM")
        stops = (0, seam, count)
    else:
        seam = None
        stops = (0, count)
    batch = scope["batch_rows"]
    spans = tuple((start, min(start + batch, right)) for left, right in zip(stops[:-1], stops[1:])
                  for start in range(left, right, batch))
    need(len(spans) == scope["packet_counts"][cohort] and spans[0][0] == 0 and spans[-1][1] == count
         and all(left[1] == right[0] for left, right in zip(spans[:-1], spans[1:])), "EXACT_FULL_PACKET_COVERAGE")
    return spans, seam


def _anchor(prepared, axis, start, stop, raw, native):
    import torch

    old = prepared["cuda"]
    cpu = measured._cpu_witness(prepared["donor"])
    small, large = old["rolling_2023_batch_rows"]
    need(stop - start == large
         and donor.links.data._digest(axis["issue_ns"][start:stop]) == old["rolling_issue_ns_sha256"]
         and donor.links.data._digest(axis["source_rows"][start:stop]) == old["rolling_source_rows_sha256"]
         and donor.links.data._digest(axis["issue_ns"][start:start + small]) == cpu["rolling_issue_ns_sha256"]
         and donor.links.data._digest(axis["source_rows"][start:start + small]) == cpu["rolling_source_rows_sha256"]
         and measured._digests({key: values[:small] for key, values in raw.items()}) == cpu["raw_packet_hashes"],
         "SAME_CPU_AND_CUDA_WITNESS_ANCHOR")
    effect = donor._difference(torch.from_numpy(native["ordered"]), torch.from_numpy(native["anchored_reversed"]))
    need(effect == old["order_effect_by_batch"][str(large)], "REPRODUCED_CUDA_ORDER_EFFECT")
    return {"cohort": "HISTORY", "start": start, "stop": stop,
            "cpu_prefix_raw_packet_hashes_exact": True, "cuda_order_effect_summary_exact": True,
            "issue_ns_sha256": old["rolling_issue_ns_sha256"], "source_rows_sha256": old["rolling_source_rows_sha256"],
            "order_effect": effect}


def capture(prepared, live, root):
    """Run inside one admitted, guarded CUDA claim. Read only checkpoint and feature payloads."""
    import torch

    started = time.monotonic()
    root = Path(root)
    paths = output_paths(root)
    stage, final = (paths[which][0].parent for which in ("staging", "final"))
    need(root.parent == h.EVIDENCE and root.resolve() == root and root.is_dir()
         and (root / "CLAIM.json").is_file() and not stage.exists() and not stage.is_symlink()
         and not final.exists() and not final.is_symlink() and not torch.cuda.is_initialized(),
         "EXACT_FRESH_GUARDED_CLAIM_ROOT")
    scope = contract(prepared)
    need(all(live[key] == prepared["cuda"]["runtime"][key] for key in ("gpu", "library_versions")),
         "SAME_QUALIFIED_CUDA_NUMERIC_RUNTIME")
    provider = donor.cache.load_snapshot(prepared["bound"]["donor"]["rolling"]["feature_snapshot"])
    axis_by_cohort = axes_owner.axes(provider, prepared["axes"])
    original = prepared["donor"]
    need(provider.input_binding(original["docs"]["normalization"]) == original["docs"]["input_binding"],
         "EXACT_FROZEN_PROVIDER_NORMALIZER")
    index = {cohort: _spans(axis_by_cohort[cohort], cohort, scope) for cohort in COHORTS}
    hydrated = time.monotonic()
    stage.mkdir(mode=0o700)
    forward_count = 0

    def count_forward(_module, _args):
        nonlocal forward_count
        forward_count += 1
        need(forward_count <= scope["max_native_forwards"], "EXACT_FORWARD_BUDGET")

    digests = {}
    reports = {}
    anchor = None
    with measured.frozen_eval.no_training():
        model = donor._restore(original)
        cpu_restored = time.monotonic()
        runtime = measured.cuda_owner.future_cuda_seed_and_runtime(
            {"recipe": {"seed": original["plan"]["seed"]}, "metadata": {"runtime": live}})
        device = torch.device(scope["device"])
        model.to(device)
        torch.cuda.synchronize(device)
        ready = time.monotonic()
        before = donor.legacy.cuda_state(model)
        need(before["state"] == scope["checkpoint_state_sha256"] and before["grad_none"]
             and model.training is False
             and all(p.dtype == torch.float32 and p.device == device for p in model.parameters()),
             "EXACT_FROZEN_CUDA_CHECKPOINT")
        with torch.inference_mode(), model.backbone.register_forward_pre_hook(count_forward):
            for pos, cohort in enumerate(COHORTS):
                axis = axis_by_cohort[cohort]
                spans, seam = index[cohort]
                shape = tuple(scope["shapes"][cohort])
                hashes = {arm: hashlib.sha256() for arm in ARMS}
                costs = {arm: {k: 0.0 for k in ("host_to_cuda_seconds", "synchronized_forward_seconds",
                                                "paired_forward_wall_seconds")} for arm in ARMS}
                gather_seconds = reverse_seconds = write_seconds = 0.0
                cohort_started = time.monotonic()
                with _stage_matrix(paths["staging"][2 * pos], shape) as ordered, _stage_matrix(
                        paths["staging"][2 * pos + 1], shape) as reversed_matrix:
                    matrices = dict(zip(ARMS, (ordered, reversed_matrix)))
                    for start, stop in spans:
                        began = time.monotonic()
                        packet_rows = axis["source_rows"][start:stop]
                        raw = provider.gather(packet_rows, max_rows=scope["batch_rows"])
                        gathered = time.monotonic()
                        reversed_raw = donor.order.reverse_history(raw, donor.order.SEQUENCE_KEYS)
                        gather_seconds += gathered - began
                        reverse_seconds += time.monotonic() - gathered
                        native = {}
                        for arm, packet in zip(ARMS, (raw, reversed_raw)):
                            forward_began = time.monotonic()
                            value, timing = measured._forward(model, packet, device, old_head=False)
                            costs[arm]["paired_forward_wall_seconds"] += time.monotonic() - forward_began
                            for key, seconds in timing.items():
                                costs[arm][key] += seconds
                            need(value.dtype == DTYPE and value.shape == (stop - start, *shape[1:]),
                                 "EXACT_NATIVE_PACKET_OUTPUT")
                            native[arm] = np.ascontiguousarray(value)
                        if start == seam:
                            need(anchor is None, "SINGLE_2023_CUDA_ANCHOR")
                            anchor = _anchor(prepared, axis, start, stop, raw, native)
                        wrote = time.monotonic()
                        for arm in ARMS:
                            value = native[arm]
                            matrices[arm][start:stop] = value
                            hashes[arm].update(memoryview(value).cast("B"))
                        write_seconds += time.monotonic() - wrote
                for arm in ARMS:
                    digests[cohort, arm] = hashes[arm].hexdigest()
                reports[cohort] = {
                    "rows": shape[0], "packets": len(spans),
                    "issue_ns_sha256": donor.links.data._digest(axis["issue_ns"]),
                    "source_rows_sha256": donor.links.data._digest(axis["source_rows"]),
                    "native_gather_seconds": gather_seconds, "host_reverse_seconds": reverse_seconds,
                    "matrix_write_seconds": write_seconds, "wall_seconds": time.monotonic() - cohort_started,
                    "arm_totals": costs,
                }
        after = donor.legacy.cuda_state(model)
    need(anchor is not None and forward_count == scope["max_native_forwards"] and after == before,
         "COVERED_ROLLING_AXES_AND_FROZEN_MODEL")
    verified_started = time.monotonic()
    verified = {}
    for pos, cohort in enumerate(COHORTS):
        verified[cohort] = {}
        for arm_pos, arm in enumerate(ARMS):
            i = 2 * pos + arm_pos
            proof = _verify_matrix(paths["staging"][i], tuple(scope["shapes"][cohort]), digests[cohort, arm])
            file_sha = proof.pop("file_sha256")
            verified[cohort][arm] = {"file": donor.pinned(paths["final"][i], file_sha), **proof}
    need(set(stage.iterdir()) == set(paths["staging"]), "EXACT_FOUR_STAGED_MATRICES")
    _fsync_directory(stage)
    _publish_file_noreplace(stage, final)
    _fsync_directory(root)
    need(set(final.iterdir()) == set(paths["final"]), "EXACT_ATOMIC_MATRIX_INVENTORY")
    return {
        "engine": "native frozen 2021 donor, CUDA float32",
        "cohorts": reports, "representations": verified, "validated_previous_cuda_anchor": anchor,
        "runtime": runtime, "checkpoint_state_sha256": before["state"],
        "native_forwards": forward_count, "fit_calls": 0, "optimizer_constructions": 0,
        "normalization_fits": 0, "target_payloads_opened": 0, "rolling_probabilities_scored": False,
        "test_data_used": False, "exact_unchanged_model_RNG_and_modes": True,
        "payload_preparation_seconds": hydrated - started, "strict_cpu_restore_seconds": cpu_restored - hydrated,
        "cuda_setup_and_copy_seconds": ready - cpu_restored,
        "readback_and_publication_seconds": time.monotonic() - verified_started,
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "seconds": time.monotonic() - started,
    }
