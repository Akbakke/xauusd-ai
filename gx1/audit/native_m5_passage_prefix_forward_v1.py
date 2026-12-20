"""Check every sequence prediction against its restored pre-2024 compact reference."""

import re

import numpy as np
import torch

from gx1.audit import native_m5_first_passage_sequence_forward_v1 as f
from gx1.audit import native_m5_passage_prefix_initial_v1 as initial

prefix, a, h, need, read = initial.prefix, f.a, f.h, f.need, f.read
NAME = "M5_FIRST_PASSAGE_PREFIX_FORWARD_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
RUNTIME = h.EVIDENCE / (NAME + "_RUNTIME.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(h.EVIDENCE / initial.COLD / "TERMINAL.json"),
    sha256="448882d68dda8b1b26a743a577db0edcc4ea2265a9274b6871946a0a1b323179",
)


def plan():
    p = initial.session.admission(NAME, PARENT, initial.COLD)
    policy = read(h.file_ref(h.POLICY))
    warm = policy[initial.WARM.lower()]
    cold, restored = a._closed_passage(policy, initial.COLD, warm)
    first = read(warm["result"])
    spec = cold["specification"]
    runtime = h.file_ref(RUNTIME)
    live = read(runtime)
    f.cuda.core.future_cuda_require_runtime(live)
    inputs = cold["inputs"]
    years = list(prefix.YEARS)
    scale = read(cold["scale_result"])["years"]
    masks = {str(y): scale[str(y)]["control"]["row_masks_sha256"] for y in years}
    need(
        live["source_commit"] == p["source_commit"]
        and cold["years"] == spec["years"] == years
        and spec["cutoff_ns"] == prefix.CUTOFF
        and spec["prior"]["seed"] == a.base.SEED
        and spec == first["specification"]
        and cold["snapshot"] == p["snapshot"]
        and cold["cohort"]["rows"] == 212420
        and first["years"] == restored["years"]
        and restored["independent_restore_exact"]
        and restored["full_compact_forward"]
        and not restored["full_train_forward"]
        and masks == {y: v["masks"] for y, v in restored["years"].items()}
        and set(inputs)
        == {
            *map(str, years),
            *(f"PASSAGE_{y}.npz" for y in years),
            "feature_archive",
            prefix.OUTPUT,
            *initial.STATES,
        }
        and all(inputs[k] == first["outputs"][k]["arrays"] for k in initial.STATES),
        "PREFIX_FORWARD_LINEAGE",
    )
    visits = sum((v["rows"] + a.B - 1) // a.B for v in cold["cohort"]["axes"].values())
    need(visits == 831 and a.B == 256, "PREFIX_FORWARD_BUDGET")
    p.update(
        years=years,
        inputs=inputs,
        specification=spec,
        cohort=cold["cohort"],
        scale_result=cold["scale_result"],
        train_masks=masks,
        runtime=runtime,
        metadata={"runtime": live},
        maximum_native_forwards=visits,
        evidence=[
            runtime,
            p["snapshot"],
            cold["scale_result"],
            spec["prefix_result"],
            warm["terminal"],
            warm["plan"],
            warm["result"],
            warm["final_archive"],
        ],
        execution={
            "guard_limits": f.cuda.GUARD_LIMITS,
            "class": "trainer",
            "memory": "20G",
            "swap": "512M",
        },
        question="Does the restored sequence reproduce the compact initial scores on every mature TRAIN issue before 2024?",
        resources="831 ordered batches including tails. One guarded CUDA forward pass. Estimate 7-15 minutes.",
        stop="Fail on any axis, mask, score, state, RNG or guard discrepancy. No fitting, later years, TEST or relaunch.",
    )
    return p


def measure(p, guard):
    a.reset()
    guard["active_inputs"] = [p["inputs"]["feature_archive"]["path"]]
    provider = a.base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    models, states = initial.initialize(p, guard, provider)
    for k, model in models.items():
        initial.readback(
            model, states[k], a.load_named(p["inputs"][k], guard, tuple(states[k]))
        )
    saved = states[f.seq.STATE]
    saved.pop("normalization")
    need(
        np.array_equal(saved.pop("rng"), torch.get_rng_state().numpy())
        and not torch.cuda.is_initialized(),
        "FULL_CPU_RESTORE",
    )
    rows, labels, opened = [], {}, {}
    restored = read(p["parent_result"])["years"]
    compact = {k: v["compact"] for k, v in restored.items()}
    for y in prefix.YEARS:
        pack, labels[y], opened[y] = initial.train.partition(p, guard, y)
        axis = pack["source_rows"]
        need(
            a.base.previous.model._axis_report(pack["issue_ns"], axis)
            == p["cohort"]["axes"][str(y)]
            and np.array_equal(provider.issue_ns[axis], pack["issue_ns"]),
            "PREFIX_FORWARD_JOIN",
        )
        rows.append(axis)
        del pack
    indices = np.concatenate(rows)
    prefix.verify_population(
        read(p["specification"]["prefix_result"])["population"],
        indices,
        provider.issue_ns[indices],
    )
    counts = np.array(p["cohort"]["counts"], dtype=np.int64)
    result = f.frozen_forward(
        p,
        provider,
        models[f.seq.STATE],
        saved,
        counts,
        rows,
        labels,
        opened,
        compact,
        p["specification"]["prior"]["seed"],
    )
    check_result(result, p)
    return result


def check_result(result, p):
    expected = read(p["parent_result"])["years"]
    years = result["years"]
    need(
        set(years) == set(expected) == set(map(str, prefix.YEARS))
        and result["train_row_masks_sha256"] == p["train_masks"]
        and sum(v["batches"] for v in years.values()) == p["maximum_native_forwards"]
        and sum(v["rows"] for v in years.values()) == p["cohort"]["rows"]
        and all(
            re.fullmatch("[0-9a-f]{64}", v["hidden_sha256"])
            and all(v[k] == expected[y]["compact"][k] for k in f.SCORE_FIELDS)
            for y, v in years.items()
        )
        and result["full_train_forward"]
        is result["identical_initial_predictions"]
        is result["model_weights_unchanged"]
        is True
        and result["optimizer_updates"] == 0
        and result["training_authorized"]
        is result["dev_scored"]
        is result["test_data_used"]
        is result["economic_edge_proven"]
        is False
        and 0 < result["cuda_peak_reserved_bytes"] <= f.cuda.core.LARGER_VRAM_MAX
        and result["outputs"] == {},
        "PREFIX_FORWARD_RESULT",
    )
    return True
