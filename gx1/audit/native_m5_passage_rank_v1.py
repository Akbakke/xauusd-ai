"""Frozen first-side rank reconciliation on the original TRAIN panel only."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_cross_v1 as x

ht, h, need, read, ref = x.ht, x.h, x.need, x.read, x.ref
NAME = "M5_FIRST_PASSAGE_RANK_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = x.m.run.side(NAME, "PLAN")
RUNTIME = x.m.run.side(NAME, "RUNTIME")
QUALIFICATION = x.m.run.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(x.ROOT / "TERMINAL.json"),
    sha256="65a499385ec7f9c9f9c6069a4cb4dae02960f669bf767bab5fcf8f0d4de7dc97",
)


def sources():
    return sorted(
        [
            *x.sources(),
            ref(h.REPO / "gx1/models/native_m5_first_passage_conditional_v1.py"),
            ref(h.REPO / "tests/test_native_m5_first_passage_conditional_v1.py"),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_rank_v1.py"),
        ],
        key=lambda v: v["path"],
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    qref, runtime = ref(QUALIFICATION), ref(RUNTIME)
    q, live = read(qref), read(runtime)
    x.g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[x.NAME.lower()]
    parent = x.m.closed(policy, x.NAME, PARENT)
    prev = read(lane["plan"], x.PLAN)
    fix = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"][
        "evidence"
    ]["passage_side_rank"]
    need(
        q["source_commit"] == live["source_commit"] == head
        and q["name"] == NAME
        and q["sources"] == sources()
        and q["cases_passed"] > 0
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["real_models_or_data_loaded"] is False
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == x.g.cuda.GUARD_LIMITS
        and prev["parent_terminal"] == x.PARENT
        and x.check_result(parent, prev)
        and fix["earlier_references"]["cross"] == lane["result"]
        and fix["focused_tests_passed"] == 99,
        "RANK_SOURCE",
    )
    pinned = {v["path"]: v for v in q["sources"]}
    paths = {
        str(h.REPO / f)
        for f in (
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
            "gx1/audit/native_m5_passage_cross_v1.py",
            "scripts/collect_gx1_handover_readonly.py",
            "scripts/gx1_capped_run.sh",
            "tests/test_gx1_passage_handover_status.py",
            "tests/test_native_m5_passage_diagnosis_v1.py",
        )
    }
    corrections = [v for v in fix["sources"] if v["path"] in pinned]
    need(
        len(corrections) == 5
        and all(pinned[v["path"]] == v for v in corrections)
        and all(
            pinned[v["path"]] == v
            or v["path"] in paths
            or pinned[v["path"]] in corrections
            for v in read(prev["qualification"])["sources"]
        ),
        "RANK_DRIFT",
    )
    x.a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=x.NAME
    )
    need(
        len(prev["inputs"]) == 13
        and prev["years"] == list(x.a.TRAIN)
        and prev["training_authorized"]
        is prev["dev_scored"]
        is prev["selection"]
        is prev["TEST_authorized"]
        is False
        and prev["optimizer_updates"] == 0
        and prev["maximum_invocations"] == 1
        and prev["cases"] == list(x.CASES)
        and prev["maximum_native_forwards"] == 512
        and prev["maximum_readout_replays"] == 1024,
        "RANK_TRAIN",
    )
    return dict(
        prev,
        name=NAME,
        source_commit=head,
        qualification=qref,
        runtime=runtime,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_result=lane["result"],
        parent_plan=lane["plan"],
        parent_final=lane["final_archive"],
        hit_time_result=prev["parent_result"],
        output_root=str(ROOT),
        question="Does preserving equal open-step odds change any +60 pair in the four frozen CROSS cases?",
        metrics="Enumerate old/new loss, tie and win transitions for common UP vs DOWN pairs at +60, pooled and matched within year and hit time. Check all six horizons and 2023 and 2024 separately.",
        stop="Stop on any drift of panel, logits, states, support, loss, hit-time diagnostics or disagreement with explicit pair counts. No optimizer updates, gradients, selection, DEV or TEST.",
        estimate="Two guarded frozen TRAIN passes plus four readout evaluations, about five minutes.",
    )


def transitions(old, new, up, group):
    """Rows and columns are old and corrected loss, tie, win on an UP/DOWN pair."""
    need(
        old.shape == new.shape == up.shape == group.shape
        and old.ndim == 1
        and up.dtype == np.bool_
        and np.isfinite(old).all()
        and np.isfinite(new).all(),
        "RANK_ARRAYS",
    )
    table = np.zeros(9, dtype=np.int64)
    for key in np.unique(group):
        subset = group == key
        pos = np.flatnonzero(subset & up)
        neg = np.flatnonzero(subset & ~up)
        if not len(neg):
            continue
        for start in range(0, len(pos), 64):
            take = pos[start : start + 64, None]
            a = np.sign(old[take] - old[neg]).astype(np.int8)
            b = np.sign(new[take] - new[neg]).astype(np.int8)
            table += np.bincount((4 + 3 * a + b).ravel(), minlength=9)
    return table.reshape(3, 3)


def compare(logits, target, clock, last, years):
    end, code = target
    valid = ((code == 1) | (code == 2)) & (last.abs() == 1)
    gap = (logits[:, :, 1].double() - logits[:, :, 2].double()).numpy()
    opened = (clock[:, 1:] & clock[:, :1]).numpy()
    scores = torch.cat(
        [
            x.a.risk.cumulative(logits[i], clock[i])[:, ht.ea.d.side.INDEX, 1:3]
            for i in x.a.batches(len(last))
        ]
    ).numpy()
    out = {}
    for j, (minute, k) in enumerate(
        zip(ht.ea.d.side.MINUTES, ht.ea.d.side.INDEX, strict=True)
    ):
        keep = (valid & (end <= k + 1)).numpy()
        up = code.numpy()[keep] == 1
        steps = opened[keep, :k]
        d = gap[keep, :k]
        need(steps.any(1).all() and (scores[keep, j] > 0).all(), "RANK_CLOCK")
        first = d[np.arange(len(d)), steps.argmax(1)]
        same = ((d == first[:, None]) | ~steps).all(1)
        vals = np.log(scores[keep, j])
        old = vals[:, 0] - vals[:, 1]
        new = np.where(same, first, old)
        item = dict(
            rows=len(up),
            constant=int(same.sum()),
            changed_scores=int((old != new).sum()),
            max_abs_delta=float(np.max(np.abs(old - new))),
            pairs=int(up.sum() * (~up).sum()),
            before=ht.wins(old, up),
            after=ht.wins(new, up),
        )
        if minute == 60:
            year = years[keep]
            lead = end.numpy()[keep]
            pooled = transitions(old, new, up, np.zeros_like(year))
            by_year = {}
            for y in np.unique(year):
                take = year == y
                by_year[str(y)] = transitions(
                    old[take], new[take], up[take], lead[take]
                ).tolist()
            item.update(pooled=pooled.tolist(), by_year=by_year)
        out[str(minute)] = item
    return out


def check_table(matrix, before, after):
    t = np.asarray(matrix)
    need(
        t.shape == (3, 3)
        and t.dtype.kind in "iu"
        and (t >= 0).all()
        and t.sum() == before["pairs"] == after["pairs"] > 0
        and (t.sum(1) @ np.arange(3)) / (2 * t.sum()) == before["auc"]
        and (t.sum(0) @ np.arange(3)) / (2 * t.sum()) == after["auc"],
        "RANK_PAIRS",
    )


def check_result(out, p):
    prev = read(p["parent_result"])
    need(
        out["rank_audit"]
        is out["model_weights_unchanged"]
        is out["frozen_cross"]
        is True
        and out["training_authorized"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["selection"]
        is False
        and out["gradient_calls"] == out["optimizer_updates"] == 0
        and out["native_forwards"] == p["maximum_native_forwards"]
        and out["readout_replays"] == p["maximum_readout_replays"]
        and out["after"] == prev["after"]
        and out["checkpoint_sha256"] == prev["checkpoint_sha256"]
        and out["panel_rows"] == x.g.N
        and out["panel_rows_sha256"]
        == prev["panel_rows_sha256"]
        == p["panel_rows_sha256"]
        and set(out["cases"]) == set(x.CASES)
        and out["effects"] == x.decompose(out["cases"]),
        "RANK_COMPLETE",
    )
    for name, current in out["cases"].items():
        original = prev["cases"][name]
        need(
            all(current[k] == original[k] for k in ("logits_sha256", "at_hit"))
            and all(
                current["scores"][k] == original["scores"][k]
                for k in ("nll", "gaps", "rows")
            ),
            "RANK_IDENTITY",
        )
        ranks = current["rank_check"]
        need(set(ranks) == set(map(str, ht.ea.d.side.MINUTES)), "RANK_HORIZONS")
        for minute, diagnostic in ranks.items():
            before, after = [
                v["scores"]["by_minute"][minute]["common"] for v in (original, current)
            ]
            n = diagnostic["pairs"]
            need(
                diagnostic["rows"] == before["rows"] == after["rows"]
                and n == before["actual_up"] * before["actual_down"]
                and 0
                <= diagnostic["changed_scores"]
                <= diagnostic["constant"]
                <= diagnostic["rows"]
                and diagnostic["max_abs_delta"] < 1e-12
                and diagnostic["before"] / (2 * n) == before["auc"]
                and diagnostic["after"] / (2 * n) == after["auc"],
                "RANK_PARITY",
            )
        sixty = ranks["60"]
        a, b = original["fixed"], current["fixed"]
        ht.verify_strata(b)
        ht.check_ranks(b, current["scores"]["by_minute"]["60"]["common"])
        check_table(sixty["pooled"], a["overall"], b["overall"])
        years = sixty["by_year"]
        need(set(years) == set(a["years"]) == set(b["years"]), "RANK_YEARS")
        for y, v in years.items():
            check_table(v, a["years"][y]["matched"], b["years"][y]["matched"])
        check_table(np.sum(list(years.values()), axis=0), a["matched"], b["matched"])
    return True


def measure(p, guard):
    with patch.object(torch.optim.AdamW, "step", ht.ea.ad.forbid):
        out = x.collect(p, guard, read(p["hit_time_result"]), compare=compare)
    out["rank_audit"] = True
    check_result(out, p)
    return out
