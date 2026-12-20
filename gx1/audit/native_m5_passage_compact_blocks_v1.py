"""Frozen compact +60 TRAIN diagnosis. Calendar grouping uses issue times only."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_distance_v1 as dx

h, x, g, a, w, dm = dx.h, dx.x, dx.g, dx.a, dx.w, dx.dm
read, ref, need = dx.read, dx.ref, dx.need
ABORTED = "M5_FIRST_PASSAGE_COMPACT_BLOCKS_20261220_001"
NAME = "M5_FIRST_PASSAGE_COMPACT_BLOCKS_20261220_002"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(h.EVIDENCE / ABORTED / "TERMINAL.json"),
    sha256="3507a11a97b2c150953bf211c4b5a02740351c55206487d233c67b13ec6e5055",
)
REFERENCE = dict(
    path=str(dx.ROOT / "TERMINAL.json"),
    sha256="64d98a2a1d33928a590dba09c0be48321ebecdf30befcf36655aec903c1bec5b",
)
DRAWS, SEED = 10000, 20261220
MONTHS = tuple(str(m) for m in np.arange("2021-01", "2025-01", dtype="datetime64[M]"))


def sources():
    return sorted(
        [
            *dx.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_compact_blocks_v1.py"),
        ],
        key=lambda v: v["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    qref, runtime = ref(QUALIFICATION), ref(RUNTIME)
    q, live = read(qref), read(runtime)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[dx.NAME.lower()]
    old = x.m.closed(policy, dx.NAME, REFERENCE)
    failed = policy[ABORTED.lower()]
    t = read(PARENT)
    need(
        failed == policy["current_work"]["direction_low_adverse_work"][ABORTED.lower()]
        and failed["terminal"] == PARENT
        and failed["plan"] == t["plan"]
        and failed["claim"] == t["claim"]
        and failed["state"] == "ABORTED_CONSUMED"
        and t["status"] == "ABORTED"
        and failed["failure"] == t["failure"] == "EARLY_DEVELOPMENT_DATA_BLOCK_PERIOD"
        and failed["execution_authorized"]
        is failed["relaunch_allowed"]
        is t["relaunch_allowed"]
        is t["test_data_used"]
        is False
        and t["exit_code"] == 1
        and failed["remaining_invocations"] == t["remaining_invocations"] == 0,
        "BLOCK_ABORT_BINDING",
    )
    a.diag.context.archive_verified(
        failed["final_archive"], failed["plan"], "FINAL", name=ABORTED
    )
    prior = read(failed["plan"])
    changed_after_abort = {
        str(h.REPO / name)
        for name in (
            "gx1/audit/native_m5_passage_compact_blocks_v1.py",
            "tests/test_native_m5_passage_compact_blocks_v1.py",
            "tests/test_native_m5_passage_diagnosis_v1.py",
            "scripts/gx1_capped_run.sh",
            "tests/test_gx1_passage_handover_status.py",
        )
    }
    pins = {v["path"]: v for v in q["sources"]}
    need(
        {
            v["path"]
            for v in read(prior["qualification"])["sources"]
            if pins[v["path"]] != v
        }
        == changed_after_abort,
        "BLOCK_FIX_ONLY",
    )
    prev = read(lane["plan"], dx.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_m5_distance"]
    need(
        q["source_commit"] == live["source_commit"] == head
        and q["name"] == NAME
        and q["sources"] == sources()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == g.cuda.GUARD_LIMITS
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and lane["plan"] == proof["plan"] == old["plan"]
        and proof["result"] == lane["result"]
        and proof["terminal"] == REFERENCE
        and proof["decision"] == "NO_TARGET_CHANGE_OR_NEW_FIT"
        and proof["unvisited_rows_sha256"] == old["unvisited"]["source_rows_sha256"]
        and proof["paired_60"]["rows"] == 225177
        and prev["distances"] == [0.5, 1.0]
        and prev["years"] == list(a.TRAIN)
        and prev["factory"]["prior"]["threshold"] == 0.5
        and prev["factory"]["prior"]["delay_bars"] == 1
        and prev["output_names"] == []
        and a.B == 256
        and a.base.BAR == 300_000_000_000
        and dx.check_result(old, prev),
        "BLOCK_REFERENCE",
    )
    changed = {
        str(h.REPO / name)
        for name in (
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
            "scripts/collect_gx1_handover_readonly.py",
            "scripts/gx1_capped_run.sh",
            "tests/test_gx1_passage_handover_status.py",
            "tests/test_native_m5_passage_diagnosis_v1.py",
        )
    }
    pinned = {v["path"]: v for v in q["sources"]}
    need(
        {
            v["path"]
            for v in read(prev["qualification"])["sources"]
            if pinned[v["path"]] != v
        }
        == changed,
        "BLOCK_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=dx.NAME
    )

    revised = dict(
        prev,
        name=NAME,
        source_commit=head,
        qualification=qref,
        runtime=runtime,
        metadata=dict(runtime=live),
        parent_terminal=REFERENCE,
        preceding_terminal=PARENT,
        abort_plan=failed["plan"],
        abort_final=failed["final_archive"],
        calendar_support="Bind to unvisited issues before outcomes. January 2021 has no such issue. Give it no observations, leave Q1 aligned and require every other month.",
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        output_root=str(ROOT),
        maximum_native_forwards=1109,
        minutes=[60],
        sequence_forwards=0,
        months=list(MONTHS),
        quarter_draws=DRAWS,
        seed=SEED,
        question="Does compact +60 direction persist within months on the same TRAIN rows outside optimizer batches?",
        metrics="Primary paired rows at each distance. Also report all eligible rows per distance. Monthly and same-month same-last-side AUC, excess over marginal agreement within month, Brier improvement over 0.5, hits vs always UP, always DOWN and last M5. All twelve UTC offsets spaced an hour apart, with no row shared across offsets. No choosing periods or outcomes.",
        uncertainty="Resample sixteen intact UTC quarters with replacement, paired across distances and references. Percentiles 2.5 and 97.5, descriptive only. Time blocks may be dependent. Non-overlapping +60 paths within each offset still share input history.",
        stop="Abort on any source, label, clock, score, baseline or membership mismatch. Only call a distance stable in this diagnostic when all lower bounds are positive and all four within-year monthly AUCs exceed one half. No model or target selection, fitting, DEV or TEST.",
        estimate="Compact only, 1109 frozen batches and price replay by year. Less compute than the 750 s paired distance run. No optimizer step.",
    )
    need(
        all(
            revised[k] == v
            for k, v in prior.items()
            if k
            not in {
                "name",
                "source_commit",
                "qualification",
                "metadata",
                "runtime",
                "output_root",
            }
        ),
        "BLOCK_IDENTICAL_SCOPE",
    )
    return revised


def cell(score, up, last):
    """Sufficient statistics. Condition only on the calendar and the last known sign."""
    n = len(up)
    need(
        n > 0
        and score.shape == last.shape == up.shape == (n,)
        and up.dtype == np.bool_
        and np.isfinite(score).all()
        and (score != 0).all()
        and (np.abs(last) == 1).all(),
        "BLOCK_CELL",
    )
    rank = dm.forecast_stats(score, up)
    same = dm.timed(score, up, last)
    pos = rank["positive"]
    u = int(up.sum())
    expected = (pos * u + (n - pos) * (n - u)) / n
    return dict(
        rows=n,
        up=u,
        positive=pos,
        correct=rank["correct"],
        last=int(((last > 0) == up).sum()),
        marginal_excess=rank["correct"] - expected,
        brier_gain=n * (0.25 - rank["brier"]),
        pairs=rank["pairs"],
        wins2=rank["wins2"],
        same_pairs=same["pairs"],
        same_wins2=same["wins2"],
    )


def measures(rows):
    """For each metric use its own numerator and denominator in every resample."""
    z = {k: np.array([v[k] for v in rows], dtype=np.float64) for k in rows[0]}
    n, c, u = z["rows"], z["correct"], z["up"]
    return dict(
        vs_up=(c - u, n),
        vs_down=(c - n + u, n),
        vs_last=(c - z["last"], n),
        within_month=(z["marginal_excess"], n),
        brier=(z["brier_gain"], n),
        auc_excess=(z["wins2"] - z["pairs"], 2 * z["pairs"]),
        same_last_auc_excess=(z["same_wins2"] - z["same_pairs"], 2 * z["same_pairs"]),
    )


def summarize(months):
    keys = tuple(sorted(months))
    need(keys in (MONTHS, MONTHS[1:]), "BLOCK_MONTHS")
    series = measures([months[k] for k in keys])

    def totals(values, size):
        # Pad only additive totals, never a monthly score or a sample.
        return np.pad(values, (len(MONTHS) - len(keys), 0)).reshape(-1, size).sum(1)

    # A single draw table is reproduced for both distances and both populations.
    draws = np.random.default_rng(SEED).integers(16, size=(DRAWS, 16))
    stats = {}
    for name, (top, bottom) in series.items():

        def resample(values):
            return totals(values, 3)[draws].sum(axis=1)

        need((bottom > 0).all(), "BLOCK_PAIRS")
        low, high = np.quantile(resample(top) / resample(bottom), [0.025, 0.975])
        stats[name] = dict(
            value=float(top.sum() / bottom.sum()),
            low=float(low),
            high=float(high),
            positive_months=int((top > 0).sum()),
            zero_months=int((top == 0).sum()),
            years=(totals(top, 12) / totals(bottom, 12)).tolist(),
        )
    stable = (
        all(x["low"] > 0 for x in stats.values())
        and min(stats["auc_excess"]["years"]) > 0
    )
    return dict(metrics=stats, stable=stable)


def supported_months(issue):
    months = issue.view("datetime64[ns]").astype("datetime64[M]")
    names, counts = np.unique(months, return_counts=True)
    need(tuple(map(str, names)) == MONTHS[1:], "BLOCK_UNVISITED_CALENDAR")
    return dict(zip(map(str, names), map(int, counts), strict=True))


def calendar(issue, score, up, last, *, support=MONTHS):
    need(
        issue.dtype == np.int64
        and np.all(np.diff(issue) > 0)
        and (issue % a.base.BAR == 0).all(),
        "BLOCK_CLOCK",
    )
    month = issue.view("datetime64[ns]").astype("datetime64[M]")
    need(tuple(str(m) for m in np.unique(month)) == support, "BLOCK_PERIOD")
    starts = np.flatnonzero(np.r_[True, month[1:] != month[:-1]])

    def part(sl):
        return cell(score[sl], up[sl], last[sl])

    by_month = {
        str(month[i]): part(slice(i, j))
        for i, j in zip(starts, [*starts[1:], len(issue)], strict=True)
    }
    offsets = (issue // a.base.BAR) % 12
    by_offset = {}
    for i in range(12):
        ids = offsets == i
        need(np.all(np.diff(issue[ids]) >= 12 * a.base.BAR), "BLOCK_PATH_OVERLAP")
        by_offset[str(5 * i)] = part(ids)
    return dict(months=by_month, offsets=by_offset, summary=summarize(by_month))


def eligible(axis, key, paired, expected):
    last = axis["last"]
    mask = np.abs(last) == 1
    for k in dm.SCALES if paired else (key,):
        mask &= np.isin(axis[k], (1, 2))
    score = axis["score"][mask]
    up = axis[key][mask] == 1
    target = expected[key]["paired" if paired else "available"]
    need(
        len(up) == target["rows"]
        and int(up.sum()) == target["up"]
        and not target["compact"]["ties"]
        and dm.forecast_stats(score, up) == target["compact"]
        and dm.stats(last[mask], up) == target["last"],
        "BLOCK_REPLAY",
    )
    return axis["issue"][mask], score, up, last[mask]


def validate_sections(sections, expected):
    need(set(sections) == set(dm.SCALES), "BLOCK_SCALES")
    for k in dm.SCALES:
        need(set(sections[k]) == {"available", "paired"}, "BLOCK_MASKS")
        for mask, report in sections[k].items():
            need(
                report["summary"] == summarize(report["months"])
                and set(report["offsets"]) == {str(5 * i) for i in range(12)},
                "BLOCK_SUMMARY",
            )
            v = expected[k][mask]
            for items in (report["months"], report["offsets"]):
                for field, val in dict(
                    rows=v["rows"],
                    up=v["up"],
                    positive=v["compact"]["positive"],
                    correct=v["compact"]["correct"],
                    last=v["last"]["correct"],
                ).items():
                    need(
                        sum(cell[field] for cell in items.values()) == val,
                        "BLOCK_TOTAL",
                    )
                need(
                    abs(
                        sum(cell["brier_gain"] for cell in items.values()) / v["rows"]
                        + v["compact"]["brier"]
                        - 0.25
                    )
                    < 1e-14,
                    "BLOCK_BRIER",
                )
    for part in ("months", "offsets"):
        for label, small in sections["control"]["paired"][part].items():
            unit = sections["M5"]["paired"][part][label]
            need(
                small["rows"] == unit["rows"] and small["positive"] == unit["positive"],
                "BLOCK_SHARED",
            )
    return True


def checked_axis(pack, target, clock, logits, tape, index, reference):
    issue = pack["issue_ns"]
    scores, _ = dm.issue_scores(logits, clock)
    unit = a.first.competing_passage(
        tape, pack, a.base.FIT_END, delay=1, unit_atr_tf="M5"
    )
    support = w.digest(
        dict(
            issue_ns=issue,
            source_rows=pack["source_rows"],
            **{
                f: unit[f]
                for f in ("outcome", "event_lead", "risk_end_lead", "atr_asof")
            },
        )
    )
    need(support == reference["support"]["M5"], "BLOCK_UNIT")
    axis = dict(
        issue=issue,
        source_rows=pack["source_rows"],
        last=pack["current_sign"].astype(np.int64) - 1,
        score=scores[:, dm.side.MINUTES.index(60)],
        control=dm.state(target[0].numpy(), target[1].numpy(), 12),
        M5=dm.state(unit["risk_end_lead"], unit["outcome"], 12),
    )
    part = dx.select(axis, index["unvisited"])
    expected = reference["unvisited"]
    need(
        dx.sha(part["source_rows"]) == expected["source_rows_sha256"]
        and dm.transition(part["control"], part["M5"])
        == expected["by_minute"]["60"]["transition"],
        "BLOCK_ROWS",
    )
    for k in dm.SCALES:
        for paired in (True, False):
            eligible(part, k, paired, expected["by_minute"]["60"])
    return part


def check_result(out, p):
    old = read(p["parent_result"])
    need(
        out["model_weights_unchanged"] is out["reference_replay"] is True
        and out["checkpoint_sha256"] == old["checkpoint_sha256"]
        and out["source_rows_sha256"] == old["unvisited"]["source_rows_sha256"]
        and out["native_forwards"] == p["maximum_native_forwards"]
        and out["optimizer_updates"]
        == out["gradient_calls"]
        == out["sequence_forwards"]
        == 0
        and out["selection"]
        is out["training_authorized"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is False,
        "BLOCK_FINAL",
    )
    counts = out["unvisited_by_month"]
    need(
        tuple(sorted(counts)) == MONTHS[1:]
        and sum(counts.values()) == old["unvisited"]["rows"]
        and all(
            tuple(sorted(rep["months"])) == MONTHS[1:]
            and all(0 < rep["months"][m]["rows"] <= counts[m] for m in counts)
            for section in out["sections"].values()
            for rep in section.values()
        ),
        "BLOCK_MONTH_SUPPORT",
    )
    return validate_sections(out["sections"], old["unvisited"]["by_minute"]["60"])


@torch.no_grad()
def frozen(p, guard):
    models, provider, *first = w.build(p, guard)
    source = read(p["long_result"])
    opts = x.m.restore(p, guard, models, source, w.CHECKPOINT, 80)
    for model in models.values():
        model.eval()
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = a.source._dynamic_train_prefix(
        a.base.raw_owner.load_tape({"inputs": p["raw"]}), a.base.FIT_END
    )
    guard["active_inputs"] = []
    old = read(p["parent_result"])
    parts = []
    count = 0
    for year in a.TRAIN:
        key = str(year)
        if year == a.TRAIN[0]:
            pack, target, clock = first
            del first
        else:
            pack, z, clock = w.partition(p, guard, year)
            target = a.tensors(z)
            del z
        need(
            np.array_equal(provider.issue_ns[pack["source_rows"]], pack["issue_ns"]),
            "BLOCK_SOURCE_ROWS",
        )
        index = dx.d.cohort(p["blocks"][key], len(clock))
        logits = [
            models["compact"](torch.from_numpy(pack["values"][sl]).to("cuda:0")).cpu()
            for sl in a.batches(len(clock))
        ]
        count += len(logits)
        parts.append(
            checked_axis(
                pack, target, clock, torch.cat(logits), tape, index, old["years"][key]
            )
        )
        print("COMPACT_BLOCKS", year, len(clock), count, flush=True)
        del pack, target, clock, logits
    axis = dx.join(parts)
    expected = old["unvisited"]["by_minute"]["60"]
    counts = supported_months(axis["issue"])
    sections = {
        k: {
            scope: calendar(
                *eligible(axis, k, scope == "paired", expected), support=tuple(counts)
            )
            for scope in ("paired", "available")
        }
        for k in dm.SCALES
    }
    digest = w.digest(w.snapshot(models, opts, 80, source["trajectory"]))
    need(
        digest == source["final_sha256"]
        and all(not m.training for model in models.values() for m in model.modules())
        and all(
            v.grad is None for model in models.values() for v in model.parameters()
        ),
        "BLOCK_FROZEN",
    )
    out = dict(
        sections=sections,
        unvisited_by_month=counts,
        source_rows_sha256=dx.sha(axis["source_rows"]),
        reference_replay=True,
        model_weights_unchanged=True,
        checkpoint_sha256=digest,
        native_forwards=count,
        gradient_calls=0,
        sequence_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        limitation="TRAIN only. Cohorts depend on observed outcomes. Shared priors and overlapping histories. Quarter resampling is descriptive with only 16 blocks. No threshold selection, independent confirmation or net edge.",
    )
    check_result(out, p)
    return out


def measure(p, guard):
    with patch.object(torch.optim.AdamW, "step", dx.ci.ht.ea.ad.forbid):
        return frozen(p, guard)
