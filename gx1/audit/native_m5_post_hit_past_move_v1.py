"""Distinguish a response to the just closed move from separation of the next move."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_dev_rank_v1 as prev

train = prev.train
h, need, ref, read, diag, boot = (
    train.h,
    train.need,
    train.ref,
    train.read,
    train.diag,
    train.boot,
)
pool, a, blocks, w, HOUR = train.pool, train.a, train.blocks, train.w, train.past.HOUR
NAME = "M5_FIRST_PASSAGE_POST_HIT_PAST_MOVE_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION = (
    train.prev.score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION")
)
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="eccf63bb63d0acaf01d8c9bbabf354bb9b0bbdb7a2dfa63c4b4c2a437d4a8329",
)


def protocol():
    return dict(
        scope="Frozen original chronological folds on later TRAIN 2022, 2023, 2024. No new forecast, training, threshold, DEV payload, TEST, economic inference or scaling.",
        hypothesis="At issue t the mean conditional UP probability separates directions of the move ending at t more strongly than directions of the next move, with the same sign of past association across years.",
        clock="Join only an exact t-60 minute issue inside the fold. Its +5 to +60 endpoint is known at t. Keep unknown, equal and missing predecessors separate. Never use row offsets. Both past and future signs must be resolved and unequal for comparisons.",
        metrics="Same rows. UP minus DOWN mean P(UP) by past sign P and future sign F. P-F and P+F use common resamples. Also F conditional on past UP and on past DOWN. Fixed current groups. No rule or parameter selection.",
        past="Require P-F and P+F lower 2.5 percentiles both above zero for every year and pooled, or both upper 97.5 percentiles below zero throughout. These two one-sided conjunctions establish a common sign and larger absolute gap. Otherwise no stable dominance.",
        future="Both conditional gaps require positive lower 2.5 percentiles in all three years and pooled and both positive point estimates in each pooled phase. A diagnostic only. No claim of independence or confirmation.",
        support="Original UP and DOWN calls and current outcomes each at least 100 across at least eight UTC weeks within each previous direction. Missing support or interval cannot pass.",
        uncertainty=pool.protocol()["blocks"],
        draws=blocks.DRAWS,
        seed=blocks.SEED,
        groups=blocks.protocol()["groups"],
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    prog = goal["direction_program"]
    lane = pool.scored.check.closed(policy, prev.NAME, PARENT)
    base = pool.scored.check.closed(policy, train.NAME, prev.PARENT)
    old = read(base["plan"], train.PLAN)
    result = read(lane["result"], prev.ROOT / "RESULT.json")
    folds, inputs, evidence = pool.folds(policy)
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == prog["first_comparison"]
        and not prog["launch_authority"]
        and not prog["regime_robustness"]["scale_authority"]
        and not prog["decade"]["scaling_authorized"]
        and result["plan"] == lane["plan"]
        and result["source_unchanged"]
        and result["decision"] == prev.verdict(result["pages"], result["phases"])
        and result["decision"]["status"] == "FAIL"
        and not result["dev_fit"]
        and not result["test_data_used"]
        and old["protocol"] == train.protocol()
        and old["inputs"] == inputs
        and old["folds"] == folds
        and not old["dev_scored"]
        and not old["training_authorized"]
        and not old["TEST_authorized"]
        and not old["output_names"]
        and old["maximum_invocations"] == 1,
        "PAST_MOVE_SCOPE",
    )
    for job, link, tag in ((prev, lane, "dev_rank"), (train, base, "past_rank")):
        need(
            link["result"]
            == goal["evidence"]["post_hit_" + tag]["result"]
            == prog["decade"][tag + "_evidence"],
            "PAST_MOVE_REFERENCE",
        )
        diag.context.archive_verified(
            link["final_archive"], link["plan"], "FINAL", name=job.NAME
        )
    return dict(
        old,
        name=NAME,
        source_commit=head,
        protocol=protocol(),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        output_root=str(ROOT),
        expected_boot=read(q["host_observation"])["boot"],
        evidence=[
            q["host_observation"],
            *evidence,
            *(base[k] for k in ("terminal", "plan", "result", "final_archive")),
        ],
    )


def preceding(t, side):
    need(
        t.ndim == 1
        and t.shape == side.shape
        and len(t)
        and t.dtype == np.int64
        and (np.diff(t) > 0).all()
        and np.isin(side, [-1, 0, 1, 2]).all(),
        "PAST_MOVE_TIME",
    )
    idx = np.searchsorted(t, t - HOUR)
    lag = np.where(t[idx] == t - HOUR, side[idx], -2)
    # A separate exact lookup checks holidays, gaps and year starts without using row offsets.
    by_time = dict(zip(t.tolist(), side.tolist(), strict=True))
    need(
        np.array_equal(lag, [by_time.get(x - HOUR, -2) for x in t.tolist()]),
        "PAST_MOVE_MATCH",
    )
    return lag


def gaps(n, s):
    # First axis is previous UP/DOWN, second axis is next UP/DOWN.
    def ratio(a, b):
        return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)

    by_past = ratio(s.sum(1), n.sum(1))
    by_next = ratio(s.sum(0), n.sum(0))
    cells = ratio(s, n)
    p, f = by_past[0] - by_past[1], by_next[0] - by_next[1]
    return dict(
        past=p,
        future=f,
        minus=p - f,
        plus=p + f,
        after_up=cells[0, 0] - cells[0, 1],
        after_down=cells[1, 0] - cells[1, 1],
    )


def panel(data, take, weeks, sampling=None):
    current = take & (data["side"] > 0)
    valid = current & (data["lag"] > 0)
    missing = {
        k: int((current & (data["lag"] == code)).sum())
        for k, code in (("absent", -2), ("unknown", -1), ("equal", 0))
    }
    gap = data["recent"][valid].astype(np.float64)
    p = blocks.prob(gap)
    past, future = data["lag"][valid] == 1, data["side"][valid] == 1
    inside = (past, ~past)
    cells = [one & two for one in inside for two in (future, ~future)]
    n = np.array([x.sum() for x in cells]).reshape(2, 2)
    s = np.array([p[x].sum() for x in cells]).reshape(2, 2)
    check = [
        blocks.counts(gap[x], future[x], weeks[valid][x])["supported"] for x in inside
    ]
    points = {k: float(v) if np.isfinite(v) else None for k, v in gaps(n, s).items()}
    report = pool.scored.score.binary(gap, future)
    need(
        report["n"] + sum(missing.values()) == current.sum()
        and (
            points["future"] is None
            or abs(report["separation"] - points["future"]) < 1e-12
        ),
        "PAST_MOVE_SUM",
    )
    out = dict(
        n=len(gap),
        known=int(current.sum()),
        excluded=missing,
        supported=all(check),
        counts=n.tolist(),
        sums=s.tolist(),
        gaps=points,
        forecast=report,
    )
    if sampling is not None and out["supported"]:
        slots, weights = sampling
        ids = slots[valid]

        def sample(values):
            return np.stack(
                [
                    weights
                    @ np.bincount(ids[x], weights=values[x], minlength=weights.shape[1])
                    for x in cells
                ]
            ).reshape(2, 2, -1)

        draws = gaps(sample(np.ones_like(p)), sample(p))
        out["intervals"] = {
            k: blocks.summary(points[k], v, test=False) for k, v in draws.items()
        }
    return out


def verdict(pages):
    need(
        set(pages) == set(pool.WINDOWS)
        and set(pages["pooled"]["phases"]) == set(map(str, range(12))),
        "PAST_MOVE_WINDOWS",
    )
    missing, stops, signs = [], [], []
    for year, page in pages.items():
        z = page["groups"]["all"]
        ci = z.get("intervals", {})
        if not z["supported"] or not all(
            ci.get(k) for k in ("minus", "plus", "after_up", "after_down")
        ):
            missing.append(year)
            continue
        pos = min(ci[k]["lo"] for k in ("minus", "plus")) > 0
        neg = max(ci[k]["hi"] for k in ("minus", "plus")) < 0
        signs.append(1 if pos else -1 if neg else 0)
        for k in ("after_up", "after_down"):
            if ci[k]["lo"] <= 0:
                stops.append(year + "_" + k)
    past = (
        "UNRESOLVED"
        if missing
        else (
            "POSITIVE"
            if set(signs) == {1}
            else "NEGATIVE"
            if set(signs) == {-1}
            else "NOT_ESTABLISHED"
        )
    )
    for k, z in pages["pooled"]["phases"].items():
        if not z["supported"]:
            missing.append("phase_" + k)
        elif min(z["gaps"][v] for v in ("after_up", "after_down")) <= 0:
            stops.append("phase_" + k)
    return dict(
        status="FAIL"
        if stops
        else "UNRESOLVED"
        if missing
        else "SUPPORTED_DIAGNOSTIC_ONLY",
        past_dominance=past,
        stops=stops,
        missing=missing,
    )


def window(rows, masks):
    weeks, slots, weights = pool.stratified([d["issue"] for d in rows])
    d = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    groups = {
        k: panel(
            d,
            np.concatenate([m[k] for m in masks]),
            weeks,
            (slots, weights) if k == "all" else None,
        )
        for k in masks[0]
    }
    clock = (d["issue"] // (HOUR // 12)) % 12
    phases = {str(i): panel(d, clock == i, weeks) for i in range(12)}
    need(
        len(groups) == 50
        and np.array_equal(
            groups["all"]["counts"],
            np.sum([r["counts"] for r in phases.values()], axis=0),
        ),
        "PAST_MOVE_PHASES",
    )
    return dict(groups=groups, phases=phases)


def measure(p, guard):
    pages, months, arrays, masks = {}, {}, [], []
    for key, entry in p["folds"].items():
        old = read(entry["plan"])
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        t = d["issue"]
        need(
            pool.first.init.decade.year_axis(key, d["rows"], t) == entry["axis"]
            and pool.scored.tables(d, int(key)) == read(entry["result"])["table"],
            "PAST_MOVE_ORIGINAL",
        )
        data = dict(
            issue=t, side=d["side"], recent=d["recent"], lag=preceding(t, d["side"])
        )
        weeks = (t + 3 * pool.scored.check.decade.DAY) // blocks.WEEK
        for m, sl in w._issue_months(t, int(key)).items():
            take = np.zeros(len(t), bool)
            take[sl] = True
            months[m] = panel(data, take, weeks)
        arrays.append(data)
        masks.append(dict(blocks.masks(d, old["cuts"], old["limits"])))
        pages[key] = window([data], [masks[-1]])
    pages["pooled"] = window(arrays, masks)
    full = pages["pooled"]["groups"]["all"]
    need(
        len(months) == 36
        and full["known"] == 203026
        and full["n"] == sum(m["n"] for m in months.values())
        and h.current_live_boot() == p["expected_boot"]
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()},
        "PAST_MOVE_COMPLETE",
    )
    return dict(
        pages=pages,
        months=months,
        decision=verdict(pages),
        order_rejected=True,
        model_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "PAST_MOVE_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "PAST_MOVE_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
