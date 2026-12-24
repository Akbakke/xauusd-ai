"""Compare existing M5 forecasts with the trailing-hour sign, including both legs."""

import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_post_hit_h1_t75_semivar_v1 as prev

h, ref, read, need = prev.h, prev.ref, prev.read, prev.need
diag, boot, blocks, pool, BAR = prev.diag, prev.boot, prev.blocks, prev.pool, prev.BAR
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_TURNS_20261224_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="a11a51015a9d635ae70f4b5690c8c8f72e2af2b03926570b1569e1d1d30b6be6",
)
ORDERS = (("up_down", 1), ("down_up", -1))


def protocol():
    return dict(
        scope="Reused TRAIN only. Frozen predictions and paired four-week blocks. No model calls.",
        gate={
            "question": "Does the frozen equal-start shared touch gap beat the sign of the trailing hour on matched unique firsts and on capturing both legs at a rolling reassessment? First point estimates already seen. One descriptive comparison, no model selection.",
            "input": "Keep all 2022, 2023 and 2024 later TRAIN clocks, 0.75 H1 ATR14, 12 future M5 bars per issue, the full-day purge and 13 consecutive closed M5 prices through each issue. Reproduce the 81,905 matched firsts and raw recheck counts before interpretation. Zero score is a miss. Incomplete, neither and same-bar firsts have no direction.",
            "links": "At the close of the M5 bar of the first touch use the forecast already issued there and its new hour. Match exact time in the same year. Require valid history and an unambiguous first at both ends to score a pair. Count excluded origins and distinct second clocks. Report continuation and opposite first separately, both orders and both correct. No selection by prediction. These are overlapping outcome-conditioned pairs.",
            "checks": "Compare correct calls, both recalls and matched wins and losses. Use shared minus net, 10000 common four-week UTC moving-block resamples within year with seed 20261221. Assign each pair to its origin week. Report 95 percent intervals per year and pooled. Retain 36 months, 50 contexts and prior ranking, bias and calibration readouts. Reconcile exact counts against months and the original rolling pairs. No subgroup search.",
            "stop": "A descriptive advantage requires positive lower 95 percent bounds on both first accuracy and both-correct turns pooled and in 2024, no loss on either recall, either turn order or continuations there, and correct calls on each side every year. Require every endpoint on at least 100 outcomes over eight weeks in each year and no empty resample, otherwise unresolved. Count zero correct as failure even when precision is undefined. No tuning, training, scale, DEV, TEST or trading.",
        },
    )


def parent(policy):
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    d = goal["direction_program"]["decade"]
    lane = prev.score.scored.check.closed(policy, prev.NAME, PARENT)
    prior, result = read(lane["plan"]), read(lane["result"])
    need(
        work["latest_terminal"] == PARENT == goal["evidence"]["post_hit_h1_t75_semivar"]["terminal"]
        and lane["result"] == d["h1_t75_semivar_evidence"] == goal["evidence"]["post_hit_h1_t75_semivar"]["result"]
        and prior["score_result"] == d["h1_t75_equal_score_evidence"]
        and prior["name"] == prev.NAME and prior["protocol"] == prev.protocol()
        and prior["years"] == [2022, 2023, 2024] and prior["maximum_invocations"] == 1
        and prior["source_spec"]["cutoff_ns"] == prev.hour.moves.decade.END
        and len(prior["inputs"]) == len({x["path"] for x in prior["inputs"].values()}) == 22
        and not any(prior[k] for k in ("dev_scored", "TEST_authorized", "training_authorized", "selection",
                                       "output_names", "optimizer_updates", "model_forwards"))
        and result["plan"] == lane["plan"] and result["source_unchanged"] and not result["test_data_used"]
        and result["decision"] == prev.verdict(result["pages"]) and result["decision"]["status"] == "FAIL"
        and result["pages"]["pooled"]["eligible_first"] == 81905
        and (blocks.SEED, blocks.DRAWS, blocks.BLOCK) == (20261221, 10000, 4),
        "TURNS_PARENT",
    )
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=prev.NAME)
    return lane, prior


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    program = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]["direction_program"]
    d = program["decade"]
    need(
        q["name"] == NAME and q["source_commit"] == head and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"] and q["sources"] and all(ref(h.typed(s)) == s for s in q["sources"])
        and q["first_comparison"] == program["first_comparison"] and d["h1_t75_turns_gate"] == protocol()["gate"]
        and not program["launch_authority"] and not d["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"],
        "TURNS_SCOPE",
    )
    lane, prior = parent(policy)
    return dict(
        prior, name=NAME, output_root=str(ROOT), source_commit=head, qualification=ref(QUALIFICATION),
        expected_boot=read(q["host_observation"])["boot"], protocol=protocol(), parent_terminal=PARENT,
        parent_plan=lane["plan"], parent_result=lane["result"], parent_final=lane["final_archive"],
        evidence=[q["host_observation"], *prior["evidence"]],
    )


def links(issue, side, lead):
    """Join by exact issue time within one fold and cross-check by ordinal position."""
    need(
        issue.ndim == 1 and len(issue) and issue.dtype == np.int64 and (np.diff(issue) > 0).all()
        and not (issue % BAR).any() and issue.shape == side.shape == lead.shape and lead.dtype.kind in "iu"
        and np.isin(side, (-1, 0, 1)).all() and ((lead >= 0) & (lead <= 12)).all()
        and np.array_equal(side == 0, lead == 0),
        "TURNS_CLOCK",
    )
    i = np.flatnonzero(side)
    clock = issue[i] + lead[i].astype(np.int64) * BAR
    j = np.searchsorted(issue, clock)
    inside = j < len(issue)
    need(
        np.array_equal(issue[j[inside]], clock[inside])
        and np.array_equal(j[inside], (i + lead[i])[inside])
        and np.array_equal(inside, i + lead[i] < len(issue)),
        "TURNS_EXACT_M5",
    )
    return i[inside], j[inside]


def paired(shared, net, weeks, slots, weights):
    need(
        shared.ndim == 1 and shared.dtype == net.dtype == bool and shared.shape == net.shape == weeks.shape == slots.shape
        and weights.ndim == 2 and len(weights) and ((slots >= 0) & (slots < weights.shape[1])).all(),
        "TURNS_PAIR",
    )
    diff = shared.astype(np.int8) - net
    won, lost = int((diff > 0).sum()), int((diff < 0).sum())
    need(won - lost == int(shared.sum()) - int(net.sum()), "TURNS_WINS")
    width = weights.shape[1]
    count = weights @ np.bincount(slots, minlength=width)
    delta = None
    if len(diff) and (count > 0).all():
        total = weights @ np.bincount(slots, weights=diff, minlength=width)
        delta = blocks.summary(diff.mean(), total / count, test=False)
    return dict(
        n=len(diff), weeks=len(np.unique(weeks)), shared=int(shared.sum()), net=int(net.sum()),
        won=won, lost=lost, delta=delta,
    )


def origins(data, original):
    """Reconcile all original links before requiring trailing history at both ends."""
    side = np.where(data["known"], data["first"], 0)
    i, j = links(data["issue"], side, data["lead"])
    hit = np.sign(data["shared"]) == side
    for order, sign in ORDERS:
        baseline = original[order]
        ix = side[i] == sign
        turn = ix & (side[j] == -sign)
        a, b = hit[i[turn]], hit[j[turn]]
        need(
            baseline["origins"] == (side == sign).sum() and baseline["in_year"] == ix.sum()
            and baseline["complete"] == data["full"][j[ix]].sum()
            and baseline["opposite_first"] == turn.sum()
            and baseline["distinct_rechecks"] == len(np.unique(j[turn]))
            and baseline["shared"] == dict(first=int(a.sum()), second=int(b.sum()), both=int((a & b).sum())),
            "TURNS_REPLAY:" + order,
        )
    step = np.zeros_like(side, dtype=np.int64)
    step[i] = j - i
    return step


def samples(data):
    """Outcome-dependent masks are for measurement only. Each sample is indexed at its origin."""
    step, side = data["step"], data["first"]
    idx = np.arange(len(step)) + step
    first = data["known"] & data["valid"]
    linked = first & (step > 0)
    usable = linked & first[idx]
    turn = usable & (side != side[idx])
    stay = usable & ~turn
    correct = np.column_stack([np.sign(data[k]) == side for k in ("shared", "net")])
    second = correct[idx]
    both = correct & second
    events = dict(
        first=(first, correct), up=(first & (side == 1), correct), down=(first & (side == -1), correct),
        turns=(turn, both), turns_first=(turn, correct), turns_second=(turn, second),
        continuation=(stay, both), continuation_second=(stay, second),
    )
    for order, sign in ORDERS:
        events[order] = (turn & (side == sign), both)
    return idx, linked, events


def counts(events, take):
    result = {}
    for label, (mask, hits) in events.items():
        use = mask & take
        result[label] = [int(use.sum()), *hits[use].sum(0).tolist()]
    return result


def evaluate(data, take, idx, linked, events, weights):
    report = {}
    for label, (mask, hits) in events.items():
        use = mask & take
        report[label] = paired(*hits[use].T, data["weeks"][use], data["slots"][use], weights)
        if label in ("turns", "continuation"):
            report[label]["distinct"] = len(np.unique(idx[use]))
    check = take & linked
    excluded = dict(
        outside=int((take & events["first"][0] & ~linked).sum()),
        unknown=int((check & ~data["known"][idx]).sum()),
        missing_history=int((check & data["known"][idx] & ~data["valid"][idx]).sum()),
    )
    need(
        report["first"]["n"] == sum(excluded.values()) + report["turns"]["n"] + report["continuation"]["n"]
        and all(report["turns"][k] == sum(report[o][k] for o, _ in ORDERS) for k in ("n", "shared", "net")),
        "TURNS_COVERAGE",
    )
    return dict(rows=int(take.sum()), excluded=excluded, metrics=report)


def verdict(pages):
    need(set(pages) == set(pool.WINDOWS), "TURNS_WINDOWS")
    missing, stops = [], []
    for key, page in pages.items():
        for label, row in page["metrics"].items():
            if row["delta"] is None or row["n"] < 100 or row["weeks"] < 8:
                missing.append(key + "_" + label)
                continue
            if label in ("up", "down") and not row["shared"]:
                stops.append(key + "_" + label + "_no_hits")
            if key in ("pooled", "2024"):
                if label in ("first", "turns") and row["delta"]["lo"] <= 0:
                    stops.append(key + "_" + label + "_interval")
                if label in ("up", "down", "up_down", "down_up", "continuation") and row["shared"] < row["net"]:
                    stops.append(key + "_" + label)
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "DESCRIPTIVE_ONLY",
        missing=sorted(missing), stops=sorted(stops),
    )


def measure(p, guard):
    t, prices, m5 = prev.hour.moves.size_source(p, guard)
    scale = prev.frozen.scale.checked_h1(t, prices)
    reference, matched = read(p["score_result"]), read(p["parent_result"])
    folds, groups = {}, {}
    for year, file in zip(prev.metrics.YEARS, prev.frozen.FILES, strict=True):
        data, groups[year] = prev.fold(p, guard, year, file, t, prices, m5, scale, reference)
        data["step"] = origins(data, reference["rolling_pairs"][year])
        folds[year] = data
    data = {k: np.concatenate([v[k] for v in folds.values()]) for k in folds["2022"]}
    groups = {k: np.concatenate([v[k] for v in groups.values()]) for k in groups["2022"]}
    data["weeks"], data["slots"], weights = pool.stratified([v["issue"] for v in folds.values()])
    idx, linked, events = samples(data)
    pages, months = {}, {}
    for year in pool.WINDOWS:
        take = groups["all"] if year == "pooled" else data["years"] == int(year)
        page = pages[year] = evaluate(data, take, idx, linked, events, weights)
        page["contexts"] = {}
        for group, mask in groups.items():
            values = counts(events, take & mask)
            prior = matched["pages"][year]["panels"][group]
            need(
                values["first"] == [prior["net"]["n"], prior["shared"]["correct"], prior["net"]["correct"]]
                and all(values[s] == [prior["net"]["support"][s]["outcomes"]["n"],
                                       *[prior[k]["support"][s]["correct"] for k in ("shared", "net")]]
                        for s in ("up", "down")),
                "TURNS_MATCH:" + year + group,
            )
            page["contexts"][group] = values
        if year == "pooled":
            continue
        for month, sl in blocks.w._issue_months(folds[year]["issue"], int(year)).items():
            subset = np.zeros_like(take)
            subset[np.flatnonzero(take)[sl]] = True
            months[month] = counts(events, subset)
            old = matched["months"][month]
            need(months[month]["first"] == [old["net"]["n"], old["shared"]["correct"], old["net"]["correct"]],
                 "TURNS_MONTH")
    need(
        len(months) == 36 and len(groups) == 50 and pages["pooled"]["metrics"]["first"]["n"] == 81905
        and all(
            [v[k] for k in ("n", "shared", "net")] ==
            np.sum([m[label] for month, m in months.items() if year == "pooled" or month.startswith(year)], axis=0).tolist()
            for year, page in pages.items() for label, v in page["metrics"].items()
        )
        and h.current_live_boot() == p["expected_boot"] and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()},
        "TURNS_COMPLETE",
    )
    return dict(
        pages=pages, months=months, count_order=["n", "shared", "net"], decision=verdict(pages),
        model_forwards=0, gradient_calls=0, optimizer_updates=0, training_authorized=False, selection=False,
        dev_fit=False, dev_scored=False, test_data_used=False, scaling_authorized=False,
        independent_confirmation=False, economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "TURNS_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "TURNS_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
