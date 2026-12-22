"""Conditional ranking at the same local clock and M5 DI within each TRAIN week."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from gx1.audit import native_m5_post_hit_fold_parts_v1 as parts

pool = parts.pool

h, diag, need, read, ref = pool.h, pool.diag, pool.need, pool.read, pool.ref
boot, a, blocks, scored = pool.boot, pool.a, pool.blocks, pool.scored
NAME = "M5_FIRST_PASSAGE_POST_HIT_MATCHED_CLOCK_20261222_001"
PARENT_NAME = parts.NAME
PARENT = dict(
    path=str(parts.ROOT / "TERMINAL.json"),
    sha256="c08dfef2a5cf2f047bce5e08b0986f2837305005c17f93bc1c5d0f04cbfe67c6",
)
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
SCOPE = "One fixed TRAIN discrimination check. Match all scheduled issues on UTC week, New York five-minute slot and signed M5 DI on distinct days. No fitting, new forecasts, tuning, DEV, TEST, selection, trade or scaling."
MODELS = (*parts.OWNERS, "pcontrast")
DAY = scored.check.decade.DAY


def protocol():
    return dict(
        scope=SCOPE,
        columns=list(parts.NAMES),
        seed=blocks.SEED,
        draws=blocks.DRAWS,
        hypothesis="The 2021-start model ranks opposite outcomes beyond within-week level, New York time of day and M5 DI sign in later TRAIN years.",
        match="Every unordered pair of scheduled issues inside one validation year and Monday UTC week, on distinct New York dates at identical five-minute clock and last closed M5 di_spread_signed sign, including zero separately. At least one hour apart. Freeze indices without outcomes or model scores.",
        score="Count every scheduled pair and the unknown, flat, same direction or opposite outcomes. Conditional rank uses the opposite-outcome pairs only, half credit for ties. Compare later vs earlier issue via sigmoid of frozen logit difference. Both fixed fold priors give 0.5. Brier and log loss changes versus 0.5 are conditional pair metrics, not single-row forecasts. Decompose mean UP-minus-DOWN score using the two frozen accounting identities.",
        support="At least 100 pairs and eight weeks in each outcome order and predicted order. A zero denominator in a draw is unresolved. Full months by later issue are descriptive only.",
        gate="One conjunction. Recent 2024 and pooled one-sided 95 percent lower rank bounds above 0.5 and upper Brier and log loss changes below zero. Each year needs support and all three point improvements. A failed or unknown requirement stops the hypothesis. History and PCONTRAST are descriptive controls only.",
        uncertainty="Paired 10000 moving block draws of four UTC weeks per year on weekly sums of all dependent pairs. Preserve calendar gaps and partial weeks. Pool within-year pairs only. Report marginal intervals. No subgroup tests.",
        limitation="Reused TRAIN only. A pair comparison requires two outcomes. No trading rule, independent confirmation, economic conclusion, choice of model or scaling.",
    )


def frozen(policy):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    parent = scored.check.closed(policy, PARENT_NAME, PARENT)
    prior = read(parent["plan"], parts.PLAN)
    out = read(parent["result"], parts.ROOT / "RESULT.json")
    folds, inputs, evidence = pool.folds(policy)
    need(
        parent["result"]
        == goal["evidence"]["post_hit_fold_parts"]["result"]
        == goal["direction_program"]["decade"]["fold_parts_evidence"]
        and out["plan"] == parent["plan"]
        and out["source_unchanged"]
        and prior["folds"] == folds
        and prior["protocol"] == parts.protocol()
        and all(prior["inputs"][k] == v for k, v in inputs.items())
        and parts.check_result(out, prior)
        and out["decision"]["status"] == "FAIL"
        and scored.regimes.TF[0] == "M5"
        and scored.regimes.FIELDS[0] == "di_spread_signed",
        "CLOCK_PARENT",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=PARENT_NAME)
    for file in parts.FILES:
        inputs[file] = out["outputs"][file]["arrays"]
        h.typed(inputs[file], parts.ROOT / file)
    need(len({i["path"] for i in inputs.values()}) == len(inputs) == 6, "CLOCK_BINDINGS")
    return folds, inputs, evidence


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    parent = scored.check.closed(policy, PARENT_NAME, PARENT)
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and program["decade"]["one_epoch_gate"] == scored.ten.evaluation()
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"],
        "CLOCK_SCOPE",
    )
    results, inputs, evidence = frozen(policy)
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=evidence,
        folds=results,
        years=[job.YEAR for job in pool.FOLDS],
        axes={k: v["axis"] for k, v in results.items()},
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        expected_boot=read(q["host_observation"])["boot"],
        maximum_invocations=1,
        model_forwards=0,
        optimizer_updates=0,
        selection=False,
        training_authorized=False,
        dev_scored=False,
        TEST_authorized=False,
    )


def match(issue, scheduled, direction):
    """No targets or model scores enter the pair index."""
    need(
        len(issue) == len(scheduled) == len(direction) > 0
        and scheduled.dtype == bool
        and np.all(np.diff(issue) > 0)
        and np.isfinite(direction).all()
        and (issue % (DAY // 288) == 0).all(),
        "CLOCK_AXIS",
    )
    ny = ZoneInfo("America/New_York")
    week = (issue + 3 * DAY) // blocks.WEEK
    week -= week[0]
    seen, left, right = {}, [], []
    for i in np.flatnonzero(scheduled):
        at = datetime.fromtimestamp(int(issue[i] // 10**9), ny)
        key = (week[i], at.hour, at.minute, int(np.sign(direction[i])))
        group = seen.setdefault(key, [])
        for day, j in group:
            if at.date() != day and issue[i] - issue[j] >= DAY // 24:
                left.append(j)
                right.append(i)
        group.append((at.date(), i))
    lhs, rhs = np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64)
    need(np.array_equal(week[lhs], week[rhs]) and (lhs < rhs).all(), "CLOCK_ORDER")
    return week, lhs, rhs


def outcomes(side, lhs, rhs):
    x, y = side[lhs], side[rhs]
    known = (x >= 0) & (y >= 0)
    both = (x > 0) & (y > 0)
    use = both & (x != y)
    counts = dict(
        scheduled=len(lhs),
        unknown=int((~known).sum()),
        flat=int((known & ~both).sum()),
        same=int((both & ~use).sum()),
        opposite=int(use.sum()),
        unique_scheduled=len(np.unique(np.r_[lhs, rhs])),
        unique_opposite=len(np.unique(np.r_[lhs[use], rhs[use]])),
    )
    need(sum(counts[k] for k in ("unknown", "flat", "same", "opposite")) == len(lhs), "CLOCK_COUNTS")
    return counts, lhs[use], rhs[use]


def values(gap, up):
    margin = np.where(up, gap, -gap)
    return dict(
        rank=(margin > 0).astype(float) + 0.5 * (margin == 0),
        brier=(blocks.prob(gap) - up) ** 2 - 0.25,
        log_loss=np.logaddexp(0.0, -margin) - np.log(2.0),
        gap=margin,
    )


def table(data, weights):
    up, ids = data["up"], data["week"]
    n = weights.shape[1]
    total = weights @ np.bincount(ids, minlength=n)
    report = {}
    for k in MODELS:
        gap = data[k]
        result = {"support": blocks.counts(gap, up, ids), "ties": int((gap == 0).sum())}
        for name, v in values(gap, up).items():
            dist = weights @ np.bincount(ids, weights=v, minlength=n)
            est = np.divide(dist, total, out=np.full(len(total), np.nan), where=total > 0)
            ci = blocks.summary(v.mean(), est, test=False) if len(v) else None
            if ci is not None:
                ci["lower95"] = float(np.quantile(est, 0.05))
            result[name] = ci
        if k in parts.OWNERS and len(gap):
            components = data[k + "_terms"]
            for pick in (slice(2, 7), slice(7, None)):
                combined = components[:, :2].sum(1) + components[:, pick].sum(1)
                need(np.max(np.abs(combined - gap)) < 2e-5, "CLOCK_PARTS")
            means = np.where(up[:, None], components, -components).mean(0)
            result["terms"] = {key: float(v) for key, v in zip(parts.NAMES, means, strict=True)}
        report[k] = result
    return report


def verdict(pages):
    stops = []
    for win in pool.WINDOWS:
        r = pages[win]["recent"]
        if not r["support"]["supported"]:
            stops.append(win + "_support")
        for name in ("rank", "brier", "log_loss"):
            item = r[name]
            if item is None or (item["point"] <= 0.5 if name == "rank" else item["point"] >= 0):
                stops.append(win + "_" + name)
            if win in ("2024", "pooled") and (
                item is None or (item["lower95"] <= 0.5 if name == "rank" else item["upper95"] >= 0)
            ):
                stops.append(win + "_" + name + "_bound")
    return dict(status="FAIL" if stops else "SUPPORTED_MATCHED_RANK_ONLY", stops=stops)


def measure(p, guard):
    rng = np.random.default_rng(blocks.SEED)
    pages, counts, months, axes = {}, {}, {}, {}
    rows, draws, offset = [], [], 0
    for year, file in zip(pool.WINDOWS[:-1], parts.FILES, strict=True):
        entry = p["folds"][year]
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        x = a.load_named(p["inputs"][file], guard, parts.KEYS)
        issue = d["issue"]
        need(
            all(np.array_equal(d[k], x[k]) for k in ("rows", "issue"))
            and scored.check.decade.digest(issue) == entry["axis"]["issue_ns_sha256"]
            and scored.check.decade.digest(d["rows"]) == entry["axis"]["source_rows_sha256"],
            "CLOCK_ROWS",
        )
        week, lhs, rhs = match(issue, d["issued"], d["context"][:, 0, 0])
        n = int(week[-1]) + 1
        axes[year] = dict(
            weeks=n,
            issued=int(d["issued"].sum()),
            left=scored.check.decade.digest(lhs),
            right=scored.check.decade.digest(rhs),
        )
        need(
            scored.tables(d, int(year)) == read(entry["result"])["table"]
            and all(np.ptp(d[k + "_prior"]) == 0 for k in parts.OWNERS),
            "CLOCK_REFERENCE",
        )
        counts[year], i, j = outcomes(d["side"], lhs, rhs)
        sample = dict(week=week[j], up=d["side"][j] == 1)
        for k in MODELS:
            sample[k] = d[k][j] - d[k][i]
        for k in parts.OWNERS:
            sample[k + "_terms"] = x[k][j] - x[k][i]
        wt = blocks.draws(n, rng)
        pages[year] = table(sample, wt)
        draws.append(wt)
        for month, sl in scored.w._issue_months(issue, int(year)).items():
            mask = (j >= sl.start) & (j < sl.stop)
            months[month] = dict(
                pairs=int(mask.sum()),
                models={
                    k: {
                        name: float(col.mean())
                        for name, col in values(sample[k][mask], sample["up"][mask]).items()
                    }
                    for k in MODELS
                }
                if mask.any()
                else {},
            )
        rows.append(dict(sample, week=sample["week"] + offset))
        offset += n
    pooled = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    pages["pooled"] = table(pooled, np.column_stack(draws))
    counts["pooled"] = {k: sum(x[k] for x in counts.values()) for k in counts["2022"]}
    need(
        len(months) == 36
        and counts["pooled"]["opposite"] == len(pooled["up"]) == sum(v["pairs"] for v in months.values())
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()}
        and p["expected_boot"] == h.current_live_boot(),
        "CLOCK_COMPLETE",
    )
    return dict(
        pages=pages,
        counts=counts,
        axes=axes,
        months=months,
        decision=verdict(pages),
        model_forwards=0,
        optimizer_updates=0,
        dev_scored=False,
        dev_fit=False,
        test_data_used=False,
        selection=False,
        training_authorized=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "MATCHED_CLOCK_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "MATCHED_CLOCK_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
