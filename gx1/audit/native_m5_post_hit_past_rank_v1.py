"""Does the frozen chronological +60 score rank its own outcome against scores already known?"""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
from bisect import bisect_left, bisect_right, insort
import numpy as np
from gx1.audit import native_m5_passage_past_rank_v1 as past
from gx1.audit import native_m5_post_hit_common_mode_v1 as prev

h, need, ref, read, diag, boot = (
    prev.h,
    prev.need,
    prev.ref,
    prev.read,
    prev.diag,
    prev.boot,
)
pool, a, blocks, w = prev.score.pool, prev.a, prev.score.blocks, prev.score.w
NAME = "M5_FIRST_PASSAGE_POST_HIT_PAST_RANK_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION = (
    prev.score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION")
)
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="5064d7c46e06087a8035ffa1239dcb7d551b20a9e829431f4777d47bd0a67a44",
)


def protocol():
    return dict(
        scope="Frozen chronological +5 to +60 TRAIN direction, 2022/23/24 before any additional training. The 203026 known unequal outcomes before the history requirement. Descriptive after seeing the within-month AUC. No changed forecasts.",
        hypothesis="The rank of the chronological score relative to its own already issued history separates its later UP and DOWN outcomes consistently.",
        rank="For each scheduled issue use all scheduled scores in the same UTC issue month through t minus 60 minutes. Include missing and tied past outcomes. No label in the comparison. Average +1 for larger, -1 for smaller, zero for ties. Mark issues without history as missing. Equal weight per scorable current issue.",
        metrics="Mean of rank times (current UP indicator minus the fold TRAIN prior probability), and mean current UP rank minus mean current DOWN rank. Known unequal current outcomes only. Each issue once. Report months, twelve nonoverlapping UTC five-minute phases and all 50 frozen groups.",
        gate="Conjunction for diagnostic support only. Both positive with lower 2.5 percentiles above zero in all three years and pooled. Both positive in every pooled phase. Require original and rank support for each primary window. Otherwise unresolved or fails. Group summaries descriptive only, no selection.",
        support=blocks.protocol()["support"],
        groups=blocks.protocol()["groups"],
        uncertainty=pool.protocol()["blocks"],
        draws=blocks.DRAWS,
        seed=blocks.SEED,
        limits="Ranks use scores only. Resample the realized series of rank/outcome pairs, conditional on the historical forecasts. No trading, changes to threshold or weights, DEV, TEST or scaling.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    lane = pool.scored.check.closed(policy, prev.NAME, PARENT)
    old, result = (
        read(lane["plan"], prev.PLAN),
        read(lane["result"], prev.ROOT / "RESULT.json"),
    )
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
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"]
        and lane["result"]
        == goal["evidence"]["post_hit_common_mode"]["result"]
        == program["decade"]["common_mode_evidence"]
        and result["plan"] == lane["plan"]
        and result["source_unchanged"]
        and old["protocol"] == prev.protocol()
        and result["decision"] == prev.decide(result)
        and result["decision"]["status"] == "REJECT"
        and not any(
            result[k]
            for k in (
                "model_forwards",
                "optimizer_updates",
                "dev_scored",
                "test_data_used",
                "scaling_authorized",
            )
        ),
        "PAST_CLOSE_SCOPE",
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=prev.NAME
    )
    folds, inputs, evidence = pool.folds(policy)
    need(
        all(old["inputs"][k] == v for k, v in inputs.items())
        and all(
            all(old["folds"][k][z] == v for z, v in entry.items())
            for k, entry in folds.items()
        ),
        "PAST_CLOSE_PAIR",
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
        inputs=inputs,
        folds=folds,
        output_root=str(ROOT),
        expected_boot=read(q["host_observation"])["boot"],
        evidence=[q["host_observation"], *evidence],
    )


def ranks(t, gap, issued):
    """One month. Order statistics with the exact PAST_RANK tie and hour conventions."""
    need(
        t.ndim == 1
        and t.shape == gap.shape == issued.shape
        and issued.dtype == bool
        and np.isfinite(gap).all()
        and (np.diff(t) > 0).all(),
        "PAST_CLOSE_TIME",
    )
    r = np.full(len(t), np.nan)
    old = []
    eligible = np.flatnonzero(issued)
    j = 0
    for i in eligible:
        while t[eligible[j]] <= t[i] - past.HOUR:
            insort(old, gap[eligible[j]])
            j += 1
        if old:
            r[i] = (bisect_left(old, gap[i]) + bisect_right(old, gap[i]) - j) / j
    return r


def panel(d, take, weeks, slots, weights=None):
    known = take & (d["side"] > 0)
    valid = known & np.isfinite(d["rank"])
    y = d["side"][valid] == 1
    g = d["rank"][valid]
    n = len(g)
    support = {
        k: blocks.counts(d[k][valid], y, weeks[valid]) for k in ("rank", "recent")
    }
    stats = dict(
        n=n,
        up=int(y.sum()),
        known=int(known.sum()),
        scheduled=int(d["issued"][take].sum()),
        supported=all(x["supported"] for x in support.values()),
    )
    if not y.any() or y.all():
        return dict(stats, association=None, separation=None)
    cov = g * (y - d["prior"][valid])
    stats.update(
        association=float(cov.mean()),
        separation=float(g[y].mean() - g[~y].mean()),
        rank_sum=float(g.sum()),
        up_sum=float(g[y].sum()),
        prior_sum=float((g * d["prior"][valid]).sum()),
    )
    if weights is not None:

        def mean(mask, z):
            ids = slots[valid][mask]
            denom = weights @ np.bincount(ids, minlength=weights.shape[1])
            numer = weights @ np.bincount(
                ids, weights=z[mask], minlength=weights.shape[1]
            )
            return np.divide(
                numer, denom, out=np.full(len(denom), np.nan), where=denom > 0
            )

        stats["intervals"] = {
            k: blocks.summary(stats[k], samples, test=False)
            for k, samples in (
                ("association", mean(slice(None), cov)),
                ("separation", mean(y, g) - mean(~y, g)),
            )
        }
    return stats


def verdict(pages):
    need(set(pages) == set(pool.WINDOWS), "PAST_CLOSE_WINDOWS")
    missing, stops = [], []
    for key, page in pages.items():
        row = page["groups"]["all"]
        for metric in ("association", "separation"):
            ci = row.get("intervals", {}).get(metric)
            if not row["supported"] or not ci:
                missing.append(key + "_" + metric)
            elif ci["lo"] <= 0:
                stops.append(key + "_" + metric)
    for k, r in pages["pooled"]["phases"].items():
        if not r["supported"]:
            missing.append("phase_" + k)
        elif min(r["association"], r["separation"]) <= 0:
            stops.append("phase_" + k)
    return dict(
        status="FAIL"
        if stops
        else ("UNRESOLVED" if missing else "SUPPORTED_DIAGNOSTIC_ONLY"),
        stops=stops,
        missing=missing,
    )


def monthly(d, key, months):
    issue = d["issue"]
    s = w._issue_months(issue, int(key))
    rank = np.full(len(issue), np.nan)
    for m, take in s.items():
        rank[take] = ranks(issue[take], d["recent"][take], d["issued"][take])
    data = dict(
        issue=issue,
        rank=rank,
        prior=blocks.prob(d["recent_prior"]),
        **{k: d[k] for k in ("issued", "side", "recent")},
    )
    weeks = (issue + 3 * pool.scored.check.decade.DAY) // blocks.WEEK
    for m, sl in s.items():
        month = np.zeros(len(issue), dtype=bool)
        month[sl] = True
        months[m] = panel(data, month, weeks, None)
    return data


def window(rows, chosen):
    weeks, slots, weights = pool.stratified([d["issue"] for d in rows])
    d = {k: np.concatenate([z[k] for z in rows]) for k in rows[0]}
    phases = (d["issue"] // (past.HOUR // 12)) % 12
    groups = {
        k: panel(
            d,
            np.concatenate([z[k] for z in chosen]),
            weeks,
            slots,
            weights if k == "all" else None,
        )
        for k in chosen[0]
    }
    offsets = {str(k): panel(d, phases == k, weeks, slots) for k in range(12)}
    need(
        len(groups) == 50
        and all(
            groups["all"][k] == sum(v[k] for v in offsets.values())
            for k in ("n", "up", "known", "scheduled")
        ),
        "PAST_CLOSE_COUNTS",
    )
    return dict(groups=groups, phases=offsets)


def measure(p, guard):
    pages, months, arrays, masks = {}, {}, [], []
    for key, entry in p["folds"].items():
        old = read(entry["plan"])
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        issue = d["issue"]
        need(
            pool.first.init.decade.year_axis(key, d["rows"], issue) == entry["axis"]
            and pool.scored.tables(d, int(key)) == read(entry["result"])["table"]
            and np.ptp(d["recent_prior"]) == 0,
            "PAST_CLOSE_REFERENCE",
        )
        select = dict(blocks.masks(d, old["cuts"], old["limits"]))
        arrays.append(monthly(d, key, months))
        masks.append(select)
    for i, key in enumerate(pool.WINDOWS):
        rows = arrays if key == "pooled" else [arrays[i]]
        chosen = masks if key == "pooled" else [masks[i]]
        pages[key] = window(rows, chosen)
    full = pages["pooled"]["groups"]["all"]
    need(
        len(months) == 36
        and full["known"] == 203026
        and full["n"] == sum(v["n"] for v in months.values())
        and h.current_live_boot() == p["expected_boot"]
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()},
        "PAST_CLOSE_COMPLETE",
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
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "PAST_CLOSE_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "PAST_CLOSE_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
