"""Does a quicker observed first passage rank continuation ahead of reversal?"""

import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_post_hit_dev_first_v1 as dev

prev = dev.prev
check, h, ref, read, need = prev.check, prev.h, prev.ref, prev.read, prev.need
boot, diag, score = prev.boot, prev.diag, prev.score
NAME = "M5_FIRST_PASSAGE_POST_HIT_HIT_LAG_20261225_001"
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(dev.ROOT / "TERMINAL.json"), sha256="4ae1fca98ffe2feec55fbb55b63e27df074c92bf0dbdd63d362000b5ab81f1ef"
)
TAIL = 0.05 / 8


def protocol():
    return dict(
        scope="HIT_LAG 001. TRAIN July-December 2022-24 only. Same 16248 distinct known closes as IRECHECK, 9644 complete resolved next firsts. No new fit, thresholds, inversion, selection, DEV payload, TEST or trading.",
        hypothesis="Faster attainment of 0.75 closed H1 ATR14 predicts continuation. Average lag in bars over all starts reaching their first boundary together. One close, one vote. Require agreement and no gaps. Freeze before the following hour and check each link and duration against the forward walk.",
        score="Within observed UP, shorter ranks UP higher. Within observed DOWN, longer ranks UP higher. Half credit for equal means. Compare conditional UP-first AUC to a constant within side (0.5) and the matched frozen IREAD level. No probability or hard decision from duration.",
        support="At least 100 UP and 100 DOWN each across eight weeks per side per year. Keep all 18 months and 50 fixed groups. Group points and coverage descriptive only, no selection or individual significance claims.",
        gate="10000 paired four-week moving block draws within year at hit time, seed 20261221. Eight one-sided Bonferroni lower limits at 0.05/8 for pooled and 2024 x both observed sides x both references must all exceed zero advantage. Both sides must also beat both references on points in the same earlier year. Failure stops. Missing required support unresolved. At most a TRAIN diagnostic, never scale.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    policy, q = read(ref(h.POLICY)), read(ref(QUALIFICATION))
    work = policy["current_work"]
    g = work["direction_low_adverse_work"]["paired_path_goal"]
    program = g["direction_program"]
    dec = program["decade"]
    lane = score.scored.check.closed(policy, dev.NAME, PARENT)
    prior = score.scored.check.closed(policy, prev.NAME, dev.PARENT)
    old, r = read(lane["plan"]), read(lane["result"])
    p, test = read(prior["plan"]), read(prior["result"])
    need(
        work["latest_terminal"] == PARENT
        and r["source_unchanged"]
        and r["reference_only"]
        and r["dev_scored"]
        and not r["dev_fit"]
        and old["protocol"] == dev.protocol() == dec["dev_first_gate"]
        and old["parent_terminal"] == dev.PARENT
        and old["parent_result"] == prior["result"]
        and p["protocol"] == prev.protocol() == dec["score_change_gate"]
        and test["decision"]["status"] == "FAIL"
        and test["decision"] == prev.parent.verdict(test["pages"], test["holm"])
        and p["recheck_result"] == dec["irecheck_evidence"]
        and p["iread_result"] == dec["iread_evidence"]
        and not p["dev_scored"]
        and not test["dev_scored"]
        and p["source_spec"]["cutoff_ns"] == score.hour.moves.decade.END
        and all(not x["test_data_used"] for x in (r, test))
        and len(p["inputs"]) == 23
        and not (
            program["launch_authority"]
            or program["regime_robustness"]["scale_authority"]
            or dec["scaling_authorized"]
        )
        and (check.blocks.BLOCK, check.blocks.SEED, check.blocks.DRAWS) == (4, 20261221, 10000),
        "HIT_LAG_PARENT",
    )
    for job, link, tag in ((dev, lane, "dev_first"), (prev, prior, "score_change")):
        need(link["result"] == g["evidence"]["post_hit_" + tag]["result"] == dec[tag + "_evidence"], "HIT_LAG_REF")
        diag.context.archive_verified(link["final_archive"], link["plan"], "FINAL", name=job.NAME)
    host = read(q["host_observation"])
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol() == dec["hit_lag_gate"]
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and host["boot"] == read(p["reboot"])["after"] == p["expected_boot"] == h.current_live_boot()
        and not host["blocker_count"]
        and not host["training_authority"],
        "HIT_LAG_SOURCE",
    )
    return dict(
        p,
        previous_terminal=PARENT,
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        output_root=str(ROOT),
        evidence=[
            q["host_observation"],
            *(prior[k] for k in ("terminal", "plan", "result", "final_archive")),
            *p["evidence"],
        ],
    )


def panel(d, take, old):
    use = take & d["valid"] & d["known"]
    out = dict(issued=int((take & d["valid"]).sum()), n=int(use.sum()))
    need(out["n"] == old["n"] and out["issued"] == old["issued"], "HIT_LAG_SUPPORT")
    for key, sign in check.SIDES:
        mask = use & (d["net"] == sign)
        y = d["first"][mask] == 1
        stay = y if sign == 1 else ~y
        lag = d["elapsed"][mask]

        def auc(values):
            return score.scored.score.w.side_metrics.exact_auc(values[mask], y) if y.any() and (~y).any() else None

        out[key] = dict(
            n=len(y),
            up=int(y.sum()),
            stay=int(stay.sum()),
            switch=int((~stay).sum()),
            stay_bars=float(lag[stay].sum()),
            switch_bars=float(lag[~stay].sum()),
            supported=check.supported(y, d["weeks"][mask]),
            auc=auc(d["speed"]),
            level=auc(d["shared"]),
        )
    need(
        out["up"]["n"] + out["down"]["n"] == out["n"]
        and out["up"]["up"] + out["down"]["up"] == old.get("up", 0)
        and out["up"]["stay"] + out["down"]["stay"] == old.get("continuations", 0),
        "HIT_LAG_TOTALS",
    )
    return out


def verdict(pages):
    need(set(pages) == set(score.pool.WINDOWS), "HIT_LAG_WINDOWS")
    missing, stops, earlier = [], [], False
    for y, page in pages.items():
        better = True
        for key, _ in check.SIDES:
            row = page["rank"][key]
            if any(row[k] is None for k in ("auc", "delta", "level")):
                missing.append(y + "_" + key)
                better = False
                continue
            for metric, base in (("auc", 0.5), ("delta", 0.0)):
                better &= row[metric]["point"] > base
                if y in ("2024", "pooled") and row[metric]["lower_adjusted"] <= base:
                    stops.append("_".join((y, key, metric)))
        earlier |= y in ("2022", "2023") and better
    if not earlier:
        stops.append("earlier")
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "TRAIN_DIAGNOSTIC_ONLY",
        missing=sorted(missing),
        stops=sorted(stops),
    )


def compare(folds, groups, old):
    d = {k: np.concatenate([f[k] for f in folds]) for k in folds[0]}
    lag = d["elapsed"]
    need(
        np.array_equal(lag > 0, d["valid"])
        and np.all(lag <= 12)
        and np.all(lag[d["valid"]] >= 1)
        and np.all(lag[~d["valid"]] == 0),
        "HIT_LAG_INPUT",
    )
    d["speed"] = d["net"] * (13.0 - lag)
    d["weeks"], d["slots"], wt = score.pool.stratified([f["issue"] for f in folds])
    masks = {k: np.concatenate([groups[y][k] for y in check.ir.YEARS]) for k in groups["2022"]}
    pages, contexts, months = {}, {}, {}
    for y in score.pool.WINDOWS:
        take = masks["all"] if y == "pooled" else d["year"] == int(y)
        cells = contexts[y] = {k: panel(d, take & mask, old["contexts"][y][k]) for k, mask in masks.items()}
        rank = prev.ranked(d, take, wt, signal="speed", lower_tail=TAIL)
        pages[y] = dict(**cells["all"], rank=rank)
        for key, _ in check.SIDES:
            point = cells["all"][key]
            row = rank[key]
            original = old["pages"][y]["conditioned"][key]
            need(
                row["n"] == point["n"] == original["n"] and row["up"] == point["up"] == original["up"],
                "HIT_LAG_SIDES",
            )
            if row["level"] and row["auc"]:
                need(
                    abs(row["auc"]["point"] - point["auc"]) < 1e-12
                    and all(abs(row["level"][k] - original["interval"][k]) < 1e-12 for k in ("lo", "hi", "point")),
                    "HIT_LAG_RANK",
                )
        if y == "pooled":
            continue
        for m, sl in check.ir.w._issue_months(d["issue"][take], int(y)).items():
            if sl.start == sl.stop:
                continue
            at = np.zeros(len(take), bool)
            at[np.flatnonzero(take)[sl]] = True
            months[m] = panel(d, at, old["months"][m])
    for y, page in pages.items():
        parts = [v for m, v in months.items() if y == "pooled" or m.startswith(y)]
        for key, _ in check.SIDES:
            for field in ("n", "up", "stay", "switch", "stay_bars", "switch_bars"):
                need(abs(sum(x[key][field] for x in parts) - page[key][field]) < 1e-8, "HIT_LAG_MONTHS")
    return pages, contexts, months


def measure(p, guard):
    old = read(p["recheck_result"])
    folds, groups, coverage, frozen = check.collect(p, guard, with_lag=True)
    need(coverage == old["coverage"] and frozen == old["frozen_sha256"], "HIT_LAG_CLOCKS")
    pages, contexts, months = compare(folds, groups, old)
    need(
        len(months) == 18
        and pages["pooled"]["n"] == 9644
        and pages["pooled"]["issued"] == 16248
        and h.current_live_boot() == p["expected_boot"]
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"]) == {x["path"] for x in p["inputs"].values()},
        "HIT_LAG_COMPLETE",
    )
    return dict(
        pages=pages,
        months=months,
        contexts=contexts,
        coverage=coverage,
        frozen_sha256=frozen,
        lag_sha256=check.ir.w.digest({y: f["elapsed"] for y, f in zip(check.ir.YEARS, folds, strict=True)}),
        decision=verdict(pages),
        model_forwards=0,
        gradient_calls=0,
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
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "HIT_LAG_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
