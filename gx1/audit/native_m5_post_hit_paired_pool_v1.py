"""Paired TRAIN evidence for the three frozen histories. No model or fitting."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_paired22_v1 as first
from gx1.audit import native_m5_post_hit_paired23_v1 as second
from gx1.audit import native_m5_post_hit_paired24_v1 as last

blocks, scored = first.blocks, first.score
h, diag, need, read, ref = first.h, first.diag, first.need, first.read, first.ref
boot, a = blocks.boot, first.a
NAME = "M5_FIRST_PASSAGE_POST_HIT_PAIRED_POOL_20261222_001"
FOLDS = (first, second, last)
TERMINALS = (
    "4715febb6d3c487f86ea27c80700768377cda5e4ff935a3a38e87338b61c5125",
    "be3d368d85abad7adb09659636bd11192bac54b4578628ae234b2c7c30dd789a",
    "6b9f730bfdf0c91b71da761ad54c0702b6b76f9e051bdb6b53a9a52d295dc395",
)
PARENT_NAME = last.NAME
PARENT = dict(path=str(last.ROOT / "TERMINAL.json"), sha256=TERMINALS[-1])
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
WINDOWS = ("2022", "2023", "2024", "pooled")


def protocol():
    return dict(
        gate=scored.ten.evaluation(),
        seed=blocks.SEED, draws=blocks.DRAWS, block=blocks.BLOCK,
        scope="Reuse all three paired TRAIN outputs from frozen fits ending strictly before their own year. Reproduce all months. Each row once. Keep each fold's priors, cutoffs, regimes and missingness.",
        primary="Use the same known unequal +5 to +60 pairs for all directions. Compare raw history vs recent and its fold-specific prior. Report the distinct PCONTRAST. First and ordered opposite through +60 use their own masks.",
        groups=blocks.protocol()["groups"], support=blocks.protocol()["support"],
        blocks="Resample four contiguous Monday UTC weeks at a time within each year, preserving the week count, including partial weeks. One common set of 10000 paired draws for the pooled test. Never bridge folds. Keep original yearly estimates.",
        multiplicity="Holm across all 50 panels, five loss increases and all three years plus pooled. Unsupported tests count as p=1 and remain unresolved. Original paired centered bootstrap and plus-one convention.",
        limitation="Chronological TRAIN validation only. Overlapping fit histories. No new forecasts, tuning, DEV, TEST, independent or economic claim or escalation.",
    )


def folds(policy):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    results, inputs, evidence = {}, {}, []
    for job, digest in zip(FOLDS, TERMINALS, strict=True):
        year = str(job.YEAR)
        key = "paired" + year[-2:]
        terminal = dict(path=str(job.ROOT / "TERMINAL.json"), sha256=digest)
        lane = scored.check.closed(policy, job.NAME, terminal)
        prev = read(lane["plan"], job.PLAN)
        result = read(lane["result"], job.ROOT / "RESULT.json")
        need(
            lane["result"] == goal["evidence"]["post_hit_" + key]["result"]
            == goal["direction_program"]["decade"][key + "_evidence"]
            and result["plan"] == lane["plan"] and result["source_unchanged"]
            and prev["years"] == [job.YEAR] and prev["protocol"] == job.protocol()
            and prev["protocol"]["gate"] == protocol()["gate"]
            and job.check_result(result, prev)
            and not prev["training_authorized"] and not prev["TEST_authorized"]
            and prev["cuts"] == read(prev["pc_result"])["cuts"]
            and prev["limits"] == read(prev["prefix"])["locks"][year]["limits"]
            and len(result["analysis"]["groups"]) == 50,
            "POOL_PARENT",
        )
        diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=job.NAME)
        (file,) = job.FILES
        inputs[file] = result["outputs"][file]["arrays"]
        h.typed(inputs[file], job.ROOT / file)
        evidence.extend(lane[k] for k in ("terminal", "plan", "result", "final_archive"))
        evidence.extend([prev["pc_result"], prev["prefix"]])
        results[year] = dict(plan=lane["plan"], result=lane["result"], file=file, axis=prev["axes"][year])
    need(tuple(results) == WINDOWS[:-1] and len(inputs) == 3, "POOL_FILES")
    return results, inputs, evidence


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    parent = scored.check.closed(policy, PARENT_NAME, PARENT)
    need(
        q["name"] == NAME and q["source_commit"] == head and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0 and q["sources"] and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and program["decade"]["one_epoch_gate"] == scored.ten.evaluation()
        and not program["launch_authority"] and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"], "POOL_SCOPE",
    )
    results, inputs, evidence = folds(policy)
    return dict(
        name=NAME, source_commit=head, qualification=ref(QUALIFICATION), protocol=protocol(),
        parent_terminal=PARENT, parent_plan=parent["plan"], parent_result=parent["result"],
        parent_final=parent["final_archive"], evidence=evidence, folds=results,
        years=[job.YEAR for job in FOLDS], axes={k: v["axis"] for k, v in results.items()},
        inputs=inputs, output_root=str(ROOT), output_names=[],
        expected_boot=read(q["host_observation"])["boot"], maximum_invocations=1,
        model_forwards=0, optimizer_updates=0, selection=False, training_authorized=False,
        dev_scored=False, TEST_authorized=False,
    )


def stratified(issues, draws=blocks.DRAWS):
    rng = np.random.default_rng(blocks.SEED)
    calendars, slots, weights = [], [], []
    offset = 0
    for issue in issues:
        need(len(issue) and (np.diff(issue) > 0).all(), "POOL_CLOCK")
        calendar = (issue + 3 * scored.check.decade.DAY) // blocks.WEEK
        local = calendar - calendar[0]
        n = int(local[-1]) + 1
        calendars.append(calendar)
        slots.append(local + offset)
        weights.append(blocks.draws(n, rng, draws))
        offset += n
    need((np.diff(np.concatenate(issues)) > 0).all(), "POOL_OVERLAP")
    # Count a split calendar week once for support, but resample its parts in their own years.
    return np.concatenate(calendars), np.concatenate(slots), np.hstack(weights)


def adjusted(pages):
    need(set(pages) == set(WINDOWS), "POOL_WINDOWS")
    keys = sorted(pages["pooled"])
    tests = {}
    for year in WINDOWS:
        need(sorted(pages[year]) == keys, "POOL_GROUPS")
        for group in keys:
            for loss in blocks.LOSSES:
                tests[(year, group, loss)] = pages[year][group]["inference"].get(loss)
    corrected = blocks.holm([v["p_worse"] if v else 1.0 for v in tests.values()])
    results, rejected = {}, []
    for (year, group, loss), item, value in zip(tests, tests.values(), corrected, strict=True):
        target = results.setdefault(year, {}).setdefault(group, {})
        target[loss] = value if item else None
        if item and value <= 0.05 and item["point"] > 0:
            rejected.append([year, group, loss])
    return dict(family=len(tests), unresolved=sum(v is None for v in tests.values()),
                adjusted=results, worsening=rejected)


def evaluate(data, masks, weeks, slots, weights):
    groups = {}
    total = int(data["issued"].sum())
    for name, take in masks.items():
        report = scored.panel(data, take)
        known = take & (data["side"] > 0)
        y = data["side"][known] == 1
        support = {k: blocks.counts(data[k][known], y, weeks[known]) for k in blocks.ARMS}
        ok = all(support[k]["supported"] for k in ("history", "recent"))
        ci = blocks.inference(data, take, slots, weights, report) if ok else {}
        if not support["pcontrast"]["supported"]:
            ci = {k: v for k, v in ci.items() if not k.endswith("_vs_pcontrast")}
        groups[name] = dict(report=report, coverage=report["issued"] / total, support=support, inference=ci)
    return groups


def decision(annual, pooled, ci, holm):
    primary = ("conditional_brier", "log_loss", "ranking", "balanced", "both")

    def passes(item):
        return all(item.get("checks", {}).get(k, False) for k in primary)

    checks = dict(
        pooled_points=pooled["status"] == "POINT_CHECKS_ONLY",
        pooled_bounds=all(ci.get(k) and ci[k]["upper95"] < 0 for k in ("brier", "log_loss")),
        latest_points=annual["2024"]["status"] == "POINT_CHECKS_ONLY",
        earlier_primary=any(passes(annual[y]) for y in ("2022", "2023")),
        no_detected_worsening=not holm["worsening"],
        complete_primary_support=all(ci.get(k) is not None for k in blocks.LOSSES),
    )
    return dict(checks=checks, status="POINT_AND_INTERVAL_CHECKS_ONLY" if all(checks.values()) else "FAIL")


def measure(p, guard):
    arrays, selections, months, pages, verdicts = [], [], {}, {}, {}
    for year in WINDOWS[:-1]:
        entry = p["folds"][year]
        prev, original = read(entry["plan"]), read(entry["result"])
        data = a.load_named(p["inputs"][entry["file"]], guard, first.KEYS)
        issue = data["issue"]
        axis = entry["axis"]
        clock = a.clock(issue)
        need(
            len(issue) == axis["rows"]
            and scored.check.decade.digest(issue) == axis["issue_ns_sha256"]
            and scored.check.decade.digest(data["rows"]) == axis["source_rows_sha256"]
            and issue[-1] + scored.check.decade.DAY == axis["last_target_maturity_ns"]
            < first.init.warm.cut_ns(int(year) + 1)
            and np.array_equal(data["issued"], (clock[:, 0] & clock[:, scored.AT]).numpy())
            and scored.tables(data, int(year)) == original["table"], "POOL_REPLAY",
        )
        groups = original["analysis"]["groups"]
        masks = dict(blocks.masks(data, prev["cuts"], prev["limits"]))
        need(set(masks) == set(groups) and all(scored.panel(data, m) == groups[k]["report"]
             for k, m in masks.items()), "POOL_CALENDAR")
        months.update(original["table"]["months"])
        pages[year] = groups
        verdicts[year] = original["table"]["decision"]
        arrays.append(data)
        selections.append(masks)
    weeks, slots, weights = stratified([v["issue"] for v in arrays])
    data = {k: np.concatenate([v[k] for v in arrays]) for k in first.KEYS}
    masks = {k: np.concatenate([v[k] for v in selections]) for k in selections[0]}
    need(len(months) == 36 and masks["all"].all() and all(set(v) == set(masks) for v in selections)
         and (np.diff(data["rows"]) > 0).all(), "POOL_ORDER")
    groups = pages["pooled"] = evaluate(data, masks, weeks, slots, weights)
    all_rows = groups["all"]
    combined = all_rows["report"]
    for k, group in groups.items():
        for field in ("rows", "issued", "missing", "equal", "up", "down"):
            need(group["report"][field] == sum(pages[y][k]["report"][field] for y in WINDOWS[:-1]),
                 "POOL_COUNTS")
    pooled = scored.verdict(combined, list(months.values()))
    holm = adjusted(pages)
    result = decision(verdicts, pooled, all_rows["inference"], holm)
    need(
        set(guard["physical_payload_opens"]) == {x["path"] for x in p["inputs"].values()}
        and not guard["denied_attempts"] and h.current_live_boot() == p["expected_boot"], "POOL_FINAL",
    )
    return dict(
        groups=groups, annual=verdicts, pooled=pooled, holm=holm, decision=result,
        weeks=weights.shape[1], months=len(months), dev_scored=False, dev_fit=False,
        test_data_used=False, selection=False, optimizer_updates=0, model_forwards=0,
        training_authorized=False, scaling_authorized=False, economic_edge_proven=False,
        independent_confirmation=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "PAIRED_POOL_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "PAIRED_POOL_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
