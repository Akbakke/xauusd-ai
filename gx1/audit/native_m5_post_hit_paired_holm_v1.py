"""Resolution check for the fixed Holm family on three frozen TRAIN comparisons."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_paired_pool_v1 as pool

h, diag, need, read, ref = pool.h, pool.diag, pool.need, pool.read, pool.ref
boot, a, blocks, scored = pool.boot, pool.a, pool.blocks, pool.scored
NAME = "M5_FIRST_PASSAGE_POST_HIT_PAIRED_HOLM_20261222_001"
PARENT_NAME = pool.NAME
PARENT = dict(path=str(pool.ROOT / "TERMINAL.json"), sha256="1ece119df385e6d9fd8314094121ea47af8f5465b9718e179b8bce7d1f5b72b8")
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
DRAWS, CHUNK, ALPHA = 1_000_000, blocks.DRAWS, 0.05
SCOPE = "1,000,000 total paired four-week draws, original 10,000 repeated verbatim plus 99 blocks of 10,000. Preserve each annual seed stream and pooled within-year strata. Reproduce all estimable original centered bootstrap risk tests before extension. Count p=(exceedances+1)/(draws+1), Holm across the identical 1000 planned cells, unresolved as 1. Report sensitivity to simulation error. Diagnostic only. Keep primary intervals, stop, model and limits unchanged. No training, selection, new forecasts, DEV, TEST, trading or scaling."


def protocol():
    return dict(
        pool.protocol(), draws=DRAWS, chunk=CHUNK, scope=SCOPE,
        precision="Pass each marginal Monte Carlo Wilson 95 percent endpoint through the same Holm procedure as a sensitivity check. Not simultaneous intervals or a separate selection rule.",
        limitation="Secondary TRAIN resolution audit after observing the original floor. No change to the primary comparison, estimates, rejection, split or promotion.",
    )


def original(policy):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]["decade"]
    lane = scored.check.closed(policy, PARENT_NAME, PARENT)
    plan = read(lane["plan"], pool.PLAN)
    out = read(lane["result"], pool.ROOT / "RESULT.json")
    results, inputs, evidence = pool.folds(policy)
    need(
        lane["result"] == goal["evidence"]["post_hit_paired_pool"]["result"]
        == program["paired_pool_evidence"]
        and program["paired_holm_diagnostic"] == dict(
            draws=DRAWS, seed=blocks.SEED, chunk=CHUNK, alpha=ALPHA, source=lane["result"],
            scope=SCOPE, launch_authority=False,
        )
        and plan["protocol"] == pool.protocol() and plan["folds"] == results
        and plan["inputs"] == inputs and plan["evidence"] == evidence
        and out["plan"] == lane["plan"] and out["source_unchanged"]
        and out["decision"]["status"] == "FAIL" and out["holm"]["family"] == 1000
        and out["holm"]["unresolved"] == 215 and not out["holm"]["worsening"]
        and not any(out[k] for k in ("dev_scored", "test_data_used", "optimizer_updates", "model_forwards"))
        and out["holm"]["family"] / (CHUNK + 1) > ALPHA
        and out["holm"]["family"] / (DRAWS + 1) < ALPHA
        and DRAWS % CHUNK == 0, "HOLM_RESOLUTION",
    )
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=PARENT_NAME)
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
        and not program["decade"]["scaling_authorized"], "HOLM_SCOPE",
    )
    results, inputs, evidence = original(policy)
    return dict(
        name=NAME, source_commit=head, qualification=ref(QUALIFICATION), protocol=protocol(),
        parent_terminal=PARENT, parent_plan=parent["plan"], parent_result=parent["result"],
        parent_final=parent["final_archive"], evidence=evidence, folds=results,
        years=[job.YEAR for job in pool.FOLDS], axes={k: v["axis"] for k, v in results.items()},
        inputs=inputs, output_root=str(ROOT), output_names=[],
        expected_boot=read(q["host_observation"])["boot"], maximum_invocations=1,
        model_forwards=0, optimizer_updates=0, selection=False, training_authorized=False,
        dev_scored=False, TEST_authorized=False,
    )


def losses(d):
    y = d["side"] == 1
    left, right = d["history"], d["recent"]
    hit = d["event"] >= 0
    idx = (hit, d["event"][hit])
    first = np.zeros(len(y))
    first[hit] = np.log(d["recent_first"][idx]) - np.log(d["history_first"][idx])
    out = {
        "brier": (d["side"] > 0, (blocks.prob(left) - y) ** 2 - (blocks.prob(right) - y) ** 2),
        "log_loss": (d["side"] > 0, np.logaddexp(0.0, np.where(y, -left, left))
                     - np.logaddexp(0.0, np.where(y, -right, right))),
        "first_nll": (hit, first),
    }
    turn = np.isin(d["state"], [0, 1, 2, 3, 5, 6])
    for i, tag in enumerate(("up_down", "down_up")):
        target = d["state"] == 5 + i
        out[tag] = (turn, (d["history_turn"][:, i] - target) ** 2
                    - (d["recent_turn"][:, i] - target) ** 2)
    return out


def weekly(data, masks, slots, n, page):
    return weekly_vectors(losses(data), masks, slots, n, page, blocks.LOSSES)


def weekly_vectors(vectors, masks, slots, n, page, metrics):
    totals, counts, points, previous, labels = [], [], [], [], []
    for name in sorted(masks):
        for key in metrics:
            item = page[name]["inference"].get(key)
            if not item:
                continue
            ok, values = vectors[key]
            chosen = masks[name] & ok
            delta = values[chosen]
            need(len(delta) and abs(float(delta.mean()) - item["point"]) < 1e-11, "HOLM_POINT")
            labels.append((name, key))
            points.append(item["point"])
            previous.append(item["p_worse"])
            counts.append(np.bincount(slots[chosen], minlength=n))
            totals.append(np.bincount(slots[chosen], weights=delta, minlength=n))
    return labels, np.asarray(points), np.asarray(previous), np.array(counts, float).T, np.array(totals).T


def risk_counts(sizes, table, draws=DRAWS, chunk=CHUNK):
    labels, point, old, counts, totals = table
    need(draws % chunk == 0 and chunk > 0 and sum(sizes) == len(counts), "HOLM_CHUNKS")
    rng = np.random.default_rng(blocks.SEED)
    exceed = np.zeros(len(point), dtype=np.int64)
    empty = np.zeros(len(point), dtype=np.int64)
    for start in range(0, draws, chunk):
        # Identical week weights for every cell and both arms. A new stream per original window.
        wt = np.hstack([blocks.draws(n, rng, chunk) for n in sizes])
        num = wt @ totals
        denom = wt @ counts
        defined = denom > 0
        np.divide(num, denom, where=defined, out=num)
        empty += (~defined).sum(0)
        exceed += ((num - point >= point) & defined).sum(0)
        if start == 0:
            need(not empty.any() and np.array_equal((exceed + 1) / (chunk + 1), old), "HOLM_REPLAY")
    return {k: (int(b), int(e)) for k, b, e in zip(labels, exceed, empty, strict=True)}


def precision(b, n):
    # Wilson endpoints for simulation noise conditional on the frozen observations.
    z = 1.959963984540054
    p, scale = b / n, 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / scale
    width = z * (p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5 / scale
    return max(0.0, center - width), (b + 1) / (n + 1), min(1.0, center + width)


def require_resolution(family, draws):
    # Smallest possible Holm-adjusted add-one bootstrap p-value.
    need(family > 0 and draws > 0 and family / (draws + 1) <= ALPHA, "HOLM_DRAW_RESOLUTION")


def adjust(pages, results, draws=DRAWS, *, metrics=blocks.LOSSES):
    labels, raw, cells = [], [], {}
    for year in pool.WINDOWS:
        for name in sorted(pages[year]):
            for metric in metrics:
                item = pages[year][name]["inference"].get(metric)
                value = results[year].get((name, metric))
                need((item is None) == (value is None), "HOLM_SUPPORT")
                labels.append((year, name, metric))
                row = cells.setdefault(year, {}).setdefault(name, {})
                if value is None or value[1]:
                    raw.append((1.0, 1.0, 1.0))
                    row[metric] = None if value is None else dict(empty=value[1])
                else:
                    raw.append(precision(value[0], draws))
                    row[metric] = dict(exceedances=value[0], p_worse=raw[-1][1], point=item["point"])
    require_resolution(len(labels), draws)
    adjusted = np.array([blocks.holm(v) for v in np.asarray(raw).T]).T
    worse, stable, sensitive = [], [], []
    for (year, name, metric), (lo, center, hi) in zip(labels, adjusted.tolist(), strict=True):
        item = cells[year][name][metric]
        if not item or "empty" in item:
            continue
        item.update(adjusted=center, sensitivity=[lo, hi])
        if item["point"] > 0:
            key = [year, name, metric]
            if center <= ALPHA:
                worse.append(key)
            if hi <= ALPHA:
                stable.append(key)
            if lo <= ALPHA < hi:
                sensitive.append(key)
    return dict(family=len(labels), cells=cells, worsening=worse, stable=stable, sensitive=sensitive)


def measure(p, guard):
    previous = read(p["parent_result"])
    pages, results, sizes, arrays, masks, slots = {}, {}, [], [], [], []
    for year in pool.WINDOWS[:-1]:
        entry = p["folds"][year]
        prev, original = read(entry["plan"]), read(entry["result"])
        data = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        issue = data["issue"]
        need(scored.check.decade.digest(issue) == entry["axis"]["issue_ns_sha256"]
             and scored.check.decade.digest(data["rows"]) == entry["axis"]["source_rows_sha256"]
             and scored.tables(data, int(year)) == original["table"], "HOLM_INPUT")
        local = dict(blocks.masks(data, prev["cuts"], prev["limits"]))
        pages[year] = original["analysis"]["groups"]
        need(set(local) == set(pages[year]), "HOLM_GROUPS")
        key = (issue + 3 * scored.check.decade.DAY) // blocks.WEEK
        ids = key - key[0]
        n = int(ids[-1]) + 1
        need(n == original["analysis"]["weeks"], "HOLM_CLOCK")
        results[year] = risk_counts([n], weekly(data, local, ids, n, pages[year]))
        slots.append(ids + sum(sizes))
        sizes.append(n)
        arrays.append(data)
        masks.append(local)
        print(year, n, len(results[year]), flush=True)
    data = {k: np.concatenate([v[k] for v in arrays]) for k in pool.first.KEYS}
    joint = {k: np.concatenate([m[k] for m in masks]) for k in masks[0]}
    pages["pooled"] = previous["groups"]
    need((np.diff(data["issue"]) > 0).all() and pool.adjusted(pages) == previous["holm"], "HOLM_ORIGINAL")
    table = weekly(data, joint, np.concatenate(slots), sum(sizes), pages["pooled"])
    results["pooled"] = risk_counts(sizes, table)
    extended = adjust(pages, results)
    checked = sum(map(len, results.values()))
    empty = [list((year, name, loss, n)) for year, items in results.items()
             for (name, loss), (_, n) in items.items() if n]
    need(
        checked == 785 and extended["family"] == 1000
        and set(guard["physical_payload_opens"]) == {x["path"] for x in p["inputs"].values()}
        and not guard["denied_attempts"] and h.current_live_boot() == p["expected_boot"], "HOLM_FINAL",
    )
    return dict(
        holm=extended, replayed=checked, draws=DRAWS, extra_undefined=empty,
        initial_decision=previous["decision"], dev_scored=False, dev_fit=False, test_data_used=False,
        selection=False, optimizer_updates=0, model_forwards=0, training_authorized=False,
        scaling_authorized=False, economic_edge_proven=False, independent_confirmation=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "PAIRED_HOLM_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "PAIRED_HOLM_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
