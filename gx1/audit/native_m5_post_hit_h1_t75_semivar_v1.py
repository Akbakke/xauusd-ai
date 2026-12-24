"""One trailing-hour semivariance diagnostic on reused TRAIN. No learned prediction."""

import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_post_hit_h1_t75_equal_paths_v1 as previous
from gx1.audit import native_m5_post_hit_h1_t75_semivar_stats_v1 as stats
from gx1.audit import native_m5_post_hit_regime_v1 as regime

h, ref, read, need = previous.h, previous.ref, previous.read, previous.need
diag, boot, score, frozen = previous.diag, previous.boot, previous.score, previous.parent
hour, pool, blocks, metrics = score.hour, score.pool, score.blocks, frozen.metrics
BAR = hour.task.BAR
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_SEMIVAR_20261224_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(previous.ROOT / "TERMINAL.json"),
    sha256="4000d8bbcfa51bf57f1ea2e1bf4c146cf17886148ba384571da7683ef345de97",
)


def protocol():
    return dict(
        scope="One ex-post TRAIN association check on the frozen 2022-24 clocks. No fit or model calls.",
        gate={
            "question": "Does the balance of squared positive versus negative past returns contain directional information beyond the past net move, realized variance, closed D1 directional context and the frozen shared probability gap?",
            "input": "For each frozen 2022, 2023 and 2024 later TRAIN issue use exactly 13 consecutive M5 closes t-60 through t. Define positive and negative semivariances as sums of squared log returns on each side, V as their sum and S as their difference divided by V. Holes and zero V have no S. Count all exclusions. No frequency, sign, lookback or cutoff tuning.",
            "controls": "Reproduce the exact 0.75 H1 ATR14 outcomes, order and frozen shared predictions before comparing. First outcome is +1 for unique UP first and -1 for unique DOWN first. The second is UP touch minus DOWN touch on all complete hours, including zero for both and neither. For each, measure ex-post partial correlation with S controlling for net log return over those same twelve intervals, V, last fully closed D1 signed DI spread and the issued UP minus DOWN touch probability. Use within-year intercepts. No outcome-derived prediction, fitted weights or change to any forecast.",
            "checks": "Report both raw sign recalls, ties as misses, AUC and bias versus net return and frozen shared on identical unique firsts. Include all original clocks, months and pre-existing context panels as descriptive only. Require at least 100 observations of each first sign and each S sign on eight UTC weeks apiece in each year, and each sign of the touch difference on 100 rows over eight weeks. Use 10000 paired four-week UTC moving-block draws stratified by year, seed 20261221. Recompute conditional statistics for every draw and cross-check the original using independent residuals.",
            "stop": "Require both conditional correlations to have a common nonzero sign in each year and pooled. Two-sided 95 percent block intervals must exclude zero on that side for both outcomes pooled and in 2024. Require every endpoint. No subgroup selection or reorientation. Insufficient support or singularity is unresolved. A passing association allows only design of a separate matched test. Reused development data, no training, threshold search, scale, DEV, TEST or trading.",
        },
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    program, evidence = goal["direction_program"], goal["evidence"]
    d = program["decade"]
    need(
        q["name"] == NAME and q["source_commit"] == head
        and q["protocol"] == protocol() and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0 and q["sources"] and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and d["h1_t75_semivar_gate"] == protocol()["gate"]
        and not program["launch_authority"] and not d["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"]
        and PARENT == work["latest_terminal"]
        and (blocks.SEED, blocks.DRAWS, blocks.BLOCK) == (20261221, 10000, 4)
        and regime.TF[4] == "D1" and regime.FIELDS[0] == "di_spread_signed",
        "SEMIVAR_SCOPE",
    )
    refs = [q["host_observation"]]

    def source(owner, tag):
        record = evidence["post_hit_" + tag]
        lane = score.scored.check.closed(policy, owner.NAME, record["terminal"])
        spec, out = read(lane["plan"]), read(lane["result"])
        need(
            record["result"] == lane["result"] == d[tag + "_evidence"]
            and spec["name"] == owner.NAME and spec["protocol"] == owner.protocol()
            and spec["years"] == list(score.YEARS)
            and out["plan"] == lane["plan"] and out["source_unchanged"]
            and not out["test_data_used"] and not spec["TEST_authorized"]
            and not spec["training_authorized"] and not spec["dev_scored"],
            "SEMIVAR_REFERENCE",
        )
        diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=owner.NAME)
        refs.extend(lane[k] for k in ("terminal", "plan", "result", "final_archive"))
        return spec, out

    lane = score.scored.check.closed(policy, previous.NAME, PARENT)
    prior, trace = source(previous, "h1_t75_equal_paths")
    original, result = source(frozen, "h1_t75_equal_score")
    rolling, _ = source(hour, "rolling_hour")
    inputs = dict(rolling["inputs"])
    need(
        prior["parent_terminal"] == previous.PARENT
        and trace["decision"] == dict(status="SENSITIVITY_ONLY", stops=[])
        and trace["plan"] == lane["plan"] and previous.check_result(trace, prior)
        and original["folds"] == prior["folds"] and frozen.check_result(result, original)
        and original["source_spec"]["cutoff_ns"] == hour.moves.decade.END
        and all(rolling[k] == original[k] for k in ("source_spec", "source_metadata", "label_result"))
        and len(inputs) == 19 and all(original["inputs"][k] == v for k, v in inputs.items()),
        "SEMIVAR_MATCH",
    )
    for key, file in zip(metrics.YEARS, frozen.FILES, strict=True):
        fold = rolling["folds"][key]
        need(all(original["folds"][key][k] == v for k, v in fold.items()), "SEMIVAR_AXES")
        inputs[file] = result["outputs"][file]["arrays"]
        h.typed(inputs[file], frozen.ROOT / file)
        refs.append(fold["plan"])
    need(len(inputs) == len({x["path"] for x in inputs.values()}) == 22, "SEMIVAR_FILES")
    return dict(
        rolling, name=NAME, source_commit=head, output_root=str(ROOT), protocol=protocol(),
        qualification=ref(QUALIFICATION), expected_boot=read(q["host_observation"])["boot"],
        inputs=inputs, score_result=d["h1_t75_equal_score_evidence"],
        parent_terminal=PARENT, parent_plan=lane["plan"], parent_result=lane["result"],
        parent_final=lane["final_archive"], evidence=[*refs, rolling["source_spec"]["manifest"]],
    )


def past(t, close, rows):
    need(
        t.ndim == rows.ndim == 1 and t.dtype == np.int64 and close.shape == t.shape
        and (np.diff(t) > 0).all() and not (t % BAR).any()
        and ((0 <= rows) & (rows < len(t))).all(),
        "SEMIVAR_CLOCK",
    )
    ready = (rows >= 12) & (t[rows] - t[np.maximum(rows - 12, 0)] == 12 * BAR)
    idx = rows[ready, None] + np.arange(-12, 1)
    px = close[idx].astype(np.float64)
    need((np.diff(t[idx]) == BAR).all() and np.isfinite(px).all() and (px > 0).all(), "SEMIVAR_GRID")
    r = np.log(px[:, 1:] / px[:, :-1])
    positive = (np.maximum(r, 0) ** 2).sum(1)
    negative = (np.minimum(r, 0) ** 2).sum(1)
    total, diff = positive + negative, positive - negative
    net = np.log(px[:, -1] / px[:, 0])
    need(
        np.allclose(net, r.sum(1), atol=1e-14, rtol=0)
        and np.allclose(diff, (abs(r) * r).sum(1), rtol=0, atol=1e-14)
        and np.allclose(total, (r**2).sum(1), rtol=0, atol=1e-14),
        "SEMIVAR_IDENTITY",
    )
    out = dict(ready=ready)
    for k, values in dict(net=net, up=positive, down=negative, total=total).items():
        out[k] = np.full(len(rows), np.nan)
        out[k][ready] = values
    out["valid"] = ready & (out["total"] > 0)
    out["imbalance"] = np.divide(
        out["up"] - out["down"], out["total"], out=np.full(len(rows), np.nan), where=out["valid"]
    )
    return out


def fold(p, guard, key, file, t, prices, m5, scale, reference):
    entry = p["folds"][key]
    d = score.a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
    saved = previous.base.forecasts(p["inputs"][file], guard)
    rows, issue = d["rows"], d["issue"]
    need(
        hour.moves.decade.year_axis(key, rows, issue) == entry["axis"]
        and np.array_equal(rows, saved["rows"])
        and np.array_equal(issue, saved["issue"]) and np.array_equal(t[rows], issue),
        "SEMIVAR_CALENDAR",
    )
    frozen.scale.verify_context(t, prices, rows, m5, scale, d["context"])
    history = past(t, prices[:, 3], rows)
    shared = blocks.prob(saved["shared_fresh"])
    gap = shared[:, 0] - shared[:, 1]
    controls = np.column_stack([history["net"], history["total"], d["context"][:, 4, 0], gap])
    cuts = read(entry["plan"])
    masks = dict(blocks.masks(d, cuts["cuts"], cuts["limits"]))
    _, cutoff, _ = score.a.base.year_bounds(int(key))
    old = hour.task.targets(t, prices, rows, scale[0][rows], cutoff=int(cutoff))
    z, report = frozen.paths.retarget(t, prices, rows, scale[0], int(cutoff), old)
    side = score.metrics.prefix.sides(z)
    known = side >= 0
    up = side[known] == 1
    before = reference["fresh"]["pages"][key]["all"]["shared"]
    replayed = metrics.ranking(gap[known], up, (issue[known] + 3 * hour.moves.decade.DAY) // blocks.WEEK)
    full = z["seen"].all(1)
    net_touch = (z["first"][:, 0] > 0).astype(int) - (z["first"][:, 1] > 0)
    need(
        report == reference["reduced"][key]
        and all(before[k] == replayed[k] for k in ("n", "up", "up_calls", "ties", "correct", "auc"))
        and (net_touch[full] == np.select([z["state"][full] == 1, z["state"][full] == 2], [1, -1], 0)).all()
        and len(masks) == 50 and masks["all"].all(),
        "SEMIVAR_REPLAY",
    )
    return dict(
        issue=issue, years=np.full(len(rows), int(key)), valid=history["valid"], ready=history["ready"],
        imbalance=history["imbalance"], net=history["net"], shared=gap, controls=controls,
        first=2 * side - 1, touch=net_touch, known=known, full=full,
        lead=np.where(known, np.where(side == 1, z["first"][:, 0], z["first"][:, 1]), 0),
    ), masks


def comparisons(data, take):
    keep = take & data["valid"] & data["known"]
    up = data["first"][keep] > 0
    result = {}
    for name in ("imbalance", "net", "shared"):
        result[name] = metrics.ranking(data[name][keep], up, data["weeks"][keep])
    return result


def evaluate(data, masks, take, weights):
    first = take & data["valid"] & data["known"]
    full = take & data["valid"] & data["full"]
    touch = data["touch"][full]
    week = data["weeks"][full]
    support = [dict(n=int(k.sum()), weeks=len(np.unique(week[k]))) for k in (touch > 0, touch < 0)]
    panel = {k: comparisons(data, v & take) for k, v in masks.items()}
    partial = {}
    for name, keep in (("first", first), ("touch", full)):
        partial[name] = stats.partial(
            data["imbalance"][keep], data[name][keep].astype(float), data["controls"][keep],
            data["years"][keep], data["slots"][keep], weights,
        ) if keep.any() else None
    return dict(
        rows=int(take.sum()), missing_history=int((take & ~data["ready"]).sum()),
        no_variation=int((take & data["ready"] & ~data["valid"]).sum()),
        complete=int((take & data["full"]).sum()), unique=int((take & data["known"]).sum()),
        eligible_first=int(first.sum()), eligible_complete=int(full.sum()), touch_support=support,
        supported=panel["all"]["imbalance"]["supported"] and all(s["n"] >= 100 and s["weeks"] >= 8 for s in support),
        partial=partial, panels=panel,
    )


def verdict(pages):
    need(set(pages) == set(pool.WINDOWS), "SEMIVAR_WINDOWS")
    missing, stops = [], []
    direction = set()
    for key, page in pages.items():
        if not page["supported"]:
            missing.append(key + "_support")
        for name in ("first", "touch"):
            estimate = page["partial"][name]
            if estimate is None:
                missing.append(key + "_" + name)
                continue
            direction.add(int(np.sign(estimate["point"])))
            if key in ("2024", "pooled") and estimate["lo"] <= 0 <= estimate["hi"]:
                stops.append(key + "_" + name + "_interval")
    if len(direction) > 1 or 0 in direction:
        stops.append("inconsistent_sign")
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "ASSOCIATION_ONLY",
        missing=sorted(missing), stops=sorted(stops),
    )


def measure(p, guard):
    t, prices, m5 = hour.moves.size_source(p, guard)
    scale = frozen.scale.checked_h1(t, prices)
    reference = read(p["score_result"])
    folds, groups = {}, {}
    for key, file in zip(metrics.YEARS, frozen.FILES, strict=True):
        folds[key], groups[key] = fold(p, guard, key, file, t, prices, m5, scale, reference)
    data = {k: np.concatenate([v[k] for v in folds.values()]) for k in folds["2022"]}
    masks = {k: np.concatenate([v[k] for v in groups.values()]) for k in groups["2022"]}
    data["weeks"], data["slots"], weights = pool.stratified([v["issue"] for v in folds.values()])
    pages, months = {}, {}
    for key in pool.WINDOWS:
        if key == "pooled":
            take = masks["all"]
        else:
            take = data["years"] == int(key)
            for month, sl in blocks.w._issue_months(folds[key]["issue"], int(key)).items():
                subset = np.zeros_like(take)
                subset[np.flatnonzero(take)[sl]] = True
                months[month] = comparisons(data, subset)
        pages[key] = evaluate(data, masks, take, weights)
    page = pages["pooled"]
    need(
        page["rows"] == 212508 and page["complete"] == 203187 and page["unique"] == 82796
        and len(months) == 36 and all(
            v[k] == sum(m[name][k] for m in months.values())
            for name, v in page["panels"]["all"].items()
            for k in ("n", "up", "up_calls", "correct", "ties")
        )
        and h.current_live_boot() == p["expected_boot"] and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()},
        "SEMIVAR_COMPLETE",
    )
    return dict(
        pages=pages, months=months, decision=verdict(pages), model_forwards=0, gradient_calls=0,
        optimizer_updates=0, training_authorized=False, selection=False, dev_fit=False, dev_scored=False,
        test_data_used=False, scaling_authorized=False, independent_confirmation=False, economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "SEMIVAR_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "SEMIVAR_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
