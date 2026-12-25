"""Frozen conditional first direction at 0.75 H1 ATR on the three later TRAIN years."""

import sys

import numpy as np

from gx1.audit import native_m5_post_hit_h1_score_v1 as h1
from gx1.audit import native_m5_post_hit_h1_t75_first_v1 as labels
from gx1.audit import native_m5_post_hit_h1_t75_equal_score_v1 as equal
from gx1.audit import native_m5_post_hit_h1_t75_turns_v1 as turns

score, scale, paths = h1.score, h1.scale, equal.paths
h, ref, read, need = score.h, score.ref, score.read, score.need
diag, cuda, boot = score.diag, score.cuda, score.boot
FILES, YEARS = score.FILES, score.YEARS
CALLS = score.CALLS + 4 * len(YEARS)
reference_logits = equal.reference_logits
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_FIRST_SCORE_20261225_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
TERMINALS = {
    "h1t75f23r": "15b2c8236bd5fb785bd12ba4684af4f97268f878b28fe56618663f73fb76918d",
    "h1t75f24r": "698148c440fb044a593f6eb43c66e4bfdf82097dfdfd5cce9d99c416bae5d9df",
}
PARENT = dict(
    path=str(h.EVIDENCE / score.fit.run.ROLES["h1t75f24r"] / "TERMINAL.json"),
    sha256=TERMINALS["h1t75f24r"],
)
REFERENCES = (
    (equal, "h1_t75_equal_score", "a5e3c2465d84ad723222bd616d803a075a4779bbb144afee6de87c906d05c81d"),
    (turns, "h1_t75_turns", "8e98a6034ec22fbdc0f6026d9fc390ff30021283994bf278488fe770644581a0"),
)


def protocol():
    return dict(
        h1.protocol(),
        target=labels.protocol()["side"],
        fixed_first=True,
        checks="Strict sign, zero misses. Check all final partial batches twice at 256 with different padding. Preserve original heads. Reconcile T75 raw outcomes and both frozen references.",
        estimate="1676 calls. Equal-start took 1030 s for 1670 calls. Keep the 2370 s guard.",
    )


def plan():
    p = score.plan(job=sys.modules[__name__])
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    for job, key, digest in REFERENCES:
        term = dict(path=str(job.ROOT / "TERMINAL.json"), sha256=digest)
        lane = score.scored.check.closed(policy, job.NAME, term)
        plan_ref, result_ref = lane["plan"], lane["result"]
        prior, result = read(plan_ref), read(result_ref)
        need(
            result_ref == goal["direction_program"]["decade"][key + "_evidence"]
            == goal["evidence"]["post_hit_" + key]["result"]
            and result["plan"] == plan_ref and result["claim"] == lane["claim"]
            and prior["name"] == job.NAME and prior["protocol"] == job.protocol()
            and result["source_unchanged"] and not result["test_data_used"]
            and not result["optimizer_updates"] and not result["dev_scored"],
            "FIRST75_REFERENCE:" + key,
        )
        diag.context.archive_verified(lane["final_archive"], plan_ref, "FINAL", name=job.NAME)
        p["evidence"].extend((term, plan_ref, result_ref, lane["final_archive"]))
        p[key] = result_ref
        if job is turns:
            need(prior["score_result"] == p["h1_t75_equal_score"]
                 and result["decision"] == turns.verdict(result["pages"]), "FIRST75_TURNS")
            continue
        need(
            result["control_exact"] and all(p[k] == prior[k] for k in (
                "source_spec", "source_metadata", "axes", "label_result", "snapshot",
                "execution", "frozen_targets", "m5_targets", "scale_result", "short_control",
            )), "FIRST75_AXES",
        )
        for year, file in zip(score.metrics.YEARS, FILES, strict=True):
            entry = p["folds"][year]
            page = read(entry["train"])["pages"][year]
            need(
                all(entry[k] == prior["folds"][year][k] for k in ("axis", "file", "plan", "result"))
                and entry["prior"] == page["up"] / (page["up"] + page["down"])
                and p["axes"][year]["rows"] % score.a.B > 1,
                "FIRST75_PRIOR:" + year,
            )
            item = result["outputs"][file]["arrays"]
            h.typed(item, equal.ROOT / file)
            p["inputs"]["previous_" + year] = item
    need(
        len(p["inputs"]) == len({v["path"] for v in p["inputs"].values()}) == 32
        and (turns.blocks.DRAWS, turns.blocks.SEED, turns.blocks.BLOCK) == (10000, 20261221, 4),
        "FIRST75_INPUTS",
    )
    return p


def rolling_pairs(arrays, logits, targets):
    return {k: h1.rechecks(arrays[k]["issue"], logits[k], targets[k], strict=True)
            for k in score.metrics.YEARS}


def benchmark_gate(pages):
    """Evaluate only the prespecified primary windows. Other groups are descriptive."""
    checks, missing = {}, []
    for y in score.metrics.YEARS:
        if not pages[y]["net"]["shared"]["supported"]:
            missing.append(y + "_matched_calls")
    for y in ("pooled", "2024"):
        page = pages[y]
        for name in ("equal", "net"):
            panel = page[name]
            prefix = y + "_" + name + "_"
            trial, fixed = panel["shared"], panel["reference"]
            if not trial["supported"] or not fixed["supported"]:
                missing.append(prefix + "support")
            for k in ("accuracy", "balanced"):
                if trial[k] is None or fixed[k] is None:
                    missing.append(prefix + k)
                else:
                    checks[prefix + k] = trial[k] > fixed[k]
            if name == "equal":
                checks[prefix + "bias"] = abs(trial["up_bias"]) < abs(fixed["up_bias"])
            else:
                for k in ("recall_up", "recall_down"):
                    if trial[k] is None or fixed[k] is None:
                        missing.append(prefix + k)
                    else:
                        checks[prefix + k] = trial[k] >= fixed[k]
            if y == "pooled":
                diff = panel["first"]["delta"]
                if diff is None:
                    missing.append(prefix + "interval")
                else:
                    checks[prefix + "interval"] = diff["lo"] > 0
            for label in ("turns", "continuation"):
                r = panel["pairs"][label]
                if not r["n"] or r["delta"] is None:
                    missing.append(prefix + label)
                else:
                    checks[prefix + label] = r["shared"] > r["net"] if label == "turns" else r["shared"] >= r["net"]
    return dict(checks=checks, stops=sorted(k for k, v in checks.items() if not v), missing=missing)


def compare(p, arrays, masks, logits, targets, previous, t, prices):
    """Match firsts and both legs by issue. Each second call has its own future hour."""
    years = score.metrics.YEARS
    base, frozen = read(p["h1_t75_equal_score"]), read(p["h1_t75_turns"])
    folds = []
    for y in years:
        issue, z = arrays[y]["issue"], targets[y]
        side = score.metrics.prefix.sides(z)
        past = turns.prev.past(t, prices[:, 3], arrays[y]["rows"])
        old = turns.blocks.prob(previous[y])
        need(old.shape == (len(side), 2) and np.isfinite(old).all(), "FIRST75_MARGINAL")
        known = side >= 0
        record = dict(
            issue=issue, year=np.full(len(issue), int(y)), first=2 * side - 1,
            known=known, full=z["seen"].all(1), shared=old[:, 0] - old[:, 1],
            lead=np.where(known, np.where(side == 1, z["first"][:, 0], z["first"][:, 1]), 0),
            valid=past["valid"], net=past["net"], control=logits[y][:, 0], trial=logits[y][:, 1],
        )
        record["step"] = turns.origins(record, base["rolling_pairs"][y])
        folds.append(record)
    data = {k: np.concatenate([v[k] for v in folds]) for k in folds[0]}
    data["weeks"], data["slots"], weights = score.pool.stratified([v["issue"] for v in folds])
    data["equal"] = data["shared"]
    pages = {y: {} for y in score.pool.WINDOWS}
    groups = {k: np.concatenate([masks[y][k] for y in years]) for k in masks[years[0]]}
    for name in ("net", "equal", "control"):
        pair = dict(data, shared=data["trial"], net=data[name])
        idx, linked, events = turns.samples(pair)
        stay = events["continuation"][0]
        events["continuation_first"] = (stay, events["first"][1])
        for order, sign in (("up_up", 1), ("down_down", -1)):
            events[order] = (stay & (data["first"] == sign), events["continuation"][1])
        for y, page in pages.items():
            take = groups["all"] if y == "pooled" else data["year"] == int(y)
            use = take & data["known"]
            if name == "net":
                use &= data["valid"]
            truth, weeks = data["first"][use], data["weeks"][use]
            trial, old = data["trial"][use], data[name][use]
            matched = turns.evaluate(pair, take, idx, linked, events, weights)
            page[name] = dict(
                shared=equal.metrics.ranking(trial, truth > 0, weeks),
                reference=equal.metrics.ranking(old, truth > 0, weeks),
                first=turns.paired(np.sign(trial) == truth, np.sign(old) == truth,
                                   weeks, data["slots"][use], weights),
                pairs=matched["metrics"], excluded=matched["excluded"],
            )
            if name == "net":
                # Compare every original outcome mask and retain all new group counts.
                page["contexts"] = {}
                for k, group in groups.items():
                    counts = turns.counts(events, take & group)
                    old_counts = frozen["pages"][y]["contexts"][k]
                    need(all([counts[m][0], counts[m][2]] == [v[0], v[2]]
                             for m, v in old_counts.items()), "FIRST75_GROUP:" + y + k)
                    page["contexts"][k] = counts
                if y != "pooled":
                    page["months"] = {}
                    indices = np.flatnonzero(take)
                    for month, sl in score.w._issue_months(data["issue"][take], int(y)).items():
                        subset = np.zeros_like(take)
                        subset[indices[sl]] = True
                        page["months"][month] = turns.counts(events, subset)
    # turns.paired names the reference column "net" for every comparison.
    return dict(pages=pages, decision=benchmark_gate(pages), count_order=["n", "shared", "net"],
                net_column="Reference named by each comparison. Contexts and months use prior-hour sign.")


def check_result(out, p):
    score.check_result(out, p, job=sys.modules[__name__])
    base, frozen = read(p["h1_t75_equal_score"]), read(p["h1_t75_turns"])
    fresh = out["fresh"]
    bench = fresh["benchmarks"]
    need(
        out["reduced"] == base["reduced"]
        and bench["decision"] == benchmark_gate(bench["pages"])
        and set(bench["pages"]) == set(score.pool.WINDOWS)
        and set(out["rolling_pairs"]) == set(score.metrics.YEARS),
        "FIRST75_GATE",
    )
    for y, page in bench["pages"].items():
        result = fresh["pages"][y]["all"]
        prior = base["fresh"]["pages"][y]["all"]
        original = frozen["pages"][y]["metrics"]
        need(all(result[k] == prior[k] for k in ("rows", "n", "up", "down", "incomplete", "states", "occurrence"))
             and len(page["contexts"]) == 50, "FIRST75_COUNTS:" + y)
        for name in ("net", "equal", "control"):
            row = page[name]
            first = row["first"]
            need(first["n"] == row["shared"]["n"] == row["reference"]["n"]
                 and first["shared"] == row["shared"]["correct"]
                 and first["net"] == row["reference"]["correct"], "FIRST75_FIRST:" + y)
            if name != "control":
                field = "net" if name == "net" else "shared"
                need(all(row["pairs"][k]["n"] == r["n"] and row["pairs"][k]["net"] == r[field]
                         for k, r in original.items()), "FIRST75_BOTH:" + y + name)
            if name != "net":
                baseline = prior["shared"] if name == "equal" else result["control"]
                for k in ("n", "up", "ties", "correct", "accuracy", "balanced", "recall_up", "recall_down"):
                    need(row["shared"][k] == result["shared"][k] and row["reference"][k] == baseline[k],
                         "FIRST75_PARITY:" + y + k)
        if y != "pooled":
            h1.check_pairs(out["rolling_pairs"][y], result)
            need(all(
                [page["months"][month][kind][i] for i in (0, 2)] == [v[0], v[2]]
                for month in page["months"] for kind, v in frozen["months"][month].items()
            ), "FIRST75_REFERENCE_MONTHS:" + y)
            need(len(page["months"]) == 12 and all(
                [r[k] for k in ("n", "shared", "net")]
                == np.sum([m[label] for m in page["months"].values()], axis=0).tolist()
                for label, r in page["net"]["pairs"].items()
            ), "FIRST75_MONTHS:" + y)
            headers = out["outputs"][FILES[score.metrics.YEARS.index(y)]]["array_headers"]
            need(all(headers[k]["shape"] == [result["rows"]] and headers[k]["dtype"] == "<f8"
                     for k in ("shared_fresh", "control_fresh")), "FIRST75_SHAPE")
    page = bench["pages"]["pooled"]
    need((page["equal"]["first"]["n"], page["net"]["first"]["n"],
          page["net"]["pairs"]["turns"]["n"], page["net"]["pairs"]["continuation"]["n"])
         == (82796, 81905, 24078, 26481), "FIRST75_COVERAGE")
    return True


def measure(p, guard):
    return score.measure(p, guard, job=sys.modules[__name__])
