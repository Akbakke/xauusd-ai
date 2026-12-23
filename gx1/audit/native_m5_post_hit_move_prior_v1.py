"""Frozen TRAIN reference for the next move from two already closed M5 prices."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_past_move_v1 as prev
from gx1.audit import native_m5_post_hit_paired_holm_v1 as holm
from gx1.audit import native_m5_post_hit_starts_v1 as starts

h, need, ref, read, diag, boot = (
    prev.h,
    prev.need,
    prev.ref,
    prev.read,
    prev.diag,
    prev.boot,
)
pool, a, blocks, w = prev.pool, prev.a, prev.blocks, prev.w
labels, source, decade = starts.labels, starts.source, starts.decade
BAR, HOUR = labels.task.TICK, prev.HOUR
NAME = "M5_FIRST_PASSAGE_POST_HIT_MOVE_PRIOR_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION = (
    prev.train.prev.score.fit.run.side(NAME, k)
    for k in ("PLAN", "SOURCE_QUALIFICATION")
)
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="97c64c0bac2e82971fffbb88af63e62ef7b98a2b2034f72188c78b266c480852",
)
LOSSES = ("brier", "log_loss")


def protocol():
    return dict(
        scope="2021 start only. Frozen TRAIN folds scored on the identical 203026 known unequal +5 to +60 outcomes of 2022/23/24. Reused after PAST_MOVE. No change to any network, DEV, TEST, selection, scale or trade.",
        hypothesis="A prior conditioned on the last observed 55-minute return improves probability losses versus the fold prior. Separately test whether the sequence adds information beyond this simple reference.",
        clock="Original M5 bar start plus five minutes. Join exact t-55 and t closes directly irrespective of existence of an issue at t-60. Confirm against previous labels when present. No substitutions. Missing or equal goes to unchanged fold prior.",
        fit="For each cut keep only issues since 2021 with all 24 hours mature strictly before January 1 UTC. Freeze two empirical UP rates among unequal endpoints, split by known prior sign. No adjustment added to sequence scores, no threshold fitting.",
        roles=dict(
            history="last move reference",
            recent="chronological one epoch",
            history_prior="original recent prior",
            recent_prior="original recent prior",
        ),
        decision="Fixed comparisons of reference minus prior and sequence minus reference. Both losses must be lower in all three years and pooled with paired upper 95 percent bounds below zero in 2024 and pooled. Insufficient primary support cannot pass. Report bias, balanced accuracy, recalls and ranking separately. No training authority.",
        groups=blocks.protocol()["groups"],
        support=blocks.protocol()["support"],
        uncertainty=pool.protocol()["blocks"],
        seed=blocks.SEED,
        risks="Report supported worsening of the new reference versus sequence over the 50 groups and five original losses with the fixed 1000-cell Holm check. First and ordered opposite forecasts unchanged. No subgroup selection.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    prog = goal["direction_program"]
    lane = pool.scored.check.closed(policy, prev.NAME, PARENT)
    base = pool.scored.check.closed(policy, labels.NAME, starts.PARENT)
    old = read(lane["plan"], prev.PLAN)
    last = read(lane["result"], prev.ROOT / "RESULT.json")
    raw = read(base["plan"], labels.PLAN)
    records = read(base["result"], labels.ROOT / "RESULT.json")
    labels.check_result(records, raw)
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
        and old["protocol"] == prev.protocol()
        and last["plan"] == lane["plan"]
        and last["source_unchanged"]
        and last["decision"] == prev.verdict(last["pages"])
        and last["decision"]["past_dominance"] == "NEGATIVE"
        and lane["result"]
        == goal["evidence"]["post_hit_past_move"]["result"]
        == prog["decade"]["past_move_evidence"]
        and base["result"]
        == goal["evidence"]["post_hit_labels"]["result"]
        == prog["decade"]["label_evidence"]
        and records["plan"] == base["plan"]
        and raw["protocol"] == labels.protocol()
        and old["inputs"] == inputs
        and old["folds"] == folds
        and not old["training_authorized"]
        and not old["dev_scored"]
        and not old["TEST_authorized"]
        and BAR * 12 == HOUR
        and old["maximum_invocations"] == 1
        and not old["output_names"],
        "MOVE_PRIOR_SCOPE",
    )
    for job, link in ((labels, base), (prev, lane)):
        diag.context.archive_verified(
            link["final_archive"], link["plan"], "FINAL", name=job.NAME
        )
    spec = raw["source_spec"]
    parts = spec["parts"][-4:]
    need(spec["cutoff_ns"] == decade.END and len(parts) == 4, "MOVE_PRIOR_SOURCE")
    for y, part in enumerate(parts, 2021):
        key = f"year={y}"
        x = raw["inputs"][key]
        need(
            part["path"] == x["path"]
            and part["sha256"] == x["sha256"]
            and h.typed(x).parent.name == key,
            "MOVE_PRIOR_YEAR",
        )
        inputs[key] = x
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
        inputs=inputs,
        source_spec=dict(spec, parts=parts),
        source_metadata={x["path"]: raw["source_metadata"][x["path"]] for x in parts},
        label_result=base["result"],
        evidence=[
            q["host_observation"],
            spec["manifest"],
            *evidence,
            *(base[k] for k in ("terminal", "plan", "result", "final_archive")),
        ],
    )


def sign_at(t, price, left, right):
    """Only prices with exactly matching availability timestamps may enter the sign."""

    def endpoint(z):
        loc = np.minimum(np.searchsorted(t, z), len(t) - 1)
        return np.where(t[loc] == z, price[loc], np.nan)

    change = endpoint(right) - endpoint(left)
    return np.select(
        [~np.isfinite(change), change > 0, change < 0], [-1, 1, 2], default=0
    ).astype(np.int8)


def load_prices(p, guard):
    guard["active_inputs"] = [x["path"] for x in p["source_spec"]["parts"]]
    source.checked_inputs(p)
    bars, prices, n = source.read_source(p)
    source.checked_inputs(p)
    guard["active_inputs"] = []
    clock = bars + BAR
    need(
        len(clock) == n
        and np.isfinite(prices).all()
        and (prices > 0).all()
        and (prices[:, 1] >= prices[:, 3]).all()
        and (prices[:, 2] <= prices[:, 3]).all()
        and clock[0] >= source.ns("2021-01-01T00:00:00+00:00")
        and clock[-1] < decade.END,
        "MOVE_PRIOR_PRICE",
    )
    return clock, prices[:, 3]


def fit(lag, side):
    counts = np.bincount(side[side >= 0], minlength=3)
    need((counts > 0).all(), "MOVE_PRIOR_COUNTS")
    frozen = np.log(counts / counts.sum()).astype(np.float32).astype(float)
    prior = float(frozen[1] - frozen[2])
    n = np.array([[((lag == i) & (side == j)).sum() for j in (1, 2)] for i in (1, 2)])
    need((n > 0).all(), "MOVE_PRIOR_EMPTY")
    return dict(
        rows=len(side),
        counts=counts.tolist(),
        cells=n.tolist(),
        prior=prior,
        logits=np.log(n[:, 0] / n[:, 1]).tolist(),
    )


def predict(lag, model):
    need(np.isin(lag, [-1, 0, 1, 2]).all(), "MOVE_PRIOR_SIGN")
    return np.select([lag == 1, lag == 2], model["logits"], default=model["prior"])


def fold(p, guard, key, t, price, records):
    entry = p["folds"][key]
    year = int(key)
    ids = np.arange(len(t), dtype=np.int64) + decade.PRIOR
    axis = labels.range_rows(t, ids, 2021, year)
    need(
        axis == records["chronology"][key]["recent"]
        and axis["last_target_maturity_ns"] < entry["axis"]["first_issue_ns"],
        "MOVE_PRIOR_MATURITY",
    )
    # Slice the tape before constructing any rates. Do not allow the next year into a fit.
    end = np.searchsorted(t, starts.cut_ns(year))
    obs = t[: axis["rows"]]
    past = sign_at(t[:end], price[:end], obs - HOUR + BAR, obs)
    truth = sign_at(t[:end], price[:end], obs + BAR, obs + HOUR)
    model = fit(past, truth)
    raw = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
    issue = raw["issue"]
    loc = raw["rows"] - decade.PRIOR
    lag = sign_at(t, price, issue - HOUR + BAR, issue)
    seen = prev.preceding(issue, raw["side"])
    known = raw["side"] > 0
    need(
        decade.year_axis(key, raw["rows"], issue) == entry["axis"]
        and np.array_equal(t[loc], issue)
        and np.array_equal(raw["side"], sign_at(t, price, issue + BAR, issue + HOUR))
        and np.array_equal(lag[seen != -2], seen[seen != -2])
        and np.all(raw["recent_prior"] == model["prior"])
        and pool.scored.tables(raw, year) == read(entry["result"])["table"],
        "MOVE_PRIOR_REPLAY",
    )
    cal = read(entry["plan"])
    masks = dict(blocks.masks(raw, cal["cuts"], cal["limits"]))
    candidate = predict(lag, model)
    stats = dict(
        model=model,
        matched=int((known & (seen > 0)).sum()),
        extra=int((known & (seen == -2) & (lag > 0)).sum()),
        cells=[
            [int((known & (lag == i) & (raw["side"] == j)).sum()) for j in (1, 2)]
            for i in (1, 2, 0, -1)
        ],
    )
    need(
        stats["matched"]
        == read(p["parent_result"])["pages"][key]["groups"]["all"]["n"],
        "MOVE_PRIOR_MATCH",
    )
    return (
        dict(
            raw,
            history=candidate,
            history_prior=raw["recent_prior"],
            history_first=raw["recent_first"],
            history_turn=raw["recent_turn"],
        ),
        masks,
        stats,
    )


def comparison(pages):
    results = {}
    for tag, keys in (
        ("reference_vs_prior", ("history", "recent_prior")),
        ("sequence_vs_reference", ("recent", "history")),
    ):
        stops, missing = [], []
        for year in pool.WINDOWS:
            z = pages[year]["all"]
            metrics = z["report"]["direction"]
            if not all(z["support"][k]["supported"] for k in ("history", "recent")):
                missing.append(year)
            for loss in LOSSES:
                if metrics[keys[0]][loss] >= metrics[keys[1]][loss]:
                    stops.append(year + "_" + loss)
                if year in ("2024", "pooled"):
                    bound = z["bounds"].get(tag, {}).get(loss)
                    if not bound:
                        missing.append(year + "_" + loss)
                    elif bound["upper95"] >= 0:
                        stops.append(year + "_" + loss + "_bound")
        results[tag] = dict(
            status="FAIL"
            if stops
            else "UNRESOLVED"
            if missing
            else "SUPPORTED_PROBABILITY_ONLY",
            stops=stops,
            missing=missing,
        )
    return results


def bounds(data, slots, weights, group):
    take = data["side"] > 0
    y, week = data["side"][take] == 1, slots[take]
    m = weights.shape[1]
    n = weights @ np.bincount(week, minlength=m)

    def loss(key):
        g = data[key][take]
        return dict(
            brier=(blocks.prob(g) - y) ** 2,
            log_loss=np.logaddexp(0.0, np.where(y, -g, g)),
        )

    left, ref, prior = map(loss, ("recent", "history", "recent_prior"))
    out = {}
    for tag, x, z, suffix, sgn in (
        ("reference_vs_prior", ref, prior, "_vs_history_prior", 1),
        ("sequence_vs_reference", left, ref, "", -1),
    ):
        out[tag] = {}
        for k in LOSSES:
            d = x[k] - z[k]
            total = weights @ np.bincount(week, weights=d, minlength=m)
            ci = blocks.summary(
                float(d.mean()),
                np.divide(total, n, out=np.full(len(n), np.nan), where=n > 0),
                test=False,
            )
            check = group["inference"].get(k + suffix)
            if check and ci:
                need(
                    abs(check["point"] - sgn * ci["point"]) < 1e-12
                    and abs(check["lo"] - sgn * ci["lo" if sgn > 0 else "hi"]) < 1e-12,
                    "MOVE_PRIOR_INTERVAL",
                )
            out[tag][k] = ci
    return out


def measure(p, guard):
    t, price = load_prices(p, guard)
    records = read(p["label_result"])
    # Verify the complete 2021 inclusion and purge against the pre-existing label census.
    y = t[: records["years"]["2021"]["rows"]]
    sides = sign_at(t, price, y + BAR, y + HOUR)
    need(
        np.bincount(sides + 1, minlength=4).tolist()
        == records["years"]["2021"]["hour_sides"],
        "MOVE_PRIOR_2021",
    )
    arrays, masks, stats, months, pages, risks = {}, {}, {}, {}, {}, {}
    sizes = []
    for key in pool.WINDOWS:
        if key != "pooled":
            d, take, stats[key] = fold(p, guard, key, t, price, records)
            arrays[key], masks[key] = d, take
            rows = [d["issue"]]
            months.update(
                {
                    m: pool.scored.panel(d, sl)
                    for m, sl in w._issue_months(d["issue"], int(key)).items()
                }
            )
        else:
            d = {
                k: np.concatenate([z[k] for z in arrays.values()])
                for k in arrays["2022"]
            }
            take = {
                k: np.concatenate([z[k] for z in masks.values()]) for k in masks["2022"]
            }
            rows = [z["issue"] for z in arrays.values()]
        weeks, slots, weights = pool.stratified(rows)
        n = weights.shape[1]
        if key != "pooled":
            sizes.append(n)
        pages[key] = pool.evaluate(d, take, weeks, slots, weights)
        g = pages[key]["all"]
        g["bounds"] = bounds(d, slots, weights, g)
        table = holm.weekly(d, take, slots, n, pages[key])
        risks[key] = (
            holm.risk_counts(sizes if key == "pooled" else [n], table)
            if table[0]
            else {}
        )
        print("MOVE_PRIOR", key, g["report"]["direction"]["history"]["n"], flush=True)
    adj = holm.adjust(pages, risks)
    need(
        len(months) == 36
        and adj["family"] == 1000
        and pages["pooled"]["all"]["report"]["direction"]["history"]["n"] == 203026
        and all(
            g["report"]["path"]["history"] == g["report"]["path"]["recent"]
            for page in pages.values()
            for g in page.values()
        )
        and h.current_live_boot() == p["expected_boot"]
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {x["path"] for x in p["inputs"].values()},
        "MOVE_PRIOR_COMPLETE",
    )
    return dict(
        pages=pages,
        months=months,
        stats=stats,
        holm=adj,
        roles=protocol()["roles"],
        decision=comparison(pages),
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
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "MOVE_PRIOR_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "MOVE_PRIOR_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
