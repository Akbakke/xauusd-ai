"""Frozen TRAIN reference for the next move from two already closed M5 prices."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
from pathlib import Path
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


SIZE_FIRST = "M5_FIRST_PASSAGE_POST_HIT_MOVE_SIZE_20261223_001"
SIZE_NAME = "M5_FIRST_PASSAGE_POST_HIT_MOVE_SIZE_20261223_002"
SIZE_PREDECESSOR = dict(
    path=str(h.EVIDENCE / SIZE_FIRST / "TERMINAL.json"),
    sha256="9498c05033d9ef4c5c0f5562d54b5723174f363125dfde035310aaaeb87fdf41",
)
SIZE_ROOT = h.EVIDENCE / SIZE_NAME
SIZE_QUALIFICATION = h.EVIDENCE / (SIZE_NAME + "_SOURCE_QUALIFICATION.json")
SIZE_PARENT = dict(
    path=str(
        h.EVIDENCE
        / "M5_FIRST_PASSAGE_POST_HIT_CLOCK_PROJECT_20261223_001"
        / "TERMINAL.json"
    ),
    sha256="3a9a499dde33557d2687895dd6f0e6d0f181bb518b0629ab22b7a601a11536b9",
)


def size_protocol():
    return dict(
        scope="MOVE_SIZE 002. Check the operator FLAT question on fixed chronological 2022-24 TRAIN forecasts. Separate next M5 bar range, +5 to +60 absolute close change and intervening two-sided hits at existing 0.5 and 1 M5 ATR scales. No threshold selection, relabeling, new forecasts, fit, DEV, TEST or scaling.",
        source="Original 2009-24 M5 prefix for the causal Wilder ATR14 at issue. Same 2022-24 forecasts and +5/+60 labels, no later data. No value chosen on model performance.",
        bands="Absolute net change <0.5, [0.5,1), >=1 M5 ATR. Equal separate. Next whole M5 high-low separately at same cutoffs. Known endpoints survive a missing interior but an incomplete path cannot be called quiet. Count both sides hit in known order and same-bar ambiguity separately.",
        primary="Does excess UP persist among >=1 ATR unequal endpoints in 2024? Require point and paired 2.5 percentile strictly positive. Missing support unresolved. Other estimates descriptive. No future size or range available at issue.",
        support=blocks.protocol()["support"],
        seed=blocks.SEED,
        draws=blocks.DRAWS,
        block_weeks=blocks.BLOCK,
    )


RANK_NAME = "M5_FIRST_PASSAGE_POST_HIT_MOVE_RANK_20261223_001"
RANK_ROOT = h.EVIDENCE / RANK_NAME
RANK_QUALIFICATION = h.EVIDENCE / (RANK_NAME + "_SOURCE_QUALIFICATION.json")
RANK_PARENT = dict(
    path=str(SIZE_ROOT / "TERMINAL.json"),
    sha256="5b677bc5f703ec81efe16a455c7e9a13e41c3d9e70d9eb01575d85f0ee4e4590",
)


def rank_protocol():
    return dict(
        scope="MOVE_RANK 001. Test whether the frozen +60 absolute UP versus DOWN logit gap ranks large +5 to +60 moves at issue better than the last closed M5 range divided by issue ATR14. Same 2022-24 TRAIN folds. No filter, threshold choice, relabeling, fit, DEV, TEST or scaling.",
        outcome="Same MOVE_SIZE 002 endpoint change >= one issue M5 ATR14 vs all smaller known pairs including equal. Keep missing separate. Realized signs, paths and month are diagnostics only, never predictors.",
        comparisons="AUC with half credit for ties. Each year, all known and separately actual UP and DOWN. Within-month AUC weighted by comparable pairs. Do not pool scores from different models. Ordered reversals, original regime, session, volatility and MTF strata descriptive.",
        support="Both large and smaller at least 100 each spanning eight UTC weeks each. Any missing primary interval or month comparison unresolved.",
        decision="One conjunction. Each primary annual AUC and the within-month weighted AUC must beat both 0.5 and the causal reference. Both annual differences require strictly positive lower 2.5 percentiles in each primary panel. Otherwise stop. No subgroup selection or escalation.",
        uncertainty=pool.protocol()["blocks"],
        seed=blocks.SEED,
        draws=blocks.DRAWS,
        block_weeks=blocks.BLOCK,
    )


def plan(*, size=False, rank=False):
    name, qual, specification = (
        (SIZE_NAME, SIZE_QUALIFICATION, size_protocol())
        if size
        else (NAME, QUALIFICATION, protocol())
    )
    if rank:
        name, qual, specification = RANK_NAME, RANK_QUALIFICATION, rank_protocol()
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(qual)), read(ref(h.POLICY))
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
        q["name"] == name
        and q["source_commit"] == head
        and q["protocol"] == specification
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
    start = 2009 if size or rank else 2021
    parts = spec["parts"][start - 2025 :]
    need(
        spec["cutoff_ns"] == decade.END and len(parts) == 2025 - start,
        "MOVE_PRIOR_SOURCE",
    )
    parent = PARENT
    if rank:
        evidence.extend(
            lane[k] for k in ("terminal", "plan", "result", "final_archive")
        )
        parent = RANK_PARENT
        lane = pool.scored.check.closed(policy, SIZE_NAME, parent)
        prior = read(lane["plan"])
        record = read(lane["result"])
        need(
            parent == policy["current_work"]["latest_terminal"]
            and lane["result"]
            == goal["evidence"]["post_hit_move_size"]["result"]
            == prog["decade"]["move_size_evidence"]
            and prior["protocol"] == size_protocol()
            and prior["inputs"] == {**inputs, **raw["inputs"]}
            and prior["folds"] == folds
            and prior["label_result"] == base["result"]
            and record["plan"] == lane["plan"]
            and record["source_unchanged"]
            and record["decision"]
            == size_decision(record["pages"])
            == dict(status="UP_EXCESS_ON_LARGE_MOVES")
            and labels.a.first.hit.THRESHOLD == 0.5
            and labels.native.EMA50_200_ATR_PERIOD == 14,
            "RANK_CONTEXT",
        )
        diag.context.archive_verified(
            lane["final_archive"], lane["plan"], "FINAL", name=SIZE_NAME
        )
    elif size:
        abort = policy[SIZE_FIRST.lower()]
        term = read(SIZE_PREDECESSOR)
        first = read(abort["plan"])
        need(
            abort
            == policy["current_work"]["direction_low_adverse_work"][SIZE_FIRST.lower()]
            and abort["state"] == "ABORTED_CONSUMED"
            and abort["terminal"] == SIZE_PREDECESSOR
            and term["status"] == "ABORTED"
            and term["failure"] == "EARLY_DEVELOPMENT_DATA_SIZE_TOTALS"
            and term["plan"] == abort["plan"]
            and not term["relaunch_allowed"]
            and not term["remaining_invocations"]
            and first["protocol"]
            == dict(specification, scope=specification["scope"].replace("002.", "001."))
            and first["folds"] == folds
            and first["inputs"] == {**inputs, **raw["inputs"]}
            and first["parent_terminal"] == SIZE_PARENT,
            "SIZE_PREDECESSOR",
        )
        evidence.extend(abort[k] for k in ("terminal", "plan", "final_archive"))
        parent = SIZE_PARENT
        evidence.extend(
            lane[k] for k in ("terminal", "plan", "result", "final_archive")
        )
        lane = pool.scored.check.closed(
            policy, Path(parent["path"]).parent.name, parent
        )
        need(
            lane["result"] == goal["evidence"]["post_hit_clock_project"]["result"]
            and SIZE_PREDECESSOR == policy["current_work"]["latest_terminal"]
            and labels.a.first.hit.THRESHOLD == 0.5
            and labels.native.EMA50_200_ATR_PERIOD == 14,
            "SIZE_CONTEXT",
        )
        diag.context.archive_verified(
            lane["final_archive"],
            lane["plan"],
            "FINAL",
            name=Path(parent["path"]).parent.name,
        )
    for y, part in enumerate(parts, start):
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
        name=name,
        source_commit=head,
        protocol=specification,
        qualification=ref(qual),
        parent_terminal=parent,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        output_root=str(h.EVIDENCE / name),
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


def size_bands(t, ohlc, issue, atr, side, state):
    """Separate the next bar, net movement, and order of material excursions after the +5 close."""
    need(
        atr.shape == issue.shape
        and np.isfinite(atr).all()
        and (atr > 0).all()
        and np.array_equal(side, sign_at(t, ohlc[:, 3], issue + BAR, issue + HOUR)),
        "SIZE_ENDPOINTS",
    )
    grid = issue[:, None] + BAR * np.arange(1, 13)
    idx = np.minimum(np.searchsorted(t, grid), len(t) - 1)
    seen = t[idx] == grid
    complete = seen.all(1)
    a = ohlc[idx[:, 0], 3]
    amount = abs(ohlc[idx[:, -1], 3] - a)
    span = ohlc[idx[:, 0], 1] - ohlc[idx[:, 0], 2]

    def bins(v, ok):
        return np.where(ok, (v >= atr * 0.5).astype(int) + (v >= atr), -1)

    high, low = ohlc[idx[:, 1:], 1], ohlc[idx[:, 1:], 2]
    plus = high - a[:, None] >= atr[:, None] * 0.5
    minus = a[:, None] - low >= atr[:, None] * 0.5

    def lead(mask):
        return np.where(mask.any(1), mask.argmax(1), 12)

    u, d = lead(plus), lead(minus)
    ordered = np.isin(state, [5, 6])
    need(
        np.array_equal(
            ordered[complete], ((u != d) & (np.maximum(u, d) < 12))[complete]
        )
        and np.array_equal((state == 3)[complete], ((u == d) & (u < 12))[complete]),
        "SIZE_ORDER",
    )
    return dict(
        net=bins(amount, side >= 0),
        bar=bins(span, seen[:, 0]),
        complete=complete,
        quiet_path=complete
        & (np.maximum(high.max(1), a) - np.minimum(low.min(1), a) < 0.5 * atr),
    )


def size_panel(d, b, take, slots=None, wt=None):
    mask = take & (d["side"] > 0)
    gap = d["recent"][mask]
    up = d["side"][mask] == 1
    out = pool.scored.score.binary(gap, up)
    out.update(
        ordered=int(np.count_nonzero(mask & np.isin(d["state"], [5, 6]))),
        simultaneous=int(np.count_nonzero(mask & (d["state"] == 3))),
        complete=int(np.count_nonzero(mask & b["complete"])),
        quiet_path=int(np.count_nonzero(mask & b["quiet_path"])),
        next_bar_counts=np.bincount(b["bar"][mask], minlength=3).tolist(),
    )
    if wt is not None:
        support = blocks.counts(gap, up, slots[mask])
        out.update(support=support, interval=None)
        if support["supported"]:

            def sums(z=None):
                return wt @ np.bincount(slots[mask], weights=z, minlength=wt.shape[1])

            n = sums()
            if (n > 0).all():
                out["interval"] = blocks.summary(
                    out["up_bias"], sums((gap > 0).astype(float) - up) / n, test=False
                )
    return out


def size_decision(pages):
    x = pages["2024"]["bands"]["large"]
    ci = x["interval"]
    if ci is None or not x["support"]["supported"]:
        return dict(status="UNRESOLVED")
    return dict(
        status="UP_EXCESS_ON_LARGE_MOVES"
        if ci["lo"] > 0 and x["up_bias"] > 0
        else "NOT_ESTABLISHED"
    )


def size_coverage(groups, n):
    return (
        set(groups)
        == {
            "regime_" + k
            for k in (
                "range_proxy",
                "transition",
                "trend_up",
                "trend_down",
                "undirected",
            )
        }
        and sum(g["n"] for g in groups.values()) == n
    )


def rank_panel(scores, net, take, slots, wt=None):
    known = take & (net >= 0)
    large = net[known] == 2
    weeks = slots[known]
    n = len(large)
    count = int(large.sum())
    support = all(
        mask.sum() >= 100 and len(np.unique(weeks[mask])) >= 8
        for mask in (large, ~large)
    )
    x, y = (score[known] for score in scores)
    auc, ref_auc = (
        pool.scored.score.w.side_metrics.exact_auc(z, large) for z in (x, y)
    )
    result = dict(
        n=n, large=count, auc=auc, reference=ref_auc, supported=support, bounds=None
    )
    if wt is not None and support:
        weights = np.vstack([np.ones(wt.shape[1]), wt])
        u, v = (blocks.weighted_auc(weeks, z, large, weights) for z in (x, y))
        need(u[0] == auc and v[0] == ref_auc, "RANK_PARITY")
        result["bounds"] = [
            blocks.summary(float(z[0]), z[1:], test=False) for z in (u - 0.5, u - v)
        ]
    return result


def rank_page(d, b, span, slots, wt, fold, year, *, paired=None):
    scores = (
        (abs(d["recent"]), span) if paired is None else (paired[:, 1], paired[:, 0])
    )
    need(np.isfinite(span).all() and (span >= 0).all(), "RANK_ISSUE_RANGE")
    net = b["net"]
    masks = dict(all=net >= 0, up=d["side"] == 1, down=d["side"] == 2)
    primary = {k: rank_panel(scores, net, v, slots, wt) for k, v in masks.items()}
    months = {}
    for m, sl in w._issue_months(d["issue"], year).items():
        if paired is not None and m < f"{year}-07":
            need(sl.stop == sl.start, "RANK_FIT_OVERLAP")
            continue
        inside = np.zeros(len(net), bool)
        inside[sl] = True
        months[m] = {
            k: rank_panel(scores, net, v & inside, slots) for k, v in masks.items()
        }
    for k, record in primary.items():
        rows = [x[k] for x in months.values()]
        need(
            len(rows) == (12 if paired is None else 6)
            and all(sum(y[c] for y in rows) == record[c] for c in ("n", "large")),
            "RANK_MONTHS",
        )
        pairs = [y["large"] * (y["n"] - y["large"]) for y in rows]
        record["within"] = (
            {
                c: float(np.average([y[c] for y in rows], weights=pairs))
                for c in ("auc", "reference")
            }
            if all(pairs)
            else None
        )
    groups = {
        key: rank_panel(scores, net, mask, slots)
        for key, mask in blocks.masks(d, fold["cuts"], fold["limits"])
        if key.startswith(("session_", "regime_", "volatility_", "mtf_"))
    }
    groups["ordered"] = rank_panel(scores, net, np.isin(d["state"], [5, 6]), slots)
    need(
        size_coverage(
            {k: v for k, v in groups.items() if k.startswith("regime_")},
            primary["all"]["n"],
        ),
        "RANK_GROUPS",
    )
    return dict(primary=primary, months=months, groups=groups)


def rank_decision(pages):
    missing, stops = [], []
    for year in ("2022", "2023", "2024"):
        for side in ("all", "up", "down"):
            x = pages[year]["primary"][side]
            bounds = x["bounds"]
            if not x["supported"] or not x["within"] or not bounds or not all(bounds):
                missing.append(year + "_" + side)
            elif min(v["lo"] for v in bounds) <= 0 or any(
                y["auc"] <= max(0.5, y["reference"]) for y in (x, x["within"])
            ):
                stops.append(year + "_" + side)
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "RANK_ONLY",
        missing=missing,
        stops=stops,
    )


def size_source(p, guard):
    import pandas as pd

    guard["active_inputs"] = [x["path"] for x in p["source_spec"]["parts"]]
    source.checked_inputs(p)
    bars, prices, decoded = source.read_source(p)
    source.checked_inputs(p)
    guard["active_inputs"] = []
    t = bars + BAR
    need(
        len(t) == decoded == 1109657 and t[-1] < decade.END and (np.diff(t) > 0).all(),
        "SIZE_CLOCK",
    )
    atr = labels.native.wilder_atr(
        *(pd.Series(prices[:, i]) for i in (1, 2, 3)), 14
    ).to_numpy()
    return t, prices, atr


def size_measure(p, guard):
    t, prices, atr = size_source(p, guard)
    pages = {}
    rank = p["name"] == RANK_NAME
    prior = read(p["parent_result"])["pages"] if rank else None
    for key, entry in p["folds"].items():
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        issue, rows = d["issue"], d["rows"]
        need(
            decade.year_axis(key, rows, issue) == entry["axis"]
            and np.array_equal(t[rows], issue)
            and pool.scored.tables(d, int(key)) == read(entry["result"])["table"],
            "SIZE_REPLAY",
        )
        b = size_bands(t, prices, issue, atr[rows], d["side"], d["state"])
        _, slots, wt = pool.stratified([issue])
        takes = dict(
            all=np.ones(len(issue), bool),
            small=b["net"] == 0,
            middle=b["net"] == 1,
            large=b["net"] == 2,
        )
        bands = {k: size_panel(d, b, v, slots, wt) for k, v in takes.items()}
        months = {}
        for m, sl in w._issue_months(issue, int(key)).items():
            take = np.zeros(len(issue), bool)
            take[sl] = True
            months[m] = {n: size_panel(d, b, v & take) for n, v in takes.items()}
        fold = read(entry["plan"])
        groups = {
            k: size_panel(d, b, take & takes["large"], slots, wt)
            for k, take in blocks.masks(d, fold["cuts"], fold["limits"])
            if k.startswith("regime_")
        }
        need(
            size_coverage(groups, bands["large"]["n"])
            and len(months) == 12
            and bands["all"]["n"]
            == sum(bands[k]["n"] for k in ("small", "middle", "large")),
            "SIZE_TOTALS",
        )
        pages[key] = dict(
            bands=bands,
            months=months,
            large_regimes=groups,
            rows=len(rows),
            unknown=int((d["side"] < 0).sum()),
            equal=int((d["side"] == 0).sum()),
            equal_ordered=int(((d["side"] == 0) & np.isin(d["state"], [5, 6])).sum()),
            next_bar=np.bincount(b["bar"] + 1, minlength=4).tolist(),
        )
        if rank:
            need(pages[key] == prior[key], "RANK_SIZE_PARITY")
            span = (prices[rows, 1] - prices[rows, 2]) / atr[rows]
            pages[key] = rank_page(d, b, span, slots, wt, fold, int(key))
    need(
        set(pages) == {"2022", "2023", "2024"}
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"]
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()},
        "SIZE_COMPLETE",
    )
    return dict(
        pages=pages,
        decision=rank_decision(pages) if rank else size_decision(pages),
        model_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        dev_fit=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    size = sys.argv[1:] == ["size", "run"]
    rank = sys.argv[1:] == ["rank", "run"]
    if size or rank:
        sys.argv.pop(1)
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "MOVE_PRIOR_ENTRY")
    q = read(
        ref(
            RANK_QUALIFICATION
            if rank
            else SIZE_QUALIFICATION
            if size
            else QUALIFICATION
        )
    )
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "MOVE_PRIOR_BOOT")
    if rank:
        diag.execute(
            RANK_NAME, RANK_PARENT, lambda: plan(rank=True), size_measure, FIREWALL
        )
    elif size:
        diag.execute(
            SIZE_NAME, SIZE_PREDECESSOR, lambda: plan(size=True), size_measure, FIREWALL
        )
    else:
        diag.execute(NAME, PARENT, plan, measure, FIREWALL)
