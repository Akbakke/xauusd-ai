"""Authenticated TRAIN-only T75 clock. Inputs are frozen before a separate outcome join."""

from pathlib import Path
import resource

import numpy as np

from gx1.audit import native_m5_post_hit_h1_t75_first_score_v1 as frozen
from gx1.audit import native_m5_post_hit_irecheck_v1 as recheck
from gx1.contracts import native_m5_rolling_hour_v1 as task
from gx1.contracts import market_state_native_m5_targets_v1 as native

moves = frozen.score.hour.moves
a, need, read, digest = moves.a, moves.need, moves.read, moves.w.digest
BAR, DAY, END = task.BAR, moves.decade.DAY, moves.decade.END
FILE = "HYBRID_M5.npz"
HISTORY = 96  # 95 preceding M5 bars and the predecessor for the first return
YEARS = (2021, 2022, 2023, 2024)
TASKS = ("A", "J", "U", "Rup", "Rdown")
REASONS = ("complete", "weekly_closure", "missing_expected_open", "both")
CONTEXT = ("tf_closed_ns", "tf_open_sign", "tf_close_sign", "tf_known", "tf_gap",
           "h1_return", "regime", "regime_known", "h1_elapsed_ns")
ISSUE = ("rows", "issue", "year", "last_input_ns", "close", "ohlc", "m5_atr",
          "h1_closed_ns", "h1_atr", "h1_close",
          "past", "valid", "recheck", "origins")
WARMUP = ("pre_issue", "pre_ohlc")
INPUTS = ISSUE + CONTEXT + WARMUP
HOUR = ISSUE + ("mature_ns", "day_mature_ns", "full", "reason", "state", "mask", "quiet",
                 "net", "rise", "fall", "opened", "seen", "first", "observed", "adverse",
                 "legs", "leg", "order")
KEYS = HOUR + CONTEXT + WARMUP


def bindings(policy):
    """Read only qualified receipts and metadata. Never infer an axis from available labels."""
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    evidence = []

    def source(owner, tag):
        x = goal["evidence"]["post_hit_" + tag]
        lane = frozen.score.scored.check.closed(policy, owner.NAME, x["terminal"])
        p, out = read(lane["plan"]), read(lane["result"])
        need(all(lane[k] == x[k] for k in ("plan", "result", "final_archive"))
             and lane["result"] == goal["direction_program"]["decade"][tag + "_evidence"]
             and p["name"] == owner.NAME and p["protocol"] == owner.protocol()
             and p["source_spec"]["cutoff_ns"] == END and not p["TEST_authorized"]
             and out["plan"] == lane["plan"] and out["claim"] == lane["claim"]
             and out["source_unchanged"] and not out["payload"]["denied_attempts"]
             and not any(out[k] for k in ("training_authorized", "optimizer_updates", "dev_scored",
                                          "test_data_used", "selection", "scaling_authorized")),
             "HYBRID_SOURCE:" + tag)
        frozen.diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=owner.NAME)
        evidence.extend(lane[k] for k in ("terminal", "plan", "claim", "result", "final_archive"))
        return p, out

    train, left = source(frozen.labels, "h1_t75_first")
    later, right = source(frozen, "h1_t75_first_score")
    need(train["years"] == list(YEARS[:-1]) and later["years"] == list(YEARS[1:])
         and len(train["inputs"]) == 16 and right["control_exact"]
         and all(train[k] == later[k] for k in ("source_spec", "source_metadata"))
         and all(later["inputs"][k] == v for k, v in train["inputs"].items())
         and all(train["axes"][y] == later["axes"][y]
                 and left["comparison"][y]["target_sha256"] == right["reduced"][y]["target_sha256"]
                 for y in ("2022", "2023")), "HYBRID_SOURCES_DIFFER")
    refs = right["fresh"]["benchmarks"]["pages"]
    d1 = goal["evidence"]["fresh_d1_history"]
    minimum = d1["minimum_closed_D1_from_scratch"]
    need(d1["feature"] == "ema200_slope_atr"
         and d1["D1_ema_span"] - 1 + d1["D1_slope_lag"] == d1["D1_minimum_unavailable_prefix"]
         and d1["D1_minimum_unavailable_prefix"] + d1["required_usable_D1_rows"] == minimum == 471,
         "HYBRID_COLD_START")
    return dict(minimum_d1=minimum, bar_contract=native.contract(), source_spec=train["source_spec"], source_metadata=train["source_metadata"],
                inputs=train["inputs"], axes={**train["axes"], **later["axes"]},
                folds=train["folds"], years=list(YEARS), evidence=evidence,
                t75=dict(targets={k: v["target_sha256"] for k, v in
                                  {**left["comparison"], **right["reduced"]}.items()},
                         prefix={k: v["side_sha256"] for k, v in left["pages"].items()},
                         past={k: v["net"]["reference"] for k, v in refs.items()}),
                output_names=[FILE], maximum_invocations=1, model_forwards=0, optimizer_updates=0,
                TEST_authorized=False, dev_scored=False, training_authorized=False, selection=False)


def load_inputs(binding, guard):
    """Authenticate the whole archive but materialize only causal columns for encoding."""
    guard["active_inputs"] = [binding["path"]]
    try:
        path = moves.h.typed(binding)
        need(moves.ref(path) == binding, "HYBRID_FILE")
        with np.load(path, allow_pickle=False) as data:
            need(len(data.files) == len(KEYS) and set(data.files) == set(KEYS), "HYBRID_MEMBERS")
            result = {k: data[k] for k in INPUTS}
    finally:
        guard["active_inputs"] = []
    for x in result.values():
        x.setflags(write=False)
    return result


def inputs(t, px, m5, scale, rows, year):
    """One issue for every original row. Reset pending first passages at each forecast year."""
    atr, closed, h1 = scale
    issue = t[rows]
    need((np.diff(rows) == 1).all() and (closed[rows] <= issue).all()
         and (closed[rows] > 0).all()
         and all((a[rows] > 0).all() and np.isfinite(a[rows]).all() for a in (m5, h1)), "HYBRID_ASOF")
    carry, counts = recheck.clock(issue, px[rows], .75 * atr[rows])
    trailing = frozen.turns.prev.past(t, px[:, 3], rows)
    valid = trailing["valid"]
    past = np.sign(np.where(valid, trailing["net"], 0)).astype(np.int8)
    ready = rows[valid]
    need((ready >= 12).all() and np.array_equal(
        past[valid], np.sign(px[ready, 3] - px[ready - 12, 3])), "HYBRID_PAST")
    result = dict(rows=rows, issue=issue, year=np.full(len(issue), year, np.int16),
                  last_input_ns=t[rows], close=px[rows, 3], ohlc=px[rows], m5_atr=m5[rows],
                  h1_closed_ns=closed[rows], h1_close=h1[rows],
                  h1_atr=atr[rows], past=past, valid=valid, recheck=carry, origins=counts)
    for x in result.values():
        x.setflags(write=False)
    return result


def raw_paths(t, px, rows, distance, z):
    """Independent UTC slot lookup and inclusive first-hit walk, no shifted close substitutions."""
    issue = t[rows]
    start, stop = rows[0], np.searchsorted(t, issue[-1] + 12 * BAR, side="right")
    need(np.all(np.diff(t[start:stop]) >= BAR) and not np.any(t[start:stop] % BAR)
         and issue[-1] - issue[0] <= 366 * DAY, "HYBRID_GRID")
    slots = (t[start:stop] - issue[0]) // BAR
    lookup = np.full((issue[-1] - issue[0]) // BAR + 13, -1, np.int64)
    lookup[slots] = np.arange(start, stop)
    indices = lookup[(issue[:, None] - issue[0]) // BAR + np.arange(1, 13)]
    seen = indices >= 0
    need(np.array_equal(seen, z["seen"]) and not (seen & ~z["opened"]).any(), "HYBRID_SEEN")
    full = seen.all(1)
    closure = (~z["opened"]).any(1)
    missing = (z["opened"] & ~seen).any(1)
    reason = closure.astype(np.int8) + 2 * missing.astype(np.int8)
    need(np.array_equal(reason == 0, full), "HYBRID_MISSING")
    # Compare partial paths too. A post-gap observation is not an exact first time.
    anchor = px[rows, 3]
    first = np.zeros((len(rows), 2), np.int8)
    observed = np.zeros_like(first)
    gap = np.zeros_like(full)
    for j in range(12):
        gap |= z["opened"][:, j] & ~seen[:, j]
        first[gap[:, None] & (first == 0)] = -1
        i = np.flatnonzero(seen[:, j])
        b = indices[i, j]
        for side, change in enumerate((px[b, 1] - anchor[i], anchor[i] - px[b, 2])):
            hit = i[change >= distance[i]]
            first[hit[first[hit, side] == 0], side] = j + 1
            observed[hit[observed[hit, side] == 0], side] = j + 1
    first[~z["opened"].any(1)] = -1
    need(np.array_equal(first, z["first"]) and np.array_equal(observed, z["observed"]), "HYBRID_LEADS")
    u, d = first.T
    state = np.full(len(rows), -1, np.int8)
    categories = ((u == 0) & (d == 0), (u > 0) & (d == 0), (d > 0) & (u == 0),
                  (u > 0) & (d > u), (d > 0) & (u > d), (d > 0) & (d == u))
    for k, take in enumerate(categories):
        state[full & take] = k
    need(np.all(np.sum(categories, axis=0)[full] == 1)
         and np.array_equal(state, np.where(full, z["state"], -1)), "HYBRID_STATES")
    up = (state == 1) | (state == 3)
    down = (state == 2) | (state == 4)
    mask = np.column_stack((full, state > 0, up | down, up, down))
    side = np.select([up, down], [1, 0], -1).astype(np.int8)
    need(np.array_equal(side, frozen.labels.base.old.sides(z)), "HYBRID_SIDE")
    net, rise, fall = np.full((3, len(rows)), np.nan)
    end = seen[:, -1]
    net[end] = px[indices[end, -1], 3] - anchor[end]
    rise[full] = px[indices[full], 1].max(1) - anchor[full]
    fall[full] = anchor[full] - px[indices[full], 2].min(1)
    return dict(full=full, reason=reason, state=state, mask=mask, net=net, rise=rise, fall=fall)


def regimes(h1_end, close, atr):
    """Four issue-time coordinates, on the native observed H1 clock. No fitted cutoffs."""
    n = len(close)
    need(n and h1_end.shape == close.shape == atr.shape == (n,)
         and not (h1_end % (12 * BAR)).any() and (np.diff(h1_end) > 0).all()
         and np.isfinite(close).all() and (close > 0).all(), "HYBRID_H1_CLOCK")
    ret = np.r_[np.nan, np.log(close[1:] / close[:-1])]
    values = np.full((n, 4), np.nan)
    bps = 1e4 * atr / close
    # The reference excludes the current H1. Bound the median's working copy.
    if n > 120:
        windows = np.lib.stride_tricks.sliding_window_view(bps[:-1], 120)
        for i in range(0, len(windows), 4096):
            past = windows[i:i + 4096]
            median = np.median(past, axis=1)
            now = bps[120+i:120+i+len(past)]
            ok = (now > 0) & np.isfinite(now) & np.isfinite(median) & (median > 0)
            values[120+i+np.flatnonzero(ok), 0] = np.log(now[ok] / median[ok])
    if n > 12:
        diff = close[12:] - close[:-12]
        travel = np.lib.stride_tricks.sliding_window_view(np.abs(np.diff(close)), 12).sum(1)
        np.divide(np.abs(diff), travel, out=values[12:, 1], where=travel > 0)
        values[12:, 2] = np.sign(diff)
    if n > 24:
        squared = np.lib.stride_tricks.sliding_window_view(ret[1:] ** 2, 24)
        short = np.sqrt(squared[:, -6:].mean(1))
        long = np.sqrt(squared.mean(1))
        ok = (short > 0) & (long > 0)
        values[24+np.flatnonzero(ok), 3] = np.log(short[ok] / long[ok])
    need(not np.isinf(values).any(), "HYBRID_REGIME_FINITE")
    return ret, values, np.isfinite(values)


def context(t, px, scale, rows, manifest, stop):
    """Only published TF bars, including both known equality signs and gaps."""
    import pandas as pd

    tape = native.build_native_m5_targets(t - BAR, px, source_ref=manifest, cutoff_ns=int(stop))
    issue = t[rows]
    need(np.array_equal(tape.issue_ns, t) and rows[0] >= HISTORY
         and native.TIMEFRAMES == ("M5", "M15", "H1", "H4", "D1"), "HYBRID_TAPE")
    out = {k: np.empty((len(rows), len(native.TIMEFRAMES)), dtype=kind)
           for k, kind in zip(CONTEXT[:5], (np.int64, np.int8, np.int8, bool, bool), strict=True)}
    history = {}
    for j, tf in enumerate(native.TIMEFRAMES):
        b = tape.bars_by_timeframe[tf]
        index = np.searchsorted(b.available_ns, issue, side="right") - 1
        duration = int(native.MULTI_TF_SHIFT[tf].value)
        phase = int(native.MULTI_TF_RESAMPLE_ORIGIN_OFFSET[tf].value)
        # Rebuild the latest nonempty, fully closed bin from raw prices, not the TF table.
        nominal = (issue - phase) // duration * duration + phase
        last = np.searchsorted(t, nominal, side="right") - 1
        closed = (t[last] - BAR - phase) // duration * duration + phase + duration
        left = np.searchsorted(t, closed - duration, side="right")
        need((index >= 1).all() and (last >= left).all()
             and np.array_equal(closed, b.available_ns[index]) and (closed <= issue).all()
             and np.array_equal(b.ohlc[index, 0], px[left, 0])
             and np.array_equal(b.ohlc[index, 3], px[last, 3])
             and np.array_equal(b.open_sign[index], np.sign(px[left, 0] - b.ohlc[index-1, 0]))
             and np.array_equal(b.close_sign[index], np.sign(px[last, 3] - b.ohlc[index-1, 3])),
             "HYBRID_CLOSED:" + tf)
        out["tf_closed_ns"][:, j] = closed
        out["tf_open_sign"][:, j] = b.open_sign[index]
        out["tf_close_sign"][:, j] = b.close_sign[index]
        out["tf_known"][:, j] = b.observed_previous[index]
        out["tf_gap"][:, j] = b.source_gap[index]
        # Count only bins fully inside the authenticated prefix at cold start.
        offset = int(b.bar_start_ns[0] < t[0] - BAR)
        history[tf] = int(index[0] + 1 - offset)
        if tf == "H1":
            ends, prices = b.available_ns[offset:], b.ohlc[offset:]
            at = index - offset
            atr = native.wilder_atr(*(pd.Series(prices[:, col]) for col in (1, 2, 3)), 14).to_numpy()
            need((at >= 1).all() and np.array_equal(ends[at], scale[1][rows])
                 and np.array_equal(prices[at, 3], scale[2][rows])
                 and np.array_equal(atr[at], scale[0][rows]), "HYBRID_REGIME_H1")
            ret, values, known = regimes(ends, prices[:, 3], atr)
            out.update(h1_return=ret[at], regime=values[at], regime_known=known[at],
                       h1_elapsed_ns=ends[at]-ends[at-1])
    pre = slice(rows[0] - HISTORY, rows[0])
    out.update(pre_issue=t[pre], pre_ohlc=px[pre])
    need(out["tf_known"].all() and (out["pre_issue"] < issue[0]).all(), "HYBRID_HISTORY")
    return out, dict(tf=list(native.TIMEFRAMES), history_at_first_issue=history,
                     regime_missing=(~out["regime_known"]).sum(0).tolist(),
                     gap_counts=out["tf_gap"].sum(0).tolist(),
                     open_equal=(out["tf_open_sign"] == 0).sum(0).tolist(),
                     close_equal=(out["tf_close_sign"] == 0).sum(0).tolist(),
                     preceding_m5=len(out["pre_issue"]))


def resolve(t, px, origin, stop):
    """Future data only enter here. Full hours require all twelve exact M5 observations."""
    rows, issue, atr = (origin[k] for k in ("rows", "issue", "h1_atr"))
    distance = .75 * atr
    z = task.targets(t, px, rows, distance, cutoff=int(stop))
    fields = raw_paths(t, px, rows, distance, z)
    full = fields["full"]
    quiet = np.full(len(issue), -1, np.int8)
    span = np.maximum(0., fields["rise"][full]) + np.maximum(0., fields["fall"][full])
    quiet[full] = span < .5 * atr[full]
    # Match the existing H1 quiet rule including the issue close, never infer it from no touch.
    need(not (quiet[fields["state"] > 0] == 1).any(), "HYBRID_QUIET")
    audit = recheck.verify_clock(issue, px[rows], distance, origin["origins"], z)
    audit.update(recheck.coverage(origin["recheck"], origin["origins"], z))
    book = dict(**origin, mature_ns=issue + 12 * BAR, day_mature_ns=issue + DAY,
                quiet=quiet, **fields, **{k: v for k, v in z.items() if k != "state"})
    need(set(book) == set(HOUR), "HYBRID_KEYS")
    return book, digest(z), audit


def summary(book, take, reference=None):
    """Post-issue support and hard sign rules. No probability inferred from a hard rule."""
    state, mask, carry, valid, past = (book[k][take] for k in ("state", "mask", "recheck", "valid", "past"))
    n = len(state)
    states = np.bincount(state + 1, minlength=7).tolist()
    support = dict(zip(TASKS, mask.sum(0).tolist(), strict=True))
    incomplete, neither, u, d, ud, du, tie = states
    need(support == dict(A=n-incomplete, J=n-incomplete-neither, U=u+d+ud+du, Rup=u+ud, Rdown=d+du)
         and len(states) == 7 and sum(states) == n, "HYBRID_ACCOUNTING")
    first = mask[:, 3].astype(np.int8) - mask[:, 4].astype(np.int8)
    active = mask[:, 2]
    matched = active & valid
    hour = dict(n=int(matched.sum()), correct=int((matched & (first == past)).sum()),
                up=int((matched & (first == 1)).sum()), up_calls=int((matched & (past == 1)).sum()),
                ties=int((matched & (past == 0)).sum()))
    if reference is not None:
        need(all(v == reference[k] for k, v in hour.items()), "HYBRID_REFERENCE")
    rechecks = {}
    for label, observed in (("all", carry != 0), ("after_up", carry == 1), ("after_down", carry == -1)):
        resolved = active & observed
        turns = resolved & (carry != first)
        stay = resolved & (carry == first)
        common = resolved & valid
        rechecks[label] = dict(
            issues=int(observed.sum()), resolved=int(resolved.sum()),
            changes=int(turns.sum()), continuations=int(stay.sum()),
            common=int(common.sum()), continuation_correct=int((common & stay).sum()),
            hour_correct=int((common & (past == first)).sum()),
            hour_turns_caught=int((common & turns & (past == first)).sum()),
            hour_continuations_lost=int((common & stay & (past != first)).sum()),
            hour_false_turns=int((common & stay & (past == -first)).sum()))
    missing = dict(zip(REASONS, np.bincount(book["reason"][take], minlength=4).tolist(), strict=True))
    need(missing["complete"] == support["A"] and sum(missing.values()) == n, "HYBRID_REASONS")
    return dict(rows=n, incomplete=incomplete, states=dict(zip(task.STATES, states[1:], strict=True)),
                both=ud+du+tie, support=support, missing=missing, hour=hour, rechecks=rechecks,
                quiet=int((book["quiet"][take] == 1).sum()), last_issue_ns=int(book["issue"][take][-1]),
                last_mature_ns=int(book["mature_ns"][take][-1]),
                last_complete_mature_ns=int(book["mature_ns"][take][mask[:, 0]][-1]))


def build(p, guard):
    """Return tape, scales, one row per unique 2021-24 close, and disjoint fold reports."""
    t, px, m5 = moves.size_source(p, guard)
    scale = frozen.scale.checked_h1(t, px)
    origins = {}
    for year in YEARS:
        key = str(year)
        axis = p["axes"][key]
        rows = np.arange(axis["first_source_row"], axis["last_source_row"] + 1, dtype=np.int64)
        need(moves.decade.year_axis(key, rows, t[rows]) == axis, "HYBRID_ISSUES:" + key)
        origins[key] = inputs(t, px, m5, scale, rows, year)
    ctx, notes = context(t, px, scale, np.concatenate([o["rows"] for o in origins.values()]),
                         p["source_spec"]["manifest"], p["source_spec"]["cutoff_ns"])
    need(notes["history_at_first_issue"]["D1"] >= p["minimum_d1"]
         and p["bar_contract"] == native.contract(), "HYBRID_D1")
    pieces, annual, prefixes = [], {}, {}
    expected = p["t75"]
    for key, origin in origins.items():
        end = int(a.base.year_bounds(int(key))[1])
        part, sha, links = resolve(t, px, origin, end)
        need(sha == expected["targets"][key], "HYBRID_TARGET_HASH:" + key)
        page = summary(part, slice(None), expected["past"][key] if key != "2021" else None)
        need(links["scored"] == page["rechecks"]["all"]["resolved"], "HYBRID_RECHECK:" + key)
        annual[key] = dict(page, target_sha256=sha, links=links)
        pieces.append(part)
    book = {k: np.concatenate([part[k] for part in pieces]) for k in HOUR}
    book.update(ctx)
    issue = book["issue"]
    need(np.array_equal(book["rows"], np.arange(moves.decade.PRIOR, np.searchsorted(t, END - DAY)))
         and np.array_equal(issue, t[book["rows"]]) and np.all(np.diff(issue) > 0), "HYBRID_GAP")
    side = frozen.labels.base.old.sides(book)
    for cut, spec in sorted(p["folds"].items()):
        rows = moves.starts.fit_axis(spec["axis"], int(cut), "recent", t)
        admitted = book["day_mature_ns"] < moves.starts.cut_ns(int(cut))
        sha = moves.decade.digest(side[admitted])
        need(np.array_equal(rows, book["rows"][admitted]) and sha == expected["prefix"][cut]
             and (book["mature_ns"][admitted] < origins[cut]["issue"][0]).all(), "HYBRID_PREFIX:" + cut)
        prefixes[cut] = dict(summary(book, admitted), side_sha256=sha, excluded_tail=spec["axis"]["excluded_tail"],
                             last_day_mature_ns=int(book["day_mature_ns"][admitted][-1]))
    score = book["year"] >= YEARS[1]
    ready = score & (book["day_mature_ns"] < END)
    audit = dict(annual=annual, prefixes=prefixes, context=notes,
                 pooled=summary(book, score, expected["past"]["pooled"]),
                 weights=summary(book, book["year"] >= YEARS[2]),
                 dev_prefix=dict(cutoff_ns=END, rows=int(ready.sum()),
                                 complete=int((ready & book["full"]).sum()),
                                 excluded_complete=int((score & ~ready & book["full"]).sum()),
                                 last_day_mature_ns=int(book["day_mature_ns"][ready][-1]),
                                 raw_tail_outside_issue_axis=int(len(t) - 1 - book["rows"][-1])),
                 tasks=list(TASKS), reasons=list(REASONS), source_manifest=p["source_spec"]["manifest"],
                 source_rows=len(t), rows=len(issue), ledger_bytes=sum(x.nbytes for x in book.values()))
    for x in book.values():
        x.setflags(write=False)
    return t, px, scale, book, audit


def measure(p, guard):
    _, _, _, book, audit = build(p, guard)
    item = a.save(p, FILE, book)
    back = a.load_named(item["arrays"], guard, KEYS)
    need(digest(book) == digest(back) and not guard["denied_attempts"]
         and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()}
         | {str(Path(p["output_root"]) / FILE)}
         and moves.h.current_live_boot() == p["expected_boot"], "HYBRID_READBACK")
    return dict(outputs={FILE: item}, audit=audit, decision=dict(status="TARGET_ONLY"),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                model_forwards=0, gradient_calls=0, optimizer_updates=0, training_authorized=False,
                selection=False, dev_scored=False, dev_fit=False, test_data_used=False,
                scaling_authorized=False, independent_confirmation=False, economic_edge_proven=False)
