"""Audit clock and support of a closed H1 scale for the rolling M5 hour."""

import sys
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.features import htf_features as htf
from gx1.audit import native_m5_post_hit_fresh_bridge_v1 as prev
from gx1.audit import native_m5_post_hit_fresh_scale_metrics_v1 as metrics

h, ref, read, need, diag, boot = prev.h, prev.ref, prev.read, prev.need, prev.diag, prev.boot
hour, pool, a, score = prev.hour, prev.pool, prev.a, prev.score
NAME = "M5_FIRST_PASSAGE_POST_HIT_FRESH_SCALE_20261223_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="3490c3dfef10c8e952c1080f9ec46538f42946267ba06da5d18b4bcc8ed48343",
)
verdict = metrics.verdict


def protocol():
    return dict(
        metrics.protocol(),
        scope="FRESH_SCALE 001. Compare M5 and last closed H1 Wilder ATR14 on the same 2022-24 TRAIN issues at every M5 close. No threshold search, forecast selection, model calls or updates.",
        baseline=prev.protocol()["target"],
        scale="Rebuild H1 on native M5 opening times. Add its declared one-hour shift and take the last close at or before issue. Require exact stored float32 ATR basis points for both lanes. Use absolute float64 ATR for paths.",
        paths="At each scale hold the issue ATR fixed for 12 M5 bars. Local FLAT requires a complete range including issue close strictly below 0.5 ATR. Retain both 1 ATR touches, running legs, ties and partial observations. A preceding 15-minute move uses the same scale as of its start.",
        estimate="Single CPU pass over 19 inputs. FRESH_BRIDGE took 7.8 s. Add H1 aggregation and a second set of targets on the same tape.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    parent = pool.scored.check.closed(policy, prev.NAME, PARENT)
    pl, out = read(parent["plan"]), read(parent["result"])
    claim = read(parent["claim"], prev.ROOT / "CLAIM.json")
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and not program["launch_authority"]
        and not program["decade"]["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"]
        and work["latest_terminal"] == PARENT,
        "SCALE_SCOPE",
    )
    need(
        parent["result"]
        == goal["evidence"]["post_hit_fresh_bridge"]["result"]
        == program["decade"]["fresh_bridge_evidence"]
        and parent["claim"] == out["claim"] == read(PARENT)["claim"]
        and parent["plan"] == claim["plan"] == out["plan"]
        and parent["source_archive"] == claim["source_archive"]
        and claim["remaining_invocations"] == 0
        and not claim["TEST_authorized"]
        and out["source_unchanged"]
        and prev.check_result(out, pl)
        and out["decision"]["status"] == "FAIL"
        and out["paths"]["pooled"]["local_flat"] == 1
        and len(pl["inputs"]) == 19
        and pl["maximum_invocations"] == 1
        and not any(
            pl[k]
            for k in (
                "training_authorized",
                "selection",
                "dev_scored",
                "TEST_authorized",
                "optimizer_updates",
                "model_forwards",
                "output_names",
            )
        ),
        "SCALE_PARENT",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=prev.NAME)
    return dict(
        pl,
        name=NAME,
        output_root=str(ROOT),
        source_commit=head,
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        expected_boot=read(q["host_observation"])["boot"],
        protocol=protocol(),
        evidence=[q["host_observation"], parent["claim"], parent["source_archive"], *pl["evidence"]],
    )


def h1_scale(t, prices):
    """The source clock is close time. The native resampler takes opening times."""
    import pandas as pd

    bar, shift = int(htf.MULTI_TF_SHIFT["M5"].value), int(htf.MULTI_TF_SHIFT["H1"].value)
    need(
        bar == hour.task.BAR
        and shift == 12 * bar
        and t.dtype == np.int64
        and t.ndim == 1
        and len(t)
        and not (t % bar).any()
        and (np.diff(t) > 0).all()
        and prices.shape == (len(t), 4),
        "SCALE_CLOCK",
    )
    frame = pd.DataFrame(
        prices, index=pd.to_datetime(t - bar, unit="ns", utc=True), columns=["open", "high", "low", "close"]
    )
    bars = htf._resample_ohlc_for_model_native_scalars(frame, "H1")
    # Match the feature owner's edge rule: exclude an initial cut bin and the open final bin.
    starts = bars.index.as_unit("ns").asi8
    bars = bars[(starts >= t[0] - bar) & (starts + shift <= t[-1])]
    stops = bars.index.as_unit("ns").asi8 + shift
    values = htf.wilder_atr(bars.high, bars.low, bars.close, 14).to_numpy()
    tail = np.searchsorted(stops, t, side="right") - 1
    known = tail >= 0
    closed = np.full_like(t, -1)
    atr, close = np.full(len(t), np.nan), np.full(len(t), np.nan)
    closed[known] = stops[tail[known]]
    atr[known] = values[tail[known]]
    close[known] = bars.close.to_numpy()[tail[known]]
    return atr, closed, close


def checked_h1(t, prices):
    """Check native H1 against UTC groups built directly from the M5 openings."""
    atr, closed, close = h1_scale(t, prices)
    span = 12 * hour.task.BAR
    starts = t - hour.task.BAR
    ends = (starts // span + 1) * span
    left = np.r_[0, np.flatnonzero(np.diff(ends)) + 1]
    right = np.r_[left[1:], len(t)] - 1
    stops = ends[left]
    keep = (stops - span >= starts[0]) & (stops <= t[-1])
    stops = stops[keep]
    prices = np.asarray(prices, dtype=np.float64)
    high = np.maximum.reduceat(prices[:, 1], left)[keep]
    low = np.minimum.reduceat(prices[:, 2], left)[keep]
    last = prices[right[keep], 3]

    # Each H1 becomes visible at the first observed M5 close at or after its end.
    visible = np.searchsorted(t, stops, side="left")
    index = np.repeat(np.arange(len(stops) + 1), np.diff(np.r_[0, visible, len(t)]))
    need(
        np.array_equal(closed, np.r_[-1, stops][index])
        and np.array_equal(close, np.r_[np.nan, last][index], equal_nan=True),
        "SCALE_H1_CLOCK",
    )
    tr = high - low
    tr[1:] = np.maximum(high[1:], last[:-1]) - np.minimum(low[1:], last[:-1])
    expected = np.full(len(stops), np.nan)
    if len(tr) >= 14:
        expected[13] = tr[:14].mean()
        for i in range(14, len(tr)):
            expected[i] = (13 * expected[i - 1] + tr[i]) / 14
    need(np.array_equal(atr, np.r_[np.nan, expected][index], equal_nan=True), "SCALE_H1_ATR")
    return atr, closed, close


def verify_context(t, prices, rows, m5, scale, context):
    atr, closed, close = scale
    end = closed[rows]
    age = t[rows] - end
    need(
        context.shape == (len(rows), 5, 3)
        and context.dtype == np.float32
        and len(rows)
        and (end > 0).all()
        and not (end % hour.moves.HOUR).any()
        and (age >= 0).all()
        and (np.diff(end) >= 0).all(),
        "SCALE_ASOF",
    )
    for lane, values, closes in ((0, m5, prices[:, 3]), (2, atr, close)):
        bps = (values[rows] / closes[rows] * 1e4).astype(np.float32)
        need(
            np.isfinite(bps).all() and (bps > 0).all() and np.array_equal(bps, context[:, lane, 2]),
            "SCALE_ATR:" + str(lane),
        )
    return dict(
        rows=len(rows),
        same_close=int((age == 0).sum()),
        max_age_ns=int(age.max()),
        unique_bars=int(np.count_nonzero(np.diff(end))) + 1,
    )


def outcomes(t, prices, rows, atr, side, cutoff):
    z = hour.task.targets(t, prices, rows, atr[rows], cutoff=cutoff)
    labels, report = prev.bridge(t, prices, rows, atr, side, z, cutoff=cutoff)
    full = z["seen"].all(1)
    i = rows[full]
    # Per-issue local range for support by UTC week. Keep unknowns out of both classes.
    bars = i[:, None] + np.arange(1, 13)
    quiet = np.zeros(len(rows), bool)
    high = np.maximum(prices[i, 3], prices[bars, 1].max(1))
    low = np.minimum(prices[i, 3], prices[bars, 2].min(1))
    quiet[full] = (high - low) < 0.5 * atr[i]
    need(int(quiet.sum()) == report["local_flat"], "SCALE_RANGE")
    labels.update(
        state=np.where(full, z["state"], -1),
        quiet=quiet,
        past=score.rolling.previous_move(t[rows], rows, prices, atr),
    )
    return labels, report, score.w.digest(z)


def check_result(out, p):
    pages, months, paths = out["pages"], out["months"], out["paths"]
    years = pool.WINDOWS[:-1]
    need(
        p["protocol"] == protocol()
        and p["years"] == list(score.YEARS)
        and out["target_sha256"] == p["frozen_targets"]
        and set(out["h1_target_sha256"]) == set(out["context"]) == set(years)
        and all(out["context"][y]["rows"] == p["axes"][y]["rows"] for y in years)
        and set(pages) == set(paths) == set(pool.WINDOWS)
        and len(months) == 36
        and paths["pooled"] == prev.total([paths[y] for y in years])
        and all(
            pages["pooled"][scale][panel][k] == sum(v[scale][panel][k] for v in months.values())
            for scale in metrics.SCALES
            for panel in metrics.PANELS
            for k in ("n", "positive", "pairs")
        )
        and out["decision"] == verdict(pages)
        and not any(out[k] for k in prev.FLAGS),
        "SCALE_RESULT",
    )
    for y in pool.WINDOWS:
        for scale in metrics.SCALES:
            r, support = paths[y][scale], pages[y][scale]["support"]
            need(
                support["quiet"]["up"] == r["local_flat"]
                and support["quiet"]["down"] == r["local_active"]
                and support["neither"]["up"] == r["states"]["neither"]
                and all(
                    support[k]["up"] == r["occurrence"][k]
                    and support["after_" + k]["up"] == r["after"][k]["opposite"]
                    for k in ("up", "down")
                ),
                "SCALE_SUPPORT:" + y + "_" + scale,
            )
    return True


def measure(p, guard):
    previous = read(p["parent_result"])
    t, prices, m5 = hour.moves.size_source(p, guard)
    scale = h1_scale(t, prices)
    arrays, targets, paths, context, hashes, h1_hashes = {}, {}, {}, {}, {}, {}
    for key, entry in p["folds"].items():
        d = arrays[key] = a.load_named(p["inputs"][entry["file"]], guard, score.pair.KEYS)
        rows, issue = d["rows"], d["issue"]
        need(
            hour.moves.decade.year_axis(key, rows, issue) == entry["axis"] == p["axes"][key]
            and np.array_equal(t[rows], issue)
            and pool.scored.tables(d, int(key)) == read(entry["result"])["table"],
            "SCALE_ROWS:" + key,
        )
        context[key] = verify_context(t, prices, rows, m5, scale, d["context"])
        _, stop, _ = a.base.year_bounds(int(key))
        values = targets[key] = {}
        report = paths[key] = {}
        values["m5"], report["m5"], hashes[key] = outcomes(t, prices, rows, m5, d["side"], stop)
        need(
            hashes[key] == p["frozen_targets"][key] and report["m5"] == previous["paths"][key],
            "SCALE_CONTROL:" + key,
        )
        values["h1"], report["h1"], h1_hashes[key] = outcomes(t, prices, rows, scale[0], d["side"], stop)
        need(
            all(report["h1"][k] == report["m5"][k] for k in ("a", "b", "rows", "incomplete"))
            and np.array_equal(values["m5"]["state"] < 0, values["h1"]["state"] < 0),
            "SCALE_SAME_ISSUES:" + key,
        )
    paths["pooled"] = prev.total(list(paths.values()))
    need(paths["pooled"]["m5"] == previous["paths"]["pooled"], "SCALE_POOLED")
    out = dict(
        metrics.evaluate(arrays, targets, previous),
        paths=paths,
        context=context,
        target_sha256=hashes,
        h1_target_sha256=h1_hashes,
        **{k: previous[k] for k in prev.FLAGS},
    )
    need(
        check_result(out, p)
        and not guard["denied_attempts"]
        and guard["physical_payload_opens"] == {v["path"]: 2 for v in p["inputs"].values()}
        and p["expected_boot"] == h.current_live_boot(),
        "SCALE_COMPLETE",
    )
    return out


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "SCALE_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "SCALE_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
