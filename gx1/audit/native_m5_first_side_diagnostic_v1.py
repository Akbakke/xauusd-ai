"""Frozen A vs first passage on canonical H288 paths. No I/O, fit or actions."""

import numpy as np
import pandas as pd

from gx1.contracts import native_m5_event_probability_v1 as event

hit, need = event.hit, event.need
LEADS = np.arange(1, len(event.HORIZONS) + 1, dtype=np.int16)


def _issue_atr(tape, issue, timeframe="M5"):
    """Use only TF bars available by issue, with the canonical Wilder period."""
    native = hit.source.native
    bars = tape.bars_by_timeframe[timeframe]
    need(
        bars.available_ns.dtype == np.int64
        and np.all(np.diff(bars.available_ns) > 0)
        and bars.ohlc.dtype == np.float64
        and bars.ohlc.shape == (len(bars.available_ns), 4),
        "PASSAGE_ATR_CLOCK",
    )
    at = np.searchsorted(bars.available_ns, issue, side="right") - 1
    scale = np.full(len(issue), np.nan)
    have = at >= 0
    if have.any():
        prefix = pd.DataFrame(
            bars.ohlc[: at[-1] + 1],
            columns=("open", "high", "low", "close"),
            copy=False,
        )
        atr = native.wilder_atr(
            prefix.high, prefix.low, prefix.close, native.EMA50_200_ATR_PERIOD
        )
        scale[have] = atr.to_numpy(np.float64)[at[have]]
    return scale


def competing_passage(tape, pack, cutoff, *, delay, unit_atr_tf=None):
    """First crossing after an exact close, using the original issue ATR.

    delay is 0 (canonical parity) or 1 (reanchor at +5 minutes). Original
    issue leads are one-based, with zero denoting no observed event/exposure.
    Outcome at H288 is -1 unknown, 0 no hit, 1 up, 2 down, 3 same-bar tie.
    Risk spans declared open steps strictly after delay through risk_end_lead
    inclusive. No future availability, anchor price or mask is an input.
    """
    issue, rows = pack["issue_ns"], pack["source_rows"]
    tick = hit.TICK_NS
    need(
        type(delay) is int
        and delay in (0, 1)
        and type(cutoff) is int
        and 0 < cutoff <= tape.cutoff_ns <= hit.TEST_START_NS
        and cutoff % tick == 0
        and issue.dtype == np.int64
        and issue.ndim == 1
        and len(issue) > 0
        and issue[0] > 0
        and np.all(np.diff(issue) > 0)
        and np.all(issue % tick == 0)
        and int(issue[-1]) + len(LEADS) * tick < cutoff
        and rows.dtype == np.int64
        and rows.shape == issue.shape
        and rows[0] >= 0
        and np.all(np.diff(rows) > 0),
        "PASSAGE_COHORT",
    )
    stop = np.searchsorted(tape.issue_ns, cutoff)
    clock = tape.issue_ns[:stop]
    prices = tape.ohlc[:stop]
    at = np.searchsorted(clock, issue)
    need(
        clock.dtype == np.int64
        and np.all(np.diff(clock) > 0)
        and np.all(clock % tick == 0)
        and np.all(at < len(clock))
        and np.array_equal(clock[at], issue)
        and np.array_equal(tape.source_row[at], rows)
        and prices.dtype == np.float64
        and prices.shape == (len(clock), 4),
        "PASSAGE_JOIN",
    )
    hit.source.native.require_weekly_m5_history(tape, issue, fold_upper_ns=cutoff)
    # Separate TRAIN support study. The historical law and parity route stay fixed.
    if unit_atr_tf is None:
        atr = _issue_atr(tape, issue)
        threshold = hit.THRESHOLD
    else:
        need(
            delay == 1 and unit_atr_tf in hit.source.native.TIMEFRAMES, "UNIT_ATR_SCOPE"
        )
        atr = _issue_atr(tape, issue, unit_atr_tf)
        threshold = 1.0
    # One small wall-clock axis per cohort, never a full issue x lead tape.
    grid = np.arange(issue[0], int(issue[-1]) + len(LEADS) * tick, tick, dtype=np.int64)
    closed = hit.source.scheduled_weekly_closure_mask(pd.to_datetime(grid, utc=True))
    future = np.searchsorted(clock, grid + tick)
    present = future < len(clock)
    present[present] &= clock[future[present]] == grid[present] + tick
    need(not (closed & present).any(), "PASSAGE_WEEKLY_CONFLICT")
    offset = (issue - grid[0]) // tick
    reference = np.full(len(issue), np.nan)
    known = present[offset] if delay else np.ones(len(issue), bool)
    reference[known] = prices[(at + delay)[known], 3]
    known &= np.isfinite(reference) & (reference > 0)
    active = np.flatnonzero(known & np.isfinite(atr) & (atr > 0))
    end = np.zeros(len(issue), np.int16)
    lead = np.zeros_like(end)
    outcome = np.full(len(issue), event.UNKNOWN, np.int8)
    marks = np.full((len(issue), 2, 2), np.nan)
    before = np.zeros((len(issue), 2))
    for j in range(delay, len(LEADS)):
        if not len(active):
            break
        slot = offset[active] + j
        observed = present[slot]
        # Closed slots cannot start an exposure. End a prefix on the first
        # unknown open slot, including the first bar after a missing anchor.
        end[active[closed[slot] & (end[active] > 0)]] = j + 1
        ids = active[observed]
        if len(ids):
            op, high, low, close = prices[future[slot[observed]]].T
            need(
                np.all(
                    (low > 0)
                    & (low <= np.minimum(op, close))
                    & (high >= np.maximum(op, close))
                    & np.isfinite(high)
                ),
                "PASSAGE_OHLC",
            )
            ref = reference[ids]
            move = np.column_stack((high - ref, ref - low))
            crossed = move / atr[ids, None] >= threshold
            upper = np.maximum(before[ids], move[:, ::-1])
            end[ids] = j + 1
            take, side = np.nonzero(crossed)
            if len(take):
                target = ids[take]
                lower = np.maximum(before[ids], np.column_stack((ref - op, op - ref)))
                marks[target, side, 0] = lower[take, side] / atr[target]
                marks[target, side, 1] = upper[take, side] / atr[target]
                lead[target] = j + 1
                outcome[target] = crossed[take, 0] + 2 * crossed[take, 1]
            before[ids] = upper
        active = active[(observed | closed[slot]) & (lead[active] == 0)]
    outcome[(lead == 0) & (end == len(LEADS))] = 0
    result = dict(
        event_lead=lead,
        risk_end_lead=end,
        outcome=outcome,
        risk_mark_atr=marks,
        anchor_known=known,
        atr_asof=atr,
    )
    for v in result.values():
        v.flags.writeable = False
    return result


def _outcomes(ledger):
    """Earliest exact crossing, with both sides observed until that bar."""
    when = ledger["event_lead"]
    end = ledger["risk_end_lead"].min(1)
    first = np.where(when > 0, when, len(LEADS) + 1).min(1)
    observed = (first[:, None] <= LEADS) & (first <= end)[:, None]
    up, down = (when == first[:, None]).T
    masks = {
        "up": observed & ~down[:, None],
        "down": observed & ~up[:, None],
        "neither": (first[:, None] > LEADS) & (end[:, None] >= LEADS),
        "same_bar": observed & (up & down)[:, None],
    }
    masks["unknown"] = ~(observed | masks["neither"])
    # The learning task only covers 48 horizons. Extend the observation, never the task.
    for j in range(len(hit.FIRST_SIDE_HORIZONS)):
        expected = hit.first_side_labels(ledger, j + 1)[:5]
        need(
            all(
                np.array_equal(v[:, j], w)
                for v, w in zip(masks.values(), expected, strict=True)
            ),
            "FIRST_SIDE_H48_PARITY",
        )
    return masks, first


def _block(ledger, state, a):
    masks, first = _outcomes(ledger)
    n = len(state)
    counts = {k: v.sum(0) for k, v in masks.items()}
    need((sum(counts.values()) == n).all(), "FIRST_SIDE_PARTITION")
    truth = masks["up"].astype(np.int8) - masks["down"]
    known = truth != 0
    late = known & (first[:, None] > 1)
    last = state[:, None] - 1  # 0/1/2 -> down/equal/up; 3 unavailable
    for prefix, use in (("", known), ("after_5m_", late)):
        common = use & (np.abs(last) == 1)
        for key, mask in {
            "identified": use,
            "A_correct": use & (a == truth),
            "A_zero": use & (a == 0),
            "LONG_correct": use & masks["up"],
            "common": common,
            "common_A_correct": common & (a == truth),
            "common_last_correct": common & (last == truth),
            "common_LONG_correct": common & masks["up"],
        }.items():
            counts[prefix + key] = mask.sum(0)
    # First winner's opposite excursion is mechanically below the threshold.
    # Also measure the forecast side even if it hits second or on a tied bar.
    for i, side in enumerate(("up", "down")):
        when = ledger["event_lead"][:, i, None]
        end = ledger["risk_end_lead"][:, i, None]
        mark = ledger["risk_mark_atr"][:, i, :]
        band = event.bounds(mark[:, 0], mark[:, 1], when[:, 0] > 0)
        selected = a == (1 if i == 0 else -1)
        reached = (when > 0) & (when <= LEADS)
        no = selected & ~reached & (end >= LEADS)
        use = selected & reached
        need(not (masks[side] & (band[:, None] != 0)).any(), "FIRST_SIDE_ADVERSE")
        for key, mask in {
            "A_hit": use,
            "A_no_hit": no,
            "A_unknown": selected & ~(use | no),
            **{
                "A_adverse_" + name: use & (band[:, None] == j)
                for j, name in enumerate(event.ADVERSE)
            },
        }.items():
            counts[key] = counts.get(key, 0) + mask.sum(0)
        for key, mask in (("first", masks[side]), ("A", use)):
            for j, bound in enumerate(("lower", "upper")):
                field = key + "_adverse_" + bound + "_sum_atr"
                counts[field] = counts.get(field, 0) + np.where(
                    mask, mark[:, j, None], 0.0
                ).sum(0)
    counts["A_unassigned"] = (a == 0).sum(0)
    need(
        (
            sum(counts[k] for k in ("A_hit", "A_no_hit", "A_unknown", "A_unassigned"))
            == n
        ).all()
        and np.array_equal(
            sum(counts["A_adverse_" + name] for name in event.ADVERSE), counts["A_hit"]
        ),
        "A_SIDE_PARTITION",
    )
    return counts


def measure(tape, pack, cutoff, a):
    """Caller authenticates the frozen A sign grid against original signal hashes."""
    issue, state = pack["issue_ns"], pack["current_sign"]
    need(
        a.shape == (len(issue), len(LEADS))
        and a.dtype == np.int8
        and ((a >= -1) & (a <= 1)).all()
        and state.shape == issue.shape
        and type(cutoff) is int
        and cutoff <= hit.TEST_START_NS
        and len(issue) > 0
        and issue[-1] < cutoff,
        "FIRST_SIDE_AXES",
    )
    clock = hit.declared_open_mask(issue, event.HORIZONS)
    at = np.searchsorted(tape.issue_ns, issue)
    need(
        (at < len(tape.issue_ns)).all() and np.array_equal(tape.issue_ns[at], issue),
        "FIRST_SIDE_JOIN",
    )
    before = np.maximum(at - 1, 0)
    adjacent = (at > 0) & (tape.issue_ns[before] + hit.TICK_NS == issue)
    last = np.where(adjacent, np.sign(tape.ohlc[at, 3] - tape.ohlc[before, 3]) + 1, 3)
    need(np.array_equal(last, state), "FIRST_SIDE_BASELINE")
    total = {}
    for start in range(0, len(issue), 2048):
        take = slice(start, start + 2048)
        rows = pack["source_rows"][take]
        facts = hit.source.gather_horizon_path(
            tape,
            issue[take],
            source_rows=rows,
            horizon_minutes=event.HORIZONS,
            fold_upper_ns=cutoff,
        )
        need(
            np.array_equal(facts["native_source_rows"], rows)
            and np.array_equal(
                facts["target_bps"].astype(np.float32),
                pack["target_bps"][take],
                equal_nan=True,
            ),
            "FIRST_SIDE_TARGET_REPLAY",
        )
        _, ledger = event.classify(facts, clock[take])
        for k, x in _block(ledger, state[take], a[take]).items():
            total[k] = total.get(k, 0) + x
        del facts, ledger
    return dict(
        rows=len(issue),
        threshold_issue_atr=hit.THRESHOLD,
        clock="canonical weekly, first unknown censors, exact earlier crossings persist",
        interpretation="Cumulative horizons. Common requires adjacent nonzero M5 sign. After 5m only counts identified first hits later than the first bar. Conditional diagnostics, never a tradable filter.",
        adverse="Sums of lower/upper ATR bounds. Divide first by identified, A by A_hit, including second and tied hits on that forecast side. Zero sign never chooses a side.",
        by_lead=[
            dict(minutes=m, **{k: v[j].item() for k, v in total.items()})
            for j, m in enumerate(event.HORIZONS)
        ],
    )
