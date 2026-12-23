"""Rolling M5 paths from the observed issue close, with no future fields as inputs."""

import numpy as np
from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as hit

LEADS = tuple(range(5, 61, 5))
BAR = hit.TICK_NS
STATES = ("neither", "up_only", "down_only", "up_down", "down_up", "same_bar")


def specification():
    return hit.source._seal(
        dict(
            schema="native_m5_rolling_hour_v1",
            source=hit.source.contract(LEADS)["contract_sha256"],
            anchor="Same observed close and Wilder M5 ATR14 at each issue. High minus close and close minus low >= one ATR. Include bar ending +5.",
            minutes=list(LEADS),
            states=list(STATES),
            sides=list(hit.SIDE_ORDER),
            first="Leads 1..12, zero for a complete observed nonempty no-hit path, -1 for unknown timing. Missing expected open censors the exact prefix. Later observed hits prove occurrence only.",
            adverse="In ATR before each exact first touch. Lower bound includes all preceding bars and the touch bar open. Upper includes its full adverse extreme. No order guessed.",
            clock="Weekly scheduled closures skipped. No exposure when no open bars. Other missing bars never treated as closed.",
            legs="From the running low or high including issue close, one issue ATR either way. Earliest possible and first certain bar (zero if none). Mark each direction 1 proven, 0 excluded, -1 unresolved. Same state codes as anchored, last code means overlapping order bounds.",
            trading_authority=False,
            training_authority=False,
            TEST_authorized=False,
        )
    )


def targets(clock, prices, rows, atr, *, cutoff):
    """Inputs are the authenticated native tape and issue-only ATR. Keep every row."""
    need = hit._need
    need(
        clock.dtype == rows.dtype == np.int64
        and clock.ndim == rows.ndim == 1
        and len(rows)
        and np.all(np.diff(clock) > 0)
        and clock[0] > 0
        and not (clock % BAR).any()
        and prices.shape == (len(clock), 4)
        and prices.dtype == np.float64
        and np.all(np.diff(rows) > 0)
        and 0 <= rows[0] <= rows[-1] < len(clock)
        and atr.shape == rows.shape
        and atr.dtype == np.float64
        and np.isfinite(atr).all()
        and (atr > 0).all(),
        "ROLLING_INPUT",
    )
    issue = clock[rows]
    need(
        type(cutoff) is int and issue[-1] + 12 * BAR < cutoff <= hit.TEST_START_NS,
        "ROLLING_MATURITY",
    )
    opened = hit.declared_open_mask(issue, LEADS)
    grid = issue[:, None] + np.arange(1, 13) * BAR
    # Never gather a later price in place of a missing timestamp.
    at = np.searchsorted(clock, grid).clip(max=len(clock) - 1)
    seen = clock[at] == grid
    need(not (seen & ~opened).any(), "ROLLING_CLOSED_BAR")
    o, h, low, c = np.moveaxis(prices[np.where(seen, at, rows[:, None])], 2, 0)
    start = prices[rows, 3, None]
    need(
        np.isfinite(h).all()
        and (h >= np.maximum(o, c)).all()
        and (low <= np.minimum(o, c)).all()
        and (low > 0).all()
        and np.isfinite(start).all()
        and (start > 0).all(),
        "ROLLING_OHLC",
    )
    missing = opened & ~seen
    prefix = ~np.maximum.accumulate(missing, axis=1)
    complete = opened.any(1) & prefix[:, -1]
    first = np.full((len(rows), 2), -1, np.int8)
    observed = np.zeros_like(first)
    adverse = np.full((len(rows), 2, 2), np.nan)
    for side, (move, against, at_open) in enumerate(
        ((h - start, start - low, start - o), (start - low, h - start, o - start))
    ):
        touch = seen & (move >= atr[:, None])
        observed[:, side] = np.where(touch.any(1), touch.argmax(1) + 1, 0)
        exact = (touch & prefix).any(1)
        first[:, side] = np.where(exact, observed[:, side], np.where(complete, 0, -1))
        i = np.flatnonzero(exact)
        j = first[i, side] - 1
        prior = np.maximum.accumulate(
            np.where(seen, np.maximum(0.0, against), 0.0), axis=1
        )
        before = np.where(j > 0, prior[i, j - 1], 0.0)
        adverse[i, side, 0] = np.maximum(before, at_open[i, j]) / atr[i]
        adverse[i, side, 1] = prior[i, j] / atr[i]
    u, d = first.T
    state = np.select(
        [(u < 0) | (d < 0), (u == 0) & (d == 0), d == 0, u == 0, u < d, d < u],
        [-1, 0, 1, 2, 3, 4],
        default=5,
    ).astype(np.int8)
    # For a move up, a past low or this open precedes the high, and this low
    # precedes the close. Reversing the high/low order can add a possible move.
    legs = np.zeros((len(rows), 2, 2), np.int8)
    for side, sign in enumerate((1, -1)):
        top, bottom = (h, low) if sign == 1 else (-low, -h)
        anchor = sign * start
        floor = np.minimum.accumulate(
            np.where(seen, np.minimum(anchor, bottom), anchor), axis=1
        )
        before = np.column_stack((anchor, floor[:, :-1]))
        certain = np.maximum(top - np.minimum(before, sign * o), sign * c - bottom)
        for k, event in enumerate(
            (
                missing | (seen & (top - floor >= atr[:, None])),
                seen & (certain >= atr[:, None]),
            )
        ):
            legs[:, side, k] = np.where(event.any(1), event.argmax(1) + 1, 0)
    early, late = legs.transpose(2, 0, 1)
    leg = np.where(
        late > 0, 1, np.where((early == 0) & complete[:, None], 0, -1)
    ).astype(np.int8)
    order = np.select(
        [
            (leg < 0).any(1),
            leg.sum(1) == 0,
            leg[:, 1] == 0,
            leg[:, 0] == 0,
            late[:, 0] < early[:, 1],
            late[:, 1] < early[:, 0],
        ],
        [-1, 0, 1, 2, 3, 4],
        default=5,
    ).astype(np.int8)
    return dict(
        legs=legs,
        leg=leg,
        order=order,
        opened=opened,
        seen=seen,
        first=first,
        observed=observed,
        adverse=adverse,
        state=state,
    )
