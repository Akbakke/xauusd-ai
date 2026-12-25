"""Causal price history for controlled extensions of the frozen GX1 M5 ledger."""

import numpy as np

from gx1.audit import native_m5_hybrid_experiment_v1 as ex

data, enc, need = ex.data, ex.enc, ex.need
FILE = "FOUNDATION.npz"
L = 192
KEYS = ("time", "channels", "closed", "rows")


def _closed(t, px, clock, tf):
    # Label each observed candle by the end of its bin. Never forward-fill a price gap.
    period = int(data.native.MULTI_TF_SHIFT[tf].value)
    anchor = int(data.native.MULTI_TF_RESAMPLE_ORIGIN_OFFSET[tf].value)
    bins = (t - data.BAR - anchor) // period * period + anchor + period
    first = np.r_[0, 1 + np.flatnonzero(np.diff(bins))]
    last = np.r_[first[1:] - 1, len(t) - 1]
    end = bins[first]
    candles = np.column_stack(
        [
            px[first, 0],
            np.maximum.reduceat(px[:, 1], first),
            np.minimum.reduceat(px[:, 2], first),
            px[last, 3],
        ]
    )
    ix = np.searchsorted(end, clock, side="right") - 1
    need(
        (ix > 0).all()
        and np.max(end[ix] - clock) <= 0
        and np.all(t[last[ix]] <= end[ix]),
        "FAIR_CLOSED",
    )
    values = enc.channels(end, candles)[ix]
    elapsed = (end[ix] - end[ix - 1]) / period
    values[:, 7] = np.log(elapsed)
    values[:, 8] = elapsed == 1
    age = np.log1p((clock - end[ix]) / period).astype(np.float32)
    return end[ix], values, age


def build(t, px, rows):
    need(
        rows.dtype == t.dtype == np.int64
        and (np.diff(rows) == 1).all()
        and rows[0] > L
        and rows[-1] < len(t)
        and (np.diff(t) > 0).all(),
        "FAIR_HISTORY",
    )
    end = rows[-1] + 1
    t = t[:end]
    px = px[:end]
    clock = t[rows[0] - L :]
    x = enc.channels(clock, px[rows[0] - L :])
    # The first row is used solely to compute the first return.
    closed = [clock]
    blocks = [x]
    for tf in data.native.TIMEFRAMES[1:]:
        close, value, age = _closed(t, px, clock, tf)
        closed.append(close)
        blocks.extend([value, age[:, None]])
    values = np.column_stack(blocks)
    need(
        values.shape == (len(rows) + L, 54) and np.isfinite(values[1:]).all(),
        "FAIR_CHANNELS",
    )
    # Store only usable inputs, so no placeholder can enter the fit.
    return dict(
        rows=rows.copy(),
        time=clock[1:].copy(),
        channels=values[1:].copy(),
        closed=np.column_stack(closed)[1:].copy(),
    )


def replay(frozen, book):
    ns, x = ex.prices(book)
    need(
        np.array_equal(frozen["rows"], book["rows"])
        and np.array_equal(frozen["time"][L - 1 :], book["issue"])
        and np.array_equal(frozen["time"][L - 96 :], ns[1:])
        and np.array_equal(frozen["channels"][L - 96 :, :10], x[1:])
        and np.array_equal(frozen["closed"][L - 1 :], book["tf_closed_ns"])
        and (frozen["closed"] <= frozen["time"][:, None]).all()
        and np.isfinite(frozen["channels"]).all(),
        "FAIR_TAPE_REPLAY",
    )


def publish(p, guard, t, px, book):
    rows = book["rows"]
    need(
        np.array_equal(px[rows], book["ohlc"])
        and np.array_equal(t[rows], book["issue"]),
        "FAIR_OHLC",
    )
    tape = build(t, px, rows)
    replay(tape, book)
    item = ex.a.save(p, FILE, tape)
    back = ex.a.load_named(item["arrays"], guard, KEYS)
    need(enc.digest(back) == enc.digest(tape), "FAIR_RELOAD")
    return {FILE: item}


def features(tape, mtf):
    # Retain one unused leading index for the encoder's explicit predecessor check.
    x = tape["channels"][:, : 54 if mtf else 10]
    return np.vstack((np.full_like(x[:1], np.nan), x))
