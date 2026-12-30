"""Module 2: where the price stands between the last top and bottom, the shape of the last bars, and rejection at yesterday's high and low.

Two kinds of field are put together from the others:
channel    (up to the top - down to the bottom) / (both), on H1 and H4. 1 at the bottom, 0 in the middle, -1 at the top, beyond when the
           price has left the channel, at most 10 either way. Empty when the last bottom is not below the last top
rejection  share of the bar that is upper wick, times how near its high came to yesterday's high. The same with lower wick, low and
           yesterday's low. Near is exp(-distance in H1 ATR): 1 at the level, 0.37 one ATR away. The level and the ATR are those
           known when the bar opened, so a bar is never held up against a high it made itself
A bar whose high equals its low has no shape, so its shares are empty. The calculator writes 0 there.
"""

import numpy as np
import pandas as pd

from gx1.features import closed_bars, new_york, smc_v1
from gx1.features.entry_candle_primitives_v1 import build_entry_candle_primitive_layer

GEOMETRY = ("mtf_geometry_resistance_dist_atr", "mtf_geometry_support_dist_atr")  # H1 and H4
SHAPE = ("mtf_candle_raw_upper_wick_share", "mtf_candle_raw_lower_wick_share", "mtf_candle_raw_body_overlap_previous_local_geometry")  # M15 and H1
FROM_61 = ("body_h1", "clv_h1")
NAMES = (*(f"{k}_{t}" for t in ("h1", "h4") for k in GEOMETRY), *(f"{k}_{t}" for t in ("m15", "h1") for k in SHAPE), *FROM_61,
         *(f"channel_{t}" for t in ("h1", "h4")), *(f"rejection_{level}_{t}" for t in ("m15", "h1") for level in ("pdh", "pdl")))


def shapes(chart):
    """Wicks and overlap of every closed bar. Empty where the bar, or for the overlap both bars, never moved."""
    values, names = build_entry_candle_primitive_layer(chart[["open", "high", "low", "close"]].reset_index())
    made = pd.DataFrame(np.asarray(values, float), chart.index, [f"mtf_{n.replace('.', '_')}" for n in names])[list(SHAPE)]
    moved = chart.high > chart.low
    made[SHAPE[0]], made[SHAPE[1]] = made[SHAPE[0]].where(moved), made[SHAPE[1]].where(moved)
    made[SHAPE[2]] = made[SHAPE[2]].where(moved | moved.shift(fill_value=False))
    return made


def channel(up, down):
    wide = up + down
    return np.where(wide > 0, np.clip((up - down) / np.where(wide > 0, wide, 1), -10, 10), np.nan)


def fields(bars, base):
    """`base` is the 61 fields of the same bars."""
    chart = {t: closed_bars.closed(bars, t) for t in ("M15", "H1", "H4")}
    at = {t: closed_bars.newest(bars, c, t) for t, c in chart.items()}
    out, yesterday = {}, dict(zip(("pdh", "pdl"), new_york.yesterday(bars)))
    for t in ("H1", "H4"):
        made = smc_v1.compute_smc_mtf_primitives_v1(chart[t][["high", "low", "close", "atr"]])
        up, down = (closed_bars.seen(made[k], at[t]) for k in GEOMETRY)
        out.update({f"{GEOMETRY[0]}_{t.lower()}": up, f"{GEOMETRY[1]}_{t.lower()}": down, f"channel_{t.lower()}": channel(up, down)})
    hours, opens = (chart["H1"].index + pd.Timedelta("1h")).as_unit("ns").asi8, pd.DatetimeIndex(bars.time).as_unit("ns").asi8
    for t in ("M15", "H1"):
        made, start = shapes(chart[t]), chart[t].index.as_unit("ns").asi8
        begin = np.searchsorted(opens, start)  # the first M5 bar of each
        unit = closed_bars.seen(chart["H1"].atr, np.searchsorted(hours, start, side="right") - 1)
        out.update({f"{k}_{t.lower()}": closed_bars.seen(made[k], at[t]) for k in SHAPE})
        for level, tip, wick in (("pdh", "high", SHAPE[0]), ("pdl", "low", SHAPE[1])):
            near = np.exp(-np.abs(chart[t][tip].to_numpy() - yesterday[level][begin]) / unit)
            out[f"rejection_{level}_{t.lower()}"] = closed_bars.seen(made[wick].to_numpy() * near, at[t])
    return pd.DataFrame(out).assign(**{k: base[k].to_numpy() for k in FROM_61})[list(NAMES)].astype("float32")
