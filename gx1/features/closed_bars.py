"""M15, H1 and H4 bars that have closed, by the calculators and the clocks of the 256 fields, and what each M5 bar knew of them.

H4 bars open 02, 06, 10, 14, 18 and 22 UTC. A bar counts from the moment it has closed: an M5 bar sees the newest one whose end is
not later than its own end. Distances in it are therefore from the price when that larger bar closed, not from the price now.
"""

import numpy as np
import pandas as pd

from gx1.features import htf_features as htf

FIVE = pd.Timedelta("5min")


def closed(bars, timeframe):
    """Open, high, low, close, volume and Wilder ATR14 of every closed bar, by its opening time."""
    m5 = bars.set_index("time")[["open", "high", "low", "close", "volume"]].astype(float)
    m5.index = pd.DatetimeIndex(m5.index).as_unit("ns")
    labels = htf.multi_tf_bar_label(m5.index, timeframe).drop_duplicates()
    labels = labels[labels <= htf.multi_tf_last_closed_label(m5.index[-1], timeframe)]
    if len(labels) and m5.index[0] > labels[0]:
        labels = labels[1:]  # its beginning is missing
    out = htf.multi_tf_resample(m5, timeframe).agg(dict(open="first", high="max", low="min", close="last", volume="sum")).loc[labels]
    out["atr"] = htf._atr(out.high, out.low, out.close, 14)
    out.index.name = "time"
    return out


def newest(bars, chart, timeframe):
    """Place in `chart` of the newest bar that had closed when each M5 bar closed. -1 before the first."""
    ends = (pd.DatetimeIndex(bars.time) + FIVE).as_unit("ns").asi8
    done = (chart.index + htf.MULTI_TF_SHIFT[timeframe]).as_unit("ns").asi8
    return np.searchsorted(done, ends, side="right") - 1


def seen(values, at):
    """One value per M5 bar from one value per larger bar."""
    values = np.asarray(values, float)
    return np.where(at >= 0, values[np.maximum(at, 0)], np.nan)
