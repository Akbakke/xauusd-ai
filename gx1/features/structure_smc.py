"""Module 1: levels, market structure and liquidity sweeps on H1 and H4, and the days' and weeks' ranges.

The calculators are those of the 256 fields and are not changed. One thing is: where there is no level above or below, the distance is
empty. The calculator writes 0 there, which a model reads as «the price is at the level».
Three fields are events and really are 0 when nothing happened on that bar: the depth of a sweep up, of a sweep down, and the
displacement of a break of structure. Structure bias 0 means mixed, and it is empty until four turning points are known. The distance to
the mean price since the last sweep is 0 on the bar of the sweep itself, since the mean begins at its close.
"""

import numpy as np
import pandas as pd

from gx1.features import closed_bars, level_registry_v1, smc_v1

CHARTS = ("H1", "H4")
# As fitted for the 256 fields on June 2009 to 1 January 2013. Nothing is forecast before January 2013 or judged before 2016. How long a level counts, in bars.
LEVELS = {"H1": dict(recurrence_threshold_atr=0.21558904851116567, max_evidence_age_bars=964), "H4": dict(recurrence_threshold_atr=0.31731710039530436, max_evidence_age_bars=507)}
ABSENT = {"mtf_level_above_dist_atr": "mtf_level_above_touch_count", "mtf_level_below_dist_atr": "mtf_level_below_present"}  # 0 there means no level
LEVEL_FIELDS = ("mtf_level_above_dist_atr", "mtf_level_below_dist_atr", "mtf_level_round_number_dist_50_atr", "mtf_level_round_number_dist_100_atr")
SMC_FIELDS = ("mtf_smc_structure_bias", "mtf_smc_bos_displacement_atr", "mtf_smc_sweep_up_depth_atr", "mtf_smc_sweep_down_depth_atr")
SWEEP_FIELDS = ("smc_sweep_up_avwap_dist_atr", "smc_sweep_down_avwap_dist_atr")
FROM_61 = ("pdh", "pdl", "donch_h4", "donch_d1")
NAMES = tuple(f"{k}_{t.lower()}" for t in CHARTS for k in LEVEL_FIELDS + SMC_FIELDS + SWEEP_FIELDS) + FROM_61
EVENTS = tuple(f"{k}_{t.lower()}" for t in CHARTS for k in SMC_FIELDS[1:])  # 0 is «it did not happen on this bar»


def of_chart(chart, timeframe):
    """The ten fields on every closed bar of one timeframe."""
    matrix, names = level_registry_v1.compute_level_registry_mtf_block_v1(chart, tf=timeframe.lower(), **LEVELS[timeframe])
    level = pd.DataFrame(np.asarray(matrix, float), chart.index, names)
    for distance, there in ABSENT.items():
        level[distance] = level[distance].where(level[there] > 0)
    smc = smc_v1.compute_smc_mtf_primitives_v1(chart[["high", "low", "close", "atr"]])
    sweep = smc_v1.compute_smc_features(chart, include_v30_additions=True, include_sweep_anchored_activity=True)
    return pd.concat([level[list(LEVEL_FIELDS)], smc[list(SMC_FIELDS)], sweep[list(SWEEP_FIELDS)]], axis=1).astype(float)


def fields(bars, base):
    """`base` is the 61 fields of the same bars."""
    out = {}
    for t in CHARTS:
        chart = closed_bars.closed(bars, t)
        at, made = closed_bars.newest(bars, chart, t), of_chart(chart, t)
        out.update({f"{k}_{t.lower()}": closed_bars.seen(made[k], at) for k in made})
    return pd.DataFrame(out).assign(**{k: base[k].to_numpy() for k in FROM_61})[list(NAMES)].astype("float32")
