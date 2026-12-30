"""The locked list: which fields each of the four models may see. Every other calculator stays in the code and is not connected.

A field is connected when it is asked for and its values look alike in 2015-2017 and 2022-2024: the largest gap between the two shares
of bars below any value (Kolmogorov-Smirnov) is at most 0.12. That limit was set before the new fields were measured. It says nothing
about 2025 and 2026, when gold rose fast. No field was chosen on those years, since they also judge the models.
"""

import pandas as pd

from gx1.features import price_action, regime_macro, structure_smc, trend_anchor

MODULES = {"structure_smc": structure_smc, "price_action": price_action, "trend_anchor": trend_anchor, "regime_macro": regime_macro}
MOST_DRIFT = 0.12
# Asked for and calculated, but not given to a model
HELD_BACK = {f"mtf_level_round_number_dist_{n}_atr_{t}": "the grid is in dollars and ATR grows with the price, so the same distance means something else in 2016 and 2024" for n in (50, 100) for t in ("h1", "h4")}
CONNECTED = {name: tuple(k for k in m.NAMES if k not in HELD_BACK) for name, m in MODULES.items()}

# What each field is when gold stands upside down: the field on the other side, minus itself, from the other end, or the same
SWAPPED = {"mtf_level_above": "mtf_level_below", "mtf_smc_sweep_up_depth": "mtf_smc_sweep_down_depth", "mtf_geometry_resistance": "mtf_geometry_support", "mtf_candle_raw_upper_wick": "mtf_candle_raw_lower_wick", "rejection_pdh": "rejection_pdl"}
SWAPPED_AND_MINUS = {"smc_sweep_up_avwap": "smc_sweep_down_avwap", "pdh": "pdl"}
MINUS = ("mtf_level_round_number", "mtf_smc_structure_bias", "mtf_smc_bos_displacement", "body_h1", "channel_", "ema", "ret", "note_")
OTHER_END = ("donch_", "clv_")
SAME = ("mtf_candle_raw_body_overlap", "v12_", "v276_", "bb_width_", "atr_z_", "ny_", "session_", "hour_", "dow_", "volz_", "news_")


def mirror(name):
    """(field, factor, constant) that give `name` on an upside-down market. Lower rates lift gold, so the notes turn with it."""
    for pairs, factor in ((SWAPPED, 1), (SWAPPED_AND_MINUS, -1)):
        for one, two in (*pairs.items(), *((b, a) for a, b in pairs.items())):
            if name.startswith(one):
                return two + name[len(one):], factor, 0
    for begins, factor, constant in ((MINUS, -1, 0), (OTHER_END, -1, 1), (SAME, 1, 0)):
        if name.startswith(begins):
            return name, factor, constant
    raise KeyError(f"NO_MIRROR {name}")


def turned(x):
    """The same moments with the market upside down, for the {module: frame} from `fields` or `everything`."""
    def one(frame):
        return pd.DataFrame({k: factor * frame[of] + constant for k, (of, factor, constant) in ((k, mirror(k)) for k in frame)}).astype("float32")

    return {name: one(frame) for name, frame in x.items()}


def everything(bars, base=None):
    """All fields of the four modules, held back or not, as {module: frame}."""
    if base is None:
        from gx1.gbdt import data

        base = data.fields(bars)
    return {name: m.fields(bars, base) for name, m in MODULES.items()}


def fields(bars, base=None):
    """What the four models get, as {module: frame}. No field is in two modules."""
    return {name: x[list(CONNECTED[name])] for name, x in everything(bars, base).items()}


def drift(x, year, early=(2015, 2017), late=(2022, 2024)):
    """Kolmogorov-Smirnov between the two spans of years, one number per field. Empty values are left out."""
    from scipy.stats import ks_2samp

    a, b = ((year >= p[0]) & (year <= p[1]) for p in (early, late))
    return pd.Series({k: ks_2samp(x[k][a].dropna(), x[k][b].dropna()).statistic for k in x.columns})
