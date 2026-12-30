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
