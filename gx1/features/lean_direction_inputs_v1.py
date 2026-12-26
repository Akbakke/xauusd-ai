"""Lean per-timeframe inputs for new direction models, read from the stored 256-field rows.

The stored rows and their profile stay as they are, since frozen T0/T1 evidence is bound to them. New
models should read `lean(tf, rows)` instead. Two changes, decided 26.12.2026:

1. 200 of 1,280 field x timeframe columns are left out. Each is constant or can be rebuilt from a column
   that stays (event = age 0, flag = strength above 0, near-duplicate). All 75 ctx_cont and 224 of the 261
   signal columns are copies of these rows, so only `SIGNAL_EXTRA` is read from the signal lane.
2. A missing level, line or pending retest was stored as distance 0 and age 0, which also means "price is
   on it right now". Distances and ages of such slots become nearness 1 / (1 + log(1 + x)): 1 is on it,
   smaller is farther or older, and 0 is reserved for "does not exist". Position in a channel becomes
   -1 to 1 with 0 when there is no channel.
"""

from functools import lru_cache

import numpy as np

from gx1.features import entry_specialist_feature_groups_v1 as groups

TIMEFRAMES = ("M5", "M15", "H1", "H4", "D1")
SIDES = ("above", "below")
ALL = (
    *(f"{pair}_cross_{way}" for pair in ("ema20_50", "ema50_200", "price_x_ema20", "price_x_ema50", "price_x_ema200")
      for way in ("up", "down")),
    *(f"{kind}_divergence_event" for kind in ("bear", "bull", "hidden_bear", "hidden_bull")),
    "smc_choch", "mtf_smc_bos_up", "mtf_smc_bos_down",
    *(f"mtf_smc_sweep_{way}_{what}" for way in ("up", "down") for what in ("event", "state")),
    "mtf_smc_sweep_event_age_bars", "mtf_smc_sweep_last_event_side", "mtf_geometry_range_mid_dist_atr",
    "swing_high_break_event", "swing_low_break_event", "swing_high_level_intact", "swing_low_level_intact",
    "mtf_level_above2_present", "mtf_level_below2_present", "mtf_level_below_present", "geomchan_active",
    "mtf_candle_raw_lower_wick_share", "mtf_candle_raw_range_contains_previous_flag",
    "mtf_candle_raw_range_contained_by_previous_flag", "close_distance_below_high_range_fraction",
    "mid_ema200_dist_atr",
)
COVERS = "mtf_candle_raw_bull_body_covers_previous_bear_body_event"
REMOVED = {
    "M5": ALL,
    "M15": (*ALL, COVERS, "close_range_observed"),
    "H1": (*ALL, COVERS, "ema5_20_spread_atr", "close_range_observed"),
    "H4": (*ALL, COVERS, "ema5_20_spread_atr"),
    "D1": (*ALL, COVERS, "ema5_20_spread_atr", "dist_to_R2_atr", "dist_to_S2_atr", "close_return_5_bps",
           "smc_sweep_up_avwap_anchor_close_dist_atr", "smc_sweep_down_avwap_anchor_close_dist_atr",
           "session_change_flag"),
}
LINES = tuple(f"geomline_{s}_{k}" for s in SIDES for k in ("dist_atr", "age_bars", "last_touch_age_bars"))
# Field to make "near", and the stored field that is above zero exactly when the slot exists.
SLOTS = {
    **{f"mtf_level_{s}_{k}": f"mtf_level_{s}_touch_count" for s in SIDES
       for k in ("dist_atr", "recurrence_dist_atr", "age_bars", "bars_since_touch")},
    **{f"mtf_level_{s}2_dist_atr": f"mtf_level_{s}2_present" for s in SIDES},
    **{f"mtf_level_{s}_pending_retest_{k}": f"mtf_level_{s}_pending_retest_age_bars" for s in SIDES
       for k in ("dist_atr", "age_bars")},
    **{k: k.split("_")[0] + "_" + k.split("_")[1] + "_active_count" for k in LINES},
    "geomchan_width_atr": "geomchan_active",
}
CLOCKS = tuple(f"ctx_cont.{k}" for k in ("minutes_since_session_open", "hour_sin", "hour_cos", "dow_sin"))


def need(ok, reason):
    if not ok:
        raise ValueError("LEAN_INPUTS_" + reason)


def nearness(value, exists):
    value = np.asarray(value, float)
    need((value[exists] >= 0).all(), "NEGATIVE_DISTANCE")
    return np.where(exists, 1 / (1 + np.log1p(np.where(exists, value, 0.0))), 0.0)


@lru_cache(maxsize=1)
def stored_names():
    names = groups.compile_technical_only_entry_execution_profile()["physical_field_names"]
    mtf, signal = tuple(names["mtf"]), tuple(names["signal"])
    for tf in TIMEFRAMES:
        need(len(set(REMOVED[tf])) == len(REMOVED[tf]) and set(REMOVED[tf]) <= set(mtf), "UNKNOWN_FIELD_" + tf)
    need(set(SLOTS) | set(SLOTS.values()) <= set(mtf), "UNKNOWN_SLOT")
    return mtf, signal


def names(tf):
    need(tf in TIMEFRAMES, "TIMEFRAME")
    gone = set(REMOVED[tf])
    return tuple(k for k in stored_names()[0] if k not in gone)


def signal_extra_names():
    """The 96-bar trendlines and the clock. The rest of the signal lane repeats the timeframe rows."""
    lines = tuple(k for k in stored_names()[1] if k.startswith(("chart.geomline_", "chart.geomchan_")))
    return tuple(k for k in lines if k != "chart.geomchan_active") + CLOCKS


def _encode(rows, stored, wanted, prefix=""):
    rows = np.asarray(rows)
    need(rows.ndim == 2 and rows.shape[1] == len(stored), "WIDTH")
    at = {k: i for i, k in enumerate(stored)}
    out = rows[:, [at[k] for k in wanted]].astype(np.float32)
    for j, k in enumerate(wanted):
        short = k.removeprefix(prefix)
        if short in SLOTS and prefix + SLOTS[short] in at:
            exists = rows[:, at[prefix + SLOTS[short]]] > 0
            out[:, j] = nearness(rows[:, at[k]], exists)
        elif short == "geomchan_pos_0_1":
            exists = rows[:, at[prefix + "geomchan_active"]] > 0
            out[:, j] = np.where(exists, 2 * rows[:, at[k]] - 1, 0.0)
    return out


def lean(tf, rows):
    """Stored rows of one timeframe (n, 256) to float32 (n, len(names(tf)))."""
    return _encode(rows, stored_names()[0], names(tf))


def signal_extra(rows):
    """Stored signal rows (n, 261) to the columns no timeframe row holds."""
    return _encode(rows, stored_names()[1], signal_extra_names(), "chart.")
