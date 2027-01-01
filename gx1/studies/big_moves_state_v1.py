"""What the market looked like at the close of each M5 bar: the fields, the contexts without a side and the signs that point up or down.

Everything here is known when the bar closes, except numbers that are the same in all years: the limits of the fifths, and the two constants in structure_smc that say when a
level counts. Nothing here looks at what came after. The measuring is in gx1.studies.big_moves_v1.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

from gx1.data import outside
from gx1.features import closed_bars, connected, new_york
from gx1.gbdt import data
from gx1.setups import leads
from gx1.studies import rule_miner_v1 as miner
from gx1.studies import us10y_lead_v1 as lead

NEAR, SAME, LEAST_BREAK, RECENT = 0.25, 0.05, 0.25, 6  # H1 ATR, and bars. Levels closer than SAME are one price
H4_RANGE, D1_RANGE = 20 * 48, 20 * 276  # bars, as donch_h4 and donch_d1
WITH_TWO = ("VOLZ_HIGH", "EMA_CLUSTER_LOW", "BB_WIDTH_LOW", "LEVELS_2_OR_MORE")
FIFTHS = {"ATR_Z": "atr_z_h1", "BB_WIDTH": "bb_width_atr_h1", "RANGE_1H": "range_1h", "RANGE_3H": "range_3h", "M5_BARS_1H": "m5_bars_1h", "M15_BARS_3H": "m15_bars_3h", "ATR_LEVEL": "atr_level",
          "V12_276": "v12_276", "V276_5520": "v276_5520", "EMA_CLUSTER": "ema_cluster", "VOLZ": "volz_tod", "NOTE_LINK": "note_link"}
ZONES = {"CLUSTER": "EMA_CLUSTER_LOW", "NARROW_BB": "BB_WIDTH_LOW", "QUIET_3H": "RANGE_3H_LOW", "LEVELS": "LEVELS_2_OR_MORE"}
SIGNED = ("note_5m", "note_15m", "gold_15m")  # turn with the market. The other own fields do not
OWN = ("range_1h", "range_3h", "m5_bars_1h", "m15_bars_3h", "atr_level", "ema_cluster", "levels_near", "note_link", *SIGNED)
AT = ("YESTERDAY", "RANGE_H4", "RANGE_D1", "LEVEL_H1", "LEVEL_H4", "ROUND_50")  # families that are counted in levels_near
DAYS = ("MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY")
PARTS = ("ASIA", "ASIA_TO_LONDON", "LONDON", "LONDON_TO_NEW_YORK", "NEW_YORK_MORNING", "NEW_YORK_AFTERNOON")
MARKS = ("COMEX_OPENS", "SHARES_OPEN", "LONDON_FIX_AM", "LONDON_FIX_PM")
HOURS = tuple(f"HOUR_{h:02}" for h in range(24) if h != 17)  # the market rests from 17:00 to 18:00


class State(NamedTuple):
    fields: pd.DataFrame  # the 63 columns of the washed list, the two RSI, and OWN
    time: dict  # name -> true or false per bar
    context: dict
    sides: dict  # name -> +1 up, -1 down, 0 silent
    cuts: dict  # where the lowest and highest fifth begin
    with_two: tuple = WITH_TWO  # the contexts that two signs together are tried in


def pairs_of_levels(t, x):
    """Distance in H1 ATR from the price now to the upper and the lower level of each family, over 0 when it is above. The two ranges end half an hour ago, so an edge is not the price itself.
    A round price has one level."""
    close = t.bars.close.to_numpy(float)
    high, low = t.bars.high, t.bars.low
    pairs = {"YESTERDAY": new_york.yesterday(t.bars)} | {k: (high.rolling(n).max().shift(RECENT).to_numpy(), low.rolling(n).min().shift(RECENT).to_numpy()) for k, n in (("RANGE_H4", H4_RANGE), ("RANGE_D1", D1_RANGE))}
    for tf in ("H1", "H4"):  # the fields count from the close of that bar in its own ATR, so the price of the level is put back together
        chart = closed_bars.closed(t.bars, tf)
        at = closed_bars.newest(t.bars, chart, tf)
        from_, unit = closed_bars.seen(chart.close, at), closed_bars.seen(chart.atr, at)
        pairs[f"LEVEL_{tf}"] = tuple(from_ + way * x[f"mtf_level_{k}_dist_atr_{tf.lower()}"].to_numpy(float) * unit for k, way in (("above", 1), ("below", -1)))
    pairs |= {f"ROUND_{n}": (n * np.round(close / n),) * 2 for n in (50, 100)}
    return {k: tuple((np.asarray(v, float) - close) / t.atr for v in pair) for k, pair in pairs.items()}


def near(t, x):
    """Distance to the nearest level of each family."""
    out = {}
    for k, (a, b) in pairs_of_levels(t, x).items():
        with np.errstate(invalid="ignore"):
            out[k] = np.where(np.isnan(b) | (np.abs(a) <= np.abs(b)), a, b)
    return out


def prices_near(far):
    """How many different prices the levels near by have. The same top is often the top of yesterday, of a range and of a swing at once."""
    far = np.stack(far)
    with np.errstate(invalid="ignore"):
        at = np.sort(np.where(np.abs(far) <= NEAR, far, np.nan), axis=0)
        return np.isfinite(at).sum(0).astype(float) - (np.diff(at, axis=0) <= SAME).sum(0)


def averages(t):
    """Log distance from the price to the averages of 20 and 50 H1 bars and 20 H4 bars, as ema20_h1, ema50_h1 and ema20_h4 before they are divided."""
    gold = pd.Series(np.log(t.bars.close.to_numpy(float)))
    return [(gold - gold.ewm(span=n, adjust=False).mean()).to_numpy() for n in (20 * 12, 50 * 12, 20 * 48)]


def slopes(t):
    """Change of the same three averages over the last hour."""
    gold = pd.Series(np.log(t.bars.close.to_numpy(float)))
    return [gold.ewm(span=n, adjust=False).mean().diff(12).to_numpy() for n in (20 * 12, 50 * 12, 20 * 48)]


def own_fields(t, x, note, far_off):
    b, atr = t.bars, pd.Series(t.atr)
    close = b.close.to_numpy(float)
    def span(n):
        return b.high.rolling(n).max() - b.low.rolling(n).min()
    level = pd.Series(t.atr / close)
    far = np.stack([np.zeros(len(close)), *averages(t)])
    return pd.DataFrame(dict(
        range_1h=span(12) / atr, range_3h=span(36) / atr, m5_bars_1h=(b.high - b.low).rolling(12).mean() / atr, m15_bars_3h=sum(span(3).shift(3 * k) for k in range(12)) / 12 / atr,
        atr_level=level / level.rolling(lead.MONTH, min_periods=lead.MONTH // 2).mean(), ema_cluster=(far.max(0) - far.min(0)) / level, levels_near=prices_near([far_off[k] for k in AT]), note_link=leads.link(np.log(close), note, 3)[1],
        note_5m=lead.moved(t, note, 1) / lead.usual(lead.moved(t, note, 1), 1), note_15m=lead.moved(t, note, 3) / lead.usual(lead.moved(t, note, 3), 3), gold_15m=lead.moved(t, close, 3) / t.atr))[list(OWN)].replace([np.inf, -np.inf], np.nan)


def around(t, plans, releases):
    """A release is due in at most 15 minutes, as the plans stood, comes as the bar closes, or came at most 15 minutes ago."""
    comes = np.isin(t.clock + lead.FIVE, pd.DatetimeIndex(releases).as_unit("ns").asi8)
    return (miner.planned(t, plans)[0] <= 15) | comes | (lead.since_release(t, releases) <= 15)


def clocks(t, plans=None, releases=None):
    """Six parts that share the day between them, marks that lie on top, and each hour. Minutes at the close of the bar, which is when the window starts."""
    ny, london, plans, events = t.ny % 1440, t.london % 1440, outside.plans() if plans is None else plans, outside.events() if releases is None else releases
    early = (london < 540) & (london >= 420)
    asia = (ny >= 1080) | ((london < 420) & (ny < 720))
    parts = dict(ASIA=asia, ASIA_TO_LONDON=early & ~asia, LONDON=(london >= 540) & (ny < 450), LONDON_TO_NEW_YORK=(ny >= 450) & (ny < 540), NEW_YORK_MORNING=(ny >= 540) & (ny < 720), NEW_YORK_AFTERNOON=(ny >= 720) & (ny < 1080))
    marks = dict(COMEX_OPENS=np.abs(ny - 500) <= 15, SHARES_OPEN=np.abs(ny - 570) <= 15, LONDON_FIX_AM=np.abs(london - 630) <= 15, LONDON_FIX_PM=np.abs(london - 900) <= 15, RELEASE_15M=around(t, plans, events.release_utc))
    ahead, now = miner.planned(t, plans)[0], marks["RELEASE_15M"]
    later = {f"RELEASE_IN_{a + 1}_TO_{b}M": (ahead > a) & (ahead <= b) & ~now for a, b in ((15, 60), (60, 120))}
    one = {f"RELEASE_15M_{k.upper()}": around(t, plans[plans.event == k], events[events.event == k].release_utc) for k in outside.EVENTS}
    return parts, marks, later | one, {f"HOUR_{h:02}": ny // 60 == h for h in range(24) if h != 17}


def contexts(t, x, usable, far_off):
    """Lowest and highest fifth of twelve fields, the same limits in every year, and states with a limit of their own."""
    out, cuts = {}, {}
    with np.errstate(invalid="ignore"):
        for name, k in FIFTHS.items():
            v = x[k].to_numpy(float)
            cuts[name] = tuple(float(q) for q in np.nanquantile(v[usable], (0.2, 0.8)))
            out[f"{name}_LOW"], out[f"{name}_HIGH"] = v <= cuts[name][0], v >= cuts[name][1]
        far, slope = np.stack(averages(t)), np.stack(slopes(t))
        a, b = (np.sign(x[f"mtf_smc_structure_bias_{k}"].to_numpy(float)) for k in ("h1", "h4"))
        fast, slow = x.rsi_m15.to_numpy(float), x.rsi_h1.to_numpy(float)
        levels, hour, note = x.levels_near.to_numpy(float), np.abs(gold_moved(t, 12)), np.abs(x.note_1h.to_numpy(float))
        out |= dict(EMAS_ONE_SIDE=np.abs(np.sign(far).sum(0)) == 3, EMAS_BOTH_SIDES=np.abs(np.sign(far).sum(0)) < 3, EMAS_POINT_ONE_WAY=np.abs(np.sign(slope).sum(0)) == 3,
                    STRUCTURE_AGREES=(a * b) > 0, STRUCTURE_AGAINST=(a * b) < 0, STRUCTURE_MIXED=(a * b) == 0,
                    RSI_AGREES=((fast >= 0.55) & (slow >= 0.55)) | ((fast <= 0.45) & (slow <= 0.45)), RSI_APART=((fast >= 0.55) & (slow <= 0.45)) | ((fast <= 0.45) & (slow >= 0.55)),
                    LEVELS_0=levels == 0, LEVELS_1=levels == 1, LEVELS_2_OR_MORE=levels >= 2, LEVELS_3_OR_MORE=levels >= 3,
                    GOLD_STILL=hour <= 0.25, GOLD_MOVING=hour >= 1, NOTE_STILL=note <= 0.5, NOTE_MOVING=note >= 1.5)
        out |= {f"AT_{k}": np.abs(v) <= NEAR for k, v in far_off.items()}
    return out, cuts


def gold_moved(t, n):
    """Change of the price over `n` bars in H1 ATR. Empty over a break or a weekend."""
    return lead.moved(t, t.bars.close.to_numpy(float), n) / t.atr


def edge(t, n):
    """Did the price just leave its `n`-bar range, or look outside and come back? The range ended half an hour ago. +1 and -1 are the side it left."""
    close, high, low = (t.bars[k] for k in ("close", "high", "low"))
    top, floor = high.rolling(n).max().shift(RECENT).to_numpy(), low.rolling(n).min().shift(RECENT).to_numpy()
    was_high, was_low, c = high.rolling(RECENT).max().to_numpy(), low.rolling(RECENT).min().to_numpy(), close.to_numpy(float)
    left = (c > top + 0.1 * t.atr).astype(np.int8) - (c < floor - 0.1 * t.atr).astype(np.int8)
    back = ((was_high > top) & (c < top)).astype(np.int8) - ((was_low < floor) & (c > floor)).astype(np.int8)
    return left, back


def beyond(v, up, down):
    """+1 from `up` and above, -1 from `down` and below."""
    return (v >= up).astype(np.int8) - (v <= down).astype(np.int8)


def signs(t, x, note, context, plans=None, releases=None):
    """Every sign, written the way it is usually read. The measuring counts both ways, so a sign that is read upside down is found too."""
    f, out = {k: x[k].to_numpy(float) for k in x}, {}
    with np.errstate(invalid="ignore"):
        for name, k in (("NOTE_5M", "note_5m"), ("NOTE_15M", "note_15m"), ("NOTE_1H", "note_1h"), ("NOTE_4H", "note_4h")):  # up means lower rates, read as up for gold
            out |= {name: np.sign(f[k]), f"{name}_CLEAR": beyond(f[k], 1.5, -1.5), f"{name}_STRONG": beyond(f[k], 3, -3)}
        since = lead.since_release(t, None if releases is None else releases.release_utc)
        big = miner.macro(t, note, since, plans)[0]
        out |= {k: big[k] for k in ("NOTE_BEYOND_YESTERDAY", "NOTE_TREND", "NOTE_LEADS_15M", "NOTE_SINCE_RELEASE", "GOLD_WENT_OTHER_WAY")}
        out["GOLD_SINCE_RELEASE"] = miner.surprise(t, np.log(t.bars.close.to_numpy(float)), since)
        for k in (1, 2, 3):
            move = gold_moved(t, k)
            way = beyond(move, LEAST_BREAK, -LEAST_BREAK)
            out[f"GOLD_{5 * k}M"] = way
            out |= {f"OUT_OF_{zone}_{5 * k}M": way * np.r_[np.zeros(k, bool), context[of][:-k]] for zone, of in ZONES.items()}
        out |= dict(GOLD_15M_JUMP=beyond(gold_moved(t, 3), 1, -1), GOLD_1H=np.sign(f["ret12"]), GOLD_1H_JUMP=beyond(gold_moved(t, 12), 1, -1), GOLD_4H=np.sign(f["ret48"]), GOLD_DAY=np.sign(f["ret276"]),
                    CLV_H1=beyond(f["clv_h1"], 0.8, 0.2), BODY_H1=beyond(f["body_h1"], 0.6, -0.6), RSI_M15=beyond(f["rsi_m15"], 0.65, 0.35), RSI_H1=beyond(f["rsi_h1"], 0.65, 0.35))
        for tf in ("m15", "h1"):
            out[f"WICK_{tf.upper()}"] = (f[f"mtf_candle_raw_lower_wick_share_{tf}"] >= 0.5).astype(np.int8) - (f[f"mtf_candle_raw_upper_wick_share_{tf}"] >= 0.5)
            out[f"REJECTS_YESTERDAY_{tf.upper()}"] = (f[f"rejection_pdl_{tf}"] >= 0.3).astype(np.int8) - (f[f"rejection_pdh_{tf}"] >= 0.3)
        for tf in ("h1", "h4"):
            out[f"SWEPT_SWING_{tf.upper()}"] = (f[f"mtf_smc_sweep_down_depth_atr_{tf}"] > 0).astype(np.int8) - (f[f"mtf_smc_sweep_up_depth_atr_{tf}"] > 0)
            out |= {f"BROKE_SWING_{tf.upper()}": np.sign(f[f"mtf_smc_bos_displacement_atr_{tf}"]), f"STRUCTURE_{tf.upper()}": np.sign(f[f"mtf_smc_structure_bias_{tf}"])}
        level = miner.structure(t)
        out |= dict(SWEPT_YESTERDAY=level["SWEPT_PDL"], BROKE_YESTERDAY=level["BREAKS_PDH"], BEYOND_YESTERDAY=level["ABOVE_PDH"])
        for tf, n in (("H4", H4_RANGE), ("D1", D1_RANGE)):
            left, back = edge(t, n)
            out |= {f"BROKE_RANGE_{tf}": left, f"SWEPT_RANGE_{tf}": -back}
        far, slope = np.sign(np.stack(averages(t))).sum(0), np.sign(np.stack(slopes(t))).sum(0)
        out |= dict(EMAS_SIDE=beyond(far, 3, -3), EMAS_POINT=beyond(slope, 3, -3), EDGE_OF_RANGE_H4=beyond(f["donch_h4"], 0.9, 0.1), CHANNEL_H1=beyond(f["channel_h1"], 0.6, -0.6), UP=np.ones(len(far), np.int8))
    return {k: np.nan_to_num(np.asarray(v, float)).astype(np.int8) for k, v in out.items()}


def washed(t, note=None, plans=None):
    base = data.fields(t.bars)
    made = {name: m.fields(t.bars, base) if name != "regime_macro" or note is None else m.fields(t.bars, base, note, plans) for name, m in connected.MODULES.items()}
    return pd.concat([*made.values(), base[["rsi_m15", "rsi_h1"]].reset_index(drop=True)], axis=1)


def read(t, usable, notes=None, plans=None, releases=None):
    """`usable` are the bars a window can start from. Only they say where the fifths begin. Notes, plans and releases are read from the checked files unless given."""
    note = lead.note_seen(t, notes)
    x = washed(t, notes, plans)
    far_off = near(t, x)
    x = pd.concat([x, own_fields(t, x, note, far_off)], axis=1)
    (parts, marks, one, hours), (context, cuts) = clocks(t, plans, releases), contexts(t, x, usable, far_off)
    context |= {k: new_york.weekday(t.bars.time) == i for i, k in enumerate(DAYS)}
    return State(x, parts | marks | one | hours, context, signs(t, x, note, context, plans, releases), cuts)


def turned(x):
    """The same moments with the market upside down."""
    out = {}
    for k in x:
        if k in OWN:
            out[k] = -x[k] if k in SIGNED else x[k]
        elif k.startswith("rsi_"):
            out[k] = 1 - x[k]
        else:
            of, factor, constant = connected.mirror(k)
            out[k] = factor * x[of] + constant
    return pd.DataFrame(out)
