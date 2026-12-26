"""Does plain trend following over days to months pay on eleven markets together, after OANDA's costs? No orders.

PLAN, fixed before any result was read. The method is the published one and nothing is fitted. The project tested it on
gold alone in September 2026 and found it no better than holding gold. A portfolio has not been tested.
- Decision once a day at the last hourly close before 17:00 New York, filled at the next hourly close, bid or ask.
- Signal per market: mean of the signs of the 21, 63, 126 and 252 day moves, from -1 to 1.
- Size: signal over the market's own 60 day volatility, all scaled so the past 252 days' covariance gives 10 percent
  yearly volatility, at most four times the account in total. Positions change only when off by more than a fifth.
- A market is held in a year only when its median spread was at most 0.60 hourly ATR the year before: days are long.
- Financing as assumed in market_panel_v1, every calendar day on the full position. Interest on cash is not counted.
- Arms: TREND, and as controls LONG (always bought, same sizing), GOLD_TREND and GOLD_LONG.
- One test. TREND PAYS when the mean yearly return in 2013-2026H1 is above zero with a 95 percent interval over four-week
  blocks, above zero in 2013-2016, 2017-2021, 2022-2024 and 2025-2026H1, and still above zero with twice the costs.
- 2025-2026H1 is reused DEV. No TEST.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.features import market_panel_v1 as mp
from gx1.scripts import run_selective_direction_v1 as run

LOOKBACKS, DEAR, GOAL, MOST, SLACK, DAYS = (21, 63, 126, 252), 0.60, 0.10, 4.0, 0.2, 252
SPANS = {"all": (2013, 2026), "2013-2016": (2013, 2016), "2017-2021": (2017, 2021), "2022-2024": (2022, 2024), "2025-2026H1": (2025, 2026)}
ARMS = ("TREND", "LONG", "GOLD_TREND", "GOLD_LONG")


def daily(bars):
    """Per New York trading day: last close, the next hourly fill price and half spread, and hourly cost share."""
    local = (bars.time + pd.Timedelta("1h")).dt.tz_convert("America/New_York")
    day = (local + pd.Timedelta("6h59min")).dt.tz_localize(None).dt.floor("D").to_numpy()
    last = np.flatnonzero(np.r_[day[1:] != day[:-1], False])
    c, s = bars.close.to_numpy(float), mp.spreads(bars)
    d = pd.DataFrame({"close": c[last], "fill": c[last + 1], "half": s[last + 1] / 2}, pd.DatetimeIndex(day[last]))
    d = d[d.index.dayofweek < 5]
    share = pd.Series(s / mp.atr(bars)).groupby(bars.time.dt.year.to_numpy()).median()
    known = pd.Series(np.isfinite(s)).groupby(bars.time.dt.year.to_numpy()).mean()
    return d, share.where(known > 0.9)


def tables(markets):
    parts = {m: daily(mp.load(m)[0]) for m in markets}
    days = sorted(set().union(*(d.index for d, _ in parts.values())))
    close = pd.DataFrame({m: d.close for m, (d, _) in parts.items()}).reindex(days).ffill(limit=5)
    fill = pd.DataFrame({m: d.fill for m, (d, _) in parts.items()}).reindex(days).ffill(limit=5)
    half = pd.DataFrame({m: d.half for m, (d, _) in parts.items()}).reindex(days).ffill(limit=5)
    open_ = pd.DataFrame({m: [bool(s.get(y - 1, np.nan) <= DEAR) for y in close.index.year] for m, (_, s) in parts.items()}, close.index)
    return close, fill, half, open_


def signal(close):
    return sum(np.sign(np.log(close / close.shift(n))) for n in LOOKBACKS) / len(LOOKBACKS)


def positions(close, lean, open_):
    """Position as share of the account decided at each close, from earlier closes only."""
    r = np.log(close).diff()
    vol = np.sqrt((r**2).ewm(span=60, min_periods=40).mean())
    raw = (lean / vol).where(open_ & vol.gt(0)).fillna(0).to_numpy()
    moves, out, held = r.fillna(0).to_numpy(), np.zeros(raw.shape), np.zeros(raw.shape[1])
    for i in range(DAYS, len(raw)):
        x = moves[i - DAYS + 1:i + 1]
        risk = np.sqrt(raw[i] @ (x.T @ x / DAYS) @ raw[i] * DAYS)
        goal = raw[i] * GOAL / risk if risk > 0 else 0 * raw[i]
        goal *= min(1, MOST / max(np.abs(goal).sum(), 1e-12))
        held = np.where(np.abs(goal - held) > SLACK * np.abs(goal), goal, held)
        out[i] = held
    return pd.DataFrame(out, close.index, close.columns)


def account(held, fill, half, fees=1.0):
    """Daily return after spread and financing. A decision earns from its own fill to the next day's fill."""
    move = (fill.shift(-1) / fill - 1).fillna(0)
    gross = held * move
    trade = held.diff().abs().fillna(0) * half.fillna(half.median()) * fees
    nights = np.r_[held.index.to_series().diff().dt.days.to_numpy()[1:], 1.0]
    rate = np.stack([mp.financing(m, np.sign(held[m].to_numpy()), held.index.year) for m in held.columns], 1)
    carry = held.abs() * rate * (nights / 365)[:, None]
    carry = carry.where(carry < 0, carry * fees)
    return gross.sum(axis=1) - trade.sum(axis=1) - carry.sum(axis=1), dict(gross=gross, trade=trade, carry=carry)


def page(r):
    out = {}
    for label, (a, b) in SPANS.items():
        x = r[(r.index.year >= a) & (r.index.year <= b)]
        total = np.r_[1, (1 + x).cumprod()]
        out[label] = dict(yearly_percent=round(100 * DAYS * float(x.mean()), 1), volatility_percent=round(100 * float(x.std() * np.sqrt(DAYS)), 1),
                          sharpe=round(float(x.mean() / x.std() * np.sqrt(DAYS)), 2), worst_fall_percent=round(100 * float((1 - total / np.maximum.accumulate(total)).max()), 1))
    x = r[(r.index.year >= 2013)]
    _, block = np.unique(np.arange(len(x)) // 20, return_inverse=True)
    total, count = np.bincount(block, x), np.bincount(block)
    draw = np.random.default_rng(13).integers(0, len(count), (10000, len(count)))
    out["all"]["yearly_percent_95"] = [round(float(v), 1) for v in 100 * DAYS * np.percentile(total[draw].sum(1) / count[draw].sum(1), [2.5, 97.5])]
    out["by_year"] = {int(y): round(100 * float(v), 1) for y, v in x.groupby(x.index.year).sum().items()}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, (close, fill, half, open_) = time.time(), tables(mp.MARKETS)
    lean, ones, result, saved = signal(close), close.notna().astype(float), {}, {}
    gold = pd.DataFrame({m: open_[m] & (m == "XAU_USD") for m in close}, close.index)
    for arm in ARMS:
        held = positions(close, lean if "TREND" in arm else ones, gold if "GOLD" in arm else open_)
        r, parts = account(held, fill, half)
        result[arm], saved[arm] = page(r), r
        late = held.index.year >= 2013
        result[arm]["all"].update({f"{k}_yearly_percent": round(100 * DAYS * float(v[late].sum(axis=1).mean()), 1) for k, v in parts.items()}, gross_size=round(float(held[late].abs().sum(axis=1).mean()), 2))
        result[arm]["market_yearly_percent"] = {m: round(100 * DAYS * float((parts["gross"][m] - parts["trade"][m] - parts["carry"][m])[late].mean()), 2) for m in close}
        if arm == "TREND":
            result[arm]["double_costs_yearly_percent"] = page(account(held, fill, half, 2.0)[0])["all"]["yearly_percent"]
        for k, v in result[arm].items():
            print(arm, k, v, flush=True)
    t = result["TREND"]
    result["pays"] = bool(t["all"]["yearly_percent_95"][0] > 0 and all(t[s]["yearly_percent"] > 0 for s in SPANS) and t["double_costs_yearly_percent"] > 0)
    print("PAYS", result["pays"])
    a.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(saved).to_csv(a.out / "DAILY.csv")
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, result=result, seconds=round(time.time() - began),
        source={p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, mp.__file__))}), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
