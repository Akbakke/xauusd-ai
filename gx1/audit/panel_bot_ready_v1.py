"""Would the frozen eleven-market bot survive real trading conditions, and how large must the account be? No orders.

PLAN, fixed before any result was read. The bot is not changed and believes in the normal costs. Its forecasts for
2013-2015 are made again exactly as in panel_bot_check_v1.
- STRESS: twice the spread (half of it stands for slippage), twice OANDA's assumed financing surcharge and every order
  one hour late, all at once. Each is also shown alone.
- LUCK: chance that the true Sharpe is above what the best of 24 worthless setups would show, from the 2013-2015 and
  2022-2026H1 days together, with their skew and fat tails. Also shown for 1,000 setups.
- ACCOUNT: whole units only (one ounce, barrel, pound, index unit or currency unit), result in 2022-2026H1 for
  accounts from 1,000 to 100,000 dollars without compounding, against no rounding. OANDA's true smallest sizes are not checked.
- LIMITS: 10,000 futures of one year drawn from four-week blocks of 2013-2015 and 2022-2026H1 under STRESS and normal costs, at 10 percent
  volatility: chance of a losing half year and year, and the fall that only one future in twenty exceeds.
- GOOD ENOUGH for a small first trial when STRESS is above zero in 2013-2015, 2016-2021 and 2022-2026H1, and LUCK with
  24 setups is at least 95 percent. This does not replace new prices. No TEST.
"""

import argparse
import json
import multiprocessing
from pathlib import Path
from statistics import NormalDist
import time

import numpy as np
import pandas as pd

from gx1.audit import panel_bot_check_v1 as check
from gx1.audit import panel_value_study_v1 as value
from gx1.features import market_panel_v1 as mp
from gx1.scripts import build_panel_bot_v1 as build
from gx1.scripts import run_selective_direction_v1 as run

PERIODS = {"2013-2015": (2013, 2015), "2016-2021": (2016, 2021), "2022-2026H1": (2022, 2026)}
CASES = {"normal": (1, 1, 0), "double_spread": (2, 1, 0), "double_surcharge": (1, 2, 0), "one_hour_late": (1, 1, 1), "STRESS": (2, 2, 1)}
ACCOUNTS, SETUPS = (1000, 2500, 5000, 10000, 25000, 100000), 24


def run_case(d, side, market, spread_times, surcharge_times, late):
    extra = (surcharge_times - 1) * (0.01 if market in ("EUR_USD", "USD_JPY") else 0.025)
    dear = dict(d, fee={s: v + extra for s, v in d["fee"].items()})
    return value.gain(dear, np.r_[np.zeros(late, side.dtype), side[: len(side) - late]], spread_times)


def luck(x, setups):
    """Chance that the true Sharpe is above the best of `setups` worthless ones over the same days."""
    n, z, s = len(x), (x - x.mean()) / x.std(), x.mean() / x.std()
    normal, euler = NormalDist(), 0.5772156649
    best = ((1 - euler) * normal.inv_cdf(1 - 1 / setups) + euler * normal.inv_cdf(1 - 1 / (setups * np.e))) / np.sqrt(n)
    spread = np.sqrt((1 - (z**3).mean() * s + ((z**4).mean() - 1) / 4 * s**2) / (n - 1))
    return dict(sharpe=round(float(s * np.sqrt(260)), 2), bar=round(float(best * np.sqrt(260)), 2), chance_percent=round(100 * normal.cdf(float((s - best) / spread)), 1))


def futures(x, draws=10000, days=260, block=20):
    """Losing half years and years, and the worst fall inside a year, scaled to 10 percent yearly volatility."""
    x = x / (x.std() * np.sqrt(260)) * check.GOAL
    at = np.random.default_rng(18).integers(0, len(x) - block, (draws, days // block))[:, :, None] + np.arange(block)
    total = np.cumsum(x[at.reshape(draws, -1)], 1)
    fall = (np.maximum.accumulate(np.maximum(total, 0), 1) - total).max(1)
    return dict(losing_half_year_percent=round(100 * float((total[:, days // 2 - 1] < 0).mean())), losing_year_percent=round(100 * float((total[:, -1] < 0).mean())), typical_year_percent=round(100 * float(np.median(total[:, -1])), 1),
                fall_one_in_twenty_percent=round(100 * float(np.quantile(fall, 0.95)), 1))


def rounded(d, side, market, size, scale):
    """Result in share of the account with whole units. The note and index are quoted in dollars, yen positions in dollars."""
    new = np.r_[side[0] != 0, side[1:] != side[:-1]]
    unit = (np.ones(len(side)) if market == "USD_JPY" else d["close"]) / size
    want = scale / (d["atr"] * np.sqrt(23))
    share = np.where(new & (side != 0), np.round(want / unit) * unit / want, np.nan)
    keep = pd.Series(np.where(new, np.nan_to_num(share), np.nan)).ffill().fillna(0).to_numpy()
    flat = np.where(keep > 0, side, 0).astype(side.dtype)
    held = np.r_[0, keep[:-1]]
    pay = np.maximum(held, np.r_[0, held[:-1]])  # leaving is charged with the size that was held
    return value.gain(d, flat) * np.where(held > 0, held, pay) * scale


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forecasts", type=Path, required=True, help="folder of PANEL_VALUE_STUDY")
    parser.add_argument("--bot", type=Path, required=True, help="folder of PANEL_BOT_V1")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, data = time.time(), build.load_data()
    value._S["data"] = data
    p = {m: np.zeros(len(d["years"])) for m, d in data.items()}
    with multiprocessing.get_context("fork").Pool(value.WORKERS) as pool:
        for got in pool.imap(value._fit, [(check.INPUTS, check.HOURS, y, w) for y in check.FRESH for w in value.WINDOWS]):
            for m, (r, v) in got.items():
                p[m][r] += v / len(value.WINDOWS)
    with np.load(a.forecasts / "FORECASTS.npz") as z:
        for m, d in data.items():
            late = d["years"] >= 2016
            p[m][late] = z[f"{check.INPUTS}|{check.HOURS}|{m}"][late]
    side, result, book = {}, {"cases": {}}, {}
    for m, d in data.items():
        side[m] = np.zeros(len(d["years"]), np.int8)
        for first, last in ((2013, 2015), (2016, 2026)):
            side[m] += check.bot(d, p[m], first, last)[0]
    for name, case in CASES.items():
        book[name] = check.by_day({m: run_case(d, side[m], m, *case) for m, d in data.items()}, data).sum(axis=1)
        result["cases"][name] = {k: value.stats(book[name], v) for k, v in PERIODS.items()}
        print(name, result["cases"][name], flush=True)
    unused = {k: pd.concat([check.within(v, 2013, 2015), check.within(v, 2022, 2026)]).to_numpy() for k, v in book.items()}
    result["luck"] = {f"{k}_{n}": luck(unused[k], n) for k in ("normal", "STRESS") for n in (SETUPS, 1000)}
    result["futures"] = {k: futures(unused[k]) for k in ("normal", "STRESS")}
    scale, late = json.loads((a.bot / "MANIFEST.json").read_text())["scale"], {m: np.where(d["years"] >= 2022, side[m], 0).astype(np.int8) for m, d in data.items()}
    whole = check.within(check.by_day({m: value.gain(d, late[m]) * scale for m, d in data.items()}, data).sum(axis=1), 2022, 2026)
    result["account"] = {"no_rounding": round(100 * 260 * float(whole.mean()), 1)}
    for size in ACCOUNTS:
        parts = check.within(check.by_day({m: rounded(d, late[m], m, size, scale) for m, d in data.items()}, data), 2022, 2026)
        day = parts.sum(axis=1)
        total = np.r_[0, day.cumsum()]
        result["account"][str(size)] = dict(yearly_percent=round(100 * 260 * float(day.mean()), 1), volatility_percent=round(100 * float(day.std() * np.sqrt(260)), 1),
                                            worst_fall_percent=round(100 * float((np.maximum.accumulate(total) - total).max()), 1), markets_traded=int((parts.abs().sum() > 0).sum()))
    result["good_enough"] = bool(all(v["yearly"] > 0 for v in result["cases"]["STRESS"].values()) and result["luck"][f"normal_{SETUPS}"]["chance_percent"] >= 95)
    for k in ("luck", "futures", "account"):
        for n, v in result[k].items():
            print(k, n, v, flush=True)
    print("GOOD ENOUGH", result["good_enough"], "seconds", round(time.time() - began))
    a.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(book).to_csv(a.out / "DAILY.csv")
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, result=result, seconds=round(time.time() - began),
        source={q.name: run.sha(q.read_bytes()) for q in map(Path, (__file__, build.__file__, check.__file__, value.__file__, mp.__file__))}), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
