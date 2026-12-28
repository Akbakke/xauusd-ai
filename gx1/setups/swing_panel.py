"""The swing setups, unchanged, on ten other markets. Gold is run too, only to see that hourly bars give the same answer.

    python -m gx1.setups.swing_panel --count
    python -m gx1.setups.swing_panel --out RUN_FOLDER

Same rules, exits, slippage and luck as `swing_scanner`, on hourly bid and ask, with each market's own financing. Luck is
the same trade after every H4 close in the same market, epoch and side.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.features import market_panel_v1 as panel
from gx1.gbdt import evaluate
from gx1.scripts import run_selective_direction_v1 as run
from gx1.setups import swing, swing_scanner as scan

HOURS, FULL_DAY = 23, 8  # H1 bars in a gold day, and in a day that counts
MAIN = (("DONCHIAN_50", "FIXED"), ("COMPRESSION_BREAK", "TIME"))  # the two best on gold
EPOCHS = {**scan.BEFORE, **scan.EPOCHS}
OTHERS = tuple(m for m in panel.MARKETS if m != "XAU_USD")


def trades(bars, s, name):
    """Net R after every H4 close, for both sides and all exits, with luck per epoch."""
    t = bars.time.iloc[s.row].reset_index(drop=True)
    out = pd.DataFrame(dict(row=s.row, time=t, year=t.dt.year, month=t.dt.year * 12 + t.dt.month))
    out["epoch"] = sum(np.where((out.year >= a) & (out.year <= b), k + 1, 0) for k, (a, b) in enumerate(EPOCHS.values()))
    out["ready"] = (out.epoch > 0) & np.isfinite(s.unit) & np.isfinite(s.day_calm_before)
    q = {k: bars[k].to_numpy(float) for k in panel.QUOTES}
    ends = np.zeros(len(bars), bool)
    ends[s.row] = True
    date = swing.trading_time(bars).dt.floor("D").astype("datetime64[ns]").astype("int64").to_numpy() // (86400 * 10**9)
    first = np.minimum(s.row + 1, len(bars) - 1)
    for side in (1, -1):
        prices = (q["ask_open"], q["bid_open"], q["bid_high"], q["bid_low"], q["bid_close"]) if side > 0 else (-q["bid_open"], -q["ask_open"], -q["ask_low"], -q["ask_high"], -q["ask_close"])
        rate = panel.financing(name, side, bars.time.dt.year.to_numpy()[first])
        for x, (stop, take, trail, length) in scan.EXITS.items():
            paid, got, last, _ = scan._follow(s.row, *prices, s.unit, ends, stop, take, trail, length // scan.DAY * HOURS, scan.SLIP)
            r = (got - paid - rate / 365 * (date[last] - date[first]) * np.abs(paid)) / (stop * s.unit)
            out[f"{x}|{side}"], ok = r, out.ready & np.isfinite(r)
            out[f"{x}|{side}|luck"] = out.epoch.map(pd.Series(r[ok]).groupby(out.epoch[ok].to_numpy()).mean())
    return out


def events(name):
    bars = panel.load(name)[0]
    s = swing.read(bars, full_day=FULL_DAY)
    turned, t, found = s.mirrored(), trades(bars, s, name), []
    for rule in swing.RULES:
        side = swing.signals(s, turned, rule)
        side[~t.ready.to_numpy()] = 0
        at = scan.cooled(side, s.row, 5 * HOURS)
        e = t.iloc[at][["row", "time", "year", "month", "epoch"]].assign(market=name, setup=rule, side=side[at])
        for x in scan.EXITS:
            for k in ("", "|luck"):
                e[f"{x}{k or '|r'}"] = np.where(side[at] > 0, t[f"{x}|1{k}"].iloc[at], t[f"{x}|-1{k}"].iloc[at])
        found.append(e)
    return pd.concat(found, ignore_index=True)


def page(e, x, percent=97.5):
    e = e[e[f"{x}|r"].notna()]
    more = e[f"{x}|r"] - e[f"{x}|luck"]
    return dict(events=len(e), net_r=round(float(e[f"{x}|r"].mean()), 4), net_r_interval=evaluate.interval(e[f"{x}|r"].to_numpy(), e.month.to_numpy(), percent=percent), over_luck=round(float(more.mean()), 4),
                over_luck_interval=evaluate.interval(more.to_numpy(), e.month.to_numpy(), percent=percent), epochs={k: round(float(more[e.epoch == j + 1].mean()), 3) for j, k in enumerate(EPOCHS)},
                net_epochs={k: round(float(e[f"{x}|r"][e.epoch == j + 1].mean()), 3) for j, k in enumerate(EPOCHS)}, markets=more.groupby(e.market).mean().round(3).to_dict())


def says(p):
    return "REPEATS" if p["net_r"] > 0 and p["over_luck_interval"][0] > 0 and sum(v > 0 for v in p["markets"].values()) >= 6 else "DOES_NOT_REPEAT"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if a.count == (a.out is not None):
        parser.error("choose --count or --out")
    began = time.time()
    e = pd.concat([events(m) for m in panel.MARKETS], ignore_index=True)
    print(e.pivot_table(index="setup", columns="market", values="row", aggfunc="count", sort=False).to_string(), flush=True)
    if a.count:
        return
    a.out.mkdir(parents=True, exist_ok=False)
    e.to_parquet(a.out / "EVENTS.parquet")
    others, gold = e[e.market != "XAU_USD"], e[e.market == "XAU_USD"]
    result = {f"{k}|{x}": dict(others=page(others[others.setup == k], x), gold=page(gold[gold.setup == k], x)) for k in swing.RULES for x in scan.EXITS}
    main_ = {f"{k}|{x}": says(result[f"{k}|{x}"]["others"]) for k, x in MAIN}
    source = {p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, scan.__file__, swing.__file__, panel.__file__))}
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, source=source, main=main_, setups=result, events_sha256=run.sha((a.out / "EVENTS.parquet").read_bytes()), seconds=round(time.time() - began)), indent=1) + "\n").encode())
    for k, r in result.items():
        o, g = r["others"], r["gold"]
        print(f"{k:30} {o['events']:5} net {o['net_r']:+.3f} over luck {o['over_luck']:+.3f} {o['over_luck_interval']} epochs {list(o['epochs'].values())} markets over {sum(v > 0 for v in o['markets'].values())} | gold {g['events']} {g['net_r']:+.3f} {g['over_luck']:+.3f} {main_.get(k, '')}")
    for k in main_:
        print(k, result[k]["others"])


if __name__ == "__main__":
    main()
