"""One run of the frozen eleven-market bot on sealed prices from 1 July 2026. No orders, no fitting, no second run.

PLAN, fixed and pushed before any price from the period was read. The user, 26 December 2026: "Ja, prøv den".
- Prices: OANDA_PANEL_DAILY_20261011_FWD, 1 July to 9 October 2026, about 14 weeks. The trees, rule and size are those in
  PANEL_BOT_V1_20261226. The bot starts without positions and what is open at the end is valued at the last price.
- GAIN is the sum over all markets after spread and assumed financing.
- BROKEN when GAIN is below what one in twenty periods of the same length gave in 2022-2026H1 (four-week blocks), or the
  forecasts and the outcomes twelve hours later go opposite ways and GAIN is below zero.
- PASSED when GAIN is above zero, forecasts and outcomes go the same way, and GAIN beats 80 percent of 1,000 copies
  where the same positions are moved at least a week inside the period.
- UNCLEAR otherwise. A bot as good as in 2022-2026H1 would still lose money in about one of four such periods, so PASSED is
  support and not proof. PASSED opens only a trial without real money, after a new decision by the user.
- Described: doubled spread, one hour late, sides, markets, months, the spread against the first half of 2026, percent of
  the account at the frozen size.
- The same months were used in October 2026 to follow daily gold forecasts from another model. This bot has not seen them.
- `--rehearse` runs April to June 2026, which the trees were taught on, to find program errors only.
"""

import argparse
import json
from pathlib import Path
import subprocess
import time

import joblib
import numpy as np
import pandas as pd

from gx1.audit import panel_bot_check_v1 as check
from gx1.audit import panel_bot_ready_v1 as ready
from gx1.audit import panel_value_study_v1 as value
from gx1.features import market_panel_v1 as mp
from gx1.scripts import build_panel_bot_v1 as build
from gx1.scripts import run_selective_direction_v1 as run

LATER = Path("/home/andre2/GX1_DATA/research/OANDA_PANEL_DAILY_20261011_FWD")
BEGIN, STOP = pd.Timestamp("2026-07-01", tz="UTC"), pd.Timestamp("2026-10-10", tz="UTC")
POLICY, BEAT = Path("NEXT_RUN_POLICY.json"), 80


def permission(policy, digests, own):
    """The run is open only for these exact files and this exact code, and only once."""
    p = policy["panel_bot_v1"]["sealed_run"]
    mp.need(p["status"] == "AUTHORIZED_NOT_RUN" and p["code"] == own and p["prices"] == digests, "SEALED_RUN_NOT_OPEN")


def joined(old, new, begin):
    """The known archive and the later bars. The part they share must be identical."""
    shared = new[new.time < begin].reset_index(drop=True)
    mp.need(len(shared) == len(old) and all(np.array_equal(shared[k].to_numpy(), old[k].to_numpy(), equal_nan=k != "time") for k in old), "ARCHIVES_DIFFER")
    return pd.concat([old, new[new.time >= begin]], ignore_index=True)


def usual(day, length, draws=10000):
    """Results of periods of the same number of days, drawn from four-week blocks."""
    x, block = day.to_numpy(), 20
    at = np.random.default_rng(19).integers(0, len(x) - block, (draws, -(-length // block)))[:, :, None] + np.arange(block)
    return x[at.reshape(draws, -1)[:, :length]].sum(1)


def copies(data, side, on, draws=1000):
    """Gains when all positions are moved the same share of the period, at least a week away."""
    out = []
    for share in np.random.default_rng(20).uniform(0, 1, draws):
        total = 0.0
        for m, d in data.items():
            r = on[m]
            s, week = np.zeros_like(side[m]), 115
            s[r] = np.roll(side[m][r], week + int(share * (len(r) - 2 * week)))
            total += value.gain(d, s)[r].sum()
        out.append(total)
    return np.array(out)


def verdict(gain, link, floor, beats):
    if gain < floor or (gain < 0 and link < 0):
        return "BROKEN"
    return "PASSED" if gain > 0 and link > 0 and beats >= BEAT else "UNCLEAR"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True, help="DAILY.csv of PANEL_BOT_READY")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rehearse", action="store_true")
    a = parser.parse_args()
    began, own, manifest = time.time(), run.sha(Path(__file__).read_bytes()), json.loads((a.bot / "MANIFEST.json").read_text())
    mp.need(run.sha((a.bot / "MODEL.joblib").read_bytes()) == manifest["model"], "MODEL_CHANGED")
    mp.need(all(run.sha(Path(q.__file__).read_bytes()) == manifest["source"][Path(q.__file__).name] for q in (build, check, value, mp)), "CODE_CHANGED")
    mp.need(not a.out.exists(), "ALREADY_RUN")
    begin, stop, digests = (pd.Timestamp("2026-04-01", tz="UTC"), BEGIN, {}) if a.rehearse else (BEGIN, STOP, {m: run.sha((LATER / f"{m}_D.parquet").read_bytes()) for m in mp.MARKETS})
    if not a.rehearse:
        permission(json.loads(POLICY.read_text()), digests, own)
        mp.need(not subprocess.run(["git", "status", "--porcelain", "--", str(POLICY), __file__], capture_output=True, text=True, check=True).stdout, "PLAN_NOT_COMMITTED")
        a.out.mkdir(parents=True)  # from here the one run is spent
        known = mp.load

        def both(market):
            old, _ = known(market)
            new = pd.read_parquet(LATER / f"{market}_D.parquet", columns=list(old.columns), filters=[("time", "<", STOP)])
            new["time"] = new.time.astype("datetime64[ns, UTC]")
            return joined(old, new, BEGIN), digests[market]

        mp.load = both
    data, trees = build.load_data(), joblib.load(a.bot / "MODEL.joblib")
    side, on, linked, spreads = {}, {}, [], {}
    for m, d in data.items():
        r = np.flatnonzero((d["now"] > begin.value) & (d["now"] <= stop.value))
        p, on[m] = np.zeros(len(d["years"])), r
        p[r] = build.expected(trees, d["x"][r])
        side[m] = check.bot(d, p, 2026, 2026)[0]
        t = value.target(d, check.HOURS)[r]
        linked.append(np.stack([p[r], t], 1)[np.isfinite(t)])
        share = d["spread"] / d["atr"]
        before = np.flatnonzero((d["years"] == 2026) & (d["now"] <= BEGIN.value))
        spreads[m] = round(float(np.nanmedian(d["spread"][r]) / np.nanmedian(d["spread"][before])), 2), round(float(np.nanmedian(share[r]) / np.nanmedian(share[before])), 2)
    pairs = np.concatenate(linked)
    link = float((pairs[:, 0] * pairs[:, 1]).sum() / np.sqrt((pairs[:, 0] ** 2).sum() * (pairs[:, 1] ** 2).sum()))
    parts = check.by_day({m: value.gain(d, side[m]) for m, d in data.items()}, data)
    parts = parts[(parts.index >= begin) & (parts.index <= stop + pd.Timedelta("3D"))]
    day, gain = parts.sum(axis=1), float(parts.to_numpy().sum())
    history = pd.read_csv(a.history, index_col=0, parse_dates=True)["normal"].dropna()
    normal = usual(check.within(history, 2022, 2026), len(day))
    floor, moved = float(np.quantile(normal, 0.05)), copies(data, side, on)
    beats = round(100 * float((gain > moved).mean()), 1)
    cases = {k: round(float(sum(ready.run_case(d, side[m], m, *v)[on[m]].sum() for m, d in data.items())), 2) for k, v in ready.CASES.items()}
    trades = {m: int(((np.r_[0, side[m]][1:] != np.r_[0, side[m]][:-1]) & (side[m] != 0)).sum()) for m in data}
    both_sides = {n: round(float(sum(value.gain(d, np.where(side[m] == s, side[m], 0).astype(np.int8)).sum() for m, d in data.items())), 2) for n, s in (("buys", 1), ("sells", -1))}
    total = np.r_[0, day.cumsum()]
    fall = float((np.maximum.accumulate(total) - total).max())
    result = dict(rehearsal=a.rehearse, period=[str(begin), str(stop)], days=len(day), verdict=verdict(gain, link, floor, beats), gain=round(gain, 2), broken_below=round(floor, 2), usual=dict(mean=round(float(normal.mean()), 2), losing_percent=round(100 * float((normal < 0).mean()))),
                  link=round(link, 4), beats_moved_percent=beats, moved_mean=round(float(moved.mean()), 2), account_percent=round(100 * gain * manifest["scale"], 2), worst_fall_percent=round(100 * fall * manifest["scale"], 2), cases=cases, sides=both_sides,
                  trades=trades, markets={m: round(float(parts[m].sum()), 2) for m in data}, months={str(k): round(float(v), 2) for k, v in day.groupby(day.index.strftime("%Y-%m")).sum().items()},
                  spread_against_first_half={m: v[0] for m, v in spreads.items()}, spread_in_atr_against_first_half={m: v[1] for m, v in spreads.items()})
    for k, v in result.items():
        print(k, v, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "POSITIONS.npz", **{f"{m}|side": side[m][on[m]] for m in data}, **{f"{m}|now": data[m]["now"][on[m]] for m in data})
    parts.to_csv(a.out / "DAILY.csv")
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, result=result, seconds=round(time.time() - began), prices=digests, code=own, model=manifest["model"], history=run.sha(a.history.read_bytes())), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
