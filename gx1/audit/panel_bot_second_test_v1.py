"""Second and last check of the frozen eleven-market trees, on prices from 10 October 2026. No orders and no fitting.

PLAN, fixed and pushed before any price from the period was fetched. The user, 27 December 2026, on fetching OANDA prices
from 10 October until today, read only: yes.
- The trees are those in PANEL_BOT_V1_20261226. The bot failed its first check, 1 July to 9 October 2026: -10.9.
- TWO SETUPS and no more. THREE is the frozen bot. FOUR opens only when the expected move beats four spreads, the stricter
  version from panel_bot_spread_v1. Both start without positions. What is open at the end is valued at the last price.
- Bars from 1 July to 9 October are used only as history for the indicators. No result is calculated for them again.
- GAIN is the sum over all markets after spread and assumed financing.
- SUPPORTED when GAIN is above zero, forecasts and outcomes twelve hours later go the same way, and GAIN beats 90 percent
  of 1,000 copies where the same positions are moved at least a week. THREE must also be above zero for the two periods
  together.
- FAILED when GAIN is zero or less, or does not beat half of the copies. UNCLEAR otherwise.
- When no setup is SUPPORTED, these trees are laid aside and are not tuned further. SUPPORTED after one failed check is not
  proof. It opens only the question of a trial without real money, which the user decides.
- The period is eleven weeks. A bot as good as in 2022-2026H1 would lose money in about one of four such periods.
- Described: how often the forecasts point the right way, stress, sides, markets, months.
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
from gx1.audit import panel_bot_test_v1 as first
from gx1.audit import panel_value_study_v1 as value
from gx1.features import market_panel_v1 as mp
from gx1.scripts import build_panel_bot_v1 as build
from gx1.scripts import run_selective_direction_v1 as run

SETUPS, BEAT = {"THREE": 3, "FOUR": 4}, 90
BEGIN = first.STOP


def permission(policy, own, manifest, receipt):
    """Open only for this exact code and the prices fetched under the agreed manifest, and only once."""
    p = policy["panel_bot_v1"]["second_run"]
    mp.need(p["status"] == "AUTHORIZED_NOT_RUN" and p["code"] == own and p["manifest"] == manifest == receipt["manifest"], "SECOND_RUN_NOT_OPEN")


def side_for(d, expected, k):
    """The frozen rule with k spreads."""
    move, spread = expected * d["atr"] * np.sqrt(check.HOURS), np.nan_to_num(d["spread"], nan=np.inf)
    return value.positions(np.nan_to_num(move), {s: k * spread + d["fee"][s] * check.HOURS / value.YEAR_HOURS for s in (1, -1)}, d["open_"])


def verdict(gain, link, beats, together):
    if gain <= 0 or beats < 50:
        return "FAILED"
    return "SUPPORTED" if link > 0 and beats >= BEAT and together > 0 else "UNCLEAR"


def right_way(pairs):
    """Percent of forecasts that point the right way, for all and for the largest tenth."""
    p, t = pairs[pairs[:, 1] != 0].T
    sure = np.abs(p) >= np.quantile(np.abs(p), 0.9)
    return {n: round(100 * float((np.sign(p[k]) == np.sign(t[k])).mean()), 1) for n, k in (("all", np.ones(len(p), bool)), ("surest_tenth", sure))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--earlier", type=Path, required=True, help="folder of the first check")
    parser.add_argument("--history", type=Path, required=True, help="DAILY.csv of PANEL_BOT_READY")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rehearse", action="store_true")
    a = parser.parse_args()
    began, own, frozen = time.time(), run.sha(Path(__file__).read_bytes()), json.loads((a.bot / "MANIFEST.json").read_text())
    mp.need(run.sha((a.bot / "MODEL.joblib").read_bytes()) == frozen["model"], "MODEL_CHANGED")
    mp.need(all(run.sha(Path(q.__file__).read_bytes()) == frozen["source"][Path(q.__file__).name] for q in (build, check, value, mp)), "CODE_CHANGED")
    mp.need(not a.out.exists(), "ALREADY_RUN")
    raw, policy = a.manifest.read_bytes(), json.loads(first.POLICY.read_text())
    manifest, digests, earlier = json.loads(raw), {}, 0.0
    begin, stop = (pd.Timestamp("2026-04-01", tz="UTC"), first.BEGIN) if a.rehearse else (BEGIN, pd.Timestamp(manifest["to_utc_exclusive"]))
    if not a.rehearse:
        new = Path(manifest["data_directory"])
        receipt = json.loads((new / "RECEIPT.json").read_text())
        permission(policy, own, run.sha(raw), receipt)
        mp.need(pd.Timestamp(manifest["from_utc"]) == BEGIN, "PERIOD")
        mp.need(not subprocess.run(["git", "status", "--porcelain", "--", str(first.POLICY), str(a.manifest), __file__], capture_output=True, text=True, check=True).stdout, "PLAN_NOT_COMMITTED")
        digests = {m: run.sha((new / f"{m}_D.parquet").read_bytes()) for m in mp.MARKETS}
        mp.need(all(receipt["bars"][m]["sha256"] == v for m, v in digests.items()), "PRICES_CHANGED")
        mp.need(all(run.sha((first.LATER / f"{m}_D.parquet").read_bytes()) == v for m, v in policy["panel_bot_v1"]["sealed_run"]["prices"].items()), "HISTORY_CHANGED")
        earlier = float(pd.read_csv(a.earlier / "DAILY.csv", index_col=0).to_numpy().sum())
        a.out.mkdir(parents=True)  # from here the one run is spent
        known = mp.load

        def all_bars(market):
            old, _ = known(market)
            middle = pd.read_parquet(first.LATER / f"{market}_D.parquet", columns=list(old.columns), filters=[("time", "<", BEGIN)])
            last = pd.read_parquet(new / f"{market}_D.parquet", columns=list(old.columns))
            for d in (middle, last):
                d["time"] = d.time.astype("datetime64[ns, UTC]")
            mp.need(last.time.iloc[0] >= BEGIN and last.time.iloc[-1] < stop, "NEW_TIMES")
            return pd.concat([first.joined(old, middle, first.BEGIN), last], ignore_index=True), digests[market]

        mp.load = all_bars
    data, trees = build.load_data(), joblib.load(a.bot / "MODEL.joblib")
    p, on, pairs = {}, {}, []
    for m, d in data.items():
        on[m] = r = np.flatnonzero((d["now"] > begin.value) & (d["now"] <= stop.value))
        p[m] = np.zeros(len(d["years"]))
        p[m][r] = build.expected(trees, d["x"][r])
        t = value.target(d, check.HOURS)[r]
        pairs.append(np.stack([p[m][r], t], 1)[np.isfinite(t)])
    pairs = np.concatenate(pairs)
    link = float((pairs[:, 0] * pairs[:, 1]).sum() / np.sqrt((pairs[:, 0] ** 2).sum() * (pairs[:, 1] ** 2).sum()))
    history = pd.read_csv(a.history, index_col=0, parse_dates=True)["normal"].dropna()
    result, saved, tables = dict(rehearsal=a.rehearse, period=[str(begin), str(stop)], link=round(link, 4), right_way_percent=right_way(pairs), setups={}), {}, {}
    for name, k in SETUPS.items():
        side = {m: side_for(d, p[m], k) for m, d in data.items()}
        mp.need(k != check.MARGIN or all((side[m] == check.bot(d, p[m], 2026, 2026)[0]).all() for m, d in data.items()), "RULE_CHANGED")
        gains = {m: value.gain(d, side[m]) for m, d in data.items()}
        parts = check.by_day(gains, data)
        parts = tables[name] = parts[(parts.index >= begin) & (parts.index <= stop + pd.Timedelta("3D"))]
        gain, day = float(sum(g[on[m]].sum() for m, g in gains.items())), parts.sum(axis=1)
        moved = first.copies(data, side, on)
        beats = round(100 * float((gain > moved).mean()), 1)
        together = gain + (earlier if name == "THREE" else 0.0)
        total = np.r_[0, day.cumsum()]
        result["setups"][name] = dict(verdict=verdict(gain, link, beats, together), gain=round(gain, 2), with_first_check=round(together, 2) if name == "THREE" else None, beats_moved_percent=beats, moved_mean=round(float(moved.mean()), 2),
                                      account_percent=round(100 * gain * frozen["scale"], 2), worst_fall_percent=round(100 * float((np.maximum.accumulate(total) - total).max()) * frozen["scale"], 2),
                                      trades=int(sum(((np.diff(np.r_[0, s]) != 0) & (s != 0)).sum() for s in side.values())),
                                      sides={n: round(float(sum(value.gain(d, np.where(side[m] == s, side[m], 0).astype(np.int8)).sum() for m, d in data.items())), 2) for n, s in (("buys", 1), ("sells", -1))},
                                      cases={c: round(float(sum(ready.run_case(d, side[m], m, *v)[on[m]].sum() for m, d in data.items())), 2) for c, v in ready.CASES.items()},
                                      markets={m: round(float(gains[m][on[m]].sum()), 2) for m in data}, months={str(k): round(float(v), 2) for k, v in day.groupby(day.index.strftime("%Y-%m")).sum().items()})
        saved.update({f"{name}|{m}|side": side[m][on[m]] for m in data})
    usual = first.usual(check.within(history, 2022, 2026), len(day))
    result.update(days=len(day), usual=dict(mean=round(float(usual.mean()), 2), losing_percent=round(100 * float((usual <= 0).mean()))))
    print(json.dumps(result, indent=1), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "POSITIONS.npz", **saved, **{f"{m}|now": data[m]["now"][on[m]] for m in data}, **{f"{m}|expected": p[m][on[m]] for m in data})
    for name, parts in tables.items():
        parts.to_csv(a.out / f"DAILY_{name}.csv")
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, result=result, seconds=round(time.time() - began), prices=digests, code=own, manifest=run.sha(raw), model=frozen["model"], history=run.sha(a.history.read_bytes())), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
