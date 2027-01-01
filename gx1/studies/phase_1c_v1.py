"""The four parts of phase 1C on gold, in one run: the clock of the files, moves after releases and at openings, breaks of a level, and the next 1 to 5 days. Statistics only.

    python -m gx1.studies.phase_1c_v1 --rehearse           counts, and how often the answers cry wolf. Nothing of what is asked is told
    python -m gx1.studies.phase_1c_v1 --coins 3            all but the clock on gold where a coin has chosen the side of every bar: how many answers are CLEAR with nothing to find, four at a time
    python -m gx1.studies.phase_1c_v1 --out NEW_FOLDER     the one run

When the clocks do not agree, the run stops before anything else is counted. `clock_check_v1`, `range_anatomy_v1`, `break_race_v1` and `multi_day_v1` say what each part measures. The plan is docs/PHASE_1C_V1.md.
Nothing here is an order, a stop, a target, a size or a cost. Prices end 30 June 2026.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import time

from gx1.data import SEALED_FROM, checked, gold, need, outside
from gx1.gbdt import data
from gx1.studies import big_moves_v1 as moves
from gx1.studies import break_race_v1 as race
from gx1.studies import clock_check_v1 as clock
from gx1.studies import multi_day_v1 as multi
from gx1.studies import range_anatomy_v1 as anatomy


def coin_market(seed):
    """How many answers about the shape are CLEAR, and what is found over days. Nothing is said of sizes: a coin does not change those."""
    bars, events = moves.coin_bars(data.load(SEALED_FROM, "2010-01-01"), seed), outside.events()
    a = anatomy.study(bars, events)[2]
    b = race.study(*race.prepare(bars, events))[1]
    a, b = a[a.MAIN & (a.epoch == anatomy.TOGETHER) & (a.against == "COIN")], b[b.MAIN & (b.epoch == anatomy.TOGETHER) & (b.against != "ORDINARY")]
    found = multi.study(bars, shifts=1000)[2]
    return dict(releases=f"{int((a.CLEAR != 0).sum())} of {len(a)}", breaks=f"{int((b.CLEAR != 0).sum())} of {len(b)}", days={k: found[k] for k in ("stable", "best", "ceiling")})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rehearse", action="store_true")
    parser.add_argument("--coins", type=int, default=0, help="this many coin markets")
    parser.add_argument("--first", type=int, default=0, help="first seed of --coins")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if sum(map(bool, (a.rehearse, a.coins, a.out))) != 1:
        parser.error("choose one of --rehearse, --coins and --out")
    began = time.time()
    if a.out:
        a.out.mkdir()
    if a.coins:
        seeds = range(a.first, a.first + a.coins)
        with ProcessPoolExecutor(min(4, a.coins), get_context("spawn")) as pool:
            for seed, v in zip(seeds, pool.map(coin_market, seeds)):
                print(seed, json.dumps(v), round(time.time() - began), flush=True)
        return
    bars, events = data.load(SEALED_FROM, "2010-01-01"), outside.events()
    need(bars.time.iloc[-1] < SEALED_FROM, "SEALED_PRICES")
    def spent(what):
        print(what, "seconds", round(time.time() - began), flush=True)
    spent(f"bars {len(bars)} last {bars.time.iloc[-1]}")
    if a.rehearse:
        s, path, there, lost, every = anatomy.prepare(bars, events)
        print(anatomy.count(s, every, lost).to_string(), *anatomy.wolf(s, anatomy.measure(path, there), 150), sep="\n")
        spent("releases")
        s, path, there = race.prepare(bars, events)
        print(s.groupby(["level", "window", "epoch"], sort=False).size().unstack(fill_value=0).to_string(), *race.wolf(s, path, there), sep="\n", flush=True)
        spent("breaks")
        print(*(v.to_string() if hasattr(v, "to_string") else v for v in multi.rehearse(bars)), sep="\n")
        spent("days")
        return
    table, odd, link, passed = clock.study(gold.minutes(), bars, outside.notes(), events)
    table.to_csv(a.out / "CLOCK_RELEASES.csv", index=False)
    link.to_csv(a.out / "CLOCK_NOTE.csv", index=False)
    spent(f"clock PASSED {passed}")
    def write(result):
        (a.out / "RESULT.json").write_text(json.dumps(result | dict(source=checked.code(), seconds=round(time.time() - began)), indent=1) + "\n")
    checked_clock = dict(PASSED=passed) | odd
    if not passed:
        write(dict(STOPPED="the clocks do not agree, and nothing else is counted", plan=[clock.__doc__], clock=checked_clock))
        return
    count, numbers, answers, windows = anatomy.study(bars, events)
    numbers.to_csv(a.out / "RELEASES.csv", index=False)
    answers.to_csv(a.out / "RELEASES_ANSWERS.csv", index=False)
    def named(t):
        return t.assign(epoch=t.epoch.map(dict(enumerate(anatomy.EPOCHS))))
    named(windows[~windows.group.str.startswith("ORDINARY")]).to_csv(a.out / "RELEASES_WINDOWS.csv.gz", index=False)
    spent("releases")
    breaks, race_answers, each = race.study(*race.prepare(bars, events))
    breaks.to_csv(a.out / "BREAKS.csv", index=False)
    race_answers.to_csv(a.out / "BREAKS_ANSWERS.csv", index=False)
    named(each).to_csv(a.out / "BREAKS_WINDOWS.csv.gz", index=False)
    spent("breaks")
    cells, verdicts, found = multi.study(bars)
    cells.to_csv(a.out / "DAYS.csv", index=False)
    verdicts.to_csv(a.out / "DAYS_ANSWERS.csv", index=False)
    spent("days")
    def told(t, keys):
        return t[t.MAIN & (t.CLEAR != 0) & (t.epoch == anatomy.TOGETHER)][[*keys, "question", "against", "CLEAR"]].to_dict("records")
    write(dict(plan=[m.__doc__ for m in (clock, anatomy, race, multi)], clock=checked_clock, starts=json.loads(count.to_json(orient="index")), releases_clear=told(answers, ["group"]), breaks_clear=told(race_answers, ["level", "window", "minutes"]), days=found))
    spent("all")


if __name__ == "__main__":
    main()