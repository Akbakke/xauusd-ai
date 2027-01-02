"""Can a model tell when gold will go far and one way only within the hour, when far is measured on a steady ruler and releases have chances of their own? Size, never a direction, a trade or money.

    python -m gx1.studies.phase_1d_v2 --trees FOLDER                           learns TABLE, RULE, CLOCK and TREES, test years 2010 to June 2026. Nothing of how good they are is told
    ... gx1.audit.long_history_networks_v1 --kind steady --device cuda --out-dir FOLDER/NET_<seed> --years 2010-2026 --seed <seed>     the network, through the guard of the graphics card
    python -m gx1.studies.phase_1d_v2 --score FOLDER                           the answers, once, from TREES.npz and the three networks
    python -m gx1.studies.phase_1d_v2 --null SEED --trees FOLDER               every week has the outcomes of another week: there is nothing to find but the clock
    --years 2012-2014                                                          only these test years, and no price from the year after them

The plan and its demands are docs/PHASE_1D_V2.md. What the words mean is in the modules: clean_expansion (labels), unrest_v1, steady_expansion, expansion_tcn_v1 and expansion_score_v1.

MODEL   the mean of TREES and NET, its chances put right, then moved for releases. Every other model is treated the same way
PLAIN   MODEL before its chances were moved for releases
V1      the finished forecasts of BLEND in PHASE_1D_V1, which learned on the H1 ATR of now. They are told how high it is against the ruler, and their chances are put right for the question asked here
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.data import checked, need, outside
from gx1.labels import clean_expansion as label
from gx1.models import clean_expansion as trees, steady_expansion as steady
from gx1.studies import expansion_score_v1 as score, phase_1d_v1 as first

BEFORE = Path("/home/andre2/GX1_RUNS/PHASE_1D_V1_20270101_001")
SHA = {"TREES.npz": "8b0d96039db1f687040b92f94da46c027968b3535fdb0fe32ee9171f6703d812", "NET_1/NET_1.npz": "535360540fc910ad8217ce5102f2e71be65bc1f36aeb575636181e677434f2dc", "NET_2/NET_2.npz": "0f5533a2207df693749f27801111b1839f83de7d8aa804cb5db4c1c3b17e276c", "NET_3/NET_3.npz": "f39c10256eed304e985192e4a8da7c89209fbf10fc9bd34181eb8e4996a43f0e"}
QUESTIONS = {"1a": ("MODEL", "CLOCK"), "1b": ("MODEL", "TABLE"), "7": ("MODEL", "TREES"), "8": ("MODEL", "V1"), "9": ("MODEL", "RULE")}  # asked with LIFT
SHOWN = (("TREES", "CLOCK"), ("TREES", "TABLE"), ("NET", "CLOCK"), ("NET", "TABLE"), ("RULE", "CLOCK"), ("RULE", "TABLE"), ("TREES", "RULE"), ("V1", "CLOCK"), ("MODEL", "PLAIN"))  # compared too, and no demand rests on them
ALONE = ("RELEASE", "AFTER5", "BEFORE30", "ANY_RELEASE")  # sets with too few releases for a verdict
NEW = score.EPOCHS[1:]
POOR = trees.FIRST + 1  # the chances of this year and the one before were put right on few months, and no move for releases is learned from them


def learn(out, years, null, processes):
    """TREES.npz: the raw forecasts of every start, and the lines of `rows` they belong to."""
    began = time.time()
    t = steady.ready(first.until(years))
    rows, x = t.rows, t.x
    print("loaded", len(rows), "starts, seconds", round(time.time() - began), flush=True)
    if null is not None:
        rows = label.swapped(t.rows, null)
        x = t.x[t.rows["at"].isin(rows["at"]).to_numpy()].reset_index(drop=True)
    source = checked.code()
    scores, sizes, notes = trees.walk(rows, x, None, years, processes, steady.one_fold, steady.shared(rows, x))
    np.savez(out / "TREES.npz", at=rows["at"], **{f"score {k}": v for k, v in scores.items()}, **{f"size {k}": v for k, v in sizes.items()})
    (out / "TREES.json").write_text(json.dumps(dict(plan=steady.__doc__, years=[years[0], years[-1]], null=null, how=trees.HOW, sets=steady.SETS, notes=notes, source=source, seconds=round(time.time() - began)), indent=1) + "\n")


def forecasts(out, rows, source):
    raw, sizes = first.forecasts(out, rows, True, source, "TREES")
    need({*raw} == {"TABLE", "RULE", "CLOCK", "TREES", "TCN", "BLEND"}, "MODELS_DIFFER")
    for kind in (raw, sizes):
        kind["NET"], kind["MODEL"] = kind.pop("TCN"), kind.pop("BLEND")
    for name, sha in SHA.items():
        checked.raw(BEFORE / name, sha)
    at = np.load(BEFORE / "TREES.npz")["at"]
    where = np.minimum(np.searchsorted(at, rows["at"]), len(at) - 1)
    need(np.array_equal(at[where], rows["at"]), "ROWS_THAT_V1_NEVER_SAW")
    raw["V1"] = first.forecasts(BEFORE, pd.DataFrame(dict(at=at)))[0]["BLEND"][where]
    return raw, sizes


def on_the_ruler(raw, over, clean, year):
    """V1 told how high the H1 ATR is against the ruler, which is known at T: a line, bent for that number, learned like score.calibrated on its own forecasts of the up to three years before."""
    clean, year, out = np.asarray(clean, float), np.asarray(year), np.asarray(raw, float).copy()
    z, told = np.c_[np.ones(len(out)), out, over, over**2], np.isfinite(out) & (year >= trees.FIRST)
    for y in np.unique(year[told]):
        now, past = told & (year == y), told & (year < y) & (year >= y - score.BACK)
        if past.any():
            out[now] = z[now] @ steady.fitted(z[past], clean[past])
    return out


def sets(rows, releases):
    """Those of the score, and the hours with a release later in the window, which REST does not hold, and all that have to do with one."""
    out = score.sets(rows, releases)
    now, due = (pd.DatetimeIndex(t).as_unit("ns").asi8 for t in (rows.time, releases))
    due = np.sort(due)
    need((np.diff(now) > 0).all(), "ROWS_IN_ORDER")
    later = np.searchsorted(due, now + 60 * 60 * 10**9, "left") > np.searchsorted(due, now, "right")
    out["BEFORE30"] = out["ALL60"] & later & ~out["RELEASE"]
    return out | dict(REST=out["REST"] & ~later, ANY_RELEASE=out["RELEASE"] | out["AFTER5"] | out["BEFORE30"])


def by_release(rows, chance, kind):
    """What was promised and what came at each kind of release, by epoch and in the new epochs together. A window with two kinds stands under both."""
    out, epoch, clean = [], rows.epoch.to_numpy(), rows.clean.to_numpy(float)
    names = [(p, k) for p in steady.PHASES for k in ("any", )] + [(p, k) for p in steady.PHASES for k in outside.EVENTS]
    hour = (rows["bars"] == label.LONG).to_numpy()
    for (phase, event), on in zip(names, kind.T > 0):
        on = on & (hour != (phase == "AFTER"))
        for name, e in (*((n, (k,)) for k, n in enumerate(score.EPOCHS)), ("2022-2026H1", (1, 2))):
            at = np.flatnonzero(on & np.isin(epoch, e))
            out.append(dict(phase=phase, event=event, epoch=name, rows=len(at), clean=int(clean[at].sum()), came=clean[at].mean() if len(at) else np.nan, **{m: c[at].mean() if len(at) else np.nan for m, c in chance.items()}))
    return pd.DataFrame(out)


def judge(out, rows, raw, sizes, coin, releases, kind):
    """Every table and the answers. Each question but 5 is asked with single weeks and with eight weeks drawn together, and ANSWER is what both say."""
    chance = {k: score.calibrated(v, rows.clean, rows.year, trees.FIRST) for k, v in raw.items()}
    unmoved = chance
    chance = {k: steady.released(v, rows.clean, rows.year, kind, POOR) for k, v in chance.items()} | dict(PLAIN=unmoved["MODEL"])
    log_size = np.log(rows["size"].where(rows["size"] > 0)).to_numpy()
    large = {k: score.shifted(v, log_size, rows.year) for k, v in sizes.items()}
    every = sets(rows, releases)
    pairs = [(n, *q) for n, q in QUESTIONS.items()] + [("", *q) for q in SHOWN]
    hour, found, tables = every["ALL60"], {}, {}
    own = {k: np.where(hour, v, np.nan) for k, v in chance.items()}  # tops among the hours only
    together = rows.assign(epoch=np.where(rows.epoch >= 1, 1, -1))  # 2022 to June 2026 as one
    for block in (1, first.BLOCK):
        d, s = score.judged(rows, chance, every, block=block), score.sized(rows, large, every, block=block)
        held, size_held = (pd.concat([score.against(one, two, v).assign(question=n) for n, one, two in asked], ignore_index=True) for v, asked in
                           ((d, pairs), (s, [("10", "MODEL", "CLOCK"), ("", "TREES", "CLOCK"), ("", "NET", "CLOCK")])))
        held.loc[held.number.str.startswith("live"), "side"] = np.nan  # the limit of last year calls unlike many hours for each model
        for t in (held, size_held):
            t.loc[t.set.isin(ALONE), "verdict"] = np.nan
        two = score.judged(together, {k: chance[k] for k in ("MODEL", "PLAIN", "CLOCK", "TABLE")}, {"ANY_RELEASE": every["ANY_RELEASE"]}, block=block)
        release = score.against("MODEL", "PLAIN", two).query("epoch == @NEW[0] and number in ('auc', 'brier')").drop(columns="verdict").assign(epoch="2022-2026H1")
        release_page = score.page(two).query("epoch == @NEW[0]").assign(epoch="2022-2026H1")
        against_coin = pd.concat([score.against_coin(score.top(own[m], share, rows.epoch), rows.clean, coin, rows.week, rows.epoch, block=block, every=hour & np.isfinite(own[m])).assign(model=m, share=share)
                                  for m in chance for share in (*score.SHARES, 1.0)], ignore_index=True)
        price = score.in_price(rows.assign(ruler=1.0), own, block=block)  # the size is in the ruler already, so STEADY is SIZE
        verdict = {n: first.lift(held, n) for n in QUESTIONS}
        for n, v in verdict.items():
            held.loc[(held.question == n) & (held.set == "ALL60"), "verdict"] = v
        verdict["2"] = int(all(first.signals([held], n) for n in ("1a", "1b")))
        verdict["3"] = int((price[(price.model == "MODEL") & (price.share == 0.1) & price.epoch.isin(NEW)].steady_gap_low > 0).all())
        eight = against_coin[(against_coin.model == "MODEL") & (against_coin.share == 0.1) & against_coin.epoch.isin(NEW)]
        verdict["4"] = int((eight[["side", "beyond_side"]] == 1).all(axis=None)) - int((eight.side == -1).all())
        word = release_page.set_index("model").loc["MODEL"]
        each = held[(held.one == "MODEL") & (held.two == "PLAIN") & (held.set == "ANY_RELEASE") & (held.number == "brier") & held.epoch.isin(NEW)]
        verdict["6"] = int(release.set_index("number").side["brier"] == 1 and (each.gap > 0).all() and abs(word["gap"]) <= first.NEAR * word.base)
        verdict["10"] = int(size_held[(size_held.question == "10") & (size_held.set == "ALL60")].verdict.iloc[0])
        found[f"weeks drawn {block} at a time"] = {n: verdict[n] for n in ("1a", "1b", "2", "3", "4", "6", "7", "8", "9", "10")}
        tables[block] = dict(PAGE=score.page(d), AGAINST=held, SIZE_PAGE=score.page(s), SIZE_AGAINST=size_held, COIN=against_coin, IN_PRICE=price, RELEASES_TOGETHER=release, RELEASES_TOGETHER_PAGE=release_page)
    for block, suffix in ((1, ""), (first.BLOCK, f"_{first.BLOCK}_WEEKS")):
        for name, t in tables[block].items():
            t.to_csv(out / f"{name}{suffix}.csv", index=False)
    by_release(rows, chance, kind).to_csv(out / "BY_RELEASE.csv", index=False)
    score.reliability(rows, chance, {k: every[k] for k in ("ALL60", *ALONE)}).to_csv(out / "RELIABILITY.csv", index=False)
    score.inside_large(rows, chance).to_csv(out / "INSIDE_LARGE.csv", index=False)
    pd.concat([score.makeup(own[m], rows, share).assign(model=m, share=share) for m in chance for share in score.SHARES], ignore_index=True).to_csv(out / "MAKEUP.csv", index=False)
    known = {m: np.nan_to_num(score.top_before(c, rows.year, 0.1)) for m, c in own.items()}  # the top as it could have been used: over the limit of the year before
    pd.concat([score.against_coin(w, rows.clean, coin, rows.week, rows.epoch, every=hour & np.isfinite(own[m])).assign(model=m) for m, w in known.items()], ignore_index=True).to_csv(out / "COIN_LIVE.csv", index=False)
    bare = score.judged(rows, {k: unmoved[k] for k in ("MODEL", "CLOCK", "TABLE", "RULE")}, {"ALL60": hour})  # no model moved for releases
    pd.concat([score.against("MODEL", k, bare) for k in ("CLOCK", "TABLE", "RULE")], ignore_index=True).drop(columns="verdict").to_csv(out / "AGAINST_UNMOVED.csv", index=False)
    score.by_year(rows, own).to_csv(out / "BY_YEAR.csv", index=False)
    late = score.judged(rows.assign(epoch=rows.epoch.where(rows.year != trees.FIRST + 1, -1)), chance, {"ALL60": hour})  # 2011 was told by models that had seen a few months
    early = pd.concat([score.against(one, two, late).assign(question=n) for n, one, two in pairs], ignore_index=True).query("epoch == @score.EPOCHS[0]").drop(columns="verdict")
    early.assign(side=early.side.where(~early.number.str.startswith("live"))).to_csv(out / "AGAINST_FROM_2012.csv", index=False)
    word, lines = first.keeps_its_word(tables[1]["PAGE"], "MODEL")
    one, two = found.values()
    both = {n: v if v == two[n] else 0 for n, v in one.items()} | {"5": int(word)}
    return dict(MAIN=found, ANSWER=both, PASSED=bool(all(both[n] == 1 for n in ("1a", "1b", "2", "3"))), QUESTION_5=dict(kept=word, **lines),
                SIGNALS={n: first.signals([tables[b]["AGAINST"] for b in tables], n) for n in QUESTIONS},
                gaps={f"{one} - {two}": first.told(tables[1]["AGAINST"].query("one == @one and two == @two")) for _, one, two in pairs}, gaps_size=first.told(tables[1]["SIZE_AGAINST"].query("question == '10'")))


def answer(out, years, null):
    began = time.time()
    source = checked.code()
    t = steady.ready(first.until(years))
    rows, kind, over = t.rows, steady.kinds(t.rows, t.x), np.nan_to_num(t.x.h1_vs_20d.to_numpy(float))
    coin = label.coin(*label.paths(t.bars, t.atr, rows))[0]
    if null is not None:
        mixed = label.swapped(rows, null)
        left = rows["at"].isin(mixed["at"]).to_numpy()
        kind, over, coin, rows = kind[left], over[left], np.full(len(mixed), np.nan), mixed  # the coin belongs to the bars, and these outcomes do not
    print("loaded, seconds", round(time.time() - began), flush=True)
    raw, sizes = forecasts(out, rows, source)
    asked = rows.year.isin(years).to_numpy()
    need(all(np.isfinite(v[asked]).all() for v in (*raw.values(), *sizes.values())), "A_FORECAST_IS_MISSING")
    raw = {k: np.where(asked, v, np.nan) for k, v in raw.items()}  # V1 has every year
    raw["V1"] = on_the_ruler(raw["V1"], over, rows.clean, rows.year)
    result = judge(out, rows, raw, sizes, coin, outside.events().release_utc.unique(), kind)
    (out / "RESULT.json").write_text(json.dumps(dict(plan=[__doc__, steady.__doc__, score.__doc__, label.__doc__], years=[years[0], years[-1]], null=null, questions=QUESTIONS, **result, source=source, seconds=round(time.time() - began)), indent=1) + "\n")
    print(json.dumps(result["ANSWER"]), "passed", result["PASSED"], "seconds", round(time.time() - began), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trees", type=Path, help="a new folder")
    parser.add_argument("--score", type=Path, help="the folder with the forecasts")
    parser.add_argument("--null", type=int, help="seed of the swapped weeks")
    parser.add_argument("--years", default=f"{trees.FIRST}-{trees.LAST}")
    parser.add_argument("--processes", type=int, default=7)
    a = parser.parse_args()
    if (a.trees is None) == (a.score is None):
        parser.error("choose one of --trees and --score")
    start, last = map(int, a.years.split("-"))
    years = range(start, last + 1)
    if a.trees:
        a.trees.mkdir()
        learn(a.trees, years, a.null, a.processes)
    else:
        need(not (a.score / "RESULT.json").exists(), "ALREADY_ANSWERED")
        answer(a.score, years, a.null)


if __name__ == "__main__":
    main()
