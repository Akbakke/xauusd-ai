"""Can a model tell when gold will go far and one way only within the hour? Phase 1D: a chance of size, never a direction, a trade or money.

    python -m gx1.studies.phase_1d_v1 --trees FOLDER                           learns the trees, test years 2010 to June 2026. Nothing of how good they are is told
    ... gx1.audit.long_history_networks_v1 --kind expansion --device cuda --out-dir FOLDER/NET_<seed> --years 2010-2026 --seed <seed>     the network, through the guard of the graphics card
    python -m gx1.studies.phase_1d_v1 --score FOLDER                           the answers, once, from TREES.npz and the three networks
    python -m gx1.studies.phase_1d_v1 --null SEED --trees FOLDER               every week has the outcomes of another week: there is nothing to find but the clock
    --years 2012-2014                                                          only these test years, and no price from the year after them
    --without-network                                                          answers without the three networks, for trials. The one run stops when they are not there

The plan and its demands are docs/PHASE_1D_V1.md. What the words mean is in the modules: clean_expansion (labels), unrest_v1, regime_hmm, clean_expansion (models), expansion_tcn_v1 and expansion_score_v1.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.data import SEALED_FROM, checked, need, outside
from gx1.features import unrest_v1
from gx1.labels import clean_expansion as label
from gx1.models import clean_expansion as trees
from gx1.studies import expansion_score_v1 as score

NETS = (1, 2, 3)
ALONE, SIZED = ("RELEASE", "AFTER5"), ("CLOCK", "FULL", "TCN", "BLEND")  # sets with too few releases for a verdict, and the models that tell a size
BLOCK = 8  # weeks drawn together in the second look at every main question
LEAST = 0.002  # of AUC. A smaller gap is no LIFT or WORSE here: the same model with other seeds differed by up to 0.001 in single years
SLOPE, NEAR = (0.8, 1.25), 0.2  # question 7: how steep the line may be, and how far the mean chance may be from what came, as a share of it
QUESTIONS = {"1a": ("FULL", "CLOCK"), "1b": ("FULL", "TABLE"), "2a": ("HMM", "CLOCK"), "2b": ("HMM", "TABLE"), "3a": ("VOL", "CLOCK"), "3b": ("VOL", "TABLE"), "4": ("FULL", "NO_HMM"), "5": ("FULL", "NO_CROSS"), "6": ("BLEND", "FULL")}
SHOWN = (("TCN", "CLOCK"), ("TCN", "TABLE"), ("TCN", "FULL"), ("BLEND", "CLOCK"), ("BLEND", "TABLE"), ("FULL", "MEMORY"), ("VOL", "MEMORY"), ("MEMORY", "CLOCK"))  # compared too, and no demand rests on them


def until(years):
    return min(pd.Timestamp(f"{years[-1] + 1}-01-01", tz="UTC"), SEALED_FROM)


def learn(out, years, null, processes):
    """TREES.npz: the raw forecasts of every start, and the lines of `rows` they belong to."""
    began = time.time()
    t = trees.ready(until(years))
    rows, x = t.rows, t.x
    print("loaded", len(rows), "starts, seconds", round(time.time() - began), flush=True)
    if null is not None:  # fields of the real market, outcomes of another week. Fields made from those outcomes would know the week that was borrowed
        rows = label.swapped(t.rows, null)
        x = t.x[t.rows["at"].isin(rows["at"]).to_numpy()].reset_index(drop=True)
    source = checked.code()
    scores, sizes, notes = trees.walk(rows, x, t.hours, years, processes)
    np.savez(out / "TREES.npz", at=rows["at"], **{f"score {k}": v for k, v in scores.items()}, **{f"size {k}": v for k, v in sizes.items()})
    (out / "TREES.json").write_text(json.dumps(dict(plan=trees.__doc__, years=[years[0], years[-1]], null=null, how=trees.HOW, sets=trees.SETS, notes=notes, source=source, seconds=round(time.time() - began)), indent=1) + "\n")


def forecasts(out, rows, network=True, source=None, main="FULL"):
    """Raw scores and sizes of every model, one per line of `rows`. A network is the mean of its seeds, and BLEND the mean of `main` and the network.
    `source` is the code that asks. Labels, fields and models must be those of the forecasts, while the score itself may be another."""
    t = np.load(out / "TREES.npz")
    need(np.array_equal(t["at"], rows["at"]), "TREES_OF_OTHER_ROWS")
    raw, sizes = ({k.split(" ", 1)[1]: t[k].astype(float) for k in t.files if k.startswith(kind)} for kind in ("score ", "size "))
    nets = [np.load(out / f"NET_{s}/NET_{s}.npz") for s in NETS if (out / f"NET_{s}").is_dir()]
    of = json.loads((out / "TREES.json").read_text())["source"]
    same = lambda other: all(of[k] == other[k] for k in of.keys() & other.keys() if not k.startswith("studies/"))  # noqa: E731
    need(same(source or {}), "FORECASTS_OF_OTHER_CODE")
    if network or nets:
        need(len(nets) == len(NETS) and all(np.array_equal(n["at"], rows["at"]) for n in nets), "NETS_OF_OTHER_ROWS")
        need(all(same(json.loads((out / f"NET_{s}/NET_{s}.json").read_text())["source"]) for s in NETS), "STEPS_OF_DIFFERENT_CODE")
        raw["TCN"], sizes["TCN"] = (np.mean([n[k] for n in nets], 0, dtype=float) for k in ("score", "size"))
        raw["BLEND"], sizes["BLEND"] = (raw[main] + raw["TCN"]) / 2, (sizes[main] + sizes["TCN"]) / 2
    return raw, sizes


def told(t, name="ALL60"):
    """The lines of `against` of one set, by epoch and number."""
    t = t[t.set == name]
    return {e: {r.number: [round(float(v), 5) for v in (r.gap, r.low, r.high)] for r in g.itertuples()} for e, g in t.groupby("epoch", sort=False)}


def keeps_its_word(page, model):
    """Question 7, for one model on ALL60: is the line from promised to seen near one, and is the mean near what came, in both new epochs?"""
    p = page[(page.set == "ALL60") & (page.model == model) & page.epoch.isin(score.EPOCHS[1:])]
    return bool((p.slope.between(*SLOPE) & ((p["gap"] / p.base).abs() <= NEAR)).all()), {r.epoch: dict(slope=r.slope, slope_95=[r.slope_low, r.slope_high], promised=r.mean, seen=r.base) for r in p.itertuples()}


def lift(held, question):
    """The verdict of one question on ALL60, and 0 when a gap in AUC is smaller than LEAST in one of the new epochs."""
    t = held[(held.question == question) & (held.set == "ALL60")]
    gap = t[(t.number == "auc") & t.epoch.isin(score.EPOCHS[1:])].gap
    return int(t.verdict.iloc[0]) * int((gap.abs() >= LEAST).all())


def signals(tables, question):
    """Is the gap in the top 10 percent over zero in both new epochs, with single weeks and with eight together? If not, a LIFT is better chances but not shown to be better signals."""
    return all((t[(t.question == question) & (t.set == "ALL60") & (t.number == "top10") & t.epoch.isin(score.EPOCHS[1:])].side == 1).all() for t in tables)


def judge(out, rows, raw, sizes, coin, releases):
    """Every table and the answers. Each main question but 7 is asked with single weeks and with eight weeks drawn together, and ANSWER is what both say."""
    chance = {k: score.calibrated(v, rows.clean, rows.year, trees.FIRST) for k, v in raw.items()}
    log_size = np.log(rows["size"].where(rows["size"] > 0)).to_numpy()
    large = {k: score.shifted(v, log_size, rows.year) for k, v in sizes.items()}
    sets = score.sets(rows, releases)
    pairs = [(n, *q) for n, q in QUESTIONS.items() if q[0] in chance] + [("", *q) for q in SHOWN if q[0] in chance]
    hour, found, tables = sets["ALL60"], {}, {}
    own = {k: np.where(hour, v, np.nan) for k, v in chance.items()}  # tops among the hours only
    for block in (1, BLOCK):
        d, s = score.judged(rows, chance, sets, block=block), score.sized(rows, large, sets, block=block)
        held, size_held = (pd.concat([score.against(one, two, v).assign(question=n) for n, one, two in asked], ignore_index=True) for v, asked in
                           ((d, pairs), (s, [("9", "FULL", "CLOCK"), *[("", m, "CLOCK") for m in SIZED[2:] if m in large]])))
        held.loc[held.number.str.startswith("live"), "side"] = np.nan  # the limit of last year calls unlike many hours for each model
        for t in (held, size_held):
            t.loc[t.set.isin(ALONE), "verdict"] = np.nan
        page, size_page = score.page(d), score.page(s)
        against_coin = pd.concat([score.against_coin(score.top(own[m], share, rows.epoch), rows.clean, coin, rows.week, rows.epoch, block=block, every=hour & np.isfinite(own[m])).assign(model=m, share=share)
                                  for m in chance for share in (*score.SHARES, 1.0)], ignore_index=True)
        verdict = {n: lift(held, n) for n, *_ in pairs if n}
        for n, v in verdict.items():
            held.loc[(held.question == n) & (held.set == "ALL60"), "verdict"] = v
        eight = against_coin[(against_coin.model == "FULL") & (against_coin.share == 0.1) & against_coin.epoch.isin(score.EPOCHS[1:])]
        verdict |= {"8": int((eight[["side", "beyond_side"]] == 1).all(axis=None)) - int((eight.side == -1).all()), "9": int(size_held[(size_held.question == "9") & (size_held.set == "ALL60")].verdict.iloc[0])}
        found[f"weeks drawn {block} at a time"] = verdict
        tables[block] = dict(PAGE=page, AGAINST=held, SIZE_PAGE=size_page, SIZE_AGAINST=size_held, COIN=against_coin)
    for block, suffix in ((1, ""), (BLOCK, f"_{BLOCK}_WEEKS")):
        for name, t in tables[block].items():
            t.to_csv(out / f"{name}{suffix}.csv", index=False)
    score.reliability(rows, chance, {k: sets[k] for k in ("ALL60", *ALONE)}).to_csv(out / "RELIABILITY.csv", index=False)
    score.inside_large(rows, chance).to_csv(out / "INSIDE_LARGE.csv", index=False)
    pd.concat([score.makeup(own[m], rows, share).assign(model=m, share=share) for m in chance for share in score.SHARES], ignore_index=True).to_csv(out / "MAKEUP.csv", index=False)
    known = {m: np.nan_to_num(score.top_before(c, rows.year, 0.1)) for m, c in own.items()}  # the top as it could have been used: over the limit of the year before
    pd.concat([score.against_coin(w, rows.clean, coin, rows.week, rows.epoch, every=hour & np.isfinite(own[m])).assign(model=m) for m, w in known.items()], ignore_index=True).to_csv(out / "COIN_LIVE.csv", index=False)
    score.by_year(rows, own).to_csv(out / "BY_YEAR.csv", index=False)
    score.in_price(rows, own).to_csv(out / "IN_PRICE.csv", index=False)
    late = score.judged(rows.assign(epoch=rows.epoch.where(rows.year != trees.FIRST + 1, -1)), chance, {"ALL60": hour})  # 2011 was told by models that had seen a few months
    early = pd.concat([score.against(one, two, late).assign(question=n) for n, one, two in pairs], ignore_index=True).query("epoch == @score.EPOCHS[0]").drop(columns="verdict")
    early.assign(side=early.side.where(~early.number.str.startswith("live"))).to_csv(out / "AGAINST_FROM_2012.csv", index=False)
    steady = ((rows.dominant * rows.ruler >= label.FAR) & (rows.opposite * rows.ruler < label.NEAR)).astype(float)  # the same demand in the mean H1 ATR of 20 days
    still = score.judged(rows.assign(clean=steady), chance, {"ALL60": hour})
    score.page(still)[["epoch", "model", "rows", "base", "auc", "auc_low", "auc_high", "top10", "top20"]].to_csv(out / "STEADY_RULER.csv", index=False)
    pd.concat([score.against(one, two, still).assign(question=n) for n, one, two in pairs], ignore_index=True).query("number in ('auc', 'top10', 'top20')").drop(columns="verdict").to_csv(out / "STEADY_RULER_AGAINST.csv", index=False)
    word, lines = keeps_its_word(tables[1]["PAGE"], "FULL")
    one, two = found.values()
    both = {n: v if v == two[n] else 0 for n, v in one.items()}
    eight = {b: tables[b]["COIN"].query("model == 'FULL' and share == 0.1").set_index("epoch") for b in tables}
    return dict(MAIN=found, ANSWER=both, PASSED=bool(both["1a"] == 1 == both["1b"]), SIGNALS={n: signals([tables[b]["AGAINST"] for b in tables], n) for n, *_ in pairs if n}, QUESTION_7=dict(kept=word, **lines), QUESTION_8={f"weeks drawn {b} at a time": t.drop(columns=["model", "share"]).to_dict("index") for b, t in eight.items()},
                gaps={f"{one} - {two}": told(tables[1]["AGAINST"].query("one == @one and two == @two")) for _, one, two in pairs}, gaps_size=told(tables[1]["SIZE_AGAINST"].query("question == '9'")))


def answer(out, years, null, network):
    began = time.time()
    source = checked.code()
    bars = trees.data.load(until(years), trees.SINCE)
    atr = trees.data.atr(bars)
    rows = label.rows(bars, atr)
    last = rows["at"].to_numpy() - 1
    rows["ruler"] = (atr / pd.Series(atr).rolling(unrest_v1.USUAL, min_periods=unrest_v1.USUAL // 2).mean().to_numpy())[last]  # the H1 ATR that was known, over its mean of 20 days
    coin = label.coin(*label.paths(bars, atr, rows))[0]
    if null is not None:
        mixed = label.swapped(rows, null)
        coin, rows = np.full(len(mixed), np.nan), mixed  # the coin belongs to the bars, and these outcomes do not
    print("loaded, seconds", round(time.time() - began), flush=True)
    raw, sizes = forecasts(out, rows, network, source)
    asked = rows.year.isin(years).to_numpy()
    need(all(np.isfinite(v[asked]).all() for v in (*raw.values(), *sizes.values())), "A_FORECAST_IS_MISSING")
    result = judge(out, rows, raw, sizes, coin, outside.events().release_utc.unique())
    (out / "RESULT.json").write_text(json.dumps(dict(plan=[__doc__, score.__doc__, label.__doc__], years=[years[0], years[-1]], null=null, network=network, questions=QUESTIONS, **result, source=source, seconds=round(time.time() - began)), indent=1) + "\n")
    print(json.dumps(result["ANSWER"]), "passed", result["PASSED"], "seconds", round(time.time() - began), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trees", type=Path, help="a new folder")
    parser.add_argument("--score", type=Path, help="the folder with the forecasts")
    parser.add_argument("--null", type=int, help="seed of the swapped weeks")
    parser.add_argument("--without-network", action="store_true")
    parser.add_argument("--years", default=f"{trees.FIRST}-{trees.LAST}")
    parser.add_argument("--processes", type=int, default=7)
    a = parser.parse_args()
    if (a.trees is None) == (a.score is None):
        parser.error("choose one of --trees and --score")
    first, last = map(int, a.years.split("-"))
    years = range(first, last + 1)
    if a.trees:
        a.trees.mkdir()
        learn(a.trees, years, a.null, a.processes)
    else:
        need(not (a.score / "RESULT.json").exists(), "ALREADY_ANSWERED")
        answer(a.score, years, a.null, not a.without_network)


if __name__ == "__main__":
    main()
