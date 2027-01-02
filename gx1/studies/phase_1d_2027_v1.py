"""Does it hold on new prices? The models of phase_1d_v2 were learned once more, on every window that had ended by 26 June 2026 00:00 UTC, and kept. They are asked about gold from 2027 once. Size, never a direction, a trade or money.

    python -m gx1.studies.phase_1d_2027_v1 --keep FOLDER           learns TABLE, RULE, CLOCK and TREES and keeps them
    ... gx1.audit.long_history_networks_v1 --kind frozen --device cuda --out-dir FOLDER/NET_<seed> --years 2026-07-01 --seed <seed>     the networks, through the guard of the graphics card
    python -m gx1.studies.phase_1d_2027_v1 --lock FOLDER           writes LOCK.json: what puts the chances right, the limits, and the checksum of every kept file
    python -m gx1.studies.phase_1d_2027_v1 --score ANSWER          the answers, once, when the vault may be opened
    --rehearse 2024 [--kept FOLDER]                                everything as if that year were 2027: kept on 1 July the year before, and then asked about old prices that begin cold on 1 January

The plan and its demands are docs/PHASE_1D_2027_V1.md. What the words mean is in the modules: clean_expansion (labels), steady_expansion, frozen_expansion, expansion_tcn_v1 and expansion_score_v1.

PLAIN   the mean of TREES and NET, its chances put right. No model is moved for releases here
RIGHT   the line that turns a raw score into a chance, and what the quantiles of the size are moved by. Both were learned on what the same kind of model said of the up to three years before the day
        it was kept, as in every year of the walk. Nothing is learned from the new prices, not even how high the chances should be
COLD    the new prices stand alone. Every mean over the last days begins on 1 January, so nothing counts before WARM days have gone. Starts before that are made and not told
COUNTED whole weeks, from the first Monday at least WARM days after 1 January that has FULL whole trading days before it
YES     the lower end of the ordinary interval must be over half the gap, and not only over zero. Calm and wild months last longer than the weeks that are drawn, so the ordinary interval is too narrow
SAME    the code that answers must be the code that was there when the models were locked, file by file. Only the table of checksums, gx1.data.checked, may have grown since
ONCE    nothing is written before everything is worked out. Then all of it comes at once, and the folder that is there stops a second run
LIMIT   the raw score that a tenth and a fifth of the hours had passed in the last twelve months before that day. It is known before the first new price is, TOP only when the period is over
"""

import argparse
import hashlib
import importlib
from importlib import metadata
import io
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from scipy.special import expit

from gx1.data import NEW_VAULT, SEALED_FROM, checked, gold, need, outside, vault
from gx1.labels import clean_expansion as label
from gx1.models import frozen_expansion as frozen, steady_expansion as steady
from gx1.studies import expansion_score_v1 as score, phase_1d_v1 as first_run, phase_1d_v2 as walk

WALKED = Path("/home/andre2/GX1_RUNS/PHASE_1D_V2_20270102_001")  # what the same models said of each year before, when they had learned from the years before it
SHA = {"TREES.npz": "bcdd2ad571f5a2efb69312dd791e454ca63c7cdf008ab4438c338939bb6f0348", "NET_1/NET_1.npz": "1ca8327addf2c097f3b44db7eda756ec14f4b540c9a6fdd04725667f1dd2883a", "NET_2/NET_2.npz": "0aa13cf60fa9adf674df6a72a9c0e2289c04ca3bb19680be73be94a7d3879f6c", "NET_3/NET_3.npz": "670eb118731056f6f05a3710dffcceb3a3c8110f4c7a3489471e62fad695df12"}
KEPT = Path("/home/andre2/GX1_RUNS/PHASE_1D_2027_V1_MODELS")  # the checksum of its LOCK.json stands in gx1.data.checked.SHA
ANSWER = KEPT.with_name("PHASE_1D_2027_V1_ANSWER")
WARM, FULL = pd.Timedelta("66D"), 43  # the slowest fields have their first value after 43 whole trading days
FEWEST = 70  # weeks with prices. With fewer the trial is not run
BLOCKS = (1, 8)  # weeks drawn together. The first decides, and the other is shown beside it
NAMES, SIZED = ("TABLE", "RULE", "CLOCK", "TREES", "NET", "PLAIN"), ("CLOCK", "TREES", "NET", "PLAIN")
PAIRS = {"2a": ("PLAIN", "CLOCK"), "2b": ("PLAIN", "TABLE"), "7": ("PLAIN", "RULE"), "8a": ("RULE", "CLOCK"), "8b": ("RULE", "TABLE")}
SHOWN = (("TREES", "CLOCK"), ("NET", "CLOCK"), ("PLAIN", "TREES"))  # compared too, and no demand rests on them
PERIOD = score.EPOCHS[1]  # the score knows three epochs by number. All that counts here stands in the second


# What is kept


def joined(scores, sizes):
    """NET is the mean of its seeds already. PLAIN is the mean of TREES and NET."""
    scores, sizes = ({k: np.asarray(v, float) for k, v in of.items()} for of in (scores, sizes))
    return scores | dict(PLAIN=(scores["TREES"] + scores["NET"]) / 2), sizes | dict(PLAIN=(sizes["TREES"] + sizes["NET"]) / 2)


def right(rows, raw, sizes, first):
    """RIGHT and LIMIT for models that are kept on the day `first`, from what the walk said of the years before it."""
    last = first.year - (first.month == 1)
    past = (rows.year.between(last - score.BACK + 1, last) & (rows.time < first)).to_numpy()
    late = past & (rows.time >= first - pd.DateOffset(months=12)).to_numpy() & (rows["bars"] == label.LONG).to_numpy()
    clean, log_size, out = rows.clean.to_numpy(float), np.log(rows["size"].where(rows["size"] > 0)).to_numpy(), dict(first=str(first), learned_on=int(past.sum()), limit_from=int(late.sum()), line={}, shift={}, limit={})
    moved = past & np.isfinite(log_size)
    for name in NAMES:
        out["line"][name] = score.line(raw[name][past], clean[past])
        had = {s: score.top(raw[name][late], s) for s in score.SHARES}
        limit = {s: raw[name][late][h > 0].min() for s, h in had.items()}
        out["limit"][name] = {f"{100 * s:.0f}": [float(limit[s]), float(had[s][raw[name][late] == limit[s]][0])] for s in score.SHARES}
    for name in SIZED:
        out["shift"][name] = [float(np.quantile(log_size[moved] - sizes[name][moved, k], q)) for k, q in enumerate(score.QUANTILES)]
    return out


def files(folder):
    """The models: the trees, the formula and the table in one file, and three networks. With each network lies a note of how it was learned."""
    return {k: folder / k for k in ("KEPT.json", *(f"NET_{s}/FROZEN_{s}.{kind}" for s in first_run.NETS for kind in ("npz", "json")))}


def code():
    """Fingerprints of every module of gx1 that has a part in the answers. The networks are read by one that is loaded late."""
    importlib.import_module("gx1.audit.expansion_tcn_v1")
    return checked.code()


def same(of):
    """Stops when a module that is loaded now is not the one that was locked."""
    other = [k for k, v in code().items() if k != "data/checked.py" and of["source"].get(k) != v]
    need(not other, f"OTHER_CODE_THAN_LOCKED {other}")


def packages():
    return {d.metadata["Name"].lower(): d.version for d in metadata.distributions()} | dict(python=platform.python_version())


def lock(folder, first):
    """LOCK.json. Whoever asks the models later must hold its checksum."""
    kept = json.loads((folder / "KEPT.json").read_text())
    nets = [json.loads((folder / f"NET_{s}/FROZEN_{s}.json").read_text()) for s in first_run.NETS]
    need(all(pd.Timestamp(d["first" if "first" in d else "end"], tz=None if "first" in d else "UTC") == first and d["last"] == kept["last"] for d in (kept, *nets)), "KEPT_ON_OTHER_DAYS")
    source = code()
    other = [k for d in (kept, *nets) for k, v in d["source"].items() if source.get(k, v) != v]
    need(not other, f"LEARNED_WITH_OTHER_CODE {sorted(set(other))}")
    for name, sha in SHA.items():
        checked.raw(WALKED / name, sha)
    rows = steady.ready(SEALED_FROM).rows
    raw, sizes = first_run.forecasts(WALKED, rows, True, None, "TREES")
    for of in (raw, sizes):
        of["NET"] = of.pop("TCN")
    raw, sizes = joined({k: raw[k] for k in NAMES if k != "PLAIN"}, {k: sizes[k] for k in SIZED if k != "PLAIN"})
    text = json.dumps(dict(plan=__doc__, **right(rows, raw, sizes, first), files={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files(folder).items()}, source=code(), packages=packages()), indent=1) + "\n"
    with open(folder / "LOCK.json", "x") as handle:
        handle.write(text)
    print("LOCK.json", hashlib.sha256(text.encode()).hexdigest(), flush=True)


# What they say


def told(folder, of, ready):
    """(raw scores, chances, quantiles of log(size)) of every start, from the kept files alone. `of` is LOCK.json."""
    data = {k: checked.raw(p, of["files"][k]) for k, p in files(folder).items()}
    scores, sizes = frozen.tell(json.loads(data["KEPT.json"]), ready.rows, ready.x)
    nets = [from_net(data[f"NET_{s}/FROZEN_{s}.npz"], ready) for s in first_run.NETS]
    scores["NET"], sizes["NET"] = (np.mean([n[k] for n in nets], 0, dtype=float) for k in (0, 1))
    raw, sizes = joined(scores, sizes)
    chance = {k: expit(of["line"][k][0] + of["line"][k][1] * raw[k]) for k in NAMES}
    return raw, chance, {k: sizes[k] + np.array(of["shift"][k]) for k in SIZED}


def from_net(data, ready):
    import torch

    from gx1.audit import expansion_tcn_v1 as network

    return network.told(io.BytesIO(data), ready, torch.device("cpu"), steady.NO_MARKETS)


def over(raw, limit):
    """How much of each row is over LIMIT: all, nothing, or what a row right at it had."""
    return np.where(raw == limit[0], limit[1], raw > limit[0]).astype(float)


# The new prices


def new():
    bars = vault.gold()
    return bars, vault.vix(), vault.plans(), NEW_VAULT, vault.END


def old(year, weeks=78):
    """Old prices as the new ones will be: nothing from before 1 January, and as many weeks after WARM days as the plan has, or until the seal."""
    begins = pd.Timestamp(f"{year}-01-01", tz="UTC")
    end = min(monday(begins) + pd.Timedelta(weeks=weeks) - pd.Timedelta("2D"), SEALED_FROM)
    bars, vix = vault.sound(gold.load(end, f"{begins:%Y-%m-%d}"), begins, end)[0], outside.daily("VIXCLS")
    vault.whole(bars, begins, end)
    return bars, vix[(vix.index >= begins) & (vix.index < end)], outside.plans(), begins, end


def monday(begins):
    """The first that is at least WARM days after the prices begin."""
    day = begins + WARM
    return day + pd.Timedelta(days=-day.dayofweek % 7)


def counted(rows, bars, begins, end):
    """Which starts the plan asks about, and the Monday of their first week."""
    whole = vault.per_day(bars)
    whole = whole.index[whole >= 100]
    first = monday(begins).tz_localize(None)
    need(len(whole) > FULL, "TOO_FEW_DAYS")
    while (whole < first).sum() < FULL:
        first += pd.Timedelta("7D")
    return ((rows.week >= first) & (rows.end <= end)).to_numpy(), first


# The answers


def sure(gap, low):
    """YES."""
    return bool(gap > 0 and low > gap / 2)


def one(table):
    """The lines of PERIOD alone. What the score says of a limit from the first year of an epoch is left out, since LIVE has the limit that was known before the trial, and so is its own word for surely
    better: YES is stricter."""
    t = table[table.epoch == PERIOD]
    if "number" in t:
        t = t[~t.number.str.startswith(("live", "called"))]
    return t.drop(columns=[c for c in t if c in ("epoch", "verdict", "side") or c.startswith(("live", "called"))]).reset_index(drop=True)


def judge(rows, asked, raw, chance, sizes, limits, coin, releases, kind):
    """(the answers, every table). `asked`: the starts that count. `kind`: which releases each has to do with."""
    rows = rows.assign(epoch=np.where(asked, 1, -1))
    every = walk.sets(rows, releases)
    hour, found, tables = every["ALL60"], {}, {}
    own = {k: np.where(hour, v, np.nan) for k, v in chance.items()}
    pairs = [(n, *q) for n, q in PAIRS.items()] + [("", *q) for q in SHOWN]
    for block in BLOCKS:
        d, s = score.judged(rows, chance, every, block=block), score.sized(rows, sizes, every, block=block)
        held = one(pd.concat([score.against(a, b, d).assign(question=n) for n, a, b in pairs], ignore_index=True))
        size_held = one(pd.concat([score.against(a, "CLOCK", s).assign(question=n) for n, a in (("1", "PLAIN"), ("", "TREES"), ("", "NET"))], ignore_index=True))
        against_coin = one(pd.concat([score.against_coin(score.top(own[m], share, rows.epoch), rows.clean, coin, rows.week, rows.epoch, block=block, every=hour & asked).assign(model=m, share=share)
                                      for m in chance for share in (*score.SHARES, 1.0)], ignore_index=True))
        price = one(score.in_price(rows.assign(ruler=1.0), own, block=block))  # the size is in the ruler already, so STEADY is SIZE
        for t in (held, size_held):
            t["yes"] = [int(sure(g, low)) for g, low in zip(t["gap"], t["low"])]
        main, size_main = (t[(t.set == "ALL60") & (t.question != "")].set_index(["question", "number"]).sort_index() for t in (held, size_held))
        knows = {n: int(main.yes[n, "auc"] and main.yes[n, "brier"] and main["gap"][n, "auc"] >= first_run.LEAST) for n in PAIRS}
        larger, purer = (t[t.share == 0.1].set_index("model") for t in (price, against_coin))
        found[f"weeks drawn {block} at a time"] = {"1": int(size_main.yes["1", "pinball"]), **knows, "3": int(main.yes["2a", "top10"] and main.yes["2b", "top10"]), "4": int(sure(larger.steady_gap["PLAIN"], larger.steady_gap_low["PLAIN"])),
                                                   "5": int(sure(purer["gap"]["PLAIN"], purer.low["PLAIN"]) and sure(purer.beyond["PLAIN"], purer.beyond_low["PLAIN"]))}
        tables[block] = dict(PAGE=one(score.page(d)), AGAINST=held, SIZE_PAGE=one(score.page(s)), SIZE_AGAINST=size_held, COIN=against_coin, IN_PRICE=price)
    written = {f"{name}{'' if block == 1 else f'_{block}_WEEKS'}": t for block, of in tables.items() for name, t in of.items()}
    written |= dict(RELIABILITY=one(score.reliability(rows, chance, {k: every[k] for k in ("ALL60", "ANY_RELEASE")})), INSIDE_LARGE=one(score.inside_large(rows, chance)),
                    MAKEUP=one(pd.concat([score.makeup(own[m], rows, share).assign(model=m, share=share) for m in chance for share in score.SHARES], ignore_index=True)),
                    LIVE=live(rows, hour & asked, raw, limits), BY_MONTH=by_month(rows, hour & asked, chance, every["ANY_RELEASE"]), BY_RELEASE=one(walk.by_release(rows, chance, kind)))
    p = tables[1]["PAGE"]
    p = p[p.set == "ALL60"].set_index("model")
    word = {m: dict(slope=p.slope[m], promised=p["mean"][m], seen=p.base[m], kept=bool(first_run.SLOPE[0] <= p.slope[m] <= first_run.SLOPE[1] and abs(p["gap"][m] / p.base[m]) <= first_run.NEAR)) for m in ("PLAIN", "RULE")}
    answer = found["weeks drawn 1 at a time"] | {"6": int(word["PLAIN"]["kept"])}
    return dict(ANSWER=answer, PASSED=all(answer[n] for n in ("1", "2a", "2b")), FORMULA_KNOWS=all(answer[n] for n in ("8a", "8b")), MAIN=found, QUESTION_6=word, hours=int((hour & asked).sum()), clean=float(p.base["PLAIN"]), weeks=int(rows.week[asked].nunique())), written


def live(rows, on, raw, limits):
    """What came in the hours over LIMIT, and how many hours that was. The limits are of the time before the new prices, so the models call different numbers of hours."""
    clean, size, out = rows.clean.to_numpy(float), rows["size"].to_numpy(float), []
    for m, r in raw.items():
        for share, limit in limits[m].items():
            w = over(r, limit) * on
            out.append(dict(model=m, share=share, hours=float(w.sum()), called=float(w.sum() / on.sum()), clean=float(w @ clean / max(w.sum(), 1)), size=float(w @ size / max(w.sum(), 1))))
    return pd.DataFrame(out)


def by_month(rows, on, chance, near):
    """Each month by itself, with no interval and no verdict: hours, how many were clean, and for each model what was promised, AUC, and how many of its top tenth of the whole period lie there and were clean."""
    month, out, clean = pd.DatetimeIndex(rows.time).tz_convert(label.ZONE).strftime("%Y-%m").to_numpy(), [], rows.clean.to_numpy(float)
    place = {m: score.top(np.where(on, c, np.nan), 0.1) for m, c in chance.items()}
    for name in np.unique(month[on]):
        at = on & (month == name)
        for m, c in chance.items():
            w = place[m][at]
            out.append(dict(month=name, model=m, hours=int(at.sum()), near_release=int((at & near).sum()), clean=clean[at].mean(), size=rows["size"].to_numpy(float)[at].mean(), promised=c[at].mean(), auc=score.auc(c[at], clean[at]), top=float(w.sum()), top_clean=float(w @ clean[at])))
    return pd.DataFrame(out)


def unwritten(out):
    """Stops when the answers are there, or a part of them: then somebody may have seen them."""
    need(not list(out.parent.glob(f"{out.name}*")), f"ANSWERED_BEFORE {out.name}")


def answer(out, kept, sha, bars, vix, plans, begins, end):
    began, of = time.time(), json.loads(checked.raw(kept / "LOCK.json", sha))
    same(of)
    gaps, ready = vault.missing(bars, begins, end), steady.made(bars, vix=vix, plans=plans)
    asked, first = counted(ready.rows, bars, begins, end)
    weeks = ready.rows.week[asked].nunique()
    need(weeks >= FEWEST, f"TOO_FEW_WEEKS {weeks}")
    print("loaded", len(ready.rows), "starts, counted from", first.date(), "weeks", weeks, "share of bars missing", round(gaps["share"], 5), "seconds", round(time.time() - began), flush=True)
    raw, chance, sizes = told(kept, of, ready)
    coin = label.coin(*label.paths(ready.bars, ready.atr, ready.rows))[0]
    result, tables = judge(ready.rows, asked, raw, chance, sizes, of["limit"], coin, plans.release_utc[plans.came].unique(), steady.kinds(ready.rows, ready.x))
    empty, now = ready.x[asked].isna().mean(), packages()
    same(of)  # what was loaded on the way too
    text = json.dumps(dict(plan=[__doc__, steady.__doc__, frozen.__doc__, score.__doc__, label.__doc__, vault.__doc__], begins=str(begins), end=str(end), counted_from=str(first.date()), lock=sha, kept_on=of["first"], questions=PAIRS, **result,
                           missing=gaps, empty_fields={k: round(float(v), 5) for k, v in empty[empty > 0].items()}, packages=now, packages_changed={k: [of["packages"].get(k), now.get(k)] for k in sorted({*now, *of["packages"]}) if of["packages"].get(k) != now.get(k)},
                           source=code(), seconds=round(time.time() - began)), indent=1) + "\n"
    part = out.with_name(f"{out.name}.part")
    part.mkdir()
    for name, table in tables.items():
        table.to_csv(part / f"{name}.csv", index=False)
    np.savez(part / "TOLD.npz", at=ready.rows["at"], counted=asked, **{f"score {k}": v for k, v in raw.items()}, **{f"size {k}": v for k, v in sizes.items()})
    (part / "RESULT.json").write_text(text)
    part.rename(out)
    print(json.dumps(result["ANSWER"]), "passed", result["PASSED"], "MANY BARS ARE MISSING" if gaps["much"] else "", "seconds", round(time.time() - began), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep", type=Path, help="a new folder")
    parser.add_argument("--lock", type=Path, help="the folder with the kept models")
    parser.add_argument("--score", type=Path, help=f"a new folder for the answers. In the trial itself it is {ANSWER}")
    parser.add_argument("--rehearse", type=int, help="the old year that stands for 2027")
    parser.add_argument("--kept", type=Path, help="rehearsal: the folder with its models")
    a = parser.parse_args()
    if sum(v is not None for v in (a.keep, a.lock, a.score)) != 1 or (a.kept is not None) != (a.score is not None and a.rehearse is not None):
        parser.error("choose one of --keep, --lock and --score, and --kept with a rehearsal that is scored")
    first = SEALED_FROM if a.rehearse is None else pd.Timestamp(f"{a.rehearse - 1}-07-01", tz="UTC")
    if a.keep:
        source = checked.code()
        a.keep.mkdir()
        (a.keep / "KEPT.json").write_text(json.dumps(frozen.learn(steady.ready(first), first) | dict(source=source)) + "\n")
    elif a.lock:
        lock(a.lock, first)
    elif a.rehearse is None:
        need(KEPT / "LOCK.json" in checked.SHA, "NOT_LOCKED")
        need(a.score == ANSWER, f"ONLY_TO {ANSWER}")
        unwritten(a.score)
        answer(a.score, KEPT, checked.SHA[KEPT / "LOCK.json"], *new())  # new() refuses before the day
    else:
        unwritten(a.score)
        answer(a.score, a.kept, hashlib.sha256((a.kept / "LOCK.json").read_bytes()).hexdigest(), *old(a.rehearse))


if __name__ == "__main__":
    main()
