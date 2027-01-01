"""The same study as gx1.studies.big_moves_v1, with the order book of gold futures: point of control, value area, top and floor, buyers and sellers, and the best bid and ask.

    python -m gx1.studies.big_moves_book_v1 --rehearse              counts, and ceilings from scrambled weeks. No direction is told
    python -m gx1.studies.big_moves_book_v1 --coins 10              the whole study on gold and futures where a coin has chosen the side of every bar
    python -m gx1.studies.big_moves_book_v1 --out NEW_FOLDER        the one run

The starts, the moves, the words BIG, STABLE and CEILING, and every sum are those of the other study. Three things differ, because the book is only known from
May 2024 to June 2026: the 112 weeks are split in four parts instead of the four epochs, a sign needs 25 separate moves in 15 weeks in each part instead of 20,
and the fields of the price are measured again on exactly the same weeks, so the two can be laid side by side.

PRICE    the other study on these weeks
BOOK     the same with the fields, contexts and signs of gx1.studies.big_moves_book_state_v1
BOTH     small trees that get the fields of the two together
LEVELS   what happens when the price comes to a level of a profile, or to one of the levels in the price, from below and from above. In each part, and in all four as one
RISES AND FALLS  what the book looked like before and while gold rose, beside the same when it fell. What happens meanwhile is no forecast
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from gx1.data import checked, need
from gx1.features import gc_flow_windows_v1 as flow
from gx1.gbdt import data
from gx1.studies import big_moves_book_state_v1 as book
from gx1.studies import big_moves_state_v1 as state
from gx1.studies import big_moves_v1 as moves
from gx1.studies import us10y_lead_v1 as lead

FIRST, START = "2023-06-01", pd.Timestamp("2024-05-13", tz="UTC")  # the book begins 1 May 2024, and the five days before today must be known
PARTS = {"2024 May-Dec": "2025-01-01", "2025 Jan-Jun": "2025-07-01", "2025 Jul-Dec": "2026-01-01", "2026 Jan-Jun": "2026-07-01"}  # until
LEAST_WEEKS = 15
PLACES = tuple(f"{k}_{p.lower()}" for p in book.PROFILES for k in ("poc", "vah", "val", "high", "low"))
BEFORE = ("delta_1h", "ofi_1h", "imbalance_1h", "large_1h", "absorbed_1h", *PLACES, "most_below_day", "room_day", "net_day", "losers_day", "poc_day_moved", "volume_1h", "size_1h", "depth_1h", "spread_1h", "width_4h", "width_day")


def parts(t):
    """Part of each week, by its Wednesday."""
    first = t.clock[np.flatnonzero(t.week >= 0)[0]] // (86400 * 10**9)
    saturday = (first - 2) // 7 * 7 + 2
    middle = pd.to_datetime(saturday + 4 + 7 * np.arange(len(t.epoch)), unit="D")
    return np.minimum(np.searchsorted(pd.to_datetime(list(PARTS.values())), middle, side="right"), len(PARTS) - 1)  # the last week has its Wednesday after the seal


def prepare(seed=None):
    bars, (minutes, ladder) = data.load(lead.SEALED_FROM, FIRST)[["time", "open", "high", "low", "close", "volume"]], book.load()
    if seed is not None:
        minutes, ladder = book.coin_book(lead.tape(bars, START), minutes, ladder, seed)
        bars = moves.coin_bars(bars, seed)
    t = moves.tape(bars, START, tuple(PARTS), LEAST_WEEKS)
    t = t._replace(epoch=parts(t))
    m = {w: moves.moves(t, w) for w in moves.WINDOWS}
    price = state.read(t, m[60].known)
    s, at = book.read(t, m[60].known, price, minutes, ladder)
    return t, m, price, s, at, minutes


def per_bar(t, minutes):
    """Bought, sold, all contracts, and the change in support at the best bid and ask, added up for each gold bar."""
    m = minutes[minutes.volume.to_numpy() > 0]
    good = m.ofi_valid.to_numpy()
    d = dict(bar=book.bar_of(t, m.bar_start_ns), buy=m.buy.to_numpy(float), sell=m.sell.to_numpy(float), volume=m.volume.to_numpy(float), ofi=np.where(good, np.nan_to_num(m.ofi_contracts.to_numpy(float)), 0),
             quotes=np.where(good, np.nan_to_num(m[list(flow.QUOTE[1:])].to_numpy(float)).sum(1), 0))
    return pd.DataFrame(d).groupby("bar").sum().reindex(range(len(t.clock)), fill_value=0.0)


def rises_and_falls(t, m, x, minutes, cases):
    """The middle value before large rises, before large falls and before quiet, and who took while the move ran. Each part for itself, and all. RISE_MINUS_FALL is how many more percent of the
    rises than of the falls had a value over 0, with an interval that takes a week as one observation."""
    b, lines = per_bar(t, minutes), []
    added = {k: np.r_[0, np.cumsum(b[k].to_numpy())] for k in b}
    usual = b.volume.where(b.volume > 0).rolling(lead.MONTH, min_periods=lead.MONTH // 4).mean().to_numpy()  # the book is not as old as the gold bars, and before it there is nothing
    part = t.epoch[np.maximum(t.week, 0)]
    for (w, limit), c in cases.items():
        quiet = np.flatnonzero(m[w].known & (np.abs(np.nan_to_num(m[w].size)) < moves.QUIET))
        rows = dict(RISE=c.row[c.side > 0], FALL=c.row[c.side < 0], QUIET=quiet)
        with np.errstate(invalid="ignore", divide="ignore"):
            went = {k: {q: added[q][m[w].end[r] + 1] - added[q][r + 1] for q in added} | dict(bars=m[w].end[r] - r, usual=usual[r]) for k, r in rows.items()}
            during = {k: dict(delta=(v["buy"] - v["sell"]) / (v["buy"] + v["sell"]), ofi=v["ofi"] / v["quotes"], volume=v["volume"] / v["bars"] / v["usual"]) for k, v in went.items()}
        for e, name in enumerate((*t.names, "ALL")):
            here = {k: (part[r] == e) | (e == len(t.names)) for k, r in rows.items()}
            for when, keys in (("BEFORE", BEFORE), ("MEANWHILE", ("delta", "ofi", "volume"))):
                for k in keys:
                    v = {q: (x[k].to_numpy(float)[r] if when == "BEFORE" else during[q][k])[here[q]] for q, r in rows.items()}
                    apart = rise_minus_fall(t, *((v[q] > 0, np.isfinite(v[q]), t.week[rows[q][here[q]]]) for q in ("RISE", "FALL")))
                    lines.append(dict(window=w, limit=limit, part=name, when=when, what=k, **apart, **{q.lower(): float(np.nanmedian(u)) if np.isfinite(u).any() else np.nan for q, u in v.items()},
                                      **{f"{q.lower()}_over_0": 100 * float((u[np.isfinite(u)] > 0).mean()) if np.isfinite(u).any() else np.nan for q, u in v.items()}))
    return pd.DataFrame(lines)


def rise_minus_fall(t, rise, fall, draws=2000):
    """Percent over 0 before rises minus percent over 0 before falls, and 95 percent of it when the weeks are drawn again."""
    sums = np.stack([np.bincount(week[there], yes[there], len(t.epoch)) for yes, ok, week in (rise, fall) for there, yes in ((ok, yes), (ok, np.ones(len(ok))))])
    weeks = np.flatnonzero(sums[1] + sums[3] > 0)
    if len(weeks) < 2:
        return dict(RISE_MINUS_FALL=np.nan, RISE_MINUS_FALL_95=[None, None])
    w = np.random.default_rng(11).multinomial(len(weeks), np.full(len(weeks), 1 / len(weeks)), draws).T.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        real, again = ((lambda v: 100 * (v[0] / v[1] - v[2] / v[3]))(v) for v in (sums.sum(1), sums[:, weeks] @ w))
    return dict(RISE_MINUS_FALL=float(real), RISE_MINUS_FALL_95=moves.interval(again))


def levels(t, m, at, limit, minutes):
    """Each level in each part, and in all the weeks as one: a part alone often has too few moves to say how many went up."""
    one = t._replace(epoch=np.zeros_like(t.epoch), names=("ALL",))
    return pd.concat([moves.when(t, m, at, limit, minutes), moves.when(one, m, at, limit, minutes)], ignore_index=True)


def side_by_side(t, m, price, s):
    """Trees with the fields of the price, of the book and of both, on the same starts. The book adds something only when BOTH beats PRICE in all four parts, and the 97.5 percent interval of
    the difference, start by start with the parts before as teachers, is over 0."""
    out, kept = {}, {}
    for w in moves.WINDOWS:
        sets = dict(PRICE=(price.fields, state.turned(price.fields)), BOOK=(s.fields, book.turned(s.fields)))
        sets["BOTH"] = tuple(pd.concat([a, b], axis=1) for a, b in zip(sets["PRICE"], sets["BOOK"]))
        for name, (x, back) in sets.items():
            out[f"{name} {w}"] = moves.together(t, x, back, m, w, kept.setdefault((name, w), {}))
        four = [float((a[0] - b[0]).mean()) for a, b in zip(kept["BOTH", w]["OTHER_THREE"], kept["PRICE", w]["OTHER_THREE"])]
        before = [(a[0] - b[0], a[1]) for a, b in zip(kept["BOTH", w]["ONLY_BEFORE"], kept["PRICE", w]["ONLY_BEFORE"])]
        v, week = (np.concatenate([k[i] for k in before]) for i in (0, 1))
        sure = moves.interval_of_mean(v, week, 97.5)
        out[f"BOTH MINUS PRICE {w}"] = {name: round(k, 2) for name, k in zip(t.names, four)} | dict(only_before=round(float(v.mean()), 2), only_before_97_5=sure, THE_BOOK_ADDS=bool(min(four) > 0 and sure[0] > 0))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rehearse", action="store_true")
    parser.add_argument("--coins", type=int, default=0, help="this many coin markets. With --out one of them in full")
    parser.add_argument("--first", type=int, default=0, help="first seed of --coins")
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if not (a.rehearse or a.coins or a.out) or (a.rehearse and (a.coins or a.out)) or (a.out and a.coins > 1):
        parser.error("choose --rehearse, --coins or --out. Only --coins 1 goes with --out")
    began = time.time()
    if a.coins and not a.out:
        for seed in range(a.first, a.first + a.coins):
            t, m, price, s, *_ = prepare(seed)
            for name, one in (("PRICE", price), ("BOOK", s)):
                print(seed, name, moves.short(*moves.study(t, one, m, draws=500, few=250)[:2]), round(time.time() - began), flush=True)
        return
    if a.out:
        a.out.mkdir()
    t, m, price, s, at, minutes = prepare(a.first if a.coins else None)
    need(t.bars.time.iloc[-1] < lead.SEALED_FROM, "SEALED_PRICES")
    print("bars", int(m[60].known.sum()), "last", t.bars.time.iloc[-1], "weeks", np.bincount(t.epoch).tolist(), "seconds", round(time.time() - began), flush=True)
    moves.shares(t, m, s)
    found = {}
    for name, one, turn in (("PRICE", price, state.turned), ("BOOK", s, book.turned)):
        found[name], tables, cases, listed = moves.study(t, one, m, real=a.out is not None)
        print(name, json.dumps(found[name], indent=1), "seconds", round(time.time() - began), flush=True)
        if a.out:
            (a.out / name).mkdir()
            moves.tell(t, m, one, found[name], tables, cases, listed, a.out / name, began, turn, trees=False)
    if a.out:
        for (w, limit) in cases:
            levels(t, m[w], at, limit, w).to_csv(a.out / f"LEVELS_{w}_{limit:g}.csv", index=False)
        rises_and_falls(t, m, s.fields, minutes, cases).to_csv(a.out / "RISES_AND_FALLS.csv", index=False)
        result = dict(plan=__doc__, found=found, together=side_by_side(t, m, price, s), source=checked.code(), seconds=round(time.time() - began))
        (a.out / "RESULT.json").write_text(json.dumps(result, indent=1) + "\n")
        print("seconds", result["seconds"])


if __name__ == "__main__":
    main()
