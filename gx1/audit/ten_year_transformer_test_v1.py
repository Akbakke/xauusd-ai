"""The transformer taught on 2015-2025, tested once on 2026. Gold's own M5 prices only. No orders.

PLAN, fixed before any network was trained, and the bars before any of the final ones. The user, 27 December 2026: transformer on ten years, 30 epochs and early
stopping, without futures and the like, training 2015 to 2025, validation and test in 2026.
- Training 2015-2025. January to March 2026 stops the training and picks between three versions: ASKED, the earlier
  transformer, CALM, which also learns the market upside down with more dropout and slower steps, and LARGE, which is CALM
  with about seventeen times as many weights. LARGE was added before any training, after the user asked for a big one. Two
  seeds each, averaged. The version with the lowest validation loss is tested. April to June 2026 is read once, after that choice.
- All see 64 real chart bars of M5, M15, H1, H4 and D1, the last one being formed. The user asked for chart bars and for the
  windows to be compared first. window_comparison_v1 chose 64 on 2024-2025. Six runs on rolling bars are not used here.
- Two questions: which side comes first, 0.75 H1 ATR within one hour or 1.5 within four hours. FOUR_HOURS decides, because
  the moves there are larger against the spread.
- Compared with trees of version 2 taught on the same rows of 2015-2025.
- The surest 10 percent is set by the forecasts of January to March. Trades: the first such call in a run, following stop of
  two limits, OANDA's bid and ask, 6 percent yearly financing on bought positions, one at a time.
- PASSED when, over four hours, the hit rate of the surest 10 percent is above 50 with a 95 percent interval over weeks
  and not below the trees, and trades give more than zero R on average and more than random entries of the same hour and
  side. FAILED when the ranking score is 0.5 or less or the trades lose. UNCLEAR otherwise.
- April to June is three months and has been used to judge other models. PASSED would open a check on later prices, not trading.
- Prices from 1 July 2026 are not read.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from gx1.audit import chart_setup_study_v1 as charts
from gx1.audit import entry_cost_study_v1 as cost
from gx1.audit import long_history_networks_v1 as nets
from gx1.audit import longer_horizon_study_v1 as horizons
from gx1.audit import ride_the_move_study_v1 as riding
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.models import native_m5_selective_direction_v2 as second
from gx1.scripts import run_selective_direction_v1 as run

NAMES = ("ONE_HOUR", "FOUR_HOURS")


def verdict(auc, hit, low, trees_hit, mean_r, random_r, count):
    if auc <= 0.5 or count == 0 or mean_r <= 0:
        return "FAILED"
    return "PASSED" if low > 50 and hit >= trees_hit and mean_r > random_r else "UNCLEAR"


def called(p, side, resolved, week, limits):
    """Hit rates on resolved, decided rows. The interval draws whole weeks."""
    out, on = {}, resolved & (side != 0)
    for name, level in (("all", 0), ("surest_10_percent", 1), ("surest_2_percent", 2)):
        pick = on & (model.tier(p, limits) >= level)
        if not pick.any():
            out[name] = dict(count=0)
            continue
        ok, w = (p[pick] > 0.5) == (side[pick] > 0), pd.factorize(week[pick])[0]
        hit, n = np.bincount(w, ok), np.bincount(w)
        draw = np.random.default_rng(4).integers(0, len(n), (4000, len(n)))
        low, high = np.percentile(100 * hit[draw].sum(1) / n[draw].sum(1), [2.5, 97.5])
        out[name] = dict(count=int(pick.sum()), weeks=len(n), hit_percent=round(100 * float(ok.mean()), 1), week_95=[round(float(low), 1), round(float(high), 1)], up_calls_percent=round(100 * float((p[pick] > 0.5).mean()), 1), up_actual_percent=round(100 * float((side[pick] > 0).mean()), 1))
    out["auc"] = round(nets.banks.auc(p[on], side[on] > 0), 4)
    return out


def traded(name, rows, p, limits, bars, atr, now):
    horizon, size = horizons.HORIZONS[name]
    level = model.tier(p, limits)
    sure = level >= 1
    entry = cost.enter(rows[sure], np.where(p[sure] > 0.5, 1, -1), level[sure], bars.close.to_numpy(float), size * atr / 2, horizon, "FIRST", np.ones(len(bars), bool))
    riding._SHARED[name] = entry
    raw = riding.one_test((name, 2.0))
    if not len(raw):
        return dict(count=0, mean_r=0.0, random_r=0.0)
    d = cost.after_financing(raw, bars.close.to_numpy(float), now)
    total = np.r_[0, np.cumsum(d[:, 2])]
    return dict(count=len(d), won_percent=round(100 * float((d[:, 2] > 0).mean()), 1), mean_r=round(float(d[:, 2].mean()), 3), sum_r=round(float(total[-1]), 1), random_r=round(float(np.nanmean(d[:, 5])), 3), worst_fall_r=round(float((np.maximum.accumulate(total) - total).max()), 1),
                buys=[int((d[:, 1] > 0).sum()), round(float(d[d[:, 1] > 0, 2].sum()), 1)], sells=[int((d[:, 1] < 0).sum()), round(float(d[d[:, 1] < 0, 2].sum()), 1)], median_hours=round(float(np.median(d[:, 3])) / 12, 1))


def finished(root, version, seed):
    """The one folder where this training ended. A long training goes over several folders."""
    found = sorted(p.parent for p in root.parent.glob(f"{root.name}_{version}_{seed}_20261227_*/RUN.json"))
    model.need(len(found) == 1, "ONE_FINISHED_TRAINING")
    return found[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trained", type=Path, required=True, help="folder name up to the version, for example GX1_RUNS/TEN_YEARS")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars = time.time(), run.load_tape()
    fit, valid, test = nets.ten_split(bars)
    sides = nets.two_sides(bars)
    folders = {v: [finished(a.trained, v, s) for s in nets.SEEDS] for v in nets.TEN_YEARS}
    seen, losses = {}, {}
    for v, pair in folders.items():
        parts = []
        for f in pair:
            note = json.loads((f / "RUN.json").read_text())
            model.need(note["source_sha256"] == run.sha(Path(nets.__file__).read_bytes()) and note["test_read"] is False, "TRAINED_WITH_OTHER_CODE")
            with np.load(f / "VALID.npz") as z:
                model.need(np.array_equal(z["rows"], valid), "VALID_ROWS")
                parts.append(z["p"])
        seen[v] = np.mean(parts, axis=0)
        losses[v] = nets.judged(seen[v], sides[valid])
    chosen = min(losses, key=lambda v: losses[v][0])
    a.out.mkdir(parents=True, exist_ok=False)  # the choice is made, the test is read from here
    device = torch.device("cpu")
    market, parts, again = nets.bars_seen(bars, device, int(fit[-1]) + 1, nets.TEN_YEARS[chosen]), [], []
    for f in folders[chosen]:
        net = nets.TwoAnswers(market.f.shape[1], nets.TEN_YEARS[chosen])
        net.load_state_dict(torch.load(f / "WEIGHTS.pt", map_location=device, weights_only=True))
        flip = nets.TEN_YEARS[chosen]["flip"]
        again.append(nets.chances(net, market, valid[::50], flip)), parts.append(nets.chances(net, market, test, flip))
    drift = float(np.abs(np.mean(again, axis=0) - seen[chosen][::50]).max())
    model.need(drift < 0.02, "SAVED_WEIGHTS_DIFFER")
    x = second.features(bars)
    plain, turned = x.to_numpy(), second.turned(x).to_numpy()
    p = dict(TRANSFORMER=(seen[chosen], np.mean(parts, axis=0)), TREES=(np.zeros((len(valid), 2)), np.zeros((len(test), 2))))
    for j in range(2):
        rows = fit[sides[fit, j] != 0]
        for arm in second.ARMS:
            trees = second.fit(plain, turned, sides[:, j], rows, arm)
            for k, r in enumerate((valid, test)):
                p["TREES"][k][:, j] += second.chance_up(trees, plain[r], turned[r], arm) / len(second.ARMS)
    years, now, atr = bars.time.dt.year.to_numpy(), model.clock(bars) + model.BAR_NS, model.h1_atr(bars)
    week = (now // 10**9 // 86400 + 3) // 7
    cell = pd.factorize(pd.Series(years * 10000 + bars.time.dt.month.to_numpy() * 100 + (now // (3600 * 10**9)) % 24))[0]
    order = np.argsort(cell, kind="stable")
    riding._SHARED.update(q=charts.quotes(bars), atr=atr, cell=cell, pool=np.split(order, np.flatnonzero(np.diff(cell[order])) + 1))
    pages = {}
    for who, (early, late) in p.items():
        for j, name in enumerate(NAMES):
            side, resolved = horizons.first_reach(bars, *horizons.HORIZONS[name])
            limits = model.cutoffs(early[:, j])
            pages[f"{who}|{name}"] = dict(called(late[:, j], side[test], resolved[test], week[test], limits), trades=traded(name, test, late[:, j], limits, bars, atr, now),
                                          validation=called(early[:, j], side[valid], resolved[valid], week[valid], limits))
    t, o = pages["TRANSFORMER|FOUR_HOURS"], pages["TREES|FOUR_HOURS"]
    sure = t["surest_10_percent"]
    result = dict(chosen=chosen, validation_loss={v: dict(loss=round(k[0], 5), auc=k[1]) for v, k in losses.items()}, repeats_validation_within=round(drift, 5), rows=dict(training=len(fit), validation=len(valid), test=len(test)),
                  verdict=verdict(t["auc"], sure.get("hit_percent", 0), sure.get("week_95", [0])[0], o["surest_10_percent"].get("hit_percent", 0), t["trades"]["mean_r"], t["trades"]["random_r"], t["trades"]["count"]), pages=pages)
    print(json.dumps(result, indent=1), flush=True)
    np.savez(a.out / "FORECASTS.npz", rows=test, **{k: v[1] for k, v in p.items()})
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, result=result, seconds=round(time.time() - began), source={q.name: run.sha(q.read_bytes()) for q in map(Path, (__file__, nets.__file__))}), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
