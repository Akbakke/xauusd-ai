"""Which bars, and how many, should the ten-year transformer see? Judged on 2024-2025, before the 2026 test is read.

PLAN, fixed before any of these networks was trained. The user, 27 December 2026: use real chart bars and compare the windows
before the test.
- Five inputs: ROLLING_64, the earlier groups of the last 3, 12, 48 and 276 M5 bars, and CHART_32, CHART_64, CHART_128 and
  CHART_256, the closed bars of the chart plus the bar being formed. The same number of bars on M5, M15, H1, H4 and D1.
- Everything else is CALM of long_history_networks_v1. Training 2015-2023, at most 15 passes, stop after three without
  improvement. Two seeds, averaged. 2024-2025 stops the training and judges, so its scores are a little too good for all.
- The chart input with the lowest loss, mean of one and four hours, is used in the ten-year run. ROLLING_64 is for reference:
  the user has chosen chart bars.
- Beside them: trees of version 2 on the same rows, plain RSI on H1, and the bars played backwards.
- Nothing from 2026 is read.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from gx1.audit import long_history_networks_v1 as nets
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.models import native_m5_selective_direction_v2 as second
from gx1.scripts import run_selective_direction_v1 as run


def row_loss(p, sides):
    """Log loss per row and horizon, zero where undecided."""
    p = p.clip(1e-6, 1 - 1e-6)
    return np.where(sides > 0, -np.log(p), np.where(sides < 0, -np.log(1 - p), 0.0))


def difference(one, two, sides, week):
    """Mean loss of `one` minus `two`, with a 95 percent interval over whole weeks."""
    w = np.unique(week, return_inverse=True)[1]
    gap, n = (np.stack([np.bincount(w, k[:, j]) for j in range(2)], 1) for k in (row_loss(one, sides) - row_loss(two, sides), (sides != 0).astype(float)))
    draw = np.random.default_rng(4).integers(0, len(gap), (4000, len(gap)))
    low, high = np.percentile((gap[draw].sum(1) / n[draw].sum(1)).mean(1), [2.5, 97.5])
    return [round(float(v), 5) for v in ((gap.sum(0) / n.sum(0)).mean(), low, high)]


def page(p, sides):
    """Loss, ranking score per horizon and how often the surest 10 percent are right."""
    loss, auc = nets.judged(p, sides)
    hits = []
    for j in range(2):
        on = sides[:, j] != 0
        sure = np.abs(p[on, j] - 0.5)
        pick = sure > np.quantile(sure, 0.9)
        hits.append(round(100 * float(((p[on, j] > 0.5) == (sides[on, j] > 0))[pick].mean()), 1))
    return dict(loss=round(loss, 5), auc=auc, surest_10_percent_right=hits)


def chosen(pages):
    return min((k for k in pages if k.startswith("CHART_")), key=lambda k: pages[k]["loss"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trained", type=Path, required=True, help="folder name up to the window, for example GX1_RUNS/WINDOWS")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars = time.time(), run.load_tape()
    bars = bars[bars.time < nets.WINDOW_SPLIT[2]]
    fit, valid, _ = nets.ten_split(bars, nets.WINDOW_SPLIT)
    every, week = nets.two_sides(bars), ((model.clock(bars) + model.BAR_NS) // 10**9 // 86400 + 3) // 7
    sides, seen, source, passes = every[valid], {}, set(), {}
    for name in nets.WINDOWS:
        parts = []
        for seed in nets.SEEDS:
            found = sorted(a.trained.parent.glob(f"{a.trained.name}_{name}_{seed}_20261227_*/RUN.json"))
            model.need(len(found) == 1, "ONE_FINISHED_TRAINING")
            note = json.loads(found[0].read_text())
            model.need(note["kind"] == "windows" and note["variant"] == name and note["settings"] == nets.WINDOWS[name], "OTHER_SETTINGS")
            source.add(note["source_sha256"])
            passes[f"{name}|{seed}"] = [note["best_pass"], note["passes"]]
            with np.load(found[0].parent / "VALID.npz") as z:
                model.need(np.array_equal(z["rows"], valid), "VALID_ROWS")
                parts.append(z["p"])
        seen[name] = np.mean(parts, axis=0)
    model.need(source == {run.sha(Path(nets.__file__).read_bytes())}, "TRAINED_WITH_OTHER_CODE")
    pages = {k: page(p, sides) for k, p in seen.items()}
    best = chosen(pages)
    x = second.features(bars)
    plain, turned, trees = x.to_numpy(), second.turned(x).to_numpy(), np.zeros((len(valid), 2))
    for j in range(2):
        rows = fit[every[fit, j] != 0]
        for arm in second.ARMS:
            trees[:, j] += second.chance_up(second.fit(plain, turned, every[:, j], rows, arm), plain[valid], turned[valid], arm) / len(second.ARMS)
    seen["TREES"], pages["TREES"] = trees, page(trees, sides)
    rsi = np.nan_to_num(x.rsi_h1.to_numpy()[valid], nan=0.5)
    pages["RSI_H1"] = dict(auc=[round(nets.banks.auc(rsi[on], sides[on, j] > 0), 4) for j in range(2) for on in [sides[:, j] != 0]])
    against = {k: difference(p, seen[best], sides, week[valid]) for k, p in seen.items() if k != best}
    net = nets.TwoAnswers(x.shape[1], nets.WINDOWS[best])
    folder = next(a.trained.parent.glob(f"{a.trained.name}_{best}_1_20261227_*/WEIGHTS.pt"))
    net.load_state_dict(torch.load(folder, map_location="cpu", weights_only=True))
    market, some = nets.bars_seen(bars, torch.device("cpu"), int(fit[-1]) + 1, nets.WINDOWS[best]), valid[::40]
    straight = nets.chances(net, market, some, False)
    window = market.window
    market.window = lambda t, j: window(t, j).flip(1)
    backwards = nets.chances(net, market, some, False)
    order = dict(rows=len(some), as_they_came=nets.judged(straight, every[some]), backwards=nets.judged(backwards, every[some]))
    result = dict(chosen=best, rows=dict(training=len(fit), judging=len(valid)), pages=pages, best_and_all_passes=passes, loss_against_chosen=against, bars_backwards=order)
    print(json.dumps(result, indent=1), flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "FORECASTS.npz", rows=valid, **seen)
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, result=result, seconds=round(time.time() - began), source={q.name: run.sha(q.read_bytes()) for q in map(Path, (__file__, nets.__file__))}), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
