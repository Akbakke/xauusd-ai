"""Does a deeply taught TS2Vec see more than the transformer and the trees? Judged on 2024-2025.

PLAN, fixed before any of these networks was trained. The user, 27 December 2026: TS2Vec never got many passes or deep learning.
- TS_DEEP: TS2Vec reads 64 real chart bars of M5, M15, H1, H4 and D1. It is first taught for 30 passes on 2015-2023 without
  answers, then the whole network learns direction, TS2Vec included. TS_PLAIN is the same network without the first part.
- Same rows, years, answers, 15 passes and stop after three as window_comparison_v1. Two seeds, averaged.
- PASSED when the loss of TS_DEEP, mean of one and four hours, is lower than that of CHART_64, of the trees and of TS_PLAIN, each with a
  95 percent interval over weeks below zero. PRETRAINING_HELPS when that holds against TS_PLAIN only. Otherwise NOT_BETTER.
- The mean of TS_DEEP and the trees is shown as a description.
- 2024-2025 stopped the training and has judged earlier models, so PASSED would need later prices. Nothing from 2026 is read.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from gx1.audit import long_history_networks_v1 as nets
from gx1.audit import window_comparison_v1 as windows
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

RIVALS = ("CHART_64", "TREES", "TS_PLAIN")


def verdict(against):
    better = {k: against[k][2] < 0 for k in RIVALS}
    return "PASSED" if all(better.values()) else "PRETRAINING_HELPS" if better["TS_PLAIN"] else "NOT_BETTER"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trained", type=Path, required=True, help="folder name up to the version, for example GX1_RUNS/DEEP")
    parser.add_argument("--compared", type=Path, required=True, help="folder of window_comparison_v1")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    began, bars = time.time(), run.load_tape()
    bars = bars[bars.time < nets.WINDOW_SPLIT[2]]
    fit, valid, _ = nets.ten_split(bars, nets.WINDOW_SPLIT)
    sides, week = nets.two_sides(bars)[valid], (((model.clock(bars) + model.BAR_NS) // 10**9 // 86400 + 3) // 7)[valid]
    code, seen, notes = run.sha(Path(nets.__file__).read_bytes()), {}, {}
    with np.load(a.compared / "FORECASTS.npz") as z:
        model.need(np.array_equal(z["rows"], valid), "COMPARED_ROWS")
        seen.update({k: z[k] for k in ("CHART_64", "TREES")})
    for name in nets.DEEP:
        parts = []
        for seed in nets.SEEDS:
            found = sorted(a.trained.parent.glob(f"{a.trained.name}_{name}_{seed}_20261227_*/RUN.json"))
            model.need(len(found) == 1, "ONE_FINISHED_TRAINING")
            note = json.loads(found[0].read_text())
            model.need(note["kind"] == "deep" and note["settings"] == nets.DEEP[name] and note["seed"] == seed and note["source_sha256"] == code and note["test_read"] is False, "OTHER_TRAINING")
            if name == "TS_DEEP":
                first = json.loads((Path(note["encoder"]) / "RUN.json").read_text())
                model.need(first["kind"] == "encoder" and first["seed"] == seed and first["source_sha256"] == code and len(first["log"]) == nets.DEEP_PASSES and first["split"] == list(nets.WINDOW_SPLIT), "OTHER_ENCODER")
                notes[f"ENCODER|{seed}"] = [first["log"][0], first["log"][-1]]
            with np.load(found[0].parent / "VALID.npz") as z:
                model.need(np.array_equal(z["rows"], valid), "VALID_ROWS")
                parts.append(z["p"])
            notes[f"{name}|{seed}"] = dict(best_pass=note["best_pass"], passes=note["passes"], loss=min(x["valid_loss"] for x in note["log"]))
        seen[name] = np.mean(parts, axis=0)
    seen["TS_DEEP_AND_TREES"] = (seen["TS_DEEP"] + seen["TREES"]) / 2
    against = {k: windows.difference(seen["TS_DEEP"], seen[k], sides, week) for k in RIVALS}
    against["TREES_FROM_TS_DEEP_AND_TREES"] = windows.difference(seen["TS_DEEP_AND_TREES"], seen["TREES"], sides, week)
    result = dict(verdict=verdict(against), rows=dict(training=len(fit), judging=len(valid)), pages={k: windows.page(p, sides) for k, p in seen.items()}, loss_of_ts_deep_minus=against, trainings=notes)
    print(json.dumps(result, indent=1), flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "FORECASTS.npz", rows=valid, **seen)
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, result=result, seconds=round(time.time() - began), source={q.name: run.sha(q.read_bytes()) for q in map(Path, (__file__, nets.__file__, windows.__file__))}), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
