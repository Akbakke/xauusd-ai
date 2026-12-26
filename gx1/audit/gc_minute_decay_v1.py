"""How long does a push in the futures order flow last? Description only, made after gc_flow_study_v1 was read.

Futures against futures, minute by minute, same contract. No spot minutes and no model. For ofi and delta over the
last 1, 5 and 15 minutes, per traded contract: rank correlation with the move of the same minutes, and with the
move of the next 1, 5, 15 and 60 minutes after taking out what the last 1, 5, 15 and 60 minutes of price explain.
95 percent intervals over weeks. `strongest` is the mean mid move the way of the flow in the strongest tenth of
minutes, in US dollars per ounce, beside the mean futures spread in the same minutes.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd

from gx1.audit import gc_flow_study_v1 as study
from gx1.features import gc_flow_windows_v1 as flow
from gx1.scripts import run_selective_direction_v1 as run

PUSHES, AHEAD, PAST = (1, 5, 15), (1, 5, 15, 60), (1, 5, 15, 60)


def measure(m, kind, w):
    """`m` has one row per clock minute, traded or not."""
    contract, week = m.contract_index.to_numpy(), (m.bar_start_ns.to_numpy() // 10**9 // 86400 + 3) // 7
    traded = m.volume > 0
    mid = m.closing_mid_tick.where(traded & m.ofi_valid) * flow.TICK
    push = m.ofi_contracts.where(m.ofi_valid) if kind == "ofi" else (m.buy.astype(float) - m.sell.astype(float)).where(traded)
    push = (push.rolling(w).sum() / m.volume.astype(float).rolling(w).sum().clip(lower=1)).to_numpy()
    past = np.stack([(mid / mid.shift(n) - 1).where(contract == np.r_[np.full(n, -1), contract[:-n]]) for n in PAST], 1)
    known, out = np.isfinite(push) & np.isfinite(past).all(1), {}
    same = past[:, PAST.index(w)]
    out["same_minutes"] = study.correlation(study.ranks(push[known]), study.ranks(same[known]), week[known], 2.5)
    for n in AHEAD:
        move = (mid.shift(-n) - mid).where(contract == np.r_[contract[n:], np.full(n, -1)]).to_numpy()
        ok = known & np.isfinite(move)
        out[f"next_{n}m"] = study.correlation(study.left_over(push[ok], past[ok]), study.left_over(move[ok] / mid.to_numpy()[ok], past[ok]), week[ok], 2.5)
        strong = ok & (np.abs(push) >= np.quantile(np.abs(push[ok]), 0.9))
        out[f"strongest_next_{n}m"] = dict(usd=round(float((np.sign(push) * move)[strong].mean()), 4),
                                           futures_spread_usd=round(float(m.tw_spread_ticks.to_numpy()[strong].mean() * flow.TICK), 3))
    return out


def _job(job):
    return measure(study._SHARED["minutes"], *job)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    study._SHARED["minutes"] = pd.read_parquet(flow.SOURCE, columns=[*flow.COLUMNS, "closing_mid_tick"])
    jobs = [(k, w) for k in ("ofi", "delta") for w in PUSHES]
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("fork")) as pool:
        result = {f"{k}_{w}m": v for (k, w), v in zip(jobs, pool.map(_job, jobs))}
    for k, v in result.items():
        print(k, v, flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, result=result, source={
        p.name: run.sha(p.read_bytes()) for p in map(Path, (__file__, study.__file__, flow.__file__, flow.SOURCE))}), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
