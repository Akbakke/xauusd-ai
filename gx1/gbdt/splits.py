"""Purged walk-forward: learn on the past, leave a gap, test on what came next, move on.

    | fit ......... | gap | tune | gap | calibrate | gap | test |

A gap is the longest horizon plus the embargo, so no answer used before a part can depend on prices inside that part.
Fields look back only, and a test row may therefore use older prices, as it could in real life.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    name: str
    fit: np.ndarray
    tune: np.ndarray
    calibrate: np.ndarray
    test: np.ndarray


def purged_walk_forward(time, cfg, warmup=0):
    """`time` is the open time of every bar. Yields one Fold per test period."""
    gap = cfg.longest + cfg.embargo
    month = lambda n: pd.DateOffset(months=n)  # noqa: E731
    begin, end = pd.Timestamp(cfg.first_test, tz="UTC"), pd.Timestamp(cfg.end, tz="UTC")
    oldest = pd.Timestamp(cfg.learn_from, tz="UTC")
    while begin < end:
        stop = min(begin + month(cfg.test_months), end)
        calibrate = begin - month(cfg.calibrate_months)
        tune = calibrate - month(cfg.tune_months)
        marks = [max(begin - month(cfg.train_months), oldest) if cfg.train_months else oldest, tune, calibrate, begin, stop]
        at = [int((time < m).sum()) for m in marks]
        at[0] = max(at[0], warmup)
        parts = [np.arange(a, b - gap) for a, b in zip(at[:3], at[1:4])] + [np.arange(at[3], at[4])]
        if min(map(len, parts)) == 0:
            raise RuntimeError(f"EMPTY_PART {begin.date()}")
        yield Fold(str(begin.date()), *parts)
        begin = stop
