"""Synthetic cases only, including empty calendar weeks and partial final batches."""

import json

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_paired_pool_v1 as pool
from gx1.audit import native_m5_volatility_check_v1 as v


@pytest.fixture
def case(monkeypatch):
    years = (2022, 2023, 2024)
    times = [
        np.datetime64(str(y) + "-01-01", "ns").astype(int)
        + np.arange(517 + i) * v.qa.DAY // 2
        for i, y in enumerate(years)
    ]
    t = np.concatenate(times)
    y = np.repeat(years, list(map(len, times)))
    n = len(t)
    s = np.arange(n) % 7 - 1
    s[:18] = 0  # No U in the first calendar week, without erasing its time slot.
    truth, use = v.qa.ex.model.labels(s)
    seen = np.repeat((s >= 0)[:, None], 12, axis=1)
    d = dict(
        issue=t,
        year=y,
        seen=seen,
        opened=seen.copy(),
        last_input_ns=t.copy(),
        tf_closed_ns=np.repeat(t[:, None], 5, axis=1),
        rows=np.arange(n),
        mature_ns=t + v.qa.DAY // 24,
        day_mature_ns=t + v.qa.DAY,
        first=np.array([[-1, -1], [0, 0], [1, 0], [0, 1], [1, 12], [12, 1], [6, 6]])[
            s + 1
        ],
        full=s >= 0,
        reason=(s < 0).astype(int),
        state=s,
        mask=use,
        ohlc=np.full((n, 4), 100.0),
        h1_atr=np.ones(n),
        origins=np.zeros((n, 3), int),
        recheck=np.zeros(n, int),
    )
    counts = {
        yr: ((y == yr).sum(), use[y == yr, 0].sum(), use[y == yr, 2].sum())
        for yr in years
    }
    probes = 128
    disc = np.zeros(n, bool)
    for yr in years:
        disc[np.flatnonzero(y == yr)[np.linspace(0, 511, probes, dtype=int)]] = True
    draws = 288
    for k, value in dict(
        COUNTS=counts,
        STATES=np.bincount(s + 1),
        PROBES=probes,
        FOUND=int((disc & use[:, 2]).sum()),
        DRAWS=draws,
    ).items():
        monkeypatch.setattr(v, k, value)
    rng = np.random.default_rng(324)
    q = {"T1": rng.uniform(0.1, 0.9, (n, 5))}
    for name in ("week", "half"):
        q[name] = q["T1"].copy()
        q[name][:, 2] = rng.uniform(0.15, 0.85, n)
    pairs = (("week", "T1"), ("week", "half"))
    _, bins, w = pool.stratified(times, draws=draws)
    summary = {}
    for label, base in pairs:
        a = q[label][:, 2]
        b = q[base][:, 2]
        yes = truth[:, 2]
        log = np.where(yes, np.log(b / a), np.log((1 - b) / (1 - a)))
        brier = (a - yes) ** 2 - (b - yes) ** 2
        reports = summary[label + "_vs_" + base] = {}
        for sample, select in dict(
            full=np.ones(n, bool), other=~disc, discovery=disc
        ).items():
            reports[sample] = {}
            for key in (*years, "pooled"):
                take = use[:, 2] & select
                if key != "pooled":
                    take &= y == key
                page = reports[sample][str(key)] = dict(n=int(take.sum()))
                weights = w @ np.bincount(bins[take], minlength=w.shape[1])
                for m, x in (("logloss", log), ("brier", brier)):
                    nums = w @ np.bincount(
                        bins[take], weights=x[take], minlength=w.shape[1]
                    )
                    lo, hi, cap = np.quantile(
                        nums / weights, [0.025, 0.975, 1 - 0.05 / 32]
                    )
                    page[m] = dict(
                        point=x[take].mean(), lo=lo, hi=hi, upper_adjusted=cap
                    )
    return d, q, disc, pairs, summary


def check(case):
    return v.verify(*case, family=32, draws=v.DRAWS)


def test_paired_replay_and_support(case):
    out = check(case)
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    assert out["verified"] and out["points"] == 48 and out["intervals"] == 6
    assert out["discovery"] + out["other"] == out["support"][2]
    assert out["max_error"] < 1e-12


@pytest.mark.parametrize(
    "key",
    ["mask", "times", "reason", "discovery", "n", "point", "upper", "lo", "scope"],
)
def test_detects_corruption(case, key):
    d, q, disc, pairs, report = case
    if key == "mask":
        d["mask"][d["state"] == 5, 2] = True
    elif key == "times":
        d["mature_ns"][-1] += 1
    elif key == "reason":
        d["reason"][d["state"] < 0] = 2
    elif key == "discovery":
        disc[:2] = disc[:2][::-1]
    elif key == "n":
        report["week_vs_half"]["full"]["2022"]["n"] += 1
    elif key == "point":
        report["week_vs_half"]["other"]["2024"]["brier"]["point"] *= -1
    elif key == "scope":
        case = (d, q, disc, pairs[:1] * 2, report)
    elif key == "lo":
        report["week_vs_T1"]["full"]["pooled"]["brier"]["lo"] = float("nan")
    else:
        report["week_vs_T1"]["discovery"]["pooled"]["logloss"]["upper_adjusted"] += (
            0.001
        )
    with pytest.raises(ValueError, match="AUDIT_|VOL_CHECK_"):
        check(case)


@pytest.mark.parametrize("column", [0, 1, 2, 3, 4])
def test_reject_invalid_counterfactual_even_on_incomplete(case, column):
    d, q, *_ = case
    q["week"][d["state"] < 0, column] = np.nan if column == 2 else 0.125
    with pytest.raises(ValueError, match="VOL_CHECK_U_ONLY"):
        check(case)


def test_real_geometries_match_fxprobe_without_opening_inputs():
    for n, _, _ in v.COUNTS.values():
        last = (n // 256) * 256 - 1
        assert np.array_equal(
            np.arange(v.PROBES) * last // (v.PROBES - 1),
            np.linspace(0, last, v.PROBES, dtype=np.int64),
        )
