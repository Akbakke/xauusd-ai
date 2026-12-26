"""Synthetic integration checks. Never read a real checkpoint or outcome here."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from gx1.audit import native_m5_volatility_v1 as j
from gx1.audit import native_m5_volatility_report_v1 as report
from gx1.audit import native_m5_first_passage_training_run_v1 as runner


@pytest.mark.parametrize(
    "role,expected",
    [("vwhole", 3968), ("vparts", 3328), ("vpath", 4160), ("vscore", 0)],
)
def test_restricted(role, expected):
    p = j.protocol(role)
    assert json.loads(json.dumps(p, allow_nan=False)) == p
    assert (
        p["max_calls"] == expected
        and p["optimizer_updates"] == 0
        and len(p["pairs"]) == 11
    )
    assert role in runner.NO_FIT and role not in runner.HYBRID_FITS
    assert not any(p[k] for k in ("TEST", "selection", "dev", "scale"))
    assert not j.valid_updates(role, dict(optimizer_updates=1, outputs={}))
    assert len(j.outputs(role)) == (0 if role == "vscore" else 3)


@pytest.mark.parametrize("y", j.ex.COUNTS)
def test_same_positions_or_frozen_discovery(y):
    n = j.ex.COUNTS[y][1]
    i = j.prior_report.sample(n)
    mask = np.zeros(n, bool)
    mask[i] = True
    t = np.arange(n, dtype=np.int64) * j.routes.HOUR
    control = np.full((n, 5), 0.51)
    out = dict(
        issue=t,
        rows=np.arange(n),
        discovery=mask,
        control=control,
        week_rows=np.arange(n),
        week_raw=np.full(control.shape, np.nan),
    )
    obs = dict(
        positions=i,
        rows=i,
        issue=t[i],
        donor_rows=i,
        donor_issue=t[i],
        control=control[i],
        alternatives=np.full((len(i), 14, 5), 0.4),
    )
    obs["alternatives"][:, 3] = 0.57
    provider = SimpleNamespace(issue_ns=t)
    j.discovery(out, obs, provider)
    assert np.all(out["week_raw"][i] == 0.57) and np.isnan(out["week_raw"][~mask]).all()
    for role, arms in j.ARMS.items():
        counts = {k: np.zeros(n, int) for k in arms}
        if role == "vwhole":
            counts["week"][i] = 1
        for positions, keys in j.schedule(role, mask):
            assert len(positions) % 256 == n % 256
            for k in keys:
                counts[k][positions] += 1
        assert all((v == 1).all() for v in counts.values())
    obs["donor_issue"][0] += 1
    with pytest.raises(ValueError, match="VOL_DISCOVERY_KEYS"):
        j.discovery(out, obs, provider)


def test_isolate_direction_and_decompose():
    r = np.random.default_rng(112)
    base = r.uniform(0.1, 0.9, (700, 5))
    alternative = r.uniform(0.1, 0.9, base.shape)
    q = j.isolate(base, alternative)
    assert np.array_equal(q[:, 2], alternative[:, 2])
    assert np.array_equal(q[:, [0, 1, 3, 4]], base[:, [0, 1, 3, 4]])
    state = np.arange(len(q)) % 7 - 1
    y, use = j.m.labels(state)
    d = dict(state=state)
    result = report._mechanism(
        d,
        dict(week=q, T1=base),
        dict(week=alternative),
        dict(all=np.ones(len(q), bool)),
    )["all"]["week"]
    t = use[:, 2]
    delta = report.c._loss(y[t, 2], q[t, 2]) - report.c._loss(y[t, 2], base[t, 2])
    assert result["log_retained"] + result["log_switched"] == pytest.approx(
        delta[:, 0].mean()
    )
    assert sum(
        result["brier_" + k] for k in ("mean", "dispersion", "covariance")
    ) == pytest.approx(delta[:, 1].mean())
    assert result["lost"] + result["fixed"] == result["switched"]
    bad = q.copy()
    bad[-1, 0] = np.nan
    with pytest.raises(ValueError):
        j.isolate(base, bad)


def test_paired_calendar_and_raw_activity(monkeypatch):
    # Calendar weeks with no eligible outcomes stay in the resampling lattice.
    t = np.arange(500) * j.m.DAY // 2
    _, use = j.m.labels(np.arange(len(t)) % 7 - 1)
    use[:15] = False
    r = np.random.default_rng(912)
    q = {k: r.uniform(0.1, 0.9, (len(t), 5)) for k in ("T1", "week")}
    masks = dict(full=t >= 0, other=t % 7 != 0)
    monkeypatch.setattr(j, "DRAWS", 400)
    monkeypatch.setattr(j, "PAIRS", (("week", "T1"),))
    summary, activity, _ = report.summary(
        dict(mask=use), q, {"week": q["week"]}, masks, dict(pooled=t >= 0), [t]
    )
    assert activity["week"]["pooled"]["brier"]["point"] == pytest.approx(
        ((q["week"][:, 0] - use[:, 1]) ** 2 - (q["T1"][:, 0] - use[:, 1]) ** 2)[
            use[:, 0]
        ].mean()
    )
    delta = report.c._loss(use[:, 3], q["week"][:, 2]) - report.c._loss(
        use[:, 3], q["T1"][:, 2]
    )
    for name, take in masks.items():
        rows = take & use[:, 2]
        result = summary["week_vs_T1"][name]["pooled"]
        assert result["n"] == rows.sum()
        assert result["logloss"]["point"] == pytest.approx(delta[rows, 0].mean())
        assert result["brier"]["upper_adjusted"] >= result["brier"]["hi"]


def test_gate_compares_both_controls(monkeypatch):
    q = {k: np.full((10, 5), 0.5) for k in ("week", "T1", "half")}
    d = {"mask": np.ones((10, 5), bool)}
    comp = {}
    page = dict(
        tasks=dict(U=dict(correct_up=2, correct_down=2)),
        six=dict(logloss=0.3, brier=0.1),
        marginals=dict(activity=dict(brier=0.1)),
        followup=dict(all=dict(caught_reversals=1, kept_continuations=1)),
    )
    windows = {}
    for sample in ("full", "other"):
        windows[sample] = {}
        for name in ("2022", "2023", "2024", "pooled"):
            windows[sample][name] = dict(
                models=dict.fromkeys(q, page), followup_supported=dict.fromkeys(q, True)
            )
            for k in ("T1", "half"):
                comp.setdefault("week_vs_" + k, {}).setdefault(sample, {})[name] = dict(
                    supported=True,
                    logloss=dict(point=-0.1, upper_adjusted=-0.01),
                    brier=dict(point=-0.05),
                )
    monkeypatch.setattr(report.matched, "_intervals", lambda *args, **kwargs: {})
    monkeypatch.setattr(report.matched, "_risk", lambda *args, **kwargs: dict(harm=[]))

    def verdict():
        return report._assessment(d, q, {}, {}, [], windows, comp)[0]["candidate"]

    assert verdict() == "PASS"
    comp["week_vs_half"]["other"]["pooled"]["logloss"]["upper_adjusted"] = 0.01
    assert verdict() == "UAVKLART"
    comp["week_vs_T1"]["full"]["2024"]["logloss"]["point"] = 0.04
    assert verdict() == "AVVIST"
