"""Small synthetic controls for the preregistered comparison. No GX1 data."""

import json
import numpy as np
import pytest
from gx1.audit import native_m5_hybrid_comparison_v1 as c


def test_boundaries():
    reg = np.array(
        [
            [np.log(0.8), 0.25, -1, 0],
            [np.log(1.25), 0.5, 1, 0],
            [-1, 0.1, 1, 0],
            [1, 0.7, -1, 0],
        ]
    )
    z = c._regimes(reg)
    assert z["relative_normal"].tolist() == [True, True, False, False]
    assert [
        np.flatnonzero(z["new_" + k]).item()
        for k in ("transition", "up", "sideways", "down")
    ] == [0, 1, 2, 3]
    reg[3, 2] = 0
    with pytest.raises(ValueError, match="REGIMES"):
        c._regimes(reg)


def test_slots_preserve_denominators_and_missing_replicates():
    d = np.array([[0.1, 0.2], [-0.1, 0.0], [0.9, 0.1]])
    slots = np.array([0, 0, 1])
    wt = np.array([[1, 1], [2, 0], [0, 2]])
    s = c._intervals(wt, c._weekly(d, slots, 2))
    assert s["logloss"]["point"] == pytest.approx(0.3)
    assert s["brier"]["hi"] == pytest.approx(0.1)
    assert c._intervals(wt, c._weekly(d[:2], slots[:2], 2))["logloss"] is None


def _case():
    labels = (*c.YEARS, "active", "pooled")
    model = dict(
        tasks=dict(U=dict(correct_up=9, correct_down=11)),
        followup=dict(all=dict(caught_reversals=4, kept_continuations=7)),
        six=dict(logloss=1.0, brier=0.6),
        marginals=dict(activity=dict(brier=0.2)),
    )
    names = ("regime", "T1", "constant")
    windows = {
        k: dict(
            models={n: model for n in names},
            followup_supported={n: True for n in names},
        )
        for k in labels
    }
    scores = {
        "regime_vs_" + name: {
            k: dict(
                supported=True,
                logloss=dict(point=-0.1, hi=-0.01),
                brier=dict(point=-0.1),
            )
            for k in labels
        }
        for name in ("constant", "T1", "fixed")
    }
    return windows, scores


def test_requires_constant_and_simultaneous_limits():
    windows, scores = _case()

    def state():
        return c._decision(windows, scores, dict(harm=[]))["status"]

    assert state() == "PASS"
    scores["regime_vs_constant"]["active"]["logloss"]["hi"] = 0
    assert state() == "UAVKLART"
    scores["regime_vs_constant"]["active"]["brier"]["point"] = 0.01
    assert state() == "AVVIST"
    scores["regime_vs_constant"]["2024"]["supported"] = False
    assert state() == "UAVKLART"


def test_synthetic_paired_family(monkeypatch):
    n = 240
    issue = np.concatenate(
        [np.arange(n) * c.law.DAY + k * 365 * c.law.DAY for k in range(3)]
    )
    year = np.repeat([2022, 2023, 2024], n)
    labels = np.tile([1, 2], 3 * n // 2)
    y = labels == 1
    book = dict(mask=c.law.labels(labels)[1], year=year, issue=issue)
    f = {}
    for name in (
        "T1",
        "S",
        "R",
        "S0",
        "MultiRocket",
        "HYDRA",
        "TS",
        "TR",
        "SR",
        "fixed",
        "constant",
        "regime",
    ):
        q = np.full((len(issue), 5), 0.5)
        q[:, 2] += np.where(y, 1, -1) * (0.2 if name == "regime" else 0.1)
        f[name] = q, c.law.law(q)
    periods = {k: year == int(k) for k in c.YEARS}
    periods.update(active=year >= 2023, pooled=year >= 2022)
    # Exercise the same pairing with a bounded test fixture.
    draw = c.pool.stratified
    monkeypatch.setattr(c.pool, "stratified", lambda axis, **k: draw(axis, draws=16))
    raw, robust = c._infer(
        book, f, {"all": year >= 2022, "empty": year < 2022}, periods
    )
    assert raw["regime_vs_constant"]["active"]["n"] == 480
    assert "2022" not in raw["regime_vs_constant"]
    assert raw["regime_vs_T1"]["pooled"]["logloss"]["point"] == pytest.approx(
        np.log(0.6 / 0.7)
    )
    assert (
        robust["family"] == 28 and robust["unresolved"] == 14 and robust["harm"] == []
    )
    json.dumps([raw, robust], allow_nan=False)
