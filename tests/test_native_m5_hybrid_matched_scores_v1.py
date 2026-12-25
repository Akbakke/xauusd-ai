"""Small synthetic only. No archives, fitting, GPU or network access."""

import json

import numpy as np
import pytest

from gx1.audit import native_m5_hybrid_matched_scores_v1 as s


def _case(monkeypatch):
    # One 24-bar cluster per month. A mix of continuations and turns.
    day = s.c.law.DAY
    months = np.arange("2022-01", "2025-01", dtype="datetime64[M]")
    t = np.repeat(months.astype("datetime64[ns]").astype(np.int64), 24)
    i = np.arange(len(t)) % 24
    t += (day // 288) * i
    n = len(t)
    years = np.repeat([2022, 2023, 2024], n // 3)
    up = (i % 2) == 0
    high = up == (i % 4 < 2)
    side = np.where(i == 0, 0, np.where(high, 1, -1))
    first = np.column_stack((up, ~up)).astype(int)
    state = np.where(up, 1, 2)
    d = dict(
        issue=t,
        rows=np.arange(n),
        year=years,
        last_input_ns=t.copy(),
        mature_ns=t + day // 24,
        day_mature_ns=t + day,
        tf_closed_ns=np.repeat(t[:, None], 5, axis=1),
        state=state,
        mask=s.c.law.labels(state)[1],
        valid=np.ones(n, bool),
        recheck=side,
        past=side,
        h1_atr=np.ones(n),
        ohlc=np.column_stack((np.ones(n), 1 + high, 1 - (~high), np.ones(n))),
        origins=np.column_stack((side == 1, side == -1, np.zeros(n))),
        first=first,
        seen=np.ones((n, 12), bool),
        full=np.ones(n, bool),
        reason=np.zeros(n),
        net=np.zeros(n),
        rise=np.ones(n),
        fall=np.ones(n),
        adverse=np.zeros((n, 2, 2)),
    )
    monkeypatch.setattr(s, "COUNTS", {k: (288, 288, 288) for k in (2022, 2023, 2024)})
    orig = s.c.pool.stratified
    monkeypatch.setattr(
        s.c.pool, "stratified", lambda axis, *, draws: orig(axis, draws=96)
    )

    def q(gap):
        x = np.full((n, 5), 0.5)
        x[:, 2] += np.where(up, gap, -gap)
        return x

    groups = {
        "all": i >= 0,
        **{"g" + str(k): i >= 0 for k in range(10)},
        **{"insufficient" + str(k): i < 1 for k in range(46)},
    }
    return d, q(0.2), q(0.1), q(0.25), q(0), groups


def test_two_controls_and_common_denominators(monkeypatch):
    args = _case(monkeypatch)
    out = s.compare(*args)
    json.dumps(out, allow_nan=False)
    assert out["decision"]["status"] == "AVVIST"
    assert out["decision"]["comparators"]["baseline"]["status"] == "PASS"
    assert "pooled_logloss" in out["decision"]["comparators"]["T1"]["failed"]
    assert not out["decision"]["eligible_for_followup"]
    assert (
        out["robustness"]["family"] == 912
        and out["robustness"]["unresolved"] == 46 * 2 * 4 * 2
    )
    assert len(out["months"]) == 36
    page = out["windows"]["pooled"]["models"]["trial"]
    assert page["tasks"]["U"]["n"] == 864
    assert page["last_issue_ns"] == args[0]["issue"][-1]
    for name, b in (("T1", 0.75), ("baseline", 0.6)):
        row = out["contrasts"]["trial_vs_" + name]["pooled"]
        assert row["logloss"]["point"] == pytest.approx(np.log(b / 0.7))
        assert row["brier"]["point"] == pytest.approx(0.3**2 - (1 - b) ** 2)
        assert row["logloss"]["upper995"] == pytest.approx(row["logloss"]["point"])
        assert row["logloss"]["lo"] == pytest.approx(row["logloss"]["hi"])


def test_equal_controls_and_no_credit_for_warmup(monkeypatch):
    d, trial, b, t1, r, g = _case(monkeypatch)
    warm = d["year"] == 2022
    t1[~warm] = b[~warm]
    trial[warm, 2] = 1 - trial[warm, 2]
    out = s.compare(d, trial, b, t1, r, g, active=True)
    assert out["decision"]["same_as_T1"] and out["decision"]["eligible_for_followup"]
    assert out["robustness"]["family"] == 342
    assert set(out["contrasts"]) == {"trial_vs_baseline"}
    assert set(out["windows"]) == {"active", "2023", "2024"}
    assert len(out["months"]) == 24 and min(out["months"]) == "2023-01"
    assert out["windows"]["active"]["models"]["trial"]["tasks"]["U"]["correct"] == 576
    assert out["decision"]["development_authorized"] is False


def test_support_and_regression_guards(monkeypatch):
    d, x, b, _, p, g = _case(monkeypatch)
    out = s.compare(d, x, b, b, p, g)
    wnd, ci, risk = (out[k] for k in ("windows", "contrasts", "robustness"))

    def gate():
        return s._decision(wnd, ci, risk, ("baseline",), False)

    assert gate()["status"] == "PASS"
    a = ci["trial_vs_baseline"]
    a["pooled"]["logloss"]["upper995"] = 0
    assert gate()["status"] == "UAVKLART"
    a["pooled"]["logloss"]["upper995"] = -0.002
    for y in ("2022", "2023"):
        a[y]["logloss"]["point"] = 0
    assert "baseline_stability" in gate()["failed"]
    a["2022"]["logloss"]["point"] = -0.01
    assert gate()["status"] == "PASS"
    t = wnd["2024"]["models"]["trial"]
    t["six"]["logloss"] += 1
    t["six"]["brier"] += 1
    t["marginals"]["activity"]["brier"] += 0.01
    t["tasks"]["U"]["correct_up"] -= 1
    t["tasks"]["U"]["correct_down"] -= 1
    t["followup"]["all"]["caught_reversals"] -= 1
    t["followup"]["all"]["kept_continuations"] -= 1
    assert set(gate()["failed"]) == {"baseline_2024_" + v for v in s._limits(t)}
    wnd["2024"]["followup_supported"]["trial"] = False
    assert gate()["status"] == "UAVKLART"
    assert "baseline_2024_trial_followup" in gate()["missing"]


def test_pooled_bias_uses_each_folds_actual_prior():
    truth = np.array([1, 1, 0, 0], bool)
    x = np.array([0.51, 0.47, 0.47, 0.42])
    prior = np.array([0.48, 0.48, 0.52, 0.52])
    row = s.scores._binary(truth, x, direction=True)
    z = s._bias(truth, x, prior, row)
    assert z["up_bias"] == -0.25
    assert sum(z["call_bias_parts"].values()) == pytest.approx(-0.25)
    assert sum(z["brier_minus_prior"].values()) == pytest.approx(row["brier"] - 0.52**2)
    assert z["brier_minus_prior"]["dispersion"] == pytest.approx(x.var() - prior.var())


def test_joint_holm_resolution_and_missing_blocks():
    n = s.DRAWS
    assert n == 200000 and s.protocol()["family_size"] == 10
    sample = np.ones((n, 3))
    sample[:, 1] = np.linspace(0.0, 1.0, n)
    ci = s._bounds(sample, sample.sum(0), 1, True)
    assert ci["upper995"] == pytest.approx(0.995)
    assert ci["lo"] == pytest.approx(0.025) and ci["hi"] == pytest.approx(0.975)
    sample[-1, 0] = 0
    assert s._bounds(sample, sample.sum(0), 1, True) is None
    pages = {
        arm + "_" + label: {str(k): dict(confidence={}) for k in range(57)}
        for label in (*s.c.YEARS, "pooled")
        for arm in ("baseline", "T1")
    }
    pages["T1_pooled"]["3"]["confidence"]["logloss"] = dict(
        p_worse=1 / (n + 1), point=0.1
    )
    risk = s._risk(pages)
    assert risk["harm"] == [["T1_pooled", "3", "logloss"]]
    assert risk["unresolved"] == 911
    assert risk["worst"]["T1_pooled"]["logloss"] == "3"
    assert risk["groups"]["T1_pooled"]["3"]["confidence"]["logloss"][
        "holm"
    ] == pytest.approx(912 / (n + 1))


@pytest.mark.parametrize(
    "case",
    ("mask", "clock", "prior", "groups", "axis", "dtype", "probability", "recheck"),
)
def test_fail_closed(monkeypatch, case):
    d, x, b, t, p, g = _case(monkeypatch)
    if case == "mask":
        d["mask"][0, 2] = False
    if case == "clock":
        d["issue"][1] = d["issue"][0]
    if case == "prior":
        p[-1, 2] += 0.01
    if case == "groups":
        g["all"][0] = False
    if case == "axis":
        x = x[1:]
    if case == "dtype":
        x = x.astype(np.float32)
    if case == "probability":
        x[-1, 0] = np.nan
    if case == "recheck":
        d["recheck"][1] *= -1
    with pytest.raises((ValueError, RuntimeError)):
        s.compare(d, x, b, t, p, g)
