"""Only synthetic prefixes and previously frozen synthetic files."""

import json

import numpy as np
import pytest

from gx1.audit import native_m5_hybrid_matched_report_v1 as report
from tests.test_native_m5_hybrid_experiment_v1 import plan as plan, save, synthetic
from tests.test_native_m5_hybrid_matched_scores_v1 import _case

j = report.j
ex, m = j.ex, j.m


def test_registration():
    assert len(set(j.PAIRS)) == j.scores.FAMILY
    for role in j.boot.MATCHED:
        v = j.protocol(role)
        assert v == json.loads(json.dumps(v, allow_nan=False))
        assert not (v["TEST"] or v["dev"] or v["selection"])
    assert j.budget("mxlong") == j.budget("mxtwo") == 27300
    assert j.budget("mxend") == 14025


def test_last_candle_and_replay(plan, monkeypatch):
    n = 140
    monkeypatch.setattr(ex, "COUNTS", {2022: (n, n)})
    book = synthetic(n)
    fit, later = ex.origin(book, 2022)
    features = ex.prices(book)
    first = {}
    for role in ("hyinit", "hys", *j.MECH, "mxend", "mxpool", "mxlong", "mxtwo"):
        plan["role"] = role
        run = j.step if role.startswith("mx") else ex.feature_stage
        arrays, proof = run(plan, {}, book, features, 2022, fit, later)
        json.dumps(proof, allow_nan=False)
        first[role] = save(plan, role, 2022, arrays)
        if role in j.FULL or role == "mxpool":
            assert proof["intervention"]["0"]["representation"] == 64
            assert np.allclose(arrays["p"].sum(1), 1)
        if role in j.TWO:
            prior = first[j.LINKS[role][0]]
            assert arrays["encoder_first_sha"] == ex.enc.digest(
                {k[8:]: v for k, v in prior.items() if k.startswith("encoder_net_")}
            )
    assert first["mxwarm"]["expected_cold_sha"] == first["mxcold"]["verified_cold_sha"]
    assert first["mxlong"]["encoder_endpoint_direct"][-1] == 0
    assert np.all(first["mxtwo"]["encoder_endpoint_direct"] == n * 2)
    assert (first["mxend"]["encoder_endpoint_hidden_grad"][:, -1] == n).all()
    ix = later + ex.enc.LENGTH
    x = features[1].copy()
    enc = j.extract(first["hys"], "encoder_")
    orig = j.recent(enc, x, ix)[0]
    x[ix[65] + 1 :] = 0
    assert np.allclose(orig[65], j.recent(enc, x, ix[65:66])[0][0], atol=1e-5)


def test_free_intercept_and_shifted_negative_control():
    rng = np.random.default_rng(240)
    x = rng.normal(size=(6400, 7))
    t = np.arange(len(x)) * m.DAY // 4
    y = np.where(x[:, 0] > 0.4, 1, 2)
    y[x[:, 1] > 0] = 0
    v = np.ones(x.shape[1] + 1) * 0.1
    selected = y > 0

    def fn(b):
        return j.objective(b, x[selected], y[selected] == 1, -0.2)

    g = np.array([(fn(v + h)[0] - fn(v - h)[0]) / 2e-5 for h in 1e-5 * np.eye(len(v))])
    np.testing.assert_allclose(g, fn(v)[1], atol=1e-8)
    for shift in (0, 317):
        state = np.roll(y, shift)
        ck, _ = m.readout(x, state, t)
        trial, proof = j.intercept(x, state, ck)
        assert j.check_fit(proof)
        for name in ("mu", "sd", "prior"):
            np.testing.assert_array_equal(ck[name], trial[name])
        before, after = [m.predict(x, c)[0] for c in (ck, trial)]
        cols = [0, 1, 3, 4]
        assert np.array_equal(before[:, cols], after[:, cols])
        assert not np.array_equal(before[:, 2], after[:, 2])
        delta = np.mean(
            (after[selected, 2] - after[selected, 2].mean())
            * (2 * (y[selected] == 1) - 1)
        )
        assert abs(delta) < 0.03 if shift else delta > 0.08


def test_gate_reconstruction_and_diagnostics(monkeypatch):
    d, a, b, c, prior, groups = _case(monkeypatch)
    d["regime"] = np.zeros((len(a), 4))
    r = np.array(
        [
            [np.log(z), e, s, 0]
            for e, s in ((0, 0), (0.25, -1), (0.5, 1), (0.5, -1))
            for z in (0.79, 1.0, 1.26)
        ]
    )
    np.testing.assert_array_equal(j.cells(r), np.eye(12))
    q = {k: c for k in j.REPORT}
    q.update(prior=prior, hys=a, hyr=b)
    q["hys"] = a.copy()
    q["hys"][:, 0] = 0.1
    stack = np.stack([m.law(q[k]) for k in ex.ARMS], 1)
    wt = np.full((len(a), 3), 1 / 3)
    mix = m.condition(m.combine(stack, wt), prior)[0]
    weights = report.effective_weights(wt, stack, mix)
    assert (weights[:, 1] < wt[:, 1]).all()
    with pytest.raises(ValueError, match="MX_GATE_LAW"):
        report.effective_weights(wt, stack, b)
    for k in report.GATES:
        q[k] = mix
    row = report._gate_report(q, {k: wt for k in report.GATES}, d, groups)
    assert len(row["mxgate"]["months"]) == 36
    assert report._diagnostics(q, d)["pooled"]["pairs"]["T1__mxlong"]["n"] == len(a)
    # The synthetic helper limits draws. Restore the real 10k primary matrices for this replay.
    monkeypatch.undo()
    monkeypatch.setattr(j.scores, "COUNTS", {k: (288, 288, 288) for k in ex.COUNTS})
    for gate in (True, False):
        key = "mxgate" if gate else "mxend"
        out = j.scores.compare(d, q[key], b, c, prior, groups, active=gate)
        report._audit(q, d, report.control.ledger(d), out, key, "hyr")
        assert out["verified"]
