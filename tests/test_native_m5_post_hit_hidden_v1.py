"""Mechanical and temporal integrity checks. All data are synthetic."""

import json
import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_hidden_v1 as j


def fixture(year):
    rng = np.random.default_rng(year)
    lo, hi, _ = j.a.base.year_bounds(year)
    issue = np.arange(lo, hi - j.DAY, j.DAY // 10, dtype=np.int64)
    n = len(issue)
    x = rng.normal(size=(n, 128)).astype(np.float32)
    z = x[:, 0].astype(float) * 0.06
    prob = j.residual.level.replace_side(np.repeat([[0.02, 0.49, 0.49]], n, axis=0), z)
    side = rng.integers(1, 3, n)
    side[::17] = 0
    side[::29] = -1
    d = dict(
        rows=np.arange(n),
        issue=issue,
        recent=z,
        history=z * 0.7,
        side=side,
        issued=side >= 0,
        state=rng.integers(1, 7, n),
        pcontrast=z * 0.9,
        recent_prior=np.zeros(n),
    )
    return d, dict(hidden=x, rows=d["rows"], issue=issue, probs=prob)


@pytest.mark.parametrize("year", j.grad.YEARS)
def test_cut_and_future_invariance(year):
    d, c = fixture(year)
    fit, later = j.split(d["issue"], year)
    cut = int(np.datetime64(f"{year}-07-01", "ns").astype(np.int64))
    assert d["issue"][fit.stop - 1] + j.DAY < cut == d["issue"][fit.stop] + j.DAY == d["issue"][later.start]
    beta, trace = j.fit_prefix(d, c["hidden"], fit)
    assert len(trace["objective"]) == 5 and trace["rows"] == int((d["side"][fit] > 0).sum())
    assert np.array_equal(j.predict(d["recent"], c["hidden"], c["probs"], beta * 0), d["recent"])
    d["side"][fit.stop :] = 2
    d["recent"][fit.stop :] = 19
    c["hidden"][fit.stop :] = 123
    again, page = j.fit_prefix(d, c["hidden"], fit)
    assert np.array_equal(beta, again) and page == trace
    broken = d["issue"].copy()
    broken[-1] = j.a.base.year_bounds(year)[1] - j.DAY
    with pytest.raises(Exception, match="HREAD_YEAR"):
        j.split(broken, year)
    with pytest.raises(Exception, match="HREAD_RAW"):
        j.predict(d["recent"], c["hidden"], c["probs"], beta)


def test_differential():
    d, c = fixture(2024)
    sl, _ = j.split(d["issue"], 2024)
    x = c["hidden"][sl].astype(float)
    y = d["side"][sl] == 1
    base = d["recent"][sl]
    zero = np.zeros(128)

    def f(b):
        return j.residual.objective(b, x, y, np.ones(len(y)), base, 0.12)

    _, g, H = f(zero)
    v = np.linspace(-0.07, 0.07, len(g))
    eps = 1e-5
    hi, lo = f(v * eps), f(-v * eps)
    assert abs((hi[0] - lo[0]) / (2 * eps) - g @ v) < 1e-9
    assert np.max(abs((hi[1] - lo[1]) / (2 * eps) - H @ v)) < 1e-9


def test_roundtrip_and_score(monkeypatch):
    p = dict(
        role=j.ROLE,
        output_names=[j.CK],
        trajectory=dict(recipe=j.recipe()),
        folds={},
        inputs={},
        updates_per_arm=4,
        selection=False,
        dev_scored=False,
        TEST_authorized=False,
        full_epoch=False,
        scaling_authorized=False,
    )
    files = {}
    guard = dict(physical_payload_opens=[], denied_attempts=[])
    for year, name in zip(j.grad.YEARS, j.grad.FILES, strict=True):
        key = str(year)
        d, c = fixture(year)
        files[key] = d
        files[name] = c
        axis = dict(
            issue_ns_sha256=j.scored.check.decade.digest(d["issue"]),
            source_rows_sha256=j.scored.check.decade.digest(d["rows"]),
        )
        p["folds"][key] = dict(file=key, axis=axis, result=dict(table=year))
    p["inputs"] = {k: dict(path=k) for k in files}

    def save(plan, k, data):
        files[k] = {n: v.copy() for n, v in data.items()}
        return dict(arrays=dict(path=k))

    def load(ref, guard, keys):
        guard["physical_payload_opens"].append(ref["path"])
        return files[ref["path"]]

    monkeypatch.setattr(j, "read", lambda r: r)
    monkeypatch.setattr(j.scored, "tables", lambda d, year: year)
    monkeypatch.setattr(j.a, "load_named", load)
    monkeypatch.setattr(j.a, "save", save)
    stratified = j.pool.stratified
    monkeypatch.setattr(j.pool, "stratified", lambda xs: stratified(xs, 100))
    r = j.measure(p, guard)
    assert r["optimizer_updates"] == 12 and not r["sequence_updates"]
    assert len(r["months"]) == 18 and r["first_and_turn_unchanged"]
    assert all(m[-2:] >= "07" for m in r["months"])
    assert len(r["pages"]) == 4 and r["decision"]["status"] == "FAIL"
    assert json.loads(json.dumps(r, allow_nan=False)) == r
    pages = r["pages"]
    pages["2024"]["ordered_scores"]["candidate"]["correct"] = 0
    for s in r["months"].values():
        s["candidate"]["up_bias"] = 1
    stops = j.decision(pages, r["months"])["stops"]
    assert "2024_ordered_correct" in stops and "pooled_monthly_bias" in stops
