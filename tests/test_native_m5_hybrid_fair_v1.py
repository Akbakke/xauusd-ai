"""Locked GX1 fair controls. Only synthetic time axes and tensors."""

import json
import numpy as np
import pytest

from gx1.audit import native_m5_hybrid_fair_v1 as j
from gx1.audit import native_m5_hybrid_fair_report_v1 as report
from tests.test_native_m5_hybrid_experiment_v1 import plan as plan, save, synthetic
from tests.test_native_m5_hybrid_matched_scores_v1 import _case

ex, c, m = j.ex, j.context, j.m


def test_hypotheses_and_limits():
    assert len(set(j.PAIRS)) == 16
    assert set(j.boot.FAIR) == set(j.LINKS)
    for role in j.boot.FAIR:
        recipe = j.protocol(role)
        assert json.loads(json.dumps(recipe, allow_nan=False)) == recipe
        assert not any(recipe[k] for k in ("selection", "dev", "TEST", "scale"))
        assert recipe["support"]["upper_percentile"] == 0.996875
        assert 1 / (recipe["support"]["draws"] + 1) < 0.05 / 16 / 912
    assert j.budget("fxorig") == 14025
    assert j.budget("fxwarm") == 30 and j.budget("fxcold") == 15
    assert j.outputs("fxaudit") == [c.FILE] and j.outputs("fxscore") == []
    assert set(j.LINKS["fxscore"]) == set(j.REPORT) | {"fxprobe"}


def make_book(n=140):
    rng = np.random.default_rng(1904)
    book = synthetic(n)
    # Enough observed bars for a D1 predecessor and for a gap in the warmup.
    t = np.r_[book["issue"][0] - np.arange(40000, 0, -1) * ex.data.BAR, book["issue"]]
    t[:39932] -= 2 * m.DAY
    cl = rng.lognormal(4, 0.05, len(t))
    px = np.column_stack([cl, cl + 0.3, cl - 0.1, cl])
    px[-len(book["issue"]) :] = book["ohlc"]
    rows = book["rows"] = np.arange(40000, len(t))
    tf = np.column_stack(
        [
            j.foundation.bars(t, px, k)[0][
                np.searchsorted(j.foundation.bars(t, px, k)[0], t[rows], side="right")
                - 1
            ]
            for k in j.foundation.GRID
        ]
    )
    book.update(pre_issue=t[39904:40000], pre_ohlc=px[39904:40000], tf_closed_ns=tf)
    return book, t, px


def test_published_history_and_all_future_prices(plan):
    book, t, px = make_book()
    rows = book["rows"]
    plan.update(output_names=[c.FILE])
    item = c.publish(plan, {}, t, px, book)[c.FILE]
    tape = ex.a.load_named(item["arrays"], {}, c.KEYS)
    assert np.all(tape["closed"] <= tape["time"][:, None])
    assert np.max(tape["channels"][:, 7]) > 1
    x = c.features(tape, False)
    assert np.array_equal(x[97:], ex.prices(book)[1][1:])
    assert np.array_equal(
        j._expanded(x, c.L + np.arange(8)),
        j._expanded(ex.prices(book)[1], 96 + np.arange(8)),
    )
    ix = 156
    px[rows[ix] + 1 :] *= 2
    other = c.build(t, px, rows)
    assert np.array_equal(other["channels"][: ix + c.L], tape["channels"][: ix + c.L])
    assert not np.array_equal(other["channels"], tape["channels"])
    tape["closed"][44, 3] = tape["time"][44] + 1
    with pytest.raises(ValueError, match="FAIR_TAPE_REPLAY"):
        c.replay(tape, book)


def test_mechanics_serialized_before_full_fit(plan, monkeypatch):
    n = 336
    monkeypatch.setattr(ex, "COUNTS", {2022: (n, n)})
    book, t, px = make_book(n)
    tape = c.build(t, px, book["rows"])
    features = {k: c.features(tape, k) for k in (False, True)}
    fit, later = ex.origin(book, 2022)

    def prev(role):
        return ex.read_previous(plan, {}, role, 2022, book, fit, later)

    for role in j.MECH:
        plan["role"] = role
        out, proof = j._mechanics(plan, book, 2022, fit, later, features, prev, "cpu")
        save(plan, role, 2022, out)
        assert set(proof["arms"]) == set(j.FULL)
        if role == "fxinit":
            for v in proof["arms"].values():
                assert min(v["initial_readout"]["gradient"]) > 0
        json.dumps(proof, allow_nan=False)
    monkeypatch.setattr(j, "_effect", lambda *_: {})
    plan["role"] = "fxorig"
    prepared, proof = j._fit(plan, {}, book, 2022, fit, later, features, prev, "cpu")
    save(plan, "fxorig", 2022, prepared)
    loaded = report._only(plan, {}, ex.filename("fxorig", 2022))
    assert np.array_equal(loaded["q"], prepared["q"])
    assert np.array_equal(loaded["p"], m.law(loaded["q"]))
    plan["reference_views"] = {"2022": proof["encoder"]["views_sha"]}
    for k in ("fxzero", "fxpool", "fxmarket", "fxcompact", "fxmtf"):
        plan["role"] = k
        tr, sc, extra, info, nsteps, _ = j._design(
            plan, {}, book, 2022, fit, later, features, prev, "cpu"
        )
        assert tr.shape == sc.shape == (n, 128 if k == "fxcompact" else 320)
        assert nsteps == (0 if k in j.DERIVED else 11)
        if k in j.DERIVED:
            assert np.array_equal(tr, prepared["repr_" + j.DERIVED[k] + "_train"])
        if k == "fxmarket":
            assert (
                info["encoder"]["market_grad"] > 0
                and info["encoder"]["masked_input_grad"] == 0
            )


def test_fair_draws_and_scope(monkeypatch):
    d, a, b, t, z, groups = _case(monkeypatch)
    out = j.mx.scores.compare(d, a, b, t, z, groups, **j.SCOPE)
    annual = out["contrasts"]["trial_vs_baseline"]["pooled"]
    assert "upper_adjusted" in annual["logloss"] and "upper995" not in annual["logloss"]
    assert out["robustness"]["family"] == 912 and out["robustness"]["draws"] == 400000
    assert out["decision"]["family_size"] == 16
    assert out["decision"]["status"] == "AVVIST"
    with pytest.raises(ValueError):
        j.mx.scores.protocol(family=16, draws=200000)


def test_donor_diagnostics_alignment():
    rng = np.random.default_rng(32)
    batches = []
    for y in ex.COUNTS:
        ix = report.sample(ex.COUNTS[y][1])
        issue = (
            int(np.datetime64(f"{y}-01-01", "ns").astype(np.int64)) + ix * ex.data.BAR
        )
        state = rng.integers(0, 6, len(ix))
        control = rng.uniform(0.42, 0.58, (len(ix), 5))
        other = np.repeat(control[:, None], j.ROUTES, 1)
        batches.append((dict(issue=issue, control=control, alternatives=other), state))
    report0 = report.donors(batches)
    assert len(report0["routes"]) == 14 and all(
        v["delta_log"] == v["changed"] == 0 for v in report0["routes"].values()
    )


def test_repeated_donor_in_gap_keeps_every_issue():
    # Three distinct issuance times land in the same prior closure.
    class Provider:
        issue_ns = np.array([2, 3, 8, 9, 10, 11, 12], dtype=np.int64) * m.DAY
        input_ready = np.ones(7, dtype=bool)

        def gather(self, ix, max_rows):
            assert ix.tolist() == [0, 1] and max_rows == ex.a.B
            return dict(x=ix[:, None], mask=ix == 1)

    rows = ex.t.paths.donors(Provider(), np.array([3, 4, 5, 6]))
    assert rows.tolist() == [0, 1, 1, 1]
    value = report._donor_batch(Provider(), rows)
    assert np.array_equal(value["x"][:, 0], rows)
    assert value["mask"].tolist() == [False, True, True, True]
