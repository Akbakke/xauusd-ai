"""Native clock ownership, context groups and fixed support on synthetic data."""

from types import SimpleNamespace
from itertools import product

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_regime_v1 as r
from tests import test_native_m5_first_passage_sequence_forward_v1 as routing


def test_protected_route(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "f", r)
    validate = routing.run.validate_route
    monkeypatch.setattr(
        routing.run, "validate_route", lambda *args: validate(*args, job=r)
    )
    for dry in (False, True):
        routing.test_exact_protected_route(dry)
    routing.test_shell_matches_only_the_exact_new_pair(tmp_path)


def provider():
    t = (
        np.datetime64("2025-01-06", "ns").astype(np.int64)
        + np.arange(8) * 5 * r.level.MINUTE
    )
    p = SimpleNamespace(
        issue_ns=t,
        input_ready=np.ones(8, bool),
        tf_values={},
        tf_tails={},
        tf_times={},
        surfaces={"multi_tf_sources": {}},
    )
    for tf, minutes in zip(r.TF, r.DURATIONS, strict=True):
        step = minutes * r.level.MINUTE
        p.tf_times[tf] = t[0] + np.arange(-2, 8) * step
        p.tf_tails[tf] = 1 + (t - t[0]) // step
        p.tf_values[tf] = np.column_stack(
            (np.arange(1, 11), np.arange(10), np.arange(10) / 10)
        )
        p.surfaces["multi_tf_sources"][tf] = SimpleNamespace(columns=r.FIELDS[::-1])

    def gather(rows, max_rows):
        return {
            "seq_" + tf.lower(): p.tf_values[tf][p.tf_tails[tf][rows], None, :]
            for tf in r.TF
        }

    p.gather = gather
    return p


def test_last_closed_bars_not_future_and_inclusive_at_close():
    p = provider()
    x, z = r.closed_context(p, p.issue_ns, 2025)
    assert np.array_equal(x[:, 1, 1], [1, 1, 1, 2, 2, 2, 3, 3])
    assert np.array_equal(x[:, 0, 1], np.arange(1, 9)) and (x[:, 4, 1] == 1).all()
    assert z["closed"]["H1"]["max_ns"] == 35 * r.level.MINUTE and z["full_gathers"] == 2
    p.tf_values["H1"][2] = np.nan
    assert np.array_equal(x, r.closed_context(p, p.issue_ns, 2025)[0])
    p.tf_tails["D1"][3] += 1
    with pytest.raises(ValueError, match="REGIME_TAIL"):
        r.closed_context(p, p.issue_ns, 2025)


def test_unready_or_missing_issue_rejected():
    p = provider()
    bad = p.issue_ns.copy()
    bad[1] += 1
    with pytest.raises(ValueError, match="REGIME_ISSUE"):
        r.closed_context(p, bad, 2025)
    p.input_ready[2] = False
    with pytest.raises(ValueError, match="REGIME_ISSUE"):
        r.closed_context(p, p.issue_ns, 2025)


def test_group_order_ties_and_no_dev_refit():
    x = np.ones((6, 5, 3))
    x[:, 2, 1:] = np.array([1, 2, 2, 4, 5, 5])[:, None]
    cuts = r.boundaries(x)
    assert cuts == dict(adx14=[2, 4], atr_bps_14=[2, 4])
    assert (
        dict(r.groups(x, cuts))["regime"]["range_proxy"].tolist()
        == [True] * 3 + [False] * 3
    )
    y = np.full((33, 5, 3), 100.0)
    y[:32, :, 0] = np.array(list(product((-1.0, 1.0), repeat=5)))
    y[32, :, 0] = 0
    m = dict(r.groups(y, cuts))
    assert m["volatility"]["high"].all() and m["regime"]["undirected"].sum() == 1
    assert [int(np.flatnonzero(x)[0]) for x in m["mtf"].values()] == list(range(33))
    assert m["mtf"]["DDDDU"][1] and m["mtf"]["UDDDD"][16]
    with pytest.raises(ValueError, match="REGIME_COLLAPSED"):
        r.boundaries(y)


def test_unknowns_zeros_and_partitions_reconcile_against_same_issues():
    t = np.arange(36) * r.level.WEEK
    f = np.linspace(-0.5, 0.5, len(t))
    x = np.ones((36, 5, 3))
    x[:, 2, 1:] = np.arange(1, 37)[:, None]
    x[:, 2, 0] = np.sign(f)
    data = dict(
        ctx=x,
        raw=f / 2,
        pred=f,
        issue=t,
        side=np.tile([-1, 0, 1, 2], 9),
        issued=np.ones(len(t), bool),
    )
    data["issued"][0] = False
    limits = r.boundaries(x[data["issued"]])
    cuts = r.s.boundaries(r.s.confidence(f[data["issued"]]))
    old = r.s.bands(data, data["issued"], 0.1, cuts)
    out = r.panel(data, np.ones(len(t), bool), 0.1, limits, cuts, old)
    assert out["mtf"]["zero"] is None and out["mtf"]["UUUUU"]["all"]["selected"] == 18
    assert out["regime"]["range_proxy"]["all"]["missing"] == 3
    out["mtf"]["UUUUU"]["all"]["issued_up"] += 1
    with pytest.raises(ValueError, match="REGIME_SUPPORT"):
        r.reconcile(out, old)
