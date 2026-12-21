"""Explicit duplicates, ties, overlapping weeks, coverage and probability accounting."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_ten_blocks_v1 as j
from tests.test_native_m5_post_hit_ten_score_v1 import panel_data


def test_auc_explicit_week_duplicates():
    key = np.repeat(np.arange(4), 3)
    y = np.tile([True, False, True], 4)
    gap = np.array([2, 1, 0, 0, 1, 1, -1, 0, 1, 2, 0, 1])
    wt = np.array([[1.0, 1.0, 1.0, 1.0], [0.0, 2.0, 1.0, 1.0], [4.0, 0.0, 0.0, 0.0]])
    res = j.weighted_auc(key, gap, y, wt)
    for weights, value in zip(wt, res, strict=True):
        ids = np.repeat(np.arange(len(gap)), weights[key].astype(int))
        a = gap[ids][y[ids]]
        b = gap[ids][~y[ids]]
        assert value == ((a[:, None] > b) + 0.5 * (a[:, None] == b)).mean()


def test_blocks_keep_contiguous_calendar_and_holm_includes_unresolved():
    rng = np.random.default_rng(j.SEED)
    assert np.array_equal(j.draws(4, rng, 7), np.ones((7, 4)))
    x = j.draws(13, rng, 200)
    assert x.shape == (200, 13) and (x.sum(1) == 13).all() and (x.max(1) <= 4).all()
    with pytest.raises(ValueError, match="BLOCKS_WEEKS"):
        j.draws(3, rng)
    assert np.allclose(j.holm([0.03, 0.01, 1.0, 0.02]), [0.06, 0.04, 1.0, 0.06])
    assert j.summary(0.1, np.array([0.1, np.nan])) is None


def test_near_half_calls_and_brier():
    g = np.array([0.0001, 0.0002, 0.0003, -0.0001])
    y = np.array([True, False, True, False])
    metric = j.scored.score.binary(g, y)
    z = j.accounting(g, 0.0, y, metric)
    assert z["calls"] == 0.75 and z["truth"] == 0.5 and z["under_one_point"] == 1
    assert abs(sum(z["call_bias_parts"].values()) - 0.25) < 1e-12
    assert abs(sum(z["brier_minus_prior"].values()) + 0.25 - metric["brier"]) < 1e-12
    assert j.accounting(g[:0], 0.0, y[:0], {}) is None


def test_both_sides_and_weeks_required():
    y = np.arange(200) % 2 == 0
    g = np.where(y, 1.0, -1.0)
    wk = np.arange(200) // 25
    assert j.counts(g, y, wk)["supported"]
    assert not j.counts(g, y, wk % 7)["supported"]
    assert not j.counts(g[:-1], y[:-1], wk[:-1])["supported"]
    assert not j.counts(np.abs(g), y, wk)["supported"]


def test_fixed_strength_does_not_look_at_labels():
    d = panel_data()
    d["issue"] = np.arange(8) * j.scored.audit.STEP
    d["pcontrast"] = np.array([10.0, 0.3, -0.3, 0.01, 0.05, 0.06, 0.07, 0.08])
    d["context"] = np.ones((8, 5, 3))

    def mask():
        return dict(
            j.masks(
                d,
                {"5": dict(cut=j.s.confidence(d["pcontrast"])[1])},
                dict(adx14=[0.5, 1.5], atr_bps_14=[1.0, 2.0]),
            )
        )

    got = mask()
    assert np.flatnonzero(got["top_5"]).tolist() == [1, 2]
    d["side"][:] = -1
    assert all(np.array_equal(got[k], v) for k, v in mask().items())
    assert len(got) == 47


def test_matched_rows_and_losses():
    d = {k: np.concatenate([v] * 80) for k, v in panel_data().items()}
    week = np.repeat(np.arange(10), 64)
    d["recent"] = np.where(d["side"] == 1, -0.1, 0.1)
    d["pcontrast"] = d["recent"].copy()
    report = j.scored.panel(d, slice(None))
    z = j.inference(d, np.ones(len(week), bool), week, j.draws(10, np.random.default_rng(4), 100), report)
    assert z["auc"]["point"] == 1 and z["balanced"]["lo"] == 1
    assert z["brier"]["upper95"] < 0 and z["first_nll"]["point"] == 0
    assert z["up_down"]["point"] == z["down_up"]["point"] == 0
    assert set(j.LOSSES) <= set(z)
