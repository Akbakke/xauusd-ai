"""Causal translation and equivalence of paired block estimates on synthetic data."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_prior_clock_v1 as j


def test_strictly_earlier_history_without_label_filter_or_future_days():
    stamp = np.datetime64("2024-02-05T14:05", "ns").astype(np.int64)
    t = stamp + np.array([0, 1, 2, 3, 4, 5, 7]) * j.prior.DAY
    raw = np.array([1.0, 3.0, 17.0, 0.0, 6.0, 5.0, 11.0])
    scheduled = np.array([True, True, False, True, True, True, True])
    signs = np.array([1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0])
    gap, use, _, left, right = j.translate(t, scheduled, signs, raw)
    np.testing.assert_allclose(gap, [1.0, 2.0, 17.0, 0.0, 4.0, 5.0 - 10 / 3, 11.0])
    assert use.tolist() == [False, True, False, False, True, True, False]
    assert len(left) == len(right) == 6
    for i in range(1, len(t)):
        prefix = j.translate(t[:i], scheduled[:i], signs[:i], raw[:i])
        assert np.array_equal(prefix[0], gap[:i])
        assert np.array_equal(prefix[1], use[:i])
    with pytest.raises(ValueError, match="PRIOR_CLOCK_ORDER"):
        j.translate(t, scheduled, signs, np.full(len(t), np.nan))


def test_bootstrap_matches_explicit_rows_with_ties():
    rng = np.random.default_rng(28)
    week = np.repeat(np.arange(12), 80)
    d = dict(week=week, side=rng.integers(-1, 3, len(week)))
    for k in j.MODELS:
        d[k] = rng.integers(-3, 4, len(week)) / 8.0
    known = d["side"] > 0
    draws = j.blocks.draws(12, rng, 42)
    result = j.paired(d, known, draws)
    assert result["scores"]["candidate"]["ties"] > 0
    observed = []
    for weights in draws:
        ix = np.repeat(np.arange(len(week)), weights[week].astype(int))
        pred = j.scores(d, ix[known[ix]])
        a, b = pred["candidate"], pred["recent"]
        observed.append(
            {
                k: (abs(a["up_bias"]) - abs(b["up_bias"]) if k == "abs_bias" else a[k] - b[k])
                for k in j.METRICS
            }
        )
    for k in j.METRICS:
        np.testing.assert_allclose(
            result["delta"][k]["upper95"], np.quantile([x[k] for x in observed], 0.95), atol=1e-12
        )


def test_cold_issues_and_no_eligible_support():
    n = 480
    rng = np.random.default_rng(56)
    week = np.repeat(np.arange(12), 40)
    d = dict(week=week, issued=np.ones(n, bool), eligible=np.zeros(n, bool), side=rng.integers(1, 3, n))
    for k in j.MODELS:
        d[k] = rng.normal(size=n)
    d["candidate"] = d["recent"].copy()
    page = j.panels(d, j.blocks.draws(12, rng, 40))
    assert page["coverage"] == dict(scheduled=480, matched=0, known=480, known_matched=0)
    assert page["eligible"]["delta"] == {}
    assert all(v["point"] == 0 for v in page["all"]["delta"].values())
    decision = j.verdict({yr: page for yr in j.pool.WINDOWS})
    assert decision["status"] == "FAIL" and "2024_eligible_support" in decision["stops"]
