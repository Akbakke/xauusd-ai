"""Synthetic checks for trailing M5 semivariance and year-adjusted association."""

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_h1_t75_semivar_stats_v1 as stats
from gx1.audit import native_m5_post_hit_h1_t75_semivar_v1 as m


def test_past_mirrors_signed_log_returns_and_ignores_future():
    t = np.arange(1, 15) * m.BAR
    close = np.exp([0, 0.04, 0.03] + [0.05] * 9 + [0.02, 0.03])
    rows = np.array([12])
    original = m.past(t, close, rows)
    mirrored = m.past(t, 1 / close, rows)
    close[-1] *= 100
    changed = m.past(t, close, rows)
    # The four moves through the issue are +4, -1, +2, -3 in log percentage points.
    expected = dict(up=0.002, down=0.001, total=0.003, net=0.02, imbalance=1 / 3)
    for key, value in expected.items():
        assert original[key][0] == pytest.approx(value)
        np.testing.assert_array_equal(changed[key], original[key])
        other = {"up": "down", "down": "up"}.get(key, key)
        assert mirrored[other][0] == pytest.approx(-value if key in ("net", "imbalance") else value)


def test_past_requires_thirteen_consecutive_closes_and_distinguishes_flat():
    t = np.arange(1, 31) * m.BAR
    t[5:] += m.BAR
    close = 100.0 + np.minimum(np.arange(len(t)), 17)
    rows = np.array([11, 12, 16, 17, 29])
    out = m.past(t, close, rows)
    np.testing.assert_array_equal(out["ready"], [False, False, False, True, True])
    np.testing.assert_array_equal(out["valid"], [False, False, False, True, False])
    assert out["total"][-1] == 0 and out["imbalance"][3] == pytest.approx(1)
    assert np.isnan(out["imbalance"][~out["valid"]]).all()
    for clock in (t[8], t[9] + 1):
        bad = t.copy()
        bad[9] = clock
        with pytest.raises(ValueError):
            m.past(bad, close, rows)


def test_partial_controls_for_each_year_and_all_four_covariates():
    rng = np.random.default_rng(13)
    slots = np.repeat(np.arange(36), 4)
    years = 2022 + slots // 12
    weights = rng.integers(1, 4, size=(100, 36)).astype(float)
    controls = rng.normal(size=(len(slots), 4))
    x = rng.normal(size=len(slots))
    y = 2 * x + controls @ [1, -2, 3, -4] + np.choose(years - 2022, [1, -3, 2])
    summary = stats.partial(x, y, controls, years, slots, weights)
    for key in ("point", "lo", "hi"):
        assert summary[key] == pytest.approx(1.0, abs=1e-10)
    controls[:, 3] = controls[:, 0]
    assert stats.partial(x, y, controls, years, slots, weights) is None


def test_semivar_gate_rejects_opposite_sign_or_missing_support():
    def panel():
        return dict(supported=True, partial={k: dict(point=0.2, lo=0.1, hi=0.3) for k in ("first", "touch")})

    pages = {y: panel() for y in m.pool.WINDOWS}
    assert m.verdict(pages)["status"] == "ASSOCIATION_ONLY"
    pages["2022"]["partial"]["first"]["point"] = -0.2
    assert m.verdict(pages)["stops"] == ["inconsistent_sign"]
    pages["2022"] = panel()
    pages["2024"]["partial"]["touch"]["lo"] = 0
    assert m.verdict(pages)["stops"] == ["2024_touch_interval"]
    pages["pooled"]["supported"] = False
    pages["2023"]["partial"]["first"] = None
    assert m.verdict(pages)["missing"] == ["2023_first", "pooled_support"]
    assert m.verdict(pages)["status"] == "UNRESOLVED"


def test_semivar_first_sign_and_denominator_are_matched():
    data = dict(
        valid=np.array([True, True, True, False, True]),
        known=np.array([True, True, True, True, False]),
        weeks=np.arange(5), first=np.array([1, -1, 1, -1, -3]),
        imbalance=np.array([0.5, -0.5, 0, np.nan, 0.1]),
        net=np.array([-0.1, 0.2, -0.05, 0.01, 0.01]),
        shared=np.array([-0.2, -0.1, -0.15, -0.1, -0.1]),
    )
    table = m.comparisons(data, np.ones(5, bool))
    assert all(v["n"] == 3 and v["up"] == 2 for v in table.values())
    assert table["imbalance"]["ties"] == 1 and table["imbalance"]["correct"] == 2
    assert table["imbalance"]["auc"] == 1 and table["net"]["auc"] == 0
    assert table["shared"]["recall_up"] == 0 and table["shared"]["recall_down"] == 1
