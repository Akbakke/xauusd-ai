"""Independent small examples for the within-month logit attribution."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_spread_variance_v1 as j


@pytest.mark.parametrize(
    "length,signal,expected",
    [
        (2, 1, "NORM_DOMINANT"),
        (1, 3, "PROJECTION_DOMINANT"),
        (2, 2, "UNRESOLVED"),
        (0.5, 0.25, "UNRESOLVED"),
    ],
)
def test_variance_factors(length, signal, expected):
    x = np.array([-2.0, 2.0, -1.0, 1.0])
    g = np.column_stack([x + 7, x * length * signal - 3])
    slot = np.array([0, 0, 1, 1])
    w = np.array([[1.0, 1.0], [2, 0], [0, 2], [1, 1]])
    sums = j.split(g, np.array([1.0, length**2]), slot, w)
    page = j.report(sums)
    assert page["control"] == 2.5 and page["spread"] == 2.5 * (length * signal) ** 2
    assert page["spread_projection"] == 2.5 * signal**2
    assert j.verdict(dict.fromkeys(j.pool.WINDOWS, page)) == expected


def test_weighted_center_and_empty_month():
    g = np.array([[1.0, 4.0], [7.0, 9.0], [3.0, -2.0], [4.0, -3.0]])
    slot = np.array([0, 1, 1, 2])
    weights = np.array([[1.0, 1.0, 1.0], [2, 1, 0], [0, 0, 0]])
    x = j.split(g, np.array([3.0, 2.0]), slot, weights)
    assert (x[-1] == 0).all()
    z = g[[0, 0, 1, 2]]
    np.testing.assert_allclose(x[1, 1:3], np.sum((z - z.mean(0)) ** 2, 0))
    np.testing.assert_allclose(x[:, 5:].sum(1), x[:, 2] - x[:, 1])
    with pytest.raises(ValueError, match="VARIANCE_MASS"):
        j.report(x)
    with pytest.raises(ValueError, match="VARIANCE_SUPPORT"):
        j.split(g, np.array([0.0, 1.0]), slot, weights)


def test_single_year_must_not_decide():
    d = {
        y: dict(change=dict(lo=0.1), difference=dict(lo=0.3, hi=0.4))
        for y in j.pool.WINDOWS
    }
    d["2022"]["difference"]["lo"] = -0.01
    assert j.verdict(d) == "UNRESOLVED"
    del d["2022"]
    with pytest.raises(ValueError, match="VARIANCE_YEARS"):
        j.verdict(d)
