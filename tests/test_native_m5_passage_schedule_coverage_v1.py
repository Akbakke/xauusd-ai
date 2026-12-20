"""Separate the fixed prefix, exact circular placements and unused tails."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from gx1.audit import native_m5_passage_schedule_coverage_v1 as c


def test_unknown_equal_ambiguous_censor_and_partial_tail():
    sign = np.array([2, 2, 0, 0, 3, 1, 2, 2, 0] + [1] * 247 + [0, 3])
    out = np.array([1, 2, 1, 2, 1, 2, 3, 0, -1] + [0] * 247 + [1, 2])
    result = c.cells(sign, out)
    assert result.tolist() == [[1] * 6, [0, 0, 1, 0, 0, 1]]
    assert c.describe(result[0], 256, 0.41)["descent"] == 0
    assert c.describe(result[1], 2, 0.41)["descent"] == pytest.approx(-0.59 / 2)
    for s, o in [(4, 2), (0, -2), (0, 4)]:
        with pytest.raises(ValueError, match="COVERAGE_AXIS"):
            c.cells(np.array([s]), np.array([o]))


def test_rotation_does_not_touch_prefix_or_tail():
    grid = np.arange(9 * 6).reshape(9, 6)
    use = c.rotations(grid[:-1], 2, [2, 4, 7])
    assert np.array_equal(use[0], grid[[2, 4, 7]].sum(0))
    assert np.array_equal(use[1], grid[[3, 5, 2]].sum(0))
    assert np.array_equal(use.sum(0), 3 * grid[2:-1].sum(0))
    for bad in [[1, 3, 7], [2, 3, 8], [3, 3], []]:
        with pytest.raises(ValueError, match="COVERAGE_GRID"):
            c.rotations(grid[:-1], 2, bad)


@pytest.mark.parametrize(
    "prior", [0.5, 0.499952018261103, float(np.nextafter(0.5, 0.0))]
)
@pytest.mark.parametrize("years", [1, 4])
def test_distribution_matches_exact_direct_sum(prior, years):
    cells = np.array(
        [
            [2, 2, 0, 0, 0, 0],
            [0, 0, 2, 2, 1, 1],
            [0] * 6,
            [2, 1, 1, 1, 0, 0],
            [2, 2, 0, 0, 0, 0],
        ]
    )
    phases = [np.roll(cells, y, axis=0) for y in range(years)]
    fixed = np.array([1, 0, 1, 0, 0, 0])
    n = 256 * years + 32
    r = c.distribution(phases, fixed, n, prior)
    p = Fraction(prior)
    scores = []
    for parts in product(*phases):
        a, b, d, e = map(int, (sum(parts) + fixed)[:4])
        scores.append(((1 - p) * (a - d) - p * (b - e)) / n)
    assert r["placements"] == len(scores)
    assert r["positive"] == sum(v > 0 for v in scores)
    assert r["zero"] == scores.count(0)
    assert r["equal_actual"] == scores.count(scores[0])
    assert r["at_least_actual"] == sum(v >= scores[0] for v in scores)
    assert r["actual"]["descent"] == pytest.approx(float(scores[0]), abs=1e-16)
    assert r["mean"] == pytest.approx(float(np.mean(scores)))
    assert r["sd"] == pytest.approx(np.std(list(map(float, scores))))


def test_full_grid_and_large_tie_total():
    sizes = [70855, 70881, 70684, 70943]
    actual = c.w.schedule(sizes)["extra_batches"]
    phases = []
    for year, n in zip(c.YEARS, sizes, strict=True):
        skip = len(c.prefix(year))
        full = n // c.a.B
        grid = np.zeros((full, 6), dtype=np.int64)
        grid[:, 0] = np.arange(full) % 256
        y = c.rotations(grid, skip, actual[year])
        assert np.array_equal(y[0], grid[actual[year]].sum(0))
        assert np.array_equal(y.sum(0), grid[skip:].sum(0) * 12)
        phases.append(np.zeros_like(y))
    r = c.distribution(phases, np.zeros(6, dtype=np.int64), 20480, 0.499952018261103)
    assert (
        r["placements"]
        == r["equal_actual"]
        == r["zero"]
        == 244 * 276 * 276 * 277
        > 2**32
    )
    assert r["positive"] == 0
