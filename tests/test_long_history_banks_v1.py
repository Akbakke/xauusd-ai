"""The banks see only the past, match a slow direct calculation, and ridge matches a direct solve."""

import numpy as np
import pytest

from gx1.audit import long_history_banks_v1 as banks
from tests.test_native_m5_selective_direction_v1 import bars


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(banks, "STEPS", (1, 3))
    monkeypatch.setattr(banks, "HISTORY", 3 * (banks.WINDOW + 8 * 7 + 1) + 5520)
    lc, vol = banks.inputs(bars(7000))
    a, b = 6200, 6400
    return lc, vol, a, b, banks.thresholds(lc, vol, 6000, 6300)


def test_future_prices_do_not_matter(small):
    lc, vol, a, b, cut = small
    x, owner = banks.bank(lc, vol, a, b, cut)
    later, later_vol = lc.copy(), vol.copy()
    later[b:] += 1
    later_vol[b:] = 9
    assert np.array_equal(x, banks.bank(later, later_vol, a, b, cut)[0])
    assert x.shape == (b - a, len(owner)) and np.isfinite(x).all() and (x.std(0) > 0).mean() > 0.95


def test_result_does_not_depend_on_block_edges(small):
    lc, vol, a, b, cut = small
    whole, _ = banks.bank(lc, vol, a, b, cut)
    late, _ = banks.bank(lc, vol, a + 77, b, cut)
    np.testing.assert_allclose(whole[77:], late, atol=2e-4)


def test_matches_direct_calculation(small):
    lc, vol, a, b, cut = small
    x, owner = banks.bank(lc, vol, a, b, cut)
    fixed, draw = banks.kernels()
    t, step, d = b - 1, 3, 4
    block = 2 * 84 + 2 * 64  # rocket then hydra, per dilation
    first = block * (len(banks.DILATIONS) * 2 + len(banks.DILATIONS) + 2)  # step 3, change, dilation 4
    def y(kernel, s):
        at = s - step * d * np.arange(9)
        return ((lc[at] - lc[at - step]) @ kernel) / (vol[s] * np.sqrt(step))

    times = t - step * np.arange(banks.WINDOW)
    key = ("rocket", step, "change", d)
    for k in (0, 40, 83):
        r = np.array([y(fixed[k], s) for s in times]) - cut[key][k]
        np.testing.assert_allclose([x[-1, first + k], x[-1, first + 84 + k]], [(r > 0).mean(), r.clip(0).mean()], atol=2e-3)
    r = np.array([[y(w, s) for w in draw[:8]] for s in times])
    counts = np.bincount(r.argmin(1), minlength=8) / banks.WINDOW
    np.testing.assert_allclose(x[-1, first + 168 + 64 : first + 168 + 72], counts, atol=0.04)


def test_ridge_and_running_sums_match_direct_solve():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(900, 12)).astype(np.float32) * np.arange(1, 13, dtype=np.float32) + 5
    x[:, 4] = 2
    y = np.sign(x[:, 0] - 5 + rng.normal(size=900))
    total = banks.Sums.add([banks.Sums(x[:300], y[:300]), banks.Sums(x[300:], y[300:])])
    use = np.arange(12)
    beta, bias = banks.ridge(total, use, [0.3])[0.3]
    live = np.delete(use, 4)
    z = (x[:, live] - x[:, live].mean(0)) / x[:, live].std(0)
    direct = np.linalg.solve(z.T @ z / 900 + 0.3 * np.eye(11), z.T @ (y - y.mean()) / 900)
    np.testing.assert_allclose(x @ beta + bias, z @ direct + y.mean(), atol=2e-3)


def test_strength_uses_only_earlier_years():
    rng = np.random.default_rng(4)
    side = np.where(rng.random(1200) > 0.5, 1, -1)
    rows = {y: np.arange(100) + 100 * i for i, y in enumerate(banks.run.YEARS)}
    good, bad = lambda r: side[r] + rng.normal(size=100), lambda r: rng.normal(size=100)
    scores = {y: (r, {k: (good if (k == 30.0) == (y < 2018) else bad)(r) for k in banks.STRENGTH}) for y, r in rows.items()}
    assert banks.choose(scores, side, 2015) == 3.0 and banks.choose(scores, side, 2018) == 30.0


def test_auc():
    assert banks.auc(np.array([1.0, 2, 3, 4]), np.array([False, False, True, True])) == 1
