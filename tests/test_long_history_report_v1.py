"""Settings and stack weights for a year may depend on earlier years only."""

import numpy as np

from gx1.audit import long_history_report_v1 as report

YEARS = list(report.run.YEARS)


def made(seed=5):
    rng = np.random.default_rng(seed)
    side = np.where(rng.random(400 * len(YEARS)) > 0.5, 1, -1)
    rows = {y: np.arange(400) + 400 * i for i, y in enumerate(YEARS)}
    use = {"TREES": 0.02, "BOTH": 0.01, "TRANSFORMER": 0.0, "TS2VEC": 0.005}
    f = {k: {y: (r, 0.5 + g * side[r] + rng.normal(size=400) * 0.03) for y, r in rows.items()} for k, g in use.items()}
    return side, rows, f, np.arange(len(side)) % 3


def test_stack_ignores_the_forecast_year_and_later():
    side, rows, f, part = made()
    base, weights = report.stack(f, side, part)
    changed = side.copy()
    changed[rows[2020][0] :] *= -1
    again, _ = report.stack(f, changed, part)
    for y in YEARS:
        assert np.array_equal(base[y][1], again[y][1]) == (y <= 2020)
    assert all(w[1] > w[3] + 0.2 for w in weights[2026].values())  # useful score outweighs noise


def test_each_session_learns_its_own_weights():
    side, rows, f, part = made()
    turned = np.where(part == 2, np.random.default_rng(9).choice([-1, 1], len(side)), side)
    _, weights = report.stack(f, turned, part)
    assert weights[2026]["22-06"][1] > 0.3 > 0.15 > abs(weights[2026]["12-22"][1])


def test_session_uses_the_moment_the_bar_is_known():
    import pandas as pd

    time = pd.to_datetime(["2020-01-01 21:50", "2020-01-01 21:55", "2020-01-02 05:50", "2020-01-02 05:55", "2020-01-02 11:55"], utc=True)
    assert report.session(pd.DataFrame({"time": time})).tolist() == [2, 0, 0, 1, 2]


def test_pick_uses_earlier_years():
    side, rows, f, _ = made()
    scores = {y: (r, {1.0: f["TRANSFORMER"][y][1], 5.0: f["TREES"][y][1]}) for y, r in rows.items()}
    _, chosen = report.pick(scores, side)
    assert chosen[2016] == 5.0 and chosen[2026] == 5.0
    changed = side.copy()
    changed[rows[2021][0] :] *= -1
    _, later = report.pick(scores, changed)
    assert all(later[y] == chosen[y] for y in YEARS if y <= 2021)


def test_logistic_recovers_known_weights():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60000, 2))
    up = rng.random(60000) < 1 / (1 + np.exp(-(0.2 + 0.7 * x[:, 0])))
    np.testing.assert_allclose(report.logistic(x, up), [0.2, 0.7, 0.0], atol=0.03)
