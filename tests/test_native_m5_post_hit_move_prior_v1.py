import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_move_prior_v1 as j


def test_exact_available_endpoints_survive_missing_predecessor_issue():
    t = np.array([1, 2, 4, 12, 13, 14, 15, 23, 24]) * j.BAR
    price = np.array([90.0, 95.0, 110.0, 97.0, 93.0, 98.0, 111.0, 109.0, 97.0])

    def previous(x):
        return j.sign_at(t, x, t - 11 * j.BAR, t)

    assert j.BAR * 12 == j.HOUR == 3_600_000_000_000
    assert previous(price).tolist() == [-1, -1, -1, 1, 2, -1, 1, 1, 1]
    price[4:] += 700
    assert previous(price)[3] == 1
    assert j.sign_at(t, price, t + j.BAR, t + j.HOUR)[-1] == -1


def test_prior_matches_frozen_logits_unknown_equal_and_counts():
    lag = np.array([1, 1, 1, 2, 2, 2, -1, 0, 1, 2])
    side = np.array([1, 1, 2, 1, 2, 2, 1, 1, 0, -1])
    model = j.fit(lag, side)
    assert model["counts"] == [1, 5, 3] and model["cells"] == [[2, 1], [1, 2]]
    assert abs(j.blocks.prob(model["prior"]) - 5 / 8) < 1e-7
    actual = j.predict(np.array([1, 2, -1, 0]), model)
    assert actual[2] == actual[3] == model["prior"]
    np.testing.assert_allclose(j.blocks.prob(actual[:2]), [2 / 3, 1 / 3])
    with pytest.raises(ValueError, match="MOVE_PRIOR_EMPTY"):
        j.fit(lag * 0, side)
    with pytest.raises(ValueError, match="MOVE_PRIOR_SIGN"):
        j.predict(np.array([-2]), model)


def test_paired_error_sign_and_recent_year_stops():
    y = np.tile([1, 2, 1, 2], 8)
    s = np.where(y == 1, 1.0, -1.0)
    d = dict(
        side=y, history=0.1 * s, recent=0.3 * s, recent_prior=np.full(len(y), 0.01)
    )
    week = np.arange(len(y)) // 4
    out = j.bounds(d, week, np.eye(8), dict(inference={}))
    assert all(v["upper95"] < 0 for pair in out.values() for v in pair.values())
    metrics = {
        k: j.pool.scored.score.binary(d[k], y == 1)
        for k in ("history", "recent", "recent_prior")
    }

    def page():
        return dict(
            all=dict(
                report=dict(direction=metrics),
                bounds=j.bounds(d, week, np.eye(8), dict(inference={})),
                support={k: dict(supported=True) for k in ("history", "recent")},
            )
        )

    pages = {yr: page() for yr in j.pool.WINDOWS}
    assert all(not z["stops"] for z in j.comparison(pages).values())
    pages["2024"]["all"]["bounds"]["sequence_vs_reference"]["brier"]["upper95"] = 0.0
    pages["2022"]["all"]["support"]["history"]["supported"] = False
    verdict = j.comparison(pages)
    assert verdict["reference_vs_prior"]["status"] == "UNRESOLVED"
    assert verdict["sequence_vs_reference"]["stops"] == ["2024_brier_bound"]
