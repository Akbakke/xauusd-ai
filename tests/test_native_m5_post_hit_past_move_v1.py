import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_past_move_v1 as j


def test_exact_clock_and_censoring():
    h = 3600 * 10**9
    assert j.HOUR == h
    t = np.array([0, 1, 2, 3, 12, 13, 14, 15, 20, 24], np.int64) * (h // 12)
    y = np.array([1, 2, 0, -1, 2, 1, 1, 2, 1, 1])
    expected = [-2] * 4 + [1, 2, 0, -1, -2, 2]
    np.testing.assert_equal(j.preceding(t, y), expected)
    y[5:] = 2
    np.testing.assert_equal(j.preceding(t, y), expected)
    np.testing.assert_equal(j.preceding(t[4:], y[4:]), [-2] * 5 + [2])
    with pytest.raises(ValueError, match="PAST_MOVE_TIME"):
        j.preceding(t[::-1], y)


def test_same_four_cells_scored_and_resampled():
    lag = np.tile([1, 1, 2, 2, -1, -2, 0, 1], 200)
    y = np.tile([1, 2, 1, 2, 2, 1, 1, 0], 200)
    p = np.tile([0.8, 0.6, 0.4, 0.3, 0.5, 0.5, 0.5, 0.5], 200)
    # Include both calls within both previous signs without changing cell means.
    p[:800:8] -= 0.1
    p[800::8] += 0.1
    p[1:800:8] -= 0.2
    p[801::8] += 0.2
    p[2:800:8] += 0.2
    p[802::8] -= 0.2
    data = dict(side=y, lag=lag, recent=np.log(p / (1 - p)))
    w = np.arange(len(lag)) // 40
    r = j.panel(data, y >= 0, w, (w, np.ones((2, 40))))
    assert r["supported"] and r["known"] == 1400 and r["n"] == 800
    assert r["excluded"] == dict(absent=200, equal=200, unknown=200)
    assert r["gaps"] == pytest.approx(
        dict(
            past=0.35, future=0.15, minus=0.20, plus=0.50, after_up=0.2, after_down=0.1
        )
    )
    for k, v in r["intervals"].items():
        assert v["lo"] == pytest.approx(r["gaps"][k])
    bad = j.panel(data, lag == 2, w)
    assert not bad["supported"] and bad["gaps"]["after_up"] is None
    assert j.panel(data, y < 0, w)["n"] == 0


def test_both_inequalities_and_all_folds_required():
    def row():
        keys = ("after_up", "after_down", "minus", "plus")
        return dict(
            supported=True,
            intervals={k: dict(lo=0.01, hi=0.03) for k in keys},
            gaps={k: 0.02 for k in keys},
        )

    pages = {
        k: dict(groups={"all": row()}, phases={str(n): row() for n in range(12)})
        for k in j.pool.WINDOWS
    }
    assert j.verdict(pages)["past_dominance"] == "POSITIVE"
    assert j.verdict(pages)["status"] == "SUPPORTED_DIAGNOSTIC_ONLY"
    pages["2022"]["groups"]["all"]["intervals"]["minus"]["lo"] = 0
    assert j.verdict(pages)["past_dominance"] == "NOT_ESTABLISHED"
    for page in pages.values():
        for k in ("minus", "plus"):
            page["groups"]["all"]["intervals"][k] = dict(lo=-0.4, hi=-0.2)
    assert j.verdict(pages)["past_dominance"] == "NEGATIVE"
    pages["pooled"]["phases"]["1"]["supported"] = False
    assert j.verdict(pages)["status"] == "UNRESOLVED"
    pages["2024"]["groups"]["all"]["intervals"]["after_down"]["lo"] = 0
    assert j.verdict(pages)["stops"] == ["2024_after_down"]
