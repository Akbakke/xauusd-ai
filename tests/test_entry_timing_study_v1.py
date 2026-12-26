"""Each rule enters once per run, at the right bar, from past bars only, and only a real gain counts."""

import numpy as np

from gx1.audit import entry_timing_study_v1 as study


def enter(rows, call, level, close, gap=12):
    out, aged, sizes = study.entries(np.array(rows), np.array(call), np.array(level), np.array(close, float), np.ones(len(close)), gap)
    return {k: v.tolist() for k, v in out.items()}, {k: v.tolist() for k, v in aged.items()}, sizes.tolist()


def test_rules_on_a_drawn_run():
    close = np.full(100, 10.0)
    close[14], close[15], close[16] = 11.5, 10.4, 10.4  # up 1.5 on an unsure bar, then back 1.1
    rows = [10, 11, 13, 15, 16, 24, 30, 50, 51]
    out, aged, sizes = enter(rows, [1] * 7 + [-1] * 2, [1, 1, 1, 1, 2, 1, 1, 1, 1], close)
    assert out["FIRST"] == [[10, 1], [50, -1]] and out["15M"] == [[13, 1]] and out["1H"] == [[24, 1]] and out["4H"] == []
    assert out["PULLBACK"] == [[15, 1]] and out["STRONG"] == [[16, 1]] and out["CONFIRM"] == []
    assert aged[6] == [[16, 1]] and sizes == [20, 1]


def test_a_new_run_starts_after_a_gap_or_a_call_the_other_way():
    out, _, _ = enter([10, 22, 35, 36, 37], [1, 1, 1, -1, 1], [1] * 5, np.full(60, 10.0))
    assert out["FIRST"] == [[10, 1], [35, 1], [36, -1], [37, 1]] and out["1H"] == [[22, 1]]


def test_confirm_is_measured_the_way_of_the_call():
    close = np.r_[np.full(12, 10.0), np.full(20, 8.9)]
    assert enter([10, 11, 12], [-1] * 3, [1] * 3, close)[0]["CONFIRM"] == [[12, -1]]
    assert enter([10, 11, 12], [1] * 3, [1] * 3, close)[0]["PULLBACK"] == [[12, 1]]


def test_later_bars_change_no_earlier_entry():
    rng = np.random.default_rng(3)
    close, rows = 100 + np.cumsum(rng.normal(0, 0.5, 4000)), np.flatnonzero(rng.random(4000) < 0.4)
    call, level = np.where(np.sin(rows / 90) > 0, 1, -1), 1 + (rng.random(len(rows)) < 0.1)
    n = np.searchsorted(rows, 2000)
    whole, short = enter(rows, call, level, close)[0], enter(rows[:n], call[:n], level[:n], close[:2000])[0]
    assert all([e for e in whole[r] if e[0] < 2000] == short[r] for r in study.RULES) and all(len(short[r]) > 3 for r in study.RULES)


def test_only_a_real_gain_counts():
    rng, n = np.random.default_rng(5), 200000
    years, block = 2016 + np.arange(n) * 11 // n, np.arange(n) // 1400
    side = rng.choice([-1, 1], n)

    def entered(share):
        rows = np.sort(rng.choice(n, 5000, replace=False))
        return np.c_[rows, np.where(rng.random(5000) < share, side[rows], -side[rows])]

    got = study.hits(dict(FIRST=entered(0.54), STRONG=entered(0.62), CONFIRM=entered(0.54)), side, years, block)
    assert got["better"] == dict(STRONG=True, CONFIRM=False)
