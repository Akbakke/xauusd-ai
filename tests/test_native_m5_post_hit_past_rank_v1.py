import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_past_rank_v1 as j


def test_exact_hour_ties_missing_issue_and_no_future():
    t = np.arange(65, dtype=np.int64) * (j.past.HOUR // 12)
    assert j.past.HOUR == 3600 * 10**9
    g = np.arange(len(t)) % 4
    issued = np.ones(len(t), bool)
    issued[[1, 2, 42]] = False
    r = j.ranks(t, g, issued)
    assert np.isnan(r[:12]).all() and r[12] == 0 and r[13] == 1 and np.isnan(r[42])
    check, _ = j.past.past_ranks(t[issued], np.column_stack([g[issued]] * 2))
    np.testing.assert_equal(r[issued], check[:, 0])
    g[40:] = 300
    np.testing.assert_equal(r[:40], j.ranks(t, g, issued)[:40])
    assert np.isnan(j.ranks(t[40:], g[40:], issued[40:])[:12]).all()
    with pytest.raises(ValueError, match="PAST_CLOSE_TIME"):
        j.ranks(t[::-1], g, issued)


def test_month_and_phase_weights():
    n = 700
    r = np.tile([-1.0, 0.0, 1.0, 1.0, np.nan, 1.0, 0.0], 100)
    side = np.tile([2, 2, 1, 1, 1, 0, -1], 100)
    weeks = np.arange(n) // 35
    data = dict(
        side=side, recent=r, issued=np.ones(n, bool), prior=np.full(n, 0.6), rank=r
    )
    a = j.panel(data, np.ones(n, bool), weeks, weeks, np.eye(20))
    assert (a["known"], a["n"], a["up"]) == (500, 400, 200)
    assert a["association"] == pytest.approx(0.35)
    assert a["separation"] == a["intervals"]["separation"]["lo"] == 1.5
    pages = {
        k: dict(groups=dict(all=a), phases={str(i): dict(a) for i in range(12)})
        for k in j.pool.WINDOWS
    }
    assert j.verdict(pages)["status"] == "SUPPORTED_DIAGNOSTIC_ONLY"
    pages["pooled"]["phases"]["8"]["supported"] = False
    assert j.verdict(pages)["missing"] == ["phase_8"]
    pages["pooled"]["phases"]["11"]["separation"] = 0.0
    assert j.verdict(pages)["stops"] == ["phase_11"]
    z = j.panel(data, side == 1, weeks, None)
    assert not z["supported"] and z["association"] is None
