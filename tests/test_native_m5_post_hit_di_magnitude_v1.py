import copy
import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_di_magnitude_v1 as job


def test_cutoffs_direction_and_ties():
    z = np.array([1, -0.8, 0.9, -0.8, 0, 0.5, -0.1])
    levels = job.cutoffs(z)
    assert levels["down"] == dict(n=3, levels={str(k): 0.8 for k in job.PCT})
    assert levels["up"]["levels"]["1"] == 1
    n = np.arange(1, 102) / 101
    assert job.cutoffs(np.r_[n, -n])["up"]["levels"]["5"] == n[-6]
    for bad in ([0, 0.1], [-1, 1.001], [-1, np.nan]):
        with pytest.raises(ValueError):
            job.cutoffs(np.array(bad))


def test_limits_before_mask_and_zero_support():
    z = np.array([0.8, -0.7, -0.9, 0.6, 0.95, -0.7, 0.1])
    levels = job.cutoffs(np.array([0.8, -0.7]))
    y = np.array([-1, 1, 2, 1, 0, 2, -1])
    ok = np.array([1, 1, 1, 1, 1, 1, 0], bool)

    def score():
        return job.selected(
            np.arange(7) * job.d.level.WEEK, ok, y, np.ones(7), z, dict(walk=z), levels
        )["1"]

    before = score()
    assert (
        before["up"]["issued"] == 2
        and before["up"]["n"] == 0
        and before["up"]["accuracy"] is None
    )
    both = before["combined"]
    assert (
        both["issued"] == 5
        and both["n"] == 3
        and both["correct"] == 2
        and both["interval"]["weeks"] == 3
    )
    y[:6] = 1
    after = score()
    assert all(before[k]["coverage"] == after[k]["coverage"] for k in before)
    assert after["combined"]["correct"] == 2


def test_rank_tied_and_inverted():
    z = np.array([0.1, 0.2, 0.2, -0.4, -0.1, -0.2])
    up = np.array([False, False, True, False, True, True])
    pg = job.ranks(z, up, -np.sign(z))
    assert pg["negative"] == 0.75 and pg["positive"] == 1 and pg["within"] == 0.875
    assert job.ranks(np.sign(z), up, -np.sign(z))["within"] == 0.5
    assert job.ranks(-z, up, -np.sign(z))["within"] == 0.125


def test_all_windows_and_rejection():
    n = 24 * 12
    t = np.arange(
        np.datetime64("2024-01-01"), np.datetime64("2025-01-01"), np.timedelta64(1, "h")
    )[:n]
    t = (
        t.astype("datetime64[ns]").astype(np.int64)
        + np.repeat(np.arange(12), 24) * 30 * 24 * 60 * job.d.level.MINUTE
    )
    z = np.tile([0.9, 0.1, -0.4, -0.8], n // 4)
    y = np.tile([1, 2, 1, 2], n // 4)
    v = dict(
        issue=t,
        side=y,
        last=np.ones(n),
        issued=np.ones(n, bool),
        state=np.where(y == 1, 6, 5),
        ctx=-z[:, None, None],
        walk=-z,
        step1109=z,
        pcontrast=z,
    )
    pg, values = job.evaluate(v, job.cutoffs(z), 2024)
    assert (
        np.array_equal(z, values)
        and pg["magnitude"]["within"] == pg["week_sign"]["magnitude"]["auc"] == 1
    )
    assert pg["hourly"]["n"] == n and pg["q4"]["n"] == 72 and pg["turn"]["n"] == n
    years = {str(k): copy.deepcopy(pg) for k in job.YEARS}
    assert job.verdict(years)["all_pass"]
    years["2024"]["delta"]["walk"]["within"]["lo"] = 0
    assert not job.verdict(years)["all_pass"]
    v["issued"][4] = False
    with pytest.raises(ValueError, match="DI_AXIS"):
        job.evaluate(v, None, 2024)
