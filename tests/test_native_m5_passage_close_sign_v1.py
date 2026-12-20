"""Independent exact pair enumeration and frozen row reconciliation."""

import copy

import numpy as np
import pytest

from gx1.audit import native_m5_passage_close_sign_v1 as job


def brute(score, up, issue, gap):
    values = [
        int(score[i] > score[j]) * 2 + int(score[i] == score[j])
        for i in np.flatnonzero(up)
        for j in np.flatnonzero(~up)
        if abs(issue[i] - issue[j]) >= gap
    ]
    return len(values), sum(values)


@pytest.mark.parametrize("step", [1, 2, 5, 11, 12, 19])
def test_rank_with_ties_time_gaps_and_exact_hour(step):
    i = np.arange(49)
    issue = (step * (i + 1) + 13 * (i > 27)) * job.BAR
    score = ((i * 7) % 5 - 2).astype(float)
    up = (i % 4) < 2
    for y in (up, ~up, np.zeros_like(up)):
        got = job.ranks(score, y, issue)
        assert (got["pairs"], got["wins2"]) == brute(score, y, issue, 0)
        assert (got["hour_pairs"], got["hour_wins2"]) == brute(
            score, y, issue, 12 * job.BAR
        )
        assert got["ties"] == int((score == 0).sum())
        if not y.any():
            assert got["auc"] is got["balanced"] is None
    for bad in (issue[::-1], issue + 1, issue * 0):
        with pytest.raises(ValueError, match="CLOSE_SIGN_CLOCK"):
            job.ranks(score, up, bad)


def data():
    states = np.array([1, 2, 3, 0, 5, 6, 4, 7, 8, 2, 1, 2, 0, 2, 1, 2, 3, 6, 5])
    rows = np.arange(len(states))
    close = np.array([1, 2, 1, 2, 2, 1, 0, 4, 5, 3, 1, 2, 2, 1, 2, 1, 1, 2, 1])
    last = np.array([1, -1, 1, -1, 1, -1, 1, 1, 1, 1, 2, 0, 1, -1, -1, 1, -1, 1, 1])
    scores = (rows % 3 - 1).astype(float)
    scores[-1] = np.nan
    axis = dict(
        source_rows=rows,
        issue=(rows + 1) * job.BAR,
        control=np.take(job.parent.ordered.opposite.PROJECT, states),
        last=last,
        sequence=scores,
        compact=-scores,
    )
    keep = rows != 12
    ref = job.parent.agreement.report(axis, close, keep)["terminal"]
    return axis, close, states, keep, ref


def test_partition_keeps_every_resolved_close_and_excludes_missing():
    axis, c, s, keep, ref = data()
    groups = job.partition(axis, c, s, keep, ref)
    for key, ix in {"up": [0, 2, 4, 15, 17], "down": [1, 3, 5, 13, 14, 16]}.items():
        g = groups[key]
        assert g["n"] == len(ix) and g["up"] == int((c[ix] == 1).sum())
        assert g["rows_sha256"] == job.parent.solo.m.dx.sha(axis["source_rows"][ix])
        assert g["states"] == np.bincount(s[ix], minlength=9).tolist()
        for arm in job.ARMS:
            r = g["forecasts"][arm]
            assert (r["hour_pairs"], r["hour_wins2"]) == brute(
                axis[arm][ix], c[ix] == 1, axis["issue"][ix], 12 * job.BAR
            )
    broken = copy.deepcopy(groups)
    broken["up"]["forecasts"]["sequence"]["hour_pairs"] = 999
    with pytest.raises(ValueError, match="CLOSE_SIGN_STATS"):
        job.validate(broken, ref)
    with pytest.raises(ValueError, match="CLOSE_SIGN_MARGINAL"):
        job.validate({"up": groups["down"], "down": groups["up"]}, ref)
    with pytest.raises(ValueError, match="CLOSE_SIGN_ROWS"):
        job.partition(axis, c, s, ~keep, ref)
    with pytest.raises(ValueError, match="CLOSE_SIGN_TOTALS"):
        ref["forecasts"]["compact"]["positive"] += 1
        job.validate(groups, ref)


def test_conditioning_never_uses_the_order_of_future_hits():
    axis, c, s, keep, ref = data()
    groups = job.partition(axis, c, s, keep, ref)
    other = job.partition(axis, c, np.zeros_like(s), keep, ref)
    for key in job.SIGNS:
        assert groups[key]["forecasts"] == other[key]["forecasts"]
    s[0] = 7
    with pytest.raises(ValueError, match="CLOSE_SIGN_LABEL"):
        job.partition(axis, c, s, keep, ref)
