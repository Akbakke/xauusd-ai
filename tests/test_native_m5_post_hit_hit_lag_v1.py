"""Causal lag, repeated hits, lag direction and family bounds on synthetic paths."""

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_hit_lag_v1 as job
from tests.test_native_m5_rolling_hour_v1 import path

c = job.check


def test_exact_elapsed_and_forward_replay_without_future_filter():
    t, px = path(50)
    px[4, 1] = 101.0
    px[11, 2] = 99.0
    px[12, 1:3] = (101.0, 99.0)
    t[13:] += c.BAR
    px[15, 2] = 99.0
    d = np.ones(38)
    z = job.score.hour.task.targets(t, px, np.arange(len(d)), d, cutoff=int(t[-1] + c.BAR))
    inputs = (t[:-12], px[:-12], d)
    links = np.zeros((len(d), 12), bool)
    side, counts = c.clock(*inputs, origins=links)
    lag = c.score_change(np.arange(len(d)), links, side)
    assert not lag.flags.writeable and lag[[4, 11, 12, 15]].tolist() == [2.5, 4.0, 0.0, 1.5]
    assert counts[4].sum() == 4 and not z["seen"][4].all()
    c.verify_clock(*inputs, counts, z, elapsed=(lag, side, links))
    with pytest.raises(ValueError, match="LAG_ORACLE"):
        c.verify_clock(*inputs, counts, z, elapsed=(lag + 1, side, links))
    links[1, 0] = True
    with pytest.raises(ValueError, match="LAG_LINKS"):
        c.verify_clock(*inputs, counts, z, elapsed=(lag, side, links))


def test_conditional_ranks_across_three_years_and_all_months(monkeypatch):
    folds, groups = [], {}
    old = dict(pages={}, months={}, contexts={})
    for year in c.ir.YEARS:
        start = np.datetime64(year + "-07-01", "ns").astype(np.int64)
        issue = start + np.arange(180 * 8, dtype=np.int64) * 36 * c.BAR
        net = np.tile([1, -1, 1, -1], 360)
        first = np.tile([1, 1, -1, -1], 360)
        groups[year] = {"all": net != 0, "none": net == 0}
        folds.append(
            dict(
                issue=issue,
                year=np.full(len(net), int(year)),
                first=first,
                known=net != 0,
                valid=net != 0,
                net=net,
                hour=net.astype(float),
                shared=net * 0.1,
                elapsed=np.where(net == first, 1.0, 6.0),
                prior=np.full(len(net), 0.5),
            )
        )
    stratified = job.score.pool.stratified
    monkeypatch.setattr(job.score.pool, "stratified", lambda issues: stratified(issues, draws=50))
    d = {k: np.concatenate([f[k] for f in folds]) for k in folds[0]}
    d["weeks"], d["slots"], wt = job.score.pool.stratified([f["issue"] for f in folds])
    for y in job.score.pool.WINDOWS:
        take = d["valid"] if y == "pooled" else d["year"] == int(y)
        old["pages"][y] = c.panel(d, take, wt, detail=True)
        old["contexts"][y] = {"all": old["pages"][y], "none": dict(n=0, issued=0)}
        if y == "pooled":
            continue
        for m, sl in c.ir.w._issue_months(d["issue"][take], int(y)).items():
            if sl.start != sl.stop:
                at = np.zeros(len(take), bool)
                at[np.flatnonzero(take)[sl]] = True
                old["months"][m] = c.panel(d, at)
    pages, cells, months = job.compare(folds, groups, old)
    assert len(months) == 18 and cells["2023"]["none"]["up"]["auc"] is None
    assert job.verdict(pages)["status"] == "TRAIN_DIAGNOSTIC_ONLY"
    for key in ("up", "down"):
        assert pages["pooled"]["rank"][key]["auc"]["lower_adjusted"] == 1.0
    assert job.TAIL == 0.05 / 8
    pages["2024"]["rank"]["down"]["delta"]["lower_adjusted"] = 0.0
    assert job.verdict(pages)["stops"] == ["2024_down_delta"]
    pages["2022"]["rank"]["up"]["level"] = None
    assert job.verdict(pages)["status"] == "UNRESOLVED"
    for f in folds:
        f["elapsed"].fill(3.0)
    pages, _, _ = job.compare(folds, groups, old)
    assert pages["pooled"]["rank"]["down"]["auc"]["point"] == 0.5
    assert len(job.verdict(pages)["stops"]) == 9
    folds[0]["elapsed"][2] = 0.0
    with pytest.raises(ValueError, match="HIT_LAG_INPUT"):
        job.compare(folds, groups, old)
