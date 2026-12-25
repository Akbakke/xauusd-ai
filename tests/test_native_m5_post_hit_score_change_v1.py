"""No tape, checkpoint or label access. Independent causal links and paired ranks."""

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_score_change_v1 as ch

c = ch.check


def test_score_change_only_uses_new_hits_and_no_lookahead():
    t = np.arange(8, dtype=np.int64) * c.BAR
    px = np.full((8, 4), 100.)
    px[1, 1] = px[4, 1] = 101.
    px[5, 2] = 99.
    g = np.array([999., 1., 2., 6., 5., -3., 11., -50.])
    for stop in (5, 8):
        o = np.zeros((stop, 12), bool)
        s, counts = c.clock(t[:stop], px[:stop], np.ones(stop), origins=o)
        delta = c.score_change(g[:stop], o, s)
        assert s[4] == 1 and counts[4].sum() == 3 and delta[4] == 2
        assert not delta.flags.writeable
        assert np.array_equal(c.score_change(g[:stop]+22, o, s), delta)
        if stop == 8:
            assert delta[5] == -8 and s[5] == -1
            assert not delta[6:].any()
    o[0, 0] = True
    with pytest.raises(ValueError, match="IRECHECK_ORIGINS"):
        c.clock(t, px, np.ones(8), origins=o)


def test_neither_gap_nor_simultaneous_crossing_can_supply_an_origin():
    t = np.arange(6, dtype=np.int64) * c.BAR
    t[2:] += c.BAR
    px = np.full((6, 4), 100.)
    px[3, 1:3] = (101., 99.)
    px[4, 2] = 99.
    o = np.zeros((6, 12), bool)
    side, _ = c.clock(t, px, np.ones(6), origins=o)
    assert np.flatnonzero(side).tolist() == [4] and o[4].sum() == 1
    assert c.score_change(np.arange(6.), o, side).tolist() == [0, 0, 0, 0, 1, 0]


def test_reverse_membership_and_forward_oracle():
    rng = np.random.default_rng(932)
    t = np.arange(450, dtype=np.int64) * c.BAR + np.datetime64("2024-02-05T00:00","ns").astype(np.int64)
    t[200:] += c.BAR
    px = np.repeat((100. + rng.normal(0, .5, len(t)).cumsum())[:, None], 4, 1)
    px[:, 1] += .25
    px[:, 2] -= .25
    d = np.ones(len(t)-12)
    z = ch.score.hour.task.targets(t, px, np.arange(len(d)), d, cutoff=int(t[-1]+c.BAR))
    a = (t[:-12], px[:-12], d)
    o = np.zeros((len(d), 12), bool)
    side, counts = c.clock(*a, origins=o)
    gap = rng.normal(size=len(d))
    delta = c.score_change(gap, o, side)
    c.verify_clock(*a, counts, z, change=(gap, delta, side, o))
    o[0, 0] = True
    with pytest.raises(ValueError, match="ORIGIN_LINKS"):
        c.verify_clock(*a, counts, z, change=(gap, delta, side, o))


def test_side_conditioned_change_uses_same_resampling_and_keeps_zero_misses(monkeypatch):
    folds, groups = [], {}
    for year in c.ir.YEARS:
        start = np.datetime64(year+"-07-01", "ns").astype(np.int64)
        issue = start + np.arange(180*8, dtype=np.int64) * 36 * c.BAR
        net = np.tile([1, -1, 1, -1], 360)
        first = np.tile([1, 1, -1, -1], 360)
        change = first.astype(float)
        change[::8] = 0.
        groups[year] = {"all": net!=0}
        folds.append(dict(issue=issue, year=np.full(len(net), int(year)), first=first, known=net!=0, valid=net!=0,
                          net=net, hour=net.astype(float), shared=net*.1, change=change, prior=np.full(len(net), .5)))
    stratified = ch.score.pool.stratified
    monkeypatch.setattr(ch.score.pool, "stratified", lambda issues: stratified(issues, draws=40))
    d = {k: np.concatenate([f[k] for f in folds]) for k in folds[0]}
    d["weeks"], d["slots"], wt = ch.score.pool.stratified([f["issue"] for f in folds])
    old = dict(pages={}, months={}, contexts={})
    for y in ch.score.pool.WINDOWS:
        take = d["valid"] if y == "pooled" else d["year"] == int(y)
        old["pages"][y] = c.panel(d, take, wt, detail=True)
        old["contexts"][y] = {"all": old["pages"][y]}
        if y == "pooled":
            continue
        for m, sl in c.ir.w._issue_months(d["issue"][take], int(y)).items():
            if sl.start == sl.stop:
                continue
            at = np.zeros(len(take), bool)
            at[np.flatnonzero(take)[sl]] = True
            old["months"][m] = c.panel(d, at)
    pages, months, _, _, weekly, _ = ch.compare(folds, groups, old)
    assert len(months) == 18 and len(weekly[0]) == 12
    v = pages["pooled"]
    assert v["ties"] == 540 and v["correct"] == v["n"] - 540
    for k in ("up", "down"):
        assert v["by_side"][k]["auc"]["point"] == 1.
        assert v["by_side"][k]["delta"]["lo"] == .5
    assert ch.parent.verdict(pages, dict(worsening=[]))["status"] == "DESCRIPTIVE_ONLY"
    pages["2024"]["by_side"]["down"]["delta"]["lo"] = 0.
    assert ch.parent.verdict(pages, dict(worsening=[]))["stops"] == ["2024_down_delta"]
