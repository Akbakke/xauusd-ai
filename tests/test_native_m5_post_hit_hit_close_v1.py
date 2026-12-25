"""Only synthetic, frozen clocks. No physical payloads or training."""

import json

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_hit_close_v1 as h


@pytest.mark.parametrize("sign", [1, -1])
def test_retain_own_level_only_and_stop_at_j(sign):
    t = np.arange(6, dtype=np.int64) * h.check.BAR
    prices = np.full((6, 4), 100.)
    distances = np.array([1., 2., 3., 4., 1., 1.])
    prices[4, 1 if sign == 1 else 2] += sign * 4.
    prices[4, 3] += sign * 2.
    prices[5, :] += sign * 9.
    side, counts, held = h.check.clock(t, prices, distances, with_held=True)
    assert side[4] == sign and counts[4].sum() == 4 and held[4] == 2
    assert np.array_equal(h.check.clock(t[:5], prices[:5], distances[:5], with_held=True)[2], held[:5])
    assert not held[:4].any() and held[5] == 1


def test_forward_oracle_checks_held_counts_independently():
    t = (np.arange(170) * h.check.BAR + np.datetime64("2023-01-09T00:00", "ns").astype(np.int64))
    rng = np.random.default_rng(971)
    px = np.repeat((100. + np.cumsum(rng.normal(0, .4, len(t))))[:, None], 4, 1)
    px[:, 1] += .25
    px[:, 2] -= .25
    d = np.ones(len(t)-12)
    z = h.score.hour.task.targets(t, px, np.arange(len(d)), d, cutoff=int(t[-1]+h.check.BAR))
    a = (t[:-12], px[:-12], d)
    _, counts, held = h.check.clock(*a, with_held=True)
    assert 0 < held.sum() < counts.sum()
    h.check.verify_clock(*a, counts, z, held=held)
    held[0] += 1
    with pytest.raises(ValueError, match="IRECHECK_CLOSE_ORACLE"):
        h.check.verify_clock(*a, counts, z, held=held)


def test_rank_is_continuation_and_ties_are_not_calls():
    side = np.tile([1, -1], 1440)
    val = np.tile(np.repeat([1., 1., 1., 1., -1., -1., -1., -1., 0., 0.], 2), 144)
    stay = np.tile(np.repeat([1, 1, 1, -1, -1, -1, -1, 1, 1, -1], 2), 144)
    week = np.repeat(np.arange(12), 240)
    take = side != 0
    d = dict(known=take, valid=take, net=side, first=side*stay, strength=val,
             shared=-side * .5, weeks=week, slots=week, hour=side.astype(float))
    d["hour"][0] = np.nan
    v = h.summary(d, take, np.ones((10, 12)), detail=True)
    assert v["ties"] == 576 and v["correct"] == 1728 and v["pairs"]["hour"]["n"] == 2879
    for cell in v["by_side"].values():
        assert cell["delta"]["lo"] == .5 and cell["auc"]["lo"] > .5
    pages = {y: json.loads(json.dumps(v, allow_nan=False)) for y in h.score.pool.WINDOWS}
    assert h.verdict(pages, dict(worsening=[]))["status"] == "DESCRIPTIVE_ONLY"
    pages["2024"]["by_side"]["up"]["auc"]["lo"] = .5
    assert h.verdict(pages, dict(worsening=[]))["stops"] == ["2024_up_auc"]
    pages["2022"]["by_side"]["down"]["delta"] = None
    assert h.verdict(pages, dict(worsening=[]))["status"] == "UNRESOLVED"
    with pytest.raises(ValueError, match="HIT_CLOSE_REPLAY"):
        h.verify(v, dict(n=0))


def test_unsupported_cells_stay_in_family():
    d = dict(known=np.ones(9, bool), valid=np.ones(9, bool), net=np.ones(9), first=np.ones(9),
             strength=np.ones(9), shared=np.zeros(9), weeks=np.arange(9), slots=np.arange(9), hour=np.ones(9))
    v = h.summary(d, d["valid"], np.ones((10, 9)), detail=True)
    assert v["by_side"]["up"]["delta"] is None and v["by_side"]["down"]["auc"] is None
    assert v["pairs"]["hour"]["harm"] is None
    assert h.summary(d, ~d["valid"], np.ones((10, 9)))["n"] == 0
