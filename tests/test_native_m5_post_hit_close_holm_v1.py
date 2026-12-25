"""Match chronological harm weights, signs and Monte Carlo precision on synthetic rows."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_close_holm_v1 as j


def test_resolution_must_be_possible_before_drawing():
    with pytest.raises(ValueError, match="HOLM_DRAW_RESOLUTION"):
        j.precision.require_resolution(600, 10000)
    with pytest.raises(ValueError, match="HOLM_DRAW_RESOLUTION"):
        j.precision.require_resolution(600, 11998)
    j.precision.require_resolution(600, 11999)
    j.precision.require_resolution(600, 1_000_000)
    assert j.protocol()["comparisons"] == 50 * len(j.parent.CONTROLS) * len(j.score.pool.WINDOWS)


def test_single_shared_weight_stream_and_paired_harm_sign():
    sizes = [10, 12, 14]
    n = sum(sizes) * 80
    rng = np.random.default_rng(72)
    slots = np.repeat(np.arange(sum(sizes)), 80)
    year = np.repeat(np.arange(2022, 2025), np.asarray(sizes)*80)
    d = dict(weeks=slots, slots=slots, year=year, first=rng.choice([-1, 1], n),
             valid=np.ones(n, bool), known=np.ones(n, bool), net=rng.choice([-1, 1], n),
             shared=rng.normal(size=n), hour=rng.normal(size=n), strength=rng.choice([-1., 0., 1.], n))
    d["hour"][::3] = np.nan
    masks = dict(all=d["known"], thin=np.arange(n) < 5)
    stream = np.random.default_rng(j.blocks.SEED)
    def draw():
        return np.hstack([j.blocks.draws(size, stream, 63) for size in sizes])
    w = draw()
    pages = {y: {k: j.parent.summary(d, mask if y=="pooled" else mask & (year==int(y)), w)
                 for k, mask in masks.items()} for y in j.score.pool.WINDOWS}
    _, table = j.table(d, masks, slots, sizes, pages)
    counts = j.precision.risk_counts(sizes, table, 3*63, 63)
    full = np.vstack((w, draw(), draw()))
    assert len(counts) == 12
    for (y, name, label), (b, empty) in counts.items():
        take = masks[name] if y=="pooled" else masks[name] & (year==int(y))
        original = j.parent.summary(d, take, full)["pairs"][label]
        assert not empty and original["harm"]["p_worse"] == (b+1)/(len(full)+1)
        assert original["harm"]["point"] == -original["delta"]["point"]
    pages["2023"]["all"]["pairs"]["hour"]["lost"] += 1
    with pytest.raises(ValueError, match="CLOSE_HOLM_PAIRS"):
        j.table(d, masks, slots, sizes, pages)
