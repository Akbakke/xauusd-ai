import json
import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_hidden_groups_v1 as j


def test_fixed_masks_denominator_support_and_worst():
    rng = np.random.default_rng(3277)
    n = 2400
    y = rng.integers(1, 3, n)
    y[::13] = 0
    y[::29] = -1
    opening = np.ones(n, bool)
    opening[::58] = False
    gap = rng.normal(size=n)
    data = dict(
        side=y,
        issued=opening,
        recent=gap,
        history=gap,
        recent_prior=gap * 0,
        history_prior=gap * 0,
        pcontrast=gap,
        candidate=-gap,
        week=np.repeat(np.arange(12), 200),
        state=np.ones(n, int),
        event=np.ones(n, int),
    )
    for k in ("recent", "history"):
        data[k + "_first"] = np.full((n, 4), 0.25)
        data[k + "_turn"] = np.full((n, 2), 0.06)
    masks = dict(
        all=np.ones(n, bool), half=np.arange(n) % 2 == 1, thin=data["week"] < 7, absent=np.zeros(n, bool)
    )
    weights = j.blocks.draws(12, rng, 110)
    pg = j.groups(data, masks, weights)
    assert pg["all"]["coverage"] == 1
    assert pg["half"]["coverage"] == 1200 / opening.sum()
    assert pg["half"]["scheduled"] > pg["half"]["scores"]["candidate"]["n"]
    assert pg["thin"]["support"]["recent"]["up"]["outcomes"]["n"] >= 100 and not pg["thin"]["supported"]
    assert not pg["absent"]["supported"] and pg["absent"]["scores"]["candidate"]["n"] == 0
    assert j.describe(pg)["worst"] == "half"
    assert j.describe(dict(all=pg["all"], thin=pg["thin"]))["worst"] is None
    assert json.loads(json.dumps(pg, allow_nan=False)) == pg
    data["issued"][1] = False
    with pytest.raises(Exception, match="HG_SCHEDULE"):
        j.groups(data, masks, weights)
