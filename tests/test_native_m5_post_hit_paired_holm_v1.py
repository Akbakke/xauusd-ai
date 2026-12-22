"""Independent row reference for the high-resolution frozen Holm check."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_paired_holm_v1 as j
from tests.test_native_m5_post_hit_ten_score_v1 import panel_data


@pytest.mark.parametrize("sizes", [[15], [6, 4, 5]])
def test_exact_first_chunk_against_frozen_estimator(sizes):
    d = {k: np.concatenate([v] * 60) for k, v in panel_data().items()}
    rng = np.random.default_rng(33)
    d["recent"] = rng.normal(size=len(d["side"]))
    d["history"] = d["recent"] + rng.normal(0, 0.2, len(d["side"]))
    for arm in ("recent", "history"):
        d[arm + "_first"] = rng.dirichlet(np.ones(4), len(d["side"]))
        d[arm + "_turn"] = d[arm + "_first"][:, 1:3] * rng.uniform(0.1, 0.9, size=(len(d["side"]), 2))
    ids = np.repeat(np.arange(15), 32)
    masks = {"all": np.ones(len(ids), bool), "some": np.arange(len(ids)) % 5 != 0}
    n = 59
    draw = np.random.default_rng(j.blocks.SEED)

    def chunk():
        return np.hstack([j.blocks.draws(x, draw, n) for x in sizes])

    first = chunk()
    page = {}
    for k, m in masks.items():
        r = j.scored.panel(d, m)
        page[k] = dict(inference=j.blocks.inference(d, m, ids, first, r))
    table = j.weekly(d, masks, ids, sum(sizes), page)
    assert len(table[0]) == 10
    counts = j.risk_counts(sizes, table, 3*n, n)
    all_weights = np.vstack([first, chunk(), chunk()])
    for k, m in masks.items():
        r = j.scored.panel(d, m)
        expected = j.blocks.inference(d, m, ids, all_weights, r)
        for loss in j.blocks.LOSSES:
            b, empty = counts[k, loss]
            assert empty == 0 and (b+1)/(3*n+1) == expected[loss]["p_worse"]
    table[2][0] = -1.0
    with pytest.raises(ValueError, match="HOLM_REPLAY"):
        j.risk_counts(sizes, table, n, n)


def test_family_resolution_and_empty_draw_preserved():
    assert j.CHUNK == 10000 and j.DRAWS == 1000000
    assert j.blocks.holm([1 / (j.CHUNK+1)] * 1000)[0] > j.ALPHA
    assert j.blocks.holm([1 / (j.DRAWS+1)] * 1000)[0] < j.ALPHA
    pages = {k: {"top": {"inference": {"brier": {"point": 0.01}}}} for k in j.pool.WINDOWS}
    results = {k: {("top", "brier"): (0, 0)} for k in pages}
    results["2022"][("top", "brier")] = (0, 1)
    res = j.adjust(pages, results)
    assert res["family"] == 20 and len(res["stable"]) == len(res["worsening"]) == 3
    assert res["cells"]["2022"]["top"]["brier"] == {"empty": 1}
    assert res["cells"]["pooled"]["top"]["log_loss"] is None
    assert res["cells"]["pooled"]["top"]["brier"]["adjusted"] == pytest.approx(20/1000001)
    del results["pooled"][("top", "brier")]
    with pytest.raises(ValueError, match="HOLM_SUPPORT"):
        j.adjust(pages, results)


def test_sensitivity_and_direction_of_risk():
    lo, point, hi = j.precision(50, j.DRAWS)
    assert lo < 0.05 / 1000 < point < hi
    assert 0 <= j.precision(0, j.DRAWS)[0] < 1e-10
    assert j.precision(0, j.DRAWS)[2] < 0.05/1000
    assert j.protocol()["gate"] == j.pool.protocol()["gate"]
