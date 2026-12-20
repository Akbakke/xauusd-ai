"""Check ordered barrier events and keep point-in-time censoring explicit."""

import copy
import numpy as np
import pytest

from gx1.audit import native_m5_passage_opposite_v1 as op


def fixture():
    px = np.full((12, 12), 100.0)
    hi = px.copy()
    lo = px.copy()
    hi[[0, 2, 3, 4, 7, 8], 1] = 101
    lo[[1, 2, 9], 1] = 99
    lo[[0, 4], 2] = 99
    hi[1, 2] = 101
    lo[[3, 7, 10], 3] = 99
    hi[11, -1] = 101
    px[[0, 1, 11], -1] = 101
    hi[[0, 1, 11], -1] = 101
    px[8, -1] = lo[8, -1] = 99.5
    px[5, 0] = np.nan
    px[[3, 7, 9, 10], 2] = np.nan
    px[4, 3] = np.nan
    obs = np.isfinite(px)
    opened = np.ones_like(obs)
    opened[7, 2] = False
    last = np.ones(len(px))
    last[9] = 0
    last[11] = 2
    end = np.array([2, 2, 2, 2, 2, 0, 12, 2, 2, 2, 2, 12])
    code = np.array([1, 2, 3, 1, 1, -1, 0, 1, 1, 2, -1, 1])
    flat = [x.ravel() for x in (px, hi, lo, obs, opened)]
    ix = np.arange(len(px)) * 12
    prior = op.leads.path_grid(flat[0], flat[3], flat[4], ix, last, end, code, 12)
    return (*flat, ix, last, end, code, np.ones(len(px)), 12, prior)


def test_order_strictly_later_touch_survives_price_loss_and_same_bar_is_separate():
    args = fixture()
    row = op.ordered(*args)
    assert op.validate(row, args[-1], 12)
    assert row["states"][0] == [3, 5, 2, 1, 1, 0, 0, 0, 0]
    assert row["second_risk"][:3] == [[0, 0], [3, 1], [2, 0]]
    assert row["states"][1] == [2, 2, 0, 1, 2, 2, 1, 1, 1]
    assert row["states"][-1] == [1, 2, 0, 1, 2, 3, 1, 1, 1]
    assert row["pairs"][-1] == [[[1, 0], [0, 1]], [[0, 0], [1, 0]]]
    assert row["matched"] == [[0, 0], [0, 0]]
    assert row["second_risk"][-1] == [1, 0]


def test_missing_expected_open_is_not_an_exposure_or_a_late_event():
    args = fixture()
    prior = args[-1]
    data = op.ordered(*args)
    short = op.ordered(*args[:-2], 3, prior)
    assert all(short[k] == data[k][:2] for k in ("states", "second_risk", "pairs"))
    assert short["matched"] is None
    # Do not use a later physical price to patch the lost prefix.
    args[2][3 * 12 + 3] = 95.0
    assert op.ordered(*args) == data


@pytest.mark.parametrize(
    "field", ["states", "second_risk", "pairs", "counts", "clock", "width", "price"]
)
def test_discrepancies_are_rejected(field):
    args = fixture()
    prior = copy.deepcopy(args[-1])
    row = op.ordered(*args)
    with pytest.raises((ValueError, RuntimeError), match="OPPOSITE"):
        if field in ("clock", "counts"):
            prior[field][0][0] = 999
            op.ordered(*args[:-1], prior)
        elif field in ("width", "price"):
            args[9 if field == "width" else 0][0] = np.nan
            op.ordered(*args)
        else:
            if field == "pairs":
                row[field][-1][0][0][1] += 1
            else:
                row[field][0][0] += 1
            op.validate(row, prior, 12)
