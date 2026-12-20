"""Terminal observations and continuous paths must not collapse into one mask."""

import copy
import numpy as np
import pytest

from gx1.audit import native_m5_passage_lead_coverage_v1 as lc


def scenario():
    prices = np.full((9, 12), 100.0)
    prices[:, -1] = [101, 99, 100, 101, 101, 99, 99, 100, 100]
    prices[3, 0] = prices[4, -1] = prices[5, 4] = prices[6, 3] = prices[7, 2] = prices[
        8, 5
    ] = np.nan
    prices[8, -1] = np.nan
    present = np.isfinite(prices)
    opened = np.ones_like(present)
    opened[6, 3] = opened[4, -1] = False
    # A first hit stays known after a gap. Row 7 instead loses its prefix before any hit.
    end = np.array([2, 3, 2, 0, 2, 3, 2, 2, 4])
    code = np.array([1, 1, 3, -1, 2, 1, 2, -1, 3])
    last = np.array([1, 1, -1, 1, 0, 1, 2, 1, -1])
    return prices, present, opened, end, code, last


def run(prices, present, opened, end, code, last, steps=12):
    return lc.path_grid(
        prices.ravel(),
        present.ravel(),
        opened.ravel(),
        np.arange(len(end)) * 12,
        last,
        end,
        code,
        steps,
    )


def test_original_hour_support_and_censored_terminal_split():
    price, present, opened, end, code, last = scenario()
    data = run(price, present, opened, end, code, last)
    counts = np.asarray(data["counts"])
    assert counts.shape == (11, 2, 5, 9) and len(data["clock"]) == 12
    assert data["clock"][0] == [8, 0, 1, 0, 0]
    assert data["clock"][-1] == [7, 1, 1, 9, 0]
    assert counts[-1, 0, 1, 7] == counts[-1, 0, 4, 8] == counts[-1, 0, 3, 4] == 1
    assert counts[-1, 0, 3, 3] == 1 and counts[-1, 0, 2, 2] == 1
    assert counts[-1, 1].sum() == 7
    close = lc.agreement.price_side(price, present, opened)
    prior = dict(retained=9, no_forecast=0)
    for key, ix in (("raw", np.ones(9, bool)), ("available", np.abs(last) == 1)):
        first = lc.m.dm.state(end, code, 12)
        prior[key] = lc.agreement.cross(first[ix], close[ix])
    assert lc.validate_grid(data, prior, 12)
    tampered = copy.deepcopy(data)
    tampered["counts"][-1][1][1][1] -= 1
    with pytest.raises(ValueError, match="LEADS_60"):
        lc.validate_grid(tampered, prior, 12)
    with pytest.raises(ValueError, match="LEADS_GRID"):
        run(price, present, np.zeros_like(opened), end, code, last)


def test_later_hit_cannot_change_earlier_measurement_and_closure_is_no_gap():
    price, present, opened, end, code, last = scenario()
    full = run(price, present, opened, end, code, last)
    # Before a later event, both censoring and hitting after the requested lead have identical support.
    end[1] = 12
    code[1] = 2
    short = run(price, present, opened, end, code, last, 2)
    assert short["counts"] == full["counts"][:1] and short["clock"] == full["clock"][:2]
    # No first exposure on a scheduled closed step. Resume on the exact next open bar.
    price[0, 1] = np.nan
    present[0, 1] = opened[0, 1] = False
    end[0] = 3
    d = run(price, present, opened, end, code, last)
    assert d["clock"][1][3] == 8 and d["clock"][2][3] == 9
    assert d["counts"][-1][0][1][1] == 1
    # A missing open cannot be kept under risk.
    opened[0, 1] = True
    with pytest.raises(ValueError, match="LEADS_RISK"):
        run(price, present, opened, end, code, last)


def test_24h_exact_times_without_forward_filling():
    n = 288
    price = np.arange(1.0, n + 1)[None, :]
    price[0, 100] = np.nan
    present = np.isfinite(price)
    d = run(
        price,
        present,
        np.ones_like(present),
        np.array([2]),
        np.array([1]),
        np.array([1]),
        n,
    )
    arr = np.array(d["counts"])[:, 0, 1]
    assert arr[:99, 1].sum() == 99 and arr[99, 5] == 1
    assert arr[100:, 6].sum() == 187 and d["clock"][-1] == [1, 0, 0, 1, 0]
