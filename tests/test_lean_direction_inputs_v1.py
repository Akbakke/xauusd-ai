"""The lean inputs drop exactly the agreed columns and never confuse a missing level with price on the level."""

import numpy as np
import pytest

from gx1.features import lean_direction_inputs_v1 as lean

MTF, SIGNAL = lean.stored_names()


def rows(n=1, names=MTF, **values):
    x = np.zeros((n, len(names)), np.float32)
    for k, v in values.items():
        x[:, names.index(k)] = v
    return x


def column(tf, x, name):
    return lean.lean(tf, x)[:, lean.names(tf).index(name)]


def test_exactly_200_columns_leave_and_the_rest_keep_their_order():
    assert {tf: len(lean.REMOVED[tf]) for tf in lean.TIMEFRAMES} == {"M5": 37, "M15": 39, "H1": 40, "H4": 39, "D1": 45}
    assert sum(len(v) for v in lean.REMOVED.values()) == 200
    for tf in lean.TIMEFRAMES:
        assert list(lean.names(tf)) == [k for k in MTF if k not in lean.REMOVED[tf]]
        for kept in ("swing_dist_last_swing_high_atr", "swing_retracement_from_last_impulse", "ema200_dist_atr"):
            assert kept in lean.names(tf)


def test_untouched_columns_pass_through_unchanged():
    x = np.random.default_rng(1).gamma(1, 1, (50, len(MTF))).astype(np.float32)
    same = [k for k in lean.names("H1") if k not in lean.SLOTS and k != "geomchan_pos_0_1"]
    for k in same:
        np.testing.assert_array_equal(column("H1", x, k), x[:, MTF.index(k)])


@pytest.mark.parametrize("field, owner", sorted(lean.SLOTS.items()))
def test_missing_is_zero_and_on_it_is_one(field, owner):
    if field == owner:  # a pending retest's own age starts at one bar
        near, far = column("H4", rows(**{owner: 1}), field), column("H4", rows(**{owner: 50}), field)
    else:
        near, far = column("H4", rows(**{owner: 1, field: 0}), field), column("H4", rows(**{owner: 1, field: 50}), field)
    missing = column("H4", rows(), field)
    assert missing == 0 < far < near <= 1
    if field != owner:
        assert near == 1


def test_nearness_keeps_the_order_and_can_be_undone():
    d = np.r_[0, np.geomspace(1e-3, 5000, 400)]
    z = lean.nearness(d, np.ones(len(d), bool))
    assert (np.diff(z) < 0).all()
    np.testing.assert_allclose(np.expm1(1 / z - 1), d, rtol=1e-9, atol=1e-12)


def test_channel_position_is_centred_and_neutral_without_a_channel():
    put = lambda active, pos: column("M15", rows(geomchan_active=active, geomchan_pos_0_1=pos), "geomchan_pos_0_1")[0]  # noqa: E731
    assert (put(1, 0), put(1, 0.5), put(1, 1), put(0, 0)) == (-1, 0, 1, 0)


def test_signal_lane_only_adds_long_lines_and_the_clock():
    assert len(lean.signal_extra_names()) == 36 and "ctx_cont.hour_sin" in lean.signal_extra_names()
    x = rows(names=SIGNAL, **{"chart.geomline_above_active_count": 2, "chart.geomline_above_dist_atr": 0})
    z = dict(zip(lean.signal_extra_names(), lean.signal_extra(x)[0]))
    assert z["chart.geomline_above_dist_atr"] == 1 and z["chart.geomline_below_dist_atr"] == 0


def test_wrong_shape_timeframe_or_negative_distance_is_refused():
    with pytest.raises(ValueError, match="WIDTH"):
        lean.lean("M5", np.zeros((2, 255)))
    with pytest.raises(ValueError, match="TIMEFRAME"):
        lean.names("M1")
    with pytest.raises(ValueError, match="NEGATIVE_DISTANCE"):
        lean.lean("M5", rows(mtf_level_above_touch_count=1, mtf_level_above_dist_atr=-1))
