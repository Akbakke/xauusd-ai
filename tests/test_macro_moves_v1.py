"""Planned releases beside large moves: which dates count, which moves they belong to, and no look ahead."""

import numpy as np
import pandas as pd
import pytest

from gx1.setups import macro, market
from tests.test_setups_v1 import tape

PAGE = "Release: X\nFile Created: 2026-12-28 7:02 AM CDT\n2024-01-12\n2024-02-14\n2024-02-16\n2024-03-14\n2024-04-15\n2024-04-23\n"


def test_revisions_are_left_out():
    assert list(macro.dates(PAGE, "last").strftime("%m-%d")) == ["01-12", "02-16", "03-14", "04-23"]
    assert list(macro.dates(PAGE, "first").strftime("%m-%d")) == ["01-12", "02-14", "03-14", "04-15"]


@pytest.mark.parametrize("close,want", [("12:30", "SAME_DAY"), ("12:35", "NEWS"), ("13:30", "NEWS"), ("13:35", "SAME_DAY"), ("20:55", "SAME_DAY"), ("22:05", "QUIET")])
def test_a_move_belongs_to_a_release_inside_its_own_hour(close, want):
    """The number comes 12:30 UTC. A bar that closes then has not seen it. The trading day is over at 21:00."""
    release = [pd.Timestamp("2025-06-06 12:30", tz="UTC"), pd.Timestamp("2025-01-15 13:30", tz="UTC")]
    assert macro.group([pd.Timestamp(f"2025-06-06 {close}", tz="UTC")], release).tolist() == [want]


def test_a_day_without_a_release_is_quiet():
    assert macro.group([pd.Timestamp("2025-06-09 13:00", tz="UTC"), pd.Timestamp("2020-01-01 13:00", tz="UTC")], [pd.Timestamp("2025-06-06 12:30", tz="UTC")]).tolist() == ["QUIET", "QUIET"]


def test_moves_look_back_only_and_are_the_same_both_ways():
    bars = tape()
    m = market.read(bars)
    full = macro.moves(m, m.mirrored())
    assert (full > 0).sum() > 5 and (full < 0).sum() > 5
    np.testing.assert_array_equal(macro.moves(m.mirrored(), m), -full)
    for cut in (4000, 8191):
        part = market.read(bars.iloc[:cut])
        np.testing.assert_array_equal(macro.moves(part, part.mirrored()), full[:cut])
    i = int(np.flatnonzero(full < 0)[-1])
    hour = bars.iloc[i - 11 : i + 1]
    assert hour.high.max() - hour.low.min() > 2.2 * m.unit[i]
