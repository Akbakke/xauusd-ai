import numpy as np
import pandas as pd
import pytest

from gx1.audit import panel_bot_test_v1 as sealed


def test_run_is_open_only_for_exact_code_and_prices_and_once():
    def policy(**k):
        return {"panel_bot_v1": {"sealed_run": dict(dict(status="AUTHORIZED_NOT_RUN", code="c", prices={"a": "1"}), **k)}}

    sealed.permission(policy(), {"a": "1"}, "c")
    for bad in (dict(status="CONSUMED"), dict(code="x"), dict(prices={"a": "2"})):
        with pytest.raises(ValueError, match="SEALED_RUN_NOT_OPEN"):
            sealed.permission(policy(**bad), {"a": "1"}, "c")


def test_archives_must_agree_before_later_bars_are_added():
    t = pd.date_range("2026-06-30", periods=30, freq="h", tz="UTC")
    new = pd.DataFrame(dict(time=t, close=np.arange(30.0)))
    old = new[:24].copy()
    pd.testing.assert_frame_equal(sealed.joined(old, new, sealed.BEGIN), new)
    old.loc[3, "close"] = 9
    with pytest.raises(ValueError, match="ARCHIVES_DIFFER"):
        sealed.joined(old, new, sealed.BEGIN)


def test_verdict():
    assert sealed.verdict(5, 0.05, -8, 90) == "PASSED"
    assert sealed.verdict(5, 0.05, -8, 70) == sealed.verdict(-3, 0.05, -8, 90) == sealed.verdict(5, -0.01, -8, 90) == "UNCLEAR"
    assert sealed.verdict(-9, 0.05, -8, 90) == sealed.verdict(-1, -0.01, -8, 90) == "BROKEN"


def test_usual_periods_have_the_right_length():
    assert (sealed.usual(pd.Series(np.ones(500)), 73, 50) == 73).all()
