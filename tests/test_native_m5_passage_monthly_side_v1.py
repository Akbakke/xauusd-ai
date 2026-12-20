"""Frozen sequence monthly comparisons. Only artificial scores and calendars."""

import numpy as np
import pytest

from gx1.audit import native_m5_passage_monthly_side_v1 as m


def inputs():
    score = np.array([-1.0, 1.0, 2.0, np.nan, 1.0, 1.0, 2.0])
    return (
        {k: score.copy() for k in m.ARMS},
        np.array([2, 1, 3, 4, 0, 2, 1]),
        np.array([-1, 1, 1, -1, 1, 0, 2]),
    )


def test_issued_reference_does_not_condition_on_hits():
    scores, control, last = inputs()
    row = m.month(scores, control, last)
    control[0], control[1] = 1, 2
    altered = m.month(scores, control, last)
    assert row["means"] == altered["means"]
    assert row["means"]["sequence"] == pytest.approx(
        np.nanmean(1 / (1 + np.exp(-scores["sequence"])))
    )
    assert row["sequence"]["auc"] == 1 and altered["sequence"]["auc"] == 0
    assert row["issued"] == 6 and row["rows"] == 2 and row["up"] == 1


def test_fail_closed_clock_and_single_side():
    scores, control, last = inputs()
    scores["sequence"][3] = 0
    with pytest.raises(ValueError, match="MONTHLY_CLOCK"):
        m.month(scores, control, last)
    scores["compact"][3] = 0
    last[1] = 0
    with pytest.raises(ValueError, match="MONTHLY_SUPPORT"):
        m.month(scores, control, last)


def test_reference_uses_immediately_previous_issued_level():
    months = {k: m.month(*inputs()) for k in m.MONTHS}
    months["2021-12"]["means"]["sequence"] = 0.8
    vals = m.monthly_values(months, "sequence")
    assert not np.any(vals[0, 4:])
    pos = m.MONTHS.index("2022-01")
    expected = 0.8**2 + 0.2**2 - 2 * months["2022-01"]["sequence"]["brier"]
    assert vals[pos, 5] == pytest.approx(expected)
    expected_log = -np.log(0.8 * 0.2) - 2 * months["2022-01"]["sequence"]["log_loss"]
    assert vals[pos, 6] == pytest.approx(expected_log)
    months["2022-01"]["means"]["sequence"] = 0.01
    altered = m.monthly_values(months, "sequence")
    assert (
        np.array_equal(vals[: pos + 1], altered[: pos + 1])
        and altered[pos + 1, 5] != vals[pos + 1, 5]
    )
    del months["2021-12"]
    with pytest.raises(ValueError, match="MONTHLY_PERIOD"):
        m.monthly_values(months, "sequence")


def test_paired_draws_and_half_rank_ties():
    scores, c, last = inputs()
    scores["sequence"][0] = 1.0
    months = {k: m.month(scores, c, last) for k in m.MONTHS}
    z = m.summary(months)
    assert z["compact"]["rows"] == 94 and z["sequence"]["previous_rows"] == 92
    assert z["compact"]["all"][0] == 0.5 and z["sequence"]["all"][0] == 0
    assert z["compact"]["stable"] and not z["sequence"]["stable"]
    assert z["paired_effect_difference_interval"][1][0] == -0.5
    assert z == m.summary(months)
