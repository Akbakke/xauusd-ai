"""Shared history, absolute calendar positions and matched sufficient statistics."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_fold_score_v1 as j
from gx1.audit import native_m5_post_hit_f24_score_v1 as later
from tests import test_native_m5_post_hit_ten_initial_v1 as original


@pytest.mark.parametrize("dry", [True, False])
@pytest.mark.parametrize("job", [j, later])
def test_protected_route(monkeypatch, tmp_path, dry, job):
    monkeypatch.setattr(original, "j", job)
    original.test_protected_route(monkeypatch, tmp_path, dry)


def test_pre_2024_score_route_and_annual_offsets():
    assert j.contract(2023)[1:5] == (141736, 554, (2021, 2022), 140548)
    assert later.PARENT_NAME == j.fit.run.ROLES["f24r"]
    assert later.CHECKPOINT == j.fit.epoch.checkpoint(2023)
    assert later.FINAL != j.FINAL and later.FILES != j.FILES
    assert later.YEARS == (2021, 2022, 2023)
    assert (later.ROWS, later.STEPS, later.ISSUED) == (212420, 831, 210632)
    assert later.protocol()["gate"] == j.protocol()["gate"]
    with pytest.raises(ValueError, match="FOLD_SCORE_CUT"):
        j.contract(2025)
    axis = np.append(times(), np.array(["2023-01-03", "2023-12-29"], "datetime64[ns]").view(np.int64))
    annual, months = j.slices(axis, later.YEARS)
    assert len(months) == 36 and annual["2023"] == slice(6, 8)
    assert months["2023-01"] == slice(6, 7) and months["2023-12"] == slice(7, 8)
    assert np.array_equal(np.concatenate([axis[sl] for sl in months.values()]), axis)
    with pytest.raises(ValueError):
        j.slices(np.append(axis, axis[-1] + 5 * j.init.init.decade.DAY), later.YEARS)


def times():
    return np.array(
        [
            "2021-01-08",
            "2021-12-30T10:00",
            "2021-12-30T10:05",
            "2022-01-03T12:00",
            "2022-01-03T12:05",
            "2022-12-28T12:00",
        ],
        dtype="datetime64[ns]",
    ).view(np.int64)


def test_absolute_month_and_year_slices():
    t = times()
    annual, months = j.slices(t, (2021, 2022))
    assert annual == {"2021": slice(0, 3), "2022": slice(3, 6)}
    assert (
        len(months) == 24
        and months["2022-01"] == slice(3, 5)
        and months["2022-12"] == slice(5, 6)
    )
    assert np.array_equal(np.concatenate([t[sl] for sl in months.values()]), t)
    for bad in (
        t[::-1],
        t[3:],
        np.append(t, t[-1]),
        np.append(t, t[-1] + 10 * j.init.init.decade.DAY),
    ):
        with pytest.raises(ValueError):
            j.slices(bad, (2021, 2022))


def test_december_issued_scores_survive_january_without_realized_filter():
    t = times()
    side = np.array([1, -1, 2, 0, 2, 1], np.int8)
    issued = np.ones(len(t), bool)

    def make(gap, y):
        probs = np.ones((len(t), 3))
        probs[:, 1] = np.exp(gap)
        probs /= probs.sum(1, keepdims=True)
        raw = dict(
            raw=gap,
            probs=probs,
            first=np.zeros((6, 4)),
            parts=np.zeros((6, 5)),
            turn=np.zeros((6, 2)),
        )
        return j.src.prepare(raw, t, y, issued, 0.0)

    gap = np.linspace(-0.16, 0.08, 6)
    one = make(gap, side)
    assert one["count"].tolist() == [0, 0, 1, 2, 3, 0]
    assert one["fixed"][3] == pytest.approx(gap[3] - np.mean(gap[1:3]))
    two = make(gap, np.full_like(side, -1))
    assert all(np.array_equal(one[k], two[k]) for k in j.KEYS if k != "side")
    gap[4:] += 0.8
    other = make(gap, side)
    assert all(np.array_equal(one[k][:4], other[k][:4]) for k in j.KEYS)
    overall = j.src.summarize(one, 0.0, slice(None))
    parts = [j.src.summarize(one, 0.0, sl) for sl in j.slices(t, j.YEARS)[0].values()]
    j.check_totals(overall, parts)
    parts[1]["raw"]["correct"] += 1
    with pytest.raises(ValueError, match="CALLS"):
        j.check_totals(overall, parts)
