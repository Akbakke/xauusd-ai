"""Fold boundary and exact routing of the second and third frozen TRAIN comparison."""

from types import SimpleNamespace

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_paired23_v1 as j
from gx1.audit import native_m5_post_hit_paired24_v1 as last
from tests import test_native_m5_post_hit_ten_initial_v1 as full


@pytest.mark.parametrize("dry", [True, False])
@pytest.mark.parametrize("job", [j, last])
def test_exact_route(monkeypatch, tmp_path, dry, job):
    monkeypatch.setattr(full, "j", job)
    full.test_protected_route(monkeypatch, tmp_path, dry)


@pytest.mark.parametrize("year,missing", [(2022, 265), (2023, 0), (2024, 0)])
def test_row_before_first_forecast(year, missing):
    tick = j.shared.init.task.TICK
    cutoff = j.shared.init.warm.cut_ns(year)
    issue = cutoff + np.arange(-300, 6, dtype=np.int64) * tick
    provider = SimpleNamespace(issue_ns=issue)
    tail = (issue[: 300 - missing],)
    gap = j.shared.check_tail(tail, provider, 300, year)
    assert np.array_equal(gap, np.arange(300 - missing, 300))
    for end in (299 - missing, 301 - missing, 0):
        with pytest.raises(ValueError, match="PAIRED_WINDOW_HANDOFF"):
            j.shared.check_tail((issue[:end],), provider, 300, year)
    with pytest.raises(ValueError):
        j.shared.check_tail(tail, provider, 300, 2025)


def test_no_cross_fold_forecast_or_fitted_cut():
    p = dict(years=[2023], weights=j.FINAL, protocol=j.protocol(), output_names=list(j.FILES))
    assert len(set(j.FINAL.values())) == 3 and j.protocol()["gate"] == j.shared.protocol()["gate"]
    for changed in (
        dict(p, years=[2022]),
        dict(p, weights=j.shared.FINAL),
        dict(p, protocol=j.shared.protocol()),
        dict(p, output_names=list(j.shared.FILES)),
    ):
        with pytest.raises(ValueError, match="PAIRED_FROZEN_SCOPE"):
            j.measure(changed, {})


def test_2024_extra_batch_and_previous_weights_rejected():
    assert last.PARENT_NAME == last.fit.run.ROLES["h24r"]
    assert last.protocol()["gate"] == j.protocol()["gate"]
    assert len(set(j.FINAL.values()) | set(last.FINAL.values())) == 6
    for year, groups in ((2022, 277), (2023, 277), (2024, 278)):
        rows, issued, up, down, equal, extra, calls = j.shared.year_contract(year)
        assert 0 < up + down + equal <= issued < rows
        assert (rows + j.shared.a.B - 1) // j.shared.a.B == groups
        assert calls == 2 * groups + (extra + j.shared.a.B - 1) // j.shared.a.B
    assert j.shared.year_contract(2024) == (70943, 70343, 35412, 32376, 59, 0, 556)
    p = dict(years=[2024], weights=last.FINAL, protocol=last.protocol(), output_names=list(last.FILES))
    for changed in (
        dict(p, years=[2023]),
        dict(p, weights=j.FINAL),
        dict(p, protocol=j.protocol()),
        dict(p, output_names=list(j.FILES)),
    ):
        with pytest.raises(ValueError, match="PAIRED_FROZEN_SCOPE"):
            last.measure(changed, {})
