"""A D1-only swap must preserve the chronological control at every resolution."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_compact_d1_v1 as daily
from tests.test_native_m5_passage_compact_m5_v1 import make_model, tape

m = daily.m


@torch.no_grad()
def test_d1_swap_never_also_lags_m5(monkeypatch):
    monkeypatch.setattr(m, "LAG", 256)
    model = make_model()
    pack = tape(0, 516)
    pack["values"] = np.zeros((516, m.a.base.WIDTH), np.float32)
    pack["values"][:, 3] = np.arange(516) / 500
    pack["values"][:, 4:6] = np.arange(516)[:, None] / 620
    pack["current_sign"] = np.full(516, 2)
    groups = {
        "M5": [3],
        "D1": [4, 5],
        "other": [i for i in range(m.a.base.WIDTH) if i not in (3, 4, 5)],
    }
    history, offset, _ = m.donor_history(pack, groups["D1"], None)
    target = (torch.full((516,), 2), torch.arange(516) % 2 + 1)
    clock = torch.ones(516, 288, dtype=torch.bool)
    result, records, count = m.yearly(
        model,
        pack,
        target,
        clock,
        {"visited": [0], "probe": [1]},
        history,
        offset,
        groups,
        {},
        "cpu",
        exchanged_tf="D1",
    )
    assert len(records) == 1 and count == 4
    current = torch.tensor(pack["values"][256:512])
    earlier = torch.tensor(pack["values"][:256])
    swapped = current.clone()
    swapped[:, 4:6] = earlier[:, 4:6]

    def expected(x):
        return m.dm.issue_scores(model(x), clock[:256])[0][:, 3]

    assert np.array_equal(result["score"][:256], expected(current))
    assert np.array_equal(result["lag"][:256], expected(swapped))
    assert not np.array_equal(result["lag"][:256], expected(earlier))


def control():
    issued = dict(rows=10, original=dict(up=6), parts=[0.1, 0.1], mean_p_up=[0.7, 0.6])
    entry = dict(rows=7, up=3, parts=[0.1, 0.1], original=dict(wins2=9), issued=issued)
    return dict(
        checkpoint_sha256="ck",
        source_rows_sha256="rows",
        native_forwards=2,
        keys=["D1", "M5"],
        columns=[1, 2],
        peak_rounding=0.0,
        summary=dict(level_covariance={}, within_month_separation={}),
        years={"2023": deepcopy(entry)},
        months={"2023-06": deepcopy(entry)},
        all=entry,
    )


@pytest.mark.parametrize(
    "field", ["clock", "year", "month", "score", "weight", "column", "issued", "parts"]
)
def test_changed_control_rejected(field):
    old = control()
    candidate = deepcopy(old)
    candidate["all"]["issued"]["mean_p_up"][1] = 0.51
    assert daily.matched(candidate, old)
    if field == "clock":
        candidate["native_forwards"] += 1
    if field == "year":
        candidate["years"]["2023"]["rows"] -= 1
    if field == "month":
        candidate["months"].clear()
    if field == "score":
        candidate["all"]["original"]["wins2"] += 1
    if field == "weight":
        candidate["checkpoint_sha256"] = "other"
    if field == "column":
        candidate["columns"].reverse()
    if field == "issued":
        candidate["all"]["issued"]["mean_p_up"][0] += 0.01
    if field == "parts":
        candidate["summary"]["level_covariance"]["M5"] = 0.1
    with pytest.raises(ValueError, match="DAILY_"):
        daily.matched(candidate, old)


def test_other_clock_or_lag_cannot_load():
    for route, lag in (("tf:M5", 4096), ("tf:D1", 4095), ("native_D1", 4096)):
        with pytest.raises(ValueError, match="DAILY_BINDING"):
            daily.measure(dict(route=route, lag=lag), {})
