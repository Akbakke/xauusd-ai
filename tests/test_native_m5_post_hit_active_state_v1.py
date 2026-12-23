import io
import zipfile
import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_active_state_v1 as j


def test_only_requested_prefix_and_lead():
    b = io.BytesIO()
    x = np.zeros((4100, 5, 288), bool)
    x[4096:, 3, j.AT] = True
    x[:, 2, j.AT + 1] = True
    np.savez_compressed(b, state_up=x)
    with zipfile.ZipFile(b) as z:
        y = j.prefix(z, "state_up", dict(shape=list(x.shape), dtype="|b1"), 4097)
        assert y.shape == (4097, 5) and y.sum() == 1 and y[-1, 3]


def test_timing_gap_and_early_turn_censoring():
    t = np.array([1, 2, 3, 13, 15, 16], dtype=np.int64) * j.prev.BAR
    n = len(t)
    raw = dict(
        issue=t[:3],
        rows=j.decade.PRIOR + np.arange(3),
        side=np.array([1, -1, 2]),
        recent=np.array([0.1, 0.2, -0.1]),
        state=np.array([5, 1, 2]),
    )
    d = dict(
        issue_ns=t,
        risk_known_through_ns=np.tile(t[:, None] + j.prev.HOUR, (1, 5)),
        first_event_observed=np.zeros((n, 5), bool),
        first_event_time_ns=np.full((n, 5), -1, dtype=np.int64),
    )
    for k in j.FIELDS:
        d["current_" + k] = np.ones((n, 5), bool)
        d["state_" + k] = np.ones((n, 5), bool)
        d["state_" + k][1] = False
    d["first_event_observed"][0, 1] = True
    d["first_event_time_ns"][0, 1] = t[1]
    d["risk_known_through_ns"][0, 1:3] = t[2]
    aligned = j.align(d, raw)
    assert aligned["turn_known"][0, 1] and not aligned["turn_known"][0, 2]
    assert not aligned["continuous"][0, 1] and aligned["turn"][0, 1]
    d["state_up"][1, 0] = True
    with pytest.raises(ValueError, match="ACTIVE_STATE_JOIN"):
        j.align(d, raw)


def test_flat_unknown_and_direction_are_distinct():
    def col(x):
        return np.array(x, dtype=bool)[:, None]

    d = dict(
        side=np.array([1, 1, 2, 2, 1, 1, 2, 0]),
        gap=np.array([1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0]),
        current_direction_known=col([1] * 8),
        current_up=col([1] * 8),
        state_up=col([1, 0, 0, 0, 1, 1, 1, 1]),
        state_direction_known=col([1, 1, 1, 1, 0, 1, 1, 1]),
        state_activity=col([1, 0, 1, 1, 1, 0, 1, 1]),
        state_activity_known=col([1, 1, 1, 1, 1, 0, 1, 1]),
        turn=col([0] * 8),
        turn_known=col([1] * 8),
        barrier=np.zeros(8),
    )
    z = j.panel(d, 0, np.ones(8, bool), np.arange(8))
    assert (
        z["known"],
        z["n"],
        z["flat"],
        z["unknown_activity"],
        z["unknown_direction"],
    ) == (7, 4, 1, 1, 1)
    assert z["up_bias"] == 0.25 and z["right_up"] == 2 and z["right_down"] == 1
    page = {
        tf: dict(all=dict(supported=True, interval={"lo": 0.01}))
        for tf in j.native.TIMEFRAMES
    }
    assert j.decision({"2024": page})["status"] == "UP_EXCESS_PERSISTS"
    page["H4"]["all"]["interval"]["lo"] = 0
    assert j.decision({"2024": page})["stops"] == ["H4"]
