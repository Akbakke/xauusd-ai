import copy
import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_tsscore_v1 as j


def test_bound_score():
    assert (
        j.KEYS == ("control_sequence", "sequence")
        and j.CURSOR == 586
        and j.FORWARDS == 620
    )
    assert (
        j.protocol()["recipe"] == j.pilot.recipe()
        and not j.protocol()["recipe"]["TEST"]
    )
    assert j.PARENT_NAME == j.base.runner.ROLES["tspilot"]


def test_signed_direction_order_and_zero_mass():
    pair = np.array([[0.15, 0.05], [0.1, 0.3], [0.0, 0.0], [0.2, 0.1]])
    state = np.array([5, 6, 3, 0])
    stats, sq, z = j.turn_metrics(pair, state)
    assert stats["direction"]["auc"] == 1 and stats["direction"]["n"] == 2
    np.testing.assert_allclose(sq, [0.9**2, 0.8**2, 0, 0.1**2])
    np.testing.assert_allclose(z, [-np.log(3), np.log(3)])
    assert stats["turn"]["brier"] == pytest.approx((0.8**2 + 0.6**2 + 0.3**2) / 4)
    for unknown in (4, 7, 8):
        with pytest.raises(ValueError, match="PAIR"):
            j.turn_metrics(pair, np.array([5, 6, unknown, 0]))
    pair[0] = 0
    with pytest.raises(ValueError, match="PAIR"):
        j.turn_metrics(pair, state)


def sample():
    h = 24
    n = h * 6
    idx = np.arange(n)
    state = np.tile([5, 6, 6, 5, 1, 2, 0, 3, 7, 8, 4, 0], n // 12)
    y = np.tile([1, 2, 1, 2, 1, 2, 0, -1, 1, 2, 1, -1], n // 12)
    issued = idx % 12 != 11
    t = (idx // h) * j.d.level.WEEK + idx * 5 * j.d.level.MINUTE
    rec = dict(
        issue=t,
        state=state,
        side=y,
        issued=issued,
        ctx=np.where(idx % 4 < 2, -1.0, 1.0)[:, None, None],
        last=np.where(idx % 3, 1, -1),
    )
    v = np.where(idx % 2, 0.1, -0.1)
    best = np.where(state == 6, 0.16, 0.08)
    data = dict(
        turn=np.column_stack((0.25 - best, best)),
        first=np.tile([0.1, 0.4, 0.4, 0.1], (n, 1)),
        constant=np.zeros(n),
    )
    rec.update(**data, walk=v, step1109=-v, pcontrast=v**2)
    alt = dict(data, raw=-v)
    arms = dict(
        zip(j.KEYS, [dict(data, raw=v, turn=data["turn"][:, ::-1]), alt], strict=True)
    )
    pg = j.summarize(rec, arms, 0.0, np.full(6, 15), slice(None), True)
    return pg


def test_matched_support_and_paired_weeks():
    pg = sample()
    l, r = (pg[k] for k in j.KEYS)
    assert pg["known"] == 8 * 12 and pg["events"] == pg["both_n"] == 4 * 12
    assert (
        pg["issued"] == 11 * 12
        and pg["different"] == 9 * 12
        and pg["equal"] == 12
        and pg["unknown"] == 12
    )
    assert r["first"]["n"] == 8 * 12 and r["turn"]["n"] == 8 * 12
    assert pg["signed_delta"]["weeks"] == 6 and pg["signed_delta"]["delta"] < 0
    assert (
        r["correct"] == pg["step1109"]["correct"] == pg["different"]
        and l["correct"] == 0
    )
    assert pg["direction_rank"]["delta"] == 1 and r["direction"]["auc"] == 1
    assert "turn" not in pg["pcontrast"] and "first" not in pg["step1109"]
    assert r["turn"] == l["turn"] and r["first"] == l["first"]


def test_reject_each_loss_or_reversal_regression():
    pg = sample()
    l, r = (pg[k] for k in j.KEYS)
    l["up_bias"], r["up_bias"] = 0.2, -0.1
    pg.update(months={"2024-01": copy.deepcopy(pg)}, q4=copy.deepcopy(pg))
    decision = j.decide(pg)
    assert len(decision["checks"]) == 19 and decision["all_pass"]
    for key, path in (
        ("first_auc", ("first", "auc")),
        ("turn_brier", ("turn", "brier")),
        ("q4_auc", ("q4", "auc")),
        ("both", ("both", "correct")),
        ("direction_auc", ("direction", "auc")),
        ("signed", ("signed_mse",)),
        ("bias", ("up_bias",)),
        ("monthly", ("monthly", "up_bias")),
    ):
        change = copy.deepcopy(pg)
        m = (
            change["q4"][j.KEYS[1]]
            if path[0] == "q4"
            else change["months"]["2024-01"][j.KEYS[1]]
            if path[0] == "monthly"
            else change[j.KEYS[1]]
        )
        if len(path) == 2 and path[0] not in ("monthly", "q4"):
            m = m[path[0]]
        m[path[-1]] = -1 if path[-1] in ("auc", "correct") else 1.0
        got = j.decide(change)
        assert not got["checks"][key] and not got["all_pass"]
