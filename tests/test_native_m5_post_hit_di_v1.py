"""Synthetic checks of matched sign and ranked-skill diagnostics."""

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_di_v1 as d
from tests import test_native_m5_first_passage_sequence_forward_v1 as routing


def test_protected_route(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "f", d)
    validate = routing.run.validate_route
    monkeypatch.setattr(
        routing.run, "validate_route", lambda *args: validate(*args, job=d)
    )
    for dry in (False, True):
        routing.test_exact_protected_route(dry)
    routing.test_shell_matches_only_the_exact_new_pair(tmp_path)


def test_two_orders_split_logits_probabilities_and_calls_independently():
    x = np.array([0.3, 0.7, -0.4, -0.05])
    y = np.array([-0.6, 0.1, 0.3, -0.17])
    z = d.split(x + y + 0.05, x, y, 0.05)
    reverse = d.split(x + y + 0.05, y, x, 0.05)
    assert z["logit"]["global"] == pytest.approx(x.mean())
    assert z["logit"]["rest"] == pytest.approx(y.mean())
    assert sum(z["probability"].values()) == pytest.approx(
        (1 / (1 + np.exp(-x - y - 0.05))).mean()
    )
    assert sum(z["call"].values()) == pytest.approx(0.25)
    for k, v in z.items():
        assert v["rest"] == pytest.approx(reverse[k]["global"])
    with pytest.raises(ValueError, match="DI_LOGITS"):
        d.split(x + y, x, y, 0.05)


def test_signed_reference_and_auc_leave_week_out_with_ties():
    t = np.repeat(np.arange(3) * d.level.WEEK, 4)
    y = np.tile([1, 2, 1, 2], 3)
    di = np.tile([-1, 1, -1, -1], 3)
    pred = np.tile([0.2, -0.1, 0.0, 0.0], 3)
    out = d.comparison(t, y, di, -pred, pred, 0.1)
    z = out["candidate"]
    assert out["opposite"] == 9 and out["continuation"] == 3
    assert z["summary"]["correct"] == 6
    assert z["vs_train_di"]["accuracy"]["delta"] == pytest.approx(-0.25)
    assert z["vs_continuation"]["delta"] == pytest.approx(0.25)
    assert z["auc_interval"]["lo"] == pytest.approx(0.875)
    assert z["auc_interval"]["hi"] == pytest.approx(0.875)
    prior = np.where(di < 0, 69242 / 135239, 66969 / 135480)
    assert out["train_di"]["brier"] == pytest.approx(((prior - (y == 1)) ** 2).mean())
    with pytest.raises(ValueError, match="DI_SIGN"):
        d.ref_gap(np.array([1, 0, -1]))


def test_single_class_and_left_out_week_without_class_are_unknown():
    t = np.arange(4) * d.level.WEEK
    x = np.arange(4.0)
    assert d.rank_interval(t, x, np.array([False, True, True, True]), 1.0) is None
    z = d.comparison(t[:2], np.array([1, 1]), np.array([1, -1]), x[:2], -x[:2], 0.0)
    assert (
        z["candidate"]["auc_interval"] is z["candidate"]["summary"]["balanced"] is None
    )
    assert d.interval(t[:1], np.array([1]), x[:1], x[:1]) is None


def test_local_zero_and_schedule_missing_never_choose_reference_rows():
    gap = np.array([0.1, 0.2, -0.3, -0.4, 0.5, 0.6, -0.7])
    t = np.array([0, 1, 2, 12, 13, 24, 25]) * 5 * d.level.MINUTE
    data = dict(
        issue=t,
        di=np.sign(gap),
        side=np.array([-1, 2, 1, 0, 1, 1, 2]),
        raw=gap,
        pred=gap,
        issued=np.ones(7, bool),
        last=np.array([0, 1, 1, 1, 0, -1, -1]),
        direct=gap,
        weighted=np.column_stack((gap, gap * 0)),
        state=np.arange(7),
    )
    z = d.evaluation(data, data["issued"], 0.0, 0.0, deep=True)
    assert z["unknown"] == z["equal"] == 1 and z["all"]["n"] == 5
    assert z["spaced"]["n"] == 1 and z["ordered"]["n"] == 2
    assert z["last"]["n"] == 4 and z["last"]["right"] == 2
    assert z["positive"]["n"] == 3 and z["negative"]["n"] == 2
    assert z["all"]["candidate"]["summary"]["accuracy"] == 0.6
    data["di"][:] = 1
    assert d.evaluation(data, data["issued"], 0.0, 0.0, deep=False)["negative"] is None


def test_calibration_is_not_up_call_rate():
    y = np.tile([1, 2], 10)
    gap = np.full(len(y), 1.0e-6)
    z = d.comparison(np.arange(20), y, np.ones_like(y), gap, gap, 0.0)["candidate"][
        "summary"
    ]
    assert z["up_calls"] == 20 and z["up_bias"] == 0.5
    assert abs(z["mean_p_up"] - 0.5) < 1.0e-6
    assert z["auc"] == 0.5
