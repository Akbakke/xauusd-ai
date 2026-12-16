"""Synthetic paired June scores with separate price and market-activity masks."""

from types import SimpleNamespace

import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_centered_up_june_scores_v1 as work
from gx1.audit import native_m5_price_fact_order_scores_v1 as price
from gx1.audit import native_m5_turn_quiet_score_v1 as quiet
from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as june
from gx1.contracts.native_m5_price_fact_targets_v1 import TICK_NS
from tests.test_native_m5_price_fact_objective_v1 import price_truth_case


@pytest.fixture
def case(monkeypatch):
    rows = 8
    width = len(work.PRICE_LEADS)
    monkeypatch.setattr(work, "ROWS", rows)
    start = np.array(["2026-06-01", "2026-06-08"], dtype="datetime64[ns]").astype(np.int64)
    issue = (start[:, None] + np.arange(1, 5, dtype=np.int64) * TICK_NS).ravel()
    truth = price_truth_case(issue)
    net = np.full((rows, width), np.nan)
    selected = list(work.LEAD_COLUMNS)
    net[:, selected] = np.tile([-2., 3., 0., np.nan], 2)[:, None]
    net[0, 1] = 0.
    truth.update(net_change_bps=net, net_price_known=np.isfinite(net))

    activity_shape = (rows, len(quiet.TIMEFRAMES), len(quiet.HORIZONS))
    active = np.zeros(activity_shape, dtype=np.bool_)
    known_activity = np.zeros(activity_shape, dtype=np.bool_)
    for index, timeframe in enumerate(quiet.TIMEFRAMES):
        lead = quiet.HORIZONS.index(quiet.NATIVE_LEADS[timeframe])
        known_activity[:3, index, lead] = True
        active[1:3, index, lead] = True
    active[:3, -1, -1] = True
    known_activity[5, 0, 1] = True
    active[5, 0, 1] = True
    truth.update(state_activity=active, state_activity_known=known_activity)

    axes = {key: truth[key].copy() for key in price.AXES}
    up = np.zeros((rows, width), dtype=np.float32)
    up[:, selected] = np.array([1., 2., 8., -8., -2., -1., -6., 6.], dtype=np.float32)[:, None]
    centered = {**axes, price.UP: up, price.NONZERO: np.zeros_like(up),
                work.ACTIVITY: np.where(active, 2., -2.).astype(np.float32)}
    sci005 = {**{key: value.copy() for key, value in axes.items()}, price.UP: -up,
              price.NONZERO: np.zeros_like(up), work.ACTIVITY: np.zeros(activity_shape, dtype=np.float32)}
    centered[price.NONZERO][0, 1] = -3.
    sci005[price.NONZERO][0, 1] = 3.

    price_prior = {"fit_cutoff_ns": june.TRAIN_UPPER_NS, "mean_bps_float64": [0.] * width,
                   "prior_probability_float64": {price.UP: [.5] * width, price.NONZERO: [.75] * width}}
    activity_prior = {"fit_cutoff_ns": june.TRAIN_UPPER_NS,
                      "prior_probability_float64": {work.ACTIVITY: np.full(activity_shape[1:], .75)}}
    persisted = np.zeros((rows, len(selected)), dtype=np.float32)
    return SimpleNamespace(candidate=centered, sci005=sci005, truth=truth,
                           fit_statistics=price_prior, direction_fit_statistics=activity_prior,
                           persistence_up_logit=persisted)


def test_conditional_rank_counts_pairs_inside_each_utc_week_and_lead(case):
    for group in (case.candidate, case.sci005, case.truth):
        for array in group.values():
            array.flags.writeable = False
    case.persistence_up_logit.flags.writeable = False
    outcome = work.score(**vars(case))
    side = outcome["conditional_side"]
    assert outcome["rows"] == 8 and outcome["fit_calls"] == outcome["optimizer_updates"] == 0
    assert outcome["test_data_used"] is False and outcome["lead_minutes"] == [5, 15, 60, 240, 1440]
    assert set(side["weeks"]) == {"2026-06-01", "2026-06-08"}
    assert side["pooled"]["support"] == {"DOWN": 10, "EXACT_ZERO": 10, "UP": 10,
                                        "UNKNOWN": 10, "comparable_pairs": 20}
    arms = side["pooled"]["arms"]
    assert {name: part["AUC"] for name, part in arms.items()} == {
        "centered_up": .75, "sci005": .25, "train_prior": .5, "persistence": .5,
    }
    assert arms["persistence"]["NLL"] == pytest.approx(np.log(2.))
    assert arms["persistence"]["Brier"] == .25
    assert side["within_week_AUC"]["comparable_pairs"] == 10
    assert side["within_week_AUC"]["arms"] == {"centered_up": 1., "sci005": 0., "train_prior": .5, "persistence": .5}
    assert side["within_week_AUC"]["per_lead"]["1440"]["comparable_pairs"] == 2

    ranks = outcome["price_ternary"]
    native = ranks["native288"]
    assert native["centered_up"]["known"] == 31 and native["centered_up"]["unknown"] == 8 * 288 - 31
    assert native["centered_up"]["actual_DOWN_ZERO_UP"] == [10, 11, 10]
    assert native["centered_up"]["NLL"] < native["sci005"]["NLL"]
    replay = ranks["five_lead_reference_replay"]
    assert replay["sci005"]["known"] == replay["persistence_same_sci005_nonzero"]["known"] == 30
    assert replay["persistence_same_sci005_nonzero"]["pair_weighted_UP_AUC"] == .5


def test_quiet_uses_its_own_activity_support_and_d1_auc_is_undefined(case):
    result = work.score(**vars(case))["QUIET"]
    m5 = result["M5"]
    assert m5["native"]["support"] == {"known": 3, "UNKNOWN": 5, "QUIET": 1, "ACTIVE": 2}
    assert m5["pooled288"]["support"] == {"known": 4, "UNKNOWN": 8 * 288 - 4, "QUIET": 1, "ACTIVE": 3}
    assert m5["native"]["arms"]["centered_up"]["AUC"] == 1.
    assert m5["native"]["arms"]["centered_up"]["QUIET_recall"] == 1.
    assert m5["native"]["arms"]["sci005"]["AUC"] == .5
    assert "persistence" not in m5["native"]["arms"]
    assert result["D1"]["native"]["support"] == {"known": 3, "UNKNOWN": 5, "QUIET": 0, "ACTIVE": 3}
    for arm in result["D1"]["native"]["arms"].values():
        assert arm["AUC"] is arm["QUIET_recall"] is None
        assert arm["NLL"] is not None


@pytest.mark.parametrize("fault", ["axes", "clock", "forecast_dtype", "activity_maturity"])
def test_incompatible_june_inputs_are_rejected(case, fault):
    if fault == "axes":
        case.candidate["source_rows"] += 1
        message = "MATCHED_FORECAST_AXES"
    elif fault == "clock":
        case.truth["issue_ns"][0] = june.LOWER_NS - TICK_NS
        message = "JUNE_CUTOFF"
    elif fault == "forecast_dtype":
        case.persistence_up_logit = case.persistence_up_logit.astype(np.float64)
        message = "PERSISTENCE_HEADER"
    else:
        case.truth["issue_ns"][-1] = june.UPPER_NS - TICK_NS
        case.truth["state_activity_known"][-1, 0, 0] = True
        message = "QUIET_MATURITY_AND_SUPPORT"
    with pytest.raises(ValueError, match=message):
        work.score(**vars(case))
