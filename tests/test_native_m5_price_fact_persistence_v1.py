"""Causality and paired support for the raw price-side persistence reference."""

from hashlib import sha256

import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_order_scores_v1 as scores
from gx1.audit import native_m5_price_fact_persistence_v1 as persistence
from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as june
from gx1.contracts import native_m5_price_fact_targets_v1 as targets
from gx1.contracts.market_state_five_endpoint_contract_v1 import LEAD_MINUTES


LEAD_COLUMNS = [targets.PRICE_FACT_HORIZONS.index(lead) for lead in LEAD_MINUTES]
TICK = targets.TICK_NS


def test_backward_projection_uses_exact_closed_endpoints_only():
    clock = june.TRAIN_UPPER_NS + np.array([0, 1, 3, 4, 5, 6], dtype=np.int64) * TICK
    source = np.array([40, 41, 43, 44, 45, 46], dtype=np.int64)
    closes = np.array([100., 103., 102., 102., 101., np.nan])
    upper = int(clock[-1] + TICK)
    issue = clock[2:5]

    projection = persistence.project_backward_states(clock, source, closes, issue, source_upper_ns=upper)
    assert np.array_equal(projection["issue_ns"], issue)
    assert np.array_equal(projection["source_rows"], [43, 44, 45])
    assert np.array_equal(projection["issue_close_price"], [102., 102., 101.])
    # +5 and +15 use exact t-h endpoints. An interior missing candle
    # cannot erase an observed endpoint, or supply a nearby replacement.
    assert np.array_equal(projection["backward_side"], [
        [3, 2, 3, 3, 3], [1, 0, 3, 3, 3], [0, 3, 3, 3, 3],
    ])
    assert all(not array.flags.writeable for array in projection.values())

    original = projection["backward_side"][0].copy()
    closes[3:] = np.nan
    earlier = persistence.project_backward_states(clock, source, closes, issue[:1], source_upper_ns=upper)
    assert np.array_equal(earlier["backward_side"][0], original)
    with pytest.raises(ValueError, match="PERSISTENCE_EXACT_ISSUE"):
        persistence.project_backward_states(clock, source, closes, clock[1:2] + TICK, source_upper_ns=upper)
    with pytest.raises(ValueError, match="PERSISTENCE_SOURCE_CUTOFF"):
        persistence.project_backward_states(clock, source, closes, issue, source_upper_ns=int(issue[-1]))


def _batch(issue):
    delta = np.repeat(np.array([-1., -1., 0., 1., -1., np.nan])[:, None],
                      len(targets.PRICE_FACT_HORIZONS), axis=1)
    axes = {"issue_ns": issue, "source_rows": np.arange(10, 10 + len(issue), dtype=np.int64)}
    origin = np.full(len(issue), 2000.)
    truth = {**axes, "issue_close_price": origin,
             "net_change_bps": delta, "net_price_known": np.isfinite(delta)}
    projected = {**axes, "issue_close_price": origin, "backward_side": np.repeat(
        np.array([0, 0, 1, 2, 3, 3], dtype=np.int8)[:, None], len(LEAD_MINUTES), axis=1)}
    return projected, truth


def test_train_frozen_rates_keep_unknown_history_and_the_same_outcome_support():
    fit_issue = june.TRAIN_UPPER_NS - np.arange(400, 394, -1, dtype=np.int64) * TICK
    projected_train, truth_train = _batch(fit_issue)
    stats = targets._seal({
        "schema_version": targets.PRICE_FACT_SCHEMA + "_FIT_statistics",
        "fit_cutoff_ns": june.TRAIN_UPPER_NS, "rows": len(fit_issue),
        "TEST_rows": 0, "SCORE_statistics": False,
        "class_counts_down_zero_up": [[3, 1, 1]] * len(targets.PRICE_FACT_HORIZONS),
        **{key + "_sha256": sha256(truth_train[key].tobytes()).hexdigest() for key in scores.AXES},
        "prior_probability_float64": {scores.UP: [1. / 3.] * len(targets.PRICE_FACT_HORIZONS),
                                      scores.NONZERO: [5. / 7.] * len(targets.PRICE_FACT_HORIZONS)},
    })
    frozen = persistence.fit_price_persistence(projected_train, truth_train, stats)
    assert frozen["known_nonzero_counts"] == [[2, 0, 1, 1]] * len(LEAD_MINUTES)
    assert frozen["up_counts"] == [[0, 0, 1, 0]] * len(LEAD_MINUTES)
    train_close_view = persistence.project_backward_states(
        truth_train["issue_ns"], truth_train["source_rows"], truth_train["issue_close_price"],
        truth_train["issue_ns"], source_upper_ns=june.TRAIN_UPPER_NS,
    )
    from_close_view = persistence.fit_price_persistence(train_close_view, truth_train, stats)
    assert from_close_view["known_nonzero_counts"][0] == [0, 3, 0, 1]
    assert from_close_view["known_nonzero_counts"][1] == [0, 2, 0, 2]

    dev_issue = june.TRAIN_UPPER_NS + np.arange(300, 306, dtype=np.int64) * TICK
    projected_dev, truth_dev = _batch(dev_issue)
    shape = truth_dev["net_change_bps"].shape
    original = {**{key: projected_dev[key] for key in scores.AXES},
                scores.NONZERO: np.full(shape, 1.4, dtype=np.float32),
                scores.UP: np.full(shape, .2, dtype=np.float32)}
    predicted = persistence.predict_price_persistence(frozen, projected_dev, original, stats)
    assert predicted[scores.NONZERO] is original[scores.NONZERO]
    remaining = sorted(set(range(shape[1])) - set(LEAD_COLUMNS))
    assert np.array_equal(predicted[scores.UP][:, remaining], original[scores.UP][:, remaining])
    assert np.all(original[scores.UP] == np.float32(.2))

    probability = 1. / (1. + np.exp(-predicted[scores.UP][:, LEAD_COLUMNS].astype(np.float64)))
    expected = np.array([1. / 9., 1. / 9., 1. / 3., 2. / 3., 1. / 3., 1. / 3.])
    assert np.allclose(probability, expected[:, None], rtol=1e-7)
    report = scores.score_price_arm(truth_dev, stats, predicted, lead_minutes=LEAD_MINUTES)
    assert report["known"] == 25 and report["unknown"] == 5
    assert report["actual_DOWN_ZERO_UP"] == [15, 5, 5]

    with pytest.raises(ValueError):
        persistence.fit_price_persistence(projected_dev, truth_dev, stats)
    tagged = {k: v for k, v in stats.items() if k != "contract_sha256"}
    for name, value in (("TEST_rows", 1), ("SCORE_statistics", True)):
        with pytest.raises(ValueError, match="PERSISTENCE_TRAIN_STATISTICS"):
            persistence.fit_price_persistence(projected_train, truth_train, targets._seal({**tagged, name: value}))
    with pytest.raises(ValueError):
        persistence.predict_price_persistence(frozen, {**projected_dev, "source_rows": original["source_rows"] + 1},
                                              original, stats)
    broken = {**frozen, "lead_minutes": [5]}
    with pytest.raises(ValueError):
        persistence.predict_price_persistence(broken, projected_dev, original, stats)
    wrong_rate = {k: v for k, v in frozen.items() if k != "contract_sha256"}
    wrong_rate["probability_up_given_nonzero_float64"] = [[.5] * 4] * len(LEAD_MINUTES)
    with pytest.raises(ValueError):
        persistence.predict_price_persistence(targets._seal(wrong_rate), projected_dev, original, stats)
