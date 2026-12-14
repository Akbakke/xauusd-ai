import copy
import json

import numpy as np
import pytest
from scipy.special import expit

from gx1.audit import native_m5_m15_quiet_slope_fit_v1 as slope


def _fixture():
    level, score = slope.level, slope.level.score
    rows = 9
    truth = {key: np.zeros(score.targets._direction_path_shape(key, rows), score.targets.DIRECTION_PATH_ARRAY_DTYPES[key])
             for key in level.SCORE_KEYS}
    truth["issue_ns"] = level.FIT_START_NS + score.prior.TICK_NS * np.arange(rows, dtype=np.int64)
    truth["source_rows"] = np.arange(10, 10 + rows, dtype=np.int64)
    truth["endpoint_source_rows"][:] = truth["source_rows"][:, None] + np.arange(1, len(level.HORIZONS) + 1)
    truth["current_activity_known"][:] = True
    truth["current_activity"][:] = True
    truth["current_direction_known"][:] = True
    truth["current_up"][:4] = True
    truth["state_activity_known"][:] = True
    truth["state_activity"][4:] = True
    truth["state_activity_known"][0, :, 0] = False
    truth["state_activity"][:, :, 1] = True
    truth["state_activity_known"][:, :, 2] = False
    truth["state_activity"][:, :, 2] = False
    shape = (len(score.TIMEFRAMES), len(score.prior.STATE_AXIS), len(level.HORIZONS))
    values = np.zeros(shape)
    values[:, score.prior.STATE_AXIS.index("UP")] = 0.5
    values[:, score.prior.STATE_AXIS.index("DOWN")] = -0.6
    ref = {"fit_axis": {"fit_cutoff_ns": level.FIT_START_NS, "last_target_maturity_ns": level.FIT_START_NS - 1},
           "timeframes": score.TIMEFRAMES, "horizons_minutes": level.HORIZONS, "state_axis": score.prior.STATE_AXIS,
           "quiet": {"by_state": {"logit": values}}}
    eta = np.array([0.6, 0.3, 0.2, 0.4, -0.2, -0.5, -0.1, -0.3, -0.2])
    return truth, ref, eta, level.fit(truth, ref, eta)


def test_shared_positive_slopes_use_frozen_offsets_and_immutable_lead_anchors():
    truth, ref, eta, previous = _fixture()
    preserved = copy.deepcopy(previous)
    result = slope.fit(truth, ref, eta, previous)
    assert previous == preserved and result["offsets"] == preserved["offsets"]
    assert result["support"] == preserved["support"]
    anchor = np.log(np.asarray(previous["support"]["positive"], dtype=np.float64) + 1.0) - np.log(
        np.asarray(previous["support"]["negative"], dtype=np.float64) + 1.0
    )
    np.testing.assert_array_equal(result["anchors"], anchor)
    assert anchor[0] != anchor[1] and anchor[2] == 0.0
    json.dumps(result, allow_nan=False)

    _, codes, table = slope.level._inputs(truth, ref, eta)
    known = truth["state_activity_known"][:, slope.level.TF_INDEX]
    y = ~truth["state_activity"][:, slope.level.TF_INDEX]
    for arm, tilt in (("native", eta[:, None]), ("own_state", 0.0)):
        b = np.asarray(preserved["offsets"][arm])
        base = table[codes] + tilt + b
        s = result["slopes"][arm]
        d = base - anchor[None, :]
        logits = s * d + anchor[None, :]
        root = float(np.sum(d[known] * (expit(logits[known]) - y[known])) + (s - 1.0))
        witness = result["fit"][arm]
        assert s > 1.0 and witness["converged"]
        assert abs(root) <= witness["gradient_tolerance"]
        assert witness["calibrated_NLL_sum"] + witness["penalty"] <= witness["offset_only_NLL_sum"]
    assert result["slopes"]["native"] != result["slopes"]["own_state"]


def test_positive_boundary_is_rejected_and_identity_has_exact_root():
    with pytest.raises(ValueError, match="NO_CERTIFIED_POSITIVE_INTERIOR_OPTIMUM"):
        slope._fit_slope(np.full(4, 2.0), np.zeros(4))
    s, witness = slope._fit_slope(np.zeros(4), np.zeros(4))
    assert s == 1.0 and witness["gradient_abs_sum"] == 0.0
    assert witness["calibrated_NLL_sum"] == witness["offset_only_NLL_sum"]


def test_history_maturity_and_immutable_support_are_fail_closed():
    truth, ref, eta, previous = _fixture()
    bad = copy.deepcopy(previous)
    bad["support"]["positive"][0] += 1
    bad["support"]["negative"][0] -= 1
    with pytest.raises(ValueError, match="FROZEN_SUPPORT_REPLAY:5"):
        slope.fit(truth, ref, eta, bad)
    bad = copy.deepcopy(previous)
    bad["offsets"]["native"][2] = 1.0
    with pytest.raises(ValueError, match="EXACT_FROZEN_OFFSET_VECTORS"):
        slope.fit(truth, ref, eta, bad)
    truth["issue_ns"][-1] = slope.level.FIT_END_EXCLUSIVE_NS
    with pytest.raises(ValueError, match="EXACT_MATURE_2025_OOF_AXIS"):
        slope.fit(truth, ref, eta, previous)
