import json

import numpy as np
import pytest
from scipy.special import expit

from gx1.audit import native_m5_m15_quiet_offset_fit_v1 as offset


def _fixture():
    score = offset.score
    rows = 7
    labels = {key: np.zeros(score.targets._direction_path_shape(key, rows), score.targets.DIRECTION_PATH_ARRAY_DTYPES[key])
              for key in offset.SCORE_KEYS}
    labels["issue_ns"] = offset.FIT_START_NS + score.prior.TICK_NS * np.arange(rows, dtype=np.int64)
    labels["source_rows"] = np.arange(10, 10 + rows, dtype=np.int64)
    labels["endpoint_source_rows"][:] = labels["source_rows"][:, None] + np.arange(1, len(offset.HORIZONS) + 1)
    labels["current_activity_known"][:] = True
    labels["current_activity"][:6] = True
    labels["current_direction_known"][:5] = True
    labels["current_up"][:3] = True
    labels["state_activity_known"][:] = True
    labels["state_activity"][1::2] = True
    labels["state_activity"][:, :, 1] = True
    labels["state_activity_known"][:, :, 2] = False
    labels["state_activity"][:, :, 2:4] = False
    shape = (len(score.TIMEFRAMES), len(score.prior.STATE_AXIS), len(offset.HORIZONS))
    states = 0.2 * np.arange(shape[1])[None, :, None]
    baseline = np.broadcast_to(states - 0.3, shape).copy()
    ref = {"fit_axis": {"fit_cutoff_ns": offset.FIT_START_NS, "last_target_maturity_ns": offset.FIT_START_NS - 1},
           "timeframes": score.TIMEFRAMES, "horizons_minutes": offset.HORIZONS, "state_axis": score.prior.STATE_AXIS,
           "quiet": {"by_state": {"logit": baseline}}}
    eta = np.array([0.3, 1.5, 0.0, 0.5, 2.1, 3.0, -2.0])
    return labels, ref, eta


def test_both_frozen_arms_use_same_known_quiet_and_independent_sum_loss_root():
    labels, ref, eta = _fixture()
    result = offset.fit(labels, ref, eta)
    json.dumps(result, allow_nan=False)
    assert result["horizons_minutes"] == list(range(5, 1441, 5))
    assert result["l2_lambda_on_sum_nll"] == 1.0
    assert result["support"]["known"][0] == 7 and result["support"]["positive"][0] == 4
    j, lead = offset.TF_INDEX, 0
    # Two rows without a confirmed direction still have known QUIET activity.
    assert (~labels["current_direction_known"][:, j] & labels["state_activity_known"][:, j, lead]).sum() == 2
    y = ~labels["state_activity"][:, j, lead]
    states = offset.score.prior.own_state(labels, j)
    z = ref["quiet"]["by_state"]["logit"][j, states, lead]
    for arm, baseline in (("native", z + eta), ("own_state", z)):
        b = result["offsets"][arm][lead]
        witness = result["fit"][arm][lead]
        assert witness["supported"] and witness["converged"]
        assert abs(float(expit(baseline + b).sum() - y.sum() + b)) <= witness["gradient_tolerance"]
        assert witness["calibrated_NLL_sum"] + witness["penalty"] <= witness["raw_NLL_sum"]
        np.testing.assert_allclose(np.diff(baseline + b), np.diff(baseline), atol=1e-14)
    assert result["offsets"]["native"][lead] != result["offsets"]["own_state"][lead]


def test_absent_or_single_class_leads_never_claim_convergence():
    labels, ref, eta = _fixture()
    result = offset.fit(labels, ref, eta)
    for arm in offset.ARMS:
        assert result["offsets"][arm][1:4] == [0.0, 0.0, 0.0]
        reports = result["fit"][arm][1:4]
        assert [x["status"] for x in reports] == [
            "UNSUPPORTED_ONE_CLASS", "UNSUPPORTED_NO_KNOWN", "UNSUPPORTED_ONE_CLASS",
        ]
        assert not any(x["supported"] or x["converged"] for x in reports)
        assert all(x["gradient_abs_sum"] is None and x["iterations"] == 0 for x in reports)
        assert reports[1]["raw_NLL_sum"] is None
        assert reports[0]["raw_NLL_sum"] == reports[0]["calibrated_NLL_sum"]


def test_maturity_mask_and_reference_guards():
    labels, ref, eta = _fixture()
    labels["issue_ns"][-1] = offset.FIT_END_EXCLUSIVE_NS
    with pytest.raises(ValueError, match="EXACT_MATURE_2025_OOF_AXIS"):
        offset.fit(labels, ref, eta)
    labels, ref, eta = _fixture()
    ref["fit_axis"]["fit_cutoff_ns"] += 1
    with pytest.raises(ValueError, match="EXACT_FROZEN_REFERENCE"):
        offset.fit(labels, ref, eta)
    labels, ref, eta = _fixture()
    labels["endpoint_source_rows"][0, 0] = -1
    with pytest.raises(ValueError, match="EXACT_ACTIVITY_MASK"):
        offset.fit(labels, ref, eta)
