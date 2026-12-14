import json

import numpy as np
import pytest

from gx1.audit import native_m5_m15_turn_hazard_level_fit_v1 as fit
from tests.test_native_m5_turn_quiet_readout_score_v1 import _case


def _fixture():
    labels, ref, eta = _case()
    start = fit.oof.FIT_START_NS
    shift = start - int(labels["issue_ns"][0])
    labels["issue_ns"] += shift
    for key in ("first_event_time_ns", "risk_known_through_ns"):
        present = labels[key] >= 0
        labels[key][present] += shift
    labels["risk_known_through_ns"][0] = labels["first_event_time_ns"][0]
    labels["risk_known_through_ns"][5] = labels["issue_ns"][5]
    ref["fit_axis"] = {"fit_cutoff_ns": start, "last_target_maturity_ns": start - fit.score.prior.TICK_NS}
    return labels, ref, eta["turn_hazard"][:, fit.TF_INDEX].copy()


def test_exact_censored_event_fit_and_independent_scalar_gradients():
    labels, reference, eta = _fixture()
    result = fit.fit(labels, reference, eta)
    json.dumps(result, allow_nan=False)
    assert result["unknown_start_fitted"] is False and result["support"]["UNKNOWN"]["issue_rows"] == 1
    assert result["support"]["UNKNOWN"]["risk_bins"] == 0
    assert result["support"]["shared"]["event_rows"] == 3
    assert result["support"]["shared"]["zero_exposure_rows"] == 1
    assert result["support"]["DOWN"]["right_censored_before_last_lead_rows"] == 1
    assert result["support"]["UP"]["event_rows"] == 2
    _, _, mode, _, before, event, risk = fit._inputs(labels, reference, eta)
    up = labels["current_up"][:, fit.TF_INDEX]
    assert mode[0] and not labels["current_activity"][0, fit.TF_INDEX]
    masks = {"shared": mode, "UP": mode & up, "DOWN": mode & ~up}
    for arm, residual in (("native", eta), ("own_state", np.zeros_like(eta))):
        assert set(result["shifts"][arm]) == {"shared", "UP", "DOWN"}
        for name, known in masks.items():
            take = known & (risk > 0)
            shift = result["shifts"][arm][name]
            proof = result["fit"][arm][name]
            assert proof["status"] == "CERTIFIED" and proof["converged"]
            assert proof["calibrated_NLL_sum"] + proof["penalty"] <= proof["raw_NLL_sum"]

            def objective(value):
                nll, _ = fit.score.loss.turn_loss_gradient(residual[take] + value, before[take], event[take])
                return nll.sum() + 0.5 * value * value

            delta = 1e-5
            assert abs((objective(shift + delta) - objective(shift - delta)) / (2.0 * delta)) < 1e-7

    eta[~mode | (risk == 0)] = 1000.0
    assert fit.fit(labels, reference, eta)["shifts"] == result["shifts"]


def _drop_down_event(labels):
    labels["first_event_observed"][6] = False
    labels["first_event_time_ns"][6] = -1
    labels["first_event_source_rows"][6] = -1
    labels["first_event_id"][6] = b""


def test_zero_and_one_class_risk_neutralize_only_the_unsupported_scope():
    labels, reference, eta = _fixture()
    _drop_down_event(labels)
    one_class = fit.fit(labels, reference, eta)
    for arm in fit.ARMS:
        assert one_class["shifts"][arm]["DOWN"] == 0.0
        assert one_class["fit"][arm]["DOWN"]["status"] == "UNSUPPORTED_ONE_CLASS"
        assert one_class["fit"][arm]["UP"]["converged"]
    down = labels["issue_direction_known"][:, fit.TF_INDEX] & ~labels["current_up"][:, fit.TF_INDEX]
    labels["risk_known_through_ns"][down] = labels["issue_ns"][down, None]
    empty = fit.fit(labels, reference, eta)
    assert empty["support"]["DOWN"]["risk_rows"] == 0
    assert empty["support"]["DOWN"]["zero_exposure_rows"] == int(down.sum())
    for arm in fit.ARMS:
        witness = empty["fit"][arm]["DOWN"]
        assert empty["shifts"][arm]["DOWN"] == 0.0
        assert witness["status"] == "UNSUPPORTED_NO_EXPOSURE" and witness["raw_NLL_sum"] is None
        assert witness["converged"] is False


def test_oof_maturity_and_unknown_support_fail_closed():
    labels, reference, eta = _fixture()
    labels["issue_ns"][-1] = fit.oof.FIT_END_EXCLUSIVE_NS
    with pytest.raises(ValueError, match="EXACT_MATURE_2025_OOF_AXIS"):
        fit.fit(labels, reference, eta)
    labels, reference, eta = _fixture()
    labels["risk_known_through_ns"][4] = labels["issue_ns"][4]
    with pytest.raises(ValueError, match="EXACT_COMPACT_RISK_AND_EVENT"):
        fit.fit(labels, reference, eta)
