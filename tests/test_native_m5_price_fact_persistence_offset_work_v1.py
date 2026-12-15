"""Synthetic isolation of the causal persistence offset in the frozen AUX0 readout."""

from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logit

from gx1.audit import native_m5_price_fact_frozen_side_readout_v1 as readout
from gx1.audit import native_m5_price_fact_order_scores_v1 as scores
from gx1.audit import native_m5_price_fact_persistence_offset_work_v1 as work
from gx1.audit import native_m5_price_fact_persistence_v1 as persistence
from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as june
from gx1.contracts import native_m5_price_fact_targets_v1 as facts
from tests.test_native_m5_price_fact_frozen_side_readout_v1 import _make_batch, _stats


COLUMNS = list(persistence.LEAD_COLUMNS)
OFF_LEAD = np.ones(len(facts.PRICE_FACT_HORIZONS), dtype=np.bool_)
OFF_LEAD[COLUMNS] = False


def _seal(value, **changes):
    return facts._seal({**{key: item for key, item in value.items() if key != "contract_sha256"}, **changes})


def _trailing(truth, upper):
    return persistence.project_backward_states(
        truth["issue_ns"], truth["source_rows"], truth["issue_close_price"], truth["issue_ns"],
        source_upper_ns=upper,
    )


@pytest.fixture
def case():
    rng = np.random.default_rng(67)
    train, train_hidden, _ = _make_batch(rng, 16, june.TRAIN_UPPER_NS, 100)
    dev, dev_hidden, original = _make_batch(rng, 8, june.UPPER_NS, 1_000)
    for truth in (train, dev):
        # A trailing UP is predictive in the fixture. ZERO and UNKNOWN remain
        # separate states and never enter the known nonzero outcome mask.
        n = len(truth["issue_ns"])
        truth["issue_close_price"][:] = np.resize([100., 101., 101., 100.], n)
        truth["net_change_bps"][:, COLUMNS] = np.resize([-1., 1., 0., np.nan], n)[:, None]
        truth["net_price_known"][:] = np.isfinite(truth["net_change_bps"])
    norm = _stats(train)
    net, known = train["net_change_bps"], train["net_price_known"]
    counts = np.column_stack([(known & mask).sum(axis=0) for mask in (net < 0, net == 0, net > 0)])
    stats = _seal(norm, TEST_rows=0, SCORE_statistics=False, class_counts_down_zero_up=counts.tolist())
    train_projection = _trailing(train, june.TRAIN_UPPER_NS)
    dev_projection = _trailing(dev, june.UPPER_NS)
    frozen = persistence.fit_price_persistence(train_projection, train, stats)
    original[scores.NONZERO][0, 0] = np.float32(-0.0)
    original[scores.UP][0, 1] = np.float32(-0.0)
    return SimpleNamespace(train=train, train_hidden=train_hidden, train_projection=train_projection,
                           stats=stats, frozen=frozen, dev=dev, dev_hidden=dev_hidden,
                           dev_projection=dev_projection, original=original)


def _spy_solver(monkeypatch):
    calls = []

    def solver(values, rows, offset, up, known):
        calls.append(tuple(array.copy() for array in (values, rows, offset, up, known)))
        width = values.shape[1]
        optimizer = readout.residual.optimizer
        order = optimizer.TIMEFRAMES
        coefficients = np.zeros((width, len(order)), dtype=np.float64)
        return {
            "prefix": {"rows": len(rows), "mean": [0.0] * width, "scale": [1.0] * width},
            "coefficients": coefficients.tolist(),
            "fit": {"converged": True, "optimizer_success": True, "optimizer_status": 0,
                    "certificate_status": "COMPLETE", "coefficients_sha256": optimizer.coefficient_sha256(coefficients),
                    "solver": optimizer.solver_contract(),
                    "heads": {slot: {"converged": True, "gradient_certificate_passed": True,
                                     "normalized_gradient_inf_norm": 0.0} for slot in order}},
        }

    monkeypatch.setattr(readout.residual, "_fit", solver)
    return calls


def _fit(case):
    return work.fit(case.train_hidden, case.train, case.stats, case.frozen, case.train_projection)


def _forecast(case):
    prediction = persistence.predict_price_persistence(case.frozen, case.dev_projection, case.original, case.stats)
    selected = np.ascontiguousarray(prediction[scores.UP][:, COLUMNS])
    proof = {"native_rows": 201, "eligible_close_rows": 200, "excluded_at_cutoff_rows": 1,
             "native_source_row_start": 900, "native_source_row_stop_exclusive": 1_100,
             "native_close_sha256": "a" * 64, "source_upper_ns": june.UPPER_NS}
    return {"lead_minutes": list(persistence.LEAD_MINUTES), "TRAIN_persistence_sha256": case.frozen["contract_sha256"],
            "axis_proof": proof, "up_logit_sha256": sha256(selected.tobytes()).hexdigest(),
            "up_logit_float32": selected.tolist(), "june_outcome_rows_read": 0}


def test_same_train_solver_has_only_the_offset_changed(case, monkeypatch):
    calls = _spy_solver(monkeypatch)
    original = readout.fit_side(case.train_hidden, case.train, case.stats)
    fitted = _fit(case)
    assert len(calls) == 2
    for index in (0, 1, 3, 4):
        np.testing.assert_array_equal(calls[0][index], calls[1][index])
    assert fitted["fit"]["prefix"] == original["fit"]["prefix"]

    before, after = (call[2] for call in calls)
    states = case.train_projection["backward_side"]
    probability = np.asarray(case.frozen["probability_up_given_nonzero_float64"])
    desired = probability[np.arange(len(COLUMNS)), states]
    np.testing.assert_allclose(after, logit(desired), rtol=0, atol=1e-14)
    unknown = states == persistence.UNKNOWN
    assert unknown.any() and np.any(after[~unknown] != before[~unknown])
    np.testing.assert_array_equal(after[unknown], before[unknown])
    assert fitted["TRAIN_offset_logit_sha256"] == sha256(after.tobytes()).hexdigest()


def test_predict_uses_published_offsets_without_labels_fit_or_output_changes(case, monkeypatch):
    _spy_solver(monkeypatch)
    fitted = _fit(case)
    forecast = _forecast(case)
    original_bits = case.original[scores.UP].view(np.uint32).copy()

    def forbidden(*_args, **_kwargs):
        pytest.fail("Frozen prediction attempted to open data or fit")

    monkeypatch.setattr(readout.residual, "_fit", forbidden)
    monkeypatch.setattr(np, "load", forbidden)
    output = work.predict(fitted, case.dev_hidden, case.original, case.stats, case.frozen, forecast)
    np.testing.assert_array_equal(case.original[scores.UP].view(np.uint32), original_bits)
    np.testing.assert_array_equal(output[scores.UP][:, OFF_LEAD].view(np.uint32), original_bits[:, OFF_LEAD])
    np.testing.assert_array_equal(output[scores.NONZERO].view(np.uint32), case.original[scores.NONZERO].view(np.uint32))
    selected = np.asarray(forecast["up_logit_float32"], dtype=np.float32)
    np.testing.assert_array_equal(output[scores.UP][:, COLUMNS], selected)
    prior = logit(case.frozen["prior_probability_float64"]).astype(np.float32)
    unknown = case.dev_projection["backward_side"] == persistence.UNKNOWN
    np.testing.assert_array_equal(selected[unknown], np.broadcast_to(prior, selected.shape)[unknown])


@pytest.mark.parametrize("fault", ["train_axis", "state_support"])
def test_fit_rejects_replaced_train_binding_before_solver(case, monkeypatch, fault):
    calls = _spy_solver(monkeypatch)
    captured, truth, projected = case.train_hidden, case.train, case.train_projection
    if fault == "train_axis":
        shifted = truth["source_rows"] + 1
        captured, truth, projected = ({**value, "source_rows": shifted} for value in (captured, truth, projected))
        message = "PERSISTENCE_OFFSET_EXACT_TRAIN_AXES"
    else:
        wrong_state = projected["backward_side"].copy()
        wrong_state[0, 0] = persistence.UP
        projected = {**projected, "backward_side": wrong_state}
        message = "PERSISTENCE_OFFSET_MATCHED_TRAIN_SUPPORT"
    with pytest.raises(ValueError, match=message):
        work.fit(captured, truth, case.stats, case.frozen, projected)
    assert calls == []


@pytest.mark.parametrize("fault", ["frozen_train_axis", "forecast_values", "forecast_axis", "truth_read"])
def test_frozen_references_cannot_be_tampered(case, monkeypatch, fault):
    _spy_solver(monkeypatch)
    fitted = _fit(case)
    forecast = deepcopy(_forecast(case))
    if fault == "frozen_train_axis":
        fitted = _seal(fitted, source_rows_sha256="0" * 64)
    elif fault == "forecast_values":
        forecast["up_logit_float32"][0][0] += 0.01
    elif fault == "forecast_axis":
        forecast["axis_proof"]["native_source_row_stop_exclusive"] += 1
    else:
        forecast["june_outcome_rows_read"] = 1
    expected = {"frozen_train_axis": "PERSISTENCE_OFFSET_FIT_IDENTITY",
                "forecast_values": "PERSISTENCE_OFFSET_FORECAST_BITS",
                "forecast_axis": "PERSISTENCE_OFFSET_NATIVE_FORECAST_PROOF",
                "truth_read": "PERSISTENCE_OFFSET_PRETRUTH_FORECAST_IDENTITY"}
    with pytest.raises(ValueError, match=expected[fault]):
        work.predict(fitted, case.dev_hidden, case.original, case.stats, case.frozen, forecast)
