"""Synthetic role, binding, and score checks for the frozen AUX0 readout worker."""

from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_frozen_side_readout_work_v1 as work
from tests.test_native_m5_price_fact_frozen_side_readout_v1 import _make_batch, _stats


readout = work.readout


def _headers(arrays):
    return {
        key: {"shape": list(array.shape), "dtype": array.dtype.str, "sha256": sha256(array.tobytes()).hexdigest()}
        for key, array in arrays.items()
    }


@pytest.fixture
def case(monkeypatch):
    rng = np.random.default_rng(29)
    train, train_hidden, _ = _make_batch(rng, 16, readout.june.TRAIN_UPPER_NS, 10)
    june, june_hidden, original = _make_batch(rng, 12, readout.june.UPPER_NS, 100)
    for labels, representation in ((train, train_hidden), (june, june_hidden)):
        # Guarantee each selected head sees known DOWN, UP, ZERO and UNKNOWN.
        labels["net_change_bps"][:4, readout.LEAD_COLUMNS] = [[-1.0], [1.0], [0.0], [np.nan]]
        labels["net_price_known"][:] = np.isfinite(labels["net_change_bps"])
        representation["hidden"][:2, :len(readout.LEAD_COLUMNS)] = [[-1.0], [1.0]]
    # June includes two UTC weeks without touching the maturity boundary.
    june["issue_ns"][:6] -= 7 * 24 * 60 * 60 * 1_000_000_000
    arrays = {
        "train_hidden": train_hidden, "train_truth": train,
        "june_hidden": june_hidden, "june_truth": june, "june_original": original,
    }
    refs = {key: {"path": f"/synthetic/{key}.npz", "sha256": sha256(key.encode()).hexdigest()}
            for key in arrays}
    by_path = {ref["path"]: key for key, ref in refs.items()}
    metadata = {**{key + "_headers": _headers(value) for key, value in arrays.items()},
                "fit_statistics": _stats(train)}
    visited = []

    def decode(binding, headers, keys):
        role = by_path[binding["path"]]
        assert binding == refs[role]
        assert headers == metadata[role + "_headers"]
        visited.append(role)
        return {key: arrays[role][key] for key in keys}

    def fake_fit(values, rows, _offset, up, known):
        net = train["net_change_bps"][:, readout.LEAD_COLUMNS]
        assert np.array_equal(rows, np.arange(len(net)))
        assert np.array_equal(known, train["net_price_known"][:, readout.LEAD_COLUMNS] & (net != 0))
        assert np.array_equal(up, net > 0)
        optimizer = readout.residual.optimizer
        slots = optimizer.TIMEFRAMES
        width = values.shape[1]
        coefficients = 4.0 * np.eye(width, len(slots))
        return {
            "prefix": {"rows": len(rows), "mean": [0.0] * width, "scale": [1.0] * width},
            "coefficients": coefficients.tolist(),
            "fit": {
                "converged": True, "optimizer_success": True, "optimizer_status": 0,
                "certificate_status": "COMPLETE", "coefficients_sha256": optimizer.coefficient_sha256(coefficients),
                "solver": optimizer.solver_contract(),
                "heads": {slot: {"converged": True, "gradient_certificate_passed": True,
                                 "normalized_gradient_inf_norm": 0.0} for slot in slots},
            },
        }

    monkeypatch.setattr(work, "TRAIN_ROWS", len(train["issue_ns"]))
    monkeypatch.setattr(work, "JUNE_ROWS", len(june["issue_ns"]))
    monkeypatch.setattr(work, "decode_selected", decode)
    monkeypatch.setattr(readout.residual, "_fit", fake_fit)
    fit_keys = ("train_hidden", "train_truth")
    score_keys = ("june_hidden", "june_truth", "june_original")
    fit_inputs = {key: refs[key] for key in fit_keys}
    score_inputs = {key: refs[key] for key in score_keys}
    fit_metadata = {key + "_headers": metadata[key + "_headers"] for key in fit_keys}
    score_metadata = {key + "_headers": metadata[key + "_headers"] for key in score_keys}
    for bound in (fit_metadata, score_metadata):
        bound["fit_statistics"] = metadata["fit_statistics"]
    return SimpleNamespace(arrays=arrays, refs=refs, metadata=metadata, visited=visited,
                           fit_inputs=fit_inputs, fit_metadata=fit_metadata,
                           score_inputs=score_inputs, score_metadata=score_metadata)


def test_fit_and_score_roles_stay_disjoint_across_freeze(case, monkeypatch):
    with pytest.raises(ValueError, match="EXACT_READOUT_STAGE_INPUTS"):
        work.fit({**case.fit_inputs, "june_truth": case.refs["june_truth"]}, case.fit_metadata)
    with pytest.raises(ValueError, match="EXACT_READOUT_STAGE_INPUTS"):
        work.score({**case.score_inputs, "train_truth": case.refs["train_truth"]}, case.score_metadata, {})
    assert case.visited == []

    frozen = work.fit(case.fit_inputs, case.fit_metadata)
    assert sorted(case.visited) == sorted(case.fit_inputs)
    case.visited.clear()
    damaged = {**frozen, "lead_minutes": [5]}
    mismatched = readout.targets._seal({**{key: value for key, value in frozen.items() if key != "contract_sha256"},
                                        "fit_statistics_sha256": "0" * 64})
    for invalid, message in ((damaged, "READOUT_FROZEN_TRAIN_FIT"),
                             (mismatched, "AUTHENTICATED_FIXED_READOUT_BEFORE_SCORE_PAYLOADS")):
        with pytest.raises(ValueError, match=message):
            work.score(case.score_inputs, case.score_metadata, invalid)
        assert case.visited == []
    changed = deepcopy(case.score_metadata)
    changed["june_original_headers"]["source_rows"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="MATCHED_JUNE_ORIGINAL_HEADERS"):
        work.score(case.score_inputs, changed, frozen)
    assert case.visited == []

    def forbid_fit(*_args, **_kwargs):
        pytest.fail("Frozen June score attempted to fit")

    monkeypatch.setattr(readout.residual, "_fit", forbid_fit)
    result = work.score(case.score_inputs, case.score_metadata, frozen)
    assert sorted(case.visited) == sorted(case.score_inputs)
    june = case.arrays["june_truth"]
    assert result["rows"] == len(june["issue_ns"])
    assert result["frozen_fit_sha256"] == frozen["contract_sha256"]
    assert {week: report["rows"] for week, report in result["weeks"].items()} == {
        "2026-06-22": 6, "2026-06-29": 6,
    }
    selected = june["net_price_known"][:, readout.LEAD_COLUMNS]
    arms = result["arms"]
    for arm in arms.values():
        assert list(arm["per_lead"]) == list(map(str, readout.LEAD_MINUTES))
        assert arm["known"] == int(selected.sum()) and arm["unknown"] == int(selected.size - selected.sum())
    assert arms["side_readout"]["pair_weighted_UP_AUC"] == 1.0
    assert arms["original"]["pair_weighted_UP_AUC"] == arms["full_train_prior"]["pair_weighted_UP_AUC"] == 0.5
    assert arms["side_readout"]["NLL"] < arms["original"]["NLL"]


def test_fit_rejects_self_consistent_archives_on_different_source_axes(case):
    # Keep the synthetic header valid for the changed capture itself. The
    # failure must come from joining it to the separately bound truth axis.
    capture = case.arrays["train_hidden"]
    capture["source_rows"] = capture["source_rows"] + 1
    case.metadata["train_hidden_headers"] = _headers(capture)
    case.fit_metadata["train_hidden_headers"] = case.metadata["train_hidden_headers"]
    with pytest.raises(ValueError, match="MATCHED_READOUT_AXIS_HEADERS"):
        work.fit(case.fit_inputs, case.fit_metadata)
    assert case.visited == []


def test_fit_rejects_known_placeholder_on_bound_axis(case):
    truth = case.arrays["train_truth"]
    column = readout.LEAD_COLUMNS[0]
    assert np.isnan(truth["net_change_bps"][3, column])
    truth["net_price_known"][3, column] = True
    case.metadata["train_truth_headers"] = _headers(truth)
    case.fit_metadata["train_truth_headers"] = case.metadata["train_truth_headers"]
    with pytest.raises(ValueError, match="TRUTH_KNOWN_NAN_MATURITY"):
        work.fit(case.fit_inputs, case.fit_metadata)
    assert sorted(case.visited) == sorted(case.fit_inputs)
