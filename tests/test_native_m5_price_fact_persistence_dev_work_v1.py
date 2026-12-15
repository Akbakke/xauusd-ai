"""Synthetic cutoff, role and exact-reference checks for June persistence DEV."""

from copy import deepcopy
from hashlib import sha256
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gx1.audit import native_m5_price_fact_order_scores_v1 as scores
from gx1.audit import native_m5_price_fact_persistence_dev_work_v1 as work
from gx1.audit import native_m5_price_fact_persistence_v1 as persistence
from gx1.contracts import market_state_native_m5_targets_v1 as native
from gx1.contracts import native_m5_price_fact_targets_v1 as facts
from gx1.contracts.xau_tape_provenance_v1 import canonical_json_sha256
from tests.test_native_m5_price_fact_frozen_side_readout_work_v1 import _headers
from tests.test_native_m5_price_fact_persistence_work_v1 import MANIFEST, _metadata, _synthetic_truth


TICK = facts.TICK_NS
LOWER = int(np.datetime64("2026-06-01", "ns").astype(np.int64))
UPPER = int(np.datetime64("2026-07-01", "ns").astype(np.int64))
FIRST_SOURCE_ROW = 10


def _readout_reference(truth, original, stats):
    def arms(labels, values):
        reported = scores.score_price_arm(labels, stats, values, lead_minutes=persistence.LEAD_MINUTES)
        prior = scores.score_price_arm(labels, stats, lead_minutes=persistence.LEAD_MINUTES)
        prior_side = np.array(stats["prior_probability_float64"][scores.UP])[list(persistence.LEAD_COLUMNS)]
        up_logits = values[scores.UP].copy()
        up_logits[:, persistence.LEAD_COLUMNS] = np.log(prior_side) - np.log1p(-prior_side)
        matched_prior = scores.score_price_arm(labels, stats, {**values, scores.UP: up_logits},
                                                lead_minutes=persistence.LEAD_MINUTES)
        return {"original": reported, "side_readout": deepcopy(reported),
                "same_nonzero_train_side_prior": matched_prior, "full_train_prior": prior}

    weeks = {}
    for name, take in (("2026-06-01", slice(0, 2)), ("2026-06-29", slice(2, None))):
        labels = {key: value[take] for key, value in truth.items()}
        values = {key: value[take] for key, value in original.items()}
        weeks[name] = {"rows": len(labels["issue_ns"]), "arms": arms(labels, values)}
    return {"frozen_fit_sha256": "d" * 64, "lead_minutes": list(persistence.LEAD_MINUTES),
            "rows": len(truth["issue_ns"]), "arms": arms(truth, original), "weeks": weeks}


@pytest.fixture
def case(monkeypatch, tmp_path):
    train = _synthetic_truth()
    train_meta = _metadata(train)
    stats = train_meta["price_fact_fit_statistics"]
    frozen_train = persistence.fit_price_persistence(persistence.project_backward_states(
        train["issue_ns"], train["source_rows"], train["issue_close_price"], train["issue_ns"],
        source_upper_ns=stats["fit_cutoff_ns"],
    ), train, stats)

    starts = np.array([
        "2026-01-02T00:00", "2026-05-31T00:00", "2026-05-31T20:00", "2026-05-31T23:45",
        "2026-05-31T23:55", "2026-06-01T00:00", "2026-06-01T00:05", "2026-06-01T00:15",
        "2026-06-01T00:20", "2026-06-29T00:15", "2026-06-29T00:20", "2026-06-30T23:50",
        "2026-06-30T23:55",
    ], dtype="datetime64[ns]").astype(np.int64)
    # The final raw candle closes exactly at the exclusive cutoff. Its NaN
    # must never be converted into a native price observation.
    close = np.array([101., 102., 100., 99., 101., 100., 105., 97., 97., 106., 104., 102., np.nan])
    clock = starts + TICK
    select = np.array([5, 7, 9, 11])
    raw_rows = np.arange(FIRST_SOURCE_ROW, FIRST_SOURCE_ROW + len(starts), dtype=np.int64)
    ohlc = np.column_stack((close, close, close, close))
    tape = native.NativeM5Targets(clock[:-1], raw_rows[:-1], ohlc[:-1], np.r_[False, np.diff(clock[:-1]) != TICK],
                                  MappingProxyType({}), MappingProxyType(MANIFEST), UPPER)
    truth = facts.project_price_fact_targets(tape, clock[select], fold_upper_ns=UPPER)
    shape = truth["net_change_bps"].shape
    original = {**{key: truth[key] for key in scores.AXES}, scores.NONZERO: np.full(shape, 1.4, np.float32),
                scores.UP: np.zeros(shape, np.float32)}

    path = tmp_path / "part-000.parquet"
    table = pa.table({"time": pa.array(starts, type=pa.timestamp("ns", tz="UTC")), "close": pa.array(close)})
    pq.write_table(table, path, row_group_size=4)
    raw_sha = sha256(path.read_bytes()).hexdigest()
    native_close = {"path": str(path), "sha256": raw_sha}
    original_ref = {"path": "/synthetic/JUNE_ORIGINAL.npz", "sha256": "3" * 64}
    truth_ref = {"path": "/synthetic/JUNE_TRUTH.npz", "sha256": "4" * 64}
    inputs = {"native_close": native_close, "june_original": original_ref, "june_truth": truth_ref}
    manifest = train_meta["native_manifest"]
    manifest["row_count"] = FIRST_SOURCE_ROW + len(starts)
    manifest["year_rows"]["year=2026"] = len(starts)
    manifest["year_sha256"]["year=2026"] = raw_sha
    manifest.pop("manifest_payload_sha256")
    manifest["manifest_payload_sha256"] = canonical_json_sha256(manifest)
    metadata = {"native_manifest_ref": MANIFEST, "native_manifest": manifest, "fit_statistics": stats,
                "frozen_persistence": frozen_train, "original_headers": _headers(original),
                "truth_headers": facts.price_fact_array_headers(truth),
                "reference_readout": _readout_reference(truth, original, stats)}
    visited = []

    def decode(binding, headers, keys):
        if binding == original_ref:
            visited.append("june_original")
            assert headers == metadata["original_headers"]
            return {key: original[key] for key in keys}
        assert binding == truth_ref
        visited.append("june_truth")
        assert headers == metadata["truth_headers"]
        return {key: truth[key] for key in keys}

    for key, value in {"JUNE_ROWS": len(select), "JUNE_LOWER_NS": LOWER, "JUNE_UPPER_NS": UPPER,
                       "NATIVE_YEAR": 2026, "NATIVE_ROWS": len(starts), "NATIVE_SOURCE_ROW_START": FIRST_SOURCE_ROW,
                       "MANIFEST_SHA": MANIFEST["sha256"], "MANIFEST_PATH": MANIFEST["path"],
                       "NATIVE_PATH": str(path), "decode_selected": decode}.items():
        monkeypatch.setattr(work, key, value)
    predict_inputs = {key: inputs[key] for key in ("native_close", "june_original")}
    score_inputs = {"june_truth": truth_ref}
    return SimpleNamespace(inputs=inputs, predict_inputs=predict_inputs, score_inputs=score_inputs,
                           metadata=metadata, visited=visited, clock=clock, close=close, select=select, truth=truth)


def test_label_free_prediction_uses_exact_lags_and_excludes_the_cutoff_close(case, monkeypatch):
    work.prepare(case.inputs, case.metadata)
    assert case.visited == []
    real_read = work._read_native_close

    def observe(binding, prepared):
        result = real_read(binding, prepared)
        clock, source, closes, proof = result
        np.testing.assert_array_equal(clock, case.clock[:-1])
        np.testing.assert_array_equal(closes, case.close[:-1])
        np.testing.assert_array_equal(source, np.arange(FIRST_SOURCE_ROW, FIRST_SOURCE_ROW + len(closes)))
        assert proof["eligible_close_rows"] == len(case.clock) - 1
        assert proof["excluded_at_cutoff_rows"] == 1
        return result

    monkeypatch.setattr(work, "_read_native_close", observe)
    projected, original, forecast, _ = work.predict(case.predict_inputs, case.metadata)
    assert case.visited == ["june_original"]
    np.testing.assert_array_equal(projected["issue_ns"], case.clock[case.select])
    np.testing.assert_array_equal(projected["source_rows"], case.select + FIRST_SOURCE_ROW)
    np.testing.assert_array_equal(projected["backward_side"][0], [
        persistence.DOWN, persistence.UP, persistence.UNKNOWN, persistence.EXACT_ZERO, persistence.DOWN,
    ])
    assert forecast[scores.NONZERO] is original[scores.NONZERO]

    def unexpected_source(*_args, **_kwargs):
        pytest.fail("The score phase reopened the native price source")

    monkeypatch.setattr(work, "_read_native_close", unexpected_source)
    arm, weeks = work.score(case.score_inputs, case.metadata, projected, original, forecast)
    assert case.visited == ["june_original", "june_truth"]
    assert arm["known"] == 4 and arm["unknown"] == 16
    assert arm["actual_DOWN_ZERO_UP"] == [2, 1, 1]
    assert {week: report["rows"] for week, report in weeks.items()} == {"2026-06-01": 2, "2026-06-29": 2}


def test_prediction_and_score_roles_reject_extra_archives_before_open(case, monkeypatch):
    def unexpected_open(*_args, **_kwargs):
        pytest.fail("A cross-role input caused a payload to open")

    monkeypatch.setattr(work, "_read_native_close", unexpected_open)
    monkeypatch.setattr(work, "decode_selected", unexpected_open)
    with pytest.raises(ValueError, match="PERSISTENCE_DEV_FORECAST_INPUTS"):
        work.predict(case.inputs, case.metadata)
    with pytest.raises(ValueError, match="PERSISTENCE_DEV_SCORE_INPUTS"):
        work.score({**case.score_inputs, "june_original": case.predict_inputs["june_original"]},
                   case.metadata, {}, {}, {})
    with pytest.raises(ValueError, match="PERSISTENCE_DEV_NPZ_ROLE"):
        work.score({"june_truth": case.predict_inputs["native_close"]}, case.metadata, {}, {}, {})
    with pytest.raises(ValueError, match="PERSISTENCE_DEV_EXACT_BINARY_ROLES"):
        work.prepare({**case.inputs, "june_truth": case.predict_inputs["june_original"]}, case.metadata)


@pytest.mark.parametrize("field", ["known", "NLL", "weekly_Brier"])
def test_score_requires_original_outcome_support_and_metric_parity(case, field):
    projected, original, prediction, _ = work.predict(case.predict_inputs, case.metadata)
    changed = deepcopy(case.metadata)
    reference = changed["reference_readout"]
    if field == "weekly_Brier":
        reference["weeks"]["2026-06-01"]["arms"]["original"]["Brier"] += 0.01
    else:
        reference["arms"]["original"][field] += 1 if field == "known" else 0.01
    message = ("PERSISTENCE_DEV_ARCHIVED_ORIGINAL_WEEK" if field == "weekly_Brier"
               else "PERSISTENCE_DEV_ARCHIVED_ORIGINAL_SCORE")
    with pytest.raises(ValueError, match=message):
        work.score(case.score_inputs, changed, projected, original, prediction)
    assert case.visited == ["june_original", "june_truth"]


def test_binary_guard_narrows_an_enabled_payload_gate_by_phase(monkeypatch):
    from gx1.audit import native_m5_price_fact_frozen_eval_v1 as binary_owner

    native_path = "/synthetic/PRICE_SOURCE.parquet"
    original_path = "/synthetic/ORIGINAL_LOGITS.npz"
    truth_path = "/synthetic/JUNE_OUTCOMES.npz"
    plan = {"inputs": {
        "native_close": {"path": native_path}, "june_original": {"path": original_path},
        "june_truth": {"path": truth_path},
    }, "output_root": "/synthetic/witness", "output_names": []}
    hooks = []
    with monkeypatch.context() as patch:
        patch.setattr(binary_owner.sys, "addaudithook", hooks.append)
        state = binary_owner._price_fact_dev_payload_guard(plan)
    (audit,) = hooks
    state.update(enabled=True, active_inputs={native_path, original_path})
    with pytest.raises(PermissionError, match="PRICE_FACT_DEV_UNBOUND_OR_WRITE_PAYLOAD"):
        audit("open", (truth_path, "rb", 0))
    audit("open", (native_path, "rb", 0))
    audit("open", (original_path, "rb", 0))
    state["active_inputs"] = {truth_path}
    with pytest.raises(PermissionError, match="PRICE_FACT_DEV_UNBOUND_OR_WRITE_PAYLOAD"):
        audit("open", (original_path, "rb", 0))
    audit("open", (truth_path, "rb", 0))
    assert state["physical_payload_opens"] == {native_path: 1, original_path: 1, truth_path: 1}
    assert state["denied_attempts"] == 2
