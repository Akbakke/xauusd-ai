import numpy as np
import pandas as pd
import pytest

from gx1.audit import native_m5_early_train_whole_provider_state_v1 as state
from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask


H1 = state.TIMEFRAMES.index("H1")
CLOSURE = state.native.fully_future_state_contract()["source_closure_contract"]


def _ns(value):
    return int(np.datetime64(value, "ns").astype(np.int64))


def _tape(fold):
    start = np.arange(_ns("2020-12-01"), min(_ns("2021-01-05"), fold - state.native.TICK_NS),
                      state.native.TICK_NS, dtype=np.int64)
    keep = ~scheduled_weekly_closure_mask(pd.to_datetime(start, utc=True))
    start = start[keep & (start != _ns("2020-12-31T23:25"))]
    ohlc = np.tile(np.array([100.0, 101.0, 99.0, 100.0]), (start.size, 1))
    ups = (start >= _ns("2020-12-31T23:00")) & (start < _ns("2021-01-01"))
    quiet = (start >= _ns("2021-01-01")) & (start < _ns("2021-01-01T01:00"))
    ohlc[ups, 3] = 101.0
    ohlc[quiet] = 100.0
    tape = state.native.build_native_m5_targets(
        start, ohlc, source_ref={"path": "/synthetic/manifest.json", "sha256": "a" * 64}, cutoff_ns=fold,
    )
    # Independent fixture adapter; source authentication belongs to the DATA caller.
    provider = {}
    for tf in state.PROVIDER_TIMEFRAMES:
        bar = tape.bars_by_timeframe[tf]
        provider[tf] = {"target_start_ns": bar.bar_start_ns.copy(), "validity_ns": bar.available_ns.copy(),
                        "hlc": bar.ohlc[:, [1, 2, 3]].copy()}
    issue = np.array([_ns("2020-12-31T22:55"), _ns("2020-12-31T23:55")], np.int64)
    source = tape.source_row[np.searchsorted(tape.issue_ns, issue)]
    return tape, issue, source, provider


def _project(tape, issue, source, provider):
    return state.project(tape, issue, source, provider, fold_upper_ns=tape.cutoff_ns, source_closure_contract=CLOSURE)


@pytest.fixture(scope="module")
def panels():
    return _tape(state.TRAIN_UPPER_NS)


def test_exact_provider_enables_certified_h1_and_keeps_first_2021_quiet(panels):
    tape, issue, source, provider = panels
    arrays, report = _project(*panels)
    assert tuple(arrays) == state.ARRAY_KEYS and len(arrays) == 19
    assert all(not value.flags.writeable for value in arrays.values())
    np.testing.assert_array_equal(arrays["state__target_start_ns"][:, H1],
                                  [_ns("2020-12-31T23:00"), _ns("2021-01-01")])
    np.testing.assert_array_equal(arrays["state__provider_hlc_observed"][:, H1], [True, True])
    np.testing.assert_array_equal(arrays["state__state_window_complete"][:, H1], [False, True])
    np.testing.assert_array_equal(arrays["state__side_known"][:, H1], [True, False])
    np.testing.assert_array_equal(arrays["state__side_up"][:, H1], [True, False])
    np.testing.assert_array_equal(arrays["state__activity"][:, H1], [True, False])
    assert arrays["state__activity_known"][:, H1].all()
    assert not arrays["state__provider_hlc_observed"][:, 0].any()
    assert arrays["state__state_hlc_observed"][:, 0].all()
    assert arrays["target_mask"][0, H1, 0] and not arrays["target_mask"][0, H1, 1:].any()
    assert arrays["target_available_ns"][0, H1, 0] == issue[0] + 60 * 60_000_000_000
    assert np.isnan(arrays["target_atr"][~arrays["target_mask"]]).all()
    assert np.all(arrays["target_available_ns"][~arrays["target_mask"]] == -1)
    assert report["state_support"]["H1"]["distinct_cross_year_mature_targets"] == 1
    assert report["state_support"]["H1"]["QUIET"] == report["state_support"]["H1"]["UP"] == 1
    assert report["projection_contract"]["schema_version"] == state.SCHEMA
    assert report["projection_contract"]["contract_sha256"] != state.joint.JOINT_STATE_SHA


def test_rejects_absent_native_h1_or_equal_clock_with_different_hlc(panels):
    tape, issue, source, provider = panels
    original_h1 = provider["H1"]
    selected = original_h1["target_start_ns"] == _ns("2020-12-31T23:00")
    missing = {**provider, "H1": {key: value[~selected] for key, value in original_h1.items()}}
    with pytest.raises(ValueError, match="EXACT_NATIVE_PROVIDER_CLOCK:H1"):
        _project(tape, issue, source, missing)
    moved = original_h1["hlc"].copy()
    moved[selected, 0] += 0.25
    mismatched = {**provider, "H1": {**original_h1, "hlc": moved}}
    with pytest.raises(ValueError, match="EXACT_PROVIDER_MID_HLC:H1"):
        _project(tape, issue, source, mismatched)


def test_h1_closing_at_cutoff_cannot_supply_a_label(monkeypatch):
    fold = _ns("2021-01-01T01:00")
    monkeypatch.setattr(state, "TRAIN_UPPER_NS", fold)
    arrays, _ = _project(*_tape(fold))
    for key in ("target_present", "mature", "activity_known", "side_known", "provider_hlc_observed"):
        assert not arrays["state__" + key][1, H1]
    assert not arrays["target_mask"][1, -1, :].any()


def test_rejects_wrong_source_axis_before_projecting(panels):
    tape, issue, source, provider = panels
    with pytest.raises(ValueError, match="EXACT_NATIVE_ISSUE_SOURCE_JOIN"):
        _project(tape, issue, source + 1, provider)

def test_archived_close_disagreement_keeps_exact_range_and_masks_side(panels):
    tape, issue, source, provider = panels
    provider_h1 = provider["H1"]
    clock = _ns("2020-12-31T23:00")
    at = np.searchsorted(provider_h1["target_start_ns"], clock)
    changed = provider_h1["hlc"].copy()
    changed[at, 2] = 100.25
    inputs = {**provider, "H1": {**provider_h1, "hlc": changed}}
    evidence = {"H1": {"close_pairs": {str(clock): [101.0, 100.25]}}}
    arrays, report = state.project(tape, issue, source, inputs, fold_upper_ns=tape.cutoff_ns,
                                   source_closure_contract=CLOSURE, archived_differences=evidence)
    assert arrays["state__target_start_ns"][0, H1] == clock
    assert arrays["state__activity_known"][0, H1] and arrays["state__activity"][0, H1]
    assert not arrays["state__state_hlc_observed"][0, H1]
    assert not arrays["state__side_known"][0, H1]
    assert report["provider_clock_and_close_checks"]["H1"]["archived_close_difference_starts"] == [clock]
