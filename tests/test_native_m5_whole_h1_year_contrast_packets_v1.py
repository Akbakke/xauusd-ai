import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from gx1.audit import native_m5_whole_h1_year_contrast_packets_v1 as work


def test_cold_selection_never_dispatches_earlier_archives(monkeypatch):
    inputs = {key: {"path": "/synthetic/" + key} for key in work.ARCHIVE_ROLES}
    prepared = {"inputs": inputs, "initial_identity": {"factory_state_sha256": "a" * 64}}
    opened = []

    def segment(provided, verified, group, selected):
        assert provided == inputs and verified is prepared and group == "original"
        opened.extend(work.ORIGINAL_ROLES)
        assert selected == ("original_first_B96",)
        return {selected[0]: {"features": {}}}, {selected[0]: {"features": {}}}, work.ORIGINAL_ROLES

    monkeypatch.setattr(work, "_load_segment", segment)
    packet, proof = work.load(inputs, prepared, selected=("original_first_B96",))
    assert list(packet) == ["original_first_B96"]
    assert opened == proof["archive_roles"] == list(work.ORIGINAL_ROLES)
    with pytest.raises(ValueError, match="EXACT_INPUTS_AND_PACKET_SELECTION"):
        work.load(inputs, prepared, selected=("arbitrary",))
    with pytest.raises(ValueError, match="EXACT_INPUTS_AND_PACKET_SELECTION"):
        work.load({**inputs, "train_truth": {"path": "/other"}}, prepared, selected=("original_first_B96",))
    assert opened == list(work.ORIGINAL_ROLES)


def test_early_packet_keeps_price_zero_unknown_and_certified_h1_separate():
    tick = work.price.TICK_NS
    issue = np.array([tick, 2 * tick], dtype=np.int64)
    source = np.array([20, 21], dtype=np.int64)
    prices = {"issue_ns": issue, "source_rows": source, "issue_close_price": np.full(2, 100.0),
              "net_change_bps": np.full((2, 288), np.nan), "net_price_known": np.zeros((2, 288), dtype=np.bool_)}
    prices["net_change_bps"][0, 0] = 0.0
    prices["net_price_known"][0, 0] = True
    state = {key: np.zeros((2, 5), dtype=np.bool_) for key in work.support.joint.JOINT_STATE_KEYS}
    h1 = work.support.H1
    state["issue_ns"] = issue
    state["target_start_ns"] = np.full((2, 5), -1, dtype=np.int64)
    state["validity_ns"] = np.full((2, 5), -1, dtype=np.int64)
    state["target_start_ns"][:, h1] = 12 * tick
    state["validity_ns"][:, h1] = 24 * tick
    for key in ("target_present", "mature", "provider_hlc_observed", "state_hlc_observed", "activity_known", "activity"):
        state[key][:, h1] = True
    state["side_known"][0, h1] = state["side_up"][0, h1] = True
    states = {"state__" + key: value for key, value in state.items()}
    digest = work.visits._digest
    visit = {"rows": 2, "source_offset_start": 0, "source_offset_stop_exclusive": 2,
             "issue_ns_sha256": digest(issue), "source_rows_sha256": digest(source),
             "price_known_points": 1, "observed_denominator": 2, "h1_known": 1, "h1_UP": 1, "h1_DOWN": 0,
             "price_known_sha256": digest(prices["net_price_known"]),
             "h1_known_sha256": digest(state["side_known"][:, h1]), "h1_up_sha256": digest(state["side_up"][:, h1])}
    result = work._target_packet(prices, states, visit)
    assert result["h1_known"].tolist() == [True, False]
    assert result["price_truth"]["net_change_bps"][0, 0] == 0
    assert np.isnan(result["price_truth"]["net_change_bps"][1, 0])
    with pytest.raises(ValueError, match="EXACT_NATIVE_VISIT_TARGET_SUPPORT"):
        work._target_packet(prices, states, {**visit, "observed_denominator": 3})
    ctx = {**result, "rows": 2}
    visit["segment_batch"] = 0
    assert np.array_equal(work.validate_visit(ctx, visit), np.arange(2, dtype=np.int64))
    # The count alone cannot detect a known-cell substitution within the price packet.
    result["price_truth"]["net_price_known"][0, :2] = [False, True]
    with pytest.raises(ValueError, match="EXACT_NATIVE_VISIT_TARGET_SUPPORT"):
        work.validate_visit(ctx, visit)
    state["provider_hlc_observed"][0, h1] = False
    with pytest.raises(ValueError, match="EARLIER_WHOLE_H1_CERTIFIED_SIDE"):
        work._target_packet(prices, states, visit)


def test_scientific_repeated_prefix_keeps_same_original_context_and_signed_visit_bytes(monkeypatch):
    inputs = {key: {"path": "/synthetic/" + key} for key in work.ARCHIVE_ROLES}
    raw = b'{"census":{"prefix_visits":1477,"suffix_visits":3694,"primary_score_support":{"rows":354550}}}'
    prepared = {"inputs": inputs, "visit_bytes": raw, "census": {"untrusted": True}}
    monkeypatch.setattr(work, "VISITS", {"path": "/synthetic/visits.json", "sha256": hashlib.sha256(raw).hexdigest()})
    control = work.ARMS[1]
    fake_ctx = {"provider": SimpleNamespace(source_axes_sha256="b" * 64)}
    visits = [{"global_visit": 0}, {"global_visit": 1}]
    opened = []

    def context(provided, verified, *, early):
        assert provided == inputs and verified is prepared and early is False
        opened.append(early)
        return fake_ctx

    def signed_order(census, arm):
        assert census["prefix_visits"] == 1477 and arm == control
        return visits

    monkeypatch.setattr(work, "_scientific_context", context)
    monkeypatch.setattr(work, "_planned_visits", signed_order)
    prefix, original, order, proof = work.load_scientific(inputs, prepared, arm=control)
    assert prefix is original is fake_ctx and opened == [False]
    assert order == visits and proof["visit_bytes"] == raw
    assert proof["archive_roles"] == list(work.ORIGINAL_ROLES)
    with pytest.raises(ValueError, match="EXACT_VISITS_BYTES"):
        work.load_scientific(inputs, {**prepared, "visit_bytes": raw + b"\n"}, arm=control)
    assert opened == [False]
