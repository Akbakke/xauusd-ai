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
    state["provider_hlc_observed"][0, h1] = False
    with pytest.raises(ValueError, match="EARLIER_WHOLE_H1_CERTIFIED_SIDE"):
        work._target_packet(prices, states, visit)
