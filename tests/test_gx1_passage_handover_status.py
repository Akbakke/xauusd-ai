"""Synthetic CURRENT observation of the paired route with retained price-fact history."""

import json
import subprocess
from pathlib import Path

import pytest

from tests.test_collect_gx1_handover_readonly import (
    _price_fact_observation_fixture,
    fixture as fixture,
)


def _passage(repo, role, stage):
    reader, path, policy, _, _ = _price_fact_observation_fixture(repo)
    current = policy["current_work"]
    node = current["direction_low_adverse_work"]
    old = current["latest_terminal"]
    target = repo.parent / stage / "TERMINAL.json"
    target.parent.mkdir()
    target.write_bytes(Path(old["path"]).read_bytes())
    binding = dict(old, path=str(target))
    policy["status"] = "FIRST_PASSAGE_" + role.upper() + "_COMPLETE_NO_ACTIVE_TRAINING"
    for layer in (current, node):
        layer.update(latest_terminal_role="paired_passage_" + role, latest_terminal=binding)
    node[stage.lower()] = policy[stage.lower()] = dict(
        terminal=binding,
        state="COMPLETE_CONSUMED",
        remaining_invocations=0,
        execution_authorized=False,
        TEST_authorized=False,
    )
    path.write_text(json.dumps(policy))
    return reader, path, policy, target


@pytest.mark.parametrize(
    ("role", "stage"),
    [
        ("extension", "M5_FIRST_PASSAGE_EXTEND_20261219_002"),
        ("diagnosis", "M5_FIRST_PASSAGE_DIAGNOSIS_20261219_001"),
        ("gradient", "M5_FIRST_PASSAGE_GRADIENT_20261219_001"),
        ("side_primary", "M5_FIRST_PASSAGE_SIDE_PRIMARY_20261219_001"),
        ("adamw", "M5_FIRST_PASSAGE_ADAMW_20261219_001"),
        ("readout", "M5_FIRST_PASSAGE_READOUT_20261219_001"),
        ("early", "M5_FIRST_PASSAGE_EARLY_20261219_001"),
        ("mwarm", "M5_FIRST_PASSAGE_MWARM_20261219_001"),
        ("mcold", "M5_FIRST_PASSAGE_MCOLD_20261219_001"),
        ("mfit", "M5_FIRST_PASSAGE_MFIT_20261219_001"),
        ("hit_time", "M5_FIRST_PASSAGE_HIT_TIME_20261219_001"),
        ("cross", "M5_FIRST_PASSAGE_CROSS_20261219_001"),
        ("rank", "M5_FIRST_PASSAGE_RANK_20261220_001"),
        ("conditional_initial", "M5_FIRST_PASSAGE_CONDITIONAL_INITIAL_20261220_001"),
        ("conditional_batches", "M5_FIRST_PASSAGE_CONDITIONAL_BATCHES_20261220_001"),
        ("interleave", "M5_FIRST_PASSAGE_INTERLEAVE_20261220_001"),
        ("m5_distance", "M5_FIRST_PASSAGE_M5_DISTANCE_20261220_001"),
        ("compact_blocks", "M5_FIRST_PASSAGE_COMPACT_BLOCKS_20261220_001"),
        ("compact_blocks", "M5_FIRST_PASSAGE_COMPACT_BLOCKS_20261220_002"),
        ("compact_m5", "M5_FIRST_PASSAGE_COMPACT_M5_20261220_001"),
        ("compact_d1", "M5_FIRST_PASSAGE_COMPACT_D1_20261220_001"),
        ("compact_timing", "M5_FIRST_PASSAGE_COMPACT_TIMING_20261220_001"),
        ("closed_signs", "M5_FIRST_PASSAGE_CLOSED_SIGNS_20261220_001"),
        ("schedule_coverage", "M5_FIRST_PASSAGE_SCHEDULE_COVERAGE_20261220_001"),
        ("monthly_side", "M5_FIRST_PASSAGE_MONTHLY_SIDE_20261220_001"),
        ("sign_offsets", "M5_FIRST_PASSAGE_SIGN_OFFSETS_20261220_001"),
        ("purged_side", "M5_FIRST_PASSAGE_PURGED_SIDE_20261220_001"),
        ("past_rank", "M5_FIRST_PASSAGE_PAST_RANK_20261220_001"),
        ("hidden_center", "M5_FIRST_PASSAGE_HIDDEN_CENTER_20261220_001"),
        ("close_agreement", "M5_FIRST_PASSAGE_CLOSE_AGREEMENT_20261220_001"),
        ("lead_coverage", "M5_FIRST_PASSAGE_LEAD_COVERAGE_20261220_001"),
        ("opposite", "M5_FIRST_PASSAGE_OPPOSITE_20261220_001"),
        ("ordered_check", "M5_FIRST_PASSAGE_ORDERED_CHECK_20261220_001"),
        ("solo_rank", "M5_FIRST_PASSAGE_SOLO_RANK_20261220_001"),
        ("path_context", "M5_FIRST_PASSAGE_PATH_CONTEXT_20261220_001"),
        ("path_history", "M5_FIRST_PASSAGE_PATH_HISTORY_20261220_001"),
        ("swing", "M5_FIRST_PASSAGE_SWING_20261220_001"),
        ("swing", "M5_FIRST_PASSAGE_SWING_20261220_002"),
        ("prehistory", "M5_FIRST_PASSAGE_PREHISTORY_20261220_001"),
        ("prefix", "M5_FIRST_PASSAGE_PREFIX_20261220_001"),
        ("prefix_initial", "M5_FIRST_PASSAGE_PREFIX_INITIAL_20261220_001"),
        ("prefix_restore", "M5_FIRST_PASSAGE_PREFIX_RESTORE_20261220_001"),
        ("prefix_forward", "M5_FIRST_PASSAGE_PREFIX_FORWARD_20261220_001"),
        ("timing_adamw", "M5_FIRST_PASSAGE_TIMING_ADAMW_20261220_001"),
        ("pair_scale", "M5_FIRST_PASSAGE_PAIR_SCALE_20261220_001"),
        ("side_anchor", "M5_FIRST_PASSAGE_SIDE_ANCHOR_20261220_002"),
        ("close_windows", "M5_FIRST_PASSAGE_CLOSE_WINDOWS_20261220_001"),
        ("close_sign", "M5_FIRST_PASSAGE_CLOSE_SIGN_20261220_001"),
        ("close_activity", "M5_FIRST_PASSAGE_CLOSE_ACTIVITY_20261220_001"),
        ("after_ten", "M5_FIRST_PASSAGE_AFTER_TEN_20261220_001"),
        ("recent", "M5_FIRST_PASSAGE_RECENT_20261220_001"),
        ("pair_rank", "M5_FIRST_PASSAGE_PAIR_RANK_20261220_001"),
        ("post_hit_initial", "M5_FIRST_PASSAGE_POST_HIT_INITIAL_20261220_001"),
        ("post_hit_score", "M5_FIRST_PASSAGE_POST_HIT_SCORE_20261220_002"),
        ("post_hit_level", "M5_FIRST_PASSAGE_POST_HIT_LEVEL_20261220_001"),
        ("post_hit_context", "M5_FIRST_PASSAGE_POST_HIT_CONTEXT_20261220_001"),
        ("post_hit_strength", "M5_FIRST_PASSAGE_POST_HIT_STRENGTH_20261221_001"),
        ("post_hit_bias", "M5_FIRST_PASSAGE_POST_HIT_BIAS_20261221_001"),
        ("post_hit_regime", "M5_FIRST_PASSAGE_POST_HIT_REGIME_20261221_001"),
        ("post_hit_di", "M5_FIRST_PASSAGE_POST_HIT_DI_20261221_001"),
        ("post_hit_di_rank", "M5_FIRST_PASSAGE_POST_HIT_DI_RANK_20261221_001"),
        ("post_hit_drscore", "M5_FIRST_PASSAGE_POST_HIT_DRSCORE_20261221_001"),
        ("post_hit_years", "M5_FIRST_PASSAGE_POST_HIT_YEARS_20261221_001"),
        ("post_hit_swap", "M5_FIRST_PASSAGE_POST_HIT_SWAP_20261221_001"),
        ("post_hit_walk", "M5_FIRST_PASSAGE_POST_HIT_WALK_20261221_001"),
        ("post_hit_recenter", "M5_FIRST_PASSAGE_POST_HIT_RECENTER_20261221_001"),
        ("post_hit_path_side", "M5_FIRST_PASSAGE_POST_HIT_PATH_SIDE_20261221_001"),
        ("post_hit_turn_side", "M5_FIRST_PASSAGE_POST_HIT_TURN_SIDE_20261221_001"),
        ("post_hit_tsscore", "M5_FIRST_PASSAGE_POST_HIT_TSSCORE_20261221_001"),
        ("post_hit_di_magnitude", "M5_FIRST_PASSAGE_POST_HIT_DI_MAGNITUDE_20261221_001"),
        ("post_hit_di_blend", "M5_FIRST_PASSAGE_POST_HIT_DI_BLEND_20261221_001"),
        ("post_hit_di_scale", "M5_FIRST_PASSAGE_POST_HIT_DI_SCALE_20261221_001"),
        ("post_hit_lead_grad", "M5_FIRST_PASSAGE_POST_HIT_LEAD_GRAD_20261221_002"),
        ("post_hit_transfer", "M5_FIRST_PASSAGE_POST_HIT_TRANSFER_20261221_001"),
        ("post_hit_shift", "M5_FIRST_PASSAGE_POST_HIT_SHIFT_20261221_001"),
        ("post_hit_decade", "M5_FIRST_PASSAGE_POST_HIT_DECADE_20261221_001"),
        ("post_hit_labels", "M5_FIRST_PASSAGE_POST_HIT_LABELS_20261221_001"),
        ("post_hit_starts", "M5_FIRST_PASSAGE_POST_HIT_STARTS_20261221_001"),
        ("post_hit_restore", "M5_FIRST_PASSAGE_POST_HIT_RESTORE_20261221_001"),
        ("post_hit_ten_initial", "M5_FIRST_PASSAGE_POST_HIT_TEN_INITIAL_20261221_001"),
        ("post_hit_ten_audit", "M5_FIRST_PASSAGE_POST_HIT_TEN_AUDIT_20261221_001"),
        ("post_hit_ten_clock", "M5_FIRST_PASSAGE_POST_HIT_TEN_CLOCK_20261221_001"),
        ("post_hit_ten_provider", "M5_FIRST_PASSAGE_POST_HIT_TEN_PROVIDER_20261221_001"),
        ("post_hit_ten_score", "M5_FIRST_PASSAGE_POST_HIT_TEN_SCORE_20261221_001"),
        ("post_hit_ten_blocks", "M5_FIRST_PASSAGE_POST_HIT_TEN_BLOCKS_20261221_001"),
        ("post_hit_ten_overlap", "M5_FIRST_PASSAGE_POST_HIT_TEN_OVERLAP_20261221_001"),
        ("post_hit_ten_moments", "M5_FIRST_PASSAGE_POST_HIT_TEN_MOMENTS_20261221_001"),
        ("post_hit_prefix", "M5_FIRST_PASSAGE_POST_HIT_PREFIX_20261221_001"),
        ("post_hit_f24_initial", "M5_FIRST_PASSAGE_POST_HIT_F24_INITIAL_20261222_001"),
        ("post_hit_f23_initial", "M5_FIRST_PASSAGE_POST_HIT_F23_INITIAL_20261222_001"),
        ("post_hit_h22_initial", "M5_FIRST_PASSAGE_POST_HIT_H22_INITIAL_20261221_001"),
        ("post_hit_prefix_initial", "M5_FIRST_PASSAGE_POST_HIT_PREFIX_INITIAL_20261221_001"),
        ("post_hit_interleave", "M5_FIRST_PASSAGE_POST_HIT_INTERLEAVE_20261222_001"),
        ("post_hit_spread_initial", "M5_FIRST_PASSAGE_POST_HIT_SPREAD_INITIAL_20261222_001"),
        ("post_hit_fresh_initial", "M5_FIRST_PASSAGE_POST_HIT_FRESH_INITIAL_20261223_001"),
        ("post_hit_h1_initial", "M5_FIRST_PASSAGE_POST_HIT_H1_INITIAL_20261223_001"),
        ("post_hit_fresh_score", "M5_FIRST_PASSAGE_POST_HIT_FRESH_SCORE_20261223_001"),
        ("post_hit_h1_score", "M5_FIRST_PASSAGE_POST_HIT_H1_SCORE_20261224_001"),
        ("post_hit_h1_t75_score", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_SCORE_20261224_002"),
        ("post_hit_h1_t75_equal_score", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_EQUAL_SCORE_20261224_001"),
        ("post_hit_h1_t75_first_score", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_FIRST_SCORE_20261225_001"),
        ("post_hit_spread_score", "M5_FIRST_PASSAGE_POST_HIT_SPREAD_SCORE_20261223_001"),
        ("post_hit_spread_variance", "M5_FIRST_PASSAGE_POST_HIT_SPREAD_VARIANCE_20261223_001"),
        ("post_hit_spread_axis", "M5_FIRST_PASSAGE_POST_HIT_SPREAD_AXIS_20261223_001"),
        ("post_hit_common_mode", "M5_FIRST_PASSAGE_POST_HIT_COMMON_MODE_20261223_001"),
        ("post_hit_past_rank", "M5_FIRST_PASSAGE_POST_HIT_PAST_RANK_20261223_001"),
        ("post_hit_dev_rank", "M5_FIRST_PASSAGE_POST_HIT_DEV_RANK_20261223_001"),
        ("post_hit_past_move", "M5_FIRST_PASSAGE_POST_HIT_PAST_MOVE_20261223_001"),
        ("post_hit_move_prior", "M5_FIRST_PASSAGE_POST_HIT_MOVE_PRIOR_20261223_001"),
        ("post_hit_move_size", "M5_FIRST_PASSAGE_POST_HIT_MOVE_SIZE_20261223_001"),
        ("post_hit_move_size", "M5_FIRST_PASSAGE_POST_HIT_MOVE_SIZE_20261223_002"),
        ("post_hit_move_rank", "M5_FIRST_PASSAGE_POST_HIT_MOVE_RANK_20261223_001"),
        ("post_hit_move_abstain", "M5_FIRST_PASSAGE_POST_HIT_MOVE_ABSTAIN_20261223_001"),
        ("post_hit_rolling_hour", "M5_FIRST_PASSAGE_POST_HIT_ROLLING_HOUR_20261223_001"),
        ("post_hit_rolling_swap", "M5_FIRST_PASSAGE_POST_HIT_ROLLING_SWAP_20261223_001"),
        ("post_hit_rolling_offset", "M5_FIRST_PASSAGE_POST_HIT_ROLLING_OFFSET_20261223_001"),
        ("post_hit_fresh_return", "M5_FIRST_PASSAGE_POST_HIT_FRESH_RETURN_20261223_001"),
        ("post_hit_fresh_alignment", "M5_FIRST_PASSAGE_POST_HIT_FRESH_ALIGNMENT_20261223_001"),
        ("post_hit_fresh_bridge", "M5_FIRST_PASSAGE_POST_HIT_FRESH_BRIDGE_20261223_001"),
        ("post_hit_fresh_scale", "M5_FIRST_PASSAGE_POST_HIT_FRESH_SCALE_20261223_001"),
        ("post_hit_fresh_prefix", "M5_FIRST_PASSAGE_POST_HIT_FRESH_PREFIX_20261223_001"),
        ("post_hit_h1_prefix", "M5_FIRST_PASSAGE_POST_HIT_H1_PREFIX_20261223_001"),
        ("post_hit_h1_t75_probe", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_PROBE_20261224_002"),
        ("post_hit_h1_t75_semivar", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_SEMIVAR_20261224_001"),
        ("post_hit_h1_t75_turns", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_TURNS_20261224_001"),
        ("post_hit_iread_sign", "M5_FIRST_PASSAGE_POST_HIT_IREAD_SIGN_20261225_001"),
        ("post_hit_irecheck", "M5_FIRST_PASSAGE_POST_HIT_IRECHECK_20261225_001"),
        ("post_hit_hit_close", "M5_FIRST_PASSAGE_POST_HIT_HIT_CLOSE_20261225_001"),
        ("post_hit_close_holm", "M5_FIRST_PASSAGE_POST_HIT_CLOSE_HOLM_20261225_001"),
        ("post_hit_score_change", "M5_FIRST_PASSAGE_POST_HIT_SCORE_CHANGE_20261225_001"),
        ("post_hit_dev_first", "M5_FIRST_PASSAGE_POST_HIT_DEV_FIRST_20261225_001"),
        ("post_hit_hit_lag", "M5_FIRST_PASSAGE_POST_HIT_HIT_LAG_20261225_001"),
        ("post_hit_h1_probe", "M5_FIRST_PASSAGE_POST_HIT_H1_PROBE_20261224_001"),
        ("post_hit_h1_neutral", "M5_FIRST_PASSAGE_POST_HIT_H1_NEUTRAL_20261224_001"),
        ("post_hit_h1_touch", "M5_FIRST_PASSAGE_POST_HIT_H1_TOUCH_20261224_001"),
        ("post_hit_h1_t75", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_20261224_001"),
        ("post_hit_h1_t75_first", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_FIRST_20261224_001"),
        ("post_hit_h1_touch_initial", "M5_FIRST_PASSAGE_POST_HIT_H1_TOUCH_INITIAL_20261224_001"),
        ("post_hit_h1_t75_initial", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_INITIAL_20261224_001"),
        ("post_hit_h1_t75_first_initial", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_FIRST_INITIAL_20261224_001"),
        ("post_hit_h1_t75_equal_initial", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_EQUAL_INITIAL_20261224_001"),
        ("post_hit_h1_t75_replay", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_REPLAY_20261224_003"),
        ("post_hit_h1_t75_equal_probe", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_EQUAL_PROBE_20261224_001"),
        ("post_hit_h1_t75_equal_paths", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_EQUAL_PATHS_20261224_001"),
        ("post_hit_active_state", "M5_FIRST_PASSAGE_POST_HIT_ACTIVE_STATE_20261223_001"),
        ("post_hit_hidden_groups", "M5_FIRST_PASSAGE_POST_HIT_HIDDEN_GROUPS_20261222_001"),
        ("post_hit_clock_lag", "M5_FIRST_PASSAGE_POST_HIT_CLOCK_LAG_20261222_001"),
        ("post_hit_clock_moments", "M5_FIRST_PASSAGE_POST_HIT_CLOCK_MOMENTS_20261222_001"),
        ("post_hit_clock_center", "M5_FIRST_PASSAGE_POST_HIT_CLOCK_CENTER_20261223_001"),
        ("post_hit_clock_project", "M5_FIRST_PASSAGE_POST_HIT_CLOCK_PROJECT_20261223_001"),
        ("post_hit_annual_head", "M5_FIRST_PASSAGE_POST_HIT_ANNUAL_HEAD_20261223_001"),
        ("post_hit_annual_limit", "M5_FIRST_PASSAGE_POST_HIT_ANNUAL_LIMIT_20261223_001"),
        ("post_hit_hour_change", "M5_FIRST_PASSAGE_POST_HIT_HOUR_CHANGE_20261223_001"),
        ("post_hit_annual_step", "M5_FIRST_PASSAGE_POST_HIT_ANNUAL_STEP_20261223_001"),
        ("post_hit_annual_signal", "M5_FIRST_PASSAGE_POST_HIT_ANNUAL_SIGNAL_20261223_001"),
        ("post_hit_clock_grad", "M5_FIRST_PASSAGE_POST_HIT_CLOCK_GRAD_20261222_002"),
        ("post_hit_prior_clock", "M5_FIRST_PASSAGE_POST_HIT_PRIOR_CLOCK_20261222_001"),
        ("post_hit_matched_clock", "M5_FIRST_PASSAGE_POST_HIT_MATCHED_CLOCK_20261222_001"),
        ("post_hit_fold_parts", "M5_FIRST_PASSAGE_POST_HIT_FOLD_PARTS_20261222_001"),
        ("post_hit_paired_holm", "M5_FIRST_PASSAGE_POST_HIT_PAIRED_HOLM_20261222_001"),
        ("post_hit_paired_pool", "M5_FIRST_PASSAGE_POST_HIT_PAIRED_POOL_20261222_001"),
        ("post_hit_paired24", "M5_FIRST_PASSAGE_POST_HIT_PAIRED24_20261222_001"),
        ("post_hit_paired23", "M5_FIRST_PASSAGE_POST_HIT_PAIRED23_20261222_001"),
        ("post_hit_f24_score", "M5_FIRST_PASSAGE_POST_HIT_F24_SCORE_20261222_001"),
        ("post_hit_f23_score", "M5_FIRST_PASSAGE_POST_HIT_F23_SCORE_20261222_001"),
        ("post_hit_paired22", "M5_FIRST_PASSAGE_POST_HIT_PAIRED22_20261222_001"),
        ("post_hit_f22_score", "M5_FIRST_PASSAGE_POST_HIT_F22_SCORE_20261221_001"),
        ("pwarm", "M5_FIRST_PASSAGE_PWARM_20261220_001"),
        ("pcold", "M5_FIRST_PASSAGE_PCOLD_20261220_001"),
        ("pepoch", "M5_FIRST_PASSAGE_PEPOCH_20261220_001"),
        ("pcontrast", "M5_FIRST_PASSAGE_PCONTRAST_20261220_001"),
        ("presid", "M5_FIRST_PASSAGE_PRESID_20261221_001"),
        ("tspilot", "M5_FIRST_PASSAGE_TSPILOT_20261221_001"),
        ("twarm", "M5_FIRST_PASSAGE_TWARM_20261221_001"),
        ("tcold", "M5_FIRST_PASSAGE_TCOLD_20261221_001"),
        ("tepoch", "M5_FIRST_PASSAGE_TEPOCH_20261221_001"),
        ("tresume", "M5_FIRST_PASSAGE_TRESUME_20261221_001"),
        ("s22w", "M5_FIRST_PASSAGE_S22W_20261223_001"),
        ("s22c", "M5_FIRST_PASSAGE_S22C_20261223_001"),
        ("s22r", "M5_FIRST_PASSAGE_S22R_20261223_001"),
        ("s23w", "M5_FIRST_PASSAGE_S23W_20261223_001"),
        ("s23c", "M5_FIRST_PASSAGE_S23C_20261223_001"),
        ("s23r", "M5_FIRST_PASSAGE_S23R_20261223_001"),
        ("s24w", "M5_FIRST_PASSAGE_S24W_20261223_001"),
        ("s24c", "M5_FIRST_PASSAGE_S24C_20261223_001"),
        ("s24r", "M5_FIRST_PASSAGE_S24R_20261223_001"),
        ("f22w", "M5_FIRST_PASSAGE_F22W_20261221_001"),
        ("f22c", "M5_FIRST_PASSAGE_F22C_20261221_001"),
        ("f22r", "M5_FIRST_PASSAGE_F22R_20261221_001"),
        ("f22pc", "M5_FIRST_PASSAGE_F22PC_20261221_001"),
        ("h22w", "M5_FIRST_PASSAGE_H22W_20261221_001"),
        ("h22c", "M5_FIRST_PASSAGE_H22C_20261221_001"),
        ("h22r", "M5_FIRST_PASSAGE_H22R_20261221_001"),
        ("f23w", "M5_FIRST_PASSAGE_F23W_20261222_001"),
        ("f23c", "M5_FIRST_PASSAGE_F23C_20261222_001"),
        ("f23r", "M5_FIRST_PASSAGE_F23R_20261222_001"),
        ("f23pc", "M5_FIRST_PASSAGE_F23PC_20261222_001"),
        ("h23w", "M5_FIRST_PASSAGE_H23W_20261222_001"),
        ("h23c", "M5_FIRST_PASSAGE_H23C_20261222_001"),
        ("h23r", "M5_FIRST_PASSAGE_H23R_20261222_001"),
        ("h23s", "M5_FIRST_PASSAGE_H23S_20261222_001"),
        ("f24w", "M5_FIRST_PASSAGE_F24W_20261222_001"),
        ("f24c", "M5_FIRST_PASSAGE_F24C_20261222_001"),
        ("f24r", "M5_FIRST_PASSAGE_F24R_20261222_001"),
        ("f24pc", "M5_FIRST_PASSAGE_F24PC_20261222_001"),
        ("h24w", "M5_FIRST_PASSAGE_H24W_20261222_001"),
        ("h24c", "M5_FIRST_PASSAGE_H24C_20261222_001"),
        ("h24r", "M5_FIRST_PASSAGE_H24R_20261222_001"),
        ("sread", "M5_FIRST_PASSAGE_SREAD_20261223_001"),
        ("sread", "M5_FIRST_PASSAGE_SREAD_20261223_002"),
        ("sread", "M5_FIRST_PASSAGE_SREAD_20261223_003"),
        ("post_hit_agreement", "M5_FIRST_PASSAGE_POST_HIT_AGREEMENT_20261223_001"),
        ("post_hit_di_close", "M5_FIRST_PASSAGE_POST_HIT_DI_CLOSE_20261223_001"),
        ("post_hit_side_prior", "M5_FIRST_PASSAGE_POST_HIT_SIDE_PRIOR_20261223_001"),
        ("difit", "M5_FIRST_PASSAGE_DIFIT_20261223_001"),
        ("mread", "M5_FIRST_PASSAGE_MREAD_20261223_001"),
        ("mread", "M5_FIRST_PASSAGE_MREAD_20261223_002"),
        ("rread", "M5_FIRST_PASSAGE_RREAD_20261223_001"),
        ("h1cal", "M5_FIRST_PASSAGE_H1CAL_20261223_001"),
        ("h1cal", "M5_FIRST_PASSAGE_H1CAL_20261223_002"),
        ("h1cal", "M5_FIRST_PASSAGE_H1CAL_20261223_003"),
        ("h1cal", "M5_FIRST_PASSAGE_H1CAL_20261223_004"),
        ("iread", "M5_FIRST_PASSAGE_IREAD_20261225_001"),
        ("rfit", "M5_FIRST_PASSAGE_RFIT_20261225_001"),
        ("rfit", "M5_FIRST_PASSAGE_RFIT_20261225_002"),
        ("rfit", "M5_FIRST_PASSAGE_RFIT_20261225_003"),
        ("post_hit_hybrid_data", "M5_FIRST_PASSAGE_POST_HIT_HYBRID_DATA_20261225_001"),
        ("post_hit_hybrid_t", "M5_FIRST_PASSAGE_POST_HIT_HYBRID_T_20261225_001"),
        ("post_hit_hybrid_check", "M5_FIRST_PASSAGE_POST_HIT_HYBRID_CHECK_20261225_001"),
        ("hyreport", "M5_FIRST_PASSAGE_HYREPORT_20261225_001"),
        ("mxinit", "M5_FIRST_PASSAGE_MXINIT_20261225_001"),
        ("mxwarm", "M5_FIRST_PASSAGE_MXWARM_20261225_001"),
        ("mxcold", "M5_FIRST_PASSAGE_MXCOLD_20261225_001"),
        ("mxend", "M5_FIRST_PASSAGE_MXEND_20261225_001"),
        ("mxpool", "M5_FIRST_PASSAGE_MXPOOL_20261225_001"),
        ("mxlong", "M5_FIRST_PASSAGE_MXLONG_20261225_001"),
        ("mxtwo", "M5_FIRST_PASSAGE_MXTWO_20261225_001"),
        ("mxmr", "M5_FIRST_PASSAGE_MXMR_20261225_001"),
        ("mxhd", "M5_FIRST_PASSAGE_MXHD_20261225_001"),
        ("mxgate", "M5_FIRST_PASSAGE_MXGATE_20261225_001"),
        ("mxbias", "M5_FIRST_PASSAGE_MXBIAS_20261225_001"),
        ("mxscore", "M5_FIRST_PASSAGE_MXSCORE_20261225_001"),
        ("fxaudit", "M5_FIRST_PASSAGE_FXAUDIT_20261225_001"),
        ("fxaudit", "M5_FIRST_PASSAGE_FXAUDIT_20261225_003"),
        ("fxinit", "M5_FIRST_PASSAGE_FXINIT_20261225_001"),
        ("fxinit", "M5_FIRST_PASSAGE_FXINIT_20261225_002"),
        ("fxwarm", "M5_FIRST_PASSAGE_FXWARM_20261225_001"),
        ("fxcold", "M5_FIRST_PASSAGE_FXCOLD_20261225_001"),
        ("fxorig", "M5_FIRST_PASSAGE_FXORIG_20261225_001"),
        ("fxcompact", "M5_FIRST_PASSAGE_FXCOMPACT_20261225_001"),
        ("fxzero", "M5_FIRST_PASSAGE_FXZERO_20261225_001"),
        ("fxpool", "M5_FIRST_PASSAGE_FXPOOL_20261225_001"),
        ("fxlong", "M5_FIRST_PASSAGE_FXLONG_20261225_001"),
        ("fxmtf", "M5_FIRST_PASSAGE_FXMTF_20261225_001"),
        ("fxmr", "M5_FIRST_PASSAGE_FXMR_20261225_001"),
        ("fxhd", "M5_FIRST_PASSAGE_FXHD_20261225_001"),
        ("fxr", "M5_FIRST_PASSAGE_FXR_20261225_001"),
        ("fxraw", "M5_FIRST_PASSAGE_FXRAW_20261225_001"),
        ("fxsplus", "M5_FIRST_PASSAGE_FXSPLUS_20261225_001"),
        ("fxzplus", "M5_FIRST_PASSAGE_FXZPLUS_20261225_001"),
        ("fxmrplus", "M5_FIRST_PASSAGE_FXMRPLUS_20261225_001"),
        ("fxhdplus", "M5_FIRST_PASSAGE_FXHDPLUS_20261225_001"),
        ("fxrplus", "M5_FIRST_PASSAGE_FXRPLUS_20261225_001"),
        ("fxmarket", "M5_FIRST_PASSAGE_FXMARKET_20261225_001"),
        ("fxprobe", "M5_FIRST_PASSAGE_FXPROBE_20261225_001"),
        ("fxprobe", "M5_FIRST_PASSAGE_FXPROBE_20261225_002"),
        ("fxscore", "M5_FIRST_PASSAGE_FXSCORE_20261225_001"),
        ("vwhole", "M5_FIRST_PASSAGE_VWHOLE_20261226_001"),
        ("vparts", "M5_FIRST_PASSAGE_VPARTS_20261226_001"),
        ("vpath", "M5_FIRST_PASSAGE_VPATH_20261226_001"),
        ("vscore", "M5_FIRST_PASSAGE_VSCORE_20261226_001"),
        ("h1read", "M5_FIRST_PASSAGE_H1READ_20261223_001"),
        ("h1read", "M5_FIRST_PASSAGE_H1READ_20261223_002"),
        ("h1read", "M5_FIRST_PASSAGE_H1READ_20261223_003"),
        ("freshw", "M5_FIRST_PASSAGE_FRESHW_20261223_001"),
        ("freshc", "M5_FIRST_PASSAGE_FRESHC_20261223_001"),
        ("h1freshw", "M5_FIRST_PASSAGE_H1FRESHW_20261223_001"),
        ("h1touchw", "M5_FIRST_PASSAGE_H1TOUCHW_20261224_001"),
        ("h1t75w", "M5_FIRST_PASSAGE_H1T75W_20261224_001"),
        ("h1t75eqw", "M5_FIRST_PASSAGE_H1T75EQW_20261224_001"),
        ("h1t75fw", "M5_FIRST_PASSAGE_H1T75FW_20261224_001"),
        ("h1freshc", "M5_FIRST_PASSAGE_H1FRESHC_20261223_001"),
        ("h1touchc", "M5_FIRST_PASSAGE_H1TOUCHC_20261224_001"),
        ("h1t75c", "M5_FIRST_PASSAGE_H1T75C_20261224_001"),
        ("h1t75eqc", "M5_FIRST_PASSAGE_H1T75EQC_20261224_001"),
        ("h1t75fc", "M5_FIRST_PASSAGE_H1T75FC_20261224_001"),
        ("fresh23r", "M5_FIRST_PASSAGE_FRESH23R_20261223_001"),
        ("fresh24r", "M5_FIRST_PASSAGE_FRESH24R_20261223_001"),
        ("h1fresh23r", "M5_FIRST_PASSAGE_H1FRESH23R_20261223_001"),
        ("h1touch23r", "M5_FIRST_PASSAGE_H1TOUCH23R_20261224_001"),
        ("h1t7523r", "M5_FIRST_PASSAGE_H1T7523R_20261224_001"),
        ("h1t75eq23r", "M5_FIRST_PASSAGE_H1T75EQ23R_20261224_001"),
        ("h1t75f23r", "M5_FIRST_PASSAGE_H1T75F23R_20261224_001"),
        ("h1fresh24r", "M5_FIRST_PASSAGE_H1FRESH24R_20261223_001"),
        ("h1touch24r", "M5_FIRST_PASSAGE_H1TOUCH24R_20261224_001"),
        ("h1t7524r", "M5_FIRST_PASSAGE_H1T7524R_20261224_001"),
        ("h1t75eq24r", "M5_FIRST_PASSAGE_H1T75EQ24R_20261224_001"),
        ("h1t75f24r", "M5_FIRST_PASSAGE_H1T75F24R_20261224_001"),
        ("diread", "M5_FIRST_PASSAGE_DIREAD_20261223_001"),
        ("oread", "M5_FIRST_PASSAGE_OREAD_20261223_001"),
        ("hread", "M5_FIRST_PASSAGE_HREAD_20261222_001"),
        ("drpilot", "M5_FIRST_PASSAGE_DRPILOT_20261221_003"),
    ],
)
def test_passage_precedes_historical_price_fact(fixture, monkeypatch, role, stage):
    reader, _, _, target = _passage(fixture, role, stage)
    monkeypatch.setattr(reader, "_current_processes", lambda _: [])
    monkeypatch.setattr(reader, "next_run_readiness", lambda _: pytest.fail("legacy fallback"))
    view = reader.handover_view(reader.current_status(fixture))
    assert "active_price_fact" not in view
    assert view["historical_price_fact"]["initial_acceptance_metadata_verified"] is True
    assert view["active_passage"]["terminal_stage"] == stage.lower()
    assert view["active_passage"]["run_authority"] is False
    assert view["next_run"]["scope"] == "native_m5_first_passage"
    assert view["next_run"]["run_authority"] is False
    assert view["next_run"]["decision"] == "BLOCKED"
    target.write_text("{}")
    with pytest.raises(ValueError, match="CURRENT_TERMINAL_HASH_MISMATCH"):
        reader.current_status(fixture)
    source_only = reader.current_status(fixture, source_only=True)
    assert source_only["active_passage"]["run_authority"] is False
    assert "next_run" not in source_only


@pytest.mark.parametrize("fault", [None, "digest", "stage", "state", "result", "training", "relaunch"])
@pytest.mark.parametrize("role,stage,digest", [
    ("h23r", "M5_FIRST_PASSAGE_H23R_20261222_001",
     "488c5279e2e5d223ff326c361f0cdca953086f615aac3a50c970619d72214274"),
    ("post_hit_h1_t75_score_guard_stop", "M5_FIRST_PASSAGE_POST_HIT_H1_T75_SCORE_20261224_001",
     "852a7d94e48ef1937e4d634080795ad83d3e02400e4297f8c02ec30526359d84"),
    ("h1touch23r_guard_stop", "M5_FIRST_PASSAGE_H1TOUCH23R_20261224_001",
     "1aeb9ca2f99dfc1267cb583bbe34e18aa4632d1ee57ebf9f22eb1ed75ab74049"),
])
def test_guard_stop_is_observation_only(fixture, fault, role, stage, digest):
    reader, _, policy, target = _passage(fixture, role, stage)
    binding = policy["current_work"]["latest_terminal"]
    stop = target.with_name("GUARD_STOP.json")
    if fault == "stage":
        stop = stop.parent.with_name(stage[:-3] + "002") / stop.name
    binding.update(path=str(stop), sha256=digest)
    if fault == "digest":
        binding["sha256"] = "a" * 64
    lane = policy[stage.lower()]
    lane.update(guard_stop=binding, state="FAILED_CONSUMED", result=None,
                training_authorized=False, research_fit_authorized=False, relaunch_allowed=False)
    if fault == "state":
        lane["state"] = "COMPLETE_CONSUMED"
    if fault == "result":
        lane["result"] = binding
    if fault == "training":
        lane["training_authorized"] = True
    if fault == "relaunch":
        lane["relaunch_allowed"] = True
    if fault is None:
        observation = reader.paired_passage_observation(policy)
        assert observation["recorded_state"] == "FAILED_CONSUMED"
        assert observation["run_authority"] is False
    else:
        with pytest.raises(ValueError, match="CURRENT_PASSAGE_(TERMINAL_SCOPE|STOP_BINDING)"):
            reader.paired_passage_observation(policy)


@pytest.mark.parametrize("fault", ["role", "mirror", "remaining", "test"])
def test_passage_refuses_unbound_history(fixture, fault):
    name = "M5_FIRST_PASSAGE_EXTEND_20261219_002"
    reader, path, policy, _ = _passage(fixture, "extension", name)
    if fault == "role":
        policy["current_work"]["latest_terminal_role"] = "paired_passage_diagnosis"
    elif fault == "mirror":
        policy[name.lower()] = {}
    elif fault == "remaining":
        policy[name.lower()]["remaining_invocations"] = False
    else:
        policy[name.lower()]["TEST_authorized"] = True
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="CURRENT_PASSAGE_TERMINAL_"):
        reader.current_status(fixture, source_only=True)


@pytest.mark.parametrize("source_only", [False, True])
def test_passage_handover_shows_operator_scope_and_review_bindings(fixture, monkeypatch, source_only):
    reader, path, policy, _ = _passage(fixture, "gradient", "M5_FIRST_PASSAGE_GRADIENT_20261219_001")
    scope = {
        "operator_request": "automatic offline",
        "scope": "TRAIN fits and reused DEV",
        "automatic_offline": {"train_on_train": True, "evaluate_reused_dev": True},
        "source_review": {"path": "inventory.json", "sha256": "a" * 64},
        "source_triage": {"path": "triage.json", "sha256": "b" * 64},
    }
    node = policy["current_work"]["direction_low_adverse_work"]
    node["paired_path_goal"] = dict(scope, evidence={"obsolete": "do not expand"})
    path.write_text(json.dumps(policy))
    monkeypatch.setattr(reader, "_current_processes", lambda _: [])
    view = reader.handover_view(reader.current_status(fixture, source_only=source_only))
    assert view["source_branch"] == "work/gx1-current"
    assert view["native_launch_authorized"] is False
    assert view["paired_path_goal"] == scope
    assert view["next_action"] == policy["next_action"]
    assert ("current_processes" in view) is not source_only
    assert view["active_passage"]["run_authority"] is False


def test_empty_handover_cannot_look_complete(fixture):
    script = Path(__file__).resolve().parents[1] / "scripts/gx1_handover.sh"
    viewer = fixture / "scripts" / script.name
    viewer.parent.mkdir()
    viewer.write_bytes(script.read_bytes())
    (fixture / "NEXT_RUN_POLICY.json").write_text("{}")
    (fixture / "CURRENT_HANDOVER.md").touch()
    result = subprocess.run(["bash", str(viewer), "--check"], text=True, capture_output=True)
    assert result.returncode == 78
    assert "CURRENT_HANDOVER.md" in result.stderr
    assert not result.stdout


def test_readout_closure_cannot_use_metric_name_as_stage(fixture):
    name = "M5_FIRST_PASSAGE_READOUT_20261219_001"
    reader, path, policy, _ = _passage(fixture, "readout", name)
    for obj in (policy, policy["current_work"]["direction_low_adverse_work"]):
        obj["side"] = obj[name.lower()]
        obj[name.lower()] = dict(state="ACTIVE", remaining_invocations=1, execution_authorized=True)
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="CURRENT_PASSAGE_TERMINAL_BINDING"):
        reader.current_status(fixture, source_only=True)
