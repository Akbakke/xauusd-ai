"""Native M5 and higher bar directions from consecutive observed opens/closes."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from gx1.features.technical_indicators_v1 import EMA50_200_ATR_PERIOD, wilder_atr

from gx1.features.htf_features import (
    MULTI_TF_RESAMPLE_ORIGIN_CONTRACT, MULTI_TF_RESAMPLE_ORIGIN_OFFSET,
    MULTI_TF_SHIFT, MULTI_TF_TIMEFRAMES,
    _resample_ohlc_for_model_native_scalars, multi_tf_resample,
)

TIMEFRAMES = tuple(MULTI_TF_TIMEFRAMES)
TICK_NS = 300_000_000_000


def _need(condition, reason):
    if not bool(condition):
        raise ValueError('NATIVE_M5_TARGET_' + reason)


def contract():
    value = {
        'schema_version': 'gx1_market_state_native_m5_bar_directions_v2',
        'role': 'bar_direction_targets_no_training_or_trading_authority',
        'timeframes': list(TIMEFRAMES), 'source_bar_seconds': 300,
        'source_columns': ['open', 'high', 'low', 'close'],
        'issue': 'native_M5_bar_start_plus_300_seconds',
        'cutoff': 'exclusive_source_M5_close_and_native_TF_bar_availability',
        'tf_resample_origin': dict(MULTI_TF_RESAMPLE_ORIGIN_CONTRACT),
        'tf_duration_ns': {tf: int(MULTI_TF_SHIFT[tf].value) for tf in TIMEFRAMES},
        'observed_TF_bar': 'canonical_nonempty_native_M5_aggregate_available_at_label_plus_TF_duration',
        'open_sign': 'sign(current_observed_TF_open_minus_previous_observed_TF_open)',
        'close_sign': 'sign(current_observed_TF_close_minus_previous_observed_TF_close)',
        'sign_values': [-1, 0, 1],
        'equality': 'known_zero_when_previous_observed_TF_bar_exists',
        'mixed_open_close': 'two_separate_known_signs',
        'observed_previous': 'all_observed_TF_bars_except_first_source_prefix_bar',
        'previous_unknown_storage': 'NaN_previous_prices_and_zero_signs_with_false_mask',
        'source_gap': 'reported_observed_M5_interruption_or_missing_TF_bins_comparisons_remain_known',
        'partial_TF_bins': 'observed_M5_count_reported_first_open_last_close_no_missing_values_inferred',
        'future_target': 'next_observed_TF_bar_with_available_ns_strictly_after_M5_issue',
        'target_maturity': 'next_actual_TF_available_ns_strictly_before_fold_upper',
        'open_availability': 'first_actual_M5_member_close_of_observed_TF_bar',
        'open_known_at_issue': 'target_open_available_ns_le_M5_issue_may_precede_target_close',
        'forecast_interpretation': 'close_sign_predictive_score_separate_from_already_observed_open_sign',
        'gathered_metadata': 'future_time_index_eligibility_and_labels_are_target_only_never_features',
        'future_eligibility': 'target_present_and_mature_and_observed_previous',
        'immature_target_storage': 'target_row_minus_one_zero_signs_and_false_observed_previous',
    }
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {**value, 'contract_sha256': hashlib.sha256(raw).hexdigest()}


def noise_margin_contract(margin_atr):
    """Explicit net-change neutral zone; neither a path nor whole-market FLAT label."""
    _need(type(margin_atr) in (int, float) and np.isfinite(margin_atr) and margin_atr > 0,
          'NOISE_MARGIN_ATR')
    value = {
        'schema_version': 'gx1_native_m5_bar_net_change_noise_margin_v1',
        'raw_target_contract_sha256': contract()['contract_sha256'],
        'margin_atr': float(margin_atr), 'timeframes': list(TIMEFRAMES),
        'delta': 'current_observed_TF_open_or_close_minus_previous_observed_same_price',
        'atr_owner': 'gx1.features.technical_indicators_v1.wilder_atr',
        'atr_period': EMA50_200_ATR_PERIOD, 'atr_source': 'entire_stored_observed_TF_bar_prefix',
        'atr_asof': 'last_TF_available_ns_le_issue_ns_never_target_or_future_ATR',
        'margin_price': 'explicit_margin_atr_times_issue_asof_ATR14',
        'neutral_net_change': 'abs(delta)_strictly_less_than_margin_price_or_exact_zero',
        'boundary': 'abs(delta)_equal_to_margin_price_keeps_nonzero_delta_sign',
        'unknown_ATR': 'nonzero_delta_unknown_exact_zero_with_known_endpoints_known',
        'known': 'raw_eligible_endpoints_and_exact_zero_or_finite_nonnegative_margin',
        'open_eligible': 'noise_open_known_and_not_raw_open_known_at_issue',
        'close_eligible': 'noise_close_known',
        'gaps': 'raw_source_gap_facts_and_observed_previous_comparisons_retained',
        'meaning': 'neutral_zone_for_net_price_change_not_quiet_path_or_whole_market_FLAT',
        'usage': 'producer_only_once_per_whole_cohort_then_persist_before_model_batches',
        'metadata_as_model_input': False,
    }
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {**value, 'contract_sha256': hashlib.sha256(raw).hexdigest()}


def noise_margin_dataset_contract(margin_atr):
    """Bind training labels separately from unchanged observed bar facts."""
    margin = noise_margin_contract(margin_atr)
    value = {
        'schema_version': 'gx1_native_m5_bar_noise_margin_dataset_v1',
        'raw_target_contract_sha256': contract()['contract_sha256'],
        'noise_margin_contract': margin,
        'timeframes': list(TIMEFRAMES), 'class_order': [-1, 0, 1],
        'class_names': ['DOWN', 'NEUTRAL_NET', 'UP'],
        'tasks': {
            task: {'sign': 'noise_' + task + '_sign',
                   'known': 'noise_' + task + '_known',
                   'eligible': 'noise_' + task + '_eligible'}
            for task in ('open', 'close')},
        'required_array_fields': [
            'issue_ns', 'target_row', 'validity_ns', 'target_present',
            'observed_previous', 'mature', 'eligible', 'open_known_at_issue',
            'open_sign', 'close_sign', 'm5_count', 'source_gap',
            'noise_margin_price', 'noise_atr14_asof',
            'noise_atr_asof_row', 'noise_atr_asof_available_ns',
            'noise_open_delta', 'noise_close_delta',
            'noise_open_sign', 'noise_close_sign',
            'noise_open_known', 'noise_close_known',
            'noise_open_eligible', 'noise_close_eligible'],
        'required_projection_metadata_fields': ['noise_margin_contract'],
        'raw_fact_fields_preserved': True,
        'future_maturity': 'target_present_and_observed_previous_and_validity_ns_strictly_before_fold_upper_ns',
        'known_open': 'open_known_at_issue_is_observed_context_never_predictive_credit',
        'projection': 'immutable_whole_cohort_once_before_model_batches',
        'target_arrays_and_metadata_as_model_input': False,
        'path_or_range_flat_semantics_changed': False,
    }
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {**value, 'contract_sha256': hashlib.sha256(raw).hexdigest()}


def require_noise_margin_dataset_contract(value):
    """Require the exact owner-declared fields, masks, semantics and identity."""
    _need(type(value) is dict and type(value.get('noise_margin_contract')) is dict,
          'NOISE_DATASET_CONTRACT')
    expected = noise_margin_dataset_contract(value['noise_margin_contract'].get('margin_atr'))
    raw = json.dumps({key: part for key, part in value.items() if key != 'contract_sha256'},
                     sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    _need(value == expected and hashlib.sha256(raw).hexdigest() == expected['contract_sha256'],
          'NOISE_DATASET_CONTRACT')
    return expected



def fully_future_bar_contract():
    """Opt-in reference for an entirely unstarted native TF bar, not a FLAT rule."""
    value = {
        'schema_version': 'gx1_native_m5_fully_future_bar_reference_v1',
        'raw_target_contract_sha256': contract()['contract_sha256'],
        'timeframes': list(TIMEFRAMES),
        'tf_duration_ns': {tf: int(MULTI_TF_SHIFT[tf].value) for tf in TIMEFRAMES},
        'tf_origin_ns': {tf: int(MULTI_TF_RESAMPLE_ORIGIN_OFFSET[tf].value) for tf in TIMEFRAMES},
        'selection': 'first_observed_TF_bar_with_nominal_start_ns_ge_issue_ns',
        'empty_bins': 'never_invented_or_filled',
        'maturity': 'selected_available_ns_strictly_before_fold_upper_ns',
        'immature': 'time_metadata_only_no_price_sign_or_coverage_labels',
        'raw_comparisons': 'unchanged_previous_observed_TF_open_and_close',
        'complete': 'all_nominal_M5_member_starts_present_exactly_once',
        'source_gap': 'raw_gap_reported_separately_not_used_as_completeness_mask',
        'atr_owner': 'gx1.features.technical_indicators_v1.wilder_atr',
        'atr_period': EMA50_200_ATR_PERIOD,
        'atr_asof': 'last_observed_TF_available_ns_le_issue_ns_only',
        'state_labels': 'none_raw_range_is_not_a_direction_or_a_FLAT_label',
        'target_arrays_and_metadata_as_model_input': False,
    }
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {**value, 'contract_sha256': hashlib.sha256(raw).hexdigest()}


def fully_future_state_contract():
    """Native candidate for the chosen future-bar range and partial side facts."""
    value = {
        'schema_version': 'gx1_native_m5_fully_future_state_dataset_v1',
        'qualification': 'defined_candidate_requires_genuine_coverage_qualification_no_fit_admission',
        'future_bar_contract_sha256': fully_future_bar_contract()['contract_sha256'],
        'timeframes': list(TIMEFRAMES),
        'tf_duration_ns': {tf: int(MULTI_TF_SHIFT[tf].value) for tf in TIMEFRAMES},
        'tf_origin_ns': {tf: int(MULTI_TF_RESAMPLE_ORIGIN_OFFSET[tf].value) for tf in TIMEFRAMES},
        'class_order': ['DOWN', 'FLAT', 'UP'],
        'observation_fields': ['activity_known', 'activity', 'side_known', 'side_up'],
        'local_window': 'high_low_of_next_entirely_future_TF_bar_operator_choice_20261121',
        'activity_scale': '0.5_times_TF_Wilder_ATR14_last_closed_at_issue_no_future_scale',
        'activity_rule': 'positive_observed_range_ge_scale_proves_ACTIVE_complete_range_below_scale_or_exact_zero_proves_FLAT',
        'zero_range': 'complete_exact_zero_is_FLAT_even_zero_or_missing_ATR_no_epsilon',
        'missing_ATR': 'nonzero_range_unknown_no_guessed_scale',
        'coverage_owner': 'gx1.contracts.xau_tape_provenance_v1.scheduled_weekly_closure_mask',
        'source_closure_contract': 'oanda_complete_true_scheduled_weekly_closure_excluded_v2',
        'state_window_complete': 'every_expected_M5_start_outside_declared_weekly_closure_present_no_other_missing_bar_excused',
        'nominal_complete': 'retained_strict_calendar_clock_fact_never_overwritten',
        'partial_range_active': 'positive_observed_range_is_lower_bound_only_ACTIVE_can_be_certified_without_complete_window',
        'state_endpoint': 'complete_window_last_expected_open_M5_close_incomplete_window_last_observed_close_only_no_invented_nominal_end_price',
        'side_certificate': 'complete_window_unique_material_endpoint_excursion_C_minus_L_vs_H_minus_C_same_scale',
        'side_boundary': 'positive_scale_ge_is_material_zero_scale_requires_strict_positive_excursion',
        'ambiguous_side': 'both_or_neither_material_endpoint_excursions_remain_unknown_no_extrema_order_assumed',
        'activity_known': 'mature_and_complete_or_explicit_partial_positive_range_certificate',
        'side_known': 'requires_known_ACTIVE_complete_window_and_exclusive_endpoint_excursion_certificate',
        'unknown_storage': 'false_boolean_payload_is_not_an_observed_class',
        'probability_limits': 'proper_scores_on_observed_support_do_not_establish_unconditional_calibration_or_utility',
        'production_training_admitted': False,
        'target_arrays_and_metadata_as_model_input': False,
    }
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {**value, 'contract_sha256': hashlib.sha256(raw).hexdigest()}


def require_fully_future_state_contract(value):
    """Reject old raw/net/M1 identities and arbitrary self-hashed state recipes."""
    _need(type(value) is dict and value == fully_future_state_contract(),
          'FULLY_FUTURE_STATE_CONTRACT')
    return fully_future_state_contract()


def issue_path_contract():
    """Opt-in issue-relative native M5 path; existing state contracts are unchanged."""
    value = {
        'schema_version': 'gx1_native_m5_issue_path_targets_v1',
        'native_bar_contract_sha256': contract()['contract_sha256'],
        'state_contract_sha256_preserved': fully_future_state_contract()['contract_sha256'],
        'timeframes': list(TIMEFRAMES),
        'horizon_minutes': [int(MULTI_TF_SHIFT[tf].value // 60_000_000_000) for tf in TIMEFRAMES],
        'side_order': ['UP', 'DOWN'],
        'reference': 'observed_last_closed_native_M5_mid_close_available_at_issue_not_an_executable_fill',
        'future_window': 'native_M5_bars_start_ge_issue_and_close_le_issue_plus_horizon_and_strictly_before_fold_cutoff',
        'terminal': 'exact_native_M5_close_at_issue_plus_horizon_no_next_or_previous_quote_substitution',
        'signed_terminal': 'future_close_minus_issue_close',
        'signed_MFE': 'UP_max_future_high_minus_reference_DOWN_reference_minus_min_future_low_no_zero_clamp',
        'MAE': 'nonnegative_adverse_excursion_with_issue_anchor_zero',
        'pre_MFE_MAE_lower': 'all_bars_before_first_MFE_bar_plus_that_bars_open',
        'pre_MFE_MAE_upper': 'all_bars_before_and_entire_first_MFE_bar_no_intrabar_order_assumed',
        'scale': 'corresponding_TF_WilderATR14_last_closed_available_le_issue_zero_scale_unknown_for_ATR_units',
        'units': ['price', 'bps_of_issue_reference', 'issue_causal_TF_ATR14'],
        'path_observed': 'mature_nonempty_window_and_every_expected_open_M5_bar_observed',
        'closure_owner': 'gx1.contracts.xau_tape_provenance_v1.scheduled_weekly_closure_mask',
        'closure_contract': 'oanda_complete_true_scheduled_weekly_closure_excluded_v2',
        'weekly_closure': 'only_declared_closed_bars_excluded_from_path_grid_wall_horizon_unchanged_terminal_still_exact',
        'unknown_gaps': 'first_missing_expected_open_bar_censors_first_hit_no_price_filling',
        'positive_partial_event': 'observed_hit_proves_occurrence_first_time_interval_widens_if_prior_gap',
        'negative_event': 'no_hit_known_only_on_complete_mature_nonempty_path',
        'same_bar_opposite_hits': 'both_occurrences_known_order_unknown',
        'event_level_names': ['q25', 'q50', 'q75', 'q90'],
        'event_quantiles': [.25, .5, .75, .9],
        'event_level_fit': 'explicit_earlier_FIT_binding_no_fit_in_gather_positive_monotone_levels_zero_is_explicit_degeneracy',
        'raw_only': 'fit_levels_None_explicitly_disables_event_projection',
        'censor_codes': {0: 'complete_or_observed', 1: 'split_right_censor',
                         2: 'missing_expected_open_bar', 3: 'empty_future_observation',
                         4: 'exact_terminal_close_missing', 5: 'ATR_unknown_or_zero'},
        'first_hit_codes': {0: 'hit_in_known_first_M5_bar', 1: 'hit_interval_censored_by_prior_gap',
                            2: 'complete_no_hit', 3: 'right_censored_at_missing_bar',
                            4: 'split_right_censor', 5: 'empty_future_observation',
                            6: 'ATR_unknown_or_zero'},
        'opposite_hit_order_codes': {-1: 'unknown', 0: 'neither_hit_known', 1: 'UP_before_DOWN',
                                     2: 'DOWN_before_UP', 3: 'same_M5_bar_order_unknown',
                                     4: 'UP_only_other_known_no_hit', 5: 'DOWN_only_other_known_no_hit'},
        'extrema_order_codes': {-1: 'unknown', 0: 'same_M5_bar_order_unknown',
                               1: 'MAE_before_MFE', 2: 'MFE_before_MAE', 3: 'no_adverse_excursion'},
        'costs': 'not_supplied_gross_mid_price_research_only_no_net_return_or_fill_claim',
        'native_TEST_read_end_exclusive': '2026-07-01T00:00:00Z',
        'target_metadata_as_model_input': False,
        'holding_time_limit': False, 'stop_loss_rule': False,
        'state_labels_modified': False, 'training_or_trade_authority': False,
    }
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {**json.loads(raw), 'contract_sha256': hashlib.sha256(raw).hexdigest()}


def _issue_path_excursion_vectors(ohlc, reference_price, *, direction):
    _need(isinstance(ohlc, np.ndarray) and ohlc.dtype == np.float64
          and ohlc.ndim == 2 and ohlc.shape[1] == 4 and len(ohlc) > 0
          and np.isfinite(ohlc).all() and np.all(ohlc > 0)
          and np.all(ohlc[:, 1] >= np.maximum(ohlc[:, 0], ohlc[:, 3]))
          and np.all(ohlc[:, 2] <= np.minimum(ohlc[:, 0], ohlc[:, 3]))
          and type(reference_price) in (int, float) and np.isfinite(reference_price)
          and reference_price > 0 and type(direction) is int and direction in (-1, 1),
          'ISSUE_PATH_EXCURSION_ARGUMENTS')
    if direction == 1:
        favorable = ohlc[:, 1] - reference_price
        adverse = reference_price - ohlc[:, 2]
        adverse_open = reference_price - ohlc[:, 0]
    else:
        favorable = reference_price - ohlc[:, 2]
        adverse = ohlc[:, 1] - reference_price
        adverse_open = ohlc[:, 0] - reference_price
    return favorable, adverse, adverse_open


def issue_path_excursion_bounds(ohlc, reference_price, *, direction):
    """Pure price algebra, reusable with a separately qualified quote-side anchor."""
    favorable, adverse, adverse_open = _issue_path_excursion_vectors(ohlc, reference_price, direction=direction)
    peak = int(np.argmax(favorable))
    before = max(0., float(adverse[:peak].max())) if peak else 0.
    lower = max(before, 0., float(adverse_open[peak]))
    upper = max(before, 0., float(adverse[peak]))
    worst = int(np.argmax(adverse))
    order = 3 if float(adverse[worst]) <= 0 else 0 if worst == peak else 1 if worst < peak else 2
    return {'mfe_price': float(favorable[peak]), 'pre_mfe_mae_lower_price': lower,
            'pre_mfe_mae_upper_price': upper, 'first_peak_index': peak,
            'first_worst_adverse_index': worst, 'extrema_order_code': order}


def issue_path_excursion_prefix_bounds(ohlc, reference_price, *, direction):
    """Canonical excursion facts for every nonempty prefix in one linear pass.

    Strict new maxima preserve the scalar owner's first-tie convention. This
    adds no event level, intrabar-order inference, clipping or calendar rule.
    """
    favorable, adverse, adverse_open = _issue_path_excursion_vectors(ohlc, reference_price, direction=direction)
    index = np.arange(len(ohlc), dtype=np.int64)
    favorable_max = np.maximum.accumulate(favorable)
    new_peak = np.r_[True, favorable[1:] > favorable_max[:-1]]
    peak = np.maximum.accumulate(np.where(new_peak, index, 0))
    adverse_max = np.maximum.accumulate(adverse)
    new_worst = np.r_[True, adverse[1:] > adverse_max[:-1]]
    worst = np.maximum.accumulate(np.where(new_worst, index, 0))
    before = np.r_[0., np.maximum(0., adverse_max[:-1])]
    lower = np.maximum(np.maximum(before, adverse_open), 0.)[peak]
    upper = np.maximum(np.maximum(before, adverse), 0.)[peak]
    order = np.where(adverse[worst] <= 0, 3,
        np.where(worst == peak, 0, np.where(worst < peak, 1, 2))).astype(np.int8)
    return {'mfe_price': favorable[peak], 'pre_mfe_mae_lower_price': lower,
        'pre_mfe_mae_upper_price': upper, 'first_peak_index': peak,
        'first_worst_adverse_index': worst, 'extrema_order_code': order}



def _issue_path_levels(value, *, source_ref, fold_upper_ns):
    spec = issue_path_contract()
    keys = {'schema_version', 'target_contract_sha256', 'native_source_ref',
            'fit_cutoff_ns', 'fit_issue_ns_sha256', 'level_names', 'quantiles',
            'domain', 'levels_atr', 'levels_sha256', 'source_ref'}
    _need(type(value) is dict and set(value) == keys
          and value['schema_version'] == 'gx1_native_m5_issue_path_fit_levels_v1'
          and value['target_contract_sha256'] == spec['contract_sha256']
          and value['native_source_ref'] == dict(source_ref)
          and type(value['fit_cutoff_ns']) is int and 0 < value['fit_cutoff_ns'] <= fold_upper_ns
          and value['fit_cutoff_ns'] % TICK_NS == 0
          and value['level_names'] == spec['event_level_names']
          and value['quantiles'] == spec['event_quantiles']
          and value['domain'] in ('all_observed_signed_mfe_atr', 'strictly_positive_mfe_atr'),
          'ISSUE_PATH_FIT_LEVEL_BINDING')
    for key in ('fit_issue_ns_sha256', 'levels_sha256'):
        h = value[key]
        _need(type(h) is str and len(h) == 64 and all(c in '0123456789abcdef' for c in h),
              'ISSUE_PATH_LEVEL_HASH')
    binding = value['source_ref']
    _need(type(binding) is dict and set(binding) == {'path', 'sha256'}
          and type(binding['path']) is str and Path(binding['path']).is_absolute()
          and '..' not in Path(binding['path']).parts and Path(binding['path']).suffix == '.json'
          and type(binding['sha256']) is str and len(binding['sha256']) == 64
          and all(c in '0123456789abcdef' for c in binding['sha256']), 'ISSUE_PATH_LEVEL_SOURCE_REF')
    levels = value['levels_atr']
    _need(isinstance(levels, np.ndarray) and levels.dtype == np.float64
          and levels.shape == (len(TIMEFRAMES), 2, len(spec['event_level_names']))
          and np.isfinite(levels).all() and np.all(levels > 0)
          and np.all(np.diff(levels, axis=-1) >= 0), 'ISSUE_PATH_DEGENERATE_OR_INVALID_LEVELS')
    _need(hashlib.sha256(np.ascontiguousarray(levels).tobytes()).hexdigest() == value['levels_sha256'],
          'ISSUE_PATH_LEVEL_VALUES_SHA')
    return levels


def require_weekly_m5_history(tape, issue_ns, *, fold_upper_ns):
    """Reject a closed M5 start in the observed prefix used by a weekly target.

    ATR depends on bars before the requested rows. The future grid alone
    cannot validate that history. The caller still authenticates the manifest.
    """
    from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask

    _need(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64
          and issue_ns.ndim == 1 and issue_ns.size and type(fold_upper_ns) is int
          and 0 < fold_upper_ns <= tape.cutoff_ns and np.all(issue_ns < fold_upper_ns), 'QUERY')
    last = issue_ns.max()
    clock = tape.issue_ns[:np.searchsorted(tape.issue_ns, last, side='right')]
    m5 = tape.bars_by_timeframe['M5'].available_ns
    _need(np.array_equal(clock, m5[:np.searchsorted(m5, last, side='right')]), 'M5_HISTORY_CLOCK')
    _need(clock.size and clock[0] >= TICK_NS and np.all(clock[1:] > clock[:-1]), 'M5_HISTORY_ORDER')
    # A weekly closure lasts longer than a UTC day. If it contains any
    # observed start on that day, it contains the first or last such start.
    # A close exactly at midnight belongs to the preceding start date.
    day = int(MULTI_TF_SHIFT['D1'].value)
    midnights = np.arange((int(clock[0]) - TICK_NS) // day + 1,
                          (int(clock[-1]) - TICK_NS) // day + 1, dtype=np.int64) * day
    split = np.searchsorted(clock, midnights, side='right')
    edges = np.r_[0, split - 1, split, len(clock) - 1]
    starts = pd.DatetimeIndex(clock[edges] - TICK_NS, tz='UTC')
    _need(not scheduled_weekly_closure_mask(starts).any(), 'WEEKLY_HISTORY')


def _owned(array):
    return np.frombuffer(np.ascontiguousarray(array).tobytes(),
                         dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class NativeTFBarDirections:
    bar_start_ns: np.ndarray
    available_ns: np.ndarray
    open_available_ns: np.ndarray
    ohlc: np.ndarray
    previous_open: np.ndarray
    previous_close: np.ndarray
    open_sign: np.ndarray
    close_sign: np.ndarray
    observed_previous: np.ndarray
    m5_count: np.ndarray
    source_gap: np.ndarray


@dataclass(frozen=True)
class NativeM5Targets:
    issue_ns: np.ndarray
    source_row: np.ndarray
    ohlc: np.ndarray
    source_gap: np.ndarray
    bars_by_timeframe: MappingProxyType
    source_ref: MappingProxyType
    cutoff_ns: int

    def gather_next_bar(self, issue_ns, *, fold_upper_ns):
        """Gather each TF's next actual close, checking maturity before labels."""
        _need(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64
              and issue_ns.ndim == 1 and len(issue_ns) > 0
              and type(fold_upper_ns) is int and 0 < fold_upper_ns <= self.cutoff_ns,
              'QUERY')
        at = np.searchsorted(self.issue_ns, issue_ns)
        _need(np.all(at < len(self.issue_ns))
              and np.array_equal(self.issue_ns[at], issue_ns)
              and np.all(issue_ns < fold_upper_ns), 'ISSUE_AXIS')
        shape = (len(issue_ns), len(TIMEFRAMES))
        target_row = np.full(shape, -1, np.int64)
        validity = np.full(shape, -1, np.int64)
        target_present = np.zeros(shape, np.bool_)
        mature = np.zeros(shape, np.bool_)
        open_known = np.zeros(shape, np.bool_)
        previous = np.zeros(shape, np.bool_)
        open_sign = np.zeros(shape, np.int8)
        close_sign = np.zeros(shape, np.int8)
        count = np.zeros(shape, np.int64)
        gap = np.zeros(shape, np.bool_)
        for j, tf in enumerate(TIMEFRAMES):
            bars = self.bars_by_timeframe[tf]
            next_row = np.searchsorted(bars.available_ns, issue_ns, side='right')
            present = next_row < len(bars.available_ns)
            target_present[:, j] = present
            validity[present, j] = bars.available_ns[next_row[present]]
            open_known[present, j] = bars.open_available_ns[next_row[present]] <= issue_ns[present]
            ready = present & (validity[:, j] < fold_upper_ns)
            mature[:, j] = ready
            selected = next_row[ready]
            target_row[ready, j] = selected
            previous[ready, j] = bars.observed_previous[selected]
            open_sign[ready, j] = bars.open_sign[selected]
            close_sign[ready, j] = bars.close_sign[selected]
            count[ready, j] = bars.m5_count[selected]
            gap[ready, j] = bars.source_gap[selected]
        return {
            'issue_ns': issue_ns.copy(), 'target_row': target_row,
            'validity_ns': validity, 'target_present': target_present,
            'observed_previous': previous, 'mature': mature,
            'eligible': mature & previous, 'open_known_at_issue': open_known,
            'open_sign': open_sign, 'close_sign': close_sign,
            'm5_count': count, 'source_gap': gap,
        }


    def gather_fully_future_bar(self, issue_ns, *, fold_upper_ns):
        """Producer projection of next unstarted TF bar with strict source proof.

        Membership uses the source clock, independently of OHLC and raw gap flags.
        Only mature rows read selected OHLC/signs. ATR is strictly issue-as-of.
        No local-state rule is inferred from range, net sign or extrema ordering.
        """
        _need(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64
              and issue_ns.ndim == 1 and len(issue_ns) > 0
              and type(fold_upper_ns) is int and 0 < fold_upper_ns <= self.cutoff_ns,
              'QUERY')
        at = np.searchsorted(self.issue_ns, issue_ns)
        _need(np.all(at < len(self.issue_ns))
              and np.array_equal(self.issue_ns[at], issue_ns)
              and np.all(issue_ns < fold_upper_ns), 'ISSUE_AXIS')
        shape = (len(issue_ns), len(TIMEFRAMES))
        out = {'issue_ns': issue_ns.copy(),
               'fully_future_bar_contract': fully_future_bar_contract()}
        for name in ('target_row', 'target_start_ns', 'validity_ns',
                     'open_available_ns', 'atr_asof_row', 'atr_asof_available_ns'):
            out[name] = np.full(shape, -1, np.int64)
        for name in ('target_present', 'mature', 'nominal_complete',
                     'observed_previous', 'eligible', 'open_known_at_issue', 'source_gap'):
            out[name] = np.zeros(shape, np.bool_)
        out['m5_count'] = np.zeros(shape, np.int64)
        for name in ('open_sign', 'close_sign'):
            out[name] = np.zeros(shape, np.int8)
        out['target_ohlc'] = np.full((*shape, 4), np.nan, np.float64)
        out['target_range'] = np.full(shape, np.nan, np.float64)
        out['atr14_asof'] = np.full(shape, np.nan, np.float64)
        source_starts = self.issue_ns - TICK_NS
        for j, tf in enumerate(TIMEFRAMES):
            bars = self.bars_by_timeframe[tf]
            duration = int(MULTI_TF_SHIFT[tf].value)
            selected = np.searchsorted(bars.bar_start_ns, issue_ns, side='left')
            present = selected < len(bars.bar_start_ns)
            rows = selected[present]
            out['target_present'][:, j] = present
            out['target_start_ns'][present, j] = bars.bar_start_ns[rows]
            out['validity_ns'][present, j] = bars.available_ns[rows]
            out['open_available_ns'][present, j] = bars.open_available_ns[rows]
            ready = present & (out['validity_ns'][:, j] < fold_upper_ns)
            out['mature'][:, j] = ready
            rows = selected[ready]
            out['target_row'][ready, j] = rows
            out['observed_previous'][ready, j] = bars.observed_previous[rows]
            out['eligible'][ready, j] = bars.observed_previous[rows]
            out['open_sign'][ready, j] = bars.open_sign[rows]
            out['close_sign'][ready, j] = bars.close_sign[rows]
            out['m5_count'][ready, j] = bars.m5_count[rows]
            out['source_gap'][ready, j] = bars.source_gap[rows]
            out['target_ohlc'][ready, j] = bars.ohlc[rows]
            out['target_range'][ready, j] = bars.ohlc[rows, 1] - bars.ohlc[rows, 2]
            # Unique aligned source starts let count plus aligned endpoints prove
            # every expected member: n integer grid points in an n-point interval.
            lo = np.searchsorted(source_starts, bars.bar_start_ns[rows], side='left')
            hi = np.searchsorted(source_starts, bars.available_ns[rows], side='left')
            member_count = hi - lo
            complete = member_count == duration // TICK_NS
            nonempty = member_count > 0
            if nonempty.any():
                idx = np.flatnonzero(nonempty)
                complete[idx] &= (source_starts[lo[idx]] == bars.bar_start_ns[rows[idx]])
                complete[idx] &= (source_starts[hi[idx] - 1]
                                  == bars.available_ns[rows[idx]] - TICK_NS)
            out['nominal_complete'][ready, j] = complete
            # Compute only the maximum closed prefix needed by this cohort.
            # Each returned ATR still joins its own issue-as-of closed TF row.
            closed = np.searchsorted(bars.available_ns, issue_ns, side='right') - 1
            observed = closed >= 0
            if observed.any():
                prefix = bars.ohlc[:int(closed[observed].max()) + 1]
                frame = pd.DataFrame(prefix, columns=('open', 'high', 'low', 'close'), copy=False)
                full_atr = wilder_atr(frame['high'], frame['low'], frame['close'],
                                     EMA50_200_ATR_PERIOD).to_numpy(np.float64)
                out['atr_asof_row'][observed, j] = closed[observed]
                out['atr_asof_available_ns'][observed, j] = bars.available_ns[closed[observed]]
                out['atr14_asof'][observed, j] = full_atr[closed[observed]]
        return out


    def gather_fully_future_state(self, issue_ns, *, fold_upper_ns, source_closure_contract):
        """One producer pass; no data filling or guessed daily/holiday closure.

        The caller authenticates the native manifest's declared closure contract.
        Full bar facts remain unchanged, including gaps and nominal completeness.
        Positive partial range proves activity only; side needs full expected path.
        """
        spec = fully_future_state_contract()
        _need(source_closure_contract == spec['source_closure_contract'], 'STATE_SOURCE_CLOSURE')
        from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
        require_weekly_m5_history(self, issue_ns, fold_upper_ns=fold_upper_ns)
        out = self.gather_fully_future_bar(issue_ns, fold_upper_ns=fold_upper_ns)
        shape = out['target_row'].shape
        whole = np.zeros(shape, np.bool_)
        expected_count = np.zeros(shape, np.int64)
        missing_count = np.zeros(shape, np.int64)
        endpoint_available = np.full(shape, -1, np.int64)
        starts = self.issue_ns - TICK_NS
        for j, tf in enumerate(TIMEFRAMES):
            ready = out['mature'][:, j]
            if not ready.any():
                continue
            bars = self.bars_by_timeframe[tf]
            rows, inverse = np.unique(out['target_row'][ready, j], return_inverse=True)
            offsets = np.arange(int(MULTI_TF_SHIFT[tf].value) // TICK_NS, dtype=np.int64) * TICK_NS
            grid = bars.bar_start_ns[rows, None] + offsets
            closed = scheduled_weekly_closure_mask(pd.to_datetime(grid.ravel(), utc=True)).reshape(grid.shape)
            at = np.searchsorted(starts, grid)
            present = (at < len(starts)) & (starts[np.minimum(at, len(starts) - 1)] == grid)
            _need(not np.any(present & closed), 'STATE_SOURCE_INSIDE_DECLARED_CLOSURE')
            n_expected = (~closed).sum(axis=1)
            n_missing = ((~closed) & ~present).sum(axis=1)
            complete = (n_expected > 0) & (n_missing == 0)
            whole[ready, j] = complete[inverse]
            expected_count[ready, j] = n_expected[inverse]
            missing_count[ready, j] = n_missing[inverse]
            last = np.searchsorted(starts, bars.available_ns[rows], side='left') - 1
            _need(np.all(last >= 0) and np.all(starts[last] >= bars.bar_start_ns[rows]), 'STATE_ENDPOINT')
            endpoint_available[ready, j] = self.issue_ns[last[inverse]]
        observed_range = out['target_range']
        atr = out['atr14_asof']
        scale = np.where(np.isfinite(atr) & (atr >= 0), 0.5 * atr, np.nan)
        scale_known = np.isfinite(scale)
        active = out['mature'] & scale_known & (observed_range > 0) & (observed_range >= scale)
        flat = whole & ((observed_range == 0) | (scale_known & (observed_range < scale)))
        known = active | flat
        close = out['target_ohlc'][:, :, 3]
        upward = close - out['target_ohlc'][:, :, 2]
        downward = out['target_ohlc'][:, :, 1] - close
        up_material = np.where(scale > 0, upward >= scale, upward > 0)
        down_material = np.where(scale > 0, downward >= scale, downward > 0)
        side_known = whole & active & (up_material ^ down_material)
        out.update({
            'future_state_contract': spec,
            'state_window_complete': whole,
            'state_expected_m5_count': expected_count,
            'state_missing_open_m5_count': missing_count,
            'state_endpoint_available_ns': endpoint_available,
            'state_activity_scale': scale,
            'partial_range_active': active & ~whole,
            'activity_known': known, 'activity': active,
            'side_known': side_known, 'side_up': side_known & up_material,
        })
        return out



    def gather_issue_path(self, issue_ns, *, fold_upper_ns, fit_levels):
        """Raw issue-close path, optionally projected to explicitly FIT-bound events.

        No IO, fitted statistics, class selection or price interpolation occurs.
        A known partial hit and an unknown first-hit time are separate facts.
        """
        from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
        spec = issue_path_contract()
        durations = np.asarray([int(MULTI_TF_SHIFT[tf].value) for tf in TIMEFRAMES], np.int64)
        sealed = int(np.datetime64('2026-07-01', 'ns').astype(np.int64))
        _need(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64
              and issue_ns.ndim == 1 and len(issue_ns) > 0 and np.all(np.diff(issue_ns) > 0)
              and type(fold_upper_ns) is int and 0 < fold_upper_ns <= self.cutoff_ns <= sealed
              and fold_upper_ns % TICK_NS == 0 and np.all(issue_ns < fold_upper_ns)
              and np.all(issue_ns > 0) and np.all(issue_ns % TICK_NS == 0)
              and np.all(issue_ns <= np.iinfo(np.int64).max - int(durations.max())),
              'ISSUE_PATH_QUERY')
        _need(self.issue_ns.dtype == np.int64 and self.issue_ns.ndim == 1
              and len(self.issue_ns) > 0 and np.all(np.diff(self.issue_ns) > 0)
              and self.ohlc.dtype == np.float64 and self.ohlc.shape == (len(self.issue_ns), 4)
              and self.source_row.dtype == np.int64 and self.source_row.shape == self.issue_ns.shape,
              'ISSUE_PATH_NATIVE_TAPE')
        at = np.searchsorted(self.issue_ns, issue_ns)
        _need(np.all(at < len(self.issue_ns)) and np.array_equal(self.issue_ns[at], issue_ns),
              'ISSUE_PATH_ISSUE_AXIS')
        require_weekly_m5_history(self, issue_ns, fold_upper_ns=fold_upper_ns)
        reference = self.ohlc[at, 3].copy()
        _need(np.isfinite(reference).all() and np.all(reference > 0), 'ISSUE_PATH_REFERENCE')
        levels = None if fit_levels is None else _issue_path_levels(
            fit_levels, source_ref=self.source_ref, fold_upper_ns=fold_upper_ns)
        n, t = len(issue_ns), len(TIMEFRAMES)
        shape, sided = (n, t), (n, t, 2)
        end = issue_ns[:, None] + durations[None]
        out = {'issue_path_contract': spec, 'issue_ns': issue_ns.copy(),
               'source_row': self.source_row[at].copy(), 'source_ref': dict(self.source_ref),
               'reference_price': reference, 'reference_available_ns': issue_ns.copy(),
               'horizon_minutes': np.asarray(spec['horizon_minutes'], np.int64),
               'endpoint_ns': end, 'events': None, 'event_labels_generated': levels is not None}
        for key in ('terminal_observed', 'path_observed', 'path_mature', 'scale_known',
                    'scale_degenerate', 'observed_path_nonempty'):
            out[key] = np.zeros(shape, np.bool_)
        out['cost_observed'] = np.zeros(sided, np.bool_)
        for key in ('terminal_censor_reason', 'path_censor_reason'):
            out[key] = np.full(shape, 3, np.int8)
        for key in ('expected_open_bars', 'observed_bars', 'missing_open_bars'):
            out[key] = np.zeros(shape, np.int64)
        for key in ('first_missing_open_ns', 'prefix_observed_until_ns', 'atr_asof_available_ns'):
            out[key] = np.full(shape, -1, np.int64)
        for key in ('atr_asof', 'terminal_move_price', 'terminal_move_bps', 'terminal_move_atr'):
            out[key] = np.full(shape, np.nan, np.float64)
        for key in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
            for unit in ('price', 'bps', 'atr'):
                out[key + '_' + unit] = np.full(sided, np.nan, np.float64)
        out['observed_mfe_lower_bound_price'] = np.full(sided, np.nan, np.float64)
        for key in ('peak_bar_start_ns', 'peak_available_ns', 'peak_source_row'):
            out[key] = np.full(sided, -1, np.int64)
        out['extrema_order_code'] = np.full(sided, -1, np.int8)
        for j, tf in enumerate(TIMEFRAMES):
            bars = self.bars_by_timeframe[tf]
            closed = np.searchsorted(bars.available_ns, issue_ns, side='right') - 1
            known = closed >= 0
            if known.any():
                prefix = bars.ohlc[:int(closed[known].max()) + 1]
                frame = pd.DataFrame(prefix, columns=('open', 'high', 'low', 'close'), copy=False)
                atr = wilder_atr(frame['high'], frame['low'], frame['close'],
                                 EMA50_200_ATR_PERIOD).to_numpy(np.float64)
                out['atr_asof'][known, j] = atr[closed[known]]
                out['atr_asof_available_ns'][known, j] = bars.available_ns[closed[known]]
        scale = out['atr_asof']
        out['scale_known'] = np.isfinite(scale) & (scale > 0)
        out['scale_degenerate'] = np.isfinite(scale) & (scale == 0)
        # Construct the declared expected clock once, not once per issue/window.
        grid_end = min(int(end.max()), fold_upper_ns - TICK_NS)
        grid = np.arange(int(issue_ns[0]), max(int(issue_ns[0]), grid_end), TICK_NS, dtype=np.int64)
        if len(grid):
            expected = grid[~scheduled_weekly_closure_mask(pd.to_datetime(grid, utc=True))]
        else:
            expected = grid
        source_starts = self.issue_ns - TICK_NS
        found = np.searchsorted(source_starts, expected)
        exists = found < len(source_starts)
        if exists.any():
            loc = np.flatnonzero(exists)
            exists[loc] &= source_starts[found[loc]] == expected[loc]
        missing = expected[~exists]
        events = None
        if levels is not None:
            event_shape = (n, t, 2, levels.shape[-1])
            events = {'levels_ref': dict(fit_levels['source_ref']),
                      'fit_cutoff_ns': fit_levels['fit_cutoff_ns'],
                      'domain': fit_levels['domain'],
                      'levels_atr': levels.copy(), 'levels_sha256': fit_levels['levels_sha256'],
                      'fit_issue_ns_sha256': fit_levels['fit_issue_ns_sha256'],
                      'level_names': list(fit_levels['level_names']),
                      'quantiles': list(fit_levels['quantiles'])}
            for key in ('hit', 'hit_known', 'first_hit_bar_known'):
                events[key] = np.zeros(event_shape, np.bool_)
            for key in ('first_hit_interval_lower_ns', 'first_hit_interval_upper_ns',
                        'first_observed_hit_source_row', 'right_censor_ns'):
                events[key] = np.full(event_shape, -1, np.int64)
            events['censor_reason'] = np.full(event_shape, 5, np.int8)
            events['opposite_hit_order_code'] = np.full((n, t, levels.shape[-1]), -1, np.int8)
            out['events'] = events
        for i, issue in enumerate(issue_ns):
            lo = int(np.searchsorted(self.issue_ns, issue, side='right'))
            p0 = float(reference[i])
            for j, endpoint in enumerate(end[i]):
                mature = bool(endpoint < fold_upper_ns)
                out['path_mature'][i, j] = mature
                terminal_at = int(np.searchsorted(self.issue_ns, endpoint))
                terminal = mature and terminal_at < len(self.issue_ns) and self.issue_ns[terminal_at] == endpoint
                out['terminal_censor_reason'][i, j] = 0 if terminal else 1 if not mature else 4
                if terminal:
                    delta = float(self.ohlc[terminal_at, 3]) - p0
                    _need(np.isfinite(delta), 'ISSUE_PATH_TERMINAL_VALUE')
                    out['terminal_observed'][i, j] = True
                    out['terminal_move_price'][i, j] = delta
                    out['terminal_move_bps'][i, j] = 10000. * delta / p0
                    if out['scale_known'][i, j]:
                        out['terminal_move_atr'][i, j] = delta / scale[i, j]
                observed_until = min(int(endpoint), fold_upper_ns - TICK_NS)
                hi = int(np.searchsorted(self.issue_ns, observed_until, side='right'))
                rows = np.arange(lo, max(lo, hi), dtype=np.int64)
                left, right = np.searchsorted(expected, [issue, observed_until])
                ml, mr = np.searchsorted(missing, [issue, observed_until])
                expected_count = int(right - left)
                missing_count = int(mr - ml)
                _need(len(rows) == expected_count - missing_count, 'ISSUE_PATH_SOURCE_CLOSURE_OR_CLOCK')
                gap = int(missing[ml]) if missing_count else -1
                out['expected_open_bars'][i, j] = expected_count
                out['observed_bars'][i, j] = len(rows)
                out['missing_open_bars'][i, j] = missing_count
                out['first_missing_open_ns'][i, j] = gap
                out['prefix_observed_until_ns'][i, j] = gap if gap >= 0 else observed_until
                full = mature and len(rows) > 0 and missing_count == 0
                out['path_observed'][i, j] = full
                out['observed_path_nonempty'][i, j] = len(rows) > 0
                out['path_censor_reason'][i, j] = 0 if full else 1 if not mature else 2 if missing_count else 3
                if not len(rows):
                    if events is not None:
                        events['right_censor_ns'][i, j] = out['prefix_observed_until_ns'][i, j]
                        events['censor_reason'][i, j] = 4 if not mature else 5
                    continue
                prices = self.ohlc[rows]
                facts = [issue_path_excursion_bounds(prices, p0, direction=direction)
                         for direction in (1, -1)]
                for side, fact in enumerate(facts):
                    out['observed_mfe_lower_bound_price'][i, j, side] = fact['mfe_price']
                    if full:
                        for key in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
                            price = fact[key + '_price']
                            out[key + '_price'][i, j, side] = price
                            out[key + '_bps'][i, j, side] = 10000. * price / p0
                            if out['scale_known'][i, j]:
                                out[key + '_atr'][i, j, side] = price / scale[i, j]
                        peak = rows[fact['first_peak_index']]
                        out['peak_bar_start_ns'][i, j, side] = source_starts[peak]
                        out['peak_available_ns'][i, j, side] = self.issue_ns[peak]
                        out['peak_source_row'][i, j, side] = self.source_row[peak]
                        out['extrema_order_code'][i, j, side] = fact['extrema_order_code']
                if events is None:
                    continue
                events['right_censor_ns'][i, j] = out['prefix_observed_until_ns'][i, j]
                if not out['scale_known'][i, j]:
                    events['censor_reason'][i, j] = 6
                    continue
                for side, favorable in enumerate((prices[:, 1] - p0, p0 - prices[:, 2])):
                    price_levels = levels[j, side] * scale[i, j]
                    _need(np.isfinite(price_levels).all() and np.all(price_levels > 0),
                          'ISSUE_PATH_LEVEL_PRICE_RANGE')
                    for k, level in enumerate(price_levels):
                        hits = np.flatnonzero(favorable >= level)
                        if len(hits):
                            row = int(rows[int(hits[0])])
                            before_gap = gap < 0 or gap >= int(source_starts[row])
                            events['hit'][i, j, side, k] = True
                            events['hit_known'][i, j, side, k] = True
                            events['right_censor_ns'][i, j, side, k] = -1
                            events['first_hit_bar_known'][i, j, side, k] = before_gap
                            events['first_hit_interval_lower_ns'][i, j, side, k] = int(source_starts[row]) if before_gap else gap
                            events['first_hit_interval_upper_ns'][i, j, side, k] = int(self.issue_ns[row])
                            events['first_observed_hit_source_row'][i, j, side, k] = int(self.source_row[row])
                            events['censor_reason'][i, j, side, k] = 0 if before_gap else 1
                        elif full:
                            events['hit_known'][i, j, side, k] = True
                            events['censor_reason'][i, j, side, k] = 2
                        else:
                            events['censor_reason'][i, j, side, k] = 3 if missing_count else 4 if not mature else 5
                for k in range(levels.shape[-1]):
                    hit = events['hit'][i, j, :, k]
                    known = events['hit_known'][i, j, :, k]
                    first = events['first_hit_bar_known'][i, j, :, k]
                    code = -1
                    if known.all():
                        if not hit.any():
                            code = 0
                        elif hit[0] and not hit[1]:
                            code = 4
                        elif hit[1] and not hit[0]:
                            code = 5
                        elif first.all():
                            rows_hit = events['first_observed_hit_source_row'][i, j, :, k]
                            code = 3 if rows_hit[0] == rows_hit[1] else 1 if rows_hit[0] < rows_hit[1] else 2
                    events['opposite_hit_order_code'][i, j, k] = code
        return out


    def gather_next_bar_noise_margin(self, issue_ns, *, fold_upper_ns, margin_atr):
        """Producer-only whole-cohort augmentation; persist before model batching.

        No mutable ATR cache or default-build state is added. This one producer
        call computes each TF's full-prefix canonical ATR14 once and joins only
        the last already closed TF bar. Every original gather key is untouched.
        """
        margin_contract = noise_margin_contract(margin_atr)
        out = self.gather_next_bar(issue_ns, fold_upper_ns=fold_upper_ns)
        shape = out['target_row'].shape
        atr = np.full(shape, np.nan, np.float64)
        margin = np.full(shape, np.nan, np.float64)
        asof_row = np.full(shape, -1, np.int64)
        asof_available = np.full(shape, -1, np.int64)
        delta = {task: np.full(shape, np.nan, np.float64) for task in ('open', 'close')}
        signs = {task: np.zeros(shape, np.int8) for task in ('open', 'close')}
        known = {task: np.zeros(shape, np.bool_) for task in ('open', 'close')}
        for j, tf in enumerate(TIMEFRAMES):
            bars = self.bars_by_timeframe[tf]
            frame = pd.DataFrame(bars.ohlc, columns=('open', 'high', 'low', 'close'), copy=False)
            full_atr = wilder_atr(frame['high'], frame['low'], frame['close'], EMA50_200_ATR_PERIOD).to_numpy(np.float64)
            closed = np.searchsorted(bars.available_ns, issue_ns, side='right') - 1
            observed = closed >= 0
            asof_row[observed, j] = closed[observed]
            asof_available[observed, j] = bars.available_ns[closed[observed]]
            atr[observed, j] = full_atr[closed[observed]]
            with np.errstate(over='ignore', invalid='ignore'):
                raw_margin = atr[:, j] * margin_contract['margin_atr']
            margin_known = np.isfinite(raw_margin) & (raw_margin >= 0)
            margin[margin_known, j] = raw_margin[margin_known]
            endpoints = out['eligible'][:, j]
            selected = out['target_row'][endpoints, j]
            for task, column, previous in (
                    ('open', 0, bars.previous_open), ('close', 3, bars.previous_close)):
                delta[task][endpoints, j] = bars.ohlc[selected, column] - previous[selected]
                values = delta[task][:, j]
                zero = values == 0
                known[task][:, j] = endpoints & np.isfinite(values) & (zero | margin_known)
                directional = known[task][:, j] & ~zero & (np.abs(values) >= margin[:, j])
                signs[task][directional, j] = np.sign(values[directional]).astype(np.int8)
        out.update({
            'noise_margin_contract': margin_contract,
            'noise_margin_price': margin, 'noise_atr14_asof': atr,
            'noise_atr_asof_row': asof_row, 'noise_atr_asof_available_ns': asof_available,
            'noise_open_delta': delta['open'], 'noise_close_delta': delta['close'],
            'noise_open_sign': signs['open'], 'noise_close_sign': signs['close'],
            'noise_open_known': known['open'], 'noise_close_known': known['close'],
            'noise_open_eligible': known['open'] & ~out['open_known_at_issue'],
            'noise_close_eligible': known['close'],
        })
        return out


def _bar_directions(frame, source_gap_frame, tf, cutoff_ns):
    bars = _resample_ohlc_for_model_native_scalars(frame, tf)
    duration = int(MULTI_TF_SHIFT[tf].value)
    available = bars.index.asi8 + duration
    keep = available < cutoff_ns
    bars = bars.loc[keep]
    available = available[keep].astype(np.int64, copy=False)
    values = bars.loc[:, ['open', 'high', 'low', 'close']].to_numpy(np.float64)
    source_available = pd.Series(frame.index.asi8 + TICK_NS, index=frame.index)
    open_available = multi_tf_resample(source_available, tf).first().reindex(
        bars.index).to_numpy(np.int64)
    counts = multi_tf_resample(frame, tf).size().reindex(bars.index).to_numpy(np.int64)
    gaps = multi_tf_resample(source_gap_frame, tf).max().reindex(bars.index)
    gap = gaps['source_gap'].to_numpy(np.bool_)
    if len(available) > 1:
        gap[1:] |= np.diff(available) != duration
    previous = np.arange(len(bars)) > 0
    previous_open = np.full(len(bars), np.nan, np.float64)
    previous_close = np.full(len(bars), np.nan, np.float64)
    previous_open[1:] = values[:-1, 0]
    previous_close[1:] = values[:-1, 3]
    open_sign = np.zeros(len(bars), np.int8)
    close_sign = np.zeros(len(bars), np.int8)
    open_sign[1:] = np.sign(values[1:, 0] - previous_open[1:]).astype(np.int8)
    close_sign[1:] = np.sign(values[1:, 3] - previous_close[1:]).astype(np.int8)
    arrays = (bars.index.asi8.astype(np.int64), available, open_available, values,
              previous_open, previous_close, open_sign, close_sign,
              previous.astype(np.bool_), counts, gap)
    return NativeTFBarDirections(*(_owned(value) for value in arrays))


def build_native_m5_targets(bar_start_ns, ohlc, *, source_ref, cutoff_ns):
    """Build immutable observed bar comparisons from supplied native M5 arrays."""
    _need(isinstance(bar_start_ns, np.ndarray) and bar_start_ns.dtype == np.int64
          and bar_start_ns.ndim == 1 and len(bar_start_ns) > 0
          and isinstance(ohlc, np.ndarray) and ohlc.dtype == np.float64
          and ohlc.shape == (len(bar_start_ns), 4)
          and np.all(bar_start_ns >= 0) and np.all(bar_start_ns % TICK_NS == 0)
          and np.all(np.diff(bar_start_ns) > 0)
          and type(cutoff_ns) is int and 0 < cutoff_ns <= np.iinfo(np.int64).max
          and cutoff_ns % TICK_NS == 0
          and np.all(bar_start_ns < cutoff_ns - TICK_NS), 'SOURCE_CLOCK')
    _need(np.isfinite(ohlc).all() and np.all(ohlc > 0)
          and np.all(ohlc[:, 1] >= np.maximum(ohlc[:, 0], ohlc[:, 3]))
          and np.all(ohlc[:, 2] <= np.minimum(ohlc[:, 0], ohlc[:, 3]))
          and np.all(ohlc[:, 1] >= ohlc[:, 2]), 'OHLC')
    _need(type(source_ref) is dict and set(source_ref) == {'path', 'sha256'}
          and isinstance(source_ref['path'], str) and Path(source_ref['path']).is_absolute()
          and '..' not in Path(source_ref['path']).parts
          and isinstance(source_ref['sha256'], str) and len(source_ref['sha256']) == 64
          and all(c in '0123456789abcdef' for c in source_ref['sha256']), 'SOURCE_REF')
    frame = pd.DataFrame(ohlc.copy(), columns=('open', 'high', 'low', 'close'),
                         index=pd.to_datetime(bar_start_ns, utc=True))
    issue = bar_start_ns + TICK_NS
    gap = np.r_[False, np.diff(issue) != TICK_NS]
    gap_frame = pd.DataFrame({'source_gap': gap}, index=frame.index)
    bars = {tf: _bar_directions(frame, gap_frame, tf, cutoff_ns) for tf in TIMEFRAMES}
    return NativeM5Targets(
        _owned(issue), _owned(np.arange(len(issue), dtype=np.int64)),
        _owned(ohlc), _owned(gap), MappingProxyType(bars),
        MappingProxyType(dict(source_ref)), cutoff_ns)


# Explicit native opt-in. Existing raw bar, geometric and issue-path APIs above
# retain their identities and bytes; this is not the old q90 episode contract.
DYNAMIC_TRANSITION_MOVE_ATR = 0.5
DYNAMIC_TRANSITION_HORIZONS = (5, 15, 60, 240, 1440)


def dynamic_transition_contract():
    value = {
        'schema_version': 'gx1_native_m5_dynamic_transition_targets_v1',
        'qualification': 'explicit_new_candidate_requires_genuine_TRAIN_qualification',
        'timeframes': list(TIMEFRAMES), 'minimum_move_atr': DYNAMIC_TRANSITION_MOVE_ATR,
        'horizon_minutes': list(DYNAMIC_TRANSITION_HORIZONS), 'source_resolution_seconds': 300,
        'source_clock': 'every_observed_native_M5_close_once_independent_of_forecast_issue',
        'ATR': 'own_TF_Wilder14_last_closed_at_running_close_extreme_frozen_until_strict_new_extreme',
        'direction': 'UP_reverses_at_peak_close_minus_close_ge_half_peak_ATR_DOWN_symmetric',
        'ties': 'strict_close_extremes_only_exact_tie_keeps_first_source_row_and_ATR',
        'confirmation': 'current_observed_close_never_backdated_to_pivot',
        'bootstrap': 'unknown_until_unique_confirmation_first_confirmation_is_not_a_reversal',
        'quiet': 'last_TF_duration_divided_by_M5_observed_bars_HL_plus_proven_predecessor_close',
        'quiet_scale': 'half_own_TF_ATR_asof_state_close_not_forecast_issue',
        'quiet_mask': 'full_post_gap_local_span_and_range_lt_scale_or_exact_zero',
        'positive_partial': 'last_N_observed_bars_may_straddle_unknown_gap_positive_range_is_lower_bound_only_no_unseen_path_claim',
        'quiet_direction': 'quiet_never_resets_FSM_direction_direction_is_supervised_also_when_quiet',
        'missing_ATR': 'no_epsilon_or_fallback_required_new_extreme_censors_and_resets',
        'zero_range': 'complete_exact_zero_is_quiet_even_without_positive_ATR',
        'unknown_gap': 'first_missing_expected_open_M5_bar_censors_segment_and_resets',
        'closure_contract': fully_future_state_contract()['source_closure_contract'],
        'closure': 'only_manifest_bound_weekly_closure_exempt_no_daily_or_holiday_guess',
        'future': 'exact_M5_close_at_issue_plus_each_horizon_strictly_before_fold_cutoff',
        'first_turn': 'first_real_reversal_after_issue_in_same_continuous_FSM_segment',
        'positive_turn': 'confirmed_before_censor_remains_known_even_if_later_gap_or_return_to_initial_mode',
        'negative_turn': 'known_only_with_known_current_direction_and_complete_risk_window',
        'direction_values': {'DOWN': -1, 'UNKNOWN': 0, 'UP': 1},
        'censor_codes': {'0': 'complete', '1': 'immature', '2': 'source_gap', '3': 'ATR_reset',
                         '4': 'current_direction_unknown', '5': 'source_tail', '6': 'bootstrap_ambiguity'},
        'raw_bar_and_geometric_and_path_contracts_unchanged': True,
        'intrabar_turn_order_inferred': False, 'target_metadata_as_model_input': False,
        'native_TEST_read_end_exclusive': issue_path_contract()['native_TEST_read_end_exclusive'],
        'holding_limit': False, 'training_or_trade_authority': False,
    }
    return {**value, 'contract_sha256': hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()}


@dataclass(frozen=True)
class NativeDynamicTransitionTape:
    arrays: MappingProxyType
    metadata: MappingProxyType


def _dynamic_freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _dynamic_freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_dynamic_freeze(v) for v in value)
    return value


def _dynamic_plain(value):
    if isinstance(value, (dict, MappingProxyType)):
        return {k: _dynamic_plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_dynamic_plain(v) for v in value]
    return value


def _dynamic_digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _dynamic_source_identity(tape):
    return {'source_ref': dict(tape.source_ref), 'rows': len(tape.issue_ns),
            'cutoff_ns': tape.cutoff_ns, 'issue_ns_sha256': _dynamic_digest(tape.issue_ns),
            'source_rows_sha256': _dynamic_digest(tape.source_row),
            'ohlc_sha256': _dynamic_digest(tape.ohlc),
            'TF_source_headers': {tf: {'available_ns_sha256': _dynamic_digest(b.available_ns),
                'ohlc_sha256': _dynamic_digest(b.ohlc)} for tf, b in tape.bars_by_timeframe.items()}}


def _dynamic_missing_start(left_close, right_close, *, terminal_missing=False):
    """First absent expected M5 start; only supplied interval is examined."""
    from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
    stop = right_close if terminal_missing else right_close - TICK_NS
    if stop <= left_close:
        return -1
    starts = np.arange(left_close, stop, TICK_NS, dtype=np.int64)
    absent = starts[~scheduled_weekly_closure_mask(pd.to_datetime(starts, utc=True))]
    return int(absent[0]) if len(absent) else -1


def build_dynamic_transition_tape(native_tape, *, source_closure_contract, max_rows):
    """Pure native source projection; no IO, issue sampling or model construction."""
    _need(isinstance(native_tape, NativeM5Targets) and type(max_rows) is int
          and 0 < len(native_tape.issue_ns) <= max_rows, 'DYNAMIC_SOURCE_ROWS')
    spec = dynamic_transition_contract()
    _need(source_closure_contract == spec['closure_contract'], 'DYNAMIC_CLOSURE')
    _need(type(native_tape.cutoff_ns) is int and 0 < native_tape.cutoff_ns
          <= int(pd.Timestamp(spec['native_TEST_read_end_exclusive']).value), 'DYNAMIC_TEST_SEAL')
    clock, rows, prices = native_tape.issue_ns, native_tape.source_row, native_tape.ohlc
    n, width = len(clock), len(TIMEFRAMES)
    _need(clock.dtype == rows.dtype == np.dtype('int64') and clock.shape == rows.shape == (n,)
          and prices.dtype == np.float64 and prices.shape == (n, 4)
          and np.all(np.diff(clock) > 0) and np.all(clock % TICK_NS == 0)
          and np.all(np.diff(rows) > 0) and np.all(rows >= 0)
          and np.isfinite(prices).all() and np.all(prices > 0)
          and np.all(prices[:, 1] >= prices[:, [0, 3]].max(axis=1))
          and np.all(prices[:, 2] <= prices[:, [0, 3]].min(axis=1))
          and np.all(clock < native_tape.cutoff_ns), 'DYNAMIC_SOURCE_DOMAIN')
    require_weekly_m5_history(native_tape, clock, fold_upper_ns=native_tape.cutoff_ns)
    shape = (n, width)
    out = {'close_ns': clock.copy(), 'source_rows': rows.copy()}
    for key in ('activity', 'activity_known', 'direction_known', 'window_complete', 'real_reversal'):
        out[key] = np.zeros(shape, bool)
    for key in ('direction', 'reversal_from'):
        out[key] = np.zeros(shape, np.int8)
    for key in ('atr_asof', 'threshold', 'local_range'):
        out[key] = np.full(shape, np.nan, np.float64)
    for key in ('atr_available_ns', 'anchor_atr_available_ns', 'segment_id', 'segment_risk_end_ns'):
        out[key] = np.full(shape, -1, np.int64)
    out['segment_censor_reason'] = np.zeros(shape, np.uint8)
    reset_cause = np.zeros(shape, np.uint8)
    out['reversal_id'] = np.zeros(shape, 'S64')
    missing = np.full(n, -1, np.int64)
    for i in np.flatnonzero(np.diff(clock) != TICK_NS) + 1:
        missing[i] = _dynamic_missing_start(int(clock[i-1]), int(clock[i]))
    linked = np.r_[False, missing[1:] < 0]
    out['continuity'] = linked
    out['first_missing_before_ns'] = missing
    hi, lo = prices[:, 1].copy(), prices[:, 2].copy()
    ids = np.flatnonzero(linked)
    hi[ids] = np.maximum(hi[ids], prices[ids-1, 3])
    lo[ids] = np.minimum(lo[ids], prices[ids-1, 3])
    last_gap = np.maximum.accumulate(np.where(missing >= 0, np.arange(n), 0))
    for j, tf in enumerate(TIMEFRAMES):
        bars = native_tape.bars_by_timeframe[tf]
        _need(bars.available_ns.dtype == np.int64 and np.all(np.diff(bars.available_ns) > 0)
              and bars.ohlc.dtype == np.float64 and bars.ohlc.shape == (len(bars.available_ns), 4)
              and np.isfinite(bars.ohlc).all(), 'DYNAMIC_TF_SOURCE')
        at = np.searchsorted(bars.available_ns, clock, side='right') - 1
        have = at >= 0
        if have.any():
            prefix = bars.ohlc[:int(at[have].max())+1]
            frame = pd.DataFrame(prefix, columns=('open', 'high', 'low', 'close'), copy=False)
            atr = wilder_atr(frame['high'], frame['low'], frame['close'], EMA50_200_ATR_PERIOD).to_numpy(np.float64)
            _need(atr.shape == (len(prefix),) and np.all(np.isnan(atr) | (np.isfinite(atr) & (atr >= 0))), 'DYNAMIC_ATR_DOMAIN')
            out['atr_asof'][have, j] = atr[at[have]]
            out['atr_available_ns'][have, j] = bars.available_ns[at[have]]
        scale = out['atr_asof'][:, j]
        good = np.isfinite(scale) & (scale > 0)
        theta = np.where(good, DYNAMIC_TRANSITION_MOVE_ATR * scale, np.nan)
        out['threshold'][:, j] = theta
        window = int(MULTI_TF_SHIFT[tf].value // TICK_NS)
        local = (pd.Series(hi).rolling(window, min_periods=1).max()
                 - pd.Series(lo).rolling(window, min_periods=1).min()).to_numpy(np.float64)
        complete = np.arange(n) - last_gap + 1 >= window
        flat = complete & ((local == 0) | (good & (local < theta)))
        active = good & (local > 0) & (local >= theta)
        out['local_range'][:, j] = local
        out['window_complete'][:, j] = complete
        out['activity'][:, j] = active
        out['activity_known'][:, j] = flat | active
        mode, segment = 0, -1
        low = high = extreme = None
        # Points retain the ATR known when their close first became an extreme.
        for i in range(n):
            p, a = float(prices[i, 3]), float(scale[i])
            if missing[i] >= 0:
                mode, segment, low, high, extreme = 0, -1, None, None, None
            if segment < 0:
                if good[i]:
                    segment = int(rows[i]); low = high = (p, a, int(rows[i]), int(out['atr_available_ns'][i, j])); mode = 0
            elif mode == 0:
                up = p - low[0] >= DYNAMIC_TRANSITION_MOVE_ATR * low[1]
                down = high[0] - p >= DYNAMIC_TRANSITION_MOVE_ATR * high[1]
                if (up and down) or ((up or down or p < low[0] or p > high[0]) and not good[i]):
                    reset_cause[i, j] = 6 if up and down else 3
                    mode, segment, low, high, extreme = 0, -1, None, None, None
                    if good[i]:
                        segment = int(rows[i]); low = high = (p, a, int(rows[i]), int(out['atr_available_ns'][i, j]))
                elif up or down:
                    mode = 1 if up else -1; extreme = (p, a, int(rows[i]), int(out['atr_available_ns'][i, j]))
                else:
                    if p < low[0]: low = (p, a, int(rows[i]), int(out['atr_available_ns'][i, j]))
                    if p > high[0]: high = (p, a, int(rows[i]), int(out['atr_available_ns'][i, j]))
            else:
                fresh = p > extreme[0] if mode == 1 else p < extreme[0]
                reverse = extreme[0] - p >= DYNAMIC_TRANSITION_MOVE_ATR * extreme[1] if mode == 1 else p - extreme[0] >= DYNAMIC_TRANSITION_MOVE_ATR * extreme[1]
                if fresh or reverse:
                    if not good[i]:
                        reset_cause[i, j] = 3
                        mode, segment, low, high, extreme = 0, -1, None, None, None
                    else:
                        if reverse:
                            before = mode; mode = -mode
                            key = [spec['contract_sha256'], native_tape.source_ref['sha256'], tf,
                                   int(rows[i]), segment, before, mode]
                            out['real_reversal'][i, j] = True
                            out['reversal_from'][i, j] = before
                            out['reversal_id'][i, j] = hashlib.sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest().encode()
                        extreme = (p, a, int(rows[i]), int(out['atr_available_ns'][i, j]))
            out['segment_id'][i, j] = segment
            out['direction'][i, j] = mode
            out['direction_known'][i, j] = mode != 0
            if mode != 0:
                out['anchor_atr_available_ns'][i, j] = extreme[3]
        for i in range(n-2, -1, -1):
            sid = out['segment_id'][i, j]
            if sid < 0:
                continue
            if out['segment_id'][i+1, j] == sid:
                out['segment_risk_end_ns'][i, j] = out['segment_risk_end_ns'][i+1, j]
                out['segment_censor_reason'][i, j] = out['segment_censor_reason'][i+1, j]
            else:
                out['segment_risk_end_ns'][i, j] = missing[i+1] if missing[i+1] >= 0 else clock[i]
                out['segment_censor_reason'][i, j] = 2 if missing[i+1] >= 0 else reset_cause[i+1, j]
    metadata = {'contract': spec, 'source_identity': _dynamic_source_identity(native_tape),
                'rows': n, 'model_input': False, 'IO_performed': False}
    return NativeDynamicTransitionTape(MappingProxyType({k: _owned(v) for k, v in out.items()}),
                                       _dynamic_freeze(metadata))


def gather_dynamic_transition(native_tape, state_tape, issue_ns, *, fold_upper_ns):
    """Whole-axis future labels; current metadata uses the exact same source close."""
    _need(isinstance(native_tape, NativeM5Targets) and isinstance(state_tape, NativeDynamicTransitionTape)
          and type(fold_upper_ns) is int and 0 < fold_upper_ns <= native_tape.cutoff_ns
          and _dynamic_plain(state_tape.metadata['contract']) == dynamic_transition_contract()
          and _dynamic_plain(state_tape.metadata['source_identity']) == _dynamic_source_identity(native_tape), 'DYNAMIC_TAPE_IDENTITY')
    clock = state_tape.arrays['close_ns']; a = state_tape.arrays
    _need(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64 and issue_ns.ndim == 1
          and len(issue_ns) > 0 and np.all(np.diff(issue_ns) > 0)
          and np.all(issue_ns < fold_upper_ns)
          and np.all(issue_ns <= np.iinfo(np.int64).max - DYNAMIC_TRANSITION_HORIZONS[-1]*60_000_000_000), 'DYNAMIC_ISSUE_AXIS')
    pos = np.searchsorted(clock, issue_ns)
    _need(np.all(pos < len(clock)) and np.array_equal(clock[pos], issue_ns), 'DYNAMIC_EXACT_ISSUE')
    endpoint = issue_ns[:, None] + np.asarray(DYNAMIC_TRANSITION_HORIZONS, np.int64)[None] * 60_000_000_000
    shape = endpoint.shape
    out = {'issue_ns': issue_ns.copy(), 'source_rows': native_tape.source_row[pos].copy(), 'endpoint_ns': endpoint}
    for key in ('state_activity', 'state_activity_known', 'state_direction_known', 'first_turn',
                'first_turn_known', 'endpoint_observed', 'reversal_count_known'):
        out[key] = np.zeros(shape, bool)
    out['state_direction'] = np.zeros(shape, np.int8)
    for key in ('first_turn_ns', 'first_turn_risk_end_ns', 'target_segment_id'):
        out[key] = np.full(shape, -1, np.int64)
    out['first_turn_id'] = np.zeros(shape, 'S64')
    out['first_turn_censor_reason'] = np.zeros(shape, np.uint8)
    out['reversal_count'] = np.zeros(shape, np.int64)
    out['current_available_ns'] = np.broadcast_to(issue_ns[:, None], shape).copy()
    for suffix in ('atr_available_ns', 'anchor_atr_available_ns', 'activity', 'activity_known', 'direction', 'direction_known', 'segment_id'):
        out['current_' + suffix] = a[suffix][pos].copy()
    for j in range(len(TIMEFRAMES)):
        mature = endpoint[:, j] < fold_upper_ns
        target = np.searchsorted(clock, endpoint[:, j]); present = target < len(clock)
        safe = np.minimum(target, len(clock)-1)
        present &= clock[safe] == endpoint[:, j]
        eligible = mature & present
        out['endpoint_observed'][:, j] = eligible
        for name, source in (('state_activity', 'activity'), ('state_activity_known', 'activity_known'),
                             ('state_direction', 'direction'), ('state_direction_known', 'direction_known'),
                             ('target_segment_id', 'segment_id')):
            out[name][eligible, j] = a[source][safe[eligible], j]
        risk = np.minimum(endpoint[:, j], fold_upper_ns-TICK_NS)
        end = a['segment_risk_end_ns'][pos, j]
        broken = (end >= 0) & (end < risk)
        risk[broken] = end[broken]
        reason = np.where(broken, a['segment_censor_reason'][pos, j], 0).astype(np.uint8)
        # The source tail has no successor to carry its missing-clock proof.
        for i in np.flatnonzero(risk > clock[-1]):
            gap = _dynamic_missing_start(int(clock[-1]), int(risk[i]), terminal_missing=True)
            if gap >= 0:
                risk[i] = gap; reason[i] = 5
        out['first_turn_risk_end_ns'][:, j] = risk
        direction_known = out['current_direction_known'][:, j]
        complete = mature & direction_known & (risk == endpoint[:, j])
        events = np.flatnonzero(a['real_reversal'][:, j])
        times = clock[events]
        left = np.searchsorted(times, issue_ns, side='right')
        right = np.searchsorted(times, risk, side='right')
        count = np.maximum(right-left, 0)
        positive = (left < len(events)) & (count > 0)
        if len(events):
            event = events[np.minimum(left, len(events)-1)]
            positive &= a['segment_id'][event, j] == out['current_segment_id'][:, j]
        positive &= mature & direction_known
        out['first_turn_known'][:, j] = complete | positive
        out['first_turn'][:, j] = positive
        out['reversal_count'][:, j] = np.where(direction_known, count, 0)
        out['reversal_count_known'][:, j] = complete
        if len(events):
            out['first_turn_ns'][positive, j] = clock[event[positive]]
            out['first_turn_id'][positive, j] = a['reversal_id'][event[positive], j]
        reason[~direction_known] = 4
        reason[~mature] = 1
        out['first_turn_censor_reason'][:, j] = reason
    result = {k: _owned(v) for k, v in out.items()}
    result.update(dynamic_transition_contract=dynamic_transition_contract(),
                  source_identity=_dynamic_plain(state_tape.metadata['source_identity']), model_input=False)
    return result


# Explicit full-day direction candidate. Existing dynamic/native APIs above retain
# their numerical identities, defaults and five native queries unchanged.
DIRECTION_PATH_TARGET_SCHEMA = 'gx1_native_m5_direction_full_day_targets_v1'
DIRECTION_PATH_DESIGN_SHA256 = 'ffa48b57a5c6bfad7d836249c58d9f8f3e9fa1086d0ba5bd6adb7e313932d703'
DIRECTION_PATH_STATE_HORIZONS = tuple(range(5, 1441, 5))
DIRECTION_PATH_HAZARD_HORIZONS = tuple(range(5, 1441, 5))
DIRECTION_PATH_INCREMENT_HORIZONS = tuple(range(5, 1441, 5))
DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES = tuple(
    DIRECTION_PATH_STATE_HORIZONS.index(h) for h in DYNAMIC_TRANSITION_HORIZONS)
DIRECTION_PATH_NATIVE_HAZARD_QUERY_INDICES = tuple(
    DIRECTION_PATH_HAZARD_HORIZONS.index(h) for h in DYNAMIC_TRANSITION_HORIZONS)
DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS = 4096
DIRECTION_PATH_ARRAY_DTYPES = {
    'issue_ns': '<i8', 'source_rows': '<i8', 'endpoint_source_rows': '<i8',
    'state_activity': '|b1', 'state_activity_known': '|b1',
    'state_up': '|b1', 'state_direction_known': '|b1',
    'first_event_observed': '|b1', 'first_event_time_ns': '<i8',
    'first_event_source_rows': '<i8', 'first_event_id': '|S64',
    'risk_known_through_ns': '<i8', 'issue_direction_known': '|b1',
    'current_activity': '|b1', 'current_activity_known': '|b1',
    'current_up': '|b1', 'current_direction_known': '|b1',
    'current_increment_sign': '|i1', 'current_increment_known': '|b1',
    'increment_sign': '|i1', 'increment_known': '|b1', 'increment_move_price': '<f8'}


def direction_path_target_contract():
    """Pure sealed semantic/layout identity; never reads a design or payload."""
    value = {
        'schema_version': DIRECTION_PATH_TARGET_SCHEMA,
        'design_sha256': DIRECTION_PATH_DESIGN_SHA256,
        'state_contract_sha256': dynamic_transition_contract()['contract_sha256'],
        'timeframes': list(TIMEFRAMES),
        'state_horizon_minutes': list(DIRECTION_PATH_STATE_HORIZONS),
        'hazard_horizon_minutes': list(DIRECTION_PATH_HAZARD_HORIZONS),
        'increment_horizon_minutes': list(DIRECTION_PATH_INCREMENT_HORIZONS),
        'native_state_query_indices': list(DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES),
        'native_hazard_query_indices': list(DIRECTION_PATH_NATIVE_HAZARD_QUERY_INDICES),
        'compact_array_dtypes': dict(DIRECTION_PATH_ARRAY_DTYPES),
        'state': 'unchanged_causal_fullstate_snapshots_at_exact_future_M5_closes_no_FSM_rebuild',
        'state_shape': f'N_{len(TIMEFRAMES)}_{len(DIRECTION_PATH_STATE_HORIZONS)}',
        'endpoint_source_rows': f'N_{len(DIRECTION_PATH_STATE_HORIZONS)}_original_native_source_row_minus1_absent_or_immature',
        'first_event': 'first_real_confirmed_opposite_after_issue_in_same_FSM_segment_once_N_5',
        'risk': 'known_through_min_1440_fold_exclusive_gap_ATRreset_or_source_tail_minus1_unknown_issue_mode',
        'hazard': 'event_bin_included_observed_at_risk_bins_only_stop_after_first_event_declared_closure_excused',
        'hazard_truth_shape': 'selected_rows_5_288_only_never_whole_TRAIN',
        'hazard_max_chunk_rows': DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS,
        'projection_max_chunk_rows': DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS,
        'increment': 'exact_C_issue_plus_h_minus_C_issue_plus_h_minus5_no_ATR',
        'increment_class_order': ['DOWN', 'NEUTRAL', 'UP'],
        'unknown_increment': 'sign0_knownFalse_moveNaN_never_observed_zero_or_FLAT',
        'known_zero': 'sign0_knownTrue_move0_NEUTRAL_not_automatic_market_FLAT',
        'current_increment': 'same_exact_adjacent_5minute_close_comparison_ending_at_issue',
        'source_and_original_state_facts_preserved': True,
        'target_metadata_as_model_input': False,
        'global_joint_price_path_law_claimed': False,
        'training_or_trade_authority': False}
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {**value, 'contract_sha256': hashlib.sha256(raw).hexdigest()}


def _direction_path_shape(name, rows):
    if name in ('issue_ns', 'source_rows', 'current_increment_sign', 'current_increment_known'):
        return (rows,)
    if name == 'endpoint_source_rows':
        return (rows, len(DIRECTION_PATH_STATE_HORIZONS))
    if name.startswith('state_'):
        return (rows, len(TIMEFRAMES), len(DIRECTION_PATH_STATE_HORIZONS))
    if name.startswith('increment_'):
        return (rows, len(DIRECTION_PATH_INCREMENT_HORIZONS))
    return (rows, len(TIMEFRAMES))


def _direction_path_headers(arrays):
    _need(type(arrays) is dict and set(arrays) == set(DIRECTION_PATH_ARRAY_DTYPES),
          'DIRECTION_PATH_COMPACT22_KEYS')
    issue = arrays['issue_ns']
    _need(isinstance(issue, np.ndarray) and issue.ndim == 1 and len(issue) > 0,
          'DIRECTION_PATH_ISSUES')
    n = len(issue)
    for name, dtype in DIRECTION_PATH_ARRAY_DTYPES.items():
        a = arrays[name]
        _need(isinstance(a, np.ndarray) and a.dtype.str == dtype
              and a.shape == _direction_path_shape(name, n),
              'DIRECTION_PATH_ARRAY_HEADER:' + name)
    return n


def project_direction_path_targets(native_tape, states, issue_ns, *,
                                   fold_upper_ns, max_rows=None):
    """Project compact future truth from the supplied authentic fullstate tape.

    No state machine, ATR, feature, input normalization or fit is regenerated.
    Raw source rows are identities rather than positions in this prefix.
    """
    _need(isinstance(native_tape, NativeM5Targets)
          and isinstance(states, NativeDynamicTransitionTape)
          and type(fold_upper_ns) is int and 0 < fold_upper_ns <= native_tape.cutoff_ns
          <= int(pd.Timestamp(dynamic_transition_contract()['native_TEST_read_end_exclusive']).value)
          and fold_upper_ns % TICK_NS == 0
          and _dynamic_plain(states.metadata['contract']) == dynamic_transition_contract()
          and _dynamic_plain(states.metadata['source_identity']) == _dynamic_source_identity(native_tape),
          'DIRECTION_PATH_AUTHENTIC_FULLSTATE')
    _need(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64
          and issue_ns.ndim == 1 and len(issue_ns) > 0
          and np.all(np.diff(issue_ns) > 0) and np.all(issue_ns > 0)
          and np.all(issue_ns % TICK_NS == 0) and np.all(issue_ns < fold_upper_ns)
          and np.all(issue_ns <= np.iinfo(np.int64).max - DIRECTION_PATH_HAZARD_HORIZONS[-1]*60_000_000_000),
          'DIRECTION_PATH_ISSUE_AXIS')
    _need(max_rows is None or type(max_rows) is int and 0 < len(issue_ns) <= max_rows,
          'DIRECTION_PATH_ROW_BOUND')
    _need(len(issue_ns) <= DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS,
          'DIRECTION_PATH_PROJECTION_CHUNK_BOUND')
    clock, source, prices = native_tape.issue_ns, native_tape.source_row, native_tape.ohlc
    a = states.arrays; n = len(issue_ns); width = len(clock)
    _need(width > 0 and clock.dtype == source.dtype == np.int64
          and clock.shape == source.shape == (width,) and np.all(np.diff(clock) > 0)
          and np.all(clock < native_tape.cutoff_ns) and np.all(clock % TICK_NS == 0)
          and np.all(np.diff(source) > 0) and np.all(source >= 0)
          and prices.dtype == np.float64 and prices.shape == (width, 4)
          and np.isfinite(prices).all()
          and np.array_equal(a['close_ns'], clock) and np.array_equal(a['source_rows'], source),
          'DIRECTION_PATH_SOURCE_AXIS')
    for name, dtype in (('activity', np.bool_), ('activity_known', np.bool_),
                        ('direction', np.int8), ('direction_known', np.bool_),
                        ('real_reversal', np.bool_), ('reversal_from', np.int8),
                        ('segment_id', np.int64), ('segment_risk_end_ns', np.int64),
                        ('atr_available_ns', np.int64), ('anchor_atr_available_ns', np.int64)):
        _need(a[name].dtype == dtype and a[name].shape == (width, len(TIMEFRAMES)),
              'DIRECTION_PATH_FULLSTATE_HEADER:' + name)
    _need(a['reversal_id'].dtype == np.dtype('S64') and a['reversal_id'].shape == (width, len(TIMEFRAMES)),
          'DIRECTION_PATH_EVENT_ID_HEADER')
    pos = np.searchsorted(clock, issue_ns)
    _need(np.all(pos < width) and np.array_equal(clock[pos], issue_ns),
          'DIRECTION_PATH_EXACT_ISSUES')
    current_known = a['direction_known'][pos]
    _need(np.all(a['atr_available_ns'][pos] <= issue_ns[:, None])
          and np.all(a['anchor_atr_available_ns'][pos] <= issue_ns[:, None]),
          'DIRECTION_PATH_CURRENT_CAUSAL_AVAILABILITY')
    out = {}
    for name, dtype in DIRECTION_PATH_ARRAY_DTYPES.items():
        shape = _direction_path_shape(name, n)
        if name == 'increment_move_price':
            out[name] = np.full(shape, np.nan, dtype=dtype)
        elif dtype == '<i8' and name not in ('issue_ns', 'source_rows'):
            out[name] = np.full(shape, -1, dtype=dtype)
        else:
            out[name] = np.zeros(shape, dtype=dtype)
    out['issue_ns'] = issue_ns.copy(); out['source_rows'] = source[pos].copy()
    for dest, origin in (('current_activity', 'activity'),
                         ('current_activity_known', 'activity_known'),
                         ('current_direction_known', 'direction_known')):
        out[dest] = a[origin][pos].copy()
    out['current_up'] = current_known & (a['direction'][pos] == 1)
    out['issue_direction_known'] = current_known.copy()
    for k, lead in enumerate(DIRECTION_PATH_STATE_HORIZONS):
        endpoint = issue_ns + lead*60_000_000_000
        at = np.searchsorted(clock, endpoint); safe = np.minimum(at, width-1)
        observed = (endpoint < fold_upper_ns) & (at < width) & (clock[safe] == endpoint)
        out['endpoint_source_rows'][observed, k] = source[safe[observed]]
        for dest, origin in (('state_activity', 'activity'),
                             ('state_activity_known', 'activity_known'),
                             ('state_direction_known', 'direction_known')):
            out[dest][observed, :, k] = a[origin][safe[observed]]
        out['state_up'][observed, :, k] = (
            a['direction_known'][safe[observed]] & (a['direction'][safe[observed]] == 1))
    # Exact neighbouring source closes, including the observed current interval.
    previous_time = issue_ns - TICK_NS
    previous = np.searchsorted(clock, previous_time); safe = np.minimum(previous, width-1)
    known = (previous < width) & (clock[safe] == previous_time)
    delta = prices[pos[known], 3] - prices[safe[known], 3]
    out['current_increment_known'] = known
    out['current_increment_sign'][known] = np.sign(delta).astype(np.int8)
    for k, lead in enumerate(DIRECTION_PATH_INCREMENT_HORIZONS):
        right_time = issue_ns + lead*60_000_000_000
        left_time = right_time - TICK_NS
        right = np.searchsorted(clock, right_time); left = np.searchsorted(clock, left_time)
        sr, sl = np.minimum(right, width-1), np.minimum(left, width-1)
        known = ((right_time < fold_upper_ns) & (right < width) & (left < width)
                 & (clock[sr] == right_time) & (clock[sl] == left_time))
        delta = prices[sr[known], 3] - prices[sl[known], 3]
        out['increment_known'][:, k] = known
        out['increment_move_price'][known, k] = delta
        out['increment_sign'][known, k] = np.sign(delta).astype(np.int8)
    # A scalar risk limit per issue/TF is enough for the entire 288-bin law.
    limit = np.minimum(issue_ns + DIRECTION_PATH_HAZARD_HORIZONS[-1]*60_000_000_000, fold_upper_ns-TICK_NS)
    tail_limit = limit.copy()
    for i in np.flatnonzero(limit > clock[-1]):
        missing = _dynamic_missing_start(int(clock[-1]), int(limit[i]), terminal_missing=True)
        if missing >= 0:
            tail_limit[i] = missing
    for j in range(len(TIMEFRAMES)):
        risk = tail_limit.copy(); segment_end = a['segment_risk_end_ns'][pos, j]
        broken = (segment_end >= 0) & (segment_end < risk)
        risk[broken] = segment_end[broken]
        known = current_known[:, j]
        out['risk_known_through_ns'][known, j] = risk[known]
        events = np.flatnonzero(a['real_reversal'][:, j])
        if not len(events):
            continue
        times = clock[events]; next_event = np.searchsorted(times, issue_ns, side='right')
        event = events[np.minimum(next_event, len(events)-1)]
        positive = (known & (next_event < len(events)) & (clock[event] <= risk)
                    & (a['segment_id'][event, j] == a['segment_id'][pos, j]))
        _need(np.all(a['reversal_from'][event[positive], j] == a['direction'][pos[positive], j]),
              'DIRECTION_PATH_TRUE_FIRST_OPPOSITE')
        out['first_event_observed'][:, j] = positive
        out['first_event_time_ns'][positive, j] = clock[event[positive]]
        out['first_event_source_rows'][positive, j] = source[event[positive]]
        out['first_event_id'][positive, j] = a['reversal_id'][event[positive], j]
    _direction_path_headers(out)
    return {key: _owned(value) for key, value in out.items()}


def direction_path_hazard_truth(arrays, row_selection=None):
    """Materialize at most 4096 selected rows; never allocate TRAIN x5x288."""
    n = _direction_path_headers(arrays)
    if row_selection is None:
        _need(n <= DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS, 'DIRECTION_PATH_HAZARD_CHUNK_REQUIRED')
        take = np.arange(n, dtype=np.int64)
    elif isinstance(row_selection, slice):
        take = np.arange(*row_selection.indices(n), dtype=np.int64)
    else:
        take = np.asarray(row_selection)
        _need(take.dtype == np.int64 and take.ndim == 1,
              'DIRECTION_PATH_HAZARD_SELECTION')
    _need(len(take) <= DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS
          and np.all((take >= 0) & (take < n)) and len(np.unique(take)) == len(take),
          'DIRECTION_PATH_HAZARD_CHUNK_BOUND')
    issue = arrays['issue_ns'][take]
    known = arrays['issue_direction_known'][take]
    through = arrays['risk_known_through_ns'][take]
    observed = arrays['first_event_observed'][take]
    event_time = arrays['first_event_time_ns'][take]
    _need(np.all(known | (through == -1)) and np.all(~known | (through >= issue[:, None]))
          and np.all(~observed | (known & (event_time > issue[:, None]) & (event_time <= through)))
          and np.all(event_time[~observed] == -1)
          and np.all(arrays['first_event_source_rows'][take][~observed] == -1)
          and np.all(arrays['first_event_id'][take][~observed] == b'')
          and np.all(arrays['first_event_id'][take][observed] != b'')
          and np.all((event_time[observed]-np.broadcast_to(issue[:, None], observed.shape)[observed]) % TICK_NS == 0),
          'DIRECTION_PATH_HAZARD_COMPACT_DOMAIN')
    endpoints = issue[:, None, None] + np.asarray(DIRECTION_PATH_HAZARD_HORIZONS, np.int64)[None, None, :]*60_000_000_000
    risk = (known[:, :, None] & (endpoints <= through[:, :, None])
            & (~observed[:, :, None] | (endpoints <= event_time[:, :, None])))
    event = observed[:, :, None] & (endpoints == event_time[:, :, None]) & risk
    _need(np.all(~event | risk) and np.all(event.sum(axis=2) == observed.astype(np.int64)),
          'DIRECTION_PATH_HAZARD_EVENT_IN_RISK')
    return {'hazard_risk': _owned(risk), 'hazard_event': _owned(event)}
