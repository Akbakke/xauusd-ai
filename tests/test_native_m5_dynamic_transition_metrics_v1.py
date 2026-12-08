"""Independent finite examples for the dynamic forecast/turn score contract."""
import copy
import json
import math

import numpy as np
import pytest

from gx1.audit.native_ta_feature_evidence_v1 import (
    dynamic_transition_acceptance,
    dynamic_transition_score_sums,
)
from gx1.contracts.market_state_native_m5_targets_v1 import dynamic_transition_contract
from gx1.contracts.market_state_ta_integrated_objective_v1 import (
    DYNAMIC_PRIOR_FITTED_STATUS, DYNAMIC_PRIOR_UNFITTED_STATUS)

TICK = 300_000_000_000
HORIZONS = np.asarray([5, 15, 60, 240, 1440], np.int64)
KEYS = ('dynamic_activity_logits', 'dynamic_quiet_direction_logits',
        'dynamic_active_direction_logits', 'first_turn_logits')
_DEFAULT_TRAIN_SUPPORT = object()


def fixture():
    issues = 1_609_459_200_000_000_000 + np.arange(6, dtype=np.int64) * TICK
    expand = lambda value, dtype: np.broadcast_to(np.asarray(value, dtype=dtype)[:, None], (6, 5)).copy()
    endpoint = issues[:, None] + HORIZONS[None] * 60_000_000_000
    truth = {'issue_ns': issues,
        'state_activity': expand([1, 0, 0, 1, 1, 1], bool),
        'state_activity_known': np.ones((6, 5), bool),
        'state_direction': expand([1, -1, -1, 1, -1, -1], np.int8),
        'state_direction_known': np.ones((6, 5), bool),
        'current_activity': expand([1, 0, 1, 0, 1, 1], bool),
        'current_activity_known': np.ones((6, 5), bool),
        'current_direction': expand([-1, -1, 1, 1, -1, -1], np.int8),
        'current_direction_known': np.ones((6, 5), bool),
        'current_available_ns': np.broadcast_to(issues[:, None], (6, 5)).copy(),
        'current_atr_available_ns': np.broadcast_to(issues[:, None], (6, 5)).copy(),
        'current_anchor_atr_available_ns': np.broadcast_to((issues - TICK)[:, None], (6, 5)).copy(),
        'current_segment_id': np.zeros((6, 5), np.int64),
        'target_segment_id': np.zeros((6, 5), np.int64),
        'endpoint_ns': endpoint, 'endpoint_observed': np.ones((6, 5), bool),
        'first_turn': expand([1, 0, 1, 0, 1, 1], bool),
        'first_turn_known': np.ones((6, 5), bool),
        'first_turn_ns': np.full((6, 5), -1, np.int64),
        'first_turn_id': np.full((6, 5), b'', dtype='S64'),
        'first_turn_risk_end_ns': endpoint.copy(),
        'first_turn_censor_reason': np.zeros((6, 5), np.uint8),
        'reversal_count': expand([1, 0, 1, 0, 2, 2], np.int64),
        'reversal_count_known': np.ones((6, 5), bool)}
    for j in range(5):
        for row in (0, 2, 4, 5):
            time = issues[row] + TICK
            name = 'event-' + str(row) + '-' + str(j)
            if j and row in (4, 5):
                time = issues[5] + TICK
                name = 'shared-event-' + str(j)
            truth['first_turn_ns'][row, j] = time
            truth['first_turn_id'][row, j] = name.encode()
    model = {key: np.zeros((6, 5), np.float32) for key in KEYS}
    refs = {'own_INITIAL_F32': copy.deepcopy(model),
            'frozen_TRAIN_F64': {key: value.astype(np.float64) for key, value in model.items()}}
    upper = int(endpoint.max() + TICK)
    return model, truth, refs, upper


def score(model=None, truth=None, references=None, upper=None, train_support_status=_DEFAULT_TRAIN_SUPPORT):
    defaults = fixture()
    return dynamic_transition_score_sums(
        model_output=defaults[0] if model is None else model,
        truth=defaults[1] if truth is None else truth,
        reference_outputs=defaults[2] if references is None else references,
        fold_upper_ns=defaults[3] if upper is None else upper,
        target_contract=dynamic_transition_contract(),
        train_support_status=({key: [DYNAMIC_PRIOR_FITTED_STATUS] * 5 for key in KEYS}
            if train_support_status is _DEFAULT_TRAIN_SUPPORT else train_support_status))


def test_uniform_four_state_probability_and_known_counts_closed_form():
    result = score()
    for tf in ('M5', 'M15', 'H1', 'H4', 'D1'):
        cell = result['references']['model']['per_tf'][tf]
        assert cell['state4']['known_count'] == 6
        assert cell['state4']['NLL_sum'] == pytest.approx(6 * math.log(4))
        assert cell['state4']['Brier_sum'] == pytest.approx(6 * 0.75)
        assert cell['state4']['unresolved_count'] == 6
        assert cell['first_turn']['NLL_sum'] == pytest.approx(6 * math.log(2))
        assert cell['first_turn']['Brier_sum'] == pytest.approx(1.5)
        assert cell['first_turn']['positive_count'] == 4
        assert cell['first_turn']['negative_count'] == 2
        assert cell['first_turn']['unresolved_count'] == 6
        assert cell['first_turn']['TP'] == 0
        assert cell['first_turn']['FN'] == 4
        assert cell['first_turn']['AUC'] == 0.5


def test_quiet_direction_is_scored_and_market_flat_does_not_impute_mode():
    model, truth, refs, upper = fixture()
    truth['state_direction_known'][1] = False
    truth['state_direction'][1] = 0
    result = score(model, truth, refs, upper)
    cell = result['references']['model']['per_tf']['M5']
    assert cell['state4']['known_count'] == 5
    assert cell['state3']['known_count'] == 6
    assert cell['quiet_direction']['known_count'] == 1
    assert cell['quiet_direction']['positive_count'] == 0
    assert cell['mode']['known_count'] == 5


def test_partial_activity_and_partial_mode_have_partition_scores():
    model, truth, refs, upper = fixture()
    truth['state_activity_known'][0] = False
    truth['state_direction_known'][1] = False
    truth['state_direction'][1] = 0
    result = score(model, truth, refs, upper)
    cell = result['references']['model']['per_tf']['M5']['state_coarsened']
    assert cell['known_count'] == 6
    assert cell['full4_count'] == 4
    assert cell['activity_only_count'] == 1
    assert cell['direction_only_count'] == 1
    assert cell['NLL_sum'] == pytest.approx(10 * math.log(2))
    assert cell['Brier_sum'] == pytest.approx(4.0)


def test_all_unknown_remains_unknown_and_serializes_without_nan():
    model, truth, refs, upper = fixture()
    for key in ('state_activity_known', 'state_direction_known', 'first_turn_known',
                'current_activity_known', 'current_direction_known', 'reversal_count_known'):
        truth[key][:] = False
    truth['state_direction'][:] = 0
    truth['current_direction'][:] = 0
    truth['current_available_ns'][:] = -1
    truth['current_atr_available_ns'][:] = -1
    truth['current_anchor_atr_available_ns'][:] = -1
    truth['first_turn_ns'][:] = -1
    truth['first_turn_id'][:] = b''
    truth['first_turn_risk_end_ns'][:] = truth['issue_ns'][:, None]
    result = score(model, truth, refs, upper)
    cell = result['references']['model']['per_tf']['M5']
    assert cell['state_coarsened']['known_count'] == 0
    assert cell['state_coarsened']['NLL'] is None
    assert cell['first_turn']['AUC'] is None
    assert dynamic_transition_acceptance(result)['status'] == 'UNKNOWN_NOT_QUALIFIED'
    json.dumps(result, allow_nan=False)


def test_deterministic_persistence_reports_infinite_nll_without_json_infinity():
    result = score()
    for tf in ('M5', 'M15', 'H1', 'H4', 'D1'):
        cell = result['references']['persistence']['per_tf'][tf]
        assert cell['state_coarsened']['NLL_status'] == 'POSITIVE_INFINITY'
        assert cell['state_coarsened']['NLL'] is None
        assert cell['state_coarsened']['zero_assigned_probability_error_count'] == 3
        assert cell['state_coarsened']['Brier_sum'] == 6.0
        assert cell['first_turn']['zero_assigned_probability_error_count'] == 4
        assert cell['first_turn']['Brier_sum'] == 4.0
    json.dumps(result, allow_nan=False)


def test_first_event_is_not_erased_when_endpoint_returns_to_original_mode():
    result = score()
    for tf in ('M5', 'M15', 'H1', 'H4', 'D1'):
        cell = result['references']['model']['per_tf'][tf]
        assert cell['mode_first_event_diagnostic']['observed_first_event_with_endpoint_return_mode_count'] == 2
        assert cell['mode_first_event_diagnostic']['known_multiple_reversal_endpoint_return_mode_count'] == 2
        assert cell['first_turn']['positive_count'] == 4


def test_unique_event_capture_uses_earliest_eligible_alert_not_largest_logit():
    model, truth, refs, upper = fixture()
    model['first_turn_logits'][:] = -2
    model['first_turn_logits'][4] = 1
    model['first_turn_logits'][5] = 5
    result = score(model, truth, refs, upper)
    capture = result['references']['model']['per_tf']['M15']['event_capture']
    assert capture['all_known_actual_first_turn_events'] == 3
    assert capture['eligible_actual_first_turn_events'] == 3
    assert capture['captured_actual_first_turn_events'] == 1
    assert capture['missed_eligible_actual_first_turn_events'] == 2
    event = next(row for row in capture['records'] if row['first_turn_id'] == 'shared-event-1')
    assert event['earliest_captured_issue_ns'] == int(truth['issue_ns'][4])
    assert event['lead_to_confirmation_ns'] == 2 * TICK
    assert event['lead_to_confirmation_ns'] != TICK


def test_false_alert_counts_are_known_windows_not_fabricated_market_events():
    model, truth, refs, upper = fixture()
    model['first_turn_logits'][:] = -2
    model['first_turn_logits'][1] = 2
    result = score(model, truth, refs, upper)
    cell = result['references']['model']['per_tf']['H1']
    assert cell['first_turn']['FP'] == 1
    assert cell['event_capture']['false_positive_known_issue_windows'] == 1
    assert cell['event_capture']['unique_false_positive_endpoint_windows'] == 1
    assert cell['first_turn']['FN'] == 4


def test_same_segment_and_cross_gap_transitions_are_separate():
    model, truth, refs, upper = fixture()
    truth['target_segment_id'][1] = 1
    truth['target_segment_id'][3] = 2
    truth['first_turn_known'][[1, 3]] = False
    truth['first_turn_risk_end_ns'][[1, 3]] = truth['issue_ns'][[1, 3], None]
    result = score(model, truth, refs, upper)
    tables = result['references']['model']['per_tf']['H4']['transitions']
    assert tables['same_segment']['known_count'] == 4
    assert tables['cross_gap']['known_count'] == 2
    assert tables['unresolved_segment']['known_count'] == 0
    assert sum(map(sum, tables['same_segment']['true_current_by_future'])) == 4


def test_distinct_endpoint_states_are_not_collapsed_by_shared_first_event_id():
    model, truth, refs, upper = fixture()
    truth['state_direction'][4, 1] = 1
    result = score(model, truth, refs, upper)
    cell = result['references']['model']['per_tf']['M15']
    assert cell['state4']['unique_endpoint_count'] == 6
    assert cell['event_capture']['all_known_actual_first_turn_events'] == 3
    assert cell['state4']['known_count'] == 6


@pytest.mark.parametrize('key', ['current_available_ns', 'current_atr_available_ns',
                                 'current_anchor_atr_available_ns'])
def test_future_current_metadata_is_rejected(key):
    model, truth, refs, upper = fixture()
    truth[key][0, 0] = truth['issue_ns'][0] + TICK
    with pytest.raises(ValueError, match='NO_FUTURE_CURRENT'):
        score(model, truth, refs, upper)


def test_immature_state_and_backdated_first_confirmation_are_rejected():
    model, truth, refs, upper = fixture()
    with pytest.raises(ValueError, match='STATE_MATURITY'):
        score(model, truth, refs, int(truth['endpoint_ns'][0, -1]))
    truth['first_turn_ns'][0, 0] = truth['issue_ns'][0]
    with pytest.raises(ValueError, match='FIRST_EVENT_CLOCK'):
        score(model, truth, refs, upper)


def test_single_class_event_auc_is_unknown_not_fabricated_half():
    model, truth, refs, upper = fixture()
    truth['first_turn_known'][[1, 3]] = False
    truth['first_turn_risk_end_ns'][[1, 3]] = truth['issue_ns'][[1, 3], None]
    result = score(model, truth, refs, upper)
    cell = result['references']['model']['per_tf']['D1']['first_turn']
    assert cell['positive_count'] == 4
    assert cell['negative_count'] == 0
    assert cell['AUC'] is None
    assert 'D1:first_turn_AUC_above_half' in dynamic_transition_acceptance(result)['unsupported_checks']


def test_predeclared_acceptance_uses_finite_references_and_matched_persistence():
    model, truth, refs, upper = fixture()
    direction_up = truth['state_direction'] == 1
    model['dynamic_activity_logits'][:] = np.where(truth['state_activity'], 2, -2)
    model['dynamic_quiet_direction_logits'][:] = np.where(direction_up, 2, -2)
    model['dynamic_active_direction_logits'][:] = np.where(direction_up, 2, -2)
    model['first_turn_logits'][:] = np.where(truth['first_turn'], 2, -2)
    result = score(model, truth, refs, upper)
    accepted = dynamic_transition_acceptance(result)
    assert accepted['status'] == 'PASS_BOUNDED_PREDICTIVE_CRITERIA'
    assert accepted['parent50_acceptance_required_separately'] is True
    assert accepted['economic_edge_or_trading_authority'] is False
    assert not accepted['failed_checks']
    assert not accepted['unsupported_checks']



def test_positive_event_before_cutoff_does_not_override_strict_endpoint_maturity():
    model, truth, refs, _ = fixture()
    upper = int(truth['endpoint_ns'][0, -1])
    immature = truth['endpoint_ns'] >= upper
    truth['state_activity_known'][immature] = False
    truth['state_activity'][immature] = False
    truth['state_direction_known'][immature] = False
    truth['state_direction'][immature] = 0
    truth['endpoint_observed'][immature] = False
    truth['first_turn_known'][immature] = False
    truth['first_turn'][immature] = False
    truth['first_turn_ns'][immature] = -1
    truth['first_turn_id'][immature] = b''
    truth['first_turn_risk_end_ns'][:] = np.minimum(truth['endpoint_ns'], upper - TICK)
    truth['first_turn_known'][0, -1] = True
    truth['first_turn'][0, -1] = True
    truth['first_turn_ns'][0, -1] = truth['issue_ns'][0] + TICK
    truth['first_turn_id'][0, -1] = b'immature-positive'
    with pytest.raises(ValueError, match='FIRST_EVENT_CLOCK'):
        score(model, truth, refs, upper)

def _perfect_dynamic_logits(model, truth):
    up = truth['state_direction'] == 1
    model['dynamic_activity_logits'][:] = np.where(truth['state_activity'], 2, -2)
    model['dynamic_quiet_direction_logits'][:] = np.where(up, 2, -2)
    model['dynamic_active_direction_logits'][:] = np.where(up, 2, -2)
    model['first_turn_logits'][:] = np.where(truth['first_turn'], 2, -2)


def test_omitted_train_support_keeps_numeric_scores_but_cannot_qualify_full_scope():
    model, truth, refs, upper = fixture()
    _perfect_dynamic_logits(model, truth)
    fitted = score(model, truth, refs, upper)
    unknown = score(model, truth, refs, upper, train_support_status=None)
    for tf in ('M5', 'M15', 'H1', 'H4', 'D1'):
        for name in ('state_coarsened', 'state4', 'state3', 'first_turn'):
            a = fitted['references']['model']['per_tf'][tf][name]
            b = unknown['references']['model']['per_tf'][tf][name]
            for field in ('known_count', 'NLL_sum', 'Brier_sum', 'NLL', 'Brier'):
                assert a[field] == b[field]
    accepted = dynamic_transition_acceptance(unknown)
    assert accepted['numeric_criteria_status'] == 'PASS_BOUNDED_PREDICTIVE_CRITERIA'
    assert accepted['status'] == 'UNKNOWN_NOT_QUALIFIED'
    assert accepted['full_requested_scope_qualified'] is False
    assert unknown['train_support']['provided'] is False
    assert accepted['TRAIN_support_complete'] is False


def test_unfitted_train_quiet_is_reference_only_even_with_observed_dev_quiet():
    model, truth, refs, upper = fixture()
    _perfect_dynamic_logits(model, truth)
    support = {key: [DYNAMIC_PRIOR_FITTED_STATUS] * 5 for key in KEYS}
    support['dynamic_quiet_direction_logits'][4] = DYNAMIC_PRIOR_UNFITTED_STATUS
    before = json.dumps(support, sort_keys=True)
    result = score(model, truth, refs, upper, train_support_status=support)
    assert json.dumps(support, sort_keys=True) == before
    d1 = result['references']['model']['per_tf']['D1']
    assert d1['quiet_direction']['known_count'] == 2
    assert d1['quiet_direction']['NLL'] is not None
    assert d1['quiet_direction']['TRAIN_support_complete'] is False
    assert d1['quiet_direction']['reference_only_due_to_unfitted_TRAIN_component'] is True
    assert d1['state4']['TRAIN_support_complete'] is False
    assert d1['state3']['TRAIN_support_complete'] is True
    assert d1['active_direction']['TRAIN_support_complete'] is True
    assert d1['first_turn']['TRAIN_support_complete'] is True
    accepted = dynamic_transition_acceptance(result)
    assert accepted['numeric_criteria_status'] == 'PASS_BOUNDED_PREDICTIVE_CRITERIA'
    assert accepted['status'] == 'UNKNOWN_NOT_QUALIFIED'
    assert accepted['full_requested_scope_qualified'] is False
    assert accepted['qualified_scopes']['D1']['state_coarsened']['qualified'] is False
    assert accepted['qualified_scopes']['D1']['first_turn']['qualified'] is True
    assert accepted['full4_state_support_complete_by_tf']['D1'] is False
    assert any('D1:dynamic_quiet_direction_logits:' in item
               for item in accepted['unsupported_TRAIN_support_checks'])
    assert not accepted['failed_checks']


def test_zero_observed_quiet_is_not_created_or_erased_by_support_metadata():
    model, truth, refs, upper = fixture()
    truth['state_activity'][:, 4] = True
    support = {key: [DYNAMIC_PRIOR_FITTED_STATUS] * 5 for key in KEYS}
    support['dynamic_quiet_direction_logits'][4] = DYNAMIC_PRIOR_UNFITTED_STATUS
    result = score(model, truth, refs, upper, train_support_status=support)
    d1 = result['references']['model']['per_tf']['D1']
    assert d1['quiet_direction']['known_count'] == 0
    assert d1['quiet_direction']['NLL'] is None
    assert d1['quiet_direction']['TRAIN_support_complete'] is False
    assert d1['active_direction']['known_count'] == 6
    assert d1['state4']['known_count'] == 6
    assert d1['state_coarsened']['known_count'] == 6
    assert result['rows'] == 6
    assert result['all_issues_preserved'] is True
    assert not dynamic_transition_acceptance(result)['full_requested_scope_qualified']


def test_bad_frozen_train_support_metadata_fails_closed():
    for mutation in ('missing_key', 'wrong_length', 'invented_status', 'unfitted_other_head'):
        support = {key: [DYNAMIC_PRIOR_FITTED_STATUS] * 5 for key in KEYS}
        if mutation == 'missing_key':
            support.pop('dynamic_quiet_direction_logits')
        elif mutation == 'wrong_length':
            support['dynamic_quiet_direction_logits'] = [DYNAMIC_PRIOR_FITTED_STATUS] * 4
        elif mutation == 'invented_status':
            support['dynamic_quiet_direction_logits'][4] = 'ASSUMED_FITTED'
        else:
            support['dynamic_activity_logits'][4] = DYNAMIC_PRIOR_UNFITTED_STATUS
        with pytest.raises(ValueError, match='DYNAMIC_TRAIN_SUPPORT'):
            score(train_support_status=support)


def test_legacy_score_without_support_record_cannot_recover_full_scope_pass():
    model, truth, refs, upper = fixture()
    _perfect_dynamic_logits(model, truth)
    result = score(model, truth, refs, upper)
    del result['train_support']
    accepted = dynamic_transition_acceptance(result)
    assert accepted['numeric_criteria_status'] == 'PASS_BOUNDED_PREDICTIVE_CRITERIA'
    assert accepted['status'] == 'UNKNOWN_NOT_QUALIFIED'
    assert accepted['full_requested_scope_qualified'] is False


def test_unfitted_uniform_reference_cannot_be_replaced_by_nonuniform_prior():
    model, truth, refs, upper = fixture()
    support = {key: [DYNAMIC_PRIOR_FITTED_STATUS] * 5 for key in KEYS}
    support['dynamic_quiet_direction_logits'][4] = DYNAMIC_PRIOR_UNFITTED_STATUS
    refs['frozen_TRAIN_F64']['dynamic_quiet_direction_logits'][:, 4] = 0.25
    with pytest.raises(ValueError, match='DYNAMIC_UNFITTED_REFERENCE_UNIFORM'):
        score(model, truth, refs, upper, train_support_status=support)
