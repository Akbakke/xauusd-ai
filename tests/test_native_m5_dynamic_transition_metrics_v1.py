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


# The chronological candidate is scored independently of the legacy20 API.
def _direction_path_metrics_fixture():
    from tests.test_market_state_ta_integrated_objective_v1 import _direction_path_truth,_direction_path_metadata
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    truth=_direction_path_truth();task,stats,_=_direction_path_metadata(truth)
    output={k:np.zeros((len(truth['issue_ns']),*shape),np.float32)
        for k,shape in zip(objective.DIRECTION_PATH_LOGIT_KEYS,objective._DIRECTION_PATH_SHAPES)}
    return output,truth,task,stats


def _score_direction_path(output=None,truth=None,task=None,stats=None,chunk_rows=96):
    from gx1.audit.native_ta_feature_evidence_v1 import direction_path_score_sums
    defaults=_direction_path_metrics_fixture()
    return direction_path_score_sums(model_output=defaults[0] if output is None else output,
        direction_truth=defaults[1] if truth is None else truth,task_contract=defaults[2] if task is None else task,
        fit_statistics=defaults[3] if stats is None else stats,
        fold_upper_ns=(defaults[2] if task is None else task)['fit_cutoff_ns'],chunk_rows=chunk_rows)


def test_direction_path_scores_match_F64_loss_oracle_and_do_not_duplicate_native_views():
    import torch
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    output,truth,task,stats=_direction_path_metrics_fixture()
    scored=_score_direction_path(output,truth,task,stats)
    sums=objective.direction_path_loss_sums(model_output={k:torch.from_numpy(v.astype(np.float64)) for k,v in output.items()},
        direction_truth=truth,fold_upper_ns=task['fit_cutoff_ns'])
    raw=scored['references']['model']['new_objective']
    assert raw['numerator']==pytest.approx(float(sums['numerator']))
    assert raw['state_observations']==4*5*len(objective.DIRECTION_PATH_STATE_HORIZONS) and raw['hazard_risk_observations']==5*579 and raw['increment_observations']==4*len(objective.DIRECTION_PATH_INCREMENT_HORIZONS)
    assert raw['old50_not_included'] is True
    for j,tf in enumerate(('M5','M15','H1','H4','D1')):
        per_tf=scored['references']['model']['per_tf'][tf]
        assert per_tf['native20_diagnostic_query_minutes']==[5,15,60,240,1440][j]
        assert per_tf['native20_adds_training_observations'] is False
        assert len(per_tf['first_turn_hazard']['by_lead_minutes'])==288
    json.dumps(scored,allow_nan=False)


def test_direction_path_first_event_CDF_survives_return_mode_and_later_censor():
    from tests.test_market_state_ta_integrated_objective_v1 import _direction_path_metadata
    output,truth,_,_=_direction_path_metrics_fixture()
    # Row0 has a genuine turn at+5, followed by censor at+10; future mode can return.
    truth['risk_known_through_ns'][0]=truth['issue_ns'][0]+2*TICK
    truth['state_up'][0]=False;task,stats,_=_direction_path_metadata(truth)
    scored=_score_direction_path(output,truth,task,stats)
    q=scored['references']['model']['per_tf']['H1']['queries']['60']
    assert q['event_capture']['unique_eligible_event_count']==2
    assert q['first_turn_CDF']['known_count']==4
    assert q['current_to_future_state']['known_mode_continuation_count']>=1
    # Hazard event rows stop immediately at the first event, not the censor/endpoint.
    lead=scored['references']['model']['per_tf']['H1']['first_turn_hazard']['by_lead_minutes']
    assert lead['5']['risk_count']==4 and lead['10']['risk_count']==3 and lead['15']['risk_count']==2


def test_direction_path_chunking_keeps_global_AUC_event_dedup_and_calendar_sums():
    from tests.test_market_state_ta_integrated_objective_v1 import _direction_path_metadata
    output,truth,_,_=_direction_path_metrics_fixture()
    stamp=int(truth['issue_ns'][2]+TICK)
    truth['first_event_time_ns'][:2]=stamp;truth['first_event_source_rows'][:2]=3
    for j in range(5):truth['first_event_id'][:2,j]=f'shared-{j}'.encode()
    task,stats,_=_direction_path_metadata(truth)
    one=_score_direction_path(output,truth,task,stats,chunk_rows=1)
    whole=_score_direction_path(output,truth,task,stats,chunk_rows=96)
    for tf in ('M5','M15','H1','H4','D1'):
        a=one['references']['model']['per_tf'][tf]['queries']['15'];b=whole['references']['model']['per_tf'][tf]['queries']['15']
        assert a['event_capture']==b['event_capture'];assert a['event_capture']['unique_eligible_event_count']==1
        assert a['first_turn_CDF']['AUC']==b['first_turn_CDF']['AUC']
        assert a['first_turn_CDF']['NLL_sum']==pytest.approx(b['first_turn_CDF']['NLL_sum'])
        assert a['state_coarsened']['calendar_months']==b['state_coarsened']['calendar_months']
    assert one['references']['model']['new_objective']['numerator']==pytest.approx(whole['references']['model']['new_objective']['numerator'])


def test_direction_path_two_correct_opposite_legs_do_not_cancel_into_neutral():
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    output,truth,task,stats=_direction_path_metrics_fixture();nonzero=truth['increment_sign']!=0
    output[objective.DIRECTION_PATH_LOGIT_KEYS[4]][:]=np.where(nonzero,20.,-20.)
    output[objective.DIRECTION_PATH_LOGIT_KEYS[5]][:]=np.where(truth['increment_sign']>0,20.,-20.)
    scored=_score_direction_path(output,truth,task,stats)
    pairs=scored['references']['model']['rolling_two_leg_correctness']
    assert np.all(truth['increment_move_price'].sum(axis=-1)==0)
    assert pairs['UP_THEN_DOWN']['true_consecutive_leg_pairs']==4
    assert pairs['UP_THEN_DOWN']['both_legs_all_increments_correct']==4
    assert pairs['UP_THEN_DOWN']['exact_boundary_direction_correct']==4
    assert pairs['DOWN_THEN_UP']['true_consecutive_leg_pairs']==0


def test_direction_path_calibration_has_exact_ten_bins_and_preserves_known_neutral():
    scored=_score_direction_path();raw=scored['references']['model']['raw_increment_queries']
    assert raw['25']['known_count']==4
    cal=raw['25']['reliability_10_fixed_bins'];assert len(cal)==3 and all(len(c['bins'])==10 for c in cal)
    assert cal[1]['class']=='NEUTRAL' and cal[1]['bins'][5]['count']==4
    assert cal[1]['bins'][5]['observed_fraction']==1.
    assert raw['25']['confusion_true_by_prediction_with_unresolved'][1][1]==4
    phase=scored['references']['model']['per_tf']['M5']['queries']['5']['phase3']
    assert phase['class_order']==['DOWN','FLAT','UP']


def test_direction_path_unknown_increment_has_no_fabricated_neutral_and_N0_stays_unfitted():
    from tests.test_market_state_ta_integrated_objective_v1 import _direction_path_metadata
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    output,truth,_,_=_direction_path_metrics_fixture();truth['increment_known'][:]=False
    truth['increment_sign'][:]=0;truth['increment_move_price'][:]=np.nan;truth['state_activity'][:]=True
    task,stats,_=_direction_path_metadata(truth);scored=_score_direction_path(output,truth,task,stats)
    assert scored['references']['model']['raw_increment_queries']['5']['known_count']==0
    assert scored['references']['model']['raw_increment_queries']['5']['NLL'] is None
    assert scored['TRAIN_support']['all_requested_TRAIN_components_fitted'] is False
    assert scored['TRAIN_support']['unfitted_reference_only_cell_counts'][objective.DIRECTION_PATH_LOGIT_KEYS[1]]==5*len(objective.DIRECTION_PATH_STATE_HORIZONS)
    assert scored['TRAIN_support']['unfitted_reference_only_cell_counts'][objective.DIRECTION_PATH_LOGIT_KEYS[4]]==len(objective.DIRECTION_PATH_INCREMENT_HORIZONS)


def test_direction_path_scorer_rejects_future_labels_and_nonuniform_unfitted_reference():
    from gx1.audit.native_ta_feature_evidence_v1 import direction_path_score_sums
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    output,truth,task,stats=_direction_path_metrics_fixture();bad=copy.deepcopy(truth)
    bad['risk_known_through_ns'][0]=task['fit_cutoff_ns']
    with pytest.raises(ValueError,match='DIRECTION_PATH_FIRST_EVENT_DOMAIN'):
        _score_direction_path(output,bad,task,stats)
    references={name:{k:value.astype(np.float64 if name=='frozen_TRAIN_F64' else np.float32).copy() for k,value in output.items()}
        for name in ('own_INITIAL_F32','frozen_TRAIN_F64')}
    references['frozen_TRAIN_F64'][objective.DIRECTION_PATH_LOGIT_KEYS[5]][:,4]=1.
    with pytest.raises(ValueError,match='DIRECTION_PATH_UNFITTED_UNIFORM_REFERENCE'):
        direction_path_score_sums(model_output=output,direction_truth=truth,task_contract=task,fit_statistics=stats,
            fold_upper_ns=task['fit_cutoff_ns'],reference_outputs=references)



def _direction_path_forget_current_mode(truth,rows):
    truth['current_direction_known'][rows]=False;truth['current_up'][rows]=False
    truth['issue_direction_known'][rows]=False;truth['risk_known_through_ns'][rows]=-1
    truth['first_event_observed'][rows]=False;truth['first_event_time_ns'][rows]=-1
    truth['first_event_source_rows'][rows]=-1;truth['first_event_id'][rows]=b''


def test_direction_path_matched_state_phase_intersections_have_manual_proper_scores():
    from tests.test_market_state_ta_integrated_objective_v1 import _direction_path_metadata
    output,truth,_,_=_direction_path_metrics_fixture()
    # Currentquiet with unknownmode is a known phase, but no full currentstate.
    _direction_path_forget_current_mode(truth,[0]);truth['current_activity_known'][1]=False
    truth['current_activity'][2]=True;truth['current_up'][3]=True
    truth['state_direction_known'][[0,2]]=False;truth['state_up'][[0,2]]=False
    task,stats,_=_direction_path_metadata(truth);scored=_score_direction_path(output,truth,task,stats)
    for name in ('model','own_INITIAL_F32','frozen_TRAIN_F64'):
        query=scored['references'][name]['per_tf']['M5']['queries']['5'];matched=query['matched_persistence']
        assert query['state_coarsened']['known_count']==4 and query['state4']['known_count']==2 and query['phase3']['known_count']==3
        for field,count in [('state_coarsened',2),('state4',1),('phase3',2)]:
            own=matched[field];assert own['forecast']['known_count']==own['persistence']['known_count']==count
            assert own['persistence']['wrong_count']==1 and own['persistence']['Brier_sum']==2.
            assert own['persistence']['NLL_status']=='INFINITE_DETERMINISTIC_WRONG' and own['persistence']['NLL'] is None
            month=own['persistence']['calendar_months']['1970-01'];assert month['known_count']==count and month['wrong_count']==1
    own=scored['references']['model']['per_tf']['M5']['queries']['5']['matched_persistence']
    assert own['state_coarsened']['forecast']['NLL_sum']==pytest.approx(math.log(2)+math.log(4))
    assert own['state_coarsened']['forecast']['Brier_sum']==pytest.approx(1.25)
    assert own['state4']['forecast']['NLL_sum']==pytest.approx(math.log(4))
    assert own['state4']['forecast']['Brier_sum']==pytest.approx(.75)
    assert own['phase3']['forecast']['NLL_sum']==pytest.approx(math.log(2)+math.log(4))
    assert own['phase3']['forecast']['Brier_sum']==pytest.approx(1.25)
    assert own['phase3']['persistence']['accuracy']==.5


def test_direction_path_matched_raw3_F64_prior_oracle_and_deterministic_infinite_loss():
    from tests.test_market_state_ta_integrated_objective_v1 import _direction_path_metadata
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    output,truth,_,_=_direction_path_metrics_fixture()
    truth['current_increment_known'][:]=[True,False,True,False];truth['current_increment_sign'][:]=[-1,0,1,0]
    truth['increment_known'][2,0]=False;truth['increment_sign'][2,0]=0;truth['increment_move_price'][2,0]=np.nan
    task,stats,_=_direction_path_metadata(truth);scored=_score_direction_path(output,truth,task,stats)
    for name in ('model','own_INITIAL_F32','frozen_TRAIN_F64'):
        raw=scored['references'][name]['raw_increment_queries'];first=raw['5']['matched_persistence'];second=raw['10']['matched_persistence']
        assert raw['5']['known_count']==3 and first['forecast']['known_count']==first['persistence']['known_count']==1
        assert second['forecast']['known_count']==second['persistence']['known_count']==2
        assert first['persistence']['accuracy']==0. and second['persistence']['accuracy']==.5
        assert first['persistence']['Brier_sum']==2. and first['persistence']['Brier']==2.
        assert first['persistence']['NLL_status']=='INFINITE_DETERMINISTIC_WRONG' and first['persistence']['NLL_sum'] is None
        assert first['persistence']['calendar_months']['1970-01']['known_count']==1
        assert sum(raw[str(h)]['matched_persistence']['persistence']['known_count']for h in objective.DIRECTION_PATH_INCREMENT_HORIZONS)==scored['references'][name]['last_increment_persistence']['known_count']
    model=scored['references']['model']['raw_increment_queries']['5']['matched_persistence']['forecast']
    assert model['NLL_sum']==pytest.approx(math.log(4)) and model['Brier_sum']==pytest.approx(.875)
    # Independent F64 prior oracle for the one eligible row0 whose future is UP.
    c=stats['prior_probability_float64'][objective.DIRECTION_PATH_LOGIT_KEYS[4]][0]
    u=stats['prior_probability_float64'][objective.DIRECTION_PATH_LOGIT_KEYS[5]][0]
    probabilities=np.asarray([c*(1-u),1-c,c*u],np.float64)
    prior=scored['references']['frozen_TRAIN_F64']['raw_increment_queries']['5']['matched_persistence']['forecast']
    assert prior['NLL_sum']==pytest.approx(-math.log(probabilities[2]))
    assert prior['Brier_sum']==pytest.approx(float(np.square(probabilities-[0.,0.,1.]).sum()))
    json.dumps(scored,allow_nan=False)


def test_direction_path_all_current_unknown_keeps_all_future_panels_and_empty_matched_support():
    from tests.test_market_state_ta_integrated_objective_v1 import _direction_path_metadata
    output,truth,_,_=_direction_path_metrics_fixture();_direction_path_forget_current_mode(truth,slice(None))
    truth['current_activity_known'][:]=False;truth['current_activity'][:]=False
    truth['current_increment_known'][:]=False;truth['current_increment_sign'][:]=0
    task,stats,_=_direction_path_metadata(truth);scored=_score_direction_path(output,truth,task,stats)
    for name in ('model','own_INITIAL_F32','frozen_TRAIN_F64'):
        query=scored['references'][name]['per_tf']['M5']['queries']['5']
        assert query['state_coarsened']['known_count']==query['state4']['known_count']==query['phase3']['known_count']==4
        for own in query['matched_persistence'].values():
            assert own['forecast']['known_count']==own['persistence']['known_count']==0
            assert own['forecast']['NLL'] is own['forecast']['Brier'] is None
            assert own['persistence']['NLL_status']=='UNKNOWN_NO_SUPPORT' and own['persistence']['accuracy'] is None
        raw=scored['references'][name]['raw_increment_queries']['5']
        assert raw['known_count']==4 and raw['matched_persistence']['forecast']['known_count']==0
        assert raw['matched_persistence']['persistence']['NLL_status']=='UNKNOWN_NO_SUPPORT'



def test_direction_path_run_membership_is_causal_and_correctness_keeps_unknowns():
    from gx1.audit.native_ta_feature_evidence_v1 import _direction_path_run_summary
    issues=np.arange(6,dtype=np.int64)*TICK;prediction=np.asarray([1,1,0,0,-1,1])
    truth=np.asarray([1,0,0,1,1,0]);known=np.asarray([1,1,1,0,1,1],bool)
    report=_direction_path_run_summary(prediction,issues,truth=truth,known=known)
    other=_direction_path_run_summary(prediction,issues,truth=1-truth,known=known)
    assert report['contiguous_prediction_runs']==other['contiguous_prediction_runs']==3
    assert report['max_run_rows']==other['max_run_rows']==2
    cell=report['causal_run_correctness']
    assert cell['known_truth_rows']==4 and cell['correct_known_rows']==2 and cell['wrong_known_rows']==2
    assert cell['unknown_truth_rows']==1 and cell['known_truth_unresolved_forecast_rows']==1
    assert cell['total_known_truth_rows']==5 and cell['feature_defined_setups_identified'] is False


@pytest.mark.parametrize('offset',[0,48,276])
def test_direction_path_complete_leg_pairs_are_deduplicated_by_absolute_times_and_earliest_forecast(offset):
    from gx1.audit.native_ta_feature_evidence_v1 import _direction_path_two_leg_counts
    from gx1.contracts.market_state_native_m5_targets_v1 import DIRECTION_PATH_INCREMENT_HORIZONS
    signs=np.zeros((2,len(DIRECTION_PATH_INCREMENT_HORIZONS)),np.int8)
    signs[0,offset+2:offset+4]=1;signs[0,offset+4:offset+6]=-1;signs[1,offset+1:offset+3]=1;signs[1,offset+3:offset+5]=-1
    truth={'issue_ns':np.asarray([TICK,2*TICK]),'increment_sign':signs,'increment_known':np.ones(signs.shape,bool)}
    prediction=signs.copy();prediction[0,offset+2]=-1
    totals={k:{'true_consecutive_leg_pairs':0,'first_leg_all_increments_correct':0,'second_leg_all_increments_correct':0,
        'both_legs_all_increments_correct':0,'exact_boundary_direction_correct':0,'boundary_censored_pair_windows':0} for k in ('UP_THEN_DOWN','DOWN_THEN_UP')}
    unique={k:{} for k in totals};_direction_path_two_leg_counts(truth,prediction,0,2,totals,unique)
    assert totals['UP_THEN_DOWN']['true_consecutive_leg_pairs']==2
    assert len(unique['UP_THEN_DOWN'])==1
    value=next(iter(unique['UP_THEN_DOWN'].values()))
    assert value[0]==TICK and value[1] is False and value[2] is True
    # An unobserved outer bracket censors the episode, preserving rolling counts.
    truth['increment_known'][0,offset+1]=False;truth['increment_known'][1,offset]=False
    unique={k:{} for k in totals};_direction_path_two_leg_counts(truth,prediction,0,2,totals,unique)
    assert not unique['UP_THEN_DOWN'] and totals['UP_THEN_DOWN']['boundary_censored_pair_windows']==2


def test_direction_path_coherence_uses_continuous_support_and_always_UP_is_honest():
    from tests.test_market_state_ta_integrated_objective_v1 import _direction_path_metadata
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    output,truth,_,_=_direction_path_metrics_fixture()
    output[objective.DIRECTION_PATH_LOGIT_KEYS[1]][:]=10.;output[objective.DIRECTION_PATH_LOGIT_KEYS[2]][:]=10.
    output[objective.DIRECTION_PATH_LOGIT_KEYS[3]][:]=-20.
    truth['risk_known_through_ns'][0]=truth['issue_ns'][0]+2*TICK
    task,stats,_=_direction_path_metadata(truth);scored=_score_direction_path(output,truth,task,stats)
    panel=scored['references']['model']['per_tf']['M5']['queries']['60']
    coherence=panel['endpoint_opposite_vs_first_turn_CDF']
    assert coherence['known_count']==3 and coherence['opposite_exceeds_CDF_count']==3
    assert coherence['maximum_excess']>.99 and coherence['no_tolerance_threshold_or_trading_rule'] is True
    always=panel['always_UP_direction_reference']
    assert always['known_count']==4 and always['accuracy']==.5 and always['Brier']==.5
    assert always['NLL'] is None and always['NLL_status']=='INFINITE_DETERMINISTIC_WRONG'
    assert panel['mode_direction']['known_count']==4
    json.dumps(scored,allow_nan=False)


def _primary_direction_comparison_example():
    def cell(nll,brier,width):
        confusion=[[0]*(width+1) for _ in range(width)];confusion[0][0]=1;confusion[-1][-2]=1
        return {'known_count':2,'NLL_sum':2*nll,'NLL':nll,'Brier_sum':2*brier,'Brier':brier,
            'confusion_true_by_prediction_with_unresolved':confusion}
    refs={}
    for name in ('model','own_INITIAL_F32','frozen_TRAIN_F64'):
        queries={};raw={}
        for h in range(30,1441,5):
            nll,brier=(1.,.1) if name=='model' else (2.,.4)
            if name=='model' and h==30:nll,brier=4.,.9
            mode=cell(nll,brier,2);turn=cell(nll,brier,2);r=cell(nll,brier,3)
            persistence={'known_count':2,'NLL_sum':None,'NLL':None,'Brier_sum':1.,'Brier':.5}
            r['matched_persistence']={'forecast':copy.deepcopy(r),'persistence':persistence}
            queries[str(h)]={'mode_direction':mode,'first_turn_CDF':turn,'event_capture':{'unique_eligible_event_count':1},
                'matched_direction_persistence':{'forecast':mode,'persistence':persistence},'no_turn_reference':persistence}
            raw[str(h)]=r
        refs[name]={'per_tf':{'M5':{'queries':queries}},'raw_increment_queries':raw}
    return {'references':refs}


def test_direction_path_primary_contract_reports_every_lead_without_requiring_every_lead_to_win():
    from gx1.audit.native_ta_feature_evidence_v1 import direction_path_quality_comparison
    score=_primary_direction_comparison_example();result=direction_path_quality_comparison(score)
    assert result['contract']['primary_query_minutes']==list(range(30,1441,5))
    assert result['status']=='PASS_CURRENT_PHASE_PRIMARY_COMPARISONS'
    assert result['complete_per_query_comparisons']['30']['direction/own_INITIAL_F32/NLL'] is False
    assert len(result['complete_per_query_comparisons'])==283
    assert result['full_requested_scope_qualified'] is result['stable_recurring_setups_proven'] is False
    # Class support is not inferred from numeric proper-score improvement.
    for ref in score['references'].values():
        for raw in ref['raw_increment_queries'].values():
            raw['confusion_true_by_prediction_with_unresolved']=[[0,0,0,0],[0,2,0,0],[0,0,0,0]]
            raw['matched_persistence']['forecast']['confusion_true_by_prediction_with_unresolved']=copy.deepcopy(raw['confusion_true_by_prediction_with_unresolved'])
    assert direction_path_quality_comparison(score)['status']=='UNKNOWN_INSUFFICIENT_SUPPORT'



def test_direction_full_day_late_state_raw_and_incremental_CDF_match_closed_form():
    scored=_score_direction_path()
    assert scored['model_function']=='native_m5_direction_full_day'
    assert scored['chronological_price_legs_domain_minutes']==1440
    assert scored['later_1440_snapshot_and_first_event_only'] is False
    for tf in ('M5','M15','H1','H4','D1'):
        panels=scored['references']['model']['per_tf'][tf]
        assert len(panels['queries'])==288
        for h in (245,1435,1440):
            query=panels['queries'][str(h)];turn=query['first_turn_CDF']
            assert query['state4']['known_count']==4
            assert query['state4']['NLL_sum']==pytest.approx(4*math.log(4))
            log_survival=-(h//5)*math.log(2)
            expected=-2*math.log1p(-math.exp(log_survival))-2*log_survival
            assert turn['known_count']==4 and turn['NLL_sum']==pytest.approx(expected,rel=2e-13)
            assert panels['first_turn_hazard']['by_lead_minutes'][str(h)]['risk_count']==2
            raw=scored['references']['model']['raw_increment_queries'][str(h)]
            assert raw['known_count']==4 and raw['NLL_sum']==pytest.approx(4*math.log(2))
        assert panels['native20_diagnostic_query_minutes']=={'M5':5,'M15':15,'H1':60,'H4':240,'D1':1440}[tf]
    assert len(scored['references']['model']['raw_increment_queries'])==288
    assert scored['current_phase_quality']['contract']['primary_query_minutes']==list(range(30,1441,5))


def test_direction_full_day_late_UNKNOWN_calendar_and_CDF_chunks_preserve_references():
    from tests.test_market_state_ta_integrated_objective_v1 import _direction_path_metadata
    output,truth,_,_=_direction_path_metrics_fixture()
    shift=int(np.datetime64('2021-01-31T23:45','ns').astype(np.int64))
    truth['issue_ns']+=shift
    for key in ('first_event_time_ns','risk_known_through_ns'):
        truth[key][truth[key]>=0]+=shift
    for h in (245,1435,1440):
        q=h//5-1
        truth['state_activity_known'][0,:,q]=False;truth['state_activity'][0,:,q]=False
        truth['state_direction_known'][0,:,q]=False;truth['state_up'][0,:,q]=False
        truth['increment_known'][0,q]=False;truth['increment_sign'][0,q]=0;truth['increment_move_price'][0,q]=np.nan
    truth['risk_known_through_ns'][2]=truth['issue_ns'][2]+48*TICK
    task,stats,_=_direction_path_metadata(truth)
    tiny=_score_direction_path(output,truth,task,stats,chunk_rows=1)
    bounded=_score_direction_path(output,truth,task,stats,chunk_rows=4096)
    for name in ('model','own_INITIAL_F32','frozen_TRAIN_F64'):
        for tf in ('M5','M15','H1','H4','D1'):
            for h in (245,1435,1440):
                a=tiny['references'][name]['per_tf'][tf]['queries'][str(h)]
                b=bounded['references'][name]['per_tf'][tf]['queries'][str(h)]
                assert a['state_coarsened']['known_count']==a['mode_direction']['known_count']==3
                assert a['first_turn_CDF']['known_count']==3
                assert a['event_capture']==b['event_capture']
                assert a['endpoint_opposite_vs_first_turn_CDF']['known_count']==b['endpoint_opposite_vs_first_turn_CDF']['known_count']==2
                for component in ('state_coarsened','mode_direction','first_turn_CDF'):
                    assert a[component]['NLL_sum']==pytest.approx(b[component]['NLL_sum'],rel=2e-13)
                    assert a[component]['Brier_sum']==pytest.approx(b[component]['Brier_sum'],rel=2e-13)
                    for month in ('2021-01','2021-02'):
                        assert a[component]['calendar_months'][month]['known_count']==b[component]['calendar_months'][month]['known_count']
                raw=tiny['references'][name]['raw_increment_queries'][str(h)]
                other=bounded['references'][name]['raw_increment_queries'][str(h)]
                assert raw['known_count']==3 and raw['NLL_sum']==pytest.approx(other['NLL_sum'],rel=2e-13)
                assert raw['confusion_true_by_prediction_with_unresolved']==other['confusion_true_by_prediction_with_unresolved']
        assert tiny['references'][name]['new_objective']['numerator']==pytest.approx(bounded['references'][name]['new_objective']['numerator'],rel=2e-13)
    assert set(tiny['current_phase_quality']['complete_per_query_comparisons'])=={str(h)for h in range(30,1441,5)}



def test_direction_full_day_plain_sidecars_reconstruct_full_report_and_release_each_TF(monkeypatch):
    import hashlib
    import weakref
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    output,truth,task,stats=_direction_path_metrics_fixture()
    original_finish=evidence._direction_path_score_finish
    class TrackedMetric(dict):pass
    monkeypatch.setattr(evidence,'_direction_path_score_finish',lambda *a,**kw:TrackedMetric(original_finish(*a,**kw)))
    full=_score_direction_path(output,truth,task,stats,chunk_rows=96)
    sidecars={};calls=[];previous_TF_cell=None;released_TF_cells=[]
    def writer(reference,kind,key,panel):
        nonlocal previous_TF_cell
        # A live whole previous TF packet would retain its first primary-query metric.
        if previous_TF_cell is not None:assert previous_TF_cell() is None
        if kind=='per_tf':
            assert set(panel['queries'])=={str(h)for h in range(5,1441,5)}
            assert 'native20_diagnostic_view' not in panel
            previous_TF_cell=weakref.ref(panel['queries']['30']['mode_direction'])
            released_TF_cells.append(previous_TF_cell)
        else:
            assert kind=='raw' and key=='M5'
            assert set(panel)=={'raw_increment_queries','rolling_two_leg_correctness','complete_unique_two_leg_correctness','last_increment_persistence'}
            assert set(panel['raw_increment_queries'])=={str(h)for h in range(5,1441,5)}
            previous_TF_cell=None
        path='/synthetic/panels/'+reference+'_'+kind+'_'+key+'.json'
        encoded=json.dumps(panel,sort_keys=True,allow_nan=False)
        assert path not in sidecars;sidecars[path]=encoded;calls.append((reference,kind,key))
        return {'path':path,'sha256':hashlib.sha256(encoded.encode()).hexdigest()}
    compact=evidence.direction_path_score_sums(model_output=output,direction_truth=truth,task_contract=task,
        fit_statistics=stats,fold_upper_ns=task['fit_cutoff_ns'],chunk_rows=96,panel_writer=writer)
    assert len(calls)==len(sidecars)==18 and all(ref() is None for ref in released_TF_cells)
    assert compact['complete_panels_in_sidecars'] is True
    assert compact['panel_storage']['TF_packets']==15 and compact['panel_storage']['raw_packets']==3
    assert compact['panel_storage']['max_complete_TF_packets_held_by_scorer']==1
    assert compact['current_phase_quality']==full['current_phase_quality']
    restored={k:v for k,v in compact.items() if k not in ('references','complete_panels_in_sidecars','panel_storage')}
    restored['references']={}
    for name,summary in compact['references'].items():
        assert set(summary)=={'per_tf_panel_refs','raw_panel_ref','new_objective'}
        per_tf={}
        for tf,binding in summary['per_tf_panel_refs'].items():
            encoded=sidecars[binding['path']]
            assert hashlib.sha256(encoded.encode()).hexdigest()==binding['sha256']
            packet=json.loads(encoded);index=packet.pop('native20_diagnostic_query_index');query_ref=packet.pop('native20_diagnostic_query_ref')
            assert query_ref==['queries',str(5*(index+1))]
            packet['native20_diagnostic_view']=packet[query_ref[0]][query_ref[1]];per_tf[tf]=packet
            for h in ('245','1435','1440'):
                assert packet['queries'][h]==full['references'][name]['per_tf'][tf]['queries'][h]
        raw=json.loads(sidecars[summary['raw_panel_ref']['path']])
        restored['references'][name]={'per_tf':per_tf,**raw,'new_objective':summary['new_objective']}
    assert restored==full
    # The RESULT-size reduction does not depend on forecast-row count or lossy values.
    assert len(json.dumps(compact,allow_nan=False))<len(json.dumps(full,allow_nan=False))


@pytest.mark.parametrize('fault',['relative_path','bad_sha','duplicate_path'])
def test_direction_full_day_sidecar_writer_rejects_invalid_or_reused_typed_reference(fault):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    output,truth,task,stats=_direction_path_metrics_fixture()
    def writer(reference,kind,key,panel):
        return {'path':'relative.json' if fault=='relative_path' else '/synthetic/same.json',
            'sha256':'bad' if fault=='bad_sha' else 'a'*64}
    with pytest.raises(ValueError,match='DIRECTION_PATH_PANEL_REFERENCE'):
        evidence.direction_path_score_sums(model_output=output,direction_truth=truth,task_contract=task,
            fit_statistics=stats,fold_upper_ns=task['fit_cutoff_ns'],panel_writer=writer)
