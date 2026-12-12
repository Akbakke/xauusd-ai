"""Finite price-fact examples; no model or market-skill qualification."""
import copy
import hashlib
import json
import math

import numpy as np
import pytest

from gx1.audit.native_m5_price_fact_evidence_v1 import (
    OUTPUT_KEYS, _acc, _add, price_fact_quality_contract, price_fact_score_sums,
)
from tests.test_native_m5_price_fact_targets_v1 import _price_fact_setup

TICK = 300_000_000_000


def _fixture():
    truth, task, stats, base = _price_fact_setup()
    truth = copy.deepcopy(truth)
    months = np.asarray(['2021-01', '2021-02', '2021-03', '2021-04'], dtype='datetime64[M]')
    truth['issue_ns'] = months.astype('datetime64[ns]').astype(np.int64) + TICK
    truth['issue_close_price'] = np.asarray([1000., 2000., 4000., 1000.], np.float64)
    direction = {
        'issue_ns': truth['issue_ns'].copy(), 'source_rows': truth['source_rows'].copy(),
        'state_activity_known': np.zeros((4, 5, 288), bool),
        'state_direction_known': np.zeros((4, 5, 288), bool),
    }
    model = {key: np.zeros((4, 288), np.float32) for key in OUTPUT_KEYS}
    initial = {'net_price_mean_bps': np.broadcast_to(np.asarray(stats['factory_mean_bps_float32'], np.float32), (4, 288)).copy()}
    initial.update({key: np.broadcast_to(np.asarray(stats['factory_logits_float32'][key], np.float32), (4, 288)).copy()
                    for key in OUTPUT_KEYS[1:]})
    return {'model_output': model, 'initial_output': initial, 'price_truth': truth,
            'direction_truth': direction, 'task_contract': task, 'fit_statistics': stats,
            'base_full_day_fit_statistics': base,
            'fold_upper_ns': int(np.datetime64('2026-01-01', 'ns').astype(np.int64))}


@pytest.fixture(scope='module')
def ordinary_report():
    return price_fact_score_sums(**_fixture(), chunk_rows=4096)


def _cell(report, reference='model', lead=1440, cohort='all_price_known'):
    return report['references'][reference]['queries'][str(lead)]['cohorts'][cohort]


def _equal_numeric(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _equal_numeric(left[key], right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _equal_numeric(a, b)
    elif isinstance(left, float):
        assert right == pytest.approx(left, rel=5e-12, abs=1e-10)
    else:
        assert type(left) is type(right) and left == right


def test_price_known_survives_unconfirmed_FSM_and_zero_is_a_real_class(ordinary_report):
    cell = _cell(ordinary_report)
    assert cell['known_count'] == cell['direction_known_count'] == 4
    assert cell['class_counts_down_zero_up'] == [1, 1, 2]
    assert cell['known_exact_zero_count'] == 1
    assert _cell(ordinary_report, cohort='price_known_FSM_confirmed')['known_count'] == 0
    assert _cell(ordinary_report, cohort='price_known_FSM_unconfirmed')['known_count'] == 4
    assert ordinary_report['price_known_support_is_independent_of_FSM_masks'] is True
    assert ordinary_report['current_phase_quality']['old_auxiliary_composite_used_for_verdict'] is False
    assert ordinary_report['current_phase_quality']['supported_primary_price_gain'] is False


def test_uniform_factorized_ternary_and_original_price_errors_closed_form(ordinary_report):
    cell = _cell(ordinary_report)
    assert cell['NLL_sum'] == pytest.approx(7 * math.log(2), rel=1e-12)
    assert cell['Brier_sum'] == pytest.approx(3.)
    assert cell['SSE_bps2'] == pytest.approx(14.)
    assert cell['MAE_bps'] == pytest.approx(1.5)
    assert cell['MSE_price2'] == pytest.approx(.0725)
    assert cell['MAE_price'] == pytest.approx(.225)
    assert cell['accuracy'] == pytest.approx(.25)
    assert cell['preselected_always_UP']['accuracy'] == pytest.approx(.5)
    assert cell['preselected_always_UP']['probabilistic_NLL_or_Brier_claimed'] is False
    assert cell['zero_net_current_close']['MSE_bps2'] == pytest.approx(3.5)
    reliability = cell['reliability_10_fixed_bins']
    assert np.asarray(reliability['count']).sum(axis=1).tolist() == [4, 4, 4]
    assert np.asarray(reliability['truth_count']).sum(axis=1).tolist() == [1, 1, 2]


def test_all_late_leads_calendar_bins_and_fixed_priors_retained(ordinary_report):
    report = ordinary_report
    assert report['query_minutes'] == list(range(5, 1441, 5))
    assert price_fact_quality_contract()['primary_query_minutes'] == list(range(5, 1441, 5))
    for name, packet in report['references'].items():
        assert set(packet['queries']) == {str(h) for h in range(5, 1441, 5)}
        for lead in (245, 1435, 1440):
            cell = _cell(report, name, lead)
            assert set(cell['calendar_months']) == {'2021-01', '2021-02', '2021-03', '2021-04'}
            assert sum(v['known_count'] for v in cell['calendar_months'].values()) == 4
            assert all(np.asarray(v['reliability_10_fixed_bins']['count']).shape == (3, 10)
                       for v in cell['calendar_months'].values())
    stats = _fixture()['fit_statistics'];q = 287
    p = stats['prior_probability_float64']['net_price_nonzero_logit'][q]
    u = stats['prior_probability_float64']['net_price_up_logit'][q]
    expected = -(math.log(p * (1-u)) + math.log(1-p) + 2 * math.log(p*u))
    assert _cell(report, 'frozen_TRAIN_F64')['NLL_sum'] == pytest.approx(expected, rel=1e-12)
    # The decoded price mean is already bps; it must not be multiplied by RMS.
    assert _cell(report, 'frozen_TRAIN_F64')['MSE_bps2'] == pytest.approx(3.25)
    assert _cell(report, 'own_INITIAL_F32')['MSE_bps2'] == pytest.approx(3.25)
    assert report['references']['frozen_TRAIN_F64']['TRAIN_prior_fit_status'] == stats['prior_fit_status']
    assert report['INITIAL_array_origin_requires_caller_authentication'] is True


def test_interior_missing_endpoint_does_not_censor_an_observed_later_endpoint():
    args = _fixture();truth = args['price_truth']
    truth['net_price_known'][0, 0] = False
    truth['net_change_bps'][0, 0] = np.nan
    args['direction_truth']['state_activity_known'][:] = True
    args['direction_truth']['state_direction_known'][1, 0, :] = True
    report = price_fact_score_sums(**args)
    assert _cell(report, lead=5)['known_count'] == 3
    assert _cell(report, lead=10)['known_count'] == 4
    assert _cell(report, lead=10, cohort='price_known_FSM_confirmed')['known_count'] == 1
    assert _cell(report, lead=10, cohort='price_known_FSM_unconfirmed')['known_count'] == 3
    assert report['references']['model']['queries']['5']['price_unknown_count'] == 1
    assert report['references']['model']['queries']['10']['price_unknown_count'] == 0



def test_next_M5_support_enters_primary_even_without_later_observations():
    args = _fixture()
    args['price_truth']['net_price_known'][:, 1:] = False
    args['price_truth']['net_change_bps'][:, 1:] = np.nan
    report = price_fact_score_sums(**args)
    first = _cell(report, lead=5)
    primary = report['current_phase_quality']['primary']['model']['all_price_known']
    assert first['known_count'] == primary['known_count'] == 4
    assert primary['class_counts_down_zero_up'] == [1, 1, 2]
    assert primary['NLL_sum'] == pytest.approx(first['NLL_sum'])
    assert primary['Brier_sum'] == pytest.approx(first['Brier_sum'])
    assert primary['normalized_SSE'] == pytest.approx(first['normalized_SSE'])
    assert report['current_phase_quality']['status'] != 'UNKNOWN_INSUFFICIENT_MATCHED_SUPPORT'
    assert report['hard_limits']['net_direction_is_relative_to_issue_close_not_consecutive_increment'] is True
    assert report['current_phase_quality']['full_joint_path_stability_generalization_or_trading_qualified'] is False


def test_small_fixture_chunk_invariance_no_statistics_adaptation(ordinary_report):
    args = _fixture();before = copy.deepcopy(args['fit_statistics'])
    for chunk in (1, 3):
        report = price_fact_score_sums(**args, chunk_rows=chunk)
        _equal_numeric(ordinary_report, report)
    assert args['fit_statistics'] == before


def test_primary_keeps_per_chunk_reduction_order_instead_of_regrouping_months():
    lead, pooled = _acc(3), _acc(1)
    selected = np.array([True])
    issue_close = np.array([10000.])
    mean = np.array([0.])
    logs = np.log(np.array([[.2, .3, .5]]))
    for month, target in ((0, 2 ** 27), (1, 1), (1, 1), (1, 1), (1, 1)):
        _add(lead, pooled, selected, np.array([month]), np.array([target], np.float64),
             mean, logs, issue_close, rms=1.)
    # Four consecutive additions of 1 round away at 2**54, while the
    # contribution for month 1 still sums to 4 on its own.
    assert lead['zero_SSE_bps2'].tolist() == [float(2 ** 54), float(2 ** 54), 4.]
    assert sum(lead['zero_SSE_bps2'][1:]) != pooled['zero_SSE_bps2'][0]
    for key in lead:
        np.testing.assert_array_equal(lead[key][:1], pooled[key])


def test_sidecar_writer_lossless_packets_and_primary_quality(ordinary_report):
    stored = {};order = []
    def writer(reference, packet):
        assert packet['reference'] == reference
        raw = (json.dumps(packet, sort_keys=True, allow_nan=False) + '\n').encode()
        binding = {'path': '/synthetic/' + reference + '.json', 'sha256': hashlib.sha256(raw).hexdigest()}
        stored[binding['path']] = json.loads(raw);order.append(reference)
        return binding
    bounded = price_fact_score_sums(**_fixture(), panel_writer=writer)
    assert order == ['model', 'own_INITIAL_F32', 'frozen_TRAIN_F64']
    assert bounded['complete_panels_in_sidecars'] is True
    assert bounded['panel_storage']['max_complete_reference_packets_held_by_scorer'] == 1
    for reference,binding in bounded['references'].items():
        _equal_numeric(ordinary_report['references'][reference], stored[binding['path']])
    _equal_numeric(ordinary_report['current_phase_quality'], bounded['current_phase_quality'])


@pytest.mark.parametrize('fault', ['price_axis', 'FSM_axis', 'F32_dtype', 'unmatured', 'unknown_not_nan'])
def test_strict_axes_dtypes_maturity_and_UNKNOWN_are_not_silently_repaired(fault):
    args = _fixture()
    if fault == 'price_axis':
        args['price_truth']['issue_ns'][1] = args['price_truth']['issue_ns'][0]
        args['direction_truth']['issue_ns'] = args['price_truth']['issue_ns'].copy()
    elif fault == 'FSM_axis':
        args['direction_truth']['source_rows'][0] += 1
    elif fault == 'F32_dtype':
        args['model_output'][OUTPUT_KEYS[0]] = args['model_output'][OUTPUT_KEYS[0]].astype(np.float64)
    elif fault == 'unmatured':
        args['fold_upper_ns'] = int(args['price_truth']['issue_ns'][-1] + 1440 * 60_000_000_000)
    else:
        args['price_truth']['net_price_known'][0, 0] = False
    with pytest.raises(ValueError):
        price_fact_score_sums(**args)


@pytest.mark.parametrize('chunk', [0, True, 4097])
def test_chunk_bound_is_explicit(chunk):
    with pytest.raises(ValueError, match='CHUNK_BOUND'):
        price_fact_score_sums(**_fixture(), chunk_rows=chunk)
