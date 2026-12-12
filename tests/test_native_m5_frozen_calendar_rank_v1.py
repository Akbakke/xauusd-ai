"""Synthetic invariants for exact calendar conditioning, not market evidence."""
import copy
import numpy as np
import pytest

from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import exact_auc
from gx1.audit.native_m5_frozen_calendar_rank_v1 import calendar_price_rank_arrays, calendar_price_rank_score

MINUTE = 60_000_000_000
CUTOFF = int(np.datetime64('2022-01-01', 'ns').astype(np.int64))
MONTHS = ['2021-01', '2021-02', '2021-03']


def fixture_packet():
    starts = np.concatenate([
        np.datetime64('2021-01-31T23:00', 'ns') + np.arange(5) * np.timedelta64(5, 'm'),
        np.datetime64('2021-02-01T00:00', 'ns') + np.arange(4) * np.timedelta64(5, 'm')])
    issue = starts.astype(np.int64)
    source = np.arange(9, dtype=np.int64)
    values = np.array([-1., -1., 1., 0., np.nan, -1., 1., 1., 1.])
    y = np.repeat(values[:, None], 288, axis=1)
    y[:, 1] = 1.              # Explicit single-class lead.
    y[:, 2] = np.nan          # Explicit unsupported lead.
    known = np.isfinite(y)
    up = np.repeat(np.array([0., 0., 0., 0., 0., 1., 1., 1., 1.], np.float32)[:, None], 288, axis=1)
    mean = np.repeat(np.array([0., 0., 1., .5, -.5, 2., 1., 2., 2.], np.float32)[:, None], 288, axis=1)
    return {'model_output': {'net_price_up_logit': up, 'net_price_mean_bps': mean},
            'prediction_axes': {'issue_ns': issue.copy(), 'source_rows': source.copy()},
            'price_truth': {'issue_ns': issue, 'source_rows': source,
                            'net_change_bps': y, 'net_price_known': known}}


def chunks(packet, width):
    n = len(packet['price_truth']['issue_ns'])
    for start in range(0, n, width):
        yield {group: {key: value[start:start + width] for key, value in fields.items()}
               for group, fields in packet.items()}


def run(packet, width=3, **overrides):
    args = {'chunks': chunks(packet, width), 'rows': 9, 'calendar_months': MONTHS,
            'fit_cutoff_ns': CUTOFF, 'max_score_buffer_bytes': 9 * 288 * 9}
    args.update(overrides)
    return calendar_price_rank_score(**args)


def test_exact_month_lead_rank_and_masks_with_cross_month_chunk():
    packet = fixture_packet()
    before = copy.deepcopy(packet)
    out = run(packet, width=3)   # Second chunk crosses month boundary.
    assert out['rows'] == 9 and out['query_minutes'] == list(range(5, 1441, 5))
    assert out['allocated_score_buffer_bytes'] == 9 * 288 * 9
    assert out['actual_maximum_month_rows'] == 5
    assert out['calendar_months']['2021-01']['rows'] == 5
    assert out['calendar_months']['2021-02']['rows'] == 4
    assert out['calendar_months']['2021-03']['rows'] == 0
    for month, indices in [('2021-01', np.arange(5)), ('2021-02', np.arange(5, 9)), ('2021-03', np.array([], np.int64))]:
        for q, h in enumerate(out['query_minutes']):
            y = packet['price_truth']['net_change_bps'][indices, q]
            nonzero = np.isfinite(y) & (y != 0)
            c = out['calendar_months'][month]['per_lead'][str(h)]
            assert c['class_counts_DOWN_EXACT_ZERO_UP'] == [int((y < 0).sum()), int((y == 0).sum()), int((y > 0).sum())]
            assert c['known_count'] == int(np.isfinite(y).sum())
            assert c['known_nonzero_count'] == int(nonzero.sum())
            for key in ('net_price_up_logit', 'net_price_mean_bps'):
                score = packet['model_output'][key][indices, q][nonzero]
                assert c['scores'][key]['AUC'] == exact_auc(score, y[nonzero] > 0)
    for group in packet:
        for key in packet[group]:
            assert np.array_equal(packet[group][key], before[group][key], equal_nan=True)
    assert out['calendar_months']['2021-01']['per_lead']['10']['AUC_status'] == 'UNKNOWN_SINGLE_CLASS'
    assert out['calendar_months']['2021-01']['per_lead']['15']['AUC_status'] == 'UNKNOWN_NO_NONZERO_SUPPORT'


def test_calendar_confounding_is_not_misreported_as_conditional_skill():
    p = fixture_packet(); out = run(p)
    y = p['price_truth']['net_change_bps'][:, 0]
    mask = np.isfinite(y) & (y != 0)
    global_auc = exact_auc(p['model_output']['net_price_up_logit'][:, 0][mask], y[mask] > 0)
    assert global_auc > .5
    summary = out['per_lead_within_month_summary']['5']
    assert summary['both_classes_month_count'] == 2
    assert summary['unknown_or_single_class_month_count'] == 1
    assert summary['within_month_positive_negative_pairs'] == 5
    assert summary['scores']['net_price_up_logit']['equal_valid_month_AUC'] == .5
    assert summary['scores']['net_price_up_logit']['within_month_pair_weighted_AUC'] == .5
    assert out['per_lead_within_month_summary']['10']['scores']['net_price_up_logit']['equal_valid_month_AUC'] is None


def test_chunk_partition_invariance_and_buffer_reuse():
    p = fixture_packet()
    assert run(p, 1) == run(p, 3) == run(p, 9)


def test_array_adapter_matches_stream_scoring_and_rejects_extra_rows():
    packet = fixture_packet()
    prediction = {**packet['prediction_axes'], **packet['model_output']}
    common = {'price_truth': packet['price_truth'], 'rows': 9, 'calendar_months': MONTHS,
              'fit_cutoff_ns': CUTOFF}
    assert calendar_price_rank_arrays(prediction=prediction, **common) == run(packet)
    prediction['net_price_up_logit'] = np.repeat(prediction['net_price_up_logit'], 2, axis=0)
    with pytest.raises(ValueError, match='EXACT_ARRAY_ROWS'):
        calendar_price_rank_arrays(prediction=prediction, **common)


def test_budget_refused_before_iterator_consumption():
    seen = []
    def forbidden():
        seen.append(True)
        yield fixture_packet()
    with pytest.raises(ValueError, match='SCORE_BUFFER_BUDGET'):
        calendar_price_rank_score(chunks=forbidden(), rows=9, calendar_months=MONTHS,
                                  fit_cutoff_ns=CUTOFF, max_score_buffer_bytes=9 * 288 * 9 - 1)
    assert not seen


@pytest.mark.parametrize('change,reason', [
    ('prediction_axis', 'PREDICTION_TRUTH_AXES'),
    ('prediction_axis_dtype', 'PREDICTION_TRUTH_AXES'),
    ('duplicate_issue', 'AXES'),
    ('source_order', 'AXES'),
    ('finite_unknown', 'PRICE_TRUTH'),
    ('nonfinite_known', 'PRICE_TRUTH'),
    ('score_nan', 'RAW_F32_SCORES'),
    ('score_dtype', 'RAW_F32_SCORES'),
    ('undeclared_month', 'DECLARED_MONTHS'),
    ('immature', 'MATURE_KNOWN_SUPPORT'),
])
def test_invalid_input_fails_closed(change, reason):
    p = fixture_packet()
    if change == 'prediction_axis': p['prediction_axes']['issue_ns'][0] += 5 * MINUTE
    elif change == 'prediction_axis_dtype': p['prediction_axes']['issue_ns'] = p['prediction_axes']['issue_ns'].astype(np.float64)
    elif change == 'duplicate_issue': p['price_truth']['issue_ns'][1] = p['price_truth']['issue_ns'][0]
    elif change == 'source_order': p['price_truth']['source_rows'][1] = -1
    elif change == 'finite_unknown': p['price_truth']['net_change_bps'][4, 0] = 0.
    elif change == 'nonfinite_known': p['price_truth']['net_change_bps'][0, 0] = np.inf
    elif change == 'score_nan': p['model_output']['net_price_up_logit'][0, 0] = np.nan
    elif change == 'score_dtype': p['model_output']['net_price_mean_bps'] = p['model_output']['net_price_mean_bps'].astype(np.float64)
    elif change == 'undeclared_month':
        with pytest.raises(ValueError, match=reason): run(p, calendar_months=['2021-01'])
        return
    elif change == 'immature':
        # Exact equality with cutoff is immature by the original strict contract.
        cutoff = int(p['price_truth']['issue_ns'][-1]) + 5 * MINUTE
        with pytest.raises(ValueError, match=reason): run(p, fit_cutoff_ns=cutoff)
        return
    with pytest.raises(ValueError, match=reason): run(p)


def test_wrong_total_rows_and_final_authentication_failure_close_iterator():
    p = fixture_packet()
    with pytest.raises(ValueError, match='EXHAUSTED_EXACT_ROWS'): run(p, rows=10, max_score_buffer_bytes=10 * 288 * 9)
    closed = []
    def failed_eof():
        try:
            yield from chunks(p, 3)
            raise ValueError('SYNTHETIC_SELECTED_PAYLOAD_SHA_FAILURE')
        finally:
            closed.append(True)
    with pytest.raises(ValueError, match='SYNTHETIC_SELECTED_PAYLOAD_SHA_FAILURE'):
        run(p, chunks=failed_eof())
    assert closed == [True]
