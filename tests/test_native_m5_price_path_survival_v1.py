"""Synthetic mechanics for censor-aware timing; no genuine fitting or utility claim."""
import copy
import math

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_price_path_dataset_v1 as d
from gx1.models import native_m5_price_path_survival_v1 as s

T = s.TICK
START = 1704700800000000000  # Monday 2024-01-08 08:00 UTC.
SOURCE = {'path': '/synthetic/native.json', 'sha256': 'a' * 64}
NORM = 'b' * 64


def panel(n=4):
    issue = START + np.arange(n, dtype=np.int64) * T
    end = issue[:, None] + np.asarray(s.LEADS, np.int64)[None] * T
    cutoff = int(end.max() + T)
    shape, eshape = (n, 5), (n, 5, 2, 4)
    packet = {'issue_ns': issue, 'issue_path_contract': d.issue_path_contract(), 'source_ref': SOURCE,
        'endpoint_ns': end, 'path_mature': np.ones(shape, np.bool_),
        'path_observed': np.ones(shape, np.bool_), 'scale_known': np.ones(shape, np.bool_),
        'atr_asof': np.ones(shape, np.float64), 'atr_asof_available_ns': np.broadcast_to(issue[:, None], shape).copy(),
        'first_missing_open_ns': np.full(shape, -1, np.int64), 'prefix_observed_until_ns': end.copy(),
        'mfe_atr': np.broadcast_to(np.arange(1., n + 1.)[:, None, None], (n, 5, 2)).copy()}
    events = {key: np.zeros(eshape, np.bool_) for key in ('hit', 'hit_known', 'first_hit_bar_known')}
    events['hit_known'][:] = True
    events.update(first_hit_interval_lower_ns=np.full(eshape, -1, np.int64),
        first_hit_interval_upper_ns=np.full(eshape, -1, np.int64),
        event_available_ns=np.broadcast_to(end[..., None, None], eshape).copy(),
        censor_reason=np.full(eshape, 2, np.int8))
    for row, sides in ((0, (0,)), (1, (1,)), (2, (0, 1))):
        for side in sides:
            events['hit'][row, :, side] = True
            events['first_hit_bar_known'][row, :, side] = True
            events['first_hit_interval_lower_ns'][row, :, side] = issue[row]
            events['first_hit_interval_upper_ns'][row, :, side] = issue[row] + T
            events['event_available_ns'][row, :, side] = issue[row] + T
            events['censor_reason'][row, :, side] = 0
    packet['events'] = events
    original = {'rows': n, 'lower_ns': int(issue[0]), 'upper_ns': cutoff,
                'issue_ns_sha256': d.digest(issue), 'source_rows_sha256': 'c' * 64}
    levels, _, _ = d.fit_levels(packet, fold_id='F1', source_ref=SOURCE, original_population=original)
    return packet, levels, cutoff


def ledger(packet, levels, cutoff, **kwargs):
    return s.risk_ledger(packet, fit_levels_document=levels, fold_id='F1',
                         population_role='FIT', fold_upper_ns=cutoff, **kwargs)


def tensor_prediction(issue, stats):
    prediction = s.constant_prediction(issue, stats)
    prediction['logits_by_horizon'] = tuple(torch.tensor(v, requires_grad=True) for v in prediction['logits_by_horizon'])
    return prediction


def synthetic_view(n):
    # Normalized-layout fixture only; no genuine source or normalization claim.
    c = s.matched.contract()
    sequence = np.zeros((n, *c['sequence_shape']), np.float32)
    static = np.zeros((n, c['static_encoded_width']), np.float32); static[:, 0] = 1.
    return {'sequence_f32': sequence, 'static_onehot_f32': static,
        'static_cat_i64': np.zeros((n, len(c['ctx_cat_names'])), np.int64),
        'flat_f32': np.concatenate((sequence.reshape(n, -1), static), axis=1),
        'contract_sha256': c['contract_sha256'], 'normalization_sha256': NORM}


def test_sparse_marginals_and_competing_have_distinct_risk_sets_and_exact_bar_intervals():
    packet, levels, cutoff = panel(); value = ledger(packet, levels, cutoff)
    assert value['trajectories'] == 4 * 5 * 4 * 3
    low, high = s.event_intervals(value)
    hit = value['event_lead'] > 0
    assert np.all(high[hit] - low[hit] == T) and np.all(high[~hit] == -1)
    row0_down = (value['row'] == 0) & (value['horizon'] == 4) & (value['quantile'] == 0) & (value['kind'] == 1)
    row0_comp = (value['row'] == 0) & (value['horizon'] == 4) & (value['quantile'] == 0) & (value['kind'] == 2)
    assert value['risk_cells'][row0_down].tolist() == [288]
    assert value['risk_cells'][row0_comp].tolist() == [1]
    assert value['side'][row0_comp].tolist() == [1]


def test_same_bar_is_ACT_event_with_SIDE_unknown():
    packet, levels, cutoff = panel(); value = ledger(packet, levels, cutoff, rows=np.array([2], np.int64))
    competing = value['kind'] == 2
    assert np.all(value['event_lead'][competing] == 1)
    assert np.all(value['side'][competing] == -1)
    assert np.all(value['risk_cells'] == 1)


def test_postgap_hit_is_diagnostic_and_prefix_risk_stops_before_missing_bar():
    packet, levels, cutoff = panel()
    packet['path_observed'][0, 4] = False
    packet['first_missing_open_ns'][0, 4] = packet['issue_ns'][0] + 3 * T
    packet['prefix_observed_until_ns'][0, 4] = packet['issue_ns'][0] + 3 * T
    e = packet['events']
    e['hit_known'][0, 4, 1] = False; e['event_available_ns'][0, 4, 1] = -1; e['censor_reason'][0, 4, 1] = 3
    e['first_hit_bar_known'][0, 4, 0] = False
    e['first_hit_interval_lower_ns'][0, 4, 0] = packet['issue_ns'][0] + 3 * T
    e['first_hit_interval_upper_ns'][0, 4, 0] = packet['issue_ns'][0] + 5 * T
    e['event_available_ns'][0, 4, 0] = packet['issue_ns'][0] + 5 * T
    e['censor_reason'][0, 4, 0] = 1
    value = ledger(packet, levels, cutoff)
    take = (value['row'] == 0) & (value['horizon'] == 4)
    assert np.all(value['risk_cells'][take] == 3) and np.all(value['event_lead'][take] == -1)
    assert value['post_gap_occurrence_diagnostic_counts'][4, 0].tolist() == [1] * 4
    assert value['post_gap_risk_cells'] == 0


def test_strict_score_split_excludes_at_cutoff_bar_and_accounts_zero_prefix():
    packet, levels, _ = panel()
    packet['issue_ns'] += 2 * 86400_000_000_000
    packet['endpoint_ns'] += 2 * 86400_000_000_000
    packet['atr_asof_available_ns'] += 2 * 86400_000_000_000
    for key in ('first_hit_interval_lower_ns', 'first_hit_interval_upper_ns', 'event_available_ns'):
        a = packet['events'][key]; a[a >= 0] += 2 * 86400_000_000_000
    cutoff = int(packet['issue_ns'][-1] + T)
    packet['path_mature'] = packet['endpoint_ns'] < cutoff
    packet['path_observed'] &= packet['path_mature']
    packet['prefix_observed_until_ns'] = np.minimum(packet['endpoint_ns'], cutoff - T)
    e = packet['events']; unknown = ~e['hit'] & ~packet['path_observed'][..., None, None]
    e['hit_known'][unknown] = False; e['event_available_ns'][unknown] = -1; e['censor_reason'][unknown] = 4
    value = s.risk_ledger(packet, fit_levels_document=levels, fold_id='F1',
                          population_role='SCORE', fold_upper_ns=cutoff)
    assert not (value['row'] == 3).any()
    assert value['zero_observed_risk_trajectories'].sum() > 0
    low, high = s.event_intervals(value); assert np.all(high[high >= 0] < cutoff)
    with pytest.raises(ValueError, match='EXACT_FULL_FIT_LEDGER'):
        s.fit_risk_priors(value)


def test_finite_global_risk_prior_is_event_cells_over_risk_cells_and_one_class_is_unknown():
    packet, levels, cutoff = panel(); value = ledger(packet, levels, cutoff)
    stats = s.fit_risk_priors(value)
    assert stats['probabilities'][0][0] == [.5, .5, .75, .5]
    assert stats['probabilities'][1][0][2] == .5  # 3 events / (3 event cells + 3 no-event cells).
    assert stats['statistical_risk_prior_fit_populations'] == 1 and stats['model_fits'] == 0
    changed = copy.deepcopy(value)
    changed['event_lead'][:] = -1; changed['side'][:] = -1
    changed['ledger_sha256'] = s._ledger_seal(changed)
    unsupported = s.fit_risk_priors(changed)
    assert np.asarray(unsupported['head_known']).sum() == 0
    assert unsupported['probabilities'][0][0] == [None] * 4
    prediction = s.constant_prediction(packet['issue_ns'], unsupported)
    assert np.isnan(prediction['logits_by_horizon'][0]).all()
    with pytest.raises(ValueError, match='UNKNOWN_NO_SUPPORTED_HAZARD_HEAD'):
        s.build_model(profile_binding=s.matched.contract()['profile_binding'], stats=unsupported,
                      normalization_sha256=NORM, device='cpu')


def test_loss_is_sum_per_trajectory_then_mean_not_mean_risk_cell():
    packet, levels, cutoff = panel(); value = ledger(packet, levels, cutoff); stats = s.fit_risk_priors(value)
    prediction = tensor_prediction(packet['issue_ns'], stats)
    loss, report = s.trajectory_loss(prediction, value, stats)
    expected = []
    for h, q, kind, cells, event, side in zip(value['horizon'], value['quantile'], value['kind'],
            value['risk_cells'], value['event_lead'], value['side']):
        p = stats['probabilities'][h][q][kind]; hit = int(event > 0)
        nll = -(int(cells) - hit) * math.log1p(-p) - hit * math.log(p)
        if kind == 2 and hit and side >= 0:
            direction = stats['probabilities'][h][q][3]
            nll -= math.log(direction if side else 1 - direction)
        expected.append(nll)
    assert abs(loss.item() - np.mean(expected)) < 1e-12
    assert report['observed_trajectories'] == len(expected)
    assert report['reduction'] == 'trajectory_sum_then_mean'
    loss.backward()


def test_samebar_has_exact_zero_direct_gradient_to_free_SIDE_parameters():
    packet, levels, cutoff = panel(); stats = s.fit_risk_priors(ledger(packet, levels, cutoff))
    batch = ledger(packet, levels, cutoff, rows=np.array([2], np.int64))
    model = s.build_model(profile_binding=s.matched.contract()['profile_binding'], stats=stats,
                          normalization_sha256=NORM, device='cpu')
    prediction = s.forward_model(model, synthetic_view(1), batch['issue_ns'])
    loss, _ = s.trajectory_loss(prediction, batch, stats); loss.backward()
    side = [p for name, p in model.named_parameters() if '_SIDE.' in name]
    assert len(side) == 40 and all(p.requires_grad for p in side)
    assert all(p.grad is None or torch.count_nonzero(p.grad).item() == 0 for p in side)
    assert model.heads['h0_q0_ACT'].bias.grad.abs().item() > 0
    # This is a data-gradient statement, never an AdamW-decay/momentum update claim.


def test_nonrisk_future_logits_cannot_poison_loss_or_receive_gradient():
    packet, levels, cutoff = panel(); stats = s.fit_risk_priors(ledger(packet, levels, cutoff))
    batch = ledger(packet, levels, cutoff, rows=np.array([2], np.int64))
    prediction = s.constant_prediction(batch['issue_ns'], stats)
    poisoned = []
    for a in prediction['logits_by_horizon']:
        a[:, 1:, :, :] = np.nan
        poisoned.append(torch.tensor(a, requires_grad=True))
    prediction['logits_by_horizon'] = tuple(poisoned)
    loss, _ = s.trajectory_loss(prediction, batch, stats); loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.count_nonzero(z.grad[:, 1:]).item() == 0 for z in poisoned)


def test_calendar_CDF_uses_no_target_future_mask_and_competing_masses_sum_to_ACT():
    packet, levels, cutoff = panel(); stats = s.fit_risk_priors(ledger(packet, levels, cutoff))
    friday = np.array([1705082400000000000], np.int64)  # Friday 2024-01-12 18:00 UTC.
    clock = s.prediction_clock(friday); assert clock.sum() == 48
    prediction = s.constant_prediction(friday, stats)
    result = s.integrate_cdf(prediction)
    for h, p in enumerate(result['by_horizon']):
        np.testing.assert_allclose(p['competing_UP_DOWN_CDF'].sum(axis=-1), p['competing_ACT_CDF'], atol=1e-14)
        assert np.nanmax(p['competing_ACT_CDF']) <= 1
    d1 = result['by_horizon'][-1]['competing_ACT_CDF']
    assert np.array_equal(d1[:, 48:], np.broadcast_to(d1[:, 47:48], d1[:, 48:].shape))
    assert result['target_future_availability_used'] is False


def test_factory_START_matches_analytic_constant_and_restore_binds_own_stats():
    packet, levels, cutoff = panel(); stats = s.fit_risk_priors(ledger(packet, levels, cutoff))
    args = dict(profile_binding=s.matched.contract()['profile_binding'], stats=stats,
                normalization_sha256=NORM, device='cpu')
    model = s.build_model(**args); view = synthetic_view(4)
    actual = s.integrate_cdf(s.forward_model(model, view, packet['issue_ns']))
    baseline = s.integrate_cdf(s.constant_prediction(packet['issue_ns'], stats))
    for a, b in zip(actual['by_horizon'], baseline['by_horizon']):
        np.testing.assert_allclose(a['competing_ACT_CDF'], b['competing_ACT_CDF'], atol=2e-7)
    opt = s.optimizer(model); saved = s.checkpoint(model, opt, cursor=0, curves=[])
    proof = s.matched.state_proof(saved)
    restored, restored_opt = s.restore_checkpoint(saved, **args)
    assert s.matched.state_proof(s.checkpoint(restored, restored_opt, cursor=0, curves=[])) == proof
    wrong = copy.deepcopy(saved); wrong['normalization_sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='EXACT_RESTORE_CONTRACT'):
        s.restore_checkpoint(wrong, **args)
    assert s.fixed_training_budget(97)['actual_tail_rows'] == 1
    assert s.fixed_training_budget(97)['maximum_optimizer_updates'] == 4


@pytest.mark.parametrize('fault', ['negative_without_full', 'future_scale', 'sentinel_scale', 'late_first_before_gap', 'wrong_FIT_axis'])
def test_causal_and_censor_metadata_fail_closed(fault):
    packet, levels, cutoff = panel()
    if fault == 'negative_without_full':
        packet['path_observed'][3, 4] = False
    elif fault == 'future_scale':
        packet['atr_asof_available_ns'][0, 0] = packet['issue_ns'][0] + T
    elif fault == 'sentinel_scale':
        packet['atr_asof_available_ns'][0, 0] = -1
    elif fault == 'late_first_before_gap':
        packet['path_observed'][0, 4] = False
        packet['prefix_observed_until_ns'][0, 4] = packet['issue_ns'][0]
        packet['first_missing_open_ns'][0, 4] = packet['issue_ns'][0]
    else:
        packet['issue_ns'][0] += T
    with pytest.raises(ValueError, match='NATIVE_PATH_SURVIVAL'):
        ledger(packet, levels, cutoff)


def test_likelihood_rejects_mutated_ledger_seal():
    packet, levels, cutoff = panel(); value = ledger(packet, levels, cutoff)
    stats = s.fit_risk_priors(value)
    prediction = tensor_prediction(packet['issue_ns'], stats)
    value['event_lead'][0] = -1
    with pytest.raises(ValueError, match='LOSS_IDENTITY'):
        s.trajectory_loss(prediction, value, stats)


def test_compiled_batches_own_locked_arrays_and_bounded_slice_matches_full_loss():
    packet, levels, cutoff = panel(); full = ledger(packet, levels, cutoff)
    stats = s.fit_risk_priors(full)
    full_loss, _ = s.trajectory_loss(tensor_prediction(full['issue_ns'], stats), full, stats)
    compiled = s.compile_risk_batches(full)
    original_issue = full['issue_ns'].copy()
    full['issue_ns'][0] = 0; full['event_lead'][:] = -1
    full['timeframes'][0] = 'mutated_caller_metadata'
    batch = s.slice_risk_batch(compiled, 0)
    assert np.array_equal(batch['issue_ns'], original_issue)
    assert batch['timeframes'] == list(s.TF) and batch['parent_ledger_sha256'] == stats['FIT_ledger_sha256']
    assert batch['parent_diagnostics']['scope'] == 'full_parent_ledger_not_batch_counts'
    assert 'post_gap_occurrence_diagnostic_counts' not in batch
    assert batch['ledger_sha256'] == s._ledger_seal(batch)
    batch_loss, _ = s.trajectory_loss(tensor_prediction(batch['issue_ns'], stats), batch, stats)
    assert batch_loss.item() == full_loss.item()
    with pytest.raises(ValueError):
        compiled.arrays['row'][0] = 999
    with pytest.raises(ValueError):
        compiled.arrays['row'].flags.writeable = True
    with pytest.raises(ValueError, match='EXACT_FULL_FIT_LEDGER'):
        s.fit_risk_priors(batch)


def test_compiled_B96_tail_has_local_record_rows_and_preserves_full_source_positions():
    packet, levels, cutoff = panel(97); full = ledger(packet, levels, cutoff)
    compiled = s.compile_risk_batches(full)
    assert len(compiled.offsets) == 3
    first, tail = s.slice_risk_batch(compiled, 0), s.slice_risk_batch(compiled, 1)
    assert len(first['issue_ns']) == 96 and len(tail['issue_ns']) == 1
    assert first['issue_rows'].tolist() == list(range(96)) and tail['issue_rows'].tolist() == [96]
    assert np.all(tail['row'] == 0) and tail['issue_ns'][0] == packet['issue_ns'][96]
    assert first['trajectories'] + tail['trajectories'] == full['trajectories']
    assert first['risk_cells_total'] + tail['risk_cells_total'] == full['risk_cells_total']
    with pytest.raises(ValueError, match='RISK_BATCH_ID'):
        s.slice_risk_batch(compiled, 2)
    with pytest.raises(ValueError, match='FIXED_RISK_BATCH_ROWS'):
        s.compile_risk_batches(full, batch_rows=95)
