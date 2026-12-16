"""Frozen TRAIN score on the earliest certified issue of each provider H1 bar."""

import math

import numpy as np

from gx1.audit import native_m5_price_fact_whole_h1_scientific_scores_v1 as scientific
from gx1.audit import native_m5_price_fact_whole_h1_support_v1 as support
from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import binary_summary, digest
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.contracts import native_m5_low_adverse_targets_v1 as joint

host, control = support.host, support.control
AXES = support.AXES
ROWS, H1 = support.ROWS, support.H1
SCI = 'M5_PRICE_FACT_AUX0_WHOLE_H1_SCI_20261216_002'
PLAN = control.pin(SCI + '_PLAN.json', 'a9b4f5892f1e8c4116a6556f96be31b0f96f66e567a49742f734e194d9c9651d')
TERMINAL = control.pin(SCI + '/TERMINAL.json', '62b6881c5034dbb6cdd37cb95f998c588b189e2558623adc95672c434587d409')
RESULT = control.pin(SCI + '/RESULT.json', 'd8d49bbf81e47c7eba861d55f8625d67767c5b828b185d53f501794270c2819a')
FINAL = control.pin(SCI + '_FINAL.receipt.json', 'c8c7bde37f4f18c89ff0cf6e26f911189d8d6448bb8cd0ffcca6a7203aca770e')
MANIFEST = control.pin(SCI + '_FINAL.manifest.json', 'a0831824b70f4d14f8df3fb79ea7472721d890b0fcf00f5e6085d2f037bcb985')
FORECAST = control.pin(SCI + '/TRAIN_FINAL.npz', '67dd88f7a9b8d767b4e01a2908ede9bb059d35fcaf9d827886d7af4e46751a0f')
TRUTH = control.pin(support.DATA + '/JOINT_TARGETS.npz', '491eb45c05b6cf6be53dbf49f9a1fb41ba8b352d97460135ddf2dfcb999d08fd')
FORECAST_KEYS = (*AXES, 'side_logits')
INPUTS = {'forecast': FORECAST, support.ROLE: TRUTH}
CERTIFIED, DISTINCT_BARS = 193317, 16602
SCHEMA = 'gx1_native_m5_whole_h1_one_certified_issue_per_bar_v1'
SCORE_FIELDS = ('known_count', 'true_negative_count', 'true_positive_count', 'AUC', 'Brier_mean', 'log_loss_mean',
                'mean_probability_positive', 'observed_positive_fraction', 'predicted_positive_count', 'recall_negative')


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('WHOLE_H1_BAR_READOUT_' + reason)


def _score_view(cell):
    return {key: cell[key] for key in SCORE_FIELDS}


def bindings():
    """Read exactly the published SCI002 FINAL metadata and registered joint TRAIN owners."""
    support_inputs, support_metadata, support_parents = support.bindings()
    plan, term, result, final, manifest = (host.read(ref) for ref in (PLAN, TERMINAL, RESULT, FINAL, MANIFEST))
    archive = {item['path']: item['sha256'] for item in manifest['members']}
    measured = result['measured']
    comparison = measured['comparison']
    forecast = measured['TRAIN_FINAL']
    _need(plan['name'] == final['name'] == manifest['name'] == SCI
          and term['plan'] == result['plan'] == final['plan'] == manifest['plan'] == PLAN
          and term['result'] == RESULT and term['claim'] == result['claim']
          and term['status'] == 'COMPLETE' and term['exit_code'] == 0 and term['source_unchanged'] is True
          and term['remaining_invocations'] == 0 and term['relaunch_allowed'] is False
          and term['test_data_used'] is result['test_data_used'] is measured['test_data_used'] is False
          and measured['TRAIN_only'] is measured['strict_prefix_restore_verified'] is True
          and measured['counts']['prediction_archive_readbacks'] == 1 and comparison['rows'] == ROWS
          and comparison['axis_proof'] == support_metadata['axis_proof'], 'COMPLETE_FROZEN_SCI002_TRAIN')
    _need(final['manifest'] == MANIFEST and final['label'] == manifest['label'] == 'FINAL'
          and final['independent_member_readback'] is final['fsync_file_and_parent'] is True
          and final['members_verified'] == len(manifest['members']) == len(archive)
          and all(archive.get(ref['path']) == ref['sha256'] for ref in (PLAN, TERMINAL, RESULT, FORECAST, term['claim']))
          and forecast['arrays'] == FORECAST and plan['inputs'][support.ROLE] == support_inputs[support.ROLE] == TRUTH,
          'ARCHIVED_FROZEN_FORECAST_AND_EXACT_TRAIN_TRUTH')
    references = comparison['joint50']['references']
    sci005 = references['SCI005']['per_tf']['H1']['binary']['S']
    prior = references['frozen_TRAIN_F64']['per_tf']['H1']['binary']['S']
    candidate = comparison['joint50']['candidate']['per_tf']['H1']['binary']['S']
    probability = support_metadata['h1_prior']['side']['probabilities'][1]
    _need(all(cell['known_count'] == CERTIFIED and cell['unique_target_starts'] == DISTINCT_BARS
              and cell['TRAIN_prior_positive_probability'] == probability for cell in (sci005, prior, candidate))
          and sci005['AUC'] == prior['AUC'] == .5 and math.isclose(sci005['Brier_mean'], prior['Brier_mean'], abs_tol=1e-14)
          and math.isclose(sci005['log_loss_mean'], prior['log_loss_mean'], abs_tol=1e-14), 'MATCHED_FROZEN_ISSUE_PRIORS')
    metadata = {'forecast_headers': forecast['array_headers'], 'support': support_metadata,
                'all_certified_issue_scores': {'SCI002': _score_view(candidate), 'frozen_TRAIN_prior': _score_view(prior)}}
    prepare(INPUTS, metadata)
    return dict(INPUTS), metadata, [PLAN, TERMINAL, RESULT, FINAL, MANIFEST, *support_parents]


def prepare(inputs, metadata):
    """Check roles and axes before either payload can be opened."""
    _need(inputs == INPUTS and set(metadata) == {'forecast_headers', 'support', 'all_certified_issue_scores'},
          'EXACT_INPUTS_AND_METADATA')
    support.prepare({support.ROLE: inputs[support.ROLE]}, metadata['support'])
    host.typed(inputs['forecast'], host.EVIDENCE / SCI / 'TRAIN_FINAL.npz')
    headers = metadata['forecast_headers']
    _need(all(headers[key] == metadata['support']['array_headers'][key] for key in AXES)
          and headers['side_logits']['dtype'] == '<f4' and headers['side_logits']['shape'] == [ROWS, 5],
          'FROZEN_SIDE_HEADERS_AND_MATCHED_AXES')


def _earliest_certified_by_bar(issue, starts, up, mask):
    known = np.flatnonzero(mask)
    targets = starts[known]
    _need(len(known) and np.all(issue[1:] > issue[:-1]) and np.all(targets >= issue[known])
          and np.all(targets[1:] >= targets[:-1]), 'CHRONOLOGICAL_CERTIFIED_TARGETS')
    distinct, first, inverse, counts = np.unique(targets, return_index=True, return_inverse=True, return_counts=True)
    earliest = known[first]
    _need(np.array_equal(up[earliest][inverse], up[known]), 'ONE_CERTIFIED_SIDE_PER_TARGET_BAR')
    return earliest, distinct, counts


def _score_selection(logits, up, issue, probability):
    prior_logit = np.log(probability / (1. - probability))
    arms = {'SCI002': logits, 'frozen_TRAIN_prior': np.full(len(logits), prior_logit, dtype=np.float64)}
    months = issue.astype('datetime64[ns]').astype('datetime64[M]').astype(str)
    pooled = {key: _score_view(binary_summary(values, up, train_positive_prior=probability))
              for key, values in arms.items()}
    ranks = {key: scientific._month_rank(values, up, months) for key, values in arms.items()}
    per_month = {}
    for month in np.unique(months):
        take = months == month
        per_month[str(month)] = {key: _score_view(binary_summary(values[take], up[take], train_positive_prior=probability))
                                 for key, values in arms.items()}
    rank = ranks['SCI002']
    _need(all((cell['pairs'], cell['supported_months']) == (rank['pairs'], rank['supported_months'])
              for cell in ranks.values()), 'SHARED_MONTH_PAIR_SUPPORT')
    return {'pooled': pooled, 'within_UTC_issue_month': {'comparable_pairs': rank['pairs'],
            'supported_months': rank['supported_months'], 'AUC': {key: value['AUC'] for key, value in ranks.items()}},
            'per_UTC_issue_month': per_month}


def _analyze(forecast, arrays, metadata):
    support_metadata = metadata['support']
    issue, source = (arrays[key] for key in AXES)
    _need(support.LOWER_NS <= issue[0] <= issue[-1] < support.UPPER_NS
          and source[0] >= 0 and np.all(source[1:] > source[:-1])
          and all(np.array_equal(forecast[key], arrays[key]) and digest(arrays[key]) == support_metadata['axis_proof'][key]
                  for key in AXES) and np.array_equal(issue, arrays['state__issue_ns']), 'AUTHENTIC_JOINED_TRAIN_AXES')
    truth = {key: arrays['state__' + key] for key in joint.JOINT_STATE_KEYS}
    truth['target_observation_certificate_ref'] = support_metadata['observation_certificate']
    masks = support.objective._joint_state_path_masks(
        truth, rows=ROWS, fold_upper_ns=support.UPPER_NS,
        observation_contracts=support_metadata['observation_contracts'], observation_role='TRAIN')
    side = masks['S'][:, H1]
    starts, ends, up = (truth[key][:, H1] for key in ('target_start_ns', 'validity_ns', 'side_up'))
    prior = support_metadata['h1_prior']['side']
    _need(int(side.sum()) == prior['count'] == CERTIFIED and digest(side) == prior['mask_sha256']
          and np.all(ends[side] < support.UPPER_NS)
          and [int((side & ~up).sum()), int((side & up).sum())] == support_metadata['h1_class_counts']['S'],
          'EXACT_CERTIFIED_WHOLE_H1_SUPPORT')
    selected, bar_starts, counts = _earliest_certified_by_bar(issue, starts, up, side)
    _need(len(selected) == prior['unique_target_starts'] == DISTINCT_BARS and counts.sum() == CERTIFIED,
          'EXACT_ONE_ISSUE_PER_DISTINCT_BAR')
    logits = forecast['side_logits'][:, H1]
    probability = prior['probabilities'][1]
    full = binary_summary(logits[side], up[side], train_positive_prior=probability)
    frozen = binary_summary(np.full(CERTIFIED, np.log(probability / (1. - probability))), up[side],
                            train_positive_prior=probability)
    _need(all(all(math.isclose(actual[key], expected[key], rel_tol=0., abs_tol=1e-12)
                  for key in SCORE_FIELDS)
              for actual, expected in ((full, metadata['all_certified_issue_scores']['SCI002']),
                                       (frozen, metadata['all_certified_issue_scores']['frozen_TRAIN_prior']))),
          'REPLAY_ORIGINAL_ISSUE_WEIGHTED_SCI002_AND_PRIOR')
    scores = _score_selection(logits[selected], up[selected], issue[selected], probability)
    return {'schema_version': SCHEMA, 'TRAIN_rows': ROWS, 'certified_issues': CERTIFIED, 'distinct_H1_bars': DISTINCT_BARS,
            'repeat_issues_excluded': CERTIFIED - DISTINCT_BARS, 'max_certified_issues_per_bar': int(counts.max()),
            'target': 'side_of_next_whole_provider_H1_bar_given_certified_side',
            'selection': 'earliest_chronological_certified_issue_per_distinct_provider_H1_target_start',
            'axis_proof': support_metadata['axis_proof'], 'physical_target_start_sha256': digest(bar_starts),
            'selected_issue_ns_sha256': digest(issue[selected]), 'selected_source_rows_sha256': digest(source[selected]),
            'first_selected_issue_ns': int(issue[selected[0]]), 'last_selected_issue_ns': int(issue[selected[-1]]),
            'first_target_start_ns': int(bar_starts[0]), 'last_target_start_ns': int(bar_starts[-1]),
            'frozen_TRAIN_prior_P_UP': probability, 'original_certified_issue_scores_reproduced': True,
            'original_certified_issue_score_abs_tolerance': 1e-12,
            'original_certified_issue_scores': metadata['all_certified_issue_scores'],
            **scores, 'fit_calls': 0, 'optimizer_updates': 0, 'NN_forwards': 0, 'DEV_rows': 0,
            'test_data_used': False, 'generalization_proven': False, 'economic_edge_proven': False}


def measure(inputs, metadata, guard):
    """Decode the frozen forecast first, then only the registered joint TRAIN state members."""
    _need(guard['enabled'] is True and not guard['active_inputs'] and not guard['physical_payload_opens']
          and not guard['denied_attempts'], 'GUARDED_PREPAYLOAD_ENTRY')
    prepare(inputs, metadata)
    forecast, truth = inputs['forecast'], inputs[support.ROLE]
    try:
        guard['active_inputs'] = [forecast['path']]
        archived = decode_selected(forecast, metadata['forecast_headers'], FORECAST_KEYS)
        guard['active_inputs'] = [truth['path']]
        state = decode_selected(truth, metadata['support']['array_headers'], support.MEMBERS)
    finally:
        guard['active_inputs'] = []
    _need(set(guard['physical_payload_opens']) == {forecast['path'], truth['path']} and not guard['denied_attempts'],
          'ONLY_TWO_TRAIN_ARCHIVES_OPENED')
    return {**_analyze(archived, state, metadata), 'forecast_arrays_decoded': len(FORECAST_KEYS),
            'joint_state_arrays_decoded': len(support.MEMBERS)}
