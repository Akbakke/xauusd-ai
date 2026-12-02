"""Pure survival-study worker; caller owns source inventory, admission and publication.

Existing observed-case models and their inventory remain unchanged. This worker
uses their certified population/F32 view join but never their targets or priors
as a survival loss, initializer or forecast input.
"""
from __future__ import annotations

import copy
import gc
import time

import numpy as np
import torch

from gx1.audit import native_m5_price_path_research_v1 as owner
from gx1.audit import native_m5_price_path_model_study_v1 as study
from gx1.models import native_m5_price_path_survival_v1 as survival

SCHEMA = 'gx1_native_m5_price_path_survival_study_v1'
ROLES = ('probe', 'initial', 'warm', 'cold', 'scientific')
PROCESSES = ('marginal_UP', 'marginal_DOWN', 'competing_ACT', 'competing_UP', 'competing_DOWN')
TIME_PROBABILITIES = (.25, .5, .75, .9)
PATH_FIELDS = ('endpoint_ns', 'path_mature', 'path_observed', 'scale_known', 'atr_asof',
               'atr_asof_available_ns', 'prefix_observed_until_ns', 'first_missing_open_ns')
EVENT_FIELDS = ('hit', 'hit_known', 'first_hit_bar_known', 'first_hit_interval_lower_ns',
                'first_hit_interval_upper_ns', 'event_available_ns', 'censor_reason')
COUNTERS = ('model_constructions', 'optimizer_constructions', 'NN_forwards', 'backward_calls',
            'optimizer_updates', 'constant_prediction_batches', 'skipped_no_risk_batches')


def need(ok, reason):
    if not bool(ok):
        raise ValueError('SURVIVAL_STUDY_' + reason)


def _read_bound(plan, binding):
    need(binding in plan['inputs'].values(), 'FLAT_TRANSITIVE_INPUT')
    return owner.read(binding)


def _packet(plan, base, population, raw_certificate, levels):
    certificate = base['certificates'][population]; binding = certificate['arrays']
    need(binding in plan['inputs'].values() and owner.ref(binding['path']) == binding, 'EVENT_ARRAY_BYTES')
    keys = PATH_FIELDS + tuple('path_event_' + key for key in EVENT_FIELDS)
    with np.load(binding['path'], allow_pickle=False) as archive:
        need(set(archive.files) == set(certificate['array_headers']), 'EVENT_ARRAY_INVENTORY')
        arrays = {key: archive[key] for key in keys}
    for key, value in arrays.items():
        expected = certificate['array_headers'][key]
        need(list(value.shape) == expected['shape'] and value.dtype.str == expected['dtype']
             and owner.digest(value) == expected['sha256'], 'EVENT_HEADER_' + key)
        value.flags.writeable = False
    issue = base['populations'][population]['targets']['issue_ns']
    source_rows = base['populations'][population]['source_rows']
    need(owner.digest(issue) == certificate['issue_ns_sha256']
         and owner.digest(source_rows) == certificate['source_rows_sha256']
         and len(issue) == certificate['rows']
         and raw_certificate['source_dataset'] == certificate['source_dataset']
         and raw_certificate['native_manifest'] == levels['native_source_ref'], 'EXACT_EVENT_AXIS_SOURCE')
    return {'issue_ns': issue, 'issue_path_contract': raw_certificate['target_contract'],
            'source_ref': raw_certificate['native_manifest'],
            **{key: arrays[key] for key in PATH_FIELDS},
            'events': {key: arrays['path_event_' + key] for key in EVENT_FIELDS}}


def prepare(plan):
    """One full population join/ledger compile; all later risk reads are bounded."""
    start = time.monotonic()
    need(plan.get('kind') == 'survival_tcn' and plan.get('role') in ROLES and plan.get('device') == 'cpu'
         and plan.get('fold_id') in ('F1', 'F2', 'F3', 'F4'), 'PLAN_COORDINATES')
    base = study.prepare_fold(plan)
    bindings = {p: {k: plan['inputs'][p + '_' + k + '_view'] for k in ('flat', 'category')}
                for p in ('fit', 'score')}
    study.attach_qualified_views(base, plan['inputs']['feature_qualification'], bindings)
    need('qualified_views' in base, 'QUALIFIED_F32_READER_REQUIRED')
    base['provider'] = None
    gc.collect()
    fit_certificate = base['certificates']['fit']; score_certificate = base['certificates']['score']
    need(fit_certificate['levels'] == score_certificate['levels']
         and fit_certificate['raw_parent'] == score_certificate['raw_parent'], 'ONE_SEALED_FIT_LEVEL_PARENT')
    levels = _read_bound(plan, fit_certificate['levels'])
    raw_complete = _read_bound(plan, fit_certificate['raw_parent'])
    need(raw_complete['status'] == 'COMPLETE' and raw_complete['materialization_stage'] == 'raw', 'COMPLETE_RAW_METADATA')
    raw_certificate = _read_bound(plan, raw_complete['raw_certificate'])
    need(raw_certificate['target_contract'] == survival.issue_path_contract(), 'EXACT_ISSUE_PATH_CONTRACT')
    compiled, ledger_proofs, timings = {}, {}, {}
    stats = None
    for population in ('fit', 'score'):
        t = time.monotonic()
        packet = _packet(plan, base, population, raw_certificate, levels)
        full = survival.risk_ledger(packet, fit_levels_document=levels, fold_id=plan['fold_id'],
            population_role=population.upper(), fold_upper_ns=base['certificates'][population]['upper_ns'])
        ledger_proofs[population] = {'ledger_sha256': full['ledger_sha256'],
            'issue_ns_sha256': full['full_issue_ns_sha256'], 'rows': full['full_population_rows'],
            'trajectories': full['trajectories'], 'risk_cells_total': full['risk_cells_total']}
        if population == 'fit':
            stats = survival.fit_risk_priors(full)
        compiled[population] = survival.compile_risk_batches(full)
        timings[population] = time.monotonic() - t
        del packet, full
        gc.collect()
    generic = {key: int(base[key]) for key in ('target_support_scan_passes', 'target_statistics_passes',
               'event_prior_fit_passes', 'regression_loss_scale_fit_passes', 'feature_archive_decodes')}
    generic['unused_generic_fit_stats_sha256'] = base['identity']['fit_stats_sha256']
    generic['purpose'] = 'rederive existing F32 qualification identity; never survival labels or priors'
    identity = survival.dataset._seal(copy.deepcopy({'fold_id': plan['fold_id'], 'kind': 'survival_tcn',
        'base_population_view_identity': base['identity'], 'feature_qualification': plan['inputs']['feature_qualification'],
        'view_bindings': bindings, 'levels': fit_certificate['levels'], 'raw_parent': fit_certificate['raw_parent'],
        'ledger_proofs': ledger_proofs, 'risk_prior_sha256': stats['contract_sha256'],
        'normalization_sha256': base['normalization']['contract_sha256'],
        'survival_recipe_sha256': survival.recipe()['contract_sha256']}), 'identity_sha256')
    # The cached reader needs rows/source rows/view metadata, not generic labels.
    for data in base['populations'].values():
        data.pop('targets', None); data.pop('active_targets', None)
    base['stats'] = None; base['heads'] = None
    return {'base': base, 'identity': identity, 'compiled': compiled, 'stats': stats,
        'ledger_proofs': ledger_proofs, 'generic_statistics_rederivation': generic,
        'statistical_risk_prior_fit_populations': 1, 'survival_packet_archive_decodes': 2,
        'prepare_seconds': time.monotonic() - start, 'ledger_prepare_seconds': timings,
        'counters': dict.fromkeys(COUNTERS, 0)}


def _validate(plan, prepared):
    need(plan.get('kind') == 'survival_tcn' and plan.get('device') == 'cpu'
         and plan.get('role') in ROLES and plan.get('fold_id') == prepared['identity']['fold_id'], 'STAGE_COORDINATES')
    for key in ('old_fold_manifest', 'fit_population_certificate', 'score_population_certificate'):
        need(plan['inputs'][key] == prepared['identity']['base_population_view_identity']['inputs'][key], 'PREPARED_INPUT_IDENTITY')
    need(plan['inputs']['feature_qualification'] == prepared['identity']['feature_qualification']
         and all(plan['inputs'][p + '_' + k + '_view'] == prepared['identity']['view_bindings'][p][k]
                 for p in ('fit', 'score') for k in ('flat', 'category')), 'PREPARED_VIEW_BINDINGS')


def _build(plan, prepared):
    prepared['counters']['model_constructions'] += 1
    return survival.build_model(profile_binding=prepared['base']['view']['profile_binding'], stats=prepared['stats'],
        normalization_sha256=prepared['base']['normalization']['contract_sha256'], device=plan['device'])


def _optimizer(model, prepared):
    prepared['counters']['optimizer_constructions'] += 1
    return survival.optimizer(model)


def _factory(model, prepared):
    value = {'kind': 'survival_tcn', 'identity': prepared['identity'],
        'model_sha256': survival.matched.state_proof(model.state_dict()),
        'RNG_sha256': survival.matched.state_proof(survival.matched._rng()),
        'risk_prior_sha256': model.stats['contract_sha256'],
        'view_contract_sha256': model.view_contract['contract_sha256'],
        'normalization_sha256': model.normalization_sha256,
        'parameter_names': [name for name, _ in model.named_parameters()],
        'module_modes': {name: part.training for name, part in model.named_modules()},
        'optimizer_updates': 0}
    return {**value, 'factory_sha256': survival.matched._sha(value)}


def _initial_reference(initial, prepared, model=None):
    need(type(initial) is dict and initial.get('kind') == 'survival_tcn' and initial.get('role') == 'initial'
         and initial.get('complete') is True and initial.get('identity') == prepared['identity']
         and initial.get('optimizer_updates') == 0
         and initial.get('full_FIT_rows') == prepared['ledger_proofs']['fit']['rows'], 'OWN_WHOLE_FIT_INITIAL')
    if model is not None:
        need(initial['factory'] == _factory(model, prepared), 'OWN_FRESH_INITIAL_FACTORY')


def _batch(prepared, population, batch_id):
    return survival.slice_risk_batch(prepared['compiled'][population], batch_id)


def _batches(prepared, population):
    return range(len(prepared['compiled'][population].offsets) - 1)


def _support(batch, stats):
    known = np.asarray(stats['head_known'], np.bool_)
    return known[batch['horizon'], batch['quantile'], batch['kind']]


def _loss(prediction, batch, stats):
    active = _support(batch, stats)
    if not active.any():
        return None, {'trajectory_NLL_sum': 0., 'observed_trajectories': 0, 'supports': {}, 'risk_cells_used': 0}
    loss, report = survival.trajectory_loss(prediction, batch, stats)
    report['risk_cells_used'] = int(batch['risk_cells'][active].sum())
    return loss, report


def _forward(model, view, batch, prepared):
    prepared['counters']['NN_forwards'] += 1
    return survival.forward_model(model, view, batch['issue_ns'])


def _constant(batch, prepared):
    value = survival.constant_prediction(batch['issue_ns'], prepared['stats'])
    value['logits_by_horizon'] = tuple(torch.from_numpy(z) for z in value['logits_by_horizon'])
    prepared['counters']['constant_prediction_batches'] += 1
    return value


def _compact(prediction):
    cdf = survival.integrate_cdf(prediction); n = len(prediction['issue_ns'])
    end = np.full((n, 5, 4, 5), np.nan, np.float64)
    valid = np.zeros(end.shape, np.bool_)
    leads = np.full((n, 5, 4, 5, len(TIME_PROBABILITIES)), -1, np.int16)
    reached = np.zeros(leads.shape, np.bool_)
    for h, output in enumerate(cdf['by_horizon']):
        curves = np.concatenate((output['marginal_UP_DOWN_CDF'], output['competing_ACT_CDF'][..., None],
                                 output['competing_UP_DOWN_CDF']), axis=-1)
        process_known = np.concatenate((output['marginal_valid'], output['ACT_valid'][..., None],
                         np.repeat(output['competing_direction_valid'][..., None], 2, axis=-1)), axis=-1)
        valid[:, h] = process_known[None]
        end[:, h] = curves[:, -1]
        for j, probability in enumerate(TIME_PROBABILITIES):
            crossing = curves >= probability
            exists = crossing.any(axis=1) & process_known[None]
            reached[:, h, :, :, j] = exists
            leads[:, h, :, :, j] = np.where(exists, crossing.argmax(axis=1) + 1, -1).astype(np.int16)
    return {'end_CDF': end, 'prediction_valid': valid,
            'first_hit_time_quantile_upper_lead': leads, 'time_quantile_reached': reached}


def _summary():
    return {'rows': 0, 'NLL_sum': 0., 'trajectory_count': 0, 'risk_cells_used': 0, 'supports': {}}


def _add(summary, report, rows):
    summary['rows'] += rows; summary['NLL_sum'] += report['trajectory_NLL_sum']
    summary['trajectory_count'] += report['observed_trajectories']; summary['risk_cells_used'] += report['risk_cells_used']
    for key, count in report['supports'].items(): summary['supports'][key] = summary['supports'].get(key, 0) + count


def _finish(summary):
    return {**summary, 'NLL_mean': summary['NLL_sum'] / summary['trajectory_count'] if summary['trajectory_count'] else None,
            'status': 'MEASURED' if summary['trajectory_count'] else 'UNKNOWN_NO_SUPPORTED_TRAJECTORY',
            'reduction': 'sum_NLL_over_observed_trajectories_divided_by_trajectory_count'}


def _score(model, prepared, population, *, save=False):
    summary = _summary(); output = None
    n = prepared['ledger_proofs'][population]['rows']
    if save:
        output = {'issue_ns': np.empty(n, np.int64), 'source_rows': np.empty(n, np.int64),
            'end_CDF': np.full((n, 5, 4, 5), np.nan, np.float64), 'prediction_valid': np.zeros((n, 5, 4, 5), np.bool_),
            'first_hit_time_quantile_upper_lead': np.full((n, 5, 4, 5, 4), -1, np.int16),
            'time_quantile_reached': np.zeros((n, 5, 4, 5, 4), np.bool_)}
    modes = {name: part.training for name, part in model.named_modules()} if model is not None else {}
    if model is not None: model.eval()
    start = time.monotonic()
    try:
        with torch.no_grad():
            for batch_id in _batches(prepared, population):
                batch = _batch(prepared, population, batch_id); rows = batch['issue_rows']
                if model is None: prediction = _constant(batch, prepared)
                else: prediction = _forward(model, study._reader(prepared['base'], population)(rows), batch, prepared)
                _, report = _loss(prediction, batch, prepared['stats'])
                _add(summary, report, len(rows))
                if save:
                    compact = _compact(prediction)
                    output['issue_ns'][rows] = batch['issue_ns']
                    output['source_rows'][rows] = prepared['base']['populations'][population]['source_rows'][rows]
                    for key, value in compact.items(): output[key][rows] = value
    finally:
        if model is not None:
            for name, part in model.named_modules(): part.training = modes[name]
    if output is not None:
        output.update(schema_version=SCHEMA + '_SCORE_predictions', identity=prepared['identity'],
            timeframes=list(survival.TF), size_level_names=['q25', 'q50', 'q75', 'q90'], processes=list(PROCESSES),
            time_quantile_probabilities=list(TIME_PROBABILITIES), wall_lead_slots=list(survival.LEADS),
            time_interval='known upper lead L means (issue+(L-1)*300s,issue+L*300s]; -1 is not reached or unsupported',
            prediction_validity='finite own-FIT head support; independent of later target availability',
            conditional_on_hit_renormalization=False, full_lead_tensor_saved=False,
            unconditional_calibration_proven=False)
    return _finish(summary), output, time.monotonic() - start


def _step(model, opt, prepared, batch_id):
    batch = _batch(prepared, 'fit', batch_id); rows = batch['issue_rows']
    proof = {'batch_id': batch_id, 'rows': len(rows), 'issue_rows_sha256': owner.digest(rows),
        'issue_ns_sha256': owner.digest(batch['issue_ns']), 'ledger_sha256': batch['ledger_sha256'],
        'source_rows_sha256': owner.digest(prepared['base']['populations']['fit']['source_rows'][rows])}
    if not _support(batch, prepared['stats']).any():
        prepared['counters']['skipped_no_risk_batches'] += 1
        return {**proof, 'updated': False, 'status': 'UNKNOWN_NO_SUPPORTED_TRAJECTORY'}, {
            'rows': len(rows), 'view_seconds': 0., 'compute_seconds': 0.}
    t = time.monotonic(); view = study._reader(prepared['base'], 'fit')(rows); view_seconds = time.monotonic() - t
    t = time.monotonic(); model.train(); opt.zero_grad(set_to_none=True)
    prediction = _forward(model, view, batch, prepared)
    loss, report = _loss(prediction, batch, prepared['stats'])
    loss.backward(); prepared['counters']['backward_calls'] += 1
    torch.nn.utils.clip_grad_norm_(model.parameters(), survival.recipe()['gradient_clip_norm'], error_if_nonfinite=True)
    opt.step(); opt.zero_grad(set_to_none=True); prepared['counters']['optimizer_updates'] += 1
    need(all(bool(torch.isfinite(p).all()) for p in model.parameters()), 'FINITE_UPDATED_MODEL')
    seconds = time.monotonic() - t
    return {**proof, 'updated': True, 'view_sha256': owner.digest(view['flat_f32']), 'loss': float(loss.detach()),
            'trajectory_NLL_sum': report['trajectory_NLL_sum'], 'trajectory_count': report['observed_trajectories'],
            'supports': report['supports']}, {'rows': len(rows), 'view_seconds': view_seconds, 'compute_seconds': seconds}


def _checkpoint(model, opt, cursor, curves=()):
    return survival.checkpoint(model, opt, cursor=cursor, curves=list(curves))


def _probe(plan, prepared):
    model = _build(plan, prepared); before = _factory(model, prepared)
    measurements = []; rows_total = 0; compute = 0.
    model.eval()
    with torch.no_grad():
        for population in ('fit', 'score'):
            ids = list(_batches(prepared, population))
            for batch_id in dict.fromkeys((ids[0], ids[-1])):
                batch = _batch(prepared, population, batch_id); rows = batch['issue_rows']
                t = time.monotonic(); view = study._reader(prepared['base'], population)(rows); view_seconds = time.monotonic() - t
                t = time.monotonic()
                prediction = _forward(model, view, batch, prepared)
                _, report = _loss(prediction, batch, prepared['stats']); _compact(prediction)
                elapsed = time.monotonic() - t; rows_total += len(rows); compute += elapsed
                measurements.append({'population': population, 'batch_id': batch_id, 'rows': len(rows),
                    'view_seconds': view_seconds, 'compute_seconds': elapsed,
                    'trajectory_count': report['observed_trajectories'], 'issue_ns_sha256': owner.digest(batch['issue_ns'])})
    model.train()
    need(_factory(model, prepared) == before, 'PROBE_FACTORY_NONMUTATION')
    return {'probe_rows': rows_total, 'probe_compute_seconds': compute, 'probe_panels': measurements,
            'whole_FIT_INITIAL': False, 'factory': before}


def run_stage(plan, prepared, *, initial_reference=None, resume_checkpoint=None, expected_next_proof=None):
    """One role; root authenticates parents, process lifecycle, admission and publication."""
    _validate(plan, prepared); role = plan['role']; started = time.monotonic()
    need((resume_checkpoint is not None) == (role == 'cold')
         and (expected_next_proof is not None) == (role == 'cold'), 'ONLY_COLD_TECHNICAL_RESUME')
    need((initial_reference is not None) == (role in ('warm', 'cold', 'scientific')), 'COMPLETED_INITIAL_REQUIRED')
    before_counts = dict(prepared['counters'])
    if role == 'probe':
        result = _probe(plan, prepared)
    elif role == 'initial':
        model = _build(plan, prepared); factory = _factory(model, prepared)
        metric, _, seconds = _score(model, prepared, 'fit')
        need(factory == _factory(model, prepared), 'INITIAL_FACTORY_NONMUTATION')
        constant, _, baseline_seconds = _score(None, prepared, 'fit')
        result = {'factory': factory, 'full_FIT_rows': prepared['ledger_proofs']['fit']['rows'],
                  'full_FIT_NLL': metric, 'constant_full_FIT_NLL': constant,
                  'full_FIT_score_seconds': seconds, 'constant_score_seconds': baseline_seconds,
                  'whole_FIT_INITIAL': True}
    elif role in ('warm', 'cold'):
        _initial_reference(initial_reference, prepared)
        n = prepared['ledger_proofs']['fit']['rows']; budget = survival.fixed_training_budget(n)
        need(n > 96 and 0 < budget['actual_tail_rows'] < 96, 'REAL_TECHNICAL_TAIL')
        first, tail = 0, budget['batches_per_pass'] - 1
        if role == 'warm':
            model = _build(plan, prepared); _initial_reference(initial_reference, prepared, model)
            opt = _optimizer(model, prepared); steps = []; timings = []
            for batch_id in (first, tail):
                step, timing = _step(model, opt, prepared, batch_id)
                need(step['updated'], 'TECHNICAL_PANEL_WITHOUT_RISK'); steps.append(step); timings.append(timing)
            cp2 = _checkpoint(model, opt, 2)
            third, timing = _step(model, opt, prepared, first)
            need(third['updated'], 'TECHNICAL_PANEL_WITHOUT_RISK'); timings.append(timing)
            cp3 = _checkpoint(model, opt, 3)
            result = {'checkpoint': cp2, 'checkpoint_proof': survival.matched.state_proof(cp2),
                'next_checkpoint_proof': survival.matched.state_proof(cp3), 'next_step': third,
                'steps': steps, 'technical_timing': timings, 'process_identity': study._process_identity(), 'technical_only': True}
        else:
            warm = expected_next_proof
            need(warm.get('identity') == prepared['identity'] and warm.get('kind') == 'survival_tcn'
                 and warm.get('role') == 'warm' and warm.get('complete') is True
                 and warm['checkpoint_proof'] == survival.matched.state_proof(resume_checkpoint)
                 and resume_checkpoint['cursor'] == 2 and resume_checkpoint['curves'] == [], 'OWN_TECHNICAL_CHECKPOINT')
            need(warm['process_identity'] != study._process_identity(), 'SEPARATE_COLD_PROCESS')
            study._stopped(warm['process_identity'])
            model, opt = survival.restore_checkpoint(resume_checkpoint,
                profile_binding=prepared['base']['view']['profile_binding'], stats=prepared['stats'],
                normalization_sha256=prepared['base']['normalization']['contract_sha256'], device=plan['device'])
            prepared['counters']['model_constructions'] += 1; prepared['counters']['optimizer_constructions'] += 1
            need(survival.matched.state_proof(_checkpoint(model, opt, 2)) == warm['checkpoint_proof'], 'EXACT_RESTORED_STATE')
            step, timing = _step(model, opt, prepared, first); cp3 = _checkpoint(model, opt, 3)
            need(step == warm['next_step'] and survival.matched.state_proof(cp3) == warm['next_checkpoint_proof'], 'EXACT_COLD_NEXT_STEP')
            result = {'checkpoint': cp3, 'checkpoint_proof': survival.matched.state_proof(cp3), 'next_step': step,
                'technical_timing': [timing], 'technical_only': True, 'separate_stopped_parent_verified': True}
    else:
        model = _build(plan, prepared); _initial_reference(initial_reference, prepared, model)
        initial, _, initial_seconds = _score(model, prepared, 'fit')
        need(initial == initial_reference['full_FIT_NLL'], 'SAME_WHOLE_FIT_INITIAL')
        opt = _optimizer(model, prepared); updates = 0
        curves = [{'pass': 0, 'optimizer_updates': 0, 'full_FIT_NLL': initial}]; score_seconds = [initial_seconds]
        budget = survival.fixed_training_budget(prepared['ledger_proofs']['fit']['rows'])
        for pass_id in range(1, survival.matched.PASSES + 1):
            for batch_id in _batches(prepared, 'fit'):
                step, _ = _step(model, opt, prepared, batch_id); updates += int(step['updated'])
            metric, _, seconds = _score(model, prepared, 'fit')
            curves.append({'pass': pass_id, 'optimizer_updates': updates, 'full_FIT_NLL': metric}); score_seconds.append(seconds)
        need(updates <= budget['maximum_optimizer_updates'], 'FIXED_TWO_PASS_UPDATE_BUDGET')
        score, packet, seconds = _score(model, prepared, 'score', save=True)
        cp = _checkpoint(model, opt, updates, curves)
        result = {'checkpoint': cp, 'checkpoint_proof': survival.matched.state_proof(cp), 'curves': curves,
            'full_FIT_score_seconds': score_seconds, 'SCORE_NLL': score, 'SCORE_score_seconds': seconds,
            'SCORE_predictions': packet, 'complete_two_fresh_passes': True,
            'scheduled_batches': survival.matched.PASSES * budget['batches_per_pass'],
            'maximum_optimizer_updates': budget['maximum_optimizer_updates'], 'technical_checkpoint_as_initializer': False}
    counts = {key: prepared['counters'][key] - before_counts[key] for key in COUNTERS}
    return {'schema_version': SCHEMA + '_result', 'kind': 'survival_tcn', 'role': role, 'identity': prepared['identity'],
        'complete': True, 'seconds': time.monotonic() - started, 'peak_RSS_bytes': study._rss(),
        'prepare_seconds': prepared['prepare_seconds'], 'ledger_prepare_seconds': prepared['ledger_prepare_seconds'],
        'generic_statistics_rederivation': prepared['generic_statistics_rederivation'],
        'statistical_risk_prior_fit_populations': prepared['statistical_risk_prior_fit_populations'],
        'survival_packet_archive_decodes': prepared['survival_packet_archive_decodes'],
        'normalization_fits': 0, 'model_fits': int(counts['optimizer_updates'] > 0),
        'statistical_prior_scope': 'own FIT global risk rates; one-class/unsupported remain unknown',
        'censoring_independence_proven': False, 'unconditional_calibration_proven': False,
        'full_joint_price_path_likelihood': False, 'Entry_authority': False, **counts, **result}
