"""Synthetic provenance/algebra qualification only; never actual OOF producers."""
import copy
import hashlib
import json
import numpy as np
import pytest
from gx1.models import native_chronological_oof_profile_v1 as oof
from gx1.models import native_frozen_logit_calibration_v1 as old
from gx1.models import native_frozen_task_probability_pool_v1 as old_pool


def ref(name):
    return {'path': '/synthetic/OOF/' + name, 'sha256': hashlib.sha256(name.encode()).hexdigest()}


def hash_name(name):
    return hashlib.sha256(name.encode()).hexdigest()


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


@pytest.fixture(scope='module')
def data():
    procedure = ref('PREDECLARED_PROCEDURE.json'); seal = ref('AFTER_F1_F2_META_SEAL.json')
    populations = {}; pairs = {}; descriptors = {}
    for k, fold in enumerate(('F1', 'F2', 'F3', 'F4')):
        spec = oof.fold_spec(fold); n = spec['score_rows']; rng = np.random.default_rng(913 + k)
        issue = spec['score_lower_ns'] + np.arange(n, dtype=np.int64) * oof.TICK_NS
        source = (k + 1) * 1_000_000 + np.arange(n, dtype=np.int64)
        starts = np.broadcast_to(issue[:, None], (n, 5)).copy()
        index = np.arange(n)[:, None] + np.arange(5)[None, :]
        truth = {'activity': index % 5 != 0, 'side_up': index % 4 < 2}
        masks = {'activity': index % 11 != 0}
        masks['side'] = masks['activity'] & truth['activity'] & (index % 7 != 0)
        logits = {branch: {key: rng.normal(size=(n, 5)).astype(np.float32)
                           for key in ('side_logits', 'activity_logits')} for branch in ('C', 'O')}
        pop = {'candidate_logits': logits['O'], 'control_logits': logits['C'], 'truth': truth, 'masks': masks,
               'issue_ns': issue, 'source_rows': source, 'target_start_ns': starts}
        score = {'lower_ns': spec['score_lower_ns'], 'upper_ns': spec['score_upper_ns'], 'rows': n,
            'issue_ns_sha256': digest(issue), 'source_rows_sha256': digest(source), 'target_start_ns_sha256': digest(starts),
            'side_mask_sha256': digest(masks['side']), 'activity_mask_sha256': digest(masks['activity']),
            'side_up_sha256': digest(truth['side_up']), 'activity_sha256': digest(truth['activity'])}
        fit = {'lower_ns': spec['fit_lower_ns'], 'upper_ns': spec['fit_upper_ns'], 'rows': spec['fit_rows'],
            'max_issue_ns': spec['fit_upper_ns'] - 7 * 24 * 12 * oof.TICK_NS,
            'max_validity_ns': spec['fit_upper_ns'] - 24 * 12 * oof.TICK_NS,
            **{key: hash_name(fold + key) for key in oof._FIT_HASHES}}
        for branch in ('C', 'O'):
            d = {'fold_id': fold, 'branch': branch, 'procedure': procedure, 'fit': copy.deepcopy(fit),
                 'score': copy.deepcopy(score), 'meta_seal': None if fold in ('F1', 'F2') else seal,
                 'logit_sha256': {key: digest(value) for key, value in logits[branch].items()}}
            for name in oof._REFS:
                shared = name in ('normalization', 'prior', 'input_binding')
                suffix = '.pt' if name == 'checkpoint' else '.npz' if name == 'raw_archive' else '.json'
                d[name] = ref(fold + '/' + ('' if shared else branch + '/') + name + suffix)
            descriptors[fold, branch] = d
        pairs[fold] = oof.make_pair(control=descriptors[fold, 'C'], candidate=descriptors[fold, 'O'])
        populations[fold] = pop
        for group in (logits['C'], logits['O'], truth, masks):
            for value in group.values(): value.flags.writeable = False
        for value in (issue, source, starts): value.flags.writeable = False
    manifest = oof.make_training_manifest(procedure_ref=procedure, pairs=[pairs['F1'], pairs['F2']])
    return {'procedure': procedure, 'seal': seal, 'populations': populations, 'pairs': pairs,
            'descriptors': descriptors, 'manifest': manifest, 'manifest_ref': ref('F1_F2_TRAINING_MANIFEST.json')}


def identity(data):
    return oof.identity_model(training_manifest=data['manifest'], training_manifest_ref=data['manifest_ref'])


def context(data, model, fold='F3'):
    return oof.make_prediction_context(training_manifest_ref=data['manifest_ref'], meta_seal_ref=data['seal'],
        calibration_model_sha256=model['model_sha256'], pair=data['pairs'][fold])


def fit_populations(data):
    return {key: data['populations'][key] for key in ('F1', 'F2')}


def test_contract_separates_legacy_models_and_exact_qualified_populations():
    c = oof.model_contract()
    assert c['contract_sha256'] != old.model_contract()['contract_sha256']
    assert c['parameter_count'] == 35 and c['fixed_activity_probability_weight'] == .5
    assert [oof.fold_spec(k)['fit_rows'] for k in ('F1', 'F2', 'F3', 'F4')] == [70579, 141460, 212144, 283352]
    with pytest.raises(ValueError): oof.fold_spec('F5')
    with pytest.raises(ValueError): oof.fold_spec(True)


def test_f1_f2_manifest_and_json_readback_are_immutable(data):
    before = copy.deepcopy(data['manifest']); model = identity(data)
    assert model['fit'] == {'status': 'IDENTITY_OOF_UNFITTED'}
    assert json.loads(json.dumps(model)) == model and data['manifest'] == before
    assert model['provenance']['training_manifest_ref'] == data['manifest_ref']
    with pytest.raises(ValueError):
        oof.identity_model(training_manifest=ref('old_single_fullTRAIN.pt'), training_manifest_ref=data['manifest_ref'])


@pytest.mark.parametrize('fault', ['future_fit', 'wrong_fit_count', 'boundary_validity', 'branch_alias',
    'wrong_score_year', 'extra_field', 'noninteger', 'unpaired_mask', 'same_checkpoint', 'same_archive'])
def test_producer_and_pair_reject_exact_scientific_scope_violations(data, fault):
    c = copy.deepcopy(data['descriptors']['F1', 'C']); o = copy.deepcopy(data['descriptors']['F1', 'O'])
    if fault == 'future_fit': c['fit']['upper_ns'] = oof.fold_spec('F4')['score_upper_ns']
    elif fault == 'wrong_fit_count': c['fit']['rows'] += 1
    elif fault == 'boundary_validity': c['fit']['max_validity_ns'] = c['fit']['upper_ns']
    elif fault == 'branch_alias': c['branch'] = 'control'
    elif fault == 'wrong_score_year': c['score']['lower_ns'] = oof.fold_spec('F2')['score_lower_ns']
    elif fault == 'extra_field': c['single_fullTRAIN_checkpoint'] = c['checkpoint']
    elif fault == 'noninteger': c['fit']['rows'] = True
    elif fault == 'unpaired_mask': o['score']['side_mask_sha256'] = hash_name('different mask')
    elif fault == 'same_checkpoint': o['checkpoint'] = c['checkpoint']
    elif fault == 'same_archive': o['raw_archive'] = c['raw_archive']
    with pytest.raises(ValueError): oof.make_pair(control=c, candidate=o)


@pytest.mark.parametrize('artifact', ['normalization', 'prior', 'input_binding', 'factory_INITIAL', 'checkpoint', 'raw_archive'])
def test_cross_fold_fitted_artifact_reuse_is_rejected(data, artifact):
    c = copy.deepcopy(data['descriptors']['F2', 'C']); o = copy.deepcopy(data['descriptors']['F2', 'O'])
    # Shared statistics must stay paired; branch-specific identities remain distinct.
    c[artifact] = copy.deepcopy(data['descriptors']['F1', 'C'][artifact])
    if artifact in ('normalization', 'prior', 'input_binding'):
        o[artifact] = copy.deepcopy(c[artifact])
    pair = oof.make_pair(control=c, candidate=o)
    with pytest.raises(ValueError): oof.make_training_manifest(procedure_ref=data['procedure'], pairs=[data['pairs']['F1'], pair])


@pytest.mark.parametrize('folds', [('F2', 'F1'), ('F1', 'F3'), ('F3', 'F4'), ('F1', 'F1')])
def test_only_ordered_f1_f2_can_train_meta_model(data, folds):
    with pytest.raises(ValueError):
        oof.make_training_manifest(procedure_ref=data['procedure'], pairs=[data['pairs'][k] for k in folds])


def test_meta_seal_model_and_prediction_pair_are_bound(data):
    model = identity(data); ctx = context(data, model); d = data['populations']['F3']
    output = oof.apply_pool(model, candidate_logits=d['candidate_logits'], control_logits=d['control_logits'], prediction_context=ctx)
    assert output['side_logits'].dtype == output['activity_logits'].dtype == np.float64
    for fault in ('wrong_model', 'wrong_manifest', 'wrong_procedure', 'wrong_seal', 'training_fold'):
        candidate = copy.deepcopy(ctx)
        if fault == 'wrong_model': candidate['calibration_model_sha256'] = hash_name('other model')
        elif fault == 'wrong_manifest': candidate['training_manifest_ref'] = ref('other_training_manifest.json')
        elif fault == 'wrong_procedure':
            c = copy.deepcopy(candidate['pair']['control']); o = copy.deepcopy(candidate['pair']['candidate'])
            c['procedure'] = o['procedure'] = ref('different_procedure.json')
            candidate['pair'] = oof.make_pair(control=c, candidate=o)
        elif fault == 'wrong_seal': candidate['meta_seal'] = ref('not_bound_by_producers.json')
        elif fault == 'training_fold': candidate['pair'] = data['pairs']['F2']
        candidate.pop('context_sha256'); candidate['context_sha256'] = oof._sha(candidate)
        with pytest.raises(ValueError):
            oof.apply_pool(model, candidate_logits=d['candidate_logits'], control_logits=d['control_logits'], prediction_context=candidate)


def test_identity_and_pool_use_exact_existing_math_and_no_input_mutation(data):
    model = identity(data); before = oof._sha(model); d = data['populations']['F3']; ctx = context(data, model)
    got = oof.apply_calibration(model, candidate_logits=d['candidate_logits'], prediction_context=ctx)
    for key in got:
        assert got[key].tobytes() == d['candidate_logits'][key].astype(np.float64).tobytes()
    actual = oof.apply_pool(model, candidate_logits=d['candidate_logits'], control_logits=d['control_logits'], prediction_context=ctx)
    expected = old_pool._pool_logits(d['control_logits']['activity_logits'], got['activity_logits'])
    assert actual['activity_logits'].tobytes() == expected.tobytes() and oof._sha(model) == before
    baseline = oof.apply_meta_fit(model, populations=fit_populations(data))
    assert list(baseline) == ['F1', 'F2']
    assert baseline['F1']['calibrated']['side_logits'].tobytes() == data['populations']['F1']['candidate_logits']['side_logits'].astype(np.float64).tobytes()


@pytest.mark.parametrize('fault', ['logit', 'dtype', 'partial_fold', 'label', 'mask', 'source', 'issue', 'target'])
def test_meta_fit_authenticates_full_pair_axes_truth_masks_and_outputs(data, fault):
    populations = fit_populations(data); bad = dict(populations['F1'])
    if fault in ('logit', 'dtype', 'partial_fold'):
        raw = dict(bad['candidate_logits']); a = raw['side_logits'].copy()
        if fault == 'logit': a[0, 0] += np.float32(.25)
        elif fault == 'dtype': a = a.astype(np.float64)
        else: a = a[:-1]
        raw['side_logits'] = a; bad['candidate_logits'] = raw
    elif fault == 'label':
        group = dict(bad['truth']); a = group['side_up'].copy(); a[2, 0] = ~a[2, 0]; group['side_up'] = a; bad['truth'] = group
    elif fault == 'mask':
        group = dict(bad['masks']); a = group['side'].copy(); a[0, 0] = True; group['side'] = a; bad['masks'] = group
    elif fault == 'source': a = bad['source_rows'].copy(); a[0] += 1; bad['source_rows'] = a
    elif fault == 'issue': a = bad['issue_ns'].copy(); a[0] = oof.fold_spec('F2')['score_lower_ns']; bad['issue_ns'] = a
    else: a = bad['target_start_ns'].copy(); a[0, 0] = -2; bad['target_start_ns'] = a
    populations = {**populations, 'F1': bad}
    with pytest.raises(ValueError): oof.fit_model(training_manifest=data['manifest'], training_manifest_ref=data['manifest_ref'], populations=populations)


def test_fit_and_apply_are_bitidentical_to_legacy_numerics_on_same_synthetic_arrays(data, monkeypatch):
    # The legacy reference is synthetic test provenance, never passed to new OOF code.
    populations = fit_populations(data); before_contract = old.model_contract()
    combined = lambda group, key: np.concatenate([populations[f][group][key] for f in ('F1', 'F2')])
    logits = {k: combined('candidate_logits', k) for k in ('side_logits', 'activity_logits')}
    truth = {k: combined('truth', k) for k in ('side_up', 'activity')}
    masks = {k: combined('masks', k) for k in ('side', 'activity')}
    issue = np.concatenate([populations[f]['issue_ns'] for f in ('F1', 'F2')])
    legacy_cp = ref('LEGACY_TEST_ONLY.pt')
    legacy = old.fit_model(logits=logits, truth=truth, masks=masks, issue_ns=issue,
        frozen_nn_checkpoint=legacy_cp, train_archive=ref('LEGACY_SYNTHETIC_TEST_ONLY.npz'))
    def forbidden(*args, **kwargs):
        raise AssertionError('NEW_OOF_MUST_NOT_USE_SINGLE_CHECKPOINT_WRAPPER_OR_PAYLOAD_IO')
    monkeypatch.setattr(old, 'fit_model', forbidden)
    monkeypatch.setattr(old, 'identity_model', forbidden)
    monkeypatch.setattr(np, 'load', forbidden)
    fitted = oof.fit_model(training_manifest=data['manifest'], training_manifest_ref=data['manifest_ref'], populations=populations)
    assert fitted['parameters'] == legacy['parameters']
    assert fitted['fit']['side_diagnostics'] == legacy['fit']['side_diagnostics']
    assert fitted['fit']['activity_diagnostics'] == legacy['fit']['activity_diagnostics']
    assert old.model_contract() == before_contract
    d = data['populations']['F3']; ctx = context(data, fitted)
    got = oof.apply_calibration(fitted, candidate_logits=d['candidate_logits'], prediction_context=ctx)
    expected = old.apply(legacy, d['candidate_logits'], frozen_nn_checkpoint=legacy_cp)
    for key in got: assert got[key].tobytes() == expected[key].tobytes()
    pooled = oof.apply_pool(fitted, candidate_logits=d['candidate_logits'], control_logits=d['control_logits'], prediction_context=ctx)
    assert pooled['activity_logits'].tobytes() == old_pool._pool_logits(d['control_logits']['activity_logits'], expected['activity_logits']).tobytes()
    reloaded = json.loads(json.dumps(fitted)); assert reloaded == fitted
    assert oof.apply_pool(reloaded, candidate_logits=d['candidate_logits'], control_logits=d['control_logits'], prediction_context=ctx)['activity_logits'].tobytes() == pooled['activity_logits'].tobytes()
    baseline = oof.apply_meta_fit(fitted, populations=populations)
    for fold in ('F1', 'F2'):
        expected = old.apply(legacy, populations[fold]['candidate_logits'], frozen_nn_checkpoint=legacy_cp)
        assert all(baseline[fold]['calibrated'][k].tobytes() == expected[k].tobytes() for k in expected)


def test_later_apply_cannot_use_partial_or_other_fold_archives(data):
    model = identity(data); d = data['populations']['F3']; ctx = context(data, model)
    for logits in (data['populations']['F4']['candidate_logits'], {k: a[:256] for k, a in d['candidate_logits'].items()}):
        with pytest.raises(ValueError): oof.apply_calibration(model, candidate_logits=logits, prediction_context=ctx)
