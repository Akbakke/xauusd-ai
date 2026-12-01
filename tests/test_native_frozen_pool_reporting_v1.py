import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from gx1.audit import native_frozen_pool_reporting_v1 as reporting
from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import summarize, TIMEFRAMES
from gx1.models import native_frozen_logit_calibration_v1 as calibration
from gx1.models import native_frozen_task_probability_pool_v1 as pool_model


def reference(path):
    return {'path': str(path), 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def write_json(path, value):
    path.write_text(json.dumps(value)); return reference(path)


@pytest.fixture
def case(tmp_path, monkeypatch):
    def read(binding):
        assert reference(binding['path']) == binding
        return json.loads(Path(binding['path']).read_text())
    published = {}
    def publish(root, name, value):
        published[name] = value
        return write_json(Path(root) / name, value)
    headers = lambda a: {k: {'shape': list(v.shape), 'dtype': v.dtype.str,
                             'sha256': hashlib.sha256(v.tobytes()).hexdigest()} for k, v in a.items()}
    fields = ('issue_ns','target_start_ns','validity_ns','target_present','mature','nominal_complete',
              'state_window_complete','partial_range_active','activity_known','activity','side_known','side_up',
              'provider_hlc_observed','state_hlc_observed')
    populations = {}; truths = {}; inputs = {}
    for label, date, offset in [('TRAIN', '2025-01-01', 0), ('VAL', '2026-01-01', 2)]:
        issues = np.array([date, date + 'T00:05'], 'datetime64[ns]').astype(np.int64)
        starts = np.tile(issues[:, None], (1, 5))
        arrays = {'issue_ns': issues, 'source_rows': np.arange(offset, offset+2, dtype=np.int64),
                  'target_start_ns': starts, 'side_logits': np.zeros((2, 5), np.float32),
                  'activity_logits': np.zeros((2, 5), np.float32),
                  'side_up': np.tile(np.array([True, False])[:, None], (1, 5)),
                  'activity': np.ones((2, 5), bool), 'side_mask': np.ones((2, 5), bool), 'activity_mask': np.ones((2, 5), bool)}
        populations[label] = arrays
        truth = {k: np.ones((2, 5), bool) for k in fields if k not in ('issue_ns','target_start_ns','validity_ns')}
        truth.update(issue_ns=issues, target_start_ns=starts, validity_ns=starts+300000000000,
                     side_up=arrays['side_up'])
        truths[label] = truth
        for prefix, name in [('', label+'_logits'), ('old_', 'old_'+label+'_logits')]:
            path = tmp_path/(prefix+label+'.npz'); np.savez(path, **arrays); inputs[name] = reference(path)
    cp = write_json(tmp_path/'cp.json', {}); oldcp = write_json(tmp_path/'oldcp.json', {})
    calibrator = calibration.identity_model(frozen_nn_checkpoint=cp, train_archive=inputs['TRAIN_logits'])
    calref = write_json(tmp_path/'calibrator.json', calibrator)
    profile = pool_model.make_model(candidate_nn_checkpoint=cp, control_nn_checkpoint=oldcp,
        frozen_calibrator=calibrator, frozen_calibrator_ref=calref)
    inputs['profile_model'] = write_json(tmp_path/'profile.json', profile)
    prior = {'per_task': {task: {tf: {'probabilities': [.5,.5]} for tf in TIMEFRAMES} for task in ('side','activity')}}
    inputs['prior'] = write_json(tmp_path/'prior.json', prior)
    for label, arrays in populations.items():
        outputs = pool_model.apply(profile, candidate_logits={k: arrays[k] for k in ('side_logits','activity_logits')},
            control_logits={k: arrays[k] for k in ('side_logits','activity_logits')}, **profile['provenance'])
        metrics = summarize(logits=outputs, truth={k: arrays[k] for k in ('activity','side_up')},
            masks={'side': arrays['side_mask'], 'activity': arrays['activity_mask']},
            issue_ns=arrays['issue_ns'], target_start_ns=arrays['target_start_ns'], prior=prior)
        inputs['profile_'+label+'_score'] = write_json(tmp_path/(label+'_score.json'), {'metrics':metrics})
    start = int(np.datetime64('2026-01-01','ns').astype(np.int64)); end = int(np.datetime64('2026-07-01','ns').astype(np.int64))
    contract = {'contract_sha256':'a'*64}
    cert = write_json(tmp_path/'certificate.json', {'issue_rows':2,'lower_ns':start,'upper_ns':end,
        'source_bindings':{}, 'target_contract_sha256':contract['contract_sha256'],
        'issue_ns_sha256':hashlib.sha256(truths['VAL']['issue_ns'].tobytes()).hexdigest()})
    cert.update(target_contract_sha256=contract['contract_sha256'])
    val_arrays = {**truths['VAL'], 'source_rows': populations['VAL']['source_rows']}
    vp = tmp_path/'targets.npz'; np.savez(vp, **val_arrays); inputs['development_VAL_targets'] = reference(vp)
    manifest = {'target_arrays':inputs['development_VAL_targets'],'arrays':inputs['development_VAL_targets'],
        'metadata':{'target_contract':contract,'provider_sources':{}},'certificate':cert,
        'array_headers':headers(val_arrays),'VAL_issue_ns_sha256':hashlib.sha256(truths['VAL']['issue_ns'].tobytes()).hexdigest(),
        'VAL_source_rows_sha256':hashlib.sha256(populations['VAL']['source_rows'].tobytes()).hexdigest(), 'truth_sha256':'truth'}
    inputs['validation_manifest'] = write_json(tmp_path/'manifest.json', manifest)
    inputs['dataset'] = write_json(tmp_path/'dataset.json', {})
    inputs['OOF_draft'] = write_json(tmp_path/'draft.json', {})
    hp = tmp_path/'count.py'; hp.write_text('def count_plan_populations(truth, source_rows, draft):\n return {"rows":len(source_rows),"fits":0}\n')
    inputs['OOF_count_helper'] = reference(hp)
    owner = SimpleNamespace(read=read, ref=reference, development_publish=publish)
    def population(binding, **kw):
        with np.load(binding['path'], allow_pickle=False) as z: return {k:z[k] for k in z.files}
    fakepool = SimpleNamespace(population=population, ref=reference,
        array_digests=lambda a:{k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in a.items()},
        metrics_for=lambda a,z,p:summarize(logits=z,truth={k:a[k]for k in ('side_up','activity')},
            masks={'side':a['side_mask'],'activity':a['activity_mask']},issue_ns=a['issue_ns'],target_start_ns=a['target_start_ns'],prior=p))
    train_end = int(np.datetime64('2026-01-01','ns').astype(np.int64))
    def train_load(binding, **kw):
        assert binding == inputs['dataset'] and np.array_equal(kw['expected_issue_ns'], populations['TRAIN']['issue_ns'])
        return truths['TRAIN']
    engine = SimpleNamespace(o=owner, train=SimpleNamespace(UPPER=train_end,load_all_tf_provider_hlc_target_truth=train_load))
    validation = SimpleNamespace(TRUTH=fields,VAL_ROWS=2,VAL_START=start,VAL_END=end,
        digest=lambda x:hashlib.sha256(x.tobytes()).hexdigest(),_validate_truth=lambda t,c:None,
        _truth_sha=lambda t,c:'truth',load_context=lambda *a,**k:pytest.fail('feature provider forbidden'))
    monkeypatch.setattr(reporting,'_owners',lambda:(fakepool,engine,validation))
    monkeypatch.setattr(reporting,'REFERENCE_ROLES',tuple((role,key,2,train)for role,key,n,train in reporting.REFERENCE_ROLES))
    monkeypatch.setattr(reporting,'_match_truth',lambda a,t,c,u:None)
    return SimpleNamespace(plan={'inputs':inputs,'target_contract':contract}, root=tmp_path, published=published,
        counts={**dict.fromkeys(reporting.COUNTERS,0),'neural_forwards':0,'fits':0}, manifest=manifest,
        owner=owner, validation=validation, populations=populations)


def test_full_reporting_load_counts_legacy_identity_and_real_validity(case):
    result = reporting.review(case.plan,case.root,case.counts)
    assert {k:case.counts[k]for k in reporting.COUNTERS} == dict(zip(reporting.COUNTERS,[4,2,28,2,1,2,2]))
    assert case.counts['neural_forwards'] == case.counts['fits'] == 0
    assert set(result) == {'TRAIN_report','VAL_report','OOF_counts','counts'}
    for label in ('TRAIN','VAL'):
        report = case.published[label+'_FROZEN_PROFILE_REVIEW.json']
        assert report['legacy_metrics_bitexact'] is True and report['genuine_canonical_validity_used'] is True
        assert report['metrics']['maturity_input']['status'] == 'SUPPLIED_VALIDITY_AND_CUTOFF'
    assert case.published['OOF_COUNTS.json']['fits'] == 0


def test_reference_loading_is_target_free_and_proves_full_pair_alignment(case):
    refs = reporting.load_references(case.plan)
    assert set(refs) == {'TRAIN_candidate','TRAIN_control','VAL_candidate','VAL_control'}
    assert all(len(v)==9 for v in refs.values()) and all(x==0 for x in case.counts.values())
    b = case.plan['inputs']['old_TRAIN_logits']; a = dict(refs['TRAIN_control']); a['side_up'] = ~a['side_up']
    np.savez(b['path'], **a); case.plan['inputs']['old_TRAIN_logits'] = reference(b['path'])
    with pytest.raises(ValueError,match='SAME_ISSUES'): reporting.load_references(case.plan)


@pytest.mark.parametrize('change',['hash','header','axes','certificate','truth_sha','legacy','helper'])
def test_forged_payload_metadata_or_changed_legacy_never_pass(case,change):
    inputs=case.plan['inputs']
    if change=='hash': inputs['TRAIN_logits']['sha256']='0'*64
    elif change in ('header','axes','certificate','truth_sha'):
        m=case.manifest
        if change=='header': m['array_headers']['side_up']['sha256']='0'*64
        elif change=='axes': m['VAL_source_rows_sha256']='0'*64
        elif change=='certificate': m['certificate']['target_contract_sha256']='0'*64
        else: m['truth_sha256']='wrong'
        inputs['validation_manifest']=write_json(case.root/'manifest.json',m)
    elif change=='legacy': inputs['profile_TRAIN_score']=write_json(case.root/'TRAIN_score.json',{'metrics':{}})
    else: inputs['OOF_count_helper']['sha256']='0'*64
    with pytest.raises((ValueError,AssertionError)): reporting.review(case.plan,case.root,case.counts)
    assert 'OOF_COUNTS.json' not in case.published
