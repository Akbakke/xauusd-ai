"""Meaningful synthetic authority/lineage/reporting checks, no genuine payloads."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from gx1.audit import native_m5_direction_path_readout_v1 as x


def ref(path):
    return {'path': str(path), 'sha256': 'a' * 64}


def gate(monkeypatch, admitted):
    binding = ref('/plans/readout.json')
    plan = {'stage': 'new', 'source_owners': {'owner.py': 'b' * 64}}
    policy = {key: False for key in x.base.CLOSED_FLAGS}
    policy['new'] = {'status': 'ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED',
        'plan': binding, 'execution_authorized': admitted, 'training_authorized': False,
        'relaunch_authorized': False, 'TEST_authorized': False,
        'remaining_invocations': int(admitted), 'max_invocations': 1,
        'claimed_invocations': 0, 'completed_invocations': 0, 'source_qualification': ref('/qualification.json')}
    policy['current_work'] = {x.WORK_KEY: {'active_stage': 'new', 'active_plan': binding}}
    qualification = {'status': 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS',
                     'source_owner_scopes': {x.SCHEMA: plan['source_owners']}}
    source_refs = {'receipt': ref('/source_receipt.json'), 'manifest': ref('/source_manifest.json')}
    files = [binding, policy['new']['source_qualification'],
             {'path': str(x.base.REPO / 'owner.py'), 'sha256': 'b' * 64}]
    source_receipt = {'label': 'SOURCE', 'plan': binding, 'manifest_sha256': source_refs['manifest']['sha256'],
        'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True, 'members_verified': len(files)}
    source_manifest = {'plan': binding, 'files': files}
    policy['new'].update(SOURCE_backup_verified=True, SOURCE_backup=source_refs)
    lookup = {policy['new']['source_qualification']['path']: qualification,
              source_refs['receipt']['path']: source_receipt, source_refs['manifest']['path']: source_manifest}
    monkeypatch.setattr(x.base, 'read', lambda value: lookup[value['path']])
    return plan, binding, policy


@pytest.mark.parametrize('admitted', [False, True])
def test_preflight_and_execution_keep_every_training_flag_closed(monkeypatch, admitted):
    plan, binding, policy = gate(monkeypatch, admitted)
    x.validate_gate(policy, plan, binding, admitted=admitted)
    for key in x.base.CLOSED_FLAGS:
        invalid = copy.deepcopy(policy)
        invalid[key] = True
        with pytest.raises(ValueError, match='GLOBAL_FLAG'):
            x.validate_gate(invalid, plan, binding, admitted=admitted)


@pytest.mark.parametrize('key,value', [('remaining_invocations', True), ('max_invocations', True),
    ('claimed_invocations', False), ('completed_invocations', False), ('remaining_invocations', 2)])
def test_one_use_counters_reject_bool_and_relaunch(monkeypatch, key, value):
    plan, binding, policy = gate(monkeypatch, True)
    policy['new'][key] = value
    with pytest.raises(ValueError, match='ONE_USE_COUNTERS'):
        x.validate_gate(policy, plan, binding, admitted=True)


def test_admission_belongs_to_the_active_work_owner(monkeypatch):
    plan, binding, policy = gate(monkeypatch, True)
    policy['current_work'][x.WORK_KEY]['active_stage'] = 'old'
    with pytest.raises(ValueError, match='ACTIVE_WORK_OWNER'):
        x.validate_gate(policy, plan, binding, admitted=True)


def test_npz_validation_checks_payload_bytes_and_no_extra_arrays(tmp_path):
    a = np.arange(4, dtype=np.int64)
    path = tmp_path / 'bound.npz'
    np.savez(path, issue_ns=a)
    header = {'issue_ns': {'shape': [4], 'dtype': '<i8', 'sha256': hashlib.sha256(a.tobytes()).hexdigest()}}
    plan = {'inputs': {'a': ref(path)}, 'payloads': {'targets': {'input_key': 'a',
        'metadata_key': 'cert', 'headers_path': ['headers']}}}
    assert np.array_equal(x.load_packets(plan, {'cert': {'headers': header}})['targets']['issue_ns'], a)
    header['issue_ns']['sha256'] = 'b' * 64
    with pytest.raises(ValueError, match='ARRAY_BYTES'):
        x.load_packets(plan, {'cert': {'headers': header}})
    np.savez(path, issue_ns=a, extra=a)
    with pytest.raises(ValueError, match='ARRAY_NAMES'):
        x.load_packets(plan, {'cert': {'headers': header}})


def test_payload_guard_rejects_model_and_unbound_arrays_in_child(tmp_path):
    a = tmp_path / 'allowed.npz'
    a.write_bytes(b'bound')
    plan = {'inputs': {'a': ref(a)}, 'payloads': {'target': {'input_key': 'a'}}}
    code = """import json,sys
from gx1.audit import native_m5_direction_path_readout_v1 as x
p=json.loads(sys.argv[1]);guard=x.payload_guard(p)
with open(p['inputs']['a']['path'],'rb')as f:assert f.read()==b'bound'
for name in ('/tmp/model.pt','/tmp/unknown.npz'):
 try:open(name,'rb')
 except PermissionError:pass
 else:raise AssertionError('unbound IO')
assert guard['denied_attempts']==2
"""
    result = subprocess.run([sys.executable, '-c', code, json.dumps(plan)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def fake_run(monkeypatch, tmp_path):
    import gx1.contracts.gx1_capped_execution_v1 as cap
    monkeypatch.setattr(cap, 'require_capped_cpu_research_producer_execution', lambda: {'scope': 'synthetic'})
    plan = {'output_root': str(tmp_path / 'OUT'), 'stage': 'new', 'source_owners': {}, 'inputs': {}}
    binding, policy = ref('/plan.json'), ref('/policy.json')
    monkeypatch.setattr(x, 'inspect', lambda *a, **k: (plan, binding, policy, {}, {'denied_attempts': 0}))
    monkeypatch.setattr(x.base, 'read', lambda value: plan)
    monkeypatch.setattr(x.base, 'ref', lambda path: policy)
    monkeypatch.setattr(x, 'load_packets', lambda *a: {})
    return plan, binding


def test_preflight_creates_neither_claim_nor_root(monkeypatch, tmp_path):
    plan, binding = fake_run(monkeypatch, tmp_path)
    monkeypatch.setattr(x, 'load_packets', lambda *a: pytest.fail('preflight decoded arrays'))
    result = x.run(Path(binding['path']), binding['sha256'], preflight=True)
    assert result['status'] == 'PREFLIGHT_PASS_NO_CLAIM_NO_ARRAY_DECODE'
    assert not Path(plan['output_root']).exists()


def test_success_reports_zero_model_work_and_immutable_terminal(monkeypatch, tmp_path):
    plan, binding = fake_run(monkeypatch, tmp_path)
    monkeypatch.setattr(x, 'report', lambda *a: {'observations': 2})
    terminal = x.run(Path(binding['path']), binding['sha256'])
    root = Path(plan['output_root'])
    result = json.loads((root / 'RESULT.json').read_text())
    assert terminal['status'] == 'COMPLETE'
    assert result['NN_forwards'] == result['model_fits'] == result['optimizer_updates'] == 0
    assert json.loads((root / 'CLAIM.json').read_text())['plan'] == binding
    assert json.loads((root / 'TERMINAL.json').read_text()) == terminal


def test_report_failure_keeps_claim_and_failed_terminal_without_result(monkeypatch, tmp_path):
    plan, binding = fake_run(monkeypatch, tmp_path)
    def broken(*args):
        raise ValueError('observed report failure')
    monkeypatch.setattr(x, 'report', broken)
    with pytest.raises(ValueError, match='observed report failure'):
        x.run(Path(binding['path']), binding['sha256'])
    root = Path(plan['output_root'])
    terminal = json.loads((root / 'TERMINAL.json').read_text())
    assert terminal['status'] == 'FAILED_CONSUMED'
    assert terminal['plan'] == binding and (root / 'CLAIM.json').is_file()
    assert not (root / 'RESULT.json').exists()


def test_parent_final_requires_original_chain_and_witnesses(monkeypatch):
    inputs, parents, documents, policy = {}, {}, {}, {}
    for name in x.PARENT_NAMES:
        parent_keys = {key: name + '_' + key for key in x.PARENT_KEYS}
        parents[name] = parent_keys
        refs = {key: ref('/' + value + '.json') for key, value in parent_keys.items()}
        inputs.update({parent_keys[key]: value for key, value in refs.items()})
        docs = {'plan': {'stage': name}, 'claim': {'plan': refs['plan']},
            'result': {'plan': refs['plan'], 'claim': refs['claim']},
            'terminal': {'status': 'COMPLETE', 'exit_code': 0, 'plan': refs['plan'],
                         'claim': refs['claim'], 'result': refs['result']},
            'FINAL_receipt': {'label': 'FINAL', 'plan': refs['plan'], 'manifest_sha256': refs['FINAL_manifest']['sha256'],
                             'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True},
            'FINAL_manifest': {'plan': refs['plan'], 'files': [dict(refs[k]) for k in ('plan', 'claim', 'result', 'terminal')]}}
        documents.update({parent_keys[key]: value for key, value in docs.items()})
        policy[name] = {'status': 'CLOSED_CONSUMED_COMPLETE', 'execution_authorized': False,
            'training_authorized': False, 'relaunch_authorized': False, 'TEST_authorized': False,
            'plan': refs['plan'], 'claim': refs['claim'], 'result': refs['result'], 'terminal': refs['terminal'],
            'remaining_invocations': 0, 'max_invocations': 1, 'claimed_invocations': 1, 'completed_invocations': 1,
            'FINAL_backup_verified': True, 'FINAL_backup': {'receipt': refs['FINAL_receipt'], 'manifest': refs['FINAL_manifest']}}
    plan = {'inputs': inputs, 'parents': parents}
    x.validate_parents(plan, policy, documents)
    inputs['unwitnessed'] = ref('/unwitnessed.npz')
    with pytest.raises(ValueError, match='UNWITNESSED_INPUT'):
        x.validate_parents(plan, policy, documents)
    del inputs['unwitnessed']
    documents['tcn_FINAL_manifest']['plan'] = ref('/wrong.json')
    with pytest.raises(ValueError, match='PARENT_PHYSICAL_FINAL'):
        x.validate_parents(plan, policy, documents)


def valid_plan():
    name = 'DIRECTION_PATH_READOUT_20261203_001'
    inputs = {k: ref('/evidence/' + k + '.json') for k in x.DOCUMENT_KEYS}
    parents = {}
    for parent in x.PARENT_NAMES:
        parents[parent] = {k: parent + '_' + k for k in x.PARENT_KEYS}
        inputs.update({v: ref('/evidence/' + v + '.json') for v in parents[parent].values()})
    payloads = {}
    for key in x.PAYLOAD_KEYS:
        inputs[key + '_arrays'] = ref('/evidence/' + key + '.npz')
        payloads[key] = {'input_key': key + '_arrays', 'metadata_key': 'target_certificate',
                         'arrays_path': ['arrays'], 'headers_path': ['array_headers']}
    plan = {'schema_version': x.SCHEMA + '_plan', 'name': name, 'stage': name.lower(),
        'execution': dict(x.EXECUTION), 'max_invocations': 1, 'source_commit': 'c' * 40,
        'source_owners': {k: 'b' * 64 for k in (x.SELF_PATH, x.SELF_TEST, 'gx1/audit/native_ta_feature_evidence_v1.py')},
        'inputs': inputs, 'parents': parents, 'documents': {k: k for k in x.DOCUMENT_KEYS},
        'model_results': {k: parents[k]['result'] for k in x.MODEL_NAMES}, 'payloads': payloads,
        'limits': {'max_rows': 5, 'max_legs': 2},
        'output_root': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/' + name}
    plan.update({k: 0 for k in ('model_fits', 'NN_forwards', 'optimizer_updates', 'normalization_fits', 'feature_gathers')})
    plan.update({k: False for k in ('training_authorized', 'TEST_read_allowed', 'M1_used', 'GC_used',
                                  'Entry_Exit_broker_orders_spending_promotion_authority')})
    return plan


def test_plan_has_no_model_fit_or_broader_authority():
    plan = valid_plan()
    x.validate_plan(plan)
    for key in ('model_fits', 'NN_forwards', 'optimizer_updates', 'normalization_fits', 'feature_gathers'):
        wrong = copy.deepcopy(plan)
        wrong[key] = 1
        with pytest.raises(ValueError, match='ZERO_WORK'):
            x.validate_plan(wrong)
    wrong = copy.deepcopy(plan)
    wrong['TEST_read_allowed'] = True
    with pytest.raises(ValueError, match='CLOSED_AUTHORITY'):
        x.validate_plan(wrong)
    wrong = copy.deepcopy(plan)
    wrong['execution']['internal_seconds'] += 1
    with pytest.raises(ValueError, match='BOUNDED_EXECUTION'):
        x.validate_plan(wrong)


def test_report_adapter_preserves_real_result_key_shapes(monkeypatch):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    plan = valid_plan()
    documents = {k: {} for k in x.DOCUMENT_KEYS}
    contract, identity = {'contract': 'original'}, {'fold': 'F1'}
    documents['episode_result'] = {'context': {'episode_contract': contract,
        'episode_identity': identity, 'legs_sha256': 'a' * 64}}
    for name, key in plan['model_results'].items():
        documents[key] = {'SCORE_predictions': {'arrays': ref('/' + name + '.npz')}}
        if name == 'lightgbm_side':
            documents[key]['whole_FIT_metrics'] = {'event': {'supported': True}}
        else:
            documents[key]['curves'] = [{'pass': 0}, {'pass': 2}]
    packets = {k: {} for k in x.PAYLOAD_KEYS}
    packets['episode_context']['legs'] = np.zeros(2, dtype=np.int64)
    def capture(**kwargs):
        assert kwargs['episode_context']['contract'] == contract
        assert kwargs['episode_context']['identity'] == identity
        assert kwargs['fit_aggregates']['lightgbm_side'] == {'whole_FIT_metrics': {'event': {'supported': True}}}
        assert kwargs['fit_aggregates']['tcn']['curves'][-1]['pass'] == 2
        assert set(kwargs['predictions']) == set(kwargs['prediction_metadata']) == set(x.MODEL_NAMES)
        assert kwargs['max_rows'] == 5 and kwargs['max_legs'] == 2
        return {'scope': 'synthetic adapter only'}
    monkeypatch.setattr(evidence, 'review_conditional_direction_outputs', capture, raising=False)
    assert x.report(plan, documents, packets) == {'scope': 'synthetic adapter only'}


def test_parent_snapshots_allow_different_unused_historical_bytes(monkeypatch):
    inputs, parents, documents, policy = {}, {}, {}, {}
    for name in x.PARENT_NAMES:
        parent_keys = {key: name + '_' + key for key in x.PARENT_KEYS}
        parents[name] = parent_keys
        refs = {key: ref('/' + value + '.json') for key, value in parent_keys.items()}
        inputs.update({parent_keys[key]: value for key, value in refs.items()})
        docs = {'plan': {'stage': name}, 'claim': {'plan': refs['plan']},
            'result': {'plan': refs['plan'], 'claim': refs['claim']},
            'terminal': {'status': 'COMPLETE', 'exit_code': 0, 'plan': refs['plan'],
                         'claim': refs['claim'], 'result': refs['result']},
            'FINAL_receipt': {'label': 'FINAL', 'plan': refs['plan'], 'manifest_sha256': refs['FINAL_manifest']['sha256'],
                             'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True},
            'FINAL_manifest': {'plan': refs['plan'], 'files': [dict(refs[k]) for k in ('plan', 'claim', 'result', 'terminal')] + [{'path': '/repo/NEXT_RUN_POLICY.json', 'sha256': name.encode().hex().ljust(64, '0')[:64]}, {'path': '/immutable/predictions.npz', 'sha256': 'a' * 64}]}}
        documents.update({parent_keys[key]: value for key, value in docs.items()})
        policy[name] = {'status': 'CLOSED_CONSUMED_COMPLETE', 'execution_authorized': False,
            'training_authorized': False, 'relaunch_authorized': False, 'TEST_authorized': False,
            'plan': refs['plan'], 'claim': refs['claim'], 'result': refs['result'], 'terminal': refs['terminal'],
            'remaining_invocations': 0, 'max_invocations': 1, 'claimed_invocations': 1, 'completed_invocations': 1,
            'FINAL_backup_verified': True, 'FINAL_backup': {'receipt': refs['FINAL_receipt'], 'manifest': refs['FINAL_manifest']}}
    plan = {'inputs': inputs, 'parents': parents}
    x.validate_parents(plan, policy, documents)
    inputs['prediction'] = ref('/immutable/predictions.npz')
    x.validate_parents(plan, policy, documents)
    inputs['prediction'] = {'path': '/immutable/predictions.npz', 'sha256': 'b' * 64}
    with pytest.raises(ValueError, match='UNWITNESSED_INPUT'):
        x.validate_parents(plan, policy, documents)
    del inputs['prediction']
    documents['tcn_FINAL_manifest']['plan'] = ref('/wrong.json')
    with pytest.raises(ValueError, match='PARENT_PHYSICAL_FINAL'):
        x.validate_parents(plan, policy, documents)



def test_execution_requires_plan_bound_physical_source_backup(monkeypatch):
    plan, binding, policy = gate(monkeypatch, True)
    policy['new']['SOURCE_backup_verified'] = False
    with pytest.raises(ValueError, match='SOURCE_BACKUP_REQUIRED'):
        x.validate_gate(policy, plan, binding, admitted=True)


def survival_arrays(rows):
    return {'issue_ns':np.arange(rows,dtype=np.int64),'source_rows':np.arange(rows,dtype=np.int64)+100,
        'end_CDF':np.zeros((rows,5,4,5),np.float64),'prediction_valid':np.ones((rows,5,4,5),bool),
        'first_hit_time_quantile_upper_lead':np.zeros((rows,5,4,5,4),np.int16),
        'time_quantile_reached':np.zeros((rows,5,4,5,4),bool)}


def test_survival_inventory_is_header_only_and_decode_consumes_only_four_arrays(monkeypatch,tmp_path):
    arrays=survival_arrays(3);path=tmp_path/'SURV.npz';np.savez(path,**arrays);binding=x.base.ref(path)
    original=np.load
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('header inspection decoded arrays'))
    inventory=x.survival_header_inventory(binding,3)
    assert set(inventory)==set(arrays) and all(v['header_bytes']+v['payload_bytes']==v['uncompressed_bytes']for v in inventory.values())
    monkeypatch.setattr(np,'load',original)
    plan={'kind':'act_side_readout','inputs':{'surv':binding},'survival_headers':inventory,
        'payloads':{'survival':{'input_key':'surv','metadata_key':'result','headers_path':None}}}
    packet=x.load_packets(plan,{})['survival']
    assert set(packet)==set(x.SURVIVAL_CONSUMED)
    assert all(np.array_equal(packet[k],arrays[k])for k in packet)
    bad=dict(binding,sha256='b'*64)
    with pytest.raises(ValueError,match='SURVIVAL_ARCHIVE_SHA'):x.survival_header_inventory(bad,3)


@pytest.mark.parametrize('defect',['object','shape','extra','fortran','trailing_bytes','CRC'])
def test_survival_headers_and_admitted_decode_reject_malformed_members(tmp_path,defect):
    import io,zipfile
    arrays=survival_arrays(2)
    if defect=='object':arrays['end_CDF']=np.full((2,5,4,5),None,object)
    if defect=='shape':arrays['end_CDF']=np.zeros((2,5,4,4))
    if defect=='extra':arrays['unexpected']=np.zeros(1)
    if defect=='fortran':arrays['end_CDF']=np.asfortranarray(arrays['end_CDF'])
    path=tmp_path/(defect+'.npz');np.savez(path,**arrays)
    if defect=='trailing_bytes':
        with zipfile.ZipFile(path)as archive:members={v.filename:archive.read(v)for v in archive.infolist()}
        members['end_CDF.npy']+=b'x'
        with zipfile.ZipFile(path,'w')as archive:
            for name,value in members.items():archive.writestr(name,value)
    if defect=='CRC':
        # Corrupt a consumed data byte without altering the authenticated header.
        import struct
        with zipfile.ZipFile(path)as archive:info=archive.getinfo('end_CDF.npy')
        raw=bytearray(path.read_bytes());names,extra=struct.unpack_from('<HH',raw,info.header_offset+26)
        offset=info.header_offset+30+names+extra+128;raw[offset]^=1;path.write_bytes(raw)
        inventory=x.survival_header_inventory(x.base.ref(path),2)
        plan={'kind':'act_side_readout','inputs':{'s':x.base.ref(path)},'survival_headers':inventory,
            'payloads':{'survival':{'input_key':'s','metadata_key':'result','headers_path':None}}}
        with pytest.raises(zipfile.BadZipFile):x.load_packets(plan,{})
    else:
        with pytest.raises(ValueError,match='SURVIVAL_'):x.survival_header_inventory(x.base.ref(path),2)


def act_packet_fixture():
    probability=np.r_[np.arange(21)/20,.31,np.nan];arrays=survival_arrays(len(probability))
    arrays['end_CDF'][:,2,3,2]=probability;arrays['end_CDF'][:,2,3,3]=probability*.4;arrays['end_CDF'][:,2,3,4]=probability*.6
    arrays['prediction_valid'][-1,2,3,2]=False
    arrays['prediction_valid'][-2,2,3,3:]=False # ACT remains available independently.
    packet={k:arrays[k]for k in x.SURVIVAL_CONSUMED};n=len(probability)
    plan={'inputs':{'survival_result':ref('/surv_result.json'),'survival_arrays':ref('/surv.npz')},
        'documents':{'target_certificate':'target'},'act_definition':{'consistency_bound':{'absolute_tolerance':(64*np.finfo(float).eps/2)/(1-64*np.finfo(float).eps/2)}}}
    docs={'target':{'issue_ns_sha256':x.base.digest(packet['issue_ns']),'source_rows_sha256':x.base.digest(packet['source_rows'])}}
    return plan,docs,packet


def test_act_bins_keep_every_edge_empty_bin_unavailable_and_canonical_ACT():
    plan,docs,packet=act_packet_fixture();strata,meta=x.act_strata(plan,docs,packet)
    assert len(strata)==21 and len(meta['bins'])==20 and np.all(sum(strata.values())==1)
    assert all(meta['bins'][i]['issues']==1 for i in range(19)if i!=6)
    assert meta['bins'][6]['issues']==2 and meta['bins'][19]['issues']==2
    assert strata['ACT_unavailable'].sum()==1 and meta['ACT_valid_cause_unavailable']==1
    assert meta['consistency_issues_all_three_valid']==21
    # Published ACT at .5 remains in bin10 even if cause summation rounds below.
    packet['end_CDF'][10,2,3,3]=.25;packet['end_CDF'][10,2,3,4]=.25-np.spacing(.5)
    strata,_=x.act_strata(plan,docs,packet);assert list(strata.values())[10][10]
    packet['prediction_valid'][:]=False
    strata,meta=x.act_strata(plan,docs,packet)
    assert all(v['issues']==0 for v in meta['bins']) and strata['ACT_unavailable'].sum()==23
    assert meta['max_abs_ACT_minus_competing_UP_DOWN'] is None


@pytest.mark.parametrize('defect',['identity','domain','cause_domain','cause_sum'])
def test_act_invalid_domains_or_source_identity_fail_closed(defect):
    p,d,a=act_packet_fixture()
    if defect=='identity':a['source_rows'][0]+=1
    elif defect=='domain':a['end_CDF'][0,2,3,2]=1.1
    elif defect=='cause_domain':a['end_CDF'][0,2,3,3]=np.nan
    else:a['end_CDF'][0,2,3,4]=.1
    with pytest.raises(ValueError,match='ACT_'):x.act_strata(p,d,a)


def act_builder_fixture(monkeypatch,tmp_path):
    template=valid_plan();template['limits']['max_rows']=70881
    documents={};policy={'current_work':{x.WORK_KEY:{'next_diagnostic':{}}}}
    def bind(key,value):
        r=ref(tmp_path/(key+'.json'));documents[r['path']]=value;return r
    stages={'template':'direction_path_readout_20261203_002','native':'native_full_direction_cuda_sci_20261203_002',
        'survival':'native_m5_price_path_research_20261202_001_ext_f1_survival_tcn_scientific_001'}
    diagnostic={'models':{k:{'all_issue_sign_counts':{'UP':70881,'DOWN':0,'prediction_unavailable':0,'tie_unresolved':0}}for k in x.ACT_MODEL_NAMES}}
    native={'SCORE_predictions':{'arrays':ref('/native.npz')},'diagnostics':bind('native_diagnostic',diagnostic)}
    survivor={'SCORE_predictions':{'arrays':ref('/survival.npz')}}
    for role,stage in stages.items():
        policy[stage]={k:bind(role+'_'+k,template if role=='template'and k=='plan'else(native if role=='native'and k=='result'else(survivor if role=='survival'and k=='result'else{})))for k in ('plan','claim','result','terminal')}
        for label in ('SOURCE','FINAL'):policy[stage][label+'_backup']={k:bind(role+'_'+label+'_'+k,{})for k in ('receipt','manifest')}
    policy['current_work'][x.WORK_KEY]['next_diagnostic']={'cached_ACT_scientific_result':policy[stages['survival']]['result'],
        'cached_ACT_SCORE_arrays':survivor['SCORE_predictions']['arrays']}
    path=tmp_path/'policy.json';path.write_text(json.dumps(policy));monkeypatch.setattr(x.base,'POLICY',path)
    monkeypatch.setattr(x.base,'read',lambda r:documents.get(r['path'],{}));monkeypatch.setattr(x.base,'git',lambda *a:'c'*40)
    monkeypatch.setattr(x,'survival_header_inventory',lambda *a:{k:{'payload_bytes':1}for k in (*x.SURVIVAL_CONSUMED,'first_hit_time_quantile_upper_lead','time_quantile_reached')})
    monkeypatch.setattr(x,'validate_parents',lambda *a:None);monkeypatch.setattr(x,'validate_act_side_metadata',lambda *a:None)
    return x.build_act_side_plan(name='DIRECTION_ACT_SIDE_READOUT_20261203_001',source_owners=template['source_owners'])


def test_actual_act_builder_preserves_identity_and_old_defaults(monkeypatch,tmp_path):
    plan=act_builder_fixture(monkeypatch,tmp_path);x.validate_plan(plan)
    assert plan['name']=='DIRECTION_ACT_SIDE_READOUT_20261203_001' and plan['stage']==plan['name'].lower()
    assert Path(plan['output_root']).name==plan['name'] and len(plan['payloads'])==10
    assert plan['act_definition']['bin_edges']==[i/20 for i in range(21)]
    assert 'all20' in plan['hypothesis'] and 'Output-only' in plan['hypothesis']
    for key,value in [('name','lightgbm_side'),('stage','lightgbm_side'),('output_root','/tmp/wrong')]:
        wrong=copy.deepcopy(plan);wrong[key]=value
        with pytest.raises(ValueError,match='ACT_'):x.validate_plan(wrong)
    old=valid_plan();x.validate_plan(old)
    old['name']='DIRECTION_ACT_SIDE_READOUT_20261203_001';old['stage']=old['name'].lower()
    with pytest.raises(ValueError,match='PLAN_IDENTITY'):x.validate_plan(old)


def test_act_report_keeps_six_real_models_compact_FIT_and_identical_issue_masks(monkeypatch):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    p,documents,survival=act_packet_fixture();n=len(survival['issue_ns'])
    p['documents']={k:k for k in x.DOCUMENT_KEYS};documents['target_certificate']=documents.pop('target')
    documents.update(task_contract={},fit_prior={},event_certificate={},episode_result={'context':{'episode_contract':{},'episode_identity':{},'legs_sha256':'a'*64}})
    p['model_results']={k:k+'_result'for k in x.ACT_MODEL_NAMES};p['inputs']['native_result']=ref('/native_result.json')
    p['limits']={'max_rows':n,'max_legs':2};p['shared_issued_mask_expected']={'rows':n,'sha256':x.base.digest(np.ones(n,bool))}
    packets={'targets':{},'events':{},'episode_context':{'legs':np.zeros(2)},'survival':survival}
    for key in x.ACT_MODEL_NAMES:
        documents[p['model_results'][key]]={'SCORE_predictions':{'actual_model':key}}
        documents[p['model_results'][key]]['whole_FIT_metrics'if key=='lightgbm_side'else'curves']={'original':key}
        packets['prediction_'+key]={'conditional_side_logits':np.ones((n,1),np.float32 if key=='native_full_direction'else np.float64),
            'conditional_side_prediction_valid':np.ones((n,1),bool)}
    documents['native_full_direction_result']['FIT_scores']={'FIT_PASS002':{'rows':70579,'known_SIDE_rows':12927,
        'unknown_SIDE_rows':57652,'metrics':{'NLL':.69},'elapsed_seconds':1.,'full_state_before':'DO_NOT_COPY'}}
    captured={}
    def review(**kw):captured.update(kw);return {'scope':'synthetic adapter'}
    monkeypatch.setattr(evidence,'review_conditional_direction_outputs',review)
    output=x.report(p,documents,packets)if p.get('kind')else x.report_act_side(p,documents,packets)
    assert captured['model_names']==x.ACT_MODEL_NAMES and captured['h1_path_by_causal_strata'] is True
    assert len(captured['causal_strata'])==21 and captured['path_summary_quantiles']==[0,.5,.9,.95,.99,1]
    assert 'DO_NOT_COPY'not in json.dumps(captured['fit_aggregates'])
    assert output['shared_issued_mask']['rows']==n and output['model_constructions']==output['backward_calls']==0
    assert output['CUDA_initialized'] is False
    from types import SimpleNamespace
    with monkeypatch.context()as context:
        context.setitem(sys.modules,'torch',SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda:True)))
        with pytest.raises(ValueError,match='ACT_NO_CUDA_CONTEXT'):x.report_act_side(p,documents,packets)
    # Same count, different missing rows is never silently intersected.
    packets['prediction_native_full_direction']['conditional_side_prediction_valid'][0]=False
    packets['prediction_linear_logistic']['conditional_side_prediction_valid'][1]=False
    with pytest.raises(ValueError,match='ACT_IDENTICAL_ISSUED_MASK'):x.report_act_side(p,documents,packets)


def test_act_preflight_reuses_lifecycle_without_claim_or_decode(monkeypatch,tmp_path):
    plan,binding=fake_run(monkeypatch,tmp_path);plan['kind']='act_side_readout'
    monkeypatch.setattr(x,'load_packets',lambda *a:pytest.fail('ACT preflight decoded'))
    assert x.run(Path(binding['path']),binding['sha256'],preflight=True)['status']=='PREFLIGHT_PASS_NO_CLAIM_NO_ARRAY_DECODE'
    assert not Path(plan['output_root']).exists()


def primary_arrays(rows):
    return {'issue_ns':np.arange(rows,dtype=np.int64),'source_rows':np.arange(rows,dtype=np.int64)+100,
        'regression':np.arange(rows*35,dtype=np.float64).reshape(rows,35)/100,
        'regression_prediction_valid':np.ones((rows,35),bool),
        'event_logits':np.zeros((rows,40),np.float64),'event_prediction_valid':np.ones((rows,40),bool)}


def test_primary_original_headers_validate_digest_and_decode_only_four_arrays(monkeypatch,tmp_path):
    arrays=primary_arrays(3);path=tmp_path/'PRIMARY.npz';np.savez(path,**arrays)
    geometry={'input_array_SHA':{'predictions':{k:x.base.digest(a)for k,a in arrays.items()}}}
    original=np.load;monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('primary header decode'))
    headers=x.primary_header_inventory(x.base.ref(path),3,geometry)
    assert sum(headers[k]['payload_bytes']for k in x.PRIMARY_CONSUMED)==3*(35*8+35+16)
    assert all(headers[k]['sha256']==geometry['input_array_SHA']['predictions'][k]for k in arrays)
    monkeypatch.setattr(np,'load',original)
    plan={'kind':'paired_mean_readout','inputs':{'p':x.base.ref(path)},'primary_headers':headers,
        'payloads':{'primary':{'input_key':'p','metadata_key':'geometry','headers_path':None}}}
    packet=x.load_packets(plan,{})['primary'];assert set(packet)==set(x.PRIMARY_CONSUMED)
    headers['regression']['sha256']='b'*64
    with pytest.raises(ValueError,match='ARRAY_BYTES:primary:regression'):x.load_packets(plan,{})
    arrays['event_logits']=np.zeros((3,39));np.savez(path,**arrays)
    with pytest.raises(ValueError,match='PRIMARY_NPY_HEADER:event_logits'):x.primary_header_inventory(x.base.ref(path),3,geometry)


def fit_stats_metadata_fixture():
    n=70579;names=['r'+str(i)for i in range(35)];names[15:21]=x.PAIRED_NAMES;event_names=['e'+str(i)for i in range(40)]
    reg=[{'name':name,'FIT_mean':i/100.,'FIT_RMS':1.+i/100.,'FIT_known':67901,'FIT_unknown':2678,'status':'SUPPORTED'}for i,name in enumerate(names)]
    event=[{'name':name,'FIT_positive':6519,'FIT_negative':63792,'FIT_known':70311,'FIT_unknown':268,
        'empirical_FIT_positive_probability':6519/70311,'status':'SUPPORTED'}for name in event_names]
    status={'regression':reg,'event':event};headers={k:{'sha256':'a'*64}for k in ('regression','regression_mask','regression_available_ns','event','event_mask','event_available_ns')}
    cert={'rows':n,'population_role':'FIT','upper_ns':1640995200000000000,'target_contract_sha256':'d'*64,'issue_ns_sha256':'b'*64,'array_headers':headers}
    def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    profile={'status':status,'active':{'regression':list(range(35)),'event':list(range(40))},'no_fitted_prior_for_unsupported':True}
    axis={'issue_ns_sha256':'b'*64,'train_rows_sha256':x.base.digest(np.arange(n,dtype=np.int64)),**{k+'_sha256':v['sha256']for k,v in headers.items()}}
    stats={'schema_version':'gx1_native_m5_price_path_research_v1_fit_stats','target_contract_sha256':'d'*64,'cutoff_ns':cert['upper_ns'],
        'rows':n,'identity':axis,'regression_names':names,'event_names':event_names,'regression_mean':[v['FIT_mean']for v in reg],
        'regression_RMS':[v['FIT_RMS']for v in reg],'regression_counts':[v['FIT_known']for v in reg],
        'event_positive_probability':[v['empirical_FIT_positive_probability']for v in event],
        'event_counts':[[v['FIT_negative'],v['FIT_positive']]for v in event]}
    identity={'populations':{'fit':{'rows':n,'upper_ns':cert['upper_ns']}},'head_profile_sha256':digest(profile),'fit_stats_sha256':digest(stats)}
    metadata={'head_status':status,'regression_names':names,'event_names':event_names,'identity':identity}
    return {'SCORE_predictions':{'metadata':metadata}},cert


def test_original_fit_reference_reconstructs_full_stats_without_fit_payload(monkeypatch):
    primary,cert=fit_stats_metadata_fixture()
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('FIT payload read'))
    reference=x.authenticated_primary_fit_reference(primary,cert,{'original_result':ref('/result.json')})
    assert set(reference['means'])==set(x.PAIRED_NAMES) and reference['provenance']['FIT_payloads_read']==0
    assert reference['fit_stats_sha256']==primary['SCORE_predictions']['metadata']['identity']['fit_stats_sha256']
    assert all(reference['means'][name]==primary['SCORE_predictions']['metadata']['head_status']['regression'][i]['FIT_mean']for i,name in zip(range(15,21),x.PAIRED_NAMES))


@pytest.mark.parametrize('defect',['mean','mask_digest','unsupported'])
def test_original_fit_reference_never_falls_back_on_unbound_or_changed_stats(defect):
    primary,cert=fit_stats_metadata_fixture()
    if defect=='mean':primary['SCORE_predictions']['metadata']['head_status']['regression'][15]['FIT_mean']+=.1
    elif defect=='mask_digest':cert['array_headers']['regression_mask']['sha256']='e'*64
    else:primary['SCORE_predictions']['metadata']['head_status']['regression'][15]['status']='UNKNOWN_NO_FIT_SUPPORT'
    with pytest.raises(ValueError,match='PAIRED_'):x.authenticated_primary_fit_reference(primary,cert,{'original_result':ref('/result.json')})


def paired_builder_fixture(monkeypatch,tmp_path):
    template=valid_plan();template['limits']={'max_rows':70881,'max_legs':14164}
    unit_paths=['gx1/models/native_m5_price_path_research_v1.py','gx1/audit/native_m5_price_path_model_study_v1.py','gx1/audit/native_m5_price_path_dataset_v1.py']
    template['source_owners'].update({k:'b'*64 for k in unit_paths});docs={}
    def binding(key,value):
        r=ref(tmp_path/(key+'.json'));docs[r['path']]=value;return r
    stages={'template':'direction_path_readout_20261203_002','native':'native_full_direction_cuda_sci_20261203_002','primary':'primary_scientific','geometry':'geometry_readout'}
    policy={'current_work':{x.WORK_KEY:{}}}
    for role,stage in stages.items():
        gate={k:binding(role+'_'+k,{})for k in ('plan','claim','result','terminal')}
        for label in ('SOURCE','FINAL'):gate[label+'_backup']={k:binding(role+'_'+label+'_'+k,{})for k in ('receipt','manifest')}
        policy[stage]=gate
    docs[policy[stages['template']]['plan']['path']]=template
    diagnostics=binding('native_diagnostics',{'models':{k:{'all_issue_sign_counts':{'UP':70881,'DOWN':0,'prediction_unavailable':0,'tie_unresolved':0}}for k in x.ACT_MODEL_NAMES}})
    docs[policy[stages['native']]['result']['path']]={'SCORE_predictions':{'arrays':ref('/native.npz')},'diagnostics':diagnostics}
    fit_cert=binding('FIT_certificate',{});schema=binding('model_schema',{});primary_array=ref('/primary.npz')
    docs[policy[stages['primary']]['plan']['path']]={'stage':stages['primary'],'source_owners':{k:'b'*64 for k in unit_paths}}
    docs[policy[stages['primary']]['result']['path']]={'stage':stages['primary'],'SCORE_predictions':{'arrays':primary_array},
        'identity':{'inputs':{'fit_population_certificate':fit_cert},'identity_sha256':'d'*64}}
    docs[policy[stages['geometry']]['result']['path']]={'plan':policy[stages['geometry']]['plan']}
    docs[policy[stages['geometry']]['plan']['path']]={'stage':stages['geometry'],'inputs':{'predictions':primary_array,
        'scientific_result':policy[stages['primary']]['result'],'model_schema':schema}}
    policy['current_work'][x.WORK_KEY]['next_question']={'primary_result':policy[stages['primary']]['result'],
        'prior_geometry_result':policy[stages['geometry']]['result'],'cached_primary_SCORE_arrays':primary_array}
    path=tmp_path/'policy.json';path.write_text(json.dumps(policy));monkeypatch.setattr(x.base,'POLICY',path)
    monkeypatch.setattr(x.base,'read',lambda r:docs.get(r['path'],{}));monkeypatch.setattr(x.base,'git',lambda *a:'c'*40)
    monkeypatch.setattr(x,'primary_header_inventory',lambda *a:{k:{'payload_bytes':1,'sha256':'a'*64}for k in primary_arrays(1)})
    monkeypatch.setattr(x,'authenticated_primary_fit_reference',lambda *a:{'means':{k:.1 for k in x.PAIRED_NAMES},'fit_stats_sha256':'d'*64,'provenance':{'auth':True}})
    monkeypatch.setattr(x,'validate_parents',lambda *a:None);monkeypatch.setattr(x,'validate_paired_mean_metadata',lambda *a:None)
    return x.build_paired_mean_plan(name='DIRECTION_PAIRED_MEAN_READOUT_20261203_001',source_owners=template['source_owners'])


def test_actual_paired_builder_owns_identity_and_no_ACT_dependency(monkeypatch,tmp_path):
    plan=paired_builder_fixture(monkeypatch,tmp_path);x.validate_plan(plan)
    assert plan['name']=='DIRECTION_PAIRED_MEAN_READOUT_20261203_001' and plan['stage']==plan['name'].lower()
    assert Path(plan['output_root']).name==plan['name'] and len(plan['payloads'])==10 and len(plan['parents'])==12
    assert 'survival'not in plan['payloads'] and 'survival'not in plan['parents'] and 'ACT'not in plan['hypothesis']
    assert plan['paired_definition']['causal_cohorts']==list(x.PAIRED_STRATA)
    for key,value in [('name','lightgbm_side'),('stage','primary'),('output_root','/tmp/wrong')]:
        wrong=copy.deepcopy(plan);wrong[key]=value
        with pytest.raises(ValueError,match='PAIRED_'):x.validate_plan(wrong)


def test_paired_report_routes_real_means_and_real_SIX_controls_without_fake_logits(monkeypatch):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    n=4;strata={key:np.arange(n)==i for i,key in enumerate(x.PAIRED_STRATA)}
    plan={'limits':{'max_rows':n,'max_legs':2},'documents':{k:k for k in x.DOCUMENT_KEYS},
        'model_results':{k:k+'_result'for k in x.ACT_MODEL_NAMES},'inputs':{'native_result':ref('/native.json'),'primary_result':ref('/primary.json'),
            'primary_arrays':ref('/primary.npz'),'geometry_result':ref('/geometry.json'),'geometry_plan':ref('/geometry_plan.json')},
        'paired_definition':{'chosen_path':{'preference_UP':'always_UP_same_issues','preference_DOWN':'always_DOWN_same_issues'}},
        'units_source_owners':{},'fit_reference':{'means':{k:.1 for k in x.PAIRED_NAMES},'fit_stats_sha256':'a'*64,'provenance':{'auth':True}},
        'primary_headers':{'regression':{'original_SHA':True}},'shared_issued_mask_expected':{'rows':n,'sha256':x.base.digest(np.ones(n,bool))}}
    docs={k:{}for k in x.DOCUMENT_KEYS};docs['episode_result']={'context':{'episode_contract':{},'episode_identity':{},'legs_sha256':'a'*64}}
    docs['primary_result']={'SCORE_predictions':{'metadata':{'regression_names':x.PAIRED_NAMES}}}
    packets={'primary':{k:a for k,a in primary_arrays(n).items()if k in x.PRIMARY_CONSUMED},'targets':{},'events':{},'episode_context':{'legs':np.zeros(2)}}
    for key in x.ACT_MODEL_NAMES:
        docs[plan['model_results'][key]]={'SCORE_predictions':{'real_model':key},'whole_FIT_metrics'if key=='lightgbm_side'else'curves':{}}
        packets['prediction_'+key]={'conditional_side_logits':np.ones((n,1),np.float32 if key=='native_full_direction'else np.float64),
            'conditional_side_prediction_valid':np.ones((n,1),bool)}
    docs['native_full_direction_result']['FIT_scores']={'FIT_PASS002':{'rows':70579,'known_SIDE_rows':12927,'unknown_SIDE_rows':57652,'metrics':{},'elapsed_seconds':1.}}
    def pair(**kw):
        assert set(kw['predictions'])==set(x.PRIMARY_CONSUMED) and 'conditional_side_logits'not in kw['predictions']
        assert kw['fit_reference'] is plan['fit_reference'] and kw['prediction_array_headers'] is plan['primary_headers']
        return strata,{'original_mean_error':'MSE, not realized MAE'}
    monkeypatch.setattr(evidence,'paired_h1_mean_diagnostic',pair,raising=False)
    def review(**kw):
        assert kw['model_names']==x.ACT_MODEL_NAMES and kw['causal_strata'] is strata
        assert set(kw['predictions'])==set(x.ACT_MODEL_NAMES) and 'primary'not in kw['predictions']
        return {'models':{}}
    monkeypatch.setattr(evidence,'review_conditional_direction_outputs',review)
    output=x.report_paired_mean(plan,docs,packets)
    assert output['paired_chosen_path_references']['preference_UP']['path'][-2:]==['path_outcomes','always_UP_same_issues']
    assert output['paired_chosen_path_references']['preference_DOWN']['path'][-1]=='always_DOWN_same_issues'
    assert output['primary_binary_logits_decoded'] is False and output['model_constructions']==output['backward_calls']==0
    assert output['shared_issued_mask']['rows']==n and output['CUDA_initialized'] is False


def test_paired_preflight_never_decodes_or_claims(monkeypatch,tmp_path):
    plan,binding=fake_run(monkeypatch,tmp_path);plan['kind']='paired_mean_readout'
    monkeypatch.setattr(x,'load_packets',lambda *a:pytest.fail('paired preflight decode'))
    assert x.run(Path(binding['path']),binding['sha256'],preflight=True)['status']=='PREFLIGHT_PASS_NO_CLAIM_NO_ARRAY_DECODE'
    assert not Path(plan['output_root']).exists()



def h4_saved_fixture(monkeypatch):
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    inputs = {}; documents = {}; original_inputs = {}
    def put(key, document=None, path=None):
        value = ref(path or ('/h4/' + key + ('.json' if document is not None else '.npz'))); inputs[key] = value
        if document is not None: documents[key] = document
        return value
    for key in x.H4_SAVED_DOCUMENTS: original_inputs[key] = put(key, {})
    for key in ('score_source_arrays', 'episode_context_arrays', 'episode_association_arrays'): original_inputs[key] = put(key)
    def header(shape, dtype='<f8', rich=False):
        value = {'shape': shape, 'dtype': dtype, 'sha256': 'c' * 64}
        if rich: value.update(CRC32=123, member='original.npy', compression=0, NPY_version=[1, 0])
        return value
    axes = {'issue_ns': header([70881], '<i8'), 'source_rows': header([70881], '<i8')}
    source_headers = {key: header([70881]) for key in worker.H4_SCI_SOURCE_KEYS}; source_headers.update(copy.deepcopy(axes))
    source = {'array_headers': source_headers, 'arrays': inputs['score_source_arrays']}; documents['score_source_certificate'] = source
    documents['episode_context_result'] = {'private_arrays': {'EPISODE_CONTEXT': {'array_headers': {'legs': header([2], '|V20')}}}}
    documents['episode_association_result'] = {'private_arrays': {'EPISODE_READOUT': {'array_headers': {'ledger': header([70881, 5, 2], '<i8')}}}}
    reference = {'inputs': {}, 'payloads': {}}; controls = {}
    for name in ('original_primary_linear_logistic_H4_raw_coordinate_reference', 'native_full_direction', *worker.SCI_CONTROLS):
        primary = name == 'original_primary_linear_logistic_H4_raw_coordinate_reference'; role = 'primary' if primary else 'prediction_' + name
        ah = copy.deepcopy(axes)
        if primary:
            for value in ah.values(): value.update(CRC32=123, member='axis.npy', compression=0)
            ah.update(regression=header([70881, 35]), regression_prediction_valid=header([70881, 35], '|b1'))
        else: ah.update(conditional_side_logits=header([70881, 1]), conditional_side_prediction_valid=header([70881, 1], '|b1'))
        key = 'control_' + name; arrays = put(key); original_inputs[key] = arrays
        result = {'SCORE_predictions': {'arrays': arrays, 'array_headers': ah}}
        result_ref = put('control_result_' + name, result); meta_key = 'geometry_plan' if primary else name + '_result'
        reference['inputs'][key] = arrays; reference['inputs']['primary_result' if primary else meta_key] = result_ref
        reference['payloads'][role] = {'input_key': key, 'metadata_key': meta_key, 'headers_path': ['SCORE_predictions', 'array_headers']}
        if primary: reference['primary_headers'] = ah; reference['inputs']['geometry_plan'] = ref('/h4/geometry.json')
        controls[name] = {'input_key': key, 'array_headers': ah, 'consumed': list(ah), 'source_result': result_ref}
    documents['reference_plan'] = reference
    def cert(rows, known, role):
        return {'rows': rows, 'known_rows': known, 'unknown_rows': rows-known, 'issue_ns_sha256': 'c'*64,
            'source_rows_sha256': 'c'*64, 'common_known_mask_sha256': 'c'*64, 'population_role': role}
    fit_cert = cert(70579, 60215, 'FIT'); score_cert = cert(70881, 60694, 'SCORE')
    score_cert.update(source_arrays=inputs['score_source_arrays'], source_certificate=inputs['score_source_certificate'], source_schema=inputs['score_source_schema'])
    documents['h4_fit_certificate'] = fit_cert; put('SCORE_certificate', score_cert)
    for name, certificate, role in [('FIT_PASS001', fit_cert, 'FIT'), ('FIT_PASS002', fit_cert, 'FIT'), ('SCORE', score_cert, 'SCORE')]:
        ah = copy.deepcopy(axes); ah.update(h4_preference_logits=header([certificate['rows'], 3], '<f4'), h4_preference_prediction_valid=header([certificate['rows'], 1], '|b1'))
        pred = {'array_headers': ah, 'arrays': ref('/h4/' + name + '.npz'), 'model_function': worker.H4_MODEL_FUNCTION,
            'model_contract_sha256': 'd'*64, 'task_contract': inputs['task_contract'], 'fit_class_prior': inputs['h4_fit_class_prior'],
            'population_role': role, 'rows': certificate['rows']}
        put(name + '_score', {**{key: certificate[key] for key in ('rows', 'known_rows', 'unknown_rows', 'issue_ns_sha256', 'source_rows_sha256', 'common_known_mask_sha256')},
            'state_RNG_modes_buffers_preserved': True, 'full_state_before': {}, 'full_state_after': {}, 'prediction': pred, 'metrics': {'same_proper': True}})
    inputs['own_score_arrays'] = documents['SCORE_score']['prediction']['arrays']
    original = {'name': x.H4_SAVED_SCI_NAME, 'stage': x.H4_SAVED_SCI_NAME.lower(), 'schema_version': worker.SCHEMA + '_plan',
        'kind': 'cuda_scientific', 'model_function': worker.H4_MODEL_FUNCTION, 'output_root': str(x.H4_SAVED_ROOT/x.H4_SAVED_SCI_NAME),
        'source_owners': {'old_owner.py': 'b'*64}, 'inputs': original_inputs, 'controls': controls,
        'metadata': {'SCORE_rows': 70881, 'SCORE_known_rows': 60694, 'SCORE_unknown_rows': 10187, 'model_contract': {'contract_sha256': 'd'*64}},
        'schedule': {'logical_batches': 1256, 'passes': 2, 'checkpoint_after_updates': [256, 512, 768, 1024, 1256]}, 'limits': {'optimizer_updates': 1256}}
    binding = put('scientific_plan', original); claim_ref = put('scientific_claim', {'plan': binding, 'policy': ref(x.base.POLICY)})
    terminal = {'status': 'FAILED_CONSUMED', 'exit_code': 1, 'plan': binding, 'claim': claim_ref, 'error_type': 'ValueError',
        'error': 'NATIVE_TA_EVIDENCE_H4_READOUT_CONTROL_SOURCE_AXIS', 'test_data_used': False}; terminal_ref = put('scientific_terminal', terminal)
    put('scientific_source_qualification', {'status': 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS', 'source_owner_scopes': {worker.SCHEMA: original['source_owners']}})
    old_gate = {'status': 'CLOSED_CONSUMED_FAILED', 'plan': binding, 'claim': claim_ref, 'terminal': terminal_ref,
        'remaining_invocations': 0, 'max_invocations': 1, 'claimed_invocations': 1, 'completed_invocations': 0,
        **{key: False for key in ('execution_authorized', 'training_authorized', 'scientific_fit_authorized', 'relaunch_authorized', 'TEST_authorized')}}
    policy = {key: False for key in x.base.CLOSED_FLAGS}; policy[original['stage']] = old_gate
    admitted = {key: key in ('training_enabled', 'native_training_enabled') for key in x.base.CLOSED_FLAGS}
    admitted[original['stage']] = {**old_gate, 'status': 'ADMITTED_ONE_USE', 'execution_authorized': True,
        'training_authorized': True, 'scientific_fit_authorized': True, 'remaining_invocations': 1, 'claimed_invocations': 0}
    put('admitted_policy', admitted)
    checkpoint = ref('/h4/FINAL1256.pt'); put('final_checkpoint_receipt', {'cursor': 1256, 'plan': binding, 'scientific_only': True,
        'qualification_weights_used': False, 'checkpoint': checkpoint, 'proof': dict.fromkeys(('model_state', 'optimizer_parameter_names',
            'optimizer_state', 'position', 'rng_state', 'scheduler_state', 'scores', 'steps', 'training', 'trajectory'), 'e'*64)})
    numeric = [value for key, value in inputs.items() if Path(value['path']).suffix == '.npz' and key != 'own_score_arrays']
    upstream = {'files': [dict(value) for value in numeric]}; upstream_ref = put('upstream_any_FINAL_manifest', upstream)
    original_inputs['any_FINAL_manifest'] = upstream_ref
    final_keys = ('scientific_plan', 'scientific_claim', 'scientific_terminal', 'admitted_policy', 'final_checkpoint_receipt',
                  'FIT_PASS001_score', 'FIT_PASS002_score', 'SCORE_score', 'SCORE_certificate', 'own_score_arrays')
    final = [dict(inputs[key]) for key in final_keys]+[dict(checkpoint)]
    source_members = [dict(value) for key, value in inputs.items() if key not in final_keys and Path(value['path']).suffix == '.json']
    source_members += [dict(binding), {'path': str(x.base.REPO/'old_owner.py'), 'sha256': 'b'*64}]
    for label, files in [('SOURCE', source_members), ('FINAL', final)]:
        manifest_ref = put('scientific_' + label + '_manifest', {'plan': binding, 'files': files})
        receipt_ref = put('scientific_' + label + '_receipt', {'label': label, 'plan': binding, 'manifest_sha256': manifest_ref['sha256'],
            'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True, 'members_verified': len(files)})
        old_gate[label + '_backup_verified'] = True; old_gate[label + '_backup'] = {'receipt': receipt_ref, 'manifest': manifest_ref}
    inventories = []
    monkeypatch.setattr(x, '_h4_saved_inputs', lambda: (inputs, documents, policy))
    monkeypatch.setattr(x.base, 'git', lambda *args: 'f'*40)
    monkeypatch.setattr(x, '_npz_header_inventory', lambda binding, expected, prefix: inventories.append((binding, expected, prefix)))
    owners = {path: 'e'*64 for path in (x.SELF_PATH, x.SELF_TEST, 'gx1/audit/native_m5_full_direction_study_v1.py', 'gx1/audit/native_ta_feature_evidence_v1.py')}
    plan = x.build_h4_saved_plan(name='DIRECTION_H4_SAVED_READOUT_20261204_999', source_owners=owners)
    return plan, documents, policy, inventories


def test_h4_saved_builder_keeps_failed_parent_and_header_only_zero_model_scope(monkeypatch):
    plan, documents, policy, inventories = h4_saved_fixture(monkeypatch)
    assert plan['kind'] == x.H4_SAVED_KIND and plan['execution'] == x.EXECUTION
    assert plan['decode_budget']['NPZ_archives'] == len(inventories) == 11
    assert plan['decode_budget']['selected_arrays'] == 52 and plan['decode_budget']['SCORE_target_projections'] == 1
    assert documents['scientific_terminal']['status'] == 'FAILED_CONSUMED' and 'result' not in documents['scientific_terminal']
    assert not any(policy[key] for key in x.base.CLOSED_FLAGS)
    assert all(plan[key] == 0 for key in ('NN_forwards', 'model_constructions', 'model_fits', 'optimizer_updates', 'checkpoint_loads', 'normalization_fits'))
    assert not any(Path(value['path']).suffix == '.pt' for value in plan['inputs'].values())


@pytest.mark.parametrize('mutation', ['terminal', 'gate_counter', 'global_flag', 'physical_final', 'admitted_sha', 'cursor', 'missing_final_member', 'rich_axis_sha'])
def test_h4_saved_exact_failed_parent_and_header_boundary(monkeypatch, mutation):
    plan, docs, policy, _ = h4_saved_fixture(monkeypatch); gate = policy[x.H4_SAVED_SCI_NAME.lower()]
    if mutation == 'terminal': docs['scientific_terminal']['status'] = 'COMPLETE'
    elif mutation == 'gate_counter': gate['claimed_invocations'] = True
    elif mutation == 'global_flag': policy['training_enabled'] = True
    elif mutation == 'physical_final': gate['FINAL_backup_verified'] = False
    elif mutation == 'admitted_sha': docs['scientific_claim']['policy']['sha256'] = 'z'*64
    elif mutation == 'cursor': docs['final_checkpoint_receipt']['cursor'] = 1255
    elif mutation == 'missing_final_member': docs['scientific_FINAL_manifest']['files'].pop()
    elif mutation == 'rich_axis_sha': docs['scientific_plan']['controls']['original_primary_linear_logistic_H4_raw_coordinate_reference']['array_headers']['issue_ns']['sha256'] = 'z'*64
    with pytest.raises(ValueError): x.validate_h4_saved_metadata(plan, policy, docs)


@pytest.mark.parametrize('wrong', [True, 2])
def test_h4_saved_decode_counts_are_exact_integers(monkeypatch, wrong):
    plan, _, _, _ = h4_saved_fixture(monkeypatch); plan['decode_budget']['SCORE_target_projections'] = wrong
    with pytest.raises(ValueError, match='H4_SAVED_SCOPE'): x.validate_plan(plan)


def test_h4_saved_loader_consumes_only_saved_four_and_original_fifteen(monkeypatch):
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    plan, docs, _, _ = h4_saved_fixture(monkeypatch); calls = []
    def views(binding, headers, keys):
        calls.append((binding, headers, tuple(keys))); return {key: np.zeros(1) for key in keys}
    monkeypatch.setattr(worker, '_h4_scientific_views', views)
    packets = x.load_packets(plan, docs)
    assert len(calls) == 2 and len(packets['prediction']) == 4 and len(packets['source']) == 15
    assert packets['decode_counts'] == {'saved_prediction_npz_decodes': 1, 'saved_prediction_arrays_decoded': 4,
        'SCORE_source_npz_decodes': 1, 'SCORE_source_arrays_decoded': 15}


@pytest.mark.parametrize('changed_certificate', [False, True])
def test_h4_saved_report_reuses_both_fit_reports_and_requires_identical_score_certificate(monkeypatch, changed_certificate):
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    plan, docs, _, _ = h4_saved_fixture(monkeypatch); calls = []
    certificate = copy.deepcopy(docs['SCORE_certificate'])
    if changed_certificate: certificate['known_rows'] -= 1
    monkeypatch.setattr(evidence, 'project_h4_preference_score_targets', lambda **kwargs: ({'projected': True}, certificate))
    def diagnostics(original, context, target, prediction, metadata, fit, counts):
        calls.append((context, fit)); counts.update(frozen_prediction_packet_loads=7, episode_npz_decodes=2, episode_arrays_decoded=5)
        return {'H4_forecast_and_path_report': {'proper': docs['SCORE_score']['metrics'], 'all_statuses_preserved': True}}
    monkeypatch.setattr(worker, '_h4_scientific_diagnostics', diagnostics)
    packets = {'prediction': {}, 'source': dict.fromkeys(worker.RELATIVE_SOURCE_KEYS), 'decode_counts': {
        'saved_prediction_npz_decodes': 1, 'saved_prediction_arrays_decoded': 4, 'SCORE_source_npz_decodes': 1, 'SCORE_source_arrays_decoded': 15}}
    if changed_certificate:
        with pytest.raises(ValueError, match='REPROJECTED_CERTIFICATE_EXACT'): x.report(plan, docs, packets)
        assert not calls
    else:
        output = x.report(plan, docs, packets)
        assert output['counts'] == x.H4_SAVED_DECODE and output['saved_scientific_parent_status'] == 'FAILED_CONSUMED'
        assert output['SCORE_certificate_reproduced_exactly'] and output['model_constructions'] == output['checkpoint_loads'] == 0
        assert calls[0][1] == {name: docs[name + '_score'] for name in ('FIT_PASS001', 'FIT_PASS002')}



def test_h4_saved_preflight_reuses_inspect_without_claim_or_array_decode(monkeypatch):
    plan, docs, policy, inventories = h4_saved_fixture(monkeypatch); binding = ref('/plans/h4_saved.json')
    lookup = {value['path']: docs[key] for key, value in plan['inputs'].items() if key in docs}
    lookup.update({binding['path']: plan, str(x.base.POLICY): policy})
    monkeypatch.setattr(x.base, 'read', lambda value: lookup[value['path']])
    monkeypatch.setattr(x.base, 'ref', ref)
    monkeypatch.setattr(x.base, 'sha', lambda path: 'e'*64)
    monkeypatch.setattr(x.base, 'git', lambda *args: 'work/gx1-current' if args[0] == 'branch' else ('f'*40 if args[0] == 'rev-parse' else ''))
    monkeypatch.setattr(x, 'validate_gate', lambda policy, plan, binding, admitted: x.need(admitted is False, 'TEST_PREFLIGHT_ONLY'))
    monkeypatch.setattr(x, 'payload_guard', lambda plan: {'denied_attempts': 0, 'model_payloads_authorized': False})
    def forbidden(*args, **kwargs): raise AssertionError('No numerical payload or publication in preflight')
    monkeypatch.setattr(x.base, 'publish_json', forbidden); monkeypatch.setattr(x.np, 'load', forbidden)
    exists = Path.exists; root = Path(plan['output_root'])
    monkeypatch.setattr(Path, 'exists', lambda path: False if path == root else exists(path))
    got = x.inspect(Path(binding['path']), binding['sha256'], admitted=False)
    assert got[0] == plan and got[1] == binding and got[4]['model_payloads_authorized'] is False
    assert len(inventories) == 33  # fixture builder, inspect gate, canonical rebuild



def h4_fit_margin_fixture(monkeypatch):
    old, old_documents, policy, inventories = h4_saved_fixture(monkeypatch)
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    keep = {'scientific_plan', 'scientific_claim', 'scientific_terminal', 'scientific_source_qualification',
        'scientific_SOURCE_receipt', 'scientific_SOURCE_manifest', 'scientific_FINAL_receipt', 'scientific_FINAL_manifest',
        'admitted_policy', 'final_checkpoint_receipt', *(name + '_score' for name in x.H4_FIT_PASSES)}
    inputs = {key: old['inputs'][key] for key in keep}; docs = {key: old_documents[key] for key in keep}
    def put(key, value=None):
        inputs[key] = ref('/fit/' + key + ('.json' if value is not None else '.npz'))
        if value is not None: docs[key] = value
        return inputs[key]
    def header(shape, dtype): return {'shape': shape, 'dtype': dtype, 'sha256': 'c'*64}
    axes = {key: header([70579], '<i8') for key in ('issue_ns', 'source_rows')}
    target_headers = {**axes, 'preference_class': header([70579], '<i8'), 'preference_mask': header([70579], '|b1'),
        'preference_available_ns': header([70579], '<i8')}
    cutoff = 1640995200000000000
    certificate = {**copy.deepcopy(old_documents['h4_fit_certificate']), 'array_headers': target_headers,
        'class_counts': [15176, 15959, 29080], 'fit_cutoff_ns': cutoff}
    put('h4_fit_arrays'); put('h4_fit_certificate', certificate)
    put('task_contract', {'rows': 70579, 'population_role': 'FIT', 'fit_cutoff_ns': cutoff})
    put('h4_fit_class_prior', {'rows': 70579, 'known_rows': 60215, 'unknown_rows': 10364,
        'class_counts': [15176, 15959, 29080], 'fit_cutoff_ns': cutoff})
    original = docs['scientific_plan']; original['metadata']['FIT_rows'] = 70579
    model = original['metadata']['model_contract']; model['fit_cutoff_ns'] = cutoff
    put('initial_witness', {'schema_version': 'gx1_native_H4_preference_model_mechanics_acceptance_v1',
        'status': 'QUALIFIED_FRESH_INITIAL_GRADIENT_COLD_NOT_PREDICTIVE_EDGE', 'model_contract': model,
        'full_FIT_axis': 70579, 'known_H4_rows': 60215, 'UNKNOWN_rows': 10364})
    original['inputs']['qualification_acceptance'] = inputs['initial_witness']
    original['inputs'].update({key: inputs[key] for key in x.H4_FIT_OUTPUTS if key != 'full_axis_proof'})
    for name in x.H4_FIT_PASSES:
        saved = docs[name + '_score']; prediction = saved['prediction']; put(name + '_prediction')
        prediction.update(arrays=inputs[name + '_prediction'], task_contract=inputs['task_contract'], fit_class_prior=inputs['h4_fit_class_prior'])
        prediction['array_headers'].update(copy.deepcopy(axes))
    put('fit_data_plan', {'name': x.H4_FIT_DATA_NAME, 'stage': x.H4_FIT_DATA_NAME.lower(), 'kind': 'h4_preference_fit_data',
        'output_root': str(x.H4_SAVED_ROOT/x.H4_FIT_DATA_NAME), 'source_owners': {'old_data.py': 'b'*64}})
    put('fit_data_claim', {'plan': inputs['fit_data_plan']})
    put('full_axis_proof', {'FIT_rows': 70579, 'known_rows': 60215, 'unknown_rows': 10364, 'class_counts': [15176, 15959, 29080],
        'fit_cutoff_ns': cutoff, 'plan': inputs['fit_data_plan'], 'arrays': inputs['h4_fit_arrays'], 'task_contract': inputs['task_contract'],
        'target_certificate': inputs['h4_fit_certificate'], 'class_prior': inputs['h4_fit_class_prior']})
    put('fit_data_result', {'plan': inputs['fit_data_plan'], 'claim': inputs['fit_data_claim'], 'complete': True, 'kind': 'h4_preference_fit_data',
        **{output: inputs[key] for key, output in x.H4_FIT_OUTPUTS.items()}})
    put('fit_data_terminal', {'status': 'COMPLETE', 'exit_code': 0, 'plan': inputs['fit_data_plan'],
        'claim': inputs['fit_data_claim'], 'result': inputs['fit_data_result']})
    put('fit_data_source_qualification', {'status': 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS',
        'source_owner_scopes': {worker.SCHEMA: docs['fit_data_plan']['source_owners']}})
    gate = {'status': 'CLOSED_CONSUMED_COMPLETE', **{key: inputs['fit_data_' + key] for key in ('plan', 'claim', 'result', 'terminal')},
        'remaining_invocations': 0, 'max_invocations': 1, 'claimed_invocations': 1, 'completed_invocations': 1,
        **dict.fromkeys(('execution_authorized', 'training_authorized', 'relaunch_authorized', 'TEST_authorized'), False)}
    policy[x.H4_FIT_DATA_NAME.lower()] = gate
    for label in ('SOURCE', 'FINAL'):
        members = [dict(inputs[key]) for key in ('fit_data_plan', 'fit_data_claim', 'fit_data_result', 'fit_data_terminal',
            'fit_data_source_qualification', *x.H4_FIT_OUTPUTS)]
        if label == 'FINAL': members += [dict(inputs['fit_data_SOURCE_' + key]) for key in ('receipt', 'manifest')]
        manifest = put('fit_data_' + label + '_manifest', {'plan': inputs['fit_data_plan'], 'files': members})
        receipt = put('fit_data_' + label + '_receipt', {'label': label, 'plan': inputs['fit_data_plan'], 'manifest_sha256': manifest['sha256'],
            'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True, 'members_verified': len(members)})
        gate[label + '_backup'] = {'receipt': receipt, 'manifest': manifest}; gate[label + '_backup_verified'] = True
    source = docs['scientific_SOURCE_manifest']; source['files'].append(dict(inputs['initial_witness']))
    docs['scientific_SOURCE_receipt']['members_verified'] = len(source['files'])
    final = docs['scientific_FINAL_manifest']; final['files'] += [dict(inputs[name + '_prediction']) for name in x.H4_FIT_PASSES]
    docs['scientific_FINAL_receipt']['members_verified'] = len(final['files'])
    scoped = {'qualified_FIT_outputs': {output: inputs[key] for key, output in x.H4_FIT_OUTPUTS.items()},
        'task_contract': inputs['task_contract'], 'fit_class_prior': inputs['h4_fit_class_prior'],
        **{name + '_prediction': inputs[name + '_prediction'] for name in x.H4_FIT_PASSES}}
    policy['current_work'] = {x.WORK_KEY: {'next_FIT_only_saved_output_diagnosis': {'inputs': scoped}}}
    design = {'schema_version': 'gx1_H4_FIT_saved_margin_diagnostic_design_v1', 'status': 'ADOPTED_SOURCE_QUALIFICATION_ONLY_NO_PLAN_ADMISSION',
        'execution': x.EXECUTION, 'decode_budget': dict(x.H4_FIT_MARGIN_DECODE), 'summary_quantiles': list(x.ACT_QUANTILES),
        'zero_authorities': dict.fromkeys(('model_fits', 'model_constructions', 'NN_forwards', 'optimizer_updates', 'checkpoint_loads',
            'normalization_fits', 'target_statistics_fits', 'feature_gathers', 'provider_calls', 'SCORE_payload_decodes', 'TEST_rows'), 0),
        'execution_authorized': False, 'training_authorized': False, 'candidate_or_threshold_selection_authorized': False,
        'original_scientific_plan': inputs['scientific_plan'], 'original_scientific_terminal': inputs['scientific_terminal'],
        'qualified_FIT_data_plan': inputs['fit_data_plan'], 'qualified_FIT_data_result': inputs['fit_data_result'],
        'own_initial_mechanics_acceptance': inputs['initial_witness'], 'model_contract_sha256': model['contract_sha256'],
        'inputs': scoped, 'population': {'role': 'FIT', 'rows': 70579, 'known_rows': 60215, 'unknown_rows': 10364,
            'class_counts': [15176, 15959, 29080], 'class_order': ['UP', 'DOWN', 'UNRESOLVED'], 'passes': list(x.H4_FIT_PASSES)}}
    for label in ('SOURCE', 'FINAL'):
        design['original_scientific_' + label] = {key: inputs['scientific_' + label + '_' + key] for key in ('receipt', 'manifest')}
        design['qualified_FIT_data_' + label] = {key: inputs['fit_data_' + label + '_' + key] for key in ('receipt', 'manifest')}
    put('design', design)
    policy['current_work'][x.WORK_KEY]['next_FIT_only_saved_output_diagnosis']['design'] = inputs['design']
    owners = {**old['source_owners'], 'tests/test_native_ta_feature_evidence_v1.py': 'e'*64}
    monkeypatch.setattr(x, '_h4_fit_margin_inputs', lambda value: (inputs, docs, policy))
    inventories.clear()
    plan = x.build_h4_fit_margin_plan(name='DIRECTION_H4_FIT_MARGIN_20261204_999', source_owners=owners, design=inputs['design'])
    return plan, docs, policy, inventories


def test_h4_fit_margin_builder_declares_only_three_fit_packets(monkeypatch):
    plan, docs, policy, inventories = h4_fit_margin_fixture(monkeypatch)
    assert plan['kind'] == x.H4_FIT_MARGIN_KIND and plan['execution'] == x.EXECUTION
    assert len(inventories) == len(plan['payloads']) == 3 and sum(len(value[1]) for value in inventories) == 13
    assert plan['decode_budget'] == x.H4_FIT_MARGIN_DECODE and plan['decode_budget']['target_projections'] == 0
    assert not any('SCORE' in key or Path(value['path']).suffix == '.pt' for key, value in plan['inputs'].items())
    assert docs['scientific_terminal']['status'] == 'FAILED_CONSUMED' and 'result' not in docs['scientific_terminal']
    assert policy[x.H4_FIT_DATA_NAME.lower()]['status'] == 'CLOSED_CONSUMED_COMPLETE'
    assert not any(policy[key] for key in x.base.CLOSED_FLAGS)


@pytest.mark.parametrize('mutation', ['scientific_error', 'final_cursor', 'fit_role', 'fit_rows', 'prediction_axis', 'prediction_arrays',
    'initial_model', 'initial_status', 'data_failed', 'data_source', 'data_terminal', 'data_output', 'scientific_member', 'data_member', 'design_quantiles'])
def test_h4_fit_margin_authenticates_exact_fit_and_closed_parent_capsules(monkeypatch, mutation):
    plan, docs, policy, _ = h4_fit_margin_fixture(monkeypatch)
    if mutation == 'scientific_error': docs['scientific_terminal']['error'] = 'another failure'
    elif mutation == 'final_cursor': docs['final_checkpoint_receipt']['cursor'] = 1255
    elif mutation == 'fit_role': docs['FIT_PASS001_score']['prediction']['population_role'] = 'SCORE'
    elif mutation == 'fit_rows': docs['h4_fit_certificate']['rows'] = 70578
    elif mutation == 'prediction_axis': docs['FIT_PASS001_score']['prediction']['array_headers']['issue_ns']['sha256'] = 'z'*64
    elif mutation == 'prediction_arrays': docs['FIT_PASS002_score']['prediction']['arrays'] = ref('/wrong/FIT_PASS002.npz')
    elif mutation == 'initial_model': docs['initial_witness']['model_contract'] = {'wrong': True}
    elif mutation == 'initial_status': docs['initial_witness']['status'] = 'NOT_ACCEPTED'
    elif mutation == 'data_failed': policy[x.H4_FIT_DATA_NAME.lower()]['status'] = 'CLOSED_CONSUMED_FAILED'
    elif mutation == 'data_source': policy[x.H4_FIT_DATA_NAME.lower()]['SOURCE_backup_verified'] = False
    elif mutation == 'data_terminal': docs['fit_data_terminal']['result'] = ref('/wrong/result.json')
    elif mutation == 'data_output': docs['fit_data_result']['FIT_preference_arrays'] = ref('/wrong/targets.npz')
    elif mutation == 'scientific_member': docs['scientific_FINAL_manifest']['files'].pop()
    elif mutation == 'data_member':
        for label in ('SOURCE', 'FINAL'):
            docs['fit_data_' + label + '_manifest']['files'] = [item for item in docs['fit_data_' + label + '_manifest']['files']
                if item['path'] != plan['inputs']['h4_fit_arrays']['path']]
    elif mutation == 'design_quantiles': docs['design']['summary_quantiles'] = [0., 1.]
    with pytest.raises(ValueError): x.validate_h4_fit_margin_metadata(plan, policy, docs)


@pytest.mark.parametrize('mutation', ['bool_count', 'extra_archive', 'extra_payload', 'SCORE_authority', 'projection', 'wrong_execution'])
def test_h4_fit_margin_exact_inventory_and_zero_budgets(monkeypatch, mutation):
    plan, _, _, _ = h4_fit_margin_fixture(monkeypatch)
    if mutation == 'bool_count': plan['decode_budget']['FIT_target_npz_decodes'] = True
    elif mutation == 'extra_archive': plan['inputs']['extra'] = ref('/wrong/SCORE.npz')
    elif mutation == 'extra_payload': plan['payloads']['extra'] = {'input_key': 'h4_fit_arrays'}
    elif mutation == 'SCORE_authority': plan['SCORE_read_allowed'] = True
    elif mutation == 'projection': plan['decode_budget']['target_projections'] = 1
    elif mutation == 'wrong_execution': plan['execution'] = {**plan['execution'], 'memory': '16G'}
    with pytest.raises(ValueError): x.validate_plan(plan)


def test_h4_fit_margin_loader_uses_existing_digest_checked_views_exactly_three_times(monkeypatch):
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    plan, docs, _, _ = h4_fit_margin_fixture(monkeypatch); calls = []
    def views(binding, headers, keys):
        calls.append((binding, headers, tuple(keys))); return {key: np.zeros(1) for key in keys}
    monkeypatch.setattr(worker, '_h4_scientific_views', views)
    packets = x.load_packets(plan, docs)
    assert len(calls) == 3 and packets['decode_counts'] == x.H4_FIT_MARGIN_DECODE
    assert {value[0]['path'] for value in calls} == {plan['inputs'][key]['path'] for key in plan['payloads']}
    assert calls[-1][2] == x.H4_FIT_TARGET_KEYS and all(value[2] == x.H4_FIT_PREDICTION_KEYS for value in calls[:-1])


@pytest.mark.parametrize('changed_pass', [None, 'FIT_PASS001', 'FIT_PASS002'])
def test_h4_fit_margin_report_requires_both_original_proper_documents_exact(monkeypatch, changed_pass):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    plan, docs, _, _ = h4_fit_margin_fixture(monkeypatch); calls = []
    output = {'passes': {name: {'proper': copy.deepcopy(docs[name + '_score']['metrics'])} for name in x.H4_FIT_PASSES}}
    if changed_pass is not None: output['passes'][changed_pass]['proper']['changed'] = True
    def review(**kwargs): calls.append(kwargs); return output
    monkeypatch.setattr(evidence, 'review_h4_preference_fit_margins', review)
    packets = {'predictions_by_pass': dict.fromkeys(x.H4_FIT_PASSES, {}), 'targets': {}, 'decode_counts': dict(x.H4_FIT_MARGIN_DECODE)}
    if changed_pass is not None:
        with pytest.raises(ValueError, match='REUSED_PROPER_EXACT'): x.report(plan, docs, packets)
    else:
        result = x.report(plan, docs, packets)
        assert result['saved_FIT_proper_reproduced_exactly'] and result['counts'] == x.H4_FIT_MARGIN_DECODE
        assert result['SCORE_payload_decodes'] == result['target_projections'] == 0
    assert len(calls) == 1 and calls[0]['max_rows'] == 70579
    assert set(calls[0]['provenance']) == {'design', 'fit_task_contract', 'fit_target_certificate', 'fit_class_prior', 'fit_arrays',
        'initial_witness', 'original_scientific_plan', 'FIT_PASS001_prediction', 'FIT_PASS002_prediction'}


def test_h4_fit_margin_preflight_only_headers_and_no_claim_or_payload(monkeypatch):
    plan, docs, policy, inventories = h4_fit_margin_fixture(monkeypatch); binding = ref('/plans/h4_fit.json')
    lookup = {value['path']: docs[key] for key, value in plan['inputs'].items() if key in docs}
    lookup.update({binding['path']: plan, str(x.base.POLICY): policy})
    monkeypatch.setattr(x.base, 'read', lambda value: lookup[value['path']]); monkeypatch.setattr(x.base, 'ref', ref)
    monkeypatch.setattr(x.base, 'sha', lambda path: 'e'*64)
    monkeypatch.setattr(x.base, 'git', lambda *args: 'work/gx1-current' if args[0] == 'branch' else ('f'*40 if args[0] == 'rev-parse' else ''))
    monkeypatch.setattr(x, 'validate_gate', lambda policy, plan, binding, admitted: x.need(admitted is False, 'TEST_PREFLIGHT_ONLY'))
    monkeypatch.setattr(x, 'payload_guard', lambda plan: {'denied_attempts': 0, 'model_payloads_authorized': False})
    def forbidden(*args, **kwargs): raise AssertionError('No numerical decode, old SCORE adapter, or publication in FIT preflight')
    monkeypatch.setattr(x.base, 'publish_json', forbidden); monkeypatch.setattr(x.np, 'load', forbidden)
    monkeypatch.setattr(x, 'build_h4_saved_plan', forbidden)
    exists = Path.exists; root = Path(plan['output_root'])
    monkeypatch.setattr(Path, 'exists', lambda path: False if path == root else exists(path))
    got = x.inspect(Path(binding['path']), binding['sha256'], admitted=False)
    assert got[0] == plan and got[1] == binding and got[4]['model_payloads_authorized'] is False
    assert len(inventories) == 9  # fixture builder, inspect gate, canonical rebuild; three FIT headers each


def test_h4_fit_margin_rejects_policy_design_ref_change_with_same_body_and_inputs(monkeypatch):
    plan, docs, policy, _ = h4_fit_margin_fixture(monkeypatch)
    scoped = policy['current_work'][x.WORK_KEY]['next_FIT_only_saved_output_diagnosis']
    scoped['design'] = {**scoped['design'], 'sha256': 'z'*64}
    assert scoped['inputs'] == docs['design']['inputs']
    with pytest.raises(ValueError, match='H4_FIT_MARGIN_SCOPED_INPUTS'):
        x.validate_h4_fit_margin_metadata(plan, policy, docs)



def h4_factored_original_metadata_fixture(monkeypatch):
    old, docs, policy, inventories = h4_saved_fixture(monkeypatch);prefix='original_H4_'
    keep=('scientific_plan','scientific_claim','scientific_terminal','scientific_source_qualification',
        'scientific_SOURCE_receipt','scientific_SOURCE_manifest','scientific_FINAL_receipt','scientific_FINAL_manifest',
        'admitted_policy','final_checkpoint_receipt','FIT_PASS001_score','FIT_PASS002_score','SCORE_score')
    inputs={prefix+k:old['inputs'][k] for k in keep};documents={prefix+k:docs[k] for k in keep}
    def put(key,value=None,reference=None):
        reference=reference or ref('/factored/'+key+('.json' if value is not None else '.npz'))
        inputs[prefix+key]=reference
        if value is not None:documents[prefix+key]=value
        return reference
    original=docs['scientific_plan'];gate=policy[x.H4_SAVED_SCI_NAME.lower()]
    gate['source_qualification']=inputs[prefix+'scientific_source_qualification']
    put('SCORE_target_certificate',docs['SCORE_certificate'],old['inputs']['SCORE_certificate'])
    initial=put('INITIAL_score',{'metrics':{'initial':True}})
    factory=put('factory_reference',{'model_contract':original['metadata']['model_contract'],'initial_score':initial})
    adopted={'packets':{},'original_INITIAL_score':initial,'original_factory_reference':factory,
        'original_model_contract_sha256':original['metadata']['model_contract']['contract_sha256'],
        'own_original_scientific_failed_terminal':inputs[prefix+'scientific_terminal']}
    for name in ('FIT_PASS001','FIT_PASS002','SCORE'):
        saved=docs[name+'_score'];pred=saved['prediction'];n=pred['rows']
        for key in ('issue_ns','source_rows'):pred['array_headers'][key]['shape']=[n]
        put(name+'_prediction',reference=pred['arrays'])
        adopted['packets'][name]={'prediction':pred['arrays'],'array_headers':pred['array_headers'],
            'score':inputs[prefix+name+'_score'],'rows':n,'population_role':pred['population_role']}
    final=docs['scientific_FINAL_manifest'];final['files'] += [dict(inputs[prefix+n+'_prediction']) for n in ('FIT_PASS001','FIT_PASS002')]
    docs['scientific_FINAL_receipt']['members_verified']=len(final['files'])
    for kind,name in x._H4_ORIGINAL_CLOSED_READOUTS.items():
        refs={key:ref('/factored/'+kind+'_'+key+'.json') for key in ('plan','claim','terminal','result')}
        result={'plan':refs['plan'],'claim':refs['claim'],'saved_scientific_plan':inputs[prefix+'scientific_plan'],
            'saved_scientific_terminal':inputs[prefix+'scientific_terminal'],'saved_scientific_parent_status':'FAILED_CONSUMED',
            **dict.fromkeys(('model_constructions','model_fits','NN_forwards','optimizer_updates','checkpoint_loads','normalization_fits','target_statistics_fits'),0)}
        if kind=='saved':result.update(SCORE_certificate_reproduced_exactly=True,H4_forecast_and_path_report={'proper':docs['SCORE_score']['metrics']})
        else:result.update(saved_FIT_proper_reproduced_exactly=True,passes={n:{'proper':docs[n+'_score']['metrics']} for n in ('FIT_PASS001','FIT_PASS002')})
        put(kind+'_plan',{'name':name,'stage':name.lower()},refs['plan']);put(kind+'_claim',{'plan':refs['plan']},refs['claim'])
        put(kind+'_result',result,refs['result']);put(kind+'_terminal',{'status':'COMPLETE','exit_code':0,
            'plan':refs['plan'],'claim':refs['claim'],'result':refs['result'],'test_data_used':False},refs['terminal'])
        g={'status':'CLOSED_CONSUMED_COMPLETE',**refs,'remaining_invocations':0,'max_invocations':1,'claimed_invocations':1,'completed_invocations':1,
            **dict.fromkeys(('execution_authorized','training_authorized','relaunch_authorized','TEST_authorized'),False)}
        policy[name.lower()]=g
        for label in ('SOURCE','FINAL'):
            members=[dict(v) for v in refs.values()]
            man=put(kind+'_'+label+'_manifest',{'plan':refs['plan'],'label':label,'files':members})
            rec=put(kind+'_'+label+'_receipt',{'plan':refs['plan'],'label':label,'manifest_sha256':man['sha256'],
                'members_verified':len(members),'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True})
            g[label+'_backup_verified']=True;g[label+'_backup']={'manifest':man,'receipt':rec}
        adopted['closed_saved_readout_result' if kind=='saved' else 'closed_FIT_margin_result']=refs['result']
    put('fixed_design',{'evaluation':{'original_H4_matched':adopted},
        'SCORE':{'original_H4_projected_certificate':inputs[prefix+'SCORE_target_certificate']}},x.H4_FACTORED_FIXED_DESIGN_REF)
    inventories.clear()
    return inputs,documents,policy,inventories


@pytest.mark.parametrize('admitted',[False,True])
def test_h4_factored_original_metadata_exact_three_real_Nx3_packets_and_closed_proofs(monkeypatch,admitted):
    inputs,docs,policy,inventories=h4_factored_original_metadata_fixture(monkeypatch)
    policy['training_enabled']=policy['native_training_enabled']=admitted
    before=copy.deepcopy((inputs,docs,policy))
    result=x.validate_h4_factored_original_references(inputs,docs,policy)
    assert set(result['predictions'])=={'FIT_PASS001','FIT_PASS002','SCORE'}
    assert result['NPZ_archives']==3 and result['selected_arrays']==12 and len(inventories)==3
    assert result['generic_failed_parent_relaxation'] is False and result['old_weights_optimizer_RNG_loaded'] is False
    assert all(v['array_headers']['h4_preference_logits']['shape'][1]==3 for v in result['predictions'].values())
    assert (inputs,docs,policy)==before


@pytest.mark.parametrize('mutation',['failed_status','failed_error','cursor','capsule_readback','closed_status','closed_relaunch',
    'old_Nx2','old_axis','old_role','proper_mismatch','initial_identity','design_ref','extra_payload'])
def test_h4_factored_original_metadata_rejects_lifecycle_or_relabel_drift(monkeypatch,mutation):
    inputs,docs,policy,_=h4_factored_original_metadata_fixture(monkeypatch);p='original_H4_'
    if mutation=='failed_status':policy[x.H4_SAVED_SCI_NAME.lower()]['status']='CLOSED_CONSUMED_COMPLETE'
    if mutation=='failed_error':docs[p+'scientific_terminal']['error']='OTHER_ERROR'
    if mutation=='cursor':docs[p+'final_checkpoint_receipt']['cursor']=1255
    if mutation=='capsule_readback':docs[p+'margin_FINAL_receipt']['independent_member_readback']=False
    if mutation=='closed_status':policy[x._H4_ORIGINAL_CLOSED_READOUTS['saved'].lower()]['status']='ADMITTED_ONE_USE'
    if mutation=='closed_relaunch':policy[x._H4_ORIGINAL_CLOSED_READOUTS['margin'].lower()]['relaunch_authorized']=True
    if mutation=='old_Nx2':docs[p+'FIT_PASS001_score']['prediction']['array_headers']['h4_preference_logits']['shape'][1]=2
    if mutation=='old_axis':docs[p+'FIT_PASS001_score']['prediction']['array_headers']['issue_ns']['shape'][0]=1
    if mutation=='old_role':docs[p+'FIT_PASS002_score']['prediction']['population_role']='SCORE'
    if mutation=='proper_mismatch':docs[p+'margin_result']['passes']['FIT_PASS001']['proper']={'different':True}
    if mutation=='initial_identity':docs[p+'factory_reference']['initial_score']=ref('/other.json')
    if mutation=='design_ref':inputs[p+'fixed_design']={**inputs[p+'fixed_design'],'sha256':'0'*64}
    if mutation=='extra_payload':inputs[p+'extra_payload']=ref('/unbound.npz')
    with pytest.raises(ValueError):x.validate_h4_factored_original_references(inputs,docs,policy)



def h4_alignment_plan_fixture(monkeypatch):
    inputs = {value: ref('/alignment/' + value + ('.npz' if value in ('source_arrays', 'h4_fit_arrays') else '.json'))
        for value in x.H4_FIT_ALIGNMENT_INPUT_MAP.values()}
    inputs['design'] = dict(x.H4_FIT_ALIGNMENT_DESIGN_REF)
    zero = dict.fromkeys(('model_fits', 'model_constructions', 'NN_forwards', 'optimizer_updates', 'checkpoint_loads',
        'normalization_fits', 'target_statistics_fits', 'feature_gathers', 'provider_calls', 'SCORE_payload_decodes', 'TEST_rows'), 0)
    design = {'schema_version': 'gx1_H4_FIT_target_path_alignment_design_v1',
        'status': 'ADOPTED_SOURCE_QUALIFICATION_ONLY_NO_PLAN_ADMISSION',
        'inputs': {key: inputs[value] for key, value in x.H4_FIT_ALIGNMENT_INPUT_MAP.items()},
        'execution': x.EXECUTION, 'summary_quantiles': x.ACT_QUANTILES, 'zero_authorities': zero,
        'decode_budget': x.H4_FIT_ALIGNMENT_DECODE, 'source_keys': list(x.H4_FIT_ALIGNMENT_SOURCE_KEYS),
        'target_keys': list(x.H4_FIT_TARGET_KEYS),
        **dict.fromkeys(('execution_authorized', 'training_authorized', 'model_or_threshold_selection', 'SCORE_read_allowed', 'TEST_authorized'), False)}
    inputs['fixed_levels'] = x.H4_FIT_ALIGNMENT_LEVELS; design['inputs']['existing_FIT_levels'] = inputs['fixed_levels']
    documents = {'design': design}; policy = {'current_work': {x.WORK_KEY: {'next_FIT_target_path_alignment_diagnosis': {
        'design': inputs['design'], 'inputs': design['inputs']}}}}
    metadata = x.validate_h4_fit_target_alignment_metadata; calls = []
    monkeypatch.setattr(x, '_h4_fit_target_alignment_inputs', lambda value: (inputs, documents, policy))
    monkeypatch.setattr(x.base, 'git', lambda *a: 'f' * 40)
    monkeypatch.setattr(x, 'validate_h4_fit_target_alignment_metadata', lambda *a: calls.append(a))
    owners = {key: 'b' * 64 for key in (x.SELF_PATH, x.SELF_TEST, 'gx1/audit/native_m5_full_direction_study_v1.py',
        'gx1/audit/native_ta_feature_evidence_v1.py', 'tests/test_native_ta_feature_evidence_v1.py', 'gx1/audit/native_m5_price_path_research_v1.py')}
    plan = x.build_h4_fit_target_alignment_plan(name='DIRECTION_H4_FIT_TARGET_ALIGNMENT_20261204_001',
        source_owners=owners, design=inputs['design'])
    return plan, documents, policy, metadata, calls


def test_h4_fit_alignment_builder_reuses_execution_and_only_two_payloads_without_decoding(monkeypatch):
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('alignment builder decoded payload'))
    plan, docs, _, _, calls = h4_alignment_plan_fixture(monkeypatch)
    assert plan['kind'] == x.H4_FIT_TARGET_ALIGNMENT_KIND and plan['execution'] == x.EXECUTION
    assert 'level_class_intersections' not in plan
    assert len(calls) == 1 and calls[0][0] is plan
    assert plan['decode_budget'] == x.H4_FIT_ALIGNMENT_DECODE
    assert plan['limits'] == {'max_rows': 70579} and plan['summary_quantiles'] == x.ACT_QUANTILES
    assert set(plan['payloads']) == {'source_arrays', 'h4_fit_arrays'}
    assert plan['parents'] == {role: {key: role + '_' + key for key in x.PARENT_KEYS} for role in ('events', 'fit_data')}
    assert all(plan[key] == 0 and type(plan[key]) is int for key in docs['design']['zero_authorities'])
    assert not plan['SCORE_read_allowed'] and not plan['training_authorized']


@pytest.mark.parametrize('mutation', ['extra_npz', 'old_checkpoint', 'alias_payload', 'SCORE', 'bool_count',
    'projection', 'wrong_rows', 'extra_parent', 'extra_quantile', 'wrong_cap'])
def test_h4_fit_alignment_plan_rejects_scope_or_authority_expansion(monkeypatch, mutation):
    plan, *_ = h4_alignment_plan_fixture(monkeypatch)
    if mutation == 'extra_npz': plan['inputs']['forecast'] = ref('/SCORE.npz')
    if mutation == 'old_checkpoint': plan['inputs']['old_model'] = ref('/INITIAL.pt')
    if mutation == 'alias_payload': plan['payloads']['alias'] = {'input_key': 'source_arrays'}
    if mutation == 'SCORE': plan['SCORE_read_allowed'] = True
    if mutation == 'bool_count': plan['decode_budget'] = {**plan['decode_budget'], 'NPZ_archives': True}
    if mutation == 'projection': plan['decode_budget'] = {**plan['decode_budget'], 'target_projections': 1}
    if mutation == 'wrong_rows': plan['limits'] = {'max_rows': 70578}
    if mutation == 'extra_parent': plan['parents']['old_science'] = dict(plan['parents']['events'])
    if mutation == 'extra_quantile': plan['summary_quantiles'] = [0., .5, .95, 1.]
    if mutation == 'wrong_cap': plan['execution'] = {**plan['execution'], 'memory': '16G'}
    with pytest.raises(ValueError): x.validate_plan(plan)


@pytest.mark.parametrize('mutation', ['design_ref', 'source_keys', 'target_keys', 'authority'])
def test_h4_fit_alignment_metadata_rejects_bad_adoption_before_raw_or_payload(monkeypatch, mutation):
    plan, docs, policy, metadata, _ = h4_alignment_plan_fixture(monkeypatch)
    monkeypatch.setattr(x.base, '_closed_evidence', lambda *a: pytest.fail('bad design reached RAW'))
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('metadata decoded payload'))
    if mutation == 'design_ref': policy['current_work'][x.WORK_KEY]['next_FIT_target_path_alignment_diagnosis']['design'] = ref('/other.json')
    if mutation == 'source_keys': docs['design']['source_keys'] = list(x.H4_FIT_ALIGNMENT_SOURCE_KEYS) + ['atr_asof']
    if mutation == 'target_keys': docs['design']['target_keys'] = list(x.H4_FIT_TARGET_KEYS)[:-1]
    if mutation == 'authority': docs['design']['SCORE_read_allowed'] = True
    with pytest.raises(ValueError, match='H4_FIT_ALIGNMENT_ADOPTED_DESIGN'):
        metadata(plan, policy, docs)


def test_h4_fit_alignment_loader_selects_twenty_members_from_two_archives_and_checks_bytes(monkeypatch, tmp_path):
    plan, docs, *_ = h4_alignment_plan_fixture(monkeypatch)
    source = {key: np.arange(3, dtype=np.int64) for key in x.H4_FIT_ALIGNMENT_SOURCE_KEYS}
    source['unselected_source_member'] = np.arange(2.)
    targets = {key: np.arange(3, dtype=np.int64) for key in x.H4_FIT_TARGET_KEYS}
    for role, packet, certificate_key in (('source_arrays', source, 'source_certificate'), ('h4_fit_arrays', targets, 'h4_fit_certificate')):
        path = tmp_path / (role + '.npz'); np.savez(path, **packet)
        plan['inputs'][role] = x.base.ref(path)
        docs[certificate_key] = {'array_headers': {key: {'shape': list(value.shape), 'dtype': value.dtype.str, 'sha256': x.base.digest(value)} for key, value in packet.items()}}
    packets = x.load_packets(plan, docs)
    assert packets['decode_counts'] == x.H4_FIT_ALIGNMENT_DECODE
    assert tuple(packets['source']) == x.H4_FIT_ALIGNMENT_SOURCE_KEYS
    assert tuple(packets['targets']) == x.H4_FIT_TARGET_KEYS and 'unselected_source_member' not in packets['source']
    docs['source_certificate']['array_headers']['mfe_atr']['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='H4_SCI_ARRAY_BYTES:mfe_atr'): x.load_packets(plan, docs)


@pytest.mark.parametrize('intersections', [False, True])
def test_h4_fit_alignment_report_passes_original_masks_levels_and_exact_provenance(monkeypatch, intersections):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    plan, docs, *_ = h4_alignment_plan_fixture(monkeypatch)
    if intersections:
        plan['inputs']['design'] = dict(x.H4_FIT_LEVEL_CLASS_DESIGN_REF); plan['level_class_intersections'] = True
    source = {key: object() for key in x.H4_FIT_ALIGNMENT_SOURCE_KEYS}; target = {'unchanged_target': True}
    docs.update({key: {'identity': key} for key in ('source_schema', 'task_contract', 'h4_fit_certificate', 'h4_fit_class_prior', 'fixed_levels')})
    docs['source_certificate'] = {'array_headers': {key: {'original': key} for key in (*x.H4_FIT_ALIGNMENT_SOURCE_KEYS, 'unselected')}}
    calls = []
    def pure(**kwargs):
        calls.append(kwargs)
        if intersections: assert kwargs['level_class_intersections'] is True
        else: assert 'level_class_intersections' not in kwargs
        assert kwargs['source_arrays'] is source and kwargs['targets'] is target
        assert set(kwargs['source_array_headers']) == set(x.H4_FIT_ALIGNMENT_SOURCE_KEYS)
        assert kwargs['fixed_levels'] is docs['fixed_levels'] and kwargs['fixed_quantiles'] == x.ACT_QUANTILES
        assert set(kwargs['provenance']) == {'design', 'source_arrays', 'source_certificate', 'source_schema',
            'fit_task_contract', 'fit_target_certificate', 'fit_class_prior', 'fixed_levels'}
        assert kwargs['provenance']['fixed_levels'] == x.H4_FIT_ALIGNMENT_LEVELS and kwargs['max_rows'] == 70579
        return {'pure_alignment_report': True}
    monkeypatch.setattr(evidence, 'review_h4_fit_target_path_alignment', pure)
    packets = {'source': source, 'targets': target, 'decode_counts': dict(x.H4_FIT_ALIGNMENT_DECODE)}
    report = x.report(plan, docs, packets)
    assert len(calls) == 1 and report['pure_alignment_report'] and report['counts'] == plan['decode_budget']
    packets['decode_counts']['selected_arrays'] = 21
    with pytest.raises(ValueError, match='H4_FIT_ALIGNMENT_ACTUAL_COUNTS'): x.report(plan, docs, packets)
    assert len(calls) == 1



def test_h4_fit_alignment_inspect_uses_new_metadata_and_canonical_builder_without_payload(monkeypatch):
    plan, docs, policy, _, calls = h4_alignment_plan_fixture(monkeypatch)
    plan['name'] = 'DIRECTION_H4_FIT_TARGET_ALIGNMENT_20991231_999'; plan['stage'] = plan['name'].lower()
    plan['output_root'] = str(x.H4_SAVED_ROOT / plan['name'])
    binding, policy_ref = ref('/alignment/PLAN.json'), ref('/alignment/POLICY.json')
    for key, value in plan['inputs'].items():
        if Path(value['path']).suffix == '.json': docs.setdefault(key, {'synthetic': key})
    lookup = {value['path']: value for value in plan['inputs'].values()}
    lookup.update({str(x.base.POLICY): policy_ref})
    monkeypatch.setattr(x.base, 'ref', lambda path: lookup[str(path)])
    monkeypatch.setattr(x.base, 'read', lambda value: plan if value == binding else policy if value == policy_ref
        else docs[next(key for key, entry in plan['inputs'].items() if entry == value)])
    monkeypatch.setattr(x.base, 'git', lambda *args: 'work/gx1-current' if args == ('branch', '--show-current')
        else 'f' * 40 if args == ('rev-parse', 'HEAD') else '')
    monkeypatch.setattr(x.base, 'sha', lambda _: 'b' * 64)
    gate_calls = []; monkeypatch.setattr(x, 'validate_gate', lambda *a, **kw: gate_calls.append(kw))
    monkeypatch.setattr(x, 'payload_guard', lambda _: {'denied_attempts': 0})
    rebuilt = []
    monkeypatch.setattr(x, 'build_h4_fit_target_alignment_plan', lambda **kwargs: rebuilt.append(kwargs) or copy.deepcopy(plan))
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('metadata decoded NPZ'))
    monkeypatch.setattr(x, '_npz_header_inventory', lambda *a: pytest.fail('metadata read NPZ headers'))
    actual = x.inspect(binding['path'], binding['sha256'], admitted=False)
    assert actual[0] is plan and actual[3] == docs and gate_calls == [{'admitted': False}]
    assert calls[-1][0] is plan and len(rebuilt) == 1
    assert rebuilt[0]['design'] == plan['inputs']['design'] and rebuilt[0]['source_commit'] == plan['source_commit']



def h4_alignment_metadata_fixture(monkeypatch):
    """Synthetic closed-parent boundary with distinct base and model identities."""
    from gx1.audit import native_m5_full_direction_study_v1 as worker
    plan, docs, policy, metadata, _ = h4_alignment_plan_fixture(monkeypatch); inputs = plan['inputs']
    extra = ('raw_plan', 'raw_claim', 'raw_result', 'raw_terminal', 'raw_FINAL_receipt', 'raw_FINAL_manifest',
        'raw_SOURCE_receipt', 'raw_SOURCE_manifest', 'raw_source_qualification', 'raw_phase_completion',
        'events_source_qualification', 'fit_data_source_qualification', 'fit_data_plan', 'full_axis_proof')
    inputs.update({key: ref('/alignment/' + key + '.json') for key in extra})
    for role in ('events', 'raw', 'fit_data'):
        docs[role + '_source_qualification'] = {'status': 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'}
    raw = {'phase_completion': inputs['raw_phase_completion'], 'folds': {'F1': {'levels': inputs['fixed_levels']}}}
    raw_plan = {'kind': 'raw'}; docs.update(raw_result=raw, raw_plan=raw_plan)
    refs = {key: inputs['raw_' + key] for key in x.PARENT_KEYS}
    files = {inputs['raw_phase_completion']['path']: {'sha256': inputs['raw_phase_completion']['sha256']}}
    monkeypatch.setattr(x.base, '_closed_evidence', lambda *a: (raw, raw_plan, refs, files))
    docs['raw_SOURCE_manifest'] = {'plan': inputs['raw_plan'],
        'files': [inputs['raw_plan'], inputs['raw_source_qualification']]}
    docs['raw_SOURCE_receipt'] = {'label': 'SOURCE', 'plan': inputs['raw_plan'],
        'manifest_sha256': inputs['raw_SOURCE_manifest']['sha256'], 'members_verified': 2,
        'separate_mac_disk': True, 'F_FULLFSYNC': True, 'independent_member_readback': True}
    policy[x.base.STAGE + '_raw_001'] = {'SOURCE_backup_verified': True, 'SOURCE_receipt': inputs['raw_SOURCE_receipt']}
    monkeypatch.setattr(worker, 'parent_metadata_witness', lambda *a: None)
    model_hash, base_hash = '1' * 64, '2' * 64
    common = {'rows': 70579, 'issue_ns_sha256': 'i' * 64, 'source_rows_sha256': 'r' * 64}
    support = {'known_rows': 60215, 'unknown_rows': 10364, 'class_counts': [15176, 15959, 29080],
        'common_known_mask_sha256': 'k' * 64}
    source_refs = {key: inputs[key] for key in ('source_arrays', 'source_certificate', 'source_schema')}
    source_headers = {key: {'shape': [70579], 'dtype': '<i8', 'sha256': key} for key in x.H4_FIT_ALIGNMENT_SOURCE_KEYS}
    target_headers = {key: {'shape': [70579], 'dtype': '<i8', 'sha256': key} for key in x.H4_FIT_TARGET_KEYS}
    docs['source_certificate'] = {**common, 'arrays': inputs['source_arrays'], 'model_schema': inputs['source_schema'],
        'fold_id': 'F1', 'population_role': 'FIT', 'lower_ns': 1609459200000000000, 'upper_ns': 1640995200000000000,
        'target_contract_sha256': model_hash, 'raw_parent': inputs['raw_phase_completion'],
        'levels': inputs['fixed_levels'], 'M1_used': False, 'TEST_rows': 0, 'array_headers': source_headers}
    shared = {**common, **support, **source_refs, 'fit_cutoff_ns': 1640995200000000000,
        'original_target_contract_sha256': model_hash, 'TEST_rows': 0}
    docs['task_contract'] = {**shared, 'fold_id': 'F1', 'population_role': 'FIT', 'lower_ns': 1609459200000000000,
        'contract_sha256': 't' * 64, 'issue_path_contract_sha256': base_hash}
    docs['h4_fit_certificate'] = {**shared, 'fold_id': 'F1', 'population_role': 'FIT',
        'contract_sha256': 'c' * 64, 'task_contract_sha256': 't' * 64, 'array_headers': target_headers}
    docs['h4_fit_class_prior'] = {**shared, 'task_contract_sha256': 't' * 64,
        'target_certificate_sha256': 'c' * 64, 'task_contract': inputs['task_contract']}
    docs['full_axis_proof'] = {**shared, 'FIT_rows': 70579, 'plan': inputs['fit_data_plan'],
        **{output: inputs[key] for key, output in {'h4_fit_arrays': 'arrays', 'task_contract': 'task_contract',
            'h4_fit_certificate': 'target_certificate', 'h4_fit_class_prior': 'class_prior'}.items()}}
    docs['events_result'] = {'folds': {'F1': {'levels': inputs['fixed_levels'], 'model_schema': inputs['source_schema'],
        'populations': {'fit': {'arrays': inputs['source_arrays'], 'certificate': inputs['source_certificate'],
            'model_schema': inputs['source_schema']}}}}, 'target_contract': {'contract_sha256': base_hash}}
    docs['events_plan'] = {'kind': 'events', 'name': 'EVENTS_001',
        'inputs': {'raw_parent': inputs['raw_phase_completion'], 'F1_fit_levels': inputs['fixed_levels']}}
    docs['fit_data_plan'] = {'name': x.H4_FIT_DATA_NAME, 'kind': 'h4_preference_fit_data', 'inputs': {
        'fit_arrays': inputs['source_arrays'], 'fit_certificate': inputs['source_certificate'], 'source_schema': inputs['source_schema']}}
    docs['fit_data_result'] = {'kind': 'h4_preference_fit_data', 'complete': True,
        **{output: inputs[key] for key, output in x.H4_FIT_OUTPUTS.items()}}
    timeframes, sides = ['M5', 'M15', 'H1', 'H4', 'D1'], ['UP', 'DOWN']
    h4_levels = [[1., 2., 3., 4.], [2., 3., 4., 5.]]
    docs['source_schema'] = {'contract_sha256': model_hash, 'base_target_contract_sha256': base_hash,
        'levels': inputs['fixed_levels'], 'timeframes': timeframes, 'side_order': sides}
    docs['fixed_levels'] = {'fold_id': 'F1', 'fit_cutoff_ns': 1640995200000000000,
        'fit_issue_ns_sha256': common['issue_ns_sha256'], 'fit_source_rows_sha256': common['source_rows_sha256'],
        'quantiles': [.25, .5, .75, .9], 'level_names': ['q25', 'q50', 'q75', 'q90'],
        'timeframes': timeframes, 'side_order': sides, 'levels_atr': [h4_levels] * 5}
    docs['design']['FIT_population'] = {'rows': 70579, 'known_rows': 60215, 'UNKNOWN_rows': 10364,
        'class_counts': [15176, 15959, 29080], 'lower_ns': 1609459200000000000, 'upper_ns': 1640995200000000000,
        'timeframe': 'H4', 'timeframe_index': 3, 'issue_relative_horizon_seconds': 14400, 'source_bar_seconds': 300}
    docs['design']['fixed_levels'] = {'reference': inputs['fixed_levels'], 'H4_levels_atr': h4_levels}
    return plan, docs, policy, metadata


@pytest.mark.parametrize('mutation', [None, 'model_hash', 'base_hash'])
def test_h4_fit_alignment_metadata_separates_model_schema_and_base_path_contract(monkeypatch, mutation):
    plan, docs, policy, metadata = h4_alignment_metadata_fixture(monkeypatch)
    schema = docs['source_schema']
    assert schema['contract_sha256'] != schema['base_target_contract_sha256']
    assert schema['contract_sha256'] == docs['source_certificate']['target_contract_sha256']
    assert schema['base_target_contract_sha256'] == docs['task_contract']['issue_path_contract_sha256']
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('metadata decoded payload'))
    if mutation == 'model_hash': schema['contract_sha256'] = schema['base_target_contract_sha256']
    if mutation == 'base_hash': schema['base_target_contract_sha256'] = schema['contract_sha256']
    if mutation:
        with pytest.raises(ValueError, match='H4_FIT_ALIGNMENT_FULL_FIT_IDENTITY'):
            metadata(plan, policy, docs)
    else:
        metadata(plan, policy, docs)



def h4_level_class_metadata_fixture(monkeypatch):
    plan, docs, policy, metadata = h4_alignment_metadata_fixture(monkeypatch)
    plan['inputs']['design'] = dict(x.H4_FIT_LEVEL_CLASS_DESIGN_REF); plan['level_class_intersections'] = True
    review = ref('/alignment/completed_alignment_review.json')
    docs['design'].update(schema_version='gx1_H4_FIT_level_class_path_intersections_design_v1',
        extends_completed_design=dict(x.H4_FIT_ALIGNMENT_DESIGN_REF), reason_review=review)
    policy['current_work'][x.WORK_KEY]['next_FIT_level_class_path_intersection_diagnosis'] = {
        'design': dict(x.H4_FIT_LEVEL_CLASS_DESIGN_REF), 'reason_review': review}
    return plan, docs, policy, metadata


def test_h4_fit_level_class_builder_adds_only_pinned_true_mode_and_preserves_twenty_array_scope(monkeypatch):
    plan, docs, policy, _, _ = h4_alignment_plan_fixture(monkeypatch)
    old = copy.deepcopy(plan)
    plan['inputs']['design'] = dict(x.H4_FIT_LEVEL_CLASS_DESIGN_REF)
    docs['design']['schema_version'] = 'gx1_H4_FIT_level_class_path_intersections_design_v1'
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('new builder decoded payload'))
    new = x.build_h4_fit_target_alignment_plan(name='DIRECTION_H4_FIT_TARGET_ALIGNMENT_20991231_002',
        source_owners=plan['source_owners'], design=x.H4_FIT_LEVEL_CLASS_DESIGN_REF)
    assert new['level_class_intersections'] is True and 'level_class_intersections' not in old
    assert new['inputs']['design'] == x.H4_FIT_LEVEL_CLASS_DESIGN_REF
    assert all(new[key] == old[key] for key in ('kind', 'parents', 'payloads', 'execution', 'limits',
        'summary_quantiles', 'decode_budget', *docs['design']['zero_authorities']))
    assert new['decode_budget']['selected_arrays'] == 20 and len(new['payloads']) == 2


def test_h4_fit_level_class_metadata_accepts_exact_extension_without_new_payload_or_parent_routes(monkeypatch):
    plan, docs, policy, metadata = h4_level_class_metadata_fixture(monkeypatch)
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('class metadata decoded payload'))
    metadata(plan, policy, docs)
    assert plan['level_class_intersections'] is True and plan['decode_budget'] == x.H4_FIT_ALIGNMENT_DECODE
    assert docs['design']['extends_completed_design'] == policy['current_work'][x.WORK_KEY]['next_FIT_target_path_alignment_diagnosis']['design']


@pytest.mark.parametrize('mutation', ['missing', 'false', 'integer', 'string', 'old_ref_with_true',
    'new_schema_on_old', 'old_schema_on_new', 'unknown_ref', 'extension', 'reason', 'budget', 'source_members'])
def test_h4_fit_level_class_rejects_mode_design_schema_or_twenty_array_drift(monkeypatch, mutation):
    plan, docs, policy, metadata = h4_level_class_metadata_fixture(monkeypatch)
    if mutation == 'missing': plan.pop('level_class_intersections')
    if mutation == 'false': plan['level_class_intersections'] = False
    if mutation == 'integer': plan['level_class_intersections'] = 1
    if mutation == 'string': plan['level_class_intersections'] = 'true'
    if mutation == 'old_ref_with_true': plan['inputs']['design'] = dict(x.H4_FIT_ALIGNMENT_DESIGN_REF)
    if mutation == 'new_schema_on_old':
        plan['inputs']['design'] = dict(x.H4_FIT_ALIGNMENT_DESIGN_REF); plan.pop('level_class_intersections')
    if mutation == 'old_schema_on_new': docs['design']['schema_version'] = 'gx1_H4_FIT_target_path_alignment_design_v1'
    if mutation == 'unknown_ref': plan['inputs']['design'] = ref('/arbitrary_mode.json')
    if mutation == 'extension': docs['design']['extends_completed_design'] = ref('/other_completed_design.json')
    if mutation == 'reason': docs['design']['reason_review'] = ref('/other_review.json')
    if mutation == 'budget': plan['decode_budget'] = {**plan['decode_budget'], 'selected_arrays': 21}
    if mutation == 'source_members': docs['design']['source_keys'] = [*x.H4_FIT_ALIGNMENT_SOURCE_KEYS, 'atr_asof']
    with pytest.raises(ValueError):
        x.validate_plan(plan)
        metadata(plan, policy, docs)


def stability_fixture(monkeypatch, tmp_path):
    from gx1.audit import native_m5_price_path_readout_v1 as pure
    inputs = {key: ref('/frozen/' + key + '.json') for key in ('temporal_manifest','fit_class_prior','task_contract')}
    spec = {'schema_version':'gx1_H4_saved_stability_design_v1','status':'ADOPTED_SOURCE_PREPARATION_NO_JOB_ADMISSION',
        'kind':x.H4_STABILITY_KIND,'execution':dict(x.H4_STABILITY_EXECUTION),'decode_budget':dict(x.H4_STABILITY_DECODE),
        'zero_authorities':dict(x.H4_STABILITY_ZERO),'execution_authorized':False,'whole_project_goal_complete':False,
        'population_rows':{'FIT':34926,'CONTROL':35653},'method_protocol':pure.h4_stability_method_protocol(),
        **inputs,'parents':{},'targets_by_population':{},'predictions_by_model_population':{'linear':{},'native':{}}}
    docs = {'design':spec,'task_contract':{'contract_sha256':'b'*64},
        'fit_class_prior':{'rows':34926,'task_contract_sha256':'b'*64,'task_contract':inputs['task_contract']},
        'temporal_manifest':{'task_contract':inputs['task_contract'],'H4_fit_class_prior':inputs['fit_class_prior']}}
    policy = {key:False for key in x.base.CLOSED_FLAGS}
    policy['current_work'] = {x.WORK_KEY:{'next_H4_stability_diagnosis':{'design':x.H4_STABILITY_DESIGN}}}
    for pop,slot in (('FIT','fit'),('CONTROL','score')):
        n=spec['population_rows'][pop];key=pop.lower()+'_labels';cert=pop.lower()+'_certificate'
        inputs[key]=ref('/frozen/'+key+'.npz');inputs[cert]=ref('/frozen/'+cert+'.json')
        spec['targets_by_population'][pop]={'arrays':inputs[key],'certificate':inputs[cert]}
        docs['temporal_manifest'][slot]=spec['targets_by_population'][pop]
        headers={field:{'shape':[n],'dtype':'|b1' if field=='preference_mask' else '<i8','sha256':'a'*64}
            for field in x.H4_STABILITY_TARGET_KEYS}
        docs[cert]={'population_role':pop,'rows':n,'task_contract_sha256':'b'*64,'array_headers':headers}
        for model in ('linear','native'):
            key=model+'_'+pop.lower();inputs[key]=ref('/frozen/'+key+'.npz')
            spec['predictions_by_model_population'][model][pop]=inputs[key]
            packet={'arrays':inputs[key],'rows':n,'task_contract':inputs['task_contract'],'fit_class_prior':inputs['fit_class_prior'],
                'array_headers':{field:copy.deepcopy(headers[field]) for field in ('issue_ns','source_rows')}}
            packet['array_headers'].update(h4_preference_component_logits={'shape':[n,2],'dtype':'<f4','sha256':'c'*64},
                h4_preference_prediction_valid={'shape':[n,1],'dtype':'|b1','sha256':'d'*64})
            result=docs.setdefault(model+'_result',{});path=x._h4_stability_packet_path(model,pop)
            for part in path[:-1]:result=result.setdefault(part,{})
            result[path[-1]]=packet
    numerical=list(inputs.values())
    for role in ('linear','native','temporal_data'):
        refs={key:ref('/frozen/'+role+'_'+key+'.json') for key in (*x.PARENT_KEYS,'SOURCE_receipt','SOURCE_manifest')}
        spec['parents'][role]=refs;inputs.update({role+'_'+key:value for key,value in refs.items()})
        pd={'plan':{'stage':role},'claim':{'plan':refs['plan']},'result':docs.get(role+'_result',{})}
        pd['result'].update(plan=refs['plan'],claim=refs['claim'])
        pd['terminal']={'status':'COMPLETE','exit_code':0,'plan':refs['plan'],'claim':refs['claim'],'result':refs['result']}
        for label in ('SOURCE','FINAL'):
            files=[refs['plan']] if label=='SOURCE' else [refs[k] for k in ('plan','claim','result','terminal')]
            if role=='temporal_data' and label=='SOURCE':files=files+numerical
            pd[label+'_manifest']={'plan':refs['plan'],'files':files}
            pd[label+'_receipt']={'label':label,'plan':refs['plan'],'manifest_sha256':refs[label+'_manifest']['sha256'],
                'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True,'members_verified':len(files)}
        docs.update({role+'_'+key:value for key,value in pd.items()})
        policy[role]={'status':'CLOSED_CONSUMED_COMPLETE','execution_authorized':False,'training_authorized':False,
            'relaunch_authorized':False,'TEST_authorized':False,'remaining_invocations':0,'max_invocations':1,
            'claimed_invocations':1,'completed_invocations':1,**{key:refs[key] for key in ('plan','claim','result','terminal')},
            **{label+'_backup_verified':True for label in ('SOURCE','FINAL')},
            **{label+'_backup':{key:refs[label+'_'+key] for key in ('receipt','manifest')} for label in ('SOURCE','FINAL')}}
    inputs['design']=dict(x.H4_STABILITY_DESIGN)
    lookup={value['path']:docs[key] for key,value in inputs.items() if key in docs}
    policy_path=tmp_path/'POLICY.json';policy_path.write_text(json.dumps(policy))
    monkeypatch.setattr(x.base,'POLICY',policy_path)
    monkeypatch.setattr(x.base,'read',lambda binding:lookup[binding['path']])
    monkeypatch.setattr(x.base,'git',lambda *args:'e'*40)
    owners={key:'f'*64 for key in x.H4_STABILITY_SOURCES}
    monkeypatch.setattr(x,'h4_stability_source_scope',lambda:owners)
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('metadata decoded payload'))
    plan=x.build_h4_stability_plan(name='DIRECTION_H4_STABILITY_20261205_001',source_owners=owners,design=x.H4_STABILITY_DESIGN)
    return plan,docs,policy


def test_h4_stability_builder_authenticates_source_only_inputs_without_payload(monkeypatch,tmp_path):
    plan,docs,policy=stability_fixture(monkeypatch,tmp_path)
    assert len(plan['source_owners'])==17 and len(plan['inputs'])==36
    assert len(plan['payloads'])==6 and plan['decode_budget']==x.H4_STABILITY_DECODE
    x.validate_plan(plan);x.validate_h4_stability_metadata(plan,policy,docs)
    # FIT prior is intentionally in the original SOURCE, not in any FINAL.
    m=docs['temporal_data_SOURCE_manifest'];m['files']=[v for v in m['files'] if v!=plan['inputs']['fit_class_prior']]
    docs['temporal_data_SOURCE_receipt']['members_verified']=len(m['files'])
    with pytest.raises(ValueError,match='WITNESSED_INPUT:fit_class_prior'):
        x.validate_h4_stability_metadata(plan,policy,docs)


@pytest.mark.parametrize('mutation', ['state','feature','TEST','fits','NN','bool_count','producer','scope'])
def test_h4_stability_plan_rejects_authority_or_payload_expansion(monkeypatch,tmp_path,mutation):
    plan,_,_=stability_fixture(monkeypatch,tmp_path)
    if mutation in ('state','feature'):plan['inputs'][mutation]=ref('/frozen/'+mutation+'.npz')
    elif mutation=='TEST':plan['TEST_read_allowed']=True
    elif mutation=='fits':plan['model_fits']=1
    elif mutation=='NN':plan['NN_forwards']=1
    elif mutation=='bool_count':plan['decode_budget']['NPZ_archives']=True
    elif mutation=='producer':plan['execution']=dict(x.EXECUTION)
    else:plan['source_owners']['extra.py']='a'*64
    with pytest.raises(ValueError,match='H4_STABILITY_'):x.validate_plan(plan)


@pytest.mark.parametrize('mutation',['failed','source','parent','valid','clock','task','design'])
def test_h4_stability_metadata_fails_closed_on_lineage_and_cohort(monkeypatch,tmp_path,mutation):
    plan,docs,policy=stability_fixture(monkeypatch,tmp_path)
    if mutation=='failed':docs['linear_terminal']['status']='FAILED_CONSUMED'
    elif mutation=='source':docs['native_SOURCE_receipt']['independent_member_readback']=False
    elif mutation=='parent':plan['inputs']['native_plan']=ref('/wrong/plan.json')
    elif mutation=='valid':docs['native_result']['CONTROL_predictions']['array_headers']['h4_preference_prediction_valid']['sha256']='9'*64
    elif mutation=='clock':docs['linear_result']['FIT_prediction']['array_headers']['issue_ns']['sha256']='9'*64
    elif mutation=='task':docs['fit_class_prior']['task_contract_sha256']='9'*64
    else:plan['inputs']['design']=ref('/wrong/design.json')
    with pytest.raises(ValueError,match='PARENT_|H4_STABILITY_'):x.validate_h4_stability_metadata(plan,policy,docs)


def test_h4_stability_actual_inspector_rebuilds_same_canonical_plan_no_decode(monkeypatch,tmp_path):
    plan,docs,policy=stability_fixture(monkeypatch,tmp_path);binding=ref('/plan.json')
    read=x.base.read
    monkeypatch.setattr(x.base,'read',lambda value:plan if value==binding else policy if value['path']==str(x.base.POLICY) else read(value))
    monkeypatch.setattr(x.base,'ref',lambda path:binding if str(path)==binding['path'] else next(
        (v for v in plan['inputs'].values() if v['path']==str(path)),ref(path)))
    monkeypatch.setattr(x.base,'sha',lambda path:'f'*64)
    monkeypatch.setattr(x.base,'git',lambda *a:'work/gx1-current' if a[0]=='branch' else '' if a[0]=='diff' else 'e'*40)
    monkeypatch.setattr(x,'validate_gate',lambda *a,**k:None)
    monkeypatch.setattr(x,'payload_guard',lambda p:{'denied_attempts':0})
    assert x.inspect(Path(binding['path']),binding['sha256'],admitted=False)[0]==plan
    plan['payloads']['linear_fit']['headers_path']=['CONTROL_prediction','array_headers']
    with pytest.raises(ValueError,match='H4_STABILITY_CANONICAL_PLAN'):
        x.inspect(Path(binding['path']),binding['sha256'],admitted=False)


def test_h4_stability_audit_proof_requires_exact_limits_and_project_lock(monkeypatch):
    import gx1.contracts.gx1_capped_execution_v1 as cap
    proof={'memory_max':4*1024**3,'memory_high':4*1024**3,'swap':512*1024**2,'pids':64,
        'cpu_affinity':list(range(8)),'numerical_threads':1}
    monkeypatch.setattr(cap,'require_capped_cpu_audit_execution',lambda:proof)
    monkeypatch.setattr(cap,'require_capped_lock_ancestry',lambda:{'verified':True})
    assert x._h4_stability_execution_proof()['lock']=={'verified':True}
    proof['memory_max']*=3
    with pytest.raises(ValueError,match='EXACT_AUDIT_LIMITS'):x._h4_stability_execution_proof()


def test_h4_stability_run_selects_audit_and_preserves_inner_seal(monkeypatch,tmp_path):
    from gx1.audit import native_m5_price_path_readout_v1 as pure
    plan,binding=fake_run(monkeypatch,tmp_path);plan['kind']=x.H4_STABILITY_KIND
    monkeypatch.setattr(x,'_h4_stability_execution_proof',lambda:{'class':'audit','lock':'verified'})
    sealed=pure.evidence._seal({'scope':'synthetic preserved seal'})
    monkeypatch.setattr(x,'report',lambda *a:{'stability_report':sealed,'decode_counts':dict(x.H4_STABILITY_DECODE)})
    assert x.run(Path(binding['path']),binding['sha256'])['status']=='COMPLETE'
    result=json.loads((Path(plan['output_root'])/'RESULT.json').read_text())
    assert result['stability_report']==sealed and 'contract_sha256' not in result
    assert result['execution']=={'class':'audit','lock':'verified'}


def test_h4_stability_adapter_counts_and_sealed_report(monkeypatch,tmp_path):
    from gx1.audit import native_m5_price_path_readout_v1 as pure
    plan,docs,_=stability_fixture(monkeypatch,tmp_path)
    packets={k:{field:object() for field in (x.H4_STABILITY_TARGET_KEYS if k.endswith('_labels') else x.H4_STABILITY_PRED_KEYS)}
        for k in plan['payloads']}
    sealed=pure.evidence._seal({'method_protocol':pure.h4_stability_method_protocol(),'scope':'synthetic adapter'})
    def score(**kwargs):
        assert kwargs['targets_by_population']['FIT'] is packets['fit_labels']
        assert kwargs['predictions_by_model_population']['native']['CONTROL'] is packets['native_control']
        assert kwargs['fit_class_prior'] is docs['fit_class_prior']
        return sealed
    monkeypatch.setattr(pure,'h4_saved_stability_evidence',score)
    output=x.report(plan,docs,packets)
    assert output['stability_report'] is sealed and output['decode_counts']==x.H4_STABILITY_DECODE
    assert all(type(v)is int and v==0 for v in output['zero_work'].values())
    packets['fit_labels'].pop('preference_class')
    with pytest.raises(ValueError,match='ACTUAL_DECODE_COUNTS'):x.report(plan,docs,packets)


def test_h4_stability_bridge_preserves_all_legacy_bytes():
    bridge=x.h4_stability_source_bridge()
    assert bridge['legacy_bytes_identical'] is True and bridge['exact_opt_in_callsites']==4
    source=(x.base.REPO/x.SELF_PATH).read_text()
    for broken in (source.replace("'MODEL_RESULTS'","'MODIFIED_RESULTS'",1),
        source.replace('execution = _h4_stability_execution_proof() if header.get', 'execution = _h4_stability_execution_proof() if header.pop',1),
        source.replace('\n# END GX1 H4 SAVED STABILITY READOUT 20261205','\ndef unexpected_owner(): pass\n# END GX1 H4 SAVED STABILITY READOUT 20261205',1)):
        with pytest.raises(ValueError,match='H4_STABILITY_BRIDGE_'):x.h4_stability_source_bridge(broken)
