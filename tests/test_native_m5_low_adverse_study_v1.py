"""Synthetic orchestration gates; no actual payload, model, CUDA or job launch."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from gx1.audit import native_m5_low_adverse_study_v1 as worker


@pytest.fixture(autouse=True)
def _synthetic_firewall_state(monkeypatch):
    monkeypatch.setattr(worker, '_DIRECTION_FIREWALL', {'contract': {}, 'denied_attempts': 0, 'denied_operations': {}})


def _ref(name): return {'path': '/synthetic/' + name, 'sha256': hashlib.sha256(name.encode()).hexdigest()}


def _recipe():
    return {'train_batch_rows': 96, 'eval_batch_rows': 256, 'passes': 2,
        'checkpoint_every_optimizer_updates': 256, 'optimizer': {}, 'seed': 1}


@pytest.mark.parametrize('role,forwards,rows,updates,probes', [
    ('initial', 736, 70579, 0, 0), ('warm', 3, 211, 2, 6),
    ('cold', 1, 19, 1, 0), ('scientific', 2301, 353197, 1472, 0)])
def test_role_budgets_and_guard_runtime_union_are_exact(role, forwards, rows, updates, probes):
    limits = worker._limits(role, _recipe())
    assert limits['NN_forwards'] == limits['provider_packet_gathers'] == forwards
    assert limits['forward_rows'] == rows and limits['optimizer_updates'] == updates
    assert limits['loss_only_probe_rows'] == probes
    assert limits['native_target_arrays_decoded'] == (30 if role == 'scientific' else 15)
    assert limits['own_target_arrays_decoded'] == (10 if role == 'scientific' else 5)
    assert limits['feature_archive_decodes'] == 1
    assert limits['SCORE_rows'] == (70881 if role == 'scientific' else 0)
    assert limits['state_exact_window_joins'] == {'initial': 1, 'warm': 0, 'cold': 0, 'scientific': 3}[role]
    assert all(limits[k] == 0 for k in ['normalization_fits', 'target_statistics_fits', 'raw_feature_materializations', 'TEST_rows'])


def test_old_three_row_probe_budget_cannot_pass_metadata(monkeypatch):
    original = worker.execution_owner.required_limits
    monkeypatch.setattr(worker.execution_owner, 'required_limits', lambda role: {**original(role), 'loss_only_probe_rows': 3})
    with pytest.raises(RuntimeError, match='GUARD_RUNTIME_COUNTER_AGREEMENT'): worker._limits('warm', _recipe())


def test_DATA_allows_additive_source_commit_but_NN_function_cannot_change():
    old = {'existing.py': 'a'*64}; current = {**old, 'new_worker.py': 'b'*64}
    result = worker.source_compatibility(old, current, role='data')
    assert result['commit_equality_required'] is False and result['additional_child_source_paths'] == ['new_worker.py']
    with pytest.raises(RuntimeError, match='FRESH_SAME_FUNCTION_SOURCE'):
        worker.source_compatibility(old, current, role='initial')
    with pytest.raises(RuntimeError, match='PARENT_SOURCE_BYTES'):
        worker.source_compatibility(old, {'existing.py': 'c'*64}, role='data')


@pytest.mark.parametrize('role,roles', [('initial', {'data'}), ('warm', {'data', 'initial'}),
    ('cold', {'data', 'initial', 'warm'}), ('scientific', {'data', 'initial', 'warm', 'cold'})])
def test_exact_parent_roles_and_payload_output_inventory(role, roles):
    assert worker.required_parent_roles(role) == roles
    outputs = worker._outputs(role)
    assert len(outputs) == len(set(outputs)) and {'CLAIM.json','RESULT.json','TERMINAL.json'} <= set(outputs)
    if role == 'scientific':
        assert 'FINAL001472.pt' in outputs and 'SCORE_PREDICTIONS.npz' in outputs
        assert len([n for n in outputs if n.endswith('.pt')]) == 6
    if role == 'initial': assert 'INITIAL.pt' in outputs and 'FACTORY_REFERENCE.json' in outputs


def _gate_fixture(monkeypatch, role='initial', admitted=False):
    design_doc = {'scope_authorization': _ref('SCOPE.json')}; binding = _ref('PLAN.json'); qualified_ref = _ref('QUALIFIED.json')
    plan = {'role': role, 'stage': 'synthetic', 'source_owners': {'synthetic.py':'d'*64}, 'inputs': {'design': worker.DESIGN}}
    node = {'design': worker.DESIGN, 'design_addendum': worker.ADDENDUM,
        'scope_authorization': design_doc['scope_authorization'], 'source_data_preparation_authorized': True,
        'test_training_authorized_after_qualification': True, 'training_authorized': False,
        'TEST_authorized': False, 'candidate_count_maximum': 1,
        'jobs': {role: {'stage': plan['stage'], 'plan': binding, 'role': role, 'status': 'adapter_annotation'}},
        'source_qualification': {worker.SCHEMA: qualified_ref}}
    training = admitted and role != 'initial'
    gate = {'status': 'ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED', 'execution_authorized': admitted,
        'training_authorized': training, 'scientific_fit_authorized': admitted and role == 'scientific',
        'relaunch_authorized': False, 'TEST_authorized': False, 'plan': binding, 'max_invocations': 1,
        'claimed_invocations': 0, 'completed_invocations': 0, 'remaining_invocations': int(admitted),
        'source_qualification': qualified_ref}
    policy = {k: training if k in ('training_enabled','native_training_enabled') else False for k in worker.base.CLOSED_FLAGS}
    policy['current_work'] = {worker.WORK: {'next_M5_primary_protocol': node,
        'active_stage': plan['stage'], 'active_plan': binding, 'prepared_plan': None}}
    policy[plan['stage']] = gate
    qualified = {'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS', 'source_owner_scopes': {worker.SCHEMA: plan['source_owners']}}
    docs = {worker.DESIGN['path']:design_doc, qualified_ref['path']:qualified}
    if admitted:
        receipt_ref, manifest_ref = _ref('SOURCE_RECEIPT.json'), _ref('SOURCE_MANIFEST.json')
        members = [binding, qualified_ref, worker.DESIGN,
            {'path': str(worker.base.REPO/'synthetic.py'), 'sha256':'d'*64}]
        manifest = {'plan':binding, 'files':members}
        receipt = {'label':'SOURCE','plan':binding,'manifest_sha256':manifest_ref['sha256'],
            'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True,'members_verified':len(members)}
        docs.update({receipt_ref['path']:receipt,manifest_ref['path']:manifest})
        gate.update(SOURCE_backup_verified=True,SOURCE_backup={'receipt':receipt_ref,'manifest':manifest_ref})
    monkeypatch.setattr(worker.base,'read',lambda ref: copy.deepcopy(docs[ref['path']]))
    return policy, plan, binding, docs


@pytest.mark.parametrize('role', ['initial','warm','cold','scientific'])
@pytest.mark.parametrize('admitted', [False,True])
def test_gate_matches_root_adapter_annotations_and_exact_role_authority(monkeypatch,role,admitted):
    policy,plan,binding,_ = _gate_fixture(monkeypatch,role,admitted)
    worker.validate_gate(policy,plan,binding,admitted=admitted)
    assert policy['current_work'][worker.WORK]['next_M5_primary_protocol']['training_authorized'] is False


@pytest.mark.parametrize('field,value', [('claimed_invocations',1),('completed_invocations',1),
    ('remaining_invocations',0),('max_invocations',True),('relaunch_authorized',True),('TEST_authorized',True)])
def test_consumed_or_wrong_typed_one_use_gate_rejected(monkeypatch,field,value):
    policy,plan,binding,_ = _gate_fixture(monkeypatch,'initial',True)
    policy[plan['stage']][field] = value
    with pytest.raises(RuntimeError,match='ONE_USE_GATE'): worker.validate_gate(policy,plan,binding,admitted=True)


@pytest.mark.parametrize('failure', ['missing_SOURCE','false_readback','missing_member','wrong_scope','extra_global_authority'])
def test_physical_SOURCE_and_scope_are_required_before_native(monkeypatch,failure):
    policy,plan,binding,docs = _gate_fixture(monkeypatch,'warm',True)
    if failure=='missing_SOURCE': policy[plan['stage']]['SOURCE_backup_verified']=False
    elif failure=='false_readback': docs[_ref('SOURCE_RECEIPT.json')['path']]['independent_member_readback']=False
    elif failure=='missing_member':
        docs[_ref('SOURCE_MANIFEST.json')['path']]['files'].pop()
        docs[_ref('SOURCE_RECEIPT.json')['path']]['members_verified']-=1
    elif failure=='wrong_scope': policy['current_work'][worker.WORK]['next_M5_primary_protocol']['jobs']['warm']['plan']=_ref('WRONG.json')
    else: policy['full_val_allowed']=True
    with pytest.raises(RuntimeError): worker.validate_gate(policy,plan,binding,admitted=True)


def test_full_axis_proof_has_no_self_reference_and_DATA_refs_are_still_bound(monkeypatch):
    refs={key:_ref(key+'.json') for key in ['task_contract','FIT_target_certificate','SCORE_target_certificate',
        'FIT_statistics','full_axis_proof','exact_state_window_join']}
    refs.update(fit_arrays=_ref('FIT.npz'),score_arrays=_ref('SCORE.npz'),plan=_ref('DATA_PLAN.json'))
    fit={'rows':70579,'lower_ns':1609459200000000000,'upper_ns':1640995200000000000,
        'known_counts':[70311]*7,'unknown_counts':[268]*7,'issue_ns_sha256':'1'*64,'source_rows_sha256':'2'*64}
    score={'rows':70881,'lower_ns':1640995200000000000,'upper_ns':1672531200000000000,
        'known_counts':[70614]*7,'unknown_counts':[267]*7,'issue_ns_sha256':'3'*64,'source_rows_sha256':'4'*64}
    norm={'contract_sha256':'norm','fit_population':{'issue_rows':70579,'cutoff_ns':1640995200000000000}}
    binding={'contract_sha256':'binding','input_normalization_sha256':'norm'}
    fold={'normalization':_ref('NORM.json'),'input_binding_ref':_ref('BINDING.json'),
        'source_snapshot':_ref('SNAPSHOT.json'),'input_binding':binding}
    for pop,axis in [('fit',fit),('score',score)]: fold[pop]={**axis,'arrays':_ref(pop+'_native.npz'),'certificate':_ref(pop+'_native.json')}
    task={'rows':70579,'batch_rows':96,'fit_cutoff_ns':1640995200000000000,'design_ref':worker.DESIGN}
    stats={'prefit_batch_support':{'known_counts_by_batch':[[96]*7]}}
    proof={k:v for k,v in refs.items() if k!='full_axis_proof'}
    proof.update(populations={'fit':fit,'score':score},original_inputs_unchanged=True,all_issue_axis_preserved=True,
        input_normalization_refit=False,SCORE_statistics=False,target_statistics_fits=1)
    assert 'full_axis_proof' not in proof
    docs={refs['task_contract']['path']:task,refs['FIT_target_certificate']['path']:fit,
        refs['SCORE_target_certificate']['path']:score,refs['FIT_statistics']['path']:stats,
        refs['full_axis_proof']['path']:proof,refs['exact_state_window_join']['path']:{'plan':refs['plan'],
            'training_filter':False,'state_targets_changed':False},fold['normalization']['path']:norm,
        fold['input_binding_ref']['path']:binding,fold['source_snapshot']['path']:{'archive':_ref('FEATURE.npz')}}
    docs[_ref('FOLD.json')['path']]=fold
    for pop in ['fit','score']:docs[fold[pop]['certificate']['path']]={}
    monkeypatch.setattr(worker.base,'read',lambda ref:copy.deepcopy(docs[ref['path']]))
    monkeypatch.setattr(worker.data,'metadata',lambda ref:{'manifest_value':fold,'normalization':norm})
    monkeypatch.setattr(worker.targets,'require_model_data',lambda *args:(task,fit,stats))
    monkeypatch.setattr(worker.targets,'_require_certificate',lambda *args:None)
    monkeypatch.setattr(worker.means,'contract',lambda **kw:{'contract_sha256':'contract'})
    design={'FIT':{**fit,'expected_known_counts':fit['known_counts']},'SCORE':{**score,'expected_known_counts':score['known_counts']},'backbone_architecture':{}}
    members={(v['path'],v['sha256']) for k,v in refs.items() if k!='plan'}
    inputs,metadata=worker._data_facts(refs,{'inputs':{'fold_manifest':_ref('FOLD.json')}},members,design)
    assert inputs['full_axis_proof']==refs['full_axis_proof'] and metadata['first_contact_all7known_lower_bound']==96
    docs[refs['full_axis_proof']['path']]['FIT_statistics']=_ref('WRONG.json')
    with pytest.raises(RuntimeError,match='DATA_AXIS_PROOF'):
        worker._data_facts(refs,{'inputs':{'fold_manifest':_ref('FOLD.json')}},members,design)


def _bound(tmp_path):
    plan={'role':'initial','output_root':str(tmp_path/'out'),'limits':{'synthetic':0},'execution':{'internal_seconds':10},
        'source_owners':{},'inputs':{},'payload_keys':[],'payload_stat':{},'output_names':['CLAIM.json','RESULT.json','TERMINAL.json']}
    return {'plan_value':plan,'plan':_ref('PLAN.json'),'policy':_ref('POLICY.json'),
        'payload_guard':{'denied_attempts':0},'preflight':False,'output_root':plan['output_root']}


def test_preflight_and_failed_power_never_claim_decode_or_enter_runtime(monkeypatch,tmp_path):
    bound=_bound(tmp_path); events=[]
    monkeypatch.setattr(worker,'inspect',lambda *a,**kw:(events.append('inspect') or bound))
    monkeypatch.setattr(worker.runtime_owner,'run_role',lambda *a,**kw:pytest.fail('runtime before guard'))
    monkeypatch.setattr(worker.base,'publish_json',lambda *a,**kw:pytest.fail('unexpected claim'))
    def fail(*a,**kw):events.append('guard');raise RuntimeError('signed power failed')
    monkeypatch.setattr(worker.execution_owner,'require_execution',fail)
    with pytest.raises(RuntimeError,match='signed power'):worker.run('/synthetic/PLAN.json','a'*64)
    assert events==['inspect','guard'] and not Path(bound['output_root']).exists()
    monkeypatch.setattr(worker.execution_owner,'require_execution',lambda *a,**kw:{'actual_start_verified_before_NN':True})
    result=worker.run('/synthetic/PLAN.json','a'*64,preflight=True)
    assert result['status']=='PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL' and not Path(bound['output_root']).exists()


def test_verified_actual_start_precedes_runtime_and_exact_success_bookends(monkeypatch,tmp_path):
    bound=_bound(tmp_path);events=[]
    monkeypatch.setattr(worker,'inspect',lambda *a,**kw:(events.append('inspect') or bound))
    monkeypatch.setattr(worker.execution_owner,'require_execution',lambda *a,**kw:(events.append('verified_actual_start') or {'actual_start_verified_before_NN':True}))
    def publish(root,name,value):
        events.append(name);path=Path(root)/name;path.write_text(json.dumps(value));return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    monkeypatch.setattr(worker.base,'publish_json',publish)
    monkeypatch.setattr(worker.base,'ref',lambda path:bound['policy'])
    def run(*a,**kw):events.append('runtime');assert events[:3]==['inspect','verified_actual_start','CLAIM.json'];return {'complete':True,'counts':kw['counts']}
    monkeypatch.setattr(worker.runtime_owner,'run_role',run)
    terminal=worker.run('/synthetic/PLAN.json','a'*64)
    assert terminal['status']=='COMPLETE' and events==['inspect','verified_actual_start','CLAIM.json','runtime','RESULT.json','TERMINAL.json']


def test_metadata_scope_blocks_provider_NPZ_model_and_runtime_entry():
    import torch
    with worker.metadata_only():
        for call in [lambda:np.load('/synthetic/NEVER.npz'),lambda:worker.data.load_context({}),
            lambda:worker.means.build_model(),lambda:worker.runtime_owner.run_role(None,None,None)]:
            with pytest.raises(RuntimeError):call()
        assert not torch.cuda.is_initialized()


def test_CLI_firewall_installs_before_feature_numpy_or_model_imports(monkeypatch):
    from gx1.contracts import native_m5_direction_io_firewall_v1 as firewall
    source=Path(worker.__file__).read_text();prefix=source[:source.index('import argparse')]
    events=[];state={'contract':{},'denied_attempts':0,'denied_operations':{}}
    monkeypatch.setattr(firewall,'install_native_m5_direction_io_firewall',lambda:(events.append('installed') or state))
    namespace={'__name__':'__main__'}
    exec(compile(prefix,worker.__file__,'exec'),namespace)
    assert events==['installed'] and namespace['_DIRECTION_FIREWALL'] is state
    assert 'import numpy' not in prefix and 'from gx1.models' not in prefix


def test_unprotected_imported_run_is_rejected_before_inspection(monkeypatch):
    monkeypatch.setattr(worker,'_DIRECTION_FIREWALL',None)
    monkeypatch.setattr(worker,'inspect',lambda *a,**kw:pytest.fail('unprotected metadata run'))
    with pytest.raises(RuntimeError,match='NATIVE_DIRECTION_FIREWALL_REQUIRED'):
        worker.run('/synthetic/PLAN.json','a'*64)


def test_runtime_failure_preserves_claim_and_writes_consumed_terminal(monkeypatch,tmp_path):
    bound=_bound(tmp_path)
    monkeypatch.setattr(worker,'inspect',lambda *a,**kw:bound)
    monkeypatch.setattr(worker.execution_owner,'require_execution',lambda *a,**kw:{'actual_start_verified_before_NN':True})
    written={}
    def publish(root,name,value):
        written[name]=value;path=Path(root)/name;path.write_text(json.dumps(value));return _ref(name)
    monkeypatch.setattr(worker.base,'publish_json',publish)
    def fail(*a,**kw):raise RuntimeError('measured synthetic failure')
    monkeypatch.setattr(worker.runtime_owner,'run_role',fail)
    with pytest.raises(RuntimeError,match='measured synthetic failure'):
        worker.run('/synthetic/PLAN.json','a'*64)
    assert set(written)=={'CLAIM.json','TERMINAL.json'}
    assert written['TERMINAL.json']['status']=='FAILED_CONSUMED'
    assert written['TERMINAL.json']['direction_io_firewall']['denied_attempts']==0


def _inspect_fixture(monkeypatch,tmp_path):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    name='M5_LOW_ADVERSE_INITIAL_20261205_999';binding={'path':str(tmp_path/(name+'_PLAN.json')),'sha256':'a'*64}
    parent_refs={k:_ref(k+'.json') for k in worker.PARENT_KEYS}
    plan={'schema_version':worker.SCHEMA,'kind':worker.MODEL_FUNCTION,'model_function':worker.MODEL_FUNCTION,
        'profile':worker.PROFILE,'role':'initial','name':name,'stage':name.lower(),
        'output_root':str(tmp_path/name),'source_commit':'commit','source_owners':{worker.SELF:'b'*64},
        'metadata':{'runtime':{'library_versions':{},'gpu':{},'observed_utc':'synthetic'}},'recipe':{'fixed':True},
        'parents':{'data':{k:'parent_data_'+k for k in worker.ancestry.PARENT_KEYS}},
        'inputs':{'design':worker.DESIGN,**{'parent_data_'+k:v for k,v in parent_refs.items()}}}
    canonical=copy.deepcopy(plan);pref=_ref('POLICY.json');captured={}
    monkeypatch.setattr(worker,'EVIDENCE',tmp_path)
    monkeypatch.setattr(worker.base,'REPO',Path.cwd().resolve())
    monkeypatch.setattr(worker.base,'git',lambda *args:'work/gx1-current' if args==('branch','--show-current')else 'commit'if args==('rev-parse','HEAD')else '')
    monkeypatch.setattr(worker.base,'read',lambda ref:copy.deepcopy(plan)if ref==binding else {})
    monkeypatch.setattr(worker.base,'ref',lambda path:pref)
    monkeypatch.setattr(worker.base,'sha',lambda path:'b'*64)
    monkeypatch.setattr(worker,'validate_gate',lambda *args,**kw:None)
    def build(**kwargs):captured.update(kwargs);return copy.deepcopy(canonical)
    monkeypatch.setattr(worker,'build_plan',build)
    monkeypatch.setattr(worker,'payload_guard',lambda p:{'denied_attempts':0,'allowed_array_paths':[]})
    monkeypatch.setattr(core,'collect_future_cuda_runtime_metadata',lambda:canonical['metadata']['runtime'])
    monkeypatch.setattr(core,'future_cuda_runtime_matches',lambda expected,actual:None)
    return plan,canonical,binding,parent_refs,captured


def test_inspect_rebuilds_exact_plan_with_SOURCE_parent_refs_under_array_deny(monkeypatch,tmp_path):
    plan,canonical,binding,parents,captured=_inspect_fixture(monkeypatch,tmp_path)
    bound=worker.inspect(binding['path'],binding['sha256'],admitted=False)
    assert bound['plan_value']==canonical and captured['parents']=={'data':parents}
    assert captured['runtime']==plan['metadata']['runtime'] and bound['preflight']is True


def test_inspect_rejects_tampered_canonical_metadata_before_guard_or_runtime(monkeypatch,tmp_path):
    plan,_,binding,_,_=_inspect_fixture(monkeypatch,tmp_path);plan['recipe']={'changed':True}
    with pytest.raises(RuntimeError,match='CANONICAL_METADATA_NO_CUDA'):
        worker.inspect(binding['path'],binding['sha256'],admitted=False)


def test_inspect_rejects_changed_current_source_bytes(monkeypatch,tmp_path):
    _,_,binding,_,_=_inspect_fixture(monkeypatch,tmp_path)
    monkeypatch.setattr(worker.base,'sha',lambda path:'c'*64)
    with pytest.raises(RuntimeError,match='FROZEN_SOURCE'):
        worker.inspect(binding['path'],binding['sha256'],admitted=False)


@pytest.mark.parametrize('role,tag', [('initial','INITIAL'),('warm','WARM'),('cold','COLD'),('scientific','SCI')])
def test_ablation_binds_only_fresh_exact_role_names(role, tag):
    name = worker.execution_owner.ABLATION_NAMES[role]
    assert worker._loss_variant(worker.ABLATION_DESIGN,name,role) == worker.means.LOSS_VARIANT_NO_DIRECT_LOWER
    assert worker._loss_variant(worker.DESIGN,name,role) is None
    for bad in (name.replace('20261206','20261205'),name.rsplit('_',1)[0]+'_003'):
        with pytest.raises(RuntimeError,match='EXACT_ABLATION_ROLE_NAME'):
            worker._loss_variant(worker.ABLATION_DESIGN,bad,role)


@pytest.mark.parametrize('field,value', [('training_authorized',True),('TEST_authorized',True),
    ('source_preparation_authorized',False),('max_new_scientific_fits_if_control_match_verified',2),
    ('design',_ref('wrong_design')),('scope_authorization',_ref('wrong_scope'))])
def test_ablation_source_scope_does_not_inherit_old_candidate_budget(field,value):
    spec={'schema_version':'gx1_M5_matched_lower_supervision_ablation_design_v1',
        'scope_authorization':worker.ABLATION_SCOPE}
    node={'design':worker.ABLATION_DESIGN,'scope_authorization':worker.ABLATION_SCOPE,
        'source_preparation_authorized':True,'training_authorized':False,'TEST_authorized':False,
        'max_new_scientific_fits_if_control_match_verified':1}
    policy={'current_work':{worker.WORK:{'next_M5_matched_loss_ablation_design':node}}}
    assert worker._scope(policy,spec) is node
    node[field]=value
    with pytest.raises(RuntimeError,match='OWN_ABLATION_SCOPE'):
        worker._scope(policy,spec)


def test_real_ablation_data_bridge_retains_237_data_owners_and_distinct_cap_boundary():
    parent=worker.base.read(worker.ABLATION_OWNER_PARENT)
    owners={name:worker.base.sha(worker.base.REPO/name) for name in set(parent['source_owners'])|worker.ABLATION_NEW_OWNERS}
    policy=json.loads(worker.base.POLICY.read_text())
    job=policy['current_work'][worker.WORK]['next_M5_primary_protocol']['jobs']['data']
    data_plan=worker.base.read(job['plan'])
    with worker.metadata_only():
        proof=worker.source_compatibility(data_plan['source_owners'],owners,role='data',
            loss_variant=worker.means.LOSS_VARIANT_NO_DIRECT_LOWER)
    assert proof['unchanged_data_sources']==237
    shell=(worker.base.REPO/'scripts/gx1_capped_run.sh').read_text()
    historical=worker.execution_owner._ablation_source_before(shell)
    legacy=worker.execution_owner.source_projection(shell,loss_variant=worker.means.LOSS_VARIANT_NO_DIRECT_LOWER)
    assert hashlib.sha256(historical.encode()).hexdigest()==data_plan['source_owners']['scripts/gx1_capped_run.sh']
    assert historical!=legacy
    mutated=dict(owners);key=next(k for k in data_plan['source_owners'] if k not in proof['exact_metadata_extension_owners']);mutated[key]='0'*64
    with pytest.raises(RuntimeError,match='UNCHANGED237_DATA_NUMERICAL_SOURCES'):
        worker.source_compatibility(data_plan['source_owners'],mutated,role='data',loss_variant=worker.means.LOSS_VARIANT_NO_DIRECT_LOWER)


def test_real_ablation_initial_builder_is_metadata_only_and_uses_original_factory(monkeypatch):
    import torch
    from gx1.audit.qualify_native_m5_full_gc_direction_v1 import collect_future_cuda_runtime_metadata
    parent=worker.base.read(worker.ABLATION_OWNER_PARENT)
    owners={name:worker.base.sha(worker.base.REPO/name) for name in set(parent['source_owners'])|worker.ABLATION_NEW_OWNERS}
    def blocked(*args,**kwargs):
        raise AssertionError('actual native payload/model/CUDA is forbidden')
    with monkeypatch.context() as m:
        for obj,key in [(np,'load'),(torch,'load'),(torch.nn.Module,'__init__'),(torch.cuda,'_lazy_init')]:
            m.setattr(obj,key,blocked)
        plan=worker.build_plan(name=worker.execution_owner.ABLATION_NAMES['initial'],role='initial',
            source_owners=owners,runtime=collect_future_cuda_runtime_metadata(),design=worker.ABLATION_DESIGN)
    spec=plan['metadata']['model_contract']
    assert spec['loss_variant']==worker.means.LOSS_VARIANT_NO_DIRECT_LOWER
    assert plan['metadata']['matched_control_factory']['model_contract_sha256']!=spec['contract_sha256']
    assert plan['limits']['NN_forwards']==736 and plan['limits']['optimizer_updates']==0
    assert len(plan['source_owners'])==273
    assert plan['inputs']['design']==worker.ABLATION_DESIGN
    assert not Path(plan['output_root']).exists()
