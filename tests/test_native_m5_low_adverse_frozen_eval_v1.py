"""Protocol-only fixtures: no real archive, checkpoint, model or forward."""
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gx1.audit import native_m5_low_adverse_frozen_eval_v1 as w


def _binding():
    return {'path':str(w.EVIDENCE/(w.NAMES['data']+'_PLAN.json')),'sha256':'a'*64}


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.setattr(w,'metadata_only',lambda: __import__('contextlib').nullcontext())
    monkeypatch.setattr(w.base,'git',lambda *a:'f'*40)
    monkeypatch.setattr(w.base.POLICY.__class__,'read_text',lambda *a,**k:'{}')
    monkeypatch.setattr(w,'_facts',lambda policy,sources,role: ({'design':w.DESIGN}, {}, {'architecture':{},'recipe':{'eval_batch_rows':256}}))
    monkeypatch.setattr(w.old,'payload_stat',lambda ref:{'size':0})
    # Deliberately use non-files; build_plan must only stat declared payload refs.
    def facts(policy,sources,role):
        keys=['path_arrays','native_arrays'] if role=='data' else ['feature_archive','native_arrays','eval_arrays','checkpoint']
        return ({'design':w.DESIGN,**{k:{'path':'/fixture/'+k+'.npz','sha256':'a'*64} for k in keys}},
            {'checkpoint_trajectory':{'runtime_compatibility':{}}}, {'architecture':{},'recipe':{'eval_batch_rows':256}})
    monkeypatch.setattr(w,'_facts',facts)
    monkeypatch.setattr(w.core,'future_cuda_require_runtime',lambda r:None)
    monkeypatch.setattr(w.train,'runtime_compatible',lambda *a,**k:True)
    return lambda role='data',**kw:w.build_plan(name=kw.pop('name',w.NAMES[role]),role=role,
        source_owners={'fixture.py':'b'*64},design=kw.pop('design',w.DESIGN),**kw)


@pytest.mark.parametrize('role',['data','inference'])
def test_frozen_build_exact_role_profile_budget(builder,role):
    p=builder(role,**({'runtime':{'fresh':True}} if role=='inference' else {}))
    assert p['profile']==w.contract.profile(role)
    assert p['execution']==w.contract.execution_profile(role)
    assert p['limits']==w.limits(role)
    assert p['source_commit']=='f'*40
    assert p['training_authorized'] is p['scientific_fit_authorized'] is False
    assert p['physical_io']['total_payload_opens']==(12 if role=='data' else 19)
    assert sum(p['physical_io']['per_path_open_counts'].values())==p['physical_io']['total_payload_opens']
    assert set(p['output_names'])==set(w.OUTPUTS[role])


@pytest.mark.parametrize('change',[{'name':'M5_FROZEN_2023_DATA_20261206_002'}, {'design':{'path':'/bad.json','sha256':'0'*64}}])
def test_frozen_build_rejects_unlocked_name_design(builder,change):
    with pytest.raises(RuntimeError,match='EXACT_ROLE_NAME_DESIGN'):builder(**change)


def test_frozen_build_runtime_roles(builder):
    with pytest.raises(RuntimeError,match='FRESH_RUNTIME_REQUIRED'):builder('inference')
    with pytest.raises(RuntimeError,match='CPU_NO_CUDA_RUNTIME'):builder('data',runtime={})
    with pytest.raises(RuntimeError,match='EXACT_ROLE_NAME_DESIGN'):
        w.build_plan(name='anything',role='scientific',source_owners={},design=w.DESIGN)


@pytest.mark.parametrize('role',['data','inference'])
def test_frozen_limits_zero_fit_and_exact_semantics(role):
    limits=w.limits(role)
    assert all(limits[k]==0 for k in (*w.ZERO_WORK,*w.contract.ZERO_WORK))
    assert all(limits[k]==v for k,v in w.contract.required_limits(role).items())
    assert limits['NN_forwards']==(0 if role=='data' else 277)
    assert limits['model_constructions']==(0 if role=='data' else 1)
    assert limits['source_arrays_decoded']==(14 if role=='data' else 47)
    assert 276*256+28==70684


@pytest.fixture
def gated(monkeypatch):
    binding=_binding();p={'stage':'fixture_stage','role':'data','source_owners':{'x':'a'*64}}
    qref={'path':'/q.json','sha256':'b'*64}
    gate={'status':'PREPARED_NOT_ADMITTED','execution_authorized':False,'training_authorized':False,
        'scientific_fit_authorized':False,'relaunch_authorized':False,'TEST_authorized':False,'plan':binding,'max_invocations':1,
        'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':0,'source_qualification':qref}
    node={'jobs':{'data':{'stage':p['stage'],'plan':binding}},'source_qualification':{w.SCHEMA:qref}}
    policy={**dict.fromkeys(w.base.CLOSED_FLAGS,False),p['stage']:gate}
    monkeypatch.setattr(w,'_scope',lambda policy:node)
    monkeypatch.setattr(w,'_read',lambda ref:{'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_owner_scopes':{w.SCHEMA:p['source_owners']}})
    return policy,p,binding,gate,node


def test_frozen_prepared_gate_pass(gated):
    policy,p,b,_,_=gated;w.validate_gate(policy,p,b,admitted=False)


@pytest.mark.parametrize('flag',w.base.CLOSED_FLAGS)
def test_frozen_global_training_flags_closed(gated,flag):
    policy,p,b,_,_=gated;policy[flag]=True
    with pytest.raises(RuntimeError,match='GLOBAL_FLAGS'):w.validate_gate(policy,p,b,admitted=False)


@pytest.mark.parametrize('key,value',[('claimed_invocations',1),('completed_invocations',1),('remaining_invocations',1),('max_invocations',True),('training_authorized',True)])
def test_frozen_consumed_or_relaxed_gate_denied(gated,key,value):
    policy,p,b,g,_=gated;g[key]=value
    with pytest.raises(RuntimeError,match='ONE_USE_GATE'):w.validate_gate(policy,p,b,admitted=False)


def test_frozen_requires_matching_own_scope_job(gated):
    policy,p,b,g,n=gated;n['jobs']['data']['plan']={'path':'/other.json','sha256':'c'*64}
    with pytest.raises(RuntimeError,match='OWN_JOB'):w.validate_gate(policy,p,b,admitted=False)


def test_frozen_payload_guard_exact_path_counting(monkeypatch,tmp_path):
    hooks=[];monkeypatch.setattr(w.sys,'addaudithook',hooks.append)
    p={'payload_keys':['x'],'inputs':{'x':{'path':'/allowed.npz'}},'output_root':str(tmp_path),
        'output_names':['EVAL2023.npz','RESULT.json']}
    state=w.payload_guard(p);hook=hooks[0]
    hook('open',('/allowed.npz','r',0));hook('open',(str(tmp_path/'EVAL2023.npz'),'w',0))
    assert sum(state['physical_payload_opens'].values())==2
    with pytest.raises(PermissionError,match='UNBOUND_PAYLOAD'):hook('open',('/sealed/TEST.pt','r',0))
    assert state['denied_attempts']==1
    hook('open',('/code/module.py','r',0));assert sum(state['physical_payload_opens'].values())==2


def test_frozen_source_compatibility_only_launcher_projection(monkeypatch):
    parent={**{f'old/{i}.py':'a'*64 for i in range(251)},'scripts/gx1_capped_run.sh':'b'*64}
    current={**parent,**{k:'c'*64 for k in w.NEW_SOURCES}}
    assert w.source_compatibility(parent,current)['unchanged_nonlauncher_sources']==251
    current['old/0.py']='d'*64
    with pytest.raises(RuntimeError,match='ORIGINAL251_BYTES'):w.source_compatibility(parent,current)


def test_frozen_source_rejects_missing_or_extra_owners():
    parent={f'old/{i}.py':'a'*64 for i in range(252)}
    with pytest.raises(RuntimeError,match='ORIGINAL252_PLUS_INTRODUCED'):w.source_compatibility(parent,parent)


def test_frozen_metadata_denies_array_and_checkpoint_load():
    import torch
    with w.metadata_only():
        with pytest.raises(RuntimeError):np.load('/never-read.npz')
        with pytest.raises(RuntimeError):torch.load('/never-read.pt',weights_only=True)
        with pytest.raises(RuntimeError):w.runtime_owner.run_role(None,None,None)
        with pytest.raises(RuntimeError):w.data_owner.data.load_context(None)


def test_frozen_data_scope_denies_model_cuda_optimizer():
    import torch
    with w.no_training(data_only=True):
        with pytest.raises(RuntimeError,match='TRAINING_OR_DATA_MODEL_FORBIDDEN'):torch.nn.Module()
        with pytest.raises(RuntimeError,match='TRAINING_OR_DATA_MODEL_FORBIDDEN'):torch.load('/none.pt')
        with pytest.raises(RuntimeError,match='TRAINING_OR_DATA_MODEL_FORBIDDEN'):torch.optim.Optimizer([], {})
        with pytest.raises(RuntimeError,match='TRAINING_OR_DATA_MODEL_FORBIDDEN'):torch.cuda._lazy_init()


def test_frozen_checkpoint_rejects_before_copy(monkeypatch):
    calls=[]
    model=SimpleNamespace(load_state_dict=lambda *a,**k:calls.append('copy'))
    plan={'metadata':{'checkpoint_trajectory':{},'checkpoint_proof':{}},'inputs':{}}
    with pytest.raises(RuntimeError,match='FULL10_AUTHENTIC_BEFORE_MODEL_COPY'):w.restore_frozen(model,{},plan,{})
    assert calls==[]


def test_frozen_input_qualification_precedes_model_and_checkpoint():
    import ast,inspect
    tree=ast.parse(inspect.getsource(w.frozen_inference))
    calls=[(n.lineno,ast.unparse(n.func)) for n in ast.walk(tree) if isinstance(n,ast.Call)]
    def at(name):return min(line for line,called in calls if called==name)
    assert at('qualify_context')<at('base.publish_json')<at('means.build_model')<at('torch.load')<at('restore_frozen')<at('runtime_owner._readout')
    assert '_setup' not in inspect.getsource(w.frozen_inference)
    assert 'run_role' not in inspect.getsource(w.frozen_inference)


def test_frozen_actual_guards_precede_claim_and_payload():
    import inspect
    s=inspect.getsource(w.run)
    assert s.index('inspect(')<s.index('contract.require_execution(')<s.index('require_guarded_cuda_trainer_execution(')<s.index("'CLAIM.json'")<s.index('frozen_inference(')
    assert 'require_capped_cpu_audit_execution()' in s
    assert "power['target_power_limit_w']==200" in s
    assert "'EXACT_PHYSICAL_IO'" in s


def test_frozen_payload_input_write_denied(monkeypatch):
    hooks=[];monkeypatch.setattr(w.sys,'addaudithook',hooks.append)
    p={'payload_keys':['x'],'inputs':{'x':{'path':'/frozen.pt'}},'output_root':'/out','output_names':[]}
    state=w.payload_guard(p)
    with pytest.raises(PermissionError,match='INPUT_WRITE_FORBIDDEN'):hooks[0]('open',('/frozen.pt','wb',w.os.O_WRONLY))
    assert state['denied_attempts']==1 and not state['physical_payload_opens']


@pytest.mark.parametrize('tampered',[False,True])
def test_frozen_full10_authentication_strict_model_only(monkeypatch,tampered):
    import torch
    class PlainState:
        def __init__(self):self.values={'weight':torch.tensor([1.],dtype=torch.float32)};self.copied=False
        def state_dict(self):return self.values
        def trainable_named_parameters(self):return []
        def named_buffers(self):return []
        def load_state_dict(self,state,strict):
            assert strict is True
            self.values={k:v.clone() for k,v in state.items()};self.copied=True
    model=PlainState();trajectory={'schedule':{},'runtime_compatibility':{}};position={'cursor':1472};binding={'path':'/original.json','sha256':'b'*64}
    checkpoint={'schema_version':'gx1_native_future_state_training_checkpoint_v1','trajectory':trajectory,
        'producer':{'original_plan':binding},'position':position,'model_state':{'weight':torch.tensor([2.])},
        'optimizer_state':{'opaque':'never restored'},'scheduler_state':None,'rng_state':{'opaque':'never restored'},
        'training':True,'optimizer_parameter_names':[],'steps':[{}]*1472,'scores':[]}
    proof=w.train.checkpoint_proof(checkpoint)
    plan={'metadata':{'checkpoint_trajectory':trajectory,'checkpoint_proof':proof,'checkpoint_outside':{}},
        'inputs':{'parent_scientific_plan':binding,'checkpoint':{'path':'/frozen.pt','sha256':'c'*64}}}
    monkeypatch.setattr(w.train,'position',lambda *a:position)
    monkeypatch.setattr(w.train,'runtime_compatible',lambda *a:True)
    monkeypatch.setattr(w.core,'training_rng',lambda:{'fixture_process_rng':1})
    monkeypatch.setattr(w.old,'_qualification_outside',lambda model:{})
    if tampered:
        checkpoint['scores'].append({'tampered':True})
        with pytest.raises(RuntimeError,match='FULL10_AUTHENTIC_BEFORE_MODEL_COPY'):w.restore_frozen(model,checkpoint,plan,{})
        assert not model.copied
    else:
        report=w.restore_frozen(model,checkpoint,plan,{})
        assert model.copied and torch.equal(model.values['weight'],torch.tensor([2.]))
        assert report['all10_authenticated_before_copy'] and report['all10_preserved_after_copy']
        assert report['optimizer_constructed_or_restored'] is False


def test_frozen_failed_consumed_after_claim_without_payload(monkeypatch,tmp_path):
    from gx1.contracts import gx1_capped_execution_v1 as guards
    p={'role':'data','output_root':str(tmp_path/'new'),'execution':{'internal_seconds':900},'limits':{}}
    b={'plan_value':p,'plan':{'path':'/fixture.json','sha256':'a'*64},'policy':{'path':'/policy.json','sha256':'b'*64},'payload_guard':{}}
    published=[]
    monkeypatch.setattr(w,'_DIRECTION_FIREWALL',{'denied_attempts':0})
    monkeypatch.setattr(w,'inspect',lambda *a,**k:b)
    monkeypatch.setattr(w.contract,'require_execution',lambda *a,**k:{'metadata_verified':True})
    monkeypatch.setattr(guards,'require_capped_cpu_audit_execution',lambda:{'fixture_guard':True})
    def publish(root,name,value):published.append((name,value));return {'path':str(root/name),'sha256':'c'*64}
    monkeypatch.setattr(w.base,'publish_json',publish)
    def failed(*args):raise RuntimeError('FIXTURE_PREPAYLOAD_QUALIFICATION_FAILURE')
    monkeypatch.setattr(w,'materialize',failed)
    with pytest.raises(RuntimeError,match='FIXTURE_PREPAYLOAD'):w.run('/fixture.json','a'*64)
    assert [name for name,_ in published]==['CLAIM.json','TERMINAL.json']
    assert published[-1][1]['status']=='FAILED_CONSUMED'


def test_frozen_preflight_does_not_claim_or_decode(monkeypatch):
    from gx1.contracts import gx1_capped_execution_v1 as guards
    p={'role':'data'};binding={'path':'/fixture.json','sha256':'a'*64}
    b={'plan_value':p,'plan':binding,'policy':{},'payload_guard':{}}
    monkeypatch.setattr(w,'_DIRECTION_FIREWALL',{'denied_attempts':0})
    monkeypatch.setattr(w,'inspect',lambda *a,**k:b)
    monkeypatch.setattr(w.contract,'require_execution',lambda *a,**k:{'metadata_verified':True})
    monkeypatch.setattr(guards,'require_capped_cpu_audit_execution',lambda:{'fixture_guard':True})
    monkeypatch.setattr(w.base,'publish_json',lambda *a,**k:pytest.fail('claim forbidden'))
    monkeypatch.setattr(w,'materialize',lambda *a,**k:pytest.fail('decode forbidden'))
    assert w.run('/fixture.json','a'*64,preflight=True)['status']=='PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL'


def test_frozen_events_uses_its_completed_materialization_schema():
    p={'schema_version':'gx1_native_m5_price_path_events_plan_v1','kind':'events'}
    r={'schema_version':'gx1_native_m5_price_path_dataset_v1','folds':{'F1':{},'F2':{}},'research_points_all_complete':False}
    assert w._parent_result_complete(p,r,'events')
    assert not w._parent_result_complete(p,r,'data')
    r['folds'].pop('F2');assert not w._parent_result_complete(p,r,'events')


def test_frozen_native_parent_requires_own_complete_counts():
    assert w._parent_result_complete({'limits':{'x':1}},{'complete':True,'counts':{'x':1}},'data')
    assert not w._parent_result_complete({'limits':{'x':1}},{'complete':True,'counts':{'x':2}},'data')
    assert not w._parent_result_complete({'limits':{'x':1}},{'complete':False,'counts':{'x':1}},'data')


@pytest.mark.parametrize('name,sha_reads,expected',[('EVAL2023_TARGETS.npz',2,4),('EVAL2023.npz',1,3)])
def test_frozen_guard_counts_actual_immutable_publisher_in_subprocess(tmp_path,name,sha_reads,expected):
    """Exercise the real staging publisher with synthetic bytes, no archive decode."""
    import json,subprocess,sys
    code=r'''
import json,sys
from pathlib import Path
from gx1.audit import native_m5_low_adverse_frozen_eval_v1 as w
from gx1.contracts.immutable_event_authority_v1 import _publish_bytes
root=Path(sys.argv[1]);name=sys.argv[2];sha_reads=int(sys.argv[3])
plan={'payload_keys':[],'inputs':{},'output_root':str(root),'output_names':[name]}
guard=w.payload_guard(plan);path=root/name
_publish_bytes(path,b'synthetic immutable IO fixture; no market payload')
for _ in range(sha_reads):w.base.ref(path)
assert path.read_bytes()==b'synthetic immutable IO fixture; no market payload'
assert not any('.staging.' in p.name for p in root.iterdir())
print(json.dumps(guard))
'''
    r=subprocess.run([sys.executable,'-c',code,str(tmp_path),name,str(sha_reads)],cwd=w.base.REPO,
        capture_output=True,text=True,timeout=30)
    assert r.returncode==0,r.stderr
    guard=json.loads(r.stdout)
    assert guard['denied_attempts']==0
    assert guard['physical_payload_opens']=={str(tmp_path/name):expected}


@pytest.mark.parametrize('case',['wrong_root','unbound_output','input_staging','short_hex','uppercase_hex','missing_dot','wrong_marker','read','nonexclusive_write'])
def test_frozen_guard_rejects_unbound_malformed_or_read_staging(monkeypatch,tmp_path,case):
    hooks=[];monkeypatch.setattr(w.sys,'addaudithook',hooks.append)
    source=str(tmp_path/'SOURCE.npz')
    p={'payload_keys':['input'],'inputs':{'input':{'path':source}},'output_root':str(tmp_path),'output_names':['EVAL2023.npz']}
    guard=w.payload_guard(p);hex32='a'*32
    path=tmp_path/('.EVAL2023.npz.staging.'+hex32)
    flags=w.os.O_RDWR|w.os.O_CREAT|w.os.O_EXCL|getattr(w.os,'O_NOFOLLOW',0)|getattr(w.os,'O_BINARY',0)
    mode=None
    if case=='wrong_root':path=tmp_path/'elsewhere'/path.name
    elif case=='unbound_output':path=tmp_path/('.OTHER.npz.staging.'+hex32)
    elif case=='input_staging':path=tmp_path/('.SOURCE.npz.staging.'+hex32)
    elif case=='short_hex':path=tmp_path/'.EVAL2023.npz.staging.aaa'
    elif case=='uppercase_hex':path=tmp_path/('.EVAL2023.npz.staging.'+'A'*32)
    elif case=='missing_dot':path=tmp_path/('EVAL2023.npz.staging.'+hex32)
    elif case=='wrong_marker':path=tmp_path/('.EVAL2023.npz.stage.'+hex32)
    elif case=='read':mode='r';flags=0
    elif case=='nonexclusive_write':flags=w.os.O_RDWR|w.os.O_CREAT
    with pytest.raises(PermissionError,match='STAGING'):
        hooks[0]('open',(str(path),mode,flags))
    assert guard['denied_attempts']==1 and guard['physical_payload_opens']=={}


@pytest.fixture
def matched_parents():
    design = w._read(w.MATCHED_DESIGN)
    data = w._read(design['existing_data_plan'])
    scientific = w._read(design['parent_scientific']['plan'])
    sources = dict(scientific['source_owners'])
    for name in (w.SELF, w.SELF_TEST):
        sources[name] = w.base.sha(w.base.REPO/name)
    return design, data, scientific, sources


@pytest.mark.parametrize('role,name', [('data', w.NAMES['data']),
    ('inference', w.NAMES['inference']), ('inference', w.MATCHED_NAME.replace('_002', '_003'))])
def test_matched_route_rejects_data_original_or_unlocked_name(role, name):
    with pytest.raises(RuntimeError, match='EXACT_ROLE_NAME_DESIGN'):
        w.build_plan(name=name, role=role, source_owners={}, design=w.MATCHED_DESIGN)


def test_matched_source_bridge_lists_exact_two_owner_delta_and_historical_deltas(matched_parents):
    _, data, scientific, sources = matched_parents
    proof = w._matched_source_compatibility(data['source_owners'], scientific['source_owners'], sources)
    assert proof['current_source_count'] == proof['own_scientific_source_count'] == 273
    assert proof['own_scientific_unchanged_sources'] == 271
    assert proof['original_data_unchanged_sources'] == 249
    assert len(proof['original_data_changed_shared_sources']) == 11
    assert len(proof['original_data_added_sources']) == 13
    assert proof['current_opt_in_owners'] == sorted((w.SELF, w.SELF_TEST))
    assert len(proof['explicit_owner_deltas']) == 24
    assert proof['original_model_and_F1_factory_function_unchanged'] is False
    assert proof['own_scientific_model_runtime_loss_metrics_and_guards_unchanged'] is True
    for record in proof['explicit_owner_deltas']:
        k = record['path']
        assert record == {'path': k, 'data_creation_sha256': data['source_owners'].get(k),
            'own_scientific_sha256': scientific['source_owners'][k], 'current_sha256': sources[k]}


@pytest.mark.parametrize('case', ['third_owner', 'missing_owner', 'extra_owner', 'wrong_own_hash', 'wrong_historical_delta'])
def test_matched_source_bridge_rejects_any_unqualified_delta(matched_parents, case):
    _, data, scientific, sources = copy.deepcopy(matched_parents)
    if case == 'third_owner': sources['gx1/models/native_m5_low_adverse_mean_v1.py'] = '0'*64
    elif case == 'missing_owner': sources.pop(w.SELF_TEST)
    elif case == 'extra_owner': sources['unqualified.py'] = '0'*64
    elif case == 'wrong_own_hash': sources[w.SELF] = '0'*64
    elif case == 'wrong_historical_delta':
        k = next(k for k in data['source_owners'] if k not in w.MATCHED_PARENT_DELTAS)
        data['source_owners'][k] = '0'*64
    with pytest.raises(RuntimeError, match='MATCHED_'):
        w._matched_source_compatibility(data['source_owners'], scientific['source_owners'], sources)


@pytest.mark.parametrize('field,value', [('training_authorized', True), ('TEST_authorized', True),
    ('source_preparation_authorized', False), ('max_new_data_jobs', 1),
    ('max_new_inference_jobs', 2), ('max_new_inference_jobs', True)])
def test_matched_scope_keeps_zero_data_one_inference_budget(field, value):
    node = {'scope_authorization': w.MATCHED_SCOPE, 'design': w.MATCHED_DESIGN,
        'source_preparation_authorized': True, 'training_authorized': False, 'TEST_authorized': False,
        'max_new_data_jobs': 0, 'max_new_inference_jobs': 1}
    policy = {'current_work': {w.WORK: {w.MATCHED_NODE: node}}}
    assert w._scope(policy, design=w.MATCHED_DESIGN) is node
    node[field] = value
    with pytest.raises(RuntimeError, match='MATCHED_OWN_SCOPE'):
        w._scope(policy, design=w.MATCHED_DESIGN)


def _real_matched_build(sources):
    return w.build_plan(name=w.MATCHED_NAME, role='inference', source_owners=sources,
        design=w.MATCHED_DESIGN, runtime=w.core.collect_future_cuda_runtime_metadata())


def test_matched_actual_metadata_build_reuses_original_creation_contract_without_payload(monkeypatch, matched_parents):
    import torch
    design, data, scientific, sources = matched_parents
    def forbidden(*args, **kwargs):
        raise AssertionError('real payload/model/CUDA forbidden in metadata qualification')
    with monkeypatch.context() as m:
        for obj, key in ((np, 'load'), (torch, 'load'), (torch.nn.Module, '__init__'), (torch.cuda, '_lazy_init')):
            m.setattr(obj, key, forbidden)
        plan = _real_matched_build(sources)
    assert plan['inputs']['design'] == w.MATCHED_DESIGN
    assert plan['inputs']['scope_authorization'] == w.MATCHED_SCOPE
    assert plan['inputs']['original_data_creation_design'] == w.DESIGN
    assert plan['inputs']['original_data_creation_scope'] == w.SCOPE
    assert plan['inputs']['parent_evaluation_data_plan'] == design['existing_data_plan']
    assert plan['inputs']['parent_scientific_plan'] == design['parent_scientific']['plan']
    assert plan['metadata']['model_contract'] == scientific['metadata']['model_contract']
    assert plan['metadata']['factory'] == scientific['factory']
    assert plan['inputs']['checkpoint'] == design['checkpoint']
    assert plan['metadata']['source_compatibility']['original_data_unchanged_sources'] == 249
    # The source DATA contract is consumed with its original creation scope.
    policy = __import__('json').loads(w.base.POLICY.read_text())
    old = policy['current_work'][w.WORK][w.NODE]['jobs']['data']
    original = w._read(old['result'])
    assert plan['metadata']['evaluation_contract'] == original['evaluation_contract_value']
    assert plan['inputs']['eval_arrays'] == original['eval_arrays']
    assert plan['inputs']['eval_certificate'] == original['eval_certificate']
    assert plan['limits'] == w.limits('inference')
    assert plan['physical_io']['total_payload_opens'] == 19
    assert plan['payload_keys'] == ['feature_archive', 'native_arrays', 'eval_arrays', 'checkpoint']
    assert not Path(plan['output_root']).exists()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('case', ['uncertainty', 'creation_scope', 'scientific_ref', 'model_identity', 'data_ref'])
def test_matched_actual_metadata_rejects_relabelled_creation_or_wrong_parent(monkeypatch, matched_parents, case):
    design, _, _, sources = copy.deepcopy(matched_parents)
    if case == 'uncertainty': design['uncertainty']['replicates'] += 1
    elif case == 'creation_scope': design['original_data_creation_scope'] = w.MATCHED_SCOPE
    elif case == 'scientific_ref': design['parent_scientific']['result']['sha256'] = '0'*64
    elif case == 'model_identity': design['model_contract_sha256'] = '0'*64
    elif case == 'data_ref': design['existing_data_plan']['sha256'] = '0'*64
    original_read = w._read
    monkeypatch.setattr(w, '_read', lambda ref: copy.deepcopy(design) if ref == w.MATCHED_DESIGN else original_read(ref))
    with pytest.raises(RuntimeError, match='MATCHED_'):
        _real_matched_build(sources)


def _synthetic_frozen_inference(monkeypatch, *, matched, wrong_variant=False):
    import torch
    from gx1.audit import native_m5_low_adverse_frozen_metrics_v1 as metrics
    calls = []; design = w.MATCHED_DESIGN if matched else w.DESIGN
    variant = w.runtime_owner.means.LOSS_VARIANT_NO_DIRECT_LOWER
    spec = {'loss_variant': variant} if matched else {}
    if wrong_variant: spec = {} if matched else {'loss_variant': variant}
    plan = {'inputs': {'design': design, 'task_contract': {'path': '/task.json'},
            'FIT_certificate': {'path': '/fit.json'}, 'checkpoint': {'path': '/fake.pt', 'sha256': 'a'*64}},
        'architecture': {}, 'metadata': {'model_contract': spec, 'factory': {'factory_state': {}, 'outside': {}},
            'runtime': {}, 'checkpoint_proof': {}, 'expected_months': [], 'lower_output_role': 'unidentified'}}
    model = SimpleNamespace(research_objective=spec, eval=lambda: calls.append('eval'))
    ctx = {'normalization': {}, 'input_binding': {}, 'truth': {}, 'source_rows': [],
        'task_contract': {}, 'target_certificate': {}}
    counts = dict.fromkeys(['model_constructions', 'checkpoint_loads', 'model_restores', 'state_exact_window_joins'], 0)
    monkeypatch.setattr(w, 'qualify_context', lambda *a: (ctx, {}, {}, {}))
    monkeypatch.setattr(w.base, 'publish_json', lambda *a: {'path': '/synthetic.json', 'sha256': 'b'*64})
    monkeypatch.setattr(w.core, 'future_cuda_seed_and_runtime', lambda p: {})
    monkeypatch.setattr(w, '_read', lambda ref: {'loaded_reference': ref})
    monkeypatch.setattr(w.runtime_owner.means, 'build_model', lambda **kw: (calls.append(('build', kw)) or model))
    monkeypatch.setattr(w.old, 'cuda_state', lambda model: {})
    monkeypatch.setattr(w.old, '_qualification_outside', lambda model: {})
    monkeypatch.setattr(w.base, 'ref', lambda path: plan['inputs']['checkpoint'])
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: (calls.append('synthetic_load') or {}))
    monkeypatch.setattr(w, 'restore_frozen', lambda *a: (calls.append('strict_full10_restore') or {}))
    monkeypatch.setattr(w.train, 'checkpoint_proof', lambda checkpoint: {})
    def score(*a, **kw):
        assert kw['design']['reference'] == design
        assert kw['design']['value'] == {'loaded_reference': design}
        calls.append('score_current_design')
        return {'primary_status': 'synthetic'}
    monkeypatch.setattr(metrics, 'score', score)
    monkeypatch.setattr(w.runtime_owner, '_readout', lambda model, ctx, target, stats, plan, root, name, counts, score_fn, **kw:
        {'metrics': score_fn({}, target, stats, ctx)})
    def forbidden(*a, **kw): raise AssertionError('zero-training inference attempted forbidden work')
    for obj, key in ((torch.optim.Optimizer, '__init__'), (torch.Tensor, 'backward'),
            (torch.autograd, 'grad'), (torch, 'save'), (torch.cuda, '_lazy_init')):
        monkeypatch.setattr(obj, key, forbidden)
    return plan, counts, calls


@pytest.mark.parametrize('matched', [False, True])
def test_matched_and_default_inference_keep_constructor_and_score_identity_explicit(monkeypatch, matched):
    plan, counts, calls = _synthetic_frozen_inference(monkeypatch, matched=matched)
    result = w.frozen_inference(plan, {}, '/synthetic', counts)
    kwargs = next(c[1] for c in calls if isinstance(c, tuple) and c[0] == 'build')
    assert ('loss_variant' in kwargs) is matched
    if matched:
        assert kwargs['loss_variant'] == w.runtime_owner.means.LOSS_VARIANT_NO_DIRECT_LOWER
        assert result['original_model_and_F1_factory_function_unchanged'] is False
        assert result['lower_output_role'] == 'unidentified'
        assert result['original_data_creation_scope'] == w.SCOPE
    else:
        assert 'loss_variant' not in result and 'source_model_code_changed' not in result
    assert calls.index('synthetic_load') < calls.index('strict_full10_restore') < calls.index('score_current_design')
    assert counts == {'model_constructions': 1, 'checkpoint_loads': 1, 'model_restores': 1, 'state_exact_window_joins': 1}


@pytest.mark.parametrize('matched', [False, True])
def test_matched_inference_rejects_wrong_objective_before_model(monkeypatch, matched):
    plan, counts, calls = _synthetic_frozen_inference(monkeypatch, matched=matched, wrong_variant=True)
    with pytest.raises(RuntimeError, match='INFERENCE_LOSS_VARIANT'):
        w.frozen_inference(plan, {}, '/synthetic', counts)
    assert not calls and counts['model_constructions'] == 0
