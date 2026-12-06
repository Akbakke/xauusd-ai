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
