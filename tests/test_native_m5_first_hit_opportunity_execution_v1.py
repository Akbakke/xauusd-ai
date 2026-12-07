"""CPU metadata-only INITIAL execution tests; no real plan or native payload."""
import copy
import hashlib
import json
from pathlib import Path
import pytest
from gx1.contracts import native_m5_first_hit_opportunity_execution_v1 as owner


def write_plan(path,value):
    raw=(json.dumps(value,sort_keys=True,allow_nan=False)+'\n').encode();path.write_bytes(raw)
    return str(path),hashlib.sha256(raw).hexdigest()


@pytest.fixture
def setup(tmp_path,monkeypatch):
    monkeypatch.setattr(owner,'EVIDENCE',tmp_path)
    plan={'schema_version':'gx1_native_m5_first_hit_opportunity_initial_v1_plan','name':'M5_FIRST_HIT_TASK_INITIAL_20261207_001',
        'stage':'m5_first_hit_task_initial_20261207_001','kind':'native_m5_first_hit_opportunity','model_function':'native_m5_first_hit_opportunity',
        'profile':'native_m5_first_hit_opportunity_cuda_v1','role':'initial','max_invocations':1,'output_root':str(tmp_path/owner.NAME),
        'operator':{'path':str(owner.REPO/owner.WORKER),'sha256':'a'*64},'source_owners':{owner.WORKER:'a'*64},
        'source_qualification':{'path':str(tmp_path/'SOURCE_Q.json'),'sha256':'b'*64},
        'inputs':{'scope_authorization':copy.deepcopy(owner.SCOPE),
            'feature_archive':{'path':str(tmp_path/'features.npz'),'sha256':'c'*64},
            'target_arrays':{'path':str(tmp_path/'compact.npz'),'sha256':'d'*64}},
        'execution':owner.execution_profile(),'limits':owner.role_limits(),'output_names':owner.output_names(),
        'recipe':copy.deepcopy(owner.RECIPE),'metadata':{'runtime':{'observed_utc':'old','torch_version':'synthetic','cuda_device':'synthetic'}}}
    plan.update({key:False for key in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized',
        'TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority')})
    plan['physical_io']=owner.physical_io(plan)
    return tmp_path/(owner.NAME+'_PLAN.json'),plan


def invoke(setup,*,preflight=False,env_change=None,meta_change=None,args_change=None,power=None,trainer_calls=None):
    path,plan=setup;path,sha=write_plan(path,plan)
    bound={'plan':{'path':path,'sha256':sha},'plan_value':copy.deepcopy(plan),'policy':{},'output_root':plan['output_root'],
        'preflight':preflight,'live_runtime':{**plan['metadata']['runtime'],'observed_utc':'now'},
        'payload_guard':{'physical_payload_opens':{}},'documents':{}}
    if meta_change:meta_change(bound)
    env=owner.environment_binding(path,sha,'initial',plan['execution'])
    if env_change:env_change(env)
    args=[str(owner.REPO/owner.WORKER),'--plan-json',path,'--plan-sha256',sha]+(['--preflight']if preflight else[])
    if args_change:args_change(args)
    def trainer():
        if trainer_calls is not None:trainer_calls.append('guarded_trainer_stub')
        return {'memory_max':20*1024**3,'swap':512*1024**2,'lock':'synthetic'}
    def proof(metadata):
        assert metadata is bound
        return {'exact_power_verified_before_NN':True,'target_power_limit_w':200}if power is None else power
    return owner.require_execution(path,sha,'initial',bound_metadata=bound,environ=env,argv=args,
        executable=str(owner.REPO/'.venv/bin/python'),cwd=owner.REPO,trainer_check=trainer,power_check=proof)


def test_normative_scope_exact_identity_and_unchanged_guard_defaults(setup):
    raw=Path(owner.SCOPE['path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==owner.SCOPE['sha256']
    scope=json.loads(raw)
    assert owner.ROLES==('initial',)and owner.PREFIX=='GX1_NATIVE_M5_FIRST_HIT_OPPORTUNITY'
    assert scope['proposed_role']=='initial'and scope['proposed_fresh_name']==owner.NAME=='M5_FIRST_HIT_TASK_INITIAL_20261207_001'
    assert scope['proposed_plan_schema']==owner.SCHEMA and scope['proposed_profile']==owner.PROFILE
    assert scope['proposed_kind_and_model_function']==owner.MODEL_FUNCTION=='native_m5_first_hit_opportunity'
    assert owner.execution_profile()==scope['future_INITIAL_envelope']and owner.role_limits()==scope['future_INITIAL_limits']
    assert owner.output_names()==sorted(scope['future_INITIAL_outputs'])
    assert owner.recipe_geometry()==(3694,22)and owner.batch_order()==list(range(3694))
    limits=owner.role_limits();assert limits['NN_forwards']==3694 and limits['forward_rows']==354550 and limits['target_arrays_decoded']==9
    assert all(limits[k]==0 for k in('optimizer_updates','backward_calls','model_fits','SCORE_rows','TEST_rows'))
    assert owner.checkpoint_names()==['INITIAL']
    io=owner.physical_io(setup[1]);assert sorted(io['per_path_open_counts'].values())==[2,3,3,4]and io['total_payload_opens']==12


def test_live_and_preflight_have_no_training_update_or_science_authority(setup):
    for preflight in(False,True):
        calls=[];proof=invoke(setup,preflight=preflight,trainer_calls=calls)
        assert calls==['guarded_trainer_stub']and proof['role']=='initial'and proof['actual_start_verified_before_NN']
        assert proof['initial_baseline_authority_granted']is(not preflight)
        assert not any(proof[k]for k in('training_authority_granted','bounded_update_authority_granted','scientific_fit_authority_granted'))


@pytest.mark.parametrize('role',['warm','cold','scientific','fit','INITIAL'])
def test_other_roles_have_no_execution_profile_or_admission(setup,role):
    with pytest.raises(ValueError):owner.execution_profile(role,1800)
    with pytest.raises(ValueError):owner.role_limits(role)
    setup[1]['role']=role
    with pytest.raises(ValueError,match='PLAN_IDENTITY'):invoke(setup)


@pytest.mark.parametrize('fault',['name','schema','model','profile','stage','root','invocations','operator','operator_sha','sourceQ','scope','limits','outputs','training','update','science','TEST','run_authority','reverse','recipe','physical_io'])
def test_actual_identity_and_initial_only_plan_boundaries(setup,fault):
    path,p=setup
    if fault=='name':p['name']='M5_FIRST_HIT_TASK_INITIAL_20261208_001'
    elif fault=='schema':p['schema_version']='gx1_native_m5_horizon_path_v1_plan'
    elif fault=='model':p['model_function']='native_m5_horizon_path_mean'
    elif fault=='profile':p['profile']='native_m5_horizon_path_cuda_v1'
    elif fault=='stage':p['stage']='old_initial'
    elif fault=='root':p['output_root']=str(path.parent/'alias')
    elif fault=='invocations':p['max_invocations']=True
    elif fault=='operator':p['operator']['path']=str(owner.REPO/'gx1/audit/old_worker.py')
    elif fault=='operator_sha':p['operator']['sha256']='f'*64
    elif fault=='sourceQ':p['source_qualification']['path']=str(path.parent/'not_json.npz')
    elif fault=='scope':p['inputs']['scope_authorization']['sha256']='f'*64
    elif fault=='limits':p['limits']['optimizer_updates']=1
    elif fault=='outputs':p['output_names'].append('old_CHECKPOINT.pt')
    elif fault=='training':p['training_authorized']=True
    elif fault=='update':p['bounded_optimizer_updates_authorized']=True
    elif fault=='science':p['scientific_fit_authorized']=True
    elif fault=='TEST':p['TEST_authorized']=True
    elif fault=='run_authority':p['run_authority']=True
    elif fault=='reverse':p['training_order_identity']='reverse_whole_TRAIN_batches_v1'
    elif fault=='recipe':p.pop('recipe')
    else:p['physical_io']['total_payload_opens']+=1
    with pytest.raises(ValueError):invoke(setup)


def test_limits_types_deadline_fresh_root_and_no_mutable_defaults(setup):
    p=setup[1];p['limits']['model_constructions']=True
    with pytest.raises(ValueError):invoke(setup)
    for deadline in(900,1801,True):
        with pytest.raises(ValueError):owner.execution_profile('initial',deadline)
    p['limits']=owner.role_limits();p['limits']['NN_forwards']=1
    assert owner.role_limits()['NN_forwards']==3694
    p['limits']=owner.role_limits();Path(p['output_root']).mkdir()
    with pytest.raises(ValueError,match='FRESH_ROOT'):invoke(setup)


@pytest.mark.parametrize('fault',['new_alias','old_enable','old_role','power_ceiling','benchmark','role'])
def test_exact_protected_native_environment_before_hardware(setup,fault):
    calls=[]
    def change(env):
        key,value={'new_alias':(owner.PREFIX+'_ENABLE','true'),'old_enable':('GX1_NATIVE_M5_HORIZON_PATH','true'),
            'old_role':('GX1_NATIVE_M5_HORIZON_PATH_ROLE','initial'),'power_ceiling':('GX1_TRAINER_GPU_MAX_POWER_LIMIT_W','200'),
            'benchmark':('GX1_POWER_BENCHMARK_SCOPE_JSON','unrelated.json'),'role':(owner.PREFIX+'_ROLE','warm')}[fault]
        env[key]=value
    with pytest.raises(ValueError,match='EXACT_PROTECTED_ENV'):invoke(setup,env_change=change,trainer_calls=calls)
    assert calls==[]


def test_old_disabled_enables_do_not_grant_old_authority(setup):
    p=invoke(setup,env_change=lambda e:e.update({'GX1_NATIVE_M5_HORIZON_PATH':'false','GX1_NATIVE_OTHER':''}))
    assert p['role']=='initial'and not p['training_authority_granted']


@pytest.mark.parametrize('power',[{'exact_power_verified_before_NN':True,'target_power_limit_w':250},
    {'exact_power_verified_before_NN':False,'target_power_limit_w':200},
    {'exact_power_verified_before_NN':True,'target_power_limit_w':200.0},{}])
def test_actual_signed_200W_required_despite_250W_ceilings(setup,power):
    with pytest.raises(ValueError,match='SIGNED_AND_NVML_ACTUAL_200W'):invoke(setup,power=power)


@pytest.mark.parametrize('fault',['extra_arg','worker_alias','order','metadata_plan','metadata_preflight','payload_guard','runtime'])
def test_exact_cli_and_inspected_runtime_binding(setup,fault):
    def args(a):
        if fault=='extra_arg':a.extend(['--role','initial'])
        elif fault=='worker_alias':a[0]=str(owner.REPO/'gx1/audit/../audit'/Path(owner.WORKER).name)
        elif fault=='order':a[1],a[3]=a[3],a[1]
    def meta(m):
        if fault=='metadata_plan':m['plan']['sha256']='f'*64
        elif fault=='metadata_preflight':m['preflight']=True
        elif fault=='payload_guard':m['payload_guard']={}
        elif fault=='runtime':m['live_runtime']['torch_version']='wrong'
    with pytest.raises(ValueError):invoke(setup,args_change=args,meta_change=meta)


def test_plan_SHA_duplicate_nonfinite_and_alias_rejected(setup):
    path,value=setup;path,sha=write_plan(path,value)
    with pytest.raises(ValueError,match='PLAN_SHA'):owner.read_plan(path,'f'*64)
    alias=Path(path).with_name('alias.json');alias.symlink_to(path)
    with pytest.raises(ValueError,match='CANONICAL_PLAN'):owner.read_plan(alias,sha)
    for text,reason in(('{"x":1,"x":2}','DUPLICATE_JSON_KEY'),('{"x":NaN}','NONFINITE_JSON')):
        Path(path).write_text(text);digest=hashlib.sha256(text.encode()).hexdigest()
        with pytest.raises(ValueError,match=reason):owner.read_plan(path,digest)
