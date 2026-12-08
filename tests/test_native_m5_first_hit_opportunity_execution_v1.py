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


# Separate training metadata fixtures. Existing INITIAL cases above are unchanged.
def training_case(tmp_path,role,flags=None):
    name=owner.TRAINING_NAMES[role];ref=lambda path:{'path':str(path),'sha256':'c'*64}
    inputs={k:ref(tmp_path/(k+'.json'))for k in owner.TRAINING_CORE_INPUTS}
    inputs.update(copy.deepcopy(owner.TRAINING_INITIAL_REFS));inputs.update(copy.deepcopy(owner.TRAINING_DATA_REFS))
    inputs['scope_authorization']=copy.deepcopy(owner.TRAINING_SCOPE)
    inputs['feature_archive']=ref(tmp_path/'features.npz')
    warm=tmp_path/owner.TRAINING_NAMES['warm'];cold=tmp_path/owner.TRAINING_NAMES['cold']
    if role=='cold':
        inputs.update({k:ref(v)for k,v in {'restore_plan':tmp_path/(warm.name+'_PLAN.json'),'restore_result':warm/'RESULT.json',
            'restore_terminal':warm/'TERMINAL.json','restore_receipt':warm/'CURSOR001_RECEIPT.json',
            'reference_receipt':warm/'REFERENCE_CURSOR002_RECEIPT.json','restore_checkpoint':warm/'CURSOR001.pt'}.items()})
    if role=='scientific':
        inputs.update({k:ref(v)for k,v in {'warm_plan':tmp_path/(warm.name+'_PLAN.json'),'warm_result':warm/'RESULT.json',
            'warm_terminal':warm/'TERMINAL.json','cold_plan':tmp_path/(cold.name+'_PLAN.json'),'cold_result':cold/'RESULT.json',
            'cold_terminal':cold/'TERMINAL.json','warm_restore_receipt':warm/'CURSOR001_RECEIPT.json',
            'warm_reference_receipt':warm/'REFERENCE_CURSOR002_RECEIPT.json','cold_replay_receipt':cold/'REPLAYED_CURSOR002_RECEIPT.json'}.items()})
    flags=[True]*3694 if flags is None else flags
    plan={'schema_version':owner.TRAINING_SCHEMA,'name':name,'stage':name.lower(),'role':role,'kind':owner.MODEL_FUNCTION,
        'model_function':owner.MODEL_FUNCTION,'profile':owner.TRAINING_PROFILE,'max_invocations':1,'output_root':str(tmp_path/name),
        'operator':ref(owner.REPO/owner.WORKER),'source_owners':{owner.WORKER:'c'*64},'source_qualification':ref(tmp_path/'SOURCE_Q.json'),
        'inputs':inputs,'recipe':copy.deepcopy(owner.TRAINING_RECIPE),'execution':owner.training_execution_profile(role),
        'metadata':{'runtime':{'observed_utc':'old','torch_version':'synthetic','cuda_device':'synthetic'},
            'batch_support':{'nominal_batch_rows':96,'batches':3694,'tail_rows':22,'any_risk_by_batch':flags}},
        'limits':owner.training_role_limits(role,update_flags=flags),'output_names':owner.training_output_names(role),
        'training_authorized':True,'scientific_fit_authorized':role=='scientific','bounded_optimizer_updates_authorized':role in('warm','cold')}
    plan.update({k:False for k in('TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed',
        'Entry_Exit_broker_orders_spending_promotion_authority')})
    plan['physical_io']=owner.training_physical_io(plan)
    return tmp_path/(name+'_PLAN.json'),plan


@pytest.fixture
def training_setup(tmp_path,monkeypatch):
    monkeypatch.setattr(owner,'EVIDENCE',tmp_path)
    return lambda role='warm',flags=None:training_case(tmp_path,role,flags)


def training_invoke(case,*,preflight=False,env_change=None,meta_change=None,args_change=None,power=None,trainer_calls=None):
    path,plan=case;path,sha=write_plan(path,plan);role=plan['role']
    bound={'plan':{'path':path,'sha256':sha},'plan_value':copy.deepcopy(plan),'policy':{},'output_root':plan['output_root'],
        'preflight':preflight,'live_runtime':{**plan['metadata']['runtime'],'observed_utc':'now'},
        'payload_guard':{'physical_payload_opens':{}},'documents':{}}
    if meta_change:meta_change(bound)
    env=owner.training_environment_binding(path,sha,role,plan['execution'])
    if env_change:env_change(env)
    args=[str(owner.REPO/owner.WORKER),'--plan-json',path,'--plan-sha256',sha]+(['--preflight']if preflight else[])
    if args_change:args_change(args)
    def trainer():
        if trainer_calls is not None:trainer_calls.append('trainer')
        return {'lock':'synthetic'}
    def proof(metadata):
        assert metadata is bound
        return {'exact_power_verified_before_NN':True,'target_power_limit_w':200}if power is None else power
    return owner.require_training_execution(path,sha,role,bound_metadata=bound,environ=env,argv=args,
        executable=str(owner.REPO/'.venv/bin/python'),cwd=owner.REPO,trainer_check=trainer,power_check=proof)


def test_training_consumed_INITIAL_bytes_and_normative_scope_preserved():
    raw=Path(owner.__file__).read_bytes()
    assert hashlib.sha256(raw[:12087]).hexdigest()=='2d39269b7e9c5e7761de3967c6563d4a40c089ebf5847774c66ca0d720131622'
    scope_raw=Path(owner.TRAINING_SCOPE['path']).read_bytes()
    assert hashlib.sha256(scope_raw).hexdigest()==owner.TRAINING_SCOPE['sha256']
    scope=json.loads(scope_raw)
    assert owner.ROLES==('initial',)and owner.TRAINING_ROLES==('warm','cold','scientific')
    assert owner.TRAINING_SCHEMA==scope['proposed_plan_schema']and owner.TRAINING_NAMES==scope['proposed_names']
    assert owner.TRAINING_PROFILE==scope['proposed_profile']and owner.TRAINING_RECIPE==scope['recipe']==owner.RECIPE
    assert owner.TRAINING_FINAL_BATCH_ROWS==scope['nominal_and_final_readout_batch_rows']==96
    for role in owner.TRAINING_ROLES:
        assert owner.training_execution_profile(role)==scope['future_role_envelopes'][role]
        assert owner.training_role_limits(role,update_flags=[True]*3694)==scope['future_role_limits'][role]
        assert owner.training_output_names(role)==sorted(scope['future_role_outputs'][role])


@pytest.mark.parametrize('role,inputs,outputs,opens',[('warm',15,7,11),('cold',21,5,13),('scientific',24,34,40)])
def test_training_exact_role_geometry_outputs_and_protected_authority(training_setup,role,inputs,outputs,opens):
    case=training_setup(role);p=case[1]
    assert len(p['inputs'])==inputs and len(p['output_names'])==outputs and p['physical_io']['total_payload_opens']==opens
    assert p['limits']['target_arrays_decoded']==9 and p['limits']['logical_batches_consumed']==({'warm':2,'cold':1,'scientific':3694}[role])
    if role=='scientific':
        assert p['limits']['NN_forwards']==7388 and p['limits']['forward_rows']==709100
        assert p['recipe']['eval_batch_rows']==256 and owner.TRAINING_FINAL_BATCH_ROWS==96
        assert len(owner.training_checkpoint_names(role))==15 and owner.training_checkpoint_names(role)[-1]=='FINAL003694'
    for preflight in(False,True):
        calls=[];actual=training_invoke(case,preflight=preflight,trainer_calls=calls)
        assert calls==['trainer']and actual['training_authority_granted']is(not preflight)
        assert actual['bounded_update_authority_granted']is(not preflight and role in('warm','cold'))
        assert actual['scientific_fit_authority_granted']is(not preflight and role=='scientific')
        assert actual['initial_baseline_authority_granted']is False and actual['actual_start_verified_before_NN']is True


@pytest.mark.parametrize('first,tail',[(False,False),(False,True),(True,False),(True,True)])
def test_training_all_null_cursor_and_probe_counts_have_no_fake_backward(training_setup,first,tail):
    flags=[False]*3694;flags[0]=first;flags[-1]=tail
    for role in owner.TRAINING_ROLES:
        case=training_setup(role,flags);p=case[1];limits=p['limits'];updates=int(first)+int(tail)if role!='cold'else int(tail)
        assert limits['optimizer_updates']==updates
        assert limits['backward_calls']==updates+(int(first)if role=='warm'else 0)
        assert limits['direct_loss_autograd_calls']==(int(first)if role=='warm'else 0)
        assert limits['gradient_probe_calls']==(1 if role=='warm'else 0)
        assert limits['all_null_batches']==limits['logical_batches_consumed']-updates
        assert training_invoke(case)['role']==role


@pytest.mark.parametrize('fault,reason',[('schema','TRAINING_PLAN_IDENTITY'),('name','TRAINING_PLAN_IDENTITY'),
    ('profile','TRAINING_PLAN_IDENTITY'),('role','TRAINING_PLAN_IDENTITY'),('scope','TRAINING_EXACT_INPUTS'),
    ('initial','TRAINING_EXACT_INPUTS'),('data','TRAINING_EXACT_INPUTS'),('operator','TRAINING_OPERATOR_SOURCE_Q'),
    ('Q','TRAINING_OPERATOR_SOURCE_Q'),('extra_input','TRAINING_EXACT_INPUTS'),('counts','TRAINING_EXACT_COUNTS'),
    ('io','TRAINING_EXACT_COUNTS'),('outputs','TRAINING_EXACT_COUNTS'),('training','TRAINING_ONLY_EXACT_ROLE_AUTHORITY'),
    ('science','TRAINING_ONLY_EXACT_ROLE_AUTHORITY'),('bounded','TRAINING_ONLY_EXACT_ROLE_AUTHORITY'),('TEST','TRAINING_ONLY_EXACT_ROLE_AUTHORITY')])
def test_training_literal_scope_role_identity_and_authority_boundaries(training_setup,fault,reason):
    case=training_setup();path,p=case
    if fault=='schema':p['schema_version']=owner.SCHEMA
    elif fault=='name':p['name']=owner.NAME
    elif fault=='profile':p['profile']=owner.PROFILE
    elif fault=='role':p['role']='initial'
    elif fault=='scope':p['inputs']['scope_authorization']=copy.deepcopy(owner.SCOPE)
    elif fault=='initial':p['inputs']['initial_result']['sha256']='f'*64
    elif fault=='data':p['inputs']['target_arrays']['sha256']='f'*64
    elif fault=='operator':p['operator']['sha256']='f'*64
    elif fault=='Q':p['source_qualification']['path']=str(path.parent/'foreign.npz')
    elif fault=='extra_input':p['inputs']['initial_weights']={'path':str(path.parent/'INITIAL.pt'),'sha256':'f'*64}
    elif fault=='counts':p['limits']['optimizer_updates']=3
    elif fault=='io':p['physical_io']['total_payload_opens']=40
    elif fault=='outputs':p['output_names'].append('INITIAL.pt')
    elif fault=='training':p['training_authorized']=False
    elif fault=='science':p['scientific_fit_authorized']=True
    elif fault=='bounded':p['bounded_optimizer_updates_authorized']=False
    else:p['TEST_authorized']=True
    path,sha=write_plan(path,p)
    with pytest.raises(ValueError,match=reason):owner.training_launch_facts(path,sha)


@pytest.mark.parametrize('role,key',[('cold','restore_checkpoint'),('cold','reference_receipt'),('scientific','warm_plan'),('scientific','cold_replay_receipt')])
def test_training_own_WARM_COLD_chain_rejects_old_or_foreign_members(training_setup,role,key):
    path,p=training_setup(role);p['inputs'][key]['path']=p['inputs'][key]['path'].replace('TASK_','FOREIGN_')
    path,sha=write_plan(path,p)
    with pytest.raises(ValueError,match='TRAINING_OWN_WARM_COLD_CHAIN'):owner.training_launch_facts(path,sha)


def test_training_no_weight_input_SCI_or_INITIAL_route_cross_admission(training_setup,setup):
    path,p=training_setup('scientific');p['inputs']['warm_plan']['path']=str(path.parent/'WARM.pt');path,sha=write_plan(path,p)
    with pytest.raises(ValueError,match='TRAINING_NO_INITIAL_OR_SCI_WEIGHTS'):owner.training_launch_facts(path,sha)
    path,p=training_setup();path,sha=write_plan(path,p)
    with pytest.raises(ValueError,match='PLAN_IDENTITY'):owner.launch_facts(path,sha)
    path,p=setup;path,sha=write_plan(path,p)
    with pytest.raises(ValueError,match='TRAINING_PLAN_IDENTITY'):owner.training_launch_facts(path,sha)


@pytest.mark.parametrize('fault',['role','deadline','unrelated','alias','ceiling'])
def test_training_protected_environment_rejected_before_hardware(training_setup,fault):
    calls=[]
    def change(env):
        key,value={'role':(owner.PREFIX+'_ROLE','initial'),'deadline':('GX1_TRAINER_MODEL_MAX_WALL_SECONDS','1770'),
            'unrelated':('GX1_NATIVE_M5_HORIZON_PATH','true'),'alias':(owner.PREFIX+'_ENABLE','true'),
            'ceiling':('GX1_TRAINER_GPU_MAX_POWER_LIMIT_W','200')}[fault];env[key]=value
    with pytest.raises(ValueError,match='TRAINING_EXACT_PROTECTED_ENV'):training_invoke(training_setup(),env_change=change,trainer_calls=calls)
    assert calls==[]


@pytest.mark.parametrize('power',[{}, {'exact_power_verified_before_NN':True,'target_power_limit_w':250},
    {'exact_power_verified_before_NN':False,'target_power_limit_w':200}, {'exact_power_verified_before_NN':True,'target_power_limit_w':200.0}])
def test_training_exact_signed_200W_proof_stays_required(training_setup,power):
    with pytest.raises(ValueError,match='TRAINING_SIGNED_AND_NVML_ACTUAL_200W'):training_invoke(training_setup(),power=power)


@pytest.mark.parametrize('fault',['args','plan','runtime','payload_guard'])
def test_training_exact_cli_and_inspected_metadata(training_setup,fault):
    def args(a):
        if fault=='args':a.extend(['--role','warm'])
    def meta(m):
        if fault=='plan':m['plan']['sha256']='f'*64
        elif fault=='runtime':m['live_runtime']['torch_version']='wrong'
        elif fault=='payload_guard':m['payload_guard']={}
    with pytest.raises(ValueError):training_invoke(training_setup(),args_change=args,meta_change=meta)


def test_training_deadline_fresh_root_and_support_types(training_setup):
    for role in owner.TRAINING_ROLES:
        for deadline in(True,1800,9001):
            with pytest.raises(ValueError,match='TRAINING_DEADLINE'):owner.training_execution_profile(role,deadline)
        for flags in(None,[True],[1]*3694):
            with pytest.raises(ValueError,match='TRAINING_BATCH_SUPPORT'):owner.training_role_limits(role,update_flags=flags)
    path,p=training_setup();p['limits']['model_fits']=False;path,sha=write_plan(path,p)
    with pytest.raises(ValueError,match='TRAINING_EXACT_COUNTS'):owner.training_launch_facts(path,sha)
    path,p=training_setup();Path(p['output_root']).mkdir();path,sha=write_plan(path,p)
    with pytest.raises(ValueError,match='TRAINING_FRESH_ROOT'):owner.training_launch_facts(path,sha)


def first_side_case(tmp_path,role):
    ref=lambda path:{'path':str(path),'sha256':'c'*64};name=owner.FIRST_SIDE_NAMES[role]
    keys=owner.FIRST_SIDE_DATA_INPUTS if role=='data'else owner.FIRST_SIDE_CORE_INPUTS
    if role in owner.TRAINING_ROLES:keys=keys|{'initial_result','initial_terminal'}
    if role=='cold':keys=keys|owner.TRAINING_COLD_INPUTS
    if role=='scientific':keys=keys|owner.TRAINING_SCI_INPUTS
    inputs={k:ref(tmp_path/(k+'.json'))for k in keys};inputs['scope_authorization']=copy.deepcopy(owner.FIRST_SIDE_SCOPE)
    inputs.update(copy.deepcopy(owner.FIRST_SIDE_SCOPE_DEPENDENCIES))
    inputs['target_arrays']=ref(tmp_path/'compact.npz')
    if role=='data':
        for key,old in(('ledger_result','data_result'),('ledger_task','task_contract'),('ledger_certificate','target_certificate'),('target_arrays','target_arrays')):
            inputs[key]=copy.deepcopy(owner.TRAINING_DATA_REFS[old])
    else:inputs['feature_archive']=ref(tmp_path/'features.npz')
    if role in owner.TRAINING_ROLES:
        initial=tmp_path/owner.FIRST_SIDE_NAMES['initial'];inputs.update(recipe_reference=ref(tmp_path/(initial.name+'_PLAN.json')),initial_result=ref(initial/'RESULT.json'),initial_terminal=ref(initial/'TERMINAL.json'))
    if role=='cold':inputs['restore_checkpoint']=ref(tmp_path/'own_WARM_CURSOR001.pt')
    support={'nominal_batch_rows':96,'batches':3694,'tail_rows':22,'any_first_side_by_batch':[True]*3694,'known_first_cells_by_batch':[1]*3694}
    plan={'schema_version':owner.first_side_schema(role),'name':name,'stage':name.lower(),'role':role,'kind':owner.FIRST_SIDE_MODEL_FUNCTION,
        'model_function':owner.FIRST_SIDE_MODEL_FUNCTION,'profile':owner.first_side_profile(role),'max_invocations':1,'output_root':str(tmp_path/name),
        'operator':ref(owner.REPO/owner.WORKER),'source_owners':{owner.WORKER:'c'*64},'source_qualification':ref(tmp_path/'SOURCE_Q.json'),
        'inputs':inputs,'recipe':copy.deepcopy(owner.RECIPE),'execution':copy.deepcopy(owner.FIRST_SIDE_DATA_EXECUTION)if role=='data'else owner.execution_profile()if role=='initial'else owner.training_execution_profile(role),
        'metadata':{'batch_support':support,'runtime':{'observed_utc':'old','torch_version':'synthetic','cuda_device':'synthetic'}},
        'limits':owner.first_side_limits(role,support),'output_names':owner.first_side_output_names(role),
        'training_authorized':role in owner.TRAINING_ROLES,'scientific_fit_authorized':role=='scientific','bounded_optimizer_updates_authorized':role in('warm','cold')}
    plan.update({k:False for k in('TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority')})
    plan['physical_io']=owner.first_side_physical_io(plan);return tmp_path/(name+'_PLAN.json'),plan


class TestFirstSideExecution:
    @pytest.mark.parametrize('role',['data','initial','warm','cold','scientific'])
    def test_distinct_exact_identity_and_shared_resources(self,tmp_path,monkeypatch,role):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);path,plan=first_side_case(tmp_path,role);path,sha=write_plan(path,plan)
        facts=owner.launch_facts(path,sha);assert facts['role']==role and facts['name']==owner.FIRST_SIDE_NAMES[role]
        assert plan['schema_version']!=owner.SCHEMA and plan['model_function']!=owner.MODEL_FUNCTION
        if role=='data':
            assert plan['output_names']==owner.FIRST_SIDE_DATA_OUTPUTS and all(Path(v).suffix=='.json'for v in plan['output_names'])
            assert plan['physical_io']=={'per_path_open_counts':{plan['inputs']['target_arrays']['path']:3},'total_payload_opens':3}
            assert plan['limits']['target_archive_writes']==plan['limits']['NN_forwards']==0
        else:
            assert plan['recipe']==owner.RECIPE and plan['execution']==(owner.execution_profile()if role=='initial'else owner.training_execution_profile(role))
            assert plan['limits']['target_arrays_decoded']==9 and plan['limits']['feature_arrays_decoded']==27

    @pytest.mark.parametrize('fault',['schema','model','name','scope','extra_payload','resources','recipe','authority'])
    def test_candidate_cannot_alias_old_identity_or_escape_scope(self,tmp_path,monkeypatch,fault):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);path,plan=first_side_case(tmp_path,'initial')
        if fault=='schema':plan['schema_version']=owner.SCHEMA
        elif fault=='model':plan['model_function']=owner.MODEL_FUNCTION
        elif fault=='name':plan['name']=owner.NAME
        elif fault=='scope':plan['inputs']['scope_authorization']=copy.deepcopy(owner.SCOPE)
        elif fault=='extra_payload':plan['inputs']['old_weights']={'path':str(tmp_path/'old.pt'),'sha256':'d'*64}
        elif fault=='resources':plan['execution']['memory']='21G'
        elif fault=='recipe':plan['recipe']['seed']+=1
        elif fault=='authority':plan['training_authorized']=True
        path,sha=write_plan(path,plan)
        with pytest.raises(ValueError):owner.launch_facts(path,sha)

    def test_actual_training_is_closed_until_reboot_route_is_qualified(self,tmp_path,monkeypatch):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);case=first_side_case(tmp_path,'warm');calls=[]
        with pytest.raises(ValueError,match='FIRST_SIDE_PHYSICAL_REBOOT_QUALIFICATION_UNAVAILABLE'):
            training_invoke(case,trainer_calls=calls)
        assert calls==[]
        proof=training_invoke(case,preflight=True,trainer_calls=calls)
        assert calls==['trainer']and proof['preflight']is True and proof['training_authority_granted']is False

    def test_DATA_cannot_replace_original_ledger(self,tmp_path,monkeypatch):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);path,plan=first_side_case(tmp_path,'data')
        plan['inputs']['target_arrays']={'path':str(tmp_path/'new.npz'),'sha256':'d'*64};plan['physical_io']=owner.first_side_physical_io(plan)
        path,sha=write_plan(path,plan)
        with pytest.raises(ValueError,match='ORIGINAL_COMPACT_REFS'):owner.launch_facts(path,sha)

    def test_cross_identity_schemas_cannot_enter_either_training_contract(self,tmp_path,monkeypatch):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path)
        oldpath,oldplan=training_case(tmp_path,'warm');oldplan['schema_version']=owner.FIRST_SIDE_SCHEMAS['training']
        assert owner.is_training(oldplan)is False
        path,sha=write_plan(oldpath,oldplan)
        with pytest.raises(ValueError):owner.training_launch_facts(path,sha)
        newpath,newplan=first_side_case(tmp_path,'warm');newplan['schema_version']=owner.TRAINING_SCHEMA
        path,sha=write_plan(newpath,newplan)
        with pytest.raises(ValueError):owner.training_launch_facts(path,sha)

    @pytest.mark.parametrize('field,value',[('memory_max',2*1024**3),('memory_high',2*1024**3),('swap',256*1024**2),
        ('pids',32),('cpu_affinity',[0,1]),('numerical_threads',2),('numerical_threads',True),('cpu_affinity',[False,1,2,3,4,5,6,7])])
    def test_DATA_rejects_smaller_or_mistyped_kernel_caps_before_lock(self,tmp_path,monkeypatch,field,value):
        from unittest.mock import Mock
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);path,plan=first_side_case(tmp_path,'data');path,sha=write_plan(path,plan)
        bound={'plan':{'path':path,'sha256':sha},'plan_value':plan,'preflight':True,'output_root':plan['output_root'],'payload_guard':{'physical_payload_opens':{}}}
        env={owner.PREFIX:'true',owner.PREFIX+'_ROLE':'data',owner.PREFIX+'_PLAN_JSON':path,owner.PREFIX+'_PLAN_SHA256':sha,
            'GX1_CAPPED_CLASS':'audit','GX1_TRAINER_EXECUTION_MODE':'canonical','GX1_TRAINER_MAX_WALL_SECONDS':'600','GX1_TRAINER_MODEL_MAX_WALL_SECONDS':'570'}
        proof={'memory_max':4*1024**3,'memory_high':4*1024**3,'swap':512*1024**2,'pids':64,'cpu_affinity':list(range(8)),'numerical_threads':1}
        assert owner.require_first_side_data_kernel(proof)is proof
        proof[field]=value;lock=Mock();monkeypatch.setattr(owner.guards,'require_capped_cpu_audit_execution',lambda:proof);monkeypatch.setattr(owner.guards,'require_capped_lock_ancestry',lock)
        with pytest.raises(ValueError,match='FIRST_SIDE_DATA_EXACT_KERNEL_CAPS'):
            owner.require_first_side_data_execution(path,sha,bound_metadata=bound,environ=env,
                argv=[str(owner.REPO/owner.WORKER),'--plan-json',path,'--plan-sha256',sha,'--preflight'],
                executable=str(owner.REPO/'.venv/bin/python'),cwd=owner.REPO)
        lock.assert_not_called()


    @pytest.mark.parametrize('role',['data','initial','warm'])
    @pytest.mark.parametrize('key',['parent_scope_authorization','reuse_scope_authorization'])
    @pytest.mark.parametrize('fault',['missing','foreign_ref'])
    def test_candidate_scope_dependencies_are_exact_inputs(self,tmp_path,monkeypatch,role,key,fault):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);path,plan=first_side_case(tmp_path,role)
        if fault=='missing':plan['inputs'].pop(key)
        else:plan['inputs'][key]['sha256']='f'*64
        path,sha=write_plan(path,plan)
        with pytest.raises(ValueError,match='FIRST_SIDE_EXACT_INPUTS'if fault=='missing'else'FIRST_SIDE_SCOPE_DEPENDENCIES'):
            owner.launch_facts(path,sha)


# Synthetic immutable reboot documents only; no host query, dispatch, model or payload.
def physical_reboot_case(tmp_path,monkeypatch,*,fault=None,prior_boot=None):
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(owner,'REPO',repo);monkeypatch.setattr(owner,'EVIDENCE',tmp_path)
    path,plan=first_side_case(tmp_path,'cold'if prior_boot is not None else'warm')
    names=('gx1/contracts/native_m5_first_hit_opportunity_targets_v1.py','gx1/models/native_m5_first_hit_opportunity_v1.py',owner.WORKER,'scripts/gx1_capped_run.sh')
    plan['source_commit']='a'*40;plan['source_owners'].update({name:'c'*64 for name in names})
    before={'physical_windows_boot_id':41,'windows_boot_utc':'2026-12-08T00:00:00.000000Z','wsl_boot_id':'11111111-1111-1111-1111-111111111111'}
    after={'physical_windows_boot_id':42,'windows_boot_utc':'2026-12-08T01:00:00.000000Z','wsl_boot_id':'22222222-2222-2222-2222-222222222222'}
    if fault=='same_windows_boot':after['physical_windows_boot_id']=41
    if fault=='same_WSL_boot':after['wsl_boot_id']=before['wsl_boot_id']
    if fault=='bool_boot':after['physical_windows_boot_id']=True
    if fault=='old_windows_UTC':after['windows_boot_utc']=before['windows_boot_utc']
    plan['metadata']['runtime']={'observed_utc':'prepared','physical_windows_boot_id':after['physical_windows_boot_id'],
        'wsl_boot_id':after['wsl_boot_id'],'source_commit':plan['source_commit'],'gpu':{'uuid':'GPU-synthetic'},
        'library_versions':{'python':'synthetic'},'cuda_initialized':False,'no_model_or_checkpoint_opened':True}
    if fault=='changed_numerics':plan['source_owners'][names[1]]='d'*64
    catalog=[]
    def put(leaf,value,*,seal=False):
        value=copy.deepcopy(value)
        if seal:
            value.pop('contract_sha256',None);value['contract_sha256']=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        path,digest=write_plan(tmp_path/leaf,value);ref={'path':str(path),'sha256':digest};catalog.append(ref);return ref
    plan['source_qualification']=put('SOURCE_Q.json',{'source_commit':plan['source_commit']})
    path,digest=write_plan(path,plan);binding={'path':str(path),'sha256':digest};catalog.append(binding)
    helper={'path':str(tmp_path/'helper.py'),'sha256':'1'*64};collector={'path':str(tmp_path/'collector.py'),'sha256':'2'*64}
    scope=put('REBOOT_SCOPE.json',{'schema_version':'gx1_first_side_physical_reboot_source_scope_v1','source_preparation_authorized':True,
        'physical_reboot_already_user_authorized':True,'actual_reboot_or_training_authority_granted_by_this_scope':False,
        'private_helper_authorized':helper['path'],'immutable_owners':{name:{'path':name,'sha256':'c'*64}for name in names}})
    monkeypatch.setattr(owner,'FIRST_SIDE_PHYSICAL_REBOOT_SCOPE',scope)
    configuration=put('CONFIGURATION.json',{'target_name':plan['name']});observation=put('OBSERVATION.json',{'synthetic':True})
    common={'role':plan['role'],'target_name':plan['name'],'source_commit':plan['source_commit'],'scope_authorization':scope,
        'source_qualification':plan['source_qualification'],'helper_source':helper,'configuration':configuration}
    pre={**common,'readiness_clearance':True,'unknowns':[],'boot':before,'collector_source':collector,'observation':observation,'sources':[helper,collector],'evidence':[plan['source_qualification']]}
    post={**common,'readiness_clearance':True,'unknowns':[],'boot':after,'collector_source':collector,'observation':observation,'sources':[helper,collector],'evidence':[plan['source_qualification']]}
    if fault=='unknown_work':post['unknowns']=['saved_work_UNKNOWN']
    if fault=='child_boot_mismatch':post['boot']=before
    if fault=='wrong_target':post['target_name']='other_job'
    if fault=='changed_helper':post['helper_source']={'path':helper['path'],'sha256':'3'*64}
    pre_ref=put('PRE.json',pre,seal=True);post_ref=put('POST.json',post,seal=True)
    command=['shutdown.exe','/r','/t','0']
    intent=put('INTENT.json',{**common,'pre_inspection':pre_ref,'command':command},seal=True)
    dispatch={**common,'intent':intent,'pre_inspection':pre_ref,'before':before,'command':command,
        'physical_reboots_dispatched':1,'force':False,'retry_authorized':False,'returncode':0}
    if fault=='force':dispatch['force']=True
    if fault=='retry':dispatch['retry_authorized']=True
    if fault=='bool_dispatch_count':dispatch['physical_reboots_dispatched']=True
    if fault=='positive_timeout':dispatch['command']=['shutdown.exe','/r','/t','5']
    dispatch_ref=put('DISPATCH.json',dispatch,seal=True)
    power={'exact_power_verified_before_NN':True,'target_power_limit_w':200,'gpu_uuid':'GPU-synthetic'}
    if fault=='post_power':power['target_power_limit_w']=199
    proof=put('POSTBOOT.json',{'runtime':plan['metadata']['runtime'],'windows_boot_utc':after['windows_boot_utc'],'power_proof':power})
    receipt={'schema_version':owner.FIRST_SIDE_REBOOT_SCHEMA,'status':'PASS_NEW_PHYSICAL_BOOT_QUALIFIED','role':plan['role'],
        'plan':binding,'source_commit':plan['source_commit'],'source_qualification':plan['source_qualification'],'scope_authorization':scope,
        'before':before,'after':after,'pre_inspection':pre_ref,'dispatch':dispatch_ref,'post_inspection':post_ref,'postboot_proof':proof,'training_authority':False}
    if fault=='wrong_plan':receipt['plan']={'path':binding['path'],'sha256':'e'*64}
    if fault=='wrong_role':receipt['role']='scientific'
    if fault=='wrong_HEAD':receipt['source_commit']='f'*40
    receipt_ref=put('REBOOT.json',receipt,seal=True)
    gate={'status':'ADMITTED_ONE_USE','execution_authorized':True,'plan':binding,'physical_reboot_scope':scope,'physical_reboot':receipt_ref,
        'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':1}
    jobs={plan['role']:{'stage':plan['stage'],'plan':binding}};policy={plan['stage']:gate}
    if prior_boot is not None:
        previous_plan={'path':str(tmp_path/'OLD_PLAN.json'),'sha256':'b'*64};previous_after={**after,'physical_windows_boot_id':prior_boot}
        previous=put('OLD_REBOOT.json',{'schema_version':owner.FIRST_SIDE_REBOOT_SCHEMA,'status':'PASS_NEW_PHYSICAL_BOOT_QUALIFIED',
            'role':'warm','plan':previous_plan,'after':previous_after},seal=True)
        policy['old_warm']={'plan':previous_plan,'physical_reboot':previous,'claimed_invocations':1,'completed_invocations':1}
        jobs['warm']={'stage':'old_warm','plan':previous_plan}
    required={ref['path']:ref['sha256']for ref in catalog+[helper,collector]}
    if fault=='missing_source_dependency':required.pop(dispatch_ref['path'])
    manifest=put('SOURCE_MANIFEST.json',{'plan':binding,'run_id':plan['name'],'label':'SOURCE','files':[{'path':p,'sha256':h}for p,h in required.items()]})
    physical=put('SOURCE_RECEIPT.json',{'plan':binding,'run_id':plan['name'],'label':'SOURCE','manifest_sha256':manifest['sha256'],
        'members_verified':len(required),'separate_mac_disk':True,'F_FULLFSYNC':fault!='physical_backup','independent_member_readback':True})
    gate['SOURCE_backup']={'receipt':physical,'manifest':manifest}
    policy['current_work']={'direction_low_adverse_work':{'next_first_side_candidate':{'jobs':jobs}}}
    policy_path,digest=write_plan(repo/'NEXT_RUN_POLICY.json',policy)
    live={**plan['metadata']['runtime'],'observed_utc':'live'}
    if fault=='live_boot_mismatch':live['physical_windows_boot_id']=43
    bound={'policy':{'path':str(policy_path),'sha256':digest},'live_runtime':live}
    return(Path(path),plan),binding,bound


class TestFirstSidePhysicalReboot:
    def test_one_qualified_boot_returns_claim_proof_without_numerical_mutation(self,tmp_path,monkeypatch):
        case,binding,bound=physical_reboot_case(tmp_path,monkeypatch);before=copy.deepcopy(case[1])
        proof=owner.require_first_side_physical_reboot(case[1],binding,bound)
        assert proof['plan']==binding and proof['physical_windows_boot_id']==42 and proof['one_job_only']is True
        assert case[1]==before and case[1]['recipe']==owner.RECIPE

    @pytest.mark.parametrize('fault',['same_windows_boot','same_WSL_boot','bool_boot','old_windows_UTC','unknown_work',
        'child_boot_mismatch','wrong_target','changed_helper','force','retry','bool_dispatch_count','positive_timeout',
        'post_power','wrong_plan','wrong_role','wrong_HEAD','missing_source_dependency','physical_backup','live_boot_mismatch','changed_numerics'])
    def test_unqualified_or_misbound_boot_never_grants_authority(self,tmp_path,monkeypatch,fault):
        case,binding,bound=physical_reboot_case(tmp_path,monkeypatch,fault=fault)
        with pytest.raises(ValueError):owner.require_first_side_physical_reboot(case[1],binding,bound)

    @pytest.mark.parametrize('previous_boot',[42,43])
    def test_same_or_older_boot_cannot_be_reused_for_COLD(self,tmp_path,monkeypatch,previous_boot):
        case,binding,bound=physical_reboot_case(tmp_path,monkeypatch,prior_boot=previous_boot)
        with pytest.raises(ValueError,match='BOOT_NOT_REUSED'):owner.require_first_side_physical_reboot(case[1],binding,bound)

    def test_new_COLD_boot_keeps_existing_trajectory_recipe(self,tmp_path,monkeypatch):
        case,binding,bound=physical_reboot_case(tmp_path,monkeypatch,prior_boot=41)
        assert owner.require_first_side_physical_reboot(case[1],binding,bound)['physical_windows_boot_id']==42
        assert case[1]['recipe']==owner.TRAINING_RECIPE

    def test_actual_guard_records_receipt_in_existing_execution_claim_proof(self,tmp_path,monkeypatch):
        case,binding,bound=physical_reboot_case(tmp_path,monkeypatch);calls=[]
        def metadata(value):value.update(bound)
        proof=training_invoke(case,meta_change=metadata,trainer_calls=calls)
        assert calls==['trainer']and proof['physical_reboot']['plan']==binding
        assert proof['training_authority_granted']is True and proof['bounded_update_authority_granted']is True


def batch_order_test_identity():
    import random
    interior=list(range(1,3693));random.Random(20260911).shuffle(interior);order=[0]+interior+[3693]
    value={'schema_version':owner.BATCH_ORDER_SCHEMA,'name':owner.BATCH_ORDER_NAME,'algorithm':'python_random_Random_shuffle_interior_v1','seed':20260911,'rows':354550,'batch_rows':96,'batches':3694,'tail_rows':22,'fixed_first_batch':0,'fixed_last_batch':3693,'canonical_batch_order':order,'canonical_batch_order_sha256':hashlib.sha256(json.dumps(order,separators=(',',':')).encode()).hexdigest()}
    value['contract_sha256']=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest();return value

def batch_order_test_case():
    owned=['gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py','gx1/audit/native_m5_first_hit_opportunity_study_v1.py','gx1/audit/native_m5_horizon_path_study_v1.py','tests/test_native_m5_first_hit_opportunity_execution_v1.py','tests/test_native_m5_first_hit_opportunity_study_v1.py','tests/test_native_m5_horizon_path_study_v1.py']
    june=['gx1/contracts/native_m5_first_hit_opportunity_frozen_eval_v1.py','gx1/audit/native_m5_first_hit_opportunity_frozen_eval_v1.py','tests/test_native_m5_first_hit_opportunity_frozen_eval_v1.py','tests/test_native_m5_first_hit_opportunity_frozen_eval_worker_v1.py']
    baseline={k:'a'*64 for k in owned+june+['protected_'+str(i)+'.py'for i in range(286)]};current={k:('b'*64 if k in owned else'c'*64 if k in june else v)for k,v in baseline.items()}
    ref=lambda leaf:{'path':str(owner.EVIDENCE/leaf),'sha256':'d'*64}
    inputs={k:ref(k+'.json')for k in owner.FIRST_SIDE_CORE_INPUTS|{'initial_result','initial_terminal'}|owner.TRAINING_SCI_INPUTS};inputs.update(copy.deepcopy(owner.FIRST_SIDE_SCOPE_DEPENDENCIES));inputs['scope_authorization']=copy.deepcopy(owner.BATCH_ORDER_SCOPE)
    inputs['feature_archive']=ref('features.npz');inputs['target_arrays']=ref('targets.npz')
    plans={r:ref(owner.FIRST_SIDE_NAMES[r]+'_PLAN.json')for r in('initial','warm','cold','scientific')};results={r:ref(owner.FIRST_SIDE_NAMES[r]+'/RESULT.json')for r in plans}
    inputs.update(recipe_reference=plans['initial'],initial_result=results['initial'])
    for r in('warm','cold'):inputs[r+'_plan']=plans[r];inputs[r+'_result']=results[r]
    identity=batch_order_test_identity()
    scope={'schema_version':'gx1_first_side_conditional_batch_order_source_scope_v1','fresh_scientific_name':owner.BATCH_ORDER_NAME,'source_preparation_authorized':True,'synthetic_CPU_tests_authorized':True,**{k:False for k in('actual_payload_reads_authorized','NN_genuine_forwards_authorized','training_authorized','TEST_authorized')},'model_function':owner.FIRST_SIDE_MODEL_FUNCTION,'model_contract_sha256':'44ad4cc2231bcd36ffbba3789b9b69123c5ddcfd3c8da584ca96521464851897','training_order_identity':identity,'training_order_identity_sha256':owner.BATCH_ORDER_SEAL,'baseline_source_owners':baseline,'owners_before':{k:{'path':str(owner.REPO/k),'sha256':baseline[k]}for k in owned},'immutable_owners':{k:{'path':str(owner.REPO/k),'sha256':v}for k,v in current.items()if k not in owned},'already_qualified_preexisting_owner_differences':{k:{'baseline':baseline[k],'current':current[k]}for k in june},'preexisting_difference_qualification':ref('prior_review.json'),'baseline_plans':plans,'baseline_results':results,'original_integration_scope':owner.FIRST_SIDE_SCOPE}
    plan={'name':owner.BATCH_ORDER_NAME,'schema_version':owner.FIRST_SIDE_SCHEMAS['training'],'model_function':owner.FIRST_SIDE_MODEL_FUNCTION,'kind':owner.FIRST_SIDE_MODEL_FUNCTION,'role':'scientific','stage':owner.BATCH_ORDER_NAME.lower(),'profile':owner.first_side_profile('scientific'),'output_root':str(owner.EVIDENCE/owner.BATCH_ORDER_NAME),'max_invocations':1,'training_order_identity':copy.deepcopy(identity),'inputs':inputs,'source_owners':current,'source_owner_count':296,'source_commit':'e'*40,'source_qualification':ref('new_Q.json'),'operator':{'path':str(owner.REPO/owner.WORKER),'sha256':current[owner.WORKER]},'recipe':copy.deepcopy(owner.RECIPE),'architecture':{},'metadata':{'model_contract':{'contract_sha256':scope['model_contract_sha256']},'batch_support':{'batches':3694,'tail_rows':22,'any_first_side_by_batch':[True]*3694},'runtime':{'library_versions':{},'gpu':{}}},'training_authorized':True,'scientific_fit_authorized':True,'bounded_optimizer_updates_authorized':False}
    plan.update({k:False for k in('TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority')});plan['execution']=owner.training_execution_profile('scientific');plan['limits']=owner.first_side_limits('scientific',plan['metadata']['batch_support']);plan['output_names']=owner.first_side_output_names('scientific');plan['physical_io']=owner.batch_order_physical_io(plan)
    return plan,scope

class TestFixedFirstSideBatchOrder:
    def test_fixed_vector_hashes_and_private_random_state(self):
        import random
        identity=batch_order_test_identity();before=random.getstate();order=owner.validate_first_side_order_identity(identity)
        assert random.getstate()==before and identity['contract_sha256']==owner.BATCH_ORDER_SEAL and identity['canonical_batch_order_sha256']==owner.BATCH_ORDER_VECTOR_SHA
        assert order[0]==0 and order[-1]==3693 and sorted(order)==list(range(3694))and order!=list(range(3694))
        order[1]=-1;assert identity['canonical_batch_order'][1]>=1

    @pytest.mark.parametrize('fault',['seed','boolean_seed','duplicate','endpoint','vector_hash','seal','name'])
    def test_fixed_identity_rejects_unregistered_order(self,fault):
        value=batch_order_test_identity()
        if fault=='seed':value['seed']+=1
        elif fault=='boolean_seed':value['seed']=True
        elif fault=='duplicate':value['canonical_batch_order'][1]=value['canonical_batch_order'][2]
        elif fault=='endpoint':value['canonical_batch_order'][0],value['canonical_batch_order'][1]=value['canonical_batch_order'][1],value['canonical_batch_order'][0]
        elif fault=='vector_hash':value['canonical_batch_order_sha256']='0'*64
        elif fault=='seal':value['contract_sha256']='0'*64
        else:value['name']=owner.FIRST_SIDE_NAMES['scientific']
        with pytest.raises(ValueError):owner.validate_first_side_order_identity(value)

    def test_resolver_only_changes_new_scientific_order(self):
        plan,_=batch_order_test_case();assert owner.first_side_training_order(plan)==plan['training_order_identity']['canonical_batch_order']
        wrong=copy.deepcopy(plan);wrong['role']='warm'
        with pytest.raises(ValueError):owner.first_side_training_order(wrong)
        legacy={'role':'scientific','metadata':{'batch_support':{'batches':4}}}
        assert owner.first_side_training_order(legacy)==[0,1,2,3]and owner.batch_order()==list(range(3694))

    def test_exact_six_new_and_four_prequalified_differences(self,monkeypatch):
        plan,scope=batch_order_test_case();monkeypatch.setattr(owner,'_first_side_reboot_read',lambda *_a,**_k:{})
        result=owner.batch_order_source_qualification(plan,scope);assert len(result['qualified_source_owner_differences'])==10
        for mode in('extra','missing_new','missing_june','foreign_initial'):
            p=copy.deepcopy(plan)
            if mode=='extra':p['source_owners']['protected_0.py']='f'*64
            elif mode=='missing_new':p['source_owners'][owner.WORKER]=scope['baseline_source_owners'][owner.WORKER]
            elif mode=='missing_june':
                k=next(iter(scope['already_qualified_preexisting_owner_differences']));p['source_owners'][k]=scope['baseline_source_owners'][k]
            else:p['inputs']['initial_result']={'path':'/tmp/foreign.json','sha256':'a'*64}
            with pytest.raises(ValueError):owner.batch_order_source_qualification(p,scope)

    def test_new_launch_facts_and_scope_never_admit_legacy_name(self,tmp_path,monkeypatch):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);plan,scope=batch_order_test_case();monkeypatch.setattr(owner,'read_plan',lambda *_:plan);monkeypatch.setattr(owner,'_first_side_reboot_read',lambda r,**_k:scope if r==owner.BATCH_ORDER_SCOPE else{})
        path=tmp_path/(owner.BATCH_ORDER_NAME+'_PLAN.json');assert owner.training_launch_facts(path,'a'*64)['name']==owner.BATCH_ORDER_NAME
        plan['name']=owner.FIRST_SIDE_NAMES['scientific']
        with pytest.raises(ValueError):owner.first_side_launch_facts(path,'a'*64)

    def test_physical_source_reuse_rejects_undeclared_owner(self,monkeypatch):
        plan,scope=batch_order_test_case();monkeypatch.setattr(owner,'_first_side_reboot_read',lambda r,**_k:scope if r==owner.BATCH_ORDER_SCOPE else{})
        physical={'immutable_owners':{k:{'sha256':v}for k,v in scope['baseline_source_owners'].items()}}
        assert owner.batch_order_physical_sources(plan,physical)
        physical['immutable_owners']['protected_0.py']['sha256']='f'*64
        assert not owner.batch_order_physical_sources(plan,physical)

    def test_new_boot_must_follow_prior_scientific_same_role(self,monkeypatch):
        plan,scope=batch_order_test_case();jobs={};policy={'current_work':{'direction_low_adverse_work':{'next_first_side_candidate':{'jobs':jobs}}}};documents={}
        for i,role in enumerate(owner.TRAINING_ROLES):
            stage='old_'+role;binding={'path':'/tmp/'+role+'_reboot.json','sha256':'a'*64};jobs[role]={'stage':stage,'plan':scope['baseline_plans'][role]}
            policy[stage]={'status':'COMPLETE_CONSUMED_QUALIFIED','claimed_invocations':1,'completed_invocations':1,'plan':jobs[role]['plan'],'physical_reboot':binding}
            documents[binding['path']]={'schema_version':owner.FIRST_SIDE_REBOOT_SCHEMA,'status':'PASS_NEW_PHYSICAL_BOOT_QUALIFIED','role':role,'plan':jobs[role]['plan'],'after':{'physical_windows_boot_id':12 if role=='scientific'else 9+i,'windows_boot_utc':'2026-12-08T00:00:00.000000Z','wsl_boot_id':'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa'}}
        monkeypatch.setattr(owner,'batch_order_source_qualification',lambda _:{'scope':scope});monkeypatch.setattr(owner,'_first_side_reboot_read',lambda r,**_k:documents[r['path']])
        assert len(owner.batch_order_prior_reboots(policy,plan,{'physical_windows_boot_id':13}))==3
        with pytest.raises(ValueError):owner.batch_order_prior_reboots(policy,plan,{'physical_windows_boot_id':12})


def joint_case(tmp_path,role):
    ref=lambda path:{'path':str(path),'sha256':'c'*64}
    name=owner.JOINT_NAMES[role];inputs=copy.deepcopy(owner.JOINT_FIXED_REFS)
    inputs.update(copy.deepcopy(owner.JOINT_DATA_REFS if role=='data'else owner.JOINT_INITIAL_REFS))
    if role=='initial':
        for key,label in{'data_result':'RESULT.json','data_terminal':'TERMINAL.json','data_qualification':'DATA_QUALIFICATION.json',
            'target_arrays':'JOINT_TARGETS.npz','target_certificate':'TARGET_CERTIFICATE.json',
            'task_contract':'TASK_CONTRACT.json','fit_statistics':'FIT_STATISTICS.json'}.items():
            inputs[key]=ref(tmp_path/owner.JOINT_NAMES['data']/label)
    rows=[96]*3693+[22]
    support={'rows':354550,'batch_rows':96,'batches':3694,'tail_rows':22,
        'state_known_counts_by_batch':{k:[[n]*5 for n in rows]for k in('A','C','S')},
        'continuous_known_counts_by_batch':[[[n]*7 for _ in range(5)]for n in rows],
        'any_known_by_batch':[True]*3694,'all_batches_any_known':True}
    owners={**owner.JOINT_NUMERICAL_OWNERS,owner.WORKER:'c'*64,
        'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py':'d'*64}
    plan={'name':name,'stage':name.lower(),'role':role,'schema_version':owner.joint_schema(role),
        'kind':owner.JOINT_MODEL_FUNCTION,'model_function':owner.JOINT_MODEL_FUNCTION,'profile':owner.joint_profile(role),
        'max_invocations':1,'output_root':str(tmp_path/name),'inputs':inputs,'source_owners':owners,
        'operator':ref(owner.REPO/owner.WORKER),'source_qualification':ref(tmp_path/'JOINT_SOURCE_Q.json'),
        'metadata':{'batch_support':support,'runtime':{'observed_utc':'old','torch_version':'synthetic','cuda_device':'synthetic'}},
        'execution':copy.deepcopy(owner.FIRST_SIDE_DATA_EXECUTION)if role=='data'else owner.execution_profile(),
        'limits':owner.joint_limits(role),'output_names':owner.joint_output_names(role)}
    plan.update({k:False for k in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized',
        'TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority')})
    if role=='initial':
        plan['recipe']=copy.deepcopy(owner.RECIPE)
        plan['metadata']['model_contract']={'model_function':owner.JOINT_MODEL_FUNCTION,'FIT_rows':354550,'contract_sha256':'b'*64}
    plan['physical_io']=owner.joint_physical_io(plan)
    return tmp_path/(name+'_PLAN.json'),plan


def joint_data_invoke(case,monkeypatch,*,preflight=False,env_change=None,meta_change=None,args_change=None,calls=None,proof=None):
    path,plan=case;path,sha=write_plan(path,plan)
    bound={'plan':{'path':path,'sha256':sha},'plan_value':copy.deepcopy(plan),'preflight':preflight,
        'output_root':plan['output_root'],'policy':{},'documents':{},'payload_guard':{'physical_payload_opens':{}}}
    if meta_change:meta_change(bound)
    env={owner.PREFIX:'true',owner.PREFIX+'_ROLE':'data',owner.PREFIX+'_PLAN_JSON':path,owner.PREFIX+'_PLAN_SHA256':sha,
        'GX1_CAPPED_CLASS':'audit','GX1_TRAINER_EXECUTION_MODE':'canonical',
        'GX1_TRAINER_MAX_WALL_SECONDS':'600','GX1_TRAINER_MODEL_MAX_WALL_SECONDS':'570'}
    if env_change:env_change(env)
    args=[str(owner.REPO/owner.WORKER),'--plan-json',path,'--plan-sha256',sha]+(['--preflight']if preflight else[])
    if args_change:args_change(args)
    def cpu():
        if calls is not None:calls.append('cpu')
        return {'memory_max':4*1024**3,'memory_high':4*1024**3,'swap':512*1024**2,
            'pids':64,'numerical_threads':1,'cpu_affinity':list(range(8))}if proof is None else proof
    monkeypatch.setattr(owner.guards,'require_capped_cpu_audit_execution',cpu)
    monkeypatch.setattr(owner.guards,'require_capped_lock_ancestry',lambda:None)
    return owner.require_execution(path,sha,'data',bound_metadata=bound,environ=env,argv=args,
        executable=str(owner.REPO/'.venv/bin/python'),cwd=owner.REPO)


class TestJointExecution:
    @pytest.mark.parametrize('role',['data','initial'])
    def test_exact_own_identity_resources_IO_and_zero_update_authority(self,tmp_path,monkeypatch,role):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);path,p=joint_case(tmp_path,role);path,sha=write_plan(path,p)
        facts=owner.launch_facts(path,sha)
        assert facts['role']==role and facts['name']==owner.JOINT_NAMES[role]
        assert len(p['inputs'])==(13 if role=='data'else 16)
        assert owner.physical_io(p)['total_payload_opens']==(9 if role=='data'else 12)
        assert p['output_names']==owner.joint_output_names(role)
        assert p['limits']['optimizer_updates']==p['limits']['target_statistics_fits']==0
        if role=='data':
            assert p['limits']['NPZ_arrays_decoded']==25 and p['limits']['NPZ_file_SHA_checks']==4
            assert p['limits']['target_arrays_readback']==19 and len(p['output_names'])==8
            assert p['inputs']['parent_physical_review']['sha256']=='b356e7b7e604d61612edac6a6fb80d3f6d2a1c3dfe867175cfc2aa6707ecb582'
        else:
            assert p['limits']['NN_forwards']==3694 and p['limits']['forward_rows']==354550
            assert p['limits']['target_arrays_decoded']==19 and p['limits']['feature_arrays_decoded']==27
            assert p['recipe']==owner.RECIPE and len(p['output_names'])==5
        changed=owner.joint_limits(role);changed['optimizer_updates']=1
        assert owner.joint_limits(p)['optimizer_updates']==0

    @pytest.mark.parametrize('fault',['name','schema','kind','model','scope','stats','parent','normalization','extraPT',
        'numerical_owner','operator','Q','counter_bool','execution_bool','CPU_bool','IO_bool','authority','root','recipe','ownDATA','spec'])
    def test_joint_cannot_alias_legacy_or_expand_authority_inputs_or_caps(self,tmp_path,monkeypatch,fault):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);role='data'if fault=='parent'else'initial';path,p=joint_case(tmp_path,role)
        if fault=='name':p['name']=owner.FIRST_SIDE_NAMES[role]
        elif fault=='schema':p['schema_version']=owner.first_side_schema(role)
        elif fault=='kind':p['kind']=owner.FIRST_SIDE_MODEL_FUNCTION
        elif fault=='model':p['model_function']=owner.MODEL_FUNCTION
        elif fault=='scope':p['inputs']['scope_authorization']=copy.deepcopy(owner.FIRST_SIDE_SCOPE)
        elif fault=='stats':p['inputs']['statistics_result']['sha256']='f'*64
        elif fault=='parent':p['inputs']['parent_physical_review']['sha256']='f'*64
        elif fault=='normalization':p['inputs']['normalization']['sha256']='f'*64
        elif fault=='extraPT':p['inputs']['checkpoint']={'path':str(tmp_path/'old.pt'),'sha256':'f'*64}
        elif fault=='numerical_owner':p['source_owners']['gx1/models/native_m5_low_adverse_mean_v1.py']='f'*64
        elif fault=='operator':p['operator']['sha256']='f'*64
        elif fault=='Q':p['source_qualification']['path']=str(tmp_path/'not_json.npz')
        elif fault=='counter_bool':p['limits']['model_constructions']=True
        elif fault=='execution_bool':p['execution']['watchdog_interval_seconds']=True
        elif fault=='CPU_bool':p['execution']['cpu_affinity'][0]=False
        elif fault=='IO_bool':p['physical_io']['total_payload_opens']=True
        elif fault=='authority':p['training_authorized']=True
        elif fault=='root':Path(p['output_root']).mkdir()
        elif fault=='recipe':p['recipe']['seed']+=1
        elif fault=='ownDATA':p['inputs']['target_arrays']['path']=str(tmp_path/'foreign.npz')
        else:p['metadata']['model_contract']['FIT_rows']=True
        path,sha=write_plan(path,p)
        with pytest.raises(ValueError):owner.launch_facts(path,sha)

    @pytest.mark.parametrize('fault',['rows_bool','tail','A_bool','C_above_A','S_above_C','path_count','flag','summary'])
    def test_exact_canonical_perbatch_support_is_metadata_not_new_fit(self,tmp_path,monkeypatch,fault):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);path,p=joint_case(tmp_path,'data');s=p['metadata']['batch_support']
        if fault=='rows_bool':s['rows']=True
        elif fault=='tail':s['tail_rows']=96
        elif fault=='A_bool':s['state_known_counts_by_batch']['A'][0][0]=True
        elif fault=='C_above_A':s['state_known_counts_by_batch']['A'][0][0]=95
        elif fault=='S_above_C':s['state_known_counts_by_batch']['C'][0][0]=95
        elif fault=='path_count':s['continuous_known_counts_by_batch'][-1][0][0]=23
        elif fault=='flag':s['any_known_by_batch'][0]=False
        else:s['all_batches_any_known']=False
        path,sha=write_plan(path,p)
        with pytest.raises(ValueError,match='JOINT_BATCH'):owner.launch_facts(path,sha)

    @pytest.mark.parametrize('role',['warm','cold','scientific','training'])
    def test_no_joint_training_profile_limits_or_name(self,role):
        for function in(owner.joint_schema,owner.joint_profile,owner.joint_limits,owner.joint_output_names):
            with pytest.raises(ValueError,match='JOINT_DATA_INITIAL_ONLY'):function(role)

    @pytest.mark.parametrize('preflight',[True,False])
    def test_DATA_exact_CPU_metadata_CLI_and_preflight(self,tmp_path,monkeypatch,preflight):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);calls=[]
        proof=joint_data_invoke(joint_case(tmp_path,'data'),monkeypatch,preflight=preflight,calls=calls)
        assert calls==['cpu']and proof['preflight']is preflight and proof['role']=='data'
        assert all(proof[k]is False for k in('training_authority_granted','bounded_update_authority_granted','scientific_fit_authority_granted'))

    @pytest.mark.parametrize('fault',['env_alias','other_native','deadline','CLI','plan','payload'])
    def test_DATA_metadata_and_env_fail_before_CPU_guard(self,tmp_path,monkeypatch,fault):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);calls=[]
        def env(e):
            if fault=='env_alias':e[owner.PREFIX+'_ENABLE']='true'
            elif fault=='other_native':e['GX1_NATIVE_M5_HORIZON_PATH']='true'
            elif fault=='deadline':e['GX1_TRAINER_MODEL_MAX_WALL_SECONDS']='1770'
        def meta(m):
            if fault=='plan':m['plan']['sha256']='f'*64
            elif fault=='payload':m['payload_guard']['physical_payload_opens']={'forbidden.npz':1}
        def args(a):
            if fault=='CLI':a.extend(['--role','data'])
        with pytest.raises(ValueError):
            joint_data_invoke(joint_case(tmp_path,'data'),monkeypatch,env_change=env,meta_change=meta,args_change=args,calls=calls)
        assert calls==[]

    @pytest.mark.parametrize('preflight',[True,False])
    def test_INITIAL_reuses_exact_CUDA_runtime_power_and_CLI_guard(self,tmp_path,monkeypatch,preflight):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);calls=[]
        proof=invoke(joint_case(tmp_path,'initial'),preflight=preflight,trainer_calls=calls)
        assert calls==['guarded_trainer_stub']and proof['initial_baseline_authority_granted']is(not preflight)
        assert proof['power_proof']['target_power_limit_w']==200 and proof['training_authority_granted']is False

    @pytest.mark.parametrize('fault',['power','runtime','payload','env','CLI'])
    def test_INITIAL_rejects_mixed_runtime_power_payload_env_and_CLI(self,tmp_path,monkeypatch,fault):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path)
        def meta(m):
            if fault=='runtime':m['live_runtime']['torch_version']='other'
            elif fault=='payload':m['payload_guard']['physical_payload_opens']={'forbidden.npz':1}
        def env(e):
            if fault=='env':e[owner.PREFIX+'_ROLE']='warm'
        def args(a):
            if fault=='CLI':a.append('--fit')
        with pytest.raises(ValueError):
            invoke(joint_case(tmp_path,'initial'),meta_change=meta,env_change=env,args_change=args,
                power={'exact_power_verified_before_NN':True,'target_power_limit_w':True}if fault=='power'else None)


def joint_training_case(tmp_path,role):
    path,p=joint_case(tmp_path,'initial')
    scope=json.loads(Path(owner.JOINT_TRAINING_SCOPE['path']).read_text())
    name=owner.JOINT_TRAINING_NAMES[role]
    p.update(name=name,stage=name.lower(),role=role,schema_version=owner.JOINT_TRAINING_SCHEMA,
        profile=owner.JOINT_MODEL_FUNCTION+'_training_cuda_v1',output_root=str(tmp_path/name),
        execution=owner.training_execution_profile(role),architecture=copy.deepcopy(scope['architecture']),
        source_commit='a'*40,training_authorized=True,bounded_optimizer_updates_authorized=True)
    p['inputs'].update(scope_authorization=copy.deepcopy(owner.JOINT_TRAINING_SCOPE),
        recipe_reference=copy.deepcopy(scope['own_INITIAL']['plan']),initial_result=copy.deepcopy(scope['own_INITIAL']['result']),
        initial_terminal=copy.deepcopy(scope['own_INITIAL']['terminal']),data_result=copy.deepcopy(scope['data']['result']),
        data_terminal=copy.deepcopy(scope['data']['terminal']))
    for key,out in(('data_qualification','data_qualification'),('target_arrays','joint_targets'),
        ('target_certificate','target_certificate'),('task_contract','task_contract'),('fit_statistics','fit_statistics')):
        p['inputs'][key]=copy.deepcopy(scope['data']['outputs'][out])
    if role=='cold':
        warm=tmp_path/owner.JOINT_TRAINING_NAMES['warm']
        p['inputs'].update({k:{'path':str(v),'sha256':'e'*64}for k,v in{
            'restore_plan':tmp_path/(warm.name+'_PLAN.json'),'restore_result':warm/'RESULT.json',
            'restore_terminal':warm/'TERMINAL.json','restore_receipt':warm/'CURSOR001_RECEIPT.json',
            'reference_receipt':warm/'REFERENCE_CURSOR002_RECEIPT.json','restore_checkpoint':warm/'CURSOR001.pt'}.items()})
    p['metadata']['model_contract']['contract_sha256']=scope['model_contract_sha256']
    p['limits']=owner.joint_training_limits(role,p['metadata']['batch_support'])
    p['output_names']=owner.training_output_names(role);p['physical_io']=owner.joint_training_physical_io(p)
    return tmp_path/(name+'_PLAN.json'),p


def joint_reboot_case(tmp_path,monkeypatch,*,fault=None,prior_boot=None):
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(owner,'REPO',repo);monkeypatch.setattr(owner,'EVIDENCE',tmp_path)
    path,p=joint_training_case(tmp_path,'cold'if prior_boot is not None else'warm')
    catalog=[]
    def put(name,value,seal=False):
        value=copy.deepcopy(value)
        if seal:
            value.pop('contract_sha256',None)
            value['contract_sha256']=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        path,digest=write_plan(tmp_path/name,value);ref={'path':path,'sha256':digest};catalog.append(ref);return ref
    helper={'path':str(tmp_path/'joint_reboot.py'),'sha256':'1'*64}
    backup={'path':str(tmp_path/'joint_backup.py'),'sha256':'2'*64}
    collector={'path':str(tmp_path/'collector.py'),'sha256':'3'*64}
    scope=put('JOINT_REBOOT_SCOPE.json',{'schema_version':'gx1_joint_state_path_physical_reboot_source_scope_v1',
        'source_preparation_authorized':True,'physical_reboot_already_user_authorized':True,
        'actual_reboot_or_training_authority_granted_by_this_scope':False,'training_authorized':False,
        'parent_scope':owner.JOINT_TRAINING_SCOPE,'model_function':owner.JOINT_MODEL_FUNCTION,
        'roles':['warm','cold'],'names':owner.JOINT_TRAINING_NAMES,'receipt_schema':owner.JOINT_REBOOT_SCHEMA,
        'backup_authority_schema':'gx1_joint_state_path_warm_cold_physical_backup_v1',
        'private_helper_authorized':helper['path'],'private_backup_operator_authorized':backup['path'],
        'immutable_owners':{k:{'path':str(repo/k),'sha256':v}for k,v in owner.JOINT_NUMERICAL_OWNERS.items()}})
    monkeypatch.setattr(owner,'JOINT_PHYSICAL_REBOOT_SCOPE',scope)
    private={'backup_operator':backup,'physical_reboot_operator':helper}
    if fault=='unqualified_helper':private['physical_reboot_operator']={**helper,'sha256':'4'*64}
    q=put('JOINT_Q.json',{'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':p['source_commit'],
        'scope_authorization':owner.JOINT_TRAINING_SCOPE,'source_owner_scopes':{owner.JOINT_TRAINING_SCHEMA:p['source_owners']},
        'private_operators':private})
    p['source_qualification']=q
    before={'physical_windows_boot_id':51,'windows_boot_utc':'2026-12-08T00:00:00.000000Z','wsl_boot_id':'11111111-1111-1111-1111-111111111111'}
    after={'physical_windows_boot_id':52,'windows_boot_utc':'2026-12-08T01:00:00.000000Z','wsl_boot_id':'22222222-2222-2222-2222-222222222222'}
    if fault=='same_boot':after['physical_windows_boot_id']=51
    if fault=='same_wsl':after['wsl_boot_id']=before['wsl_boot_id']
    if fault=='bool_boot':after['physical_windows_boot_id']=True
    p['metadata']['runtime']={'observed_utc':'prepared','source_commit':p['source_commit'],'gpu':{'uuid':'GPU-joint'},
        'library_versions':{'python':'synthetic'},'physical_windows_boot_id':after['physical_windows_boot_id'],
        'wsl_boot_id':after['wsl_boot_id'],'cuda_initialized':False,'no_model_or_checkpoint_opened':True}
    if fault=='numerics':p['source_owners']['gx1/models/native_m5_low_adverse_mean_v1.py']='f'*64
    path,digest=write_plan(path,p);binding={'path':path,'sha256':digest};catalog.append(binding)
    configuration=put('CONFIG.json',{'target_name':p['name']});observation=put('OBSERVATION.json',{'synthetic':True})
    common={'role':p['role'],'target_name':p['name'],'source_commit':p['source_commit'],'scope_authorization':scope,
        'source_qualification':q,'helper_source':helper,'configuration':configuration}
    pre={**common,'readiness_clearance':True,'unknowns':[],'boot':before,'collector_source':collector,'observation':observation,
        'sources':[helper,collector],'evidence':[q]}
    post={**pre,'boot':after}
    if fault=='unknown':post['unknowns']=['other_work_UNKNOWN']
    if fault=='child_boot':post['boot']=before
    if fault=='target':post['target_name']='foreign'
    pre_ref=put('PRE.json',pre,True);post_ref=put('POST.json',post,True)
    command=['shutdown.exe','/r','/t','0'];intent=put('INTENT.json',{**common,'pre_inspection':pre_ref,'command':command},True)
    dispatch={**common,'intent':intent,'pre_inspection':pre_ref,'before':before,'command':command,
        'physical_reboots_dispatched':1,'force':False,'retry_authorized':False,'returncode':0}
    if fault=='force':dispatch['force']=True
    if fault=='retry':dispatch['retry_authorized']=True
    if fault=='bool_dispatch':dispatch['physical_reboots_dispatched']=True
    dispatch_ref=put('DISPATCH.json',dispatch,True)
    power={'exact_power_verified_before_NN':True,'target_power_limit_w':200,'gpu_uuid':'GPU-joint'}
    if fault=='power':power['target_power_limit_w']=199
    proof=put('POSTBOOT.json',{'runtime':p['metadata']['runtime'],'windows_boot_utc':after['windows_boot_utc'],'power_proof':power})
    receipt={'schema_version':owner.JOINT_REBOOT_SCHEMA,'status':'PASS_NEW_PHYSICAL_BOOT_QUALIFIED','role':p['role'],'plan':binding,
        'source_commit':p['source_commit'],'source_qualification':q,'scope_authorization':scope,'before':before,'after':after,
        'pre_inspection':pre_ref,'dispatch':dispatch_ref,'post_inspection':post_ref,'postboot_proof':proof,'training_authority':False}
    if fault=='receipt_schema':receipt['schema_version']=owner.FIRST_SIDE_REBOOT_SCHEMA
    if fault=='receipt_plan':receipt['plan']={**binding,'sha256':'f'*64}
    receipt_ref=put('REBOOT.json',receipt,True)
    gate={'status':'ADMITTED_ONE_USE','execution_authorized':True,'plan':binding,'physical_reboot_scope':scope,
        'physical_reboot':receipt_ref,'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':1}
    jobs={p['role']:{'plan':binding,'stage':p['stage']}};policy={p['stage']:gate}
    if prior_boot is not None:
        oldplan={'path':str(tmp_path/'OLD_WARM_PLAN.json'),'sha256':'b'*64}
        prior=put('OLD_WARM_REBOOT.json',{'schema_version':owner.JOINT_REBOOT_SCHEMA,'status':'PASS_NEW_PHYSICAL_BOOT_QUALIFIED',
            'role':'warm','plan':oldplan,'after':{**after,'physical_windows_boot_id':prior_boot}},True)
        policy['old_warm']={'plan':oldplan,'physical_reboot':prior,'claimed_invocations':1,'completed_invocations':1}
        jobs['warm']={'plan':oldplan,'stage':'old_warm'}
    authority={'schema_version':'gx1_joint_state_path_warm_cold_physical_backup_v1','execution_plan':binding,
        'role':p['role'],'name':p['name'],'run_id':p['name'],'model_function':owner.JOINT_MODEL_FUNCTION,
        'source_commit':p['source_commit'],'source_qualification':q,'scope_authorization':owner.JOINT_TRAINING_SCOPE,
        'physical_reboot_scope':scope,'backup_operator':backup}
    if fault=='backup_schema':authority['schema_version']='legacy'
    if fault=='backup_plan':authority['execution_plan']={**binding,'sha256':'f'*64}
    if fault=='backup_role':authority['role']='scientific'
    if fault=='backup_source':authority['source_commit']='f'*40
    if fault=='backup_operator':authority['backup_operator']={**backup,'sha256':'4'*64}
    authority_ref=put('BACKUP_PLAN.json',authority)
    required={r['path']:r['sha256']for r in catalog+[helper,collector,backup,owner.JOINT_TRAINING_SCOPE]}
    if fault=='missing_execution_plan':required.pop(binding['path'])
    if fault=='missing_reboot_dependency':required.pop(dispatch_ref['path'])
    manifest=put('SOURCE_MANIFEST.json',{'plan':authority_ref,'run_id':p['name'],'label':'SOURCE',
        'files':[{'path':k,'sha256':v}for k,v in required.items()]})
    physical=put('SOURCE_RECEIPT.json',{'plan':authority_ref,'run_id':p['name'],'label':'SOURCE','manifest_sha256':manifest['sha256'],
        'members_verified':len(required),'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True})
    gate['SOURCE_backup']={'receipt':physical,'manifest':manifest}
    policy['current_work']={'direction_low_adverse_work':{'joint_state_path_candidate':{'training_campaign':{'jobs':jobs}}}}
    policy_path,digest=write_plan(repo/'NEXT_RUN_POLICY.json',policy)
    bound={'policy':{'path':policy_path,'sha256':digest},'live_runtime':{**p['metadata']['runtime'],'observed_utc':'live'}}
    return (Path(path),p),binding,bound


class TestJointWarmColdExecution:
    @pytest.mark.parametrize('role',['warm','cold'])
    def test_exact_joint_mechanics_counts_own_inputs_and_existing_guard_profile(self,tmp_path,monkeypatch,role):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);path,p=joint_training_case(tmp_path,role);path,sha=write_plan(path,p)
        assert owner.is_training(p)and owner.is_joint_training(p)and not owner.is_first_side(p)
        assert owner.launch_facts(path,sha)==owner.training_launch_facts(path,sha)
        assert len(p['inputs'])==(18 if role=='warm'else 24)and len(p['output_names'])==(7 if role=='warm'else 5)
        assert owner.physical_io(p)['total_payload_opens']==(11 if role=='warm'else 13)
        assert p['limits']['target_arrays_decoded']==19 and p['limits']['feature_arrays_decoded']==27
        assert p['limits']['NN_forwards']==(3 if role=='warm'else 1)and p['limits']['forward_rows']==(214 if role=='warm'else 22)
        assert p['limits']['optimizer_updates']==(2 if role=='warm'else 1)and p['limits']['model_fits']==0
        proof=training_invoke((Path(path),p),preflight=True)
        assert proof['preflight']and not proof['training_authority_granted']and not proof['scientific_fit_authority_granted']

    @pytest.mark.parametrize('fault',['schema','name','scope','INITIALweights','data','initial','recipe','model','role','authority','count','resources'])
    def test_joint_training_cannot_alias_consumed_plans_or_change_math_and_authority(self,tmp_path,monkeypatch,fault):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);path,p=joint_training_case(tmp_path,'warm')
        if fault=='schema':p['schema_version']=owner.TRAINING_SCHEMA
        elif fault=='name':p['name']=owner.FIRST_SIDE_NAMES['warm']
        elif fault=='scope':p['inputs']['scope_authorization']=owner.JOINT_SCOPE
        elif fault=='INITIALweights':p['inputs']['INITIAL_checkpoint']={'path':str(tmp_path/'INITIAL.pt'),'sha256':'f'*64}
        elif fault=='data':p['inputs']['target_arrays']['sha256']='f'*64
        elif fault=='initial':p['inputs']['recipe_reference']['sha256']='f'*64
        elif fault=='recipe':p['recipe']['seed']+=1
        elif fault=='model':p['metadata']['model_contract']['contract_sha256']='f'*64
        elif fault=='role':p['role']='scientific'
        elif fault=='authority':p['scientific_fit_authorized']=True
        elif fault=='count':p['limits']['model_constructions']=True
        else:p['execution']['numerical_threads']=1
        path,sha=write_plan(path,p)
        with pytest.raises(ValueError):owner.launch_facts(path,sha)

    def test_joint_COLD_accepts_only_own_WARM_checkpoint_path(self,tmp_path,monkeypatch):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);path,p=joint_training_case(tmp_path,'cold')
        p['inputs']['restore_checkpoint']['path']=str(tmp_path/'INITIAL.pt');path,sha=write_plan(path,p)
        with pytest.raises(ValueError,match='OWN_WARM_RESTORE_PATHS'):owner.training_launch_facts(path,sha)

    @pytest.mark.parametrize('first,tail',[(False,False),(False,True),(True,False),(True,True)])
    def test_global_support_controls_whole_update_and_probe_without_tail_renormalization(self,tmp_path,monkeypatch,first,tail):
        monkeypatch.setattr(owner,'EVIDENCE',tmp_path);_,p=joint_training_case(tmp_path,'warm');s=p['metadata']['batch_support']
        for index,known in((0,first),(-1,tail)):
            if not known:
                for rows in s['state_known_counts_by_batch'].values():rows[index]=[0]*5
                s['continuous_known_counts_by_batch'][index]=[[0]*7 for _ in range(5)]
                s['any_known_by_batch'][index]=False
        s['all_batches_any_known']=all(s['any_known_by_batch'])
        warm=owner.joint_training_limits('warm',s);cold=owner.joint_training_limits('cold',s)
        assert warm['optimizer_updates']==int(first)+int(tail)and warm['backward_calls']==int(first)*2+int(tail)
        assert warm['all_null_batches']==2-int(first)-int(tail)and warm['direct_loss_autograd_calls']==int(first)
        assert cold['optimizer_updates']==int(tail)and cold['backward_calls']==int(tail)and cold['forward_rows']==22

    def test_joint_reboot_uses_separate_SOURCE_authority_and_exact_new_context(self,tmp_path,monkeypatch):
        case,binding,bound=joint_reboot_case(tmp_path,monkeypatch)
        proof=owner.require_first_side_physical_reboot(case[1],binding,bound)
        assert proof['scope_authorization']==owner.JOINT_PHYSICAL_REBOOT_SCOPE and proof['plan']==binding
        assert proof['physical_windows_boot_id']==52 and proof['one_job_only']
        def attach(meta):meta.update(bound)
        actual=training_invoke(case,meta_change=attach)
        assert actual['physical_reboot']==proof and actual['training_authority_granted']and actual['bounded_update_authority_granted']
        assert actual['scientific_fit_authority_granted']is False

    @pytest.mark.parametrize('fault',['same_boot','same_wsl','bool_boot','unknown','child_boot','target','force','retry','bool_dispatch',
        'power','receipt_schema','receipt_plan','numerics','unqualified_helper','backup_schema','backup_plan','backup_role',
        'backup_source','backup_operator','missing_execution_plan','missing_reboot_dependency'])
    def test_joint_reboot_fails_closed_on_boot_lineage_authority_or_SOURCE_gap(self,tmp_path,monkeypatch,fault):
        case,binding,bound=joint_reboot_case(tmp_path,monkeypatch,fault=fault)
        with pytest.raises(ValueError):owner.require_first_side_physical_reboot(case[1],binding,bound)

    @pytest.mark.parametrize('old_boot',[52,53])
    def test_joint_COLD_cannot_reuse_WARM_physical_boot(self,tmp_path,monkeypatch,old_boot):
        case,binding,bound=joint_reboot_case(tmp_path,monkeypatch,prior_boot=old_boot)
        with pytest.raises(ValueError,match='BOOT_NOT_REUSED'):owner.require_first_side_physical_reboot(case[1],binding,bound)

    def test_joint_COLD_accepts_strictly_newer_physical_boot(self,tmp_path,monkeypatch):
        case,binding,bound=joint_reboot_case(tmp_path,monkeypatch,prior_boot=51)
        assert owner.require_first_side_physical_reboot(case[1],binding,bound)['physical_windows_boot_id']==52
