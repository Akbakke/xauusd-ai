"""Synthetic exact admission boundaries; no project payload or model construction."""
import copy
from pathlib import Path

import pytest

from gx1.contracts import native_m5_first_hit_opportunity_execution_v1 as e


# Actual immutable_math_owners string-map ABI from signed TRAIN scope d349ffa1.
DYNAMIC_MATH_OWNERS = {'gx1/contracts/market_state_native_m5_targets_v1.py': 'dd501928af3c0ef35e25e1a377eedd3b735a065fcd7a5911896a6abae012d605', 'gx1/contracts/market_state_ta_integrated_objective_v1.py': '01d3be6ce5d865f61d87bb0120b46a6825c15ca25f1a29f15d400bfca0171c31', 'gx1/contracts/native_m5_low_adverse_targets_v1.py': '24d9412d5299a89c8dfb2a24f9e1c10b3eac2efb0fe56145f13906c8ba6aeb25', 'gx1/models/native_m5_low_adverse_mean_v1.py': '838aa01859e77208205bfae835de9469378d9d321ba89b374dd88620704b5163'}

@pytest.fixture
def campaign(tmp_path, monkeypatch):
    repo = tmp_path / 'repo'; runs = tmp_path / 'runs'
    repo.mkdir(); runs.mkdir()
    monkeypatch.setattr(e, 'REPO', repo)
    monkeypatch.setattr(e, 'EVIDENCE', runs)
    scope = tmp_path / 'scope.json'; scope.write_text('{}')
    monkeypatch.setattr(e, 'DYNAMIC_SCOPE', {'path': str(scope), 'sha256': 'a'*64})
    # Existing joint-support arithmetic has separate qualified tests. These tests
    # isolate the new role/IO/environment admission surface.
    monkeypatch.setattr(e, 'joint_batch_support', lambda value: value)
    required = {e.WORKER, 'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py',
        'gx1/contracts/market_state_native_m5_targets_v1.py',
        'gx1/models/native_m5_low_adverse_mean_v1.py',
        'gx1/contracts/market_state_ta_integrated_objective_v1.py',
        'gx1/audit/native_ta_feature_evidence_v1.py',
        'gx1/contracts/native_m5_direction_io_firewall_v1.py', 'scripts/gx1_capped_run.sh'}

    def make(role):
        keys = e.DYNAMIC_DATA_INPUTS if role == 'data' else e.DYNAMIC_INITIAL_INPUTS
        binary = {'target_arrays', 'failed_target_arrays', 'failed_state_tape'} if role == 'data' else {
            'feature_archive', 'target_arrays', 'dynamic_target_arrays'}
        inputs = {}
        for key in keys:
            path = tmp_path / (key + ('.npz' if key in binary else '.json'))
            path.write_bytes(b'not-a-payload-fixture')
            inputs[key] = {'path': str(path), 'sha256': 'b'*64}
        inputs['scope_authorization'] = copy.deepcopy(e.DYNAMIC_SCOPE)
        name = e.DYNAMIC_NAMES[role]
        plan = {'schema_version': e.DYNAMIC_SCHEMA, 'model_function': e.DYNAMIC_MODEL_FUNCTION,
            'kind': e.DYNAMIC_MODEL_FUNCTION, 'role': role, 'name': name, 'stage': name.lower(),
            'profile': e.DYNAMIC_MODEL_FUNCTION+'_'+role+'_v1',
            'output_root': str(runs/name), 'max_invocations': 1, 'inputs': inputs,
            'source_owners': {k: 'c'*64 for k in required}, 'source_owner_count': len(required),
            'operator': {'path': str(repo/e.WORKER), 'sha256': 'c'*64},
            'source_qualification': {'path': str(runs/'q.json'), 'sha256': 'd'*64},
            'execution': e.dynamic_execution_profile(role), 'limits': e.dynamic_role_limits(role),
            'output_names': e.dynamic_output_names(role), 'recipe': copy.deepcopy(e.RECIPE),
            'architecture': {'test_only': True}, 'metadata': {'batch_support': {'test_only': True}}}
        if role == 'initial':
            plan['metadata'].update(model_contract={'model_function': e.DYNAMIC_MODEL_FUNCTION,
                'contract_sha256': 'e'*64}, runtime={'test_runtime': 'same'})
        for k in ('training_authorized', 'scientific_fit_authorized',
                'bounded_optimizer_updates_authorized', 'TEST_authorized', 'run_authority',
                'M1_used', 'GC_used', 'TEST_read_allowed',
                'Entry_Exit_broker_orders_spending_promotion_authority'):
            plan[k] = False
        plan['physical_io'] = e.dynamic_physical_io(plan)
        path = runs/(name+'_PLAN.json'); path.write_text('{}')
        monkeypatch.setattr(e, 'read_plan', lambda p, digest: copy.deepcopy(plan))
        return path, plan

    return make


@pytest.mark.parametrize('role,opens', [('data', 7), ('initial', 15)])
def test_only_exact_fresh_data_initial_metadata_is_accepted(campaign, role, opens):
    path, p = campaign(role)
    facts = e.dynamic_launch_facts(path, 'a'*64)
    assert facts['role'] == role and p['physical_io']['total_payload_opens'] == opens
    assert not Path(p['output_root']).exists()
    assert p['limits']['optimizer_updates'] == 0


@pytest.mark.parametrize('corrupt', ['scope', 'input_role', 'operator', 'recipe',
                                   'role', 'limits_type', 'outputs', 'old_model'])
def test_misbound_or_expanded_plan_is_rejected(campaign, corrupt):
    path, p = campaign('initial')
    if corrupt == 'scope': p['inputs']['scope_authorization']['sha256'] = 'f'*64
    elif corrupt == 'input_role': p['inputs']['extra_future_mask'] = p['inputs']['native_manifest']
    elif corrupt == 'operator': p['operator']['sha256'] = 'f'*64
    elif corrupt == 'recipe': p['recipe']['passes'] = 2
    elif corrupt == 'role': p['role'] = 'scientific'
    elif corrupt == 'limits_type': p['limits']['optimizer_updates'] = False
    elif corrupt == 'outputs': p['output_names'].append('unbound.pt')
    else: p['metadata']['model_contract']['model_function'] = 'native_m5_joint_state_path'
    with pytest.raises(ValueError):
        e.dynamic_launch_facts(path, 'a'*64)


@pytest.mark.parametrize('flag', ['training_authorized', 'bounded_optimizer_updates_authorized',
                                'scientific_fit_authorized', 'TEST_authorized'])
def test_no_update_or_test_authority_can_hide_in_zero_update_plan(campaign, flag):
    path, p = campaign('data'); p[flag] = True
    with pytest.raises(ValueError): e.dynamic_launch_facts(path, 'a'*64)


def test_consumed_root_and_collapsed_binary_lineage_are_rejected(campaign):
    path, p = campaign('data')
    p['inputs']['failed_target_arrays'] = p['inputs']['target_arrays']
    with pytest.raises(ValueError): e.dynamic_launch_facts(path, 'a'*64)
    path, p = campaign('data'); Path(p['output_root']).mkdir()
    with pytest.raises(ValueError): e.dynamic_launch_facts(path, 'a'*64)


def _bound(path, p, preflight=True):
    return {'plan': {'path': str(path), 'sha256': 'a'*64}, 'plan_value': copy.deepcopy(p),
        'preflight': preflight, 'output_root': p['output_root'],
        'policy': {'path': '/tmp/policy.json', 'sha256': 'f'*64},
        'documents': {}, 'payload_guard': {'physical_payload_opens': {}},
        'live_runtime': copy.deepcopy(p['metadata'].get('runtime', {}))}


def test_cpu_preflight_requires_exact_caps_and_never_grants_training(campaign, monkeypatch):
    path, p = campaign('data'); b = _bound(path, p)
    monkeypatch.setattr(e.guards, 'require_capped_cpu_audit_execution', lambda: {'scope': 'synthetic'})
    monkeypatch.setattr(e.guards, 'require_capped_lock_ancestry', lambda: {'lock': 'synthetic'})
    monkeypatch.setattr(e, 'require_first_side_data_kernel', lambda proof: proof)
    env = {e.PREFIX: 'true', e.PREFIX+'_ROLE': 'data', e.PREFIX+'_PLAN_JSON': str(path),
        e.PREFIX+'_PLAN_SHA256': 'a'*64, 'GX1_CAPPED_CLASS': 'audit',
        'GX1_TRAINER_EXECUTION_MODE': 'canonical', 'GX1_TRAINER_MAX_WALL_SECONDS': '600',
        'GX1_TRAINER_MODEL_MAX_WALL_SECONDS': '570'}
    args = [str(e.REPO/e.WORKER), '--plan-json', str(path), '--plan-sha256', 'a'*64, '--preflight']
    kwargs = dict(bound_metadata=b, environ=env, argv=args,
        executable=e.REPO/'.venv/bin/python', cwd=e.REPO)
    proof = e.require_dynamic_execution(path, 'a'*64, 'data', **kwargs)
    assert proof['preflight'] and not proof['training_authority_granted']
    assert not Path(p['output_root']).exists()
    env['GX1_CAPPED_CLASS'] = 'trainer'
    with pytest.raises(ValueError): e.require_dynamic_execution(path, 'a'*64, 'data', **kwargs)


def test_guarded_initial_requires_signed_actual_200W_and_zero_preclaim_payload(campaign):
    path, p = campaign('initial'); b = _bound(path, p)
    env = e.environment_binding(path, 'a'*64, 'initial', p['execution'])
    args = [str(e.REPO/e.WORKER), '--plan-json', str(path), '--plan-sha256', 'a'*64, '--preflight']
    kwargs = dict(bound_metadata=b, environ=env, argv=args, executable=e.REPO/'.venv/bin/python',
        cwd=e.REPO, trainer_check=lambda: {'guard': 'synthetic'},
        power_check=lambda _: {'exact_power_verified_before_NN': True, 'target_power_limit_w': 200})
    proof = e.require_dynamic_execution(path, 'a'*64, 'initial', **kwargs)
    assert not proof['initial_baseline_authority_granted'] and not proof['training_authority_granted']
    kwargs['power_check'] = lambda _: {'exact_power_verified_before_NN': True, 'target_power_limit_w': 250}
    with pytest.raises(ValueError): e.require_dynamic_execution(path, 'a'*64, 'initial', **kwargs)
    kwargs['power_check'] = lambda _: {'exact_power_verified_before_NN': True, 'target_power_limit_w': 200}
    b['payload_guard']['physical_payload_opens'] = {'/tmp/forbidden.npz': 1}
    with pytest.raises(ValueError): e.require_dynamic_execution(path, 'a'*64, 'initial', **kwargs)


def test_recovery_never_rebuilds_or_republishes_genuine_targets(campaign):
    path, p = campaign('data')
    assert e.dynamic_launch_facts(path, 'a'*64)['name'].endswith('_002')
    for key in ('raw_archive_decodes', 'raw_arrays_decoded', 'state_tape_builds',
                'dynamic_projection_calls', 'target_archive_writes',
                'target_archive_readbacks', 'target_prepublication_validations',
                'target_arrays_readback', 'output_payload_SHA_checks'):
        assert p['limits'][key] == 0
    assert p['limits']['failed_target_archive_decodes'] == 1
    assert p['limits']['failed_target_arrays_decoded'] == 25
    assert len(p['inputs']) == 16
    assert all(n.endswith('.json') for n in p['output_names'])
    assert set(p['physical_io']['per_path_open_counts']) == {
        p['inputs'][k]['path'] for k in ('target_arrays', 'failed_target_arrays', 'failed_state_tape')}
    p['name'] = e.DYNAMIC_FAILED_DATA_NAME
    with pytest.raises(ValueError):
        e.dynamic_launch_facts(e.EVIDENCE/(e.DYNAMIC_FAILED_DATA_NAME+'_PLAN.json'), 'a'*64)


@pytest.fixture
def training_campaign(tmp_path,monkeypatch):
    repo=tmp_path/'repo';runs=tmp_path/'runs';repo.mkdir();runs.mkdir()
    monkeypatch.setattr(e,'REPO',repo);monkeypatch.setattr(e,'EVIDENCE',runs)
    def file(name,suffix='.json'):
        path=runs/(name+suffix);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'metadata-fixture')
        return {'path':str(path),'sha256':'a'*64}
    data_scope=file('DATA_SCOPE');training_scope=file('TRAIN_SCOPE')
    monkeypatch.setattr(e,'DYNAMIC_SCOPE',data_scope);monkeypatch.setattr(e,'DYNAMIC_TRAINING_SCOPE',training_scope)
    recipe=file('M5_JOINT_STATE_PATH_INITIAL_20261208_001_PLAN')
    monkeypatch.setattr(e,'DYNAMIC_RECIPE_REFERENCE',recipe)
    monkeypatch.setattr(e,'joint_batch_support',lambda value:value)
    required={e.WORKER,'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py',
        'gx1/contracts/market_state_native_m5_targets_v1.py','gx1/contracts/native_m5_low_adverse_targets_v1.py',
        'gx1/contracts/market_state_ta_integrated_objective_v1.py','gx1/models/native_m5_low_adverse_mean_v1.py',
        'gx1/audit/native_ta_feature_evidence_v1.py','gx1/audit/native_future_state_training_v1.py',
        'gx1/audit/qualify_native_m5_full_gc_direction_v1.py','gx1/contracts/native_m5_direction_io_firewall_v1.py',
        'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh'}
    owners={key:'b'*64 for key in required};owners.update(DYNAMIC_MATH_OWNERS);support={'any_known_by_batch':[True]*3694}
    def make(role):
        keys=e.DYNAMIC_TRAINING_CORE_INPUTS|(e.DYNAMIC_TRAINING_COLD_INPUTS if role=='cold'else e.DYNAMIC_TRAINING_SCI_INPUTS if role=='scientific'else set())
        binary={'feature_archive','target_arrays','dynamic_target_arrays','initial_prediction'}|({'warm_checkpoint'}if role=='cold'else set())
        inputs={key:file(key,'.pt'if key=='warm_checkpoint'else'.npz'if key in binary else'.json')for key in keys}
        inputs.update(scope_authorization=training_scope,data_scope_authorization=data_scope,recipe_reference=recipe)
        initial=e.DYNAMIC_NAMES['initial'];warm=e.DYNAMIC_TRAINING_NAMES['warm'];cold=e.DYNAMIC_TRAINING_NAMES['cold']
        fixed={'initial_plan':(initial+'_PLAN','.json'),'initial_result':(initial+'/RESULT','.json'),
            'initial_terminal':(initial+'/TERMINAL','.json'),'initial_prediction':(initial+'/INITIAL_PREDICTIONS','.npz')}
        if role in('cold','scientific'):fixed.update(warm_plan=(warm+'_PLAN','.json'),warm_result=(warm+'/RESULT','.json'),warm_terminal=(warm+'/TERMINAL','.json'))
        if role=='cold':fixed['warm_checkpoint']=(warm+'/CURSOR001','.pt')
        if role=='scientific':fixed.update(cold_plan=(cold+'_PLAN','.json'),cold_result=(cold+'/RESULT','.json'),cold_terminal=(cold+'/TERMINAL','.json'))
        for key,(name,suffix)in fixed.items():inputs[key]=file(name,suffix)
        scope={'schema':e.DYNAMIC_TRAINING_SCHEMA,'model_function':e.DYNAMIC_MODEL_FUNCTION,'roles':['warm','cold','scientific'],
            'names':e.DYNAMIC_TRAINING_NAMES,'data_scope_authorization':data_scope,'source_preparation_authorized':True,
            'own_INITIAL':{'name':initial,'role':'initial','actual_references_required_at_plan_admission':True},
            'data':{'result':inputs['data_result'],'terminal':inputs['data_terminal']},'immutable_math_owners':copy.deepcopy(DYNAMIC_MATH_OWNERS),
            'recipe':copy.deepcopy(e.RECIPE),'architecture':{'test_only':True},'model_contract_sha256':'c'*64,'global_TRAIN_M':14925463,
            **dict.fromkeys(('execution_authorized','genuine_payload_reads_authorized','genuine_native_model_or_optimizer_work_authorized','training_authorized','TEST_authorized'),False)}
        monkeypatch.setattr(e,'_first_side_reboot_read',lambda *a,**k:scope)
        name=e.DYNAMIC_TRAINING_NAMES[role]
        plan={'schema_version':e.DYNAMIC_TRAINING_SCHEMA,'model_function':e.DYNAMIC_MODEL_FUNCTION,'kind':e.DYNAMIC_MODEL_FUNCTION,
            'role':role,'name':name,'stage':name.lower(),'profile':e.DYNAMIC_MODEL_FUNCTION+'_training_cuda_v1',
            'output_root':str(runs/name),'max_invocations':1,'inputs':inputs,'source_owners':owners,'source_owner_count':len(owners),
            'operator':{'path':str(repo/e.WORKER),'sha256':'b'*64},'source_qualification':file('Q'),
            'metadata':{'batch_support':copy.deepcopy(support),'model_contract':{'model_function':e.DYNAMIC_MODEL_FUNCTION,
                'contract_sha256':'c'*64,'dynamic_fit_statistics':{'global_TRAIN_M':14925463}},'runtime':{'test':'same','observed_utc':'old'}},
            'recipe':copy.deepcopy(e.RECIPE),'architecture':scope['architecture'],'execution':e.training_execution_profile(role),
            'limits':e.dynamic_training_limits(role,support),'output_names':e.dynamic_training_output_names(role),
            'training_authorized':True,'bounded_optimizer_updates_authorized':role!='scientific','scientific_fit_authorized':role=='scientific',
            **dict.fromkeys(('TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed',
                'Entry_Exit_broker_orders_spending_promotion_authority'),False)}
        plan['physical_io']=e.dynamic_training_physical_io(plan)
        path=runs/(name+'_PLAN.json');path.write_text('{}')
        monkeypatch.setattr(e,'read_plan',lambda *a:copy.deepcopy(plan))
        return path,plan
    return make


@pytest.mark.parametrize('role,inputs,opens,updates',[('warm',23,17,2),('cold',27,19,1),('scientific',29,46,3694)])
def test_dynamic_training_exact_counts_IO_and_core23_roles(training_campaign,role,inputs,opens,updates):
    path,p=training_campaign(role);facts=e.dynamic_training_launch_facts(path,'a'*64)
    assert facts['role']==role and len(p['inputs'])==inputs
    assert p['physical_io']['total_payload_opens']==opens and p['limits']['optimizer_updates']==updates
    assert p['limits']['target_arrays_decoded']==19 and p['limits']['dynamic_target_arrays_decoded']==25
    assert p['limits']['initial_prediction_arrays_decoded']==11 and p['limits']['base_statistics_refits']==0
    assert p['limits']['score_calls']==(4 if role=='scientific'else 0)
    assert e.launch_facts(path,'a'*64)==facts and e.physical_io(p)==p['physical_io']
    assert e.is_training(p)and not Path(p['output_root']).exists()


def test_dynamic_training_scope_binds_actual_SHA_string_math_map(training_campaign):
    path,p=training_campaign('warm')
    assert all(type(v)is str for v in DYNAMIC_MATH_OWNERS.values())
    assert e.dynamic_training_launch_facts(path,'a'*64)['role']=='warm'
    p['source_owners'][next(iter(DYNAMIC_MATH_OWNERS))]='0'*64
    with pytest.raises(ValueError,match='DYNAMIC_TRAINING_QUALIFIED_OWNER_CLOSURE'):
        e.dynamic_training_launch_facts(path,'a'*64)


@pytest.mark.parametrize('fault',['wrong_initial001','scope','data_scope','INITIAL_weight','SCI_weight','collapsed_ref',
    'bad_recipe','bad_M','bad_roleflag','bool_count','stale_root','training_order','unknown_batch'])
def test_dynamic_training_rejects_scope_weights_axis_alias_and_extra_authority(training_campaign,fault):
    path,p=training_campaign('scientific')
    if fault=='wrong_initial001':
        initial_path=p['inputs']['initial_plan']['path']
        p['inputs']['initial_plan']['path']=initial_path.replace(e.DYNAMIC_NAMES['initial'],'M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261208_001')
        assert p['inputs']['initial_plan']['path']!=initial_path
    elif fault=='scope':p['inputs']['scope_authorization']=p['inputs']['data_scope_authorization']
    elif fault=='data_scope':p['inputs']['data_scope_authorization']={**e.DYNAMIC_SCOPE,'sha256':'f'*64}
    elif fault in('INITIAL_weight','SCI_weight'):p['inputs']['weights']=p['inputs']['feature_archive']
    elif fault=='collapsed_ref':p['inputs']['initial_prediction']=p['inputs']['dynamic_target_arrays']
    elif fault=='bad_recipe':p['recipe']['passes']=2
    elif fault=='bad_M':p['metadata']['model_contract']['dynamic_fit_statistics']['global_TRAIN_M']-=1
    elif fault=='bad_roleflag':p['bounded_optimizer_updates_authorized']=True
    elif fault=='bool_count':p['limits']['model_fits']=True
    elif fault=='stale_root':Path(p['output_root']).mkdir()
    elif fault=='training_order':p['training_order_identity']={}
    elif fault=='unknown_batch':p['metadata']['batch_support']['any_known_by_batch'][0]=False
    with pytest.raises(ValueError):e.dynamic_training_launch_facts(path,'a'*64)


@pytest.mark.parametrize('preflight',[False,True])
def test_dynamic_reuses_all_existing_signed_runtime_CLI_caps_and_requires_own_reboot(training_campaign,monkeypatch,preflight):
    path,p=training_campaign('warm');b=_bound(path,p,preflight);calls=[]
    env=e.training_environment_binding(path,'a'*64,'warm',p['execution'])
    args=[str(e.REPO/e.WORKER),'--plan-json',str(path),'--plan-sha256','a'*64]+(['--preflight']if preflight else[])
    monkeypatch.setattr(e,'require_dynamic_physical_reboot',lambda *a:(calls.append('dynamic_reboot')or{'own':'proof'}))
    monkeypatch.setattr(e,'require_first_side_physical_reboot',lambda *a:pytest.fail('dynamic optimizer used legacy reboot proof'))
    kwargs=dict(bound_metadata=b,environ=env,argv=args,executable=e.REPO/'.venv/bin/python',cwd=e.REPO,
        trainer_check=lambda:(calls.append('guard')or{}),
        power_check=lambda _:(calls.append('signed_NVML200')or{'exact_power_verified_before_NN':True,'target_power_limit_w':200}))
    proof=e.require_dynamic_training_execution(path,'a'*64,'warm',**kwargs)
    assert calls==(['guard','signed_NVML200']if preflight else['dynamic_reboot','guard','signed_NVML200'])
    assert proof['training_authority_granted']is(not preflight)
    assert ('physical_reboot'in proof)is(not preflight)
    kwargs['power_check']=lambda _:{'exact_power_verified_before_NN':True,'target_power_limit_w':250}
    with pytest.raises(ValueError):e.require_dynamic_training_execution(path,'a'*64,'warm',**kwargs)
    kwargs['power_check']=lambda _:{'exact_power_verified_before_NN':True,'target_power_limit_w':200}
    b['payload_guard']['physical_payload_opens']={'forbidden.npz':1}
    with pytest.raises(ValueError,match='DYNAMIC_TRAINING_ZERO_PRECLAIM_PAYLOAD'):
        e.require_dynamic_training_execution(path,'a'*64,'warm',**kwargs)


@pytest.mark.parametrize('retired',['M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261208_001',
    'M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261209_002'])
def test_retired_or_consumed_INITIAL_is_not_new_INITIAL003(campaign,retired):
    path,p=campaign('initial')
    assert p['name']=='M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261209_003'
    p.update(name=retired,stage=retired.lower(),output_root=str(e.EVIDENCE/retired))
    with pytest.raises(ValueError):e.dynamic_launch_facts(e.EVIDENCE/(retired+'_PLAN.json'),'a'*64)


def dynamic_reboot_case(tmp_path,monkeypatch,*,fault=None,prior_boot=None):
    import hashlib
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(e,'REPO',repo)
    documents={};catalog=[]
    def put(name,value):
        binding={'path':str(tmp_path/name),'sha256':hashlib.sha256(name.encode()).hexdigest()}
        documents[binding['path']]=copy.deepcopy(value);catalog.append(binding);return binding
    helper={'path':str(tmp_path/'dynamic_reboot.py'),'sha256':'1'*64}
    backup={'path':str(tmp_path/'dynamic_backup.py'),'sha256':'2'*64}
    collector={'path':str(tmp_path/'collector.py'),'sha256':'3'*64}
    role='cold'if prior_boot is not None else'warm';name=e.DYNAMIC_TRAINING_NAMES[role]
    plan={'schema_version':e.DYNAMIC_TRAINING_SCHEMA,'model_function':e.DYNAMIC_MODEL_FUNCTION,'role':role,'name':name,
        'stage':name.lower(),'source_commit':'a'*40,'source_owners':copy.deepcopy(DYNAMIC_MATH_OWNERS)}
    before={'physical_windows_boot_id':51,'windows_boot_utc':'2026-12-09T00:00:00.000000Z','wsl_boot_id':'11111111-1111-1111-1111-111111111111'}
    after={'physical_windows_boot_id':52,'windows_boot_utc':'2026-12-09T01:00:00.000000Z','wsl_boot_id':'22222222-2222-2222-2222-222222222222'}
    if fault=='same_windows':after['physical_windows_boot_id']=51
    elif fault=='same_wsl':after['wsl_boot_id']=before['wsl_boot_id']
    elif fault=='bool_boot':after['physical_windows_boot_id']=True
    live={'observed_utc':'live','physical_windows_boot_id':after['physical_windows_boot_id'],'wsl_boot_id':after['wsl_boot_id'],
        'source_commit':plan['source_commit'],'gpu':{'uuid':'GPU-synthetic'},'cuda_initialized':False,'no_model_or_checkpoint_opened':True}
    plan['metadata']={'runtime':live}
    q=put('Q.json',{'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':plan['source_commit'],
        'scope_authorization':e.DYNAMIC_TRAINING_SCOPE,'source_owner_scopes':{e.DYNAMIC_TRAINING_SCHEMA:plan['source_owners']},
        'private_operators':{'physical_reboot_operator':helper,'backup_operator':backup}})
    plan['source_qualification']=q;binding=put('PLAN.json',plan)
    names={'initial':e.DYNAMIC_NAMES['initial'],**e.DYNAMIC_TRAINING_NAMES}
    scope=put('SCOPE.json',{'schema_version':'gx1_dynamic_state_transition_physical_reboot_source_scope_v1',
        'source_preparation_authorized':True,'physical_reboot_already_user_authorized':False,'execution_authorized':False,'TEST_authorized':False,
        'actual_reboot_or_training_authority_granted_by_this_scope':False,'private_helper_authorized':helper['path'],
        'private_backup_operator_authorized':backup['path'],'immutable_owners':{'model.py':{'path':'model.py','sha256':'b'*64}},
        'training_scope':e.DYNAMIC_TRAINING_SCOPE,'data_scope':e.DYNAMIC_SCOPE,'model_function':e.DYNAMIC_MODEL_FUNCTION,
        'roles':['initial','warm','cold','scientific'],'names':names,'training_authorized':False,
        'receipt_schema':e.DYNAMIC_REBOOT_SCHEMA,'backup_authority_schema':'gx1_dynamic_state_transition_campaign_physical_backup_v1'})
    monkeypatch.setattr(e,'DYNAMIC_PHYSICAL_REBOOT_SCOPE',scope)
    configuration=put('CONFIGURATION.json',{'schema_version':'gx1_dynamic_state_transition_physical_reboot_configuration_v1',
        'physical_reboot_authorized':fault!='dispatch_not_authorized','scope_authorization':scope,'role':role,'target_name':name,
        'source_commit':plan['source_commit'],'source_qualification':q,'helper_source':helper});observation=put('OBSERVATION.json',{})
    common={'role':role,'target_name':name,'source_commit':plan['source_commit'],'scope_authorization':scope,
        'source_qualification':q,'helper_source':helper,'configuration':configuration}
    pre={**common,'readiness_clearance':True,'unknowns':[],'boot':before,'collector_source':collector,
        'observation':observation,'initial_maintenance_pending_exception':False}
    post={**common,'readiness_clearance':True,'unknowns':[],'boot':after,'collector_source':collector,
        'observation':observation,'initial_maintenance_pending_exception':False}
    if fault=='unknown_work':pre['unknowns']=['active_app_UNKNOWN']
    elif fault=='initial_exception':pre['initial_maintenance_pending_exception']=True
    pre_ref=put('PRE.json',pre);post_ref=put('POST.json',post);command=['shutdown.exe','/r','/t','0']
    intent=put('INTENT.json',{**common,'pre_inspection':pre_ref,'command':command})
    dispatch={**common,'intent':intent,'pre_inspection':pre_ref,'before':before,'command':command,
        'physical_reboots_dispatched':1,'force':False,'retry_authorized':False,'returncode':0}
    if fault=='force':dispatch['force']=True
    elif fault=='retry':dispatch['retry_authorized']=True
    dispatch_ref=put('DISPATCH.json',dispatch)
    power={'exact_power_verified_before_NN':True,'target_power_limit_w':200,'gpu_uuid':'GPU-synthetic'}
    if fault=='power':power['target_power_limit_w']=250
    proof=put('POSTBOOT.json',{'runtime':live,'windows_boot_utc':after['windows_boot_utc'],'power_proof':power})
    receipt=put('REBOOT.json',{'schema_version':e.DYNAMIC_REBOOT_SCHEMA,'status':'PASS_NEW_PHYSICAL_BOOT_QUALIFIED','role':role,
        'plan':binding,'source_commit':plan['source_commit'],'source_qualification':q,'scope_authorization':scope,
        'before':before,'after':after,'pre_inspection':pre_ref,'dispatch':dispatch_ref,'post_inspection':post_ref,
        'postboot_proof':proof,'training_authority':False})
    if fault=='wrong_role':documents[receipt['path']]['role']='scientific'
    authority=put('BACKUP_PLAN.json',{'schema_version':'gx1_dynamic_state_transition_campaign_physical_backup_v1',
        'execution_plan':binding,'role':role,'name':name,'run_id':name,'model_function':e.DYNAMIC_MODEL_FUNCTION,
        'source_commit':plan['source_commit'],'source_qualification':q,'scope_authorization':e.DYNAMIC_TRAINING_SCOPE,
        'physical_reboot_scope':scope,'backup_operator':backup})
    if fault=='backup_authority':documents[authority['path']]['model_function']='old_joint'
    gate={'status':'ADMITTED_ONE_USE','execution_authorized':True,'plan':binding,'physical_reboot_scope':scope,'physical_reboot':receipt,
        'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':1}
    jobs={role:{'plan':binding,'stage':plan['stage']}};policy={plan['stage']:gate}
    if prior_boot is not None:
        prior_plan=put('OLD_PLAN.json',{});prior=put('OLD_REBOOT.json',{'schema_version':e.DYNAMIC_REBOOT_SCHEMA,
            'status':'PASS_NEW_PHYSICAL_BOOT_QUALIFIED','role':'warm','plan':prior_plan,'after':{**after,'physical_windows_boot_id':prior_boot}})
        policy['old_warm']={'plan':prior_plan,'physical_reboot':prior,'claimed_invocations':1,'completed_invocations':1}
        jobs['warm']={'plan':prior_plan,'stage':'old_warm'}
    training=e.DYNAMIC_TRAINING_SCOPE
    documents[training['path']]={'immutable_math_owners':copy.deepcopy(DYNAMIC_MATH_OWNERS)}
    if fault=='math_owner':documents[training['path']]['immutable_math_owners'][next(iter(DYNAMIC_MATH_OWNERS))]='0'*64
    required={r['path']:r['sha256']for r in catalog+[helper,backup,collector,training,e.DYNAMIC_SCOPE]}
    if fault=='missing_dependency':required.pop(dispatch_ref['path'])
    manifest=put('SOURCE_MANIFEST.json',{'plan':authority,'run_id':name,'label':'SOURCE','files':[{'path':p,'sha256':h}for p,h in required.items()]})
    physical=put('SOURCE_RECEIPT.json',{'plan':authority,'run_id':name,'label':'SOURCE','manifest_sha256':manifest['sha256'],
        'members_verified':len(required),'separate_mac_disk':True,'F_FULLFSYNC':fault!='physical_backup','independent_member_readback':True})
    gate['SOURCE_backup']={'manifest':manifest,'receipt':physical}
    policy['current_work']={'direction_low_adverse_work':{'dynamic_state_transition_work':{'training_campaign':{'jobs':jobs}}}}
    policyref={'path':str(repo/'NEXT_RUN_POLICY.json'),'sha256':'f'*64};documents[policyref['path']]=policy
    monkeypatch.setattr(e,'_first_side_reboot_read',lambda r,**kwargs:copy.deepcopy(documents[r['path']]))
    return plan,binding,{'policy':policyref,'live_runtime':live}


def test_dynamic_optimizer_reboot_has_distinct_scope_role_and_physical_SOURCE_authority(tmp_path,monkeypatch):
    plan,binding,bound=dynamic_reboot_case(tmp_path,monkeypatch)
    result=e.require_dynamic_physical_reboot(plan,binding,bound)
    assert result['plan']==binding and result['physical_windows_boot_id']==52 and result['one_job_only']is True


@pytest.mark.parametrize('fault',['same_windows','same_wsl','bool_boot','unknown_work','initial_exception','force','retry',
    'power','wrong_role','backup_authority','missing_dependency','physical_backup','dispatch_not_authorized'])
def test_dynamic_reboot_fails_closed_before_any_optimizer_work(tmp_path,monkeypatch,fault):
    plan,binding,bound=dynamic_reboot_case(tmp_path,monkeypatch,fault=fault)
    with pytest.raises(ValueError):e.require_dynamic_physical_reboot(plan,binding,bound)


def test_dynamic_optimizer_reboot_rejects_wrong_SHA_in_actual_string_math_scope(tmp_path,monkeypatch):
    plan,binding,bound=dynamic_reboot_case(tmp_path,monkeypatch,fault='math_owner')
    with pytest.raises(ValueError,match='DYNAMIC_PHYSICAL_REBOOT_SOURCE_ONLY_SCOPE_UNCHANGED_NUMERICS'):
        e.require_dynamic_physical_reboot(plan,binding,bound)


@pytest.mark.parametrize('prior_boot',[52,53])
def test_each_dynamic_optimizer_requires_a_new_physical_boot(tmp_path,monkeypatch,prior_boot):
    plan,binding,bound=dynamic_reboot_case(tmp_path,monkeypatch,prior_boot=prior_boot)
    with pytest.raises(ValueError,match='BOOT_NOT_REUSED'):e.require_dynamic_physical_reboot(plan,binding,bound)


def test_generic_training_entrypoint_cannot_bypass_dynamic_physical_reboot(training_campaign,monkeypatch):
    path,p=training_campaign('warm');b=_bound(path,p,False)
    def unavailable(*a):raise ValueError('own_dynamic_reboot_not_qualified')
    monkeypatch.setattr(e,'require_dynamic_physical_reboot',unavailable)
    kwargs=dict(bound_metadata=b,environ=e.training_environment_binding(path,'a'*64,'warm',p['execution']),
        argv=[str(e.REPO/e.WORKER),'--plan-json',str(path),'--plan-sha256','a'*64],
        executable=e.REPO/'.venv/bin/python',cwd=e.REPO,
        trainer_check=lambda:pytest.fail('guard passed missing own reboot'),
        power_check=lambda _:pytest.fail('power passed missing own reboot'))
    with pytest.raises(ValueError,match='own_dynamic_reboot_not_qualified'):
        e.require_training_execution(path,'a'*64,'warm',**kwargs)
    with pytest.raises(ValueError,match='own_dynamic_reboot_not_qualified'):
        e.require_execution(path,'a'*64,'warm',**kwargs)
