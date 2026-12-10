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


# Separate source-qualified direction-path DATA/INITIAL namespace. Fixtures are
# metadata only: fake archive bytes are never decoded or used as genuine proof.
@pytest.fixture
def direction_path_campaign(tmp_path,monkeypatch):
    repo=tmp_path/'repo';runs=tmp_path/'runs';repo.mkdir();runs.mkdir()
    monkeypatch.setattr(e,'REPO',repo);monkeypatch.setattr(e,'EVIDENCE',runs)
    def file(name,suffix='.json'):
        p=runs/(name+suffix);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'metadata-fixture')
        return {'path':str(p),'sha256':'a'*64}
    scope_ref=file('DIRECTION_PATH_SCOPE');monkeypatch.setattr(e,'DIRECTION_PATH_SCOPE',scope_ref)
    base_keys=e.DIRECTION_PATH_DATA_INPUTS-{'scope_authorization','state_tape','state_certificate'}
    base={key:file('qualified_'+key,'.npz'if key in('raw_tape','target_arrays')else'.json')for key in base_keys}
    base['scope_authorization']=file('historical_data_scope')
    feature={key:file('qualified_'+key,'.npz'if key=='feature_archive'else'.json')for key in('feature_archive','feature_snapshot')}
    scope={'schema':e.DIRECTION_PATH_SCHEMA,'model_function':e.DIRECTION_PATH_MODEL_FUNCTION,
        'roles':['data','initial'],'names':e.DIRECTION_PATH_NAMES,'source_preparation_authorized':True,
        'source_only_not_job_admission':True,'prior_INITIAL003_is_not_current_baseline':True,
        'raw_scalar_outputs':6386,'TRAIN_rows':354550,'base_data':base,'base_recipe_reference':base['recipe_reference'],
        'qualified_full_state_tape':file('qualified_state','.npz'),'qualified_full_state_certificate':file('qualified_state_certificate'),
        'recipe':copy.deepcopy(e.RECIPE),'architecture':{'test_only':True},
        **dict.fromkeys(('execution_authorized','training_authorized','heavy_payload_authorized','TEST_authorized'),False)}
    monkeypatch.setattr(e,'_first_side_reboot_read',lambda ref,**kwargs:copy.deepcopy(scope if ref==scope_ref else {'inputs':feature}))
    monkeypatch.setattr(e,'joint_batch_support',lambda value:value)
    required={e.WORKER,'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py',
        'gx1/contracts/market_state_native_m5_targets_v1.py','gx1/contracts/native_m5_low_adverse_targets_v1.py',
        'gx1/models/native_m5_low_adverse_mean_v1.py','gx1/contracts/market_state_ta_integrated_objective_v1.py',
        'gx1/audit/native_ta_feature_evidence_v1.py','gx1/contracts/native_m5_direction_io_firewall_v1.py','scripts/gx1_capped_run.sh'}
    owners={key:'b'*64 for key in required}
    owners.update({f'synthetic_owner_{j}.py':'b'*64 for j in range(315-len(owners))})
    def make(role):
        keys=e.DIRECTION_PATH_DATA_INPUTS if role=='data'else e.DIRECTION_PATH_INITIAL_INPUTS
        binary={'raw_tape','target_arrays','state_tape'}if role=='data'else{'feature_archive','target_arrays','direction_path_target_arrays'}
        inputs={key:file(key,'.npz'if key in binary else'.json')for key in keys}
        inputs.update({key:value for key,value in base.items()if key!='scope_authorization'and key in inputs})
        inputs['scope_authorization']=scope_ref
        if role=='data':inputs.update(state_tape=scope['qualified_full_state_tape'],state_certificate=scope['qualified_full_state_certificate'])
        else:
            inputs.update(feature);data=e.DIRECTION_PATH_NAMES['data']
            leaves={'data_result':'RESULT.json','data_terminal':'TERMINAL.json','data_qualification':'DATA_QUALIFICATION.json',
                'direction_path_target_arrays':'DIRECTION_PATH_TARGETS.npz','direction_path_target_certificate':'DIRECTION_PATH_TARGET_CERTIFICATE.json',
                'direction_path_task_contract':'DIRECTION_PATH_TASK_CONTRACT.json','direction_path_fit_statistics':'DIRECTION_PATH_FIT_STATISTICS.json'}
            for key,leaf in leaves.items():inputs[key]=file(data+'/'+leaf.rsplit('.',1)[0],'.'+leaf.rsplit('.',1)[1])
        name=e.DIRECTION_PATH_NAMES[role]
        plan={'schema_version':e.DIRECTION_PATH_SCHEMA,'model_function':e.DIRECTION_PATH_MODEL_FUNCTION,'kind':e.DIRECTION_PATH_MODEL_FUNCTION,
            'role':role,'name':name,'stage':name.lower(),'profile':e.DIRECTION_PATH_MODEL_FUNCTION+('_data_cpu_v1'if role=='data'else'_initial_cuda_v1'),
            'output_root':str(runs/name),'max_invocations':1,'inputs':inputs,'source_owners':copy.deepcopy(owners),'source_owner_count':315,
            'operator':{'path':str(repo/e.WORKER),'sha256':'b'*64},'source_qualification':file('Q'),
            'execution':e.direction_path_execution_profile(role),'limits':e.direction_path_role_limits(role),
            'output_names':e.direction_path_output_names(role),'recipe':copy.deepcopy(e.RECIPE),'architecture':scope['architecture'],
            'metadata':{'batch_support':{'isolated_metadata_boundary':True}},
            **dict.fromkeys(('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized',
                'TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority'),False)}
        if role=='initial':plan['metadata'].update(model_contract={'model_function':e.DIRECTION_PATH_MODEL_FUNCTION,
            'raw_scalar_outputs':6386,'contract_sha256':'c'*64},runtime={'same':True,'observed_utc':'old'})
        plan['physical_io']=e.direction_path_physical_io(plan);path=runs/(name+'_PLAN.json');path.write_text('{}')
        monkeypatch.setattr(e,'read_plan',lambda *args:copy.deepcopy(plan))
        return path,plan,scope
    return make


@pytest.mark.parametrize('role,inputs,opens,outputs,outer,inner',[('data',14,12,8,600,570),('initial',18,15,23,9000,8970)])
def test_direction_path_exact_DATA_INITIAL_counts_profiles_IO_and_source315(direction_path_campaign,role,inputs,opens,outputs,outer,inner):
    path,p,scope=direction_path_campaign(role);facts=e.direction_path_launch_facts(path,'a'*64)
    assert facts['role']==role and len(p['inputs'])==inputs and len(p['output_names'])==outputs
    assert p['physical_io']['total_payload_opens']==opens and len(p['source_owners'])==315
    assert facts['execution']['outer_seconds']==outer and facts['execution']['internal_seconds']==inner
    assert p['inputs']['scope_authorization']!=scope['base_data']['scope_authorization']
    assert e.launch_facts(path,'a'*64)==facts and e.physical_io(p)==p['physical_io']
    assert not Path(p['output_root']).exists()and p['limits']['NN_forwards']==(0 if role=='data' else 3694)
    assert p['limits']['optimizer_updates']==p['limits']['model_fits']==0
    if role=='data':
        assert p['limits']['raw_arrays_decoded']==59 and p['limits']['state_tape_arrays_decoded']==20
        assert p['limits']['target_arrays_readback']==22 and p['limits']['NPZ_file_SHA_checks']==6
        assert p['limits']['state_tape_builds']==0 and p['limits']['direction_path_projection_calls']==87
    else:
        assert p['limits']['direction_path_target_arrays_decoded']==22 and p['limits']['native_projection_calls']==3694
        assert p['limits']['score_calls']==3


@pytest.mark.parametrize('fault',['scope','base','state','state_certificate','source_count','operator','schema','profile','bool_count','root','authority','extra_input'])
def test_direction_path_DATA_rejects_unbound_identity_and_authority(direction_path_campaign,fault):
    path,p,scope=direction_path_campaign('data')
    if fault=='scope':p['inputs']['scope_authorization']=scope['base_data']['scope_authorization']
    elif fault=='base':p['inputs']['target_arrays']={**p['inputs']['target_arrays'],'sha256':'f'*64}
    elif fault=='state':p['inputs']['state_tape']={**p['inputs']['state_tape'],'sha256':'f'*64}
    elif fault=='state_certificate':p['inputs']['state_certificate']={**p['inputs']['state_certificate'],'sha256':'f'*64}
    elif fault=='source_count':p['source_owner_count']=314
    elif fault=='operator':p['operator']={**p['operator'],'sha256':'f'*64}
    elif fault=='schema':p['schema_version']=e.DYNAMIC_SCHEMA
    elif fault=='profile':p['profile']=e.DIRECTION_PATH_MODEL_FUNCTION+'_data_v1'
    elif fault=='bool_count':p['limits']['prior_fits']=True
    elif fault=='root':Path(p['output_root']).mkdir()
    elif fault=='authority':p['training_authorized']=True
    else:p['inputs']['weights']=p['inputs']['raw_tape']
    with pytest.raises(ValueError):e.direction_path_launch_facts(path,'a'*64)


@pytest.mark.parametrize('fault',['old70','legacyDATA','feature_alias','bool_deadline','bool_affinity','optimizer','wrong_path_SHA'])
def test_direction_full_day_INITIAL_requires_own6386_data_and_exact_cache(direction_path_campaign,fault):
    path,p,scope=direction_path_campaign('initial')
    if fault=='old70':p['metadata']['model_contract']['model_function']=e.DYNAMIC_MODEL_FUNCTION
    elif fault=='legacyDATA':p['inputs']['direction_path_task_contract']['path']=p['inputs']['task_contract']['path']
    elif fault=='feature_alias':p['inputs']['feature_archive']=p['inputs']['target_arrays']
    elif fault=='bool_deadline':p['execution']['outer_seconds']=True
    elif fault=='bool_affinity':p['execution']['cpu_affinity'][1]=True
    elif fault=='optimizer':p['limits']['optimizer_updates']=1
    else:p['inputs']['normalization']={**p['inputs']['normalization'],'sha256':'f'*64}
    with pytest.raises(ValueError):e.direction_path_launch_facts(path,'a'*64)


@pytest.mark.parametrize('role',['warm','cold','scientific'])
def test_direction_path_does_not_authorize_optimizer_roles(role):
    with pytest.raises(ValueError,match='DIRECTION_PATH_DATA_INITIAL_ONLY'):e.direction_path_role_limits(role)


def test_direction_path_IO_rejects_payload_aliases(direction_path_campaign):
    _,p,_=direction_path_campaign('data');p['inputs']['state_tape']=p['inputs']['raw_tape']
    with pytest.raises(ValueError,match='DIRECTION_PATH_DATA_DISTINCT_PAYLOADS'):e.direction_path_physical_io(p)


@pytest.mark.parametrize('preflight',[False,True])
def test_direction_path_INITIAL_requires_actual200W_runtime_and_zero_preclaim_payload(direction_path_campaign,preflight):
    path,p,_=direction_path_campaign('initial');bound=_bound(path,p,preflight);bound['live_runtime']={**p['metadata']['runtime'],'observed_utc':'live'}
    env=e.direction_path_environment_binding(path,'a'*64,'initial',p['execution']);calls=[]
    argv=[str(e.REPO/e.WORKER),'--plan-json',str(path),'--plan-sha256','a'*64]+(['--preflight']if preflight else[])
    kwargs={'bound_metadata':bound,'environ':env,'argv':argv,'executable':e.REPO/'.venv/bin/python','cwd':e.REPO,
        'trainer_check':lambda:(calls.append('guard')or{}),'power_check':lambda b:(calls.append('200W')or{'exact_power_verified_before_NN':True,'target_power_limit_w':200})}
    proof=e.require_direction_path_execution(path,'a'*64,'initial',**kwargs)
    assert calls==['guard','200W']and proof['initial_baseline_authority_granted']is(not preflight)
    assert all(proof[k]is False for k in('training_authority_granted','bounded_update_authority_granted','scientific_fit_authority_granted'))
    assert env['GX1_TRAINER_MAX_WALL_SECONDS']=='9000'and env['GX1_TRAINER_MODEL_MAX_WALL_SECONDS']=='8970'
    kwargs['power_check']=lambda b:{'exact_power_verified_before_NN':True,'target_power_limit_w':250}
    with pytest.raises(ValueError,match='DIRECTION_PATH_SIGNED_NVML_200W_BEFORE_NN'):e.require_direction_path_execution(path,'a'*64,'initial',**kwargs)
    kwargs['power_check']=lambda b:pytest.fail('power query before preclaim-payload guard')
    bound['payload_guard']['physical_payload_opens']={'forbidden.npz':1}
    with pytest.raises(ValueError,match='DIRECTION_PATH_ZERO_PAYLOAD_INSPECTED_METADATA'):e.require_direction_path_execution(path,'a'*64,'initial',**kwargs)


def test_direction_path_DATA_uses_unchanged_audit_kernel_and_no_CUDA(direction_path_campaign,monkeypatch):
    path,p,_=direction_path_campaign('data');bound=_bound(path,p,True);calls=[]
    monkeypatch.setattr(e.guards,'require_capped_cpu_audit_execution',lambda:(calls.append('audit')or{}))
    monkeypatch.setattr(e,'require_first_side_data_kernel',lambda proof:calls.append('kernel'))
    monkeypatch.setattr(e.guards,'require_capped_lock_ancestry',lambda:calls.append('lock'))
    env=e.direction_path_environment_binding(path,'a'*64,'data',p['execution'])
    kwargs={'bound_metadata':bound,'environ':env,'argv':[str(e.REPO/e.WORKER),'--plan-json',str(path),'--plan-sha256','a'*64,'--preflight'],
        'executable':e.REPO/'.venv/bin/python','cwd':e.REPO,'trainer_check':lambda:pytest.fail('DATA CUDA guard'),'power_check':lambda b:pytest.fail('DATA GPU query')}
    result=e.require_direction_path_execution(path,'a'*64,'data',**kwargs)
    assert calls==['audit','kernel','lock']and result['training_authority_granted']is False
    env[e.PREFIX+'_UNDECLARED']='true'
    with pytest.raises(ValueError,match='DIRECTION_PATH_EXACT_PROTECTED_ENVIRONMENT'):e.require_direction_path_execution(path,'a'*64,'data',**kwargs)


def test_direction_path_metadata_never_opens_archive_and_old_routes_keep_fallback(direction_path_campaign,monkeypatch):
    import builtins,io
    path,p,_=direction_path_campaign('data')
    def guarded(original):
        def opened(file,*args,**kwargs):
            if not isinstance(file,int)and Path(file).suffix in('.npz','.pt'):pytest.fail('metadata opened payload')
            return original(file,*args,**kwargs)
        return opened
    monkeypatch.setattr(builtins,'open',guarded(builtins.open));monkeypatch.setattr(io,'open',guarded(io.open))
    assert e.direction_path_launch_facts(path,'a'*64)['role']=='data'
    p['model_function']='unrelated_legacy_route'
    monkeypatch.setattr(e,'_pre_direction_path_launch_facts',lambda *args:{'old':'facts'})
    monkeypatch.setattr(e,'_pre_direction_path_physical_io',lambda *args:{'old':'IO'})
    monkeypatch.setattr(e,'_pre_direction_path_require_execution',lambda *args,**kwargs:{'old':'execution'})
    assert e.launch_facts(path,'a'*64)=={'old':'facts'}and e.physical_io(p)=={'old':'IO'}
    assert e.require_execution(path,'a'*64,'data',bound_metadata={})=={'old':'execution'}


# Execute only the two real matcher functions, with their E literal relocated to
# tmp_path. Never source/launch the capped script or create a genuine E plan.
@pytest.fixture
def direction_path_shell_matcher(tmp_path):
    import hashlib
    import shlex
    import subprocess

    shell = (Path(__file__).resolve().parents[1] / 'scripts/gx1_capped_run.sh').read_text()
    canonical_runs = '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001'
    repo = tmp_path / 'repo'; runs = tmp_path / 'runs'
    repo.mkdir(); runs.mkdir()
    python = repo / '.venv/bin/python'

    def fragment(name):
        marker = name + '() {\n'
        assert shell.count(marker) == 1
        body = shell.split(marker, 1)[1].split('\n}\n', 1)[0]
        assert canonical_runs in body
        return (marker + body + '\n}\n').replace(canonical_runs, str(runs))

    def invoke(role, name, *, preflight=False, fault=None):
        plan = runs / (name + '_PLAN.json'); plan.write_text('{"synthetic_matcher_only":true}\n')
        digest = hashlib.sha256(plan.read_bytes()).hexdigest()
        module = ('gx1.audit.native_m5_first_hit_opportunity_frozen_eval_v1' if role == 'frozen_dev' else
            'gx1.audit.native_m5_first_hit_opportunity_study_v1')
        args = [str(python), '-m', module, '--plan-json', str(plan), '--plan-sha256', digest]
        if preflight: args.append('--preflight')
        cwd = repo
        if fault == 'sha': args[6] = '0' * 64
        elif fault == 'symlink':
            actual = tmp_path / 'actual.json'; plan.rename(actual); plan.symlink_to(actual)
        elif fault == 'parent_symlink':
            actual = tmp_path / 'actual_runs'; runs.rename(actual); runs.symlink_to(actual, target_is_directory=True)
        elif fault == 'extra_arg': args.append('--unqualified')
        elif fault == 'module': args[2] += '_other'
        elif fault == 'interpreter': args[0] = '/usr/bin/python3'
        elif fault == 'flag': args[3] = '--plan'
        elif fault == 'outside_path':
            actual = tmp_path / plan.name; plan.rename(actual); args[4] = str(actual)
        elif fault == 'path_alias':
            (runs / 'subdir').mkdir(); args[4] = str(runs / 'subdir') + '/../' + plan.name
        elif fault == 'missing': plan.unlink()
        elif fault == 'cwd': cwd = tmp_path
        elif fault == 'preflight_position': args.insert(1, '--preflight')
        elif fault is not None: raise AssertionError(fault)
        function = ('matches_bound_m5_first_side_data' if role == 'data' else
            'matches_bound_m5_direction_path_frozen_dev' if role == 'frozen_dev' else
            'matches_bound_m5_first_hit_training' if role in e.TRAINING_ROLES else 'matches_bound_m5_first_hit_opportunity')
        code = 'set -euo pipefail\nREPO_ROOT=' + shlex.quote(str(repo))
        code += '\nCANONICAL_TRAINER_PYTHON=' + shlex.quote(str(python)) + '\n'
        code += fragment(function) + function + ' ' + shlex.join(args) + '\n'
        return subprocess.run(['bash', '-c', code], cwd=cwd, text=True, capture_output=True)

    return invoke


@pytest.mark.parametrize('role,name', [
    ('data', 'M5_DIRECTION_FULL_DAY_DATA_20261210_001'),
    ('initial', 'M5_DIRECTION_FULL_DAY_INITIAL_20261210_001'),
    ('data', 'M5_DIRECTION_PATH_DATA_20261209_001'),
    ('data', 'M5_FIRST_SIDE_CONDITIONAL_DATA_20261207_001'),
    ('data', 'M5_JOINT_STATE_PATH_DATA_20261208_001'),
    ('data', 'M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_002'),
    ('initial', 'M5_DIRECTION_PATH_INITIAL_20261209_001'),
    ('initial', 'M5_FIRST_HIT_TASK_INITIAL_20261207_001'),
    ('initial', 'M5_FIRST_SIDE_CONDITIONAL_INITIAL_20261207_001'),
    ('initial', 'M5_JOINT_STATE_PATH_INITIAL_20261208_001'),
    ('initial', 'M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261209_003'),
])
@pytest.mark.parametrize('preflight', [False, True])
def test_direction_path_capped_matchers_accept_exact_new_and_legacy_plans(direction_path_shell_matcher, role, name, preflight):
    result = direction_path_shell_matcher(role, name, preflight=preflight)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('role', ['data', 'initial'])
@pytest.mark.parametrize('fault', ['sha', 'symlink', 'parent_symlink', 'extra_arg', 'module',
    'interpreter', 'flag', 'outside_path', 'path_alias', 'missing', 'cwd', 'preflight_position'])
def test_direction_path_capped_matchers_reject_unbound_CLI_or_filesystem(direction_path_shell_matcher, role, fault):
    result = direction_path_shell_matcher(role, e.DIRECTION_PATH_NAMES[role], fault=fault)
    assert result.returncode != 0, (fault, result.stdout, result.stderr)


@pytest.mark.parametrize('role,name', [
    ('data', 'M5_DIRECTION_FULL_DAY_DATA_20261210_002'),
    ('data', 'M5_DIRECTION_FULL_DAY_INITIAL_20261210_001'),
    ('initial', 'M5_DIRECTION_FULL_DAY_INITIAL_20261210_000'),
    ('initial', 'M5_DIRECTION_FULL_DAY_WARM_20261210_001'),
    ('data', 'M5_DIRECTION_PATH_DATA_20261209_002'),
    ('data', 'M5_DIRECTION_PATH_INITIAL_20261209_001'),
    ('initial', 'M5_DIRECTION_PATH_INITIAL_20261209_000'),
    ('initial', 'M5_DIRECTION_PATH_WARM_20261209_001'),
])
def test_direction_path_capped_matchers_do_not_expand_role_or_DATA_namespace(direction_path_shell_matcher, role, name):
    result = direction_path_shell_matcher(role, name)
    assert result.returncode != 0, (name, result.stdout, result.stderr)


def test_direction_path_capped_configuration_reuses_generic_metadata_deadlines_and_guards():
    shell = (Path(__file__).resolve().parents[1] / 'scripts/gx1_capped_run.sh').read_text()
    for name in ('configure_m5_first_side_data', 'configure_m5_first_hit_opportunity'):
        body = shell.split(name + '() {\n', 1)[1].split('\n}\n', 1)[0]
        assert ' import launch_facts;v=launch_facts(' in body
        assert 'direction_path_launch_facts' not in body
    initial = shell.split('configure_m5_first_hit_opportunity() {\n', 1)[1].split('\n}\n', 1)[0]
    assert 'TRAINER_MAX_WALL_SECONDS="$outer"' in initial
    assert 'TRAINER_MODEL_MAX_WALL_SECONDS="$inner"' in initial
    assert 'TRAINER_GPU_MAX_MEMORY_USED_MIB=12288' in initial
    assert 'TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES=8589934592' in initial


@pytest.fixture
def direction_path_training_campaign(direction_path_campaign,tmp_path,monkeypatch):
    def make(role):
        _,initial,parent=direction_path_campaign('initial')
        runs=e.EVIDENCE
        def file(name,suffix='.json'):
            path=runs/(name+suffix);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'synthetic_metadata_only')
            return {'path':str(path),'sha256':'a'*64}
        train_ref=file('DIRECTION_PATH_TRAIN_SCOPE');monkeypatch.setattr(e,'DIRECTION_PATH_TRAINING_SCOPE',train_ref)
        inputs=copy.deepcopy(initial['inputs']);inputs['scope_authorization']=train_ref
        inputs['data_scope_authorization']=e.DIRECTION_PATH_SCOPE
        own=e.DIRECTION_PATH_NAMES['initial'];warm=e.DIRECTION_PATH_TRAINING_NAMES['warm'];cold=e.DIRECTION_PATH_TRAINING_NAMES['cold']
        fixed={'initial_plan':(own+'_PLAN','.json'),'initial_result':(own+'/RESULT','.json'),
            'initial_terminal':(own+'/TERMINAL','.json'),'initial_prediction':(own+'/INITIAL_PREDICTIONS','.npz')}
        if role in('cold','scientific'):fixed.update(warm_plan=(warm+'_PLAN','.json'),warm_result=(warm+'/RESULT','.json'),warm_terminal=(warm+'/TERMINAL','.json'))
        if role=='cold':fixed['warm_checkpoint']=(warm+'/CURSOR001','.pt')
        if role=='scientific':fixed.update(cold_plan=(cold+'_PLAN','.json'),cold_result=(cold+'/RESULT','.json'),cold_terminal=(cold+'/TERMINAL','.json'))
        for key,(name,suffix)in fixed.items():inputs[key]=file(name,suffix)
        owners=copy.deepcopy(initial['source_owners'])
        for key in('gx1/audit/native_future_state_training_v1.py','gx1/audit/qualify_native_m5_full_gc_direction_v1.py','gx1/contracts/gx1_capped_execution_v1.py'):
            owners.pop(next(k for k in owners if k.startswith('synthetic_owner_')));owners[key]='b'*64
        math={key:owners[key]for key in DYNAMIC_MATH_OWNERS}
        synthetic_M=987654321  # Tiny metadata boundary only; never genuine TRAIN support.
        scope={'schema':e.DIRECTION_PATH_TRAINING_SCHEMA,'model_function':e.DIRECTION_PATH_MODEL_FUNCTION,
            'roles':['warm','cold','scientific'],'names':e.DIRECTION_PATH_TRAINING_NAMES,
            'data_scope_authorization':e.DIRECTION_PATH_SCOPE,'source_preparation_authorized':True,
            'own_INITIAL':{'name':own,'role':'initial','actual_references_required_at_plan_admission':True},
            'data':{'result':inputs['data_result'],'terminal':inputs['data_terminal']},'immutable_math_owners':math,
            'recipe':copy.deepcopy(e.RECIPE),'architecture':parent['architecture'],'model_contract_sha256':'c'*64,
            'global_TRAIN_M':synthetic_M,'base_global_TRAIN_M':11931025,'raw_scalar_outputs':6386,
            **dict.fromkeys(('execution_authorized','genuine_payload_reads_authorized',
                'genuine_native_model_or_optimizer_work_authorized','training_authorized','TEST_authorized'),False)}
        data_outputs={k:inputs[k]for k in('data_qualification','direction_path_target_arrays','direction_path_target_certificate',
            'direction_path_task_contract','direction_path_fit_statistics')}
        docs={train_ref['path']:scope,e.DIRECTION_PATH_SCOPE['path']:parent,
            parent['base_recipe_reference']['path']:{'inputs':{k:inputs[k]for k in('feature_archive','feature_snapshot')}},
            inputs['data_result']['path']:{'outputs':data_outputs}}
        monkeypatch.setattr(e,'_first_side_reboot_read',lambda ref,**kwargs:copy.deepcopy(docs[ref['path']]))
        name=e.DIRECTION_PATH_TRAINING_NAMES[role];support={'any_known_by_batch':[True]*3694}
        plan={**initial,'schema_version':e.DIRECTION_PATH_TRAINING_SCHEMA,'role':role,'name':name,'stage':name.lower(),
            'profile':e.DIRECTION_PATH_MODEL_FUNCTION+'_training_cuda_v1','output_root':str(runs/name),'inputs':inputs,
            'source_owners':owners,'source_owner_count':315,'execution':e.training_execution_profile(role),
            'limits':e.direction_path_training_limits(role,support),'output_names':e.direction_path_training_output_names(role),
            'metadata':{'batch_support':support,'runtime':{'same':True,'observed_utc':'old'},
                'model_contract':{'model_function':e.DIRECTION_PATH_MODEL_FUNCTION,'raw_scalar_outputs':6386,'contract_sha256':'c'*64,
                    'direction_path_fit_statistics':{'global_TRAIN_M':synthetic_M,'base_global_TRAIN_M':11931025}}},
            'training_authorized':True,'bounded_optimizer_updates_authorized':role in('warm','cold'),
            'scientific_fit_authorized':role=='scientific'}
        plan['physical_io']=e.direction_path_training_physical_io(plan);path=runs/(name+'_PLAN.json');path.write_text('{}')
        monkeypatch.setattr(e,'read_plan',lambda *args:copy.deepcopy(plan))
        return path,plan,scope,docs
    return make


@pytest.mark.parametrize('role,inputs,opens,updates,forwards,rows,checkpoints',[
    ('warm',23,17,2,3,214,2),('cold',27,19,1,1,22,1),('scientific',29,46,3694,7388,709100,15)])
def test_direction_path_training_exact_counts_IO_full10_and_scope(direction_path_training_campaign,role,inputs,opens,updates,forwards,rows,checkpoints):
    path,p,scope,_=direction_path_training_campaign(role);facts=e.direction_path_training_launch_facts(path,'a'*64)
    assert facts['role']==role and len(p['inputs'])==inputs and p['physical_io']['total_payload_opens']==opens
    assert p['limits']['optimizer_updates']==updates and p['limits']['NN_forwards']==forwards and p['limits']['forward_rows']==rows
    assert p['limits']['checkpoint_writes']==checkpoints and p['limits']['target_arrays_decoded']==19
    assert p['limits']['direction_path_target_arrays_decoded']==22 and p['limits']['initial_prediction_arrays_decoded']==13
    assert p['limits']['native_projection_calls']==(3694 if role=='scientific'else 0)
    assert p['limits']['score_calls']==(4 if role=='scientific'else 0)and p['limits']['base_statistics_refits']==0
    assert facts==e.launch_facts(path,'a'*64)==e.training_launch_facts(path,'a'*64)
    assert e.physical_io(p)==e.training_physical_io(p)==p['physical_io']and e.is_training(p)
    assert not Path(p['output_root']).exists()and all(type(v)is str for v in scope['immutable_math_owners'].values())


@pytest.mark.parametrize('fault',['scope','data_scope','INITIAL_weights','wrong_INITIAL','collapsed_pred','base_ref','data_output_SHA',
    'math_SHA','model70','new_M','base_M','width','bool_count','bool_affinity','role_authority','root','order','unknown_batch'])
def test_direction_path_training_rejects_misbinding_and_expanded_authority(direction_path_training_campaign,fault):
    path,p,scope,docs=direction_path_training_campaign('scientific')
    if fault=='scope':p['inputs']['scope_authorization']=p['inputs']['data_scope_authorization']
    elif fault=='data_scope':p['inputs']['data_scope_authorization']={**p['inputs']['data_scope_authorization'],'sha256':'f'*64}
    elif fault=='INITIAL_weights':p['inputs']['initial_checkpoint']=p['inputs']['initial_prediction']
    elif fault=='wrong_INITIAL':p['inputs']['initial_plan']['path']=p['inputs']['initial_plan']['path'].replace(e.DIRECTION_PATH_NAMES['initial'],e.DYNAMIC_NAMES['initial'])
    elif fault=='collapsed_pred':p['inputs']['initial_prediction']=p['inputs']['direction_path_target_arrays']
    elif fault=='base_ref':p['inputs']['normalization']={**p['inputs']['normalization'],'sha256':'f'*64}
    elif fault=='data_output_SHA':p['inputs']['direction_path_task_contract']={**p['inputs']['direction_path_task_contract'],'sha256':'f'*64}
    elif fault=='math_SHA':p['source_owners'][next(iter(scope['immutable_math_owners']))]='f'*64
    elif fault=='model70':p['metadata']['model_contract']['model_function']=e.DYNAMIC_MODEL_FUNCTION
    elif fault=='new_M':p['metadata']['model_contract']['direction_path_fit_statistics']['global_TRAIN_M']=14925463
    elif fault=='base_M':p['metadata']['model_contract']['direction_path_fit_statistics']['base_global_TRAIN_M']=151128535
    elif fault=='width':p['metadata']['model_contract']['raw_scalar_outputs']=70
    elif fault=='bool_count':p['limits']['optimizer_updates']=True
    elif fault=='bool_affinity':p['execution']['cpu_affinity'][0]=False
    elif fault=='role_authority':p['bounded_optimizer_updates_authorized']=True
    elif fault=='root':Path(p['output_root']).mkdir()
    elif fault=='order':p['training_order_identity']={'reverse':True}
    else:p['metadata']['batch_support']['any_known_by_batch'][0]=False
    with pytest.raises(ValueError):e.direction_path_training_launch_facts(path,'a'*64)


@pytest.mark.parametrize('entrypoint',['require_direction_path_training_execution','require_training_execution','require_execution'])
@pytest.mark.parametrize('preflight',[False,True])
def test_direction_path_training_every_entrypoint_requires_own_boot_and_signed_200W(direction_path_training_campaign,monkeypatch,entrypoint,preflight):
    path,p,_,_=direction_path_training_campaign('warm');bound=_bound(path,p,preflight);calls=[]
    bound['live_runtime']={**p['metadata']['runtime'],'observed_utc':'live'}
    monkeypatch.setattr(e,'require_direction_path_physical_reboot',lambda *args:(calls.append('own_reboot')or{'one_job_only':True}))
    monkeypatch.setattr(e,'require_dynamic_physical_reboot',lambda *args:pytest.fail('used dynamic70 reboot'))
    kwargs={'bound_metadata':bound,'environ':e.training_environment_binding(path,'a'*64,'warm',p['execution']),
        'argv':[str(e.REPO/e.WORKER),'--plan-json',str(path),'--plan-sha256','a'*64]+(['--preflight']if preflight else[]),
        'executable':e.REPO/'.venv/bin/python','cwd':e.REPO,
        'trainer_check':lambda:(calls.append('guard')or{}),
        'power_check':lambda b:(calls.append('actual200W')or{'exact_power_verified_before_NN':True,'target_power_limit_w':200})}
    proof=getattr(e,entrypoint)(path,'a'*64,'warm',**kwargs)
    assert calls==(['guard','actual200W']if preflight else['own_reboot','guard','actual200W'])
    assert proof['training_authority_granted']is(not preflight)and('physical_reboot'in proof)is(not preflight)
    kwargs['power_check']=lambda b:{'exact_power_verified_before_NN':True,'target_power_limit_w':250}
    with pytest.raises(ValueError):getattr(e,entrypoint)(path,'a'*64,'warm',**kwargs)
    bound['payload_guard']['physical_payload_opens']={'forbidden.npz':1}
    with pytest.raises(ValueError,match='DIRECTION_PATH_TRAINING_ZERO_PRECLAIM_PAYLOAD'):getattr(e,entrypoint)(path,'a'*64,'warm',**kwargs)


def test_direction_path_training_missing_own_reboot_cannot_reach_NN_guard(direction_path_training_campaign,monkeypatch):
    path,p,_,_=direction_path_training_campaign('warm');bound=_bound(path,p,False)
    def unavailable(*args):raise ValueError('own_direction_path_boot_unavailable')
    monkeypatch.setattr(e,'require_direction_path_physical_reboot',unavailable)
    with pytest.raises(ValueError,match='own_direction_path_boot_unavailable'):
        e.require_training_execution(path,'a'*64,'warm',bound_metadata=bound,
            argv=[str(e.REPO/e.WORKER),'--plan-json',str(path),'--plan-sha256','a'*64],
            trainer_check=lambda:pytest.fail('guard reached before own physical boot'))


DIRECTION_PATH_MATH_OWNERS={'gx1/contracts/market_state_native_m5_targets_v1.py': '7d4d8d288d6137bff0997362b614fafd37d3de042c49a488b5d4fc05a2f452e9', 'gx1/contracts/market_state_ta_integrated_objective_v1.py': 'bbebba22500e02a04b52c78314b31f82a7d43add3460f89b8344f839e4586210', 'gx1/contracts/native_m5_low_adverse_targets_v1.py': '24d9412d5299a89c8dfb2a24f9e1c10b3eac2efb0fe56145f13906c8ba6aeb25', 'gx1/models/native_m5_low_adverse_mean_v1.py': '3efc93d48467d0331d716265e61afbaf62cd588305efbebdc2bc43108dcd851a'}


def direction_path_reboot_case(tmp_path,monkeypatch,*,fault=None,prior_boot=None):
    import hashlib
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(e,'REPO',repo)
    documents={};catalog=[]
    def put(name,value):
        binding={'path':str(tmp_path/name),'sha256':hashlib.sha256(name.encode()).hexdigest()}
        documents[binding['path']]=copy.deepcopy(value);catalog.append(binding);return binding
    helper={'path':str(tmp_path/'dynamic_reboot.py'),'sha256':'1'*64}
    backup={'path':str(tmp_path/'dynamic_backup.py'),'sha256':'2'*64}
    collector={'path':str(tmp_path/'collector.py'),'sha256':'3'*64}
    role='cold'if prior_boot is not None else'warm';name=e.DIRECTION_PATH_TRAINING_NAMES[role]
    plan={'schema_version':e.DIRECTION_PATH_TRAINING_SCHEMA,'model_function':e.DIRECTION_PATH_MODEL_FUNCTION,'role':role,'name':name,
        'stage':name.lower(),'source_commit':'a'*40,'source_owners':copy.deepcopy(DIRECTION_PATH_MATH_OWNERS)}
    before={'physical_windows_boot_id':51,'windows_boot_utc':'2026-12-09T00:00:00.000000Z','wsl_boot_id':'11111111-1111-1111-1111-111111111111'}
    after={'physical_windows_boot_id':52,'windows_boot_utc':'2026-12-09T01:00:00.000000Z','wsl_boot_id':'22222222-2222-2222-2222-222222222222'}
    if fault=='same_windows':after['physical_windows_boot_id']=51
    elif fault=='same_wsl':after['wsl_boot_id']=before['wsl_boot_id']
    elif fault=='bool_boot':after['physical_windows_boot_id']=True
    live={'observed_utc':'live','physical_windows_boot_id':after['physical_windows_boot_id'],'wsl_boot_id':after['wsl_boot_id'],
        'source_commit':plan['source_commit'],'gpu':{'uuid':'GPU-synthetic'},'cuda_initialized':False,'no_model_or_checkpoint_opened':True}
    plan['metadata']={'runtime':live}
    q=put('Q.json',{'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':plan['source_commit'],
        'scope_authorization':e.DIRECTION_PATH_TRAINING_SCOPE,'source_owner_scopes':{e.DIRECTION_PATH_TRAINING_SCHEMA:plan['source_owners']},
        'private_operators':{'physical_reboot_operator':helper,'backup_operator':backup}})
    plan['source_qualification']=q;binding=put('PLAN.json',plan)
    names={'initial':e.DIRECTION_PATH_NAMES['initial'],**e.DIRECTION_PATH_TRAINING_NAMES}
    scope=put('SCOPE.json',{'schema_version':'gx1_direction_path_physical_reboot_source_scope_v1',
        'source_preparation_authorized':True,'physical_reboot_already_user_authorized':False,'execution_authorized':False,'TEST_authorized':False,
        'actual_reboot_or_training_authority_granted_by_this_scope':False,'private_helper_authorized':helper['path'],
        'private_backup_operator_authorized':backup['path'],'immutable_owners':{'model.py':{'path':'model.py','sha256':'b'*64}},
        'training_scope':e.DIRECTION_PATH_TRAINING_SCOPE,'data_scope':e.DIRECTION_PATH_SCOPE,'model_function':e.DIRECTION_PATH_MODEL_FUNCTION,
        'roles':['initial','warm','cold','scientific'],'names':names,'training_authorized':False,
        'receipt_schema':e.DIRECTION_PATH_REBOOT_SCHEMA,'backup_authority_schema':'gx1_direction_path_campaign_physical_backup_v1'})
    monkeypatch.setattr(e,'DIRECTION_PATH_PHYSICAL_REBOOT_SCOPE',scope)
    configuration=put('CONFIGURATION.json',{'schema_version':'gx1_direction_path_physical_reboot_configuration_v1',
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
    receipt=put('REBOOT.json',{'schema_version':e.DIRECTION_PATH_REBOOT_SCHEMA,'status':'PASS_NEW_PHYSICAL_BOOT_QUALIFIED','role':role,
        'plan':binding,'source_commit':plan['source_commit'],'source_qualification':q,'scope_authorization':scope,
        'before':before,'after':after,'pre_inspection':pre_ref,'dispatch':dispatch_ref,'post_inspection':post_ref,
        'postboot_proof':proof,'training_authority':False})
    if fault=='wrong_role':documents[receipt['path']]['role']='scientific'
    authority=put('BACKUP_PLAN.json',{'schema_version':'gx1_direction_path_campaign_physical_backup_v1',
        'execution_plan':binding,'role':role,'name':name,'run_id':name,'model_function':e.DIRECTION_PATH_MODEL_FUNCTION,
        'source_commit':plan['source_commit'],'source_qualification':q,'scope_authorization':e.DIRECTION_PATH_TRAINING_SCOPE,
        'physical_reboot_scope':scope,'backup_operator':backup})
    if fault=='backup_authority':documents[authority['path']]['model_function']='old_joint'
    gate={'status':'ADMITTED_ONE_USE','execution_authorized':True,'plan':binding,'physical_reboot_scope':scope,'physical_reboot':receipt,
        'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':1}
    jobs={role:{'plan':binding,'stage':plan['stage']}};policy={plan['stage']:gate}
    if prior_boot is not None:
        prior_plan=put('OLD_PLAN.json',{});prior=put('OLD_REBOOT.json',{'schema_version':e.DIRECTION_PATH_REBOOT_SCHEMA,
            'status':'PASS_NEW_PHYSICAL_BOOT_QUALIFIED','role':'warm','plan':prior_plan,'after':{**after,'physical_windows_boot_id':prior_boot}})
        policy['old_warm']={'plan':prior_plan,'physical_reboot':prior,'claimed_invocations':1,'completed_invocations':1}
        jobs['warm']={'plan':prior_plan,'stage':'old_warm'}
    training=e.DIRECTION_PATH_TRAINING_SCOPE
    documents[training['path']]={'immutable_math_owners':copy.deepcopy(DIRECTION_PATH_MATH_OWNERS)}
    if fault=='math_owner':documents[training['path']]['immutable_math_owners'][next(iter(DIRECTION_PATH_MATH_OWNERS))]='0'*64
    required={r['path']:r['sha256']for r in catalog+[helper,backup,collector,training,e.DIRECTION_PATH_SCOPE]}
    if fault=='missing_dependency':required.pop(dispatch_ref['path'])
    manifest=put('SOURCE_MANIFEST.json',{'plan':authority,'run_id':name,'label':'SOURCE','files':[{'path':p,'sha256':h}for p,h in required.items()]})
    physical=put('SOURCE_RECEIPT.json',{'plan':authority,'run_id':name,'label':'SOURCE','manifest_sha256':manifest['sha256'],
        'members_verified':len(required),'separate_mac_disk':True,'F_FULLFSYNC':fault!='physical_backup','independent_member_readback':True})
    gate['SOURCE_backup']={'manifest':manifest,'receipt':physical}
    policy['current_work']={'direction_low_adverse_work':{'direction_path_work':{'training_campaign':{'jobs':jobs}}}}
    policyref={'path':str(repo/'NEXT_RUN_POLICY.json'),'sha256':'f'*64};documents[policyref['path']]=policy
    monkeypatch.setattr(e,'_first_side_reboot_read',lambda r,**kwargs:copy.deepcopy(documents[r['path']]))
    return plan,binding,{'policy':policyref,'live_runtime':live}


def test_direction_path_training_physical_reboot_binds_own_scope_SOURCE_and_actual_SHA_string_map(tmp_path,monkeypatch):
    plan,binding,bound=direction_path_reboot_case(tmp_path,monkeypatch)
    proof=e.require_direction_path_physical_reboot(plan,binding,bound)
    assert proof['plan']==binding and proof['physical_windows_boot_id']==52 and proof['one_job_only']is True


@pytest.mark.parametrize('fault',['same_windows','same_wsl','bool_boot','unknown_work','initial_exception','force','retry',
    'power','wrong_role','backup_authority','missing_dependency','physical_backup','dispatch_not_authorized','math_owner'])
def test_direction_path_training_physical_reboot_keeps_all_existing_fail_closed_boundaries(tmp_path,monkeypatch,fault):
    plan,binding,bound=direction_path_reboot_case(tmp_path,monkeypatch,fault=fault)
    with pytest.raises(ValueError):e.require_direction_path_physical_reboot(plan,binding,bound)


@pytest.mark.parametrize('prior_boot',[52,53])
def test_direction_path_training_physical_boot_cannot_be_reused(tmp_path,monkeypatch,prior_boot):
    plan,binding,bound=direction_path_reboot_case(tmp_path,monkeypatch,prior_boot=prior_boot)
    with pytest.raises(ValueError,match='BOOT_NOT_REUSED'):e.require_direction_path_physical_reboot(plan,binding,bound)


def test_direction_path_training_physical_helper_preserves_classifier_and_guard_logic_with_namespace_only_changes():
    import ast,hashlib
    E=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
    old=E/'gx1_dynamic_state_transition_physical_reboot_20261209_003.py'
    new=E/'gx1_direction_path_physical_reboot_20261209_001.py'
    assert hashlib.sha256(old.read_bytes()).hexdigest()=='3a592f18542bd8ad3090f5b96b48340122bc71abb9da01338d800d6172c773a8'
    assert hashlib.sha256(new.read_bytes()).hexdigest()=='4d2476d5f0f9b452e56bae2f967a3eea2ea1ef7dbea01f17fb2271fb189e2b00'
    class Normalize(ast.NodeTransformer):
        def visit_Constant(self,node):
            if type(node.value)is str:
                for actual,previous in(('gx1_direction_path_physical_reboot_','gx1_dynamic_state_transition_physical_reboot_'),
                    ('M5_DIRECTION_PATH_PHYSICAL_REBOOT_','M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_'),
                    ('DIRECTION_PATH_PHYSICAL_REBOOT_','DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_')):
                    node.value=node.value.replace(actual,previous)
            return node
    functions=lambda tree:{n.name:ast.dump(n,include_attributes=False)for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    assert functions(ast.parse(old.read_text()))==functions(Normalize().visit(ast.parse(new.read_text())))


@pytest.mark.parametrize('role',['warm','cold','scientific'])
@pytest.mark.parametrize('preflight',[False,True])
def test_direction_path_training_capped_matcher_accepts_exact_optimizer_namespace(direction_path_shell_matcher,role,preflight):
    result=direction_path_shell_matcher(role,e.DIRECTION_PATH_TRAINING_NAMES[role],preflight=preflight)
    assert result.returncode==0,result.stderr


@pytest.mark.parametrize('role',['warm','cold','scientific'])
@pytest.mark.parametrize('fault',['sha','symlink','parent_symlink','extra_arg','module','outside_path'])
def test_direction_path_training_capped_matcher_rejects_unbound_optimizer_CLI(direction_path_shell_matcher,role,fault):
    result=direction_path_shell_matcher(role,e.DIRECTION_PATH_TRAINING_NAMES[role],fault=fault)
    assert result.returncode!=0,(role,fault,result.stdout,result.stderr)


def test_direction_path_training_capped_configuration_keeps_generic_facts_and_existing_guards():
    shell=(Path(__file__).resolve().parents[1]/'scripts/gx1_capped_run.sh').read_text()
    body=shell.split('configure_m5_first_hit_training() {\n',1)[1].split('\n}\n',1)[0]
    assert ' import training_launch_facts;v=training_launch_facts(' in body
    assert 'TRAINER_MAX_WALL_SECONDS="$outer"'in body and'TRAINER_MODEL_MAX_WALL_SECONDS="$inner"'in body
    assert 'TRAINER_GPU_MAX_MEMORY_USED_MIB=12288'in body and'TRAINER_CPU_MAX_PACKAGE_POWER_W=125'in body
    assert 'TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES=8589934592'in body


@pytest.mark.parametrize('preflight',[False,True])
def test_direction_path_DEV_capped_matcher_accepts_only_exact_frozen_namespace(direction_path_shell_matcher,preflight):
    result=direction_path_shell_matcher('frozen_dev','M5_DIRECTION_FULL_DAY_FROZEN_DEV_20261210_001',preflight=preflight)
    assert result.returncode==0,result.stderr


@pytest.mark.parametrize('fault',['sha','symlink','parent_symlink','extra_arg','module','interpreter','flag',
    'outside_path','path_alias','missing','cwd','preflight_position'])
def test_direction_path_DEV_capped_matcher_rejects_unbound_CLI(direction_path_shell_matcher,fault):
    result=direction_path_shell_matcher('frozen_dev','M5_DIRECTION_FULL_DAY_FROZEN_DEV_20261210_001',fault=fault)
    assert result.returncode!=0,(fault,result.stdout,result.stderr)


@pytest.mark.parametrize('name',['M5_DIRECTION_PATH_FROZEN_DEV_20261209_002','M5_DIRECTION_PATH_INITIAL_20261209_001',
    'M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_20261209_001'])
def test_direction_path_DEV_capped_matcher_rejects_other_namespace_or_phase(direction_path_shell_matcher,name):
    result=direction_path_shell_matcher('frozen_dev',name)
    assert result.returncode!=0,(name,result.stdout,result.stderr)


def test_direction_path_DEV_capped_route_is_exact_namespace_clone_of_existing_guarded_DEV():
    import re
    shell=(Path(__file__).resolve().parents[1]/'scripts/gx1_capped_run.sh').read_text()
    replacements=(('GX1 DIRECTION PATH FROZEN DEV','GX1 DYNAMIC FROZEN DEV'),
        ('m5_direction_path_frozen_dev','m5_dynamic_frozen_dev'),
        ('NATIVE_M5_DIRECTION_PATH_FROZEN_DEV','NATIVE_M5_DYNAMIC_FROZEN_DEV'),
        ('M5_DIRECTION_FULL_DAY_FROZEN_DEV_20261210_001','M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_20261209_001'),
        ('direction_path_dev_env','dynamic_dev_env'),('direction_path_dev_launch_facts','dynamic_dev_launch_facts'),
        ('direction-path DEV','dynamic DEV'))
    for label in('FLAGS','ROUTE','DISPATCH','NESTED'):
        get=lambda family:re.search(r'# BEGIN GX1 '+family+' FROZEN DEV '+label+r' 20261209\n.*?# END GX1 '+family+' FROZEN DEV '+label+r' 20261209\n',shell,re.S).group(0)
        new=get('DIRECTION PATH')
        for actual,previous in replacements:new=new.replace(actual,previous)
        assert new==get('DYNAMIC'),label
    assert len(re.findall(r'^  --setenv=GX1_NATIVE_M5_DIRECTION_PATH_FROZEN_DEV(?:_ROLE|_PLAN_JSON|_PLAN_SHA256)?=',shell,re.M))==4


@pytest.mark.parametrize('ambient',['GX1_NATIVE_M5_DIRECTION_PATH_FROZEN_DEV=true',
    'GX1_NATIVE_M5_DIRECTION_PATH_FROZEN_DEV_ROLE=frozen_dev',
    'GX1_NATIVE_M5_DIRECTION_PATH_FROZEN_DEV_UNQUALIFIED=true'])
def test_direction_path_DEV_capped_rejects_ambient_authority(ambient):
    import re,subprocess
    shell=(Path(__file__).resolve().parents[1]/'scripts/gx1_capped_run.sh').read_text()
    flags=re.search(r'# BEGIN GX1 DIRECTION PATH FROZEN DEV FLAGS 20261209\n.*?# END GX1 DIRECTION PATH FROZEN DEV FLAGS 20261209\n',shell,re.S).group(0)
    result=subprocess.run(['bash','-c','set -euo pipefail\n'+ambient+'\n'+flags],text=True,capture_output=True,env={'PATH':'/usr/bin:/bin'})
    assert result.returncode==75 and'FATAL:'in result.stderr


@pytest.mark.parametrize('digit',['0','1','9'])
def test_direction_path_windows_7digit_boot_timestamp_parses_without_changing_identity(digit):
    from datetime import datetime,timezone
    import copy
    boot={'physical_windows_boot_id':19,'windows_boot_utc':'2026-12-09T12:59:23.500000'+digit+'Z',
          'wsl_boot_id':'256388d1-07b8-422a-8fac-48863143a9e1'}
    original=copy.deepcopy(boot)
    actual=e._first_side_reboot_boot(boot)
    assert actual==datetime(2026,12,9,12,59,23,500000,tzinfo=timezone.utc)
    assert boot==original


@pytest.mark.parametrize('suffix',['Z','+00:00'])
def test_direction_path_INITIAL_metadata_accepts_actual_Windows_precision(suffix):
    import importlib.util
    from datetime import datetime,timezone
    path=e.EVIDENCE/'gx1_direction_path_initial_metadata_prepare_20261209_002.py'
    spec=importlib.util.spec_from_file_location('gx1_direction_path_timestamp_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.stamp('2026-12-09T12:59:23.5000000'+suffix)==datetime(2026,12,9,12,59,23,500000,tzinfo=timezone.utc)
    with pytest.raises(ValueError):module.stamp('2026-12-09T12:59:23.500000+01:00')


def test_direction_path_training_supplemental_collector_rebind_preserves_all31_reboot_functions():
    import ast,hashlib,json
    E=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
    old=E/'gx1_direction_path_physical_reboot_20261209_001.py';new=E/'gx1_direction_path_physical_reboot_20261209_002.py'
    scope_path=E/'M5_DIRECTION_PATH_PHYSICAL_REBOOT_SOURCE_SCOPE_20261209_002.json'
    # This test preserves the historical002 proof; the current binding is checked below.
    assert hashlib.sha256(scope_path.read_bytes()).hexdigest()=='745c1f8d1bbaa17c70b2fcf2b431398e5da6f4f6d6fa68da2a95269f1134e600'
    assert hashlib.sha256(old.read_bytes()).hexdigest()=='4d2476d5f0f9b452e56bae2f967a3eea2ea1ef7dbea01f17fb2271fb189e2b00'
    assert hashlib.sha256(new.read_bytes()).hexdigest()=='80f2570537c47b081cef3f5a6104f121fc51151955839164117a93261c2066fa'
    before=ast.parse(old.read_text());after=ast.parse(new.read_text())
    functions=lambda tree:{n.name:ast.dump(n,include_attributes=False)for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    assert len(functions(before))==31 and functions(before)==functions(after)
    allowed={'SELF','SCOPE','COLLECTOR','COLLECTOR_SHA'}
    unchanged=lambda tree:ast.dump(ast.Module(body=[n for n in tree.body if not(isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id in allowed for t in n.targets))],type_ignores=[]),include_attributes=False)
    assert unchanged(before)==unchanged(after)
    scope=json.loads(scope_path.read_text());prior=json.loads((E/'M5_DIRECTION_PATH_PHYSICAL_REBOOT_SOURCE_SCOPE_20261209_001.json').read_text())
    for key in('data_scope','training_scope','model_function','model_contract_sha256','roles','names','receipt_schema','backup_authority_schema','initial_maintenance_pending_exception','collector_identity_proof'):
        assert scope[key]==prior[key],key
    assert scope['collector_source']=={'path':str(E/'gx1_direction_path_host_inventory_20261209_001.py'),'sha256':'e24fc071f45af27766e278b6e63701787f9ff0328f9def1f06daafbd9e096698'}
    assert scope['private_helper_authorized']==str(new)
    assert all(scope[k]is False for k in('physical_reboot_already_user_authorized','actual_reboot_or_training_authority_granted_by_this_scope',
        'execution_authorized','training_authorized','TEST_authorized','NN_authorized','launch_authorized','genuine_payload_reads_authorized','ONLINE_function_changed'))


def test_direction_path_training_supplemental_reboot_scope_closes_actual_identity_tests_observation_and_Mac_evidence():
    import hashlib,json
    scope=json.loads(Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_DIRECTION_PATH_PHYSICAL_REBOOT_SOURCE_SCOPE_20261209_002.json').read_text())
    refs=e._first_side_reboot_direct_refs(scope);members={(v['path'],v['sha256'])for v in refs}
    read=lambda ref:json.loads(Path(ref['path']).read_text())
    supplemental=read(scope['supplemental_collector_scope']);cpu=read(scope['supplemental_collector_CPU_qualification'])
    required=[scope['previous_direction_path_physical_scope'],scope['previous_direction_path_physical_helper'],
        scope['collector_identity_proof'],*list(v for v in supplemental.values()if type(v)is dict and set(v)=={'path','sha256'}),
        scope['supplemental_collector_observation'],scope['supplemental_collector_SOURCE_manifest'],
        scope['supplemental_collector_SOURCE_receipt'],scope['supplemental_collector_observation_Mac_readback']]
    assert all((v['path'],v['sha256'])in members for v in required)
    for ref in refs:
        assert Path(ref['path']).suffix in('.json','.py','.sh','.ps1')
        assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
    assert cpu['exit_code']==0 and cpu['source_unchanged']is True
    observation=read(scope['supplemental_collector_observation'])
    assert observation['source']==observation['source_bookend']==scope['collector_source']and observation['complete']is True
    manifest=read(scope['supplemental_collector_SOURCE_manifest']);receipt=read(scope['supplemental_collector_SOURCE_receipt'])
    assert manifest['schema_version']=='gx1_private_diagnostic_source_preservation_v1'and manifest['label']=='SUPPLEMENTAL_PRIVATE_SOURCE'
    assert receipt['schema_version']=='gx1_private_diagnostic_source_readback_receipt_v1'
    assert receipt['manifest_sha256']==scope['supplemental_collector_SOURCE_manifest']['sha256']and receipt['members_verified']==len(manifest['files'])==8
    assert all(receipt[k]is True for k in('separate_mac_disk','F_FULLFSYNC','independent_member_readback','source_bookends'))


def test_direction_path_historical_host_repair_scope_preserves_reboot_and_explicit_evidence():
    import ast,hashlib,json
    E=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
    ref=lambda p:{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    scope_path=E/'M5_DIRECTION_PATH_PHYSICAL_REBOOT_SOURCE_SCOPE_20261210_001.json'
    assert ref(scope_path)=={'path':str(scope_path),'sha256':'f8fe05aeffe03470da477f29d3b0012c40f260ab299b1f1fbda7151b34aed2e3'}
    scope=json.loads(scope_path.read_text());prior=json.loads((E/'M5_DIRECTION_PATH_PHYSICAL_REBOOT_SOURCE_SCOPE_20261209_002.json').read_text())
    old=E/'gx1_direction_path_physical_reboot_20261209_002.py';new=E/'gx1_direction_path_physical_reboot_20261210_001.py'
    assert ref(new)['sha256']=='a11654ebffdb06598b90b46cd8565dbe8b43db010712dc5cec6f16d6f5f3a80e'
    before,after=ast.parse(old.read_text()),ast.parse(new.read_text())
    functions=lambda tree:{n.name:ast.dump(n,include_attributes=False)for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    assert len(functions(before))==31 and functions(before)==functions(after)
    allowed={'SELF','SCOPE','COLLECTOR','COLLECTOR_SHA'}
    unchanged=lambda tree:ast.dump(ast.Module(body=[n for n in tree.body if not(isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id in allowed for t in n.targets))],type_ignores=[]),include_attributes=False)
    assert unchanged(before)==unchanged(after)
    for key in('data_scope','training_scope','model_function','model_contract_sha256','roles','names','receipt_schema','backup_authority_schema','initial_maintenance_pending_exception','collector_identity_proof','supplemental_collector_scope','supplemental_collector_CPU_qualification','supplemental_collector_observation','supplemental_collector_SOURCE_manifest','supplemental_collector_SOURCE_receipt','supplemental_collector_observation_Mac_readback'):
        assert scope[key]==prior[key],key
    assert scope['evidence'][:len(prior['evidence'])]==prior['evidence']
    collector=ref(E/'gx1_direction_path_host_inventory_20261210_001.py')
    assert collector['sha256']=='6cf83136c5d903964936da07f6f5e3c34134bf2f3533fcad838b59fb2ab5d489'and scope['collector_source']==collector
    required=[collector,*[ref(E/leaf)for leaf in('M5_DIRECTION_PATH_HOST_INVENTORY_SOURCE_SCOPE_20261210_001.json','test_direction_path_deleted_dbus_20261210_001.py','M5_DIRECTION_PATH_HOST_REPAIR_FOCUSED_CPU_20261210_001_RECEIPT.json','M5_DIRECTION_PATH_REGIDLEBACKUP_NATIVE_DIAG_20261210_001.json','M5_DIRECTION_PATH_REGIDLEBACKUP_QUEUED_BINDING_20261210_001.json')]]
    members={(v['path'],v['sha256'])for v in e._first_side_reboot_direct_refs(scope)}
    assert all((v['path'],v['sha256'])in members for v in required)
    cpu=json.loads((E/'M5_DIRECTION_PATH_HOST_REPAIR_FOCUSED_CPU_20261210_001_RECEIPT.json').read_text())
    assert cpu['tests']==36 and cpu['exit_code']==0 and cpu['source_unchanged']and cpu['source_bookends']and cpu['policy_bookend']
    assert scope['private_helper_authorized']==str(new)
    assert all(scope[k]is False for k in('physical_reboot_already_user_authorized','actual_reboot_or_training_authority_granted_by_this_scope','execution_authorized','training_authorized','TEST_authorized','NN_authorized','launch_authorized','genuine_payload_reads_authorized','ONLINE_function_changed'))



def test_direction_full_day_namespace_report_names_and_chunk_geometry_are_exact():
    assert e.DIRECTION_PATH_MODEL_FUNCTION == 'native_m5_direction_full_day'
    assert e.DIRECTION_PATH_SCHEMA == 'gx1_native_m5_direction_full_day_v1_plan'
    assert e.DIRECTION_PATH_TRAINING_SCHEMA == 'gx1_native_m5_direction_full_day_training_v1_plan'
    assert e.DIRECTION_PATH_NAMES == {'data':'M5_DIRECTION_FULL_DAY_DATA_20261210_001',
        'initial':'M5_DIRECTION_FULL_DAY_INITIAL_20261210_001'}
    assert e.DIRECTION_PATH_TRAINING_NAMES == {'warm':'M5_DIRECTION_FULL_DAY_WARM_20261210_001',
        'cold':'M5_DIRECTION_FULL_DAY_COLD_20261210_001','scientific':'M5_DIRECTION_FULL_DAY_SCI_20261210_001'}
    assert e.DIRECTION_PATH_SCOPE == {'path':str(e.EVIDENCE/'M5_DIRECTION_FULL_DAY_SOURCE_20261210_001_SCOPE.json'),
        'sha256':'cc813ca1feb464f2f55069d6eb736cd964346443c76fa56ccd17353d5c405734'}
    assert e.DIRECTION_PATH_DATA_LIMITS['direction_path_projection_calls'] == 87
    assert e.DIRECTION_PATH_DATA_LIMITS['target_statistics_fits'] == e.DIRECTION_PATH_DATA_LIMITS['prior_fits'] == 1
    reports = e.direction_path_report_names()
    expected = {reference:{'per_tf':{tf:'DIRECTION_PATH_METRICS_'+tag+'_'+tf+'.json'
            for tf in ('M5','M15','H1','H4','D1')},'raw':'DIRECTION_PATH_METRICS_'+tag+'_RAW.json'}
        for reference,tag in (('model','MODEL'),('own_INITIAL_F32','INITIAL'),('frozen_TRAIN_F64','TRAIN'))}
    assert reports == expected
    names = [name for value in reports.values() for name in (*value['per_tf'].values(),value['raw'])]
    assert len(names) == len(set(names)) == 18
    assert set(names) <= set(e.direction_path_output_names('initial'))
    assert set(names) <= set(e.direction_path_training_output_names('scientific'))
    assert len(e.direction_path_output_names('initial')) == 23
    assert len(e.direction_path_training_output_names('scientific')) == 52
    for role in ('warm','cold'): assert not set(names)&set(e.direction_path_training_output_names(role))
    reports['model']['per_tf']['D1'] = 'mutated.json'
    assert e.direction_path_report_names() == expected


@pytest.mark.parametrize('fault',['missing','extra'])
def test_direction_full_day_INITIAL_requires_exact_sidecar_inventory(direction_path_campaign,fault):
    path,plan,_ = direction_path_campaign('initial')
    if fault == 'missing': plan['output_names'].remove('DIRECTION_PATH_METRICS_TRAIN_D1.json')
    else: plan['output_names'].append('DIRECTION_PATH_METRICS_UNBOUND_D1.json')
    with pytest.raises(ValueError,match='DIRECTION_PATH_RECIPE_COUNTS_RESOURCES_IO'):
        e.direction_path_launch_facts(path,'a'*64)


@pytest.mark.parametrize('role',['data','initial'])
@pytest.mark.parametrize('fault',['model','schema','name','width'])
def test_direction_full_day_rejects_historical2321_identity(direction_path_campaign,role,fault):
    path,plan,scope = direction_path_campaign(role)
    if fault == 'model': plan['model_function'] = plan['kind'] = 'native_m5_direction_path'
    elif fault == 'schema': plan['schema_version'] = 'gx1_native_m5_direction_path_v1_plan'
    elif fault == 'name': plan['name'] = 'M5_DIRECTION_PATH_'+role.upper()+'_20261209_001'
    elif role == 'data': scope['raw_scalar_outputs'] = 2321
    else: plan['metadata']['model_contract']['raw_scalar_outputs'] = 2321
    with pytest.raises(ValueError): e.direction_path_launch_facts(path,'a'*64)
    with pytest.raises(ValueError): e.launch_facts(path,'a'*64)


@pytest.mark.parametrize('synthetic_M',[123456789,987654321])
def test_direction_full_day_training_M_is_authenticated_scope_value(direction_path_training_campaign,synthetic_M):
    # Synthetic metadata only; this is not a fresh genuine TRAIN-count estimate.
    path,plan,scope,_ = direction_path_training_campaign('warm')
    scope['global_TRAIN_M'] = synthetic_M
    plan['metadata']['model_contract']['direction_path_fit_statistics']['global_TRAIN_M'] = synthetic_M
    assert e.direction_path_training_launch_facts(path,'a'*64)['role'] == 'warm'
    plan['metadata']['model_contract']['direction_path_fit_statistics']['global_TRAIN_M'] += 1
    with pytest.raises(ValueError,match='DIRECTION_PATH_TRAINING_FIXED_RECIPE_COUNTS_IO'):
        e.direction_path_training_launch_facts(path,'a'*64)


@pytest.mark.parametrize('invalid_M',[True,0,-1,123.])
def test_direction_full_day_training_scope_M_requires_positive_exact_integer(direction_path_training_campaign,invalid_M):
    path,plan,scope,_ = direction_path_training_campaign('warm')
    scope['global_TRAIN_M'] = invalid_M
    plan['metadata']['model_contract']['direction_path_fit_statistics']['global_TRAIN_M'] = invalid_M
    with pytest.raises(ValueError,match='DIRECTION_PATH_TRAINING_SOURCE_ONLY_SCOPE'):
        e.direction_path_training_launch_facts(path,'a'*64)


@pytest.mark.parametrize('fault',['missing','extra'])
def test_direction_full_day_SCI_requires_exact_sidecar_inventory(direction_path_training_campaign,fault):
    path,plan,_,_ = direction_path_training_campaign('scientific')
    if fault == 'missing': plan['output_names'].remove('DIRECTION_PATH_METRICS_INITIAL_H4.json')
    else: plan['output_names'].append('DIRECTION_PATH_METRICS_UNBOUND_H4.json')
    with pytest.raises(ValueError,match='DIRECTION_PATH_TRAINING_FIXED_RECIPE_COUNTS_IO'):
        e.direction_path_training_launch_facts(path,'a'*64)


def test_direction_full_day_historical_TRAIN_scope_stays_fail_closed(direction_path_training_campaign):
    import hashlib,json
    path,plan,_,docs = direction_path_training_campaign('warm')
    historical_path = Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_DIRECTION_PATH_TRAINING_SOURCE_20261209_001_SCOPE.json')
    raw = historical_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '1c3b25fb5b6e310af7b7e3fcc039a9faadd374a9e704067ad7ae225856508606'
    historical = json.loads(raw)
    assert historical['model_function'] == 'native_m5_direction_path'
    assert historical['model_contract_sha256'] == 'ce310ac883c69b2a83522cebaf2891c54e397df92772025518b044d51e644641'
    docs[plan['inputs']['scope_authorization']['path']] = historical
    with pytest.raises(ValueError,match='DIRECTION_PATH_TRAINING_SOURCE_ONLY_SCOPE'):
        e.direction_path_training_launch_facts(path,'a'*64)
