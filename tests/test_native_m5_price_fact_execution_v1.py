"""Synthetic metadata-only admission tests; no payload decode, model or CUDA."""
import copy
import hashlib
import json
from pathlib import Path
import pytest
from gx1.contracts import native_m5_price_fact_execution_v1 as e
from gx1.models import native_m5_price_fact_direction_v1 as model
from tests.test_native_m5_low_adverse_mean_v1 import setup,joint_setup
from tests.test_native_m5_dynamic_transition_model_v1 import direction_path_setup
from tests.test_native_m5_price_fact_objective_v1 import price_case


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=value if isinstance(value,bytes)else(json.dumps(value,sort_keys=True,separators=(',',':'))+'\n').encode()
    path.write_bytes(raw);return {'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()}


@pytest.fixture
def campaign(tmp_path,monkeypatch,price_case):
    repo=tmp_path/'repo';runs=tmp_path/'runs';repo.mkdir();runs.mkdir()
    monkeypatch.setattr(e,'REPO',repo);monkeypatch.setattr(e,'EVIDENCE',runs)
    args,base,_,task,stats=price_case
    spec=model.price_fact_contract(**{k:v for k,v in args.items()if k!='device'},
        price_fact_task_contract=task,price_fact_fit_statistics=stats)
    monkeypatch.setattr(e,'BASE_MODEL_SHA',base['contract_sha256']);monkeypatch.setattr(e,'BASE_FULL_DAY_M',stats['base_full_day_global_TRAIN_M'])
    monkeypatch.setattr(e,'TRAIN_ROWS',4);monkeypatch.setattr(e,'TRAIN_END_NS',task['fit_cutoff_ns'])
    monkeypatch.setattr(e.old,'joint_batch_support',lambda value:value)
    base_root=runs/'M5_DIRECTION_FULL_DAY_DATA_20261210_001';monkeypatch.setattr(e,'_BASE_ROOT',base_root)
    shared={}
    for key in e.DATA_INPUTS-{'scope_authorization',*e.BASE_DATA_REFS}:
        binary=key in{'target_arrays','direction_path_target_arrays','raw_tape'}
        shared[key]=put(tmp_path/(key+('.npz'if binary else'.json')),b'never-decoded-fixture'if binary else{})
    shared['normalization']=put(tmp_path/'normalization.json',args['input_normalization'])
    shared['input_binding']=put(tmp_path/'input_binding.json',args['input_binding'])
    feature_archive=put(tmp_path/'FEATURE_INPUTS.npz',b'never-decoded-fixture');feature_snapshot=put(tmp_path/'FEATURE_INPUTS.json',{})
    shared['recipe_reference']=put(tmp_path/'recipe.json',{'inputs':{'feature_archive':feature_archive,'feature_snapshot':feature_snapshot}})
    base_outputs={k:shared[k]for k in('direction_path_target_arrays','direction_path_target_certificate','direction_path_task_contract','direction_path_fit_statistics')}
    base_plan=put(runs/'BASE_PLAN.json',{'inputs':shared})
    base_claim=put(base_root/'CLAIM.json',{})
    base_result=put(base_root/'RESULT.json',{'complete':True,'data_qualified':True,'training_performed':False,
        'claim':base_claim,'plan':base_plan,'model_contract':base,'outputs':base_outputs})
    base_terminal=put(base_root/'TERMINAL.json',{'status':'COMPLETE','exit_code':0,'result':base_result,'claim':base_claim})
    base_qualification=put(base_root/'DATA_QUALIFICATION.json',{})
    base_refs=dict(zip(('base_full_day_data_result','base_full_day_data_terminal','base_full_day_data_qualification'),
        (base_result,base_terminal,base_qualification)));monkeypatch.setattr(e,'BASE_DATA_REFS',base_refs)
    shared.update(base_refs)
    members=[*base_refs.values(),base_plan,*base_outputs.values()]
    manifest=put(runs/'BASE_FINAL_MANIFEST.json',{'run_id':base_root.name,'label':'FINAL','plan':base_plan,'files':[{**v,'bytes':Path(v['path']).stat().st_size,'member':'files/'+str(i).zfill(6)}for i,v in enumerate(members)]})
    receipt=put(runs/'BASE_FINAL_RECEIPT.json',{'run_id':base_root.name,'label':'FINAL','plan':base_plan,
        'manifest_sha256':manifest['sha256'],'members_verified':len(members),'separate_mac_disk':True,
        'F_FULLFSYNC':True,'independent_member_readback':True})
    owners={}
    for key in e.SOURCE_REQUIRED:owners[key]=put(repo/key,b'# source fixture\n')['sha256']
    scope={'schema':e.SCHEMA,'model_function':e.MODEL_FUNCTION,'raw_scalar_outputs':7250,'roles':['data','initial'],
        'names':e.DATA_INITIAL_NAMES,'TRAIN_rows':4,'source_preparation_authorized':True,'source_only_not_job_admission':True,
        **{k:False for k in('execution_authorized','training_authorized','heavy_payload_authorized','TEST_authorized')},
        'base_data':shared,'base_full_day_DATA_FINAL':{'manifest':manifest,'receipt':receipt},
        'source_owner_paths':sorted(owners),'source_owner_count':len(owners),'recipe':e.RECIPE,'architecture':args['architecture']}
    scope_ref=put(runs/'SOURCE_SCOPE.json',scope);monkeypatch.setattr(e,'SCOPE',scope_ref)
    q=put(runs/'Q.json',{'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':'synthetic_head',
        'scope_authorization':scope_ref,'operator':{'path':str(repo/e.WORKER),'sha256':owners[e.WORKER]},'source_owner_scopes':{e.SCHEMA:owners}})
    def make(role):
        inputs={**shared,'scope_authorization':scope_ref}
        if role=='initial':
            inputs={k:v for k,v in inputs.items()if k not in('raw_plan','raw_result','raw_tape')}
            inputs.update(feature_archive=feature_archive,feature_snapshot=feature_snapshot)
            data=runs/e.NAMES['data'];outputs={}
            for key,leaf in(('price_fact_target_arrays','PRICE_FACT_TARGETS.npz'),('price_fact_target_certificate','PRICE_FACT_TARGET_CERTIFICATE.json'),
                ('price_fact_task_contract','PRICE_FACT_TASK_CONTRACT.json'),('price_fact_fit_statistics','PRICE_FACT_FIT_STATISTICS.json'),('data_qualification','DATA_QUALIFICATION.json')):
                outputs[key]=put(data/leaf,b'never-decoded-fixture'if leaf.endswith('.npz')else{})
            claim=put(data/'CLAIM.json',{})
            result=put(data/'RESULT.json',{'complete':True,'data_qualified':True,'model_ready':True,'training_performed':False,
                'model_contract':spec,'claim':claim,'outputs':outputs})
            terminal=put(data/'TERMINAL.json',{'status':'COMPLETE','exit_code':0,'result':result,'claim':claim})
            inputs.update(outputs,data_result=result,data_terminal=terminal)
        name=e.NAMES[role]
        plan={'schema_version':e.SCHEMA,'model_function':e.MODEL_FUNCTION,'kind':e.MODEL_FUNCTION,'role':role,
            'name':name,'stage':name.lower(),'profile':e.MODEL_FUNCTION+('_data_cpu_v1'if role=='data'else'_initial_cuda_v1'),
            'output_root':str(runs/name),'max_invocations':1,'inputs':inputs,'source_owners':owners,
            'source_owner_count':len(owners),'source_commit':'synthetic_head','operator':{'path':str(repo/e.WORKER),'sha256':owners[e.WORKER]},
            'source_qualification':q,'recipe':copy.deepcopy(e.RECIPE),'architecture':args['architecture'],
            'execution':e.execution_profile(role),'limits':e.role_limits(role),'output_names':e.output_names(role),
            'metadata':{'batch_support':{'test_only':True},**({'model_contract':spec,'runtime':{'observed_utc':'synthetic','versions':'same'}}if role=='initial'else{})},
            **{k:False for k in e.NO_AUTHORITY}}
        plan['physical_io']=e.physical_io(plan);path=runs/(name+'_PLAN.json');binding=put(path,plan)
        return path,plan,binding
    return make


@pytest.mark.parametrize('role,opens,outputs',[('data',8,8),('initial',18,26)])
def test_exact_new_roles_and_physical_counts_without_payload_reads(campaign,role,opens,outputs):
    path,plan,binding=campaign(role);facts=e.launch_facts(path,binding['sha256'])
    assert facts['role']==role and plan['physical_io']['total_payload_opens']==opens
    assert len(plan['output_names'])==outputs and plan['limits']['optimizer_updates']==0
    assert len(plan['inputs'])==(19 if role=='data'else 25)
    assert plan['inputs']['target_arrays']['path']not in plan['physical_io']['per_path_open_counts']if role=='data'else True
    assert len(e.SCRATCH_CONTRACT['leaf_names'])==5 and e.SCRATCH_CONTRACT['directory_prefix']=='gx1-price-fact-targets-'


@pytest.mark.parametrize('fault',['extra_input','legacy_kind','old6386width','resource','bool_count','output','duplicate_payload','scope','extra_owner','source_q'])
def test_misbound_metadata_source_resources_and_legacy_generation_fail_closed(campaign,fault):
    path,plan,_=campaign('initial')
    if fault=='extra_input':plan['inputs']['future_price_mask']=plan['inputs']['native_manifest']
    elif fault=='legacy_kind':plan['model_function']='native_m5_direction_full_day'
    elif fault=='old6386width':plan['metadata']['model_contract']['raw_scalar_outputs']=6386
    elif fault=='resource':plan['execution']['memory']='24G'
    elif fault=='bool_count':plan['limits']['optimizer_updates']=False
    elif fault=='output':plan['output_names'].append('other_weights.pt')
    elif fault=='duplicate_payload':plan['inputs']['price_fact_target_arrays']=plan['inputs']['target_arrays']
    elif fault=='scope':plan['inputs']['scope_authorization']={**plan['inputs']['scope_authorization'],'sha256':'f'*64}
    elif fault=='extra_owner':plan['source_owners']['unqualified.py']='a'*64;plan['source_owner_count']+=1
    else:
        q=e.read_ref(plan['source_qualification']);q['source_owner_scopes'][e.SCHEMA].pop(e.WORKER)
        plan['source_qualification']=put(Path(plan['source_qualification']['path']),q)
    binding=put(path,plan)
    with pytest.raises((ValueError,KeyError)):e.launch_facts(path,binding['sha256'])


@pytest.mark.parametrize('role',['warm','cold','scientific'])
def test_future_training_names_are_declared_but_have_no_execution_interface(role):
    assert e.NAMES[role]==e.TRAINING_NAMES[role]
    with pytest.raises(ValueError,match='TRAINING_UNQUALIFIED'):e.role_limits(role)
    with pytest.raises(ValueError,match='TRAINING_UNQUALIFIED'):e.training_launch_facts('/unbound','a'*64)


def test_unbound_source_scope_is_never_replaced_by_default(campaign,monkeypatch):
    path,_,binding=campaign('data');monkeypatch.setattr(e,'SCOPE',{'path':str(path.parent/'UNBOUND_SCOPE.json'),'sha256':None})
    with pytest.raises(ValueError):e.launch_facts(path,binding['sha256'])


@pytest.mark.parametrize('fault',['CLI','unknown_protected','other_native','global_training','claimed','wrong_power','runtime'])
def test_exact_CLI_environment_policy_power_and_runtime_before_NN(campaign,monkeypatch,fault):
    path,plan,binding=campaign('initial');gate={'plan':binding,'source_qualification':plan['source_qualification'],
        'status':'PREPARED_NOT_ADMITTED','execution_authorized':False,'max_invocations':1,'claimed_invocations':0,
        'completed_invocations':0,'remaining_invocations':0,**{k:False for k in('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized')}}
    policy={**{k:False for k in e.FLAGS},plan['stage']:gate}
    if fault=='global_training':policy['training_enabled']=True
    if fault=='claimed':gate['claimed_invocations']=1
    pref=put(path.parent/'POLICY.json',policy)
    bound={'plan':binding,'plan_value':plan,'preflight':True,'output_root':plan['output_root'],'policy':pref,
        'documents':{},'payload_guard':{'physical_payload_opens':{}},'live_runtime':copy.deepcopy(plan['metadata']['runtime'])}
    env=e.environment_binding(path,binding['sha256'],'initial',plan['execution'])
    argv=[str(e.REPO/e.WORKER),'--plan-json',str(path),'--plan-sha256',binding['sha256'],'--preflight']
    if fault=='CLI':argv.insert(-1,'--allow-training')
    elif fault=='unknown_protected':env[e.PREFIX+'_UNBOUND']='true'
    elif fault=='other_native':env['GX1_NATIVE_UNRELATED']='true'
    elif fault=='runtime':bound['live_runtime']['versions']='changed'
    power={'exact_power_verified_before_NN':True,'target_power_limit_w':250 if fault=='wrong_power'else 200}
    with pytest.raises(ValueError):
        e.require_execution(path,binding['sha256'],'initial',bound_metadata=bound,environ=env,argv=argv,
            executable=str(e.REPO/'.venv/bin/python'),cwd=e.REPO,trainer_check=lambda:{'guard':True},power_check=lambda b:power)


def test_initial_preflight_with_exact_signed_power_has_no_training_authority(campaign):
    path,plan,binding=campaign('initial');gate={'plan':binding,'source_qualification':plan['source_qualification'],
        'status':'PREPARED_NOT_ADMITTED','execution_authorized':False,'max_invocations':1,'claimed_invocations':0,
        'completed_invocations':0,'remaining_invocations':0,**{k:False for k in('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized')}}
    pref=put(path.parent/'POLICY.json',{**{k:False for k in e.FLAGS},plan['stage']:gate})
    bound={'plan':binding,'plan_value':plan,'preflight':True,'output_root':plan['output_root'],'policy':pref,
        'documents':{},'payload_guard':{'physical_payload_opens':{}},'live_runtime':copy.deepcopy(plan['metadata']['runtime'])}
    result=e.require_execution(path,binding['sha256'],'initial',bound_metadata=bound,
        environ=e.environment_binding(path,binding['sha256'],'initial',plan['execution']),
        argv=[str(e.REPO/e.WORKER),'--plan-json',str(path),'--plan-sha256',binding['sha256'],'--preflight'],
        executable=str(e.REPO/'.venv/bin/python'),cwd=e.REPO,trainer_check=lambda:{'guard':True},
        power_check=lambda b:{'exact_power_verified_before_NN':True,'target_power_limit_w':200})
    assert result['preflight']is True and result['initial_baseline_authority_granted']is False
    assert result['training_authority_granted']is result['bounded_update_authority_granted']is result['scientific_fit_authority_granted']is False


@pytest.mark.parametrize('fault',[None,'wrong_execution','missing_source_owner','not_fsynced','duplicate_member'])
def test_actual_SOURCE_proof_binds_backup_authority_to_execution_plan_and_all_sources(campaign,fault):
    path,plan,binding=campaign('data')
    authority={'execution_plan':binding,'name':plan['name'],'run_id':plan['name'],'role':'data','model_function':e.MODEL_FUNCTION,
        'source_commit':plan['source_commit'],'source_qualification':plan['source_qualification']}
    if fault=='wrong_execution':authority['execution_plan']={**binding,'sha256':'f'*64}
    auth=put(path.parent/(plan['name']+'_BACKUP_PLAN.json'),authority)
    required=[binding,plan['operator'],plan['source_qualification'],*[{'path':str(e.REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]]
    members=list({v['path']:v for v in required}.values())
    if fault=='missing_source_owner':members=[v for v in members if v['path']!=str(e.REPO/'gx1/contracts/native_m5_price_fact_execution_v1.py')]
    if fault=='duplicate_member':members.append(members[0])
    manifest=put(path.parent/'OWN_SOURCE_MANIFEST.json',{'run_id':plan['name'],'label':'SOURCE','plan':auth,'files':[{**v,'bytes':Path(v['path']).stat().st_size,'member':'files/'+str(i).zfill(6)}for i,v in enumerate(members)]})
    receipt=put(path.parent/'OWN_SOURCE_RECEIPT.json',{'run_id':plan['name'],'label':'SOURCE','plan':auth,
        'manifest_sha256':manifest['sha256'],'members_verified':len(members),'separate_mac_disk':True,
        'F_FULLFSYNC':fault!='not_fsynced','independent_member_readback':True})
    gate={'SOURCE_backup_verified':True,'SOURCE_backup':{'manifest':manifest,'receipt':receipt}}
    if fault is None:e._source_backup(gate,plan,binding)
    else:
        with pytest.raises(ValueError):e._source_backup(gate,plan,binding)


def test_DATA_preflight_reuses_exact_audit_kernel_and_lock_with_no_NN_guard(campaign,monkeypatch):
    path,plan,binding=campaign('data');calls=[]
    gate={'plan':binding,'source_qualification':plan['source_qualification'],'status':'PREPARED_NOT_ADMITTED',
        'execution_authorized':False,'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':0,
        **{k:False for k in('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized')}}
    pref=put(path.parent/'POLICY.json',{**{k:False for k in e.FLAGS},plan['stage']:gate})
    bound={'plan':binding,'plan_value':plan,'preflight':True,'output_root':plan['output_root'],'policy':pref,
        'documents':{},'payload_guard':{'physical_payload_opens':{}}}
    monkeypatch.setattr(e.guards,'require_capped_cpu_audit_execution',lambda:calls.append('audit')or{'audit':True})
    monkeypatch.setattr(e.old,'require_first_side_data_kernel',lambda proof:calls.append(('kernel',proof)))
    monkeypatch.setattr(e.guards,'require_capped_lock_ancestry',lambda:calls.append('lock'))
    def no_NN():raise AssertionError('DATA must not enter any CUDA trainer guard')
    result=e.require_execution(path,binding['sha256'],'data',bound_metadata=bound,
        environ=e.environment_binding(path,binding['sha256'],'data',plan['execution']),
        argv=[str(e.REPO/e.WORKER),'--plan-json',str(path),'--plan-sha256',binding['sha256'],'--preflight'],
        executable=str(e.REPO/'.venv/bin/python'),cwd=e.REPO,trainer_check=no_NN,power_check=lambda b:no_NN())
    assert calls==['audit',('kernel',{'audit':True}),'lock']and result['training_authority_granted']is False


@pytest.mark.parametrize('entrypoint',['metadata','inspect','run'])
def test_current_DATA_INITIAL_namespace_routes_through_canonical_owner(monkeypatch,entrypoint):
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit import native_m5_price_fact_study_v1 as price_study
    owner=e.old if entrypoint=='metadata'else study
    attribute='launch_facts'if entrypoint=='metadata'else entrypoint
    target=e if entrypoint=='metadata'else price_study
    names={'data':'M5_PRICE_FACT_FULL_DAY_DATA_20261210_001',
        'initial':'M5_PRICE_FACT_FULL_DAY_INITIAL_20261210_002'}
    monkeypatch.setattr(e,'DATA_INITIAL_NAMES',names)
    calls=[]
    def selected(*args,**kwargs):calls.append((args,kwargs));return 'current_price_route'
    def legacy(*args,**kwargs):raise AssertionError('current002 must enter price metadata/runtime route')
    monkeypatch.setattr(target,attribute,selected)
    monkeypatch.setattr(owner,'_before_price_fact_'+attribute,legacy)
    for name in names.values():
        path=Path('/synthetic')/(name+'_PLAN.json')
        kwargs={}if entrypoint=='metadata'else {'admitted':False}if entrypoint=='inspect'else {'preflight':True}
        assert getattr(owner,attribute)(path,'a'*64,**kwargs)=='current_price_route'
        assert calls[-1]==((path,'a'*64),kwargs)


@pytest.mark.parametrize('entrypoint',['metadata','inspect','run'])
@pytest.mark.parametrize('name',['M5_PRICE_FACT_FULL_DAY_INITIAL_20261210_001',
    'M5_PRICE_FACT_FULL_DAY_WARM_20261210_001','M5_PRICE_FACT_FULL_DAY_COLD_20261210_001',
    'M5_PRICE_FACT_FULL_DAY_SCI_20261210_001'])
def test_consumed_INITIAL_and_unqualified_TRAIN_cannot_enter_new_price_route(monkeypatch,entrypoint,name):
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit import native_m5_price_fact_study_v1 as price_study
    owner=e.old if entrypoint=='metadata'else study
    attribute='launch_facts'if entrypoint=='metadata'else entrypoint
    target=e if entrypoint=='metadata'else price_study
    def forbidden(*args,**kwargs):raise AssertionError('consumed001 or unqualifiedTRAIN entered current price route')
    def rejected(*args,**kwargs):raise ValueError('LEGACY_ROUTE_REJECTED')
    monkeypatch.setattr(target,attribute,forbidden)
    monkeypatch.setattr(owner,'_before_price_fact_'+attribute,rejected)
    kwargs={}if entrypoint=='metadata'else {'admitted':False}if entrypoint=='inspect'else {'preflight':True}
    with pytest.raises(ValueError,match='LEGACY_ROUTE_REJECTED'):
        getattr(owner,attribute)(Path('/synthetic')/(name+'_PLAN.json'),'a'*64,**kwargs)
