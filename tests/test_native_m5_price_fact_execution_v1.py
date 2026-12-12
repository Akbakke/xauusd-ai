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
    names={**e.NAMES,'initial':'M5_PRICE_FACT_FULL_DAY_INITIAL_20261211_001'}
    monkeypatch.setattr(e,'NAMES',names);monkeypatch.setattr(e,'DATA_INITIAL_NAMES',{k:names[k]for k in('data','initial')})
    monkeypatch.setattr(e,'REPORT_NAME','M5_PRICE_FACT_FULL_DAY_INITIAL_REPORT_20261211_001')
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
    for key in e.REPORT_SOURCE_REQUIRED:owners[key]=put(repo/key,b'# source fixture\n')['sha256']
    scope={'schema':e.SCHEMA,'model_function':e.MODEL_FUNCTION,'raw_scalar_outputs':7250,'roles':['data','initial'],
        'names':e.DATA_INITIAL_NAMES,'TRAIN_rows':4,'source_preparation_authorized':True,'source_only_not_job_admission':True,
        **{k:False for k in('execution_authorized','training_authorized','heavy_payload_authorized','TEST_authorized')},
        'base_data':shared,'base_full_day_DATA_FINAL':{'manifest':manifest,'receipt':receipt},
        'source_owner_paths':sorted(owners),'source_owner_count':len(owners),'recipe':e.RECIPE,'architecture':args['architecture']}
    scope_ref=put(runs/'SOURCE_SCOPE.json',scope);monkeypatch.setattr(e,'SCOPE',scope_ref)
    q=put(runs/'Q.json',{'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':'synthetic_head',
        'scope_authorization':scope_ref,'operator':{'path':str(repo/e.WORKER),'sha256':owners[e.WORKER]},'source_owner_scopes':{e.SCHEMA:owners}})
    report_scope={'schema':e.REPORT_SCHEMA,'role':e.REPORT_ROLE,'name':e.REPORT_NAME,'model_function':e.MODEL_FUNCTION,
        'source_preparation_authorized':True,**{k:False for k in('execution_authorized','training_authorized','heavy_payload_authorized','TEST_authorized')},
        'capture_name':names['initial'],'capture_scope_authorization':scope_ref,
        'model_contract_sha256':spec['contract_sha256'],'global_TRAIN_M':spec['global_TRAIN_M'],
        'source_owner_paths':sorted(owners),'source_owner_count':len(owners),'capture_preservation_label':'FORWARD_CAPTURE',
        'capture_backup_authority_schema':'gx1_price_fact_forward_capture_physical_backup_v1',
        'execution':{**e.REPORT_CPU_RESOURCES,'outer_seconds':9000,'internal_seconds':8970}}
    monkeypatch.setattr(e,'REPORT_SCOPE',put(runs/'M5_PRICE_FACT_FULL_DAY_REPORT_SOURCE_20261211_001_SCOPE.json',report_scope))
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
            'metadata':{'batch_support':{'test_only':True},**({'model_contract':spec,'runtime':{'observed_utc':'synthetic','versions':'same'},'report_source_scope':e.REPORT_SCOPE}if role=='initial'else{})},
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
def test_initial_interface_and_unbound_training_reject_optimizer_roles(role):
    assert e.NAMES[role]==e.TRAINING_NAMES[role]
    with pytest.raises(ValueError,match='TRAINING_UNQUALIFIED'):e.price_fact_role_limits(role)
    with pytest.raises(ValueError,match='CANONICAL_PLAN'):e.training_launch_facts('/unbound','a'*64)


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
        'initial':'M5_PRICE_FACT_FULL_DAY_INITIAL_20261211_001'}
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
    rejection='LEGACY_ROUTE_REJECTED' if entrypoint=='metadata' else 'CANONICAL_PLAN'
    with pytest.raises(ValueError,match=rejection):
        getattr(owner,attribute)(Path('/synthetic')/(name+'_PLAN.json'),'a'*64,**kwargs)


@pytest.mark.parametrize('fault',['missing','wrong','unbound'])
def test_initial_requires_prebound_report_scope_before_any_new_NN(campaign,monkeypatch,fault):
    path,plan,_=campaign('initial')
    if fault=='missing':plan['metadata'].pop('report_source_scope')
    elif fault=='wrong':plan['metadata']['report_source_scope']={**e.REPORT_SCOPE,'sha256':'f'*64}
    else:monkeypatch.setattr(e,'REPORT_SCOPE',None)
    binding=put(path,plan)
    with pytest.raises((ValueError,KeyError)):e.launch_facts(path,binding['sha256'])


@pytest.fixture
def report_case(campaign,tmp_path,monkeypatch):
    path,parent,_=campaign('initial');runs=e.EVIDENCE;spec=parent['metadata']['model_contract']
    actual_initial_limits=e.role_limits('initial');initial_limits={**actual_initial_limits,'NN_forwards':1,
        'forward_rows':4,'provider_packet_gathers':1,'native_projection_calls':1}
    original=e.role_limits;monkeypatch.setattr(e,'role_limits',lambda role:copy.deepcopy(initial_limits)if role=='initial'else original(role))
    parent['limits']=initial_limits
    recorded={'wsl_boot_id':'11111111-1111-1111-1111-111111111111','physical_windows_boot_id':21,
        'gpu':{'uuid':'GPU-11111111-1111-1111-1111-111111111111','total_memory_bytes':24*1024**3},
        'library_versions':{'python':'synthetic','numpy':'synthetic','torch':'synthetic','torch_cuda':'synthetic','cudnn':1}}
    parent['metadata']['runtime']=recorded;capture_plan=put(path,parent)
    process={'pid':12345,'start_ticks':67890,'wsl_boot_id':recorded['wsl_boot_id'],'physical_windows_boot_id':21}
    work={'active_plan':capture_plan,'active_stage':parent['stage'],'prepared_plan':None}
    admission={**dict.fromkeys(e.FLAGS,False),'current_work':{'direction_low_adverse_work':work},parent['stage']:{
        'status':'ADMITTED_ONE_USE','execution_authorized':True,'plan':capture_plan,'source_qualification':parent['source_qualification'],
        'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':1,
        **dict.fromkeys(('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized'),False)}}
    policy=put(e.REPO/'NEXT_RUN_POLICY.json',admission);policy_text=Path(policy['path']).read_text()
    execution={'plan':capture_plan,'role':'initial','preflight':False,'execution':parent['execution'],
        'initial_baseline_authority_granted':True,'training_authority_granted':False,
        'bounded_update_authority_granted':False,'scientific_fit_authority_granted':False,
        'power_proof':{'exact_power_verified_before_NN':True,'target_power_limit_w':200}}
    root=runs/parent['name'];claim_doc={'plan':capture_plan,'role':'initial','pid':process['pid'],'policy':policy,'execution':execution}
    claim=put(root/'CLAIM.json',claim_doc);checkpoint=put(root/'INITIAL.pt',b'opaque-never-decoded-metadata-fixture')
    prediction=put(root/'INITIAL_PREDICTIONS.npz',b'opaque-never-decoded-metadata-fixture')
    scope=e.read_ref(e.REPORT_SCOPE);backup=put(runs/'CAPTURE_BACKUP_PLAN.json',{
        'schema_version':scope['capture_backup_authority_schema'],'phase':'forward_capture','execution_plan':capture_plan,
        'capture_checkpoint':checkpoint,'capture_prediction':prediction,'capture_process':process})
    members=[capture_plan,claim,parent['source_qualification'],checkpoint,prediction]
    manifest=put(runs/'CAPTURE_MANIFEST.json',{'schema_version':'gx1_native_path_physical_manifest_v1',
        'run_id':parent['name'],'label':'FORWARD_CAPTURE','plan':backup,'baseline_qualified':False,
        'forward_capture_authentication_deferred_to_report_cpu_consumer':True,
        'numerical_job_authorized':False,'original_plan_relaunch_authorized':False,'preservation_only_no_reexecution':True,
        'files':[{**v,'member':'files/'+str(i)}for i,v in enumerate(members)]})
    receipt=put(runs/'CAPTURE_RECEIPT.json',{'schema_version':'gx1_price_fact_forward_capture_physical_receipt_v1',
        'run_id':parent['name'],'label':'FORWARD_CAPTURE','plan':backup,'manifest_sha256':manifest['sha256'],
        'members_verified':5,'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True,
        'baseline_qualified':False,'forward_capture_authentication_deferred_to_report_cpu_consumer':True,
        'numerical_job_authorized':False,'original_plan_relaunch_authorized':False,'preservation_only_no_reexecution':True})
    inp={k:parent['inputs'][k]for k in e.REPORT_SHARED_INPUTS}
    inp.update(scope_authorization=e.REPORT_SCOPE,capture_plan=capture_plan,capture_claim=claim,
        capture_checkpoint=checkpoint,capture_prediction=prediction,capture_preservation_manifest=manifest,
        capture_preservation_receipt=receipt,capture_source_qualification=parent['source_qualification'])
    owners=parent['source_owners'];operator={'path':str(e.REPO/e.REPORT_WORKER),'sha256':owners[e.REPORT_WORKER]}
    q=put(runs/'REPORT_Q.json',{'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','scope_authorization':e.REPORT_SCOPE,
        'source_commit':parent['source_commit'],'operator':operator,'source_owner_scopes':{e.REPORT_SCHEMA:owners}})
    cpu={'schema_version':'gx1_price_fact_initial_report_cpu_runtime_v1','observed_utc':'synthetic',
        'source_commit':parent['source_commit'],'wsl_boot_id':'22222222-2222-2222-2222-222222222222',
        'library_versions':{k:v for k,v in recorded['library_versions'].items()if k!='cudnn'},
        'cuda_initialized':False,'no_model_or_checkpoint_opened':True,'cpu_only':True}
    plan={'schema_version':e.REPORT_SCHEMA,'role':e.REPORT_ROLE,'name':e.REPORT_NAME,
        'kind':e.MODEL_FUNCTION+'_initial_report','model_function':e.MODEL_FUNCTION,'stage':e.REPORT_NAME.lower(),
        'profile':e.MODEL_FUNCTION+'_initial_report_cpu_v1','output_root':str(runs/e.REPORT_NAME),'max_invocations':1,
        'inputs':inp,'source_commit':parent['source_commit'],'source_owners':owners,'source_owner_count':len(owners),
        'source_qualification':q,'operator':operator,'recipe':parent['recipe'],'architecture':parent['architecture'],
        'execution':scope['execution'],'limits':e.report_role_limits(),'output_names':e.report_output_names(),
        'metadata':{'model_contract':spec,'cpu_runtime':cpu},**dict.fromkeys(e.NO_AUTHORITY,False)}
    plan['physical_io']=e.report_physical_io(plan);report_path=runs/(e.REPORT_NAME+'_PLAN.json');binding=put(report_path,plan)
    docs={k:e.read_ref(v)for k,v in inp.items()if Path(v['path']).suffix=='.json'}
    state={'state':'a'*64,'full_RNG':'b'*64,'modes':{'':True},'nonpersistent_buffers':'c'*64,'grad_none':True,'CUDA_initialized':True}
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':spec,
        'factory_state':state,'outside':{'frozen':'d'*64},'optimizer_parameter_names':['readout.synthetic']}
    base=spec['base_full_day_model_contract'];rows=spec['FIT_rows'];shapes={'issue_ns':([rows],'<i8'),'source_rows':([rows],'<i8'),
        **{k:([rows,5],'<f4')for k in('activity_logits','certifiability_logits','side_logits')},
        'joint_path_mean_atr':([rows,5,7],'<f4'),'joint_path_prediction_valid':([rows,5,7],'|b1'),
        **{k:([rows,5,len(base['state_horizon_minutes'])],'<f4')for k in base['direction_path_state_output_keys']},
        base['direction_path_hazard_output_key']:([rows,5,len(base['hazard_horizon_minutes'])],'<f4'),
        **{k:([rows,len(base['increment_horizon_minutes'])],'<f4')for k in base['direction_path_increment_output_keys']},
        **{k:([rows,288],'<f4')for k in spec['price_fact_output_keys']}}
    headers={k:{'shape':shape,'dtype':dtype,'sha256':spec['price_fact_task_contract'][k+'_sha256']if k in('issue_ns','source_rows')else'e'*64}
        for k,(shape,dtype)in shapes.items()}
    runtime={'gpu':recorded['gpu'],'cuda_usable_memory_bytes':23*1024**3,'CUBLAS_WORKSPACE_CONFIG':':4096:8','deterministic_algorithms':True,'cudnn_deterministic':True,
        'cudnn_benchmark':False,'matmul_allow_tf32':False,'cudnn_allow_tf32':False,'autocast':False,'parameter_dtype':'float32','device':'cuda:0'}
    deferred={'score_calls','checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips','model_restores'}
    seal={'schema_version':'gx1_native_m5_price_fact_initial_forward_capture_v1',
        'status':'ACTUAL_FULL_TRAIN_FORWARD_CAPTURE_NOT_COMPLETE_BASELINE','complete_baseline':False,'training_authority':False,
        'plan':capture_plan,'claim':claim,'claim_document':claim_doc,'source_commit':parent['source_commit'],
        'source_qualification':parent['source_qualification'],'source_owners':owners,'source_owner_count':len(owners),
        'inputs':parent['inputs'],'input_identities':dict.fromkeys(parent['inputs'],{'synthetic_stat_only':True}),
        'admitted_policy':{'encoding':'utf-8','json_text':policy_text,'sha256':policy['sha256']},'policy':policy,
        'process':process,'planned_runtime':recorded,'runtime':runtime,'recipe':parent['recipe'],'seed':parent['recipe']['seed'],
        'execution':parent['execution'],'factory':factory,'model_contract_sha256':spec['contract_sha256'],
        'state_before':state,'state_after':copy.deepcopy(state),'outside_before':factory['outside'],'outside_after':copy.deepcopy(factory['outside']),
        'planned_final_limits':initial_limits,'counts_before_checkpoint':{k:0 if k in deferred else v for k,v in initial_limits.items()},
        'checkpoint_disk_readback_required_on_any_reuse':True,'producer_checkpoint_readback_claimed_by_this_seal':False,
        'prediction':{'arrays':prediction,'array_headers':headers},'native20_projection':{'synthetic_bound_projection':True}}
    seal['contract_sha256']=hashlib.sha256(json.dumps(seal,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    monkeypatch.setattr(e,'report_source_bookends',lambda _:{'synthetic_source_only':True})
    return {'plan':plan,'path':report_path,'binding':binding,'docs':docs,'scope':scope,'seal':seal,'cpu':cpu}


def reseal(value):
    value['contract_sha256']=hashlib.sha256(json.dumps({k:v for k,v in value.items()if k!='contract_sha256'},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return value


def test_report_exact_metadata26_inputs24_outputs15_opens_without_payload_or_model(report_case,monkeypatch):
    case=report_case;actual=e.read_ref;reads=[]
    def metadata_only(ref):
        assert Path(ref['path']).suffix=='.json';reads.append(ref['path']);return actual(ref)
    monkeypatch.setattr(e,'read_ref',metadata_only)
    facts=e.report_launch_facts(case['path'],case['binding']['sha256'])
    assert facts['role']=='initial_report'and len(case['plan']['inputs'])==26
    assert len(case['plan']['output_names'])==24 and case['plan']['physical_io']['total_payload_opens']==15
    assert len(case['plan']['physical_io']['per_path_open_counts'])==5 and all(case['plan']['limits'][key]==0 for key in e.REPORT_ZERO_WORK)
    assert case['plan']['limits']['checkpoint_loads']==case['plan']['limits']['checkpoint_authentication_decodes']==1
    assert case['plan']['limits']['score_calls']==4 and case['plan']['limits']['report_packets_published']==21
    assert not Path(case['plan']['output_root']).exists()and reads


@pytest.mark.parametrize('fault',['extra_input','shared_ref','old_capture','model','source','float_count','bool_count',
    'resource','output','physical_alias','scope','baseline_claim','FINAL_label','preservation_members'])
def test_report_misbound_source_inputs_envelope_or_copy_only_claim_fails_closed(report_case,fault):
    case=report_case;plan=copy.deepcopy(case['plan']);docs=copy.deepcopy(case['docs'])
    if fault=='extra_input':plan['inputs']['feature_archive']=plan['inputs']['capture_prediction']
    elif fault=='shared_ref':plan['inputs']['normalization']={**plan['inputs']['normalization'],'sha256':'f'*64}
    elif fault=='old_capture':docs['capture_plan']['name']='M5_PRICE_FACT_FULL_DAY_INITIAL_20261210_002'
    elif fault=='model':plan['metadata']['model_contract']['raw_scalar_outputs']=6386
    elif fault=='source':plan['source_commit']='other_source'
    elif fault in('float_count','bool_count'):plan['limits']['NN_forwards']=0. if fault=='float_count'else False
    elif fault=='resource':plan['execution']['memory']='12G'
    elif fault=='output':plan['output_names'].remove('PRICE_FACT_METRICS_MODEL.json')
    elif fault=='physical_alias':plan['inputs']['capture_prediction']=plan['inputs']['target_arrays'];plan['physical_io']=case['plan']['physical_io']
    elif fault=='scope':plan['inputs']['scope_authorization']={**e.REPORT_SCOPE,'sha256':'f'*64}
    elif fault=='baseline_claim':docs['capture_preservation_manifest']['baseline_qualified']=True
    elif fault=='FINAL_label':docs['capture_preservation_receipt']['label']='FINAL'
    else:docs['capture_preservation_manifest']['files'].pop()
    with pytest.raises((ValueError,KeyError)):e.require_report_capture_metadata(plan,docs)


def test_report_capture_metadata_uses_original_admitted_policy_after_current_policy_closes(report_case):
    case=report_case;Path(case['seal']['policy']['path']).write_text('{"current_closed":true}\n')
    actual=e.require_report_forward_capture_metadata(case['plan'],case['docs'],case['seal'])
    assert actual['forward_capture']['admitted_policy']['json_text']==case['seal']['admitted_policy']['json_text']
    assert actual['forward_capture']['counts_before_checkpoint']['checkpoint_writes']==0


@pytest.mark.parametrize('fault',['unsealed','policy_text','policy_rehashed','state','RNG','source','runtime','seed',
    'bool_count','short_forward','old13','F64_header','axis','parent_process','baseline'])
def test_resealed_partial_or_mismatched_forward_capture_is_not_baseline(report_case,fault):
    case=report_case;seal=copy.deepcopy(case['seal'])
    if fault=='unsealed':seal['seed']+=1
    elif fault=='policy_text':seal['admitted_policy']['json_text']+=' '
    elif fault=='policy_rehashed':
        body=json.loads(seal['admitted_policy']['json_text']);body[case['docs']['capture_plan']['stage']]['execution_authorized']=False
        text=json.dumps(body);sha=hashlib.sha256(text.encode()).hexdigest();seal['admitted_policy'].update(json_text=text,sha256=sha)
        seal['policy']['sha256']=sha;seal['claim_document']['policy']['sha256']=sha
    elif fault=='state':seal['state_after']['state']='f'*64
    elif fault=='RNG':seal['state_after']['full_RNG']='f'*64
    elif fault=='source':seal['source_commit']='other'
    elif fault=='runtime':seal['runtime']['autocast']=True
    elif fault=='seed':seal['seed']+=1
    elif fault=='bool_count':seal['counts_before_checkpoint']['score_calls']=False
    elif fault=='short_forward':seal['counts_before_checkpoint']['forward_rows']=3
    elif fault=='old13':seal['prediction']['array_headers'].pop('net_price_up_logit')
    elif fault=='F64_header':seal['prediction']['array_headers']['net_price_mean_bps']['dtype']='<f8'
    elif fault=='axis':seal['prediction']['array_headers']['issue_ns']['sha256']='f'*64
    elif fault=='parent_process':seal['process']['start_ticks']+=1
    else:seal['complete_baseline']=True
    if fault!='unsealed':reseal(seal)
    with pytest.raises((ValueError,KeyError)):e.require_report_forward_capture_metadata(case['plan'],case['docs'],seal)


def report_env():
    return {'GX1_CAPPED_CLASS':'producer','GX1_CUDA_PRODUCER_GUARD':'false','GX1_TRAINER_DEVICE':'cpu',
        **e.report_hardware_environment(),'GX1_TRAINER_EXECUTION_MODE':'canonical','GX1_CAPPED_MEMORY_BYTES':str(20*1024**3),
        'GX1_CAPPED_SWAP_BYTES':str(512*1024**2),'GX1_CAPPED_TASKS_MAX':'64',**dict.fromkeys(e._REPORT_THREAD_ENV,'1')}


@pytest.mark.parametrize('fault',[None,'12G','swap','cuda','threads','affinity','cgroup','unguarded','telemetry','threshold'])
def test_report20G_proof_is_distinct_from12G_and_requires_actual_cgroup_lock(monkeypatch,fault):
    env=report_env();proof={'memory_max':20*1024**3,'memory_high':20*1024**3,'swap':512*1024**2,'pids':64}
    if fault=='12G':env['GX1_CAPPED_MEMORY_BYTES']=str(12*1024**3)
    elif fault=='swap':env['GX1_CAPPED_SWAP_BYTES']='0'
    elif fault=='cuda':env['GX1_CUDA_PRODUCER_GUARD']='true'
    elif fault=='threads':env['OMP_NUM_THREADS']='8'
    elif fault=='cgroup':proof['memory_high']=12*1024**3
    elif fault=='unguarded':env['GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT']='false'
    elif fault=='telemetry':env['GX1_TRAINER_HOST_TELEMETRY_TIMEOUT_SECONDS']='5'
    elif fault=='threshold':env['GX1_TRAINER_CPU_MAX_TEMP_C']='90'
    monkeypatch.setattr(e.guards,'_require_capped_cgroup_limits',lambda **_:proof)
    monkeypatch.setattr(e.guards,'require_capped_lock_ancestry',lambda:{'actual_lock':'synthetic'})
    read=lambda p:'Cpus_allowed_list:\t'+('0-18'if fault=='affinity'else'0-7')+'\n'
    if fault:
        with pytest.raises(ValueError):e.require_report_producer_execution(environ=env,read_text=read)
    else:assert e.require_report_producer_execution(environ=env,read_text=read)['lock']=={'actual_lock':'synthetic'}


@pytest.mark.parametrize('fault',[None,'deadline','CLI','binary','start_ticks','missing_guard','wrong_guard','guard_binary'])
def test_report_requires_exact_real_timeout_binary_parent_and_argv(tmp_path,monkeypatch,fault):
    binding={'path':'/declared/REPORT_PLAN.json','sha256':'a'*64};execution={'outer_seconds':9000};proc=tmp_path/'proc'/'123';proc.mkdir(parents=True)
    fields=['S','122']+['0']*17+['77'];(proc/'stat').write_text('123 (timeout) '+' '.join(fields))
    (proc/'exe').symlink_to('/usr/bin/true'if fault=='binary'else'/usr/bin/timeout')
    argv=['/usr/bin/timeout','--signal=TERM','--kill-after=10s','9001s'if fault=='deadline'else'9000s',
        str(e.REPO/'.venv/bin/python'),'-B','-m',e.REPORT_MODULE,'--report-plan-json',binding['path'],
        '--report-plan-sha256',binding['sha256'],'--preflight']
    if fault=='CLI':argv[-3]='--unbound'
    (proc/'cmdline').write_bytes(b'\0'.join(v.encode()for v in argv)+b'\0')
    guard=proc.parent/'122';guard.mkdir()
    (guard/'stat').write_text('122 (bash) '+' '.join(['S']+['0']*18+['70']))
    (guard/'exe').symlink_to('/usr/bin/true'if fault=='guard_binary'else'/usr/bin/bash')
    guard_args=['bash',str(e.REPO/('wrong_guard.sh'if fault=='wrong_guard'else'scripts/gx1_guarded_trainer_exec.sh')),*argv]
    (guard/'cmdline').write_bytes(b'\0'.join(v.encode()for v in guard_args)+b'\0')
    if fault=='missing_guard':(proc/'stat').write_text('123 (timeout) '+' '.join(['S','0']+['0']*17+['77']))
    if fault=='start_ticks':
        actual=Path.read_text;calls=[]
        def changing(path,*args,**kwargs):
            value=actual(path,*args,**kwargs)
            if path==proc/'stat':calls.append(1);return value if len(calls)==1 else value.replace('77','78')
            return value
        monkeypatch.setattr(Path,'read_text',changing)
    if fault:
        with pytest.raises(ValueError):e.require_report_timeout_parent(binding,execution,preflight=True,proc_root=proc.parent,parent_pid=123)
    else:assert e.require_report_timeout_parent(binding,execution,preflight=True,proc_root=proc.parent,parent_pid=123)['parent_start_ticks']==77


def report_bound_policy(case,*,preflight):
    p=case['plan'];binding=case['binding']
    node={'scope_authorization':e.REPORT_SCOPE,'source_qualification':p['source_qualification'],
        'source_preparation_authorized':True,'plan':binding,'stage':p['stage']}
    work={'active_plan':None if preflight else binding,'active_stage':None if preflight else p['stage'],
        'prepared_plan':binding if preflight else None,'direction_path_work':{'price_fact_work':{'initial_report_work':node}}}
    gate={'plan':binding,'source_qualification':p['source_qualification'],
        'status':'PREPARED_NOT_ADMITTED'if preflight else'ADMITTED_ONE_USE','execution_authorized':not preflight,
        'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(not preflight),
        **dict.fromkeys(('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized'),False)}
    return {**dict.fromkeys(e.FLAGS,False),'current_work':{'direction_low_adverse_work':work},p['stage']:gate}


@pytest.mark.parametrize('preflight,fault',[(True,None),(False,None),*[(False,f)for f in
    ('global','claimed','completed','remaining','relaunch','active','native','deadline','payload','cuda')]])
def test_report_own_one_use_policy_zero_payload_and_resource_binding(report_case,monkeypatch,preflight,fault):
    c=report_case;p=c['plan'];binding=c['binding'];policy=report_bound_policy(c,preflight=preflight)
    gate=policy[p['stage']];work=policy['current_work']['direction_low_adverse_work']
    if fault=='global':policy['training_enabled']=True
    elif fault in('claimed','completed'):gate[fault+'_invocations']=1
    elif fault=='remaining':gate['remaining_invocations']=0
    elif fault=='relaunch':gate['relaunch_authorized']=True
    elif fault=='active':work['active_plan']=None
    policy_ref=put(e.REPO/'NEXT_RUN_POLICY.json',policy)
    bound={'plan':binding,'plan_value':p,'preflight':preflight,'output_root':p['output_root'],'policy':policy_ref,
        'payload_guard':{'physical_payload_opens':{},'denied_attempts':0},'cuda_initialized':False,'cpu_runtime':c['cpu']}
    if fault=='payload':bound['payload_guard']['physical_payload_opens']={'forbidden':1}
    elif fault=='cuda':bound['cuda_initialized']=True
    env={**report_env(),'GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT_PLAN_JSON':binding['path'],
        'GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT_PLAN_SHA256':binding['sha256'],
        'GX1_TRAINER_OUT_BUNDLE_DIR':p['output_root'],'GX1_TRAINER_MAX_WALL_SECONDS':str(p['execution']['outer_seconds']),
        'GX1_TRAINER_MODEL_MAX_WALL_SECONDS':str(p['execution']['internal_seconds'])}
    if fault=='native':env['GX1_NATIVE_FUTURE_STATE_TRAINING']='true'
    elif fault=='deadline':env['GX1_TRAINER_MAX_WALL_SECONDS']='99999'
    backups=[];monkeypatch.setattr(e,'_source_backup',lambda *args:backups.append(args))
    args=[str(e.REPO/e.REPORT_WORKER),'--report-plan-json',binding['path'],'--report-plan-sha256',binding['sha256']]+(['--preflight']if preflight else[])
    call=lambda:e.require_report_execution(c['path'],binding['sha256'],bound_metadata=bound,environ=env,argv=args,
        executable=str(e.REPO/'.venv/bin/python'),cwd=e.REPO,producer_check=lambda **_:{'cpu_proof':'isolated'},
        timeout_check=lambda *a,**k:{'timeout_and_hardware_parent':'isolated'})
    if fault:
        with pytest.raises(ValueError):call()
    else:
        proof=call();assert proof['preflight']is preflight and proof['model_construction_authorized']is False
        assert len(backups)==int(not preflight)


def composite_case(case):
    p=case['plan'];binding=case['binding'];root=Path(p['output_root']);seal=case['seal']
    proof={'plan':binding,'role':e.REPORT_ROLE,'preflight':False,'execution':p['execution'],
        'class':'producer','cpu_affinity':list(range(8)),'numerical_threads':1,
        'memory_max':20*1024**3,'memory_high':20*1024**3,'swap':512*1024**2,'pids':64,
        'timeout_parent':{'parent_pid':51,'parent_start_ticks':101,'hardware_guard_pid':50,'hardware_guard_start_ticks':100,
            'hardware_guard_path':str(e.REPO/'scripts/gx1_guarded_trainer_exec.sh')},
        **dict.fromkeys(('training_authority_granted','bounded_update_authority_granted',
            'scientific_fit_authority_granted','model_construction_authorized','CUDA_initialization_authorized'),False)}
    policy=put(e.REPO/'NEXT_RUN_POLICY.json',report_bound_policy(case,preflight=False))
    admitted_policy={'encoding':'utf-8','sha256':policy['sha256'],'json_text':Path(policy['path']).read_text()}
    claim=put(root/'CLAIM.json',{'plan':binding,'role':e.REPORT_ROLE,'pid':52,'execution':proof,'policy':policy})
    direction={}
    for reference,names in e.old.direction_path_report_names().items():
        direction[reference]={'per_tf_panel_refs':{tf:put(root/leaf,{})for tf,leaf in names['per_tf'].items()},
            'raw_panel_ref':put(root/names['raw'],{})}
    price={key:put(root/leaf,{})for key,leaf in e.PRICE_REPORTS.items()}
    auth={'forward_capture':seal,'checkpoint_model_state_sha256':seal['factory']['factory_state']['state'],
        'checkpoint_RNG_sha256':seal['factory']['factory_state']['full_RNG'],
        **dict.fromkeys(('cpu_checkpoint_authenticated','admitted_policy_verified','original_process_stopped','state_RNG_modes_preserved'),True)}
    result={'schema_version':e.REPORT_SCHEMA+'_result','role':e.REPORT_ROLE,'complete':True,'plan':binding,'claim':claim,
        'factory':seal['factory'],'capture_authentication':auth,'counts':e.report_role_limits(),'admitted_policy':admitted_policy,
        **{key:p['inputs'][key]for key in('capture_plan','capture_claim','capture_checkpoint','capture_prediction')},
        'checkpoint_authenticated_on_cpu':True,'model_weights_restored':False,'training_performed':False,
        **dict.fromkeys(('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'),True),
        'readout':{'prediction':seal['prediction'],'native20_projection':seal['native20_projection'],
            **dict.fromkeys(('actual_device_7250_outputs_match_factory_exactly','state_RNG_modes_preserved',
                'all_raw_published_arrays_finite','factory_output_equality_required'),True),
            'direction_path_metrics':{'references':direction},'price_fact_metrics':{'references':price},
            'report_storage':{'complete_reference_TF_raw_packets':18},'price_fact_report_storage':{'complete_price_packets':3}}}
    result_ref=put(root/'RESULT.json',result)
    terminal={'plan':binding,'result':result_ref,'claim':claim,'status':'COMPLETE','exit_code':0,'source_unchanged':True,'test_data_used':False}
    terminal_ref=put(root/'TERMINAL.json',terminal)
    consumer={'inputs':{**{k:p['inputs'][k]for k in e.REPORT_SHARED_INPUTS},'initial_plan':binding,
        'initial_result':result_ref,'initial_terminal':terminal_ref,'initial_prediction':p['inputs']['capture_prediction']},
        'metadata':{'model_contract':p['metadata']['model_contract']}}
    return consumer,{'initial_plan':p,'initial_result':result,'initial_terminal':terminal}


@pytest.mark.parametrize('fault',[None,'partial','legacy','wrong_parent','wrong_prediction','missing_report',
    'restored_weights','NN','bool_count','CPUauth','state','RNG','guard','model','shared_input','capture_process',
    'report_policy_SHA','report_policy_gate','report_policy_flag','report_policy_count'])
def test_composite_baseline_is_historical_exact_capture_and_complete_cpu_report(report_case,monkeypatch,fault):
    consumer,docs=composite_case(report_case);result=docs['initial_result'];rp=docs['initial_plan']
    if fault=='partial':docs['initial_terminal']['status']='PARTIAL'
    elif fault=='legacy':result['schema_version']=e.SCHEMA+'_result'
    elif fault=='wrong_parent':docs['initial_terminal']['plan']=rp['inputs']['capture_plan']
    elif fault=='wrong_prediction':consumer['inputs']['initial_prediction']=rp['inputs']['target_arrays']
    elif fault=='missing_report':result['readout']['price_fact_metrics']['references'].pop('model')
    elif fault=='restored_weights':result['model_weights_restored']=True
    elif fault=='NN':result['counts']['NN_forwards']=1
    elif fault=='bool_count':result['counts']['NN_forwards']=False
    elif fault=='CPUauth':result['capture_authentication']['cpu_checkpoint_authenticated']=False
    elif fault in('state','RNG'):result['capture_authentication']['checkpoint_'+('model_state'if fault=='state'else'RNG')+'_sha256']='f'*64
    elif fault=='guard':
        ref=result['claim'];claim=e.read_ref(ref);claim['execution']['timeout_parent']['hardware_guard_pid']=0
        result['claim']=put(Path(ref['path']),claim);docs['initial_terminal']['claim']=result['claim']
    elif fault and fault.startswith('report_policy_'):
        body=result['admitted_policy'];admitted=json.loads(body['json_text'])
        if fault=='report_policy_SHA':body['json_text']+=' '
        else:
            if fault=='report_policy_gate':admitted[rp['stage']]['status']='PREPARED_NOT_ADMITTED'
            elif fault=='report_policy_flag':admitted['training_enabled']=True
            else:admitted[rp['stage']]['claimed_invocations']=False
            body['json_text']=json.dumps(admitted,sort_keys=True);body['sha256']=hashlib.sha256(body['json_text'].encode()).hexdigest()
            claim=e.read_ref(result['claim']);claim['policy']['sha256']=body['sha256']
            result['claim']=put(Path(result['claim']['path']),claim);docs['initial_terminal']['claim']=result['claim']
    elif fault=='model':consumer['metadata']['model_contract']={}
    elif fault=='shared_input':consumer['inputs']['normalization']=rp['inputs']['input_binding']
    elif fault=='capture_process':result['capture_authentication']['forward_capture']['process']['start_ticks']+=1;reseal(result['capture_authentication']['forward_capture'])
    # Later TRAIN source and mutable policy are deliberately irrelevant to historical authentication.
    Path(e.REPO/'NEXT_RUN_POLICY.json').write_text('{"closed_after_report":true}\n')
    monkeypatch.setattr(e,'report_source_bookends',lambda _:pytest.fail('historical consumer must not read live source'))
    if fault:
        with pytest.raises((ValueError,KeyError)):e.require_composite_initial_metadata(consumer,docs)
    else:assert e.require_composite_initial_metadata(consumer,docs)['forward_capture']==report_case['seal']


def test_cpu_report_shell_delta_preserves_all_existing_guards_and_old_roles():
    """Authenticate the exact CPU addition against its preserved source generation."""
    import re,subprocess
    repo=Path(__file__).resolve().parents[1]
    source='95ddc6402528566babc0b32e94a5f0357f40903a'
    runner=subprocess.check_output(['git','show',source+':scripts/gx1_capped_run.sh'],cwd=repo,text=True)
    guard=subprocess.check_output(['git','show',source+':scripts/gx1_guarded_trainer_exec.sh'],cwd=repo,text=True)
    plain=' || "$NATIVE_M5_PRICE_FACT_INITIAL_REPORT" == true'
    scoped=' || "$GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT" == true'
    assert runner.count(plain)==7 and runner.count(scoped)==1
    remaining=runner
    for label in('FLAGS','ROUTE','DISPATCH','NESTED'):
        remaining,count=re.subn(r'# BEGIN GX1 PRICE FACT INITIAL REPORT '+label+r' 20261211\n.*?# END GX1 PRICE FACT INITIAL REPORT '+label+r' 20261211\n','',remaining,flags=re.S)
        assert count==1
    remaining,count=re.subn(r'^  --setenv=GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT(?:_PLAN_JSON|_PLAN_SHA256)?=.*\n','',remaining,flags=re.M)
    assert count==3
    remaining=remaining.replace(plain,'').replace(scoped,'')
    assert hashlib.sha256(remaining.encode()).hexdigest()=='bb44a478666bb251f75cd99c9089fa6773d13eaceeb0f18bc9cbda2614d20c8d'
    add=' || "${GX1_NATIVE_M5_PRICE_FACT_INITIAL_REPORT:-false}" == true'
    assert guard.count(add)==4
    assert hashlib.sha256(guard.replace(add,'').encode()).hexdigest()=='8d528853c90071daf4b8fa3bbb639d01ef75138767dbdc64e6c80c932ba2a66d'
    route=runner.split('# BEGIN GX1 PRICE FACT INITIAL REPORT ROUTE 20261211\n',1)[1].split('# END GX1 PRICE FACT INITIAL REPORT ROUTE 20261211',1)[0]
    for required in('"$1" == /usr/bin/timeout','"$2" == --signal=TERM','"$3" == --kill-after=10s',
        '"$6" == -B','"$7" == -m','"$8" == gx1.audit.native_m5_price_fact_study_v1',
        '"$9" == --report-plan-json','"${11}" == --report-plan-sha256','report_launch_facts',
        '"$JOB_CLASS" == producer','"$MEM" == 20G','"$SWAP" == 512M','TRAINER_DEVICE=cpu',
        '"$4" == "${outer}s"','NATIVE_M5_PRICE_FACT_INITIAL_REPORT=true'):
        assert required in route
