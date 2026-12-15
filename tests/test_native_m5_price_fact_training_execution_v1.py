"""WARM/COLD metadata/dispatch seams; no payload, model or launch authority."""
from pathlib import Path
from types import SimpleNamespace
import ast,copy,hashlib,importlib.util,io,json,sys
import pytest
from gx1.contracts import native_m5_price_fact_execution_v1 as price
from gx1.contracts import native_m5_first_hit_opportunity_execution_v1 as old
GUARD=price.TRAINING_GUARD_PATH
E=price.EVIDENCE


def ref(path):return {'path':str(path),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}
def put(path,value):
    raw=(json.dumps(value,sort_keys=True,allow_nan=False)+'\n').encode();path.write_bytes(raw)
    return {'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()}


@pytest.fixture(scope='module')
def original():
    """Read only the already accepted metadata, once; binary refs stay opaque."""
    accepted=json.loads((E/'M5_PRICE_FACT_INITIAL_ACCEPTANCE_20261211_001.json').read_bytes())
    documents={k:json.loads(Path(accepted[k]['path']).read_bytes())for k in('plan','result','terminal')}
    owners={path:hashlib.sha256((price.REPO/path).read_bytes()).hexdigest()for path in documents['plan']['source_owners']}
    return SimpleNamespace(accepted=accepted,documents=documents,owners=owners)


@pytest.fixture
def warm_case(tmp_path,monkeypatch,original):
    ip=original.documents['plan'];ir=original.documents['result'];accepted=original.accepted
    own=ref(GUARD);scope_path=tmp_path/'TRAIN_SCOPE.json'
    scope={'schema':price.TRAINING_SCHEMA,'model_function':price.MODEL_FUNCTION,'raw_scalar_outputs':7250,
        'roles':['warm','cold'],'names':price.WARM_COLD_NAMES,
        'data_scope_authorization':price.SCOPE,'source_preparation_authorized':True,
        **dict.fromkeys(('execution_authorized','genuine_payload_reads_authorized','genuine_native_model_or_optimizer_work_authorized','training_authorized','TEST_authorized'),False),
        'source_owner_paths':sorted(original.owners),'source_owner_count':len(original.owners),
        'immutable_math_owners':{'gx1/models/native_m5_price_fact_direction_v1.py':original.owners['gx1/models/native_m5_price_fact_direction_v1.py']},
        'recipe':ip['recipe'],'architecture':ip['architecture'],'model_contract_sha256':accepted['model_contract_sha256'],
        'global_TRAIN_M':accepted['global_TRAIN_M'],'data':{k:ip['inputs']['data_'+k]for k in('result','terminal')},
        'initial_acceptance':ref(E/'M5_PRICE_FACT_INITIAL_ACCEPTANCE_20261211_001.json'),
        'own_INITIAL':{'name':ip['name'],'role':'initial','actual_references_required_at_plan_admission':True,
            **{k:accepted[k]for k in('plan','result','terminal')},'prediction':ir['readout']['prediction']['arrays'],
            'FINAL_manifest':accepted['FINAL_backup']['manifest'],'FINAL_receipt':accepted['FINAL_backup']['receipt']},
        'private_training_guard_source':own,
        'physical_reboot_scope_path':str(E/('M5_PRICE_FACT_FULL_DAY_WARM_COLD_PHYSICAL_REBOOT_SOURCE_SCOPE_'+GUARD.name.removeprefix('gx1_price_fact_training_execution_').removesuffix('.py')+'.json'))}
    scope_ref=put(scope_path,scope);monkeypatch.setattr(price,'TRAINING_SCOPE',scope_ref)
    plan=copy.copy(ip);plan['inputs']={**ip['inputs'],'scope_authorization':scope_ref,'data_scope_authorization':price.SCOPE,
        'initial_plan':accepted['plan'],'initial_result':accepted['result'],'initial_terminal':accepted['terminal'],
        'initial_prediction':ir['readout']['prediction']['arrays']}
    plan['source_owners']=original.owners;plan['source_owner_count']=len(original.owners)
    plan['operator']={'path':str(price.REPO/price.WORKER),'sha256':original.owners[price.WORKER]}
    plan.update(schema_version=price.TRAINING_SCHEMA,role='warm',name=price.WARM_COLD_NAMES['warm'],
        stage=price.WARM_COLD_NAMES['warm'].lower(),output_root=str(E/price.WARM_COLD_NAMES['warm']),
        profile=price.MODEL_FUNCTION+'_training_cuda_v1',training_authorized=True,bounded_optimizer_updates_authorized=True,
        scientific_fit_authorized=False,execution=old.training_execution_profile('warm'))
    plan['metadata']={**ip['metadata'],'physical_reboot_scope':{'path':scope['physical_reboot_scope_path'],'sha256':'d'*64}}
    plan['limits']=price.training_role_limits('warm',plan['metadata']['batch_support'])
    plan['output_names']=price.training_output_names('warm');plan['physical_io']=price.training_physical_io(plan)
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','scope_authorization':scope_ref,'source_commit':plan['source_commit'],
        'operator':plan['operator'],'source_owner_scopes':{price.TRAINING_SCHEMA:original.owners},'source_owner_count':len(original.owners),
        'private_operators':{'training_execution_guard':own},'physical_reboot_scope':plan['metadata']['physical_reboot_scope']}
    qref=put(tmp_path/'Q.json',q);plan['source_qualification']=qref
    table={scope_ref['path']:scope,qref['path']:q};reader=price.read_ref
    monkeypatch.setattr(price,'read_ref',lambda value:table[value['path']]if value['path']in table else reader(value))
    guard=price._training_guard(plan)
    binding={'path':str(E/(plan['name']+'_PLAN.json')),'sha256':'a'*64}
    plan_reader=price.read_plan
    def read_plan(path,sha):
        if {'path':str(path),'sha256':sha}==binding:return plan
        return plan_reader(path,sha)
    monkeypatch.setattr(guard,'read_plan',read_plan);monkeypatch.setattr(price,'read_plan',read_plan);monkeypatch.setattr(old,'read_plan',read_plan)
    return SimpleNamespace(plan=plan,binding=binding,scope=scope,scope_ref=scope_ref,q=q,guard=guard,table=table,reader=reader,initial=ir,original=original)


def _unused_historical_test_root(case,monkeypatch):
    """Rehearse the old metadata gate before its real namespace was consumed."""
    root=Path(case.plan['output_root']);exists=Path.exists
    monkeypatch.setattr(Path,'exists',lambda path: path!=root and exists(path))


def test_accepted_original_INITIAL_enters_exact_WARM_metadata_without_payload_or_numeric_import(warm_case,monkeypatch):
    c=warm_case;_unused_historical_test_root(c,monkeypatch)
    opened=[];before={k for k in sys.modules if k.split('.')[0]in('torch','numpy','numba')}
    def boundary(original):
        def opened_file(path,*args,**kwargs):
            if not isinstance(path,int):
                value=Path(path)
                if value.suffix.lower()in('.npz','.pt','.npy','.parquet','.safetensors'):
                    opened.append(str(value));raise AssertionError('metadata guard cannot open payload')
            return original(path,*args,**kwargs)
        return opened_file
    import builtins
    monkeypatch.setattr(builtins,'open',boundary(builtins.open));monkeypatch.setattr(io,'open',boundary(io.open))
    facts=c.guard.training_launch_facts(c.binding['path'],c.binding['sha256'])
    assert facts=={'role':'warm','name':c.plan['name'],'output_root':c.plan['output_root'],'execution':c.plan['execution']}
    assert opened==[] and before=={k for k in sys.modules if k.split('.')[0]in('torch','numpy','numba')}


@pytest.mark.parametrize('fault',['SCI','DEV','old_name','wrong_model','unknown_input','INITIAL_as_weights','unbound_scope','scope_roles',
    'source_owner_missing','private_Q','model_M','initial_scope','initial_ref','acceptance','unpreserved_INITIAL','batch_support'])
def test_training_guard_rejects_metadata_drift_before_payload(warm_case,monkeypatch,fault):
    c=warm_case;p=c.plan;g=c.guard
    if fault=='SCI':p['role']='scientific'
    elif fault=='DEV':p['role']='frozen_dev'
    elif fault=='old_name':p['name']='M5_PRICE_FACT_FULL_DAY_WARM_20261210_001'
    elif fault=='wrong_model':p['model_function']='native_m5_direction_full_day'
    elif fault=='unknown_input':p['inputs']['future_feature']=p['inputs']['initial_plan']
    elif fault=='INITIAL_as_weights':p['inputs']['initial_checkpoint']=c.initial['initial_checkpoint']
    elif fault=='unbound_scope':monkeypatch.setattr(g,'TRAINING_SCOPE',None)
    elif fault=='scope_roles':c.scope['roles'].append('scientific')
    elif fault=='source_owner_missing':c.scope['source_owner_paths']=c.scope['source_owner_paths'][:-1]
    elif fault=='private_Q':c.q['private_operators']['training_execution_guard']={'path':str(GUARD),'sha256':'f'*64}
    elif fault=='model_M':c.scope['global_TRAIN_M']+=1
    elif fault=='initial_scope':p['inputs']['data_scope_authorization']={'path':str(E/'HISTORICAL_PRODUCER.json'),'sha256':'e'*64}
    elif fault=='initial_ref':c.scope['own_INITIAL']['prediction']=p['inputs']['target_arrays']
    elif fault=='acceptance':c.scope['initial_acceptance']={'path':str(E/'OTHER_ACCEPTANCE.json'),'sha256':'f'*64}
    elif fault=='unpreserved_INITIAL':c.scope['own_INITIAL']['FINAL_receipt']=c.scope['own_INITIAL']['FINAL_manifest']
    else:
        p['metadata']['batch_support']=copy.deepcopy(p['metadata']['batch_support']);p['metadata']['batch_support']['any_known_by_batch'][0]=False
    with pytest.raises((ValueError,KeyError,AssertionError)):
        g.training_launch_facts(c.binding['path'],c.binding['sha256'])


@pytest.mark.parametrize('role',['warm','cold'])
def test_public_training_limits_inventory_IO_and_support_union_are_exact(original,role):
    support=original.documents['plan']['metadata']['batch_support'];counts=price.training_role_limits(role,support)
    assert counts['NN_forwards']==(3 if role=='warm'else 1)and counts['forward_rows']==(214 if role=='warm'else 22)
    assert counts['optimizer_updates']==(2 if role=='warm'else 1)and counts['price_fact_target_arrays_decoded']==5
    assert counts['initial_prediction_arrays_decoded']==16 and counts['score_calls']==0 and counts['model_fits']==0
    name=price.WARM_COLD_NAMES[role];inputs={k:{'path':'/opaque/'+k+'.npz','sha256':'a'*64}for k in
        ('feature_archive','target_arrays','direction_path_target_arrays','price_fact_target_arrays','initial_prediction')}
    if role=='cold':inputs['warm_checkpoint']={'path':'/opaque/WARM.pt','sha256':'b'*64}
    plan={'schema_version':price.TRAINING_SCHEMA,'model_function':price.MODEL_FUNCTION,'role':role,'name':name,'output_root':str(E/name),'inputs':inputs}
    physical=price.training_physical_io(plan);assert physical['total_payload_opens']==(20 if role=='warm'else 22)
    assert len(physical['per_path_open_counts'])==7
    assert set(price.training_output_names(role))==set(old.direction_path_training_output_names(role))
    damaged=copy.deepcopy(support);damaged['any_known_by_batch'][0]=False
    with pytest.raises(ValueError):price.training_role_limits(role,damaged)


@pytest.mark.parametrize('role',['frozen_dev','initial','data'])
def test_SCI_DEV_and_nontraining_roles_fail_before_private_guard_import(monkeypatch,role):
    p={'schema_version':price.TRAINING_SCHEMA,'model_function':price.MODEL_FUNCTION,'role':role}
    monkeypatch.setattr(price,'read_plan',lambda *_:p)
    def forbidden(*_):raise AssertionError('unsupported role cannot import guard')
    monkeypatch.setattr(price,'_training_guard',forbidden)
    assert not price.is_price_training(p)
    with pytest.raises(ValueError,match='WARM_COLD_ONLY'):price.training_launch_facts('/unused','a'*64)
    with pytest.raises(ValueError,match='WARM_COLD_ONLY'):price.require_training_execution('/unused','a'*64,role,bound_metadata={})
    with pytest.raises(ValueError):price.training_role_limits(role,{})
    with pytest.raises(ValueError):price.training_output_names(role)


@pytest.mark.parametrize('fault',['scope_none','private_path','before_SHA','Q_source','Q_binding','after_SHA'])
def test_private_guard_loader_rejects_unqualified_or_changed_source(warm_case,monkeypatch,fault):
    c=warm_case
    if fault=='scope_none':monkeypatch.setattr(price,'TRAINING_SCOPE',None)
    elif fault=='private_path':c.scope['private_training_guard_source']={**c.scope['private_training_guard_source'],'path':'/tmp/UNQUALIFIED.py'}
    elif fault=='before_SHA':c.scope['private_training_guard_source']={**c.scope['private_training_guard_source'],'sha256':'e'*64};c.q['private_operators']['training_execution_guard']=c.scope['private_training_guard_source']
    elif fault=='Q_source':c.q['scope_authorization']={'path':'/other/SCOPE.json','sha256':'f'*64}
    elif fault=='Q_binding':c.q['private_operators']['training_execution_guard']={**c.scope['private_training_guard_source'],'sha256':'f'*64}
    else:
        read=Path.read_bytes;calls=[]
        def changed(path):
            raw=read(path)
            if path==GUARD:
                calls.append(1)
                if len(calls)>1:return raw+b'\n'
            return raw
        monkeypatch.setattr(Path,'read_bytes',changed)
    with pytest.raises(ValueError):price._training_guard(c.plan)


def test_four_old_execution_routes_select_price_and_preserve_legacy(monkeypatch):
    p={'schema_version':price.TRAINING_SCHEMA,'model_function':price.MODEL_FUNCTION,'role':'warm'};events=[]
    monkeypatch.setattr(old,'read_plan',lambda *_:p)
    monkeypatch.setattr(price,'training_launch_facts',lambda *a:events.append('facts')or{'price':True})
    monkeypatch.setattr(price,'training_physical_io',lambda *a:events.append('IO')or{'price':True})
    monkeypatch.setattr(price,'require_training_execution',lambda *a,**k:events.append('require')or{'price':True})
    assert old.is_training(p)and old.training_launch_facts('/plan','a'*64)=={'price':True}
    assert old.training_physical_io(p)=={'price':True}and old.require_training_execution('/plan','a'*64,'warm',bound_metadata={})=={'price':True}
    assert events==['facts','IO','require']
    p={'legacy':True};monkeypatch.setattr(old,'read_plan',lambda *_:p)
    monkeypatch.setattr(old,'_before_price_training_is_training',lambda _:True)
    for name in('facts','io','require'):monkeypatch.setattr(old,'_before_price_training_'+name,lambda *a,**k:{'legacy':True})
    assert old.is_training(p)and old.training_launch_facts('/plan','a'*64)=={'legacy':True}
    assert old.training_physical_io(p)=={'legacy':True}and old.require_training_execution('/plan','a'*64,'warm',bound_metadata={})=={'legacy':True}


def test_legacy_training_step_AST_and_only_two_old_worker_routes_changed():
    import subprocess
    path='gx1/audit/native_m5_first_hit_opportunity_study_v1.py'
    before=ast.parse(subprocess.check_output(['git','show','b6f627886:'+path],text=True));after=ast.parse((price.REPO/path).read_text())
    def last(tree):return {n.name:ast.dump(n,include_attributes=False)for n in tree.body if isinstance(n,ast.FunctionDef)}
    a,b=last(before),last(after);assert {key for key in a if a[key]!=b.get(key)}=={'inspect','run'}
    assert a['training_step']==b['training_step']


def execution_case(c,monkeypatch,*,preflight=False):
    g=c.guard;p=c.plan;b=c.binding;events=[];stage=p['stage']
    gate={'status':'PREPARED_NOT_ADMITTED'if preflight else'ADMITTED_ONE_USE','plan':b,'source_qualification':p['source_qualification'],
        'execution_authorized':not preflight,'training_authorized':not preflight,'bounded_optimizer_updates_authorized':not preflight,
        'scientific_fit_authorized':False,'TEST_authorized':False,'relaunch_authorized':False,
        'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(not preflight),
        'SOURCE_backup_verified':True,'SOURCE_backup':{'fixture_only':True}}
    node={'scope_authorization':g.TRAINING_SCOPE,'source_qualification':p['source_qualification'],
        'source_preparation_authorized':True,'jobs':{'warm':{'stage':stage,'plan':b}}}
    work={'active_stage':None if preflight else stage,'active_plan':None if preflight else b,'prepared_plan':None,
        'direction_path_work':{'price_fact_work':{'training_campaign':node}}}
    policy={**{k:bool(not preflight and k in('training_enabled','native_training_enabled'))for k in price.FLAGS},
        'current_work':{'direction_low_adverse_work':work},stage:gate}
    policyref={'path':str(price.REPO/'NEXT_RUN_POLICY.json'),'sha256':'f'*64};c.table[policyref['path']]=policy
    facts={'role':'warm','name':p['name'],'output_root':p['output_root'],'execution':p['execution']}
    monkeypatch.setattr(g,'training_launch_facts',lambda *_:facts)
    def source(gate,plan,binding):
        events.append('SOURCE');g.need(gate['SOURCE_backup_verified']is True,'SOURCE_TEST_SEAM')
    monkeypatch.setattr(price,'_source_backup',source)
    monkeypatch.setattr(g,'require_physical_reboot',lambda *args,**kwargs:events.append('REBOOT')or{'qualified':True})
    env=g.environment_binding(b['path'],b['sha256'],'warm',p['execution'])
    bound={'plan':b,'plan_value':p,'preflight':preflight,'output_root':p['output_root'],'policy':policyref,
        'documents':{},'payload_guard':{'physical_payload_opens':{},'denied_attempts':0},'live_runtime':copy.deepcopy(p['metadata']['runtime'])}
    power={'exact_power_verified_before_NN':True,'target_power_limit_w':200}
    argv=[str(price.REPO/price.WORKER),'--plan-json',b['path'],'--plan-sha256',b['sha256']]+(['--preflight']if preflight else[])
    def invoke():return g.require_training_execution(b['path'],b['sha256'],'warm',bound_metadata=bound,environ=env,argv=argv,
        executable=price.REPO/'.venv/bin/python',cwd=price.REPO,trainer_check=lambda:{'class':'trainer'},power_check=lambda _:power)
    return SimpleNamespace(gate=gate,policy=policy,work=work,bound=bound,env=env,argv=argv,power=power,events=events,invoke=invoke)


@pytest.mark.parametrize('preflight',[True,False])
def test_guard_requires_exact_SOURCE_reboot_runtime_environment_and_power(warm_case,monkeypatch,preflight):
    c=execution_case(warm_case,monkeypatch,preflight=preflight);value=c.invoke()
    assert value['training_authority_granted']is(not preflight)and value['bounded_update_authority_granted']is(not preflight)
    assert value['scientific_fit_authority_granted']is False
    assert c.events==['SOURCE','REBOOT']


@pytest.mark.parametrize('fault',['global','full_epoch','gate_role','count_bool','SOURCE','reboot','runtime','environment',
    'deadline','power_bool','wrongCLI','preclaim_payload'])
def test_guard_rejects_policy_hardware_lineage_or_preclaim_drift(warm_case,monkeypatch,fault):
    c=execution_case(warm_case,monkeypatch)
    if fault=='global':c.policy['training_enabled']=False
    elif fault=='full_epoch':c.policy['full_epoch_training_allowed']=True
    elif fault=='gate_role':c.gate['scientific_fit_authorized']=True
    elif fault=='count_bool':c.gate['remaining_invocations']=True
    elif fault=='SOURCE':c.gate['SOURCE_backup_verified']=False
    elif fault=='reboot':
        def rejected(*args,**kwargs):raise ValueError('missing actual own fresh physical boot')
        monkeypatch.setattr(warm_case.guard,'require_physical_reboot',rejected)
    elif fault=='runtime':c.bound['live_runtime']['source_commit']='wrong-source'
    elif fault=='environment':c.env['GX1_NATIVE_FOREIGN_ROLE']='true'
    elif fault=='deadline':c.env['GX1_TRAINER_MODEL_MAX_WALL_SECONDS']='1'
    elif fault=='power_bool':c.power['target_power_limit_w']=True
    elif fault=='wrongCLI':c.argv[0]='/tmp/other_worker.py'
    else:c.bound['payload_guard']['physical_payload_opens']={'forbidden.pt':1}
    with pytest.raises((ValueError,KeyError)):c.invoke()


def test_reboot_scope_comes_from_Q_not_a_circular_TRAINscope_hash(warm_case,monkeypatch):
    c=warm_case;g=c.guard;p=c.plan;b=c.binding;seen=[]
    policy={p['stage']:{'plan':b,'physical_reboot_scope':p['metadata']['physical_reboot_scope'],'physical_reboot':{}},
        'current_work':{'direction_low_adverse_work':{'direction_path_work':{'price_fact_work':{'training_campaign':{'jobs':{'warm':{'plan':b,'stage':p['stage']}}}}}}}}
    policyref={'path':str(price.REPO/'NEXT_RUN_POLICY.json'),'sha256':'a'*64}
    table={policyref['path']:policy,p['source_qualification']['path']:c.q,g.TRAINING_SCOPE['path']:c.scope}
    def read(value,**kwargs):
        seen.append(value);return table[value['path']]
    monkeypatch.setattr(g,'_first_side_reboot_read',read)
    # Deliberately disagree only on the typed plan/Q binding. This must reject
    # before opening a receipt or making any host/boot observation.
    p['metadata']['physical_reboot_scope']={**p['metadata']['physical_reboot_scope'],'sha256':'e'*64}
    with pytest.raises(ValueError,match='EXACT_Q_TYPED_REBOOT_SCOPE'):
        g.require_physical_reboot(p,b,{'policy':policyref})
    assert p['source_qualification']in seen and g.TRAINING_SCOPE in seen
    assert c.q['physical_reboot_scope']not in seen and 'physical_reboot_scope'not in c.scope


@pytest.mark.parametrize('path',['gx1/audit/native_m5_horizon_path_study_v1.py',
    'gx1/audit/native_future_state_training_v1.py','gx1/audit/qualify_native_m5_full_gc_direction_v1.py'])
def test_missing_actual_training_checkpoint_or_RNG_owner_fails_even_with335_consistent_refs(warm_case,path):
    c=warm_case;owners=dict(c.plan['source_owners']);digest=owners.pop(path);owners['gx1/synthetic_unrelated_owner.py']=digest
    c.plan['source_owners']=owners;c.q['source_owner_scopes'][price.TRAINING_SCHEMA]=owners;c.scope['source_owner_paths']=sorted(owners)
    assert len(owners)==335
    with pytest.raises(ValueError,match='SOURCE_CLOSURE'):
        c.guard.training_launch_facts(c.binding['path'],c.binding['sha256'])



def _closed336(c):
    owners=dict(c.plan['source_owners']);key='tests/test_native_m5_price_fact_training_execution_v1.py'
    assert key not in owners
    owners[key]=hashlib.sha256((price.REPO/key).read_bytes()).hexdigest()
    c.plan['source_owners']=owners;c.plan['source_owner_count']=len(owners)
    c.q['source_owner_scopes'][price.TRAINING_SCHEMA]=owners;c.q['source_owner_count']=len(owners)
    c.scope['source_owner_paths']=sorted(owners);c.scope['source_owner_count']=len(owners)
    assert len(owners)==336


def test_exact_bound336_source_closure_preserves_accepted_INITIAL(warm_case,monkeypatch):
    c=warm_case;_closed336(c);_unused_historical_test_root(c,monkeypatch)
    facts=c.guard.training_launch_facts(c.binding['path'],c.binding['sha256'])
    assert facts['role']=='warm'and facts['name']==price.WARM_COLD_NAMES['warm']


def test_bound336_count_and_path_tampering_still_fail_closed(warm_case):
    c=warm_case;_closed336(c);c.q['source_owner_count']=335
    with pytest.raises(ValueError,match='TRAIN_SOURCE_Q'):c.guard._source(c.plan,c.scope)
    c.q['source_owner_count']=336;c.scope['source_owner_paths']=c.scope['source_owner_paths'][:-1]
    with pytest.raises(ValueError,match='SOURCE_CLOSURE'):c.guard._source(c.plan,c.scope)



def _metadata_backup_owner():
    namespace=GUARD.name.removeprefix('gx1_price_fact_training_execution_').removesuffix('.py')
    path=E/('gx1_price_fact_warm_cold_backup_'+namespace+'.py')
    spec=importlib.util.spec_from_file_location('price_metadata_backup_regression',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def _full_reboot_case(c,monkeypatch,*,preflight):
    """Complete synthetic metadata chain through the real guard and closure owner."""
    g=c.guard;actual_reboot=g.require_physical_reboot;actual_source=price._source_backup
    case=execution_case(c,monkeypatch,preflight=preflight)
    monkeypatch.setattr(g,'require_physical_reboot',actual_reboot)
    monkeypatch.setattr(price,'_source_backup',actual_source)
    p=c.plan;binding=c.binding;stage=p['stage'];scope_ref=p['metadata']['physical_reboot_scope']
    owner=_metadata_backup_owner();backupref=ref(Path(owner.__file__))
    c.scope['private_backup_operator_path']=backupref['path']
    c.q['private_operators'].update(backup_operator=backupref,
        physical_reboot_operator={'path':str(E/'SYNTHETIC_REBOOT_HELPER.py'),'sha256':'7'*64})
    c.q['physical_backup_scope']=owner.OPS
    def synthetic(leaf):return {'path':str(E/'SYNTHETIC_FULL_REBOOT_CASE'/leaf),'sha256':'8'*64}
    refs={key:synthetic(leaf)for key,leaf in{
        'receipt':'RECEIPT.json','pre':'PRE_DISPATCH_INSPECTION.json','post':'POST_INSPECTION.json',
        'dispatch':'DISPATCH.json','intent':'INTENT.json','proof':'POSTBOOT_PROOF.json',
        'configuration':'CONFIGURATION.json','dependency':'EXPLICIT_SOURCE_WITNESS.json',
        'authority':'BACKUP_PLAN.json','manifest':'SOURCE_MANIFEST.json','physical':'SOURCE_RECEIPT.json'}.items()}
    refs['authority']={'path':str(E/(p['name']+'_BACKUP_PLAN.json')),'sha256':'8'*64}
    collector={'path':str(E/'SYNTHETIC_COLLECTOR.py'),'sha256':'9'*64}
    before={'physical_windows_boot_id':121,'windows_boot_utc':'2026-12-11T10:00:00Z',
        'wsl_boot_id':'11111111-1111-1111-1111-111111111111'}
    after={'physical_windows_boot_id':122,'windows_boot_utc':'2026-12-11T11:00:00Z',
        'wsl_boot_id':'22222222-2222-2222-2222-222222222222'}
    identity={'role':'warm','target_name':p['name'],'source_commit':p['source_commit'],
        'source_qualification':p['source_qualification'],'scope_authorization':scope_ref,
        'helper_source':c.q['private_operators']['physical_reboot_operator'],'configuration':refs['configuration']}
    pre={**identity,'collector_source':collector,'readiness_clearance':True,'unknowns':[],
        'initial_maintenance_pending_exception':False,'boot':before}
    post={**pre,'boot':after}
    command=['shutdown.exe','/r','/t','0']
    intent={**identity,'pre_inspection':refs['pre'],'before':before,'command':command}
    dispatch={**intent,'intent':refs['intent'],'physical_reboots_dispatched':1,
        'force':False,'retry_authorized':False,'returncode':0}
    runtime=copy.deepcopy(p['metadata']['runtime'])
    runtime.update(physical_windows_boot_id=after['physical_windows_boot_id'],wsl_boot_id=after['wsl_boot_id'],
        source_commit=p['source_commit'],cuda_initialized=False,no_model_or_checkpoint_opened=True)
    case.bound['live_runtime']=runtime;p['metadata']['runtime']=copy.deepcopy(runtime)
    proof={'windows_boot_utc':after['windows_boot_utc'],'runtime':runtime,
        'power_proof':{'exact_power_verified_before_NN':True,'target_power_limit_w':200,'gpu_uuid':runtime['gpu']['uuid']},
        'evidence':[refs['dependency']]}
    scope={'schema_version':'gx1_price_fact_warm_cold_physical_reboot_source_scope_v1',
        'source_preparation_authorized':True,'physical_reboot_already_user_authorized':False,
        **dict.fromkeys(('actual_reboot_or_training_authority_granted_by_this_scope','execution_authorized','training_authorized','TEST_authorized'),False),
        'training_scope':g.TRAINING_SCOPE,'initial_scope_authorization':g.DATA_SCOPE,
        'model_function':g.MODEL_FUNCTION,'roles':list(g.TRAINING_ROLES),'names':g.NAMES,
        'receipt_schema':g.REBOOT_SCHEMA,'private_helper_authorized':identity['helper_source']['path'],
        'private_backup_operator_authorized':backupref['path'],'backup_authority_schema':'gx1_price_fact_warm_cold_physical_backup_v1'}
    receipt={**identity,'schema_version':g.REBOOT_SCHEMA,'status':'PASS_NEW_PHYSICAL_BOOT_QUALIFIED',
        'plan':binding,'training_authority':False,'before':before,'after':after,
        'pre_inspection':refs['pre'],'dispatch':refs['dispatch'],'post_inspection':refs['post'],'postboot_proof':refs['proof']}
    configuration={**{k:v for k,v in identity.items()if k!='configuration'},'schema_version':'gx1_direction_path_physical_reboot_configuration_v1','physical_reboot_authorized':True}
    authority={'schema_version':scope['backup_authority_schema'],'execution_plan':binding,'role':'warm',
        'name':p['name'],'run_id':p['name'],'model_function':g.MODEL_FUNCTION,'source_commit':p['source_commit'],
        'source_qualification':p['source_qualification'],'scope_authorization':g.TRAINING_SCOPE,
        'physical_reboot_scope':scope_ref,'physical_reboot':refs['receipt'],'backup_operator':backupref}
    docs={refs[key]['path']:value for key,value in{
        'receipt':receipt,'pre':pre,'post':post,'dispatch':dispatch,'intent':intent,'proof':proof,
        'configuration':configuration,'authority':authority,'dependency':{'synthetic_source_witness':True}}.items()}
    docs[scope_ref['path']]=scope;docs.update(c.table)
    def read(value,**kwargs):return docs[value['path']]
    monkeypatch.setattr(g,'_first_side_reboot_read',read)
    c.table.update(docs)
    closure=owner.physical_reboot_source_refs(refs['receipt'],scope_ref,read)
    required=[*closure,refs['authority'],binding,backupref,g.TRAINING_SCOPE,p['operator'],p['source_qualification'],
        *[{'path':str(price.REPO/k),'sha256':v}for k,v in p['source_owners'].items()]]
    members={value['path']:value for value in required}
    manifest={'run_id':p['name'],'label':'SOURCE','plan':refs['authority'],
        'files':list(members.values())}
    physical={'run_id':p['name'],'label':'SOURCE','plan':refs['authority'],'manifest_sha256':refs['manifest']['sha256'],
        'members_verified':len(manifest['files']),'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True}
    docs.update({refs['manifest']['path']:manifest,refs['physical']['path']:physical});c.table.update(docs)
    case.gate.update(physical_reboot_scope=scope_ref,physical_reboot=refs['receipt'],
        SOURCE_backup={'manifest':refs['manifest'],'receipt':refs['physical']})
    return SimpleNamespace(case=case,docs=docs,refs=refs,authority=authority,manifest=manifest,physical=physical,
        owner=owner,read=read,scope_ref=scope_ref)


@pytest.mark.parametrize('preflight',[True,False])
def test_full_preflight_and_admitted_gate_validate_same_real_SOURCE_and_reboot_chain(warm_case,monkeypatch,preflight):
    c=_full_reboot_case(warm_case,monkeypatch,preflight=preflight);value=c.case.invoke()
    assert value['preflight']is preflight and value['physical_reboot']['receipt']==c.refs['receipt']
    assert value['training_authority_granted']is(not preflight)
    assert c.case.bound['payload_guard']['physical_payload_opens']=={}
    assert c.case.gate['claimed_invocations']==0 and c.case.gate['completed_invocations']==0


@pytest.mark.parametrize('preflight',[True,False])
@pytest.mark.parametrize('fault',['missing_authority_scope','missing_authority_receipt','missing_SOURCE_receipt_member',
    'missing_SOURCE_direct_member','unverified_SOURCE'])
def test_closed_preflight_cannot_skip_missing_authority_or_SOURCE_member(warm_case,monkeypatch,preflight,fault):
    c=_full_reboot_case(warm_case,monkeypatch,preflight=preflight)
    if fault=='missing_authority_scope':c.authority.pop('physical_reboot_scope')
    elif fault=='missing_authority_receipt':c.authority.pop('physical_reboot')
    elif fault=='unverified_SOURCE':c.case.gate['SOURCE_backup_verified']=False
    else:
        target=c.refs['receipt']if fault=='missing_SOURCE_receipt_member'else c.refs['dependency']
        c.manifest['files']=[v for v in c.manifest['files']if v!=target]
        c.physical['members_verified']=len(c.manifest['files'])
    with pytest.raises((ValueError,KeyError)):c.case.invoke()
    assert c.case.bound['payload_guard']['physical_payload_opens']=={}
    assert c.case.gate['claimed_invocations']==0 and c.case.gate['completed_invocations']==0


@pytest.mark.parametrize('fault',['missing_scope','missing_receipt','wrong_plan','wrong_scope','wrong_role'])
def test_backup_authority_requires_exact_verified_reboot_before_pack(warm_case,monkeypatch,fault):
    c=_full_reboot_case(warm_case,monkeypatch,preflight=True);p=warm_case.plan
    if fault=='missing_scope':c.authority.pop('physical_reboot_scope')
    elif fault=='missing_receipt':c.authority.pop('physical_reboot')
    elif fault=='wrong_plan':c.docs[c.refs['receipt']['path']]['plan']={'path':'/synthetic/foreign.json','sha256':'b'*64}
    elif fault=='wrong_scope':c.authority['physical_reboot_scope']={'path':'/synthetic/foreign.json','sha256':'b'*64}
    else:c.docs[c.refs['receipt']['path']]['role']='cold'
    with pytest.raises((ValueError,KeyError)):
        c.owner._verified_reboot_binding(c.authority,p,warm_case.q,c.read)


def test_shared_direct_selector_matches_existing_owner_and_rejects_payload_recursion():
    owner=_metadata_backup_owner()
    before=ast.parse((price.REPO/'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py').read_text())
    after=ast.parse(Path(owner.__file__).read_text())
    select=lambda tree:next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='_first_side_reboot_direct_refs')
    assert ast.dump(select(before),include_attributes=False)==ast.dump(select(after),include_attributes=False)
    direct={'path':'/synthetic/META.json','sha256':'a'*64}
    payload={'path':'/synthetic/NEVER_OPEN.npz','sha256':'b'*64}
    assert owner._first_side_reboot_direct_refs({'direct':direct,'required_members':[payload],'nested':{'payload':payload}})==[direct]



@pytest.mark.parametrize('child',['receipt','pre','dispatch','post','proof','intent','configuration','scope'])
def test_shared_closure_never_bypasses_authenticated_JSON_reader(warm_case,monkeypatch,child):
    c=_full_reboot_case(warm_case,monkeypatch,preflight=True)
    target=c.scope_ref if child=='scope'else c.refs[child]
    seen=[]
    def rejecting_reader(binding):
        seen.append(binding)
        if binding==target:raise ValueError('SYNTHETIC_JSON_SHA_MISMATCH')
        return c.read(binding)
    with pytest.raises(ValueError,match='SYNTHETIC_JSON_SHA_MISMATCH'):
        c.owner.physical_reboot_source_refs(c.refs['receipt'],c.scope_ref,rejecting_reader)
    assert target in seen


@pytest.mark.parametrize('fault',['conflicting_hash','direct_payload'])
def test_shared_closure_rejects_conflicting_refs_and_binary_members(warm_case,monkeypatch,fault):
    c=_full_reboot_case(warm_case,monkeypatch,preflight=True)
    proof=c.docs[c.refs['proof']['path']]
    if fault=='conflicting_hash':proof['evidence'].append({**c.refs['dependency'],'sha256':'f'*64})
    else:proof['evidence'].append({'path':'/synthetic/NEVER_OPEN.npz','sha256':'f'*64})
    with pytest.raises(ValueError,match='CONFLICTING_DIRECT_REBOOT_REF|ONLY_DIRECT_REBOOT_METADATA'):
        c.owner.physical_reboot_source_refs(c.refs['receipt'],c.scope_ref,c.read)



def test_scientific_scope_stays_closed_without_measured_budget(monkeypatch):
    p={'schema_version':price.TRAINING_SCHEMA,'model_function':price.MODEL_FUNCTION,'role':'scientific','name':price.SCI_NAME}
    monkeypatch.setattr(price,'read_plan',lambda *_:p);monkeypatch.setattr(price,'SCI_SCOPE',None)
    import importlib.util
    def forbidden(*a,**k):pytest.fail('unbound scientific scope imported a private guard')
    monkeypatch.setattr(importlib.util,'spec_from_file_location',forbidden)
    assert price.is_price_scientific(p)and not price.is_price_training(p)
    for invoke in(lambda:price.training_launch_facts('/synthetic/SCI.json','a'*64),
        lambda:price.require_training_execution('/synthetic/SCI.json','a'*64,'scientific',bound_metadata={}),
        price.scientific_execution_profile):
        with pytest.raises(ValueError,match='SCI_SCOPE_AND_MEASURED_TIMING_UNBOUND'):invoke()


def test_scientific_counts_outputs_and_payload_opens_match_one_full_TRAIN_pass(original):
    p=copy.deepcopy(original.documents['plan']);p.update(schema_version=price.TRAINING_SCHEMA,
        model_function=price.MODEL_FUNCTION,role='scientific',name=price.SCI_NAME,output_root=str(E/price.SCI_NAME))
    p['inputs']['initial_prediction']=copy.deepcopy(original.documents['result']['readout']['prediction']['arrays'])
    limits=price.training_role_limits('scientific',p['metadata']['batch_support'])
    assert {k:limits[k]for k in('NN_forwards','forward_rows','optimizer_updates','backward_calls','logical_batches_consumed',
        'model_fits','checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips','score_calls',
        'model_restores','checkpoint_loads','gradient_probe_calls','direct_loss_autograd_calls')}=={
        'NN_forwards':7388,'forward_rows':709100,'optimizer_updates':3694,'backward_calls':3694,'logical_batches_consumed':3694,
        'model_fits':1,'checkpoint_writes':15,'checkpoint_readbacks':15,'checkpoint_prepublication_roundtrips':15,
        'score_calls':5,'model_restores':0,'checkpoint_loads':0,'gradient_probe_calls':0,'direct_loss_autograd_calls':0}
    names=price.training_output_names('scientific');assert len(names)==len(set(names))==55
    assert sum(n.endswith('.pt')for n in names)==15 and sum(n.endswith('.json')for n in names)==39
    assert names.count('TRAIN_FINAL.npz')==1
    io=price.training_physical_io(p);assert len(io['per_path_open_counts'])==21 and io['total_payload_opens']==49
    assert all('CURSOR001.pt'not in path for path in io['per_path_open_counts'])


@pytest.mark.parametrize('fault',['missing_timing','status','model','hardware','deadline_bool'])
def test_scientific_budget_rejects_unqualified_or_changed_hardware(monkeypatch,fault):
    binding={'path':'/synthetic/SCI_SCOPE.json','sha256':'a'*64};timeref={'path':'/synthetic/TIMING.json','sha256':'b'*64}
    execution=copy.deepcopy(old.training_execution_profile('scientific'))
    scope={'timing_budget_qualification':timeref,'model_contract_sha256':'c'*64,'execution':execution}
    timing={'status':'PASS_MEASURED_7250_PHASE_TIMING_BUDGET','model_contract_sha256':'c'*64,'execution':copy.deepcopy(execution)}
    if fault=='missing_timing':scope.pop('timing_budget_qualification')
    elif fault=='status':timing['status']='UNMEASURED'
    elif fault=='model':timing['model_contract_sha256']='d'*64
    elif fault=='hardware':scope['execution']['memory']='21G';timing['execution']=copy.deepcopy(scope['execution'])
    else:scope['execution']['outer_seconds']=True;timing['execution']=copy.deepcopy(scope['execution'])
    monkeypatch.setattr(price,'SCI_SCOPE',binding)
    monkeypatch.setattr(price,'read_ref',lambda v:scope if v==binding else timing)
    with pytest.raises((ValueError,KeyError)):price.scientific_execution_profile()


def _centered_up_plan():
    name=price.CENTERED_UP_SCI_NAME
    return {'schema_version':price.TRAINING_SCHEMA,'model_function':price.MODEL_FUNCTION,'role':'scientific',
        'name':name,'stage':name.lower(),'output_root':str(E/name),'recipe':price.RECIPE,
        'training_objective':{'auxiliary_loss_weight':0.0},'up_gradient_routing':price.CENTERED_UP_ROUTING_ID}


def test_centered_up_exact_scientific_dispatch_and_unchanged_io(monkeypatch):
    from gx1 import contracts
    plan=_centered_up_plan();name=plan['name'];path=E/(name+'_PLAN.json');sha='a'*64
    plan['inputs']={key:{'path':'/opaque/'+key+'.npz','sha256':'a'*64} for key in
        ('feature_archive','target_arrays','direction_path_target_arrays','price_fact_target_arrays','initial_prediction')}
    def forbidden(*args,**kwargs):pytest.fail('centered SCI entered a legacy guard')
    gate=SimpleNamespace(launch_facts=lambda *args:args,require_execution=lambda *args,**kwargs:(args,kwargs))
    monkeypatch.setattr(contracts,'native_m5_price_fact_centered_up_execution_v1',gate,raising=False)
    monkeypatch.setattr(price,'_ablation_training_guard',forbidden)
    monkeypatch.setattr(price,'read_plan',lambda *_:plan)
    assert price.is_centered_up_scientific(plan) and price.is_price_scientific(plan) and price.is_ablation_training(plan)
    assert price.training_auxiliary_loss_weight(plan)==0.0
    assert price.training_launch_facts(path,sha)==(path,sha)
    assert price.require_training_execution(path,sha,'scientific',bound_metadata={})==((path,sha,'scientific'),{'bound_metadata':{}})
    with pytest.raises(ValueError,match='EXACT_ABLATION_ROLE'):
        price.require_training_execution(path,sha,'cold',bound_metadata={})
    io=price.training_physical_io(plan)
    assert io['total_payload_opens']==49 and len(io['per_path_open_counts'])==21
    assert io['per_path_open_counts'][str(E/name/'TRAIN_FINAL.npz')]==3
    gradient=ast.parse((price.REPO/'gx1/audit/native_m5_price_fact_centered_up_gradient_v1.py').read_text())
    route=next(node.value for node in gradient.body if isinstance(node,ast.Assign)
        and any(isinstance(target,ast.Name) and target.id=='ROUTING_ID' for target in node.targets))
    assert ast.literal_eval(route)==price.CENTERED_UP_ROUTING_ID


@pytest.mark.parametrize('fault',['missing_route','different_route','stage','SCI005','old_calendar','wrong_role','wrong_schema'])
def test_centered_up_routing_cannot_leave_exact_scientific_namespace(monkeypatch,fault):
    plan=_centered_up_plan()
    if fault=='missing_route':plan.pop('up_gradient_routing')
    elif fault=='different_route':plan['up_gradient_routing']='other'
    elif fault=='stage':plan['stage']=price.ABLATION_SCI_005_NAME.lower()
    elif fault=='SCI005':plan['name']=price.ABLATION_SCI_005_NAME
    elif fault=='old_calendar':plan['name']=price.CALENDAR_ORDER_NAME
    elif fault=='wrong_role':plan['role']='warm'
    else:plan['schema_version']=price.SCHEMA
    monkeypatch.setattr(price,'read_plan',lambda *_:plan)
    for invoke in (lambda:price.training_launch_facts('/opaque/PLAN.json','a'*64),
        lambda:price.require_training_execution('/opaque/PLAN.json','a'*64,'scientific',bound_metadata={}),
        lambda:price.training_auxiliary_loss_weight(plan)):
        with pytest.raises(ValueError,match='EXACT_CENTERED_UP_SCIENTIFIC_ROUTING|UNBOUND_UP_GRADIENT_ROUTING'):
            invoke()
    if fault=='SCI005':
        plan.pop('up_gradient_routing')
        assert not price.is_centered_up_scientific(plan) and price.training_auxiliary_loss_weight(plan)==0.0


def test_centered_up_timing_requires_own_closed_source_scope(monkeypatch):
    from gx1 import contracts
    plan=_centered_up_plan()
    scope_ref={'path':str(price.CENTERED_UP_SCI_SCOPE_PATH),'sha256':'a'*64}
    timing_ref={'path':'/opaque/TIMING.json','sha256':'b'*64}
    plan['inputs']={'scope_authorization':scope_ref}
    execution={**old.training_execution_profile('scientific'),'outer_seconds':45030,'internal_seconds':45000}
    scope={'schema':price.TRAINING_SCHEMA,'model_function':price.MODEL_FUNCTION,'raw_scalar_outputs':7250,
        'roles':['scientific'],'names':{'scientific':plan['name']},'recipe':price.RECIPE,
        'source_preparation_authorized':True,'source_only_not_job_admission':True,
        **dict.fromkeys(('execution_authorized','genuine_payload_reads_authorized',
            'genuine_native_model_or_optimizer_work_authorized','training_authorized','bounded_optimizer_updates_authorized',
            'scientific_fit_authorized','heavy_payload_authorized','TEST_authorized','TEST_read_allowed','M1_used','GC_used',
            'Entry_Exit_broker_orders_spending_promotion_authority'),False),
        'up_gradient_routing':price.CENTERED_UP_ROUTING_ID,'training_objective':plan['training_objective'],
        'timing_budget_qualification':timing_ref,'model_contract_sha256':'c'*64,'execution':execution}
    timing={'status':'PASS_MEASURED_7250_PHASE_TIMING_BUDGET','model_contract_sha256':'c'*64,'execution':copy.deepcopy(execution)}
    def read_timing(value):
        assert value==timing_ref
        return timing
    monkeypatch.setattr(contracts,'native_m5_price_fact_centered_up_execution_v1',
        SimpleNamespace(scope=lambda value:(scope_ref,scope)),raising=False)
    monkeypatch.setattr(price,'read_ref',read_timing)
    assert price.scientific_execution_profile(plan)==execution
    timing['status']='UNMEASURED'
    with pytest.raises(ValueError,match='SCI_EXACT_MEASURED_DEADLINE_UNCHANGED_HARDWARE'):
        price.scientific_execution_profile(plan)
    scope['up_gradient_routing']='old'
    with pytest.raises(ValueError,match='EXACT_CENTERED_UP_SCOPE_ROUTING'):
        price.scientific_execution_profile(plan)


def _isolated_canonical_dispatch(monkeypatch,operation,kind):
    path=price.REPO/'gx1/audit/native_m5_first_hit_opportunity_study_v1.py';tree=ast.parse(path.read_text())
    node=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name==operation][-1]
    events=[];p={'kind':kind};name='FOREIGN.json'
    if kind in('data','initial'):name=price.DATA_INITIAL_NAMES[kind]+'_PLAN.json'
    api=SimpleNamespace(DATA_INITIAL_NAMES=price.DATA_INITIAL_NAMES,is_price_training=lambda v:kind in('warm','cold'),
        is_price_scientific=lambda v:kind=='scientific')
    numerical=SimpleNamespace(inspect=lambda *a,**k:events.append('price')or{'price':True},
        run=lambda *a,**k:events.append('price')or{'price':True})
    import builtins
    def imports(name,*a,**k):
        if name=='gx1.contracts':return SimpleNamespace(native_m5_price_fact_execution_v1=api)
        if name=='gx1.audit.native_m5_price_fact_study_v1':return numerical
        raise AssertionError('isolated dispatch imported an unexpected numerical owner: '+name)
    ns={'Path':Path,'execution':SimpleNamespace(read_plan=lambda *a:p),
        '_before_price_fact_'+operation:lambda *a,**k:events.append('legacy')or{'legacy':True}}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
    with monkeypatch.context()as m:
        m.setattr(builtins,'__import__',imports)
        kwargs={'admitted':False}if operation=='inspect'else{'preflight':True}
        value=ns[operation]('/synthetic/'+name,'a'*64,**kwargs)
    expected='legacy'if kind=='legacy'else'price';assert value=={expected:True}and events==[expected]


@pytest.mark.parametrize('kind',['scientific','warm','cold','data','initial','legacy'])
def test_canonical_inspect_routes_exact_science_and_preserves_old_cases(monkeypatch,kind):
    _isolated_canonical_dispatch(monkeypatch,'inspect',kind)


@pytest.mark.parametrize('kind',['scientific','warm','cold','data','initial','legacy'])
def test_canonical_run_routes_exact_science_and_preserves_old_cases(monkeypatch,kind):
    _isolated_canonical_dispatch(monkeypatch,'run',kind)



@pytest.fixture
def science_bridge_case(tmp_path,monkeypatch):
    """Original SCI source bytes and accepted003 metadata; no current-source or payload substitution."""
    import subprocess
    path=price.SCI_GUARD_PATH;spec=importlib.util.spec_from_file_location('price_science_metadata_regression',path)
    g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    acceptance_ref=ref(E/'M5_PRICE_FACT_GENUINE_WARM_COLD_20261211_003_ACCEPTANCE_CORRECTION.json')
    accepted=price.read_ref(acceptance_ref);oq=price.read_ref(accepted['source_qualification'])
    baseline=oq['source_owner_scopes'][price.TRAINING_SCHEMA]
    scope=price.read_ref(price.SCI_SCOPE)
    original_ref={'path':str(E/(price.SCI_NAME+'_PLAN.json')),
        'sha256':'b4a8b50025744102f055b41c2a3095ad59b3499566e71e6e911d67824fd2a123'}
    plan=price.read_ref(original_ref)
    bridge=price.read_ref(plan['inputs']['source_bridge'])
    parent=price.read_ref(accepted['roles']['warm']['plan']);initial=price.read_ref(parent['inputs']['initial_result'])
    changed={key for key in baseline if baseline[key]!=plan['source_owners'][key]}
    assert changed==set(bridge['source_deltas'])==set(scope['allowed_source_delta_nodes'])
    original_bytes={}
    for key in changed:
        data=subprocess.check_output(['git','show',plan['source_commit']+':'+key],cwd=price.REPO)
        assert hashlib.sha256(data).hexdigest()==plan['source_owners'][key]
        original_bytes[price.REPO/key]=data
    read_bytes=Path.read_bytes
    monkeypatch.setattr(Path,'read_bytes',lambda p:original_bytes[p] if p in original_bytes else read_bytes(p))
    scope['source_bridge_path']=str(tmp_path/'SCI_BRIDGE.json')
    bridgeref=put(Path(scope['source_bridge_path']),bridge);plan['inputs']['source_bridge']=bridgeref
    q={'source_bridge':bridgeref};plan['source_qualification']=put(tmp_path/'SCI_Q.json',q)
    cold=price.read_ref(accepted['roles']['cold']['plan'])
    plan['metadata']['runtime']=copy.deepcopy(cold['metadata']['runtime'])
    plan['metadata']['runtime'].update(physical_windows_boot_id=cold['metadata']['runtime']['physical_windows_boot_id']+1,
        wsl_boot_id='ffffffff-ffff-ffff-ffff-ffffffffffff')
    return SimpleNamespace(g=g,plan=plan,scope=scope,spec=plan['metadata']['model_contract'],initial=initial,
        accepted=accepted,baseline=baseline,bridge=bridge,bridgeref=bridgeref)


def test_scientific_prerequisite_reuses_actual003_full10_and_source_under_separate_current_identity(science_bridge_case,monkeypatch):
    c=science_bridge_case;opened=[]
    def boundary(original):
        def check(path,*a,**k):
            if not isinstance(path,int)and Path(path).suffix.lower()in('.npz','.pt','.npy','.parquet','.safetensors'):
                opened.append(str(path));pytest.fail('scientific metadata prerequisite opened a numerical payload')
            return original(path,*a,**k)
        return check
    import builtins
    monkeypatch.setattr(builtins,'open',boundary(builtins.open));monkeypatch.setattr(io,'open',boundary(io.open))
    c.g._qualified_scientific_mechanics(c.plan,c.scope,c.spec,c.initial)
    assert opened==[]


@pytest.mark.parametrize('fault',['missing_delta','extra_delta','constant_delta','missing_protected_step','changed_timer_allowlist',
    'original_owner_relabel','current_owner_relabel','old_boot','missing_SOURCE_pair'])
def test_scientific_bridge_rejects_incomplete_source_or_mechanics_relabel(science_bridge_case,fault):
    c=science_bridge_case
    if fault=='missing_delta':c.scope['allowed_source_delta_nodes'].pop(next(iter(c.scope['allowed_source_delta_nodes'])))
    elif fault=='extra_delta':c.scope['allowed_source_delta_nodes']['gx1/UNQUALIFIED.py']=[]
    elif fault=='constant_delta':c.scope['allowed_source_delta_nodes'][next(iter(c.scope['allowed_source_delta_nodes']))]=[]
    elif fault=='missing_protected_step':c.scope['protected_function_asts'].pop('gx1/audit/native_m5_first_hit_opportunity_study_v1.py')
    elif fault=='changed_timer_allowlist':c.scope['timing_AST_qualification']['exact_statement_sha256_counts']={}
    elif fault in('original_owner_relabel','current_owner_relabel'):
        key='original_source_owners'if fault=='original_owner_relabel'else'current_source_owners'
        bridge=copy.deepcopy(c.bridge);bridge[key][next(iter(bridge[key]))]='0'*64
        put(Path(c.bridgeref['path']),bridge)
    elif fault=='old_boot':
        cold=price.read_ref(c.accepted['roles']['cold']['plan']);c.plan['metadata']['runtime']=copy.deepcopy(cold['metadata']['runtime'])
    else:c.scope['mechanics_SOURCE_backup']={}
    with pytest.raises((ValueError,KeyError)):
        c.g._qualified_scientific_mechanics(c.plan,c.scope,c.spec,c.initial)


def _ablation_execution_fixture(tmp_path,monkeypatch,role):
    name=price.ABLATION_TRAINING_NAMES[role]
    names={'scientific':name} if role=='scientific' else {r:price.ABLATION_TRAINING_NAMES[r]for r in price.TRAINING_ROLES}
    scope_path=price.ABLATION_SCI_SCOPE_PATH if role=='scientific' else price.ABLATION_TRAINING_SCOPE_PATH
    scope_ref={'path':str(scope_path),'sha256':'a'*64}
    q_ref={'path':str(E/'SYNTHETIC_AUX0_QUALIFICATION.json'),'sha256':'b'*64}
    timing_ref={'path':str(E/'SYNTHETIC_AUX0_TIMING.json'),'sha256':'c'*64}
    guard=tmp_path/'guard.py'
    guard.write_text(
        'from pathlib import Path\n'
        f'TRAINING_SCOPE_PATH=Path({str(scope_path)!r})\n'
        f'SCHEMA={price.TRAINING_SCHEMA!r}\n'
        f'NAMES={names!r}\n'
        'TRAINING_SCOPE=None\n'
        'def bind_scope(ref):\n'
        '    assert TRAINING_SCOPE is None and Path(ref["path"])==TRAINING_SCOPE_PATH\n'
        '    globals()["TRAINING_SCOPE"]=ref\n'
        'def training_launch_facts(path,sha256):\n'
        '    return TRAINING_SCOPE\n'
        'def require_training_execution(path,sha256,role,**kwargs):\n'
        '    return TRAINING_SCOPE,role\n')
    patch_attr='ABLATION_SCI_GUARD_PATH' if role=='scientific' else 'ABLATION_TRAINING_GUARD_PATH'
    monkeypatch.setattr(price,patch_attr,guard)
    owners=dict.fromkeys(price.TRAINING_SOURCE_REQUIRED,'d'*64)
    operator={'path':str(price.REPO/price.WORKER),'sha256':owners[price.WORKER]}
    plan={'schema_version':price.TRAINING_SCHEMA,'model_function':price.MODEL_FUNCTION,
        'role':role,'name':name,'stage':name.lower(),'output_root':str(E/name),
        'profile':price.MODEL_FUNCTION+'_training_cuda_v1','recipe':copy.deepcopy(price.RECIPE),
        'training_objective':copy.deepcopy(price.ABLATION_TRAINING_OBJECTIVE),
        'inputs':{'scope_authorization':scope_ref},'source_qualification':q_ref,
        'source_commit':'e'*40,'source_owners':owners,'source_owner_count':len(owners),'operator':operator}
    scope={'schema':price.TRAINING_SCHEMA,'model_function':price.MODEL_FUNCTION,'raw_scalar_outputs':7250,
        'roles':list(names),'names':names,'recipe':copy.deepcopy(price.RECIPE),
        'training_objective':copy.deepcopy(price.ABLATION_TRAINING_OBJECTIVE),
        'source_preparation_authorized':True,'source_only_not_job_admission':True,
        'source_owner_count':len(owners),'source_owner_paths':sorted(owners),'private_training_guard_source':ref(guard),
        **dict.fromkeys(('execution_authorized','genuine_payload_reads_authorized',
            'genuine_native_model_or_optimizer_work_authorized','training_authorized',
            'bounded_optimizer_updates_authorized','scientific_fit_authorized','heavy_payload_authorized',
            'TEST_authorized','TEST_read_allowed','M1_used','GC_used',
            'Entry_Exit_broker_orders_spending_promotion_authority'),False)}
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','scope_authorization':scope_ref,
        'source_commit':plan['source_commit'],'operator':operator,'source_owner_scopes':{price.TRAINING_SCHEMA:owners},
        'private_operators':{'training_execution_guard':ref(guard)}}
    execution=old.training_execution_profile('scientific')
    scope.update(timing_budget_qualification=timing_ref,execution=execution,model_contract_sha256='f'*64)
    timing={'status':'PASS_MEASURED_7250_PHASE_TIMING_BUDGET','model_contract_sha256':'f'*64,
        'execution':copy.deepcopy(execution)}
    refs={scope_ref['path']:scope,q_ref['path']:q,timing_ref['path']:timing}
    monkeypatch.setattr(price,'read_plan',lambda *_:plan)
    monkeypatch.setattr(price,'read_ref',lambda binding:refs[binding['path']])
    return SimpleNamespace(plan=plan,scope=scope,q=q,timing=timing,guard=guard,scope_ref=scope_ref,
        path=str(E/(name+'_PLAN.json')),sha256='1'*64)


@pytest.mark.parametrize('role',['warm','cold','scientific'])
def test_ablation_execution_uses_only_its_exact_one_use_guard_namespace(tmp_path,monkeypatch,role):
    case=_ablation_execution_fixture(tmp_path,monkeypatch,role)
    assert price.training_auxiliary_loss_weight(case.plan)==0.0
    assert price.training_launch_facts(case.path,case.sha256)==case.scope_ref
    assert price.require_training_execution(case.path,case.sha256,role,bound_metadata={})==(case.scope_ref,role)
    inputs=case.plan['inputs']
    keys=('feature_archive','target_arrays','direction_path_target_arrays','price_fact_target_arrays','initial_prediction')
    inputs.update({k:{'path':'/opaque/'+k+'.npz','sha256':'a'*64}for k in keys})
    if role=='cold':inputs['warm_checkpoint']={'path':'/opaque/WARM.pt','sha256':'a'*64}
    io=price.training_physical_io(case.plan)
    assert io['total_payload_opens']=={'warm':20,'cold':22,'scientific':49}[role]
    assert not any('/'+price.TRAINING_NAMES[role]+'/' in p for p in io['per_path_open_counts'])


@pytest.mark.parametrize('value',[None,0,False,-0.0,1.0,'0.0',float('nan')])
def test_ablation_accepts_only_the_exact_finite_float_weight(tmp_path,monkeypatch,value):
    case=_ablation_execution_fixture(tmp_path,monkeypatch,'warm')
    case.plan['training_objective']['auxiliary_loss_weight']=value
    with pytest.raises(ValueError,match='EXACT_ABLATION_AUXILIARY_LOSS_WEIGHT'):
        price.training_launch_facts(case.path,case.sha256)


@pytest.mark.parametrize('fault',['historical_scope','TEST','recipe','namespace','Q','guard_sha','timing','misrouted_role'])
def test_ablation_rejects_unqualified_metadata_before_private_import(tmp_path,monkeypatch,fault):
    case=_ablation_execution_fixture(tmp_path,monkeypatch,'scientific')
    role='scientific'
    if fault=='historical_scope':case.plan['inputs']['scope_authorization']=price.SCI_SCOPE
    elif fault=='TEST':case.scope['TEST_authorized']=True
    elif fault=='recipe':case.plan['recipe']['seed']+=1
    elif fault=='namespace':case.plan['output_root']=str(E/price.SCI_NAME)
    elif fault=='Q':case.q['operator']=None
    elif fault=='guard_sha':case.guard.write_text('unqualified bytes\n')
    elif fault=='timing':case.timing['status']='UNMEASURED'
    else:role='warm'
    def forbidden(*a,**k):pytest.fail('invalid ablation metadata imported a private guard')
    monkeypatch.setattr(importlib.util,'spec_from_file_location',forbidden)
    with pytest.raises(ValueError):
        price.require_training_execution(case.path,case.sha256,role,bound_metadata={})


def test_original_training_identity_cannot_claim_ablation_weight(tmp_path,monkeypatch):
    case=_ablation_execution_fixture(tmp_path,monkeypatch,'warm')
    case.plan['name']=price.WARM_COLD_NAMES['warm']
    with pytest.raises(ValueError,match='UNBOUND_TRAINING_OBJECTIVE'):
        price.training_launch_facts(case.path,case.sha256)
    case.plan.pop('training_objective')
    assert price.training_auxiliary_loss_weight(case.plan)==1.0
