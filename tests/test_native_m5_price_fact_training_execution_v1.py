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
        'physical_reboot_scope_path':str(E/'M5_PRICE_FACT_FULL_DAY_WARM_COLD_PHYSICAL_REBOOT_SOURCE_SCOPE_20261211_001.json')}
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


def test_accepted_original_INITIAL_enters_exact_WARM_metadata_without_payload_or_numeric_import(warm_case,monkeypatch):
    c=warm_case;opened=[];before={k for k in sys.modules if k.split('.')[0]in('torch','numpy','numba')}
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


@pytest.mark.parametrize('role',['scientific','frozen_dev','initial','data'])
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
    policyref={'path':'/synthetic/POLICY.json','sha256':'f'*64};c.table[policyref['path']]=policy
    facts={'role':'warm','name':p['name'],'output_root':p['output_root'],'execution':p['execution']}
    monkeypatch.setattr(g,'training_launch_facts',lambda *_:facts)
    def source(gate,plan,binding):
        events.append('SOURCE');g.need(gate['SOURCE_backup_verified']is True,'SOURCE_TEST_SEAM')
    monkeypatch.setattr(price,'_source_backup',source)
    monkeypatch.setattr(g,'require_physical_reboot',lambda *args:events.append('REBOOT')or{'qualified':True})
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
    assert c.events==([]if preflight else['SOURCE','REBOOT'])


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
        def rejected(*args):raise ValueError('missing actual own fresh physical boot')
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


def test_exact_bound336_source_closure_preserves_accepted_INITIAL(warm_case):
    c=warm_case;_closed336(c)
    facts=c.guard.training_launch_facts(c.binding['path'],c.binding['sha256'])
    assert facts['role']=='warm'and facts['name']==price.WARM_COLD_NAMES['warm']


def test_bound336_count_and_path_tampering_still_fail_closed(warm_case):
    c=warm_case;_closed336(c);c.q['source_owner_count']=335
    with pytest.raises(ValueError,match='TRAIN_SOURCE_Q'):c.guard._source(c.plan,c.scope)
    c.q['source_owner_count']=336;c.scope['source_owner_paths']=c.scope['source_owner_paths'][:-1]
    with pytest.raises(ValueError,match='SOURCE_CLOSURE'):c.guard._source(c.plan,c.scope)
