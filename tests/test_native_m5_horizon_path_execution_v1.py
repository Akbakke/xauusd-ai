"""Synthetic metadata/dispatcher checks; no host sensor, real arrays or CUDA."""
import copy,hashlib,json,re
from pathlib import Path
import pytest
from gx1.contracts import native_m5_horizon_path_execution_v1 as owner


def recipe():
    return {'train_batch_rows':96,'eval_batch_rows':256,'passes':1,'scheduler':None,
            'checkpoint_every_logical_batches':256}


@pytest.mark.parametrize('role',owner.ROLES)
def test_finite_role_ceiling_and_30_second_grace(role):
    maximum=owner.ROLE_CEILINGS[role];p=owner.execution_profile(role,maximum)
    assert p['outer_seconds']==maximum and p['internal_seconds']==maximum-30
    assert p['memory']=='20G'and p['swap']=='512M'
    for bad in(30,0,-1,maximum+1,True):
        with pytest.raises(ValueError):owner.execution_profile(role,bad)


def test_full_train_role_geometry_and_actual_update_flags():
    flags=[True]*3694;r=recipe()
    expected={'initial':(3694,354550,0),'warm':(3,214,2),
              'cold':(1,22,1),'scientific':(5079,709100,3694)}
    for role,(forwards,rows,updates)in expected.items():
        limits=owner.role_limits(role,r,flags)
        assert (limits['NN_forwards'],limits['forward_rows'],limits['optimizer_updates'])==(forwards,rows,updates)
        assert limits['target_arrays_decoded']==5 and limits['feature_arrays_decoded']==27
        assert limits['scheduler_updates']==limits['EMA_updates']==limits['SCORE_rows']==limits['TEST_rows']==0
    flags[-1]=False
    assert owner.role_limits('warm',r,flags)['optimizer_updates']==1
    assert owner.role_limits('cold',r,flags)['optimizer_updates']==0
    assert owner.role_limits('cold',r,flags)['logical_batches_consumed']==1
    assert owner.role_limits('cold',r,flags)['all_null_batches']==1
    assert owner.recipe_geometry(r)==(3694,22)
    assert owner.role_limits('scientific',r,flags)['optimizer_updates']==3693
    for role,total in {'initial':12,'warm':11,'cold':13,'scientific':40}.items():
        p={'role':role,'recipe':r,'output_root':'synthetic_out','inputs':{
            key:{'path':key}for key in('feature_archive','target_arrays','restore_checkpoint')}}
        io=owner.physical_io(p)
        assert io['total_payload_opens']==total
        assert all(count==2 for path,count in io['per_path_open_counts'].items()if path.endswith('.pt')and path!='restore_checkpoint')


@pytest.fixture
def plan(tmp_path,monkeypatch):
    monkeypatch.setattr(owner,'EVIDENCE',tmp_path)
    monkeypatch.setattr(owner,'REPO',tmp_path/'repo')
    role='initial';name='M5_HORIZON_PATH_INITIAL_20261206_901'
    p={'schema_version':owner.SCHEMA,'kind':owner.MODEL_FUNCTION,'model_function':owner.MODEL_FUNCTION,
       'profile':owner.PROFILE,'role':role,'name':name,'stage':name.lower(),
       'output_root':str(tmp_path/name),'max_invocations':1,'training_authorized':False,
       'scientific_fit_authorized':False,'M1_used':False,'GC_used':False,'TEST_read_allowed':False,
       'Entry_Exit_broker_orders_spending_promotion_authority':False,
       'execution':owner.execution_profile(role,1800),'metadata':{'runtime':{'gpu':{},'library_versions':{}}}}
    path=tmp_path/(name+'_PLAN.json')
    def save(value):
        raw=json.dumps(value,sort_keys=True).encode();path.write_bytes(raw)
        return str(path),hashlib.sha256(raw).hexdigest()
    return p,save


def test_exact_initial_plan_and_new_cli_have_no_update_authority(plan):
    p,save=plan;path,sha=save(p);facts=owner.launch_facts(path,sha)
    assert facts['role']=='initial'
    metadata={'plan':{'path':path,'sha256':sha},'plan_value':p,'preflight':True,
        'output_root':p['output_root'],'policy':{'path':'policy','sha256':'a'*64},
        'payload_guard':{},'live_runtime':p['metadata']['runtime']}
    args=[str(owner.REPO/owner.WORKER),'--plan-json',path,'--plan-sha256',sha,'--preflight']
    env=owner.environment_binding(path,sha,'initial',p['execution'])
    proof=owner.require_execution(path,sha,'initial',bound_metadata=metadata,environ=env,argv=args,
        executable=str(owner.REPO/'.venv/bin/python'),cwd=str(owner.REPO),
        trainer_check=lambda:{'synthetic_resource_guard':True},
        power_check=lambda _: {'exact_power_verified_before_NN':True,'target_power_limit_w':200})
    assert proof['training_authority_granted']is proof['bounded_update_authority_granted']is proof['scientific_fit_authority_granted']is False
    assert proof['power_proof']['target_power_limit_w']==200


@pytest.mark.parametrize('fault',['old_name','old_schema','wrong_SHA','bool_invocation','update_initial','deadline','existing_root'])
def test_plan_alias_relaunch_or_budget_mismatch_denied(plan,fault):
    p,save=plan
    if fault=='old_name':p['name']='M5_LOW_ADVERSE_INITIAL_20261206_901'
    elif fault=='old_schema':p['schema_version']='old'
    elif fault=='bool_invocation':p['max_invocations']=True
    elif fault=='update_initial':p['training_authorized']=True
    elif fault=='deadline':p['execution']['outer_seconds']=1801
    elif fault=='existing_root':Path(p['output_root']).mkdir()
    path,sha=save(p)
    if fault=='wrong_SHA':sha='0'*64
    with pytest.raises(ValueError):owner.launch_facts(path,sha)


def test_ambient_mixed_route_and_non200W_proof_denied(plan):
    p,save=plan;path,sha=save(p)
    metadata={'plan':{'path':path,'sha256':sha},'plan_value':p,'preflight':False,
        'output_root':p['output_root'],'policy':{},'payload_guard':{},'live_runtime':p['metadata']['runtime']}
    args=[str(owner.REPO/owner.WORKER),'--plan-json',path,'--plan-sha256',sha]
    env=owner.environment_binding(path,sha,'initial',p['execution'])
    kw=dict(bound_metadata=metadata,environ=env,argv=args,executable=str(owner.REPO/'.venv/bin/python'),
            cwd=str(owner.REPO),trainer_check=lambda:{})
    for watts in(199,250,True):
        with pytest.raises(ValueError,match='ACTUAL_200W'):
            owner.require_execution(path,sha,'initial',**kw,
                power_check=lambda _,w=watts:{'exact_power_verified_before_NN':True,'target_power_limit_w':w})
    env['GX1_NATIVE_OLD_ROUTE']='true'
    with pytest.raises(ValueError,match='PROTECTED_ENV'):
        owner.require_execution(path,sha,'initial',**kw,power_check=lambda _:{})


def test_additive_dispatch_and_guard_leave_all_old_bytes_unchanged():
    repo=Path(__file__).resolve().parents[1]
    shell=(repo/'scripts/gx1_capped_run.sh').read_text()
    for label in('STATE','ROUTE','DISPATCH','NESTED'):
        shell,n=re.subn(r'# BEGIN GX1 HORIZON PATH '+label+r' 20261206\n.*?# END GX1 HORIZON PATH '+label+r' 20261206\n','',shell,flags=re.S)
        assert n==1
    shell,n=re.subn(r'^  --setenv=GX1_NATIVE_M5_HORIZON_PATH(?:_ROLE|_PLAN_JSON|_PLAN_SHA256)?=.*\n','',shell,flags=re.M)
    assert n==4
    assert hashlib.sha256(shell.encode()).hexdigest()=='a4e7507671915bee5508e363b97e38df8248a9d7c6492dc53a3071bf23bf0e5b'
    guard=(repo/'gx1/contracts/gx1_capped_execution_v1.py').read_text()
    prefix=guard.split('\n# BEGIN GX1 HORIZON PATH EXACT EXECUTION 20261206\n')[0]
    assert hashlib.sha256(prefix.encode()).hexdigest()=='cbd9f2519f9d4bcf41043090fd29f7e1f56d3573d395e1554da93348c0a95db2'


REVERSE_ID='reverse_whole_TRAIN_batches_v1'


def test_reverse_full_batch_permutation_preserves_ascending_issue_slices():
    order=owner.batch_order(recipe(),reverse=True)
    assert order==list(range(3693,-1,-1))and sorted(order)==list(range(3694))
    first=list(range(order[0]*96,min((order[0]+1)*96,354550)))
    last=list(range(order[-1]*96,min((order[-1]+1)*96,354550)))
    assert first==list(range(354528,354550))and last==list(range(96))
    assert sum(min((b+1)*96,354550)-b*96 for b in order)==354550
    assert owner.batch_order(recipe())==list(range(3694))


def test_reverse_role_limits_change_only_COLD_rows_and_declared_support_order():
    flags=[True]*3694;r=recipe()
    for role in('warm','cold','scientific'):
        old=owner.role_limits(role,r,flags);new=owner.role_limits(role,r,flags,reverse=True)
        expected={**old,'forward_rows':96}if role=='cold'else old
        assert new==expected
    flags[0]=False
    assert owner.role_limits('cold',r,flags,reverse=True)['optimizer_updates']==0
    assert owner.role_limits('cold',r,flags,reverse=True)['all_null_batches']==1
    assert owner.role_limits('warm',r,flags,reverse=True)['optimizer_updates']==1
    flags[-1]=False
    with pytest.raises(ValueError,match='WARM_FIRST_BATCH_SUPPORTED'):owner.role_limits('warm',r,flags,reverse=True)
    with pytest.raises(ValueError):owner.role_limits('initial',r,[True]*3694,reverse=True)


@pytest.mark.parametrize('role',['warm','cold','scientific'])
def test_exact_reverse_schema_order_names_and_update_authority(plan,role):
    p,_=plan;p.update(schema_version=owner.REVERSE_SCHEMA,role=role,name=owner.REVERSE_NAMES[role],
        stage=owner.REVERSE_NAMES[role].lower(),output_root=str(owner.EVIDENCE/owner.REVERSE_NAMES[role]),
        training_order_identity=REVERSE_ID,training_authorized=True,scientific_fit_authorized=role=='scientific',
        execution=owner.execution_profile(role,900 if role!='scientific'else 9000))
    path=owner.EVIDENCE/(p['name']+'_PLAN.json')
    def save():
        raw=json.dumps(p,sort_keys=True).encode();path.write_bytes(raw);return hashlib.sha256(raw).hexdigest()
    digest=save();assert owner.launch_facts(str(path),digest)['role']==role
    for key,value in [('training_order_identity','chronological'),('schema_version',owner.SCHEMA),('name',p['name'][:-3]+'003')]:
        original=p[key];p[key]=value;digest=save()
        with pytest.raises(ValueError):owner.launch_facts(str(path),digest)
        p[key]=original


def test_reverse_variant_uses_unchanged_caps_and_output_inventory():
    flags=[True]*3694;r=recipe()
    for role,total in{'warm':11,'cold':13,'scientific':40}.items():
        p={'role':role,'recipe':r,'output_root':'synthetic','inputs':{k:{'path':k}for k in('feature_archive','target_arrays','restore_checkpoint')}}
        assert owner.physical_io(p)['total_payload_opens']==total
        assert owner.execution_profile(role,owner.ROLE_CEILINGS[role])['memory']=='20G'
