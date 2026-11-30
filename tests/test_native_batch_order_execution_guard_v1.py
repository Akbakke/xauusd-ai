"""Exact two-pass opt-in route; canonical budgets and predecessor byte identity."""
import copy,hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
from types import ModuleType
import pytest
from gx1.contracts import gx1_capped_execution_v1 as guard
import gx1.audit as audit_package

REPO=Path(__file__).resolve().parents[1]
MODULE='gx1.audit.native_future_state_batch_order_campaign_v1'
PREFIX=guard._BATCH_ORDER_PREFIX
SHA='a'*64
TOKENS={'epoch':'EPOCH','resume':'RESUME','qualification_reference':'QUAL_REFERENCE',
    'qualification_interrupted':'QUAL_INTERRUPTED','qualification_cold':'QUAL_COLD'}


def name(role):return'NATIVE_TA_BATCH_ORDER_'+TOKENS[role]+'_20261130_'+('002'if role.startswith('qualification_')else'001')


def counters(plan):
    role=plan['role'];start=plan['starting_cursor'];end=plan['ending_cursor'];updates=end-start
    scoring=(1 if role=='qualification_reference'else 0)if role.startswith('qualification_')else(274 if role=='epoch'else 137)
    return{'model_constructions':1,'optimizer_constructions':1,'optimizer_steps':updates,'backward_calls':updates,
        'model_forwards':updates+scoring,'backbone_forwards':updates+scoring,'readout_forwards':updates+scoring,
        'scoring_forwards':scoring,'checkpoint_loads':int(role not in('epoch','qualification_reference')),
        'model_restores':int(role not in('epoch','qualification_reference')),
        'TEST_rows':0,'GC_rows':0,'M1_rows':0,'normalization_fits':0,'prior_fits':0}


def fixture(monkeypatch,role='epoch',preflight=False):
    path=str(REPO/'configs/research'/(name(role)+'.json'));root='/home/andre2/GX1_RUNS/'+name(role)
    start,end,phase={'epoch':(0,3694,'BASELINE_VAL_PENDING'),'resume':(256,3694,'TRAIN'),
        'qualification_reference':(0,2,'BASELINE_VAL_PENDING'),'qualification_interrupted':(0,1,'TRAIN'),
        'qualification_cold':(1,2,'TRAIN')}[role]
    campaign={'campaign_id':guard._BATCH_ORDER_EXPERIMENT,'max_epochs':30,'batches_per_epoch':3694,'TRAIN_rows':354550,
        'TEST_read_allowed':False,'early_stopping':{'metric':'development_VAL_M5_certified_side_mean_BCE','mode':'min',
            'patience':3,'min_delta':0.0001},'development_VAL':{'start_inclusive':'2026-01-01','end_exclusive':'2026-07-01',
            'rows':34934,'manifest':{'path':'/trusted/DEVELOPMENT_VAL_MANIFEST.json','sha256':'b'*64}}}
    plan={'run_id':name(role),'role':role,'input_scope':'native_XAU_technical_only','output_root':root,
        'source_design':guard._BATCH_ORDER_DESIGN,'execution':guard._native_ta_batch_order_execution(role),
        'authorized_passes':2,'authorized_optimizer_updates':7388,'campaign':campaign,
        'starting_cursor':start,'ending_cursor':end,'resume_phase':phase,'qualification_only':role.startswith('qualification_')}
    plan['limits']=counters(plan)
    bound={'plan':{'path':path,'sha256':SHA},'plan_value':plan,'output_root':root,'preflight':preflight,'role':role};events=[]
    owner=ModuleType(MODULE)
    def inspect(*,plan_path,plan_sha256,admitted=False):events.append(('metadata',plan_path,plan_sha256,admitted));return bound
    owner.inspect=inspect
    monkeypatch.setitem(sys.modules,MODULE,owner);monkeypatch.setattr(audit_package,MODULE.rsplit('.',1)[1],owner,raising=False)
    monkeypatch.chdir(REPO);monkeypatch.setattr(sys,'executable',str(REPO/'.venv/bin/python'))
    monkeypatch.setattr(sys,'argv',[str(REPO/'gx1/audit/native_future_state_batch_order_campaign_v1.py'),
        guard._BATCH_ORDER_PATH_FLAG,path,guard._BATCH_ORDER_SHA_FLAG,SHA]+(['--preflight']if preflight else[]))
    for key in list(os.environ):
        if key.startswith(('GX1_NATIVE_','GX1_TRAINER_','GX1_POWER_BENCHMARK_')):monkeypatch.delenv(key)
    env={PREFIX:'true',PREFIX+'_PLAN_JSON':path,PREFIX+'_PLAN_SHA256':SHA,PREFIX+'_ROLE':role,
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    qualified=role.startswith('qualification_')
    fields={'MAX_WALL_SECONDS':1800 if qualified else 12000,'MODEL_MAX_WALL_SECONDS':1770 if qualified else 11970,
        'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,
        'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,
        'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,
        'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    env.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    for k,v in env.items():monkeypatch.setenv(k,v)
    monkeypatch.setattr(guard,'require_guarded_cuda_trainer_execution',lambda:events.append(('kernel',))or{'actual_kernel_cgroup_verified':True})
    monkeypatch.setattr(guard,'_native_ta_accuracy_bias_evaluation_power_proof',lambda b:events.append(('power',))or{'target_power_limit_w':200,'exact_power_verified_before_NN':True})
    return bound,events,owner


@pytest.mark.parametrize('role',list(TOKENS))
@pytest.mark.parametrize('preflight',[False,True])
def test_exact_role_delegates_metadata_then_kernel_and_existing_power_proof(monkeypatch,role,preflight):
    b,events,_=fixture(monkeypatch,role,preflight);proof=guard.require_native_ta_batch_order_execution(plan_sha256=SHA)
    assert events==[('metadata',b['plan']['path'],SHA,not preflight),('kernel',),('power',)]
    assert proof['training_authority_granted']is(not preflight)and proof['optimizer_authority_granted']is(not preflight)
    assert proof['main_fit_authority_granted']is(not preflight and role in('epoch','resume'))
    assert proof['development_VAL_authority_granted']is(not preflight and role in('epoch','resume'))
    assert proof['ending_cursor']<=7388 and proof['power_proof']['target_power_limit_w']==200


@pytest.mark.parametrize('phase,start,end',[('TRAIN',7000,7388),('EPOCH_COMPLETE',3694,7388),('VAL_PENDING',3694,3694),('VAL_PENDING',7388,7388)])
def test_resume_only_remaining_second_pass_or_exact_pending_validation(monkeypatch,phase,start,end):
    b,_,_=fixture(monkeypatch,'resume');p=b['plan_value'];p.update(starting_cursor=start,ending_cursor=end,resume_phase=phase);p['limits']=counters(p)
    proof=guard.require_native_ta_batch_order_execution(plan_sha256=SHA)
    assert proof['optimizer_updates']==end-start and proof['optimizer_authority_granted']is(end>start)


@pytest.mark.parametrize('role,phase,start,end',[
    ('epoch','TRAIN',0,3694),('epoch','BASELINE_VAL_PENDING',0,7388),('epoch','BASELINE_VAL_PENDING',3694,7388),
    ('resume','EPOCH_COMPLETE',7388,11082),('resume','TRAIN',7388,11082),('resume','TRAIN',7000,7400),
    ('resume','TRAIN',7000,7387),('resume','TRAIN',3694,3694),('resume','EARLY_STOP',7388,7388),
    ('resume','MAX_EPOCHS',7388,7388),('resume','VAL_PENDING',0,0),('resume','VAL_PENDING',3693,3693),
    ('qualification_reference','BASELINE_VAL_PENDING',0,3),('qualification_interrupted','TRAIN',0,2),
    ('qualification_cold','TRAIN',0,1),('qualification_cold','TRAIN',1,1),('qualification_cold','BASELINE_VAL_PENDING',1,2)])
def test_third_pass_or_invalid_phase_or_qual_prefix_fails_closed(monkeypatch,role,phase,start,end):
    b,events,_=fixture(monkeypatch,role);p=b['plan_value'];p.update(starting_cursor=start,ending_cursor=end,resume_phase=phase);p['limits']=counters(p)
    with pytest.raises(RuntimeError,match='BATCH_ORDER_'):guard.require_native_ta_batch_order_execution(plan_sha256=SHA)
    assert('kernel',)not in events and('power',)not in events


@pytest.mark.parametrize('dotted,value',[('authorized_passes',3),('authorized_optimizer_updates',11082),
    ('authorized_passes',True),('campaign.max_epochs',2),('campaign.campaign_id','old001'),
    ('campaign.TEST_read_allowed',True),('campaign.development_VAL.end_exclusive','2026-08-01'),
    ('campaign.development_VAL.manifest.sha256','wrong'),('campaign.early_stopping.patience',2),
    ('limits.model_forwards',3969),('limits.optimizer_steps',3693),('limits.backward_calls',False),
    ('limits.normalization_fits',1),('limits.checkpoint_loads',1),('qualification_only',True)])
def test_budget_scope_and_existing_numerical_contract_not_overridable(monkeypatch,dotted,value):
    b,events,_=fixture(monkeypatch);p=b['plan_value'];parts=dotted.split('.');target=p
    for part in parts[:-1]:target=target[part]
    target[parts[-1]]=value
    with pytest.raises(RuntimeError,match='BATCH_ORDER_'):guard.require_native_ta_batch_order_execution(plan_sha256=SHA)
    assert('kernel',)not in events


@pytest.mark.parametrize('bad',['extra','abbreviated','relative_path','wrong_module','wrong_hash','role','wrong_qual_counter'])
def test_exact_CLI_and_role_binding_required(monkeypatch,bad):
    b,events,_=fixture(monkeypatch)
    if bad=='extra':sys.argv.append('--third-pass')
    elif bad=='abbreviated':sys.argv[1]='--batch-order-plan'
    elif bad=='relative_path':sys.argv[2]='configs/research/'+Path(sys.argv[2]).name
    elif bad=='wrong_module':sys.argv[0]=str(REPO/'gx1/audit/native_future_state_m5_side_mean_campaign_v1.py')
    elif bad=='wrong_hash':sys.argv[4]='b'*64
    elif bad=='role':b['role']='resume'
    else:sys.argv[2]=str(REPO/'configs/research/NATIVE_TA_BATCH_ORDER_QUAL_COLD_20261130_001.json')
    with pytest.raises(RuntimeError,match='BATCH_ORDER_'):guard.require_native_ta_batch_order_execution(plan_sha256=SHA)
    assert('kernel',)not in events


@pytest.mark.parametrize('key,value',[(PREFIX+'_EXTRA','true'),(PREFIX+'_ROLE','resume'),
    ('GX1_NATIVE_TA_ACCURACY_BIAS_EVALUATION','true'),('GX1_POWER_BENCHMARK_SCOPE_JSON','/tmp/scope'),
    ('GX1_TRAINER_MAX_WALL_SECONDS','24000'),('GX1_TRAINER_GPU_MAX_POWER_DRAW_W','260')])
def test_resource_or_mixed_native_mode_rejected_before_kernel(monkeypatch,key,value):
    _,events,_=fixture(monkeypatch);monkeypatch.setenv(key,value)
    with pytest.raises(RuntimeError,match='BATCH_ORDER_'):guard.require_native_ta_batch_order_execution(plan_sha256=SHA)
    assert('kernel',)not in events


@pytest.mark.parametrize('fault',['metadata','power'])
def test_consumed_metadata_and_power_failures_have_no_fallback(monkeypatch,fault):
    bound,events,owner=fixture(monkeypatch)
    def refuse(*args,**kwargs):raise RuntimeError('CLOSED_OR_CONSUMED'if fault=='metadata'else'SIGNED_POWER_UNKNOWN')
    if fault=='metadata':owner.inspect=refuse
    else:monkeypatch.setattr(guard,'_native_ta_accuracy_bias_evaluation_power_proof',refuse)
    with pytest.raises(RuntimeError,match='CLOSED_OR_CONSUMED|SIGNED_POWER_UNKNOWN'):guard.require_native_ta_batch_order_execution(plan_sha256=SHA)
    assert events==([]if fault=='metadata'else[('metadata',bound['plan']['path'],SHA,True),('kernel',)])


@pytest.mark.parametrize('role',list(TOKENS))
def test_shell_exact_role_preflight_canonical_path_and_resource_limits(tmp_path,role):
    repo=tmp_path/'repo';runs=tmp_path/'runs';runs.mkdir();plan=repo/'configs/research'/(name(role)+'.json');plan.parent.mkdir(parents=True)
    plan.write_text('{"synthetic":true}\n');sha=hashlib.sha256(plan.read_bytes()).hexdigest()
    state,functions,dispatch,_=[f for _,f in guard._BATCH_ORDER_SHELL_ADDITIONS]
    functions=functions.replace('/home/andre2/GX1_RUNS',str(runs))
    values={'REPO_ROOT':str(repo),'CANONICAL_TRAINER_PYTHON':str(repo/'.venv/bin/python'),'JOB_CLASS':'trainer','MEM':'20G',
        'SWAP':'512M','ATTENDED_SMOKE':'false','CUDA_PRODUCER_GUARD':'false','POWER_BENCHMARK_SCOPE_JSON':'','POWER_BENCHMARK_SCOPE_SHA256':''}
    script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in values.items())
    script+=state+functions+'validate_target_command(){\n'+dispatch+'return 88\n}\n'
    args=[values['CANONICAL_TRAINER_PYTHON'],'-m',MODULE,guard._BATCH_ORDER_PATH_FLAG,str(plan),guard._BATCH_ORDER_SHA_FLAG,sha]
    def run(argv,extra=''):
        body=extra+'\nvalidate_target_command '+' '.join(map(shlex.quote,argv))
        body+='\nprintf "%s,%s,%s,%s,%s\\n" "$NATIVE_TA_BATCH_ORDER_ROLE" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_CORE_TEMP_C"\n'
        return subprocess.run(['bash','-c',script+body],cwd=repo,text=True,capture_output=True)
    for argv in(args,args+['--preflight']):
        result=run(argv);assert result.returncode==0,result.stderr
        seconds='1800,1770'if role.startswith('qualification_')else'12000,11970'
        assert result.stdout.strip()==role+','+seconds+',250,75'
    for argv in(args+['--continue'],['python',*args[1:]],args[:-1]+['f'*64],
        args[:3]+[guard._BATCH_ORDER_PATH_FLAG+'='+str(plan),guard._BATCH_ORDER_SHA_FLAG,sha]):assert run(argv).returncode!=0
    for extra in('JOB_CLASS=producer','MEM=12G','CUDA_PRODUCER_GUARD=true'):assert run(args,extra).returncode!=0
    (runs/name(role)).mkdir();assert run(args).returncode!=0


def before_hashes():
    d=json.loads(Path(guard._BATCH_ORDER_DESIGN['path']).read_text())
    return{n:b['sha256']for n,b in d['before_source'].items()if n in('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')}


def test_actual_append_and_four_fragments_preserve_complete_previous_owners():
    p=guard.native_ta_batch_order_guard_source_bridge(before_hashes())
    assert p['old_guard_routes_preserved']is p['new_route_requires_exact_two_pass_admission']is True
    assert len(p['owners'])==2 and p['shell_fragments']==4


@pytest.mark.parametrize('mutation',['before_hash','third_owner','old_resource','new_resource'])
def test_source_bridge_rejects_extra_changes_or_wrong_before(monkeypatch,mutation):
    hashes=before_hashes()
    if mutation=='before_hash':hashes['scripts/gx1_capped_run.sh']='0'*64
    elif mutation=='third_owner':hashes['model.py']='0'*64
    else:
        original=Path.read_text
        def changed(path,*args,**kwargs):
            value=original(path,*args,**kwargs)
            if mutation=='old_resource'and path==REPO/'gx1/contracts/gx1_capped_execution_v1.py':
                value=value.replace('_MAX_MEMORY_BYTES = 20 * 1024**3','_MAX_MEMORY_BYTES = 21 * 1024**3',1)
            if mutation=='new_resource'and path==REPO/'scripts/gx1_capped_run.sh':
                fragment=guard._BATCH_ORDER_SHELL_ADDITIONS[1][1]
                value=value.replace(fragment,fragment.replace('TRAINER_GPU_MAX_POWER_DRAW_W=250','TRAINER_GPU_MAX_POWER_DRAW_W=260'),1)
            return value
        monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(RuntimeError,match='BATCH_ORDER_'):guard.native_ta_batch_order_guard_source_bridge(hashes)

