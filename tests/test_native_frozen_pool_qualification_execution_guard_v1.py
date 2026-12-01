"""Two finite evaluation-only routes; strict identity, existing bounds and CPU monitor."""
import copy,hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
from types import ModuleType
import pytest
import gx1.audit as audit_package
from gx1.contracts import gx1_capped_execution_v1 as guard
from tests.test_gx1_capped_run_contract import _guard_env,_fake_nvidia_smi,_host_telemetry,_sequenced_nvidia_smi,TRAINER_GUARD

REPO=Path(__file__).resolve().parents[1]
MODULE='gx1.audit.native_frozen_pool_qualification_v1'
PREFIX=guard._FROZEN_POOL_QUALIFICATION_PREFIX
CPU_FLAG=guard._FROZEN_POOL_QUALIFICATION_CPU_FLAG
SHA='a'*64
REAL_GPU_ENV=guard.require_guarded_cuda_trainer_execution


def finite_limits(kind):
    cpu=kind=='cpu_review'
    return {'optimizer_steps':0,'backward_calls':0,'checkpoint_writes':0,'calibration_fits':0,'normalization_fits':0,
        'prior_fits':0,'TEST_rows':0,'GC_rows':0,'M1_rows':0,'model_constructions':0 if cpu else 2,
        'optimizer_constructions':0 if cpu else 2,'checkpoint_loads':0 if cpu else 2,'model_restores':0 if cpu else 2,
        'neural_forwards':0 if cpu else 20,'backbone_forwards':0 if cpu else 20,'readout_forwards':0 if cpu else 20,
        'feature_cache_payload_loads':0 if cpu else 1,'target_archive_loads':2,'truth_fields_decoded':28,'logit_archive_loads':4,
        'CPU_review_calls':2 if cpu else 0,'OOF_count_calls':1 if cpu else 0,
        'TRAIN_forward_rows':0 if cpu else 1004,'development_VAL_forward_rows':0 if cpu else 760,'packet_gathers':0 if cpu else 10}


def fixture(monkeypatch,kind='cpu_review',preflight=False):
    name=guard._FROZEN_POOL_QUALIFICATION_NAMES[kind];path=str(REPO/'configs/research'/(name+'.json'));root='/home/andre2/GX1_RUNS/'+name
    design={'path':'/home/andre2/GX1_RUNS/GX1_FOUR_IMPROVEMENTS_PREPARATION_20261201_001/SOURCE_DESIGN.json','sha256':'d'*64}
    plan={'run_id':name,'kind':kind,'role':'evaluation','output_root':root,'source_design':design,
        'execution':guard._native_frozen_pool_qualification_execution(kind),'limits':finite_limits(kind)}
    bound={'plan':{'path':path,'sha256':SHA},'plan_value':plan,'output_root':root,'preflight':preflight,'role':'evaluation'};events=[]
    owner=ModuleType(MODULE);owner.DESIGN=copy.deepcopy(design);owner.execution=guard._native_frozen_pool_qualification_execution;owner.limits=finite_limits
    def inspect(*,plan_path,plan_sha256,admitted=False):
        events.append(('metadata',plan_path,plan_sha256,admitted));return bound
    owner.inspect=inspect;monkeypatch.setitem(sys.modules,MODULE,owner);monkeypatch.setattr(audit_package,MODULE.rsplit('.',1)[1],owner,raising=False)
    monkeypatch.chdir(REPO);monkeypatch.setattr(sys,'executable',str(REPO/'.venv/bin/python'))
    monkeypatch.setattr(sys,'argv',[str(REPO/'gx1/audit/native_frozen_pool_qualification_v1.py'),
        '--pool-qualification-plan-json',path,'--pool-qualification-plan-sha256',SHA]+(['--preflight']if preflight else[]))
    for k in list(os.environ):
        if k.startswith(('GX1_NATIVE_','GX1_TRAINER_','GX1_POWER_BENCHMARK_')):monkeypatch.delenv(k)
    cpu=kind=='cpu_review';env={PREFIX:'true',PREFIX+'_KIND':kind,PREFIX+'_PLAN_JSON':path,PREFIX+'_PLAN_SHA256':SHA,
        CPU_FLAG:str(cpu).lower(),'GX1_NATIVE_TA_STRUCTURED_CALIBRATION':'false','GX1_CAPPED_CLASS':'producer'if cpu else'trainer',
        'GX1_CUDA_PRODUCER_GUARD':'false','GX1_CAPPED_MEMORY_BYTES':str((4 if cpu else 20)*1024**3),
        'GX1_CAPPED_SWAP_BYTES':str(512*1024**2),'GX1_CAPPED_TASKS_MAX':'64'if cpu else'128',
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':'',
        'GX1_TRAINER_DEVICE':'cpu'if cpu else'cuda','GX1_TRAINER_EXECUTION_MODE':'canonical'}
    fields={'MAX_WALL_SECONDS':300 if cpu else 900,'MODEL_MAX_WALL_SECONDS':270 if cpu else 870,
        'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,
        'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,
        'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    env.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    for k in('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):env[k]='1'if cpu else'8'
    env.update({'ARROW_NUM_THREADS':'1','POLARS_MAX_THREADS':'1'})
    for k,v in env.items():monkeypatch.setenv(k,v)
    proof={'memory_max':(4 if cpu else 20)*1024**3,'memory_high':(4 if cpu else 20)*1024**3,'swap':512*1024**2,'pids':64 if cpu else 128}
    def kernel(**kw):events.append(('kernel',kw['max_memory_bytes'],kw['max_pids']));return proof
    monkeypatch.setattr(guard,'_require_capped_cgroup_limits',kernel)
    monkeypatch.setattr(guard,'require_capped_lock_ancestry',lambda:events.append(('FD9',))or{'verified':True})
    monkeypatch.setattr(os,'sched_getaffinity',lambda pid:set(range(8 if cpu else 19)))
    monkeypatch.setattr(guard,'require_guarded_cuda_trainer_execution',lambda:events.append(('existing_GPU_guard',))or{'verified':True})
    actual_read=guard._native_v3_development_read
    def read(path,digest=None):
        if path==design['path']:return {'GPU_power_target_W':200}
        return actual_read(path,digest)
    monkeypatch.setattr(guard,'_native_v3_development_read',read)
    monkeypatch.setattr(guard,'_native_ta_accuracy_bias_evaluation_power_proof',lambda b:events.append(('fresh_signed_and_NVML_200W',))or{'target_power_limit_w':200,'exact_power_verified_before_NN':True})
    return bound,events,owner,proof


@pytest.mark.parametrize('kind',['cpu_review','native_parity'])
@pytest.mark.parametrize('preflight',[False,True])
def test_only_evaluation_authority_after_exact_metadata_and_existing_capacity_proof(monkeypatch,kind,preflight):
    b,events,_,_=fixture(monkeypatch,kind,preflight);p=guard.require_native_frozen_pool_qualification_execution(plan_sha256=SHA)
    assert events[0]==('metadata',b['plan']['path'],SHA,not preflight)
    assert p['evaluation_authority_granted']is(not preflight)and p['kind']==kind
    assert p['training_authority_granted']is p['optimizer_authority_granted']is p['main_fit_authority_granted']is p['calibration_fit_authority_granted']is False
    assert os.environ['GX1_NATIVE_TA_STRUCTURED_CALIBRATION']=='false'
    if kind=='cpu_review':
        assert events[1:]==[('kernel',4*1024**3,64),('FD9',)]and p['power_proof']is None
    else:assert events[1:]==[('existing_GPU_guard',),('fresh_signed_and_NVML_200W',)]


@pytest.mark.parametrize('kind',['cpu_review','native_parity'])
@pytest.mark.parametrize('key,value',[('optimizer_steps',1),('backward_calls',1),('calibration_fits',1),('TEST_rows',1),
    ('checkpoint_writes',1),('logit_archive_loads',5),('neural_forwards',21),('optimizer_steps',False),('optimizer_steps',0.0)])
def test_extra_fit_TEST_or_wrong_typed_operation_counts_reject_before_kernel(monkeypatch,kind,key,value):
    b,events,_,_=fixture(monkeypatch,kind);b['plan_value']['limits'][key]=value
    with pytest.raises(RuntimeError,match='POOL_QUAL_'):guard.require_native_frozen_pool_qualification_execution(plan_sha256=SHA)
    assert len(events)==1


@pytest.mark.parametrize('fault',['extra','relative','other_name','module','SHA','role','kind','output','design','resource'])
def test_CLI_plan_identity_and_exact_role_resource_binding(monkeypatch,fault):
    b,events,_,_=fixture(monkeypatch)
    if fault=='extra':sys.argv.append('--continue')
    elif fault=='relative':sys.argv[2]='configs/research/'+Path(sys.argv[2]).name
    elif fault=='other_name':sys.argv[2]=str(REPO/'configs/research/NATIVE_TA_FIXED_POOL_20261201_001.json')
    elif fault=='module':sys.argv[0]=str(REPO/'gx1/audit/native_frozen_logit_calibration_experiment_v1.py')
    elif fault=='SHA':sys.argv[4]='b'*64
    elif fault=='role':b['role']='training'
    elif fault=='kind':b['plan_value']['kind']='native_parity'
    elif fault=='output':b['output_root']='/tmp/other'
    elif fault=='design':b['plan_value']['source_design']={'path':'/tmp/other','sha256':SHA}
    else:b['plan_value']['execution']['outer_seconds']=900
    with pytest.raises(RuntimeError,match='POOL_QUAL_'):guard.require_native_frozen_pool_qualification_execution(plan_sha256=SHA)
    assert not any(e[0]in('kernel','FD9','existing_GPU_guard','fresh_signed_and_NVML_200W')for e in events)


@pytest.mark.parametrize('key,value',[(PREFIX+'_UNKNOWN','true'),(PREFIX+'_KIND','native_parity'),(CPU_FLAG,'false'),
    ('GX1_NATIVE_TA_STRUCTURED_CALIBRATION','true'),('GX1_NATIVE_TA_BATCH_ORDER','true'),('GX1_CUDA_PRODUCER_GUARD','true'),
    ('GX1_CAPPED_MEMORY_BYTES',str(12*1024**3)),('OMP_NUM_THREADS','8'),('GX1_TRAINER_MAX_WALL_SECONDS','12000'),
    ('GX1_TRAINER_CPU_MAX_TEMP_C','81'),('GX1_POWER_BENCHMARK_SCOPE_JSON','/tmp/scope')])
def test_CPU_env_cannot_borrow_old_authority_or_relax_existing_bounds(monkeypatch,key,value):
    _,events,_,_=fixture(monkeypatch);monkeypatch.setenv(key,value)
    with pytest.raises(RuntimeError,match='POOL_QUAL_'):guard.require_native_frozen_pool_qualification_execution(plan_sha256=SHA)
    assert len(events)==1


@pytest.mark.parametrize('fault',['affinity','kernel','FD9','metadata'])
def test_CPU_actual_affinity_kernel_lock_and_metadata_remain_required(monkeypatch,fault):
    _,_,owner,proof=fixture(monkeypatch)
    def reject(*a,**k):raise RuntimeError('EXPLICIT_REJECT_'+fault)
    if fault=='affinity':monkeypatch.setattr(os,'sched_getaffinity',lambda pid:set(range(9)))
    elif fault=='kernel':proof['pids']=65
    elif fault=='FD9':monkeypatch.setattr(guard,'require_capped_lock_ancestry',reject)
    else:owner.inspect=reject
    with pytest.raises(RuntimeError):guard.require_native_frozen_pool_qualification_execution(plan_sha256=SHA)


@pytest.mark.parametrize('fault',[None,'threads','affinity','power'])
def test_native_delegates_to_real_existing_GPU_guard_and_fresh_200W_proof(monkeypatch,fault):
    _,events,_,_=fixture(monkeypatch,'native_parity');monkeypatch.setattr(guard,'require_guarded_cuda_trainer_execution',REAL_GPU_ENV)
    if fault=='threads':monkeypatch.setenv('OMP_NUM_THREADS','1')
    elif fault=='affinity':monkeypatch.setattr(os,'sched_getaffinity',lambda pid:set(range(8)))
    elif fault=='power':
        def reject(b):raise RuntimeError('POWER_UNAVAILABLE')
        monkeypatch.setattr(guard,'_native_ta_accuracy_bias_evaluation_power_proof',reject)
    if fault is None:
        p=guard.require_native_frozen_pool_qualification_execution(plan_sha256=SHA)
        assert p['power_proof']['target_power_limit_w']==200
        assert events[1:]==[('kernel',20*1024**3,128),('FD9',),('fresh_signed_and_NVML_200W',)]
    else:
        with pytest.raises(RuntimeError):guard.require_native_frozen_pool_qualification_execution(plan_sha256=SHA)


def test_actual_source_bridge_preserves_all_three_previous_owners_and_rejects_wrong_before():
    c=guard._native_v3_development_read(guard._FROZEN_POOL_QUALIFICATION_BEFORE['path'],guard._FROZEN_POOL_QUALIFICATION_BEFORE['sha256'])
    expected={k:v['sha256']for k,v in c['before_source'].items()};p=guard.native_frozen_pool_qualification_source_bridge(expected)
    assert p['old_routes_preserved']is p['CPU_monitor_authority_is_new_owner_only']is True
    assert len(p['owners'])==3 and p['wrapper_monitor_conditions']==3 and p['shell_insertions']==4
    expected['scripts/gx1_capped_run.sh']='0'*64
    with pytest.raises(RuntimeError,match='POOL_QUAL_AUTHENTIC_BEFORE'):guard.native_frozen_pool_qualification_source_bridge(expected)


def test_actual_source_bridge_rejects_unrelated_guarded_wrapper_change(monkeypatch):
    actual=Path.read_text
    def changed(p,*a,**k):
        raw=actual(p,*a,**k)
        return raw.replace('GX1_TRAINER_CPU_MAX_TEMP_C','UNQUALIFIED_CPU_LIMIT',1)if p==TRAINER_GUARD else raw
    c=guard._native_v3_development_read(guard._FROZEN_POOL_QUALIFICATION_BEFORE['path'],guard._FROZEN_POOL_QUALIFICATION_BEFORE['sha256'])
    monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(RuntimeError,match='POOL_QUAL_THREE_PREDECESSOR_OWNERS_BYTE_EXACT'):
        guard.native_frozen_pool_qualification_source_bridge({k:v['sha256']for k,v in c['before_source'].items()})


@pytest.mark.parametrize('kind',['cpu_review','native_parity'])
def test_shell_exact_two_routes_containment_preflight_and_fresh_ROOT(tmp_path,kind):
    repo=tmp_path/'repo';runs=tmp_path/'runs';runs.mkdir();name=guard._FROZEN_POOL_QUALIFICATION_NAMES[kind]
    plan=repo/'configs/research'/(name+'.json');plan.parent.mkdir(parents=True);plan.write_text('{"synthetic":true}\n');sha=hashlib.sha256(plan.read_bytes()).hexdigest()
    state,functions,dispatch,_=[f for _,f in guard._FROZEN_POOL_QUALIFICATION_SHELL_INSERTIONS];functions=functions.replace('/home/andre2/GX1_RUNS',str(runs))
    cpu=kind=='cpu_review';values={'REPO_ROOT':str(repo),'CANONICAL_TRAINER_PYTHON':str(repo/'.venv/bin/python'),'JOB_CLASS':'producer'if cpu else'trainer',
        'MEM':'4G'if cpu else'20G','SWAP':'512M','ATTENDED_SMOKE':'false','CUDA_PRODUCER_GUARD':'false','POWER_BENCHMARK_SCOPE_JSON':'','POWER_BENCHMARK_SCOPE_SHA256':''}
    script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in values.items())+state+functions+'validate_target_command(){\n'+dispatch+'return 88\n}\n'
    args=[values['CANONICAL_TRAINER_PYTHON'],'-m',MODULE,'--pool-qualification-plan-json',str(plan),'--pool-qualification-plan-sha256',sha]
    def run(argv,extra=''):
        body=extra+'\nvalidate_target_command '+' '.join(map(shlex.quote,argv))+'\nprintf "%s,%s,%s,%s,%s,%s\\n" "$NATIVE_FROZEN_POOL_QUALIFICATION_KIND" "$NATIVE_FROZEN_POOL_CPU_REVIEW" "$TRAINER_DEVICE" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W"\n'
        return subprocess.run(['bash','-c',script+body],cwd=repo,text=True,capture_output=True)
    for argv in(args,args+['--preflight']):
        p=run(argv);assert p.returncode==0,p.stderr
        assert p.stdout.strip()==('cpu_review,true,cpu,300,270,250'if cpu else'native_parity,false,cuda,900,870,250')
    for argv in(args+['--continue'],['python',*args[1:]],args[:-1]+['f'*64]):assert run(argv).returncode!=0
    for extra in('MEM=12G','SWAP=1G','CUDA_PRODUCER_GUARD=true','JOB_CLASS='+('trainer'if cpu else'producer')):assert run(args,extra).returncode!=0
    (runs/name).mkdir();assert run(args).returncode!=0
    (runs/name).rmdir();raw=plan.read_bytes();plan.unlink();outside=tmp_path/'outside.json';outside.write_bytes(raw);plan.symlink_to(outside);assert run(args).returncode!=0


def cpu_review_env(query):
    env=_guard_env(device='cpu',nvidia_smi_path=query,max_wall_seconds=30)
    env.update({'GX1_CAPPED_CLASS':'producer',CPU_FLAG:'true','GX1_NATIVE_TA_STRUCTURED_CALIBRATION':'false',
        'GX1_CUDA_PRODUCER_GUARD':'false','GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':'',
        'GX1_TRAINER_GPU_MAX_CORE_TEMP_C':'75','GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C':'80'})
    return env


def test_real_new_CPU_monitor_uses_guard_log_and_keeps_old_authority_false(tmp_path):
    query=_fake_nvidia_smi(tmp_path,_host_telemetry());env=cpu_review_env(query);log=tmp_path/'guard.log';log.write_text('');env['GX1_TRAINER_GUARD_LOG_PATH']=str(log)
    marker=tmp_path/'child';p=subprocess.run(['bash',str(TRAINER_GUARD),'/usr/bin/touch',str(marker)],cwd=REPO,env=env,text=True,capture_output=True,timeout=15)
    assert p.returncode==0 and marker.exists(),p.stderr
    actual=log.read_text();assert'event=exit child_status=0'in actual and int(actual.rsplit('telemetry_samples=',1)[1].split()[0])>0
    assert env['GX1_NATIVE_TA_STRUCTURED_CALIBRATION']=='false'


@pytest.mark.parametrize('override,reason',[({'cpu_temp':81},'cpu_temperature'),({'cpu_power':126},'cpu_package_power'),
    ({'physical_available':8*1024**3-1},'host_physical_memory'),({'maintenance_active':'true'},'host_maintenance_active')])
def test_new_CPU_monitor_preserves_host_stops_before_child(tmp_path,override,reason):
    query=_fake_nvidia_smi(tmp_path,_host_telemetry(**override));marker=tmp_path/'child'
    p=subprocess.run(['bash',str(TRAINER_GUARD),'/usr/bin/touch',str(marker)],cwd=REPO,env=cpu_review_env(query),text=True,capture_output=True,timeout=15)
    assert p.returncode==75 and reason in p.stderr and not marker.exists(),p.stderr


def test_new_CPU_monitor_stops_on_unavailable_signed_telemetry(tmp_path):
    marker=tmp_path/'child';p=subprocess.run(['bash',str(TRAINER_GUARD),'/usr/bin/touch',str(marker)],cwd=REPO,env=cpu_review_env(Path('/bin/false')),text=True,capture_output=True,timeout=15)
    assert p.returncode==75 and'telemetry unavailable during preflight'in p.stderr and not marker.exists()


def test_new_CPU_monitor_stops_running_child_on_host_breach(tmp_path):
    query=_sequenced_nvidia_smi(tmp_path,later_output=_host_telemetry(cpu_temp=81))
    p=subprocess.run(['bash',str(TRAINER_GUARD),'/bin/sleep','60'],cwd=REPO,env=cpu_review_env(query),text=True,capture_output=True,timeout=45)
    assert p.returncode==75 and'reason=cpu_temperature'in p.stderr,p.stderr
    assert(tmp_path/'telemetry-call-count').read_text()=='2'
