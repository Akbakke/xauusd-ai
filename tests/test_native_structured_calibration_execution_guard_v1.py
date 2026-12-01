"""Finite CPU postfit containment; signed-host watchdog reuse and default parity."""
import hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
from types import ModuleType
import pytest
import gx1.audit as audit_package
from gx1.contracts import gx1_capped_execution_v1 as guard
from tests.test_gx1_capped_run_contract import (
    _guard_env,_fake_nvidia_smi,_host_telemetry,_sequenced_nvidia_smi,TRAINER_GUARD,
)

REPO=Path(__file__).resolve().parents[1]
MODULE='gx1.audit.native_frozen_logit_calibration_experiment_v1'
PREFIX=guard._STRUCTURED_CALIBRATION_PREFIX
NAME=guard._STRUCTURED_CALIBRATION_NAME
SHA='a'*64


def limits():
    return {'calibration_fits':0,'neural_forwards':0,'model_constructions':0,'optimizer_constructions':0,
        'optimizer_steps':0,'backward_calls':0,'PT_checkpoint_loads':0,'TRAIN_rows':354550,
        'development_VAL_rows':34934,'TEST_rows':0,'GC_rows':0,'M1_rows':0,'input_logit_archives':4,'fitted_parameters':0}


def fixture(monkeypatch,preflight=False):
    path=str(REPO/'configs/research'/(NAME+'.json'));root='/home/andre2/GX1_RUNS/'+NAME
    method={'synthetic_method':'finite35'}
    plan={'run_id':NAME,'role':'evaluation','input_scope':'frozen_logits_no_fit_probability_pool_full_TRAIN_then_VAL',
        'output_root':root,'source_design':dict(guard._STRUCTURED_CALIBRATION_DESIGN),'method':method,
        'execution':guard._native_ta_structured_calibration_execution(),'limits':limits()}
    bound={'plan':{'path':path,'sha256':SHA},'plan_value':plan,'output_root':root,'preflight':preflight,'role':'evaluation'};events=[]
    owner=ModuleType(MODULE);owner.DESIGN=dict(guard._STRUCTURED_CALIBRATION_DESIGN);owner.METHOD=dict(method)
    def inspect(*,plan_path,plan_sha256,admitted=False):
        events.append(('metadata',plan_path,plan_sha256,admitted));return bound
    owner.inspect=inspect
    monkeypatch.setitem(sys.modules,MODULE,owner);monkeypatch.setattr(audit_package,MODULE.rsplit('.',1)[1],owner,raising=False)
    monkeypatch.chdir(REPO);monkeypatch.setattr(sys,'executable',str(REPO/'.venv/bin/python'))
    monkeypatch.setattr(sys,'argv',[str(REPO/'gx1/audit/native_frozen_logit_calibration_experiment_v1.py'),
        '--calibration-plan-json',path,'--calibration-plan-sha256',SHA]+(['--preflight']if preflight else[]))
    for key in list(os.environ):
        if key.startswith(('GX1_NATIVE_','GX1_TRAINER_','GX1_POWER_BENCHMARK_')):monkeypatch.delenv(key)
    env={PREFIX:'true',PREFIX+'_PLAN_JSON':path,PREFIX+'_PLAN_SHA256':SHA,'GX1_CAPPED_CLASS':'producer',
        'GX1_CUDA_PRODUCER_GUARD':'false','GX1_CAPPED_MEMORY_BYTES':str(4*1024**3),
        'GX1_CAPPED_SWAP_BYTES':str(512*1024**2),'GX1_CAPPED_TASKS_MAX':'64',
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':'',
        'GX1_TRAINER_DEVICE':'cpu','GX1_TRAINER_EXECUTION_MODE':'canonical'}
    fields={'MAX_WALL_SECONDS':300,'MODEL_MAX_WALL_SECONDS':270,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,
        'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,
        'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    env.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','ARROW_NUM_THREADS','POLARS_MAX_THREADS'):env[k]='1'
    for k,v in env.items():monkeypatch.setenv(k,v)
    proof={'memory_max':4*1024**3,'memory_high':4*1024**3,'swap':512*1024**2,'pids':64}
    def kernel(**kw):
        events.append(('kernel',kw['max_memory_bytes'],kw['max_pids']));return proof
    monkeypatch.setattr(guard,'_require_capped_cgroup_limits',kernel)
    monkeypatch.setattr(guard,'require_capped_lock_ancestry',lambda:events.append(('FD9',))or{'verified':True})
    monkeypatch.setattr(os,'sched_getaffinity',lambda pid:set(range(8)))
    return bound,events,owner,proof


@pytest.mark.parametrize('preflight',[False,True])
def test_exact_CPU_evaluation_authority_after_metadata_kernel_and_normal_FD9(monkeypatch,preflight):
    b,events,_,_=fixture(monkeypatch,preflight)
    p=guard.require_native_ta_structured_calibration_execution(plan_sha256=SHA)
    assert events==[('metadata',b['plan']['path'],SHA,not preflight),('kernel',4*1024**3,64),('FD9',)]
    assert p['calibration_fit_authority_granted']is p['training_authority_granted']is False
    assert p['evaluation_authority_granted']is(not preflight)
    assert p['neural_training_authority_granted']is p['optimizer_authority_granted']is p['main_fit_authority_granted']is False
    assert p['cpu_affinity']==list(range(8))and p['numerical_threads']==1


@pytest.mark.parametrize('key,value',[('neural_forwards',1),('model_constructions',1),('optimizer_steps',1),('backward_calls',1),
    ('PT_checkpoint_loads',1),('TRAIN_rows',34934),('development_VAL_rows',1),('TEST_rows',1),('input_logit_archives',3),('fitted_parameters',36),('calibration_fits',True)])
def test_extra_NN_fit_TEST_or_wrong_population_rejected_before_kernel(monkeypatch,key,value):
    b,events,_,_=fixture(monkeypatch);b['plan_value']['limits'][key]=value
    with pytest.raises(RuntimeError,match='CALIBRATION_EXACT_FINITE_COUNTS'):guard.require_native_ta_structured_calibration_execution(plan_sha256=SHA)
    assert len(events)==1


@pytest.mark.parametrize('fault',['extra','relative','module','SHA','role','output','design','method','scope','resources'])
def test_exact_CLI_role_design_method_and_resources(monkeypatch,fault):
    b,events,_,_=fixture(monkeypatch)
    if fault=='extra':sys.argv.append('--fit')
    elif fault=='relative':sys.argv[2]='configs/research/'+NAME+'.json'
    elif fault=='module':sys.argv[0]=str(REPO/'gx1/audit/native_future_state_batch_order_train_evaluation_v1.py')
    elif fault=='SHA':sys.argv[4]='b'*64
    elif fault=='role':b['role']='calibration'
    elif fault=='output':b['output_root']='/tmp/wrong'
    elif fault=='design':b['plan_value']['source_design']={'path':'/tmp/wrong','sha256':SHA}
    elif fault=='method':b['plan_value']['method']={'other':1}
    elif fault=='scope':b['plan_value']['input_scope']='TEST'
    else:b['plan_value']['execution']['memory']='12G'
    with pytest.raises(RuntimeError,match='CALIBRATION_'):guard.require_native_ta_structured_calibration_execution(plan_sha256=SHA)
    assert not any(e[0]in('kernel','FD9')for e in events)


@pytest.mark.parametrize('key,value',[(PREFIX+'_UNKNOWN','true'),(PREFIX+'_PLAN_JSON','/tmp/wrong'),('GX1_NATIVE_TA_BATCH_ORDER','true'),
    ('GX1_POWER_BENCHMARK_SCOPE_JSON','/tmp/scope'),('GX1_CAPPED_MEMORY_BYTES',str(12*1024**3)),('GX1_CUDA_PRODUCER_GUARD','true'),
    ('OMP_NUM_THREADS','8'),('GX1_TRAINER_DEVICE','cuda'),('GX1_TRAINER_MAX_WALL_SECONDS','12000'),('GX1_TRAINER_CPU_MAX_TEMP_C','81')])
def test_execution_environment_cannot_expand_or_mix_other_routes(monkeypatch,key,value):
    _,events,_,_=fixture(monkeypatch);monkeypatch.setenv(key,value)
    with pytest.raises(RuntimeError,match='CALIBRATION_'):guard.require_native_ta_structured_calibration_execution(plan_sha256=SHA)
    assert len(events)==1


@pytest.mark.parametrize('fault',['affinity','memory_high','pids','FD9','metadata'])
def test_actual_kernel_lock_and_one_use_metadata_fail_closed(monkeypatch,fault):
    _,events,owner,proof=fixture(monkeypatch)
    def reject(*a,**k):raise RuntimeError('EXPLICIT_REJECT_'+fault)
    if fault=='affinity':monkeypatch.setattr(os,'sched_getaffinity',lambda pid:set(range(9)))
    elif fault=='memory_high':proof['memory_high']=4*1024**3-1
    elif fault=='pids':proof['pids']=65
    elif fault=='FD9':monkeypatch.setattr(guard,'require_capped_lock_ancestry',reject)
    else:owner.inspect=reject
    with pytest.raises(RuntimeError):guard.require_native_ta_structured_calibration_execution(plan_sha256=SHA)


def test_actual_three_owner_reverse_projection_and_changed_predecessor_rejected():
    capture=guard._native_v3_development_read(guard._STRUCTURED_CALIBRATION_CAPTURE['path'],guard._STRUCTURED_CALIBRATION_CAPTURE['sha256'])
    before={k:v['sha256']for k,v in capture['before_source'].items()}
    p=guard.native_ta_structured_calibration_source_bridge(before)
    assert p['old_routes_preserved']is p['CPU_fit_uses_existing_signed_host_monitor']is True
    assert len(p['owners'])==3 and p['wrapper_conditions']==3 and p['wrapper_CPU_producer_exception']==1
    before['scripts/gx1_guarded_trainer_exec.sh']='0'*64
    with pytest.raises(RuntimeError,match='CALIBRATION_AUTHENTIC_BEFORE'):guard.native_ta_structured_calibration_source_bridge(before)


def test_source_projection_rejects_an_unrelated_wrapper_edit(monkeypatch):
    original=Path.read_text
    def changed(path,*a,**k):
        text=original(path,*a,**k)
        return text.replace('GX1_TRAINER_CPU_MAX_TEMP_C','GX1_TRAINER_CPU_MAX_TEMP_C_UNQUALIFIED',1)if path==TRAINER_GUARD else text
    capture=guard._native_v3_development_read(guard._STRUCTURED_CALIBRATION_CAPTURE['path'],guard._STRUCTURED_CALIBRATION_CAPTURE['sha256'])
    monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(RuntimeError,match='CALIBRATION_PREDECESSOR_THREE_OWNERS_BYTE_EXACT'):
        guard.native_ta_structured_calibration_source_bridge({k:v['sha256']for k,v in capture['before_source'].items()})


def test_shell_exact_CPU_producer_route_with_original_host_bounds(tmp_path):
    repo=tmp_path/'repo';runs=tmp_path/'runs';runs.mkdir();plan=repo/'configs/research'/(NAME+'.json');plan.parent.mkdir(parents=True)
    plan.write_text('{"synthetic":true}\n');sha=hashlib.sha256(plan.read_bytes()).hexdigest()
    state,functions,dispatch,_=[f for _,f in guard._STRUCTURED_CALIBRATION_SHELL_INSERTIONS]
    functions=functions.replace('/home/andre2/GX1_RUNS',str(runs))
    values={'REPO_ROOT':str(repo),'CANONICAL_TRAINER_PYTHON':str(repo/'.venv/bin/python'),'JOB_CLASS':'producer','MEM':'4G','SWAP':'512M',
        'ATTENDED_SMOKE':'false','CUDA_PRODUCER_GUARD':'false','POWER_BENCHMARK_SCOPE_JSON':'','POWER_BENCHMARK_SCOPE_SHA256':''}
    script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in values.items())+state+functions+'validate_target_command(){\n'+dispatch+'return 88\n}\n'
    args=[values['CANONICAL_TRAINER_PYTHON'],'-m',MODULE,'--calibration-plan-json',str(plan),'--calibration-plan-sha256',sha]
    def run(argv,extra=''):
        return subprocess.run(['bash','-c',script+extra+'\nvalidate_target_command '+' '.join(map(shlex.quote,argv))+
            '\nprintf "%s,%s,%s,%s,%s,%s,%s\\n" "$NATIVE_TA_STRUCTURED_CALIBRATION" "$TRAINER_DEVICE" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_CPU_MAX_TEMP_C" "$TRAINER_CPU_MAX_PACKAGE_POWER_W" "$TRAINER_GPU_MAX_POWER_DRAW_W"\n'],
            cwd=repo,text=True,capture_output=True)
    for argv in(args,args+['--preflight']):
        p=run(argv);assert p.returncode==0,p.stderr
        assert p.stdout.strip()=='true,cpu,300,270,80,125,250'
    for argv in(args+['--continue'],['python',*args[1:]],args[:-1]+['f'*64]):assert run(argv).returncode!=0
    for extra in('JOB_CLASS=trainer','MEM=12G','SWAP=1G','CUDA_PRODUCER_GUARD=true'):assert run(args,extra).returncode!=0
    (runs/NAME).mkdir();assert run(args).returncode!=0
    (runs/NAME).rmdir();raw=plan.read_bytes();plan.unlink();outside=tmp_path/'outside.json';outside.write_bytes(raw);plan.symlink_to(outside)
    assert run(args).returncode!=0


def cpu_monitor_env(query,**kwargs):
    env=_guard_env(device='cpu',nvidia_smi_path=query,**kwargs)
    env.update({'GX1_CAPPED_CLASS':'producer',PREFIX:'true','GX1_CUDA_PRODUCER_GUARD':'false',
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':'',
        'GX1_TRAINER_GPU_MAX_CORE_TEMP_C':'75','GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C':'80'})
    return env


def test_real_CPU_producer_wrapper_checks_signed_telemetry_before_inert_child(tmp_path):
    query=_fake_nvidia_smi(tmp_path,_host_telemetry());marker=tmp_path/'child'
    log=tmp_path/'guard.log';log.write_text('');env=cpu_monitor_env(query);env['GX1_TRAINER_GUARD_LOG_PATH']=str(log)
    p=subprocess.run(['bash',str(TRAINER_GUARD),'/usr/bin/touch',str(marker)],cwd=REPO,env=env,text=True,capture_output=True,timeout=15)
    assert p.returncode==0,p.stderr
    actual=log.read_text()
    assert marker.exists()and'event=exit child_status=0'in actual
    assert int(actual.rsplit('telemetry_samples=',1)[1].split()[0])>=1


@pytest.mark.parametrize('override,reason',[({'cpu_temp':81},'cpu_temperature'),({'cpu_power':126},'cpu_package_power'),
    ({'physical_available':8*1024**3-1},'host_physical_memory'),({'commit_used':56*1024**3+1},'host_commit_headroom'),
    ({'cbs_pending':'true'},'host_cbs_reboot_pending'),({'wu_pending':'true'},'host_wu_reboot_required'),
    ({'maintenance_active':'true'},'host_maintenance_active')])
def test_CPU_opt_in_keeps_all_existing_host_preflight_stops(tmp_path,override,reason):
    query=_fake_nvidia_smi(tmp_path,_host_telemetry(**override));marker=tmp_path/'child'
    p=subprocess.run(['bash',str(TRAINER_GUARD),'/usr/bin/touch',str(marker)],cwd=REPO,env=cpu_monitor_env(query),text=True,capture_output=True,timeout=15)
    assert p.returncode==75 and reason in p.stderr and not marker.exists(),p.stderr


def test_CPU_monitor_missing_telemetry_is_not_a_fallback(tmp_path):
    marker=tmp_path/'child';env=cpu_monitor_env(Path('/bin/false'))
    p=subprocess.run(['bash',str(TRAINER_GUARD),'/usr/bin/touch',str(marker)],cwd=REPO,env=env,text=True,capture_output=True,timeout=15)
    assert p.returncode==75 and'telemetry unavailable during preflight'in p.stderr and not marker.exists()


def test_CPU_monitor_kills_running_child_on_signed_host_breach(tmp_path):
    query=_sequenced_nvidia_smi(tmp_path,later_output=_host_telemetry(cpu_temp=81))
    p=subprocess.run(['bash',str(TRAINER_GUARD),'/bin/sleep','60'],cwd=REPO,env=cpu_monitor_env(query,max_wall_seconds=30),text=True,capture_output=True,timeout=45)
    assert p.returncode==75 and'reason=cpu_temperature'in p.stderr,p.stderr
    assert(tmp_path/'telemetry-call-count').read_text()=='2'


def test_default_CPU_producer_still_rejected_without_protected_opt_in(tmp_path):
    env=cpu_monitor_env(Path('/bin/false'));env[PREFIX]='false';marker=tmp_path/'child'
    p=subprocess.run(['bash',str(TRAINER_GUARD),'/usr/bin/touch',str(marker)],cwd=REPO,env=env,text=True,capture_output=True,timeout=15)
    assert p.returncode==75 and'producer cgroup is reserved'in p.stderr and not marker.exists()
