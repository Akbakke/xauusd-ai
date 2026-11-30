"""Exact zero-update evaluation CLI, containment and additive source bridge."""
import hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
from types import ModuleType
import pytest
from gx1.contracts import gx1_capped_execution_v1 as guard
import gx1.audit as audit_package

REPO=Path(__file__).resolve().parents[1]
MODULE='gx1.audit.native_future_state_accuracy_bias_evaluation_v1'
PREFIX=guard._ACCURACY_BIAS_PREFIX
SHA='a'*64
NAME=guard._ACCURACY_BIAS_NAME


def fixture(monkeypatch,preflight=False):
    path=str(REPO/'configs/research'/(NAME+'.json'));root='/home/andre2/GX1_RUNS/'+NAME
    plan={'run_id':NAME,'role':'evaluation','input_scope':'native_XAU_technical_only','output_root':root,
        'source_design':guard._ACCURACY_BIAS_DESIGN,'execution':guard._native_v3_m5_technical_only_full_train_execution(),
        'limits':{'model_forwards':1796,'checkpoint_loads':3,'model_restores':3,'model_constructions':1,
            'optimizer_constructions':1,'optimizer_steps':0,'backward_calls':0}}
    bound={'plan':{'path':path,'sha256':SHA},'plan_value':plan,'output_root':root,'preflight':preflight};events=[]
    owner=ModuleType(MODULE)
    def inspect(*,plan_path,plan_sha256,admitted=False):
        events.append(('metadata',plan_path,plan_sha256,admitted));return bound
    owner.inspect=inspect
    monkeypatch.setitem(sys.modules,MODULE,owner);monkeypatch.setattr(audit_package,MODULE.rsplit('.',1)[1],owner,raising=False)
    monkeypatch.chdir(REPO);monkeypatch.setattr(sys,'executable',str(REPO/'.venv/bin/python'))
    monkeypatch.setattr(sys,'argv',[str(REPO/'gx1/audit/native_future_state_accuracy_bias_evaluation_v1.py'),
        guard._ACCURACY_BIAS_PATH_FLAG,path,guard._ACCURACY_BIAS_SHA_FLAG,SHA]+(['--preflight']if preflight else[]))
    for key in list(os.environ):
        if key.startswith(('GX1_NATIVE_','GX1_TRAINER_','GX1_POWER_BENCHMARK_')):monkeypatch.delenv(key)
    env={PREFIX:'true',PREFIX+'_PLAN_JSON':path,PREFIX+'_PLAN_SHA256':SHA,
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    fields={'MAX_WALL_SECONDS':12000,'MODEL_MAX_WALL_SECONDS':11970,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,
        'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,
        'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    env.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    for k,v in env.items():monkeypatch.setenv(k,v)
    monkeypatch.setattr(guard,'require_guarded_cuda_trainer_execution',lambda:events.append(('kernel',))or{'actual_kernel_cgroup_verified':True})
    monkeypatch.setattr(guard,'_native_ta_accuracy_bias_evaluation_power_proof',lambda b:events.append(('power',))or{'exact_power_verified_before_NN':True})
    return bound,events,owner


@pytest.mark.parametrize('preflight',[False,True])
def test_metadata_then_kernel_never_grants_training_or_optimizer(monkeypatch,preflight):
    b,events,_=fixture(monkeypatch,preflight);proof=guard.require_native_ta_accuracy_bias_evaluation_execution(plan_sha256=SHA)
    assert events==[('metadata',b['plan']['path'],SHA,not preflight),('kernel',),('power',)]
    assert proof['evaluation_authority_granted']is(not preflight)
    assert proof['training_authority_granted']is proof['optimizer_authority_granted']is proof['main_fit_authority_granted']is False
    assert proof['model_forwards']==1796 and proof['optimizer_steps']==proof['backward_calls']==0


@pytest.mark.parametrize('key,value',[(k,v+1)for k,v in(('model_forwards',1796),('checkpoint_loads',3),('model_restores',3),
    ('model_constructions',1),('optimizer_constructions',1),('optimizer_steps',0),('backward_calls',0))]+[('optimizer_steps',False)])
def test_exact_zero_update_budget_tampering_rejected_before_kernel(monkeypatch,key,value):
    b,events,_=fixture(monkeypatch);b['plan_value']['limits'][key]=value
    with pytest.raises(RuntimeError,match='ACCURACY_BIAS_FIXED_ZERO_UPDATE_BUDGET'):
        guard.require_native_ta_accuracy_bias_evaluation_execution(plan_sha256=SHA)
    assert('kernel',)not in events


@pytest.mark.parametrize('bad',['extra','abbreviated','relative_path','wrong_module','wrong_hash','role','identity','output','design','resource'])
def test_wrong_CLI_identity_or_scope_fails_before_kernel(monkeypatch,bad):
    b,events,_=fixture(monkeypatch)
    if bad=='extra':sys.argv.append('--resume')
    elif bad=='abbreviated':sys.argv[1]='--accuracy-bias-plan'
    elif bad=='relative_path':sys.argv[2]='configs/research/'+Path(sys.argv[2]).name
    elif bad=='wrong_module':sys.argv[0]=str(REPO/'gx1/audit/native_future_state_m5_side_mean_campaign_v1.py')
    elif bad=='wrong_hash':sys.argv[4]='b'*64
    elif bad=='role':b['plan_value']['role']='resume'
    elif bad=='identity':b['plan_value']['run_id']=NAME.replace('_001','_002')
    elif bad=='output':b['output_root']='/tmp/unbound'
    elif bad=='design':b['plan_value']['source_design']={'path':'/tmp/other','sha256':SHA}
    else:b['plan_value']['execution']['GPU_draw_stop_W']=251
    with pytest.raises(RuntimeError,match='ACCURACY_BIAS_'):guard.require_native_ta_accuracy_bias_evaluation_execution(plan_sha256=SHA)
    assert('kernel',)not in events


@pytest.mark.parametrize('key,value',[(PREFIX+'_EXTRA','true'),(PREFIX+'_PLAN_JSON','/tmp/other'),
    ('GX1_NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN','true'),('GX1_POWER_BENCHMARK_SCOPE_JSON','/tmp/scope'),
    ('GX1_TRAINER_MAX_WALL_SECONDS','24000'),('GX1_TRAINER_GPU_MAX_POWER_DRAW_W','260'),
    ('GX1_TRAINER_GPU_MAX_CORE_TEMP_C','80'),('GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES','1')])
def test_resource_drift_or_mixed_native_authority_rejected(monkeypatch,key,value):
    _,events,_=fixture(monkeypatch);monkeypatch.setenv(key,value)
    with pytest.raises(RuntimeError,match='ACCURACY_BIAS_'):guard.require_native_ta_accuracy_bias_evaluation_execution(plan_sha256=SHA)
    assert('kernel',)not in events


def test_owner_metadata_refusal_has_no_training_or_guard_fallback(monkeypatch):
    _,events,owner=fixture(monkeypatch)
    def refuse(**kwargs):raise RuntimeError('CLOSED_OR_CONSUMED_EVALUATION_GATE')
    owner.inspect=refuse
    with pytest.raises(RuntimeError,match='CLOSED_OR_CONSUMED_EVALUATION_GATE'):
        guard.require_native_ta_accuracy_bias_evaluation_execution(plan_sha256=SHA)
    assert events==[]


def test_exact_shell_route_only_and_existing_hardware_limits(tmp_path):
    repo=tmp_path/'repo';runs=tmp_path/'runs';runs.mkdir();plan=repo/'configs/research'/(NAME+'.json');plan.parent.mkdir(parents=True)
    plan.write_text('{"synthetic":true}\n');sha=hashlib.sha256(plan.read_bytes()).hexdigest()
    state,functions,dispatch,_=[f for _,f in guard._ACCURACY_BIAS_SHELL_ADDITIONS]
    functions=functions.replace('/home/andre2/GX1_RUNS',str(runs))
    values={'REPO_ROOT':str(repo),'CANONICAL_TRAINER_PYTHON':str(repo/'.venv/bin/python'),'JOB_CLASS':'trainer',
        'MEM':'20G','SWAP':'512M','ATTENDED_SMOKE':'false','CUDA_PRODUCER_GUARD':'false',
        'POWER_BENCHMARK_SCOPE_JSON':'','POWER_BENCHMARK_SCOPE_SHA256':''}
    script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in values.items())
    script+=state+functions+'validate_target_command(){\n'+dispatch+'return 88\n}\n'
    args=[values['CANONICAL_TRAINER_PYTHON'],'-m',MODULE,guard._ACCURACY_BIAS_PATH_FLAG,str(plan),guard._ACCURACY_BIAS_SHA_FLAG,sha]
    def run(argv,extra=''):
        body=extra+'\nvalidate_target_command '+' '.join(map(shlex.quote,argv))
        body+='\nprintf "%s,%s,%s,%s,%s,%s,%s\\n" "$NATIVE_TA_ACCURACY_BIAS_EVALUATION" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_MEMORY_USED_MIB" "$TRAINER_GPU_MAX_CORE_TEMP_C" "$TRAINER_GPU_MAX_MEMORY_TEMP_C"\n'
        return subprocess.run(['bash','-c',script+body],cwd=repo,text=True,capture_output=True)
    for argv in(args,args+['--preflight']):
        result=run(argv);assert result.returncode==0,result.stderr
        assert result.stdout.strip()=='true,12000,11970,250,12288,75,80'
    for argv in(args+['--continue'],['python',*args[1:]],args[:-1]+['f'*64],
        args[:3]+[guard._ACCURACY_BIAS_PATH_FLAG+'='+str(plan),guard._ACCURACY_BIAS_SHA_FLAG,sha]):assert run(argv).returncode!=0
    for extra in('JOB_CLASS=producer','MEM=12G','CUDA_PRODUCER_GUARD=true','POWER_BENCHMARK_SCOPE_JSON=/tmp/scope'):
        assert run(args,extra).returncode!=0
    (runs/NAME).mkdir();assert run(args).returncode!=0
    (runs/NAME).rmdir();original=plan.read_bytes();plan.unlink();outside=tmp_path/'outside.json';outside.write_bytes(original);plan.symlink_to(outside)
    assert run(args).returncode!=0


def before_hashes():
    d=json.loads(Path(guard._ACCURACY_BIAS_DESIGN['path']).read_text())
    return{name:b['sha256']for name,b in d['before_source'].items()}


def test_actual_additive_bridge_restores_all_Q5_guard_and_shell_bytes():
    proof=guard.native_ta_accuracy_bias_evaluation_guard_source_bridge(before_hashes())
    assert proof['old_guard_routes_preserved']is proof['new_route_evaluation_only']is True
    assert len(proof['owners'])==2 and proof['shell_fragments']==4


@pytest.mark.parametrize('mutation',['before_hash','extra_owner','old_resource','new_resource'])
def test_source_bridge_rejects_unqualified_source_or_resource_drift(monkeypatch,mutation):
    hashes=before_hashes()
    if mutation=='before_hash':hashes['gx1/contracts/gx1_capped_execution_v1.py']='0'*64
    elif mutation=='extra_owner':hashes['other.py']='0'*64
    else:
        original=Path.read_text
        def changed(path,*args,**kwargs):
            value=original(path,*args,**kwargs)
            if mutation=='old_resource'and path==REPO/'gx1/contracts/gx1_capped_execution_v1.py':
                value=value.replace('_MAX_MEMORY_BYTES = 20 * 1024**3','_MAX_MEMORY_BYTES = 21 * 1024**3',1)
            if mutation=='new_resource'and path==REPO/'scripts/gx1_capped_run.sh':
                fragment=guard._ACCURACY_BIAS_SHELL_ADDITIONS[1][1]
                value=value.replace(fragment,fragment.replace('TRAINER_GPU_MAX_POWER_DRAW_W=250','TRAINER_GPU_MAX_POWER_DRAW_W=260'),1)
            return value
        monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(RuntimeError,match='ACCURACY_BIAS_'):guard.native_ta_accuracy_bias_evaluation_guard_source_bridge(hashes)



@pytest.fixture
def power_fixture(monkeypatch):
    uuid='GPU-8c6ac5f1-4254-6cec-9780-44b019cafd29'
    gpu={'uuid':uuid,'index':0};bound={'plan_value':{'metadata':{'runtime':{'gpu':gpu}}},'live_runtime':{'gpu':dict(gpu)}}
    values={'QUERY_PATH':str(REPO/'scripts/gx1_host_telemetry_bridge_query.sh'),'URL':'http://signed-host/gx1/v1/telemetry/',
        'CERT_PATH':'/trusted/cert.pem','CERT_SHA256':'b'*64,'GPU_UUID':uuid,'TIMEOUT_SECONDS':'2'}
    for k,v in values.items():monkeypatch.setenv('GX1_TRAINER_HOST_TELEMETRY_'+k,v)
    calls=[];outputs={'signed':'35,40,22,200,1024,45,40,64000000000,50000000000,10000000000,64000000000,0,0,0',
        'nvml':uuid+', 200'}
    def query(argv,**kwargs):
        calls.append((argv,kwargs))
        key='nvml'if argv[0]=='nvidia-smi'else'signed'
        value=outputs[key]
        if isinstance(value,BaseException):raise value
        return value
    monkeypatch.setattr(subprocess,'check_output',query)
    return bound,outputs,calls,values


def test_fresh_signed_and_NVML_queries_bind_exact200W_and_sameGPU(power_fixture):
    bound,_,calls,values=power_fixture;proof=guard._native_ta_accuracy_bias_evaluation_power_proof(bound)
    assert proof['target_power_limit_w']==200 and proof['exact_power_verified_before_NN']is True
    assert len(calls)==2 and calls[0][0][0]==values['QUERY_PATH']and calls[0][0][-2:]==['2','--host-resources']
    assert calls[1][0][1]=='--id='+values['GPU_UUID']
    assert all(kwargs=={'text':True,'timeout':7}for _,kwargs in calls)


@pytest.mark.parametrize('fault',['signed_not200','signed_nan','signed_fields','NVML_not200','NVML_wrongGPU','NVML_nan',
    'timeout_changed','GPU_changed','helper_failure','NVML_failure'])
def test_power_proof_never_accepts_cap_ceiling_or_unknown_sensor(power_fixture,monkeypatch,fault):
    bound,outputs,_,values=power_fixture
    if fault=='signed_not200':outputs['signed']=outputs['signed'].replace(',200,',',250,')
    elif fault=='signed_nan':outputs['signed']=outputs['signed'].replace(',200,',',nan,')
    elif fault=='signed_fields':outputs['signed']='35,40,22,200,1024'
    elif fault=='NVML_not200':outputs['nvml']=values['GPU_UUID']+', 250'
    elif fault=='NVML_wrongGPU':outputs['nvml']='GPU-00000000-0000-0000-0000-000000000000, 200'
    elif fault=='NVML_nan':outputs['nvml']=values['GPU_UUID']+', nan'
    elif fault=='timeout_changed':monkeypatch.setenv('GX1_TRAINER_HOST_TELEMETRY_TIMEOUT_SECONDS','5')
    elif fault=='GPU_changed':bound['live_runtime']['gpu']['uuid']='GPU-00000000-0000-0000-0000-000000000000'
    elif fault=='helper_failure':outputs['signed']=subprocess.TimeoutExpired('signed-query',2)
    else:outputs['nvml']=subprocess.CalledProcessError(1,'nvidia-smi')
    with pytest.raises((RuntimeError,subprocess.TimeoutExpired,subprocess.CalledProcessError)):
        guard._native_ta_accuracy_bias_evaluation_power_proof(bound)
