"""Finite whole-TRAIN zero-update evaluation guard and exact additive source proof."""
import hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
from types import ModuleType
import pytest
from gx1.contracts import gx1_capped_execution_v1 as guard
import gx1.audit as audit_package

REPO=Path(__file__).resolve().parents[1]
MODULE='gx1.audit.native_future_state_batch_order_train_evaluation_v1'
PREFIX=guard._FROZEN_TRAIN_READOUT_PREFIX
NAME=guard._FROZEN_TRAIN_READOUT_NAME
SHA='a'*64


def limits():
    return{'model_forwards':1385,'backbone_forwards':1385,'readout_forwards':1385,'scoring_forwards':1385,
        'model_constructions':1,'optimizer_constructions':1,'checkpoint_loads':1,'model_restores':1,
        'optimizer_steps':0,'backward_calls':0,'checkpoint_writes':0,'development_VAL_forward_rows':0,
        'development_VAL_context_rows':0,'CONTROL_VAL_TEST_rows':0,'TEST_rows':0,'GC_rows':0,'M1_rows':0,
        'normalization_fits':0,'prior_fits':0,'logit_archive_writes':1,'logit_archive_readbacks':1,
        'feature_cache_payload_loads':1,'target_archive_loads':1,'truth_fields_decoded':14,'TRAIN_forward_rows':354550}


def fixture(monkeypatch,preflight=False):
    path=str(REPO/'configs/research'/(NAME+'.json'));root='/home/andre2/GX1_RUNS/'+NAME
    plan={'run_id':NAME,'role':'evaluation','input_scope':'native_XAU_technical_only','output_root':root,
        'source_design':guard._FROZEN_TRAIN_READOUT_DESIGN,'execution':guard._native_v3_development_execution('warm'),'limits':limits()}
    bound={'plan':{'path':path,'sha256':SHA},'plan_value':plan,'output_root':root,'preflight':preflight,'role':'evaluation'};events=[]
    owner=ModuleType(MODULE)
    def inspect(*,plan_path,plan_sha256,admitted=False):events.append(('metadata',plan_path,plan_sha256,admitted));return bound
    owner.inspect=inspect
    monkeypatch.setitem(sys.modules,MODULE,owner);monkeypatch.setattr(audit_package,MODULE.rsplit('.',1)[1],owner,raising=False)
    monkeypatch.chdir(REPO);monkeypatch.setattr(sys,'executable',str(REPO/'.venv/bin/python'))
    monkeypatch.setattr(sys,'argv',[str(REPO/'gx1/audit/native_future_state_batch_order_train_evaluation_v1.py'),
        guard._FROZEN_TRAIN_READOUT_PATH_FLAG,path,guard._FROZEN_TRAIN_READOUT_SHA_FLAG,SHA]+(['--preflight']if preflight else[]))
    for key in list(os.environ):
        if key.startswith(('GX1_NATIVE_','GX1_TRAINER_','GX1_POWER_BENCHMARK_')):monkeypatch.delenv(key)
    env={PREFIX:'true',PREFIX+'_PLAN_JSON':path,PREFIX+'_PLAN_SHA256':SHA,'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    fields={'MAX_WALL_SECONDS':1800,'MODEL_MAX_WALL_SECONDS':1770,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,
        'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,
        'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    env.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    for k,v in env.items():monkeypatch.setenv(k,v)
    monkeypatch.setattr(guard,'require_guarded_cuda_trainer_execution',lambda:events.append(('kernel',))or{'kernel_verified':True})
    monkeypatch.setattr(guard,'_native_ta_accuracy_bias_evaluation_power_proof',lambda b:events.append(('power',))or{'target_power_limit_w':200,'exact_power_verified_before_NN':True})
    return bound,events,owner


@pytest.mark.parametrize('preflight',[False,True])
def test_only_evaluation_authority_after_metadata_kernel_and_existing_200W_proof(monkeypatch,preflight):
    b,events,_=fixture(monkeypatch,preflight);p=guard.require_native_ta_frozen_train_readout_execution(plan_sha256=SHA)
    assert events==[('metadata',b['plan']['path'],SHA,not preflight),('kernel',),('power',)]
    assert p['evaluation_authority_granted']is(not preflight)
    assert p['training_authority_granted']is p['optimizer_authority_granted']is p['main_fit_authority_granted']is p['development_VAL_authority_granted']is False
    assert p['model_forwards']==1385 and p['power_proof']['target_power_limit_w']==200


@pytest.mark.parametrize('key,value',[('model_forwards',1386),('optimizer_steps',1),('backward_calls',1),('checkpoint_writes',1),
    ('development_VAL_forward_rows',1),('development_VAL_context_rows',1),('CONTROL_VAL_TEST_rows',34934),
    ('target_archive_loads',2),('truth_fields_decoded',28),('TRAIN_forward_rows',34934),('logit_archive_writes',2),
    ('model_restores',2),('optimizer_steps',False),('TEST_rows',1)])
def test_reject_extra_fit_VAL_checkpoint_or_wrong_population_before_kernel(monkeypatch,key,value):
    b,events,_=fixture(monkeypatch);b['plan_value']['limits'][key]=value
    with pytest.raises(RuntimeError,match='FROZEN_TRAIN_EXACT_ZERO_UPDATE_COUNTS'):
        guard.require_native_ta_frozen_train_readout_execution(plan_sha256=SHA)
    assert('kernel',)not in events and('power',)not in events


@pytest.mark.parametrize('fault',['extra','abbreviated','relative_path','old_module','wrong_hash','role','output','design','scope','resource'])
def test_CLI_identity_and_immutable_source_scope_required(monkeypatch,fault):
    b,events,_=fixture(monkeypatch)
    if fault=='extra':sys.argv.append('--fit')
    elif fault=='abbreviated':sys.argv[1]='--batch-order-train-evaluation-plan'
    elif fault=='relative_path':sys.argv[2]='configs/research/'+NAME+'.json'
    elif fault=='old_module':sys.argv[0]=str(REPO/'gx1/audit/native_future_state_batch_order_campaign_v1.py')
    elif fault=='wrong_hash':sys.argv[4]='b'*64
    elif fault=='role':b['role']='resume'
    elif fault=='output':b['output_root']='/tmp/other'
    elif fault=='design':b['plan_value']['source_design']={'path':'/tmp/other','sha256':SHA}
    elif fault=='scope':b['plan_value']['input_scope']='TEST'
    else:b['plan_value']['execution']['outer_seconds']=12000
    with pytest.raises(RuntimeError,match='FROZEN_TRAIN_'):guard.require_native_ta_frozen_train_readout_execution(plan_sha256=SHA)
    assert('kernel',)not in events


@pytest.mark.parametrize('key,value',[(PREFIX+'_EXTRA','true'),(PREFIX+'_PLAN_JSON','/tmp/other'),
    ('GX1_NATIVE_TA_BATCH_ORDER','true'),('GX1_POWER_BENCHMARK_SCOPE_JSON','/tmp/scope'),
    ('GX1_TRAINER_MAX_WALL_SECONDS','12000'),('GX1_TRAINER_GPU_MAX_POWER_DRAW_W','260')])
def test_existing_resource_or_native_mode_cannot_be_relaxed(monkeypatch,key,value):
    _,events,_=fixture(monkeypatch);monkeypatch.setenv(key,value)
    with pytest.raises(RuntimeError,match='FROZEN_TRAIN_'):guard.require_native_ta_frozen_train_readout_execution(plan_sha256=SHA)
    assert('kernel',)not in events


@pytest.mark.parametrize('fault',['metadata','power'])
def test_consumed_gate_or_unknown_power_has_no_execution_fallback(monkeypatch,fault):
    b,events,owner=fixture(monkeypatch)
    def reject(*a,**k):raise RuntimeError('EXPLICIT_REJECT_'+fault)
    if fault=='metadata':owner.inspect=reject
    else:monkeypatch.setattr(guard,'_native_ta_accuracy_bias_evaluation_power_proof',reject)
    with pytest.raises(RuntimeError,match='EXPLICIT_REJECT_'):guard.require_native_ta_frozen_train_readout_execution(plan_sha256=SHA)
    assert events==([]if fault=='metadata'else[('metadata',b['plan']['path'],SHA,True),('kernel',)])


def test_shell_finite_TRAIN_readout_preflight_path_hash_and_containment(tmp_path):
    repo=tmp_path/'repo';runs=tmp_path/'runs';runs.mkdir();plan=repo/'configs/research'/(NAME+'.json');plan.parent.mkdir(parents=True)
    plan.write_text('{"synthetic":true}\n');sha=hashlib.sha256(plan.read_bytes()).hexdigest()
    state,functions,dispatch,_=[f for _,f in guard._FROZEN_TRAIN_READOUT_SHELL_ADDITIONS]
    functions=functions.replace('/home/andre2/GX1_RUNS',str(runs))
    values={'REPO_ROOT':str(repo),'CANONICAL_TRAINER_PYTHON':str(repo/'.venv/bin/python'),'JOB_CLASS':'trainer','MEM':'20G',
        'SWAP':'512M','ATTENDED_SMOKE':'false','CUDA_PRODUCER_GUARD':'false','POWER_BENCHMARK_SCOPE_JSON':'','POWER_BENCHMARK_SCOPE_SHA256':''}
    script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in values.items())
    script+=state+functions+'validate_target_command(){\n'+dispatch+'return 88\n}\n'
    args=[values['CANONICAL_TRAINER_PYTHON'],'-m',MODULE,guard._FROZEN_TRAIN_READOUT_PATH_FLAG,str(plan),guard._FROZEN_TRAIN_READOUT_SHA_FLAG,sha]
    def run(argv,extra=''):
        body=extra+'\nvalidate_target_command '+' '.join(map(shlex.quote,argv))
        body+='\nprintf "%s,%s,%s,%s,%s\\n" "$NATIVE_TA_FROZEN_TRAIN_READOUT" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_MEMORY_USED_MIB"\n'
        return subprocess.run(['bash','-c',script+body],cwd=repo,text=True,capture_output=True)
    for argv in(args,args+['--preflight']):
        p=run(argv);assert p.returncode==0,p.stderr
        assert p.stdout.strip()=='true,1800,1770,250,12288'
    for argv in(args+['--continue'],['python',*args[1:]],args[:-1]+['f'*64],
        args[:3]+[guard._FROZEN_TRAIN_READOUT_PATH_FLAG+'='+str(plan),guard._FROZEN_TRAIN_READOUT_SHA_FLAG,sha]):assert run(argv).returncode!=0
    for extra in('JOB_CLASS=producer','MEM=12G','CUDA_PRODUCER_GUARD=true'):assert run(args,extra).returncode!=0
    (runs/NAME).mkdir();assert run(args).returncode!=0
    (runs/NAME).rmdir();raw=plan.read_bytes();plan.unlink();outside=tmp_path/'outside.json';outside.write_bytes(raw);plan.symlink_to(outside)
    assert run(args).returncode!=0


def before_hashes():
    d=json.loads(Path(guard._FROZEN_TRAIN_READOUT_DESIGN['path']).read_text())
    return{n:b['sha256']for n,b in d['before_source'].items()if n in('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')}


def test_exact_source_append_preserves_all_predecessor_guard_and_shell_bytes():
    p=guard.native_ta_frozen_train_readout_guard_source_bridge(before_hashes())
    assert p['old_guard_routes_preserved']is p['new_route_frozen_TRAIN_evaluation_only']is True
    assert len(p['owners'])==2 and p['shell_fragments']==4


@pytest.mark.parametrize('mutation',['before_hash','third_owner','old_resource','new_resource'])
def test_source_bridge_rejects_unqualified_before_or_resource_changes(monkeypatch,mutation):
    hashes=before_hashes()
    if mutation=='before_hash':hashes['scripts/gx1_capped_run.sh']='0'*64
    elif mutation=='third_owner':hashes['model.py']='0'*64
    else:
        original=Path.read_text
        def changed(path,*a,**kw):
            v=original(path,*a,**kw)
            if mutation=='old_resource'and path==REPO/'gx1/contracts/gx1_capped_execution_v1.py':v=v.replace('_MAX_MEMORY_BYTES = 20 * 1024**3','_MAX_MEMORY_BYTES = 21 * 1024**3',1)
            if mutation=='new_resource'and path==REPO/'scripts/gx1_capped_run.sh':
                f=guard._FROZEN_TRAIN_READOUT_SHELL_ADDITIONS[1][1];v=v.replace(f,f.replace('TRAINER_GPU_MAX_POWER_DRAW_W=250','TRAINER_GPU_MAX_POWER_DRAW_W=260'),1)
            return v
        monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(RuntimeError,match='FROZEN_TRAIN_'):guard.native_ta_frozen_train_readout_guard_source_bridge(hashes)

