"""Exact new CUDA probe boundaries; no model, data, GPU or hardware execution."""
import copy
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import ModuleType
import pytest
import gx1.audit as audit_package
from gx1.contracts import gx1_capped_execution_v1 as g

REPO=Path(__file__).resolve().parents[1]
MODULE='gx1.audit.native_m5_full_direction_study_v1'
NAME='NATIVE_FULL_DIRECTION_CUDA_PROBE_20261203_001'
SHA='a'*64
PREFIX=g._FULL_DIRECTION_CUDA_PROBE_PREFIX


def guarded_fixture(monkeypatch,preflight=False):
    path=g._FULL_DIRECTION_CUDA_PROBE_ROOT/(NAME+'_PLAN.json')
    p={'kind':'cuda_probe','name':NAME,'stage':NAME.lower(),'output_root':str(g._FULL_DIRECTION_CUDA_PROBE_ROOT/NAME),
        'execution':g.full_direction_cuda_probe_execution(),'max_invocations':1,'training_authorized':False,
        'M1_used':False,'GC_used':False,'TEST_read_allowed':False,
        'Entry_Exit_broker_orders_spending_promotion_authority':False,
        'limits':{'model_constructions':1,'NN_forwards':2,'provider_packet_gathers':2,'forward_rows':97,
            'optimizer_constructions':0,'optimizer_updates':0,'backward_calls':0,'normalization_fits':0,
            'raw_feature_materializations':0,'SCORE_rows':0,'TEST_rows':0}}
    bound={'plan':{'path':str(path),'sha256':SHA},'plan_value':p,'preflight':preflight,'output_root':p['output_root'],
        'live_runtime':{'synthetic_metadata_only':True},'policy':{'path':'/tmp/synthetic.json','sha256':'b'*64},'guard':{}}
    events=[];owner=ModuleType(MODULE)
    def inspect(path,sha256,*,admitted):
        events.append(('metadata',str(path),sha256,admitted));return bound
    owner.inspect_cuda=inspect
    monkeypatch.setitem(sys.modules,MODULE,owner)
    monkeypatch.setattr(audit_package,MODULE.rsplit('.',1)[1],owner,raising=False)
    monkeypatch.chdir(REPO);monkeypatch.setattr(sys,'executable',str(REPO/'.venv/bin/python'))
    monkeypatch.setattr(sys,'argv',[str(REPO/'gx1/audit/native_m5_full_direction_study_v1.py'),
        '--plan-json',str(path),'--plan-sha256',SHA]+(['--preflight']if preflight else[]))
    for k in list(os.environ):
        if k.startswith(('GX1_NATIVE_','GX1_TRAINER_','GX1_POWER_BENCHMARK_')):monkeypatch.delenv(k)
    env={PREFIX:'true',PREFIX+'_PLAN_JSON':str(path),PREFIX+'_PLAN_SHA256':SHA,
        'GX1_CAPPED_CLASS':'trainer','GX1_CUDA_PRODUCER_GUARD':'false','GX1_TRAINER_DEVICE':'cuda',
        'GX1_TRAINER_EXECUTION_MODE':'canonical','GX1_CAPPED_MEMORY_BYTES':str(20*1024**3),
        'GX1_CAPPED_SWAP_BYTES':str(512*1024**2),'GX1_CAPPED_TASKS_MAX':'128',
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    fields={'MAX_WALL_SECONDS':900,'MODEL_MAX_WALL_SECONDS':870,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,
        'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,
        'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,
        'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,
        'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    env.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    for k,v in env.items():monkeypatch.setenv(k,v)
    def gpu():events.append(('unchanged_cgroup_lock_owner',));return {'kernel_and_lock':'verified_by_mock'}
    def power(value):assert value is bound;events.append(('unchanged_signed_NVML_200W_owner',));return {'target_power_limit_w':200}
    monkeypatch.setattr(g,'require_guarded_cuda_trainer_execution',gpu)
    monkeypatch.setattr(g,'_native_ta_accuracy_bias_evaluation_power_proof',power)
    return p,bound,events,owner


@pytest.mark.parametrize('preflight',[False,True])
def test_exact_probe_metadata_precedes_existing_resources_power_and_grants_no_training(monkeypatch,preflight):
    p,bound,events,_=guarded_fixture(monkeypatch,preflight)
    result=g.require_full_direction_cuda_probe_execution(plan_sha256=SHA)
    assert events==[('metadata',bound['plan']['path'],SHA,not preflight),
        ('unchanged_cgroup_lock_owner',),('unchanged_signed_NVML_200W_owner',)]
    assert result['bound_metadata']is bound
    assert result['forward_limit']==2 and result['forward_row_limit']==97
    assert result['evaluation_authority_granted']is (not preflight)
    assert all(result[k]is False for k in ('training_authority_granted','optimizer_authority_granted',
        'scientific_fit_authority_granted','main_fit_authority_granted'))
    assert g.full_direction_cuda_probe_execution()==g._native_ta_oof_execution('warm','F1')


@pytest.mark.parametrize('change',['wrong_path','old_CPU','old_OOF','zero_sequence','wrong_flag','extra_arg',
    'bad_sha','wrong_python','wrong_module','wrong_kind','training','bool_invocations','three_forwards','optimizer',
    'backward','SCORE','TEST','checkpoint','wrong_output','resource_change'])
def test_invalid_cli_or_plan_stops_before_resource_and_power_owners(monkeypatch,change):
    p,bound,events,_=guarded_fixture(monkeypatch)
    if change=='wrong_path':sys.argv[2]=str(REPO/'configs/research'/(NAME+'_PLAN.json'))
    elif change=='old_CPU':sys.argv[2]=sys.argv[2].replace('CUDA_PROBE','PROBE')
    elif change=='old_OOF':sys.argv[2]=str(REPO/'configs/research/NATIVE_TA_OOF_F1_INITIAL_20261201_001.json')
    elif change=='zero_sequence':sys.argv[2]=sys.argv[2].replace('_001_PLAN','_000_PLAN')
    elif change=='wrong_flag':sys.argv[1]='--oof-plan-json'
    elif change=='extra_arg':sys.argv.append('--device=cuda')
    elif change=='bad_sha':sys.argv[4]='z'*64
    elif change=='wrong_python':monkeypatch.setattr(sys,'executable','/usr/bin/python3')
    elif change=='wrong_module':sys.argv[0]=str(REPO/'gx1/audit/native_future_state_oof_campaign_v1.py')
    elif change=='wrong_kind':p['kind']='probe'
    elif change=='training':p['training_authorized']=True
    elif change=='bool_invocations':p['max_invocations']=True
    elif change=='three_forwards':p['limits']['NN_forwards']=3
    elif change=='optimizer':p['limits']['optimizer_constructions']=1
    elif change=='backward':p['limits']['backward_calls']=1
    elif change=='SCORE':p['limits']['SCORE_rows']=1
    elif change=='TEST':p['limits']['TEST_rows']=1
    elif change=='checkpoint':p['limits']['checkpoint_loads']=1
    elif change=='wrong_output':bound['output_root']+='_other'
    else:p['execution']['memory']='24G'
    with pytest.raises((RuntimeError,ValueError)):g.require_full_direction_cuda_probe_execution(plan_sha256=SHA)
    assert all(v[0]=='metadata'for v in events)


@pytest.mark.parametrize('key,value',[(PREFIX,'false'),(PREFIX+'_EXTRA','1'),('GX1_NATIVE_TA_OOF_CAMPAIGN','true'),
    ('GX1_NATIVE_OOF_CPU_DATA','true'),('GX1_CAPPED_CLASS','producer'),('GX1_CUDA_PRODUCER_GUARD','true'),
    ('GX1_TRAINER_DEVICE','cpu'),('GX1_TRAINER_MAX_WALL_SECONDS','1800'),
    ('GX1_TRAINER_GPU_MAX_CORE_TEMP_C','85'),('GX1_TRAINER_GPU_MAX_POWER_DRAW_W','310'),
    ('GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB','24576'),('GX1_TRAINER_CPU_MAX_TEMP_C','90'),
    ('GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES','0'),('GX1_POWER_BENCHMARK_SCOPE_JSON','/tmp/other')])
def test_environment_cannot_mix_routes_or_relax_any_limits(monkeypatch,key,value):
    _,_,events,_=guarded_fixture(monkeypatch);monkeypatch.setenv(key,value)
    with pytest.raises(RuntimeError):g.require_full_direction_cuda_probe_execution(plan_sha256=SHA)
    assert len(events)==1 and events[0][0]=='metadata'


def test_failed_metadata_or_power_stays_closed(monkeypatch):
    _,_,events,owner=guarded_fixture(monkeypatch)
    def fail(*args,**kwargs):raise RuntimeError('synthetic failure')
    monkeypatch.setattr(owner,'inspect_cuda',fail)
    with pytest.raises(RuntimeError):g.require_full_direction_cuda_probe_execution(plan_sha256=SHA)
    assert events==[]
    _,_,events,_=guarded_fixture(monkeypatch)
    monkeypatch.setattr(g,'_native_ta_accuracy_bias_evaluation_power_proof',fail)
    with pytest.raises(RuntimeError):g.require_full_direction_cuda_probe_execution(plan_sha256=SHA)
    assert events[-1]==('unchanged_cgroup_lock_owner',)


def test_reversible_bridge_retains_old_three_files_and_signed_telemetry_wrapper():
    names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh')
    before={n:hashlib.sha256(subprocess.check_output(['git','show',g._FULL_DIRECTION_CUDA_PROBE_BEFORE+':'+n],cwd=REPO)).hexdigest()for n in names}
    proof=g.full_direction_cuda_probe_source_bridge(before)
    assert proof['old_routes_preserved']is proof['telemetry_wrapper_unchanged']is True
    assert proof['source_after_sha256'][names[2]]==before[names[2]]
    bad=dict(before);bad[names[0]]='0'*64
    with pytest.raises(RuntimeError):g.full_direction_cuda_probe_source_bridge(bad)


def shell_probe(tmp_path,change='success'):
    # Execute the exact source blocks with only the immutable evidence root
    # relocated to pytest's synthetic directory. Never run the full launcher.
    root=tmp_path/'synthetic_evidence';root.mkdir();path=root/(NAME+'_PLAN.json');path.write_text('{"synthetic":true}\n')
    sha=hashlib.sha256(path.read_bytes()).hexdigest();module=MODULE;mode='trainer';mem='20G'
    if change=='sha':sha='b'*64
    elif change=='module':module='gx1.audit.native_future_state_oof_campaign_v1'
    elif change=='class':mode='producer'
    elif change=='memory':mem='24G'
    elif change=='old_name':path.rename(root/'NATIVE_FULL_DIRECTION_PROBE_20261203_001_PLAN.json');path=root/'NATIVE_FULL_DIRECTION_PROBE_20261203_001_PLAN.json'
    elif change=='symlink':path.rename(root/'original.json');path.symlink_to(root/'original.json')
    elif change=='existing_output':(root/NAME).mkdir()
    args=[str(REPO/'.venv/bin/python'),'-m',module,'--plan-json',str(path),'--plan-sha256',sha]
    if change=='wrong_flag':args[3]='--oof-plan-json'
    if change=='extra':args+=['--extra']
    if change=='preflight':args+=['--preflight']
    fragment=g._FULL_DIRECTION_CUDA_PROBE_SHELL_INSERTIONS[1][1]
    assert fragment.count(str(g._FULL_DIRECTION_CUDA_PROBE_ROOT))==1
    fragment=fragment.replace(str(g._FULL_DIRECTION_CUDA_PROBE_ROOT),str(root))
    prelude='\n'.join(['set -euo pipefail','REPO_ROOT='+shlex.quote(str(REPO)),
        'CANONICAL_TRAINER_PYTHON='+shlex.quote(str(REPO/'.venv/bin/python')),
        'JOB_CLASS='+mode,'MEM='+mem,'SWAP=512M','ATTENDED_SMOKE=false','CUDA_PRODUCER_GUARD=false',
        'POWER_BENCHMARK_SCOPE_JSON=','POWER_BENCHMARK_SCOPE_SHA256='])+'\n'
    code=prelude+fragment+'\nconfigure_full_direction_cuda_probe '+shlex.join(args)+'\necho "$TRAINER_DEVICE/$TRAINER_EXECUTION_MODE/$TRAINER_MAX_WALL_SECONDS/$TRAINER_MODEL_MAX_WALL_SECONDS/$TRAINER_GPU_MAX_POWER_DRAW_W/$TRAINER_CPU_MAX_TEMP_C"\n'
    return subprocess.run(['bash','-c',code],cwd=REPO,text=True,capture_output=True)


@pytest.mark.parametrize('change',['success','preflight'])
def test_shell_exact_success_uses_existing_canonical_guard_configuration(tmp_path,change):
    r=shell_probe(tmp_path,change);assert r.returncode==0,r.stderr
    assert r.stdout.strip()=='cuda/canonical/900/870/250/80'


@pytest.mark.parametrize('change',['sha','module','class','memory','old_name','symlink','existing_output','wrong_flag','extra'])
def test_shell_rejects_wrong_paths_modes_hashes_or_scope(tmp_path,change):
    r=shell_probe(tmp_path,change);assert r.returncode==75 and 'FATAL:'in r.stderr


def test_shell_dispatch_keeps_existing_cpu_probe_route_unhijacked():
    fragment=g._FULL_DIRECTION_CUDA_PROBE_SHELL_INSERTIONS[2][1]
    code='JOB_CLASS=producer\nconfigure_full_direction_cuda_probe(){ exit 99; }\nprobe_dispatch(){\n'+fragment+"printf 'CPU_PASSTHROUGH\\n'\n}\n"
    code+='probe_dispatch python -m '+MODULE+' --plan-json /tmp/NATIVE_FULL_DIRECTION_PROBE_20261203_001_PLAN.json --plan-sha256 '+SHA
    r=subprocess.run(['bash','-c',code],cwd=REPO,text=True,capture_output=True)
    assert r.returncode==0 and r.stdout.strip()=='CPU_PASSTHROUGH'
