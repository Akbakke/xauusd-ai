"""Exact new CUDA probe boundaries; no model, data, GPU or hardware execution."""
import copy
import hashlib
import json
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
    before={n:hashlib.sha256(subprocess.check_output(['git','show',g._FULL_DIRECTION_CUDA_SCIENTIFIC_BEFORE+':'+n],cwd=REPO)).hexdigest()for n in names}
    proof=g.full_direction_cuda_scientific_source_bridge(before)
    assert proof['old_routes_preserved']is proof['telemetry_wrapper_unchanged']is True
    assert proof['source_after_sha256'][names[2]]==before[names[2]]
    bad=dict(before);bad[names[0]]='0'*64
    with pytest.raises(RuntimeError):g.full_direction_cuda_scientific_source_bridge(bad)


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



def qualification_fixture(monkeypatch,role='initial',preflight=False):
    p,bound,events,owner=guarded_fixture(monkeypatch,preflight)
    name='NATIVE_FULL_DIRECTION_CUDA_'+role.upper()+'_20261203_001'
    path=g._FULL_DIRECTION_CUDA_PROBE_ROOT/(name+'_PLAN.json')
    p.update(kind='cuda_qualification',role=role,name=name,stage=name.lower(),
        output_root=str(g._FULL_DIRECTION_CUDA_PROBE_ROOT/name),training_authorized=role!='initial',
        execution=g.full_direction_cuda_qualification_execution(role))
    forwards,rows,updates={'initial':(736,70579,0),'warm':(2,159,2),'cold':(1,63,1)}[role]
    p['limits'].update(NN_forwards=forwards,provider_packet_gathers=forwards,forward_rows=rows,
        optimizer_constructions=int(role!='initial'),optimizer_updates=updates,backward_calls=updates)
    bound.update(plan={'path':str(path),'sha256':SHA},output_root=p['output_root'])
    owner.inspect_qualification=owner.inspect_cuda
    sys.argv[2]=str(path)
    for key in list(os.environ):
        if key.startswith(PREFIX):monkeypatch.delenv(key)
    prefix=g._FULL_DIRECTION_CUDA_QUALIFICATION_PREFIX
    for key,value in {prefix:'true',prefix+'_ROLE':role,prefix+'_PLAN_JSON':str(path),prefix+'_PLAN_SHA256':SHA}.items():
        monkeypatch.setenv(key,value)
    return p,bound,events,owner


@pytest.mark.parametrize('role',['initial','warm','cold'])
@pytest.mark.parametrize('preflight',[False,True])
def test_qualification_scopes_have_exact_finite_authority_and_same_hardware(monkeypatch,role,preflight):
    p,bound,events,_=qualification_fixture(monkeypatch,role,preflight)
    r=g.require_full_direction_cuda_qualification_execution(plan_sha256=SHA,role=role)
    assert r['bound_metadata']is bound and events[0][0]=='metadata'
    assert events[0][-1]is (not preflight)
    assert events[1:]==[('unchanged_cgroup_lock_owner',),('unchanged_signed_NVML_200W_owner',)]
    assert r['training_authority_granted']is r['optimizer_authority_granted']is (role!='initial'and not preflight)
    assert r['scientific_fit_authority_granted']is r['main_fit_authority_granted']is False
    assert r['optimizer_update_limit']=={'initial':0,'warm':2,'cold':1}[role]
    assert r['forward_limit']=={'initial':736,'warm':2,'cold':1}[role]
    assert g.full_direction_cuda_qualification_execution(role)==g.full_direction_cuda_probe_execution()


@pytest.mark.parametrize('role',['initial','warm','cold'])
@pytest.mark.parametrize('change',['wrong_role','extra_step','extra_forward','training_flag','SCORE','TEST','old_probe_env','wrong_role_env'])
def test_qualification_cannot_alias_probe_fit_or_expand_budget(monkeypatch,role,change):
    p,bound,events,_=qualification_fixture(monkeypatch,role)
    if change=='wrong_role':p['role']='cold'if role!='cold'else'warm'
    elif change=='extra_step':p['limits']['optimizer_updates']+=1
    elif change=='extra_forward':p['limits']['NN_forwards']+=1
    elif change=='training_flag':p['training_authorized']=not p['training_authorized']
    elif change=='SCORE':p['limits']['SCORE_rows']=1
    elif change=='TEST':p['limits']['TEST_rows']=1
    elif change=='old_probe_env':monkeypatch.setenv(PREFIX,'true')
    else:monkeypatch.setenv(g._FULL_DIRECTION_CUDA_QUALIFICATION_PREFIX+'_ROLE','fit')
    with pytest.raises(RuntimeError):g.require_full_direction_cuda_qualification_execution(plan_sha256=SHA,role=role)
    assert len(events)==1 and events[0][0]=='metadata'


def test_qualification_unknown_role_and_old_probe_cli_fail_before_inspection(monkeypatch):
    _,_,events,_=qualification_fixture(monkeypatch)
    with pytest.raises(RuntimeError):g.require_full_direction_cuda_qualification_execution(plan_sha256=SHA,role='fit')
    assert events==[]
    sys.argv[2]=sys.argv[2].replace('CUDA_INITIAL','CUDA_PROBE')
    with pytest.raises(RuntimeError):g.require_full_direction_cuda_qualification_execution(plan_sha256=SHA,role='initial')
    assert events==[]


def qualification_shell_probe(tmp_path,role,change):
    root=tmp_path/'qualification';root.mkdir()
    name='NATIVE_FULL_DIRECTION_CUDA_'+role.upper()+'_20261203_001';path=root/(name+'_PLAN.json')
    path.write_text('{"synthetic":true}\n');sha=hashlib.sha256(path.read_bytes()).hexdigest()
    if change=='old_probe':path.rename(root/(NAME+'_PLAN.json'));path=root/(NAME+'_PLAN.json')
    elif change=='sha':sha='0'*64
    args=[str(REPO/'.venv/bin/python'),'-m',MODULE,'--plan-json',str(path),'--plan-sha256',sha]
    if change=='preflight':args+=['--preflight']
    fragment=g._FULL_DIRECTION_CUDA_QUALIFICATION_SHELL_INSERTIONS[1][1]
    assert fragment.count(str(g._FULL_DIRECTION_CUDA_PROBE_ROOT))==1
    fragment=fragment.replace(str(g._FULL_DIRECTION_CUDA_PROBE_ROOT),str(root))
    prelude='\n'.join(['set -euo pipefail','REPO_ROOT='+shlex.quote(str(REPO)),
        'CANONICAL_TRAINER_PYTHON='+shlex.quote(str(REPO/'.venv/bin/python')),
        'JOB_CLASS=trainer','MEM=20G','SWAP=512M','ATTENDED_SMOKE=false','CUDA_PRODUCER_GUARD=false',
        'POWER_BENCHMARK_SCOPE_JSON=','POWER_BENCHMARK_SCOPE_SHA256='])+'\n'
    code=prelude+fragment+'\nconfigure_full_direction_cuda_qualification '+shlex.join(args)
    code+='\necho "$NATIVE_FULL_DIRECTION_CUDA_QUALIFICATION_ROLE/$TRAINER_DEVICE/$TRAINER_MAX_WALL_SECONDS/$TRAINER_MODEL_MAX_WALL_SECONDS/$TRAINER_GPU_MAX_POWER_DRAW_W"\n'
    return subprocess.run(['bash','-c',code],cwd=REPO,text=True,capture_output=True)


@pytest.mark.parametrize('role',['initial','warm','cold'])
@pytest.mark.parametrize('change',['success','preflight','old_probe','sha'])
def test_qualification_shell_binds_new_role_only_and_preserves_limits(tmp_path,role,change):
    r=qualification_shell_probe(tmp_path,role,change)
    if change in ('old_probe','sha'):assert r.returncode==75 and 'FATAL:'in r.stderr
    else:assert r.returncode==0 and r.stdout.strip()==role+'/cuda/900/870/250',r.stderr


@pytest.mark.parametrize('plan',['/tmp/NATIVE_FULL_DIRECTION_PROBE_20261203_001_PLAN.json',
    '/tmp/NATIVE_FULL_DIRECTION_CUDA_PROBE_20261203_001_PLAN.json'])
def test_qualification_dispatch_keeps_both_existing_probe_routes_unhijacked(plan):
    fragment=g._FULL_DIRECTION_CUDA_QUALIFICATION_SHELL_INSERTIONS[2][1]
    code='configure_full_direction_cuda_qualification(){ exit 99; }\ndispatch(){\n'+fragment+"echo OLD_ROUTE_PASSTHROUGH\n}\n"
    code+='dispatch python -m '+MODULE+' --plan-json '+shlex.quote(plan)+' --plan-sha256 '+SHA
    r=subprocess.run(['bash','-c',code],cwd=REPO,text=True,capture_output=True)
    assert r.returncode==0 and r.stdout.strip()=='OLD_ROUTE_PASSTHROUGH'



def scientific_fixture(monkeypatch,preflight=False):
    p,bound,events,owner=guarded_fixture(monkeypatch,preflight)
    name='NATIVE_FULL_DIRECTION_CUDA_SCI_20261203_001'
    path=g._FULL_DIRECTION_CUDA_PROBE_ROOT/(name+'_PLAN.json')
    p.update(kind='cuda_scientific',name=name,stage=name.lower(),output_root=str(g._FULL_DIRECTION_CUDA_PROBE_ROOT/name),
        training_authorized=True,execution=g.full_direction_cuda_scientific_execution())
    p['limits'].update(NN_forwards=2481,provider_packet_gathers=2481,forward_rows=237893,
        optimizer_constructions=1,optimizer_updates=270,backward_calls=270,SCORE_rows=70881)
    bound.update(plan={'path':str(path),'sha256':SHA},output_root=p['output_root']);owner.inspect_scientific=owner.inspect_cuda
    sys.argv[2]=str(path)
    for key in list(os.environ):
        if key.startswith(PREFIX):monkeypatch.delenv(key)
    prefix=g._FULL_DIRECTION_CUDA_SCIENTIFIC_PREFIX
    for key,value in {prefix:'true',prefix+'_PLAN_JSON':str(path),prefix+'_PLAN_SHA256':SHA,
        'GX1_TRAINER_MAX_WALL_SECONDS':'2100','GX1_TRAINER_MODEL_MAX_WALL_SECONDS':'2070'}.items():monkeypatch.setenv(key,value)
    return p,bound,events,owner


@pytest.mark.parametrize('preflight',[False,True])
def test_scientific_exact_counter_schedule_budget_and_metadata_first(monkeypatch,preflight):
    p,bound,events,_=scientific_fixture(monkeypatch,preflight)
    r=g.require_full_direction_cuda_scientific_execution(plan_sha256=SHA)
    assert r['bound_metadata']is bound and events[0]==('metadata',bound['plan']['path'],SHA,not preflight)
    assert events[1:]==[('unchanged_cgroup_lock_owner',),('unchanged_signed_NVML_200W_owner',)]
    assert r['forward_limit']==270+2*736+739==2481
    assert r['forward_row_limit']==2*12927+2*70579+70881==237893
    assert r['optimizer_update_limit']==270
    assert r['training_authority_granted']is r['optimizer_authority_granted']is r['scientific_fit_authority_granted']is (not preflight)
    assert r['main_fit_authority_granted']is r['full_epoch_training_authority_granted']is False
    ex=g.full_direction_cuda_scientific_execution();old=g.full_direction_cuda_probe_execution()
    assert (ex['outer_seconds'],ex['internal_seconds'])==(2100,2070)
    assert {k:v for k,v in ex.items()if k not in('outer_seconds','internal_seconds')}=={k:v for k,v in old.items()if k not in('outer_seconds','internal_seconds')}


@pytest.mark.parametrize('change',['extra_update','incomplete_update','extra_forward','wrong_rows','wrong_SCORE','TEST',
    'extra_fit','prior_fit','normalizer_fit','HPO','old_kind','training_flag','longer_wall','old_role_env','old_probe_cli'])
def test_scientific_rejects_changed_scope_budget_or_route_before_hardware(monkeypatch,change):
    p,bound,events,_=scientific_fixture(monkeypatch)
    if change=='extra_update':p['limits']['optimizer_updates']=271
    elif change=='incomplete_update':p['limits']['optimizer_updates']=269
    elif change=='extra_forward':p['limits']['NN_forwards']+=1
    elif change=='wrong_rows':p['limits']['forward_rows']-=1
    elif change=='wrong_SCORE':p['limits']['SCORE_rows']+=1
    elif change=='TEST':p['limits']['TEST_rows']=1
    elif change=='extra_fit':p['limits']['model_fits']=2
    elif change=='prior_fit':p['limits']['prior_fits']=1
    elif change=='normalizer_fit':p['limits']['normalization_fits']=1
    elif change=='HPO':p['limits']['HPO_trials']=1
    elif change=='old_kind':p['kind']='cuda_qualification'
    elif change=='training_flag':p['training_authorized']=False
    elif change=='longer_wall':monkeypatch.setenv('GX1_TRAINER_MAX_WALL_SECONDS','2700')
    elif change=='old_role_env':monkeypatch.setenv(g._FULL_DIRECTION_CUDA_QUALIFICATION_PREFIX,'true')
    else:sys.argv[2]=sys.argv[2].replace('CUDA_SCI','CUDA_PROBE')
    with pytest.raises(RuntimeError):g.require_full_direction_cuda_scientific_execution(plan_sha256=SHA)
    assert all(e[0]=='metadata'for e in events)


def scientific_shell(tmp_path,change):
    root=tmp_path/'scientific';root.mkdir();name='NATIVE_FULL_DIRECTION_CUDA_SCI_20261203_001'
    path=root/(name+'_PLAN.json')
    document = {'model_function': 'native_relative_path_mean'} if change == 'relative' else ({'model_function': 'unqualified'} if change == 'unknown_function' else {'synthetic': True})
    if change == 'h4': document = {'model_function': 'native_h4_conservative_preference'}
    if change == 'factored_h4': document = {'model_function': 'native_h4_factored_preference'}
    path.write_text(json.dumps(document) + '\n');sha=hashlib.sha256(path.read_bytes()).hexdigest()
    if change=='old_name':path.rename(root/(NAME+'_PLAN.json'));path=root/(NAME+'_PLAN.json')
    elif change=='sha':sha='0'*64
    args=[str(REPO/'.venv/bin/python'),'-m',MODULE,'--plan-json',str(path),'--plan-sha256',sha]
    if change=='preflight':args+=['--preflight']
    elif change=='extra_arg':args+=['--extra']
    fragment=g._FULL_DIRECTION_CUDA_SCIENTIFIC_SHELL_INSERTIONS[1][1]
    assert fragment.count(str(g._FULL_DIRECTION_CUDA_PROBE_ROOT))==1
    fragment=fragment.replace(str(g._FULL_DIRECTION_CUDA_PROBE_ROOT),str(root))
    prelude='\n'.join(['set -euo pipefail','REPO_ROOT='+shlex.quote(str(REPO)),
        'CANONICAL_TRAINER_PYTHON='+shlex.quote(str(REPO/'.venv/bin/python')),
        'JOB_CLASS=trainer','MEM=20G','SWAP=512M','ATTENDED_SMOKE=false','CUDA_PRODUCER_GUARD=false',
        'POWER_BENCHMARK_SCOPE_JSON=','POWER_BENCHMARK_SCOPE_SHA256='])+'\n'
    code=prelude+fragment+'\nconfigure_full_direction_cuda_scientific '+shlex.join(args)
    code+='\necho "$TRAINER_DEVICE/$TRAINER_MAX_WALL_SECONDS/$TRAINER_MODEL_MAX_WALL_SECONDS/$TRAINER_GPU_MAX_POWER_DRAW_W"\n'
    return subprocess.run(['bash','-c',code],cwd=REPO,text=True,capture_output=True)


@pytest.mark.parametrize('change',['success','preflight','old_name','sha','extra_arg'])
def test_scientific_shell_exact_new_route_and_measured_deadlines_only(tmp_path,change):
    r=scientific_shell(tmp_path,change)
    if change in('old_name','sha','extra_arg'):assert r.returncode==75 and 'FATAL:'in r.stderr
    else:assert r.returncode==0 and r.stdout.strip()=='cuda/2100/2070/250',r.stderr


@pytest.mark.parametrize('name',['NATIVE_FULL_DIRECTION_CUDA_INITIAL_20261203_001','NATIVE_FULL_DIRECTION_CUDA_WARM_20261203_001',
    'NATIVE_FULL_DIRECTION_CUDA_COLD_20261203_001','NATIVE_FULL_DIRECTION_CUDA_PROBE_20261203_001','NATIVE_FULL_DIRECTION_PROBE_20261203_001'])
def test_scientific_dispatch_keeps_all_existing_probe_qualification_routes(name):
    fragment=g._FULL_DIRECTION_CUDA_SCIENTIFIC_SHELL_INSERTIONS[2][1]
    code='configure_full_direction_cuda_scientific(){ exit 99; }\ndispatch(){\n'+fragment+"echo OLD_ROUTE_PASSTHROUGH\n}\n"
    code+='dispatch python -m '+MODULE+' --plan-json /tmp/'+name+'_PLAN.json --plan-sha256 '+SHA
    r=subprocess.run(['bash','-c',code],cwd=REPO,text=True,capture_output=True)
    assert r.returncode==0 and r.stdout.strip()=='OLD_ROUTE_PASSTHROUGH'


def relative_mean_qualification_fixture(monkeypatch, role, preflight=False):
    p, bound, events, owner = qualification_fixture(monkeypatch, role, preflight)
    p['model_function'] = 'native_relative_path_mean'
    forwards, rows, updates = {'initial': (736, 70579, 0), 'warm': (2, 125, 2), 'cold': (1, 29, 1)}[role]
    p['limits'].update(NN_forwards=forwards, provider_packet_gathers=forwards, forward_rows=rows,
        optimizer_updates=updates, backward_calls=updates, target_statistics_fits=0)
    if role != 'initial':
        p['limits'].update(loss_only_autograd_grad_calls=int(role == 'warm'), loss_only_probe_rows=2 * int(role == 'warm'))
    return p, bound, events, owner


@pytest.mark.parametrize('role', ['initial', 'warm', 'cold'])
@pytest.mark.parametrize('preflight', [False, True])
def test_relative_mean_qualification_exact_geometry_same_hardware(monkeypatch, role, preflight):
    p, bound, events, _ = relative_mean_qualification_fixture(monkeypatch, role, preflight)
    result = g.require_full_direction_cuda_qualification_execution(plan_sha256=SHA, role=role)
    assert result['bound_metadata'] is bound
    assert result['forward_row_limit'] == {'initial': 70579, 'warm': 125, 'cold': 29}[role]
    assert result['optimizer_update_limit'] == {'initial': 0, 'warm': 2, 'cold': 1}[role]
    assert result['scientific_fit_authority_granted'] is result['main_fit_authority_granted'] is False
    assert result['training_authority_granted'] is (role != 'initial' and not preflight)
    assert events[1:] == [('unchanged_cgroup_lock_owner',), ('unchanged_signed_NVML_200W_owner',)]
    assert p['execution'] == g.full_direction_cuda_probe_execution()


@pytest.mark.parametrize('role', ['warm', 'cold'])
@pytest.mark.parametrize('change', ['old_SIDE_rows', 'extra_loss_probe', 'probe_rows_bool', 'missing_probe',
    'extra_probe_rows', 'statistics_fit', 'unknown_function', 'old_function', 'extra_update', 'extra_forward'])
def test_relative_mean_qualification_rejects_wrong_budget_before_hardware(monkeypatch, role, change):
    p, _, events, _ = relative_mean_qualification_fixture(monkeypatch, role)
    if change == 'old_SIDE_rows': p['limits']['forward_rows'] = 159 if role == 'warm' else 63
    elif change == 'extra_loss_probe': p['limits']['loss_only_autograd_grad_calls'] += 1
    elif change == 'probe_rows_bool': p['limits']['loss_only_probe_rows'] = bool(role == 'warm')
    elif change == 'missing_probe': p['limits'].pop('loss_only_autograd_grad_calls')
    elif change == 'extra_probe_rows': p['limits']['loss_only_probe_rows'] += 1
    elif change == 'statistics_fit': p['limits']['target_statistics_fits'] = 1
    elif change == 'unknown_function': p['model_function'] = 'other'
    elif change == 'old_function': p.pop('model_function')
    elif change == 'extra_update': p['limits']['optimizer_updates'] += 1
    else: p['limits']['NN_forwards'] += 1
    with pytest.raises(RuntimeError):
        g.require_full_direction_cuda_qualification_execution(plan_sha256=SHA, role=role)
    assert len(events) == 1 and events[0][0] == 'metadata'


def test_relative_guard_bridge_rejects_unknown_edit(monkeypatch):
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh', 'scripts/gx1_guarded_trainer_exec.sh')
    before = {n: hashlib.sha256(subprocess.check_output(['git', 'show', g._FULL_DIRECTION_CUDA_SCIENTIFIC_BEFORE + ':' + n], cwd=REPO)).hexdigest() for n in names}
    original = Path.read_text
    def altered(path, *args, **kwargs):
        value = original(path, *args, **kwargs)
        return value.replace("'warm':(2,125,2)", "'warm':(2,126,2)") if path == REPO / names[0] else value
    monkeypatch.setattr(Path, 'read_text', altered)
    with pytest.raises(RuntimeError, match='FULL_DIRECTION_RELATIVE_QUALIFICATION_BRIDGE_INSERTION'):
        g.full_direction_cuda_scientific_source_bridge(before)


def relative_mean_scientific_fixture(monkeypatch, preflight=False):
    p, bound, events, owner = scientific_fixture(monkeypatch, preflight)
    p['model_function'] = 'native_relative_path_mean'
    p['execution'] = g.full_direction_cuda_scientific_execution(p['model_function'])
    p['limits'].update(NN_forwards=3627, provider_packet_gathers=3627, forward_rows=347841,
        optimizer_updates=1416, backward_calls=1416, target_statistics_fits=0,
        checkpoint_writes=6, checkpoint_readbacks=6, checkpoint_loads=0, model_restores=0)
    monkeypatch.setenv('GX1_TRAINER_MAX_WALL_SECONDS', '9000')
    monkeypatch.setenv('GX1_TRAINER_MODEL_MAX_WALL_SECONDS', '8970')
    return p, bound, events, owner


@pytest.mark.parametrize('preflight', [False, True])
def test_relative_scientific_exact_scope_preserves_hardware_guards(monkeypatch, preflight):
    p, bound, events, _ = relative_mean_scientific_fixture(monkeypatch, preflight)
    result = g.require_full_direction_cuda_scientific_execution(plan_sha256=SHA)
    assert result['bound_metadata'] is bound
    assert (result['forward_limit'], result['forward_row_limit'], result['optimizer_update_limit']) == (3627,347841,1416)
    assert events[1:] == [('unchanged_cgroup_lock_owner',), ('unchanged_signed_NVML_200W_owner',)]
    legacy = g.full_direction_cuda_scientific_execution()
    assert {k:v for k,v in p['execution'].items() if k not in ('outer_seconds','internal_seconds')} == {
        k:v for k,v in legacy.items() if k not in ('outer_seconds','internal_seconds')}
    assert result['main_fit_authority_granted'] is result['full_epoch_training_authority_granted'] is False


@pytest.mark.parametrize('change', ['old_updates','extra_forward','missing_checkpoint','target_statistics',
    'checkpoint_restore','wrong_function','legacy_budget','longer_budget'])
def test_relative_scientific_rejects_scope_changes_before_hardware(monkeypatch, change):
    p, _, events, _ = relative_mean_scientific_fixture(monkeypatch)
    if change == 'old_updates': p['limits']['optimizer_updates'] = 270
    elif change == 'extra_forward': p['limits']['NN_forwards'] += 1
    elif change == 'missing_checkpoint': p['limits']['checkpoint_writes'] = 5
    elif change == 'target_statistics': p['limits']['target_statistics_fits'] = 1
    elif change == 'checkpoint_restore': p['limits']['model_restores'] = 1
    elif change == 'wrong_function': p['model_function'] = 'unqualified'
    elif change == 'legacy_budget': monkeypatch.setenv('GX1_TRAINER_MODEL_MAX_WALL_SECONDS','2070')
    else: monkeypatch.setenv('GX1_TRAINER_MAX_WALL_SECONDS','9001')
    with pytest.raises(RuntimeError): g.require_full_direction_cuda_scientific_execution(plan_sha256=SHA)
    assert all(e[0] == 'metadata' for e in events)


@pytest.mark.parametrize('change', ['relative', 'unknown_function'])
def test_scientific_shell_reads_only_bound_model_function(tmp_path, change):
    result = scientific_shell(tmp_path, change)
    if change == 'relative':
        assert result.returncode == 0 and result.stdout.strip() == 'cuda/9000/8970/250', result.stderr
    else:
        assert result.returncode == 75 and 'unqualified scientific model function' in result.stderr



def h4_preference_qualification_fixture(monkeypatch, role, preflight=False):
    p, bound, events, owner = qualification_fixture(monkeypatch, role, preflight)
    p['model_function'] = 'native_h4_conservative_preference'
    forwards, rows, updates = {'initial': (736, 70579, 0), 'warm': (2, 119, 2), 'cold': (1, 23, 1)}[role]
    p['limits'].update(NN_forwards=forwards, provider_packet_gathers=forwards, forward_rows=rows,
        optimizer_updates=updates, backward_calls=updates, target_statistics_fits=0)
    if role != 'initial': p['limits'].update(loss_only_autograd_grad_calls=int(role=='warm'), loss_only_probe_rows=2*int(role=='warm'))
    return p, bound, events, owner


@pytest.mark.parametrize('role', ['initial','warm','cold'])
@pytest.mark.parametrize('preflight', [False,True])
def test_h4_qualification_has_only_exact_own_rows_and_same_resource_guards(monkeypatch, role, preflight):
    p,bound,events,_ = h4_preference_qualification_fixture(monkeypatch,role,preflight)
    result = g.require_full_direction_cuda_qualification_execution(plan_sha256=SHA,role=role)
    assert result['bound_metadata'] is bound and result['forward_row_limit']=={'initial':70579,'warm':119,'cold':23}[role]
    assert result['optimizer_update_limit']=={'initial':0,'warm':2,'cold':1}[role]
    assert result['training_authority_granted'] is (role!='initial' and not preflight)
    assert result['scientific_fit_authority_granted'] is result['main_fit_authority_granted'] is False
    assert events[1:]==[('unchanged_cgroup_lock_owner',),('unchanged_signed_NVML_200W_owner',)]
    assert p['execution']==g.full_direction_cuda_probe_execution()


@pytest.mark.parametrize('role', ['warm','cold'])
@pytest.mark.parametrize('change', ['H1_rows','SIDE_rows','extra_probe','missing_probe','bool_probe','statistics_fit','old_function','unknown_function','extra_update'])
def test_h4_qualification_scope_drift_fails_before_hardware(monkeypatch,role,change):
    p,_,events,_=h4_preference_qualification_fixture(monkeypatch,role)
    if change=='H1_rows':p['limits']['forward_rows']=125 if role=='warm' else 29
    elif change=='SIDE_rows':p['limits']['forward_rows']=159 if role=='warm' else 63
    elif change=='extra_probe':p['limits']['loss_only_autograd_grad_calls']+=1
    elif change=='missing_probe':p['limits'].pop('loss_only_autograd_grad_calls')
    elif change=='bool_probe':p['limits']['loss_only_probe_rows']=bool(role=='warm')
    elif change=='statistics_fit':p['limits']['target_statistics_fits']=1
    elif change=='old_function':p['model_function']='native_relative_path_mean'
    elif change=='unknown_function':p['model_function']='unqualified'
    elif change=='extra_update':p['limits']['optimizer_updates']+=1
    with pytest.raises(RuntimeError):g.require_full_direction_cuda_qualification_execution(plan_sha256=SHA,role=role)
    assert len(events)==1 and events[0][0]=='metadata'


def test_h4_guard_source_bridge_rejects_undeclared_counter_edit(monkeypatch):
    names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh')
    before={n:hashlib.sha256(subprocess.check_output(['git','show',g._FULL_DIRECTION_CUDA_SCIENTIFIC_BEFORE+':'+n],cwd=REPO)).hexdigest()for n in names}
    original=Path.read_text
    def altered(path,*a,**kw):
        value=original(path,*a,**kw)
        return value.replace("'warm':(2,119,2)","'warm':(2,120,2)") if path==REPO/names[0] else value
    monkeypatch.setattr(Path,'read_text',altered)
    with pytest.raises(RuntimeError,match='FULL_DIRECTION_H4_QUALIFICATION_BRIDGE_INSERTION'):g.full_direction_cuda_scientific_source_bridge(before)



def h4_scientific_fixture(monkeypatch, preflight=False):
    p, bound, events, owner = relative_mean_scientific_fixture(monkeypatch, preflight)
    p['model_function'] = 'native_h4_conservative_preference'
    p['execution'] = g.full_direction_cuda_scientific_execution(p['model_function'])
    p['limits'].update(NN_forwards=3467, provider_packet_gathers=3467, forward_rows=332469,
        optimizer_updates=1256, backward_calls=1256, checkpoint_writes=5, checkpoint_readbacks=5,
        frozen_prediction_packet_loads=7, SCORE_target_projections=1, SCORE_source_npz_decodes=1,
        SCORE_source_arrays_decoded=15, episode_npz_decodes=2, episode_arrays_decoded=5)
    return p, bound, events, owner


@pytest.mark.parametrize('preflight', [False, True])
def test_h4_scientific_exact_budget_has_unchanged_resources_and_one_fit_authority(monkeypatch, preflight):
    p, bound, events, _ = h4_scientific_fixture(monkeypatch, preflight)
    result = g.require_full_direction_cuda_scientific_execution(plan_sha256=SHA)
    assert result['bound_metadata'] is bound
    assert (result['forward_limit'], result['forward_row_limit'], result['optimizer_update_limit']) == (3467,332469,1256)
    assert result['scientific_fit_authority_granted'] is (not preflight)
    assert result['main_fit_authority_granted'] is result['full_epoch_training_authority_granted'] is False
    assert events[1:] == [('unchanged_cgroup_lock_owner',), ('unchanged_signed_NVML_200W_owner',)]
    assert p['execution'] == g.full_direction_cuda_scientific_execution('native_relative_path_mean')


@pytest.mark.parametrize('change', ['old_updates','old_forwards','old_rows','old_checkpoints','stats_fit','load','restore',
    'missing_projection','extra_source_decode','source_members','group_decodes','group_members','control_loads',
    'multiple_fits','HPO','bool_count','relative_function','unknown_function','clock_expand'])
def test_h4_scientific_rejects_scope_or_counter_drift_before_hardware(monkeypatch, change):
    p, _, events, _ = h4_scientific_fixture(monkeypatch)
    fields = {'old_updates':('optimizer_updates',1416),'old_forwards':('NN_forwards',3627),
        'old_rows':('forward_rows',347841),'old_checkpoints':('checkpoint_writes',6),'stats_fit':('target_statistics_fits',1),
        'load':('checkpoint_loads',1),'restore':('model_restores',1),'extra_source_decode':('SCORE_source_npz_decodes',2),
        'source_members':('SCORE_source_arrays_decoded',16),'group_decodes':('episode_npz_decodes',1),
        'group_members':('episode_arrays_decoded',4),'control_loads':('frozen_prediction_packet_loads',8),
        'multiple_fits':('model_fits',2),'HPO':('HPO_trials',1),'bool_count':('SCORE_target_projections',True)}
    if change in fields:
        k,v=fields[change];p['limits'][k]=v
    elif change=='missing_projection':p['limits'].pop('SCORE_target_projections')
    elif change=='relative_function':p['model_function']='native_relative_path_mean'
    elif change=='unknown_function':p['model_function']='unqualified'
    elif change=='clock_expand':monkeypatch.setenv('GX1_TRAINER_MAX_WALL_SECONDS','9001')
    with pytest.raises(RuntimeError):g.require_full_direction_cuda_scientific_execution(plan_sha256=SHA)
    assert all(event[0]=='metadata'for event in events)


def test_h4_scientific_shell_has_only_bound_model_case_and_same_guard_ceiling(tmp_path):
    result=scientific_shell(tmp_path,'h4')
    assert result.returncode==0 and result.stdout.strip()=='cuda/9000/8970/250',result.stderr


def factored_h4_qualification_fixture(monkeypatch, role, preflight=False):
    p,bound,events,owner=h4_preference_qualification_fixture(monkeypatch,role,preflight)
    p['model_function']='native_h4_factored_preference'
    if role=='warm':p['limits']['loss_only_probe_rows']=3
    return p,bound,events,owner


@pytest.mark.parametrize('role', ['initial','warm','cold'])
@pytest.mark.parametrize('preflight', [False,True])
def test_factored_h4_qualification_same_rows_resources_and_only_three_row_probe(monkeypatch,role,preflight):
    p,bound,events,_=factored_h4_qualification_fixture(monkeypatch,role,preflight)
    result=g.require_full_direction_cuda_qualification_execution(plan_sha256=SHA,role=role)
    assert result['bound_metadata'] is bound
    assert result['forward_row_limit']=={'initial':70579,'warm':119,'cold':23}[role]
    assert result['optimizer_update_limit']=={'initial':0,'warm':2,'cold':1}[role]
    assert result['training_authority_granted'] is (role!='initial' and not preflight)
    assert result['scientific_fit_authority_granted'] is result['main_fit_authority_granted'] is False
    assert p['execution']==g.full_direction_cuda_probe_execution()
    assert events[1:]==[('unchanged_cgroup_lock_owner',),('unchanged_signed_NVML_200W_owner',)]
    if role!='initial':
        assert p['limits']['loss_only_probe_rows']==(3 if role=='warm' else 0)
        assert p['limits']['loss_only_autograd_grad_calls']==int(role=='warm')


@pytest.mark.parametrize('role,change', [
    ('warm','old_two_row_probe'),('warm','four_row_probe'),('warm','missing_probe'),
    ('warm','extra_autograd'),('warm','bool_probe'),('warm','wrong_tail'),
    ('warm','old_direct_function'),('warm','unknown_function'),('cold','extra_probe'),
    ('cold','wrong_tail'),('cold','bool_probe'),('initial','statistics_fit'),
    ('initial','extra_forward'),('initial','unknown_function')])
def test_factored_h4_qualification_rejects_scope_drift_before_hardware(monkeypatch,role,change):
    p,_,events,_=factored_h4_qualification_fixture(monkeypatch,role)
    if change=='old_two_row_probe':p['limits']['loss_only_probe_rows']=2
    elif change=='four_row_probe':p['limits']['loss_only_probe_rows']=4
    elif change=='missing_probe':p['limits'].pop('loss_only_probe_rows')
    elif change=='extra_autograd':p['limits']['loss_only_autograd_grad_calls']=2
    elif change=='bool_probe':p['limits']['loss_only_probe_rows']=bool(role=='warm')
    elif change=='wrong_tail':p['limits']['forward_rows']+=1
    elif change=='old_direct_function':p['model_function']='native_h4_conservative_preference'
    elif change=='unknown_function':p['model_function']='unqualified'
    elif change=='extra_probe':p['limits']['loss_only_probe_rows']=3
    elif change=='statistics_fit':p['limits']['target_statistics_fits']=1
    elif change=='extra_forward':p['limits']['NN_forwards']+=1
    with pytest.raises(RuntimeError):
        g.require_full_direction_cuda_qualification_execution(plan_sha256=SHA,role=role)
    assert len(events)==1 and events[0][0]=='metadata'


def test_factored_scientific_profile_has_only_existing_fixed_budget():
    assert g.full_direction_cuda_scientific_execution('native_h4_factored_preference') == g.full_direction_cuda_scientific_execution('native_h4_conservative_preference')
    with pytest.raises(RuntimeError,match='FULL_DIRECTION_SCIENTIFIC_MODEL_FUNCTION'):
        g.full_direction_cuda_scientific_execution('unqualified_factored_profile')


def test_factored_guard_source_bridge_only_reverses_declared_probe_count(monkeypatch):
    names=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh')
    before={n:hashlib.sha256(subprocess.check_output(['git','show',g._FULL_DIRECTION_CUDA_SCIENTIFIC_BEFORE+':'+n],cwd=REPO)).hexdigest()for n in names}
    proof=g.full_direction_cuda_scientific_source_bridge(before)
    assert proof['old_routes_preserved'] is proof['telemetry_wrapper_unchanged'] is True
    original=Path.read_text
    def altered(path,*args,**kwargs):
        value=original(path,*args,**kwargs)
        return value.replace("loss_only_probe_rows=(3 if factored else 2)*int(role=='warm')",
            "loss_only_probe_rows=(4 if factored else 2)*int(role=='warm')") if path==REPO/names[0] else value
    monkeypatch.setattr(Path,'read_text',altered)
    with pytest.raises(RuntimeError,match='FULL_DIRECTION_FACTORED_QUALIFICATION_BRIDGE_INSERTION'):
        g.full_direction_cuda_scientific_source_bridge(before)


def factored_h4_scientific_fixture(monkeypatch, preflight=False):
    p, bound, events, owner = h4_scientific_fixture(monkeypatch, preflight)
    p['model_function'] = 'native_h4_factored_preference'
    p['execution'] = g.full_direction_cuda_scientific_execution(p['model_function'])
    p['limits'].update(matched_original_prediction_packet_loads=3,
                       matched_original_prediction_arrays_decoded=12)
    return p, bound, events, owner


@pytest.mark.parametrize('preflight', [False, True])
def test_factored_scientific_exact_scope_keeps_same_hardware_and_only_one_fixed_fit(monkeypatch, preflight):
    p, bound, events, _ = factored_h4_scientific_fixture(monkeypatch, preflight)
    result = g.require_full_direction_cuda_scientific_execution(plan_sha256=SHA)
    assert result['bound_metadata'] is bound
    assert (result['forward_limit'], result['forward_row_limit'], result['optimizer_update_limit']) == (3467,332469,1256)
    assert result['scientific_fit_authority_granted'] is (not preflight)
    assert result['main_fit_authority_granted'] is result['full_epoch_training_authority_granted'] is False
    assert p['execution'] == g.full_direction_cuda_scientific_execution('native_h4_conservative_preference')
    assert events[1:] == [('unchanged_cgroup_lock_owner',), ('unchanged_signed_NVML_200W_owner',)]


@pytest.mark.parametrize('change', ['missing_packets','fewer_packets','extra_packets','missing_arrays','fewer_arrays',
    'extra_arrays','bool_count','float_count','wrong_old_function','old_relative_function','extra_forward',
    'extra_update','checkpoint_load','model_restore','extra_SCORE_projection','extra_source_member',
    'control_loads','TEST','normalization_refit','longer_outer','longer_inner'])
def test_factored_scientific_rejects_packet_or_procedure_drift_before_hardware(monkeypatch, change):
    p, _, events, _ = factored_h4_scientific_fixture(monkeypatch)
    fields = {
        'fewer_packets':('matched_original_prediction_packet_loads',2),
        'extra_packets':('matched_original_prediction_packet_loads',4),
        'fewer_arrays':('matched_original_prediction_arrays_decoded',11),
        'extra_arrays':('matched_original_prediction_arrays_decoded',13),
        'bool_count':('matched_original_prediction_packet_loads',True),
        'float_count':('matched_original_prediction_arrays_decoded',12.0),
        'extra_forward':('NN_forwards',3468),'extra_update':('optimizer_updates',1257),
        'checkpoint_load':('checkpoint_loads',1),'model_restore':('model_restores',1),
        'extra_SCORE_projection':('SCORE_target_projections',2),
        'extra_source_member':('SCORE_source_arrays_decoded',16),
        'control_loads':('frozen_prediction_packet_loads',8),'TEST':('TEST_rows',1),
        'normalization_refit':('normalization_fits',1)}
    if change in fields:
        key,value = fields[change]; p['limits'][key] = value
    elif change == 'missing_packets':p['limits'].pop('matched_original_prediction_packet_loads')
    elif change == 'missing_arrays':p['limits'].pop('matched_original_prediction_arrays_decoded')
    elif change == 'wrong_old_function':p['model_function'] = 'native_h4_conservative_preference'
    elif change == 'old_relative_function':p['model_function'] = 'native_relative_path_mean'
    elif change == 'longer_outer':monkeypatch.setenv('GX1_TRAINER_MAX_WALL_SECONDS','9001')
    else:monkeypatch.setenv('GX1_TRAINER_MODEL_MAX_WALL_SECONDS','8971')
    with pytest.raises(RuntimeError):g.require_full_direction_cuda_scientific_execution(plan_sha256=SHA)
    assert all(event[0]=='metadata' for event in events)


def test_factored_scientific_bound_shell_case_matches_python_budget(tmp_path):
    result = scientific_shell(tmp_path, 'factored_h4')
    assert result.returncode == 0 and result.stdout.strip() == 'cuda/9000/8970/250', result.stderr


def temporal_h4_scientific_fixture(monkeypatch, preflight=False):
    p,bound,events,owner = factored_h4_scientific_fixture(monkeypatch,preflight)
    root = str(g._FULL_DIRECTION_CUDA_PROBE_ROOT)
    values = {
        'scientific_design':('H4_TEMPORAL_SCIENTIFIC_DESIGN_001.json','e44eaf7896bcf4ffedb05190f36f161ec4cac20d19908fd3ff725ad2d8e715de'),
        'fold_manifest':('DIRECTION_H4_TEMPORAL_DATA_20261204_002/H4_TEMPORAL_MANIFEST.json','3167eeb4742dc966eeeaec0d81b3707694bd90e9fc53671db00f17c3de3bd0a9'),
        'temporal_cohort_binding':('DIRECTION_H4_FIT_TEMPORAL_COHORT_20261204_001/COHORT_BINDING.json','a72a08ba96f61cc3bdaa19b3b79b46270b9a8272f452f08c0c85313161b7a9ed'),
        'temporal_data_binding_design':('H4_FIT_TEMPORAL_DATA_BINDING_DESIGN_001.json','875e99e2d0d32b8d607e81b0dada79a0dafb77cced60ca4f6e8a8354c1050580'),
        'temporal_initial_design':('H4_TEMPORAL_FACTORED_INITIAL_DESIGN_001.json','3d43d245cdabd6e46efda5273562cad4b12763f660ae4927ffdd90312b4e4354'),
        'factory_reference':('NATIVE_FULL_DIRECTION_CUDA_INITIAL_20261204_002/FACTORY_REFERENCE.json','d397a0cb00f8b6a79ef65848ec0e08001a7f9376de25a69a1e7a0e39b9bda979'),
        'initial_score':('NATIVE_FULL_DIRECTION_CUDA_INITIAL_20261204_002/INITIAL_SCORE.json','577dfe9b75c8fd53db754df7de9e25f106be89ce32a27781dc3133120611ee7d'),
        'qualification_acceptance':('H4_TEMPORAL_MODEL_MECHANICS_ACCEPTANCE_001.json','c509405ba6fb9a4c2ee7e61be28a311f3e40dad8ac2cbeaf62ad5e7683bdc992')}
    p.update(scientific_profile='h4_temporal_scientific',inputs={k:{'path':root+'/'+path,'sha256':sha} for k,(path,sha) in values.items()})
    p['inputs']['temporal_scientific_design'] = dict(p['inputs']['scientific_design'])
    p['metadata'] = {'FIT_rows':34926,'known_rows':29774,'unknown_rows':5152,'class_counts':[7296,7890,14588],
        'fit_cutoff_ns':1625097600000000000,'SCORE_rows':35653,'SCORE_known_rows':30418,'SCORE_unknown_rows':5235,
        'model_contract':{'contract_sha256':'d214b81d1fda6b13a72388053ad3c9ff70b1bdeec973a784579d17ea08593ccb'}}
    p['schedule'] = {'passes':2,'batch_rows':96,'batches_per_pass':311,'logical_batches':622,'tail_rows':14,
        'FIT_evaluation_rows':34926,'readout_batch_rows':96,'seed':20260911,'known_rows':29774,
        'FIT_evaluation_after_updates':[311,622],'SCORE_evaluation_after_updates':[622],
        'checkpoint_after_updates':[256,512,622],'variant':'deterministic_issue_mix','shuffle':True,
        'generator':'private_numpy_Generator_PCG64','drop_last':False,'update_flags':[True]*622}
    p['limits'].update(NN_forwards=1722,provider_packet_gathers=1722,forward_rows=165053,
        optimizer_updates=622,backward_calls=622,SCORE_rows=35653,model_fits=1,
        checkpoint_writes=3,checkpoint_readbacks=3,feature_cache_payload_loads=1,
        parent_target_archive_loads=2,parent_truth_fields_decoded=28,cached_H4_archive_loads=2,cached_H4_arrays_decoded=10,
        frozen_prediction_packet_loads=0,SCORE_target_projections=0,matched_original_prediction_packet_loads=0,
        matched_original_prediction_arrays_decoded=0,episode_npz_decodes=0,episode_arrays_decoded=0)
    return p,bound,events,owner


@pytest.mark.parametrize('preflight',[False,True])
def test_temporal_scientific_exact_own_prefix_scope_keeps_hardware_and_no_main_fit(monkeypatch,preflight):
    p,bound,events,_ = temporal_h4_scientific_fixture(monkeypatch,preflight)
    r = g.require_full_direction_cuda_scientific_execution(plan_sha256=SHA)
    assert r['bound_metadata'] is bound
    assert (r['forward_limit'],r['forward_row_limit'],r['optimizer_update_limit']) == (1722,165053,622)
    assert r['scientific_fit_authority_granted'] is (not preflight)
    assert r['main_fit_authority_granted'] is r['full_epoch_training_authority_granted'] is False
    assert p['execution'] == g.full_direction_cuda_scientific_execution('native_h4_conservative_preference')
    assert events[1:] == [('unchanged_cgroup_lock_owner',),('unchanged_signed_NVML_200W_owner',)]


@pytest.mark.parametrize('change',['profile_missing','profile_wrong','old_model','missing_design','wrong_design',
    'old_manifest','missing_factory','old_initial','old_acceptance','old_contract','full_year_header',
    'bool_header','wrong_prior_counts','old_tail','changed_seed','float_seed','early_CONTROL','missing_update',
    'integer_update','extra_checkpoint','drop_tail','wrong_shuffle','old_known_rows'])
def test_temporal_scientific_rejects_unbound_data_or_schedule_before_hardware(monkeypatch,change):
    p,_,events,_ = temporal_h4_scientific_fixture(monkeypatch)
    if change == 'profile_missing':p.pop('scientific_profile')
    elif change == 'profile_wrong':p['scientific_profile']='h4_temporal_initial'
    elif change == 'old_model':p['model_function']='native_h4_conservative_preference'
    elif change == 'missing_design':p['inputs'].pop('temporal_scientific_design')
    elif change == 'wrong_design':p['inputs']['scientific_design']['sha256']='0'*64
    elif change == 'old_manifest':p['inputs']['fold_manifest']['path'] += '.old'
    elif change == 'missing_factory':p['inputs'].pop('factory_reference')
    elif change == 'old_initial':p['inputs']['initial_score']['path']=p['inputs']['initial_score']['path'].replace('20261204_002','20261203_004')
    elif change == 'old_acceptance':p['inputs']['qualification_acceptance']['sha256']='0'*64
    elif change == 'old_contract':p['metadata']['model_contract']['contract_sha256']='0'*64
    elif change == 'full_year_header':p['metadata']['FIT_rows']=70579
    elif change == 'bool_header':p['metadata']['SCORE_rows']=True
    elif change == 'wrong_prior_counts':p['metadata']['class_counts'][0]+=1
    elif change == 'old_tail':p['schedule']['tail_rows']=23
    elif change == 'changed_seed':p['schedule']['seed']+=1
    elif change == 'float_seed':p['schedule']['seed']=float(p['schedule']['seed'])
    elif change == 'early_CONTROL':p['schedule']['SCORE_evaluation_after_updates']=[311,622]
    elif change == 'missing_update':p['schedule']['update_flags'].pop()
    elif change == 'integer_update':p['schedule']['update_flags'][0]=1
    elif change == 'extra_checkpoint':p['schedule']['checkpoint_after_updates'].append(311)
    elif change == 'drop_tail':p['schedule']['drop_last']=True
    elif change == 'wrong_shuffle':p['schedule']['shuffle']=False
    else:p['schedule']['known_rows']=60215
    with pytest.raises(RuntimeError,match='FULL_DIRECTION_'):
        g.require_full_direction_cuda_scientific_execution(plan_sha256=SHA)
    assert all(event[0]=='metadata' for event in events)


@pytest.mark.parametrize('key,value',[
    ('NN_forwards',1723),('forward_rows',165054),('optimizer_updates',623),('backward_calls',621),
    ('SCORE_rows',70881),('checkpoint_writes',4),('checkpoint_readbacks',2),('checkpoint_loads',1),
    ('model_restores',1),('model_fits',2),('normalization_fits',1),('target_statistics_fits',1),
    ('feature_cache_payload_loads',2),('parent_target_archive_loads',1),('parent_truth_fields_decoded',29),
    ('cached_H4_archive_loads',1),('cached_H4_arrays_decoded',11),('SCORE_target_projections',1),
    ('SCORE_source_npz_decodes',2),('SCORE_source_arrays_decoded',16),('frozen_prediction_packet_loads',1),
    ('matched_original_prediction_packet_loads',1),('matched_original_prediction_arrays_decoded',1),
    ('episode_npz_decodes',1),('episode_arrays_decoded',1),('TEST_rows',1),('provider_packet_gathers',1722.0)])
def test_temporal_scientific_rejects_counter_expansion_and_old_SCORE_reads(monkeypatch,key,value):
    p,_,events,_ = temporal_h4_scientific_fixture(monkeypatch)
    p['limits'][key]=value
    with pytest.raises(RuntimeError,match='FULL_DIRECTION_'):
        g.require_full_direction_cuda_scientific_execution(plan_sha256=SHA)
    assert all(event[0]=='metadata' for event in events)


def test_retired_OOF_plan_factories_stop_before_all_metadata_IO_and_preserve_shared_helpers(monkeypatch):
    import ast
    import builtins
    from types import SimpleNamespace

    path = REPO / 'gx1/audit/native_m5_price_path_research_v1.py'
    source = path.read_text()
    tree = ast.parse(source, filename=str(path))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    expected_helpers = {'read': '678beffd42bcd8bd33b8b49d2d4a30bfcf821120fb57de76a7d52c4a152a8eb5', 'ref': '9911de2d78460400ac44a714e9c164129dc67f60fad733ff4356895c4971b2ba', 'sha': '2141eedb71672999bf77f7452b99cd8a1087f29517384c3d628d0e6b16c2c109', 'digest': 'da8e28c7a2c2c3c5f4be7605f82ab4635483ff88237346b7e7892e3f2877932b'}
    assert {name: hashlib.sha256(ast.dump(functions[name], include_attributes=False).encode()).hexdigest()
            for name in expected_helpers} == expected_helpers
    assert not any(isinstance(node, ast.Name) and node.id == 'REFERENCE_PLAN' for node in ast.walk(tree))
    names = ('build_qualification_plan', '_events_base_plan')
    namespace = {}
    isolated = ast.Module(body=[functions[name] for name in names], type_ignores=[])
    exec(compile(isolated, str(path), 'exec'), namespace)
    calls, errors = [], []

    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError('retired OOF factory attempted metadata IO or import')

    namespace.update(Path=forbidden, read=forbidden, ref=forbidden, git=forbidden,
                     preserved_state_ast=forbidden, json=SimpleNamespace(loads=forbidden))
    with monkeypatch.context() as guard:
        guard.setattr(builtins, 'open', forbidden)
        guard.setattr(Path, 'open', forbidden)
        guard.setattr(Path, 'read_text', forbidden)
        guard.setattr(Path, 'read_bytes', forbidden)
        guard.setattr(os, 'stat', forbidden)
        guard.setattr(os, 'lstat', forbidden)
        guard.setattr(json, 'loads', forbidden)
        guard.setattr(builtins, '__import__', forbidden)
        for name in names:
            for sequence in (1, object()):
                try:
                    namespace[name](sequence)
                except ValueError as error:
                    errors.append(str(error))
                else:
                    raise AssertionError('retired OOF factory returned a plan')
    assert calls == []
    assert errors == [
        'NATIVE_PATH_RESEARCH_RETIRED_OOF_QUALIFICATION_PLAN_FACTORY',
        'NATIVE_PATH_RESEARCH_RETIRED_OOF_QUALIFICATION_PLAN_FACTORY',
        'NATIVE_PATH_RESEARCH_RETIRED_OOF_EVENT_PLAN_FACTORY',
        'NATIVE_PATH_RESEARCH_RETIRED_OOF_EVENT_PLAN_FACTORY',
    ]
