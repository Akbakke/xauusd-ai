"""MAIN boundary: canonical metadata delegation, authority, backups and strict caps."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import pytest
from gx1.contracts import gx1_capped_execution_v1 as g

FLAGS=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave')
GUARDS=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')


def fixture(monkeypatch,tmp_path,preflight=False):
    from gx1.audit import native_future_state_m5_side_mean_full_run_v1 as run
    repo=tmp_path/'repo';repo.mkdir();(repo/'configs/research').mkdir(parents=True)
    monkeypatch.chdir(repo);monkeypatch.setattr(g,'__file__',str(repo/GUARDS[0]));monkeypatch.setattr(sys,'executable',str(repo/'.venv/bin/python'))
    reader=g._native_v3_development_read;values={}
    def virtual(path,value):
        raw=json.dumps(value,sort_keys=True).encode();b={'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()};values[str(path)]=(b,value);return b
    def read(path,digest=None):
        if str(path)in values:
            b,v=values[str(path)];assert digest is None or digest==b['sha256'];return v
        return reader(path,digest)
    monkeypatch.setattr(g,'_native_v3_development_read',read)
    name=g._V3_M5_TECHNICAL_ONLY_FULL_TRAIN_NAME;stage=name.lower();e=Path('/home/andre2/GX1_RUNS/GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001')
    module='gx1/audit/native_future_state_m5_side_mean_full_run_v1.py';names=[*GUARDS,module,*('gx1/synthetic_owner_%03d.py'%i for i in range(126))];owners={}
    for n in names:
        p=repo/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic metadata fixture\n');owners[n]=hashlib.sha256(p.read_bytes()).hexdigest()
    backend=virtual(e/'SYNTHETIC_FULL_BACKEND_DESIGN.json',{'backend':True});basis=virtual(e/'SYNTHETIC_FULL_BASIS.json',{'basis':True})
    design={'schema_version':'gx1_m5_full_train_execution_design_v1','experiment_id':name,'stage':stage,'basis':{'basis':basis}}
    dr=virtual(e/'SYNTHETIC_FULL_EXEC_DESIGN.json',design);monkeypatch.setattr(run,'execution_design',lambda:dr);monkeypatch.setattr(run,'source_design',lambda:backend)
    identity={'native':'full'};snapshot={'source':'unchanged'}
    profile={'name':'entry_only_native_xau_technical_mtf_v1','contract_sha256':'c'*64};proof={'status':'PASS_TECHNICAL_ONLY_SCOPE','execution_profile':profile,'source_snapshot':snapshot,'input_binding_sha256':'binding','normalization_sha256':'norm','TRAIN_rows':354550,'external_macro_fields_consumed':0,'GC_consumed':False,'M1_consumed':False,'own_XAU_D1_fields4_native_derived':True,'previous_macro_known_by_use_status':'UNKNOWN_PRESERVED_NOT_APPLICABLE_TO_EXCLUDED_FIELDS'};clearance=virtual(e/'SYNTHETIC_KNOWN_BY_USE.json',proof)
    fields=('CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions')
    q={'status':'PASS_SOURCE_ONLY','design':dr,'source_design':backend,'source_owners':owners,'forbidden_attempt_counts':dict.fromkeys(fields,0),'all6_flags_false':True,'no_plan_ROOT_or_CLAIM_created':True}
    qr=virtual(e/'V3_M5_TECHNICAL_ONLY_FULL_RUN_SOURCE_QUALIFICATION_20261129_001.json',q)
    bridge={'producer_commit':g._V3_M5_TECHNICAL_ONLY_FULL_TRAIN_PARENT,'owners':{n:{'original_sha256':'1'*64,'current_sha256':owners[n]}for n in GUARDS}}
    plan={'schema_version':run.SCHEMA,'run_id':name,'stage':stage,'lane':'main','output_root':'/home/andre2/GX1_RUNS/'+name,'source_commit':'a'*40,'execution':g._native_v3_m5_technical_only_full_train_execution(),'execution_profile':g._V3_M5_TECHNICAL_ONLY_FULL_TRAIN_PROFILE,'metadata':{'runtime':{'source_commit':'a'*40}},'design':dr,'source_design':backend,'source_owners':owners,'guard_source_bridge':bridge,'main_source_qualification':qr,'scope_clearance':clearance,'physical_input_identity':identity,'physical_metadata':{'source_snapshot':snapshot,'input_binding':{'execution_profile':profile,'contract_sha256':'binding','input_normalization_sha256':'norm'}},'input_scope':'native_XAU_technical_only','inputs':{},'metadata_input_roles':[]}
    canonical=copy.deepcopy(plan);calls=[]
    def builder(runtime,source_commit=None,*,scope_clearance=None):
        calls.append((runtime,source_commit,scope_clearance));return canonical
    monkeypatch.setattr(run,'build_plan',builder);monkeypatch.setattr(g,'native_v3_m5_technical_only_full_train_guard_source_bridge',lambda*a,**kw:bridge)
    monkeypatch.setattr(subprocess,'check_output',lambda *a,**kw:'a'*40+'\n')
    path=repo/'configs/research'/(name+'.json');path.write_text(json.dumps(plan));digest=hashlib.sha256(path.read_bytes()).hexdigest();binding={'path':str(path),'sha256':digest}
    policy={k:not preflight and k in FLAGS[:4]for k in FLAGS};gate={'status':'PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_TECHNICAL_ONLY_FULL_TRAIN','plan':binding,'lane':'main','input_scope':'native_XAU_technical_only','source_design':backend,'design':dr,'source_preparation_authorized':True,'execution_authorized':not preflight,'training_authorized':not preflight,'optimizer_authorized':not preflight,'main_fit_authorized':not preflight,'remaining_invocations':int(not preflight),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False,'scope_clearance':clearance,'source_qualification':qr};policy[stage]=gate
    pf=virtual(e/'SYNTHETIC_FULL_PREFLIGHT.json',{});required=[binding,dr,backend,qr,clearance,pf,basis]+[{'path':str(repo/n),'sha256':h}for n,h in owners.items()]
    manifest={'files':required};mr=virtual(e/'SYNTHETIC_FULL_MANIFEST.json',manifest);backup={'run_id':name,'label':'SOURCE','manifest':mr,'manifest_sha256':mr['sha256'],'members_verified':len(required),'F_FULLFSYNC':True,'independent_member_readback':True,'separate_mac_disk':True};br=virtual(e/'SYNTHETIC_FULL_SOURCE_BACKUP.json',backup);gate.update(preflight=pf,source_backup=br)
    policy_path=repo/'NEXT_RUN_POLICY.json'
    def save():policy_path.write_text(json.dumps(policy))
    save();snap=e/(name+'_ADMITTED_POLICY.json')
    def read_with_snapshot(path,digest=None):
        if str(path)==str(snap):
            assert digest==hashlib.sha256(policy_path.read_bytes()).hexdigest();return json.loads(policy_path.read_text())if not state['bad_snapshot']else{}
        return read(path,digest)
    state={'bad_snapshot':False};monkeypatch.setattr(g,'_native_v3_development_read',read_with_snapshot)
    monkeypatch.setattr(sys,'argv',[str(repo/module),'--v3-m5-technical-only-full-train-plan-sha256',digest]+(['--preflight']if preflight else[]))
    for k in list(os.environ):
        if k.startswith(('GX1_NATIVE_','GX1_TRAINER_')):monkeypatch.delenv(k)
    prefix='GX1_NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN';monkeypatch.setenv(prefix,'true');monkeypatch.setenv(prefix+'_PLAN_SHA256',digest)
    for k,v in {'MAX_WALL_SECONDS':12000,'MODEL_MAX_WALL_SECONDS':11970,'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}.items():monkeypatch.setenv('GX1_TRAINER_'+k,str(v))
    monkeypatch.setenv('GX1_POWER_BENCHMARK_SCOPE_JSON','');monkeypatch.setenv('GX1_POWER_BENCHMARK_SCOPE_SHA256','');hardware=[];monkeypatch.setattr(g,'require_guarded_cuda_trainer_execution',lambda:hardware.append(True)or{'guarded':True})
    return dict(repo=repo,plan=plan,canonical=canonical,policy=policy,gate=gate,save=save,proof=proof,q=q,manifest=manifest,backup=backup,state=state,called=hardware,builder_calls=calls,digest=digest,call=lambda:g.require_native_v3_m5_technical_only_full_train_execution(plan_sha256=digest))


@pytest.mark.parametrize('preflight',(False,True))
def test_exact_main_gate_delegates_only_metadata_then_resource_guard(monkeypatch,tmp_path,preflight):
    f=fixture(monkeypatch,tmp_path,preflight);v=f['call']();assert v['lane']=='main'and v['main_fit_authority_granted']is(not preflight)and f['called']==[True]and len(f['builder_calls'])==1


@pytest.mark.parametrize('preflight',(False,True))
@pytest.mark.parametrize('flag',FLAGS)
def test_main_flags_are_exact_with_val_and_exit_closed(monkeypatch,tmp_path,preflight,flag):
    f=fixture(monkeypatch,tmp_path,preflight);f['policy'][flag]=not f['policy'][flag];f['save']()
    with pytest.raises(RuntimeError):f['call']()
    assert not f['called']


@pytest.mark.parametrize('bad',('spent','bool_count','optimizer','main_authority','relaunch','snapshot','backup_disk','coverage','source_sha','canonical','q_status','q_trap','q_bool_zero','q_source','q_flags','known','waiver','source_version','old_open','old_nested_open','argv_extra','wrong_module','python','environment','mixed_env','unknown_env'))
def test_fail_closed_before_hardware_or_neural_work(monkeypatch,tmp_path,bad):
    f=fixture(monkeypatch,tmp_path)
    if bad=='spent':f['gate']['remaining_invocations']=0
    elif bad=='bool_count':f['gate']['remaining_invocations']=True
    elif bad=='optimizer':f['gate']['optimizer_authorized']=False
    elif bad=='main_authority':f['gate']['main_fit_authorized']=False
    elif bad=='relaunch':f['gate']['relaunch_allowed']=True
    elif bad=='snapshot':f['state']['bad_snapshot']=True
    elif bad=='backup_disk':f['backup']['separate_mac_disk']=False
    elif bad=='coverage':f['manifest']['files'].pop()
    elif bad=='source_sha':(f['repo']/next(iter(f['plan']['source_owners']))).write_text('changed')
    elif bad=='canonical':f['canonical']['lane']='technical_tail'
    elif bad=='q_status':f['q']['status']='FAIL'
    elif bad=='q_trap':f['q']['forbidden_attempt_counts']['PT_checkpoint_decodes']=1
    elif bad=='q_bool_zero':f['q']['forbidden_attempt_counts']['PT_checkpoint_decodes']=False
    elif bad=='q_source':f['q']['source_owners']={}
    elif bad=='q_flags':f['q']['all6_flags_false']=False
    elif bad=='known':f['proof']['external_macro_fields_consumed']=57
    elif bad=='waiver':f['proof']['previous_macro_known_by_use_status']='PASS'
    elif bad=='source_version':f['proof']['source_snapshot']={}
    elif bad=='old_open':f['policy']['native_old']={'execution_authorized':True}
    elif bad=='old_nested_open':f['policy']['native_old']={'lane_gates':{'main':{'remaining_invocations':1,'execution_authorized':True}}}
    elif bad=='argv_extra':sys.argv.append('--resume')
    elif bad=='wrong_module':sys.argv[0]=str(f['repo']/'gx1/audit/native_future_state_m5_side_mean_full_tail_v1.py')
    elif bad=='python':monkeypatch.setattr(sys,'executable','/usr/bin/python')
    elif bad=='environment':monkeypatch.setenv('GX1_TRAINER_GPU_MAX_POWER_DRAW_W','251')
    elif bad=='mixed_env':monkeypatch.setenv('GX1_NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL','true')
    elif bad=='unknown_env':monkeypatch.setenv('GX1_NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_EXTRA','true')
    f['save']()
    with pytest.raises((RuntimeError,KeyError,AssertionError)):f['call']()
    assert not f['called']


def test_shell_exact_cli_uses_longer_duration_and_unchanged_caps(monkeypatch,tmp_path):
    f=fixture(monkeypatch,tmp_path);variables,functions,dispatch,_=[x[2]for x in g._V3_M5_TECHNICAL_ONLY_FULL_TRAIN_SHELL_ADDITIONS]
    functions=functions.replace('/home/andre2/GX1_RUNS',str(tmp_path/'runs'));(tmp_path/'runs').mkdir()
    values=dict(REPO_ROOT=str(f['repo']),CANONICAL_TRAINER_PYTHON=str(f['repo']/'.venv/bin/python'),JOB_CLASS='trainer',MEM='20G',SWAP='512M',ATTENDED_SMOKE='false',CUDA_PRODUCER_GUARD='false',POWER_BENCHMARK_SCOPE_JSON='',POWER_BENCHMARK_SCOPE_SHA256='')
    script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in values.items())+variables+functions+'validate_target_command(){\n'+dispatch+'return 88\n}\n'
    argv=[values['CANONICAL_TRAINER_PYTHON'],'-m','gx1.audit.native_future_state_m5_side_mean_full_run_v1','--v3-m5-technical-only-full-train-plan-sha256',f['digest']]
    for args,expected in((argv,0),(argv+['--preflight'],0),(argv+['--resume'],75),(['python',*argv[1:]],75),(argv[:3]+['--v3-m5-technical-only-full-train-plan-sha256='+f['digest']],75)):
        tail='validate_target_command '+' '.join(map(shlex.quote,args))+'\nprintf "%s,%s,%s,%s,%s,%s\\n" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_MEMORY_USED_MIB" "$TRAINER_GPU_MAX_CORE_TEMP_C" "$TRAINER_GPU_MAX_MEMORY_TEMP_C"\n';r=subprocess.run(['bash','-c',script+tail],cwd=f['repo'],capture_output=True,text=True);assert r.returncode==expected,r.stderr
        if expected==0:assert r.stdout.strip()=='12000,11970,250,12288,75,80'


def guard_hashes():
    repo=Path(g.__file__).resolve().parents[2]
    return {n:hashlib.sha256(subprocess.check_output(['git','show',g._V3_M5_TECHNICAL_ONLY_FULL_TRAIN_PARENT+':'+n],cwd=repo)).hexdigest()for n in GUARDS}


def test_main_guard_shell_additions_revert_exactly_to_pre_TA_source():
    proof=g.native_v3_m5_technical_only_full_train_guard_source_bridge(guard_hashes())
    assert proof['old_guard_routes_preserved']and proof['new_MAIN_requires_exact_admission']and set(proof['owners'])==set(GUARDS)


@pytest.mark.parametrize('bad',('hash','old_cap','new_cap'))
def test_guard_bridge_rejects_changed_prior_or_new_resource_cap(monkeypatch,bad):
    h=guard_hashes();repo=Path(g.__file__).resolve().parents[2]
    if bad=='hash':h[GUARDS[0]]='0'*64
    else:
        reader=Path.read_text
        def mutate(p,*a,**kw):
            value=reader(p,*a,**kw)
            if bad=='old_cap'and p==repo/GUARDS[0]:value=value.replace('_MAX_MEMORY_BYTES = 20 * 1024**3','_MAX_MEMORY_BYTES = 21 * 1024**3',1)
            if bad=='new_cap'and p==repo/GUARDS[1]:
                f=g._V3_M5_TECHNICAL_ONLY_FULL_TRAIN_SHELL_ADDITIONS[1][2];value=value.replace(f,f.replace('TRAINER_GPU_MAX_POWER_DRAW_W=250','TRAINER_GPU_MAX_POWER_DRAW_W=251'),1)
            return value
        monkeypatch.setattr(Path,'read_text',mutate)
    with pytest.raises(RuntimeError):g.native_v3_m5_technical_only_full_train_guard_source_bridge(h)
