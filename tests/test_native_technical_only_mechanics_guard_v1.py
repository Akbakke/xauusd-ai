"""Two exact TA mechanics lanes; strict authority, source, scope and caps."""
import copy,hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
import pytest
from gx1.contracts import gx1_capped_execution_v1 as g
from gx1.audit import native_future_state_technical_only_mechanics_v1 as r
from gx1.audit import native_future_state_technical_only_initial_v1 as initial

FLAGS=tuple(r.o.DEV_FLAGS);GUARDS=('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')


def fixture(monkeypatch,tmp_path,scope='reference',preflight=False):
    repo=tmp_path/'repo';repo.mkdir();(repo/'configs/research').mkdir(parents=True);monkeypatch.chdir(repo)
    monkeypatch.setattr(g,'__file__',str(repo/GUARDS[0]));monkeypatch.setattr(sys,'executable',str(repo/'.venv/bin/python'))
    reader=g._native_v3_development_read;values={}
    def virtual(path,value):
        b={'path':str(path),'sha256':hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()}
        values[str(path)]=(b,value);return b
    def read(path,digest=None):
        if str(path)in values:
            b,v=values[str(path)];assert digest is None or digest==b['sha256'];return v
        return reader(path,digest)
    name=r.NAMES[scope];stage=r.STAGES[scope];e=Path('/home/andre2/GX1_RUNS/GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001');module=r.SELF;owners={}
    for n in(*GUARDS,module):
        p=repo/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# source fixture\n');owners[n]=hashlib.sha256(p.read_bytes()).hexdigest()
    dr=virtual(e/'FIXTURE_TA_MECHANICS_DESIGN.json',{'experiment_id':r.EXPERIMENT})
    monkeypatch.setattr(r,'execution_design',lambda scope:dr)
    traps=('CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions')
    q={'status':'PASS_SOURCE_ONLY','design':initial.DESIGN,'source_owners':owners,
        'forbidden_attempt_counts':dict.fromkeys(traps,0),'all6_flags_false':True,'no_plan_ROOT_or_CLAIM_created':True}
    qr=virtual(initial.SOURCE_QUALIFICATION_PATH,q)
    profile={'name':'entry_only_native_xau_technical_mtf_v1','contract_sha256':'7'*64}
    physical={'source_snapshot':{'path':'/TA/SNAPSHOT.json','sha256':'6'*64},'input_binding':{
        'execution_profile':profile,'contract_sha256':'8'*64,'input_normalization_sha256':'9'*64}}
    proof={'status':'PASS_TECHNICAL_ONLY_SCOPE','execution_profile':profile,
        'source_snapshot':physical['source_snapshot'],'input_binding_sha256':'8'*64,
        'normalization_sha256':'9'*64,'TRAIN_rows':354550,'external_macro_fields_consumed':0,
        'GC_consumed':False,'M1_consumed':False,'own_XAU_D1_fields4_native_derived':True,
        'previous_macro_known_by_use_status':'UNKNOWN_PRESERVED_NOT_APPLICABLE_TO_EXCLUDED_FIELDS'}
    sr=virtual(e/'FIXTURE_TA_MECHANICS_SCOPE.json',proof)
    bridge={'producer_commit':g._V3_M5_TECHNICAL_ONLY_MECHANICS_PARENT,
        'owners':{n:{'original_sha256':'1'*64,'current_sha256':owners[n]}for n in GUARDS}}
    plan={'schema_version':r.SCHEMA,'run_id':name,'stage':stage,'lane':scope,
        'output_root':'/home/andre2/GX1_RUNS/'+name,'source_commit':'a'*40,
        'execution':g._native_v3_m5_technical_only_mechanics_execution(),
        'execution_profile':r.PROFILE,'metadata':{'runtime':{'source_commit':'a'*40}},
        'design':dr,'limits':r.operation_limits(scope),'source_owners':owners,'source_qualification':qr,
        'scope_clearance':sr,'physical_metadata':physical,'guard_source_bridge':bridge,
        'inputs':{},'metadata_input_roles':[]}
    canonical=copy.deepcopy(plan);calls=[]
    monkeypatch.setattr(r,'build_plan',lambda lane,runtime,source_commit=None:calls.append((lane,runtime,source_commit))or canonical)
    monkeypatch.setattr(g,'native_v3_m5_technical_only_mechanics_guard_source_bridge',lambda *a,**kw:bridge)
    monkeypatch.setattr(subprocess,'check_output',lambda *a,**kw:'a'*40+'\n')
    path=repo/'configs/research'/(name+'.json');path.write_text(json.dumps(plan));digest=hashlib.sha256(path.read_bytes()).hexdigest();binding={'path':str(path),'sha256':digest}
    policy={k:(not preflight and k in('training_enabled','native_training_enabled'))for k in FLAGS}
    gate={**r.gate(binding,scope,not preflight),'source_preparation_authorized':True,'source_qualification':qr};policy[stage]=gate
    pf=virtual(e/'FIXTURE_TA_MECHANICS_PREFLIGHT.json',{});required=[binding,dr,qr,sr,pf]+[{'path':str(repo/n),'sha256':h}for n,h in owners.items()]
    manifest={'files':required};mr=virtual(e/'FIXTURE_TA_MECHANICS_MANIFEST.json',manifest)
    backup={'run_id':name,'label':'SOURCE','manifest':mr,'manifest_sha256':mr['sha256'],
        'members_verified':len(required),'F_FULLFSYNC':True,'independent_member_readback':True,'separate_mac_disk':True}
    br=virtual(e/'FIXTURE_TA_MECHANICS_SOURCE_BACKUP.json',backup);gate.update(preflight=pf,source_backup=br)
    policy_path=repo/'NEXT_RUN_POLICY.json'
    def save():policy_path.write_text(json.dumps(policy))
    save();state={'bad_snapshot':False};snap=e/(name+'_ADMITTED_POLICY.json')
    def snapshot_read(path,digest=None):
        if str(path)==str(snap):
            assert digest==hashlib.sha256(policy_path.read_bytes()).hexdigest()
            return {}if state['bad_snapshot']else json.loads(policy_path.read_text())
        return read(path,digest)
    monkeypatch.setattr(g,'_native_v3_development_read',snapshot_read)
    monkeypatch.setattr(sys,'argv',[str(repo/module),r.FLAG,digest,'--mode',scope]+(['--preflight']if preflight else[]))
    for k in list(os.environ):
        if k.startswith(('GX1_NATIVE_','GX1_TRAINER_')):monkeypatch.delenv(k)
    prefix='GX1_NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS'
    for k,v in {prefix:'true',prefix+'_PLAN_SHA256':digest,prefix+'_MODE':scope,
                'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}.items():monkeypatch.setenv(k,v)
    caps={'MAX_WALL_SECONDS':1800,'MODEL_MAX_WALL_SECONDS':1770,'ATTENDED_STAGE_REQUIRED':'false',
        'GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,'GPU_MAX_CORE_TEMP_C':75,
        'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,'GPU_MONITOR_INTERVAL_SECONDS':1,
        'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,
        'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    for k,v in caps.items():monkeypatch.setenv('GX1_TRAINER_'+k,str(v))
    hardware=[];monkeypatch.setattr(g,'require_guarded_cuda_trainer_execution',lambda:hardware.append(True)or{'guarded':True})
    return dict(repo=repo,scope=scope,plan=plan,canonical=canonical,policy=policy,gate=gate,save=save,
        q=q,proof=proof,manifest=manifest,backup=backup,state=state,hardware=hardware,calls=calls,
        digest=digest,call=lambda:g.require_native_v3_m5_technical_only_mechanics_execution(plan_sha256=digest,scope=scope))


@pytest.mark.parametrize('scope',r.SCOPES)
@pytest.mark.parametrize('preflight',(False,True))
def test_exact_lanes_grant_only_their_technical_update_authority(monkeypatch,tmp_path,scope,preflight):
    f=fixture(monkeypatch,tmp_path,scope,preflight);v=f['call']()
    assert v['training_authority_granted']is v['optimizer_authority_granted']is(not preflight)
    assert v['main_fit_authority_granted']is False and f['hardware']==[True]and len(f['calls'])==1


@pytest.mark.parametrize('scope',r.SCOPES)
@pytest.mark.parametrize('flag',FLAGS)
def test_exact_two_global_flags_only(monkeypatch,tmp_path,scope,flag):
    f=fixture(monkeypatch,tmp_path,scope);f['policy'][flag]=not f['policy'][flag];f['save']()
    with pytest.raises(RuntimeError):f['call']()
    assert not f['hardware']


@pytest.mark.parametrize('scope',r.SCOPES)
@pytest.mark.parametrize('bad',('spent','bool_count','training','optimizer','main','relaunch','snapshot',
    'backup_disk','coverage','source_sha','canonical','q_status','q_trap','q_bool_zero','q_source',
    'q_flags','scope_macro','scope_GC','scope_M1','own4_missing','old_open','nested_open',
    'argv_extra','wrong_module','python','environment','mixed_env','unknown_env','mode_env'))
def test_fail_closed_before_hardware_or_model(monkeypatch,tmp_path,scope,bad):
    f=fixture(monkeypatch,tmp_path,scope)
    if bad=='spent':f['gate']['remaining_invocations']=0
    elif bad=='bool_count':f['gate']['remaining_invocations']=True
    elif bad=='training':f['gate']['training_authorized']=False
    elif bad=='optimizer':f['gate']['optimizer_authorized']=False
    elif bad=='main':f['gate']['main_fit_authorized']=True
    elif bad=='relaunch':f['gate']['relaunch_allowed']=True
    elif bad=='snapshot':f['state']['bad_snapshot']=True
    elif bad=='backup_disk':f['backup']['separate_mac_disk']=False
    elif bad=='coverage':f['manifest']['files'].pop()
    elif bad=='source_sha':(f['repo']/next(iter(f['plan']['source_owners']))).write_text('changed')
    elif bad=='canonical':f['canonical']['execution_profile']='macro'
    elif bad=='q_status':f['q']['status']='FAIL'
    elif bad=='q_trap':f['q']['forbidden_attempt_counts']['PT_checkpoint_decodes']=1
    elif bad=='q_bool_zero':f['q']['forbidden_attempt_counts']['PT_checkpoint_decodes']=False
    elif bad=='q_source':f['q']['source_owners']={}
    elif bad=='q_flags':f['q']['all6_flags_false']=False
    elif bad=='scope_macro':f['proof']['external_macro_fields_consumed']=1
    elif bad=='scope_GC':f['proof']['GC_consumed']=True
    elif bad=='scope_M1':f['proof']['M1_consumed']=True
    elif bad=='own4_missing':f['proof']['own_XAU_D1_fields4_native_derived']=False
    elif bad=='old_open':f['policy']['native_old']={'execution_authorized':True}
    elif bad=='nested_open':f['policy']['native_old']={'lane_gates':{'main':{'remaining_invocations':1,'execution_authorized':True}}}
    elif bad=='argv_extra':sys.argv.append('--fit')
    elif bad=='wrong_module':sys.argv[0]=str(f['repo']/'gx1/audit/native_future_state_m5_side_mean_full_run_v1.py')
    elif bad=='python':monkeypatch.setattr(sys,'executable','/usr/bin/python')
    elif bad=='environment':monkeypatch.setenv('GX1_TRAINER_GPU_MAX_POWER_DRAW_W','251')
    elif bad=='mixed_env':monkeypatch.setenv('GX1_NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN','true')
    elif bad=='unknown_env':monkeypatch.setenv('GX1_NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS_EXTRA','true')
    elif bad=='mode_env':monkeypatch.setenv('GX1_NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS_MODE','wrong')
    f['save']()
    with pytest.raises((RuntimeError,KeyError,AssertionError,ValueError)):f['call']()
    assert not f['hardware']


def test_shell_uses_two_exact_modes_and_existing_strict_caps(monkeypatch,tmp_path):
    f=fixture(monkeypatch,tmp_path);variables,functions,dispatch,_=[x[2]for x in g._V3_M5_TECHNICAL_ONLY_MECHANICS_SHELL_ADDITIONS]
    functions=functions.replace('/home/andre2/GX1_RUNS',str(tmp_path/'runs'));(tmp_path/'runs').mkdir()
    values=dict(REPO_ROOT=str(f['repo']),CANONICAL_TRAINER_PYTHON=str(f['repo']/'.venv/bin/python'),
        JOB_CLASS='trainer',MEM='20G',SWAP='512M',ATTENDED_SMOKE='false',CUDA_PRODUCER_GUARD='false',
        POWER_BENCHMARK_SCOPE_JSON='',POWER_BENCHMARK_SCOPE_SHA256='')
    script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in values.items())+variables+functions+'validate_target_command(){\n'+dispatch+'return 88\n}\n'
    argv=[values['CANONICAL_TRAINER_PYTHON'],'-m','gx1.audit.native_future_state_technical_only_mechanics_v1',r.FLAG,f['digest'],'--mode','reference']
    for args,expected in((argv,0),(argv+['--preflight'],0),(argv+['--fit'],75),
                          (['python',*argv[1:]],75),(argv[:-1]+['other'],75)):
        tail='validate_target_command '+' '.join(map(shlex.quote,args))+'\nprintf "%s,%s,%s,%s,%s,%s\\n" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_MEMORY_USED_MIB" "$TRAINER_GPU_MAX_CORE_TEMP_C" "$TRAINER_GPU_MAX_MEMORY_TEMP_C"\n'
        result=subprocess.run(['bash','-c',script+tail],cwd=f['repo'],capture_output=True,text=True)
        assert result.returncode==expected,result.stderr
        if expected==0:assert result.stdout.strip()=='1800,1770,250,12288,75,80'


def test_three_TA_additions_project_to_unchanged_previous_guards():
    repo=Path(g.__file__).resolve().parents[2]
    hashes={n:hashlib.sha256(subprocess.check_output(['git','show',g._V3_M5_TECHNICAL_ONLY_MECHANICS_PARENT+':'+n],cwd=repo)).hexdigest()for n in GUARDS}
    proof=g.native_v3_m5_technical_only_mechanics_guard_source_bridge(hashes)
    assert proof['old_guard_routes_preserved']and proof['new_mechanics_requires_exact_admission']
