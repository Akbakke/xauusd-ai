"""Own216→432 guard wiring; synthetic metadata/files, no NN or payloads."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from gx1.contracts import gx1_capped_execution_v1 as g

_spec=importlib.util.spec_from_file_location('gx1_passing_m5_recovery_guard',Path(__file__).with_name('test_native_m5_side_mean_fit216_recovery_guard_v1.py'))
_base=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_base)
OWNERS=_base.OWNERS
FLAGS=_base.FLAGS
ENGINE=_base.ENGINE
NEW=('gx1/audit/native_future_state_m5_side_mean_pass2_v1.py','tests/test_native_m5_side_mean_pass2_v1.py','tests/test_native_m5_side_mean_pass2_guard_v1.py')
PROOF_KEYS=('trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores')


def seal(value):return {**value,'contract_sha256':hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()}


def fixture(monkeypatch,tmp_path,preflight=False,bad=None):
    f=_base.fixture(monkeypatch,tmp_path,preflight=True);repo,runs=f['repo'],f['runs'];evidence=runs/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001';reader=g._native_v3_development_read;parent=copy.deepcopy(f['plan']);parent_ref=dict(path=str(repo/'configs/research/NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_003.json'),sha256='c160e08ba7f09d87fe7553929939c28525e7c54ae7ec97468782ba3913f09328');oldowners=copy.deepcopy(parent['source_owners']);owners=copy.deepcopy(oldowners);anchored={n:(repo/n).read_bytes()for n in oldowners}
    for n in NEW:
        p=repo/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic PASS2 owner\n');owners[n]=hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(oldowners)==116 and len(owners)==119
    monkeypatch.setattr(subprocess,'check_output',lambda argv,**kw:anchored[argv[2].split(':',1)[1]]if argv[:2]==['git','show']else'a'*40+'\n')
    def pub(name,value):
        p=evidence/name;p.write_text(json.dumps(value));return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    def backup(name,required,inventory,run_id,label,count=None):
        files={v['path']:v for v in required+[dict(path=str(repo/n),sha256=h)for n,h in inventory.items()]}
        for i in range(0 if count is None else count-len(files)):
            path=str(evidence/(name+'_extra_%03d.json'%i));files[path]=dict(path=path,sha256=hashlib.sha256(path.encode()).hexdigest())
        manifest=dict(files=list(files.values()));mr=pub(name+'_manifest.json',manifest);value=dict(run_id=run_id,label=label,members_verified=len(files),manifest=mr,manifest_sha256=mr['sha256'],F_FULLFSYNC=True,independent_member_readback=True,separate_mac_disk=True,candidate_checkpoint_produced=label=='FINAL');return pub(name+'.json',value),value,mr,manifest
    # Complete explicit vectors; inherited structural fixtures intentionally lack pass hashes.
    prefix=copy.deepcopy(parent['schedule']);prefix.pop('contract_sha256',None);prefix.update(raw_permutation_state_sha256_by_pass=['1'*64],actual_sorted_partition_stream_state_sha256_by_pass=['2'*64]);parent['schedule']=seal(prefix);parent['metadata']['trajectory']['schedule']=copy.deepcopy(parent['schedule']);parent['metadata']['trajectory']=seal({k:v for k,v in parent['metadata']['trajectory'].items()if k!='contract_sha256'})
    tail=copy.deepcopy(parent['schedule']['cohort_takes']);tail[111],tail[212]=tail[212],tail[111];tailrows=list(map(len,tail));tailhash=[hashlib.sha256(json.dumps(v).encode()).hexdigest()for v in tail]
    original_schedule=copy.deepcopy(prefix)
    for k,values in [('cohort_takes',tail),('logical_step_rows',tailrows),('cohort_take_state_sha256_by_logical_batch',tailhash),('update_flags',[True]*216)]:original_schedule[k]+=copy.deepcopy(values)
    for k in('raw_permutation_state_sha256_by_pass','actual_sorted_partition_stream_state_sha256_by_pass'):original_schedule[k].append('3'*64)
    original_schedule.update(logical_batches=432,optimizer_updates=432,passes=2);original_schedule=seal(original_schedule);original_ref=pub('PASS2_ORIGINAL432_PLAN.json',{});original=dict(lane='fit',schedule=original_schedule);matched_ref=pub('PASS2_ORIGINAL_SCORE.json',dict(phase='PASS2',rows=20727));original_result=dict(status='COMPLETE_V3_ISSUE_MIX_FIT',plan=original_ref,report=dict(scores={'PASS2':matched_ref}));original_result_ref=pub('PASS2_ORIGINAL_RESULT.json',original_result);original_terminal_ref=pub('PASS2_ORIGINAL_TERMINAL.json',dict(status='COMPLETE',exit_code=0,plan=original_ref,result=original_result_ref))
    receipt=dict(schema_version='gx1_native_future_state_training_checkpoint_receipt_v1',original_plan=parent_ref,execution_plan=parent_ref,producer_lane='fit',logical_cursor=216,optimizer_updates=216,trajectory_sha256=parent['metadata']['trajectory']['contract_sha256'],checkpoint=dict(path=str(runs/'NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_003/FINAL216.pt'),sha256='4'*64),proof=dict.fromkeys(PROOF_KEYS,'b'*64));receipt_ref=pub('PASS2_PARENT_FINAL216_RECEIPT.json',receipt);claim_ref=pub('PASS2_PARENT_CLAIM.json',dict(plan=parent_ref,remaining_invocations=0,relaunch_allowed=False,process_identity=dict(pid=99999997,start_ticks=3,boot_id='synthetic')));state=dict(status='PASS',final_full10_proof=copy.deepcopy(receipt['proof']),model_optimizer_RNG_reloaded_as_cleanup=False);state_ref=pub('PASS2_PARENT_STATE.json',state);parent_score=pub('PASS2_PARENT_SCORE_WRAPPER.json',dict(actual_phase='FINAL216'));parent_numeric=pub('PASS2_PARENT_NUMERIC_SCORE.json',dict(phase='PASS1'));comparison_ref=pub('PASS2_PARENT_COMPARISON.json',{});report=dict(checkpoint_receipts={'216':receipt_ref},counts=g._native_v3_m5_side_mean_fit216_recovery_limits(),full_final_state_proof=copy.deepcopy(receipt['proof']),state_invariants=state_ref,final_score=parent_score,numeric_owner_score=parent_numeric);result=dict(status='COMPLETE_V3_M5_SIDE_MEAN_FIT216_RECOVERY',error=None,plan=parent_ref,claim=claim_ref,bookends=dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'),True),report=report);result_ref=pub('PASS2_PARENT_RESULT.json',result);terminal=dict(status='COMPLETE',exit_code=0,plan=parent_ref,claim=claim_ref,result=result_ref,remaining_invocations=0,relaunch_allowed=False);terminal_ref=pub('PASS2_PARENT_TERMINAL.json',terminal);acceptance=dict(status='COMPLETE',plan=parent_ref,claim=claim_ref,result=result_ref,terminal=terminal_ref,actual_process_gone=True,all_bookends_pass=True,hardware_guard_accepted=True);acceptance_ref=pub('PASS2_PARENT_ACCEPTANCE.json',acceptance);review_ref=pub('PASS2_PARENT_REVIEW.json',{})
    basis=dict(completed_own216_plan=parent_ref,completed_own216_result=result_ref,completed_own216_terminal=terminal_ref,completed_own216_acceptance=acceptance_ref,completed_own216_actual_review=review_ref,completed_own216_FINAL_receipt=receipt_ref,completed_own216_FINAL_checkpoint=receipt['checkpoint'],own216_numeric_score=parent_numeric,own216_comparison=comparison_ref,original432_plan=original_ref,original432_result=original_result_ref,original432_terminal=original_terminal_ref,matched_original_PASS2=matched_ref)
    required=[v for k,v in basis.items()if k.startswith('completed_own216_')]+[parent_numeric,comparison_ref,claim_ref,state_ref,parent_score];bref,bval,bmr,bmanifest=backup('PASS2_PARENT_FINAL_BACKUP',required,oldowners,'NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_003','FINAL',447);basis['completed_own216_FINAL_backup']=bref
    design_ref=dict(path=str(evidence/'V3_M5_SIDE_MEAN_PASS2_DESIGN_20261128_002.json'),sha256='007d238ae896a1da2aa8b8c18f55c32fb3751b013331418f9236d65c3fbd024e');recipe=copy.deepcopy(parent['recipe']);recipe['passes']=2;design=dict(schema_version='gx1_v3_m5_side_mean_pass2_design_v1',experiment_id=g._V3_M5_SIDE_MEAN_PASS2_NAME,stage=g._V3_M5_SIDE_MEAN_PASS2_STAGE,basis=basis,scope=dict(starting_global_cursor=216,locked_final_global_cursor=432),execution=g._native_v3_development_execution('warm'),model_contract=copy.deepcopy(parent['model_contract']),physical_input_identity=copy.deepcopy(parent['physical_input_identity']),training_objective='M5_side_mean',training_objective_contract=copy.deepcopy(parent['training_objective_contract']),legacy_prior_and_score_objective_contract=copy.deepcopy(parent['legacy_prior_and_score_objective_contract']),recipe=recipe,limits=g._native_v3_m5_side_mean_pass2_limits(),order=dict(original432_schedule_sha256=original_schedule['contract_sha256'],parent216_schedule_sha256=parent['schedule']['contract_sha256'],exact_source_take_indices_appended=[216,431],suffix_take_state_sha256=tailhash,short_global_take_indices=[428]))
    child=copy.deepcopy(parent['schedule']);child.pop('contract_sha256')
    for k in('cohort_takes','logical_step_rows','cohort_take_state_sha256_by_logical_batch','update_flags'):child[k]+=copy.deepcopy(original_schedule[k][216:432])
    for k in('raw_permutation_state_sha256_by_pass','actual_sorted_partition_stream_state_sha256_by_pass'):child[k].append(original_schedule[k][1])
    child.update(schema_version='gx1_native_v3_fixed_continuation_schedule_v1',logical_batches=432,optimizer_updates=432,passes=2,skipped_batches=0,original_prefix_schedule_sha256=parent['schedule']['contract_sha256'],original_take_indices_appended=list(range(216,432)),order_mode='repeat_locked_original_second_pass_once');child=seal(child);runtime=copy.deepcopy(parent['metadata']['runtime']);trajectory=copy.deepcopy(parent['metadata']['trajectory']);trajectory.pop('contract_sha256');trajectory.update(schema_version='gx1_v3_m5_side_mean_pass2_trajectory_v1',design=design_ref,recipe=recipe,schedule=child,source_owners=owners,runtime_compatibility={k:runtime[k]for k in('gpu','library_versions')},original_prefix_trajectory_sha256=parent['metadata']['trajectory']['contract_sha256'],fixed_continuation_design=design_ref);trajectory=seal(trajectory);bridge=dict(producer_commit=g._V3_M5_SIDE_MEAN_PASS2_PARENT,owners={n:dict(original_sha256='f'*64,current_sha256=owners[n])for n in(*OWNERS,ENGINE)})
    plan=copy.deepcopy(parent);plan.update(schema_version='gx1_native_v3_m5_side_mean_pass2_plan_v1',stage=g._V3_M5_SIDE_MEAN_PASS2_STAGE,source_commit='a'*40,source_owners=copy.deepcopy(owners),source_reference_plan=parent_ref,parent_plan=parent_ref,parent_receipt=receipt_ref,parent_checkpoint=receipt['checkpoint'],parent_score=parent_score,parent_numeric_score=parent_numeric,original_producer_plan=original_ref,matched_original_PASS2=matched_ref,design=design_ref,guard_source_bridge=bridge,output_root=str(runs/g._V3_M5_SIDE_MEAN_PASS2_NAME),scope=design['scope'],recipe=copy.deepcopy(recipe),schedule=child,actual_phase='FINAL432',numeric_owner_phase='PASS2',starting_cursor=216,ending_cursor=432,checkpoint_cursors=[432,432],checkpoint_names=['PRE_EVAL432.pt','FINAL432.pt'],observer_enabled=True,limits=g._native_v3_m5_side_mean_pass2_limits(),execution=g._native_v3_development_execution('warm'),execution_profile=g._V3_M5_SIDE_MEAN_PASS2_PROFILE);plan['metadata'].update(parent_plan=parent_ref,parent_receipt=copy.deepcopy(receipt),trajectory=trajectory);plan['inputs'].update({'m5_side_mean_pass2_'+k:v for k,v in basis.items()});plan['inputs']['m5_side_mean_pass2_design']=design_ref
    if bad=='schema':plan['schema_version']='old'
    if bad=='root':plan['output_root']=parent['output_root']
    if bad=='profile':plan['execution_profile']='old'
    if bad=='start':plan['starting_cursor']=0
    if bad=='bool_cursor':plan['ending_cursor']=True
    if bad=='limits':plan['limits']['checkpoint_loads']=0
    if bad=='bool_counter':plan['limits']['checkpoint_loads']=True
    if bad=='extra_update':plan['limits']['optimizer_steps']=217
    if bad=='CP217':plan['checkpoint_cursors']=[217,432]
    if bad=='CPnames':plan['checkpoint_names']=['FINAL432.pt']
    if bad=='hook':plan['pre_eval_checkpoint_enabled']=False
    if bad=='phase':plan['numeric_owner_phase']='PASS1'
    if bad=='recipe':plan['recipe']['optimizer']['lr']=.1
    if bad=='model':plan['model_contract']={}
    if bad=='takes':plan['schedule']['cohort_takes'][216][0]+=1
    if bad=='trajectory':plan['metadata']['trajectory']['original_prefix_trajectory_sha256']='0'*64
    if bad=='metadata':plan['metadata']['original']={}
    if bad=='input':plan['inputs']['target_arrays']={}
    if bad=='extra_input':plan['inputs']['arbitrary']={}
    if bad=='owner':plan['source_owners'][NEW[0]]='0'*64
    if bad=='bridge':plan['guard_source_bridge']={**bridge,'extra':True}
    if bad=='parent_failed':result['status']='FAILED_CONSUMED'
    if bad=='parent_cursor':receipt['logical_cursor']=432
    if bad=='parent_producer':receipt['original_plan']=original_ref
    if bad=='parent_proof':receipt['proof'].pop('rng_state')
    if bad=='parent_state':state['status']='FAILED'
    if bad=='parent_backup':bval['F_FULLFSYNC']=False
    if bad=='parent_coverage':bmanifest['files']=[v for v in bmanifest['files']if v!=receipt['checkpoint']]
    if bad=='original_score':original_result['report']['scores']['PASS2']=parent_numeric
    if bad=='original_phase_only':original.pop('lane');original['phase']='fit'
    path=repo/'configs/research'/(g._V3_M5_SIDE_MEAN_PASS2_NAME+'.json');path.write_text(json.dumps(plan));digest=hashlib.sha256(path.read_bytes()).hexdigest();binding=dict(path=str(path),sha256=digest);output=runs/g._V3_M5_SIDE_MEAN_PASS2_NAME;pp=repo/'NEXT_RUN_POLICY.json';policy=json.loads(pp.read_text());oldgate=policy[parent['stage']];oldgate.update(status='CLOSED_CONSUMED_COMPLETE',plan=parent_ref,acceptance=acceptance_ref,final_backup=bref,execution_authorized=False,training_authorized=False,optimizer_authorized=False,remaining_invocations=0,relaunch_allowed=False)
    for k in FLAGS:policy[k]=not preflight and k in FLAGS[:2]
    gate=dict(status='PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_PASS2',plan=binding,design=design_ref,source_preparation_authorized=True,execution_authorized=not preflight,training_authorized=not preflight,optimizer_authorized=not preflight,remaining_invocations=int(not preflight),relaunch_allowed=False,test_authorized=False,spending_authorized=False);qref=pub('PASS2_Q.json',{});pfref=pub('PASS2_PREFLIGHT.json',{});sref,sv,_,_=backup('PASS2_OWN_SOURCE',[binding,design_ref,qref,pfref],owners,g._V3_M5_SIDE_MEAN_PASS2_NAME,'SOURCE');gate.update(source_qualification=qref,preflight=pfref,source_backup=sref);policy[g._V3_M5_SIDE_MEAN_PASS2_STAGE]=gate
    if bad=='spent':gate['remaining_invocations']=0
    if bad=='bool_gate':gate['remaining_invocations']=True
    if bad=='optimizer':gate['optimizer_authorized']=False
    if bad=='old_open':oldgate['execution_authorized']=True
    if bad=='source_backup':sv['separate_mac_disk']=False
    pp.write_text(json.dumps(policy))
    if not preflight:(evidence/'V3_M5_SIDE_MEAN_PASS2_ADMITTED_POLICY_20261128_002.json').write_bytes(b'{}'if bad=='snapshot'else pp.read_bytes())
    if bad=='existing':output.mkdir()
    mapped=[(parent_ref,parent),(design_ref,design),(result_ref,result),(terminal_ref,terminal),(acceptance_ref,acceptance),(receipt_ref,receipt),(state_ref,state),(bref,bval),(bmr,bmanifest),(original_ref,original),(original_result_ref,original_result),(sref,sv)]
    def adapted(path,sha=None):
        for ref,value in mapped:
            if str(path)==ref['path']:assert sha==ref['sha256'];return value
        return reader(path,sha)
    monkeypatch.setattr(g,'_native_v3_development_read',adapted);monkeypatch.setattr(g,'_native_v3_m5_side_mean_pass2_source_reference',lambda:(parent_ref,parent));monkeypatch.setattr(g,'native_v3_m5_side_mean_pass2_guard_source_bridge',lambda*a,**kw:bridge);stopped=[]
    def dead(identity):
        stopped.append(identity)
        if bad=='parent_alive':raise RuntimeError('parent alive')
    monkeypatch.setattr(g,'_native_v3_m5_side_mean_cold_parent_stopped',dead);argv=[str(repo/NEW[0]),'--v3-m5-side-mean-pass2-plan-sha256',digest]+(['--preflight']if preflight else[])
    if bad=='argv':argv+=['--epochs','1']
    monkeypatch.setattr(sys,'argv',argv)
    for k in list(os.environ):
        if k.startswith('GX1_NATIVE_'):monkeypatch.delenv(k)
    env=dict(GX1_NATIVE_V3_M5_SIDE_MEAN_PASS2='true',GX1_NATIVE_V3_M5_SIDE_MEAN_PASS2_PLAN_SHA256=digest,GX1_TRAINER_MAX_WALL_SECONDS='1800',GX1_TRAINER_MODEL_MAX_WALL_SECONDS='1770')
    if bad=='env':env['GX1_TRAINER_GPU_MAX_POWER_DRAW_W']='251'
    if bad=='legacy_env':env['GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY']='true'
    if bad=='unknown_env':env['GX1_NATIVE_V3_M5_SIDE_MEAN_PASS2_EXTRA']='true'
    for k,v in env.items():monkeypatch.setenv(k,v)
    return dict(f,plan=plan,path=path,digest=digest,output=output,stopped=stopped,call=lambda:g.require_native_v3_m5_side_mean_pass2_execution(plan_sha256=digest))


@pytest.mark.parametrize('preflight',(False,True))
def test_own_parent216_and_exact_pass2_admission(monkeypatch,tmp_path,preflight):
    f=fixture(monkeypatch,tmp_path,preflight);proof=f['call']();assert proof['preflight']is preflight and proof['optimizer_authority_granted']is proof['training_authority_granted']is(not preflight)
    assert proof['main_fit_authority_granted']is False and f['called']==['cuda']and len(f['stopped'])==1 and not f['output'].exists()


def test_original432_phase_only_is_not_the_actual_lane_schema(monkeypatch,tmp_path):
    f=fixture(monkeypatch,tmp_path,bad='original_phase_only')
    with pytest.raises(RuntimeError,match='AUTHENTIC_ORIGINAL432_SCORE'):f['call']()
    assert not f['called']


@pytest.mark.parametrize('preflight',(False,True))
@pytest.mark.parametrize('flag',FLAGS)
def test_all_global_flags_remain_exact(monkeypatch,tmp_path,preflight,flag):
    f=fixture(monkeypatch,tmp_path,preflight);pp=f['repo']/'NEXT_RUN_POLICY.json';v=json.loads(pp.read_text());v[flag]=not v[flag];pp.write_text(json.dumps(v))
    with pytest.raises(RuntimeError):f['call']()
    assert not f['called']


@pytest.mark.parametrize('bad',('schema','root','profile','start','bool_cursor','limits','bool_counter','extra_update','CP217','CPnames','hook','phase','recipe','model','takes','trajectory','metadata','input','extra_input','owner','bridge','parent_failed','parent_cursor','parent_producer','parent_proof','parent_state','parent_backup','parent_coverage','original_score','spent','bool_gate','optimizer','old_open','source_backup','snapshot','existing','parent_alive','argv','env','legacy_env','unknown_env'))
def test_changed_parent_scope_or_authority_fails_closed(monkeypatch,tmp_path,bad):
    f=fixture(monkeypatch,tmp_path,bad=bad)
    with pytest.raises((RuntimeError,KeyError)):f['call']()
    assert not f['called']


def test_exact_shell_new_module_flag_and_unchanged_caps(monkeypatch,tmp_path):
    f=fixture(monkeypatch,tmp_path);vars,functions,dispatch,_=[x[2]for x in g._V3_M5_SIDE_MEAN_PASS2_SHELL_ADDITIONS];functions=functions.replace('/home/andre2/GX1_RUNS',str(f['runs']));assert '--v3-m5-side-mean-pass2-plan-sha256'in functions+dispatch and 'gx1.audit.native_future_state_m5_side_mean_pass2_v1'in functions
    state=dict(REPO_ROOT=str(f['repo']),CANONICAL_TRAINER_PYTHON=str(f['repo']/'.venv/bin/python'),JOB_CLASS='trainer',MEM='20G',SWAP='512M',ATTENDED_SMOKE='false',CUDA_PRODUCER_GUARD='false',POWER_BENCHMARK_SCOPE_JSON='',POWER_BENCHMARK_SCOPE_SHA256='');script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in state.items())+vars+functions+'validate_target_command(){\n'+dispatch+'return 88\n}\n';base=[state['CANONICAL_TRAINER_PYTHON'],'-m','gx1.audit.native_future_state_m5_side_mean_pass2_v1','--v3-m5-side-mean-pass2-plan-sha256',f['digest']]
    for argv,expected in((base,0),(base+['--preflight'],0),(base+['--resume'],75),(['python',*base[1:]],75),(base[:3]+['--v3-m5-side-mean-pass2-plan-sha256='+f['digest']],75)):
        tail='validate_target_command '+' '.join(map(shlex.quote,argv))+'\nprintf "%s,%s,%s,%s\\n" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_MEMORY_USED_MIB"\n';r=subprocess.run(['bash','-c',script+tail],cwd=f['repo'],capture_output=True,text=True);assert r.returncode==expected,r.stderr
        if expected==0:assert r.stdout.strip()=='1800,1770,250,12288'


def hashes():
    repo=Path(g.__file__).resolve().parents[2];return {n:hashlib.sha256(subprocess.check_output(['git','show',g._V3_M5_SIDE_MEAN_PASS2_PARENT+':'+n],cwd=repo)).hexdigest()for n in(*OWNERS,ENGINE)}


def test_exact_three_file_projection_preserves116_parent_sources():
    v=g.native_v3_m5_side_mean_pass2_guard_source_bridge(hashes());assert len(v['old_116_source_owner_reference_sha256'])==116 and len(v['old_113_source_owners_byte_unchanged'])==113
    assert v['engine_pass2_projection']['raw_reversion_exact']and v['engine_pass2_projection']['AST_reversion_exact']


@pytest.mark.parametrize('bad',('hash','old_cap','new_cap','engine','numeric'))
def test_bridge_rejects_any_extra_operational_or_numerical_change(monkeypatch,bad):
    h=hashes();repo=Path(g.__file__).resolve().parents[2]
    if bad=='hash':h[ENGINE]='0'*64
    elif bad=='numeric':
        read=Path.read_bytes;target=repo/'gx1/contracts/market_state_ta_integrated_objective_v1.py';monkeypatch.setattr(Path,'read_bytes',lambda p,*a,**kw:read(p,*a,**kw)+(b'\n# mutation\n'if p==target else b''))
    else:
        read=Path.read_text
        def mutate(p,*a,**kw):
            s=read(p,*a,**kw)
            if p==repo/OWNERS[0]and bad=='old_cap':s=s.replace('_MAX_MEMORY_BYTES = 20 * 1024**3','_MAX_MEMORY_BYTES = 21 * 1024**3',1)
            if p==repo/OWNERS[1]and bad=='new_cap':
                fragment=g._V3_M5_SIDE_MEAN_PASS2_SHELL_ADDITIONS[1][2];s=s.replace(fragment,fragment.replace('TRAINER_GPU_MAX_POWER_DRAW_W=250','TRAINER_GPU_MAX_POWER_DRAW_W=251'),1)
            if p==repo/ENGINE and bad=='engine':s=s.replace('optimizer=torch.optim.AdamW','optimizer=torch.optim.SGD',1)
            return s
        monkeypatch.setattr(Path,'read_text',mutate)
    with pytest.raises(RuntimeError):g.native_v3_m5_side_mean_pass2_guard_source_bridge(h)
