"""Fresh002 admission and exact operational-hook source projection; JSON/fake files only."""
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

_spec=importlib.util.spec_from_file_location('gx1_passing_m5_fit216_guard_fixtures',Path(__file__).with_name('test_native_m5_side_mean_fit216_guard_v1.py'))
_base=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
OWNERS=_base.OWNERS
FLAGS=_base.FLAGS
ENGINE='gx1/audit/native_future_state_m5_side_mean_fit216_v1.py'
CHANGED=(*OWNERS,ENGINE)
NEW=('gx1/audit/native_future_state_m5_side_mean_fit216_recovery_v1.py','tests/test_native_m5_side_mean_fit216_recovery_v1.py','tests/test_native_m5_side_mean_fit216_recovery_guard_v1.py')


def fixture(monkeypatch,tmp_path,preflight=False,bad=None):
    f=_base.fixture(monkeypatch,tmp_path,preflight=True);repo,runs=f['repo'],f['runs'];evidence=runs/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001';reader=g._native_v3_development_read;source=copy.deepcopy(f['plan']);source['source_commit']=g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_PARENT;old_ref=dict(path=str(repo/'configs/research/NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_001.json'),sha256='5182a1f8e5f0d1d6aeebe02a01276d2a213122755732a66864021066b4dbbe6a');old_design=copy.deepcopy(reader(source['design']['path'],source['design']['sha256']));old_owners=dict(source['source_owners']);anchored={n:(repo/n).read_bytes()for n in old_owners};owners=dict(old_owners)
    for name in NEW:
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic recovery002 owner\n');owners[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(old_owners)==113 and len(owners)==116
    def command(argv,**kwargs):return anchored[argv[2].split(':',1)[1]]if argv[:2]==['git','show']else'a'*40+'\n'
    monkeypatch.setattr(subprocess,'check_output',command)
    def publish(name,value):
        p=evidence/name;p.write_text(json.dumps(value));return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    def backup(name,required,inventory,run_id,label,count=None):
        files={v['path']:v for v in required+[dict(path=str(repo/n),sha256=d)for n,d in inventory.items()]}
        if count is not None:
            for i in range(count-len(files)):
                path=str(evidence/(name+'_EXTRA_%03d.json'%i));files[path]=dict(path=path,sha256=hashlib.sha256(path.encode()).hexdigest())
        manifest=dict(files=list(files.values()));mr=publish(name+'_MANIFEST.json',manifest);value=dict(run_id=run_id,label=label,F_FULLFSYNC=True,separate_mac_disk=True,independent_member_readback=True,members_verified=len(files),manifest=mr,manifest_sha256=mr['sha256'],candidate_checkpoint_produced=False);return publish(name+'.json',value),value,mr,manifest
    basis=copy.deepcopy(old_design['basis']);basis['fit216_design001']=source['design'];basis['consumed001_plan']=old_ref;claim=dict(plan=old_ref,remaining_invocations=0,relaunch_allowed=False,process_identity=dict(pid=99999999,start_ticks=1,boot_id='synthetic'));claim_ref=publish('RECOVERY_FAILED001_CLAIM.json',claim);counts=g._native_v3_m5_side_mean_fit216_limits();counts.update(model_forwards=231,backbone_forwards=230,readout_forwards=230,scoring_forwards=0,checkpoint_prepublication_loads=0,checkpoint_readbacks=0,checkpoint_receipt_writes=0,checkpoint_writes=0,logit_archive_readbacks=0,logit_archive_writes=0);state=dict(status='FAILED_CONSUMED',counts=copy.deepcopy(counts),model_optimizer_RNG_reloaded_as_cleanup=False,final_full10_proof=None,checks=dict(all216_step_outside_checks=True,completed=False));state_ref=publish('RECOVERY_FAILED001_STATE.json',state);obs_ref=publish('RECOVERY_FAILED001_OBS.json',dict(reports=[],actual_start='INITIAL',actual_end='FINAL216'));stream_ref=publish('RECOVERY_FAILED001_STREAM.json',dict(schema_version='gx1_v3_issue_mix_physical_stream_v1'))
    result=dict(status='FAILED_CONSUMED',report=None,plan=old_ref,claim=claim_ref,bookends=dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'),True));result_ref=publish('RECOVERY_FAILED001_RESULT.json',result);terminal=dict(status='FAILED_CONSUMED',exit_code=1,plan=old_ref,claim=claim_ref,result=result_ref,remaining_invocations=0,relaunch_allowed=False);terminal_ref=publish('RECOVERY_FAILED001_TERMINAL.json',terminal);acceptance=dict(status='FAILED_CONSUMED',plan=old_ref,result=result_ref,terminal=terminal_ref,claim=claim_ref,actual_process_gone=True,all_bookends_pass=True,hardware_guard_accepted=False);acceptance_ref=publish('RECOVERY_FAILED001_ACCEPTANCE.json',acceptance);witness=dict(schema_version='gx1_host_maintenance_witness_v1',maintenance_active=True);witness_ref=publish('RECOVERY_FAILED001_WITNESS.json',witness);actual=dict(status='CONSUMED_HOST_MAINTENANCE_NO_FINAL_SCORE',plan=old_ref,completed_training_updates=216,actual_counts=copy.deepcopy(counts),final_checkpoint_produced=False,final_logits_or_score_produced=False,trained_full10_available=False,recorded_stop_reason='host_maintenance_active');actual_ref=publish('RECOVERY_FAILED001_ACTUAL_REVIEW.json',actual)
    basis.update(consumed001_claim=claim_ref,consumed001_result=result_ref,consumed001_terminal=terminal_ref,consumed001_acceptance=acceptance_ref,consumed001_state=state_ref,consumed001_observations=obs_ref,consumed001_stream=stream_ref,consumed001_actual_review=actual_ref,consumed001_host_witness=witness_ref)
    required=[basis[k]for k in('consumed001_plan','consumed001_result','consumed001_terminal','consumed001_claim','consumed001_acceptance','consumed001_actual_review','consumed001_state','consumed001_observations','consumed001_stream','consumed001_host_witness')];fb_ref,fb,fm_ref,fm=backup('RECOVERY_FAILED001_FINAL',required,old_owners,g._V3_M5_SIDE_MEAN_FIT216_NAME,'FINAL',415);basis['consumed001_final_backup']=fb_ref;binding_receipt=dict(status='FAILED_ATTEMPT_PRESERVED',preservation_verification='PASS',plan=old_ref,result=result_ref,terminal=terminal_ref,acceptance=acceptance_ref,actual_review=actual_ref,host_witness=witness_ref,final_backup=fb_ref,final_trained_checkpoint_available=False,old_plan_relaunch_allowed=False,all113_current_source_hashes_and_required_files_covered=True,archive_members_verified=415);binding_ref=publish('RECOVERY_FAILED001_FINAL_BINDING.json',binding_receipt);basis['consumed001_final_binding']=binding_ref
    design_ref=dict(path=str(evidence/'V3_M5_SIDE_MEAN_FIT216_RECOVERY_DESIGN_20261128_003.json'),sha256='47e69fdad94a9cb1bd83b451e5eb0d134bb7c7d65e8f4a01a10f51b3aa06fd95');design=copy.deepcopy(old_design);design.update(schema_version='gx1_m5_side_mean_fit216_recovery_design_v1',experiment_id=g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_NAME,stage=g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_STAGE,source=dict(parent_plan=old_ref,parent_code_commit=g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_PARENT),basis=basis,scope='One fresh deterministic repeat with durable pre-EVAL boundary.',limits=g._native_v3_m5_side_mean_fit216_recovery_limits(),checkpoint=dict(cursors=[216,216],names=['PRE_EVAL216.pt','FINAL216.pt']),observable_replay=dict(exact_all216_observer_reports=True,exact_all216_take_bindings_and_RNG_boundaries=True,exact_complete_stream=True,references=dict(observations=obs_ref,state=state_ref,stream=stream_ref)))
    bridge=dict(producer_commit=g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_PARENT,owners={n:dict(original_sha256='f'*64,current_sha256=owners[n])for n in CHANGED},engine_hook_projection=dict(raw_reversion_exact=True,AST_reversion_exact=True));plan=copy.deepcopy(source);plan.update(schema_version='gx1_native_v3_m5_side_mean_fit216_recovery_plan_v1',stage=g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_STAGE,source_commit='a'*40,source_owners=copy.deepcopy(owners),source_reference_plan=old_ref,guard_source_bridge=bridge,design=design_ref,output_root=str(runs/g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_NAME),scope=design['scope'],checkpoint_cursors=[216,216],checkpoint_names=['PRE_EVAL216.pt','FINAL216.pt'],pre_eval_checkpoint_enabled=True,observable_replay=copy.deepcopy(design['observable_replay']),limits=g._native_v3_m5_side_mean_fit216_recovery_limits(),execution_profile=g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_PROFILE);plan['metadata']['trajectory'].update(schema_version='gx1_v3_m5_side_mean_fit216_recovery_trajectory_v1',design=design_ref,source_owners=copy.deepcopy(owners),original_fit216_design=source['design'],fresh_factory_execution=True);plan['inputs'].update({'m5_side_mean_fit216_recovery_'+k:v for k,v in basis.items()});plan['inputs'].update(m5_side_mean_fit216_recovery_design=design_ref)
    previous_design_ref=dict(path=str(evidence/'V3_M5_SIDE_MEAN_FIT216_RECOVERY_DESIGN_20261128_002.json'),sha256='c7dc30436c33ebe16d277e633b9f7cce107ab90d4e332d022aa2968e6ab08d55');previous_ref=dict(path=str(repo/'configs/research/NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_002.json'),sha256='09fb338165ccce8e5f580e80e2770a5aab93543d29bb31983c246f50204f0e7d');previous=copy.deepcopy(plan);previous.update(stage='native_v3_m5_side_mean_fit216_20261128_002',source_commit='31339c2b21db0d5898463d1a541bec09aeccdfb1',design=previous_design_ref,output_root=str(runs/'NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_002'));previous['metadata']['trajectory']['design']=previous_design_ref;previous['metadata']['runtime']['source_commit']=previous['source_commit'];previous['physical_metadata']['runtime']['source_commit']=previous['source_commit'];design['source']['identity_rebind_from_qualified_source_commit']=previous['source_commit'];previous_design=copy.deepcopy(design)
    claim2=dict(plan=previous_ref,remaining_invocations=0,relaunch_allowed=False,process_identity=dict(pid=99999998,start_ticks=2,boot_id='synthetic'));claim2_ref=publish('RECOVERY_FAILED002_CLAIM.json',claim2);counts2=g._native_v3_m5_side_mean_fit216_recovery_limits();counts2.update(model_forwards=144,backbone_forwards=144,readout_forwards=144,backward_calls=143,optimizer_steps=143,observer_records=0,scoring_forwards=0,checkpoint_prepublication_loads=0,checkpoint_readbacks=0,checkpoint_receipt_writes=0,checkpoint_writes=0,logit_archive_readbacks=0,logit_archive_writes=0);state2=dict(status='FAILED_CONSUMED',counts=copy.deepcopy(counts2),model_optimizer_RNG_reloaded_as_cleanup=False,final_full10_proof=None,eval_invariants=None,checks=dict(completed=False,grad_none=False,buffers_sha256=True,named_modes=True,nonpersistent_buffer_names=True,nonpersistent_buffers_sha256=True,parameter_names_sha256=True),final=dict(grad_none=False),step_boundaries=[dict(logical_index=i,outside_checks=dict(preserved=True))for i in range(143)]);state2_ref=publish('RECOVERY_FAILED002_STATE.json',state2);stream2_ref=publish('RECOVERY_FAILED002_STREAM.json',dict(schema_version='gx1_v3_issue_mix_physical_stream_v1'))
    result2=dict(status='FAILED_CONSUMED',report=None,plan=previous_ref,claim=claim2_ref,bookends=dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'),True));result2_ref=publish('RECOVERY_FAILED002_RESULT.json',result2);terminal2=dict(status='FAILED_CONSUMED',exit_code=1,plan=previous_ref,claim=claim2_ref,result=result2_ref,remaining_invocations=0,relaunch_allowed=False);terminal2_ref=publish('RECOVERY_FAILED002_TERMINAL.json',terminal2);acceptance2=dict(status='FAILED_CONSUMED',plan=previous_ref,result=result2_ref,terminal=terminal2_ref,claim=claim2_ref,actual_process_gone=True,all_bookends_pass=True,hardware_guard_accepted=False);acceptance2_ref=publish('RECOVERY_FAILED002_ACCEPTANCE.json',acceptance2);witness2=dict(schema_version='gx1_host_maintenance_witness_v1',maintenance_active=True);witness2_ref=publish('RECOVERY_FAILED002_WITNESS.json',witness2);actual2=dict(status='CONSUMED_HOST_MAINTENANCE_BEFORE_BOUNDARY',plan=previous_ref,result=result2_ref,terminal=terminal2_ref,acceptance=acceptance2_ref,state_invariants=state2_ref,stream_binding=stream2_ref,completed_training_updates=143,model_forward_entries=144,actual_counts=copy.deepcopy(counts2),published_OBS=False,trained_checkpoint_available=False,trained_full10_available=False,final_logits_or_score_available=False,final_grad_none=False,old_plan_relaunch_allowed=False,old001_first143_take_RNG_prefix_exact=True,complete_stream_exact001=True,partial_backward_preserved_without_cleanup=True,actual_process_gone=True,all6bookends_PASS=True,recorded_stop_reason='host_maintenance_active');actual2_ref=publish('RECOVERY_FAILED002_ACTUAL_REVIEW.json',actual2)
    basis.update(previous_recovery_design002=previous_design_ref,consumed002_plan=previous_ref,consumed002_result=result2_ref,consumed002_terminal=terminal2_ref,consumed002_claim=claim2_ref,consumed002_acceptance=acceptance2_ref,consumed002_state=state2_ref,consumed002_stream=stream2_ref,consumed002_actual_review=actual2_ref,consumed002_host_witness=witness2_ref);required2=[basis[k]for k in('consumed002_plan','consumed002_result','consumed002_terminal','consumed002_claim','consumed002_acceptance','consumed002_actual_review','consumed002_state','consumed002_stream','consumed002_host_witness')];fb2_ref,fb2,fm2_ref,fm2=backup('RECOVERY_FAILED002_FINAL',required2,owners,'NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_002','FINAL',423);basis['consumed002_final_backup']=fb2_ref;binding2=dict(status='FAILED_ATTEMPT_PRESERVED',preservation_verification='PASS',plan=previous_ref,result=result2_ref,terminal=terminal2_ref,acceptance=acceptance2_ref,actual_review=actual2_ref,host_witness=witness2_ref,final_backup=fb2_ref,final_trained_checkpoint_available=False,old_plan_relaunch_allowed=False,all116_current_source_hashes_and_required_files_covered=True,all6globalflags_false=True,archive_members_verified=423);binding2_ref=publish('RECOVERY_FAILED002_FINAL_BINDING.json',binding2);basis['consumed002_final_binding']=binding2_ref;plan['inputs'].update({'m5_side_mean_fit216_recovery_'+k:v for k,v in basis.items()})
    if bad=='previous2_complete':result2['status']='COMPLETE_V3_M5_SIDE_MEAN_FIT216_RECOVERY'
    if bad=='previous2_counts':state2['counts']['optimizer_steps']=144
    if bad=='previous2_grad_reset':state2['final']['grad_none']=True
    if bad=='previous2_missing_prefix':actual2['old001_first143_take_RNG_prefix_exact']=False
    if bad=='previous2_source':previous['source_commit']='f'*40
    if bad=='previous2_engine':previous['source_owners'][ENGINE]='0'*64
    if bad=='previous2_backup':fb2['F_FULLFSYNC']=False
    if bad=='previous2_backup_coverage':fm2['files']=[v for v in fm2['files']if v!=state2_ref]
    if bad=='previous2_binding':binding2['archive_members_verified']=422
    if bad=='schema':plan['schema_version']='old'
    if bad=='profile':plan['execution_profile']='old'
    if bad=='root':plan['output_root']=source['output_root']
    if bad=='limits':plan['limits']['checkpoint_writes']=1
    if bad=='bool_counter':plan['limits']['checkpoint_loads']=False
    if bad=='extra_update':plan['limits']['optimizer_steps']=217
    if bad=='model':plan['model_contract']={}
    if bad=='recipe':plan['recipe']={}
    if bad=='old_checkpoint_load':plan['limits']['checkpoint_loads']=1
    if bad=='old_restore':plan['limits']['model_restores']=1
    if bad=='checkpoint_names':plan['checkpoint_names']=['FINAL216.pt']
    if bad=='checkpoint_cursors':plan['checkpoint_cursors']=[216]
    if bad=='hook_disabled':plan['pre_eval_checkpoint_enabled']=False
    if bad=='replay_disabled':plan['observable_replay']={}
    if bad=='input':plan['inputs']['target_arrays']={}
    if bad=='extra_input':plan['inputs']['arbitrary']={}
    if bad=='owner':plan['source_owners'][NEW[0]]='0'*64
    if bad=='bridge':plan['guard_source_bridge']={**bridge,'extra':True}
    if bad=='failed_complete':result['status']='COMPLETE_V3_M5_SIDE_MEAN_FIT216'
    if bad=='failed_report':result['report']={}
    if bad=='failed_counts':state['counts']['optimizer_steps']=215
    if bad=='failed_full10':state['final_full10_proof']={}
    if bad=='failed_checkpoint':actual['final_checkpoint_produced']=True
    if bad=='failed_no_maintenance':witness['maintenance_active']=False
    if bad=='failed_binding':binding_receipt['final_trained_checkpoint_available']=True
    if bad=='failed_backup_unverified':fb['F_FULLFSYNC']=False
    if bad=='failed_backup_coverage':fm['files']=[v for v in fm['files']if v!=obs_ref]
    path=repo/'configs/research'/(g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_NAME+'.json');path.write_text(json.dumps(plan));digest=hashlib.sha256(path.read_bytes()).hexdigest();binding=dict(path=str(path),sha256=digest);output=runs/g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_NAME;pp=repo/'NEXT_RUN_POLICY.json';policy=json.loads(pp.read_text())
    for flag in FLAGS:policy[flag]=not preflight and flag in FLAGS[:2]
    old_gate=policy[g._V3_M5_SIDE_MEAN_FIT216_STAGE];old_gate.update(status='CLOSED_CONSUMED_FAILED_CONSUMED',plan=old_ref,acceptance=acceptance_ref,final_backup=fb_ref,final_binding=binding_ref)
    policy['native_v3_m5_side_mean_fit216_20261128_002']=dict(status='CLOSED_CONSUMED_FAILED_CONSUMED',plan=previous_ref,acceptance=acceptance2_ref,final_backup=fb2_ref,final_binding=binding2_ref,remaining_invocations=0,execution_authorized=False,training_authorized=False,optimizer_authorized=False,relaunch_allowed=False)
    if bad=='previous2_open':policy['native_v3_m5_side_mean_fit216_20261128_002']['execution_authorized']=True
    gate=dict(status='PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_FIT216_RECOVERY',plan=binding,design=design_ref,source_preparation_authorized=True,execution_authorized=not preflight,training_authorized=not preflight,optimizer_authorized=not preflight,remaining_invocations=int(not preflight),relaunch_allowed=False,test_authorized=False,spending_authorized=False);qref=publish('RECOVERY_OWN_SOURCE_QUALIFICATION.json',{'status':'PASS'});pfref=publish('RECOVERY_OWN_PREFLIGHT.json',{'status':'PREFLIGHT_V3_M5_SIDE_MEAN_FIT216_RECOVERY_METADATA_ONLY'});sref,sv,_,_=backup('RECOVERY_OWN_SOURCE',[binding,design_ref,qref,pfref],owners,g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_NAME,'SOURCE');gate.update(source_qualification=qref,preflight=pfref,source_backup=sref);policy[g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_STAGE]=gate
    if bad=='spent':gate['remaining_invocations']=0
    if bad=='bool_gate':gate['remaining_invocations']=True
    if bad=='optimizer_authority':gate['optimizer_authorized']=False
    if bad=='old_relaunch':old_gate['relaunch_allowed']=True
    if bad=='source_backup':sv['independent_member_readback']=False
    pp.write_text(json.dumps(policy))
    if not preflight:(evidence/'V3_M5_SIDE_MEAN_FIT216_RECOVERY_ADMITTED_POLICY_20261128_003.json').write_bytes(b'{}'if bad=='snapshot'else pp.read_bytes())
    if bad=='existing':output.mkdir()
    mapped=[(old_ref,source),(design_ref,design),(claim_ref,claim),(state_ref,state),(result_ref,result),(terminal_ref,terminal),(acceptance_ref,acceptance),(witness_ref,witness),(actual_ref,actual),(fb_ref,fb),(fm_ref,fm),(binding_ref,binding_receipt),(sref,sv)]
    mapped.extend([(previous_ref,previous),(previous_design_ref,previous_design),(claim2_ref,claim2),(state2_ref,state2),(result2_ref,result2),(terminal2_ref,terminal2),(acceptance2_ref,acceptance2),(witness2_ref,witness2),(actual2_ref,actual2),(fb2_ref,fb2),(fm2_ref,fm2),(binding2_ref,binding2)])
    def adapted(candidate,candidate_digest=None):
        for ref,value in mapped:
            if str(candidate)==ref['path']:
                assert candidate_digest==ref['sha256'];return value
        return reader(candidate,candidate_digest)
    monkeypatch.setattr(g,'_native_v3_development_read',adapted);monkeypatch.setattr(g,'_native_v3_m5_side_mean_fit216_recovery_source_reference',lambda:(old_ref,source));monkeypatch.setattr(g,'native_v3_m5_side_mean_fit216_recovery_guard_source_bridge',lambda*a,**k:bridge);stopped=[]
    def dead(identity):
        stopped.append(identity)
        if bad=='failed_alive':raise RuntimeError('old process still alive')
    monkeypatch.setattr(g,'_native_v3_m5_side_mean_cold_parent_stopped',dead)
    argv=[str(repo/NEW[0]),'--v3-m5-side-mean-fit216-recovery-plan-sha256',digest]+(['--preflight']if preflight else[])
    if bad=='argv':argv+=['--resume']
    monkeypatch.setattr(sys,'argv',argv)
    for key in list(os.environ):
        if key.startswith('GX1_NATIVE_'):monkeypatch.delenv(key)
    env=dict(GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY='true',GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216_RECOVERY_PLAN_SHA256=digest,GX1_TRAINER_MAX_WALL_SECONDS='1800',GX1_TRAINER_MODEL_MAX_WALL_SECONDS='1770')
    if bad=='hardware_env':env['GX1_TRAINER_GPU_MAX_POWER_DRAW_W']='251'
    if bad=='legacy_env':env['GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216']='true'
    for key,value in env.items():monkeypatch.setenv(key,value)
    return dict(f,plan=plan,path=path,digest=digest,output=output,stopped=stopped,call=lambda:g.require_native_v3_m5_side_mean_fit216_recovery_execution(plan_sha256=digest))


@pytest.mark.parametrize('preflight',(False,True))
def test_separate002_one_use_never_inherits_failed001_admission(monkeypatch,tmp_path,preflight):
    f=fixture(monkeypatch,tmp_path,preflight);proof=f['call']()
    assert proof['preflight']is preflight and proof['training_authority_granted']is proof['optimizer_authority_granted']is(not preflight)
    assert proof['main_fit_authority_granted']is False and f['called']==['cuda']and len(f['stopped'])==4 and not f['output'].exists()
    assert len(f['plan']['source_owners'])==116 and f['plan']['limits']['checkpoint_writes']==2


@pytest.mark.parametrize('preflight',(False,True))
@pytest.mark.parametrize('flag',FLAGS)
def test_global_flags_exact_during_prep_and_admission(monkeypatch,tmp_path,preflight,flag):
    f=fixture(monkeypatch,tmp_path,preflight);pp=f['repo']/'NEXT_RUN_POLICY.json';policy=json.loads(pp.read_text());policy[flag]=not policy[flag];pp.write_text(json.dumps(policy))
    with pytest.raises(RuntimeError):f['call']()
    assert not f['called']


@pytest.mark.parametrize('bad',('schema','profile','root','limits','bool_counter','extra_update','model','recipe','old_checkpoint_load','old_restore','checkpoint_names','checkpoint_cursors','hook_disabled','replay_disabled','input','extra_input','owner','bridge','failed_complete','failed_report','failed_counts','failed_full10','failed_checkpoint','failed_no_maintenance','failed_binding','failed_backup_unverified','failed_backup_coverage','spent','bool_gate','optimizer_authority','old_relaunch','source_backup','snapshot','existing','argv','hardware_env','legacy_env','failed_alive','previous2_complete','previous2_counts','previous2_grad_reset','previous2_missing_prefix','previous2_source','previous2_engine','previous2_backup','previous2_backup_coverage','previous2_binding','previous2_open'))
def test_failed_or_changed_scope_cannot_reach_native_constructor(monkeypatch,tmp_path,bad):
    f=fixture(monkeypatch,tmp_path,bad=bad)
    with pytest.raises((RuntimeError,KeyError)):f['call']()
    assert not f['called']


def test_shell_exact_recovery_cli_root_and_unchanged_warm_caps(monkeypatch,tmp_path):
    f=fixture(monkeypatch,tmp_path);variables,functions,dispatch,_=[x[2]for x in g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_SHELL_ADDITIONS];functions=functions.replace('/home/andre2/GX1_RUNS',str(f['runs']))
    assert '--v3-m5-side-mean-fit216-recovery-plan-sha256'in functions and '--v3-m5-side-mean-fit216-recovery-plan-sha256'in dispatch
    assert 'NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_003'in functions
    state=dict(REPO_ROOT=str(f['repo']),CANONICAL_TRAINER_PYTHON=str(f['repo']/'.venv/bin/python'),JOB_CLASS='trainer',MEM='20G',SWAP='512M',ATTENDED_SMOKE='false',CUDA_PRODUCER_GUARD='false',POWER_BENCHMARK_SCOPE_JSON='',POWER_BENCHMARK_SCOPE_SHA256='');script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in state.items())+variables+functions+'validate_target_command(){\n'+dispatch+'return 88\n}\n';base=[state['CANONICAL_TRAINER_PYTHON'],'-m','gx1.audit.native_future_state_m5_side_mean_fit216_recovery_v1','--v3-m5-side-mean-fit216-recovery-plan-sha256',f['digest']]
    for argv,expected in[(base,0),(base+['--preflight'],0),(base+['--resume'],75),(base+['--lane','cold'],75),(['python',*base[1:]],75),(base[:3]+['--v3-m5-side-mean-fit216-recovery-plan-sha256='+f['digest']],75)]:
        tail='validate_target_command '+' '.join(map(shlex.quote,argv))+'\nprintf "%s,%s,%s,%s\\n" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_MEMORY_USED_MIB"\n';r=subprocess.run(['bash','-c',script+tail],cwd=f['repo'],capture_output=True,text=True);assert r.returncode==expected,r.stderr
        if expected==0:assert r.stdout.strip()=='1800,1770,250,12288'


def _hashes():
    repo=Path(g.__file__).resolve().parents[2];return {n:hashlib.sha256(subprocess.check_output(['git','show',g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_PARENT+':'+n],cwd=repo)).hexdigest()for n in CHANGED}


def test_exact_three_file_bridge_and_remaining110_original_bytes():
    p=g.native_v3_m5_side_mean_fit216_recovery_guard_source_bridge(_hashes());assert len(p['old_113_source_owner_reference_sha256'])==113 and len(p['old_110_source_owners_byte_unchanged'])==110
    assert set(p['owners'])==set(CHANGED)and p['engine_hook_projection']['raw_reversion_exact']and p['engine_hook_projection']['AST_reversion_exact']


@pytest.mark.parametrize('bad',('producer_hash','old_cap','new_cap','numerics','engine_numeric','engine_hook'))
def test_bridge_rejects_any_extra_engine_numerical_or_resource_change(monkeypatch,bad):
    hashes=_hashes();repo=Path(g.__file__).resolve().parents[2]
    if bad=='producer_hash':hashes[ENGINE]='0'*64
    elif bad=='numerics':
        read=Path.read_bytes;target=repo/'gx1/contracts/market_state_ta_integrated_objective_v1.py';monkeypatch.setattr(Path,'read_bytes',lambda p,*a,**k:read(p,*a,**k)+(b'\n# mutation\n'if p==target else b''))
    else:
        read=Path.read_text
        def changed(path,*a,**kw):
            s=read(path,*a,**kw)
            if path==repo/OWNERS[0]and bad=='old_cap':s=s.replace('_MAX_MEMORY_BYTES = 20 * 1024**3','_MAX_MEMORY_BYTES = 21 * 1024**3',1)
            if path==repo/OWNERS[1]and bad=='new_cap':
                part=g._V3_M5_SIDE_MEAN_FIT216_RECOVERY_SHELL_ADDITIONS[1][2];s=s.replace(part,part.replace('TRAINER_GPU_MAX_POWER_DRAW_W=250','TRAINER_GPU_MAX_POWER_DRAW_W=251'),1)
            if path==repo/ENGINE and bad=='engine_numeric':s=s.replace('optimizer=torch.optim.AdamW','optimizer=torch.optim.SGD',1)
            if path==repo/ENGINE and bad=='engine_hook':s=s.replace('if pre_eval_checkpoint is not None:pre_eval_checkpoint(', 'if pre_eval_checkpoint is not None:pre_eval_checkpoint(undeclared=True,',1)
            return s
        monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(RuntimeError):g.native_v3_m5_side_mean_fit216_recovery_guard_source_bridge(hashes)


@pytest.mark.parametrize('retired_sha',('5182a1f8e5f0d1d6aeebe02a01276d2a213122755732a66864021066b4dbbe6a','09fb338165ccce8e5f580e80e2770a5aab93543d29bb31983c246f50204f0e7d'))
def test_retired001_and002_hash_cannot_launch_fixed003(monkeypatch,tmp_path,retired_sha):
    f=fixture(monkeypatch,tmp_path);monkeypatch.setattr(sys,'argv',[str(f['repo']/NEW[0]),'--v3-m5-side-mean-fit216-recovery-plan-sha256',retired_sha])
    with pytest.raises(RuntimeError):g.require_native_v3_m5_side_mean_fit216_recovery_execution(plan_sha256=retired_sha)
    assert not f['called']
