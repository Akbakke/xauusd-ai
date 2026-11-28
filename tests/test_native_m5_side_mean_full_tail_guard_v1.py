"""Exact full-context tail containment; JSON/file fakes, never model payloads."""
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

_spec=importlib.util.spec_from_file_location('gx1_passing_pass2_tail_base',Path(__file__).with_name('test_native_m5_side_mean_pass2_guard_v1.py'))
_base=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_base)
OWNERS=_base.OWNERS
FLAGS=_base.FLAGS
NEW=('gx1/audit/native_future_state_m5_side_mean_full_tail_v1.py','tests/test_native_m5_side_mean_full_tail_v1.py','tests/test_native_m5_side_mean_full_tail_guard_v1.py')
BACKEND_NEW=('gx1/audit/native_future_state_m5_side_mean_full_train_v1.py','tests/test_native_m5_side_mean_full_train_v1.py','tests/test_native_m5_side_mean_full_engine_v1.py')
seal=_base.seal


def fixture(monkeypatch,tmp_path,preflight=False,bad=None):
    f=_base.fixture(monkeypatch,tmp_path,preflight=True);repo,runs=f['repo'],f['runs'];evidence=runs/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001';reader=g._native_v3_development_read;oldplan=f['plan'];owners=copy.deepcopy(oldplan['source_owners'])
    for n in BACKEND_NEW+NEW:
        p=repo/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic full tail source\n');owners[n]=hashlib.sha256(p.read_bytes()).hexdigest()
    oldowners={k:v for k,v in owners.items()if k not in NEW};assert len(oldowners)==122 and len(owners)==125
    anchored={n:(repo/n).read_bytes()for n in oldowners};monkeypatch.setattr(subprocess,'check_output',lambda argv,**kw:anchored[argv[2].split(':',1)[1]]if argv[:2]==['git','show']else'a'*40+'\n')
    mapped=[]
    def pub(name,value):
        p=evidence/name;p.write_text(json.dumps(value));r=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest());mapped.append((r,value));return r
    def logical_ref(name):return dict(path=str(evidence/name),sha256=hashlib.sha256(name.encode()).hexdigest())
    fullspec=pub('TAIL_FULL_SPEC.json',{'full_population':354550});physical=copy.deepcopy(oldplan['physical_metadata']);runtime=copy.deepcopy(oldplan['metadata']['runtime']);runtime['source_commit']='a'*40;physical['runtime']=runtime;recipe=copy.deepcopy(oldplan['recipe']);recipe['passes']=1;identity=copy.deepcopy(oldplan['physical_input_identity']);model=copy.deepcopy(oldplan['model_contract'])
    parent_ref=logical_ref('TAIL_OWN_FULL_INITIAL_PLAN.json');parent=dict(stage='native_synthetic_full_initial',model_contract=model,physical_input_identity=identity,training_recipe=recipe,physical_metadata=physical,inputs={'feature_archive':oldplan['inputs']['feature_archive'],'target_arrays':oldplan['inputs']['target_arrays'],'whole_review_spec':fullspec})
    receipt=dict(plan=parent_ref,optimizer_updates=0,initial_only=True,physical_input_identity=identity,model_contract_sha256=model['contract_sha256']);receipt_ref=pub('TAIL_OWN_INITIAL_RECEIPT.json',receipt);state=dict(status='PASS',before={'full':'state'},after={'full':'state'},checks={'all10':True});state_ref=pub('TAIL_OWN_INITIAL_STATE.json',state);score=dict(rows=354550);score_ref=pub('TAIL_OWN_INITIAL_SCORE.json',score);claim_ref=pub('TAIL_OWN_INITIAL_CLAIM.json',dict(plan=parent_ref,process_identity={'pid':99999997,'start_ticks':3,'boot_id':'synthetic'}));result=dict(status='COMPLETE_V3_M5_SIDE_MEAN_INITIAL',error=None,plan=parent_ref,claim=claim_ref,bookends=dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'),True),report=dict(initial_reference=receipt,initial_checkpoint=receipt_ref,initial=score_ref));result_ref=pub('TAIL_OWN_INITIAL_RESULT.json',result);terminal=dict(status='COMPLETE',exit_code=0,plan=parent_ref,claim=claim_ref,result=result_ref);terminal_ref=pub('TAIL_OWN_INITIAL_TERMINAL.json',terminal);acceptance=dict(status='COMPLETE',plan=parent_ref,claim=claim_ref,result=result_ref,terminal=terminal_ref,actual_process_gone=True,all_bookends_pass=True,hardware_guard_accepted=True);acceptance_ref=pub('TAIL_OWN_INITIAL_ACCEPTANCE.json',acceptance)
    canonical=seal(dict(schema_version='synthetic_full_clock',passes=1,rows=354550,logical_batches=3694,batches_per_pass=3694,optimizer_updates=3694,batch_rows=96,drop_last=False,shuffle=False,batch_issue_ns_sha256=['1'*64]*3694,batch_source_rows_sha256=['2'*64]*3694,update_flags=[True]*3694));clock_plan=pub('TAIL_CLOCK_PLAN.json',{'schedule':canonical});clock=dict(qualified_clock_plan=clock_plan,batches=[dict(batch=i,start=i*96,stop=min((i+1)*96,354550),rows=min(96,354550-i*96),issue_ns_sha256='1'*64,qualified_source_rows_sha256_reused='2'*64)for i in range(3694)]);clock_ref=pub('TAIL_CLOCK_SEAL.json',clock)
    source_design=logical_ref('TAIL_BACKEND_DESIGN.json');q=dict(status='PASS_SOURCE_ONLY',native_MAIN_ready=False,native_tail_NN_admitted=False,forbidden_attempt_counts=dict.fromkeys(('models','optimizer','PT','NPZ','CUDA'),0),syntax={'backend':True});qref=pub('TAIL_BACKEND_QUALIFICATION.json',q);backaccept=dict(status='PASS_SOURCE_ONLY_NOT_MAIN_READY',qualification=qref,source_design=source_design);bref=pub('TAIL_BACKEND_ACCEPTANCE.json',backaccept)
    basis=dict(own_full_INITIAL_plan=parent_ref,own_full_INITIAL_receipt=receipt_ref,own_full_INITIAL_STATE=state_ref,own_full_INITIAL_result=result_ref,own_full_INITIAL_terminal=terminal_ref,own_full_INITIAL_acceptance=acceptance_ref,own_full_INITIAL_whole_score=score_ref,full_clock_seal=clock_ref,full_backend_source_design=source_design,full_backend_source_qualification=qref,full_backend_source_acceptance=bref)
    name=g._V3_M5_SIDE_MEAN_FULL_TAIL_NAME;stage=g._V3_M5_SIDE_MEAN_FULL_TAIL_STAGE;design_ref=g._V3_M5_SIDE_MEAN_FULL_TAIL_DESIGN;execution=g._native_v3_development_execution('warm');limits=dict.fromkeys(('CONTROL_VAL_TEST_rows','autograd_calls','backbone_forwards','backward_calls','checkpoint_loads','checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes','feature_cache_payload_loads','logit_archive_readbacks','logit_archive_writes','model_constructions','model_forwards','model_restores','normalization_fits','observer_records','optimizer_constructions','optimizer_steps','prior_fits','readout_forwards','scoring_forwards','skipped_batches','target_archive_loads','truth_fields_decoded'),0)
    for k in('model_forwards','backbone_forwards','readout_forwards','backward_calls','optimizer_steps','observer_records'):limits[k]=2
    for k in('checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes','feature_cache_payload_loads','target_archive_loads','model_constructions','optimizer_constructions'):limits[k]=1
    limits['truth_fields_decoded']=14
    design=dict(schema_version='gx1_m5_full_tail_mechanics_design_v1',experiment_id=name,stage=stage,basis=basis,source=dict(accepted_122_source_owners=oldowners,new_paths=list(NEW),accepted_parent_plan=oldplan.get('parent_plan'),permitted_old_changes=list(OWNERS)),plan={'admitted_policy_snapshot_path':str(evidence/(name+'_ADMITTED_POLICY.json'))},model_contract=model,physical_input_identity=identity,recipe=copy.deepcopy(recipe),training_objective='M5_side_mean',execution=copy.deepcopy(execution),limits=copy.deepcopy(limits),scope={'full_MAIN':False,'selected_full_batch_indices':[0,3693]})
    # Explicit consumed001 metadata and exact two-owner runtime-fix generation.
    original=copy.deepcopy(oldowners);fixed=set(BACKEND_NEW[:2]);overrides={}
    for n in fixed:
        original[n]=hashlib.sha256(('original-before-runtime-fix:'+n).encode()).hexdigest();overrides[n]={'before_sha256':original[n],'after_sha256':oldowners[n]}
    old_design=pub('TAIL_CONSUMED001_DESIGN.json',{'source':{'accepted_122_source_owners':original}})
    old_name='NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL_MECHANICS_20261128_001';old_root=runs/old_name;old_root.mkdir();error='ValueError:PROVIDER_HLC_LEARNING_M5_FULL_REAL_FULL_METADATA_RECIPE'
    old_plan=dict(run_id=old_name,stage=old_name.lower(),lane='technical_tail',output_root=str(old_root),design=old_design,source_owners={**original,**{n:owners[n]for n in NEW}});old_plan_ref=pub('TAIL_CONSUMED001_PLAN.json',old_plan)
    def oldpub(name,value):
        p=old_root/name;p.write_text(json.dumps(value));r=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest());mapped.append((r,value));return r
    oldclaim=dict(plan=old_plan_ref,remaining_invocations=0,relaunch_allowed=False,process_identity={'pid':99999996,'start_ticks':4,'boot_id':'synthetic'});oldclaim_ref=oldpub('CLAIM.json',oldclaim)
    oldstate=dict(status='FAILED_CONSUMED',state_available=False,counts=None,full_final_state_proof=None,model_constructions=None,optimizer_constructions=None,original_error=error,model_optimizer_modes_RNG_reloaded_as_cleanup=False);oldstate_ref=oldpub('STATE_INVARIANTS.json',oldstate)
    oldresult=dict(status='FAILED_CONSUMED',error=error,report=None,state_invariants=oldstate_ref,state_publication_error=None,plan=old_plan_ref,claim=oldclaim_ref,bookends=dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'),True));oldresult_ref=oldpub('RESULT.json',oldresult)
    oldterminal=dict(status='FAILED_CONSUMED',exit_code=1,plan=old_plan_ref,result=oldresult_ref,claim=oldclaim_ref,remaining_invocations=0,relaunch_allowed=False);oldterm_ref=oldpub('TERMINAL.json',oldterminal)
    oldaccept=dict(status='FAILED_CONSUMED',plan=old_plan_ref,result=oldresult_ref,claim=oldclaim_ref,terminal=oldterm_ref,actual_process_gone=True,all_bookends_pass=True,hardware_guard_accepted=False,counts=None,closed_global_flags=dict.fromkeys(FLAGS,False),admitted_global_flags={k:k in FLAGS[:2]for k in FLAGS});oldaccept_ref=pub('TAIL_CONSUMED001_ACCEPTANCE.json',oldaccept)
    oldrequired=[old_plan_ref,old_design,oldclaim_ref,oldstate_ref,oldresult_ref,oldterm_ref,oldaccept_ref]+[dict(path=str(repo/n),sha256=h)for n,h in old_plan['source_owners'].items()];oldfiles={v['path']:v for v in oldrequired}
    for i in range(394-len(oldfiles)):
        p=str(evidence/('old394_extra%03d.json'%i));oldfiles[p]=dict(path=p,sha256=hashlib.sha256(p.encode()).hexdigest())
    oldmanifest={'files':list(oldfiles.values())};oldmr=pub('TAIL_CONSUMED001_FINAL_MANIFEST.json',oldmanifest);oldbackup=dict(run_id=old_name,label='FINAL',F_FULLFSYNC=True,independent_member_readback=True,separate_mac_disk=True,candidate_checkpoint_produced=False,legacy_checkpoint_initializer_used=False,manifest=oldmr,manifest_sha256=oldmr['sha256'],members_verified=394);oldbackup_ref=pub('TAIL_CONSUMED001_FINAL_BACKUP.json',oldbackup)
    runtimefix=dict(schema_version='gx1_m5_runtime_binding_fix_source_qualification_v1',status='PASS_SOURCE_ONLY',source_owners={n:v['after_sha256']for n,v in overrides.items()},tests={'passed':29,'total':29,'pytest_exit_code':0},forbidden_attempt_counts=dict.fromkeys(('CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'),0),all6_global_flags_false=True,source_bytes_unchanged_during_test=True,no_new_plan_or_NATIVE_admission=True,ONLINE_model_input_loss_norm_prior_target_changes=False,fresh_INITIAL_required_for_this_fix=False,source_design=source_design,failed_consumed_plan=old_plan_ref,original_FINAL_backup=oldbackup_ref,original_failure_acceptance=oldaccept_ref);runtimefix_ref=pub('TAIL_RUNTIME_FIX_QUALIFICATION.json',runtimefix)
    oldreview=dict(status='FAILED_CONSUMED_ORIGINAL_PRESERVED_RUNTIME_FIX_SOURCE_ONLY',actual_process_gone=True,all6_bookends_true=True,all6_flags_false=True,MAIN_authorized=False,ONLINE_input_model_loss_norm_prior_target_changes=False,checkpoint_produced=False,native_B22_qualified=False,relaunch_001_allowed=False,fresh_INITIAL_needed_for_this_fix=False,failure=error,plan=old_plan_ref,result=oldresult_ref,terminal=oldterm_ref,claim=oldclaim_ref,state=oldstate_ref,original_FINAL_backup=oldbackup_ref,original_acceptance=oldaccept_ref,minimal_runtime_fix_source_qualification=runtimefix_ref);oldreview_ref=pub('TAIL_CONSUMED001_REVIEW.json',oldreview)
    basis.update(consumed001_design=old_design,consumed001_plan=old_plan_ref,consumed001_claim=oldclaim_ref,consumed001_STATE=oldstate_ref,consumed001_result=oldresult_ref,consumed001_terminal=oldterm_ref,consumed001_acceptance=oldaccept_ref,consumed001_final_backup=oldbackup_ref,consumed001_failure_runtime_review=oldreview_ref,runtime_fix_source_qualification=runtimefix_ref)
    design['source'].update(original_122_source_owners=original,qualified_runtime_metadata_overrides=overrides,runtime_fix_source_qualification=runtimefix_ref)
    new_changes={'runtime_status':lambda:runtimefix.update(status='FAIL'),'runtime_total':lambda:runtimefix['tests'].update(total=28),'runtime_trap':lambda:runtimefix['forbidden_attempt_counts'].update(CUDA_initializations=1),'runtime_online':lambda:runtimefix.update(ONLINE_model_input_loss_norm_prior_target_changes=True),'runtime_owners':lambda:runtimefix['source_owners'].update({'extra':'0'*64}),'override_before':lambda:overrides[BACKEND_NEW[0]].update(before_sha256='0'*64),'override_after':lambda:overrides[BACKEND_NEW[0]].update(after_sha256='0'*64),'old_status':lambda:oldaccept.update(status='COMPLETE'),'old_state':lambda:oldstate.update(counts={}), 'old_bookend':lambda:oldresult['bookends'].update(HEAD=False),'old_flags':lambda:oldaccept['closed_global_flags'].update(training_enabled=True),'old_review':lambda:oldreview.update(checkpoint_produced=True),'old_backup':lambda:oldbackup.update(members_verified=393),'old_coverage':lambda:oldmanifest['files'].pop(),'old_PT_manifest':lambda:oldmanifest['files'][-1].update(path=str(old_root/'pretend.pt')),'old_PT_file':lambda:(old_root/'pretend.pt').write_bytes(b'not a checkpoint')}
    if bad in new_changes:new_changes[bad]()
    schedule={k:copy.deepcopy(v)for k,v in canonical.items()if k not in('contract_sha256','batch_issue_ns_sha256','batch_source_rows_sha256','update_flags')};schedule.update(schema_version='gx1_m5_full_tail_mechanics_schedule_v1',logical_batches=2,optimizer_updates=2,selected_full_batch_indices=[0,3693],full_schedule_sha256=canonical['contract_sha256'])
    for k in('batch_issue_ns_sha256','batch_source_rows_sha256','update_flags'):schedule[k]=[canonical[k][i]for i in(0,3693)]
    schedule=seal(schedule);bridge={'producer_commit':g._V3_M5_SIDE_MEAN_FULL_TAIL_PARENT,'owners':{n:{'original_sha256':oldowners[n],'current_sha256':owners[n]}for n in OWNERS}}
    trajectory=seal(dict(schema_version='gx1_v3_m5_side_mean_full_tail_trajectory_v1',source_design=source_design,initial_plan=parent_ref,initial_receipt=receipt_ref,schedule=schedule,recipe=recipe,model_contract=model,physical_input_identity=identity,lane='technical_tail',source_owners=owners,runtime_compatibility={k:runtime[k]for k in('gpu','library_versions')}))
    inputs={**parent['inputs'],**{'m5_side_mean_full_tail_'+k:v for k,v in basis.items()},'m5_side_mean_full_tail_design':design_ref}
    plan=dict(schema_version='gx1_native_v3_m5_side_mean_full_train_plan_v1',run_id=name,stage=stage,lane='technical_tail',output_root=str(runs/name),source_commit='a'*40,design=design_ref,source_design=source_design,execution=copy.deepcopy(execution),execution_profile=g._V3_M5_SIDE_MEAN_FULL_TAIL_PROFILE,scope=copy.deepcopy(design['scope']),training_objective='M5_side_mean',backbone_gradient_policy=None,model_contract=model,physical_input_identity=identity,recipe=copy.deepcopy(recipe),limits=copy.deepcopy(limits),source_reference_plan=design['source']['accepted_parent_plan'],backend_source_acceptance=bref,backend_source_qualification=qref,initial_plan=parent_ref,initial_receipt=receipt_ref,initial_reference=receipt,initial_score=score_ref,whole_review_spec=fullspec,physical_metadata=physical,metadata=dict(runtime=runtime,trajectory=trajectory,target_contract=physical['target_contract']),schedule=schedule,inputs=inputs,source_owners=copy.deepcopy(owners),guard_source_bridge=bridge)
    plan.update(starting_cursor=0,ending_cursor=2,selected_full_batch_indices=[0,3693],checkpoint_cursors=[2],checkpoint_names=['POST_TAIL002.pt'],observer_enabled=True,technical_weights_never_MAIN_initializer=True)
    changes={'cursor':lambda:plan.update(ending_cursor=True),'CP':lambda:plan.update(checkpoint_names=['FINAL.pt']),'observer':lambda:plan.update(observer_enabled=False),'initializer':lambda:plan.update(technical_weights_never_MAIN_initializer=False),'model':lambda:plan.update(model_contract={}), 'schema':lambda:plan.update(schema_version='old'),'lane':lambda:plan.update(lane='main'),'profile':lambda:plan.update(execution_profile='old'),'source_commit':lambda:plan.update(source_commit='b'*40),'root':lambda:plan.update(output_root=str(runs/'old')),'source_design':lambda:plan.update(source_design={}), 'scope':lambda:plan['scope'].update(full_MAIN=True),'limits':lambda:plan['limits'].update(model_forwards=3),'bool_counter':lambda:plan['limits'].update(model_forwards=True),'autograd':lambda:plan['limits'].update(autograd_calls=1),'recipe':lambda:plan['recipe']['optimizer'].update(lr=1.),'metadata':lambda:plan['metadata'].update(original={}), 'initial':lambda:plan.update(initial_reference={}), 'cohort_score':lambda:score.update(rows=20727),'initial_state':lambda:state.update(status='FAILED'),'qualification':lambda:q['forbidden_attempt_counts'].update(models=1),'clock':lambda:clock['batches'][-1].update(rows=96),'subset':lambda:plan['schedule'].update(selected_full_batch_indices=[0,1]),'trajectory':lambda:plan['metadata']['trajectory'].update(lane='main'),'input':lambda:plan['inputs'].update(feature_archive={}), 'extra_input':lambda:plan['inputs'].update(arbitrary={}), 'owner':lambda:plan['source_owners'].update({NEW[0]:'0'*64}),'bridge':lambda:plan.update(guard_source_bridge={**bridge,'extra':True}),'caps':lambda:plan['execution'].update(outer_seconds=12000)}
    if bad in changes:changes[bad]()
    path=repo/'configs/research'/(name+'.json');path.write_text(json.dumps(plan));digest=hashlib.sha256(path.read_bytes()).hexdigest();binding=dict(path=str(path),sha256=digest);policy_path=repo/'NEXT_RUN_POLICY.json';policy=json.loads(policy_path.read_text());oldgate=dict(status='CLOSED_CONSUMED_COMPLETE',plan=parent_ref,acceptance=acceptance_ref,remaining_invocations=0,relaunch_allowed=False,execution_authorized=False,training_authorized=False,optimizer_authorized=False);policy[parent['stage']]=oldgate
    consumed_gate=dict(status='CLOSED_CONSUMED_FAILED_CONSUMED',remaining_invocations=0,relaunch_allowed=False,execution_authorized=False,training_authorized=False,optimizer_authorized=False,test_authorized=False,spending_authorized=False,main_fit_authorized=False,plan=old_plan_ref,design=old_design,result=oldresult_ref,terminal=oldterm_ref,acceptance=oldaccept_ref,final_backup=oldbackup_ref,failure_runtime_review=oldreview_ref,runtime_fix_source_qualification=runtimefix_ref);policy[old_name.lower()]=consumed_gate
    if bad=='old_gate_bool':consumed_gate['remaining_invocations']=True
    if bad=='old_relaunch':consumed_gate['relaunch_allowed']=True
    for flag in FLAGS:policy[flag]=not preflight and flag in FLAGS[:2]
    gate=dict(status='PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_FULL_TAIL',plan=binding,lane='technical_tail',source_design=source_design,design=design_ref,source_preparation_authorized=True,execution_authorized=not preflight,training_authorized=not preflight,optimizer_authorized=not preflight,remaining_invocations=int(not preflight),relaunch_allowed=False,test_authorized=False,spending_authorized=False);policy[stage]=gate
    ownq=pub('TAIL_OWN_SOURCE_Q.json',{});pf=pub('TAIL_OWN_PREFLIGHT.json',{});required=[binding,design_ref,source_design,ownq,pf]+list(basis.values())+[dict(path=str(repo/n),sha256=h)for n,h in owners.items()];files={v['path']:v for v in required};manifest={'files':list(files.values())};mr=pub('TAIL_SOURCE_MANIFEST.json',manifest);backup=dict(run_id=name,label='SOURCE',manifest=mr,manifest_sha256=mr['sha256'],members_verified=len(files),F_FULLFSYNC=True,independent_member_readback=True,separate_mac_disk=True);br=pub('TAIL_SOURCE_BACKUP.json',backup);gate.update(source_qualification=ownq,preflight=pf,source_backup=br)
    if bad=='spent':gate['remaining_invocations']=0
    if bad=='bool_gate':gate['remaining_invocations']=True
    if bad=='optimizer':gate['optimizer_authorized']=False
    if bad=='main_gate':gate['lane']='main'
    if bad=='old_open':oldgate['execution_authorized']=True
    if bad=='source_backup':backup['separate_mac_disk']=False
    if bad=='source_coverage':manifest['files'].pop()
    policy_path.write_text(json.dumps(policy));snapshot=evidence/(name+'_ADMITTED_POLICY.json')
    if not preflight:snapshot.write_bytes(b'{}'if bad=='snapshot'else policy_path.read_bytes())
    if bad=='existing':(runs/name).mkdir()
    mapped.extend([(parent_ref,parent),(source_design,{}),(design_ref,design)])
    def adapted(path,sha=None):
        for ref,value in mapped:
            if str(path)==ref['path']:assert sha==ref['sha256'];return value
        return reader(path,sha)
    monkeypatch.setattr(g,'_native_v3_development_read',adapted);monkeypatch.setattr(g,'native_v3_m5_side_mean_full_tail_guard_source_bridge',lambda*a,**kw:bridge);monkeypatch.setattr(g,'_native_v3_m5_side_mean_cold_parent_stopped',lambda identity:(_ for _ in()).throw(RuntimeError('old001 alive'))if bad=='old_alive'and identity['pid']==99999996 else None);called=[];monkeypatch.setattr(g,'require_guarded_cuda_trainer_execution',lambda:called.append(True)or{'guarded':True})
    argv=[str(repo/NEW[0]),'--v3-m5-side-mean-full-tail-plan-sha256',digest]+(['--preflight']if preflight else[])
    if bad=='argv':argv+=['--epochs','1']
    if bad=='wrong_module':argv[0]=str(repo/'gx1/audit/native_future_state_m5_side_mean_pass2_v1.py')
    if bad=='duplicate':argv+=argv[1:3]
    if bad=='python':monkeypatch.setattr(sys,'executable','/usr/bin/python')
    monkeypatch.setattr(sys,'argv',argv)
    for key in list(os.environ):
        if key.startswith('GX1_NATIVE_'):monkeypatch.delenv(key)
    monkeypatch.setenv('GX1_NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL','true');monkeypatch.setenv('GX1_NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL_PLAN_SHA256',digest)
    if bad=='env':monkeypatch.setenv('GX1_TRAINER_GPU_MAX_POWER_DRAW_W','251')
    if bad=='legacy_env':monkeypatch.setenv('GX1_NATIVE_V3_M5_SIDE_MEAN_PASS2','true')
    if bad=='unknown_env':monkeypatch.setenv('GX1_NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL_EXTRA','true')
    return dict(repo=repo,runs=runs,plan=plan,policy=policy,gate=gate,digest=digest,called=called,call=lambda:g.require_native_v3_m5_side_mean_full_tail_execution(plan_sha256=digest))


@pytest.mark.parametrize('preflight',(False,True))
def test_exact_admitted_or_preflight_gate(monkeypatch,tmp_path,preflight):
    f=fixture(monkeypatch,tmp_path,preflight);v=f['call']();assert v['lane']=='technical_tail'and v['main_fit_authority_granted']is False and v['training_authority_granted']is(not preflight)and f['called']==[True]


@pytest.mark.parametrize('preflight',(False,True))
@pytest.mark.parametrize('flag',FLAGS)
def test_all_six_global_flags_are_exact(monkeypatch,tmp_path,preflight,flag):
    f=fixture(monkeypatch,tmp_path,preflight);p=f['repo']/'NEXT_RUN_POLICY.json';value=json.loads(p.read_text());value[flag]=not value[flag];p.write_text(json.dumps(value))
    with pytest.raises(RuntimeError):f['call']()
    assert not f['called']


@pytest.mark.parametrize('bad',('cursor','CP','observer','initializer','model','python','schema','lane','profile','source_commit','root','source_design','scope','limits','bool_counter','autograd','recipe','metadata','initial','cohort_score','initial_state','qualification','clock','subset','trajectory','input','extra_input','owner','bridge','caps','spent','bool_gate','optimizer','main_gate','old_open','source_backup','source_coverage','snapshot','existing','argv','wrong_module','duplicate','env','legacy_env','unknown_env'))
def test_plan_scope_sources_authority_and_resources_fail_closed(monkeypatch,tmp_path,bad):
    f=fixture(monkeypatch,tmp_path,bad=bad)
    with pytest.raises((RuntimeError,KeyError)):f['call']()
    assert not f['called']


def test_exact_shell_new_module_flag_and_unchanged_caps(monkeypatch,tmp_path):
    f=fixture(monkeypatch,tmp_path);vars,functions,dispatch,_=[x[2]for x in g._V3_M5_SIDE_MEAN_FULL_TAIL_SHELL_ADDITIONS];functions=functions.replace('/home/andre2/GX1_RUNS',str(f['runs']));assert '--v3-m5-side-mean-full-tail-plan-sha256'in functions+dispatch and 'gx1.audit.native_future_state_m5_side_mean_full_tail_v1'in functions
    state=dict(REPO_ROOT=str(f['repo']),CANONICAL_TRAINER_PYTHON=str(f['repo']/'.venv/bin/python'),JOB_CLASS='trainer',MEM='20G',SWAP='512M',ATTENDED_SMOKE='false',CUDA_PRODUCER_GUARD='false',POWER_BENCHMARK_SCOPE_JSON='',POWER_BENCHMARK_SCOPE_SHA256='');script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in state.items())+vars+functions+'validate_target_command(){\n'+dispatch+'return 88\n}\n';base=[state['CANONICAL_TRAINER_PYTHON'],'-m','gx1.audit.native_future_state_m5_side_mean_full_tail_v1','--v3-m5-side-mean-full-tail-plan-sha256',f['digest']]
    for argv,expected in((base,0),(base+['--preflight'],0),(base+['--resume'],75),(['python',*base[1:]],75),(base[:3]+['--v3-m5-side-mean-full-tail-plan-sha256='+f['digest']],75)):
        tail='validate_target_command '+' '.join(map(shlex.quote,argv))+'\nprintf "%s,%s,%s,%s\\n" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_MEMORY_USED_MIB"\n';r=subprocess.run(['bash','-c',script+tail],cwd=f['repo'],capture_output=True,text=True);assert r.returncode==expected,r.stderr
        if expected==0:assert r.stdout.strip()=='1800,1770,250,12288'



def hashes():
    repo=Path(g.__file__).resolve().parents[2];return {n:hashlib.sha256(subprocess.check_output(['git','show',g._V3_M5_SIDE_MEAN_FULL_TAIL_PARENT+':'+n],cwd=repo)).hexdigest()for n in OWNERS}


def test_exact_guard_projection_118_unchanged_and_two_qualified_fixes():
    proof=g.native_v3_m5_side_mean_full_tail_guard_source_bridge(hashes());assert len(proof['old_122_source_owner_reference_sha256'])==122 and len(proof['old_118_non_guard_source_owners_byte_unchanged'])==118 and len(proof['accepted_120_non_guard_source_owner_sha256'])==120 and len(proof['qualified_runtime_metadata_overrides'])==2


@pytest.mark.parametrize('bad',('hash','old_cap','new_cap','numeric'))
def test_bridge_rejects_operational_or_numerical_drift(monkeypatch,bad):
    h=hashes();repo=Path(g.__file__).resolve().parents[2]
    if bad=='hash':h[OWNERS[0]]='0'*64
    elif bad=='numeric':
        read=Path.read_bytes;target=repo/'gx1/audit/native_future_state_m5_side_mean_full_train_v1.py';monkeypatch.setattr(Path,'read_bytes',lambda p,*a,**kw:read(p,*a,**kw)+(b'\n# mutation\n'if p==target else b''))
    else:
        read=Path.read_text
        def mutate(p,*a,**kw):
            text=read(p,*a,**kw)
            if p==repo/OWNERS[0]and bad=='old_cap':text=text.replace('_MAX_MEMORY_BYTES = 20 * 1024**3','_MAX_MEMORY_BYTES = 21 * 1024**3',1)
            if p==repo/OWNERS[1]and bad=='new_cap':
                fragment=g._V3_M5_SIDE_MEAN_FULL_TAIL_SHELL_ADDITIONS[1][2];text=text.replace(fragment,fragment.replace('TRAINER_GPU_MAX_POWER_DRAW_W=250','TRAINER_GPU_MAX_POWER_DRAW_W=251'),1)
            return text
        monkeypatch.setattr(Path,'read_text',mutate)
    with pytest.raises(RuntimeError):g.native_v3_m5_side_mean_full_tail_guard_source_bridge(h)


@pytest.mark.parametrize('bad',('runtime_status','runtime_total','runtime_trap','runtime_online','runtime_owners','override_before','override_after','old_status','old_state','old_bookend','old_flags','old_review','old_backup','old_coverage','old_PT_manifest','old_PT_file','old_gate_bool','old_relaunch','old_alive'))
def test_runtime_fix_and_consumed001_fail_closed(monkeypatch,tmp_path,bad):
    f=fixture(monkeypatch,tmp_path,bad=bad)
    with pytest.raises(RuntimeError):f['call']()
    assert not f['called']
