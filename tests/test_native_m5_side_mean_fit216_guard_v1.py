"""Fresh one-pass candidate gate; synthetic JSON/files, no native payloads or models."""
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

_spec=importlib.util.spec_from_file_location('gx1_passing_m5_cold_guard_fixtures',Path(__file__).with_name('test_native_m5_side_mean_cold_guard_v1.py'))
_base=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
OWNERS=_base.OWNERS
FLAGS=_base.FLAGS
PROOF_KEYS=_base.PROOF_KEYS
NEW=('gx1/audit/native_future_state_m5_side_mean_fit216_v1.py','tests/test_native_m5_side_mean_fit216_v1.py','tests/test_native_m5_side_mean_fit216_guard_v1.py')


def fixture(monkeypatch,tmp_path,preflight=False,bad=None):
    f=_base.fixture(monkeypatch,tmp_path,'cold',preflight=True);repo,runs=f['repo'],f['runs'];evidence=runs/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001';reader=g._native_v3_development_read
    parent=copy.deepcopy(f['plan']);initial_ref=parent['initial_plan'];initial=copy.deepcopy(reader(initial_ref['path'],initial_ref['sha256']));receipt=copy.deepcopy(parent['initial_reference']);receipt_ref=parent['initial_receipt'];initial_backup_ref=parent['initial_final_backup'];initial_backup=copy.deepcopy(reader(initial_backup_ref['path'],initial_backup_ref['sha256']));initial_manifest=copy.deepcopy(reader(initial_backup['manifest']['path'],initial_backup['manifest']['sha256']))
    old_owners=dict(parent['source_owners']);anchored={n:(repo/n).read_bytes()for n in old_owners};owners=dict(old_owners)
    for name in NEW:
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic FIT216 owner\n');owners[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(old_owners)==110 and len(owners)==113
    def command(argv,**kwargs):return anchored[argv[2].split(':',1)[1]]if argv[:2]==['git','show']else'a'*40+'\n'
    monkeypatch.setattr(subprocess,'check_output',command)
    def publish(name,value):
        p=evidence/name;p.write_text(json.dumps(value));return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    def backup(name,required,source,run_id=None,lane=None,label='FINAL'):
        files={v['path']:v for v in required+[dict(path=str(repo/n),sha256=d)for n,d in source.items()]};manifest=publish(name+'_MANIFEST.json',dict(files=list(files.values())));value=dict(F_FULLFSYNC=True,separate_mac_disk=True,independent_member_readback=True,members_verified=len(files),manifest=manifest,manifest_sha256=manifest['sha256'],label=label)
        if run_id is not None:value['run_id']=run_id
        if lane is not None:value['lane']=lane
        return publish(name+'.json',value),value
    # The inherited synthetic schedule ends short; reconstruct this fixture's exact published first-pass shape.
    takes=[];offset=0
    for i in range(216):
        n=87 if i==111 else 96;takes.append(list(range(offset,offset+n)));offset+=n
    assert offset==20727
    schedule=dict(contract_sha256='a'*64,rows=20727,batch_rows=96,batches_per_pass=216,logical_batches=216,optimizer_updates=216,passes=1,drop_last=False,cohort_takes=takes,logical_step_rows=list(map(len,takes)),cohort_take_state_sha256_by_logical_batch=[hashlib.sha256(json.dumps(t).encode()).hexdigest()for t in takes],update_flags=[True]*216)
    initial['schedule']=copy.deepcopy(schedule);runtime=dict(source_commit='a'*40,gpu={'name':'synthetic'},library_versions={'torch':'synthetic'});parent['source_commit']=g._V3_M5_SIDE_MEAN_FIT216_PARENT
    parent_ref=dict(path=str(repo/'configs/research/NATIVE_V3_M5_SIDE_MEAN_COLD_QUALIFICATION_20261128_001_COLD.json'),sha256='cfe9c15b6f47c171882ce903a92c89ce6da6378c593b581e28b4979d7905f72a')
    reference_ref=parent['reference_plan'];reference=copy.deepcopy(reader(reference_ref['path'],reference_ref['sha256']));reference['source_commit']=g._V3_M5_SIDE_MEAN_FIT216_PARENT
    basis=dict(candidate_design=initial['metadata']['candidate_design'],own_INITIAL_plan=initial_ref,own_INITIAL_receipt=receipt_ref,own_INITIAL_cohort_score=parent['initial_score'],own_INITIAL_final_backup=initial_backup_ref,cold_reference_plan=reference_ref,cold_replay_plan=parent_ref,cold_source_qualification=publish('FIT216_COLD_SOURCE_QUALIFICATION.json',{'status':'PASS'}));mapped=[(initial_ref,initial),(receipt_ref,receipt),(initial_backup_ref,initial_backup),(initial_backup['manifest'],initial_manifest),(parent_ref,parent),(reference_ref,reference)];closed_lanes={};proof=dict.fromkeys(PROOF_KEYS,'b'*64);lane_objects={}
    for lane,role,lp,pref in [('reference','cold_reference',reference,reference_ref),('cold','cold_replay',parent,parent_ref)]:
        claim_ref=publish('FIT216_'+lane+'_CLAIM.json',dict(plan=pref,remaining_invocations=0,relaunch_allowed=False,process_identity=dict(pid=99999999,start_ticks=1,boot_id='synthetic')));receipts={};cprefs=[];cursor_values={}
        for cursor in([1,2]if lane=='reference'else[2]):
            cr=dict(logical_cursor=cursor,optimizer_updates=cursor,original_plan=reference_ref,execution_plan=pref,producer_lane=lane,trajectory_sha256=lp['metadata']['trajectory']['contract_sha256'],proof=copy.deepcopy(proof),checkpoint=dict(path=str(runs/('FIT216_'+lane)/('CURSOR%03d.pt'%cursor)),sha256=str(cursor)*64));cref=publish('FIT216_'+lane+'_CURSOR%03d.json'%cursor,cr);receipts[str(cursor)]=cref;cursor_values[str(cursor)]=cr;cprefs.extend([cref,cr['checkpoint']]);mapped.append((cref,cr))
        state=dict(status='PASS',final_full10_proof=copy.deepcopy(proof),model_optimizer_RNG_reloaded_as_cleanup=False);state_ref=publish('FIT216_'+lane+'_STATE.json',state);result=dict(status='COMPLETE_V3_M5_SIDE_MEAN_REFERENCE'if lane=='reference'else'COMPLETE_V3_M5_SIDE_MEAN_COLD',error=None,plan=pref,claim=claim_ref,bookends=dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'),True),report=dict(counts=g._native_v3_m5_side_mean_cold_limits(lane),full_cursor2_proof=copy.deepcopy(proof),checkpoint_receipts=receipts,state_invariants=state_ref));result_ref=publish('FIT216_'+lane+'_RESULT.json',result);terminal=dict(status='COMPLETE',exit_code=0,plan=pref,claim=claim_ref,result=result_ref,remaining_invocations=0,relaunch_allowed=False);terminal_ref=publish('FIT216_'+lane+'_TERMINAL.json',terminal);accept=dict(status='COMPLETE',plan=pref,result=result_ref,terminal=terminal_ref,claim=claim_ref,actual_process_gone=True,all_bookends_pass=True,hardware_guard_accepted=True);accept_ref=publish('FIT216_'+lane+'_ACCEPTANCE.json',accept)
        backup_ref,backup_value=backup('FIT216_'+lane+'_FINAL',[pref,result_ref,terminal_ref,claim_ref,*cprefs],old_owners,g._V3_M5_SIDE_MEAN_COLD_NAME,lane);basis[role+'_acceptance']=accept_ref;basis[role+'_final_backup']=backup_ref;closed_lanes[lane]=dict(status='CLOSED_CONSUMED_COMPLETE',plan=pref,execution_authorized=False,training_authorized=False,optimizer_authorized=False,relaunch_allowed=False,remaining_invocations=0,final_backup=backup_ref);mapped.extend([(state_ref,state),(result_ref,result),(terminal_ref,terminal),(accept_ref,accept),(backup_ref,backup_value)]);lane_objects[lane]=dict(result=result,state=state,accept=accept,cursors=cursor_values,backup=backup_value)
    final=dict(status='PASS',reference_final_backup=basis['cold_reference_final_backup'],cold_final_backup=basis['cold_replay_final_backup'],source_qualification=basis['cold_source_qualification'],all10_equal=True,all110_source_and_own_terminal_checkpoint_files_covered=True,technical_weights_never_MAIN_initializer=True);final_ref=publish('FIT216_COLD_FINAL_BINDING.json',final);review=dict(status='PASS',all10_CURSOR2_equal=True,observer_OFF_ON_all10_equal=True,restored_authentic_reference_CURSOR1=True,same_trajectory=True,all625TRAIN_modes_60NP_gradNone_unchanged=True);review_ref=publish('FIT216_COLD_ACTUAL_REVIEW.json',review);basis.update(cold_final_binding=final_ref,cold_actual_review=review_ref);mapped.extend([(final_ref,final),(review_ref,review)])
    matched_ref=publish('FIT216_ORIGINAL_PASS1.json',dict(phase='PASS1',rows=20727));matched=json.loads(Path(matched_ref['path']).read_text());frozen=dict(contract_sha256=schedule['contract_sha256'],rows=20727,batch_rows=96,passes=1,logical_batches=216,optimizer_updates=216,drop_last=False,short_batch_indices=[111],short_batch_rows=87,final_batch_rows=96);design_ref=dict(path=str(evidence/'V3_M5_SIDE_MEAN_FIT216_DESIGN_20261128_001.json'),sha256='36927ed5aebb7bc7552b8ac9662332fabf13b5392319ad119b2128ab13ef9897');scope='One fixed20727-row development TRAIN cohort fit; not whole354550-row TRAIN/full epoch or latergeneralization.'
    design=dict(schema_version='gx1_m5_side_mean_fit216_design_v1',experiment_id=g._V3_M5_SIDE_MEAN_FIT216_NAME,stage=g._V3_M5_SIDE_MEAN_FIT216_STAGE,source=dict(parent_plan=parent_ref,parent_code_commit=g._V3_M5_SIDE_MEAN_FIT216_PARENT),basis=basis,training_objective='M5_side_mean',backbone_gradient_policy=None,scope=scope,model_contract=copy.deepcopy(initial['model_contract']),physical_input_identity=copy.deepcopy(initial['physical_input_identity']),fresh_initial=dict(factory_model_state_sha256=receipt['model_state_sha256'],factory_RNG_sha256=receipt['rng_sha256']),recipe=copy.deepcopy(initial['training_recipe']),schedule=frozen,limits=g._native_v3_m5_side_mean_fit216_limits(),execution=g._native_v3_development_execution('warm'),scoring=dict(evaluation=dict(reference_original_same_budget_PASS1=matched_ref)))
    bridge=dict(producer_commit=g._V3_M5_SIDE_MEAN_FIT216_PARENT,owners={n:dict(original_sha256='f'*64,current_sha256=owners[n])for n in OWNERS});physical=copy.deepcopy(initial['physical_metadata']);physical['runtime']=runtime;trajectory=dict(schema_version='gx1_v3_m5_side_mean_fit216_trajectory_v1',contract_sha256='d'*64,design=design_ref,initial_plan=initial_ref,initial_receipt=receipt_ref,initial_cohort_score=basis['own_INITIAL_cohort_score'],model_contract=copy.deepcopy(initial['model_contract']),physical_input_identity=copy.deepcopy(initial['physical_input_identity']),training_objective='M5_side_mean',recipe=copy.deepcopy(design['recipe']),schedule=copy.deepcopy(schedule),runtime_compatibility={k:runtime[k]for k in('gpu','library_versions')},source_owners=copy.deepcopy(owners));inputs=copy.deepcopy(parent['inputs']);inputs.update({'m5_side_mean_fit216_'+k:v for k,v in basis.items()});inputs.update(m5_side_mean_fit216_design=design_ref,m5_side_mean_fit216_original_PASS1=matched_ref)
    plan=dict(schema_version='gx1_native_v3_m5_side_mean_fit216_plan_v1',stage=g._V3_M5_SIDE_MEAN_FIT216_STAGE,source_commit='a'*40,source_owners=copy.deepcopy(owners),source_reference_plan=parent_ref,guard_source_bridge=copy.deepcopy(bridge),design=design_ref,output_root=str(runs/g._V3_M5_SIDE_MEAN_FIT216_NAME),metadata=dict(initial_plan=initial_ref,initial_receipt=copy.deepcopy(receipt),trajectory=trajectory,runtime=runtime,target_contract=physical['target_contract']),physical_metadata=physical,initial_plan=initial_ref,initial_receipt=receipt_ref,initial_reference=copy.deepcopy(receipt),initial_score=basis['own_INITIAL_cohort_score'],initial_final_backup=initial_backup_ref,matched_original_PASS1=matched_ref,training_objective='M5_side_mean',training_objective_contract=copy.deepcopy(initial['training_objective_contract']),legacy_prior_and_score_objective_contract=copy.deepcopy(initial['legacy_prior_and_score_objective_contract']),model_contract=copy.deepcopy(initial['model_contract']),physical_input_identity=copy.deepcopy(initial['physical_input_identity']),backbone_gradient_policy=None,recipe=copy.deepcopy(design['recipe']),schedule=copy.deepcopy(schedule),selection=copy.deepcopy(initial['selection']),inputs=inputs,actual_phase='FINAL216',numeric_owner_phase='PASS1',starting_cursor=0,ending_cursor=216,checkpoint_cursors=[216],observer_enabled=True,limits=g._native_v3_m5_side_mean_fit216_limits(),execution=g._native_v3_development_execution('warm'),execution_profile=g._V3_M5_SIDE_MEAN_FIT216_PROFILE,scope=scope)
    if bad=='schema':plan['schema_version']='old'
    if bad=='profile':plan['execution_profile']='old'
    if bad=='root':plan['output_root']='/tmp/arbitrary'
    if bad=='limits':plan['limits']['scoring_forwards']=82
    if bad=='bool_counter':plan['limits']['checkpoint_loads']=False
    if bad=='wrong_truth':plan['limits']['truth_fields_decoded']=16
    if bad=='extra_update':plan['limits']['optimizer_steps']+=1
    if bad=='model':plan['model_contract']={}
    if bad=='recipe':plan['recipe']=initial['recipe']
    if bad=='observer':plan['observer_enabled']=False
    if bad=='takes':plan['schedule']['cohort_takes'][0][0]+=1
    if bad=='short_order':plan['schedule']['logical_step_rows'][111]=96
    if bad=='bool_cursor':plan['starting_cursor']=False
    if bad=='extra_lane':plan['lane']='cold'
    if bad=='wrong_loss':plan['training_objective']='old'
    if bad=='metadata':plan['metadata']['original']={}
    if bad=='initial_reference':plan['initial_reference']={}
    if bad=='wrong_initial_state':receipt['model_state_sha256']='0'*64
    if bad=='initial_as_training_checkpoint':receipt['schema_version']='gx1_native_future_state_training_checkpoint_v1'
    if bad=='initial_backup_unverified':initial_backup['F_FULLFSYNC']=False
    if bad=='initial_backup_coverage':initial_manifest['files']=[v for v in initial_manifest['files']if v!=receipt['checkpoint']]
    if bad=='input':plan['inputs']['target_arrays']={}
    if bad=='extra_input':plan['inputs']['arbitrary_payload']={}
    if bad=='owner':plan['source_owners'][NEW[0]]='0'*64
    if bad=='extra_owner':plan['source_owners']['unowned.py']='0'*64
    if bad=='bridge':plan['guard_source_bridge']={**bridge,'extra':True}
    if bad=='actual_phase':plan['actual_phase']='PASS1'
    if bad=='numeric_phase':plan['numeric_owner_phase']='PASS2'
    if bad=='original_score':matched['phase']='PASS2'
    if bad=='legacy_baseline':plan['matched_original_PASS1']=parent['initial_score']
    if bad=='cold_acceptance':lane_objects['cold']['accept']['hardware_guard_accepted']=False
    if bad=='cold_incomplete':lane_objects['cold']['result']['status']='FAILED_CONSUMED'
    if bad=='cold_counts':lane_objects['cold']['result']['report']['counts']['optimizer_steps']=2
    if bad=='cold_state':lane_objects['cold']['state']['status']='FAIL'
    if bad=='cold_proof':lane_objects['cold']['result']['report']['full_cursor2_proof']['rng_state']='0'*64
    if bad=='cold_cursor_producer':lane_objects['cold']['cursors']['2']['original_plan']=initial_ref
    if bad=='cold_cursor_missing':lane_objects['cold']['result']['report']['checkpoint_receipts']={}
    if bad=='cold_backup_unverified':lane_objects['cold']['backup']['independent_member_readback']=False
    if bad=='cold_final_binding':final['all10_equal']=False
    path=repo/'configs/research'/(g._V3_M5_SIDE_MEAN_FIT216_NAME+'.json');path.write_text(json.dumps(plan));digest=hashlib.sha256(path.read_bytes()).hexdigest();binding=dict(path=str(path),sha256=digest);output=runs/g._V3_M5_SIDE_MEAN_FIT216_NAME;pp=repo/'NEXT_RUN_POLICY.json';policy=json.loads(pp.read_text())
    for flag in FLAGS:policy[flag]=not preflight and flag in FLAGS[:2]
    policy[g._V3_M5_SIDE_MEAN_COLD_STAGE]=dict(status='CLOSED_CONSUMED_COMPLETE',remaining_invocations=0,execution_authorized=False,training_authorized=False,optimizer_authorized=False,relaunch_allowed=False,final_binding=final_ref,lane_gates=closed_lanes)
    gate=dict(status='PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_FIT216',plan=binding,design=design_ref,source_preparation_authorized=True,execution_authorized=not preflight,training_authorized=not preflight,optimizer_authorized=not preflight,remaining_invocations=int(not preflight),relaunch_allowed=False,test_authorized=False,spending_authorized=False)
    qref=publish('FIT216_OWN_SOURCE_QUALIFICATION.json',{'status':'PASS'});pfref=publish('FIT216_OWN_PREFLIGHT.json',{'status':'PREFLIGHT_V3_M5_SIDE_MEAN_FIT216_METADATA_ONLY'});sref,svalue=backup('FIT216_OWN_SOURCE',[binding,design_ref,qref,pfref],owners,g._V3_M5_SIDE_MEAN_FIT216_NAME,label='SOURCE');gate.update(source_qualification=qref,preflight=pfref,source_backup=sref);mapped.extend([(design_ref,design),(matched_ref,matched),(sref,svalue)]);policy[g._V3_M5_SIDE_MEAN_FIT216_STAGE]=gate
    if bad=='spent':gate['remaining_invocations']=0
    if bad=='bool_gate':gate['remaining_invocations']=True
    if bad=='training_authority':gate['training_authorized']=False
    if bad=='optimizer_authority':gate['optimizer_authorized']=False
    if bad=='false_training_flags':policy['training_enabled']=False
    if bad=='other_open':policy['native_v3_m5_side_mean_initial_20261128_001']['execution_authorized']=True
    if bad=='other_lane_open':closed_lanes['cold']['optimizer_authorized']=True
    if bad=='source_backup_unverified':svalue['F_FULLFSYNC']=False
    if bad=='source_backup_missing':gate.pop('source_backup')
    if bad=='source_preflight_missing':gate.pop('preflight')
    pp.write_text(json.dumps(policy))
    if not preflight:(evidence/'V3_M5_SIDE_MEAN_FIT216_ADMITTED_POLICY_20261128_001.json').write_bytes(b'{}'if bad=='snapshot'else pp.read_bytes())
    if bad=='existing':output.mkdir()
    def adapted(candidate,candidate_digest=None):
        for ref,value in mapped:
            if str(candidate)==ref['path']:
                assert candidate_digest==ref['sha256'];return value
        return reader(candidate,candidate_digest)
    monkeypatch.setattr(g,'_native_v3_development_read',adapted);monkeypatch.setattr(g,'_native_v3_m5_side_mean_fit216_source_reference',lambda:(parent_ref,parent));monkeypatch.setattr(g,'native_v3_m5_side_mean_fit216_guard_source_bridge',lambda*a,**k:bridge)
    stopped=[]
    def dead(identity):
        stopped.append(identity)
        if bad=='cold_alive':raise RuntimeError('parent still alive')
    monkeypatch.setattr(g,'_native_v3_m5_side_mean_cold_parent_stopped',dead)
    argv=[str(repo/NEW[0]),'--v3-m5-side-mean-fit216-plan-sha256',digest]+(['--preflight']if preflight else[])
    if bad=='argv':argv+=['--epochs','1']
    monkeypatch.setattr(sys,'argv',argv)
    for key in list(os.environ):
        if key.startswith('GX1_NATIVE_'):monkeypatch.delenv(key)
    env=dict(GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216='true',GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216_PLAN_SHA256=digest,GX1_TRAINER_MAX_WALL_SECONDS='1800',GX1_TRAINER_MODEL_MAX_WALL_SECONDS='1770')
    if bad=='hardware_env':env['GX1_TRAINER_GPU_MAX_POWER_DRAW_W']='251'
    if bad=='legacy_env':env['GX1_NATIVE_V3_M5_SIDE_MEAN_COLD']='true'
    if bad=='unknown_env':env['GX1_NATIVE_V3_M5_SIDE_MEAN_FIT216_EXTRA']='false'
    for key,value in env.items():monkeypatch.setenv(key,value)
    return dict(f,plan=plan,path=path,digest=digest,output=output,stopped=stopped,call=lambda:g.require_native_v3_m5_side_mean_fit216_execution(plan_sha256=digest))


@pytest.mark.parametrize('preflight',(False,True))
def test_exact_one_pass_gate_with_fresh_INITIAL_and_both_closed_cold_lanes(monkeypatch,tmp_path,preflight):
    f=fixture(monkeypatch,tmp_path,preflight);proof=f['call']()
    assert proof['preflight']is preflight and proof['training_authority_granted']is proof['optimizer_authority_granted']is(not preflight)
    assert proof['main_fit_authority_granted']is False and f['called']==['cuda']and len(f['stopped'])==2 and not f['output'].exists()
    assert len(f['plan']['source_owners'])==113 and f['plan']['schedule']['logical_step_rows'][111]==87


@pytest.mark.parametrize('preflight',(False,True))
@pytest.mark.parametrize('flag',FLAGS)
def test_each_global_flag_is_exact_and_typed(monkeypatch,tmp_path,preflight,flag):
    f=fixture(monkeypatch,tmp_path,preflight);pp=f['repo']/'NEXT_RUN_POLICY.json';p=json.loads(pp.read_text());p[flag]=not p[flag];pp.write_text(json.dumps(p))
    with pytest.raises(RuntimeError):f['call']()
    assert not f['called']


@pytest.mark.parametrize('bad',('schema','profile','root','limits','bool_counter','wrong_truth','extra_update','model','recipe','observer','takes','short_order','bool_cursor','extra_lane','wrong_loss','metadata','initial_reference','wrong_initial_state','initial_as_training_checkpoint','initial_backup_unverified','initial_backup_coverage','input','extra_input','owner','extra_owner','bridge','actual_phase','numeric_phase','original_score','legacy_baseline','cold_acceptance','cold_incomplete','cold_counts','cold_state','cold_proof','cold_cursor_producer','cold_cursor_missing','cold_backup_unverified','cold_final_binding','cold_alive','spent','bool_gate','training_authority','optimizer_authority','false_training_flags','other_open','other_lane_open','source_backup_unverified','source_backup_missing','source_preflight_missing','snapshot','existing','argv','hardware_env','legacy_env','unknown_env'))
def test_changed_contract_or_consumed_authority_cannot_reach_constructor(monkeypatch,tmp_path,bad):
    f=fixture(monkeypatch,tmp_path,bad=bad)
    with pytest.raises((RuntimeError,KeyError)):f['call']()
    assert not f['called']


def test_shell_exact_new_cli_and_preserved_warm_caps(monkeypatch,tmp_path):
    f=fixture(monkeypatch,tmp_path);variables,functions,dispatch,_=[x[2]for x in g._V3_M5_SIDE_MEAN_FIT216_SHELL_ADDITIONS];functions=functions.replace('/home/andre2/GX1_RUNS',str(f['runs']))
    assert '--v3-m5-side-mean-fit216-plan-sha256'in functions and '--v3-m5-side-mean-fit216-plan-sha256'in dispatch
    assert '--v3-m5-side-mean-initial-plan-sha256'not in functions+dispatch
    state=dict(REPO_ROOT=str(f['repo']),CANONICAL_TRAINER_PYTHON=str(f['repo']/'.venv/bin/python'),JOB_CLASS='trainer',MEM='20G',SWAP='512M',ATTENDED_SMOKE='false',CUDA_PRODUCER_GUARD='false',POWER_BENCHMARK_SCOPE_JSON='',POWER_BENCHMARK_SCOPE_SHA256='')
    script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in state.items())+variables+functions+'validate_target_command(){\n'+dispatch+'return 88\n}\n';base=[state['CANONICAL_TRAINER_PYTHON'],'-m','gx1.audit.native_future_state_m5_side_mean_fit216_v1','--v3-m5-side-mean-fit216-plan-sha256',f['digest']]
    for argv,expected in[(base,0),(base+['--preflight'],0),(base+['--epochs','1'],75),(base+['--lane','cold'],75),(['python',*base[1:]],75),(base[:3]+['--v3-m5-side-mean-fit216-plan-sha256='+f['digest']],75)]:
        tail='validate_target_command '+' '.join(map(shlex.quote,argv))+'\nprintf "%s,%s,%s,%s\\n" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_MEMORY_USED_MIB"\n';r=subprocess.run(['bash','-c',script+tail],cwd=f['repo'],capture_output=True,text=True);assert r.returncode==expected,r.stderr
        if expected==0:assert r.stdout.strip()=='1800,1770,250,12288'


def _guard_hashes():
    repo=Path(g.__file__).resolve().parents[2];return {n:hashlib.sha256(subprocess.check_output(['git','show',g._V3_M5_SIDE_MEAN_FIT216_PARENT+':'+n],cwd=repo)).hexdigest()for n in OWNERS}


def test_bridge_preserves_all110_qualified_sources_and_old_resource_routes():
    p=g.native_v3_m5_side_mean_fit216_guard_source_bridge(_guard_hashes());assert p['old_guard_routes_preserved']and p['old_numeric_resource_environment_function_unchanged']and len(p['old_110_source_owners_byte_unchanged'])==110


@pytest.mark.parametrize('bad',('producer_hash','old_cap','new_cap','numerics'))
def test_bridge_rejects_old_or_new_cap_or_numerical_change(monkeypatch,bad):
    hashes=_guard_hashes();repo=Path(g.__file__).resolve().parents[2]
    if bad=='producer_hash':hashes[OWNERS[0]]='0'*64
    elif bad=='numerics':
        read=Path.read_bytes;target=repo/'gx1/contracts/market_state_ta_integrated_objective_v1.py';monkeypatch.setattr(Path,'read_bytes',lambda p,*a,**k:read(p,*a,**k)+(b'\n# mutation\n'if p==target else b''))
    else:
        read=Path.read_text
        def changed(path,*a,**kw):
            s=read(path,*a,**kw)
            if path==repo/OWNERS[0]and bad=='old_cap':s=s.replace('_MAX_MEMORY_BYTES = 20 * 1024**3','_MAX_MEMORY_BYTES = 21 * 1024**3',1)
            if path==repo/OWNERS[1]and bad=='new_cap':
                part=g._V3_M5_SIDE_MEAN_FIT216_SHELL_ADDITIONS[1][2];s=s.replace(part,part.replace('TRAINER_GPU_MAX_POWER_DRAW_W=250','TRAINER_GPU_MAX_POWER_DRAW_W=251'),1)
            return s
        monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(RuntimeError):g.native_v3_m5_side_mean_fit216_guard_source_bridge(hashes)
