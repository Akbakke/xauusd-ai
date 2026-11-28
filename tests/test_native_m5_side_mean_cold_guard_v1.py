"""Own two-step/cold lane gate; synthetic JSON/files only, no native payloads."""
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

_spec=importlib.util.spec_from_file_location('gx1_passing_m5_INITIAL_guard_fixtures',Path(__file__).with_name('test_native_m5_side_mean_initial_guard_v1.py'))
_base=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
OWNERS=_base.OWNERS
FLAGS=_base.FLAGS
NEW=('gx1/audit/native_future_state_m5_side_mean_cold_v1.py','tests/test_native_m5_side_mean_cold_v1.py','tests/test_native_m5_side_mean_cold_guard_v1.py')
PROOF_KEYS=('trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores')


def fixture(monkeypatch,tmp_path,lane='reference',preflight=False,bad=None):
    f=_base.fixture(monkeypatch,tmp_path,preflight=True);repo,runs=f['repo'],f['runs'];evidence=runs/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001';initial=copy.deepcopy(f['plan'])
    initial_ref=dict(path=str(repo/'configs/research/NATIVE_V3_M5_SIDE_MEAN_INITIAL_20261128_001.json'),sha256='c3341341fc8f03cdd0e62d2491d80fb1bbca3b22f5e61c583962b1e89669d41b')
    owners=dict(initial['source_owners']);anchored={n:(repo/n).read_bytes()for n in owners}
    for name in NEW:
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic cold owner\n');owners[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(initial['source_owners'])==107 and len(owners)==110
    def command(argv,**kwargs):return anchored[argv[2].split(':',1)[1]]if argv[:2]==['git','show']else'a'*40+'\n'
    monkeypatch.setattr(subprocess,'check_output',command)
    def publish(name,value):
        p=evidence/name;p.write_text(json.dumps(value));return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    runtime=dict(source_commit='a'*40,gpu={'name':'synthetic'},library_versions={'torch':'synthetic'})
    recipe=dict(seed=20260911,passes=1,train_batch_rows=96,eval_batch_rows=256,gradient_clip_norm=1.,scheduler=None,optimizer={'lr':.0001,'betas':[.9,.999],'weight_decay':.0001,'eps':1e-8})
    initial['training_recipe']=copy.deepcopy(recipe)
    takes=[list(range(i*96,(i+1)*96))for i in range(215)]+[list(range(215*96,20727))]
    hashes=[hashlib.sha256(json.dumps(take).encode()).hexdigest()for take in takes]
    initial['schedule']=dict(contract_sha256='a'*64,rows=20727,batch_rows=96,batches_per_pass=216,logical_batches=216,cohort_takes=takes,logical_step_rows=[len(t)for t in takes],cohort_take_state_sha256_by_logical_batch=hashes,update_flags=[True]*216)
    checkpoint=dict(path=str(runs/'NATIVE_V3_M5_SIDE_MEAN_INITIAL_20261128_001/INITIAL.pt'),sha256='c0734c006812721f718a6d800ff5666c6464d078ac4fce9f1b0d313bda50ab18')
    receipt=dict(schema_version='gx1_native_provider_hlc_fresh_initial_checkpoint_v1',initial_only=True,optimizer_updates=0,plan=initial_ref,checkpoint=checkpoint,model_state_sha256='6e9f38dd61feefb7885a67fc74733efb2bcf9ea4bdeed1c336ec0526fab32d98',rng_sha256='343bc9e441680c73e99ed7fe89595ed2d423ac91b7f2071cb19d74043494305d',model_contract_sha256=initial['model_contract']['contract_sha256'],physical_input_identity=initial['physical_input_identity'])
    receipt_ref=publish('SYNTHETIC_OWN_INITIAL.json',receipt);claim_ref=publish('SYNTHETIC_INITIAL_CLAIM.json',dict(plan=initial_ref,remaining_invocations=0,relaunch_allowed=False));state_ref=publish('SYNTHETIC_INITIAL_STATE.json',{'status':'PASS'})
    initial_result=dict(status='COMPLETE_V3_M5_SIDE_MEAN_INITIAL',error=None,plan=initial_ref,claim=claim_ref,bookends=dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'),True),report=dict(initial_checkpoint=receipt_ref,initial_reference=receipt,initial_state_sha256=receipt['model_state_sha256'],initial_rng_sha256=receipt['rng_sha256'],state_invariants=state_ref))
    initial_result_ref=publish('SYNTHETIC_INITIAL_RESULT.json',initial_result);initial_terminal=dict(status='COMPLETE',exit_code=0,plan=initial_ref,claim=claim_ref,result=initial_result_ref,remaining_invocations=0,relaunch_allowed=False);initial_terminal_ref=publish('SYNTHETIC_INITIAL_TERMINAL.json',initial_terminal)
    acceptance=dict(status='COMPLETE',plan=initial_ref,result=initial_result_ref,terminal=initial_terminal_ref,claim=claim_ref,actual_process_gone=True,all_bookends_pass=True,hardware_guard_accepted=True);acceptance_ref=publish('SYNTHETIC_INITIAL_ACCEPTANCE.json',acceptance)
    basis=dict(accepted_INITIAL_plan=initial_ref,accepted_INITIAL_result=initial_result_ref,accepted_INITIAL_terminal=initial_terminal_ref,INITIAL_acceptance=acceptance_ref,INITIAL_actual_review=publish('SYNTHETIC_INITIAL_REVIEW.json',{'status':'PASS'}),INITIAL_source_qualification=initial['source_qualification'],candidate_design=initial['metadata']['candidate_design'],own_INITIAL_checkpoint=checkpoint,own_INITIAL_receipt=receipt_ref,own_cohort_INITIAL_score=publish('SYNTHETIC_COHORT_INITIAL_SCORE.json',{'rows':20727}),own_full_INITIAL_score=publish('SYNTHETIC_WHOLE_INITIAL_SCORE.json',{'rows':354550}))
    candidate=dict(model_contract=initial['model_contract'],physical_input_identity=initial['physical_input_identity'],training_objective='M5_side_mean',factory_model_state_sha256=receipt['model_state_sha256'],factory_RNG_sha256=receipt['rng_sha256'])
    backup_ref=dict(path=str(evidence/'V3_M5_SIDE_MEAN_INITIAL_FINAL_BACKUP_20261128_001.json'),sha256='96885938c4fa33825479b83777a2b69b012e8362b38f89472b7c55dfdec0e799')
    coverage=[initial_ref,*basis.values(),claim_ref,state_ref,*[dict(path=str(repo/n),sha256=d)for n,d in initial['source_owners'].items()]];dedup={v['path']:v for v in coverage}
    for i in range(187-len(dedup)):
        path=str(evidence/('SYNTHETIC_INITIAL_FINAL_EXTRA_%03d.json'%i));dedup[path]=dict(path=path,sha256=hashlib.sha256(path.encode()).hexdigest())
    members=list(dedup.values())
    if bad=='initial_backup_coverage':members=[v for v in members if v!=checkpoint]
    manifest_ref=publish('SYNTHETIC_INITIAL_FINAL_MANIFEST.json',dict(files=members));backup=dict(F_FULLFSYNC=True,separate_mac_disk=True,independent_member_readback=True,members_verified=187,legacy_checkpoint_initializer_used=False,manifest=manifest_ref,manifest_sha256=manifest_ref['sha256'])
    design_ref=dict(path=str(evidence/'V3_M5_SIDE_MEAN_COLD_QUALIFICATION_DESIGN_20261128_001.json'),sha256='1b10885407e98ea07f639c50524997b894d4cc0bdb6cdb0b319dbbfeb8bee714')
    prefix=dict(batches_per_pass=216,cohort_takes=takes[:2],logical_step_rows=[96,96],cohort_take_state_sha256_by_logical_batch=hashes[:2],update_flags=[True,True])
    design=dict(schema_version='gx1_native_v3_m5_side_mean_cold_qualification_design_v1',experiment_id=g._V3_M5_SIDE_MEAN_COLD_NAME,stage=g._V3_M5_SIDE_MEAN_COLD_STAGE,basis=basis,candidate=candidate,technical_prefix=prefix,training_recipe=copy.deepcopy(recipe),lanes={v:dict(starting_cursor=0 if v=='reference'else 1,limits=g._native_v3_m5_side_mean_cold_limits(v))for v in('reference','cold')})
    schedule=dict(rows=20727,batch_rows=96,batches_per_pass=216,logical_batches=2,optimizer_updates=2,**{k:copy.deepcopy(v)for k,v in prefix.items()if k!='batches_per_pass'})
    trajectory=dict(contract_sha256='d'*64,design=design_ref,initial_plan=initial_ref,initial_receipt=receipt_ref,initial_cohort_score=basis['own_cohort_INITIAL_score'],model_contract=initial['model_contract'],physical_input_identity=initial['physical_input_identity'],training_objective='M5_side_mean',recipe=copy.deepcopy(recipe),schedule=schedule,source_owners=owners,technical_weights_never_initializer=True)
    bridge=dict(producer_commit=g._V3_M5_SIDE_MEAN_COLD_PARENT,owners={n:dict(original_sha256='f'*64,current_sha256=owners[n])for n in OWNERS});physical=copy.deepcopy(initial['physical_metadata']);physical['runtime']=runtime
    inputs=copy.deepcopy(initial['inputs']);inputs['m5_side_mean_cold_design']=design_ref;inputs.update({'m5_side_mean_cold_'+k:v for k,v in basis.items()})
    def lane_plan(which):
        return dict(schema_version='gx1_native_v3_m5_side_mean_cold_plan_v1',stage=g._V3_M5_SIDE_MEAN_COLD_STAGE,lane=which,source_commit='a'*40,source_owners=copy.deepcopy(owners),source_reference_plan=initial_ref,guard_source_bridge=copy.deepcopy(bridge),design=design_ref,output_root=str(runs/(g._V3_M5_SIDE_MEAN_COLD_NAME+'_'+which)),metadata=dict(initial_plan=initial_ref,initial_receipt=copy.deepcopy(receipt),trajectory=copy.deepcopy(trajectory),runtime=runtime,target_contract=physical['target_contract']),physical_metadata=copy.deepcopy(physical),initial_plan=initial_ref,initial_receipt=receipt_ref,initial_checkpoint=checkpoint,initial_reference=copy.deepcopy(receipt),initial_score=basis['own_cohort_INITIAL_score'],initial_final_backup=backup_ref,training_objective='M5_side_mean',training_objective_contract=copy.deepcopy(initial['training_objective_contract']),legacy_prior_and_score_objective_contract=copy.deepcopy(initial['legacy_prior_and_score_objective_contract']),model_contract=copy.deepcopy(initial['model_contract']),physical_input_identity=copy.deepcopy(initial['physical_input_identity']),backbone_gradient_policy=None,recipe=copy.deepcopy(recipe),schedule=copy.deepcopy(schedule),selection=copy.deepcopy(initial['selection']),inputs=copy.deepcopy(inputs),parents={},starting_cursor=0 if which=='reference'else 1,ending_cursor=2,checkpoint_cursors=[1,2]if which=='reference'else[2],observer_enabled=which=='cold',technical_weights_never_initializer=True,limits=g._native_v3_m5_side_mean_cold_limits(which),execution=g._native_v3_development_execution('warm'),execution_profile=g._V3_M5_SIDE_MEAN_COLD_PROFILE)
    reference=lane_plan('reference');reference_path=repo/'configs/research'/(g._V3_M5_SIDE_MEAN_COLD_NAME+'_REFERENCE.json');reference_path.write_text(json.dumps(reference));reference_ref=dict(path=str(reference_path),sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest())
    refsnapshot=publish('SYNTHETIC_REFERENCE_ADMITTED_POLICY.json',{});refclaim_ref=publish('SYNTHETIC_REFERENCE_CLAIM.json',dict(plan=reference_ref,remaining_invocations=0,relaunch_allowed=False,admitted_policy_snapshot=refsnapshot,process_identity=dict(pid=99999999,start_ticks=1,boot_id='synthetic')))
    cursor_receipts={};cursor_refs={}
    for i in(1,2):
        cr=dict(logical_cursor=i,optimizer_updates=i,original_plan=reference_ref,execution_plan=reference_ref,producer_lane='reference',trajectory_sha256=trajectory['contract_sha256'],proof=dict.fromkeys(PROOF_KEYS,'b'*64),checkpoint=dict(path=str(runs/(g._V3_M5_SIDE_MEAN_COLD_NAME+'_reference')/('CURSOR%03d.pt'%i)),sha256=str(i)*64))
        cursor_receipts[str(i)]=cr;cursor_refs[str(i)]=publish('SYNTHETIC_REFERENCE_CURSOR%03d.json'%i,cr)
    ref_result=dict(status='COMPLETE_V3_M5_SIDE_MEAN_REFERENCE',error=None,plan=reference_ref,claim=refclaim_ref,bookends=dict.fromkeys(('plan','sources','inputs','policy','boots','HEAD'),True),report=dict(counts=g._native_v3_m5_side_mean_cold_limits('reference'),checkpoint_receipts=cursor_refs,full_cursor2_proof=cursor_receipts['2']['proof']))
    ref_result_ref=publish('SYNTHETIC_REFERENCE_RESULT.json',ref_result);ref_terminal=dict(status='COMPLETE',exit_code=0,plan=reference_ref,claim=refclaim_ref,result=ref_result_ref,remaining_invocations=0,relaunch_allowed=False);ref_terminal_ref=publish('SYNTHETIC_REFERENCE_TERMINAL.json',ref_terminal)
    rmembers=[reference_ref,ref_result_ref,ref_terminal_ref,refclaim_ref,*cursor_refs.values(),*[v['checkpoint']for v in cursor_receipts.values()],*[dict(path=str(repo/n),sha256=d)for n,d in owners.items()]]
    if bad=='reference_backup_coverage':rmembers=rmembers[:-1]
    rmanifest_ref=publish('SYNTHETIC_REFERENCE_FINAL_MANIFEST.json',dict(files=rmembers));rbackup_ref=publish('SYNTHETIC_REFERENCE_FINAL_BACKUP.json',dict(run_id=g._V3_M5_SIDE_MEAN_COLD_NAME,lane='reference',label='FINAL',F_FULLFSYNC=bad!='reference_backup_unverified',separate_mac_disk=True,independent_member_readback=True,manifest=rmanifest_ref,manifest_sha256=rmanifest_ref['sha256']))
    plan=reference if lane=='reference'else lane_plan('cold')
    if lane=='cold':
        plan.update(parents=dict(reference=dict(plan=reference_ref,result=ref_result_ref,terminal=ref_terminal_ref,claim=refclaim_ref,admitted_policy_snapshot=refsnapshot)),reference_plan=reference_ref,reference_cursor1_receipt=cursor_refs['1'],reference_cursor2_receipt=cursor_refs['2'],reference_final_backup=rbackup_ref)
        plan['inputs'].update({'m5_side_mean_cold_reference_cursor1_receipt':cursor_refs['1'],'m5_side_mean_cold_reference_cursor2_receipt':cursor_refs['2'],'m5_side_mean_cold_reference_checkpoint':cursor_receipts['1']['checkpoint'],'m5_side_mean_cold_reference_final_backup':rbackup_ref})
    if bad=='schema':plan['schema_version']='old'
    if bad=='profile':plan['execution_profile']='old'
    if bad=='root':plan['output_root']='/tmp/arbitrary'
    if bad=='limits':plan['limits']['scoring_forwards']=1
    if bad=='bool_counter':plan['limits']['checkpoint_loads']=False
    if bad=='wrong_truth':plan['limits']['truth_fields_decoded']=16
    if bad=='extra_update':plan['limits']['optimizer_steps']+=1
    if bad=='model':plan['model_contract']={}
    if bad=='recipe':plan['recipe']=initial['recipe']
    if bad=='observer':plan['observer_enabled']=not plan['observer_enabled']
    if bad=='prefix':plan['schedule']['cohort_takes'][0][0]+=1
    if bad=='pass_label':plan['schedule']['batches_per_pass']=2
    if bad=='bool_cursor':plan['starting_cursor']=False
    if bad=='metadata':plan['metadata']['original']={}
    if bad=='initial_reference':plan['initial_reference']={}
    if bad=='old_checkpoint':plan['initial_checkpoint']={}
    if bad=='wrong_loss':plan['training_objective']='old'
    if bad=='wrong_initial_state':receipt['model_state_sha256']='0'*64
    if bad=='initial_as_training_checkpoint':receipt['schema_version']='gx1_native_future_state_training_checkpoint_v1'
    if bad=='initial_acceptance':acceptance['hardware_guard_accepted']=False
    if bad=='initial_backup_unverified':backup['F_FULLFSYNC']=False
    if bad=='input':plan['inputs']['target_arrays']={}
    if bad=='extra_input':plan['inputs']['arbitrary_payload']={}
    if bad=='owner':plan['source_owners'][NEW[0]]='0'*64
    if bad=='extra_owner':plan['source_owners']['unowned.py']='0'*64
    if bad=='bridge':plan['guard_source_bridge']={**bridge,'extra':True}
    if bad=='reference_generation':reference['source_commit']='c'*40
    if bad=='reference_trajectory':plan['metadata']['trajectory']['contract_sha256']='e'*64
    if bad=='reference_incomplete':ref_result['status']='FAILED_CONSUMED'
    if bad=='reference_proof':cursor_receipts['2']['proof'].pop('rng_state')
    if bad=='reference_wrong_cursor':cursor_receipts['1']['logical_cursor']=2
    if bad=='reference_wrong_producer':cursor_receipts['1']['original_plan']=initial_ref
    if bad=='reference_checkpoint_input':plan['inputs']['m5_side_mean_cold_reference_checkpoint']=checkpoint
    path=repo/'configs/research'/(g._V3_M5_SIDE_MEAN_COLD_NAME+'_'+lane.upper()+'.json');path.write_text(json.dumps(plan));digest=hashlib.sha256(path.read_bytes()).hexdigest();output=runs/(g._V3_M5_SIDE_MEAN_COLD_NAME+'_'+lane)
    pp=repo/'NEXT_RUN_POLICY.json';policy=json.loads(pp.read_text())
    for flag in FLAGS:policy[flag]=not preflight and flag in FLAGS[:2]
    initial_gate=policy['native_v3_m5_side_mean_initial_20261128_001'];initial_gate.update(status='CLOSED_CONSUMED_COMPLETE',plan=initial_ref,remaining_invocations=0,execution_authorized=False,training_authorized=False,optimizer_authorized=False,relaunch_allowed=False,final_backup=backup_ref)
    gate=dict(status='PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_COLD_'+lane.upper(),plan=dict(path=str(path),sha256=digest),lane=lane,execution_authorized=not preflight,training_authorized=not preflight,optimizer_authorized=not preflight,remaining_invocations=int(not preflight),relaunch_allowed=False,test_authorized=False,spending_authorized=False)
    parent=dict(design=design_ref,source_preparation_authorized=True,active_lane=None if preflight else lane,remaining_invocations=int(not preflight),execution_authorized=not preflight,training_authorized=not preflight,optimizer_authorized=not preflight,relaunch_allowed=False,test_authorized=False,spending_authorized=False,initial_FINAL_backup=backup_ref,lane_gates={lane:gate})
    if lane=='cold':parent['lane_gates']['reference']=dict(status='CLOSED_CONSUMED_COMPLETE',plan=reference_ref,remaining_invocations=0,execution_authorized=False,training_authorized=False,optimizer_authorized=False,relaunch_allowed=False,final_backup=rbackup_ref)
    policy[g._V3_M5_SIDE_MEAN_COLD_STAGE]=parent
    if bad=='spent':gate['remaining_invocations']=0
    if bad=='bool_gate':gate['remaining_invocations']=True
    if bad=='training_authority':gate['training_authorized']=False
    if bad=='optimizer_authority':gate['optimizer_authorized']=False
    if bad=='parent_active':parent['active_lane']=None
    if bad=='false_training_flags':policy['training_enabled']=False
    if bad=='other_open':initial_gate['execution_authorized']=True
    pp.write_text(json.dumps(policy))
    if not preflight:(evidence/('V3_M5_SIDE_MEAN_COLD_'+lane.upper()+'_ADMITTED_POLICY_20261128_001.json')).write_bytes(b'{}'if bad=='snapshot'else pp.read_bytes())
    if bad=='existing':output.mkdir()
    read=g._native_v3_development_read
    mapped=[(initial_ref,initial),(receipt_ref,receipt),(initial_result_ref,initial_result),(initial_terminal_ref,initial_terminal),(acceptance_ref,acceptance),(backup_ref,backup),(design_ref,design),(ref_result_ref,ref_result),(ref_terminal_ref,ref_terminal),*[(cursor_refs[k],cursor_receipts[k])for k in('1','2')]]
    if lane=='cold':mapped.append((reference_ref,reference))
    def adapted(candidate,candidate_digest=None):
        for ref,value in mapped:
            if str(candidate)==ref['path']:
                assert candidate_digest==ref['sha256'];return value
        return read(candidate,candidate_digest)
    monkeypatch.setattr(g,'_native_v3_development_read',adapted);monkeypatch.setattr(g,'native_v3_m5_side_mean_cold_guard_source_bridge',lambda*a,**k:bridge)
    stopped=[]
    def dead(identity):
        stopped.append(identity)
        if bad=='reference_alive':raise RuntimeError('reference still alive')
    monkeypatch.setattr(g,'_native_v3_m5_side_mean_cold_parent_stopped',dead)
    argv=[str(repo/NEW[0]),'--v3-m5-side-mean-cold-plan-sha256',digest,'--lane',lane]+(['--preflight']if preflight else[])
    if bad=='argv':argv+=['--epochs','1']
    if bad=='lane_argv':argv[4]='cold'if lane=='reference'else'reference'
    monkeypatch.setattr(sys,'argv',argv)
    for key in list(os.environ):
        if key.startswith('GX1_NATIVE_'):monkeypatch.delenv(key)
    env=dict(GX1_NATIVE_V3_M5_SIDE_MEAN_COLD='true',GX1_NATIVE_V3_M5_SIDE_MEAN_COLD_PLAN_SHA256=digest,GX1_NATIVE_V3_M5_SIDE_MEAN_COLD_LANE=lane,GX1_TRAINER_MAX_WALL_SECONDS='1800',GX1_TRAINER_MODEL_MAX_WALL_SECONDS='1770')
    if bad=='hardware_env':env['GX1_TRAINER_GPU_MAX_POWER_DRAW_W']='251'
    if bad=='legacy_env':env['GX1_NATIVE_V3_M5_SIDE_MEAN_INITIAL']='true'
    if bad=='unknown_env':env['GX1_NATIVE_V3_M5_SIDE_MEAN_COLD_EXTRA']='false'
    for key,value in env.items():monkeypatch.setenv(key,value)
    return dict(f,plan=plan,path=path,digest=digest,output=output,stopped=stopped,call=lambda:g.require_native_v3_m5_side_mean_cold_execution(plan_sha256=digest,lane=lane))


@pytest.mark.parametrize('lane',('reference','cold'))
@pytest.mark.parametrize('preflight',(False,True))
def test_own_technical_lane_authority_and_exact_global_flags(monkeypatch,tmp_path,lane,preflight):
    f=fixture(monkeypatch,tmp_path,lane,preflight);proof=f['call']()
    assert proof['preflight']is preflight and proof['training_authority_granted']is proof['optimizer_authority_granted']is(not preflight)
    assert proof['main_fit_authority_granted']is False and f['called']==['cuda']and not f['output'].exists()
    assert len(f['stopped'])==int(lane=='cold')


@pytest.mark.parametrize('lane',('reference','cold'))
@pytest.mark.parametrize('preflight',(False,True))
@pytest.mark.parametrize('flag',FLAGS)
def test_every_flag_has_exact_preflight_vs_update_value(monkeypatch,tmp_path,lane,preflight,flag):
    f=fixture(monkeypatch,tmp_path,lane,preflight);pp=f['repo']/'NEXT_RUN_POLICY.json';policy=json.loads(pp.read_text());policy[flag]=not policy[flag];pp.write_text(json.dumps(policy))
    with pytest.raises(RuntimeError,match='EXACT_GLOBAL_TRAINING_FLAGS'):f['call']()
    assert not f['called']


@pytest.mark.parametrize('bad',('schema','profile','root','limits','bool_counter','wrong_truth','extra_update','model','recipe','observer','prefix','pass_label','bool_cursor','metadata','initial_reference','old_checkpoint','wrong_loss','wrong_initial_state','initial_as_training_checkpoint','initial_acceptance','initial_backup_unverified','initial_backup_coverage','input','extra_input','owner','extra_owner','bridge','spent','bool_gate','training_authority','optimizer_authority','parent_active','false_training_flags','other_open','snapshot','existing','argv','lane_argv','hardware_env','legacy_env','unknown_env'))
def test_reference_rejects_changed_contract_or_optimizer_authority(monkeypatch,tmp_path,bad):
    f=fixture(monkeypatch,tmp_path,bad=bad)
    with pytest.raises(RuntimeError):f['call']()
    assert not f['called']


@pytest.mark.parametrize('bad',('reference_generation','reference_trajectory','reference_incomplete','reference_proof','reference_wrong_cursor','reference_wrong_producer','reference_checkpoint_input','reference_backup_coverage','reference_backup_unverified','reference_alive'))
def test_cold_requires_dead_authentic_same_generation_reference_and_backup(monkeypatch,tmp_path,bad):
    f=fixture(monkeypatch,tmp_path,'cold',bad=bad)
    with pytest.raises(RuntimeError):f['call']()
    assert not f['called']


def test_shell_dispatch_exact_new_flag_lane_order_and_unchanged_warm_caps(monkeypatch,tmp_path):
    f=fixture(monkeypatch,tmp_path);variables,functions,dispatch,_=[x[2]for x in g._V3_M5_SIDE_MEAN_COLD_SHELL_ADDITIONS];functions=functions.replace('/home/andre2/GX1_RUNS',str(f['runs']))
    assert '--v3-m5-side-mean-cold-plan-sha256'in functions and '--v3-m5-side-mean-cold-plan-sha256'in dispatch
    assert '--v3-m5-side-mean-initial-plan-sha256'not in functions+dispatch
    state=dict(REPO_ROOT=str(f['repo']),CANONICAL_TRAINER_PYTHON=str(f['repo']/'.venv/bin/python'),JOB_CLASS='trainer',MEM='20G',SWAP='512M',ATTENDED_SMOKE='false',CUDA_PRODUCER_GUARD='false',POWER_BENCHMARK_SCOPE_JSON='',POWER_BENCHMARK_SCOPE_SHA256='')
    script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in state.items())+variables+functions+'validate_target_command(){\n'+dispatch+'return 88\n}\n'
    for lane in('reference','cold'):
        plan=f['repo']/'configs/research'/(g._V3_M5_SIDE_MEAN_COLD_NAME+'_'+lane.upper()+'.json')
        if not plan.exists():plan.write_text('{}')
        sha=hashlib.sha256(plan.read_bytes()).hexdigest()
        for extra,expected in(([],0),(['--preflight'],0),(['--epochs','1'],75)):
            argv=[state['CANONICAL_TRAINER_PYTHON'],'-m','gx1.audit.native_future_state_m5_side_mean_cold_v1','--v3-m5-side-mean-cold-plan-sha256',sha,'--lane',lane]+extra;tail='validate_target_command '+' '.join(map(shlex.quote,argv))+'\nprintf "%s,%s,%s,%s,%s\\n" "$NATIVE_V3_M5_SIDE_MEAN_COLD_LANE" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_MEMORY_USED_MIB"\n';r=subprocess.run(['bash','-c',script+tail],cwd=f['repo'],capture_output=True,text=True)
            assert r.returncode==expected,r.stderr
            if expected==0:assert r.stdout.strip()==lane+',1800,1770,250,12288'


def _guard_hashes():
    repo=Path(g.__file__).resolve().parents[2];return {n:hashlib.sha256(subprocess.check_output(['git','show',g._V3_M5_SIDE_MEAN_COLD_PARENT+':'+n],cwd=repo)).hexdigest()for n in OWNERS}


def test_cold_bridge_preserves_all107_qualified_sources_and_old_resource_routes():
    p=g.native_v3_m5_side_mean_cold_guard_source_bridge(_guard_hashes());assert p['old_guard_routes_preserved']and p['old_numeric_resource_environment_function_unchanged']and len(p['old_107_source_owners_byte_unchanged'])==107


@pytest.mark.parametrize('bad',('producer_hash','old_cap','new_cap','numerics'))
def test_cold_bridge_rejects_old_or_new_cap_or_numerical_change(monkeypatch,bad):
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
                part=g._V3_M5_SIDE_MEAN_COLD_SHELL_ADDITIONS[1][2];s=s.replace(part,part.replace('TRAINER_GPU_MAX_POWER_DRAW_W=250','TRAINER_GPU_MAX_POWER_DRAW_W=251'),1)
            return s
        monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(RuntimeError):g.native_v3_m5_side_mean_cold_guard_source_bridge(hashes)
