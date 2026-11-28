"""Frozen six-observation gradient gate; synthetic metadata, no payload/NN."""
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

_spec = importlib.util.spec_from_file_location('gx1_passing_frozen_block_guard_fixtures',
    Path(__file__).with_name('test_native_frozen_block_attribution_guard_v1.py'))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
OWNERS = _base.OWNERS
FLAGS = _base.FLAGS
NEW = ('gx1/audit/native_future_state_m5_shared_objective_gradient_v1.py',
    'tests/test_native_future_state_m5_shared_objective_gradient_v1.py',
    'tests/test_native_m5_shared_objective_gradient_guard_v1.py')


def fixture(monkeypatch,tmp_path,preflight=False,bad=None):
    f=_base.fixture(monkeypatch,tmp_path,preflight=True)
    repo,runs=f['repo'],f['runs'];source=copy.deepcopy(f['plan']);evidence=runs/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    source_ref=dict(path=str(repo/'configs/research'/(g._V3_FROZEN_BLOCK_ATTRIBUTION_NAME+'.json')),
        sha256='177189f40629861e4555981a77ff42809564e44fba4aab913d6cb4779fe0a8f0')
    parent_ref=source['producer_plans']['1080'];original_ref=source['original_producer_plan']
    parent=copy.deepcopy(g._native_v3_development_read(parent_ref['path'],parent_ref['sha256']))
    original=copy.deepcopy(g._native_v3_development_read(original_ref['path'],original_ref['sha256']))
    # Put the structural fixture's87-row tail after all three selected96-row panels.
    for key in ('cohort_takes','logical_step_rows','cohort_take_state_sha256_by_logical_batch','update_flags'):
        values=original['schedule'][key];values[430],values[431]=values[431],values[430]
    receipt_ref=source['authentic_receipts']['1080'];checkpoint_ref=source['authentic_checkpoints']['1080']
    receipt=copy.deepcopy(g._native_v3_development_read(receipt_ref['path'],receipt_ref['sha256']))
    owners=dict(source['source_owners']);anchored={n:(repo/n).read_bytes()for n in owners}
    for name in NEW:
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic M5 gradient fixture\n')
        owners[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    def command(argv,**kwargs):
        return anchored[argv[2].split(':',1)[1]]if argv[:2]==['git','show']else'a'*40+'\n'
    monkeypatch.setattr(subprocess,'check_output',command)
    def publish(name,value):
        p=evidence/name;p.write_text(json.dumps(value));return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    observations_ref=publish('SYNTHETIC_M5_PRODUCER_OBSERVATIONS.json',{'observations':'metadata only'})
    logits_ref=dict(path=str(evidence/'SYNTHETIC_LOGITS.npz'),sha256='9'*64)
    numeric_ref=publish('SYNTHETIC_M5_NUMERIC.json',{'logits':logits_ref})
    score_ref=publish('SYNTHETIC_M5_SCORE.json',{'numeric_owner_score':numeric_ref})
    result_ref=publish('SYNTHETIC_M5_PRODUCER_RESULT.json',{'report':{'observations':observations_ref,
        'final_score':score_ref,'numeric_owner_score':numeric_ref}})
    terminal_ref=dict(path=str(evidence/'SYNTHETIC_M5_PRODUCER_TERMINAL.json'),sha256='8'*64)
    acceptance_ref=dict(path=str(evidence/'SYNTHETIC_M5_PRODUCER_ACCEPTANCE.json'),sha256='7'*64)
    members=[parent_ref,result_ref,terminal_ref,acceptance_ref,receipt_ref,checkpoint_ref,score_ref,numeric_ref,logits_ref]
    if bad=='backup_coverage':members=members[:-1]
    manifest_ref=publish('SYNTHETIC_M5_MANIFEST.json',{'files':members})
    backup_ref=publish('SYNTHETIC_M5_BACKUP.json',dict(F_FULLFSYNC=bad!='backup_unverified',separate_mac_disk=True,
        independent_member_readback=True,manifest=manifest_ref,manifest_sha256=manifest_ref['sha256']))
    design_ref=dict(path=str(evidence/'V3_M5_SHARED_OBJECTIVE_GRADIENT_DESIGN_20261128_001.json'),
        sha256='d4d22278a9848c770f8f2430cf80daa5de1d63364e31e1d4104b7820a06c040b')
    scope=dict(current_cursor=1080,selected_TRAIN_rows=20727,source_day_buckets=1377,maximum_batch_rows=96,
        distinct_probe_rows=288,distinct_probe_source_day_buckets=258,observations=6,native_scaled_tasks_per_forward=10,
        model_forwards=6,autograd_calls=60,new_joint_gradient_calls=0,backward_calls=0,optimizer_steps=0,
        checkpoint_loads=1,model_restores=1,checkpoint_writes=0,logit_archive_writes=0,prior_fits=0,normalization_fits=0,
        genuine_families=8,timeframes=['M5','M15','H1','H4','D1'],years=[2021,2022,2023,2024,2025],D1_macro_preserved=True,
        TEST='SEALED',backbone_gradient_policy=None,source_day_bucket_origin='22h selection buckets; not qualified market-calendar days')
    order=[dict(mode=mode,original_take_index=index)for mode in ('EVAL_GRAD','TRAIN_GRAD')for index in (216,323,430)]
    schedule=original['schedule'];panels=[dict(original_take_index=index,offset=index-216,rows=96,
        take=copy.deepcopy(schedule['cohort_takes'][index]),cohort_take_state_sha256=schedule['cohort_take_state_sha256_by_logical_batch'][index])
        for index in (216,323,430)]
    support=dict(activity_count_per_TF=[96]*5,native_activity_denominator=480,
        side_counts_by_take={'216':[62,52,45,53,69],'323':[55,51,53,54,64],'430':[66,55,46,54,58]})
    design=dict(schema_version='gx1_native_v3_m5_shared_objective_gradient_design_v1',experiment_id=g._V3_M5_SHARED_OBJECTIVE_GRADIENT_NAME,
        stage=g._V3_M5_SHARED_OBJECTIVE_GRADIENT_STAGE,execution_owner=dict(module='gx1.audit.native_future_state_m5_shared_objective_gradient_v1',
            CLI=['--v3-m5-shared-objective-gradient-plan-sha256','EXACT_PLAN_SHA256']),scope=scope,observation_order=copy.deepcopy(order),
        panels=copy.deepcopy(panels),known_panel_support_from_saved_training_observations=copy.deepcopy(support),
        original_schedule_sha256=schedule['contract_sha256'],source_reference_plan=source_ref,producer_plan=parent_ref,
        original_issue_mix_plan=original_ref,authentic1080_receipt=receipt_ref,authentic1080_checkpoint=checkpoint_ref,
        producer_result=result_ref,producer_terminal=terminal_ref,producer_acceptance=acceptance_ref,verified1080_backup=backup_ref)
    limits=dict(autograd_calls=60,backbone_forwards=6,backward_calls=0,checkpoint_loads=1,checkpoint_prepublication_loads=0,
        checkpoint_readbacks=0,checkpoint_receipt_writes=0,checkpoint_writes=0,diagnostic_skips=0,feature_cache_payload_loads=1,
        logit_archive_readbacks=0,logit_archive_writes=0,model_constructions=1,model_forwards=6,model_restores=1,normalization_fits=0,
        optimizer_constructions=1,optimizer_steps=0,prior_fits=0,readout_forwards=6,skipped_batches=0,target_archive_loads=1,
        authentic_checkpoint_prechecks=1,gradient_observations=6)
    inputs=copy.deepcopy(parent['inputs']);inputs.update({'m5_shared_objective_gradient_'+k:v for k,v in design.items()
        if type(v)is dict and set(v)=={'path','sha256'}})
    inputs['m5_shared_objective_gradient_design']=design_ref;inputs['m5_shared_objective_gradient_producer_observations']=observations_ref
    bridge=dict(producer_commit=g._V3_M5_SHARED_OBJECTIVE_GRADIENT_PARENT,
        owners={n:dict(original_sha256='f'*64,current_sha256=owners[n])for n in OWNERS})
    output=runs/g._V3_M5_SHARED_OBJECTIVE_GRADIENT_NAME;path=repo/'configs/research'/(g._V3_M5_SHARED_OBJECTIVE_GRADIENT_NAME+'.json')
    plan=dict(schema_version='gx1_native_v3_m5_shared_objective_gradient_plan_v1',stage=g._V3_M5_SHARED_OBJECTIVE_GRADIENT_STAGE,
        source_commit='a'*40,output_root=str(output),execution=g._native_v3_development_execution('warm'),
        execution_profile=g._V3_M5_SHARED_OBJECTIVE_GRADIENT_PROFILE,design=design_ref,source_reference_plan=source_ref,
        producer_plan=parent_ref,original_producer_plan=original_ref,authentic_final_receipt=receipt_ref,authentic_final_checkpoint=checkpoint_ref,
        metadata=dict(parent_plan=parent_ref,original_plan=original_ref,receipt=copy.deepcopy(receipt),scores={}),
        recipe=copy.deepcopy(parent['recipe']),model_contract=copy.deepcopy(parent['model_contract']),
        physical_input_identity=copy.deepcopy(parent['physical_input_identity']),backbone_gradient_policy=None,scope=copy.deepcopy(scope),
        observation_order=order,panels=panels,original_schedule_sha256=schedule['contract_sha256'],
        known_panel_support_from_saved_training_observations=support,limits=limits,inputs=inputs,source_owners=owners,guard_source_bridge=bridge)
    if bad=='schema':plan['schema_version']='old'
    if bad=='profile':plan['execution_profile']='generic'
    if bad=='execution':plan['execution']['GPU_draw_stop_W']=251
    if bad=='wrong_root':plan['output_root']='/tmp/other'
    if bad=='design':plan['design']={}
    if bad=='cohort':plan['scope']['selected_TRAIN_rows']=20728
    if bad=='bool_scope':plan['scope']['new_joint_gradient_calls']=False
    if bad=='mode_order':order.reverse()
    if bad=='extra_draw':order.append(copy.deepcopy(order[-1]))
    if bad=='mode':order[0]['mode']='TRAIN_GRAD'
    if bad=='float_index':order[0]['original_take_index']=216.0
    if bad=='schedule':plan['original_schedule_sha256']='0'*64
    if bad=='wrong_membership':panels[0]['take']=[v+1 for v in panels[0]['take']]
    if bad=='float_take':panels[0]['take'][0]=float(panels[0]['take'][0])
    if bad=='panel_rows':panels[0]['rows']=95
    if bad=='take_hash':panels[0]['cohort_take_state_sha256']='0'*64
    if bad=='unknown_support':support['side_counts_by_take']['216'][0]=0
    if bad=='float_support':support['side_counts_by_take']['323'][0]=55.0
    if bad=='denominator':support['native_activity_denominator']=288
    if bad=='old_initializer':plan['authentic_final_checkpoint']=parent['authentic_final_checkpoint']
    if bad=='receipt_cursor':receipt['logical_cursor']=864
    if bad=='receipt_producer':receipt['execution_plan']=parent['producer_plan']
    if bad=='receipt_full10':receipt['proof'].pop('rng_state')
    if bad=='receipt_trajectory':receipt['trajectory_sha256']='0'*64
    if bad=='metadata_receipt':plan['metadata']['receipt']={}
    if bad=='metadata_parent':plan['metadata']['parent_plan']=parent['producer_plan']
    if bad=='model':plan['model_contract']={}
    if bad=='recipe':plan['recipe']={}
    if bad in ('optimizer_steps','backward_calls','checkpoint_writes','normalization_fits','prior_fits'):
        limits[bad]=1
    if bad=='eleventh_gradient':limits['autograd_calls']=66
    if bad=='extra_forward':limits['model_forwards']=7
    if bad=='extra_checkpoint_load':limits['checkpoint_loads']=2
    if bad=='missing_precheck':limits['authentic_checkpoint_prechecks']=0
    if bad=='cleanup_reload':limits['model_restores']=2
    if bad=='extra_observation':limits['gradient_observations']=7
    if bad=='bool_budget':limits['model_constructions']=True
    if bad=='old_input':inputs['recovery_design']=design_ref
    if bad=='extra_input':inputs['unbound_new_role']=design_ref
    if bad=='support_ref':inputs['m5_shared_objective_gradient_producer_observations']={}
    if bad=='bridge':plan['guard_source_bridge']={**bridge,'extra':True}
    if bad=='source':owners[NEW[0]]='0'*64
    if bad=='extra_owner':owners['unowned.py']='0'*64
    if bad=='source_reference':plan['source_reference_plan']={}
    path.write_text(json.dumps(plan));digest=hashlib.sha256(path.read_bytes()).hexdigest()
    pp=repo/'NEXT_RUN_POLICY.json';policy=json.loads(pp.read_text())
    for flag in FLAGS:policy[flag]=False
    previous=policy['native_v3_observed_train_continuation_20261128_004'];previous.update(status='CLOSED_CONSUMED_COMPLETE',
        plan=parent_ref,execution_authorized=False,training_authorized=False,remaining_invocations=0,relaunch_allowed=False,final_backup=backup_ref)
    qualified=policy[g._V3_FROZEN_BLOCK_ATTRIBUTION_STAGE];qualified.update(status='CLOSED_CONSUMED_COMPLETE',plan=source_ref,
        execution_authorized=False,training_authorized=False,remaining_invocations=0,relaunch_allowed=False)
    if bad=='old_open':previous['execution_authorized']=True
    if bad=='old_failed':previous['status']='FAILED_CONSUMED'
    if bad=='old_boolean':previous['remaining_invocations']=False
    if bad=='source_open':qualified['execution_authorized']=True
    if bad=='source_failed':qualified['status']='FAILED_CONSUMED'
    if bad=='backup_missing':previous.pop('final_backup')
    parent_gate=dict(status='PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SHARED_OBJECTIVE_GRADIENT',
        source_preparation_authorized=True,design=design_ref,plan=dict(path=str(path),sha256=digest),execution_authorized=not preflight,
        training_authorized=False,remaining_invocations=int(not preflight),relaunch_allowed=False,test_authorized=False,spending_authorized=False)
    policy[g._V3_M5_SHARED_OBJECTIVE_GRADIENT_STAGE]=parent_gate
    if bad=='training_authority':parent_gate['training_authorized']=True
    if bad=='bool_gate':parent_gate['remaining_invocations']=not preflight
    if bad=='spent':parent_gate['remaining_invocations']=0
    pp.write_text(json.dumps(policy))
    if not preflight:
        (evidence/'V3_M5_SHARED_OBJECTIVE_GRADIENT_ADMITTED_POLICY_20261128_001.json').write_bytes(b'{}'if bad=='snapshot'else pp.read_bytes())
    if bad=='existing':output.mkdir()
    read=g._native_v3_development_read
    def adapted(candidate,candidate_digest=None):
        for binding,value in ((source_ref,source),(parent_ref,parent),(original_ref,original),(receipt_ref,receipt),(design_ref,design)):
            if str(candidate)==binding['path']:
                assert candidate_digest==binding['sha256'];return value
        return read(candidate,candidate_digest)
    monkeypatch.setattr(g,'_native_v3_development_read',adapted)
    monkeypatch.setattr(g,'native_v3_m5_shared_objective_gradient_guard_source_bridge',lambda*a,**k:bridge)
    argv=[str(repo/NEW[0]),'--v3-m5-shared-objective-gradient-plan-sha256',digest]+(['--preflight']if preflight else[])
    if bad=='argv':argv+=['--mode','TRAIN']
    if bad=='duplicate_argv':argv+=['--v3-m5-shared-objective-gradient-plan-sha256',digest]
    if bad=='equals_argv':argv[1:]=['--v3-m5-shared-objective-gradient-plan-sha256='+digest]
    monkeypatch.setattr(sys,'argv',argv)
    if bad=='python':monkeypatch.setattr(sys,'executable','/usr/bin/python3')
    for key in list(os.environ):
        if key.startswith('GX1_NATIVE_'):monkeypatch.delenv(key)
    env=dict(GX1_NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT='true',GX1_NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_PLAN_SHA256=digest)
    if bad=='hardware_env':env['GX1_TRAINER_GPU_MAX_POWER_DRAW_W']='251'
    if bad=='legacy_env':env['GX1_NATIVE_V3_FROZEN_BLOCK_ATTRIBUTION']='true'
    if bad=='unknown_env':env['GX1_NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_EXTRA']='false'
    for key,value in env.items():monkeypatch.setenv(key,value)
    return dict(f,path=path,digest=digest,plan=plan,output=output,
        call=lambda:g.require_native_v3_m5_shared_objective_gradient_execution(plan_sha256=digest))


@pytest.mark.parametrize('preflight',(False,True))
def test_m5_gradient_gate_never_grants_training_authority(monkeypatch,tmp_path,preflight):
    f=fixture(monkeypatch,tmp_path,preflight);proof=f['call']()
    assert proof['preflight']is preflight and proof['training_authority_granted']is proof['optimizer_authority_granted']is False
    assert f['called']==['cuda']and not f['output'].exists()


@pytest.mark.parametrize('preflight',(False,True))
@pytest.mark.parametrize('flag',FLAGS)
def test_m5_gradient_all_global_flags_remain_false(monkeypatch,tmp_path,preflight,flag):
    f=fixture(monkeypatch,tmp_path,preflight);pp=f['repo']/'NEXT_RUN_POLICY.json';policy=json.loads(pp.read_text());policy[flag]=True
    pp.write_text(json.dumps(policy))
    with pytest.raises(RuntimeError,match='ALL_SIX_GLOBAL_FLAGS_FALSE'):f['call']()
    assert not f['called']


@pytest.mark.parametrize('bad',('schema','profile','execution','wrong_root','design','cohort','bool_scope','mode_order','extra_draw','mode',
    'float_index','schedule','wrong_membership','float_take','panel_rows','take_hash','unknown_support','float_support','denominator',
    'old_initializer','receipt_cursor','receipt_producer','receipt_full10','receipt_trajectory','metadata_receipt','metadata_parent',
    'model','recipe','optimizer_steps','backward_calls','checkpoint_writes','normalization_fits','prior_fits','eleventh_gradient',
    'extra_forward','extra_checkpoint_load','missing_precheck','cleanup_reload','extra_observation','bool_budget','old_input','extra_input',
    'support_ref','bridge','source','extra_owner','source_reference','old_open','old_failed','old_boolean','source_open','source_failed',
    'backup_missing','backup_coverage','backup_unverified','training_authority','bool_gate','spent','snapshot','existing','argv','duplicate_argv','equals_argv',
    'python','hardware_env','legacy_env','unknown_env'))
def test_m5_gradient_rejects_changed_scope_lineage_or_authority(monkeypatch,tmp_path,bad):
    f=fixture(monkeypatch,tmp_path,bad=bad)
    with pytest.raises(RuntimeError):f['call']()
    assert not f['called']and not(f['output']/'CLAIM.json').exists()


def test_m5_gradient_shell_exact_module_and_flags(monkeypatch,tmp_path):
    f=fixture(monkeypatch,tmp_path);variables,functions,dispatch,_=[v[2]for v in g._V3_M5_SHARED_OBJECTIVE_GRADIENT_SHELL_ADDITIONS]
    functions=functions.replace('/home/andre2/GX1_RUNS',str(f['runs']))
    state=dict(REPO_ROOT=str(f['repo']),CANONICAL_TRAINER_PYTHON=str(f['repo']/'.venv/bin/python'),JOB_CLASS='trainer',MEM='20G',SWAP='512M',
        ATTENDED_SMOKE='false',CUDA_PRODUCER_GUARD='false',POWER_BENCHMARK_SCOPE_JSON='',POWER_BENCHMARK_SCOPE_SHA256='')
    script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in state.items())+variables+functions
    script+='validate_target_command() {\n'+dispatch+'return 88\n}\n'
    for python,module,extra,expected in ((state['CANONICAL_TRAINER_PYTHON'],'native_future_state_m5_shared_objective_gradient_v1',[],0),
        (state['CANONICAL_TRAINER_PYTHON'],'native_future_state_m5_shared_objective_gradient_v1',['--preflight'],0),
        ('/usr/bin/python3','native_future_state_m5_shared_objective_gradient_v1',[],75),
        (state['CANONICAL_TRAINER_PYTHON'],'native_future_state_frozen_block_attribution_v1',[],75),
        (state['CANONICAL_TRAINER_PYTHON'],'native_future_state_m5_shared_objective_gradient_v1',['--mode','TRAIN'],75),
        (state['CANONICAL_TRAINER_PYTHON'],'native_future_state_m5_shared_objective_gradient_v1',['--v3-m5-shared-objective-gradient-plan-sha256',f['digest']],75)):
        argv=[python,'-m','gx1.audit.'+module,'--v3-m5-shared-objective-gradient-plan-sha256',f['digest']]+extra
        tail='validate_target_command '+' '.join(map(shlex.quote,argv))
        tail+='\nprintf "%s,%s,%s,%s,%s,%s\\n" "$NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_MEMORY_USED_MIB" "$TRAINER_OUT_BUNDLE_DIR"\n'
        result=subprocess.run(['bash','-c',script+tail],cwd=f['repo'],capture_output=True,text=True)
        assert result.returncode==expected,result.stderr
        if expected==0:assert result.stdout.strip()=='true,1800,1770,250,12288,'+str(f['output'])

    argv=[state['CANONICAL_TRAINER_PYTHON'],'-m','gx1.audit.native_future_state_m5_shared_objective_gradient_v1',
        '--v3-m5-shared-objective-gradient-plan-sha256='+f['digest']]
    result=subprocess.run(['bash','-c',script+'validate_target_command '+' '.join(map(shlex.quote,argv))],
        cwd=f['repo'],capture_output=True,text=True)
    assert result.returncode==75


def _guard_hashes():
    repo=Path(g.__file__).resolve().parents[2]
    return{n:hashlib.sha256(subprocess.check_output(['git','show',g._V3_M5_SHARED_OBJECTIVE_GRADIENT_PARENT+':'+n],cwd=repo)).hexdigest()for n in OWNERS}


def test_m5_gradient_source_bridge_preserves_old98_owners_and_caps():
    proof=g.native_v3_m5_shared_objective_gradient_guard_source_bridge(_guard_hashes())
    assert proof['old_guard_routes_preserved']and proof['old_numeric_resource_environment_function_unchanged']
    assert len(proof['old_98_source_owners_byte_unchanged'])==98


@pytest.mark.parametrize('bad',('producer_hash','old_cap','new_route_cap','old_adapter'))
def test_m5_gradient_bridge_rejects_unreviewed_changes(monkeypatch,bad):
    hashes=_guard_hashes();repo=Path(g.__file__).resolve().parents[2]
    if bad=='producer_hash':hashes[OWNERS[0]]='0'*64
    elif bad=='old_adapter':
        read=Path.read_bytes;target=repo/'gx1/audit/native_provider_hlc_learning_v1.py'
        monkeypatch.setattr(Path,'read_bytes',lambda p,*a,**k:read(p,*a,**k)+(b'\n# mutation\n'if p==target else b''))
    else:
        read=Path.read_text
        def changed(path,*a,**kw):
            text=read(path,*a,**kw)
            if path==repo/OWNERS[0]and bad=='old_cap':text=text.replace('_MAX_MEMORY_BYTES = 20 * 1024**3','_MAX_MEMORY_BYTES = 21 * 1024**3',1)
            if path==repo/OWNERS[1]and bad=='new_route_cap':
                fragment=g._V3_M5_SHARED_OBJECTIVE_GRADIENT_SHELL_ADDITIONS[1][2]
                text=text.replace(fragment,fragment.replace('TRAINER_GPU_MAX_POWER_DRAW_W=250','TRAINER_GPU_MAX_POWER_DRAW_W=251'),1)
            return text
        monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(RuntimeError):g.native_v3_m5_shared_objective_gradient_guard_source_bridge(hashes)
