"""Exact fresh INITIAL authority; synthetic JSON/paths, no native model or payload."""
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

_spec=importlib.util.spec_from_file_location('gx1_passing_m5_gradient_guard_fixtures',Path(__file__).with_name('test_native_m5_shared_objective_gradient_guard_v1.py'))
_base=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
OWNERS=_base.OWNERS
FLAGS=_base.FLAGS
QUAL_NEW=('gx1/audit/native_future_state_m5_primary_side_mean_v1.py','tests/test_native_m5_primary_side_mean_objective_v1.py','tests/test_native_m5_primary_side_mean_step_v1.py')
NEW=('gx1/audit/native_future_state_m5_side_mean_initial_v1.py','tests/test_native_m5_side_mean_initial_v1.py','tests/test_native_m5_side_mean_initial_guard_v1.py')


def fixture(monkeypatch,tmp_path,preflight=False,bad=None):
    f=_base.fixture(monkeypatch,tmp_path,preflight=True)
    repo,runs=f['repo'],f['runs'];evidence=runs/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    qualified_owners=dict(f['plan']['source_owners'])
    for name in QUAL_NEW:
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic qualified candidate source\n')
        qualified_owners[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    # The inherited fixture deliberately has a small structural inventory.
    # Pad only this synthetic qualified reference; real104 byte checks stay separate.
    for index in range(104-len(qualified_owners)):
        name='gx1/audit/synthetic_initial_qualified_%03d.py'%index
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic qualified owner %d\n'%index)
        qualified_owners[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    anchored={n:(repo/n).read_bytes()for n in qualified_owners};owners=dict(qualified_owners)
    for name in NEW:
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic INITIAL source\n')
        owners[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    def command(argv,**kwargs):return anchored[argv[2].split(':',1)[1]]if argv[:2]==['git','show']else'a'*40+'\n'
    monkeypatch.setattr(subprocess,'check_output',command)
    def publish(name,value):
        p=evidence/name;p.write_text(json.dumps(value));return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    candidate_design=dict(path=str(evidence/'V3_M5_PRIMARY_SIDE_MEAN_DESIGN_20261128_003.json'),sha256='d02836f9580baeed534db7a866a0a8e6c0c2f8bf7d448b2a7c48d036c696413b')
    source_ref=dict(path=str(evidence/'V3_M5_PRIMARY_SIDE_MEAN_SOURCE_QUALIFICATION_20261128_001.json'),sha256='63618c171cdfa0869887cfeb9210a8e63a6335ee18bb98b0063fc1970f0e5683')
    original_ref=dict(path=str(repo/'configs/research/NATIVE_ALL_TF_PROVIDER_HLC_V3_DIRECTION_ISSUE_MIX_20261128_001_FIT.json'),sha256='25ca4cc9d780f5d16376a765ec58f6d84c58a1f16f55d48033d11168fda2d4a8')
    runtime=dict(source_commit='a'*40)
    legacy=dict(contract_sha256='1'*64,objective_contract_sha256='2'*64)
    objective=dict(contract_sha256='3'*64,training_objective='M5_side_mean')
    model=dict(contract_sha256='4'*64,objective_contract_sha256=objective['contract_sha256'],training_objective='M5_side_mean',readout=dict(contract_sha256='5'*64,objective_contract_sha256=objective['contract_sha256'],training_objective='M5_side_mean'))
    physical=dict(runtime=runtime,target_contract=dict(contract_sha256='6'*64),input_binding=dict(contract_sha256='7'*64))
    identity=dict(model_contract_sha256=model['contract_sha256'],target_contract_sha256='6'*64,payloads_decoded=0,actual_metadata_contract_recomputed=True)
    training_recipe=dict(seed=20260911,passes=1,optimizer={'lr':.0001})
    initial_reference=dict(model_state_sha256='8'*64,rng_sha256='9'*64)
    original=dict(metadata=copy.deepcopy(physical),model_contract=legacy,initial_reference=initial_reference,selection={'rows':20727},inputs={'feature_archive':dict(path='/synthetic/features.npz',sha256='1'*64),'target_arrays':dict(path='/synthetic/targets.npz',sha256='2'*64)})
    original_producer=dict(metadata={'original':original})
    qualified=dict(source_owners=qualified_owners,candidate_model_contract=model,candidate_training_objective_contract=objective,legacy_prior_and_score_objective_contract=dict(contract_sha256=legacy['objective_contract_sha256']),candidate_physical_input_identity=identity,training_recipe=training_recipe,first_pass_schedule_sha256='a'*64,tests=dict(xml=dict(path=str(evidence/'old115.xml'),sha256='b'*64),log=dict(path=str(evidence/'old115.log'),sha256='c'*64)))
    members=[source_ref,candidate_design,*[dict(path=str(repo/n),sha256=d)for n,d in qualified_owners.items()],qualified['tests']['xml'],qualified['tests']['log']]
    if bad=='backup_coverage':members=members[:-1]
    manifest_ref=publish('SYNTHETIC_INITIAL_SOURCE_MANIFEST.json',dict(files=members))
    backup_ref=publish('SYNTHETIC_INITIAL_SOURCE_BACKUP.json',dict(F_FULLFSYNC=bad!='backup_unverified',separate_mac_disk=True,independent_member_readback=True,candidate_checkpoint_produced=False,manifest=manifest_ref,manifest_sha256=manifest_ref['sha256']))
    design_ref=dict(path=str(evidence/'V3_M5_SIDE_MEAN_INITIAL_DESIGN_20261128_001.json'),sha256=g._V3_M5_SIDE_MEAN_INITIAL_DESIGN_SHA256)
    scope=dict(full_TRAIN_rows=354550,cohort_rows=20727,batch_rows=256,full_TRAIN_forwards=1385,cohort_extra_forwards=0,model_forwards=1385,optimizer_constructions=0,optimizer_steps=0,backward_calls=0,autograd_calls=0,existing_checkpoint_loads=0,model_restores=0,own_INITIAL_checkpoint_writes=1,logit_archive_writes=2,new_normalization_fits=0,new_prior_fits=0,genuine_families=8,seed=20260911,timeframes=['M5','M15','H1','H4','D1'],years=[2021,2022,2023,2024,2025],D1_macro_preserved=True,EVAL_only=True,no_grad=True,TEST='SEALED',backbone_gradient_policy=None)
    limits=dict(autograd_calls=0,backbone_forwards=1385,backward_calls=0,checkpoint_loads=0,checkpoint_prepublication_loads=1,checkpoint_readbacks=1,checkpoint_receipt_writes=1,checkpoint_writes=1,diagnostic_skips=0,feature_cache_payload_loads=1,logit_archive_readbacks=2,logit_archive_writes=2,model_constructions=1,model_forwards=1385,model_restores=0,normalization_fits=0,optimizer_constructions=0,optimizer_steps=0,prior_fits=0,readout_forwards=1385,skipped_batches=0,target_archive_loads=1,truth_fields_decoded=14,full_TRAIN_rows_forwarded=354550,cohort_rows_gathered=20727,CONTROL_VAL_TEST_rows=0)
    recipe=dict(seed=20260911,batch_rows=256,batches=1385,last_rows=246,rows=354550,shuffle=False,drop_last=False,backbone_gradient_policy=None,no_optimization=True)
    design=dict(schema_version='gx1_native_v3_m5_side_mean_initial_design_v1',experiment_id=g._V3_M5_SIDE_MEAN_INITIAL_NAME,stage=g._V3_M5_SIDE_MEAN_INITIAL_STAGE,execution_owner=dict(module='gx1.audit.native_future_state_m5_side_mean_initial_v1',CLI=['--v3-m5-side-mean-initial-plan-sha256','EXACT_PLAN_SHA256']),scope=copy.deepcopy(scope),candidate_design=candidate_design,candidate_source_qualification=source_ref,candidate_source_backup=backup_ref,original_plan=original_ref,limits=copy.deepcopy(limits),recipe=copy.deepcopy(recipe))
    inputs=copy.deepcopy(original['inputs']);inputs.update({'m5_side_mean_initial_'+k:v for k,v in design.items()if type(v)is dict and set(v)=={'path','sha256'}});inputs['m5_side_mean_initial_design']=design_ref
    bridge=dict(producer_commit=g._V3_M5_SIDE_MEAN_INITIAL_PARENT,owners={n:dict(original_sha256='f'*64,current_sha256=owners[n])for n in OWNERS})
    path=repo/'configs/research'/(g._V3_M5_SIDE_MEAN_INITIAL_NAME+'.json');output=runs/g._V3_M5_SIDE_MEAN_INITIAL_NAME
    plan=dict(schema_version='gx1_native_v3_m5_side_mean_initial_plan_v1',stage=g._V3_M5_SIDE_MEAN_INITIAL_STAGE,source_commit='a'*40,output_root=str(output),execution=g._native_v3_m5_side_mean_initial_execution(),execution_profile=g._V3_M5_SIDE_MEAN_INITIAL_PROFILE,design=design_ref,source_qualification=source_ref,source_reference_qualification=source_ref,metadata=dict(candidate_design=candidate_design,original_plan=original_ref,runtime=runtime),original_producer_plan=original_ref,physical_metadata=copy.deepcopy(physical),model_contract=copy.deepcopy(model),training_objective='M5_side_mean',training_objective_contract=copy.deepcopy(objective),legacy_prior_and_score_objective_contract=copy.deepcopy(qualified['legacy_prior_and_score_objective_contract']),physical_input_identity=copy.deepcopy(identity),training_recipe=copy.deepcopy(training_recipe),recipe=recipe,schedule=dict(contract_sha256='a'*64),backbone_gradient_policy=None,initial_reference=None,legacy_initial_reference=copy.deepcopy(initial_reference),legacy_model_contract=copy.deepcopy(legacy),selection=copy.deepcopy(original['selection']),limits=limits,inputs=inputs,source_owners=owners,guard_source_bridge=bridge,scope=scope)
    if bad=='schema':plan['schema_version']='old'
    if bad=='profile':plan['execution_profile']='old'
    if bad=='execution':plan['execution']['outer_seconds']=1800
    if bad=='execution_bool':plan['execution']['watchdog_interval_seconds']=True
    if bad=='root':plan['output_root']='/tmp/arbitrary'
    if bad=='design':plan['design']={}
    if bad=='scope':scope['cohort_rows']=20728
    if bad=='bool_scope':scope['cohort_extra_forwards']=False
    if bad=='loss':plan['training_objective']='old'
    if bad=='model':plan['model_contract']=copy.deepcopy(legacy)
    if bad=='objective':plan['training_objective_contract']={}
    if bad=='prior_score':plan['legacy_prior_and_score_objective_contract']=objective
    if bad=='physical_identity':plan['physical_input_identity']['model_contract_sha256']='0'*64
    if bad=='physical_metadata':plan['physical_metadata']['target_contract']={}
    if bad=='metadata':plan['metadata']['original']={}
    if bad=='qualification':plan['source_qualification']={}
    if bad=='old_initializer':plan['initial_reference']=dict(path='/old/FINAL1080.pt',sha256='0'*64)
    if bad=='old_state':plan['legacy_initial_reference']={}
    if bad=='selection':plan['selection']={}
    if bad=='schedule':plan['schedule']['contract_sha256']='0'*64
    if bad=='recipe':recipe['no_optimization']=False
    if bad=='training_recipe':plan['training_recipe']['optimizer']['lr']=.1
    if bad in ('optimizer_steps','optimizer_constructions','backward_calls','autograd_calls','checkpoint_loads','model_restores','prior_fits','normalization_fits','CONTROL_VAL_TEST_rows'):limits[bad]=1
    if bad=='extra_forwards':limits['model_forwards']=1466
    if bad=='extra_archive':limits['logit_archive_writes']=3
    if bad=='missing_readback':limits['checkpoint_readbacks']=0
    if bad=='truth16':limits['truth_fields_decoded']=16
    if bad=='bool_counter':limits['optimizer_steps']=False
    if bad=='old_input':inputs['target_arrays']=source_ref
    if bad=='extra_input':inputs['arbitrary_payload']=source_ref
    if bad=='bridge':plan['guard_source_bridge']={**bridge,'extra':True}
    if bad=='source':owners[NEW[0]]='0'*64
    if bad=='extra_owner':owners['unowned.py']='0'*64
    path.write_text(json.dumps(plan));digest=hashlib.sha256(path.read_bytes()).hexdigest()
    pp=repo/'NEXT_RUN_POLICY.json';policy=json.loads(pp.read_text())
    for flag in FLAGS:policy[flag]=False
    parent=policy.setdefault('native_v3_m5_primary_side_mean_20261128_001',{})
    parent.update(design=candidate_design,source_qualification=source_ref,initial_plan_preparation_authorized=True,execution_authorized=False,training_authorized=False,remaining_invocations=0,relaunch_allowed=False,source_backup=backup_ref)
    if bad=='old_open':parent['execution_authorized']=True
    if bad=='old_bool':parent['remaining_invocations']=False
    if bad=='backup_missing':parent.pop('source_backup')
    own=dict(status='PREPARED_CLOSED_NOT_ADMITTED'if preflight else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_INITIAL',source_preparation_authorized=True,design=design_ref,plan=dict(path=str(path),sha256=digest),execution_authorized=not preflight,training_authorized=False,optimizer_authorized=False,remaining_invocations=int(not preflight),relaunch_allowed=False,test_authorized=False,spending_authorized=False)
    policy[g._V3_M5_SIDE_MEAN_INITIAL_STAGE]=own
    if bad=='optimizer_authority':own['optimizer_authorized']=True
    if bad=='training_authority':own['training_authorized']=True
    if bad=='spent':own['remaining_invocations']=0
    if bad=='bool_gate':own['remaining_invocations']=not preflight
    pp.write_text(json.dumps(policy))
    if not preflight:(evidence/'V3_M5_SIDE_MEAN_INITIAL_ADMITTED_POLICY_20261128_001.json').write_bytes(b'{}'if bad=='snapshot'else pp.read_bytes())
    if bad=='existing':output.mkdir()
    read=g._native_v3_development_read
    def adapted(candidate,candidate_digest=None):
        for binding,value in((source_ref,qualified),(original_ref,original_producer),(design_ref,design)):
            if str(candidate)==binding['path']:
                assert candidate_digest==binding['sha256'];return value
        return read(candidate,candidate_digest)
    monkeypatch.setattr(g,'_native_v3_development_read',adapted)
    monkeypatch.setattr(g,'native_v3_m5_side_mean_initial_guard_source_bridge',lambda*a,**k:bridge)
    argv=[str(repo/NEW[0]),'--v3-m5-side-mean-initial-plan-sha256',digest]+(['--preflight']if preflight else[])
    if bad=='argv':argv+=['--epochs','1']
    if bad=='duplicate_argv':argv+=['--v3-m5-side-mean-initial-plan-sha256',digest]
    monkeypatch.setattr(sys,'argv',argv)
    if bad=='python':monkeypatch.setattr(sys,'executable','/usr/bin/python3')
    for key in list(os.environ):
        if key.startswith('GX1_NATIVE_'):monkeypatch.delenv(key)
    env=dict(GX1_NATIVE_V3_M5_SIDE_MEAN_INITIAL='true',GX1_NATIVE_V3_M5_SIDE_MEAN_INITIAL_PLAN_SHA256=digest,GX1_TRAINER_MAX_WALL_SECONDS='3600',GX1_TRAINER_MODEL_MAX_WALL_SECONDS='3570')
    if bad=='hardware_env':env['GX1_TRAINER_GPU_MAX_POWER_DRAW_W']='251'
    if bad=='legacy_env':env['GX1_NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT']='true'
    if bad=='unknown_env':env['GX1_NATIVE_V3_M5_SIDE_MEAN_INITIAL_EXTRA']='false'
    for key,value in env.items():monkeypatch.setenv(key,value)
    return dict(f,path=path,digest=digest,plan=plan,output=output,call=lambda:g.require_native_v3_m5_side_mean_initial_execution(plan_sha256=digest))


@pytest.mark.parametrize('preflight',(False,True))
def test_initial_forward_only_gate_never_grants_optimizer_or_training(monkeypatch,tmp_path,preflight):
    f=fixture(monkeypatch,tmp_path,preflight);proof=f['call']()
    assert proof['preflight']is preflight and proof['training_authority_granted']is proof['optimizer_authority_granted']is False
    assert f['called']==['cuda']and not f['output'].exists()


@pytest.mark.parametrize('preflight',(False,True))
@pytest.mark.parametrize('flag',FLAGS)
def test_initial_keeps_all_six_global_flags_false(monkeypatch,tmp_path,preflight,flag):
    f=fixture(monkeypatch,tmp_path,preflight);pp=f['repo']/'NEXT_RUN_POLICY.json';policy=json.loads(pp.read_text());policy[flag]=True;pp.write_text(json.dumps(policy))
    with pytest.raises(RuntimeError,match='ALL_SIX_GLOBAL_FLAGS_FALSE'):f['call']()
    assert not f['called']


@pytest.mark.parametrize('bad',('schema','profile','execution','execution_bool','root','design','scope','bool_scope','loss','model','objective','prior_score','physical_identity','physical_metadata','metadata','qualification','old_initializer','old_state','selection','schedule','recipe','training_recipe','optimizer_steps','optimizer_constructions','backward_calls','autograd_calls','checkpoint_loads','model_restores','prior_fits','normalization_fits','CONTROL_VAL_TEST_rows','extra_forwards','extra_archive','missing_readback','truth16','bool_counter','old_input','extra_input','bridge','source','extra_owner','old_open','old_bool','backup_missing','backup_coverage','backup_unverified','optimizer_authority','training_authority','spent','bool_gate','snapshot','existing','argv','duplicate_argv','python','hardware_env','legacy_env','unknown_env'))
def test_initial_rejects_changed_scope_state_or_authority(monkeypatch,tmp_path,bad):
    f=fixture(monkeypatch,tmp_path,bad=bad)
    with pytest.raises(RuntimeError):f['call']()
    assert not f['called']and not(f['output']/'CLAIM.json').exists()


def test_initial_shell_exact_cli_and_unchanged_full_initial_caps(monkeypatch,tmp_path):
    f=fixture(monkeypatch,tmp_path);variables,functions,dispatch,_=[v[2]for v in g._V3_M5_SIDE_MEAN_INITIAL_SHELL_ADDITIONS];functions=functions.replace('/home/andre2/GX1_RUNS',str(f['runs']))
    state=dict(REPO_ROOT=str(f['repo']),CANONICAL_TRAINER_PYTHON=str(f['repo']/'.venv/bin/python'),JOB_CLASS='trainer',MEM='20G',SWAP='512M',ATTENDED_SMOKE='false',CUDA_PRODUCER_GUARD='false',POWER_BENCHMARK_SCOPE_JSON='',POWER_BENCHMARK_SCOPE_SHA256='')
    script='set -eu\n'+''.join(k+'='+shlex.quote(v)+'\n'for k,v in state.items())+variables+functions+'validate_target_command() {\n'+dispatch+'return 88\n}\n'
    for python,module,extra,expected in((state['CANONICAL_TRAINER_PYTHON'],'native_future_state_m5_side_mean_initial_v1',[],0),(state['CANONICAL_TRAINER_PYTHON'],'native_future_state_m5_side_mean_initial_v1',['--preflight'],0),('/usr/bin/python3','native_future_state_m5_side_mean_initial_v1',[],75),(state['CANONICAL_TRAINER_PYTHON'],'native_future_state_m5_shared_objective_gradient_v1',[],75),(state['CANONICAL_TRAINER_PYTHON'],'native_future_state_m5_side_mean_initial_v1',['--epochs','1'],75)):
        argv=[python,'-m','gx1.audit.'+module,'--v3-m5-side-mean-initial-plan-sha256',f['digest']]+extra;tail='validate_target_command '+' '.join(map(shlex.quote,argv))+'\nprintf "%s,%s,%s,%s,%s\\n" "$NATIVE_V3_M5_SIDE_MEAN_INITIAL" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_MEMORY_USED_MIB"\n';result=subprocess.run(['bash','-c',script+tail],cwd=f['repo'],capture_output=True,text=True)
        assert result.returncode==expected,result.stderr
        if expected==0:assert result.stdout.strip()=='true,3600,3570,250,12288'


def _guard_hashes():
    repo=Path(g.__file__).resolve().parents[2];return {n:hashlib.sha256(subprocess.check_output(['git','show',g._V3_M5_SIDE_MEAN_INITIAL_PARENT+':'+n],cwd=repo)).hexdigest()for n in OWNERS}


def test_initial_source_bridge_preserves_all104_qualified_owners_and_caps():
    proof=g.native_v3_m5_side_mean_initial_guard_source_bridge(_guard_hashes())
    assert proof['old_guard_routes_preserved']and proof['old_numeric_resource_environment_function_unchanged']
    assert len(proof['old_104_source_owners_byte_unchanged'])==104


@pytest.mark.parametrize('bad',('producer_hash','old_cap','new_route_cap','candidate_math'))
def test_initial_bridge_rejects_old_or_new_resource_or_numerical_changes(monkeypatch,bad):
    hashes=_guard_hashes();repo=Path(g.__file__).resolve().parents[2]
    if bad=='producer_hash':hashes[OWNERS[0]]='0'*64
    elif bad=='candidate_math':
        read=Path.read_bytes;target=repo/'gx1/contracts/market_state_ta_integrated_objective_v1.py';monkeypatch.setattr(Path,'read_bytes',lambda p,*a,**k:read(p,*a,**k)+(b'\n# mutation\n'if p==target else b''))
    else:
        read=Path.read_text
        def changed(path,*a,**kw):
            text=read(path,*a,**kw)
            if path==repo/OWNERS[0]and bad=='old_cap':text=text.replace('_MAX_MEMORY_BYTES = 20 * 1024**3','_MAX_MEMORY_BYTES = 21 * 1024**3',1)
            if path==repo/OWNERS[1]and bad=='new_route_cap':
                fragment=g._V3_M5_SIDE_MEAN_INITIAL_SHELL_ADDITIONS[1][2];text=text.replace(fragment,fragment.replace('TRAINER_GPU_MAX_POWER_DRAW_W=250','TRAINER_GPU_MAX_POWER_DRAW_W=251'),1)
            return text
        monkeypatch.setattr(Path,'read_text',changed)
    with pytest.raises(RuntimeError):g.native_v3_m5_side_mean_initial_guard_source_bridge(hashes)
