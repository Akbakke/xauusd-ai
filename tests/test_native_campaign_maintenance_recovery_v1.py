"""Fresh002 metadata isolation after archived001; never decode models or data."""
import copy,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import pytest
from gx1.audit import native_future_state_m5_side_mean_campaign_v1 as r
from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine


def binding(name):return {'path':'/test/'+name,'sha256':hashlib.sha256(name.encode()).hexdigest()}


def registry():
    return {'origin_plan':binding('origin'),'latest_segment':binding('segment'),'latest_checkpoint':binding('last'),
        'completed_epochs':0,'global_optimizer_updates':512,'last_sequence':1,'phase':'TRAIN'}


def test_fresh002_constants_and_no_new_qualifier_route():
    assert r.CAMPAIGN.endswith('_002')and r.E.name.endswith('_002')and r.ROLES==('epoch','resume')
    assert r.DESIGN['sha256']=='1c421e19e6d09a8580a27263580f87083b31d47063c96e7bf16925bf049eb8f5'


def test_old001_registry_and_factory_claim_do_not_block_explicit002(monkeypatch,tmp_path):
    old_plan=binding('old001plan');old_stage='native_v3_m5_technical_only_30epoch_preparation_20261129_001'
    new_stage='native_v3_m5_technical_only_30epoch_preparation_20261129_002'
    old_root=tmp_path/'old';old_root.mkdir();(old_root/'CLAIM.json').write_text('{"old":"preserved"}')
    old={'campaign':{'campaign_id':'NATIVE_V3_M5_TECHNICAL_ONLY_30EPOCH_20261129_001'},'output_root':str(old_root)}
    values={r.DESIGN['path']:{'stage':new_stage},old_plan['path']:old}
    monkeypatch.setattr(r,'read',lambda value:values[value['path']])
    policy={old_stage:{'campaign_registry':registry()},'native_v3_m5_technical_only_campaign_epoch_old':
        {'role':'epoch','plan':old_plan}}
    before=copy.deepcopy(policy)
    assert r.campaign_registry(policy)is None
    r.require_unique_factory(policy,'fresh002')
    assert policy==before and (old_root/'CLAIM.json').read_text()=='{"old":"preserved"}'


def test_initialized002_registry_prevents_factory_reset(monkeypatch):
    stage='new002';monkeypatch.setattr(r,'read',lambda value:{'stage':stage})
    policy={stage:{'campaign_registry':registry()}};before=copy.deepcopy(policy)
    with pytest.raises(ValueError,match='FACTORY_ALREADY_INITIALIZED'):r.require_unique_factory(policy,'another002')
    assert policy==before


@pytest.mark.parametrize('claimed,run_id,allowed',[(False,'same',False),(True,'another',False),(True,'same',True)])
def test_only_own_live002_claim_can_rebind_factory(monkeypatch,tmp_path,claimed,run_id,allowed):
    plan_ref=binding('new002plan');root=tmp_path/'new002';root.mkdir()
    identity={'pid':123,'start_ticks':456,'boot_id':'test'}
    raw={'plan':plan_ref,'process_identity':identity};(root/'CLAIM.json').write_text(json.dumps(raw))
    producer={'campaign':{'campaign_id':r.CAMPAIGN},'run_id':'same','output_root':str(root)}
    values={r.DESIGN['path']:{'stage':'new002'},plan_ref['path']:producer,str(root/'CLAIM.json'):raw}
    monkeypatch.setattr(r,'read',lambda value:values[value['path']]);monkeypatch.setattr(r.core,'future_cpu_process_identity',lambda:identity)
    policy={'native_v3_m5_technical_only_campaign_epoch_20261129_002':{'role':'epoch','plan':plan_ref}}
    if allowed:r.require_unique_factory(policy,run_id,claimed=claimed)
    else:
        with pytest.raises(ValueError,match='FACTORY_ALREADY_CLAIMED'):r.require_unique_factory(policy,run_id,claimed=claimed)


def test_old001_trained_checkpoint_rejected_before_claim_payload_or_copy(monkeypatch):
    env_ref=binding('old_UPDATE512_CAMPAIGN.json');generic_ref=binding('old_UPDATE512.json');cap_ref=binding('old_capsule.json')
    old_state=engine.initial_state('NATIVE_V3_M5_TECHNICAL_ONLY_30EPOCH_20261129_001')
    old_state.update(phase='TRAIN',batch_in_epoch=512,global_optimizer_updates=512,
        baseline_metric=.69,latest_metric=.69,best_metric=.69,best_epoch=0,
        best_checkpoint={'locator':{'run_id':'old001','name':'INITIAL.pt','cursor':0},'receipt':binding('old_INITIAL')})
    capsule=engine.state_capsule(old_state)
    checkpoint=binding('old_UPDATE512.pt');base_ref=binding('base')
    envelope={'schema_version':'gx1_native_m5_campaign_checkpoint_receipt_v1','generic_receipt':generic_ref,
        'campaign_state':cap_ref,'campaign_state_sha256':capsule['contract_sha256'],'proof':{},'phase':'TRAIN','checkpoint':checkpoint}
    values={env_ref['path']:envelope,generic_ref['path']:{'checkpoint':checkpoint,'proof':{}},cap_ref['path']:capsule,
        r.DESIGN['path']:{'parent_MAIN_plan':base_ref},base_ref['path']:{'initial_score':binding('initial')},
        str(r.E/'CAMPAIGN_CONTRACT.json'):{'trajectory':{}}}
    def read(value):
        assert value['path']in values,'old checkpoint reached CLAIM/model payload'
        return values[value['path']]
    monkeypatch.setattr(r,'read',read);monkeypatch.setattr(r,'ref',lambda path:checkpoint if str(path)==checkpoint['path']else {'path':str(path),'sha256':'e'*64})
    monkeypatch.setattr(engine,'require_campaign_checkpoint_envelope',lambda *a,**k:{})
    with pytest.raises(ValueError,match='CHECKPOINT_CAMPAIGN'):r.require_checkpoint(env_ref,production=True)


@pytest.fixture
def reused_proof(monkeypatch):
    newq=binding('newq');oldq=binding('oldq');oldproof=binding('oldproof');old_design=binding('inputdesign')
    design={'previous_recovery':oldproof,'previous_source_qualification':oldq,'reused_input_design':old_design,
        'model_contract':{'contract_sha256':'a'*64}}
    fresh_ref={'path':str(r.E/'QUALIFICATION_ACCEPTANCE.json'),'sha256':'b'*64}
    fresh={'status':'PASS_SOURCE_COMPATIBLE_FRESH_CAMPAIGN','source_design':r.DESIGN,'source_qualification':newq,
        'reused_GPU_proof':oldproof,'campaign_id':r.CAMPAIGN,'numerical_owners_unchanged':True}
    proof={'status':'PASS_CURRENT_TA_CAMPAIGN_RECOVERY','source_qualification':oldq,
        'all10_cold_next_batch_equal':True,'campaign_control_state_equal':True}
    values={fresh_ref['path']:fresh,oldproof['path']:proof,old_design['path']:{'model_contract':design['model_contract']}}
    monkeypatch.setattr(r,'read',lambda value:values[value['path']])
    return SimpleNamespace(newq=newq,design=design,fresh_ref=fresh_ref,fresh=fresh,proof=proof,values=values,q={'reused_GPU_proof':oldproof})


def test_unchanged_numeric_gpu_proof_reused_for_new_factory_without_new_nn(reused_proof):
    x=reused_proof
    assert r.require_reused_gpu_qualification(x.fresh_ref,x.newq,x.design,x.q)==x.fresh


@pytest.mark.parametrize('change',['wrong_campaign','wrong_q','not_numeric','wrong_prior_proof','wrong_model','missing_all10'])
def test_reuse_proof_never_blindly_authorizes_changed_function(reused_proof,change):
    x=reused_proof
    if change=='wrong_campaign':x.fresh['campaign_id']='old001'
    elif change=='wrong_q':x.fresh['source_qualification']=binding('otherq')
    elif change=='not_numeric':x.fresh['numerical_owners_unchanged']=False
    elif change=='wrong_prior_proof':x.proof['source_qualification']=binding('otheroldq')
    elif change=='wrong_model':x.design['model_contract']={'contract_sha256':'c'*64}
    else:x.proof['all10_cold_next_batch_equal']=False
    with pytest.raises(ValueError,match='CAMPAIGN_'):r.require_reused_gpu_qualification(x.fresh_ref,x.newq,x.design,x.q)


def test_actual_authority_before_projection_preserves_runtime_and_admission_ast():
    proof=r.campaign_authority_projection()
    assert proof['runtime_guard_claim_snapshot_backup_and_launch_AST_unchanged']is True
    assert set(proof['permitted_function_changes'])=={'source_qualification','require_validation_manifest','build_campaign_plan'}


def test_projection_rejects_numerical_or_runtime_hook_change(monkeypatch,tmp_path):
    source=(r.REPO/r.SELF).read_text();mutated=source.replace('report=engine.run_segment(p,binding,live','report=engine.unqualified_step(p,binding,live',1)
    assert mutated!=source
    fake=tmp_path/r.SELF;fake.parent.mkdir(parents=True);fake.write_text(mutated);monkeypatch.setattr(r,'REPO',tmp_path)
    with pytest.raises(ValueError,match='UNCHANGED_AUTHORITY_AST'):r.campaign_authority_projection()


@pytest.fixture
def source_scope(monkeypatch,tmp_path):
    self_name=r.SELF;engine_name='gx1/audit/native_future_state_m5_side_mean_campaign_engine_v1.py'
    test_name='tests/test_native_campaign_maintenance_recovery_v1.py'
    for name,text in((self_name,'new authority'),(engine_name,'unchanged engine'),(test_name,'new focused tests')):
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)
    before=tmp_path/'BEFORE.py';before.write_text('old authority')
    before_ref=r.ref(before);oldq=binding('oldq');oldproof=binding('oldproof');old_design=binding('oldinputdesign')
    val=binding('VALmanifest');producer=binding('VALproducer');projection=binding('projection');norm=binding('TRAINnorm');prior=binding('TRAINprior')
    owners={name:r.ref(tmp_path/name)['sha256']for name in(self_name,engine_name,test_name)}
    oldowners={self_name:before_ref['sha256'],engine_name:owners[engine_name]}
    design={'campaign_id':r.CAMPAIGN,'previous_source_qualification':oldq,'previous_recovery':oldproof,
        'reused_input_design':old_design,'permitted_operational_source_changes':[self_name],
        'operational_source_before':{self_name:before_ref},'new_source_owners':[self_name,engine_name,test_name],
        'unchanged_numerical_owners':{engine_name:owners[engine_name]},'maintenance_source_projection':projection,
        'development_VAL':{'producer':producer,'manifest':val,'TRAIN_frozen_normalization':norm,'TRAIN_frozen_prior':prior}}
    original={'source_owners':oldowners,'development_VAL_manifest':val,'development_VAL_producer':producer}
    qref={'path':str(r.E/'SOURCE_QUALIFICATION.json'),'sha256':'d'*64};bridge={'prior_guard_preserved':True}
    q={'schema_version':'gx1_native_ta_campaign_source_qualification_v1','status':'PASS_SOURCE_ONLY','source_design':r.DESIGN,
        'predecessor_source_qualification':oldq,'reused_GPU_proof':oldproof,'source_owners':owners,
        'focused_tests':{'passed':1,'failed':0,'exit_code':0,'receipts':[]},
        'source_compatibility_bridge':{self_name:{'before_sha256':before_ref['sha256'],'after_sha256':owners[self_name]}},
        'authority_projection':{'test_projection':True},'guard_bridge':bridge,'maintenance_source_projection':projection,
        'development_VAL_producer':producer,'development_VAL_manifest':val,
        'forbidden_attempt_counts':dict.fromkeys(('CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'),0)}
    zero=('CUDA_initializations','GC_read_attempts','M1_read_attempts','PT_checkpoint_decodes','TEST_read_attempts','model_constructions',
        'network_attempts','normalization_fits','optimizer_constructions','prior_fits','unbound_payload_read_attempts')
    materialized={'status':'COMPLETE','error':None,'report':{'status':'PASS_ACTUAL_CPU_DEVELOPMENT_VAL_MATERIALIZATION','rows':34934,
        'manifest':val,'independent_numpy_truth_checks':True,'frozen_normalization':norm,'frozen_prior':prior},
        'counts':dict.fromkeys(zero,0)}
    proj={'status':'PASS_EXACT_FOUR_LITERAL_FRAGMENTS_ONLY','installer_reverse_projection_equals_original':True,
        'setup_OOBE_active_reboot_stop_preserved':True,'signed_wire_schema_payload_fields_CPU_GPU_RAM_CBS_WU_cert_ports_task_unchanged':True,
        'worker_identity_observations_preserved':True}
    values={r.DESIGN['path']:design,oldq['path']:original,qref['path']:q,old_design['path']:{'source_before':{}},
        projection['path']:proj,producer['path']:materialized}
    monkeypatch.setattr(r,'REPO',tmp_path);monkeypatch.setattr(r,'read',lambda value:values[value['path']])
    monkeypatch.setattr(r,'campaign_authority_projection',lambda:{'test_projection':True})
    from gx1.contracts import gx1_capped_execution_v1 as guard
    monkeypatch.setattr(guard,'native_v3_m5_side_mean_campaign_guard_source_bridge',lambda value:bridge)
    return SimpleNamespace(design=design,q=q,qref=qref,owners=owners,oldowners=oldowners,engine_name=engine_name,
        root=tmp_path,projection=proj,before=before)


def test_q2_accepts_only_declared_operational_changes_and_explicit_new_files(source_scope):
    x=source_scope;design,q=r.source_qualification(x.qref)
    assert design==x.design and q==x.q
    assert q['source_owners'][x.engine_name]==x.oldowners[x.engine_name]


@pytest.mark.parametrize('change',['engine_changed','owner_missing','unapproved_new_owner','before_tampered','bridge_forged','resource_guard_changed','nonzero_model_counter'])
def test_q2_rejects_any_unqualified_numerical_guard_or_owner_change(source_scope,change):
    x=source_scope
    if change=='engine_changed':
        path=x.root/x.engine_name;path.write_text('changed numeric engine');x.q['source_owners'][x.engine_name]=r.ref(path)['sha256']
    elif change=='owner_missing':x.q['source_owners'].pop(x.engine_name)
    elif change=='unapproved_new_owner':
        path=x.root/'other.py';path.write_text('other');x.q['source_owners']['other.py']=r.ref(path)['sha256']
    elif change=='before_tampered':x.before.write_text('changed old authority')
    elif change=='bridge_forged':x.q['source_compatibility_bridge'][r.SELF]['before_sha256']='0'*64
    elif change=='resource_guard_changed':x.projection['setup_OOBE_active_reboot_stop_preserved']=False
    else:x.q['forbidden_attempt_counts']['model_constructions']=1
    with pytest.raises(ValueError,match='CAMPAIGN_'):r.source_qualification(x.qref)


@pytest.mark.parametrize('role',['qualification_reference','qualification_interrupted','qualification_cold'])
def test_fresh002_rejects_retired_qualifier_roles_without_any_nn(role):
    with pytest.raises(ValueError,match='CAMPAIGN_ROLE'):r.segment_bounds(role)


@pytest.mark.parametrize('fault',[None,*r.GLOBAL_FLAGS,'selector','other_gate','own_bool'])
def test_fresh002_isolated_positive_preflight_and_exact_permission_negatives(monkeypatch,tmp_path,fault):
    """Replace the old001 positive fixture; never touch a real claimed ROOT."""
    repo=tmp_path/'repo';plans=repo/'configs/research';plans.mkdir(parents=True);e=tmp_path/'e';e.mkdir()
    name='NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_EPOCH_20261129_999'
    assert not (Path('/home/andre2/GX1_RUNS')/name).exists()
    path=plans/(name+'.json');policy_path=repo/'NEXT_RUN_POLICY.json';stage='isolated_fresh002'
    def put(path,value):
        path.write_text(json.dumps(value,sort_keys=True)+'\n')
        return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    plan={'run_id':name,'stage':name.lower(),'role':'epoch','output_root':'/home/andre2/GX1_RUNS/'+name,
        'starting_cursor':0,'ending_cursor':3694,'metadata':{'runtime':{'stub':'metadata-only'}},'source_qualification':{},
        'validation_manifest':{},'parent_campaign_checkpoint':None,'qualification_reference':None,
        'metadata_input_roles':[],'inputs':{},'payload_stat':{}}
    bound=put(path,plan)
    def read(value):
        if value==r.DESIGN:return {'stage':stage}
        p=Path(value['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==value['sha256']
        return json.loads(p.read_text())
    monkeypatch.setattr(r,'read',read);monkeypatch.setattr(r,'REPO',repo);monkeypatch.setattr(r,'E',e)
    monkeypatch.setattr(r.o,'POLICY',policy_path);monkeypatch.chdir(repo)
    monkeypatch.setattr(r,'build_campaign_plan',lambda *a,**k:copy.deepcopy(plan))
    monkeypatch.setattr(r.core,'collect_future_cuda_runtime_metadata',lambda:{'stub':'metadata-only'})
    monkeypatch.setattr(r.core,'future_cuda_runtime_matches',lambda a,b:None if a==b else pytest.fail('runtime changed'))
    monkeypatch.setattr(r.subprocess,'check_output',lambda *a,**k:'work/gx1-current\n')
    policy={k:False for k in r.GLOBAL_FLAGS};policy['current_work']={'active_stage':stage,'current_research_id':stage}
    policy[plan['stage']]=r.gate_campaign(bound,False)
    expected=None
    if fault in r.GLOBAL_FLAGS:
        policy[fault]=True;expected='CAMPAIGN_GLOBAL_FLAGS'
    elif fault=='selector':
        policy['current_work']['active_stage']='stale001';expected='CAMPAIGN_ACTIVE_SELECTION'
    elif fault=='other_gate':
        policy['native_other']={'remaining_invocations':1};expected='CAMPAIGN_OTHER_ROUTES_CLOSED'
    elif fault=='own_bool':
        policy[plan['stage']]['remaining_invocations']=False;expected='CAMPAIGN_EXACT_ONE_USE_GATE'
    put(policy_path,policy)
    if expected:
        with pytest.raises(ValueError,match=expected):
            r.require_current_ta_campaign_metadata(plan_path=bound['path'],plan_sha256=bound['sha256'])
    else:
        observed=r.require_current_ta_campaign_metadata(plan_path=bound['path'],plan_sha256=bound['sha256'])
        assert observed['preflight']is True and observed['plan']==bound
        assert not Path(plan['output_root']).exists()and not (e/(name+'_ADMITTED_POLICY.json')).exists()
