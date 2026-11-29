"""Technical-only MAIN preparation/admission, never an NN or payload run."""
import copy
from types import SimpleNamespace
import pytest
from gx1.audit import native_future_state_m5_side_mean_full_run_v1 as run
from gx1.audit import native_future_state_m5_side_mean_full_train_v1 as backend


def _ref(path):return {'path':str(path),'sha256':'a'*64}


def _designs(monkeypatch):
    d=_ref(run.EXECUTION_DESIGN_PATH);s=_ref(run.SOURCE_DESIGN_PATH)
    monkeypatch.setattr(run,'execution_design',lambda:d)
    monkeypatch.setattr(run,'source_design',lambda:s)
    return d,s


def _scope():
    p={'source_snapshot':_ref('/tmp/technical_snapshot.json'),
        'input_binding':{'execution_profile':{'name':run.FEATURE_PROFILE,'contract_sha256':'b'*64},
            'contract_sha256':'c'*64,'input_normalization_sha256':'d'*64}}
    s={'status':'PASS_TECHNICAL_ONLY_SCOPE','execution_profile':p['input_binding']['execution_profile'],
        'source_snapshot':p['source_snapshot'],'input_binding_sha256':'c'*64,
        'normalization_sha256':'d'*64,'TRAIN_rows':354550,'external_macro_fields_consumed':0,
        'GC_consumed':False,'M1_consumed':False,'own_XAU_D1_fields4_native_derived':True,
        'previous_macro_known_by_use_status':'UNKNOWN_PRESERVED_NOT_APPLICABLE_TO_EXCLUDED_FIELDS'}
    return p,s


def test_full_scope_is_all_rows_and_same_25_counts_without_initializer():
    n=run.operation_limits()
    assert len(n)==25 and n['optimizer_steps']==n['observer_records']==3694
    assert n['scoring_forwards']==1385 and n['model_forwards']==5079
    assert n['checkpoint_writes']==n['checkpoint_readbacks']==17
    assert n['checkpoint_loads']==n['model_restores']==n['CONTROL_VAL_TEST_rows']==0
    assert len(run.CHECKPOINT_NAMES)==len(run.CHECKPOINT_CURSORS)==17
    assert run.CHECKPOINT_NAMES[-2:]==['PRE_EVAL3694.pt','FINAL3694.pt']
    assert run.NAME=='NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_20261129_001'
    assert run.FLAG=='--v3-m5-technical-only-full-train-plan-sha256'


@pytest.mark.parametrize('stage',[None,{}, {'status':'SOURCE_PREPARATION_ONLY_NO_NN_ADMISSION'},
    {'status':'CLOSED_CONSUMED_COMPLETE','remaining_invocations':True},
    {'status':'CLOSED_CONSUMED_COMPLETE','remaining_invocations':1}])
def test_pending_own_initial_stops_before_design_model_or_output(monkeypatch,stage):
    calls=[];policy={}if stage is None else{run.initial.STAGE:stage}
    monkeypatch.setattr(run,'ref',lambda p:_ref(p))
    def read(binding):
        calls.append(binding['path']);assert binding['path']==str(run.o.POLICY)
        return policy
    monkeypatch.setattr(run,'read',read)
    with pytest.raises(ValueError,match='TA_FULL_MISSING_OWN_INITIAL'):
        run.build_plan({})
    assert calls==[str(run.o.POLICY)]


@pytest.mark.parametrize('key,path',[('design',run.EXECUTION_DESIGN_PATH),('source_design',run.SOURCE_DESIGN_PATH)])
def test_design_reference_is_exact_stage_owned_canonical_path(monkeypatch,key,path):
    binding=_ref(path);policy={run.STAGE:{key:binding}}
    monkeypatch.setattr(run,'ref',lambda p:_ref(p));monkeypatch.setattr(run,'read',lambda b:policy)
    accessor=run.execution_design if key=='design'else run.source_design
    assert accessor()==binding
    policy[run.STAGE][key]=_ref('/tmp/other.json')
    with pytest.raises(ValueError,match='CANONICAL'):accessor()


@pytest.mark.parametrize('change',['status','profile','snapshot','normalization','external','GC','M1','nativeD1','unknown_relabel'])
def test_technical_scope_cannot_be_macro_waiver_or_other_inputs(monkeypatch,change):
    physical,proof=_scope();binding=_ref('/tmp/scope.json')
    if change=='status':proof.update(status='PASS',known_by_use_qualified=True)
    elif change=='profile':proof['execution_profile']={**proof['execution_profile'],'name':'full_macro'}
    elif change=='snapshot':proof['source_snapshot']=_ref('/tmp/other.json')
    elif change=='normalization':proof['normalization_sha256']='e'*64
    elif change=='external':proof['external_macro_fields_consumed']=False
    elif change=='GC':proof['GC_consumed']=True
    elif change=='M1':proof['M1_consumed']=True
    elif change=='nativeD1':proof['own_XAU_D1_fields4_native_derived']=False
    else:proof['previous_macro_known_by_use_status']='PASS'
    monkeypatch.setattr(run,'read',lambda r:proof)
    with pytest.raises(ValueError,match='TA_FULL_GENUINE_TECHNICAL_SCOPE'):
        run.require_scope_clearance(binding,physical)


def test_technical_scope_accepts_genuine_exclusion_contract(monkeypatch):
    physical,proof=_scope();monkeypatch.setattr(run,'read',lambda r:copy.deepcopy(proof))
    assert run.require_scope_clearance(_ref('/tmp/scope.json'),physical)==proof


@pytest.mark.parametrize('admitted',[False,True])
def test_typed_one_use_gate_and_exact_global_flags(monkeypatch,admitted):
    _designs(monkeypatch);b=_ref(run.PLAN);scope=_ref('/tmp/scope.json');q=_ref(run.SOURCE_QUALIFICATION_PATH)
    gate=run.gate(b,admitted,scope_clearance=scope,source_qualification=q)
    assert gate['input_scope']==run.INPUT_SCOPE and gate['main_fit_authorized']is admitted
    assert run.require_gate(gate,b,admitted,scope_clearance=scope,source_qualification=q)==gate
    policy=dict.fromkeys(run.o.DEV_FLAGS,False)
    if admitted:
        for k in('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed'):policy[k]=True
    run.validate_flags(policy,admitted)
    gate['remaining_invocations']=bool(gate['remaining_invocations'])
    with pytest.raises(ValueError,match='TA_FULL_TYPED_GATE'):
        run.require_gate(gate,b,admitted,scope_clearance=scope,source_qualification=q)


def test_payload_allowlist_only_current_inputs_and_own_full_checkpoints(tmp_path):
    plan={'inputs':{'feature_archive':_ref(tmp_path/'technical_inputs.npz'),
        'target_arrays':_ref(tmp_path/'truth.npz')}}
    allowed=run.payload_allowlist(plan,tmp_path)
    assert len(allowed)==20
    assert str(run.initial.ROOT/'INITIAL.pt')not in allowed
    assert str(tmp_path/'POST_TAIL002.pt')not in allowed
    assert str(tmp_path/'PRE_EVAL3694.pt')in allowed


def test_technical_admission_cannot_use_tail_lane(monkeypatch):
    with pytest.raises(ValueError,match='M5_TA_FULL_PLAN_SCOPE'):
        backend.require_admission('technical_tail',{'input_scope':run.INPUT_SCOPE},_ref(run.PLAN))


@pytest.mark.parametrize('technical',[False,True])
def test_technical_fresh_state_uses_actual_own_initial_counts_only(monkeypatch,technical):
    fresh={'named_modes':{'':True,'body':True},'nonpersistent_buffer_names':['body.mask'],
        'nonpersistent_buffers_sha256':'a'*64,'parameter_names_sha256':'b'*64,'grad_none':True}
    model=SimpleNamespace(research_objective={'new':'technical'},training_objective='M5_side_mean',state_dict=lambda:{})
    optimizer=SimpleNamespace(state={});state={'fresh':None,'technical_only':technical,
        'saved_initial_outside':copy.deepcopy(fresh),'initial_reference':{'model_state_sha256':'c'*64,'rng_sha256':'c'*64},
        'plan':{'model_contract':model.research_objective}}
    monkeypatch.setattr(backend,'outside_state',lambda m:copy.deepcopy(fresh));monkeypatch.setattr(backend,'require_outside',lambda a,b:{})
    monkeypatch.setattr(backend.core,'state_sha',lambda value:'c'*64);monkeypatch.setattr(backend.core,'training_rng',lambda:{})
    from gx1.audit import native_future_state_step_observer_v1 as observer
    monkeypatch.setattr(observer,'NativeFutureStateStepObserver',lambda:SimpleNamespace(reports=[]))
    if technical:
        assert backend.require_fresh(model,optimizer,state)==fresh
        assert state['observer'].reports==[]
    else:
        with pytest.raises(ValueError,match='M5_FULL_FRESH_FACTORY_NOT_CHECKPOINT_INITIALIZER'):
            backend.require_fresh(model,optimizer,state)


def _engine_fixture(monkeypatch):
    sd=_ref(run.SOURCE_DESIGN_PATH);ip=_ref(run.initial.PLAN);score=_ref('/tmp/new_initial_score.json')
    schedule=backend.train.seal({'rows':354550,'logical_batches':3694,'batches_per_pass':3694,
        'batch_rows':96,'drop_last':False,'shuffle':False,'update_flags':[True]*3694,
        'batch_issue_ns_sha256':['a'*64]*3694,'batch_source_rows_sha256':['b'*64]*3694})
    batches=[{'batch':i,'start':i*96,'stop':min((i+1)*96,354550),'rows':min(96,354550-i*96),
        'issue_ns_sha256':'a'*64,'qualified_source_rows_sha256_reused':'b'*64}for i in range(3694)]
    recipe={'train_batch_rows':96,'eval_batch_rows':256,'passes':1,'checkpoint_every_optimizer_updates':256}
    physical={'runtime':{'observed_utc':'planned'},'target_contract':{'contract_sha256':'c'*64}}
    value={'physical_metadata':physical,'model_contract':{'new':'technical'},'physical_input_identity':{'new':'identity'},
        'initial_receipt':{'new':'own_INITIAL'},'initial_plan':ip,'initial_score':score,
        'saved_initial_outside':{'named_modes':{}},'canonical_schedule':schedule,'whole_review_spec':_ref('/tmp/new_spec.json'),
        'scope_clearance':_ref('/tmp/scope.json'),'mechanics_qualification':_ref('/tmp/mechanics.json'),'source_design':sd,'design':{'recipe':recipe,'basis':{'full_clock_seal':_ref('/tmp/clock.json')}}}
    plan={'input_scope':run.INPUT_SCOPE,'output_root':str(run.ROOT),'physical_metadata':copy.deepcopy(physical),
        'training_objective':'M5_side_mean','backbone_gradient_policy':None,'model_contract':value['model_contract'],
        'physical_input_identity':value['physical_input_identity'],'recipe':recipe,'metadata':{'runtime':physical['runtime'],
            'target_contract':physical['target_contract']},'schedule':schedule,'limits':backend.operation_limits('main'),
        'initial_reference':value['initial_receipt'],'initial_plan':ip,'initial_score':score,
        'whole_review_spec':value['whole_review_spec'],'scope_clearance':value['scope_clearance'],'mechanics_qualification':value['mechanics_qualification'],'source_owners':{'x':'d'*64}}
    plan['metadata']['trajectory']=backend.train.seal({'source_design':sd,'initial_plan':ip,'schedule':schedule,
        'recipe':recipe,'model_contract':plan['model_contract'],'physical_input_identity':plan['physical_input_identity'],
        'lane':'main','input_scope':run.INPUT_SCOPE,'source_owners':plan['source_owners']})
    monkeypatch.setattr(backend,'require_technical_admission',lambda *a:_ref('/tmp/policy.json'))
    monkeypatch.setattr(run,'final_metadata',lambda:value)
    monkeypatch.setattr(backend,'read',lambda b:{'batches':batches})
    monkeypatch.setattr(backend.core,'future_cuda_runtime_matches',lambda planned,live:None)
    return value,plan,batches


def test_technical_engine_binds_entire_clock_and_own_initial_without_payload(monkeypatch):
    value,plan,batches=_engine_fixture(monkeypatch)
    state=backend.bind_engine('main',plan,_ref(run.PLAN),{'observed_utc':'live'})
    assert state['technical_only']is True and state['full_batch_indices']==list(range(3694))
    assert state['initial_reference']==value['initial_receipt']
    assert state['actual_full_clock_validated']is False and state['fresh']is None


@pytest.mark.parametrize('change',['tail_rows','count','model','initial','trajectory'])
def test_technical_engine_rejects_clock_count_or_reference_drift(monkeypatch,change):
    value,plan,batches=_engine_fixture(monkeypatch)
    if change=='tail_rows':batches[-1]['rows']=21
    elif change=='count':plan['limits']['optimizer_steps']=3693
    elif change=='model':plan['model_contract']={'old':'macro'}
    elif change=='initial':plan['initial_reference']={'old':'macro_INITIAL'}
    else:plan['metadata']['trajectory']['input_scope']='macro'
    with pytest.raises(ValueError):backend.bind_engine('main',plan,_ref(run.PLAN),{})


@pytest.mark.parametrize('change',[None,'missing','path','initial','binding','model','snapshot','all10','outside','reference_count','cold_count','initializer'])
def test_main_requires_actual_current_technical_gradient_and_cold_proof(monkeypatch,change):
    binding=_ref(run.E/'V3_M5_TECHNICAL_ONLY_MECHANICS_QUALIFICATION_20261129_001.json')
    design={'basis':{'mechanics_qualification':binding,'own_INITIAL_plan':_ref(run.initial.PLAN)}}
    physical={'input_binding':{'contract_sha256':'b'*64},'source_snapshot':_ref('/tmp/snapshot.json')}
    model={'contract_sha256':'c'*64};proof={'status':'PASS_TECHNICAL_ONLY_MECHANICS',
        'initial_plan':design['basis']['own_INITIAL_plan'],'input_binding_sha256':'b'*64,
        'model_contract_sha256':'c'*64,'source_snapshot':physical['source_snapshot'],
        'all10_bit_exact':True,'outside_preserved':True,'reference_optimizer_updates':2,
        'cold_optimizer_updates':1,'technical_weights_never_MAIN_initializer':True}
    if change=='missing':del design['basis']['mechanics_qualification']
    elif change=='path':design['basis']['mechanics_qualification']=_ref('/tmp/old_mechanics.json')
    elif change=='initial':proof['initial_plan']=_ref('/tmp/old_INITIAL.json')
    elif change=='binding':proof['input_binding_sha256']='d'*64
    elif change=='model':proof['model_contract_sha256']='d'*64
    elif change=='snapshot':proof['source_snapshot']=_ref('/tmp/old_snapshot.json')
    elif change=='all10':proof['all10_bit_exact']=False
    elif change=='outside':proof['outside_preserved']=False
    elif change=='reference_count':proof['reference_optimizer_updates']=1
    elif change=='cold_count':proof['cold_optimizer_updates']=True
    elif change=='initializer':proof['technical_weights_never_MAIN_initializer']=False
    monkeypatch.setattr(run,'read',lambda b:proof)
    if change is None:assert run.require_mechanics_qualification(design,physical,model)==binding
    else:
        with pytest.raises(ValueError):run.require_mechanics_qualification(design,physical,model)


@pytest.mark.parametrize('change',[None,'SEG_as_training','missing_optimizer','source_drift','seed_drift'])
def test_production_training_recipe_keeps_initial_forward_recipe_separate(change):
    segment={'batch_rows':256,'batches':1385,'no_optimization':True,'seed':20260911}
    training={'train_batch_rows':96,'eval_batch_rows':256,'passes':1,
        'checkpoint_every_optimizer_updates':256,'seed':20260911,
        'optimizer':{'lr':.0001,'weight_decay':.0001},'gradient_clip_norm':1.}
    parent={'recipe':copy.deepcopy(segment),'training_recipe':copy.deepcopy(training)}
    design={'recipe':copy.deepcopy(training)};source={'recipe':copy.deepcopy(training)}
    if change=='SEG_as_training':
        parent['training_recipe']=copy.deepcopy(segment);design['recipe']=copy.deepcopy(segment);source['recipe']=copy.deepcopy(segment)
    elif change=='missing_optimizer':
        del parent['training_recipe']['optimizer'];design['recipe']=copy.deepcopy(parent['training_recipe']);source['recipe']=copy.deepcopy(parent['training_recipe'])
    elif change=='source_drift':source['recipe']['optimizer']['lr']=.001
    elif change=='seed_drift':parent['recipe']['seed']+=1
    if change is None:
        assert run.require_training_recipe(design,parent,source)==training
        assert parent['recipe']==segment and parent['recipe']!=training
    else:
        with pytest.raises(ValueError,match='TA_FULL_AUTHENTIC_TRAINING_RECIPE_NOT_INITIAL_FORWARD_RECIPE'):
            run.require_training_recipe(design,parent,source)
