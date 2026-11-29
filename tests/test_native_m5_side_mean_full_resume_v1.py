"""Source/fake resume contracts only; no genuine tensors, payloads or CUDA."""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from gx1.audit import native_future_state_m5_side_mean_full_train_v1 as r
import importlib.util
_FIXTURE_PATH=Path(__file__).resolve().with_name('test_native_m5_side_mean_full_engine_v1.py')
_FIXTURE_SPEC=importlib.util.spec_from_file_location('gx1_full_engine_resume_test_fixture',_FIXTURE_PATH)
_FIXTURE=importlib.util.module_from_spec(_FIXTURE_SPEC)
_FIXTURE_SPEC.loader.exec_module(_FIXTURE)
fake_flow,ENGINE=_FIXTURE.fake_flow,_FIXTURE.ENGINE


@pytest.mark.parametrize('start', [0, 1, 255, 256, 3328, 3693, 3694])
def test_suffix_limits_keep_full_eval_and_only_remaining_updates(start):
    counts=r.resume_operation_limits(start)
    assert counts['backward_calls']==counts['optimizer_steps']==counts['observer_records']==3694-start
    assert counts['model_forwards']==3694-start+1385
    assert counts['checkpoint_writes']==sum(i>start for i in range(256,3694,256))+2
    assert counts['checkpoint_loads']==counts['model_restores']==1
    assert counts['truth_fields_decoded']==14 and counts['scoring_forwards']==1385
    assert all(counts[k]==0 for k in ('autograd_calls','CONTROL_VAL_TEST_rows','normalization_fits','prior_fits','skipped_batches'))


@pytest.mark.parametrize('start',[True, False, -1,3695,1.0,None])
def test_typed_suffix_cursor_rejected(start):
    with pytest.raises(ValueError,match='TYPED_CURSOR'):r.resume_operation_limits(start)


@pytest.mark.parametrize('start',[256,3693,3694])
def test_existing_full_engine_resumes_prefix_without_extra_initial_or_renumbering(monkeypatch,start):
    run,plan,state,events=fake_flow(monkeypatch,scope='main_resume',starting_cursor=start)
    result=run(plan,{'path':'new-execution.json','sha256':'new'}, {}, {},m5_side_mean_scope='main_resume')
    assert result['counts']==plan['limits']
    assert [e[1] for e in events if e[0]=='step']==list(range(start,3694))
    assert [e[2] for e in events if e[0]=='step']==list(range(start,3694))
    assert all(s.get('restored_original_prefix') for s in state['steps'][:start])
    assert len(state['steps'])==3694 and len(state['boundaries'])==3694-start
    checkpoints=[e for e in events if e[0]=='checkpoint']
    assert [Path(e[1]).name for e in checkpoints]==['UPDATE%06d.pt'%i for i in range(256,3694,256)if i>start]+['PRE_EVAL3694.pt','FINAL3694.pt']
    assert all(e[2]['original_plan_ref']==state['original_binding'] for e in checkpoints)
    assert not any(Path(e[1]).name=='INITIAL.pt' for e in checkpoints)
    assert events.index(('restore',start))<events.index(('owner_score',3694))
    assert events[-1]==('finish',True,None)


def test_resume_optin_delegates_to_existing_full_engine_and_rejects_mixed_scope():
    fn=next(n for n in ast.parse(ENGINE.read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='physical_all_tf_resume')
    calls=[]
    def need(ok,why):
        if not ok:raise ValueError(why)
    def full(*args,**kwargs):calls.append((args,kwargs));return 'current-full-owner'
    env={'need':need,'physical_all_tf':full}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(ENGINE),'exec'),env)
    assert env[fn.name]({}, {}, {}, {},m5_side_mean_scope='main_resume')=='current-full-owner'
    assert calls[0][1]=={'m5_side_mean_scope':'main_resume'}
    for kwargs in ({'m5_side_mean_scope':'main'},{'m5_side_mean_scope':'main_resume','order_scope':{}}):
        with pytest.raises(ValueError,match='EXACT_RESUME_OPT_IN'):env[fn.name]({}, {}, {}, {},**kwargs)


def test_resume_is_closed_before_payload_until_fixed_canonical_guard_exists(monkeypatch):
    from gx1.contracts import gx1_capped_execution_v1 as guard
    monkeypatch.delattr(guard,'require_native_v3_m5_side_mean_full_resume_execution',raising=False)
    def forbidden(*args,**kwargs):raise AssertionError('metadata/payload touched before missing guard refusal')
    monkeypatch.setattr(r,'read',forbidden)
    with pytest.raises(ValueError,match='CANONICAL_GUARD_NOT_IMPLEMENTED'):r.bind_resume_engine({}, {'sha256':'0'*64},{})


@pytest.fixture
def restore_fake(monkeypatch):
    digest=lambda value:hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    rng=[343];events=[];model=SimpleNamespace(weight=0,training=True,training_objective='M5_side_mean',research_objective={'contract_sha256':'candidate'},np_buffer='unchanged',grad_none=True)
    model.state_dict=lambda:{'weight':model.weight};optimizer=SimpleNamespace(state={})
    def outside(_):return {'named_modes':{str(i):model.training for i in range(625)},'nonpersistent_buffer_names':[str(i)for i in range(60)],'nonpersistent_buffers_sha256':digest(model.np_buffer),'parameter_names_sha256':digest('names'),'grad_none':model.grad_none}
    monkeypatch.setattr(r,'outside_state',outside);monkeypatch.setattr(r.core,'state_sha',digest);monkeypatch.setattr(r.core,'training_rng',lambda:{'rng':rng[0]})
    def require_outside(before,after):
        checks={k:before[k]==after[k]for k in before}
        if not all(checks.values())or not after['grad_none']:raise ValueError('outside mutated')
        return checks
    monkeypatch.setattr(r,'require_outside',require_outside)
    schedule=r.train.seal({'logical_batches':2,'batches_per_pass':2,'update_flags':[True,True],'selected_full_batch_indices':[0,3693],'full_schedule_sha256':digest('fullclock'),'batch_source_rows_sha256':[digest('source0'),digest('source3693')],'batch_issue_ns_sha256':[digest('issue0'),digest('issue3693')]})
    original={'schema_version':r.SCHEMA,'source_design':r.DESIGN,'lane':'technical_tail','training_objective':'M5_side_mean','backbone_gradient_policy':None,'model_contract':model.research_objective,'physical_input_identity':{'full':'identity'},'schedule':schedule,'initial_reference':{'model_state_sha256':digest(model.state_dict()),'rng_sha256':digest({'rng':343})},'initial_score':{'path':'own-full-initial.json','sha256':digest('initial')},'metadata':{}}
    trajectory=r.train.seal({'schedule':schedule,'model_contract':original['model_contract'],'physical_input_identity':original['physical_input_identity'],'lane':'technical_tail'});original['metadata']['trajectory']=trajectory;binding={'path':'own-technical002.json','sha256':digest('plan')};runtime={'genuine':'bound-runtime'}
    steps=[{'skip_update':False,'full_clock_binding':{'logical_index':i,'full_batch_index':j,'rows':96 if i==0 else 22,'full_schedule_sha256':schedule['full_schedule_sha256'],'source_rows_sha256':schedule['batch_source_rows_sha256'][i],'issue_ns_sha256':schedule['batch_issue_ns_sha256'][i]}}for i,j in enumerate([0,3693])]
    def make(model,optimizer,**kw):return {'trajectory':kw['trajectory'],'position':r.train.position(kw['trajectory']['schedule'],kw['cursor']),'model_state':model.state_dict(),'optimizer_state':copy.deepcopy(optimizer.state),'scheduler_state':None,'rng_state':{'rng':rng[0]},'training':model.training,'optimizer_parameter_names':['weight'],'steps':copy.deepcopy(kw['steps']),'scores':copy.deepcopy(kw['scores']),'producer':{'original_plan':kw['original_plan_ref'],'lane':kw['lane'],'runtime':kw['producer_runtime']}}
    monkeypatch.setattr(r.train,'make_checkpoint',make);monkeypatch.setattr(r.train,'checkpoint_proof',lambda cp:{k:digest(cp[k])for k in r.FULL10})
    model.weight=2;optimizer.state={'weight':{'step':2}};rng[0]=19
    checkpoint=make(model,optimizer,trajectory=trajectory,original_plan_ref=binding,lane='technical_tail',cursor=2,steps=steps,scores={'INITIAL':original['initial_score']},producer_runtime=runtime)
    receipt={'schema_version':'gx1_native_future_state_training_checkpoint_receipt_v1','original_plan':binding,'producer_lane':'technical_tail','producer_runtime':runtime,'logical_cursor':2,'optimizer_updates':2,'trajectory_sha256':trajectory['contract_sha256'],'proof':r.train.checkpoint_proof(checkpoint),'checkpoint':{'path':'own-technical002.pt','sha256':digest('bytes')}}
    model.weight=0;optimizer.state={};rng[0]=343
    def strict(model,optimizer,cp,**kw):
        events.append(('strict_restore',kw));assert kw['trajectory']==trajectory and kw['original_plan_ref']==binding and kw['expected_cursor']==2 and kw['expected_state_proof']==receipt['proof']
        model.weight=cp['model_state']['weight'];optimizer.state=copy.deepcopy(cp['optimizer_state']);rng[0]=cp['rng_state']['rng'];return cp['position']
    monkeypatch.setattr(r.train,'strict_restore',strict)
    def run():return r.restore_current_checkpoint(model=model,optimizer=optimizer,checkpoint=checkpoint,receipt=receipt,original_plan=original,original_binding=binding,current_runtime=runtime,fresh=outside(model))
    return SimpleNamespace(run=run,model=model,optimizer=optimizer,checkpoint=checkpoint,receipt=receipt,original=original,binding=binding,runtime=runtime,rng=rng,events=events,digest=digest)


def test_authentic_technical_cp2_restore_only_keeps_all10_without_any_new_step(restore_fake):
    f=restore_fake;proof=f.run()
    assert proof['full10_before']==proof['full10_after']==f.receipt['proof']
    assert proof['outside_before']==proof['outside_after']
    assert proof['cursor']==2 and proof['producer_lane']=='technical_tail'
    assert proof['new_model_forwards']==proof['new_optimizer_steps']==proof['new_feature_target_payload_decodes']==0
    assert proof['technical_weights_never_MAIN_initializer']is True
    assert proof['full_3694_trained_state_proven']is False
    assert len(f.events)==1 and f.model.weight==2 and f.optimizer.state['weight']['step']==2 and f.rng[0]==19


@pytest.mark.parametrize('change',[
    lambda f:f.checkpoint['producer'].update(lane='main'),
    lambda f:f.receipt.update(logical_cursor=True),
    lambda f:f.receipt.update(original_plan={'path':'wrong','sha256':'0'*64}),
    lambda f:f.receipt.update(proof={}),
    lambda f:f.original.update(training_objective='legacy'),
    lambda f:f.model.__setattr__('training_objective','legacy'),
    lambda f:f.model.__setattr__('weight',99),
    lambda f:f.optimizer.state.update(unexpected=1),
    lambda f:f.checkpoint['steps'][1]['full_clock_binding'].update(full_batch_index=1),
    lambda f:f.checkpoint['steps'][1]['full_clock_binding'].update(source_rows_sha256='wrong'),
    lambda f:f.checkpoint['scores'].update(SELECTED='forbidden'),
])
def test_wrong_original_or_checkpoint_rejected_before_any_state_copy(restore_fake,change):
    f=restore_fake;change(f)
    with pytest.raises(ValueError,match='M5_FULL_'):f.run()
    assert not f.events


@pytest.mark.parametrize('mutation',['model','optimizer','RNG','mode','NP','grad'])
def test_post_restore_full10_or_outside_mutation_cannot_be_hidden(restore_fake,monkeypatch,mutation):
    f=restore_fake;strict=r.train.strict_restore
    def mutate(*args,**kwargs):
        result=strict(*args,**kwargs)
        if mutation=='model':f.model.weight+=1
        elif mutation=='optimizer':f.optimizer.state['weight']['step']+=1
        elif mutation=='RNG':f.rng[0]+=1
        elif mutation=='mode':f.model.training=False
        elif mutation=='NP':f.model.np_buffer='changed'
        else:f.model.grad_none=False
        return result
    monkeypatch.setattr(r.train,'strict_restore',mutate)
    with pytest.raises(ValueError):f.run()
    assert len(f.events)==1


@pytest.mark.parametrize('finish_failure',[False,True])
def test_restore_failure_reaches_existing_finish_and_preserves_original_error(monkeypatch,finish_failure):
    run,plan,state,events=fake_flow(monkeypatch,scope='main_resume',starting_cursor=256,failure='restore',finish_failure=finish_failure)
    with pytest.raises(ValueError,match='ORIGINAL_RESTORE_FAILURE')as caught:
        run(plan,{}, {}, {},m5_side_mean_scope='main_resume')
    finishes=[event for event in events if event[0]=='finish']
    assert len(finishes)==1 and finishes[0][1]is False and finishes[0][2]is caught.value
    assert not any(event[0]in('step','checkpoint','owner_score')for event in events)
    assert bool(state.get('finish_error'))is finish_failure


@pytest.mark.parametrize('start',[256,3693])
def test_real_finish_publishes_actual_suffix_indices_for_new_observations(monkeypatch,tmp_path,start):
    store={};reports=[{'logical_index':i}for i in range(start,3694)];fresh={'named_modes':{'synthetic':True},'grad_none':True}
    def publish(root,name,value):
        key=str(Path(root)/name);store[key]=copy.deepcopy(value);return {'path':key,'sha256':'1'*64}
    monkeypatch.setattr(r.o,'development_publish',publish);monkeypatch.setattr(r,'read',lambda ref:copy.deepcopy(store[ref['path']]))
    monkeypatch.setattr(r,'outside_state',lambda model:copy.deepcopy(fresh));monkeypatch.setattr(r.train,'checkpoint_proof',lambda checkpoint:{'synthetic':'full10'})
    limits=r.resume_operation_limits(start);proofs=[publish(tmp_path,'IO%d.json'%i,{'checks':{'full10':True}})for i in range(limits['checkpoint_writes'])]
    state={'lane':'main_resume','starting_cursor':start,'plan':{'limits':limits},'root':tmp_path,'observer':SimpleNamespace(reports=reports,_pending=None),'full_batch_indices':list(range(3694)),'steps':[{}for _ in range(3694)],'boundaries':[{'outside_checks':{'unchanged':True}}for _ in reports],'checkpoint_receipts':[],'checkpoint_proofs':proofs,'eval_checks':[{'precleanup':True}for _ in range(1385)],'eval_invariants':{'before':{'same':'state'},'after':{'same':'state'}},'fresh':fresh,'actual_full_clock_validated':True,'make_checkpoint':lambda cursor:{},'report':None}
    state_ref=r.finish(model=SimpleNamespace(),optimizer=SimpleNamespace(),counts=copy.deepcopy(limits),completed=True,error=None,state=state)
    result=store[state_ref['path']];observed=store[result['observations']['path']]
    assert result['status']=='PASS'
    assert observed['reports']==reports
    assert observed['logical_full_batch_indices']==list(range(start,3694))
    assert observed['technical_only']is False

# BEGIN GX1 CURRENT TA RECOVERY TESTS 20261129 001
from gx1.audit import native_future_state_m5_side_mean_full_resume_v1 as current


@pytest.mark.parametrize('role,n,cp,loads', [('reference',2,3,0),('interrupted',1,2,0),('cold',1,1,1)])
def test_current_ta_exact_technical_limits_have_no_eval_or_extra_forward(role,n,cp,loads):
    value=current.qualification_limits(role)
    assert value['model_forwards']==value['backbone_forwards']==value['readout_forwards']==n
    assert value['optimizer_steps']==value['backward_calls']==value['observer_records']==n
    assert value['checkpoint_writes']==value['checkpoint_readbacks']==value['checkpoint_prepublication_loads']==value['checkpoint_receipt_writes']==cp
    assert value['checkpoint_loads']==value['model_restores']==loads
    assert value['truth_fields_decoded']==14
    assert all(value[k]==0 for k in ('scoring_forwards','CONTROL_VAL_TEST_rows','prior_fits','normalization_fits','autograd_calls'))


def test_current_ta_prefix_keeps_whole_clock_and_is_not_a_two_batch_epoch():
    full=r.train.seal(dict(logical_batches=3694,batches_per_pass=3694,optimizer_updates=3694,rows=354550,
        update_flags=[True]*3694,batch_source_rows_sha256=['s']*3694,batch_issue_ns_sha256=['i']*3694))
    value=current.qualification_schedule(full)
    assert value['full_schedule_sha256']==full['contract_sha256'] and value['batches_per_pass']==3694
    assert value['logical_batches']==value['optimizer_updates']==2 and value['full_batch_indices']==[0,1]
    assert len(value['batch_issue_ns_sha256'])==2 and full['logical_batches']==3694


def test_current_ta_real_before_source_projection_and_rejects_unrelated_delta():
    proof=current.current_ta_recovery_source_bridge()
    design=current.read(current.DESIGN)
    assert set(proof)==set(current.OWNED)
    for name in current.OWNED:
        before=Path(design['source_before'][name]['path']).read_text()
        now=(current.REPO/name).read_text()
        assert current.project_recovery_before(name,now)==before
        assert current.project_recovery_before(name,now+'\n# unrelated unqualified change\n')!=before


@pytest.fixture
def current_metadata_checkpoint(monkeypatch):
    h=lambda value:hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    full=r.train.seal(dict(logical_batches=3694,batches_per_pass=3694,optimizer_updates=3694,
        update_flags=[True]*3694,batch_source_rows_sha256=[h('s')]*3694,batch_issue_ns_sha256=[h('i')]*3694))
    design={'qualification_roles':{'interrupted':{'run_id':'NATIVE_V3_M5_TECHNICAL_ONLY_RECOVERY_INTERRUPTED_20261129_001'}}}
    parent={'model_contract':{'contract_sha256':h('model')},'physical_input_identity':{'input':'identity'},
        'recipe':{'seed':343},'initial_reference':{'rng_sha256':h('rng')},'schedule':full,'source_design':{'path':'old-design','sha256':h('old')}}
    original=dict(schema_version=current.SCHEMA,role='interrupted',lane='interrupted',
        run_id=design['qualification_roles']['interrupted']['run_id'],input_scope='native_XAU_technical_only',
        training_objective='M5_side_mean',source_design=current.DESIGN,schedule=current.qualification_schedule(full),
        technical_weights_never_MAIN_initializer=True,
        **{k:parent[k]for k in('model_contract','physical_input_identity','recipe','initial_reference')})
    original['metadata']={'trajectory':r.train.seal({k:original[k]for k in('schedule','model_contract','physical_input_identity','recipe')})}
    binding={'path':'own-interrupted.json','sha256':h('plan')}
    receipt=dict(schema_version='gx1_native_future_state_training_checkpoint_receipt_v1',original_plan=binding,
        producer_lane='interrupted',trajectory_sha256=original['metadata']['trajectory']['contract_sha256'],
        logical_cursor=1,optimizer_updates=1,proof={k:h(k)for k in r.FULL10})
    monkeypatch.setattr(current,'baseline',lambda:(design,parent,{},{}))
    return original,binding,receipt


def test_current_ta_checkpoint_metadata_authenticates_full10_and_typed_cursor(current_metadata_checkpoint):
    original,binding,receipt=current_metadata_checkpoint
    assert current.require_current_ta_checkpoint_metadata(original,binding,receipt)==1


@pytest.mark.parametrize('change', ['cursor_bool','wrong_role','wrong_original','wrong_proof','wrong_trajectory','wrong_recipe','technical_as_main'])
def test_current_ta_checkpoint_metadata_rejects_wrong_function_or_promoted_technical(current_metadata_checkpoint,change):
    original,binding,receipt=copy.deepcopy(current_metadata_checkpoint)
    if change=='cursor_bool':receipt['logical_cursor']=True
    elif change=='wrong_role':receipt['producer_lane']='reference'
    elif change=='wrong_original':receipt['original_plan']={'path':'another.json','sha256':'0'*64}
    elif change=='wrong_proof':receipt['proof'].pop(next(iter(receipt['proof'])))
    elif change=='wrong_trajectory':original['metadata']['trajectory']['recipe']={'seed':344}
    elif change=='wrong_recipe':original['recipe']={'seed':344}
    else:original.update(schema_version=r.SCHEMA,role='main',lane='main',schedule=current.baseline()[1]['schedule'])
    with pytest.raises(ValueError,match='TA_RECOVERY_'):current.require_current_ta_checkpoint_metadata(original,binding,receipt)


def test_current_ta_barrier_authenticates_reference_and_claim_before_wait(monkeypatch,tmp_path):
    receipt={'path':'durable-c1.json','sha256':'1'*64};expected={'path':'ref-c1.json','sha256':'2'*64}
    claim={'path':'claim.json','sha256':'3'*64};proof={k:'4'*64 for k in r.FULL10};published=[]
    monkeypatch.setattr(current,'ref',lambda path:claim)
    monkeypatch.setattr(current,'read',lambda value:{'process_identity':{'pid':123}}if value==claim else {'proof':proof})
    monkeypatch.setattr(current.o,'development_publish',lambda root,name,value:published.append((root,name,value))or{'path':'ready.json','sha256':'5'*64})
    def stop():raise InterruptedError('controlled test stop')
    monkeypatch.setattr(current.signal,'pause',stop)
    state={'plan':{'role':'interrupted','inputs':{'reference_cursor1_receipt':expected}},'steps':[{}],'root':tmp_path}
    with pytest.raises(InterruptedError,match='controlled test stop'):current.wait_for_controlled_interruption(state,receipt)
    root,name,value=published[0]
    assert root==tmp_path and name=='INTERRUPTION_READY.json'and value['process_identity']=={'pid':123}
    assert value['checkpoint_receipt']==receipt and value['actual_next_full_batch']==value['logical_cursor']==1
    assert value['durable_checkpoint_readback_complete']is True and value['waiting_for_ROOT_SIGTERM']is True


@pytest.mark.parametrize('role,firewall_denial,controlled_signal',[(role,False,False)for role in('reference','interrupted','cold','main_resume')]+[('reference',True,False),('interrupted',False,True)])
def test_current_ta_real_inspector_rejects_existing_root_then_run_claim_binds_same_process(monkeypatch,tmp_path,role,firewall_denial,controlled_signal):
    """Execute run -> CLAIM -> bind -> real inspector freshness/policy checks."""
    repo=tmp_path/'repo';plans=repo/'configs/research';plans.mkdir(parents=True)
    evidence=tmp_path/'evidence';evidence.mkdir();policy_path=repo/'NEXT_RUN_POLICY.json'
    root=tmp_path/'RUN';path=plans/'RUN.json';q={'path':str(evidence/'q.json'),'sha256':'0'*64}
    metadata={'runtime':{},'trajectory':{}};p={'run_id':'RUN','stage':'run','role':role,'lane':role,'output_root':str(root),
        'source_qualification':q,'metadata':metadata,'reference_acceptance':None,'interrupted_acceptance':None,
        'original_plan':None,'metadata_input_roles':[],'payload_stat':{},'source_owners':{},
        'inputs':{},'starting_cursor':0,'canonical_schedule':{},'physical_metadata':{},'initial_reference':{},
        'initial_score':{},'schedule':{},'execution':{'internal_seconds':20},'qualification_only':role!='main_resume'}
    # Actual inspector's canonical path remains GX1_RUNS; isolate Path construction only for that prefix.
    real_path=current.Path
    def mapped_path(value):
        return tmp_path if str(value)=='/home/andre2/GX1_RUNS'else real_path(value)
    mapped_path.cwd=real_path.cwd
    p['output_root']=str(tmp_path/'RUN');root=tmp_path/'RUN'
    path.write_text(json.dumps(p));binding=current.ref(path)
    policy={k:(j<3 or j==3 and role=='main_resume')for j,k in enumerate(current.GLOBAL_FLAGS)}
    monkeypatch.setattr(current,'REPO',repo);monkeypatch.setattr(current,'E',evidence);monkeypatch.setattr(current,'Path',mapped_path)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(current,'build_current_ta_full_resume_plan',lambda *a,**k:p)
    monkeypatch.setattr(current,'read',lambda b: json.loads(real_path(b['path']).read_text())if real_path(b['path']).exists()else
        ({'before':{}}if b.get('path')=='INITIAL-state.json'else {}))
    monkeypatch.setattr(current,'baseline',lambda:({}, {}, {}, {'own_INITIAL_STATE':{'path':'INITIAL-state.json','sha256':'0'*64}}))
    monkeypatch.setattr(current.o,'POLICY',policy_path)
    monkeypatch.setattr(current.subprocess,'check_output',lambda *a,**k:'work/gx1-current\n')
    identity={'pid':123,'start_ticks':456,'boot_id':'test'}
    monkeypatch.setattr(current.core,'future_cpu_process_identity',lambda:identity)
    monkeypatch.setattr(current.core.common,'firewall_state',lambda:{'denied_attempts':int(firewall_denial)})
    monkeypatch.setattr(current.core,'collect_future_cuda_runtime_metadata',lambda:{})
    monkeypatch.setattr(current.core,'future_cuda_runtime_matches',lambda *a:None)
    preflight=evidence/'preflight.json';preflight.write_text(json.dumps({'status':'PASS_METADATA_ONLY','canonical_outer_exit0':True,
        'preflight':{'status':'PREFLIGHT_CURRENT_TA_FULL_RESUME_METADATA_ONLY','plan':binding,'role':role,
            'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':False},
        'hardware':{'accepted':True,'child_exit_code':0,'stop_or_fatal':False},
        **{k:binding for k in('hardware_guard_log','stdio_log','launch_log')}}))
    gate=current.gate_current_ta_full_resume(binding,True);gate.update(preflight=current.ref(preflight),source_backup={})
    policy['run']=gate;policy_path.write_text(json.dumps(policy));snapshot=evidence/'RUN_ADMITTED_POLICY.json';snapshot.write_bytes(policy_path.read_bytes())
    monkeypatch.setattr(current.cold,'require_backup',lambda *a:{'run_id':'RUN','label':'SOURCE'})
    from gx1.contracts import gx1_capped_execution_v1 as guard
    monkeypatch.setattr(guard,'require_native_v3_m5_side_mean_full_resume_execution',lambda **k:{'test_guard':True})
    monkeypatch.setattr(current.sys,'addaudithook',lambda *a:None)
    monkeypatch.setattr(current,'bookends',lambda *a:({k:True for k in('HEAD','boots','inputs','plan','policy','sources')},{}))
    payload=evidence/'input.bin';payload.write_bytes(b'synthetic metadata fixture only');payload_ref=current.ref(payload)
    p['inputs']={'feature_archive':payload_ref,'target_arrays':payload_ref}
    path.write_text(json.dumps(p));binding=current.ref(path)
    pre=json.loads(preflight.read_text());pre['preflight']['plan']=binding
    pre.update({k:binding for k in('hardware_guard_log','stdio_log','launch_log')});preflight.write_text(json.dumps(pre))
    gate=current.gate_current_ta_full_resume(binding,True);gate.update(preflight=current.ref(preflight),source_backup={})
    policy['run']=gate;policy_path.write_text(json.dumps(policy));snapshot.write_bytes(policy_path.read_bytes())
    seen=[]
    def physical(plan,bound,pref,live,**kwargs):
        with pytest.raises(ValueError,match='CANONICAL_FRESH_OUTPUT'):
            current.require_current_ta_full_resume_metadata(plan_path=str(path),plan_sha256=bound['sha256'],admitted=True)
        state=(current.bind_current_main_resume_engine(plan,bound,live)if role=='main_resume'else
            current.bind_qualification_engine('ta_recovery_'+role,plan,bound,live))
        assert state['original_binding']==bound and state['lane']==('main_resume'if role=='main_resume'else role)
        seen.append(state)
        if controlled_signal:raise InterruptedError('CURRENT_TA_RECOVERY_CONTROLLED_SIGTERM')
        return {'full_final_state_proof':{}}if role=='cold'else{}
    if role=='cold':
        p['inputs']['reference_cursor2_receipt']={'path':str(evidence/'expected.json'),'sha256':'0'*64}
        (evidence/'expected.json').write_text('{"proof":{}}')
        p['inputs']['reference_cursor2_receipt']=current.ref(evidence/'expected.json')
        path.write_text(json.dumps(p));binding=current.ref(path)
        pre['preflight']['plan']=binding;pre.update({k:binding for k in('hardware_guard_log','stdio_log','launch_log')})
        preflight.write_text(json.dumps(pre));gate=current.gate_current_ta_full_resume(binding,True)
        gate.update(preflight=current.ref(preflight),source_backup={});policy['run']=gate
        policy_path.write_text(json.dumps(policy));snapshot.write_bytes(policy_path.read_bytes())
    monkeypatch.setattr(current.o,'physical_all_tf',physical)
    if controlled_signal:
        with pytest.raises(RuntimeError,match='CURRENT_TA_RECOVERY_CONTROLLED_SIGTERM'):current.run(str(path),binding['sha256'])
        result=current.read(current.ref(root/'RESULT.json'))
        assert result['error']=='InterruptedError: CURRENT_TA_RECOVERY_CONTROLLED_SIGTERM'
        assert result['firewall_denied_attempts']==0 and result['firewall_observation_error']is None
    elif firewall_denial:
        with pytest.raises(RuntimeError,match='ZERO_FIREWALL_DENIALS'):current.run(str(path),binding['sha256'])
        assert len(seen)==1 and current.read(current.ref(root/'TERMINAL.json'))['status']=='FAILED_CONSUMED'
        failed=current.read(current.ref(root/'RESULT.json'))
        assert 'ZERO_FIREWALL_DENIALS'in failed['error']and failed['firewall_denied_attempts']==1
    else:
        outcome=current.run(str(path),binding['sha256'])
        assert len(seen)==1 and current.read(outcome['terminal'])['status']=='COMPLETE'
        assert current.read(outcome['result'])['error']is None
        assert current.read(outcome['result'])['firewall_denied_attempts']==0


@pytest.mark.parametrize('argv',[
    ['--v3-m5-technical-only-full-resume-plan-json=x','--v3-m5-technical-only-full-resume-plan-sha256','0'*64],
    ['--v3-m5-technical-only-full-resume-plan-sha256','0'*64,'--v3-m5-technical-only-full-resume-plan-json','x']])
def test_current_ta_cli_exact_order_and_no_equals_rejected_before_guard(monkeypatch,argv):
    monkeypatch.setattr(current.sys,'argv',['module',*argv])
    monkeypatch.setattr(current,'run',lambda *a:pytest.fail('noncanonical CLI reached run'))
    with pytest.raises(ValueError,match='EXACT_CLI'):current.main()


@pytest.mark.parametrize('bad',[None,'hardware_stop','hardware_fatal','outer_exit','wrong_signal','wrong_barrier','wrong_identity','not_delivered'])
def test_current_ta_expected_interruption_requires_root_signal_and_nonhardware_exit(monkeypatch,tmp_path,bad):
    plan={'path':'plan.json','sha256':'1'*64};claim_ref={'path':'claim.json','sha256':'2'*64}
    ready={'path':'ready.json','sha256':'3'*64};claim={'process_identity':{'pid':123,'start_ticks':456,'boot_id':'test'}}
    sent={'schema_version':'gx1_current_ta_recovery_root_sigterm_receipt_v1',
        'status':'ROOT_SIGTERM_SENT_AFTER_DURABLE_C1','signal':15,'plan':plan,'claim':claim_ref,'barrier':ready,
        'process_identity':claim['process_identity'],'delivered':True}
    log=tmp_path/'guard.log';text='event=start\nevent=exit child_status=1 telemetry_samples=2\n'
    if bad=='hardware_stop':text='event=stop reason=temperature\n'+text
    if bad=='hardware_fatal':text='event=fatal reason=telemetry\n'+text
    if bad=='wrong_signal':sent['signal']=9
    if bad=='wrong_barrier':sent['barrier']={'path':'other.json','sha256':'4'*64}
    if bad=='wrong_identity':sent['process_identity']={'pid':999}
    if bad=='not_delivered':sent['delivered']=False
    log.write_text(text);receipt=tmp_path/'signal.json';receipt.write_text(json.dumps(sent))
    acceptance={'root_signal_receipt':current.ref(receipt),'hardware_guard_log':current.ref(log),
        'canonical_outer_exit_code':0 if bad=='outer_exit'else 1}
    if bad:
        with pytest.raises(ValueError,match='TA_RECOVERY_'):
            current.require_controlled_interruption_evidence(acceptance,plan,claim_ref,claim,ready)
    else:
        assert current.require_controlled_interruption_evidence(acceptance,plan,claim_ref,claim,ready)==[
            acceptance['root_signal_receipt'],acceptance['hardware_guard_log']]


@pytest.mark.parametrize('case',['initial','update','pre_eval','completed','final_score','wrong_name_cursor','score_map','wrong_numerical_owner'])
def test_current_ta_future_main_accepts_only_stopped_failed_initial_score_checkpoint(monkeypatch,case):
    bind=lambda path:{'path':str(path),'sha256':'0'*64}
    root=Path('/synthetic/genuine-main');original_ref=bind('/synthetic/main-plan.json')
    cursor={'initial':0,'update':256,'pre_eval':3694}.get(case,256)
    name={'initial':'INITIAL.pt','pre_eval':'PRE_EVAL3694.pt','final_score':'FINAL3694.pt',
        'wrong_name_cursor':'UPDATE000512.pt'}.get(case,'UPDATE000256.pt')
    original={'schema_version':r.SCHEMA,'lane':'main','input_scope':'native_XAU_technical_only',
        'qualification_only':False,'technical_weights_never_MAIN_initializer':False,
        'source_owners':{'numerical.py':'current'},'output_root':str(root),'stage':'native_actual_main','initial_score':{'path':'own-initial.json'}}
    receipt={'logical_cursor':cursor,'checkpoint':bind(root/name),'proof':{'scores':'initial-scores'}}
    if case=='score_map':receipt['proof']['scores']='final-scores'
    if case=='wrong_numerical_owner':original['source_owners']['numerical.py']='changed'
    receipt_ref=bind((root/name).with_suffix('.json'));claim_ref=bind(root/'CLAIM.json')
    result_ref=bind(root/'RESULT.json');terminal_ref=bind(root/'TERMINAL.json')
    identity={'pid':123,'start_ticks':456,'boot_id':'test'}
    result={'status':'FAILED_CONSUMED','error':'InterruptedError: observed stop','plan':original_ref,'claim':claim_ref,'test_data_used':False,
        'bookends':{k:True for k in('HEAD','boots','inputs','plan','policy','sources')}}
    terminal={'plan':original_ref,'claim':claim_ref,'result':result_ref,'status':'COMPLETE'if case=='completed'else'FAILED_CONSUMED',
        'exit_code':0 if case=='completed'else 1,'remaining_invocations':0,'relaunch_allowed':False}
    claim={'plan':original_ref,'process_identity':identity}
    policy_ref=bind('/synthetic/NEXT_RUN_POLICY.json')
    gate={'plan':original_ref,'result':result_ref,'terminal':terminal_ref,'remaining_invocations':0,
        **{k:False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed')},
        'final_backup':{}}
    proof={'receipt':receipt_ref,'before':receipt['proof'],'after':receipt['proof'],'checks':{'all10':True}}
    values={original_ref['path']:original,receipt_ref['path']:receipt,result_ref['path']:result,terminal_ref['path']:terminal,
        claim_ref['path']:claim,policy_ref['path']:{'native_actual_main':gate},
        str(root/(Path(name).stem+'_STATE_PROOF.json')):proof}
    monkeypatch.setattr(current,'read',lambda b:values[b['path']]);monkeypatch.setattr(current,'ref',bind)
    monkeypatch.setattr(current.o,'POLICY',Path(policy_ref['path']))
    monkeypatch.setattr(current,'require_current_ta_checkpoint_metadata',lambda *a:cursor)
    monkeypatch.setattr(current.core,'future_cpu_parent_stopped',lambda observed:None)
    monkeypatch.setattr(current.core,'state_sha',lambda value:'initial-scores')
    monkeypatch.setattr(current.cold,'require_backup',lambda *a:None)
    if case in('initial','update','pre_eval'):
        assert current.require_actual_main_parent(original_ref,receipt_ref,required_source_owners={'numerical.py':'current'})==(original,receipt)
    else:
        with pytest.raises(ValueError,match='TA_RECOVERY_'):
            current.require_actual_main_parent(original_ref,receipt_ref,required_source_owners={'numerical.py':'current'})

# END GX1 CURRENT TA RECOVERY TESTS 20261129 001
