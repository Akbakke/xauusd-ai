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
