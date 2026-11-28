"""Source-only contracts and scalar fakes: no genuine model, payload or CUDA."""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from gx1.audit import native_future_state_m5_side_mean_full_train_v1 as r


def test_fixed_counts_and_source_contract():
    main=r.operation_limits('main');tail=r.operation_limits('technical_tail')
    assert len(main)==len(tail)==25
    assert [main[k]for k in('model_forwards','backward_calls','observer_records','checkpoint_writes','scoring_forwards')]==[5079,3694,3694,17,1385]
    assert [tail[k]for k in('model_forwards','backward_calls','observer_records','checkpoint_writes','scoring_forwards')]==[2,2,2,1,0]
    for limits in(main,tail):assert all(limits[k]==0 for k in('checkpoint_loads','model_restores','autograd_calls','prior_fits','normalization_fits','CONTROL_VAL_TEST_rows'))
    tree=ast.parse((r.REPO/r.SELF).read_text());names={n.name for n in tree.body if isinstance(n,ast.FunctionDef)}
    assert {'bind_engine','step','checkpoint','score_final','finish'}<=names
    assert not {'main','run','build_plan'}&names
    assert not any(isinstance(n,ast.ImportFrom)and n.module=='argparse'for n in ast.walk(tree))


@pytest.fixture
def admitted(monkeypatch):
    def make(lane='technical_tail'):
        run_id='NATIVE_V3_M5_SIDE_MEAN_FULL_'+('TAIL'if lane=='technical_tail'else'TRAIN')+'_20261128_001';binding={'path':str(r.REPO/'configs/research'/(run_id+'.json')),'sha256':'0'*64}
        plan={'schema_version':r.SCHEMA,'source_design':r.DESIGN,'lane':lane,'run_id':run_id,'stage':run_id.lower(),'output_root':str(Path('/home/andre2/GX1_RUNS')/run_id),'physical_input_identity':{'identity':'full'},'physical_metadata':{'source_snapshot':{'path':'snapshot.json','sha256':'2'*64}}}
        policy={k:False for k in('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave')}
        policy.update(training_enabled=True,native_training_enabled=True)
        if lane=='main':policy.update(native_launch_authorized=True,full_epoch_training_allowed=True)
        policy[plan['stage']]={'status':'ADMITTED_EXACT_V3_M5_SIDE_MEAN_FULL_TRAIN'if lane=='main'else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_FULL_TAIL','plan':binding,'lane':lane,'source_design':r.DESIGN,'remaining_invocations':1,'execution_authorized':True,'training_authorized':True,'optimizer_authorized':True,'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False}
        snapshot=r.E/(run_id+'_ADMITTED_POLICY.json');data={binding['path']:plan,str(r.o.POLICY):policy,str(snapshot):policy};policy_ref={'path':str(r.o.POLICY),'sha256':'1'*64}
        monkeypatch.setattr(r,'read',lambda value:copy.deepcopy(data[value['path']]))
        monkeypatch.setattr(r,'ref',lambda value:{'path':str(value),'sha256':'1'*64})
        return plan,binding,policy,data,policy_ref
    return make


def test_closed_flags_reject_before_any_payload(admitted):
    plan,binding,policy,_,_=admitted()
    for key in('training_enabled','native_training_enabled'):policy[key]=False
    with pytest.raises(ValueError,match='EXACT_MODE_TRAINING_AUTHORITY'):r.bind_engine('technical_tail',plan,binding,{})


@pytest.mark.parametrize('change',[lambda p,g:g.update(remaining_invocations=True),lambda p,g:g.update(optimizer_authorized=False),lambda p,g:g.update(relaunch_allowed=True),lambda p,g:p.update(output_root='/tmp/arbitrary'),lambda p,g:p.update(lane='main')])
def test_typed_gate_and_bound_root_reject(admitted,change):
    plan,binding,policy,_,_=admitted();change(plan,policy[plan['stage']])
    with pytest.raises(ValueError,match='M5_FULL_'):r.require_admission('technical_tail',plan,binding)


def test_main_clearance_is_exact_identity_and_not_waiver(admitted):
    plan,binding,policy,data,_=admitted('main');gate=policy[plan['stage']]
    with pytest.raises(ValueError,match='DATA_CLEARANCE_REF'):r.require_admission('main',plan,binding)
    clearance={'path':'clearance.json','sha256':'3'*64};gate['known_by_use_data_clearance']=plan['known_by_use_data_clearance']=clearance
    proof={'status':'PASS','known_by_use_qualified':True,'data_scope_waiver_granted':False,'physical_input_identity':plan['physical_input_identity'],'source_snapshot':plan['physical_metadata']['source_snapshot']};data['clearance.json']=proof
    assert r.require_admission('main',plan,binding)['sha256']=='1'*64
    for key,value in [('known_by_use_qualified',False),('data_scope_waiver_granted',True),('physical_input_identity',{'identity':'other'})]:
        original=proof[key];proof[key]=value
        with pytest.raises(ValueError,match='NOT_WAIVER'):r.require_admission('main',plan,binding)
        proof[key]=original


@pytest.fixture
def scalar_flow(monkeypatch,tmp_path):
    digest=lambda value:hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    rng=[0];model=SimpleNamespace(weight=0,np_buffer=0,mode=True,grad_none=True,research_objective={'current':'model','contract_sha256':'fca8f06b6388f0e03d150f95957fd9f91df13ae5a08bc92e839c2d91254ed7f1'},training_objective='M5_side_mean')
    model.state_dict=lambda:{'weight':model.weight,'identity':'current'}
    optimizer=SimpleNamespace(state={});observer=SimpleNamespace(reports=[],_pending=None)
    def outside(_):return {'named_modes':{str(i):model.mode for i in range(625)},'buffers_sha256':digest(model.np_buffer),'nonpersistent_buffer_names':[str(i)for i in range(60)],'nonpersistent_buffers_sha256':digest(model.np_buffer),'parameter_names_sha256':'names','grad_none':model.grad_none}
    monkeypatch.setattr(r,'outside_state',outside);monkeypatch.setattr(r.core,'state_sha',digest);monkeypatch.setattr(r.core,'training_rng',lambda:{'rng':rng[0]})
    monkeypatch.setattr(r.train,'checkpoint_proof',lambda checkpoint:copy.deepcopy(checkpoint))
    initial={'model_state_sha256':digest(model.state_dict()),'rng_sha256':digest({'rng':0})}
    schedule={'contract_sha256':'full','batch_source_rows_sha256':['source']*3694,'batch_issue_ns_sha256':['issue']*3694}
    plan={'model_contract':model.research_objective,'limits':r.operation_limits('technical_tail')};state={'lane':'technical_tail','plan':plan,'binding':{'path':'bound.json','sha256':'0'*64},'root':tmp_path,'canonical_schedule':schedule,'full_batch_indices':[0,3693],'initial_reference':initial,'saved_initial_outside':outside(model),'scores':{'INITIAL':{'path':'full_INITIAL.json','sha256':'1'*64}},'steps':[],'boundaries':[],'checkpoint_receipts':[],'checkpoint_proofs':[],'eval_checks':[],'fresh':None,'observer':None,'actual_full_clock_validated':True,'report':None}
    from gx1.audit import native_future_state_step_observer_v1 as observer_owner
    monkeypatch.setattr(observer_owner,'NativeFutureStateStepObserver',lambda:observer)
    store={}
    design={'bounded_tail_mechanics':{'tail_support':{'A_b':50,'M5_side_denominator':11,'activity':[21,19,10,0,0],'side':[11,9,10,0,0]}}}
    def publish(root,name,value):
        key=str(Path(root)/name);assert key not in store;store[key]=copy.deepcopy(value);return {'path':key,'sha256':digest(value)}
    monkeypatch.setattr(r.o,'development_publish',publish);monkeypatch.setattr(r,'read',lambda value:copy.deepcopy(design if value==r.DESIGN else store[value['path']]))
    def make(cursor):return {'model_state':digest(model.state_dict()),'optimizer':digest(optimizer.state),'rng_state':digest({'rng':rng[0]}),'steps':digest(state['steps']),'scores':digest(state['scores']),'trajectory':'trajectory','position':cursor,'training':model.mode,'input_binding':'input','normalization':'norm'}
    state['make_checkpoint']=make
    def cp(root,name,value,counts,binding):
        for key in('checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes'):counts[key]+=1
        return publish(root,Path(name).with_suffix('.json').name,{'checkpoint':{'path':str(Path(root)/name),'sha256':'2'*64},'proof':value})
    monkeypatch.setattr(r.o,'development_checkpoint',cp)
    def native_step(model,optimizer,packet,plan,counts,index,observer):
        model.weight+=1;optimizer.state={'step':index+1};rng[0]+=1;observer.reports.append({'logical_index':index,'rows':len(packet['truth']['issue_ns']),'A_b':50,'per_tf':{'M5':{'side_bias_gradient_denominator':11}},'before_optimizer_step':{tf:{'AdamW':{'status':'OBSERVED','step':index}}for tf in('M5','M15','H1','H4','D1')},'after_optimizer_step':{tf:{'AdamW':{'status':'OBSERVED','step':index+1}}for tf in('M5','M15','H1','H4','D1')}})
        for key in('model_forwards','backbone_forwards','readout_forwards','backward_calls','optimizer_steps'):counts[key]+=1
        return {'logical_index':index,'rows':len(packet['truth']['issue_ns']),'support':{'activity':[21,19,10,0,0],'side':[11,9,10,0,0]},'backbone_data_gradient_l2':float(index)}
    monkeypatch.setattr(r.core,'future_cuda_step',native_step)
    counts=dict.fromkeys(r.LIMIT_KEYS,0)
    for key in('feature_cache_payload_loads','target_archive_loads','model_constructions','optimizer_constructions'):counts[key]=1
    counts['truth_fields_decoded']=14
    return SimpleNamespace(model=model,optimizer=optimizer,observer=observer,rng=rng,state=state,counts=counts,plan=plan,make=make,store=store,publish=publish,native_step=native_step,cp=cp)


def run_tail(flow):
    for logical,index in enumerate([0,3693]):
        packet={'truth':{'issue_ns':[0]*(96 if index==0 else 22)}}
        record=r.step(model=flow.model,optimizer=flow.optimizer,packet=packet,plan=flow.plan,counts=flow.counts,logical_index=logical,full_batch_index=index,state=flow.state);flow.state['steps'].append(record)
    return r.checkpoint(model=flow.model,optimizer=flow.optimizer,make_checkpoint=flow.make,cursor=2,name='POST_TAIL002.pt',root=flow.state['root'],counts=flow.counts,binding=flow.state['binding'],state=flow.state)


def test_tail_reuses_native_step_and_durable_full10(scalar_flow):
    f=scalar_flow;receipt=run_tail(f);assert f.counts==f.plan['limits'];assert [b['rows']for b in f.state['boundaries']]==[96,22];assert [x['full_clock_binding']['full_batch_index']for x in f.state['steps']]==[0,3693]
    reference=f.make(2);state_ref=r.finish(model=f.model,optimizer=f.optimizer,counts=f.counts,completed=True,error=None,state=f.state)
    state=f.store[state_ref['path']];assert state['status']=='PASS';assert state['full_final_state_proof']==reference==f.store[receipt['path']]['proof'];assert state['model_optimizer_modes_RNG_reloaded_as_cleanup']is False


def test_no_step_before_full_clock_or_on_wrong_tail(scalar_flow):
    f=scalar_flow;f.state['actual_full_clock_validated']=False
    with pytest.raises(ValueError,match='VALIDATE_ALL_BEFORE'):r.step(model=f.model,optimizer=f.optimizer,packet={},plan=f.plan,counts=f.counts,logical_index=0,full_batch_index=0,state=f.state)
    f.state['actual_full_clock_validated']=True
    with pytest.raises(ValueError,match='ACTUAL_TAIL_ROWS'):r.step(model=f.model,optimizer=f.optimizer,packet={'truth':{'issue_ns':[0]*96}},plan=f.plan,counts=f.counts,logical_index=0,full_batch_index=3693,state={**f.state,'full_batch_indices':[3693]})
    assert not f.observer.reports


@pytest.mark.parametrize('mutation',['model','optimizer','RNG','NP','mode','grad'])
def test_checkpoint_IO_mutation_rejected_eagerly(scalar_flow,monkeypatch,mutation):
    f=scalar_flow
    for logical,index in enumerate([0,3693]):f.state['steps'].append(r.step(model=f.model,optimizer=f.optimizer,packet={'truth':{'issue_ns':[0]*(96 if logical==0 else 22)}},plan=f.plan,counts=f.counts,logical_index=logical,full_batch_index=index,state=f.state))
    def corrupt(*args):
        receipt=f.cp(*args)
        if mutation=='model':f.model.weight+=1
        elif mutation=='optimizer':f.optimizer.state['step']+=1
        elif mutation=='RNG':f.rng[0]+=1
        elif mutation=='NP':f.model.np_buffer+=1
        elif mutation=='mode':f.model.mode=False
        else:f.model.grad_none=False
        return receipt
    monkeypatch.setattr(r.o,'development_checkpoint',corrupt)
    with pytest.raises(ValueError,match='CHECKPOINT_IO_MUTATION'):r.checkpoint(model=f.model,optimizer=f.optimizer,make_checkpoint=f.make,cursor=2,name='POST_TAIL002.pt',root=f.state['root'],counts=f.counts,binding=f.state['binding'],state=f.state)
    proof=f.store[str(f.state['root']/'POST_TAIL002_STATE_PROOF.json')];assert not all(proof['checks'].values())
    error=RuntimeError('original IO mutation');state_ref=r.finish(model=f.model,optimizer=f.optimizer,counts=f.counts,completed=False,error=error,state=f.state);assert f.store[state_ref['path']]['error']=='RuntimeError:original IO mutation';assert f.store[state_ref['path']]['status']=='FAILED_CONSUMED'


def test_partial_failure_keeps_observations_without_reset(scalar_flow):
    f=scalar_flow;f.state['steps'].append(r.step(model=f.model,optimizer=f.optimizer,packet={'truth':{'issue_ns':[0]*96}},plan=f.plan,counts=f.counts,logical_index=0,full_batch_index=0,state=f.state));before=f.make(1);f.model.grad_none=False
    state_ref=r.finish(model=f.model,optimizer=f.optimizer,counts=f.counts,completed=False,error=RuntimeError('stopped'),state=f.state);value=f.store[state_ref['path']]
    assert value['status']=='FAILED_CONSUMED'and value['counts']['optimizer_steps']==1
    assert value['full_final_state_proof']==before and f.model.grad_none is False and len(f.observer.reports)==1


def full_score_flow(f,monkeypatch,mutation=None):
    state=f.state;state['lane']='main';state['full_batch_indices']=list(range(3694));state['steps']=[{}]*3694;state['boundaries']=[{}]*3694;state['observer']=f.observer;f.observer.reports=[{}]*3694;state['fresh']=r.outside_state(f.model);state['checkpoint_receipts']=[f.publish(state['root'],'PRE_EVAL3694.json',{'checkpoint':{'path':str(state['root']/'PRE_EVAL3694.pt'),'sha256':'3'*64}})]
    f.plan['limits']=r.operation_limits('main');f.plan['whole_review_spec']=f.publish(state['root'],'spec.json',{'references':{'frozen':'prior'}})
    for key in('model_forwards','backbone_forwards','readout_forwards','backward_calls','optimizer_steps','observer_records'):f.counts[key]=3694
    for key in('checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes'):f.counts[key]=16
    monkeypatch.setattr(r.train,'release_phase_allocator_cache',lambda *a,**k:{'released':True})
    def checks(model,expected,persistent,check_model):
        if f.rng[0]!=0:raise ValueError('hidden EVAL RNG draw')
        return {'precleanup':True}
    monkeypatch.setattr(r.cold.initial_owner,'forward_state_checks',checks)
    def scorer(model,context,*,batch_rows,device,progress_callback):
        batches=[]
        for cursor in range(1,1386):
            for key in('model_forwards','backbone_forwards','readout_forwards'):f.counts[key]+=1
            if mutation=='RNG'and cursor==1:f.rng[0]+=1
            progress_callback({'batch_cursor':cursor,'batch_count':1385,'rows_total':354550})
            batches.append({'rows':246 if cursor==1385 else 256})
        if mutation=='optimizer':f.optimizer.state['unexpected']=1
        return {'rows':354550,'batch_count':1385,'batches':batches,'score_scope':'qualified_numeric_owner'},{}
    monkeypatch.setattr(r.o.adapter,'score_final',scorer)
    from gx1.audit import native_all_tf_provider_hlc_review_v3 as review
    monkeypatch.setattr(review,'review_outputs',lambda **kwargs:{'candidate_TRAIN_comparison_verdict':'UNKNOWN'})
    def logits(root,label,issues,outputs,counts):
        counts['logit_archive_writes']+=1;counts['logit_archive_readbacks']+=1
        return {'path':str(root/(label+'_LOGITS.npz')),'sha256':'4'*64}
    monkeypatch.setattr(r.o,'development_logits',logits)
    return {'truth':{'issue_ns':[]}}


@pytest.mark.parametrize('mutation',['RNG','optimizer'])
def test_final_score_checks_pre_map_and_before_cleanup(scalar_flow,monkeypatch,mutation):
    f=scalar_flow;context=full_score_flow(f,monkeypatch,mutation)
    with pytest.raises(ValueError):r.score_final(model=f.model,optimizer=f.optimizer,context=context,plan=f.plan,root=f.state['root'],counts=f.counts,make_checkpoint=f.make,cursor=3694,state=f.state)
    assert set(f.state['scores'])=={'INITIAL'}
    assert not any(p.endswith('FINAL3694_SCORE.json')for p in f.store)
    if mutation=='RNG':assert f.state['eval_checks']==[{'precleanup_pass':False}]and f.rng[0]==1
    else:
        proof=f.state['eval_invariants'];assert len(proof['forward_checks'])==1385 and f.counts['scoring_forwards']==1385
        assert {key for key in proof['before']if proof['before'][key]!=proof['after'][key]}=={'optimizer'}


def test_full_score_positive_publication_keeps_initial_map(scalar_flow,monkeypatch):
    f=scalar_flow;context=full_score_flow(f,monkeypatch)
    report=r.score_final(model=f.model,optimizer=f.optimizer,context=context,plan=f.plan,root=f.state['root'],counts=f.counts,make_checkpoint=f.make,cursor=3694,state=f.state)
    assert f.counts==f.plan['limits']and report['TRAIN_side_fit_status']=='UNKNOWN'
    assert set(f.state['scores'])=={'INITIAL','FINAL3694'}
    assert f.store[report['final_score']['path']]['actual_phase']=='FINAL3694'
    assert f.store[report['final_checkpoint_receipt']['path']]['proof']['scores']==f.make(3694)['scores']
    assert f.state['eval_invariants']['before']==f.state['eval_invariants']['after']


@pytest.mark.parametrize('mutation',['support','backbone','AdamW'])
def test_technical_tail_rejects_unqualified_mechanics(scalar_flow,monkeypatch,mutation):
    f=scalar_flow
    def native(*args,**kwargs):
        record=f.native_step(*args,**kwargs)
        if kwargs['observer'].reports[-1]['logical_index']==1:
            if mutation=='support':record['support']['side'][4]=1
            elif mutation=='backbone':record['backbone_data_gradient_l2']=0.
            else:kwargs['observer'].reports[-1]['after_optimizer_step']['D1']['AdamW']['status']='EMPTY_UNINITIALIZED'
        return record
    monkeypatch.setattr(r.core,'future_cuda_step',native)
    with pytest.raises(ValueError,match='ACTUAL_B22_LEARNED_TAIL_MECHANICS'):run_tail(f)
    assert not f.state['checkpoint_receipts']and not all(f.state['tail_mechanics_checks'].values())


@pytest.mark.parametrize('changed',['observed_utc','gpu','library_versions','source_commit','wsl_boot_id','physical_windows_boot_id'])
def test_bind_runtime_observation_vs_identity_before_clock(monkeypatch,changed):
    """Exercise the real binder and runtime validator, without reaching context IO."""
    import datetime
    design=r.read(r.DESIGN);parent=r.read(design['basis']['full_INITIAL_plan'])
    planned=copy.deepcopy(parent['physical_metadata']['runtime']);r.core.future_cuda_require_runtime(planned)
    live=copy.deepcopy(planned)
    if changed=='observed_utc':live[changed]=(datetime.datetime.fromisoformat(planned[changed])+datetime.timedelta(seconds=1)).isoformat()
    elif changed=='gpu':live[changed]['name']+=' changed'
    elif changed=='library_versions':live[changed]['torch']+=' changed'
    elif changed=='source_commit':live[changed]='0'*40 if planned[changed]!='0'*40 else '1'*40
    elif changed=='wsl_boot_id':live[changed]+='-changed'
    else:live[changed]+=1
    r.core.future_cuda_require_runtime(live)
    physical=copy.deepcopy(parent['physical_metadata']);physical['runtime']=copy.deepcopy(planned)
    plan={'training_objective':'M5_side_mean','backbone_gradient_policy':None,'model_contract':parent['model_contract'],'physical_input_identity':parent['physical_input_identity'],'physical_metadata':physical,'recipe':copy.deepcopy(parent['training_recipe']),'metadata':{'runtime':copy.deepcopy(planned),'target_contract':physical['target_contract']}}
    binding={'path':'unit-runtime-plan.json','sha256':'0'*64};clock_reads=[];real_read=r.read
    class ClockReadReached(Exception):pass
    def read_until_clock(reference):
        if reference==design['basis']['full_clock_seal']:
            clock_reads.append(reference);raise ClockReadReached()
        return real_read(reference)
    monkeypatch.setattr(r,'require_admission',lambda scope,plan,binding:{'path':'unit-policy.json','sha256':'1'*64})
    monkeypatch.setattr(r,'read',read_until_clock)
    if changed=='observed_utc':
        with pytest.raises(ClockReadReached):r.bind_engine('technical_tail',plan,binding,live)
        assert clock_reads==[design['basis']['full_clock_seal']]
    else:
        with pytest.raises(ValueError,match='FUTURE_CUDA_CURRENT_RUNTIME_PROOF'):r.bind_engine('technical_tail',plan,binding,live)
        assert clock_reads==[]
    assert plan['physical_metadata']['runtime']==plan['metadata']['runtime']==planned
