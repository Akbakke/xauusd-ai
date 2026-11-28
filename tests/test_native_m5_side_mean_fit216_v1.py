"""Sealed one-pass wiring and CPU fake flow; no real NN, payload or CUDA."""
import copy,io,json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gx1.audit import native_future_state_m5_side_mean_fit216_v1 as r


def _schedule():
    sizes=[96]*216;sizes[111]=87;left=0;takes=[]
    for n in sizes:takes.append(list(range(left,left+n)));left+=n
    assert left==20727
    return r.train.seal({'rows':20727,'batch_rows':96,'passes':1,'logical_batches':216,
        'optimizer_updates':216,'drop_last':False,'batches_per_pass':216,
        'cohort_takes':takes,'logical_step_rows':sizes,'update_flags':[True]*216})


def _design(schedule):
    return {'schedule':{**{k:schedule[k]for k in('contract_sha256','rows','batch_rows','passes','logical_batches','optimizer_updates','drop_last')},
        'short_batch_indices':[111],'short_batch_rows':87,'final_batch_rows':96}}


def test_schedule_keeps_short_take_at111_and_finishes_with96_without_rebuild():
    schedule=_schedule();before=copy.deepcopy(schedule)
    assert r.validate_schedule(schedule,_design(schedule))==before
    assert schedule==before and schedule['logical_step_rows'][111]==87 and schedule['logical_step_rows'][-1]==96
    assert r.train.position(schedule,216)=={'logical_cursor':216,'completed_passes':1,'next_batch_in_pass':0,'optimizer_updates':216,'skipped_batches':0}


@pytest.mark.parametrize('defect',['short_at_tail','duplicate','reorder','skipped','unsealed'])
def test_schedule_rejects_reordered_short_take_population_or_support(defect):
    schedule=_schedule();design=_design(schedule);body={k:v for k,v in schedule.items()if k!='contract_sha256'}
    if defect=='short_at_tail':
        for key in('cohort_takes','logical_step_rows'):body[key][111],body[key][-1]=body[key][-1],body[key][111]
    elif defect=='duplicate':body['cohort_takes'][5][0]=0
    elif defect=='reorder':body['cohort_takes'][3].reverse()
    elif defect=='skipped':body['update_flags'][8]=False
    else:schedule['logical_step_rows'][0]=95
    if defect!='unsealed':schedule=r.train.seal(body);design['schedule']['contract_sha256']=schedule['contract_sha256']
    with pytest.raises(ValueError,match='SCHEDULE_SEAL|SHORT_TAKE_ORDER|ONE_PASS_BIJECTION'):r.validate_schedule(schedule,design)


def test_published_25_counters_lock297_forwards216_updates_and_one_final_checkpoint():
    n=r.operation_limits();assert len(n)==25
    assert n['model_forwards']==n['backbone_forwards']==n['readout_forwards']==297
    assert n['optimizer_steps']==n['backward_calls']==n['observer_records']==216 and n['scoring_forwards']==81
    assert n['checkpoint_writes']==n['checkpoint_prepublication_loads']==n['checkpoint_readbacks']==n['checkpoint_receipt_writes']==1
    assert n['logit_archive_writes']==n['logit_archive_readbacks']==1
    assert n['checkpoint_loads']==n['model_restores']==n['autograd_calls']==n['prior_fits']==n['normalization_fits']==0


@pytest.mark.parametrize('admitted',[False,True])
def test_exact_gate_and_two_flag_training_authority(admitted):
    binding={'path':'/fit.json','sha256':'a'*64};g=r.gate(binding,admitted)
    assert r.require_gate(g,binding,admitted)==g
    assert g['training_authorized']is g['optimizer_authorized']is g['execution_authorized']is admitted
    assert g['remaining_invocations']==int(admitted)
    with pytest.raises(ValueError):r.require_gate({**g,'remaining_invocations':True},binding,admitted)
    p={k:admitted if k in('training_enabled','native_training_enabled')else False for k in r.o.DEV_FLAGS};r.validate_flags(p,admitted)
    for key in r.o.DEV_FLAGS:
        with pytest.raises(ValueError):r.validate_flags({**p,key:not p[key]},admitted)


def test_decoder_allows_own_prepublication_and_rejects_initial_or_technical_checkpoints(tmp_path):
    plan={'inputs':{'feature_archive':{'path':str(tmp_path/'features.npz')},'target_arrays':{'path':str(tmp_path/'targets.npz')},'INITIAL_pt':{'path':str(tmp_path/'INITIAL.pt')},'technical_C1':{'path':str(tmp_path/'C1.pt')}}};root=tmp_path/'fit';allowed=r.payload_allowlist(plan,root)
    assert allowed=={str(tmp_path/'features.npz'),str(tmp_path/'targets.npz'),str(root/'FINAL216.pt'),str(root/'FINAL216'/'PASS1_LOGITS.npz')}
    for old in('INITIAL.pt','C1.pt'):
        r.o.development_io_audit(r.hash_allowlist(plan,root),'open',(str(tmp_path/old),'r',0))
        with pytest.raises(ValueError):r.cold.checked_checkpoint_load(lambda *a,**kw:None,{str(root/'FINAL216.pt')},tmp_path/old,weights_only=True)
    assert r.checked_numpy_load(lambda *a,**kw:'owned memory',allowed,io.BytesIO(),allow_pickle=False)=='owned memory'
    with pytest.raises(ValueError):r.checked_numpy_load(lambda *a,**kw:None,allowed,io.BytesIO(),allow_pickle=True)
    with pytest.raises(ValueError):r.checked_numpy_load(lambda *a,**kw:None,allowed,tmp_path/'old_logits.npz',allow_pickle=False)


def test_existing_logit_publisher_prepublication_and_readback_work_under_exact_npz_guard(monkeypatch,tmp_path):
    original=np.load;path=tmp_path/'PASS1_LOGITS.npz';monkeypatch.setattr(np,'load',lambda file,*a,**kw:r.checked_numpy_load(original,{str(path)},file,*a,**kw));counts={'logit_archive_writes':0,'logit_archive_readbacks':0};outputs={k:np.arange(15,dtype=np.float32).reshape(3,5)for k in('activity_logits','side_logits')}
    binding=r.o.development_logits(tmp_path,'PASS1',np.arange(3,dtype=np.int64),outputs,counts)
    assert binding['path']==str(path)and counts=={'logit_archive_writes':1,'logit_archive_readbacks':1}


def _review(value):
    def panel():return {'count':2,'unique_target_starts':2,'true_positive_count':1,'true_negative_count':1,
        'model':{'NLL':value,'brier':value/2,'mean_positive_probability':.5,'mean_probability_minus_truth_pp':0.},
        'equal_target_weight':{'model':{'NLL':value,'brier':value/2,'mean_positive_probability':.5}},
        'rank_and_variation':{'AUC':.5}}
    return {'truth_sha256':'a'*64,'support':{},'selection_ref':{'path':'/selection.json','sha256':'b'*64},
        'COHORT_score_prior_sha256':'c'*64,'factory_prior_sha256':'d'*64,
        'all_TF':{tf:{t:panel()for t in('activity','side')}for tf in r.train.TF},
        'by_UTC_target_year':{tf:{str(y):{t:panel()for t in('activity','side')}for y in range(2021,2026)}for tf in r.train.TF},
        'candidate_TRAIN_comparison_verdict':'NOT_CANDIDATE_FIXED_PASS2','candidate_phase':'PASS2',
        'fixed_phase_comparison_verdict':'FAIL'}


def test_comparison_uses_real_pass1_fixed_verdict_and_preserves_unknowns_all_TF_years():
    initial={'review':_review(.8)};old={'review':_review(.6)};current={'review':_review(.7)}
    current['review']['all_TF']['M5']['side']['equal_target_weight']=None
    value=r.compare_scores(initial,old,current)
    assert value['actual_phase']=='FINAL216'and value['numeric_owner_phase']=='PASS1'
    assert value['all5_TRAIN_verdict']=='FAIL'and value['numeric_owner_candidate_verdict']=='NOT_CANDIDATE_FIXED_PASS2'
    assert value['M5_primary_improvement_witnesses']['INITIAL']['row']=={'NLL':True,'brier':True}
    assert value['M5_primary_improvement_witnesses']['ORIGINAL_PASS1']['row']=={'NLL':False,'brier':False}
    assert value['M5_primary_improvement_witnesses']['INITIAL']['equal_target']=={'NLL':None,'brier':None}
    assert set(value['versus_original_same_budget_PASS1']['by_UTC_target_year'])==set(r.train.TF)


def _fake_flow(monkeypatch,tmp_path,defect=None):
    schedule=_schedule();design=_design(schedule);design['limits']=r.operation_limits();rng={'nonce':0};registry={};saved=[];scored=[]
    class Handle:
        def __init__(self,remove):self.remove=remove
    class HookNode:
        def __init__(self):self.pre_hooks=[];self.post_hooks=[]
        def register_forward_pre_hook(self,hook):
            self.pre_hooks.append(hook);return Handle(lambda:self.pre_hooks.remove(hook))
        def register_forward_hook(self,hook):
            self.post_hooks.append(hook);return Handle(lambda:self.post_hooks.remove(hook))
        def emit(self):
            for hook in list(self.pre_hooks):hook(self,())
            for hook in list(self.post_hooks):hook(self,(),{})
    class Model(HookNode):
        def __init__(self):
            super().__init__();self.weight=torch.ones(1);self.training=True;self.research_objective={'candidate':True}
            self.backbone=HookNode();self.readout=HookNode()
        def state_dict(self):return {'weight':self.weight}
        def parameters(self):return iter([self.weight])
        def named_parameters(self):return iter([('weight',self.weight)])
        def named_buffers(self):return iter([])
        def named_modules(self):return iter((str(i),SimpleNamespace(training=self.training))for i in range(625))
        def train(self,training=True):self.training=training;return self
        def eval(self):return self.train(False)
        def emit(self):
            for hook in list(self.pre_hooks):hook(self,())
            self.backbone.emit();self.readout.emit()
            for hook in list(self.post_hooks):hook(self,(),{})
    model=Model()
    class Optimizer:
        def __init__(self):self.state={}
        def state_dict(self):return {'state':self.state,'param_groups':[]}
    optimizer=Optimizer()
    outside={'named_modes':{str(i):True for i in range(625)},'buffers_sha256':r.core.state_sha({}),
        'nonpersistent_buffer_names':['np'+str(i)for i in range(60)],'nonpersistent_buffers_sha256':r.core.state_sha({}),
        'parameter_names_sha256':r.core.state_sha(['weight']),'grad_none':True}
    def state(m):return {**outside,'named_modes':{str(i):m.training for i in range(625)}}
    initial_ref={'path':'/initial_score.json','sha256':'a'*64};old_ref={'path':'/old_PASS1.json','sha256':'b'*64};original_ref={'path':'/original.json','sha256':'c'*64};accepted_ref={'path':'/accepted.json','sha256':'d'*64};initial_state_ref={'path':'/initial_state.json','sha256':'e'*64}
    initial={'model_state_sha256':r.core.state_sha(model.state_dict()),'rng_sha256':r.core.state_sha(rng)}
    trajectory={'schedule':schedule};plan={'initial_plan':accepted_ref,'initial_score':initial_ref,'matched_original_PASS1':old_ref,
        'metadata':{'target_contract':{'target':True},'trajectory':trajectory},'physical_metadata':{'input_binding':{'input':True},'architecture':{}},
        'model_contract':model.research_objective,'schedule':schedule,'recipe':{'optimizer':{},'seed':1},'initial_reference':initial,
        'inputs':{r.PREFIX+'initial_state_invariants':initial_state_ref},'limits':r.operation_limits(),
        'execution':{'cuda_peak_reserved_bytes_max':100}}
    context={'truth_sha256':'truth','input_binding':{'input':True},'target_contract':{'target':True},
        'normalization':{'synthetic_normalization':True},'prior':{'synthetic_frozen_prior':True}}
    static={accepted_ref['path']:{'metadata':{'original_plan':original_ref}},original_ref['path']:{'metadata':{'original':{'legacy_data_context_only':True}}},
        initial_ref['path']:{'truth_sha256':'truth','review':_review(.8)},old_ref['path']:{'review':_review(.6)},initial_state_ref['path']:{'before':outside},r.DESIGN['path']:design}
    def read(binding):return registry.get(binding['path'],static.get(binding['path']))
    def publish(root,name,value):
        if name=='STATE_INVARIANTS.json':assert all(not node.pre_hooks and not node.post_hooks for node in(model,model.backbone,model.readout))
        binding={'path':str(root/name),'sha256':'f'*64};registry[binding['path']]=copy.deepcopy(value);return binding
    def step(model,opt,packet,p,counts,index,observer):
        assert p is plan and len(packet['take'])==schedule['logical_step_rows'][index]
        model.train();model.emit()
        for key in('backward_calls','optimizer_steps'):counts[key]+=1
        model.weight.add_(.01);opt.state={'updates':index+1};rng['nonce']+=1;observer.reports.append({'logical_index':index})
        return {'logical_step':index+1,'loss':.5}
    def score(model,context,p,namespace,label,counts):
        scored.append((str(namespace),label));assert label=='PASS1';before=rng['nonce']
        try:
            for index in range(81):
                model.eval()
                if defect=='hidden_rng'and index==3:rng['nonce']+=1
                with torch.no_grad():
                    model.emit()
        finally:model.train();rng['nonce']=before
        counts['logit_archive_writes']+=1;counts['logit_archive_readbacks']+=1
        if defect=='optimizer':optimizer.state={'mutated':True}
        return publish(namespace,'PASS1_SCORE.json',{'review':_review(.7),'logits':{'path':str(namespace/'PASS1_LOGITS.npz'),'sha256':'f'*64}})
    def checkpoint(root,name,cp,counts,binding):
        saved.append((name,copy.deepcopy(cp)));assert name=='FINAL216.pt'and cp['position']['logical_cursor']==216
        assert not model.post_hooks and all(len(node.pre_hooks)==1 for node in(model,model.backbone,model.readout))
        for key in('checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes'):counts[key]+=1
        return {'path':str(root/'FINAL216.json'),'sha256':'f'*64}
    observer_type=lambda:SimpleNamespace(reports=[],_pending=None)
    monkeypatch.setattr(r,'read',read);monkeypatch.setattr(r.o,'development_publish',publish);monkeypatch.setattr(r.o,'development_nn_context',lambda original:context)
    monkeypatch.setattr(r.o,'issue_mix_actual_stream',lambda context,proxy:{'contract_sha256':'stream'})
    monkeypatch.setattr(r.o,'issue_mix_step_binding',lambda schedule,stream,index:{'index':index,'rows':schedule['logical_step_rows'][index]})
    monkeypatch.setattr(r.o.adapter,'packet',lambda context,take:{'take':take});monkeypatch.setattr(r.core,'future_cuda_seed_and_runtime',lambda p:None)
    monkeypatch.setattr(r.core,'training_rng',lambda:dict(rng));monkeypatch.setattr(r.core,'future_cuda_step',step)
    monkeypatch.setattr(r,'outside_state',state);monkeypatch.setattr(r.o,'development_score',score);monkeypatch.setattr(r.o,'development_checkpoint',checkpoint)
    monkeypatch.setattr(r.train,'release_phase_allocator_cache',lambda *a,**kw:None)
    from gx1.contracts import market_state_ta_integrated_model_v1 as model_owner
    from gx1.audit import native_future_state_step_observer_v1 as observer_owner
    monkeypatch.setattr(model_owner,'build_native_future_state_model',lambda **kw:model)
    monkeypatch.setattr(observer_owner,'NativeFutureStateStepObserver',observer_type)
    monkeypatch.setattr(torch.optim,'AdamW',lambda *a,**kw:optimizer)
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda:0)
    return plan,registry,saved,scored


def test_fake_flow_has_exact216_takes81_eval_one_checkpoint_and_prescore_map(monkeypatch,tmp_path):
    plan,registry,saved,scored=_fake_flow(monkeypatch,tmp_path);binding={'path':'/fit.json','sha256':'a'*64};report=r.physical(plan,binding,tmp_path,{})
    assert report['counts']==r.operation_limits()and report['ending_cursor']==216
    assert [x[0]for x in saved]==['FINAL216.pt']and scored==[(str(tmp_path/'FINAL216'),'PASS1')]
    cp=saved[0][1];assert len(cp['steps'])==216 and set(cp['scores'])=={'INITIAL','FINAL216'}
    assert cp['steps'][111]['issue_mix_binding']['rows']==87 and cp['steps'][-1]['issue_mix_binding']['rows']==96
    state=registry[report['state_invariants']['path']];assert state['status']=='PASS'
    assert set(state['eval_invariants']['scores_map_before_FINAL216'])=={'INITIAL'}
    assert state['eval_invariants']['before']==state['eval_invariants']['after']
    assert len(state['eval_invariants']['forward_checks'])==81


@pytest.mark.parametrize('defect',['hidden_rng','optimizer'])
def test_fake_flow_rejects_eval_mutation_before_final_checkpoint_even_after_rng_cleanup(monkeypatch,tmp_path,defect):
    plan,registry,saved,_=_fake_flow(monkeypatch,tmp_path,defect)
    with pytest.raises(ValueError):r.physical(plan,{'path':'/fit.json','sha256':'a'*64},tmp_path,{})
    assert saved==[]and registry[str(tmp_path/'STATE_INVARIANTS.json')]['status']=='FAILED_CONSUMED'


def test_canonical_main_preflight_uses_new_flag_and_no_lane(monkeypatch,capsys,tmp_path):
    binding={'path':str(r.PLAN),'sha256':'a'*64};calls=[]
    monkeypatch.setattr(r.sys,'argv',['fit','--v3-m5-side-mean-fit216-plan-sha256','a'*64,'--preflight'])
    monkeypatch.setattr(r.guard,'require_native_v3_m5_side_mean_fit216_execution',lambda **kw:calls.append(kw))
    monkeypatch.setattr(r,'inspect',lambda sha,admitted:({'physical_input_identity':{}},binding,{},{}))
    monkeypatch.setattr(r,'ROOT',tmp_path/'absent');monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    r.main();value=json.loads(capsys.readouterr().out)
    assert calls==[{'plan_sha256':'a'*64}]and value['status']==r.STATUS_PREFLIGHT
    assert value['models']==value['optimizers']==value['payloads_decoded']==0
    assert value['CUDA_initialized']is value['CLAIM_created']is False
