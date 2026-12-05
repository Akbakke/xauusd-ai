"""Runtime scheduling/IO-bookend fixtures; no native factory or optimizer fit."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_low_adverse_runtime_v1 as runtime


RECIPE = {'seed':20260911,'train_batch_rows':96,'eval_batch_rows':256,'passes':2,
    'checkpoint_every_optimizer_updates':256,'gradient_clip_norm':1.,'optimizer':{'lr':.0001}}


def target(n):
    issue = np.arange(n,dtype=np.int64)*300_000_000_000
    return {'issue_ns':issue,'source_rows':np.arange(n,dtype=np.int64),
        'target_atr':np.ones((n,7),np.float64),'target_mask':np.ones((n,7),bool),
        'target_available_ns':np.broadcast_to(issue[:,None]+300_000_000_000,(n,7)).copy()}


@pytest.mark.parametrize('role,geometry',[('initial',(736,70579,0,0,1)),('warm',(3,211,3,2,2)),
    ('cold',(1,19,1,1,1)),('scientific',(2301,353197,1472,1472,6))])
def test_exact_runtime_role_work_and_no_hidden_market_or_stat_fit(role,geometry):
    v=runtime.role_limits(role,fit_rows=70579,score_rows=70881,recipe=RECIPE)
    assert tuple(v[k]for k in ('NN_forwards','forward_rows','backward_calls','optimizer_updates','checkpoint_writes'))==geometry
    assert v['provider_packet_gathers']==v['NN_forwards']
    assert v['checkpoint_readbacks']==v['checkpoint_writes']
    assert all(v[k]==0 for k in ('normalization_fits','target_statistics_fits','raw_feature_materializations','TEST_rows'))
    assert v['model_fits']==int(role=='scientific')
    assert v['SCORE_rows']==(70881 if role=='scientific'else 0)


@pytest.mark.parametrize('fault',['passes','batch','eval','checkpoint','too_short','bad_role'])
def test_runtime_geometry_cannot_silently_expand_or_shrink_recipe(fault):
    r=copy.deepcopy(RECIPE);rows=70579;role='scientific'
    if fault=='passes':r['passes']=3
    elif fault=='batch':r['train_batch_rows']=95
    elif fault=='eval':r['eval_batch_rows']=128
    elif fault=='checkpoint':r['checkpoint_every_optimizer_updates']=128
    elif fault=='too_short':rows=96
    else:role='fit_diagnostic'
    with pytest.raises(ValueError,match='M5_LOW_ADVERSE_RUNTIME_'):
        runtime.role_limits(role,fit_rows=rows,score_rows=70881,recipe=r)


@pytest.mark.parametrize('fault',['none','target_F32','mask_dtype','axis_reorder','extra_key'])
def test_runtime_context_requires_unfiltered_ordered_seven_target_axes(fault):
    t=target(97)
    if fault=='target_F32':t['target_atr']=t['target_atr'].astype(np.float32)
    elif fault=='mask_dtype':t['target_mask']=t['target_mask'].astype(np.int8)
    elif fault=='axis_reorder':t['issue_ns'][1]=t['issue_ns'][0]
    elif fault=='extra_key':t['future_as_input']=np.zeros(97)
    if fault=='none':runtime._target({'rows':97},t)
    else:
        with pytest.raises(ValueError,match='M5_LOW_ADVERSE_RUNTIME_TARGET_'):runtime._target({'rows':97},t)


def test_warm_and_cold_trajectory_share_exact_unfiltered_first_and_last_batch_identity():
    model=SimpleNamespace(research_objective={'same_model':True},trainable_named_parameters=lambda:[('readout.weight',None)])
    plan={'role':'warm','recipe':RECIPE,'metadata':{'runtime':{'library_versions':{},'gpu':{}}},
        'source_owners':{'owner.py':'a'*64},'inputs':{'fit_arrays':{'path':'/synthetic_fit.npz','sha256':'b'*64}}}
    t=target(97);t['target_mask'][0]=False
    warm=runtime._trajectory(plan,{},model,t);plan['role']='cold';cold=runtime._trajectory(plan,{},model,t)
    assert warm==cold and len(warm['canonical_batch_bindings'])==2
    assert warm['schedule']['qualification_batch_order']==[0,1]
    assert [x['rows']for x in warm['canonical_batch_bindings']]==[96,1]
    assert warm['canonical_batch_bindings'][0]['issue_ns_sha256']==runtime.old.base.digest(t['issue_ns'][:96])
    assert warm['canonical_batch_bindings'][1]['issue_ns_sha256']==runtime.old.base.digest(t['issue_ns'][96:])


class ModeOnly:
    def __init__(self):self.training=True
    def eval(self):self.training=False
    def named_modules(self):return [('',self)]


@pytest.mark.parametrize('initial,n,batches',[(True,97,[96,1]),(False,513,[256,256,1])])
def test_readout_streams_whole_axis_inference_and_restores_modes_without_model_constructor(monkeypatch,tmp_path,initial,n,batches):
    model=ModeOnly();model.m5_low_adverse_initial_mean_atr=torch.arange(7,dtype=torch.float32)
    ctx={'rows':n};t=target(n);counts=dict.fromkeys(runtime.role_limits('initial',fit_rows=n,score_rows=0,recipe=RECIPE),0)
    seen=[];published=[];scored=[]
    monkeypatch.setattr(runtime.old,'cuda_state',lambda m:{'modes':{'':m.training},'state':'unchanged','full_RNG':'same'})
    monkeypatch.setattr(runtime.old,'_qualification_outside',lambda m:{'frozen':'same'})
    def forward(m,c,take,counters):
        assert m is model and c is ctx and not m.training and torch.is_inference_mode_enabled()
        seen.append(take.copy());runtime._count(counters,'NN_forwards');runtime._count(counters,'provider_packet_gathers')
        runtime._count(counters,'forward_rows',len(take))
        return {runtime.MEAN_KEY:torch.arange(7,dtype=torch.float32).expand(len(take),7),
            runtime.VALID_KEY:torch.ones((len(take),7),dtype=torch.bool)}
    monkeypatch.setattr(runtime,'_forward',forward)
    monkeypatch.setattr(runtime.old,'_publish_qualification_npz',lambda root,name,p:published.append((name,copy.deepcopy(p)))or{'arrays':{'path':'/synthetic/'+name,'sha256':'a'*64}})
    monkeypatch.setattr(runtime.old.base,'publish_json',lambda root,name,p:{'path':'/synthetic/'+name,'sha256':'b'*64})
    def score(pred,truth,stats,context):
        assert truth is t and context is ctx and stats=={'own_FIT':True}
        scored.append(pred);return {'frozen_mean_reference':True}
    result=runtime._readout(model,ctx,t,{'own_FIT':True},{'recipe':RECIPE},tmp_path,'READOUT',counts,score,initial=initial)
    assert [len(a)for a in seen]==batches and np.array_equal(np.concatenate(seen),np.arange(n))
    assert model.training is True and len(scored)==len(published)==1
    assert published[0][1][runtime.MEAN_KEY].dtype==np.float32 and published[0][1][runtime.VALID_KEY].shape==(n,7)
    assert np.array_equal(scored[0]['issue_ns'],t['issue_ns'])
    assert counts['forward_rows']==n and counts['prediction_archive_readbacks']==counts['score_calls']==1
    assert result['metrics']=={'frozen_mean_reference':True}


@pytest.mark.parametrize('fault',['initial_not_constant','callback_mutates_mode'])
def test_readout_rejects_false_INITIAL_or_callback_mutation_and_restores_modes(monkeypatch,tmp_path,fault):
    model=ModeOnly();model.m5_low_adverse_initial_mean_atr=torch.zeros(7)
    monkeypatch.setattr(runtime.old,'cuda_state',lambda m:{'modes':{'':m.training},'state':'same'})
    monkeypatch.setattr(runtime.old,'_qualification_outside',lambda m:{})
    def forward(*args):
        n=len(args[2])
        return {runtime.MEAN_KEY:torch.ones(n,7) if fault=='initial_not_constant' else torch.zeros(n,7),
            runtime.VALID_KEY:torch.ones(n,7,dtype=torch.bool)}
    monkeypatch.setattr(runtime,'_forward',forward)
    def score(*args):model.training=False;return {}
    with pytest.raises(ValueError,match='M5_LOW_ADVERSE_RUNTIME_(WHOLE_INITIAL|SCORE_CALLBACK)_'):
        runtime._readout(model,{'rows':97},target(97),{}, {'recipe':RECIPE},tmp_path,'NO_OUTPUT',dict.fromkeys(runtime.role_limits('initial',fit_rows=97,score_rows=0,recipe=RECIPE),0),score,initial=True)
    if fault=='initial_not_constant':assert model.training is True
    assert not list(tmp_path.iterdir())


def test_zero_supported_coordinate_cannot_reach_backward_or_optimizer(monkeypatch):
    calls=[];optimizer=SimpleNamespace(zero_grad=lambda **kw:calls.append('zero_grad'),step=lambda:pytest.fail('optimizer step'))
    monkeypatch.setattr(runtime,'_forward',lambda *a:{})
    monkeypatch.setattr(runtime,'_loss',lambda *a:{'loss':None,'known_counts':(1,0,0,0,0,0,0)})
    with pytest.raises(ValueError,match='NO_ZERO_SUPPORTED_COORDINATE_UPDATE'):
        runtime._step(object(),optimizer,{},target(97),np.arange(96),{'recipe':RECIPE},{},0,0)
    assert calls==['zero_grad']


@pytest.mark.parametrize('role',['warm','scientific'])
def test_public_role_rejects_wrong_model_before_any_runtime_or_context(monkeypatch,tmp_path,role):
    monkeypatch.setattr(runtime,'_setup',lambda *a:pytest.fail('constructed runtime'))
    with pytest.raises(ValueError,match='EXPLICIT_ROLE_MODEL_CALLBACKS'):
        runtime.run_role({'role':role,'model_function':'old_model'},{},tmp_path,
            context_loader=lambda *a:pytest.fail('market IO'),score_fn=lambda *a:{},counts={})


def test_scientific_schedule_uses_all_rows_two_passes_and_SCORE_only_after_fixed_final(monkeypatch,tmp_path):
    fit=target(97);score=target(99);ctx={'rows':97,'normalization':{'n':1},'input_binding':{'b':1}}
    score_ctx={'rows':99,'normalization':ctx['normalization'],'input_binding':ctx['input_binding']};stats={'own_FIT':True}
    parameter=torch.nn.Parameter(torch.ones(()));model=SimpleNamespace(train=lambda mode:None,
        trainable_parameters=lambda:(parameter,),trainable_named_parameters=lambda:(('readout.weight',parameter),),research_objective={})
    plan={'role':'scientific','model_function':runtime.means.MODEL_FUNCTION,'recipe':RECIPE,
        'metadata':{'SCORE_rows':99,'runtime':{'library_versions':{},'gpu':{}}},'inputs':{'initial_score':{'path':'/initial.json','sha256':'a'*64}},'source_owners':{}}
    expected=runtime.role_limits('scientific',fit_rows=97,score_rows=99,recipe=RECIPE)
    plan['limits']={**expected,'ROOT_context_reads':2};counts=dict.fromkeys(plan['limits'],0);events=[]
    def loader(pop,counters,shared_ctx=None):
        if pop=='score':assert shared_ctx is ctx;events.append('load_SCORE')
        counters['ROOT_context_reads']+=1
        return (ctx,fit,stats) if pop=='fit' else (score_ctx,score,stats)
    def setup(plan,load,counters):
        c,t,s=load('fit',counters,shared_ctx=None);runtime._count(counters,'model_constructions');return model,c,t,s,{},0.
    monkeypatch.setattr(runtime,'_setup',setup)
    class Optimizer:
        def __init__(self,parameters,**kwargs):self.state={};self.param_groups=[{'params':list(parameters)}]
    monkeypatch.setattr(runtime.torch.optim,'AdamW',Optimizer)
    monkeypatch.setattr(runtime.old,'_qualification_outside',lambda m:{'same':True})
    monkeypatch.setattr(runtime.train,'release_phase_allocator_cache',lambda *a,**k:{'unchanged':True})
    def step(m,opt,c,t,take,p,counters,logical,canonical):
        events.append(('update',logical,canonical,take.tolist()))
        for key in ('NN_forwards','provider_packet_gathers','backward_calls','optimizer_updates'):runtime._count(counters,key)
        runtime._count(counters,'forward_rows',len(take));return {'logical_index':logical}
    monkeypatch.setattr(runtime,'_step',step)
    def readout(m,c,t,s,p,root,name,counters,callback,**kw):
        events.append(name);batches=(c['rows']+255)//256
        runtime._count(counters,'NN_forwards',batches);runtime._count(counters,'provider_packet_gathers',batches)
        runtime._count(counters,'forward_rows',c['rows']);runtime._count(counters,'score_calls')
        for key in ('prediction_archive_writes','prediction_archive_readbacks'):runtime._count(counters,key)
        if kw.get('score'):runtime._count(counters,'SCORE_rows',c['rows'])
        return {'score':{'path':'/'+name+'.json','sha256':'b'*64}}
    monkeypatch.setattr(runtime,'_readout',readout)
    def checkpoint(*args):
        counters=args[-1];runtime._count(counters,'checkpoint_writes');runtime._count(counters,'checkpoint_readbacks');events.append('checkpoint');return {}
    monkeypatch.setattr(runtime,'_checkpoint',checkpoint)
    result=runtime.run_role(plan,{},tmp_path,context_loader=loader,score_fn=lambda *a:{},counts=counts)
    updates=[e for e in events if isinstance(e,tuple)]
    assert [(e[1],e[2],len(e[3]))for e in updates]==[(0,0,96),(1,1,1),(2,0,96),(3,1,1)]
    assert [e[3]for e in updates]==[list(range(96)),[96],list(range(96)),[96]]
    assert events.index('FIT_PASS001')<events.index('FIT_PASS002')<events.index('checkpoint')<events.index('load_SCORE')<events.index('SCORE_PREDICTIONS')
    assert result['final_pass_is_primary_no_selection'] is True and result['counts']==plan['limits']


@pytest.mark.parametrize('fault',['none','only_one_known','bad_parameter_oracle'])
def test_head_probe_reuses_one_actual_Linear_forward_for_three_paired_mask_interventions(monkeypatch,fault):
    head=torch.nn.Linear(3,7)
    with torch.no_grad():
        head.weight.fill_(.01);head.bias.copy_(torch.tensor([.1,.2,.4,.5,.3,.6,.7]))
    model=SimpleNamespace(readout=head,m5_low_adverse_fit_rms_atr=torch.ones(7,dtype=torch.float64))
    hidden=torch.arange(96*3,dtype=torch.float32).reshape(96,3)/1000
    t=target(97);t['target_mask'][0]=False
    if fault=='only_one_known':t['target_mask'][2:]=False
    counts={'loss_only_forward_calls':0,'loss_only_autograd_grad_calls':0,'loss_only_probe_rows':0}
    calls=[];hook=head.register_forward_hook(lambda *a:calls.append('Linear7'))
    if fault=='bad_parameter_oracle':
        original=torch.autograd.grad
        def changed(*args,**kwargs):
            grads=list(original(*args,**kwargs));grads[1]=grads[1]+.01;return tuple(grads)
        monkeypatch.setattr(torch.autograd,'grad',changed)
    try:
        if fault=='none':
            result=runtime._head_mask_witness(model,hidden,t,np.arange(96,dtype=np.int64),counts)
            assert calls==['Linear7'] and counts=={'loss_only_forward_calls':1,'loss_only_autograd_grad_calls':3,'loss_only_probe_rows':6}
            assert result['unique_hidden_rows']==2 and result['FIT_positions']==[1,2]
            assert result['known_cell_visits']==28 and result['unknown_cell_visits']==14
            assert {k:v['unknown_cells']for k,v in result['cases'].items()}=={'all_known':0,'terminal_then_path':7,'path_then_terminal':7}
            assert all(v['actual_Linear_parameter_known_row_gradient_oracle']for v in result['cases'].values())
            assert all(p.grad is None for p in head.parameters())
        else:
            pattern='TWO_GENUINE_COMPLETE_ROWS' if fault=='only_one_known' else 'PARAMETER_KNOWN_ROW_GRADIENT_ORACLE'
            with pytest.raises(ValueError,match=pattern):
                runtime._head_mask_witness(model,hidden,t,np.arange(96,dtype=np.int64),counts)
    finally:hook.remove()


@pytest.mark.parametrize('bad_readback',[False,True])
def test_INITIAL_capsule_has_no_optimizer_and_exact_disk_tree_before_restore(monkeypatch,tmp_path,bad_readback):
    class InitialModel(ModeOnly):
        research_objective={'fresh7':True}
        def state_dict(self):return {'immutable':torch.ones(2)}
        def trainable_named_parameters(self):return [('readout.weight',None)]
        def load_state_dict(self,state,strict):
            assert strict is True;restores.append('strict_restore')
    model=InitialModel();restores=[];stored={};published={}
    monkeypatch.setattr(runtime.old,'cuda_state',lambda m:{'modes':{'':m.training},'state':'same','full_RNG':'same'})
    monkeypatch.setattr(runtime.old,'_qualification_outside',lambda m:{'frozen':'same'})
    monkeypatch.setattr(runtime.core,'training_rng',lambda:{'synthetic_rng':torch.ones(2,dtype=torch.uint8)})
    monkeypatch.setattr(runtime,'_readout',lambda *a,**kw:{'score':{'path':'/initial_score.json','sha256':'a'*64},'prediction':{'path':'/initial.npz','sha256':'b'*64}})
    def publish(path,capsule):
        stored['capsule']=copy.deepcopy(capsule);return {'path':str(path),'sha256':'c'*64}
    monkeypatch.setattr(runtime.core,'publish_checkpoint',publish)
    def readback(*args,**kwargs):
        result=copy.deepcopy(stored['capsule'])
        if bad_readback:result['optimizer_updates']=1
        return result
    monkeypatch.setattr(runtime.torch,'load',readback)
    monkeypatch.setattr(runtime.old.base,'publish_json',lambda root,name,value:published.setdefault(name,value)and{'path':'/'+name,'sha256':'d'*64})
    counts={'checkpoint_writes':0,'checkpoint_readbacks':0,'model_restores':0}
    def call():return runtime._initial({}, {},tmp_path,model,{'rows':97},target(97),{}, {},counts,lambda *a:{})
    if bad_readback:
        with pytest.raises(ValueError,match='INITIAL_WHOLE_CHECKPOINT_DISK_TREE'):call()
        assert restores==[] and published=={}
    else:
        result=call();capsule=stored['capsule']
        assert capsule['optimizer_state']is capsule['scheduler_state']is None and capsule['optimizer_updates']==0
        assert restores==['strict_restore'] and counts=={'checkpoint_writes':1,'checkpoint_readbacks':1,'model_restores':1}
        assert result['factory']['initial_only'] is True and result['factory']['factory_state']==result['whole_state_after']



def test_checkpoint_steps_are_deterministic_and_exclude_variable_walltime(monkeypatch):
    parameter=torch.nn.Parameter(torch.tensor(1.))
    model=SimpleNamespace(trainable_parameters=lambda:(parameter,),parameters=lambda:iter((parameter,)))
    optimizer=SimpleNamespace(zero_grad=lambda **kw:setattr(parameter,'grad',None),step=lambda:None)
    monkeypatch.setattr(runtime,'_forward',lambda *a:{'no_native_forward':True})
    monkeypatch.setattr(runtime,'_loss',lambda *a:{'loss':parameter.square(),'known_counts':(1,)*7,
        'loss_sums':parameter.square().expand(7),'raw_squared_sums':parameter.square().expand(7)})
    monkeypatch.setattr(runtime.old,'_qualification_gradient_witness',lambda m:{'deterministic':True})
    clocks=iter((1.,91.,200.,999.));monkeypatch.setattr(runtime.time,'monotonic',lambda:next(clocks))
    counters={'backward_calls':0,'optimizer_updates':0};t=target(97);take=np.arange(96,dtype=np.int64)
    first=runtime._step(model,optimizer,{},t,take,{'recipe':RECIPE},counters,1,1)
    second=runtime._step(model,optimizer,{},t,take,{'recipe':RECIPE},counters,1,1)
    assert first==second and 'elapsed_seconds'not in first
    assert runtime.core.state_sha([first])==runtime.core.state_sha([second])
    assert counters=={'backward_calls':2,'optimizer_updates':2} and parameter.grad is None
