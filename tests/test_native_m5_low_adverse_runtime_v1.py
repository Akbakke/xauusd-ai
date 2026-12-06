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
    assert result['source_model_code_changed'] is False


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


def _variant():
    return runtime.means.LOSS_VARIANT_NO_DIRECT_LOWER


@pytest.mark.parametrize('metadata,expected', [
    ({}, None), ({'model_contract': {}}, None),
    ({'model_contract': {'loss_variant': None}}, None)])
def test_loss_variant_default_keeps_canonical_path(metadata, expected):
    assert runtime._loss_variant({'metadata': metadata}) is expected
    assert runtime._loss_function(None) is runtime.means.masked_mse
    assert runtime._loss_identity(None) == {}


@pytest.mark.parametrize('bad', ['unknown', False, 7])
def test_unknown_loss_variant_fails_before_work(bad):
    with pytest.raises(ValueError, match='LOSS_VARIANT'):
        runtime._loss_variant({'metadata': {'model_contract': {'loss_variant': bad}}})


def test_optin_loss_routing_preserves_seven_diagnostics_and_zero_direct_lower_gradient():
    prediction=torch.full((2,7),.5,dtype=torch.float32,requires_grad=True)
    output={runtime.MEAN_KEY:prediction}
    model=SimpleNamespace(m5_low_adverse_fit_rms_atr=torch.ones(7,dtype=torch.float64))
    t=target(2);take=np.arange(2,dtype=np.int64)
    canonical=runtime._loss(model,output,t,take)
    ablation=runtime._loss(model,output,t,take,loss_variant=_variant())
    actual,=torch.autograd.grad(ablation['loss'],prediction)
    assert torch.equal(actual[:,(2,5)],torch.zeros_like(actual[:,(2,5)]))
    assert bool(torch.count_nonzero(actual[:,(0,1,3,4,6)]))
    assert torch.equal(ablation['loss_sums'],canonical['loss_sums'])
    assert ablation['loss']<ablation['canonical_comparison_loss']==canonical['loss']
    assert runtime._loss_identity(_variant())['loss_divisor']==7


@pytest.mark.parametrize('optin',[False,True])
def test_setup_adds_variant_only_for_explicit_optin_without_extra_constructor(monkeypatch,optin):
    calls=[];spec={'loss_variant':_variant()} if optin else {}
    fake=SimpleNamespace(research_objective=spec,
        parameters=lambda:iter((SimpleNamespace(device=SimpleNamespace(type='cuda'),dtype=torch.float32),)))
    def build(**kwargs):calls.append(kwargs);return fake
    monkeypatch.setattr(runtime.means,'build_model',build)
    monkeypatch.setattr(runtime.core,'future_cuda_seed_and_runtime',lambda value:{'same_runtime':True})
    ctx={'rows':97,'normalization':{},'input_binding':{},'task_contract':{},'target_certificate':{}}
    plan={'role':'initial','recipe':RECIPE,'architecture':{},
          'metadata':{'runtime':{},'model_contract':spec}}
    counts={'model_constructions':0}
    result=runtime._setup(plan,lambda *a,**k:(ctx,target(97),{}),counts)
    assert result[0]is fake and len(calls)==1 and counts=={'model_constructions':1}
    assert ('loss_variant'in calls[0])is optin
    if optin:assert calls[0]['loss_variant']==_variant()


def _CPU_factory_state(model):
    persistent=set(model.state_dict())
    return {'state':runtime.core.state_sha(model.state_dict()),
        'full_RNG':runtime.core.state_sha(torch.get_rng_state()),
        'modes':{n:m.training for n,m in model.named_modules()},
        'nonpersistent_buffers':runtime.core.state_sha(
            {n:b for n,b in model.named_buffers()if n not in persistent}),
        'grad_none':all(p.grad is None for p in model.parameters()),
        'CUDA_initialized':True}  # synthetic signature; no CUDA call


def _CPU_factory_outside(model):
    persistent=set(model.state_dict())
    return {'named_modes':{n:m.training for n,m in model.named_modules()},
        'buffers_sha256':runtime.core.state_sha(dict(model.named_buffers())),
        'nonpersistent_buffer_names':sorted(n for n,_ in model.named_buffers()if n not in persistent),
        'nonpersistent_buffers_sha256':runtime.core.state_sha(
            {n:b for n,b in model.named_buffers()if n not in persistent}),
        'parameter_names_sha256':runtime.core.state_sha([n for n,_ in model.named_parameters()]),
        'grad_none':all(p.grad is None for p in model.parameters()),
        'frozen_parameters_sha256':runtime.core.state_sha(
            {n:p for n,p in model.named_parameters()if not p.requires_grad})}


class ProjectionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=torch.nn.Parameter(torch.tensor([.25,.5],device='cpu'))
        self.frozen=torch.nn.Parameter(torch.tensor([.75],device='cpu'),requires_grad=False)
        self.register_buffer('m5_low_adverse_model_sha256',
            torch.tensor(list(bytes.fromhex('b'*64)),dtype=torch.uint8,device='cpu'))
        self.register_buffer('fixed',torch.tensor([1.,2.],dtype=torch.float64,device='cpu'))
        self.register_buffer('nonpersistent',torch.tensor([3.],device='cpu'),persistent=False)
    @property
    def research_objective(self):
        return {'contract_sha256':'b'*64,'loss_variant':_variant()}


def projected_fixture(monkeypatch):
    model=ProjectionModel();canonical='a'*64
    monkeypatch.setattr(runtime.old,'cuda_state',_CPU_factory_state)
    monkeypatch.setattr(runtime.old,'_qualification_outside',_CPU_factory_outside)
    state=dict(model.state_dict());buffers=dict(model.named_buffers())
    old=torch.tensor(list(bytes.fromhex(canonical)),dtype=torch.uint8,device='cpu')
    # Independent fixture's declared old control differs solely in contract bytes.
    state['m5_low_adverse_model_sha256']=old
    buffers['m5_low_adverse_model_sha256']=old
    control={'model_contract_sha256':canonical,
        'factory_state':{**_CPU_factory_state(model),'state':runtime.core.state_sha(state)},
        'outside':{**_CPU_factory_outside(model),'buffers_sha256':runtime.core.state_sha(buffers)}}
    return model,control


def test_matched_control_projection_changes_only_external_dictionary_and_never_loads_old_weights(monkeypatch):
    model,control=projected_fixture(monkeypatch)
    before={k:v.clone() for k,v in model.state_dict().items()}
    rng=torch.get_rng_state().clone()
    monkeypatch.setattr(torch,'load',lambda *a,**k:pytest.fail('old checkpoint load'))
    proof=runtime._matched_control_factory(model,control)
    assert proof['projected_factory_state']==control['factory_state']
    assert proof['projected_outside']==control['outside']
    assert proof['old_weights_loaded']is False
    assert proof['actual_model_state_preserved']is True
    assert proof['actual_factory_state']['state']!=control['factory_state']['state']
    assert all(torch.equal(v,before[k])for k,v in model.state_dict().items())
    assert torch.equal(torch.get_rng_state(),rng)


@pytest.mark.parametrize('fault',['weight','frozen','fixed_buffer','nonpersistent','mode','RNG',
                                  'current_identity','canonical_identity','outside_hash','missing_field'])
def test_projection_cannot_hide_any_other_factory_change(monkeypatch,fault):
    with torch.random.fork_rng(devices=[]):
        model,control=projected_fixture(monkeypatch)
        with torch.no_grad():
            if fault=='weight':model.weight.add_(.125)
            elif fault=='frozen':model.frozen.add_(.125)
            elif fault=='fixed_buffer':model.fixed.add_(.125)
            elif fault=='nonpersistent':model.nonpersistent.add_(.125)
            elif fault=='mode':model.eval()
            elif fault=='RNG':torch.rand(1,device='cpu')
            elif fault=='current_identity':model.m5_low_adverse_model_sha256[0]^=1
            elif fault=='canonical_identity':control['model_contract_sha256']='c'*64
            elif fault=='outside_hash':control['outside']['buffers_sha256']='c'*64
            else:del control['outside']
        with pytest.raises(ValueError,match='MATCHED_CONTROL'):
            runtime._matched_control_factory(model,control)


def test_variant_INITIAL_requires_control_proof_before_readout(monkeypatch,tmp_path):
    plan={'metadata':{'model_contract':{'loss_variant':_variant()}}}
    monkeypatch.setattr(runtime,'_readout',lambda *a,**k:pytest.fail('forward before match'))
    with pytest.raises(ValueError,match='INITIAL_MATCHED_CONTROL_PROOF_REQUIRED'):
        runtime._initial(plan,{},tmp_path,object(),{},target(97),{},{},{},lambda *a:{})


@pytest.mark.parametrize('tamper',[False,True])
def test_run_role_matches_control_before_first_variant_INITIAL_work_and_reports_variant(monkeypatch,tmp_path,tamper):
    model,control=projected_fixture(monkeypatch)
    if tamper:control['factory_state']['state']='c'*64
    expected=runtime.role_limits('initial',fit_rows=97,score_rows=0,recipe=RECIPE)
    plan={'role':'initial','model_function':runtime.means.MODEL_FUNCTION,'recipe':RECIPE,
        'limits':expected,'metadata':{'runtime':{},'model_contract':model.research_objective,
                                     'matched_control_factory':control}}
    counts=dict.fromkeys(expected,0);calls=[]
    def setup(*args):
        counts['model_constructions']=1
        return model,{'rows':97},target(97),{},{},0.
    monkeypatch.setattr(runtime,'_setup',setup)
    def initial(*args,**kwargs):
        calls.append('INITIAL_after_matched_control')
        proof=kwargs['matched_control_factory_proof']
        assert proof['projected_factory_state']==control['factory_state']
        counts.update(expected)
        return {'factory':{'matched_control_factory':proof}}
    monkeypatch.setattr(runtime,'_initial',initial)
    if tamper:
        with pytest.raises(ValueError,match='MATCHED_CONTROL_FACTORY_EXACT_PROJECTION'):
            runtime.run_role(plan,{},tmp_path,context_loader=lambda *a:{},score_fn=lambda *a:{},counts=counts)
        assert calls==[]
    else:
        result=runtime.run_role(plan,{},tmp_path,context_loader=lambda *a:{},score_fn=lambda *a:{},counts=counts)
        assert calls==['INITIAL_after_matched_control']
        assert result['source_model_code_changed']is True
        assert result['objective_identity']=='gx1_native_m5_low_adverse_no_direct_lower_loss_v1'
        assert result['factory_matching_proof']['actual_model_state_preserved']


def test_optin_head_witness_keeps_one_forward_three_autograds_and_checks_lower_coupling():
    head=torch.nn.Linear(3,7)
    with torch.no_grad():
        head.weight.fill_(.01)
        head.bias.copy_(torch.tensor([.1,.2,.4,.5,.3,.6,.7]))
    model=SimpleNamespace(readout=head,m5_low_adverse_fit_rms_atr=torch.ones(7,dtype=torch.float64))
    hidden=torch.arange(96*3,dtype=torch.float32).reshape(96,3)/1000
    t=target(97);t['target_mask'][0]=False
    counts={'loss_only_forward_calls':0,'loss_only_autograd_grad_calls':0,'loss_only_probe_rows':0}
    calls=[];hook=head.register_forward_hook(lambda *a:calls.append('Linear7'))
    try:
        result=runtime._head_mask_witness(model,hidden,t,np.arange(96,dtype=np.int64),counts,loss_variant=_variant())
    finally:hook.remove()
    assert calls==['Linear7']
    assert counts=={'loss_only_forward_calls':1,'loss_only_autograd_grad_calls':3,'loss_only_probe_rows':6}
    assert all(v['removed_direct_output_gradient_exact_zero'] and v['upper_to_lower_latent_chain_verified']
               and v['removed_direct_output_known_cells']>0 for v in result['cases'].values())
    assert all(p.grad is None for p in head.parameters())


def test_optin_head_witness_rejects_nonzero_direct_lower_output_adjoint(monkeypatch):
    head=torch.nn.Linear(3,7)
    with torch.no_grad():head.weight.fill_(.01);head.bias.fill_(.5)
    model=SimpleNamespace(readout=head,m5_low_adverse_fit_rms_atr=torch.ones(7,dtype=torch.float64))
    hidden=torch.arange(96*3,dtype=torch.float32).reshape(96,3)/1000
    t=target(97);counts={'loss_only_forward_calls':0,'loss_only_autograd_grad_calls':0,'loss_only_probe_rows':0}
    actual=torch.autograd.grad
    def corrupt(*args,**kwargs):
        gradients=list(actual(*args,**kwargs))
        gradients[1]=gradients[1].clone();gradients[1][:,(2,5)]+=.01
        return tuple(gradients)
    monkeypatch.setattr(torch.autograd,'grad',corrupt)
    with pytest.raises(ValueError,match='ABLATION_DIRECT_LOWER_OUTPUT_GRADIENT_ZERO'):
        runtime._head_mask_witness(model,hidden,t,np.arange(96,dtype=np.int64),counts,loss_variant=_variant())


def test_optin_step_routes_loss_and_logs_identity_without_changing_recipe_or_counters(monkeypatch):
    parameter=torch.nn.Parameter(torch.full((2,7),.5,dtype=torch.float32))
    model=SimpleNamespace(m5_low_adverse_fit_rms_atr=torch.ones(7,dtype=torch.float64),
        trainable_parameters=lambda:(parameter,),parameters=lambda:iter((parameter,)))
    captured=[]
    optimizer=SimpleNamespace(zero_grad=lambda **kw:setattr(parameter,'grad',None),
        step=lambda:captured.append(parameter.grad.clone()))
    monkeypatch.setattr(runtime,'_forward',lambda *a:{runtime.MEAN_KEY:parameter})
    monkeypatch.setattr(runtime.old,'_qualification_gradient_witness',lambda m:{'synthetic':True})
    plan={'recipe':copy.deepcopy(RECIPE),'metadata':{'model_contract':{'loss_variant':_variant()}}}
    before=copy.deepcopy(plan['recipe'])
    counts={'backward_calls':0,'optimizer_updates':0}
    result=runtime._step(model,optimizer,{},target(2),np.arange(2,dtype=np.int64),plan,counts,0,0)
    assert counts=={'backward_calls':1,'optimizer_updates':1} and plan['recipe']==before
    assert torch.equal(captured[0][:,(2,5)],torch.zeros_like(captured[0][:,(2,5)]))
    assert result['objective_identity']=='gx1_native_m5_low_adverse_no_direct_lower_loss_v1'
    assert result['canonical_comparison_loss']>result['loss']
    assert parameter.grad is None
