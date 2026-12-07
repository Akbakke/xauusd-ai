"""Synthetic CPU-only first-hit metadata/head/loss tests; no real native model."""
import copy
from types import SimpleNamespace
import math
import numpy as np
import pytest
import torch
from torch import nn
from gx1.models import native_m5_first_hit_opportunity_v1 as owner
from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import CtxModelConfig


def seal(value):
    value=copy.deepcopy(value);value.pop('contract_sha256',None)
    return {**value,'contract_sha256':owner.reference._sha(value)}


def statistics(h=3,rows=6,nominal=4):
    means=np.array([[[.0625,.3125],[.25,.8125]],[[.125,.375],[.25,.5]],[[0.,0.],[.25,.25]]],np.float64)
    means=np.stack([means[j%3]for j in range(h)])
    z=np.stack((np.full((h,2),math.log(2/3)),np.sqrt(means[...,0]),np.sqrt(means[...,1]-means[...,0])),axis=-1).astype(np.float32)
    low=z[...,1]*z[...,1];decoded=np.stack((low,low+z[...,2]*z[...,2]),axis=-1)
    return seal({'status':'QUALIFIED','rows':rows,'nominal_batch_rows':nominal,'global_trajectory_denominator':2*rows,
        'horizon_minutes':list(range(5,5*h+1,5)),'side_order':['UP','DOWN'],'mark_order':['lower','upper'],
        'hazard_exposure_counts':[[5,5]for _ in range(h)],'event_counts':[[2,2]for _ in range(h)],'mark_counts':[[2,2]for _ in range(h)],
        'hazard_probability_float64':[[.4,.4]for _ in range(h)],'mark_mean_atr_float64':means.tolist(),
        'global_mark_rms_atr_float64':[[1.,2.],[3.,4.]],'factory_latent_bias_float32':z.astype(np.float64).tolist(),
        'factory_decoded_mark_mean_atr_float32':decoded.astype(np.float64).tolist(),
        'factory_exact_zero_mean_gaps':(means[...,0]==means[...,1]).tolist()})


class TinyBackbone(nn.Module):
    def __init__(self,norm,binding,architecture):
        super().__init__();d=CtxModelConfig.__dataclass_fields__['d_model'].default
        self.seq_proj=nn.Linear(2,d);self.entry_q_joint_in=nn.Linear(d,d)
        self.head_entry_action_q=nn.Linear(d,3)
        self.register_buffer('input_norm_identity',torch.tensor(list(bytes.fromhex(norm['contract_sha256'])),dtype=torch.uint8))
        self._input_normalization_contract=copy.deepcopy(norm)
        self.entry_execution_profile=copy.deepcopy(binding['execution_profile'])
        self.gc_mtf_history=None;self._native_bar_direction_only=True
        geometry=owner.reference.native.native_bar_backbone_geometry()
        self.cfg=SimpleNamespace(**architecture,d_model=d,dynamic_m5_query_minutes=None,
            seq_len=geometry['local'],**{tf.lower()+'_seq_len':geometry[tf]for tf in owner.TIMEFRAMES})

    def require_input_normalization_state(self):
        expected=torch.tensor(list(bytes.fromhex(self._input_normalization_contract['contract_sha256'])),dtype=torch.uint8)
        if not torch.equal(self.input_norm_identity,expected):raise ValueError('SYNTHETIC_NORMALIZER')

    def forward(self,**features):
        assert features.pop('research_representation_only')is True
        assert features.pop('research_timeframe_representations')is True
        hidden=self.entry_q_joint_in(self.seq_proj(features['seq_x'][:,-1]))
        return {'entry_q_timeframe_hidden':hidden[:,None].expand(-1,len(owner.TIMEFRAMES),-1)}

@pytest.fixture
def setup(monkeypatch):
    profile=owner.reference.families.compile_technical_only_entry_execution_profile()
    binding={'schema_version':'gx1_native_m5_bar_direction_inputs_v1',
        'execution_profile':{'name':profile['name'],'contract_sha256':profile['contract_sha256']},
        'input_normalization_sha256':'a'*64,'source_axes_sha256':'b'*64,'feature_provider_contract_sha256':'c'*64,'contract_sha256':'d'*64}
    norm={'contract_sha256':'a'*64,'execution_profile':copy.deepcopy(binding['execution_profile']),
        'source_axes_sha256':'b'*64,'feature_provider_contract_sha256':'c'*64,
        'fit_population':{'cutoff_ns':10,'issue_rows':6,'selected_issue_ns_sha256':'e'*64,'selected_source_rows_sha256':'f'*64}}
    task=seal({'model_function':owner.MODEL_FUNCTION,'rows':6,'fit_cutoff_ns':10,'issue_ns_sha256':'e'*64,'source_rows_sha256':'f'*64,
        'horizon_minutes':[5,10,15],'side_order':['UP','DOWN'],'mark_order':['lower','upper'],'nominal_batch_rows':4,
        'global_trajectory_denominator':12,'target_contract_sha256':'1'*64,'source_target_contract_sha256':'2'*64,'source_target_certificate_sha256':'3'*64})
    cert=seal({**task,'contract_sha256':'4'*64});stats=statistics()
    architecture={'dropout':0.,'multi_tf_num_layers':1,'multi_tf_scale':1.,'specialist_num_layers':1,'specialist_fusion_scale':1.,'cross_family_fusion_scale':1.}
    monkeypatch.setattr(owner.reference.native,'require_native_bar_input_binding',lambda x:copy.deepcopy(x))
    monkeypatch.setattr(owner.reference.normalization,'require_native_m5_input_normalization_contract',lambda x:copy.deepcopy(x))
    monkeypatch.setattr(owner.targets,'require_model_data',lambda t,c,s:(copy.deepcopy(t),copy.deepcopy(c),copy.deepcopy(s)))
    monkeypatch.setattr(owner.reference.native,'EntryV10CtxHybridTransformer',TinyBackbone)
    calls=[]
    def factory(**kwargs):
        assert kwargs.pop('return_backbone_only')is True and kwargs.pop('device')=='cpu'
        assert set(kwargs)=={'input_normalization','input_binding','architecture'}
        calls.append('unchanged_native_factory_stub')
        return TinyBackbone(kwargs['input_normalization'],kwargs['input_binding'],kwargs['architecture'])
    monkeypatch.setattr(owner.reference.native,'build_native_bar_direction_model',factory)
    monkeypatch.setattr(owner.reference.native,'_native_bar_feature_keys',lambda _: {'seq_x'})
    return {'input_normalization':norm,'input_binding':binding,'architecture':architecture,'task_contract':task,
        'target_certificate':cert,'fit_statistics':stats,'device':'cpu'},calls


def build(setup):
    torch.manual_seed(73);return owner.build_model(**setup[0])


def labels():
    end=torch.tensor([[1,2],[0,3]],dtype=torch.int16);event=torch.tensor([[1,0],[0,3]],dtype=torch.int16)
    truth=torch.full((2,2,2),float('nan'),dtype=torch.float64);truth[0,0]=torch.tensor([.5,1.]);truth[1,1]=torch.tensor([1.,2.])
    return {'risk_end_lead':end,'event_lead':event,'risk_mark_atr':truth}


def loss_inputs():
    return torch.zeros((2,3,2),dtype=torch.float32,requires_grad=True),torch.tensor([1.,2.],dtype=torch.float32).expand(2,3,2,2).clone().requires_grad_(),labels(),statistics(),torch.ones((2,3),dtype=torch.bool)


def test_decoder_exact_F32_and_true_zero_degeneracy():
    z=torch.tensor([[[[.3,-.25,.5],[-.7,0.,0.]]]],requires_grad=True)
    logits,marks=owner.decode_latents(z);assert torch.equal(logits,z[...,0])and marks.dtype==torch.float32
    assert marks.tolist()==[[[[.0625,.3125],[0.,0.]]]]
    marks.sum().backward();assert z.grad[0,0,1,1:].count_nonzero()==0
    with pytest.raises(ValueError):owner.decode_latents(z.double())
    with pytest.raises(ValueError):owner.decode_latents(z[:,:,:,:2])


def test_factory_native_route_immutable_buffers_and_own_INITIAL(setup):
    m=build(setup);s=m.research_objective
    assert setup[1]==['unchanged_native_factory_stub']and m.readout.in_features==128 and m.readout.out_features==18
    assert m.readout.weight.count_nonzero()==0 and torch.equal(m.readout.bias.reshape(3,2,3),m.first_hit_initial_latent_bias)
    assert torch.equal(owner.decode_latents(m.first_hit_initial_latent_bias[None])[1][0],m.first_hit_initial_mark_mean_atr)
    assert s['backbone_geometry']=={'local':96,'M5':16,'M15':64,'H1':96,'H4':96,'D1':252}
    assert s['timeframes']==['M5','M15','H1','H4','D1']and s['new_own_INITIAL_required']is True
    assert s['old_checkpoints_may_initialize_new_science']is s['training_admitted']is False
    assert s['global_trajectory_denominator']==12 and m.first_hit_global_mark_rms_atr.shape==(2,2)
    assert {name for name,_ in m.trainable_named_parameters()}=={'backbone.seq_proj.weight','backbone.seq_proj.bias','backbone.entry_q_joint_in.weight','backbone.entry_q_joint_in.bias','readout.weight','readout.bias'}


def test_H48_tiny_forward_and_future_fields_rejected(setup):
    a=setup[0];a['fit_statistics']=statistics(48)
    for key in('task_contract','target_certificate'):a[key]['horizon_minutes']=list(range(5,241,5));a[key]=seal(a[key])
    m=build(setup);out=m(seq_x=torch.tensor([[[.2,-.3]],[[-.4,.5]]]))
    assert m.readout.out_features==288 and out[owner.LOGIT_KEY].shape==(2,48,2)and out[owner.MARK_KEY].shape==(2,48,2,2)
    assert out[owner.VALID_KEY].all()and (out[owner.MARK_KEY][...,1]>=out[owner.MARK_KEY][...,0]).all()
    with pytest.raises(ValueError,match='FEATURE_KEYS'):m(seq_x=torch.zeros(1,1,2),event_lead=torch.zeros(1,2))


@pytest.mark.parametrize('fault',['population','horizon','sides','marks','RMS','zero_exposure','zero_events','mark_count','nominal','decoded','task_function','architecture'])
def test_metadata_rejects_before_factory(setup,fault):
    a=setup[0]
    if fault=='population':a['input_normalization']['fit_population']['issue_rows']+=1
    elif fault=='horizon':a['task_contract']['horizon_minutes']=[5,15,10]
    elif fault=='sides':a['task_contract']['side_order'].reverse()
    elif fault=='marks':a['task_contract']['mark_order'].reverse()
    elif fault=='RMS':a['fit_statistics']['global_mark_rms_atr_float64'][0][0]=0.
    elif fault=='zero_exposure':a['fit_statistics']['hazard_exposure_counts'][0][0]=0
    elif fault=='zero_events':a['fit_statistics']['event_counts'][0][0]=0
    elif fault=='mark_count':a['fit_statistics']['mark_counts'][0][0]=1
    elif fault=='nominal':a['task_contract']['nominal_batch_rows']=True
    elif fault=='decoded':a['fit_statistics']['factory_decoded_mark_mean_atr_float32'][0][0][0]+=.125
    elif fault=='task_function':a['task_contract']['model_function']='old_global_mean'
    else:a['architecture']['specialist_num_layers']=True
    with pytest.raises(ValueError):build(setup)
    assert setup[1]==[]


def test_target_owner_gate_before_factory(setup,monkeypatch):
    def reject(*args):raise ValueError('UNQUALIFIED_FIRST_HIT_DATA')
    monkeypatch.setattr(owner.targets,'require_model_data',reject)
    with pytest.raises(ValueError,match='UNQUALIFIED_FIRST_HIT_DATA'):build(setup)
    assert setup[1]==[]


def test_strict_restore_and_frozen_membership(setup):
    m=build(setup);state=copy.deepcopy(m.state_dict());m.load_state_dict(state)
    for key in('first_hit_global_mark_rms_atr','backbone.head_entry_action_q.weight'):
        bad=copy.deepcopy(state);bad[key].view(-1)[0]+=.25
        with pytest.raises(ValueError,match='IMMUTABLE'):m.load_state_dict(bad)
    with pytest.raises(ValueError,match='STRICT'):m.load_state_dict(state,strict=False)
    bad=copy.deepcopy(state);bad['readout.bias']=bad['readout.bias'][:-1]
    with pytest.raises(ValueError):m.load_state_dict(bad)


def test_exact_global_objective_and_true_event_mark_gradient():
    z,mu,batch,stats,opened=loss_inputs();r=owner.observed_prefix_loss(z,mu,batch,stats,opened)
    assert torch.allclose(r['loss'],torch.tensor((6*math.log(2)+.25)/8,dtype=torch.float64))
    assert r['fixed_all_issue_loss_scale']==1/8 and r['hazard_exposure_counts'].sum()==6 and r['event_counts'].sum()==2
    r['loss'].backward();assert z.grad[0,0,0]==-.5/8 and z.grad[0,1,0]==0
    assert mu.grad[0,0,0,0]==.5/8 and mu.grad[0,0,0,1]==1/32
    mask=torch.zeros_like(mu,dtype=torch.bool);mask[0,0,0]=True;mask[1,2,1]=True
    assert mu.grad[~mask].count_nonzero()==0 and not r['predicted_probability_weight_on_mark_loss']


def test_mark_loss_not_weighted_by_predicted_hazard():
    gradients=[];sums=[]
    for value in(-10.,10.):
        z,mu,batch,stats,opened=loss_inputs();z.data.fill_(value)
        r=owner.observed_prefix_loss(z,mu,batch,stats,opened);r['loss'].backward();gradients.append(mu.grad.clone());sums.append(r['normalized_mark_squared_sums'])
    assert torch.equal(*gradients)and torch.equal(*sums)


def test_unknown_values_gathered_before_arithmetic_and_closed_cells_skip():
    z,mu,batch,stats,opened=loss_inputs();opened[0,1]=False
    known=opened[...,None]&(torch.arange(1,4)[None,:,None]<=batch['risk_end_lead'][:,None,:])
    with torch.no_grad():z[~known]=float('nan');mu[:]=float('nan');mu[0,0,0]=torch.tensor([1.,2.]);mu[1,2,1]=torch.tensor([1.,2.])
    r=owner.observed_prefix_loss(z,mu,batch,stats,opened);r['loss'].backward()
    assert torch.isfinite(r['loss'])and z.grad[~known].count_nonzero()==0 and torch.isfinite(z.grad).all()and torch.isfinite(mu.grad).all()


def test_all_null_None_no_fake_update_and_fixed_tail_additivity():
    z,mu,batch,stats,opened=loss_inputs();empty={k:v.clone()for k,v in batch.items()};empty['risk_end_lead'].zero_();empty['event_lead'].zero_();empty['risk_mark_atr'][:]=float('nan')
    none=owner.observed_prefix_loss(z,mu,empty,stats,opened);assert none['loss']is None and not none['optimizer_step_allowed']and none['all_null_batch']
    full=owner.observed_prefix_loss(z,mu,batch,stats,opened)['loss'];parts=[]
    for j in range(2):parts.append(owner.observed_prefix_loss(z[j:j+1],mu[j:j+1],{k:v[j:j+1]for k,v in batch.items()},stats,opened[j:j+1])['loss'])
    assert torch.allclose(full,sum(parts))
    assert owner.observed_prefix_loss(z[:1],mu[:1],{k:v[:1]for k,v in batch.items()},stats,opened[:1])['fixed_all_issue_loss_scale']==1/8


@pytest.mark.parametrize('fault',['event_after_end','event_closed','unknown_mark_not_NaN','known_mark_NaN','negative_mark','stats_tamper'])
def test_loss_invalid_labels_or_stats_denied(fault):
    z,mu,batch,stats,opened=loss_inputs()
    if fault=='event_after_end':batch['event_lead'][0,0]=2
    elif fault=='event_closed':opened[0,0]=False
    elif fault=='unknown_mark_not_NaN':batch['risk_mark_atr'][0,1]=0
    elif fault=='known_mark_NaN':batch['risk_mark_atr'][0,0,0]=float('nan')
    elif fault=='negative_mark':batch['risk_mark_atr'][0,0,0]=-.1
    else:stats['global_mark_rms_atr_float64'][0][0]=2.
    with pytest.raises(ValueError):owner.observed_prefix_loss(z,mu,batch,stats,opened)


def test_extreme_logit_loss_stable_F64():
    z,mu,batch,stats,opened=loss_inputs()
    with torch.no_grad():z.fill_(-1000.);z[0,0,0]=1000.;z[1,2,1]=1000.
    r=owner.observed_prefix_loss(z,mu,batch,stats,opened);r['loss'].backward()
    assert torch.isfinite(r['loss'])and torch.isfinite(z.grad).all()and r['observed_prefix_NLL_sums'].sum()==0


def test_F64_CDF_mass_moments_closed_clock_and_zero_CDF():
    z=torch.zeros((1,3,2),dtype=torch.float32);marks=torch.tensor([2.,4.]).expand(1,3,2,2).clone();opened=torch.tensor([[True,False,True]])
    z[:,1]=float('nan');marks[:,1]=float('nan');r=owner.forecast_summaries(z,marks,opened)
    expected=torch.tensor([.5,.5,.75],dtype=torch.float64)
    assert r['cumulative_event_probability'].dtype==torch.float64 and torch.allclose(r['cumulative_event_probability'][0,:,0],expected)
    assert torch.allclose(r['event_mass'][0,:,0],torch.tensor([.5,0.,.25],dtype=torch.float64))
    assert torch.allclose(r['joint_risk_bound_moments'][0,:,0],expected[:,None]*torch.tensor([2.,4.],dtype=torch.float64))
    assert torch.equal(r['conditional_risk_bound_means'][0,:,0],torch.tensor([[2.,4.]]*3,dtype=torch.float64))
    r=owner.forecast_summaries(torch.full_like(z,float('nan')),torch.full_like(marks,float('nan')),torch.zeros_like(opened))
    assert r['cumulative_event_probability'].count_nonzero()==r['joint_risk_bound_moments'].count_nonzero()==0
    assert torch.isnan(r['conditional_risk_bound_means']).all()and not r['conditional_risk_defined'].any()


def test_public_at_issue_wrapper_constructs_declared_clock(monkeypatch):
    calls=[]
    def clock(issue,lead):calls.append((issue.copy(),list(lead)));return np.array([[True,False,True]])
    monkeypatch.setattr(owner.targets,'declared_open_mask',clock)
    z=torch.zeros((1,3,2),dtype=torch.float32);mu=torch.ones((1,3,2,2),dtype=torch.float32)
    r=owner.forecast_at_issue(z,mu,issue_ns=torch.tensor([123],dtype=torch.int64),horizon_minutes=[5,10,15])
    assert len(calls)==1 and calls[0][0].tolist()==[123]and calls[0][1]==[5,10,15]and r['event_mass'][:,1].count_nonzero()==0
    with pytest.raises(TypeError):owner.forecast_at_issue(z,mu,issue_ns=np.array([123],np.int64),horizon_minutes=[5,10,15],event_lead=np.array([1]))


def test_pool_joint_moments_before_ratio_and_undefined_zero():
    p=torch.tensor([.1,.9],dtype=torch.float64)[:,None,None].expand(2,1,2)
    means=torch.tensor([[1.,2.],[9.,10.]],dtype=torch.float64)[:,None,None,:].expand(2,1,2,2)
    pooled=owner.pool_forecast_summaries(p,p[...,None]*means)
    assert torch.allclose(pooled['conditional_risk_bound_means'],torch.tensor([[[8.2,9.2]]*2],dtype=torch.float64))
    assert pooled['conditional_risk_bound_means'][0,0,0]!=means[...,0].mean()
    pooled=owner.pool_forecast_summaries(torch.zeros_like(p),torch.zeros_like(p[...,None]*means))
    assert torch.isnan(pooled['conditional_risk_bound_means']).all()


def test_attached_tiny_encoder_autograd_without_optimizer(setup):
    m=build(setup)
    with torch.no_grad():m.readout.weight.fill_(.01)
    out=m(seq_x=torch.tensor([[[.2,-.3]],[[-.4,.5]]]))
    r=owner.observed_prefix_loss(out[owner.LOGIT_KEY],out[owner.MARK_KEY],labels(),setup[0]['fit_statistics'],torch.ones((2,3),dtype=torch.bool))
    r['loss'].backward()
    assert m.backbone.seq_proj.weight.grad.abs().sum()>0 and m.backbone.entry_q_joint_in.weight.grad.abs().sum()>0
    assert m.readout.weight.grad.abs().sum()>0 and m.backbone.head_entry_action_q.weight.grad is None


# New conditional task tests use the existing synthetic native factory fixture.
def first_side_setup(setup,monkeypatch):
    args=copy.deepcopy(setup[0]);task=args['task_contract']
    task.update(model_function=owner.FIRST_SIDE_MODEL_FUNCTION,horizon_minutes=list(range(5,241,5)),nominal_batch_rows=96,
        meaning='P(first_UP_given_first_side_identifiable_by_H_and_issue_inputs)',
        ledger_task={'contract_sha256':'5'*64},ledger_certificate={'contract_sha256':'6'*64})
    args['task_contract']=seal(task);args['target_certificate']=seal({'task_contract_sha256':args['task_contract']['contract_sha256']})
    p=np.full(48,1/3,np.float64);factory=(np.log(p)-np.log1p(-p)).astype(np.float32).astype(np.float64)
    args['fit_statistics']=seal({'schema_version':owner.targets.FIRST_SIDE_SCHEMA+'_FIT_statistics','status':'QUALIFIED',
        'rows':6,'nominal_batch_rows':96,'horizon_minutes':list(range(5,241,5)),
        'known_counts':[6]*48,'UP_counts':[2]*48,'DOWN_counts':[4]*48,'global_known_first_cells':288,
        'probability_UP_float64':p.tolist(),'factory_logits_float32':factory.tolist(),
        'supervision_headers':{'first_UP':{'sha256':'7'*64},'first_side_known':{'sha256':'8'*64}},
        'horizon_class_or_utility_weights':False})
    monkeypatch.setattr(owner.targets,'require_first_side_model_data',lambda t,c,s:(copy.deepcopy(t),copy.deepcopy(c),copy.deepcopy(s)))
    return args,setup[1]


class TestFirstSideConditionalModel:
    def test_fresh_full_native_route_factory_output_and_frozen_membership(self,setup,monkeypatch):
        args,calls=first_side_setup(setup,monkeypatch);torch.manual_seed(73);model=owner.build_first_side_model(**args)
        out=model(seq_x=torch.tensor([[[.2,-.3]],[[-.4,.5]]]))
        assert calls==['unchanged_native_factory_stub']and model.readout.out_features==48
        assert model.readout.weight.count_nonzero()==0
        assert torch.equal(out[owner.FIRST_SIDE_LOGIT_KEY],model.first_side_initial_logits[None].expand(2,-1))
        assert out[owner.FIRST_SIDE_VALID_KEY].all()and set(out)=={owner.FIRST_SIDE_LOGIT_KEY,owner.FIRST_SIDE_VALID_KEY}
        spec=model.research_objective
        assert spec['backbone_geometry']=={'local':96,'M5':16,'M15':64,'H1':96,'H4':96,'D1':252}
        assert spec['timeframes']==['M5','M15','H1','H4','D1']and spec['global_known_first_cells']==288
        assert spec['new_own_INITIAL_required']and not spec['old_checkpoints_may_initialize_new_science']
        assert not spec['known_no_hit_is_FLAT']and not spec['unconditional_first_UP_probability']
        assert model.backbone.head_entry_action_q.weight.requires_grad is False
        with pytest.raises(ValueError,match='FEATURE_KEYS'):model(seq_x=torch.zeros(1,1,2),first_side_known=torch.ones(1,48))

    def test_new_metadata_gate_precedes_factory_and_preserves_normalizer(self,setup,monkeypatch):
        args,calls=first_side_setup(setup,monkeypatch);args['input_normalization']['fit_population']['issue_rows']+=1
        with pytest.raises(ValueError,match='FULL_TRAIN_POPULATION'):owner.build_first_side_model(**args)
        assert calls==[]
        args,calls=first_side_setup(setup,monkeypatch)
        def reject(*_):raise ValueError('UNQUALIFIED_FIRST_SIDE_DATA')
        monkeypatch.setattr(owner.targets,'require_first_side_model_data',reject)
        with pytest.raises(ValueError,match='UNQUALIFIED_FIRST_SIDE_DATA'):owner.build_first_side_model(**args)
        assert calls==[]

    def test_strict_restore_rejects_new_buffers_and_frozen_state(self,setup,monkeypatch):
        args,_=first_side_setup(setup,monkeypatch);model=owner.build_first_side_model(**args);state=copy.deepcopy(model.state_dict())
        model.load_state_dict(state)
        for key in('first_side_global_known_cells','backbone.head_entry_action_q.weight'):
            bad=copy.deepcopy(state);bad[key].view(-1)[0]+=1
            with pytest.raises(ValueError,match='IMMUTABLE'):model.load_state_dict(bad)
        with pytest.raises(ValueError,match='STRICT'):model.load_state_dict(state,strict=False)
        bad=copy.deepcopy(state);bad['readout.bias']=bad['readout.bias'][:-1]
        with pytest.raises(ValueError):model.load_state_dict(bad)

    def test_fixed_M_loss_tail_additivity_unknown_gradient_and_extremes(self,setup,monkeypatch):
        args,_=first_side_setup(setup,monkeypatch);stats=args['fit_statistics']
        known=torch.zeros((2,48),dtype=torch.bool);known[0,:2]=True;known[1,0]=True
        positive=torch.zeros_like(known);positive[0,0]=True
        z=torch.zeros((2,48),dtype=torch.float32,requires_grad=True)
        with torch.no_grad():z[~known]=float('nan')
        result=owner.first_side_loss(z,positive,known,stats);factor=(6/96)/288
        assert result['loss'].dtype==torch.float64 and result['fixed_all_issue_loss_scale']==factor
        assert torch.allclose(result['loss'],torch.tensor(3*math.log(2)*factor,dtype=torch.float64))
        parts=[owner.first_side_loss(z[i:i+1],positive[i:i+1],known[i:i+1],stats)['loss']for i in range(2)]
        assert torch.allclose(result['loss'],sum(parts))
        result['loss'].backward();assert z.grad[~known].count_nonzero()==0 and torch.isfinite(z.grad).all()
        assert z.grad[0,0]==-.5*factor and z.grad[1,0]==.5*factor
        extreme=z.detach().clone().requires_grad_()
        with torch.no_grad():extreme[known]=torch.where(positive[known],1000.,-1000.)
        stable=owner.first_side_loss(extreme,positive,known,stats);stable['loss'].backward()
        assert stable['batch_numerator']==0 and torch.isfinite(extreme.grad).all()

    def test_all_null_is_None_and_resealed_or_unknown_labels_fail_closed(self,setup,monkeypatch):
        args,_=first_side_setup(setup,monkeypatch);stats=args['fit_statistics']
        z=torch.full((1,48),float('nan'),dtype=torch.float32,requires_grad=True);mask=torch.zeros((1,48),dtype=torch.bool)
        result=owner.first_side_loss(z,mask,mask,stats)
        assert result['loss']is None and not result['optimizer_step_allowed']and result['all_null_batch']
        bad=copy.deepcopy(stats);bad['global_known_first_cells']+=1;bad=seal(bad)
        with pytest.raises(ValueError):owner.first_side_loss(z,mask,mask,bad)
        positive=mask.clone();positive[0,0]=True
        with pytest.raises(ValueError,match='UNKNOWN_LABEL_SENTINEL'):owner.first_side_loss(z,positive,mask,stats)
        with pytest.raises(ValueError):owner.first_side_loss(z.double(),mask,mask,stats)

    def test_attached_encoder_gradients_without_any_optimizer(self,setup,monkeypatch):
        args,_=first_side_setup(setup,monkeypatch);model=owner.build_first_side_model(**args)
        with torch.no_grad():model.readout.weight.fill_(.01)
        out=model(seq_x=torch.tensor([[[.2,-.3]],[[-.4,.5]]]))
        known=torch.ones((2,48),dtype=torch.bool);positive=torch.zeros_like(known);positive[0]=True
        owner.first_side_loss(out[owner.FIRST_SIDE_LOGIT_KEY],positive,known,args['fit_statistics'])['loss'].backward()
        assert model.backbone.seq_proj.weight.grad.abs().sum()>0
        assert model.backbone.entry_q_joint_in.weight.grad.abs().sum()>0
        assert model.readout.weight.grad.abs().sum()>0 and model.backbone.head_entry_action_q.weight.grad is None
