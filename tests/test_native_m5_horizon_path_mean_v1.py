"""Synthetic opt-in horizon head/loss tests; no genuine arrays/native backbone."""
import copy
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from gx1.models import native_m5_horizon_path_mean_v1 as owner
from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import CtxModelConfig


def _encoded(means):
    m=np.asarray(means,np.float64)
    latent=np.stack((m[:,0],m[:,1],np.sqrt(m[:,2]),np.sqrt(m[:,3]-m[:,2]),
                     m[:,4],np.sqrt(m[:,5]),np.sqrt(m[:,6]-m[:,5])),axis=1).astype(np.float32)
    decoded=latent.copy()
    decoded[:,2]=latent[:,2]*latent[:,2];decoded[:,3]=decoded[:,2]+latent[:,3]*latent[:,3]
    decoded[:,5]=latent[:,5]*latent[:,5];decoded[:,6]=decoded[:,5]+latent[:,6]*latent[:,6]
    return latent.astype(np.float64).tolist(),decoded.astype(np.float64).tolist()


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
        'input_normalization_sha256':'a'*64,'source_axes_sha256':'b'*64,
        'feature_provider_contract_sha256':'c'*64,'contract_sha256':'d'*64}
    norm={'contract_sha256':'a'*64,'execution_profile':copy.deepcopy(binding['execution_profile']),
        'source_axes_sha256':'b'*64,'feature_provider_contract_sha256':'c'*64,
        'fit_population':{'cutoff_ns':10,'issue_rows':6,'selected_issue_ns_sha256':'e'*64,
                         'selected_source_rows_sha256':'f'*64}}
    lead=[5,60,240];h=len(lead)
    task={'contract_sha256':'1'*64,'rows':6,'fit_cutoff_ns':10,'issue_ns_sha256':'e'*64,
        'source_rows_sha256':'f'*64,'coordinate_names':list(owner.targets.COORDINATE_NAMES),
        'horizon_minutes':lead,'nominal_batch_rows':4,'head_horizon_weights':[[1./(h*7)]*7 for _ in lead]}
    cert={**copy.deepcopy(task),'contract_sha256':'2'*64}
    means=[[-.25,.4,.0625,.3125,-.125,.25,.8125],
           [.5,.8,.125,.375,.2,.25,.8125],[-.75,.6,.25,.25,.3,.25,.25]]
    latent,decoded=_encoded(means)
    stats={'contract_sha256':'3'*64,'coordinate_names':list(owner.targets.COORDINATE_NAMES),
        'horizon_minutes':copy.deepcopy(lead),'fit_mean_atr_float64':means,
        'fit_rms_atr_float64':[[1.,.5,.25,.75,.5,.5,1.25]for _ in lead],
        'factory_latent_bias_float32':latent,'factory_decoded_mean_atr_float32':decoded,
        'known_counts':[[5]*7 for _ in lead],'unknown_counts':[[1]*7 for _ in lead]}
    architecture={'dropout':0.,'multi_tf_num_layers':1,'multi_tf_scale':1.,'specialist_num_layers':1,
        'specialist_fusion_scale':1.,'cross_family_fusion_scale':1.}
    monkeypatch.setattr(owner.reference.native,'require_native_bar_input_binding',lambda x:copy.deepcopy(x))
    monkeypatch.setattr(owner.reference.normalization,'require_native_m5_input_normalization_contract',lambda x:copy.deepcopy(x))
    monkeypatch.setattr(owner.targets,'require_model_data',lambda t,c,s:(copy.deepcopy(t),copy.deepcopy(c),copy.deepcopy(s)))
    monkeypatch.setattr(owner.reference.native,'EntryV10CtxHybridTransformer',TinyBackbone)
    calls=[]
    def factory(**kwargs):
        assert kwargs.pop('return_backbone_only')is True and kwargs.pop('device')=='cpu'
        assert set(kwargs)=={'input_normalization','input_binding','architecture'}
        calls.append('unchanged_native_backbone_factory_stub')
        return TinyBackbone(kwargs['input_normalization'],kwargs['input_binding'],kwargs['architecture'])
    monkeypatch.setattr(owner.reference.native,'build_native_bar_direction_model',factory)
    monkeypatch.setattr(owner.reference.native,'_native_bar_feature_keys',lambda _: {'seq_x'})
    return {'input_normalization':norm,'input_binding':binding,'architecture':architecture,
        'task_contract':task,'target_certificate':cert,'fit_statistics':stats,'device':'cpu'},calls


def _build(setup):
    torch.manual_seed(73)
    return owner.build_model(**setup[0])


def test_factory_full_geometry_horizon_order_and_exact_F32_initializer(setup):
    m=_build(setup);s=m.research_objective;args=setup[0]
    assert setup[1]==['unchanged_native_backbone_factory_stub']
    assert m.readout.in_features==128 and m.readout.out_features==3*7
    assert m.readout.weight.count_nonzero()==0
    assert torch.equal(owner.decode_latents(m.readout.bias.reshape(1,3,7))[0],
        torch.tensor(args['fit_statistics']['factory_decoded_mean_atr_float32'],dtype=torch.float32))
    assert s['backbone_geometry']=={'local':96,'M5':16,'M15':64,'H1':96,'H4':96,'D1':252}
    assert s['timeframes']==['M5','M15','H1','H4','D1']
    assert s['horizon_minutes']==[5,60,240]and s['factory_zero_MAE_gap_horizons']['240']==['UP','DOWN']
    assert s['forced_interhorizon_monotonicity']is s['old_checkpoints_may_initialize_new_science']is False
    assert s['GC_external_macro_M1_inputs']is s['training_admitted']is False
    assert m.m5_horizon_path_train_known_counts.dtype==torch.int64
    assert m.m5_horizon_path_head_weights.dtype==torch.float64
    assert m.backbone.head_entry_action_q.weight.requires_grad is False
    assert {name for name,_ in m.trainable_named_parameters()}=={
        'backbone.seq_proj.weight','backbone.seq_proj.bias','backbone.entry_q_joint_in.weight',
        'backbone.entry_q_joint_in.bias','readout.weight','readout.bias'}


def test_forward_shapes_horizon_axis_and_user_early_dip_later_rise_are_compatible(setup):
    m=_build(setup)
    with torch.no_grad():
        m.readout.bias[0]=-1.;m.readout.bias[7]=2.;m.readout.bias[14]=-.5
    out=m(seq_x=torch.tensor([[[.2,-.3]], [[-.4,.5]]]))
    assert set(out)=={owner.MEAN_KEY,owner.VALID_KEY}
    assert out[owner.MEAN_KEY].shape==(2,3,7)and out[owner.VALID_KEY].all()
    assert out[owner.MEAN_KEY][:,0,0].tolist()==[-1.,-1.]
    assert out[owner.MEAN_KEY][:,1,0].tolist()==[2.,2.]
    assert out[owner.MEAN_KEY][:,2,0].tolist()==[-.5,-.5]
    for lo,hi in((2,3),(5,6)):
        assert (out[owner.MEAN_KEY][...,lo]>=0).all()
        assert (out[owner.MEAN_KEY][...,hi]>=out[owner.MEAN_KEY][...,lo]).all()


@pytest.mark.parametrize('fault',['population','horizon_order','coordinate_order','RMS','global_unsupported',
    'head_weight_zero','nominal_zero','factory_decode','dynamic_M1_route','geometry'])
def test_factory_rejects_misbinding_before_any_real_backbone(setup,monkeypatch,fault):
    a=setup[0]
    if fault=='population':a['input_normalization']['fit_population']['issue_rows']+=1
    elif fault=='horizon_order':a['task_contract']['horizon_minutes']=[60,5,240]
    elif fault=='coordinate_order':a['task_contract']['coordinate_names'].reverse()
    elif fault=='RMS':a['fit_statistics']['fit_rms_atr_float64'][1][0]=0.
    elif fault=='global_unsupported':a['fit_statistics']['known_counts'][2][0]=0
    elif fault=='head_weight_zero':a['task_contract']['head_horizon_weights'][1][2]=0.
    elif fault=='nominal_zero':a['task_contract']['nominal_batch_rows']=0
    elif fault=='factory_decode':a['fit_statistics']['factory_decoded_mean_atr_float32'][0][0]+=.125
    else:
        original=owner.reference.native.build_native_bar_direction_model
        def wrong(**kwargs):
            b=original(**kwargs)
            if fault=='dynamic_M1_route':b.cfg.dynamic_m5_query_minutes=(5,10)
            else:b.cfg.m5_seq_len+=1
            return b
        monkeypatch.setattr(owner.reference.native,'build_native_bar_direction_model',wrong)
    with pytest.raises(ValueError):_build(setup)
    if fault not in('factory_decode','dynamic_M1_route','geometry'):assert setup[1]==[]


def test_target_owner_gate_precedes_factory(setup,monkeypatch):
    def rejected(*_):raise ValueError('UNQUALIFIED_NEW_TARGET')
    monkeypatch.setattr(owner.targets,'require_model_data',rejected)
    with pytest.raises(ValueError,match='UNQUALIFIED_NEW_TARGET'):_build(setup)
    assert setup[1]==[]


def test_decode_matches_old_decoder_per_horizon_and_does_not_force_interhorizon_order():
    z=torch.tensor([[[-2.,-.5,-.2,-.7,-.8,-.6,.3],[3.,-4.,0.,0.,2.,0.,0.]]],requires_grad=True)
    p=owner.decode_latents(z)
    assert torch.equal(p.reshape(-1,7),owner.decoder.decode_latents(z.reshape(-1,7)))
    assert p[0,0,0]<0<p[0,1,0]
    p.sum().backward();assert torch.isfinite(z.grad).all()


def _loss_args(prediction,mask,*,fit_rows=10,nominal=3,counts=None):
    h=prediction.shape[1]
    truth=prediction.detach().to(torch.float64)+1.;truth[~mask]=float('nan')
    return dict(prediction_atr=prediction,target_atr=truth,target_known=mask,
        fit_rms_atr=torch.ones(h,7,dtype=torch.float64),
        train_known_counts=torch.full((h,7),fit_rows,dtype=torch.int64)if counts is None else counts,
        fit_rows=fit_rows,nominal_batch_rows=nominal,
        head_horizon_weights=torch.full((h,7),1./(h*7),dtype=torch.float64))


@pytest.mark.parametrize('pattern',['short_only','terminal_only','mixed','all_null'])
def test_partial_null_heads_use_other_heads_and_unknown_heads_have_zero_direct_gradient(pattern):
    head=nn.Linear(3,14)
    with torch.no_grad():head.weight.fill_(.02);head.bias.fill_(.5)
    x=torch.tensor([[.2,.3,.4],[.7,.1,.5],[.4,.2,.8]])
    z=head(x).reshape(3,2,7);z.retain_grad();p=owner.decode_latents(z)
    mask=torch.zeros(3,2,7,dtype=torch.bool)
    if pattern=='short_only':mask[:,0]=True
    elif pattern=='terminal_only':mask[:,0,0]=True
    elif pattern=='mixed':mask[:2,0]=True;mask[2,1]=True
    r=owner.masked_mse(**_loss_args(p,mask))
    assert (r['loss']is None)==(pattern=='all_null')
    assert r['optimizer_step_allowed']==(pattern!='all_null')
    assert r['all_null_batch']==(pattern=='all_null')
    objective=r['loss']if r['loss']is not None else r['loss_sums'].sum()
    objective.backward()
    assert torch.equal(z.grad[...,0]==0,~mask[...,0])
    for h in range(2):
        if not mask[:,h].any():assert torch.equal(head.weight.grad[h*7:(h+1)*7],torch.zeros_like(head.weight.grad[h*7:(h+1)*7]))
    assert torch.isfinite(z.grad).all()
    if pattern=='terminal_only':assert torch.equal(z.grad[...,1:],torch.zeros_like(z.grad[...,1:]))


def test_fixed_denominators_do_not_renormalize_to_present_short_heads():
    p=owner.decode_latents(torch.ones(2,2,7)).requires_grad_()
    mask=torch.zeros(2,2,7,dtype=torch.bool);mask[:,0]=True
    a=_loss_args(p,mask,fit_rows=10,nominal=2)
    a['fit_rms_atr'].fill_(2.);a['head_horizon_weights'].fill_(1./16)
    r=owner.masked_mse(**a)
    assert r['loss'].item()==7./64
    assert r['known_counts']==((2,)*7,(0,)*7)


def test_split_batches_and_partial_tail_have_additive_SSE_counts_and_fixed_loss():
    p=owner.decode_latents(torch.ones(4,2,7)).requires_grad_()
    mask=torch.ones(4,2,7,dtype=torch.bool);mask[:3,1]=False
    counts=torch.tensor([[4]*7,[1]*7],dtype=torch.int64)
    a=_loss_args(p,mask,fit_rows=4,nominal=4,counts=counts);a['head_horizon_weights'].fill_(1./16)
    whole=owner.masked_mse(**a)
    pieces=[]
    for take in(slice(0,3),slice(3,4)):
        piece={k:(v[take]if k in('prediction_atr','target_atr','target_known')else v)for k,v in a.items()}
        pieces.append(owner.masked_mse(**piece))
    torch.testing.assert_close(sum(v['loss']for v in pieces),whole['loss'],rtol=0,atol=0)
    torch.testing.assert_close(sum(v['raw_squared_sums']for v in pieces),whole['raw_squared_sums'],rtol=0,atol=0)
    assert pieces[0]['known_counts']==((3,)*7,(0,)*7)
    assert pieces[1]['known_counts']==((1,)*7,(1,)*7)
    assert pieces[0]['loss'].item()<pieces[1]['loss'].item()
    assert whole['known_counts']==((4,)*7,(1,)*7)


def test_original_F64_truth_precision_preserved():
    p=owner.decode_latents(torch.ones(2,2,7)).requires_grad_();mask=torch.ones_like(p,dtype=torch.bool)
    a=_loss_args(p,mask,fit_rows=2,nominal=2);a['target_atr']=p.detach().to(torch.float64)
    a['target_atr'][0,0,0]+=2.**-30
    r=owner.masked_mse(**a);assert r['raw_squared_sums'][0,0].item()==2.**-60
    r['loss'].backward();assert p.grad[0,0,0]!=0


@pytest.mark.parametrize('fault',['target_F32','mask_int','RMS_zero','RMS_F32','counts_zero','counts_float',
    'weights_zero','weights_nan','known_nan','negative_lower','inverted_pair','nominal_zero'])
def test_loss_rejects_invalid_frozen_scale_domain_or_support(fault):
    p=owner.decode_latents(torch.ones(2,2,7));mask=torch.ones_like(p,dtype=torch.bool)
    a=_loss_args(p,mask,nominal=2)
    if fault=='target_F32':a['target_atr']=a['target_atr'].to(torch.float32)
    elif fault=='mask_int':a['target_known']=mask.to(torch.int8)
    elif fault=='RMS_zero':a['fit_rms_atr'][1,0]=0
    elif fault=='RMS_F32':a['fit_rms_atr']=a['fit_rms_atr'].to(torch.float32)
    elif fault=='counts_zero':a['train_known_counts'][1,0]=0
    elif fault=='counts_float':a['train_known_counts']=a['train_known_counts'].double()
    elif fault=='weights_zero':a['head_horizon_weights'][1,0]=0
    elif fault=='weights_nan':a['head_horizon_weights'][1,0]=float('nan')
    elif fault=='known_nan':a['target_atr'][0,1,0]=float('nan')
    elif fault=='negative_lower':a['target_atr'][0,1,2]=-.1
    elif fault=='inverted_pair':a['target_atr'][0,1,3]=0.
    else:a['nominal_batch_rows']=0
    with pytest.raises(ValueError,match='NATIVE_M5_HORIZON_PATH_MEAN_LOSS_'):owner.masked_mse(**a)


@pytest.mark.parametrize('fault',['identity','frozen','missing','shape','nonfinite'])
def test_strict_restore_rejects_old_or_misbound_state_before_parameter_copy(setup,fault):
    m=_build(setup);incoming=copy.deepcopy(m.state_dict());before=copy.deepcopy(m.state_dict())
    incoming['readout.weight'].add_(1.)
    if fault=='identity':incoming['m5_horizon_path_horizon_minutes'][1]=55
    elif fault=='frozen':incoming['backbone.head_entry_action_q.weight'].add_(1.)
    elif fault=='missing':incoming.pop('m5_horizon_path_model_sha256')
    elif fault=='shape':incoming['readout.bias']=incoming['readout.bias'][:7]
    else:incoming['readout.bias'][0]=float('nan')
    with pytest.raises(ValueError):m.load_state_dict(incoming)
    assert all(torch.equal(m.state_dict()[k],v)for k,v in before.items())


def test_same_identity_strict_restore_and_fixed_loss_buffers_are_preserved(setup):
    a=_build(setup);b=_build(setup);state=copy.deepcopy(a.state_dict());state['readout.weight'].add_(.125)
    b.load_state_dict(state);assert torch.equal(b.readout.weight,state['readout.weight'])
    for kwargs in({'strict':False},{'assign':True}):
        with pytest.raises(ValueError):b.load_state_dict(state,**kwargs)
    b.m5_horizon_path_head_weights[0,0]+=1.
    with pytest.raises(ValueError):b.trainable_named_parameters()


def test_working_48_horizon_grid_is_explicit_and_preserves_all_heads(setup):
    a=setup[0];lead=list(range(5,241,5));h=len(lead)
    for doc in(a['task_contract'],a['target_certificate'],a['fit_statistics']):
        doc['horizon_minutes']=lead.copy()
    a['task_contract']['head_horizon_weights']=[[1./(h*7)]*7 for _ in lead]
    for key in('fit_mean_atr_float64','fit_rms_atr_float64','factory_latent_bias_float32',
               'factory_decoded_mean_atr_float32','known_counts','unknown_counts'):
        row=copy.deepcopy(a['fit_statistics'][key][0]);a['fit_statistics'][key]=[copy.deepcopy(row)for _ in lead]
    m=_build(setup);assert m.readout.out_features==336
    out=m(seq_x=torch.tensor([[[.2,-.3]]]))
    assert out[owner.MEAN_KEY].shape==(1,48,7)
    assert m.research_objective['horizon_minutes']==lead


def test_short_horizon_loss_backpropagates_through_existing_attached_representation(setup):
    m=_build(setup)
    with torch.no_grad():m.readout.weight.fill_(.02)
    prediction=m(seq_x=torch.tensor([[[.2,-.3]], [[-.4,.5]]]))[owner.MEAN_KEY]
    mask=torch.zeros_like(prediction,dtype=torch.bool);mask[:,0]=True
    truth=prediction.detach().to(torch.float64)+1.;truth[~mask]=float('nan')
    spec=m.research_objective
    result=owner.masked_mse(prediction,truth,mask,m.m5_horizon_path_fit_rms_atr,
        m.m5_horizon_path_train_known_counts,fit_rows=spec['FIT_rows'],
        nominal_batch_rows=spec['nominal_batch_rows'],head_horizon_weights=m.m5_horizon_path_head_weights)
    result['loss'].backward()
    assert m.backbone.seq_proj.weight.grad.abs().sum()>0
    assert m.backbone.entry_q_joint_in.weight.grad.abs().sum()>0
    assert torch.equal(m.readout.weight.grad[7:],torch.zeros_like(m.readout.weight.grad[7:]))
    assert m.backbone.head_entry_action_q.weight.grad is None
