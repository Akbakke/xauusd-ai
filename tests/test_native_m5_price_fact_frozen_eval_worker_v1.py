"""CPU-only fake contexts and strict proofs; no genuine payload/model execution."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_frozen_eval_v1 as worker
from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as contract
from tests.test_native_m5_dynamic_frozen_dev_v1 import _restore_fixture


def _initial(rows=3):
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    shapes={**{key:(5,)for key in study.JOINT_OUTPUT_KEYS[:3]},'joint_path_mean_atr':(5,7),
        'joint_path_prediction_valid':(5,7),**{key:shape for key,shape in zip(study.DIRECTION_PATH_KEYS,objective._DIRECTION_PATH_SHAPES)},
        **{key:(288,)for key in worker.PRICE_KEYS}}
    measured={key:np.broadcast_to(np.zeros(shape,np.bool_ if key=='joint_path_prediction_valid'else np.float32),(rows,*shape))
              for key,shape in shapes.items()}
    proof={'TRAIN_rows':354550,'reference_rows':rows,'actual_archive_arrays':16,
        'TRAIN_issue_ns_sha256':'1'*64,'TRAIN_source_rows_sha256':'2'*64,
        'all_original_TRAIN_rows_and_constants_verified':True,'CPU_reconstruction_used_as_REFERENCE':False,
        'trained_model_used_as_REFERENCE':False,'actual_F32_constants_sha256':{key:worker.digest(np.ascontiguousarray(v[0]))for key,v in measured.items()}}
    docs={'price_fact_task_contract':{'issue_ns_sha256':'1'*64,'source_rows_sha256':'2'*64}}
    return measured,proof,docs


def test_actual16_INITIAL_proof_and14_F32_model_constants_required_before_NN(monkeypatch):
    measured,proof,docs=_initial()
    monkeypatch.setattr(worker,'_MAIN_WORKER',SimpleNamespace(_price_initial_constants=lambda *_:(measured,proof)))
    values,auth=worker.price_fact_dev_initial_reference({},docs,{'rows':3},{})
    assert set(values)==set(measured)and len(values)==14 and auth['actual_archive_arrays']==16
    assert auth['DEV_rows']==3 and auth['reference_origin'].endswith('_DEV')


@pytest.mark.parametrize('fault',['old13','TRAIN_axis','trained_REFERENCE','F64_price','nonconstant_price'])
def test_old_or_reconstructed_INITIAL_is_rejected(monkeypatch,fault):
    measured,proof,docs=_initial()
    if fault=='old13':proof['actual_archive_arrays']=13
    elif fault=='TRAIN_axis':proof['TRAIN_issue_ns_sha256']='3'*64
    elif fault=='trained_REFERENCE':proof['trained_model_used_as_REFERENCE']=True
    elif fault=='F64_price':measured['net_price_mean_bps']=measured['net_price_mean_bps'].astype(np.float64)
    else:
        value=measured['net_price_mean_bps'].copy();value[-1,287]=1.;measured['net_price_mean_bps']=value
    monkeypatch.setattr(worker,'_MAIN_WORKER',SimpleNamespace(_price_initial_constants=lambda *_:(measured,proof)))
    with pytest.raises(RuntimeError):worker.price_fact_dev_initial_reference({},docs,{'rows':3},{})


def _restore(monkeypatch):
    import torch
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit.native_m5_full_direction_study_v1 import _qualification_outside

    values=_restore_fixture(monkeypatch)
    model,checkpoint,_,docs,_,_,train=values
    trajectory=checkpoint['trajectory']
    monkeypatch.setattr(worker,'_MAIN_WORKER',SimpleNamespace(_price_training_trajectory=lambda p,names:trajectory if names==['weight']else None))
    monkeypatch.setattr(study,'_outside',_qualification_outside)
    model.backbone=torch.nn.Module()
    projection=torch.tensor([2,0],dtype=torch.long)
    model.backbone.register_buffer('entry_signal_projection_idx',projection,persistent=False)
    model.backbone.register_buffer('projection_alias',projection,persistent=False)
    profile=torch.tensor([0.,1.],dtype=torch.float32)
    model.backbone.register_buffer('frozen_profile',profile)
    model.backbone.register_buffer('frozen_profile_alias',profile)
    model.backbone.register_buffer('factory_profile_alias',profile,persistent=False)
    model.backbone_alias=model.backbone
    checkpoint['model_state'].update({key:value.detach().clone() for key,value in model.state_dict().items()
        if key.startswith(('backbone.','backbone_alias.'))})
    docs['checkpoint_receipt']={'proof':train.checkpoint_proof(checkpoint),'outside':study._outside(model)}
    return values


def test_new_model_full10_restore_copies_only_model_and_keeps_DEV_runtime_RNG(monkeypatch):
    import torch
    model,checkpoint,plan,docs,seen,runtime,train=_restore(monkeypatch)
    rng=torch.get_rng_state().clone();proof=train.checkpoint_proof(checkpoint)
    projection=model.backbone.entry_signal_projection_idx
    profile=model.backbone.frozen_profile
    assert all(key.split('.')[-1] not in {'entry_signal_projection_idx','projection_alias','factory_profile_alias'}
        for key in checkpoint['model_state'])
    auth=worker._price_fact_dev_restore(model,checkpoint,plan,docs)
    assert model.copies==1 and model.weight.item()==5.
    assert model.backbone_alias is model.backbone
    assert model.backbone.entry_signal_projection_idx is model.backbone.projection_alias is projection
    assert model.backbone.frozen_profile is model.backbone.factory_profile_alias is profile
    assert seen==[({'SCI':True},runtime)]and torch.equal(rng,torch.get_rng_state())
    assert train.checkpoint_proof(checkpoint)==proof
    assert auth['all10_authenticated_before_copy']is auth['all10_preserved_after_copy']is True
    assert auth['optimizer_constructed_or_restored']is auth['checkpoint_RNG_restored']is False


@pytest.mark.parametrize('component',sorted(worker.FULL10))
def test_every_corrupted_full10_component_fails_before_copy(monkeypatch,component):
    model,checkpoint,plan,docs,*_=_restore(monkeypatch)
    checkpoint[component]={'corrupted':True}
    with pytest.raises((RuntimeError,ValueError,KeyError,TypeError)):
        worker._price_fact_dev_restore(model,checkpoint,plan,docs)
    assert model.copies==0


def test_resealed_immutable_buffer_mismatch_still_fails_before_copy(monkeypatch):
    model,checkpoint,plan,docs,*tail=_restore(monkeypatch);train=tail[-1]
    checkpoint['model_state']['dynamic_prior_fitted'].logical_not_()
    docs['checkpoint_receipt']['proof']=train.checkpoint_proof(checkpoint)
    with pytest.raises(RuntimeError,match='IMMUTABLE_IDENTITY'):
        worker._price_fact_dev_restore(model,checkpoint,plan,docs)
    assert model.copies==0


@pytest.mark.parametrize(('fault','reason'),[
    ('missing_persistent_alias','STRICT7250_STATE_KEYS'),
    ('injected_factory_index','STRICT7250_STATE_KEYS'),
    ('changed_persistent_alias_bit','IMMUTABLE_IDENTITY'),
    ('changed_factory_index','FACTORY_OUTSIDE_BEFORE_COPY'),
])
def test_restore_checks_registered_buffer_persistence_and_exact_factory_bytes_before_copy(monkeypatch,fault,reason):
    model,checkpoint,plan,docs,*tail=_restore(monkeypatch);train=tail[-1]
    if fault=='missing_persistent_alias':
        del checkpoint['model_state']['backbone_alias.frozen_profile_alias']
    elif fault=='injected_factory_index':
        checkpoint['model_state']['backbone.entry_signal_projection_idx']=model.backbone.entry_signal_projection_idx.clone()
    elif fault=='changed_persistent_alias_bit':
        # Positive and negative zero compare equal as values, but have different stored bytes.
        checkpoint['model_state']['backbone_alias.frozen_profile_alias'][0]=-0.
    else:
        model.backbone.entry_signal_projection_idx[0]=1
    docs['checkpoint_receipt']['proof']=train.checkpoint_proof(checkpoint)
    with pytest.raises(RuntimeError,match=reason):
        worker._price_fact_dev_restore(model,checkpoint,plan,docs)
    assert model.copies==0


@pytest.mark.parametrize(('mutation','reason'),[
    ('alias_object','BUFFER_ALIAS_IDENTITY_AFTER_COPY'),
    ('alias_storage','BUFFER_ALIAS_IDENTITY_AFTER_COPY'),
    ('factory_values','MODEL_FUNCTION_ONLY_FULL10_RNG_MODES_OUTSIDE'),
])
def test_restore_fails_if_strict_copy_mutates_registered_factory_buffers(monkeypatch,mutation,reason):
    model,checkpoint,plan,docs,*_=_restore(monkeypatch)
    load=model.load_state_dict
    def mutated(value,**kwargs):
        result=load(value,**kwargs)
        projection=model.backbone.entry_signal_projection_idx
        if mutation=='alias_object':
            model.backbone.projection_alias=projection.clone()
        elif mutation=='alias_storage':
            projection.set_(projection.clone())
        else:
            projection[0]=1
        return result
    monkeypatch.setattr(model,'load_state_dict',mutated)
    with pytest.raises(RuntimeError,match=reason):
        worker._price_fact_dev_restore(model,checkpoint,plan,docs)
    assert model.copies==1


def test_same_full_prefix_6024_two_chunk_projection_preserves_independent_price_points_and40_targets(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.contracts import market_state_native_m5_targets_v1 as target
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.contracts import native_m5_price_fact_targets_v1 as price_targets
    n=6024;tick=300_000_000_000
    issue=np.concatenate((contract.LOWER_NS+np.delete(np.arange(n-1,dtype=np.int64),100)*tick,np.asarray([contract.UPPER_NS-2*tick,contract.UPPER_NS-tick],np.int64)))
    full=np.concatenate((np.asarray([contract.LOWER_NS-2*tick,contract.LOWER_NS-tick]),issue))
    tape=SimpleNamespace(issue_ns=full,source_row=np.arange(n+2,dtype=np.int64),cutoff_ns=contract.UPPER_NS,
        ohlc=np.repeat((2000.+np.arange(n+2,dtype=np.float64))[:,None],4,axis=1));fsm=object()
    monkeypatch.setattr(price_targets,'NativeM5Targets',SimpleNamespace)
    price_calls=[];actual_price_project=price_targets.project_price_fact_targets
    def quotes(value,query,**kw):
        assert value is tape and kw=={'fold_upper_ns':contract.UPPER_NS,'max_rows':4096}
        price_calls.append(len(query));return actual_price_project(value,query,**kw)
    monkeypatch.setattr(price_targets,'project_price_fact_targets',quotes)
    seen={'build_rows':[],'project_rows':[],'validate_rows':[],'legacy_mask_rows':[]}
    monkeypatch.setattr(worker,'_load_provider',lambda *_:object());monkeypatch.setattr(worker,'_load_tape',lambda *_:tape)
    def prefix(value,cutoff):assert value is tape and cutoff==contract.UPPER_NS;return value
    monkeypatch.setattr(study,'_dynamic_train_prefix',prefix);monkeypatch.setattr(worker,'_qualify_provider',lambda *_:{'qualified':True})
    def build(value,**kw):
        assert value is tape and value.issue_ns[0]<contract.LOWER_NS;seen['build_rows'].append(kw['max_rows']);return fsm
    monkeypatch.setattr(target,'build_dynamic_transition_tape',build)
    def project(value,state,query,**kw):
        left=sum(seen['project_rows']);assert value is tape and state is fsm
        assert kw=={'fold_upper_ns':contract.UPPER_NS,'max_rows':4096} and np.array_equal(query,issue[left:left+len(query)])
        seen['project_rows'].append(len(query));rows=len(query)
        out={key:(np.full(target._direction_path_shape(key,rows),np.nan,dtype=dtype) if key=='increment_move_price'
            else np.full(target._direction_path_shape(key,rows),-1,dtype=dtype) if dtype=='<i8'
            else np.zeros(target._direction_path_shape(key,rows),dtype=dtype))for key,dtype in target.DIRECTION_PATH_ARRAY_DTYPES.items()}
        source=np.searchsorted(full,query);out['issue_ns']=query.copy();out['source_rows']=tape.source_row[source].copy()
        endpoint=query[:,None]+np.asarray(target.DIRECTION_PATH_STATE_HORIZONS,np.int64)[None]*60_000_000_000
        at=np.searchsorted(full,endpoint);safe=np.minimum(at,len(full)-1);known=(endpoint<contract.UPPER_NS)&(at<len(full))&(full[safe]==endpoint)
        out['endpoint_source_rows'][known]=tape.source_row[safe[known]]
        out['state_activity_known'][:]=known[:,None,:];out['state_direction_known'][:]=known[:,None,:]
        out['state_up'][:]=known[:,None,:]&((safe%2)==1)[:,None,:]
        out['issue_direction_known'][:]=True;out['current_direction_known'][:]=True;out['current_activity_known'][:]=True
        out['current_up'][:]=((source%2)==1)[:,None]
        out['risk_known_through_ns'][:]=np.minimum(query[:,None]+1440*60_000_000_000,contract.UPPER_NS-tick)
        previous=endpoint-tick;prev=np.searchsorted(full,previous);psafe=np.minimum(prev,len(full)-1)
        raw_known=known&(prev<len(full))&(full[psafe]==previous)
        out['increment_known'][:]=raw_known;out['increment_sign'][raw_known]=1;out['increment_move_price'][raw_known]=1.
        current=np.searchsorted(full,query-tick);csafe=np.minimum(current,len(full)-1);current_known=(current<len(full))&(full[csafe]==query-tick)
        out['current_increment_known'][:]=current_known;out['current_increment_sign'][current_known]=1
        return out
    monkeypatch.setattr(target,'project_direction_path_targets',project)
    state={'issue_ns':issue,**{key:np.zeros((n,5),np.int64 if key in('target_start_ns','validity_ns')else bool)for key in contract.STATE_KEYS if key!='issue_ns'}}
    tape.gather_fully_future_state=lambda query,**kw:state;tape.gather_issue_path=lambda query,**kw:{}
    legacy={'issue_ns':issue,'source_rows':tape.source_row[2:],'state_truth':state,'target_atr':np.full((n,5,7),np.nan),
        'target_mask':np.zeros((n,5,7),bool),'target_available_ns':np.full((n,5,7),-1,np.int64)}
    monkeypatch.setattr(worker,'price_fact_dev_legacy_projection',lambda *_:legacy)
    original_validator=objective._direction_path_truth
    def validate(chunk,**kw):
        seen['validate_rows'].append(kw['rows']);assert kw['rows']<=4096 and kw['fold_upper_ns']==contract.UPPER_NS
        return original_validator(chunk,**kw)
    monkeypatch.setattr(objective,'_direction_path_truth',validate)
    def masks(chunk,**kw):
        seen['legacy_mask_rows'].append(kw['rows']);assert kw['rows']<=4096 and kw['observation_role']=='DEV'
        assert len(chunk['issue_ns'])==kw['rows'];return{}
    monkeypatch.setattr(objective,'_joint_state_path_masks',masks);saved={};certificates=[]
    def publish_targets(root,name,arrays):
        assert root==tmp_path and name=='DEV_JUNE_TARGETS.npz';saved.update(arrays)
        return {'arrays':{'path':'/targets.npz','sha256':'0'*64},'array_headers':{k:{'shape':list(v.shape),'dtype':v.dtype.str,'sha256':'0'*64}for k,v in arrays.items()}}
    monkeypatch.setattr(study,'_publish_direction_path_npz',publish_targets)
    monkeypatch.setattr(worker,'_publish_target_npz',lambda *_:pytest.fail('legacy BytesIO publisher must not run'),raising=False)
    monkeypatch.setattr(worker,'publish',lambda r,n,v:certificates.append(v)or{'path':'/cert.json','sha256':'1'*64})
    docs={'normalization':{},'input_binding':{},'direction_path_task_contract':{'target_contract':target.direction_path_target_contract()},
        'price_fact_task_contract':{},'price_fact_fit_statistics':{},'fit_statistics':{},'direction_path_fit_statistics':{},
        'task_contract':{'observation_contracts':{'DEV':{}},'target_names':[str(i)for i in range(35)]}}
    plan={'inputs':{'native_manifest':{'path':'/manifest','sha256':'2'*64},'raw_tape':{'path':'/raw.npz','sha256':'3'*64}}}
    counts=dict.fromkeys(contract.role_limits(),0);ctx,_=worker._price_fact_dev_context(plan,docs,counts,tmp_path)
    assert seen=={'build_rows':[6026],'project_rows':[4096,1928],'validate_rows':[4096,1928],'legacy_mask_rows':[4096,1928]}
    assert ctx['rows']==6024 and len(saved)==40 and counts['dynamic_tape_builds']==1 and counts['direction_path_projection_calls']==2
    assert counts['target_arrays_readback']==40
    assert all(counts[key]==1 for key in ('target_prepublication_validations','target_archive_writes','target_archive_readbacks'))
    assert np.array_equal(saved['issue_ns'],issue) and np.array_equal(saved['source_rows'],tape.source_row[2:])
    assert saved['increment_known'][4095,0] and saved['increment_known'][4096,0]
    assert np.array_equal(saved['current_up'][4095:4097,0],(tape.source_row[4097:4099]%2)==1)
    assert saved['increment_known'][-2,0] and not saved['increment_known'][-2,1]
    assert not saved['increment_known'][-1].any() and np.isnan(saved['increment_move_price'][-1]).all()
    assert not saved['state_activity_known'][-1].any() and not saved['state_direction_known'][-1].any()
    assert certificates[0]['TRAIN_state_tape_extended_or_imputed']is False and certificates[0]['raw_arrays_decoded']==64
    assert np.isnan(saved['target_atr']).all()and not saved['target_mask'].any()
    assert price_calls==[4096,1928]and counts['price_fact_projection_calls']==2
    assert ctx['price_truth']['net_price_known'][98,2]and not saved['increment_known'][98,2]
    assert not ctx['price_truth']['net_price_known'][98,1]
    assert ctx['price_truth']['net_price_known'][-2,0]and not ctx['price_truth']['net_price_known'][-2,1]
    assert not ctx['price_truth']['net_price_known'][-1].any()
    assert np.isnan(ctx['price_truth']['net_change_bps'][-1]).all()
    assert np.array_equal(saved['issue_close_price'],tape.ohlc[2:,3])
    assert certificates[0]['price_known_independent_of_FSM_ATR']is True
    assert certificates[0]['observed_endpoint_survives_missing_interior_bar']is True
    assert not any(value.flags.writeable for value in ctx['price_truth'].values())



def test_scores_keep_old4_and_add_independent_primary_price_with_three_actual_writer_roles(monkeypatch,tmp_path):
    from gx1.audit import native_m5_price_fact_evidence_v1 as evidence
    from gx1.audit import native_m5_price_path_research_v1 as io_owner
    old_quality={'auxiliary':True};old_storage={'complete_reference_TF_raw_packets':18}
    monkeypatch.setattr(worker.base,'_direction_path_dev_scores',lambda *a,**kw:{'current_phase_quality':old_quality,
        'report_storage':old_storage,'frozen_TRAIN_global_M':100})
    published=[]
    monkeypatch.setattr(io_owner,'publish_json',lambda root,name,packet:published.append(name)or{'path':str(root/name),'sha256':'0'*64})
    price_truth={'net_price_known':np.ones((2,288),bool)};direction={'state_direction_known':np.zeros((2,5,288),bool)}
    def scorer(**kw):
        assert kw['price_truth']is price_truth and kw['direction_truth']is direction and kw['chunk_rows']==4096
        assert set(kw['model_output'])==set(kw['initial_output'])==set(worker.PRICE_KEYS)
        for name in('model','own_INITIAL_F32','frozen_TRAIN_F64'):kw['panel_writer'](name,{'all288':True})
        return {'current_phase_quality':{'primary_price':True}}
    monkeypatch.setattr(evidence,'price_fact_score_sums',scorer)
    prediction={key:np.zeros((2,288),np.float32)for key in worker.PRICE_KEYS}
    docs={'price_fact_task_contract':{},'price_fact_fit_statistics':{'global_TRAIN_M':120},
        'direction_path_fit_statistics':{'global_TRAIN_M':100}}
    report=worker._price_fact_dev_scores(prediction,prediction,{'price_truth':price_truth,'direction_truth':direction},docs,root=tmp_path)
    assert set(published)==set(contract.PRICE_REPORT_NAMES.values())and len(published)==3
    assert report['current_phase_quality']=={'primary_price':True}and report['auxiliary_direction_quality']==old_quality
    assert report['report_storage']is old_storage and report['price_report_storage']['complete_reference_packets']==3
    assert report['frozen_TRAIN_global_M']==120 and report['frozen_TRAIN_base_full_day_M']==100


def test_fake_readout_keeps63_B96_forwards_and_publishes_all16_raw_arrays(monkeypatch,tmp_path):
    import torch
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as study
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.models import native_m5_low_adverse_mean_v1 as model_owner
    n=6024;measured,proof,docs=_initial(n)
    issue=contract.LOWER_NS+np.arange(n,dtype=np.int64)*300_000_000_000
    ctx={'rows':n,'target':{'issue_ns':issue,'source_rows':np.arange(n,dtype=np.int64)}}
    monkeypatch.setattr(worker,'_price_fact_dev_context',lambda *a:(ctx,{'input_qualification':{'synthetic':True}}))
    model=torch.nn.Linear(1,1);spec={'synthetic7250':True};model.research_objective=spec
    calls=[]
    def forward(value,context,take,counts):
        assert value is model and context is ctx and 0<len(take)<=96
        calls.append(len(take))
        worker._count(counts,'NN_forwards');worker._count(counts,'provider_packet_gathers');worker._count(counts,'forward_rows',len(take))
        return {key:torch.zeros((len(take),*value.shape[1:]),dtype=torch.bool if key=='joint_path_prediction_valid'else torch.float32)
                for key,value in measured.items()}
    monkeypatch.setattr(worker,'_MAIN_WORKER',SimpleNamespace(
        _price_initial_constants=lambda *a:(measured,proof),_build_price_model=lambda *a:model,_price_forward=forward))
    monkeypatch.setattr(core,'future_cuda_seed_and_runtime',lambda *_:None)
    monkeypatch.setattr(core,'require_checkpoint_parent_stopped',lambda *_:None)
    checkpoint={'path':str(tmp_path/'FINAL003694.pt'),'sha256':'0'*64}
    monkeypatch.setattr(worker,'ref',lambda path:checkpoint)
    monkeypatch.setattr(torch,'load',lambda *a,**kw:{'synthetic_checkpoint':True})
    monkeypatch.setattr(worker,'_price_fact_dev_restore',lambda *a:{'all10_authenticated_before_copy':True})
    monkeypatch.setattr(study,'_state',lambda value:{'modes':{key:part.training for key,part in value.named_modules()}})
    monkeypatch.setattr(study,'_outside',lambda *_:{'unchanged':True})
    def project(out,*,chunk_rows):
        assert chunk_rows==96
        size=len(out['net_price_mean_bps'])
        return {key:torch.zeros((size,5),dtype=torch.float64 if key=='first_turn_logits'else torch.float32)
                for key in study.DYNAMIC_KEYS}
    monkeypatch.setattr(model_owner,'native_direction_path_projection',project)
    def scores(prediction,initial,context,documents,*,root):
        assert len(prediction)==16 and set(prediction)-{'issue_ns','source_rows'}==set(measured)
        assert context is ctx and root==tmp_path
        return {'report_storage':{'complete_reference_TF_raw_packets':18},'price_report_storage':{'complete_reference_packets':3}}
    monkeypatch.setattr(worker,'_price_fact_dev_scores',scores)
    saved={}
    def publish_npz(root,name,arrays):
        assert name=='DEV_JUNE.npz';saved.update(arrays)
        return {'arrays':{'path':str(root/name),'sha256':'0'*64},
            'array_headers':{key:{'shape':list(value.shape),'dtype':value.dtype.str,'sha256':'0'*64}for key,value in arrays.items()}}
    monkeypatch.setattr(study,'_publish_direction_path_npz',publish_npz)
    published=[]
    monkeypatch.setattr(worker,'publish',lambda root,name,value:published.append(name)or{'path':str(root/name),'sha256':'0'*64})
    docs['checkpoint_receipt']={'parent_process':{'synthetic':True}}
    plan={'inputs':{'checkpoint':checkpoint,'initial_plan':{'path':'/synthetic/INITIAL_PLAN.json','sha256':'1'*64},
        'initial_result':{'path':'/synthetic/INITIAL_RESULT.json','sha256':'2'*64},
        'initial_prediction':{'path':'/synthetic/INITIAL.npz','sha256':'3'*64}},'metadata':{'model_contract':spec}}
    counts=dict.fromkeys(contract.role_limits(),0)
    report=worker._price_fact_dev_inference(plan,tmp_path,docs,counts)
    assert calls==[96]*62+[72]and counts['NN_forwards']==counts['native_projection_calls']==63
    assert counts['forward_rows']==counts['DEV_rows']==6024 and counts['score_calls']==5
    assert counts['prediction_arrays_readback']==16 and len(saved)==16
    assert all(saved[key].shape==(6024,288)and saved[key].dtype==np.float32 for key in worker.PRICE_KEYS)
    assert report['prediction']['array_headers']['net_price_mean_bps']['shape']==[6024,288]
    assert all(counts[key]==0 for key in contract.ZERO_WORK)
    assert report['native20_projection']['state_query_indices'][-1]==287
    assert model.training is True and set(published)=={'INITIAL_REFERENCE_AUTHENTICATION.json','CHECKPOINT_AUTHENTICATION.json','INPUT_QUALIFICATION.json','DEV_JUNE_SCORE.json'}


def test_matched_readout_reuses_the_june_axes_and_reference_for_two_frozen_arms(monkeypatch,tmp_path):
    plan={'name':contract.MATCHED_NAME,'inputs':{
        'initial_plan':'initial-plan','initial_result':'initial-result','initial_prediction':'initial-prediction',
        'checkpoint':'control','ablation_checkpoint':'ablation',
        'ablation_scientific_plan':'ablation-plan','ablation_scientific_result':'ablation-result',
        'ablation_scientific_terminal':'ablation-terminal','ablation_checkpoint_receipt':'ablation-receipt'}}
    docs={'checkpoint_receipt':{'marker':'control'},'ablation_checkpoint_receipt':{'marker':'ablation'}}
    ctx={'rows':6024}
    initial={'fixed':True}
    observations=[]
    monkeypatch.setattr(worker,'_price_fact_dev_context',lambda *a:(ctx,{'input_qualification':{}}))
    monkeypatch.setattr(worker,'price_fact_dev_initial_reference',lambda *a:(initial,{}))

    def arm(plan,root,docs,counts,context,reference,*,observe):
        assert observe and context is ctx and reference is initial
        role=plan['inputs']['checkpoint']
        assert docs['checkpoint_receipt']['marker']==role
        observations.append((role,root.name))
        return {'name':role},role

    def compare(control,ablation,context):
        assert (control,ablation)==('control','ablation') and context is ctx
        return {'matched':True}

    monkeypatch.setattr(worker,'_price_fact_dev_arm',arm)
    monkeypatch.setattr(worker,'_matched_price_comparison',compare)
    monkeypatch.setattr(worker,'publish',lambda root,name,value:value)
    counts=dict.fromkeys(contract.role_limits(matched=True),0)
    report=worker._price_fact_dev_inference(plan,tmp_path,docs,counts)
    assert observations==[('control',tmp_path.name),('ablation',contract.ABLATION_OUTPUT_DIR)]
    assert report['matched_ablation']=={'name':'ablation'}
    assert report['matched_comparison']=={'matched':True}
    assert counts['DEV_rows']==6024


def test_matched_price_comparison_uses_shared_known_support_and_within_month_pairs():
    from copy import deepcopy

    def packet(nll,up):
        return {'direction_known_count':5,'class_counts_down_zero_up':[3,0,2],
            'confusion_true_by_prediction_with_unresolved':[[0,0,up,0],[0,0,0,0],[0,0,0,0]],
            'ternary_NLL':nll,'ternary_Brier':.5,'MSE_over_TRAIN_RMS_squared':1.,'accuracy':.4}

    def rank(auc,pairs):
        return {'within_month_positive_negative_pairs':pairs,'AUC_status':'KNOWN_BOTH_CLASSES' if pairs else 'UNKNOWN_SINGLE_CLASS',
            'class_counts_DOWN_EXACT_ZERO_UP':[3,0,2] if pairs else [0,0,2],'unknown_count':0,
            'scores':{'net_price_up_logit':{'AUC':auc}}}

    before={'primary':{'model':{'all_price_known':packet(.70,5)},'own_INITIAL_F32':{'all_price_known':packet(.69,5)},
        'frozen_TRAIN_F64':{'all_price_known':packet(.69,5)}},
        'rank':{'5':rank(.51,6),'10':rank(None,0)},'supported_primary_price_gain':False,
        'gates':{'local_post_attention_by_family':{'session_regime_encoder':.8}}}
    after=deepcopy(before)
    after['primary']['model']['all_price_known']=packet(.68,3)
    after['rank']['5']=rank(.52,6)
    after['gates']['local_post_attention_by_family']['session_regime_encoder']=.6
    ctx={'rows':2,'price_truth':{'issue_ns':np.array([1,2]),'source_rows':np.array([3,4]),
        'net_price_known':np.array([[True],[False]])}}
    report=worker._matched_price_comparison(before,after,ctx)
    assert report['lower_UP_prediction_share'] and report['price_NLL_below_control_and_both_priors']
    assert report['calendar_rank']['pair_weighted_delta_across_leads']==pytest.approx(.01)
    assert report['calendar_rank']['per_lead']['10']['AUC_delta'] is None
    assert report['gates']['session_regime_local_weight_delta']==pytest.approx(-.2)
    after['rank']['5']['within_month_positive_negative_pairs']=4
    with pytest.raises(RuntimeError,match='IDENTICAL_RANK_SUPPORT'):
        worker._matched_price_comparison(before,after,ctx)


@pytest.mark.parametrize('fault',[None,'certificate_ref','array_ref','source_manifest','raw_tape','cutoff','TEST_rows'])
def test_frozen_dev_authenticates_the_directly_published_train_certificate(fault):
    from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_SCHEMA

    ref=lambda name:{'path':'/synthetic/'+name,'sha256':'1'*64}
    inputs={'price_fact_target_certificate':ref('CERTIFICATE.json'),
        'native_manifest':ref('NATIVE_MANIFEST.json'),'raw_tape':ref('RAW.npz')}
    outputs={'price_fact_target_certificate':inputs['price_fact_target_certificate'],
        'price_fact_target_arrays':ref('PRICE_TARGETS.npz')}
    axes={'rows':354550,'lower_ns':1609459200000000000,'fit_cutoff_ns':1767225600000000000,
        'issue_ns_sha256':'2'*64,'source_rows_sha256':'3'*64}
    task={**axes,'target_contract':{'contract_sha256':'4'*64},'array_headers':{'known':{'dtype':'|b1'}},
        'source_refs':{**outputs,'native_source':inputs['native_manifest']}}
    certificate={**axes,'schema_version':PRICE_FACT_SCHEMA+'_target_certificate',
        'target_contract':task['target_contract'],'array_headers':task['array_headers'],
        'target_arrays':outputs['price_fact_target_arrays'],'source_manifest':inputs['native_manifest'],
        'raw_tape':inputs['raw_tape'],'known_price_mask_independent_of_FSM_ATR_segments':True,
        'interior_gap_does_not_erase_known_endpoint':True,'future_target_metadata_as_forward_input':False,
        'input_normalization_refit':False,'M1_used':False,'TEST_rows':0,'FSM_ATR_builds':0,'base_statistics_refits':0}
    if fault is None:
        assert 'contract_sha256' not in certificate
        worker._require_price_fact_source_certificate(certificate,task,inputs,outputs)
        return
    if fault=='certificate_ref':
        inputs['price_fact_target_certificate']=ref('OTHER_CERTIFICATE.json')
    elif fault=='array_ref':
        certificate['target_arrays']=ref('OTHER_TARGETS.npz')
    elif fault in ('source_manifest','raw_tape'):
        certificate[fault]=ref('OTHER_SOURCE')
    elif fault=='cutoff':
        certificate['fit_cutoff_ns']+=300_000_000_000
    else:
        certificate['TEST_rows']=1
    with pytest.raises(RuntimeError,match='BOUND_TRAIN_TARGET_CERTIFICATE'):
        worker._require_price_fact_source_certificate(certificate,task,inputs,outputs)



@pytest.mark.parametrize(('matched','label','fault'),[
    (True,'SOURCE',None),(False,'SOURCE',None),(False,'FINAL',None),
    (False,'FINAL','archive_digest'),(True,'SOURCE','writer'),(False,'FINAL','required_member'),
    (False,'SOURCE','wrong_pair_path'),(False,'FINAL','wrong_authority'),(True,'SOURCE','mac_receipt'),
])
def test_matched_local_archives_authenticate_exact_physical_bytes_and_bound_members(
        monkeypatch,tmp_path,matched,label,fault):
    import json
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution

    monkeypatch.setattr(execution,'EVIDENCE',tmp_path)
    monkeypatch.setattr(worker,'EVIDENCE',tmp_path)
    name=contract.MATCHED_NAME if matched else contract.MATCHED_CANDIDATE_NAME
    def metadata(name,value):
        path=tmp_path/name
        path.write_text(json.dumps(value),encoding='utf-8')
        return worker.ref(path)
    writer_path=tmp_path/('writer002.py' if matched else 'writer001.py')
    writer_path.write_text('# Synthetic archive writer owner',encoding='utf-8')
    writer=worker.ref(writer_path)
    binding=metadata(name+'_PLAN.json',{})
    scope=metadata(name+'_SOURCE_SCOPE.json',{})
    backup_operator=metadata('OPERATOR.json',{})
    q={'source_commit':'a'*40,'scope_authorization':scope,
       'storage_scope':contract.MATCHED_STORAGE_SCOPE,'local_archive_operator':writer,
       'private_operators':{'backup_operator':backup_operator,'local_archive_operator':writer}}
    qref=metadata(name+'_SOURCE_QUALIFICATION.json',q)
    plan={'name':name,'role':contract.ROLE if matched else 'scientific',
        'model_function':contract.MODEL_FUNCTION,'source_commit':q['source_commit'],
        'source_qualification':qref,'inputs':{'scope_authorization':scope}}
    authority={'schema_version':('gx1_price_fact_aux0_matched_dev_physical_backup_v1' if matched
        else 'gx1_price_fact_scientific_physical_backup_v1'),'name':name,'run_id':name,
        'execution_plan':scope if fault=='wrong_authority' else binding,
        'source_qualification':qref,'source_commit':q['source_commit'],
        'scope_authorization':scope,'role':plan['role'],'model_function':plan['model_function'],
        'backup_operator':backup_operator,'storage_scope':q['storage_scope'],'local_archive_operator':writer}
    authority_ref=metadata(name+'_BACKUP_PLAN.json',authority)
    prefix=name+'_'+label
    manifest={'run_id':name,'label':label,'plan':authority_ref,'files':[binding]}
    manifest_ref=metadata(prefix+'_MANIFEST.json',manifest)
    archive=tmp_path/(prefix+'_ARCHIVE.tar.gz')
    archive.write_bytes(b'Opaque synthetic archive bytes')
    receipt={'schema_version':execution.LOCAL_ARCHIVE_RECEIPT_SCHEMA,'storage_scope':q['storage_scope'],
        'fsync':True,'independent_member_readback':True,'separate_mac_disk':fault=='mac_receipt',
        'F_FULLFSYNC':False,'outbound_transfer':False,'run_id':name,'label':label,'plan':authority_ref,
        'manifest_sha256':manifest_ref['sha256'],'members_verified':1,'archive_path':str(archive),
        'archive_bytes':archive.stat().st_size,
        'archive_sha256':'1'*64 if fault=='archive_digest' else worker.ref(archive)['sha256'],
        'archive_operator':backup_operator if fault=='writer' else writer}
    receipt_name='wrong_RECEIPT.json' if fault=='wrong_pair_path' else prefix+'_RECEIPT.json'
    pair={'manifest':manifest_ref,'receipt':metadata(receipt_name,receipt)}
    required=[scope if fault=='required_member' else binding]
    if fault is None:
        assert worker._local_archive_members(pair,plan,binding,q,writer,label=label,required=required)==manifest
    else:
        with pytest.raises((RuntimeError,ValueError),match='ARCHIVE'):
            worker._local_archive_members(pair,plan,binding,q,writer,label=label,required=required)


def test_matched_local_pairs_must_match_the_closed_scientific_gate():
    name=contract.MATCHED_CANDIDATE_NAME
    source={'manifest':'s-manifest','receipt':'s-receipt'}
    final={'manifest':'f-manifest','receipt':'f-receipt'}
    candidate=dict(plan='plan',result='result',terminal='terminal')
    docs={'scope_authorization':{'ablation_scientific':candidate},
        'ablation_scientific_plan':{'source_qualification':'q'}}
    plan={'existing_input_physical_backup':{'candidate_SCI_SOURCE':source,'candidate_SCI_FINAL':final}}
    gate={**candidate,'status':'COMPLETE_REVIEWED_FINAL_VERIFIED',
        'SOURCE_backup_verified':True,'FINAL_backup_verified':True,'source_qualification':'q',
        'SOURCE_backup':source,'FINAL_manifest':final['manifest'],'FINAL_receipt':final['receipt'],
        'claimed_invocations':1,'completed_invocations':1,'remaining_invocations':0}
    gate.update(dict.fromkeys(('execution_authorized','training_authorized','scientific_fit_authorized',
        'TEST_authorized','relaunch_authorized'),False))
    policy={name.lower():gate}
    worker._require_ablation_closed_gate(policy,plan,docs)
    gate['FINAL_receipt']='replacement'
    with pytest.raises(RuntimeError,match='CLOSED_PRESERVED_SCI005_PARENT'):
        worker._require_ablation_closed_gate(policy,plan,docs)
