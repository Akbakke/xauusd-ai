"""Small CPU mechanics and direct-math checks; no genuine data/model or CUDA."""
import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from gx1.audit import native_m5_first_hit_opportunity_study_v1 as owner
from gx1.contracts import native_m5_first_hit_opportunity_execution_v1 as execution
from gx1.contracts import market_state_ta_integrated_objective_v1 as objective


# Actual immutable_math_owners string-map ABI from signed TRAIN scope d349ffa1.
DYNAMIC_MATH_OWNERS = {'gx1/contracts/market_state_native_m5_targets_v1.py': 'dd501928af3c0ef35e25e1a377eedd3b735a065fcd7a5911896a6abae012d605', 'gx1/contracts/market_state_ta_integrated_objective_v1.py': '01d3be6ce5d865f61d87bb0120b46a6825c15ca25f1a29f15d400bfca0171c31', 'gx1/contracts/native_m5_low_adverse_targets_v1.py': '24d9412d5299a89c8dfb2a24f9e1c10b3eac2efb0fe56145f13906c8ba6aeb25', 'gx1/models/native_m5_low_adverse_mean_v1.py': '838aa01859e77208205bfae835de9469378d9d321ba89b374dd88620704b5163'}

def ref(name):return {'path':'/synthetic/'+name,'sha256':'a'*64}


def plan_case(role='warm',batches=3694):
    stats={'global_TRAIN_M':14925463,'prior_fit_status':{k:['FITTED']*5 for k in owner.DYNAMIC_KEYS}}
    stats['prior_fit_status'][owner.DYNAMIC_KEYS[1]][4]='UNFITTED_uniform_pseudocount_reference'
    task={'issue_ns_sha256':'i','source_rows_sha256':'s'}
    spec={'contract_sha256':'model','dynamic_task_contract':task,'dynamic_fit_statistics':stats}
    inputs={k:ref(k+('.npz'if k in('feature_archive','target_arrays','dynamic_target_arrays','initial_prediction')else'.json'))
        for k in execution.DYNAMIC_TRAINING_CORE_INPUTS}
    inputs.update(scope_authorization=execution.DYNAMIC_TRAINING_SCOPE,data_scope_authorization=owner.DYNAMIC_SCOPE)
    return {'schema_version':execution.DYNAMIC_TRAINING_SCHEMA,'kind':execution.DYNAMIC_MODEL_FUNCTION,
        'model_function':execution.DYNAMIC_MODEL_FUNCTION,'role':role,'name':execution.DYNAMIC_TRAINING_NAMES[role],
        'stage':execution.DYNAMIC_TRAINING_NAMES[role].lower(),'inputs':inputs,'recipe':copy.deepcopy(execution.RECIPE),
        'architecture':{'test_only':True},
        'source_owners':{'worker':'a'*64},'metadata':{'model_contract':spec,'runtime':{'library_versions':{},'gpu':{}},
            'batch_support':{'batches':batches,'tail_rows':22,'any_known_by_batch':[True]*batches}}}


def truth_case(n=8):
    # both quiet/down, both quiet/up, both active/down, both active/up,
    # A-only, D-only down, D-only up, entirely unknown. Event is independent.
    active=np.asarray([0,0,1,1,1,0,0,0],bool)[:n]
    ak=np.asarray([1,1,1,1,1,0,0,0],bool)[:n]
    dk=np.asarray([1,1,1,1,0,1,1,0],bool)[:n]
    direction=np.asarray([-1,1,-1,1,0,-1,1,0],np.int8)[:n]
    tk=np.arange(n)!=n-1;turn=(np.arange(n)%2==1)&tk
    repeat=lambda a:np.broadcast_to(a[:,None],(n,5)).copy()
    return {'state_activity':repeat(active),'state_activity_known':repeat(ak),'state_direction':repeat(direction),
        'state_direction_known':repeat(dk),'first_turn':repeat(turn),'first_turn_known':repeat(tk)}


@pytest.mark.parametrize('role',['warm','cold','scientific'])
def test_dynamic_schedule_uses_first_last_only_for_mechanics_and_full_chronology_for_SCI(role):
    plan=plan_case(role);schedule=owner._dynamic_training_schedule(plan)
    assert schedule['passes']==1 and schedule['tail_rows']==22
    assert schedule['qualification_batch_order']==([]if role=='scientific'else[0,3693])
    assert schedule['logical_batches']==(3694 if role=='scientific'else 2)
    assert schedule['scope'].startswith('one_complete_chronological'if role=='scientific'else'first_and_last')
    assert plan['recipe']==execution.RECIPE


def test_pure_trajectory_is_same_for_WARM_COLD_and_binds_complete70_metadata():
    warm=plan_case('warm');cold=plan_case('cold');names=['body.weight','head.weight']
    value=owner._dynamic_training_trajectory(warm,names)
    assert value==owner._dynamic_training_trajectory(cold,names)
    assert value['frozen_TRAIN_M']==14925463 and value['dynamic_prior_fit_status'][owner.DYNAMIC_KEYS[1]][4].startswith('UNFITTED')
    assert value['data_refs']['initial_prediction']==warm['inputs']['initial_prediction']
    assert value['data_refs']['dynamic_target_arrays']==warm['inputs']['dynamic_target_arrays']
    assert value['schema_version']==execution.DYNAMIC_TRAINING_SCHEMA+'_trajectory'
    names.append('later')
    assert value['optimizer_parameter_names']==['body.weight','head.weight']
    with pytest.raises(ValueError):owner._dynamic_training_trajectory(warm,['duplicate','duplicate'])


@pytest.mark.parametrize('extreme',[False,True])
def test_independent_coarsened_D_only_oracle_all4_groups_and_zero_offmask(extreme):
    truth=truth_case();n=8;scale=(354550/96)/14925463
    values=np.linspace(-2.7,3.1,n*5,dtype=np.float32).reshape(n,5)
    if extreme:values=np.where(np.arange(n*5).reshape(n,5)%2,80.,-80.).astype(np.float32)
    out={k:torch.tensor(values+np.float32(j*.17),requires_grad=True)for j,k in enumerate(owner.DYNAMIC_KEYS)}
    packet=objective.dynamic_transition_loss_sums(model_output=out,dynamic_truth=truth)
    gradients=torch.autograd.grad(packet['numerator']*scale,tuple(out.values()))
    expected,masks=owner._dynamic_direct_oracle(out,truth,scale=scale)
    for actual,wanted,mask in zip(gradients,expected,masks):
        assert bool(torch.isfinite(actual).all())and bool((actual[~mask]==0).all())
        bound=8*torch.finfo(torch.float32).eps*wanted.abs().clamp_min(scale)
        assert bool(((actual.to(torch.float64)-wanted).abs()<=bound).all())
    # Both D-only classes supervise the mixture's activity and both mode roots.
    assert all(bool(mask[5:7].all())for mask in masks[:3])
    assert bool((gradients[0][7]==0).all())


def test_new_combined_loss_context_uses_newM_while_old35_scalers_are_unchanged():
    model=SimpleNamespace(joint_fit_rms_atr=object(),joint_known_counts=object(),joint_state_known_counts=object())
    ctx={'statistics':{'global_TRAIN_M':100},'dynamic_statistics':{'global_TRAIN_M':14925463},'rows':354550,
        'task':{'fit_cutoff_ns':10,'observation_contracts':{}},'dynamic_task':{'x':'dynamic'}}
    value=owner._dynamic_loss_context(model,ctx)
    assert value['train_M']==14925463 and value['fit_rms_atr']is model.joint_fit_rms_atr
    assert value['train_known_counts']is model.joint_known_counts and value['fit_rows']==354550


def test_dynamic_training_context_decodes_authentic_INITIAL11_once_and_preserves_axis(monkeypatch):
    from gx1.audit import native_m5_full_direction_study_v1 as old
    n=3;axis=np.arange(n,dtype=np.int64);target={'issue_ns':axis,'source_rows':axis+4}
    arrays={**target,**{k:np.zeros((n,5,7)if k in owner.JOINT_OUTPUT_KEYS[3:]else(n,5),
        bool if k==owner.JOINT_OUTPUT_KEYS[-1]else np.float32)for k in owner.JOINT_OUTPUT_KEYS+owner.DYNAMIC_KEYS}}
    ctx={'rows':n,'target':target,'provider':object(),'dynamic':True};plan=plan_case()
    docs={'initial_result':{'readout':{'prediction':{'array_headers':{}}}}};opened=[]
    monkeypatch.setattr(owner,'_dynamic_context',lambda *a:ctx)
    monkeypatch.setattr(old,'decode_npz',lambda ref,headers:(opened.append(ref)or arrays))
    counts={'initial_prediction_archive_decodes':0,'initial_prediction_arrays_decoded':0}
    actual=owner._dynamic_training_context(plan,docs,counts)
    assert opened==[plan['inputs']['initial_prediction']]and actual['provider']is ctx['provider']
    assert actual['initial_reference']is arrays and all(not a.flags.writeable for a in arrays.values())
    assert counts=={'initial_prediction_archive_decodes':1,'initial_prediction_arrays_decoded':11}
    wrong={**arrays,'source_rows':axis+5};monkeypatch.setattr(old,'decode_npz',lambda *a:wrong)
    with pytest.raises(ValueError,match='DYNAMIC_INITIAL_REFERENCE_ACTUAL_ALL_ISSUE_AXIS'):
        owner._dynamic_training_context(plan,docs,counts)


@pytest.mark.parametrize('admitted',[False,True])
@pytest.mark.parametrize('role',['warm','cold','scientific'])
def test_dynamic_optimizer_gate_opens_only_training_flags_for_exact_role(monkeypatch,role,admitted):
    plan=plan_case(role);binding=ref('PLAN.json');qref=ref('Q.json');op=ref('worker.py')
    plan.update(source_qualification=qref,operator=op,source_commit='head')
    gate={'status':'ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED','plan':binding,'source_qualification':qref,
        'execution_authorized':admitted,'training_authorized':admitted,
        'bounded_optimizer_updates_authorized':admitted and role!='scientific','scientific_fit_authorized':admitted and role=='scientific',
        'TEST_authorized':False,'relaunch_authorized':False,'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,
        'remaining_invocations':int(admitted),'SOURCE_backup_verified':admitted,'SOURCE_backup':{}}
    node={'scope_authorization':execution.DYNAMIC_TRAINING_SCOPE,'source_preparation_authorized':True,'source_qualification':qref,
        'jobs':{role:{'stage':plan['stage'],'plan':binding}}}
    work={'dynamic_state_transition_work':{'training_campaign':node},'active_stage':plan['stage'],
        'active_plan':binding,'prepared_plan':None}
    policy={k:admitted if k in('training_enabled','native_training_enabled')else False for k in owner.FLAGS}
    policy.update(current_work={'direction_low_adverse_work':work});policy[plan['stage']]=gate
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','scope_authorization':execution.DYNAMIC_TRAINING_SCOPE,
        'source_commit':'head','operator':op,'source_owner_scopes':{execution.DYNAMIC_TRAINING_SCHEMA:plan['source_owners']}}
    monkeypatch.setattr(owner.base,'read',lambda *a:q);calls=[]
    monkeypatch.setattr(owner.previous,'_physical_backups',lambda *a:calls.append(a))
    monkeypatch.setattr(owner,'_dynamic_receipt_refs',lambda *a:[])
    owner._dynamic_training_gate(policy,plan,binding,admitted=admitted)
    assert bool(calls)==admitted
    policy['full_epoch_training_allowed']=True
    with pytest.raises(ValueError,match='DYNAMIC_TRAINING_ROLE_GLOBAL_FLAGS'):
        owner._dynamic_training_gate(policy,plan,binding,admitted=admitted)


def test_trained_readout_uses_saved_INITIAL_not_model_itself_and_no_factory_assert(monkeypatch,tmp_path):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.audit import native_m5_full_direction_study_v1 as old
    n=3;axis=np.arange(n,dtype=np.int64);model=torch.nn.Linear(1,1)
    reference={k:np.zeros((n,5,7)if k in owner.JOINT_OUTPUT_KEYS[3:]else(n,5),
        bool if k==owner.JOINT_OUTPUT_KEYS[-1]else np.float32)for k in owner.JOINT_OUTPUT_KEYS+owner.DYNAMIC_KEYS}
    outputs={k:torch.ones_like(torch.from_numpy(v))for k,v in reference.items()}
    ctx={'rows':n,'target':{'issue_ns':axis,'source_rows':axis},'initial_reference':reference,
        'dynamic_statistics':{'prior_probability_float64':{k:[.5]*5 for k in owner.DYNAMIC_KEYS},
            'global_TRAIN_M':14925463,'prior_fit_status':{k:['FITTED']*5 for k in owner.DYNAMIC_KEYS}},
        'task':{'fit_cutoff_ns':10},'dynamic_task':{'target_contract':{}},'dynamic_truth':{}}
    initial={'readout':{'base_joint50_metrics':{'references':{'model_F32':{'initial':True}}},
        'dynamic_metrics':{'references':{'model':{'initial':True}}},'prediction':{'arrays':ref('INITIAL.npz')}}}
    captured={}
    monkeypatch.setattr(owner,'_state',lambda *a:{'modes':{'':False}});monkeypatch.setattr(owner,'_outside',lambda *a:{})
    monkeypatch.setattr(owner,'_forward',lambda *a:outputs)
    monkeypatch.setattr(owner,'_dynamic_base_scores',lambda *a:{'references':{'own_INITIAL_F32':{'initial':True}}})
    monkeypatch.setattr(owner,'_dynamic_full_TRAIN_objective_scores',lambda *a:{'global_TRAIN_M':14925463})
    def score(**kwargs):
        captured.update(kwargs)
        assert np.all(kwargs['model_output'][owner.DYNAMIC_KEYS[0]]==1)
        assert np.all(kwargs['reference_outputs']['own_INITIAL_F32'][owner.DYNAMIC_KEYS[0]]==0)
        return {'references':{'own_INITIAL_F32':{'initial':True}}}
    monkeypatch.setattr(evidence,'dynamic_transition_score_sums',score)
    monkeypatch.setattr(old,'_publish_qualification_npz',lambda root,name,pred:{'arrays':ref(name)})
    counts={k:0 for k in('score_calls','prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations')}
    report=owner._dynamic_trained_readout(model,ctx,counts,tmp_path,initial,ref('INITIAL_RESULT.json'))
    assert report['factory_output_equality_required']is False and report['all_TRAIN_issues_scored']is True
    assert report['prediction']['arrays']['path'].endswith('TRAIN_FINAL.npz')and counts['score_calls']==4
    assert captured['train_support_status']==ctx['dynamic_statistics']['prior_fit_status']


def test_SCI_uses_fresh_factory_and_chronological_steps_without_loading_weights(monkeypatch,tmp_path):
    from gx1.models import native_m5_low_adverse_mean_v1 as model_owner
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit import native_future_state_training_v1 as train
    plan=plan_case('scientific',batches=2);plan['metadata']['batch_support']['tail_rows']=2
    n=98;axis=np.arange(n,dtype=np.int64);ctx={'dynamic':True,'joint':True,'rows':n,'target':{'issue_ns':axis,'source_rows':axis},
        'normalization':{},'input_binding':{},'dynamic_statistics':plan['metadata']['model_contract']['dynamic_fit_statistics']}
    class Model(torch.nn.Module):
        def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.ones(1));self.research_objective=plan['metadata']['model_contract']
        def trainable_parameters(self):return [self.weight]
        def trainable_named_parameters(self):return [('weight',self.weight)]
    created=[]
    def build(**kwargs):created.append(kwargs);return Model()
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':plan['metadata']['model_contract'],
        'factory_state':{'modes':{'':True}},'outside':{},'optimizer_parameter_names':['weight']}
    docs={k:{}for k in('task_contract','target_certificate','fit_statistics','dynamic_task_contract','dynamic_fit_statistics')}
    docs['initial_result']={'factory':factory}
    counts=dict.fromkeys(('model_constructions','optimizer_constructions','model_fits','optimizer_updates'),0)
    monkeypatch.setattr(owner,'_context',lambda *a:ctx);monkeypatch.setattr(core,'future_cuda_seed_and_runtime',lambda *a:{})
    monkeypatch.setattr(model_owner,'build_dynamic_transition_model',build)
    monkeypatch.setattr(owner,'_state',lambda *a:{'modes':{'':True}});monkeypatch.setattr(owner,'_outside',lambda *a:{})
    monkeypatch.setattr(owner,'_dynamic_loss_context',lambda *a:{})
    monkeypatch.setattr(torch,'load',lambda *a,**k:pytest.fail('SCI loaded INITIAL/WARM/checkpoint weights'))
    visited=[]
    def step(model,optimizer,ctx,take,counts,**kwargs):
        visited.append((kwargs['logical'],kwargs['canonical'],take.tolist()));counts['optimizer_updates']+=1
        return {'logical_index':kwargs['logical'],'canonical_batch':kwargs['canonical'],'rows':len(take)}
    monkeypatch.setattr(owner,'training_step',step)
    monkeypatch.setattr(owner.previous,'_checkpoint',lambda *a,**k:{'receipt_document':{}})
    monkeypatch.setattr(train,'release_phase_allocator_cache',lambda *a,**k:None)
    monkeypatch.setattr(owner,'_training_readout',lambda *a,**k:{'matched':True})
    result=owner._execute_training(plan,ref('SCI_PLAN.json'),tmp_path,docs,counts)
    assert len(created)==1 and created[0]['dynamic_fit_statistics']==docs['dynamic_fit_statistics']
    assert visited==[(0,0,list(range(96))),(1,1,[96,97])]
    assert result['old_weights_loaded']is False and result['one_epoch_completed']is True
    assert set(result['checkpoints'])=={'FINAL000002'}and result['TRAIN_FINAL']=={'matched':True}


def test_TRAIN_source_scope_is_distinct_from_authenticated_DATA_scope():
    plan=plan_case();plan['architecture']={'x':1}
    plan['source_owners'].update({'gx1/audit/native_future_state_training_v1.py':'a'*64,
        'gx1/audit/qualify_native_m5_full_gc_direction_v1.py':'a'*64})
    scope={'schema':execution.DYNAMIC_TRAINING_SCHEMA,'model_function':execution.DYNAMIC_MODEL_FUNCTION,
        'roles':['warm','cold','scientific'],'names':execution.DYNAMIC_TRAINING_NAMES,'data_scope_authorization':owner.DYNAMIC_SCOPE,
        'source_preparation_authorized':True,'recipe':plan['recipe'],'architecture':plan['architecture'],'immutable_math_owners':copy.deepcopy(DYNAMIC_MATH_OWNERS),
        **dict.fromkeys(('execution_authorized','genuine_payload_reads_authorized','genuine_native_model_or_optimizer_work_authorized','training_authorized','TEST_authorized'),False)}
    plan['source_owners'].update(DYNAMIC_MATH_OWNERS)
    owner._dynamic_training_scope(plan,scope)
    key=next(iter(DYNAMIC_MATH_OWNERS));plan['source_owners'][key]='0'*64
    with pytest.raises(ValueError,match='DYNAMIC_TRAINING_EXPLICIT_SOURCE_SCOPE'):owner._dynamic_training_scope(plan,scope)
    plan['source_owners'][key]=DYNAMIC_MATH_OWNERS[key]
    plan['inputs']['scope_authorization']=owner.DYNAMIC_SCOPE
    with pytest.raises(ValueError,match='DYNAMIC_TRAINING_EXPLICIT_SOURCE_SCOPE'):owner._dynamic_training_scope(plan,scope)


def test_diagnostic_sparse_TRAIN_cohort_is_separate_from_chronological_SCI_order(monkeypatch):
    n=120;shape=(n,5);ak=np.ones(shape,bool);a=np.ones(shape,bool);dk=ak.copy();tk=ak.copy()
    a[100,0]=False;targetmask=np.ones((n,5,7),bool);targetmask[:,4,6]=False;targetmask[110,4,6]=True
    ctx={'rows':n,'dynamic_truth':{},'dynamic_task':{},'target':{'state_truth':{},'target_mask':targetmask},
        'task':{'timeframes':['M5','M15','H1','H4','D1'],'fit_cutoff_ns':999,'observation_contracts':{}}}
    # Use an explicit closure; the diagnostic may visit a late supported root,
    # whereas the optimizer still starts with canonical batch zero.
    monkeypatch.setattr(objective,'_dynamic_full_truth',lambda *_:(ak,a,dk,np.ones(shape,bool),tk,np.zeros(shape,bool)))
    monkeypatch.setattr(objective,'_joint_state_path_masks',lambda *a,**k:{key:ak for key in('A','C','S')})
    take,unsupported=owner._dynamic_probe_indices(ctx)
    assert len(take)==96 and 100 in take and 110 in take
    assert owner.DYNAMIC_KEYS[1]+':D1'in unsupported
    plan=plan_case('scientific')
    assert owner._dynamic_training_schedule(plan)['qualification_batch_order']==[]
    assert np.array_equal(take,np.sort(take))


def test_training_step_routes_dynamic_before_old_joint_with_fixed_new_M(monkeypatch):
    model=torch.nn.Linear(1,1);model.trainable_parameters=lambda:list(model.parameters())
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    before=model.weight.detach().clone();counts=dict.fromkeys(('backward_calls','optimizer_updates','all_null_batches','logical_batches_consumed'),0)
    monkeypatch.setattr(owner,'_forward',lambda *a:{})
    monkeypatch.setattr(owner,'_joint_components',lambda *a:pytest.fail('dynamic70 used old50 objective'))
    monkeypatch.setattr(owner,'_dynamic_components',lambda *a:{'loss':model.weight.square().sum(),
        'optimizer_step_allowed':True,'all_null_batch':False})
    monkeypatch.setattr(owner,'_dynamic_step_sums',lambda *a:{'frozen_TRAIN_M':14925463})
    record=owner.training_step(model,optimizer,{'dynamic':True,'joint':True},np.arange(2),counts,logical=0,canonical=0)
    assert counts['optimizer_updates']==counts['backward_calls']==counts['logical_batches_consumed']==1
    assert record['frozen_TRAIN_M']==14925463 and not torch.equal(model.weight,before)
    assert all(p.grad is None for p in model.parameters())


def test_full70_readout_uses_newM_and_retains_all_old50_sums():
    names=('model_F32','own_INITIAL_F32','frozen_TRAIN_F64')
    base={'references':{name:{'numerator':30.,'denominator':20}for name in names}}
    panel={tf:{'state_coarsened':{'NLL_sum':2.,'known_count':3},'first_turn':{'NLL_sum':1.,'known_count':2}}
        for tf in('M5','M15','H1','H4','D1')}
    scores={'references':{name:{'per_tf':copy.deepcopy(panel)}for name in('model','own_INITIAL_F32','frozen_TRAIN_F64')}}
    stats={'base_joint_TRAIN_M':20,'global_TRAIN_M':45,'state_union_known_counts':[3]*5,'first_turn_known_counts':[2]*5,
        'prior_fit_status':{key:['FITTED']*5 for key in owner.DYNAMIC_KEYS}}
    value=owner._dynamic_full_TRAIN_objective_scores(base,scores,stats)
    assert value['references']['model_F32']=={'base_joint50_numerator':30.,'dynamic_state_event_numerator':15.,
        'numerator':45.,'denominator':45,'objective':1.}
    stats['global_TRAIN_M']=44
    with pytest.raises(ValueError,match='DYNAMIC_FULL70_FROZEN_TRAIN_M'):
        owner._dynamic_full_TRAIN_objective_scores(base,scores,stats)


# Explicit full-day direction consumers; no genuine archives or CUDA.
DIRECTION_SHAPES=objective._DIRECTION_PATH_SHAPES
# Synthetic routing/oracle denominator, never a measured full-day TRAIN count.
SYNTHETIC_DIRECTION_M=123456789


def direction_plan_case(role='warm',batches=3694):
    shapes=DIRECTION_SHAPES
    stats={'global_TRAIN_M':SYNTHETIC_DIRECTION_M,'prior_fit_status':{key:np.full(shape,'FITTED',dtype=object).tolist()
        for key,shape in zip(owner.DIRECTION_PATH_KEYS,shapes)}}
    task={'issue_ns_sha256':'i','source_rows_sha256':'s'}
    spec={'contract_sha256':'model','global_TRAIN_M':11931025,'direction_path_task_contract':task,'direction_path_fit_statistics':stats}
    inputs={key:ref(key+('.npz'if key in('feature_archive','target_arrays','direction_path_target_arrays','initial_prediction')else'.json'))
        for key in execution.DIRECTION_PATH_TRAINING_CORE_INPUTS}
    inputs.update(scope_authorization=execution.DIRECTION_PATH_TRAINING_SCOPE,data_scope_authorization=owner.DIRECTION_PATH_SCOPE)
    return {'schema_version':execution.DIRECTION_PATH_TRAINING_SCHEMA,'kind':owner.DIRECTION_PATH_MODEL_FUNCTION,
        'model_function':owner.DIRECTION_PATH_MODEL_FUNCTION,'role':role,'name':execution.DIRECTION_PATH_TRAINING_NAMES[role],
        'stage':execution.DIRECTION_PATH_TRAINING_NAMES[role].lower(),'inputs':inputs,'recipe':copy.deepcopy(execution.RECIPE),
        'architecture':{'test_only':True},'source_owners':{'worker':'a'*64},
        'metadata':{'model_contract':spec,'runtime':{'library_versions':{},'gpu':{}},
            'batch_support':{'batches':batches,'tail_rows':22,'any_known_by_batch':[True]*batches}}}


def direction_truth_case():
    from gx1.contracts.market_state_native_m5_targets_v1 import TICK_NS
    n=8;truth={key:np.zeros((n,*tail),dtype=dtype)for key,(dtype,tail)in objective._DIRECTION_PATH_ARRAYS.items()}
    truth['issue_ns']=np.arange(10000,10000+n,dtype=np.int64)*TICK_NS
    truth['source_rows']=np.arange(100,100+n,dtype=np.int64)
    truth['endpoint_source_rows']=truth['source_rows'][:,None]+np.asarray(objective.DIRECTION_PATH_STATE_HORIZONS,np.int64)[None]//5
    original=truth_case(n)
    for target,source in(('state_activity','state_activity'),('state_activity_known','state_activity_known'),
            ('state_direction_known','state_direction_known')):
        truth[target]=np.broadcast_to(original[source][:,:,None],(n,5,len(objective.DIRECTION_PATH_STATE_HORIZONS))).copy()
    truth['state_up']=np.broadcast_to((original['state_direction']>0)[:,:,None],(n,5,len(objective.DIRECTION_PATH_STATE_HORIZONS))).copy()
    truth['current_direction_known']=np.broadcast_to((np.arange(n)<n-1)[:,None],(n,5)).copy()
    truth['issue_direction_known']=truth['current_direction_known'].copy()
    truth['risk_known_through_ns']=np.where(truth['issue_direction_known'],truth['issue_ns'][:,None]+288*TICK_NS,-1)
    truth['first_event_time_ns'].fill(-1);truth['first_event_source_rows'].fill(-1)
    truth['first_event_observed'][1:7:2]=True
    seen=truth['first_event_observed']
    truth['first_event_time_ns'][seen]=np.broadcast_to(truth['issue_ns'][:,None]+2*TICK_NS,(n,5))[seen]
    truth['first_event_source_rows'][seen]=np.broadcast_to(truth['source_rows'][:,None]+2,(n,5))[seen]
    truth['first_event_id'][seen]=b'confirmed-event'
    truth['increment_move_price'].fill(np.nan);truth['increment_known'][:7]=True
    sign=(np.arange(n)%3-1).astype(np.int8);truth['increment_sign'][:7]=sign[:7,None]
    truth['increment_move_price'][:7]=sign[:7,None]*2.
    return truth,int(truth['issue_ns'][-1]+577*TICK_NS)


@pytest.mark.parametrize('role',['warm','cold','scientific'])
def test_direction_path_schedule_and_pure_trajectory_bind_nested_full6386_M(role):
    plan=direction_plan_case(role);schedule=owner._direction_path_training_schedule(plan)
    assert schedule['qualification_batch_order']==([]if role=='scientific'else[0,3693])
    assert schedule['logical_batches']==(3694 if role=='scientific'else 2)
    value=owner._direction_path_training_trajectory(plan,['encoder.weight','head.weight'])
    assert value['frozen_TRAIN_M']==SYNTHETIC_DIRECTION_M!=plan['metadata']['model_contract']['global_TRAIN_M']
    assert value['raw_scalar_outputs']==6386 and value['native20_additional_training_observations']is False
    assert value['data_refs']['direction_path_target_arrays']==plan['inputs']['direction_path_target_arrays']
    if role=='warm':assert value==owner._direction_path_training_trajectory(direction_plan_case('cold'),['encoder.weight','head.weight'])
    with pytest.raises(ValueError,match='TRAJECTORY_PARAMETER_NAMES'):
        owner._direction_path_training_trajectory(plan,['same','same'])


@pytest.mark.parametrize('extreme',[False,True])
def test_direction_path_F64_oracle_all_six_heads_coarsened_D_only_hazard_and_raw_neutral(extreme):
    truth,fold=direction_truth_case();n=8;scale=(354550/96)/SYNTHETIC_DIRECTION_M
    out={}
    for j,(key,shape)in enumerate(zip(owner.DIRECTION_PATH_KEYS,DIRECTION_SHAPES)):
        values=np.linspace(-2.7,3.1,n*np.prod(shape),dtype=np.float32).reshape(n,*shape)+np.float32(j*.17)
        if extreme:values=np.where(np.arange(values.size).reshape(values.shape)%2,80.,-80.).astype(np.float32)
        out[key]=torch.tensor(values,requires_grad=True)
    packet=objective.direction_path_loss_sums(model_output=out,direction_truth=truth,fold_upper_ns=fold)
    gradients=torch.autograd.grad(packet['numerator']*scale,tuple(out.values()))
    expected,masks=owner._direction_path_direct_oracle(out,truth,fold_upper_ns=fold,scale=scale)
    for actual,wanted,mask in zip(gradients,expected,masks):
        assert bool(torch.isfinite(actual).all())and bool((actual[~mask]==0).all())
        bound=8*torch.finfo(torch.float32).eps*wanted.abs().clamp_min(scale)
        assert bool(((actual.to(torch.float64)-wanted).abs()<=bound).all())
        assert bool((actual[-1]==0).all())
    assert all(bool(mask[5:7].all())for mask in masks[:3])
    assert bool((gradients[-1][1]==0).all())  # Exact raw zero is NEUTRAL: no up-mode label.
    assert bool(masks[3][1,:,:2].all())and not bool(masks[3][1,:,2:].any())
    assert bool((gradients[3][1,:,2:]==0).all())  # No post-first-event hazard supervision.


def test_direction_path_loss_context_uses_nested_M_and_keeps_old35_units():
    model=SimpleNamespace(joint_fit_rms_atr=object(),joint_known_counts=object(),joint_state_known_counts=object())
    ctx={'statistics':{'global_TRAIN_M':11931025},'direction_statistics':{'global_TRAIN_M':SYNTHETIC_DIRECTION_M},'rows':354550,
        'task':{'fit_cutoff_ns':10,'observation_contracts':{}},'direction_task':{'x':'path'}}
    value=owner._direction_path_loss_context(model,ctx)
    assert value['train_M']==SYNTHETIC_DIRECTION_M and value['fit_rows']==354550 and value['nominal_batch_rows']==96
    assert value['fit_rms_atr']is model.joint_fit_rms_atr and value['train_known_counts']is model.joint_known_counts


def direction_initial_case(n=98):
    tick=300_000_000_000;axis=np.arange(1000,1000+n,dtype=np.int64)*tick;rows=np.arange(n,dtype=np.int64)+10
    task={'rows':n,'issue_ns_sha256':owner.base.digest(axis),'source_rows_sha256':owner.base.digest(rows),
        'lower_ns':int(axis[0]),'fit_cutoff_ns':int(axis[-1]+tick)}
    stats={'state_factory_logits_float32':{label:np.full(5,j/7,np.float32).tolist()for j,label in enumerate(('A','C','S'))},
        'factory_decoded_mean_atr_float32':np.arange(35,dtype=np.float32).reshape(5,7).tolist()}
    ds={'factory_logits_float32':{key:np.full(shape,(j+1)/9,np.float32).tolist()for j,(key,shape)in enumerate(zip(owner.DIRECTION_PATH_KEYS,DIRECTION_SHAPES))}}
    values={key:np.asarray(stats['state_factory_logits_float32'][label],np.float32)for key,label in zip(owner.JOINT_OUTPUT_KEYS[:3],('A','C','S'))}
    values.update(joint_path_mean_atr=np.asarray(stats['factory_decoded_mean_atr_float32'],np.float32),joint_path_prediction_valid=np.ones((5,7),bool))
    values.update({key:np.asarray(ds['factory_logits_float32'][key],np.float32)for key in owner.DIRECTION_PATH_KEYS})
    arrays={'issue_ns':axis,'source_rows':rows,**{key:np.broadcast_to(value,(n,*value.shape)).copy()for key,value in values.items()}}
    return arrays,task,stats,ds


def test_direction_path_initial13_authentication_keeps_actual_F32_copies_and_drops_full_archive():
    arrays,task,stats,ds=direction_initial_case()
    measured,proof=owner.direction_path_training_initial_reference(arrays,task=task,direction_task=task,statistics=stats,direction_statistics=ds,rows=17)
    assert proof['actual_archive_arrays']==13 and proof['full_INITIAL_archive_retained']is False
    assert proof['CPU_reconstruction_used_as_REFERENCE']is proof['trained_model_used_as_REFERENCE']is False
    for key,value in measured.items():
        assert value.shape[0]==17 and value.strides[0]==0 and not value.flags.writeable
        assert not np.shares_memory(value,arrays[key])and np.array_equal(value[0],arrays[key][0])


@pytest.mark.parametrize('fault',['last_constant','F64','axis','bool_valid'])
def test_direction_path_initial13_reference_rejects_wrong_saved_value_dtype_or_original_axis(fault):
    arrays,task,stats,ds=direction_initial_case()
    if fault=='last_constant':arrays[owner.DIRECTION_PATH_KEYS[3]][-1,4,-1]+=np.float32(1.)
    elif fault=='F64':arrays[owner.DIRECTION_PATH_KEYS[-1]]=arrays[owner.DIRECTION_PATH_KEYS[-1]].astype(np.float64)
    elif fault=='axis':arrays['source_rows'][-1]+=1
    else:arrays['joint_path_prediction_valid'][-1,-1,-1]=False
    with pytest.raises(ValueError,match='DIRECTION_PATH_INITIAL_'):
        owner.direction_path_training_initial_reference(arrays,task=task,direction_task=task,statistics=stats,direction_statistics=ds,rows=98)


def test_direction_path_context_decodes_13_once_without_retaining_full_INITIAL(monkeypatch):
    import weakref
    from gx1.audit import native_m5_full_direction_study_v1 as old
    arrays,task,stats,ds=direction_initial_case();target={key:arrays[key].copy()for key in('issue_ns','source_rows')};del arrays
    ctx={'rows':98,'target':target,'task':task,'direction_task':task,'statistics':stats,'direction_statistics':ds,'provider':object()}
    seen=[];refs=[]
    def decode(binding,headers):
        values,*_=direction_initial_case();seen.append(binding);refs.extend(weakref.ref(v)for v in values.values());return values
    monkeypatch.setattr(owner,'_direction_path_context',lambda *args:ctx);monkeypatch.setattr(old,'decode_npz',decode)
    plan=direction_plan_case();docs={'initial_result':{'readout':{'prediction':{'array_headers':{}}}}}
    counts={'initial_prediction_archive_decodes':0,'initial_prediction_arrays_decoded':0}
    result=owner._direction_path_training_context(plan,docs,counts)
    assert seen==[plan['inputs']['initial_prediction']]and counts['initial_prediction_arrays_decoded']==13
    assert result['provider']is ctx['provider']and result['direction_path']is True
    assert all(value()is None for value in refs)


def test_direction_path_step_routes_before_old_joint_and_reports_full6386_sums(monkeypatch):
    class Model(torch.nn.Module):
        def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.tensor([1.]))
        def trainable_parameters(self):return [self.weight]
    model=Model();optimizer=torch.optim.SGD(model.parameters(),lr=.1)
    packet={'loss':model.weight.square().sum(),'optimizer_step_allowed':True}
    monkeypatch.setattr(owner,'_direction_path_components',lambda *a:packet)
    monkeypatch.setattr(owner,'_joint_components',lambda *a:pytest.fail('old50-only loss selected'))
    monkeypatch.setattr(owner,'_direction_path_step_sums',lambda *a:{'full6386':True})
    counts={key:0 for key in('backward_calls','optimizer_updates','logical_batches_consumed')}
    record=owner.training_step(model,optimizer,{'direction_path':True,'joint':True},np.arange(2),counts,logical=0,canonical=0,forward=lambda *a:{})
    assert record['full6386']is True and record['optimizer_update_applied']is True
    assert counts=={'backward_calls':1,'optimizer_updates':1,'logical_batches_consumed':1}and model.weight.grad is None


def _direction_loop_fixture(monkeypatch,role,batches=2):
    from gx1.models import native_m5_low_adverse_mean_v1 as model_owner
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit import native_future_state_training_v1 as train
    plan=direction_plan_case(role,batches=batches);plan['metadata']['batch_support']['tail_rows']=2
    n=(batches-1)*96+2;axis=np.arange(n,dtype=np.int64)
    ctx={'direction_path':True,'joint':True,'rows':n,'target':{'issue_ns':axis,'source_rows':axis},'normalization':{},'input_binding':{},
        'direction_statistics':plan['metadata']['model_contract']['direction_path_fit_statistics']}
    class Model(torch.nn.Module):
        def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.ones(1));self.research_objective=plan['metadata']['model_contract']
        def trainable_parameters(self):return [self.weight]
        def trainable_named_parameters(self):return [('weight',self.weight)]
    builds=[]
    def build(**kwargs):builds.append(kwargs);return Model()
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':plan['metadata']['model_contract'],
        'factory_state':{'modes':{'':True}},'outside':{},'optimizer_parameter_names':['weight']}
    docs={key:{}for key in('task_contract','target_certificate','fit_statistics','direction_path_task_contract','direction_path_fit_statistics')};docs['initial_result']={'factory':factory}
    counts=dict.fromkeys(('model_constructions','optimizer_constructions','model_fits','optimizer_updates','checkpoint_loads','model_restores'),0)
    monkeypatch.setattr(owner,'_context',lambda *a:ctx)
    def runtime(value):assert value['recipe']['seed']==20260911;return {}
    monkeypatch.setattr(core,'future_cuda_seed_and_runtime',runtime);monkeypatch.setattr(model_owner,'build_direction_path_model',build)
    monkeypatch.setattr(owner,'_state',lambda *a:{'modes':{'':True}});monkeypatch.setattr(owner,'_outside',lambda *a:{})
    monkeypatch.setattr(owner,'_direction_path_loss_context',lambda *a:{})
    visited=[]
    def step(model,optimizer,context,take,counters,**kwargs):
        visited.append((kwargs['logical'],kwargs['canonical'],take.tolist()));counters['optimizer_updates']+=1
        return {'logical_index':kwargs['logical'],'canonical_batch':kwargs['canonical'],'rows':len(take)}
    monkeypatch.setattr(owner,'training_step',step);monkeypatch.setattr(train,'release_phase_allocator_cache',lambda *a,**k:None)
    monkeypatch.setattr(owner,'_training_readout',lambda *a,**k:{'matched':True})
    return plan,docs,counts,visited,builds,core,train


@pytest.mark.parametrize('role',['warm','scientific'])
def test_direction_path_shared_loop_uses_fresh_factory_exact_order_and_no_INITIAL_weights(monkeypatch,tmp_path,role):
    plan,docs,counts,visited,builds,core,train=_direction_loop_fixture(monkeypatch,role,batches=3)
    monkeypatch.setattr(torch,'load',lambda *a,**k:pytest.fail('fresh factory route loaded weights'))
    monkeypatch.setattr(owner.previous,'_checkpoint',lambda *a,**k:{'receipt_document':{}})
    def probe(*args):assert counts['optimizer_updates']==2;return {'after_two_head_updates':True}
    monkeypatch.setattr(owner,'_training_gradient_probe',probe)
    result=owner._execute_training(plan,ref('PLAN.json'),tmp_path,docs,counts)
    assert len(builds)==1 and builds[0]['direction_path_fit_statistics']==docs['direction_path_fit_statistics']
    expected=[(0,0,list(range(96))),(1,2,[192,193])]if role=='warm'else[(0,0,list(range(96))),(1,1,list(range(96,192))),(2,2,[192,193])]
    assert visited==expected and result['old_weights_loaded']is False and result['frozen_TRAIN_M']==SYNTHETIC_DIRECTION_M
    if role=='warm':assert result['gradient_contact']=={'after_two_head_updates':True}
    else:assert result['one_epoch_completed']is True and result['TRAIN_FINAL']=={'matched':True}


def test_direction_path_COLD_shared_loop_strictly_restores_cursor1_then_only_tail(monkeypatch,tmp_path):
    plan,docs,counts,visited,builds,core,train=_direction_loop_fixture(monkeypatch,'cold',batches=3)
    plan['inputs'].update(warm_plan=ref('WARM_PLAN.json'),warm_checkpoint=ref('CURSOR001.pt'))
    proof={'full10':'same'};receipt={'plan':plan['inputs']['warm_plan'],'checkpoint':plan['inputs']['warm_checkpoint'],'proof':{'cursor':1},'parent_process':{'pid':1}}
    reference={'plan':receipt['plan'],'proof':proof,'outside':{}}
    monkeypatch.setattr(owner,'_dynamic_warm_receipts',lambda *a:(receipt,reference))
    monkeypatch.setattr(core,'require_checkpoint_parent_stopped',lambda *a:None);monkeypatch.setattr(core,'checkpoint_process_identity',lambda:{'pid':2})
    monkeypatch.setattr(owner.base,'ref',lambda path:plan['inputs']['warm_checkpoint'])
    loaded=[]
    def load(path,**kwargs):loaded.append(path);assert kwargs=={'map_location':'cpu','weights_only':True};return {'steps':[{'logical_index':0}]}
    monkeypatch.setattr(torch,'load',load);restored=[]
    monkeypatch.setattr(train,'strict_restore',lambda *a,**kwargs:restored.append(kwargs))
    monkeypatch.setattr(owner.previous,'_checkpoint',lambda *a,**k:{'receipt_document':{'proof':proof,'outside':{}}})
    result=owner._execute_training(plan,ref('COLD_PLAN.json'),tmp_path,docs,counts)
    assert loaded==[plan['inputs']['warm_checkpoint']['path']]and visited==[(1,2,[192,193])]
    assert restored[0]['expected_cursor']==1 and restored[0]['expected_state_proof']==receipt['proof']
    assert result['cold_parity']=={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True}
    assert counts['model_restores']==counts['checkpoint_loads']==1 and counts['optimizer_updates']==1



def _direction_report_packet(kind,key):
    return {'kind':kind,'key':key,'known_count':3,'NLL':.6313630335260343,
        'nested':[{'unknown_count':1,'status':'UNKNOWN_NO_SUPPORT','NLL':None}],
        'query_minutes':[245,1435,1440]}


def _direction_initial_panel_refs(root):
    root.mkdir();panels={}
    names=execution.direction_path_report_names()['model']
    for tf,leaf in names['per_tf'].items():
        panels[tf]=owner.base.publish_json(root,leaf,_direction_report_packet('per_tf',tf))
    raw=owner.base.publish_json(root,names['raw'],_direction_report_packet('raw','M5'))
    return {'per_tf_panel_refs':panels,'raw_panel_ref':raw}

def test_direction_path_trained_readout_uses_distinct_measured_INITIAL13_and_four_scorers(monkeypatch,tmp_path):
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    model=torch.nn.Linear(1,1);n=3
    initial_arrays,task,base_stats,ds=direction_initial_case(n)
    initial_ref,authentication=owner.direction_path_training_initial_reference(initial_arrays,task=task,direction_task=task,
        statistics=base_stats,direction_statistics=ds,rows=n)
    base={'references':{key:{'numerator':10.,'denominator':7}for key in('model_F32','own_INITIAL_F32','frozen_TRAIN_F64')}}
    path={'references':{key:{'new_objective':{'numerator':13.,'observed_denominator':9}}for key in('model','own_INITIAL_F32','frozen_TRAIN_F64')}}
    ds.update(base_global_TRAIN_M=7,global_TRAIN_M=16,prior_fit_status={},
        prior_probability_float64={key:np.full(shape,.5).tolist()for key,shape in zip(owner.DIRECTION_PATH_KEYS,DIRECTION_SHAPES)})
    ctx={'rows':n,'target':{key:initial_arrays[key]for key in('issue_ns','source_rows')},'direction_truth':{},
        'initial_reference':initial_ref,'initial_reference_authentication':authentication,'direction_statistics':ds,'direction_task':{},'task':task}
    preserved={**path['references']['own_INITIAL_F32'],**_direction_initial_panel_refs(tmp_path/'INITIAL_PANELS')}
    initial={'readout':{'prediction':{'arrays':ref('INITIAL13.npz')},'base_joint50_metrics':{'references':{'model_F32':base['references']['own_INITIAL_F32']}},
        'direction_path_metrics':{'references':{'model':preserved}}}}
    monkeypatch.setattr(owner,'_state',lambda m:{'modes':{'':m.training}});monkeypatch.setattr(owner,'_outside',lambda m:{})
    def forward(m,c,take,counts):
        owner._count(counts,'NN_forwards');owner._count(counts,'forward_rows',len(take))
        return {**{key:torch.full((len(take),5),.25)for key in owner.JOINT_OUTPUT_KEYS[:3]},
            'joint_path_mean_atr':torch.full((len(take),5,7),.25),'joint_path_prediction_valid':torch.ones((len(take),5,7),dtype=torch.bool),
            **{key:torch.full((len(take),*shape),.25)for key,shape in zip(owner.DIRECTION_PATH_KEYS,DIRECTION_SHAPES)}}
    monkeypatch.setattr(owner,'_forward',forward);monkeypatch.setattr(owner,'_dynamic_base_scores',lambda *a:base)
    def score(**kwargs):
        assert kwargs['chunk_rows']==4096
        assert all(value.dtype==np.float32 for value in kwargs['model_output'].values())
        for key,value in kwargs['reference_outputs']['own_INITIAL_F32'].items():
            assert value is initial_ref[key]and not np.array_equal(value,kwargs['model_output'][key])
        assert all(value.dtype==np.float64 for value in kwargs['reference_outputs']['frozen_TRAIN_F64'].values())
        result={'references':{}}
        for reference,names in execution.direction_path_report_names().items():
            refs={}
            for tf in names['per_tf']:
                packet=_direction_report_packet('per_tf',tf)
                if reference=='own_INITIAL_F32':packet['NLL']+=1e-13
                refs[tf]=kwargs['panel_writer'](reference,'per_tf',tf,packet)
            packet=_direction_report_packet('raw','M5')
            if reference=='own_INITIAL_F32':packet['NLL']+=1e-13
            raw=kwargs['panel_writer'](reference,'raw','M5',packet)
            result['references'][reference]={**path['references'][reference],'per_tf_panel_refs':refs,'raw_panel_ref':raw}
        return result
    monkeypatch.setattr(evidence,'direction_path_score_sums',score)
    def publish(root,name,values):
        assert name=='TRAIN_FINAL.npz'and len(values)==13
        assert np.all(values['joint_path_mean_atr']==np.float32(.25));return {'arrays':ref(name)}
    monkeypatch.setattr(owner,'_publish_direction_path_npz',publish)
    counts=dict.fromkeys(('NN_forwards','forward_rows','native_projection_calls','score_calls','prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'),0)
    report=owner._direction_path_trained_readout(model,ctx,counts,tmp_path,initial,ref('INITIAL_RESULT.json'))
    assert counts['score_calls']==4 and counts['native_projection_calls']==counts['NN_forwards']==1
    assert report['factory_output_equality_required']is False and report['all_TRAIN_issues_scored']is True
    assert report['native20_projection']['additional_training_observations']is False
    assert report['initial_reference_authentication']['all_original_TRAIN_rows_and_constants_verified']is True
    assert report['report_storage']['complete_reference_TF_raw_packets']==18
    assert len(report['report_storage']['initial_packets_replayed'])==6
    assert len(list(tmp_path.glob('DIRECTION_PATH_METRICS_*.json')))==18


@pytest.mark.parametrize('admitted',[False,True])
@pytest.mark.parametrize('role',['warm','cold','scientific'])
def test_direction_path_optimizer_gate_opens_only_training_flags_for_exact_role(monkeypatch,role,admitted):
    plan=direction_plan_case(role);binding=ref('PLAN.json');qref=ref('Q.json');op=ref('worker.py')
    plan.update(source_qualification=qref,operator=op,source_commit='head')
    gate={'status':'ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED','plan':binding,'source_qualification':qref,
        'execution_authorized':admitted,'training_authorized':admitted,
        'bounded_optimizer_updates_authorized':admitted and role!='scientific','scientific_fit_authorized':admitted and role=='scientific',
        'TEST_authorized':False,'relaunch_authorized':False,'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,
        'remaining_invocations':int(admitted),'SOURCE_backup_verified':admitted,'SOURCE_backup':{}}
    node={'scope_authorization':execution.DIRECTION_PATH_TRAINING_SCOPE,'source_preparation_authorized':True,'source_qualification':qref,
        'jobs':{role:{'stage':plan['stage'],'plan':binding}}}
    work={'direction_path_work':{'training_campaign':node},'active_stage':plan['stage'],
        'active_plan':binding,'prepared_plan':None}
    policy={k:admitted if k in('training_enabled','native_training_enabled')else False for k in owner.FLAGS}
    policy.update(current_work={'direction_low_adverse_work':work});policy[plan['stage']]=gate
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','scope_authorization':execution.DIRECTION_PATH_TRAINING_SCOPE,
        'source_commit':'head','operator':op,'source_owner_scopes':{execution.DIRECTION_PATH_TRAINING_SCHEMA:plan['source_owners']}}
    monkeypatch.setattr(owner.base,'read',lambda *a:q);calls=[]
    monkeypatch.setattr(owner.previous,'_physical_backups',lambda *a:calls.append(a))
    monkeypatch.setattr(owner,'_dynamic_receipt_refs',lambda *a:[])
    owner._direction_path_training_gate(policy,plan,binding,admitted=admitted)
    assert bool(calls)==admitted
    policy['full_epoch_training_allowed']=True
    with pytest.raises(ValueError,match='DIRECTION_PATH_TRAINING_ROLE_GLOBAL_FLAGS'):
        owner._direction_path_training_gate(policy,plan,binding,admitted=admitted)


def direction_score_chunk_case(n=4097):
    """Minimum cohort crossing the CPU score bound; synthetic compact truth only."""
    from tests.test_market_state_ta_integrated_objective_v1 import _direction_path_metadata
    tick=300_000_000_000;sample,_=direction_truth_case();rows=np.arange(n,dtype=np.int64)
    truth={key:value[rows%8].copy()for key,value in sample.items()}
    # Both chunks contain complete months and a tail; source/issue axes stay strict.
    start=int(np.datetime64('2024-01-25T00:00','ns').astype(np.int64))
    truth['issue_ns']=start+rows*tick;truth['source_rows']=100+rows
    truth['endpoint_source_rows']=truth['source_rows'][:,None]+np.asarray(objective.DIRECTION_PATH_STATE_HORIZONS,np.int64)[None]//5
    current_known=truth['current_direction_known']
    truth['current_activity_known'][:]=(rows%8!=6)[:,None]
    truth['current_activity'][:]=truth['current_activity_known']&((rows%3==0)[:,None])
    truth['current_up'][:]=current_known&((rows%2==1)[:,None])
    truth['current_increment_known'][:]=rows%8!=7
    truth['current_increment_sign'][:]=(rows%3-1).astype(np.int8)
    # Negative windows include early censoring; positives share one real event
    # across many issues, including the 4096 boundary and its final single row.
    risk_steps=np.where(rows%8==2,1,288)
    truth['risk_known_through_ns'][:]=np.where(current_known,truth['issue_ns'][:,None]+risk_steps[:,None]*tick,-1)
    seen=truth['first_event_observed'];seen[-1]=True
    event_rows=100*(rows//100+1);event_clock=start+event_rows*tick
    truth['first_event_time_ns'].fill(-1);truth['first_event_source_rows'].fill(-1);truth['first_event_id'].fill(b'')
    truth['first_event_time_ns'][seen]=np.broadcast_to(event_clock[:,None],seen.shape)[seen]
    truth['first_event_source_rows'][seen]=np.broadcast_to((100+event_rows)[:,None],seen.shape)[seen]
    for row in np.flatnonzero(seen.any(axis=1)):
        for tf in range(5):truth['first_event_id'][row,tf]=f'chunk-event-{row//100}-{tf}'.encode()
    # Both opposite legs, known exact zero and truly unknown raw intervals.
    signs=np.zeros((n,len(objective.DIRECTION_PATH_INCREMENT_HORIZONS)),np.int8);signs[:,:2]=1;signs[:,2:4]=-1;signs[:,5:7]=-1;signs[:,7:9]=1
    signs[rows%2==1]*=-1;known=truth['increment_known']
    truth['increment_sign'][:]=np.where(known,signs,0)
    truth['increment_move_price'][:]=np.where(known,signs.astype(np.float64),np.nan)
    task,stats,_=_direction_path_metadata(truth)
    output={}
    for index,(key,shape)in enumerate(zip(owner.DIRECTION_PATH_KEYS,DIRECTION_SHAPES)):
        row_value=((rows%31).astype(np.float32)/np.float32(5)-np.float32(3)).reshape(n,*([1]*len(shape)))
        query_value=np.linspace(-.6,.7,int(np.prod(shape)),dtype=np.float32).reshape(1,*shape)
        output[key]=(row_value+query_value+np.float32(-5 if index==3 else index/13)).astype(np.float32)
    return output,truth,task,stats


def _assert_direction_score_panels_equal(actual,expected,path='report'):
    """Keep every panel, float and count; only summation order may differ."""
    import math
    assert type(actual)is type(expected),path
    if isinstance(actual,dict):
        assert actual.keys()==expected.keys(),path
        for key in actual:_assert_direction_score_panels_equal(actual[key],expected[key],path+'.'+str(key))
    elif isinstance(actual,list):
        assert len(actual)==len(expected),path
        for index,(left,right)in enumerate(zip(actual,expected)):
            _assert_direction_score_panels_equal(left,right,path+'['+str(index)+']')
    elif isinstance(actual,float):
        assert math.isfinite(actual)and math.isfinite(expected),path
        assert math.isclose(actual,expected,rel_tol=5e-12,abs_tol=1e-10),(path,actual,expected)
    else:assert actual==expected,(path,actual,expected)


def test_direction_path_score_4096_chunk_matches_96_complete_panels_and_records_CPU_timing(record_property,tmp_path):
    import json
    import time
    from gx1.audit.native_ta_feature_evidence_v1 import direction_path_score_sums
    output,truth,task,stats=direction_score_chunk_case();reports={};elapsed={}
    assert len(truth['issue_ns'])==4097 and len(truth['issue_ns'])%4096==1
    for chunk in(96,4096):
        root=tmp_path/str(chunk);root.mkdir();written=[]
        def writer(reference,kind,key,packet):
            written.append((reference,kind,key))
            return owner.base.publish_json(root,reference+'_'+kind+'_'+key+'.json',packet)
        started=time.perf_counter()
        reports[chunk]=direction_path_score_sums(model_output=output,direction_truth=truth,
            task_contract=task,fit_statistics=stats,fold_upper_ns=task['fit_cutoff_ns'],chunk_rows=chunk,panel_writer=writer)
        elapsed[str(chunk)]=time.perf_counter()-started
        assert elapsed[str(chunk)]>0 and len(written)==len(set(written))==18
    record_property('direction_path_CPU_score_seconds',json.dumps(elapsed,sort_keys=True))
    print('DIRECTION_PATH_CPU_SCORE_CHUNK_BENCHMARK '+json.dumps({'rows':4097,'seconds':elapsed},sort_keys=True))
    small=reports[96];large=reports[4096]
    assert small['chunk_rows']==96 and large['chunk_rows']==4096
    def core(report):
        return {**{k:v for k,v in report.items()if k not in('chunk_rows','references')},
            'references':{name:{'new_objective':ref['new_objective']}for name,ref in report['references'].items()}}
    _assert_direction_score_panels_equal(core(small),core(large))
    assert set(large['references'])=={'model','own_INITIAL_F32','frozen_TRAIN_F64'}
    for name,reference in large['references'].items():
        for tf in('M5','M15','H1','H4','D1'):
            panel=json.loads(Path(reference['per_tf_panel_refs'][tf]['path']).read_text())
            original=json.loads(Path(small['references'][name]['per_tf_panel_refs'][tf]['path']).read_text())
            _assert_direction_score_panels_equal(panel,original)
            assert set(panel['queries'])=={str(h)for h in objective.DIRECTION_PATH_STATE_HORIZONS}
            query=panel['queries']['1440']
            assert set(query['state_coarsened']['calendar_months'])=={'2024-01','2024-02'}
            assert query['state_coarsened']['known_count']>query['state4']['known_count']>0
            assert query['event_capture']['unique_eligible_event_count']==41
            assert query['matched_persistence']['state4']['forecast']['known_count']>0
        packet=json.loads(Path(reference['raw_panel_ref']['path']).read_text())
        original=json.loads(Path(small['references'][name]['raw_panel_ref']['path']).read_text())
        _assert_direction_score_panels_equal(packet,original)
        raw=packet['raw_increment_queries']['25']
        assert raw['known_count']==int(truth['increment_known'][:,4].sum())
        assert all(len(panel['bins'])==10 for panel in raw['reliability_10_fixed_bins'])
        assert packet['rolling_two_leg_correctness']['UP_THEN_DOWN']['true_consecutive_leg_pairs']>0
        assert packet['rolling_two_leg_correctness']['DOWN_THEN_UP']['true_consecutive_leg_pairs']>0


@pytest.mark.parametrize('fault',['count','missing_field','status','large_float'])
def test_direction_full_day_INITIAL_shard_replay_checks_last_TF_complete_fields(monkeypatch,tmp_path,fault):
    preserved=_direction_initial_panel_refs(tmp_path/'INITIAL_PANELS');root=tmp_path/'REPLAY';root.mkdir()
    initial={'readout':{'direction_path_metrics':{'references':{'model':preserved}}}}
    writer,finish=owner._direction_path_panel_writer(root,initial)
    for tf in('M5','M15','H1','H4'):
        packet=_direction_report_packet('per_tf',tf);packet['NLL']+=1e-13
        writer('own_INITIAL_F32','per_tf',tf,packet)
    packet=_direction_report_packet('per_tf','D1')
    if fault=='count':packet['known_count']+=1
    elif fault=='missing_field':packet.pop('nested')
    elif fault=='status':packet['nested'][0]['status']='KNOWN'
    else:packet['NLL']+=1e-5
    with pytest.raises(ValueError,match='FULL_DAY_AUTHENTIC_INITIAL_REPORT_PACKET'):
        writer('own_INITIAL_F32','per_tf','D1',packet)
    assert not (root/execution.direction_path_report_names()['own_INITIAL_F32']['per_tf']['D1']).exists()
    with pytest.raises(ValueError,match='FULL_DAY_COMPLETE_REPORT_PACKETS'):finish()


def test_direction_full_day_report_writer_rejects_duplicate_and_missing_packet(tmp_path):
    writer,finish=owner._direction_path_panel_writer(tmp_path)
    writer('model','per_tf','M5',_direction_report_packet('per_tf','M5'))
    with pytest.raises(ValueError,match='FULL_DAY_EXACT_REPORT_PACKET'):
        writer('model','per_tf','M5',_direction_report_packet('per_tf','M5'))
    with pytest.raises(ValueError,match='FULL_DAY_EXACT_REPORT_PACKET'):
        writer('unexpected_reference','raw','M5',{})
    with pytest.raises(ValueError,match='FULL_DAY_COMPLETE_REPORT_PACKETS'):finish()
