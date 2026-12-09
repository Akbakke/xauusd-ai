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
