"""Synthetic H48 score/gate/cursor tests; no genuine provider, CUDA or NN."""
import copy
from types import SimpleNamespace
import numpy as np
import pytest
from gx1.audit import native_m5_horizon_path_study_v1 as owner


def _gate_fixture(role,admitted):
    binding={'path':'synthetic_plan.json','sha256':'a'*64}
    plan={'role':role,'stage':'synthetic_h48_stage','source_owners':{'owned.py':'b'*64}}
    qref={'path':'synthetic_source_qualification.json','sha256':'c'*64}
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_owner_scopes':{owner.SCHEMA:plan['source_owners']}}
    gate={'status':'ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED',
        'execution_authorized':admitted,'training_authorized':admitted and role!='initial',
        'bounded_optimizer_updates_authorized':admitted and role in('warm','cold'),
        'scientific_fit_authorized':admitted and role=='scientific','relaunch_authorized':False,
        'TEST_authorized':False,'plan':binding,'source_qualification':qref,
        'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted),
        'SOURCE_backup_verified':True,'SOURCE_backup':{'receipt':{},'manifest':{}}}
    node={'scope_authorization':owner.SCOPE,'source_preparation_authorized':True,
        'jobs':{role:{'stage':plan['stage'],'plan':binding}},'source_qualification':{owner.SCHEMA:qref}}
    policy={k:(admitted and role!='initial'if k in('training_enabled','native_training_enabled')else False)for k in owner.FLAGS}
    policy[plan['stage']]=gate
    policy['current_work']={owner.WORK:{'multi_hour_path_alignment':{'next_native_runtime':node},
        'active_stage':plan['stage'],'active_plan':binding,'prepared_plan':None}}
    plan['inputs']={}
    return policy,plan,binding,q


@pytest.mark.parametrize('role',['initial','warm','cold','scientific'])
@pytest.mark.parametrize('admitted',[False,True])
def test_no_update_and_update_roles_have_exact_global_and_one_use_authority(monkeypatch,role,admitted):
    policy,plan,binding,q=_gate_fixture(role,admitted)
    monkeypatch.setattr(owner.base,'read',lambda _:q)
    monkeypatch.setattr(owner,'_physical_backups',lambda *_:None)
    owner.validate_gate(policy,plan,binding,admitted=admitted)


@pytest.mark.parametrize('fault',['training_closed','native_closed','full_epoch_open','consumed','remaining_zero',
    'bool_count','bounded_update_hidden','scientific_hidden','TEST_open','source_owner_mismatch'])
def test_updates_or_relaunch_never_pass_as_initial_or_preparation(monkeypatch,fault):
    role='scientific'if fault=='scientific_hidden'else'warm'
    policy,plan,binding,q=_gate_fixture(role,True);gate=policy[plan['stage']]
    if fault=='training_closed':policy['training_enabled']=False
    elif fault=='native_closed':policy['native_training_enabled']=False
    elif fault=='full_epoch_open':policy['full_epoch_training_allowed']=True
    elif fault=='consumed':gate['claimed_invocations']=1
    elif fault=='remaining_zero':gate['remaining_invocations']=0
    elif fault=='bool_count':gate['max_invocations']=True
    elif fault=='bounded_update_hidden':gate['bounded_optimizer_updates_authorized']=False
    elif fault=='scientific_hidden':gate['scientific_fit_authorized']=False
    elif fault=='TEST_open':gate['TEST_authorized']=True
    else:q['source_owner_scopes'][owner.SCHEMA]={}
    monkeypatch.setattr(owner.base,'read',lambda _:q)
    monkeypatch.setattr(owner,'_physical_backups',lambda *_:None)
    with pytest.raises(ValueError):owner.validate_gate(policy,plan,binding,admitted=True)


def _score_data():
    n,h=3,2
    y=np.ones((n,h,7),np.float64)
    y[:,:,2]=.2;y[:,:,3]=.5;y[:,:,5]=.3;y[:,:,6]=.6
    y[:,0,0]=[-2.,1.,0.];y[:,1,0]=[2.,3.,-1.]
    mask=np.ones_like(y,dtype=bool);mask[1:,1]=False;y[~mask]=np.nan
    mean=np.zeros((n,h,7),np.float32);mean[:,0,0]=[-1.,.5,0.];mean[:,1,0]=[1.,-1.,0.]
    issue=np.arange(n,dtype=np.int64)+10;rows=np.arange(n,dtype=np.int64)
    target={'issue_ns':issue,'source_rows':rows,'target_atr':y,'target_mask':mask}
    prediction={owner.MEAN_KEY:mean,owner.VALID_KEY:np.ones_like(mean,dtype=bool),
                'issue_ns':issue.copy(),'source_rows':rows.copy()}
    stats={'fit_rms_atr_float64':[[2.]*7]*h,'fit_mean_atr_float64':[[0.]*7]*h,
           'known_counts':[[999]*7]*h}
    return prediction,target,stats


def test_frozen_scores_use_own_per_horizon_counts_and_keep_short_heads():
    p,t,s=_score_data();r=owner.score_packet(p,t,s,[5,60])
    a,b=r['per_horizon']['5'],r['per_horizon']['60']
    assert a['coordinates'][0]['references']['model']['count']==3
    assert a['coordinates'][0]['references']['model']['SSE']==1.25
    assert a['coordinates'][0]['references']['model']['MSE']==1.25/3
    assert a['coordinates'][0]['references']['model']['normalized_MSE']==.3125/3
    assert b['coordinates'][0]['references']['model']['count']==1
    assert b['coordinates'][0]['references']['model']['MSE']==1.
    assert b['coordinates'][0]['unknown_count']==2
    assert a['whole_axis_constant_references']['known_rows']==3
    assert b['whole_axis_constant_references']['known_rows']==1
    assert a['path_forecast_side_ledger']['selected_forecast_rows']==2
    assert a['path_forecast_side_ledger']['exact_zero_forecast_rows']==1
    assert a['path_forecast_side_ledger']['references']['alwaysLONG']['signed_MFE']['count']==2
    assert a['whole_axis_constant_references']['references']['alwaysLONG']['signed_MFE']['count']==3
    assert r['actual_future_side_or_horizon_selection']is r['exact_zero_forecast_is_market_FLAT']is False
    assert r['target_statistics_fits']==0
    assert a['terminal_three_sign_references']['frozen_TRAIN_constant']['count']==3


def test_no_complete_case_or_current_model_validity_filter_on_whole_LONG_reference():
    p,t,s=_score_data();p[owner.VALID_KEY][1,0,0]=False
    r=owner.score_packet(p,t,s,[5,60])['per_horizon']['5']
    assert r['coordinates'][0]['references']['model']['count']==2
    assert r['coordinates'][0]['known_invalid_prediction_count']==1
    assert r['whole_axis_constant_references']['known_rows']==3
    assert r['terminal_three_sign']['count']==2


@pytest.mark.parametrize('fault',['issue','dtype','known_nan','valid_nan','RMSzero'])
def test_score_rejects_axis_or_nonfinite_valid_facts(fault):
    p,t,s=_score_data()
    if fault=='issue':p['issue_ns'][0]+=1
    elif fault=='dtype':p[owner.MEAN_KEY]=p[owner.MEAN_KEY].astype(np.float64)
    elif fault=='known_nan':t['target_atr'][0,0,0]=np.nan
    elif fault=='valid_nan':p[owner.MEAN_KEY][0,0,0]=np.nan
    else:s['fit_rms_atr_float64'][0][0]=0.
    with pytest.raises(ValueError):owner.score_packet(p,t,s,[5,60])


def test_warm_cursor_is_explicitly_two_selected_batches_not_TRAIN_prefix():
    plan={'role':'warm','recipe':{},'metadata':{'train_batch_support':{
        'batches':3694,'any_known_by_batch':[True]*3694},'runtime':{'gpu':{},'library_versions':{}}},
        'source_owners':{},'inputs':{k:{'path':k,'sha256':'a'*64}for k in
        ('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics')}}
    model=SimpleNamespace(research_objective={'new_model':'H48'},trainable_named_parameters=lambda:[('readout.weight',None)])
    ctx={'target':{'issue_ns':np.arange(4,dtype=np.int64),'source_rows':np.arange(4,dtype=np.int64)}}
    t=owner._trajectory(plan,{},model,ctx)
    assert t['schedule']['qualification_batch_order']==[0,3693]
    assert t['schedule']['logical_batches']==2
    assert 'NOT_scientific_prefix'in t['schedule']['scope']
    plan['role']='scientific';t=owner._trajectory(plan,{},model,ctx)
    assert t['schedule']['qualification_batch_order']==[]
    assert t['schedule']['logical_batches']==3694 and t['schedule']['passes']==1


def test_all_null_consumes_cursor_and_does_not_call_optimizer_step_or_create_backward():
    import torch
    class Model:
        def __init__(self):self.p=torch.nn.Parameter(torch.tensor([2.]))
        def parameters(self):return iter([self.p])
        def trainable_parameters(self):return (self.p,)
    class Optimizer:
        def __init__(self,m):self.m=m;self.step_calls=0;self.state={'unchanged_moment':7}
        def zero_grad(self,**_):self.m.p.grad=None
        def step(self):self.step_calls+=1
    model=Model();optimizer=Optimizer(model);ctx={'target':{}}
    counts=dict.fromkeys(('backward_calls','optimizer_updates','all_null_batches','logical_batches_consumed'),0)
    before=model.p.detach().clone();state=copy.deepcopy(optimizer.state)
    def forward(m,c,t,n):return {'value':m.p.sum()}
    def null_loss(m,o,target,take):
        return {'loss':None,'optimizer_step_allowed':False,'all_null_batch':True,
            'known_counts':tuple((0,)*7 for _ in range(48)),
            'raw_squared_sums':torch.zeros(48,7,dtype=torch.float64),
            'loss_sums':torch.zeros(48,7,dtype=torch.float64)}
    r=owner.step(model,optimizer,ctx,np.arange(2,dtype=np.int64),counts,logical=1,canonical=3693,
                 forward=forward,loss_function=null_loss)
    assert r['logical_index']==1 and r['canonical_batch']==3693 and r['loss']is None
    assert r['optimizer_update_applied']is False
    assert optimizer.step_calls==0 and optimizer.state==state
    assert torch.equal(model.p,before)and model.p.grad is None
    assert counts=={'backward_calls':0,'optimizer_updates':0,'all_null_batches':1,'logical_batches_consumed':1}


def test_supported_step_keeps_partial_head_counts_without_any_present_head_gate():
    import torch
    class Model:
        def __init__(self):self.p=torch.nn.Parameter(torch.tensor([2.]))
        def parameters(self):return iter([self.p])
        def trainable_parameters(self):return (self.p,)
    class Optimizer:
        def __init__(self,m):self.m=m;self.step_calls=0
        def zero_grad(self,**_):self.m.p.grad=None
        def step(self):self.step_calls+=1
    model=Model();optimizer=Optimizer(model)
    counts=dict.fromkeys(('backward_calls','optimizer_updates','all_null_batches','logical_batches_consumed'),0)
    def forward(m,c,t,n):return {'value':m.p.sum()}
    def loss(m,o,target,take):
        value=(o['value']-1.).square();matrix=value.to(torch.float64).expand(48,7)
        return {'loss':value,'optimizer_step_allowed':True,'all_null_batch':False,
            'known_counts':((2,)*7,)+tuple((0,)*7 for _ in range(47)),
            'raw_squared_sums':matrix,'loss_sums':matrix}
    result=owner.step(model,optimizer,{'target':{}},np.arange(2,dtype=np.int64),counts,logical=0,canonical=0,
        forward=forward,loss_function=loss)
    assert result['optimizer_update_applied']is True and optimizer.step_calls==1
    assert result['known_counts'][1]==[0]*7
    assert counts['backward_calls']==counts['optimizer_updates']==counts['logical_batches_consumed']==1
    assert counts['all_null_batches']==0


@pytest.mark.parametrize('invalid_row,unknown_row',[(None,None),(1,None),(None,0)])
def test_constant_terminal_sign_references_share_exact_model_known_valid_cohort(invalid_row,unknown_row):
    prediction,target,stats=_score_data()
    if invalid_row is not None:prediction[owner.VALID_KEY][invalid_row,0,0]=False
    if unknown_row is not None:target['target_mask'][unknown_row,0,0]=False
    report=owner.score_packet(prediction,target,stats,[5,60])
    for h,minutes in enumerate((5,60)):
        refs=report['per_horizon'][str(minutes)]['terminal_three_sign_references']
        use=target['target_mask'][:,h,0]&prediction[owner.VALID_KEY][:,h,0]
        truth=np.sign(target['target_atr'][use,h,0]);n=int(use.sum())
        assert set(refs)=={'model','frozen_TRAIN_constant','alwaysLONG','alwaysSHORT'}
        assert all(r['count']==n and r['truth_counts']==refs['model']['truth_counts']for r in refs.values())
        assert refs['alwaysLONG']['correct']==int((truth==1).sum())
        assert refs['alwaysSHORT']['correct']==int((truth==-1).sum())
        assert refs['alwaysLONG']['forecast_counts']=={'-1':0,'0':0,'1':n}
        assert refs['alwaysSHORT']['forecast_counts']=={'-1':n,'0':0,'1':0}


@pytest.fixture
def scientific_prerequisites():
    def ref(name):return {'path':'synthetic/'+name,'sha256':'a'*64}
    inputs={k:ref(k+'.json')for k in owner.CORE_INPUTS|owner.SCI_PREREQUISITES|{'initial_result','initial_terminal'}}
    inputs['target_arrays']=ref('MODEL_TARGETS.npz');inputs['feature_archive']=ref('FEATURE_INPUTS.npz')
    known=np.full((48,7),96,dtype=np.int64);known[-1,-1]=0
    support={'batches':3694,'tail_rows':22,'nominal_batch_rows':96,'any_known_by_batch':[True]*3694,
             'known_counts_first_batch':known.tolist()}
    recipe={'train_batch_rows':96,'eval_batch_rows':256,'passes':1,'scheduler':None,'checkpoint_every_logical_batches':256}
    spec={'new_model':'H48'};factory={'model_contract':spec,'outside':{'frozen':'b'*64},
        'optimizer_parameter_names':['backbone.encoder.weight','readout.weight']}
    plan={'role':'scientific','inputs':inputs,'recipe':recipe,'architecture':{'genuine':'full'},
          'source_owners':{'new_worker.py':'c'*64},'metadata':{'model_contract':spec,'train_batch_support':support}}
    docs={'initial_result':{'factory':factory},'task_contract':{'issue_ns_sha256':'d'*64,'source_rows_sha256':'e'*64}}
    trajectory={'schema_version':owner.SCHEMA+'_trajectory','model_function':owner.execution.MODEL_FUNCTION,
        'model_contract':spec,'recipe':recipe,'source_owners':plan['source_owners'],
        'data_refs':{k:inputs[k]for k in('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics')},
        'TRAIN_issue_ns_sha256':'d'*64,'TRAIN_source_rows_sha256':'e'*64,
        'optimizer_parameter_names':factory['optimizer_parameter_names'],
        'schedule':{'batch_rows':96,'batches_per_pass':3694,'tail_rows':22,'logical_batches':2,
            'update_flags':[True,True],'passes':1,'qualification_batch_order':[0,3693],
            'scope':'first_and_last_whole_issue_batches_NOT_scientific_prefix'}}
    keys=('trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores')
    proof={k:'f'*64 for k in keys}
    def receipt(name,cursor,parent):
        return {'plan':inputs['warm_plan'],'checkpoint':ref(name+'.pt'),'proof':copy.deepcopy(proof),
            'cursor':cursor,'outside':factory['outside'],'parent_process':{'pid':parent},
            'cursor_semantics':'selected_qualification_batch_count_not_scientific_TRAIN_prefix',
            'selected_canonical_batches':[0,3693]}
    cr=receipt('CURSOR001',1,10);rr=receipt('REFERENCE_CURSOR002',2,10);ar=receipt('REPLAYED_CURSOR002',2,20)
    docs.update(warm_restore_receipt=cr,warm_reference_receipt=rr,cold_replay_receipt=ar)
    for role in('warm','cold'):
        prior={'schema_version':owner.SCHEMA,'role':role,'source_owners':plan['source_owners'],
            'recipe':recipe,'architecture':plan['architecture'],'metadata':plan['metadata'],
            'inputs':{k:inputs[k]for k in owner.CORE_INPUTS|{'initial_result','initial_terminal'}},
            'limits':owner.execution.role_limits(role,recipe,support['any_known_by_batch'])}
        if role=='cold':prior['inputs'].update({k:inputs[v]for k,v in
            [('restore_plan','warm_plan'),('restore_result','warm_result'),('restore_terminal','warm_terminal'),
             ('restore_receipt','warm_restore_receipt'),('reference_receipt','warm_reference_receipt')]},restore_checkpoint=cr['checkpoint'])
        result={'role':role,'factory':factory,'old_weights_loaded':False,'complete':True,'source_unchanged':True,
            'policy_unchanged':True,'all_input_bookends':True,'test_data_used':False,'SCORE_rows':0,
            'plan':inputs[role+'_plan'],'claim':ref(role+'_CLAIM.json'),'counts':prior['limits'],
            'payload_guard':{'denied_attempts':0},'direction_io_firewall':{'denied_attempts':0},
            'trajectory':copy.deepcopy(trajectory)}
        docs[role+'_plan']=prior;docs[role+'_result']=result
        docs[role+'_terminal']={'status':'COMPLETE','exit_code':0,'source_unchanged':True,'test_data_used':False,
            'plan':inputs[role+'_plan'],'result':inputs[role+'_result'],'claim':result['claim']}
    def slot(refname,r):return {'receipt':inputs[refname],'checkpoint':r['checkpoint'],'receipt_document':r}
    docs['warm_result']['checkpoints']={'CURSOR001':slot('warm_restore_receipt',cr),'REFERENCE_CURSOR002':slot('warm_reference_receipt',rr)}
    docs['cold_result']['checkpoints']={'REPLAYED_CURSOR002':slot('cold_replay_receipt',ar)}
    docs['cold_result'].update(restored_full10_proof=cr['proof'],
        cold_parity={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True})
    # Known zero residual cells are legitimate; supported does not imply nonzero gradient.
    nonzero=np.zeros((48,7),dtype=np.int64);nonzero[0,0]=1
    docs['warm_result']['gradient_contact']={'known_counts':known.tolist(),
        'nonzero_direct_gradient_counts':nonzero.tolist(),'readout_weight_gradient_norm2':np.ones((48,7)).tolist(),
        'parameter_gradient_witness':{'encoder_data_gradient_L2':.25},'unknown_direct_gradient_zero':True,
        'old_one_bar_gradient_evidence_reused':False,'every_head_has_nonzero_gradient':False}
    return copy.deepcopy((plan,docs,spec))


def test_scientific_prerequisites_require_own_completed_full10_and_real_gradient_without_PT_IO(scientific_prerequisites):
    plan,docs,spec=scientific_prerequisites
    required=owner._scientific_prerequisites(plan,docs,spec)
    assert {r['path']for r in required}=={plan['inputs'][k]['path']for k in owner.SCI_PREREQUISITES}|{
        docs[k]['checkpoint']['path']for k in('warm_restore_receipt','warm_reference_receipt','cold_replay_receipt')}
    assert len(required)==12


@pytest.mark.parametrize('fault',['incomplete','source_changed','wrong_limits','wrong_factory','wrong_sources','wrong_axis',
    'wrong_technical_cursor','wrong_INITIAL','wrong_restore','wrong_receipt','full10_mismatch','same_process','outside_mismatch',
    'no_encoder_gradient','unknown_gradient','old_gradient','wrong_known_counts','unsupported_nonzero','nonzero_exceeds_known',
    'nonfinite_readout_gradient','zero_readout_gradient'])
def test_scientific_prerequisites_deny_missing_or_mismatched_mechanics(scientific_prerequisites,fault):
    plan,docs,spec=scientific_prerequisites;warm=docs['warm_result'];cold=docs['cold_result'];gradient=warm['gradient_contact']
    if fault=='incomplete':warm['complete']=False
    elif fault=='source_changed':docs['cold_terminal']['source_unchanged']=False
    elif fault=='wrong_limits':warm['counts']=dict(warm['counts'],optimizer_updates=1)
    elif fault=='wrong_factory':cold['factory']={'old_model':True}
    elif fault=='wrong_sources':docs['cold_plan']['source_owners']={}
    elif fault=='wrong_axis':cold['trajectory']['TRAIN_issue_ns_sha256']='0'*64
    elif fault=='wrong_technical_cursor':warm['trajectory']['schedule']['scope']='full_TRAIN_prefix'
    elif fault=='wrong_INITIAL':docs['warm_plan']['inputs']['initial_result']={'path':'old','sha256':'0'*64}
    elif fault=='wrong_restore':docs['cold_plan']['inputs']['restore_checkpoint']={'path':'old.pt','sha256':'0'*64}
    elif fault=='wrong_receipt':docs['warm_reference_receipt']['cursor']=1
    elif fault=='full10_mismatch':docs['cold_replay_receipt']['proof']['optimizer_state']='0'*64
    elif fault=='same_process':docs['cold_replay_receipt']['parent_process']=docs['warm_restore_receipt']['parent_process']
    elif fault=='outside_mismatch':docs['cold_replay_receipt']['outside']={}
    elif fault=='no_encoder_gradient':gradient['parameter_gradient_witness']['encoder_data_gradient_L2']=0.
    elif fault=='unknown_gradient':gradient['unknown_direct_gradient_zero']=False
    elif fault=='old_gradient':gradient['old_one_bar_gradient_evidence_reused']=True
    elif fault=='wrong_known_counts':gradient['known_counts'][0][0]=95
    elif fault=='unsupported_nonzero':gradient['nonzero_direct_gradient_counts'][-1][-1]=1
    elif fault=='nonzero_exceeds_known':gradient['nonzero_direct_gradient_counts'][0][0]=97
    elif fault=='nonfinite_readout_gradient':gradient['readout_weight_gradient_norm2'][0][0]=float('nan')
    else:gradient['readout_weight_gradient_norm2']=np.zeros((48,7)).tolist()
    with pytest.raises(ValueError):owner._scientific_prerequisites(plan,docs,spec)


def test_scientific_prerequisites_need_physical_preservation_of_all_typed_checkpoint_refs(scientific_prerequisites,monkeypatch):
    plan,docs,spec=scientific_prerequisites;required=owner._scientific_prerequisites(plan,docs,spec)
    files=copy.deepcopy(required);manifest={'plan':{'path':'backup_plan','sha256':'b'*64},'files':files}
    receipt={'manifest_sha256':'c'*64,'plan':manifest['plan'],'separate_mac_disk':True,'F_FULLFSYNC':True,
             'independent_member_readback':True,'members_verified':len(files)}
    refs={'FINAL':{'manifest':{'path':'manifest','sha256':'c'*64},'receipt':{'path':'receipt','sha256':'d'*64}}}
    monkeypatch.setattr(owner.base,'read',lambda r:manifest if r['path']=='manifest'else receipt)
    owner._physical_backups(refs,required)
    files.pop();receipt['members_verified']-=1
    with pytest.raises(ValueError,match='PHYSICAL_PRESERVATION_MEMBERS'):owner._physical_backups(refs,required)


def _reverse(plan):
    plan.update(schema_version=owner.REVERSE_SCHEMA,training_order_identity=owner.execution.REVERSE_ORDER_IDENTITY)
    if 'role'in plan:plan['name']=owner.execution.REVERSE_NAMES[plan['role']]
    return plan


def test_reverse_schedule_exact_mapping_and_technical_not_science_prefix():
    plan={'role':'scientific','recipe':{},'metadata':{'train_batch_support':{'batches':3694,'any_known_by_batch':[True]*3694}}}
    _reverse(plan);schedule=owner._schedule(plan)
    assert schedule['canonical_batch_order']==list(range(3693,-1,-1))
    assert schedule['scope']=='one_complete_reverse_whole_batch_full_TRAIN_pass'
    assert schedule['logical_batches']==3694 and schedule['update_flags']==[True]*3694
    plan['role']='warm';schedule=owner._schedule(plan)
    assert schedule['canonical_batch_order']==schedule['qualification_batch_order']==[3693,0]
    assert 'NOT_scientific_prefix'in schedule['scope']
    assert schedule['canonical_batch_order']!=[3693,3692]


@pytest.mark.parametrize('role',['warm','cold','scientific'])
@pytest.mark.parametrize('admitted',[False,True])
def test_reverse_gate_isolated_scope_schema_and_policy_node(monkeypatch,role,admitted):
    policy,plan,binding,q=_gate_fixture(role,admitted);_reverse(plan)
    work=policy['current_work'][owner.WORK]['multi_hour_path_alignment'];node=work.pop('next_native_runtime')
    work['order_control']=node;node['scope_authorization']=owner.ORDER_SCOPE
    node['source_qualification']={owner.REVERSE_SCHEMA:policy[plan['stage']]['source_qualification']}
    q['source_owner_scopes']={owner.REVERSE_SCHEMA:plan['source_owners']}
    monkeypatch.setattr(owner.base,'read',lambda _:q);monkeypatch.setattr(owner,'_physical_backups',lambda *_:None)
    owner.validate_gate(policy,plan,binding,admitted=admitted)
    node['scope_authorization']=owner.SCOPE
    with pytest.raises(ValueError,match='SCOPE_JOB'):owner.validate_gate(policy,plan,binding,admitted=admitted)


def test_reverse_scope_exact_original_factory_recipe_inputs_and_278_protected_owners():
    scope=owner.base.read(owner.ORDER_SCOPE)
    plan={'role':'warm','recipe':copy.deepcopy(scope['unchanged_recipe']),
        'inputs':{**scope['unchanged_core_inputs'],**scope['reused_full_INITIAL']},
        'source_owners':copy.deepcopy(scope['baseline_source_owners'])}
    _reverse(plan);spec=scope['baseline_model_contract'];owner._reverse_scope(plan,scope,spec)
    for fault in('order','name','recipe','normalization','INITIAL','factory','protected_owner'):
        candidate=copy.deepcopy(plan)
        if fault=='order':candidate['training_order_identity']='ascending'
        elif fault=='name':candidate['name']='M5_HORIZON_PATH_WARM_20261207_001'
        elif fault=='recipe':candidate['recipe']['optimizer']['lr']*=2
        elif fault=='normalization':candidate['inputs']['normalization']={'path':'other.json','sha256':'0'*64}
        elif fault=='INITIAL':candidate['inputs']['initial_result']={'path':'other.json','sha256':'0'*64}
        elif fault=='factory':
            with pytest.raises(ValueError):owner._reverse_scope(candidate,scope,{'old':'model'})
            continue
        else:candidate['source_owners'][next(iter(scope['frozen_other_runtime_owners']))]='0'*64
        with pytest.raises(ValueError):owner._reverse_scope(candidate,scope,spec)


def _reverse_prerequisites(plan,docs):
    _reverse(plan)
    for role in('warm','cold'):
        prior=docs[role+'_plan'];_reverse(prior)
        prior['limits']=owner.execution.role_limits(role,plan['recipe'],plan['metadata']['train_batch_support']['any_known_by_batch'],reverse=True)
        docs[role+'_result']['counts']=prior['limits']
        trajectory=docs[role+'_result']['trajectory'];trajectory['schema_version']=owner.REVERSE_SCHEMA+'_trajectory'
        trajectory['schedule']=owner._schedule({**plan,'role':role})
    for key,cursor in(('warm_restore_receipt',1),('warm_reference_receipt',2),('cold_replay_receipt',2)):
        docs[key]['selected_canonical_batches']=[3693,0];docs[key]['consumed_canonical_batches']=[3693,0][:cursor]
    return plan,docs


def test_reverse_SCI_requires_own_reverse_warm_cold_and_receipt_visit_prefix(scientific_prerequisites):
    plan,docs,spec=scientific_prerequisites;_reverse_prerequisites(plan,docs)
    assert len(owner._scientific_prerequisites(plan,docs,spec))==12
    for fault in('normal_schema','normal_order','ascending_receipt','wrong_prefix','wrong_cold_rows'):
        p,d=copy.deepcopy((plan,docs))
        if fault=='normal_schema':d['warm_plan']['schema_version']=owner.SCHEMA
        elif fault=='normal_order':d['cold_plan']['training_order_identity']='chronological'
        elif fault=='ascending_receipt':d['warm_restore_receipt']['selected_canonical_batches']=[0,3693]
        elif fault=='wrong_prefix':d['cold_replay_receipt']['consumed_canonical_batches']=[3693,3692]
        else:d['cold_result']['counts']={**d['cold_result']['counts'],'forward_rows':22}
        with pytest.raises(ValueError):owner._scientific_prerequisites(p,d,spec)


def test_reverse_mechanics_keeps_canonical_zero_96_gradient_probe_and_forward_owners_unchanged():
    import ast,subprocess,hashlib
    from pathlib import Path
    repo=Path(__file__).resolve().parents[1];file='gx1/audit/native_m5_horizon_path_study_v1.py'
    old=subprocess.check_output(['git','show','3b1c4075fd9d8a0eaaa279cb2f5bda8433516c83:'+file],cwd=repo,text=True)
    current=(repo/file).read_text()
    def functions(text):return {n.name:ast.get_source_segment(text,n)for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
    a,b=functions(old),functions(current)
    for name in('_context','_forward','_loss','step','score_packet','_readout','_gradient_probe'):
        assert a[name]==b[name],name
    assert 'take=np.arange(96,dtype=np.int64)'in b['_gradient_probe']
    scope=owner.base.read(owner.ORDER_SCOPE)
    capped='scripts/gx1_capped_run.sh'
    for name,h in scope['frozen_other_runtime_owners'].items():
        if name==capped:
            historical=subprocess.check_output(['git','show','3b1c4075fd9d8a0eaaa279cb2f5bda8433516c83:'+name],cwd=repo)
            assert hashlib.sha256(historical).hexdigest()==h,name
        else:assert owner.base.sha(repo/name)==h,name
    from gx1.contracts import native_m5_first_hit_opportunity_execution_v1 as first_side
    current_scope=owner.base.read(first_side.BATCH_ORDER_SCOPE);pin=current_scope['immutable_owners'][capped]
    assert pin['path']==str(repo/capped)and owner.base.sha(repo/capped)==pin['sha256']


def test_reverse_logical_cursor_tracks_update_flags_without_reinterpreting_canonical_id():
    from gx1.audit import native_future_state_training_v1 as train
    plan=_reverse({'role':'scientific','metadata':{'train_batch_support':{'batches':3694,'any_known_by_batch':[True]*3694}}})
    schedule=owner._schedule(plan)
    assert train.position(schedule,1)=={'logical_cursor':1,'completed_passes':0,'next_batch_in_pass':1,'optimizer_updates':1,'skipped_batches':0}
    assert schedule['canonical_batch_order'][:1]==[3693]
    assert train.position(schedule,3694)['completed_passes']==1
    assert train.position(schedule,3694)['optimizer_updates']==3694


def fixed_first_side_prefix_case(cursor=256):
    from tests.test_native_m5_first_hit_opportunity_execution_v1 import batch_order_test_identity
    from gx1.contracts import native_m5_first_hit_opportunity_execution_v1 as first
    identity=batch_order_test_identity();order=identity['canonical_batch_order']
    trajectory={'schema_version':first.FIRST_SIDE_SCHEMAS['training']+'_trajectory','model_function':first.FIRST_SIDE_MODEL_FUNCTION,'schedule':{'training_order_identity':identity,'scope':first.BATCH_ORDER_VISIT_SCOPE,'qualification_batch_order':[],'canonical_batch_order':order,'logical_batches':3694}}
    steps=[{'logical_index':i,'canonical_batch':k,'rows':22 if k==3693 else 96,'optimizer_update_applied':True}for i,k in enumerate(order[:cursor])]
    return trajectory,steps

@pytest.mark.parametrize('cursor',[1,256,3584,3694])
def test_first_side_fixed_permutation_checkpoint_consumed_prefix(cursor):
    trajectory,steps=fixed_first_side_prefix_case(cursor);actual=owner._fixed_first_side_checkpoint_prefix(trajectory,cursor,steps)
    assert actual==trajectory['schedule']['canonical_batch_order'][:cursor]
    assert(len(actual)==cursor and(actual[-1]==3693 if cursor==3694 else True))

@pytest.mark.parametrize('fault',['wrong_visit','wrong_logical','short_steps','wrong_rows','wrong_model','qualification_prefix','wrong_scope','bad_order_hash'])
def test_first_side_fixed_permutation_checkpoint_rejects_false_prefix(fault):
    trajectory,steps=fixed_first_side_prefix_case();cursor=len(steps)
    if fault=='wrong_visit':steps[1]['canonical_batch']=steps[2]['canonical_batch']
    elif fault=='wrong_logical':steps[1]['logical_index']=2
    elif fault=='short_steps':steps.pop()
    elif fault=='wrong_rows':steps[1]['rows']=22
    elif fault=='wrong_model':trajectory['model_function']='foreign'
    elif fault=='qualification_prefix':trajectory['schedule']['qualification_batch_order']=[0,3693]
    elif fault=='wrong_scope':trajectory['schedule']['scope']='one_complete_chronological_full_TRAIN_pass'
    else:trajectory['schedule']['training_order_identity']['canonical_batch_order_sha256']='0'*64
    with pytest.raises(ValueError):owner._fixed_first_side_checkpoint_prefix(trajectory,cursor,steps)

def test_first_side_fixed_prefix_does_not_reclassify_legacy_schedules():
    assert owner._fixed_first_side_checkpoint_prefix({'schedule':{'qualification_batch_order':[]}},1,[])is None
    assert owner._fixed_first_side_checkpoint_prefix({'schedule':{'training_order_identity':{'schema_version':'legacy_reverse'}}},1,[])is None
