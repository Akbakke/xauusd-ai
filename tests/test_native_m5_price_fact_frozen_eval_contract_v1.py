"""Synthetic metadata/guard checks for the distinct7250 frozen DEV route."""
import copy
from pathlib import Path

import pytest

from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as contract


def _plan(monkeypatch,tmp_path):
    monkeypatch.setattr(contract,'EVIDENCE',tmp_path)
    monkeypatch.setattr(contract,'SCOPE_PATH',tmp_path/(contract.NAME+'_SOURCE_SCOPE.json'))
    binding=lambda name:{'path':str(tmp_path/name),'sha256':'0'*64}
    inputs={key:binding(key+'.json')for key in contract.INPUTS}
    for key in('feature_archive','raw_tape'):inputs[key]=binding(key+'.npz')
    inputs['scope_authorization']=binding(contract.SCOPE_PATH.name)
    for role,name in(('data',contract.DATA_NAME),('initial',contract.INITIAL_NAME),('parent_scientific',contract.SCI_NAME)):
        inputs[role+'_result']=binding(name+'/RESULT.json');inputs[role+'_terminal']=binding(name+'/TERMINAL.json')
    inputs['initial_plan']=binding(contract.INITIAL_NAME+'_PLAN.json')
    inputs['parent_scientific_plan']=binding(contract.SCI_NAME+'_PLAN.json')
    inputs['initial_prediction']=binding(contract.INITIAL_NAME+'/INITIAL_PREDICTIONS.npz')
    inputs['checkpoint']=binding(contract.SCI_NAME+'/FINAL003694.pt')
    scope={'run_name':contract.NAME,'schema':contract.SCHEMA,'role':contract.ROLE,
        'model_function':contract.MODEL_FUNCTION,'source_preparation_authorized':True,
        'model_contract_sha256':'1'*64,'base_full_day_global_TRAIN_M':100,'global_TRAIN_M':120,
        'training_source_scope':binding('TRAIN_SCOPE.json'),
        'base_full_day_data':{key:binding('BASE_'+key+'.json')for key in('plan','result','terminal')},
        'data':{'name':contract.DATA_NAME,'result':inputs['data_result'],'terminal':inputs['data_terminal']},
        'own_INITIAL':{'name':contract.INITIAL_NAME,**{field:inputs[key]for field,key in
            (('plan','initial_plan'),('result','initial_result'),('terminal','initial_terminal'),('prediction','initial_prediction'))}},
        'scientific':{'name':contract.SCI_NAME,**{field:inputs[key]for field,key in
            (('plan','parent_scientific_plan'),('result','parent_scientific_result'),('terminal','parent_scientific_terminal'),
             ('checkpoint','checkpoint'),('receipt','checkpoint_receipt'))}}}
    for key in('execution_authorized','training_authorized','genuine_payload_reads_authorized',
        'genuine_native_model_or_optimizer_work_authorized','TEST_authorized'):scope[key]=False
    plan={'name':contract.NAME,'stage':contract.NAME.lower(),'schema_version':contract.SCHEMA,
        'kind':contract.KIND,'model_function':contract.MODEL_FUNCTION,'role':contract.ROLE,
        'profile':contract.PROFILE,'output_root':str(tmp_path/contract.NAME),'max_invocations':1,
        'inputs':inputs,'source_owners':{contract.WORKER:'0'*64},'source_owner_count':1,
        'operator':{'path':str(contract.REPO/contract.WORKER),'sha256':'0'*64},
        'source_qualification':binding('Q.json'),'metadata':{'rows':6024,'batch_geometry':contract.batch_geometry(),
            'lower_ns':contract.LOWER_NS,'upper_ns':contract.UPPER_NS,'observation_cutoff_ns':contract.UPPER_NS,
            'model_contract':{'contract_sha256':'1'*64,'model_function':contract.MODEL_FUNCTION,
                'raw_scalar_outputs':7250,'global_TRAIN_M':120},'runtime':{}},
        'execution':contract.execution_profile('frozen'),'limits':contract.role_limits(),
        'output_names':sorted(contract.OUTPUTS),'recipe':contract.old_execution.RECIPE}
    for key in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized',
        'TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed',
        'Entry_Exit_broker_orders_spending_promotion_authority'):plan[key]=False
    plan['physical_io']=contract.physical_io(plan)
    path=tmp_path/(contract.NAME+'_PLAN.json')
    monkeypatch.setattr(contract,'read_plan',lambda p,*_:scope if Path(p)==contract.SCOPE_PATH else plan)
    return plan,scope,path


def test_exact31_inputs_outputs_40targets16predictions21reports_and_unchanged_NN_IO(monkeypatch,tmp_path):
    plan,scope,path=_plan(monkeypatch,tmp_path)
    assert contract.launch_facts(path,'0'*64)['role']=='frozen_dev'
    assert len(plan['inputs'])==31 and len(plan['output_names'])==31
    assert len({n for n in plan['output_names']if n.startswith(('DIRECTION_PATH_METRICS_','PRICE_FACT_METRICS_'))})==21
    assert set(contract.PRICE_REPORT_NAMES.values())=={'PRICE_FACT_METRICS_MODEL.json','PRICE_FACT_METRICS_INITIAL.json','PRICE_FACT_METRICS_TRAIN.json'}
    assert plan['limits']['initial_prediction_arrays_decoded']==plan['limits']['prediction_arrays_readback']==16
    assert plan['limits']['target_arrays_readback']==40
    assert plan['limits']['direction_path_projection_calls']==plan['limits']['price_fact_projection_calls']==2
    assert plan['limits']['NN_forwards']==plan['limits']['native_projection_calls']==63
    assert plan['limits']['score_calls']==5 and plan['physical_io']['total_payload_opens']==20
    assert contract.batch_geometry()=={'rows':6024,'batch_rows':96,'batches':63,'tail_rows':72}
    assert all(plan['limits'][key]==0 for key in contract.ZERO_WORK)


@pytest.mark.parametrize('fault',['unbound_model','unbound_INITIAL','unbound_SCI','unbound_base','old_model',
    'optimizer','wrong_rows','wrong_prediction_count','wrong_output','wrong_parent','used_root'])
def test_unbound_or_old_scope_and_any_relaxed_envelope_fail_closed(monkeypatch,tmp_path,fault):
    plan,scope,path=_plan(monkeypatch,tmp_path)
    if fault=='unbound_model':scope['model_contract_sha256']=None
    elif fault=='unbound_INITIAL':scope['own_INITIAL']['prediction']=None
    elif fault=='unbound_SCI':scope['scientific']['receipt']=None
    elif fault=='unbound_base':scope['base_full_day_data']['result']=None
    elif fault=='old_model':plan['metadata']['model_contract']['raw_scalar_outputs']=6386
    elif fault=='optimizer':plan['limits']['optimizer_updates']=1
    elif fault=='wrong_rows':plan['metadata']['rows']=6023
    elif fault=='wrong_prediction_count':plan['limits']['prediction_arrays_readback']=13
    elif fault=='wrong_output':plan['output_names'].remove('PRICE_FACT_METRICS_TRAIN.json')
    elif fault=='wrong_parent':plan['inputs']['checkpoint']['path']=str(tmp_path/'OTHER.pt')
    else:Path(plan['output_root']).mkdir()
    with pytest.raises((ValueError,RuntimeError)):
        contract.launch_facts(path,'0'*64)


def test_protected_environment_runtime_200W_and_exactCLI_remain_required(monkeypatch,tmp_path):
    plan,scope,path=_plan(monkeypatch,tmp_path)
    env=contract.environment_binding(path,'0'*64);plan['metadata']['runtime']={'GPU':'planned'}
    bound={'plan':{'path':str(path),'sha256':'0'*64},'plan_value':plan,'preflight':True,
        'output_root':plan['output_root'],'policy':{},'documents':{},
        'payload_guard':{'physical_payload_opens':{}},'live_runtime':{'GPU':'planned'}}
    kwargs={'bound_metadata':bound,'environ':env,'argv':[str(contract.REPO/contract.WORKER),
        '--plan-json',str(path),'--plan-sha256','0'*64,'--preflight'],
        'cwd':contract.REPO,'executable':contract.REPO/'.venv/bin/python',
        'trainer_check':lambda:{'kernel':True},'power_check':lambda _:{'exact_power_verified_before_NN':True,'target_power_limit_w':200}}
    assert contract.require_execution(path,'0'*64,**kwargs)['forward_limit']==63
    bad=copy.deepcopy(kwargs);bad['environ']['GX1_NATIVE_UNBOUND_MODE']='true'
    with pytest.raises(ValueError,match='PROTECTED_ENV'):contract.require_execution(path,'0'*64,**bad)
    bad=copy.deepcopy(kwargs);bad['bound_metadata']['live_runtime']={'GPU':'changed'}
    with pytest.raises(ValueError,match='LIVE_RUNTIME'):contract.require_execution(path,'0'*64,**bad)
    bad=dict(kwargs);bad['power_check']=lambda _:{'exact_power_verified_before_NN':True,'target_power_limit_w':201}
    with pytest.raises(ValueError,match='SIGNED_200W'):contract.require_execution(path,'0'*64,**bad)


def test_frozen_DEV_reuses_current_canonical_DATA_INITIAL_and_SCI_names():
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    assert contract.INITIAL_NAME==execution.DATA_INITIAL_NAMES['initial']=='M5_PRICE_FACT_FULL_DAY_INITIAL_20261211_001'
    assert contract.DATA_NAME==execution.DATA_INITIAL_NAMES['data']
    assert contract.SCI_NAME==execution.TRAINING_NAMES['scientific']


@pytest.mark.parametrize('fault',['old_scope_name','old_result_path'])
def test_consumed_INITIAL001_cannot_be_new_frozen_DEV_baseline(monkeypatch,tmp_path,fault):
    plan,scope,path=_plan(monkeypatch,tmp_path)
    old='M5_PRICE_FACT_FULL_DAY_INITIAL_20261210_001'
    if fault=='old_scope_name':scope['own_INITIAL']['name']=old
    else:
        binding={'path':str(tmp_path/old/'RESULT.json'),'sha256':'0'*64}
        scope['own_INITIAL']['result']=binding;plan['inputs']['initial_result']=binding
    with pytest.raises(ValueError,match='ACTUAL_PARENT_SCOPE|EXACT_PARENT_RESULT_NAMESPACE'):
        contract.launch_facts(path,'0'*64)


def _matched_plan(monkeypatch,tmp_path):
    plan,scope,_=_plan(monkeypatch,tmp_path)
    name=contract.MATCHED_NAME
    root=tmp_path/name
    scope_path=tmp_path/(name+'_SOURCE_SCOPE.json')
    plan.update(name=name,stage=name.lower(),profile=contract.MATCHED_PROFILE,
        schema_version=contract.MATCHED_SCHEMA,output_root=str(root),
        limits=contract.role_limits(matched=True),output_names=sorted(contract.MATCHED_OUTPUTS))
    plan['inputs']['scope_authorization']={'path':str(scope_path),'sha256':'0'*64}
    candidate_name=contract.MATCHED_CANDIDATE_NAME
    candidate_root=tmp_path/candidate_name
    paths={'plan':tmp_path/(candidate_name+'_PLAN.json'),'result':candidate_root/'RESULT.json',
        'terminal':candidate_root/'TERMINAL.json','checkpoint':candidate_root/'FINAL003694.pt',
        'receipt':candidate_root/'FINAL003694_RECEIPT.json'}
    candidate={field:{'path':str(path),'sha256':'1'*64} for field,path in paths.items()}
    plan['source_qualification']={'path':str(tmp_path/(name+'_SOURCE_QUALIFICATION.json')),'sha256':'0'*64}
    scope.update(run_name=name,schema=contract.MATCHED_SCHEMA,storage_scope=contract.MATCHED_STORAGE_SCOPE,
        local_archive_operator={'path':str(contract.MATCHED_ARCHIVE_OPERATOR_PATH),'sha256':'1'*64},
        ablation_scientific={'name':candidate_name,'training_source_scope':{
            'path':str(contract.price_execution.ABLATION_SCI_005_SCOPE_PATH),'sha256':'1'*64},**candidate})
    for field,key in contract.ABLATION_PARENT_INPUTS.items():
        plan['inputs'][key]=candidate[field]
    plan['physical_io']=contract.physical_io(plan)
    monkeypatch.setattr(contract,'read_plan',lambda path,*_:scope if Path(path)==scope_path else plan)
    return plan,scope,tmp_path/(name+'_PLAN.json')


def test_matched_dev_shares_one_target_context_and_declares_two_frozen_arms(monkeypatch,tmp_path):
    plan,_,path=_matched_plan(monkeypatch,tmp_path)
    assert contract.launch_facts(path,'0'*64)['name']==contract.MATCHED_NAME
    assert plan['limits']['DEV_rows']==6024
    assert plan['limits']['NN_forwards']==plan['limits']['gate_forward_observations']==126
    assert plan['limits']['checkpoint_loads']==plan['limits']['calendar_rank_score_calls']==2
    assert plan['limits']['target_archive_writes']==plan['limits']['initial_prediction_archive_decodes']==1
    assert all(plan['limits'][key]==0 for key in contract.ZERO_WORK)
    assert plan['physical_io']['total_payload_opens']==27
    assert 'ABLATION/DEV_JUNE.npz' in plan['output_names']
    assert contract.MATCHED_REPORT in plan['output_names']


@pytest.mark.parametrize('fault',['same_FINAL','wrong_lineage','july','unbound_candidate_scope','partial_forward','wrong_storage','wrong_writer'])
def test_matched_dev_fails_closed_on_unmatched_metadata(monkeypatch,tmp_path,fault):
    plan,scope,path=_matched_plan(monkeypatch,tmp_path)
    if fault=='same_FINAL':
        plan['inputs']['ablation_checkpoint']=plan['inputs']['checkpoint']
    elif fault=='wrong_lineage':
        scope['ablation_scientific']['name']=contract.SCI_NAME
    elif fault=='july':
        plan['metadata']['observation_cutoff_ns']+=300_000_000_000
    elif fault=='unbound_candidate_scope':
        scope['ablation_scientific'].pop('training_source_scope')
    elif fault=='wrong_storage':
        scope['storage_scope']='separate_mac_disk'
    elif fault=='wrong_writer':
        scope['local_archive_operator']['path']=str(contract.price_execution.LOCAL_ARCHIVE_OPERATOR_PATH)
    else:
        plan['limits']['NN_forwards']=63
    with pytest.raises((RuntimeError,ValueError)):
        contract.launch_facts(path,'0'*64)
