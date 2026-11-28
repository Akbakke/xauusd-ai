"""Metadata for one declared M5-side-mean candidate; no execution or fit admission."""
import copy
from gx1.audit import native_future_state_step_observer_qualify_v1 as q

o=q.o;core=q.core;train=q.train;REPO=q.REPO;need=q.need
NAME='NATIVE_V3_M5_PRIMARY_SIDE_MEAN_20261128_001';STAGE=NAME.lower()
SELF='gx1/audit/native_future_state_m5_primary_side_mean_v1.py'
DESIGN={'path':str(o.E/'V3_M5_PRIMARY_SIDE_MEAN_DESIGN_20261128_003.json'),'sha256':'d02836f9580baeed534db7a866a0a8e6c0c2f8bf7d448b2a7c48d036c696413b'}
TRAINING_OBJECTIVE='M5_side_mean'
SOURCE_REFERENCE={'path':str(REPO/'configs/research/NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_20261128_001.json'),'sha256':'6c22985eb54f3c496bd314d66355806dc342eca4a720bf6518a8518302d67e87'}
CHANGED_NUMERICAL_OWNERS=frozenset(('gx1/contracts/market_state_ta_integrated_objective_v1.py','gx1/contracts/market_state_ta_integrated_model_v1.py','gx1/audit/qualify_native_m5_full_gc_direction_v1.py','gx1/audit/native_future_state_step_observer_v1.py','gx1/audit/native_future_state_training_v1.py'))
NEW_OWNERS=(SELF,'tests/test_native_m5_primary_side_mean_objective_v1.py','tests/test_native_m5_primary_side_mean_step_v1.py')


def first_pass_schedule(original,design):
    """Reuse the original first pass, without another shuffle or target-based selection."""
    old=original['schedule'];budget=design['first_learning_budget'];need(old['rows']==20727 and old['batches_per_pass']==216 and old['batch_rows']==96 and old['passes']==2 and old['contract_sha256']==budget['original_schedule']['contract_sha256'],'M5_SIDE_MEAN_ORIGINAL_SCHEDULE')
    schedule=copy.deepcopy(old);schedule.pop('contract_sha256')
    for key in ('cohort_takes','logical_step_rows','cohort_take_state_sha256_by_logical_batch','update_flags'):schedule[key]=schedule[key][:216]
    for key in ('raw_permutation_state_sha256_by_pass','actual_sorted_partition_stream_state_sha256_by_pass'):schedule[key]=schedule[key][:1]
    rows=[i for take in schedule['cohort_takes'] for i in take]
    need(len(rows)==len(set(rows))==20727 and sorted(rows)==list(range(20727)) and all(schedule['update_flags']) and schedule['cohort_take_state_sha256_by_logical_batch']==budget['original_schedule']['cohort_take_state_sha256_by_logical_batch'] and core.state_sha(schedule['cohort_takes'])==budget['original_schedule']['all216_takes_state_sha256'],'M5_SIDE_MEAN_EXACT_FIRST_PASS')
    schedule.update(schema_version='gx1_native_v3_m5_side_mean_one_pass_schedule_v1',passes=1,logical_batches=216,optimizer_updates=216,skipped_batches=0,original_issue_mix_plan=design['basis']['original_issue_mix_plan'],original_issue_mix_schedule_sha256=old['contract_sha256'],original_take_interval_inclusive=[0,215])
    return train.seal(schedule)


def candidate_metadata():
    """Recompute legacy and candidate identities from qualified JSON, without tensors."""
    from gx1.contracts.market_state_ta_integrated_model_v1 import native_future_state_model_contract
    from gx1.contracts.market_state_ta_integrated_objective_v1 import native_future_state_objective_contract,require_native_future_state_train_prior
    design=o.read(DESIGN);need(design['experiment_id']==NAME and design['stage']==STAGE and design['design_revision']==3 and design['candidate_count']==1,'M5_SIDE_MEAN_OWN_DESIGN')
    closed,producer,original,receipt_ref,receipt,legacy_identity=q.original_metadata();need(closed['plan']==design['basis']['original_issue_mix_plan'] and closed['result']==design['basis']['original_issue_mix_producer_result'] and closed['terminal']==design['basis']['original_issue_mix_producer_terminal'],'M5_SIDE_MEAN_ORIGINAL_PROVENANCE')
    meta=original['metadata'];prior=require_native_future_state_train_prior(o.read(meta['prior']),target_contract=meta['target_contract']);old_contract=native_future_state_objective_contract(target_contract=meta['target_contract']);new_contract=native_future_state_objective_contract(target_contract=meta['target_contract'],training_objective=TRAINING_OBJECTIVE)
    need(old_contract['contract_sha256']==prior['objective_contract_sha256']==original['model_contract']['objective_contract_sha256'] and old_contract['contract_sha256']!=new_contract['contract_sha256'],'M5_SIDE_MEAN_SEPARATE_LEGACY_PRIOR_TRAINING_IDENTITY')
    model=native_future_state_model_contract(meta['input_binding'],architecture=meta['architecture'],train_prior=prior,target_contract=meta['target_contract'],backbone_gradient_policy=None,training_objective=TRAINING_OBJECTIVE)
    need(model['objective_contract_sha256']==new_contract['contract_sha256'] and model['contract_sha256']!=original['model_contract']['contract_sha256'],'M5_SIDE_MEAN_NEW_MODEL_IDENTITY')
    input_reference={k:v for k,v in legacy_identity.items() if k!='model_contract_sha256'};need(input_reference==design['preserved']['input_only_identity_reference'],'M5_SIDE_MEAN_UNCHANGED_INPUT_COMPONENTS');identity={**input_reference,'model_contract_sha256':model['contract_sha256']}
    recipe=copy.deepcopy(original['recipe']);recipe['passes']=1;need(recipe['seed']==20260911 and recipe['train_batch_rows']==96 and recipe['optimizer']==design['first_learning_budget']['optimizer'] and recipe['gradient_clip_norm']==design['first_learning_budget']['gradient_clip_norm'],'M5_SIDE_MEAN_UNCHANGED_NUMERICAL_RECIPE')
    schedule=first_pass_schedule(producer,design);need(closed['value']['report']['scores']['PASS1']==design['evaluation']['reference_original_same_budget_PASS1'] and closed['value']['report']['starting_cursor']==0 and set(closed['value']['report']['checkpoint_receipts'])=={'1','432'},'M5_SIDE_MEAN_AUTHENTIC_PASS1_NO_216_CHECKPOINT')
    return {'design':DESIGN,'original_producer':{k:closed[k]for k in ('plan','result','terminal','claim','admitted_policy_snapshot')},'legacy_original':original,'metadata':copy.deepcopy(meta),'model_contract':model,'training_objective':TRAINING_OBJECTIVE,'training_objective_contract':new_contract,'legacy_prior_and_score_objective_contract':old_contract,'physical_input_identity':identity,'recipe':recipe,'schedule':schedule,'initial_reference':None,'fresh_INITIAL_required':True,'fresh_cold_full10_required':True,'initial_parameter_checkpoint_reused':False,'same_budget_original_PASS1':design['evaluation']['reference_original_same_budget_PASS1'],'backbone_gradient_policy':None,'execution_authorized':False,'training_authorized':False}


def current_source_inventory():
    """Account for the five declared opt-in owners; all other old owners stay byte-identical."""
    source=o.read(SOURCE_REFERENCE);need(len(source['source_owners'])==101,'M5_SIDE_MEAN_ORIGINAL_101_OWNERS');owners={}
    for name,digest in source['source_owners'].items():
        current=o.ref(REPO/name)['sha256'];need(name in CHANGED_NUMERICAL_OWNERS or current==digest,'M5_SIDE_MEAN_UNDECLARED_SOURCE_CHANGE:'+name);owners[name]=current
    owners.update({name:o.ref(REPO/name)['sha256'] for name in NEW_OWNERS})
    return owners
