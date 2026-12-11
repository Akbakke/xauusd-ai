"""Opt-in first-hit full-TRAIN INITIAL only; no authority or work at import."""
from __future__ import annotations
_FIREWALL=None
if __name__=='__main__':
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    _FIREWALL=install_native_m5_direction_io_firewall()
import argparse,json,math,os,signal,time,contextlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from gx1.contracts import native_m5_first_hit_opportunity_execution_v1 as execution
from gx1.audit import native_m5_price_path_research_v1 as base
from gx1.audit import native_m5_horizon_path_study_v1 as previous

SCHEMA='gx1_native_m5_first_hit_opportunity_initial_v1_plan'
ROLE='initial'
SELF='gx1/audit/native_m5_first_hit_opportunity_study_v1.py'
SCOPE={'path':str(execution.EVIDENCE/'M5_FIRST_HIT_NATIVE_INITIAL_SOURCE_SCOPE_20261207_001.json'),
       'sha256':'cc4cf5c711c8bb1e163dd841d059648495d5afba8ee223f6ce28d8460d046b68'}
LOGIT_KEY='m5_first_hit_hazard_logits'
MARK_KEY='m5_first_hit_risk_mean_atr'
VALID_KEY='m5_first_hit_prediction_valid'
FLAGS=('training_enabled','native_training_enabled','full_epoch_training_allowed','full_val_allowed',
       'native_launch_authorized','exit_training_and_evaluation_this_wave')
INPUTS={'scope_authorization','data_result','data_terminal','data_qualification','target_arrays',
        'target_certificate','task_contract','fit_statistics','feature_snapshot','feature_archive',
        'normalization','input_binding','recipe_reference'}


def need(ok,reason):
    if not bool(ok):raise ValueError('FIRST_HIT_INITIAL_'+reason)


def _count(counts,key,value=1):counts[key]+=value


def _source(plan):
    required={SELF,'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py',
        'gx1/contracts/native_m5_first_hit_opportunity_targets_v1.py','gx1/models/native_m5_first_hit_opportunity_v1.py',
        'gx1/audit/native_m5_horizon_path_study_v1.py','gx1/audit/native_m5_full_direction_study_v1.py',
        'gx1/audit/build_native_m5_ta_feature_cache_v1.py','gx1/contracts/immutable_event_authority_v1.py',
        'gx1/contracts/native_m5_direction_io_firewall_v1.py','gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh'}
    if execution.is_first_side(plan):required.add('gx1/audit/native_future_state_accuracy_bias_metrics_v1.py')
    if execution.is_joint(plan):required.update({'gx1/contracts/native_m5_low_adverse_targets_v1.py',
        'gx1/models/native_m5_low_adverse_mean_v1.py','gx1/contracts/market_state_ta_integrated_objective_v1.py',
        'gx1/audit/native_future_state_accuracy_bias_metrics_v1.py','gx1/audit/native_m5_first_hit_direction_audit_v1.py'})
    if execution.is_joint_training(plan)or execution.is_dynamic_training(plan):required.update({'gx1/audit/native_future_state_training_v1.py','gx1/audit/qualify_native_m5_full_gc_direction_v1.py'})
    owners=plan['source_owners']
    need(type(owners)is dict and required<=set(owners)and type(plan['source_owner_count'])is int
         and len(owners)==plan['source_owner_count'],'SOURCE_OWNER_SET')
    for name,digest in owners.items():
        path=base.REPO/name
        need(not Path(name).is_absolute()and '..'not in Path(name).parts and path.is_file()
             and not path.is_symlink()and path.resolve()==path and base.sha(path)==digest,'SOURCE_BYTES:'+name)
    need(plan['operator']=={'path':str(base.REPO/SELF),'sha256':owners[SELF]},'EXACT_OPERATOR')


def validate_gate(policy,plan,binding,*,admitted):
    if execution.is_first_side(plan):return _first_side_gate(policy,plan,binding,admitted=admitted)
    need(plan['role']==ROLE and all(policy.get(k)is False for k in FLAGS),'INITIAL_ROLE_GLOBAL_FLAGS')
    work=policy['current_work']['direction_low_adverse_work']
    node=work['multi_hour_path_alignment']['first_hit_learning_task']['initial_baseline']
    gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get(ROLE,{})
    need(node['scope_authorization']==SCOPE and node['source_preparation_authorized']is True
         and job.get('stage')==plan['stage']and job.get('plan')==binding
         and node.get('source_qualification')==gate.get('source_qualification')==plan['source_qualification'],'NORMATIVE_SCOPE_ROLE_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')
         and gate.get('execution_authorized')is admitted
         and all(gate.get(k)is False for k in('training_authorized','bounded_optimizer_updates_authorized',
             'scientific_fit_authorized','relaunch_authorized','TEST_authorized'))and gate.get('plan')==binding
         and all(type(gate.get(k))is int and gate[k]==v for k,v in
             {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),'EXACT_ZERO_UPDATE_ONE_USE_GATE')
    q=base.read(plan['source_qualification'])
    need(q.get('status')=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q.get('operator')==plan['operator']
         and q.get('source_commit')==plan['source_commit']and q.get('scope_authorization')==SCOPE
         and q.get('source_owner_scopes',{}).get(SCHEMA)==plan['source_owners'],'SOURCE_QUALIFICATION')
    if admitted:
        need(work.get('active_stage')==plan['stage']and work.get('active_plan')==binding
             and work.get('prepared_plan')is None and gate.get('SOURCE_backup_verified')is True,'ACTIVE_PHYSICAL_SOURCE')
        required=[binding,plan['source_qualification'],plan['operator']]+[v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json']
        required += [{'path':str(base.REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]
        previous._physical_backups({'SOURCE':gate['SOURCE_backup']},required)


def inspect(path,sha256,*,admitted):
    if Path(path).name in{v+'_PLAN.json'for v in execution.FIRST_SIDE_NAMES.values()}:return _inspect_first_side(path,sha256,admitted=admitted)
    from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as targets
    from gx1.models import native_m5_first_hit_opportunity_v1 as model
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    facts=execution.launch_facts(path,sha256);plan=execution.read_plan(path,sha256)
    binding={'path':str(path),'sha256':sha256};guard=previous.payload_guard(plan)
    need(Path.cwd().resolve()==base.REPO and base.git('branch','--show-current')=='work/gx1-current'
         and plan['source_commit']==base.git('rev-parse','HEAD'),'CURRENT')
    dirty=set(base.git('diff','--name-only').splitlines())|set(base.git('diff','--cached','--name-only').splitlines())
    need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'FROZEN_SOURCE');_source(plan)
    need(set(plan['inputs'])==INPUTS and plan['inputs']['scope_authorization']==SCOPE,'EXACT_THIRTEEN_INPUTS')
    docs={k:base.read(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'}
    scope=docs['scope_authorization'];reuse=scope['reuse']
    need(all(plan['source_owners'].get(name)==value['sha256']for name,value in scope['frozen_sources'].items()if name!='scripts/gx1_capped_run.sh'),'FROZEN_REUSED_OWNERS')
    need(scope['proposed_role']==plan['role']==ROLE and scope['proposed_plan_schema']==SCHEMA
         and scope['source_preparation_and_focused_CPU_tests_authorized']is True
         and scope['genuine_payload_reads_authorized']is scope['genuine_native_backbone_construction_or_forward_authorized']is False
         and scope['future_INITIAL_limits']==plan['limits']==execution.role_limits()
         and sorted(scope['future_INITIAL_outputs'])==plan['output_names']==execution.output_names()
         and scope['future_INITIAL_envelope']==plan['execution']and scope['prediction_array_keys']==['issue_ns','source_rows',LOGIT_KEY,MARK_KEY,VALID_KEY],'EXACT_SCOPE_INITIAL')
    for key in('data_result','feature_snapshot','feature_archive','normalization','input_binding'):
        need(plan['inputs'][key]==reuse[key],'SCOPED_REUSE:'+key)
    need(plan['inputs']['recipe_reference']==reuse['historical_INITIAL_recipe_and_mechanics_only']
         and plan['recipe']==reuse['recipe']==docs['recipe_reference']['recipe']
         and plan['architecture']==reuse['architecture']==docs['recipe_reference']['architecture'],'HISTORICAL_RECIPE_MECHANICS_ONLY')
    data,terminal,q=docs['data_result'],docs['data_terminal'],docs['data_qualification']
    need(data['complete']is data['data_qualified']is data['model_ready']is True and data['test_data_used']is False
         and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['test_data_used']is False
         and terminal['result']==plan['inputs']['data_result']and terminal['claim']==data['claim']and terminal['plan']==data['plan'],'COMPLETED_OWN_DATA')
    for key,output in(('target_arrays','first_hit_targets'),('target_certificate','target_certificate'),
                      ('task_contract','task_contract'),('fit_statistics','fit_statistics'),('data_qualification','data_qualification')):
        need(data['outputs'][output]==reuse['data_outputs'][output]==plan['inputs'][key],'OWN_DATA_OUTPUT:'+key)
    task,cert,stats=targets.require_model_data(docs['task_contract'],docs['target_certificate'],docs['fit_statistics'])
    need(task['rows']==q['rows']==execution.TRAIN_ROWS and task['horizon_minutes']==q['horizon_minutes']==execution.HORIZON_MINUTES
         and task['nominal_batch_rows']==96 and cert['population_role']=='TRAIN'and cert['source_ref']==plan['inputs']['target_arrays']
         and q['schema_version']=='gx1_h48_first_hit_task_data_v1_plan_data_qualification'
         and q['model_ready']is q['data_qualified']is q['all_issue_axis_and_UNKNOWN_preserved']is True
         and q['input_normalization_refit']is q['future_target_metadata_as_forward_input']is False
         and q['input_normalization']==plan['inputs']['normalization']and q['input_binding']==plan['inputs']['input_binding']
         and q['output_array_headers']==cert['array_headers']and q['batch_support']==stats['batch_support']==plan['metadata']['batch_support'],
         'FULL_TRAIN_COMPACT_DATA_IDENTITY')
    snapshot=docs['feature_snapshot'];need(snapshot['archive']==plan['inputs']['feature_archive']and len(snapshot['arrays'])==27,'GENUINE_FEATURE_SNAPSHOT')
    spec=model.contract(input_normalization=docs['normalization'],input_binding=docs['input_binding'],
        architecture=plan['architecture'],task_contract=task,target_certificate=cert,fit_statistics=stats)
    need(spec==plan['metadata']['model_contract'],'EXACT_NEW_MODEL_CONTRACT')
    backups=plan['existing_input_physical_backup']
    need(reuse['data_preservation']['FINAL']in backups.values(),'OWN_DATA_FINAL_PRESERVED')
    previous._physical_backups(backups,[plan['inputs'][key]for key in('feature_archive','target_arrays')])
    pref=base.ref(base.POLICY);validate_gate(base.read(pref),plan,binding,admitted=admitted)
    import torch
    need(not torch.cuda.is_initialized()and guard['physical_payload_opens']=={},'METADATA_NO_CUDA_OR_PAYLOAD')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':plan,'policy':pref,'output_root':facts['output_root'],
        'preflight':not admitted,'live_runtime':live,'payload_guard':guard,'documents':docs}


def batch_support(target,opened):
    n=len(target['issue_ns']);lead=np.arange(1,opened.shape[1]+1)[None,:,None]
    result={'nominal_batch_rows':96,'batches':(n+95)//96,'tail_rows':n-((n+95)//96-1)*96,
            'any_risk_by_batch':[],'risk_cells_by_batch':[],'exact_events_by_batch':[]}
    for left in range(0,n,96):
        end=target['risk_end_lead'][left:left+96]
        risk=int((opened[left:left+96,:,None]&(lead<=end[:,None,:])).sum())
        result['any_risk_by_batch'].append(risk>0);result['risk_cells_by_batch'].append(risk)
        result['exact_events_by_batch'].append(int((target['event_lead'][left:left+96]>0).sum()))
    return result


def _context(plan,docs,counts):
    if execution.is_direction_path_training(plan):return _direction_path_training_context(plan,docs,counts)
    if execution.is_dynamic_training(plan):return _dynamic_training_context(plan,docs,counts)
    if execution.is_joint(plan):return _joint_context(plan,docs,counts)
    from gx1.audit import build_native_m5_ta_feature_cache_v1 as cache
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as targets
    provider=cache.load_snapshot(plan['inputs']['feature_snapshot'])
    _count(counts,'feature_archive_decodes');_count(counts,'feature_arrays_decoded',27);_count(counts,'context_loads')
    task,cert=docs['task_contract'],docs['target_certificate'];target=old.decode_npz(plan['inputs']['target_arrays'],cert['array_headers'])
    _count(counts,'target_archive_decodes');_count(counts,'target_arrays_decoded',9)
    first_side=execution.is_first_side(plan)
    rows=targets.validate_arrays(target,task['ledger_task']if first_side else task)
    for array in target.values():array.flags.writeable=False
    norm,binding=docs['normalization'],docs['input_binding'];positions=np.searchsorted(provider.issue_ns,target['issue_ns'])
    need(provider.input_binding(norm)==binding and np.all(positions<len(provider.issue_ns))
         and np.array_equal(provider.issue_ns[positions],target['issue_ns'])
         and np.array_equal(provider.source_row[positions],target['source_rows'])and provider.input_ready[positions].all(),'EXACT_PROVIDER_COMPACT_JOIN')
    opened=targets.first_side_supervision(target,task['horizon_minutes'])if first_side else targets.declared_open_mask(target['issue_ns'],task['horizon_minutes'])
    support=first_side_batch_support(opened[1])if first_side else batch_support(target,opened)
    if first_side:
        for key,array in zip(('first_UP','first_side_known'),opened):need(base.digest(array)==cert['supervision_headers'][key]['sha256'],'ACTUAL_FIRST_SIDE_SUPERVISION:'+key)
    need(support==docs['fit_statistics']['batch_support']==plan['metadata']['batch_support'],'ACTUAL_ALL_BATCH_SUPPORT')
    return {'provider':provider,'normalization':norm,'input_binding':binding,'target':target,
            'statistics':docs['fit_statistics'],'rows':rows,'declared_open':opened,'first_side':first_side}


def _forward(model,ctx,take,counts):
    import torch
    from gx1.models.entry_v10 import entry_v10_ctx_hybrid_transformer as body
    from gx1.contracts.market_state_ta_integrated_model_v1 import _native_bar_feature_keys
    raw=ctx['provider'].gather(ctx['target']['source_rows'][take],max_rows=len(take))
    need(set(raw)==set(_native_bar_feature_keys(ctx['input_binding']))and len(raw)==9
         and all(len(v)==len(take)and v.dtype in(np.dtype('float32'),np.dtype('int64'))and np.isfinite(v).all()for v in raw.values()),'NINE_GENUINE_FEATURES')
    _count(counts,'provider_packet_gathers');device=next(model.parameters()).device
    with torch.autocast(device_type=device.type,enabled=False),body.model_finite_check_scope('grouped'):
        out=model(**{key:torch.from_numpy(value).to(device)for key,value in raw.items()})
    _count(counts,'NN_forwards');_count(counts,'forward_rows',len(take));h=len(model.research_objective['horizon_minutes'])
    if model.research_objective.get('model_function')==execution.DYNAMIC_MODEL_FUNCTION:return _dynamic_forward_output(out,len(take),device)
    if _joint_model(model):return _joint_forward_output(out,len(take),device)
    if _first_side_model(model):
        need(set(out)=={FIRST_SIDE_LOGIT_KEY,FIRST_SIDE_VALID_KEY}and out[FIRST_SIDE_LOGIT_KEY].dtype==torch.float32
            and out[FIRST_SIDE_VALID_KEY].dtype==torch.bool and out[FIRST_SIDE_LOGIT_KEY].shape==out[FIRST_SIDE_VALID_KEY].shape==(len(take),h)
            and bool(torch.isfinite(out[FIRST_SIDE_LOGIT_KEY]).all())and bool(out[FIRST_SIDE_VALID_KEY].all()),'FIRST_SIDE_RAW_FORWARD')
        return out
    need(set(out)=={LOGIT_KEY,MARK_KEY,VALID_KEY}and out[LOGIT_KEY].dtype==out[MARK_KEY].dtype==torch.float32
         and out[VALID_KEY].dtype==torch.bool and out[LOGIT_KEY].shape==out[VALID_KEY].shape==(len(take),h,2)
         and out[MARK_KEY].shape==(len(take),h,2,2)and bool(torch.isfinite(out[LOGIT_KEY]).all())
         and bool(torch.isfinite(out[MARK_KEY]).all())and bool(out[VALID_KEY].all())
         and bool((out[MARK_KEY][...,0]>=0).all())and bool((out[MARK_KEY][...,1]>=out[MARK_KEY][...,0]).all()),'FIRST_HIT_RAW_FORWARD')
    return out


def _components(out,target,take,statistics,opened):
    import torch
    from gx1.models.native_m5_first_hit_opportunity_v1 import observed_prefix_loss,first_side_loss
    if statistics.get('schema_version')=='gx1_native_m5_first_side_conditional_targets_v1_FIT_statistics':
        device=out[FIRST_SIDE_LOGIT_KEY].device
        return first_side_loss(out[FIRST_SIDE_LOGIT_KEY],*(torch.as_tensor(v[take].copy(),device=device)for v in opened),statistics)
    device=out[LOGIT_KEY].device
    compact={key:torch.as_tensor(target[key][take],device=device)for key in('risk_end_lead','event_lead','risk_mark_atr')}
    return observed_prefix_loss(out[LOGIT_KEY],out[MARK_KEY],compact,statistics,torch.as_tensor(opened[take],device=device))


def _score_accumulator(h):
    return {'observed_prefix_NLL_sums':np.zeros((h,2),np.float64),
        'hazard_exposure_counts':np.zeros((h,2),np.int64),'event_counts':np.zeros((h,2),np.int64),
        'mark_counts':np.zeros((h,2),np.int64),'raw_mark_squared_sums':np.zeros((2,2),np.float64),
        'normalized_mark_squared_sums':np.zeros((2,2),np.float64),'evaluation_all_null_batches':0}


def _add_components(total,packet):
    for key in total:
        if key=='evaluation_all_null_batches':total[key]+=int(packet['all_null_batch'])
        else:total[key]+=packet[key].detach().cpu().numpy()


def _f64_constant_mark_sse(target,statistics):
    mean=np.asarray(statistics['mark_mean_atr_float64'],np.float64);sse=np.zeros((2,2),np.float64)
    for left in range(0,len(target['issue_ns']),96):
        event=target['event_lead'][left:left+96];rr,ss=np.nonzero(event>0);jj=event[rr,ss].astype(np.int64)-1
        residual=mean[jj,ss]-target['risk_mark_atr'][left:left+96][rr,ss]
        for side in range(2):sse[side]+=np.sum(residual[ss==side]**2,axis=0,dtype=np.float64)
    return sse


def _score_report(total,target,statistics):
    exposure=total['hazard_exposure_counts'];events=total['event_counts'];n=len(target['issue_ns'])
    need(np.array_equal(exposure,np.asarray(statistics['hazard_exposure_counts']))
         and np.array_equal(events,np.asarray(statistics['event_counts']))
         and np.array_equal(total['mark_counts'],events),'WHOLE_TRAIN_OWN_COHORT_COUNTS')
    denominator=2*n;need(denominator==statistics['global_trajectory_denominator'],'OWN_2N_DENOMINATOR')
    def report(nll,raw,normalized):
        numerator=math.fsum(nll.flat)+0.5*math.fsum(normalized.flat)
        return {'observed_prefix_NLL_sums':nll.tolist(),'hazard_exposure_counts':exposure.tolist(),
            'event_counts':events.tolist(),'mark_counts':events.tolist(),'raw_mark_squared_sums':raw.tolist(),
            'normalized_mark_squared_sums':normalized.tolist(),'numerator':numerator,'denominator':denominator,
            'objective':numerator/denominator,'aggregation':'component_SUMS_divided_by_own_2N'}
    priors=np.asarray(statistics['hazard_probability_float64'],np.float64)
    reference_nll=-events*np.log(priors)-(exposure-events)*np.log1p(-priors)
    reference_raw=_f64_constant_mark_sse(target,statistics);rms=np.asarray(statistics['global_mark_rms_atr_float64'],np.float64)
    return {'schema_version':SCHEMA+'_frozen_observed_prefix_scores','population_role':'TRAIN','rows':n,
        'horizon_minutes':statistics['horizon_minutes'],'side_order':statistics['side_order'],'mark_order':statistics['mark_order'],
        'references':{'model_F32':report(total['observed_prefix_NLL_sums'],total['raw_mark_squared_sums'],total['normalized_mark_squared_sums']),
            'frozen_TRAIN_F64_constant':report(reference_nll,reference_raw,reference_raw/(rms*rms))},
        'evaluation_all_null_batches':total['evaluation_all_null_batches'],'all_issue_axis_and_UNKNOWN_preserved':True,
        'true_event_marks_only':True,'predicted_probability_weight_on_mark_loss':False,'batch_scaled_losses_averaged':False,
        'target_statistics_fits':0,'generalization_or_economic_edge_proven':False,
        'F64_constant_is_not_GPU_sigmoid_bitidentity_claim':True}


def _state(model):
    from gx1.audit.native_m5_full_direction_study_v1 import cuda_state
    return cuda_state(model)


def _outside(model):
    from gx1.audit.native_m5_full_direction_study_v1 import _qualification_outside
    return _qualification_outside(model)


def _readout(model,ctx,counts,root):
    if ctx.get('joint'):return _joint_readout(model,ctx,counts,root)
    if ctx.get('first_side'):return _first_side_readout(model,ctx,counts,root)
    import torch
    from gx1.audit import native_m5_full_direction_study_v1 as old
    before,outside=_state(model),_outside(model);n=ctx['rows'];target=ctx['target'];h=len(model.research_objective['horizon_minutes'])
    prediction={LOGIT_KEY:np.empty((n,h,2),np.float32),MARK_KEY:np.empty((n,h,2,2),np.float32),
        VALID_KEY:np.empty((n,h,2),bool),'issue_ns':target['issue_ns'],'source_rows':target['source_rows']}
    total=_score_accumulator(h)
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,96):
                take=np.arange(left,min(left+96,n),dtype=np.int64);out=_forward(model,ctx,take,counts)
                need(torch.equal(out[LOGIT_KEY],model.first_hit_initial_latent_bias[...,0][None].expand_as(out[LOGIT_KEY]))
                     and torch.equal(out[MARK_KEY],model.first_hit_initial_mark_mean_atr[None].expand_as(out[MARK_KEY])),'ACTUAL_DEVICE_F32_FACTORY_OUTPUTS')
                for key in(LOGIT_KEY,MARK_KEY,VALID_KEY):prediction[key][take]=out[key].cpu().numpy()
                _add_components(total,_components(out,target,take,ctx['statistics'],ctx['declared_open']))
    finally:
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(_state(model)==before and _outside(model)==outside,'READOUT_STATE_RNG_MODES')
    metrics=_score_report(total,target,ctx['statistics']);_count(counts,'score_calls')
    saved=old._publish_qualification_npz(root,'INITIAL_PREDICTIONS.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):_count(counts,key)
    need(_state(model)==before and _outside(model)==outside,'SCORING_STATE_BOOKENDS')
    return {'prediction':saved,'metrics':metrics,'state_RNG_modes_preserved':True,
        'actual_device_raw_logits_and_marks_match_factory_exactly':True,'all_raw_published_arrays_finite':True}


def execute(plan,binding,root,docs,counts):
    if execution.is_joint(plan)and plan['role']=='data':return _execute_joint_data(plan,docs,root,counts)
    if execution.is_first_side(plan)and plan['role']=='data':return _execute_first_side_data(plan,docs,root,counts)
    import torch
    from gx1.models import native_m5_first_hit_opportunity_v1 as first_hit
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(plan['role']==ROLE,'NO_TRAINING_ROLE');ctx=_context(plan,docs,counts);runtime=core.future_cuda_seed_and_runtime(plan)
    factory_builder=first_hit.build_first_side_model if execution.is_first_side(plan)else first_hit.build_model
    if execution.is_joint(plan):
        from gx1.models.native_m5_low_adverse_mean_v1 import build_joint_model
        factory_builder=build_joint_model
    model=factory_builder(input_normalization=ctx['normalization'],input_binding=ctx['input_binding'],
        architecture=plan['architecture'],task_contract=docs['task_contract'],target_certificate=docs['target_certificate'],
        fit_statistics=docs['fit_statistics'],device=torch.device('cuda:0'))
    _count(counts,'model_constructions');need(model.research_objective==plan['metadata']['model_contract'],'FRESH_FIRST_HIT_MODEL_IDENTITY')
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':model.research_objective,
        'factory_state':_state(model),'outside':_outside(model),'optimizer_parameter_names':[n for n,_ in model.trainable_named_parameters()]}
    readout=_readout(model,ctx,counts,root)
    capsule={'schema_version':(plan['schema_version']if execution.is_first_side(plan)or execution.is_joint(plan)else SCHEMA)+'_factory_checkpoint','plan':binding,'model_function':plan.get('model_function',execution.MODEL_FUNCTION),
        'model_contract':model.research_objective,'model_state':model.state_dict(),'rng_state':core.training_rng(),
        'named_modes':factory['factory_state']['modes'],'optimizer_parameter_names':factory['optimizer_parameter_names'],
        'optimizer_state':None,'scheduler_state':None,'optimizer_updates':0,'authority':factory['authority']}
    saved=core.publish_checkpoint(root/'INITIAL.pt',capsule);checked=torch.load(saved['path'],map_location='cpu',weights_only=True)
    need(core.state_sha(checked)==core.state_sha(capsule),'OWN_INITIAL_CAPSULE_DISK_TREE');model.load_state_dict(checked['model_state'],strict=True)
    need(_state(model)==factory['factory_state']and _outside(model)==factory['outside'],'INITIAL_FRESH_STATE_BOOKENDS')
    for key in('checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips','model_restores'):_count(counts,key)
    return {'factory':factory,'initial_checkpoint':saved,'readout':readout,'old_weights_loaded':False,
            'training_performed':False,'runtime':runtime}


def run(path,sha256,*,preflight=False):
    need(type(_FIREWALL)is dict and _FIREWALL.get('denied_attempts')==0,'NAMED_FIREWALL_REQUIRED')
    bound=inspect(path,sha256,admitted=not preflight);plan=bound['plan_value'];root=Path(bound['output_root'])
    proof=execution.require_execution(path,sha256,plan['role'],bound_metadata=bound)
    if preflight:return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL','plan':bound['plan'],'execution':proof}
    root.mkdir();claim=base.publish_json(root,'CLAIM.json',{'plan':bound['plan'],'policy':bound['policy'],
        'role':plan['role'],'pid':os.getpid(),'observed_utc':datetime.now(timezone.utc).isoformat(),'execution':proof})
    counts=dict.fromkeys(plan['limits'],0);guard=bound['payload_guard'];guard['enabled']=True
    def timeout(_s,_f):raise TimeoutError('FIRST_HIT_INITIAL_DEADLINE_CONSUMED_NO_AUTO_RELAUNCH')
    old_alarm=signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);started=time.monotonic()
    try:
        report=execute(plan,bound['plan'],root,bound['documents'],counts)
        if not execution.is_joint(plan):need(counts==plan['limits'],'EXACT_ZERO_UPDATE_WORK_COUNTS')
        need(base.ref(base.POLICY)==bound['policy'],'POLICY_BOOKEND');_source(plan)
        need(base.ref(path)==bound['plan']and base.ref(plan['source_qualification']['path'])==plan['source_qualification'],'PLAN_Q_BOOKENDS')
        for key,ref in plan['inputs'].items():need(base.ref(ref['path'])==ref,'INPUT_BOOKEND:'+key)
        if execution.is_joint(plan):
            if plan['role']=='data':_count(counts,'NPZ_file_SHA_checks',2)
            need(counts==plan['limits'],'EXACT_ZERO_UPDATE_WORK_COUNTS')
        need(guard['physical_payload_opens']==plan['physical_io']['per_path_open_counts']
             and guard['denied_attempts']==_FIREWALL['denied_attempts']==0,'EXACT_PHYSICAL_IO')
        need({p.name for p in root.iterdir()}==set(plan['output_names'])-{'RESULT.json','TERMINAL.json'},'EXACT_OUTPUT_INVENTORY')
        result=base.publish_json(root,'RESULT.json',{'schema_version':(plan['schema_version']if execution.is_first_side(plan)or execution.is_joint(plan)else SCHEMA)+'_result','complete':True,'role':plan['role'],
            'plan':bound['plan'],'claim':claim,**report,'counts':counts,'elapsed_seconds':time.monotonic()-started,
            'execution':proof,'payload_guard':guard,'direction_io_firewall':_FIREWALL,'source_unchanged':True,
            'policy_unchanged':True,'all_input_bookends':True,'plan_unchanged':True,'source_qualification_unchanged':True,
            'scope_authorization':plan['inputs']['scope_authorization'],'test_data_used':False,'SCORE_rows':0,'generalization_proven':False,'economic_edge_proven':False})
        terminal={'status':'COMPLETE','exit_code':0,'plan':bound['plan'],'claim':claim,'result':result,
                  'source_unchanged':True,'test_data_used':False};base.publish_json(root,'TERMINAL.json',terminal);return terminal
    except BaseException as exc:
        base.publish_json(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':bound['plan'],'claim':claim,
            'counts':counts,'error_type':type(exc).__name__,'error':str(exc),'source_unchanged':None,'test_data_used':False});raise
    finally:guard['enabled']=False;signal.alarm(0);signal.signal(signal.SIGALRM,old_alarm)


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False);parser.add_argument('--plan-json',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    print(json.dumps(run(args.plan_json,args.plan_sha256,preflight=args.preflight),sort_keys=True))



# BEGIN exact first-hit training extension; INITIAL bodies unchanged, sole main guard stays final.
TRAINING_SCHEMA='gx1_native_m5_first_hit_opportunity_training_v1_plan'
TRAINING_SCOPE={'path':str(execution.EVIDENCE/'M5_FIRST_HIT_NATIVE_TRAINING_SOURCE_SCOPE_20261207_001.json'),
    'sha256':'b8c3a0633af3d23e61532bbea15f4d4a0077334e6490f5945eeb4f4de3b44220'}
TRAINING_NAMES={'warm':'M5_FIRST_HIT_TASK_WARM_20261207_001','cold':'M5_FIRST_HIT_TASK_COLD_20261207_001',
    'scientific':'M5_FIRST_HIT_TASK_SCI_20261207_001'}
TRAINING_CORE_INPUTS=INPUTS|{'initial_result','initial_terminal'}
TRAINING_SCI_INPUTS={'warm_plan','warm_result','warm_terminal','cold_plan','cold_result','cold_terminal',
    'warm_restore_receipt','warm_reference_receipt','cold_replay_receipt'}


def _training_schedule(plan):
    if execution.is_direction_path_training(plan):return _direction_path_training_schedule(plan)
    if execution.is_dynamic_training(plan):return _dynamic_training_schedule(plan)
    if execution.is_joint_training(plan):return _joint_training_schedule(plan)
    if execution.is_batch_order_candidate(plan):return _batch_order_schedule(plan)
    support=plan['metadata']['batch_support'];b=support['batches'];technical=plan['role']in('warm','cold')
    order=[0,b-1]if technical else list(range(b));key='any_first_side_by_batch'if execution.is_first_side(plan)else'any_risk_by_batch';flags=[support[key][i]for i in order]
    return {'batch_rows':96,'batches_per_pass':b,'tail_rows':support['tail_rows'],'logical_batches':len(order),
        'update_flags':flags,'passes':1,'qualification_batch_order':order if technical else[],
        'scope':'first_and_last_whole_issue_batches_NOT_scientific_prefix'if technical else'one_complete_chronological_full_TRAIN_pass'}


def _training_trajectory(plan,model,ctx):
    if execution.is_direction_path_training(plan):return _direction_path_training_trajectory(plan,[n for n,_ in model.trainable_named_parameters()])
    if execution.is_dynamic_training(plan):
        return _dynamic_training_trajectory(plan,[n for n,_ in model.trainable_named_parameters()])
    value= {'schema_version':(plan['schema_version']if execution.is_first_side(plan)or execution.is_joint_training(plan)or execution.is_dynamic_training(plan)else TRAINING_SCHEMA)+'_trajectory','model_function':plan.get('model_function',execution.MODEL_FUNCTION),
        'model_contract':model.research_objective,'recipe':plan['recipe'],'schedule':_training_schedule(plan),
        'optimizer_parameter_names':[n for n,_ in model.trainable_named_parameters()],
        'runtime_compatibility':{k:plan['metadata']['runtime'][k]for k in('library_versions','gpu')},
        'source_owners':plan['source_owners'],'data_refs':{k:plan['inputs'][k]for k in
            ('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics')},
        'TRAIN_issue_ns_sha256':base.digest(ctx['target']['issue_ns']),
        'TRAIN_source_rows_sha256':base.digest(ctx['target']['source_rows'])}
    return value


def _training_gate(policy,plan,binding,*,admitted):
    if execution.is_first_side(plan):return _first_side_gate(policy,plan,binding,admitted=admitted)
    need(execution.is_training(plan)and plan['role']in TRAINING_NAMES,'TRAINING_ROLE_SCHEMA')
    need(all(policy.get(k)is(admitted if k in('training_enabled','native_training_enabled')else False)for k in FLAGS),'TRAINING_GLOBAL_FLAGS')
    work=policy['current_work']['direction_low_adverse_work'];node=work['multi_hour_path_alignment']['first_hit_learning_task']['training_campaign']
    gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get(plan['role'],{})
    need(node['scope_authorization']==TRAINING_SCOPE and node['source_preparation_authorized']is True
         and job.get('stage')==plan['stage']and job.get('plan')==binding
         and node.get('source_qualification')==gate.get('source_qualification')==plan['source_qualification'],'TRAINING_SCOPE_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')and gate.get('execution_authorized')is admitted
         and gate.get('training_authorized')is admitted and gate.get('bounded_optimizer_updates_authorized')is(admitted and plan['role']in('warm','cold'))
         and gate.get('scientific_fit_authorized')is(admitted and plan['role']=='scientific')and gate.get('plan')==binding
         and all(gate.get(k)is False for k in('TEST_authorized','relaunch_authorized'))and all(type(gate.get(k))is int and gate[k]==v for k,v in
             {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),'TRAINING_ONE_USE_GATE')
    q=base.read(plan['source_qualification']);need(q.get('status')=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q.get('operator')==plan['operator']
         and q.get('source_commit')==plan['source_commit']and q.get('scope_authorization')==TRAINING_SCOPE
         and q.get('source_owner_scopes',{}).get(TRAINING_SCHEMA)==plan['source_owners'],'TRAINING_SOURCE_Q')
    if admitted:
        need(work.get('active_stage')==plan['stage']and work.get('active_plan')==binding and work.get('prepared_plan')is None
             and gate.get('SOURCE_backup_verified')is True,'TRAINING_ACTIVE_PHYSICAL_SOURCE')
        required=[binding,plan['source_qualification'],plan['operator']]+[v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json']
        required += [{'path':str(base.REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]
        previous._physical_backups({'SOURCE':gate['SOURCE_backup']},required)


def _training_scientific_prerequisites(plan,docs,spec):
    if execution.is_batch_order_candidate(plan):return _batch_order_scientific_prerequisites(plan,docs,spec)
    first_side=execution.is_first_side(plan);names=execution.FIRST_SIDE_NAMES if first_side else TRAINING_NAMES;schema=plan['schema_version']if first_side else TRAINING_SCHEMA
    support=plan['metadata']['batch_support'];flags=support['any_first_side_by_batch'if first_side else'any_risk_by_batch'];factory=docs['initial_result']['factory']
    for role in('warm','cold'):
        prior,result,terminal=(docs[role+'_'+key]for key in('plan','result','terminal'));binding=plan['inputs'][role+'_plan']
        need(execution.is_training(prior)and prior['name']==names[role]and prior['role']==result['role']==role
             and prior['source_owners']==plan['source_owners']and prior['recipe']==plan['recipe']and prior['architecture']==plan['architecture']
             and prior['metadata']['model_contract']==spec and prior['metadata']['batch_support']==support
             and all(prior['inputs'][k]==plan['inputs'][k]for k in(execution.FIRST_SIDE_CORE_INPUTS if first_side else TRAINING_CORE_INPUTS)),'SCI_OWN_TECHNICAL_IDENTITY')
        need(result['complete']is result['source_unchanged']is result['policy_unchanged']is result['all_input_bookends']is True
             and result['factory']==factory and result['old_weights_loaded']is False and result['test_data_used']is False
             and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['source_unchanged']is True
             and terminal['test_data_used']is False and terminal['plan']==result['plan']==binding and terminal['claim']==result['claim']
             and terminal['result']==plan['inputs'][role+'_result']and result['counts']==prior['limits']==execution.training_role_limits(role,plan['recipe'],flags)
             and result['payload_guard']['denied_attempts']==result['direction_io_firewall']['denied_attempts']==0,'SCI_COMPLETED_OWN_TECHNICAL')
        trajectory=result['trajectory']
        need(trajectory['schema_version']==schema+'_trajectory'and trajectory['model_function']==plan.get('model_function',execution.MODEL_FUNCTION)
             and trajectory['model_contract']==spec and trajectory['recipe']==plan['recipe']and trajectory['source_owners']==plan['source_owners']
             and trajectory['data_refs']=={k:plan['inputs'][k]for k in('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics')}
             and trajectory['TRAIN_issue_ns_sha256']==docs['task_contract']['issue_ns_sha256']
             and trajectory['TRAIN_source_rows_sha256']==docs['task_contract']['source_rows_sha256']
             and trajectory['optimizer_parameter_names']==factory['optimizer_parameter_names']
             and trajectory['schedule']==_training_schedule({**plan,'role':role}),'SCI_OWN_TECHNICAL_TRAJECTORY')
    warm,cold=docs['warm_result'],docs['cold_result'];need(warm['trajectory']==cold['trajectory'],'SCI_SAME_WARM_COLD_TRAJECTORY')
    cr,rr,ar=(docs[k]for k in('warm_restore_receipt','warm_reference_receipt','cold_replay_receipt'));wc=warm['checkpoints'];cc=cold['checkpoints'];cp=docs['cold_plan']
    need(set(wc)=={'CURSOR001','REFERENCE_CURSOR002'}and set(cc)=={'REPLAYED_CURSOR002'}
         and wc['CURSOR001']['receipt']==plan['inputs']['warm_restore_receipt']and wc['REFERENCE_CURSOR002']['receipt']==plan['inputs']['warm_reference_receipt']
         and cc['REPLAYED_CURSOR002']['receipt']==plan['inputs']['cold_replay_receipt']
         and all(cp['inputs'][key]==plan['inputs'][value]for key,value in(('restore_plan','warm_plan'),('restore_result','warm_result'),('restore_terminal','warm_terminal'),
             ('restore_receipt','warm_restore_receipt'),('reference_receipt','warm_reference_receipt')))
         and cp['inputs']['restore_checkpoint']==cr['checkpoint'],'SCI_OWN_RESTORE_LINEAGE')
    proof_keys={'trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores'}
    for slot,receipt,cursor in((wc['CURSOR001'],cr,1),(wc['REFERENCE_CURSOR002'],rr,2),(cc['REPLAYED_CURSOR002'],ar,2)):
        need(slot['receipt_document']==receipt and slot['checkpoint']==receipt['checkpoint']and receipt['plan']==plan['inputs']['warm_plan']
             and receipt['cursor']==cursor and receipt['cursor_semantics']=='selected_qualification_batch_count_not_scientific_TRAIN_prefix'
             and receipt['selected_canonical_batches']==[0,3693]and receipt['outside']==factory['outside']and set(receipt['proof'])==proof_keys
             and all(isinstance(v,str)and len(v)==64 and all(c in'0123456789abcdef'for c in v)for v in receipt['proof'].values()),'SCI_OWN_FULL10_RECEIPTS')
    need(cold['restored_full10_proof']==cr['proof']and ar['proof']==rr['proof']and ar['parent_process']!=cr['parent_process']
         and cold['cold_parity']=={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True},'SCI_FRESH_PROCESS_FULL10_PARITY')
    gradient=warm['gradient_contact'];norms=np.asarray(gradient['readout_weight_gradient_norm2'],np.float64)
    need(gradient['probe_has_risk']is True and gradient['all_direct_gradients_finite']is gradient['outside_support_direct_gradients_zero']is True
         and norms.shape==((48,)if first_side else(48,2,3))and np.isfinite(norms).all()and np.all(norms>=0)
         and (len(gradient['known_counts'])==48 if first_side else np.asarray(gradient['hazard_exposure_counts']).shape==np.asarray(gradient['event_counts']).shape==(48,2))
         and gradient['parameter_gradient_witness']['encoder_data_gradient_L2']>0,'SCI_POSITIVE_AGGREGATE_ENCODER_CONTACT')
    return [plan['inputs'][k]for k in TRAINING_SCI_INPUTS]+[cr['checkpoint'],rr['checkpoint'],ar['checkpoint']]


def _inspect_training(path,sha256,*,admitted):
    if Path(path).name in{value+'_PLAN.json'for value in execution.DIRECTION_PATH_TRAINING_NAMES.values()}:return _inspect_direction_path_training(path,sha256,admitted=admitted)
    if Path(path).name in{v+'_PLAN.json'for v in execution.DYNAMIC_TRAINING_NAMES.values()}:return _inspect_dynamic_training(path,sha256,admitted=admitted)
    if Path(path).name in{v+'_PLAN.json'for v in execution.JOINT_TRAINING_NAMES.values()}:return _inspect_joint(path,sha256,admitted=admitted)
    if Path(path).name==execution.BATCH_ORDER_NAME+'_PLAN.json':return _inspect_first_side(path,sha256,admitted=admitted)
    if Path(path).name in{v+'_PLAN.json'for v in execution.FIRST_SIDE_NAMES.values()}:return _inspect_first_side(path,sha256,admitted=admitted)
    from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as targets
    from gx1.models import native_m5_first_hit_opportunity_v1 as model
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    facts=execution.training_launch_facts(path,sha256);plan=execution.read_plan(path,sha256);binding={'path':str(path),'sha256':sha256};guard=previous.payload_guard(plan)
    need(Path.cwd().resolve()==base.REPO and base.git('branch','--show-current')=='work/gx1-current'and plan['source_commit']==base.git('rev-parse','HEAD'),'TRAINING_CURRENT')
    dirty=set(base.git('diff','--name-only').splitlines())|set(base.git('diff','--cached','--name-only').splitlines());need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'TRAINING_FROZEN_SOURCE');_source(plan)
    expected=TRAINING_CORE_INPUTS|({'restore_plan','restore_result','restore_terminal','restore_receipt','restore_checkpoint','reference_receipt'}if plan['role']=='cold'else TRAINING_SCI_INPUTS if plan['role']=='scientific'else set())
    need(set(plan['inputs'])==expected and plan['inputs']['scope_authorization']==TRAINING_SCOPE,'TRAINING_EXACT_INPUTS')
    docs={k:base.read(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'};scope=docs['scope_authorization']
    need(scope['proposed_plan_schema']==TRAINING_SCHEMA and plan['role']in scope['proposed_roles']and scope['proposed_names'][plan['role']]==plan['name']
         and scope['source_preparation_and_focused_CPU_tests_authorized']is True and scope['genuine_payload_reads_authorized']is scope['genuine_native_model_or_optimizer_work_authorized']is False
         and all(plan['source_owners'].get(k)==v['sha256']for k,v in scope['immutable_math_owners'].items()),'TRAINING_SCOPE_IDENTITY_IMMUTABLE_MATH')
    need({'gx1/audit/native_future_state_training_v1.py','gx1/audit/qualify_native_m5_full_gc_direction_v1.py'}<=set(plan['source_owners']),'TRAINING_FULL10_SOURCE_OWNERS')
    initial_plan=docs['recipe_reference'];need(plan['inputs']['recipe_reference']==scope['own_INITIAL']['plan']and plan['inputs']['initial_result']==scope['own_INITIAL']['result']
         and plan['inputs']['initial_terminal']==scope['own_INITIAL']['terminal']and plan['recipe']==scope['recipe']==initial_plan['recipe']
         and plan['architecture']==scope['architecture']==initial_plan['architecture'],'OWN_INITIAL_RECIPE_AND_REFS')
    for key in('feature_snapshot','feature_archive','normalization','input_binding'):need(plan['inputs'][key]==initial_plan['inputs'][key],'UNCHANGED_GENUINE_INPUT:'+key)
    data,terminal,q=docs['data_result'],docs['data_terminal'],docs['data_qualification']
    need(plan['inputs']['data_result']==scope['data']['result']and data['complete']is data['data_qualified']is data['model_ready']is True
         and data['test_data_used']is False and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['test_data_used']is False
         and terminal['result']==plan['inputs']['data_result']and terminal['claim']==data['claim']and terminal['plan']==data['plan'],'TRAINING_COMPLETED_OWN_DATA')
    for key,output in(('target_arrays','first_hit_targets'),('target_certificate','target_certificate'),('task_contract','task_contract'),('fit_statistics','fit_statistics'),('data_qualification','data_qualification')):
        need(data['outputs'][output]==scope['data']['outputs'][output]==plan['inputs'][key],'TRAINING_OWN_DATA:'+key)
    task,cert,stats=targets.require_model_data(docs['task_contract'],docs['target_certificate'],docs['fit_statistics']);support=stats['batch_support'];flags=support['any_risk_by_batch']
    need(task['rows']==q['rows']==execution.TRAIN_ROWS and task['horizon_minutes']==q['horizon_minutes']==execution.HORIZON_MINUTES and task['nominal_batch_rows']==96
         and cert['source_ref']==plan['inputs']['target_arrays']and q['output_array_headers']==cert['array_headers']and q['model_ready']is q['data_qualified']is q['all_issue_axis_and_UNKNOWN_preserved']is True
         and q['input_normalization_refit']is q['future_target_metadata_as_forward_input']is False and q['input_normalization']==plan['inputs']['normalization']
         and q['input_binding']==plan['inputs']['input_binding']and q['batch_support']==support==plan['metadata']['batch_support'],'TRAINING_FULL_AXIS_DATA')
    need(plan['limits']==execution.training_role_limits(plan['role'],plan['recipe'],flags)and plan['output_names']==execution.training_output_names(plan['role'],plan['recipe'])
         and plan['physical_io']==execution.training_physical_io(plan),'TRAINING_WORK_AND_IO_COUNTS')
    snapshot=docs['feature_snapshot'];need(snapshot['archive']==plan['inputs']['feature_archive']and len(snapshot['arrays'])==27,'TRAINING_FEATURE_SNAPSHOT')
    spec=model.contract(input_normalization=docs['normalization'],input_binding=docs['input_binding'],architecture=plan['architecture'],task_contract=task,target_certificate=cert,fit_statistics=stats)
    initial,it=docs['initial_result'],docs['initial_terminal']
    need(spec==plan['metadata']['model_contract']and initial['complete']is True and initial['role']=='initial'and initial['plan']==plan['inputs']['recipe_reference']
         and it['status']=='COMPLETE'and it['exit_code']==0 and it['test_data_used']is False and it['result']==plan['inputs']['initial_result']and it['plan']==initial['plan']
         and initial['factory']['initial_only']is True and initial['factory']['authority']=='INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'
         and initial['factory']['model_contract']==spec and initial['readout']['actual_device_raw_logits_and_marks_match_factory_exactly']is True,'OWN_FIRST_HIT_INITIAL_NOT_WEIGHTS')
    required=[plan['inputs'][k]for k in('feature_archive','target_arrays','recipe_reference','initial_result','initial_terminal')]
    if plan['role']=='cold':
        warm,wr,wt=docs['restore_plan'],docs['restore_result'],docs['restore_terminal'];cr,rr=docs['restore_receipt'],docs['reference_receipt']
        need(execution.is_training(warm)and warm['name']==TRAINING_NAMES['warm']and warm['role']==wr['role']=='warm'and wr['complete']is True
             and wt['status']=='COMPLETE'and wt['exit_code']==0 and wt['test_data_used']is False and wt['plan']==wr['plan']==cr['plan']==rr['plan']==plan['inputs']['restore_plan']
             and wt['result']==plan['inputs']['restore_result']and warm['metadata']['model_contract']==spec and warm['source_owners']==plan['source_owners']
             and warm['recipe']==plan['recipe']and warm['metadata']['batch_support']==support
             and wr['checkpoints']['CURSOR001']['checkpoint']==cr['checkpoint']==plan['inputs']['restore_checkpoint']and wr['checkpoints']['CURSOR001']['receipt']==plan['inputs']['restore_receipt']
             and wr['checkpoints']['REFERENCE_CURSOR002']['receipt']==plan['inputs']['reference_receipt']and cr['cursor']==1 and rr['cursor']==2,'OWN_WARM_FULL10_RESTORE_INPUTS')
        required.append(plan['inputs']['restore_checkpoint'])
    if plan['role']=='scientific':required+=_training_scientific_prerequisites(plan,docs,spec)
    backups=plan['existing_input_physical_backup'];need(scope['data']['physical_preservation']['FINAL']in backups.values()
         and scope['own_INITIAL']['physical_preservation']['FINAL']in backups.values(),'TRAINING_OWN_DATA_INITIAL_PRESERVED');previous._physical_backups(backups,required)
    pref=base.ref(base.POLICY);_training_gate(base.read(pref),plan,binding,admitted=admitted)
    import torch
    need(not torch.cuda.is_initialized()and guard['physical_payload_opens']=={},'TRAINING_METADATA_NO_CUDA_PAYLOAD')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':plan,'policy':pref,'output_root':facts['output_root'],'preflight':not admitted,
        'live_runtime':live,'payload_guard':guard,'documents':docs}


def training_step(model,optimizer,ctx,take,counts,*,logical,canonical,forward=None,components=None):
    import torch
    optimizer.zero_grad(set_to_none=True);out=(forward or _forward)(model,ctx,take,counts)
    packet=_direction_path_components(out,ctx,take)if ctx.get('direction_path')else _dynamic_components(out,ctx,take)if ctx.get('dynamic')else _joint_components(out,ctx,take)if ctx.get('joint')else(components or _components)(out,ctx['target'],take,ctx['statistics'],ctx['declared_open']);applied=packet['loss']is not None
    if applied:
        need(packet['optimizer_step_allowed']is True,'TRAINING_SUPPORTED_PERMISSION');packet['loss'].backward();_count(counts,'backward_calls')
        norm=torch.nn.utils.clip_grad_norm_(model.trainable_parameters(),1.,error_if_nonfinite=True);optimizer.step();_count(counts,'optimizer_updates')
    else:
        need(packet['optimizer_step_allowed']is False and packet['all_null_batch']is True,'TRAINING_NULL_NO_UPDATE');norm=None;_count(counts,'all_null_batches')
    optimizer.zero_grad(set_to_none=True);_count(counts,'logical_batches_consumed');need(all(p.grad is None for p in model.parameters()),'TRAINING_GRADS_NONE')
    return {'logical_index':logical,'canonical_batch':canonical,'rows':len(take),'optimizer_update_applied':applied,
        **(_direction_path_step_sums(packet)if ctx.get('direction_path')else _dynamic_step_sums(packet)if ctx.get('dynamic')else _joint_step_sums(packet)if ctx.get('joint')else{k:packet[k].detach().cpu().tolist()for k in(('first_side_NLL_sums','known_counts','UP_counts','DOWN_counts')if ctx.get('first_side')else('observed_prefix_NLL_sums','hazard_exposure_counts','event_counts','mark_counts','raw_mark_squared_sums','normalized_mark_squared_sums'))}),
        'loss':None if not applied else float(packet['loss'].detach()),'preclip_total_norm':None if norm is None else float(norm)}


def _training_gradient_probe(model,optimizer,ctx,counts):
    if ctx.get('direction_path'):return _direction_path_gradient_probe(model,optimizer,ctx,counts)
    if ctx.get('dynamic'):return _dynamic_gradient_probe(model,optimizer,ctx,counts)
    if ctx.get('joint'):return _joint_gradient_probe(model,optimizer,ctx,counts)
    if ctx.get('first_side'):return _first_side_gradient_probe(model,optimizer,ctx,counts)
    import torch
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    before,outside=_state(model),_outside(model);opt=core.state_sha(optimizer.state_dict());take=np.arange(min(96,ctx['rows']),dtype=np.int64);h=len(model.research_objective['horizon_minutes'])
    try:
        model.eval();optimizer.zero_grad(set_to_none=True);out=_forward(model,ctx,take,counts);packet=_components(out,ctx['target'],take,ctx['statistics'],ctx['declared_open']);supported=packet['loss']is not None
        direct=(torch.zeros_like(out[LOGIT_KEY]),torch.zeros_like(out[MARK_KEY]));materialized=[False,False]
        if supported:
            values=torch.autograd.grad(packet['loss'],(out[LOGIT_KEY],out[MARK_KEY]),retain_graph=True,allow_unused=True);_count(counts,'direct_loss_autograd_calls')
            materialized=[v is not None for v in values];direct=tuple(torch.zeros_like(out[k])if v is None else v for k,v in zip((LOGIT_KEY,MARK_KEY),values))
        end=torch.as_tensor(ctx['target']['risk_end_lead'][take],device=out[LOGIT_KEY].device);event=torch.as_tensor(ctx['target']['event_lead'][take],device=out[LOGIT_KEY].device)
        lead=torch.arange(1,h+1,device=end.device)[None,:,None];risk=torch.as_tensor(ctx['declared_open'][take],device=end.device)[...,None]&(lead<=end[:,None,:]);hits=(event[:,None,:]>0)&(lead==event[:,None,:])
        need(all(bool(torch.isfinite(v).all())for v in direct)and bool((direct[0][~risk]==0).all())and bool((direct[1][~hits]==0).all()),'FINITE_SUPPORT_MASKED_DIRECT_GRADIENTS')
        if supported:packet['loss'].backward();_count(counts,'backward_calls')
        witness=old._qualification_gradient_witness(model)
        if supported:need(witness['encoder_data_gradient_L2']>0,'POSITIVE_AGGREGATE_ENCODER_CONTACT')
        weight=model.readout.weight.grad;norms=torch.zeros((h,2,3),dtype=torch.float64,device=end.device)if weight is None else weight.to(torch.float64).reshape(h,2,3,-1).square().sum(dim=3)
        need(bool(torch.isfinite(norms).all()),'FINITE_LATENT_READOUT_GRADIENT')
        groups=torch.stack(((direct[0]!=0).sum(dim=0),(direct[1][...,0]!=0).sum(dim=0),(direct[1][...,1]!=0).sum(dim=0)),dim=-1)
        report={'probe_has_risk':supported,'direct_coordinate_order':['hazard_logit','decoded_lower','decoded_upper'],'nonzero_direct_gradient_counts':groups.cpu().tolist(),
            'direct_gradients_materialized':materialized,'latent_coordinate_order':['hazard_logit','lower_latent','gap_latent'],'readout_weight_gradient_norm2':norms.cpu().tolist(),
            **{k:packet[k].detach().cpu().tolist()for k in('hazard_exposure_counts','event_counts','mark_counts')},'parameter_gradient_witness':witness,
            'all_direct_gradients_finite':True,'outside_support_direct_gradients_zero':True,'zero_residual_or_latent_derivative_not_missing_support':True,
            'old_one_bar_gradient_evidence_reused':False,'per_root_TF_or_latent_nonzero_required':False}
    finally:
        optimizer.zero_grad(set_to_none=True)
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(_state(model)==before and _outside(model)==outside and core.state_sha(optimizer.state_dict())==opt,'TRAINING_GRADIENT_PROBE_NONMUTATION')
    _count(counts,'gradient_probe_calls');return report


def _training_mark_diagnostics(out,target,take,initial_marks,total):
    event=target['event_lead'][take];rr,ss=np.nonzero(event>0);jj=event[rr,ss].astype(np.int64)-1;truth=target['risk_mark_atr'][take][rr,ss]
    prediction=out[MARK_KEY].detach().cpu().numpy()[rr,jj,ss].astype(np.float64)
    for key,forecast in(('model_F32',prediction),('own_INITIAL_F32',initial_marks[jj,ss])):
        np.add.at(total[key],(jj,ss),(forecast-truth)**2)
    np.add.at(total['event_counts'],(jj,ss),1)


def _training_score_comparison(metrics,initial,diagnostics,statistics,initial_ref):
    baseline=initial['readout']['metrics']['references']['model_F32'];current=metrics['references']['model_F32'];events=np.asarray(current['event_counts'],np.int64)
    need(current['hazard_exposure_counts']==baseline['hazard_exposure_counts']and current['event_counts']==baseline['event_counts']
         and np.array_equal(diagnostics['event_counts'],events),'TRAINING_INITIAL_SAME_COHORTS')
    rms=np.asarray(statistics['global_mark_rms_atr_float64'],np.float64);closures=[];by={}
    for key,global_packet in(('model_F32',current),('own_INITIAL_F32',baseline)):
        raw=diagnostics[key];normalized=raw/(rms[None]**2);by[key]={'raw_mark_squared_sums':raw.tolist(),'normalized_mark_squared_sums':normalized.tolist()}
        for label,array in(('raw_mark_squared_sums',raw),('normalized_mark_squared_sums',normalized)):
            actual=array.sum(axis=0);expected=np.asarray(global_packet[label],np.float64);count=events.sum(axis=0)[:,None]
            bound=8*np.finfo(np.float64).eps*np.maximum(count,1)*np.maximum(1,np.maximum(np.abs(actual),np.abs(expected)));residual=actual-expected
            need(np.all(np.isfinite(array))and np.all(np.abs(residual)<=bound),'PER_H_MARK_SSE_GLOBAL_CLOSURE')
            closures.append({'reference':key,'component':label,'residual':residual.tolist(),'absolute_roundoff_bound':bound.tolist(),'within_bound':True})
    metrics['schema_version']=TRAINING_SCHEMA+'_frozen_observed_prefix_scores';metrics['references']['own_INITIAL_F32']=baseline
    metrics['own_INITIAL_comparison']={'initial_result':initial_ref,'horizon_minutes':statistics['horizon_minutes'],'side_order':statistics['side_order'],'mark_order':statistics['mark_order'],
        'hazard_NLL_difference_model_minus_INITIAL':(np.asarray(current['observed_prefix_NLL_sums'])-np.asarray(baseline['observed_prefix_NLL_sums'])).tolist(),
        'mark_counts':events.tolist(),'per_horizon_mark_SSE':by,'global_mark_SSE_closures':closures,'same_cohorts':True,
        'INITIAL_mark_reference':'authenticated_own_INITIAL_actual_F32_factory_decoded_marks_NOT_generic_F64_mean',
        'closure_bound_formula':'8*F64eps*max(side_events,1)*max(1,abs(global),abs(sum_per_H))','new_statistics_fits':0,'scientific_gain_condition':False}
    return metrics


def _training_readout(model,ctx,counts,root,initial,initial_ref):
    if ctx.get('direction_path'):return _direction_path_trained_readout(model,ctx,counts,root,initial,initial_ref)
    if ctx.get('dynamic'):return _dynamic_trained_readout(model,ctx,counts,root,initial,initial_ref)
    if ctx.get('first_side'):return _first_side_readout(model,ctx,counts,root,initial=initial,initial_ref=initial_ref)
    import torch
    from gx1.audit import native_m5_full_direction_study_v1 as old
    before,outside=_state(model),_outside(model);n=ctx['rows'];h=len(model.research_objective['horizon_minutes']);target=ctx['target']
    prediction={LOGIT_KEY:np.empty((n,h,2),np.float32),MARK_KEY:np.empty((n,h,2,2),np.float32),VALID_KEY:np.empty((n,h,2),bool),
        'issue_ns':target['issue_ns'],'source_rows':target['source_rows']};total=_score_accumulator(h)
    diagnostics={key:np.zeros((h,2,2),np.float64)for key in('model_F32','own_INITIAL_F32')};diagnostics['event_counts']=np.zeros((h,2),np.int64)
    initial_marks=np.asarray(initial['factory']['model_contract']['factory_decoded_mark_mean_atr_float32'],np.float64)
    need(initial_marks.shape==(h,2,2)and initial['readout']['actual_device_raw_logits_and_marks_match_factory_exactly']is True,'AUTHENTICATED_OWN_INITIAL_F32_MARK_REFERENCE')
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,96):
                take=np.arange(left,min(left+96,n),dtype=np.int64);out=_forward(model,ctx,take,counts)
                for key in(LOGIT_KEY,MARK_KEY,VALID_KEY):prediction[key][take]=out[key].cpu().numpy()
                _add_components(total,_components(out,target,take,ctx['statistics'],ctx['declared_open']));_training_mark_diagnostics(out,target,take,initial_marks,diagnostics)
    finally:
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(_state(model)==before and _outside(model)==outside,'TRAIN_FINAL_READOUT_STATE_RNG_MODES')
    metrics=_training_score_comparison(_score_report(total,target,ctx['statistics']),initial,diagnostics,ctx['statistics'],initial_ref);_count(counts,'score_calls')
    saved=old._publish_qualification_npz(root,'TRAIN_FINAL.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):_count(counts,key)
    need(_state(model)==before and _outside(model)==outside,'TRAIN_FINAL_SCORING_STATE_BOOKENDS')
    return {'prediction':saved,'metrics':metrics,'state_RNG_modes_preserved':True,'all_raw_published_arrays_finite':True,'factory_output_equality_required':False}


def _execute_training(plan,binding,root,docs,counts):
    import copy,torch
    from gx1.models import native_m5_first_hit_opportunity_v1 as model_owner
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit import native_future_state_training_v1 as train
    need((execution.is_training(plan)or execution.is_dynamic_training(plan)or execution.is_direction_path_training(plan))and plan['role']in(execution.DIRECTION_PATH_TRAINING_NAMES if execution.is_direction_path_training(plan)else execution.DYNAMIC_TRAINING_NAMES if execution.is_dynamic_training(plan)else execution.JOINT_TRAINING_NAMES if execution.is_joint_training(plan)else execution.FIRST_SIDE_NAMES if execution.is_first_side(plan)else TRAINING_NAMES),'EXACT_TRAINING_EXECUTION_ROLE')
    ctx=_context(plan,docs,counts);runtime=core.future_cuda_seed_and_runtime(plan)
    factory_builder=model_owner.build_first_side_model if execution.is_first_side(plan)else model_owner.build_model
    if execution.is_joint_training(plan):
        from gx1.models.native_m5_low_adverse_mean_v1 import build_joint_model
        factory_builder=build_joint_model
    extra={}
    if execution.is_dynamic_training(plan):
        from gx1.models.native_m5_low_adverse_mean_v1 import build_dynamic_transition_model
        factory_builder=build_dynamic_transition_model
        extra={'dynamic_task_contract':docs['dynamic_task_contract'],'dynamic_fit_statistics':docs['dynamic_fit_statistics']}
    if execution.is_direction_path_training(plan):
        from gx1.models.native_m5_low_adverse_mean_v1 import build_direction_path_model
        factory_builder=build_direction_path_model
        extra={'direction_path_task_contract':docs['direction_path_task_contract'],'direction_path_fit_statistics':docs['direction_path_fit_statistics']}
    model=factory_builder(input_normalization=ctx['normalization'],input_binding=ctx['input_binding'],architecture=plan['architecture'],
        task_contract=docs['task_contract'],target_certificate=docs['target_certificate'],fit_statistics=docs['fit_statistics'],device=torch.device('cuda:0'),**extra)
    _count(counts,'model_constructions');need(model.research_objective==plan['metadata']['model_contract'],'FRESH_TRAINING_MODEL_IDENTITY')
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':model.research_objective,'factory_state':_state(model),
        'outside':_outside(model),'optimizer_parameter_names':[n for n,_ in model.trainable_named_parameters()]}
    need(factory==docs['initial_result']['factory'],'FRESH_FACTORY_EQUAL_OWN_INITIAL_NOT_WEIGHT_INITIALIZER')
    if ctx.get('direction_path'):ctx['direction_loss_context']=_direction_path_loss_context(model,ctx)
    elif ctx.get('dynamic'):ctx['dynamic_loss_context']=_dynamic_loss_context(model,ctx)
    elif ctx.get('joint'):ctx['joint_loss_context']=_joint_loss_context(model,ctx)
    optimizer=torch.optim.AdamW(model.trainable_parameters(),**plan['recipe']['optimizer']);_count(counts,'optimizer_constructions');role=plan['role']
    if role=='scientific':_count(counts,'model_fits')
    model.train(True);outside=_outside(model);trajectory=_training_trajectory(plan,model,ctx);origin=binding;start=0;steps=[];scores={'INITIAL':plan['inputs']['initial_result']};checkpoints={};restored=None
    if role=='cold':
        if ctx.get('dynamic')or ctx.get('direction_path'):
            receipt,reference=_dynamic_warm_receipts(plan,docs)
            restore_plan,restore_checkpoint=plan['inputs']['warm_plan'],plan['inputs']['warm_checkpoint']
        else:
            receipt,reference=docs['restore_receipt'],docs['reference_receipt']
            restore_plan,restore_checkpoint=plan['inputs']['restore_plan'],plan['inputs']['restore_checkpoint']
        need(receipt['plan']==reference['plan']==restore_plan and receipt['checkpoint']==restore_checkpoint,'COLD_OWN_WARM_LINEAGE')
        core.require_checkpoint_parent_stopped(receipt['parent_process']);need(base.ref(restore_checkpoint['path'])==restore_checkpoint,'COLD_BEFORE_CHECKPOINT_SHA')
        checkpoint=torch.load(restore_checkpoint['path'],map_location='cpu',weights_only=True);_count(counts,'checkpoint_loads');origin=restore_plan
        train.strict_restore(model,optimizer,checkpoint,trajectory=trajectory,original_plan_ref=origin,expected_cursor=1,current_runtime=plan['metadata']['runtime'],
            expected_state_proof=receipt['proof'],optimizer_parameter_names=trajectory['optimizer_parameter_names'])
        need(base.ref(restore_checkpoint['path'])==restore_checkpoint,'COLD_AFTER_CHECKPOINT_SHA');_count(counts,'model_restores');steps=copy.deepcopy(checkpoint['steps']);start=1;restored=receipt['proof']
    batches=plan['metadata']['batch_support']['batches'];maximum=2 if role in('warm','cold')else batches
    declared_order=execution.first_side_training_order(plan)if execution.is_batch_order_candidate(plan)else None
    for logical in range(start,maximum):
        canonical=(declared_order[logical]if declared_order is not None else[0,batches-1][logical]if role in('warm','cold')else logical);take=np.arange(canonical*96,min((canonical+1)*96,ctx['rows']),dtype=np.int64)
        record=training_step(model,optimizer,ctx,take,counts,logical=logical,canonical=canonical)
        record.update(issue_ns_sha256=base.digest(ctx['target']['issue_ns'][take]),source_rows_sha256=base.digest(ctx['target']['source_rows'][take]));steps.append(record)
        need(_outside(model)==outside,'TRAINING_OUTSIDE_IMMUTABLE');cursor=logical+1
        if role!='scientific'or cursor%plan['recipe']['checkpoint_every_logical_batches']==0 or cursor==maximum:
            name=('CURSOR001'if cursor==1 else'REFERENCE_CURSOR002'if role=='warm'else'REPLAYED_CURSOR002')if role!='scientific'else('FINAL'if cursor==maximum else'CURSOR')+str(cursor).zfill(6)
            checkpoints[name]=previous._checkpoint(model,optimizer,trajectory,origin,cursor,steps,scores,runtime,root,name,counts)
    report={'factory':factory,'trajectory':trajectory,'steps':steps,'checkpoints':checkpoints,'restored_full10_proof':restored,'runtime':runtime,'old_weights_loaded':False,'training_performed':counts['optimizer_updates']>0}
    if execution.is_batch_order_candidate(plan):report['mechanics_reuse_qualification']=docs['_batch_order_mechanics_reuse']
    if role=='warm':report['gradient_contact']=_training_gradient_probe(model,optimizer,ctx,counts)
    elif role=='cold':
        actual=checkpoints['REPLAYED_CURSOR002']['receipt_document']
        if not(ctx.get('dynamic')or ctx.get('direction_path')):reference=docs['reference_receipt'];receipt=docs['restore_receipt']
        need(actual['proof']==reference['proof']and actual['outside']==reference['outside']and core.checkpoint_process_identity()!=receipt['parent_process'],'OWN_COLD_NEXT_STEP_FULL10_BITEXACT')
        report['cold_parity']={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True}
    else:
        train.release_phase_allocator_cache(model,optimizer,label='TRAIN_to_final_readout')
        report['TRAIN_FINAL']=_training_readout(model,ctx,counts,root,docs['initial_result'],plan['inputs']['initial_result']);report['one_epoch_completed']=True
    if ctx.get('direction_path'):
        report.update(direction_path_prior_fit_status=ctx['direction_statistics']['prior_fit_status'],
            frozen_TRAIN_M=ctx['direction_statistics']['global_TRAIN_M'],
            technical_mechanics_are_not_learning=role in('warm','cold'),unsupported_prior_reference_is_not_learned=True,
            native20_additional_training_observations=False)
    if ctx.get('dynamic'):
        report.update(dynamic_prior_fit_status=ctx['dynamic_statistics']['prior_fit_status'],
            frozen_TRAIN_M=ctx['dynamic_statistics']['global_TRAIN_M'],
            technical_mechanics_are_not_learning=role in('warm','cold'),unsupported_prior_reference_is_not_learned=True)
    return report


def _run_training(path,sha256,*,preflight=False):
    need(type(_FIREWALL)is dict and _FIREWALL.get('denied_attempts')==0,'TRAINING_NAMED_FIREWALL_REQUIRED')
    bound=_inspect_training(path,sha256,admitted=not preflight);plan=bound['plan_value'];root=Path(bound['output_root']);role=plan['role']
    proof=(execution.require_direction_path_training_execution if execution.is_direction_path_training(plan)else execution.require_dynamic_training_execution if execution.is_dynamic_training(plan)else execution.require_training_execution)(path,sha256,role,bound_metadata=bound)
    if preflight:return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL','plan':bound['plan'],'execution':proof}
    root.mkdir();claim=base.publish_json(root,'CLAIM.json',{'plan':bound['plan'],'policy':bound['policy'],'role':role,'pid':os.getpid(),'observed_utc':datetime.now(timezone.utc).isoformat(),'execution':proof})
    counts=dict.fromkeys(plan['limits'],0);guard=bound['payload_guard'];guard['enabled']=True
    def timeout(_s,_f):raise TimeoutError('FIRST_HIT_TRAINING_DEADLINE_CONSUMED_NO_AUTO_RELAUNCH')
    alarm=signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);started=time.monotonic()
    try:
        report=_execute_training(plan,bound['plan'],root,bound['documents'],counts);need(counts==plan['limits'],'EXACT_TRAINING_WORK_COUNTS')
        need(base.ref(base.POLICY)==bound['policy'],'TRAINING_POLICY_BOOKEND');_source(plan)
        need(base.ref(path)==bound['plan']and base.ref(plan['source_qualification']['path'])==plan['source_qualification'],'TRAINING_PLAN_Q_BOOKENDS')
        for key,ref in plan['inputs'].items():need(base.ref(ref['path'])==ref,'TRAINING_INPUT_BOOKEND:'+key)
        need(guard['physical_payload_opens']==plan['physical_io']['per_path_open_counts']and guard['denied_attempts']==_FIREWALL['denied_attempts']==0,'TRAINING_EXACT_PHYSICAL_IO')
        need({p.name for p in root.iterdir()}==set(plan['output_names'])-{'RESULT.json','TERMINAL.json'},'TRAINING_EXACT_OUTPUT_INVENTORY')
        result=base.publish_json(root,'RESULT.json',{'schema_version':(plan['schema_version']if execution.is_first_side(plan)or execution.is_joint_training(plan)or execution.is_dynamic_training(plan)or execution.is_direction_path_training(plan)else TRAINING_SCHEMA)+'_result','complete':True,'role':role,'plan':bound['plan'],'claim':claim,**report,
            'counts':counts,'elapsed_seconds':time.monotonic()-started,'execution':proof,'payload_guard':guard,'direction_io_firewall':_FIREWALL,
            'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,'plan_unchanged':True,'source_qualification_unchanged':True,
            'scope_authorization':plan['inputs']['scope_authorization'],'test_data_used':False,'SCORE_rows':0,'generalization_proven':False,'economic_edge_proven':False})
        terminal={'status':'COMPLETE','exit_code':0,'plan':bound['plan'],'claim':claim,'result':result,'source_unchanged':True,'test_data_used':False};base.publish_json(root,'TERMINAL.json',terminal);return terminal
    except BaseException as exc:
        base.publish_json(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':bound['plan'],'claim':claim,'counts':counts,
            'error_type':type(exc).__name__,'error':str(exc),'source_unchanged':None,'test_data_used':False});raise
    finally:guard['enabled']=False;signal.alarm(0);signal.signal(signal.SIGALRM,alarm)


_initial_validate_gate=validate_gate
_initial_inspect=inspect
_initial_execute=execute
_initial_run=run

def validate_gate(policy,plan,binding,*,admitted):
    if execution.is_joint(plan):return _joint_gate(policy,plan,binding,admitted=admitted)
    if execution.is_training(plan):return _training_gate(policy,plan,binding,admitted=admitted)
    return _initial_validate_gate(policy,plan,binding,admitted=admitted)

def inspect(path,sha256,*,admitted):
    if Path(path).name in{value+'_PLAN.json'for value in list(execution.JOINT_NAMES.values())+list(execution.JOINT_TRAINING_NAMES.values())}:return _inspect_joint(path,sha256,admitted=admitted)
    if Path(path).name==execution.BATCH_ORDER_NAME+'_PLAN.json':return _inspect_training(path,sha256,admitted=admitted)
    if Path(path).name in{value+'_PLAN.json'for value in list(TRAINING_NAMES.values())+[execution.FIRST_SIDE_NAMES[r]for r in execution.TRAINING_ROLES]}:return _inspect_training(path,sha256,admitted=admitted)
    return _initial_inspect(path,sha256,admitted=admitted)

def execute(plan,binding,root,docs,counts):
    if execution.is_training(plan):return _execute_training(plan,binding,root,docs,counts)
    return _initial_execute(plan,binding,root,docs,counts)

def run(path,sha256,*,preflight=False):
    if Path(path).name in{v+'_PLAN.json'for v in execution.JOINT_TRAINING_NAMES.values()}:return _run_training(path,sha256,preflight=preflight)
    if Path(path).name==execution.BATCH_ORDER_NAME+'_PLAN.json':return _run_training(path,sha256,preflight=preflight)
    if Path(path).name in{value+'_PLAN.json'for value in list(TRAINING_NAMES.values())+[execution.FIRST_SIDE_NAMES[r]for r in execution.TRAINING_ROLES]}:return _run_training(path,sha256,preflight=preflight)
    return _initial_run(path,sha256,preflight=preflight)
# END exact first-hit training extension.


# Task-sensitive additions share the established native execution and checkpoint loop.
FIRST_SIDE_LOGIT_KEY='m5_first_side_UP_logits'
FIRST_SIDE_VALID_KEY='m5_first_side_prediction_valid'


def _first_side_model(model):
    return model.research_objective.get('model_function')==execution.FIRST_SIDE_MODEL_FUNCTION


def first_side_batch_support(known):
    n=len(known);counts=[int(known[left:left+96].sum())for left in range(0,n,96)]
    return {'nominal_batch_rows':96,'batches':len(counts),'tail_rows':n-(len(counts)-1)*96,
        'any_first_side_by_batch':[v>0 for v in counts],'known_first_cells_by_batch':counts}


def _first_side_gate(policy,plan,binding,*,admitted):
    if execution.is_batch_order_candidate(plan):return _batch_order_gate(policy,plan,binding,admitted=admitted)
    role=plan['role'];training=role in execution.TRAINING_ROLES;schema=execution.first_side_schema(role)
    need(execution.is_first_side(plan)and plan['schema_version']==schema,'FIRST_SIDE_GATE_IDENTITY')
    need(all(policy.get(k)is(admitted and training if k in('training_enabled','native_training_enabled')else False)for k in FLAGS),'FIRST_SIDE_GLOBAL_FLAGS')
    work=policy['current_work']['direction_low_adverse_work'];node=work['next_first_side_candidate'];gate=policy.get(plan['stage'],{})
    job=node.get('jobs',{}).get(role,{})
    need(node.get('integration_scope_authorization')==execution.FIRST_SIDE_SCOPE and node.get('source_preparation_authorized')is True
        and job.get('stage')==plan['stage']and job.get('plan')==binding
        and node.get('source_qualification')==gate.get('source_qualification')==plan['source_qualification'],'FIRST_SIDE_SCOPE_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')and gate.get('plan')==binding
        and gate.get('execution_authorized')is admitted and gate.get('training_authorized')is(admitted and training)
        and gate.get('bounded_optimizer_updates_authorized')is(admitted and role in('warm','cold'))
        and gate.get('scientific_fit_authorized')is(admitted and role=='scientific')
        and all(gate.get(k)is False for k in('TEST_authorized','relaunch_authorized'))
        and all(type(gate.get(k))is int and gate[k]==v for k,v in
            {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),'FIRST_SIDE_ONE_USE')
    q=base.read(plan['source_qualification'])
    need(q.get('status')=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q.get('operator')==plan['operator']
        and q.get('source_commit')==plan['source_commit']and q.get('scope_authorization')==execution.FIRST_SIDE_SCOPE
        and q.get('source_owner_scopes',{}).get(schema)==plan['source_owners'],'FIRST_SIDE_SOURCE_Q')
    if admitted:
        need(work.get('active_stage')==plan['stage']and work.get('active_plan')==binding
            and work.get('prepared_plan')is None and gate.get('SOURCE_backup_verified')is True,'FIRST_SIDE_ACTIVE_SOURCE')
        required=[binding,plan['source_qualification'],plan['operator']]+[v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json']
        required += [{'path':str(base.REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]
        previous._physical_backups({'SOURCE':gate['SOURCE_backup']},required)


def _first_side_data_guard(plan):
    import sys
    allowed=plan['inputs']['target_arrays']['path'];state={'enabled':False,'denied_attempts':0,'physical_payload_opens':{}}
    def audit(event,args):
        if event!='open'or not args or isinstance(args[0],int):return
        try:path=os.fsdecode(os.fspath(args[0]))
        except TypeError:return
        suffixes=('.npz','.npy','.pt','.parquet','.safetensors');p=Path(path)
        if p.suffix.lower()not in suffixes and not any(v+'.'in p.name.lower()for v in suffixes):return
        mode=args[1]if len(args)>1 else None;flags=args[2]if len(args)>2 else 0
        writing=(isinstance(mode,str)and any(v in mode for v in'wa+x'))or(isinstance(flags,int)and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
        if not state['enabled']or path!=allowed or writing or state['physical_payload_opens'].get(path,0)>=3:
            state['denied_attempts']+=1;raise PermissionError('FIRST_SIDE_DATA_COMPACT_ONLY:'+path)
        state['physical_payload_opens'][path]=state['physical_payload_opens'].get(path,0)+1
    sys.addaudithook(audit);return state


def _inspect_first_side(path,sha256,*,admitted):
    from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as targets
    facts=execution.first_side_launch_facts(path,sha256);plan=execution.read_plan(path,sha256);role=plan['role'];binding={'path':str(path),'sha256':sha256}
    guard=_first_side_data_guard(plan)if role=='data'else previous.payload_guard(plan)
    need(Path.cwd().resolve()==base.REPO and base.git('branch','--show-current')=='work/gx1-current'
        and plan['source_commit']==base.git('rev-parse','HEAD'),'FIRST_SIDE_CURRENT')
    dirty=set(base.git('diff','--name-only').splitlines())|set(base.git('diff','--cached','--name-only').splitlines())
    need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'FIRST_SIDE_FROZEN_SOURCE');_source(plan)
    docs={k:base.read(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'}
    scope=docs['scope_authorization'];parent=docs['parent_scope_authorization']
    need(scope['source_preparation_authorized']is scope['synthetic_CPU_tests_authorized']is True
        and scope['actual_payload_reads_authorized']is scope['NN_genuine_forwards_authorized']is scope['training_authorized']is scope['TEST_authorized']is False
        and scope['parent_scope']==plan['inputs']['parent_scope_authorization']
        and parent['model_function']==execution.FIRST_SIDE_MODEL_FUNCTION,'FIRST_SIDE_SOURCE_ONLY_SCOPE')
    require_first_side_reused_inputs(plan,docs['reuse_scope_authorization']['reuse'])
    if role=='data':
        task=targets.define_first_side_task(docs['ledger_task'],docs['ledger_certificate']);cert=task['ledger_certificate']
        old,terminal=docs['ledger_result'],docs['ledger_terminal']
        need(old['complete']is old['data_qualified']is True and old['test_data_used']is False
            and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['test_data_used']is False
            and terminal['result']==plan['inputs']['ledger_result']and terminal['plan']==old['plan']and terminal['claim']==old['claim']
            and old['outputs']['first_hit_targets']==cert['source_ref']==plan['inputs']['target_arrays']
            and old['outputs']['task_contract']==plan['inputs']['ledger_task']
            and old['outputs']['target_certificate']==plan['inputs']['ledger_certificate'],'FIRST_SIDE_ORIGINAL_LEDGER_LINEAGE')
        pop=docs['normalization']['fit_population']
        need(task['rows']==execution.TRAIN_ROWS and task['horizon_minutes']==execution.HORIZON_MINUTES
            and task['nominal_batch_rows']==96 and pop['issue_rows']==task['rows']and pop['cutoff_ns']==task['fit_cutoff_ns']
            and all(pop['selected_'+k+'_sha256']==task[k+'_sha256']for k in('issue_ns','source_rows'))
            and docs['input_binding']['input_normalization_sha256']==docs['normalization']['contract_sha256'],'FIRST_SIDE_FULL_TRAIN_AXIS')
        required=[plan['inputs']['target_arrays']]
    else:
        task,cert,stats,required=_inspect_first_side_model_data(plan,docs)
    previous._physical_backups(plan['existing_input_physical_backup'],required)
    pref=base.ref(base.POLICY);_first_side_gate(base.read(pref),plan,binding,admitted=admitted)
    need(guard['physical_payload_opens']=={},'FIRST_SIDE_METADATA_NO_PAYLOAD')
    live={}
    if role!='data':
        import torch
        from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
        need(not torch.cuda.is_initialized(),'FIRST_SIDE_METADATA_NO_CUDA');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':plan,'policy':pref,'output_root':facts['output_root'],'preflight':not admitted,
        'live_runtime':live,'payload_guard':guard,'documents':docs}


def _inspect_first_side_model_data(plan,docs):
    from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as targets
    from gx1.models import native_m5_first_hit_opportunity_v1 as model
    role=plan['role'];task,cert,stats=targets.require_first_side_model_data(docs['task_contract'],docs['target_certificate'],docs['fit_statistics'])
    data,terminal,q=docs['data_result'],docs['data_terminal'],docs['data_qualification']
    need(data['complete']is data['data_qualified']is data['model_ready']is True and data['test_data_used']is False
        and data['role']=='data'and data['schema_version']==execution.FIRST_SIDE_SCHEMAS['data']+'_result'
        and data['plan']['path']==str(execution.EVIDENCE/(execution.FIRST_SIDE_NAMES['data']+'_PLAN.json'))
        and all(data[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'))
        and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['test_data_used']is False
        and terminal['result']==plan['inputs']['data_result']and terminal['plan']==data['plan']and terminal['claim']==data['claim'],'FIRST_SIDE_OWN_DATA_COMPLETE')
    for key,output in(('target_arrays','first_hit_targets'),('task_contract','task_contract'),('target_certificate','target_certificate'),('fit_statistics','fit_statistics'),('data_qualification','data_qualification')):
        need(data['outputs'][output]==plan['inputs'][key],'FIRST_SIDE_OWN_DATA_OUTPUT:'+key)
    need(q['schema_version']==execution.FIRST_SIDE_SCHEMAS['data']+'_data_qualification'
        and q['model_ready']is q['data_qualified']is q['all_issue_axis_and_UNKNOWN_preserved']is q['existing_compact_archive_reused']is True
        and q['input_normalization_refit']is q['future_target_metadata_as_forward_input']is False
        and q['input_normalization']==plan['inputs']['normalization']and q['input_binding']==plan['inputs']['input_binding']
        and q['output_array_headers']==cert['array_headers']and cert['source_ref']==plan['inputs']['target_arrays']
        and task['rows']==q['rows']==execution.TRAIN_ROWS and task['horizon_minutes']==q['horizon_minutes']==execution.HORIZON_MINUTES
        and q['batch_support']==stats['batch_support']==plan['metadata']['batch_support'],'FIRST_SIDE_OWN_FULL_AXIS_DATA')
    snapshot=docs['feature_snapshot'];need(snapshot['archive']==plan['inputs']['feature_archive']and len(snapshot['arrays'])==27,'FIRST_SIDE_GENUINE_FEATURE_SNAPSHOT')
    spec=model.first_side_contract(input_normalization=docs['normalization'],input_binding=docs['input_binding'],architecture=plan['architecture'],task_contract=task,target_certificate=cert,fit_statistics=stats)
    reference=docs['recipe_reference']
    need(spec==plan['metadata']['model_contract']and plan['recipe']==execution.RECIPE==reference['recipe']
        and plan['architecture']==reference['architecture'],'FIRST_SIDE_MODEL_RECIPE_ARCHITECTURE')
    required=[plan['inputs'][k]for k in('feature_archive','target_arrays','recipe_reference')]
    if role in execution.TRAINING_ROLES:
        initial,it=docs['initial_result'],docs['initial_terminal']
        require_first_side_completed_chain(initial,it)
        need(execution.is_first_side(reference)and reference['role']=='initial'and reference['name']==execution.FIRST_SIDE_NAMES['initial']
            and reference['metadata']['model_contract']==spec and all(reference['inputs'][k]==plan['inputs'][k]for k in('feature_archive','feature_snapshot','normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics'))
            and initial['complete']is True and initial['role']=='initial'and initial['plan']==plan['inputs']['recipe_reference']
            and it['status']=='COMPLETE'and it['exit_code']==0 and it['test_data_used']is False and it['plan']==initial['plan']and it['result']==plan['inputs']['initial_result']
            and initial['factory']['authority']=='INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'and initial['factory']['initial_only']is True
            and initial['factory']['model_contract']==spec and initial['readout']['actual_device_raw_logits_match_factory_exactly']is True,'FIRST_SIDE_OWN_INITIAL_NOT_WEIGHTS')
        required += [plan['inputs'][k]for k in('initial_result','initial_terminal')]
        if role=='cold':
            warm,wr,wt=docs['restore_plan'],docs['restore_result'],docs['restore_terminal'];cr,rr=docs['restore_receipt'],docs['reference_receipt']
            require_first_side_completed_chain(wr,wt)
            need(execution.is_first_side(warm)and warm['role']==wr['role']=='warm'and warm['name']==execution.FIRST_SIDE_NAMES['warm']
                and wr['complete']is True and wt['status']=='COMPLETE'and wt['exit_code']==0 and wt['test_data_used']is False
                and wt['plan']==wr['plan']==cr['plan']==rr['plan']==plan['inputs']['restore_plan']and wt['result']==plan['inputs']['restore_result']
                and warm['metadata']['model_contract']==spec and warm['source_owners']==plan['source_owners']
                and warm['recipe']==plan['recipe']and warm['metadata']['batch_support']==stats['batch_support']
                and wr['checkpoints']['CURSOR001']['checkpoint']==cr['checkpoint']==plan['inputs']['restore_checkpoint']
                and wr['checkpoints']['CURSOR001']['receipt']==plan['inputs']['restore_receipt']
                and wr['checkpoints']['REFERENCE_CURSOR002']['receipt']==plan['inputs']['reference_receipt']and cr['cursor']==1 and rr['cursor']==2,'FIRST_SIDE_OWN_COLD_LINEAGE')
            required.append(plan['inputs']['restore_checkpoint'])
        if role=='scientific':required+=_training_scientific_prerequisites(plan,docs,spec)
    return task,cert,stats,required


def _execute_first_side_data(plan,docs,root,counts):
    from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as targets
    from gx1.audit import native_m5_full_direction_study_v1 as old
    task=targets.define_first_side_task(docs['ledger_task'],docs['ledger_certificate'])
    ledger=old.decode_npz(plan['inputs']['target_arrays'],docs['ledger_certificate']['array_headers'])
    _count(counts,'target_archive_decodes');_count(counts,'target_arrays_decoded',9)
    cert=targets.make_first_side_target_certificate(ledger,task);stats=targets.fit_first_side_statistics(ledger,task,cert);_count(counts,'target_statistics_fits')
    ready=stats['status']=='QUALIFIED'
    if ready:targets.require_first_side_model_data(task,cert,stats)
    outputs={'first_hit_targets':plan['inputs']['target_arrays'],'task_contract':base.publish_json(root,'TASK_CONTRACT.json',task),
        'target_certificate':base.publish_json(root,'TARGET_CERTIFICATE.json',cert),'fit_statistics':base.publish_json(root,'FIT_STATISTICS.json',stats)}
    q={'schema_version':execution.FIRST_SIDE_SCHEMAS['data']+'_data_qualification','data_qualified':True,'model_ready':ready,
        'statistics_status':stats['status'],'rows':task['rows'],'horizon_minutes':task['horizon_minutes'],'population_role':'TRAIN',
        'input_arrays':plan['inputs']['target_arrays'],'output_array_headers':cert['array_headers'],'supervision_headers':cert['supervision_headers'],
        'existing_compact_archive_reused':True,'new_target_NPZ_writes':0,'all_issue_axis_and_UNKNOWN_preserved':True,
        'input_normalization':plan['inputs']['normalization'],'input_binding':plan['inputs']['input_binding'],'input_normalization_refit':False,
        'future_target_metadata_as_forward_input':False,'batch_support':stats['batch_support']}
    outputs['data_qualification']=base.publish_json(root,'DATA_QUALIFICATION.json',q)
    return {'outputs':outputs,'data_qualified':True,'model_ready':ready,'statistics_status':stats['status'],
        'existing_compact_archive_reused':True,'training_performed':False,'old_weights_loaded':False}


def first_side_auc(scores,positive):
    from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import exact_auc
    return exact_auc(np.asarray(scores,np.float64),np.asarray(positive,bool))


def first_side_scores(logits,positive,known,statistics,*,initial_logits=None):
    z=np.asarray(logits);positive=np.asarray(positive);known=np.asarray(known);h=48
    need(z.dtype==np.float32 and z.ndim==2 and z.shape==positive.shape==known.shape and z.shape[1]==h
        and positive.dtype==known.dtype==bool and np.isfinite(z).all()and not np.any(positive&~known),'FIRST_SIDE_SCORE_AXES')
    counts=known.sum(axis=0,dtype=np.int64);up=positive.sum(axis=0,dtype=np.int64)
    need(counts.tolist()==statistics['known_counts']and up.tolist()==statistics['UP_counts']
        and int(counts.sum())==statistics['global_known_first_cells'],'FIRST_SIDE_SCORE_SAME_TRAIN_COHORT')
    p=np.asarray(statistics['probability_UP_float64'],np.float64);need(p.shape==(h,)and np.all((p>0)&(p<1)),'FIRST_SIDE_SCORE_PRIOR')
    reference=np.asarray(statistics['factory_logits_float32']if initial_logits is None else initial_logits,np.float32)
    need(reference.shape==(h,)and np.isfinite(reference).all(),'FIRST_SIDE_SCORE_INITIAL')
    reports={}
    for name,values in(('model_F32',z),('own_INITIAL_F32',reference),('frozen_TRAIN_F64_constant',np.log(p)-np.log1p(-p))):
        nll=[];brier=[];auc=[]
        for j in range(h):
            y=positive[known[:,j],j];x=np.asarray(values[:,j]if values.ndim==2 else np.full(len(z),values[j]),np.float64)[known[:,j]]
            nll.append(float(np.logaddexp(0.,np.where(y,-x,x)).sum(dtype=np.float64)))
            prob=np.exp(-np.logaddexp(0.,-x));brier.append(float(np.square(prob-y).sum(dtype=np.float64)));auc.append(first_side_auc(x,y))
        numerator=math.fsum(nll);reports[name]={'first_side_NLL_sums':nll,'Brier_squared_sums':brier,'AUC':auc,
            'known_counts':counts.tolist(),'UP_counts':up.tolist(),'DOWN_counts':(counts-up).tolist(),
            'conditional_NLL':[v/int(k)for v,k in zip(nll,counts)],'Brier':[v/int(k)for v,k in zip(brier,counts)],
            'numerator':numerator,'denominator':int(counts.sum()),'objective':numerator/int(counts.sum())}
    return {'schema_version':'gx1_native_m5_first_side_conditional_scores_v1','population_role':'TRAIN','rows':len(z),
        'horizon_minutes':statistics['horizon_minutes'],'references':reports,'same_cohorts':True,
        'all_issue_axis_and_UNKNOWN_preserved':True,'conditional_side_only':True,'FLAT_quality_proven':False,
        'batch_scaled_losses_averaged':False,'target_statistics_fits':0,'generalization_or_economic_edge_proven':False}


def _first_side_readout(model,ctx,counts,root,*,initial=None,initial_ref=None):
    import torch
    from gx1.audit import native_m5_full_direction_study_v1 as old
    before,outside=_state(model),_outside(model);n=ctx['rows'];target=ctx['target'];factory=initial is None
    prediction={FIRST_SIDE_LOGIT_KEY:np.empty((n,48),np.float32),FIRST_SIDE_VALID_KEY:np.empty((n,48),bool),
        'issue_ns':target['issue_ns'],'source_rows':target['source_rows']}
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,96):
                take=np.arange(left,min(left+96,n),dtype=np.int64);out=_forward(model,ctx,take,counts)
                if factory:need(torch.equal(out[FIRST_SIDE_LOGIT_KEY],model.first_side_initial_logits[None].expand_as(out[FIRST_SIDE_LOGIT_KEY])),'FIRST_SIDE_ACTUAL_F32_FACTORY')
                for key in(FIRST_SIDE_LOGIT_KEY,FIRST_SIDE_VALID_KEY):prediction[key][take]=out[key].cpu().numpy()
    finally:
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(_state(model)==before and _outside(model)==outside,'FIRST_SIDE_READOUT_STATE_RNG_MODES')
    reference=model.first_side_initial_logits.detach().cpu().numpy()
    if initial is not None:
        need(initial['readout']['actual_device_raw_logits_match_factory_exactly']is True,'FIRST_SIDE_AUTHENTIC_INITIAL_F32')
        reference=np.asarray(initial['factory']['model_contract']['factory_logits_float32'],np.float32)
    metrics=first_side_scores(prediction[FIRST_SIDE_LOGIT_KEY],*ctx['declared_open'],ctx['statistics'],initial_logits=reference);_count(counts,'score_calls')
    if initial is not None:
        need(metrics['references']['own_INITIAL_F32']==initial['readout']['metrics']['references']['model_F32'],'FIRST_SIDE_INITIAL_SAME_RAW_F32_COHORT')
        metrics['own_INITIAL_result']=initial_ref
    saved=old._publish_qualification_npz(root,'INITIAL_PREDICTIONS.npz'if factory else'TRAIN_FINAL.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):_count(counts,key)
    need(_state(model)==before and _outside(model)==outside,'FIRST_SIDE_SCORE_BOOKENDS')
    return {'prediction':saved,'metrics':metrics,'state_RNG_modes_preserved':True,'all_raw_published_arrays_finite':True,
        'actual_device_raw_logits_match_factory_exactly':factory,'factory_output_equality_required':factory}


def _first_side_gradient_probe(model,optimizer,ctx,counts):
    import torch
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    before,outside=_state(model),_outside(model);opt=core.state_sha(optimizer.state_dict());take=np.arange(min(96,ctx['rows']),dtype=np.int64)
    try:
        model.eval();optimizer.zero_grad(set_to_none=True);out=_forward(model,ctx,take,counts)
        packet=_components(out,ctx['target'],take,ctx['statistics'],ctx['declared_open']);supported=packet['loss']is not None
        z=out[FIRST_SIDE_LOGIT_KEY];direct=torch.zeros_like(z)
        if supported:
            direct,=torch.autograd.grad(packet['loss'],(z,),retain_graph=True);_count(counts,'direct_loss_autograd_calls')
        known=torch.as_tensor(ctx['declared_open'][1][take].copy(),device=z.device)
        need(bool(torch.isfinite(direct).all())and bool((direct[~known]==0).all()),'FIRST_SIDE_OFFMASK_DIRECT_GRADIENT_ZERO')
        if supported:packet['loss'].backward();_count(counts,'backward_calls')
        witness=old._qualification_gradient_witness(model)
        if supported:need(witness['encoder_data_gradient_L2']>0,'FIRST_SIDE_POSITIVE_ENCODER_CONTACT')
        weight=model.readout.weight.grad;norms=torch.zeros(48,dtype=torch.float64,device=z.device)if weight is None else weight.to(torch.float64).square().sum(dim=1)
        need(bool(torch.isfinite(norms).all()),'FIRST_SIDE_FINITE_READOUT_GRADIENT')
        report={'probe_has_risk':supported,'direct_coordinate_order':['first_side_UP_logit'],
            'readout_weight_gradient_norm2':norms.cpu().tolist(),'nonzero_direct_gradient_counts':(direct!=0).sum(dim=0).cpu().tolist(),
            **{k:packet[k].detach().cpu().tolist()for k in('known_counts','UP_counts','DOWN_counts')},'parameter_gradient_witness':witness,
            'all_direct_gradients_finite':True,'outside_support_direct_gradients_zero':True,'future_mask_as_model_input':False}
    finally:
        optimizer.zero_grad(set_to_none=True)
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(_state(model)==before and _outside(model)==outside and core.state_sha(optimizer.state_dict())==opt,'FIRST_SIDE_PROBE_NONMUTATION')
    _count(counts,'gradient_probe_calls');return report






def require_first_side_reused_inputs(plan,reuse):
    keys=('normalization','input_binding')if plan['role']=='data'else('feature_snapshot','feature_archive','normalization','input_binding')
    need(all(plan['inputs'][k]==reuse[k]for k in keys),'FIRST_SIDE_EXACT_ORIGINAL_INPUTS')
    if plan['role']=='data':
        expected={'ledger_result':reuse['data_result'],'ledger_task':reuse['data_outputs']['task_contract'],
            'ledger_certificate':reuse['data_outputs']['target_certificate'],'target_arrays':reuse['data_outputs']['first_hit_targets']}
        need(all(plan['inputs'][k]==v for k,v in expected.items()),'FIRST_SIDE_EXACT_ORIGINAL_LEDGER')
    else:
        need(plan['recipe']==reuse['recipe']and plan['architecture']==reuse['architecture'],'FIRST_SIDE_EXACT_ORIGINAL_RECIPE_ARCHITECTURE')
        if plan['role']=='initial':need(plan['inputs']['recipe_reference']==reuse['historical_INITIAL_recipe_and_mechanics_only'],'FIRST_SIDE_EXACT_ORIGINAL_RECIPE_REFERENCE')


def require_first_side_completed_chain(result,terminal):
    need(result.get('complete')is True and result.get('test_data_used')is False
        and all(result.get(k)is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'))
        and terminal.get('status')=='COMPLETE'and type(terminal.get('exit_code'))is int and terminal['exit_code']==0
        and terminal.get('test_data_used')is False and terminal.get('claim')==result.get('claim')
        and type(result.get('claim'))is dict,'FIRST_SIDE_COMPLETED_CLAIM_AND_BOOKENDS')




def _batch_order_schedule(plan):
    order=execution.first_side_training_order(plan);support=plan['metadata']['batch_support'];flags=[support['any_first_side_by_batch'][i]for i in order]
    need(plan['role']=='scientific'and support['batches']==3694 and support['tail_rows']==22 and all(type(v)is bool and v for v in flags),'BATCH_ORDER_FULL_SUPPORTED_SCI_PASS')
    return {'batch_rows':96,'batches_per_pass':3694,'tail_rows':22,'logical_batches':3694,'update_flags':flags,'passes':1,'qualification_batch_order':[],'scope':execution.BATCH_ORDER_VISIT_SCOPE,'training_order_identity':plan['training_order_identity'],'canonical_batch_order':order}

def _batch_order_gate(policy,plan,binding,*,admitted):
    qualified=execution.batch_order_source_qualification(plan);scope=qualified['scope'];schema=execution.FIRST_SIDE_SCHEMAS['training']
    need(all(policy.get(k)is(admitted if k in('training_enabled','native_training_enabled')else False)for k in FLAGS),'BATCH_ORDER_GLOBAL_FLAGS')
    work=policy['current_work']['direction_low_adverse_work'];node=work['next_first_side_candidate']['batch_order_candidate'];gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get('scientific',{})
    need(node['scope_authorization']==execution.BATCH_ORDER_SCOPE and node['source_preparation_authorized']is True and job.get('plan')==gate.get('plan')==binding and job.get('stage')==plan['stage']and node['source_qualification']==gate.get('source_qualification')==plan['source_qualification'],'BATCH_ORDER_SCOPE_NEW_SCI_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')and gate.get('execution_authorized')is admitted and gate.get('training_authorized')is admitted and gate.get('scientific_fit_authorized')is admitted and all(gate.get(k)is False for k in('bounded_optimizer_updates_authorized','TEST_authorized','relaunch_authorized'))and all(type(gate.get(k))is int and gate[k]==v for k,v in{'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),'BATCH_ORDER_ONE_USE_SCI_ONLY')
    q=base.read(plan['source_qualification']);need(q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q['operator']==plan['operator']and q['source_commit']==plan['source_commit']and q['scope_authorization']==execution.BATCH_ORDER_SCOPE and q['source_owner_scopes'][schema]==plan['source_owners'],'BATCH_ORDER_QUALIFIED_CURRENT_SOURCE')
    if admitted:
        need(work['active_stage']==plan['stage']and work['active_plan']==binding and work['prepared_plan']is None and gate['SOURCE_backup_verified']is True,'BATCH_ORDER_ACTIVE_PHYSICAL_SOURCE')
        required=[binding,plan['source_qualification'],plan['operator'],*[v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json'],*[{'path':str(base.REPO/k),'sha256':v}for k,v in plan['source_owners'].items()],scope['preexisting_difference_qualification']]
        previous._physical_backups({'SOURCE':gate['SOURCE_backup']},required)


def _batch_order_scientific_prerequisites(plan,docs,spec):
    qualified=execution.batch_order_source_qualification(plan,docs['scope_authorization']);scope=qualified['scope'];baseline=qualified['baseline_source_owners']
    first_side=execution.is_first_side(plan);names=execution.FIRST_SIDE_NAMES if first_side else TRAINING_NAMES;schema=plan['schema_version']if first_side else TRAINING_SCHEMA
    support=plan['metadata']['batch_support'];flags=support['any_first_side_by_batch'if first_side else'any_risk_by_batch'];factory=docs['initial_result']['factory']
    for role in('warm','cold'):
        prior,result,terminal=(docs[role+'_'+key]for key in('plan','result','terminal'));binding=plan['inputs'][role+'_plan']
        need(binding==scope['baseline_plans'][role]and plan['inputs'][role+'_result']==scope['baseline_results'][role],'BATCH_ORDER_PINNED_HISTORICAL_TECHNICAL')
        need(execution.is_training(prior)and prior['name']==names[role]and prior['role']==result['role']==role
             and prior['source_owners']==baseline and prior['recipe']==plan['recipe']and prior['architecture']==plan['architecture']
             and prior['metadata']['model_contract']==spec and prior['metadata']['batch_support']==support
             and prior['inputs']['scope_authorization']==scope['original_integration_scope']and all(prior['inputs'][k]==plan['inputs'][k]for k in execution.FIRST_SIDE_CORE_INPUTS-{'scope_authorization'}),'SCI_OWN_TECHNICAL_IDENTITY')
        need(result['complete']is result['source_unchanged']is result['policy_unchanged']is result['all_input_bookends']is True
             and result['factory']==factory and result['old_weights_loaded']is False and result['test_data_used']is False
             and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['source_unchanged']is True
             and terminal['test_data_used']is False and terminal['plan']==result['plan']==binding and terminal['claim']==result['claim']
             and terminal['result']==plan['inputs'][role+'_result']and result['counts']==prior['limits']==execution.training_role_limits(role,plan['recipe'],flags)
             and result['payload_guard']['denied_attempts']==result['direction_io_firewall']['denied_attempts']==0,'SCI_COMPLETED_OWN_TECHNICAL')
        trajectory=result['trajectory']
        need(trajectory['schema_version']==schema+'_trajectory'and trajectory['model_function']==plan.get('model_function',execution.MODEL_FUNCTION)
             and trajectory['model_contract']==spec and trajectory['recipe']==plan['recipe']and trajectory['source_owners']==baseline
             and trajectory['data_refs']=={k:plan['inputs'][k]for k in('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics')}
             and trajectory['TRAIN_issue_ns_sha256']==docs['task_contract']['issue_ns_sha256']
             and trajectory['TRAIN_source_rows_sha256']==docs['task_contract']['source_rows_sha256']
             and trajectory['optimizer_parameter_names']==factory['optimizer_parameter_names']
             and trajectory['schedule']==_training_schedule(prior),'SCI_OWN_TECHNICAL_TRAJECTORY')
    warm,cold=docs['warm_result'],docs['cold_result'];need(warm['trajectory']==cold['trajectory'],'SCI_SAME_WARM_COLD_TRAJECTORY')
    cr,rr,ar=(docs[k]for k in('warm_restore_receipt','warm_reference_receipt','cold_replay_receipt'));wc=warm['checkpoints'];cc=cold['checkpoints'];cp=docs['cold_plan']
    need(set(wc)=={'CURSOR001','REFERENCE_CURSOR002'}and set(cc)=={'REPLAYED_CURSOR002'}
         and wc['CURSOR001']['receipt']==plan['inputs']['warm_restore_receipt']and wc['REFERENCE_CURSOR002']['receipt']==plan['inputs']['warm_reference_receipt']
         and cc['REPLAYED_CURSOR002']['receipt']==plan['inputs']['cold_replay_receipt']
         and all(cp['inputs'][key]==plan['inputs'][value]for key,value in(('restore_plan','warm_plan'),('restore_result','warm_result'),('restore_terminal','warm_terminal'),
             ('restore_receipt','warm_restore_receipt'),('reference_receipt','warm_reference_receipt')))
         and cp['inputs']['restore_checkpoint']==cr['checkpoint'],'SCI_OWN_RESTORE_LINEAGE')
    proof_keys={'trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores'}
    for slot,receipt,cursor in((wc['CURSOR001'],cr,1),(wc['REFERENCE_CURSOR002'],rr,2),(cc['REPLAYED_CURSOR002'],ar,2)):
        need(slot['receipt_document']==receipt and slot['checkpoint']==receipt['checkpoint']and receipt['plan']==plan['inputs']['warm_plan']
             and receipt['cursor']==cursor and receipt['cursor_semantics']=='selected_qualification_batch_count_not_scientific_TRAIN_prefix'
             and receipt['selected_canonical_batches']==[0,3693]and receipt['outside']==factory['outside']and set(receipt['proof'])==proof_keys
             and all(isinstance(v,str)and len(v)==64 and all(c in'0123456789abcdef'for c in v)for v in receipt['proof'].values()),'SCI_OWN_FULL10_RECEIPTS')
    need(cold['restored_full10_proof']==cr['proof']and ar['proof']==rr['proof']and ar['parent_process']!=cr['parent_process']
         and cold['cold_parity']=={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True},'SCI_FRESH_PROCESS_FULL10_PARITY')
    gradient=warm['gradient_contact'];norms=np.asarray(gradient['readout_weight_gradient_norm2'],np.float64)
    need(gradient['probe_has_risk']is True and gradient['all_direct_gradients_finite']is gradient['outside_support_direct_gradients_zero']is True
         and norms.shape==((48,)if first_side else(48,2,3))and np.isfinite(norms).all()and np.all(norms>=0)
         and (len(gradient['known_counts'])==48 if first_side else np.asarray(gradient['hazard_exposure_counts']).shape==np.asarray(gradient['event_counts']).shape==(48,2))
         and gradient['parameter_gradient_witness']['encoder_data_gradient_L2']>0,'SCI_POSITIVE_AGGREGATE_ENCODER_CONTACT')
    order=execution.first_side_training_order(plan);need([order[0],order[-1]]==cr['selected_canonical_batches']==[0,3693],'BATCH_ORDER_ENDPOINT_MECHANICS_COVERAGE')
    docs['_batch_order_mechanics_reuse']={k:v for k,v in qualified.items()if k not in('scope','baseline_source_owners')}
    docs['_batch_order_mechanics_reuse']['original_plans']={r:scope['baseline_plans'][r]for r in('initial','warm','cold')}
    return [plan['inputs'][k]for k in TRAINING_SCI_INPUTS]+[cr['checkpoint'],rr['checkpoint'],ar['checkpoint']]

# Exact opt-in joint DATA and zero-update INITIAL; numerical owners remain separate.
JOINT_OUTPUT_KEYS=('activity_logits','certifiability_logits','side_logits','joint_path_mean_atr','joint_path_prediction_valid')


def joint_batch_support(target):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    masks=targets._joint_masks(target['state_truth']);n=len(target['issue_ns']);state={k:[]for k in masks};continuous=[];any_known=[]
    for left in range(0,n,96):
        for key,value in masks.items():state[key].append(value[left:left+96].sum(axis=0,dtype=np.int64).tolist())
        cells=target['target_mask'][left:left+96].sum(axis=0,dtype=np.int64).tolist();continuous.append(cells)
        any_known.append(bool(sum(state['A'][-1])+sum(sum(row)for row in cells)))
    return {'rows':n,'batch_rows':96,'batches':len(any_known),'tail_rows':n-96*(len(any_known)-1),
        'state_known_counts_by_batch':state,'continuous_known_counts_by_batch':continuous,
        'any_known_by_batch':any_known,'all_batches_any_known':all(any_known)}


def _joint_gate(policy,plan,binding,*,admitted):
    if execution.is_joint_training(plan):return _joint_training_gate(policy,plan,binding,admitted=admitted)
    role=plan['role'];need(execution.is_joint(plan)and role in('data','initial')and all(policy.get(k)is False for k in FLAGS),'JOINT_ROLE_FLAGS')
    work=policy['current_work']['direction_low_adverse_work'];node=work['joint_state_path_candidate']['data_initial_dispatch']
    gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get(role,{})
    need(node.get('scope_authorization')==execution.JOINT_SCOPE and node.get('source_preparation_authorized')is True
        and job.get('stage')==plan['stage']and job.get('plan')==binding
        and node.get('source_qualification')==gate.get('source_qualification')==plan['source_qualification'],'JOINT_SCOPE_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')and gate.get('plan')==binding
        and gate.get('execution_authorized')is admitted
        and all(gate.get(k)is False for k in('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized'))
        and all(type(gate.get(k))is int and gate[k]==v for k,v in
            {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),'JOINT_ZERO_UPDATE_ONE_USE')
    q=base.read(plan['source_qualification'])
    need(q.get('status')=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q.get('operator')==plan['operator']
        and q.get('source_commit')==plan['source_commit']and q.get('scope_authorization')==execution.JOINT_SCOPE
        and q.get('source_owner_scopes',{}).get(execution.JOINT_SCHEMAS[role])==plan['source_owners'],'JOINT_SOURCE_Q')
    if admitted:
        need(work.get('active_stage')==plan['stage']and work.get('active_plan')==binding
            and work.get('prepared_plan')is None and gate.get('SOURCE_backup_verified')is True,'JOINT_ACTIVE_SOURCE')
        required=[binding,plan['source_qualification'],plan['operator']]+[v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json']
        required += [{'path':str(base.REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]
        previous._physical_backups({'SOURCE':gate['SOURCE_backup']},required)


def _joint_data_guard(plan):
    import re,sys
    inputs={plan['inputs'][k]['path']for k in('state_arrays','raw_arrays')};root=Path(plan['output_root'])
    outputs={str(root/'JOINT_TARGETS.npz')};state={'enabled':False,'denied_attempts':0,'physical_payload_opens':{}}
    def deny(path):
        state['denied_attempts']+=1;raise PermissionError('JOINT_DATA_UNBOUND_OR_WRITE_PAYLOAD:'+path)
    def audit(event,args):
        if event!='open'or not args or isinstance(args[0],int):return
        try:path=os.fsdecode(os.fspath(args[0]))
        except TypeError:return
        p=Path(path);suffixes=('.npz','.npy','.pt','.parquet','.safetensors')
        staging=any(ext+'.'in p.name.lower()for ext in suffixes)
        if p.suffix.lower()not in suffixes and not staging:return
        if not state['enabled']:deny(path)
        mode=args[1]if len(args)>1 else None;flags=args[2]if len(args)>2 else 0
        if staging:
            match=re.fullmatch(r'\.(.+)\.staging\.([0-9a-f]{32})',p.name)
            canonical=str(root/match.group(1))if match else None
            allowed=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0)
            if not match or p.parent!=root or path!=str(p)or canonical not in outputs or mode is not None or type(flags)is not int or flags not in(allowed,allowed|getattr(os,'O_CLOEXEC',0)):deny(path)
            path=canonical
        else:
            if path not in inputs|outputs:deny(path)
            writing=(isinstance(mode,str)and any(c in mode for c in'wa+x'))or(isinstance(flags,int)and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
            if writing:deny(path)
        state['physical_payload_opens'][path]=state['physical_payload_opens'].get(path,0)+1
    sys.addaudithook(audit);return state


def _joint_metadata(plan,docs):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    scope=docs['scope_authorization'];qualified=docs['statistics_result']
    expected_scope=execution.JOINT_TRAINING_SCOPE if execution.is_joint_training(plan)else execution.JOINT_SCOPE
    need(plan['inputs']['scope_authorization']==expected_scope and scope['source_preparation_authorized']is True
        and all(scope[k]is False for k in('actual_payload_reads_authorized','genuine_model_construction_or_forward_authorized','training_authorized','TEST_authorized'))
        and plan['inputs']['statistics_result']==scope['reuse']['statistics_result']
        and all(plan['source_owners'].get(k)==v['sha256']for k,v in scope['frozen_numerical_core'].items()),'JOINT_EXACT_SOURCE_SCOPE')
    need(qualified['status']=='COMPLETE_TRAIN_STATS_NO_MODEL'and qualified['source_unchanged']is qualified['all_input_bookends']is True
        and all(qualified[k]is False for k in('training_performed','test_data_used','model_construction_or_forward_performed','CUDA_initialized','new_price_labels_or_thresholds')),'JOINT_QUALIFIED_STATISTICS_RESULT')
    original=qualified['result'];task,cert,stats=targets.require_joint_model_data(original['task_contract'],original['target_certificate'],original['fit_statistics'])
    need((task,cert,stats)==(original['task_contract'],original['target_certificate'],original['fit_statistics'])
        and original['state_prior']==stats['state_prior']and plan['metadata']['batch_support']==stats['prefit_batch_support'],'JOINT_REUSED_SEALED_METADATA_EXACT')
    if plan['role']=='initial'or execution.is_joint_training(plan):
        reference=docs['recipe_reference']
        need(plan['inputs']['recipe_reference']==scope['reuse']['input_recipe_provenance_only']
            and plan['recipe']==execution.RECIPE==reference['recipe']and plan['architecture']==reference['architecture'],'JOINT_REUSED_RECIPE')
        for key in('normalization','input_binding'):
            need(plan['inputs'][key]==reference['inputs'][key],'JOINT_REUSED_INPUT:'+key)
    pop=docs['normalization']['fit_population']
    need(task['rows']==execution.TRAIN_ROWS and task['nominal_batch_rows']==96
        and pop['issue_rows']==task['rows']and pop['cutoff_ns']==task['fit_cutoff_ns']
        and all(pop['selected_'+k+'_sha256']==task[k+'_sha256']for k in('issue_ns','source_rows'))
        and docs['input_binding']['input_normalization_sha256']==docs['normalization']['contract_sha256'],'JOINT_FROZEN_FULL_TRAIN_NORMALIZATION')
    return task,cert,stats


def _inspect_joint(path,sha256,*,admitted):
    plan=execution.read_plan(path,sha256);training=execution.is_joint_training(plan)
    facts=(execution.joint_training_launch_facts if training else execution.joint_launch_facts)(path,sha256);role=plan['role'];binding={'path':str(path),'sha256':sha256}
    guard=_joint_data_guard(plan)if role=='data'else previous.payload_guard(plan)
    need(Path.cwd().resolve()==base.REPO and base.git('branch','--show-current')=='work/gx1-current'
        and plan['source_commit']==base.git('rev-parse','HEAD'),'JOINT_CURRENT')
    dirty=set(base.git('diff','--name-only').splitlines())|set(base.git('diff','--cached','--name-only').splitlines())
    need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'JOINT_FROZEN_SOURCE');_source(plan)
    docs={k:base.read(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'}
    task,cert,stats=_joint_metadata(plan,docs)
    if role=='data':
        for key in('state_arrays','raw_arrays','raw_headers'):
            need(plan['inputs'][key]==task['source_refs'][key],'JOINT_SOURCE_INPUT:'+key)
        need(plan['inputs']['HLC_dataset']==task['source_refs']['state_dataset']
            and plan['inputs']['HLC_certificate']=={k:task['state_observation_certificate_ref'][k]for k in('path','sha256')}
            and plan['inputs']['raw_certificate']==task['source_refs']['raw_certificate'],'JOINT_STATE_RAW_METADATA')
        _joint_parent_preservation(plan,docs)
    else:
        from gx1.models import native_m5_low_adverse_mean_v1 as model
        need((docs['task_contract'],docs['target_certificate'],docs['fit_statistics'])==(task,cert,stats),'JOINT_OWN_DATA_REUSED_METADATA_EXACT')
        data,terminal,q=docs['data_result'],docs['data_terminal'],docs['data_qualification']
        need(data['complete']is data['data_qualified']is data['model_ready']is True and data['test_data_used']is False
            and data['role']=='data'and data['schema_version']==execution.JOINT_SCHEMAS['data']+'_result'
            and data['plan']['path']==str(execution.EVIDENCE/(execution.JOINT_NAMES['data']+'_PLAN.json'))
            and all(data[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'))
            and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['test_data_used']is False
            and terminal['result']==plan['inputs']['data_result']and terminal['plan']==data['plan']and terminal['claim']==data['claim'],'JOINT_OWN_DATA_COMPLETE')
        for key,output in(('target_arrays','joint_targets'),('task_contract','task_contract'),('target_certificate','target_certificate'),('fit_statistics','fit_statistics'),('data_qualification','data_qualification')):
            need(data['outputs'][output]==plan['inputs'][key],'JOINT_OWN_DATA_OUTPUT:'+key)
        need(q['schema_version']==execution.JOINT_SCHEMAS['data']+'_data_qualification'
            and all(q[k]is True for k in('model_ready','data_qualified','all_issue_axis_and_UNKNOWN_preserved','reused_metadata_byte_exact'))
            and q['target_statistics_fits']==q['prior_fits']==0 and q['input_normalization_refit']is q['future_target_metadata_as_forward_input']is False
            and q['output_ref']==plan['inputs']['target_arrays']and q['output_array_headers']==cert['array_headers']
            and q['statistics_result']==plan['inputs']['statistics_result']and q['rows']==task['rows']
            and q['horizon_minutes']==task['horizon_minutes']and q['input_normalization']==plan['inputs']['normalization']
            and q['input_binding']==plan['inputs']['input_binding']and q['batch_support']==plan['metadata']['batch_support'],'JOINT_DATA_QUALIFICATION')
        need(all(q[key]==plan['inputs'][key]for key in('task_contract','target_certificate','fit_statistics'))
            and q['state_prior_sha256']==stats['state_prior']['contract_sha256'],'JOINT_DQ_METADATA_OUTPUTS')
        for key in('feature_snapshot','feature_archive'):
            need(plan['inputs'][key]==docs['recipe_reference']['inputs'][key],'JOINT_REUSED_INPUT:'+key)
        need(docs['feature_snapshot']['archive']==plan['inputs']['feature_archive']and len(docs['feature_snapshot']['arrays'])==27,'JOINT_GENUINE_FEATURE_SNAPSHOT')
        spec=model.joint_contract(input_normalization=docs['normalization'],input_binding=docs['input_binding'],architecture=plan['architecture'],task_contract=task,target_certificate=cert,fit_statistics=stats)
        need(spec==plan['metadata']['model_contract'],'JOINT_EXACT_MODEL_CONTRACT')
        required=[plan['inputs'][k]for k in('feature_archive','target_arrays','recipe_reference')]
        if training:required+=_joint_training_prerequisites(plan,docs,spec)
    if role!='data':previous._physical_backups(plan['existing_input_physical_backup'],required)
    pref=base.ref(base.POLICY);_joint_gate(base.read(pref),plan,binding,admitted=admitted)
    need(guard['physical_payload_opens']=={},'JOINT_METADATA_NO_PAYLOAD');live={}
    if role!='data':
        import torch
        from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
        need(not torch.cuda.is_initialized(),'JOINT_METADATA_NO_CUDA');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':plan,'policy':pref,'output_root':facts['output_root'],'preflight':not admitted,
        'live_runtime':live,'payload_guard':guard,'documents':docs}


def _joint_parent_preservation(plan,docs):
    expected={'path':str(execution.EVIDENCE/'M5_FIRST_SIDE_TRUTH_OBJECTIVE_COVERAGE_20261208_001_PARENT_PHYSICAL_REVIEW.json'),
        'sha256':'b356e7b7e604d61612edac6a6fb80d3f6d2a1c3dfe867175cfc2aa6707ecb582'}
    review=docs['parent_physical_review'];need(plan['inputs']['parent_physical_review']==expected
        and review['status']=='PASS_REGISTERED_PARENT_PHYSICAL_METADATA_COVERAGE_ALL_THREE_NOT_FRESH_PAYLOAD_READBACK','JOINT_REGISTERED_PARENT_REVIEW')
    for name,key,member_key in(('FUTURE_STATE_HLC_TARGETS001','state_arrays','exact_original_manifest_member'),('RAW_TARGETS','raw_arrays','exact_manifest_member')):
        parent=review['parents'][name];member=parent[member_key]
        need(parent['payload']==plan['inputs'][key]and parent['registered_separate_Mac_preservation_proven']is True
            and all(member[k]==parent['payload'][k]for k in('path','sha256'))
            and parent['receipt_original_physical_fields']['F_FULLFSYNC']is True,'JOINT_REGISTERED_PARENT:'+name)
    hlc=review['parents']['FUTURE_STATE_HLC_TARGETS001']
    need(hlc['historical_schema_not_remapped_to_new_receipt_format']is True
        and hlc['original_Mac_manifest_JSON_SHA_and_exact_member_checked_in_current_read_only_review']is True
        and hlc['receipt_original_physical_fields']['independent_readback']is True
        and hlc['manifest_original_physical_fields']['independent_local_readback']is True
        and hlc['manifest_original_physical_fields']['F_FULLFSYNC']is True
        and hlc['receipt_original_physical_fields']['manifest_sha256']==hlc['physical_metadata']['manifest']['sha256']==hlc['chain_value'],'JOINT_ORIGINAL_HLC_PHYSICAL_FIELDS')


def _publish_joint_targets(root,arrays,headers):
    import io
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes
    actual={k:{'shape':list(v.shape),'dtype':v.dtype.str,'sha256':base.digest(v)}for k,v in arrays.items()}
    need(len(actual)==19 and actual==headers,'JOINT_PREPUBLICATION_19_HEADERS')
    stream=io.BytesIO();np.savez_compressed(stream,**arrays);raw=stream.getvalue();stream.close()
    digest=old._strict_npz_bytes(raw,headers);path=root/'JOINT_TARGETS.npz';_publish_bytes(path,raw);binding=base.ref(path)
    need(binding['sha256']==digest,'JOINT_PUBLISHED_ARCHIVE_SHA')
    with np.load(path,allow_pickle=False)as saved:
        need(len(saved.files)==19 and set(saved.files)==set(headers),'JOINT_READBACK_19_NAMES')
        for key,h in headers.items():
            value=saved[key];need(not value.dtype.hasobject and value.dtype.str==h['dtype']and list(value.shape)==h['shape']and base.digest(value)==h['sha256'],'JOINT_READBACK_BYTES:'+key)
    return {'arrays':binding,'array_headers':actual}


def _execute_joint_data(plan,docs,root,counts):
    from gx1.audit import native_m5_first_hit_direction_audit_v1 as audited
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    task,cert,stats=_joint_metadata(plan,docs)
    state=audited.load_arrays(plan['inputs']['state_arrays'],docs['HLC_dataset']['array_headers'],targets.JOINT_STATE_KEYS,counts)
    raw=audited.load_arrays(plan['inputs']['raw_arrays'],docs['raw_headers'],targets.JOINT_RAW_KEYS,counts)
    packet=targets.project_joint_fit_targets(state_arrays=state,raw_arrays=raw,task_contract=task);_count(counts,'projection_calls')
    need(targets.make_joint_target_certificate(targets=packet,task_contract=task,state_prior=stats['state_prior'])==cert,'JOINT_PROJECTED_CERTIFICATE_EXACT')
    support=joint_batch_support(packet);need(support==stats['prefit_batch_support']==plan['metadata']['batch_support'],'JOINT_PROJECTED_BATCH_SUPPORT')
    saved=_publish_joint_targets(root,targets.flatten_joint_targets(packet,task_contract=task),cert['array_headers'])
    for key in('target_archive_writes','target_archive_readbacks','target_prepublication_validations'):_count(counts,key)
    _count(counts,'target_arrays_readback',19)
    outputs={'joint_targets':saved['arrays'],'task_contract':base.publish_json(root,'TASK_CONTRACT.json',task),
        'target_certificate':base.publish_json(root,'TARGET_CERTIFICATE.json',cert),'fit_statistics':base.publish_json(root,'FIT_STATISTICS.json',stats)}
    need(tuple(base.read(outputs[k])for k in('task_contract','target_certificate','fit_statistics'))==(task,cert,stats),'JOINT_METADATA_READBACK_EXACT')
    q={'schema_version':execution.JOINT_SCHEMAS['data']+'_data_qualification','data_qualified':True,'model_ready':True,
        'rows':task['rows'],'horizon_minutes':task['horizon_minutes'],'population_role':'TRAIN','statistics_result':plan['inputs']['statistics_result'],
        'output_ref':saved['arrays'],'output_array_headers':saved['array_headers'],'reused_metadata_byte_exact':True,
        'task_contract':outputs['task_contract'],'target_certificate':outputs['target_certificate'],'fit_statistics':outputs['fit_statistics'],
        'state_prior_sha256':stats['state_prior']['contract_sha256'],'target_statistics_fits':0,'prior_fits':0,
        'all_issue_axis_and_UNKNOWN_preserved':True,'input_normalization':plan['inputs']['normalization'],
        'input_binding':plan['inputs']['input_binding'],'input_normalization_refit':False,'future_target_metadata_as_forward_input':False,'batch_support':support}
    outputs['data_qualification']=base.publish_json(root,'DATA_QUALIFICATION.json',q)
    return {'outputs':outputs,'data_qualified':True,'model_ready':True,'reused_metadata_byte_exact':True,'training_performed':False,'old_weights_loaded':False}


def _joint_context(plan,docs,counts):
    from gx1.audit import build_native_m5_ta_feature_cache_v1 as cache
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    task,cert,stats=targets.require_joint_model_data(docs['task_contract'],docs['target_certificate'],docs['fit_statistics'])
    provider=cache.load_snapshot(plan['inputs']['feature_snapshot'])
    _count(counts,'feature_archive_decodes');_count(counts,'feature_arrays_decoded',27);_count(counts,'context_loads')
    flat=old.decode_npz(plan['inputs']['target_arrays'],cert['array_headers'])
    _count(counts,'target_archive_decodes');_count(counts,'target_arrays_decoded',19)
    target=targets.unflatten_joint_targets(flat,task_contract=task)
    need(targets.make_joint_target_certificate(targets=target,task_contract=task,state_prior=stats['state_prior'])==cert,'JOINT_ACTUAL_TARGET_CERTIFICATE')
    for array in flat.values():array.flags.writeable=False
    norm,binding=docs['normalization'],docs['input_binding'];positions=np.searchsorted(provider.issue_ns,target['issue_ns'])
    need(provider.input_binding(norm)==binding and np.all(positions<len(provider.issue_ns))
        and np.array_equal(provider.issue_ns[positions],target['issue_ns'])
        and np.array_equal(provider.source_row[positions],target['source_rows'])and provider.input_ready[positions].all(),'JOINT_EXACT_PROVIDER_JOIN')
    need(joint_batch_support(target)==stats['prefit_batch_support']==plan['metadata']['batch_support'],'JOINT_ACTUAL_BATCH_SUPPORT')
    return {'joint':True,'provider':provider,'normalization':norm,'input_binding':binding,'target':target,
        'statistics':stats,'task':task,'rows':task['rows']}


def _joint_model(model):
    return model.research_objective.get('model_function')==execution.JOINT_MODEL_FUNCTION


def _joint_forward_output(out,n,device):
    import torch
    need(type(out)is dict and set(out)==set(JOINT_OUTPUT_KEYS),'JOINT_FORWARD_KEYS')
    for key in JOINT_OUTPUT_KEYS:
        value=out[key];shape=(n,5,7)if key in JOINT_OUTPUT_KEYS[3:]else(n,5)
        need(isinstance(value,torch.Tensor)and value.shape==shape and value.device==device
            and value.dtype==(torch.bool if key==JOINT_OUTPUT_KEYS[-1]else torch.float32)
            and bool(value.all()if key==JOINT_OUTPUT_KEYS[-1]else torch.isfinite(value).all()),'JOINT_RAW_FORWARD:'+key)
    for lo,hi in((2,3),(5,6)):
        need(bool((out['joint_path_mean_atr'][...,lo]>=0).all())and bool((out['joint_path_mean_atr'][...,hi]>=out['joint_path_mean_atr'][...,lo]).all()),'JOINT_FORWARD_MAE_ORDER')
    return out


def joint_initial_scores(prediction,target,statistics,task):
    import torch
    from gx1.contracts.market_state_ta_integrated_objective_v1 import joint_state_path_score_sums
    kwargs={'truth':target['state_truth'],'target_atr':target['target_atr'],'target_known':target['target_mask'],
        'fold_upper_ns':task['fit_cutoff_ns'],'observation_contracts':task['observation_contracts'],'observation_role':'TRAIN',
        'fit_rms_atr':statistics['fit_rms_atr_float64'],'train_prior_probability':statistics['state_probability_float64']}
    n=len(target['issue_ns'])
    need(all(np.array_equal(prediction[key],np.broadcast_to(np.asarray(statistics['state_factory_logits_float32'][name],np.float32),(n,5)))for key,name in zip(JOINT_OUTPUT_KEYS[:3],('A','C','S')))
        and np.array_equal(prediction['joint_path_mean_atr'],np.broadcast_to(np.asarray(statistics['factory_decoded_mean_atr_float32'],np.float32),(n,5,7))),'JOINT_SCORE_ACTUAL_F32_FACTORY')
    actual={k:torch.from_numpy(prediction[k])for k in JOINT_OUTPUT_KEYS}
    model=joint_state_path_score_sums(model_output=actual,**kwargs)
    prior=statistics['state_probability_float64'];frozen={}
    for key,name in zip(JOINT_OUTPUT_KEYS[:3],('A','C','S')):
        p=np.asarray(prior[name],np.float64);frozen[key]=torch.from_numpy(np.log(p/(1-p))).expand(n,-1)
    frozen['joint_path_mean_atr']=torch.tensor(statistics['fit_mean_atr_float64'],dtype=torch.float64).expand(n,-1,-1)
    frozen['joint_path_prediction_valid']=torch.ones((n,5,7),dtype=torch.bool)
    reference=joint_state_path_score_sums(model_output=frozen,**kwargs)
    need(model['denominator']==reference['denominator']==statistics['global_TRAIN_M'],'JOINT_OWN_FIXED_TRAIN_DENOMINATOR')
    for j,tf in enumerate(task['timeframes']):
        for key in('A','C','S'):
            need(model['per_tf'][tf]['binary'][key]['known_count']==statistics['state_known_counts'][key][j],'JOINT_BINARY_COHORT:'+tf+':'+key)
        need([v['known_count']for v in model['per_tf'][tf]['continuous']]==statistics['known_counts'][j],'JOINT_CONTINUOUS_COHORT:'+tf)
    return {'references':{'model_F32':model,'own_INITIAL_F32':model,'frozen_TRAIN_F64':reference},
        'rows':n,'issue_ns_sha256':base.digest(target['issue_ns']),'source_rows_sha256':base.digest(target['source_rows']),
        'state_known_counts':statistics['state_known_counts'],'continuous_known_counts':statistics['known_counts'],
        'continuous_unknown_counts':statistics['unknown_counts'],'global_TRAIN_M':statistics['global_TRAIN_M'],
        'all_issue_axis_and_UNKNOWN_preserved':True,'target_statistics_fits':0,'prior_fits':0,
        'F64_reference_is_not_F32_device_bitidentity_claim':True,'generalization_or_economic_edge_proven':False}


def _joint_readout(model,ctx,counts,root):
    import torch
    from gx1.audit import native_m5_full_direction_study_v1 as old
    before,outside=_state(model),_outside(model);n=ctx['rows'];target=ctx['target']
    prediction={'issue_ns':target['issue_ns'],'source_rows':target['source_rows'],
        **{k:np.empty((n,5),np.float32)for k in JOINT_OUTPUT_KEYS[:3]},
        'joint_path_mean_atr':np.empty((n,5,7),np.float32),'joint_path_prediction_valid':np.empty((n,5,7),bool)}
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,96):
                take=np.arange(left,min(left+96,n),dtype=np.int64);out=_forward(model,ctx,take,counts)
                need(all(torch.equal(out[k],model.joint_state_factory_logits[j][None].expand_as(out[k]))for j,k in enumerate(JOINT_OUTPUT_KEYS[:3]))
                    and torch.equal(out['joint_path_mean_atr'],model.joint_factory_mean_atr[None].expand_as(out['joint_path_mean_atr'])),'JOINT_ACTUAL_DEVICE_F32_FACTORY')
                for key in JOINT_OUTPUT_KEYS:prediction[key][take]=out[key].cpu().numpy()
    finally:
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(_state(model)==before and _outside(model)==outside,'JOINT_READOUT_STATE_RNG_MODES')
    metrics=joint_initial_scores(prediction,target,ctx['statistics'],ctx['task']);_count(counts,'score_calls')
    saved=old._publish_qualification_npz(root,'INITIAL_PREDICTIONS.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):_count(counts,key)
    need(_state(model)==before and _outside(model)==outside,'JOINT_SCORE_BOOKENDS')
    return {'prediction':saved,'metrics':metrics,'state_RNG_modes_preserved':True,'all_raw_published_arrays_finite':True,
        'actual_device_50_outputs_match_factory_exactly':True,'factory_output_equality_required':True}

# Own joint two-step qualification only; no scientific role or readout dispatch.
def _joint_training_schedule(plan):
    need(execution.is_joint_training(plan)and plan['role']in('warm','cold'),'JOINT_TECHNICAL_ONLY')
    support=plan['metadata']['batch_support'];b=support['batches'];order=[0,b-1]
    return {'batch_rows':96,'batches_per_pass':b,'tail_rows':support['tail_rows'],'logical_batches':2,
        'update_flags':[support['any_known_by_batch'][i]for i in order],'passes':1,
        'qualification_batch_order':order,'scope':'first_and_last_whole_issue_batches_NOT_scientific_prefix'}


def _joint_training_gate(policy,plan,binding,*,admitted):
    role=plan['role'];need(execution.is_joint_training(plan)and role in('warm','cold')
        and all(policy.get(k)is(admitted if k in('training_enabled','native_training_enabled')else False)for k in FLAGS),'JOINT_TRAINING_ROLE_FLAGS')
    work=policy['current_work']['direction_low_adverse_work'];node=work['joint_state_path_candidate']['training_campaign']
    gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get(role,{})
    need(node.get('scope_authorization')==execution.JOINT_TRAINING_SCOPE and node.get('source_preparation_authorized')is True
        and job.get('stage')==plan['stage']and job.get('plan')==binding
        and node.get('source_qualification')==gate.get('source_qualification')==plan['source_qualification'],'JOINT_TRAINING_SCOPE_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')and gate.get('plan')==binding
        and gate.get('execution_authorized')is admitted and gate.get('training_authorized')is admitted
        and gate.get('bounded_optimizer_updates_authorized')is admitted
        and all(gate.get(k)is False for k in('scientific_fit_authorized','TEST_authorized','relaunch_authorized'))
        and all(type(gate.get(k))is int and gate[k]==v for k,v in
            {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),'JOINT_TRAINING_ONE_USE')
    q=base.read(plan['source_qualification'])
    need(q.get('status')=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q.get('operator')==plan['operator']
        and q.get('source_commit')==plan['source_commit']and q.get('scope_authorization')==execution.JOINT_TRAINING_SCOPE
        and q.get('source_owner_scopes',{}).get(execution.JOINT_TRAINING_SCHEMA)==plan['source_owners'],'JOINT_TRAINING_SOURCE_Q')
    if admitted:
        need(work.get('active_stage')==plan['stage']and work.get('active_plan')==binding
            and work.get('prepared_plan')is None and gate.get('SOURCE_backup_verified')is True,'JOINT_TRAINING_ACTIVE_SOURCE')
        required=[binding,plan['source_qualification'],plan['operator']]+[v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json']
        required += [{'path':str(base.REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]
        previous._physical_backups({'SOURCE':gate['SOURCE_backup']},required)


def _joint_training_prerequisites(plan,docs,spec):
    scope=docs['scope_authorization'];reference=docs['recipe_reference'];initial,it=docs['initial_result'],docs['initial_terminal']
    need(plan['role']in scope['roles']==['warm','cold']and scope['schema']==execution.JOINT_TRAINING_SCHEMA
        and scope['genuine_native_model_or_optimizer_work_authorized']is scope['genuine_payload_reads_authorized']is False
        and scope['model_contract_sha256']==spec['contract_sha256']and scope['architecture']==plan['architecture']
        and scope['recipe']==plan['recipe']and plan['inputs']['recipe_reference']==scope['own_INITIAL']['plan']
        and plan['inputs']['initial_result']==scope['own_INITIAL']['result']and plan['inputs']['initial_terminal']==scope['own_INITIAL']['terminal'],'JOINT_TRAINING_OWN_SCOPE_INITIAL')
    same=execution.JOINT_INITIAL_INPUTS-{'scope_authorization','recipe_reference'}
    need(execution.is_joint(reference)and reference['role']=='initial'and reference['name']==execution.JOINT_NAMES['initial']
        and reference['metadata']['model_contract']==spec and all(reference['inputs'][k]==plan['inputs'][k]for k in same),'JOINT_TRAINING_SAME_DATA_INPUTS')
    need(initial['complete']is True and initial['role']=='initial'and initial['test_data_used']is False
        and initial['training_performed']is initial['old_weights_loaded']is False
        and all(initial[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'))
        and initial['plan']==plan['inputs']['recipe_reference']and it['status']=='COMPLETE'and it['exit_code']==0 and it['test_data_used']is False
        and it['plan']==initial['plan']and it['claim']==initial['claim']and it['result']==plan['inputs']['initial_result']
        and initial['factory']['initial_only']is True and initial['factory']['authority']=='INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'
        and initial['factory']['model_contract']==spec and initial['readout']['actual_device_50_outputs_match_factory_exactly']is True
        and initial['readout']['factory_output_equality_required']is True
        and initial['counts']['NN_forwards']==3694 and initial['counts']['forward_rows']==execution.TRAIN_ROWS
        and initial['counts']['optimizer_updates']==0,'JOINT_TRAINING_QUALIFIED_INITIAL_NOT_WEIGHTS')
    data=scope['data'];need(plan['inputs']['data_result']==data['result']and plan['inputs']['data_terminal']==data['terminal'],'JOINT_TRAINING_DATA_REFS')
    for key,output in(('target_arrays','joint_targets'),('task_contract','task_contract'),('target_certificate','target_certificate'),('fit_statistics','fit_statistics'),('data_qualification','data_qualification')):
        need(plan['inputs'][key]==data['outputs'][output],'JOINT_TRAINING_DATA_OUTPUT:'+key)
    backups=plan['existing_input_physical_backup']
    need(data['physical_preservation']['FINAL']in backups.values()and scope['own_INITIAL']['physical_preservation']['FINAL']in backups.values(),'JOINT_TRAINING_DATA_INITIAL_FINAL')
    required=[plan['inputs'][k]for k in('initial_result','initial_terminal')]
    if plan['role']=='cold':
        warm,wr,wt=docs['restore_plan'],docs['restore_result'],docs['restore_terminal'];cr,rr=docs['restore_receipt'],docs['reference_receipt']
        need(execution.is_joint_training(warm)and warm['role']==wr['role']=='warm'and warm['name']==execution.JOINT_TRAINING_NAMES['warm']
            and wr['complete']is True and wr['test_data_used']is False and wr['training_performed']is True and wr['old_weights_loaded']is False
            and wr['factory']==initial['factory']
            and all(wr[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'))
            and wt['status']=='COMPLETE'and wt['exit_code']==0 and wt['test_data_used']is False and wt['claim']==wr['claim']
            and wt['plan']==wr['plan']==cr['plan']==rr['plan']==plan['inputs']['restore_plan']and wt['result']==plan['inputs']['restore_result']
            and warm['metadata']['model_contract']==spec and warm['source_owners']==plan['source_owners']and warm['recipe']==plan['recipe']
            and warm['metadata']['batch_support']==plan['metadata']['batch_support']and all(warm['inputs'][k]==plan['inputs'][k]for k in same|{'recipe_reference','initial_result','initial_terminal'})
            and wr['checkpoints']['CURSOR001']['checkpoint']==cr['checkpoint']==plan['inputs']['restore_checkpoint']
            and wr['checkpoints']['CURSOR001']['receipt']==plan['inputs']['restore_receipt']
            and wr['checkpoints']['REFERENCE_CURSOR002']['receipt']==plan['inputs']['reference_receipt']
            and wr['checkpoints']['REFERENCE_CURSOR002']['checkpoint']==rr['checkpoint']
            and cr['cursor']==1 and rr['cursor']==2 and wr['counts']['optimizer_updates']==2,'JOINT_COLD_OWN_WARM_FULL10_LINEAGE')
        required.append(plan['inputs']['restore_checkpoint'])
    return required


def _joint_loss_context(model,ctx):
    return {'fit_rms_atr':model.joint_fit_rms_atr,'train_known_counts':model.joint_known_counts,
        'train_state_known_counts':model.joint_state_known_counts,'train_M':ctx['statistics']['global_TRAIN_M'],
        'fit_rows':ctx['rows'],'nominal_batch_rows':96,'fold_upper_ns':ctx['task']['fit_cutoff_ns'],
        'observation_contracts':ctx['task']['observation_contracts']}


def _joint_batch_truth(ctx,take):
    return {k:v[take]if isinstance(v,np.ndarray)else v for k,v in ctx['target']['state_truth'].items()}


def _joint_components(out,ctx,take):
    import torch
    from gx1.contracts.market_state_ta_integrated_objective_v1 import joint_state_path_loss
    device=out['activity_logits'].device
    return joint_state_path_loss(model_output=out,truth=_joint_batch_truth(ctx,take),
        target_atr=torch.as_tensor(ctx['target']['target_atr'][take].copy(),device=device),
        target_known=torch.as_tensor(ctx['target']['target_mask'][take].copy(),device=device),**ctx['joint_loss_context'])


def _joint_step_sums(packet):
    return {**{k:{name:value.detach().cpu().tolist()for name,value in packet[k].items()}for k in('state_loss_sums','state_known_counts')},
        **{k:packet[k].detach().cpu().tolist()for k in('raw_squared_sums','normalized_squared_sums','continuous_known_counts')},
        'observed_denominator':packet['observed_denominator'],'frozen_TRAIN_M':packet['frozen_TRAIN_M']}


def _joint_gradient_probe(model,optimizer,ctx,counts):
    import torch
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _joint_state_path_masks
    before,outside=_state(model),_outside(model);opt=core.state_sha(optimizer.state_dict());take=np.arange(min(96,ctx['rows']),dtype=np.int64)
    keys=JOINT_OUTPUT_KEYS[:4];materialized=[False]*4
    try:
        model.eval();optimizer.zero_grad(set_to_none=True);out=_forward(model,ctx,take,counts);packet=_joint_components(out,ctx,take);supported=packet['loss']is not None
        direct=tuple(torch.zeros_like(out[k])for k in keys)
        if supported:
            direct=torch.autograd.grad(packet['loss'],tuple(out[k]for k in keys),retain_graph=True);materialized=[True]*4;_count(counts,'direct_loss_autograd_calls')
        truth=_joint_batch_truth(ctx,take);device=out[keys[0]].device
        masks=_joint_state_path_masks(truth,rows=len(take),fold_upper_ns=ctx['task']['fit_cutoff_ns'],observation_contracts=ctx['task']['observation_contracts'],observation_role='TRAIN')
        known=[torch.as_tensor(masks[k],device=device)for k in('A','C','S')]+[torch.as_tensor(ctx['target']['target_mask'][take].copy(),device=device)]
        scale=(ctx['rows']/96)/ctx['statistics']['global_TRAIN_M'];oracle=[]
        for key,label,mask in zip(keys[:3],('activity','side_known','side_up'),known[:3]):
            value=torch.zeros_like(out[key],dtype=torch.float64);z=out[key][mask].detach().to(torch.float64);y=torch.as_tensor(truth[label],device=device)[mask].to(torch.float64)
            value[mask]=(torch.sigmoid(z)-y)*scale;oracle.append(value)
        mask=known[3];value=torch.zeros_like(out[keys[3]],dtype=torch.float64)
        target=torch.as_tensor(ctx['target']['target_atr'][take].copy(),device=device);rms=ctx['joint_loss_context']['fit_rms_atr'].expand_as(value)
        value[mask]=2*(out[keys[3]][mask].detach().to(torch.float64)-target[mask])/rms[mask].square()*scale;oracle.append(value)
        comparisons=[]
        for key,gradient,expected,mask in zip(keys,direct,oracle,known):
            difference=(gradient.to(torch.float64)-expected).abs();bound=8*torch.finfo(torch.float32).eps*expected.abs().clamp_min(torch.finfo(torch.float32).tiny)
            need(bool(torch.isfinite(gradient).all())and bool((gradient[~mask]==0).all()),'JOINT_FINITE_OFFMASK_DIRECT_GRADIENT:'+key)
            need(bool(torch.isfinite(expected).all())and bool((difference<=bound).all()),'JOINT_F64_DIRECT_DERIVATIVE_ORACLE:'+key)
            comparisons.append({'output':key,'maximum_absolute_error':float(difference.max()),'maximum_absolute_roundoff_bound':float(bound.max()),
                'within_F32_roundoff_bound':True,'expected_nonzero_cells':int(torch.count_nonzero(expected))})
        if supported:packet['loss'].backward();_count(counts,'backward_calls')
        witness=old._qualification_gradient_witness(model)
        if supported:need(witness['encoder_data_gradient_L2']>0,'JOINT_POSITIVE_AGGREGATE_ENCODER_CONTACT')
        def weight_norm(layer):
            g=layer.weight.grad
            return torch.zeros(layer.out_features,dtype=torch.float64,device=layer.weight.device)if g is None else g.to(torch.float64).square().sum(dim=1)
        groups={'A':model.readout.state.activity_heads,'C':model.readout.certification,'S':model.readout.state.side_heads,'path_q':model.readout.path}
        norms={k:torch.stack([weight_norm(v[tf])for tf in ctx['task']['timeframes']])for k,v in groups.items()}
        need(all(bool(torch.isfinite(v).all())for v in norms.values()),'JOINT_FINITE_HEAD_WEIGHT_GRADIENTS')
        report={'probe_has_risk':supported,'direct_output_order':list(keys),'direct_gradients_materialized':materialized,
            'nonzero_direct_gradient_counts':{k:(v!=0).sum(dim=0).cpu().tolist()for k,v in zip(keys,direct)},
            'readout_weight_gradient_norm2':{k:v.cpu().tolist()for k,v in norms.items()},'F64_derivative_oracle':comparisons,
            **_joint_step_sums(packet),'parameter_gradient_witness':witness,'all_direct_gradients_finite':True,
            'outside_support_direct_gradients_zero':True,'future_mask_as_model_input':False,
            'zero_residual_or_latent_derivative_not_missing_support':True,'per_root_TF_or_latent_nonzero_required':False}
    finally:
        optimizer.zero_grad(set_to_none=True)
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(_state(model)==before and _outside(model)==outside and core.state_sha(optimizer.state_dict())==opt,'JOINT_PROBE_NONMUTATION')
    _count(counts,'gradient_probe_calls');return report


# Explicit dynamic DATA/INITIAL only. Existing roles keep their original routes.
DYNAMIC_SCOPE={'path':str(execution.EVIDENCE/'M5_DYNAMIC_STATE_TRANSITION_SOURCE_20261208_001_SCOPE.json'),
    'sha256':'f9e502723acc9a8dc6cef41a34f08806ce39c91957576f4201d23a92fb97c44b'}
DYNAMIC_DATA_INPUTS={'scope_authorization','task_contract','target_certificate','fit_statistics','target_arrays',
    'normalization','input_binding','recipe_reference','native_manifest','failed_state_tape','failed_target_arrays',
    'failed_target_certificate','failed_plan','failed_claim','failed_terminal','support_audit'}
DYNAMIC_FAILED_REFS={
    'failed_plan':('M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_001_PLAN.json','e2981cfc8a23ba51e17c62aa2b653f0dd3d47f14ed749bd04db04acc900aad70'),
    'failed_claim':('M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_001/CLAIM.json','301c949e869eace0f6f3827d26d16e0e3042c2b57e8045a95c7b35c42d3d05bf'),
    'failed_terminal':('M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_001/TERMINAL.json','8f8c7df4c4267c68cc56971c082b28e4375119589e1e3cefd580ed2ae246b5bd'),
    'failed_target_certificate':('M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_001/DYNAMIC_TARGET_CERTIFICATE.json','f57869c13577fc26e5646a8a5655784a7736d73eb553ea3477e52c45fe188c15'),
    'failed_state_tape':('M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_001/DYNAMIC_STATE_TAPE.npz','3de54482725ac5654731c6977867198ede9c2d5ebd4f76688881f6e94a2a6185'),
    'failed_target_arrays':('M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_001/DYNAMIC_TARGETS.npz','0feeb65389bd3d02c54cf926dd93fd73780926609cf8fa6507ac183112a39c8f'),
    'support_audit':('M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_001_SUPPORT_AUDIT_002.json','686459d050d2f7d70f9a6f2d967d30d1fac2dd2cb7bb16de53e8ad3ad053b768')}
DYNAMIC_FAILED_REFS={k:{'path':str(execution.EVIDENCE/path),'sha256':digest}for k,(path,digest)in DYNAMIC_FAILED_REFS.items()}
DYNAMIC_INITIAL_INPUTS=INPUTS|{'dynamic_target_arrays','dynamic_target_certificate','dynamic_task_contract',
    'dynamic_fit_statistics','native_manifest'}
DYNAMIC_KEYS=('dynamic_activity_logits','dynamic_quiet_direction_logits','dynamic_active_direction_logits','first_turn_logits')


def dynamic_role_limits(role):
    return execution.dynamic_role_limits(role)


def dynamic_output_names(role):
    return execution.dynamic_output_names(role)


def _dynamic_source(plan):
    _source(plan)
    required={'gx1/contracts/market_state_native_m5_targets_v1.py','gx1/contracts/native_m5_low_adverse_targets_v1.py',
        'gx1/models/native_m5_low_adverse_mean_v1.py','gx1/contracts/market_state_ta_integrated_objective_v1.py',
        'gx1/audit/native_ta_feature_evidence_v1.py'}
    need(required<=set(plan['source_owners']),'DYNAMIC_SOURCE_OWNERS')


def _dynamic_gate(policy,plan,binding,*,admitted):
    role=plan['role'];work=policy['current_work']['direction_low_adverse_work'];node=work['dynamic_state_transition_work']
    gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get(role,{})
    need(all(policy.get(k)is False for k in FLAGS)and role in('data','initial')
        and node['scope_authorization']==DYNAMIC_SCOPE and node['source_preparation_authorized']is True
        and job.get('stage')==plan['stage']and job.get('plan')==binding
        and node.get('source_qualification')==gate.get('source_qualification')==plan['source_qualification'],'DYNAMIC_SOURCE_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')
        and gate.get('execution_authorized')is admitted and gate.get('plan')==binding
        and all(gate.get(k)is False for k in('training_authorized','bounded_optimizer_updates_authorized',
            'scientific_fit_authorized','TEST_authorized','relaunch_authorized'))
        and all(type(gate.get(k))is int and gate[k]==v for k,v in
            {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),'DYNAMIC_ZERO_UPDATE_GATE')
    q=base.read(plan['source_qualification'])
    need(q.get('status')=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q.get('operator')==plan['operator']
        and q.get('source_commit')==plan['source_commit']and q.get('scope_authorization')==DYNAMIC_SCOPE
        and q.get('source_owner_scopes',{}).get(execution.DYNAMIC_SCHEMA)==plan['source_owners'],'DYNAMIC_SOURCE_Q')
    if admitted:
        need(work.get('active_stage')==plan['stage']and work.get('active_plan')==binding
            and work.get('prepared_plan')is None and gate.get('SOURCE_backup_verified')is True,'DYNAMIC_ACTIVE_SOURCE')
        required=[binding,plan['source_qualification'],plan['operator']]
        required += [v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json']
        required += [{'path':str(base.REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]
        previous._physical_backups({'SOURCE':gate['SOURCE_backup']},required)


def _dynamic_payload_guard(plan):
    import re,sys
    inputs={v['path']for v in plan['inputs'].values()if Path(v['path']).suffix in('.npz','.pt')};root=Path(plan['output_root'])
    outputs={str(root/n)for n in plan['output_names']if Path(n).suffix in('.npz','.pt')}
    state={'enabled':False,'denied_attempts':0,'physical_payload_opens':{},
        'active_temporary_payloads':{},'temporary_payload_opens':{},'temporary_payload_cleanup_complete':True}
    def deny(path):
        state['denied_attempts']+=1;raise PermissionError('DYNAMIC_UNBOUND_OR_WRITE_PAYLOAD:'+path)
    def audit(event,args):
        if event!='open'or not args or isinstance(args[0],int):return
        try:path=os.fsdecode(os.fspath(args[0]))
        except TypeError:return
        p=Path(path)
        if p.suffix=='.gx1buf':
            if not state['enabled']or plan.get('model_function')!=DIRECTION_PATH_MODEL_FUNCTION or path not in state['active_temporary_payloads']:deny(path)
            parent=p.parent;st=parent.stat();flags=args[2]if len(args)>2 else 0;mode=args[1]if len(args)>1 else None
            allowed=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0)
            if parent.parent!=Path('/tmp')or parent.resolve()!=parent or not parent.name.startswith('gx1-direction-full-day-')or st.st_uid!=os.getuid()or st.st_mode&0o777!=0o700 or mode is not None or flags not in(allowed,allowed|getattr(os,'O_CLOEXEC',0)):deny(path)
            state['temporary_payload_opens'][path]=state['temporary_payload_opens'].get(path,0)+1
            if state['temporary_payload_opens'][path]!=1:deny(path)
            return
        suffixes=('.npz','.npy','.pt','.parquet','.safetensors');stage=any(ext+'.'in p.name.lower()for ext in suffixes)
        if p.suffix.lower()not in suffixes and not stage:return
        if not state['enabled']:deny(path)
        mode=args[1]if len(args)>1 else None;flags=args[2]if len(args)>2 else 0
        if stage:
            match=re.fullmatch(r'\.(.+)\.staging\.([0-9a-f]{32})',p.name)
            canonical=str(root/match.group(1))if match else None
            allowed=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0)
            if not match or p.parent!=root or path!=str(p)or canonical not in outputs or mode is not None or type(flags)is not int or flags not in(allowed,allowed|getattr(os,'O_CLOEXEC',0)):deny(path)
            path=canonical
        else:
            if path not in inputs|outputs:deny(path)
            writing=(isinstance(mode,str)and any(c in mode for c in'wa+x'))or(isinstance(flags,int)and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
            if writing:deny(path)
        state['physical_payload_opens'][path]=state['physical_payload_opens'].get(path,0)+1
    sys.addaudithook(audit);return state


def _dynamic_metadata(plan,docs):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    training=execution.is_dynamic_training(plan);scope=docs['scope_authorization'];reference=docs['recipe_reference']
    data_scope=docs['data_scope_authorization']if training else scope
    data_scope_ref=plan['inputs']['data_scope_authorization']if training else plan['inputs']['scope_authorization']
    need(data_scope_ref==DYNAMIC_SCOPE and data_scope['source_preparation_authorized']is True
        and data_scope['model_function']==execution.DYNAMIC_MODEL_FUNCTION
        and all(data_scope[k]is False for k in('execution_authorized','training_authorized','heavy_payload_authorized','TEST_authorized')),'DYNAMIC_SOURCE_SCOPE')
    if training:_dynamic_training_scope(plan,scope)
    task,cert,stats=targets.require_joint_model_data(docs['task_contract'],docs['target_certificate'],docs['fit_statistics'])
    need(reference['model_function']==execution.JOINT_MODEL_FUNCTION and reference['role']=='initial'
        and plan['recipe']==reference['recipe']==execution.RECIPE and plan['architecture']==reference['architecture']
        and all(plan['inputs'][k]==reference['inputs'][k]for k in('task_contract','target_certificate','fit_statistics','target_arrays','normalization','input_binding'))
        and plan['metadata']['batch_support']==stats['prefit_batch_support'],'DYNAMIC_EXACT_QUALIFIED_BASE')
    pop=docs['normalization']['fit_population']
    need(task['rows']==execution.TRAIN_ROWS and pop['issue_rows']==task['rows']and pop['cutoff_ns']==task['fit_cutoff_ns']
        and all(pop['selected_'+k+'_sha256']==task[k+'_sha256']for k in('issue_ns','source_rows'))
        and docs['input_binding']['input_normalization_sha256']==docs['normalization']['contract_sha256'],'DYNAMIC_FROZEN_NORMALIZATION')
    if plan['role']=='initial'or training:
        d_task=objective.require_dynamic_transition_task(docs['dynamic_task_contract'])
        objective.require_dynamic_transition_statistics(docs['dynamic_fit_statistics'],dynamic_task_contract=d_task,base_joint_fit_statistics=stats)
        q=docs['data_qualification'];d,terminal=docs['data_result'],docs['data_terminal'];dc=docs['dynamic_target_certificate']
        need(d['complete']is d['data_qualified']is d['model_ready']is True and d['training_performed']is d['test_data_used']is False
            and all(d[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'))
            and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['result']==plan['inputs']['data_result']
            and terminal['plan']==d['plan']and terminal['claim']==d['claim'],'DYNAMIC_OWN_DATA_CHAIN')
        for key in('dynamic_target_arrays','dynamic_target_certificate','dynamic_task_contract','dynamic_fit_statistics','data_qualification'):
            need(d['outputs'][key]==plan['inputs'][key],'DYNAMIC_DATA_OUTPUT:'+key)
        need(q['data_qualified']is q['model_ready']is q['all_issue_axis_and_UNKNOWN_preserved']is True
            and q['input_normalization_refit']is q['future_target_metadata_as_forward_input']is False
            and q['base_statistics_refits']==0 and q['rows']==task['rows']
            and q['prior_fit_status']==d['prior_fit_status']==docs['dynamic_fit_statistics']['prior_fit_status']
            and q['technical_data_readiness_is_not_full_class_learning']is True
            and q['unsupported_prior_reference_is_not_learned']is True
            and q['batch_support']==plan['metadata']['batch_support']
            and d_task['source_refs']=={'native_source':plan['inputs']['native_manifest'],
                'dynamic_target_arrays':plan['inputs']['dynamic_target_arrays'],
                'dynamic_target_certificate':plan['inputs']['dynamic_target_certificate']}
            and dc['array_headers']==d_task['array_headers']==q['dynamic_array_headers']
            and dc['target_arrays']==plan['inputs']['dynamic_target_arrays']
            and dc['target_contract']==d_task['target_contract']and dc['source_manifest']==plan['inputs']['native_manifest']
            and all(dc[k]==d_task[k]for k in('rows','issue_ns_sha256','source_rows_sha256','fit_cutoff_ns')),'DYNAMIC_CERTIFICATE_METADATA')
        for k in('feature_snapshot','feature_archive'):
            need(plan['inputs'][k]==reference['inputs'][k],'DYNAMIC_GENUINE_FEATURE_REFERENCE')
        need(docs['feature_snapshot']['archive']==plan['inputs']['feature_archive']and len(docs['feature_snapshot']['arrays'])==27,'DYNAMIC_27_FEATURE_ARRAYS')
    return task,cert,stats


def _dynamic_raw_lineage(plan,docs):
    # Original 19-Nov native-bar result ABI: it has status/source_unchanged,
    # not a newer completion bool or schema. Bind its actual immutable plan.
    result,source=docs['raw_result'],docs['raw_plan']
    need(result.get('status')=='COMPLETE_NATIVE_M5_BAR_DIRECTION_TARGET_AUDIT'
        and result.get('source_unchanged')is True and result.get('test_data_used')is False
        and result.get('plan')==plan['inputs']['raw_plan']
        and type(source.get('source_spec'))is dict and result.get('source_spec')==source['source_spec']
        and result.get('target_tape')==plan['inputs']['raw_tape']
        and source['source_spec']['manifest']==plan['inputs']['native_manifest']
        and source['source_spec']['cutoff_ns']<=int(np.datetime64('2026-07-01','ns').astype(np.int64)),
        'DYNAMIC_RAW_SOURCE_IDENTITY')



def _dynamic_failed_ancestor(plan,docs,policy):
    """Bind the consumed original, not its historical source to today's source."""
    from gx1.contracts import market_state_native_m5_targets_v1 as target
    failed,claim,terminal=docs['failed_plan'],docs['failed_claim'],docs['failed_terminal']
    dc,audit=docs['failed_target_certificate'],docs['support_audit']
    need(all(plan['inputs'][k]==v for k,v in DYNAMIC_FAILED_REFS.items()),'DYNAMIC_EXACT_FAILED_OBJECTS')
    name=execution.DYNAMIC_FAILED_DATA_NAME;binding=plan['inputs']['failed_plan']
    need(failed['name']==name and failed['stage']==name.lower()and failed['role']=='data'
        and failed['schema_version']==execution.DYNAMIC_SCHEMA and failed['model_function']==execution.DYNAMIC_MODEL_FUNCTION
        and failed['output_root']==str(execution.EVIDENCE/name)
        and claim['plan']==terminal['plan']==binding and claim['role']=='data'
        and terminal['claim']==plan['inputs']['failed_claim']and terminal['status']=='FAILED_CONSUMED'
        and terminal['exit_code']==1 and terminal['test_data_used']is False and terminal['source_unchanged']is None
        and terminal['error_type']=='ValueError'
        and terminal['error']=='NATIVE_FUTURE_STATE_DYNAMIC_SUPPORTED_PRIOR:dynamic_quiet_direction_logits'
        and all(terminal['counts'].get(k)==v for k,v in {'raw_archive_decodes':1,'raw_arrays_decoded':59,
            'state_tape_builds':1,'dynamic_projection_calls':1,'target_archive_writes':2,'target_arrays_readback':45,
            'NN_forwards':0,'optimizer_updates':0,'target_statistics_fits':0,'prior_fits':0,'TEST_rows':0}.items()),
        'DYNAMIC_GENUINE_FAILED_CHAIN')
    need(all(failed['inputs'][k]==plan['inputs'][k]for k in('scope_authorization','task_contract','target_certificate',
        'fit_statistics','target_arrays','normalization','input_binding','recipe_reference','native_manifest')),
        'DYNAMIC_FAILED_BASE_IDENTITY')
    gate=policy[failed['stage']]
    need(gate['status']=='FAILED_CONSUMED_NO_RELAUNCH'and gate['plan']==binding
        and gate['source_qualification']==failed['source_qualification']and gate['SOURCE_backup_verified']is True
        and plan['metadata']['failed_SOURCE_backup']==gate['SOURCE_backup']
        and all(gate[k]is False for k in('execution_authorized','training_authorized','bounded_optimizer_updates_authorized',
            'scientific_fit_authorized','TEST_authorized','relaunch_authorized'))
        and all(type(gate[k])is int and gate[k]==v for k,v in
            {'max_invocations':1,'claimed_invocations':1,'completed_invocations':1,'remaining_invocations':0}.items()),
        'DYNAMIC_FAILED_CONSUMED_GATE')
    q=base.read(failed['source_qualification'])
    need(q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q['source_commit']==failed['source_commit']
        and q['operator']==failed['operator']and q['scope_authorization']==DYNAMIC_SCOPE
        and q['source_owner_scopes'][execution.DYNAMIC_SCHEMA]==failed['source_owners'],'DYNAMIC_FAILED_FROZEN_SOURCE_Q')
    rawdocs={k:base.read(failed['inputs'][k])for k in('raw_plan','raw_result')}
    _dynamic_raw_lineage(failed,rawdocs)
    task=docs['task_contract']
    need(dc['schema_version']==execution.DYNAMIC_SCHEMA+'_target_certificate'
        and dc['target_contract']==target.dynamic_transition_contract()
        and dc['target_arrays']==plan['inputs']['failed_target_arrays']
        and dc['state_tape']['arrays']==plan['inputs']['failed_state_tape']
        and len(dc['array_headers'])==25 and len(dc['state_tape']['array_headers'])==20
        and dc['source_manifest']==plan['inputs']['native_manifest']and dc['raw_tape']==failed['inputs']['raw_tape']
        and all(dc[k]==task[k]for k in('rows','issue_ns_sha256','source_rows_sha256','fit_cutoff_ns'))
        and dc['numeric_TRAIN_use_cutoff_ns']==task['fit_cutoff_ns']
        and dc['physical_parent_cutoff_ns']==rawdocs['raw_plan']['source_spec']['cutoff_ns']
        and dc['new_state_ATR_and_target_projection_after_TRAIN_cutoff']is False
        and dc['M1_used']is dc['future_target_metadata_as_forward_input']is False and dc['TEST_rows']==0,
        'DYNAMIC_FAILED_CERTIFICATE')
    need(audit['status']=='MEASURED_UNSUPPORTED_PRIOR_TRAIN_ONLY'and audit['target_archive']==plan['inputs']['failed_target_arrays']
        and audit['target_certificate']==plan['inputs']['failed_target_certificate']and audit['rows']==task['rows']
        and audit['headers_exact']is audit['archive_unchanged']is True and audit['decoded_arrays']==25
        and all(audit[k]is False for k in('NN_or_optimizer_used','TEST_used','new_priors_fitted'))
        and [v['timeframe']for v in audit['per_timeframe']]==['M5','M15','H1','H4','D1'],
        'DYNAMIC_FAILED_SUPPORT_AUDIT')
    return dc


def inspect_dynamic(path,sha256,*,admitted):
    plan=execution.read_plan(path,sha256);facts=execution.dynamic_launch_facts(path,sha256);binding={'path':str(path),'sha256':sha256}
    guard=_dynamic_payload_guard(plan)
    need(Path.cwd().resolve()==base.REPO and base.git('branch','--show-current')=='work/gx1-current'
        and plan['source_commit']==base.git('rev-parse','HEAD'),'DYNAMIC_CURRENT')
    dirty=set(base.git('diff','--name-only').splitlines())|set(base.git('diff','--cached','--name-only').splitlines())
    need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'DYNAMIC_FROZEN_SOURCE');_dynamic_source(plan)
    need(set(plan['inputs'])==(DYNAMIC_DATA_INPUTS if plan['role']=='data'else DYNAMIC_INITIAL_INPUTS),'DYNAMIC_EXACT_ROLE_INPUTS')
    docs={k:base.read(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'}
    task,cert,stats=_dynamic_metadata(plan,docs)
    if plan['role']=='data':
        _dynamic_failed_ancestor(plan,docs,base.read(base.ref(base.POLICY)))
        required=[plan['inputs'][k]for k in('target_arrays','recipe_reference','failed_state_tape','failed_target_arrays',
            'failed_target_certificate','failed_plan','failed_claim','failed_terminal','support_audit')]
    else:
        from gx1.models import native_m5_low_adverse_mean_v1 as model
        spec=model.dynamic_transition_contract(input_normalization=docs['normalization'],input_binding=docs['input_binding'],
            architecture=plan['architecture'],task_contract=task,target_certificate=cert,fit_statistics=stats,
            dynamic_task_contract=docs['dynamic_task_contract'],dynamic_fit_statistics=docs['dynamic_fit_statistics'])
        need(spec==plan['metadata']['model_contract'],'DYNAMIC_MODEL_METADATA')
        required=[plan['inputs'][k]for k in('feature_archive','target_arrays','dynamic_target_arrays','recipe_reference',
            'data_result','data_terminal','data_qualification')]
    previous._physical_backups(plan['existing_input_physical_backup'],required)
    pref=base.ref(base.POLICY);_dynamic_gate(base.read(pref),plan,binding,admitted=admitted)
    need(guard['physical_payload_opens']=={},'DYNAMIC_METADATA_NO_PAYLOAD');live={}
    if plan['role']=='initial':
        import torch
        from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
        need(not torch.cuda.is_initialized(),'DYNAMIC_METADATA_NO_CUDA')
        live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':plan,'policy':pref,'output_root':facts['output_root'],'preflight':not admitted,
        'live_runtime':live,'payload_guard':guard,'documents':docs}


def _publish_dynamic_npz(root,name,arrays):
    """Existing immutable publication with NaN-safe exact header readback."""
    import io
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes
    headers={k:{'shape':list(v.shape),'dtype':v.dtype.str,'sha256':base.digest(v)}for k,v in arrays.items()}
    need(all(not v.dtype.hasobject for v in arrays.values()),'DYNAMIC_NO_OBJECT_ARRAY')
    stream=io.BytesIO();np.savez_compressed(stream,**arrays);raw=stream.getvalue();stream.close()
    expected=old._strict_npz_bytes(raw,headers);path=root/name;_publish_bytes(path,raw);binding=base.ref(path)
    need(binding['sha256']==expected,'DYNAMIC_ARCHIVE_SHA')
    with np.load(path,allow_pickle=False)as saved:
        need(set(saved.files)==set(headers),'DYNAMIC_ARCHIVE_NAMES')
        for key,h in headers.items():
            value=saved[key]
            need(value.dtype.str==h['dtype']and list(value.shape)==h['shape']and base.digest(value)==h['sha256'],'DYNAMIC_ARCHIVE_BYTES:'+key)
    return {'arrays':binding,'array_headers':headers}


def _dynamic_train_prefix(tape,cutoff):
    import dataclasses
    from types import MappingProxyType
    from gx1.contracts import market_state_native_m5_targets_v1 as target
    stop=int(np.searchsorted(tape.issue_ns,cutoff,side='left'))
    need(stop>0 and cutoff<=tape.cutoff_ns,'DYNAMIC_SOURCE_PREFIX')
    bars={}
    for tf,value in tape.bars_by_timeframe.items():
        count=int(np.searchsorted(value.available_ns,cutoff,side='left'))
        bars[tf]=target.NativeTFBarDirections(**{f.name:getattr(value,f.name)[:count]for f in dataclasses.fields(value)})
    return target.NativeM5Targets(tape.issue_ns[:stop],tape.source_row[:stop],tape.ohlc[:stop],tape.source_gap[:stop],
        MappingProxyType(bars),tape.source_ref,cutoff)


def execute_dynamic_data(plan,docs,root,counts):
    """DATA002: qualify the byte-fixed DATA001 targets without rebuilding them."""
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.audit import native_m5_full_direction_study_v1 as old
    task,cert,stats=_dynamic_metadata(plan,docs);dc=docs['failed_target_certificate']
    flat=old.decode_npz(plan['inputs']['target_arrays'],cert['array_headers'])
    _count(counts,'target_archive_decodes');_count(counts,'target_arrays_decoded',19);_count(counts,'NPZ_file_SHA_checks')
    arrays=old.decode_npz(plan['inputs']['failed_target_arrays'],dc['array_headers'])
    _count(counts,'failed_target_archive_decodes');_count(counts,'failed_target_arrays_decoded',25);_count(counts,'NPZ_file_SHA_checks')
    issue,source_rows=flat['issue_ns'],flat['source_rows']
    need(base.digest(issue)==task['issue_ns_sha256']and base.digest(source_rows)==task['source_rows_sha256']
        and len(issue)==task['rows']and np.all(issue<task['fit_cutoff_ns'])
        and np.array_equal(arrays['issue_ns'],issue)and np.array_equal(arrays['source_rows'],source_rows),
        'DYNAMIC_REUSED_ALL_BASE_ISSUES')
    dt=objective.dynamic_transition_task_contract(base_task_contract=task,base_target_certificate=cert,base_fit_statistics=stats,
        source_refs={'native_source':plan['inputs']['native_manifest'],'dynamic_target_arrays':plan['inputs']['failed_target_arrays'],
            'dynamic_target_certificate':plan['inputs']['failed_target_certificate']},array_headers=dc['array_headers'],lower_ns=task['lower_ns'])
    ds=objective.dynamic_transition_fit_statistics(dynamic_truth=arrays,dynamic_task_contract=dt,base_joint_fit_statistics=stats)
    _count(counts,'target_statistics_fits');_count(counts,'prior_fits')
    for key,cohort in zip(DYNAMIC_KEYS,('activity','quiet_direction','active_direction','first_turn')):
        expected=[[v['prior_support'][cohort]['negative'],v['prior_support'][cohort]['positive']]for v in docs['support_audit']['per_timeframe']]
        need(ds['prior_class_counts'][key]==expected,'DYNAMIC_REUSE_SUPPORT_COUNTS:'+key)
    outputs={'dynamic_state_tape':plan['inputs']['failed_state_tape'],'dynamic_target_arrays':plan['inputs']['failed_target_arrays'],
        'dynamic_target_certificate':plan['inputs']['failed_target_certificate'],
        'dynamic_task_contract':base.publish_json(root,'DYNAMIC_TASK_CONTRACT.json',dt),
        'dynamic_fit_statistics':base.publish_json(root,'DYNAMIC_FIT_STATISTICS.json',ds)}
    provenance={k:plan['inputs'][k]for k in DYNAMIC_FAILED_REFS}
    support={'prior_fit_status':ds['prior_fit_status'],
        'technical_data_readiness_is_not_full_class_learning':True,
        'unsupported_prior_reference_is_not_learned':True}
    q={'schema_version':execution.DYNAMIC_SCHEMA+'_data_qualification','data_qualified':True,'model_ready':True,
        'rows':task['rows'],'batch_support':plan['metadata']['batch_support'],'dynamic_array_headers':dc['array_headers'],
        'dynamic_outputs':outputs.copy(),'source_manifest':plan['inputs']['native_manifest'],
        'base_task_contract':plan['inputs']['task_contract'],'base_target_certificate':plan['inputs']['target_certificate'],
        'base_fit_statistics':plan['inputs']['fit_statistics'],'input_normalization':plan['inputs']['normalization'],
        'input_binding':plan['inputs']['input_binding'],'base_statistics_refits':0,'target_statistics_fits':1,'prior_fits':1,
        'input_normalization_refit':False,'all_issue_axis_and_UNKNOWN_preserved':True,'future_target_metadata_as_forward_input':False,
        'raw_bar_geometry_and_path_facts_unchanged':True,'first_turn_known_counts':ds['first_turn_known_counts'],
        'state_union_known_counts':ds['state_union_known_counts'],'TRAIN_source_cutoff_ns':task['fit_cutoff_ns'],
        'physical_parent_cutoff_ns':dc['physical_parent_cutoff_ns'],'numeric_TRAIN_use_cutoff_ns':dc['numeric_TRAIN_use_cutoff_ns'],
        'new_raw_decode_FSM_projection_or_NPZ_publication':False,'reused_failed_producer':provenance,
        'failed_producer_source_unchanged':docs['failed_terminal']['source_unchanged'],**support,'M1_used':False,'TEST_rows':0}
    outputs['data_qualification']=base.publish_json(root,'DATA_QUALIFICATION.json',q)
    need(base.read(outputs['dynamic_task_contract'])==dt and base.read(outputs['dynamic_fit_statistics'])==ds,
        'DYNAMIC_METADATA_DISK_READBACK')
    return {'outputs':outputs,'data_qualified':True,'model_ready':True,'base_statistics_refits':0,
        'training_performed':False,'old_weights_loaded':False,'raw_array_inventory':dc['raw_array_inventory'],
        'raw_arrays_decoded':0,'reused_failed_producer':provenance,
        'failed_producer_source_unchanged':docs['failed_terminal']['source_unchanged'],**support}


def _dynamic_context(plan,docs,counts):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.audit import native_m5_full_direction_study_v1 as old
    ctx=_joint_context(plan,docs,counts);dt=docs['dynamic_task_contract'];ds=docs['dynamic_fit_statistics']
    dynamic=old.decode_npz(plan['inputs']['dynamic_target_arrays'],dt['array_headers'])
    _count(counts,'dynamic_target_archive_decodes');_count(counts,'dynamic_target_arrays_decoded',25)
    labels=objective._dynamic_full_truth(dynamic,dt)
    ak,a,dk,up,tk,turn=labels
    masks=(ak,ak&~a&dk,ak&a&dk,tk)
    for key,mask,label in zip(DYNAMIC_KEYS,masks,(a,up,up,turn)):
        actual=[[int((mask[:,j]&~label[:,j]).sum()),int((mask[:,j]&label[:,j]).sum())]for j in range(5)]
        need(actual==ds['prior_class_counts'][key],'DYNAMIC_ACTUAL_TRAIN_PRIOR_COHORT:'+key)
    need(np.array_equal(dynamic['issue_ns'],ctx['target']['issue_ns'])and np.array_equal(dynamic['source_rows'],ctx['target']['source_rows']), 'DYNAMIC_ACTUAL_BASE_AXIS')
    for array in dynamic.values():array.flags.writeable=False
    return {**ctx,'dynamic':True,'dynamic_truth':dynamic,'dynamic_task':dt,'dynamic_statistics':ds}


def _dynamic_forward_output(out,n,device):
    import torch
    need(type(out)is dict and set(out)==set(JOINT_OUTPUT_KEYS)|set(DYNAMIC_KEYS),'DYNAMIC_FORWARD_KEYS')
    _joint_forward_output({k:out[k]for k in JOINT_OUTPUT_KEYS},n,device)
    need(all(isinstance(out[k],torch.Tensor)and out[k].dtype==torch.float32 and out[k].shape==(n,5)
        and out[k].device==device and bool(torch.isfinite(out[k]).all())for k in DYNAMIC_KEYS),'DYNAMIC_RAW_LOGITS')
    return out


def _dynamic_readout(model,ctx,counts,root):
    import torch
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.audit import native_m5_full_direction_study_v1 as old
    n=ctx['rows'];target=ctx['target'];before,outside=_state(model),_outside(model)
    prediction={'issue_ns':target['issue_ns'],'source_rows':target['source_rows'],
        **{k:np.empty((n,5),np.float32)for k in JOINT_OUTPUT_KEYS[:3]+DYNAMIC_KEYS},
        'joint_path_mean_atr':np.empty((n,5,7),np.float32),'joint_path_prediction_valid':np.empty((n,5,7),bool)}
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,96):
                take=np.arange(left,min(left+96,n),dtype=np.int64);out=_forward(model,ctx,take,counts)
                need(all(torch.equal(out[k],model.joint_state_factory_logits[j][None].expand_as(out[k]))for j,k in enumerate(JOINT_OUTPUT_KEYS[:3]))
                    and torch.equal(out['joint_path_mean_atr'],model.joint_factory_mean_atr[None].expand_as(out['joint_path_mean_atr'])),'DYNAMIC_BASE_FACTORY_F32')
                need(all(torch.equal(out[k],model.dynamic_factory_logits[j][None].expand_as(out[k]))for j,k in enumerate(DYNAMIC_KEYS)), 'DYNAMIC_NEW_FACTORY_F32')
                for key in JOINT_OUTPUT_KEYS+DYNAMIC_KEYS:prediction[key][take]=out[key].cpu().numpy()
    finally:
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(_state(model)==before and _outside(model)==outside,'DYNAMIC_READOUT_NONMUTATION')
    base_scores=joint_initial_scores({k:prediction[k]for k in JOINT_OUTPUT_KEYS},target,ctx['statistics'],ctx['task'])
    ds=ctx['dynamic_statistics'];factory={k:prediction[k]for k in DYNAMIC_KEYS};reference={}
    for key in DYNAMIC_KEYS:
        p=np.asarray(ds['prior_probability_float64'][key],np.float64)
        reference[key]=np.broadcast_to(np.log(p)-np.log1p(-p),(n,5))
    scores=evidence.dynamic_transition_score_sums(model_output=factory,truth=ctx['dynamic_truth'],
        reference_outputs={'own_INITIAL_F32':factory,'frozen_TRAIN_F64':reference},fold_upper_ns=ctx['task']['fit_cutoff_ns'],
        target_contract=ctx['dynamic_task']['target_contract'],train_support_status=ds['prior_fit_status'])
    _count(counts,'score_calls',3)
    saved=old._publish_qualification_npz(root,'INITIAL_PREDICTIONS.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):_count(counts,key)
    need(_state(model)==before and _outside(model)==outside,'DYNAMIC_SCORE_BOOKENDS')
    return {'prediction':saved,'base_joint50_metrics':base_scores,'dynamic_metrics':scores,
        'state_RNG_modes_preserved':True,'all_raw_published_arrays_finite':True,
        'actual_device_70_outputs_match_factory_exactly':True,'factory_output_equality_required':True}


def execute_dynamic_initial(plan,binding,root,docs,counts):
    import torch
    from gx1.models.native_m5_low_adverse_mean_v1 import build_dynamic_transition_model
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    ctx=_dynamic_context(plan,docs,counts);runtime=core.future_cuda_seed_and_runtime(plan)
    model=build_dynamic_transition_model(input_normalization=ctx['normalization'],input_binding=ctx['input_binding'],
        architecture=plan['architecture'],task_contract=docs['task_contract'],target_certificate=docs['target_certificate'],
        fit_statistics=docs['fit_statistics'],dynamic_task_contract=docs['dynamic_task_contract'],
        dynamic_fit_statistics=docs['dynamic_fit_statistics'],device=torch.device('cuda:0'))
    _count(counts,'model_constructions');need(model.research_objective==plan['metadata']['model_contract'],'DYNAMIC_FRESH_FACTORY_CONTRACT')
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':model.research_objective,
        'factory_state':_state(model),'outside':_outside(model),'optimizer_parameter_names':[k for k,_ in model.trainable_named_parameters()]}
    readout=_dynamic_readout(model,ctx,counts,root)
    capsule={'schema_version':execution.DYNAMIC_SCHEMA+'_factory_checkpoint','plan':binding,'model_function':execution.DYNAMIC_MODEL_FUNCTION,
        'model_contract':model.research_objective,'model_state':model.state_dict(),'rng_state':core.training_rng(),
        'named_modes':factory['factory_state']['modes'],'optimizer_parameter_names':factory['optimizer_parameter_names'],
        'optimizer_state':None,'scheduler_state':None,'optimizer_updates':0,'authority':factory['authority']}
    saved=core.publish_checkpoint(root/'INITIAL.pt',capsule);checked=torch.load(saved['path'],map_location='cpu',weights_only=True)
    need(core.state_sha(checked)==core.state_sha(capsule),'DYNAMIC_INITIAL_DISK_TREE');model.load_state_dict(checked['model_state'],strict=True)
    need(_state(model)==factory['factory_state']and _outside(model)==factory['outside'],'DYNAMIC_INITIAL_FACTORY_BOOKENDS')
    for key in('checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips','model_restores'):_count(counts,key)
    return {'factory':factory,'initial_checkpoint':saved,'readout':readout,'old_weights_loaded':False,'training_performed':False,'runtime':runtime}


def run_dynamic(path,sha256,*,preflight=False):
    need(type(_FIREWALL)is dict and _FIREWALL.get('denied_attempts')==0,'DYNAMIC_NAMED_FIREWALL')
    bound=inspect_dynamic(path,sha256,admitted=not preflight);plan=bound['plan_value'];root=Path(bound['output_root'])
    proof=execution.require_dynamic_execution(path,sha256,plan['role'],bound_metadata=bound)
    if preflight:return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL','plan':bound['plan'],'execution':proof}
    root.mkdir();claim=base.publish_json(root,'CLAIM.json',{'plan':bound['plan'],'policy':bound['policy'],
        'role':plan['role'],'pid':os.getpid(),'observed_utc':datetime.now(timezone.utc).isoformat(),'execution':proof})
    counts=dict.fromkeys(plan['limits'],0);guard=bound['payload_guard'];guard['enabled']=True
    def timeout(_s,_f):raise TimeoutError('DYNAMIC_DATA_INITIAL_DEADLINE_CONSUMED_NO_RELAUNCH')
    alarm=signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);started=time.monotonic()
    try:
        if plan['role']=='data':
            import torch
            from unittest.mock import patch
            def forbidden(*_a,**_k):raise RuntimeError('DYNAMIC_DATA_NUMERICAL_WORK_FORBIDDEN')
            need(not torch.cuda.is_initialized(),'DYNAMIC_DATA_NO_CUDA')
            with patch.object(torch.nn.Module,'__init__',forbidden),patch.object(torch.optim.Optimizer,'__init__',forbidden),patch.object(torch.cuda,'_lazy_init',forbidden):
                report=execute_dynamic_data(plan,bound['documents'],root,counts)
            need(not torch.cuda.is_initialized(),'DYNAMIC_DATA_CUDA_BOOKEND')
        else:report=execute_dynamic_initial(plan,bound['plan'],root,bound['documents'],counts)
        need(base.ref(base.POLICY)==bound['policy'],'DYNAMIC_POLICY_BOOKEND');_dynamic_source(plan)
        need(base.ref(path)==bound['plan']and base.ref(plan['source_qualification']['path'])==plan['source_qualification'],'DYNAMIC_PLAN_Q_BOOKEND')
        for key,ref in plan['inputs'].items():
            need(base.ref(ref['path'])==ref,'DYNAMIC_INPUT_BOOKEND:'+key)
            if plan['role']=='data'and Path(ref['path']).suffix=='.npz':_count(counts,'NPZ_file_SHA_checks')
        need(counts==plan['limits'],'DYNAMIC_EXACT_COUNTS')
        need(guard['physical_payload_opens']==plan['physical_io']['per_path_open_counts']
            and guard['denied_attempts']==_FIREWALL['denied_attempts']==0,'DYNAMIC_EXACT_PHYSICAL_IO')
        need({p.name for p in root.iterdir()}==set(plan['output_names'])-{'RESULT.json','TERMINAL.json'},'DYNAMIC_OUTPUT_INVENTORY')
        result=base.publish_json(root,'RESULT.json',{'schema_version':execution.DYNAMIC_SCHEMA+'_result','complete':True,
            'role':plan['role'],'plan':bound['plan'],'claim':claim,**report,'counts':counts,'elapsed_seconds':time.monotonic()-started,
            'execution':proof,'payload_guard':guard,'direction_io_firewall':_FIREWALL,'source_unchanged':True,
            'policy_unchanged':True,'all_input_bookends':True,'plan_unchanged':True,'source_qualification_unchanged':True,
            'scope_authorization':DYNAMIC_SCOPE,'test_data_used':False,'SCORE_rows':0,'generalization_proven':False,'economic_edge_proven':False})
        terminal={'status':'COMPLETE','exit_code':0,'plan':bound['plan'],'claim':claim,'result':result,'source_unchanged':True,'test_data_used':False}
        base.publish_json(root,'TERMINAL.json',terminal);return terminal
    except BaseException as exc:
        base.publish_json(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':bound['plan'],'claim':claim,
            'counts':counts,'error_type':type(exc).__name__,'error':str(exc),'source_unchanged':None,'test_data_used':False});raise
    finally:guard['enabled']=False;signal.alarm(0);signal.signal(signal.SIGALRM,alarm)


_before_dynamic_inspect=inspect
_before_dynamic_run=run

def inspect(path,sha256,*,admitted):
    if Path(path).name in{v+'_PLAN.json'for v in execution.DYNAMIC_TRAINING_NAMES.values()}:return _inspect_dynamic_training(path,sha256,admitted=admitted)
    if Path(path).name in{v+'_PLAN.json'for v in execution.DYNAMIC_NAMES.values()}:return inspect_dynamic(path,sha256,admitted=admitted)
    return _before_dynamic_inspect(path,sha256,admitted=admitted)


def run(path,sha256,*,preflight=False):
    if Path(path).name in{v+'_PLAN.json'for v in execution.DYNAMIC_TRAINING_NAMES.values()}:return _run_training(path,sha256,preflight=preflight)
    if Path(path).name in{v+'_PLAN.json'for v in execution.DYNAMIC_NAMES.values()}:return run_dynamic(path,sha256,preflight=preflight)
    return _before_dynamic_run(path,sha256,preflight=preflight)


# Explicit dynamic70 optimizer dispatch. Numerical model/objective owners unchanged.
def _dynamic_training_scope(plan,scope):
    need(plan['inputs']['scope_authorization']==execution.DYNAMIC_TRAINING_SCOPE
        and scope['schema']==execution.DYNAMIC_TRAINING_SCHEMA and scope['model_function']==execution.DYNAMIC_MODEL_FUNCTION
        and scope['roles']==['warm','cold','scientific']and scope['names']==execution.DYNAMIC_TRAINING_NAMES
        and scope['data_scope_authorization']==DYNAMIC_SCOPE and scope['source_preparation_authorized']is True
        and all(scope[k]is False for k in('execution_authorized','genuine_payload_reads_authorized','genuine_native_model_or_optimizer_work_authorized',
            'training_authorized','TEST_authorized'))and scope['recipe']==plan['recipe']and scope['architecture']==plan['architecture']
        and all(type(v)is str and plan['source_owners'].get(k)==v for k,v in scope['immutable_math_owners'].items()),
        'DYNAMIC_TRAINING_EXPLICIT_SOURCE_SCOPE')
    need({'gx1/audit/native_future_state_training_v1.py','gx1/audit/qualify_native_m5_full_gc_direction_v1.py'}<=set(plan['source_owners']),
        'DYNAMIC_TRAINING_FULL10_OWNERS')


def _dynamic_training_schedule(plan):
    support=plan['metadata']['batch_support'];b=support['batches'];technical=plan['role']in('warm','cold')
    order=[0,b-1]if technical else list(range(b))
    need(execution.is_dynamic_training(plan)and plan['recipe']==execution.RECIPE,'DYNAMIC_TRAINING_FIXED_RECIPE')
    return {'batch_rows':96,'batches_per_pass':b,'tail_rows':support['tail_rows'],'logical_batches':len(order),
        'update_flags':[support['any_known_by_batch'][i]for i in order],'passes':1,
        'qualification_batch_order':order if technical else[],
        'scope':'first_and_last_whole_issue_batches_NOT_scientific_prefix'if technical else'one_complete_chronological_full_TRAIN_pass'}


def _dynamic_training_gate(policy,plan,binding,*,admitted):
    role=plan['role'];need(execution.is_dynamic_training(plan)
        and all(policy.get(k)is(admitted if k in('training_enabled','native_training_enabled')else False)for k in FLAGS),
        'DYNAMIC_TRAINING_ROLE_GLOBAL_FLAGS')
    work=policy['current_work']['direction_low_adverse_work'];node=work['dynamic_state_transition_work']['training_campaign']
    gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get(role,{})
    need(node['scope_authorization']==execution.DYNAMIC_TRAINING_SCOPE and node['source_preparation_authorized']is True
        and job.get('stage')==plan['stage']and job.get('plan')==binding
        and node.get('source_qualification')==gate.get('source_qualification')==plan['source_qualification'],'DYNAMIC_TRAINING_SCOPE_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')and gate.get('plan')==binding
        and gate.get('execution_authorized')is admitted and gate.get('training_authorized')is admitted
        and gate.get('bounded_optimizer_updates_authorized')is(admitted and role in('warm','cold'))
        and gate.get('scientific_fit_authorized')is(admitted and role=='scientific')
        and all(gate.get(k)is False for k in('TEST_authorized','relaunch_authorized'))
        and all(type(gate.get(k))is int and gate[k]==v for k,v in
            {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),
        'DYNAMIC_TRAINING_ONE_USE_GATE')
    q=base.read(plan['source_qualification'])
    need(q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q['scope_authorization']==execution.DYNAMIC_TRAINING_SCOPE
        and q['source_commit']==plan['source_commit']and q['operator']==plan['operator']
        and q['source_owner_scopes'][execution.DYNAMIC_TRAINING_SCHEMA]==plan['source_owners'],'DYNAMIC_TRAINING_SOURCE_Q')
    if admitted:
        need(work.get('active_stage')==plan['stage']and work.get('active_plan')==binding and work.get('prepared_plan')is None
            and gate.get('SOURCE_backup_verified')is True,'DYNAMIC_TRAINING_ACTIVE_SOURCE')
        required=[binding,plan['source_qualification'],plan['operator']]
        required += [v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json']
        required += [{'path':str(base.REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]
        required += _dynamic_receipt_refs(plan,base.read)
        previous._physical_backups({'SOURCE':gate['SOURCE_backup']},required)


def _dynamic_receipt_refs(plan,read):
    refs=[]
    for role in('warm','cold'):
        if role+'_result'not in plan['inputs']:continue
        result=read(plan['inputs'][role+'_result'])
        for slot in result['checkpoints'].values():refs.append(slot['receipt'])
    return refs


def _dynamic_warm_receipts(plan,docs):
    slots=docs['warm_result']['checkpoints'];receipts=[]
    for name in('CURSOR001','REFERENCE_CURSOR002'):
        slot=slots[name];actual=base.read(slot['receipt'])
        need(actual==slot['receipt_document']and actual['checkpoint']==slot['checkpoint'],'DYNAMIC_ACTUAL_WARM_RECEIPT')
        receipts.append(actual)
    return tuple(receipts)


def _dynamic_complete_training_parent(plan,docs,role,spec):
    prior,result,terminal=(docs[role+'_'+k]for k in('plan','result','terminal'));binding=plan['inputs'][role+'_plan']
    need(execution.is_dynamic_training(prior)and prior['name']==execution.DYNAMIC_TRAINING_NAMES[role]
        and prior['role']==result['role']==role and prior['metadata']['model_contract']==spec
        and prior['recipe']==plan['recipe']and prior['architecture']==plan['architecture']and prior['source_owners']==plan['source_owners']
        and all(prior['inputs'][k]==plan['inputs'][k]for k in execution.DYNAMIC_TRAINING_CORE_INPUTS)
        and result['schema_version']==execution.DYNAMIC_TRAINING_SCHEMA+'_result'and result['complete']is True
        and result['factory']==docs['initial_result']['factory']and result['old_weights_loaded']is result['test_data_used']is False
        and result['training_performed']is True
        and all(result[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'))
        and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['source_unchanged']is True
        and terminal['test_data_used']is False and terminal['plan']==result['plan']==binding
        and terminal['claim']==result['claim']and terminal['result']==plan['inputs'][role+'_result']
        and result['counts']==prior['limits']==execution.dynamic_training_limits(role,plan['metadata']['batch_support'])
        and result['payload_guard']['denied_attempts']==result['direction_io_firewall']['denied_attempts']==0,
        'DYNAMIC_COMPLETE_OWN_TRAINING_PARENT:'+role)
    need(result['trajectory']==_dynamic_training_trajectory(prior,result['factory']['optimizer_parameter_names']),
        'DYNAMIC_PARENT_TRAJECTORY:'+role)
    return result


def _dynamic_training_prerequisites(plan,docs,spec):
    scope=docs['scope_authorization'];initial=docs['initial_result'];terminal=docs['initial_terminal'];ip=docs['initial_plan']
    same=DYNAMIC_INITIAL_INPUTS-{'scope_authorization'}
    need(scope['model_contract_sha256']==spec['contract_sha256']and scope['own_INITIAL']=={
        'name':execution.DYNAMIC_NAMES['initial'],'role':'initial','actual_references_required_at_plan_admission':True}
        and ip['schema_version']==execution.DYNAMIC_SCHEMA and ip['name']==execution.DYNAMIC_NAMES['initial']and ip['role']=='initial'
        and ip['model_function']==execution.DYNAMIC_MODEL_FUNCTION and ip['inputs']['scope_authorization']==DYNAMIC_SCOPE
        and ip['recipe']==plan['recipe']and ip['architecture']==plan['architecture']and ip['metadata']['model_contract']==spec
        and all(ip['inputs'][k]==plan['inputs'][k]for k in same),'DYNAMIC_OWN70_INITIAL_PLAN')
    need(initial['complete']is True and initial['role']=='initial'and initial['plan']==plan['inputs']['initial_plan']
        and initial['training_performed']is initial['old_weights_loaded']is initial['test_data_used']is False
        and all(initial[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'))
        and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['source_unchanged']is True
        and terminal['test_data_used']is False and terminal['plan']==initial['plan']and terminal['claim']==initial['claim']
        and terminal['result']==plan['inputs']['initial_result']and initial['factory']['initial_only']is True
        and initial['factory']['authority']=='INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'and initial['factory']['model_contract']==spec
        and initial['readout']['actual_device_70_outputs_match_factory_exactly']is initial['readout']['factory_output_equality_required']is True
        and initial['readout']['state_RNG_modes_preserved']is initial['readout']['all_raw_published_arrays_finite']is True
        and initial['counts']==ip['limits']and initial['counts']['NN_forwards']==3694
        and initial['counts']['forward_rows']==execution.TRAIN_ROWS and initial['counts']['optimizer_updates']==0,
        'DYNAMIC_QUALIFIED70_INITIAL_NO_WEIGHTS')
    saved=initial['readout']['prediction'];need(saved['arrays']==plan['inputs']['initial_prediction']
        and set(saved['array_headers'])=={'issue_ns','source_rows',*JOINT_OUTPUT_KEYS,*DYNAMIC_KEYS}
        and saved['array_headers']['issue_ns']['sha256']==docs['task_contract']['issue_ns_sha256']
        and saved['array_headers']['source_rows']['sha256']==docs['task_contract']['source_rows_sha256'],
        'DYNAMIC_AUTHENTIC_INITIAL_PREDICTION_HEADERS')
    need(plan['inputs']['data_result']==scope['data']['result']and plan['inputs']['data_terminal']==scope['data']['terminal'],
        'DYNAMIC_TRAINING_QUALIFIED_DATA_REFS')
    required=[plan['inputs'][k]for k in('initial_plan','initial_result','initial_terminal','initial_prediction')]
    proofkeys={'trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores'}
    if plan['role']in('cold','scientific'):
        warm=_dynamic_complete_training_parent(plan,docs,'warm',spec);cr,rr=_dynamic_warm_receipts(plan,docs)
        need(set(warm['checkpoints'])=={'CURSOR001','REFERENCE_CURSOR002'}and cr['cursor']==1 and rr['cursor']==2
            and cr['plan']==rr['plan']==plan['inputs']['warm_plan']
            and cr['outside']==rr['outside']==initial['factory']['outside'],'DYNAMIC_OWN_WARM_FULL10_ORIGIN')
        for receipt in(cr,rr):
            need(receipt['cursor_semantics']=='selected_qualification_batch_count_not_scientific_TRAIN_prefix'
                and receipt['selected_canonical_batches']==[0,3693]and set(receipt['proof'])==proofkeys,
                'DYNAMIC_OWN_WARM_FULL10_PROOF')
        required += [plan['inputs'][k]for k in('warm_plan','warm_result','warm_terminal')]
        if plan['role']=='cold':
            need(plan['inputs']['warm_checkpoint']==cr['checkpoint'],'DYNAMIC_COLD_EXACT_WARM_CHECKPOINT')
            required.append(plan['inputs']['warm_checkpoint'])
        else:
            cold=_dynamic_complete_training_parent(plan,docs,'cold',spec);cp=docs['cold_plan']
            need(cp['inputs']['warm_checkpoint']==cr['checkpoint']
                and all(cp['inputs'][k]==plan['inputs'][k]for k in('warm_plan','warm_result','warm_terminal'))
                and warm['trajectory']==cold['trajectory']and set(cold['checkpoints'])=={'REPLAYED_CURSOR002'},
                'DYNAMIC_SCI_OWN_WARM_COLD_LINEAGE')
            slot=cold['checkpoints']['REPLAYED_CURSOR002'];actual=base.read(slot['receipt'])
            need(actual==slot['receipt_document']and actual['checkpoint']==slot['checkpoint']and actual['plan']==plan['inputs']['warm_plan']
                and actual['cursor']==2 and actual['proof']==rr['proof']and actual['outside']==rr['outside']
                and cold['restored_full10_proof']==cr['proof']and actual['parent_process']!=cr['parent_process']
                and cold['cold_parity']=={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True},
                'DYNAMIC_SCI_FRESH_PROCESS_FULL10_PARITY')
            gradient=warm['gradient_contact']
            need(gradient['probe_has_risk']is gradient['all_direct_gradients_finite']is gradient['outside_support_direct_gradients_zero']is True
                and gradient['parameter_gradient_witness']['encoder_data_gradient_L2']>0
                and gradient['frozen_TRAIN_M']==docs['dynamic_fit_statistics']['global_TRAIN_M']
                and gradient['diagnostic_cohort_not_training_visit_order']is True
                and set(DYNAMIC_KEYS)<=set(gradient['readout_weight_gradient_norm2']),
                'DYNAMIC_SCI_GENUINE_DIAGNOSTIC_GRADIENT_CONTACT')
            required += [plan['inputs'][k]for k in('cold_plan','cold_result','cold_terminal')]
        required += _dynamic_receipt_refs(plan,base.read)
    return required


def _inspect_dynamic_training(path,sha256,*,admitted):
    from gx1.models import native_m5_low_adverse_mean_v1 as model
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    plan=execution.read_plan(path,sha256);facts=execution.dynamic_training_launch_facts(path,sha256);binding={'path':str(path),'sha256':sha256}
    guard=_dynamic_payload_guard(plan)
    need(Path.cwd().resolve()==base.REPO and base.git('branch','--show-current')=='work/gx1-current'
        and plan['source_commit']==base.git('rev-parse','HEAD'),'DYNAMIC_TRAINING_CURRENT')
    dirty=set(base.git('diff','--name-only').splitlines())|set(base.git('diff','--cached','--name-only').splitlines())
    need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'DYNAMIC_TRAINING_FROZEN_SOURCE');_dynamic_source(plan)
    docs={k:base.read(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'}
    task,cert,stats=_dynamic_metadata(plan,docs)
    spec=model.dynamic_transition_contract(input_normalization=docs['normalization'],input_binding=docs['input_binding'],
        architecture=plan['architecture'],task_contract=task,target_certificate=cert,fit_statistics=stats,
        dynamic_task_contract=docs['dynamic_task_contract'],dynamic_fit_statistics=docs['dynamic_fit_statistics'])
    need(spec==plan['metadata']['model_contract'],'DYNAMIC_TRAINING_MODEL_METADATA')
    required=[plan['inputs'][k]for k in('feature_archive','target_arrays','dynamic_target_arrays','recipe_reference',
        'data_result','data_terminal','data_qualification')]+_dynamic_training_prerequisites(plan,docs,spec)
    previous._physical_backups(plan['existing_input_physical_backup'],required)
    pref=base.ref(base.POLICY);_dynamic_training_gate(base.read(pref),plan,binding,admitted=admitted)
    import torch
    need(not torch.cuda.is_initialized()and guard['physical_payload_opens']=={},'DYNAMIC_TRAINING_METADATA_NO_CUDA_OR_PAYLOAD')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':plan,'policy':pref,'output_root':facts['output_root'],'preflight':not admitted,
        'live_runtime':live,'payload_guard':guard,'documents':docs}


def _dynamic_training_context(plan,docs,counts):
    from gx1.audit import native_m5_full_direction_study_v1 as old
    ctx=_dynamic_context(plan,docs,counts);saved=docs['initial_result']['readout']['prediction']
    initial=old.decode_npz(plan['inputs']['initial_prediction'],saved['array_headers'])
    _count(counts,'initial_prediction_archive_decodes');_count(counts,'initial_prediction_arrays_decoded',11)
    need(set(initial)=={'issue_ns','source_rows',*JOINT_OUTPUT_KEYS,*DYNAMIC_KEYS}
        and np.array_equal(initial['issue_ns'],ctx['target']['issue_ns'])and np.array_equal(initial['source_rows'],ctx['target']['source_rows']),
        'DYNAMIC_INITIAL_REFERENCE_ACTUAL_ALL_ISSUE_AXIS')
    for value in initial.values():value.flags.writeable=False
    return {**ctx,'initial_reference':initial}


def _dynamic_loss_context(model,ctx):
    return {**_joint_loss_context(model,ctx),'train_M':ctx['dynamic_statistics']['global_TRAIN_M'],
        'dynamic_task_contract':ctx['dynamic_task'],'dynamic_fit_statistics':ctx['dynamic_statistics']}


def _dynamic_batch_truth(ctx,take):
    return {k:v[take]for k,v in ctx['dynamic_truth'].items()}


def _dynamic_components(out,ctx,take):
    import torch
    from gx1.contracts.market_state_ta_integrated_objective_v1 import dynamic_state_transition_loss
    device=out['activity_logits'].device
    return dynamic_state_transition_loss(model_output=out,truth=_joint_batch_truth(ctx,take),
        target_atr=torch.as_tensor(ctx['target']['target_atr'][take].copy(),device=device),
        target_known=torch.as_tensor(ctx['target']['target_mask'][take].copy(),device=device),
        dynamic_truth=_dynamic_batch_truth(ctx,take),**ctx['dynamic_loss_context'])


def _dynamic_step_sums(packet):
    dynamic=packet['dynamic']
    return {'base_joint50':_joint_step_sums(packet['base_joint']),
        'dynamic':{k:dynamic[k].detach().cpu().tolist()for k in('state_loss_sums','first_turn_loss_sums',
            'state_known_counts','first_turn_known_counts','state_both_known_counts','activity_only_counts','direction_only_counts')},
        'observed_denominator':packet['observed_denominator'],'frozen_TRAIN_M':packet['frozen_TRAIN_M']}


def _dynamic_base_scores(prediction,ctx):
    import torch
    from gx1.contracts.market_state_ta_integrated_objective_v1 import joint_state_path_score_sums
    target,stats,task=ctx['target'],ctx['statistics'],ctx['task'];n=ctx['rows']
    kwargs={'truth':target['state_truth'],'target_atr':target['target_atr'],'target_known':target['target_mask'],
        'fold_upper_ns':task['fit_cutoff_ns'],'observation_contracts':task['observation_contracts'],'observation_role':'TRAIN',
        'fit_rms_atr':stats['fit_rms_atr_float64'],'train_prior_probability':stats['state_probability_float64']}
    refs={}
    for name,source in(('model_F32',prediction),('own_INITIAL_F32',ctx['initial_reference'])):
        refs[name]=joint_state_path_score_sums(model_output={k:torch.from_numpy(source[k])for k in JOINT_OUTPUT_KEYS},**kwargs)
    frozen={}
    for key,label in zip(JOINT_OUTPUT_KEYS[:3],('A','C','S')):
        p=np.asarray(stats['state_probability_float64'][label],np.float64)
        frozen[key]=torch.from_numpy(np.log(p/(1-p))).expand(n,-1)
    frozen['joint_path_mean_atr']=torch.tensor(stats['fit_mean_atr_float64'],dtype=torch.float64).expand(n,-1,-1)
    frozen['joint_path_prediction_valid']=torch.ones((n,5,7),dtype=torch.bool)
    refs['frozen_TRAIN_F64']=joint_state_path_score_sums(model_output=frozen,**kwargs)
    need(all(v['denominator']==stats['global_TRAIN_M']for v in refs.values()),'DYNAMIC_BASE50_SAME_FIXED_COHORT')
    return {'references':refs,'rows':n,'global_TRAIN_M':stats['global_TRAIN_M'],'state_known_counts':stats['state_known_counts'],
        'continuous_known_counts':stats['known_counts'],'continuous_unknown_counts':stats['unknown_counts'],
        'all_issue_axis_and_UNKNOWN_preserved':True,'target_statistics_fits':0,'prior_fits':0}



def _dynamic_full_TRAIN_objective_scores(base_scores,scores,stats):
    """Add the already scored proper sums over the unchanged frozen TRAIN M."""
    references={}
    for name,dynamic_name in(('model_F32','model'),('own_INITIAL_F32','own_INITIAL_F32'),('frozen_TRAIN_F64','frozen_TRAIN_F64')):
        base=base_scores['references'][name];panels=scores['references'][dynamic_name]['per_tf']
        state=[panels[tf]['state_coarsened']for tf in('M5','M15','H1','H4','D1')]
        event=[panels[tf]['first_turn']for tf in('M5','M15','H1','H4','D1')]
        need([v['known_count']for v in state]==stats['state_union_known_counts']
            and [v['known_count']for v in event]==stats['first_turn_known_counts']
            and base['denominator']==stats['base_joint_TRAIN_M'],'DYNAMIC_FULL70_SAME_FIXED_SUPPORT')
        dynamic_numerator=sum(v['NLL_sum']for v in state+event)
        denominator=base['denominator']+sum(v['known_count']for v in state+event)
        numerator=base['numerator']+dynamic_numerator
        need(denominator==stats['global_TRAIN_M']and np.isfinite(numerator),'DYNAMIC_FULL70_FROZEN_TRAIN_M')
        references[name]={'base_joint50_numerator':base['numerator'],'dynamic_state_event_numerator':dynamic_numerator,
            'numerator':numerator,'denominator':denominator,'objective':numerator/denominator}
    return {'references':references,'global_TRAIN_M':stats['global_TRAIN_M'],'all70_outputs_and_all35_auxiliary_fields':True,
        'dynamic_prior_fit_status':stats['prior_fit_status'],'unsupported_prior_reference_is_not_learned':True,
        'TRAIN_fit_is_not_generalization_or_economic_edge':True}


def _dynamic_trained_readout(model,ctx,counts,root,initial,initial_ref):
    import torch
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    from gx1.audit import native_m5_full_direction_study_v1 as old
    n=ctx['rows'];target=ctx['target'];before,outside=_state(model),_outside(model)
    prediction={'issue_ns':target['issue_ns'],'source_rows':target['source_rows'],
        **{k:np.empty((n,5),np.float32)for k in JOINT_OUTPUT_KEYS[:3]+DYNAMIC_KEYS},
        'joint_path_mean_atr':np.empty((n,5,7),np.float32),'joint_path_prediction_valid':np.empty((n,5,7),bool)}
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,96):
                take=np.arange(left,min(left+96,n),dtype=np.int64);out=_forward(model,ctx,take,counts)
                for key in JOINT_OUTPUT_KEYS+DYNAMIC_KEYS:prediction[key][take]=out[key].cpu().numpy()
    finally:
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(_state(model)==before and _outside(model)==outside,'DYNAMIC_TRAIN_READOUT_NONMUTATION')
    base_scores=_dynamic_base_scores(prediction,ctx);ds=ctx['dynamic_statistics'];reference={}
    for key in DYNAMIC_KEYS:
        p=np.asarray(ds['prior_probability_float64'][key],np.float64)
        reference[key]=np.broadcast_to(np.log(p)-np.log1p(-p),(n,5))
    scores=evidence.dynamic_transition_score_sums(model_output={k:prediction[k]for k in DYNAMIC_KEYS},truth=ctx['dynamic_truth'],
        reference_outputs={'own_INITIAL_F32':{k:ctx['initial_reference'][k]for k in DYNAMIC_KEYS},'frozen_TRAIN_F64':reference},
        fold_upper_ns=ctx['task']['fit_cutoff_ns'],target_contract=ctx['dynamic_task']['target_contract'],train_support_status=ds['prior_fit_status'])
    need(base_scores['references']['own_INITIAL_F32']==initial['readout']['base_joint50_metrics']['references']['model_F32']
        and scores['references']['own_INITIAL_F32']==initial['readout']['dynamic_metrics']['references']['model'],
        'DYNAMIC_AUTHENTIC_INITIAL_SAME_FULL_TRAIN_REFERENCE')
    full70=_dynamic_full_TRAIN_objective_scores(base_scores,scores,ds)
    _count(counts,'score_calls',4);saved=old._publish_qualification_npz(root,'TRAIN_FINAL.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):_count(counts,key)
    need(_state(model)==before and _outside(model)==outside,'DYNAMIC_TRAIN_SCORE_BOOKENDS')
    return {'prediction':saved,'base_joint50_metrics':base_scores,'dynamic_metrics':scores,'full70_objective':full70,'own_INITIAL_result':initial_ref,
        'own_INITIAL_prediction':initial['readout']['prediction']['arrays'],'state_RNG_modes_preserved':True,
        'all_raw_published_arrays_finite':True,'factory_output_equality_required':False,'all_TRAIN_issues_scored':True,
        'frozen_TRAIN_M':ds['global_TRAIN_M'],'dynamic_prior_fit_status':ds['prior_fit_status'],
        'unsupported_prior_reference_is_not_learned':True,'generalization_or_economic_edge_proven':False}



def _dynamic_training_trajectory(plan,optimizer_parameter_names):
    """Pure metadata shared by training full10 and later model-only validation."""
    spec=plan['metadata']['model_contract'];task=spec['dynamic_task_contract'];stats=spec['dynamic_fit_statistics']
    need(execution.is_dynamic_training(plan)and type(optimizer_parameter_names)is list
        and optimizer_parameter_names and all(type(v)is str for v in optimizer_parameter_names)
        and len(set(optimizer_parameter_names))==len(optimizer_parameter_names),'DYNAMIC_TRAJECTORY_PARAMETER_NAMES')
    keys=('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics',
        'dynamic_task_contract','dynamic_target_certificate','dynamic_fit_statistics','dynamic_target_arrays',
        'initial_plan','initial_result','initial_terminal','initial_prediction')
    return {'schema_version':execution.DYNAMIC_TRAINING_SCHEMA+'_trajectory','model_function':execution.DYNAMIC_MODEL_FUNCTION,
        'model_contract':spec,'recipe':plan['recipe'],'schedule':_dynamic_training_schedule(plan),
        'optimizer_parameter_names':list(optimizer_parameter_names),
        'runtime_compatibility':{k:plan['metadata']['runtime'][k]for k in('library_versions','gpu')},
        'source_owners':plan['source_owners'],'data_refs':{k:plan['inputs'][k]for k in keys},
        'TRAIN_issue_ns_sha256':task['issue_ns_sha256'],'TRAIN_source_rows_sha256':task['source_rows_sha256'],
        'frozen_TRAIN_M':stats['global_TRAIN_M'],'dynamic_prior_fit_status':stats['prior_fit_status']}


def _dynamic_probe_indices(ctx):
    """First genuine TRAIN row for each supported root, then fill to B96.

    This diagnostic cohort never defines optimizer batch order or SCI selection.
    Missing cohorts remain explicitly unsupported, including D1 quiet direction.
    """
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _dynamic_full_truth,_joint_state_path_masks
    ak,a,dk,up,tk,turn=_dynamic_full_truth(ctx['dynamic_truth'],ctx['dynamic_task'])
    masks=_joint_state_path_masks(ctx['target']['state_truth'],rows=ctx['rows'],fold_upper_ns=ctx['task']['fit_cutoff_ns'],
        observation_contracts=ctx['task']['observation_contracts'],observation_role='TRAIN')
    cohorts={}
    for key,value in zip(DYNAMIC_KEYS,(ak,ak&~a&dk,ak&a&dk,tk)):
        for j,tf in enumerate(ctx['task']['timeframes']):cohorts[key+':'+tf]=value[:,j]
    for label,value in(('both',ak&dk),('activity_only',ak&~dk),('direction_only',dk&~ak)):
        for j,tf in enumerate(ctx['task']['timeframes']):cohorts[label+':'+tf]=value[:,j]
    for key in('A','C','S'):
        for j,tf in enumerate(ctx['task']['timeframes']):cohorts['base_'+key+':'+tf]=masks[key][:,j]
    for j,tf in enumerate(ctx['task']['timeframes']):
        for k in range(7):cohorts['base_path:'+tf+':'+str(k)]=ctx['target']['target_mask'][:,j,k]
    selected=set();unsupported=[]
    for label,mask in cohorts.items():
        where=np.flatnonzero(mask)
        if len(where):selected.add(int(where[0]))
        else:unsupported.append(label)
    need(len(selected)<=96,'DYNAMIC_DIAGNOSTIC_ROOT_COHORT_BOUND')
    for row in range(ctx['rows']):
        if len(selected)>=min(96,ctx['rows']):break
        selected.add(row)
    take=np.asarray(sorted(selected),np.int64)
    return take,unsupported


def _dynamic_direct_oracle(model_output,dynamic_truth,*,scale):
    """Independent F64 derivative, including the coarsened D-only mixture."""
    import torch
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _dynamic_truth_labels
    logits=[model_output[k].detach().to(torch.float64)for k in DYNAMIC_KEYS];device=logits[0].device
    ak,active,dk,up,tk,turn=(torch.as_tensor(v,device=device)for v in _dynamic_truth_labels(dynamic_truth,len(logits[0])))
    a,q,s,event=(torch.sigmoid(v)for v in logits)
    def residual(z,label):return torch.where(label,-torch.sigmoid(-z),torch.sigmoid(z))
    both=ak&dk;only_a=ak&~dk;only_d=dk&~ak
    value=[torch.zeros_like(logits[0])for _ in range(4)]
    value[0][ak]=residual(logits[0],active)[ak]
    value[1][both&~active]=residual(logits[1],up)[both&~active]
    value[2][both&active]=residual(logits[2],up)[both&active]
    signed=torch.where(up,1.,-1.);f=torch.nn.functional.logsigmoid
    lq=f(-logits[0])+f(signed*logits[1]);ls=f(logits[0])+f(signed*logits[2]);normal=torch.logaddexp(lq,ls)
    wq,ws=torch.exp(lq-normal),torch.exp(ls-normal)
    value[0][only_d]=(a-ws)[only_d]
    value[1][only_d]=(wq*residual(logits[1],up))[only_d]
    value[2][only_d]=(ws*residual(logits[2],up))[only_d]
    value[3][tk]=residual(logits[3],turn)[tk]
    masks=(ak|dk,(both&~active)|only_d,(both&active)|only_d,tk)
    return [v*scale for v in value],masks


def _dynamic_gradient_probe(model,optimizer,ctx,counts):
    import torch
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _joint_state_path_masks
    before,outside=_state(model),_outside(model);opt=core.state_sha(optimizer.state_dict());take,unsupported=_dynamic_probe_indices(ctx)
    keys=JOINT_OUTPUT_KEYS[:4]+DYNAMIC_KEYS
    try:
        model.eval();optimizer.zero_grad(set_to_none=True);out=_forward(model,ctx,take,counts);packet=_dynamic_components(out,ctx,take)
        need(packet['loss']is not None,'DYNAMIC_GENUINE_DIAGNOSTIC_SUPPORTED')
        direct=torch.autograd.grad(packet['loss'],tuple(out[k]for k in keys),retain_graph=True);_count(counts,'direct_loss_autograd_calls')
        truth=_joint_batch_truth(ctx,take);device=out[keys[0]].device
        masks=_joint_state_path_masks(truth,rows=len(take),fold_upper_ns=ctx['task']['fit_cutoff_ns'],
            observation_contracts=ctx['task']['observation_contracts'],observation_role='TRAIN')
        known=[torch.as_tensor(masks[k],device=device)for k in('A','C','S')]
        known.append(torch.as_tensor(ctx['target']['target_mask'][take].copy(),device=device))
        scale=(ctx['rows']/96)/ctx['dynamic_statistics']['global_TRAIN_M'];oracle=[]
        for key,label,mask in zip(keys[:3],('activity','side_known','side_up'),known[:3]):
            value=torch.zeros_like(out[key],dtype=torch.float64);z=out[key].detach().to(torch.float64)
            y=torch.as_tensor(truth[label],device=device).bool()
            value[mask]=torch.where(y,-torch.sigmoid(-z),torch.sigmoid(z))[mask]*scale;oracle.append(value)
        value=torch.zeros_like(out[keys[3]],dtype=torch.float64);mask=known[3]
        target=torch.as_tensor(ctx['target']['target_atr'][take].copy(),device=device)
        rms=ctx['dynamic_loss_context']['fit_rms_atr'].expand_as(value)
        value[mask]=2*(out[keys[3]][mask].detach().to(torch.float64)-target[mask])/rms[mask].square()*scale;oracle.append(value)
        dynamic_oracle,dynamic_masks=_dynamic_direct_oracle(out,_dynamic_batch_truth(ctx,take),scale=scale)
        oracle+=dynamic_oracle;known+=list(dynamic_masks);comparisons=[]
        for key,gradient,expected,mask in zip(keys,direct,oracle,known):
            difference=(gradient.to(torch.float64)-expected).abs()
            bound=8*torch.finfo(torch.float32).eps*expected.abs().clamp_min(scale)
            need(bool(torch.isfinite(gradient).all())and bool((gradient[~mask]==0).all()),'DYNAMIC_FINITE_OFFMASK_DIRECT_GRADIENT:'+key)
            need(bool(torch.isfinite(expected).all())and bool((difference<=bound).all()),'DYNAMIC_F64_DIRECT_DERIVATIVE_ORACLE:'+key)
            comparisons.append({'output':key,'maximum_absolute_error':float(difference.max()),
                'maximum_absolute_roundoff_bound':float(bound.max()),'within_F32_roundoff_bound':True,
                'expected_nonzero_cells':int(torch.count_nonzero(expected))})
        packet['loss'].backward();_count(counts,'backward_calls');witness=old._qualification_gradient_witness(model)
        need(witness['encoder_data_gradient_L2']>0,'DYNAMIC_POSITIVE_AGGREGATE_ENCODER_CONTACT')
        def norm(layer):
            g=layer.weight.grad
            return torch.zeros(layer.out_features,dtype=torch.float64,device=layer.weight.device)if g is None else g.to(torch.float64).square().sum(dim=1)
        groups={'A':model.readout.state.activity_heads,'C':model.readout.certification,'S':model.readout.state.side_heads,
            'path_q':model.readout.path,**{k:model.readout.dynamic_heads[k]for k in DYNAMIC_KEYS}}
        norms={k:torch.stack([norm(group[tf])for tf in ctx['task']['timeframes']])for k,group in groups.items()}
        need(all(bool(torch.isfinite(v).all())for v in norms.values()),'DYNAMIC_FINITE_ALL8_HEAD_GROUP_GRADIENTS')
        report={'probe_has_risk':True,'direct_output_order':list(keys),'direct_gradients_materialized':[True]*8,
            'nonzero_direct_gradient_counts':{k:(v!=0).sum(dim=0).cpu().tolist()for k,v in zip(keys,direct)},
            'readout_weight_gradient_norm2':{k:v.cpu().tolist()for k,v in norms.items()},'F64_derivative_oracle':comparisons,
            **_dynamic_step_sums(packet),'parameter_gradient_witness':witness,'all_direct_gradients_finite':True,
            'outside_support_direct_gradients_zero':True,'future_mask_as_model_input':False,
            'diagnostic_cohort_not_training_visit_order':True,'diagnostic_TRAIN_rows':take.tolist(),
            'diagnostic_issue_ns_sha256':base.digest(ctx['target']['issue_ns'][take]),'unsupported_diagnostic_cohorts':unsupported,
            'dynamic_prior_fit_status':ctx['dynamic_statistics']['prior_fit_status'],'D_only_mixture_derivative_includes_all3_state_logits':True,
            'zero_residual_or_latent_derivative_not_missing_support':True,'per_root_TF_or_latent_nonzero_required':False,
            'unsupported_prior_reference_is_not_learned':True}
    finally:
        optimizer.zero_grad(set_to_none=True)
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(_state(model)==before and _outside(model)==outside and core.state_sha(optimizer.state_dict())==opt,'DYNAMIC_PROBE_NONMUTATION')
    _count(counts,'gradient_probe_calls');return report




# Explicit direction-path DATA/INITIAL; consumed candidates above keep their ABIs.
DIRECTION_PATH_SCOPE=execution.DIRECTION_PATH_SCOPE
DIRECTION_PATH_SCHEMA=execution.DIRECTION_PATH_SCHEMA
DIRECTION_PATH_MODEL_FUNCTION=execution.DIRECTION_PATH_MODEL_FUNCTION
DIRECTION_PATH_NAMES=execution.DIRECTION_PATH_NAMES
DIRECTION_PATH_DATA_INPUTS={'scope_authorization','task_contract','target_certificate','fit_statistics',
    'target_arrays','native_manifest','normalization','input_binding','recipe_reference',
    'raw_plan','raw_result','raw_tape','state_tape','state_certificate'}
DIRECTION_PATH_INITIAL_INPUTS=INPUTS|{'direction_path_target_arrays','direction_path_target_certificate',
    'direction_path_task_contract','direction_path_fit_statistics','native_manifest'}
DIRECTION_PATH_KEYS=('direction_path_activity_logit','direction_path_quiet_up_logit',
    'direction_path_active_up_logit','direction_path_first_turn_hazard_logit',
    'direction_path_increment_nonzero_logit','direction_path_increment_up_logit')


def _direction_path_gate(policy,plan,binding,*,admitted,documents):
    role=plan['role'];work=policy['current_work']['direction_low_adverse_work'];node=work['direction_path_work']
    gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get(role,{})
    need(role in('data','initial')and all(policy.get(k)is False for k in FLAGS)
        and node['scope_authorization']==DIRECTION_PATH_SCOPE and node['source_preparation_authorized']is True
        and job.get('stage')==plan['stage']and job.get('plan')==binding
        and node['source_qualification']==gate.get('source_qualification')==plan['source_qualification'],
        'DIRECTION_PATH_NORMATIVE_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')
        and gate.get('execution_authorized')is admitted and gate.get('plan')==binding
        and all(gate.get(k)is False for k in('training_authorized','bounded_optimizer_updates_authorized',
            'scientific_fit_authorized','TEST_authorized','relaunch_authorized'))
        and all(type(gate.get(k))is int and gate[k]==v for k,v in
            {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),
        'DIRECTION_PATH_ZERO_UPDATE_GATE')
    q=base.read(plan['source_qualification'])
    need(q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q['operator']==plan['operator']
        and q['source_commit']==plan['source_commit']and q['scope_authorization']==DIRECTION_PATH_SCOPE
        and q['source_owner_scopes'][DIRECTION_PATH_SCHEMA]==plan['source_owners'],'DIRECTION_PATH_SOURCE_Q')
    if admitted:
        need(work.get('active_stage')==plan['stage']and work.get('active_plan')==binding
            and work.get('prepared_plan')is None and gate.get('SOURCE_backup_verified')is True,
            'DIRECTION_PATH_ACTIVE_SOURCE')
        required=[binding,plan['source_qualification'],plan['operator'],documents['scope_authorization']['design']]
        required += [v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json']
        required += [{'path':str(base.REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]
        previous._physical_backups({'SOURCE':gate['SOURCE_backup']},required)


def _direction_path_metadata(plan,docs):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.contracts import market_state_native_m5_targets_v1 as native
    scope=docs['scope_authorization'];role=plan['role'];reference=docs['recipe_reference']
    need(plan['inputs']['scope_authorization']==DIRECTION_PATH_SCOPE
        and scope['schema']==DIRECTION_PATH_SCHEMA and scope['model_function']==DIRECTION_PATH_MODEL_FUNCTION
        and scope['roles']==['data','initial']and scope['names']==DIRECTION_PATH_NAMES
        and scope['source_preparation_authorized']is True
        and all(scope[k]is False for k in('execution_authorized','training_authorized','heavy_payload_authorized','TEST_authorized'))
        and scope['raw_scalar_outputs']==6386 and scope['recipe']==plan['recipe']==reference['recipe']==execution.RECIPE
        and scope['architecture']==plan['architecture']==reference['architecture']
        and scope['base_recipe_reference']==plan['inputs']['recipe_reference'],'DIRECTION_PATH_EXACT_SCOPE')
    design=base.read(scope['design'])
    need(design['candidate_model_function']==DIRECTION_PATH_MODEL_FUNCTION
        and design['raw_scalar_outputs']==6386
        and all(scope[k]==design[k]for k in('state_horizon_minutes','hazard_horizon_minutes','increment_horizon_minutes','timeframes')),
        'DIRECTION_PATH_CANONICAL_DESIGN')
    expected=DIRECTION_PATH_DATA_INPUTS if role=='data'else DIRECTION_PATH_INITIAL_INPUTS
    need(set(plan['inputs'])==expected,'DIRECTION_PATH_EXACT_INPUTS')
    for key in('task_contract','target_certificate','fit_statistics','target_arrays','native_manifest',
               'normalization','input_binding','recipe_reference'):
        need(plan['inputs'][key]==scope['base_data'][key],'DIRECTION_PATH_BASE_REFERENCE:'+key)
    task,cert,stats=targets.require_joint_model_data(docs['task_contract'],docs['target_certificate'],docs['fit_statistics'])
    pop=docs['normalization']['fit_population']
    need(task['rows']==execution.TRAIN_ROWS and task['fit_cutoff_ns']==1767225600000000000
        and pop['issue_rows']==task['rows']and pop['cutoff_ns']==task['fit_cutoff_ns']
        and all(pop['selected_'+k+'_sha256']==task[k+'_sha256']for k in('issue_ns','source_rows'))
        and docs['input_binding']['input_normalization_sha256']==docs['normalization']['contract_sha256']
        and plan['metadata']['batch_support']==stats['prefit_batch_support'],'DIRECTION_PATH_FROZEN_BASE')
    if role=='data':
        for key in('raw_plan','raw_result','raw_tape'):
            need(plan['inputs'][key]==scope['base_data'][key],'DIRECTION_PATH_RAW_REFERENCE:'+key)
        need(plan['inputs']['state_tape']==scope['qualified_full_state_tape']
            and plan['inputs']['state_certificate']==scope['qualified_full_state_certificate'],'DIRECTION_PATH_FULLSTATE_REFERENCE')
        _dynamic_raw_lineage(plan,docs);dc=docs['state_certificate']
        need(dc['target_contract']==native.dynamic_transition_contract()
            and dc['state_tape']['arrays']==plan['inputs']['state_tape']
            and len(dc['state_tape']['array_headers'])==20
            and dc['source_manifest']==plan['inputs']['native_manifest']and dc['raw_tape']==plan['inputs']['raw_tape']
            and dc['rows']==task['rows']and dc['fit_cutoff_ns']==task['fit_cutoff_ns']
            and dc['state_source_identity']['cutoff_ns']==task['fit_cutoff_ns']
            and dc['M1_used']is False and dc['TEST_rows']==0
            and dc['new_state_ATR_and_target_projection_after_TRAIN_cutoff']is False,'DIRECTION_PATH_AUTHENTIC_STATE20')
    else:
        dt=objective.require_direction_path_task(docs['direction_path_task_contract'])
        ds=objective.require_direction_path_statistics(docs['direction_path_fit_statistics'],
            direction_path_task_contract=dt,base_joint_fit_statistics=stats)
        data,terminal,q=(docs[k]for k in('data_result','data_terminal','data_qualification'))
        dc=docs['direction_path_target_certificate']
        need(data['complete']is data['data_qualified']is data['model_ready']is True
            and data['role']=='data'and data['schema_version']==DIRECTION_PATH_SCHEMA+'_result'
            and data['scope_authorization']==DIRECTION_PATH_SCOPE
            and data['plan']['path']==str(execution.EVIDENCE/(DIRECTION_PATH_NAMES['data']+'_PLAN.json'))
            and data['model_contract']==q['model_contract']==plan['metadata']['model_contract']
            and data['training_performed']is data['old_weights_loaded']is data['test_data_used']is False
            and all(data[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'))
            and terminal['status']=='COMPLETE'and type(terminal['exit_code'])is int and terminal['exit_code']==0
            and terminal['plan']==data['plan']and terminal['result']==plan['inputs']['data_result']
            and terminal['claim']==data['claim']and terminal['test_data_used']is False
            and q['data_qualified']is q['model_ready']is q['all_issue_axis_and_UNKNOWN_preserved']is True
            and q['input_normalization_refit']is q['future_target_metadata_as_forward_input']is False
            and q['base_statistics_refits']==0,'DIRECTION_PATH_OWN_DATA_COMPLETE')
        for key in('direction_path_target_arrays','direction_path_target_certificate','direction_path_task_contract',
                   'direction_path_fit_statistics','data_qualification'):
            need(data['outputs'][key]==plan['inputs'][key],'DIRECTION_PATH_DATA_OUTPUT:'+key)
        need(dt['source_refs']=={'native_source':plan['inputs']['native_manifest'],
            'direction_path_target_arrays':plan['inputs']['direction_path_target_arrays'],
            'direction_path_target_certificate':plan['inputs']['direction_path_target_certificate']}
            and dc['array_headers']==dt['array_headers']==q['direction_path_array_headers']
            and dc['target_arrays']==plan['inputs']['direction_path_target_arrays']
            and dc['target_contract']==dt['target_contract']==native.direction_path_target_contract()
            and q['prior_fit_status']==data['prior_fit_status']==ds['prior_fit_status']
            and all(dt[k]==task[k]for k in('rows','lower_ns','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256')),
            'DIRECTION_PATH_DATA_CERTIFICATE')
        for key in('feature_snapshot','feature_archive'):
            need(plan['inputs'][key]==reference['inputs'][key],'DIRECTION_PATH_GENUINE_FEATURE_REFERENCE:'+key)
        need(docs['feature_snapshot']['archive']==plan['inputs']['feature_archive']
            and len(docs['feature_snapshot']['arrays'])==27,'DIRECTION_PATH_27_FEATURE_ARRAYS')
    return task,cert,stats


def inspect_direction_path(path,sha256,*,admitted):
    plan=execution.read_plan(path,sha256);facts=execution.direction_path_launch_facts(path,sha256)
    binding={'path':str(path),'sha256':sha256};guard=_dynamic_payload_guard(plan)
    need(Path.cwd().resolve()==base.REPO and base.git('branch','--show-current')=='work/gx1-current'
        and plan['source_commit']==base.git('rev-parse','HEAD'),'DIRECTION_PATH_CURRENT')
    dirty=set(base.git('diff','--name-only').splitlines())|set(base.git('diff','--cached','--name-only').splitlines())
    need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'DIRECTION_PATH_FROZEN_SOURCE');_dynamic_source(plan)
    docs={k:base.read(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'}
    _direction_path_metadata(plan,docs)
    required=[v for k,v in plan['inputs'].items()if k!='scope_authorization']
    if plan['role']=='initial':
        from gx1.models import native_m5_low_adverse_mean_v1 as model
        spec=model.direction_path_contract(input_normalization=docs['normalization'],input_binding=docs['input_binding'],
            architecture=plan['architecture'],task_contract=docs['task_contract'],target_certificate=docs['target_certificate'],
            fit_statistics=docs['fit_statistics'],direction_path_task_contract=docs['direction_path_task_contract'],
            direction_path_fit_statistics=docs['direction_path_fit_statistics'])
        need(spec==plan['metadata']['model_contract'],'DIRECTION_PATH_EXACT_MODEL_METADATA')
    previous._physical_backups(plan['existing_input_physical_backup'],required)
    pref=base.ref(base.POLICY);_direction_path_gate(base.read(pref),plan,binding,admitted=admitted,documents=docs)
    live={}
    if plan['role']=='initial':
        import torch
        from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
        need(not torch.cuda.is_initialized(),'DIRECTION_PATH_METADATA_NO_CUDA')
        live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    need(guard['physical_payload_opens']=={},'DIRECTION_PATH_METADATA_NO_PAYLOAD')
    return {'plan':binding,'plan_value':plan,'policy':pref,'output_root':facts['output_root'],'preflight':not admitted,
        'live_runtime':live,'payload_guard':guard,'documents':docs}



def _direction_path_shapes():
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _DIRECTION_PATH_SHAPES
    return _DIRECTION_PATH_SHAPES


def _publish_direction_path_npz(root,name,arrays):
    from gx1.audit.native_m5_full_direction_study_v1 import _publish_direction_path_npz as publish
    return publish(root,name,arrays)


@contextlib.contextmanager
def _direction_path_disk_targets(tape,states,issue,*,fold_upper_ns,guard,counts):
    "Own temporary file-backed arrays; only bounded row projections enter RAM."
    import mmap,tempfile
    from gx1.contracts import market_state_native_m5_targets_v1 as native
    need(type(guard)is dict and guard.get('enabled')is True and guard.get('active_temporary_payloads')=={},'FULL_DAY_TEMP_GUARD')
    n=len(issue);store={};handles=[];ready=False;guard['temporary_payload_cleanup_complete']=False
    folder=None
    try:
        with tempfile.TemporaryDirectory(prefix='gx1-direction-full-day-',dir='/tmp')as directory:
            folder=Path(directory);need(folder.resolve()==folder and folder.stat().st_mode&0o777==0o700,'FULL_DAY_PRIVATE_TEMP')
            try:
                for key,dtype in native.DIRECTION_PATH_ARRAY_DTYPES.items():
                    shape=native._direction_path_shape(key,n);size=math.prod(shape)*np.dtype(dtype).itemsize;path=folder/(key+'.gx1buf')
                    guard['active_temporary_payloads'][str(path)]={'shape':list(shape),'dtype':dtype,'bytes':size}
                    flags=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0)
                    fd=os.open(path,flags,0o600)
                    try:
                        os.ftruncate(fd,size);mapping=mmap.mmap(fd,size,access=mmap.ACCESS_WRITE)
                    except BaseException:
                        os.close(fd);guard['active_temporary_payloads'].pop(str(path),None);raise
                    handles.append((path,fd,mapping));store[key]=np.ndarray(shape,dtype=dtype,buffer=mapping)
                chunk_rows=native.DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS
                for left in range(0,n,chunk_rows):
                    right=min(left+chunk_rows,n);chunk=native.project_direction_path_targets(tape,states,issue[left:right],fold_upper_ns=fold_upper_ns,max_rows=chunk_rows)
                    _count(counts,'direction_path_projection_calls')
                    for key in store:store[key][left:right]=chunk[key]
                    del chunk
                    for key,(_,fd,mapping)in zip(store,handles):
                        row_bytes=store[key].strides[0];start=left*row_bytes;end=right*row_bytes;aligned=start-start%mmap.PAGESIZE
                        mapping.flush(aligned,end-aligned);mapping.madvise(mmap.MADV_DONTNEED,aligned,end-aligned)
                for array in store.values():array.flags.writeable=False
                del array,tape,states,issue
                ready=True
                yield store
            finally:
                store.clear()
                for path,fd,mapping in reversed(handles):
                    mapping.close();os.close(fd);guard['active_temporary_payloads'].pop(str(path),None)
                guard['active_temporary_payloads'].clear()
                if ready:need(len(guard['temporary_payload_opens'])==len(native.DIRECTION_PATH_ARRAY_DTYPES)and all(v==1 for v in guard['temporary_payload_opens'].values()),'FULL_DAY_TEMP_EXACT_CREATIONS')
    finally:
        guard['temporary_payload_cleanup_complete']=not guard['active_temporary_payloads']and(folder is None or not folder.exists())


def execute_direction_path_data(plan,docs,root,counts,*,buffer_guard):
    from types import MappingProxyType
    from gx1.contracts import market_state_native_m5_targets_v1 as native
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.models import native_m5_low_adverse_mean_v1 as model
    task,cert,stats=_direction_path_metadata(plan,docs)
    flat=old.decode_npz(plan['inputs']['target_arrays'],cert['array_headers'])
    _count(counts,'target_archive_decodes');_count(counts,'target_arrays_decoded',19);_count(counts,'NPZ_file_SHA_checks')
    issue,rows=flat['issue_ns'].copy(),flat['source_rows'].copy()
    need(len(issue)==task['rows']and base.digest(issue)==task['issue_ns_sha256']
        and base.digest(rows)==task['source_rows_sha256'],'DIRECTION_PATH_ALL_ORIGINAL_TRAIN_AXES')
    del flat
    tape=base.load_tape(plan);_count(counts,'raw_archive_decodes');_count(counts,'raw_arrays_decoded',59);_count(counts,'NPZ_file_SHA_checks')
    tape=_dynamic_train_prefix(tape,task['fit_cutoff_ns']);dc=docs['state_certificate']
    arrays=old.decode_npz(plan['inputs']['state_tape'],dc['state_tape']['array_headers'])
    _count(counts,'state_tape_archive_decodes');_count(counts,'state_tape_arrays_decoded',20);_count(counts,'NPZ_file_SHA_checks')
    for value in arrays.values():value.flags.writeable=False
    states=native.NativeDynamicTransitionTape(MappingProxyType(arrays),native._dynamic_freeze({
        'contract':dc['target_contract'],'source_identity':dc['state_source_identity'],
        'rows':dc['state_source_identity']['rows'],'model_input':False,'IO_performed':False}))
    with _direction_path_disk_targets(tape,states,issue,fold_upper_ns=task['fit_cutoff_ns'],guard=buffer_guard,counts=counts)as truth:
        need(np.array_equal(truth['source_rows'],rows),'DIRECTION_PATH_EXACT_SOURCE_ROW_JOIN')
        # Source history remains preserved by reference, not held through compression.
        del tape,states,arrays,issue,rows,value
        saved=_publish_direction_path_npz(root,'DIRECTION_PATH_TARGETS.npz',truth)
        for key in('target_archive_writes','target_archive_readbacks','target_prepublication_validations','output_payload_SHA_checks'):_count(counts,key)
        _count(counts,'target_arrays_readback',22)
        dc={'schema_version':DIRECTION_PATH_SCHEMA+'_target_certificate','target_contract':native.direction_path_target_contract(),
            'target_arrays':saved['arrays'],'array_headers':saved['array_headers'],'source_manifest':plan['inputs']['native_manifest'],
            'state_tape':plan['inputs']['state_tape'],'state_certificate':plan['inputs']['state_certificate'],
            **{k:task[k]for k in('rows','lower_ns','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256')},
            'fullstate_reused_without_rebuild':True,'raw_arrays_decoded':59,'raw_array_inventory':76,
            'future_target_metadata_as_forward_input':False,'new_raw_FSM_or_ATR_builds':0,'M1_used':False,'TEST_rows':0}
        outputs={'direction_path_target_arrays':saved['arrays'],
            'direction_path_target_certificate':base.publish_json(root,'DIRECTION_PATH_TARGET_CERTIFICATE.json',dc)}
        dt=objective.direction_path_task_contract(base_task_contract=task,base_target_certificate=cert,base_fit_statistics=stats,
            source_refs={'native_source':plan['inputs']['native_manifest'],
                'direction_path_target_arrays':outputs['direction_path_target_arrays'],
                'direction_path_target_certificate':outputs['direction_path_target_certificate']},
            array_headers=saved['array_headers'],lower_ns=task['lower_ns'])
        ds=objective.direction_path_fit_statistics(direction_truth=truth,direction_path_task_contract=dt,
            base_joint_fit_statistics=stats,chunk_rows=native.DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS)
        _count(counts,'target_statistics_fits');_count(counts,'prior_fits')
        outputs['direction_path_task_contract']=base.publish_json(root,'DIRECTION_PATH_TASK_CONTRACT.json',dt)
        outputs['direction_path_fit_statistics']=base.publish_json(root,'DIRECTION_PATH_FIT_STATISTICS.json',ds)
        spec=model.direction_path_contract(input_normalization=docs['normalization'],input_binding=docs['input_binding'],
            architecture=plan['architecture'],task_contract=task,target_certificate=cert,fit_statistics=stats,
            direction_path_task_contract=dt,direction_path_fit_statistics=ds)
        support={'prior_fit_status':ds['prior_fit_status'],'technical_data_readiness_is_not_full_class_learning':True,
            'unsupported_prior_reference_is_not_learned':True}
        q={'schema_version':DIRECTION_PATH_SCHEMA+'_data_qualification','data_qualified':True,'model_ready':True,
            'rows':task['rows'],'batch_support':plan['metadata']['batch_support'],'direction_path_array_headers':saved['array_headers'],
            'direction_path_outputs':outputs.copy(),'source_manifest':plan['inputs']['native_manifest'],
            'base_task_contract':plan['inputs']['task_contract'],'base_target_certificate':plan['inputs']['target_certificate'],
            'base_fit_statistics':plan['inputs']['fit_statistics'],'input_normalization':plan['inputs']['normalization'],
            'input_binding':plan['inputs']['input_binding'],'base_statistics_refits':0,'target_statistics_fits':1,'prior_fits':1,
            'input_normalization_refit':False,'all_issue_axis_and_UNKNOWN_preserved':True,'future_target_metadata_as_forward_input':False,
            'old50_and_all35_unchanged':True,'fullstate_reused_without_rebuild':True,'state_tape':plan['inputs']['state_tape'],
            'state_certificate':plan['inputs']['state_certificate'],'global_TRAIN_M':ds['global_TRAIN_M'],
            'state_union_known_counts':ds['state_union_known_counts'],'hazard_risk_counts':ds['hazard_risk_counts'],
            'increment_known_counts':ds['increment_known_counts'],'model_contract':spec,**support,'M1_used':False,'TEST_rows':0}
        outputs['data_qualification']=base.publish_json(root,'DATA_QUALIFICATION.json',q)
        need(base.read(outputs['direction_path_task_contract'])==dt and base.read(outputs['direction_path_fit_statistics'])==ds,
            'DIRECTION_PATH_DATA_METADATA_READBACK')
        return {'outputs':outputs,'data_qualified':True,'model_ready':True,'model_contract':spec,
            'base_statistics_refits':0,'training_performed':False,'old_weights_loaded':False,
            'raw_array_inventory':76,'raw_arrays_decoded':59,'fullstate_reused_without_rebuild':True,**support}

def _direction_path_context(plan,docs,counts):
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    ctx=_joint_context(plan,docs,counts);task=docs['direction_path_task_contract']
    truth=old.decode_npz(plan['inputs']['direction_path_target_arrays'],task['array_headers'])
    _count(counts,'direction_path_target_archive_decodes');_count(counts,'direction_path_target_arrays_decoded',22)
    need(np.array_equal(truth['issue_ns'],ctx['target']['issue_ns'])
        and np.array_equal(truth['source_rows'],ctx['target']['source_rows']),'DIRECTION_PATH_INITIAL_EXACT_AXES')
    for left in range(0,ctx['rows'],96):
        take=slice(left,min(left+96,ctx['rows']))
        objective._direction_path_truth({k:v[take]for k,v in truth.items()},
            rows=len(truth['issue_ns'][take]),fold_upper_ns=task['fit_cutoff_ns'])
    for value in truth.values():value.flags.writeable=False
    return {**ctx,'direction_truth':truth,'direction_task':task,'direction_statistics':docs['direction_path_fit_statistics']}


def _direction_path_forward_output(out,n,device):
    import torch
    need(type(out)is dict and set(out)==set(JOINT_OUTPUT_KEYS)|set(DIRECTION_PATH_KEYS),'DIRECTION_PATH_FORWARD_KEYS')
    _joint_forward_output({k:out[k]for k in JOINT_OUTPUT_KEYS},n,device)
    for key,tail in zip(DIRECTION_PATH_KEYS,_direction_path_shapes()):
        value=out[key]
        need(isinstance(value,torch.Tensor)and value.dtype==torch.float32 and value.shape==(n,*tail)
            and value.device==device and bool(torch.isfinite(value).all()),'DIRECTION_PATH_FORWARD_RAW:'+key)
    return out


_before_direction_path_forward=_forward


def _forward(model,ctx,take,counts):
    if model.research_objective.get('model_function')!=DIRECTION_PATH_MODEL_FUNCTION:
        return _before_direction_path_forward(model,ctx,take,counts)
    import torch
    from gx1.models.entry_v10 import entry_v10_ctx_hybrid_transformer as body
    from gx1.contracts.market_state_ta_integrated_model_v1 import _native_bar_feature_keys
    raw=ctx['provider'].gather(ctx['target']['source_rows'][take],max_rows=len(take))
    need(set(raw)==set(_native_bar_feature_keys(ctx['input_binding']))and len(raw)==9
        and all(len(v)==len(take)and v.dtype in(np.dtype('float32'),np.dtype('int64'))and np.isfinite(v).all()for v in raw.values()),
        'DIRECTION_PATH_NINE_GENUINE_FEATURE_PACKETS')
    _count(counts,'provider_packet_gathers');device=next(model.parameters()).device
    with torch.autocast(device_type=device.type,enabled=False),body.model_finite_check_scope('grouped'):
        out=model(**{k:torch.from_numpy(v).to(device)for k,v in raw.items()})
    _count(counts,'NN_forwards');_count(counts,'forward_rows',len(take))
    return _direction_path_forward_output(out,len(take),device)


def _direction_path_full_objective(base_scores,path_scores,stats):
    result={}
    for old,new in(('model_F32','model'),('own_INITIAL_F32','own_INITIAL_F32'),('frozen_TRAIN_F64','frozen_TRAIN_F64')):
        b=base_scores['references'][old];p=path_scores['references'][new]['new_objective']
        denominator=b['denominator']+p['observed_denominator'];numerator=b['numerator']+p['numerator']
        need(b['denominator']==stats['base_global_TRAIN_M']and denominator==stats['global_TRAIN_M']
            and np.isfinite(numerator),'DIRECTION_PATH_SAME_FROZEN_GLOBAL_M')
        result[old]={'base_old50_numerator':b['numerator'],'direction_path_numerator':p['numerator'],
            'numerator':numerator,'denominator':denominator,'objective':numerator/denominator}
    return {'references':result,'global_TRAIN_M':stats['global_TRAIN_M'],'native20_not_duplicate_observations':True,
        'unsupported_prior_reference_is_not_learned':True,'TRAIN_fit_is_not_generalization_or_economic_edge':True}



def _direction_path_panel_writer(root,initial=None):
    "Publish one complete plain-JSON packet and replay real INITIAL packets."
    names=execution.direction_path_report_names();written=set();compared=[]
    expected={(reference,'per_tf',tf)for reference in names for tf in names[reference]['per_tf']}|{(reference,'raw','M5')for reference in names}
    def writer(reference,kind,key,packet):
        identity=(reference,kind,key);need(identity in expected and identity not in written,'FULL_DAY_EXACT_REPORT_PACKET')
        if initial is not None and reference=='own_INITIAL_F32':
            baseline=initial['readout']['direction_path_metrics']['references']['model']
            binding=baseline['per_tf_panel_refs'][key]if kind=='per_tf'else baseline['raw_panel_ref']
            preserved=base.read(binding)
            need(_direction_path_preserved_score_equal(packet,preserved),'FULL_DAY_AUTHENTIC_INITIAL_REPORT_PACKET')
            del preserved
            need(base.ref(binding['path'])==binding,'FULL_DAY_INITIAL_PACKET_BOOKEND');compared.append(binding)
        leaf=names[reference]['per_tf'][key]if kind=='per_tf'else names[reference]['raw']
        result=base.publish_json(root,leaf,packet);written.add(identity);return result
    def finish():
        need(written==expected and len(compared)==(6 if initial is not None else 0),'FULL_DAY_COMPLETE_REPORT_PACKETS')
        return {'complete_reference_TF_raw_packets':18,'plain_JSON_all_details_preserved':True,'initial_packets_replayed':compared,'large_detail_packets_embedded_in_RESULT':False}
    return writer,finish


def _direction_path_readout(model,ctx,counts,root):
    import torch,hashlib
    from gx1.models import native_m5_low_adverse_mean_v1 as model_owner
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    n=ctx['rows'];target=ctx['target'];before,outside=_state(model),_outside(model)
    shapes=_direction_path_shapes()
    prediction={'issue_ns':target['issue_ns'],'source_rows':target['source_rows'],
        **{k:np.empty((n,5),np.float32)for k in JOINT_OUTPUT_KEYS[:3]},
        'joint_path_mean_atr':np.empty((n,5,7),np.float32),'joint_path_prediction_valid':np.empty((n,5,7),bool),
        **{k:np.empty((n,*shape),np.float32)for k,shape in zip(DIRECTION_PATH_KEYS,shapes)}}
    hashes={k:hashlib.sha256()for k in DYNAMIC_KEYS};projection_dtypes={}
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,96):
                take=np.arange(left,min(left+96,n),dtype=np.int64);out=_forward(model,ctx,take,counts)
                need(all(torch.equal(out[k],model.joint_state_factory_logits[j][None].expand_as(out[k]))for j,k in enumerate(JOINT_OUTPUT_KEYS[:3]))
                    and torch.equal(out['joint_path_mean_atr'],model.joint_factory_mean_atr[None].expand_as(out['joint_path_mean_atr'])),
                    'DIRECTION_PATH_ACTUAL_OLD50_FACTORY_F32')
                expected=[model.direction_path_factory_state_logits[j]for j in range(3)]
                expected += [model.direction_path_factory_hazard_logits]
                expected += [model.direction_path_factory_increment_logits[j]for j in range(2)]
                need(all(torch.equal(out[k],v[None].expand_as(out[k]))for k,v in zip(DIRECTION_PATH_KEYS,expected)),
                    'DIRECTION_PATH_ACTUAL_6386_FACTORY_F32')
                for key in JOINT_OUTPUT_KEYS+DIRECTION_PATH_KEYS:prediction[key][take]=out[key].cpu().numpy()
                projection=model_owner.native_direction_path_projection(out,chunk_rows=96)
                _count(counts,'native_projection_calls')
                for key,value in projection.items():
                    array=value.cpu().numpy();need(np.isfinite(array).all(),'DIRECTION_PATH_FINITE_NATIVE20_VIEW')
                    hashes[key].update(np.ascontiguousarray(array).tobytes());projection_dtypes[key]=array.dtype.str
    finally:
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(_state(model)==before and _outside(model)==outside,'DIRECTION_PATH_INITIAL_FORWARD_NONMUTATION')
    base_scores=joint_initial_scores({k:prediction[k]for k in JOINT_OUTPUT_KEYS},target,ctx['statistics'],ctx['task'])
    own={k:prediction[k]for k in DIRECTION_PATH_KEYS};ds=ctx['direction_statistics'];reference={}
    for key,shape in zip(DIRECTION_PATH_KEYS,shapes):
        p=np.asarray(ds['prior_probability_float64'][key],np.float64)
        reference[key]=np.broadcast_to(np.log(p)-np.log1p(-p),(n,*shape))
    panel_writer,finish_panels=_direction_path_panel_writer(root)
    scores=evidence.direction_path_score_sums(model_output=own,direction_truth=ctx['direction_truth'],
        task_contract=ctx['direction_task'],fit_statistics=ds,fold_upper_ns=ctx['task']['fit_cutoff_ns'],
        reference_outputs={'own_INITIAL_F32':own,'frozen_TRAIN_F64':reference},chunk_rows=4096,panel_writer=panel_writer)
    _count(counts,'score_calls',3)
    full=_direction_path_full_objective(base_scores,scores,ds)
    saved=_publish_direction_path_npz(root,'INITIAL_PREDICTIONS.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):_count(counts,key)
    need(_state(model)==before and _outside(model)==outside,'DIRECTION_PATH_SCORE_PUBLICATION_BOOKENDS')
    return {'prediction':saved,'report_storage':finish_panels(),'base_joint50_metrics':base_scores,'direction_path_metrics':scores,'full6386_objective':full,
        'native20_projection':{'array_headers':{k:{'shape':[n,5],'dtype':projection_dtypes[k],'sha256':v.hexdigest()}for k,v in hashes.items()},
            'state_query_indices':list(model_owner.DIRECTION_PATH_NATIVE_STATE_INDICES),'hazard_query_indices':list(model_owner.DIRECTION_PATH_NATIVE_HAZARD_INDICES),
            'first_turn_is_full_preceding_hazard_CDF':True,'additional_training_observations':False,
            'all_projected_arrays_finite':True,'projection_is_not_F32_hazard_alias':True},
        'state_RNG_modes_preserved':True,'all_raw_published_arrays_finite':True,
        'actual_device_6386_outputs_match_factory_exactly':True,'factory_output_equality_required':True}


def execute_direction_path_initial(plan,binding,root,docs,counts):
    import torch
    from gx1.models.native_m5_low_adverse_mean_v1 import build_direction_path_model
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    ctx=_direction_path_context(plan,docs,counts);runtime=core.future_cuda_seed_and_runtime(plan)
    model=build_direction_path_model(input_normalization=ctx['normalization'],input_binding=ctx['input_binding'],
        architecture=plan['architecture'],task_contract=docs['task_contract'],target_certificate=docs['target_certificate'],
        fit_statistics=docs['fit_statistics'],direction_path_task_contract=docs['direction_path_task_contract'],
        direction_path_fit_statistics=docs['direction_path_fit_statistics'],device=torch.device('cuda:0'))
    _count(counts,'model_constructions');need(model.research_objective==plan['metadata']['model_contract'],'DIRECTION_PATH_FRESH_FACTORY_CONTRACT')
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':model.research_objective,
        'factory_state':_state(model),'outside':_outside(model),'optimizer_parameter_names':[k for k,_ in model.trainable_named_parameters()]}
    readout=_direction_path_readout(model,ctx,counts,root)
    capsule={'schema_version':DIRECTION_PATH_SCHEMA+'_factory_checkpoint','plan':binding,'model_function':DIRECTION_PATH_MODEL_FUNCTION,
        'model_contract':model.research_objective,'model_state':model.state_dict(),'rng_state':core.training_rng(),
        'named_modes':factory['factory_state']['modes'],'optimizer_parameter_names':factory['optimizer_parameter_names'],
        'optimizer_state':None,'scheduler_state':None,'optimizer_updates':0,'authority':factory['authority']}
    saved=core.publish_checkpoint(root/'INITIAL.pt',capsule);checked=torch.load(saved['path'],map_location='cpu',weights_only=True)
    need(core.state_sha(checked)==core.state_sha(capsule),'DIRECTION_PATH_INITIAL_DISK_TREE')
    model.load_state_dict(checked['model_state'],strict=True)
    need(_state(model)==factory['factory_state']and _outside(model)==factory['outside'],'DIRECTION_PATH_INITIAL_FACTORY_BOOKENDS')
    for key in('checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips','model_restores'):_count(counts,key)
    return {'factory':factory,'initial_checkpoint':saved,'readout':readout,'old_weights_loaded':False,'training_performed':False,'runtime':runtime}


def run_direction_path(path,sha256,*,preflight=False):
    need(type(_FIREWALL)is dict and _FIREWALL.get('denied_attempts')==0,'DIRECTION_PATH_NAMED_FIREWALL')
    bound=inspect_direction_path(path,sha256,admitted=not preflight);plan=bound['plan_value'];root=Path(bound['output_root'])
    proof=execution.require_direction_path_execution(path,sha256,plan['role'],bound_metadata=bound)
    if preflight:return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL','plan':bound['plan'],'execution':proof}
    root.mkdir();claim=base.publish_json(root,'CLAIM.json',{'plan':bound['plan'],'policy':bound['policy'],
        'role':plan['role'],'pid':os.getpid(),'observed_utc':datetime.now(timezone.utc).isoformat(),'execution':proof})
    counts=dict.fromkeys(plan['limits'],0);guard=bound['payload_guard'];guard['enabled']=True
    def timeout(_s,_f):raise TimeoutError('DIRECTION_PATH_DEADLINE_CONSUMED_NO_RELAUNCH')
    alarm=signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);started=time.monotonic()
    try:
        if plan['role']=='data':
            import torch
            from unittest.mock import patch
            def forbidden(*_a,**_k):raise RuntimeError('DIRECTION_PATH_DATA_NUMERICAL_MODEL_WORK_FORBIDDEN')
            need(not torch.cuda.is_initialized(),'DIRECTION_PATH_DATA_NO_CUDA')
            with patch.object(torch.nn.Module,'__init__',forbidden),patch.object(torch.optim.Optimizer,'__init__',forbidden),patch.object(torch.cuda,'_lazy_init',forbidden):
                report=execute_direction_path_data(plan,bound['documents'],root,counts,buffer_guard=guard)
            need(not torch.cuda.is_initialized(),'DIRECTION_PATH_DATA_CUDA_BOOKEND')
        else:report=execute_direction_path_initial(plan,bound['plan'],root,bound['documents'],counts)
        need(base.ref(base.POLICY)==bound['policy'],'DIRECTION_PATH_POLICY_BOOKEND');_dynamic_source(plan)
        need(base.ref(path)==bound['plan']and base.ref(plan['source_qualification']['path'])==plan['source_qualification'],'DIRECTION_PATH_PLAN_Q_BOOKEND')
        for key,ref in plan['inputs'].items():
            need(base.ref(ref['path'])==ref,'DIRECTION_PATH_INPUT_BOOKEND:'+key)
            if plan['role']=='data'and Path(ref['path']).suffix=='.npz':_count(counts,'NPZ_file_SHA_checks')
        need(base.ref(bound['documents']['scope_authorization']['design']['path'])==bound['documents']['scope_authorization']['design'],
            'DIRECTION_PATH_DESIGN_BOOKEND')
        need(counts==plan['limits'],'DIRECTION_PATH_EXACT_COUNTS')
        need(guard['physical_payload_opens']==plan['physical_io']['per_path_open_counts']
            and guard['denied_attempts']==_FIREWALL['denied_attempts']==0,'DIRECTION_PATH_EXACT_PHYSICAL_IO')
        need({p.name for p in root.iterdir()}==set(plan['output_names'])-{'RESULT.json','TERMINAL.json'},'DIRECTION_PATH_OUTPUT_INVENTORY')
        result=base.publish_json(root,'RESULT.json',{'schema_version':DIRECTION_PATH_SCHEMA+'_result','complete':True,
            'role':plan['role'],'plan':bound['plan'],'claim':claim,**report,'counts':counts,'elapsed_seconds':time.monotonic()-started,
            'execution':proof,'payload_guard':guard,'direction_io_firewall':_FIREWALL,'source_unchanged':True,
            'policy_unchanged':True,'all_input_bookends':True,'plan_unchanged':True,'source_qualification_unchanged':True,
            'scope_authorization':DIRECTION_PATH_SCOPE,'test_data_used':False,'SCORE_rows':0,'generalization_proven':False,'economic_edge_proven':False})
        terminal={'status':'COMPLETE','exit_code':0,'plan':bound['plan'],'claim':claim,'result':result,'source_unchanged':True,'test_data_used':False}
        base.publish_json(root,'TERMINAL.json',terminal);return terminal
    except BaseException as exc:
        base.publish_json(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':bound['plan'],'claim':claim,
            'counts':counts,'error_type':type(exc).__name__,'error':str(exc),'source_unchanged':None,'test_data_used':False})
        raise
    finally:guard['enabled']=False;signal.alarm(0);signal.signal(signal.SIGALRM,alarm)


_before_direction_path_inspect=inspect
_before_direction_path_run=run


def inspect(path,sha256,*,admitted):
    if Path(path).name in{v+'_PLAN.json'for v in execution.DIRECTION_PATH_TRAINING_NAMES.values()}:
        return _inspect_direction_path_training(path,sha256,admitted=admitted)
    if Path(path).name in{v+'_PLAN.json'for v in DIRECTION_PATH_NAMES.values()}:
        return inspect_direction_path(path,sha256,admitted=admitted)
    return _before_direction_path_inspect(path,sha256,admitted=admitted)


def run(path,sha256,*,preflight=False):
    if Path(path).name in{v+'_PLAN.json'for v in execution.DIRECTION_PATH_TRAINING_NAMES.values()}:
        return _run_training(path,sha256,preflight=preflight)
    if Path(path).name in{v+'_PLAN.json'for v in DIRECTION_PATH_NAMES.values()}:
        return run_direction_path(path,sha256,preflight=preflight)
    return _before_direction_path_run(path,sha256,preflight=preflight)



# Explicit direction-path optimizer consumers; numerical owners and old routes stay fixed.
def _direction_path_loss_context(model,ctx):
    return {**_joint_loss_context(model,ctx),'train_M':ctx['direction_statistics']['global_TRAIN_M'],
        'direction_path_task_contract':ctx['direction_task'],'direction_path_fit_statistics':ctx['direction_statistics']}


def _direction_path_batch_truth(ctx,take):
    return {key:value[take]for key,value in ctx['direction_truth'].items()}


def _direction_path_components(out,ctx,take):
    import torch
    from gx1.contracts.market_state_ta_integrated_objective_v1 import direction_path_loss
    device=out['activity_logits'].device
    return direction_path_loss(model_output=out,truth=_joint_batch_truth(ctx,take),
        target_atr=torch.as_tensor(ctx['target']['target_atr'][take].copy(),device=device),
        target_known=torch.as_tensor(ctx['target']['target_mask'][take].copy(),device=device),
        direction_truth=_direction_path_batch_truth(ctx,take),**ctx['direction_loss_context'])


def _direction_path_step_sums(packet):
    path=packet['direction_path']
    return {'base_joint50':_joint_step_sums(packet['base_joint']),
        'direction_path':{**{key:float(path[key].detach())for key in('state_sum','hazard_sum','increment_sum')},
            'state_loss_sums':path['state_loss_sums'].detach().cpu().tolist(),
            'support_counts':{key:value.detach().cpu().tolist()for key,value in path['support_counts'].items()}},
        'observed_denominator':packet['observed_denominator'],'frozen_TRAIN_M':packet['frozen_TRAIN_M']}


def direction_path_training_initial_reference(arrays,*,task,direction_task,statistics,direction_statistics,rows):
    """Authenticate every saved TRAIN value, retain only actual measured F32 constants."""
    need(type(arrays)is dict and set(arrays)=={'issue_ns','source_rows',*JOINT_OUTPUT_KEYS,*DIRECTION_PATH_KEYS}
        and type(rows)is int and rows>0,'DIRECTION_PATH_AUTHENTIC_INITIAL13_KEYS')
    n=task['rows']
    for key in('issue_ns','source_rows'):
        value=arrays[key]
        need(value.dtype==np.int64 and value.shape==(n,)and np.all(np.diff(value)>0)
            and base.digest(value)==task[key+'_sha256']==direction_task[key+'_sha256'],'DIRECTION_PATH_INITIAL_TRAIN_AXIS:'+key)
    need(np.all(arrays['issue_ns']>=task['lower_ns'])and np.all(arrays['issue_ns']<task['fit_cutoff_ns']),
        'DIRECTION_PATH_INITIAL_TRAIN_ONLY')
    expected={key:np.asarray(statistics['state_factory_logits_float32'][label],np.float32)
        for key,label in zip(JOINT_OUTPUT_KEYS[:3],('A','C','S'))}
    expected['joint_path_mean_atr']=np.asarray(statistics['factory_decoded_mean_atr_float32'],np.float32)
    expected['joint_path_prediction_valid']=np.ones((5,7),bool)
    expected.update({key:np.asarray(direction_statistics['factory_logits_float32'][key],np.float32)for key in DIRECTION_PATH_KEYS})
    measured={};digests={}
    for key in JOINT_OUTPUT_KEYS+DIRECTION_PATH_KEYS:
        value=arrays[key];factory=expected[key]
        need(value.dtype==factory.dtype and value.shape==(n,*factory.shape),'DIRECTION_PATH_INITIAL_FACTORY_SHAPE:'+key)
        for left in range(0,n,96):
            block=value[left:left+96]
            need((block.dtype==bool or np.isfinite(block).all())and np.array_equal(block,np.broadcast_to(factory,block.shape)),
                'DIRECTION_PATH_INITIAL_ACTUAL_F32_CONSTANT:'+key)
        actual=value[0].copy();actual.flags.writeable=False
        measured[key]=np.broadcast_to(actual,(rows,*actual.shape));digests[key]=base.digest(actual)
    return measured,{'TRAIN_rows':n,'reference_rows':rows,'actual_archive_arrays':13,
        'TRAIN_issue_ns_sha256':base.digest(arrays['issue_ns']),'TRAIN_source_rows_sha256':base.digest(arrays['source_rows']),
        'actual_F32_constants_sha256':digests,'reference_origin':'authenticated_own_INITIAL_actual_device_F32_values_broadcast_to_TRAIN',
        'all_original_TRAIN_rows_and_constants_verified':True,'full_INITIAL_archive_retained':False,
        'CPU_reconstruction_used_as_REFERENCE':False,'trained_model_used_as_REFERENCE':False}


def _direction_path_training_context(plan,docs,counts):
    from gx1.audit import native_m5_full_direction_study_v1 as old
    ctx=_direction_path_context(plan,docs,counts);saved=docs['initial_result']['readout']['prediction']
    arrays=old.decode_npz(plan['inputs']['initial_prediction'],saved['array_headers'])
    _count(counts,'initial_prediction_archive_decodes');_count(counts,'initial_prediction_arrays_decoded',13)
    need(np.array_equal(arrays['issue_ns'],ctx['target']['issue_ns'])and np.array_equal(arrays['source_rows'],ctx['target']['source_rows']),
        'DIRECTION_PATH_INITIAL_REFERENCE_EXACT_CURRENT_TRAIN_AXIS')
    initial,proof=direction_path_training_initial_reference(arrays,task=ctx['task'],direction_task=ctx['direction_task'],
        statistics=ctx['statistics'],direction_statistics=ctx['direction_statistics'],rows=ctx['rows'])
    del arrays
    return {**ctx,'direction_path':True,'initial_reference':initial,'initial_reference_authentication':proof}


def _direction_path_training_trajectory(plan,optimizer_parameter_names):
    spec=plan['metadata']['model_contract'];task=spec['direction_path_task_contract'];stats=spec['direction_path_fit_statistics']
    need(execution.is_direction_path_training(plan)and type(optimizer_parameter_names)is list and optimizer_parameter_names
        and all(type(value)is str for value in optimizer_parameter_names)and len(set(optimizer_parameter_names))==len(optimizer_parameter_names),
        'DIRECTION_PATH_TRAJECTORY_PARAMETER_NAMES')
    keys=('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics',
        'direction_path_task_contract','direction_path_target_certificate','direction_path_fit_statistics','direction_path_target_arrays',
        'initial_plan','initial_result','initial_terminal','initial_prediction')
    return {'schema_version':execution.DIRECTION_PATH_TRAINING_SCHEMA+'_trajectory','model_function':DIRECTION_PATH_MODEL_FUNCTION,
        'model_contract':spec,'recipe':plan['recipe'],'schedule':_direction_path_training_schedule(plan),
        'optimizer_parameter_names':list(optimizer_parameter_names),'runtime_compatibility':{key:plan['metadata']['runtime'][key]for key in('library_versions','gpu')},
        'source_owners':plan['source_owners'],'data_refs':{key:plan['inputs'][key]for key in keys},
        'TRAIN_issue_ns_sha256':task['issue_ns_sha256'],'TRAIN_source_rows_sha256':task['source_rows_sha256'],
        'frozen_TRAIN_M':stats['global_TRAIN_M'],'direction_path_prior_fit_status':stats['prior_fit_status'],
        'raw_scalar_outputs':6386,'native20_additional_training_observations':False}


def _direction_path_probe_indices(ctx):
    """At most B96 genuine diagnostic rows; never an optimizer visitation schedule."""
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _joint_state_path_masks
    truth=ctx['direction_truth'];ak,a,dk,u=(truth[key]for key in('state_activity_known','state_activity','state_direction_known','state_up'))
    cohorts={};timeframes=ctx['task']['timeframes']
    for key,mask in zip(DIRECTION_PATH_KEYS[:3],(ak,ak&~a&dk,ak&a&dk)):
        for j,tf in enumerate(timeframes):cohorts[key+':'+tf]=mask[:,j].any(axis=1)
    for j,tf in enumerate(timeframes):
        cohorts['direction_only:'+tf]=(dk[:,j]&~ak[:,j]).any(axis=1)
        cohorts['hazard_risk:'+tf]=truth['issue_direction_known'][:,j]&(truth['risk_known_through_ns'][:,j]>=truth['issue_ns']+300_000_000_000)
        cohorts['first_event:'+tf]=truth['first_event_observed'][:,j]
    known,sign=truth['increment_known'],truth['increment_sign']
    for label,mask in(('known',known),('nonzero',known&(sign!=0)),('down',known&(sign<0)),('neutral',known&(sign==0)),('up',known&(sign>0))):
        cohorts['increment:'+label]=mask.any(axis=1)
    masks=_joint_state_path_masks(ctx['target']['state_truth'],rows=ctx['rows'],fold_upper_ns=ctx['task']['fit_cutoff_ns'],
        observation_contracts=ctx['task']['observation_contracts'],observation_role='TRAIN')
    for key in('A','C','S'):
        for j,tf in enumerate(timeframes):cohorts['base_'+key+':'+tf]=masks[key][:,j]
    for j,tf in enumerate(timeframes):
        for k in range(7):cohorts['base_path:'+tf+':'+str(k)]=ctx['target']['target_mask'][:,j,k]
    selected=set();unsupported=[]
    for label,mask in cohorts.items():
        where=np.flatnonzero(mask)
        if len(where):selected.add(int(where[0]))
        else:unsupported.append(label)
    need(len(selected)<=96,'DIRECTION_PATH_DIAGNOSTIC_ROOT_COHORT_BOUND')
    for row in range(ctx['rows']):
        if len(selected)>=min(96,ctx['rows']):break
        selected.add(row)
    return np.asarray(sorted(selected),np.int64),unsupported


def _direction_path_direct_oracle(model_output,direction_truth,*,fold_upper_ns,scale):
    """Independent F64 derivatives of coarsened state, hazard risk and raw ternary sign."""
    import torch
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _direction_path_truth
    from gx1.contracts.market_state_native_m5_targets_v1 import direction_path_hazard_truth
    logits=[model_output[key].detach().to(torch.float64)for key in DIRECTION_PATH_KEYS];device=logits[0].device
    ak,active,dk,up=(torch.as_tensor(value,device=device)for value in _direction_path_truth(direction_truth,rows=len(logits[0]),fold_upper_ns=fold_upper_ns))
    def residual(z,label):return torch.where(label,-torch.sigmoid(-z),torch.sigmoid(z))
    both=ak&dk;only_d=dk&~ak;values=[torch.zeros_like(value)for value in logits]
    values[0][ak]=residual(logits[0],active)[ak]
    values[1][both&~active]=residual(logits[1],up)[both&~active]
    values[2][both&active]=residual(logits[2],up)[both&active]
    signed=torch.where(up,1.,-1.);f=torch.nn.functional.logsigmoid
    lq=f(-logits[0])+f(signed*logits[1]);ls=f(logits[0])+f(signed*logits[2]);normal=torch.logaddexp(lq,ls)
    quiet,act=torch.exp(lq-normal),torch.exp(ls-normal)
    values[0][only_d]=(torch.sigmoid(logits[0])-act)[only_d]
    values[1][only_d]=(quiet*residual(logits[1],up))[only_d]
    values[2][only_d]=(act*residual(logits[2],up))[only_d]
    hazard=direction_path_hazard_truth(direction_truth)
    risk,event=(torch.as_tensor(hazard[key],device=device)for key in('hazard_risk','hazard_event'))
    values[3][risk]=residual(logits[3],event)[risk]
    known=torch.as_tensor(direction_truth['increment_known'],device=device);sign=torch.as_tensor(direction_truth['increment_sign'],device=device)
    nonzero=known&(sign!=0);values[4][known]=residual(logits[4],sign!=0)[known]
    values[5][nonzero]=residual(logits[5],sign>0)[nonzero]
    masks=(ak|dk,(both&~active)|only_d,(both&active)|only_d,risk,known,nonzero)
    return [value*scale for value in values],masks


def _direction_path_gradient_probe(model,optimizer,ctx,counts):
    import torch
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _joint_state_path_masks
    before,outside=_state(model),_outside(model);opt=core.state_sha(optimizer.state_dict());take,unsupported=_direction_path_probe_indices(ctx)
    keys=JOINT_OUTPUT_KEYS[:4]+DIRECTION_PATH_KEYS
    try:
        model.eval();optimizer.zero_grad(set_to_none=True);out=_forward(model,ctx,take,counts);packet=_direction_path_components(out,ctx,take)
        need(packet['loss']is not None,'DIRECTION_PATH_GENUINE_DIAGNOSTIC_SUPPORTED')
        direct=torch.autograd.grad(packet['loss'],tuple(out[key]for key in keys),retain_graph=True);_count(counts,'direct_loss_autograd_calls')
        truth=_joint_batch_truth(ctx,take);device=out[keys[0]].device
        masks=_joint_state_path_masks(truth,rows=len(take),fold_upper_ns=ctx['task']['fit_cutoff_ns'],
            observation_contracts=ctx['task']['observation_contracts'],observation_role='TRAIN')
        known=[torch.as_tensor(masks[key],device=device)for key in('A','C','S')]
        known.append(torch.as_tensor(ctx['target']['target_mask'][take].copy(),device=device))
        scale=(ctx['rows']/96)/ctx['direction_statistics']['global_TRAIN_M'];oracle=[]
        for key,label,mask in zip(keys[:3],('activity','side_known','side_up'),known[:3]):
            value=torch.zeros_like(out[key],dtype=torch.float64);z=out[key].detach().to(torch.float64);y=torch.as_tensor(truth[label],device=device).bool()
            value[mask]=torch.where(y,-torch.sigmoid(-z),torch.sigmoid(z))[mask]*scale;oracle.append(value)
        value=torch.zeros_like(out[keys[3]],dtype=torch.float64);mask=known[3]
        target=torch.as_tensor(ctx['target']['target_atr'][take].copy(),device=device);rms=ctx['direction_loss_context']['fit_rms_atr'].expand_as(value)
        value[mask]=2*(out[keys[3]][mask].detach().to(torch.float64)-target[mask])/rms[mask].square()*scale;oracle.append(value)
        extra,extra_masks=_direction_path_direct_oracle(out,_direction_path_batch_truth(ctx,take),fold_upper_ns=ctx['task']['fit_cutoff_ns'],scale=scale)
        oracle+=extra;known+=list(extra_masks);comparisons=[]
        for key,gradient,expected,mask in zip(keys,direct,oracle,known):
            difference=(gradient.to(torch.float64)-expected).abs();bound=8*torch.finfo(torch.float32).eps*expected.abs().clamp_min(scale)
            need(bool(torch.isfinite(gradient).all())and bool((gradient[~mask]==0).all()),'DIRECTION_PATH_FINITE_OFFMASK_DIRECT_GRADIENT:'+key)
            need(bool(torch.isfinite(expected).all())and bool((difference<=bound).all()),'DIRECTION_PATH_F64_DIRECT_DERIVATIVE_ORACLE:'+key)
            comparisons.append({'output':key,'maximum_absolute_error':float(difference.max()),'maximum_absolute_roundoff_bound':float(bound.max()),
                'within_F32_roundoff_bound':True,'expected_nonzero_cells':int(torch.count_nonzero(expected))})
        packet['loss'].backward();_count(counts,'backward_calls');witness=old._qualification_gradient_witness(model)
        need(witness['encoder_data_gradient_L2']>0,'DIRECTION_PATH_POSITIVE_ENCODER_CONTACT_AFTER_HEAD_UPDATES')
        def norm(layer):
            gradient=layer.weight.grad
            return torch.zeros(layer.out_features,dtype=torch.float64,device=layer.weight.device)if gradient is None else gradient.to(torch.float64).square().sum(dim=1)
        groups={'A':model.readout.state.activity_heads,'C':model.readout.certification,'S':model.readout.state.side_heads,'path_q':model.readout.path,
            **{key:model.readout.direction_path_state_heads[key]for key in DIRECTION_PATH_KEYS[:3]},
            DIRECTION_PATH_KEYS[3]:model.readout.direction_path_hazard_heads}
        norms={key:torch.stack([norm(group[tf])for tf in ctx['task']['timeframes']])for key,group in groups.items()}
        norms.update({key:norm(model.readout.direction_path_increment_heads[key])for key in DIRECTION_PATH_KEYS[4:]})
        need(all(bool(torch.isfinite(value).all())for value in norms.values()),'DIRECTION_PATH_FINITE_ALL10_HEAD_GROUP_GRADIENTS')
        report={'probe_has_risk':True,'direct_output_order':list(keys),'direct_gradients_materialized':[True]*10,
            'nonzero_direct_gradient_counts':{key:(value!=0).sum(dim=0).cpu().tolist()for key,value in zip(keys,direct)},
            'readout_weight_gradient_norm2':{key:value.cpu().tolist()for key,value in norms.items()},'F64_derivative_oracle':comparisons,
            **_direction_path_step_sums(packet),'parameter_gradient_witness':witness,'all_direct_gradients_finite':True,'outside_support_direct_gradients_zero':True,
            'future_mask_as_model_input':False,'diagnostic_cohort_not_training_visit_order':True,'diagnostic_TRAIN_rows':take.tolist(),
            'diagnostic_issue_ns_sha256':base.digest(ctx['target']['issue_ns'][take]),'unsupported_diagnostic_cohorts':unsupported,
            'direction_path_prior_fit_status':ctx['direction_statistics']['prior_fit_status'],'D_only_mixture_derivative_includes_all3_state_logits':True,
            'zero_residual_or_latent_derivative_not_missing_support':True,'per_root_TF_or_latent_nonzero_required':False,
            'unsupported_prior_reference_is_not_learned':True,'native20_additional_training_observations':False}
    finally:
        optimizer.zero_grad(set_to_none=True)
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(_state(model)==before and _outside(model)==outside and core.state_sha(optimizer.state_dict())==opt,'DIRECTION_PATH_PROBE_NONMUTATION')
    _count(counts,'gradient_probe_calls');return report


def _direction_path_preserved_score_equal(observed,preserved):
    """Replay every preserved field; CPU chunk reduction permits only F64 rounding.

    Additional diagnostic keys do not alter the authentic INITIAL result. Raw
    thirteen-field INITIAL arrays remain bitexact-authenticated separately.
    """
    import math
    if type(preserved)is dict:
        return type(observed)is dict and all(key in observed and
            _direction_path_preserved_score_equal(observed[key],value)for key,value in preserved.items())
    if type(preserved)is list:
        return type(observed)is list and len(observed)==len(preserved)and all(
            _direction_path_preserved_score_equal(a,b)for a,b in zip(observed,preserved))
    if type(preserved)is float:
        return type(observed)is float and math.isfinite(observed)and math.isfinite(preserved)and math.isclose(
            observed,preserved,rel_tol=5e-12,abs_tol=1e-10)
    return type(observed)is type(preserved)and observed==preserved


def _direction_path_trained_readout(model,ctx,counts,root,initial,initial_ref):
    import torch,hashlib
    from gx1.models import native_m5_low_adverse_mean_v1 as model_owner
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.audit import native_ta_feature_evidence_v1 as evidence
    n=ctx['rows'];target=ctx['target'];before,outside=_state(model),_outside(model)
    shapes=_direction_path_shapes()
    prediction={'issue_ns':target['issue_ns'],'source_rows':target['source_rows'],**{key:np.empty((n,5),np.float32)for key in JOINT_OUTPUT_KEYS[:3]},
        'joint_path_mean_atr':np.empty((n,5,7),np.float32),'joint_path_prediction_valid':np.empty((n,5,7),bool),
        **{key:np.empty((n,*shape),np.float32)for key,shape in zip(DIRECTION_PATH_KEYS,shapes)}}
    hashes={key:hashlib.sha256()for key in DYNAMIC_KEYS};projection_dtypes={}
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,96):
                take=np.arange(left,min(left+96,n),dtype=np.int64);out=_forward(model,ctx,take,counts)
                for key in JOINT_OUTPUT_KEYS+DIRECTION_PATH_KEYS:prediction[key][take]=out[key].cpu().numpy()
                projection=model_owner.native_direction_path_projection(out,chunk_rows=96);_count(counts,'native_projection_calls')
                for key,value in projection.items():
                    array=value.cpu().numpy();need(np.isfinite(array).all(),'DIRECTION_PATH_TRAIN_FINITE_NATIVE20_VIEW')
                    hashes[key].update(np.ascontiguousarray(array).tobytes());projection_dtypes[key]=array.dtype.str
    finally:
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(_state(model)==before and _outside(model)==outside,'DIRECTION_PATH_TRAIN_READOUT_NONMUTATION')
    base_scores=_dynamic_base_scores(prediction,ctx);ds=ctx['direction_statistics'];reference={}
    for key,shape in zip(DIRECTION_PATH_KEYS,shapes):
        probability=np.asarray(ds['prior_probability_float64'][key],np.float64)
        reference[key]=np.broadcast_to(np.log(probability)-np.log1p(-probability),(n,*shape))
    panel_writer,finish_panels=_direction_path_panel_writer(root,initial)
    scores=evidence.direction_path_score_sums(model_output={key:prediction[key]for key in DIRECTION_PATH_KEYS},direction_truth=ctx['direction_truth'],
        task_contract=ctx['direction_task'],fit_statistics=ds,fold_upper_ns=ctx['task']['fit_cutoff_ns'],
        reference_outputs={'own_INITIAL_F32':{key:ctx['initial_reference'][key]for key in DIRECTION_PATH_KEYS},'frozen_TRAIN_F64':reference},chunk_rows=4096,panel_writer=panel_writer)
    need(base_scores['references']['own_INITIAL_F32']==initial['readout']['base_joint50_metrics']['references']['model_F32']
        and _direction_path_preserved_score_equal(scores['references']['own_INITIAL_F32']['new_objective'],initial['readout']['direction_path_metrics']['references']['model']['new_objective']),
        'DIRECTION_PATH_AUTHENTIC_INITIAL_SAME_FULL_TRAIN_REFERENCE')
    full=_direction_path_full_objective(base_scores,scores,ds);_count(counts,'score_calls',4)
    saved=_publish_direction_path_npz(root,'TRAIN_FINAL.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):_count(counts,key)
    need(_state(model)==before and _outside(model)==outside,'DIRECTION_PATH_TRAIN_SCORE_BOOKENDS')
    return {'prediction':saved,'report_storage':finish_panels(),'base_joint50_metrics':base_scores,'direction_path_metrics':scores,'full6386_objective':full,
        'own_INITIAL_result':initial_ref,'own_INITIAL_prediction':initial['readout']['prediction']['arrays'],
        'initial_reference_authentication':ctx['initial_reference_authentication'],'state_RNG_modes_preserved':True,
        'all_raw_published_arrays_finite':True,'factory_output_equality_required':False,'all_TRAIN_issues_scored':True,
        'frozen_TRAIN_M':ds['global_TRAIN_M'],'direction_path_prior_fit_status':ds['prior_fit_status'],
        'unsupported_prior_reference_is_not_learned':True,'generalization_or_economic_edge_proven':False,
        'native20_projection':{'array_headers':{key:{'shape':[n,5],'dtype':projection_dtypes[key],'sha256':value.hexdigest()}for key,value in hashes.items()},
            'state_query_indices':list(model_owner.DIRECTION_PATH_NATIVE_STATE_INDICES),'hazard_query_indices':list(model_owner.DIRECTION_PATH_NATIVE_HAZARD_INDICES),'first_turn_is_full_preceding_hazard_CDF':True,
            'additional_training_observations':False,'all_projected_arrays_finite':True,'projection_is_not_F32_hazard_alias':True}}





def _direction_path_training_metadata(plan,docs):
    """Reuse the sealed DATA/INITIAL contract with an explicit metadata-only view."""
    _direction_path_training_scope(plan,docs['scope_authorization'])
    need(plan['inputs']['data_scope_authorization']==DIRECTION_PATH_SCOPE,'DIRECTION_PATH_TRAINING_DATA_SCOPE')
    view={**plan,'role':'initial','inputs':{key:plan['inputs'][key]for key in DIRECTION_PATH_INITIAL_INPUTS}}
    view['inputs']['scope_authorization']=DIRECTION_PATH_SCOPE
    return _direction_path_metadata(view,{**docs,'scope_authorization':docs['data_scope_authorization']})


def _direction_path_training_scope(plan,scope):
    need(plan['inputs']['scope_authorization']==execution.DIRECTION_PATH_TRAINING_SCOPE
        and scope['schema']==execution.DIRECTION_PATH_TRAINING_SCHEMA and scope['model_function']==execution.DIRECTION_PATH_MODEL_FUNCTION
        and scope['roles']==['warm','cold','scientific']and scope['names']==execution.DIRECTION_PATH_TRAINING_NAMES
        and scope['data_scope_authorization']==DIRECTION_PATH_SCOPE and scope['source_preparation_authorized']is True
        and all(scope[k]is False for k in('execution_authorized','genuine_payload_reads_authorized','genuine_native_model_or_optimizer_work_authorized',
            'training_authorized','TEST_authorized'))and scope['recipe']==plan['recipe']and scope['architecture']==plan['architecture']
        and all(type(v)is str and plan['source_owners'].get(k)==v for k,v in scope['immutable_math_owners'].items()),
        'DIRECTION_PATH_TRAINING_EXPLICIT_SOURCE_SCOPE')
    need({'gx1/audit/native_future_state_training_v1.py','gx1/audit/qualify_native_m5_full_gc_direction_v1.py'}<=set(plan['source_owners']),
        'DIRECTION_PATH_TRAINING_FULL10_OWNERS')


def _direction_path_training_schedule(plan):
    support=plan['metadata']['batch_support'];b=support['batches'];technical=plan['role']in('warm','cold')
    order=[0,b-1]if technical else list(range(b))
    need(execution.is_direction_path_training(plan)and plan['recipe']==execution.RECIPE,'DIRECTION_PATH_TRAINING_FIXED_RECIPE')
    return {'batch_rows':96,'batches_per_pass':b,'tail_rows':support['tail_rows'],'logical_batches':len(order),
        'update_flags':[support['any_known_by_batch'][i]for i in order],'passes':1,
        'qualification_batch_order':order if technical else[],
        'scope':'first_and_last_whole_issue_batches_NOT_scientific_prefix'if technical else'one_complete_chronological_full_TRAIN_pass'}


def _direction_path_training_gate(policy,plan,binding,*,admitted):
    role=plan['role'];need(execution.is_direction_path_training(plan)
        and all(policy.get(k)is(admitted if k in('training_enabled','native_training_enabled')else False)for k in FLAGS),
        'DIRECTION_PATH_TRAINING_ROLE_GLOBAL_FLAGS')
    work=policy['current_work']['direction_low_adverse_work'];node=work['direction_path_work']['training_campaign']
    gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get(role,{})
    need(node['scope_authorization']==execution.DIRECTION_PATH_TRAINING_SCOPE and node['source_preparation_authorized']is True
        and job.get('stage')==plan['stage']and job.get('plan')==binding
        and node.get('source_qualification')==gate.get('source_qualification')==plan['source_qualification'],'DIRECTION_PATH_TRAINING_SCOPE_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')and gate.get('plan')==binding
        and gate.get('execution_authorized')is admitted and gate.get('training_authorized')is admitted
        and gate.get('bounded_optimizer_updates_authorized')is(admitted and role in('warm','cold'))
        and gate.get('scientific_fit_authorized')is(admitted and role=='scientific')
        and all(gate.get(k)is False for k in('TEST_authorized','relaunch_authorized'))
        and all(type(gate.get(k))is int and gate[k]==v for k,v in
            {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),
        'DIRECTION_PATH_TRAINING_ONE_USE_GATE')
    q=base.read(plan['source_qualification'])
    need(q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q['scope_authorization']==execution.DIRECTION_PATH_TRAINING_SCOPE
        and q['source_commit']==plan['source_commit']and q['operator']==plan['operator']
        and q['source_owner_scopes'][execution.DIRECTION_PATH_TRAINING_SCHEMA]==plan['source_owners'],'DIRECTION_PATH_TRAINING_SOURCE_Q')
    if admitted:
        need(work.get('active_stage')==plan['stage']and work.get('active_plan')==binding and work.get('prepared_plan')is None
            and gate.get('SOURCE_backup_verified')is True,'DIRECTION_PATH_TRAINING_ACTIVE_SOURCE')
        required=[binding,plan['source_qualification'],plan['operator']]
        required += [v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json']
        required += [{'path':str(base.REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]
        required += _dynamic_receipt_refs(plan,base.read)
        previous._physical_backups({'SOURCE':gate['SOURCE_backup']},required)


def _direction_path_complete_training_parent(plan,docs,role,spec):
    prior,result,terminal=(docs[role+'_'+k]for k in('plan','result','terminal'));binding=plan['inputs'][role+'_plan']
    need(execution.is_direction_path_training(prior)and prior['name']==execution.DIRECTION_PATH_TRAINING_NAMES[role]
        and prior['role']==result['role']==role and prior['metadata']['model_contract']==spec
        and prior['recipe']==plan['recipe']and prior['architecture']==plan['architecture']and prior['source_owners']==plan['source_owners']
        and all(prior['inputs'][k]==plan['inputs'][k]for k in execution.DIRECTION_PATH_TRAINING_CORE_INPUTS)
        and result['schema_version']==execution.DIRECTION_PATH_TRAINING_SCHEMA+'_result'and result['complete']is True
        and result['factory']==docs['initial_result']['factory']and result['old_weights_loaded']is result['test_data_used']is False
        and result['training_performed']is True
        and all(result[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'))
        and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['source_unchanged']is True
        and terminal['test_data_used']is False and terminal['plan']==result['plan']==binding
        and terminal['claim']==result['claim']and terminal['result']==plan['inputs'][role+'_result']
        and result['counts']==prior['limits']==execution.direction_path_training_limits(role,plan['metadata']['batch_support'])
        and result['payload_guard']['denied_attempts']==result['direction_io_firewall']['denied_attempts']==0,
        'DIRECTION_PATH_COMPLETE_OWN_TRAINING_PARENT:'+role)
    need(result['trajectory']==_direction_path_training_trajectory(prior,result['factory']['optimizer_parameter_names']),
        'DIRECTION_PATH_PARENT_TRAJECTORY:'+role)
    return result


def _direction_path_training_prerequisites(plan,docs,spec):
    scope=docs['scope_authorization'];initial=docs['initial_result'];terminal=docs['initial_terminal'];ip=docs['initial_plan']
    same=DIRECTION_PATH_INITIAL_INPUTS-{'scope_authorization'}
    need(scope['model_contract_sha256']==spec['contract_sha256']and scope['own_INITIAL']=={
        'name':execution.DIRECTION_PATH_NAMES['initial'],'role':'initial','actual_references_required_at_plan_admission':True}
        and ip['schema_version']==execution.DIRECTION_PATH_SCHEMA and ip['name']==execution.DIRECTION_PATH_NAMES['initial']and ip['role']=='initial'
        and ip['model_function']==execution.DIRECTION_PATH_MODEL_FUNCTION and ip['inputs']['scope_authorization']==DIRECTION_PATH_SCOPE
        and ip['recipe']==plan['recipe']and ip['architecture']==plan['architecture']and ip['metadata']['model_contract']==spec
        and all(ip['inputs'][k]==plan['inputs'][k]for k in same),'DIRECTION_PATH_OWN6386_INITIAL_PLAN')
    need(all(ip['source_owners'].get(key)==plan['source_owners'].get(key)==value for key,value in scope['immutable_math_owners'].items()),
        'DIRECTION_PATH_INITIAL_UNCHANGED_FOUR_MATH_OWNERS')
    need(initial['complete']is True and initial['role']=='initial'and initial['plan']==plan['inputs']['initial_plan']
        and initial['training_performed']is initial['old_weights_loaded']is initial['test_data_used']is False
        and all(initial[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'))
        and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['source_unchanged']is True
        and terminal['test_data_used']is False and terminal['plan']==initial['plan']and terminal['claim']==initial['claim']
        and terminal['result']==plan['inputs']['initial_result']and initial['factory']['initial_only']is True
        and initial['factory']['authority']=='INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'and initial['factory']['model_contract']==spec
        and initial['readout']['actual_device_6386_outputs_match_factory_exactly']is initial['readout']['factory_output_equality_required']is True
        and initial['readout']['state_RNG_modes_preserved']is initial['readout']['all_raw_published_arrays_finite']is True
        and initial['counts']==ip['limits']and initial['counts']['NN_forwards']==3694
        and initial['counts']['forward_rows']==execution.TRAIN_ROWS and initial['counts']['optimizer_updates']==0,
        'DIRECTION_PATH_QUALIFIED6386_INITIAL_NO_WEIGHTS')
    saved=initial['readout']['prediction'];need(saved['arrays']==plan['inputs']['initial_prediction']
        and set(saved['array_headers'])=={'issue_ns','source_rows',*JOINT_OUTPUT_KEYS,*DIRECTION_PATH_KEYS}
        and saved['array_headers']['issue_ns']['sha256']==docs['task_contract']['issue_ns_sha256']
        and saved['array_headers']['source_rows']['sha256']==docs['task_contract']['source_rows_sha256'],
        'DIRECTION_PATH_AUTHENTIC_INITIAL_PREDICTION_HEADERS')
    need(plan['inputs']['data_result']==scope['data']['result']and plan['inputs']['data_terminal']==scope['data']['terminal'],
        'DIRECTION_PATH_TRAINING_QUALIFIED_DATA_REFS')
    required=[plan['inputs'][k]for k in('initial_plan','initial_result','initial_terminal','initial_prediction')]
    proofkeys={'trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores'}
    if plan['role']in('cold','scientific'):
        warm=_direction_path_complete_training_parent(plan,docs,'warm',spec);cr,rr=_dynamic_warm_receipts(plan,docs)
        need(set(warm['checkpoints'])=={'CURSOR001','REFERENCE_CURSOR002'}and cr['cursor']==1 and rr['cursor']==2
            and cr['plan']==rr['plan']==plan['inputs']['warm_plan']
            and cr['outside']==rr['outside']==initial['factory']['outside'],'DIRECTION_PATH_OWN_WARM_FULL10_ORIGIN')
        for receipt in(cr,rr):
            need(receipt['cursor_semantics']=='selected_qualification_batch_count_not_scientific_TRAIN_prefix'
                and receipt['selected_canonical_batches']==[0,3693]and set(receipt['proof'])==proofkeys,
                'DIRECTION_PATH_OWN_WARM_FULL10_PROOF')
        required += [plan['inputs'][k]for k in('warm_plan','warm_result','warm_terminal')]
        if plan['role']=='cold':
            need(plan['inputs']['warm_checkpoint']==cr['checkpoint'],'DIRECTION_PATH_COLD_EXACT_WARM_CHECKPOINT')
            required.append(plan['inputs']['warm_checkpoint'])
        else:
            cold=_direction_path_complete_training_parent(plan,docs,'cold',spec);cp=docs['cold_plan']
            need(cp['inputs']['warm_checkpoint']==cr['checkpoint']
                and all(cp['inputs'][k]==plan['inputs'][k]for k in('warm_plan','warm_result','warm_terminal'))
                and warm['trajectory']==cold['trajectory']and set(cold['checkpoints'])=={'REPLAYED_CURSOR002'},
                'DIRECTION_PATH_SCI_OWN_WARM_COLD_LINEAGE')
            slot=cold['checkpoints']['REPLAYED_CURSOR002'];actual=base.read(slot['receipt'])
            need(actual==slot['receipt_document']and actual['checkpoint']==slot['checkpoint']and actual['plan']==plan['inputs']['warm_plan']
                and actual['cursor']==2 and actual['proof']==rr['proof']and actual['outside']==rr['outside']
                and cold['restored_full10_proof']==cr['proof']and actual['parent_process']!=cr['parent_process']
                and cold['cold_parity']=={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True},
                'DIRECTION_PATH_SCI_FRESH_PROCESS_FULL10_PARITY')
            gradient=warm['gradient_contact']
            need(gradient['probe_has_risk']is gradient['all_direct_gradients_finite']is gradient['outside_support_direct_gradients_zero']is True
                and gradient['parameter_gradient_witness']['encoder_data_gradient_L2']>0
                and gradient['frozen_TRAIN_M']==docs['direction_path_fit_statistics']['global_TRAIN_M']==scope['global_TRAIN_M']
                and gradient['diagnostic_cohort_not_training_visit_order']is True
                and set(DIRECTION_PATH_KEYS)<=set(gradient['readout_weight_gradient_norm2']),
                'DIRECTION_PATH_SCI_GENUINE_DIAGNOSTIC_GRADIENT_CONTACT')
            required += [plan['inputs'][k]for k in('cold_plan','cold_result','cold_terminal')]
        required += _dynamic_receipt_refs(plan,base.read)
    return required


def _inspect_direction_path_training(path,sha256,*,admitted):
    from gx1.models import native_m5_low_adverse_mean_v1 as model
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    plan=execution.read_plan(path,sha256);facts=execution.direction_path_training_launch_facts(path,sha256);binding={'path':str(path),'sha256':sha256}
    guard=_dynamic_payload_guard(plan)
    need(Path.cwd().resolve()==base.REPO and base.git('branch','--show-current')=='work/gx1-current'
        and plan['source_commit']==base.git('rev-parse','HEAD'),'DIRECTION_PATH_TRAINING_CURRENT')
    dirty=set(base.git('diff','--name-only').splitlines())|set(base.git('diff','--cached','--name-only').splitlines())
    need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'DIRECTION_PATH_TRAINING_FROZEN_SOURCE');_dynamic_source(plan)
    docs={k:base.read(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'}
    task,cert,stats=_direction_path_training_metadata(plan,docs)
    spec=model.direction_path_contract(input_normalization=docs['normalization'],input_binding=docs['input_binding'],
        architecture=plan['architecture'],task_contract=task,target_certificate=cert,fit_statistics=stats,
        direction_path_task_contract=docs['direction_path_task_contract'],direction_path_fit_statistics=docs['direction_path_fit_statistics'])
    need(spec==plan['metadata']['model_contract'],'DIRECTION_PATH_TRAINING_MODEL_METADATA')
    required=[plan['inputs'][k]for k in('feature_archive','target_arrays','direction_path_target_arrays','recipe_reference',
        'data_result','data_terminal','data_qualification')]+_direction_path_training_prerequisites(plan,docs,spec)
    previous._physical_backups(plan['existing_input_physical_backup'],required)
    pref=base.ref(base.POLICY);_direction_path_training_gate(base.read(pref),plan,binding,admitted=admitted)
    import torch
    need(not torch.cuda.is_initialized()and guard['physical_payload_opens']=={},'DIRECTION_PATH_TRAINING_METADATA_NO_CUDA_OR_PAYLOAD')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':plan,'policy':pref,'output_root':facts['output_root'],'preflight':not admitted,
        'live_runtime':live,'payload_guard':guard,'documents':docs}


# PRICE_FACT_EXACT_STUDY_ROUTE: opt-in by exact unused plan identity only.
_before_price_fact_inspect=inspect
_before_price_fact_run=run
def inspect(path,sha256,*,admitted):
    from gx1.contracts import native_m5_price_fact_execution_v1 as price
    if Path(path).name in {name+'_PLAN.json'for name in price.DATA_INITIAL_NAMES.values()}or price.is_price_training(execution.read_plan(path,sha256))or price.is_price_scientific(execution.read_plan(path,sha256)):
        from gx1.audit.native_m5_price_fact_study_v1 import inspect as price_inspect
        return price_inspect(path,sha256,admitted=admitted)
    return _before_price_fact_inspect(path,sha256,admitted=admitted)

def run(path,sha256,*,preflight=False):
    from gx1.contracts import native_m5_price_fact_execution_v1 as price
    if Path(path).name in {name+'_PLAN.json'for name in price.DATA_INITIAL_NAMES.values()}or price.is_price_training(execution.read_plan(path,sha256))or price.is_price_scientific(execution.read_plan(path,sha256)):
        from gx1.audit.native_m5_price_fact_study_v1 import run as price_run
        return price_run(path,sha256,preflight=preflight)
    return _before_price_fact_run(path,sha256,preflight=preflight)


if __name__=='__main__':main()
