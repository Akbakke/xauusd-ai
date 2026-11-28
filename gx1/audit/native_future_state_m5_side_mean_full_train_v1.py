"""Fixed current-M5 full-context hooks; no launcher, admission or plan builder."""
from pathlib import Path
import copy
from gx1.audit import native_future_state_m5_side_mean_fit216_v1 as fit

cold=fit.cold;o=fit.o;core=fit.core;train=fit.train;need=fit.need;read=o.read;ref=o.ref
REPO=fit.REPO;E=o.E
SELF='gx1/audit/native_future_state_m5_side_mean_full_train_v1.py'
TEST='tests/test_native_m5_side_mean_full_train_v1.py'
DESIGN={'path':str(E/'V3_M5_SIDE_MEAN_FULL_TRAIN_SOURCE_DESIGN_20261128_001.json'),'sha256':'2e3e3e7c0be71e94d7c5abcf841111f982a7b456f62f1f4b82367d9e889f31e9'}
SCOPES=('technical_tail','main')
SCHEMA='gx1_native_v3_m5_side_mean_full_train_plan_v1'
LIMIT_KEYS=('CONTROL_VAL_TEST_rows','autograd_calls','backbone_forwards','backward_calls','checkpoint_loads','checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes','feature_cache_payload_loads','logit_archive_readbacks','logit_archive_writes','model_constructions','model_forwards','model_restores','normalization_fits','observer_records','optimizer_constructions','optimizer_steps','prior_fits','readout_forwards','scoring_forwards','skipped_batches','target_archive_loads','truth_fields_decoded')
outside_state=cold.outside_state;require_outside=cold.require_outside


def operation_limits(scope):
    need(type(scope)is str and scope in SCOPES,'M5_FULL_TYPED_SCOPE')
    n=3694 if scope=='main'else 2;e=1385 if scope=='main'else 0;c=17 if scope=='main'else 1
    result=dict.fromkeys(LIMIT_KEYS,0)
    result.update(model_constructions=1,optimizer_constructions=1,feature_cache_payload_loads=1,target_archive_loads=1,truth_fields_decoded=14,model_forwards=n+e,backbone_forwards=n+e,readout_forwards=n+e,backward_calls=n,optimizer_steps=n,observer_records=n,scoring_forwards=e)
    for key in('checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes'):result[key]=c
    result['logit_archive_writes']=result['logit_archive_readbacks']=int(scope=='main')
    return result


def require_admission(scope,plan,binding):
    """Metadata-only and fail closed before the engine can load its context."""
    need(type(scope)is str and scope in SCOPES and type(plan)is dict and plan.get('schema_version')==SCHEMA and plan.get('lane')==scope and plan.get('source_design')==DESIGN,'M5_FULL_PLAN_SCOPE')
    need(type(binding)is dict and set(binding)=={'path','sha256'}and type(binding['sha256'])is str and len(binding['sha256'])==64,'M5_FULL_PLAN_BINDING')
    path=Path(binding['path']);run_id=path.stem
    need(path==REPO/'configs/research'/(run_id+'.json')and run_id.startswith('NATIVE_V3_M5_SIDE_MEAN_FULL_')and all(c.isupper()or c.isdigit()or c=='_'for c in run_id)and plan.get('run_id')==run_id and plan.get('stage')==run_id.lower()and plan.get('output_root')==str(Path('/home/andre2/GX1_RUNS')/run_id)and read(binding)==plan,'M5_FULL_CANONICAL_BOUND_PLAN')
    policy_ref=ref(o.POLICY);policy=read(policy_ref);snapshot_path=E/(run_id+'_ADMITTED_POLICY.json')
    need(ref(snapshot_path)['sha256']==policy_ref['sha256']and read(ref(snapshot_path))==policy,'M5_FULL_EXACT_ADMITTED_SNAPSHOT')
    train.validate_training_flags(policy,main=scope=='main',admitted=True);need(policy.get('exit_training_and_evaluation_this_wave')is False,'M5_FULL_EXIT_CLOSED')
    gate=policy.get(plan['stage']);need(type(gate)is dict and gate.get('status')==('ADMITTED_EXACT_V3_M5_SIDE_MEAN_FULL_TRAIN'if scope=='main'else'ADMITTED_EXACT_V3_M5_SIDE_MEAN_FULL_TAIL')and gate.get('plan')==binding and gate.get('lane')==scope and gate.get('source_design')==DESIGN and type(gate.get('remaining_invocations'))is int and gate['remaining_invocations']==1 and all(gate.get(k)is True for k in('execution_authorized','training_authorized','optimizer_authorized'))and all(gate.get(k)is False for k in('relaunch_allowed','test_authorized','spending_authorized')),'M5_FULL_EXACT_ONE_USE_ADMISSION')
    if scope=='main':
        clearance=gate.get('known_by_use_data_clearance');need(type(clearance)is dict and set(clearance)=={'path','sha256'}and plan.get('known_by_use_data_clearance')==clearance,'M5_FULL_DATA_CLEARANCE_REF')
        proof=read(clearance);need(proof.get('status')=='PASS'and proof.get('known_by_use_qualified')is True and proof.get('data_scope_waiver_granted')is False and proof.get('physical_input_identity')==plan.get('physical_input_identity')and proof.get('source_snapshot')==plan['physical_metadata']['source_snapshot'],'M5_FULL_DATA_CLEARANCE_NOT_WAIVER')
    return policy_ref


def bind_engine(scope,plan,binding,live):
    policy_ref=require_admission(scope,plan,binding);design=read(DESIGN);parent_ref=design['basis']['full_INITIAL_plan'];parent=read(parent_ref)
    need(design['status']=='SOURCE_PREPARATION_ONLY_NO_LAUNCH_PLAN'and design['training_objective']==plan.get('training_objective')=='M5_side_mean'and plan.get('backbone_gradient_policy')is None and plan.get('model_contract')==parent['model_contract']==design['model_contract']and plan.get('physical_input_identity')==parent['physical_input_identity'],'M5_FULL_CURRENT_MODEL_IDENTITY')
    physical=copy.deepcopy(parent['physical_metadata']);physical['runtime']=copy.deepcopy(plan['metadata']['runtime'])
    need(plan.get('physical_metadata')==physical and plan.get('recipe')==parent['training_recipe']and plan['recipe']['train_batch_rows']==96 and plan['recipe']['eval_batch_rows']==256 and plan['recipe']['passes']==1 and plan['recipe']['checkpoint_every_optimizer_updates']==256 and plan['metadata'].get('target_contract')==physical['target_contract'],'M5_FULL_REAL_FULL_METADATA_RECIPE')
    core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    clock=read(design['basis']['full_clock_seal']);canonical=read(clock['qualified_clock_plan'])['schedule']
    need(train.seal({k:v for k,v in canonical.items()if k!='contract_sha256'})==canonical and canonical['rows']==354550 and canonical['logical_batches']==canonical['batches_per_pass']==3694 and canonical['batch_rows']==96 and canonical['drop_last']is False and canonical['shuffle']is False and len(clock['batches'])==3694 and all(type(x)is bool and x is True for x in canonical['update_flags'])and all(b['batch']==i and b['start']==i*96 and b['stop']==min((i+1)*96,354550)and b['rows']==b['stop']-b['start']and b['issue_ns_sha256']==canonical['batch_issue_ns_sha256'][i]and b['qualified_source_rows_sha256_reused']==canonical['batch_source_rows_sha256'][i]for i,b in enumerate(clock['batches'])),'M5_FULL_AUTHENTIC_FULL_CLOCK')
    indices=list(range(3694))if scope=='main'else[0,3693]
    expected=copy.deepcopy(canonical)
    if scope=='technical_tail':
        expected={k:copy.deepcopy(v)for k,v in canonical.items()if k not in('contract_sha256','batch_issue_ns_sha256','batch_source_rows_sha256','update_flags')};expected.update(schema_version='gx1_m5_full_tail_mechanics_schedule_v1',logical_batches=2,optimizer_updates=2,selected_full_batch_indices=indices,full_schedule_sha256=canonical['contract_sha256'])
        for key in('batch_issue_ns_sha256','batch_source_rows_sha256','update_flags'):expected[key]=[canonical[key][i]for i in indices]
        expected=train.seal(expected)
    need(plan.get('schedule')==expected and plan.get('limits')==operation_limits(scope)and all(type(n)is int for n in plan['limits'].values()),'M5_FULL_FIXED_SCHEDULE_AND_COUNTS')
    trajectory=plan['metadata']['trajectory'];need(train.seal({k:v for k,v in trajectory.items()if k!='contract_sha256'})==trajectory and all(trajectory.get(k)==v for k,v in {'source_design':DESIGN,'initial_plan':parent_ref,'schedule':expected,'recipe':plan['recipe'],'model_contract':plan['model_contract'],'physical_input_identity':plan['physical_input_identity'],'lane':scope}.items()),'M5_FULL_SEALED_TRAJECTORY')
    policy=read(policy_ref);closed=policy[parent['stage']];result=read(closed['result']);terminal=read(closed['terminal']);receipt_ref=result['report']['initial_checkpoint'];initial=read(receipt_ref);saved=read(result['report']['state_invariants'])
    need(closed['status']=='CLOSED_CONSUMED_COMPLETE'and closed['remaining_invocations']==0 and result['plan']==terminal['plan']==parent_ref and result['status']=='COMPLETE_V3_M5_SIDE_MEAN_INITIAL'and result['error']is None and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and all(result['bookends'].values())and saved['status']=='PASS'and saved['before']==saved['after']and all(saved['checks'].values())and initial==result['report']['initial_reference']and initial['plan']==parent_ref and initial['optimizer_updates']==0 and initial['initial_only']is True and initial['model_contract_sha256']==plan['model_contract']['contract_sha256']and initial['physical_input_identity']==plan['physical_input_identity']and plan.get('initial_reference')==initial,'M5_FULL_AUTHENTIC_OWN_FULL_INITIAL')
    full_score=result['report']['initial'];need(read(full_score)['rows']==354550 and plan.get('initial_score')==full_score and plan.get('whole_review_spec')==parent['inputs']['whole_review_spec'],'M5_FULL_WHOLE_REFERENCE_NOT_COHORT')
    return {'lane':scope,'plan':plan,'binding':binding,'live':live,'root':Path(plan['output_root']),'canonical_schedule':canonical,'full_batch_indices':indices,'physical_metadata':physical,'trajectory':trajectory,'initial_reference':initial,'saved_initial_outside':saved['before'],'scores':{'INITIAL':full_score},'schedule':expected,'steps':[],'boundaries':[],'checkpoint_receipts':[],'checkpoint_proofs':[],'eval_checks':[],'fresh':None,'observer':None,'actual_full_clock_validated':False,'report':None,'completed':False,'policy_at_binding':policy_ref}


def require_fresh(model,optimizer,state):
    if state['fresh']is not None:return state['fresh']
    fresh=outside_state(model);initial=state['initial_reference'];saved=state['saved_initial_outside'];plan=state['plan']
    need(model.research_objective==plan['model_contract']and model.training_objective=='M5_side_mean'and core.state_sha(model.state_dict())==initial['model_state_sha256']and core.state_sha(core.training_rng())==initial['rng_sha256']and not optimizer.state and len(fresh['named_modes'])==625 and len(fresh['nonpersistent_buffer_names'])==60 and all(fresh[k]==saved[k]for k in('named_modes','nonpersistent_buffer_names','nonpersistent_buffers_sha256','parameter_names_sha256','grad_none')),'M5_FULL_FRESH_FACTORY_NOT_CHECKPOINT_INITIALIZER');require_outside(fresh,fresh);state['fresh']=fresh
    from gx1.audit.native_future_state_step_observer_v1 import NativeFutureStateStepObserver
    state['observer']=NativeFutureStateStepObserver();return fresh


def step(*,model,optimizer,packet,plan,counts,logical_index,full_batch_index,state):
    need(state['actual_full_clock_validated']is True and type(logical_index)is int and logical_index==len(state['boundaries'])and full_batch_index==state['full_batch_indices'][logical_index],'M5_FULL_VALIDATE_ALL_BEFORE_SUBSET_STEP')
    fresh=require_fresh(model,optimizer,state);require_outside(fresh,outside_state(model));expected=min(96,354550-full_batch_index*96);need(len(packet['truth']['issue_ns'])==expected,'M5_FULL_ACTUAL_TAIL_ROWS');before=core.state_sha(core.training_rng());record=core.future_cuda_step(model,optimizer,packet,plan,counts,logical_index,observer=state['observer']);record['skip_update']=False
    record['full_clock_binding']={'logical_index':logical_index,'full_batch_index':full_batch_index,'rows':expected,'full_schedule_sha256':state['canonical_schedule']['contract_sha256'],'source_rows_sha256':state['canonical_schedule']['batch_source_rows_sha256'][full_batch_index],'issue_ns_sha256':state['canonical_schedule']['batch_issue_ns_sha256'][full_batch_index]};checks=require_outside(fresh,outside_state(model));after=core.state_sha(core.training_rng());need(after!=before and state['observer']._pending is None and len(state['observer'].reports)==logical_index+1,'M5_FULL_TRAIN_RNG_AND_OBSERVER');counts['observer_records']=len(state['observer'].reports)
    if state['lane']=='technical_tail'and logical_index==1:
        observed=state['observer'].reports[-1];support=read(DESIGN)['bounded_tail_mechanics']['tail_support'];tf=('M5','M15','H1','H4','D1')
        tail_checks={'actual_rows_22':observed['rows']==expected==22,'actual_support':record['support']['activity']==support['activity']and record['support']['side']==support['side']and observed['A_b']==support['A_b']==50,'M5_side_denominator_11':observed['per_tf']['M5']['side_bias_gradient_denominator']==support['M5_side_denominator']==11,'learned_readout_backbone_data_gradient_positive':record['backbone_data_gradient_l2']>0,'AdamW_all5_bias_slots_1_to_2':all(observed[phase][t]['AdamW']['status']=='OBSERVED'and observed[phase][t]['AdamW']['step']==n for phase,n in(('before_optimizer_step',1),('after_optimizer_step',2))for t in tf)}
        state['tail_mechanics_checks']=tail_checks;need(all(tail_checks.values()),'M5_FULL_ACTUAL_B22_LEARNED_TAIL_MECHANICS')
    state['boundaries'].append({'logical_index':logical_index,'full_batch_index':full_batch_index,'rows':expected,'outside_checks':checks,'RNG_before':before,'RNG_after':after,'full_clock_binding':record['full_clock_binding']});return record


def checkpoint(*,model,optimizer,make_checkpoint,cursor,name,root,counts,binding,state):
    need(state['actual_full_clock_validated']is True and Path(root)==state['root']and binding==state['binding']and type(cursor)is int and cursor==len(state['steps']),'M5_FULL_CHECKPOINT_SCOPE')
    allowed=({'INITIAL.pt':0,'PRE_EVAL3694.pt':3694,'FINAL3694.pt':3694,**{'UPDATE%06d.pt'%i:i for i in range(256,3694,256)}}if state['lane']=='main'else{'POST_TAIL002.pt':2})
    need(allowed.get(name)==cursor and all(read(r)['checkpoint']['path']!=str(Path(root)/name)for r in state['checkpoint_receipts']),'M5_FULL_FIXED_CHECKPOINT_NAMES')
    require_fresh(model,optimizer,state);state['make_checkpoint']=make_checkpoint;before=train.checkpoint_proof(make_checkpoint(cursor));outside_before=outside_state(model);require_outside(state['fresh'],outside_before);receipt=None;error=None
    try:receipt=o.development_checkpoint(root,name,make_checkpoint(cursor),counts,binding)
    except BaseException as exc:error=exc
    after=train.checkpoint_proof(make_checkpoint(cursor));outside_after=outside_state(model);checks={'full10_before_after_IO':before==after,'outside_before_after_IO':outside_before==outside_after,'grad_none':outside_after['grad_none']};proof={'checkpoint_name':name,'cursor':cursor,'before':before,'after':after,'outside_before':outside_before,'outside_after':outside_after,'checks':checks,'receipt':receipt,'error':None if error is None else type(error).__name__+':'+str(error)}
    try:proof_ref=o.development_publish(root,Path(name).stem+'_STATE_PROOF.json',proof)
    except BaseException:
        if error is not None:raise error
        raise
    state['checkpoint_proofs'].append(proof_ref)
    if receipt is not None:state['checkpoint_receipts'].append(receipt)
    if error is not None:raise error
    need(all(checks.values()),'M5_FULL_CHECKPOINT_IO_MUTATION');return receipt


def score_final(*,model,optimizer,context,plan,root,counts,make_checkpoint,cursor,state):
    need(state['lane']=='main'and cursor==3694 and len(state['steps'])==3694 and len(state['boundaries'])==3694 and len(state['observer'].reports)==3694 and read(state['checkpoint_receipts'][-1])['checkpoint']['path']==str(Path(root)/'PRE_EVAL3694.pt'),'M5_FULL_EAGER_PRE_EVAL_REQUIRED')
    from gx1.audit import native_all_tf_provider_hlc_review_v3 as review
    state['allocator_boundary']=train.release_phase_allocator_cache(model,optimizer,label='CURRENT_M5_FULL_TRAIN_TO_FINAL_EVAL')
    before=train.checkpoint_proof(make_checkpoint(cursor));outside_before=outside_state(model);require_outside(state['fresh'],outside_before);expected={'named_modes':outside_before['named_modes'],'nonpersistent_buffers_sha256':outside_before['nonpersistent_buffers_sha256'],'RNG_sha256':before['rng_state'],'model_state_sha256':before['model_state']};persistent=set(model.state_dict());start=counts['model_forwards']
    def progress(event):
        need(event['batch_cursor']==len(state['eval_checks'])+1 and event['batch_count']==1385 and event['rows_total']==354550,'M5_FULL_EVAL_CANONICAL_PROGRESS');
        try:checks=cold.initial_owner.forward_state_checks(model,expected,persistent,check_model=event['batch_cursor']==1385)
        except BaseException as exc:
            state['eval_checks'].append({'precleanup_pass':False});state['eval_failure']={'batch_cursor':event['batch_cursor'],'error':type(exc).__name__+':'+str(exc),'RNG_before_owner_cleanup':core.state_sha(core.training_rng())};raise
        state['eval_checks'].append(checks)
    score,outputs=o.adapter.score_final(model,context,batch_rows=256,device='cuda',progress_callback=progress);counts['scoring_forwards']=counts['model_forwards']-start;after=train.checkpoint_proof(make_checkpoint(cursor));outside_after=outside_state(model);state['eval_invariants']={'before':before,'after':after,'outside_before':outside_before,'outside_after':outside_after,'scores_map_before_FINAL':copy.deepcopy(state['scores']),'forward_checks':list(state['eval_checks'])}
    need(before==after and outside_before==outside_after and counts['scoring_forwards']==1385 and len(state['eval_checks'])==1385 and all(all(x.values())for x in state['eval_checks'])and score['rows']==354550 and score['batch_count']==1385 and score['batches'][-1]['rows']==246,'M5_FULL_EVAL_ALL10_BEFORE_SCORE_MAP')
    spec=read(plan['whole_review_spec']);quality=review.review_outputs(context=context,outputs=outputs,spec=spec,references=spec['references'],expect_initial=False);logits=o.development_logits(root,'FINAL3694',context['truth']['issue_ns'],outputs,counts);score_ref=o.development_publish(root,'FINAL3694_SCORE.json',{'actual_phase':'FINAL3694','training_objective':'M5_side_mean','model_contract_sha256':plan['model_contract']['contract_sha256'],'legacy_statistical_spec':plan['whole_review_spec'],'numeric_owner_scope':score['score_scope'],**{k:v for k,v in score.items()if k!='score_scope'},'score_scope':'actual_current_M5_side_mean_full_TRAIN_final_not_generalization_or_edge','review':quality,'logits':logits});state['scores']['FINAL3694']=score_ref
    final=checkpoint(model=model,optimizer=optimizer,make_checkpoint=make_checkpoint,cursor=cursor,name='FINAL3694.pt',root=root,counts=counts,binding=state['binding'],state=state);state['report']={'counts':dict(counts),'full_TRAIN_rows':354550,'logical_batches':3694,'actual_optimizer_updates':counts['optimizer_steps'],'passes':1,'checkpoint_receipts':state['checkpoint_receipts'],'final_checkpoint_receipt':final,'whole_FINAL_score':score_ref,'final_score':score_ref,'final_logits':logits,'TRAIN_side_fit_status':quality['candidate_TRAIN_comparison_verdict'],'initial_reference':state['initial_reference'],'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN','technical_weights_never_MAIN_initializer':False};return state['report']


def finish(*,model,optimizer,counts,completed,error,state):
    """Durable partial-state evidence only; never restore model/optimizer/modes/RNG."""
    observations=None;final=None;proof=None;checks={'completed':completed is True,'no_error':error is None,'all_actual_full_clock_hashes_checked':state['actual_full_clock_validated']is True};observer=state.get('observer');reports=[]if observer is None else observer.reports
    observations=o.development_publish(state['root'],'OBSERVATIONS.json',{'reports':reports,'pending_observation':observer is not None and observer._pending is not None,'logical_full_batch_indices':state['full_batch_indices'][:len(reports)],'new_diagnostic_forwards':0,'technical_only':state['lane']=='technical_tail'})
    if model is not None:
        final=outside_state(model);fresh=state.get('fresh');checks.update({'outside_'+k:fresh is not None and fresh[k]==final[k]for k in final});checks['grad_none']=final['grad_none']
    maker=state.get('make_checkpoint')
    if maker is not None and optimizer is not None:proof=train.checkpoint_proof(maker(len(state['steps'])))
    required=len(state['full_batch_indices']);checks.update(exact_counts=counts==state['plan']['limits'],all_steps=len(state['steps'])==len(state['boundaries'])==len(reports)==required,all_step_checks=len(state['boundaries'])==required and all(all(b['outside_checks'].values())for b in state['boundaries']),all_checkpoint_IO_checks=len(state['checkpoint_proofs'])==operation_limits(state['lane'])['checkpoint_writes']and all(all(read(r)['checks'].values())for r in state['checkpoint_proofs']))
    if state['lane']=='technical_tail':checks['actual_B22_tail_mechanics']=bool(state.get('tail_mechanics_checks'))and all(state['tail_mechanics_checks'].values())
    if state['lane']=='main':checks['full_EVAL_before_cleanup']=len(state['eval_checks'])==1385 and all(all(x.values())for x in state['eval_checks'])and state.get('eval_invariants',{}).get('before')==state.get('eval_invariants',{}).get('after')
    state_ref=o.development_publish(state['root'],'STATE_INVARIANTS.json',{'status':'PASS'if all(checks.values())else'FAILED_CONSUMED','checks':checks,'fresh':state.get('fresh'),'final':final,'full_final_state_proof':proof,'checkpoint_IO_proofs':state['checkpoint_proofs'],'checkpoint_receipts':state['checkpoint_receipts'],'step_boundaries':state['boundaries'],'tail_mechanics_checks':state.get('tail_mechanics_checks'),'eval_invariants':state.get('eval_invariants'),'eval_failure':state.get('eval_failure'),'allocator_boundary':state.get('allocator_boundary'),'observations':observations,'counts':counts,'error':None if error is None else type(error).__name__+':'+str(error),'model_optimizer_modes_RNG_reloaded_as_cleanup':False,'technical_weights_never_MAIN_initializer':state['lane']=='technical_tail'})
    state.update(completed=all(checks.values()),state_invariants=state_ref,observations=observations)
    if state.get('report')is not None:state['report'].update(state_invariants=state_ref,observations=observations,full_final_state_proof=proof)
    if error is None:need(all(checks.values()),'M5_FULL_FINAL_STATE')
    return state_ref
