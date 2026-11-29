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
    if type(plan)is dict and plan.get('input_scope')=='native_XAU_technical_only':return require_technical_admission(scope,plan,binding)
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
    # BEGIN GX1 CURRENT TA RECOVERY ENGINE 20261129 QUAL_BIND
    if scope in('ta_recovery_reference','ta_recovery_interrupted','ta_recovery_cold'):
        from gx1.audit import native_future_state_m5_side_mean_full_resume_v1 as resume
        return resume.bind_qualification_engine(scope,plan,binding,live)
    # END GX1 CURRENT TA RECOVERY ENGINE 20261129 QUAL_BIND
    if scope=='main_resume':return bind_resume_engine(plan,binding,live)
    if type(plan)is dict and plan.get('input_scope')=='native_XAU_technical_only':return bind_technical_engine(scope,plan,binding,live)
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
    expected_modes=len(saved['named_modes'])if state.get('technical_only')is True else 625
    expected_buffers=len(saved['nonpersistent_buffer_names'])if state.get('technical_only')is True else 60
    need(expected_modes>0 and model.research_objective==plan['model_contract']and model.training_objective=='M5_side_mean'and core.state_sha(model.state_dict())==initial['model_state_sha256']and core.state_sha(core.training_rng())==initial['rng_sha256']and not optimizer.state and len(fresh['named_modes'])==expected_modes and len(fresh['nonpersistent_buffer_names'])==expected_buffers and all(fresh[k]==saved[k]for k in('named_modes','nonpersistent_buffer_names','nonpersistent_buffers_sha256','parameter_names_sha256','grad_none')),'M5_FULL_FRESH_FACTORY_NOT_CHECKPOINT_INITIALIZER');require_outside(fresh,fresh);state['fresh']=fresh
    from gx1.audit.native_future_state_step_observer_v1 import NativeFutureStateStepObserver
    state['observer']=NativeFutureStateStepObserver();return fresh


def step(*,model,optimizer,packet,plan,counts,logical_index,full_batch_index,state):
    need(state['actual_full_clock_validated']is True and type(logical_index)is int and logical_index==state.get('starting_cursor',0)+len(state['boundaries'])and full_batch_index==state['full_batch_indices'][logical_index],'M5_FULL_VALIDATE_ALL_BEFORE_SUBSET_STEP')
    fresh=require_fresh(model,optimizer,state);require_outside(fresh,outside_state(model));expected=min(96,354550-full_batch_index*96);need(len(packet['truth']['issue_ns'])==expected,'M5_FULL_ACTUAL_TAIL_ROWS');before=core.state_sha(core.training_rng());record=core.future_cuda_step(model,optimizer,packet,plan,counts,logical_index,observer=state['observer']);record['skip_update']=False
    record['full_clock_binding']={'logical_index':logical_index,'full_batch_index':full_batch_index,'rows':expected,'full_schedule_sha256':state['canonical_schedule']['contract_sha256'],'source_rows_sha256':state['canonical_schedule']['batch_source_rows_sha256'][full_batch_index],'issue_ns_sha256':state['canonical_schedule']['batch_issue_ns_sha256'][full_batch_index]};checks=require_outside(fresh,outside_state(model));after=core.state_sha(core.training_rng());need(after!=before and state['observer']._pending is None and len(state['observer'].reports)==logical_index-state.get('starting_cursor',0)+1,'M5_FULL_TRAIN_RNG_AND_OBSERVER');counts['observer_records']=len(state['observer'].reports)
    if state['lane']=='technical_tail'and logical_index==1:
        observed=state['observer'].reports[-1];support=read(DESIGN)['bounded_tail_mechanics']['tail_support'];tf=('M5','M15','H1','H4','D1')
        tail_checks={'actual_rows_22':observed['rows']==expected==22,'actual_support':record['support']['activity']==support['activity']and record['support']['side']==support['side']and observed['A_b']==support['A_b']==50,'M5_side_denominator_11':observed['per_tf']['M5']['side_bias_gradient_denominator']==support['M5_side_denominator']==11,'learned_readout_backbone_data_gradient_positive':record['backbone_data_gradient_l2']>0,'AdamW_all5_bias_slots_1_to_2':all(observed[phase][t]['AdamW']['status']=='OBSERVED'and observed[phase][t]['AdamW']['step']==n for phase,n in(('before_optimizer_step',1),('after_optimizer_step',2))for t in tf)}
        state['tail_mechanics_checks']=tail_checks;need(all(tail_checks.values()),'M5_FULL_ACTUAL_B22_LEARNED_TAIL_MECHANICS')
    state['boundaries'].append({'logical_index':logical_index,'full_batch_index':full_batch_index,'rows':expected,'outside_checks':checks,'RNG_before':before,'RNG_after':after,'full_clock_binding':record['full_clock_binding']});return record


def checkpoint(*,model,optimizer,make_checkpoint,cursor,name,root,counts,binding,state):
    need(state['actual_full_clock_validated']is True and Path(root)==state['root']and binding==state['binding']and type(cursor)is int and cursor==len(state['steps']),'M5_FULL_CHECKPOINT_SCOPE')
    allowed=({'INITIAL.pt':0,'PRE_EVAL3694.pt':3694,'FINAL3694.pt':3694,**{'UPDATE%06d.pt'%i:i for i in range(256,3694,256)}}if state['lane']in('main','main_resume')else{'POST_TAIL002.pt':2})
    # BEGIN GX1 CURRENT TA RECOVERY ENGINE 20261129 QUAL_CP
    if state.get('qualification_only')is True:
        allowed={'REPLAYED_CURSOR002.pt':2}if state.get('qualification_restore')is True else{'INITIAL.pt':0,'CURSOR001.pt':1,'CURSOR002.pt':2}
    # END GX1 CURRENT TA RECOVERY ENGINE 20261129 QUAL_CP
    need(allowed.get(name)==cursor and all(read(r)['checkpoint']['path']!=str(Path(root)/name)for r in state['checkpoint_receipts']),'M5_FULL_FIXED_CHECKPOINT_NAMES')
    require_fresh(model,optimizer,state);state['make_checkpoint']=make_checkpoint;before=train.checkpoint_proof(make_checkpoint(cursor));outside_before=outside_state(model);require_outside(state['fresh'],outside_before);receipt=None;error=None
    # BEGIN GX1 CURRENT TA RECOVERY ENGINE 20261129 QUAL_NEXT_PROOF
    if state.get('qualification_restore')is True:
        need(cursor==2 and before==read(state['plan']['inputs']['reference_cursor2_receipt'])['proof'],
            'TA_RECOVERY_COLD_AFTER_STEP_ALL10_BEFORE_IO')
    # END GX1 CURRENT TA RECOVERY ENGINE 20261129 QUAL_NEXT_PROOF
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
    need(state['lane']in('main','main_resume')and cursor==3694 and len(state['steps'])==3694 and len(state['boundaries'])==3694-state.get('starting_cursor',0)and len(state['observer'].reports)==3694-state.get('starting_cursor',0) and read(state['checkpoint_receipts'][-1])['checkpoint']['path']==str(Path(root)/'PRE_EVAL3694.pt'),'M5_FULL_EAGER_PRE_EVAL_REQUIRED')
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
    final=checkpoint(model=model,optimizer=optimizer,make_checkpoint=make_checkpoint,cursor=cursor,name='FINAL3694.pt',root=root,counts=counts,binding=state['binding'],state=state);state['report']={'counts':dict(counts),'full_TRAIN_rows':354550,'logical_batches':3694,'actual_optimizer_updates':counts['optimizer_steps']+state.get('starting_cursor',0),'new_optimizer_updates':counts['optimizer_steps'],'starting_cursor':state.get('starting_cursor',0),'passes':1,'checkpoint_receipts':state['checkpoint_receipts'],'final_checkpoint_receipt':final,'whole_FINAL_score':score_ref,'final_score':score_ref,'final_logits':logits,'TRAIN_side_fit_status':quality['candidate_TRAIN_comparison_verdict'],'initial_reference':state['initial_reference'],'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN','technical_weights_never_MAIN_initializer':False}
    if state['lane']=='main_resume':state['report'].update(original_plan=state['original_binding'],execution_plan=state['binding'],restore_proof=state['restore_proof'],restored_checkpoint_receipt=plan['inputs']['checkpoint_receipt'])
    return state['report']


def finish(*,model,optimizer,counts,completed,error,state):
    """Durable partial-state evidence only; never restore model/optimizer/modes/RNG."""
    observations=None;final=None;proof=None;checks={'completed':completed is True,'no_error':error is None,'all_actual_full_clock_hashes_checked':state['actual_full_clock_validated']is True};observer=state.get('observer');reports=[]if observer is None else observer.reports
    observations=o.development_publish(state['root'],'OBSERVATIONS.json',{'reports':reports,'pending_observation':observer is not None and observer._pending is not None,'logical_full_batch_indices':state['full_batch_indices'][state.get('starting_cursor',0):state.get('starting_cursor',0)+len(reports)],'new_diagnostic_forwards':0,'technical_only':state['lane']=='technical_tail'or state.get('qualification_only')is True})
    if model is not None:
        final=outside_state(model);fresh=state.get('fresh');checks.update({'outside_'+k:fresh is not None and fresh[k]==final[k]for k in final});checks['grad_none']=final['grad_none']
    maker=state.get('make_checkpoint')
    if maker is not None and optimizer is not None:proof=train.checkpoint_proof(maker(len(state['steps'])))
    required=len(state['full_batch_indices']);new_required=required-state.get('starting_cursor',0);checks.update(exact_counts=counts==state['plan']['limits'],all_steps=len(state['steps'])==required and len(state['boundaries'])==len(reports)==new_required,all_step_checks=len(state['boundaries'])==new_required and all(all(b['outside_checks'].values())for b in state['boundaries']),all_checkpoint_IO_checks=len(state['checkpoint_proofs'])==state['plan']['limits']['checkpoint_writes']and all(all(read(r)['checks'].values())for r in state['checkpoint_proofs']))
    if state['lane']=='technical_tail':checks['actual_B22_tail_mechanics']=bool(state.get('tail_mechanics_checks'))and all(state['tail_mechanics_checks'].values())
    if state['lane']in('main','main_resume'):checks['full_EVAL_before_cleanup']=len(state['eval_checks'])==1385 and all(all(x.values())for x in state['eval_checks'])and state.get('eval_invariants',{}).get('before')==state.get('eval_invariants',{}).get('after')
    state_ref=o.development_publish(state['root'],'STATE_INVARIANTS.json',{'status':'PASS'if all(checks.values())else'FAILED_CONSUMED','checks':checks,'fresh':state.get('fresh'),'final':final,'full_final_state_proof':proof,'checkpoint_IO_proofs':state['checkpoint_proofs'],'checkpoint_receipts':state['checkpoint_receipts'],'step_boundaries':state['boundaries'],'tail_mechanics_checks':state.get('tail_mechanics_checks'),'eval_invariants':state.get('eval_invariants'),'eval_failure':state.get('eval_failure'),'allocator_boundary':state.get('allocator_boundary'),'observations':observations,'counts':counts,'error':None if error is None else type(error).__name__+':'+str(error),'model_optimizer_modes_RNG_reloaded_as_cleanup':False,'technical_weights_never_MAIN_initializer':state['lane']=='technical_tail'or state.get('qualification_only')is True})
    state.update(completed=all(checks.values()),state_invariants=state_ref,observations=observations)
    if state.get('report')is not None:state['report'].update(state_invariants=state_ref,observations=observations,full_final_state_proof=proof)
    if error is None:need(all(checks.values()),'M5_FULL_FINAL_STATE')
    return state_ref


# Current full continuation is source support only. Its exact launcher/guard must
# exist and admit a new one-use execution before bind_resume_engine can proceed.
RESUME_SCHEMA='gx1_native_v3_m5_side_mean_full_resume_plan_v1'
FULL10=('trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores')


def resume_operation_limits(start):
    need(type(start)is int and 0<=start<=3694,'M5_FULL_RESUME_TYPED_CURSOR')
    result=operation_limits('main');n=3694-start
    for key in('model_forwards','backbone_forwards','readout_forwards'):result[key]=n+1385
    for key in('backward_calls','optimizer_steps','observer_records'):result[key]=n
    result['checkpoint_loads']=result['model_restores']=1
    c=sum(i>start for i in range(256,3694,256))+2
    for key in('checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes'):result[key]=c
    return result


def require_checkpoint_metadata(original,original_binding,receipt):
    # BEGIN GX1 CURRENT TA RECOVERY ENGINE 20261129 TA_CP_METADATA
    if original.get('input_scope')=='native_XAU_technical_only':
        from gx1.audit import native_future_state_m5_side_mean_full_resume_v1 as resume
        return resume.require_current_ta_checkpoint_metadata(original,original_binding,receipt)
    # END GX1 CURRENT TA RECOVERY ENGINE 20261129 TA_CP_METADATA
    need(type(original)is dict and original.get('schema_version')==SCHEMA and original.get('source_design')==DESIGN and original.get('training_objective')=='M5_side_mean'and original.get('backbone_gradient_policy')is None and original.get('lane')in('main','technical_tail'),'M5_FULL_RESTORE_ORIGINAL_MODEL')
    trajectory=original['metadata']['trajectory'];schedule=original['schedule'];cursor=receipt.get('logical_cursor')
    need(train.seal({k:v for k,v in trajectory.items()if k!='contract_sha256'})==trajectory and trajectory.get('schedule')==schedule and trajectory.get('model_contract')==original['model_contract']and trajectory.get('physical_input_identity')==original['physical_input_identity']and trajectory.get('lane')==original['lane'],'M5_FULL_RESTORE_SEALED_ORIGINAL_TRAJECTORY')
    need(receipt.get('schema_version')=='gx1_native_future_state_training_checkpoint_receipt_v1'and receipt.get('original_plan')==original_binding and receipt.get('producer_lane')==original['lane']and receipt.get('trajectory_sha256')==trajectory['contract_sha256']and type(cursor)is int and 0<=cursor<=schedule['logical_batches']and receipt.get('optimizer_updates')==train.position(schedule,cursor)['optimizer_updates']and type(receipt.get('proof'))is dict and set(receipt['proof'])==set(FULL10),'M5_FULL_RESTORE_AUTHENTIC_RECEIPT')
    need(all(type(v)is str and len(v)==64 for v in receipt['proof'].values()),'M5_FULL_RESTORE_FULL10_HASHES')
    return cursor


def restore_current_checkpoint(*,model,optimizer,checkpoint,receipt,original_plan,original_binding,current_runtime,fresh):
    """Restore one already hash-checked checkpoint; no payload, forward or update.

    The caller owns canonical file/hash checks and one-use launch admission.
    A technical-tail checkpoint remains technical, never a MAIN initializer.
    """
    cursor=require_checkpoint_metadata(original_plan,original_binding,receipt);trajectory=original_plan['metadata']['trajectory'];initial=original_plan['initial_reference']
    need(model.research_objective==original_plan['model_contract']and model.training_objective=='M5_side_mean'and core.state_sha(model.state_dict())==initial['model_state_sha256']and core.state_sha(core.training_rng())==initial['rng_sha256']and not optimizer.state,'M5_FULL_RESTORE_FACTORY_BEFORE_COPY');require_outside(fresh,outside_state(model))
    need(checkpoint.get('producer')=={'original_plan':original_binding,'lane':receipt['producer_lane'],'runtime':receipt['producer_runtime']}and checkpoint.get('trajectory')==trajectory and checkpoint.get('position')==train.position(original_plan['schedule'],cursor)and train.checkpoint_proof(checkpoint)==receipt['proof']and checkpoint.get('scores')=={'INITIAL':original_plan['initial_score']},'M5_FULL_RESTORE_PRODUCER_AND_FULL10_BEFORE_COPY')
    indices=list(range(original_plan['schedule']['logical_batches']))if original_plan['lane']=='main'or original_plan.get('role')in('reference','interrupted')else original_plan['schedule']['selected_full_batch_indices']
    canonical_sha=original_plan['schedule'].get('full_schedule_sha256',original_plan['schedule']['contract_sha256'])
    schedule=original_plan['schedule'];need(len(checkpoint['steps'])==cursor and all(record.get('full_clock_binding')=={'logical_index':i,'full_batch_index':indices[i],'rows':min(96,354550-indices[i]*96),'full_schedule_sha256':canonical_sha,'source_rows_sha256':schedule['batch_source_rows_sha256'][i],'issue_ns_sha256':schedule['batch_issue_ns_sha256'][i]}and record.get('skip_update')is False for i,record in enumerate(checkpoint['steps'])),'M5_FULL_RESTORE_ORIGINAL_STEP_PREFIX')
    before=copy.deepcopy(receipt['proof']);outside_before=outside_state(model)
    restored=train.strict_restore(model,optimizer,checkpoint,trajectory=trajectory,original_plan_ref=original_binding,expected_cursor=cursor,current_runtime=current_runtime,expected_state_proof=before)
    after=train.checkpoint_proof(train.make_checkpoint(model,optimizer,trajectory=trajectory,original_plan_ref=original_binding,lane=receipt['producer_lane'],cursor=cursor,steps=copy.deepcopy(checkpoint['steps']),scores=copy.deepcopy(checkpoint['scores']),producer_runtime=current_runtime));outside_after=outside_state(model);checks=require_outside(fresh,outside_after)
    need(restored==train.position(original_plan['schedule'],cursor)and before==after and outside_before==outside_after and all(checks.values()),'M5_FULL_RESTORE_ALL10_AND_OUTSIDE_AFTER_COPY')
    return {'status':'PASS_CURRENT_CHECKPOINT_RESTORE_ONLY','original_plan':original_binding,'checkpoint':receipt['checkpoint'],'cursor':cursor,'producer_lane':receipt['producer_lane'],'full10_before':before,'full10_after':after,'outside_before':outside_before,'outside_after':outside_after,'outside_checks':checks,'new_model_forwards':0,'new_optimizer_steps':0,'new_feature_target_payload_decodes':0,'uninterrupted_next_step_parity':'REUSE_UNCHANGED_NUMERICAL_COLD_EVIDENCE_NOT_REMEASURED','full_3694_trained_state_proven':original_plan['lane']=='main'and cursor==3694,'technical_weights_never_MAIN_initializer':original_plan['lane']=='technical_tail'}


def bind_resume_engine(plan,binding,live):
    """Fail closed until a fixed canonical full-resume guard is implemented."""
    from gx1.contracts import gx1_capped_execution_v1 as guard
    # BEGIN GX1 CURRENT TA RECOVERY ENGINE 20261129 TA_MAIN_BIND
    if plan.get('input_scope')=='native_XAU_technical_only':
        from gx1.audit import native_future_state_m5_side_mean_full_resume_v1 as resume
        return resume.bind_current_main_resume_engine(plan,binding,live)
    # END GX1 CURRENT TA RECOVERY ENGINE 20261129 TA_MAIN_BIND
    require_guard=getattr(guard,'require_native_v3_m5_side_mean_full_resume_execution',None)
    need(callable(require_guard),'M5_FULL_RESUME_CANONICAL_GUARD_NOT_IMPLEMENTED')
    execution=require_guard(plan_sha256=binding['sha256']);need(execution.get('plan')==binding and execution.get('output_root')==plan.get('output_root')and execution.get('training_authority_granted')is True,'M5_FULL_RESUME_EXACT_CANONICAL_EXECUTION')
    need(plan.get('schema_version')==RESUME_SCHEMA and plan.get('lane')=='main_resume'and plan.get('source_design')==DESIGN and read(binding)==plan,'M5_FULL_RESUME_EXACT_PLAN')
    run_id=Path(binding['path']).stem;need(Path(binding['path'])==REPO/'configs/research'/(run_id+'.json')and run_id.startswith('NATIVE_V3_M5_SIDE_MEAN_FULL_RESUME_')and plan.get('run_id')==run_id and plan.get('stage')==run_id.lower()and plan.get('output_root')==str(Path('/home/andre2/GX1_RUNS')/run_id),'M5_FULL_RESUME_CANONICAL_PLAN_ROOT')
    pref=ref(o.POLICY);policy=read(pref);snapshot=E/(run_id+'_ADMITTED_POLICY.json');need(ref(snapshot)['sha256']==pref['sha256']and read(ref(snapshot))==policy,'M5_FULL_RESUME_ADMITTED_SNAPSHOT');train.validate_training_flags(policy,main=True,admitted=True);need(policy.get('exit_training_and_evaluation_this_wave')is False,'M5_FULL_RESUME_EXIT_CLOSED')
    gate=policy.get(plan['stage'],{});need(gate.get('status')=='ADMITTED_EXACT_V3_M5_SIDE_MEAN_FULL_RESUME'and gate.get('lane')=='main_resume'and gate.get('plan')==binding and gate.get('source_design')==DESIGN and type(gate.get('remaining_invocations'))is int and gate['remaining_invocations']==1 and all(gate.get(k)is True for k in('execution_authorized','training_authorized','optimizer_authorized'))and all(gate.get(k)is False for k in('relaunch_allowed','test_authorized','spending_authorized')),'M5_FULL_RESUME_EXACT_ONE_USE_ADMISSION')
    original_binding=plan['original_plan'];original=read(original_binding);receipt=read(plan['inputs']['checkpoint_receipt']);cursor=require_checkpoint_metadata(original,original_binding,receipt)
    need(original['lane']=='main'and plan['starting_cursor']==cursor and receipt['checkpoint']==plan['inputs']['checkpoint']and plan['metadata'].get('original')==original and plan['metadata'].get('receipt')==receipt and plan['metadata'].get('trajectory')==original['metadata']['trajectory'],'M5_FULL_RESUME_ORIGINAL_MAIN_NOT_TECHNICAL_INITIALIZER')
    for key in('recipe','schedule','model_contract','physical_input_identity','initial_reference','initial_score','whole_review_spec','training_objective','backbone_gradient_policy'):need(plan.get(key)==original.get(key),'M5_FULL_RESUME_UNCHANGED_'+key)
    expected_physical=copy.deepcopy(original['physical_metadata']);expected_physical['runtime']=copy.deepcopy(plan['metadata']['runtime']);need(plan.get('physical_metadata')==expected_physical and plan['metadata'].get('target_contract')==expected_physical['target_contract']and plan.get('limits')==resume_operation_limits(cursor),'M5_FULL_RESUME_FIXED_INPUTS_AND_SUFFIX_COUNTS');core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    clearance=gate.get('known_by_use_data_clearance');need(type(clearance)is dict and set(clearance)=={'path','sha256'}and plan.get('known_by_use_data_clearance')==original.get('known_by_use_data_clearance')==clearance,'M5_FULL_RESUME_DATA_CLEARANCE_REF');proof=read(clearance);need(proof.get('status')=='PASS'and proof.get('known_by_use_qualified')is True and proof.get('data_scope_waiver_granted')is False and proof.get('physical_input_identity')==plan['physical_input_identity']and proof.get('source_snapshot')==expected_physical['source_snapshot'],'M5_FULL_RESUME_DATA_CLEARANCE_NOT_WAIVER')
    design=read(DESIGN);clock=read(design['basis']['full_clock_seal']);canonical=read(clock['qualified_clock_plan'])['schedule'];need(original['schedule']==canonical and canonical['rows']==354550 and canonical['logical_batches']==3694 and canonical['drop_last']is False and canonical['shuffle']is False and all(type(v)is bool and v is True for v in canonical['update_flags']),'M5_FULL_RESUME_ORIGINAL_WHOLE_CLOCK')
    parent=read(design['basis']['full_INITIAL_plan']);need(original['model_contract']==parent['model_contract']==design['model_contract']and original['physical_input_identity']==parent['physical_input_identity']and original['recipe']==parent['training_recipe'],'M5_FULL_RESUME_CURRENT_INITIAL_IDENTITY')
    initial_stage=policy[parent['stage']];initial_result=read(initial_stage['result']);saved=read(initial_result['report']['state_invariants']);need(initial_stage['status']=='CLOSED_CONSUMED_COMPLETE'and saved['status']=='PASS'and saved['before']==saved['after']and all(saved['checks'].values())and original['initial_reference']==initial_result['report']['initial_reference']and original['initial_score']==initial_result['report']['initial'],'M5_FULL_RESUME_OWN_FULL_INITIAL')
    return {'lane':'main_resume','starting_cursor':cursor,'original_binding':original_binding,'original_plan':original,'restore_receipt':receipt,'plan':plan,'binding':binding,'live':live,'root':Path(plan['output_root']),'canonical_schedule':canonical,'full_batch_indices':list(range(3694)),'physical_metadata':expected_physical,'trajectory':original['metadata']['trajectory'],'initial_reference':original['initial_reference'],'saved_initial_outside':saved['before'],'scores':{'INITIAL':original['initial_score']},'schedule':canonical,'steps':[],'boundaries':[],'checkpoint_receipts':[],'checkpoint_proofs':[],'eval_checks':[],'fresh':None,'observer':None,'actual_full_clock_validated':False,'report':None,'completed':False,'policy_at_binding':pref}


def restore_engine(*,model,optimizer,counts,state):
    import torch
    fresh=require_fresh(model,optimizer,state);receipt=state['restore_receipt'];cp_ref=receipt['checkpoint'];need(cp_ref==state['plan']['inputs']['checkpoint']and ref(cp_ref['path'])==cp_ref,'M5_FULL_RESUME_ONLY_BOUND_CHECKPOINT')
    checkpoint=torch.load(cp_ref['path'],map_location='cpu',weights_only=True);counts['checkpoint_loads']+=1
    proof=restore_current_checkpoint(model=model,optimizer=optimizer,checkpoint=checkpoint,receipt=receipt,original_plan=state['original_plan'],original_binding=state['original_binding'],current_runtime=state['live'],fresh=fresh);counts['model_restores']+=1
    state['steps'].extend(copy.deepcopy(checkpoint['steps']));state['scores'].clear();state['scores'].update(copy.deepcopy(checkpoint['scores']));del checkpoint
    state['restore_proof']=o.development_publish(state['root'],'RESTORE%06d_PROOF.json'%state['starting_cursor'],proof)
    need(train.checkpoint_proof(state['make_checkpoint'](state['starting_cursor']))==receipt['proof'],'M5_FULL_RESUME_REBUILT_ORIGINAL_FULL10')
    return proof


# Explicit technical-only scope. Legacy macro admission above remains unchanged.
def require_technical_admission(scope,plan,binding):
    from gx1.audit import native_future_state_m5_side_mean_full_run_v1 as run
    need(type(scope)is str and scope=='main'and type(plan)is dict and plan.get('schema_version')==SCHEMA and plan.get('lane')=='main'and plan.get('input_scope')==run.INPUT_SCOPE and plan.get('source_design')==run.source_design()and plan.get('design')==run.execution_design(),'M5_TA_FULL_PLAN_SCOPE')
    run.require_ref(binding,'M5_TA_FULL_TYPED_BINDING');need(binding['path']==str(run.PLAN)and plan.get('run_id')==run.NAME and plan.get('stage')==run.STAGE and plan.get('output_root')==str(run.ROOT)and read(binding)==plan,'M5_TA_FULL_CANONICAL_BOUND_PLAN')
    pref=ref(o.POLICY);policy=read(pref);need(ref(run.SNAP)['sha256']==pref['sha256']and read(ref(run.SNAP))==policy,'M5_TA_FULL_EXACT_ADMITTED_SNAPSHOT');train.validate_training_flags(policy,main=True,admitted=True);need(policy.get('exit_training_and_evaluation_this_wave')is False,'M5_TA_FULL_EXIT_CLOSED')
    run.require_gate(policy.get(run.STAGE),binding,True,scope_clearance=plan.get('scope_clearance'),source_qualification=plan.get('main_source_qualification'));run.require_scope_clearance(plan['scope_clearance'],plan['physical_metadata']);need('known_by_use_data_clearance'not in plan,'M5_TA_FULL_NO_MACRO_PROOF_RELABEL');return pref


def bind_technical_engine(scope,plan,binding,live):
    from gx1.audit import native_future_state_m5_side_mean_full_run_v1 as run
    pref=require_technical_admission(scope,plan,binding);value=run.final_metadata();physical=copy.deepcopy(value['physical_metadata']);physical['runtime']=copy.deepcopy(plan['metadata']['runtime']);canonical=value['canonical_schedule'];clock=read(value['design']['basis']['full_clock_seal'])
    need(plan.get('physical_metadata')==physical and plan.get('training_objective')=='M5_side_mean'and plan.get('backbone_gradient_policy')is None and plan.get('model_contract')==value['model_contract']and plan.get('physical_input_identity')==value['physical_input_identity']and plan.get('recipe')==value['design']['recipe']and plan['recipe']['train_batch_rows']==96 and plan['recipe']['eval_batch_rows']==256 and plan['recipe']['passes']==1 and plan['recipe']['checkpoint_every_optimizer_updates']==256 and plan['metadata'].get('target_contract')==physical['target_contract'],'M5_TA_FULL_CURRENT_MODEL_INPUT_RECIPE');core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    need(train.seal({k:v for k,v in canonical.items()if k!='contract_sha256'})==canonical and canonical['rows']==354550 and canonical['logical_batches']==canonical['batches_per_pass']==3694 and canonical['batch_rows']==96 and canonical['drop_last']is False and canonical['shuffle']is False and len(clock['batches'])==3694 and all(type(x)is bool and x is True for x in canonical['update_flags'])and all(b['batch']==i and b['start']==i*96 and b['stop']==min((i+1)*96,354550)and b['rows']==b['stop']-b['start']and b['issue_ns_sha256']==canonical['batch_issue_ns_sha256'][i]and b['qualified_source_rows_sha256_reused']==canonical['batch_source_rows_sha256'][i]for i,b in enumerate(clock['batches'])),'M5_TA_FULL_AUTHENTIC_FULL_CLOCK')
    need(plan.get('schedule')==canonical and plan.get('limits')==operation_limits('main')and all(type(n)is int for n in plan['limits'].values())and plan.get('initial_reference')==value['initial_receipt']and plan.get('initial_plan')==value['initial_plan']and plan.get('initial_score')==value['initial_score']and plan.get('whole_review_spec')==value['whole_review_spec']and plan.get('scope_clearance')==value['scope_clearance']and plan.get('mechanics_qualification')==value['mechanics_qualification'],'M5_TA_FULL_FIXED_CLOCK_COUNTS_OWN_INITIAL')
    trajectory=plan['metadata']['trajectory'];need(train.seal({k:v for k,v in trajectory.items()if k!='contract_sha256'})==trajectory and all(trajectory.get(k)==v for k,v in {'source_design':value['source_design'],'initial_plan':value['initial_plan'],'schedule':canonical,'recipe':plan['recipe'],'model_contract':plan['model_contract'],'physical_input_identity':plan['physical_input_identity'],'lane':'main','input_scope':run.INPUT_SCOPE,'source_owners':plan['source_owners']}.items()),'M5_TA_FULL_SEALED_TRAJECTORY')
    return {'lane':'main','technical_only':True,'plan':plan,'binding':binding,'live':live,'root':Path(plan['output_root']),'canonical_schedule':canonical,'full_batch_indices':list(range(3694)),'physical_metadata':physical,'trajectory':trajectory,'initial_reference':value['initial_receipt'],'saved_initial_outside':value['saved_initial_outside'],'scores':{'INITIAL':value['initial_score']},'schedule':canonical,'steps':[],'boundaries':[],'checkpoint_receipts':[],'checkpoint_proofs':[],'eval_checks':[],'fresh':None,'observer':None,'actual_full_clock_validated':False,'report':None,'completed':False,'policy_at_binding':pref}
