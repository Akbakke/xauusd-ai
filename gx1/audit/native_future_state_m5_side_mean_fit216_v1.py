"""One fresh-factory M5-side-mean cohort pass; no continuation or model selection."""
from pathlib import Path
import argparse,copy,hashlib,io,json,signal,subprocess,sys,time
REPO=Path(__file__).resolve().parents[2]
if str(REPO)not in sys.path:sys.path.insert(0,str(REPO))
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
_FIREWALL=install_native_m5_direction_io_firewall()
from gx1.audit import native_future_state_m5_side_mean_cold_v1 as cold
from gx1.audit import native_future_state_fixed_continuation_v1 as comparison_owner
q=cold.q;o=cold.o;core=cold.core;train=cold.train;guard=cold.guard;recovery=cold.recovery;need=cold.need;read=o.read;ref=o.ref;E=o.E
NAME='NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_001';STAGE=NAME.lower();PLAN=REPO/'configs/research'/(NAME+'.json');ROOT=Path('/home/andre2/GX1_RUNS')/NAME
SNAP=E/'V3_M5_SIDE_MEAN_FIT216_ADMITTED_POLICY_20261128_001.json';SNAPSHOT=SNAP
DESIGN={'path':str(E/'V3_M5_SIDE_MEAN_FIT216_DESIGN_20261128_001.json'),'sha256':'36927ed5aebb7bc7552b8ac9662332fabf13b5392319ad119b2128ab13ef9897'}
ANCHOR='f56f6d6feee954eec0e992eb0eed3d1621214e95';SELF='gx1/audit/native_future_state_m5_side_mean_fit216_v1.py';TEST='tests/test_native_m5_side_mean_fit216_v1.py';GUARD_TEST='tests/test_native_m5_side_mean_fit216_guard_v1.py'
PROFILE='gx1_v3_m5_side_mean_fit216_trainer20g_v1';STATUS_PREFLIGHT='PREFLIGHT_V3_M5_SIDE_MEAN_FIT216_METADATA_ONLY';STATUS_COMPLETE='COMPLETE_V3_M5_SIDE_MEAN_FIT216';PREFIX='m5_side_mean_fit216_'
merge_inputs=cold.merge_inputs;outside_state=cold.outside_state;require_outside=cold.require_outside


def gate(binding,admitted=False):
    return {'status':'ADMITTED_EXACT_V3_M5_SIDE_MEAN_FIT216'if admitted else'PREPARED_CLOSED_NOT_ADMITTED','plan':binding,'execution_authorized':admitted,'training_authorized':admitted,'optimizer_authorized':admitted,'remaining_invocations':int(admitted),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False}


def require_gate(value,binding,admitted=False):
    expected=gate(binding,admitted);need(type(value)is dict and type(value.get('remaining_invocations'))is int and all(type(value.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(value.get(k)==v for k,v in expected.items()),'M5_SIDE_MEAN_FIT216_TYPED_GATE');return value


def validate_flags(policy,admitted=False):cold.validate_flags(policy,admitted)


def snapshot(binding,pref):
    sr=ref(SNAP);policy=read(sr);need(pref=={'path':str(o.POLICY),'sha256':sr['sha256']},'M5_SIDE_MEAN_FIT216_EXACT_SNAPSHOT');validate_flags(policy,True);require_gate(policy[STAGE],binding,True);need(policy[STAGE]['design']==DESIGN,'M5_SIDE_MEAN_FIT216_SNAPSHOT_DESIGN');return sr


def operation_limits():return copy.deepcopy(read(DESIGN)['limits'])


def validate_schedule(schedule,design):
    frozen=design['schedule'];need(train.seal({k:v for k,v in schedule.items()if k!='contract_sha256'})==schedule and all(schedule[k]==frozen[k]for k in('contract_sha256','rows','batch_rows','passes','logical_batches','optimizer_updates','drop_last'))and schedule['batches_per_pass']==216,'M5_SIDE_MEAN_FIT216_SCHEDULE_SEAL')
    takes=schedule['cohort_takes'];rows=schedule['logical_step_rows'];need(len(takes)==len(rows)==len(schedule['update_flags'])==216 and all(type(n)is int and n==len(take)for n,take in zip(rows,takes))and all(v is True for v in schedule['update_flags'])and [i for i,n in enumerate(rows)if n!=96]==frozen['short_batch_indices']==[111]and rows[111]==frozen['short_batch_rows']==87 and rows[-1]==frozen['final_batch_rows']==96,'M5_SIDE_MEAN_FIT216_SHORT_TAKE_ORDER');flat=[x for take in takes for x in take];need(all(type(x)is int for x in flat)and len(flat)==len(set(flat))==20727 and sorted(flat)==list(range(20727))and all(all(a<b for a,b in zip(take,take[1:]))for take in takes),'M5_SIDE_MEAN_FIT216_ONE_PASS_BIJECTION');return schedule


def final_metadata():
    design=read(DESIGN);basis=design['basis'];value=cold.final_metadata();source=read(design['source']['parent_plan']);final=read(basis['cold_final_binding']);review=read(basis['cold_actual_review']);policy=read(ref(o.POLICY));parent_gate=policy[cold.STAGE]
    need(design['experiment_id']==NAME and design['stage']==STAGE and design['training_objective']=='M5_side_mean'and design['backbone_gradient_policy']is None and final['status']==review['status']=='PASS'and final['all10_equal']is final['all110_source_and_own_terminal_checkpoint_files_covered']is final['technical_weights_never_MAIN_initializer']is True and review['all10_CURSOR2_equal']is review['observer_OFF_ON_all10_equal']is review['restored_authentic_reference_CURSOR1']is review['same_trajectory']is review['all625TRAIN_modes_60NP_gradNone_unchanged']is True,'M5_SIDE_MEAN_FIT216_QUALIFIED_COLD')
    need(parent_gate['status']=='CLOSED_CONSUMED_COMPLETE'and parent_gate['remaining_invocations']==0 and all(parent_gate[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed'))and parent_gate['final_binding']==basis['cold_final_binding']and len(source['source_owners'])==110 and source['source_commit']==ANCHOR and design['source']['parent_code_commit']==ANCHOR and final['reference_final_backup']==basis['cold_reference_final_backup']and final['cold_final_backup']==basis['cold_replay_final_backup']and final['source_qualification']==basis['cold_source_qualification'],'M5_SIDE_MEAN_FIT216_CLOSED_SOURCE_GENERATION');refs={PREFIX+'design':DESIGN};refs=merge_inputs(refs,{PREFIX+k:v for k,v in basis.items()})
    for lane in cold.LANES:
        role='cold_reference'if lane=='reference'else'cold_replay';acceptance=read(basis[role+'_acceptance']);result=read(acceptance['result']);terminal=read(acceptance['terminal']);claim=read(result['claim']);plan_ref=basis[role+'_plan'];parent=read(plan_ref);g=parent_gate['lane_gates'][lane];need(acceptance['status']==terminal['status']=='COMPLETE'and terminal['exit_code']==0 and result['status']==cold.STATUS_COMPLETE[lane]and result['error']is None and terminal['result']==acceptance['result']and terminal['plan']==result['plan']==claim['plan']==acceptance['plan']==plan_ref and terminal['claim']==acceptance['claim']==result['claim']and all(result['bookends'].values())and acceptance['actual_process_gone']is acceptance['all_bookends_pass']is True and g['status']=='CLOSED_CONSUMED_COMPLETE'and g['remaining_invocations']==0 and all(g[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed'))and parent['source_owners']==source['source_owners']and parent['model_contract']==design['model_contract'],'M5_SIDE_MEAN_FIT216_AUTHENTIC_COLD_LANE');core.future_cpu_parent_stopped(claim['process_identity']);receipts={k:read(v)for k,v in result['report']['checkpoint_receipts'].items()};required=[plan_ref,acceptance['result'],acceptance['terminal'],result['claim'],*result['report']['checkpoint_receipts'].values(),*[v['checkpoint']for v in receipts.values()]];cold.require_backup(basis[role+'_final_backup'],required,parent['source_owners']);refs=merge_inputs(refs,{PREFIX+role+'_'+k:v for k,v in {'result':acceptance['result'],'terminal':acceptance['terminal'],'claim':result['claim'],'state_invariants':result['report']['state_invariants']}.items()})
    candidate=value['candidate'];initial=value['initial_plan'];need(candidate['model_contract']==initial['model_contract']==design['model_contract']and candidate['physical_input_identity']==initial['physical_input_identity']==design['physical_input_identity']and candidate['recipe']==initial['training_recipe']==design['recipe']and candidate['schedule']==initial['schedule'],'M5_SIDE_MEAN_FIT216_FRESH_CANDIDATE');validate_schedule(initial['schedule'],design);original=read(candidate['original_producer']['plan']);old_score=read(candidate['same_budget_original_PASS1']);need(candidate['same_budget_original_PASS1']==design['scoring']['evaluation']['reference_original_same_budget_PASS1']and old_score['phase']=='PASS1'and old_score['rows']==20727 ,'M5_SIDE_MEAN_FIT216_MATCHED_PASS1')
    need(original['initial_reuse']['INITIAL_score']==design['scoring']['evaluation']['reference_original_INITIAL']and value['initial_score']['canonical_scores']==read(original['initial_reuse']['INITIAL_score'])['canonical_scores'],'M5_SIDE_MEAN_FIT216_SAME_INITIAL');refs=merge_inputs(refs,{PREFIX+'original_PASS1':candidate['same_budget_original_PASS1'],PREFIX+'original_producer_plan':candidate['original_producer']['plan'],PREFIX+'initial_state_invariants':value['initial_result']['report']['state_invariants']});return {'candidate':candidate,'initial_plan':initial,'initial_receipt':value['initial_receipt'],'source_parent':source,'refs':refs}


metadata=final_metadata


def build_plan(runtime,source_commit=None):
    value=final_metadata();design=read(DESIGN);parent=value['source_parent'];initial=value['initial_plan'];head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();need(source_commit in(None,head)and runtime['source_commit']==head,'M5_SIDE_MEAN_FIT216_FROZEN_HEAD_RUNTIME');core.future_cuda_require_runtime(runtime);train.runtime_compatible({k:parent['metadata']['runtime'][k]for k in('gpu','library_versions')},runtime);owners={}
    for name,digest in parent['source_owners'].items():
        current=ref(REPO/name)['sha256'];need(name in o.GUARDS or current==digest,'M5_SIDE_MEAN_FIT216_UNCHANGED_SOURCE:'+name);owners[name]=current
    owners.update({n:ref(REPO/n)['sha256']for n in(SELF,TEST,GUARD_TEST)});old={n:hashlib.sha256(subprocess.check_output(['git','show',ANCHOR+':'+n],cwd=REPO)).hexdigest()for n in o.GUARDS};bridge=guard.native_v3_m5_side_mean_fit216_guard_source_bridge(old,producer_commit=ANCHOR);schedule=copy.deepcopy(initial['schedule']);physical=copy.deepcopy(initial['physical_metadata']);physical['runtime']=copy.deepcopy(runtime);trajectory=train.seal({'schema_version':'gx1_v3_m5_side_mean_fit216_trajectory_v1','design':DESIGN,'initial_plan':design['basis']['own_INITIAL_plan'],'initial_receipt':design['basis']['own_INITIAL_receipt'],'initial_cohort_score':design['basis']['own_INITIAL_cohort_score'],'model_contract':design['model_contract'],'physical_input_identity':design['physical_input_identity'],'training_objective':'M5_side_mean','recipe':design['recipe'],'schedule':schedule,'runtime_compatibility':{k:copy.deepcopy(runtime[k])for k in('gpu','library_versions')},'source_owners':owners});inputs=merge_inputs(parent['inputs'],value['refs']);roles=sorted(k for k,v in inputs.items()if Path(v['path']).suffix not in('.npz','.npy','.pt','.pth','.parquet','.safetensors','.pkl','.pickle','.joblib'))
    return {'schema_version':'gx1_native_v3_m5_side_mean_fit216_plan_v1','stage':STAGE,'source_commit':head,'source_owners':owners,'source_reference_plan':design['source']['parent_plan'],'guard_source_bridge':bridge,'design':DESIGN,'output_root':str(ROOT),'metadata':{'initial_plan':design['basis']['own_INITIAL_plan'],'initial_receipt':value['initial_receipt'],'trajectory':trajectory,'runtime':copy.deepcopy(runtime),'target_contract':physical['target_contract']},'physical_metadata':physical,'initial_plan':design['basis']['own_INITIAL_plan'],'initial_receipt':design['basis']['own_INITIAL_receipt'],'initial_reference':value['initial_receipt'],'initial_score':design['basis']['own_INITIAL_cohort_score'],'initial_final_backup':design['basis']['own_INITIAL_final_backup'],'matched_original_PASS1':value['candidate']['same_budget_original_PASS1'],'training_objective':'M5_side_mean','training_objective_contract':initial['training_objective_contract'],'legacy_prior_and_score_objective_contract':initial['legacy_prior_and_score_objective_contract'],'model_contract':design['model_contract'],'physical_input_identity':design['physical_input_identity'],'backbone_gradient_policy':None,'recipe':copy.deepcopy(design['recipe']),'schedule':schedule,'selection':initial['selection'],'inputs':inputs,'metadata_input_roles':roles,'payload_stat':{k:{'size':Path(v['path']).stat().st_size,'mtime_ns':Path(v['path']).stat().st_mtime_ns}for k,v in inputs.items()if k not in roles},'actual_phase':'FINAL216','numeric_owner_phase':'PASS1','starting_cursor':0,'ending_cursor':216,'checkpoint_cursors':[216],'observer_enabled':True,'limits':operation_limits(),'execution':copy.deepcopy(design['execution']),'execution_profile':PROFILE,'scope':design['scope']}


def compare_scores(initial,original,current):
    first=comparison_owner.compare_reviews(initial['review'],current['review'],'INITIAL','FINAL216');matched=comparison_owner.compare_reviews(original['review'],current['review'],'ORIGINAL_PASS1','FINAL216');witnesses={}
    for label,before in(('INITIAL',initial),('ORIGINAL_PASS1',original)):
        values={}
        for weighting in('row','equal_target'):
            a=before['review']['all_TF']['M5']['side'];b=current['review']['all_TF']['M5']['side'];a=a['model']if weighting=='row'else(a['equal_target_weight']or{}).get('model');b=b['model']if weighting=='row'else(b['equal_target_weight']or{}).get('model');values[weighting]={metric:None if a is None or b is None or a.get(metric)is None or b.get(metric)is None else b[metric]<a[metric]for metric in('NLL','brier')}
        witnesses[label]=values
    return {'actual_phase':'FINAL216','numeric_owner_phase':'PASS1','versus_own_INITIAL':first,'versus_original_same_budget_PASS1':matched,'M5_primary_improvement_witnesses':witnesses,'all5_TRAIN_verdict':current['review']['fixed_phase_comparison_verdict'],'numeric_owner_candidate_phase':current['review']['candidate_phase'],'numeric_owner_candidate_verdict':current['review']['candidate_TRAIN_comparison_verdict'],'equal_target_AUC':'NOT_IMPLEMENTED','later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'}


def physical(plan,binding,root,live,*,pre_eval_checkpoint=None,pass2=False):
    import torch
    from gx1.contracts.market_state_ta_integrated_model_v1 import build_native_future_state_model
    from gx1.audit.native_future_state_step_observer_v1 import NativeFutureStateStepObserver
    # BEGIN GX1 M5 SIDE MEAN PASS2 20261128
    need(type(pass2)is bool,'M5_SIDE_MEAN_PASS2_TYPED_OPT_IN')
    if pass2:
        from gx1.audit import native_future_state_m5_side_mean_pass2_v1 as pass2_owner
        pass2_owner.require_physical_plan(plan)
    # END GX1 M5 SIDE MEAN PASS2 20261128
    accepted=read(plan['initial_plan']);original=read(accepted['metadata']['original_plan'])['metadata']['original'];context=o.development_nn_context(original);need(context['truth_sha256']==read(plan['initial_score'])['truth_sha256']and context['input_binding']==plan['physical_metadata']['input_binding']and context['target_contract']==plan['metadata']['target_contract'],'M5_SIDE_MEAN_FIT216_PHYSICAL_CONTEXT');(pass2_owner.validate_physical_schedule(plan)if pass2 else validate_schedule(plan['schedule'],read(DESIGN)));stream=o.issue_mix_actual_stream(context,{'schedule':plan['schedule'],'metadata':{'original':original},'initial_reuse':{'truth_sha256':context['truth_sha256']}});stream_ref=o.development_publish(root,'STREAM_BINDING.json',stream);counts=dict.fromkeys(plan['limits'],0);counts['feature_cache_payload_loads']=counts['target_archive_loads']=1;counts['truth_fields_decoded']=14;core.future_cuda_seed_and_runtime({'recipe':plan['recipe'],'metadata':{'runtime':live}})
    model=build_native_future_state_model(input_normalization=context['normalization'],input_binding=context['input_binding'],architecture=plan['physical_metadata']['architecture'],device=torch.device('cuda'),train_prior=context['prior'],target_contract=context['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean');counts['model_constructions']=1;initial=plan['initial_reference'];fresh=outside_state(model);need(model.research_objective==plan['model_contract']and core.state_sha(model.state_dict())==initial['model_state_sha256']and core.state_sha(core.training_rng())==initial['rng_sha256']and len(fresh['named_modes'])==625 and len(fresh['nonpersistent_buffer_names'])==60,'M5_SIDE_MEAN_FIT216_OWN_FRESH_INITIAL');require_outside(fresh,fresh);saved_initial=read(plan['inputs'][PREFIX+'initial_state_invariants'])['before'];need(all(fresh[k]==saved_initial[k]for k in('named_modes','nonpersistent_buffer_names','nonpersistent_buffers_sha256','parameter_names_sha256','grad_none')),'M5_SIDE_MEAN_FIT216_FRESH_OUTSIDE_EQUALS_INITIAL');optimizer=torch.optim.AdamW(model.parameters(),**plan['recipe']['optimizer']);counts['optimizer_constructions']=1;need(not optimizer.state and core.state_sha(core.training_rng())==initial['rng_sha256'],'M5_SIDE_MEAN_FIT216_FRESH_ADAMW');steps=[];scores={'INITIAL':plan['initial_score']};
    # BEGIN GX1 M5 SIDE MEAN PASS2 RESTORE 20261128
    if pass2:steps,scores,restored=pass2_owner.restore_parent(model,optimizer,plan,live,counts,fresh)
    # END GX1 M5 SIDE MEAN PASS2 RESTORE 20261128
    trajectory=plan['metadata']['trajectory'];observer=NativeFutureStateStepObserver();boundaries=[];eval_checks=[];completed=False;state_ref=None;final_proof=None;eval_proof=None
    def make(cursor):return train.make_checkpoint(model,optimizer,trajectory=trajectory,original_plan_ref=binding,lane='fit',cursor=cursor,steps=copy.deepcopy(steps),scores=copy.deepcopy(scores),producer_runtime=live)
    def counter(key):
        def hook(*_):counts[key]+=1;need(counts[key]<=plan['limits'][key],'M5_SIDE_MEAN_FIT216_FORWARD_BOUND')
        return hook
    hooks=[model.register_forward_pre_hook(counter('model_forwards')),model.backbone.register_forward_pre_hook(counter('backbone_forwards')),model.readout.register_forward_pre_hook(counter('readout_forwards'))]
    try:
        for index,take_list in (((i,plan['schedule']['cohort_takes'][i])for i in range(216,432))if pass2 else enumerate(plan['schedule']['cohort_takes'])):
            require_outside(fresh,outside_state(model));take=o.np.asarray(take_list,o.np.int64);need(len(take)==plan['schedule']['logical_step_rows'][index],'M5_SIDE_MEAN_FIT216_ACTUAL_TAKE_ROWS');rng_before=core.state_sha(core.training_rng());record=core.future_cuda_step(model,optimizer,o.adapter.packet(context,take),plan,counts,index,observer=observer);record['skip_update']=False;record['issue_mix_binding']=o.issue_mix_step_binding(plan['schedule'],stream,index);steps.append(record);checks=require_outside(fresh,outside_state(model));rng_after=core.state_sha(core.training_rng());need(rng_after!=rng_before,'M5_SIDE_MEAN_FIT216_TRAIN_RNG_ADVANCE');boundaries.append({'logical_index':index,'rows':len(take),'outside_checks':checks,'RNG_before':rng_before,'RNG_after':rng_after,'issue_mix_binding':record['issue_mix_binding']})
        need((len(steps)==432 and len(observer.reports)==216 if pass2 else len(steps)==len(observer.reports)==216) and observer._pending is None,'M5_SIDE_MEAN_FIT216_ALL_STEPS_OBSERVATIONS');counts['observer_records']=216;observations=o.development_publish(root,'OBSERVATIONS.json',{'actual_start':'FINAL216'if pass2 else'INITIAL','actual_end':'FINAL432'if pass2 else'FINAL216','reports':observer.reports,'all216_steps_all5TF':True,'new_diagnostic_forwards':0});
        # BEGIN GX1 M5 FIT216 PRE EVAL CHECKPOINT 20261128
        if pre_eval_checkpoint is not None:pre_eval_checkpoint(model=model,optimizer=optimizer,make_checkpoint=make,counts=counts,step_boundaries=boundaries,observations=observations,stream_binding=stream_ref)
        # END GX1 M5 FIT216 PRE EVAL CHECKPOINT 20261128
        train.release_phase_allocator_cache(model,optimizer,label='M5_SIDE_MEAN_FIT216_TRAIN_TO_EVAL');before_eval=outside_state(model);before_proof=train.checkpoint_proof(make(432 if pass2 else 216));expected={'named_modes':before_eval['named_modes'],'nonpersistent_buffers_sha256':before_eval['nonpersistent_buffers_sha256'],'RNG_sha256':before_proof['rng_state'],'model_state_sha256':before_proof['model_state']};persistent_keys=set(model.state_dict());namespace=root/('FINAL432'if pass2 else'FINAL216');namespace.mkdir(exist_ok=False);before_count=counts['model_forwards']
        def eval_capture(*_):eval_checks.append(cold.initial_owner.forward_state_checks(model,expected,persistent_keys,check_model=counts['model_forwards']-before_count==81))
        hook=model.register_forward_hook(eval_capture)
        try:numeric_score=o.development_score(model,context,plan,namespace,'PASS2'if pass2 else'PASS1',counts)
        finally:hook.remove()
        counts['scoring_forwards']=counts['model_forwards']-before_count;after_eval=outside_state(model);need(train.checkpoint_proof(make(432 if pass2 else 216))==before_proof and before_eval==after_eval and len(eval_checks)==81 and all(all(x.values())for x in eval_checks),'M5_SIDE_MEAN_FIT216_EVAL_ALL10_OUTSIDE_BEFORE_SCORE_MAP');eval_proof={'before':before_proof,'after':train.checkpoint_proof(make(432 if pass2 else 216)),'outside_before':before_eval,'outside_after':after_eval,'forward_checks':eval_checks,('scores_map_before_FINAL432'if pass2 else'scores_map_before_FINAL216'):copy.deepcopy(scores)};current=read(numeric_score);
        # BEGIN GX1 M5 SIDE MEAN PASS2 SCORE 20261128
        if pass2:comparison,wrapper=pass2_owner.publish_scores(plan,root,numeric_score,current)
        else:
            comparison=o.development_publish(root,'FINAL216_COMPARISONS.json',compare_scores(read(plan['initial_score']),read(plan['matched_original_PASS1']),current));wrapper=o.development_publish(root,'FINAL216_SCORE.json',{'actual_phase':'FINAL216','global_cursor':216,'numeric_owner_phase':'PASS1','numeric_owner_score':numeric_score,'numeric_owner_logits':current['logits'],'INITIAL_score':plan['initial_score'],'original_same_budget_PASS1':plan['matched_original_PASS1'],'comparison':comparison,'all5_TRAIN_verdict':current['review']['fixed_phase_comparison_verdict'],'numeric_owner_candidate_verdict':current['review']['candidate_TRAIN_comparison_verdict'],'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'})
        # END GX1 M5 SIDE MEAN PASS2 SCORE 20261128
        scores['FINAL432'if pass2 else'FINAL216']=wrapper;receipt=o.development_checkpoint(root,'FINAL432.pt'if pass2 else'FINAL216.pt',make(432 if pass2 else 216),counts,binding);final_proof=train.checkpoint_proof(make(432 if pass2 else 216));need(counts==plan['limits']and torch.cuda.max_memory_reserved()<=plan['execution']['cuda_peak_reserved_bytes_max'],'M5_SIDE_MEAN_FIT216_EXACT_COUNTS_VRAM');completed=True
    finally:
        for hook in hooks:hook.remove()
        final=outside_state(model);checks={k:fresh[k]==final[k]for k in fresh};checks.update(completed=completed,grad_none=final['grad_none'],all216_step_outside_checks=len(boundaries)==216 and all(all(x['outside_checks'].values())for x in boundaries),all81_eval_precleanup_checks=len(eval_checks)==81 and all(all(x.values())for x in eval_checks),eval_full10_preserved=eval_proof is not None and eval_proof['before']==eval_proof['after']);passed=all(checks.values());state_ref=o.development_publish(root,'STATE_INVARIANTS.json',{'status':'PASS'if passed else'FAILED_CONSUMED','fresh':fresh,'final':final,'checks':checks,'step_boundaries':boundaries,'eval_invariants':eval_proof,'final_full10_proof':final_proof,'counts':dict(counts),'model_optimizer_RNG_reloaded_as_cleanup':False});need(passed,'M5_SIDE_MEAN_FIT216_FINAL_STATE')
    return {'counts':counts,'checkpoint_receipts':{'432'if pass2 else'216':receipt},**({'original_start_proof':restored}if pass2 else{}),'full_final_state_proof':final_proof,'observations':observations,'state_invariants':state_ref,'stream_binding':stream_ref,'initial_reference':initial,'final_score':wrapper,'numeric_owner_score':numeric_score,'comparison':comparison,'starting_cursor':216 if pass2 else 0,'ending_cursor':432 if pass2 else 216,'actual_candidate':'FINAL432'if pass2 else'FINAL216','new_optimizer_updates':216,'all5_TRAIN_verdict':current['review']['fixed_phase_comparison_verdict'],'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'}


def checked_numpy_load(loader,allowed,file,*args,**kwargs):
    if isinstance(file,io.BytesIO):need(kwargs.get('allow_pickle')is False,'M5_SIDE_MEAN_FIT216_PREPUBLICATION_PICKLE_FORBIDDEN');return loader(file,*args,**kwargs)
    return cold.checked_numpy_load(loader,allowed,file,*args,**kwargs)


def payload_allowlist(plan,root):return {str(Path(plan['inputs'][k]['path']).resolve())for k in('feature_archive','target_arrays')}|{str(root/'FINAL216.pt'),str(root/'FINAL216'/'PASS1_LOGITS.npz')}


def hash_allowlist(plan,root):return payload_allowlist(plan,root)|{str(Path(v['path']).resolve())for v in plan['inputs'].values()}


def inspect(sha,admitted=False):
    bound=guard._native_v3_m5_side_mean_fit216_bound_plan(sha);binding=bound['plan'];plan=read(binding);need(plan==build_plan(plan['metadata']['runtime'],plan['source_commit']),'M5_SIDE_MEAN_FIT216_EXACT_PLAN');o.recovery_check_inputs(plan);pref=ref(o.POLICY);policy=read(pref);validate_flags(policy,admitted);require_gate(policy[STAGE],binding,admitted);need(policy[STAGE]['design']==DESIGN and not ROOT.exists()and not ROOT.is_symlink(),'M5_SIDE_MEAN_FIT216_FRESH_ROOT');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    if admitted:snapshot(binding,pref)
    return plan,binding,pref,live


def bookends(plan,binding,pref,boots):
    observed=recovery.observe_boots();checks={'plan':lambda:ref(PLAN)==binding,'sources':lambda:all(ref(REPO/n)['sha256']==v for n,v in plan['source_owners'].items()),'inputs':lambda:all(ref(v['path'])==v for v in plan['inputs'].values())and snapshot(binding,pref)['sha256']==pref['sha256'],'policy':lambda:ref(o.POLICY)==pref,'boots':lambda:recovery.boot_matches(boots,observed),'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit']};book={};errors={}
    for name,check in checks.items():
        try:book[name]=bool(check())
        except BaseException as exc:book[name]=False;errors[name]={'type':type(exc).__name__,'message':str(exc)[:2400]}
    return book,{'claimed_boots':boots,'boot_observation':observed,'check_errors':errors}


def run(sha):
    execution=guard.require_native_v3_m5_side_mean_fit216_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,True);live=json.loads(json.dumps(live,allow_nan=False));root=ROOT;root.mkdir(exist_ok=False);boots={k:live[k]for k in('physical_windows_boot_id','wsl_boot_id')};started=time.monotonic();claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':NAME,'policy_at_claim':pref,'admitted_policy_snapshot':snapshot(binding,pref),'execution':execution,'boots':boots,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False});report=None;error=None
    def stop(*_):raise TimeoutError('M5_SIDE_MEAN_FIT216_INTERNAL_WALL_OR_SIGNAL')
    handlers={sig:signal.getsignal(sig)for sig in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for sig in handlers:signal.signal(sig,stop)
    signal.setitimer(signal.ITIMER_REAL,plan['execution']['internal_seconds'])
    try:
        import torch;allowed=payload_allowlist(plan,root);cp_allowed={str(root/'FINAL216.pt')};npz_allowed={p for p in allowed if Path(p).suffix=='.npz'};old_load=torch.load;old_np_load=o.np.load;torch.load=lambda file,*a,**kw:cold.checked_checkpoint_load(old_load,cp_allowed,file,*a,**kw);o.np.load=lambda file,*a,**kw:checked_numpy_load(old_np_load,npz_allowed,file,*a,**kw);hash_allowed=hash_allowlist(plan,root);sys.addaudithook(lambda e,a:o.development_io_audit(hash_allowed,e,a));o.recovery_check_inputs(plan,physical=True);report=physical(plan,binding,root,live);need(core.common.firewall_state()['denied_attempts']==0,'M5_SIDE_MEAN_FIT216_ZERO_FIREWALL_DENIALS')
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);book,evidence=bookends(plan,binding,pref,boots);error=error or(None if all(book.values())else'M5_SIDE_MEAN_FIT216_BOOKEND_FAILED');extra={'state_invariants':ref(root/'STATE_INVARIANTS.json')}if(root/'STATE_INVARIANTS.json').is_file()else{};rr=o.development_publish(root,'RESULT.json',{'status':STATUS_COMPLETE if error is None else'FAILED_CONSUMED','plan':binding,'run_id':NAME,'claim':claim,'report':report,'error':error,'bookends':book,'bookend_evidence':evidence,'elapsed_seconds':time.monotonic()-started,'test_data_used':False,'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN',**extra});tr=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':rr,'remaining_invocations':0,'relaunch_allowed':False})
        for sig,handler in handlers.items():signal.signal(sig,handler)
    if error:raise RuntimeError(error)
    return {'result':rr,'terminal':tr}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--v3-m5-side-mean-fit216-plan-sha256',required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args();sha=args.v3_m5_side_mean_fit216_plan_sha256;need(sys.argv[1:]==['--v3-m5-side-mean-fit216-plan-sha256',sha]+(['--preflight']if args.preflight else[]),'M5_SIDE_MEAN_FIT216_EXACT_CLI')
    if args.preflight:
        guard.require_native_v3_m5_side_mean_fit216_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,False);import torch;need(not torch.cuda.is_initialized(),'M5_SIDE_MEAN_FIT216_PREFLIGHT_NO_CUDA');print(json.dumps({'status':STATUS_PREFLIGHT,'plan':binding,'policy':pref,'physical_input_identity':plan['physical_input_identity'],'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':ROOT.exists()}))
    else:print(json.dumps(run(sha),sort_keys=True))

if __name__=='__main__':main()
