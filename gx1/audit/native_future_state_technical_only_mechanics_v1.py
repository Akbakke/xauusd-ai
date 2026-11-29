"""Exact technical-only reference/cold mechanics; never a full fit initializer."""
from pathlib import Path
import argparse,copy,hashlib,json,signal,subprocess,sys,time
REPO=Path(__file__).resolve().parents[2]
if str(REPO)not in sys.path:sys.path.insert(0,str(REPO))
from gx1.audit import native_future_state_technical_only_initial_v1 as initial
old=initial.cold;o=initial.o;core=initial.core;train=initial.train;guard=initial.guard;recovery=initial.recovery;need=initial.need;read=o.read;ref=o.ref;E=o.E
SCOPES=('reference','cold');NAMES={s:'NATIVE_V3_M5_TECHNICAL_ONLY_'+s.upper()+'_20261129_001'for s in SCOPES};STAGES={s:NAMES[s].lower()for s in SCOPES}
PLANS={s:REPO/'configs/research'/(NAMES[s]+'.json')for s in SCOPES};ROOTS={s:Path('/home/andre2/GX1_RUNS')/NAMES[s]for s in SCOPES};SNAPS={s:E/(NAMES[s]+'_ADMITTED_POLICY.json')for s in SCOPES}
DESIGN_PATH=E/'V3_M5_TECHNICAL_ONLY_MECHANICS_DESIGN_20261129_001.json';EXPERIMENT='NATIVE_V3_M5_TECHNICAL_ONLY_MECHANICS_20261129_001'
SELF='gx1/audit/native_future_state_technical_only_mechanics_v1.py';TEST='tests/test_native_technical_only_mechanics_v1.py';GUARD_TEST='tests/test_native_technical_only_mechanics_guard_v1.py'
FLAG='--v3-m5-technical-only-mechanics-plan-sha256';PROFILE='gx1_v3_m5_technical_only_mechanics_trainer20g_v1';SCHEMA='gx1_native_v3_m5_technical_only_mechanics_plan_v1';PREFIX='technical_only_mechanics_'
STATUS_PREFLIGHT='PREFLIGHT_V3_M5_TECHNICAL_ONLY_MECHANICS_METADATA_ONLY';STATUS_COMPLETE={s:'COMPLETE_V3_M5_TECHNICAL_ONLY_'+s.upper()for s in SCOPES};ANCHOR=initial.ANCHOR
LIMIT_KEYS=('CONTROL_VAL_TEST_rows','autograd_calls','backbone_forwards','backward_calls','checkpoint_loads','checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes','feature_cache_payload_loads','logit_archive_readbacks','logit_archive_writes','model_constructions','model_forwards','model_restores','normalization_fits','observer_records','optimizer_constructions','optimizer_steps','prior_fits','readout_forwards','scoring_forwards','skipped_batches','target_archive_loads','truth_fields_decoded')
outside_state=old.outside_state;require_outside=old.require_outside;require_backup=old.require_backup;checked_checkpoint_load=old.checked_checkpoint_load;checked_numpy_load=old.checked_numpy_load;merge_inputs=initial.owner.merge_inputs


def require_scope(scope):need(type(scope)is str and scope in SCOPES,'TA_MECH_TYPED_SCOPE');return scope


def execution_design(scope):
    require_scope(scope);binding=read(ref(o.POLICY)).get(STAGES[scope],{}).get('design');initial.require_ref(binding,'TA_MECH_DESIGN_METADATA_NOT_READY');need(binding['path']==str(DESIGN_PATH),'TA_MECH_FIXED_DESIGN_PATH');return binding


def operation_limits(scope):
    require_scope(scope);n=2 if scope=='reference'else 1;v=dict.fromkeys(LIMIT_KEYS,0)
    v.update(model_constructions=1,optimizer_constructions=1,feature_cache_payload_loads=1,target_archive_loads=1,truth_fields_decoded=14,model_forwards=n,backbone_forwards=n,readout_forwards=n,backward_calls=n,optimizer_steps=n,checkpoint_loads=int(scope=='cold'),model_restores=int(scope=='cold'),observer_records=int(scope=='cold'))
    for k in('checkpoint_writes','checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes'):v[k]=n
    return v


def scope_contract(scope):
    require_scope(scope);return {'full_context_rows':354550,'full_clock_batches_validated':3694,'selected_full_batch_indices':[0,3693],'new_training_rows':118 if scope=='reference'else 22,'starting_cursor':0 if scope=='reference'else 1,'ending_cursor':2,'observer_enabled':scope=='cold','technical_weights_never_MAIN_initializer':True,'full_epoch':False,'EVAL_forwards':0,'CONTROL_VAL_TEST_rows':0}


def gate(binding,scope,admitted=False):
    require_scope(scope);need(type(admitted)is bool,'TA_MECH_TYPED_ADMISSION');return {'status':'ADMITTED_EXACT_V3_M5_TECHNICAL_ONLY_'+scope.upper()if admitted else'PREPARED_CLOSED_NOT_ADMITTED','plan':binding,'lane':scope,'design':execution_design(scope),'execution_authorized':admitted,'training_authorized':admitted,'optimizer_authorized':admitted,'main_fit_authorized':False,'remaining_invocations':int(admitted),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False}


def require_gate(value,binding,scope,admitted=False):
    expected=gate(binding,scope,admitted);need(type(value)is dict and type(value.get('remaining_invocations'))is int and all(type(value.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(value.get(k)==v for k,v in expected.items()),'TA_MECH_TYPED_GATE');return value


def validate_flags(policy,admitted):train.validate_training_flags(policy,main=False,admitted=admitted);need(policy.get('exit_training_and_evaluation_this_wave')is False,'TA_MECH_EXIT_CLOSED')


def snapshot(binding,scope,pref):
    sr=ref(SNAPS[scope]);policy=read(sr);need(pref=={'path':str(o.POLICY),'sha256':sr['sha256']},'TA_MECH_EXACT_SNAPSHOT');validate_flags(policy,True);require_gate(policy.get(STAGES[scope]),binding,scope,True);return sr


def full_clock(design):
    seal=read(design['basis']['full_clock_seal']);canonical=read(seal['qualified_clock_plan'])['schedule'];need(train.seal({k:v for k,v in canonical.items()if k!='contract_sha256'})==canonical and canonical['rows']==354550 and canonical['logical_batches']==canonical['batches_per_pass']==3694 and canonical['batch_rows']==96 and canonical['drop_last']is canonical['shuffle']is False and len(seal['batches'])==3694 and all(type(v)is bool and v is True for v in canonical['update_flags']),'TA_MECH_AUTHENTIC_FULL_CLOCK');return canonical


def technical_schedule(canonical):
    need(canonical['rows']==354550 and canonical['logical_batches']==canonical['batches_per_pass']==3694 and canonical['batch_rows']==96 and canonical['drop_last']is False and canonical['shuffle']is False and len(canonical['update_flags'])==3694 and all(type(v)is bool and v is True for v in canonical['update_flags']),'TA_MECH_CANONICAL_CLOCK_SCOPE')
    indices=[0,3693];s={k:copy.deepcopy(canonical[k])for k in('rows','batch_rows','batches_per_pass','drop_last','shuffle','source_rows_sha256','issue_ns_sha256')};s.update(schema_version='gx1_technical_only_full_tail_schedule_v1',logical_batches=2,passes=1,optimizer_updates=2,skipped_batches=0,selected_full_batch_indices=indices,logical_step_rows=[96,22],full_schedule_sha256=canonical['contract_sha256'])
    for key in('batch_source_rows_sha256','batch_issue_ns_sha256','update_flags'):s[key]=[canonical[key][i]for i in indices]
    return train.seal(s)


def require_training_recipe(parent,prepared_recipe):
    """Use the bound full training recipe, never INITIAL's forward-only recipe."""
    recipe=parent.get('training_recipe')
    need(type(recipe)is dict and recipe==prepared_recipe and type(recipe.get('optimizer'))is dict
         and bool(recipe['optimizer'])and type(recipe.get('seed'))is int
         and recipe['seed']==parent['recipe']['seed']and type(recipe.get('train_batch_rows'))is int
         and recipe['train_batch_rows']==96 and recipe.get('eval_batch_rows')==256
         and recipe.get('gradient_clip_norm')==1.0 and recipe.get('passes')==1
         and recipe.get('checkpoint_every_optimizer_updates')==256 and recipe.get('scheduler')is None,
         'TA_MECH_BOUND_TRAINING_RECIPE_NOT_INITIAL_FORWARD_ONLY')
    return copy.deepcopy(recipe)


def final_metadata(scope):
    dr=execution_design(scope);d=read(dr);need(d['schema_version']=='gx1_native_v3_m5_technical_only_mechanics_design_v1'and d['experiment_id']==EXPERIMENT and d['status']=='SOURCE_PREPARATION_ONLY_NO_NN_ADMISSION'and set(d['lanes'])==set(SCOPES),'TA_MECH_EXACT_DESIGN');b=d['basis'];parent=read(b['accepted_INITIAL_plan']);result=read(b['accepted_INITIAL_result']);terminal=read(b['accepted_INITIAL_terminal']);claim=read(result['claim']);receipt=read(b['own_INITIAL_receipt']);saved=read(b['own_INITIAL_STATE']);score=read(b['own_full_INITIAL_score']);policy=read(ref(o.POLICY));closed=policy[initial.STAGE]
    need(parent['run_id']==initial.NAME and parent['schema_version']==initial.SCHEMA and result['status']==initial.STATUS_COMPLETE and result['error']is None and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and result['plan']==terminal['plan']==claim['plan']==b['accepted_INITIAL_plan']and terminal['result']==b['accepted_INITIAL_result']and terminal['claim']==result['claim']and all(result['bookends'].values())and result['report']['initial_checkpoint']==b['own_INITIAL_receipt']and result['report']['initial']==b['own_full_INITIAL_score']and result['report']['state_invariants']==b['own_INITIAL_STATE'],'TA_MECH_AUTHENTIC_FRESH_INITIAL')
    need(closed['status']=='CLOSED_CONSUMED_COMPLETE'and type(closed['remaining_invocations'])is int and closed['remaining_invocations']==0 and all(closed.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed'))and closed['final_backup']==b['INITIAL_final_backup']and saved['status']=='PASS'and saved['before']==saved['after']and all(saved['checks'].values())and score['rows']==354550 and score['batch_count']==1385 and score['batches'][-1]['rows']==246 and score['initial_prior_exact']is True,'TA_MECH_CLOSED_QUALIFIED_INITIAL');core.future_cpu_parent_stopped(claim['process_identity'])
    need(receipt==result['report']['initial_reference']and receipt['plan']==b['accepted_INITIAL_plan']and receipt['initial_only']is True and receipt['optimizer_updates']==0 and receipt['training_objective']=='M5_side_mean'and receipt['model_contract_sha256']==parent['model_contract']['contract_sha256']and receipt['physical_input_identity']==parent['physical_input_identity']and parent['training_objective']=='M5_side_mean'and parent['backbone_gradient_policy']is None,'TA_MECH_OWN_INITIAL_NOT_LEGACY_WEIGHTS')
    v=initial.final_metadata();require_training_recipe(parent,v['training_recipe']);need(v['model_contract']==parent['model_contract']and v['physical_input_identity']==parent['physical_input_identity']and parent['source_owners']==v['source_owners']and len(v['source_owners'])==137,'TA_MECH_CURRENT137_SOURCE_AND_MODEL');require_backup(b['INITIAL_final_backup'],[b[k]for k in('accepted_INITIAL_plan','accepted_INITIAL_result','accepted_INITIAL_terminal','own_INITIAL_receipt','own_INITIAL_STATE','own_full_INITIAL_score')]+[result['claim'],receipt['checkpoint'],result['report']['whole_TRAIN_logits']],parent['source_owners']);canonical=full_clock(d)
    refs={PREFIX+'design':dr,**{PREFIX+k:value for k,value in b.items()},PREFIX+'initial_claim':result['claim'],PREFIX+'initial_snapshot':claim['admitted_policy_snapshot']};return {'design':d,'design_ref':dr,'parent':parent,'initial_reference':receipt,'saved_initial':saved['before'],'canonical':canonical,'training_recipe':v['training_recipe'],'source_owners':v['source_owners'],'source_qualification':v['source_qualification'],'scope_clearance':v['scope_clearance'],'refs':refs}


def closed_reference():
    scope='reference';binding=ref(PLANS[scope]);terminal_ref=ref(ROOTS[scope]/'TERMINAL.json');terminal=read(terminal_ref);result_ref=terminal['result'];result=read(result_ref);claim=read(result['claim']);plan=read(binding);g=read(ref(o.POLICY))[STAGES[scope]];need(result['status']==STATUS_COMPLETE[scope]and result['error']is None and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and result['plan']==terminal['plan']==claim['plan']==binding and result['claim']==terminal['claim']and all(result['bookends'].values())and g['status']=='CLOSED_CONSUMED_COMPLETE'and g['remaining_invocations']==0 and all(g.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed')),'TA_MECH_REFERENCE_CLOSED');core.future_cpu_parent_stopped(claim['process_identity']);receipts={k:read(result['report']['checkpoint_receipts'][k])for k in('1','2')}
    for key,item in receipts.items():need(item['original_plan']==item['execution_plan']==binding and item['producer_lane']=='reference'and item['logical_cursor']==item['optimizer_updates']==int(key)and item['trajectory_sha256']==plan['metadata']['trajectory']['contract_sha256']and len(item['proof'])==10 and ref(item['checkpoint']['path'])==item['checkpoint'],'TA_MECH_REFERENCE_RECEIPT')
    required=[binding,result_ref,terminal_ref,result['claim'],*[result['report']['checkpoint_receipts'][k]for k in('1','2')],*[receipts[k]['checkpoint']for k in('1','2')]];require_backup(g['final_backup'],required,plan['source_owners']);return {'plan':binding,'result':result_ref,'terminal':terminal_ref,'claim':result['claim'],'admitted_policy_snapshot':claim['admitted_policy_snapshot'],'plan_value':plan,'value':result,'receipts':receipts,'final_backup':g['final_backup']}


def build_plan(scope,runtime,source_commit=None):
    require_scope(scope);v=final_metadata(scope);parent=v['parent'];recipe=require_training_recipe(parent,v['training_recipe']);d=v['design'];need('recipe'not in d or d['recipe']==recipe,'TA_MECH_DESIGN_TRAINING_RECIPE');head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();need(source_commit in(None,head)and runtime['source_commit']==head,'TA_MECH_FROZEN_HEAD_RUNTIME');core.future_cuda_require_runtime(runtime);train.runtime_compatible({k:parent['metadata']['runtime'][k]for k in('gpu','library_versions')},runtime);owners=v['source_owners'];need(all(ref(REPO/n)['sha256']==h for n,h in owners.items()),'TA_MECH_CURRENT_SOURCE_HASHES');schedule=technical_schedule(v['canonical']);physical=copy.deepcopy(parent['physical_metadata']);physical['runtime']=copy.deepcopy(runtime);trajectory=train.seal({'schema_version':'gx1_native_xau_technical_only_reference_cold_trajectory_v1','design':v['design_ref'],'initial_plan':d['basis']['accepted_INITIAL_plan'],'initial_receipt':d['basis']['own_INITIAL_receipt'],'model_contract':parent['model_contract'],'physical_input_identity':parent['physical_input_identity'],'training_objective':'M5_side_mean','recipe':recipe,'schedule':schedule,'runtime_compatibility':{k:copy.deepcopy(runtime[k])for k in('gpu','library_versions')},'source_owners':owners,'technical_weights_never_MAIN_initializer':True});extras=v['refs'];reference=None
    if scope=='cold':
        reference=closed_reference();rp=reference['plan_value'];need(rp['source_commit']==head and rp['source_owners']==owners and rp['metadata']['trajectory']==trajectory and rp['design']==v['design_ref'],'TA_MECH_FROZEN_REFERENCE_GENERATION');trajectory=copy.deepcopy(rp['metadata']['trajectory']);extras=merge_inputs(extras,{PREFIX+'reference_'+k:reference[k]for k in('plan','result','terminal','claim','admitted_policy_snapshot','final_backup')});extras=merge_inputs(extras,{PREFIX+'reference_cursor'+k+'_receipt':reference['value']['report']['checkpoint_receipts'][k]for k in('1','2')});extras=merge_inputs(extras,{PREFIX+'reference_checkpoint'+k:reference['receipts'][k]['checkpoint']for k in('1','2')})
    inputs=merge_inputs(parent['inputs'],extras);roles=sorted(k for k,vv in inputs.items()if Path(vv['path']).suffix not in initial.PAYLOAD_SUFFIXES);old_hashes={n:hashlib.sha256(subprocess.check_output(['git','show',ANCHOR+':'+n],cwd=REPO)).hexdigest()for n in o.GUARDS};bridge=guard.native_v3_m5_technical_only_mechanics_guard_source_bridge(old_hashes,producer_commit=ANCHOR)
    p={'schema_version':SCHEMA,'run_id':NAMES[scope],'stage':STAGES[scope],'lane':scope,'source_commit':head,'source_owners':owners,'source_qualification':v['source_qualification'],'scope_clearance':v['scope_clearance'],'guard_source_bridge':bridge,'design':v['design_ref'],'output_root':str(ROOTS[scope]),'initial_plan':d['basis']['accepted_INITIAL_plan'],'initial_reference':v['initial_reference'],'initial_receipt':d['basis']['own_INITIAL_receipt'],'initial_score':d['basis']['own_full_INITIAL_score'],'initial_state':d['basis']['own_INITIAL_STATE'],'initial_final_backup':d['basis']['INITIAL_final_backup'],'metadata':{'runtime':copy.deepcopy(runtime),'trajectory':trajectory,'target_contract':physical['target_contract']},'physical_metadata':physical,'model_contract':parent['model_contract'],'physical_input_identity':parent['physical_input_identity'],'feature_execution_profile':parent['feature_execution_profile'],'training_objective':'M5_side_mean','backbone_gradient_policy':None,'recipe':copy.deepcopy(recipe),'schedule':schedule,'canonical_schedule':v['canonical'],'inputs':inputs,'metadata_input_roles':roles,'payload_stat':{k:{'size':Path(vv['path']).stat().st_size,'mtime_ns':Path(vv['path']).stat().st_mtime_ns}for k,vv in inputs.items()if k not in roles},'scope':scope_contract(scope),'starting_cursor':0 if scope=='reference'else 1,'ending_cursor':2,'checkpoint_cursors':[1,2]if scope=='reference'else[2],'observer_enabled':scope=='cold','technical_weights_never_MAIN_initializer':True,'limits':operation_limits(scope),'execution':guard._native_v3_development_execution('warm'),'execution_profile':PROFILE}
    if reference is not None:p.update(reference_plan=reference['plan'],reference_cursor1_receipt=reference['value']['report']['checkpoint_receipts']['1'],reference_cursor2_receipt=reference['value']['report']['checkpoint_receipts']['2'],reference_final_backup=reference['final_backup'])
    return p


def validate_full_clock(context,canonical):
    rows=context['source_rows'];issues=context['truth']['issue_ns'];need(len(rows)==len(issues)==354550 and core.digest(rows)==canonical['source_rows_sha256']and core.digest(issues)==canonical['issue_ns_sha256'],'TA_MECH_ACTUAL_WHOLE_CLOCK');batches=core.all_score_batches(o.np.arange(354550,dtype=o.np.int64),96);need(len(batches)==3694,'TA_MECH_3694_BATCHES')
    for i,take in enumerate(batches):need(core.digest(rows[take])==canonical['batch_source_rows_sha256'][i]and core.digest(issues[take])==canonical['batch_issue_ns_sha256'][i],'TA_MECH_ALL_ACTUAL_BATCH_HASHES')
    need(len(batches[0])==96 and len(batches[-1])==22,'TA_MECH_ACTUAL_B96_B22');return batches


def step_binding(canonical,logical):
    need(type(logical)is int and logical in(0,1),'TA_MECH_LOCAL_CURSOR');i=(0,3693)[logical];return {'logical_index':logical,'full_batch_index':i,'rows':96 if logical==0 else 22,'full_schedule_sha256':canonical['contract_sha256'],'source_rows_sha256':canonical['batch_source_rows_sha256'][i],'issue_ns_sha256':canonical['batch_issue_ns_sha256'][i]}


def require_fresh(model,optimizer,plan):
    fresh=outside_state(model);saved=read(plan['initial_state'])['before'];initial_ref=plan['initial_reference'];need(model.research_objective==plan['model_contract']and model.training_objective=='M5_side_mean'and core.state_sha(model.state_dict())==initial_ref['model_state_sha256']and core.state_sha(core.training_rng())==initial_ref['rng_sha256']and not optimizer.state,'TA_MECH_FRESH_OWN_FACTORY');require_outside(fresh,fresh);need(all(fresh[k]==saved[k]for k in('named_modes','nonpersistent_buffer_names','nonpersistent_buffers_sha256','parameter_names_sha256','grad_none')),'TA_MECH_DYNAMIC_OWN_INITIAL_OUTSIDE');return fresh


def require_replay_proof(actual,expected):train.require_recovery_checkpoint_proof(actual);train.require_recovery_checkpoint_proof(expected);need(actual==expected,'TA_MECH_C2_ALL10_BEFORE_PUBLICATION');return actual


def require_tail(record,observer):
    need(record['backbone_data_gradient_l2']>0,'TA_MECH_LEARNED_READOUT_BACKBONE_GRADIENT')
    if observer is None:return
    need(observer._pending is None and len(observer.reports)==1,'TA_MECH_COLD_ONE_OBSERVATION');v=observer.reports[0];need(all(v['per_tf'][tf]['side_bias_gradient_denominator']==50 for tf in train.TF[1:])and all(v['per_tf'][tf]['bias_gradient_pre_clip']==v['per_tf'][tf]['bias_gradient_post_clip']==0 for tf in('H4','D1')),'TA_MECH_B22_ZERO_SUPPORT_GRADIENT');need(v['rows']==22 and v['A_b']==50 and v['training_objective']=='M5_side_mean'and all(v['per_tf'][tf]['activity_known']==[21,19,10,0,0][j]and v['per_tf'][tf]['side_known']==[11,9,10,0,0][j]for j,tf in enumerate(train.TF))and v['per_tf']['M5']['side_bias_gradient_denominator']==11 and all(v['per_tf'][tf]['raw_side_bias_gradient_check']['within_F32_bound']and v['before_optimizer_step'][tf]['AdamW']['step']==1 and v['after_optimizer_step'][tf]['AdamW']['step']==2 for tf in train.TF),'TA_MECH_ACTUAL_B22_AND_ADAMW')


def physical(plan,binding,root,live):
    import torch
    from gx1.contracts.market_state_ta_integrated_model_v1 import build_native_future_state_model
    from gx1.audit.native_future_state_step_observer_v1 import NativeFutureStateStepObserver
    scope=plan['lane'];counts=dict.fromkeys(plan['limits'],0);model=optimizer=fresh=None;hooks=[];steps=[];scores={'INITIAL':plan['initial_score']};receipts={};io_proofs=[];boundaries=[];observer=None;full_proof=None;restored=None;error=None;completed=False;state_ref=obs_ref=stream_ref=None;context=None
    try:
        context=o.adapter.load_context(plan['physical_metadata']);counts['feature_cache_payload_loads']=counts['target_archive_loads']=1;counts['truth_fields_decoded']=14;need(context['input_binding']==plan['physical_metadata']['input_binding']and context['truth_sha256']==plan['physical_metadata']['truth_sha256']and context['target_contract']==plan['metadata']['target_contract'],'TA_MECH_CURRENT_PHYSICAL_CONTEXT');batches=validate_full_clock(context,plan['canonical_schedule']);stream_ref=o.development_publish(root,'STREAM_BINDING.json',{'full_context_rows':354550,'all3694_actual_batch_hashes_validated':True,'selected_bindings':[step_binding(plan['canonical_schedule'],i)for i in(0,1)]});core.future_cuda_seed_and_runtime({'recipe':plan['recipe'],'metadata':{'runtime':live}});model=build_native_future_state_model(input_normalization=context['normalization'],input_binding=context['input_binding'],architecture=plan['physical_metadata']['architecture'],device=torch.device('cuda'),train_prior=context['prior'],target_contract=context['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean');counts['model_constructions']=1;optimizer=torch.optim.AdamW(model.parameters(),**plan['recipe']['optimizer']);counts['optimizer_constructions']=1;fresh=require_fresh(model,optimizer,plan);producer=binding if scope=='reference'else plan['reference_plan'];trajectory=plan['metadata']['trajectory']
        def make(cursor):return train.make_checkpoint(model,optimizer,trajectory=trajectory,original_plan_ref=producer,lane=scope,cursor=cursor,steps=copy.deepcopy(steps),scores=copy.deepcopy(scores),producer_runtime=live)
        def counter(key):
            def hook(*args):counts[key]+=1;need(counts[key]<=plan['limits'][key],'TA_MECH_FORWARD_BOUND')
            return hook
        hooks=[model.register_forward_pre_hook(counter('model_forwards')),model.backbone.register_forward_pre_hook(counter('backbone_forwards')),model.readout.register_forward_pre_hook(counter('readout_forwards'))]
        if scope=='cold':
            receipt=read(plan['reference_cursor1_receipt']);cp_ref=receipt['checkpoint'];need(cp_ref==plan['inputs'][PREFIX+'reference_checkpoint1']and ref(cp_ref['path'])==cp_ref,'TA_MECH_ONLY_OWN_REFERENCE_C1');cp=torch.load(cp_ref['path'],map_location='cpu',weights_only=True);counts['checkpoint_loads']=1;need(cp['producer']=={'original_plan':producer,'lane':'reference','runtime':receipt['producer_runtime']}and cp['scores']==scores and cp['trajectory']==trajectory and train.checkpoint_proof(cp)==receipt['proof']and len(cp['steps'])==1 and cp['steps'][0]['full_clock_binding']==step_binding(plan['canonical_schedule'],0),'TA_MECH_AUTHENTIC_C1_BEFORE_COPY');train.strict_restore(model,optimizer,cp,trajectory=trajectory,original_plan_ref=producer,expected_cursor=1,current_runtime=live,expected_state_proof=receipt['proof']);counts['model_restores']=1;steps.extend(copy.deepcopy(cp['steps']));scores.clear();scores.update(copy.deepcopy(cp['scores']));del cp;restored=train.checkpoint_proof(make(1));need(restored==receipt['proof'],'TA_MECH_C1_ALL10_AFTER_RESTORE');require_outside(fresh,outside_state(model))
        observer=NativeFutureStateStepObserver()if scope=='cold'else None
        for index in range(plan['starting_cursor'],2):
            before=outside_state(model);require_outside(fresh,before);rng_before=core.state_sha(core.training_rng());packet=o.adapter.packet(context,batches[(0,3693)[index]]);record=core.future_cuda_step(model,optimizer,packet,plan,counts,index,observer=observer);record['skip_update']=False;record['full_clock_binding']=step_binding(plan['canonical_schedule'],index);steps.append(record);del packet;after=outside_state(model);checks=require_outside(fresh,after);need(core.state_sha(core.training_rng())!=rng_before,'TA_MECH_TRAIN_RNG_ADVANCE')
            if index==1:require_tail(record,observer)
            cursor=index+1;before_proof=train.checkpoint_proof(make(cursor));outside_before=outside_state(model)
            if scope=='cold':require_replay_proof(before_proof,read(plan['reference_cursor2_receipt'])['proof'])
            filename=('CURSOR%03d.pt'%cursor)if scope=='reference'else'REPLAYED_CURSOR002.pt';receipt_error=None;receipt_ref=None
            try:receipt_ref=o.development_checkpoint(root,filename,make(cursor),counts,binding)
            except BaseException as exc:receipt_error=exc
            try:
                after_proof=train.checkpoint_proof(make(cursor));outside_after=outside_state(model);io={'cursor':cursor,'before':before_proof,'after':after_proof,'outside_before':outside_before,'outside_after':outside_after,'checks':{'full10_before_after_IO':before_proof==after_proof,'outside_before_after_IO':outside_before==outside_after,'grad_none':outside_after['grad_none']},'receipt':receipt_ref,'error':None if receipt_error is None else type(receipt_error).__name__+':'+str(receipt_error)};io_ref=o.development_publish(root,Path(filename).stem+'_STATE_PROOF.json',io);io_proofs.append(io_ref)
            except BaseException:
                if receipt_error is not None:raise receipt_error
                raise
            if receipt_ref is not None:receipts[str(cursor)]=receipt_ref
            if receipt_error is not None:raise receipt_error
            need(all(io['checks'].values()),'TA_MECH_CHECKPOINT_IO_NONMUTATION');boundaries.append({'logical_index':index,'full_clock_binding':step_binding(plan['canonical_schedule'],index),'before':before,'after':after,'outside_checks':checks,'RNG_before':rng_before,'RNG_after':after_proof['rng_state'],'full10_proof':after_proof,'checkpoint_receipt':receipt_ref})
        observations=[]if observer is None else observer.reports;counts['observer_records']=len(observations);full_proof=train.checkpoint_proof(make(2));need(counts==plan['limits']and torch.cuda.max_memory_reserved()<=plan['execution']['cuda_peak_reserved_bytes_max'],'TA_MECH_EXACT_COUNTS_VRAM');completed=True
    except BaseException as exc:error=exc
    finally:
        for hook in hooks:hook.remove()
        try:
            final=outside_state(model)if model is not None and fresh is not None else None;checks={'completed':completed,'no_error':error is None,'exact_counts':counts==plan['limits'],'all_steps':len(boundaries)==2-plan['starting_cursor'],'all_checkpoint_IO_checks':len(io_proofs)==plan['limits']['checkpoint_writes']and all(all(read(r)['checks'].values())for r in io_proofs),'all_step_checks':all(all(x['outside_checks'].values())for x in boundaries)}
            if final is not None:checks.update({k:fresh[k]==final[k]for k in fresh});checks['grad_none']=final['grad_none']
            observations=[]if observer is None else observer.reports
            obs_ref=o.development_publish(root,'OBSERVATIONS.json',{'observer_enabled':observer is not None,'reports':observations,'logical_full_batch_indices':[]if observer is None else[3693],'technical_only':True,'new_diagnostic_forwards':0});state_ref=o.development_publish(root,'STATE_INVARIANTS.json',{'status':'PASS'if all(checks.values())else'FAILED_CONSUMED','fresh':fresh,'final':final,'checks':checks,'step_boundaries':boundaries,'checkpoint_IO_proofs':io_proofs,'restored_C1_full10_proof':restored,'final_full10_proof':full_proof,'counts':dict(counts)if fresh is not None else None,'state_unavailable':fresh is None,'error':None if error is None else type(error).__name__+':'+str(error),'model_optimizer_modes_RNG_reloaded_as_cleanup':False,'technical_weights_never_MAIN_initializer':True})
        except BaseException as exc:
            if error is None:error=exc
            elif hasattr(error,'add_note'):error.add_note('TA mechanics STATE publication also failed: '+str(exc))
    if error is not None:raise error
    need(completed and all(checks.values()),'TA_MECH_FINAL_STATE');return {'counts':counts,'checkpoint_receipts':receipts,'checkpoint_IO_proofs':io_proofs,'full_cursor2_proof':full_proof,'observations':obs_ref,'state_invariants':state_ref,'stream_binding':stream_ref,'initial_reference':plan['initial_reference'],'starting_cursor':plan['starting_cursor'],'ending_cursor':2,'cold_replay_bit_exact':scope=='cold','observer_off_on_all10_equal':scope=='cold','technical_weights_never_MAIN_initializer':True,'full_TRAIN_epoch_trained':False,'candidate_learning':'NOT_MEASURED','later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'}


def payload_allowlist(plan,root):
    allowed={str(Path(plan['inputs'][k]['path']).resolve())for k in('feature_archive','target_arrays')};allowed.update(str((root/n).resolve())for n in(('CURSOR001.pt','CURSOR002.pt')if plan['lane']=='reference'else('REPLAYED_CURSOR002.pt',)))
    if plan['lane']=='cold':allowed.add(str(Path(plan['inputs'][PREFIX+'reference_checkpoint1']['path']).resolve()))
    return allowed


def hash_allowlist(plan,root):return payload_allowlist(plan,root)|{str(Path(v['path']).resolve())for v in plan['inputs'].values()}


def inspect(sha,scope,admitted=False):
    bound=guard._native_v3_m5_technical_only_mechanics_bound_plan(sha,scope=scope);binding=bound['plan'];plan=read(binding);need(plan==build_plan(scope,plan['metadata']['runtime'],plan['source_commit']),'TA_MECH_EXACT_PLAN');o.recovery_check_inputs(plan);pref=ref(o.POLICY);policy=read(pref);validate_flags(policy,admitted);require_gate(policy.get(STAGES[scope]),binding,scope,admitted);need(not ROOTS[scope].exists()and not ROOTS[scope].is_symlink(),'TA_MECH_FRESH_ROOT');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    if admitted:snapshot(binding,scope,pref)
    return plan,binding,pref,live


def bookends(plan,binding,pref,boots):
    scope=plan['lane'];observed=recovery.observe_boots();checks={'plan':lambda:ref(PLANS[scope])==binding,'sources':lambda:all(ref(REPO/n)['sha256']==h for n,h in plan['source_owners'].items()),'inputs':lambda:all(ref(v['path'])==v for v in plan['inputs'].values())and snapshot(binding,scope,pref)['sha256']==pref['sha256'],'policy':lambda:ref(o.POLICY)==pref,'boots':lambda:recovery.boot_matches(boots,observed),'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit']};book={};errors={}
    for key,check in checks.items():
        try:book[key]=bool(check())
        except BaseException as exc:book[key]=False;errors[key]={'type':type(exc).__name__,'message':str(exc)[:2400]}
    return book,{'claimed_boots':boots,'boot_observation':observed,'check_errors':errors}


def run(sha,scope):
    require_scope(scope);execution=guard.require_native_v3_m5_technical_only_mechanics_execution(plan_sha256=sha,scope=scope);plan,binding,pref,live=inspect(sha,scope,True);root=ROOTS[scope];root.mkdir(exist_ok=False);boots={k:live[k]for k in('physical_windows_boot_id','wsl_boot_id')};started=time.monotonic();claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':NAMES[scope],'lane':scope,'policy_at_claim':pref,'admitted_policy_snapshot':snapshot(binding,scope,pref),'execution':execution,'boots':boots,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False});report=None;error=None
    def stop(*args):raise TimeoutError('TA_MECH_INTERNAL_WALL_OR_SIGNAL')
    handlers={sig:signal.getsignal(sig)for sig in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for sig in handlers:signal.signal(sig,stop)
    signal.setitimer(signal.ITIMER_REAL,plan['execution']['internal_seconds'])
    try:
        import torch
        allowed=payload_allowlist(plan,root);cp_allowed={p for p in allowed if Path(p).suffix=='.pt'};npz_allowed={str(Path(plan['inputs'][k]['path']).resolve())for k in('feature_archive','target_arrays')};torch_load=torch.load;np_load=o.np.load;torch.load=lambda file,*a,**kw:checked_checkpoint_load(torch_load,cp_allowed,file,*a,**kw);o.np.load=lambda file,*a,**kw:checked_numpy_load(np_load,npz_allowed,file,*a,**kw);audit_allowed=hash_allowlist(plan,root);sys.addaudithook(lambda e,a:o.development_io_audit(audit_allowed,e,a));o.recovery_check_inputs(plan,physical=True);report=physical(plan,binding,root,live);need(core.common.firewall_state()['denied_attempts']==0,'TA_MECH_ZERO_FIREWALL_DENIALS')
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);state_error=None
        if error is not None and not(root/'STATE_INVARIANTS.json').exists():
            try:o.development_publish(root,'STATE_INVARIANTS.json',{'status':'FAILED_CONSUMED','counts':None,'fresh':None,'final':None,'state_unavailable':True,'error':error,'model_optimizer_modes_RNG_reloaded_as_cleanup':False})
            except BaseException as exc:state_error=type(exc).__name__+':'+str(exc)
        book,evidence=bookends(plan,binding,pref,boots);error=error or(None if all(book.values())else'TA_MECH_BOOKEND_FAILED');extra={'state_invariants':ref(root/'STATE_INVARIANTS.json')}if(root/'STATE_INVARIANTS.json').is_file()else{};rr=o.development_publish(root,'RESULT.json',{'status':STATUS_COMPLETE[scope]if error is None else'FAILED_CONSUMED','plan':binding,'run_id':NAMES[scope],'lane':scope,'claim':claim,'report':report,'error':error,'bookends':book,'bookend_evidence':evidence,'state_publication_error':state_error,'elapsed_seconds':time.monotonic()-started,'technical_weights_never_MAIN_initializer':True,'test_data_used':False,'candidate_learning':'NOT_MEASURED','later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN',**extra});tr=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':rr,'remaining_invocations':0,'relaunch_allowed':False})
        for sig,handler in handlers.items():signal.signal(sig,handler)
    if error:raise RuntimeError(error)
    return {'result':rr,'terminal':tr}


def main():
    parser=argparse.ArgumentParser();parser.add_argument(FLAG,required=True);parser.add_argument('--mode',choices=SCOPES,required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args();sha=args.v3_m5_technical_only_mechanics_plan_sha256;scope=args.mode;need(sys.argv[1:]==[FLAG,sha,'--mode',scope]+(['--preflight']if args.preflight else[]),'TA_MECH_EXACT_CLI')
    if args.preflight:
        guard.require_native_v3_m5_technical_only_mechanics_execution(plan_sha256=sha,scope=scope);plan,binding,pref,live=inspect(sha,scope,False);import torch;need(not torch.cuda.is_initialized(),'TA_MECH_PREFLIGHT_NO_CUDA');print(json.dumps({'status':STATUS_PREFLIGHT,'lane':scope,'plan':binding,'policy':pref,'physical_input_identity':plan['physical_input_identity'],'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':ROOTS[scope].exists()}))
    else:print(json.dumps(run(sha,scope),sort_keys=True))


if __name__=='__main__':main()
