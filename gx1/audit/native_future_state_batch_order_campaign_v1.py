"""Exactly two whole-batch-order passes; old campaigns and numerical owners stay closed."""
from pathlib import Path
import argparse,copy,json,re,signal,subprocess,sys,time
import numpy as np
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
if __name__=='__main__':install_native_m5_direction_io_firewall()
from gx1.audit import native_future_state_m5_side_mean_campaign_v1 as previous
from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
from gx1.audit import native_future_state_accuracy_bias_evaluation_v1 as evaluation
core=previous.core;o=previous.o;cold=previous.cold;need=previous.need;read=o.read;ref=o.ref;REPO=previous.REPO
E=Path('/home/andre2/GX1_RUNS/GX1_NATIVE_TA_BATCH_ORDER_PREPARATION_20261130_002')
DESIGN={'path':str(E/'SOURCE_DESIGN.json'),'sha256':'15a2246b085d2911cf53c029477eb6796f8ce2e024ea75638198ea1dab9c733c'}
CAMPAIGN='NATIVE_V3_M5_TECHNICAL_ONLY_BATCH_ORDER_TWO_PASS_20261130_001'
GLOBAL_FLAGS=previous.GLOBAL_FLAGS
ROLES=('qualification_reference','qualification_interrupted','qualification_cold','epoch','resume')
FLAGS=('--batch-order-plan-json','--batch-order-plan-sha256')
NEW_OWNERS={'gx1/audit/native_future_state_batch_order_campaign_v1.py','tests/test_native_future_state_batch_order_campaign_v1.py','tests/test_native_batch_order_execution_guard_v1.py'}


def batch_order(canonical):
    need(canonical['rows']==354550 and canonical['batches_per_pass']==3694,'ORDER_WHOLE_TRAIN_CLOCK')
    p=np.random.Generator(np.random.PCG64(20261130)).permutation(3694).tolist()
    return engine.train.seal({'schema_version':'gx1_native_m5_fixed_whole_batch_order_v1','private_seed':20261130,
        'authorized_passes':2,'canonical_schedule_sha256':canonical['contract_sha256'],'logical_original_batch_ids':p+p})


def operational_source_bridge():
    from gx1.contracts.gx1_capped_execution_v1 import native_ta_batch_order_guard_source_bridge
    d=read(DESIGN);old=d['before_source'];name='gx1/audit/native_future_state_m5_side_mean_campaign_engine_v1.py'
    return {'engine':engine.batch_order_engine_source_bridge(old[name]),'guard':native_ta_batch_order_guard_source_bridge({n:b['sha256']for n,b in old.items()if n!=name})}


def source_qualification(binding):
    d=read(DESIGN);prior=read(d['previous_source_qualification']);q=read(binding)
    need(binding['path']==str(E/'SOURCE_QUALIFICATION.json')and q.get('schema_version')=='gx1_native_ta_batch_order_source_qualification_v1'
        and q.get('status')=='PASS_SOURCE_ONLY'and q.get('source_design')==DESIGN
        and q.get('previous_source_qualification')==d['previous_source_qualification'],'ORDER_SOURCE_QUALIFICATION')
    need(set(q['source_owners'])==set(prior['source_owners'])|NEW_OWNERS,'ORDER_EXACT_SOURCE_INVENTORY')
    for name,digest in prior['source_owners'].items():
        if name in d['before_source']:
            b=d['before_source'][name];need(ref(b['path'])==b and b['sha256']==digest,'ORDER_AUTHENTIC_BEFORE')
        else:need(q['source_owners'][name]==digest,'ORDER_UNCHANGED_NUMERICAL_OWNER:'+name)
    for name,digest in q['source_owners'].items():
        p=REPO/name;need(type(name)is str and not Path(name).is_absolute()and '..'not in Path(name).parts and p.is_file()
            and not p.is_symlink()and p.resolve()==p and ref(p)['sha256']==digest,'ORDER_CURRENT_SOURCE:'+name)
    need(q.get('operational_source_bridge')==operational_source_bridge(),'ORDER_EXACT_SOURCE_BRIDGE')
    t=q.get('focused_tests',{});need(type(t.get('passed'))is int and t['passed']>0 and t.get('failed')==0 and t.get('exit_code')==0 and t.get('receipts'),'ORDER_FOCUSED_TESTS')
    for b in t['receipts']:need(ref(b['path'])==b,'ORDER_TEST_RECEIPT')
    z=q.get('forbidden_attempt_counts',{});need(set(z)==evaluation.ZERO_TRAPS and all(type(v)is int and v==0 for v in z.values()),'ORDER_METADATA_ONLY')
    return d,q


def campaign_registry(policy):
    value=policy.get(read(DESIGN)['stage'],{}).get('campaign_registry')
    if value is None:return None
    need(type(value)is dict and type(value.get('global_optimizer_updates'))is int and 0<=value['global_optimizer_updates']<=7388
        and type(value.get('completed_epochs'))is int and 0<=value['completed_epochs']<=2 and type(value.get('last_sequence'))is int
        and value.get('phase')in('TRAIN','VAL_PENDING','EPOCH_COMPLETE'),'ORDER_TYPED_FINITE_REGISTRY')
    for key in('origin_plan','latest_segment','latest_checkpoint'):need(type(value.get(key))is dict and set(value[key])=={'path','sha256'},'ORDER_REGISTRY_REFERENCE')
    return value


def power_guard_checkpoint_evidence(plan_ref,result_ref,terminal_ref,guard_ref,checkpoint_ref):
    """Accept the failed producer's durable LAST, never call the stop a success."""
    import math
    plan=read(plan_ref);result=read(result_ref);terminal=read(terminal_ref);root=Path(plan['output_root'])
    need(plan['role']in('epoch','resume')and plan['campaign_id']==CAMPAIGN and plan['qualification_only']is False
        and result_ref==ref(root/'RESULT.json')and terminal_ref==ref(root/'TERMINAL.json')
        and result['plan']==terminal['plan']==plan_ref and result['claim']==terminal['claim']==ref(root/'CLAIM.json')
        and terminal['result']==result_ref and terminal['status']==result['status']=='FAILED_CONSUMED'
        and type(terminal['exit_code'])is int and terminal['exit_code']==1
        and terminal['remaining_invocations']==0 and terminal['relaunch_allowed']is False
        and result['error']=='InterruptedError: BATCH_ORDER_SIGNAL_15','POWER_RECOVERY_AUTHENTIC_FAILED_SIGTERM')
    claim=read(result['claim']);need(claim['plan']==plan_ref,'POWER_RECOVERY_CLAIM')
    core.future_cpu_parent_stopped(claim['process_identity'])
    need(set(result['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in result['bookends'].values())
        and type(result['firewall_denied_attempts'])is int and result['firewall_denied_attempts']==0
        and result['test_data_used']is False,'POWER_RECOVERY_CLEAN_BOOKENDS')
    path=Path(guard_ref['path']);need(path.parent==root.parent and path.name.startswith('.'+plan['run_id']+'.guard.')
        and ref(path)==guard_ref and not path.is_symlink(),'POWER_RECOVERY_AUTHENTIC_GUARD')
    lines=path.read_text().splitlines();stops=[x for x in lines if re.search(r'\bevent=stop\b',x)]
    fatals=[x for x in lines if re.search(r'\bevent=fatal\b',x)]
    need(len(stops)==len(fatals)==1,'POWER_RECOVERY_EXACT_POWER_STOP')
    reasons=re.findall(r'\breason=([A-Za-z0-9_]+)',stops[0]);need(len(reasons)==1,'POWER_RECOVERY_EXACT_POWER_STOP')
    reason=reasons[0];telemetry=reason=='telemetry_unavailable'
    message='CUDA telemetry became unavailable'if telemetry else'GPU safety threshold breached: power_draw'
    need(reason in('power_draw','telemetry_unavailable')and 'message='+message+' telemetry_samples='in fatals[0]
        and re.findall(r'\bpid=(\d+)\b',stops[0])==[str(claim['process_identity']['pid'])],'POWER_RECOVERY_EXACT_POWER_STOP')
    def value(name):
        values=re.findall(r'\b'+re.escape(name)+r'=(-?\d+(?:\.\d+)?)\b',fatals[0])
        need(len(values)==1 and math.isfinite(float(values[0])),'POWER_RECOVERY_REQUIRED_SENSOR:'+name)
        return float(values[0])
    limits=plan['execution'];actual={k:value(k)for k in('peak_core_temp_c','peak_memory_temp_c','peak_power_draw_w',
        'peak_memory_used_mib','peak_cpu_temp_c','peak_cpu_package_power_w','min_host_available_bytes','min_host_commit_headroom_bytes','telemetry_samples')}
    # These are historical observed samples, never a claim of current hardware readiness.
    draw_ok=(0<=actual['peak_power_draw_w']<=limits['GPU_draw_stop_W'])if telemetry else actual['peak_power_draw_w']>limits['GPU_draw_stop_W']
    need(actual['telemetry_samples']>0 and draw_ok
        and actual['peak_core_temp_c']<limits['GPU_core_stop_C']and actual['peak_memory_temp_c']<limits['GPU_memory_stop_C']
        and actual['peak_memory_used_mib']*1024**2<limits['cuda_peak_reserved_bytes_max']
        and actual['peak_cpu_temp_c']<limits['CPU_stop_C']and actual['peak_cpu_package_power_w']<limits['CPU_package_stop_W']
        and actual['min_host_available_bytes']>=limits['host_min_available_bytes']
        and actual['min_host_commit_headroom_bytes']>=limits['host_min_commit_headroom_bytes'],'POWER_RECOVERY_OTHER_BOUNDS_HEALTHY')
    from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
    checked=engine.require_campaign_checkpoint_envelope(checkpoint_ref,initial_score=plan['initial_score'],trajectory=plan['metadata']['trajectory'])
    iv_ref=ref(root/'CAMPAIGN_STATE_INVARIANTS.json');iv=read(iv_ref);state=checked['state']
    need(iv['checkpoint_receipts']and iv['checkpoint_receipts'][-1]==checkpoint_ref
        and checked['envelope']['execution_plan']==plan_ref and checked['envelope']['original_plan']==(plan['campaign_binding']or plan_ref)
        and state['campaign_id']==CAMPAIGN and state['qualification_only']is False and state['phase']not in('EARLY_STOP','MAX_EPOCHS')
        and type(iv['counts']['optimizer_steps'])is int and state['global_optimizer_updates']<=plan['starting_cursor']+iv['counts']['optimizer_steps']
        and iv['firewall_denied_attempts']==0,'POWER_RECOVERY_DURABLE_LAST_ONLY')
    need(ref(checked['checkpoint']['path'])==checked['checkpoint'],'POWER_RECOVERY_CHECKPOINT_PT_SHA')
    proofs=[v for v in iv['checkpoint_IO_proofs']if v['receipt']==checkpoint_ref]
    need(len(proofs)==1 and proofs[0]['before']==proofs[0]['after']==checked['envelope']['proof'],'POWER_RECOVERY_DURABLE_FULL10_IO')
    need(all(iv['counts'][k]==0 for k in('normalization_fits','prior_fits','TEST_rows','GC_rows','M1_rows')),'POWER_RECOVERY_FORBIDDEN_COUNTERS')
    evidence={'schema_version':'gx1_campaign_verified_power_stop_checkpoint_v1','status':'FAILED_POWER_GUARD_WITH_RECOVERABLE_LAST',
        'plan':plan_ref,'result':result_ref,'terminal':terminal_ref,'claim':result['claim'],'hardware_guard_log':guard_ref,
        'invariants':iv_ref,'checkpoint':checkpoint_ref,'durable_cursor':state['global_optimizer_updates'],
        'actual_optimizer_updates':plan['starting_cursor']+iv['counts']['optimizer_steps'],
        'actual_segment_optimizer_updates':iv['counts']['optimizer_steps'],'raw_stop_reason':'power_draw','raw_stop_or_fatal':True,
        'raw_failure_preserved':True,'other_observed_bounds_healthy':actual,'future_fresh_preflight_required':True}
    if telemetry:
        evidence.update(schema_version='gx1_campaign_verified_telemetry_stop_checkpoint_v1',status='FAILED_TELEMETRY_GUARD_WITH_RECOVERABLE_LAST',
            raw_stop_reason=reason,telemetry_available_at_stop=False,hardware_accepted=False,recovery_scope='checkpoint_eligibility_only',
            future_fresh_signed_preflight_required=True)
    return evidence


guard_checkpoint_evidence=power_guard_checkpoint_evidence


def require_checkpoint(binding,*,production=True):
    d=read(DESIGN);base=read(d['parent_MAIN_plan']);checked=engine.require_campaign_checkpoint_envelope(binding,initial_score=base['initial_score'])
    e=checked['envelope'];state=checked['state'];root=Path(checked['checkpoint']['path']).parent;claim_ref=ref(root/'CLAIM.json');claim=read(claim_ref);producer=read(claim['plan'])
    need(producer['source_design']==DESIGN and producer['campaign_id']==state['campaign_id']==CAMPAIGN
        and e['execution_plan']==claim['plan']and e['original_plan']==(producer['campaign_binding']or claim['plan'])
        and checked['generic_receipt']['trajectory_sha256']==producer['metadata']['trajectory']['contract_sha256']
        and producer['output_root']==str(root)and root.parent==Path('/home/andre2/GX1_RUNS')
        and state['qualification_only']is(not production)and producer['qualification_only']is(not production),'ORDER_AUTHENTIC_SAME_SCOPE_CHECKPOINT')
    core.future_cpu_parent_stopped(claim['process_identity']);result_ref=ref(root/'RESULT.json');terminal_ref=ref(root/'TERMINAL.json');result=read(result_ref);terminal=read(terminal_ref)
    need(result['plan']==terminal['plan']==claim['plan']and result['claim']==terminal['claim']==claim_ref and terminal['result']==result_ref
        and terminal['remaining_invocations']==0 and terminal['relaunch_allowed']is False
        and set(result['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(x is True for x in result['bookends'].values())
        and result['firewall_denied_attempts']==0 and result['test_data_used']is False,'ORDER_CLOSED_PARENT_BOOKENDS')
    policy=read(ref(o.POLICY));gate=policy[producer['stage']];acceptance=read(gate['acceptance'])
    need(gate['plan']==claim['plan']and gate['remaining_invocations']==0 and all(gate.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','development_VAL_authorized','relaunch_allowed'))
        and acceptance['plan']==claim['plan']and acceptance['claim']==claim_ref and acceptance['result']==result_ref and acceptance['terminal']==terminal_ref,'ORDER_EXACT_CLOSED_PARENT_GATE')
    need(producer['source_qualification']==ref(E/'SOURCE_QUALIFICATION.json')
        and producer['source_owners']==read(producer['source_qualification'])['source_owners'],'ORDER_AUTHENTIC_PARENT_SOURCE_GENERATION')
    if terminal['status']=='COMPLETE':
        need(result['status']=='COMPLETE_NATIVE_TA_BATCH_ORDER_SEGMENT'and terminal['exit_code']==0 and result['error']is None
            and gate['status']=='CLOSED_CONSUMED_COMPLETE'and acceptance['status']=='PASS'
            and acceptance['hardware']['accepted']is True and acceptance['hardware']['stop_or_fatal']is False,'ORDER_COMPLETE_PARENT')
    else:
        need(terminal['status']==result['status']=='FAILED_CONSUMED'and terminal['exit_code']==1
            and result['error']in('InterruptedError: BATCH_ORDER_SIGNAL_2','InterruptedError: BATCH_ORDER_SIGNAL_14','InterruptedError: BATCH_ORDER_SIGNAL_15'),'ORDER_AUTHENTIC_FAILED_SIGTERM')
        if producer['role']=='qualification_interrupted':
            sent=read(acceptance['root_signal_receipt']);barrier=read(ref(root/'INTERRUPTION_READY.json'))
            need(gate['status']=='CLOSED_CONSUMED_EXPECTED_INTERRUPTED'and acceptance['status']=='EXPECTED_INTERRUPTED'
                and acceptance['hardware']['child_exit_code']==1 and acceptance['hardware']['stop_or_fatal']is False
                and result['error']=='InterruptedError: BATCH_ORDER_SIGNAL_15'and sent['actual_pidfd_SIGTERM']is True and sent['claim']==claim_ref and sent['plan']==claim['plan']
                and barrier['checkpoint']==binding and barrier['claim']==claim_ref,'ORDER_EXPECTED_ROOT_SIGTERM')
        else:
            need(production and gate['status']=='CLOSED_CONSUMED_FAILED_INTERRUPTED'and acceptance['status']=='FAILED_STOPPED_RECOVERABLE_CHECKPOINT','ORDER_RECOVERABLE_FAILED_PARENT')
            if acceptance['hardware']['stop_or_fatal']is True:
                need(read(acceptance['resource_guard_checkpoint_evidence'])==power_guard_checkpoint_evidence(claim['plan'],result_ref,terminal_ref,acceptance['hardware_guard_log'],binding),'ORDER_RESOURCE_GUARD_CHECKPOINT')
            else:need(acceptance['hardware']['stop_or_fatal']is False and acceptance['hardware']['child_exit_code']==1,'ORDER_CLEAN_SIGNAL_PARENT')
    required=[binding,e['generic_receipt'],e['campaign_state'],checked['checkpoint'],claim['plan'],claim_ref,result_ref,terminal_ref,gate['acceptance']]
    if acceptance['hardware']['stop_or_fatal']is True:required.extend([acceptance['resource_guard_checkpoint_evidence'],acceptance['hardware_guard_log']])
    backup=cold.require_backup(gate['final_backup'],required,producer['source_owners']);need(backup['run_id']==producer['run_id']and backup['label']=='FINAL','ORDER_PHYSICAL_PARENT_FINAL')
    if production:
        registry=campaign_registry(policy);need(registry is not None and registry['latest_checkpoint']==binding
            and registry['origin_plan']==e['original_plan']and 0<=state['global_optimizer_updates']<=7388
            and(state['global_optimizer_updates']<7388 or state['phase']=='VAL_PENDING'),'ORDER_ONLY_CURRENT_UNFINISHED_LAST')
    return e,state,producer


def require_qualification(binding,source_qualification_ref):
    value=read(binding);need(binding['path']==str(E/'QUALIFICATION_ACCEPTANCE.json')
        and value.get('schema_version')=='gx1_native_ta_batch_order_qualification_acceptance_v1'and value.get('status')=='PASS'
        and value.get('source_design')==DESIGN and value.get('source_qualification')==source_qualification_ref
        and value.get('full10_reference_vs_cold_equal')is True and value.get('technical_weights_never_MAIN_initializer')is True,'ORDER_ACTUAL_QUALIFICATION_REQUIRED')
    refs=value['checkpoint_refs'];observed={}
    for role,key,cursor in(('reference','reference_C2',2),('interrupted','interrupted_C1',1),('cold','cold_C2',2)):
        e,s,p=require_checkpoint(refs[key],production=False);need(p['role']=='qualification_'+role and s['global_optimizer_updates']==cursor,'ORDER_QUAL_ROLE_CURSOR')
        gate=read(ref(o.POLICY))[p['stage']];need(value['per_role'][role]==gate['acceptance'],'ORDER_QUAL_ACCEPTANCE_BINDING');observed[role]=e
    need(observed['reference']['proof']==observed['cold']['proof'],'ORDER_ACTUAL_COLD_ALL10_EQUAL')
    return value


def build_plan(role,runtime,source_qualification_ref,*,run_id,parent_checkpoint=None,_claimed=False):
    d,q=source_qualification(source_qualification_ref);need(role in ROLES,'ORDER_ROLE');production=role in('epoch','resume')
    token={'qualification_reference':'QUAL_REFERENCE','qualification_interrupted':'QUAL_INTERRUPTED','qualification_cold':'QUAL_COLD','epoch':'EPOCH','resume':'RESUME'}[role]
    need(re.fullmatch('NATIVE_TA_BATCH_ORDER_'+token+r'_20261130_[0-9]{3}',run_id)is not None
        and(production or run_id==d['qualification']['run_ids'][token]),'ORDER_EXACT_RUN_ID')
    base=read(d['parent_MAIN_plan']);canonical=base['schedule'];order=batch_order(canonical);engine.require_batch_order(order,canonical)
    state=parent=None
    if parent_checkpoint is not None:_,state,parent=require_checkpoint(parent_checkpoint,production=production)
    need((parent_checkpoint is None)==(role in('epoch','qualification_reference')),'ORDER_EXPLICIT_PARENT')
    if role=='epoch':
        need(campaign_registry(read(ref(o.POLICY)))is None and not any(p for p in Path('/home/andre2/GX1_RUNS').glob('NATIVE_TA_BATCH_ORDER_EPOCH_20261130_*')if not(_claimed and p.name==run_id)),'ORDER_ONE_FRESH_FACTORY')
        for name,g in read(ref(o.POLICY)).items():
            if type(g)is dict and name!=run_id.lower()and g.get('source_design')==DESIGN:need(g.get('role')!='epoch','ORDER_NO_SECOND_FACTORY_GATE')
    if role=='qualification_interrupted':need(parent['role']=='qualification_reference'and state['global_optimizer_updates']==0,'ORDER_SHARED_REFERENCE_INITIAL')
    if role=='qualification_cold':need(parent['role']=='qualification_interrupted'and state['global_optimizer_updates']==1,'ORDER_ACTUAL_INTERRUPTED_C1')
    start=0 if state is None else state['global_optimizer_updates'];phase='BASELINE_VAL_PENDING'if state is None else state['phase']
    end=(1 if role=='qualification_interrupted'else 2)if not production else start if phase=='VAL_PENDING'else min(7388,(start//3694+1)*3694)
    need(0<=start<=end<=7388 and(not production or start<7388 or phase=='VAL_PENDING'and start==end==7388),'ORDER_FIXED_TWO_PASS_BOUND')
    schedule=engine.campaign_schedule(canonical);schedule=engine.train.seal({**{k:v for k,v in schedule.items()if k!='contract_sha256'},'shuffle':True,'authorized_passes':2})
    trajectory=engine.train.seal({'schema_version':'gx1_native_m5_batch_order_campaign_trajectory_v1','source_design':DESIGN,
        'campaign_id':CAMPAIGN,'qualification_only':not production,'batch_order':order,'schedule':schedule,
        'model_contract':base['model_contract'],'recipe':base['recipe'],'runtime_compatibility':{k:base['metadata']['runtime'][k]for k in('gpu','library_versions')}})
    inputs=copy.deepcopy(base['inputs']);inputs.update(batch_order_design=DESIGN,batch_order_source_qualification=source_qualification_ref,validation_manifest=d['development_VAL_manifest'])
    val=read(d['development_VAL_manifest']);inputs['development_VAL_targets']=val['target_arrays']
    if parent_checkpoint:
        e=read(parent_checkpoint);inputs.update(campaign_checkpoint_receipt=parent_checkpoint,checkpoint_receipt=e['generic_receipt'],checkpoint=e['checkpoint'],campaign_state=e['campaign_state'])
    qa=None
    if production:qa=ref(E/'QUALIFICATION_ACCEPTANCE.json');require_qualification(qa,source_qualification_ref);inputs['batch_order_qualification']=qa
    archive_count=(2 if state is None else 1)if production else 0
    execution=copy.deepcopy(d['execution'])
    if not production:execution.update(outer_seconds=1800,internal_seconds=1770)
    plan=copy.deepcopy(base);plan.update(schema_version='gx1_native_ta_batch_order_campaign_plan_v1',run_id=run_id,stage=run_id.lower(),role=role,lane='batch_order',
        output_root=str(Path('/home/andre2/GX1_RUNS')/run_id),source_design=DESIGN,source_qualification=source_qualification_ref,source_owners=q['source_owners'],
        source_commit=runtime['source_commit'],metadata={'runtime':runtime,'target_contract':base['metadata']['target_contract'],'trajectory':trajectory},schedule=schedule,canonical_schedule=canonical,
        campaign_id=CAMPAIGN,campaign={'campaign_id':CAMPAIGN,'max_epochs':30,'batches_per_epoch':3694,'TRAIN_rows':354550,'TEST_read_allowed':False,
            'early_stopping':copy.deepcopy(previous.EARLY),'development_VAL':{'start_inclusive':'2026-01-01','end_exclusive':'2026-07-01','rows':34934,'manifest':d['development_VAL_manifest']}},
        authorized_passes=2,authorized_optimizer_updates=7388,batch_order=order,campaign_contract={**engine.CONTRACT,'shuffle':True},
        starting_cursor=start,ending_cursor=end,resume_phase=phase,qualification_only=not production,qualification_VAL_rows=16,
        technical_weights_never_MAIN_initializer=not production,parent_campaign_checkpoint=parent_checkpoint,
        campaign_binding=read(parent_checkpoint)['original_plan']if parent_checkpoint else None,campaign_qualification=qa,
        validation_manifest=d['development_VAL_manifest'],validation_archive_count=archive_count,
        archive_names=(['BASELINE_VAL_LOGITS.npz','EPOCH001_VAL_LOGITS.npz']if state is None else['EPOCH%03d_VAL_LOGITS.npz'%(end//3694)])if production else[],
        initial_state=base['inputs']['technical_only_full_train_own_INITIAL_STATE'],inputs=inputs,execution=execution)
    plan['metadata_input_roles']=sorted(k for k,b in inputs.items()if Path(b['path']).suffix=='.json')
    plan['payload_stat']={k:{'size':Path(b['path']).stat().st_size,'mtime_ns':Path(b['path']).stat().st_mtime_ns}for k,b in inputs.items()if Path(b['path']).suffix in('.npz','.pt')}
    plan['limits']=engine.operation_limits(plan,validation_archive_count=archive_count);plan['checkpoint_names']=engine.checkpoint_names(plan)
    return plan


def gate_plan(binding,admitted=False):
    p=read(binding);production=p['role']in('epoch','resume')
    return {'status':'ADMITTED_EXACT_NATIVE_TA_BATCH_ORDER'if admitted else'PREPARED_CLOSED_NOT_ADMITTED','plan':binding,'role':p['role'],'source_design':DESIGN,
        'execution_authorized':admitted,'training_authorized':admitted,'optimizer_authorized':admitted and p['ending_cursor']>p['starting_cursor'],
        'main_fit_authorized':admitted and production and p['ending_cursor']>p['starting_cursor'],'development_VAL_authorized':admitted and production,
        'remaining_invocations':int(admitted),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False}


def inspect(*,plan_path,plan_sha256,admitted=False,_claimed=False):
    need(type(admitted)is bool and type(_claimed)is bool,'ORDER_TYPED_INSPECTION');path=Path(plan_path);binding={'path':str(path),'sha256':plan_sha256};p=read(binding);root=Path(p['output_root'])
    need(Path.cwd()==REPO and path==REPO/'configs/research'/(p['run_id']+'.json')and path.resolve()==path and not path.is_symlink()
        and root==Path('/home/andre2/GX1_RUNS')/p['run_id']and not root.is_symlink(),'ORDER_CANONICAL_PATHS')
    if _claimed:
        claim=read(ref(root/'CLAIM.json'));need(admitted and claim['plan']==binding and claim['process_identity']==core.future_cpu_process_identity(),'ORDER_OWN_CLAIM')
    else:need(not root.exists(),'ORDER_FRESH_ROOT')
    need(p==build_plan(p['role'],p['metadata']['runtime'],p['source_qualification'],run_id=p['run_id'],parent_checkpoint=p['parent_campaign_checkpoint'],_claimed=_claimed),'ORDER_CANONICAL_PLAN')
    need(subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()=='work/gx1-current'
        and subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==p['source_commit'],'ORDER_CURRENT_BRANCH_HEAD')
    pref=ref(o.POLICY);policy=read(pref);production=p['role']in('epoch','resume');d=read(DESIGN);work=policy['current_work']
    expected={k:admitted and(i<3 or i<5 and production)for i,k in enumerate(GLOBAL_FLAGS)}
    need(all(policy[k]is v for k,v in expected.items())and work.get('active_stage')==work.get('current_research_id')==d['stage'],'ORDER_EXACT_GLOBAL_FLAGS')
    for name,g in policy.items():
        if not(name.startswith('native_')and name!=p['stage']and type(g)is dict):continue
        need(all(k not in g or g[k]is False for k in('execution_authorized','evaluation_authorized','training_authorized','optimizer_authorized','main_fit_authorized','development_VAL_authorized','relaunch_allowed'))
            and('remaining_invocations'not in g or type(g['remaining_invocations'])is int and g['remaining_invocations']==0),'ORDER_OTHER_ROUTES_CLOSED')
        for lane in g.get('lane_gates',g.get('phase_gates',{})).values():need(lane.get('remaining_invocations')==0 and all(lane.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed')),'ORDER_OTHER_LANES_CLOSED')
    g=policy[p['stage']];expected_gate=gate_plan(binding,admitted)
    need(type(g.get('remaining_invocations'))is int and all(g.get(k)is v if type(v)is bool else g.get(k)==v for k,v in expected_gate.items()),'ORDER_EXACT_ONE_USE_GATE')
    snap=E/(p['run_id']+'_ADMITTED_POLICY.json')
    if admitted:
        need(ref(snap)['sha256']==pref['sha256'],'ORDER_SNAPSHOT_FIRST');proof=read(g['preflight']);raw=proof['preflight']
        need(proof['status']=='PASS_METADATA_ONLY'and proof['canonical_outer_exit0']is True and raw['status']=='PREFLIGHT_NATIVE_TA_BATCH_ORDER_METADATA_ONLY'
            and raw['plan']==binding and all(type(raw[k])is int and raw[k]==0 for k in('models','optimizers','payloads_decoded'))
            and raw['CUDA_initialized']is raw['CLAIM_created']is False,'ORDER_EXACT_PREFLIGHT')
        for k in('hardware_guard_log','stdio_log','launch_log'):need(ref(proof[k]['path'])==proof[k],'ORDER_PREFLIGHT_LOG')
        need(proof['hardware']['accepted']is True and proof['hardware']['stop_or_fatal']is False and proof['hardware']['child_exit_code']==0,'ORDER_PREFLIGHT_HARDWARE')
        required=[binding,DESIGN,p['source_qualification'],g['preflight']]+[p['inputs'][k]for k in p['metadata_input_roles']]
        backup=cold.require_backup(g['source_backup'],required,p['source_owners']);need(backup['label']=='SOURCE'and backup['run_id']==p['run_id'],'ORDER_SOURCE_BACKUP')
    else:need(not snap.exists(),'ORDER_PREFLIGHT_NO_SNAPSHOT')
    for k in p['metadata_input_roles']:read(p['inputs'][k])
    for k,v in p['payload_stat'].items():
        f=Path(p['inputs'][k]['path']);st=f.stat();need(f.resolve()==f and not f.is_symlink()and {'size':st.st_size,'mtime_ns':st.st_mtime_ns}==v,'ORDER_PAYLOAD_STAT')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(p['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':p,'output_root':str(root),'preflight':not admitted,'role':p['role'],'policy':pref,'live_runtime':live}


def validation_evaluator(model,context,validation_owner,*,make_checkpoint,cursor,counts,root,label,qualification_rows=None):
    from gx1.audit import native_future_state_accuracy_bias_metrics_v1 as metrics
    need(qualification_rows is None,'ORDER_MAIN_CAPTURE_ONLY')
    before=engine.train.checkpoint_proof(make_checkpoint(cursor));outside=engine.qualified.outside_state(model)
    value,outputs=evaluation.score_validation(model,context,validation_owner,make=make_checkpoint,cursor=cursor,counts=counts,root=root,label=label)
    arrays,masks=evaluation.paired_arrays(context,outputs,context['fold_upper_ns'])
    archive=o.development_logits(root,label+'_VAL',context['truth']['issue_ns'],arrays,counts)
    summary=metrics.summarize(logits=outputs,truth={k:context['truth'][k]for k in('side_up','activity')},masks=masks,
        issue_ns=context['truth']['issue_ns'],prior=context['prior'],target_start_ns=context['truth']['target_start_ns'])
    need(abs(summary['conditional_side_metrics']['per_TF']['M5']['log_loss_mean']-value['metric'])<=1e-6,'ORDER_ORIGINAL_F32_BCE_AGREEMENT')
    o.development_publish(root,label+'_PAIRED_METRICS.json',{'source_design':DESIGN,'paired_archive':archive,'metrics':summary,'original_F32_M5_BCE':value['metric'],'validation':value['report']})
    need(engine.train.checkpoint_proof(make_checkpoint(cursor))==before,'ORDER_CAPTURE_REPORT_FULL10_UNCHANGED')
    engine.qualified.require_outside(outside,engine.qualified.outside_state(model))
    return value


def run(plan_path,plan_sha256):
    from gx1.contracts.gx1_capped_execution_v1 import require_native_ta_batch_order_execution
    execution=require_native_ta_batch_order_execution(plan_sha256=plan_sha256);observed=inspect(plan_path=plan_path,plan_sha256=plan_sha256,admitted=True)
    p=observed['plan_value'];binding=observed['plan'];policy=observed['policy'];live=observed['live_runtime'];root=Path(p['output_root']);root.mkdir(exist_ok=False)
    claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'role':p['role'],'policy_at_claim':policy,'execution':execution,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False})
    report=error=None;began=time.monotonic();handlers={s:signal.getsignal(s)for s in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    def stop(sig,*_):raise InterruptedError('BATCH_ORDER_SIGNAL_'+str(sig))
    for s in handlers:signal.signal(s,stop)
    signal.setitimer(signal.ITIMER_REAL,p['execution']['internal_seconds'])
    try:
        allowed={str(Path(b['path']).resolve())for b in p['inputs'].values()if Path(b['path']).suffix in('.npz','.pt')};allowed.update(str(root/n)for n in p['checkpoint_names']+p['archive_names'])
        sys.addaudithook(lambda event,args:o.development_io_audit(allowed,event,args))
        for b in p['inputs'].values():need(ref(b['path'])==b,'ORDER_BEFORE_INPUT_SHA')
        from gx1.audit import native_future_state_technical_only_development_val_v1 as validation
        def validator(plan,plan_ref,runtime,path):
            current=inspect(plan_path=plan_ref['path'],plan_sha256=plan_ref['sha256'],admitted=True,_claimed=True)
            core.future_cuda_runtime_matches(runtime,current['live_runtime']);need(current['plan_value']==plan and str(path)==plan['output_root'],'ORDER_LIVE_ENGINE_BINDING')
        def checkpoint_event(locator,envelope,state):
            if p['role']=='qualification_interrupted'and locator['cursor']==1:
                o.development_publish(root,'INTERRUPTION_READY.json',{'plan':binding,'claim':claim,'checkpoint':envelope,'locator':locator,'process_identity':core.future_cpu_process_identity()})
                while True:time.sleep(2)
        report=engine.run_segment(p,binding,live,root=root,validation_owner=validation,parent_checkpoint=p['inputs'].get('checkpoint'),
            parent_receipt=p['parent_campaign_checkpoint'],binding_validator=validator,checkpoint_event=checkpoint_event,batch_order=p['batch_order'],
            validation_evaluator=validation_evaluator if not p['qualification_only']else None,validation_archive_count=p['validation_archive_count'])
        need(core.common.firewall_state()['denied_attempts']==0,'ORDER_ZERO_FIREWALL')
    except BaseException as exc:error=type(exc).__name__+': '+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);checks,observations=previous.bookends(p,binding,policy,live);denied=install_native_m5_direction_io_firewall()['denied_attempts']
        error=error or(None if all(checks.values())and denied==0 else'ORDER_BOOKEND_OR_FIREWALL_FAILED')
        rr=o.development_publish(root,'RESULT.json',{'status':'COMPLETE_NATIVE_TA_BATCH_ORDER_SEGMENT'if error is None else'FAILED_CONSUMED','plan':binding,'claim':claim,'report':report,'error':error,
            'bookends':checks,'bookend_errors':observations,'elapsed_seconds':time.monotonic()-began,'test_data_used':False,'firewall_denied_attempts':denied,'technical_weights_never_MAIN_initializer':p['qualification_only']})
        tr=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':rr,'remaining_invocations':0,'relaunch_allowed':False})
        for s,h in handlers.items():signal.signal(s,h)
    if error:raise RuntimeError(error)
    return {'result':rr,'terminal':tr}


def main():
    parser=argparse.ArgumentParser();parser.add_argument(FLAGS[0],required=True);parser.add_argument(FLAGS[1],required=True);parser.add_argument('--preflight',action='store_true');a=parser.parse_args()
    path=getattr(a,FLAGS[0][2:].replace('-','_'));digest=getattr(a,FLAGS[1][2:].replace('-','_'))
    if a.preflight:
        from gx1.contracts.gx1_capped_execution_v1 import require_native_ta_batch_order_execution
        require_native_ta_batch_order_execution(plan_sha256=digest)
        print(json.dumps({'status':'PREFLIGHT_NATIVE_TA_BATCH_ORDER_METADATA_ONLY','plan':{'path':path,'sha256':digest},'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':False}));return
    print(json.dumps(run(path,digest)))


if __name__=='__main__':main()

