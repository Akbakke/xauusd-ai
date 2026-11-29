"""Exact current-TA interruption/recovery authority; existing fit/restore math only."""
from pathlib import Path
import argparse,copy,hashlib,json,re,signal,subprocess,sys,time
from gx1.audit import native_future_state_m5_side_mean_full_train_v1 as engine
o=engine.o;core=engine.core;train=engine.train;cold=engine.cold
REPO=engine.REPO;need=engine.need;read=o.read;ref=o.ref
E=Path('/home/andre2/GX1_RUNS/GX1_NATIVE_TA_MAIN_RECOVERY_QUALIFICATION_20261129_001')
DESIGN={'path':str(E/'SOURCE_DESIGN.json'),'sha256':'b897989b4bf4c85c126d3da0ddb53fe2886b45f2c47d84624e88f195e01cda2d'}
BASELINE={'path':str(E/'BASELINE_QUALIFIED_METADATA.json'),'sha256':'0c54a1814753edc925067b141bb9f81850609a7890249a35dc46e06e93f83398'}
SCHEMA='gx1_current_ta_full_resume_plan_v1'
FLAGS=('--v3-m5-technical-only-full-resume-plan-json','--v3-m5-technical-only-full-resume-plan-sha256')
GLOBAL_FLAGS=('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave')
OWNED=('gx1/audit/native_future_state_m5_side_mean_full_train_v1.py','gx1/audit/native_provider_hlc_learning_v1.py',
    'tests/test_native_m5_side_mean_full_resume_v1.py','tests/test_native_m5_side_mean_full_engine_v1.py')
CHANGED=set(OWNED)|{'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh'}
NEW=('gx1/audit/native_future_state_m5_side_mean_full_resume_v1.py','tests/test_native_m5_technical_only_full_resume_guard_v1.py')
FULL10=set(engine.FULL10)


def baseline():
    design=read(DESIGN);value=read(BASELINE)
    need(type(value)is list and len(value)==4 and design['qualified_metadata_before_recovery_edits']==BASELINE,'TA_RECOVERY_BASELINE')
    _,parent,q,basis=value
    need(read(design['parent_MAIN_plan'])==parent and parent['input_scope']=='native_XAU_technical_only'
        and parent['training_objective']=='M5_side_mean'and parent['initial_plan']==design['own_INITIAL_plan'],'TA_RECOVERY_CURRENT_PARENT')
    from gx1.audit.measure_native_future_state_throughput_v1 import current_ta_performance_input_identity
    current_ta_performance_input_identity(parent)
    for role in parent['metadata_input_roles']:read(parent['inputs'][role])
    result=read(basis['own_INITIAL_result']);terminal=read(basis['own_INITIAL_terminal']);saved=read(basis['own_INITIAL_STATE'])
    need(result['status']=='COMPLETE_V3_M5_TECHNICAL_ONLY_INITIAL'and result['error']is None and result['optimizer_updates']==0
        and result['test_data_used']is False and terminal['status']=='COMPLETE'and terminal['exit_code']==0
        and saved['status']=='PASS'and saved['before']==saved['after']and all(saved['checks'].values())
        and result['report']['initial_reference']==parent['initial_reference'],'TA_RECOVERY_INITIAL002')
    return design,parent,q,basis


def project_recovery_before(name,text):
    if name.endswith('native_future_state_m5_side_mean_full_train_v1.py'):
        text=re.sub(r'^    # BEGIN GX1 CURRENT TA RECOVERY ENGINE 20261129 [A-Z_]+\n.*?^    # END GX1 CURRENT TA RECOVERY ENGINE 20261129 [A-Z_]+\n','',text,flags=re.M|re.S)
        for old,new in [
            ("'technical_only':state['lane']=='technical_tail'or state.get('qualification_only')is True","'technical_only':state['lane']=='technical_tail'"),
            ("'technical_weights_never_MAIN_initializer':state['lane']=='technical_tail'or state.get('qualification_only')is True","'technical_weights_never_MAIN_initializer':state['lane']=='technical_tail'"),
            ("if original_plan['lane']=='main'or original_plan.get('role')in('reference','interrupted')else","if original_plan['lane']=='main'else")]:
            need(text.count(old)==1,'TA_RECOVERY_EXACT_ENGINE_DELTA');text=text.replace(old,new,1)
    elif name.endswith('native_provider_hlc_learning_v1.py'):
        text=re.sub(r'^# BEGIN GX1 M5 SIDE MEAN FULL ENGINE 20261128 RECOVERY_QUAL_[A-Z0-9_]+\n.*?^# END GX1 M5 SIDE MEAN FULL ENGINE 20261128 RECOVERY_QUAL_[A-Z0-9_]+\n','',text,flags=re.M|re.S)
        text=re.sub(r'^   # CURRENT TA RECOVERY QUAL FINAL BEGIN\n.*?^   # CURRENT TA RECOVERY QUAL FINAL END\n','',text,flags=re.M|re.S)
        pairs=[
            ("lane=m5_state.get('producer_lane','main'if m5_state['lane']=='main_resume'else m5_state['lane']),cursor=cursor","lane='main'if m5_state['lane']=='main_resume'else m5_state['lane'],cursor=cursor"),
            ("if m5_state is not None and (m5_state['lane']=='main_resume'or m5_state.get('qualification_restore')is True):","if m5_state is not None and m5_state['lane']=='main_resume':")]
        for old,new in pairs:
            need(text.count(old)==1,'TA_RECOVERY_EXACT_PROVIDER_DELTA');text=text.replace(old,new,1)
    else:
        begin='\n# BEGIN GX1 CURRENT TA RECOVERY TESTS 20261129 001\n';end='# END GX1 CURRENT TA RECOVERY TESTS 20261129 001\n'
        need(text.count(begin)==text.count(end)==1,'TA_RECOVERY_EXACT_TEST_APPEND')
        a,b=text.split(begin);_,c=b.split(end);text=a+c
    return text


def current_ta_recovery_source_bridge():
    design=read(DESIGN);result={}
    for name in OWNED:
        before=Path(design['source_before'][name]['path']);need(ref(before)==design['source_before'][name],'TA_RECOVERY_BEFORE_SHA')
        current=(REPO/name).read_text();need(project_recovery_before(name,current)==before.read_text(),'TA_RECOVERY_EXACT_BEFORE_PROJECTION:'+name)
        result[name]={'before_sha256':ref(before)['sha256'],'after_sha256':ref(REPO/name)['sha256']}
    return result


def source_qualification(binding):
    design,parent,old,basis=baseline();q=read(binding)
    need(binding['path']==str(E/'SOURCE_QUALIFICATION.json')and q.get('schema_version')=='gx1_current_ta_recovery_source_qualification_v1'
        and q.get('status')=='PASS_SOURCE_ONLY'and q.get('source_design')==DESIGN and q.get('baseline_metadata')==BASELINE
        and set(q.get('permitted_changed_sources',()))==CHANGED and q.get('focused_tests',{}).get('exit_code')==0
        and type(q.get('focused_tests',{}).get('passed'))is int and q['focused_tests']['passed']>0
        and q['focused_tests'].get('failed')==0,'TA_RECOVERY_SOURCE_QUALIFICATION')
    owners=q['source_owners'];before=old['source_owners']
    need(set(before)|set(NEW)<=set(owners)and {n for n,h in before.items()if owners.get(n)!=h}<=CHANGED,'TA_RECOVERY_NUMERICAL_OWNERS_UNCHANGED')
    for name,digest in owners.items():
        path=REPO/name
        need(type(name)is str and not Path(name).is_absolute()and '..'not in Path(name).parts
            and path.is_file()and not path.is_symlink()and path.resolve()==path and ref(path)['sha256']==digest,'TA_RECOVERY_CURRENT_SOURCE')
    for name,proof in current_ta_recovery_source_bridge().items():
        need(q['source_bridge'][name]==proof,'TA_RECOVERY_OWN_SOURCE_BRIDGE')
    from gx1.contracts import gx1_capped_execution_v1 as guard
    guard.native_v3_m5_side_mean_full_resume_guard_source_bridge(
        {n:design['source_before'][n]['sha256']for n in('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')})
    fields={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'}
    need(set(q.get('forbidden_attempt_counts',{}))==fields and all(type(v)is int and v==0 for v in q['forbidden_attempt_counts'].values()),'TA_RECOVERY_METADATA_ZERO_FORBIDDEN')
    return design,parent,q,basis


def qualification_schedule(canonical):
    value={k:copy.deepcopy(v)for k,v in canonical.items()if k!='contract_sha256'}
    value.update(schema_version='gx1_current_ta_main_clock_technical_prefix_v1',logical_batches=2,
        optimizer_updates=2,full_schedule_sha256=canonical['contract_sha256'],full_batch_indices=[0,1])
    for key in('batch_issue_ns_sha256','batch_source_rows_sha256','update_flags'):value[key]=value[key][:2]
    need(value['batches_per_pass']==3694 and value['update_flags']==[True,True],'TA_RECOVERY_PREFIX_NOT_EPOCH')
    return train.seal(value)


def qualification_limits(role):
    need(role in('reference','interrupted','cold'),'TA_RECOVERY_QUAL_ROLE')
    n=2 if role=='reference'else 1;cp={'reference':3,'interrupted':2,'cold':1}[role]
    value=dict.fromkeys(engine.LIMIT_KEYS,0)
    value.update(model_constructions=1,optimizer_constructions=1,feature_cache_payload_loads=1,target_archive_loads=1,
        truth_fields_decoded=14,model_forwards=n,backbone_forwards=n,readout_forwards=n,
        backward_calls=n,optimizer_steps=n,observer_records=n,checkpoint_loads=int(role=='cold'),model_restores=int(role=='cold'))
    for key in('checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes'):value[key]=cp
    return value


def require_current_ta_checkpoint_metadata(original,original_binding,receipt):
    design,parent,_,_=baseline()
    qualification=original.get('schema_version')==SCHEMA and original.get('role')in('reference','interrupted')
    main=original.get('schema_version')==engine.SCHEMA and original.get('lane')=='main'and original.get('qualification_only',False)is False
    need(qualification or main,'TA_RECOVERY_ORIGINAL_NOT_MAIN_OR_OWN_QUALIFICATION')
    need(original['input_scope']=='native_XAU_technical_only'and original['training_objective']=='M5_side_mean'
        and original['model_contract']==parent['model_contract']and original['physical_input_identity']==parent['physical_input_identity']
        and original['recipe']==parent['recipe']and original['initial_reference']==parent['initial_reference'],'TA_RECOVERY_ORIGINAL_CURRENT_FUNCTION')
    if qualification:
        need(original['source_design']==DESIGN and original['run_id']==design['qualification_roles'][original['role']]['run_id']
            and original['schedule']==qualification_schedule(parent['schedule'])
            and original.get('technical_weights_never_MAIN_initializer')is True,'TA_RECOVERY_QUAL_ORIGINAL_IDENTITY')
    else:
        need(original['source_design']==parent['source_design']and original['schedule']==parent['schedule']
            and original.get('technical_weights_never_MAIN_initializer')is not True,'TA_RECOVERY_GENUINE_MAIN_ONLY')
    trajectory=original['metadata']['trajectory']
    need(train.seal({k:v for k,v in trajectory.items()if k!='contract_sha256'})==trajectory
        and trajectory['schedule']==original['schedule']and trajectory['model_contract']==original['model_contract']
        and trajectory['physical_input_identity']==original['physical_input_identity']
        and trajectory['recipe']==original['recipe'],'TA_RECOVERY_SEALED_ORIGINAL_TRAJECTORY')
    cursor=receipt.get('logical_cursor')
    need(receipt.get('schema_version')=='gx1_native_future_state_training_checkpoint_receipt_v1'
        and receipt.get('original_plan')==original_binding and receipt.get('producer_lane')==original['lane']
        and receipt.get('trajectory_sha256')==original['metadata']['trajectory']['contract_sha256']
        and type(cursor)is int and 0<=cursor<=original['schedule']['logical_batches']
        and receipt.get('optimizer_updates')==train.position(original['schedule'],cursor)['optimizer_updates']
        and set(receipt.get('proof',{}))==FULL10 and all(type(v)is str and re.fullmatch('[a-f0-9]{64}',v)for v in receipt['proof'].values()),
        'TA_RECOVERY_AUTHENTIC_CHECKPOINT_CURSOR_FULL10')
    return cursor



def require_controlled_interruption_evidence(acceptance,plan_ref,claim_ref,claim,ready_ref):
    signal_ref=acceptance['root_signal_receipt'];sent=read(signal_ref);log_ref=acceptance['hardware_guard_log']
    need(ref(log_ref['path'])==log_ref,'TA_RECOVERY_INTERRUPTED_GUARD_LOG_SHA')
    lines=Path(log_ref['path']).read_text().splitlines();exits=[line for line in lines if re.search(r'\bevent=exit\b',line)]
    statuses=re.findall(r'\bchild_status=(-?\d+)\b',exits[0])if len(exits)==1 else[]
    need(statuses==['1']and not any(re.search(r'\bevent=(stop|fatal)\b',line)for line in lines)
        and type(acceptance.get('canonical_outer_exit_code'))is int and acceptance['canonical_outer_exit_code']==1,
        'TA_RECOVERY_CONTROLLED_EXIT_NOT_HARDWARE_STOP')
    need(sent.get('schema_version')=='gx1_current_ta_recovery_root_sigterm_receipt_v1'
        and sent.get('status')=='ROOT_SIGTERM_SENT_AFTER_DURABLE_C1'and type(sent.get('signal'))is int and sent['signal']==15
        and sent.get('plan')==plan_ref and sent.get('claim')==claim_ref and sent.get('barrier')==ready_ref
        and sent.get('process_identity')==claim['process_identity']and sent.get('delivered')is True,
        'TA_RECOVERY_AUTHENTIC_ROOT_SIGTERM')
    return [signal_ref,log_ref]

def require_parent_lifecycle(acceptance_ref,role):
    design=read(DESIGN);acceptance=read(acceptance_ref);plan_ref=acceptance['plan'];plan=read(plan_ref)
    name=design['qualification_roles'][role]['run_id'];root=Path('/home/andre2/GX1_RUNS')/name
    result=read(acceptance['result']);terminal=read(acceptance['terminal']);claim=read(acceptance['claim'])
    need(plan['run_id']==name and plan['role']==role and plan_ref['path']==str(REPO/'configs/research'/(name+'.json'))
        and acceptance['result']==ref(root/'RESULT.json')and acceptance['terminal']==ref(root/'TERMINAL.json')
        and acceptance['claim']==ref(root/'CLAIM.json')and result['plan']==terminal['plan']==claim['plan']==plan_ref
        and result['claim']==terminal['claim']==acceptance['claim']and terminal['result']==acceptance['result']
        and acceptance.get('actual_process_gone')is True and acceptance.get('all_bookends_pass')is True
        and set(result['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in result['bookends'].values())
        and result['test_data_used']is False and type(result.get('firewall_denied_attempts'))is int and result['firewall_denied_attempts']==0
        and terminal['remaining_invocations']==0 and terminal['relaunch_allowed']is False,'TA_RECOVERY_AUTHENTIC_PARENT_LIFECYCLE')
    core.future_cpu_parent_stopped(claim['process_identity'])
    policy=read(ref(o.POLICY));gate=policy[plan['stage']]
    need(gate.get('plan')==plan_ref and gate.get('result')==acceptance['result']and gate.get('terminal')==acceptance['terminal']
        and gate.get('acceptance')==acceptance_ref and type(gate.get('remaining_invocations'))is int and gate['remaining_invocations']==0
        and all(gate.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed')),
        'TA_RECOVERY_PARENT_GATE_CLOSED')
    state=read(ref(root/'STATE_INVARIANTS.json'));receipt1_ref=ref(root/'CURSOR001.json');receipt1=read(receipt1_ref)
    need(acceptance.get('counts')==plan['limits']==state['counts']and receipt1['logical_cursor']==1
        and receipt1['optimizer_updates']==1 and receipt1['original_plan']==plan_ref,'TA_RECOVERY_PARENT_COUNTS_C1')
    required=[plan_ref,acceptance['result'],acceptance['terminal'],acceptance['claim'],receipt1_ref,receipt1['checkpoint']]
    if role=='reference':
        need(acceptance.get('status')=='COMPLETE'and terminal['status']=='COMPLETE'and terminal['exit_code']==0
            and result['status']=='COMPLETE_CURRENT_TA_RECOVERY_REFERENCE'and result['error']is None
            and state['status']=='PASS','TA_RECOVERY_REFERENCE_COMPLETE')
        receipt2_ref=ref(root/'CURSOR002.json');required.extend([receipt2_ref,read(receipt2_ref)['checkpoint']])
    else:
        ready_ref=ref(root/'INTERRUPTION_READY.json');ready=read(ready_ref)
        need(acceptance.get('status')=='EXPECTED_INTERRUPTED'and terminal['status']=='FAILED_CONSUMED'and terminal['exit_code']==1
            and result['status']=='FAILED_CONSUMED'and result['error']=='InterruptedError: CURRENT_TA_RECOVERY_CONTROLLED_SIGTERM'
            and ready['checkpoint_receipt']==receipt1_ref and ready['process_identity']==claim['process_identity']
            and state['full_final_state_proof']==receipt1['proof']and state['checks']['exact_counts']is True
            and state['checks']['all_checkpoint_IO_checks']is True,'TA_RECOVERY_EXPECTED_INTERRUPTED_ONLY')
        required.append(ready_ref)
        required.extend(require_controlled_interruption_evidence(acceptance,plan_ref,acceptance['claim'],claim,ready_ref))
    cold.require_backup(gate['final_backup'],required,plan['source_owners'])
    return {'plan':plan_ref,'plan_value':plan,'result':acceptance['result'],'terminal':acceptance['terminal'],
        'claim':acceptance['claim'],'acceptance':acceptance_ref,'checkpoint1_receipt':receipt1_ref,
        'checkpoint2_receipt':ref(root/'CURSOR002.json')if role=='reference'else None,'final_backup':gate['final_backup']}


def require_actual_main_parent(original_ref,checkpoint_receipt_ref,*,required_source_owners):
    original=read(original_ref);receipt=read(checkpoint_receipt_ref)
    need(original.get('schema_version')==engine.SCHEMA and original.get('lane')=='main'
        and original.get('input_scope')=='native_XAU_technical_only'and original.get('qualification_only',False)is False
        and original.get('technical_weights_never_MAIN_initializer')is not True,'TA_RECOVERY_GENUINE_MAIN_PARENT_ONLY')
    need(type(required_source_owners)is dict and bool(required_source_owners)
        and all(original.get('source_owners',{}).get(n)==h for n,h in required_source_owners.items()),
        'TA_RECOVERY_MAIN_CURRENT_QUALIFIED_SOURCE_OWNERS')
    for name,digest in original['source_owners'].items():
        if name in required_source_owners:continue
        path=REPO/name
        need(type(name)is str and not Path(name).is_absolute()and '..'not in Path(name).parts
            and path.is_file()and not path.is_symlink()and path.resolve()==path and ref(path)['sha256']==digest,
            'TA_RECOVERY_MAIN_EXTRA_CURRENT_SOURCE')
    require_current_ta_checkpoint_metadata(original,original_ref,receipt)
    execution_ref=receipt.get('execution_plan',original_ref);execution=read(execution_ref)
    if execution_ref!=original_ref:
        need(execution.get('schema_version')==SCHEMA and execution.get('role')=='main_resume'
            and execution.get('original_plan')==original_ref and execution['model_contract']==original['model_contract']
            and execution['schedule']==original['schedule'],'TA_RECOVERY_MAIN_CONTINUATION_LINEAGE')
    else:need(execution==original,'TA_RECOVERY_MAIN_PRODUCER')
    root=Path(execution['output_root']);result_ref=ref(root/'RESULT.json');terminal_ref=ref(root/'TERMINAL.json')
    claim_ref=ref(root/'CLAIM.json');result=read(result_ref);terminal=read(terminal_ref);claim=read(claim_ref)
    need(result['plan']==terminal['plan']==claim['plan']==execution_ref
        and result['claim']==terminal['claim']==claim_ref and terminal['result']==result_ref
        and result.get('status')=='FAILED_CONSUMED'and type(result.get('error'))is str and bool(result['error'])
        and result.get('test_data_used')is False and set(result['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}
        and all(v is True for v in result['bookends'].values())and terminal['status']=='FAILED_CONSUMED'
        and type(terminal['exit_code'])is int and terminal['exit_code']==1
        and terminal['remaining_invocations']==0 and terminal['relaunch_allowed']is False,'TA_RECOVERY_MAIN_PARENT_TERMINAL')
    core.future_cpu_parent_stopped(claim['process_identity'])
    policy=read(ref(o.POLICY));gate=policy.get(execution['stage'],{})
    need(gate.get('plan')==execution_ref and gate.get('result')==result_ref and gate.get('terminal')==terminal_ref
        and type(gate.get('remaining_invocations'))is int and gate['remaining_invocations']==0
        and all(gate.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed')),
        'TA_RECOVERY_MAIN_PRODUCER_CLOSED')
    cursor=receipt['logical_cursor'];name=Path(receipt['checkpoint']['path']).name
    supported=(name=='INITIAL.pt'and cursor==0 or name=='PRE_EVAL3694.pt'and cursor==3694
        or name=='UPDATE%06d.pt'%cursor and 0<cursor<3694 and cursor%256==0)
    need(supported and receipt['proof']['scores']==core.state_sha({'INITIAL':original['initial_score']}),
        'TA_RECOVERY_MAIN_INITIAL_ONLY_SUPPORTED_CHECKPOINT')
    checkpoint=Path(receipt['checkpoint']['path'])
    need(checkpoint.parent==root and checkpoint_receipt_ref==ref(checkpoint.with_suffix('.json')),'TA_RECOVERY_MAIN_CHECKPOINT_PATH')
    io_ref=ref(checkpoint.with_name(checkpoint.stem+'_STATE_PROOF.json'));proof=read(io_ref)
    need(proof['receipt']==checkpoint_receipt_ref and proof['before']==proof['after']==receipt['proof']
        and all(v is True for v in proof['checks'].values()),'TA_RECOVERY_MAIN_CHECKPOINT_IO_PROOF')
    cold.require_backup(gate['final_backup'],[original_ref,execution_ref,result_ref,terminal_ref,claim_ref,
        checkpoint_receipt_ref,receipt['checkpoint'],io_ref],execution['source_owners'])
    return original,receipt


def build_current_ta_full_resume_plan(role,runtime,source_qualification_ref,*,reference_acceptance=None,
        interrupted_acceptance=None,original_plan=None,checkpoint_receipt=None,run_id=None):
    design,parent,q,basis=source_qualification(source_qualification_ref)
    from gx1.contracts import gx1_capped_execution_v1 as guard
    need(role in('reference','interrupted','cold','main_resume'),'TA_RECOVERY_ROLE')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    need(runtime['source_commit']==head,'TA_RECOVERY_RUNTIME_HEAD');core.future_cuda_require_runtime(runtime)
    train.runtime_compatible({k:parent['physical_metadata']['runtime'][k]for k in('gpu','library_versions')},runtime)
    inputs=copy.deepcopy(parent['inputs']);extra={'recovery_design':DESIGN,'recovery_baseline':BASELINE,'recovery_source_qualification':source_qualification_ref}
    schedule=qualification_schedule(parent['schedule']);original=None;receipt=None;start=0;reference=None;interrupted=None
    if role in('reference','interrupted','cold'):
        name=design['qualification_roles'][role]['run_id'];need(run_id in(None,name),'TA_RECOVERY_QUAL_FIXED_NAME')
        if role in('interrupted','cold'):
            reference=require_parent_lifecycle(reference_acceptance,'reference')
            need(reference['plan_value']['source_qualification']==source_qualification_ref and reference['plan_value']['source_owners']==q['source_owners'],'TA_RECOVERY_REFERENCE_SAME_SOURCE')
            extra.update(reference_acceptance=reference_acceptance,reference_cursor1_receipt=reference['checkpoint1_receipt'],
                reference_cursor2_receipt=reference['checkpoint2_receipt'])
        if role=='cold':
            interrupted=require_parent_lifecycle(interrupted_acceptance,'interrupted');original_plan=interrupted['plan']
            original=interrupted['plan_value'];need(original['source_qualification']==source_qualification_ref and original['source_owners']==q['source_owners'],'TA_RECOVERY_INTERRUPTED_SAME_SOURCE')
            checkpoint_receipt=interrupted['checkpoint1_receipt'];receipt=read(checkpoint_receipt)
            start=require_current_ta_checkpoint_metadata(original,original_plan,receipt);need(start==1,'TA_RECOVERY_COLD_C1_ONLY')
            need(receipt['proof']==read(reference['checkpoint1_receipt'])['proof'],'TA_RECOVERY_REFERENCE_INTERRUPTED_C1_FULL10')
            extra.update(interrupted_acceptance=interrupted_acceptance,checkpoint_receipt=checkpoint_receipt,
                original_plan=original_plan,checkpoint=receipt['checkpoint'])
    else:
        name=run_id
        need(type(name)is str and re.fullmatch(re.escape(design['future_MAIN_resume_run_id_prefix'])+r'\d{8}_\d{3}',name),'TA_RECOVERY_FUTURE_CANONICAL_NAME')
        original,receipt=require_actual_main_parent(original_plan,checkpoint_receipt,required_source_owners=q['source_owners'])
        need(original.get('schema_version')==engine.SCHEMA and original.get('lane')=='main','TA_RECOVERY_TECHNICAL_NEVER_MAIN_INITIALIZER')
        start=require_current_ta_checkpoint_metadata(original,original_plan,receipt);schedule=original['schedule']
        parent=original
        extra.update(original_plan=original_plan,checkpoint_receipt=checkpoint_receipt,checkpoint=receipt['checkpoint'])
        # Future MAIN use is closed until genuine technical recovery acceptance exists.
        qualified=ref(E/'QUALIFICATION_ACCEPTANCE.json');proof=read(qualified)
        need(proof.get('status')=='PASS_CURRENT_TA_MAIN_RECOVERY'and proof.get('source_qualification')==source_qualification_ref
            and proof.get('full10_next_batch_cursor_RNG_AdamW_bit_exact')is True,'TA_RECOVERY_MAIN_QUALIFICATION_REQUIRED')
        extra['recovery_qualification']=qualified
    inputs.update(extra);physical=copy.deepcopy(parent['physical_metadata']);physical['runtime']=copy.deepcopy(runtime)
    if role=='main_resume':trajectory=copy.deepcopy(original['metadata']['trajectory'])
    else:trajectory=train.seal({'schema_version':'gx1_current_ta_shared_technical_recovery_trajectory_v1',
        'source_design':DESIGN,'parent_MAIN_plan':design['parent_MAIN_plan'],'schedule':schedule,
        'model_contract':parent['model_contract'],'physical_input_identity':parent['physical_input_identity'],
        'recipe':parent['recipe'],'runtime_compatibility':{k:runtime[k]for k in('gpu','library_versions')}})
    return {'schema_version':SCHEMA,'run_id':name,'stage':name.lower(),'role':role,'lane':role,'input_scope':'native_XAU_technical_only',
        'source_commit':head,'source_design':DESIGN,'source_qualification':source_qualification_ref,'source_owners':q['source_owners'],
        'output_root':str(Path('/home/andre2/GX1_RUNS')/name),'execution':guard._native_v3_m5_side_mean_full_resume_execution(role),
        'physical_metadata':physical,'model_contract':parent['model_contract'],'physical_input_identity':parent['physical_input_identity'],
        'training_objective':'M5_side_mean','backbone_gradient_policy':None,'recipe':parent['recipe'],'canonical_schedule':parent.get('canonical_schedule',parent['schedule']),
        'schedule':schedule,'metadata':{'runtime':runtime,'trajectory':trajectory,'target_contract':physical['target_contract']},
        'initial_reference':parent['initial_reference'],'initial_score':parent['initial_score'],'initial_plan':parent['initial_plan'],
        'initial_state':basis['own_INITIAL_STATE'],'whole_review_spec':parent['whole_review_spec'],
        'inputs':inputs,'metadata_input_roles':sorted(k for k,b in inputs.items()if Path(b['path']).suffix=='.json'),
        'payload_stat':{k:{'size':Path(b['path']).stat().st_size,'mtime_ns':Path(b['path']).stat().st_mtime_ns}for k,b in inputs.items()if Path(b['path']).suffix!='.json'},
        'limits':engine.resume_operation_limits(start)if role=='main_resume'else qualification_limits(role),
        'starting_cursor':start,'ending_cursor':3694 if role=='main_resume'else 2,'original_plan':original_plan,
        'reference_acceptance':reference_acceptance,'interrupted_acceptance':interrupted_acceptance,
        'technical_weights_never_MAIN_initializer':role!='main_resume','qualification_only':role!='main_resume'}


def gate_current_ta_full_resume(plan_ref,admitted=False):
    need(type(admitted)is bool,'TA_RECOVERY_TYPED_ADMISSION');plan=read(plan_ref)
    return {'status':'ADMITTED_EXACT_CURRENT_TA_RECOVERY'if admitted else'PREPARED_CLOSED_NOT_ADMITTED',
        'plan':plan_ref,'role':plan['role'],'source_design':DESIGN,'source_qualification':plan['source_qualification'],
        'execution_authorized':admitted,'training_authorized':admitted,'optimizer_authorized':admitted,
        'main_fit_authorized':admitted and plan['role']=='main_resume','remaining_invocations':int(admitted),
        'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False}


def require_current_ta_full_resume_metadata(*,plan_path,plan_sha256,admitted=False,_claimed=False):
    need(type(admitted)is bool and type(_claimed)is bool,'TA_RECOVERY_TYPED_INSPECTION')
    path=Path(plan_path);binding={'path':str(path),'sha256':plan_sha256};plan=read(binding);role=plan['role']
    design=read(DESIGN)
    need(Path.cwd()==REPO and path.parent==REPO/'configs/research'and path.name==plan['run_id']+'.json'
        and path.resolve()==path and not path.is_symlink()and plan['stage']==plan['run_id'].lower()
        and plan['lane']==role and plan['output_root']==str(Path('/home/andre2/GX1_RUNS')/plan['run_id'])
        and not Path(plan['output_root']).is_symlink(),'TA_RECOVERY_CANONICAL_FRESH_OUTPUT')
    root=Path(plan['output_root'])
    if _claimed:
        need(admitted is True and root.is_dir()and root.resolve()==root,'TA_RECOVERY_CLAIMED_ROOT')
        claim=read(ref(root/'CLAIM.json'))
        need(claim['plan']==binding and claim['process_identity']==core.future_cpu_process_identity(),'TA_RECOVERY_OWN_LIVE_CLAIM')
    else:need(not root.exists(),'TA_RECOVERY_CANONICAL_FRESH_OUTPUT')
    rebuilt=build_current_ta_full_resume_plan(role,plan['metadata']['runtime'],plan['source_qualification'],
        reference_acceptance=plan['reference_acceptance'],interrupted_acceptance=plan['interrupted_acceptance'],
        original_plan=plan['original_plan'],checkpoint_receipt=plan['inputs'].get('checkpoint_receipt'),run_id=plan['run_id'])
    need(plan==rebuilt and subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()=='work/gx1-current','TA_RECOVERY_CANONICAL_PLAN')
    pref=ref(o.POLICY);policy=read(pref);stage=plan['stage'];expected_flags={k:admitted and (j<3 or j==3 and role=='main_resume')for j,k in enumerate(GLOBAL_FLAGS)}
    need(all(policy.get(k)is v for k,v in expected_flags.items()),'TA_RECOVERY_GLOBAL_FLAGS')
    for name,old in policy.items():
        if not(name.startswith('native_')and name!=stage and type(old)is dict):continue
        need(all(k not in old or old[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed'))
            and('remaining_invocations'not in old or type(old['remaining_invocations'])is int and old['remaining_invocations']==0),'TA_RECOVERY_OTHER_ROUTES_CLOSED')
        for lane in old.get('lane_gates',old.get('phase_gates',{})).values():
            need(type(lane)is dict and type(lane.get('remaining_invocations'))is int and lane['remaining_invocations']==0
                and all(lane.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed')),'TA_RECOVERY_OTHER_LANES_CLOSED')
    gate=policy.get(stage,{});expected=gate_current_ta_full_resume(binding,admitted)
    need(type(gate.get('remaining_invocations'))is int and all(gate.get(k)==v for k,v in expected.items()),'TA_RECOVERY_EXACT_ONE_USE_GATE')
    snap=E/(plan['run_id']+'_ADMITTED_POLICY.json')
    if admitted:
        need(ref(snap)['sha256']==pref['sha256']and read(ref(snap))==policy,'TA_RECOVERY_SNAPSHOT_FIRST')
        preflight=read(gate['preflight']);proof=preflight['preflight']
        need(preflight.get('status')=='PASS_METADATA_ONLY'and preflight.get('canonical_outer_exit0')is True
            and proof.get('status')=='PREFLIGHT_CURRENT_TA_FULL_RESUME_METADATA_ONLY'and proof.get('plan')==binding
            and proof.get('role')==role and all(type(proof.get(k))is int and proof[k]==0 for k in('models','optimizers','payloads_decoded'))
            and proof.get('CUDA_initialized')is False and proof.get('CLAIM_created')is False,'TA_RECOVERY_PREFLIGHT_PROOF')
        for key in('hardware_guard_log','stdio_log','launch_log'):need(ref(preflight[key]['path'])==preflight[key],'TA_RECOVERY_PREFLIGHT_LOG')
        hardware=preflight.get('hardware',{})
        need(hardware.get('accepted')is True and hardware.get('child_exit_code')==0
            and hardware.get('stop_or_fatal')is False,'TA_RECOVERY_PREFLIGHT_HARDWARE')
        required=[binding,DESIGN,BASELINE,plan['source_qualification'],gate['preflight']]+[plan['inputs'][k]for k in plan['metadata_input_roles']]
        backup=cold.require_backup(gate['source_backup'],required,plan['source_owners'])
        need(backup['run_id']==plan['run_id']and backup['label']=='SOURCE','TA_RECOVERY_SOURCE_BACKUP')
    else:need(not snap.exists()and not snap.is_symlink(),'TA_RECOVERY_PREFLIGHT_NO_SNAPSHOT')
    for k in plan['metadata_input_roles']:read(plan['inputs'][k])
    for k,expected in plan['payload_stat'].items():
        p=Path(plan['inputs'][k]['path']);stat=p.stat()
        need(p.is_file()and not p.is_symlink()and p.resolve()==p and {'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}==expected,'TA_RECOVERY_PAYLOAD_STAT')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':plan,'output_root':plan['output_root'],'preflight':not admitted,
        'policy':pref,'live_runtime':live,'role':role}


def common_state(plan,binding,live,*,main=False):
    start=plan['starting_cursor'];role=plan['role'];basis=baseline()[3];saved=read(basis['own_INITIAL_STATE'])['before']
    return {'lane':'main_resume'if main else role,'technical_only':True,'starting_cursor':start,
        'original_binding':plan['original_plan']or binding,'original_plan':read(plan['original_plan'])if plan['original_plan']else plan,
        'restore_receipt':read(plan['inputs']['checkpoint_receipt'])if'checkpoint_receipt'in plan['inputs']else None,
        'plan':plan,'binding':binding,'live':live,'root':Path(plan['output_root']),'canonical_schedule':plan['canonical_schedule'],
        'full_batch_indices':list(range(3694))if main else[0,1],'physical_metadata':plan['physical_metadata'],
        'trajectory':plan['metadata']['trajectory'],'initial_reference':plan['initial_reference'],'saved_initial_outside':saved,
        'scores':{'INITIAL':plan['initial_score']},'schedule':plan['schedule'],'steps':[],'boundaries':[],
        'checkpoint_receipts':[],'checkpoint_proofs':[],'eval_checks':[],'fresh':None,'observer':None,
        'actual_full_clock_validated':False,'report':None,'completed':False,'policy_at_binding':ref(o.POLICY)}


def bind_qualification_engine(scope,plan,binding,live):
    role=scope.removeprefix('ta_recovery_')
    need(role==plan['role']and role in('reference','interrupted','cold'),'TA_RECOVERY_QUAL_ENGINE_SCOPE')
    observed=require_current_ta_full_resume_metadata(plan_path=binding['path'],plan_sha256=binding['sha256'],admitted=True,_claimed=True)
    need(observed['plan_value']==plan,'TA_RECOVERY_QUAL_ENGINE_PLAN');core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    state=common_state(plan,binding,live);state.update(qualification_only=True,qualification_reference=role!='cold',
        qualification_interrupted=role=='interrupted',qualification_restore=role=='cold',
        producer_lane='interrupted'if role=='cold'else role)
    return state


def bind_current_main_resume_engine(plan,binding,live):
    need(plan['role']=='main_resume'and plan['qualification_only']is False,'TA_RECOVERY_REAL_MAIN_SCOPE')
    observed=require_current_ta_full_resume_metadata(plan_path=binding['path'],plan_sha256=binding['sha256'],admitted=True,_claimed=True)
    need(observed['plan_value']==plan,'TA_RECOVERY_MAIN_ENGINE_PLAN');core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return common_state(plan,binding,live,main=True)


def wait_for_controlled_interruption(state,receipt):
    plan=state['plan'];need(plan['role']=='interrupted'and len(state['steps'])==1,'TA_RECOVERY_BARRIER_SCOPE')
    need(read(receipt)['proof']==read(plan['inputs']['reference_cursor1_receipt'])['proof'],'TA_RECOVERY_INTERRUPTED_C1_MATCH_REFERENCE')
    ready=o.development_publish(state['root'],'INTERRUPTION_READY.json',{'checkpoint_receipt':receipt,
        'process_identity':read(ref(state['root']/'CLAIM.json'))['process_identity'],'logical_cursor':1,'optimizer_updates':1,
        'actual_next_full_batch':1,'durable_checkpoint_readback_complete':True,'waiting_for_ROOT_SIGTERM':True})
    print(json.dumps({'event':'CURRENT_TA_RECOVERY_INTERRUPTION_READY','ready':ready}),flush=True)
    while True:signal.pause()


def bookends(plan,binding,pref,live):
    checks={'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit'],
        'plan':lambda:ref(binding['path'])==binding,'policy':lambda:ref(o.POLICY)==pref,
        'sources':lambda:all(ref(REPO/n)['sha256']==h for n,h in plan['source_owners'].items()),
        'inputs':lambda:all(ref(b['path'])==b for b in plan['inputs'].values()),
        'boots':lambda:core.physical_windows_boot_id()==live['physical_windows_boot_id']and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==live['wsl_boot_id']}
    result={};errors={}
    for name,check in checks.items():
        try:result[name]=bool(check())
        except BaseException as exc:result[name]=False;errors[name]=type(exc).__name__+':'+str(exc)[:1200]
    return result,errors


def run(plan_path,plan_sha256):
    from gx1.contracts.gx1_capped_execution_v1 import require_native_v3_m5_side_mean_full_resume_execution
    execution=require_native_v3_m5_side_mean_full_resume_execution(plan_sha256=plan_sha256)
    observed=require_current_ta_full_resume_metadata(plan_path=plan_path,plan_sha256=plan_sha256,admitted=True)
    plan=observed['plan_value'];binding=observed['plan'];pref=observed['policy'];live=observed['live_runtime'];role=plan['role']
    root=Path(plan['output_root']);root.mkdir(exist_ok=False)
    claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':plan['run_id'],'role':role,
        'policy_at_claim':pref,'execution':execution,'process_identity':core.future_cpu_process_identity(),
        'remaining_invocations':0,'relaunch_allowed':False})
    began=time.monotonic();report=error=None
    def stop(sig,*_):
        if sig==signal.SIGTERM:raise InterruptedError('CURRENT_TA_RECOVERY_CONTROLLED_SIGTERM')
        raise TimeoutError('CURRENT_TA_RECOVERY_WALL_OR_SIGNAL')
    handlers={sig:signal.getsignal(sig)for sig in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for sig in handlers:signal.signal(sig,stop)
    signal.setitimer(signal.ITIMER_REAL,plan['execution']['internal_seconds'])
    try:
        allowed={str(Path(plan['inputs'][k]['path']).resolve())for k in('feature_archive','target_arrays')}
        if'checkpoint'in plan['inputs']:allowed.add(str(Path(plan['inputs']['checkpoint']['path']).resolve()))
        names=['INITIAL.pt','CURSOR001.pt','CURSOR002.pt','REPLAYED_CURSOR002.pt']if role!='main_resume'else engine.CHECKPOINT_NAMES if hasattr(engine,'CHECKPOINT_NAMES')else['PRE_EVAL3694.pt','FINAL3694.pt',*['UPDATE%06d.pt'%j for j in range(256,3694,256)]]
        allowed.update(str(root/n)for n in names)
        if role=='main_resume':allowed.add(str(root/'FINAL3694_LOGITS.npz'))
        sys.addaudithook(lambda event,args:o.development_io_audit(allowed,event,args))
        for b in plan['inputs'].values():need(ref(b['path'])==b,'TA_RECOVERY_BEFORE_INPUT_SHA')
        scope='main_resume'if role=='main_resume'else'ta_recovery_'+role
        report=o.physical_all_tf(plan,binding,pref,live,m5_side_mean_scope=scope)
        need(core.common.firewall_state()['denied_attempts']==0,'TA_RECOVERY_ZERO_FIREWALL_DENIALS')
        if role=='cold':
            expected=read(plan['inputs']['reference_cursor2_receipt'])['proof']
            need(report['full_final_state_proof']==expected,'TA_RECOVERY_COLD_C2_ALL10_REFERENCE')
    except BaseException as exc:error=type(exc).__name__+': '+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);checks,observations=bookends(plan,binding,pref,live)
        firewall_denied=firewall_error=None
        try:
            firewall_denied=core.common.firewall_state()['denied_attempts']
            need(type(firewall_denied)is int and firewall_denied==0,'TA_RECOVERY_ZERO_FIREWALL_DENIALS')
        except BaseException as exc:firewall_error=type(exc).__name__+': '+str(exc)[:1200]
        error=error or(None if all(checks.values())else'TA_RECOVERY_BOOKEND_FAILED')or firewall_error
        result=o.development_publish(root,'RESULT.json',{'status':'COMPLETE_CURRENT_TA_RECOVERY_'+role.upper()if error is None else'FAILED_CONSUMED',
            'plan':binding,'claim':claim,'report':report,'error':error,'bookends':checks,'bookend_errors':observations,
            'elapsed_seconds':time.monotonic()-began,'test_data_used':False,'firewall_denied_attempts':firewall_denied,
            'firewall_observation_error':firewall_error,'technical_weights_never_MAIN_initializer':role!='main_resume'})
        terminal=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED',
            'exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':result,
            'remaining_invocations':0,'relaunch_allowed':False})
        for sig,handler in handlers.items():signal.signal(sig,handler)
    if error:raise RuntimeError(error)
    return {'result':result,'terminal':terminal}


def main():
    parser=argparse.ArgumentParser();parser.add_argument(FLAGS[0],required=True);parser.add_argument(FLAGS[1],required=True)
    parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    path=args.v3_m5_technical_only_full_resume_plan_json;sha=args.v3_m5_technical_only_full_resume_plan_sha256
    need(sys.argv[1:]==[FLAGS[0],path,FLAGS[1],sha]+(['--preflight']if args.preflight else[]),'TA_RECOVERY_EXACT_CLI')
    if args.preflight:
        from gx1.contracts.gx1_capped_execution_v1 import require_native_v3_m5_side_mean_full_resume_execution
        require_native_v3_m5_side_mean_full_resume_execution(plan_sha256=sha)
        observed=require_current_ta_full_resume_metadata(plan_path=path,plan_sha256=sha,admitted=False)
        print(json.dumps({'status':'PREFLIGHT_CURRENT_TA_FULL_RESUME_METADATA_ONLY','plan':observed['plan'],'policy':observed['policy'],
            'role':observed['role'],'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':False}))
    else:print(json.dumps(run(path,sha),sort_keys=True))


if __name__=='__main__':main()
