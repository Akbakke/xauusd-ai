"""Fresh003 lifecycle around the unchanged fit engine and one durable boundary."""
from pathlib import Path
import argparse,copy,hashlib,json,signal,subprocess,sys,time
REPO=Path(__file__).resolve().parents[2]
if str(REPO)not in sys.path:sys.path.insert(0,str(REPO))
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
_FIREWALL=install_native_m5_direction_io_firewall()
from gx1.audit import native_future_state_m5_side_mean_fit216_v1 as engine
o=engine.o;core=engine.core;train=engine.train;guard=engine.guard;cold=engine.cold;q=engine.q;recovery=engine.recovery;need=engine.need;read=o.read;ref=o.ref;E=o.E
NAME='NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_003';STAGE=NAME.lower();PLAN=REPO/'configs/research'/(NAME+'.json');ROOT=Path('/home/andre2/GX1_RUNS')/NAME
SNAP=E/'V3_M5_SIDE_MEAN_FIT216_RECOVERY_ADMITTED_POLICY_20261128_003.json';SNAPSHOT=SNAP
DESIGN={'path':str(E/'V3_M5_SIDE_MEAN_FIT216_RECOVERY_DESIGN_20261128_003.json'),'sha256':'47e69fdad94a9cb1bd83b451e5eb0d134bb7c7d65e8f4a01a10f51b3aa06fd95'}
ANCHOR='99f98f43c220f7ec7e29648cbfbff3df3db7a48a';SELF='gx1/audit/native_future_state_m5_side_mean_fit216_recovery_v1.py';TEST='tests/test_native_m5_side_mean_fit216_recovery_v1.py';GUARD_TEST='tests/test_native_m5_side_mean_fit216_recovery_guard_v1.py'
PROFILE='gx1_v3_m5_side_mean_fit216_recovery_trainer20g_v1';STATUS_PREFLIGHT='PREFLIGHT_V3_M5_SIDE_MEAN_FIT216_RECOVERY_METADATA_ONLY';STATUS_COMPLETE='COMPLETE_V3_M5_SIDE_MEAN_FIT216_RECOVERY';PREFIX='m5_side_mean_fit216_recovery_'
merge_inputs=engine.merge_inputs;validate_flags=engine.validate_flags


def gate(binding,admitted=False):
    value=engine.gate(binding,admitted);value['status']='ADMITTED_EXACT_V3_M5_SIDE_MEAN_FIT216_RECOVERY'if admitted else'PREPARED_CLOSED_NOT_ADMITTED';return value


def require_gate(value,binding,admitted=False):
    expected=gate(binding,admitted);need(type(value)is dict and type(value.get('remaining_invocations'))is int and all(type(value.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(value.get(k)==v for k,v in expected.items()),'M5_FIT216_RECOVERY_TYPED_GATE');return value


def snapshot(binding,pref):
    sr=ref(SNAP);policy=read(sr);need(pref=={'path':str(o.POLICY),'sha256':sr['sha256']},'M5_FIT216_RECOVERY_EXACT_SNAPSHOT');validate_flags(policy,True);require_gate(policy[STAGE],binding,True);need(policy[STAGE]['design']==DESIGN,'M5_FIT216_RECOVERY_SNAPSHOT_DESIGN');return sr


def operation_limits():return copy.deepcopy(read(DESIGN)['limits'])



def require_consumed002(design,policy):
    basis=design['basis'];previous=read(basis['consumed002_plan']);result=read(basis['consumed002_result']);terminal=read(basis['consumed002_terminal']);claim=read(basis['consumed002_claim']);acceptance=read(basis['consumed002_acceptance']);state=read(basis['consumed002_state']);stream=read(basis['consumed002_stream']);actual=read(basis['consumed002_actual_review']);final=read(basis['consumed002_final_binding']);witness=read(basis['consumed002_host_witness']);name='NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_002';closed=policy[name.lower()]
    need(previous['stage']==name.lower()and previous['output_root']==str(ROOT.parent/name)and previous['design']==basis['previous_recovery_design002']and previous['source_commit']==design['source']['identity_rebind_from_qualified_source_commit']and previous['source_reference_plan']==basis['consumed001_plan']and len(previous['source_owners'])==116 and all(previous[k]==design[k]for k in('model_contract','physical_input_identity','recipe','limits'))and previous['schedule']['contract_sha256']==design['schedule']['contract_sha256'],'M5_FIT216_RECOVERY_AUTHENTIC_002')
    need(closed['status']=='CLOSED_CONSUMED_FAILED_CONSUMED'and type(closed['remaining_invocations'])is int and closed['remaining_invocations']==0 and all(closed[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed'))and all(closed[k]==basis['consumed002_'+k]for k in('plan','acceptance','final_backup','final_binding')),'M5_FIT216_RECOVERY_002_CLOSED')
    need(result['status']==terminal['status']==acceptance['status']=='FAILED_CONSUMED'and result['report']is None and terminal['exit_code']==1 and terminal['plan']==result['plan']==claim['plan']==acceptance['plan']==basis['consumed002_plan']and terminal['result']==acceptance['result']==basis['consumed002_result']and acceptance['terminal']==basis['consumed002_terminal']and terminal['claim']==result['claim']==acceptance['claim']==basis['consumed002_claim']and all(type(x['remaining_invocations'])is int and x['remaining_invocations']==0 and x['relaunch_allowed']is False for x in(terminal,claim))and acceptance['actual_process_gone']is acceptance['all_bookends_pass']is True and acceptance['hardware_guard_accepted']is False and set(result['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in result['bookends'].values()),'M5_FIT216_RECOVERY_002_CONSUMED')
    expected={k:0 for k in design['limits']};expected.update(model_constructions=1,optimizer_constructions=1,feature_cache_payload_loads=1,target_archive_loads=1,truth_fields_decoded=14,model_forwards=144,backbone_forwards=144,readout_forwards=144,backward_calls=143,optimizer_steps=143)
    need(len(expected)==25 and state['status']=='FAILED_CONSUMED'and state['counts']==actual['actual_counts']==expected and len(state['step_boundaries'])==143 and len(stream['batches'])==216 and state['checks']['grad_none']is False and state['checks']['completed']is False and state['model_optimizer_RNG_reloaded_as_cleanup']is False and state['final_full10_proof']is state['eval_invariants']is None,'M5_FIT216_RECOVERY_002_PARTIAL_COUNTS')
    need(actual['status']=='CONSUMED_HOST_MAINTENANCE_BEFORE_BOUNDARY'and actual['completed_training_updates']==143 and actual['model_forward_entries']==144 and actual['incomplete_step_index']==143 and actual['final_grad_none']is actual['published_OBS']is actual['trained_checkpoint_available']is actual['trained_full10_available']is actual['final_logits_or_score_available']is actual['old_plan_relaunch_allowed']is False and actual['old001_first143_take_RNG_prefix_exact']is actual['complete_stream_exact001']is actual['actual_process_gone']is actual['all6bookends_PASS']is actual['all6globalflags_false']is True and actual['recorded_stop_reason']=='host_maintenance_active'and witness['maintenance_active']is True,'M5_FIT216_RECOVERY_002_MEASURED_SCOPE')
    need(all(actual[k]==basis['consumed002_'+k]for k in('plan','result','terminal','acceptance'))and actual['state_invariants']==basis['consumed002_state']and actual['stream_binding']==basis['consumed002_stream']and actual['host_maintenance_witness']==basis['consumed002_host_witness']and actual['hardware_guard_log']==acceptance['hardware_guard_log']and all(final[k]==basis['consumed002_'+k]for k in('plan','result','terminal','acceptance','actual_review','host_witness','final_backup')),'M5_FIT216_RECOVERY_002_RAW_BINDINGS')
    need(final['status']=='FAILED_ATTEMPT_PRESERVED'and final['preservation_verification']=='PASS'and final['all116_current_source_hashes_and_required_files_covered']is final['all6globalflags_false']is final['actual_process_gone']is True and final['final_trained_checkpoint_available']is final['old_plan_relaunch_allowed']is False and type(final['archive_members_verified'])is int and final['archive_members_verified']==423 and {p.name for p in Path(previous['output_root']).iterdir()}=={'CLAIM.json','RESULT.json','TERMINAL.json','STATE_INVARIANTS.json','STREAM_BINDING.json'},'M5_FIT216_RECOVERY_002_PRESERVED')
    core.future_cpu_parent_stopped(claim['process_identity']);required=[basis['consumed002_'+k]for k in('plan','result','terminal','claim','state','stream','acceptance','actual_review','host_witness')];backup=cold.require_backup(basis['consumed002_final_backup'],required,previous['source_owners']);need(backup['run_id']==name and backup['label']=='FINAL'and backup['members_verified']==423 and backup['candidate_checkpoint_produced']is False,'M5_FIT216_RECOVERY_002_BACKUP')


def final_metadata():
    design=read(DESIGN);basis=design['basis'];parent=read(basis['consumed001_plan']);result=read(basis['consumed001_result']);terminal=read(basis['consumed001_terminal']);claim=read(basis['consumed001_claim']);acceptance=read(basis['consumed001_acceptance']);failure=read(basis['consumed001_actual_review']);final=read(basis['consumed001_final_binding']);state=read(basis['consumed001_state']);observations=read(basis['consumed001_observations']);stream=read(basis['consumed001_stream']);policy=read(ref(o.POLICY));closed=policy[engine.STAGE];value=engine.final_metadata()
    need(design['experiment_id']==NAME and design['stage']==STAGE and design['source']['parent_plan']==basis['consumed001_plan']and parent['source_commit']==design['source']['parent_code_commit']==ANCHOR and len(parent['source_owners'])==113 and parent['design']==basis['fit216_design001'],'M5_FIT216_RECOVERY_AUTHENTIC_SOURCE')
    need(result['status']==terminal['status']=='FAILED_CONSUMED'and result['report']is None and terminal['exit_code']!=0 and terminal['plan']==result['plan']==claim['plan']==acceptance['plan']==basis['consumed001_plan']and terminal['result']==acceptance['result']==basis['consumed001_result']and acceptance['terminal']==basis['consumed001_terminal']and terminal['claim']==result['claim']==acceptance['claim']==basis['consumed001_claim']and acceptance['actual_process_gone']is True and closed['status']=='CLOSED_CONSUMED_FAILED_CONSUMED'and closed['remaining_invocations']==0 and all(closed[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed')),'M5_FIT216_RECOVERY_001_CONSUMED')
    need(final['status']=='FAILED_ATTEMPT_PRESERVED'and final['all113_current_source_hashes_and_required_files_covered']is final['all6globalflags_false']is True and final['final_backup']==basis['consumed001_final_backup']and final['final_trained_checkpoint_available']is False and failure['status']=='CONSUMED_HOST_MAINTENANCE_NO_FINAL_SCORE'and failure['completed_training_updates']==216 and failure['trained_full10_available']is False and state['final_full10_proof']is None and state['eval_invariants']is None and len(state['step_boundaries'])==len(observations['reports'])==len(stream['batches'])==216,'M5_FIT216_RECOVERY_FAILED_EVIDENCE')
    core.future_cpu_parent_stopped(claim['process_identity']);required=[basis[k]for k in('consumed001_plan','consumed001_result','consumed001_terminal','consumed001_claim','consumed001_state','consumed001_observations','consumed001_stream','consumed001_acceptance','consumed001_actual_review','consumed001_host_witness')];cold.require_backup(basis['consumed001_final_backup'],required,parent['source_owners'])
    require_consumed002(design,policy)
    need(parent['model_contract']==design['model_contract']==value['candidate']['model_contract']and parent['physical_input_identity']==design['physical_input_identity']==value['candidate']['physical_input_identity']and parent['recipe']==design['recipe']==value['candidate']['recipe']and parent['schedule']==value['candidate']['schedule']and design['route']=={'flag':'--v3-m5-side-mean-fit216-recovery-plan-sha256','module':'gx1.audit.native_future_state_m5_side_mean_fit216_recovery_v1','no_lane':True,'plan':str(PLAN.relative_to(REPO)),'profile':PROFILE,'root':str(ROOT),'snapshot':str(SNAP)},'M5_FIT216_RECOVERY_UNCHANGED_CANDIDATE_ROUTE');engine.validate_schedule(parent['schedule'],design);expected=copy.deepcopy(parent['limits'])
    for key in('checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes'):expected[key]=2
    need(design['limits']==expected and design['observable_replay']['references']=={'observations':basis['consumed001_observations'],'state':basis['consumed001_state'],'stream':basis['consumed001_stream']},'M5_FIT216_RECOVERY_EXACT_BUDGET_REPLAY');refs={PREFIX+'design':DESIGN};refs=merge_inputs(refs,{PREFIX+k:v for k,v in basis.items()});return {**value,'source_parent':parent,'refs':refs}


metadata=final_metadata


def build_plan(runtime,source_commit=None):
    value=final_metadata();parent=value['source_parent'];design=read(DESIGN);head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();need(source_commit in(None,head)and runtime['source_commit']==head,'M5_FIT216_RECOVERY_FROZEN_HEAD_RUNTIME');core.future_cuda_require_runtime(runtime);train.runtime_compatible({k:parent['metadata']['runtime'][k]for k in('gpu','library_versions')},runtime);changed={engine.SELF,*o.GUARDS};owners={}
    for name,digest in parent['source_owners'].items():
        current=ref(REPO/name)['sha256'];need(name in changed or current==digest,'M5_FIT216_RECOVERY_UNCHANGED_SOURCE:'+name);owners[name]=current
    owners.update({n:ref(REPO/n)['sha256']for n in(SELF,TEST,GUARD_TEST)});old={n:hashlib.sha256(subprocess.check_output(['git','show',ANCHOR+':'+n],cwd=REPO)).hexdigest()for n in changed};bridge=guard.native_v3_m5_side_mean_fit216_recovery_guard_source_bridge(old,producer_commit=ANCHOR);trajectory=copy.deepcopy(parent['metadata']['trajectory']);trajectory.pop('contract_sha256');trajectory.update(schema_version='gx1_v3_m5_side_mean_fit216_recovery_trajectory_v1',design=DESIGN,source_owners=owners,runtime_compatibility={k:copy.deepcopy(runtime[k])for k in('gpu','library_versions')},original_fit216_design=parent['design'],fresh_factory_execution=True);trajectory=train.seal(trajectory);inputs=merge_inputs(parent['inputs'],value['refs']);roles=sorted(k for k,v in inputs.items()if Path(v['path']).suffix not in('.npz','.npy','.pt','.pth','.parquet','.safetensors','.pkl','.pickle','.joblib'));plan=copy.deepcopy(parent);plan.update(schema_version='gx1_native_v3_m5_side_mean_fit216_recovery_plan_v1',stage=STAGE,source_commit=head,source_owners=owners,source_reference_plan=design['source']['parent_plan'],guard_source_bridge=bridge,design=DESIGN,output_root=str(ROOT),inputs=inputs,metadata_input_roles=roles,payload_stat={k:{'size':Path(v['path']).stat().st_size,'mtime_ns':Path(v['path']).stat().st_mtime_ns}for k,v in inputs.items()if k not in roles},limits=operation_limits(),execution=copy.deepcopy(design['execution']),execution_profile=PROFILE,checkpoint_cursors=[216,216],checkpoint_names=['PRE_EVAL216.pt','FINAL216.pt'],pre_eval_checkpoint_enabled=True,observable_replay=copy.deepcopy(design['observable_replay']),scope=design['scope']);plan['metadata'].update(trajectory=trajectory,runtime=copy.deepcopy(runtime));plan['physical_metadata']['runtime']=copy.deepcopy(runtime);return plan


def persist_before_eval(plan,binding,root,*,model,optimizer,make_checkpoint,counts,step_boundaries,observations,stream_binding):
    checkpoint=make_checkpoint(216);before=train.checkpoint_proof(checkpoint);outside_before=engine.outside_state(model);need(len(checkpoint['steps'])==len(step_boundaries)==216 and checkpoint['producer']['original_plan']==binding and set(checkpoint['scores'])=={'INITIAL'}and checkpoint['scores']['INITIAL']==plan['initial_score']and len(outside_before['named_modes'])==625 and len(outside_before['nonpersistent_buffer_names'])==60 and outside_before['grad_none']and all(x is True for x in outside_before['named_modes'].values()),'M5_FIT216_RECOVERY_PRE_EVAL_BOUNDARY');receipt=None;error=None
    try:receipt=o.development_checkpoint(root,'PRE_EVAL216.pt',checkpoint,counts,binding)
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    after=train.checkpoint_proof(make_checkpoint(216));outside_after=engine.outside_state(model);checks={key:before[key]==after[key]for key in before};checks.update(outside_state=outside_before==outside_after,grad_none=outside_after['grad_none'],receipt_written=receipt is not None,IO_completed=error is None);passed=all(checks.values());proof=o.development_publish(root,'PRE_EVAL216_STATE_PROOF.json',{'status':'PASS'if passed else'FAILED_CONSUMED','plan':binding,'checkpoint_receipt':receipt,'before_full10':before,'after_full10':after,'outside_before':outside_before,'outside_after':outside_after,'checks':checks,'counts_after_pre_eval_IO':dict(counts),'error':error,'no_state_restored_as_cleanup':True});need(passed,'M5_FIT216_RECOVERY_PRE_EVAL_IO_MUTATION')
    replay=verify_observable_replay(plan,binding,root,step_boundaries,observations,stream_binding);return {'pre_eval_checkpoint':receipt,'pre_eval_state_proof':proof,'observable_replay':replay}


def verify_observable_replay(plan,binding,root,step_boundaries,observations,stream_binding):
    refs=plan['observable_replay']['references'];old_obs=read(refs['observations']);old_state=read(refs['state']);old_stream=read(refs['stream']);new_obs=read(observations);new_stream=read(stream_binding);keys=('logical_index','rows','RNG_before','RNG_after','issue_mix_binding');old_boundaries=[{k:x[k]for k in keys}for x in old_state['step_boundaries']];new_boundaries=[{k:x[k]for k in keys}for x in step_boundaries];checks={'all216_observer_reports_exact':len(old_obs['reports'])==len(new_obs['reports'])==216 and core.state_sha(old_obs['reports'])==core.state_sha(new_obs['reports']),'complete_stream_exact':len(old_stream['batches'])==len(new_stream['batches'])==216 and core.state_sha(old_stream)==core.state_sha(new_stream),'all216_take_and_RNG_boundaries_exact':len(old_boundaries)==len(new_boundaries)==216 and core.state_sha(old_boundaries)==core.state_sha(new_boundaries),'new_outside_training_checks_pass':all(all(x['outside_checks'].values())for x in step_boundaries)};passed=all(checks.values());result=o.development_publish(root,'TRAIN216_OBSERVABLE_REPLAY.json',{'status':'PASS'if passed else'FAILED_CONSUMED','plan':binding,'old_refs':refs,'new_observations':observations,'new_stream':stream_binding,'checks':checks,'old_observer_reports_sha256':core.state_sha(old_obs['reports']),'new_observer_reports_sha256':core.state_sha(new_obs['reports']),'old_take_RNG_boundaries_sha256':core.state_sha(old_boundaries),'new_take_RNG_boundaries_sha256':core.state_sha(new_boundaries),'old_full_trained_model_available':False,'old_full10_recovered':False,'scope':'Exact saved-observable deterministic replay only; the lost001 full model/full10 is not reconstructed.'});need(passed,'M5_FIT216_RECOVERY_OBSERVABLE_REPLAY_MISMATCH');return result


def physical(plan,binding,root,live):
    captured={}
    def callback(**kwargs):captured.update(persist_before_eval(plan,binding,root,**kwargs))
    report=engine.physical(plan,binding,root,live,pre_eval_checkpoint=callback);need(set(captured)=={'pre_eval_checkpoint','pre_eval_state_proof','observable_replay'},'M5_FIT216_RECOVERY_BOUNDARY_COMPLETED');report['checkpoint_receipts']={**report['checkpoint_receipts'],'PRE_EVAL216':captured['pre_eval_checkpoint']};return {**report,**captured}


def payload_allowlist(plan,root):return engine.payload_allowlist(plan,root)|{str(root/'PRE_EVAL216.pt')}


def hash_allowlist(plan,root):return payload_allowlist(plan,root)|{str(Path(v['path']).resolve())for v in plan['inputs'].values()}


def durable_refs(root):
    return {key:ref(root/name)for key,name in(('pre_eval_checkpoint','PRE_EVAL216.json'),('pre_eval_state_proof','PRE_EVAL216_STATE_PROOF.json'),('observable_replay','TRAIN216_OBSERVABLE_REPLAY.json'),('state_invariants','STATE_INVARIANTS.json'))if(root/name).is_file()}


def inspect(sha,admitted=False):
    bound=guard._native_v3_m5_side_mean_fit216_recovery_bound_plan(sha);binding=bound['plan'];plan=read(binding);need(plan==build_plan(plan['metadata']['runtime'],plan['source_commit']),'M5_FIT216_RECOVERY_EXACT_PLAN');o.recovery_check_inputs(plan);pref=ref(o.POLICY);policy=read(pref);validate_flags(policy,admitted);require_gate(policy[STAGE],binding,admitted);need(policy[STAGE]['design']==DESIGN and not ROOT.exists()and not ROOT.is_symlink(),'M5_FIT216_RECOVERY_FRESH_ROOT');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    if admitted:snapshot(binding,pref)
    return plan,binding,pref,live


def bookends(plan,binding,pref,boots):
    observed=recovery.observe_boots();checks={'plan':lambda:ref(PLAN)==binding,'sources':lambda:all(ref(REPO/n)['sha256']==v for n,v in plan['source_owners'].items()),'inputs':lambda:all(ref(v['path'])==v for v in plan['inputs'].values())and snapshot(binding,pref)['sha256']==pref['sha256'],'policy':lambda:ref(o.POLICY)==pref,'boots':lambda:recovery.boot_matches(boots,observed),'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit']};book={};errors={}
    for name,check in checks.items():
        try:book[name]=bool(check())
        except BaseException as exc:book[name]=False;errors[name]={'type':type(exc).__name__,'message':str(exc)[:2400]}
    return book,{'claimed_boots':boots,'boot_observation':observed,'check_errors':errors}


def run(sha):
    execution=guard.require_native_v3_m5_side_mean_fit216_recovery_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,True);live=json.loads(json.dumps(live,allow_nan=False));root=ROOT;root.mkdir(exist_ok=False);boots={k:live[k]for k in('physical_windows_boot_id','wsl_boot_id')};started=time.monotonic();claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':NAME,'policy_at_claim':pref,'admitted_policy_snapshot':snapshot(binding,pref),'execution':execution,'boots':boots,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False});report=None;error=None
    def stop(*_):raise TimeoutError('M5_FIT216_RECOVERY_INTERNAL_WALL_OR_SIGNAL')
    handlers={sig:signal.getsignal(sig)for sig in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for sig in handlers:signal.signal(sig,stop)
    signal.setitimer(signal.ITIMER_REAL,plan['execution']['internal_seconds'])
    try:
        import torch;allowed=payload_allowlist(plan,root);cp_allowed={str(root/name)for name in('PRE_EVAL216.pt','FINAL216.pt')};npz_allowed={p for p in allowed if Path(p).suffix=='.npz'};old_load=torch.load;old_np_load=o.np.load;torch.load=lambda file,*a,**kw:cold.checked_checkpoint_load(old_load,cp_allowed,file,*a,**kw);o.np.load=lambda file,*a,**kw:engine.checked_numpy_load(old_np_load,npz_allowed,file,*a,**kw);hash_allowed=hash_allowlist(plan,root);sys.addaudithook(lambda e,a:o.development_io_audit(hash_allowed,e,a));o.recovery_check_inputs(plan,physical=True);report=physical(plan,binding,root,live);need(core.common.firewall_state()['denied_attempts']==0,'M5_FIT216_RECOVERY_ZERO_FIREWALL_DENIALS')
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);book,evidence=bookends(plan,binding,pref,boots);error=error or(None if all(book.values())else'M5_FIT216_RECOVERY_BOOKEND_FAILED');rr=o.development_publish(root,'RESULT.json',{'status':STATUS_COMPLETE if error is None else'FAILED_CONSUMED','plan':binding,'run_id':NAME,'claim':claim,'report':report,'error':error,'bookends':book,'bookend_evidence':evidence,'elapsed_seconds':time.monotonic()-started,'test_data_used':False,'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN',**durable_refs(root)});tr=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':rr,'remaining_invocations':0,'relaunch_allowed':False})
        for sig,handler in handlers.items():signal.signal(sig,handler)
    if error:raise RuntimeError(error)
    return {'result':rr,'terminal':tr}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--v3-m5-side-mean-fit216-recovery-plan-sha256',required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args();sha=args.v3_m5_side_mean_fit216_recovery_plan_sha256;need(sys.argv[1:]==['--v3-m5-side-mean-fit216-recovery-plan-sha256',sha]+(['--preflight']if args.preflight else[]),'M5_FIT216_RECOVERY_EXACT_CLI')
    if args.preflight:
        guard.require_native_v3_m5_side_mean_fit216_recovery_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,False);import torch;need(not torch.cuda.is_initialized(),'M5_FIT216_RECOVERY_PREFLIGHT_NO_CUDA');print(json.dumps({'status':STATUS_PREFLIGHT,'plan':binding,'policy':pref,'physical_input_identity':plan['physical_input_identity'],'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':ROOT.exists()}))
    else:print(json.dumps(run(sha),sort_keys=True))

if __name__=='__main__':main()
