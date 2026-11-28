"""One exact own216→432 continuation; existing M5 numerical loop owns execution."""
from pathlib import Path
import argparse,copy,hashlib,json,signal,subprocess,sys,time
REPO=Path(__file__).resolve().parents[2]
if str(REPO)not in sys.path:sys.path.insert(0,str(REPO))
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
_FIREWALL=install_native_m5_direction_io_firewall()
from gx1.audit import native_future_state_m5_side_mean_fit216_v1 as engine
from gx1.audit import native_future_state_fixed_continuation_v1 as fixed
from gx1.audit import native_future_state_m5_side_mean_fit216_recovery_v1 as parent_owner
o=engine.o;core=engine.core;train=engine.train;guard=engine.guard;cold=engine.cold;q=engine.q;recovery=engine.recovery;need=engine.need;read=o.read;ref=o.ref;E=o.E
NAME='NATIVE_V3_M5_SIDE_MEAN_PASS2_20261128_002';STAGE=NAME.lower();PLAN=REPO/'configs/research'/(NAME+'.json');ROOT=Path('/home/andre2/GX1_RUNS')/NAME
SNAP=E/'V3_M5_SIDE_MEAN_PASS2_ADMITTED_POLICY_20261128_002.json';SNAPSHOT=SNAP
DESIGN={'path':str(E/'V3_M5_SIDE_MEAN_PASS2_DESIGN_20261128_002.json'),'sha256':'007d238ae896a1da2aa8b8c18f55c32fb3751b013331418f9236d65c3fbd024e'}
ANCHOR='13ba237d08da236f8f390531491dd3ddd86ca4f9';SELF='gx1/audit/native_future_state_m5_side_mean_pass2_v1.py';TEST='tests/test_native_m5_side_mean_pass2_v1.py';GUARD_TEST='tests/test_native_m5_side_mean_pass2_guard_v1.py'
PROFILE='gx1_v3_m5_side_mean_pass2_trainer20g_v1';STATUS_PREFLIGHT='PREFLIGHT_V3_M5_SIDE_MEAN_PASS2_METADATA_ONLY';STATUS_COMPLETE='COMPLETE_V3_M5_SIDE_MEAN_PASS2';PREFIX='m5_side_mean_pass2_'
merge_inputs=engine.merge_inputs;validate_flags=engine.validate_flags


def gate(binding,admitted=False):
    value=engine.gate(binding,admitted);value['status']='ADMITTED_EXACT_V3_M5_SIDE_MEAN_PASS2'if admitted else'PREPARED_CLOSED_NOT_ADMITTED';return value


def require_gate(value,binding,admitted=False):
    expected=gate(binding,admitted);need(type(value)is dict and type(value.get('remaining_invocations'))is int and all(type(value.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(value.get(k)==v for k,v in expected.items()),'M5_SIDE_MEAN_PASS2_TYPED_GATE');return value


def snapshot(binding,pref):
    sr=ref(SNAP);policy=read(sr);need(pref=={'path':str(o.POLICY),'sha256':sr['sha256']},'M5_SIDE_MEAN_PASS2_EXACT_SNAPSHOT');validate_flags(policy,True);require_gate(policy[STAGE],binding,True);need(policy[STAGE]['design']==DESIGN,'M5_SIDE_MEAN_PASS2_SNAPSHOT_DESIGN');return sr


def operation_limits():return copy.deepcopy(read(DESIGN)['limits'])


def continuation_schedule(parent,original,design):
    spec={'scope':design['scope'],'order':{'source216_schedule_sha256':design['order']['parent216_schedule_sha256'],'original432_schedule_sha256':design['order']['original432_schedule_sha256']}};schedule=fixed.continuation_schedule(parent,original,spec);suffix=schedule['cohort_takes'][216:432]
    need(schedule['cohort_take_state_sha256_by_logical_batch'][216:432]==design['order']['suffix_take_state_sha256']and sum(map(len,suffix))==design['order']['suffix_rows']==20727 and [i for i in range(216,432)if schedule['logical_step_rows'][i]!=96]==design['order']['short_global_take_indices']==[428]and schedule['logical_step_rows'][428]==design['order']['short_batch_rows']==87,'M5_SIDE_MEAN_PASS2_EXACT_SUFFIX');return schedule



def require_rejected001(design,policy,original):
    b=design['basis'];previous=read(b['unclaimed_rejected001_plan']);rejection=read(b['unclaimed_rejected001_guard_rejection']);saved=read(rejection['policy_at_rejection']);name='NATIVE_V3_M5_SIDE_MEAN_PASS2_20261128_001';closed=policy[name.lower()];prepared=saved[name.lower()];oldroot=ROOT.parent/name;oldsnapshot=SNAP.with_name('V3_M5_SIDE_MEAN_PASS2_ADMITTED_POLICY_20261128_001.json')
    need(previous['stage']==name.lower()and previous['output_root']==str(oldroot)and previous['schema_version']=='gx1_native_v3_m5_side_mean_pass2_plan_v1'and len(previous['source_owners'])==119 and previous['source_owners'][engine.SELF]=='95617170bb0a08ef150e247bc110871ec4bbd8b205387c158f0285c5bbc9a55b'and previous['source_commit']==rejection['source_commit']and previous['parent_plan']==b['completed_own216_plan']and previous['parent_receipt']==b['completed_own216_FINAL_receipt']and previous['parent_checkpoint']==b['completed_own216_FINAL_checkpoint']and previous['matched_original_PASS2']==b['matched_original_PASS2']and all(previous[k]==design[k]for k in('model_contract','physical_input_identity','recipe','limits','execution')),'M5_SIDE_MEAN_PASS2_REJECTED001_IDENTITY')
    need(closed['status']==rejection['status']=='CLOSED_UNCLAIMED_GUARD_REJECTED'and prepared['status']=='PREPARED_CLOSED_NOT_ADMITTED'and closed['guard_rejection']==b['unclaimed_rejected001_guard_rejection']and closed['plan']==prepared['plan']==rejection['plan']==b['unclaimed_rejected001_plan']and closed['design']==prepared['design']==rejection['design']==previous['design']and all(type(g['remaining_invocations'])is int and g['remaining_invocations']==0 and all(g[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed'))for g in(closed,prepared)),'M5_SIDE_MEAN_PASS2_REJECTED001_CLOSED');validate_flags(saved,False)
    need(type(rejection['remaining_invocations'])is int and rejection['remaining_invocations']==0 and all(rejection[k]is False for k in('relaunch_allowed','ROOT_exists','CLAIM_exists','NN_run_entrypoint_called','admitted_policy_snapshot_exists','model_target_loss_recipe_changes'))and rejection['published_plan_preserved_without_rewrite']is True and rejection['original432_plan']==b['original432_plan']and rejection['observed_schema']=={'lane':'fit','phase_present':False}and original.get('lane')=='fit'and 'phase'not in original,'M5_SIDE_MEAN_PASS2_REJECTED001_NO_EXECUTION')
    need(not oldroot.exists()and not oldroot.is_symlink()and not(oldroot/'CLAIM.json').exists()and not oldsnapshot.exists()and not oldsnapshot.is_symlink()and ref(rejection['prepare_log']['path'])==rejection['prepare_log'],'M5_SIDE_MEAN_PASS2_REJECTED001_ABSENT');return {PREFIX+'rejected001_policy_at_rejection':rejection['policy_at_rejection'],PREFIX+'rejected001_prepare_log':rejection['prepare_log']}


def final_metadata():
    design=read(DESIGN);b=design['basis'];parent=read(b['completed_own216_plan']);result=read(b['completed_own216_result']);terminal=read(b['completed_own216_terminal']);acceptance=read(b['completed_own216_acceptance']);actual=read(b['completed_own216_actual_review']);claim=read(result['claim']);receipt=read(b['completed_own216_FINAL_receipt']);report=result['report'];policy=read(ref(o.POLICY));closed=policy[parent['stage']];value=engine.final_metadata();original=read(b['original432_plan']);old_result=read(b['original432_result']);old_terminal=read(b['original432_terminal']);old_score=read(b['matched_original_PASS2']);numeric=read(b['own216_numeric_score']);state=read(report['state_invariants'])
    rejected_refs=require_rejected001(design,policy,original)
    need(design['experiment_id']==NAME and design['stage']==STAGE and design['scope']['starting_global_cursor']==216 and design['scope']['locked_final_global_cursor']==432 and parent['schema_version']=='gx1_native_v3_m5_side_mean_fit216_recovery_plan_v1'and len(parent['source_owners'])==116 and result['status']==parent_owner.STATUS_COMPLETE and result['error']is None and terminal['status']==acceptance['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['plan']==result['plan']==claim['plan']==acceptance['plan']==b['completed_own216_plan']and terminal['result']==acceptance['result']==b['completed_own216_result']and terminal['claim']==acceptance['claim']==result['claim']and acceptance['terminal']==b['completed_own216_terminal']and acceptance['actual_process_gone']is acceptance['hardware_guard_accepted']is acceptance['all_bookends_pass']is actual['technical_complete']is actual['all6_bookends_pass']is True and set(result['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in result['bookends'].values()),'M5_SIDE_MEAN_PASS2_AUTHENTIC_COMPLETE_PARENT')
    need(closed['status']=='CLOSED_CONSUMED_COMPLETE'and type(closed['remaining_invocations'])is int and closed['remaining_invocations']==0 and all(closed[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed'))and closed['plan']==b['completed_own216_plan']and closed['final_backup']==b['completed_own216_FINAL_backup']and terminal['remaining_invocations']==claim['remaining_invocations']==0 and terminal['relaunch_allowed']is claim['relaunch_allowed']is False,'M5_SIDE_MEAN_PASS2_PARENT_CLOSED');core.future_cpu_parent_stopped(claim['process_identity'])
    need(receipt['checkpoint']==b['completed_own216_FINAL_checkpoint']and report['checkpoint_receipts']['216']==b['completed_own216_FINAL_receipt']and receipt['original_plan']==receipt['execution_plan']==b['completed_own216_plan']and receipt['producer_lane']=='fit'and receipt['logical_cursor']==receipt['optimizer_updates']==report['ending_cursor']==216 and receipt['trajectory_sha256']==parent['metadata']['trajectory']['contract_sha256']and train.require_recovery_checkpoint_proof(receipt['proof'])==report['full_final_state_proof']==state['final_full10_proof']and receipt['proof']['trajectory']==core.state_sha(parent['metadata']['trajectory'])and receipt['proof']['position']==core.state_sha(train.position(parent['schedule'],216))and state['status']=='PASS'and all(state['checks'].values())and report['counts']==parent['limits']==acceptance['counts'],'M5_SIDE_MEAN_PASS2_PARENT_FULL10');core.future_cuda_runtime_matches(parent['metadata']['runtime'],receipt['producer_runtime'])
    need(parent['model_contract']==design['model_contract']==value['candidate']['model_contract']and parent['physical_input_identity']==design['physical_input_identity']==value['candidate']['physical_input_identity']and parent['training_objective']=='M5_side_mean'and parent['backbone_gradient_policy']is None and design['training_objective_contract']==parent['training_objective_contract']and design['legacy_prior_and_score_objective_contract']==parent['legacy_prior_and_score_objective_contract']and {**parent['recipe'],'passes':2}==design['recipe']and parent['initial_plan']==b['own_INITIAL_plan']and parent['initial_score']==b['own_INITIAL_score']and numeric['phase']=='PASS1'and numeric['rows']==20727 and numeric['batches']==81 and report['numeric_owner_score']==b['own216_numeric_score']and report['comparison']==b['own216_comparison'],'M5_SIDE_MEAN_PASS2_UNCHANGED_OBJECTIVE_PHYSICAL_BASELINE')
    need(old_result['status']=='COMPLETE_V3_ISSUE_MIX_FIT'and old_result['error']is None and old_terminal['status']=='COMPLETE'and old_terminal['exit_code']==0 and old_result['plan']==old_terminal['plan']==b['original432_plan']and old_terminal['result']==b['original432_result']and old_terminal['claim']==old_result['claim']and old_result['report']['ending_cursor']==432 and old_result['report']['scores']['PASS2']==b['matched_original_PASS2']and old_score['phase']=='PASS2'and old_score['rows']==20727 and old_score['batches']==81 and all(old_result['bookends'].values())and numeric['truth_sha256']==old_score['truth_sha256']and numeric['review']['spec_sha256']==old_score['review']['spec_sha256']and numeric['review']['COHORT_score_prior_sha256']==old_score['review']['COHORT_score_prior_sha256'],'M5_SIDE_MEAN_PASS2_MATCHED_ORIGINAL_PASS2');continuation_schedule(parent,original,design)
    required=[b[k]for k in('completed_own216_plan','completed_own216_result','completed_own216_terminal','completed_own216_acceptance','completed_own216_FINAL_receipt','completed_own216_FINAL_checkpoint','own216_numeric_score','own216_comparison')]+[result['claim'],report['state_invariants'],report['observations'],report['pre_eval_checkpoint'],report['pre_eval_state_proof'],report['observable_replay'],report['final_score'],numeric['logits']];backup=cold.require_backup(b['completed_own216_FINAL_backup'],required,parent['source_owners']);need(backup['members_verified']==447 and backup['run_id']==Path(parent['output_root']).name and backup['label']=='FINAL'and backup['candidate_checkpoint_produced']is True,'M5_SIDE_MEAN_PASS2_PARENT_FINAL_BACKUP')
    refs={**rejected_refs,PREFIX+'design':DESIGN,**{PREFIX+k:v for k,v in b.items()},PREFIX+'parent_claim':result['claim'],PREFIX+'parent_state':report['state_invariants'],PREFIX+'parent_score':report['final_score'],PREFIX+'parent_logits':numeric['logits'],PREFIX+'parent_policy_snapshot':claim['admitted_policy_snapshot']};return {'candidate':value['candidate'],'parent':parent,'receipt':receipt,'original':original,'refs':refs,'report':report}


metadata=final_metadata


def build_plan(runtime,source_commit=None):
    value=final_metadata();design=read(DESIGN);parent=value['parent'];b=design['basis'];head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();need(source_commit in(None,head)and runtime['source_commit']==head,'M5_SIDE_MEAN_PASS2_FROZEN_SOURCE_RUNTIME');core.future_cuda_require_runtime(runtime);train.runtime_compatible({k:parent['metadata']['runtime'][k]for k in('gpu','library_versions')},runtime);changed={engine.SELF,*o.GUARDS};owners={}
    for name,digest in parent['source_owners'].items():
        current=ref(REPO/name)['sha256'];need(name in changed or current==digest,'M5_SIDE_MEAN_PASS2_UNCHANGED_SOURCE:'+name);owners[name]=current
    owners.update({n:ref(REPO/n)['sha256']for n in(SELF,TEST,GUARD_TEST)});old={n:hashlib.sha256(subprocess.check_output(['git','show',ANCHOR+':'+n],cwd=REPO)).hexdigest()for n in changed};bridge=guard.native_v3_m5_side_mean_pass2_guard_source_bridge(old,producer_commit=ANCHOR);schedule=continuation_schedule(parent,value['original'],design);trajectory=fixed.continuation_trajectory(parent,schedule,DESIGN);trajectory.pop('contract_sha256');trajectory.update(schema_version='gx1_v3_m5_side_mean_pass2_trajectory_v1',design=DESIGN,recipe=copy.deepcopy(design['recipe']),source_owners=owners,runtime_compatibility={k:copy.deepcopy(runtime[k])for k in('gpu','library_versions')});trajectory=train.seal(trajectory);inputs=merge_inputs(parent['inputs'],value['refs']);roles=sorted(k for k,v in inputs.items()if Path(v['path']).suffix not in('.npz','.npy','.pt','.pth','.parquet','.safetensors','.pkl','.pickle','.joblib'));plan=copy.deepcopy(parent)
    plan.update(schema_version='gx1_native_v3_m5_side_mean_pass2_plan_v1',stage=STAGE,source_commit=head,source_owners=owners,source_reference_plan=b['completed_own216_plan'],guard_source_bridge=bridge,design=DESIGN,output_root=str(ROOT),parent_plan=b['completed_own216_plan'],parent_receipt=b['completed_own216_FINAL_receipt'],parent_checkpoint=b['completed_own216_FINAL_checkpoint'],original_producer_plan=b['original432_plan'],parent_score=value['report']['final_score'],parent_numeric_score=b['own216_numeric_score'],matched_original_PASS2=b['matched_original_PASS2'],inputs=inputs,metadata_input_roles=roles,payload_stat={k:{'size':Path(v['path']).stat().st_size,'mtime_ns':Path(v['path']).stat().st_mtime_ns}for k,v in inputs.items()if k not in roles},recipe=copy.deepcopy(design['recipe']),schedule=schedule,actual_phase='FINAL432',numeric_owner_phase='PASS2',starting_cursor=216,ending_cursor=432,checkpoint_cursors=[432,432],checkpoint_names=['PRE_EVAL432.pt','FINAL432.pt'],pre_eval_checkpoint_enabled=True,limits=operation_limits(),execution=copy.deepcopy(design['execution']),execution_profile=PROFILE,scope=design['scope']);plan['metadata'].update(parent_plan=b['completed_own216_plan'],parent_receipt=copy.deepcopy(value['receipt']),trajectory=trajectory,runtime=copy.deepcopy(runtime));plan['physical_metadata']['runtime']=copy.deepcopy(runtime);return plan


def require_physical_plan(plan):
    need(plan['schema_version']=='gx1_native_v3_m5_side_mean_pass2_plan_v1'and plan['design']==DESIGN and plan['stage']==STAGE and plan['starting_cursor']==216 and plan['ending_cursor']==432 and plan['actual_phase']=='FINAL432'and plan['numeric_owner_phase']=='PASS2'and plan['training_objective']=='M5_side_mean'and plan['backbone_gradient_policy']is None and plan['pre_eval_checkpoint_enabled']is True and plan['limits']==operation_limits(),'M5_SIDE_MEAN_PASS2_ONLY_FIXED_SEGMENT')


def validate_physical_schedule(plan):
    need(plan['schedule']==continuation_schedule(read(plan['parent_plan']),read(plan['original_producer_plan']),read(DESIGN)),'M5_SIDE_MEAN_PASS2_ACTUAL_SCHEDULE')


def restore_parent(model,optimizer,plan,live,counts,fresh):
    import torch
    parent=read(plan['parent_plan']);receipt=plan['metadata']['parent_receipt'];cp_ref=plan['parent_checkpoint'];need(cp_ref==receipt['checkpoint']and ref(cp_ref['path'])==cp_ref and not optimizer.state,'M5_SIDE_MEAN_PASS2_ONLY_OWN216_LOAD');cp=torch.load(cp_ref['path'],map_location='cpu',weights_only=True);counts['checkpoint_loads']+=1;need(cp['producer']=={'original_plan':plan['parent_plan'],'lane':'fit','runtime':receipt['producer_runtime']}and len(cp['steps'])==216 and cp['scores']=={'INITIAL':plan['initial_score'],'FINAL216':plan['parent_score']}and train.checkpoint_proof(cp)==receipt['proof'],'M5_SIDE_MEAN_PASS2_AUTHENTIC_PARENT_BEFORE_COPY');steps=copy.deepcopy(cp['steps']);scores=copy.deepcopy(cp['scores']);train.strict_restore(model,optimizer,cp,trajectory=parent['metadata']['trajectory'],original_plan_ref=plan['parent_plan'],expected_cursor=216,current_runtime=live,expected_state_proof=receipt['proof']);counts['model_restores']+=1;del cp
    proof=train.checkpoint_proof(train.make_checkpoint(model,optimizer,trajectory=parent['metadata']['trajectory'],original_plan_ref=plan['parent_plan'],lane='fit',cursor=216,steps=steps,scores=scores,producer_runtime=live));need(proof==receipt['proof'],'M5_SIDE_MEAN_PASS2_RESTORED_PARENT_ALL10');outside=engine.outside_state(model);engine.require_outside(fresh,outside);engine.require_outside(read(plan['inputs'][PREFIX+'parent_state'])['final'],outside);return steps,scores,proof


def persist_before_eval(plan,binding,root,*,model,optimizer,make_checkpoint,counts,step_boundaries,observations,stream_binding):
    checkpoint=make_checkpoint(432);before=train.checkpoint_proof(checkpoint);outside_before=engine.outside_state(model);parent_proof=plan['metadata']['parent_receipt']['proof'];need(len(checkpoint['steps'])==432 and len(step_boundaries)==216 and core.state_sha(checkpoint['steps'][:216])==parent_proof['steps']and core.state_sha(checkpoint['scores'])==parent_proof['scores']and checkpoint['producer']['original_plan']==binding and checkpoint['scores']=={'INITIAL':plan['initial_score'],'FINAL216':plan['parent_score']}and len(outside_before['named_modes'])==625 and len(outside_before['nonpersistent_buffer_names'])==60 and outside_before['grad_none']and all(x is True for x in outside_before['named_modes'].values()),'M5_SIDE_MEAN_PASS2_PRE_EVAL_BOUNDARY');receipt=None;error=None
    try:receipt=o.development_checkpoint(root,'PRE_EVAL432.pt',checkpoint,counts,binding)
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    after=train.checkpoint_proof(make_checkpoint(432));outside_after=engine.outside_state(model);checks={k:before[k]==after[k]for k in before};checks.update(outside_state=outside_before==outside_after,grad_none=outside_after['grad_none'],receipt_written=receipt is not None,IO_completed=error is None);passed=all(checks.values());proof=o.development_publish(root,'PRE_EVAL432_STATE_PROOF.json',{'status':'PASS'if passed else'FAILED_CONSUMED','plan':binding,'checkpoint_receipt':receipt,'before_full10':before,'after_full10':after,'outside_before':outside_before,'outside_after':outside_after,'checks':checks,'counts_after_pre_eval_IO':dict(counts),'observations':observations,'stream_binding':stream_binding,'parent216_steps_and_scores_unchanged':True,'error':error,'no_state_restored_as_cleanup':True});need(passed,'M5_SIDE_MEAN_PASS2_PRE_EVAL_IO_MUTATION');return {'pre_eval_checkpoint':receipt,'pre_eval_state_proof':proof}


def compare_scores(initial,parent,original,current):
    refs={'own_INITIAL':('INITIAL',initial),'own_FINAL216':('FINAL216',parent),'original_same_budget_PASS2':('ORIGINAL_PASS2',original)};comparisons={key:fixed.compare_reviews(before['review'],current['review'],label,'FINAL432')for key,(label,before)in refs.items()};return {'actual_phase':'FINAL432','numeric_owner_phase':'PASS2','comparisons':comparisons,'all5_TRAIN_verdict':current['review']['candidate_TRAIN_comparison_verdict'],'equal_target_AUC':'NOT_IMPLEMENTED','later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'}


def publish_scores(plan,root,numeric_score,current):
    need(current['phase']=='PASS2'and current['review']['phase']=='PASS2'and current['review']['candidate_TRAIN_comparison_verdict']==current['review']['fixed_phase_comparison_verdict'],'M5_SIDE_MEAN_PASS2_ACTUAL_PHASE_VERDICT');comparison=o.development_publish(root,'FINAL432_COMPARISONS.json',compare_scores(read(plan['initial_score']),read(plan['parent_numeric_score']),read(plan['matched_original_PASS2']),current));wrapper=o.development_publish(root,'FINAL432_SCORE.json',{'actual_phase':'FINAL432','global_cursor':432,'numeric_owner_phase':'PASS2','numeric_owner_score':numeric_score,'numeric_owner_logits':current['logits'],'INITIAL_score':plan['initial_score'],'FINAL216_score':plan['parent_score'],'original_same_budget_PASS2':plan['matched_original_PASS2'],'comparison':comparison,'all5_TRAIN_verdict':current['review']['candidate_TRAIN_comparison_verdict'],'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'});return comparison,wrapper


def physical(plan,binding,root,live):
    captured={}
    def callback(**kwargs):captured.update(persist_before_eval(plan,binding,root,**kwargs))
    report=engine.physical(plan,binding,root,live,pre_eval_checkpoint=callback,pass2=True);need(set(captured)=={'pre_eval_checkpoint','pre_eval_state_proof'},'M5_SIDE_MEAN_PASS2_BOUNDARY_COMPLETED');report['checkpoint_receipts']['PRE_EVAL432']=captured['pre_eval_checkpoint'];return {**report,**captured}


def payload_allowlist(plan,root):return {str(Path(plan['inputs'][k]['path']).resolve())for k in('feature_archive','target_arrays')}|{str(Path(plan['parent_checkpoint']['path']).resolve()),str(root/'PRE_EVAL432.pt'),str(root/'FINAL432.pt'),str(root/'FINAL432'/'PASS2_LOGITS.npz')}


def hash_allowlist(plan,root):return payload_allowlist(plan,root)|{str(Path(v['path']).resolve())for v in plan['inputs'].values()}


def durable_refs(root):return {key:ref(root/name)for key,name in(('pre_eval_checkpoint','PRE_EVAL432.json'),('pre_eval_state_proof','PRE_EVAL432_STATE_PROOF.json'),('state_invariants','STATE_INVARIANTS.json'))if(root/name).is_file()}


def inspect(sha,admitted=False):
    bound=guard._native_v3_m5_side_mean_pass2_bound_plan(sha);binding=bound['plan'];plan=read(binding);need(plan==build_plan(plan['metadata']['runtime'],plan['source_commit']),'M5_SIDE_MEAN_PASS2_EXACT_PLAN');o.recovery_check_inputs(plan);pref=ref(o.POLICY);policy=read(pref);validate_flags(policy,admitted);require_gate(policy[STAGE],binding,admitted);need(policy[STAGE]['design']==DESIGN and not ROOT.exists()and not ROOT.is_symlink(),'M5_SIDE_MEAN_PASS2_FRESH_ROOT');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    if admitted:snapshot(binding,pref)
    return plan,binding,pref,live


def bookends(plan,binding,pref,boots):
    observed=recovery.observe_boots();checks={'plan':lambda:ref(PLAN)==binding,'sources':lambda:all(ref(REPO/n)['sha256']==v for n,v in plan['source_owners'].items()),'inputs':lambda:all(ref(v['path'])==v for v in plan['inputs'].values())and snapshot(binding,pref)['sha256']==pref['sha256'],'policy':lambda:ref(o.POLICY)==pref,'boots':lambda:recovery.boot_matches(boots,observed),'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit']};book={};errors={}
    for name,check in checks.items():
        try:book[name]=bool(check())
        except BaseException as exc:book[name]=False;errors[name]={'type':type(exc).__name__,'message':str(exc)[:2400]}
    return book,{'claimed_boots':boots,'boot_observation':observed,'check_errors':errors}


def run(sha):
    execution=guard.require_native_v3_m5_side_mean_pass2_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,True);live=json.loads(json.dumps(live,allow_nan=False));root=ROOT;root.mkdir(exist_ok=False);boots={k:live[k]for k in('physical_windows_boot_id','wsl_boot_id')};started=time.monotonic();claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':NAME,'policy_at_claim':pref,'admitted_policy_snapshot':snapshot(binding,pref),'execution':execution,'boots':boots,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False});report=None;error=None
    def stop(*_):raise TimeoutError('M5_SIDE_MEAN_PASS2_INTERNAL_WALL_OR_SIGNAL')
    handlers={sig:signal.getsignal(sig)for sig in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for sig in handlers:signal.signal(sig,stop)
    signal.setitimer(signal.ITIMER_REAL,plan['execution']['internal_seconds'])
    try:
        import torch;allowed=payload_allowlist(plan,root);cp_allowed={str(Path(plan['parent_checkpoint']['path']).resolve()),str(root/'PRE_EVAL432.pt'),str(root/'FINAL432.pt')};npz_allowed={p for p in allowed if Path(p).suffix=='.npz'};old_load=torch.load;old_np_load=o.np.load;torch.load=lambda file,*a,**kw:cold.checked_checkpoint_load(old_load,cp_allowed,file,*a,**kw);o.np.load=lambda file,*a,**kw:engine.checked_numpy_load(old_np_load,npz_allowed,file,*a,**kw);hash_allowed=hash_allowlist(plan,root);sys.addaudithook(lambda e,a:o.development_io_audit(hash_allowed,e,a));o.recovery_check_inputs(plan,physical=True);report=physical(plan,binding,root,live);need(core.common.firewall_state()['denied_attempts']==0,'M5_SIDE_MEAN_PASS2_ZERO_FIREWALL_DENIALS')
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);book,evidence=bookends(plan,binding,pref,boots);error=error or(None if all(book.values())else'M5_SIDE_MEAN_PASS2_BOOKEND_FAILED');rr=o.development_publish(root,'RESULT.json',{'status':STATUS_COMPLETE if error is None else'FAILED_CONSUMED','plan':binding,'run_id':NAME,'claim':claim,'report':report,'error':error,'bookends':book,'bookend_evidence':evidence,'elapsed_seconds':time.monotonic()-started,'test_data_used':False,'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN',**durable_refs(root)});tr=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':rr,'remaining_invocations':0,'relaunch_allowed':False})
        for sig,handler in handlers.items():signal.signal(sig,handler)
    if error:raise RuntimeError(error)
    return {'result':rr,'terminal':tr}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--v3-m5-side-mean-pass2-plan-sha256',required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args();sha=args.v3_m5_side_mean_pass2_plan_sha256;need(sys.argv[1:]==['--v3-m5-side-mean-pass2-plan-sha256',sha]+(['--preflight']if args.preflight else[]),'M5_SIDE_MEAN_PASS2_EXACT_CLI')
    if args.preflight:
        guard.require_native_v3_m5_side_mean_pass2_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,False);import torch;need(not torch.cuda.is_initialized(),'M5_SIDE_MEAN_PASS2_PREFLIGHT_NO_CUDA');print(json.dumps({'status':STATUS_PREFLIGHT,'plan':binding,'policy':pref,'physical_input_identity':plan['physical_input_identity'],'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':ROOT.exists()}))
    else:print(json.dumps(run(sha),sort_keys=True))

if __name__=='__main__':main()
