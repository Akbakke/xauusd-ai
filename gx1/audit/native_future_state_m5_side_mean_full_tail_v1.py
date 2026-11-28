"""One admitted full-context B96/B22 mechanical check; never a MAIN initializer."""
from pathlib import Path
import argparse,copy,hashlib,json,signal,subprocess,sys,time
REPO=Path(__file__).resolve().parents[2]
if str(REPO)not in sys.path:sys.path.insert(0,str(REPO))
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
_FIREWALL=install_native_m5_direction_io_firewall()
from gx1.audit import native_future_state_m5_side_mean_full_train_v1 as backend
from gx1.audit import native_future_state_m5_side_mean_pass2_v1 as lifecycle

o=backend.o;core=backend.core;train=backend.train;cold=backend.cold;guard=lifecycle.guard;recovery=lifecycle.recovery;need=backend.need;read=o.read;ref=o.ref;E=o.E
NAME='NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL_MECHANICS_20261128_002';STAGE=NAME.lower();PLAN=REPO/'configs/research'/(NAME+'.json');ROOT=Path('/home/andre2/GX1_RUNS')/NAME
SNAP=E/(NAME+'_ADMITTED_POLICY.json');SNAPSHOT=SNAP
DESIGN={'path':str(E/'V3_M5_SIDE_MEAN_FULL_TAIL_MECHANICS_DESIGN_20261128_002.json'),'sha256':'428b623ab74593e643f1d32fc0f23d2fa782c0810f48eecf22409524674fd3b3'}
ANCHOR='50818122a55f7d279e6c48626f01d8141af63130';SELF='gx1/audit/native_future_state_m5_side_mean_full_tail_v1.py';TEST='tests/test_native_m5_side_mean_full_tail_v1.py';GUARD_TEST='tests/test_native_m5_side_mean_full_tail_guard_v1.py'
FLAG='--v3-m5-side-mean-full-tail-plan-sha256';PROFILE='gx1_v3_m5_side_mean_full_tail_trainer20g_v1';STATUS_PREFLIGHT='PREFLIGHT_V3_M5_SIDE_MEAN_FULL_TAIL_METADATA_ONLY';STATUS_COMPLETE='COMPLETE_V3_M5_SIDE_MEAN_FULL_TAIL';PREFIX='m5_side_mean_full_tail_';merge_inputs=lifecycle.merge_inputs


def gate(binding,admitted=False):
    need(type(admitted)is bool,'M5_FULL_TAIL_TYPED_ADMISSION');return {'status':'ADMITTED_EXACT_V3_M5_SIDE_MEAN_FULL_TAIL'if admitted else'PREPARED_CLOSED_NOT_ADMITTED','plan':binding,'lane':'technical_tail','source_design':backend.DESIGN,'design':DESIGN,'execution_authorized':admitted,'training_authorized':admitted,'optimizer_authorized':admitted,'remaining_invocations':int(admitted),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False}


def require_gate(value,binding,admitted=False):
    expected=gate(binding,admitted);need(type(value)is dict and type(value.get('remaining_invocations'))is int and all(type(value.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(value.get(k)==v for k,v in expected.items()),'M5_FULL_TAIL_TYPED_GATE');return value


def validate_flags(policy,admitted=False):
    train.validate_training_flags(policy,main=False,admitted=admitted);need(policy.get('exit_training_and_evaluation_this_wave')is False,'M5_FULL_TAIL_EXIT_CLOSED')


def snapshot(binding,pref):
    sr=ref(SNAP);policy=read(sr);need(pref=={'path':str(o.POLICY),'sha256':sr['sha256']},'M5_FULL_TAIL_EXACT_SNAPSHOT');validate_flags(policy,True);require_gate(policy[STAGE],binding,True);return sr


def operation_limits():
    value=backend.operation_limits('technical_tail');need(value==read(DESIGN)['limits'],'M5_FULL_TAIL_EXACT_BACKEND_LIMITS');return value


def tail_schedule(canonical):
    need(canonical['rows']==354550 and canonical['logical_batches']==canonical['batches_per_pass']==3694 and canonical['batch_rows']==96 and canonical['passes']==1 and canonical['drop_last']is canonical['shuffle']is False and train.seal({k:v for k,v in canonical.items()if k!='contract_sha256'})==canonical,'M5_FULL_TAIL_FULL_CLOCK_SEAL')
    value={k:copy.deepcopy(v)for k,v in canonical.items()if k not in('contract_sha256','batch_issue_ns_sha256','batch_source_rows_sha256','update_flags')};value.update(schema_version='gx1_m5_full_tail_mechanics_schedule_v1',logical_batches=2,optimizer_updates=2,selected_full_batch_indices=[0,3693],full_schedule_sha256=canonical['contract_sha256'])
    for key in('batch_issue_ns_sha256','batch_source_rows_sha256','update_flags'):value[key]=[canonical[key][i]for i in(0,3693)]
    need(value['update_flags']==[True,True],'M5_FULL_TAIL_SUPPORT_FLAGS');return train.seal(value)



def require_closed001(design):
    b=design['basis'];previous=read(b['consumed001_plan']);result=read(b['consumed001_result']);terminal=read(b['consumed001_terminal']);claim=read(b['consumed001_claim']);state=read(b['consumed001_STATE']);acceptance=read(b['consumed001_acceptance']);review=read(b['consumed001_failure_runtime_review']);policy=read(ref(o.POLICY));closed=policy[previous['stage']];error='ValueError:PROVIDER_HLC_LEARNING_M5_FULL_REAL_FULL_METADATA_RECIPE'
    need(previous['design']==b['consumed001_design']and previous['source_design']==backend.DESIGN and previous['run_id']=='NATIVE_V3_M5_SIDE_MEAN_FULL_TAIL_MECHANICS_20261128_001'and closed['status']=='CLOSED_CONSUMED_FAILED_CONSUMED'and type(closed['remaining_invocations'])is int and closed['remaining_invocations']==0 and all(closed.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','test_authorized','spending_authorized','main_fit_authorized'))and all(closed[k]==b[role]for k,role in(('plan','consumed001_plan'),('result','consumed001_result'),('terminal','consumed001_terminal'),('acceptance','consumed001_acceptance'),('final_backup','consumed001_final_backup'),('failure_runtime_review','consumed001_failure_runtime_review'))),'M5_FULL_TAIL_CONSUMED001_CLOSED')
    need(result['status']==terminal['status']==acceptance['status']=='FAILED_CONSUMED'and terminal['exit_code']==1 and result['error']==state['original_error']==review['failure']==error and result['report']is None and result['plan']==terminal['plan']==claim['plan']==acceptance['plan']==b['consumed001_plan']and terminal['result']==acceptance['result']==b['consumed001_result']and result['claim']==terminal['claim']==acceptance['claim']==b['consumed001_claim']and result['state_invariants']==b['consumed001_STATE']and acceptance['terminal']==b['consumed001_terminal']and set(result['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in result['bookends'].values())and acceptance['actual_process_gone']is acceptance['all_bookends_pass']is True and set(acceptance['closed_global_flags'])=={'training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave'}and all(v is False for v in acceptance['closed_global_flags'].values())and acceptance['counts']is None and state['status']=='FAILED_CONSUMED'and state['state_available']is False and all(state[k]is None for k in('counts','model_constructions','optimizer_constructions','full_final_state_proof'))and state['model_optimizer_modes_RNG_reloaded_as_cleanup']is False and terminal['remaining_invocations']==claim['remaining_invocations']==0 and terminal['relaunch_allowed']is claim['relaunch_allowed']is False,'M5_FULL_TAIL_CONSUMED001_UNAVAILABLE_STATE')
    need(review['status']=='FAILED_CONSUMED_ORIGINAL_PRESERVED_RUNTIME_FIX_SOURCE_ONLY'and all(review[k]==b[role]for k,role in(('plan','consumed001_plan'),('result','consumed001_result'),('terminal','consumed001_terminal'),('claim','consumed001_claim'),('state','consumed001_STATE'),('original_acceptance','consumed001_acceptance'),('original_FINAL_backup','consumed001_final_backup'),('minimal_runtime_fix_source_qualification','runtime_fix_source_qualification')))and review['actual_process_gone']is review['all6_bookends_true']is True and review['native_B22_qualified']is review['checkpoint_produced']is review['relaunch_001_allowed']is review['fresh_INITIAL_needed_for_this_fix']is False,'M5_FULL_TAIL_CONSUMED001_FAILURE_REVIEW')
    core.future_cpu_parent_stopped(claim['process_identity']);root=Path(previous['output_root']);need(root==Path(b['consumed001_result']['path']).parent and not root.is_symlink()and sorted(p.name for p in root.iterdir())==['CLAIM.json','RESULT.json','STATE_INVARIANTS.json','TERMINAL.json']and all(p.is_file()and not p.is_symlink()for p in root.iterdir()),'M5_FULL_TAIL_CONSUMED001_FOUR_JSON_ONLY')
    backup=cold.require_backup(b['consumed001_final_backup'],[b[k]for k in('consumed001_plan','consumed001_result','consumed001_terminal','consumed001_claim','consumed001_STATE')],previous['source_owners']);need(backup['members_verified']==394 and backup['candidate_checkpoint_produced']is backup['legacy_checkpoint_initializer_used']is False and backup['run_id']==previous['run_id'],'M5_FULL_TAIL_CONSUMED001_FINAL394')
    fix=read(b['runtime_fix_source_qualification']);need(design['source']['runtime_fix_source_qualification']==b['runtime_fix_source_qualification']and fix['status']=='PASS_SOURCE_ONLY'and fix['source_design']==backend.DESIGN and fix['failed_consumed_plan']==b['consumed001_plan']and fix['original_FINAL_backup']==b['consumed001_final_backup']and fix['original_failure_acceptance']==b['consumed001_acceptance']and fix['tests']['pytest_exit_code']==0 and fix['tests']['passed']==fix['tests']['total']==29 and fix['source_bytes_unchanged_during_test']is True and fix['ONLINE_model_input_loss_norm_prior_target_changes']is fix['fresh_INITIAL_required_for_this_fix']is False and all(type(v)is int and v==0 for v in fix['forbidden_attempt_counts'].values()),'M5_FULL_TAIL_QUALIFIED_RUNTIME_FIX')
    return {'runtime_fix':fix,'refs':{PREFIX+'consumed001_final_manifest':backup['manifest']}}


def final_metadata():
    from gx1.contracts.market_state_ta_integrated_model_v1 import native_future_state_model_contract
    design=read(DESIGN);closure=require_closed001(design);b=design['basis'];need(design['experiment_id']==NAME and design['stage']==STAGE and design['plan']['source_design']==backend.DESIGN==b['full_backend_source_design']and design['plan']['schema_version']==backend.SCHEMA and design['plan']['lane']=='technical_tail','M5_FULL_TAIL_DESIGN_IDENTITY')
    source=read(b['full_backend_source_acceptance']);qualification=read(b['full_backend_source_qualification']);need(source['status']=='PASS_SOURCE_ONLY_NOT_MAIN_READY'and source['source_design']==backend.DESIGN and source['qualification']==b['full_backend_source_qualification']and qualification['pytest_exit_code']==0 and source['test_count']==114 and all(v==0 for v in source['forbidden_attempt_counts'].values()),'M5_FULL_TAIL_QUALIFIED_BACKEND')
    parent=read(b['own_full_INITIAL_plan']);result=read(b['own_full_INITIAL_result']);terminal=read(b['own_full_INITIAL_terminal']);acceptance=read(b['own_full_INITIAL_acceptance']);initial=read(b['own_full_INITIAL_receipt']);saved=read(b['own_full_INITIAL_STATE']);score=read(b['own_full_INITIAL_whole_score']);policy=read(ref(o.POLICY));closed=policy[parent['stage']]
    need(closed['status']=='CLOSED_CONSUMED_COMPLETE'and closed['remaining_invocations']==0 and closed['plan']==b['own_full_INITIAL_plan']and closed['result']==b['own_full_INITIAL_result']and closed['terminal']==b['own_full_INITIAL_terminal']and result['status']=='COMPLETE_V3_M5_SIDE_MEAN_INITIAL'and result['error']is None and terminal['status']==acceptance['status']=='COMPLETE'and terminal['exit_code']==0 and result['plan']==terminal['plan']==acceptance['plan']==b['own_full_INITIAL_plan']and terminal['result']==acceptance['result']==b['own_full_INITIAL_result']and all(result['bookends'].values())and acceptance['all_bookends_pass']is acceptance['actual_process_gone']is True,'M5_FULL_TAIL_AUTHENTIC_FULL_INITIAL')
    report=result['report'];need(report['initial_checkpoint']==b['own_full_INITIAL_receipt']and report['initial_reference']==initial and report['initial']==b['own_full_INITIAL_whole_score']and report['state_invariants']==b['own_full_INITIAL_STATE']and saved['status']=='PASS'and saved['before']==saved['after']and all(saved['checks'].values())and initial['plan']==b['own_full_INITIAL_plan']and initial['initial_only']is True and initial['optimizer_updates']==0 and initial['training_objective']=='M5_side_mean'and score['rows']==354550 and score['truth_sha256']==parent['physical_metadata']['truth_sha256'],'M5_FULL_TAIL_INITIAL_STATE_AND_WHOLE_SCORE')
    physical=copy.deepcopy(parent['physical_metadata']);binding=read(physical['input_binding_ref']);normalization=read(physical['normalization']);prior=read(physical['prior']);need(binding==physical['input_binding']and binding['input_normalization_sha256']==normalization['contract_sha256']and binding['feature_provider_contract_sha256']==normalization['feature_provider_contract_sha256'],'M5_FULL_TAIL_CURRENT_INPUT_NORMALIZATION')
    contract=native_future_state_model_contract(binding,architecture=physical['architecture'],train_prior=prior,target_contract=physical['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean');identity={'input_binding_ref':physical['input_binding_ref'],'normalization_ref':physical['normalization'],'model_contract_sha256':contract['contract_sha256'],'target_contract_sha256':physical['target_contract']['contract_sha256'],'actual_metadata_contract_recomputed':True,'payloads_decoded':0}
    need(contract==parent['model_contract']==design['model_contract']and identity==parent['physical_input_identity']==initial['physical_input_identity']==design['physical_input_identity']and initial['model_contract_sha256']==contract['contract_sha256']and design['recipe']==parent['training_recipe'],'M5_FULL_TAIL_FRESH_PHYSICAL_METADATA')
    clock=read(b['full_clock_seal']);clock_plan=read(clock['qualified_clock_plan']);canonical=clock_plan['schedule'];schedule=tail_schedule(canonical);need(clock['rows']==354550 and len(clock['batches'])==3694 and clock['batches'][0]['rows']==96 and clock['batches'][-1]['rows']==22 and all(row['batch']==i and row['issue_ns_sha256']==canonical['batch_issue_ns_sha256'][i]and row['qualified_source_rows_sha256_reused']==canonical['batch_source_rows_sha256'][i]for i,row in enumerate(clock['batches'])),'M5_FULL_TAIL_AUTHENTIC_CLOCK')
    refs=merge_inputs({PREFIX+'design':DESIGN},{PREFIX+k:v for k,v in b.items()});refs=merge_inputs(refs,closure['refs']);refs=merge_inputs(refs,{PREFIX+'full_clock_plan':clock['qualified_clock_plan'],PREFIX+'initial_claim':result['claim'],PREFIX+'initial_final_backup':closed['final_backup']});cold.require_backup(closed['final_backup'],[b[k]for k in('own_full_INITIAL_plan','own_full_INITIAL_result','own_full_INITIAL_terminal','own_full_INITIAL_receipt','own_full_INITIAL_whole_score','own_full_INITIAL_STATE')]+[initial['checkpoint'],result['claim'],report['whole_TRAIN_logits']],parent['source_owners'])
    accepted=read(design['source']['accepted_parent_plan']);owners=copy.deepcopy(accepted['source_owners']);owners.update(source['source_owners']);need(owners==design['source']['original_122_source_owners']and len(owners)==122,'M5_FULL_TAIL_ORIGINAL_122_INVENTORY');overrides=design['source']['qualified_runtime_metadata_overrides'];need(set(overrides)=={backend.SELF,backend.TEST}and closure['runtime_fix']['source_owners']=={n:v['after_sha256']for n,v in overrides.items()}and all(owners[n]==v['before_sha256']for n,v in overrides.items()),'M5_FULL_TAIL_EXACT_TWO_RUNTIME_DELTAS')
    for name,proof in overrides.items():need(hashlib.sha256(subprocess.check_output(['git','show',design['source']['runtime_fix_commit']+':'+name],cwd=REPO)).hexdigest()==proof['after_sha256'],'M5_FULL_TAIL_FROZEN_RUNTIME_FIX_COMMIT');owners[name]=proof['after_sha256']
    need(owners==design['source']['accepted_122_source_owners'],'M5_FULL_TAIL_ACCEPTED_122_INVENTORY')
    return {'parent':parent,'initial_receipt':initial,'initial_state':saved,'initial_score':score,'physical_metadata':physical,'model_contract':contract,'physical_input_identity':identity,'canonical_schedule':canonical,'schedule':schedule,'source_owners':owners,'source_acceptance':source,'refs':refs}


metadata=final_metadata


def build_plan(runtime,source_commit=None):
    value=final_metadata();design=read(DESIGN);head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();need(source_commit in(None,head)and runtime['source_commit']==head,'M5_FULL_TAIL_FROZEN_HEAD_RUNTIME');core.future_cuda_require_runtime(runtime);train.runtime_compatible({k:value['parent']['physical_metadata']['runtime'][k]for k in('gpu','library_versions')},runtime);owners={}
    for name,digest in value['source_owners'].items():
        current=ref(REPO/name)['sha256'];need(name in o.GUARDS or current==digest,'M5_FULL_TAIL_UNCHANGED_SOURCE:'+name);owners[name]=current
    owners.update({n:ref(REPO/n)['sha256']for n in(SELF,TEST,GUARD_TEST)});need(len(owners)==125,'M5_FULL_TAIL_SOURCE125');old={n:hashlib.sha256(subprocess.check_output(['git','show',ANCHOR+':'+n],cwd=REPO)).hexdigest()for n in o.GUARDS};bridge=guard.native_v3_m5_side_mean_full_tail_guard_source_bridge(old,producer_commit=ANCHOR);schedule=value['schedule'];physical=copy.deepcopy(value['physical_metadata']);physical['runtime']=copy.deepcopy(runtime);b=design['basis'];trajectory=train.seal({'schema_version':'gx1_v3_m5_side_mean_full_tail_trajectory_v1','source_design':backend.DESIGN,'initial_plan':b['own_full_INITIAL_plan'],'initial_receipt':b['own_full_INITIAL_receipt'],'schedule':schedule,'recipe':design['recipe'],'model_contract':value['model_contract'],'physical_input_identity':value['physical_input_identity'],'lane':'technical_tail','source_owners':owners,'runtime_compatibility':{k:copy.deepcopy(runtime[k])for k in('gpu','library_versions')}});inputs=merge_inputs(value['parent']['inputs'],value['refs']);roles=sorted(k for k,v in inputs.items()if Path(v['path']).suffix not in('.npz','.npy','.pt','.pth','.parquet','.safetensors','.pkl','.pickle','.joblib'))
    return {'schema_version':backend.SCHEMA,'run_id':NAME,'stage':STAGE,'lane':'technical_tail','source_commit':head,'source_owners':owners,'source_reference_plan':design['source']['accepted_parent_plan'],'guard_source_bridge':bridge,'source_design':backend.DESIGN,'design':DESIGN,'backend_source_acceptance':b['full_backend_source_acceptance'],'backend_source_qualification':b['full_backend_source_qualification'],'output_root':str(ROOT),'metadata':{'runtime':copy.deepcopy(runtime),'trajectory':trajectory,'target_contract':physical['target_contract']},'physical_metadata':physical,'initial_plan':b['own_full_INITIAL_plan'],'initial_receipt':b['own_full_INITIAL_receipt'],'initial_reference':value['initial_receipt'],'initial_score':b['own_full_INITIAL_whole_score'],'whole_review_spec':value['parent']['inputs']['whole_review_spec'],'training_objective':'M5_side_mean','model_contract':value['model_contract'],'physical_input_identity':value['physical_input_identity'],'backbone_gradient_policy':None,'recipe':copy.deepcopy(design['recipe']),'schedule':schedule,'limits':operation_limits(),'inputs':inputs,'metadata_input_roles':roles,'payload_stat':{k:{'size':Path(v['path']).stat().st_size,'mtime_ns':Path(v['path']).stat().st_mtime_ns}for k,v in inputs.items()if k not in roles},'execution':copy.deepcopy(design['execution']),'execution_profile':PROFILE,'scope':copy.deepcopy(design['scope']),'starting_cursor':0,'ending_cursor':2,'selected_full_batch_indices':[0,3693],'checkpoint_cursors':[2],'checkpoint_names':['POST_TAIL002.pt'],'observer_enabled':True,'technical_weights_never_MAIN_initializer':True}


def payload_allowlist(plan,root):return {str(Path(plan['inputs'][k]['path']).resolve())for k in('feature_archive','target_arrays')}|{str((root/'POST_TAIL002.pt').resolve())}


def hash_allowlist(plan,root):return payload_allowlist(plan,root)|{str(Path(v['path']).resolve())for v in plan['inputs'].values()}


def inspect(sha,admitted=False):
    bound=guard._native_v3_m5_side_mean_full_tail_bound_plan(sha);binding=bound['plan'];plan=read(binding);need(plan==build_plan(plan['metadata']['runtime'],plan['source_commit']),'M5_FULL_TAIL_EXACT_PLAN');o.recovery_check_inputs(plan);pref=ref(o.POLICY);policy=read(pref);validate_flags(policy,admitted);require_gate(policy[STAGE],binding,admitted);need(not ROOT.exists()and not ROOT.is_symlink(),'M5_FULL_TAIL_FRESH_ROOT');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    if admitted:snapshot(binding,pref)
    return plan,binding,pref,live


def bookends(plan,binding,pref,boots):
    observed=recovery.observe_boots();checks={'plan':lambda:ref(PLAN)==binding,'sources':lambda:all(ref(REPO/n)['sha256']==v for n,v in plan['source_owners'].items()),'inputs':lambda:all(ref(v['path'])==v for v in plan['inputs'].values())and snapshot(binding,pref)['sha256']==pref['sha256'],'policy':lambda:ref(o.POLICY)==pref,'boots':lambda:recovery.boot_matches(boots,observed),'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit']};book={};errors={}
    for name,check in checks.items():
        try:book[name]=bool(check())
        except BaseException as exc:book[name]=False;errors[name]={'type':type(exc).__name__,'message':str(exc)[:2400]}
    return book,{'claimed_boots':boots,'boot_observation':observed,'check_errors':errors}


def ensure_failure_state(root,error):
    path=root/'STATE_INVARIANTS.json'
    if path.is_file():return ref(path)
    return o.development_publish(root,path.name,{'status':'FAILED_CONSUMED','state_available':False,'counts':None,'model_constructions':None,'optimizer_constructions':None,'full_final_state_proof':None,'reason':'Backend STATE unavailable: failure before its guarded completion or during publication; actual partial state is UNKNOWN.','original_error':error,'model_optimizer_modes_RNG_reloaded_as_cleanup':False})


def durable_refs(root):return {key:ref(root/name)for key,name in(('checkpoint_receipt','POST_TAIL002.json'),('checkpoint_state_proof','POST_TAIL002_STATE_PROOF.json'),('observations','OBSERVATIONS.json'),('state_invariants','STATE_INVARIANTS.json'))if(root/name).is_file()}


def install_payload_checks(plan,root):
    import torch
    allowed=payload_allowlist(plan,root);cp_allowed={str((root/'POST_TAIL002.pt').resolve())};npz_allowed={p for p in allowed if Path(p).suffix=='.npz'};old_load=torch.load;old_np_load=o.np.load;torch.load=lambda file,*a,**kw:cold.checked_checkpoint_load(old_load,cp_allowed,file,*a,**kw);o.np.load=lambda file,*a,**kw:lifecycle.engine.checked_numpy_load(old_np_load,npz_allowed,file,*a,**kw);hash_allowed=hash_allowlist(plan,root);sys.addaudithook(lambda e,a:o.development_io_audit(hash_allowed,e,a))


def run(sha):
    execution=guard.require_native_v3_m5_side_mean_full_tail_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,True);live=json.loads(json.dumps(live,allow_nan=False));root=ROOT;root.mkdir(exist_ok=False);boots={k:live[k]for k in('physical_windows_boot_id','wsl_boot_id')};started=time.monotonic();claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':NAME,'policy_at_claim':pref,'admitted_policy_snapshot':snapshot(binding,pref),'execution':execution,'boots':boots,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False});report=None;error=None
    def stop(*_):raise TimeoutError('M5_FULL_TAIL_INTERNAL_WALL_OR_SIGNAL')
    handlers={sig:signal.getsignal(sig)for sig in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for sig in handlers:signal.signal(sig,stop)
    signal.setitimer(signal.ITIMER_REAL,plan['execution']['internal_seconds'])
    try:
        install_payload_checks(plan,root);o.recovery_check_inputs(plan,physical=True);report=o.physical_all_tf(plan,binding,pref,live,m5_side_mean_scope='technical_tail');need(core.common.firewall_state()['denied_attempts']==0,'M5_FULL_TAIL_ZERO_FIREWALL_DENIALS')
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        state_publication_error=None
        if error is not None:
            try:ensure_failure_state(root,error)
            except BaseException as exc:state_publication_error={'type':type(exc).__name__,'message':str(exc)[:2400]}
        book,evidence=bookends(plan,binding,pref,boots);error=error or(None if all(book.values())else'M5_FULL_TAIL_BOOKEND_FAILED');rr=o.development_publish(root,'RESULT.json',{'status':STATUS_COMPLETE if error is None else'FAILED_CONSUMED','plan':binding,'run_id':NAME,'claim':claim,'report':report,'error':error,'bookends':book,'bookend_evidence':evidence,'state_publication_error':state_publication_error,'elapsed_seconds':time.monotonic()-started,'test_data_used':False,'technical_weights_never_MAIN_initializer':True,'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN',**durable_refs(root)});tr=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':rr,'remaining_invocations':0,'relaunch_allowed':False})
        for sig,handler in handlers.items():signal.signal(sig,handler)
    if error:raise RuntimeError(error)
    return {'result':rr,'terminal':tr}


def main():
    parser=argparse.ArgumentParser();parser.add_argument(FLAG,required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args();sha=args.v3_m5_side_mean_full_tail_plan_sha256;need(sys.argv[1:]==[FLAG,sha]+(['--preflight']if args.preflight else[]),'M5_FULL_TAIL_EXACT_CLI')
    if args.preflight:
        guard.require_native_v3_m5_side_mean_full_tail_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,False);import torch;need(not torch.cuda.is_initialized(),'M5_FULL_TAIL_PREFLIGHT_NO_CUDA');print(json.dumps({'status':STATUS_PREFLIGHT,'plan':binding,'policy':pref,'physical_input_identity':plan['physical_input_identity'],'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':ROOT.exists()}))
    else:print(json.dumps(run(sha),sort_keys=True))

if __name__=='__main__':main()
