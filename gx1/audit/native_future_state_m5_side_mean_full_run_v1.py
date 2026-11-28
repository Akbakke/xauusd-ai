"""Exact full-TRAIN lifecycle; metadata preparation grants no MAIN authority."""
from pathlib import Path
import argparse,copy,hashlib,json,signal,subprocess,sys,time
REPO=Path(__file__).resolve().parents[2]
if str(REPO)not in sys.path:sys.path.insert(0,str(REPO))
from gx1.audit import native_future_state_m5_side_mean_full_tail_v1 as tail
backend=tail.backend;o=tail.o;core=tail.core;train=tail.train;cold=tail.cold;guard=tail.guard;recovery=tail.recovery;need=tail.need;read=o.read;ref=o.ref;E=o.E
NAME='NATIVE_V3_M5_SIDE_MEAN_FULL_TRAIN_20261128_001';STAGE=NAME.lower();PLAN=REPO/'configs/research'/(NAME+'.json');ROOT=Path('/home/andre2/GX1_RUNS')/NAME
SNAP=E/(NAME+'_ADMITTED_POLICY.json');SNAPSHOT=SNAP
DESIGN={'path':str(E/'V3_M5_SIDE_MEAN_FULL_TRAIN_EXECUTION_DESIGN_20261128_001.json'),'sha256':'cbb1636470dc64e37675c7b0f82b431c0f2e211c0dc7eb745856c53ceb9eba9a'}
SOURCE_QUALIFICATION_PATH=E/'V3_M5_SIDE_MEAN_FULL_RUN_SOURCE_QUALIFICATION_20261128_001.json'
ANCHOR='dea7fcf0726fafb247447b4a807dc8fa6c14d0f7';SELF='gx1/audit/native_future_state_m5_side_mean_full_run_v1.py';TEST='tests/test_native_m5_side_mean_full_run_v1.py';GUARD_TEST='tests/test_native_m5_side_mean_full_run_guard_v1.py'
FLAG='--v3-m5-side-mean-full-train-plan-sha256';PROFILE='gx1_v3_m5_side_mean_full_train_trainer20g_v1';STATUS_PREFLIGHT='PREFLIGHT_V3_M5_SIDE_MEAN_FULL_TRAIN_METADATA_ONLY';STATUS_COMPLETE='COMPLETE_V3_M5_SIDE_MEAN_FULL_TRAIN';PREFIX='m5_side_mean_full_train_';merge_inputs=tail.merge_inputs
FORBIDDEN_KEYS={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'}
PAYLOAD_SUFFIXES={'.npz','.npy','.pt','.pth','.parquet','.safetensors','.pkl','.pickle','.joblib'}
CHECKPOINT_CURSORS=[0,*range(256,3694,256),3694,3694]
CHECKPOINT_NAMES=['INITIAL.pt',*['UPDATE%06d.pt'%i for i in range(256,3694,256)],'PRE_EVAL3694.pt','FINAL3694.pt']


def require_ref(value,code):
    need(type(value)is dict and set(value)=={'path','sha256'}and type(value['path'])is str and Path(value['path']).is_absolute()and Path(value['path']).suffix=='.json'and type(value['sha256'])is str and len(value['sha256'])==64 and all(c in'0123456789abcdef'for c in value['sha256']),code);return value


def gate(binding,admitted=False,*,known_by_use_data_clearance=None,source_qualification=None):
    need(type(admitted)is bool,'M5_FULL_RUN_TYPED_ADMISSION');require_ref(known_by_use_data_clearance,'M5_FULL_RUN_DATA_CLEARANCE_REQUIRED');require_ref(source_qualification,'M5_FULL_RUN_SOURCE_QUALIFICATION_REQUIRED')
    return {'status':'ADMITTED_EXACT_V3_M5_SIDE_MEAN_FULL_TRAIN'if admitted else'PREPARED_CLOSED_NOT_ADMITTED','plan':binding,'lane':'main','source_design':backend.DESIGN,'design':DESIGN,'execution_authorized':admitted,'training_authorized':admitted,'optimizer_authorized':admitted,'main_fit_authorized':admitted,'remaining_invocations':int(admitted),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False,'known_by_use_data_clearance':known_by_use_data_clearance,'source_qualification':source_qualification}


def require_gate(value,binding,admitted=False,**refs):
    expected=gate(binding,admitted,**refs);need(type(value)is dict and type(value.get('remaining_invocations'))is int and all(type(value.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(value.get(k)==v for k,v in expected.items()),'M5_FULL_RUN_TYPED_GATE');return value


def validate_flags(policy,admitted=False):
    train.validate_training_flags(policy,main=True,admitted=admitted);need(policy.get('exit_training_and_evaluation_this_wave')is False,'M5_FULL_RUN_EXIT_CLOSED')


def snapshot(binding,pref):
    sr=ref(SNAP);policy=read(sr);plan=read(binding);need(pref=={'path':str(o.POLICY),'sha256':sr['sha256']},'M5_FULL_RUN_EXACT_SNAPSHOT');validate_flags(policy,True);require_gate(policy[STAGE],binding,True,known_by_use_data_clearance=plan['known_by_use_data_clearance'],source_qualification=plan['main_source_qualification']);return sr


def operation_limits():
    value=backend.operation_limits('main');need(value==read(DESIGN)['limits'],'M5_FULL_RUN_EXACT_BACKEND_LIMITS');return value


def require_data_clearance(binding,physical_input_identity,source_snapshot):
    require_ref(binding,'M5_FULL_RUN_DATA_CLEARANCE_REQUIRED');proof=read(binding)
    need(proof.get('status')=='PASS'and proof.get('known_by_use_qualified')is True and proof.get('data_scope_waiver_granted')is False and proof.get('physical_input_identity')==physical_input_identity and proof.get('source_snapshot')==source_snapshot,'M5_FULL_RUN_DATA_CLEARANCE_NOT_WAIVER');return proof


def source_qualification(design):
    need(design['source']['source_qualification_path']==str(SOURCE_QUALIFICATION_PATH),'M5_FULL_RUN_FIXED_SOURCE_QUALIFICATION');binding=ref(SOURCE_QUALIFICATION_PATH);q=read(binding);source=design['source'];original=source['original_125_source_owners'];owners=q.get('source_owners',{});new=set(source['new_paths']);overrides={n:{'before_sha256':v,'after_sha256':owners[n]}for n,v in original.items()if n in owners and owners[n]!=v};tests=q.get('focused_tests',{});traps=q.get('forbidden_attempt_counts',{})
    need(q.get('status')=='PASS_SOURCE_ONLY_NOT_MAIN_READY'and q.get('design')==DESIGN and q.get('source_design')==backend.DESIGN and q.get('original_125_source_owners')==original==source['accepted_parent_source_owners']and len(original)==125 and len(owners)==129 and set(owners)==set(original)|new and len(new)==4 and set(overrides)<=set(source['permitted_old_changes'])and q.get('qualified_source_overrides')==overrides and tests.get('exit_code')==0 and type(tests.get('passed'))is int and tests['passed']>0 and type(tests.get('failed'))is int and tests['failed']==0 and set(traps)==FORBIDDEN_KEYS and all(type(v)is int and v==0 for v in traps.values())and q.get('all6_flags_false')is True and q.get('no_new_plan_or_NATIVE_admission')is True,'M5_FULL_RUN_QUALIFIED_CURRENT129_SOURCES')
    need(all(ref(REPO/n)['sha256']==v for n,v in owners.items()),'M5_FULL_RUN_CURRENT_SOURCE_HASHES');return binding,q


def require_completed_tail(design):
    b=design['basis'];p=read(b['completed_tail002_plan']);r=read(b['completed_tail002_result']);t=read(b['completed_tail002_terminal']);c=read(b['completed_tail002_claim']);a=read(b['completed_tail002_acceptance']);s=read(b['completed_tail002_STATE']);v=read(b['completed_tail002_actual_review']);receipt=read(b['completed_tail002_checkpoint_receipt']);policy=read(ref(o.POLICY));closed=policy[p['stage']]
    need(p['run_id']==tail.NAME and p['lane']=='technical_tail'and r['status']==tail.STATUS_COMPLETE and r['error']is None and t['status']=='COMPLETE'and t['exit_code']==0 and r['plan']==t['plan']==c['plan']==a['plan']==b['completed_tail002_plan']and t['result']==a['result']==b['completed_tail002_result']and r['claim']==t['claim']==a['claim']==b['completed_tail002_claim']and a['terminal']==b['completed_tail002_terminal']and set(r['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in r['bookends'].values())and a['actual_process_gone']is a['all_bookends_pass']is True and s['status']=='PASS'and all(s['checks'].values())and receipt['checkpoint']==b['completed_tail002_checkpoint'],'M5_FULL_RUN_COMPLETE_TAIL002')
    need(v['status']=='PASS_B22_RUNTIME_PROOF'and v['plan']==b['completed_tail002_plan']and v['result']==b['completed_tail002_result']and v['terminal']==b['completed_tail002_terminal']and v['state']==b['completed_tail002_STATE']and v['checkpoint_receipt']==b['completed_tail002_checkpoint_receipt']and v['full354550_epoch_trained']is False and v['technical_weights_never_MAIN_initializer']is True,'M5_FULL_RUN_TAIL_RUNTIME_PROOF_ONLY')
    need(closed['status']=='CLOSED_CONSUMED_COMPLETE'and type(closed['remaining_invocations'])is int and closed['remaining_invocations']==0 and all(closed.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(closed.get(k)==b['completed_tail002_'+role]for k,role in(('plan','plan'),('result','result'),('terminal','terminal'),('acceptance','acceptance'),('actual_review','actual_review'),('final_backup','final_backup'))),'M5_FULL_RUN_TAIL002_GATE_CLOSED');core.future_cpu_parent_stopped(c['process_identity'])
    backup=cold.require_backup(b['completed_tail002_final_backup'],[v for k,v in b.items()if k.startswith('completed_tail002_')and k!='completed_tail002_final_backup'],p['source_owners']);need(backup['run_id']==p['run_id']and backup['candidate_checkpoint_produced']is True and backup['legacy_checkpoint_initializer_used']is False,'M5_FULL_RUN_TAIL002_FINAL_BACKUP');return backup


def final_metadata(known_by_use_data_clearance=None):
    require_ref(known_by_use_data_clearance,'M5_FULL_RUN_DATA_CLEARANCE_REQUIRED');design=read(DESIGN)
    need(design['schema_version']=='gx1_m5_full_train_execution_design_v1'and design['status']=='SOURCE_PREPARATION_ONLY_NO_LAUNCH_PLAN'and design['experiment_id']==NAME and design['stage']==STAGE and design['plan']['lane']=='main'and design['plan']['source_design']==backend.DESIGN and design['source']['anchor_commit']==ANCHOR,'M5_FULL_RUN_DESIGN_IDENTITY')
    value=tail.final_metadata();need(value['model_contract']==design['model_contract']and value['physical_input_identity']==design['physical_input_identity']and design['recipe']==value['parent']['training_recipe'],'M5_FULL_RUN_UNCHANGED_FULL_INITIAL');require_data_clearance(known_by_use_data_clearance,value['physical_input_identity'],value['physical_metadata']['source_snapshot']);require_completed_tail(design);qref,q=source_qualification(design);canonical=value['canonical_schedule']
    need(canonical['rows']==354550 and canonical['logical_batches']==canonical['batches_per_pass']==3694 and canonical['batch_rows']==96 and canonical['passes']==1 and canonical['optimizer_updates']==3694 and canonical['drop_last']is canonical['shuffle']is False and train.seal({k:v for k,v in canonical.items()if k!='contract_sha256'})==canonical,'M5_FULL_RUN_ALL_ROWS_FULL_CLOCK')
    value.update(schedule=canonical,source_owners=q['source_owners'],main_source_qualification=qref,known_by_use_data_clearance=known_by_use_data_clearance,refs=merge_inputs({PREFIX+'design':DESIGN,PREFIX+'source_qualification':qref,PREFIX+'known_by_use_data_clearance':known_by_use_data_clearance},{PREFIX+k:v for k,v in design['basis'].items()if Path(v['path']).suffix not in PAYLOAD_SUFFIXES}));return value


def build_plan(runtime,source_commit=None,*,known_by_use_data_clearance=None):
    value=final_metadata(known_by_use_data_clearance);design=read(DESIGN);head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();need(source_commit in(None,head)and runtime['source_commit']==head,'M5_FULL_RUN_FROZEN_HEAD_RUNTIME');core.future_cuda_require_runtime(runtime);train.runtime_compatible({k:value['parent']['physical_metadata']['runtime'][k]for k in('gpu','library_versions')},runtime);owners=value['source_owners'];need(all(ref(REPO/n)['sha256']==v for n,v in owners.items()),'M5_FULL_RUN_CURRENT_SOURCE_HASHES');old={n:hashlib.sha256(subprocess.check_output(['git','show',ANCHOR+':'+n],cwd=REPO)).hexdigest()for n in o.GUARDS};bridge=guard.native_v3_m5_side_mean_full_train_guard_source_bridge(old,producer_commit=ANCHOR);physical=copy.deepcopy(value['physical_metadata']);physical['runtime']=copy.deepcopy(runtime);b=design['basis'];schedule=value['schedule']
    trajectory=train.seal({'schema_version':'gx1_v3_m5_side_mean_full_train_trajectory_v1','source_design':backend.DESIGN,'initial_plan':b['own_full_INITIAL_plan'],'initial_receipt':b['own_full_INITIAL_receipt'],'schedule':schedule,'recipe':design['recipe'],'model_contract':value['model_contract'],'physical_input_identity':value['physical_input_identity'],'lane':'main','source_owners':owners,'runtime_compatibility':{k:copy.deepcopy(runtime[k])for k in('gpu','library_versions')}});inputs=merge_inputs(value['parent']['inputs'],value['refs']);roles=sorted(k for k,v in inputs.items()if Path(v['path']).suffix not in PAYLOAD_SUFFIXES)
    return {'schema_version':backend.SCHEMA,'run_id':NAME,'stage':STAGE,'lane':'main','source_commit':head,'source_owners':owners,'guard_source_bridge':bridge,'source_design':backend.DESIGN,'design':DESIGN,'main_source_qualification':value['main_source_qualification'],'known_by_use_data_clearance':value['known_by_use_data_clearance'],'output_root':str(ROOT),'metadata':{'runtime':copy.deepcopy(runtime),'trajectory':trajectory,'target_contract':physical['target_contract']},'physical_metadata':physical,'initial_plan':b['own_full_INITIAL_plan'],'initial_receipt':b['own_full_INITIAL_receipt'],'initial_reference':value['initial_receipt'],'initial_score':b['own_full_INITIAL_whole_score'],'whole_review_spec':value['parent']['inputs']['whole_review_spec'],'training_objective':'M5_side_mean','model_contract':value['model_contract'],'physical_input_identity':value['physical_input_identity'],'backbone_gradient_policy':None,'recipe':copy.deepcopy(design['recipe']),'schedule':schedule,'limits':operation_limits(),'inputs':inputs,'metadata_input_roles':roles,'payload_stat':{k:{'size':Path(v['path']).stat().st_size,'mtime_ns':Path(v['path']).stat().st_mtime_ns}for k,v in inputs.items()if k not in roles},'execution':copy.deepcopy(design['execution']),'execution_profile':PROFILE,'scope':copy.deepcopy(design['scope']),'starting_cursor':0,'ending_cursor':3694,'checkpoint_cursors':list(CHECKPOINT_CURSORS),'checkpoint_names':list(CHECKPOINT_NAMES),'observer_enabled':True,'factory_start_never_tail_initializer':True}


def payload_allowlist(plan,root):return {str(Path(plan['inputs'][k]['path']).resolve())for k in('feature_archive','target_arrays')}|{str((root/n).resolve())for n in CHECKPOINT_NAMES}|{str((root/'FINAL3694_LOGITS.npz').resolve())}


def hash_allowlist(plan,root):return payload_allowlist(plan,root)|{str(Path(v['path']).resolve())for v in plan['inputs'].values()}


def inspect(sha,admitted=False):
    bound=guard._native_v3_m5_side_mean_full_train_bound_plan(sha);binding=bound['plan'];plan=read(binding);need(plan==build_plan(plan['metadata']['runtime'],plan['source_commit'],known_by_use_data_clearance=plan['known_by_use_data_clearance']),'M5_FULL_RUN_EXACT_PLAN');o.recovery_check_inputs(plan);pref=ref(o.POLICY);policy=read(pref);validate_flags(policy,admitted);require_gate(policy[STAGE],binding,admitted,known_by_use_data_clearance=plan['known_by_use_data_clearance'],source_qualification=plan['main_source_qualification']);need(not ROOT.exists()and not ROOT.is_symlink(),'M5_FULL_RUN_FRESH_ROOT');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    if admitted:snapshot(binding,pref)
    return plan,binding,pref,live


def bookends(plan,binding,pref,boots):
    observed=recovery.observe_boots();checks={'plan':lambda:ref(PLAN)==binding,'sources':lambda:all(ref(REPO/n)['sha256']==v for n,v in plan['source_owners'].items()),'inputs':lambda:all(ref(v['path'])==v for v in plan['inputs'].values())and snapshot(binding,pref)['sha256']==pref['sha256'],'policy':lambda:ref(o.POLICY)==pref,'boots':lambda:recovery.boot_matches(boots,observed),'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit']};book={};errors={}
    for name,check in checks.items():
        try:book[name]=bool(check())
        except BaseException as exc:book[name]=False;errors[name]={'type':type(exc).__name__,'message':str(exc)[:2400]}
    return book,{'claimed_boots':boots,'boot_observation':observed,'check_errors':errors}


ensure_failure_state=tail.ensure_failure_state


def durable_refs(root):return {key:ref(root/name)for key,name in(('checkpoint_receipt','FINAL3694.json'),('checkpoint_state_proof','FINAL3694_STATE_PROOF.json'),('observations','OBSERVATIONS.json'),('state_invariants','STATE_INVARIANTS.json'))if(root/name).is_file()}


def install_payload_checks(plan,root):
    import torch
    allowed=payload_allowlist(plan,root);cp_allowed={str((root/n).resolve())for n in CHECKPOINT_NAMES};npz_allowed={p for p in allowed if Path(p).suffix=='.npz'};old_load=torch.load;old_np_load=o.np.load;torch.load=lambda file,*a,**kw:cold.checked_checkpoint_load(old_load,cp_allowed,file,*a,**kw);o.np.load=lambda file,*a,**kw:tail.lifecycle.engine.checked_numpy_load(old_np_load,npz_allowed,file,*a,**kw);hash_allowed=hash_allowlist(plan,root);sys.addaudithook(lambda e,a:o.development_io_audit(hash_allowed,e,a))


def run(sha):
    execution=guard.require_native_v3_m5_side_mean_full_train_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,True);live=json.loads(json.dumps(live,allow_nan=False));root=ROOT;root.mkdir(exist_ok=False);boots={k:live[k]for k in('physical_windows_boot_id','wsl_boot_id')};started=time.monotonic();claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':NAME,'policy_at_claim':pref,'admitted_policy_snapshot':snapshot(binding,pref),'execution':execution,'boots':boots,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False});report=None;error=None
    def stop(*_):raise TimeoutError('M5_FULL_RUN_INTERNAL_WALL_OR_SIGNAL')
    handlers={sig:signal.getsignal(sig)for sig in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for sig in handlers:signal.signal(sig,stop)
    signal.setitimer(signal.ITIMER_REAL,plan['execution']['internal_seconds'])
    try:
        install_payload_checks(plan,root);o.recovery_check_inputs(plan,physical=True);report=o.physical_all_tf(plan,binding,pref,live,m5_side_mean_scope='main');need(core.common.firewall_state()['denied_attempts']==0,'M5_FULL_RUN_ZERO_FIREWALL_DENIALS')
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);state_publication_error=None
        if error is not None:
            try:ensure_failure_state(root,error)
            except BaseException as exc:state_publication_error={'type':type(exc).__name__,'message':str(exc)[:2400]}
        book,evidence=bookends(plan,binding,pref,boots);error=error or(None if all(book.values())else'M5_FULL_RUN_BOOKEND_FAILED');rr=o.development_publish(root,'RESULT.json',{'status':STATUS_COMPLETE if error is None else'FAILED_CONSUMED','plan':binding,'run_id':NAME,'claim':claim,'report':report,'error':error,'bookends':book,'bookend_evidence':evidence,'state_publication_error':state_publication_error,'elapsed_seconds':time.monotonic()-started,'test_data_used':False,'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN',**durable_refs(root)});tr=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':rr,'remaining_invocations':0,'relaunch_allowed':False})
        for sig,handler in handlers.items():signal.signal(sig,handler)
    if error:raise RuntimeError(error)
    return {'result':rr,'terminal':tr}


def main():
    parser=argparse.ArgumentParser();parser.add_argument(FLAG,required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args();sha=args.v3_m5_side_mean_full_train_plan_sha256;need(sys.argv[1:]==[FLAG,sha]+(['--preflight']if args.preflight else[]),'M5_FULL_RUN_EXACT_CLI')
    if args.preflight:
        guard.require_native_v3_m5_side_mean_full_train_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,False);import torch;need(not torch.cuda.is_initialized(),'M5_FULL_RUN_PREFLIGHT_NO_CUDA');print(json.dumps({'status':STATUS_PREFLIGHT,'plan':binding,'policy':pref,'physical_input_identity':plan['physical_input_identity'],'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':ROOT.exists()}))
    else:print(json.dumps(run(sha),sort_keys=True))


if __name__=='__main__':main()
