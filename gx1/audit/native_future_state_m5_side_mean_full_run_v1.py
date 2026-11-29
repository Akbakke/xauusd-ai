"""One technical-only full-TRAIN lifecycle; next agent owns the admitted fit."""
from pathlib import Path
import argparse,copy,hashlib,json,signal,subprocess,sys,time
REPO=Path(__file__).resolve().parents[2]
if str(REPO)not in sys.path:sys.path.insert(0,str(REPO))
from gx1.audit import native_future_state_m5_side_mean_full_tail_v1 as tail
from gx1.audit import native_future_state_technical_only_initial_v1 as initial
backend=tail.backend;o=tail.o;core=tail.core;train=tail.train;cold=tail.cold;guard=tail.guard;recovery=tail.recovery;need=tail.need;read=o.read;ref=o.ref;E=o.E
NAME='NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_20261129_001';STAGE=NAME.lower();PLAN=REPO/'configs/research'/(NAME+'.json');ROOT=Path('/home/andre2/GX1_RUNS')/NAME;SNAP=E/(NAME+'_ADMITTED_POLICY.json');SNAPSHOT=SNAP
EXECUTION_DESIGN_PATH=E/'V3_M5_TECHNICAL_ONLY_FULL_TRAIN_EXECUTION_DESIGN_20261129_001.json';SOURCE_DESIGN_PATH=E/'V3_M5_TECHNICAL_ONLY_FULL_TRAIN_SOURCE_DESIGN_20261129_001.json';SOURCE_QUALIFICATION_PATH=E/'V3_M5_TECHNICAL_ONLY_FULL_RUN_SOURCE_QUALIFICATION_20261129_001.json'
PREPARATION_MANIFEST_PATH=initial.PREPARATION_MANIFEST_PATH
ANCHOR='030289879ae45f3ff9b2a5dee8c032117c5fdc38';SELF='gx1/audit/native_future_state_m5_side_mean_full_run_v1.py';TEST='tests/test_native_m5_side_mean_full_run_v1.py'
FLAG='--v3-m5-technical-only-full-train-plan-sha256';PROFILE='gx1_v3_m5_technical_only_full_train_trainer20g_v1';FEATURE_PROFILE='entry_only_native_xau_technical_mtf_v1';INPUT_SCOPE='native_XAU_technical_only';SCHEMA=backend.SCHEMA
STATUS_PREFLIGHT='PREFLIGHT_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_METADATA_ONLY';STATUS_COMPLETE='COMPLETE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN';PREFIX='technical_only_full_train_';merge_inputs=tail.merge_inputs
FORBIDDEN_KEYS={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'}
PAYLOAD_SUFFIXES={'.npz','.npy','.pt','.pth','.parquet','.safetensors','.pkl','.pickle','.joblib'}
CHECKPOINT_CURSORS=[0,*range(256,3694,256),3694,3694]
CHECKPOINT_NAMES=['INITIAL.pt',*['UPDATE%06d.pt'%i for i in range(256,3694,256)],'PRE_EVAL3694.pt','FINAL3694.pt']


def require_ref(value,code):
    need(type(value)is dict and set(value)=={'path','sha256'}and type(value['path'])is str and Path(value['path']).is_absolute()and '..'not in Path(value['path']).parts and type(value['sha256'])is str and len(value['sha256'])==64 and all(c in'0123456789abcdef'for c in value['sha256']),code);return value


def _design_ref(key,path):
    own=read(ref(o.POLICY)).get(STAGE,{});binding=require_ref(own.get(key),'TA_FULL_MISSING_'+key.upper());need(binding['path']==str(path),'TA_FULL_CANONICAL_'+key.upper());return binding


def execution_design():return _design_ref('design',EXECUTION_DESIGN_PATH)


def source_design():return _design_ref('source_design',SOURCE_DESIGN_PATH)


def gate(binding,admitted=False,*,scope_clearance=None,source_qualification=None):
    need(type(admitted)is bool,'TA_FULL_TYPED_ADMISSION');require_ref(scope_clearance,'TA_FULL_SCOPE_CLEARANCE_REQUIRED');require_ref(source_qualification,'TA_FULL_SOURCE_QUALIFICATION_REQUIRED')
    return {'status':'ADMITTED_EXACT_V3_M5_TECHNICAL_ONLY_FULL_TRAIN'if admitted else'PREPARED_CLOSED_NOT_ADMITTED','plan':binding,'lane':'main','input_scope':INPUT_SCOPE,'source_design':source_design(),'design':execution_design(),'execution_authorized':admitted,'training_authorized':admitted,'optimizer_authorized':admitted,'main_fit_authorized':admitted,'remaining_invocations':int(admitted),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False,'scope_clearance':scope_clearance,'source_qualification':source_qualification}


def require_gate(value,binding,admitted=False,**refs):
    expected=gate(binding,admitted,**refs);need(type(value)is dict and type(value.get('remaining_invocations'))is int and all(type(value.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(value.get(k)==v for k,v in expected.items()),'TA_FULL_TYPED_GATE');return value


def validate_flags(policy,admitted=False):
    train.validate_training_flags(policy,main=True,admitted=admitted);need(policy.get('exit_training_and_evaluation_this_wave')is False,'TA_FULL_EXIT_CLOSED')


def snapshot(binding,pref):
    sr=ref(SNAP);policy=read(sr);plan=read(binding);need(pref=={'path':str(o.POLICY),'sha256':sr['sha256']},'TA_FULL_EXACT_SNAPSHOT');validate_flags(policy,True);require_gate(policy[STAGE],binding,True,scope_clearance=plan['scope_clearance'],source_qualification=plan['main_source_qualification']);return sr


def operation_limits():return backend.operation_limits('main')


def require_scope_clearance(binding,physical):
    require_ref(binding,'TA_FULL_SCOPE_CLEARANCE_REQUIRED');proof=read(binding);profile=physical['input_binding']['execution_profile']
    need(profile['name']==FEATURE_PROFILE and proof.get('status')=='PASS_TECHNICAL_ONLY_SCOPE'and proof.get('execution_profile')==profile and proof.get('source_snapshot')==physical['source_snapshot']and proof.get('input_binding_sha256')==physical['input_binding']['contract_sha256']and proof.get('normalization_sha256')==physical['input_binding']['input_normalization_sha256']and proof.get('TRAIN_rows')==354550 and type(proof.get('external_macro_fields_consumed'))is int and proof['external_macro_fields_consumed']==0 and proof.get('GC_consumed')is False and proof.get('M1_consumed')is False and proof.get('own_XAU_D1_fields4_native_derived')is True and proof.get('previous_macro_known_by_use_status')=='UNKNOWN_PRESERVED_NOT_APPLICABLE_TO_EXCLUDED_FIELDS','TA_FULL_GENUINE_TECHNICAL_SCOPE');return proof


def source_qualification(design):
    source=design['source'];need(source['source_qualification_path']==str(SOURCE_QUALIFICATION_PATH),'TA_FULL_FIXED_QUALIFICATION');binding=ref(SOURCE_QUALIFICATION_PATH);q=read(binding);base=source['baseline_source_owners'];owners=q.get('source_owners',{});changes={n for n,h in base.items()if owners.get(n)!=h};tests=q.get('focused_tests',{});traps=q.get('forbidden_attempt_counts',{})
    need(q.get('status')=='PASS_SOURCE_ONLY'and q.get('design')==execution_design()and q.get('source_design')==source_design()and q.get('baseline_source_owners')==base and set(owners)==set(base)|set(source['new_paths'])and changes<=set(source['permitted_old_changes'])and tests.get('exit_code')==0 and type(tests.get('passed'))is int and tests['passed']>0 and type(tests.get('failed'))is int and tests['failed']==0 and set(traps)==FORBIDDEN_KEYS and all(type(v)is int and v==0 for v in traps.values())and q.get('all6_flags_false')is True and q.get('no_plan_ROOT_or_CLAIM_created')is True,'TA_FULL_QUALIFIED_CURRENT_SOURCES');need(all(ref(REPO/n)['sha256']==h for n,h in owners.items()),'TA_FULL_CURRENT_SOURCE_HASHES');return binding,owners


def require_completed_initial(design,preparation):
    b=design['basis'];parent=read(b['own_INITIAL_plan']);result=read(b['own_INITIAL_result']);terminal=read(b['own_INITIAL_terminal']);claim=read(b['own_INITIAL_claim']);receipt=read(b['own_INITIAL_receipt']);saved=read(b['own_INITIAL_STATE']);accept=read(b['own_INITIAL_acceptance']);review=read(b['own_INITIAL_actual_review']);policy=read(ref(o.POLICY));closed=policy.get(initial.STAGE,{});report=result['report']
    need(parent['run_id']==initial.NAME and parent['schema_version']==initial.SCHEMA and parent['preparation']==b['preparation']and result['status']==initial.STATUS_COMPLETE and result['error']is None and result['optimizer_updates']==0 and result['test_data_used']is False and terminal['status']==accept['status']=='COMPLETE'and terminal['exit_code']==0 and result['plan']==terminal['plan']==claim['plan']==accept['plan']==b['own_INITIAL_plan']and terminal['result']==accept['result']==b['own_INITIAL_result']and result['claim']==terminal['claim']==accept['claim']==b['own_INITIAL_claim']and accept['terminal']==b['own_INITIAL_terminal']and all(result['bookends'].values())and set(result['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(accept.get(k)is True for k in('actual_process_gone','all_bookends_pass','hardware_guard_accepted','counts_match')),'TA_FULL_AUTHENTIC_INITIAL_COMPLETE')
    need(closed.get('status')=='CLOSED_CONSUMED_COMPLETE'and type(closed.get('remaining_invocations'))is int and closed['remaining_invocations']==0 and all(closed.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(closed.get(k)==b['own_INITIAL_'+role]for k,role in(('plan','plan'),('result','result'),('terminal','terminal'),('acceptance','acceptance'),('actual_review','actual_review'),('final_backup','final_backup'))),'TA_FULL_INITIAL_CLOSED_BACKED_UP');core.future_cpu_parent_stopped(claim['process_identity'])
    need(saved['status']=='PASS'and saved['before']==saved['after']and all(saved['checks'].values())and report['state_invariants']==b['own_INITIAL_STATE']and report['initial_checkpoint']==b['own_INITIAL_receipt']and report['initial_reference']==receipt and report['whole_TRAIN_initialbaseline_qualified']is True and report['optimizer_updates']==0 and report['old_checkpoint_loads']==0 and report['legacy_factory_parity_performed']is False,'TA_FULL_OWN_INITIAL_OUTSIDE_AND_FACTORY')
    need(receipt['plan']==b['own_INITIAL_plan']and receipt['initial_only']is True and receipt['optimizer_updates']==0 and receipt['training_objective']=='M5_side_mean'and receipt['model_contract_sha256']==parent['model_contract']['contract_sha256']and receipt['physical_input_identity']==parent['physical_input_identity']and receipt['model_state_sha256']==report['initial_state_sha256']and receipt['rng_sha256']==report['initial_rng_sha256']and parent['physical_metadata']['input_binding']==preparation['physical_metadata']['input_binding'],'TA_FULL_OWN_INITIAL_RECEIPT')
    need(review.get('status')=='PASS_TECHNICAL_ONLY_INITIAL'and all(review.get(k)==b['own_INITIAL_'+k]for k in('plan','result','terminal','claim'))and review.get('initial_checkpoint')==b['own_INITIAL_receipt']and review.get('state')==b['own_INITIAL_STATE']and review.get('source_owners')==parent['source_owners']and review.get('counts')==report['counts']and review.get('full_TRAIN_rows')==354550 and review.get('optimizer_updates')==0 and review.get('F32_prior_logits_bit_exact')is True and type(review.get('external_macro_fields_consumed'))is int and review['external_macro_fields_consumed']==0 and all(review.get(k)is False for k in('GC_consumed','M1_consumed','full_fit_or_edge_proven'))and review.get('initial_only')is True,'TA_FULL_INITIAL_ACTUAL_REVIEW')
    required=[b[k]for k in('own_INITIAL_plan','own_INITIAL_result','own_INITIAL_terminal','own_INITIAL_claim','own_INITIAL_receipt','own_INITIAL_STATE','own_INITIAL_acceptance','own_INITIAL_actual_review')]+[receipt['checkpoint']];backup=cold.require_backup(b['own_INITIAL_final_backup'],required,parent['source_owners']);need(backup['run_id']==initial.NAME,'TA_FULL_INITIAL_BACKUP_IDENTITY');score_ref=report['initial'];score=read(score_ref);need(score['rows']==354550 and score['batch_count']==1385 and score['batches'][-1]['rows']==246 and score['initial_prior_exact']is True and score['initial_prior_bit_exact']is True,'TA_FULL_OWN_FULL_INITIAL_SCORE');return parent,receipt,saved,score_ref




def require_training_recipe(design,parent,source):
    """The zero-update INITIAL forward recipe is never an optimizer recipe."""
    recipe=parent.get('training_recipe')
    need(type(recipe)is dict and {'optimizer','gradient_clip_norm','seed','train_batch_rows',
        'eval_batch_rows','passes','checkpoint_every_optimizer_updates'}<=set(recipe)
        and type(recipe['optimizer'])is dict and bool(recipe['optimizer'])
        and recipe['seed']==parent['recipe']['seed']
        and design.get('recipe')==recipe==source.get('recipe'),
        'TA_FULL_AUTHENTIC_TRAINING_RECIPE_NOT_INITIAL_FORWARD_RECIPE')
    return recipe


def require_mechanics_qualification(design,physical,model):
    binding=require_ref(design['basis'].get('mechanics_qualification'),'TA_FULL_MECHANICS_REQUIRED')
    need(binding['path']==str(E/'V3_M5_TECHNICAL_ONLY_MECHANICS_QUALIFICATION_20261129_001.json'),'TA_FULL_CANONICAL_MECHANICS_QUALIFICATION')
    proof=read(binding)
    need(proof.get('status')=='PASS_TECHNICAL_ONLY_MECHANICS'and proof.get('initial_plan')==design['basis']['own_INITIAL_plan']and proof.get('input_binding_sha256')==physical['input_binding']['contract_sha256']and proof.get('model_contract_sha256')==model['contract_sha256']and proof.get('source_snapshot')==physical['source_snapshot']and proof.get('all10_bit_exact')is True and proof.get('outside_preserved')is True and type(proof.get('reference_optimizer_updates'))is int and proof['reference_optimizer_updates']==2 and type(proof.get('cold_optimizer_updates'))is int and proof['cold_optimizer_updates']==1 and proof.get('technical_weights_never_MAIN_initializer')is True,'TA_FULL_ACTUAL_CURRENT_GRADIENT_RESUME_MECHANICS');return binding


def final_metadata():
    policy=read(ref(o.POLICY));closed=policy.get(initial.STAGE,{})
    need(closed.get('status')=='CLOSED_CONSUMED_COMPLETE'and type(closed.get('remaining_invocations'))is int and closed['remaining_invocations']==0,'TA_FULL_MISSING_OWN_INITIAL')
    dr=execution_design();sr=source_design();design=read(dr);sd=read(sr);need(design.get('schema_version')=='gx1_native_v3_m5_technical_only_full_train_execution_design_v1'and design.get('status')=='SOURCE_PREPARATION_ONLY_NO_NN_ADMISSION'and design.get('experiment_id')==NAME and design.get('stage')==STAGE and design.get('source_design')==sr and sd.get('schema_version')=='gx1_native_v3_m5_technical_only_full_train_source_design_v1'and sd.get('status')=='SOURCE_PREPARATION_ONLY_NO_NN_ADMISSION'and sd.get('training_objective')=='M5_side_mean'and sd.get('backbone_gradient_policy')is None,'TA_FULL_EXACT_DESIGNS')
    prep_ref=design['basis']['preparation'];need(prep_ref['path']==str(PREPARATION_MANIFEST_PATH),'TA_FULL_CANONICAL_PREPARATION');prep=read(prep_ref);need(prep.get('status')=='COMPLETE_TECHNICAL_ONLY_PREPARATION'and type(prep.get('physical_metadata'))is dict and type(prep.get('inputs'))is dict,'TA_FULL_COMPLETED_PREPARATION');physical=prep['physical_metadata'];scope_ref=prep['scope_clearance'];require_scope_clearance(scope_ref,physical);parent,receipt,saved,initial_score=require_completed_initial(design,prep);require_training_recipe(design,parent,sd)
    from gx1.contracts.market_state_ta_integrated_model_v1 import native_future_state_model_contract
    from gx1.audit import native_all_tf_provider_hlc_review_v3 as review
    normalization=read(physical['normalization']);need(read(physical['input_binding_ref'])==physical['input_binding']and normalization.get('execution_profile')==physical['input_binding']['execution_profile']and normalization['contract_sha256']==physical['input_binding']['input_normalization_sha256'],'TA_FULL_ACTUAL_INPUT_IDENTITY');prior=read(physical['prior']);model=native_future_state_model_contract(physical['input_binding'],architecture=physical['architecture'],train_prior=prior,target_contract=physical['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean')
    need(model==parent['model_contract']==sd['model_contract']==design['model_contract']and parent['physical_input_identity']==sd['physical_input_identity']==design['physical_input_identity']and model.get('external_macro_inputs')is False and model.get('native_XAU_D1_technical_context')is True,'TA_FULL_CURRENT_MODEL_IDENTITY');mechanics=require_mechanics_qualification(design,physical,model);spec_ref=design['basis']['whole_review_spec'];spec=review.validate_spec(read(spec_ref));refs=spec['references'];need(spec['model_contract']==model and spec['target_contract']==physical['target_contract']and spec['truth_sha256']==physical['truth_sha256']and spec['fit_population']==prior['fit_population']and refs['prior']==physical['prior']and refs['dataset']==physical['dataset']and refs['normalization']==physical['normalization']and refs['input_binding']==physical['input_binding_ref']and refs['initial_result']==design['basis']['own_INITIAL_result']and refs['initial_receipt']==design['basis']['own_INITIAL_receipt']and refs['initial_acceptance']==design['basis']['own_INITIAL_acceptance']and spec['initial_state_sha256']==receipt['model_state_sha256']and spec['initial_rng_sha256']==receipt['rng_sha256'],'TA_FULL_AFTER_OWN_INITIAL_WHOLE_V3_SPEC')
    clock=read(design['basis']['full_clock_seal']);canonical=read(clock['qualified_clock_plan'])['schedule'];need(train.seal({k:v for k,v in canonical.items()if k!='contract_sha256'})==canonical and canonical['rows']==354550 and canonical['logical_batches']==canonical['batches_per_pass']==3694 and canonical['batch_rows']==96 and canonical['passes']==1 and canonical['optimizer_updates']==3694 and canonical['drop_last']is canonical['shuffle']is False and all(type(v)is bool and v is True for v in canonical['update_flags']),'TA_FULL_AUTHENTIC_ALL_ROWS_CLOCK');need(design['recipe']==parent['training_recipe']==sd['recipe']and design['limits']==operation_limits()and sd['basis']['own_INITIAL_plan']==design['basis']['own_INITIAL_plan']and sd['basis']['full_clock_seal']==design['basis']['full_clock_seal'],'TA_FULL_UNCHANGED_RECIPE_AND_BASIS');qref,owners=source_qualification(design)
    for key,value in prep['inputs'].items():require_ref(value,'TA_FULL_TYPED_INPUT:'+key)
    need(set(('feature_archive','target_arrays'))<=set(prep['inputs'])and all(Path(v['path']).suffix not in PAYLOAD_SUFFIXES or k in('feature_archive','target_arrays')for k,v in prep['inputs'].items()),'TA_FULL_ONLY_TWO_INPUT_PAYLOADS');extra={PREFIX+'design':dr,PREFIX+'source_design':sr,PREFIX+'source_qualification':qref,PREFIX+'scope_clearance':scope_ref};extra.update({PREFIX+k:v for k,v in design['basis'].items()if Path(v['path']).suffix not in PAYLOAD_SUFFIXES})
    return {'design_ref':dr,'design':design,'source_design':sr,'source_design_value':sd,'preparation':prep_ref,'scope_clearance':scope_ref,'mechanics_qualification':mechanics,'physical_metadata':physical,'parent':parent,'initial_plan':design['basis']['own_INITIAL_plan'],'initial_receipt':receipt,'initial_score':initial_score,'saved_initial_outside':saved['before'],'model_contract':model,'physical_input_identity':parent['physical_input_identity'],'canonical_schedule':canonical,'schedule':canonical,'main_source_qualification':qref,'source_owners':owners,'whole_review_spec':spec_ref,'inputs':merge_inputs(prep['inputs'],extra)}


def build_plan(runtime,source_commit=None):
    value=final_metadata();design=value['design'];head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();need(source_commit in(None,head)and runtime['source_commit']==head,'TA_FULL_FROZEN_HEAD_RUNTIME');core.future_cuda_require_runtime(runtime);train.runtime_compatible({k:value['physical_metadata']['runtime'][k]for k in('gpu','library_versions')},runtime);owners=value['source_owners'];need(all(ref(REPO/n)['sha256']==h for n,h in owners.items()),'TA_FULL_CURRENT_SOURCE_HASHES');old={n:hashlib.sha256(subprocess.check_output(['git','show',ANCHOR+':'+n],cwd=REPO)).hexdigest()for n in o.GUARDS};bridge=guard.native_v3_m5_technical_only_full_train_guard_source_bridge(old,producer_commit=ANCHOR);physical=copy.deepcopy(value['physical_metadata']);physical['runtime']=copy.deepcopy(runtime);schedule=value['schedule'];trajectory=train.seal({'schema_version':'gx1_v3_m5_technical_only_full_train_trajectory_v1','input_scope':INPUT_SCOPE,'source_design':value['source_design'],'initial_plan':value['initial_plan'],'initial_receipt':design['basis']['own_INITIAL_receipt'],'schedule':schedule,'recipe':design['recipe'],'model_contract':value['model_contract'],'physical_input_identity':value['physical_input_identity'],'lane':'main','source_owners':owners,'runtime_compatibility':{k:copy.deepcopy(runtime[k])for k in('gpu','library_versions')}});inputs=value['inputs'];roles=sorted(k for k,v in inputs.items()if Path(v['path']).suffix not in PAYLOAD_SUFFIXES)
    return {'schema_version':SCHEMA,'run_id':NAME,'stage':STAGE,'lane':'main','input_scope':INPUT_SCOPE,'source_commit':head,'source_owners':owners,'guard_source_bridge':bridge,'source_design':value['source_design'],'design':value['design_ref'],'main_source_qualification':value['main_source_qualification'],'preparation':value['preparation'],'scope_clearance':value['scope_clearance'],'mechanics_qualification':value['mechanics_qualification'],'output_root':str(ROOT),'metadata':{'runtime':copy.deepcopy(runtime),'trajectory':trajectory,'target_contract':physical['target_contract']},'physical_metadata':physical,'initial_plan':value['initial_plan'],'initial_receipt':design['basis']['own_INITIAL_receipt'],'initial_reference':value['initial_receipt'],'initial_score':value['initial_score'],'whole_review_spec':value['whole_review_spec'],'training_objective':'M5_side_mean','model_contract':value['model_contract'],'physical_input_identity':value['physical_input_identity'],'backbone_gradient_policy':None,'recipe':copy.deepcopy(design['recipe']),'schedule':schedule,'limits':operation_limits(),'inputs':inputs,'metadata_input_roles':roles,'payload_stat':{k:{'size':Path(v['path']).stat().st_size,'mtime_ns':Path(v['path']).stat().st_mtime_ns}for k,v in inputs.items()if k not in roles},'execution':copy.deepcopy(design['execution']),'execution_profile':PROFILE,'feature_execution_profile':physical['input_binding']['execution_profile'],'scope':copy.deepcopy(design['scope']),'starting_cursor':0,'ending_cursor':3694,'checkpoint_cursors':list(CHECKPOINT_CURSORS),'checkpoint_names':list(CHECKPOINT_NAMES),'observer_enabled':True,'factory_start_never_technical_initializer':True}


def payload_allowlist(plan,root):return {str(Path(plan['inputs'][k]['path']).resolve())for k in('feature_archive','target_arrays')}|{str((root/n).resolve())for n in CHECKPOINT_NAMES}|{str((root/'FINAL3694_LOGITS.npz').resolve())}


def hash_allowlist(plan,root):return payload_allowlist(plan,root)|{str(Path(v['path']).resolve())for v in plan['inputs'].values()}


def inspect(sha,admitted=False):
    bound=guard._native_v3_m5_technical_only_full_train_bound_plan(sha);binding=bound['plan'];plan=read(binding);need(plan==build_plan(plan['metadata']['runtime'],plan['source_commit']),'TA_FULL_EXACT_PLAN');o.recovery_check_inputs(plan);pref=ref(o.POLICY);policy=read(pref);validate_flags(policy,admitted);require_gate(policy[STAGE],binding,admitted,scope_clearance=plan['scope_clearance'],source_qualification=plan['main_source_qualification']);need(not ROOT.exists()and not ROOT.is_symlink(),'TA_FULL_FRESH_ROOT');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    if admitted:snapshot(binding,pref)
    return plan,binding,pref,live


def bookends(plan,binding,pref,boots):
    observed=recovery.observe_boots();checks={'plan':lambda:ref(PLAN)==binding,'sources':lambda:all(ref(REPO/n)['sha256']==h for n,h in plan['source_owners'].items()),'inputs':lambda:all(ref(v['path'])==v for v in plan['inputs'].values())and snapshot(binding,pref)['sha256']==pref['sha256'],'policy':lambda:ref(o.POLICY)==pref,'boots':lambda:recovery.boot_matches(boots,observed),'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit']};book={};errors={}
    for name,check in checks.items():
        try:book[name]=bool(check())
        except BaseException as exc:book[name]=False;errors[name]={'type':type(exc).__name__,'message':str(exc)[:2400]}
    return book,{'claimed_boots':boots,'boot_observation':observed,'check_errors':errors}


ensure_failure_state=tail.ensure_failure_state


def durable_refs(root):return {key:ref(root/name)for key,name in(('checkpoint_receipt','FINAL3694.json'),('checkpoint_state_proof','FINAL3694_STATE_PROOF.json'),('observations','OBSERVATIONS.json'),('state_invariants','STATE_INVARIANTS.json'))if(root/name).is_file()}


def install_payload_checks(plan,root):
    import torch
    allowed=payload_allowlist(plan,root);cp_allowed={str((root/n).resolve())for n in CHECKPOINT_NAMES};npz_allowed={p for p in allowed if Path(p).suffix=='.npz'};old_load=torch.load;old_np_load=o.np.load;torch.load=lambda f,*a,**kw:cold.checked_checkpoint_load(old_load,cp_allowed,f,*a,**kw);o.np.load=lambda f,*a,**kw:tail.lifecycle.engine.checked_numpy_load(old_np_load,npz_allowed,f,*a,**kw);hash_allowed=hash_allowlist(plan,root);sys.addaudithook(lambda e,a:o.development_io_audit(hash_allowed,e,a))


def run(sha):
    execution=guard.require_native_v3_m5_technical_only_full_train_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,True);root=ROOT;root.mkdir(exist_ok=False);boots={k:live[k]for k in('physical_windows_boot_id','wsl_boot_id')};started=time.monotonic();claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':NAME,'policy_at_claim':pref,'admitted_policy_snapshot':snapshot(binding,pref),'execution':execution,'boots':boots,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False});report=None;error=None
    def stop(*args):raise TimeoutError('TA_FULL_INTERNAL_WALL_OR_SIGNAL')
    handlers={sig:signal.getsignal(sig)for sig in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for sig in handlers:signal.signal(sig,stop)
    signal.setitimer(signal.ITIMER_REAL,plan['execution']['internal_seconds'])
    try:
        install_payload_checks(plan,root);o.recovery_check_inputs(plan,physical=True);report=o.physical_all_tf(plan,binding,pref,live,m5_side_mean_scope='main');need(core.common.firewall_state()['denied_attempts']==0,'TA_FULL_ZERO_FIREWALL_DENIALS')
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);state_publication_error=None
        if error is not None:
            try:ensure_failure_state(root,error)
            except BaseException as exc:state_publication_error={'type':type(exc).__name__,'message':str(exc)[:2400]}
        book,evidence=bookends(plan,binding,pref,boots);error=error or(None if all(book.values())else'TA_FULL_BOOKEND_FAILED');rr=o.development_publish(root,'RESULT.json',{'status':STATUS_COMPLETE if error is None else'FAILED_CONSUMED','plan':binding,'run_id':NAME,'claim':claim,'report':report,'error':error,'bookends':book,'bookend_evidence':evidence,'state_publication_error':state_publication_error,'elapsed_seconds':time.monotonic()-started,'test_data_used':False,'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN',**durable_refs(root)});tr=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':rr,'remaining_invocations':0,'relaunch_allowed':False})
        for sig,handler in handlers.items():signal.signal(sig,handler)
    if error:raise RuntimeError(error)
    return {'result':rr,'terminal':tr}


def main():
    parser=argparse.ArgumentParser();parser.add_argument(FLAG,required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args();sha=args.v3_m5_technical_only_full_train_plan_sha256;need(sys.argv[1:]==[FLAG,sha]+(['--preflight']if args.preflight else[]),'TA_FULL_EXACT_CLI')
    if args.preflight:
        guard.require_native_v3_m5_technical_only_full_train_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,False);import torch;need(not torch.cuda.is_initialized(),'TA_FULL_PREFLIGHT_NO_CUDA');print(json.dumps({'status':STATUS_PREFLIGHT,'plan':binding,'policy':pref,'physical_input_identity':plan['physical_input_identity'],'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':ROOT.exists()}))
    else:print(json.dumps(run(sha),sort_keys=True))


if __name__=='__main__':main()
