"""One fresh technical-only INITIAL; no optimizer, cohort or training authority."""
from pathlib import Path
import argparse,copy,hashlib,json,signal,subprocess,sys,time
REPO=Path(__file__).resolve().parents[2]
if str(REPO)not in sys.path:sys.path.insert(0,str(REPO))
from gx1.audit import native_future_state_m5_side_mean_initial_v1 as owner
from gx1.audit import native_future_state_m5_side_mean_cold_v1 as cold
o=owner.o;core=owner.core;train=owner.train;guard=owner.guard;recovery=owner.recovery;need=owner.need;read=o.read;ref=o.ref;E=o.E
NAME='NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL_20261129_002';STAGE=NAME.lower();PLAN=REPO/'configs/research'/(NAME+'.json');ROOT=Path('/home/andre2/GX1_RUNS')/NAME;SNAPSHOT=E/(NAME+'_ADMITTED_POLICY.json')
DESIGN={'path':str(E/'V3_M5_TECHNICAL_ONLY_INITIAL_DESIGN_20261129_004.json'),'sha256':'8e5068ef69ae707f0e5020ebb30984912588be90e3ae822b689c7e4d3cc75182'}
SOURCE_QUALIFICATION_PATH=E/'V3_M5_TECHNICAL_ONLY_INITIAL_SOURCE_QUALIFICATION_20261129_002.json'
PREPARATION_MANIFEST_PATH=Path('/home/andre2/GX1_RUNS/NATIVE_M5_TECHNICAL_ONLY_CACHE_20261129_001/PREPARATION.json')
ANCHOR='030289879ae45f3ff9b2a5dee8c032117c5fdc38';SELF='gx1/audit/native_future_state_technical_only_initial_v1.py';TEST='tests/test_native_technical_only_initial_v1.py';GUARD_TEST='tests/test_native_technical_only_initial_guard_v1.py'
FLAG='--v3-m5-technical-only-initial-plan-sha256';PROFILE='gx1_v3_m5_technical_only_initial_trainer20g_v1';FEATURE_PROFILE='entry_only_native_xau_technical_mtf_v1';SCHEMA='gx1_native_v3_m5_technical_only_initial_plan_v1'
STATUS_PREFLIGHT='PREFLIGHT_V3_M5_TECHNICAL_ONLY_INITIAL_METADATA_ONLY';STATUS_COMPLETE='COMPLETE_V3_M5_TECHNICAL_ONLY_INITIAL';OUTPUT_KEYS=('activity_logits','side_logits');PREFIX='technical_only_initial_'
FORBIDDEN_KEYS={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'}
PAYLOAD_SUFFIXES={'.npz','.npy','.pt','.pth','.parquet','.safetensors','.pkl','.pickle','.joblib'}


def require_ref(value,code):
    need(type(value)is dict and set(value)=={'path','sha256'}and type(value['path'])is str and Path(value['path']).is_absolute()and '..'not in Path(value['path']).parts and type(value['sha256'])is str and len(value['sha256'])==64 and all(c in'0123456789abcdef'for c in value['sha256']),code);return value


def operation_limits():
    value=owner.operation_limits();value['logit_archive_writes']=value['logit_archive_readbacks']=1;value['cohort_rows_gathered']=0;return value


def gate(binding,admitted=False):
    need(type(admitted)is bool,'TA_INITIAL_TYPED_ADMISSION');return {'status':'ADMITTED_EXACT_V3_M5_TECHNICAL_ONLY_INITIAL'if admitted else'PREPARED_CLOSED_NOT_ADMITTED','plan':binding,'execution_authorized':admitted,'remaining_invocations':int(admitted),'relaunch_allowed':False,'training_authorized':False,'optimizer_authorized':False,'main_fit_authorized':False,'test_authorized':False,'spending_authorized':False,'design':DESIGN}


def require_gate(value,binding,admitted=False):
    expected=gate(binding,admitted);need(type(value)is dict and type(value.get('remaining_invocations'))is int and all(type(value.get(k))is bool for k in('execution_authorized','relaunch_allowed','training_authorized','optimizer_authorized','main_fit_authorized','test_authorized','spending_authorized'))and all(value.get(k)==v for k,v in expected.items()),'TA_INITIAL_EXACT_ONE_USE_GATE');return value


def snapshot(binding,pref):
    sr=ref(SNAPSHOT);policy=read(sr);need(pref=={'path':str(o.POLICY),'sha256':sr['sha256']}and all(policy.get(k)is False for k in o.DEV_FLAGS),'TA_INITIAL_SNAPSHOT_ALL6_CLOSED');require_gate(policy.get(STAGE),binding,True);return sr


def source_metadata(design):
    need(design['source_qualification_path']==str(SOURCE_QUALIFICATION_PATH),'TA_INITIAL_FIXED_QUALIFICATION');qr=ref(SOURCE_QUALIFICATION_PATH);q=read(qr);source=design['source'];base=source['baseline_source_owners'];owners=q.get('source_owners',{});changes={n for n,h in base.items()if owners.get(n)!=h};traps=q.get('forbidden_attempt_counts',{});tests=q.get('focused_tests',{})
    need(q.get('status')=='PASS_SOURCE_ONLY'and q.get('design')==DESIGN and q.get('baseline_source_owners')==base and set(owners)==set(base)|set(source['new_paths'])and changes<=set(source['permitted_old_changes'])and set(traps)==FORBIDDEN_KEYS and all(type(v)is int and v==0 for v in traps.values())and tests.get('exit_code')==0 and type(tests.get('passed'))is int and tests['passed']>0 and type(tests.get('failed'))is int and tests['failed']==0 and q.get('all6_flags_false')is True and q.get('no_plan_ROOT_or_CLAIM_created')is True,'TA_INITIAL_QUALIFIED_SOURCES')
    need(all(ref(REPO/n)['sha256']==h for n,h in owners.items()),'TA_INITIAL_CURRENT_SOURCE_HASHES');return qr,owners


def require_failed_predecessor(design):
    """The consumed001 remains a failed, unavailable-state execution forever."""
    name='NATIVE_V3_M5_TECHNICAL_ONLY_INITIAL_20261129_001';b=design['basis'];keys=('plan','result','terminal','STATE','acceptance','final_backup')
    refs={k:require_ref(b['failed_INITIAL_'+k],'TA_INITIAL_FAILED_PREDECESSOR_REF')for k in keys};plan=read(refs['plan']);result=read(refs['result']);terminal=read(refs['terminal']);state=read(refs['STATE']);accept=read(refs['acceptance']);claim_ref=require_ref(result['claim'],'TA_INITIAL_FAILED_CLAIM_REF');claim=read(claim_ref);policy=read(ref(o.POLICY));closed=policy.get(name.lower(),{})
    need(refs['plan']['path']==str(REPO/'configs/research'/(name+'.json'))and plan.get('run_id')==name and plan.get('stage')==name.lower()and plan.get('schema_version')==SCHEMA and plan.get('output_root')==str(Path('/home/andre2/GX1_RUNS')/name),'TA_INITIAL_FAILED_PREDECESSOR_IDENTITY')
    need(result.get('status')==terminal.get('status')==accept.get('status')=='FAILED_CONSUMED'and result.get('error')=='RuntimeError:NATIVE_M5_NORMALIZATION_ARCHITECTURE_SCOPE'and type(terminal.get('exit_code'))is int and terminal['exit_code']==1 and result.get('report')is None and result.get('optimizer_updates')==accept.get('optimizer_updates')==0 and result.get('plan')==terminal.get('plan')==accept.get('plan')==claim.get('plan')==refs['plan']and terminal.get('result')==accept.get('result')==refs['result']and result.get('state_invariants')==refs['STATE']and terminal.get('claim')==accept.get('claim')==claim_ref and accept.get('terminal')==refs['terminal']and claim.get('run_id')==name,'TA_INITIAL_AUTHENTIC_CONSUMED_FAILURE')
    need(set(result.get('bookends',{}))=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in result['bookends'].values())and accept.get('actual_process_gone')is True and accept.get('all_bookends_pass')is True and accept.get('counts')is None and accept.get('counts_match')is False and accept.get('hardware_guard_accepted')is False and state.get('status')=='FAILED_CONSUMED'and state.get('state_unavailable')is True and state.get('counts')is state.get('before')is state.get('after')is None and state.get('error')==result['error'],'TA_INITIAL_FAILED_UNAVAILABLE_STATE_NOT_ZERO')
    need(closed.get('status')=='CLOSED_CONSUMED_FAILED_CONSUMED'and type(closed.get('remaining_invocations'))is int and closed['remaining_invocations']==0 and all(closed.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(closed.get(k)==refs[k]for k in('plan','result','terminal','acceptance','final_backup'))and type(claim.get('remaining_invocations'))is int and claim['remaining_invocations']==0 and claim.get('relaunch_allowed')is False and type(terminal.get('remaining_invocations'))is int and terminal['remaining_invocations']==0 and terminal.get('relaunch_allowed')is False,'TA_INITIAL_FAILED_PREDECESSOR_CLOSED')
    core.future_cpu_parent_stopped(claim['process_identity']);need(not(Path(plan['output_root'])/'INITIAL.pt').exists(),'TA_INITIAL_FAILED_HAS_NO_CHECKPOINT');required=[refs[k]for k in('plan','result','terminal','STATE','acceptance')]+[claim_ref];backup=cold.require_backup(refs['final_backup'],required,plan['source_owners']);need(backup.get('run_id')==name and backup.get('label')=='FINAL'and backup.get('candidate_checkpoint_produced')is False and backup.get('legacy_checkpoint_initializer_used')is False,'TA_INITIAL_FAILED_FINAL_BACKUP')
    return {'failed_INITIAL_claim':claim_ref,'failed_INITIAL_backup_manifest':require_ref(backup['manifest'],'TA_INITIAL_FAILED_BACKUP_MANIFEST_REF')}


def final_metadata():
    require_ref(DESIGN,'TA_INITIAL_DESIGN_NOT_READY');design=read(DESIGN);need(design['schema_version']=='gx1_native_v3_m5_technical_only_initial_design_v1'and design['status']=='SOURCE_PREPARATION_ONLY_NO_NN_ADMISSION'and design['experiment_id']==NAME and design['stage']==STAGE and design['preparation_manifest_path']==str(PREPARATION_MANIFEST_PATH)and design['execution_profile']==PROFILE,'TA_INITIAL_EXACT_DESIGN');predecessor_refs=require_failed_predecessor(design)
    pr=ref(PREPARATION_MANIFEST_PATH);prep=read(pr);need(prep.get('status')=='COMPLETE_TECHNICAL_ONLY_PREPARATION'and type(prep.get('physical_metadata'))is dict and type(prep.get('inputs'))is dict,'TA_INITIAL_COMPLETED_PREPARATION');physical=prep['physical_metadata'];parent_plan=read(design['basis']['physical_parent_plan']);parent=parent_plan['physical_metadata'];training_recipe=copy.deepcopy(parent_plan['training_recipe']);need(type(training_recipe)is dict and training_recipe['seed']==design['recipe']['seed']==owner.initial_owner.SEG_RECIPE['seed']and training_recipe['train_batch_rows']==96 and training_recipe['eval_batch_rows']==256 and training_recipe['passes']==1 and type(training_recipe['optimizer'])is dict and training_recipe['optimizer']and training_recipe['gradient_clip_norm']==1.0,'TA_INITIAL_PRESERVED_SEPARATE_TRAINING_RECIPE');need(set(physical)==set(parent)and physical['TRAIN_rows']==354550 and all(physical[k]==parent[k]for k in('TRAIN_issue_ns_sha256','TRAIN_rows','architecture','dataset','native_manifest','prior','target_contract','truth_sha256')),'TA_INITIAL_UNCHANGED_TARGET_PRIOR_CLOCK')
    from gx1.features.entry_specialist_feature_groups_v1 import compile_technical_only_entry_execution_profile
    from gx1.contracts.market_state_ta_integrated_model_v1 import native_future_state_model_contract
    profile=compile_technical_only_entry_execution_profile();profile_ref={'name':profile['name'],'contract_sha256':profile['contract_sha256']};binding=physical['input_binding'];normalization=read(physical['normalization']);prior=read(physical['prior']);need(profile_ref['name']==FEATURE_PROFILE and binding.get('execution_profile')==design['feature_execution_profile']==profile_ref and normalization.get('execution_profile')==profile_ref and normalization['contract_sha256']==binding['input_normalization_sha256']and read(physical['input_binding_ref'])==binding,'TA_INITIAL_ACTUAL_TECHNICAL_BINDING_NORMALIZATION')
    sr=require_ref(prep['scope_clearance'],'TA_INITIAL_SCOPE_REF');scope=read(sr);need(any(v==sr for v in prep['inputs'].values())and scope.get('status')=='PASS_TECHNICAL_ONLY_SCOPE'and scope.get('execution_profile')==profile_ref and scope.get('source_snapshot')==physical['source_snapshot']and scope.get('input_binding_sha256')==binding['contract_sha256']and scope.get('normalization_sha256')==normalization['contract_sha256']and scope.get('TRAIN_rows')==354550 and type(scope.get('external_macro_fields_consumed'))is int and scope['external_macro_fields_consumed']==0 and scope.get('GC_consumed')is False and scope.get('M1_consumed')is False and scope.get('own_XAU_D1_fields4_native_derived')is True and scope.get('previous_macro_known_by_use_status')=='UNKNOWN_PRESERVED_NOT_APPLICABLE_TO_EXCLUDED_FIELDS','TA_INITIAL_GENUINE_TECHNICAL_SCOPE')
    model=native_future_state_model_contract(binding,architecture=physical['architecture'],train_prior=prior,target_contract=physical['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean');identity={'actual_metadata_contract_recomputed':True,'input_binding_ref':physical['input_binding_ref'],'model_contract_sha256':model['contract_sha256'],'normalization_ref':physical['normalization'],'payloads_decoded':0,'target_contract_sha256':physical['target_contract']['contract_sha256']};qr,owners=source_metadata(design)
    for key,value in prep['inputs'].items():require_ref(value,'TA_INITIAL_TYPED_INPUT:'+key)
    need(all(Path(v['path']).suffix not in PAYLOAD_SUFFIXES or k in('feature_archive','target_arrays')for k,v in prep['inputs'].items())and set(('feature_archive','target_arrays'))<=set(prep['inputs']),'TA_INITIAL_ONLY_TWO_INPUT_PAYLOADS')
    return {'design':design,'preparation':pr,'scope_clearance':sr,'physical_metadata':physical,'model_contract':model,'physical_input_identity':identity,'source_qualification':qr,'source_owners':owners,'inputs':prep['inputs'],'predecessor_refs':predecessor_refs,'training_recipe':training_recipe}


metadata=final_metadata


def build_plan(runtime,source_commit=None):
    v=final_metadata();head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();need(source_commit in(None,head)and runtime['source_commit']==head,'TA_INITIAL_FROZEN_HEAD_RUNTIME');core.future_cuda_require_runtime(runtime);train.runtime_compatible({k:v['physical_metadata']['runtime'][k]for k in('gpu','library_versions')},runtime);old={n:hashlib.sha256(subprocess.check_output(['git','show',ANCHOR+':'+n],cwd=REPO)).hexdigest()for n in o.GUARDS};bridge=guard.native_v3_m5_technical_only_initial_guard_source_bridge(old,producer_commit=ANCHOR);physical=copy.deepcopy(v['physical_metadata']);physical['runtime']=copy.deepcopy(runtime);extras={PREFIX+'design':DESIGN,PREFIX+'preparation':v['preparation'],PREFIX+'scope_clearance':v['scope_clearance'],PREFIX+'source_qualification':v['source_qualification']};extras.update({PREFIX+k:b for k,b in v['design']['basis'].items()if type(b)is dict and set(b)=={'path','sha256'}});extras.update({PREFIX+k:b for k,b in v['predecessor_refs'].items()});inputs=owner.merge_inputs(v['inputs'],extras);roles=sorted(k for k,v in inputs.items()if Path(v['path']).suffix not in PAYLOAD_SUFFIXES)
    return {'schema_version':SCHEMA,'run_id':NAME,'stage':STAGE,'source_commit':head,'output_root':str(ROOT),'source_owners':v['source_owners'],'source_qualification':v['source_qualification'],'guard_source_bridge':bridge,'design':DESIGN,'preparation':v['preparation'],'scope_clearance':v['scope_clearance'],'metadata':{'runtime':copy.deepcopy(runtime)},'physical_metadata':physical,'model_contract':v['model_contract'],'physical_input_identity':v['physical_input_identity'],'training_objective':'M5_side_mean','backbone_gradient_policy':None,'initial_reference':None,'recipe':copy.deepcopy(owner.initial_owner.SEG_RECIPE),'training_recipe':copy.deepcopy(v['training_recipe']),'limits':operation_limits(),'inputs':inputs,'metadata_input_roles':roles,'payload_stat':{k:{'size':Path(v['path']).stat().st_size,'mtime_ns':Path(v['path']).stat().st_mtime_ns}for k,v in inputs.items()if k not in roles},'execution':copy.deepcopy(v['design']['execution']),'execution_profile':PROFILE,'feature_execution_profile':physical['input_binding']['execution_profile'],'scope':copy.deepcopy(v['design']['scope'])}


def payload_allowlist(plan,root):return {str(Path(plan['inputs'][k]['path']).resolve())for k in('feature_archive','target_arrays')}|{str((root/n).resolve())for n in('INITIAL.pt','WHOLE_TRAIN_INITIAL_LOGITS.npz')}


def physical(plan,binding,root,live):
    import torch
    from gx1.contracts.market_state_ta_integrated_model_v1 import build_native_future_state_model
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    counts=dict.fromkeys(plan['limits'],0);model=None;context=None;before=None;checks={};forward_checks=[];hooks=[];completed=False;error=None;receipt=None;whole_logits=None;whole_score=None;state_ref=None
    try:
        context=o.adapter.load_context(plan['physical_metadata']);counts['feature_cache_payload_loads']=counts['target_archive_loads']=1;counts['truth_fields_decoded']=14;core.future_cuda_seed_and_runtime({'recipe':plan['recipe'],'metadata':{'runtime':live}});model=build_native_future_state_model(input_normalization=context['normalization'],input_binding=context['input_binding'],architecture=plan['physical_metadata']['architecture'],device=torch.device('cuda'),train_prior=context['prior'],target_contract=context['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean');counts['model_constructions']=1;before=owner.capture_state(model)
        need(model.research_objective==plan['model_contract']and model.training_objective=='M5_side_mean'and before['grad_none']and before['named_modes']and all(type(v)is bool and v is True for v in before['named_modes'].values()),'TA_INITIAL_FRESH_FACTORY');receipt=owner.publish_initial(model,plan,binding,root,live,counts);persistent=set(model.state_dict());captured={k:[]for k in OUTPUT_KEYS}
        def counter(key):
            def hook(*args):counts[key]+=1;need(counts[key]<=plan['limits'][key],'TA_INITIAL_FORWARD_BOUND')
            return hook
        def capture(module,args,output):
            forward_checks.append(owner.forward_state_checks(model,before,persistent,check_model=counts['model_forwards']==1385))
            for key in OUTPUT_KEYS:captured[key].append(output[key].detach().cpu().numpy().copy())
        hooks=[model.register_forward_pre_hook(counter('model_forwards')),model.backbone.register_forward_pre_hook(counter('backbone_forwards')),model.readout.register_forward_pre_hook(counter('readout_forwards')),model.register_forward_hook(capture)]
        score=o.adapter.score_initial(model,context,batch_rows=256,device='cuda');owner.require_same_state(before,owner.capture_state(model));outputs={k:o.np.concatenate(v)for k,v in captured.items()};need(all(v.shape==(354550,5)and v.dtype==o.np.float32 and core.digest(v)==score['output_sha256'][k]for k,v in outputs.items())and len(forward_checks)==1385 and score['rows']==354550 and score['batch_count']==1385 and score['batches'][-1]['rows']==246 and score['initial_prior_exact']is True,'TA_INITIAL_FULL_ACTUAL_F32_OUTPUTS');expected=objective.native_future_state_train_prior_logits(context['prior'],rows=354550,target_contract=context['target_contract']);need(all(core.digest(outputs[k])==core.digest(expected[k].numpy())for k in OUTPUT_KEYS),'TA_INITIAL_OWN_PRIOR_BIT_EXACT');del expected;score['initial_prior_bit_exact']=True;counts['full_TRAIN_rows_forwarded']=score['actual_NN_forward_rows'];whole_logits=o.development_logits(root,'WHOLE_TRAIN_INITIAL',context['truth']['issue_ns'],outputs,counts);whole_score=o.development_publish(root,'WHOLE_TRAIN_INITIAL_SCORE.json',{'phase':'INITIAL','training_objective':'M5_side_mean','model_contract_sha256':plan['model_contract']['contract_sha256'],'feature_execution_profile':plan['feature_execution_profile'],'logits':whole_logits,'comparison_spec_and_independent_CPU_review':'REQUIRED_AFTER_OWN_INITIAL_ACCEPTANCE',**score,'numeric_owner_scope':score.get('score_scope'),'score_scope':'actual_fresh_technical_only_whole_TRAIN_INITIAL_no_learning_or_edge'});need(counts==plan['limits']and torch.cuda.max_memory_reserved()<=plan['execution']['cuda_peak_reserved_bytes_max'],'TA_INITIAL_EXACT_COUNTS_VRAM');completed=True
    except BaseException as exc:error=exc
    finally:
        for hook in hooks:hook.remove()
        after=None
        if model is not None and before is not None:
            try:after=owner.capture_state(model);checks={k:before[k]==after[k]for k in before};checks.update(grad_none=before['grad_none']and after['grad_none'],all_forward_checks=len(forward_checks)==1385 and all(all(x.values())for x in forward_checks),completed=completed,error_absent=error is None,exact_counts=counts==plan['limits'])
            except BaseException as exc:
                if error is None:error=exc
        else:checks={'factory_state_available':False,'completed':False}
        try:state_ref=o.development_publish(root,'STATE_INVARIANTS.json',{'status':'PASS'if all(checks.values())else'FAILED_CONSUMED','before':before,'after':after,'checks':checks,'forward_checks':forward_checks,'counts':dict(counts)if before is not None else None,'state_unavailable':before is None,'old_parameter_checkpoint_loads':0,'model_optimizer_modes_RNG_reloaded_as_cleanup':False,'error':None if error is None else type(error).__name__+':'+str(error)})
        except BaseException as exc:
            if error is None:error=exc
            elif hasattr(error,'add_note'):error.add_note('TA INITIAL STATE publication also failed: '+str(exc))
    if error is not None:raise error
    need(completed and all(checks.values()),'TA_INITIAL_FINAL_STATE');return {'counts':counts,'initial_checkpoint':receipt,'initial_reference':read(receipt),'initial_state_sha256':before['model_state_sha256'],'initial_rng_sha256':before['RNG_sha256'],'initial':whole_score,'whole_TRAIN_logits':whole_logits,'state_invariants':state_ref,'whole_TRAIN_initialbaseline_qualified':True,'optimizer_updates':0,'old_checkpoint_loads':0,'legacy_factory_parity_performed':False,'cohort_capture_performed':False,'learning_qualified':False,'own_cold_full10_qualified':False,'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'}


def inspect(sha,admitted=False):
    bound=guard._native_v3_m5_technical_only_initial_bound_plan(sha);binding=bound['plan'];plan=read(binding);need(plan==build_plan(plan['metadata']['runtime'],plan['source_commit']),'TA_INITIAL_EXACT_PLAN');o.recovery_check_inputs(plan);pref=ref(o.POLICY);policy=read(pref);need(all(policy.get(k)is False for k in o.DEV_FLAGS),'TA_INITIAL_ALL6_FLAGS_CLOSED');require_gate(policy.get(STAGE),binding,admitted);need(not ROOT.exists()and not ROOT.is_symlink(),'TA_INITIAL_FRESH_ROOT');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    if admitted:snapshot(binding,pref)
    return plan,binding,pref,live


def bookends(plan,binding,pref,boots):
    observed=recovery.observe_boots();checks={'plan':lambda:ref(PLAN)==binding,'sources':lambda:all(ref(REPO/n)['sha256']==v for n,v in plan['source_owners'].items()),'inputs':lambda:all(ref(v['path'])==v for v in plan['inputs'].values())and snapshot(binding,pref)['sha256']==pref['sha256'],'policy':lambda:ref(o.POLICY)==pref,'boots':lambda:recovery.boot_matches(boots,observed),'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit']};book={};errors={}
    for name,check in checks.items():
        try:book[name]=bool(check())
        except BaseException as exc:book[name]=False;errors[name]={'type':type(exc).__name__,'message':str(exc)[:2400]}
    return book,{'claimed_boots':boots,'boot_observation':observed,'check_errors':errors}


def run(sha):
    execution=guard.require_native_v3_m5_technical_only_initial_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,True);root=ROOT;root.mkdir(exist_ok=False);boots={k:live[k]for k in('physical_windows_boot_id','wsl_boot_id')};started=time.monotonic();claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':NAME,'policy_at_claim':pref,'admitted_policy_snapshot':snapshot(binding,pref),'execution':execution,'boots':boots,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False});report=None;error=None
    def stop(*args):raise TimeoutError('TA_INITIAL_INTERNAL_WALL_OR_SIGNAL')
    handlers={sig:signal.getsignal(sig)for sig in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for sig in handlers:signal.signal(sig,stop)
    signal.setitimer(signal.ITIMER_REAL,plan['execution']['internal_seconds'])
    try:
        import torch
        from gx1.audit.native_future_state_m5_side_mean_fit216_v1 import checked_numpy_load
        def forbidden(*args,**kwargs):raise RuntimeError('TA_INITIAL_OPTIMIZATION_FORBIDDEN')
        torch.optim.Optimizer.__init__=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;allowed=payload_allowlist(plan,root);torch_load=torch.load;np_load=o.np.load;torch.load=lambda f,*a,**kw:cold.checked_checkpoint_load(torch_load,{str((root/'INITIAL.pt').resolve())},f,*a,**kw);o.np.load=lambda f,*a,**kw:checked_numpy_load(np_load,allowed,f,*a,**kw);audit_allowed=allowed|{str(Path(v['path']).resolve())for v in plan['inputs'].values()};sys.addaudithook(lambda e,a:o.development_io_audit(audit_allowed,e,a));o.recovery_check_inputs(plan,physical=True);report=physical(plan,binding,root,live);need(core.common.firewall_state()['denied_attempts']==0,'TA_INITIAL_ZERO_FIREWALL_DENIALS')
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);state_publication_error=None
        if error is not None and not(root/'STATE_INVARIANTS.json').exists():
            try:o.development_publish(root,'STATE_INVARIANTS.json',{'status':'FAILED_CONSUMED','counts':None,'before':None,'after':None,'state_unavailable':True,'error':error,'model_optimizer_modes_RNG_reloaded_as_cleanup':False})
            except BaseException as exc:state_publication_error=type(exc).__name__+':'+str(exc)
        book,evidence=bookends(plan,binding,pref,boots);error=error or(None if all(book.values())else'TA_INITIAL_BOOKEND_FAILED');extra={'state_invariants':ref(root/'STATE_INVARIANTS.json')}if(root/'STATE_INVARIANTS.json').is_file()else{};rr=o.development_publish(root,'RESULT.json',{'status':STATUS_COMPLETE if error is None else'FAILED_CONSUMED','plan':binding,'run_id':NAME,'claim':claim,'report':report,'error':error,'bookends':book,'bookend_evidence':evidence,'elapsed_seconds':time.monotonic()-started,'state_publication_error':state_publication_error,'optimizer_updates':0,'test_data_used':False,'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN',**extra});tr=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':rr,'remaining_invocations':0,'relaunch_allowed':False})
        for sig,handler in handlers.items():signal.signal(sig,handler)
    if error:raise RuntimeError(error)
    return {'result':rr,'terminal':tr}


def main():
    parser=argparse.ArgumentParser();parser.add_argument(FLAG,required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args();sha=args.v3_m5_technical_only_initial_plan_sha256;need(sys.argv[1:]==[FLAG,sha]+(['--preflight']if args.preflight else[]),'TA_INITIAL_EXACT_CLI')
    if args.preflight:
        guard.require_native_v3_m5_technical_only_initial_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,False);import torch;need(not torch.cuda.is_initialized(),'TA_INITIAL_PREFLIGHT_NO_CUDA');print(json.dumps({'status':STATUS_PREFLIGHT,'plan':binding,'policy':pref,'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':ROOT.exists()}))
    else:print(json.dumps(run(sha),sort_keys=True))


if __name__=='__main__':main()
