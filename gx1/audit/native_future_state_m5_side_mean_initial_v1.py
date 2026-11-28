"""One fresh candidate INITIAL; full TRAIN forwards and exact cohort gather only."""
from pathlib import Path
import argparse,copy,hashlib,io,json,signal,subprocess,sys,time
REPO=Path(__file__).resolve().parents[2]
if str(REPO)not in sys.path:sys.path.insert(0,str(REPO))
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
_FIREWALL=install_native_m5_direction_io_firewall()
from gx1.audit import native_future_state_m5_primary_side_mean_v1 as candidate
from gx1.audit import native_future_state_m5_shared_objective_gradient_v1 as prior
from gx1.audit import native_future_state_provider_hlc_initial_v1 as initial_owner
q=candidate.q;o=q.o;core=q.core;train=q.train;guard=q.guard;recovery=prior.recovery;need=q.need;read=o.read;ref=o.ref;E=o.E
NAME='NATIVE_V3_M5_SIDE_MEAN_INITIAL_20261128_001';STAGE=NAME.lower();PLAN=REPO/'configs/research'/(NAME+'.json');ROOT=Path('/home/andre2/GX1_RUNS')/NAME
SNAPSHOT=E/'V3_M5_SIDE_MEAN_INITIAL_ADMITTED_POLICY_20261128_001.json'
DESIGN={'path':str(E/'V3_M5_SIDE_MEAN_INITIAL_DESIGN_20261128_001.json'),'sha256':'cfe2c0b4a5b424a5b1e8eb3aa5f23ee1556b1850d354eb6cee0de05eef9264c4'}
SOURCE_QUALIFICATION={'path':str(E/'V3_M5_PRIMARY_SIDE_MEAN_SOURCE_QUALIFICATION_20261128_001.json'),'sha256':'63618c171cdfa0869887cfeb9210a8e63a6335ee18bb98b0063fc1970f0e5683'}
ANCHOR='f465f445d3c08d58d4be4ba499f05de4662dc4c8';SELF='gx1/audit/native_future_state_m5_side_mean_initial_v1.py';TEST='tests/test_native_m5_side_mean_initial_v1.py';GUARD_TEST='tests/test_native_m5_side_mean_initial_guard_v1.py'
PROFILE='gx1_v3_m5_side_mean_initial_trainer20g_v1';STATUS_PREFLIGHT='PREFLIGHT_V3_M5_SIDE_MEAN_INITIAL_METADATA_ONLY'
PREFIX='m5_side_mean_initial_';OUTPUT_KEYS=('activity_logits','side_logits');merge_inputs=prior.merge_inputs


def gate(binding,admitted=False):
    return {'status':'ADMITTED_EXACT_V3_M5_SIDE_MEAN_INITIAL'if admitted else'PREPARED_CLOSED_NOT_ADMITTED','plan':binding,'execution_authorized':admitted,'remaining_invocations':int(admitted),'relaunch_allowed':False,'training_authorized':False,'optimizer_authorized':False,'test_authorized':False,'spending_authorized':False}


def require_gate(value,binding,admitted=False):
    expected=gate(binding,admitted);need(type(value)is dict and type(value.get('remaining_invocations'))is int and all(type(value.get(k))is bool for k in('execution_authorized','relaunch_allowed','training_authorized','optimizer_authorized','test_authorized','spending_authorized'))and all(value.get(k)==v for k,v in expected.items()),'M5_SIDE_MEAN_INITIAL_TYPED_GATE');return value


def snapshot(binding,pref):
    sr=ref(SNAPSHOT);policy=read(sr);need(pref=={'path':str(o.POLICY),'sha256':sr['sha256']}and all(policy.get(k)is False for k in o.DEV_FLAGS),'M5_SIDE_MEAN_INITIAL_SNAPSHOT_ALL6_CLOSED');require_gate(policy.get(STAGE),binding,True);need(policy[STAGE].get('design')==DESIGN,'M5_SIDE_MEAN_INITIAL_SNAPSHOT_DESIGN');return sr


def operation_limits():
    return {'autograd_calls':0,'backbone_forwards':1385,'backward_calls':0,'checkpoint_loads':0,'checkpoint_prepublication_loads':1,'checkpoint_readbacks':1,'checkpoint_receipt_writes':1,'checkpoint_writes':1,'diagnostic_skips':0,'feature_cache_payload_loads':1,'logit_archive_readbacks':2,'logit_archive_writes':2,'model_constructions':1,'model_forwards':1385,'model_restores':0,'normalization_fits':0,'optimizer_constructions':0,'optimizer_steps':0,'prior_fits':0,'readout_forwards':1385,'skipped_batches':0,'target_archive_loads':1,'truth_fields_decoded':14,'full_TRAIN_rows_forwarded':354550,'cohort_rows_gathered':20727,'CONTROL_VAL_TEST_rows':0}


def final_metadata():
    value=candidate.candidate_metadata();design=read(DESIGN);qualified=read(SOURCE_QUALIFICATION)
    need(design['experiment_id']==NAME and design['stage']==STAGE and design['candidate_design']==candidate.DESIGN and design['candidate_source_qualification']==SOURCE_QUALIFICATION and design['original_plan']==value['original_producer']['plan'],'M5_SIDE_MEAN_INITIAL_DESIGN_BINDING')
    need(value['training_objective']=='M5_side_mean'and value['backbone_gradient_policy']is None and value['initial_reference']is None and qualified['candidate_model_contract']==value['model_contract']and qualified['candidate_training_objective_contract']==value['training_objective_contract'],'M5_SIDE_MEAN_INITIAL_QUALIFIED_CANDIDATE');return value


metadata=final_metadata


def build_plan(runtime,source_commit=None):
    value=final_metadata();design=read(DESIGN);head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();need(source_commit in(None,head)and runtime['source_commit']==head,'M5_SIDE_MEAN_INITIAL_FROZEN_SOURCE_RUNTIME');core.future_cuda_require_runtime(runtime);train.runtime_compatible({k:value['metadata']['runtime'][k]for k in('gpu','library_versions')},runtime)
    source=read(SOURCE_QUALIFICATION);need(len(source['source_owners'])==104,'M5_SIDE_MEAN_INITIAL_104_SOURCE_OWNERS');owners={}
    for name,digest in source['source_owners'].items():
        current=ref(REPO/name)['sha256'];need(name in o.GUARDS or current==digest,'M5_SIDE_MEAN_INITIAL_UNCHANGED_SOURCE:'+name);owners[name]=current
    owners.update({n:ref(REPO/n)['sha256']for n in(SELF,TEST,GUARD_TEST)});old={n:hashlib.sha256(subprocess.check_output(['git','show',ANCHOR+':'+n],cwd=REPO)).hexdigest()for n in o.GUARDS};bridge=guard.native_v3_m5_side_mean_initial_guard_source_bridge(old,producer_commit=ANCHOR)
    original=value['legacy_original'];extra={PREFIX+'design':DESIGN,PREFIX+'candidate_design':candidate.DESIGN,PREFIX+'candidate_source_qualification':SOURCE_QUALIFICATION,PREFIX+'original_plan':value['original_producer']['plan']};extra=merge_inputs(extra,{PREFIX+k:v for k,v in design.items()if type(v)is dict and set(v)=={'path','sha256'}});inputs=merge_inputs(original['inputs'],extra);roles=sorted(k for k,v in inputs.items()if Path(v['path']).suffix not in('.npz','.npy','.pt','.pth','.parquet','.safetensors','.pkl','.pickle','.joblib'));physical=copy.deepcopy(value['metadata']);physical['runtime']=copy.deepcopy(runtime)
    return {'schema_version':'gx1_native_v3_m5_side_mean_initial_plan_v1','stage':STAGE,'source_commit':head,'output_root':str(ROOT),'source_owners':owners,'source_reference_qualification':SOURCE_QUALIFICATION,'source_qualification':SOURCE_QUALIFICATION,'guard_source_bridge':bridge,'design':DESIGN,'metadata':{'candidate_design':candidate.DESIGN,'original_plan':value['original_producer']['plan'],'runtime':copy.deepcopy(runtime)},'physical_metadata':physical,'original_producer_plan':value['original_producer']['plan'],'recipe':copy.deepcopy(initial_owner.SEG_RECIPE),'training_recipe':value['recipe'],'schedule':value['schedule'],'model_contract':value['model_contract'],'training_objective':value['training_objective'],'training_objective_contract':value['training_objective_contract'],'legacy_prior_and_score_objective_contract':value['legacy_prior_and_score_objective_contract'],'physical_input_identity':value['physical_input_identity'],'backbone_gradient_policy':None,'initial_reference':None,'legacy_initial_reference':original['initial_reference'],'legacy_model_contract':original['model_contract'],'selection':original['selection'],'limits':operation_limits(),'inputs':inputs,'metadata_input_roles':roles,'payload_stat':{k:{'size':Path(v['path']).stat().st_size,'mtime_ns':Path(v['path']).stat().st_mtime_ns}for k,v in inputs.items()if k not in roles},'execution':copy.deepcopy(initial_owner.SEG_EXECUTION),'execution_profile':PROFILE,'scope':design['scope']}


def legacy_state_view(state,legacy_contract,candidate_contract):
    """Identity-only view; never mutate the candidate or import old parameters."""
    import torch
    expected={'future_state_model_sha256':(candidate_contract['contract_sha256'],legacy_contract['contract_sha256']),'readout.future_state_objective_sha256':(candidate_contract['objective_contract_sha256'],legacy_contract['objective_contract_sha256']),'readout.future_state_readout_sha256':(candidate_contract['readout']['contract_sha256'],legacy_contract['readout']['contract_sha256'])};view=dict(state)
    for name,(current,old)in expected.items():
        value=state.get(name);need(isinstance(value,torch.Tensor)and value.dtype==torch.uint8 and value.shape==(32,)and torch.equal(value.cpu(),torch.tensor(list(bytes.fromhex(current)),dtype=torch.uint8)),'M5_SIDE_MEAN_INITIAL_IDENTITY_ONLY_VIEW');view[name]=torch.tensor(list(bytes.fromhex(old)),dtype=torch.uint8)
    return view


def cohort_from_full(context,selection):
    """The existing V3 development mapping, over the single loaded full context."""
    clock=train.select_study_clock_rows({'provider':context['provider']});need(clock['manifest']==selection,'M5_SIDE_MEAN_INITIAL_EXACT_CLOCK_SELECTION');ranks=o.np.searchsorted(context['positions'],clock['selected_positions']);need(o.np.all(ranks<len(context['positions']))and o.np.array_equal(context['positions'][ranks],clock['selected_positions'])and core.digest(ranks)==selection['selected_ranks_sha256']and o.np.array_equal(context['truth']['issue_ns'][ranks],clock['selected_issue_ns'])and o.np.array_equal(context['source_rows'][ranks],clock['selected_source_rows']),'M5_SIDE_MEAN_INITIAL_COHORT_JOIN')
    truth=train.slice_provider_hlc_truth(context['truth'],ranks,target_contract=context['target_contract'],fold_upper_ns=train.UPPER);return {**context,'positions':clock['selected_positions'],'source_rows':clock['selected_source_rows'],'truth':truth},ranks


def capture_state(model):
    persistent=set(model.state_dict());return {'model_state_sha256':core.state_sha(model.state_dict()),'RNG_sha256':core.state_sha(core.training_rng()),'named_modes':{n:m.training for n,m in model.named_modules()},'nonpersistent_buffers_sha256':core.state_sha({n:b for n,b in model.named_buffers()if n not in persistent}),'nonpersistent_buffer_names':sorted(n for n,_ in model.named_buffers()if n not in persistent),'parameter_names_sha256':core.state_sha([n for n,_ in model.named_parameters()]),'grad_none':all(p.grad is None for p in model.parameters()),'optimizer_exists':False}


def require_same_state(before,after):
    checks={k:before[k]==after[k]for k in before};checks['grad_none']=before['grad_none']and after['grad_none'];need(all(checks.values()),'M5_SIDE_MEAN_INITIAL_IMMUTABLE_STATE');return checks


def forward_state_checks(model,before,persistent_keys,*,check_model=False):
    import torch
    flags={n:m.training for n,m in model.named_modules()};checks={'EVAL_no_grad':not torch.is_grad_enabled()and set(flags)==set(before['named_modes'])and all(type(v)is bool and v is False for v in flags.values()),'RNG_no_advance_before_owner_cleanup':core.state_sha(core.training_rng())==before['RNG_sha256'],'NP_buffers_before_owner_cleanup':core.state_sha({n:b for n,b in model.named_buffers()if n not in persistent_keys})==before['nonpersistent_buffers_sha256'],'grad_none':all(p.grad is None for p in model.parameters())}
    if check_model:checks['model_state_before_owner_cleanup']=core.state_sha(model.state_dict())==before['model_state_sha256']
    need(all(checks.values()),'M5_SIDE_MEAN_INITIAL_PRE_CLEANUP_FORWARD_STATE');return checks


def publish_initial(model,plan,binding,root,live,counts):
    import torch
    before=capture_state(model);state={k:v.detach().cpu().clone()for k,v in model.state_dict().items()};cp={'schema_version':'gx1_native_provider_hlc_fresh_initial_checkpoint_v1','plan':binding,'model_contract':plan['model_contract'],'input_binding':plan['physical_metadata']['input_binding'],'normalization':plan['physical_metadata']['normalization'],'prior':plan['physical_metadata']['prior'],'dataset':plan['physical_metadata']['dataset'],'target_contract':plan['physical_metadata']['target_contract'],'truth_sha256':plan['physical_metadata']['truth_sha256'],'seed':plan['recipe']['seed'],'runtime':live,'model_state':state,'model_state_sha256':core.state_sha(state),'rng_state':core.training_rng(),'training':model.training,'optimizer':None,'optimizer_updates':0,'training_objective':'M5_side_mean','physical_input_identity':plan['physical_input_identity'],'authority':'INITIAL_ONLY_NO_FIT_OR_RESUME_AUTHORITY'}
    memory=io.BytesIO();torch.save(cp,memory);raw=memory.getvalue();memory.close();checked=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True);counts['checkpoint_prepublication_loads']+=1;need(core.state_sha(checked)==core.state_sha(cp),'M5_SIDE_MEAN_INITIAL_PREPUBLICATION_FULL_TREE');del checked
    checkpoint=o.development_publish(root,'INITIAL.pt',raw);counts['checkpoint_writes']+=1;checked=torch.load(checkpoint['path'],map_location='cpu',weights_only=True);counts['checkpoint_readbacks']+=1;need(core.state_sha(checked)==core.state_sha(cp)and core.state_sha(checked['model_state'])==before['model_state_sha256']and core.state_sha(checked['rng_state'])==before['RNG_sha256'],'M5_SIDE_MEAN_INITIAL_DISK_FULL_TREE');del checked
    receipt={'schema_version':cp['schema_version'],'plan':binding,'checkpoint':checkpoint,'checkpoint_tree_sha256':core.state_sha(cp),'model_state_sha256':cp['model_state_sha256'],'rng_sha256':before['RNG_sha256'],'model_contract_sha256':plan['model_contract']['contract_sha256'],'target_contract_sha256':plan['physical_metadata']['target_contract']['contract_sha256'],'optimizer_updates':0,'initial_only':True,'training_objective':'M5_side_mean','physical_input_identity':plan['physical_input_identity']};result=o.development_publish(root,'INITIAL.json',receipt);counts['checkpoint_receipt_writes']+=1;require_same_state(before,capture_state(model));return result


def physical(plan,binding,root,live):
    import torch
    from gx1.contracts.market_state_ta_integrated_model_v1 import build_native_future_state_model
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.audit import native_all_tf_provider_hlc_review_v3 as review
    counts=dict.fromkeys(plan['limits'],0);context=o.adapter.load_context(plan['physical_metadata']);counts['feature_cache_payload_loads']=counts['target_archive_loads']=1;counts['truth_fields_decoded']=14;cohort,ranks=cohort_from_full(context,plan['selection']);original=read(plan['metadata']['original_plan'])['metadata']['original'];cohort_prior=objective.require_native_future_state_train_prior(read(original['inputs']['cohort_prior']),target_contract=context['target_contract']);spec=read(original['inputs']['cohort_spec']);review.validate_cohort_spec(spec)
    core.future_cuda_seed_and_runtime({'recipe':plan['recipe'],'metadata':{'runtime':live}});model=build_native_future_state_model(input_normalization=context['normalization'],input_binding=context['input_binding'],architecture=plan['physical_metadata']['architecture'],device=torch.device('cuda'),train_prior=context['prior'],target_contract=context['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean');counts['model_constructions']=1
    before=capture_state(model);need(model.research_objective==plan['model_contract']and model.training_objective=='M5_side_mean'and model.training is True and before['grad_none']and all(type(v)is bool and v is True for v in before['named_modes'].values())and len(before['named_modes'])==625 and len(before['nonpersistent_buffer_names'])==60,'M5_SIDE_MEAN_INITIAL_FRESH_MODEL');legacy=legacy_state_view(model.state_dict(),plan['legacy_model_contract'],plan['model_contract']);need(core.state_sha(legacy)==plan['legacy_initial_reference']['model_state_sha256']and before['RNG_sha256']==plan['legacy_initial_reference']['rng_sha256'],'M5_SIDE_MEAN_INITIAL_FACTORY_PARAMETERS_RNG');del legacy;require_same_state(before,capture_state(model))
    receipt=publish_initial(model,plan,binding,root,live,counts);persistent_keys=set(model.state_dict());captured={k:[]for k in OUTPUT_KEYS};forward_checks=[];completed=False;state_ref=None
    def counter(key):
        def hook(*_):counts[key]+=1;need(counts[key]<=plan['limits'][key],'M5_SIDE_MEAN_INITIAL_FORWARD_BOUND')
        return hook
    def capture(module,args,output):
        checks=forward_state_checks(model,before,persistent_keys,check_model=counts['model_forwards']==1385);forward_checks.append(checks)
        for key in OUTPUT_KEYS:captured[key].append(output[key].detach().cpu().numpy().copy())
    hooks=[model.register_forward_pre_hook(counter('model_forwards')),model.backbone.register_forward_pre_hook(counter('backbone_forwards')),model.readout.register_forward_pre_hook(counter('readout_forwards')),model.register_forward_hook(capture)]
    try:
        score=o.adapter.score_initial(model,context,batch_rows=256,device='cuda');after_eval=capture_state(model);eval_checks=require_same_state(before,after_eval);outputs={k:o.np.concatenate(v)for k,v in captured.items()};need(all(v.shape==(354550,5)and v.dtype==o.np.float32 and core.digest(v)==score['output_sha256'][k]for k,v in outputs.items())and len(forward_checks)==1385 and score['batches'][-1]['rows']==246 and score['initial_prior_exact']is True,'M5_SIDE_MEAN_INITIAL_FULL_ACTUAL_OUTPUTS');reference=objective.native_future_state_train_prior_logits(context['prior'],rows=354550,target_contract=context['target_contract']);need(all(core.digest(outputs[k])==core.digest(reference[k].numpy())for k in OUTPUT_KEYS),'M5_SIDE_MEAN_INITIAL_FULL_FACTORY_F32_BITS');del reference;score['initial_prior_bit_exact']=True;counts['full_TRAIN_rows_forwarded']=score['actual_NN_forward_rows']
        whole_spec=read(original['inputs']['whole_review_spec']);whole_review=review.review_outputs(context=context,outputs=outputs,spec=whole_spec,references=whole_spec['references'],expect_initial=True);whole_logits=o.development_logits(root,'WHOLE_TRAIN_INITIAL',context['truth']['issue_ns'],outputs,counts);selected={k:v[ranks].copy()for k,v in outputs.items()};counts['cohort_rows_gathered']=len(ranks);cpu={k:torch.from_numpy(v)for k,v in selected.items()};kwargs={'truth':cohort['truth'],'fold_upper_ns':train.UPPER,'target_contract':context['target_contract']};canonical=objective.native_future_state_score_sums(model_output=cpu,**kwargs);constants={}
        for name,p in [('factory',context['prior']),('cohort',cohort_prior)]:constants[name]=objective.native_future_state_score_sums(model_output=objective.native_future_state_train_prior_logits(p,rows=20727,target_contract=context['target_contract']),**kwargs)
        need(canonical==constants['factory'],'M5_SIDE_MEAN_INITIAL_COHORT_FACTORY_PARITY');panel=review.review_cohort_outputs(truth=cohort['truth'],outputs=selected,factory_prior=context['prior'],cohort_prior=cohort_prior,selected_positions=cohort['positions'],source_rows=cohort['source_rows'],selection_ref=original['inputs']['selection_ref'],spec=spec,phase='INITIAL',input_binding=context['input_binding'],normalization=context['normalization']);cohort_logits=o.development_logits(root,'COHORT_INITIAL',cohort['truth']['issue_ns'],selected,counts);cohort_score=o.development_publish(root,'COHORT_INITIAL_SCORE.json',{'phase':'INITIAL','rows':20727,'model_contract_sha256':plan['model_contract']['contract_sha256'],'training_objective':'M5_side_mean','numeric_scoring_objective_contract_sha256':canonical['contract_sha256'],'canonical_scores':canonical,'constant_scores':constants,'review':panel,'logits':cohort_logits,'truth_sha256':objective.native_future_state_truth_sha256(cohort['truth'],target_contract=context['target_contract']),'certificate':cohort['truth']['target_observation_certificate_ref'],'gathered_from_actual_full_TRAIN_outputs':True,'extra_NN_forwards':0,'selected_ranks_sha256':core.digest(ranks),'selection_ref':original['inputs']['selection_ref'],'legacy_statistical_spec':original['inputs']['cohort_spec']});whole_score=o.development_publish(root,'WHOLE_TRAIN_INITIAL_SCORE.json',{'phase':'INITIAL','training_objective':'M5_side_mean','model_contract_sha256':plan['model_contract']['contract_sha256'],'numeric_scoring_objective_contract_sha256':score['scores']['contract_sha256'],'logits':whole_logits,'review':whole_review,'legacy_statistical_spec':original['inputs']['whole_review_spec'],**score});need(counts==plan['limits']and torch.cuda.max_memory_reserved()<=plan['execution']['cuda_peak_reserved_bytes_max'],'M5_SIDE_MEAN_INITIAL_EXACT_COUNTS_VRAM');completed=True
    finally:
        for hook in hooks:hook.remove()
        final=capture_state(model);checks={k:before[k]==final[k]for k in before};checks.update(all_forward_checks=len(forward_checks)==1385 and all(all(x.values())for x in forward_checks),completed=completed);passed=all(checks.values());state_ref=o.development_publish(root,'STATE_INVARIANTS.json',{'status':'PASS'if passed else'FAILED_CONSUMED','before':before,'after':final,'checks':checks,'forward_checks':forward_checks,'counts':dict(counts),'legacy_identity_only_state_sha256':plan['legacy_initial_reference']['model_state_sha256'],'old_parameter_checkpoint_loads':0,'model_optimizer_reloaded_as_cleanup':False,'optimizer_constructions':0});need(passed,'M5_SIDE_MEAN_INITIAL_FINAL_STATE')
    return {'counts':counts,'initial_checkpoint':receipt,'initial_reference':read(receipt),'initial_state_sha256':before['model_state_sha256'],'initial_rng_sha256':before['RNG_sha256'],'whole_TRAIN_initialbaseline_qualified':True,'cohort_initialbaseline_qualified':True,'initial':whole_score,'cohort_initial':cohort_score,'whole_TRAIN_logits':whole_logits,'cohort_logits':cohort_logits,'state_invariants':state_ref,'factory_parameter_rng_parity_with_legacy_INITIAL':True,'identity_only_legacy_state_view':True,'optimizer_updates':0,'old_checkpoint_loads':0,'cohort_extra_NN_forwards':0,'own_cold_full10_qualified':False,'learning_qualified':False,'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'}


def payload_allowlist(plan,root):
    return {str(Path(plan['inputs'][key]['path']).resolve())for key in('feature_archive','target_arrays')}|{str((root/name).resolve())for name in('INITIAL.pt','WHOLE_TRAIN_INITIAL_LOGITS.npz','COHORT_INITIAL_LOGITS.npz')}


def inspect(sha,admitted=False):
    bound=guard._native_v3_m5_side_mean_initial_bound_plan(sha);binding=bound['plan'];plan=read(binding);need(plan==build_plan(plan['metadata']['runtime'],plan['source_commit']),'M5_SIDE_MEAN_INITIAL_EXACT_PLAN');o.recovery_check_inputs(plan);pref=ref(o.POLICY);policy=read(pref);need(all(policy.get(k)is False for k in o.DEV_FLAGS),'M5_SIDE_MEAN_INITIAL_ALL6_GLOBAL_FLAGS_CLOSED');require_gate(policy.get(STAGE),binding,admitted);need(not ROOT.exists()and not ROOT.is_symlink(),'M5_SIDE_MEAN_INITIAL_FRESH_ROOT');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    if admitted:snapshot(binding,pref)
    return plan,binding,pref,live


def bookends(plan,binding,pref,boots):
    observed=recovery.observe_boots();checks={'plan':lambda:ref(PLAN)==binding,'sources':lambda:all(ref(REPO/n)['sha256']==v for n,v in plan['source_owners'].items()),'inputs':lambda:all(ref(v['path'])==v for v in plan['inputs'].values())and snapshot(binding,pref)['sha256']==pref['sha256'],'policy':lambda:ref(o.POLICY)==pref,'boots':lambda:recovery.boot_matches(boots,observed),'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit']};book={};errors={}
    for name,check in checks.items():
        try:book[name]=bool(check())
        except BaseException as exc:book[name]=False;errors[name]={'type':type(exc).__name__,'message':str(exc)[:2400]}
    return book,{'claimed_boots':boots,'boot_observation':observed,'check_errors':errors}


def run(sha):
    execution=guard.require_native_v3_m5_side_mean_initial_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,True);root=ROOT;root.mkdir(exist_ok=False);boots={k:live[k]for k in('physical_windows_boot_id','wsl_boot_id')};started=time.monotonic();claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':NAME,'policy_at_claim':pref,'admitted_policy_snapshot':snapshot(binding,pref),'execution':execution,'boots':boots,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False});report=None;error=None
    def stop(*_):raise TimeoutError('M5_SIDE_MEAN_INITIAL_INTERNAL_WALL_OR_SIGNAL')
    handlers={sig:signal.getsignal(sig)for sig in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for sig in handlers:signal.signal(sig,stop)
    signal.setitimer(signal.ITIMER_REAL,plan['execution']['internal_seconds'])
    try:
        import torch
        def forbidden(*args,**kwargs):raise RuntimeError('M5_SIDE_MEAN_INITIAL_OPTIMIZATION_FORBIDDEN')
        torch.optim.Optimizer.__init__=forbidden;torch.Tensor.backward=forbidden;torch.autograd.grad=forbidden;allowed=payload_allowlist(plan,root);sys.addaudithook(lambda e,a:o.development_io_audit(allowed,e,a));o.recovery_check_inputs(plan,physical=True);report=physical(plan,binding,root,live);need(core.common.firewall_state()['denied_attempts']==0,'M5_SIDE_MEAN_INITIAL_ZERO_FIREWALL_DENIALS')
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);book,evidence=bookends(plan,binding,pref,boots);error=error or(None if all(book.values())else'M5_SIDE_MEAN_INITIAL_BOOKEND_FAILED');extra={'state_invariants':ref(root/'STATE_INVARIANTS.json')}if(root/'STATE_INVARIANTS.json').is_file()else{};rr=o.development_publish(root,'RESULT.json',{'status':'COMPLETE_V3_M5_SIDE_MEAN_INITIAL'if error is None else'FAILED_CONSUMED','plan':binding,'run_id':NAME,'claim':claim,'report':report,'error':error,'bookends':book,'bookend_evidence':evidence,'elapsed_seconds':time.monotonic()-started,'optimizer_updates':0,'test_data_used':False,'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN',**extra});tr=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':rr,'remaining_invocations':0,'relaunch_allowed':False})
        for sig,handler in handlers.items():signal.signal(sig,handler)
    if error:raise RuntimeError(error)
    return {'result':rr,'terminal':tr}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--v3-m5-side-mean-initial-plan-sha256',required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args();sha=args.v3_m5_side_mean_initial_plan_sha256;need(sys.argv[1:]==['--v3-m5-side-mean-initial-plan-sha256',sha]+(['--preflight']if args.preflight else[]),'M5_SIDE_MEAN_INITIAL_EXACT_CLI')
    if args.preflight:
        guard.require_native_v3_m5_side_mean_initial_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,False);import torch;need(not torch.cuda.is_initialized(),'M5_SIDE_MEAN_INITIAL_PREFLIGHT_NO_CUDA');print(json.dumps({'status':STATUS_PREFLIGHT,'plan':binding,'policy':pref,'physical_input_identity':plan['physical_input_identity'],'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':ROOT.exists()}))
    else:print(json.dumps(run(sha),sort_keys=True))

if __name__=='__main__':main()
