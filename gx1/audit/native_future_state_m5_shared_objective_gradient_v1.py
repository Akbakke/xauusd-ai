"""Frozen1080 six-observation native task-gradient diagnostic; no updates."""
from pathlib import Path
import argparse,copy,hashlib,json,math,signal,subprocess,sys,time
REPO=Path(__file__).resolve().parents[2]
if str(REPO)not in sys.path:sys.path.insert(0,str(REPO))
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
_FIREWALL=install_native_m5_direction_io_firewall()
from gx1.audit import native_future_state_frozen_block_attribution_v1 as prior
q=prior.q;o=prior.o;core=prior.core;train=prior.train;guard=prior.guard;recovery=prior.recovery;need=prior.need;read=prior.read;ref=prior.ref;E=o.E
NAME='NATIVE_V3_M5_SHARED_OBJECTIVE_GRADIENT_20261128_001';STAGE=NAME.lower();PLAN=REPO/'configs/research'/(NAME+'.json');ROOT=Path('/home/andre2/GX1_RUNS')/NAME
SNAPSHOT=E/'V3_M5_SHARED_OBJECTIVE_GRADIENT_ADMITTED_POLICY_20261128_001.json'
DESIGN={'path':str(E/'V3_M5_SHARED_OBJECTIVE_GRADIENT_DESIGN_20261128_001.json'),'sha256':'d4d22278a9848c770f8f2430cf80daa5de1d63364e31e1d4104b7820a06c040b'}
ANCHOR='75bd0315b4185ebe4e7c6d91e152d3dbfcea13a5';SELF='gx1/audit/native_future_state_m5_shared_objective_gradient_v1.py';TEST='tests/test_native_future_state_m5_shared_objective_gradient_v1.py';GUARD_TEST='tests/test_native_m5_shared_objective_gradient_guard_v1.py'
PROFILE='gx1_v3_m5_shared_objective_gradient_trainer20g_v1';STATUS_PREFLIGHT='PREFLIGHT_V3_M5_SHARED_OBJECTIVE_GRADIENT_METADATA_ONLY'
TASKS=tuple(task+'.'+tf for task in('activity','side')for tf in train.TF)
direction_gradient_parameter_groups=o.direction_gradient_parameter_groups
direction_gradient_pair_measures=o.direction_gradient_pair_measures
merge_inputs=prior.merge_inputs


def gate(binding,admitted=False):
    return {'status':'ADMITTED_EXACT_V3_M5_SHARED_OBJECTIVE_GRADIENT'if admitted else'PREPARED_CLOSED_NOT_ADMITTED','plan':binding,'execution_authorized':admitted,'remaining_invocations':int(admitted),'relaunch_allowed':False,'training_authorized':False,'test_authorized':False,'spending_authorized':False}


def require_gate(value,binding,admitted=False):
    expected=gate(binding,admitted);need(type(value)is dict and type(value.get('remaining_invocations'))is int and all(type(value.get(k))is bool for k in('execution_authorized','relaunch_allowed','training_authorized','test_authorized','spending_authorized'))and all(value.get(k)==v for k,v in expected.items()),'M5_SHARED_GRADIENT_TYPED_GATE');return value


def snapshot(binding,pref):
    sr=ref(SNAPSHOT);policy=read(sr);need(pref=={'path':str(o.POLICY),'sha256':sr['sha256']}and all(policy.get(k)is False for k in o.DEV_FLAGS),'M5_SHARED_GRADIENT_SNAPSHOT_ALL6_CLOSED');require_gate(policy.get(STAGE),binding,True);need(policy[STAGE].get('design')==DESIGN,'M5_SHARED_GRADIENT_SNAPSHOT_DESIGN');return sr


def operation_limits():
    return {'autograd_calls':60,'backbone_forwards':6,'backward_calls':0,'checkpoint_loads':1,'checkpoint_prepublication_loads':0,'checkpoint_readbacks':0,'checkpoint_receipt_writes':0,'checkpoint_writes':0,'diagnostic_skips':0,'feature_cache_payload_loads':1,'logit_archive_readbacks':0,'logit_archive_writes':0,'model_constructions':1,'model_forwards':6,'model_restores':1,'normalization_fits':0,'optimizer_constructions':1,'optimizer_steps':0,'prior_fits':0,'readout_forwards':6,'skipped_batches':0,'target_archive_loads':1,'authentic_checkpoint_prechecks':1,'gradient_observations':6}


def validate_panels(design,producer,observations):
    schedule=producer['schedule'];panels=design['panels'];order=[{'mode':mode,'original_take_index':i}for mode in('EVAL_GRAD','TRAIN_GRAD')for i in(216,323,430)];need(design['original_schedule_sha256']==schedule['contract_sha256']and design['observation_order']==order and [p['original_take_index']for p in panels]==[216,323,430],'M5_SHARED_GRADIENT_FIXED_PANEL_ORDER')
    for panel in panels:
        i=panel['original_take_index'];take=schedule['cohort_takes'][i];old=observations['reports'][i-216];known=design['known_panel_support_from_saved_training_observations'];need(panel['offset']==i-216 and panel['rows']==len(take)==96 and panel['take']==take and all(type(k)is int and 0<=k<20727 for k in take)and all(a<b for a,b in zip(take,take[1:]))and panel['cohort_take_state_sha256']==schedule['cohort_take_state_sha256_by_logical_batch'][i]and old['logical_index']==864+i-216 and old['A_b']==known['native_activity_denominator']==480 and [old['per_tf'][tf]['activity_known']for tf in train.TF]==known['activity_count_per_TF']and [old['per_tf'][tf]['side_known']for tf in train.TF]==known['side_counts_by_take'][str(i)],'M5_SHARED_GRADIENT_AUTHENTIC_PANEL_MEMBERSHIP_SUPPORT')
    flat=[i for p in panels for i in p['take']];need(len(flat)==len(set(flat))==288,'M5_SHARED_GRADIENT_DISJOINT_PANEL_ROWS');return panels


def final_metadata():
    design=read(DESIGN);bridge={**design,**{'producer1080_'+role:design['producer_'+role]for role in('plan','result','terminal','acceptance')}};parent,receipt,result,claim=prior.endpoint_metadata(bridge,1080);closed,producer,original,fr,original_receipt,identity=q.original_metadata();need(design['experiment_id']==NAME and design['stage']==STAGE and design['original_issue_mix_plan']==closed['plan']==parent['original_producer_plan']and parent['model_contract']==original['model_contract']and parent['recipe']==original['recipe']and parent['physical_input_identity']==identity,'M5_SHARED_GRADIENT_FRESH_OWN1080_IDENTITY');observations_ref=result['report']['observations'];observations=read(observations_ref);validate_panels(design,producer,observations)
    scores=copy.deepcopy(closed['value']['report']['scores']);scores['FINAL648']=parent['inputs']['observed_continuation_002_BASELINE648_score'];scores['FINAL864']=parent['inputs'][parent['input_prefix']+'baseline_score'];scores['FINAL1080']=result['report']['final_score'];need(core.state_sha(scores)==receipt['proof']['scores'],'M5_SHARED_GRADIENT_AUTHENTIC_SCORE_HISTORY');core.future_cuda_runtime_matches(parent['metadata']['runtime'],receipt['producer_runtime'])
    refs={'m5_shared_objective_gradient_design':DESIGN,'m5_shared_objective_gradient_original_plan':closed['plan'],'m5_shared_objective_gradient_parent_claim':result['claim'],'m5_shared_objective_gradient_parent_policy_snapshot':claim['admitted_policy_snapshot'],'m5_shared_objective_gradient_producer_observations':observations_ref};refs.update({'m5_shared_objective_gradient_'+k:v for k,v in design.items()if type(v)is dict and set(v)=={'path','sha256'}});return original,receipt,parent['metadata']['trajectory'],parent,scores,refs,identity


metadata=final_metadata


def build_plan(runtime,source_commit=None):
    original,receipt,trajectory,parent,scores,extra,identity=final_metadata();design=read(DESIGN);head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();need(source_commit in(None,head)and runtime['source_commit']==head,'M5_SHARED_GRADIENT_FROZEN_SOURCE_RUNTIME');core.future_cuda_require_runtime(runtime);train.runtime_compatible(trajectory['runtime_compatibility'],runtime);source=read(design['source_reference_plan']);owners={}
    for name,digest in source['source_owners'].items():
        current=ref(REPO/name)['sha256'];need(name in o.GUARDS or current==digest,'M5_SHARED_GRADIENT_UNCHANGED_SOURCE:'+name);owners[name]=current
    owners.update({n:ref(REPO/n)['sha256']for n in(SELF,TEST,GUARD_TEST)});old={n:hashlib.sha256(subprocess.check_output(['git','show',ANCHOR+':'+n],cwd=REPO)).hexdigest()for n in o.GUARDS};bridge=guard.native_v3_m5_shared_objective_gradient_guard_source_bridge(old,producer_commit=ANCHOR);inputs=merge_inputs(parent['inputs'],extra);roles=sorted(k for k,v in inputs.items()if Path(v['path']).suffix not in('.npz','.npy','.pt','.pth','.parquet','.safetensors','.pkl','.pickle','.joblib'))
    return {'schema_version':'gx1_native_v3_m5_shared_objective_gradient_plan_v1','stage':STAGE,'source_commit':head,'output_root':str(ROOT),'source_owners':owners,'source_reference_plan':design['source_reference_plan'],'guard_source_bridge':bridge,'design':DESIGN,'producer_plan':design['producer_plan'],'original_producer_plan':design['original_issue_mix_plan'],'authentic_final_receipt':design['authentic1080_receipt'],'authentic_final_checkpoint':receipt['checkpoint'],'metadata':{'parent_plan':design['producer_plan'],'original_plan':design['original_issue_mix_plan'],'receipt':receipt,'scores':scores,'runtime':copy.deepcopy(runtime)},'recipe':parent['recipe'],'model_contract':original['model_contract'],'physical_input_identity':identity,'backbone_gradient_policy':None,'original_schedule_sha256':design['original_schedule_sha256'],'panels':design['panels'],'observation_order':design['observation_order'],'known_panel_support_from_saved_training_observations':design['known_panel_support_from_saved_training_observations'],'limits':operation_limits(),'inputs':inputs,'metadata_input_roles':roles,'payload_stat':{k:{'size':Path(v['path']).stat().st_size,'mtime_ns':Path(v['path']).stat().st_mtime_ns}for k,v in inputs.items()if k not in roles},'execution':guard._native_v3_development_execution('warm'),'execution_profile':PROFILE,'scope':design['scope']}


def all_ten_from_gram(task_reports,pairs,group,coordinate_count,tensor_count):
    """F64 measurement/algebra envelope; not a native joint-backward error bound."""
    need(set(task_reports)==set(TASKS)and all(type(task_reports[t]['support'])is int and task_reports[t]['support']>=0 for t in TASKS)and type(coordinate_count)is int and coordinate_count>=0 and type(tensor_count)is int and tensor_count>=0,'M5_SHARED_GRADIENT_GRAM_AXIS');u=2.**-53;operations=coordinate_count+tensor_count+64;need(operations*u<.25,'M5_SHARED_GRADIENT_F64_REDUCTION_COUNT');gamma=operations*u/(1-operations*u);factor=gamma/(1-gamma);gram={t:{}for t in TASKS};error={t:{}for t in TASKS};unsupported=[t for t in TASKS if not task_reports[t]['support']]
    for t in TASKS:
        norm=task_reports[t]['shared_group_l2'][group];need(type(norm)in(int,float)and math.isfinite(norm)and norm>=0,'M5_SHARED_GRADIENT_FINITE_NORM');d=float(norm)*float(norm);need(math.isfinite(d)and(t not in unsupported or d==0.),'M5_SHARED_GRADIENT_UNSUPPORTED_ZERO_COMPONENT');gram[t][t]=d;error[t][t]=factor*d+8*math.ulp(d)
    need(len(pairs)==45,'M5_SHARED_GRADIENT_ALL45_PAIRS')
    for i,a in enumerate(TASKS):
        for b in TASKS[i+1:]:
            cell=pairs[a+'__'+b]
            if a in unsupported or b in unsupported:need(cell['status']=='UNKNOWN_TASK_SUPPORT','M5_SHARED_GRADIENT_UNKNOWN_PAIR_MASK');v=0.
            else:
                need(cell['status']=='SUPPORTED','M5_SHARED_GRADIENT_SUPPORTED_PAIR');raw=cell['raw_data_gradients'];need(raw['left_task']==a and raw['right_task']==b,'M5_SHARED_GRADIENT_PAIR_TASK_AXIS');v=float(raw['cross_dot'])
            need(math.isfinite(v),'M5_SHARED_GRADIENT_FINITE_DOT');cauchy=math.sqrt((gram[a][a]+error[a][a])*(gram[b][b]+error[b][b]));e=factor*cauchy+8*math.ulp(v);need(abs(v)<=cauchy+e,'M5_SHARED_GRADIENT_GRAM_CAUCHY');gram[a][b]=gram[b][a]=v;error[a][b]=error[b][a]=e
    def total(terms):
        value=math.fsum(c*v for c,v,e in terms);absolute=math.fsum(abs(c*v)for c,v,e in terms);margin=math.fsum(abs(c)*e for c,v,e in terms)+8*math.ulp(absolute);need(math.isfinite(value)and math.isfinite(margin),'M5_SHARED_GRADIENT_FINITE_GRAM_AGGREGATE');return value,margin
    target='side.M5';other8=[t for t in TASKS if t not in(target,'activity.M5')]
    def subset(names):
        dot,dm=total([(1.,gram[target][t],error[target][t])for t in names]);terms=[(1.,gram[t][t],error[t][t])for t in names]+[(2.,gram[a][b],error[a][b])for i,a in enumerate(names)for b in names[i+1:]];q,qm=total(terms);need(q>=-qm,'M5_SHARED_GRADIENT_GRAM_NEGATIVE_NORM_OUTSIDE_MARGIN');norm_ok=gram[target][target]>error[target][target]and q>qm;missing=target in unsupported or any(t in unsupported for t in names);status='UNKNOWN_TASK_SUPPORT'if missing else'UNKNOWN_ZERO_OR_CANCELLATION_NORM'if not norm_ok else'UNKNOWN_DOT_WITHIN_F64_MARGIN'if abs(dot)<=dm else'OPPOSES_M5_SIDE'if dot<0 else'ALIGNED_WITH_M5_SIDE';known=not status.startswith('UNKNOWN');return {'tasks':list(names),'m5_side_dot_sum':dot,'dot_F64_margin':dm,'sum_norm_squared':q,'norm_squared_F64_margin':qm,'sum_l2':math.sqrt(q)if norm_ok else None,'cosine':dot/math.sqrt(gram[target][target]*q)if known else None,'status':status,'raw_sum_opposes_M5_side':dot<0 if known else None}
    component,component_margin=total([(1.,gram[target][t],error[target][t])for t in other8]);return {'target_task':target,'task_order':list(TASKS),'gram':gram,'gram_F64_measurement_margin':error,'unsupported_tasks':unsupported,'m5_side_squared_norm':gram[target][target],'m5_side_dot_M5_activity':gram[target]['activity.M5'],'m5_side_dot_other_eight':component,'other_eight_dot_F64_margin':component_margin,'all_ten':subset(list(TASKS)),'other_eight':subset(other8),'other_nine':subset([t for t in TASKS if t!=target]),'precision':{'unit_roundoff_F64':u,'group_coordinate_count':coordinate_count,'group_parameter_tensor_count':tensor_count,'reduction_operation_envelope':operations,'gamma':gamma,'ULP_allowance_multiplier':8,'scope':'NativeF32 component products promoted toF64; coordinate/tensor-count reduction+Cauchy and sqrt-square/scalar ULP envelope. Excludes native-autograd error versus an unmeasured full-loss backward, dropout uncertainty and AdamW.','native_joint_backward_measured':False}}



def require_gradient_mode(modes,training,grad_enabled,equal_tf):
    need(type(training)is bool and grad_enabled is True and equal_tf is False and modes and all(type(v)is bool and v is training for v in modes.values()),'M5_SHARED_GRADIENT_ACTUAL_MODE_GRAD_EQUAL_TF');return True


def gradient_kernel(model,optimizer,packet,original,counts,training):
    import torch
    from gx1.contracts.market_state_ta_integrated_objective_v1 import native_future_state_loss
    named=tuple((n,p)for n,p in model.named_parameters()if p.requires_grad);parameters=tuple(p for _,p in named);groups,readout=direction_gradient_parameter_groups(named)
    require_gradient_mode({n:m.training for n,m in model.named_modules()},training,torch.is_grad_enabled(),False);need(all(p.grad is None for p in model.parameters()),'M5_SHARED_GRADIENT_ENABLED_EMPTY_GRAD');before_rng=core.state_sha(core.training_rng());output,_,_=core.future_cuda_forward(model,packet['features'],equal_tf=False);forward_rng=core.state_sha(core.training_rng());loss=native_future_state_loss(model_output=output,truth=packet['truth'],fold_upper_ns=train.UPPER,target_contract=original['metadata']['target_contract']);n=loss['count'];need(n>0,'DIRECTION_GRADIENT_ACTIVITY_SUPPORT')
    tasks=[(task,tf,j)for task in('activity','side')for j,tf in enumerate(train.TF)];derivatives=[];task_reports={}
    for i,(task,tf,j)in enumerate(tasks):
        term=loss['loss_sums'][task][j]/n;g=torch.autograd.grad(term,parameters,retain_graph=i<len(tasks)-1,allow_unused=True);cpu=tuple(None if x is None else x.detach().to('cpu',copy=True)for x in g);del g;counts['autograd_calls']+=1;support=int(loss['counts'][task][j]);need(support>0 or all(x is None or not bool(torch.count_nonzero(x))for x in cpu),'DIRECTION_GRADIENT_UNKNOWN_TASK_ZERO')
        derivatives.append(cpu);norms={key:core.shared_gradient_measures(tuple(cpu[k]for k in indices),(None,)*len(indices))['g5_l2']for key,indices in groups.items()};head={}
        for name,index in readout.items():
            value=cpu[index];head[name]={'gradient_l2':0. if value is None else float(value.double().square().sum().sqrt()),'unused':value is None}
            if name.endswith('.bias')and value is not None:need(value.numel()==1,'DIRECTION_GRADIENT_SCALAR_BIAS');head[name]['signed_gradient']=float(value.item())
        task_reports[task+'.'+tf]={'support':support,'status':'SUPPORTED'if support else'UNKNOWN_NO_OBSERVED_TASK_SUPPORT','loss_sum':float(loss['loss_sums'][task][j].detach()),'original_denominator':n,'shared_group_l2':norms,'readout':head}
    pairwise={}
    for group,indices in groups.items():
        cells={}
        for i,(ta,tfa,_)in enumerate(tasks):
            left=ta+'.'+tfa
            for j in range(i+1,len(tasks)):
                tb,tfb,_=tasks[j];right=tb+'.'+tfb
                cells[left+'__'+right]={'status':'UNKNOWN_TASK_SUPPORT'}if not task_reports[left]['support']or not task_reports[right]['support']else{'status':'SUPPORTED','raw_data_gradients':direction_gradient_pair_measures(tuple(derivatives[i][k]for k in indices),tuple(derivatives[j][k]for k in indices),left,right)}
        pairwise[group]=cells
    need(all(x is None or x.dtype==torch.float32 for derivative in derivatives for x in derivative),'M5_SHARED_GRADIENT_NATIVE_F32_COMPONENTS');require_gradient_mode({n:m.training for n,m in model.named_modules()},training,torch.is_grad_enabled(),False);after_rng=core.state_sha(core.training_rng());need(after_rng==forward_rng,'M5_SHARED_GRADIENT_AUTOGRAD_INTRODUCED_RNG_DRAW');scalar_counts={group:sum(parameters[k].numel()for k in indices)for group,indices in groups.items()};tensor_counts={group:len(indices)for group,indices in groups.items()};joint={group:all_ten_from_gram(task_reports,pairwise[group],group,scalar_counts[group],tensor_counts[group])for group in groups}
    return {'denominator_known_activity_cells':n,'support':{k:v.detach().cpu().tolist()for k,v in loss['counts'].items()},'per_task':task_reports,'shared_group_pairwise':pairwise,'ALL_TEN_Gram_derived':joint,'parameter_names_sha256':core.state_sha([name for name,_ in named]),'group_parameter_tensor_counts':tensor_counts,'group_parameter_scalar_counts':scalar_counts,'RNG_before_forward_sha256':before_rng,'RNG_after_forward_sha256':forward_rng,'RNG_after_autograd_sha256':after_rng,'autograd_extra_RNG_draws':False,'model_training':training,'equal_tf':False,'grad_enabled':True,'scope':'Local nativeF32 separately computed component gradients/Gram algebra; not nativejointbackward, AdamW, historicalcause, featureutility or optimalweights.'}


def require_immutable(before,after,expected,np_sha):
    keys=set(expected)-{'rng_state','training'};checks={k:before['proof'][k]==after['proof'][k]==expected[k]for k in keys};checks.update(named_modes_unchanged=before['modes']==after['modes'],grad_none=before['grad_none']and after['grad_none'],nonpersistent_buffers=before['nonpersistent_buffers_sha256']==after['nonpersistent_buffers_sha256']==np_sha);need(all(checks.values()),'M5_SHARED_GRADIENT_PRECLEANUP_IMMUTABLE_MUTATION');return checks


def require_observation_state(before,after,expected,np_sha,training,kernel):
    checks=require_immutable(before,after,expected,np_sha);checks.update(kernel_mode_scope=kernel['model_training']is training and kernel['equal_tf']is False and kernel['grad_enabled']is True,actual_declared_modes=all(type(v)is bool and v is training for v in before['modes'].values()),forward_RNG_binding=before['proof']['rng_state']==kernel['RNG_before_forward_sha256']and after['proof']['rng_state']==kernel['RNG_after_forward_sha256']==kernel['RNG_after_autograd_sha256'],declared_RNG_effect=(before['proof']['rng_state']!=after['proof']['rng_state'])if training else(before['proof']['rng_state']==after['proof']['rng_state']));need(all(checks.values()),'M5_SHARED_GRADIENT_MODE_OR_RNG_CONTRACT');return checks



def precleanup_checks(state,expected,np_sha,original_modes,training,previous_rng,invariants):
    checks={k:state['proof'][k]==expected[k]for k in set(expected)-{'rng_state','training'}};checks.update(grad_none=state['grad_none'],module_inventory=set(state['modes'])==set(original_modes),declared_named_modes=all(type(v)is bool and v is training for v in state['modes'].values()),nonpersistent_buffers=state['nonpersistent_buffers_sha256']==np_sha,RNG_matches_last_verified_observation=state['proof']['rng_state']==previous_rng,all_six_observation_checks_pass=len(invariants)==6 and all(x.get('checks')and all(x['checks'].values())for x in invariants));return checks


def panel_coverage(packet,original):
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _native_future_state_truth
    truth=packet['truth'];masks=_native_future_state_truth(truth,rows=len(truth['issue_ns']),fold_upper_ns=train.UPPER,target_contract=original['metadata']['target_contract']);years=lambda x:x.astype('datetime64[ns]').astype('datetime64[Y]').astype(o.np.int64)+1970
    def counts(y,take):return {str(int(k)):int(((y==k)&take).sum())for k in o.np.unique(y[take])}
    issue=years(truth['issue_ns']);allrows=o.np.ones(len(issue),o.np.bool_);cells={}
    for j,tf in enumerate(train.TF):
        target=years(truth['target_start_ns'][:,j]);present=truth['target_present'][:,j];cells[tf]={'present_target_years':counts(target,present),'absent_target_rows':int((~present).sum()),'activity_known_target_years':counts(target,masks['activity'][:,j]),'side_known_target_years':counts(target,masks['side'][:,j]),'unknown_side_rows':int((~masks['side'][:,j]).sum())}
    return {'issue_years':counts(issue,allrows),'target_years_by_TF':cells,'issue_ns_sha256':core.digest(truth['issue_ns']),'rows':len(issue)}


def physical(plan,binding,root,live):
    import torch
    from gx1.contracts.market_state_ta_integrated_model_v1 import build_native_future_state_model
    producer=read(plan['metadata']['original_plan']);original=producer['metadata']['original'];parent=read(plan['metadata']['parent_plan']);receipt=plan['metadata']['receipt'];trajectory=parent['metadata']['trajectory'];counts=dict.fromkeys(plan['limits'],0);context=o.development_nn_context(original);counts['feature_cache_payload_loads']=counts['target_archive_loads']=1;stream=o.issue_mix_actual_stream(context,producer);need(stream==read(plan['inputs']['observed_continuation_producer_stream_binding']),'M5_SHARED_GRADIENT_ORIGINAL_STREAM');core.future_cuda_seed_and_runtime({'recipe':original['recipe'],'metadata':{'runtime':live}})
    model=build_native_future_state_model(input_normalization=context['normalization'],input_binding=context['input_binding'],architecture=original['metadata']['architecture'],device=torch.device('cuda'),train_prior=context['prior'],target_contract=context['target_contract'],backbone_gradient_policy=None);counts['model_constructions']=1;need(model.research_objective==original['model_contract']and core.state_sha(model.state_dict())==original['initial_reference']['model_state_sha256']and core.state_sha(core.training_rng())==original['initial_reference']['rng_sha256'],'M5_SHARED_GRADIENT_FACTORY_FUNCTION_RNG');optimizer=torch.optim.AdamW(model.parameters(),**original['recipe']['optimizer']);counts['optimizer_constructions']=1;need(not optimizer.state,'M5_SHARED_GRADIENT_FRESH_OPTIMIZER');cpref=plan['authentic_final_checkpoint'];need(cpref==receipt['checkpoint']and ref(cpref['path'])==cpref,'M5_SHARED_GRADIENT_GENUINE_CP_SHA');cp=torch.load(cpref['path'],map_location='cpu',weights_only=True);counts['checkpoint_loads']=1
    need(cp['producer']=={'original_plan':plan['producer_plan'],'lane':'continuation','runtime':receipt['producer_runtime']}and cp['scores']==plan['metadata']['scores']and train.checkpoint_proof(cp)==receipt['proof'],'M5_SHARED_GRADIENT_FULL10_BEFORE_COPY');counts['authentic_checkpoint_prechecks']=1;train.strict_restore(model,optimizer,cp,trajectory=trajectory,original_plan_ref=plan['producer_plan'],expected_cursor=1080,current_runtime=live,expected_state_proof=receipt['proof']);counts['model_restores']=1;steps=copy.deepcopy(cp['steps']);scores=copy.deepcopy(cp['scores']);del cp
    def proof():return train.checkpoint_proof(train.make_checkpoint(model,optimizer,trajectory=trajectory,original_plan_ref=plan['producer_plan'],lane='diagnostic',cursor=1080,steps=steps,scores=scores,producer_runtime=live))
    persistent_keys=set(model.state_dict());original_modes={n:m.training for n,m in model.named_modules()};np_names=sorted(n for n,_ in model.named_buffers()if n not in persistent_keys);np_sha=core.state_sha({n:b for n,b in model.named_buffers()if n in np_names});rng=core.training_rng();rng_sha=core.state_sha(rng);need(proof()==receipt['proof']and len(original_modes)==625 and len(np_names)==60 and all(p.grad is None for p in model.parameters()),'M5_SHARED_GRADIENT_AUTHENTIC_FULL10_MODES_BUFFERS');reports=[];invariants=[];complete=False;final_proof=None;state_ref=None;previous_rng=rng_sha;training=model.training
    def capture():return {'proof':proof(),'modes':{n:m.training for n,m in model.named_modules()},'grad_none':all(p.grad is None for p in model.parameters()),'nonpersistent_buffers_sha256':core.state_sha({n:b for n,b in model.named_buffers()if n not in persistent_keys})}
    def counter(key):
        def hook(*_):counts[key]+=1;need(counts[key]<=plan['limits'][key],'M5_SHARED_GRADIENT_FORWARD_BOUND')
        return hook
    hooks=[model.register_forward_pre_hook(counter('model_forwards')),model.backbone.register_forward_pre_hook(counter('backbone_forwards')),model.readout.register_forward_pre_hook(counter('readout_forwards'))]
    try:
        for spec in plan['observation_order']:
            training=spec['mode']=='TRAIN_GRAD';model.train(training);take=o.np.asarray(producer['schedule']['cohort_takes'][spec['original_take_index']],dtype=o.np.int64);packet=o.adapter.packet(context,take);coverage=panel_coverage(packet,original);before=capture();need(set(before['modes'])==set(original_modes)and before['proof']['rng_state']==previous_rng,'M5_SHARED_GRADIENT_SEQUENTIAL_RNG');kernel=None
            try:
                with torch.enable_grad():kernel=gradient_kernel(model,optimizer,packet,original,counts,training)
            finally:
                after=capture();entry={'observation':spec,'before':before,'after':after};invariants.append(entry);entry['immutable_checks']=require_immutable(before,after,receipt['proof'],np_sha)
            entry['checks']=require_observation_state(before,after,receipt['proof'],np_sha,training,kernel);known=plan['known_panel_support_from_saved_training_observations'];need(kernel['denominator_known_activity_cells']==known['native_activity_denominator']and kernel['support']['activity']==known['activity_count_per_TF']and kernel['support']['side']==known['side_counts_by_take'][str(spec['original_take_index'])],'M5_SHARED_GRADIENT_ACTUAL_PANEL_SUPPORT');previous_rng=after['proof']['rng_state'];counts['gradient_observations']+=1;report=o.development_publish(root,spec['mode']+'_TAKE'+str(spec['original_take_index'])+'.json',{'observation':spec,'source_issue_truth_binding':o.issue_mix_step_binding(producer['schedule'],stream,spec['original_take_index']),'coverage':coverage,'gradient_report':kernel,'state_checks':entry['checks'],'diagnostic_only':True,'new_predictor':False,'one_TRAIN_realization_per_panel':True,'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'});reports.append({'observation':spec,'report':report})
        need(counts==plan['limits']and len(reports)==6 and torch.cuda.max_memory_reserved()<=plan['execution']['cuda_peak_reserved_bytes_max'],'M5_SHARED_GRADIENT_EXACT_COUNTS_VRAM');complete=True
    finally:
        precleanup=capture();observed=precleanup_checks(precleanup,receipt['proof'],np_sha,original_modes,training,previous_rng,invariants)
        for hook in hooks:hook.remove()
        cleanup_performed=complete and all(observed.values())
        if cleanup_performed:
            for name,module in model.named_modules():
                if name in original_modes:module.training=original_modes[name]
            core.restore_training_rng(rng)
        final=capture();final_proof=final['proof'];final_checks={'authentic_full10':final_proof==receipt['proof'],'original_named_modes':final['modes']==original_modes,'original_nonpersistent_buffers':final['nonpersistent_buffers_sha256']==np_sha,'grad_none':final['grad_none'],'authentic_RNG':final_proof['rng_state']==rng_sha,'cleanup_after_all_checks':cleanup_performed};restored=complete and all(observed.values())and all(final_checks.values());state_ref=o.development_publish(root,'STATE_INVARIANTS.json',{'status':'PASS'if restored else'FAILED_CONSUMED','counts':dict(counts),'observations':invariants,'precleanup':precleanup,'precleanup_immutable_checks':observed,'final':final,'final_full10_proof':final_proof,'final_restore_all_checks_pass':restored,'final_restore_checks':final_checks,'all10_semantic_proofs_unchanged':final_proof==receipt['proof'],'original_named_modes':original_modes,'nonpersistent_buffer_names':np_names,'original_nonpersistent_buffers_sha256':np_sha,'original_RNG_sha256':rng_sha,'cleanup_performed_only_after_immutable_checks':cleanup_performed,'only_named_modes_and_full_RNG_restored':cleanup_performed,'model_optimizer_checkpoint_reloaded_as_cleanup':False,'completed_observations':reports});need(restored,'M5_SHARED_GRADIENT_PRECLEANUP_OR_FINAL_STATE')
    return {'observations':reports,'counts':counts,'state_invariants':state_ref,'final_state_proof':final_proof,'all10_semantic_proofs_unchanged':True,'authentic_final_receipt':plan['authentic_final_receipt'],'optimizer_updates':0,'new_checkpoint_writes':0,'new_joint_gradient_calls':0,'diagnostic_only':True,'new_predictor':False,'one_TRAIN_realization_per_panel':True,'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'}


def payload_allowlist(plan,root):return {str(Path(v['path']).resolve())for v in plan['inputs'].values()if Path(v['path']).suffix in('.npz','.npy','.pt','.pth','.parquet','.safetensors','.pkl','.pickle','.joblib')}

def inspect(sha,admitted=False):
    bound=guard._native_v3_m5_shared_objective_gradient_bound_plan(sha);binding=bound['plan'];plan=read(binding);need(plan==build_plan(plan['metadata']['runtime'],plan['source_commit']),'M5_SHARED_OBJECTIVE_GRADIENT_EXACT_PLAN');o.recovery_check_inputs(plan);pref=ref(o.POLICY);policy=read(pref);need(all(policy.get(k)is False for k in o.DEV_FLAGS),'M5_SHARED_OBJECTIVE_GRADIENT_ALL6_GLOBAL_FLAGS_CLOSED');require_gate(policy.get(STAGE),binding,admitted);live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    if admitted:snapshot(binding,pref)
    return plan,binding,pref,live


def bookends(plan,binding,pref,boots):
    observed=recovery.observe_boots();checks={'plan':lambda:ref(PLAN)==binding,'sources':lambda:all(ref(REPO/n)['sha256']==v for n,v in plan['source_owners'].items()),'inputs':lambda:all(ref(v['path'])==v for v in plan['inputs'].values())and snapshot(binding,pref)['sha256']==pref['sha256'],'policy':lambda:ref(o.POLICY)==pref,'boots':lambda:recovery.boot_matches(boots,observed),'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit']};book={};errors={}
    for name,check in checks.items():
        try:book[name]=bool(check())
        except BaseException as exc:book[name]=False;errors[name]={'type':type(exc).__name__,'message':str(exc)[:2400]}
    return book,{'claimed_boots':boots,'boot_observation':observed,'check_errors':errors}


def run(sha):
    execution=guard.require_native_v3_m5_shared_objective_gradient_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,True);root=ROOT;root.mkdir(exist_ok=False);boots={k:live[k]for k in('physical_windows_boot_id','wsl_boot_id')};started=time.monotonic();claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':NAME,'policy_at_claim':pref,'admitted_policy_snapshot':snapshot(binding,pref),'execution':execution,'boots':boots,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False});report=None;error=None
    def stop(*_):raise TimeoutError('M5_SHARED_OBJECTIVE_GRADIENT_INTERNAL_WALL_OR_SIGNAL')
    handlers={sig:signal.getsignal(sig)for sig in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for sig in handlers:signal.signal(sig,stop)
    signal.setitimer(signal.ITIMER_REAL,plan['execution']['internal_seconds'])
    try:
        allowed=payload_allowlist(plan,root);sys.addaudithook(lambda e,a:o.development_io_audit(allowed,e,a));o.recovery_check_inputs(plan,physical=True);report=physical(plan,binding,root,live);need(core.common.firewall_state()['denied_attempts']==0,'M5_SHARED_OBJECTIVE_GRADIENT_ZERO_FIREWALL_DENIALS')
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);book,evidence=bookends(plan,binding,pref,boots);error=error or(None if all(book.values())else'M5_SHARED_OBJECTIVE_GRADIENT_BOOKEND_FAILED');extra={'state_invariants':ref(root/'STATE_INVARIANTS.json')}if(root/'STATE_INVARIANTS.json').is_file()else{};rr=o.development_publish(root,'RESULT.json',{'status':'COMPLETE_V3_M5_SHARED_OBJECTIVE_GRADIENT'if error is None else'FAILED_CONSUMED','plan':binding,'run_id':NAME,'claim':claim,'report':report,'error':error,'bookends':book,'bookend_evidence':evidence,'elapsed_seconds':time.monotonic()-started,'diagnostic_only':True,'new_predictor':False,'optimizer_updates':0,'new_checkpoint_writes':0,'test_data_used':False,'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN',**extra});tr=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':rr,'remaining_invocations':0,'relaunch_allowed':False})
        for sig,handler in handlers.items():signal.signal(sig,handler)
    if error:raise RuntimeError(error)
    return {'result':rr,'terminal':tr}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--v3-m5-shared-objective-gradient-plan-sha256',required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args();sha=args.v3_m5_shared_objective_gradient_plan_sha256;need(sys.argv[1:]==['--v3-m5-shared-objective-gradient-plan-sha256',sha]+(['--preflight']if args.preflight else[]),'M5_SHARED_OBJECTIVE_GRADIENT_EXACT_CLI')
    if args.preflight:
        guard.require_native_v3_m5_shared_objective_gradient_execution(plan_sha256=sha);plan,binding,pref,live=inspect(sha,False);import torch;need(not torch.cuda.is_initialized(),'M5_SHARED_OBJECTIVE_GRADIENT_PREFLIGHT_NO_CUDA');print(json.dumps({'status':STATUS_PREFLIGHT,'plan':binding,'policy':pref,'physical_input_identity':plan['physical_input_identity'],'models':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':ROOT.exists()}))
    else:print(json.dumps(run(sha),sort_keys=True))

if __name__=='__main__':main()
