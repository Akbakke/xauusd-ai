"""One source-bound, evaluation-only readout of three immutable campaign checkpoints."""
from pathlib import Path
import argparse,copy,hashlib,json,signal,subprocess,sys,time
import numpy as np
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
if __name__=='__main__':install_native_m5_direction_io_firewall()
from gx1.audit import native_future_state_m5_side_mean_campaign_v1 as campaign
from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
core=campaign.core;o=campaign.o;cold=campaign.cold;train=engine.train;need=campaign.need
read=o.read;ref=o.ref;REPO=campaign.REPO
E=Path('/home/andre2/GX1_RUNS/GX1_NATIVE_TA_ACCURACY_BIAS_PREPARATION_20261130_001')
DESIGN={'path':str(E/'SOURCE_DESIGN.json'),'sha256':'f4addbf1751a19a535dddfb7f3ac01060f81141e96af8ec7e29715a8c2d42698'}
RUN_ID='NATIVE_TA_ACCURACY_BIAS_EVALUATION_20261130_001'
FLAGS=('--accuracy-bias-plan-json','--accuracy-bias-plan-sha256')
LABELS=('BEST2','EPOCH4','EPOCH5')
ARCHIVES=('BEST2_TRAIN_LOGITS.npz','BEST2_VAL_LOGITS.npz','EPOCH4_VAL_LOGITS.npz','EPOCH5_VAL_LOGITS.npz')
NEW_OWNERS={'gx1/audit/native_future_state_accuracy_bias_evaluation_v1.py','tests/test_native_future_state_accuracy_bias_evaluation_v1.py',
 'tests/test_native_accuracy_bias_evaluation_guard_v1.py','gx1/audit/native_future_state_accuracy_bias_metrics_v1.py','tests/test_native_future_state_accuracy_bias_metrics_v1.py'}
ZERO_TRAPS={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'}


def operational_source_bridge():
    from gx1.contracts.gx1_capped_execution_v1 import native_ta_accuracy_bias_evaluation_guard_source_bridge
    d=read(DESIGN)
    return native_ta_accuracy_bias_evaluation_guard_source_bridge({n:b['sha256']for n,b in d['before_source'].items()})


def source_qualification(binding):
    d=read(DESIGN);prior=read(d['previous_source_qualification']);q=read(binding)
    need(binding['path']==str(E/'SOURCE_QUALIFICATION.json')and q.get('schema_version')=='gx1_native_ta_accuracy_bias_source_qualification_v1'
        and q.get('status')=='PASS_SOURCE_ONLY'and q.get('source_design')==DESIGN
        and q.get('previous_source_qualification')==d['previous_source_qualification'],'ACCURACY_SOURCE_QUALIFICATION')
    need(set(q['source_owners'])==set(prior['source_owners'])|NEW_OWNERS,'ACCURACY_EXACT_SOURCE_INVENTORY')
    need(set(d['before_source'])=={'scripts/gx1_capped_run.sh','gx1/contracts/gx1_capped_execution_v1.py'},'ACCURACY_OPERATIONAL_SCOPE')
    for name,digest in prior['source_owners'].items():
        if name in d['before_source']:
            b=d['before_source'][name];need(ref(b['path'])==b and b['sha256']==digest,'ACCURACY_AUTHENTIC_BEFORE')
        else:need(q['source_owners'][name]==digest,'ACCURACY_UNCHANGED_QUALIFIED_SOURCE:'+name)
    for name,digest in q['source_owners'].items():
        p=REPO/name
        need(type(name)is str and not Path(name).is_absolute()and '..'not in Path(name).parts and p.is_file()
            and not p.is_symlink()and p.resolve()==p and ref(p)['sha256']==digest,'ACCURACY_CURRENT_SOURCE:'+name)
    need(q.get('operational_source_bridge')==operational_source_bridge(),'ACCURACY_EXACT_OPERATIONAL_BRIDGE')
    t=q.get('focused_tests',{});need(type(t.get('passed'))is int and t['passed']>0 and t.get('failed')==0
        and t.get('exit_code')==0 and t.get('receipts'),'ACCURACY_FOCUSED_TESTS')
    for b in t['receipts']:need(ref(b['path'])==b,'ACCURACY_TEST_RECEIPT')
    z=q.get('forbidden_attempt_counts',{});need(set(z)==ZERO_TRAPS and all(type(v)is int and v==0 for v in z.values()),'ACCURACY_PURE_METADATA_PROOF')
    return d,q


def checkpoint_metadata(d,policy):
    old=read(d['campaign_source_design']);base=read(old['parent_MAIN_plan']);result={};origin=None
    for label,epoch in zip(LABELS,(2,4,5)):
        b=d['checkpoints'][label];v=engine.require_campaign_checkpoint_envelope(b,initial_score=base['initial_score'])
        envelope=v['envelope'];producer=read(envelope['execution_plan']);root=Path(v['checkpoint']['path']).parent
        claim_ref=ref(root/'CLAIM.json');claim=read(claim_ref);rr=ref(root/'RESULT.json');tr=ref(root/'TERMINAL.json');r=read(rr);t=read(tr)
        need(root==Path(producer['output_root'])and root.parent==Path('/home/andre2/GX1_RUNS')
            and b['path']==str(root/('EPOCH%03d_COMPLETE_CAMPAIGN.json'%epoch))
            and claim['plan']==envelope['execution_plan']==r['plan']==t['plan']
            and r['claim']==t['claim']==claim_ref and t['result']==rr
            and r['status']=='COMPLETE_CURRENT_TA_CAMPAIGN_SEGMENT'and r['error']is None
            and t['status']=='COMPLETE'and type(t['exit_code'])is int and t['exit_code']==0
            and t['remaining_invocations']==0 and t['relaunch_allowed']is False,'ACCURACY_AUTHENTIC_COMPLETE_PRODUCER')
        core.future_cpu_parent_stopped(claim['process_identity'])
        need(set(r['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(x is True for x in r['bookends'].values())
            and type(r['firewall_denied_attempts'])is int and r['firewall_denied_attempts']==0 and r['test_data_used']is False,'ACCURACY_PRODUCER_CLEAN_BOOKENDS')
        g=policy[producer['stage']];a=read(g['acceptance'])
        need(g['status']=='CLOSED_CONSUMED_COMPLETE'and g['remaining_invocations']==0
            and all(g.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','development_VAL_authorized','relaunch_allowed'))
            and a['status']=='PASS'and a['plan']==envelope['execution_plan']and a['claim']==claim_ref and a['result']==rr and a['terminal']==tr
            and a['hardware']['accepted']is True and a['hardware']['stop_or_fatal']is False,'ACCURACY_CLOSED_ACCEPTED_PRODUCER')
        need(v['state']['campaign_id']==campaign.CAMPAIGN and v['state']['qualification_only']is False
            and v['state']['completed_epochs']==epoch and v['state']['global_optimizer_updates']==epoch*3694
            and v['state']['phase']==('EARLY_STOP'if epoch==5 else'EPOCH_COMPLETE')
            and producer['model_contract']==old['model_contract'],'ACCURACY_ORIGINAL_CHECKPOINT_SCOPE')
        original=read(envelope['original_plan']);trajectory=original['metadata']['trajectory']
        need(producer['metadata']['trajectory']==trajectory and v['generic_receipt']['trajectory_sha256']==trajectory['contract_sha256'],'ACCURACY_ORIGINAL_TRAJECTORY')
        if origin is None:origin=envelope['original_plan']
        need(envelope['original_plan']==origin,'ACCURACY_ONE_ORIGINAL_CAMPAIGN')
        required=[b,envelope['generic_receipt'],envelope['campaign_state'],v['checkpoint'],envelope['execution_plan'],claim_ref,rr,tr,g['acceptance']]
        backup=cold.require_backup(g['final_backup'],required,producer['source_owners'])
        need(backup['run_id']==producer['run_id']and backup['label']=='FINAL','ACCURACY_PRODUCER_PHYSICAL_FINAL')
        result[label]={'checked':v,'producer':producer,'plan':envelope['execution_plan'],'claim':claim_ref,'result':rr,'terminal':tr,
            'acceptance':g['acceptance'],'final_backup':g['final_backup'],'original_plan':envelope['original_plan'],'trajectory':trajectory}
    return result


def operation_limits():
    return {'model_constructions':1,'optimizer_constructions':1,'checkpoint_loads':3,'model_restores':3,
        'model_forwards':1796,'backbone_forwards':1796,'readout_forwards':1796,'scoring_forwards':1796,
        'optimizer_steps':0,'backward_calls':0,'checkpoint_writes':0,'normalization_fits':0,'prior_fits':0,
        'feature_cache_payload_loads':1,'target_archive_loads':2,'truth_fields_decoded':28,
        'development_VAL_forward_rows':3*34934,'TRAIN_forward_rows':354550,
        'logit_archive_writes':4,'logit_archive_readbacks':4,'TEST_rows':0,'GC_rows':0,'M1_rows':0}


def build_plan(runtime,source_qualification_ref):
    d,q=source_qualification(source_qualification_ref);policy=read(ref(o.POLICY));checkpoints=checkpoint_metadata(d,policy)
    original=read(checkpoints['BEST2']['original_plan']);old=read(d['campaign_source_design']);inputs=copy.deepcopy(original['inputs'])
    inputs.update(evaluation_design=DESIGN,evaluation_source_qualification=source_qualification_ref,original_campaign=checkpoints['BEST2']['original_plan'])
    for label,v in checkpoints.items():
        e=v['checked']['envelope'];prefix=label.lower()+'_'
        for name,b in {'campaign_checkpoint':d['checkpoints'][label],'generic_receipt':e['generic_receipt'],'campaign_state':e['campaign_state'],
            'checkpoint':v['checked']['checkpoint'],'producer_plan':v['plan'],'claim':v['claim'],'result':v['result'],'terminal':v['terminal'],
            'acceptance':v['acceptance'],'physical_FINAL':v['final_backup']}.items():inputs[prefix+name]=b
    val=old['development_VAL']['manifest'];manifest=read(val)
    need(val==read(d['previous_source_qualification'])['development_VAL_manifest'],'ACCURACY_FROZEN_DEVELOPMENT_VAL')
    inputs.update(validation_manifest=val,development_VAL_targets=manifest['target_arrays'])
    payload={k:{'size':Path(b['path']).stat().st_size,'mtime_ns':Path(b['path']).stat().st_mtime_ns}for k,b in inputs.items()if Path(b['path']).suffix in('.npz','.pt')}
    need(d['run_id']==RUN_ID and d['scope']['total_model_forwards']==1796 and d['scope']['optimizer_steps']==0
        and d['scope']['backwards']==0 and d['GPU_power_target_W']==200,'ACCURACY_EXACT_DESIGN')
    return {'schema_version':'gx1_native_ta_accuracy_bias_evaluation_plan_v1','run_id':RUN_ID,'stage':RUN_ID.lower(),
        'role':'evaluation','input_scope':'native_XAU_technical_only','output_root':str(Path('/home/andre2/GX1_RUNS')/RUN_ID),
        'source_design':DESIGN,'source_qualification':source_qualification_ref,'source_owners':q['source_owners'],'source_commit':runtime['source_commit'],
        'metadata':{'runtime':runtime,'trajectory':checkpoints['BEST2']['trajectory']},'recipe':original['recipe'],
        'model_contract':old['model_contract'],'physical_metadata':original['physical_metadata'],'initial_state':original['initial_state'],
        'initial_score':original['initial_score'],'initial_reference':original['initial_reference'],'canonical_schedule':original['canonical_schedule'],
        'checkpoints':copy.deepcopy(d['checkpoints']),'inputs':inputs,'metadata_input_roles':sorted(k for k,b in inputs.items()if Path(b['path']).suffix=='.json'),
        'payload_stat':payload,'execution':copy.deepcopy(d['execution']),'limits':operation_limits(),'archive_names':list(ARCHIVES),
        'training_objective':'M5_side_mean','TEST_read_allowed':False,'training_authorized':False,'optimizer_authorized':False,
        'campaign_continuation_authorized':False,'calibration_fit_authorized':False}


def gate_plan(binding,admitted=False):
    need(type(admitted)is bool,'ACCURACY_TYPED_ADMISSION')
    return {'status':'ADMITTED_EXACT_CURRENT_TA_ACCURACY_BIAS_EVALUATION'if admitted else'PREPARED_CLOSED_NOT_ADMITTED',
        'plan':binding,'source_design':DESIGN,'execution_authorized':admitted,'evaluation_authorized':admitted,
        'training_authorized':False,'optimizer_authorized':False,'main_fit_authorized':False,'development_VAL_authorized':admitted,
        'test_authorized':False,'spending_authorized':False,'remaining_invocations':int(admitted),'relaunch_allowed':False}


def inspect(*,plan_path,plan_sha256,admitted=False,_claimed=False):
    need(type(admitted)is bool and type(_claimed)is bool,'ACCURACY_TYPED_INSPECTION')
    path=Path(plan_path);b={'path':str(path),'sha256':plan_sha256};p=read(b);root=Path(p['output_root'])
    need(Path.cwd()==REPO and path==REPO/'configs/research'/(RUN_ID+'.json')and path.resolve()==path and not path.is_symlink()
        and root==Path('/home/andre2/GX1_RUNS')/RUN_ID and not root.is_symlink(),'ACCURACY_CANONICAL_PATHS')
    if _claimed:
        claim=read(ref(root/'CLAIM.json'));need(admitted and claim['plan']==b and claim['process_identity']==core.future_cpu_process_identity(),'ACCURACY_OWN_LIVE_CLAIM')
    else:need(not root.exists(),'ACCURACY_FRESH_ROOT')
    need(p==build_plan(p['metadata']['runtime'],p['source_qualification']),'ACCURACY_CANONICAL_PLAN')
    need(subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()=='work/gx1-current'
        and subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==p['source_commit'],'ACCURACY_CURRENT_BRANCH_HEAD')
    policy_ref=ref(o.POLICY);policy=read(policy_ref);d=read(DESIGN);work=policy.get('current_work',{})
    need(all(policy[k]is False for k in campaign.GLOBAL_FLAGS),'ACCURACY_ALL_TRAINING_GLOBAL_FLAGS_CLOSED')
    need(work.get('active_stage')==work.get('current_research_id')==d['stage'],'ACCURACY_ACTIVE_SELECTION')
    for name,g in policy.items():
        if not(name.startswith('native_')and name!=p['stage']and type(g)is dict):continue
        need(all(k not in g or g[k]is False for k in('execution_authorized','evaluation_authorized','training_authorized','optimizer_authorized','main_fit_authorized','development_VAL_authorized','relaunch_allowed'))
            and('remaining_invocations'not in g or type(g['remaining_invocations'])is int and g['remaining_invocations']==0),'ACCURACY_OTHER_ROUTES_CLOSED')
        for lane in g.get('lane_gates',g.get('phase_gates',{})).values():
            need(type(lane)is dict and lane.get('remaining_invocations')==0 and all(lane.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed')),'ACCURACY_OTHER_LANES_CLOSED')
    g=policy[p['stage']];expected=gate_plan(b,admitted)
    need(type(g.get('remaining_invocations'))is int and all(g.get(k)is v if type(v)is bool else g.get(k)==v for k,v in expected.items()),'ACCURACY_EXACT_ONE_USE_GATE')
    snap=E/(RUN_ID+'_ADMITTED_POLICY.json')
    if admitted:
        need(ref(snap)['sha256']==policy_ref['sha256'],'ACCURACY_SNAPSHOT_FIRST')
        proof=read(g['preflight']);raw=proof['preflight'];need(proof['status']=='PASS_METADATA_ONLY'and proof['canonical_outer_exit0']is True
            and raw['status']=='PREFLIGHT_CURRENT_TA_ACCURACY_BIAS_METADATA_ONLY'and raw['plan']==b
            and all(type(raw[k])is int and raw[k]==0 for k in('models','optimizers','payloads_decoded'))
            and raw['CUDA_initialized']is raw['CLAIM_created']is False,'ACCURACY_EXACT_PREFLIGHT')
        for k in('hardware_guard_log','stdio_log','launch_log'):need(ref(proof[k]['path'])==proof[k],'ACCURACY_PREFLIGHT_LOG')
        need(proof['hardware']['accepted']is True and proof['hardware']['stop_or_fatal']is False and proof['hardware']['child_exit_code']==0,'ACCURACY_PREFLIGHT_HARDWARE')
        required=[b,DESIGN,p['source_qualification'],g['preflight']]+[p['inputs'][k]for k in p['metadata_input_roles']]
        backup=cold.require_backup(g['source_backup'],required,p['source_owners']);need(backup['run_id']==RUN_ID and backup['label']=='SOURCE','ACCURACY_SOURCE_BACKUP')
    else:need(not snap.exists(),'ACCURACY_PREFLIGHT_NO_ADMITTED_SNAPSHOT')
    for k in p['metadata_input_roles']:read(p['inputs'][k])
    for k,v in p['payload_stat'].items():
        f=Path(p['inputs'][k]['path']);st=f.stat();need(f.resolve()==f and not f.is_symlink()and {'size':st.st_size,'mtime_ns':st.st_mtime_ns}==v,'ACCURACY_PAYLOAD_STAT')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(p['metadata']['runtime'],live)
    return {'plan':b,'plan_value':p,'output_root':str(root),'preflight':not admitted,'policy':policy_ref,'live_runtime':live,'role':'evaluation'}


def restore_for_scoring(model,optimizer,checkpoint,checked,plan,live,*,batch_order=None):
    envelope=checked['envelope'];need(train.checkpoint_proof(checkpoint)==envelope['proof'],'ACCURACY_AUTHENTIC_FULL10_BEFORE_RESTORE')
    need(checkpoint['scores']=={'INITIAL':plan['initial_score'],'campaign_state':checked['capsule']}
        and checkpoint['trajectory']==plan['metadata']['trajectory']and checkpoint['producer']['original_plan']==envelope['original_plan']
        and checkpoint['position']==train.position(checkpoint['trajectory']['schedule'],checked['state']['global_optimizer_updates'])
        and checked['state']['qualification_only']is False,'ACCURACY_IMMUTABLE_SCORING_CHECKPOINT')
    if batch_order is None:
        engine.validate_step_prefix(checkpoint,plan['canonical_schedule'])
    else:
        need(batch_order==plan.get('batch_order')==checkpoint['trajectory'].get('batch_order'),'ACCURACY_EXACT_SCORING_BATCH_ORDER')
        engine.validate_step_prefix(checkpoint,plan['canonical_schedule'],batch_order=batch_order)
    train.strict_restore(model,optimizer,checkpoint,trajectory=checkpoint['trajectory'],original_plan_ref=envelope['original_plan'],
        expected_cursor=checked['state']['global_optimizer_updates'],current_runtime=live,expected_state_proof=envelope['proof'])
    def make(cursor):
        need(cursor==checked['state']['global_optimizer_updates'],'ACCURACY_FIXED_CHECKPOINT_CURSOR')
        return train.make_checkpoint(model,optimizer,trajectory=checkpoint['trajectory'],original_plan_ref=envelope['original_plan'],lane='campaign',
            cursor=cursor,steps=checkpoint['steps'],scores=checkpoint['scores'],producer_runtime=live)
    need(train.checkpoint_proof(make(checked['state']['global_optimizer_updates']))==envelope['proof'],'ACCURACY_RESTORED_FULL10')
    return make


def paired_arrays(context,outputs,upper):
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _native_future_state_truth
    masks=_native_future_state_truth(context['truth'],rows=len(context['source_rows']),fold_upper_ns=upper,target_contract=context['target_contract'])
    return {'side_logits':outputs['side_logits'],'activity_logits':outputs['activity_logits'],
        'side_up':context['truth']['side_up'],'activity':context['truth']['activity'],
        'side_mask':masks['side'],'activity_mask':masks['activity'],'source_rows':context['source_rows'],
        'target_start_ns':context['truth']['target_start_ns']},{k:masks[k]for k in('side','activity')}


def score_validation(model,context,validation_owner,*,make,cursor,counts,root,label):
    outputs={key:np.empty((len(context['source_rows']),5),np.float32)for key in('side_logits','activity_logits')};at=0
    def capture(_module,_args,output):
        nonlocal at
        n=len(output['side_logits']);need(at+n<=len(context['source_rows']),'ACCURACY_VAL_CAPTURE_BOUND')
        for key in outputs:
            value=output[key].detach().cpu().numpy();need(value.shape==(n,5)and value.dtype==np.float32 and np.isfinite(value).all(),'ACCURACY_VAL_OUTPUT')
            outputs[key][at:at+n]=value
        at+=n
    hook=model.register_forward_hook(capture)
    try:report=engine.evaluate_validation(model,context,validation_owner,make_checkpoint=make,cursor=cursor,counts=counts,root=root,label=label)
    finally:hook.remove()
    need(at==len(context['source_rows']),'ACCURACY_VAL_CAPTURE_COMPLETE')
    return report,outputs


def evaluate(plan,binding,live,*,root):
    import torch
    from unittest.mock import patch
    from gx1.audit import native_future_state_technical_only_development_val_v1 as validation
    from gx1.audit import native_future_state_accuracy_bias_metrics_v1 as metrics
    from gx1.contracts.market_state_ta_integrated_model_v1 import build_native_future_state_model
    counts=dict.fromkeys(plan['limits'],0);context=o.adapter.load_context(plan['physical_metadata']);counts.update(feature_cache_payload_loads=1,target_archive_loads=1,truth_fields_decoded=14)
    val=validation.load_context(plan['inputs']['validation_manifest'],shared_provider=context['provider'])
    need(val['provider']is context['provider']and val['feature_archive_decodes']==0 and val['target_archive_decodes']==1,'ACCURACY_SHARED_PROVIDER')
    counts['target_archive_loads']+=1;counts['truth_fields_decoded']+=14
    core.future_cuda_seed_and_runtime({'recipe':plan['recipe'],'metadata':{'runtime':live}})
    model=build_native_future_state_model(input_normalization=context['normalization'],input_binding=context['input_binding'],
        architecture=plan['physical_metadata']['architecture'],device=torch.device('cuda'),train_prior=context['prior'],target_contract=context['target_contract'],
        backbone_gradient_policy=None,training_objective='M5_side_mean');counts['model_constructions']+=1
    optimizer=torch.optim.AdamW(model.parameters(),**plan['recipe']['optimizer']);counts['optimizer_constructions']+=1
    state={'plan':plan,'technical_only':True,'initial_reference':plan['initial_reference'],'saved_initial_outside':read(plan['initial_state'])['before'],'fresh':None,'observer':None};engine.qualified.require_fresh(model,optimizer,state)
    need(model.research_objective==plan['model_contract'],'ACCURACY_EXACT_MODEL')
    def bounded():
        need(all(type(v)is int and 0<=v<=plan['limits'][k]for k,v in counts.items()),'ACCURACY_OPERATION_BOUND')
        need(torch.cuda.max_memory_reserved()<=plan['execution']['cuda_peak_reserved_bytes_max'],'ACCURACY_VRAM_CAP')
    def counter(key):
        def f(*_):counts[key]+=1;bounded()
        return f
    hooks=[model.register_forward_pre_hook(counter('model_forwards')),model.backbone.register_forward_pre_hook(counter('backbone_forwards')),
        model.readout.register_forward_pre_hook(counter('readout_forwards'))];reports={}
    def forbidden(*_a,**_k):raise RuntimeError('ACCURACY_NO_OPTIMIZER_BACKWARD_OR_AUTOGRAD')
    try:
        with patch.object(optimizer,'step',forbidden),patch.object(torch.Tensor,'backward',forbidden),patch.object(torch.autograd,'backward',forbidden),patch.object(torch.autograd,'grad',forbidden):
            for label in LABELS:
                checked=engine.require_campaign_checkpoint_envelope(plan['checkpoints'][label],initial_score=plan['initial_score'],trajectory=plan['metadata']['trajectory'])
                checkpoint=torch.load(checked['checkpoint']['path'],map_location='cpu',weights_only=True);counts['checkpoint_loads']+=1
                make=restore_for_scoring(model,optimizer,checkpoint,checked,plan,live);counts['model_restores']+=1;cursor=checked['state']['global_optimizer_updates']
                for population,ctx in((('TRAIN',context),('VAL',val))if label=='BEST2'else(('VAL',val),)):
                    before=train.checkpoint_proof(make(cursor));outside=engine.qualified.outside_state(model)
                    if population=='TRAIN':
                        expected={'named_modes':outside['named_modes'],'nonpersistent_buffers_sha256':outside['nonpersistent_buffers_sha256'],
                            'RNG_sha256':before['rng_state'],'model_state_sha256':before['model_state']};persistent=set(model.state_dict());checks=[]
                        def progress(event):checks.append(cold.initial_owner.forward_state_checks(model,expected,persistent,check_model=event['batch_cursor']==1385))
                        report,outputs=o.adapter.score_final(model,ctx,batch_rows=256,device='cuda',progress_callback=progress)
                        need(report['rows']==354550 and report['batch_count']==len(checks)==1385,'ACCURACY_WHOLE_TRAIN_COVERAGE')
                        counts['scoring_forwards']+=1385;counts['TRAIN_forward_rows']+=354550;upper=o.adapter.UPPER
                    else:
                        report,outputs=score_validation(model,ctx,validation,make=make,cursor=cursor,counts=counts,root=root,label=label);upper=ctx['fold_upper_ns']
                    need(train.checkpoint_proof(make(cursor))==before,'ACCURACY_SCORE_FULL10_UNCHANGED');engine.qualified.require_outside(outside,engine.qualified.outside_state(model))
                    arrays,masks=paired_arrays(ctx,outputs,upper);archive=o.development_logits(root,label+'_'+population,ctx['truth']['issue_ns'],arrays,counts)
                    summary=metrics.summarize(logits=outputs,truth={k:ctx['truth'][k]for k in('side_up','activity')},masks=masks,
                        issue_ns=ctx['truth']['issue_ns'],prior=ctx['prior'],target_start_ns=ctx['truth']['target_start_ns'])
                    if population=='VAL':
                        known=summary['conditional_side_metrics']['per_TF']['M5']
                        need(abs(known['log_loss_mean']-report['metric'])<=1e-6
                            and abs(report['metric']-checked['state']['latest_metric'])<=1e-6,'ACCURACY_REPRODUCED_ORIGINAL_F32_M5_BCE')
                    after=train.checkpoint_proof(make(cursor));need(after==before,'ACCURACY_REPORT_AND_ARCHIVE_FULL10_UNCHANGED')
                    record={'checkpoint':plan['checkpoints'][label],'population':population,'original_score':report,'metrics':summary,
                        'paired_archive':archive,'full10_before':before,'full10_after':after,'checkpoint_state_unchanged':True,
                        'readout_biases':{name:value.detach().cpu().tolist()for name,value in model.named_parameters()if name.startswith('readout.')and name.endswith('.bias')}}
                    reports[label+'_'+population]=o.development_publish(root,label+'_'+population+'_SCORE.json',record);bounded()
                del checkpoint,make
    finally:
        for hook in hooks:hook.remove()
    need(counts==plan['limits'],'ACCURACY_EXACT_COMPLETED_COUNTS')
    return {'status':'PASS_READ_ONLY_FIXED_CHECKPOINT_EVALUATION','scores':reports,'counts':counts,'TEST_used':False,
        'original_checkpoints_unchanged':True,'training_or_calibration_fit_performed':False}


def run(plan_path,plan_sha256):
    from gx1.contracts.gx1_capped_execution_v1 import require_native_ta_accuracy_bias_evaluation_execution
    execution=require_native_ta_accuracy_bias_evaluation_execution(plan_sha256=plan_sha256)
    observed=inspect(plan_path=plan_path,plan_sha256=plan_sha256,admitted=True);p=observed['plan_value'];b=observed['plan'];live=observed['live_runtime'];policy=observed['policy'];root=Path(p['output_root']);root.mkdir(exist_ok=False)
    claim=o.development_publish(root,'CLAIM.json',{'plan':b,'policy_at_claim':policy,'execution':execution,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False})
    began=time.monotonic();report=error=None;handlers={s:signal.getsignal(s)for s in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    def stop(sig,*_):raise InterruptedError('ACCURACY_EVALUATION_SIGNAL_'+str(sig))
    for s in handlers:signal.signal(s,stop)
    signal.setitimer(signal.ITIMER_REAL,p['execution']['internal_seconds'])
    try:
        allowed={str(Path(v['path']).resolve())for v in p['inputs'].values()if Path(v['path']).suffix in('.npz','.pt')};allowed.update(str(root/n)for n in ARCHIVES)
        sys.addaudithook(lambda event,args:o.development_io_audit(allowed,event,args))
        for v in p['inputs'].values():need(ref(v['path'])==v,'ACCURACY_BEFORE_INPUT_SHA')
        report=evaluate(p,b,live,root=root);need(core.common.firewall_state()['denied_attempts']==0,'ACCURACY_ZERO_FIREWALL')
    except BaseException as exc:error=type(exc).__name__+': '+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);checks,observations=campaign.bookends(p,b,policy,live);denied=install_native_m5_direction_io_firewall()['denied_attempts']
        error=error or(None if all(checks.values())and denied==0 else'ACCURACY_BOOKEND_OR_FIREWALL_FAILED')
        result=o.development_publish(root,'RESULT.json',{'status':'COMPLETE_CURRENT_TA_ACCURACY_BIAS_EVALUATION'if error is None else'FAILED_CONSUMED',
            'plan':b,'claim':claim,'report':report,'error':error,'bookends':checks,'bookend_errors':observations,
            'elapsed_seconds':time.monotonic()-began,'test_data_used':False,'firewall_denied_attempts':denied})
        terminal=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,
            'plan':b,'claim':claim,'result':result,'remaining_invocations':0,'relaunch_allowed':False})
        for s,h in handlers.items():signal.signal(s,h)
    if error:raise RuntimeError(error)
    return {'result':result,'terminal':terminal}


def main():
    parser=argparse.ArgumentParser();parser.add_argument(FLAGS[0],required=True);parser.add_argument(FLAGS[1],required=True);parser.add_argument('--preflight',action='store_true');a=parser.parse_args()
    path=getattr(a,FLAGS[0][2:].replace('-','_'));digest=getattr(a,FLAGS[1][2:].replace('-','_'))
    if a.preflight:
        from gx1.contracts.gx1_capped_execution_v1 import require_native_ta_accuracy_bias_evaluation_execution
        require_native_ta_accuracy_bias_evaluation_execution(plan_sha256=digest)
        print(json.dumps({'status':'PREFLIGHT_CURRENT_TA_ACCURACY_BIAS_METADATA_ONLY','plan':{'path':path,'sha256':digest},
            'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':False}));return
    print(json.dumps(run(path,digest)))


if __name__=='__main__':main()

