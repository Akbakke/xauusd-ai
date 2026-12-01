"""One read-only whole-TRAIN observation of the immutable completed ordered endpoint."""
from pathlib import Path
import argparse,copy,hashlib,json,signal,subprocess,sys,time
import numpy as np
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
if __name__=='__main__':install_native_m5_direction_io_firewall()
from gx1.audit import native_future_state_accuracy_bias_evaluation_v1 as previous
campaign=previous.campaign;engine=previous.engine;core=previous.core;o=previous.o;cold=previous.cold;train=previous.train
need=previous.need;read=o.read;ref=o.ref;REPO=previous.REPO
E=Path('/home/andre2/GX1_RUNS/GX1_NATIVE_TA_FROZEN_TRAIN_READOUT_PREPARATION_20261201_001')
DESIGN={'path':str(E/'SOURCE_DESIGN.json'),'sha256':'0b74a8ca9f261a80e4b5f2800b713ed75e215ded908fe60c61730a6c8aabd702'}
RUN_ID='NATIVE_TA_FROZEN_TRAIN_READOUT_20261201_001'
FLAGS=('--batch-order-train-evaluation-plan-json','--batch-order-train-evaluation-plan-sha256')
GLOBAL_FLAGS=campaign.GLOBAL_FLAGS
ARCHIVES=('CANDIDATE_TRAIN_LOGITS.npz',)
NEW_OWNERS={'gx1/audit/native_future_state_batch_order_train_evaluation_v1.py','tests/test_native_future_state_batch_order_train_evaluation_v1.py','tests/test_native_frozen_train_readout_execution_guard_v1.py'}


def operational_source_bridge():
    from gx1.contracts.gx1_capped_execution_v1 import native_ta_frozen_train_readout_guard_source_bridge
    d=read(DESIGN);name='gx1/audit/native_future_state_accuracy_bias_evaluation_v1.py';before=d['before_source'][name]
    need(ref(before['path'])==before,'FROZEN_TRAIN_AUTHENTIC_RESTORE_BEFORE')
    raw=(REPO/name).read_bytes();restored=raw
    edits=((b'def restore_for_scoring(model,optimizer,checkpoint,checked,plan,live):',b'def restore_for_scoring(model,optimizer,checkpoint,checked,plan,live,*,batch_order=None):'),
        (b"    engine.validate_step_prefix(checkpoint,plan['canonical_schedule'])\n",
         b"    if batch_order is None:\n        engine.validate_step_prefix(checkpoint,plan['canonical_schedule'])\n    else:\n        need(batch_order==plan.get('batch_order')==checkpoint['trajectory'].get('batch_order'),'ACCURACY_EXACT_SCORING_BATCH_ORDER')\n        engine.validate_step_prefix(checkpoint,plan['canonical_schedule'],batch_order=batch_order)\n"))
    for old,new in edits:
        need(restored.count(new)==1,'FROZEN_TRAIN_EXACT_RESTORE_FRAGMENT');restored=restored.replace(new,old,1)
    need(restored==Path(before['path']).read_bytes(),'FROZEN_TRAIN_RESTORE_REVERSE_BYTE_EXACT')
    return {'shared_restore':{'before_sha256':before['sha256'],'after_sha256':hashlib.sha256(raw).hexdigest(),'default_legacy_reverse_byte_exact':True},
        'guard':native_ta_frozen_train_readout_guard_source_bridge({n:b['sha256']for n,b in d['before_source'].items()if n!=name})}


def source_qualification(binding):
    d=read(DESIGN);old=read(d['previous_source_qualification']);q=read(binding)
    need(binding['path']==str(E/'SOURCE_QUALIFICATION.json')and q.get('schema_version')=='gx1_native_ta_frozen_train_readout_source_qualification_v1'
        and q.get('status')=='PASS_SOURCE_ONLY'and q.get('source_design')==DESIGN
        and q.get('previous_source_qualification')==d['previous_source_qualification'],'FROZEN_TRAIN_SOURCE_QUALIFICATION')
    need(set(q['source_owners'])==set(old['source_owners'])|NEW_OWNERS,'FROZEN_TRAIN_EXACT_OWNER_INVENTORY')
    for name,digest in old['source_owners'].items():
        if name in d['before_source']:
            b=d['before_source'][name];need(ref(b['path'])==b and b['sha256']==digest,'FROZEN_TRAIN_AUTHENTIC_SOURCE_BEFORE')
        else:need(q['source_owners'][name]==digest,'FROZEN_TRAIN_UNCHANGED_NUMERICAL_OWNER:'+name)
    for name,digest in q['source_owners'].items():
        p=REPO/name;need(type(name)is str and not Path(name).is_absolute()and '..'not in Path(name).parts and p.is_file()
            and not p.is_symlink()and p.resolve()==p and ref(p)['sha256']==digest,'FROZEN_TRAIN_CURRENT_OWNER:'+name)
    need(q.get('operational_source_bridge')==operational_source_bridge(),'FROZEN_TRAIN_EXACT_SOURCE_BRIDGE')
    t=q.get('focused_tests',{});need(type(t.get('passed'))is int and t['passed']>0 and t.get('failed')==0 and t.get('exit_code')==0 and t.get('receipts'),'FROZEN_TRAIN_FOCUSED_TESTS')
    for b in t['receipts']:need(ref(b['path'])==b,'FROZEN_TRAIN_TEST_RECEIPT')
    z=q.get('forbidden_attempt_counts',{});need(set(z)==previous.ZERO_TRAPS and all(type(v)is int and v==0 for v in z.values()),'FROZEN_TRAIN_METADATA_ONLY')
    return d,q


def checkpoint_metadata(d):
    envelope=read(d['checkpoint']);producer=read(envelope['execution_plan']);origin=read(envelope['original_plan'])
    checked=engine.require_campaign_checkpoint_envelope(d['checkpoint'],initial_score=producer['initial_score'],trajectory=producer['metadata']['trajectory'],original_binding=envelope['original_plan'])
    state=checked['state'];root=Path(checked['checkpoint']['path']).parent;claim_ref=ref(root/'CLAIM.json');claim=read(claim_ref);rr=ref(root/'RESULT.json');tr=ref(root/'TERMINAL.json');result=read(rr);terminal=read(tr)
    order_design=read(d['completed_batch_order_design']);policy=read(ref(o.POLICY));g=policy[producer['stage']];a=read(d['accepted_producer'])
    need(producer['source_design']==d['completed_batch_order_design']and producer['source_qualification']==d['previous_source_qualification']
        and producer['source_owners']==read(d['previous_source_qualification'])['source_owners']
        and producer['role']in('epoch','resume')and producer['qualification_only']is False
        and producer['campaign_id']==state['campaign_id']==order_design['experiment_id']
        and state['phase']=='EPOCH_COMPLETE'and state['completed_epochs']==2 and state['global_optimizer_updates']==7388 and state['qualification_only']is False,'FROZEN_TRAIN_COMPLETED_FIXED_ENDPOINT_ONLY')
    need(root==Path(producer['output_root'])and root.parent==Path('/home/andre2/GX1_RUNS')
        and d['checkpoint']['path']==str(root/'EPOCH002_COMPLETE_CAMPAIGN.json')
        and claim['plan']==envelope['execution_plan']==result['plan']==terminal['plan']
        and result['claim']==terminal['claim']==claim_ref and terminal['result']==rr
        and result['status']=='COMPLETE_NATIVE_TA_BATCH_ORDER_SEGMENT'and result['error']is None
        and terminal['status']=='COMPLETE'and type(terminal['exit_code'])is int and terminal['exit_code']==0
        and terminal['remaining_invocations']==0 and terminal['relaunch_allowed']is False,'FROZEN_TRAIN_AUTHENTIC_COMPLETED_PRODUCER')
    core.future_cpu_parent_stopped(claim['process_identity'])
    need(set(result['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(x is True for x in result['bookends'].values())
        and type(result['firewall_denied_attempts'])is int and result['firewall_denied_attempts']==0 and result['test_data_used']is False,'FROZEN_TRAIN_PRODUCER_BOOKENDS')
    need(g['plan']==envelope['execution_plan']and g['acceptance']==d['accepted_producer']and g['status']=='CLOSED_CONSUMED_COMPLETE'and g['remaining_invocations']==0
        and all(g.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','development_VAL_authorized','relaunch_allowed'))
        and a['status']=='PASS'and a['plan']==envelope['execution_plan']and a['claim']==claim_ref and a['result']==rr and a['terminal']==tr
        and a['hardware']['accepted']is True and a['hardware']['stop_or_fatal']is False,'FROZEN_TRAIN_CLOSED_ACCEPTED_PRODUCER')
    need(origin['metadata']['trajectory']==producer['metadata']['trajectory']and envelope['original_plan']==(producer['campaign_binding']or envelope['execution_plan'])
        and producer['metadata']['trajectory']['batch_order']==producer['batch_order']
        and producer['metadata']['target_contract']==producer['physical_metadata']['target_contract'],'FROZEN_TRAIN_ORIGINAL_ORDER_AND_TARGET')
    engine.require_batch_order(producer['batch_order'],producer['canonical_schedule'])
    required=[d['checkpoint'],envelope['generic_receipt'],envelope['campaign_state'],checked['checkpoint'],envelope['execution_plan'],claim_ref,rr,tr,d['accepted_producer']]
    need(g['final_backup']==d['producer_physical_FINAL'],'FROZEN_TRAIN_ORIGINAL_FINAL_REFERENCE')
    backup=cold.require_backup(d['producer_physical_FINAL'],required,producer['source_owners']);need(backup['run_id']==producer['run_id']and backup['label']=='FINAL','FROZEN_TRAIN_PRODUCER_PHYSICAL_FINAL')
    return checked,producer,{'producer_plan':envelope['execution_plan'],'original_plan':envelope['original_plan'],'claim':claim_ref,'result':rr,'terminal':tr}


def operation_limits():
    return {'model_constructions':1,'optimizer_constructions':1,'checkpoint_loads':1,'model_restores':1,
        'model_forwards':1385,'backbone_forwards':1385,'readout_forwards':1385,'scoring_forwards':1385,
        'optimizer_steps':0,'backward_calls':0,'checkpoint_writes':0,'normalization_fits':0,'prior_fits':0,
        'feature_cache_payload_loads':1,'target_archive_loads':1,'truth_fields_decoded':14,'TRAIN_forward_rows':354550,
        'development_VAL_forward_rows':0,'development_VAL_context_rows':0,'CONTROL_VAL_TEST_rows':0,
        'logit_archive_writes':1,'logit_archive_readbacks':1,'TEST_rows':0,'GC_rows':0,'M1_rows':0}


def build_plan(runtime,source_qualification_ref):
    d,q=source_qualification(source_qualification_ref);checked,p,refs=checkpoint_metadata(d);e=checked['envelope'];meta=p['physical_metadata']
    inputs={k:p['inputs'][k]for k in('feature_archive','target_arrays')}
    inputs.update({k:meta[k]for k in('source_snapshot','normalization','prior','dataset','input_binding_ref','native_manifest')})
    inputs.update(refs);inputs.update(evaluation_design=DESIGN,evaluation_source_qualification=source_qualification_ref,
        campaign_checkpoint=d['checkpoint'],generic_receipt=e['generic_receipt'],campaign_state=e['campaign_state'],checkpoint=checked['checkpoint'],
        accepted_producer=d['accepted_producer'],producer_physical_FINAL=d['producer_physical_FINAL'],completed_batch_order_design=d['completed_batch_order_design'],
        original_control_TRAIN_score=d['original_control_TRAIN_score'],initial_state=p['initial_state'],initial_score=p['initial_score'])
    need(d['run_id']==RUN_ID and d['scope']['model_forwards']==1385 and d['scope']['optimizer_steps']==0 and d['scope']['backwards']==0
        and d['scope']['development_VAL_truth_payload_decodes']==d['scope']['development_VAL_model_forward_rows']==0,'FROZEN_TRAIN_EXACT_DESIGN')
    payload={k:{'size':Path(b['path']).stat().st_size,'mtime_ns':Path(b['path']).stat().st_mtime_ns}for k,b in inputs.items()if Path(b['path']).suffix in('.npz','.pt')}
    return {'schema_version':'gx1_native_ta_frozen_train_readout_plan_v1','run_id':RUN_ID,'stage':RUN_ID.lower(),'role':'evaluation','input_scope':'native_XAU_technical_only',
        'output_root':str(Path('/home/andre2/GX1_RUNS')/RUN_ID),'source_design':DESIGN,'source_qualification':source_qualification_ref,'source_owners':q['source_owners'],
        'source_commit':runtime['source_commit'],'metadata':{'runtime':runtime,'target_contract':p['metadata']['target_contract'],'trajectory':p['metadata']['trajectory']},
        'recipe':p['recipe'],'training_objective':p['training_objective'],'model_contract':p['model_contract'],'physical_metadata':meta,'initial_state':p['initial_state'],'initial_score':p['initial_score'],
        'initial_reference':p['initial_reference'],'canonical_schedule':p['canonical_schedule'],'batch_order':p['batch_order'],'checkpoint':d['checkpoint'],
        'inputs':inputs,'metadata_input_roles':sorted(k for k,b in inputs.items()if Path(b['path']).suffix=='.json'),'payload_stat':payload,
        'execution':d['execution'],'limits':operation_limits(),'archive_names':list(ARCHIVES),'training_authorized':False,'optimizer_authorized':False,
        'campaign_continuation_authorized':False,'calibration_fit_authorized':False,'shared_feature_archive_contains_development_rows':True}


def gate_plan(binding,admitted=False):
    need(type(admitted)is bool,'FROZEN_TRAIN_TYPED_ADMISSION')
    return {'status':'ADMITTED_EXACT_CURRENT_TA_FROZEN_TRAIN_READOUT'if admitted else'PREPARED_CLOSED_NOT_ADMITTED',
        'plan':binding,'source_design':DESIGN,'execution_authorized':admitted,'evaluation_authorized':admitted,
        'training_authorized':False,'optimizer_authorized':False,'main_fit_authorized':False,'development_VAL_authorized':False,
        'test_authorized':False,'spending_authorized':False,'remaining_invocations':int(admitted),'relaunch_allowed':False}


def inspect(*,plan_path,plan_sha256,admitted=False,_claimed=False):
    need(type(admitted)is bool and type(_claimed)is bool,'FROZEN_TRAIN_TYPED_INSPECTION')
    path=Path(plan_path);b={'path':str(path),'sha256':plan_sha256};p=read(b);root=Path(p['output_root'])
    need(Path.cwd()==REPO and path==REPO/'configs/research'/(RUN_ID+'.json')and path.resolve()==path and not path.is_symlink()
        and root==Path('/home/andre2/GX1_RUNS')/RUN_ID and not root.is_symlink(),'FROZEN_TRAIN_CANONICAL_PATHS')
    if _claimed:
        claim=read(ref(root/'CLAIM.json'));need(admitted and claim['plan']==b and claim['process_identity']==core.future_cpu_process_identity(),'FROZEN_TRAIN_OWN_LIVE_CLAIM')
    else:need(not root.exists(),'FROZEN_TRAIN_FRESH_ROOT')
    need(p==build_plan(p['metadata']['runtime'],p['source_qualification']),'FROZEN_TRAIN_CANONICAL_PLAN')
    need(subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()=='work/gx1-current'
        and subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==p['source_commit'],'FROZEN_TRAIN_CURRENT_BRANCH_HEAD')
    policy_ref=ref(o.POLICY);policy=read(policy_ref);d=read(DESIGN);work=policy.get('current_work',{})
    need(all(policy[k]is False for k in campaign.GLOBAL_FLAGS),'FROZEN_TRAIN_ALL_TRAINING_GLOBAL_FLAGS_CLOSED')
    need(work.get('active_stage')==work.get('current_research_id')==d['stage'],'FROZEN_TRAIN_ACTIVE_SELECTION')
    for name,g in policy.items():
        if not(name.startswith('native_')and name!=p['stage']and type(g)is dict):continue
        need(all(k not in g or g[k]is False for k in('execution_authorized','evaluation_authorized','training_authorized','optimizer_authorized','main_fit_authorized','development_VAL_authorized','relaunch_allowed'))
            and('remaining_invocations'not in g or type(g['remaining_invocations'])is int and g['remaining_invocations']==0),'FROZEN_TRAIN_OTHER_ROUTES_CLOSED')
        for lane in g.get('lane_gates',g.get('phase_gates',{})).values():
            need(type(lane)is dict and lane.get('remaining_invocations')==0 and all(lane.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed')),'FROZEN_TRAIN_OTHER_LANES_CLOSED')
    g=policy[p['stage']];expected=gate_plan(b,admitted)
    need(type(g.get('remaining_invocations'))is int and all(g.get(k)is v if type(v)is bool else g.get(k)==v for k,v in expected.items()),'FROZEN_TRAIN_EXACT_ONE_USE_GATE')
    snap=E/(RUN_ID+'_ADMITTED_POLICY.json')
    if admitted:
        need(ref(snap)['sha256']==policy_ref['sha256'],'FROZEN_TRAIN_SNAPSHOT_FIRST')
        proof=read(g['preflight']);raw=proof['preflight'];need(proof['status']=='PASS_METADATA_ONLY'and proof['canonical_outer_exit0']is True
            and raw['status']=='PREFLIGHT_NATIVE_TA_FROZEN_TRAIN_READOUT_METADATA_ONLY'and raw['plan']==b
            and all(type(raw[k])is int and raw[k]==0 for k in('models','optimizers','payloads_decoded'))
            and raw['CUDA_initialized']is raw['CLAIM_created']is False,'FROZEN_TRAIN_EXACT_PREFLIGHT')
        for k in('hardware_guard_log','stdio_log','launch_log'):need(ref(proof[k]['path'])==proof[k],'FROZEN_TRAIN_PREFLIGHT_LOG')
        need(proof['hardware']['accepted']is True and proof['hardware']['stop_or_fatal']is False and proof['hardware']['child_exit_code']==0,'FROZEN_TRAIN_PREFLIGHT_HARDWARE')
        required=[b,DESIGN,p['source_qualification'],g['preflight']]+[p['inputs'][k]for k in p['metadata_input_roles']]
        backup=cold.require_backup(g['source_backup'],required,p['source_owners']);need(backup['run_id']==RUN_ID and backup['label']=='SOURCE','FROZEN_TRAIN_SOURCE_BACKUP')
    else:need(not snap.exists(),'FROZEN_TRAIN_PREFLIGHT_NO_ADMITTED_SNAPSHOT')
    for k in p['metadata_input_roles']:read(p['inputs'][k])
    for k,v in p['payload_stat'].items():
        f=Path(p['inputs'][k]['path']);st=f.stat();need(f.resolve()==f and not f.is_symlink()and {'size':st.st_size,'mtime_ns':st.st_mtime_ns}==v,'FROZEN_TRAIN_PAYLOAD_STAT')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(p['metadata']['runtime'],live)
    return {'plan':b,'plan_value':p,'output_root':str(root),'preflight':not admitted,'policy':policy_ref,'live_runtime':live,'role':'evaluation'}


def evaluate(plan,binding,live,*,root):
    import torch
    from unittest.mock import patch
    from gx1.contracts.market_state_ta_integrated_model_v1 import build_native_future_state_model
    from gx1.audit import native_future_state_accuracy_bias_metrics_v1 as metrics
    counts=dict.fromkeys(plan['limits'],0);context=o.adapter.load_context(plan['physical_metadata']);counts.update(feature_cache_payload_loads=1,target_archive_loads=1,truth_fields_decoded=14)
    need(len(context['source_rows'])==354550,'FROZEN_TRAIN_WHOLE_TRAIN_CONTEXT')
    core.future_cuda_seed_and_runtime({'recipe':plan['recipe'],'metadata':{'runtime':live}})
    model=build_native_future_state_model(input_normalization=context['normalization'],input_binding=context['input_binding'],architecture=plan['physical_metadata']['architecture'],
        device=torch.device('cuda'),train_prior=context['prior'],target_contract=context['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean');counts['model_constructions']+=1
    optimizer=torch.optim.AdamW(model.parameters(),**plan['recipe']['optimizer']);counts['optimizer_constructions']+=1
    fresh={'technical_only':True,'plan':plan,'initial_reference':plan['initial_reference'],'saved_initial_outside':read(plan['initial_state'])['before'],'fresh':None,'observer':None}
    engine.qualified.require_fresh(model,optimizer,fresh);need(model.research_objective==plan['model_contract'],'FROZEN_TRAIN_EXACT_MODEL')
    checked=engine.require_campaign_checkpoint_envelope(plan['checkpoint'],initial_score=plan['initial_score'],trajectory=plan['metadata']['trajectory'])
    need(ref(checked['checkpoint']['path'])==checked['checkpoint']==plan['inputs']['checkpoint'],'FROZEN_TRAIN_AUTHENTIC_PT_BYTES')
    cp=torch.load(checked['checkpoint']['path'],map_location='cpu',weights_only=True);counts['checkpoint_loads']+=1
    make=previous.restore_for_scoring(model,optimizer,cp,checked,plan,live,batch_order=plan['batch_order']);counts['model_restores']+=1;cursor=checked['state']['global_optimizer_updates']
    before=train.checkpoint_proof(make(cursor));outside=engine.qualified.outside_state(model);checks=[]
    expected={'named_modes':outside['named_modes'],'nonpersistent_buffers_sha256':outside['nonpersistent_buffers_sha256'],'RNG_sha256':before['rng_state'],'model_state_sha256':before['model_state']};persistent=set(model.state_dict())
    def bounded():
        need(all(type(v)is int and 0<=v<=plan['limits'][k]for k,v in counts.items()),'FROZEN_TRAIN_OPERATION_BOUND')
        need(torch.cuda.max_memory_reserved()<=plan['execution']['cuda_peak_reserved_bytes_max'],'FROZEN_TRAIN_VRAM_CAP')
    def count(key):
        def hook(*_):counts[key]+=1;bounded()
        return hook
    hooks=[model.register_forward_pre_hook(count('model_forwards')),model.backbone.register_forward_pre_hook(count('backbone_forwards')),model.readout.register_forward_pre_hook(count('readout_forwards'))]
    def progress(event):checks.append(cold.initial_owner.forward_state_checks(model,expected,persistent,check_model=event['batch_cursor']==1385))
    def forbidden(*a,**kw):raise RuntimeError('FROZEN_TRAIN_NO_OPTIMIZER_BACKWARD_AUTOGRAD')
    try:
        with patch.object(optimizer,'step',forbidden),patch.object(torch.Tensor,'backward',forbidden),patch.object(torch.autograd,'backward',forbidden),patch.object(torch.autograd,'grad',forbidden):
            score,outputs=o.adapter.score_final(model,context,batch_rows=256,device='cuda',progress_callback=progress)
            need(score['rows']==354550 and score['batch_count']==len(checks)==1385 and score['batches'][-1]['rows']==246,'FROZEN_TRAIN_EXACT_TRAIN_COVERAGE')
            counts['scoring_forwards']=counts['model_forwards'];counts['TRAIN_forward_rows']=354550
            need(train.checkpoint_proof(make(cursor))==before,'FROZEN_TRAIN_SCORE_FULL10_UNCHANGED');engine.qualified.require_outside(outside,engine.qualified.outside_state(model))
            arrays,masks=previous.paired_arrays(context,outputs,o.adapter.UPPER)
            archive=o.development_logits(root,'CANDIDATE_TRAIN',context['truth']['issue_ns'],arrays,counts)
            summary=metrics.summarize(logits=outputs,truth={k:context['truth'][k]for k in('side_up','activity')},masks=masks,
                issue_ns=context['truth']['issue_ns'],prior=context['prior'],target_start_ns=context['truth']['target_start_ns'])
            after=train.checkpoint_proof(make(cursor));need(after==before,'FROZEN_TRAIN_ARCHIVE_METRICS_FULL10_UNCHANGED');engine.qualified.require_outside(outside,engine.qualified.outside_state(model));bounded()
            record={'checkpoint':plan['checkpoint'],'population':'original_exact_whole_TRAIN_2021_2025','original_score':score,'metrics':summary,'paired_archive':archive,
                'full10_before':before,'full10_after':after,'checkpoint_state_unchanged':True,'forward_state_checks':checks,'truth_sha256':context['truth_sha256'],
                'shared_feature_archive_contains_development_rows':True,'development_VAL_truth_payload_decodes':0,'development_VAL_model_forward_rows':0}
            report=o.development_publish(root,'CANDIDATE_TRAIN_SCORE.json',record)
    finally:
        for hook in hooks:hook.remove()
    need(counts==plan['limits'],'FROZEN_TRAIN_EXACT_COUNTS')
    return {'status':'PASS_FROZEN_COMPLETED_CHECKPOINT_WHOLE_TRAIN_READOUT','score':report,'counts':counts,'TRAIN_rows':354550,'TEST_used':False,'calibration_fit_performed':False}


def run(plan_path,plan_sha256):
    from gx1.contracts.gx1_capped_execution_v1 import require_native_ta_frozen_train_readout_execution
    execution=require_native_ta_frozen_train_readout_execution(plan_sha256=plan_sha256)
    observed=inspect(plan_path=plan_path,plan_sha256=plan_sha256,admitted=True);p=observed['plan_value'];b=observed['plan'];live=observed['live_runtime'];policy=observed['policy'];root=Path(p['output_root']);root.mkdir(exist_ok=False)
    claim=o.development_publish(root,'CLAIM.json',{'plan':b,'policy_at_claim':policy,'execution':execution,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False})
    began=time.monotonic();report=error=None;handlers={s:signal.getsignal(s)for s in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    def stop(sig,*_):raise InterruptedError('FROZEN_TRAIN_READOUT_SIGNAL_'+str(sig))
    for s in handlers:signal.signal(s,stop)
    signal.setitimer(signal.ITIMER_REAL,p['execution']['internal_seconds'])
    try:
        allowed={str(Path(v['path']).resolve())for v in p['inputs'].values()if Path(v['path']).suffix in('.npz','.pt')};allowed.update(str(root/n)for n in ARCHIVES)
        sys.addaudithook(lambda event,args:o.development_io_audit(allowed,event,args))
        for v in p['inputs'].values():need(ref(v['path'])==v,'FROZEN_TRAIN_BEFORE_INPUT_SHA')
        report=evaluate(p,b,live,root=root);need(core.common.firewall_state()['denied_attempts']==0,'FROZEN_TRAIN_ZERO_FIREWALL')
    except BaseException as exc:error=type(exc).__name__+': '+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);checks,observations=campaign.bookends(p,b,policy,live);denied=install_native_m5_direction_io_firewall()['denied_attempts']
        error=error or(None if all(checks.values())and denied==0 else'FROZEN_TRAIN_BOOKEND_OR_FIREWALL_FAILED')
        result=o.development_publish(root,'RESULT.json',{'status':'COMPLETE_NATIVE_TA_FROZEN_TRAIN_READOUT'if error is None else'FAILED_CONSUMED',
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
        from gx1.contracts.gx1_capped_execution_v1 import require_native_ta_frozen_train_readout_execution
        require_native_ta_frozen_train_readout_execution(plan_sha256=digest)
        print(json.dumps({'status':'PREFLIGHT_NATIVE_TA_FROZEN_TRAIN_READOUT_METADATA_ONLY','plan':{'path':path,'sha256':digest},
            'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':False}));return
    print(json.dumps(run(path,digest)))


if __name__=='__main__':main()


