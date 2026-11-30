"""Bounded campaign segments using the qualified TA step and full10 checkpoint owners.

This module grants no admission. The launcher must authenticate each fresh
segment before this owner loads inputs or constructs a model. LAST continues
the campaign; BEST is selection metadata and is never reloaded during fit.
"""
from pathlib import Path
import copy,math
import numpy as np
from gx1.audit import native_future_state_m5_side_mean_full_train_v1 as qualified

core=qualified.core;train=qualified.train;o=qualified.o;need=qualified.need
read=o.read;ref=o.ref
CONTRACT={'schema_version':'gx1_native_m5_campaign_contract_v1','max_epochs':30,
    'metric':'development_VAL_M5_certified_side_mean_BCE','lower_is_better':True,
    'patience':3,'min_delta':0.0001,'baseline_is_initial_best':True,
    'TRAIN_rows':354550,'TRAIN_batch_rows':96,'batches_per_epoch':3694,
    'VAL_rows':34934,'VAL_batch_rows':256,'VAL_batches':137,'shuffle':False}
PHASES={'BASELINE_VAL_PENDING','TRAIN','VAL_PENDING','EPOCH_COMPLETE','EARLY_STOP','MAX_EPOCHS'}
TERMINAL={'EARLY_STOP','MAX_EPOCHS'}
STATE_KEYS={'campaign_id','qualification_only','phase','epoch','batch_in_epoch','global_optimizer_updates',
    'completed_epochs','baseline_metric','latest_metric','best_metric','best_epoch','best_checkpoint','bad_epochs','VAL_history'}



def campaign_schedule(canonical):
    need(canonical['rows']==354550 and canonical['batches_per_pass']==canonical['logical_batches']==3694
        and canonical['passes']==1 and canonical['drop_last']is canonical['shuffle']is False,'CAMPAIGN_CANONICAL_CLOCK')
    return train.seal({'schema_version':'gx1_native_m5_campaign_global_schedule_v1','rows':354550,
        'batch_rows':96,'batches_per_pass':3694,'passes':30,'logical_batches':30*3694,
        'optimizer_updates':30*3694,'update_flags':[True]*(30*3694),'shuffle':False,'drop_last':False,
        'canonical_schedule_sha256':canonical['contract_sha256']})


def checkpoint_names(plan):
    start=plan['starting_cursor'];end=plan['ending_cursor'];phase=plan['resume_phase'];names=[]
    if phase=='BASELINE_VAL_PENDING':names.append('INITIAL.pt')
    if plan['qualification_only']:
        names.extend('CURSOR%06d.pt'%j for j in range(start+1,end+1))
    else:
        names.extend('UPDATE%06d.pt'%j for j in range(start+1,end)if j%256==0)
        epoch=end//3694
        if phase!='VAL_PENDING':names.append('EPOCH%03d_PRE_VAL.pt'%epoch)
        names.append('EPOCH%03d_COMPLETE.pt'%epoch)
    need(len(names)==len(set(names)),'CAMPAIGN_UNIQUE_CHECKPOINT_NAMES')
    return names


def operation_limits(plan,*,validation_archive_count=0):
    baseline=plan['resume_phase']=='BASELINE_VAL_PENDING';qualification=plan['qualification_only']
    updates=plan['ending_cursor']-plan['starting_cursor']
    baseline_forwards=(plan['qualification_VAL_rows']+255)//256 if qualification and baseline else 137 if baseline else 0
    epoch_forwards=0 if qualification else 137
    val_context=baseline or not qualification;count=len(checkpoint_names(plan))
    limits=dict.fromkeys(qualified.LIMIT_KEYS,0)
    limits.update(model_constructions=1,optimizer_constructions=1,feature_cache_payload_loads=1,
        target_archive_loads=1+int(val_context),truth_fields_decoded=14*(1+int(val_context)),
        model_forwards=updates+baseline_forwards+epoch_forwards,backbone_forwards=updates+baseline_forwards+epoch_forwards,
        readout_forwards=updates+baseline_forwards+epoch_forwards,scoring_forwards=baseline_forwards+epoch_forwards,
        optimizer_steps=updates,backward_calls=updates,observer_records=updates,
        checkpoint_loads=int(plan.get('parent_campaign_checkpoint')is not None),
        model_restores=int(plan.get('parent_campaign_checkpoint')is not None),
        CONTROL_VAL_TEST_rows=34934*int(val_context))
    for k in('checkpoint_writes','checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes'):limits[k]=count
    limits.update(development_VAL_context_rows=34934*int(val_context),
        development_VAL_forward_rows=(plan['qualification_VAL_rows']if qualification and baseline else 34934*int(baseline))
            +(0 if qualification else 34934),TEST_rows=0,GC_rows=0,M1_rows=0)
    # BEGIN GX1 BATCH ORDER OPT IN 20261130
    need(type(validation_archive_count)is int and 0<=validation_archive_count<=2,'CAMPAIGN_VALIDATION_ARCHIVE_BOUND')
    limits['logit_archive_writes']=limits['logit_archive_readbacks']=validation_archive_count
    # END GX1 BATCH ORDER OPT IN 20261130
    return limits


def require_campaign_checkpoint_envelope(binding,*,initial_score,trajectory=None,original_binding=None):
    """Authenticate JSON-only phase/control/full10 bindings without decoding PT."""
    envelope=read(binding);generic=read(envelope['generic_receipt']);capsule=read(envelope['campaign_state'])
    state=require_capsule(capsule);cursor=state['global_optimizer_updates']
    need(envelope['schema_version']=='gx1_native_m5_campaign_checkpoint_receipt_v1'
        and envelope['campaign_state_sha256']==capsule['contract_sha256']and envelope['phase']==state['phase']
        and envelope['checkpoint']==generic['checkpoint']and envelope['proof']==generic['proof']
        and generic['logical_cursor']==generic['optimizer_updates']==cursor
        and generic['original_plan']==envelope['original_plan']and generic['execution_plan']==envelope['execution_plan']
        and generic['producer_lane']=='campaign'and type(envelope['qualification_only'])is bool
        and envelope['qualification_only']is state['qualification_only']
        and generic['proof']['scores']==core.state_sha({'INITIAL':initial_score,'campaign_state':capsule}),
        'CAMPAIGN_ENVELOPE_AUTHENTIC_STATE')
    if trajectory is not None:need(generic['trajectory_sha256']==trajectory['contract_sha256'],'CAMPAIGN_ENVELOPE_TRAJECTORY')
    if original_binding is not None:need(envelope['original_plan']==original_binding,'CAMPAIGN_ENVELOPE_ORIGIN')
    locator=envelope['locator'];path=Path(generic['checkpoint']['path'])
    need(locator=={'run_id':path.parent.name,'name':path.name,'cursor':cursor},'CAMPAIGN_ENVELOPE_LOCATOR')
    return {'envelope':envelope,'generic_receipt':generic,'capsule':capsule,'state':state,'checkpoint':generic['checkpoint']}


def compact_step(record):
    binding=record.get('full_clock_binding')
    need(record.get('skip_update')is False and type(binding)is dict
        and set(binding)=={'logical_index','full_batch_index','rows','full_schedule_sha256','source_rows_sha256','issue_ns_sha256'}
        and type(record.get('logical_step'))is int and record['logical_step']==binding['logical_index']+1,
        'CAMPAIGN_COMPACT_AUTHENTIC_STEP')
    return {'logical_step':record['logical_step'],'skip_update':False,'full_clock_binding':copy.deepcopy(binding)}

def finite_metric(value):
    need(type(value)in(int,float)and math.isfinite(value)and value>=0,'CAMPAIGN_FINITE_METRIC')
    return float(value)


def initial_state(campaign_id,*,qualification_only=False):
    need(type(campaign_id)is str and bool(campaign_id)and type(qualification_only)is bool,'CAMPAIGN_STATE_IDENTITY')
    return dict(campaign_id=campaign_id,qualification_only=qualification_only,phase='BASELINE_VAL_PENDING',
        epoch=1,batch_in_epoch=0,global_optimizer_updates=0,completed_epochs=0,baseline_metric=None,
        latest_metric=None,best_metric=None,best_epoch=None,best_checkpoint=None,bad_epochs=0,VAL_history=[])


def validate_state(state,*,batches_per_epoch=3694):
    need(type(state)is dict and set(state)==STATE_KEYS and state['phase']in PHASES
        and type(state['qualification_only'])is bool and type(state['campaign_id'])is str,'CAMPAIGN_STATE_SCHEMA')
    for key in('epoch','batch_in_epoch','global_optimizer_updates','completed_epochs','bad_epochs'):
        need(type(state[key])is int and state[key]>=0,'CAMPAIGN_TYPED_STATE_COUNTER')
    epoch=state['epoch'];batch=state['batch_in_epoch'];cursor=state['global_optimizer_updates']
    need(1<=epoch<=30 and 0<=batch<=batches_per_epoch and cursor==(epoch-1)*batches_per_epoch+batch,
        'CAMPAIGN_EPOCH_GLOBAL_CURSOR')
    completed=state['phase']in({'EPOCH_COMPLETE'}|TERMINAL)
    need(state['completed_epochs']==epoch if completed else state['completed_epochs']==epoch-1,
        'CAMPAIGN_COMPLETED_EPOCHS')
    if state['phase']=='BASELINE_VAL_PENDING':
        need(cursor==0 and state['best_checkpoint']is None and state['baseline_metric']is None
            and state['bad_epochs']==0 and state['VAL_history']==[],'CAMPAIGN_FRESH_BASELINE')
    else:
        for key in('baseline_metric','latest_metric','best_metric'):finite_metric(state[key])
        need(type(state['best_epoch'])is int and 0<=state['best_epoch']<=state['completed_epochs']
            and type(state['best_checkpoint'])is dict and set(state['best_checkpoint'])=={'locator','receipt'},
            'CAMPAIGN_BEST_IDENTITY')
        locator=state['best_checkpoint']['locator']
        need(type(locator)is dict and set(locator)=={'run_id','name','cursor'}and type(locator['cursor'])is int
            and locator['cursor']==state['best_epoch']*batches_per_epoch,'CAMPAIGN_BEST_CURSOR')
    if state['phase']in({'VAL_PENDING','EPOCH_COMPLETE'}|TERMINAL):need(batch==batches_per_epoch,'CAMPAIGN_PHASE_BOUNDARY')
    if state['phase']=='EARLY_STOP':need(state['bad_epochs']>=3,'CAMPAIGN_PATIENCE_BOUNDARY')
    if state['phase']=='MAX_EPOCHS':need(epoch==30 and state['bad_epochs']<3,'CAMPAIGN_MAX_EPOCH_BOUNDARY')
    return state


def state_capsule(state,*,batches_per_epoch=3694):
    validate_state(state,batches_per_epoch=batches_per_epoch)
    return train.seal(copy.deepcopy(state))


def require_capsule(value,*,batches_per_epoch=3694):
    need(type(value)is dict and train.seal({k:v for k,v in value.items()if k!='contract_sha256'})==value,
        'CAMPAIGN_STATE_CAPSULE_SHA')
    return validate_state(copy.deepcopy({k:v for k,v in value.items()if k!='contract_sha256'}),
        batches_per_epoch=batches_per_epoch)


def record_validation(state,metric,report_ref,locator,*,baseline=False,batches_per_epoch=3694):
    validate_state(state,batches_per_epoch=batches_per_epoch);metric=finite_metric(metric)
    need(type(report_ref)is dict and set(report_ref)=={'path','sha256'},'CAMPAIGN_VAL_REPORT_REF')
    if baseline:
        need(state['phase']=='BASELINE_VAL_PENDING','CAMPAIGN_BASELINE_ONCE')
        state.update(baseline_metric=metric,latest_metric=metric,best_metric=metric,best_epoch=0,
            best_checkpoint={'locator':locator,'receipt':None},phase='TRAIN')
        epoch=0
    else:
        need(state['phase']=='VAL_PENDING','CAMPAIGN_VAL_PENDING_ONLY');epoch=state['epoch']
        improved=metric<state['best_metric']-CONTRACT['min_delta']
        state.update(latest_metric=metric,completed_epochs=epoch,
            bad_epochs=0 if improved else state['bad_epochs']+1)
        if improved:state.update(best_metric=metric,best_epoch=epoch,best_checkpoint={'locator':locator,'receipt':None})
        state['phase']='EARLY_STOP'if state['bad_epochs']>=3 else'MAX_EPOCHS'if epoch==30 else'EPOCH_COMPLETE'
    state['VAL_history'].append({'epoch':epoch,'metric':metric,'report':copy.deepcopy(report_ref)})
    validate_state(state,batches_per_epoch=batches_per_epoch)


def authenticate_selected_checkpoint(state,locator,receipt):
    """Explicit metadata transition AFTER checkpoint IO invariants; no model copy."""
    if state['best_checkpoint']is not None and state['best_checkpoint']['locator']==locator:
        prior=state['best_checkpoint']['receipt']
        need(prior in(None,receipt),'CAMPAIGN_BEST_RECEIPT_CONFLICT')
        state['best_checkpoint']['receipt']=copy.deepcopy(receipt)


def execute_segment(state,*,ending_cursor,run_id,step,validate,checkpoint,
        checkpoint_event=None,batches_per_epoch=3694,qualification_only=False):
    """One epoch suffix or an explicitly bounded technical prefix. No auto-next."""
    validate_state(state,batches_per_epoch=batches_per_epoch)
    need(state['qualification_only']is qualification_only and state['phase']not in TERMINAL,'CAMPAIGN_NOT_TERMINAL')
    if state['phase']=='EPOCH_COMPLETE':
        need(state['epoch']<30,'CAMPAIGN_NO_31ST_EPOCH')
        state.update(epoch=state['epoch']+1,batch_in_epoch=0,phase='TRAIN')
    start=state['global_optimizer_updates'];epoch_end=state['epoch']*batches_per_epoch
    need(type(ending_cursor)is int and start<=ending_cursor<=epoch_end
        and(qualification_only or ending_cursor==epoch_end),'CAMPAIGN_ONE_EPOCH_SEGMENT')
    def publish(name):
        locator={'run_id':run_id,'name':name,'cursor':state['global_optimizer_updates']}
        receipt=checkpoint(name,state)
        authenticate_selected_checkpoint(state,locator,receipt)
        if checkpoint_event is not None:checkpoint_event(locator,receipt,copy.deepcopy(state))
        return receipt
    last=None
    if state['phase']=='BASELINE_VAL_PENDING':
        value=validate(True);locator={'run_id':run_id,'name':'INITIAL.pt','cursor':0}
        record_validation(state,value['metric'],value['report'],locator,baseline=True,batches_per_epoch=batches_per_epoch)
        last=publish('INITIAL.pt')
    if state['phase']=='TRAIN':
        while state['global_optimizer_updates']<ending_cursor:
            j=state['global_optimizer_updates'];step(j,j%batches_per_epoch)
            state['global_optimizer_updates']+=1;state['batch_in_epoch']+=1
            if qualification_only or state['global_optimizer_updates']%256==0 and state['global_optimizer_updates']<epoch_end:
                last=publish('CURSOR%06d.pt'%state['global_optimizer_updates']if qualification_only else'UPDATE%06d.pt'%state['global_optimizer_updates'])
        if qualification_only:
            need(ending_cursor<epoch_end,'CAMPAIGN_TECHNICAL_PREFIX_NEVER_EPOCH')
            return {'status':'TECHNICAL_PREFIX_COMPLETE','state':copy.deepcopy(state),'last_checkpoint':last}
        state['phase']='VAL_PENDING';last=publish('EPOCH%03d_PRE_VAL.pt'%state['epoch'])
    need(state['phase']=='VAL_PENDING'and ending_cursor==epoch_end,'CAMPAIGN_VALIDATION_BOUNDARY')
    value=validate(False);name='EPOCH%03d_COMPLETE.pt'%state['epoch']
    locator={'run_id':run_id,'name':name,'cursor':ending_cursor}
    record_validation(state,value['metric'],value['report'],locator,batches_per_epoch=batches_per_epoch)
    last=publish(name)
    return {'status':state['phase'],'state':copy.deepcopy(state),'last_checkpoint':last}


def require_campaign_checkpoint(checkpoint,receipt,capsule,*,trajectory,original_binding,initial_score,expected_cursor,batches_per_epoch=3694):
    """Pure metadata/full10 binding check before any parameter copy."""
    state=require_capsule(capsule,batches_per_epoch=batches_per_epoch)
    need(receipt['schema_version']=='gx1_native_m5_campaign_checkpoint_receipt_v1'
        and receipt['campaign_state_sha256']==capsule['contract_sha256']
        and receipt['phase']==state['phase']and state['global_optimizer_updates']==expected_cursor
        and checkpoint['scores']=={'INITIAL':initial_score,'campaign_state':capsule}
        and checkpoint['trajectory']==trajectory and checkpoint['producer']['original_plan']==original_binding
        and checkpoint['producer']['lane']=='campaign'
        and checkpoint['position']==train.position(trajectory['schedule'],expected_cursor)
        and train.checkpoint_proof(checkpoint)==receipt['proof'],'CAMPAIGN_CHECKPOINT_AUTHENTIC_FULL10')
    need(state['phase']not in TERMINAL and type(receipt.get('qualification_only'))is bool
        and receipt['qualification_only']is state['qualification_only'],'CAMPAIGN_TERMINAL_NOT_CONTINUATION')
    return state


def validate_step_prefix(checkpoint,canonical,*,batch_order=None):
    # BEGIN GX1 BATCH ORDER OPT IN 20261130
    if batch_order is not None:
        require_batch_order(batch_order,canonical)
        need(len(checkpoint['steps'])<=len(batch_order['logical_original_batch_ids']),'CAMPAIGN_ORDER_PREFIX_BOUND')
    # END GX1 BATCH ORDER OPT IN 20261130
    for j,record in enumerate(checkpoint['steps']):
        index=j%3694 if batch_order is None else batch_order['logical_original_batch_ids'][j];expected={'logical_index':j,'full_batch_index':index,'rows':min(96,354550-index*96),
            'full_schedule_sha256':canonical['contract_sha256'],'source_rows_sha256':canonical['batch_source_rows_sha256'][index],
            'issue_ns_sha256':canonical['batch_issue_ns_sha256'][index]}
        need(record.get('full_clock_binding')==expected and record.get('skip_update')is False,'CAMPAIGN_ORIGINAL_GLOBAL_PREFIX')


def evaluate_validation(model,context,validation_owner,*,make_checkpoint,cursor,counts,root,label,qualification_rows=None):
    """One genuine ordered VAL sweep; no optimizer, RNG or buffer cleanup."""
    import torch
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _native_future_state_truth
    # BEGIN GX1 CONDITIONAL SIDE VAL METRICS 20261130
    from gx1.contracts.market_state_ta_integrated_objective_v1 import TIMEFRAMES
    metric_tasks=(('conditional_side','side_logits','side','side_up','UP','DOWN'),
        ('activity','activity_logits','activity','activity','ACTIVE','FLAT'))
    metric_confusion=np.zeros((len(metric_tasks),len(TIMEFRAMES),4),dtype=np.int64)
    metric_brier_sums=np.zeros((len(metric_tasks),len(TIMEFRAMES)),dtype=np.float64)
    metric_probability_sums=np.zeros((len(metric_tasks),len(TIMEFRAMES)),dtype=np.float64)
    # END GX1 CONDITIONAL SIDE VAL METRICS 20261130
    rows=len(context['source_rows']);take_rows=np.arange(rows,dtype=np.int64)
    if qualification_rows is not None:
        need(type(qualification_rows)is int and 0<qualification_rows<=rows,'CAMPAIGN_QUAL_VAL_BOUND')
        take_rows=take_rows[:qualification_rows]
    else:need(rows==CONTRACT['VAL_rows'],'CAMPAIGN_WHOLE_VAL_ROWS')
    before=train.checkpoint_proof(make_checkpoint(cursor));outside=qualified.outside_state(model)
    expected={'named_modes':outside['named_modes'],'nonpersistent_buffers_sha256':outside['nonpersistent_buffers_sha256'],
        'RNG_sha256':before['rng_state'],'model_state_sha256':before['model_state']}
    persistent=set(model.state_dict());total=0.0;support=0;checks=[];began=counts['model_forwards'];primary=None
    model.eval()
    try:
        with torch.no_grad():
            batches=core.all_score_batches(take_rows,256)
            for j,take in enumerate(batches):
                packet=validation_owner.packet(context,take)
                masks=_native_future_state_truth(packet['truth'],rows=len(take),fold_upper_ns=context['fold_upper_ns'],
                    target_contract=context['target_contract'])
                output,_,_=core.future_cuda_forward(model,packet['features'])
                logits=output['side_logits'];known=torch.as_tensor(masks['side'][:,0],device=logits.device)
                truth=torch.as_tensor(packet['truth']['side_up'][:,0],dtype=torch.float32,device=logits.device)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits[:,0],truth,reduction='none')
                need(bool(torch.isfinite(loss).all()),'CAMPAIGN_VAL_NONFINITE')
                total+=float(loss[known].double().sum());support+=int(known.sum())
                # BEGIN GX1 CONDITIONAL SIDE VAL METRICS 20261130
                # Same forward, fixed thresholds, each task's own known-label mask.
                for q,(_task,output_key,mask_key,truth_key,_positive,_negative)in enumerate(metric_tasks):
                    task_logits=output[output_key]
                    task_known=torch.as_tensor(masks[mask_key],device=task_logits.device)
                    task_true=torch.as_tensor(packet['truth'][truth_key],device=task_logits.device)
                    predicted_positive=task_logits>=0
                    confusion=torch.stack(((task_known&predicted_positive&task_true).sum(dim=0),
                        (task_known&~predicted_positive&~task_true).sum(dim=0),
                        (task_known&predicted_positive&~task_true).sum(dim=0),
                        (task_known&~predicted_positive&task_true).sum(dim=0)),dim=1)
                    probability=torch.sigmoid(task_logits)
                    brier=torch.where(task_known,(probability.double()-task_true.double()).square(),0.0).sum(dim=0)
                    probability_sum=torch.where(task_known,probability.double(),0.0).sum(dim=0)
                    panel=torch.cat((confusion.double(),brier[:,None],probability_sum[:,None]),dim=1).cpu().numpy()
                    metric_confusion[q]+=panel[:,:4].astype(np.int64);metric_brier_sums[q]+=panel[:,4];metric_probability_sums[q]+=panel[:,5]
                    del task_logits,task_known,task_true,predicted_positive,confusion,probability,brier,probability_sum,panel
                # END GX1 CONDITIONAL SIDE VAL METRICS 20261130
                checks.append(qualified.cold.initial_owner.forward_state_checks(model,expected,persistent,check_model=j+1==len(batches)))
                del packet,output,loss,logits,known,truth
        need(support>0,'CAMPAIGN_VAL_ZERO_M5_SIDE_SUPPORT')
    except BaseException as exc:primary=exc;raise
    finally:
        model.train(True)
        if primary is None:
            need(train.checkpoint_proof(make_checkpoint(cursor))==before,'CAMPAIGN_VAL_FULL10_UNCHANGED')
            qualified.require_outside(outside,qualified.outside_state(model))
    counts['scoring_forwards']+=counts['model_forwards']-began
    counts['development_VAL_forward_rows']+=len(take_rows)
    report={'metric':total/support,'BCE_sum':total,'certified_M5_side_count':support,'rows':len(take_rows),
        'batches':len(batches),'metric_name':CONTRACT['metric'],'checkpoint_full10_unchanged':True,
        'forward_state_checks':checks,'qualification_only':qualification_rows is not None,'TEST_used':False}
    # BEGIN GX1 CONDITIONAL SIDE VAL METRICS 20261130
    for q,(task,_output,_mask,_truth,positive,negative)in enumerate(metric_tasks):
        per_tf={}
        for k,tf in enumerate(TIMEFRAMES):
            tp,tn,fp,fn=(int(v)for v in metric_confusion[q,k]);n=tp+tn+fp+fn
            true_positive=tp+fn;true_negative=tn+fp
            per_tf[tf]={'known_count':n,'true_'+positive:true_positive,'true_'+negative:true_negative,
                'predicted_'+positive:tp+fp,'predicted_'+negative:tn+fn,'TP':tp,'TN':tn,'FP':fp,'FN':fn,
                'correct_count':tp+tn,'accuracy':(tp+tn)/n if n else None,
                'always_'+positive+'_accuracy':true_positive/n if n else None,
                'always_'+negative+'_accuracy':true_negative/n if n else None,
                'majority_class_fraction':max(true_positive,true_negative)/n if n else None,
                'mean_probability_'+positive:float(metric_probability_sums[q,k])/n if n else None,
                'Brier_sum':float(metric_brier_sums[q,k]),'Brier_mean':float(metric_brier_sums[q,k])/n if n else None}
        report[task+'_metrics']={'schema_version':'gx1_native_m5_campaign_'+task+'_metrics_v1',
            'population':('same certified side_known mask; unknown side and FLAT excluded'if task=='conditional_side'
                else'same activity_known mask; unknown activity excluded; negative class is genuinely known FLAT'),
            'prediction_rule':task+'_logit>=0 means '+positive+'; exact zero ties are '+positive+'; no fitted threshold',
            'Brier_probability':'sigmoid of actual F32 logits, then F64 squared error and accumulation',
            'scope':'descriptive development VAL only; BCE selection and early stopping unchanged','per_TF':per_tf}
    # END GX1 CONDITIONAL SIDE VAL METRICS 20261130
    return {'metric':report['metric'],'report':o.development_publish(root,label+'_VAL.json',report)}


def run_segment(plan,binding,live,*,root,validation_owner,parent_checkpoint=None,parent_receipt=None,
        binding_validator=None,checkpoint_event=None,batch_order=None,validation_evaluator=None,validation_archive_count=0):
    """Authorized launcher entry; this owner never opens policy or grants admission."""
    need(callable(binding_validator),'CAMPAIGN_EXTERNAL_BINDING_VALIDATOR_REQUIRED')
    binding_validator(plan,binding,live,root)
    need(plan['campaign_contract']==(CONTRACT if batch_order is None else{**CONTRACT,'shuffle':True}) and plan['training_objective']=='M5_side_mean'
        and plan['recipe']['train_batch_rows']==96 and plan['recipe']['eval_batch_rows']==256
        and plan['schedule']['logical_batches']==30*3694 and plan['schedule']['batches_per_pass']==3694
        and plan['schedule']['passes']==30 and all(type(x)is bool and x for x in plan['schedule']['update_flags']),
        'CAMPAIGN_FIXED_CONTRACT')
    need(plan['limits']==operation_limits(plan,validation_archive_count=validation_archive_count),'CAMPAIGN_EXACT_OPERATION_BUDGET')
    # BEGIN GX1 BATCH ORDER OPT IN 20261130
    if batch_order is not None:
        require_batch_order(batch_order,plan['canonical_schedule'])
        need(plan['metadata']['trajectory'].get('batch_order')==batch_order
            and plan.get('batch_order')==batch_order and 0<=plan['starting_cursor']<=plan['ending_cursor']<=7388,'CAMPAIGN_ORDER_TRAJECTORY_AND_BOUND')
    need(validation_evaluator is None or callable(validation_evaluator),'CAMPAIGN_VALIDATION_EVALUATOR')
    # END GX1 BATCH ORDER OPT IN 20261130
    import torch
    from gx1.contracts.market_state_ta_integrated_model_v1 import build_native_future_state_model
    from gx1.audit.native_future_state_step_observer_v1 import NativeFutureStateStepObserver
    root=Path(root);counts=dict.fromkeys(plan['limits'],0)
    context=o.adapter.load_context(plan['physical_metadata'])
    counts['feature_cache_payload_loads']+=1;counts['target_archive_loads']+=1;counts['truth_fields_decoded']+=14
    batches=core.all_score_batches(np.arange(len(context['source_rows']),dtype=np.int64),96);canonical=plan['canonical_schedule']
    need(len(context['source_rows'])==354550 and len(batches)==3694,'CAMPAIGN_WHOLE_TRAIN_CONTEXT')
    for j,take in enumerate(batches):
        need(core.digest(context['source_rows'][take])==canonical['batch_source_rows_sha256'][j]
            and core.digest(context['truth']['issue_ns'][take])==canonical['batch_issue_ns_sha256'][j],'CAMPAIGN_WHOLE_CLOCK_BEFORE_MODEL')
    validation=None
    if plan['resume_phase']=='BASELINE_VAL_PENDING'or not plan['qualification_only']:
        validation=validation_owner.load_context(plan['inputs']['validation_manifest'],shared_provider=context['provider'])
        need(validation['provider']is context['provider']and validation['feature_archive_decodes']==0
            and validation['target_archive_decodes']==1,'CAMPAIGN_SHARED_FEATURE_PROVIDER')
        counts['feature_cache_payload_loads']+=validation['feature_archive_decodes']
        counts['target_archive_loads']+=validation['target_archive_decodes'];counts['truth_fields_decoded']+=14
        counts['CONTROL_VAL_TEST_rows']+=len(validation['source_rows']);counts['development_VAL_context_rows']+=len(validation['source_rows'])
    core.future_cuda_seed_and_runtime({'recipe':plan['recipe'],'metadata':{'runtime':live}})
    model=build_native_future_state_model(input_normalization=context['normalization'],input_binding=context['input_binding'],
        architecture=plan['physical_metadata']['architecture'],device=torch.device('cuda'),train_prior=context['prior'],
        target_contract=context['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean')
    counts['model_constructions']+=1;optimizer=torch.optim.AdamW(model.parameters(),**plan['recipe']['optimizer']);counts['optimizer_constructions']+=1
    saved=read(plan['initial_state'])['before']
    state={'lane':'campaign','technical_only':True,'plan':plan,'initial_reference':plan['initial_reference'],
        'saved_initial_outside':saved,'fresh':None,'observer':None}
    qualified.require_fresh(model,optimizer,state)
    need(model.research_objective==plan['model_contract'],'CAMPAIGN_EXACT_MODEL_CONTRACT')
    campaign=initial_state(plan['campaign_id'],qualification_only=plan['qualification_only']);steps=[];diagnostic_steps=[];proofs=[];receipts=[]
    trajectory=plan['metadata']['trajectory'];original=plan.get('campaign_binding')or binding
    def make(cursor):
        return train.make_checkpoint(model,optimizer,trajectory=trajectory,original_plan_ref=original,lane='campaign',
            cursor=cursor,steps=copy.deepcopy(steps),scores={'INITIAL':plan['initial_score'],'campaign_state':state_capsule(campaign)},
            producer_runtime=live)
    if parent_checkpoint is not None or parent_receipt is not None:
        need(parent_checkpoint is not None and parent_receipt is not None,'CAMPAIGN_PARENT_PAIR_REQUIRED')
        observed=require_campaign_checkpoint_envelope(parent_receipt,initial_score=plan['initial_score'],trajectory=trajectory,original_binding=original)
        envelope=observed['envelope'];generic=observed['generic_receipt']
        need(ref(parent_checkpoint['path'])==parent_checkpoint==envelope['checkpoint']==generic['checkpoint']
            and generic['proof']==envelope['proof']and generic['original_plan']==envelope['original_plan']==original
            and generic['producer_lane']=='campaign','CAMPAIGN_PARENT_PT_SHA')
        capsule=read(envelope['campaign_state']);cp=torch.load(parent_checkpoint['path'],map_location='cpu',weights_only=True)
        counts['checkpoint_loads']+=1
        campaign=require_campaign_checkpoint(cp,envelope,capsule,trajectory=trajectory,original_binding=original,
            initial_score=plan['initial_score'],expected_cursor=plan['starting_cursor'])
        need(campaign['qualification_only']is plan['qualification_only'],'CAMPAIGN_TECHNICAL_NEVER_MAIN_INITIALIZER')
        validate_step_prefix(cp,canonical,batch_order=batch_order)
        train.strict_restore(model,optimizer,cp,trajectory=trajectory,original_plan_ref=original,
            expected_cursor=plan['starting_cursor'],current_runtime=live,expected_state_proof=envelope['proof'])
        counts['model_restores']+=1;steps.extend(copy.deepcopy(cp['steps']))
        need(train.checkpoint_proof(make(plan['starting_cursor']))==envelope['proof'],'CAMPAIGN_RESTORED_FULL10_BEFORE_TRANSITION')
        authenticate_selected_checkpoint(campaign,envelope['locator'],parent_receipt);del cp
    else:need(plan['starting_cursor']==0 and plan['resume_phase']=='BASELINE_VAL_PENDING','CAMPAIGN_FRESH_ONLY')
    need(campaign['phase']==plan['resume_phase']and campaign['global_optimizer_updates']==plan['starting_cursor'],'CAMPAIGN_EXACT_RESUME_PHASE')
    state.update(starting_cursor=plan['starting_cursor'],full_batch_indices=list(range(3694))*30 if batch_order is None else batch_order['logical_original_batch_ids'],canonical_schedule=canonical,
        actual_full_clock_validated=True,boundaries=[],schedule=plan['schedule'])
    hooks=[]
    def bounded():
        need(all(type(v)is int and 0<=v<=plan['limits'][k]for k,v in counts.items()),'CAMPAIGN_OPERATION_LIMIT')
        need(torch.cuda.max_memory_reserved()<=plan['execution']['cuda_peak_reserved_bytes_max'],'CAMPAIGN_VRAM_CAP')
    def counter(key):
        def count(*_):counts[key]+=1;bounded()
        return count
    hooks=[model.register_forward_pre_hook(counter('model_forwards')),model.backbone.register_forward_pre_hook(counter('backbone_forwards')),
        model.readout.register_forward_pre_hook(counter('readout_forwards'))]
    def step(j,index):
        # BEGIN GX1 BATCH ORDER OPT IN 20261130
        if batch_order is not None:index=batch_order['logical_original_batch_ids'][j]
        # END GX1 BATCH ORDER OPT IN 20261130
        packet=o.adapter.packet(context,batches[index])
        record=qualified.step(model=model,optimizer=optimizer,packet=packet,plan=plan,counts=counts,
            logical_index=j,full_batch_index=index,state=state)
        steps.append(compact_step(record));diagnostic_steps.append(record);bounded()
    def checkpoint(name,control):
        capsule=state_capsule(control);capsule_ref=o.development_publish(root,Path(name).stem+'_CAMPAIGN_STATE.json',capsule)
        cursor=control['global_optimizer_updates'];before=train.checkpoint_proof(make(cursor));outside=qualified.outside_state(model)
        generic=o.development_checkpoint(root,name,make(cursor),counts,binding)
        after=train.checkpoint_proof(make(cursor));qualified.require_outside(outside,qualified.outside_state(model))
        need(before==after,'CAMPAIGN_CP_FULL10_IO_IMMUTABLE')
        receipt=read(generic);locator={'run_id':plan['run_id'],'name':name,'cursor':cursor}
        envelope={'schema_version':'gx1_native_m5_campaign_checkpoint_receipt_v1','checkpoint':receipt['checkpoint'],
            'generic_receipt':generic,'campaign_state':capsule_ref,'campaign_state_sha256':capsule['contract_sha256'],
            'proof':before,'phase':control['phase'],'locator':locator,'original_plan':original,'execution_plan':binding,
            'qualification_only':plan['qualification_only']}
        result=o.development_publish(root,Path(name).stem+'_CAMPAIGN.json',envelope)
        proofs.append({'before':before,'after':after,'receipt':result});receipts.append(result);bounded();return result
    def validate(baseline):
        # BEGIN GX1 BATCH ORDER OPT IN 20261130
        if validation_evaluator is not None:
            return validation_evaluator(model,validation,validation_owner,make_checkpoint=make,cursor=campaign['global_optimizer_updates'],
                counts=counts,root=root,label='BASELINE'if baseline else'EPOCH%03d'%campaign['epoch'],
                qualification_rows=plan['qualification_VAL_rows']if plan['qualification_only']else None)
        # END GX1 BATCH ORDER OPT IN 20261130
        return evaluate_validation(model,validation,validation_owner,make_checkpoint=make,cursor=campaign['global_optimizer_updates'],
            counts=counts,root=root,label='BASELINE'if baseline else'EPOCH%03d'%campaign['epoch'],
            qualification_rows=plan['qualification_VAL_rows']if plan['qualification_only']else None)
    error=None
    try:
        result=execute_segment(campaign,ending_cursor=plan['ending_cursor'],run_id=plan['run_id'],step=step,validate=validate,
            checkpoint=checkpoint,checkpoint_event=checkpoint_event,qualification_only=plan['qualification_only'])
        bounded();need(counts==plan['limits'],'CAMPAIGN_EXACT_SUCCESS_COUNTS')
        need(core.common.firewall_state()['denied_attempts']==0,'CAMPAIGN_ZERO_FIREWALL_DENIALS')
        result.update(counts=dict(counts),checkpoint_IO_proofs=proofs,checkpoint_receipts=receipts,
            full_final_state_proof=train.checkpoint_proof(make(campaign['global_optimizer_updates'])),
            step_boundaries=state['boundaries'],
            technical_weights_never_MAIN_initializer=plan['qualification_only'],best_weights_reloaded=False)
        return result
    except BaseException as exc:error=exc;raise
    finally:
        for hook in hooks:hook.remove()
        diagnostics=None
        try:diagnostics=o.development_publish(root,'CAMPAIGN_STEP_DIAGNOSTICS.json',{'steps':diagnostic_steps,'observer_reports':state['observer'].reports})
        except BaseException:
            if error is None:raise
        if error is None:result['step_diagnostics']=diagnostics
        evidence={'counts':counts,'step_diagnostics':diagnostics,'campaign_state':state_capsule(campaign),'checkpoint_IO_proofs':proofs,
            'checkpoint_receipts':receipts,'step_boundaries':state['boundaries'],'error':None if error is None else type(error).__name__+': '+str(error),
            'firewall_denied_attempts':core.common.firewall_state()['denied_attempts'],'state_reloaded_as_cleanup':False}
        try:o.development_publish(root,'CAMPAIGN_STATE_INVARIANTS.json',evidence)
        except BaseException:
            if error is None:raise
# BEGIN GX1 BATCH ORDER OPT IN 20261130

def require_batch_order(order,canonical):
    """Validate one frozen permutation repeated twice without touching global RNG."""
    need(type(order)is dict and order==train.seal({k:v for k,v in order.items()if k!='contract_sha256'})
        and order.get('schema_version')=='gx1_native_m5_fixed_whole_batch_order_v1'
        and order.get('canonical_schedule_sha256')==canonical['contract_sha256']
        and order.get('private_seed')==20261130 and order.get('authorized_passes')==2,'CAMPAIGN_BATCH_ORDER_CONTRACT')
    ids=order.get('logical_original_batch_ids');n=canonical['batches_per_pass']
    need(n==3694 and canonical['rows']==354550 and type(ids)is list and len(ids)==2*n
        and all(type(i)is int for i in ids)and sorted(ids[:n])==list(range(n))and ids[:n]==ids[n:],'CAMPAIGN_BATCH_ORDER_BIJECTION_REPEAT')
    expected=np.random.Generator(np.random.PCG64(20261130)).permutation(n).tolist()
    need(ids[:n]==expected,'CAMPAIGN_BATCH_ORDER_EXACT_PRIVATE_SEED')
    return order


def batch_order_engine_source_bridge(before):
    """Strip only the opt-in insertions and restore the qualified source bytes."""
    import hashlib,re
    need(ref(before['path'])==before,'CAMPAIGN_BATCH_ORDER_AUTHENTIC_ENGINE_BEFORE')
    raw=Path(__file__).read_bytes()
    pattern=rb'(?m)^([ \t]*)# BEGIN GX1 BATCH ORDER OPT IN 20261130\n.*?^\1# END GX1 BATCH ORDER OPT IN 20261130\n'
    restored,n=re.subn(pattern,b'',raw,flags=re.S)
    need(n==6,'CAMPAIGN_BATCH_ORDER_EXACT_INSERTED_BLOCKS')
    replacements=[('def operation_limits(plan):', 'def operation_limits(plan,*,validation_archive_count=0):'), ('def validate_step_prefix(checkpoint,canonical):', 'def validate_step_prefix(checkpoint,canonical,*,batch_order=None):'), ('index=j%3694;expected=', "index=j%3694 if batch_order is None else batch_order['logical_original_batch_ids'][j];expected="), ('binding_validator=None,checkpoint_event=None):', 'binding_validator=None,checkpoint_event=None,batch_order=None,validation_evaluator=None,validation_archive_count=0):'), ("plan['campaign_contract']==CONTRACT and", "plan['campaign_contract']==(CONTRACT if batch_order is None else{**CONTRACT,'shuffle':True}) and"), ("need(plan['limits']==operation_limits(plan),'CAMPAIGN_EXACT_OPERATION_BUDGET')", "need(plan['limits']==operation_limits(plan,validation_archive_count=validation_archive_count),'CAMPAIGN_EXACT_OPERATION_BUDGET')"), ('validate_step_prefix(cp,canonical)', 'validate_step_prefix(cp,canonical,batch_order=batch_order)'), ('full_batch_indices=list(range(3694))*30,canonical_schedule=canonical,', "full_batch_indices=list(range(3694))*30 if batch_order is None else batch_order['logical_original_batch_ids'],canonical_schedule=canonical,")]
    for old,new in replacements:
        old=old.encode();new=new.encode();need(restored.count(new)==1,'CAMPAIGN_BATCH_ORDER_EXACT_SIGNATURE_FRAGMENT')
        restored=restored.replace(new,old,1)
    need(restored==Path(before['path']).read_bytes(),'CAMPAIGN_BATCH_ORDER_ENGINE_REVERSE_BYTE_EXACT')
    return {'before_sha256':before['sha256'],'after_sha256':hashlib.sha256(raw).hexdigest(),
        'inserted_blocks':n,'default_legacy_engine_reverse_byte_exact':True,'model_step_loss_optimizer_and_original_validation_unchanged':True}
# END GX1 BATCH ORDER OPT IN 20261130
