"""Bounded qualified-fold execution helpers; caller owns exact plan/admission and lifecycle.

All model, loss, optimizer-step, checkpoint/full10 and scoring mathematics are
owned by existing native modules. No prior fullTRAIN weights initialize OOF.
"""
from pathlib import Path
import copy,io,time
import numpy as np

DATA_COUNTS={'feature_cache_payload_loads':1,'target_archive_loads':1,'truth_fields_decoded':14,
 'normalization_fits':4,'prior_fits':4,'target_projections':8,'projection_archive_writes':8,
 'projection_archive_readbacks':8,'projection_certificates':8,'fold_manifests':4,
 'feature_packet_gathers':0,'input_binding_writes':4}
EXTRA_COUNTS=('model_constructions','optimizer_constructions','model_forwards','backbone_forwards',
 'readout_forwards','scoring_forwards','optimizer_steps','backward_calls','observer_records','skipped_batches',
 'checkpoint_loads','model_restores','checkpoint_writes','checkpoint_prepublication_loads',
 'checkpoint_readbacks','checkpoint_receipt_writes','logit_archive_writes','logit_archive_readbacks',
 'TRAIN_context_rows','OOF_context_rows','TRAIN_forward_rows','OOF_forward_rows',
 'calibration_fits','TEST_rows','M1_rows','GC_rows')


def need(ok,reason):
 if not bool(ok):raise ValueError('OOF_RUNTIME_'+reason)


def checkpoint_names(p):
 k=p['kind'];start=p.get('starting_cursor',0);end=p.get('ending_cursor',0)
 if k=='data':return []
 if k=='initial':return ['FACTORY_INITIAL.pt']
 if k=='warm':return ['INITIAL.pt','CURSOR002.pt','CURSOR003.pt']
 if k=='cold':return ['REPLAYED_CURSOR003.pt']
 return (['INITIAL.pt']if start==0 else[])+['UPDATE%06d.pt'%i for i in range(start+1,end)if i%256==0]+(['PASS1_COMPLETE.pt']if k in('c1','o1')else['PRE_SCORE.pt','PASS2_COMPLETE.pt'])


def limits(p):
 out=dict.fromkeys(tuple(DATA_COUNTS)+EXTRA_COUNTS,0);k=p['kind']
 if k=='data':out.update(DATA_COUNTS);return out
 if k in('meta','readout'):
  out.update(dict.fromkeys(('fitted_parameters','raw_OOF_archive_loads','raw_logit_arrays_decoded',
   'raw_axis_truth_mask_arrays_decoded','calibration_model_writes','calibration_model_readbacks',
   'meta_seal_writes','meta_seal_readbacks','profile_readout_passes','profile_report_writes',
   'profile_report_readbacks','prediction_context_writes','prediction_context_readbacks'),0))
  folds=2 if k=='meta'else 1
  out.update(target_archive_loads=folds,truth_fields_decoded=14*folds,
   raw_OOF_archive_loads=2*folds,raw_logit_arrays_decoded=4*folds,raw_axis_truth_mask_arrays_decoded=14*folds)
  if k=='meta':out.update(calibration_fits=1,fitted_parameters=35,calibration_model_writes=1,
   calibration_model_readbacks=1,meta_seal_writes=1,meta_seal_readbacks=1)
  else:out.update(profile_readout_passes=4,profile_report_writes=1,profile_report_readbacks=1,
   prediction_context_writes=1,prediction_context_readbacks=1)
  return out
 m=p['fold_metadata']['manifest_value'];fit=m['fit'];score=m['score'];n=fit['rows'];b=(n+255)//256
 update=p['ending_cursor']-p['starting_cursor'];second=k in('c2','o2');scoring=b if k=='initial'else b+(score['rows']+255)//256 if second else 0
 out.update(feature_cache_payload_loads=1,target_archive_loads=1+int(second),truth_fields_decoded=14*(1+int(second)),
  model_constructions=1,optimizer_constructions=1,TRAIN_context_rows=n,OOF_context_rows=score['rows']if second else 0,
  model_forwards=update+scoring,backbone_forwards=update+scoring,readout_forwards=update+scoring,
  scoring_forwards=scoring,feature_packet_gathers=update+scoring,optimizer_steps=update,backward_calls=update,observer_records=update,
  checkpoint_loads=int('restore_checkpoint'in p['inputs']),model_restores=int('restore_checkpoint'in p['inputs']))
 order=p.get('batch_order',[]);training_rows=sum(min(96,n-order[i]*96)for i in range(p['starting_cursor'],p['ending_cursor']))
 out['TRAIN_forward_rows']=training_rows+(n if k=='initial'or second else 0);out['OOF_forward_rows']=score['rows']if second else 0
 c=len(checkpoint_names(p))
 for key in ('checkpoint_writes','checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes'):out[key]=c
 out['logit_archive_writes']=out['logit_archive_readbacks']=1 if k=='initial'else 2 if second else 0
 return out


def run_nn(plan,binding,root,live,counts):
 import torch
 from contextlib import ExitStack
 from unittest.mock import patch
 from gx1.audit import native_future_state_accuracy_bias_evaluation_v1 as old
 from gx1.audit import native_future_state_oof_prefix_data_v1 as data
 from gx1.audit import native_future_state_oof_prefix_mechanics_v1 as mechanics
 from gx1.audit.native_future_state_step_observer_v1 import NativeFutureStateStepObserver
 from gx1.contracts.market_state_ta_integrated_model_v1 import build_native_future_state_model
 core,train,owner=old.core,old.train,old.o;kind=plan['kind'];started=time.monotonic()
 ctx=data.load_context(plan['fold_manifest'],population='fit');counts.update(feature_cache_payload_loads=1,target_archive_loads=1,truth_fields_decoded=14,TRAIN_context_rows=ctx['rows'])
 need(ctx['manifest']==plan['fold_manifest']and mechanics.make_schedule(ctx)==plan['canonical_schedule'],'ACTUAL_FOLD_SCHEDULE')
 val=None
 if kind in('c2','o2'):
  val=data.load_context(plan['fold_manifest'],population='score',shared_provider=ctx['provider'])
  need(val['provider']is ctx['provider']and val['feature_archive_decodes']==0,'SHARED_PROVIDER')
  counts['target_archive_loads']+=1;counts['truth_fields_decoded']+=14;counts['OOF_context_rows']=val['rows']
 core.future_cuda_seed_and_runtime({'recipe':plan['recipe'],'metadata':{'runtime':live}})
 model=build_native_future_state_model(input_normalization=ctx['normalization'],input_binding=ctx['input_binding'],
  architecture=plan['architecture'],device=torch.device('cuda'),train_prior=ctx['prior'],target_contract=ctx['target_contract'],
  backbone_gradient_policy=None,training_objective='M5_side_mean');counts['model_constructions']+=1
 optimizer=torch.optim.AdamW(model.parameters(),**plan['recipe']['optimizer']);counts['optimizer_constructions']+=1
 need(model.research_objective==plan['model_contract']and not optimizer.state,'GENUINE_FRESH_FACTORY')
 fresh=old.engine.qualified.outside_state(model);fresh_model=core.state_sha(model.state_dict());fresh_rng=core.state_sha(core.training_rng())
 if kind!='initial':
  initial=owner.read(plan['initial_reference'])
  need(initial['fit_manifest']==plan['fold_manifest']and initial['model_contract_sha256']==plan['model_contract']['contract_sha256']
   and fresh_model==initial['model_state_sha256']and fresh_rng==initial['rng_sha256']and fresh==initial['outside'],'OWN_FOLD_INITIAL_NOT_CHECKPOINT_INITIALIZER')
 phase={'role':'FIT','score':False};hooks=[];steps=[];scores={};cursor=0;receipts={};state_proofs=[]
 if kind!='initial':scores['INITIAL']=plan['initial_score']
 origin=plan.get('original_plan')or binding

 def bounded():
  need(set(counts)==set(plan['limits'])and all(type(v)is int and 0<=v<=plan['limits'][k]for k,v in counts.items()),'EXACT_OPERATION_BOUND')
  need(torch.cuda.max_memory_reserved()<=plan['execution']['cuda_peak_reserved_bytes_max'],'VRAM_BOUND')

 def hook(key):
  def record(_module,args):
   counts[key]+=1
   if key=='model_forwards'and phase['score']:counts['scoring_forwards']+=1
   if key=='readout_forwards':
    n=int(args[0].shape[0]);counts['TRAIN_forward_rows'if phase['role']=='FIT'else'OOF_forward_rows']+=n
   bounded()
  return record

 for module,key in ((model,'model_forwards'),(model.backbone,'backbone_forwards'),(model.readout,'readout_forwards')):hooks.append(module.register_forward_pre_hook(hook(key)))
 def make(at):
  need(at==len(steps),'AUTHENTIC_STEP_PREFIX')
  return train.make_checkpoint(model,optimizer,trajectory=plan['trajectory'],original_plan_ref=origin,
   lane='oof_'+('warm'if kind=='cold'else kind),cursor=at,steps=copy.deepcopy(steps),scores=copy.deepcopy(scores),producer_runtime=live)

 def checkpoint(name):
  need(name in checkpoint_names(plan)and name not in receipts,'DECLARED_CHECKPOINT')
  before=train.checkpoint_proof(make(cursor));outside=old.engine.qualified.outside_state(model)
  receipt=owner.development_checkpoint(root,name,make(cursor),counts,binding)
  after=train.checkpoint_proof(make(cursor));after_out=old.engine.qualified.outside_state(model)
  need(before==after and outside==after_out and after_out['grad_none'],'CHECKPOINT_FULL10_OUTSIDE_IO')
  state_proofs.append(owner.development_publish(root,Path(name).stem+'_STATE_PROOF.json',{'before':before,'after':after,'outside_before':outside,'outside_after':after_out,'all10_unchanged':True,'checkpoint_receipt':receipt}))
  receipts[name]=receipt;bounded();return receipt

 def archive(label,context,outputs):
  from gx1.contracts.market_state_ta_integrated_objective_v1 import _native_future_state_truth
  masks=_native_future_state_truth(context['truth'],rows=context['rows'],fold_upper_ns=context['fold_upper_ns'],target_contract=context['target_contract'])
  arrays={k:outputs[k]for k in('side_logits','activity_logits')}
  arrays.update(issue_ns=context['truth']['issue_ns'],source_rows=context['source_rows'],target_start_ns=context['truth']['target_start_ns'],
   side_up=context['truth']['side_up'],activity=context['truth']['activity'],side_mask=masks['side'],activity_mask=masks['activity'])
  stream=io.BytesIO();np.savez_compressed(stream,**arrays);raw=stream.getvalue();stream.close()
  b=owner.development_publish(root,label+'_LOGITS.npz',raw);counts['logit_archive_writes']+=1
  with np.load(b['path'],allow_pickle=False)as saved:
   need(set(saved.files)==set(arrays)and all(saved[k].dtype==a.dtype and saved[k].shape==a.shape and np.array_equal(saved[k],a)for k,a in arrays.items()),'OUTPUT_ARCHIVE_READBACK')
  counts['logit_archive_readbacks']+=1;bounded();return b

 def scoring(label,context,initial):
  nonlocal phase
  phase={'role':context['population_role'],'score':True};before=train.checkpoint_proof(make(cursor));outside=old.engine.qualified.outside_state(model)
  # BEGIN OOF ALLOCATOR BEFORE SCORE 20261201
  allocator_before=train.release_phase_allocator_cache(model,optimizer,label='OOF_'+label+'_BEFORE_SCORE')
  # END OOF ALLOCATOR BEFORE SCORE 20261201
  report,outputs=mechanics.score(model,context,initial=initial,batch_rows=256)
  # BEGIN OOF ALLOCATOR AFTER SCORE 20261201
  allocator_after=train.release_phase_allocator_cache(model,optimizer,label='OOF_'+label+'_AFTER_SCORE')
  report['allocator_boundaries']=[allocator_before,allocator_after]
  # END OOF ALLOCATOR AFTER SCORE 20261201
  need(before==train.checkpoint_proof(make(cursor))and outside==old.engine.qualified.outside_state(model),'SCORE_FULL10_NONMUTATION')
  logits=archive(label,context,outputs);b=owner.development_publish(root,label+'_SCORE.json',{**report,'logits':logits,'label':label,'fold_manifest':plan['fold_manifest']})
  phase={'role':'FIT','score':False};return b,logits

 observer=NativeFutureStateStepObserver(fold_upper_ns=ctx['fold_upper_ns'])
 real_gather=type(ctx['provider']).gather
 def gathered(self,*args,**kwargs):
  need(self is ctx['provider'],'ONLY_BOUND_PROVIDER');counts['feature_packet_gathers']+=1;bounded();return real_gather(self,*args,**kwargs)
 try:
  with patch.object(type(ctx['provider']),'gather',gathered):
   if 'restore_checkpoint'in plan['inputs']:
    receipt=owner.read(plan['inputs']['restore_receipt']);cp=torch.load(plan['inputs']['restore_checkpoint']['path'],map_location='cpu',weights_only=True);counts['checkpoint_loads']+=1
    need(receipt['checkpoint']==plan['inputs']['restore_checkpoint']and train.checkpoint_proof(cp)==receipt['proof']and receipt['original_plan']==origin,'AUTHENTIC_PARENT_BEFORE_COPY')
    train.strict_restore(model,optimizer,cp,trajectory=plan['trajectory'],original_plan_ref=origin,expected_cursor=plan['starting_cursor'],current_runtime=live,expected_state_proof=receipt['proof'])
    counts['model_restores']+=1;steps=copy.deepcopy(cp['steps']);scores=copy.deepcopy(cp['scores']);cursor=plan['starting_cursor'];del cp
    need(train.checkpoint_proof(make(cursor))==receipt['proof'],'RESTORED_FULL10_EXACT')
   else:need(plan['starting_cursor']==0,'FRESH_START_ONLY')
   if kind=='initial':
    score_ref,logits=scoring('INITIAL',ctx,True);scores['INITIAL']=score_ref;cpref=checkpoint('FACTORY_INITIAL.pt')
    factory=owner.development_publish(root,'FACTORY_REFERENCE.json',{'fit_manifest':plan['fold_manifest'],'model_contract_sha256':plan['model_contract']['contract_sha256'],
     'model_state_sha256':fresh_model,'rng_sha256':fresh_rng,'outside':fresh,'initial_score':score_ref,'initial_checkpoint':cpref,'whole_prefix_rows':ctx['rows'],
     'actual_full_prefix_NN_forwards':(ctx['rows']+255)//256,'initial_only':True,'optimizer_updates':0,'fresh_factory_not_old_weights':True})
    result={'initial_reference':factory,'initial_score':score_ref,'initial_logits':logits}
   else:
    if 'INITIAL.pt'in checkpoint_names(plan):checkpoint('INITIAL.pt')
    began_steps=counts['optimizer_steps'];start=time.monotonic()
    for i in range(plan['starting_cursor'],plan['ending_cursor']):
     take_index=plan['batch_order'][i];take=np.arange(take_index*96,min((take_index+1)*96,ctx['rows']),dtype=np.int64)
     need(len(take)>0 and train.array_sha(ctx['source_rows'][take])==plan['canonical_schedule']['batch_source_rows_sha256'][take_index]
      and train.array_sha(ctx['truth']['issue_ns'][take])==plan['canonical_schedule']['batch_issue_ns_sha256'][take_index],'ACTUAL_FIXED_BATCH_AXIS')
     current=data.packet(ctx,take);before_rng=core.state_sha(core.training_rng())
     record=core.future_cuda_step(model,optimizer,current,plan,counts,i,observer=observer,fold_upper_ns=ctx['fold_upper_ns'])
     need(before_rng!=core.state_sha(core.training_rng())and observer._pending is None,'ACTUAL_TRAIN_RNG_AND_OBSERVER')
     counts['observer_records']+=1
     record['skip_update']=False;record['full_clock_binding']={'logical_index':i,'full_batch_index':take_index,'rows':len(take),
      'full_schedule_sha256':plan['canonical_schedule']['contract_sha256'],'source_rows_sha256':train.array_sha(ctx['source_rows'][take]),'issue_ns_sha256':train.array_sha(ctx['truth']['issue_ns'][take])}
     steps.append(record);cursor=i+1
     need(old.engine.qualified.outside_state(model)==fresh,'TRAIN_OUTSIDE_MUTATION')
     if kind=='warm'and cursor in(2,3):checkpoint('CURSOR%03d.pt'%cursor)
     if kind in('c1','c2','o1','o2')and cursor<plan['ending_cursor']and cursor%256==0:checkpoint('UPDATE%06d.pt'%cursor)
     if cursor%256==0:
      print(__import__('json').dumps({'status':'OOF_TRAIN_PROGRESS','kind':kind,'logical_cursor':cursor,'ending_cursor':plan['ending_cursor'],'physical_updates':counts['optimizer_steps']-began_steps,'elapsed_seconds':time.monotonic()-start}),flush=True)
     bounded()
    if kind=='cold':
     target=owner.read(plan['inputs']['reference_receipt']);need(train.checkpoint_proof(make(cursor))==target['proof'],'COLD_NEXT_STEP_FULL10_BITEXACT');last=checkpoint('REPLAYED_CURSOR003.pt')
    elif kind=='warm':
     need(steps[1]['full_clock_binding']['rows']==ctx['rows']-96*(plan['canonical_schedule']['batches_per_pass']-1) and steps[1]['backbone_data_gradient_l2']>0,'LEARNED_REAL_FOLD_TAIL');last=receipts['CURSOR003.pt']
    elif kind in('c1','o1'):last=checkpoint('PASS1_COMPLETE.pt')
    else:
     checkpoint('PRE_SCORE.pt');post,postlogits=scoring('POSTFIT',ctx,False);oof,ooflogits=scoring('OOF',val,False)
     scores.update(POSTFIT=post,OOF=oof);last=checkpoint('PASS2_COMPLETE.pt')
    result={'last_checkpoint':last,'initial_reference':plan['initial_reference'],'initial_score':plan['initial_score']}
    if kind in('c2','o2'):result.update(postfit_score=post,postfit_logits=postlogits,OOF_score=oof,OOF_logits=ooflogits)
   need(counts==plan['limits'],'EXACT_COMPLETE_COUNTS')
   result.update(checkpoint_receipts=receipts,state_proofs=state_proofs,counts=dict(counts),fold_manifest=plan['fold_manifest'],
    elapsed_seconds=time.monotonic()-started,CUDA_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),CUDA_peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
    original_plan=origin,qualification_only=kind in('initial','warm','cold'),TEST_rows=0,new_normalization_or_prior_fits=0)
   return result
 finally:
  for h in hooks:h.remove()


def archive_names(plan):
 """Exact own binary outputs, used by IO and physical FINAL owners."""
 kind=plan['kind']
 if kind in('meta','readout'):return []
 if kind=='data':
  from gx1.audit.native_future_state_oof_prefix_data_v1 import artifact_names
  return [n for n in artifact_names()if Path(n).suffix=='.npz']
 return checkpoint_names(plan)+(['INITIAL_LOGITS.npz']if kind=='initial'else['POSTFIT_LOGITS.npz','OOF_LOGITS.npz']if kind in('c2','o2')else[])



def _cpu_bounded(plan,counts):
 need(set(counts)==set(plan['limits'])and all(type(v)is int and 0<=v<=plan['limits'][k]for k,v in counts.items()),'CPU_EXACT_OPERATION_BOUND')


def _cpu_population(plan,pair,counts):
 """Six/fewer declared archives only; reuse certified projection loader, no cache."""
 from gx1.audit import native_future_state_oof_prefix_data_v1 as data
 from gx1.models import native_chronological_oof_profile_v1 as profile
 owner,train,objective,_=data._owners()
 fold=pair['fold_id'];manifest_ref=plan['inputs'][fold+'_O_fold_manifest'];checked=data.metadata(manifest_ref)
 m=checked['manifest_value'];need(m['fold_id']==fold,'CPU_OWN_SCORE_FOLD')
 helper=data._helper(owner,checked['qualified_plan'])
 truth,rows=data._read_projection(owner,train,objective,helper,checked['qualified_plan'],checked['fold'],
  'score',m['score'],checked['certificates']['score'],m['target_contract'])
 need(len(train.all_tf_provider_hlc_truth_fields(m['target_contract']))==14,'EXACT_14_PROJECTED_TRUTH_FIELDS')
 counts['target_archive_loads']+=1;counts['truth_fields_decoded']+=14;_cpu_bounded(plan,counts)
 masks=objective._native_future_state_truth(truth,rows=len(rows),fold_upper_ns=m['score']['upper_ns'],target_contract=m['target_contract'])
 arrays={}
 expected={'side_logits','activity_logits','issue_ns','source_rows','target_start_ns','side_up','activity','side_mask','activity_mask'}
 axis={'issue_ns':truth['issue_ns'],'source_rows':rows,'target_start_ns':truth['target_start_ns'],
  'side_up':truth['side_up'],'activity':truth['activity'],'side_mask':masks['side'],'activity_mask':masks['activity']}
 for branch,role in(('C','control'),('O','candidate')):
  desc=pair[role];binding=plan['inputs'][fold+'_'+branch+'_raw_archive']
  need(binding==desc['raw_archive']and owner.ref(binding['path'])==binding,'CPU_DECLARED_RAW_ARCHIVE')
  with np.load(binding['path'],allow_pickle=False)as archive:
   need(set(archive.files)==expected,'CPU_EXACT_RAW_ARCHIVE_INVENTORY')
   raw={k:archive[k]for k in archive.files}
  need(owner.ref(binding['path'])==binding and all(raw[k].dtype==v.dtype and np.array_equal(raw[k],v)for k,v in axis.items()),'CPU_GENUINE_PAIRED_TRUTH_MASK_AXES')
  need(all(raw[k].dtype==np.float32 and raw[k].shape==(len(rows),5)and np.isfinite(raw[k]).all()for k in('side_logits','activity_logits')),'CPU_RAW_F32_LOGITS')
  arrays[role]={k:raw[k]for k in('side_logits','activity_logits')}
  counts['raw_OOF_archive_loads']+=1;counts['raw_logit_arrays_decoded']+=2;counts['raw_axis_truth_mask_arrays_decoded']+=7
  _cpu_bounded(plan,counts)
 population={'candidate_logits':arrays['candidate'],'control_logits':arrays['control'],
  'truth':{k:truth[k]for k in('side_up','activity')},'masks':{k:masks[k]for k in('side','activity')},
  'issue_ns':truth['issue_ns'],'source_rows':rows,'target_start_ns':truth['target_start_ns']}
 profile._population(population,pair)
 return population,{'truth':truth,'metadata':checked}


def run_meta(plan,binding,root,counts):
 from gx1.audit import native_future_state_oof_campaign_v1 as campaign
 from gx1.models import native_chronological_oof_profile_v1 as profile
 owner=campaign.o;began=time.monotonic();manifest=owner.read(plan['training_manifest'])
 need(plan['kind']=='meta'and plan['fold_id']is None and plan['meta_model_contract']==profile.model_contract()
  and manifest==campaign.canonical_meta_training_manifest(),'EXACT_META_MANIFEST')
 populations={}
 for pair in manifest['pairs']:
  population,_=_cpu_population(plan,pair,counts);populations[pair['fold_id']]=population
 counts['calibration_fits']+=1;_cpu_bounded(plan,counts)
 model=profile.fit_model(training_manifest=manifest,training_manifest_ref=plan['training_manifest'],populations=populations)
 parameters=profile._parameters(model);need(sum(x.size for x in parameters)==35,'EXACT_35_META_PARAMETERS')
 counts['fitted_parameters']=35
 modelref=owner.development_publish(root,'CALIBRATION_MODEL.json',model);counts['calibration_model_writes']+=1
 reloaded=owner.read(modelref);profile._parameters(reloaded);need(reloaded==model,'META_MODEL_JSON_READBACK');counts['calibration_model_readbacks']+=1
 seal={'schema_version':'gx1_native_ta_oof_meta_seal_v1','source_plan':binding,'source_design':plan['source_design'],
  'source_qualification':plan['source_qualification'],'training_manifest':plan['training_manifest'],
  'calibration_model':modelref,'calibration_model_sha256':model['model_sha256'],'parameter_count':35,
  'fit_fold_ids':['F1','F2'],'later_fold_ids':['F3','F4'],'OOF_rows':manifest['fit_rows'],
  'NN_forwards':0,'NN_parameter_updates':0,'normalization_fits':0,'prior_fits':0,
  'fixed_activity_probability_weight':.5,'TEST_rows':0,'refit_allowed':False}
 sealref=owner.development_publish(root,'META_SEAL.json',seal);counts['meta_seal_writes']+=1
 need(owner.read(sealref)==seal,'META_SEAL_JSON_READBACK');counts['meta_seal_readbacks']+=1
 _cpu_bounded(plan,counts);need(counts==plan['limits'],'CPU_EXACT_COMPLETE_COUNTS')
 return {'training_manifest':plan['training_manifest'],'calibration_model':modelref,'meta_seal':sealref,
  'counts':dict(counts),'elapsed_seconds':time.monotonic()-began,'TEST_rows':0,
  'new_normalization_or_prior_fits':0,'scope':'One35parameter fit only on sealed F1/F2 raw OOF; no NN operation or later-fold adaptation'}


def run_readout(plan,binding,root,counts):
 from gx1.audit import native_future_state_oof_campaign_v1 as campaign
 from gx1.models import native_chronological_oof_profile_v1 as profile
 from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import review_frozen_profile
 owner=campaign.o;began=time.monotonic();model=owner.read(plan['inputs']['meta_model']);seal=owner.read(plan['meta_seal'])
 need(plan['kind']=='readout'and plan['fold_id']in('F3','F4')and seal['calibration_model']==plan['inputs']['meta_model']
  and seal['calibration_model_sha256']==model['model_sha256'],'READOUT_PREBOUND_META')
 profile._parameters(model);profile._context(plan['prediction_context'],model)
 population,extra=_cpu_population(plan,plan['prediction_pair'],counts)
 outputs={'raw_C':{k:v.astype(np.float64)for k,v in population['control_logits'].items()},
  'raw_O':{k:v.astype(np.float64)for k,v in population['candidate_logits'].items()},
  'calibrated_O':profile.apply_calibration(model,candidate_logits=population['candidate_logits'],prediction_context=plan['prediction_context']),
  'pooled':profile.apply_pool(model,candidate_logits=population['candidate_logits'],control_logits=population['control_logits'],prediction_context=plan['prediction_context'])}
 m=extra['metadata']['manifest_value'];reports={}
 for label,logits in outputs.items():
  need(all(v.dtype==np.float64 and np.isfinite(v).all()for v in logits.values()),'READOUT_PRESERVE_F64')
  metrics=review_frozen_profile(logits=logits,truth=population['truth'],masks=population['masks'],
   issue_ns=population['issue_ns'],prior=extra['metadata']['prior'],target_start_ns=population['target_start_ns'],
   target_validity_ns=extra['truth']['validity_ns'],fold_upper_ns=m['score']['upper_ns'])
  reports[label]={'metrics':metrics,'output_sha256':{k:profile._array_sha(v)for k,v in logits.items()},
   'dtype':'float64','new_fit':False};counts['profile_readout_passes']+=1;_cpu_bounded(plan,counts)
 contextref=owner.development_publish(root,'PREDICTION_CONTEXT.json',plan['prediction_context']);counts['prediction_context_writes']+=1
 need(owner.read(contextref)==plan['prediction_context'],'READOUT_CONTEXT_JSON_READBACK');counts['prediction_context_readbacks']+=1
 value={'schema_version':'gx1_native_ta_oof_later_frozen_profile_readout_v1','fold_id':plan['fold_id'],
  'source_plan':binding,'meta_seal':plan['meta_seal'],'prediction_context':contextref,
  'normalization':m['normalization'],'prior':m['prior'],'fold_manifest':plan['fold_manifest'],
  'profiles':reports,'calibration_fits':0,'NN_forwards':0,'NN_parameter_updates':0,'TEST_rows':0,
  'scope':'Locked raw C/O, calibratedO and0.5activitypool on later internal chronological development; no recipe or threshold selection'}
 reportref=owner.development_publish(root,'PROFILE_READOUT.json',value);counts['profile_report_writes']+=1
 need(owner.read(reportref)==value,'READOUT_METRICS_JSON_READBACK');counts['profile_report_readbacks']+=1
 _cpu_bounded(plan,counts);need(counts==plan['limits'],'CPU_EXACT_COMPLETE_COUNTS')
 return {'profile_report':reportref,'prediction_context':contextref,'meta_seal':plan['meta_seal'],
  'counts':dict(counts),'elapsed_seconds':time.monotonic()-began,'TEST_rows':0,'new_normalization_or_prior_fits':0}


operation_limits=limits
