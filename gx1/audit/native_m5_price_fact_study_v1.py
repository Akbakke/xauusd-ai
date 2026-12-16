"""Opt-in price-fact DATA/INITIAL/qualification runtime over existing native kernels.

No work at import. The canonical first-hit CLI supplies source/policy authority.
"""
from __future__ import annotations
from pathlib import Path
import contextlib,copy,hashlib,json,os,re,signal,stat,sys,time
import numpy as np

PRICE_KEYS=('net_price_mean_bps','net_price_nonzero_logit','net_price_up_logit')
PRICE_REPORT_NAMES={'model':'PRICE_FACT_METRICS_MODEL.json','own_INITIAL_F32':'PRICE_FACT_METRICS_INITIAL.json','frozen_TRAIN_F64':'PRICE_FACT_METRICS_TRAIN.json'}

def need(ok,why):
    if not bool(ok):raise ValueError('PRICE_FACT_STUDY_'+why)

def _old():
    main=sys.modules.get('__main__')
    if main is not None and Path(getattr(main,'__file__','')).name=='native_m5_first_hit_opportunity_study_v1.py'and hasattr(main,'_joint_context'):
        return main
    from gx1.audit import native_m5_first_hit_opportunity_study_v1
    return native_m5_first_hit_opportunity_study_v1

def _model_args(plan,docs):
    return dict(input_normalization=docs['normalization'],input_binding=docs['input_binding'],architecture=plan['architecture'],
        task_contract=docs['task_contract'],target_certificate=docs['target_certificate'],fit_statistics=docs['fit_statistics'],
        direction_path_task_contract=docs['direction_path_task_contract'],direction_path_fit_statistics=docs['direction_path_fit_statistics'],
        price_fact_task_contract=docs['price_fact_task_contract'],price_fact_fit_statistics=docs['price_fact_fit_statistics'])

def _price_context(plan,docs,counts):
    old=_old()
    from gx1.audit.native_m5_full_direction_study_v1 import decode_npz
    from gx1.contracts import native_m5_price_fact_targets_v1 as targets
    ctx=old._direction_path_context(plan,docs,counts);task=targets.require_price_fact_task(docs['price_fact_task_contract'])
    stats=targets.require_price_fact_statistics(docs['price_fact_fit_statistics'],price_fact_task_contract=task,
        base_full_day_fit_statistics=ctx['direction_statistics'])
    truth=decode_npz(plan['inputs']['price_fact_target_arrays'],task['array_headers'])
    old._count(counts,'price_fact_target_archive_decodes');old._count(counts,'price_fact_target_arrays_decoded',5)
    need(np.array_equal(truth['issue_ns'],ctx['target']['issue_ns'])and np.array_equal(truth['source_rows'],ctx['target']['source_rows']),'EXACT_PRICE_BASE_AXES')
    for left in range(0,ctx['rows'],4096):
        targets.require_price_fact_truth({k:v[left:left+4096]for k,v in truth.items()},fold_upper_ns=task['fit_cutoff_ns'])
    for value in truth.values():value.flags.writeable=False
    return {**ctx,'price_truth':truth,'price_task':task,'price_statistics':stats,'price_fact':True}

def _build_price_model(plan,docs,ctx,device):
    from gx1.models.native_m5_price_fact_direction_v1 import build_price_fact_model
    model=build_price_fact_model(**_model_args(plan,docs),device=device)
    need(model.research_objective==plan['metadata']['model_contract'],'EXACT_FACTORY_MODEL_CONTRACT')
    return model

def _price_forward(model,ctx,take,counts):
    raw=ctx['provider'].gather(ctx['target']['source_rows'][take],max_rows=len(take))
    return _price_packet_forward(model,ctx['input_binding'],raw,len(take),counts)


def _price_packet_forward(model,input_binding,raw,rows,counts):
    import torch
    from gx1.models.entry_v10 import entry_v10_ctx_hybrid_transformer as body
    from gx1.contracts.market_state_ta_integrated_model_v1 import _native_bar_feature_keys
    old=_old()
    need(set(raw)==set(_native_bar_feature_keys(input_binding))and len(raw)==9
        and all(len(v)==rows and v.dtype in(np.dtype('float32'),np.dtype('int64'))and np.isfinite(v).all()for v in raw.values()),'NINE_GENUINE_FEATURE_PACKETS')
    old._count(counts,'provider_packet_gathers');device=next(model.parameters()).device
    with torch.autocast(device_type=device.type,enabled=False),body.model_finite_check_scope('grouped'):
        out=model(**{k:torch.from_numpy(v).to(device)for k,v in raw.items()})
    old._count(counts,'NN_forwards');old._count(counts,'forward_rows',rows)
    keys=tuple(old.JOINT_OUTPUT_KEYS)+tuple(old.DIRECTION_PATH_KEYS)
    need(type(out)is dict and set(out)==set(keys)|set(PRICE_KEYS),'EXACT_7250_OUTPUT_KEYS')
    old._direction_path_forward_output({k:out[k]for k in keys},rows,device)
    for key in PRICE_KEYS:
        v=out[key];need(isinstance(v,torch.Tensor)and v.dtype==torch.float32 and v.shape==(rows,288)
            and v.device==device and bool(torch.isfinite(v).all()),'FINITE_F32_PRICE_HEAD:'+key)
    return out

def _price_training_forward(model, ctx, take, counts):
    method = ctx.get('up_gradient_routing')
    if method is None:
        return _price_forward(model, ctx, take, counts)

    import torch
    from gx1.audit import native_m5_price_fact_centered_up_gradient_v1 as centered_up

    need(method == centered_up.ROUTING_ID and ctx['auxiliary_loss_weight'] == 0.0,
         'CENTERED_UP_EXACT_TRAINING_CONTEXT')
    up_key = PRICE_KEYS[-1]
    head = model.readout.price_fact_heads[up_key]
    hidden = []

    def observe_up_input(_module, args):
        need(len(args) == 1 and not hidden, 'CENTERED_UP_ONE_LIVE_UP_INPUT')
        hidden.append(args[0])

    handle = head.register_forward_pre_hook(observe_up_input)
    try:
        output = _price_forward(model, ctx, take, counts)
    finally:
        handle.remove()
    need(len(hidden) == 1, 'CENTERED_UP_LIVE_UP_INPUT')
    truth = ctx['price_truth']
    logits = output[up_key]
    net = torch.as_tensor(truth['net_change_bps'][take], device=logits.device)
    known = torch.as_tensor(truth['net_price_known'][take], device=logits.device)
    routed = centered_up.route_centered_up_gradient(logits, hidden[0], head.weight, net, known)
    return {**output, up_key: routed}


def _price_components(out,ctx,take):
    import torch
    from gx1.contracts.native_m5_price_fact_objective_v1 import price_fact_loss
    device=out['activity_logits'].device
    kwargs=dict(truth=_old()._joint_batch_truth(ctx,take),
        target_atr=torch.as_tensor(ctx['target']['target_atr'][take].copy(),device=device),
        target_known=torch.as_tensor(ctx['target']['target_mask'][take].copy(),device=device),
        direction_truth={k:v[take]for k,v in ctx['direction_truth'].items()},**ctx['direction_loss_context'])
    return price_fact_loss(model_output=out,price_truth={k:v[take]for k,v in ctx['price_truth'].items()},
        price_fact_task_contract=ctx['price_task'],price_fact_fit_statistics=ctx['price_statistics'],
        base_loss_kwargs=kwargs,train_M=ctx['price_statistics']['global_TRAIN_M'],fit_rows=ctx['rows'],nominal_batch_rows=96,
        auxiliary_loss_weight=ctx.get('auxiliary_loss_weight', 1.0))

def _factory_outputs(spec):
    base=spec['base_full_day_model_contract'];old=_old();out={}
    for channel,key in zip(('A','C','S'),old.JOINT_OUTPUT_KEYS[:3]):out[key]=np.asarray(base['state_factory_logits_float32'][channel],np.float32)
    out['joint_path_mean_atr']=np.asarray(base['factory_decoded_mean_atr_float32'],np.float32)
    out['joint_path_prediction_valid']=np.asarray(base['known_counts'],np.int64)>0
    for key in old.DIRECTION_PATH_KEYS:out[key]=np.asarray(base['direction_path_fit_statistics']['factory_logits_float32'][key],np.float32)
    out[PRICE_KEYS[0]]=np.asarray(spec['factory_mean_bps_float32'],np.float32)
    for key in PRICE_KEYS[1:]:out[key]=np.asarray(spec['factory_logits_float32'][key],np.float32)
    need(len(out)==14 and all(np.isfinite(v).all()for v in out.values()),'FOURTEEN_FINITE_FACTORY_OUTPUTS')
    return out

def _price_initial_constants(plan,docs,ctx,counts):
    from gx1.contracts import native_m5_price_fact_execution_v1 as report_execution
    if docs['initial_result'].get('schema_version')==report_execution.REPORT_SCHEMA+'_result':
        return _price_composite_initial_constants(plan,docs,ctx,counts)
    old=_old()
    from gx1.audit.native_m5_full_direction_study_v1 import decode_npz
    ep,result,terminal=(docs[k]for k in('initial_plan','initial_result','initial_terminal'))
    spec=plan['metadata']['model_contract'];record=result['readout']['prediction'];expected=_factory_outputs(spec)
    need(ep['role']==result['role']=='initial'and ep['model_function']==spec['model_function']
        and ep['metadata']['model_contract']==result['factory']['model_contract']==spec
        and result['complete']is True and result['training_performed']is result['old_weights_loaded']is False
        and terminal['status']=='COMPLETE'and type(terminal['exit_code'])is int and terminal['exit_code']==0
        and terminal['result']==plan['inputs']['initial_result']and result['plan']==terminal['plan']==plan['inputs']['initial_plan']
        and record['arrays']==plan['inputs']['initial_prediction']
        and result['readout']['actual_device_7250_outputs_match_factory_exactly']is True,'AUTHENTIC_OWN_INITIAL_CHAIN')
    arrays=decode_npz(plan['inputs']['initial_prediction'],record['array_headers'])
    old._count(counts,'initial_prediction_archive_decodes');old._count(counts,'initial_prediction_arrays_decoded',16)
    task=spec['price_fact_task_contract'];n=task['rows'];need(set(arrays)==set(expected)|{'issue_ns','source_rows'},'EXACT_INITIAL_SIXTEEN_ARRAYS')
    for key in('issue_ns','source_rows'):
        need(arrays[key].dtype==np.int64 and arrays[key].shape==(n,)and old.base.digest(arrays[key])==task[key+'_sha256'],'INITIAL_ORIGINAL_TRAIN_AXIS:'+key)
    constants={}
    for key,value in expected.items():
        actual=arrays[key];need(actual.dtype==value.dtype and actual.shape==(n,*value.shape),'INITIAL_RAW_HEADER:'+key)
        for left in range(0,n,4096):need(np.array_equal(actual[left:left+4096],np.broadcast_to(value,actual[left:left+4096].shape)),'ALL_INITIAL_ROWS_FACTORY:'+key)
        constants[key]=np.array(actual[0],copy=True)
    del arrays
    measured={k:np.broadcast_to(v,(ctx['rows'],*v.shape))for k,v in constants.items()}
    proof={'prediction':plan['inputs']['initial_prediction'],'initial_plan':plan['inputs']['initial_plan'],
        'initial_result':plan['inputs']['initial_result'],'initial_terminal':plan['inputs']['initial_terminal'],
        'rows_verified':n,'arrays_verified':16,'all_raw_F32_factory_constants_verified':True,
        'axes_match_original_TRAIN':True,'new_prior_fit_or_INITIAL_weights_used':False,'verification_chunk_max_rows':4096,
        'actual_archive_arrays':16,'TRAIN_rows':n,'reference_rows':ctx['rows'],
        'all_original_TRAIN_rows_and_constants_verified':True,'CPU_reconstruction_used_as_REFERENCE':False,
        'trained_model_used_as_REFERENCE':False,'TRAIN_issue_ns_sha256':task['issue_ns_sha256'],
        'TRAIN_source_rows_sha256':task['source_rows_sha256'],
        'actual_F32_constants_sha256':{k:old.base.digest(np.ascontiguousarray(v))for k,v in constants.items()}}
    return measured,proof

def _price_panel_writer(root,initial=None):
    old=_old();written=set();replayed=[];shadow={}
    def writer(reference,packet):
        need(reference in PRICE_REPORT_NAMES and reference not in written,'EXACT_PRICE_REPORT_REFERENCE')
        if initial is not None and reference=='own_INITIAL_F32':
            binding=initial['readout']['price_fact_metrics']['references']['model'];preserved=old.base.read(binding)
            need(packet['reference']=='own_INITIAL_F32'and preserved['reference']=='model'and old._direction_path_preserved_score_equal({**packet,'reference':'model'},preserved),'AUTHENTIC_INITIAL_PRICE_PACKET');del preserved
            need(old.base.ref(binding['path'])==binding,'INITIAL_PRICE_PACKET_BOOKEND');replayed.append(binding)
        cells=[v['cohorts']['all_price_known']for v in packet['queries'].values()]
        numerator=sum((v['normalized_SSE']or 0.)+(v['NLL_sum']or 0.)for v in cells)
        denominator=sum(v['normalized_known_count']+v['direction_known_count']for v in cells)
        shadow[reference]={'numerator':numerator,'observed_denominator':denominator}
        binding=old.base.publish_json(root,PRICE_REPORT_NAMES[reference],packet);written.add(reference);return binding
    def finish():
        need(written==set(PRICE_REPORT_NAMES)and len(replayed)==int(initial is not None),'COMPLETE_PRICE_REPORTS')
        return {'complete_price_packets':3,'plain_JSON_all_details_preserved':True,'initial_packets_replayed':replayed,
            'large_detail_packets_embedded_in_RESULT':False},shadow
    return writer,finish

def _price_full_objective(base_scores,price_shadow,stats):
    references={}
    for old_key,new_key in(('model_F32','model'),('own_INITIAL_F32','own_INITIAL_F32'),('frozen_TRAIN_F64','frozen_TRAIN_F64')):
        b=base_scores['references'][old_key];p=price_shadow[new_key];numerator=b['numerator']+p['numerator'];denominator=b['denominator']+p['observed_denominator']
        need(b['denominator']==stats['base_full_day_global_TRAIN_M']and denominator==stats['global_TRAIN_M']and np.isfinite(numerator),'SAME_NEW_GLOBAL_M')
        references[old_key]={'base6386_numerator':b['numerator'],'price_fact_numerator':p['numerator'],
            'numerator':numerator,'denominator':denominator,'objective':numerator/denominator}
    return {'references':references,'global_TRAIN_M':stats['global_TRAIN_M'],'primary_price_quality_is_separate':True,
        'composite_improvement_is_not_price_quality_generalization_or_economics':True}

def _price_capture(model,ctx,counts,root):
    """Complete actual NN outputs and immutable archive before any scorer."""
    import torch
    from gx1.models import native_m5_low_adverse_mean_v1 as model_owner
    old=_old();n=ctx['rows'];before,outside=old._state(model),old._outside(model);expected=_factory_outputs(model.research_objective)
    prediction={'issue_ns':ctx['target']['issue_ns'],'source_rows':ctx['target']['source_rows'],
        **{k:np.empty((n,*v.shape),v.dtype)for k,v in expected.items()}}
    hashes={k:hashlib.sha256()for k in old.DYNAMIC_KEYS};projection_dtypes={}
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,96):
                take=np.arange(left,min(left+96,n),dtype=np.int64);out=_price_forward(model,ctx,take,counts)
                for key,value in expected.items():
                    wanted=torch.as_tensor(np.array(value,copy=True),device=out[key].device)
                    need(torch.equal(out[key],wanted[None].expand_as(out[key])),'ACTUAL_7250_FACTORY_F32:'+key)
                    prediction[key][take]=out[key].cpu().numpy()
                base_out={k:out[k]for k in tuple(old.JOINT_OUTPUT_KEYS)+tuple(old.DIRECTION_PATH_KEYS)}
                projection=model_owner.native_direction_path_projection(base_out,chunk_rows=96);old._count(counts,'native_projection_calls')
                for key,value in projection.items():
                    array=value.cpu().numpy();need(np.isfinite(array).all(),'FINITE_NATIVE20');hashes[key].update(np.ascontiguousarray(array).tobytes());projection_dtypes[key]=array.dtype.str
    finally:
        for key,module in model.named_modules():module.training=before['modes'][key]
    after,after_outside=old._state(model),old._outside(model)
    need(after==before and after_outside==outside,'INITIAL_FORWARD_BOOKENDS')
    saved=old._publish_direction_path_npz(root,'INITIAL_PREDICTIONS.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):old._count(counts,key)
    need(old._state(model)==before and old._outside(model)==outside,'INITIAL_CAPTURE_PUBLICATION_BOOKENDS')
    readout={'prediction':saved,
        'native20_projection':{'array_headers':{k:{'shape':[n,5],'dtype':projection_dtypes[k],'sha256':v.hexdigest()}for k,v in hashes.items()},
            'state_query_indices':list(model_owner.DIRECTION_PATH_NATIVE_STATE_INDICES),'hazard_query_indices':list(model_owner.DIRECTION_PATH_NATIVE_HAZARD_INDICES),
            'first_turn_is_full_preceding_hazard_CDF':True,'additional_training_observations':False,'all_projected_arrays_finite':True,'projection_is_not_F32_hazard_alias':True},
        'state_RNG_modes_preserved':True,'all_raw_published_arrays_finite':True,'actual_device_7250_outputs_match_factory_exactly':True,
        'actual_device_6386_outputs_match_factory_exactly':True,'factory_output_equality_required':True}
    return prediction,{'readout':readout,'state_before':before,'state_after':after,
        'outside_before':outside,'outside_after':after_outside,
        'prediction_identity':_price_capture_file_identity(Path(saved['arrays']['path']))}


def _price_readout(prediction,ctx,counts,root):
    """Existing complete scoring, only after the actual capture is persisted."""
    from gx1.audit import native_ta_feature_evidence_v1 as direction_evidence
    from gx1.audit.native_m5_price_fact_evidence_v1 import price_fact_score_sums
    old=_old();n=ctx['rows']
    base_scores=old.joint_initial_scores({k:prediction[k]for k in old.JOINT_OUTPUT_KEYS},ctx['target'],ctx['statistics'],ctx['task'])
    own={k:prediction[k]for k in old.DIRECTION_PATH_KEYS};ds=ctx['direction_statistics'];reference={}
    for key,shape in zip(old.DIRECTION_PATH_KEYS,old._direction_path_shapes()):
        p=np.asarray(ds['prior_probability_float64'][key],np.float64);reference[key]=np.broadcast_to(np.log(p)-np.log1p(-p),(n,*shape))
    dw,df=old._direction_path_panel_writer(root)
    direction_scores=direction_evidence.direction_path_score_sums(model_output=own,direction_truth=ctx['direction_truth'],task_contract=ctx['direction_task'],fit_statistics=ds,
        fold_upper_ns=ctx['task']['fit_cutoff_ns'],reference_outputs={'own_INITIAL_F32':own,'frozen_TRAIN_F64':reference},chunk_rows=4096,panel_writer=dw)
    pw,pf=_price_panel_writer(root);price_out={k:prediction[k]for k in PRICE_KEYS}
    price_scores=price_fact_score_sums(model_output=price_out,initial_output=price_out,price_truth=ctx['price_truth'],direction_truth=ctx['direction_truth'],
        task_contract=ctx['price_task'],fit_statistics=ctx['price_statistics'],base_full_day_fit_statistics=ds,fold_upper_ns=ctx['task']['fit_cutoff_ns'],chunk_rows=4096,panel_writer=pw)
    old._count(counts,'score_calls',4);price_storage,price_shadow=pf();old_full=old._direction_path_full_objective(base_scores,direction_scores,ds)
    full=_price_full_objective(old_full,price_shadow,ctx['price_statistics'])
    return {'report_storage':df(),'price_fact_report_storage':price_storage,'base_joint50_metrics':base_scores,
        'direction_path_metrics':direction_scores,'price_fact_metrics':price_scores,'full6386_objective':old_full,'full7250_objective':full}


def _price_capture_file_identity(path):
    info=path.lstat()
    need(path.is_absolute()and path.resolve()==path and stat.S_ISREG(info.st_mode)
        and not stat.S_ISLNK(info.st_mode),'CAPTURE_CANONICAL_FILE')
    return {'path':str(path),'device':info.st_dev,'inode':info.st_ino,'mode':info.st_mode,
        'uid':info.st_uid,'size':info.st_size,'mtime_ns':info.st_mtime_ns,'ctime_ns':info.st_ctime_ns}


def _price_input_identities(plan):
    """Bookend existing context SHA checks without extra payload opens."""
    return {key:_price_capture_file_identity(Path(binding['path']))for key,binding in plan['inputs'].items()}


def _price_capture_checkpoint(plan,binding,root,model,factory,runtime,capture,counts,origin):
    """Publish the authenticated forward phase; it is not a full baseline."""
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    old=_old();claim=old.base.read(origin['claim']);process=origin['process']
    need(old.base.ref(root/'CLAIM.json')==origin['claim']and claim==origin['claim_document']
        and claim['plan']==binding and claim['role']=='initial'and type(claim['pid'])is int and claim['pid']==os.getpid()
        and old.base.ref(old.base.POLICY)==origin['policy']==claim['policy'],'CAPTURE_ACTUAL_CLAIM_POLICY')
    policy_bytes=old.base.POLICY.read_bytes();policy_text=policy_bytes.decode('utf-8')
    need(hashlib.sha256(policy_bytes).hexdigest()==origin['policy']['sha256']
        and policy_text.encode('utf-8')==policy_bytes and old.base.ref(old.base.POLICY)==origin['policy'],
        'CAPTURE_EXACT_ADMITTED_POLICY_BYTES')
    execution_proof=claim['execution'];power=execution_proof['power_proof']
    need(execution_proof['plan']==binding and execution_proof['role']=='initial'and execution_proof['preflight']is False
        and execution_proof['execution']==plan['execution']and execution_proof['initial_baseline_authority_granted']is True
        and all(execution_proof[key]is False for key in('training_authority_granted','bounded_update_authority_granted','scientific_fit_authority_granted'))
        and power['exact_power_verified_before_NN']is True and type(power['target_power_limit_w'])is int
        and power['target_power_limit_w']==200,'CAPTURE_ACTUAL_GUARDED_ZERO_UPDATE_EXECUTION')
    need(old.base.ref(binding['path'])==binding and old.base.read(binding)==plan
        and old.base.ref(plan['source_qualification']['path'])==plan['source_qualification'],'CAPTURE_PLAN_Q_BOOKENDS')
    _source(plan)
    need(_price_input_identities(plan)==origin['input_identities'],'CAPTURE_INPUT_IDENTITY_BOOKENDS')
    for value in plan['inputs'].values():
        if Path(value['path']).suffix=='.json':need(old.base.ref(value['path'])==value,'CAPTURE_METADATA_INPUT_BOOKEND')
    recorded=plan['metadata']['runtime'];identity=core.checkpoint_process_identity()
    need(process==identity and process['pid']==os.getpid()and process['wsl_boot_id']==recorded['wsl_boot_id']
        and process['physical_windows_boot_id']==recorded['physical_windows_boot_id'],'CAPTURE_PROCESS_BOOT_BOOKENDS')
    flags={'CUBLAS_WORKSPACE_CONFIG':':4096:8','deterministic_algorithms':True,'cudnn_deterministic':True,
        'cudnn_benchmark':False,'matmul_allow_tf32':False,'cudnn_allow_tf32':False,'autocast':False,
        'parameter_dtype':'float32','device':'cuda:0'}
    need(all(type(runtime[key])is type(value)and runtime[key]==value for key,value in flags.items())
        and runtime['gpu']==recorded['gpu']and type(plan['recipe']['seed'])is int,'CAPTURE_ACTUAL_SEEDED_RUNTIME')
    need(model.research_objective==factory['model_contract']==plan['metadata']['model_contract']
        and old._state(model)==capture['state_before']==capture['state_after']==factory['factory_state']
        and old._outside(model)==capture['outside_before']==capture['outside_after']==factory['outside']
        and factory['factory_state']['grad_none']is factory['factory_state']['CUDA_initialized']is True,
        'CAPTURE_ACTUAL_FACTORY_STATE_RNG_OUTSIDE')
    deferred={'score_calls','checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips','model_restores'}
    need(set(counts)==set(plan['limits'])and all(type(value)is int for value in counts.values())
        and counts=={key:(0 if key in deferred else value)for key,value in plan['limits'].items()}
        and counts['NN_forwards']==(factory['model_contract']['FIT_rows']+95)//96
        and counts['forward_rows']==factory['model_contract']['FIT_rows']
        and counts['native_projection_calls']==counts['provider_packet_gathers']==counts['NN_forwards'],'CAPTURE_EXACT_COMPLETED_FORWARD_COUNTERS')
    prediction=capture['readout']['prediction'];expected=_factory_outputs(factory['model_contract']);rows=counts['forward_rows']
    need(_price_capture_file_identity(Path(prediction['arrays']['path']))==capture['prediction_identity'],'CAPTURE_ARCHIVE_IDENTITY_BOOKEND')
    headers=prediction['array_headers'];task=factory['model_contract']['price_fact_task_contract']
    need(set(headers)==set(expected)|{'issue_ns','source_rows'}and len(headers)==16
        and prediction['arrays']['path']==str(root/'INITIAL_PREDICTIONS.npz')
        and all(headers[k]['shape']==[rows]and headers[k]['dtype']=='<i8'and headers[k]['sha256']==task[k+'_sha256']for k in('issue_ns','source_rows'))
        and all(headers[key]['shape']==[rows,*value.shape]and headers[key]['dtype']==value.dtype.str for key,value in expected.items()),
        'CAPTURE_ACTUAL_SIXTEEN_ARCHIVE_HEADERS')
    authentication={'schema_version':'gx1_native_m5_price_fact_initial_forward_capture_v1',
        'status':'ACTUAL_FULL_TRAIN_FORWARD_CAPTURE_NOT_COMPLETE_BASELINE','plan':copy.deepcopy(binding),
        'claim':copy.deepcopy(origin['claim']),'claim_document':copy.deepcopy(claim),'policy':copy.deepcopy(origin['policy']),
        'admitted_policy':{'encoding':'utf-8','sha256':origin['policy']['sha256'],'json_text':policy_text},
        'source_commit':plan['source_commit'],'source_qualification':copy.deepcopy(plan['source_qualification']),
        'source_owners':copy.deepcopy(plan['source_owners']),'source_owner_count':plan['source_owner_count'],
        'inputs':copy.deepcopy(plan['inputs']),'input_identities':copy.deepcopy(origin['input_identities']),
        'model_contract_sha256':factory['model_contract']['contract_sha256'],'factory':copy.deepcopy(factory),
        'runtime':copy.deepcopy(runtime),'planned_runtime':copy.deepcopy(recorded),'process':copy.deepcopy(process),
        'recipe':copy.deepcopy(plan['recipe']),'seed':plan['recipe']['seed'],'execution':copy.deepcopy(plan['execution']),
        'prediction':copy.deepcopy(prediction),'prediction_identity':copy.deepcopy(capture['prediction_identity']),
        'native20_projection':copy.deepcopy(capture['readout']['native20_projection']),
        'state_before':copy.deepcopy(capture['state_before']),'state_after':copy.deepcopy(capture['state_after']),
        'outside_before':copy.deepcopy(capture['outside_before']),'outside_after':copy.deepcopy(capture['outside_after']),
        'counts_before_checkpoint':copy.deepcopy(counts),'planned_final_limits':copy.deepcopy(plan['limits']),
        'checkpoint_disk_readback_required_on_any_reuse':True,'producer_checkpoint_readback_claimed_by_this_seal':False,
        'complete_baseline':False,'training_authority':False}
    authentication['contract_sha256']=hashlib.sha256(json.dumps(authentication,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    capsule={'schema_version':execution.SCHEMA+'_factory_checkpoint','plan':binding,'model_function':execution.MODEL_FUNCTION,
        'model_contract':model.research_objective,'model_state':model.state_dict(),'rng_state':core.training_rng(),
        'named_modes':factory['factory_state']['modes'],'optimizer_parameter_names':factory['optimizer_parameter_names'],
        'optimizer_state':None,'scheduler_state':None,'optimizer_updates':0,'authority':factory['authority'],
        'forward_capture':authentication}
    need(core.state_sha(capsule['model_state'])==factory['factory_state']['state']
        and core.state_sha(capsule['rng_state'])==factory['factory_state']['full_RNG'],'CAPTURE_CAPSULE_ACTUAL_STATE_RNG')
    saved=core.publish_checkpoint(root/'INITIAL.pt',capsule);checked=torch.load(saved['path'],map_location='cpu',weights_only=True)
    need(core.state_sha(checked)==core.state_sha(capsule)and checked['forward_capture']==authentication,'INITIAL_DISK_TREE')
    model.load_state_dict(checked['model_state'],strict=True)
    need(old._state(model)==factory['factory_state']and old._outside(model)==factory['outside'],'INITIAL_FACTORY_BOOKENDS')
    for key in('checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips','model_restores'):old._count(counts,key)
    return saved,authentication


def _price_payload_guard(plan):
    "Exact payload boundary; only this candidate's five registered scratch files."
    from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_MODEL_FUNCTION
    inputs={v['path']for v in plan['inputs'].values()if Path(v['path']).suffix in('.npz','.pt')}
    if 'order_control' in plan:
        from gx1.contracts import native_m5_price_fact_order_execution_v1 as order
        inputs.update(plan['order_control']['score_inputs'][key]['path'] for key in order.DATA_KEYS)
    root=Path(plan['output_root']);outputs={str(root/n)for n in plan['output_names']if Path(n).suffix in('.npz','.pt')}
    state={'enabled':False,'denied_attempts':0,'physical_payload_opens':{},'active_temporary_payloads':{},
        'temporary_payload_opens':{},'temporary_payload_cleanup_complete':True}
    def deny(path):state['denied_attempts']+=1;raise PermissionError('PRICE_FACT_UNBOUND_PAYLOAD:'+path)
    def audit(event,args):
        if event!='open'or not args or isinstance(args[0],int):return
        try:path=os.fsdecode(os.fspath(args[0]))
        except TypeError:return
        value=Path(path);mode=args[1]if len(args)>1 else None;flags=args[2]if len(args)>2 else 0
        allowed=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0)
        if value.suffix=='.gx1buf':
            if not state['enabled']or plan['model_function']!=PRICE_FACT_MODEL_FUNCTION or path not in state['active_temporary_payloads']:deny(path)
            parent=value.parent;st=parent.stat()
            if parent.parent!=Path('/tmp')or parent.resolve()!=parent or not parent.name.startswith('gx1-price-fact-targets-')or st.st_uid!=os.getuid()or st.st_mode&0o777!=0o700 or mode is not None or flags not in(allowed,allowed|getattr(os,'O_CLOEXEC',0)):deny(path)
            state['temporary_payload_opens'][path]=state['temporary_payload_opens'].get(path,0)+1
            if state['temporary_payload_opens'][path]!=1:deny(path)
            return
        suffixes=('.npz','.npy','.pt','.parquet','.safetensors');stage=any(ext+'.'in value.name.lower()for ext in suffixes)
        if value.suffix.lower()not in suffixes and not stage:return
        if not state['enabled']:deny(path)
        if stage:
            match=re.fullmatch(r'\.(.+)\.staging\.([0-9a-f]{32})',value.name);canonical=str(root/match.group(1))if match else None
            if not match or value.parent!=root or path!=str(value)or canonical not in outputs or mode is not None or type(flags)is not int or flags not in(allowed,allowed|getattr(os,'O_CLOEXEC',0)):deny(path)
            path=canonical
        else:
            if path not in inputs|outputs:deny(path)
            writing=(isinstance(mode,str)and any(c in mode for c in'wa+x'))or(isinstance(flags,int)and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
            if writing:deny(path)
        state['physical_payload_opens'][path]=state['physical_payload_opens'].get(path,0)+1
    sys.addaudithook(audit);return state

def _source(plan):
    old=_old();old._dynamic_source(plan)
    required={'gx1/audit/native_m5_price_fact_study_v1.py','gx1/audit/native_m5_price_fact_data_v1.py',
        'gx1/contracts/native_m5_price_fact_execution_v1.py','gx1/contracts/native_m5_price_fact_targets_v1.py',
        'gx1/contracts/native_m5_price_fact_objective_v1.py','gx1/models/native_m5_price_fact_direction_v1.py',
        'gx1/audit/native_m5_price_fact_evidence_v1.py'}
    need(required<=set(plan['source_owners']),'ALL_PRICE_SOURCE_OWNERS')

def _metadata(plan,docs):
    from gx1.audit.native_m5_price_fact_data_v1 import price_fact_data_metadata
    from gx1.models.native_m5_price_fact_direction_v1 import price_fact_contract
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    base,task,stats=price_fact_data_metadata(plan,docs)
    if plan['role']=='data':return base,task,stats
    data,terminal,q=(docs[k]for k in('data_result','data_terminal','data_qualification'))
    need(data['complete']is data['data_qualified']is data['model_ready']is True and data['role']=='data'
        and data['schema_version']==execution.SCHEMA+'_result'and terminal['status']=='COMPLETE'and type(terminal['exit_code'])is int and terminal['exit_code']==0
        and terminal['result']==plan['inputs']['data_result']and terminal['plan']==data['plan']and terminal['claim']==data['claim']
        and data['plan']['path']==str(execution.EVIDENCE/(execution.NAMES['data']+'_PLAN.json'))
        and data['training_performed']is data['old_weights_loaded']is data['test_data_used']is False,'COMPLETE_OWN_PRICE_DATA')
    for key in('price_fact_target_arrays','price_fact_target_certificate','price_fact_task_contract','price_fact_fit_statistics','data_qualification'):
        need(data['outputs'][key]==plan['inputs'][key],'OWN_PRICE_DATA_OUTPUT:'+key)
    spec=price_fact_contract(**_model_args(plan,docs))
    need(spec==data['model_contract']==q['model_contract']==plan['metadata']['model_contract']
        and docs['price_fact_target_certificate']['array_headers']==docs['price_fact_task_contract']['array_headers'],'EXACT_NEW_DATA_MODEL')
    return base,task,stats

def _gate(policy,plan,binding,docs,*,admitted):
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    old=_old();work=policy['current_work']['direction_low_adverse_work'];node=work['direction_path_work']['price_fact_work']
    gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get(plan['role'],{})
    need(all(policy.get(k)is False for k in old.FLAGS)and node['scope_authorization']==execution.SCOPE
        and node['source_preparation_authorized']is True and job.get('plan')==binding and job.get('stage')==plan['stage']
        and node['source_qualification']==gate.get('source_qualification')==plan['source_qualification'],'NORMATIVE_PRICE_SCOPE_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')and gate.get('execution_authorized')is admitted
        and gate.get('plan')==binding and all(gate.get(k)is False for k in('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized'))
        and all(type(gate.get(k))is int and gate[k]==v for k,v in{'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),'EXACT_ONE_USE_ZERO_UPDATE_GATE')
    q=old.base.read(plan['source_qualification'])
    need(q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'and q['operator']==plan['operator']and q['source_commit']==plan['source_commit']
        and q['scope_authorization']==execution.SCOPE and q['source_owner_scopes'][execution.SCHEMA]==plan['source_owners'],'EXACT_SOURCE_Q')
    if admitted:
        need(work.get('active_stage')==plan['stage']and work.get('active_plan')==binding and work.get('prepared_plan')is None
            and gate.get('SOURCE_backup_verified')is True,'ACTIVE_PRICE_SOURCE')
        required=[binding,plan['source_qualification'],plan['operator'],docs['scope_authorization']['design']]
        required += [v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json']
        required += [{'path':str(old.base.REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]
        old.previous._physical_backups({'SOURCE':gate['SOURCE_backup']},required)

def inspect(path,sha256,*,admitted):
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    candidate=execution.read_plan(path,sha256)
    if execution.is_price_scientific(candidate)or execution.is_price_training(candidate):
        return _inspect_price_training(path,sha256,admitted=admitted)
    old=_old();plan=execution.read_plan(path,sha256);facts=execution.launch_facts(path,sha256)
    binding={'path':str(path),'sha256':sha256};guard=_price_payload_guard(plan)
    need(Path.cwd().resolve()==old.base.REPO and old.base.git('branch','--show-current')=='work/gx1-current'
        and plan['source_commit']==old.base.git('rev-parse','HEAD'),'CURRENT_BRANCH_HEAD')
    dirty=set(old.base.git('diff','--name-only').splitlines())|set(old.base.git('diff','--cached','--name-only').splitlines())
    need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'FROZEN_SOURCE');_source(plan)
    docs={k:old.base.read(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'}
    _metadata(plan,docs);old.previous._physical_backups(plan['existing_input_physical_backup'],[v for k,v in plan['inputs'].items()if k!='scope_authorization'])
    policy=old.base.ref(old.base.POLICY);_gate(old.base.read(policy),plan,binding,docs,admitted=admitted)
    live={}
    if plan['role']=='initial':
        import torch
        from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
        need(not torch.cuda.is_initialized(),'METADATA_NO_CUDA');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    need(guard['physical_payload_opens']=={},'INSPECT_ZERO_PAYLOAD')
    return {'plan':binding,'plan_value':plan,'policy':policy,'output_root':facts['output_root'],'preflight':not admitted,
        'live_runtime':live,'payload_guard':guard,'documents':docs}

def execute_initial(plan,binding,root,docs,counts):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    old=_old();claim_ref=old.base.ref(root/'CLAIM.json');claim=old.base.read(claim_ref)
    origin={'claim':claim_ref,'claim_document':claim,'policy':old.base.ref(old.base.POLICY),
        'input_identities':_price_input_identities(plan),'process':core.checkpoint_process_identity()}
    ctx=_price_context(plan,docs,counts);runtime=core.future_cuda_seed_and_runtime(plan)
    model=_build_price_model(plan,docs,ctx,torch.device('cuda:0'));old._count(counts,'model_constructions')
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':model.research_objective,
        'factory_state':old._state(model),'outside':old._outside(model),'optimizer_parameter_names':[k for k,_ in model.trainable_named_parameters()]}
    prediction,capture=_price_capture(model,ctx,counts,root)
    saved,authentication=_price_capture_checkpoint(plan,binding,root,model,factory,runtime,capture,counts,origin)
    readout={**capture['readout'],**_price_readout(prediction,ctx,counts,root),
        'forward_capture':{'checkpoint':saved,'authentication':authentication,'producer_checkpoint_readback_verified':True}}
    need(old._state(model)==factory['factory_state']and old._outside(model)==factory['outside'],'INITIAL_SCORE_PUBLICATION_BOOKENDS')
    return {'factory':factory,'initial_checkpoint':saved,'readout':readout,'old_weights_loaded':False,'training_performed':False,'runtime':runtime}

def run(path,sha256,*,preflight=False):
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    candidate=execution.read_plan(path,sha256)
    if execution.is_price_scientific(candidate)or execution.is_price_training(candidate):
        return _run_price_training(path,sha256,preflight=preflight)
    firewall=install_native_m5_direction_io_firewall();need(firewall['denied_attempts']==0,'NAMED_M1_FIREWALL')
    bound=inspect(path,sha256,admitted=not preflight);plan=bound['plan_value'];old=_old();root=Path(bound['output_root'])
    proof=execution.require_execution(path,sha256,plan['role'],bound_metadata=bound)
    if preflight:return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL','plan':bound['plan'],'execution':proof}
    root.mkdir();claim=old.base.publish_json(root,'CLAIM.json',{'plan':bound['plan'],'policy':bound['policy'],'role':plan['role'],
        'pid':os.getpid(),'observed_utc':old.datetime.now(old.timezone.utc).isoformat(),'execution':proof})
    counts=dict.fromkeys(plan['limits'],0);guard=bound['payload_guard'];guard['enabled']=True
    def timeout(*_):raise TimeoutError('PRICE_FACT_DEADLINE_CONSUMED_NO_RELAUNCH')
    handler=signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);started=time.monotonic()
    try:
        if plan['role']=='data':
            import torch
            from unittest.mock import patch
            from gx1.audit.native_m5_price_fact_data_v1 import execute_price_fact_data
            def forbidden(*_a,**_k):raise RuntimeError('PRICE_DATA_MODEL_OPTIMIZER_CUDA_FORBIDDEN')
            need(not torch.cuda.is_initialized(),'DATA_NO_CUDA')
            with patch.object(torch.nn.Module,'__init__',forbidden),patch.object(torch.optim.Optimizer,'__init__',forbidden),patch.object(torch.cuda,'_lazy_init',forbidden):
                report=execute_price_fact_data(plan,bound['documents'],root,counts,buffer_guard=guard)
            need(not torch.cuda.is_initialized(),'DATA_CUDA_BOOKEND')
        else:report=execute_initial(plan,bound['plan'],root,bound['documents'],counts)
        need(old.base.ref(old.base.POLICY)==bound['policy'],'POLICY_BOOKEND');_source(plan)
        need(old.base.ref(path)==bound['plan']and old.base.ref(plan['source_qualification']['path'])==plan['source_qualification'],'PLAN_Q_BOOKENDS')
        for value in plan['inputs'].values():
            if plan['role']=='initial'or Path(value['path']).suffix=='.json':need(old.base.ref(value['path'])==value,'INPUT_BOOKEND')
        need(counts==plan['limits'],'EXACT_ROLE_COUNTERS')
        need(guard['physical_payload_opens']==plan['physical_io']['per_path_open_counts']and guard['denied_attempts']==firewall['denied_attempts']==0
            and guard['temporary_payload_cleanup_complete']is True,'EXACT_PAYLOAD_IO_AND_CLEANUP')
        need({p.name for p in root.iterdir()}==set(plan['output_names'])-{'RESULT.json','TERMINAL.json'},'EXACT_OUTPUT_INVENTORY')
        result=old.base.publish_json(root,'RESULT.json',{'schema_version':execution.SCHEMA+'_result','complete':True,'role':plan['role'],
            'plan':bound['plan'],'claim':claim,**report,'counts':counts,'elapsed_seconds':time.monotonic()-started,'execution':proof,
            'payload_guard':guard,'direction_io_firewall':firewall,'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,
            'plan_unchanged':True,'source_qualification_unchanged':True,'scope_authorization':execution.SCOPE,'test_data_used':False,
            'SCORE_rows':0,'generalization_proven':False,'economic_edge_proven':False})
        terminal={'status':'COMPLETE','exit_code':0,'plan':bound['plan'],'claim':claim,'result':result,'source_unchanged':True,'test_data_used':False}
        old.base.publish_json(root,'TERMINAL.json',terminal);return terminal
    except BaseException as error:
        old.base.publish_json(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':bound['plan'],'claim':claim,
            'counts':counts,'error_type':type(error).__name__,'error':str(error),'source_unchanged':None,'test_data_used':False})
        raise
    finally:guard['enabled']=False;signal.alarm(0);signal.signal(signal.SIGALRM,handler)

def _price_training_trajectory(plan,parameter_names):
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    spec=plan['metadata']['model_contract'];task=spec['price_fact_task_contract'];stats=spec['price_fact_fit_statistics'];support=plan['metadata']['batch_support']
    need(plan['role']in('warm','cold','scientific')and plan['recipe']==execution.RECIPE and parameter_names
        and len(set(parameter_names))==len(parameter_names)and all(type(k)is str for k in parameter_names),'EXACT_TRAINING_TRAJECTORY')
    ablation = execution.training_auxiliary_loss_weight(plan) == 0.0
    technical=plan['role']in('warm','cold');visits=[0,support['batches']-1]if technical else list(range(support['batches']))
    order_fields = {}
    if execution.is_calendar_order(plan):
        from gx1.contracts import native_m5_price_fact_batch_order_v1 as order
        identity = plan['order_control']['identity']
        visits = order.require_calendar_batch_order(identity)
        order_fields = {'scope': order.ORDER_SCOPE, 'training_order_identity': identity, 'canonical_batch_order': visits}
    schedule={'batch_rows':96,'batches_per_pass':support['batches'],'tail_rows':support['tail_rows'],'logical_batches':len(visits),
        'update_flags':[support['any_known_by_batch'][i]for i in visits],'passes':1,'qualification_batch_order':visits if technical else[],
        'scope':'first_and_last_whole_issue_batches_NOT_scientific_prefix'if technical else'one_complete_chronological_full_TRAIN_pass',
        **order_fields}
    keys=('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics',
        'direction_path_task_contract','direction_path_target_certificate','direction_path_fit_statistics','direction_path_target_arrays',
        'price_fact_task_contract','price_fact_target_certificate','price_fact_fit_statistics','price_fact_target_arrays',
        'initial_plan','initial_result','initial_terminal','initial_prediction')
    return {'schema_version':execution.TRAINING_SCHEMA+'_trajectory','model_function':execution.MODEL_FUNCTION,'model_contract':spec,
        'recipe':plan['recipe'],'schedule':schedule,'optimizer_parameter_names':list(parameter_names),
        **({'training_objective':copy.deepcopy(plan['training_objective'])} if ablation else {}),
        **({'up_gradient_routing':plan['up_gradient_routing']} if execution.is_centered_up_scientific(plan) else {}),
        'runtime_compatibility':{k:plan['metadata']['runtime'][k]for k in('library_versions','gpu')},'source_owners':plan['source_owners'],
        'data_refs':{k:plan['inputs'][k]for k in keys},'TRAIN_issue_ns_sha256':task['issue_ns_sha256'],
        'TRAIN_source_rows_sha256':task['source_rows_sha256'],'frozen_TRAIN_M':stats['global_TRAIN_M'],
        'raw_scalar_outputs':7250,'native20_additional_training_observations':False,'price_known_independent_of_FSM':True}



def _price_training_trajectory_for_execution(plan, docs, parameter_names):
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution

    trajectory = _price_training_trajectory(plan, parameter_names)
    if not execution.is_ablation_cold_recovery(plan):
        return trajectory
    producer = _price_training_trajectory(docs['warm_plan'], parameter_names)
    need(producer == docs['warm_result']['trajectory']
        and trajectory == {**producer, 'source_owners': plan['source_owners']},
        'PRICE_COLD_RECOVERY_IMMUTABLE_PRODUCER_TRAJECTORY')
    return producer


def _price_training_context(plan, docs, counts):
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution

    weight = execution.training_auxiliary_loss_weight(plan)
    ctx = _price_context(plan, docs, counts)
    if weight == 0.0:
        starts = np.arange(0, ctx['rows'], plan['recipe']['train_batch_rows'])
        known_by_row = ctx['price_truth']['net_price_known'].any(axis=1)
        price_support = np.logical_or.reduceat(known_by_row, starts)
        bound_support = plan['metadata']['batch_support']['any_known_by_batch']
        need(bool(price_support.all()) and price_support.tolist() == bound_support,
             'PRICE_ABLATION_SUPPORT_MATCHES_ALL_ORIGINAL_BATCHES')
    ctx['auxiliary_loss_weight'] = weight
    if execution.is_centered_up_scientific(plan):
        ctx['up_gradient_routing'] = plan['up_gradient_routing']
    return ctx


def _price_report_context(plan,docs,counts,prediction):
    """Only immutable targets/statistics; never a feature provider or a model."""
    from gx1.audit.native_m5_full_direction_study_v1 import decode_npz
    from gx1.contracts import native_m5_low_adverse_targets_v1 as joint
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    from gx1.contracts import native_m5_price_fact_targets_v1 as price
    old=_old();task,cert,stats=joint.require_joint_model_data(docs['task_contract'],docs['target_certificate'],docs['fit_statistics'])
    flat=decode_npz(plan['inputs']['target_arrays'],cert['array_headers'])
    need(len(flat)==19,'REPORT_NINETEEN_TARGET_ARRAYS')
    old._count(counts,'target_archive_decodes');old._count(counts,'target_arrays_decoded',19)
    target=joint.unflatten_joint_targets(flat,task_contract=task)
    need(joint.make_joint_target_certificate(targets=target,task_contract=task,state_prior=stats['state_prior'])==cert
        and old.joint_batch_support(target)==stats['prefit_batch_support']==docs['capture_plan']['metadata']['batch_support'],
        'REPORT_ACTUAL_JOINT_TARGET_CERTIFICATE_AND_SUPPORT')
    for value in flat.values():value.flags.writeable=False
    dt=objective.require_direction_path_task(docs['direction_path_task_contract'])
    ds=objective.require_direction_path_statistics(docs['direction_path_fit_statistics'],direction_path_task_contract=dt,base_joint_fit_statistics=stats)
    direction=decode_npz(plan['inputs']['direction_path_target_arrays'],dt['array_headers'])
    need(len(direction)==22,'REPORT_TWENTYTWO_DIRECTION_ARRAYS')
    old._count(counts,'direction_path_target_archive_decodes');old._count(counts,'direction_path_target_arrays_decoded',22)
    for left in range(0,task['rows'],4096):
        take=slice(left,min(left+4096,task['rows']))
        objective._direction_path_truth({key:value[take]for key,value in direction.items()},rows=len(direction['issue_ns'][take]),fold_upper_ns=task['fit_cutoff_ns'])
    pt=price.require_price_fact_task(docs['price_fact_task_contract'])
    ps=price.require_price_fact_statistics(docs['price_fact_fit_statistics'],price_fact_task_contract=pt,base_full_day_fit_statistics=ds)
    truth=decode_npz(plan['inputs']['price_fact_target_arrays'],pt['array_headers'])
    need(len(truth)==5,'REPORT_FIVE_PRICE_ARRAYS')
    old._count(counts,'price_fact_target_archive_decodes');old._count(counts,'price_fact_target_arrays_decoded',5)
    for left in range(0,task['rows'],4096):
        price.require_price_fact_truth({key:value[left:left+4096]for key,value in truth.items()},fold_upper_ns=task['fit_cutoff_ns'])
    need(task['rows']==dt['rows']==pt['rows']==len(prediction['issue_ns'])
        and task['fit_cutoff_ns']==dt['fit_cutoff_ns']==pt['fit_cutoff_ns']
        and all(np.array_equal(target[key],direction[key])and np.array_equal(target[key],truth[key])
            and np.array_equal(target[key],prediction[key])for key in('issue_ns','source_rows')),'REPORT_ALL_TARGET_CAPTURE_AXES')
    for packet in(direction,truth):
        for value in packet.values():value.flags.writeable=False
    old._count(counts,'context_loads')
    return {'rows':task['rows'],'target':target,'statistics':stats,'task':task,'direction_statistics':ds,
        'direction_truth':direction,'direction_task':dt,'price_truth':truth,'price_task':pt,'price_statistics':ps}


def _price_report_cpu_rng():
    """Snapshot only CPU RNGs; the shared training helper queries CUDA RNGs."""
    import random,torch
    need(not torch.cuda.is_initialized(),'REPORT_RNG_NO_CUDA_CONTEXT')
    name,keys,position,gauss,cached=np.random.get_state()
    need(name=='MT19937','REPORT_CPU_NUMPY_RNG')
    return {'python':random.getstate(),'numpy_name':name,'numpy_keys':torch.as_tensor(keys.copy(),dtype=torch.uint32),
        'numpy_position':int(position),'numpy_has_gauss':int(gauss),'numpy_cached':float(cached),
        'torch_cpu':torch.get_rng_state().clone()}


def _price_report_authenticate_capture(plan,docs,counts):
    """Authenticate original CPU-decoded state and actual arrays, never restore."""
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit.native_m5_full_direction_study_v1 import decode_npz
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    old=_old();need(not torch.cuda.is_initialized(),'REPORT_NO_CUDA_BEFORE_CAPTURE')
    before=core.state_sha(_price_report_cpu_rng());binding=plan['inputs']['capture_checkpoint']
    need(old.base.ref(binding['path'])==binding,'REPORT_CAPTURE_CHECKPOINT_SHA')
    checkpoint=torch.load(binding['path'],map_location='cpu',weights_only=True)
    old._count(counts,'checkpoint_loads');old._count(counts,'checkpoint_authentication_decodes')
    keys={'schema_version','plan','model_function','model_contract','model_state','rng_state','named_modes',
        'optimizer_parameter_names','optimizer_state','scheduler_state','optimizer_updates','authority','forward_capture'}
    need(type(checkpoint)is dict and set(checkpoint)==keys
        and checkpoint['schema_version']==execution.SCHEMA+'_factory_checkpoint'
        and checkpoint['plan']==plan['inputs']['capture_plan']and checkpoint['model_function']==execution.MODEL_FUNCTION
        and checkpoint['model_contract']==plan['metadata']['model_contract']
        and checkpoint['optimizer_state']is checkpoint['scheduler_state']is None
        and type(checkpoint['optimizer_updates'])is int and checkpoint['optimizer_updates']==0
        and checkpoint['authority']=='INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','REPORT_EXACT_INITIAL_ONLY_CHECKPOINT')
    validated=execution.require_report_forward_capture_metadata(plan,docs,checkpoint['forward_capture'])
    seal=validated['forward_capture'];factory=seal['factory'];state=checkpoint['model_state'];names=checkpoint['optimizer_parameter_names']
    need(isinstance(state,dict)and state and type(names)is list and names and len(names)==len(set(names))
        and names==factory['optimizer_parameter_names']and set(names)<=set(state)
        and checkpoint['named_modes']==factory['factory_state']['modes']
        and all(type(key)is str and isinstance(value,torch.Tensor)and value.device.type=='cpu'
            and bool(torch.isfinite(value).all())for key,value in state.items()),'REPORT_CPU_STATE_HEADERS_NAMES_MODES')
    model_hash=core.state_sha(state);rng_hash=core.state_sha(checkpoint['rng_state'])
    need(model_hash==factory['factory_state']['state']and rng_hash==factory['factory_state']['full_RNG'],
        'REPORT_ACTUAL_CHECKPOINT_MODEL_RNG_HASHES')
    core.require_checkpoint_parent_stopped(seal['process'])
    # The returned seal is JSON metadata only; release all checkpoint tensors
    # before the much larger prediction/target population is decoded.
    seal=copy.deepcopy(seal);factory=copy.deepcopy(factory);del checkpoint,state
    record=seal['prediction'];expected=_factory_outputs(plan['metadata']['model_contract']);task=plan['metadata']['model_contract']['price_fact_task_contract']
    need(record['arrays']==plan['inputs']['capture_prediction'],'REPORT_ACTUAL_CAPTURE_ARCHIVE_REF')
    prediction=decode_npz(plan['inputs']['capture_prediction'],record['array_headers'])
    old._count(counts,'prediction_archive_decodes');old._count(counts,'prediction_arrays_decoded',16)
    need(set(prediction)==set(expected)|{'issue_ns','source_rows'}and len(prediction)==16,'REPORT_EXACT_SIXTEEN_PREDICTIONS')
    n=task['rows']
    for key in('issue_ns','source_rows'):
        value=prediction[key]
        need(value.dtype==np.int64 and value.shape==(n,)and old.base.digest(value)==task[key+'_sha256'],'REPORT_CAPTURE_ORIGINAL_AXIS:'+key)
    for key,wanted in expected.items():
        value=prediction[key]
        need(value.dtype==wanted.dtype and value.shape==(n,*wanted.shape),'REPORT_CAPTURE_RAW_HEADER:'+key)
        for left in range(0,n,4096):
            block=value[left:left+4096]
            need(np.isfinite(block).all()and np.array_equal(block,np.broadcast_to(wanted,block.shape)),
                'REPORT_CAPTURE_ACTUAL_FACTORY_VALUES:'+key)
    for value in prediction.values():value.flags.writeable=False
    need(not torch.cuda.is_initialized()and core.state_sha(_price_report_cpu_rng())==before,'REPORT_CAPTURE_PROCESS_RNG_NONMUTATION')
    authentication={'forward_capture':seal,'cpu_checkpoint_authenticated':True,'checkpoint_authenticated_on_cpu':True,
        'checkpoint_model_state_sha256':model_hash,'checkpoint_RNG_sha256':rng_hash,
        'admitted_policy_verified':True,'original_process_stopped':True,'state_RNG_modes_preserved':True,
        'producer_plan':plan['inputs']['capture_plan'],'claim':plan['inputs']['capture_claim'],
        'source_qualification':plan['inputs']['capture_source_qualification'],'source_owners':copy.deepcopy(seal['source_owners']),
        'model_contract_sha256':seal['model_contract_sha256'],'counts_before_checkpoint':copy.deepcopy(seal['counts_before_checkpoint']),
        'actual_archive_arrays':16,'actual_original_TRAIN_rows':n,'model_weights_restored':False,
        'CPU_reconstruction_used_as_REFERENCE':False,'current_process_RNG_preserved':True}
    return prediction,authentication,factory,copy.deepcopy(seal['native20_projection'])


@contextlib.contextmanager
def _price_report_zero_model(counts):
    import torch
    from unittest.mock import patch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(not torch.cuda.is_initialized(),'REPORT_CUDA_UNINITIALIZED_ENTRY')
    before=core.state_sha(_price_report_cpu_rng())
    def blocked(key):
        def deny(*args,**kwargs):counts[key]+=1;raise RuntimeError('PRICE_FACT_REPORT_FORBIDDEN:'+key)
        return deny
    with contextlib.ExitStack()as stack:
        for owner,name,key in((torch.nn.Module,'__init__','model_constructions'),(torch.nn.Module,'_call_impl','NN_forwards'),
            (torch.nn.Module,'load_state_dict','model_restores'),(torch.optim.Optimizer,'__init__','optimizer_constructions'),
            (torch.cuda,'_lazy_init','CUDA_initializations'),(torch.Tensor,'backward','backward_calls'),
            (torch.autograd,'backward','backward_calls'),(torch.autograd,'grad','backward_calls')):
            stack.enter_context(patch.object(owner,name,blocked(key)))
        yield before
    need(not torch.cuda.is_initialized()and core.state_sha(_price_report_cpu_rng())==before,'REPORT_PROCESS_RNG_CUDA_NONMUTATION')


def report_cpu_runtime():
    """Current CPU library/source metadata only; no GPU query or context."""
    import platform,subprocess,torch
    from datetime import datetime,timezone
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    need(not torch.cuda.is_initialized(),'REPORT_RUNTIME_NO_CUDA')
    value={'schema_version':'gx1_price_fact_initial_report_cpu_runtime_v1','observed_utc':datetime.now(timezone.utc).isoformat(),
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=execution.REPO,text=True).strip(),
        'wsl_boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'library_versions':{'python':platform.python_version(),'numpy':np.__version__,'torch':str(torch.__version__),'torch_cuda':torch.version.cuda},
        'cuda_initialized':False,'no_model_or_checkpoint_opened':True,'cpu_only':True}
    need(not torch.cuda.is_initialized(),'REPORT_RUNTIME_NO_CUDA_BOOKEND');return value


def report_inspect(path,sha256,*,admitted):
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    old=_old();plan=execution.read_plan(path,sha256);guard=_price_payload_guard(plan)
    facts=execution.report_launch_facts(path,sha256)
    docs={key:old.base.read(value)for key,value in plan['inputs'].items()if Path(value['path']).suffix=='.json'}
    parent=execution.require_report_capture_metadata(plan,docs);runtime=report_cpu_runtime()
    need(all(value==docs['capture_plan']['metadata']['runtime']['library_versions'][key]
        for key,value in runtime['library_versions'].items()),'REPORT_EXACT_CPU_LIBRARY_IDENTITY')
    need(guard['physical_payload_opens']=={}and guard['denied_attempts']==0,'REPORT_PREFLIGHT_ZERO_PAYLOAD')
    return {'plan':{'path':str(path),'sha256':sha256},'plan_value':plan,'documents':docs,'policy':old.base.ref(old.base.POLICY),
        'output_root':facts['output_root'],'preflight':not admitted,'payload_guard':guard,'capture_metadata':parent,
        'cpu_runtime':runtime,'cuda_initialized':False}


def _price_report_admitted_policy(plan,claim):
    """Retain the exact report admission after the mutable policy is closed."""
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    old=_old();binding=claim['policy']
    need(old.base.ref(old.base.POLICY)==binding,'REPORT_ADMITTED_POLICY_CURRENT_SHA')
    raw=old.base.POLICY.read_bytes();text=raw.decode('utf-8')
    need(hashlib.sha256(raw).hexdigest()==binding['sha256']and text.encode('utf-8')==raw,'REPORT_ADMITTED_POLICY_EXACT_BYTES')
    body={'encoding':'utf-8','sha256':binding['sha256'],'json_text':text}
    execution.require_report_admitted_policy(plan,claim,body)
    need(old.base.ref(old.base.POLICY)==binding,'REPORT_ADMITTED_POLICY_READ_BOOKEND');return body


def run_report(path,sha256,*,preflight=False):
    import torch
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    firewall=install_native_m5_direction_io_firewall();old=_old();counts=dict.fromkeys(execution.report_role_limits(),0)
    with _price_report_zero_model(counts)as process_rng:
        bound=report_inspect(path,sha256,admitted=not preflight);plan=bound['plan_value']
        proof=execution.require_report_execution(path,sha256,bound_metadata=bound)
        if preflight:
            need(all(value==0 for value in counts.values()),'REPORT_PREFLIGHT_ZERO_WORK')
            return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL','plan':bound['plan'],'execution':proof}
        root=Path(bound['output_root']);root.mkdir()
        claim_document={'plan':bound['plan'],'policy':bound['policy'],'role':execution.REPORT_ROLE,
            'pid':os.getpid(),'observed_utc':old.datetime.now(old.timezone.utc).isoformat(),'execution':proof}
        claim=old.base.publish_json(root,'CLAIM.json',claim_document)
        guard=bound['payload_guard'];guard['enabled']=True
        def timeout(*_):raise TimeoutError('PRICE_FACT_REPORT_DEADLINE_CONSUMED_NO_RELAUNCH')
        previous=signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);started=time.monotonic()
        try:
            admitted_policy=_price_report_admitted_policy(plan,claim_document)
            prediction,authenticated,factory,projection=_price_report_authenticate_capture(plan,bound['documents'],counts)
            ctx=_price_report_context(plan,bound['documents'],counts,prediction)
            scores=_price_readout(prediction,ctx,counts,root)
            readout={'prediction':authenticated['forward_capture']['prediction'],'native20_projection':projection,**scores,
                'state_RNG_modes_preserved':True,'all_raw_published_arrays_finite':True,
                'actual_device_7250_outputs_match_factory_exactly':True,'actual_device_6386_outputs_match_factory_exactly':True,
                'factory_output_equality_required':True,'actual_device_output_origin':'authenticated_original_GPU_capture_not_this_CPU_report'}
            reports=set(execution.report_output_names())-{'CLAIM.json','RESULT.json','TERMINAL.json'}
            need({item.name for item in root.iterdir()}==reports|{'CLAIM.json'},'REPORT_EXACT_TWENTYONE_PUBLISHED_PACKETS')
            counts['report_packets_published']=len(reports)
            need(counts==plan['limits']and all(type(value)is int for value in counts.values()),'REPORT_EXACT_ZERO_NN_COUNTERS')
            execution.report_source_bookends(plan)
            need(old.base.ref(old.base.POLICY)==bound['policy']and old.base.ref(path)==bound['plan']
                and old.base.ref(plan['source_qualification']['path'])==plan['source_qualification'],'REPORT_POLICY_PLAN_Q_BOOKENDS')
            for value in plan['inputs'].values():need(old.base.ref(value['path'])==value,'REPORT_ALL_INPUT_SHA_BOOKENDS')
            need(guard['physical_payload_opens']==plan['physical_io']['per_path_open_counts']
                and guard['denied_attempts']==firewall['denied_attempts']==0 and not torch.cuda.is_initialized(),
                'REPORT_EXACT_FIVE_PAYLOAD_IO_ZERO_CUDA')
            from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
            need(core.state_sha(_price_report_cpu_rng())==process_rng,'REPORT_RNG_UNCHANGED_BEFORE_COMPLETION')
            result=old.base.publish_json(root,'RESULT.json',{'schema_version':execution.REPORT_SCHEMA+'_result',
                'complete':True,'role':execution.REPORT_ROLE,'plan':bound['plan'],'claim':claim,'factory':factory,
                'capture_plan':plan['inputs']['capture_plan'],'capture_claim':plan['inputs']['capture_claim'],
                'capture_checkpoint':plan['inputs']['capture_checkpoint'],'capture_prediction':plan['inputs']['capture_prediction'],
                'capture_authentication':authenticated,'admitted_policy':admitted_policy,
                'readout':readout,'counts':counts,'elapsed_seconds':time.monotonic()-started,
                'execution':proof,'runtime':bound['cpu_runtime'],'payload_guard':guard,'direction_io_firewall':firewall,
                'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,'plan_unchanged':True,
                'source_qualification_unchanged':True,'checkpoint_authenticated_on_cpu':True,'model_weights_restored':False,
                'training_performed':False,'test_data_used':False,'current_process_RNG_preserved':True,
                'generalization_proven':False,'economic_edge_proven':False})
            terminal={'status':'COMPLETE','exit_code':0,'role':execution.REPORT_ROLE,'plan':bound['plan'],'claim':claim,
                'result':result,'source_unchanged':True,'test_data_used':False}
            old.base.publish_json(root,'TERMINAL.json',terminal);return terminal
        except BaseException as error:
            old.base.publish_json(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'role':execution.REPORT_ROLE,
                'plan':bound['plan'],'claim':claim,'counts':counts,'error_type':type(error).__name__,'error':str(error),
                'source_unchanged':None,'test_data_used':False})
            raise
        finally:guard['enabled']=False;signal.alarm(0);signal.signal(signal.SIGALRM,previous)


def _price_composite_initial_constants(plan,docs,ctx,counts):
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    from gx1.audit.native_m5_full_direction_study_v1 import decode_npz
    old=_old();chain=execution.require_composite_initial_metadata(plan,docs)
    result=chain['report_result'];spec=plan['metadata']['model_contract'];record=result['readout']['prediction']
    arrays=decode_npz(plan['inputs']['initial_prediction'],record['array_headers'])
    old._count(counts,'initial_prediction_archive_decodes');old._count(counts,'initial_prediction_arrays_decoded',16)
    expected=_factory_outputs(spec);task=spec['price_fact_task_contract'];n=task['rows']
    need(set(arrays)==set(expected)|{'issue_ns','source_rows'}and len(arrays)==16,'COMPOSITE_EXACT_SIXTEEN_ARRAYS')
    for key in('issue_ns','source_rows'):
        actual=arrays[key]
        need(actual.dtype==np.int64 and actual.shape==(n,)and old.base.digest(actual)==task[key+'_sha256'],'COMPOSITE_ORIGINAL_TRAIN_AXIS:'+key)
    constants={}
    for key,value in expected.items():
        actual=arrays[key];need(actual.dtype==value.dtype and actual.shape==(n,*value.shape),'COMPOSITE_INITIAL_RAW_HEADER:'+key)
        for left in range(0,n,4096):
            need(np.isfinite(actual[left:left+4096]).all()and np.array_equal(actual[left:left+4096],
                np.broadcast_to(value,actual[left:left+4096].shape)),'COMPOSITE_ALL_ACTUAL_INITIAL_FACTORY_ROWS:'+key)
        constants[key]=np.array(actual[0],copy=True)
    del arrays
    measured={key:np.broadcast_to(value,(ctx['rows'],*value.shape))for key,value in constants.items()}
    proof={'prediction':plan['inputs']['initial_prediction'],'initial_plan':plan['inputs']['initial_plan'],
        'initial_result':plan['inputs']['initial_result'],'initial_terminal':plan['inputs']['initial_terminal'],
        'capture_plan':chain['report_plan']['inputs']['capture_plan'],'capture_claim':chain['report_plan']['inputs']['capture_claim'],
        'capture_checkpoint':chain['report_plan']['inputs']['capture_checkpoint'],'composite_initial_reference':True,
        'rows_verified':n,'arrays_verified':16,'all_raw_F32_factory_constants_verified':True,'axes_match_original_TRAIN':True,
        'new_prior_fit_or_INITIAL_weights_used':False,'verification_chunk_max_rows':4096,'actual_archive_arrays':16,
        'TRAIN_rows':n,'reference_rows':ctx['rows'],'all_original_TRAIN_rows_and_constants_verified':True,
        'CPU_reconstruction_used_as_REFERENCE':False,'trained_model_used_as_REFERENCE':False,
        'TRAIN_issue_ns_sha256':task['issue_ns_sha256'],'TRAIN_source_rows_sha256':task['source_rows_sha256'],
        'actual_F32_constants_sha256':{key:old.base.digest(np.ascontiguousarray(value))for key,value in constants.items()}}
    return measured,proof



def _price_probe_indices(ctx):
    """At most B96 genuine diagnostic rows; never an optimizer visitation schedule."""
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _joint_state_path_masks
    old=_old()
    truth=ctx['direction_truth'];ak,a,dk,u=(truth[key]for key in('state_activity_known','state_activity','state_direction_known','state_up'))
    cohorts={};timeframes=ctx['task']['timeframes']
    for key,mask in zip(old.DIRECTION_PATH_KEYS[:3],(ak,ak&~a&dk,ak&a&dk)):
        for j,tf in enumerate(timeframes):cohorts[key+':'+tf]=mask[:,j].any(axis=1)
    for j,tf in enumerate(timeframes):
        cohorts['direction_only:'+tf]=(dk[:,j]&~ak[:,j]).any(axis=1)
        cohorts['hazard_risk:'+tf]=truth['issue_direction_known'][:,j]&(truth['risk_known_through_ns'][:,j]>=truth['issue_ns']+300_000_000_000)
        cohorts['first_event:'+tf]=truth['first_event_observed'][:,j]
    known,sign=truth['increment_known'],truth['increment_sign']
    for label,mask in(('known',known),('nonzero',known&(sign!=0)),('down',known&(sign<0)),('neutral',known&(sign==0)),('up',known&(sign>0))):
        cohorts['increment:'+label]=mask.any(axis=1)
    masks=_joint_state_path_masks(ctx['target']['state_truth'],rows=ctx['rows'],fold_upper_ns=ctx['task']['fit_cutoff_ns'],
        observation_contracts=ctx['task']['observation_contracts'],observation_role='TRAIN')
    for key in('A','C','S'):
        for j,tf in enumerate(timeframes):cohorts['base_'+key+':'+tf]=masks[key][:,j]
    for j,tf in enumerate(timeframes):
        for k in range(7):cohorts['base_path:'+tf+':'+str(k)]=ctx['target']['target_mask'][:,j,k]
    # The existing85 base cohorts plus these7 have at most92 first witnesses.
    facts=ctx['price_truth'];pk=facts['net_price_known'];y=facts['net_change_bps']
    fsm=truth['state_activity_known'][:,0]&truth['state_direction_known'][:,0]
    for label,mask in(('known',pk),('nonzero',pk&(y!=0)),('down',pk&(y<0)),
                       ('exact_zero',pk&(y==0)),('up',pk&(y>0)),('unknown',~pk),
                       ('known_FSM_unconfirmed',pk&~fsm)):
        cohorts['price:'+label]=mask.any(axis=1)
    selected=set();unsupported=[]
    for label,mask in cohorts.items():
        where=np.flatnonzero(mask)
        if len(where):selected.add(int(where[0]))
        else:unsupported.append(label)
    need(len(selected)<=96,'DIRECTION_PATH_DIAGNOSTIC_ROOT_COHORT_BOUND')
    for row in range(ctx['rows']):
        if len(selected)>=min(96,ctx['rows']):break
        selected.add(row)
    return np.asarray(sorted(selected),np.int64),unsupported

def _price_direct_oracle(model_output,price_truth,*,fit_rms_bps,scale):
    """Independent F64 derivatives; NaN placeholders are indexed out first."""
    import torch
    mean,c,u=(model_output[key].detach().to(torch.float64)for key in PRICE_KEYS)
    device=mean.device;known=torch.as_tensor(price_truth['net_price_known'],device=device)
    target=torch.as_tensor(price_truth['net_change_bps'],dtype=torch.float64,device=device)
    rms=torch.as_tensor(fit_rms_bps,dtype=torch.float64,device=device)
    need(rms.shape==(288,)and bool(torch.isfinite(rms).all())and bool((rms>0).all()),'PRICE_PROBE_FROZEN_RMS')
    masks=(known,known,torch.zeros_like(known));masks[2][known]=target[known]!=0
    values=[torch.zeros_like(mean),torch.zeros_like(c),torch.zeros_like(u)]
    expanded=rms.expand_as(mean)
    values[0][known]=2*(mean[known]-target[known])/expanded[known].square()
    def residual(z,label):return torch.where(label,-torch.sigmoid(-z),torch.sigmoid(z))
    values[1][known]=residual(c[known],target[known]!=0)
    nonzero=masks[2];values[2][nonzero]=residual(u[nonzero],target[nonzero]>0)
    return [value*scale for value in values],masks

def _price_gradient_probe(model,optimizer,ctx,counts):
    import torch
    from gx1.audit import native_m5_full_direction_study_v1 as witness_owner
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _joint_state_path_masks
    old=_old()
    before,outside=old._state(model),old._outside(model);opt=core.state_sha(optimizer.state_dict());take,unsupported=_price_probe_indices(ctx)
    keys=old.JOINT_OUTPUT_KEYS[:4]+old.DIRECTION_PATH_KEYS+PRICE_KEYS
    isolated = ctx.get('auxiliary_loss_weight', 1.0) == 0.0
    try:
        model.eval();optimizer.zero_grad(set_to_none=True);out=_price_forward(model,ctx,take,counts);packet=_price_components(out,ctx,take)
        need(packet['loss']is not None,'PRICE_FACT_GENUINE_DIAGNOSTIC_SUPPORTED')
        direct=torch.autograd.grad(packet['loss'],tuple(out[key]for key in keys),retain_graph=True,allow_unused=isolated)
        old._count(counts,'direct_loss_autograd_calls')
        truth=old._joint_batch_truth(ctx,take);device=out[keys[0]].device
        masks=_joint_state_path_masks(truth,rows=len(take),fold_upper_ns=ctx['task']['fit_cutoff_ns'],
            observation_contracts=ctx['task']['observation_contracts'],observation_role='TRAIN')
        known=[torch.as_tensor(masks[key],device=device)for key in('A','C','S')]
        known.append(torch.as_tensor(ctx['target']['target_mask'][take].copy(),device=device))
        scale=(ctx['rows']/96)/ctx['price_statistics']['global_TRAIN_M'];oracle=[]
        for key,label,mask in zip(keys[:3],('activity','side_known','side_up'),known[:3]):
            value=torch.zeros_like(out[key],dtype=torch.float64);z=out[key].detach().to(torch.float64);y=torch.as_tensor(truth[label],device=device).bool()
            value[mask]=torch.where(y,-torch.sigmoid(-z),torch.sigmoid(z))[mask]*scale;oracle.append(value)
        value=torch.zeros_like(out[keys[3]],dtype=torch.float64);mask=known[3]
        target=torch.as_tensor(ctx['target']['target_atr'][take].copy(),device=device);rms=ctx['direction_loss_context']['fit_rms_atr'].expand_as(value)
        value[mask]=2*(out[keys[3]][mask].detach().to(torch.float64)-target[mask])/rms[mask].square()*scale;oracle.append(value)
        extra,extra_masks=old._direction_path_direct_oracle(out,old._direction_path_batch_truth(ctx,take),fold_upper_ns=ctx['task']['fit_cutoff_ns'],scale=scale)
        oracle+=extra;known+=list(extra_masks)
        price_oracle,price_masks=_price_direct_oracle(out,{k:v[take]for k,v in ctx['price_truth'].items()},
            fit_rms_bps=ctx['price_statistics']['RMS_bps_float64'],scale=scale)
        oracle+=price_oracle;known+=list(price_masks);comparisons=[]
        for key,gradient,expected,mask in zip(keys,direct,oracle,known):
            if isolated and key not in PRICE_KEYS:
                need(gradient is None, 'PRICE_ABLATION_AUXILIARY_OUTPUT_GRAPH:' + key)
                comparisons.append({'output':key,'gradient_graph_connected':False,'expected_nonzero_cells':0})
                continue
            need(gradient is not None, 'PRICE_FACT_MATERIALIZED_DIRECT_GRADIENT:' + key)
            difference=(gradient.to(torch.float64)-expected).abs();bound=8*torch.finfo(torch.float32).eps*expected.abs().clamp_min(scale)
            need(bool(torch.isfinite(gradient).all())and bool((gradient[~mask]==0).all()),'PRICE_FACT_FINITE_OFFMASK_DIRECT_GRADIENT:'+key)
            need(bool(torch.isfinite(expected).all())and bool((difference<=bound).all()),'PRICE_FACT_F64_DIRECT_DERIVATIVE_ORACLE:'+key)
            comparisons.append({'output':key,'maximum_absolute_error':float(difference.max()),'maximum_absolute_roundoff_bound':float(bound.max()),
                'within_F32_roundoff_bound':True,'expected_nonzero_cells':int(torch.count_nonzero(expected))})
        packet['loss'].backward();old._count(counts,'backward_calls');witness=witness_owner._qualification_gradient_witness(model)
        need(witness['encoder_data_gradient_L2']>0,'PRICE_FACT_POSITIVE_ENCODER_CONTACT_AFTER_HEAD_UPDATES')
        def norm(layer):
            gradient=layer.weight.grad
            return torch.zeros(layer.out_features,dtype=torch.float64,device=layer.weight.device)if gradient is None else gradient.to(torch.float64).square().sum(dim=1)
        groups={'A':model.readout.state.activity_heads,'C':model.readout.certification,'S':model.readout.state.side_heads,'path_q':model.readout.path,
            **{key:model.readout.direction_path_state_heads[key]for key in old.DIRECTION_PATH_KEYS[:3]},
            old.DIRECTION_PATH_KEYS[3]:model.readout.direction_path_hazard_heads}
        norms={key:torch.stack([norm(group[tf])for tf in ctx['task']['timeframes']])for key,group in groups.items()}
        norms.update({key:norm(model.readout.direction_path_increment_heads[key])for key in old.DIRECTION_PATH_KEYS[4:]})
        norms.update({key:norm(model.readout.price_fact_heads[key])for key in PRICE_KEYS})
        need(all(bool(torch.isfinite(value).all())for value in norms.values()),'PRICE_FACT_FINITE_ALL13_HEAD_GROUP_GRADIENTS')
        report={'probe_has_risk':True,'direct_output_order':list(keys),
            'direct_gradients_materialized':[value is not None for value in direct],
            'nonzero_direct_gradient_counts':{key:(value!=0).sum(dim=0).cpu().tolist()
                for key,value in zip(keys,direct) if value is not None},
            'readout_weight_gradient_norm2':{key:value.cpu().tolist()for key,value in norms.items()},'F64_derivative_oracle':comparisons,
            **old._direction_path_step_sums(packet['base_full_day']),'parameter_gradient_witness':witness,'all_direct_gradients_finite':True,'outside_support_direct_gradients_zero':True,
            'future_mask_as_model_input':False,'diagnostic_cohort_not_training_visit_order':True,'diagnostic_TRAIN_rows':take.tolist(),
            'diagnostic_issue_ns_sha256':old.base.digest(ctx['target']['issue_ns'][take]),'unsupported_diagnostic_cohorts':unsupported,
            'direction_path_prior_fit_status':ctx['direction_statistics']['prior_fit_status'],
            'D_only_mixture_derivative_includes_all3_state_logits':not isolated,
            'zero_residual_or_latent_derivative_not_missing_support':True,'per_root_TF_or_latent_nonzero_required':False,
            'unsupported_prior_reference_is_not_learned':True,'native20_additional_training_observations':False,
            'observed_denominator':packet['observed_denominator'],'frozen_TRAIN_M':packet['frozen_TRAIN_M'],
            'base_full_day_observed_denominator':packet['base_full_day']['observed_denominator'],
            'price_MSE_sum':float(packet['price_MSE_sum'].detach()),
            'price_ternary_NLL_sum':float(packet['price_ternary_NLL_sum'].detach()),
            'price_known_counts':packet['price_fact']['known_counts'].detach().cpu().tolist(),
            'price_direct_support_counts':{key:mask.sum(dim=0).cpu().tolist()for key,mask in zip(PRICE_KEYS,price_masks)},
            'price_target_known_mask_independent_of_FSM':True,
            'price_exact_zero_has_no_conditional_UP_gradient':True,
            'aggregate_encoder_contact_is_not_price_predictive_utility':True}
        if isolated:
            auxiliary = [p for name, p in model.trainable_named_parameters()
                         if name.startswith('readout.') and not name.startswith('readout.price_fact_heads.')]
            need(auxiliary and all(p.grad is None and p not in optimizer.state for p in auxiliary),
                 'PRICE_ABLATION_AUXILIARY_PARAMETER_GRADIENT_OR_OPTIMIZER_STATE')
            report.update(auxiliary_loss_weight=0.0, auxiliary_output_gradients_absent=True,
                          auxiliary_readout_parameter_gradients_absent=True)
    finally:
        optimizer.zero_grad(set_to_none=True)
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(old._state(model)==before and old._outside(model)==outside and core.state_sha(optimizer.state_dict())==opt,'PRICE_FACT_PROBE_NONMUTATION')
    old._count(counts,'gradient_probe_calls');return report


def _price_step_sums(packet):
    old=_old();price=packet['price_fact']
    return {'base_full_day':old._direction_path_step_sums(packet['base_full_day']),
        'numerator':float(packet['numerator'].detach()),'price_MSE_sum':float(packet['price_MSE_sum'].detach()),
        'price_ternary_NLL_sum':float(packet['price_ternary_NLL_sum'].detach()),
        'price_known_counts':price['known_counts'].detach().cpu().tolist(),
        'observed_denominator':packet['observed_denominator'],'frozen_TRAIN_M':packet['frozen_TRAIN_M']}


def _price_training_step(model,optimizer,ctx,take,counts,*,logical,canonical,expected_update=None):
    """Explicit7250 objective; inherited joint flags never choose a different loss."""
    import torch
    old=_old();need(ctx.get('price_fact')is True,'PRICE_TRAINING_CONTEXT')
    optimizer.zero_grad(set_to_none=True)
    out = _price_training_forward(model, ctx, take, counts)
    packet = _price_components(out, ctx, take)
    applied=packet['loss']is not None
    need(type(packet['frozen_TRAIN_M'])is int and packet['frozen_TRAIN_M']==ctx['price_statistics']['global_TRAIN_M']
        and type(packet['observed_denominator'])is int and packet['observed_denominator']>=0
        and applied is(packet['observed_denominator']>0)
        and packet['optimizer_step_allowed']is applied and packet['all_null_batch']is(not applied)
        and packet['skip_update']is(not applied)
        and (expected_update is None or type(expected_update)is bool and applied is expected_update),
        'EXACT_PRICE_POPULATION_SUPPORT_BEFORE_UPDATE')
    initial_gradient = {}
    if applied:
        packet['loss'].backward();old._count(counts,'backward_calls')
        if logical == canonical == 0 and ctx.get('auxiliary_loss_weight', 1.0) == 0.0:
            trainable = dict(model.trainable_named_parameters())
            price_weights = [trainable['readout.price_fact_heads.' + key + '.weight'] for key in PRICE_KEYS]
            backbone = [p for name, p in trainable.items() if name.startswith('backbone.')]
            need(any(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in price_weights),
                 'PRICE_ABLATION_FACTORY_PRICE_HEAD_GRADIENT')
            need(backbone and all(p.grad is None or not bool(torch.count_nonzero(p.grad)) for p in backbone),
                 'PRICE_ABLATION_FACTORY_BACKBONE_DATA_GRADIENT_ZERO')
            initial_gradient['price_ablation_initial_gradient'] = {
                'price_head_weight_data_gradient_nonzero': True,
                'backbone_data_gradient_zero': True,
            }
        norm=torch.nn.utils.clip_grad_norm_(model.trainable_parameters(),1.,error_if_nonfinite=True)
        optimizer.step();old._count(counts,'optimizer_updates')
    else:norm=None;old._count(counts,'all_null_batches')
    optimizer.zero_grad(set_to_none=True);old._count(counts,'logical_batches_consumed')
    need(all(p.grad is None for p in model.parameters()),'PRICE_TRAINING_GRADS_NONE')
    return {'logical_index':logical,'canonical_batch':canonical,'rows':len(take),'optimizer_update_applied':applied,
        **_price_step_sums(packet),'loss':None if not applied else float(packet['loss'].detach()),
        'preclip_total_norm':None if norm is None else float(norm), **initial_gradient}


def _price_phase_time():
    """Observe completed CUDA work without changing state, RNG or work counters."""
    import torch
    if torch.cuda.is_initialized():torch.cuda.synchronize()
    return time.monotonic()


def _execute_price_training(plan,binding,root,docs,counts):
    """WARM/COLD endpoints over the existing checkpoint and strict full10 owners."""
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    need(execution.is_price_training(plan)and plan['role']in('warm','cold'),'PRICE_WARM_COLD_ONLY')
    old=_old()
    _phase_timing={'schema_version':'gx1_price_fact_training_phase_timing_v1','clock':'time.monotonic',
        'CUDA_completion':'synchronize_before_and_after_initialized_GPU_phases','steps':[],'checkpoints':[]}
    _phase_started=_price_phase_time()
    ctx=_price_training_context(plan,docs,counts)
    _phase_timing['context_seconds']=_price_phase_time()-_phase_started
    _phase_started=_price_phase_time()
    initial,initial_proof=_price_initial_constants(plan,docs,ctx,counts)
    ctx.update(initial_reference=initial,initial_reference_authentication=initial_proof)
    _phase_timing['initial_authentication_seconds']=_price_phase_time()-_phase_started
    _phase_started=_price_phase_time()
    runtime=core.future_cuda_seed_and_runtime(plan)
    _phase_timing['runtime_seconds']=_price_phase_time()-_phase_started
    _phase_started=_price_phase_time()
    model=_build_price_model(plan,docs,ctx,torch.device('cuda:0'));old._count(counts,'model_constructions')
    names=[name for name,_ in model.trainable_named_parameters()]
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':model.research_objective,
        'factory_state':old._state(model),'outside':old._outside(model),'optimizer_parameter_names':names}
    need(factory==docs['initial_result']['factory'],'FRESH_PRICE_FACTORY_EQUALS_INITIAL_NOT_WEIGHT_INITIALIZER')
    ctx['direction_loss_context']=old._direction_path_loss_context(model,ctx)
    optimizer=torch.optim.AdamW(model.trainable_parameters(),**plan['recipe']['optimizer']);old._count(counts,'optimizer_constructions')
    model.train(True);outside=old._outside(model);trajectory=_price_training_trajectory_for_execution(plan,docs,names)
    _phase_timing['factory_optimizer_seconds']=_price_phase_time()-_phase_started
    origin=binding;start=0;steps=[];scores={'INITIAL':plan['inputs']['initial_result']};checkpoints={};restored=None
    role=plan['role']
    if role=='cold':
        _phase_started=_price_phase_time()
        receipt,reference=old._dynamic_warm_receipts(plan,docs)
        restore_plan,restore_checkpoint=plan['inputs']['warm_plan'],plan['inputs']['warm_checkpoint']
        need(receipt['plan']==reference['plan']==restore_plan and receipt['checkpoint']==restore_checkpoint,'PRICE_COLD_OWN_WARM_LINEAGE')
        core.require_checkpoint_parent_stopped(receipt['parent_process'])
        need(old.base.ref(restore_checkpoint['path'])==restore_checkpoint,'PRICE_COLD_BEFORE_CHECKPOINT_SHA')
        checkpoint=torch.load(restore_checkpoint['path'],map_location='cpu',weights_only=True);old._count(counts,'checkpoint_loads');origin=restore_plan
        train.strict_restore(model,optimizer,checkpoint,trajectory=trajectory,original_plan_ref=origin,expected_cursor=1,
            current_runtime=plan['metadata']['runtime'],expected_state_proof=receipt['proof'],optimizer_parameter_names=names)
        need(old.base.ref(restore_checkpoint['path'])==restore_checkpoint,'PRICE_COLD_AFTER_CHECKPOINT_SHA')
        old._count(counts,'model_restores');steps=copy.deepcopy(checkpoint['steps']);start=1;restored=receipt['proof'];del checkpoint
        _phase_timing['restore_seconds']=_price_phase_time()-_phase_started
    order=trajectory['schedule']['qualification_batch_order']
    need(order==[0,plan['metadata']['batch_support']['batches']-1]and len(order)==2,'PRICE_WARM_COLD_ENDPOINT_ORDER')
    for logical in range(start,2):
        canonical=order[logical];take=np.arange(canonical*96,min((canonical+1)*96,ctx['rows']),dtype=np.int64)
        _phase_started=_price_phase_time()
        record=_price_training_step(model,optimizer,ctx,take,counts,logical=logical,canonical=canonical,
            expected_update=trajectory['schedule']['update_flags'][logical])
        _phase_timing['steps'].append({'logical_index':logical,'canonical_batch':canonical,'rows':len(take),
            'elapsed_seconds':_price_phase_time()-_phase_started})
        record.update(issue_ns_sha256=old.base.digest(ctx['target']['issue_ns'][take]),source_rows_sha256=old.base.digest(ctx['target']['source_rows'][take]));steps.append(record)
        need(old._outside(model)==outside,'PRICE_TRAINING_OUTSIDE_IMMUTABLE');cursor=logical+1
        name='CURSOR001'if cursor==1 else'REFERENCE_CURSOR002'if role=='warm'else'REPLAYED_CURSOR002'
        _phase_started=_price_phase_time()
        checkpoints[name]=old.previous._checkpoint(model,optimizer,trajectory,origin,cursor,steps,scores,runtime,root,name,counts)
        _phase_timing['checkpoints'].append({'name':name,'elapsed_seconds':_price_phase_time()-_phase_started})
    report={'factory':factory,'trajectory':trajectory,'steps':steps,'checkpoints':checkpoints,'restored_full10_proof':restored,
        'runtime':runtime,'old_weights_loaded':False,'training_performed':counts['optimizer_updates']>0,
        'initial_reference_authentication':initial_proof,'frozen_TRAIN_M':ctx['price_statistics']['global_TRAIN_M'],
        'direction_path_prior_fit_status':ctx['direction_statistics']['prior_fit_status'],
        'technical_mechanics_are_not_learning':True,'unsupported_prior_reference_is_not_learned':True,
        'native20_additional_training_observations':False,'price_target_known_mask_independent_of_FSM':True}
    if role=='warm':
        _phase_started=_price_phase_time()
        report['gradient_contact']=_price_gradient_probe(model,optimizer,ctx,counts)
        _phase_timing['gradient_probe_seconds']=_price_phase_time()-_phase_started
    else:
        actual=checkpoints['REPLAYED_CURSOR002']['receipt_document']
        need(actual['proof']==reference['proof']and actual['outside']==reference['outside']
            and core.checkpoint_process_identity()!=receipt['parent_process'],'PRICE_COLD_NEXT_STEP_FULL10_BITEXACT')
        report['cold_parity']={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True}
    report['phase_timing']=_phase_timing
    return report


def _price_trained_readout(model,ctx,counts,root,initial,initial_ref):
    """Persist all genuine TRAIN forecasts before scoring against the own INITIAL."""
    import torch
    from gx1.models import native_m5_low_adverse_mean_v1 as model_owner
    from gx1.audit import native_ta_feature_evidence_v1 as direction_evidence
    from gx1.audit.native_m5_price_fact_evidence_v1 import price_fact_score_sums
    old=_old();n=ctx['rows'];before,outside=old._state(model),old._outside(model)
    shapes=_factory_outputs(model.research_objective)
    prediction={'issue_ns':ctx['target']['issue_ns'],'source_rows':ctx['target']['source_rows'],
        **{key:np.empty((n,*value.shape),value.dtype)for key,value in shapes.items()}}
    reference=ctx['initial_reference'];authentication=ctx['initial_reference_authentication']
    need(set(reference)==set(shapes)and authentication['arrays_verified']==16
        and authentication['all_original_TRAIN_rows_and_constants_verified']is True
        and authentication['trained_model_used_as_REFERENCE']is False
        and all(not np.shares_memory(prediction[key],reference[key])for key in shapes),
        'SCI_AUTHENTIC_INITIAL_SEPARATE_FROM_TRAINED_ARRAYS')
    hashes={key:hashlib.sha256()for key in old.DYNAMIC_KEYS};projection_dtypes={}
    panels={}
    panel_gates=[]
    if ctx.get('auxiliary_loss_weight')==0.0:
        from gx1.audit.native_m5_low_adverse_gradient_runtime_v1 import _layout, _price_routes
        from gx1.contracts.native_m5_low_adverse_gradient_diagnosis_v1 import price_panels
        panels={panel['start']:panel for panel in price_panels()}
        layout=_layout(ctx)
    started=_price_phase_time()
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,96):
                take=np.arange(left,min(left+96,n),dtype=np.int64)
                if left in panels:
                    panel=panels[left]
                    need(left+len(take)==panel['stop'],'ABLATION_EXACT_MATCHED_PANEL')
                    with _price_routes(model,layout) as (_,_,_,gates,_):
                        out=_price_forward(model,ctx,take,counts)
                    panel_gates.append({'panel':panel,'gates':gates,
                        'issue_ns_sha256':old.base.digest(ctx['target']['issue_ns'][take]),
                        'source_rows_sha256':old.base.digest(ctx['target']['source_rows'][take])})
                else:
                    out=_price_forward(model,ctx,take,counts)
                for key in shapes:prediction[key][take]=out[key].cpu().numpy()
                base_out={key:out[key]for key in tuple(old.JOINT_OUTPUT_KEYS)+tuple(old.DIRECTION_PATH_KEYS)}
                projection=model_owner.native_direction_path_projection(base_out,chunk_rows=96)
                old._count(counts,'native_projection_calls')
                for key,value in projection.items():
                    array=value.cpu().numpy();need(np.isfinite(array).all(),'SCI_FINITE_NATIVE20')
                    hashes[key].update(np.ascontiguousarray(array).tobytes());projection_dtypes[key]=array.dtype.str
    finally:
        for key,module in model.named_modules():module.training=before['modes'][key]
    phases={'forward_seconds':_price_phase_time()-started}
    need(old._state(model)==before and old._outside(model)==outside,'SCI_TRAIN_READOUT_NONMUTATION')
    started=_price_phase_time()
    saved=old._publish_direction_path_npz(root,'TRAIN_FINAL.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):
        old._count(counts,key)
    phases['archive_seconds']=_price_phase_time()-started
    need(old._state(model)==before and old._outside(model)==outside,'SCI_CAPTURE_PUBLICATION_BOOKENDS')
    started=_price_phase_time()
    base_scores=old._dynamic_base_scores(prediction,ctx);ds=ctx['direction_statistics'];frozen={}
    for key,shape in zip(old.DIRECTION_PATH_KEYS,old._direction_path_shapes()):
        probability=np.asarray(ds['prior_probability_float64'][key],np.float64)
        frozen[key]=np.broadcast_to(np.log(probability)-np.log1p(-probability),(n,*shape))
    dw,df=old._direction_path_panel_writer(root,initial)
    direction_model = {key: prediction[key] for key in old.DIRECTION_PATH_KEYS}
    direction_initial = {key: reference[key] for key in old.DIRECTION_PATH_KEYS}
    if ctx.get('auxiliary_loss_weight') == 0.0:
        # Both archives already authenticate the complete C-order array bytes.
        model_headers = saved.get('array_headers')
        initial_headers = initial['readout']['prediction'].get('array_headers')
        if type(model_headers) is dict and type(initial_headers) is dict and all(
            type(model_headers.get(key)) is dict
            and model_headers[key].keys() == {'shape', 'dtype', 'sha256'}
            and model_headers[key] == initial_headers.get(key)
            for key in ('issue_ns', 'source_rows', *old.DIRECTION_PATH_KEYS)
        ):
            direction_model = direction_initial
    direction_scores=direction_evidence.direction_path_score_sums(
        model_output=direction_model,
        direction_truth=ctx['direction_truth'],task_contract=ctx['direction_task'],fit_statistics=ds,
        fold_upper_ns=ctx['task']['fit_cutoff_ns'],
        reference_outputs={'own_INITIAL_F32':direction_initial,
            'frozen_TRAIN_F64':frozen},chunk_rows=4096,panel_writer=dw)
    pw,pf=_price_panel_writer(root,initial)
    price_scores=price_fact_score_sums(model_output={key:prediction[key]for key in PRICE_KEYS},
        initial_output={key:reference[key]for key in PRICE_KEYS},price_truth=ctx['price_truth'],
        direction_truth=ctx['direction_truth'],task_contract=ctx['price_task'],fit_statistics=ctx['price_statistics'],
        base_full_day_fit_statistics=ds,fold_upper_ns=ctx['task']['fit_cutoff_ns'],chunk_rows=4096,panel_writer=pw)
    # Three joint reference scorer calls, one path call, and one price call.
    old._count(counts,'score_calls',5)
    price_storage,price_shadow=pf();full6386=old._direction_path_full_objective(base_scores,direction_scores,ds)
    full7250=_price_full_objective(full6386,price_shadow,ctx['price_statistics'])
    need(base_scores['references']['own_INITIAL_F32']==initial['readout']['base_joint50_metrics']['references']['model_F32']
        and old._direction_path_preserved_score_equal(direction_scores['references']['own_INITIAL_F32']['new_objective'],
            initial['readout']['direction_path_metrics']['references']['model']['new_objective'])
        and old._direction_path_preserved_score_equal(full7250['references']['own_INITIAL_F32'],
            initial['readout']['full7250_objective']['references']['model_F32']),
        'SCI_AUTHENTIC_INITIAL_SAME_FULL_TRAIN_REFERENCE')
    phases['scoring_seconds']=_price_phase_time()-started
    ablation={}
    if panels:
        need([cell['panel'] for cell in panel_gates]==list(panels.values()),'ABLATION_ALL_FIVE_MATCHED_PANELS')
        started=_price_phase_time()
        measurements=_price_ablation_train_measurements(prediction,ctx,panel_gates)
        phases['ablation_calendar_rank_seconds']=_price_phase_time()-started
        ablation['auxiliary_ablation_measurements']=measurements
    need(old._state(model)==before and old._outside(model)==outside,'SCI_TRAIN_SCORE_BOOKENDS')
    return {'prediction':saved,'report_storage':df(),'price_fact_report_storage':price_storage,**ablation,
        'base_joint50_metrics':base_scores,'direction_path_metrics':direction_scores,'price_fact_metrics':price_scores,
        'full6386_objective':full6386,'full7250_objective':full7250,
        'own_INITIAL_result':initial_ref,'own_INITIAL_prediction':initial['readout']['prediction']['arrays'],
        'initial_reference_authentication':authentication,'state_RNG_modes_preserved':True,
        'all_raw_published_arrays_finite':True,'factory_output_equality_required':False,'all_TRAIN_issues_scored':True,
        'frozen_TRAIN_M':ctx['price_statistics']['global_TRAIN_M'],'primary_price_quality_is_separate':True,
        'native20_projection':{'array_headers':{key:{'shape':[n,5],'dtype':projection_dtypes[key],'sha256':value.hexdigest()}
            for key,value in hashes.items()},'state_query_indices':list(model_owner.DIRECTION_PATH_NATIVE_STATE_INDICES),
            'hazard_query_indices':list(model_owner.DIRECTION_PATH_NATIVE_HAZARD_INDICES),
            'first_turn_is_full_preceding_hazard_CDF':True,'additional_training_observations':False,
            'all_projected_arrays_finite':True,'projection_is_not_F32_hazard_alias':True},
        'phase_timing':{'clock':'time.monotonic','CUDA_completion':'synchronized_GPU_phase_boundaries',**phases},
        'generalization_or_economic_edge_proven':False}


def _price_ablation_train_measurements(prediction,ctx,panel_gates):
    from gx1.audit.native_m5_frozen_calendar_rank_v1 import calendar_price_rank_arrays

    task=ctx['price_task']
    lower=np.datetime64(task['lower_ns'],'ns').astype('datetime64[M]')
    upper=np.datetime64(task['fit_cutoff_ns'],'ns').astype('datetime64[M]')
    months=np.arange(lower,upper,dtype='datetime64[M]').astype(str).tolist()
    need(len(months)==60 and months[0]=='2021-01' and months[-1]=='2025-12',
        'ABLATION_EXACT_TRAIN_CALENDAR')
    keys=('issue_ns','source_rows','net_price_up_logit','net_price_mean_bps')
    rank_prediction={key:prediction[key].view() for key in keys}
    for value in rank_prediction.values():
        value.flags.writeable=False
    rank=calendar_price_rank_arrays(prediction=rank_prediction,price_truth=ctx['price_truth'],
        rows=ctx['rows'],calendar_months=months,fit_cutoff_ns=task['fit_cutoff_ns'])
    local=[item['gates']['specialist_gate']['by_family'] for item in panel_gates]
    families=tuple(local[0])
    need(all(tuple(cell)==families for cell in local),'ABLATION_MATCHED_GATE_FAMILY_AXES')
    return {'same_five_B96_frozen_diagnosis_panels':panel_gates,
        'mean_local_post_attention_by_family':{key:float(np.mean([cell[key]['mean'] for cell in local]))
            for key in families},
        'calendar_rank':{key:rank[key] for key in ('rows','query_minutes','per_lead_within_month_summary',
            'per_lead_class_counts_DOWN_EXACT_ZERO_UP','allocated_score_buffer_bytes','limits')},
        'calendar_months':months,'calendar_rank_score_calls':1,
        'gate_observation_mode':'existing_FINAL_inference_forwards',
        'additional_model_forwards':0,'causal_feature_importance_claimed':False}


def _read_order_score_inputs(plan):
    pins = plan['order_control']['score_inputs']
    base = _old().base
    result = base.read(pins['june_result'])
    cert = base.read(pins['june_cert'])
    def load(key, headers, keys):
        ref = pins[key]
        need(base.ref(ref['path']) == ref, 'PRICE_ORDER_ARRAY_ARCHIVE_SHA')
        with np.load(ref['path'], allow_pickle=False) as archive:
            data = {name: archive[name] for name in keys}
        for name, array in data.items():
            header = headers[name]
            need(list(array.shape) == header['shape'] and array.dtype.str == header['dtype']
                 and base.digest(array) == header['sha256'], 'PRICE_ORDER_ARRAY_HEADER_HASH:' + name)
            array.flags.writeable = False
        return data
    return {
        'june_truth': load('june_truth', cert['array_headers'], (
            'issue_ns', 'source_rows', 'issue_close_price', 'net_change_bps', 'net_price_known')),
        'june_control': load('june_control', result['matched_ablation']['prediction']['array_headers'], (
            'issue_ns', 'source_rows', 'net_price_nonzero_logit', 'net_price_up_logit')),
        'train_control': base.read(pins['train_control'])['aux0_train'],
    }


def _execute_price_scientific(plan,binding,root,docs,counts):
    """One declared TRAIN pass; own WARM/COLD are evidence, never weights."""
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    need(execution.is_price_scientific(plan),'PRICE_EXACT_SCIENTIFIC_ONLY')
    old=_old();started=_price_phase_time();ctx=_price_training_context(plan,docs,counts)
    ordered = execution.is_calendar_order(plan)
    if ordered:
        from gx1.contracts import native_m5_price_fact_batch_order_v1 as order
        from gx1.audit import native_m5_price_fact_order_scores_v1 as scores
        order.require_calendar_batch_order(plan['order_control']['identity'], ctx['target']['issue_ns'])
        score_inputs = _read_order_score_inputs(plan)
        june_qualification = scores.validate_score_inputs(ctx, **score_inputs)
    phases={'context_seconds':_price_phase_time()-started};started=_price_phase_time()
    initial,initial_proof=_price_initial_constants(plan,docs,ctx,counts)
    ctx.update(initial_reference=initial,initial_reference_authentication=initial_proof)
    phases['initial_authentication_seconds']=_price_phase_time()-started;started=_price_phase_time()
    runtime=core.future_cuda_seed_and_runtime(plan)
    model=_build_price_model(plan,docs,ctx,torch.device('cuda:0'));old._count(counts,'model_constructions')
    names=[name for name,_ in model.trainable_named_parameters()]
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':model.research_objective,
        'factory_state':old._state(model),'outside':old._outside(model),'optimizer_parameter_names':names}
    need(factory==docs['initial_result']['factory'],'SCI_FRESH_PRICE_FACTORY_EQUALS_OWN_INITIAL')
    ctx['direction_loss_context']=old._direction_path_loss_context(model,ctx)
    optimizer=torch.optim.AdamW(model.trainable_parameters(),**plan['recipe']['optimizer'])
    old._count(counts,'optimizer_constructions');old._count(counts,'model_fits')
    model.train(True);outside=old._outside(model);trajectory=_price_training_trajectory(plan,names)
    phases['runtime_factory_optimizer_seconds']=_price_phase_time()-started
    schedule=trajectory['schedule'];maximum=schedule['logical_batches']
    need(ctx['rows']==354550 and maximum==3694 and schedule['passes']==1 and schedule['batch_rows']==96
        and schedule['tail_rows']==22 and schedule['qualification_batch_order']==[]
        and len(schedule['update_flags'])==maximum and all(schedule['update_flags']),
        'SCI_ONE_COMPLETE_TRAIN_PASS')
    visits = schedule.get('canonical_batch_order', range(maximum))
    steps=[];checkpoint_scores={'INITIAL':plan['inputs']['initial_result']};checkpoints={};started=_price_phase_time()
    for logical, canonical in enumerate(visits):
        take=np.arange(canonical*96,min((canonical+1)*96,ctx['rows']),dtype=np.int64)
        record=_price_training_step(model,optimizer,ctx,take,counts,logical=logical,canonical=canonical,
            expected_update=schedule['update_flags'][logical])
        record.update(issue_ns_sha256=old.base.digest(ctx['target']['issue_ns'][take]),
            source_rows_sha256=old.base.digest(ctx['target']['source_rows'][take]));steps.append(record)
        need(old._outside(model)==outside,'SCI_TRAINING_OUTSIDE_IMMUTABLE');cursor=logical+1
        if cursor%plan['recipe']['checkpoint_every_logical_batches']==0 or cursor==maximum:
            name=('FINAL'if cursor==maximum else'CURSOR')+str(cursor).zfill(6)
            checkpoints[name]=old.previous._checkpoint(model,optimizer,trajectory,binding,cursor,steps,checkpoint_scores,runtime,root,name,counts)
    phases['training_and_checkpoints_seconds']=_price_phase_time()-started
    need(list(checkpoints)==execution.old.training_checkpoint_names('scientific',plan['recipe']),
        'SCI_EXACT_PERIODIC_AND_FINAL_CHECKPOINTS')
    train.release_phase_allocator_cache(model,optimizer,label='TRAIN_to_final_readout')
    if ordered:
        started = _price_phase_time()
        before = old._state(model)
        evaluation = scores.score_order_candidate(model, ctx, counts, **score_inputs)
        need(old._state(model) == before and old._outside(model) == outside, 'ORDER_ZERO_UPDATE_FROZEN_SCORE_BOOKEND')
        scoped_readout = {'price_order_evaluation': evaluation, 'June_input_qualification': june_qualification,
                          'entire_TRAIN_replayed': False}
        phases['focused_frozen_scoring_seconds'] = _price_phase_time() - started
    else:
        scoped_readout = {'TRAIN_FINAL': _price_trained_readout(
            model,ctx,counts,root,docs['initial_result'],plan['inputs']['initial_result'])}
    return {'factory':factory,'trajectory':trajectory,'steps':steps,'checkpoints':checkpoints,
        'restored_full10_proof':None,'runtime':runtime,'old_weights_loaded':False,'training_performed':True,
        'initial_reference_authentication':initial_proof,'frozen_TRAIN_M':ctx['price_statistics']['global_TRAIN_M'],
        'direction_path_prior_fit_status':ctx['direction_statistics']['prior_fit_status'],
        'technical_mechanics_are_not_learning':False,'unsupported_prior_reference_is_not_learned':True,
        'native20_additional_training_observations':False,'price_target_known_mask_independent_of_FSM':True,
        **scoped_readout,'one_epoch_completed':True,
        'phase_timing':{'clock':'time.monotonic','CUDA_completion':'synchronized_GPU_phase_boundaries',**phases},
        'generalization_or_economic_edge_proven':False}


def _inspect_price_training(path,sha256,*,admitted):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    old=_old();plan=execution.read_plan(path,sha256);facts=execution.training_launch_facts(path,sha256)
    need(execution.is_price_scientific(plan)or execution.is_price_training(plan)and plan['role']in('warm','cold'),
        'PRICE_TRAINING_INSPECTION_EXACT_ROLE')
    binding={'path':str(path),'sha256':sha256};guard=_price_payload_guard(plan)
    need(Path.cwd().resolve()==old.base.REPO and old.base.git('branch','--show-current')=='work/gx1-current'
        and plan['source_commit']==old.base.git('rev-parse','HEAD'),'PRICE_TRAINING_CURRENT_BRANCH_HEAD')
    dirty=set(old.base.git('diff','--name-only').splitlines())|set(old.base.git('diff','--cached','--name-only').splitlines())
    need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'PRICE_TRAINING_FROZEN_SOURCE');_source(plan)
    docs={key:old.base.read(value)for key,value in plan['inputs'].items()if Path(value['path']).suffix=='.json'}
    old.previous._physical_backups(plan['existing_input_physical_backup'],[v for k,v in plan['inputs'].items()
        if k!='scope_authorization'and(not execution.is_price_scientific(plan)or k not in('source_bridge','mechanics_acceptance'))])
    policy=old.base.ref(old.base.POLICY)
    need(not torch.cuda.is_initialized()and guard['physical_payload_opens']=={},'PRICE_TRAINING_METADATA_NO_CUDA_PAYLOAD')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':plan,'policy':policy,'output_root':facts['output_root'],'preflight':not admitted,
        'live_runtime':live,'payload_guard':guard,'documents':docs}


def _run_price_training(path,sha256,*,preflight=False):
    from gx1.contracts import native_m5_price_fact_execution_v1 as execution
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    firewall=install_native_m5_direction_io_firewall();need(firewall['denied_attempts']==0,'PRICE_TRAINING_NAMED_FIREWALL')
    bound=_inspect_price_training(path,sha256,admitted=not preflight);plan=bound['plan_value'];old=_old();root=Path(bound['output_root'])
    proof=execution.require_training_execution(path,sha256,plan['role'],bound_metadata=bound)
    if preflight:return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL','plan':bound['plan'],'execution':proof}
    root.mkdir();claim=old.base.publish_json(root,'CLAIM.json',{'plan':bound['plan'],'policy':bound['policy'],'role':plan['role'],
        'pid':os.getpid(),'observed_utc':old.datetime.now(old.timezone.utc).isoformat(),'execution':proof})
    counts=dict.fromkeys(plan['limits'],0);guard=bound['payload_guard'];guard['enabled']=True
    def timeout(*_):raise TimeoutError('PRICE_TRAINING_DEADLINE_CONSUMED_NO_RELAUNCH')
    handler=signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);started=time.monotonic()
    try:
        report=(_execute_price_scientific(plan,bound['plan'],root,bound['documents'],counts)
            if execution.is_price_scientific(plan)else _execute_price_training(plan,bound['plan'],root,bound['documents'],counts))
        if execution.is_ablation_cold_recovery(plan):
            producer=bound['documents']['warm_plan']
            report['cold_recovery_provenance']={'producer_plan':plan['inputs']['warm_plan'],
                'producer_source_commit':producer['source_commit'],'producer_source_qualification':producer['source_qualification'],
                'consumer_plan':bound['plan'],'consumer_source_commit':plan['source_commit'],
                'consumer_source_qualification':plan['source_qualification'],
                'consumer_scope_authorization':plan['inputs']['scope_authorization']}
        need(counts==plan['limits'],'PRICE_EXACT_TRAINING_WORK_COUNTS')
        need(old.base.ref(old.base.POLICY)==bound['policy'],'PRICE_TRAINING_POLICY_BOOKEND');_source(plan)
        need(old.base.ref(path)==bound['plan']and old.base.ref(plan['source_qualification']['path'])==plan['source_qualification'],'PRICE_TRAINING_PLAN_Q_BOOKENDS')
        for key,value in plan['inputs'].items():need(old.base.ref(value['path'])==value,'PRICE_TRAINING_INPUT_BOOKEND:'+key)
        for key,value in plan.get('order_control',{}).get('score_inputs',{}).items():
            need(old.base.ref(value['path'])==value,'PRICE_ORDER_SCORE_INPUT_BOOKEND:'+key)
        need(guard['physical_payload_opens']==plan['physical_io']['per_path_open_counts']
            and guard['denied_attempts']==firewall['denied_attempts']==0,'PRICE_TRAINING_EXACT_PHYSICAL_IO')
        need({p.name for p in root.iterdir()}==set(plan['output_names'])-{'RESULT.json','TERMINAL.json'},'PRICE_TRAINING_EXACT_OUTPUT_INVENTORY')
        power_bookend = {}
        if execution.is_centered_up_scientific(plan):
            from gx1.contracts import gx1_capped_execution_v1 as guards

            power_bookend['power_proof_after'] = guards._native_ta_accuracy_bias_evaluation_power_proof(bound)
        result=old.base.publish_json(root,'RESULT.json',{'schema_version':execution.TRAINING_SCHEMA+'_result','complete':True,'role':plan['role'],
            'plan':bound['plan'],'claim':claim,**report,**power_bookend,'counts':counts,'elapsed_seconds':time.monotonic()-started,'execution':proof,
            'payload_guard':guard,'direction_io_firewall':firewall,'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,
            'plan_unchanged':True,'source_qualification_unchanged':True,'scope_authorization':plan['inputs']['scope_authorization'],
            'test_data_used':False,'SCORE_rows':0,'generalization_proven':False,'economic_edge_proven':False})
        terminal={'status':'COMPLETE','exit_code':0,'plan':bound['plan'],'claim':claim,'result':result,'source_unchanged':True,'test_data_used':False}
        old.base.publish_json(root,'TERMINAL.json',terminal);return terminal
    except BaseException as error:
        old.base.publish_json(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':bound['plan'],'claim':claim,
            'counts':counts,'error_type':type(error).__name__,'error':str(error),'source_unchanged':None,'test_data_used':False});raise
    finally:guard['enabled']=False;signal.alarm(0);signal.signal(signal.SIGALRM,handler)


def report_main():
    import argparse
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--report-plan-json',required=True);parser.add_argument('--report-plan-sha256',required=True)
    parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    print(json.dumps(run_report(args.report_plan_json,args.report_plan_sha256,preflight=args.preflight),allow_nan=False))


if __name__=='__main__':report_main()
