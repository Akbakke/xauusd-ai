"""Bounded price-fact DATA producer; existing6386 facts remain references.
No claim/launch/policy authority, model construction, FSM/ATR build or old refit.
"""
from __future__ import annotations
import contextlib,hashlib,math,mmap,os,stat,tempfile,zipfile
from pathlib import Path
import numpy as np
from gx1.contracts import native_m5_price_fact_targets_v1 as targets

_OUTPUTS={'price_fact_target_arrays':'PRICE_FACT_TARGETS.npz',
    'price_fact_target_certificate':'PRICE_FACT_TARGET_CERTIFICATE.json',
    'price_fact_task_contract':'PRICE_FACT_TASK_CONTRACT.json',
    'price_fact_fit_statistics':'PRICE_FACT_FIT_STATISTICS.json','data_qualification':'DATA_QUALIFICATION.json'}


def need(ok,reason):
    if not bool(ok):raise ValueError('PRICE_FACT_DATA_'+reason)


def _count(counts,key,amount=1):
    need(key in counts and type(counts[key])is int and type(amount)is int and amount>=0,'COUNT_ROLE:'+key)
    counts[key]+=amount


def _physical(path):
    p=Path(path);need(p.is_absolute()and p.resolve()==p and p.is_file()and not p.is_symlink()
        and stat.S_ISREG(p.stat().st_mode),'PHYSICAL_PAYLOAD');return p


def _identity(before,after,registered):
    keys=('st_dev','st_ino','st_mode','st_size','st_mtime_ns','st_ctime_ns')
    need(all(getattr(before,k)==getattr(after,k)==getattr(registered,k)for k in keys),'STREAM_FILE_IDENTITY')


def _stream_base_axes(binding,headers,counts):
    """One physical FD: whole SHA, all22 byte checks, then only2 decoded axes."""
    from gx1.audit import native_m5_full_direction_study_v1 as owner
    need(type(headers)is dict and len(headers)==22 and {'issue_ns','source_rows'}<=set(headers),'BASE22_HEADERS')
    path=_physical(binding['path']);axes={}
    with path.open('rb')as stream:
        before=os.fstat(stream.fileno());actual=owner._direction_path_npz_stream_sha(stream);_count(counts,'NPZ_file_SHA_checks')
        need(actual==binding['sha256'],'BASE22_ARCHIVE_SHA')
        owner._direction_path_npz_archive_check(stream,headers);stream.seek(0)
        with zipfile.ZipFile(owner._DirectionPathNPZBoundedReader(stream),'r')as archive:
            for key in('issue_ns','source_rows'):
                h=headers[key];need(h['dtype']=='<i8'and len(h['shape'])==1 and h['shape'][0]>0,'AXIS_HEADER')
                with archive.open(key+'.npy','r')as member:
                    reader=owner._DirectionPathNPZBoundedReader(member);version=np.lib.format.read_magic(reader)
                    need(version in((1,0),(2,0)),'AXIS_NPY_VERSION')
                    read_header=np.lib.format.read_array_header_1_0 if version==(1,0)else np.lib.format.read_array_header_2_0
                    shape,fortran,dtype=read_header(reader)
                    need(not fortran and list(shape)==h['shape']and dtype.str==h['dtype'],'AXIS_NPY_HEADER')
                    value=np.empty(shape,dtype=dtype);view=memoryview(value).cast('B');offset=0;digest=hashlib.sha256()
                    while offset<len(view):
                        block=reader.read(min(1024*1024,len(view)-offset));need(bool(block),'AXIS_TRUNCATED')
                        view[offset:offset+len(block)]=block;digest.update(block);offset+=len(block)
                    need(reader.read(1)==b''and digest.hexdigest()==h['sha256'],'AXIS_PAYLOAD_SHA')
                    value.flags.writeable=False;axes[key]=value
        _identity(before,os.fstat(stream.fileno()),path.lstat())
    _count(counts,'base_axis_archives_streamed');_count(counts,'base_axis_arrays_streamed',2)
    return axes['issue_ns'],axes['source_rows']


def price_fact_data_metadata(plan,docs):
    """Pure genuine-base/model metadata binding; opens no payload or metadata file."""
    from gx1.models import native_m5_low_adverse_mean_v1 as base_model
    r=docs['base_full_day_data_result'];terminal=docs['base_full_day_data_terminal'];q=docs['base_full_day_data_qualification']
    inp=plan['inputs'];dt=docs['direction_path_task_contract'];ds=docs['direction_path_fit_statistics'];dc=docs['direction_path_target_certificate']
    need(plan['role']in('data','initial')and plan['model_function']==targets.PRICE_FACT_MODEL_FUNCTION
        and r['schema_version']=='gx1_native_m5_direction_full_day_v1_plan_result'and r['role']=='data'
        and r['complete']is r['data_qualified']is r['model_ready']is True
        and terminal['status']=='COMPLETE'and type(terminal['exit_code'])is int and terminal['exit_code']==0
        and terminal['plan']==r['plan']and terminal['result']==inp['base_full_day_data_result']and terminal['claim']==r['claim']
        and r['training_performed']is r['old_weights_loaded']is r['test_data_used']is terminal['test_data_used']is False
        and all(r[k]is True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'))
        and terminal['source_unchanged']is True,'GENUINE_COMPLETE_FULL_DAY_DATA')
    for key in('model_constructions','NN_forwards','optimizer_constructions','optimizer_updates','backward_calls','model_fits','base_statistics_refits','normalization_fits','TEST_rows'):
        need(type(r['counts'][key])is int and r['counts'][key]==0,'BASE_ZERO_WORK:'+key)
    expected={k:inp[k]for k in('direction_path_target_arrays','direction_path_target_certificate','direction_path_task_contract','direction_path_fit_statistics')}
    expected['data_qualification']=inp['base_full_day_data_qualification']
    need(r['outputs']==expected and q['direction_path_outputs']=={k:v for k,v in expected.items()if k!='data_qualification'},'ORIGINAL_FULL_DAY_OUTPUT_REFS')
    old=base_model.direction_path_contract(input_normalization=docs['normalization'],input_binding=docs['input_binding'],
        architecture=plan['architecture'],task_contract=docs['task_contract'],target_certificate=docs['target_certificate'],
        fit_statistics=docs['fit_statistics'],direction_path_task_contract=dt,direction_path_fit_statistics=ds)
    targets._base_model(old)
    need(old==r['model_contract']==q['model_contract']and old['raw_scalar_outputs']==6386
        and old['direction_path_task_contract']==dt and old['direction_path_fit_statistics']==ds
        and dc['target_arrays']==inp['direction_path_target_arrays']and dc['target_contract']==dt['target_contract']
        and dc['array_headers']==dt['array_headers']==q['direction_path_array_headers']
        and len(dc['array_headers'])==22 and q['global_TRAIN_M']==ds['global_TRAIN_M']
        and q['prior_fit_status']==ds['prior_fit_status']==r['prior_fit_status'],'SAME_SEALED_FULL_DAY_MODEL_AND_FACTS')
    need(q['data_qualified']is q['model_ready']is q['all_issue_axis_and_UNKNOWN_preserved']is q['old50_and_all35_unchanged']is q['fullstate_reused_without_rebuild']is True
        and q['input_normalization_refit']is q['future_target_metadata_as_forward_input']is False
        and q['base_statistics_refits']==0 and plan['metadata']['batch_support']==q['batch_support']==docs['fit_statistics']['prefit_batch_support'],
        'ORIGINAL_POPULATION_AND_NORMALIZATION_UNCHANGED')
    original_refs={'base_task_contract':'task_contract','base_target_certificate':'target_certificate',
        'base_fit_statistics':'fit_statistics','input_normalization':'normalization','input_binding':'input_binding','source_manifest':'native_manifest'}
    need(all(q[key]==inp[role]for key,role in original_refs.items()),'EXACT_ORIGINAL_METADATA_REFS')
    return old,dt,ds


@contextlib.contextmanager
def _price_fact_disk_targets(tape,issue,source_rows,*,fold_upper_ns,guard,counts):
    """Same strict one-create mapped-buffer ABI as the qualified full-day owner."""
    need(type(guard)is dict and guard.get('enabled')is True and guard.get('active_temporary_payloads')=={}
        and guard.get('temporary_payload_opens')=={},'FRESH_STRICT_TEMP_GUARD')
    n=len(issue);store={};handles=[];folder=None;ready=False;guard['temporary_payload_cleanup_complete']=False
    try:
        with tempfile.TemporaryDirectory(prefix='gx1-price-fact-targets-',dir='/tmp')as directory:
            folder=Path(directory);need(folder.resolve()==folder and folder.stat().st_uid==os.getuid()
                and stat.S_IMODE(folder.stat().st_mode)==0o700,'PRIVATE_SCRATCH')
            try:
                for key,dtype in targets.PRICE_FACT_ARRAY_DTYPES.items():
                    shape=targets._shape(key,n);size=math.prod(shape)*np.dtype(dtype).itemsize;path=folder/(key+'.gx1buf')
                    guard['active_temporary_payloads'][str(path)]={'shape':list(shape),'dtype':dtype,'bytes':size}
                    flags=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0)
                    fd=os.open(path,flags,0o600)
                    try:os.ftruncate(fd,size);mapping=mmap.mmap(fd,size,access=mmap.ACCESS_WRITE)
                    except BaseException:
                        os.close(fd);guard['active_temporary_payloads'].pop(str(path),None);raise
                    handles.append((path,fd,mapping));store[key]=np.ndarray(shape,dtype=dtype,buffer=mapping)
                chunk_rows=targets.PRICE_FACT_MAX_CHUNK_ROWS
                for left in range(0,n,chunk_rows):
                    right=min(left+chunk_rows,n)
                    chunk=targets.project_price_fact_targets(tape,issue[left:right],fold_upper_ns=fold_upper_ns,max_rows=chunk_rows)
                    _count(counts,'price_fact_projection_calls')
                    need(np.array_equal(chunk['source_rows'],source_rows[left:right]),'ORIGINAL_SOURCE_ROW_COHORT')
                    for key in store:store[key][left:right]=chunk[key]
                    del chunk
                    for key,(_,fd,mapping)in zip(store,handles):
                        row_bytes=store[key].strides[0];start=left*row_bytes;end=right*row_bytes;aligned=start-start%mmap.PAGESIZE
                        mapping.flush(aligned,end-aligned);mapping.madvise(mmap.MADV_DONTNEED,aligned,end-aligned)
                for value in store.values():value.flags.writeable=False
                del value,tape,issue,source_rows
                ready=True;yield store
            finally:
                store.clear()
                for path,fd,mapping in reversed(handles):
                    mapping.close();os.close(fd);guard['active_temporary_payloads'].pop(str(path),None)
                guard['active_temporary_payloads'].clear()
                if ready:need(len(guard['temporary_payload_opens'])==len(targets.PRICE_FACT_ARRAY_DTYPES)
                    and all(v==1 for v in guard['temporary_payload_opens'].values()),'FIVE_EXACT_SCRATCH_CREATIONS')
    finally:guard['temporary_payload_cleanup_complete']=not guard['active_temporary_payloads']and(folder is None or not folder.exists())


def execute_price_fact_data(plan,docs,root,counts,*,buffer_guard):
    """Produce only new5 facts; caller owns CLAIM/RESULT/TERMINAL and admission.

    Owns both used-input NPZ postbookends. Caller must not rehash ANY inputNPZ:
    raw3 + base22axes2 + newNPZ3 are the exact eight physical archive opens.
    The old19 payload is never opened and remains an original-parent reference.
    """
    from gx1.audit import native_m5_first_hit_opportunity_study_v1 as worker
    from gx1.audit import native_m5_full_direction_study_v1 as owner
    from gx1.models import native_m5_price_fact_direction_v1 as model
    need(plan['role']=='data','DATA_HANDLER_ROLE')
    base=worker.base;root=Path(root);old,dt,ds=price_fact_data_metadata(plan,docs);inp=plan['inputs']
    issue,rows=_stream_base_axes(inp['direction_path_target_arrays'],docs['direction_path_target_certificate']['array_headers'],counts)
    need(len(issue)==dt['rows']and base.digest(issue)==dt['issue_ns_sha256']
        and base.digest(rows)==dt['source_rows_sha256'],'EXACT_ORIGINAL_ISSUE_AXES')
    tape=base.load_tape(plan);_count(counts,'raw_archive_decodes');_count(counts,'raw_arrays_decoded',59);_count(counts,'NPZ_file_SHA_checks')
    tape=worker._dynamic_train_prefix(tape,dt['fit_cutoff_ns'])
    with _price_fact_disk_targets(tape,issue,rows,fold_upper_ns=dt['fit_cutoff_ns'],guard=buffer_guard,counts=counts)as truth:
        del tape,issue,rows
        saved=owner._publish_direction_path_npz(root,_OUTPUTS['price_fact_target_arrays'],truth)
        for key in('target_archive_writes','target_archive_readbacks','target_prepublication_validations','output_payload_SHA_checks'):_count(counts,key)
        _count(counts,'target_arrays_readback',len(targets.PRICE_FACT_ARRAY_DTYPES))
        original={'data_result':inp['base_full_day_data_result'],'data_plan':docs['base_full_day_data_result']['plan'],
            'outputs':docs['base_full_day_data_result']['outputs'],'model_contract_sha256':old['contract_sha256'],
            'global_TRAIN_M':ds['global_TRAIN_M'],'all_old22_and_old35_preserved_by_reference':True,
            'existing_input_physical_backup':plan.get('existing_input_physical_backup',{})}
        certificate={'schema_version':targets.PRICE_FACT_SCHEMA+'_target_certificate','target_contract':targets.price_fact_target_contract(),
            'target_arrays':saved['arrays'],'array_headers':saved['array_headers'],
            **{k:dt[k]for k in('rows','lower_ns','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256')},
            'source_manifest':inp['native_manifest'],'raw_tape':inp['raw_tape'],
            'base_full_day_provenance':original,'FSM_ATR_builds':0,'base_statistics_refits':0,
            'known_price_mask_independent_of_FSM_ATR_segments':True,'interior_gap_does_not_erase_known_endpoint':True,
            'future_target_metadata_as_forward_input':False,'input_normalization_refit':False,'M1_used':False,'TEST_rows':0}
        outputs={'price_fact_target_arrays':saved['arrays'],
            'price_fact_target_certificate':base.publish_json(root,_OUTPUTS['price_fact_target_certificate'],certificate)}
        task=targets.price_fact_task_contract(base_full_day_model_contract=old,
            source_refs={'native_source':inp['native_manifest'],'base_full_day_DATA_result':inp['base_full_day_data_result'],
                'price_fact_target_arrays':outputs['price_fact_target_arrays'],'price_fact_target_certificate':outputs['price_fact_target_certificate']},
            array_headers=saved['array_headers'])
        statistics=targets.price_fact_fit_statistics(price_truth=truth,price_fact_task_contract=task,
            base_full_day_fit_statistics=ds,chunk_rows=targets.PRICE_FACT_MAX_CHUNK_ROWS)
        _count(counts,'target_statistics_fits');_count(counts,'prior_fits')
        outputs['price_fact_task_contract']=base.publish_json(root,_OUTPUTS['price_fact_task_contract'],task)
        outputs['price_fact_fit_statistics']=base.publish_json(root,_OUTPUTS['price_fact_fit_statistics'],statistics)
        spec=None
        if statistics['data_ready']:
            spec=model.price_fact_contract(input_normalization=docs['normalization'],input_binding=docs['input_binding'],
                architecture=plan['architecture'],task_contract=docs['task_contract'],target_certificate=docs['target_certificate'],
                fit_statistics=docs['fit_statistics'],direction_path_task_contract=dt,direction_path_fit_statistics=ds,
                price_fact_task_contract=task,price_fact_fit_statistics=statistics)
            need(spec['model_function']==targets.PRICE_FACT_MODEL_FUNCTION and spec['raw_scalar_outputs']==7250
                and spec['base_full_day_model_contract']==old and spec['price_fact_task_contract']==task
                and spec['price_fact_fit_statistics']==statistics,'FRESH_PURE_MODEL_METADATA')
        need(base.read(outputs['price_fact_task_contract'])==task and base.read(outputs['price_fact_fit_statistics'])==statistics,'NEW_METADATA_READBACK')
    need(buffer_guard['temporary_payload_cleanup_complete']is True,'SCRATCH_CLEANUP_COMPLETE')
    # These are the only input payload bookends; old19 remains unopened byref.
    for key in('direction_path_target_arrays','raw_tape'):
        measured=base.ref(_physical(inp[key]['path']));_count(counts,'NPZ_file_SHA_checks')
        need(measured==inp[key],'OPENED_INPUT_PAYLOAD_BOOKEND:'+key)
    readiness=[{'lead_minutes':h,'status':status,'known_count':n,'RMS_bps_float64':rms}
        for h,status,n,rms in zip(targets.PRICE_FACT_HORIZONS,statistics['per_lead_status'],statistics['known_counts'],statistics['RMS_bps_float64'])if status!=targets.PRICE_FACT_READY]
    qualified={'schema_version':targets.PRICE_FACT_SCHEMA+'_data_qualification','data_qualified':True,'model_ready':spec is not None,
        'model_contract':spec,'readiness_reasons':readiness,'rows':dt['rows'],'batch_support':plan['metadata']['batch_support'],
        'price_fact_array_headers':saved['array_headers'],'price_fact_outputs':outputs.copy(),
        'price_fact_prior_fit_status':statistics['prior_fit_status'],'price_fact_per_lead_status':statistics['per_lead_status'],
        'price_fact_known_counts':statistics['known_counts'],'global_TRAIN_M':statistics['global_TRAIN_M'],
        'base_full_day_global_TRAIN_M':ds['global_TRAIN_M'],'new_price_observations':statistics['new_price_observations'],
        'base_full_day_data_result':inp['base_full_day_data_result'],'base_full_day_data_plan':docs['base_full_day_data_result']['plan'],
        'base_full_day_outputs':docs['base_full_day_data_result']['outputs'],'base_full_day_provenance':original,
        'direction_path_array_headers':dt['array_headers'],'prior_fit_status':ds['prior_fit_status'],
        'source_manifest':inp['native_manifest'],'base_task_contract':inp['task_contract'],'base_target_certificate':inp['target_certificate'],
        'base_fit_statistics':inp['fit_statistics'],'input_normalization':inp['normalization'],'input_binding':inp['input_binding'],
        'input_normalization_refit':False,'future_target_metadata_as_forward_input':False,'all_issue_axis_and_UNKNOWN_preserved':True,
        'old50_and_all35_unchanged':True,'fullstate_reused_without_rebuild':True,'base22_reused_by_reference':True,
        'old19_target_arrays_unopened_by_reference':inp['target_arrays'],'base_statistics_refits':0,'FSM_ATR_builds':0,
        'target_statistics_fits':1,'prior_fits':1,'temporary_payload_cleanup_complete':True,'opened_input_payload_bookends':True,
        'technical_data_readiness_is_not_full_class_learning':True,'unsupported_prior_reference_is_not_learned':True,
        'M1_used':False,'TEST_rows':0}
    outputs['data_qualification']=base.publish_json(root,_OUTPUTS['data_qualification'],qualified)
    need(set(outputs)==set(_OUTPUTS)and base.read(outputs['data_qualification'])==qualified,'EXACT_NEW_FIVE_OUTPUT_ROLES')
    return {'outputs':outputs,'data_qualified':True,'model_ready':spec is not None,'model_contract':spec,
        'readiness_reasons':readiness,'base_statistics_refits':0,'training_performed':False,'old_weights_loaded':False,
        'raw_array_inventory':76,'raw_arrays_decoded':59,'base_axis_arrays_streamed':2,'base22_reused_by_reference':True,
        'old50_and_all35_unchanged':True,'fullstate_reused_without_rebuild':True,'all_issue_axis_and_UNKNOWN_preserved':True,
        'global_TRAIN_M':statistics['global_TRAIN_M'],'base_full_day_global_TRAIN_M':ds['global_TRAIN_M'],
        'new_price_observations':statistics['new_price_observations'],'prior_fit_status':ds['prior_fit_status'],
        'price_fact_prior_fit_status':statistics['prior_fit_status'],'temporary_payload_cleanup_complete':True,
        'opened_input_payload_bookends':True,'input_normalization_refit':False,'future_target_metadata_as_forward_input':False,
        'technical_data_readiness_is_not_full_class_learning':True,'unsupported_prior_reference_is_not_learned':True}
