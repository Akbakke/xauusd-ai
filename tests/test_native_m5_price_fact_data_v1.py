"""Small bounded DATA mechanics; no genuine archives, model or optimizer work."""
import copy,hashlib,json,mmap,os,weakref,zipfile
from pathlib import Path
from types import MappingProxyType
import numpy as np
import pytest
from gx1.audit import native_m5_price_fact_data_v1 as owner
from gx1.audit import native_m5_first_hit_opportunity_study_v1 as worker
from gx1.audit import native_m5_full_direction_study_v1 as archive_owner
from gx1.contracts import native_m5_price_fact_targets_v1 as targets
from gx1.contracts import market_state_native_m5_targets_v1 as native
from gx1.models import native_m5_low_adverse_mean_v1 as old_model
from gx1.models import native_m5_price_fact_direction_v1 as new_model


def _ref(path):
    path=Path(path);return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()if path.is_file()else'a'*64}


def _guard():return {'enabled':True,'active_temporary_payloads':{},'temporary_payload_opens':{}}


def _limits(n):
    return {'raw_archive_decodes':1,'raw_arrays_decoded':59,'base_axis_archives_streamed':1,'base_axis_arrays_streamed':2,
        'price_fact_projection_calls':(n+4095)//4096,'target_statistics_fits':1,'prior_fits':1,'base_statistics_refits':0,
        'normalization_fits':0,'target_archive_writes':1,'target_archive_readbacks':1,'target_prepublication_validations':1,
        'target_arrays_readback':5,'NPZ_file_SHA_checks':4,'output_payload_SHA_checks':1,
        **dict.fromkeys(('model_constructions','NN_forwards','optimizer_constructions','optimizer_updates','backward_calls','model_fits','TEST_rows'),0)}


def _watch_scratch(monkeypatch,guard):
    original=os.open;created=[]
    def watched(path,flags,*args,**kwargs):
        p=Path(path)
        if p.suffix=='.gx1buf':
            assert str(p)in guard['active_temporary_payloads']and p.stem in targets.PRICE_FACT_ARRAY_DTYPES
            assert p.parent.name.startswith('gx1-price-fact-targets-')and p.parent.stat().st_uid==os.getuid()
            assert p.parent.stat().st_mode&0o777==0o700
            assert flags&(os.O_RDWR|os.O_CREAT|os.O_EXCL)==(os.O_RDWR|os.O_CREAT|os.O_EXCL)
            assert flags&getattr(os,'O_NOFOLLOW',0)==getattr(os,'O_NOFOLLOW',0)
            guard['temporary_payload_opens'][str(p)]=guard['temporary_payload_opens'].get(str(p),0)+1
            assert guard['temporary_payload_opens'][str(p)]==1;created.append(p)
        return original(path,flags,*args,**kwargs)
    monkeypatch.setattr(owner.os,'open',watched);return created


def _case(tmp_path,n=4):
    issue=(np.arange(n,dtype=np.int64)+1)*native.TICK_NS;rows=np.arange(n,dtype=np.int64)
    h=lambda a:{'shape':list(a.shape),'dtype':a.dtype.str,'sha256':hashlib.sha256(a.tobytes()).hexdigest()}
    headers={'issue_ns':h(issue),'source_rows':h(rows),**{'synthetic_old_'+str(k):{'shape':[n],'dtype':'|b1','sha256':'b'*64}for k in range(20)}}
    pop={'rows':n,'lower_ns':int(issue[0]),'fit_cutoff_ns':int((n+300)*native.TICK_NS),
        'issue_ns_sha256':headers['issue_ns']['sha256'],'source_rows_sha256':headers['source_rows']['sha256']}
    dt=targets._seal({'schema_version':'gx1_native_m5_direction_full_day_v1_task','model_function':'native_m5_direction_full_day',
        **pop,'array_headers':headers,'target_contract':targets._seal({'synthetic':'unchanged_old22'})})
    ds=targets._seal({'schema_version':'gx1_native_m5_direction_full_day_v1_FIT_statistics',
        **{k:v for k,v in pop.items()if k!='lower_ns'},'direction_path_task_contract_sha256':dt['contract_sha256'],
        'global_TRAIN_M':13*n,'prior_fit_status':{}})
    old=targets._seal({'schema_version':'gx1_native_m5_direction_full_day_v1','model_function':'native_m5_direction_full_day',
        'raw_scalar_outputs':6386,'old_weights_may_initialize':False,'training_admitted':False,
        'direction_path_task_contract':dt,'direction_path_fit_statistics':ds})
    rawpath=tmp_path/'RAW.npz';rawpath.write_bytes(b'synthetic raw binding only')
    axespath=tmp_path/'BASE22.npz';axespath.write_bytes(b'synthetic original22 binding only')
    roles=('scope_authorization','task_contract','target_certificate','fit_statistics','target_arrays','direction_path_target_arrays',
        'direction_path_target_certificate','direction_path_task_contract','direction_path_fit_statistics','base_full_day_data_result',
        'base_full_day_data_terminal','base_full_day_data_qualification','raw_plan','raw_result','raw_tape','native_manifest','normalization','input_binding','recipe_reference')
    inp={key:_ref(tmp_path/(key+'.json'))for key in roles};inp['raw_tape']=_ref(rawpath);inp['direction_path_target_arrays']=_ref(axespath)
    inp['target_arrays']=_ref(tmp_path/'OLD19_MUST_NEVER_BE_OPENED.npz')
    outputs={k:inp[k]for k in('direction_path_target_arrays','direction_path_target_certificate','direction_path_task_contract','direction_path_fit_statistics')}
    outputs['data_qualification']=inp['base_full_day_data_qualification'];support={'rows':n,'synthetic_not_genuine':True}
    plan={'role':'data','model_function':targets.PRICE_FACT_MODEL_FUNCTION,'inputs':inp,'architecture':{},'metadata':{'batch_support':support},'existing_input_physical_backup':{}}
    result={'schema_version':'gx1_native_m5_direction_full_day_v1_plan_result','role':'data','complete':True,'data_qualified':True,'model_ready':True,
        'plan':_ref(tmp_path/'ORIGINAL_BASE_PLAN.json'),'claim':_ref(tmp_path/'ORIGINAL_CLAIM.json'),'outputs':outputs,'model_contract':old,
        'training_performed':False,'old_weights_loaded':False,'test_data_used':False,'prior_fit_status':{},
        **dict.fromkeys(('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'),True),
        'counts':dict.fromkeys(('model_constructions','NN_forwards','optimizer_constructions','optimizer_updates','backward_calls','model_fits','base_statistics_refits','normalization_fits','TEST_rows'),0)}
    qualification={'model_contract':old,'direction_path_outputs':{k:v for k,v in outputs.items()if k!='data_qualification'},
        'direction_path_array_headers':headers,'global_TRAIN_M':ds['global_TRAIN_M'],'prior_fit_status':{},'batch_support':support,
        'base_statistics_refits':0,'input_normalization_refit':False,'future_target_metadata_as_forward_input':False,
        **dict.fromkeys(('data_qualified','model_ready','all_issue_axis_and_UNKNOWN_preserved','old50_and_all35_unchanged','fullstate_reused_without_rebuild'),True),
        'base_task_contract':inp['task_contract'],'base_target_certificate':inp['target_certificate'],'base_fit_statistics':inp['fit_statistics'],
        'input_normalization':inp['normalization'],'input_binding':inp['input_binding'],'source_manifest':inp['native_manifest']}
    docs={'base_full_day_data_result':result,'base_full_day_data_terminal':{'status':'COMPLETE','exit_code':0,'plan':result['plan'],
        'result':inp['base_full_day_data_result'],'claim':result['claim'],'source_unchanged':True,'test_data_used':False},
        'base_full_day_data_qualification':qualification,'direction_path_task_contract':dt,'direction_path_fit_statistics':ds,
        'direction_path_target_certificate':{'target_arrays':inp['direction_path_target_arrays'],'target_contract':dt['target_contract'],'array_headers':headers},
        'normalization':{},'input_binding':{},'task_contract':{},'target_certificate':{},'fit_statistics':{'prefit_batch_support':support}}
    return plan,docs,old,dt,ds,issue,rows


def _install(monkeypatch,tmp_path,n=4,*,flat=False,wrong_rows=False,omit=(),mutate=None):
    case=_case(tmp_path,n);plan,docs,old,dt,ds,issue,rows=case;seen={'published':{},'models':[],'tapes':[],'captured':None};guard=_guard();created=_watch_scratch(monkeypatch,guard)
    monkeypatch.setattr(old_model,'direction_path_contract',lambda **kwargs:copy.deepcopy(old))
    def axes(binding,headers,counts):
        assert binding==plan['inputs']['direction_path_target_arrays']and headers==dt['array_headers']
        owner._count(counts,'NPZ_file_SHA_checks');owner._count(counts,'base_axis_archives_streamed');owner._count(counts,'base_axis_arrays_streamed',2)
        return issue.copy(),rows.copy()
    monkeypatch.setattr(owner,'_stream_base_axes',axes)
    def load(_plan):
        clock=(np.arange(n+300,dtype=np.int64)+1)*native.TICK_NS;price=np.full(len(clock),100.)if flat else 100.+np.arange(len(clock))*.01
        source=np.arange(len(clock),dtype=np.int64)+(1 if wrong_rows else 0);keep=~np.isin(np.arange(len(clock)),omit)
        tape=native.NativeM5Targets(clock[keep],source[keep],np.column_stack((price,price+1.,price-1.,price))[keep],
            np.r_[False,np.diff(clock[keep])!=native.TICK_NS],MappingProxyType({}),MappingProxyType({'path':'/synthetic/source.json','sha256':'a'*64}),int((n+301)*native.TICK_NS))
        seen['tapes'].append(weakref.ref(tape));return tape
    original_prefix=worker._dynamic_train_prefix
    def prefix(tape,cutoff):
        out=original_prefix(tape,cutoff);seen['tapes'].append(weakref.ref(out));return out
    monkeypatch.setattr(worker.base,'load_tape',load);monkeypatch.setattr(worker,'_dynamic_train_prefix',prefix)
    def publish(root,name,arrays):
        assert all(ref()is None for ref in seen['tapes'])
        assert set(arrays)==set(targets.PRICE_FACT_ARRAY_DTYPES)
        assert all(isinstance(value.base,mmap.mmap)and not value.flags.writeable for value in arrays.values())
        seen['captured']={key:value.copy()for key,value in arrays.items()}
        path=Path(root)/name;path.write_bytes(b'synthetic publication binding only')
        if mutate is not None:Path(plan['inputs'][mutate]['path']).write_bytes(b'changed after decode')
        return {'arrays':_ref(path),'array_headers':targets.price_fact_array_headers(arrays,chunk_rows=4096)}
    monkeypatch.setattr(archive_owner,'_publish_direction_path_npz',publish)
    def publish_json(root,name,value):
        seen['published'][name]=copy.deepcopy(value);return _ref(Path(root)/name)
    monkeypatch.setattr(worker.base,'publish_json',publish_json)
    monkeypatch.setattr(worker.base,'read',lambda binding:copy.deepcopy(seen['published'][Path(binding['path']).name]))
    def contract(**kwargs):
        seen['models'].append(kwargs)
        return targets._seal({'model_function':targets.PRICE_FACT_MODEL_FUNCTION,'raw_scalar_outputs':7250,
            'base_full_day_model_contract':old,'price_fact_task_contract':kwargs['price_fact_task_contract'],
            'price_fact_fit_statistics':kwargs['price_fact_fit_statistics']})
    monkeypatch.setattr(new_model,'price_fact_contract',contract)
    def forbidden(*args,**kwargs):pytest.fail('DATA attempted model/FSM/ATR/old statistics work')
    monkeypatch.setattr(native,'build_dynamic_transition_tape',forbidden);monkeypatch.setattr(native,'wilder_atr',forbidden)
    monkeypatch.setattr(new_model,'build_price_fact_model',forbidden)
    from gx1.contracts import market_state_ta_integrated_objective_v1 as old_objective
    monkeypatch.setattr(old_objective,'direction_path_fit_statistics',forbidden)
    return case,guard,created,seen


@pytest.mark.parametrize('role',['data','initial'])
def test_metadata_is_role_agnostic_and_preserves_exact_original_refs(monkeypatch,tmp_path,role):
    plan,docs,old,dt,ds,*_=_case(tmp_path);plan['role']=role
    monkeypatch.setattr(old_model,'direction_path_contract',lambda **kwargs:copy.deepcopy(old))
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('metadata opened payload'))
    assert owner.price_fact_data_metadata(plan,docs)==(old,dt,ds)
    assert docs['base_full_day_data_result']['outputs']['direction_path_target_arrays']==plan['inputs']['direction_path_target_arrays']


@pytest.mark.parametrize('fault',['terminal','output_ref','old_model','norm_refit','base_ref','prior_status'])
def test_metadata_rejects_stale_parent_or_relabelled_provenance(monkeypatch,tmp_path,fault):
    plan,docs,old,*_=_case(tmp_path);monkeypatch.setattr(old_model,'direction_path_contract',lambda **kwargs:copy.deepcopy(old))
    if fault=='terminal':docs['base_full_day_data_terminal']['exit_code']=1
    elif fault=='output_ref':docs['base_full_day_data_result']['outputs']['direction_path_target_arrays']=_ref(tmp_path/'DIFFERENT.npz')
    elif fault=='old_model':docs['base_full_day_data_qualification']['model_contract']={}
    elif fault=='norm_refit':docs['base_full_day_data_qualification']['input_normalization_refit']=True
    elif fault=='base_ref':plan['inputs']['normalization']=_ref(tmp_path/'different_norm.json')
    else:docs['base_full_day_data_qualification']['prior_fit_status']={'changed':True}
    with pytest.raises((ValueError,KeyError)):owner.price_fact_data_metadata(plan,docs)


def test_DATA_owns_new5_only_and_preserves_old_provenance_without_heap_or_refits(monkeypatch,tmp_path):
    case,guard,created,seen=_install(monkeypatch,tmp_path,omit=(5,));plan,docs,old,dt,ds,issue,rows=case;counts=dict.fromkeys(_limits(len(issue)),0)
    result=owner.execute_price_fact_data(plan,docs,tmp_path,counts,buffer_guard=guard)
    assert counts==_limits(len(issue))and result['data_qualified']and result['model_ready']
    assert set(result['outputs'])==set(owner._OUTPUTS)and len(seen['published'])==4
    q=seen['published']['DATA_QUALIFICATION.json'];captured=seen['captured']
    np.testing.assert_array_equal(captured['issue_ns'],issue);np.testing.assert_array_equal(captured['source_rows'],rows)
    assert not captured['net_price_known'][-1,1]and np.isnan(captured['net_change_bps'][-1,1])
    assert captured['net_price_known'][-1,2]and captured['net_change_bps'][-1,2]>0
    assert q['direction_path_array_headers']==dt['array_headers']and q['prior_fit_status']==ds['prior_fit_status']
    assert q['base_full_day_data_plan']==docs['base_full_day_data_result']['plan']and q['base_full_day_outputs']==docs['base_full_day_data_result']['outputs']
    assert q['base_full_day_outputs']['direction_path_target_arrays']['path']!=result['outputs']['price_fact_target_arrays']['path']
    assert q['model_contract']['base_full_day_model_contract']==old and q['price_fact_array_headers']['net_change_bps']['shape']==[4,288]
    assert q['global_TRAIN_M']==ds['global_TRAIN_M']+2*int(captured['net_price_known'].sum())
    assert q['base_statistics_refits']==0 and not q['input_normalization_refit']and not q['future_target_metadata_as_forward_input']
    assert len(seen['models'])==1 and guard['temporary_payload_cleanup_complete']and not guard['active_temporary_payloads']
    assert len(created)==5 and all(not path.exists()for path in created)


def test_VALID_zero_price_facts_complete_NOT_READY_without_invented_model(monkeypatch,tmp_path):
    case,guard,created,seen=_install(monkeypatch,tmp_path,flat=True);plan,docs,*_=case;counts=dict.fromkeys(_limits(4),0)
    result=owner.execute_price_fact_data(plan,docs,tmp_path,counts,buffer_guard=guard)
    assert result['data_qualified']and not result['model_ready']and result['model_contract']is None and seen['models']==[]
    assert len(result['readiness_reasons'])==288 and all(v['status']=='ZERO_RMS'for v in result['readiness_reasons'])
    assert seen['captured']['net_price_known'].all()and np.all(seen['captured']['net_change_bps']==0.)
    assert set(result['outputs'])==set(owner._OUTPUTS)and counts==_limits(4)


@pytest.mark.parametrize('mutate',['raw_tape','direction_path_target_arrays'])
def test_final_used_payload_bookend_detects_change_after_publication(monkeypatch,tmp_path,mutate):
    case,guard,created,seen=_install(monkeypatch,tmp_path,mutate=mutate);plan,docs,*_=case;counts=dict.fromkeys(_limits(4),0)
    with pytest.raises(ValueError,match='OPENED_INPUT_PAYLOAD_BOOKEND'):owner.execute_price_fact_data(plan,docs,tmp_path,counts,buffer_guard=guard)
    assert 'DATA_QUALIFICATION.json'not in seen['published']and guard['temporary_payload_cleanup_complete']
    assert not guard['active_temporary_payloads']and all(not p.exists()for p in created)


def test_source_row_cohort_failure_cleans_scratch_before_any_publication(monkeypatch,tmp_path):
    case,guard,created,seen=_install(monkeypatch,tmp_path,wrong_rows=True);plan,docs,*_=case;counts=dict.fromkeys(_limits(4),0)
    with pytest.raises(ValueError,match='ORIGINAL_SOURCE_ROW_COHORT'):owner.execute_price_fact_data(plan,docs,tmp_path,counts,buffer_guard=guard)
    assert not seen['published']and seen['captured']is None and guard['temporary_payload_cleanup_complete']
    assert all(not path.exists()for path in created)


@pytest.mark.parametrize('fail_tail',[False,True])
def test_4096_plus_tail_projection_bound_and_failure_cleanup(monkeypatch,tmp_path,fail_tail):
    case,guard,created,seen=_install(monkeypatch,tmp_path,n=4097);plan,docs,*_=case;counts=dict.fromkeys(_limits(4097),0);sizes=[];real=targets.project_price_fact_targets
    def project(tape,issue,**kwargs):
        sizes.append(len(issue));assert len(issue)<=4096
        if fail_tail and len(sizes)==2:raise RuntimeError('synthetic tail failure')
        return real(tape,issue,**kwargs)
    monkeypatch.setattr(targets,'project_price_fact_targets',project)
    if fail_tail:
        with pytest.raises(RuntimeError,match='synthetic tail failure'):owner.execute_price_fact_data(plan,docs,tmp_path,counts,buffer_guard=guard)
        assert seen['captured']is None
    else:
        result=owner.execute_price_fact_data(plan,docs,tmp_path,counts,buffer_guard=guard);assert result['model_ready']and counts==_limits(4097)
    assert sizes==[4096,1]and guard['temporary_payload_cleanup_complete']and not guard['active_temporary_payloads']
    assert all(not p.exists()for p in created)


def _axis_archive(tmp_path):
    from tests.test_market_state_ta_integrated_objective_v1 import _direction_path_truth,_direction_path_metadata
    arrays=_direction_path_truth(n=3);task,*_=_direction_path_metadata(arrays)
    path=tmp_path/'real_small22.npz'
    with path.open('xb')as stream:np.savez_compressed(stream,**arrays)
    return path,arrays,task['array_headers']


def test_stream_all22_byte_validation_decodes_only_axes_one_bounded_physical_FD(monkeypatch,tmp_path):
    path,arrays,headers=_axis_archive(tmp_path);binding=_ref(path);calls=[];sizes=[];real_open=Path.open
    class Bounded:
        def __init__(self,stream):self.stream=stream
        def __enter__(self):return self
        def __exit__(self,*args):return self.stream.__exit__(*args)
        def __getattr__(self,key):return getattr(self.stream,key)
        def read(self,n=-1):sizes.append(n);assert 0<=n<=1024*1024;return self.stream.read(n)
    def opened(p,*args,**kwargs):
        stream=real_open(p,*args,**kwargs)
        if p==path:calls.append(p);return Bounded(stream)
        return stream
    monkeypatch.setattr(Path,'open',opened);monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('full NPZ decode forbidden'))
    counts=dict.fromkeys(_limits(3),0);issue,rows=owner._stream_base_axes(binding,headers,counts)
    np.testing.assert_array_equal(issue,arrays['issue_ns']);np.testing.assert_array_equal(rows,arrays['source_rows'])
    assert len(calls)==1 and sizes and max(sizes)<=1024*1024 and not issue.flags.writeable and not rows.flags.writeable
    assert counts['base_axis_arrays_streamed']==2 and counts['NPZ_file_SHA_checks']==1


@pytest.mark.parametrize('fault',['archive_sha','member_sha','duplicate_member','file_changed_during_stream'])
def test_stream_rejects_corruption_duplicate_or_changed_identity(monkeypatch,tmp_path,fault):
    path,arrays,headers=_axis_archive(tmp_path);binding=_ref(path);headers=copy.deepcopy(headers)
    if fault=='archive_sha':binding['sha256']='0'*64
    elif fault=='member_sha':headers['issue_ns']['sha256']='0'*64
    elif fault=='duplicate_member':
        with pytest.warns(UserWarning,match='Duplicate name'):
            with zipfile.ZipFile(path,'a')as archive:archive.writestr('issue_ns.npy',b'corrupt duplicate')
        binding=_ref(path)
    else:
        original=archive_owner._direction_path_npz_archive_check
        def change(stream,heads):
            original(stream,heads)
            with path.open('ab')as out:out.write(b'changed')
        monkeypatch.setattr(archive_owner,'_direction_path_npz_archive_check',change)
    with pytest.raises(ValueError):owner._stream_base_axes(binding,headers,dict.fromkeys(_limits(3),0))
