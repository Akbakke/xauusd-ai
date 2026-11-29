"""Pure-XAU dependency closure, native D1 causality and unchanged legacy profile."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gx1.contracts import market_state_native_m5_feature_inputs_v1 as f
from gx1.features import entry_specialist_feature_groups_v1 as o


def _raw(days=65, *, business=False):
    index=(pd.bdate_range('2021-01-01 22:00',periods=days,tz='UTC') if business else
           pd.date_range('2021-01-01 22:00',periods=days,freq='D',tz='UTC'))
    x=np.arange(days,dtype=np.float64)
    close=2000*np.exp(.0001*x*x+.01*np.sin(x*.3))
    raw=pd.DataFrame(index=index)
    for prefix,spread in(('',0.),('bid_',-.1),('ask_',.1)):
        for suffix,delta in(('open',0.),('high',1.),('low',-1.),('close',0.)):
            raw[prefix+suffix]=close+spread+delta
    raw['volume']=np.ones(days,dtype=np.int64)
    return raw.loc[:,list(f.RAW_COLUMNS)]


def _binding(raw):
    return f._seal({'schema_version':f.SOURCE_SCHEMA,
        'native_m5_manifest':{'path':'/tmp/native_XAU_fixture.json','sha256':'a'*64},
        'source_spec':{'cutoff_ns':int(raw.index[-1].value)+2*f.BAR_NS}})


def _parent(raw):
    p=o.compile_full_ta_entry_execution_profile();n=len(raw)
    ctx=np.arange(n*132,dtype=np.float32).reshape(n,132)/100
    signal=np.arange(n*318,dtype=np.float32).reshape(n,318)/100
    signal[:,list(p['temporal_alias_signal_indices'])]=ctx[:,list(p['temporal_alias_ctx_cont_indices'])]
    macro=f._seal({'test_fixture':'never_consumed'})
    return {'schema_version':f.SURFACES_SCHEMA,'source_binding':_binding(raw),
        'provider_contract':f.native_m5_feature_provider_contract(),
        'axes':f._seal({'macro_binding_sha256':macro['contract_sha256'],'rows':n}),
        'bar_start_ns':f._owned(raw.index.as_unit('ns').asi8,np.int64),
        'retained_source_rows':f._owned(np.arange(n),np.int64),
        'retained_issue_rows':f._owned(np.arange(n),np.int64),
        'signal':signal,'ctx_cont':ctx,'ctx_cat':np.zeros((n,1),np.int64),
        'observed':np.isfinite(signal),'macro_binding':macro,
        'field_lineage':{name:'cached_native_technical:'+name for name in p['physical_field_names']['signal']},
        'multi_tf_sources':{tf:object()for tf in f.TIMEFRAMES},'parameter_available_ns':1}


def test_profile_preserves_all_eight_families_five_TF_and_own_four():
    old=o.compile_full_ta_entry_execution_profile();p=o.compile_technical_only_entry_execution_profile()
    assert old['contract_sha256']=='b3adfd8777da6c071b104edffb2481e8c7b0bce10571dc35f253f8e25aa2b82e'
    assert p['physical_widths']=={'signal':261,'ctx_cont':75,'ctx_cat':1,'mtf':256}
    assert p['timeframes']==('M5','M15','H1','H4','D1') and len(p['local_specialists'])==8
    assert all(p['local_signal_indices_by_specialist'][family] and p['mtf_indices_by_specialist'][family]
               for family in p['local_specialists'])
    assert len(p['temporal_alias_signal_indices'])==75 and not p['macro_context_fields']
    assert list(p['temporal_alias_signal_indices'])==sorted(p['temporal_alias_signal_indices'])
    assert sorted(p['temporal_alias_ctx_cont_indices'])==list(range(75))
    assert all(p['physical_field_names']['signal'][si]=='ctx_cont.'+p['physical_field_names']['ctx_cont'][ci]
        for si,ci in zip(p['temporal_alias_signal_indices'],p['temporal_alias_ctx_cont_indices']))
    assert len(p['deferred_external_context_fields'])==57
    assert all(n in p['physical_field_names']['ctx_cont'] for n in o.NATIVE_XAU_D1_TECHNICAL_FIELDS)
    assert p['physical_field_names']['mtf']==old['physical_field_names']['mtf']
    assert not(set(p['deferred_external_context_fields'])&set(p['physical_field_names']['ctx_cont']))
    ref={k:p[k]for k in('name','contract_sha256')}
    assert o.require_compact_entry_execution_profile_reference(ref)==ref


@pytest.mark.parametrize('bad',[None,0,1,'true',{},[]])
def test_provider_scope_is_typed(bad):
    with pytest.raises(RuntimeError,match='TYPED_TECHNICAL_ONLY_SCOPE'):
        f.native_m5_feature_provider_contract(technical_only=bad)


def test_technical_contract_calls_no_external_macro_owner(monkeypatch):
    monkeypatch.setattr(f.macro,'d1_macro_context_contract',lambda:pytest.fail('external macro owner called'))
    c=f.native_m5_feature_provider_contract(technical_only=True)
    assert 'macro_contract'not in c and c['external_macro_inputs_consumed']is False
    assert c['d1_technical_contract']['external_source_dependencies']==[]


def test_native_D1_formulas_closed_time_and_unobserved_warmup():
    raw=_raw();i=25;close=np.log(raw.close.to_numpy())
    issue=pd.DatetimeIndex([raw.index[0]+pd.Timedelta(minutes=5),
        raw.index[i]+pd.Timedelta(days=1)-pd.Timedelta(minutes=5),
        raw.index[i]+pd.Timedelta(days=1),raw.index[i]+pd.Timedelta(days=1,minutes=5)])
    frame,b=f.build_native_xau_d1_technical_context(raw,issue,source_binding=_binding(raw))
    assert frame.iloc[0].isna().all()
    for row,k in((1,i-1),(2,i),(3,i)):
        expected=[close[k]-close[k-n]for n in(1,5,20)]
        expected.append(np.std(np.diff(close)[k-20:k],ddof=1))
        np.testing.assert_allclose(frame.iloc[row],expected,rtol=1e-12,atol=1e-14)
    assert b['external_macro_sources_read']is False and b['all4_observed_rows']==3
    assert b['stored_float32_values_sha256']==f._array_sha(frame.to_numpy(),'<f4')


def test_observed_daily_bars_skip_empty_weekends():
    raw=_raw(business=True);i=30;issue=pd.DatetimeIndex([raw.index[i]+pd.Timedelta(days=1)])
    frame,_=f.build_native_xau_d1_technical_context(raw,issue,source_binding=_binding(raw))
    close=np.log(raw.close.to_numpy())
    np.testing.assert_allclose(frame.iloc[0,:3],[close[i]-close[i-n]for n in(1,5,20)])


def test_future_native_prices_do_not_change_earlier_context():
    raw=_raw();issue=pd.DatetimeIndex([raw.index[25]+pd.Timedelta(days=1)])
    first,_=f.build_native_xau_d1_technical_context(raw,issue,source_binding=_binding(raw))
    changed=raw.copy();changed.loc[changed.index[26]:,list(f.RAW_COLUMNS[:-1])]*=4
    second,_=f.build_native_xau_d1_technical_context(changed,issue,source_binding=_binding(changed))
    np.testing.assert_array_equal(first.to_numpy(),second.to_numpy())


@pytest.mark.parametrize('replacement',[np.nan,1e30,-1e30])
def test_cached_external_macro_values_and_observation_bits_have_zero_influence(monkeypatch,replacement):
    raw=_raw();parent=_parent(raw)
    monkeypatch.setattr(f,'bind_native_m5_feature_source',lambda *a,**k:parent['source_binding'])
    first=f.project_native_m5_technical_only_surfaces(parent,native_m5=raw,source_binding=parent['source_binding'])
    p=o.compile_full_ta_entry_execution_profile();deferred=o.compile_technical_only_entry_execution_profile()['deferred_external_context_fields']
    changed=copy.deepcopy(parent);changed['multi_tf_sources']=parent['multi_tf_sources']
    for name in deferred:
        changed['signal'][:,list(p['physical_field_names']['signal']).index('ctx_cont.'+name)]=replacement
        changed['ctx_cont'][:,list(p['physical_field_names']['ctx_cont']).index(name)]=replacement
    changed['observed']=~np.isfinite(changed['signal'])
    changed['macro_binding']={'arbitrary_external_metadata':True}
    second=f.project_native_m5_technical_only_surfaces(changed,native_m5=raw,source_binding=parent['source_binding'])
    for key in('signal','ctx_cont','observed'):np.testing.assert_array_equal(first[key],second[key])
    assert first['axes']==second['axes'] and first['d1_technical_binding']==second['d1_technical_binding']
    assert first['multi_tf_sources']is parent['multi_tf_sources']
    assert 'macro_binding'not in first and 'macro_binding_sha256'not in first['axes']
    assert not first['signal'].flags.writeable and not first['ctx_cont'].flags.writeable


def test_projection_rejects_retained_technical_alias_drift(monkeypatch):
    raw=_raw();parent=_parent(raw)
    monkeypatch.setattr(f,'bind_native_m5_feature_source',lambda *a,**k:parent['source_binding'])
    p=o.compile_full_ta_entry_execution_profile()
    name=next(n for n in p['physical_field_names']['ctx_cont']if n not in f.macro.D1_MACRO_CONTEXT_FIELDS)
    parent['ctx_cont'][1,list(p['physical_field_names']['ctx_cont']).index(name)]+=1
    with pytest.raises(RuntimeError,match='RETAINED_ALIAS_VALUES'):
        f.project_native_m5_technical_only_surfaces(parent,native_m5=raw,source_binding=parent['source_binding'])


def test_build_technical_path_never_reads_external_components(tmp_path,monkeypatch):
    from tests.test_market_state_native_m5_feature_inputs_v1 import _fixture
    raw,source,registry,artifacts,_=_fixture(tmp_path,monkeypatch)
    for name in('load_d1_macro_context_source_spec','d1_macro_context_components','build_d1_macro_context','d1_macro_context_binding'):
        monkeypatch.setattr(f.macro,name,lambda *a,**k:pytest.fail('external macro IO path called'))
    surface=f.build_native_m5_feature_surfaces(raw,source_binding=source,v29_registry_constants=registry,
        volatility_squeeze_artifacts=artifacts,issue_start_ns=int(raw.index[0].value)+f.BAR_NS,
        issue_end_ns=source['source_spec']['cutoff_ns'],technical_only=True)
    provider=f.NativeM5FeatureProvider(surface)
    assert provider.profile['physical_widths']['signal']==261 and 'macro_binding'not in surface
    assert surface['d1_technical_binding']['external_macro_sources_read']is False


def test_real_full_profile_normalization_canonical_aliases_and_shared_owner():
    """Real seven-surface fitting/validation, own native-D1 values, no model."""
    import torch
    from tests.test_entry_v10_ctx_model_shapes import _valid_range_observation_input
    p=o.compile_technical_only_entry_execution_profile();fields=p['physical_field_names'];n=300
    raw=_raw(days=n+21);times=raw.index[21:]+pd.Timedelta(days=1)
    own,_=f.build_native_xau_d1_technical_context(raw,times,source_binding=_binding(raw))
    assert len(own)==n and np.isfinite(own.to_numpy()).all()
    def matrix(names, *, surface):
        names=list(names);axis=np.arange(n,dtype=np.float32)[:,None]
        columns=np.arange(len(names),dtype=np.float32)[None,:]
        values=(np.sin(axis*.17+columns*.13)*(.05+columns*.001)).astype(np.float32)
        domains=(f.norm.MTF_SEMANTIC_CATEGORICAL_DOMAINS if surface.startswith('mtf_')
                 else f.norm.SIGNAL_SEMANTIC_CATEGORICAL_DOMAINS)
        for name,domain in domains.items():
            if name in names:values[:,names.index(name)]=np.asarray(domain)[np.arange(n)%len(domain)]
        for name in f.norm.native_m5_binary_fields(surface,names):
            values[:,names.index(name)]=np.arange(n)%2
        for name in f.norm.signed_ternary_unit_fields(surface):
            if name in names:values[:,names.index(name)]=np.arange(n)%3-1
        return _valid_range_observation_input(torch.from_numpy(values),names).numpy()
    signal=matrix(fields['signal'],surface='signal');context=matrix(fields['ctx_cont'],surface='ctx_cont')
    for name in o.NATIVE_XAU_D1_TECHNICAL_FIELDS:
        context[:,list(fields['ctx_cont']).index(name)]=own[name].to_numpy(np.float32)
    signal[:,list(p['temporal_alias_signal_indices'])]=context[:,list(p['temporal_alias_ctx_cont_indices'])]
    aliases=[{'signal_index':int(si),'ctx_cont_index':int(ci),
        'signal_field':fields['signal'][si],'ctx_cont_field':fields['ctx_cont'][ci],
        'specialist':o.classify_entry_specialist_feature(fields['signal'][si])}
        for si,ci in zip(p['temporal_alias_signal_indices'],p['temporal_alias_ctx_cont_indices'])]
    surfaces={surface:f.norm.fit_native_m5_surface_normalization(
        signal if surface=='signal'else context if surface=='ctx_cont'else matrix(fields['mtf'],surface=surface),
        surface=surface,field_names=fields['mtf']if surface.startswith('mtf_')else fields[surface])
        for surface in f.norm.EXPECTED_SURFACES}
    surfaces['ctx_cont']=f.norm.share_temporal_alias_stats_from_signal(
        surfaces['ctx_cont'],surfaces['signal'],temporal_aliases=aliases,ctx_cont_values=context)
    categories=np.column_stack([np.asarray(f.norm.CTX_CAT_DOMAINS[name],dtype=np.int64)[
        np.arange(n)%len(f.norm.CTX_CAT_DOMAINS[name])]for name in fields['ctx_cat']])
    cat=f.norm.fit_ctx_cat_contract(categories,field_names=fields['ctx_cat'])
    issue=times.as_unit('ns').asi8;source_rows=np.arange(n,dtype=np.int64)
    population={'cutoff_ns':int(issue[-1])+f.BAR_NS,'first_issue_ns':int(issue[0]),
        'last_issue_ns':int(issue[-1]),'issue_rows':n,'local_rows':n,'context_rows':n,
        'selected_issue_ns_sha256':f._array_sha(issue,'<i8'),
        'selected_source_rows_sha256':f._array_sha(source_rows,'<i8'),
        'per_tf':{tf:{'rows':n,'source_rows_sha256':f._array_sha(source_rows,'<i8'),
            'available_ns_sha256':f._array_sha(issue,'<i8')}for tf in f.TIMEFRAMES}}
    profile_ref={k:p[k]for k in('name','contract_sha256')}
    fitted=f.norm.build_native_m5_input_normalization_contract(
        native_m5_manifest=_binding(raw)['native_m5_manifest'],
        feature_provider_contract_sha256=f.native_m5_feature_provider_contract(technical_only=True)['contract_sha256'],
        source_axes_sha256='2'*64,fit_population=population,surfaces=surfaces,
        ctx_cat=cat,temporal_aliases=aliases,execution_profile=profile_ref)
    assert f.norm.require_native_m5_input_normalization_contract(fitted)==fitted
    observed=[(a['signal_index'],a['ctx_cont_index'])for a in fitted['temporal_aliases']]
    assert observed==sorted(observed) and sorted(b for _,b in observed)==list(range(75))
    sn=f.norm.apply_surface_normalization(signal,fitted['surfaces']['signal'])
    cn=f.norm.apply_surface_normalization(context,fitted['surfaces']['ctx_cont'])
    for si,ci in observed:
        assert fields['signal'][si]=='ctx_cont.'+fields['ctx_cont'][ci]
        for key in('center','scale','binary_mask','categorical_mask','scale_source'):
            assert fitted['surfaces']['signal'][key][si]==fitted['surfaces']['ctx_cont'][key][ci]
        np.testing.assert_array_equal(sn[:,si].view(np.uint32),cn[:,ci].view(np.uint32))
