"""Native M5-only technical/macro values, physical populations and causal batches.

No label, former Entry axis, M1 provider, checkpoint or old fitted statistic is
accepted here. Missing history remains NaN in the physical surfaces. Only rows
whose actual local and five-TF windows are observed can enter a model batch.
GC MBP inputs have their separate retained owner and are outside the full-TA
profile; this module never fabricates them for earlier history.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gx1.contracts import entry_model_native_input_normalization_v1 as norm
from gx1.contracts.entry_exit_production_architecture_v1 import PRODUCTION_MTF_PER_TF_WINDOW_BARS
from gx1.contracts.entry_model_native_signal_v1 import MODEL_NATIVE_SEQ_LEN
from gx1.contracts.entry_gc_mtf_history_v1 import TEST_BOUNDARY_NS
from gx1.features import htf_features as htf
from gx1.features import entry_specialist_feature_groups_v1 as owners
from gx1.features import entry_model_native_feature_layers_v1 as layers
from gx1.features import d1_macro_context_v1 as macro
from gx1.features.volatility_squeeze_state_v1 import (
    VOLATILITY_SQUEEZE_DIRECTION_CLOCKS as TIMEFRAMES,
    VOLATILITY_SQUEEZE_DIRECTION_CLOCK_CONTRACT as CLOCK_CONTRACT,
    require_volatility_squeeze_artifact_set, VolatilitySqueezeArtifactSet,
)

BAR_NS = 300_000_000_000
WINDOWS = dict(PRODUCTION_MTF_PER_TF_WINDOW_BARS)
RAW_COLUMNS = ('open','high','low','close','bid_open','bid_high','bid_low','bid_close',
               'ask_open','ask_high','ask_low','ask_close','volume')
BINDING_SCHEMA = 'gx1_native_m5_bar_direction_inputs_v1'
SOURCE_SCHEMA = 'gx1_native_m5_feature_source_v1'
SURFACES_SCHEMA = 'gx1_native_m5_full_ta_surfaces_v1'


def _need(ok, reason):
    if not bool(ok):
        raise RuntimeError('NATIVE_M5_FEATURE_' + reason)


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _array_sha(value, dtype):
    return hashlib.sha256(np.ascontiguousarray(value, dtype=dtype).tobytes()).hexdigest()


def _seal(value):
    return {**value, 'contract_sha256': _sha(value)}


def _sealed(value, reason):
    _need(isinstance(value, Mapping) and value.get('contract_sha256') == _sha(
        {k:v for k,v in value.items() if k != 'contract_sha256'}), reason)


def _ref(value):
    _need(isinstance(value, Mapping) and set(value) == {'path','sha256'}, 'REF')
    p, digest = value['path'], value['sha256']
    _need(isinstance(p,str) and Path(p).is_absolute() and '..' not in Path(p).parts
          and str(Path(p)) == p and isinstance(digest,str) and len(digest) == 64
          and all(c in '0123456789abcdef' for c in digest), 'REF')
    return dict(value)


def _owned(value, dtype):
    array = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def native_m5_feature_provider_contract(*, technical_only=False):
    _need(type(technical_only) is bool, 'TYPED_TECHNICAL_ONLY_SCOPE')
    profile = (owners.compile_technical_only_entry_execution_profile() if technical_only
               else owners.compile_full_ta_entry_execution_profile())
    value = {
        'schema_version':'gx1_native_m5_feature_provider_v2',
        'source_clock_contract':CLOCK_CONTRACT, 'source_bar_seconds':300,
        'execution_profile':{'name':profile['name'],'contract_sha256':profile['contract_sha256']},
        'input_semantic_domains':norm.native_m5_input_domain_contract(),
        'timeframes':list(TIMEFRAMES), 'field_names':{k:list(v) for k,v in profile['physical_field_names'].items()},
        'local_sequence_rows':MODEL_NATIVE_SEQ_LEN, 'window_rows':dict(WINDOWS),
        'mtf_matrix_contract':htf.HTF_V4_MATRIX_CONTRACT,
        'local_price_formula_contract':layers.price_derived_contract_metadata(),
        'local_value_owners':{'same_M5_exact_aliases':[list(p) for p in layers.model_native_m5_local_per_bar_exact_aliases()],
            'local_trendline':'gx1.features.trendline_registry_v1.compute_trendline_registry_features_v1',
            'closed_context':'gx1.features.htf_features', 'session':'gx1.features.basic_v1.add_session_features',
            'calendar':'gx1.scripts.materialize_canonical_v3_augment.add_cyclic_time_features'},
        **({} if technical_only else {'macro_contract':macro.d1_macro_context_contract()}),
        'missing_values':'physical_NaN_and_explicit_observed_arrays_never_imputed',
        'materialization':'full_causal_owner_prefix_then_declared_issue_window_and_consumed_window_unions_v1',
        'input_selection':'calibration_known_at_issue_and_observed_local_and_five_TF_windows_only_no_target_metadata',
        'gc_scope':'separate_retained_GC_owner_not_in_full_TA_profile',
    }
    if technical_only:
        value.update(schema_version='gx1_native_m5_technical_only_feature_provider_v1',
            d1_technical_contract=native_xau_d1_technical_contract(),
            input_scope='native_XAU_technical_only_external_macro_deferred',
            external_macro_inputs_consumed=False)
    return _seal(value)


def _technical_only_profile(execution_profile):
    _need(isinstance(execution_profile, Mapping), 'EXECUTION_PROFILE')
    return execution_profile.get('name') == owners.TECHNICAL_ONLY_ENTRY_EXECUTION_PROFILE_NAME


def require_native_m5_input_binding(value):
    _sealed(value,'INPUT_BINDING_HASH')
    _need(set(value) == {'schema_version','source_bar_seconds','timeframes','source_clock_contract',
        'feature_provider_contract_sha256','source_axes_sha256','input_normalization_sha256',
        'execution_profile','warmstart_used','contract_sha256'}, 'INPUT_BINDING_KEYS')
    contract = native_m5_feature_provider_contract(
        technical_only=_technical_only_profile(value['execution_profile']))
    _need(value['schema_version'] == BINDING_SCHEMA and value['source_bar_seconds'] == 300
          and value['timeframes'] == list(TIMEFRAMES) and value['source_clock_contract'] == CLOCK_CONTRACT
          and value['execution_profile'] == contract['execution_profile']
          and value['feature_provider_contract_sha256'] == contract['contract_sha256']
          and value['warmstart_used'] is False, 'INPUT_BINDING_IDENTITY')
    for key in ('source_axes_sha256','input_normalization_sha256'):
        digest=value[key]
        _need(isinstance(digest,str) and len(digest)==64 and all(c in '0123456789abcdef' for c in digest),'INPUT_BINDING_DIGEST')
    return json.loads(json.dumps(value))


def _raw_frame(frame):
    _need(isinstance(frame,pd.DataFrame) and isinstance(frame.index,pd.DatetimeIndex)
          and frame.index.tz is not None and str(frame.index.tz)=='UTC'
          and tuple(frame.columns)==RAW_COLUMNS and len(frame)>0, 'RAW_FRAME')
    starts=frame.index.as_unit('ns').asi8
    _need(np.all(starts>=0) and np.all(starts % BAR_NS==0) and np.all(np.diff(starts)>0),'RAW_CLOCK')
    values=frame.loc[:,list(RAW_COLUMNS)].to_numpy(np.float64)
    _need(np.isfinite(values).all() and np.all(values[:,:12]>0)
          and np.all(values[:,-1]>=0) and np.all(values[:,-1]==np.floor(values[:,-1])),'RAW_VALUES')
    for prefix in ('','bid_','ask_'):
        op,hi,lo,cl=(frame[prefix+n].to_numpy(np.float64) for n in ('open','high','low','close'))
        _need(np.all(hi>=np.maximum(op,cl)) and np.all(lo<=np.minimum(op,cl)),'RAW_OHLC')
    return starts,values


def bind_native_m5_feature_source(native_m5, *, native_m5_manifest, source_spec):
    """Bind caller-decoded native rows to one original manifest/part inventory.

    The caller's capped producer verifies the declared raw-part hashes before
    decoding. This owner verifies the original native manifest, the exact part
    bindings, raw clock/cutoff and every supplied price/quote/volume byte.
    """
    manifest_ref=_ref(native_m5_manifest)
    _need(isinstance(source_spec,Mapping) and set(source_spec)=={'manifest','parts','cutoff_ns'}
          and source_spec['manifest']==manifest_ref and type(source_spec['cutoff_ns']) is int
          and 0<source_spec['cutoff_ns']<=TEST_BOUNDARY_NS,'SOURCE_SPEC')
    path=Path(manifest_ref['path'])
    _need(path.name=='MANIFEST.json' and not path.is_symlink() and path.is_file()
          and path.resolve(strict=True)==path,'NATIVE_MANIFEST_PATH')
    raw=path.read_bytes()
    _need(hashlib.sha256(raw).hexdigest()==manifest_ref['sha256'],'NATIVE_MANIFEST_HASH')
    manifest=json.loads(raw)
    required={'schema_version':'xau_canonical_native_source_v3','instrument':'XAU_USD','timeframe':'M5',
        'source_granularity':'M5','source_kind':'oanda_native_mba_candles','prices':'MBA',
        'bar_duration_seconds':300,'decision_available_offset_seconds':300,'timestamp_semantics':'bar_start_utc',
        'completion_field':'complete','completion_value':True}
    _need(all(manifest.get(k)==v for k,v in required.items()),'NATIVE_MANIFEST_IDENTITY')
    parts=source_spec['parts'];_need(isinstance(parts,list) and parts,'SOURCE_PARTS')
    names=[]
    for part in parts:
        _need(isinstance(part,Mapping) and set(part)=={'path','sha256','row_groups'},'SOURCE_PART')
        p=Path(str(part['path']));groups=part['row_groups']
        _need(p==path.parent/p.parent.name/'part-000.parquet'
              and part['sha256']==manifest['year_sha256'].get(p.parent.name)
              and isinstance(groups,list) and groups and all(type(i) is int and i>=0 for i in groups)
              and groups==sorted(set(groups)),'SOURCE_PART_IDENTITY')
        names.append(str(p))
    _need(names==sorted(set(names)),'SOURCE_PART_ORDER')
    starts,values=_raw_frame(native_m5)
    _need(np.all(starts<source_spec['cutoff_ns']-BAR_NS),'SOURCE_EXCLUSIVE_CLOSE_CUTOFF')
    return _seal({'schema_version':SOURCE_SCHEMA,'native_m5_manifest':manifest_ref,
        'source_clock_contract':CLOCK_CONTRACT,'source_spec':json.loads(json.dumps(source_spec)),
        'rows':len(starts),'bar_start_ns_sha256':_array_sha(starts,'<i8'),
        'raw_columns':list(RAW_COLUMNS),'raw_values_sha256':_array_sha(values,'<f8')})


def _native_m5_alias_vector(m5,per_bar):
    return m5.attrs['feats_np'][:,m5.columns.get_loc(per_bar)].astype(np.float32,copy=False)



def native_xau_d1_technical_contract():
    return _seal({
        'schema_version':'gx1_native_xau_d1_technical_context_v1',
        'fields':list(owners.NATIVE_XAU_D1_TECHNICAL_FIELDS),
        'instrument':'XAU_USD','source':'same_bound_native_M5_OHLC',
        'daily_owner':'gx1.features.htf_features._resample_ohlc_for_model_native_scalars',
        'daily_clock':dict(htf.MULTI_TF_RESAMPLE_ORIGIN_CONTRACT),
        'log_return':'natural_log_close_minus_nth_previous_observed_D1_log_close',
        'return_observed_bars':[1,5,20],
        'rv':'sample_std_of20_one_bar_log_returns_ddof1_not_annualized',
        'availability':'last_observed_D1_label_plus1day_le_M5_issue_inclusive',
        'join':'backward_asof_only_no_future_or_gap_price_fabrication',
        'specialist_owner':'session_regime_encoder',
        'external_source_dependencies':[],
    })


def build_native_xau_d1_technical_context(native_m5, decision_times, *, source_binding):
    """Four genuine own-price fields; no research/macro materializer is called."""
    _sealed(source_binding,'D1_TECHNICAL_SOURCE_BINDING')
    times=pd.DatetimeIndex(decision_times)
    _need(times.tz is not None and str(times.tz)=='UTC'and len(times)>0 and
          times.is_monotonic_increasing and not times.has_duplicates,
          'D1_TECHNICAL_ISSUE_CLOCK')
    _need(isinstance(native_m5,pd.DataFrame)and isinstance(native_m5.index,pd.DatetimeIndex)
          and native_m5.index.tz is not None and str(native_m5.index.tz)=='UTC'
          and native_m5.index.is_monotonic_increasing and not native_m5.index.has_duplicates,
          'D1_TECHNICAL_NATIVE_CLOCK')
    bars=htf._resample_ohlc_for_model_native_scalars(native_m5,'D1')
    close=bars['close']
    _need(len(close)>0 and np.isfinite(close.to_numpy(np.float64)).all()
          and np.all(close.to_numpy(np.float64)>0),'D1_TECHNICAL_NATIVE_CLOSE')
    log_close=np.log(close)
    daily=pd.DataFrame(index=bars.index)
    for days in(1,5,20):
        daily['XAU_USD_logret_%dD'%days]=log_close-log_close.shift(days)
    daily['XAU_USD_rv_20D']=log_close.diff().rolling(20).std(ddof=1)
    available=bars.index.as_unit('ns').asi8+int(htf.MULTI_TF_SHIFT['D1'].value)
    issue=times.as_unit('ns').asi8
    at=np.searchsorted(available,issue,side='right')-1
    values=np.full((len(issue),4),np.nan,dtype=np.float64)
    present=at>=0
    values[present]=daily.to_numpy(np.float64)[at[present]]
    _need(np.all(available[at[present]]<=issue[present])and not np.isinf(values).any(),
          'D1_TECHNICAL_CAUSAL_JOIN')
    frame=pd.DataFrame(values,index=times,columns=owners.NATIVE_XAU_D1_TECHNICAL_FIELDS)
    binding={'schema_version':'gx1_native_xau_d1_technical_binding_v1',
        'contract':native_xau_d1_technical_contract(),
        'native_m5_manifest':source_binding['native_m5_manifest'],
        'source_binding_sha256':source_binding['contract_sha256'],
        'rows':len(issue),'decision_clock_sha256':_array_sha(issue,'<i8'),
        'd1_bar_labels_sha256':_array_sha(bars.index.as_unit('ns').asi8,'<i8'),
        'd1_close_values_sha256':_array_sha(close.to_numpy(np.float64),'<f8'),
        'values_sha256':_array_sha(values,'<f8'),
        'stored_float32_values_sha256':_array_sha(values,'<f4'),
        'all4_observed_rows':int(np.isfinite(values).all(axis=1).sum()),
        'external_macro_sources_read':False}
    return frame,{**binding,'binding_sha256':_sha(binding)}

def build_native_m5_feature_surfaces(native_m5, *, source_binding, v29_registry_constants,
                                      volatility_squeeze_artifacts,issue_start_ns,issue_end_ns,
                                      technical_only=False):
    """Compute all full-TA fields from native M5 and declared as-of macro sources."""
    _sealed(source_binding,'SOURCE_BINDING_HASH')
    _need(source_binding.get('schema_version')==SOURCE_SCHEMA
          and source_binding.get('source_clock_contract')==CLOCK_CONTRACT,'SOURCE_BINDING_IDENTITY')
    rebound=bind_native_m5_feature_source(native_m5,native_m5_manifest=source_binding['native_m5_manifest'],
                                         source_spec=source_binding['source_spec'])
    _need(rebound==source_binding,'RAW_SOURCE_REBIND')
    _need(isinstance(volatility_squeeze_artifacts,VolatilitySqueezeArtifactSet)
          and volatility_squeeze_artifacts.clocks==TIMEFRAMES,'NATIVE_FIVE_SQUEEZE_REQUIRED')
    registry=htf.require_native_m5_registry_constants(v29_registry_constants)
    squeeze=require_volatility_squeeze_artifact_set(volatility_squeeze_artifacts)
    registry_source=registry['provenance']['entry_m5_trendline_band']['source_provenance']
    squeeze_params=squeeze.params_by_clock['M5']
    squeeze_source=squeeze_params['source_provenance']
    expected_native=source_binding['native_m5_manifest']
    for provenance in (registry_source,squeeze_source):
        _need({'path':provenance['native_m5_manifest_artifact'],
               'sha256':provenance['native_m5_manifest_sha256']}==expected_native,'CALIBRATION_NATIVE_SOURCE_JOIN')
    _need(all(registry[k]==squeeze_params[k] for k in
        ('declared_train_window_start','declared_train_window_end')),'CALIBRATION_WINDOW_JOIN')
    parameter_available_ns=int(pd.Timestamp(registry['declared_train_window_end']).value)
    _need(parameter_available_ns<source_binding['source_spec']['cutoff_ns'],'CALIBRATION_SOURCE_CUTOFF')
    source=native_m5.copy(deep=False);source.index=source.index.as_unit('ns')
    starts=source.index.asi8
    issues=starts+BAR_NS
    _need(type(issue_start_ns) is int and type(issue_end_ns) is int
          and 0<=issue_start_ns<issue_end_ns<=source_binding['source_spec']['cutoff_ns']
          and issue_start_ns%BAR_NS==issue_end_ns%BAR_NS==0,'CONSUMPTION_SCOPE')
    issue_rows=np.flatnonzero((issues>=issue_start_ns)&(issues<issue_end_ns))
    _need(len(issue_rows)>0,'CONSUMPTION_EMPTY')
    local_rows=np.arange(max(0,int(issue_rows[0])-MODEL_NATIVE_SEQ_LEN+1),
                         int(issue_rows[-1])+1,dtype=np.int64)
    retained_scope={'issue_ns':issues[issue_rows],
        'local_bar_start_ns':starts[local_rows],'window_rows':dict(WINDOWS)}
    multi_tf=htf.build_multi_tf_per_bar_features_v4(source,v29_registry_constants=registry,
        volatility_squeeze_artifacts=squeeze,retained_model_scope=retained_scope)
    # One exact same-clock alias owner; no copying between resolutions.
    m5=multi_tf['M5'];_need(m5.index.equals(source.index[local_rows]),'LOCAL_M5_AXIS')
    values={};lineage={}
    for local,per_bar in layers.model_native_m5_local_per_bar_exact_aliases():
        values[local]=_native_m5_alias_vector(m5,per_bar)
        lineage[local]='same_native_M5_owner:'+per_bar
    from gx1.features.trendline_registry_v1 import compute_trendline_registry_features_v1
    trend_source=source.loc[:,['high','low','close']].copy()
    trend_source['atr']=htf._atr(trend_source['high'],trend_source['low'],trend_source['close'],14)
    trend,_state=compute_trendline_registry_features_v1(trend_source,timeframe='M5',
        seq_len=int(registry['entry_m5']['seq_len']),band_atr=float(registry['entry_m5']['trendline_band_atr']))
    _need(len(trend.columns)==len(layers.TRENDLINE_REGISTRY_M5_LAYER_FEATURE_NAMES),'LOCAL_TRENDLINE_FIELDS')
    for local,name in zip(layers.TRENDLINE_REGISTRY_M5_LAYER_FEATURE_NAMES,trend.columns):
        values[local]=trend[name].to_numpy(copy=False)[local_rows].astype(np.float32,copy=False)
        lineage[local]='local_native_M5_trendline:'+name
    del trend,trend_source
    context=source.iloc[local_rows].copy(deep=False)
    htf.attach_model_native_mtf_scalars_v4(context,multi_tf=multi_tf,decision_bar_duration=pd.Timedelta(minutes=5))
    regime=htf.project_multi_tf_v4_scalars(multi_tf,context.index.asi8,
        (('trend_state_age_bars','trend_state_age_bars'),('ema_stack_aligned','ema_stack_aligned_v2')),
        tuple(tf.lower() for tf in TIMEFRAMES),decision_bar_duration=pd.Timedelta(minutes=5))
    for name,vector in regime.items():context[name]=vector
    from gx1.features.basic_v1 import add_session_features
    from gx1.scripts.materialize_canonical_v3_augment import add_cyclic_time_features
    context=add_cyclic_time_features(add_session_features(context,decision_delay_seconds=300))
    _need(type(technical_only) is bool, 'TYPED_TECHNICAL_ONLY_SCOPE')
    if technical_only:
        own_frame, d1_binding = build_native_xau_d1_technical_context(
            source, context.index+pd.Timedelta(minutes=5), source_binding=source_binding)
        for name in owners.NATIVE_XAU_D1_TECHNICAL_FIELDS:
            context[name]=own_frame[name].to_numpy(np.float64)
        profile=owners.compile_technical_only_entry_execution_profile()
    else:
        macro_spec=macro.load_d1_macro_context_source_spec(Path(__file__).resolve().parents[2])
        macro_components=macro.d1_macro_context_components(macro_spec)
        macro_frame=macro.build_d1_macro_context(context.index+pd.Timedelta(minutes=5),macro_components)
        for name in macro.D1_MACRO_CONTEXT_FIELDS:context[name]=macro_frame[name].to_numpy(np.float64)
        profile=owners.compile_full_ta_entry_execution_profile()
    fields=profile['physical_field_names']
    for name in fields['signal']:
        if name not in values:
            _need(name.startswith('ctx_cont.') and name[9:] in context,'UNOWNED_FIELD:'+name)
            values[name]=context[name[9:]].to_numpy(np.float32)
            lineage[name]=('closed_native_XAU_D1:'+name[9:] if technical_only and name[9:] in owners.NATIVE_XAU_D1_TECHNICAL_FIELDS
                           else 'asof_macro:'+name[9:] if name[9:] in macro.D1_MACRO_CONTEXT_FIELDS
                           else 'closed_context_or_session:'+name[9:])
    signal=np.column_stack([values[n] for n in fields['signal']])
    _need(signal.dtype==np.float32,'LOCAL_STORAGE_DTYPE')
    ctx=np.empty((len(signal),len(fields['ctx_cont'])),dtype=np.float32)
    signal_aliases=list(profile['temporal_alias_signal_indices'])
    context_aliases=list(profile['temporal_alias_ctx_cont_indices'])
    ctx[:,context_aliases]=signal[:,signal_aliases]
    _need(all(fields['signal'][si]=='ctx_cont.'+fields['ctx_cont'][ci]
              for si,ci in zip(signal_aliases,context_aliases)),'CONTEXT_ALIAS_ORDER')
    cat=context.loc[:,list(fields['ctx_cat'])].to_numpy(np.int64)
    _need(not np.isinf(signal).any(),'INFINITE_FEATURE')
    context_binding = ({'d1_technical_binding':d1_binding} if technical_only else
                       {'macro_binding':macro.d1_macro_context_binding(macro_spec,macro_frame)})
    context_hash = ({'d1_technical_binding_sha256':d1_binding['binding_sha256']} if technical_only else
                    {'macro_binding_sha256':context_binding['macro_binding']['binding_sha256']})
    squeeze_binding=squeeze.binding()
    tf_retention={}
    for tf,frame in multi_tf.items():
        original=frame.attrs.get('owner_row_indices')
        if original is None:original=np.arange(len(frame),dtype=np.int64)
        original=_owned(original,np.int64)
        frame.attrs['owner_row_indices']=original
        frame.attrs['feats_np'].flags.writeable=False
        frame.attrs['ts_int64'].flags.writeable=False
        scalar=frame.attrs['model_native_mtf_scalars_np_v4']
        scalar.flags.writeable=False
        tf_retention[tf]={'rows':len(frame),'owner_row_indices_sha256':_array_sha(original,'<i8'),
            'bar_start_ns_sha256':_array_sha(frame.attrs['ts_int64'],'<i8'),
            'scalar_fields':list(frame.attrs['model_native_mtf_scalar_fields_v4']),
            'scalar_values_sha256':_array_sha(scalar,'<f4')}
    axes=_seal({'source_binding_sha256':source_binding['contract_sha256'],
        'registry_contract_sha256':registry['contract_sha256'],
        'squeeze_binding_sha256':_sha(squeeze_binding),**context_hash,
        'parameter_available_ns':parameter_available_ns,
        'issue_start_ns':issue_start_ns,'issue_end_ns':issue_end_ns,
        'retained_source_rows_sha256':_array_sha(local_rows,'<i8'),
        'retained_issue_rows_sha256':_array_sha(issue_rows,'<i8'),
        'retained_local_rows':len(local_rows),'retained_timeframes':tf_retention,
        'rows':len(starts),'source_row_sha256':_array_sha(np.arange(len(starts)),'<i8'),
        'bar_start_ns_sha256':_array_sha(starts,'<i8'),'issue_ns_sha256':_array_sha(starts+BAR_NS,'<i8')})
    return {'schema_version':SURFACES_SCHEMA,'source_binding':source_binding,
        'provider_contract':native_m5_feature_provider_contract(technical_only=technical_only),'axes':axes,
        'bar_start_ns':_owned(starts,np.int64),
        'retained_source_rows':_owned(local_rows,np.int64),'retained_issue_rows':_owned(issue_rows,np.int64),
        'signal':_owned(signal,np.float32),
        'ctx_cont':_owned(ctx,np.float32),'ctx_cat':_owned(cat,np.int64),'multi_tf_sources':multi_tf,
        'observed':_owned(np.isfinite(signal),np.bool_),
        'field_lineage':{name:lineage[name] for name in fields['signal']},
        'registry_contract_sha256':registry['contract_sha256'],'squeeze_binding':squeeze_binding,
        **context_binding,'parameter_available_ns':parameter_available_ns}


def project_native_m5_technical_only_surfaces(parent_surfaces, *, native_m5, source_binding):
    """Reuse cached technical arrays; replace only four native-D1 own-price fields.

    The legacy macro values, their observation flags and source binding do not
    participate. A new provider/axis identity is published by the caller.
    """
    _need(isinstance(parent_surfaces,Mapping)and
          parent_surfaces.get('schema_version')==SURFACES_SCHEMA and
          parent_surfaces['provider_contract']==native_m5_feature_provider_contract(),
          'TECHNICAL_PROJECTION_PARENT')
    _sealed(source_binding,'TECHNICAL_PROJECTION_SOURCE_BINDING')
    rebound=bind_native_m5_feature_source(native_m5,
        native_m5_manifest=source_binding['native_m5_manifest'],source_spec=source_binding['source_spec'])
    _need(rebound==source_binding==parent_surfaces['source_binding'],
          'TECHNICAL_PROJECTION_SAME_NATIVE_SOURCE')
    _sealed(parent_surfaces['axes'],'TECHNICAL_PROJECTION_PARENT_AXES')
    base=owners.compile_full_ta_entry_execution_profile()
    profile=owners.compile_technical_only_entry_execution_profile()
    old=base['physical_field_names'];new=profile['physical_field_names']
    takes={k:[list(old[k]).index(n) for n in new[k]]for k in('signal','ctx_cont')}
    retained=parent_surfaces['retained_source_rows']
    _need(isinstance(retained,np.ndarray)and retained.dtype==np.int64 and retained.ndim==1
          and len(retained)>0 and np.all(np.diff(retained)==1),'TECHNICAL_PROJECTION_RETAINED')
    for key in('signal','ctx_cont'):
        matrix=parent_surfaces[key]
        _need(isinstance(matrix,np.ndarray)and matrix.dtype==np.float32
              and matrix.shape==(len(retained),len(old[key])),'TECHNICAL_PROJECTION_SURFACE:'+key)
    keep_context=[n for n in new['ctx_cont']if n not in owners.NATIVE_XAU_D1_TECHNICAL_FIELDS]
    _need(np.array_equal(parent_surfaces['signal'][:,[list(old['signal']).index('ctx_cont.'+n)for n in keep_context]],
          parent_surfaces['ctx_cont'][:,[list(old['ctx_cont']).index(n)for n in keep_context]],equal_nan=True),
          'TECHNICAL_PROJECTION_RETAINED_ALIAS_VALUES')
    issues=pd.to_datetime(parent_surfaces['bar_start_ns'][retained]+BAR_NS,utc=True)
    own,binding=build_native_xau_d1_technical_context(native_m5,issues,source_binding=source_binding)
    signal=np.ascontiguousarray(parent_surfaces['signal'][:,takes['signal']])
    for name in owners.NATIVE_XAU_D1_TECHNICAL_FIELDS:
        signal[:,list(new['signal']).index('ctx_cont.'+name)]=own[name].to_numpy(np.float32)
    context=np.empty((len(signal),len(new['ctx_cont'])),dtype=np.float32)
    context[:,list(profile['temporal_alias_ctx_cont_indices'])]=signal[:,list(profile['temporal_alias_signal_indices'])]
    _need(all(new['signal'][si]=='ctx_cont.'+new['ctx_cont'][ci] for si,ci in zip(
          profile['temporal_alias_signal_indices'],profile['temporal_alias_ctx_cont_indices'])),
          'TECHNICAL_PROJECTION_ALIAS_ORDER')
    axes={k:v for k,v in parent_surfaces['axes'].items()
          if k not in('contract_sha256','macro_binding_sha256')}
    axes['d1_technical_binding_sha256']=binding['binding_sha256']
    result={k:v for k,v in parent_surfaces.items()if k not in
            ('signal','ctx_cont','observed','macro_binding','field_lineage','provider_contract','axes')}
    result.update(signal=_owned(signal,np.float32),ctx_cont=_owned(context,np.float32),
        observed=_owned(np.isfinite(signal),np.bool_),
        provider_contract=native_m5_feature_provider_contract(technical_only=True),
        axes=_seal(axes),d1_technical_binding=binding,
        field_lineage={n:('closed_native_XAU_D1:'+n[9:]if n[9:]in owners.NATIVE_XAU_D1_TECHNICAL_FIELDS
                         else parent_surfaces['field_lineage'][n])for n in new['signal']})
    _need(result['multi_tf_sources']is parent_surfaces['multi_tf_sources']and
          'macro_binding'not in result and 'macro_binding_sha256'not in result['axes'],
          'TECHNICAL_PROJECTION_NO_MACRO_DEPENDENCY')
    return result


class NativeM5FeatureProvider:
    """Exact raw forward inputs for closed M5 rows, without target-derived axes."""
    def __init__(self,surfaces):
        _need(isinstance(surfaces,Mapping) and surfaces.get('schema_version')==SURFACES_SCHEMA,'SURFACES')
        technical_only=_technical_only_profile(surfaces['provider_contract']['execution_profile'])
        _need(surfaces['provider_contract']==native_m5_feature_provider_contract(technical_only=technical_only),'PROVIDER_IDENTITY')
        binding_key='d1_technical_binding' if technical_only else 'macro_binding'
        context_binding=surfaces[binding_key]
        _need((not technical_only) or ('macro_binding' not in surfaces and
            context_binding['contract']==native_xau_d1_technical_contract() and
            context_binding.get('binding_sha256')==_sha({k:v for k,v in context_binding.items()if k!='binding_sha256'})),
            'TECHNICAL_ONLY_CONTEXT_BINDING')
        self.surfaces=dict(surfaces);self.bar_start_ns=surfaces['bar_start_ns']
        self.issue_ns=_owned(self.bar_start_ns+BAR_NS,np.int64)
        self.source_row=_owned(np.arange(len(self.issue_ns)),np.int64)
        _sealed(surfaces['source_binding'],'SOURCE_BINDING_HASH')
        _sealed(surfaces['axes'],'SOURCE_AXES_HASH')
        _need(surfaces['axes']['rows']==len(self.issue_ns)
              and surfaces['axes']['source_row_sha256']==_array_sha(self.source_row,'<i8')
              and surfaces['axes']['bar_start_ns_sha256']==_array_sha(self.bar_start_ns,'<i8')
              and surfaces['axes']['issue_ns_sha256']==_array_sha(self.issue_ns,'<i8')
              and np.all(np.diff(self.issue_ns)>0)
              and surfaces['axes']['source_binding_sha256']==surfaces['source_binding']['contract_sha256']
              and surfaces['axes']['registry_contract_sha256']==surfaces['registry_contract_sha256']
              and surfaces['axes']['squeeze_binding_sha256']==_sha(surfaces['squeeze_binding'])
              and surfaces['axes'][binding_key+'_sha256']==context_binding['binding_sha256']
              and surfaces['axes']['parameter_available_ns']==surfaces['parameter_available_ns'],
              'SOURCE_AXES_VALUES')
        profile=(owners.compile_technical_only_entry_execution_profile() if technical_only
                 else owners.compile_full_ta_entry_execution_profile());self.profile=profile
        fields=profile['physical_field_names'];n=len(self.issue_ns)
        self.retained_source_rows=surfaces['retained_source_rows']
        retained=self.retained_source_rows
        issue_rows=surfaces['retained_issue_rows']
        _need(retained.dtype==np.int64 and retained.ndim==1 and len(retained)>0
              and retained[0]>=0 and retained[-1]<n and np.all(np.diff(retained)==1)
              and not retained.flags.writeable and issue_rows.dtype==np.int64
              and issue_rows.ndim==1 and len(issue_rows)>0 and np.all(np.diff(issue_rows)>0)
              and issue_rows[0]>=retained[0] and issue_rows[-1]<=retained[-1]
              and surfaces['axes']['retained_source_rows_sha256']==_array_sha(retained,'<i8')
              and surfaces['axes']['retained_issue_rows_sha256']==_array_sha(issue_rows,'<i8')
              and surfaces['axes']['retained_local_rows']==len(retained),'RETAINED_SOURCE_AXIS')
        for key,dtype in (('signal',np.float32),('ctx_cont',np.float32),('ctx_cat',np.int64)):
            a=surfaces[key];_need(isinstance(a,np.ndarray) and a.dtype==dtype
                and a.shape==(len(retained),len(fields[key])) and not a.flags.writeable,'SURFACE_HEADER:'+key)
        _need(np.array_equal(surfaces['signal'][:,list(profile['temporal_alias_signal_indices'])],
                            surfaces['ctx_cont'][:,list(profile['temporal_alias_ctx_cont_indices'])],equal_nan=True),'CONTEXT_ALIAS_VALUES')
        _need(np.array_equal(surfaces['observed'],np.isfinite(surfaces['signal'])),'OBSERVED_VALUES')
        if technical_only:
            own=surfaces['ctx_cont'][:,[list(fields['ctx_cont']).index(n)for n in owners.NATIVE_XAU_D1_TECHNICAL_FIELDS]]
            _need(context_binding['source_binding_sha256']==surfaces['source_binding']['contract_sha256']
                  and context_binding['native_m5_manifest']==surfaces['source_binding']['native_m5_manifest']
                  and context_binding['rows']==len(retained)
                  and context_binding['decision_clock_sha256']==_array_sha(self.issue_ns[retained],'<i8')
                  and context_binding['stored_float32_values_sha256']==_array_sha(own,'<f4')
                  and context_binding['all4_observed_rows']==int(np.isfinite(own).all(axis=1).sum())
                  and context_binding['external_macro_sources_read']is False,
                  'TECHNICAL_ONLY_NATIVE_D1_VALUES_AND_CLOCK')
        for j,name in enumerate(fields['ctx_cat']):
            _need(np.isin(surfaces['ctx_cat'][:,j],norm.CTX_CAT_DOMAINS[name]).all(),'CONTEXT_CATEGORY')
        observed=np.isfinite(surfaces['signal']).all(axis=1)
        bad=np.r_[0,np.cumsum(~observed,dtype=np.int64)]
        end=np.arange(len(retained))+1;begin=np.maximum(0,end-MODEL_NATIVE_SEQ_LEN)
        def on_full_axis(value):
            full=np.zeros(n,dtype=np.bool_);full[retained]=value
            return _owned(full,np.bool_)
        declared=np.zeros(n,dtype=np.bool_);declared[issue_rows]=True
        history=end>=MODEL_NATIVE_SEQ_LEN;window=bad[end]==bad[begin]
        self._readiness={'declared_issue_window':_owned(declared,np.bool_),
            'current_features_observed':on_full_axis(observed),
            'local_history':on_full_axis(history),'local_window_observed':on_full_axis(window)}
        ready=np.asarray(on_full_axis(history&window)).copy()&declared
        self.tf_tails={};self.tf_values={};self.tf_times={};self.tf_source_rows={}
        _need(set(surfaces['multi_tf_sources'])==set(TIMEFRAMES),'FIVE_TF')
        for tf in TIMEFRAMES:
            frame=surfaces['multi_tf_sources'][tf]
            _need(list(frame.columns)==list(fields['mtf']),'TF_FIELDS:'+tf)
            times=np.asarray(frame.attrs['ts_int64'],dtype=np.int64)
            matrix=np.asarray(frame.attrs['feats_np'],dtype=np.float32)
            original=np.asarray(frame.attrs['owner_row_indices'],dtype=np.int64)
            _need(np.array_equal(frame.index.asi8,times) and matrix.shape==(len(times),len(fields['mtf']))
                  and original.shape==times.shape and np.all(np.diff(original)>0)
                  and np.all(np.diff(times)>0) and not np.isinf(matrix).any()
                  and not matrix.flags.writeable and not times.flags.writeable
                  and not original.flags.writeable,'TF_HEADER:'+tf)
            scalar=frame.attrs['model_native_mtf_scalars_np_v4']
            tf_proof=surfaces['axes']['retained_timeframes'][tf]
            _need(tf_proof=={'rows':len(frame),'owner_row_indices_sha256':_array_sha(original,'<i8'),
                'bar_start_ns_sha256':_array_sha(times,'<i8'),
                'scalar_fields':list(frame.attrs['model_native_mtf_scalar_fields_v4']),
                'scalar_values_sha256':_array_sha(scalar,'<f4')},'TF_RETAINED_BINDING:'+tf)
            tail=np.searchsorted(times,self.issue_ns-int(htf.MULTI_TF_SHIFT[tf].value),side='right')-1
            length=WINDOWS[tf];safe=np.clip(tail,0,len(times)-1)
            finite=np.isfinite(matrix).all(axis=1);counts=np.r_[0,np.cumsum(~finite,dtype=np.int64)]
            left=np.maximum(0,safe-length+1)
            history=(tail>=length-1)&(original[safe]-original[left]==length-1)
            window=counts[safe+1]==counts[left]
            self._readiness['mtf_'+tf.lower()+'_history']=_owned(history,np.bool_)
            self._readiness['mtf_'+tf.lower()+'_window_observed']=_owned(window,np.bool_)
            ready&=history&window
            self.tf_tails[tf]=_owned(tail,np.int64);self.tf_values[tf]=matrix;self.tf_times[tf]=times
            self.tf_source_rows[tf]=original
        parameters=self.issue_ns>=surfaces['parameter_available_ns']
        self._readiness['parameters_available']=_owned(parameters,np.bool_)
        ready&=parameters
        self.input_ready=_owned(ready,np.bool_)
        self.source_axes_sha256=surfaces['axes']['contract_sha256']

    def _feature_positions(self,source_rows):
        rows=np.asarray(source_rows,dtype=np.int64)
        at=np.searchsorted(self.retained_source_rows,rows)
        _need(np.all(at<len(self.retained_source_rows))
              and np.array_equal(self.retained_source_rows[at],rows),'UNRETAINED_SOURCE_ROWS')
        return at

    def gather(self,source_rows,*,max_rows):
        rows=np.asarray(source_rows)
        _need(type(max_rows) is int and 0<max_rows<=2048 and rows.dtype==np.int64
              and rows.ndim==1 and 0<len(rows)<=max_rows and np.all(rows>=0)
              and np.all(rows<len(self.issue_ns)) and len(np.unique(rows))==len(rows),'BATCH_ROWS')
        _need(self.input_ready[rows].all(),'BATCH_NOT_OBSERVED')
        positions=self._feature_positions(rows)
        ids=positions[:,None]+np.arange(-MODEL_NATIVE_SEQ_LEN+1,1,dtype=np.int64)
        _need(np.array_equal(self.retained_source_rows[ids],
              rows[:,None]+np.arange(-MODEL_NATIVE_SEQ_LEN+1,1,dtype=np.int64)),'LOCAL_OWNER_ROW_CONTINUITY')
        out={'seq_x':np.ascontiguousarray(self.surfaces['signal'][ids]),
             'snap_x':np.ascontiguousarray(self.surfaces['signal'][positions]),
             'ctx_cont':np.ascontiguousarray(self.surfaces['ctx_cont'][positions]),
             'ctx_cat':np.ascontiguousarray(self.surfaces['ctx_cat'][positions])}
        for tf in TIMEFRAMES:
            take=self.tf_tails[tf][rows,None]+np.arange(-WINDOWS[tf]+1,1,dtype=np.int64)
            _need(np.all(self.tf_times[tf][take]+int(htf.MULTI_TF_SHIFT[tf].value)<=self.issue_ns[rows,None])
                  and np.all(np.diff(self.tf_source_rows[tf][take],axis=1)==1),'CAUSAL_TF:'+tf)
            out['seq_'+tf.lower()]=np.ascontiguousarray(self.tf_values[tf][take])
        _need(all(np.isfinite(a).all() for a in out.values()),'BATCH_NONFINITE')
        return out

    def readiness_report(self,source_rows):
        """Reuse the actual readiness masks; reasons overlap and are not summed."""
        rows=np.asarray(source_rows)
        _need(rows.dtype==np.int64 and rows.ndim==1 and len(rows)>0
              and np.all(np.diff(rows)>0) and rows[0]>=0 and rows[-1]<len(self.issue_ns),
              'READINESS_ROWS')
        missing=[]
        names=self.profile['physical_field_names']['signal']
        observed=self.surfaces['observed']
        positions=np.searchsorted(self.retained_source_rows,rows)
        present=positions<len(self.retained_source_rows)
        present[present]&=self.retained_source_rows[positions[present]]==rows[present]
        kept_positions=positions[present]
        for j,name in enumerate(names):
            count=int((~observed[kept_positions,j]).sum())
            if count:missing.append({'field':name,'unobserved_current_rows':count})
        return {'rows':len(rows),'input_ready':int(self.input_ready[rows].sum()),
            'input_not_ready':int((~self.input_ready[rows]).sum()),
            'failed_conditions':{name:int((~mask[rows]).sum()) for name,mask in self._readiness.items()},
            'reason_counts_overlap':True,'current_field_missingness':missing,
            'unmaterialized_current_rows':int((~present).sum()),
            'parameter_available_ns':self.surfaces['parameter_available_ns']}

    def support_report(self,source_rows):
        """Actual consumed physical rows and field counts; no usefulness claim."""
        rows=np.asarray(source_rows)
        _need(rows.dtype==np.int64 and rows.ndim==1 and len(rows)>0
              and np.all(np.diff(rows)>0) and rows[0]>=MODEL_NATIVE_SEQ_LEN-1 and rows[-1]<len(self.issue_ns),
              'SUPPORT_ROWS')
        fields=self.profile['physical_field_names']
        ids=self._feature_positions(_window_union(rows,MODEL_NATIVE_SEQ_LEN,len(self.issue_ns)))
        positions=self._feature_positions(rows)
        report={}
        for name,matrix,take,names in (
            ('signal',self.surfaces['signal'],ids,fields['signal']),
            ('ctx_cont',self.surfaces['ctx_cont'],positions,fields['ctx_cont'])):
            counts=[int(np.isfinite(matrix[take,j]).sum()) for j in range(matrix.shape[1])]
            report[name]={'physical_rows':len(take),'field_names':list(names),'observed_counts':counts}
        for tf in TIMEFRAMES:
            tails=self.tf_tails[tf][rows]
            _need(np.all(tails>=WINDOWS[tf]-1),'SUPPORT_TF_HISTORY:'+tf)
            ids=_window_union(tails,WINDOWS[tf],len(self.tf_times[tf]))
            matrix=self.tf_values[tf]
            report['mtf_'+tf.lower()]={'physical_rows':len(ids),'field_names':list(fields['mtf']),
                'observed_counts':[int(np.isfinite(matrix[ids,j]).sum()) for j in range(matrix.shape[1])]}
        return {'source_rows':len(rows),'input_ready_rows':int(self.input_ready[rows].sum()),
            'surfaces':report,'families':list(self.profile['local_specialists']),
            'macro_fields':list(self.profile['macro_context_fields']),
            'field_lineage':dict(self.surfaces['field_lineage']),
            'gc_scope':self.surfaces['provider_contract']['gc_scope'],
            'retained_scope':{'source_prefix_rows':len(self.issue_ns),
                'issue_start_ns':self.surfaces['axes']['issue_start_ns'],
                'issue_end_ns':self.surfaces['axes']['issue_end_ns'],
                'local_rows':len(self.retained_source_rows),
                'first_source_row':int(self.retained_source_rows[0]),
                'last_source_row':int(self.retained_source_rows[-1]),
                'timeframes':self.surfaces['axes']['retained_timeframes']}}

    def input_binding(self,normalization):
        contract=norm.require_native_m5_input_normalization_contract(normalization)
        _need(contract['source_axes_sha256']==self.source_axes_sha256
              and contract['feature_provider_contract_sha256']==self.surfaces['provider_contract']['contract_sha256']
              and contract['native_m5_manifest']==self.surfaces['source_binding']['native_m5_manifest'],'NORMALIZATION_BINDING')
        return require_native_m5_input_binding(_seal({'schema_version':BINDING_SCHEMA,'source_bar_seconds':300,
            'timeframes':list(TIMEFRAMES),'source_clock_contract':CLOCK_CONTRACT,
            'feature_provider_contract_sha256':self.surfaces['provider_contract']['contract_sha256'],
            'source_axes_sha256':self.source_axes_sha256,'input_normalization_sha256':contract['contract_sha256'],
            'execution_profile':self.surfaces['provider_contract']['execution_profile'],'warmstart_used':False}))


def _window_union(tails,length,rows):
    delta=np.zeros(rows+1,dtype=np.int64)
    np.add.at(delta,tails-length+1,1);np.add.at(delta,tails+1,-1)
    return np.flatnonzero(np.cumsum(delta[:-1])>0)


def fit_native_m5_feature_normalization(provider,*,fit_source_rows,cutoff_ns):
    """Fresh statistics on exactly the caller-declared earlier fit issues.

    The separate target owner proves maturity before supplying this population;
    no target array, future mask or future time is accepted as a model feature.
    """
    _need(type(provider) is NativeM5FeatureProvider,'FIT_PROVIDER')
    rows=np.asarray(fit_source_rows)
    _need(rows.dtype==np.int64 and rows.ndim==1 and len(rows)>1 and np.all(np.diff(rows)>0)
          and rows[0]>=0 and rows[-1]<len(provider.issue_ns) and provider.input_ready[rows].all()
          and type(cutoff_ns) is int and 0<cutoff_ns<=norm.NATIVE_M5_TRAIN_FIT_CUTOFF_NS
          and np.all(provider.issue_ns[rows]<cutoff_ns),'FIT_POPULATION')
    fields=provider.profile['physical_field_names'];raw=provider.surfaces
    local=provider._feature_positions(_window_union(rows,MODEL_NATIVE_SEQ_LEN,len(provider.issue_ns)))
    positions=provider._feature_positions(rows)
    parts={'signal':norm.MatrixPopulationPart(raw['signal'],row_indices=local,source='native_M5_local'),
           'ctx_cont':norm.MatrixPopulationPart(raw['ctx_cont'],row_indices=positions,source='native_M5_context')}
    aliases=[{'signal_index':int(si),'ctx_cont_index':int(ci),'signal_field':fields['signal'][si],
              'ctx_cont_field':fields['ctx_cont'][ci],
              'specialist':owners.classify_entry_specialist_feature(fields['signal'][si])} for si,ci in zip(
        provider.profile['temporal_alias_signal_indices'],provider.profile['temporal_alias_ctx_cont_indices'])]
    surfaces={name:norm.fit_native_m5_surface_normalization(part,surface=name,field_names=fields[name],
        semantic_categorical_domains=(norm.SIGNAL_SEMANTIC_CATEGORICAL_DOMAINS if name=='signal' else {}))
        for name,part in parts.items()}
    surfaces['ctx_cont']=norm.share_temporal_alias_stats_from_signal(surfaces['ctx_cont'],surfaces['signal'],
        temporal_aliases=aliases,ctx_cont_values=parts['ctx_cont'])
    tf_population={}
    for tf in TIMEFRAMES:
        ids=_window_union(provider.tf_tails[tf][rows],WINDOWS[tf],len(provider.tf_times[tf]))
        available=provider.tf_times[tf][ids]+int(htf.MULTI_TF_SHIFT[tf].value)
        _need(np.all(available<cutoff_ns),'FIT_TF_CUTOFF:'+tf)
        key='mtf_'+tf.lower();part=norm.MatrixPopulationPart(provider.tf_values[tf],row_indices=ids,source=key)
        surfaces[key]=norm.fit_native_m5_surface_normalization(part,surface=key,field_names=fields['mtf'],
            semantic_categorical_domains=norm.MTF_SEMANTIC_CATEGORICAL_DOMAINS)
        tf_population[tf]={'rows':len(ids),'source_rows_sha256':_array_sha(provider.tf_source_rows[tf][ids],'<i8'),
                           'available_ns_sha256':_array_sha(available,'<i8')}
    cat=norm.fit_ctx_cat_contract(norm.MatrixPopulationPart(raw['ctx_cat'],row_indices=positions,source='native_M5_categories'),
                                   field_names=fields['ctx_cat'])
    population={'cutoff_ns':cutoff_ns,'first_issue_ns':int(provider.issue_ns[rows[0]]),
        'last_issue_ns':int(provider.issue_ns[rows[-1]]),'issue_rows':len(rows),
        'selected_issue_ns_sha256':_array_sha(provider.issue_ns[rows],'<i8'),
        'selected_source_rows_sha256':_array_sha(rows,'<i8'),'local_rows':len(local),'context_rows':len(rows),
        'per_tf':tf_population}
    return norm.build_native_m5_input_normalization_contract(
        native_m5_manifest=raw['source_binding']['native_m5_manifest'],
        feature_provider_contract_sha256=raw['provider_contract']['contract_sha256'],
        source_axes_sha256=provider.source_axes_sha256,fit_population=population,surfaces=surfaces,
        ctx_cat=cat,temporal_aliases=aliases,
        **({'execution_profile':raw['provider_contract']['execution_profile']}
           if _technical_only_profile(raw['provider_contract']['execution_profile']) else {}))
