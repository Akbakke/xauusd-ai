"""Technical profile binding and cache proofs; no model, payload or NN launch."""
import copy
from types import SimpleNamespace
import numpy as np
import pytest
from gx1.contracts import entry_model_native_input_normalization_v1 as norm
from gx1.contracts import market_state_ta_integrated_model_v1 as model
from gx1.features import entry_specialist_feature_groups_v1 as groups
from gx1.audit import build_native_m5_ta_feature_cache_v1 as cache


def _tiny_profile():
    return {'name':groups.TECHNICAL_ONLY_ENTRY_EXECUTION_PROFILE_NAME,
        'contract_sha256':'c'*64,
        'physical_field_names':{'signal':['x'],'ctx_cont':['x'],'mtf':['x'],
            'ctx_cat':list(norm.CTX_CAT_DOMAINS)}}


def _tiny_normalization(monkeypatch):
    profile=_tiny_profile()
    monkeypatch.setattr(groups,'compile_technical_only_entry_execution_profile',lambda:copy.deepcopy(profile))
    matrix=np.array([[-2.],[0.],[2.]],dtype=np.float32)
    surfaces={surface:norm.fit_native_m5_surface_normalization(matrix,surface=surface,field_names=['x'])
        for surface in norm.EXPECTED_SURFACES}
    cat_values=np.column_stack([np.asarray(domain,dtype=np.int64)[np.arange(3)%len(domain)]
        for domain in norm.CTX_CAT_DOMAINS.values()])
    category=norm.fit_ctx_cat_contract(cat_values,field_names=list(norm.CTX_CAT_DOMAINS))
    first=1609459200000000000
    population={'cutoff_ns':first+900_000_000_000,'first_issue_ns':first,
        'last_issue_ns':first+600_000_000_000,'issue_rows':3,'local_rows':3,'context_rows':3,
        'selected_issue_ns_sha256':'a'*64,'selected_source_rows_sha256':'b'*64,
        'per_tf':{tf:{'rows':3,'source_rows_sha256':'d'*64,'available_ns_sha256':'e'*64}
            for tf in norm.EXPECTED_TFS}}
    return norm.build_native_m5_input_normalization_contract(
        native_m5_manifest={'path':'/tmp/native_profile_fixture.json','sha256':'f'*64},
        feature_provider_contract_sha256='1'*64,source_axes_sha256='2'*64,
        fit_population=population,surfaces=surfaces,ctx_cat=category,temporal_aliases=[],
        execution_profile={'name':profile['name'],'contract_sha256':profile['contract_sha256']})


def test_technical_normalization_has_explicit_profile_and_generic_dispatch(monkeypatch):
    value=_tiny_normalization(monkeypatch)
    assert value['schema_version']==norm.NATIVE_M5_NORMALIZATION_SCHEMA
    assert norm.require_native_m5_input_normalization_contract(value)==value
    fields={key:['x']for key in norm.EXPECTED_SURFACES}
    assert norm.require_input_normalization_contract(value,expected_field_names=fields,
        expected_ctx_cat_names=list(norm.CTX_CAT_DOMAINS))==value


@pytest.mark.parametrize('change',['hash','name','missing','gc'])
def test_technical_normalization_cannot_be_relabelled_as_legacy_or_gc(monkeypatch,change):
    value=_tiny_normalization(monkeypatch)
    if change=='hash':value['execution_profile']['contract_sha256']='9'*64
    elif change=='name':value['execution_profile']['name']=groups.FULL_TA_ENTRY_EXECUTION_PROFILE_NAME
    elif change=='missing':del value['execution_profile']
    value['contract_sha256']=norm._canonical_sha256({k:v for k,v in value.items()if k!='contract_sha256'})
    with pytest.raises(RuntimeError):
        norm.require_native_m5_input_normalization_contract(value,
            **({'_native_gc_history':{}}if change=='gc'else{}))


@pytest.mark.parametrize('technical',[False,True])
def test_existing_factory_selects_only_the_bound_profile(monkeypatch,technical):
    profile=(groups.compile_technical_only_entry_execution_profile()if technical
        else groups.compile_full_ta_entry_execution_profile())
    reference={'name':profile['name'],'contract_sha256':profile['contract_sha256']}
    binding={'schema_version':'fixture_non_GC','execution_profile':reference}
    monkeypatch.setattr(model,'require_native_bar_input_binding',lambda v:copy.deepcopy(v))
    calls=[]
    def factory(**kw):
        calls.append(kw)
        return SimpleNamespace(to=lambda device:SimpleNamespace(kwargs=kw,device=device))
    monkeypatch.setattr(model,'EntryV10CtxHybridTransformer',factory)
    architecture={'dropout':.05,'multi_tf_num_layers':2,'multi_tf_scale':.5,
        'specialist_num_layers':1,'specialist_fusion_scale':.25,'cross_family_fusion_scale':.25}
    result=model.build_native_bar_direction_model(input_normalization={},input_binding=binding,
        architecture=architecture,device='cpu',return_backbone_only=True)
    assert len(calls)==1 and result.kwargs['entry_execution_profile']==reference
    expected=profile['physical_widths']
    assert calls[0]['seq_input_dim']==calls[0]['snap_input_dim']==expected['signal']
    assert calls[0]['ctx_cont_dim']==expected['ctx_cont']
    assert all(calls[0][tf.lower()+'_seq_dim']==expected['mtf']for tf in model.TIMEFRAMES)
    assert calls[0]['gc_mtf_history']is None


def _projection_fixture(monkeypatch):
    own=['own_d1'];profile={'name':'fixture_technical','contract_sha256':'c'*64,
        'macro_context_fields':(), 'native_xau_d1_context_fields':own,
        'deferred_external_context_fields':['external'],
        'physical_field_names':{'signal':['keep','ctx_cont.own_d1'],
            'ctx_cont':['keep','own_d1']}}
    # Payload bits include NaN and signed zero, so numeric equal_nan is weaker.
    values=np.array([[np.nan,-0.],[1.,2.]],dtype=np.float32)
    parent={'provider_contract':{'field_names':{'signal':['keep','ctx_cont.own_d1','external'],
        'ctx_cont':['keep','own_d1','external']}},
        'signal':np.column_stack([values,np.ones(2,dtype=np.float32)]),
        'ctx_cont':np.column_stack([values,np.ones(2,dtype=np.float32)]),
        'ctx_cat':np.array([[0],[1]],dtype=np.int64),'bar_start_ns':np.array([1,2],dtype=np.int64),
        'retained_source_rows':np.array([0,1],dtype=np.int64),
        'retained_issue_rows':np.array([0,1],dtype=np.int64),'multi_tf_sources':{}}
    for tf in cache.features.TIMEFRAMES:
        parent['multi_tf_sources'][tf]=SimpleNamespace(columns=['x'],attrs={
            'ts_int64':np.array([1],dtype=np.int64),'feats_np':np.array([[np.nan]],dtype=np.float32),
            'owner_row_indices':np.array([0],dtype=np.int64),
            'model_native_mtf_scalars_np_v4':np.array([[0.]],dtype=np.float32)})
    projected=copy.deepcopy(parent)
    for surface in ('signal','ctx_cont'):
        projected[surface]=values.copy();projected[surface][:,1]=[8.,9.]
    class Provider:
        def __init__(self,surfaces):self.profile=profile;self.surfaces=surfaces
    monkeypatch.setattr(cache,'_decode_snapshot_surfaces',lambda ref:parent)
    monkeypatch.setattr(cache.features,'project_native_m5_technical_only_surfaces',lambda *a,**k:projected)
    monkeypatch.setattr(cache.features,'NativeM5FeatureProvider',Provider)
    monkeypatch.setattr(cache.features.owners,'compile_technical_only_entry_execution_profile',lambda:profile)
    return parent,projected,profile


def test_cache_projection_preserves_nan_bits_and_all_TF_and_allows_new_native_D1(monkeypatch):
    parent,projected,profile=_projection_fixture(monkeypatch)
    provider,report=cache.project_technical_only_snapshot({'path':'/tmp/source','sha256':'a'*64},
        native_m5=None,source_binding={})
    assert provider.surfaces is projected and report['all_local_axes_and_categories_unchanged']
    assert report['preserved_non_macro_columns_bit_exact']=={'signal':1,'ctx_cont':1}
    assert set(report['all_five_TF_unchanged'])==set(cache.features.TIMEFRAMES)
    assert report['native_XAU_D1_fields_recomputed']==['own_d1']
    assert report['old_INITIAL_or_checkpoint_qualifies_new_function']is False


@pytest.mark.parametrize('change',['retained_bits','axis','TF','macro_profile'])
def test_cache_projection_rejects_unrelated_changes(monkeypatch,change):
    parent,projected,profile=_projection_fixture(monkeypatch)
    if change=='retained_bits':projected['signal'][1,0]=3.
    elif change=='axis':projected['retained_source_rows'][0]=4
    elif change=='TF':projected['multi_tf_sources']['H1'].attrs['feats_np'][0,0]=2.
    else:profile['macro_context_fields']=('external',)
    with pytest.raises(ValueError):
        cache.project_technical_only_snapshot({'path':'/tmp/source','sha256':'a'*64},
            native_m5=None,source_binding={})


@pytest.mark.parametrize('technical',[False,True])
def test_real_native_factory_reaches_first_module_boundary_after_actual_architecture(monkeypatch,technical):
    """Real production factory+constructor+gate, stopped before any Module state.

    No architecture validator or constructor class is mocked. The sentinel
    replaces only the first Module base initializer, which must never execute.
    This is source/metadata-path evidence, not a completed model or forward.
    """
    import torch
    from gx1.contracts import market_state_native_m5_feature_inputs_v1 as inputs
    provider=inputs.native_m5_feature_provider_contract(technical_only=technical)
    binding=inputs._seal({'schema_version':inputs.BINDING_SCHEMA,'source_bar_seconds':300,
        'timeframes':list(inputs.TIMEFRAMES),'source_clock_contract':inputs.CLOCK_CONTRACT,
        'feature_provider_contract_sha256':provider['contract_sha256'],'source_axes_sha256':'a'*64,
        'input_normalization_sha256':'b'*64,'execution_profile':provider['execution_profile'],
        'warmstart_used':False})
    assert inputs.require_native_m5_input_binding(binding)==binding
    class ModuleBoundaryReached(Exception):pass
    reached=[]
    def stop_before_module_state(self,*args,**kwargs):
        reached.append(type(self).__name__)
        raise ModuleBoundaryReached()
    monkeypatch.setattr(torch.nn.Module,'__init__',stop_before_module_state)
    architecture={'dropout':.05,'multi_tf_num_layers':2,'multi_tf_scale':.5,
        'specialist_num_layers':1,'specialist_fusion_scale':.25,'cross_family_fusion_scale':.25}
    before_cuda=torch.cuda.is_initialized()
    with pytest.raises(ModuleBoundaryReached):
        model.build_native_bar_direction_model(
            input_normalization={'schema_version':norm.NATIVE_M5_NORMALIZATION_SCHEMA},
            input_binding=binding,architecture=architecture,device=torch.device('cpu'),
            return_backbone_only=True)
    assert reached==['EntryV10CtxHybridTransformer']
    assert torch.cuda.is_initialized()==before_cuda


@pytest.mark.parametrize('technical',[False,True])
def test_architecture_contract_and_observation_use_exact_profile_widths(technical):
    from gx1.contracts import entry_exit_production_architecture_v1 as architecture
    profile=(groups.compile_technical_only_entry_execution_profile()if technical
        else groups.compile_full_ta_entry_execution_profile())
    reference={'name':profile['name'],'contract_sha256':profile['contract_sha256']}
    declared=architecture.entry_exit_production_architecture_contract(entry_execution_profile=reference)
    observed=architecture.current_entry_exit_architecture_observation(entry_execution_profile=reference)
    widths=profile['physical_widths'];expected={'signal_dim':widths['signal'],
        'snap_dim':widths['signal'],'ctx_cont_dim':widths['ctx_cont'],'ctx_cat_dim':widths['ctx_cat']}
    assert declared['shared_surface']==observed['shared_surface']==expected
    observed['schemas']['input_normalization']=norm.NATIVE_M5_NORMALIZATION_SCHEMA
    assert architecture.require_entry_exit_production_architecture(observed,
        context='PURE_TA_SCOPE_TEST',native_m5_normalization=True)['shared_surface']==expected
    observed['shared_surface']['ctx_cont_dim']+=1
    with pytest.raises(RuntimeError,match='shared_surface.ctx_cont_dim'):
        architecture.require_entry_exit_production_architecture(observed,
            context='PURE_TA_SCOPE_TEST',native_m5_normalization=True)


def test_native_architecture_scope_still_rejects_nonbool_flag_and_research_units():
    from gx1.contracts import entry_exit_production_architecture_v1 as architecture
    profile=groups.compile_technical_only_entry_execution_profile()
    reference={'name':profile['name'],'contract_sha256':profile['contract_sha256']}
    observed=architecture.current_entry_exit_architecture_observation(entry_execution_profile=reference)
    observed['schemas']['input_normalization']=norm.NATIVE_M5_NORMALIZATION_SCHEMA
    with pytest.raises(RuntimeError,match='NATIVE_M5_NORMALIZATION_ARCHITECTURE_SCOPE'):
        architecture.require_entry_exit_production_architecture(observed,
            context='PURE_TA_SCOPE_TEST',native_m5_normalization=1)
    with pytest.raises(RuntimeError):
        architecture.require_entry_exit_production_architecture(observed,
            context='PURE_TA_SCOPE_TEST',native_m5_normalization=True,
            unobserved_units_profile={'not':'an admitted native profile'})
