"""Pure NumPy parity diagnostics; synthetic values never establish model quality."""
import numpy as np
import pytest
from gx1.audit import native_frozen_pool_runtime_v1 as runtime


def outputs(dtype=np.float32):
    z=(np.arange(15,dtype=dtype).reshape(3,5)/16)-dtype(.5)
    return {'side_logits':z.copy(),'activity_logits':(-z).copy()}


def copied(value):
    return {k:v.copy()for k,v in value.items()}


@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_exact_F32_or_F64_outputs_have_zero_errors_and_inputs_unchanged(dtype):
    expected=outputs(dtype);actual=copied(expected)
    before={label:{k:v.tobytes()for k,v in value.items()}for label,value in [('actual',actual),('expected',expected)]}
    result=runtime.compare_outputs(actual,expected,require_bitexact=True)
    assert set(result)=={'side_logits','activity_logits'}
    for cell in result.values():
        assert cell['bitexact']is True and cell['max_abs_error']==0 and cell['max_ulp_distance']==0 and cell['decision_mismatches']==0
    assert before=={label:{k:v.tobytes()for k,v in value.items()}for label,value in [('actual',actual),('expected',expected)]}


def test_signed_zero_is_not_byte_identical_even_with_zero_absolute_error():
    expected=outputs();expected['side_logits'][0,0]=np.float32(0.)
    actual=copied(expected);actual['side_logits'][0,0]=np.float32(-0.)
    result=runtime.compare_outputs(actual,expected,require_bitexact=False)
    assert result['side_logits']['bitexact']is False
    assert result['side_logits']['max_abs_error']==0 and result['side_logits']['decision_mismatches']==0
    assert result['activity_logits']['bitexact']is True
    with pytest.raises(ValueError):runtime.compare_outputs(actual,expected,require_bitexact=True)


@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_one_nextafter_step_reports_one_ULP_without_decision_change(dtype):
    expected=outputs(dtype);expected['side_logits'][0,0]=dtype(1.)
    actual=copied(expected);actual['side_logits'][0,0]=np.nextafter(dtype(1.),dtype(np.inf))
    cell=runtime.compare_outputs(actual,expected,require_bitexact=False)['side_logits']
    assert cell['bitexact']is False and cell['max_ulp_distance']==1 and cell['decision_mismatches']==0
    assert cell['max_abs_error']==float(actual['side_logits'][0,0])-1.
    with pytest.raises(ValueError):runtime.compare_outputs(actual,expected,require_bitexact=True)


def test_large_sign_change_counts_only_actual_logit_zero_threshold_disagreements():
    expected=outputs(np.float64);expected['side_logits'][0,0]=-10.;expected['activity_logits'][2,4]=0.
    actual=copied(expected);actual['side_logits'][0,0]=10.;actual['activity_logits'][2,4]=-1.
    result=runtime.compare_outputs(actual,expected,require_bitexact=False)
    assert result['side_logits']['max_abs_error']==20. and result['side_logits']['decision_mismatches']==1
    assert result['activity_logits']['max_abs_error']==1. and result['activity_logits']['decision_mismatches']==1
    assert result['side_logits']['max_ulp_distance']>1


@pytest.mark.parametrize('fault',['missing','extra'])
def test_wrong_output_keys_reject(fault):
    expected=outputs();actual=copied(expected)
    if fault=='missing':actual.pop('activity_logits')
    else:actual['singleton_logits']=np.zeros((3,5),dtype=np.float32)
    with pytest.raises(ValueError):runtime.compare_outputs(actual,expected,require_bitexact=False)


def test_unsupported_or_mismatched_dtypes_reject_without_casting():
    expected=outputs()
    for dtype in (np.float64,np.float16,np.int64):
        actual=copied(expected);actual['side_logits']=actual['side_logits'].astype(dtype)
        with pytest.raises(ValueError):runtime.compare_outputs(actual,expected,require_bitexact=False)
    for dtype in (np.float16,np.int64):
        actual={k:v.astype(dtype)for k,v in outputs().items()}
        with pytest.raises(ValueError):runtime.compare_outputs(actual,copied(actual),require_bitexact=False)


def test_wrong_row_shape_or_nonfive_TF_layout_rejects():
    expected=outputs();actual=copied(expected);actual['activity_logits']=actual['activity_logits'][:-1]
    with pytest.raises(ValueError):runtime.compare_outputs(actual,expected,require_bitexact=False)
    for shape in ((15,),(3,4)):
        actual={k:np.zeros(shape,dtype=np.float32)for k in expected}
        with pytest.raises(ValueError):runtime.compare_outputs(actual,copied(actual),require_bitexact=False)


def test_nan_or_infinity_on_either_side_rejects():
    for label in ('actual','expected'):
        for value in (np.nan,np.inf,-np.inf):
            pair={'actual':outputs(),'expected':outputs()};pair[label]['activity_logits'][1,3]=value
            with pytest.raises(ValueError):runtime.compare_outputs(pair['actual'],pair['expected'],require_bitexact=False)


# CPU-only FrozenPair protocol tests; no real model or CUDA initialization.
@pytest.fixture
def frozen_pair_case():
    import hashlib
    import random
    from types import SimpleNamespace
    import torch

    class Core:
        def __init__(self): self.calls=[]; self.fail=None
        def training_rng(self):
            return {'python':random.getstate(),'numpy':np.random.get_state(),'torch_cpu':torch.get_rng_state().clone()}
        def restore_training_rng(self,state):
            random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch_cpu'])
        def state_sha(self,state):
            h=hashlib.sha256(repr(state['python']).encode());n=state['numpy']
            h.update(n[0].encode());h.update(n[1].tobytes());h.update(repr(n[2:]).encode())
            h.update(state['torch_cpu'].numpy().tobytes());return h.hexdigest()
        def future_cuda_forward(self,model,features,*,grouped,equal_tf,capture):
            assert features is sent_features and grouped is True and capture is False
            assert all(m.training is False for _,m in model.named_modules())
            assert torch.is_grad_enabled() is False
            assert self.state_sha(self.training_rng())==sessions[model.label]['rng_sha']
            self.calls.append((model.label,equal_tf))
            if self.fail==model.label:raise RuntimeError('SYNTHETIC_FORWARD_FAILURE')
            value=model.marker+(1. if equal_tf else 0.)
            z=torch.full((2,5),value,dtype=torch.float32)
            return {'side_logits':z,'activity_logits':-z},None,None

    class Model:
        def __init__(self,label,marker,training,child_training):
            self.label=label;self.marker=marker;self.training=training
            self.child=SimpleNamespace(training=child_training)
        def named_modules(self):return [('',self),('child',self.child)]
        def eval(self):
            for _,m in self.named_modules():m.training=False
            return self

    class Pool:
        def __init__(self):self.calls=0
        def apply(self,profile,*,candidate_logits,control_logits,**provenance):
            assert profile is sent_profile and provenance==sent_profile['provenance']
            self.calls+=1
            return {'side_logits':candidate_logits['side_logits'].astype(np.float64),
                'activity_logits':.5*(candidate_logits['activity_logits'].astype(np.float64)+control_logits['activity_logits'])}

    core=Core();original=core.training_rng();sessions={};pool=Pool()
    try:
        for label,marker,mode,child_mode,seed in [('control',-.25,True,False,11),('candidate',.5,False,True,22)]:
            random.seed(seed);np.random.seed(seed);torch.random.default_generator.manual_seed(seed)
            rng=core.training_rng();sessions[label]={'model':Model(label,marker,mode,child_mode),'rng':rng,'rng_sha':core.state_sha(rng)}
        random.seed(33);np.random.seed(33);torch.random.default_generator.manual_seed(33)
        caller=core.state_sha(core.training_rng())
        modes={label:{n:m.training for n,m in s['model'].named_modules()} for label,s in sessions.items()}
        sent_features={'seq':torch.ones((2,3),dtype=torch.float32)}
        sent_profile={'provenance':{'candidate_nn_checkpoint':'candidate','control_nn_checkpoint':'control','frozen_calibrator_ref':'sealed'}}
        pair=runtime.FrozenPair(sessions,sent_profile,core=core,pool=pool)
        yield SimpleNamespace(pair=pair,core=core,pool=pool,sessions=sessions,features=sent_features,caller=caller,modes=modes)
    finally:core.restore_training_rng(original)


def assert_pair_caller_and_modes_unchanged(case):
    assert case.core.state_sha(case.core.training_rng())==case.caller
    assert {label:{n:m.training for n,m in s['model'].named_modules()} for label,s in case.sessions.items()}==case.modes


@pytest.mark.parametrize('provided,expected',[(None,False),(False,False),(True,True)])
def test_FrozenPair_forwards_default_and_explicit_equalTF_protocol_and_preserves_state(frozen_pair_case,provided,expected):
    c=frozen_pair_case
    raw,pooled=c.pair.predict(c.features) if provided is None else c.pair.predict(c.features,equal_tf=provided)
    assert c.core.calls==[('control',expected),('candidate',expected)]
    assert c.pool.calls==1
    for label,marker in [('control',-.25),('candidate',.5)]:
        assert np.array_equal(raw[label]['side_logits'],np.full((2,5),marker+int(expected),np.float32))
    assert np.array_equal(pooled['side_logits'],raw['candidate']['side_logits'].astype(np.float64))
    assert_pair_caller_and_modes_unchanged(c)


@pytest.mark.parametrize('invalid',[None,1,'true',np.bool_(True)])
def test_FrozenPair_rejects_nonbool_protocol_before_forward_without_state_changes(frozen_pair_case,invalid):
    c=frozen_pair_case
    with pytest.raises(ValueError,match='FROZEN_POOL_RUNTIME_'):
        c.pair.predict(c.features,equal_tf=invalid)
    assert c.core.calls==[] and c.pool.calls==0
    assert_pair_caller_and_modes_unchanged(c)


def test_FrozenPair_forward_failure_restores_both_models_and_caller_rng(frozen_pair_case):
    c=frozen_pair_case;c.core.fail='candidate'
    with pytest.raises(RuntimeError,match='SYNTHETIC_FORWARD_FAILURE'):
        c.pair.predict(c.features)
    assert c.core.calls==[('control',False),('candidate',False)] and c.pool.calls==0
    assert_pair_caller_and_modes_unchanged(c)
