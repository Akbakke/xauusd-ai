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
