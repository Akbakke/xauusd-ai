import numpy as np
import pytest
from scipy.special import expit

from gx1.audit import native_m5_five_side_prior_level_v1 as level


@pytest.mark.parametrize("probability", [0.001, 0.51, 0.999])
def test_prior_level_translates_without_changing_order_or_inputs(probability):
    logits = np.array([3.0, -9.0, -9.0, 0.0, 21.0])
    original = logits.copy()
    offset = level.prior_level(logits, probability)
    adjusted = logits + offset
    assert expit(adjusted).mean() == pytest.approx(probability, abs=1e-12)
    np.testing.assert_array_equal(logits, original)
    np.testing.assert_array_equal(np.argsort(adjusted), np.argsort(logits))
    assert adjusted[1] == adjusted[2]


def test_prior_level_accepts_constant_and_rejects_nonfinite_logits():
    logits = np.full(4, -3.0)
    assert level.prior_level(logits, 0.5) == pytest.approx(3.0, abs=1e-12)
    with pytest.raises(ValueError, match="FINITE_PRIOR_AND_LOGITS"):
        level.prior_level(np.array([np.nan]), 0.5)
