from copy import deepcopy

import numpy as np
import pytest
from scipy.special import expit, logit

from gx1.audit import native_m5_h4_state_level_v1 as level


def _fit_vectors():
    base = level.base
    start, _ = base.links._axis(int(base.FOLD))
    issue = start + np.arange(12, dtype=np.int64) * base.TICK_NS
    z = np.asarray([-0.5, 0.4, -0.2, 0.9, -0.9, 0.1, 1.0, -0.3, 0.3, 0.2, 0.6, -0.6])
    up = np.asarray([False, True, False, False, True, False, True, True, True, False, False, False])
    codes = np.repeat(np.array([0, 1, 3, 4], dtype=np.int8), 3)
    return issue, z, up, codes


def test_nested_maps_match_archived_global_and_certify_one_class_states():
    issue, z, up, codes = _fit_vectors()
    fitted = level.fit_state_levels(issue, z, up, codes)
    assert fitted["converged"] is True and fitted["scalar_roots_fit"] == 4
    common = level.base._intercept(z, up, float(logit(up.mean())))
    assert fitted[level.GLOBAL]["intercept"] == common
    assert fitted[level.STATE]["UNKNOWN"]["fallback"] == "UNKNOWN"
    assert fitted[level.STATE]["ACTIVE_SIDE_UNKNOWN"]["fallback"] == "ABSENT"
    assert fitted[level.STATE]["DOWN"]["increment"] > 0.0
    assert fitted[level.STATE]["UP"]["increment"] < 0.0
    for code, name in enumerate(level.STATES):
        proof = fitted[level.STATE][name]
        if not proof["root_fit"]:
            assert proof["increment"] == 0.0
            continue
        selected = codes == code
        delta = proof["increment"]
        gradient = (expit(z[selected] + common + delta) - up[selected]).sum() + expit(delta) - 0.5
        assert abs(gradient) / (selected.sum() + 1) <= level.base.GRAD_TOL
        assert proof["state_NLL"] < proof["global_NLL"]

    adjusted = level.apply_state_levels(z, codes, fitted)
    np.testing.assert_array_equal(adjusted[level.GLOBAL], z + common)
    assert level.rank_witness(z, adjusted[level.STATE], codes) == {
        "within_state_order_reversals": 0, "new_adjacent_ties": 0,
    }
    test_z = np.array([0.14, -0.91])
    fallback = level.apply_state_levels(test_z, np.array([0, 2], dtype=np.int64), fitted)
    np.testing.assert_array_equal(fallback[level.STATE], fallback[level.GLOBAL])


def test_nearby_f64_scores_report_roundoff_tie_without_inventing_slope():
    raw = np.array([0.0, np.nextafter(0.0, 1.0), -0.5, -0.4])
    codes = np.array([0, 0, 1, 1], dtype=np.int8)
    shifted = raw + np.array([1.0, 1.0, -1.0, -1.0])
    assert level.rank_witness(raw, shifted, codes) == {
        "within_state_order_reversals": 0, "new_adjacent_ties": 1,
    }
    with pytest.raises(ValueError, match="WITHIN_STATE_RANK_OR_EXACT_TIES_CHANGED"):
        level.rank_witness(raw, shifted[[0, 1, 3, 2]], codes)


def test_fail_closed_on_maturity_range_and_changed_frozen_map():
    issue, z, up, codes = _fit_vectors()
    _, stop = level.base.links._axis(int(level.base.FOLD))
    mature_boundary = issue.copy()
    mature_boundary[-1] = stop - level.base.links.PURGE_NS
    with pytest.raises(ValueError, match="MATURE_OUT_OF_SAMPLE_2025_ROWS"):
        level.fit_state_levels(mature_boundary, z, up, codes)
    with pytest.raises(ValueError, match="EXACT_CAUSAL_OWN_STATE_AXIS"):
        level.fit_state_levels(issue, z, up, codes + len(level.STATES))

    fitted = level.fit_state_levels(issue, z, up, codes)
    edited = deepcopy(fitted)
    edited[level.STATE]["DOWN"]["increment"] -= 0.02
    with pytest.raises(ValueError, match="BOUND_CONVERGED_2025_MAP"):
        level.apply_state_levels(z, codes, edited)
