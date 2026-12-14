import copy
import json

import numpy as np
import pytest
from scipy.special import expit

from gx1.audit import native_m5_m15_quiet_blend_fit_v1 as blend


def test_global_weight_kkt_at_interior_bounds_flat_and_absent_support():
    for count, change, expected in ((8, -0.2, "INTERIOR"), (10, -0.5, "UPPER_BOUNDARY"),
                                    (8, 0.5, "LOWER_BOUNDARY"), (8, 0.0, "FLAT_ZERO_WEIGHT"),
                                    (0, 0.0, "UNSUPPORTED_NO_KNOWN")):
        own, native = np.zeros(count), np.full(count, change)
        w, cert = blend._weight(own, native)
        assert cert["status"] == expected and cert["KKT_certified"]
        assert cert["KKT_residual"] <= cert["KKT_tolerance"]
        assert cert["known_cells"] == count
        if count:
            assert cert["blend_NLL_sum"] + cert["penalty"] <= min(
                cert["own_state_NLL_sum"], cert["native_NLL_sum"] + 0.5
            ) + 1e-12
        if expected == "INTERIOR":
            assert 0.0 < w < 1.0
            assert abs(w + count * change * expit(w * change)) <= cert["KKT_tolerance"]
        else:
            assert w == (1.0 if expected == "UPPER_BOUNDARY" else 0.0)


def test_exact_parent_logits_at_each_selected_endpoint():
    own = np.array([1e16, -0.0])
    native = np.array([1.0, 0.0])
    difference = native - own
    assert (own + difference)[0] != native[0]
    assert blend._mix(own, native, difference, 0.0) is own
    assert blend._mix(own, native, difference, 1.0) is native


def _fixture():
    level, score = blend.LEVEL, blend.LEVEL.score
    n = 6
    labels = {key: np.zeros(score.targets._direction_path_shape(key, n), score.targets.DIRECTION_PATH_ARRAY_DTYPES[key])
              for key in level.SCORE_KEYS}
    labels["issue_ns"] = level.FIT_START_NS + score.prior.TICK_NS * np.arange(n, dtype=np.int64)
    labels["source_rows"] = np.arange(50, 50 + n, dtype=np.int64)
    labels["endpoint_source_rows"][:] = labels["source_rows"][:, None] + np.arange(1, len(level.HORIZONS) + 1)
    labels["current_activity_known"][:] = True
    labels["current_activity"][:] = True
    labels["current_direction_known"][:] = True
    labels["current_up"][:3] = True
    labels["state_activity_known"][:] = True
    labels["state_activity"][3:] = True
    labels["state_activity_known"][:, :, 0] = False
    labels["state_activity"][:, :, 0] = False
    labels["state_activity_known"][0, :, 1] = False
    shape = (len(score.TIMEFRAMES), len(score.prior.STATE_AXIS), len(level.HORIZONS))
    table = np.zeros(shape)
    table[:, score.prior.STATE_AXIS.index("UP")] = 0.7
    table[:, score.prior.STATE_AXIS.index("DOWN")] = -0.5
    reference = {"fit_axis": {"fit_cutoff_ns": level.FIT_START_NS, "last_target_maturity_ns": level.FIT_START_NS - 1},
                 "timeframes": score.TIMEFRAMES, "horizons_minutes": level.HORIZONS, "state_axis": score.prior.STATE_AXIS,
                 "quiet": {"by_state": {"logit": table}}}
    eta = np.array([0.6, 0.3, 0.4, -0.2, -0.4, -0.3])
    offsets = level.fit(labels, reference, eta)
    return labels, reference, eta, blend.slope.fit(labels, reference, eta, offsets)


def test_frozen_parents_replay_exact_support_and_fixed_inclusive_bands():
    labels, reference, eta, previous = _fixture()
    original = copy.deepcopy(previous)
    fitted = blend.fit(labels, reference, eta, previous)
    assert previous == original
    for key in ("offsets", "support", "anchors", "slopes", "issue_ns_sha256", "source_rows_sha256"):
        assert fitted[key] == original[key]
    assert fitted["band_ends"] == [5, 15, 60, 240, 1440]
    assert fitted["band_weights"][0] == 0.0
    assert fitted["fit"]["bands"][0]["status"] == "UNSUPPORTED_NO_KNOWN"
    assert fitted["fit"]["bands"][1]["known_cells"] == 11
    assert fitted["fit"]["global"]["known_cells"] == sum(c["known_cells"] for c in fitted["fit"]["bands"])
    json.dumps(fitted, allow_nan=False)


def test_parent_axis_and_counts_and_anchors_fail_closed():
    labels, reference, eta, previous = _fixture()
    changed = copy.deepcopy(previous)
    changed["issue_ns_sha256"] = "bad"
    with pytest.raises(ValueError, match="EXACT_FROZEN_SLOPE_AXIS"):
        blend.fit(labels, reference, eta, changed)
    changed = copy.deepcopy(previous)
    changed["anchors"][1] += 0.01
    with pytest.raises(ValueError, match="EXACT_SLOPE_ANCHORS"):
        blend.fit(labels, reference, eta, changed)
    labels["state_activity_known"][0, blend.LEVEL.TF_INDEX, 0] = True
    with pytest.raises(ValueError, match="FROZEN_SUPPORT_REPLAY:5"):
        blend.fit(labels, reference, eta, previous)
