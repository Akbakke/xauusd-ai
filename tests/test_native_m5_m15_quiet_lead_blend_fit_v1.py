import copy
import json

import numpy as np
import pytest
from scipy.special import expit

from gx1.audit import native_m5_m15_quiet_lead_blend_fit_v1 as lead
from tests.test_native_m5_m15_quiet_blend_fit_v1 import _fixture


def test_all_leads_use_exact_parents_and_existing_weights_remain_frozen():
    labels, reference, eta, slope = _fixture()
    band = lead.blend.fit(labels, reference, eta, slope)
    preserved = copy.deepcopy(band)
    fit = lead.fit(labels, reference, eta, slope, band)
    assert band == preserved
    for key, value in preserved.items():
        if key not in ("fit", "schema_version"):
            assert fit[key] == value
    for arm in ("global", "bands"):
        assert fit["fit"][arm] == preserved["fit"][arm]
    assert fit["band_fit_schema_version"] == lead.blend.SCHEMA
    assert len(fit["lead_weights"]) == len(fit["fit"]["leads"]) == 288
    assert fit["lead_weights"][0] == 0.0
    assert fit["fit"]["leads"][0]["status"] == "UNSUPPORTED_NO_KNOWN"
    assert all(w["KKT_certified"] for w in fit["fit"]["leads"])
    assert sum(w["known_cells"] for w in fit["fit"]["leads"]) == fit["fit"]["global"]["known_cells"]
    json.dumps(fit, allow_nan=False)

    level = lead.blend.LEVEL
    _, codes, own_table = level._inputs(labels, reference, eta)
    known = labels["state_activity_known"][:, level.TF_INDEX]
    target = ~labels["state_activity"][:, level.TF_INDEX]
    anchors = np.asarray(slope["anchors"])
    raw = own_table[codes]
    z0 = slope["slopes"]["own_state"] * (raw + np.asarray(slope["offsets"]["own_state"]) - anchors) + anchors
    z1 = slope["slopes"]["native"] * (raw + eta[:, None] + np.asarray(slope["offsets"]["native"]) - anchors) + anchors
    delta = z1 - z0
    for j, (w, proof) in enumerate(zip(fit["lead_weights"], fit["fit"]["leads"])):
        take = known[:, j]
        z = z0[:, j] if w == 0.0 else z1[:, j] if w == 1.0 else z0[:, j] + w * delta[:, j]
        derivative = float(w + np.sum(delta[take, j] * (expit(z[take]) - target[take, j])))
        assert derivative == pytest.approx(proof["gradient"], abs=1e-13)
        assert proof["known_cells"] == int(take.sum())


def test_frozen_parent_geometry_and_band_certificates_are_fail_closed():
    labels, reference, eta, slope = _fixture()
    band = lead.blend.fit(labels, reference, eta, slope)
    bad = copy.deepcopy(band)
    bad["anchors"][2] += 0.125
    with pytest.raises(ValueError, match="EXACT_FROZEN_BAND_PARENT"):
        lead.fit(labels, reference, eta, slope, bad)
    bad = copy.deepcopy(band)
    bad["band_ends"][1] = 20
    with pytest.raises(ValueError, match="EXACT_CANONICAL_BANDS"):
        lead.fit(labels, reference, eta, slope, bad)
    bad = copy.deepcopy(band)
    bad["fit"]["bands"][1]["known_cells"] += 1
    with pytest.raises(ValueError, match="EXACT_FROZEN_KKT_WITNESS"):
        lead.fit(labels, reference, eta, slope, bad)
    bad = copy.deepcopy(band)
    bad["global_weight"] = 0.5 if bad["global_weight"] != 0.5 else 0.6
    with pytest.raises(ValueError, match="EXACT_FROZEN_KKT_WITNESS"):
        lead.fit(labels, reference, eta, slope, bad)
