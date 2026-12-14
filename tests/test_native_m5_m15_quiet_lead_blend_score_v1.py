import copy
import json

import numpy as np
import pytest

from gx1.audit import native_m5_m15_quiet_offset_score_v1 as scorer
from tests.test_native_m5_m15_quiet_blend_score_v1 import _fit, _gate_reports
from tests.test_native_m5_turn_quiet_readout_score_v1 import _case


def _lead_inputs():
    offsets, slope, band = _fit()
    band.update(schema_version="synthetic_band", timeframe="M15", horizons_minutes=list(scorer.HORIZONS),
                rows=3, first_issue_ns=1, last_issue_ns=3, fit_lower_ns=1, fit_upper_exclusive_ns=4,
                issue_ns_sha256="issue", source_rows_sha256="source")
    lead = {**copy.deepcopy(band), "schema_version": "synthetic_lead", "band_fit_schema_version": band["schema_version"],
            "lead_weights": np.linspace(0.0, 1.0, len(scorer.HORIZONS)).tolist()}
    return offsets, slope, band, lead


def test_lead_replay_preserves_nine_arms_and_uses_full_frozen_lead_vector(monkeypatch):
    labels, reference, eta = _case()
    monkeypatch.setattr(scorer.score.prior, "CHUNK", 2)
    offsets, slope, band, lead = _lead_inputs()
    tilt = eta["quiet"][:, scorer.TF_INDEX]
    old = scorer.score_scope(labels, reference, tilt, offsets, slope_fit=slope, blend_fit=band)
    new = scorer.score_scope(labels, reference, tilt, offsets, slope_fit=slope, blend_fit=band, lead_fit=lead)
    assert scorer.verify_blend_archived(new, old) == 15966
    assert scorer.verify_blend_archived(new, old["QUIET"]) == 15966
    native = new["QUIET"]["native_query"]
    assert native["by_issue_mode"]["UNKNOWN"]["support"]["known_count"] == 1
    assert len(new["QUIET"]["by_lead_minutes"]) == 288
    assert set(native["arms"]) == set(scorer.ALL_LEAD_BLEND_ARMS)
    assert "lead_blend" not in old["QUIET"]["native_query"]["arms"]
    for h, arm in (("5", "slope_own_state"), ("1440", "slope_native")):
        arms = new["QUIET"]["by_lead_minutes"][h]["arms"]
        assert arms["lead_blend"] == arms[arm]

    h, tf = scorer.NATIVE, scorer.TF_INDEX
    states = scorer.score.prior.own_state(labels, tf)
    base = np.asarray(reference["quiet"]["by_state"]["logit"])[tf, states, h]
    anchor = slope["anchors"][h]
    state = slope["slopes"]["own_state"] * (base + offsets["own_state"][h] - anchor) + anchor
    learned = slope["slopes"]["native"] * (base + tilt + offsets["native"][h] - anchor) + anchor
    w = lead["lead_weights"][h]
    mask = labels["state_activity_known"][:, tf, h]
    y = ~labels["state_activity"][:, tf, h]
    expected = scorer.score.existing._binary((state + w * (learned - state))[mask], y[mask])
    assert all(native["arms"]["lead_blend"][key] == value for key, value in expected.items())
    json.dumps(new, allow_nan=False)


def test_lead_fit_rejects_parent_or_geometry_changes():
    labels, reference, eta = _case()
    tilt = eta["quiet"][:, scorer.TF_INDEX]
    offsets, slope, band, lead = _lead_inputs()
    with pytest.raises(ValueError, match="EXACT_LEAD_BLEND_PARENT_AND_AXIS"):
        scorer.score_scope(labels, reference, tilt, offsets, lead_fit=lead)
    for key, value in (("issue_ns_sha256", "another_axis"), ("global_weight", 0.99),
                       ("band_weights", [0.1] * 5), ("band_fit_schema_version", "another_parent")):
        wrong = {**lead, key: value}
        with pytest.raises(ValueError, match="EXACT_LEAD_BLEND_PARENT_AND_AXIS"):
            scorer.score_scope(labels, reference, tilt, offsets, slope_fit=slope, blend_fit=band, lead_fit=wrong)
    wrong = {**lead, "lead_weights": [0.5] * 287 + [1.001]}
    with pytest.raises(ValueError, match="EXACT_CONVEX_LEAD_BLEND_WEIGHTS"):
        scorer.score_scope(labels, reference, tilt, offsets, slope_fit=slope, blend_fit=band, lead_fit=wrong)


def test_archive_native_unknown_rank_and_slope_ties_are_verified():
    labels, reference, eta = _case()
    tilt = eta["quiet"][:, scorer.TF_INDEX]
    offsets, slope, band, lead = _lead_inputs()
    old = scorer.score_scope(labels, reference, tilt, offsets, slope_fit=slope, blend_fit=band)
    current = scorer.score_scope(labels, reference, tilt, offsets, slope_fit=slope, blend_fit=band, lead_fit=lead)
    bad = copy.deepcopy(old)
    bad["QUIET"]["native_query"]["by_issue_mode"]["UNKNOWN"]["arms"]["band_blend"]["AUC"] = -1
    with pytest.raises(ValueError, match="ARCHIVED_BLEND_RANK:native_UNKNOWN"):
        scorer.verify_blend_archived(current, bad)
    diagnostics = old["QUIET"]["native_query"]["slope_rank_parity"]["offset_native"]
    diagnostics["merged_adjacent_score_boundaries"] += 1
    with pytest.raises(ValueError, match="ARCHIVED_BLEND_TIES:native"):
        scorer.verify_blend_archived(current, old)


def test_lead_gate_requires_strict_native_improvement_against_the_band_blend():
    months, pooled = _gate_reports([0.13, 0.13, 0.13, 0.09, 0.09])
    gains = [0.18, 0.18, 0.18, 0.06, 0.06]
    for report, gain in (*zip(months.values(), gains), (pooled, np.mean(gains))):
        groups = [report["QUIET"][scope] for scope in scorer.SCOPES]
        groups.extend(report["QUIET"]["native_query"]["by_issue_mode"].values())
        for group in groups:
            n = group["support"]["known_count"]
            cost = 0.4 - gain
            entry = copy.deepcopy(group["arms"]["band_blend"])
            entry.update(NLL=cost, Brier=cost / 2, NLL_sum=n * cost, Brier_sum=n * cost / 2)
            group["arms"]["lead_blend"] = entry
    gate = scorer.lead_blend_development_gate(months, pooled)
    assert gate["qualified"]
    assert set(gate["proper"]["pooled"]) == set(scorer.ALL_BLEND_ARMS)
    assert gate["proper"]["native_query"]["band_blend"]["months_passed"] == 3
    for report in (*months.values(), pooled):
        native = report["QUIET"]["native_query"]
        native["arms"]["lead_blend"] = copy.deepcopy(native["arms"]["band_blend"])
    gate = scorer.lead_blend_development_gate(months, pooled)
    tied = gate["proper"]["native_query"]["band_blend"]
    assert tied["pooled"]["gain"] == {"NLL": 0.0, "Brier": 0.0}
    assert not tied["pooled"]["pass"] and tied["months_passed"] == 0 and not gate["qualified"]
