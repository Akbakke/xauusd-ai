import json

import numpy as np
import pytest
from scipy.special import expit

from gx1.audit import native_m5_m15_quiet_full_lead_fit_v1 as quiet
from tests.test_native_m5_turn_quiet_readout_fit_v1 import _fixture


@pytest.fixture(scope="module")
def case():
    x, rows, labels, _, positive = _fixture()
    other = np.setdiff1d(np.arange(len(quiet.HORIZONS)), quiet.original.QUIET_INDICES)
    labels["state_activity"][:, quiet.M15, other] = np.broadcast_to(
        positive[:, None], (len(rows), len(other)),
    )
    labels["endpoint_source_rows"] = rows[:, None] + np.arange(1, len(quiet.HORIZONS) + 1)
    labels["endpoint_source_rows"][::7, 1] = -1
    labels["state_activity_known"][::7, :, 1] = False
    labels["state_activity"][::7, :, 1] = False
    cutoff = int(labels["issue_ns"][-1]) + (len(quiet.HORIZONS) + 1) * quiet.original.reference_owner.TICK_NS
    reference = quiet.original.reference_owner.fit_reference(labels, cutoff)
    old = quiet.original.fit_prefix(x, rows, labels, reference)
    return x, rows, labels, {"fit": old, "reference": reference, "cutoff_ns": cutoff, "fit_rows": len(rows)}


def test_frozen_anchor_is_replayed_and_all_leads_fit_the_exact_known_pairs(case):
    x, rows, labels, cell = case
    result = quiet.fit(x, rows, labels, cell)
    json.dumps(result, allow_nan=False)
    assert result["converged"] and result["archived_nine_anchor_certificate_reproduced"]
    full = result["diagnostics"]["all_288"]
    anchors = result["diagnostics"]["nine_anchors"]
    assert anchors["support"]["known"] == len(rows) * 9
    mask = labels["state_activity_known"][:, quiet.M15]
    active = labels["state_activity"][:, quiet.M15]
    assert full["support"]["known"] == int(mask.sum()) == len(rows) * 288 - len(rows[::7])
    assert full["support"]["known_by_lead"] == mask.sum(axis=0).tolist()
    assert full["support"]["positive"] == int(np.count_nonzero(mask & ~active))
    assert full["gain_vs_original"]["NLL"] > 0
    assert anchors["gain_vs_original"]["NLL"] < 0

    x_mean, x_scale = (np.asarray(cell["fit"]["prefix"][key]) for key in ("mean", "scale"))
    design = ((x[rows].astype(np.float64) - x_mean) / x_scale).astype(np.float32).astype(np.float64)
    coordinate = np.asarray(result["coefficients"])
    previous = np.asarray(cell["fit"]["coefficients"])[:, quiet.QUIET_COLUMN]
    assert coordinate[0] < 0 < previous[0]
    state = quiet.original.reference_owner.own_state(labels, quiet.M15)
    offset = np.asarray(cell["reference"]["quiet"]["by_state"]["logit"])[quiet.M15, state]
    logits = offset + (design @ coordinate)[:, None]
    truth = ~active
    nll = np.logaddexp(0.0, np.where(truth, -logits, logits))[mask].mean()
    error = np.where(mask, expit(logits) - truth, 0).sum(axis=1)
    gradient = design.T @ error / mask.sum() + coordinate
    assert full["full_lead_fit"]["NLL"] == pytest.approx(nll, abs=1e-14)
    assert full["full_lead_fit"]["normalized_gradient_inf_norm"] == pytest.approx(
        np.abs(gradient).max(), abs=1e-14,
    )


def test_future_endpoint_and_original_certificate_are_required(case):
    x, rows, labels, cell = case
    endpoints = labels["endpoint_source_rows"].copy()
    endpoints[1, 1] = rows[1]
    with pytest.raises(ValueError, match="KNOWN_ACTIVITY_REQUIRES_FUTURE_ENDPOINT"):
        quiet.fit(x, rows, {**labels, "endpoint_source_rows": endpoints}, cell)

    old = cell["fit"]
    heads = old["fit"]["heads"]
    original_anchor = heads["quiet"]["M15"]
    wrong = {**original_anchor, "NLL": original_anchor["NLL"] + 0.001}
    tampered = {**old, "fit": {**old["fit"], "heads": {**heads, "quiet": {**heads["quiet"], "M15": wrong}}}}
    with pytest.raises(ValueError, match="REPRODUCED_ORIGINAL_ANCHOR_CERTIFICATE"):
        quiet.fit(x, rows, labels, {**cell, "fit": tampered})


def test_native_lead_only_replays_anchors_and_certifies_exact_plus15_without_full_scans(case, monkeypatch):
    x, rows, labels, cell = case
    seen = []
    certify = quiet._certify

    def record(design, coefficient, law, known_count, check_time, *, anchor=False):
        seen.append(law[0].shape[1])
        return certify(design, coefficient, law, known_count, check_time, anchor=anchor)

    monkeypatch.setattr(quiet, "_certify", record)
    result = quiet.fit(x, rows, labels, cell, native_lead_only=True)
    json.dumps(result, allow_nan=False)
    assert result["schema_version"] == quiet.NATIVE_LEAD_SCHEMA
    assert result["fitted_lead_minutes"] == [15]
    assert result["converged"] and result["archived_nine_anchor_certificate_reproduced"]
    assert seen == [9, 9, 9, 1, 1, 1]
    assert set(result["diagnostics"]) == {"nine_anchors", "native_lead"}
    query = result["diagnostics"]["native_lead"]
    index = quiet.HORIZONS.index(15)
    known = labels["state_activity_known"][:, quiet.M15, index]
    active = labels["state_activity"][:, quiet.M15, index]
    assert query["support"]["known_by_lead"] == [int(known.sum())]
    assert query["support"]["positive_by_lead"] == [int((known & ~active).sum())]
    assert result["coefficients"][0] > 0

    changed = labels["state_activity"].copy()
    other = np.setdiff1d(np.arange(len(quiet.HORIZONS)), quiet.original.QUIET_INDICES)
    changed[:, quiet.M15, other] = False
    contrast = quiet.fit(x, rows, {**labels, "state_activity": changed}, cell, native_lead_only=True)
    assert contrast["coefficients"] == result["coefficients"]
    assert contrast["diagnostics"] == result["diagnostics"]
