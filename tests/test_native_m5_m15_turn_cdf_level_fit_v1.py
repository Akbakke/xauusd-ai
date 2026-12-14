import json

import numpy as np
import pytest

from gx1.audit import native_m5_m15_turn_cdf_level_fit_v1 as cdf
from tests.test_native_m5_m15_turn_hazard_level_fit_v1 import _fixture


def _canonical_pairs(labels, reference, eta):
    score = cdf.hazard.score
    issue = labels["issue_ns"]
    mode, observed, event, _, through = score._event_vector(labels, cdf.TF_INDEX, issue)
    known, hit = score._first_turn_known(issue[:, None], score.LEADS_NS, mode[:, None],
                                         observed[:, None], event[:, None], through[:, None])
    states = score.prior.own_state(labels, cdf.TF_INDEX)
    base = np.asarray(reference["turn_hazard"]["by_state"]["logit"])[cdf.TF_INDEX]
    up = labels["current_up"][:, cdf.TF_INDEX]
    groups = {"shared": mode, "UP": mode & up, "DOWN": mode & ~up, "UNKNOWN": ~mode}

    def direct(arm, group, shift):
        z = score.loss.turn_curve_logits((eta if arm == "native" else np.zeros_like(eta)) + shift, states, base)
        use = known & groups[group][:, None]
        return score.existing._binary(z[use], hit[use])["NLL_sum"]
    return known, hit, groups, direct


def test_full_domain_compressed_objective_replays_canonical_scored_pairs(monkeypatch):
    labels, reference, eta = _fixture()
    monkeypatch.setattr(cdf, "ROW_CHUNK", 1)
    monkeypatch.setattr(cdf, "PAIR_CHUNK", 17)
    fitted = cdf.fit(labels, reference, eta)
    json.dumps(fitted, allow_nan=False)
    known, hit, groups, direct = _canonical_pairs(labels, reference, eta)
    assert known[0, -1] and hit[0, -1]  # An early event survives censoring in the label mask.
    for group, rows in groups.items():
        selected = known & rows[:, None]
        s = fitted["support"][group]
        assert s["known_pairs"] == int(selected.sum())
        assert s["positive_pairs"] == int((selected & hit).sum())
        assert s["negative_pairs"] == int((selected & ~hit).sum())
        assert s["right_censored_pairs"] + s["unknown_issue_mode_pairs"] == s["unknown_pairs"]
    assert fitted["support"]["UNKNOWN"]["unknown_issue_mode_pairs"] == len(cdf.HORIZONS)
    assert fitted["unknown_start_fitted"] is False
    for arm in cdf.ARMS:
        for group in cdf.MODES:
            b = fitted["shifts"][arm][group]
            witness = fitted["fit"][arm][group]
            assert witness["converged"] and witness["gradient_abs_sum"] <= witness["gradient_tolerance"]
            assert witness["raw_NLL_sum"] == pytest.approx(direct(arm, group, 0.0), rel=1e-12, abs=1e-12)
            assert witness["calibrated_NLL_sum"] == pytest.approx(direct(arm, group, b), rel=1e-12, abs=1e-12)
            assert witness["calibrated_NLL_sum"] + witness["penalty"] <= witness["raw_NLL_sum"]
            h = 1e-5
            derivative = (direct(arm, group, b + h) - direct(arm, group, b - h)) / (2.0 * h) + b
            assert abs(derivative) < 1e-7

    changed = eta.copy()
    changed[groups["UNKNOWN"]] = 1000.0
    assert cdf.fit(labels, reference, changed)["shifts"] == fitted["shifts"]


def test_cdf_shift_does_not_reuse_hazard_risk_optimum():
    labels, reference, eta = _fixture()
    result = cdf.fit(labels, reference, eta)
    hazard = cdf.hazard.fit(labels, reference, eta)
    _, _, _, direct = _canonical_pairs(labels, reference, eta)
    for arm in cdf.ARMS:
        b_cdf = result["shifts"][arm]["shared"]
        b_hazard = hazard["shifts"][arm]["shared"]
        assert abs(b_cdf - b_hazard) > 1e-3
        assert direct(arm, "shared", b_cdf) + 0.5 * b_cdf * b_cdf < direct(arm, "shared", b_hazard) + 0.5 * b_hazard * b_hazard


def test_empty_or_one_class_endpoint_support_returns_neutral():
    labels, reference, eta = _fixture()
    for name in ("first_event_time_ns", "first_event_source_rows"):
        labels[name][6] = -1
    labels["first_event_observed"][6] = False
    labels["first_event_id"][6] = b""
    one_class = cdf.fit(labels, reference, eta)
    assert one_class["fit"]["native"]["DOWN"]["status"] == "UNSUPPORTED_ONE_CLASS"
    assert one_class["shifts"]["native"]["DOWN"] == 0.0
    down = labels["issue_direction_known"][:, cdf.TF_INDEX] & ~labels["current_up"][:, cdf.TF_INDEX]
    labels["risk_known_through_ns"][down] = labels["issue_ns"][down, None]
    none = cdf.fit(labels, reference, eta)
    assert none["support"]["DOWN"]["known_pairs"] == 0
    assert none["fit"]["own_state"]["DOWN"]["status"] == "UNSUPPORTED_NO_EXPOSURE"
    assert none["fit"]["own_state"]["DOWN"]["raw_NLL_sum"] is None
