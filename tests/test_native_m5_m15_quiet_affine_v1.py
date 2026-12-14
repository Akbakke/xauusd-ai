import copy

import numpy as np
import pytest

from gx1.audit import native_m5_m15_quiet_affine_v1 as calibration
from gx1.audit import native_m5_m15_quiet_full_lead_run_v1 as incumbent
from gx1.audit import native_m5_m15_quiet_native_lead_score_v1 as structural
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as original
from tests.test_native_m5_turn_quiet_readout_score_v1 import TICK, _case


def _score_case(year, *, reverse=False):
    labels, ref, eta = _case()
    start = int(np.datetime64(f"{year}-01-05", "ns").astype(np.int64))
    cutoff = int(np.datetime64("2025-01-01", "ns").astype(np.int64))
    delta = start - int(labels["issue_ns"][0])
    labels["issue_ns"] += delta
    for key in ("risk_known_through_ns", "first_event_time_ns"):
        values = labels[key]
        present = values >= 0
        values[present] += delta
    ref["fit_axis"] = {"last_target_maturity_ns": cutoff - TICK, "fit_cutoff_ns": cutoff}

    tf, native = calibration.quiet.TF_INDEX, calibration.quiet.NATIVE
    by_state = ref["quiet"]["by_state"]["logit"][tf]
    for state, value in {"QUIET": 1.0, "UP": -2.0, "DOWN": -0.3, "ACTIVE_SIDE_UNKNOWN": 0.4}.items():
        by_state[original.prior.STATE_AXIS.index(state)][native] = value
    labels["state_activity"][:, tf, native] = [False, True, False, False, False, True, True]
    own = np.asarray(by_state)[original.prior.own_state(labels, tf), native]
    residual = -2 * own if reverse else np.array([-0.1, -0.3, 0.1, 0.2, -0.3, 0.2, -0.1])
    anchor = eta["quiet"][:, tf]
    full = np.linspace(-0.5, 0.5, len(own))
    nine = original.score_targets(labels, ref, eta)["timeframes"]["M15"]["QUIET"]
    all_leads = incumbent.compare(labels, ref, anchor, full, nine)
    saved = structural.compare(labels, ref, anchor, full, residual, all_leads)

    width = len(calibration.quiet.HORIZONS)
    offsets = {key: [0.0] * width for key in ("native", "own_state")}
    slope_fit = {"support": {"positive": [4] * width, "negative": [3] * width},
                 "anchors": [float(np.log(5.0) - np.log(4.0))] * width,
                 "slopes": {"native": 0.5, "own_state": 0.6}, "offsets": offsets}
    legacy = calibration.quiet.score_scope(labels, ref, anchor, offsets, slope_fit=slope_fit)
    return labels, ref, residual, saved, legacy


def test_matched_affine_replays_archives_preserves_ranks_and_replaces_only_native_lead():
    labels, ref, residual, archived, _ = _score_case(2025)
    fit = calibration.fit(labels, ref, residual, archived)
    assert fit["known_rows"] == 7 and fit["quiet_rows"] == 4
    for arm in (calibration.ARM, calibration.STATE):
        observed = fit["arms"][arm]
        assert observed["converged"]
        assert observed[calibration.affine.AFFINE]["slope_on_raw_logit"] > 0
        assert observed["mean_probability"][calibration.affine.AFFINE] == pytest.approx(4 / 7, abs=1e-10)
        assert observed["mean_probability"][calibration.affine.LEVEL] == pytest.approx(4 / 7, abs=1e-10)

    labels, _, residual, archived, legacy = _score_case(2026)
    got = calibration.compare(labels, ref, residual, fit, archived, legacy)
    assert got["frozen_287"] == archived["frozen_287"]
    for scope in ("native_query", "native_UP", "native_DOWN", "native_UNKNOWN"):
        info = got["scores"][scope]
        assert info["support"] == archived["scores"][scope]["support"]
        for arm in ("affine_native", calibration.AFFINE_STATE):
            assert got["rank_parity"][scope][arm]["merged_adjacent_score_boundaries"] == 0
            assert got["rank_parity"][scope][arm]["exact_rank_metrics"]
        assert info["references"][calibration.ARM] == archived["scores"][scope]["full_lead"]
        assert "legacy_slope_native" in info["references"]
        assert "legacy_slope_own_state" in info["references"]
    assert got["scores"]["native_UNKNOWN"]["support"]["known_count"] == 1

    for metric in ("NLL_sum", "Brier_sum", "probability_sum"):
        native = got["scores"]["native_query"]
        pooled = got["scores"]["pooled"]
        assert pooled["full_lead"][metric] == pytest.approx(
            archived["frozen_287"]["all_288"][metric] + native["full_lead"][metric]
        )
        assert pooled["references"][calibration.AFFINE_STATE][metric] == pytest.approx(
            pooled["references"][calibration.STATE][metric] - native["references"][calibration.STATE][metric]
            + native["references"][calibration.AFFINE_STATE][metric]
        )
    assert "intercept_only" in got


def test_invalid_archive_or_input_cannot_silently_change_the_fit_and_score_scope():
    labels, ref, residual, archived, _ = _score_case(2025)
    fit = calibration.fit(labels, ref, residual, archived)
    labels, _, residual, archived, legacy = _score_case(2026)
    with pytest.raises(ValueError, match="EXACT_MATURE_2025_OOF_AXIS"):
        calibration.fit(labels, ref, residual, archived)

    invalid = copy.deepcopy(legacy)
    invalid["QUIET"]["native_query"]["by_issue_mode"]["DOWN"]["arms"]["own_state"]["NLL_sum"] += 1
    with pytest.raises(ValueError, match="LEGACY_RAW_ARM:native_DOWN:own_state"):
        calibration.compare(labels, ref, residual, fit, archived, invalid)

    invalid = copy.deepcopy(archived)
    invalid["frozen_287"]["all_288"]["NLL_sum"] += 1
    with pytest.raises(ValueError, match="EXACT_STRUCTURAL_288_REPLAY"):
        calibration.compare(labels, ref, residual, fit, invalid, legacy)

    invalid = copy.deepcopy(fit)
    invalid["arms"][calibration.ARM][calibration.affine.AFFINE]["intercept"] += 1
    with pytest.raises(ValueError, match="EXACT_FROZEN_AFFINE"):
        calibration.compare(labels, ref, residual, invalid, archived, legacy)

    labels["endpoint_source_rows"][0, calibration.quiet.NATIVE] = labels["source_rows"][0]
    with pytest.raises(ValueError, match="EXACT_ACTIVITY_AND_ENDPOINT_SUPPORT"):
        calibration.compare(labels, ref, residual, fit, archived, legacy)


def test_zero_slope_boundary_is_no_qualified_rank_preserving_map():
    labels, ref, residual, archived, _ = _score_case(2025, reverse=True)
    with pytest.raises(ValueError, match="CERTIFIED_POSITIVE_AFFINE:structural_raw"):
        calibration.fit(labels, ref, residual, archived)
