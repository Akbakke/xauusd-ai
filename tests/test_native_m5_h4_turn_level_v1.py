import copy
import json

import numpy as np
import pytest

from gx1.audit import native_m5_h4_turn_level_v1 as level
from tests.test_native_m5_turn_quiet_readout_score_v1 import _case


def _slice(date, offset):
    labels, reference, eta = _case()
    desired = int(np.datetime64(date, "ns").astype(np.int64))
    delta = desired - labels["issue_ns"][0]
    labels["issue_ns"] += delta
    for key in ("first_event_time_ns", "risk_known_through_ns"):
        values = labels[key]
        values[values >= 0] += delta
    for key in ("source_rows", "endpoint_source_rows", "first_event_source_rows"):
        values = labels[key]
        values[values >= 0] += offset
    for i, j in zip(*np.nonzero(labels["first_event_observed"])):
        labels["first_event_id"][i, j] = str(offset).encode() + labels["first_event_id"][i, j]

    tf = level.replay.TF_INDEX
    # Keep both fitted arms informative and overlapping, including cases
    # in which a negative example scores above a positive one.
    values = reference["turn_hazard"]["by_state"]["logit"][tf]
    for code, raw in ((1, -2.5), (3, -3.4), (4, -3.0)):
        values[code] = [raw] * len(values[code])
    eta["turn_hazard"][:, tf] = np.array([1.6, 2.1, 0.0, 2.5, 9.0, -2.0, 2.5])
    reference["fit_axis"] = {"last_target_maturity_ns": level.FIT_START - level.turn.prior.TICK_NS,
                             "fit_cutoff_ns": level.FIT_START}
    return labels, reference, eta


def _fixture():
    labels, reference, eta = _slice("2025-08-04", 0)
    historical = level.turn.score_targets(labels, reference, eta)
    slot = level.replay.TF_INDEX
    case = ({key: labels[key] for key in level.LABEL_KEYS}, eta["turn_hazard"][:, slot], reference, historical)
    blocks = [_slice(f"{month}-05", 1000 * (j + 1)) for j, month in enumerate(level.later.MONTHS)]
    joined = {key: np.concatenate([block[0][key] for block in blocks]) for key in labels}
    later_eta = {key: np.concatenate([block[2][key] for block in blocks]) for key in eta}
    archived = {"pooled": level.turn.score_targets(joined, reference, later_eta),
                "months": {month: level.turn.score_targets(block[0], reference, block[2])
                           for month, block in zip(level.later.MONTHS, blocks)}}
    months = np.repeat(np.arange(1, 6), len(labels["issue_ns"]))
    return case, ({key: joined[key] for key in level.LABEL_KEYS}, months, later_eta["turn_hazard"][:, slot],
                  reference, archived)


def test_same_2025_vintage_fit_then_later_score_without_refit(monkeypatch):
    historical, future = _fixture()
    frozen = level.fit_2025(*historical)
    assert frozen["archive_checks"] == 45
    assert frozen["fit_axis"]["rows"] == 7
    assert frozen["fit"]["support"]["known_count"] == 5
    for arm in level.RAW_ARMS:
        fitted = frozen["maps"][arm]
        assert fitted[level.affine.AFFINE]["slope_on_raw_logit"] > 0.0
        assert fitted["fit_NLL"][level.affine.AFFINE] <= fitted["fit_NLL"][level.affine.LEVEL]
        assert frozen["fit"]["arms"][f"{arm}_affine"]["mean_probability"] == pytest.approx(3 / 5)
    assert frozen["fit_axis"]["known_mask_sha256"] != frozen["fit_axis"]["hit_mask_sha256"]

    def forbidden(*_args, **_kwargs):
        pytest.fail("Later scoring attempted to fit a map")

    monkeypatch.setattr(level.affine, "_fit", forbidden)
    monkeypatch.setattr(level.affine, "_intercept", forbidden)
    labels, months, eta, reference, archive = future
    result = level.score_later(labels, months, eta, reference, frozen, archive)
    json.dumps(result, allow_nan=False)
    assert result["archive_checks"] == 270
    assert result["fit_sha256"] == frozen["fit_sha256"]
    all_rows = result["pooled"]
    assert all_rows["support"]["unknown_issue_mode_count"] == 5
    assert all_rows["support"]["right_censored_count"] == 5
    assert all_rows["support"]["positive_count"] == 15
    raw = archive["pooled"]["timeframes"]["H4"]["first_turn"]["native_query"]
    for key in (*level.PROPER, *level.RANK):
        assert all_rows["arms"]["candidate"][key] == raw["arms"]["candidate"][key]
    for arm in ("candidate", "own_state"):
        for name in ("affine", "intercept"):
            assert all_rows["rank_parity"][arm][name]["exact_rank_metrics"]
            assert all_rows["rank_parity"][arm][name]["merged_adjacent_score_boundaries"] == 0
    assert set(result["decision"]["references"]) == set(level.REFERENCES)


def test_calibration_rejects_stale_hash_and_historical_archive_drift():
    historical, future = _fixture()
    labels, months, eta, reference, archive = future
    frozen = level.fit_2025(*historical)
    tampered = copy.deepcopy(frozen)
    tampered["maps"]["candidate"][level.affine.AFFINE]["intercept"] += 0.25
    with pytest.raises(ValueError, match="EXACT_FROZEN_H4_MAP"):
        level.score_later(labels, months, eta, reference, tampered, archive)
    historic_labels, historic_eta, historic_reference, historic_archive = historical
    historic_archive["timeframes"]["H4"]["first_turn"]["native_query"]["arms"]["candidate"]["NLL_sum"] += 1
    with pytest.raises(ValueError, match="EXACT_ARCHIVED_ARM:2025:all:candidate"):
        level.fit_2025(historic_labels, historic_eta, historic_reference, historic_archive)


def test_oof_input_must_precede_full_target_maturity_boundary():
    historical, _ = _fixture()
    labels, eta, reference, archive = historical
    labels["issue_ns"][-1] = level.FIT_STOP - level.MATURITY_NS
    with pytest.raises(ValueError, match="EXACT_MATURE_2025_OOF_AXIS"):
        level.fit_2025(labels, eta, reference, archive)
