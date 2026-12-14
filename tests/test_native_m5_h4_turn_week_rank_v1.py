import json

import numpy as np
import pytest

from gx1.audit import native_m5_h4_turn_week_rank_v1 as rank
from tests.test_native_m5_turn_quiet_readout_score_v1 import _case


def _archive_case():
    template, reference, offsets = _case()
    scorer = rank.turn
    chunks = []
    residuals = []
    rows = len(template["issue_ns"])
    column = rank.TF_INDEX
    tick = scorer.prior.TICK_NS
    for j, month_start in enumerate(rank.later.MONTH_EDGES[:-1]):
        labels = {key: value.copy() for key, value in template.items()}
        time_shift = month_start + 2 * 288 * tick - template["issue_ns"][0]
        row_shift = 1000 * (j + 1)
        labels["issue_ns"] += time_shift
        for key in ("first_event_time_ns", "risk_known_through_ns"):
            value = labels[key]
            value[value >= 0] += time_shift
        for key in ("source_rows", "endpoint_source_rows", "first_event_source_rows"):
            value = labels[key]
            value[value >= 0] += row_shift
        observed = labels["first_event_observed"]
        for i, k in zip(*np.nonzero(observed)):
            labels["first_event_id"][i, k] = str(j).encode() + labels["first_event_id"][i, k]
        # A confirmation at exactly +240 is known for H4. The companion hit
        # at the end of observed risk remains known before the +240 cutoff.
        labels["first_event_time_ns"][6, column] = labels["issue_ns"][6] + rank.LEAD_MINUTES // 5 * tick
        labels["first_event_source_rows"][6, column] = labels["source_rows"][6] + rank.LEAD_MINUTES // 5
        labels["risk_known_through_ns"][0, column] = labels["first_event_time_ns"][0, column]
        chunks.append(labels)
        residuals.append({key: value + 0.15 * j for key, value in offsets.items()})

    cutoff = rank.later.MONTH_EDGES[0]
    reference["fit_axis"] = {"last_target_maturity_ns": cutoff - tick, "fit_cutoff_ns": cutoff}
    labels = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in template}
    eta = {key: np.concatenate([chunk[key] for chunk in residuals]) for key in offsets}
    original = {
        "pooled": scorer.score_targets(labels, reference, eta),
        "months": {name: scorer.score_targets(chunk, reference, z)
                   for name, chunk, z in zip(rank.later.MONTHS, chunks, residuals)},
    }
    return ({key: labels[key] for key in rank.LABEL_KEYS},
            np.repeat(np.arange(1, 6), rows), eta["turn_hazard"][:, column], reference, original)


def test_h4_replays_original_native_archive_then_conditions_without_changing_labels():
    labels, months, eta, reference, original = _archive_case()
    result = rank.evaluate(labels, months, eta, reference, original)
    json.dumps(result, allow_nan=False)
    assert result["archive_checks"] == 270
    assert result["lead_minutes"] == 240 and result["common_maturity_minutes"] == 1440
    assert result["rank"]["objective"] == "H4 first turn within +240 minutes"
    old = original["pooled"]["timeframes"]["H4"]["first_turn"]["native_query"]
    assert result["archived"]["pooled"] == old
    assert old["support"] == {"known_count": 25, "unknown_count": 10, "positive_count": 15, "negative_count": 10,
                              "right_censored_count": 5, "unknown_issue_mode_count": 5}
    assert result["rank"]["unique_positive_events"] == 10
    report = result["rank"]["reports"]
    assert report["issue"]["pooled"]["positive_mass"] == pytest.approx(15.0)
    assert report["equal_positive_event"]["pooled"]["positive_mass"] == pytest.approx(10.0)
    assert all(value["pooled"]["negative_mass"] == pytest.approx(10.0) for value in report.values())
    for stratum, data in result["brier_decomposition"]["2026-03"].items():
        original_native = result["archived"]["monthly"]["2026-03"]
        if stratum != "all":
            original_native = original_native["by_issue_mode"][stratum]
        for arm, parts in data.items():
            assert parts["mean_probability"] - parts["observed_fraction"] == pytest.approx(parts["mean_bias"])
            assert parts["squared_mean_bias"] + parts["centered_error"] == pytest.approx(
                original_native["arms"][arm]["Brier"]
            )


@pytest.mark.parametrize(("failure", "error"), [
    ("wrong_month", "EXACT_COMMON_MATURE_MONTH_AXIS"),
    ("bad_residual", "EXACT_FINITE_H4_TURN_RESIDUAL"),
    ("score_changed", "EXACT_ARCHIVED_ARM:2026-03:UP:candidate"),
    ("event_digest_changed", "EXACT_ARCHIVED_EVENT_UNIVERSE:pooled"),
])
def test_forecast_and_support_replay_are_required_before_local_ranking(failure, error):
    labels, months, eta, reference, original = _archive_case()
    if failure == "wrong_month":
        months[7] = 1
    elif failure == "bad_residual":
        eta[:] = np.nan
    elif failure == "score_changed":
        march = original["months"]["2026-03"]["timeframes"]["H4"]["first_turn"]["native_query"]
        march["by_issue_mode"]["UP"]["arms"]["candidate"]["Brier_sum"] += 0.3
    else:
        target = original["pooled"]["timeframes"]["H4"]["first_turn"]["native_query"]
        target["event_universe"]["unique_event_ids_sha256"] = "0" * 64
    with pytest.raises(ValueError, match=error):
        rank.evaluate(labels, months, eta, reference, original)
