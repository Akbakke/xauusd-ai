"""Synthetic event, comparability and P0 invariants, no historical data."""

import json
import numpy as np
import pytest
import torch

from gx1.audit import native_m5_historical_path_event_gates_v1 as audit
from gx1.models import native_m5_first_hit_opportunity_v1 as forecast

e = audit.event
B = e.hit.TICK_NS


def facts():
    issue = np.array([100, 200, 300, 400], np.int64) * B
    endpoint = issue[:, None] + B * np.arange(1, 289)
    y = np.zeros((4, 288, 7))
    y[:, :, 1] = 0.2
    y[0, 1:, 1] = 0.5
    y[0, 1:, 4] = 0.2
    y[0, 1:, 3] = 0.2
    y[0, 1:, 6] = 0.5
    y[1, 1:, 4] = 0.75
    y[1, 1:, 5:7] = 0.2
    y[2, 0:, 4] = 0.9
    y[2, :, 6] = 0.2
    y[3, 1:, 4] = 0.75
    y[3, 1:, 6] = 0.2
    y[3, 1:] = np.nan
    observed = np.broadcast_to(np.arange(1, 289), endpoint.shape)
    peak = np.broadcast_to(endpoint[:, 0, None, None], (4, 288, 2)).copy()
    peak[0, 1:, 0] = endpoint[0, 1]
    peak[0, 1:, 1] = endpoint[0, 1]
    peak[1, 1:, 1] = endpoint[1, 1]
    return dict(
        issue_ns=issue,
        source_rows=np.arange(4, dtype=np.int64),
        target_atr=y,
        target_mask=np.isfinite(y),
        first_peak_available_ns=peak,
        observed_bars=observed,
        atr_asof_available_ns=issue,
        endpoint_ns=endpoint,
    )


def test_h288_event_counts_ties_and_censoring():
    f = facts()
    labels, ledger = e.classify(f, np.ones((4, 288), bool))
    np.testing.assert_equal(labels["order"][:, 1], [2, 0, 2, -1])
    np.testing.assert_equal(labels["late_down"][:, 1], [1, 1, 0, -1])
    np.testing.assert_equal(labels["late_down"][:, 0], [-1] * 4)
    np.testing.assert_equal(labels["hazard_up"][0, :4], [0, 1, -1, -1])
    np.testing.assert_equal(labels["hazard_down"][3, :3], [0, -1, -1])
    np.testing.assert_equal(ledger["censor_code"][3], [2, 2])
    np.testing.assert_equal(labels["at_hit_up"], [0, -1, -1, -1])
    assert not e.specification()["training_authorized"]


def test_future_input_rejected():
    f = facts()
    f["atr_asof_available_ns"] = f["issue_ns"] + B
    with pytest.raises(ValueError, match="ASOF_ATR"):
        e.classify(f, np.ones((4, 288), bool))


def test_interval_not_point_and_equality_at_threshold():
    a = np.array([0.1, 0.1, 0.5, np.nan])
    b = np.array([0.4, 0.5, 0.6, np.nan])
    np.testing.assert_equal(e.bounds(a, b, np.isfinite(a)), [0, 1, 2, -1])
    with pytest.raises(ValueError, match="ADVERSE_INTERVAL"):
        e.bounds(b, a, np.isfinite(a))


def test_unknown_excludes_loss_without_renormalizing_classes():
    y = np.array([-1, 2, 0, 1])
    p = np.full((4, 3), 1 / 3)
    use, nll, brier = e.conditional_scores(y, p)
    assert (
        use.sum() == 3
        and nll.sum() == pytest.approx(3 * np.log(3))
        and brier.sum() == pytest.approx(2)
    )
    assert nll[0] == brier[0] == 0
    with pytest.raises(ValueError, match="PROBABILITIES"):
        e.conditional_scores(y, p * 0.8)
    with pytest.raises(ValueError, match="CLASS_DOMAIN"):
        e.conditional_scores(y + 1, p)


def test_hazard_mass_conservation_at_closure():
    # Reuse production's numerical kernel with synthetic logits only.
    out = forecast.forecast_summaries(
        torch.zeros(1, 3, 2),
        torch.zeros(1, 3, 2, 2),
        torch.tensor([[True, False, True]]),
    )
    mass = out["event_mass"][0, :, 0]
    assert mass.tolist() == pytest.approx([0.5, 0.0, 0.25])
    assert float(mass.sum() + out["survival_probability"][0, -1, 0]) == pytest.approx(
        1.0
    )


def test_incomplete_or_unmatched_comparison_never_qualifies():
    a = {k: ("a" * 64 if k.endswith("_sha256") else 1) for k in e.COMPARABLE}
    a.update(
        fit_cutoff_ns=20,
        epochs_completed=1,
        optimizer_updates=1,
        batch_visits=1,
        rows_per_partition=[1],
        skipped_unsupported_batches=[],
        timeframes=["M5", "M15", "H1", "H4", "D1"],
        horizons=list(e.HORIZONS),
    )
    assert e.require_matched_training(a, a)["eligible"]
    for field in e.COMPARABLE:
        with pytest.raises(ValueError, match="UNMATCHED"):
            e.require_matched_training(a, {k: v for k, v in a.items() if k != field})
    with pytest.raises(ValueError, match="UNMATCHED"):
        e.require_matched_training(a, {**a, "updates": 3})


def test_positive_absolute_is_insufficient():
    assert not e.net_gate(3.0, 0.0, 4.0, 2.0)["passes"]
    assert not e.net_gate(3.0, 0.0, 2.0, 3.0)["passes"]
    assert e.net_gate(4.0, 0.0, 3.0, 2.0)["passes"]
    with pytest.raises(ValueError, match="COMPARATORS"):
        e.net_gate(4.0, 0.0, np.nan, 2.0)


@pytest.mark.parametrize(
    "vote", [[1, 0, 1, -1, -1, 0, 1], [-1, 1, -1, 1, 1, 0, -1], [0, 1, 0, 1, -1, 0, 0]]
)
def test_counterfactual_uses_original_entry_and_reserves(vote):
    t = B * np.array([1, 2, 4, 5, 6, 7, 8, 9, 10])
    px = np.array([100.0, 100.0, 103.0, 104.0, 105.0, 100.0, 101.0, 99.0, 100.0])
    tape = audit.frozen.Tape(t, px, px + 1, px + 0.2, px + 1.2)
    issue = B * np.arange(1, 8)
    v = np.array(vote, dtype=np.int8)
    scenarios = {
        "test": dict(
            round_trip_execution_cost_bps=4.0, annual_financing_cost_bps=[569.0, 0.0]
        )
    }
    hold = audit.hold_vote(issue, v, tape)
    if vote[0]:
        assert (hold == vote[0]).all()
    else:
        assert not hold[:3].any() and hold[-1] == 1
    bundle = audit.transitions(tape, issue, v, scenarios, 31557600.0)
    sums, _, _, account = audit.frozen.p0_position_ledger(
        issue, v, tape, 0, 11 * B, scenarios, 31557600.0, quote_minutes=5
    )
    assert bundle["changes"] == account["executed_signal_changes"]
    r = bundle["scenarios"]["test"]
    assert r["total"] == pytest.approx(sums["test"]["net_total_bps"])
    assert r["increment_vs_local_hold"] == pytest.approx(r["reversals"] + r["to_flat"])
    json.dumps(bundle, allow_nan=False)


def test_hold_original_basis_on_reversal():
    px = np.array([100.0, 110.0, 120.0])
    tape = audit.frozen.Tape(np.arange(1, 4) * B, px, px, px, px)
    r = audit.transitions(
        tape,
        np.arange(2) * B,
        np.array([1, -1]),
        {
            "free": dict(
                round_trip_execution_cost_bps=0.0, annual_financing_cost_bps=[0.0, 0.0]
            )
        },
        31557600.0,
    )
    assert r["scenarios"]["free"]["reversals"] == pytest.approx(
        -1e4 * 10 / 110 - 1000.0
    )


def test_flat_never_creates_benefit():
    px = np.array([100.0, 111.0])
    tape = audit.frozen.Tape(np.arange(1, 3) * B, px, px, px, px)
    r = audit.transitions(
        tape, np.arange(2) * B, np.array([0, 0]), {"free": {}}, 31557600.0
    )
    assert r["continuations"] == 0 and r["scenarios"]["free"]["total"] == 0
    assert not e.net_gate(0.0, 0.0, 0.0, -5.0)["passes"]


def test_invalid_first_hit_cannot_ignore_earlier_adverse_move():
    f = facts()
    f["target_atr"][1, 1, 5] = 0.0
    with pytest.raises(ValueError, match="EXACT_FIRST_HIT_BOUNDS"):
        e.classify(f, np.ones((4, 288), bool))
