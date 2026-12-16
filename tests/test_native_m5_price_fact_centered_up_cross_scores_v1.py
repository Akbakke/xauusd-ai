"""Synthetic witnesses for common-pair head/representation comparisons."""

import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_centered_up_cross_scores_v1 as work


@pytest.fixture
def crossed(monkeypatch):
    rows = 12
    monkeypatch.setattr(work, "ROWS", rows)
    monday = np.array(["2026-06-01", "2026-06-08"], dtype="datetime64[ns]").astype(np.int64)
    issue = (monday[:, None] + np.arange(6, dtype=np.int64) * work.TICK_NS).ravel()
    axes = {"issue_ns": issue, "source_rows": np.arange(99, 99 + rows, dtype=np.int64)}
    packet = {key: value.copy() for key, value in axes.items()}

    # The four eligible pairs are in two different weeks with two scores per week.
    # Distant levels create different pooled and stratified AUCs. Marked zero
    # and unknown outcomes get large logits but cannot enter either rank class.
    base = np.array([0., 0., 10., 10., -1000., 1000., 100., 100., 110., 110., -1000., 1000.], np.float32)
    changes = {
        "sci_head_sci_hidden": [1., -1., 1., -1.],
        "centered_head_sci_hidden": [1., 1., 1., -1.],
        "sci_head_centered_hidden": [-1., -1., 1., -1.],
        "centered_head_centered_hidden": [0., 1., 1., 0.],
    }
    for arm, change in changes.items():
        logits = base.copy()
        logits[[1, 3, 7, 9]] += change
        packet[arm] = np.tile(logits[:, None], (1, len(work.LEAD_MINUTES)))

    net = np.full((rows, len(work.PRICE_FACT_HORIZONS)), np.nan)
    net[:, work.LEAD_COLUMNS] = np.tile([-2., 3., -2., 3., 0., np.nan], 2)[:, None]
    truth = {**axes, "net_change_bps": net, "net_price_known": np.isfinite(net)}
    persistence = np.tile(np.array([0., 0., 1., 1., 2., 3.] * 2, np.float32)[:, None], (1, len(work.LEAD_MINUTES)))
    return packet, truth, persistence


def test_pair_support_and_crossed_auc_contrasts_are_fixed_per_horizon(crossed):
    packet, truth, persistence = crossed
    for arrays in (packet, truth):
        for array in arrays.values():
            array.flags.writeable = False
    persistence.flags.writeable = False
    result = work.score(packet, truth, persistence)

    assert result["rows"] == 12
    assert result["lead_minutes"] == [5, 15, 60, 240, 1440]
    assert result["test_data_used"] is False and result["fit_calls"] == result["optimizer_updates"] == 0
    for arm in result["per_lead"].values():
        assert arm["support"] == {"DOWN": 4, "UP": 4, "EXACT_ZERO": 2, "UNKNOWN": 2}
        assert arm["pooled"] == {"comparable_pairs": 16, "arms": dict(zip(work.ARMS, (.5, .5625, .4375, .5625)))}
        assert arm["within_week"] == {"comparable_pairs": 8, "arms": dict(zip(work.ARMS, (.5, .625, .375, .625)))}
        assert arm[work.PRIMARY_SUPPORT] == {"comparable_pairs": 4, "arms": dict(zip(work.ARMS, (.5, .75, .25, .75)))}

    primary = result["primary"]
    assert primary["lead_minutes"] == 1440 and primary["comparable_pairs"] == 4
    assert primary["contrasts"] == {
        "head_change_on_sci_hidden": .25,
        "head_change_on_centered_hidden": .5,
        "hidden_change_under_sci_head": -.25,
        "hidden_change_under_centered_head": 0.,
        "interaction": .25,
        "centered_minus_sci": .25,
    }


def test_primary_support_can_be_empty_even_with_pooled_side_pairs(crossed):
    packet, truth, persistence = crossed
    # The last horizon still has both sides, each in its own exact score stratum.
    persistence[:, -1] = np.tile([0., 1., 0., 1., 0., 1.], 2)
    result = work.score(packet, truth, persistence)
    assert result["per_lead"]["1440"]["pooled"]["comparable_pairs"] == 16
    assert result["per_lead"]["1440"]["within_week"]["comparable_pairs"] == 8
    primary = result["primary"]
    assert primary["comparable_pairs"] == 0
    assert all(value is None for value in (*primary["arms"].values(), *primary["contrasts"].values()))
    assert result["per_lead"]["240"][work.PRIMARY_SUPPORT]["comparable_pairs"] == 4


@pytest.mark.parametrize("fault", ["axis", "maturity", "arm_type", "persistence_shape"])
def test_cross_score_rejects_wrong_binding(crossed, fault):
    packet, truth, persistence = crossed
    if fault == "axis":
        packet["source_rows"] += 100
        reason = "MATCHED_AXES"
    elif fault == "maturity":
        for pack in (packet, truth):
            pack["issue_ns"][-1] = work.june.UPPER_NS - work.TICK_NS
        truth["net_change_bps"][-1, 0] = 3.
        truth["net_price_known"][-1, 0] = True
        reason = "PRICE_TRUTH_MATURITY_AND_MASK"
    elif fault == "arm_type":
        key = "centered_head_sci_hidden"
        packet[key] = packet[key].astype(np.float64)
        reason = "F32_LOGITS"
    else:
        persistence = persistence[:, :-1]
        reason = "F32_LOGITS"

    with pytest.raises(ValueError, match="CENTERED_UP_CROSS_SCORE_" + reason):
        work.score(packet, truth, persistence)
