"""Synthetic-only checks for shared-time side accounting."""

import json
import math
import pytest
import torch

from gx1.audit import native_m5_passage_side_metrics_v1 as metrics
from gx1.models import native_m5_first_passage_risk_v1 as risk


def _args(n=6):
    return [
        torch.zeros(n, 287, 4),
        torch.full((n,), 2, dtype=torch.int64),
        torch.ones(n, dtype=torch.int64),
        torch.ones(n, 288, dtype=torch.bool),
        torch.full((4,), -math.log(4.0)),
        torch.ones(n, dtype=torch.int64),
        torch.zeros(8),
    ]


def test_censoring_ties_and_reconstruction():
    args = _args()
    z, e, y, c, prior, last, _ = args
    e[:] = torch.tensor([2, 2, 3, 3, 1, 0])
    y[:] = torch.tensor([1, 2, 3, 1, -1, -1])
    c[5, 0] = False
    last[:] = torch.tensor([1, -1, 2, 0, 1, 1])
    s = metrics.summary(*args)
    json.dumps(s, allow_nan=False)
    assert s["nll"]["cells_by_class"] == [2, 2, 1, 1]
    assert s["nll"]["model"] == s["nll"]["prior"]
    parts = s["nll"]["model"]
    assert parts["prefix_nll_sum"] == pytest.approx(6 * math.log(4))
    assert parts["side_sum"] == pytest.approx(3 * math.log(2))
    assert parts["ambiguity_sum"] == pytest.approx(
        -3 * math.log(2 / 3) - math.log(1 / 3)
    )
    assert parts["timing_sum"] == pytest.approx(
        -4 * math.log(3 / 4) - 2 * math.log(1 / 4)
    )
    ten = s["by_minute"]["10"]
    assert ten["all_valid"] == dict(rows=5, up=0, down=0, ties=5)
    assert ten["ineligible_clock"] == 1
    assert ten["common"]["rows"] == 2 and ten["common"]["accuracy"] == 0
    assert ten["common"]["last_accuracy"] == 1 and ten["common"]["auc"] == 0.5
    assert ten["common"]["rank_spearman"] is None
    assert ten["common"]["brier"] == 0.25
    assert ten["common"]["log_loss"] == pytest.approx(math.log(2))
    assert s["by_minute"]["15"]["known_side"]["rows"] == 3
    assert s["by_minute"]["1440"]["common"]["rows"] == 2


def test_one_sided_calls_can_preserve_ranking_and_recover_endpoints():
    args = _args(4)
    _, e, y, c, _, last, _ = args
    y[:] = torch.tensor([1, 2, 1, 2])
    last[:] = torch.tensor([-1, 1, -1, 1])
    m = risk.SharedTimePassageReadout(1, torch.tensor([3, 5, 4, 1]))
    with torch.no_grad():
        m.bias[1] = 1
        m.bias[6] = 0.5
        m.weight[1, 0] = 0.3
        m.weight[5, 0] = -0.1
        args[0] = m(torch.tensor([[3.0], [1.0], [4.0], [2.0]]))
    args[4], args[6] = m.base_logits, m.bias
    s = metrics.summary(*args)
    check = s["by_minute"]["10"]["common"]
    assert check["up"] == 4 and check["accuracy"] == 0.5
    assert check["auc"] == 1 and check["last_auc"] == 0
    assert check["rank_spearman"] == pytest.approx(2 / math.sqrt(5))
    assert check["prior"]["auc"] == 0.5 and check["prior"]["up"] == 4
    assert s["gaps"]["first"]["hidden_residual"]["mean"] == pytest.approx(
        0.75, abs=1e-6
    )
    late = s["gaps"]["inferred_late"]
    assert late["bias"] == -0.5 and late["full"]["down"] == 4
    assert late["hidden_residual"]["mean"] == pytest.approx(-0.25, abs=1e-6)
    assert s["nll"]["model"]["prefix_nll_per_issue"] == pytest.approx(
        risk.prefix_nll(args[0], e, y, c, nominal_batch_rows=4).item()
    )


def test_chunks_missing_classes_and_closed_clock(monkeypatch):
    monkeypatch.setattr(metrics, "CHUNK", 2)
    args = _args(5)
    args[2][:] = -1
    args[1][:] = 0
    args[3][:, 1] = False
    s = metrics.summary(*args)
    assert s["by_minute"]["10"]["all_valid"]["rows"] == 0
    assert s["by_minute"]["15"]["all_valid"]["rows"] == 5
    assert s["by_minute"]["60"]["known_side"]["log_loss"] is None
    assert s["nll"]["model"]["side_per_directional_hit"] is None
    assert s["nll"]["model"]["prefix_nll_sum"] == 0.0
    json.dumps(s, allow_nan=False)
    args[2][-1] = 1
    args[1][-1] = 3
    s = metrics.summary(*args)
    assert s["by_minute"]["15"]["known_side"]["rows"] == 1
    assert s["by_minute"]["15"]["known_side"]["auc"] is None
    assert s["nll"]["observed_cells"] == 1


def test_bad_logits_and_clock_fail_closed():
    args = _args()
    args[0][0, 0, 2] = float("nan")
    with pytest.raises(ValueError, match="NONFINITE"):
        metrics.summary(*args)
    args = _args()
    args[3][1, 1] = False
    with pytest.raises(ValueError, match="CLOSED_HIT"):
        metrics.summary(*args)


def test_constant_side_ratio_ignores_timing_closed_cells_and_future_changes():
    args = _args(4)
    z, end, y, clock, _, _, _ = args
    y[:] = torch.tensor([1, 2, 1, 2])
    z[:, :, 1] = 0.125
    z[:, :, 0] = torch.tensor([0.65, -0.42, 0.17, 0.8])[:, None]
    z[:, :, 3] = torch.tensor([-0.08, 0.21, -1.6, 0.4])[:, None]
    clock[0, 1] = False
    end[0] = 3
    z[0, 0, 1] = 20.0
    z[1, 11, 1] = 10.0  # first lead after +60
    s = metrics.summary(*args)
    for minute in ("15", "30", "60"):
        report = s["by_minute"][minute]["common"]
        assert report["auc"] == 0.5 and report["rank_spearman"] is None
        assert report["mean_p_up"] == pytest.approx(1 / (1 + math.exp(-0.125)))
    assert s["by_minute"]["240"]["common"]["auc"] < 0.5
    # Preserve a genuine difference much smaller than a naive rounding cutoff.
    z[:, :, 1] = 0.0
    z[::2, :, 1] = 1e-17
    check = metrics.summary(*args)["by_minute"]["60"]["common"]
    assert check["auc"] == 1.0 and check["correct_up"] == 2


def test_explicit_conditional_layout_and_loss_contract():
    from gx1.models import native_m5_first_passage_conditional_v1 as alt

    args = _args(6)
    h = alt.ConditionalPassageReadout(1, torch.tensor([128043, 130279, 130304, 19622]))
    with torch.no_grad():
        h.bias[2] = 0.75
        h.bias[5] = -0.25
        h.weight[2, 0] = 0.5
    args[1][:] = torch.tensor([2, 4, 2, 2, 5, 1])
    args[2][:] = torch.tensor([1, 2, 3, 2, -1, -1])
    args[0], side = h(
        torch.tensor([[1.0], [-1.0], [0.0], [-2.0], [0.4], [0.0]]), with_side=True
    )
    args[4], args[6] = h.base_logits, h.bias
    s = metrics.conditional_summary(*args, side=side)
    assert s["gaps"]["first"]["bias"] == 0.75
    assert s["gaps"]["inferred_late"]["bias"] == -0.25
    assert s["by_minute"]["60"]["common"]["auc"] == 1.0
    loss = alt.prefix_nll(*args[:4], nominal_batch_rows=6)
    assert s["nll"]["model"]["prefix_nll_per_issue"] == pytest.approx(
        loss.item(), abs=1e-13
    )
    with pytest.raises(ValueError, match="READOUT"):
        metrics.summary(*args)
    with pytest.raises(ValueError, match="READOUT"):
        metrics.conditional_summary(*_args(), side=side)
    with pytest.raises(ValueError, match="SIDE_BINDING"):
        metrics.conditional_summary(*args, side=side + 1e-6)
    with pytest.raises(ValueError, match="SIDE_AXIS"):
        metrics.conditional_summary(*args, side=side[:1])
    args[0] = args[0] + 0.5
    with pytest.raises(ValueError, match="NORMALIZED_MASS"):
        metrics.conditional_summary(*args, side=side)
