from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from gx1.audit import native_m5_price_fact_frozen_side_readout_v1 as readout
from gx1.audit import native_m5_price_fact_order_scores_v1 as scores
from gx1.contracts import native_m5_price_fact_targets_v1 as targets


class Backbone(nn.Module):
    def forward(self, x):
        return {"entry_q_timeframe_hidden": x}


@pytest.mark.parametrize("mutate", [False, True])
def test_up_capture_is_passive_and_checks_exact_bits(mutate):
    model = nn.Module()
    model.backbone = Backbone()
    head = nn.Linear(4, len(targets.PRICE_FACT_HORIZONS))
    model.readout = SimpleNamespace(price_fact_heads={scores.UP: head})
    x = torch.zeros(3, 2, 4, dtype=torch.float32)
    values = x[:, 0].clone()
    if mutate:
        values[0, 0] = -0.0

    if mutate:
        with pytest.raises(ValueError, match="EXACT_M5_UP_INPUT"):
            with readout.capture_up_input(model, 3, verify_backbone=True):
                model.backbone(x)
                head(values)
    else:
        expected = head(values)
        with readout.capture_up_input(model, 3, verify_backbone=True) as observed:
            actual = head(model.backbone(x)["entry_q_timeframe_hidden"][:, 0])
        assert torch.equal(actual, expected)
        assert torch.equal(observed["hidden"], values)
    assert not head._forward_pre_hooks and not model.backbone._forward_hooks


def test_up_capture_rejects_missing_or_repeated_head_call():
    head = nn.Linear(2, 3)
    model = SimpleNamespace(readout=SimpleNamespace(price_fact_heads={scores.UP: head}))
    with pytest.raises(ValueError, match="MISSING_UP_INPUT"):
        with readout.capture_up_input(model, 1):
            pass
    with pytest.raises(ValueError, match="ONE_UP_CALL"):
        with readout.capture_up_input(model, 1):
            value = torch.zeros(1, 2)
            head(value)
            head(value)
    assert not head._forward_pre_hooks


def _make_batch(rng, n, upper, first_source):
    hidden = rng.normal(size=(n, 128)).astype(np.float32)
    delta = rng.normal(size=(n, len(targets.PRICE_FACT_HORIZONS)))
    delta[:, readout.LEAD_COLUMNS] = hidden[:, :len(readout.LEAD_COLUMNS)]
    delta[rng.random(delta.shape) < .08] = 0
    delta[rng.random(delta.shape) < .10] = np.nan
    truth = {"issue_ns": upper - (n + 288 - np.arange(n, dtype=np.int64)) * targets.TICK_NS,
             "source_rows": np.arange(first_source, first_source + n, dtype=np.int64),
             "issue_close_price": np.full(n, 2000., dtype=np.float64),
             "net_change_bps": delta, "net_price_known": np.isfinite(delta)}
    axes = {key: truth[key] for key in scores.AXES}
    original = {**axes, scores.NONZERO: np.full(delta.shape, 1.4, np.float32),
                scores.UP: np.zeros(delta.shape, np.float32)}
    return truth, {**axes, "hidden": hidden}, original


def _stats(truth):
    net, known = truth["net_change_bps"], truth["net_price_known"]
    classes = np.column_stack([(known & comparison).sum(axis=0) for comparison in (net < 0, net == 0, net > 0)])
    neg, zero, pos = classes.T
    return targets._seal({"schema_version": targets.PRICE_FACT_SCHEMA + "_FIT_statistics",
                          "fit_cutoff_ns": readout.june.TRAIN_UPPER_NS, "rows": len(net),
                          **{key + "_sha256": sha256(truth[key].tobytes()).hexdigest() for key in scores.AXES},
                          "mean_bps_float64": np.nanmean(net, axis=0).tolist(),
                          "prior_probability_float64": {
                              scores.NONZERO: ((neg + pos + 1) / (neg + zero + pos + 2)).tolist(),
                              scores.UP: ((pos + 1) / (pos + neg + 2)).tolist(),
                          }})


def test_frozen_fit_scores_only_the_selected_mature_leads(monkeypatch):
    rng = np.random.default_rng(9)
    fit, hidden, _ = _make_batch(rng, 768, readout.june.TRAIN_UPPER_NS, 10)
    dev, later_hidden, original = _make_batch(rng, 384, readout.june.UPPER_NS, 10_000)
    stats = _stats(fit)
    fitted = readout.fit_side(hidden, fit, stats)
    assert list(fitted["fit"]["fit"]["heads"]) == list(map(str, readout.LEAD_MINUTES))
    original_before = original[scores.UP].copy(), original[scores.NONZERO].copy()
    true_score = scores.score_price_arm
    seen = []

    def track(*args, **kwargs):
        seen.append(args[2])
        return true_score(*args, **kwargs)

    def forbid(*args, **kwargs):
        pytest.fail("Frozen score called an optimizer")

    monkeypatch.setattr(readout.residual, "_fit", forbid)
    monkeypatch.setattr(scores, "score_price_arm", track)
    result = readout.score_side(fitted, later_hidden, dev, original, stats)
    assert len(seen) == 4 and seen[1][scores.NONZERO] is seen[2][scores.NONZERO] is original[scores.NONZERO]
    untouched = [i for i in range(len(targets.PRICE_FACT_HORIZONS)) if i not in readout.LEAD_COLUMNS]
    assert np.array_equal(seen[2][scores.UP][:, untouched], original_before[0][:, untouched])
    assert np.array_equal(original[scores.UP], original_before[0])
    assert np.array_equal(original[scores.NONZERO], original_before[1])
    k = dev["net_price_known"][:, readout.LEAD_COLUMNS]
    assert all(arm["known"] == k.sum() and arm["unknown"] == k.size - k.sum() for arm in result.values())
    assert result["side_readout"]["pair_weighted_UP_AUC"] > result["original"]["pair_weighted_UP_AUC"] == .5
    assert result["side_readout"]["NLL"] < result["original"]["NLL"]
    with pytest.raises(ValueError, match="MATCHED_CAPTURE_AXES"):
        readout.score_side(fitted, {**later_hidden, "source_rows": dev["source_rows"] + 1}, dev, original, stats)
    with pytest.raises(ValueError, match="EXACT_FROZEN_SIDE_FIT"):
        readout.score_side({**fitted, "lead_minutes": [5]}, later_hidden, dev, original, stats)


def test_selected_leads_use_selected_score_denominators():
    rng = np.random.default_rng(11)
    truth, _, original = _make_batch(rng, 24, readout.june.UPPER_NS, 100)
    candidate = {**original, scores.UP: original[scores.UP].copy()}
    candidate[scores.UP][:, readout.LEAD_COLUMNS] = 2.0
    full = scores.score_price_arm(truth, None, original)
    full_candidate = scores.score_price_arm(truth, None, candidate)
    selected = scores.score_price_arm(truth, None, original, lead_minutes=readout.LEAD_MINUTES)
    selected_candidate = scores.score_price_arm(truth, None, candidate, lead_minutes=readout.LEAD_MINUTES)
    assert 0 < selected["known"] < full["known"]
    assert selected["per_lead"] == {str(h): full["per_lead"][str(h)] for h in readout.LEAD_MINUTES}
    for metric in ("NLL", "Brier"):
        assert (full_candidate[metric] - full[metric]) * full["known"] == pytest.approx(
            (selected_candidate[metric] - selected[metric]) * selected["known"])
    for leads in ((15, 5), (5, 5), (5, 7), (5, True), ()):
        with pytest.raises(ValueError, match="ORDERED_PRICE_LEADS"):
            scores.score_price_arm(truth, None, original, lead_minutes=leads)
