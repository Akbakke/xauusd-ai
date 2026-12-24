"""Synthetic checks for two inclusive H1 touches and the separately ranked first side."""

import json

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_h1_t75_metrics_v1 as m


def test_complete_touch_losses_and_first_side_ties():
    state = np.arange(-1, 6)
    p = np.array([[2, 2], [3, 1], [1, 3], [2, 2], [1, 3], [3, 3]]) / 4
    y = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [1, 1], [1, 1]])
    logits = np.zeros((7, 2, 2))
    logits[1:, 1] = np.log(p / (1 - p))
    logits[0] = 999
    past = np.array([1, 1, 1, -1, 1, -1, -1])
    out = m.panel(state, logits, [0.5, 0.5], past, np.arange(7))
    assert out["incomplete"] == 1 and set(out["states"].values()) == {1}
    assert out["occurrence"] == dict(up=4, down=4)
    assert (out["n"], out["up"], out["down"]) == (4, 2, 2)
    arm = out["shared"]
    assert (arm["accuracy"], arm["recall_up"], arm["recall_down"]) == (0.75, 0.5, 1)
    assert arm["exclusive"]["accuracy"] == 1
    assert arm["ties"] == 1 and arm["up_bias"] == -0.25
    assert arm["mean_gap_up"] == pytest.approx(0.25)
    assert arm["mean_gap_down"] == pytest.approx(-0.5)
    assert out["control"]["correct"] == 0 and out["control"]["ties"] == 4
    assert out["control"]["auc"] == 0.5
    for i, side in enumerate(m.SIDES):
        actual, prob = y[:, i], p[:, i]
        rec = arm["marginal"][side]
        assert rec["brier"] == pytest.approx(((prob - actual) ** 2).mean())
        assert rec["log_loss"] == pytest.approx(-np.log(np.where(actual, prob, 1 - prob)).mean())
        assert rec["probability_bias"] == pytest.approx((prob - actual).mean())
        ece = sum(abs((prob - actual)[prob == k].sum()) for k in np.unique(prob)) / 6
        assert rec["ece"] == pytest.approx(ece)
        sel = past[1:] == (1 if i == 0 else -1)
        after = out["after"][side]
        assert after["full"] == 3 and after["opposite"] == i + 1
        assert after["brier"]["shared"] == pytest.approx(((p - y)[sel, 1 - i] ** 2).mean())
    naive = ((p.mean(1, keepdims=True) - y) ** 2).mean()
    assert arm["symmetric_brier"] == pytest.approx(naive)
    assert arm["mean_brier"] == pytest.approx(arm["activity"] + arm["direction_error"])
    assert out["delta"]["symmetric"] == pytest.approx(((p - y) ** 2).mean() - naive)
    assert out["delta"]["direction_vs_control"] == pytest.approx(out["delta"]["symmetric"])
    with pytest.raises(ValueError, match="T75_PANEL"):
        m.panel(state, logits.astype("f4"), [0.5, 0.5], past, np.arange(7))


def matched_inputs(monkeypatch):
    arrays, masks, forecasts, targets, moves, priors = {}, {}, {}, {}, {}, {}
    for k, year in enumerate(m.YEARS):
        start = np.array([f"{year}-{month:02d}-10" for month in range(1, 13)], dtype="datetime64[ns]")
        issue = (start.view(np.int64)[:, None] + np.arange(48) * 300_000_000_000).ravel()
        n = len(issue)
        state = np.tile([1, 2, 1, 2], n // 4)
        up = state == 1
        arrays[year] = dict(issue=issue)
        masks[year] = dict(all=np.ones(n, bool), empty=np.zeros(n, bool))
        targets[year] = dict(
            state=state, seen=np.ones((n, 12), bool), first=np.column_stack([up, ~up]).astype(int)
        )
        signal = np.where(up, 1.0, -1.0)
        control = signal / 4
        control[1::4] *= -1
        both = np.column_stack([control, 2 * signal])
        forecasts[year] = np.stack([both, -both], axis=2)
        moves[year] = np.tile([1, 1, -1, -1], n // 4)
        priors[year] = [0.4 + 0.1 * k, 0.6 - 0.1 * k]
    stratified = m.pool.stratified
    monkeypatch.setattr(m.pool, "stratified", lambda issues: stratified(issues, draws=64))
    return arrays, masks, forecasts, targets, moves, priors


def test_matched_years_groups_and_all_six_gates(monkeypatch):
    arrays, masks, forecasts, targets, moves, priors = matched_inputs(monkeypatch)
    out = m.evaluate(arrays, masks, forecasts, targets, moves, priors)
    pages, months, bounds = (out[k] for k in ("pages", "months", "bounds"))
    assert out["decision"]["status"] == "TRAIN_ONLY"
    assert len(months) == 36 and pages["pooled"]["empty"]["n"] == 0
    assert pages["pooled"]["all"]["prior"]["up"] == pytest.approx((0.26 + 0.25 + 0.26) / 3)
    assert m.decision(pages, months, bounds) == json.loads(json.dumps(out["decision"], allow_nan=False))
    for key in m.PRIMARY:
        assert bounds[key]["point"] == pytest.approx(pages["pooled"]["all"]["delta"][key])
        bad = dict(bounds, **{key: dict(upper95=0.0)})
        assert m.decision(pages, months, bad)["status"] == "FAIL"
    # An earlier year is required independently for each difference.
    pages["2022"]["all"]["delta"]["up"] = 0
    pages["2023"]["all"]["delta"]["down"] = 0
    assert m.decision(pages, months, bounds)["status"] == "TRAIN_ONLY"
    pages["2023"]["all"]["delta"]["up"] = 0
    assert m.decision(pages, months, bounds)["stops"] == ["earlier_up"]
    state = targets["2024"]["state"]
    signal = np.where(state == 1, 1.0, -1.0)
    thin = m.panel(state, forecasts["2024"], priors["2024"], signal, np.arange(len(state)) % 13)
    assert thin["supported"] and not thin["after"]["up"]["supported"]
    pages["2024"]["all"] = thin
    assert m.decision(pages, months, bounds)["status"] == "UNRESOLVED"


def test_compare_starts_requires_both_windows_and_more_than_lower_bias(monkeypatch):
    arrays, _, logits, targets, _, _ = matched_inputs(monkeypatch)
    previous = {y: x[:, 0].copy() for y, x in logits.items()}
    for x in logits.values():
        x[:, 0] *= -1  # Separate the new detached arm from the frozen reference.
    good = m.compare_starts(arrays, logits, targets, previous)
    assert good["status"] == "TRAIN_ONLY"
    pages = good["pages"]
    for year in ("pooled", "2024"):
        page = pages[year]
        assert page["accuracy_delta"]["point"] == 0.25
        for rival, keys in (("previous", ["accuracy", "balanced", "bias"]), ("control", ["control_accuracy"])):
            tied = dict(page, **{rival: page["shared"]})
            verdict = m.start_verdict({**pages, year: tied})
            assert verdict["stops"] == [year + "_" + key for key in keys]

    # Every eight rows, one UP and one DOWN tie. One win and one loss cancel.
    logits["2024"][5::8, 1] = logits["2024"][6::8, 1] = 0
    bad = m.compare_starts(arrays, logits, targets, previous)
    assert bad["status"] == "FAIL" and bad["stops"] == ["2024_accuracy", "2024_balanced"]
    page = bad["pages"]["2024"]
    old, new = page["previous"], page["shared"]
    assert new["ties"] == page["n"] // 4
    assert new["up_bias"] == -0.125 and old["up_bias"] == 0.25
    assert new["recall_up"] == new["recall_down"] == 0.75
    assert page["won"] == page["lost"] == page["n"] // 8
    with pytest.raises(ValueError, match="T75_START_AXIS"):
        m.compare_starts(arrays, logits, targets, {**previous, "2024": previous["2024"][:-1]})
