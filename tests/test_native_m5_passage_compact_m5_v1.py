"""Toy TRAIN clocks and deterministic CPU layers only. No data or fit."""

import json
import numpy as np
import pytest
import torch
from gx1.audit import native_m5_passage_compact_m5_v1 as m


def tape(start, n):
    idx = np.arange(start, start + n, dtype=np.int64)
    return dict(
        values=np.stack((idx, idx * 2, idx * 3), 1).astype(np.float32),
        source_rows=idx,
        issue_ns=idx * m.a.base.BAR,
    )


def test_earlier_donor_keeps_all_other_columns_across_year_boundary():
    left, right = tape(0, 5000), tape(5000, 4700)
    history, offset, tail = m.donor_history(left, [0, 2], None)
    with pytest.raises(ValueError, match="DRIFT_DONOR"):
        m.exchanged(left, slice(0, 256), [0, 2], history, offset)
    pos = m.exchanged(left, slice(4096, 4352), [0, 2], history, offset)
    assert np.array_equal(pos[:, 0], np.arange(256))
    history, offset, _ = m.donor_history(right, [0, 2], tail)
    full = np.concatenate(
        [m.exchanged(right, sl, [0, 2], history, offset) for sl in m.a.batches(4700)]
    )
    assert np.array_equal(full[:, [0, 2]], tape(904, 4700)["values"][:, [0, 2]])
    assert np.array_equal(full[:, 1], right["values"][:, 1])
    assert np.array_equal(right["values"], tape(5000, 4700)["values"])


@pytest.mark.parametrize("case", ["gap", "backward", "wrong_boundary"])
def test_history_rejects_discontinuity(case):
    prior = tape(0, 4500)
    part = tape(4501 if case == "wrong_boundary" else 4500, 4500)
    if case == "gap":
        part["source_rows"][5] += 1
    if case == "backward":
        part["issue_ns"][5] = part["issue_ns"][4]
    with pytest.raises(ValueError, match="DRIFT_(BOUNDARY|ORDER)"):
        m.donor_history(part, [0], m.donor_history(prior, [0], None)[2])


def test_constant_log_odds_and_closed_risk_steps():
    x = torch.zeros(5, 287, 4)
    x[0, :, 1] = 0.25
    x[1, :, 2] = 0.25
    x[3, 2:, 1] = 0.7
    clock = torch.ones(5, 288, dtype=torch.bool)
    clock[1, 2:6] = False
    clock[3, 1:3] = False
    clock[4, 0] = False
    score, weight = m.score_at_hour(x, clock)
    original = m.dm.issue_scores(x, clock)[0][:, 3]
    assert np.array_equal(score, original, equal_nan=True)
    assert list(score[:3]) == [0.25, -0.25, 0] and np.isnan(score[4])
    assert weight[2].sum().item() == pytest.approx(0.25)
    assert not weight[4].any()


def make_model():
    width = m.a.base.WIDTH
    norm = dict(
        input_mean=np.zeros(width),
        input_scale=np.ones(width),
        range_pairs=np.array([[0, 1]]),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = m.a.CompactPassage(
            norm, torch.tensor([150, 101, 99, 21]), shared_time=True
        )
        with torch.no_grad():
            model.readout.weight.normal_(0, 0.003)
            model.readout.bias.uniform_(-0.01, 0.01)
    return model.eval()


@torch.no_grad()
def test_masked_ranges_and_all_terms_close_at_both_endpoints():
    model = make_model()
    width = m.a.base.WIDTH
    x = torch.linspace(-2, 2, width * 6).view(6, -1)
    x[:, :2] = 0
    x[1:, 0] = 0.25
    x[1:, 1] = 0.5
    c = torch.ones(6, 288, dtype=torch.bool)
    c[0, 2:12] = False
    c[1, 1:11] = False
    z = model(x)
    norm = m.a.base.normalize_compact(
        x, model.input_mean, model.input_scale, model.range_pairs
    )
    layer = model.shared[0](norm)
    score, weight = m.score_at_hour(z, c)
    groups = {"M5": [0, 1], "other": list(range(2, width))}
    parts, terms = m.decompose(model, norm, layer, weight, score, groups)
    assert terms[0, 0] == 0 and norm[1, 0] == 0.5
    assert weight[0, 1] == 0 and weight[1, 1].item() == pytest.approx(
        weight[1, 0].item() * 10
    )
    assert np.allclose(
        parts.sum(1), m.conditional_probability(score) - 0.5, atol=1e-14, rtol=0
    )
    assert np.allclose(terms[:, :2].sum(1).numpy(), parts[:, 0])
    assert np.abs(parts[:, -1]).max() < 1e-6
    with pytest.raises(ValueError, match="DRIFT_ACCOUNTING"):
        m.decompose(model, norm, layer, weight, score + 0.1, groups)


@torch.no_grad()
def test_unvisited_only_reproduces_old_m5_change_and_removes_hook(monkeypatch):
    model = make_model()
    monkeypatch.setattr(m, "LAG", 256)
    pack = tape(0, 540)
    pack["values"] = np.zeros((540, m.a.base.WIDTH), np.float32)
    pack["values"][:, 3] = np.arange(540) / 500
    pack["current_sign"] = np.full(540, 2)
    c = torch.ones(540, 288, dtype=torch.bool)
    target = (torch.full((540,), 2), torch.arange(540) % 2 + 1)
    g = {"M5": [3], "other": [i for i in range(m.a.base.WIDTH) if i != 3]}
    history, offset, _ = m.donor_history(pack, [3], None)
    sums = {}
    axis, records, count = m.yearly(
        model,
        pack,
        target,
        c,
        {"visited": [0], "probe": [1]},
        history,
        offset,
        g,
        sums,
        "cpu",
    )
    assert count == 4 and len(records) == 1 and len(axis["score"]) == 284
    assert not model.shared[0]._forward_hooks
    assert (axis["source_rows"] == np.arange(256, 540)).all()
    x = torch.tensor(pack["values"])
    original, earlier = model(x[256:512]), model(x[:256])
    assert np.array_equal(
        axis["lag"][:256], m.dm.issue_scores(earlier, c[:256])[0][:, 3]
    )
    assert np.array_equal(
        axis["score"][:256], m.dm.issue_scores(original, c[:256])[0][:, 3]
    )
    assert sums["1970-01"].shape == (m.a.base.WIDTH,)
    a, b = (
        m.d.loss_triplet(original, tuple(v[:256] for v in target), c[:256]),
        m.d.loss_triplet(earlier, tuple(v[:256] for v in target), c[:256]),
    )
    rec = dict(
        changes={
            m.ROUTE: {
                arm: dict(
                    changed=256,
                    parts=b,
                    mean_shift=float((original - earlier).abs().mean()),
                )
                for arm in m.w.ARMS
            }
        },
        reference={arm: a for arm in m.w.ARMS},
    )
    truth = m.d.interventions([rec])[m.ROUTE]["compact"]
    assert m.reconcile(records, truth)
    truth["changed_rows"] -= 1
    with pytest.raises(ValueError, match="DRIFT_PROBE"):
        m.reconcile(records, truth)


def test_level_is_outcome_blind_and_uses_all_clock_valid_issues():
    s = np.array([-0.5, 0.5, 0.5, -0.5, 0.5])
    data = dict(
        score=s,
        lag=-s,
        control=np.array([1, 2, 3, -1, 1]),
        last=np.array([1, -1, 1, 1, 2]),
        parts=(m.conditional_probability(s) - 0.5)[:, None],
    )
    info = m.measure_month(data, np.ones(5, bool))
    assert (
        info["issued"]["rows"] == 5
        and info["rows"] == 2
        and info["issued"]["changed"] == 5
    )
    assert info["original"]["auc"] == 0 and info["lagged"]["auc"] == 1
    data["control"][:2] = [2, 1]
    after = m.measure_month(data, np.ones(5, bool))
    assert after["issued"] == info["issued"] and after["original"]["auc"] == 1


def test_opposite_monthly_drift_and_perfect_local_order_are_distinct():
    months = {}
    sums = {}
    for i, month in enumerate(m.b.MONTHS[1:]):
        s = np.array([-1, 1, -1, 1], float) * 0.1 + (-1) ** i
        parts = (m.conditional_probability(s) - 0.5)[:, None]
        data = dict(
            score=s,
            lag=-s,
            control=np.array([2, 1, 2, 1]),
            last=np.ones(4),
            parts=parts,
        )
        months[month] = m.measure_month(data, np.ones(4, bool))
        sums[month] = parts.sum(0)
    out = m.drift_summary(months, ["M5"])
    assert out["monthly_auc"] == [1.0, 0.0] and out["auc_change_interval"] == [
        -1.0,
        -1.0,
    ]
    assert out["level_covariance"]["M5"] == pytest.approx(out["monthly_p_sd"][0] ** 2)
    assert out["rate_sd_change_interval"] == pytest.approx([0, 0])
    assert all(np.abs(x) < 1e-13 for x in out["mean_p_sd_change_interval"])
    result = m.column_summary(months, sums, {"M5": [0]}, ["a"], out)
    assert result["covariance"][0] == pytest.approx(out["level_covariance"]["M5"])
    json.dumps(out, allow_nan=False)
    del months["2023-01"]
    with pytest.raises(ValueError, match="DRIFT_MONTHS"):
        m.drift_summary(months, ["M5"])
