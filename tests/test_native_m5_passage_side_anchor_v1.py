"""Synthetic checks of the +60 sequence level correction."""

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_side_anchor_v1 as job


def test_mask_uses_issue_time_only():
    c = torch.ones(7, job.a.risk.H, dtype=torch.bool)
    c[0, 0] = False
    c[1, 1 : job.ci.ht.INDEX + 1] = False
    c[2, 1 : job.ci.ht.INDEX] = False
    signs = np.array([0, 0, 2, 0, 1, 2, 3])
    assert job.eligible(c, signs).tolist() == [
        False,
        False,
        True,
        True,
        False,
        True,
        False,
    ]
    with pytest.raises(ValueError, match="ANCHOR_SIGN"):
        job.eligible(c, signs + 1)


@pytest.mark.parametrize("q", [0.1, 0.5, 0.83])
def test_anchor_and_schedule_identity(q):
    base = torch.tensor([0.6, 0.3 * q, 0.3 * (1 - q), 0.1]).log()
    c = torch.ones(4, job.a.risk.H, dtype=torch.bool)
    c[1, 1:4] = False
    c[2, :] = False
    mask = job.eligible(c, np.array([2, 0, 0, 1]))
    x = torch.tensor([[1.0], [3.0], [2.0], [91.0]])
    b = torch.zeros(8, dtype=torch.float64)
    dw = b[:, None].clone()
    dw[1, 0] = 0.002
    dw[6, 0] = 0.001
    r = job.anchor(x, c, (dw, b), base, mask)
    vals = []
    p = base.double().softmax(0).numpy()
    for i in (0, 1):
        surv = 1.0
        terms = []
        for k in range(1, job.ci.ht.INDEX + 1):
            if c[i, k]:
                z = float(torch.tensor(k, dtype=torch.float32).reciprocal())
                terms.append([surv * (0.003 * z - 0.001) * x[i, 0].item(), surv])
                surv *= p[0]
        num, den = np.sum(terms, axis=0)
        vals.append(num / den * p[1] * p[2] / (p[1] + p[2]) ** 2)
    assert r["level"] == pytest.approx(np.mean(vals), abs=1e-15)
    assert r["max_error"] < 1e-13 and r["timing_error"] < 1e-14
    assert not b.count_nonzero()
    with pytest.raises(ValueError, match="ANCHOR_SUPPORT"):
        job.anchor(x, c, (dw, b), base, ~mask)


def stats(prior):
    v = np.array([0.02, 0.02, 0.04, 0.03])
    y = np.array([1.0, 0.0, 1.0, 0.0])
    return dict(
        common=4,
        up=2,
        initial_up_gap=prior - y.mean(),
        up_slope=v.mean(),
        separation=v[y == 1].mean() - v[y == 0].mean(),
        matched_auc=0.625,
        brier=(2 * (prior - y) * v).mean(),
        side_nll=((prior - y) * v / (prior * (1 - prior))).mean(),
    )


@pytest.mark.parametrize("q", [0.45, 0.50, 0.60])
@pytest.mark.parametrize("level", [-0.023, 0.0, 0.031])
def test_archived_metrics_against_direct_rows_with_ties_and_zero_gap(q, level):
    row = stats(q)
    d = job.translate(row, level, q)["anchored"]
    v = np.array([0.02, 0.02, 0.04, 0.03]) - level
    up = np.array([True, False, True, False])
    diff = v[up, None] - v[~up]
    assert d["matched_auc"] == np.mean((diff > 0) + 0.5 * (diff == 0))
    assert d["separation"] == pytest.approx(v[up].mean() - v[~up].mean(), abs=1e-15)
    assert d["brier"] == pytest.approx((2 * (q - up) * v).mean(), abs=1e-15)
    assert d["side_nll"] == pytest.approx(
        ((q - up) * v / (q * (1 - q))).mean(), abs=1e-15
    )
    assert d["abs_gap_slope"] == pytest.approx(
        np.sign(q - 0.5) * v.mean() if q != 0.5 else abs(v.mean())
    )
    row["brier"] += 1e-9
    with pytest.raises(ValueError, match="ANCHOR_IDENTITY"):
        job.translate(row, level, q)


def test_all_omissions_required_and_quarters_visible():
    old = dict(
        reports={
            m: dict(original=dict(sequence={y: stats(0.6) for y in job.ta.WINDOWS}))
            for m in job.MONTHS
        }
    )
    levels = {m: dict(level=0.0275) for m in job.MONTHS}
    assert job.summarize(old, levels, 0.6)["passed"]
    levels["01"]["level"] = -0.12
    out = job.summarize(old, levels, 0.6)
    assert not out["passed"] and out["screens"]["Q4"]["01"]["passed"]
    assert len(out["screens"]["Q1"]) == 13


def test_plan_uses_pair_specification_and_only_2023_inputs(monkeypatch):
    shared = job.a.risk.SHARED_FUNCTION
    binding = dict(
        sha256="af65bb5a6c09b6d397e1867218457cc4225d28b6231f570d1f109b893dd0d515"
    )
    fields = dict.fromkeys(
        ("snapshot", "data_result", "timeframes", "horizons"), "bound"
    )
    old = dict(
        **fields,
        runtime="r",
        evidence=["r"],
        parent_plan="timing",
        years=[2023, 2024],
        proposal=dict(optimizer=job.w.OPT, clip=job.w.CLIP),
        axes={
            "2023": dict(rows=70684, last_target_maturity_ns=8),
            "2024": dict(first_issue_ns=9),
        },
        specification=dict(prior=dict(function=shared)),
        cohort={},
        scale_result={},
        execution={},
        inputs=dict.fromkeys(
            (
                "2023",
                "2024",
                "PASSAGE_2023.npz",
                "PASSAGE_2024.npz",
                "feature_archive",
                "normalization",
                "compact",
                "sequence",
            )
        ),
        train_masks={"2023": "mask"},
    )
    records = dict(
        pair=old,
        timing=dict(parent_result="forward", functions=[shared]),
        forward=dict(years={"2023": dict(rows=70684)}),
        live=dict(source_commit="test"),
    )
    monkeypatch.setattr(
        job.ta.initial.session,
        "admission",
        lambda *args: dict(
            **fields, source_commit="test", parent_plan="pair", parent_result=binding
        ),
    )
    monkeypatch.setattr(job, "read", lambda k: {} if k == binding else records[k])
    monkeypatch.setattr(job, "ref", lambda path: "live")
    monkeypatch.setattr(job.parent, "check_result", lambda *_: True)
    monkeypatch.setattr(job.ta.cuda.core, "future_cuda_require_runtime", lambda _: None)
    p = job.plan()
    assert p["years"] == [2023] and set(p["axes"]) == set(p["train_masks"]) == {"2023"}
    assert len(p["inputs"]) == 6 and not any("2024" in k for k in p["inputs"])
    old["specification"]["prior"]["function"] = "wrong"
    with pytest.raises(ValueError, match="ANCHOR_LINEAGE"):
        job.plan()
