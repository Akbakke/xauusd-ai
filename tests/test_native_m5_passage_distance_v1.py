"""Toy clocks and explicit pair counts. No real data, checkpoints or training."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_distance_v1 as job
from tests.test_native_m5_passage_scale_transfer_v1 import cohort as cohort

dm = job.dm


def axes():
    # First two pairs have stable labels, then flips. Flat and missing last,
    # same-bar, no-hit, lost follow-up and a missing anchor follow them.
    left = np.array([1, 2, 1, 2, 1, 2, 1, 2, 3, 1, 2, 0, -1, 3, 1], np.int8)
    right = np.array([1, 2, 1, 2, 2, 1, 1, 2, 1, 3, -1, 0, -1, 3, 2], np.int8)
    t0 = np.array([2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 288, 0, 3, 2], np.int16)
    t1 = np.array([2, 2, 3, 3, 3, 3, 2, 3, 4, 3, 3, 288, 0, 3, 13], np.int16)
    last = np.array([1, -1, 1, 1, -1, 1, 0, 2, 1, -1, 1, 1, 2, -1, 1], np.int64)
    score = np.array([1, 0, 2, 1, -2, 1, 5, 6, 0, 1, -1, 0, 0, 1, 0], np.float64)
    a = np.tile(score[:, None], (1, 6))
    return dict(
        control_end=t0,
        control_code=left,
        M5_end=t1,
        M5_code=right,
        control_marks=np.tile([0.125, 0.25], (len(a), 1)),
        M5_marks=np.tile([0.5, 0.625], (len(a), 1)),
        last=last,
        sequence=a,
        compact=-a,
        year=np.array([2023, 2024] + [2023] * 13),
        source_rows=np.arange(len(a)),
    )


def test_match_and_explicit_pairs_after_both_hit_times():
    a = axes()
    report = job.report(a)
    json.dumps(report, allow_nan=False)
    for m in dm.side.MINUTES:
        assert dm.validate(report["by_minute"][str(m)], m)
    out = report["by_minute"]["60"]
    assert (
        out["unique_both"] == 8
        and out["excluded_flat_last"] == out["excluded_missing_last"] == 1
    )
    assert out["flipped"] == out["later_same_side"] == out["same_lead"] == 2
    assert out["up_to_down"] == out["down_to_up"] == 1
    assert (
        out["transition"][2][4]
        == out["transition"][4][4]
        == out["transition"][1][0]
        == 1
    )
    assert out["M5"]["classes"] == [2, 5, 4, 2, 2]
    for k in dm.SCALES:
        row = out[k]["paired"]
        assert row["rows"] == 6
        for arm in ("compact", "sequence", "last"):
            scores = a[arm] if arm == "last" else a[arm][:, 3]
            truth = a[k + "_code"]
            pairs = [
                (i, j)
                for i in range(6)
                for j in range(6)
                if truth[i] == 1 and truth[j] == 2
            ]
            timed = [
                (i, j)
                for i, j in pairs
                if all(a[f][i] == a[f][j] for f in ("year", "control_end", "M5_end"))
            ]
            for ref, examples in ((row[arm], pairs), (row["timed"][arm], timed)):
                wins = sum(
                    int(scores[i] > scores[j]) + int(scores[i] >= scores[j])
                    for i, j in examples
                )
                assert ref["wins2"] == wins and ref["pairs"] == len(examples)
                assert ref["auc"] == wins / (2 * len(examples))


def test_exact_time_and_unknown_are_not_future_information():
    a = axes()
    before = dm.compare(a, 60)
    a["M5_code"][-1] = 1
    assert dm.compare(a, 60) == before
    a["M5_end"][-1] = 12
    assert dm.compare(a, 60)["unique_both"] == 9
    a["M5_end"][4] = 2
    with pytest.raises(ValueError, match="NESTED"):
        dm.compare(a, 60)


@pytest.mark.parametrize(
    "tamper", ["switch", "time", "mean", "auc", "fixed", "overlap"]
)
def test_report_must_reconcile(tamper):
    item = dm.compare(axes(), 60)
    if tamper == "switch":
        item["flips"]["last"]["correct"] += 1
    if tamper == "time":
        item["timing"][0][1] += 1
    if tamper == "mean":
        item["control"]["paired"]["sequence"]["mean_p_up"] = 0
    if tamper == "auc":
        item["M5"]["available"]["last"]["auc"] = 2
    if tamper == "fixed":
        item["M5"]["paired"]["sequence"]["positive"] += 1
    if tamper == "overlap":
        item["transition"][3][0] += 1
    with pytest.raises(ValueError, match="DISTANCE_"):
        dm.validate(item, 60)


def test_no_eligible_or_one_class_not_imputed():
    a = axes()
    a["last"][:] = 2
    out = dm.compare(a, 60)
    assert dm.validate(out, 60) and out["control"]["paired"]["sequence"]["auc"] is None
    a["last"][0] = 1
    out = dm.compare(a, 60)
    assert dm.validate(out, 60) and out["M5"]["paired"]["last"]["auc"] is None


def test_switched_side_includes_first_boundary_in_adverse_lower_bound():
    a = axes()
    pairs = dm.compare(a, 60)["pre_hit_atr"]
    assert pairs["M5"]["flipped"] == dict(rows=2, lower_sum=1.0, upper_sum=1.25)
    a["M5_marks"][4, 0] = 0.4999
    with pytest.raises(ValueError, match="FLIP_ADVERSE"):
        dm.compare(a, 60)


def test_anchor_survival_scheduled_closure_and_first_gap():
    tick = job.a.base.BAR
    t = 1000 * tick
    tape = SimpleNamespace(
        issue_ns=t + np.array([1, 3, 5]) * tick,
        ohlc=np.array(
            [[100, 101, 99, 100], [100, 100.5, 100, 100], [100, 106, 95, 100.0]]
        ),
    )
    clock = torch.ones(1, 288, dtype=torch.bool)
    clock[:, 1] = False
    small = dict(
        outcome=np.array([1]),
        event_lead=np.array([3]),
        risk_end_lead=np.array([3]),
        anchor_known=np.array([True]),
        atr_asof=np.array([1.0]),
        risk_mark_atr=np.zeros((1, 2, 2)),
    )
    unit = dict(small, outcome=np.array([-1]), event_lead=np.array([0]))
    assert dm.verify_prices(tape, np.array([t]), clock, small, unit)
    altered = copy.deepcopy(small)
    altered["risk_mark_atr"][0, 0, 1] = 0.125
    with pytest.raises(ValueError, match="ADVERSE"):
        dm.verify_prices(tape, np.array([t]), clock, altered, unit)
    fake = dict(
        unit,
        outcome=np.array([3]),
        event_lead=np.array([5]),
        risk_end_lead=np.array([5]),
    )
    with pytest.raises(ValueError, match="DISTANCE_RAW"):
        dm.verify_prices(tape, np.array([t]), clock, small, fake)
    with pytest.raises(ValueError, match="CLOSED"):
        dm.verify_prices(tape, np.array([t]), torch.zeros_like(clock), small, unit)


@pytest.mark.parametrize(
    "field", ["outcome", "event_lead", "risk_end_lead", "atr_asof", "anchor_known"]
)
def test_exact_m5_reconstruction_and_label_rejection(cohort, field):
    tape, pack, clock, small, *_ = cohort
    unit = job.a.first.competing_passage(
        tape, pack, job.a.base.FIT_END, delay=1, unit_atr_tf="M5"
    )
    assert dm.verify_prices(tape, pack["issue_ns"], clock, small, unit)
    bad = copy.deepcopy(unit)
    bad[field][0] = 0 if field == "anchor_known" else bad[field][0] + 1
    with pytest.raises(ValueError, match="DISTANCE_"):
        dm.verify_prices(tape, pack["issue_ns"], clock, small, bad)


def test_toy_annual_replay_and_binding(cohort):
    tape, pack, clock, z, _, index, split = cohort
    logits = {k: torch.cat([split[part][k] for part in index]) for k in job.w.ARMS}
    unit = job.a.first.competing_passage(
        tape, pack, job.a.base.FIT_END, delay=1, unit_atr_tf="M5"
    )
    expected = {
        k: job.a.scale_summary(pack, v, clock)
        for k, v in zip(dm.SCALES, (z, unit), strict=True)
    }
    _, support = job.d.transfer._reconcile(tape, pack, clock, z, cohort[4])
    old = dict(scale=dict(support=support), sides={})
    for part, ids in index.items():
        last = torch.tensor(pack["current_sign"][ids], dtype=torch.long) - 1
        old["sides"][part] = {
            k: dm.side.summary(
                v[ids],
                *(t[ids] for t in job.a.tensors(z)),
                clock[ids],
                torch.zeros(4),
                last,
                torch.zeros(8),
            )
            for k, v in logits.items()
        }
    axis, _ = job.year_data(tape, pack, z, clock, logits, index, expected, old, 2021)
    summary = job.report(axis)
    assert all(dm.validate(v, int(k)) for k, v in summary["by_minute"].items())
    old["sides"]["visited"]["compact"]["by_minute"]["60"]["common"]["rows"] += 1
    with pytest.raises(ValueError, match="DISTANCE_REPLAY"):
        job.year_data(tape, pack, z, clock, logits, index, expected, old, 2021)


def test_constant_odds_with_different_clocks_and_missing_anchor():
    z = torch.zeros(4, 287, 4)
    z[:, :, 1] = 0.5
    z[1, :, 0] = 1.0
    c = torch.ones(4, 288, dtype=torch.bool)
    c[1, 2:8] = False
    c[2, 0] = False
    c[3, 1:3] = False
    score, _ = dm.issue_scores(z, c)
    assert (score[:2] == 0.5).all() and np.isnan(score[2]).all()
    assert np.isnan(score[3, :2]).all() and (score[3, 2:] == 0.5).all()
