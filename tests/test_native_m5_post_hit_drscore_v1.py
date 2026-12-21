"""Scoring invariants on synthetic issues. No price archives or weights."""

from copy import deepcopy
import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_drscore_v1 as job
from tests import test_native_m5_first_passage_sequence_forward_v1 as routing

d, panel, decide, ranking = job.d, job.panel, job.decide, job.ranking


def test_protected_route(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "f", job)
    validate = routing.run.validate_route
    monkeypatch.setattr(
        routing.run, "validate_route", lambda *args: validate(*args, job=job)
    )
    for dry in (False, True):
        routing.test_exact_protected_route(dry)
    routing.test_shell_matches_only_the_exact_new_pair(tmp_path)


def synthetic():
    # Four complete Monday weeks, exactly balanced validation within each sign.
    row = np.arange(96)
    issue = ((row // 24) * 7 + 4) * 24 * 60 * d.level.MINUTE + (
        row % 24
    ) * 5 * d.level.MINUTE
    di = np.where(row % 4 < 2, -1, 1)
    state = np.tile([1, 2, 5, 6, 0, 3, 5, 6, 7, 8, 5, 6], 8)
    side = row % 2 + 1
    side[0:3] = (-1, 0, -1)
    issued = row != 0
    gap = np.where(row % 2 == 0, 0.1, -0.1)
    equal = np.full_like(gap, 0.0)
    first = np.tile([0.1, 0.4, 0.3, 0.2], (len(row), 1))
    origin = dict(
        issue=issue,
        issued=issued,
        side=side,
        last=np.sign((row % 3) - 1),
        state=state,
        raw=equal,
        first=first,
        constant=np.zeros(len(row), bool),
        turn=np.tile([0.05, 0.07], (len(row), 1)),
    )
    forecasts = dict(control_sequence=origin, sequence=dict(origin, raw=gap))
    return origin, di, forecasts, gap, 0.0, slice(None)


def test_matched():
    a = panel(*synthetic(), deep=True)
    assert (
        a["issued"] == 95 and a["equal"] == a["unknown"] == 1 and a["different"] == 93
    )
    assert (
        a["always_up_right"] == 46
        and a["local_n"] == 62
        and a["continuation_right"] + a["opposite_right"] == 93
    )
    assert (
        a["sequence"]["correct"] == 93
        and a["sequence"]["balanced"] == a["sequence"]["within"] == 1
    )
    assert a["control_sequence"]["ties"] == 93 and a["control_sequence"]["auc"] == 0.5
    assert a["paired"]["weeks"] == 4 and a["paired"]["accuracy"]["delta"] == 1
    assert a["rank_delta"]["within"] == dict(weeks=4, delta=0.5, lo=0.5, hi=0.5)
    assert a["sequence"]["first"] == a["step1109"]["first"]
    assert a["sequence"]["ordered"] == a["pcontrast"]["ordered"]
    assert decide(a)["encouraging"]
    for field in ("first", "ordered"):
        a["sequence"][field]["brier"] += 0.01
        assert not decide(a)["encouraging"] and not decide(a)["checks"][field]
        a = panel(*synthetic(), deep=True)
    a["sequence"]["both"]["correct"] = -1
    assert not decide(a)["encouraging"] and not decide(a)["checks"]["both"]


def test_local_baseline_excludes_missing_and_flat_bars_only_from_common_counts():
    src, di, arms, pred, prior, sl = synthetic()
    raw = panel(src, di, arms, pred, prior, sl, deep=True)
    # Simulate the source convention after subtracting one from current_sign.
    src["last"][:] = 3 - 1
    src["last"][3:7] = (0, 1, -1, -1)
    v = panel(src, di, arms, pred, prior, sl, deep=True)
    assert v["local_n"] == 3 and v["local_right"] == 2
    assert v["sequence"]["local_common_right"] == 3
    assert v["pcontrast"]["local_common_right"] == 3
    assert v["control_sequence"]["local_common_right"] == 0
    assert v["step1109"]["local_common_right"] == 0
    assert v["paired"] == raw["paired"] and v["rank_delta"] == raw["rank_delta"]
    assert v["sequence"]["correct"] == v["different"] == raw["different"] == 93
    src["last"][5] = 3
    with pytest.raises(ValueError, match="LAST_SIGN"):
        panel(src, di, arms, pred, prior, sl, deep=False)


def test_no_improvement():
    data, di, models, *args = synthetic()
    models["sequence"] = models["control_sequence"]
    a = panel(data, di, models, *args, deep=True)
    assert not decide(a)["encouraging"] and not decide(a)["checks"]["within"]
    assert (
        a["rank_delta"]["auc"]["delta"]
        == a["paired"]["log_loss"]["delta"]
        == a["paired"]["brier"]["delta"]
        == 0
    )
    assert a["changed_calls"] == 0


def test_paired_sign_auc():
    data, di, _, g, _, _ = synthetic()
    y = np.where(g > 0, 1, 2)
    left = np.sin(np.arange(len(g)) * 0.87)
    right = np.sin(np.arange(len(g)) * 0.33)
    out = ranking(data["issue"], y, di, left, right)

    def direct(z, x):
        dif = z[x & (y == 1), None] - z[x & (y == 2)]
        return ((dif > 0) + 0.5 * (dif == 0)).mean()

    def diff(mask):
        return np.mean(
            [
                direct(right, mask & (di == e)) - direct(left, mask & (di == e))
                for e in (-1, 1)
            ]
        )

    full = diff(di != 0)
    leave = [diff(np.arange(len(g)) // 24 != w) for w in range(4)]
    assert abs(full - out["within"]["delta"]) < 1e-12
    assert abs(full + 1.96 * np.std(leave) * np.sqrt(3) - out["within"]["hi"]) < 1e-12


@pytest.mark.parametrize(
    "metric", ["balanced", "auc", "up_bias", "within", "brier", "log_loss"]
)
def test_better_training_cannot_offset_any_failed_criterion(metric):
    page = panel(*synthetic(), deep=True)
    assert decide(page)["encouraging"]
    control = page["control_sequence"]
    page["sequence"][metric] = control[metric] + (
        1 if metric in {"brier", "log_loss", "up_bias"} else -1
    )
    decision = decide(page)
    assert not decision["encouraging"] and not decision["checks"][metric]


def test_issued_with_missing_and_equal_closes_remain_in_coverage():
    origin, di, forecasts, pred, prior, sl = synthetic()
    before = panel(origin, di, forecasts, pred, prior, sl, deep=True)
    new = deepcopy(forecasts)
    new["sequence"]["raw"][:3] = 5
    after = panel(origin, di, new, pred, prior, sl, deep=True)
    assert before["issued"] == after["issued"] and before["paired"] == after["paired"]
    assert after["sequence"]["issued_up"] == before["sequence"]["issued_up"] + 1
    assert after["sequence"]["accuracy"] == before["sequence"]["accuracy"]
    origin["issued"][3] = False
    with pytest.raises(ValueError, match="DRSCORE_AXIS"):
        panel(origin, di, forecasts, pred, prior, sl, deep=True)


def test_freeze_controls_deny_extra_forwards_and_updates():
    assert job.FORWARDS == 620 and job.COUNTS == {2021: 8192, 2024: 70943}
    assert job.protocol()["recipe"] == job.pilot.recipe()
    assert job.PARENT_NAME == job.base.runner.ROLES[job.pilot.ROLE]
    assert job.PARENT_NAME != job.NAME
    assert all(
        "2025" not in filename and "2026" not in filename for filename in job.dr.FILES
    )
