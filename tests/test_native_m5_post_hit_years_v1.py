"""Synthetic head changes, reference alignment and exact route."""

from types import SimpleNamespace
import numpy as np
import torch
import pytest
from gx1.audit import native_m5_post_hit_years_v1 as job
from tests import test_native_m5_first_passage_sequence_forward_v1 as routing
from tests.test_native_m5_post_hit_drscore_v1 import synthetic


def test_protected_route(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "f", job)
    validate = routing.run.validate_route
    monkeypatch.setattr(
        routing.run, "validate_route", lambda *args: validate(*args, job=job)
    )
    for dry in (False, True):
        routing.test_exact_protected_route(dry)
    routing.test_shell_matches_only_the_exact_new_pair(tmp_path)


def endpoint(x, w, b):
    x, w = np.array(x, dtype=float), np.array(w, dtype=float)
    c = torch.zeros(288 * 3, len(w), dtype=torch.float64)
    c[34] = torch.from_numpy(w)
    bias = torch.zeros(288 * 3, dtype=torch.float64)
    bias[34] = b
    head = SimpleNamespace(
        close_weight=c, close_bias=bias, close_base=torch.zeros(288, 3)
    )
    z = x @ w
    v = dict(hidden=x, raw=z + b, parts=np.stack([z, 0 * z, 0 * z, 0 * z, 0 * z], 1))
    return job.endpoints(
        SimpleNamespace(readout=head), v, np.array([True, False, True]), 0.0
    )


def test_exact_symmetric_shift_excludes_unscheduled_rows():
    x = endpoint([[1, 0], [8, 6], [3, 4]], [2, 1], 0.02)
    y = endpoint([[1, 2], [0, 0], [3, 6]], [4, 2], -0.02)
    v = job.shift(x, y)
    assert v["hidden"] == pytest.approx(3.0)
    assert v["weights"] == pytest.approx(7.0)
    assert v["bias"] == pytest.approx(-0.04)
    assert v["delta"] == pytest.approx(9.96)
    for k in ("weights", "hidden", "bias", "delta"):
        assert job.shift(y, x)[k] == pytest.approx(-v[k])
    with pytest.raises(ValueError, match="ADDITIVITY"):
        job.shift(x, dict(y, mean_gap=y["mean_gap"] + 0.001))


def test_zero_gap_under_equal_and_missing_results():
    src, di, models, pred, prior, sl = synthetic()
    v = job.references(src, di, models["sequence"], prior)
    pg = job.score.panel(src, di, models, pred, prior, sl, deep=True)
    assert v["local"]["delta"] == pytest.approx(1 - pg["local_right"] / pg["local_n"])
    assert v["always_up"]["delta"] == pytest.approx(
        1 - pg["actual_up"] / pg["different"]
    )
    for k, x in (("di", "train_di"), ("prior", "constant")):
        for m in ("accuracy", "brier", "log_loss"):
            assert v[k][m]["delta"] == pytest.approx(pg["sequence"][m] - pg[x][m])
    assert job.verdict(pg["sequence"], v)["all_pass"]
    v["local"]["delta"] = 0.0
    assert not job.verdict(pg["sequence"], v)["all_pass"]


def test_local_counts_match_the_paired_interval_when_a_bar_is_missing():
    src, di, models, pred, prior, sl = synthetic()
    src["last"][4::5] = 2
    page = job.score.panel(src, di, models, pred, prior, sl, deep=False)
    for name in ("control_sequence", "sequence"):
        paired = job.references(src, di, models[name], prior)["local"]
        delta = page[name]["local_common_right"] - page["local_right"]
        assert delta == pytest.approx(paired["delta"] * page["local_n"])


def test_time_and_invocation_budget():
    assert job.CALLS == 834
    assert job.protocol()["primary"] == job.ep.TAILS[2023][0] == 831
    assert job.protocol()["steps"] == [277, 554, 831, 1109]
    assert list(job.ep.TAILS) == list(job.a.TRAIN) == [*job.YEARS, 2024]
    assert job.FILES[-1] == job.w.CHECKPOINT
    assert len(set(job.FILES)) == 4
    assert job.protocol()["steps"] == [job.ep.TAILS[k][0] for k in job.a.TRAIN]
