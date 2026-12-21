"""Folds, control parity and the zero-update readout on synthetic arrays."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_starts_v1 as s


@pytest.mark.parametrize(
    "bad", ["", "gap", "mature", "wrong", "extra", "future", "short"]
)
def test_strict_fit_axis(monkeypatch, bad):
    monkeypatch.setattr(s.decade, "PRIOR", 0)
    end = s.cut_ns(2022)
    t = s.task.TICK
    clock = end - s.decade.DAY + np.arange(-3, 2, dtype=np.int64) * t
    axis = s.labels.range_rows(clock, np.arange(5, dtype=np.int64), 2021, 2022)
    if bad == "gap":
        clock[1] = clock[0]
    if bad == "mature":
        axis["last_target_maturity_ns"] = end
    if bad == "wrong":
        axis["issue_ns_sha256"] = "x" * 64
    if bad == "extra":
        axis["last_source_row"] += 1
    if bad == "short":
        axis["last_source_row"] -= 1
    if bad:
        with pytest.raises(ValueError, match="START_"):
            s.fit_axis(axis, 2026 if bad == "future" else 2022, "recent", clock)
    else:
        assert s.fit_axis(axis, 2022, "recent", clock).tolist() == [0, 1, 2]


def test_comparison_excludes_only_whole_axis_provenance():
    a = dict(
        source_axes_sha256="a", contract_sha256="first", surfaces={"signal": [1, 2]}
    )
    b = dict(a, source_axes_sha256="b", contract_sha256="second")
    assert s.comparable(a) == s.comparable(b)
    assert s.comparable(a) != s.comparable(dict(b, surfaces={"signal": [2, 1]}))


def data():
    n = 3
    h = s.task.H
    d = dict(
        issue_ns=np.arange(n, dtype=np.int64),
        source_rows=np.arange(n, dtype=np.int64),
        clock=np.ones((n, h), np.bool_),
        end=np.full(n, h, dtype=np.int64),
        outcome=np.zeros(n, dtype=np.int64),
        present=np.ones((n, h), np.bool_),
        crossings=np.zeros((n, h - 1), np.int8),
        close=np.zeros((n, h), np.int8),
    )
    return d


def test_last_row_cannot_change_earlier_reference():
    d = data()
    old = s.support(d, 2)
    d["close"][-1] = 2
    assert all(torch.equal(v, old[k]) for k, v in s.support(d, 2).items())
    assert s.support(d, 3)["counts"][0].tolist() == [2, 0, 1]
    d["close"][1, 0] = -1
    with pytest.raises(ValueError, match="START_SEEN"):
        s.support(d, 2)


def test_same_hidden_first_risk_and_direct_losses():
    d = data()
    feat = {
        "seq_" + tf.lower(): np.ones((3, 2, 8), dtype=np.float32)
        for tf in s.base.TIMEFRAMES
    }

    class Mini(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.readout = s.a.risk.SharedTimePassageReadout(
                8, torch.ones(4, dtype=torch.long)
            )

        def forward(self, **x):
            hidden = sum(x.values())
            return self.readout(hidden[:, 0]), hidden

    provider = SimpleNamespace(
        issue_ns=d["issue_ns"],
        profile={"mtf_indices_by_specialist": {str(i): [i] for i in range(8)}},
        gather=lambda r, max_rows: feat,
    )
    probes = {i: {k: v[i] for k, v in d.items()} for i in range(3)}
    ref = dict(
        opposite_logits=torch.zeros(s.task.H - 2, 2),
        close_counts=torch.ones(s.task.H, 3, dtype=torch.long),
    )
    report, _ = s.probe(
        Mini().eval(), provider, dict(rows=3, first_source_row=0), probes, ref
    )
    assert (
        report["rows"] == [0, 1, 2]
        and report["head_contact"] > 0
        and report["losses"][0] > 0
        and report["losses"][2] > 0
    )
    assert report["losses"][1] == 0 and report["gradient_entries"][1] == 0
