"""Prefix INITIAL parity at the real cursor, short tail and protected entry."""

import copy
import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_prefix_initial_v1 as j


def test_isolated_start_and_independent_support(monkeypatch):
    counts = dict(
        first_risk=[376, 20, 24, 5],
        counts=[[2, 20, 17]] * 288,
        exposures=[[900, 1200]] * 286,
        events=[[1, 2]] * 286,
    )
    axis = dict(last_target_maturity_ns=j.init.warm.cut_ns(j.CUT) - j.task.TICK)
    refs, _, _ = j.task.references(
        *(torch.tensor(counts[k]) for k in ("counts", "exposures", "events")),
        last_maturity_ns=axis["last_target_maturity_ns"],
        first_issue_ns=j.init.warm.cut_ns(j.CUT),
    )
    meta = dict(
        first_risk=counts["first_risk"],
        reference_sha256=j.w.digest({k: t.numpy() for k, t in refs.items()}),
    )
    monkeypatch.setattr(j, "read", lambda _: dict(starts={j.KEY: meta}))
    first, second, third = [int(np.sum(counts[k])) for k in ("first_risk", "exposures", "counts")]
    support = [[1, 1, 1] for _ in range(j.STEPS - 1)]
    support.append([first - j.STEPS + 1, second - j.STEPS + 1, third - j.STEPS + 1])
    p = dict(
        chronology={"2022": dict(recent=axis)},
        schedule=[dict(year=2021, rows=j.ROWS, batches=j.STEPS)],
        starts={},
        support=support,
        initial_sha256="a" * 64,
    )
    loss = j.init.expected({"2021": counts}, {"2021": axis})["2021"]
    r = dict(
        batches=j.STEPS,
        rows=j.ROWS,
        loss_sums=loss,
        support=support,
        hidden_sha256="b" * 64,
        gradients={str(i): dict.fromkeys(j.task.path.Output._fields, 1.0) for i in (0, j.STEPS - 1)},
    )
    out = dict(
        years={"2021": r},
        totals=counts,
        model_weights_unchanged=True,
        full_train_forward=True,
        initial_sha256=p["initial_sha256"],
        native_forwards=j.STEPS,
        cuda_peak_reserved_bytes=1,
        optimizer_updates=0,
        test_data_used=False,
        dev_scored=False,
        training_authorized=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        selection=False,
    )
    assert j.check_result(out, p)
    broken = copy.deepcopy(out)
    broken["years"]["2021"]["support"][-1][0] += 1
    with pytest.raises(ValueError, match="PREFIX_INITIAL_COUNTS"):
        j.check_result(broken, p)
    with pytest.raises(ValueError, match="PREFIX_INITIAL_COMPLETE"):
        j.check_result(dict(out, optimizer_updates=1), p)
    with pytest.raises(ValueError, match="PREFIX_INITIAL_COMPLETE"):
        j.check_result(dict(out, years={"2021": r, "2022": r}), p)


@pytest.mark.parametrize("dry", [True, False])
def test_protected_route(monkeypatch, tmp_path, dry):
    from tests import test_native_m5_post_hit_ten_initial_v1 as original

    monkeypatch.setattr(original, "j", j)
    original.test_protected_route(monkeypatch, tmp_path, dry)
