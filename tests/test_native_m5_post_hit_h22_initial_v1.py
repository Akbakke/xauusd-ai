"""Same start but independent populations. Last-year support must come from the purged reference."""

import copy
import numpy as np
import torch
import pytest
from gx1.audit import native_m5_post_hit_h22_initial_v1 as j
from tests import test_native_m5_post_hit_ten_initial_v1 as full


@pytest.mark.parametrize("dry", [True, False])
def test_protected_route(monkeypatch, tmp_path, dry):
    monkeypatch.setattr(full, "j", j)
    full.test_protected_route(monkeypatch, tmp_path, dry)


def test_matched_start_and_short_tail():
    sizes = (71107, 70873, 70568, 70830, 70692, 71033, 70590)
    rows = []
    start = 400926
    for yr, n in zip(j.YEARS, sizes, strict=True):
        rows.append(
            dict(first=start, stop=start + n, rows=n, year=yr, batches=(n + 255) // 256, tail=n % 256)
        )
        start += n
    end = j.init.warm.cut_ns(2022)
    t = end - j.init.decade.DAY - j.init.task.TICK
    axis = dict(
        rows=sum(sizes),
        last_issue_ns=t,
        last_target_maturity_ns=t + j.init.decade.DAY,
        issue_ns_sha256="issue",
        source_rows_sha256="row",
    )
    pop = dict(
        issue_rows=sum(sizes),
        context_rows=sum(sizes),
        local_rows=sum(sizes) + j.init.decade.features.MODEL_NATIVE_SEQ_LEN - 1,
        cutoff_ns=end,
        last_issue_ns=t,
        selected_issue_ns_sha256="issue",
        selected_source_rows_sha256="row",
    )
    a = dict(parameters_sha256="a", rng_sha256="b", population=pop, output=dict(arrays="orig"))
    b = dict(a, output=dict(arrays="ref"))
    starts = {j.KEY: a, j.recent.KEY: b}
    j.check_start(starts, axis, rows, rows[-1:])
    for bad in (
        dict(a, rng_sha256="c"),
        dict(a, parameters_sha256="d"),
        b,
        dict(a, population=dict(pop, context_rows=708466)),
    ):
        with pytest.raises(ValueError):
            j.check_start(dict(starts, **{j.KEY: bad}), axis, rows, rows[-1:])
    with pytest.raises(ValueError):
        j.check_start(starts, axis, rows, rows[-2:])
    with pytest.raises(ValueError):
        j.check_start(starts, dict(axis, last_target_maturity_ns=end), rows, rows[-1:])


def test_earlier_priors_and_exact_cut(monkeypatch):
    counts = dict(
        first_risk=[376, 20, 24, 5],
        counts=[[2, 20, 17]] * 288,
        exposures=[[900, 1200]] * 286,
        events=[[1, 2]] * 286,
    )
    first = [int(np.sum(counts[k])) for k in ("first_risk", "exposures", "counts")]
    z = dict(support=[first])
    final = dict(totals=copy.deepcopy(counts), years={"2021": z})
    labels = {str(y): counts for y in j.YEARS[:-1]}
    base = {k: z for k in labels}
    labels["2021"] = base["2021"] = dict(poison=True)
    end = j.init.warm.cut_ns(2022)
    axis = dict(last_target_maturity_ns=end - j.init.task.TICK)
    ref, _, _ = j.init.task.references(
        *(7 * torch.tensor(counts[k]) for k in ("counts", "exposures", "events")),
        last_maturity_ns=end - j.init.task.TICK,
        first_issue_ns=end,
    )
    start = dict(
        first_risk=(np.array(counts["first_risk"]) * 7).tolist(),
        reference_sha256=j.w.digest({k: v.numpy() for k, v in ref.items()}),
    )
    monkeypatch.setattr(j, "read", lambda x: x)
    p = dict(
        chronology={"2022": dict(history=axis)},
        starts=dict(starts={j.KEY: start}),
        label_result=dict(years=labels),
        support_source=dict(years=base),
        recent_initial=final,
        schedule=[dict(year=y, batches=1) for y in j.YEARS],
    )
    support, loss = j.baseline(p)
    assert support["2021"] == [first] and all(np.array_equal(v, loss["2015"]) for v in loss.values())
    with pytest.raises((RuntimeError, ValueError)):
        j.init.expected(
            {"2021": counts}, {"2021": dict(last_target_maturity_ns=end)}, first_issue_ns=end
        )
    final["totals"]["counts"][0][1] += 1
    with pytest.raises(ValueError, match="H22_PRIORS"):
        j.baseline(p)
