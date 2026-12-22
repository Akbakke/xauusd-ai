"""Both pre-2023 starts share complete 2021 and 2022, including the former purge."""

import copy
import pytest
import numpy as np
import torch
from gx1.audit import native_m5_post_hit_fold_initial_v1 as j
from tests import test_native_m5_post_hit_ten_initial_v1 as full


@pytest.mark.parametrize("dry", [True, False])
def test_protected_route(monkeypatch, tmp_path, dry):
    monkeypatch.setattr(full, "j", j)
    full.test_protected_route(monkeypatch, tmp_path, dry)


def pair():
    axis = {}
    batch = []
    first = 400926
    for yr, n in enumerate(
        (71107, 70873, 70568, 70830, 70692, 71033, 70855, 70881), 2015
    ):
        t = (
            int(np.datetime64(f"{yr + 1}-01-01", "ns").astype(np.int64))
            - j.init.decade.DAY
            - j.init.task.TICK
        )
        axis[str(yr)] = dict(
            rows=n,
            first_source_row=first,
            last_source_row=first + n - 1,
            last_issue_ns=t,
            last_target_maturity_ns=t + j.init.decade.DAY,
        )
        batch.append(
            dict(
                first=first,
                stop=first + n,
                rows=n,
                year=yr,
                batches=(n + 255) // 256,
                tail=n % 256,
            )
        )
        first += n
    end = j.init.warm.cut_ns(j.CUT)
    cut = dict(validation=dict(first_source_row=first, first_issue_ns=end))
    schedules = dict(zip(j.KEYS, (batch[-2:], batch), strict=True))
    starts = {}
    for k, items in schedules.items():
        scope = k.split("_")[1]
        n = sum(x["rows"] for x in items)
        tail = axis["2022"]
        initial = int(
            np.datetime64(str(items[0]["year"]) + "-01-01", "ns").astype(np.int64)
        )
        cut[scope] = dict(
            tail,
            first_source_row=items[0]["first"],
            rows=n,
            first_issue_ns=initial,
            issue_ns_sha256="i" + k,
            source_rows_sha256="r" + k,
            excluded_tail=0,
        )
        pop = dict(
            issue_rows=n,
            context_rows=n,
            local_rows=n + j.init.decade.features.MODEL_NATIVE_SEQ_LEN - 1,
            cutoff_ns=end,
            first_issue_ns=initial,
            last_issue_ns=tail["last_issue_ns"],
            selected_issue_ns_sha256="i" + k,
            selected_source_rows_sha256="r" + k,
        )
        starts[k] = dict(
            parameters_sha256="p",
            rng_sha256="r",
            population=pop,
            reference_sha256="ref" + k,
            output=dict(arrays=k),
        )
    return starts, schedules, cut, axis


def test_complete_years_and_same_start():
    starts, schedules, cut, axis = pair()
    j.check_pair(starts, schedules, cut, axis)
    recent, history = j.KEYS
    assert [x["tail"] for x in schedules[recent]] == [199, 225]
    for k in ("reference_sha256", "parameters_sha256", "rng_sha256", "output"):
        bad = copy.deepcopy(starts)
        bad[history][k] = (
            bad[recent][k] if k in ("output", "reference_sha256") else "changed"
        )
        with pytest.raises(ValueError):
            j.check_pair(bad, schedules, cut, axis)
    wrong = copy.deepcopy(schedules)
    wrong[recent][0] = dict(wrong[recent][0], rows=70590, tail=190, batches=276)
    with pytest.raises(ValueError):
        j.check_pair(starts, wrong, cut, axis)


@pytest.mark.parametrize(
    "field",
    ["purge", "deadline", "late_year", "holdout", "raw", "source", "population"],
)
def test_noncausal_or_crossed_population(field):
    starts, schedules, cut, axis = pair()
    end = j.init.warm.cut_ns(j.CUT)
    if field == "purge":
        cut["recent"]["excluded_tail"] = 265
    if field == "deadline":
        cut["history"]["last_target_maturity_ns"] = end
    if field == "late_year":
        axis["2022"]["last_target_maturity_ns"] = end
    if field == "holdout":
        cut["validation"]["first_issue_ns"] = end - 1
    if field == "raw":
        axis["2021"]["rows"] -= 265
    if field == "source":
        cut["history"]["source_rows_sha256"] = "recent"
    if field == "population":
        starts[j.KEYS[0]]["population"]["context_rows"] = 283363
    with pytest.raises(ValueError):
        j.check_pair(starts, schedules, cut, axis)


def test_reference_totals_ignore_later_data(monkeypatch):
    starts, schedules, cut, axis = pair()
    records = {}
    support = {}
    for y, v in axis.items():
        n = next(x["batches"] for x in schedules[j.KEYS[1]] if str(x["year"]) == y)
        counts = dict(
            first_risk=[376, 20, 24, 5],
            counts=[[2, 20, 17]] * 288,
            exposures=[[900, 1200]] * 286,
            events=[[1, 2]] * 286,
        )
        if y == "2015":
            counts["counts"] = [[2, 25, 21]] * 288
        row = [int(np.sum(counts[k])) for k in ("first_risk", "exposures", "counts")]
        support[y] = dict(support=[row] * n)
        records[y] = {k: (np.array(x) * n).tolist() for k, x in counts.items()}
    for k, items in schedules.items():
        scope = k.split("_")[1]

        def total(field):
            return torch.tensor(
                np.sum([records[str(e["year"])][field] for e in items], axis=0)
            )

        refs, _, _ = j.init.task.references(
            *(total(name) for name in ("counts", "exposures", "events")),
            last_maturity_ns=cut[scope]["last_target_maturity_ns"],
            first_issue_ns=j.init.warm.cut_ns(2023),
        )
        starts[k].update(
            reference_sha256=j.w.digest({f: t.numpy() for f, t in refs.items()}),
            first_risk=total("first_risk").tolist(),
        )
    records["2023"] = support["2023"] = dict(poison=True)
    monkeypatch.setattr(j, "read", lambda r: r)
    p = dict(
        label_result=dict(years=records),
        support_source=dict(years=support),
        starts=dict(starts=starts),
        chronology={"2023": cut},
        schedules=schedules,
        axes=axis,
    )
    short, long = (j.baselines(p)[k] for k in j.KEYS)
    assert set(short[1]) == {"2021", "2022"} and len(long[1]) == 8
    assert (
        short[0]["2022"] == long[0]["2022"]
        and short[1]["2022"][2] != long[1]["2022"][2]
    )
    records["2021"]["counts"][0][1] += 1
    with pytest.raises(ValueError, match="PRIORS"):
        j.baselines(p)
