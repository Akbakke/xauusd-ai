"""Fold-local training boundaries. Never filter strength by future outcome."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_f22_contrast_v1 as j


def example():
    t = (
        np.datetime64("2021-01-01", "ns").astype(np.int64)
        + np.arange(3600, dtype=np.int64) * j.src.task.TICK
    )
    clock = j.a.clock(t)
    mask = (clock[:, 0] & clock[:, j.src.s.AT]).numpy()
    axis = dict(
        rows=len(t),
        issue_ns_sha256=j.pre.decade.digest(t),
        last_target_maturity_ns=t[-1] + j.pre.decade.DAY,
    )
    lock = dict(
        fit_rows=len(t),
        scheduled_sha256=j.pre.decade.digest(t[mask]),
        issued=int(mask.sum()),
    )
    d = dict(issue=t, issued=mask, side=np.where(mask, 1 + np.arange(len(t)) % 2, -1))
    return d, axis, lock


def test_cut_before_fit_and_clock_identity():
    d, axis, lock = example()
    j.validate_axis(d, axis, lock)
    for broken in (
        dict(d, issue=d["issue"] + 1),
        dict(d, issued=~d["issued"]),
        dict(d, side=np.ones(len(d["issue"]))),
    ):
        with pytest.raises(ValueError, match="F22PC_CLOCK"):
            j.validate_axis(broken, axis, lock)
    t = d["issue"].copy()
    t[-1] = j.pre.init.warm.cut_ns(2022) - j.pre.decade.DAY
    with pytest.raises(ValueError, match="F22PC_CLOCK"):
        j.validate_axis(
            dict(d, issue=t),
            dict(
                axis,
                issue_ns_sha256=j.pre.decade.digest(t),
                last_target_maturity_ns=j.pre.init.warm.cut_ns(2022),
            ),
            dict(lock, scheduled_sha256=j.pre.decade.digest(t[d["issued"]])),
        )


def test_thresholds_do_not_depend_on_future_availability():
    d, axis, lock = example()
    z = np.where(d["issued"], np.linspace(-0.1, 0.1, len(d["issue"])), 100.0)
    cuts, groups = j.lock_scores(d, z, axis, lock)
    censored = dict(d, side=np.full(len(z), -1))
    check, missing = j.lock_scores(censored, z, axis, lock)
    assert cuts == check and set(cuts) == {"1", "5", "10", "20"}
    for key, c in cuts.items():
        assert (
            c["cut"] < 0.05 and c["target"] == (int(key) * lock["issued"] + 99) // 100
        )
        assert (
            groups[key]["issued"] == missing[key]["issued"] == missing[key]["counts"][0]
        )
        assert (
            missing[key]["score"]["n"] == 0
            and groups[key]["score"]["n"] == c["selected"]
        )
    _, ties = j.lock_scores(d, np.zeros_like(z), axis, lock)
    assert all(item["ties"] == lock["issued"] for item in ties.values())


def test_local_fit_does_not_mutate_pcontrast():
    assert j.recipe()["years"] == [2021] and j.recipe()["dev"] == []
    assert j.pc.recipe()["years"] == list(j.a.TRAIN) and j.pc.recipe()["dev"]
    assert (
        j.pc.STEPS == 4
        and j.recipe()["threshold"] == 0
        and j.recipe()["initial"] == [0.0, 0.0]
    )
    assert j.run.ROLES[j.ROLE] == j.boot.F22PC and j.run.limits(j.ROLE) == j.run.limits(
        "pcontrast"
    )


def test_year_specific_owners_preserve_recipe_and_causal_boundary():
    first, second = j.recipe(), j.recipe(2023)
    assert j.recipe(2022) == first and first["years"] == [2021]
    assert j.source(2022)[0] is j.src and j.source(2022)[1:] == ("f22pc", 70590, 67440)
    assert j.source(2023)[1:] == ("f23pc", 141736, 135406)
    assert second["years"] == [2021, 2022] and second["dev"] == []
    assert {k for k, v in first.items() if v != second[k]} == {
        "years",
        "baseline",
        "role",
    }
    assert j.run.ROLES["f23pc"] == j.boot.F23PC and j.run.limits(
        "f23pc"
    ) == j.run.limits("f22pc")
    last = j.recipe(2024)
    assert j.source(2024)[1:] == ("f24pc", 212420, 202931)
    assert last["years"] == [2021, 2022, 2023]
    assert {k for k, v in first.items() if v != last[k]} == {"years", "baseline", "role"}
    assert j.run.ROLES["f24pc"] == j.boot.F24PC and j.run.limits("f24pc") == j.run.limits("f22pc")
    with pytest.raises(ValueError):
        j.recipe(2025)


@pytest.mark.parametrize("cut", [2023, 2024])
def test_cuts_use_only_earlier_scheduled_clocks(cut):
    d, axis, lock = example()
    t = np.concatenate([d["issue"] + k * 365 * j.pre.decade.DAY for k in range(cut - 2021)])
    calendar = j.a.clock(t)
    mask = (calendar[:, 0] & calendar[:, j.src.s.AT]).numpy()
    data = dict(
        issue=t, issued=mask, side=np.where(mask, 1 + np.arange(len(t)) % 2, -1)
    )
    axis = dict(
        rows=len(t),
        issue_ns_sha256=j.pre.decade.digest(t),
        last_target_maturity_ns=t[-1] + j.pre.decade.DAY,
    )
    lock = dict(
        fit_rows=len(t),
        issued=int(mask.sum()),
        scheduled_sha256=j.pre.decade.digest(t[mask]),
    )
    j.validate_axis(data, axis, lock, cut)
    with pytest.raises(ValueError):
        j.validate_axis(data, axis, lock, cut - 1)
    z = np.linspace(-0.12, 0.19, len(t))
    result, _ = j.lock_scores(data, z, axis, lock, cut)
    hidden, _ = j.lock_scores(dict(data, side=np.full(len(t), -1)), z, axis, lock, cut)
    assert result == hidden
    with pytest.raises(ValueError):
        j.lock_scores(data, z, axis, lock, cut - 1)
