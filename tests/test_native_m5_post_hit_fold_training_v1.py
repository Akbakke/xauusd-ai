"""Exact chronological passes and cold replays at the real boundaries."""

import torch
import pytest
from gx1.audit import native_m5_post_hit_prefix_training_v1 as j
from tests import test_native_m5_post_hit_ten_training_v1 as base


def recent():
    return base.schedule()[6:8]


def test_all_pre_2023_batches():
    full = j.visits(recent(), True, cut=2023)
    sample = j.visits(recent(), False, cut=2023)
    assert len(full) == 554 and sum(x[4] for x in full) == 141736
    assert full[-1] == [554, 1, 2022, 276, 225] and sample == full[274:278]
    assert [x[-1] for x in sample] == [256, 256, 199, 256]
    assert sum(x[-1] for x in sample) == 967 and sum(x[-1] for x in sample[2:]) == 455
    assert j.recipe(True, cut=2023)["checkpoint_after"] == [2021, 2022]
    assert j.evaluation(cut=2023)["gate"] == j.ten.evaluation()
    for full in (True, False):
        a, b = j.recipe(full, cut=2023), j.recipe(full)
        assert {k for k in a if a[k] != b[k]} == (
            {"role", "order", "checkpoint_after"} if full else {"role", "order"}
        )
        candidate = j.recipe(full, cut=2023, history=True)
        assert {k for k, v in a.items() if v != candidate[k]} == (
            {"role", "order", "checkpoint_after"} if full else {"role", "order"}
        )
        with pytest.raises(ValueError):
            j.visits(recent(), full, cut=2023, history=True)
    for wrong in (
        base.schedule()[:8],
        base.schedule()[6:9],
        recent()[:-1],
        recent()[1:],
    ):
        with pytest.raises(ValueError):
            j.visits(wrong, True, cut=2023)
    with pytest.raises(ValueError):
        j.visits(recent(), True)
    with pytest.raises(ValueError):
        j.evaluation(cut=2025)
    with pytest.raises(ValueError):
        j.visits(recent(), True, cut=2024)


def test_resume_after_2016_is_only_the_frozen_suffix():
    ten = j.ten
    train = base.schedule()[:8]
    visits = j.visits(train, True, history=True, cut=2023)
    tr = dict(
        visits=visits,
        post_hit_recipe=j.recipe(True, history=True, cut=2023),
        evaluation=j.evaluation(history=True, cut=2023),
    )
    item = dict(cursor=555, state_sha256=ten.H23_STATE)
    tail = ten.h23_suffix(tr, train, item)
    assert visits[:555] + tail == visits
    assert sum(v[-1] for v in visits[:555]) == 141980
    assert sum(v[-1] for v in tail) == 424859 and len(tail) == 1662
    assert [v for v in tail if v[-1] == 36] == [[1385, 1, 2019, 276, 36]]
    for bad in (dict(item, cursor=600), dict(item, state_sha256=ten.LAST_STATE)):
        with pytest.raises(ValueError, match="H23_RESUME_BOUNDARY"):
            ten.h23_suffix(tr, train, bad)
    for bad in (
        dict(tr, visits=visits[:555] + visits[556:]),
        dict(tr, evaluation={}),
        dict(tr, visits=visits[:556] + visits[555:]),
        dict(tr, post_hit_recipe=j.recipe(True, cut=2023)),
    ):
        with pytest.raises(ValueError, match="H23_RESUME_BOUNDARY"):
            ten.h23_suffix(bad, train, item)


def test_eight_year_order_and_replay():
    schedule = base.schedule()[:8]
    full = j.visits(schedule, True, cut=2023, history=True)
    warm = j.visits(schedule, False, cut=2023, history=True)
    assert len(full) == 2217 and sum(v[4] for v in full) == 566839
    assert full[-1] == [2217, 1, 2022, 276, 225] and warm == full[1382:1386]
    assert [v[-1] for v in warm] == [256, 256, 36, 256]
    assert j.recipe(True, cut=2023, history=True)["checkpoint_after"] == list(
        range(2015, 2023)
    )
    assert (
        j.evaluation(cut=2023, history=True)["gate"] == j.evaluation(cut=2023)["gate"]
    )
    for wrong in (schedule[:-1], base.schedule()[:9], schedule[1:], recent()):
        with pytest.raises(ValueError):
            j.visits(wrong, True, cut=2023, history=True)


@pytest.mark.parametrize("history,spread", [(False,False),(True,False),(False,True)])
@pytest.mark.parametrize("cut", [2023, 2024])
def test_replay_through_short_tail(monkeypatch, history, spread, cut):
    torch.manual_seed(1284)
    w = j.w
    batches = w.batches

    def cpu(
        provider, pack, target, clock, index, device, *, expected_rows, sequence_only
    ):
        assert device == "cuda:0" and sequence_only and index in (273, 274, 275, 276, 0)
        return batches(
            provider,
            pack,
            target,
            clock,
            0,
            "cpu",
            expected_rows=expected_rows,
            sequence_only=True,
        )

    monkeypatch.setattr(w, "batches", cpu)
    visits = j.visits(
        base.schedule()[0 if history else 6 : cut - 2015],
        False,
        history=history,
        cut=cut,
    )
    tr = dict(visits=visits, post_hit_recipe=j.recipe(False, cut=cut, history=history, spread=spread))

    def apply(pair, cursor):
        _, _, _, idx, n = visits[cursor - 1]
        provider, pack, target, clock = base.synthetic(n, cursor)
        del pack["values"]
        return j.post.update(*pair, (provider, pack, target, clock), cursor, idx, n)

    model = base.single()
    apply(model, 1)
    apply(model, 2)
    saved = w.snapshot(*model, 2, tr)
    expected = [apply(model, 3), apply(model, 4)]
    digest = w.digest(w.snapshot(*model, 4, tr))
    cold = base.single()
    for other in (
        j.recipe(True, cut=cut, history=history),
        j.recipe(False, cut=cut, history=not history),
        j.recipe(False, cut=2023 if cut == 2024 else 2024, history=history),
        j.recipe(False),
        j.recipe(False, history=True),
        j.ten.recipe(False),
    ):
        with pytest.raises(ValueError, match="CHECKPOINT_IDENTITY"):
            w.restore(*cold, saved, 2, dict(tr, post_hit_recipe=other), w.digest(saved))
    w.restore(*cold, saved, 2, tr, w.digest(saved))
    assert expected == [apply(cold, 3), apply(cold, 4)]
    assert digest == w.digest(w.snapshot(*cold, 4, tr))


def test_pre_2024_both_paths_and_tail():
    years = base.schedule()[:9]
    assert tuple(j.run.ROLES[k] for k in j.run.HISTORY24) == tuple(j.boot.HISTORY24)
    assert set(j.run.HISTORY24).isdisjoint(j.run.FOLD24)
    assert [j.BUDGET[k] for k in j.run.HISTORY24] == [4, 2, 2494]
    assert j.recipe(True, history=True, cut=2024)["checkpoint_after"] == list(range(2015, 2024))
    short = j.visits(years[6:], True, cut=2024)
    long = j.visits(years, True, cut=2024, history=True)
    assert len(short) == 831 and sum(x[-1] for x in short) == 212420
    assert len(long) == 2494 and sum(x[-1] for x in long) == 637523
    assert [x[1:] for x in long[-831:]] == [x[1:] for x in short]
    for earlier, all_visits, plan in ((True, long, years), (False, short, years[6:])):
        trial = j.visits(plan, False, cut=2024, history=earlier)
        assert trial == all_visits[-4:] and [x[-1] for x in trial] == [
            256,
            256,
            256,
            28,
        ]
        assert sum(x[-1] for x in trial[2:]) == 284
        assert j.recipe(True, history=earlier, cut=2024)["parameters"] == j.w.OPT
        assert j.evaluation(cut=2024, history=earlier)["gate"] == j.ten.evaluation()
        for bad in (
            plan[:-1],
            plan + [base.schedule()[-1]],
            plan[:-1] + [dict(plan[-1], tail=27)],
        ):
            with pytest.raises(ValueError):
                j.visits(bad, True, history=earlier, cut=2024)
