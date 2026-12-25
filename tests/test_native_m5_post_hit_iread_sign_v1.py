"""Synthetic checks for the frozen IREAD conditional rank diagnostic."""

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_iread_sign_v1 as j


def toy():
    sign = np.tile([1, 1, 1, -1, -1, -1, 0], 144)
    truth = np.tile([1, 1, -1, -1, -1, 1, 1], 144)
    week = np.repeat(np.arange(12), 84)
    return dict(known=truth != 0, valid=truth != 0, first=truth, net=sign,
                shared=sign.astype(float), slots=week, weeks=week)


def test_score_that_copies_sign_has_no_within_sign_rank():
    d = toy()
    assert j.score.scored.score.binary(d["shared"], d["first"] > 0)["auc"] > .5
    page = j.rank(d, d["known"], np.ones((10, 12)))
    for k in ("up", "down"):
        assert page[k]["interval"]["lo"] == page[k]["auc"] == .5
    assert page["zero"]["n"] == 144 and "interval" not in page["zero"]


def test_missing_history_and_short_window():
    d = toy()
    d["valid"][0] = d["known"][1] = False
    d["shared"] = d["first"].astype(float)
    page = j.rank(d, d["weeks"] < 7, np.ones((10, 12)))
    assert page["up"]["n"] == 250 and page["up"]["auc"] == 1.
    assert not page["down"]["supported"] and page["down"]["interval"] is None


def test_replay_excludes_unknown_but_rejects_changed_probability():
    gap = np.array([1., -2., 0., 1.])
    side = np.array([1, 0, 1, -1])
    source = j.score.scored.score.binary(gap[:3], side[:3] == 1)
    source["calls_up"] = source.pop("up_calls")
    j.reconcile(gap, side, source)
    with pytest.raises(ValueError, match="ISIGN_REPLAY"):
        j.reconcile(2 * gap, side, source)


def test_all_windows_and_original_gates_are_binding():
    pages = {y: dict(metrics={"first": dict(n=500, weeks=12, delta=dict(lo=.001))},
                     rank={k: dict(auc=.55, supported=True, interval=dict(lo=.501))
                           for k in ("up", "down")}) for y in j.score.pool.WINDOWS}
    assert j.decision(pages)["status"] == "DESCRIPTIVE_ONLY"
    pages["2024"]["rank"]["up"]["interval"]["lo"] = .5
    pages["pooled"]["metrics"]["first"]["delta"]["lo"] = 0.
    assert j.decision(pages)["stops"] == ["2024_rank_up", "pooled_first_interval"]
    pages["2022"]["rank"]["down"]["supported"] = False
    assert j.decision(pages)["status"] == "UNRESOLVED"
