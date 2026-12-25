"""Synthetic immutable probability and reference diagnostics."""
import json

import numpy as np
import pytest

from gx1.audit import native_m5_hybrid_scores_v1 as s


def data():
    state = np.arange(-1, 6)
    hist = np.array([1, -1, 1, 1, -1, -1, 0], np.int8)
    first = np.array([[-1,-1],[0,0],[1,0],[0,12],[2,3],[4,2],[3,3]])
    book = dict(state=state, recheck=hist, past=hist, valid=np.ones(7, bool),
                issue=np.arange(7), mature_ns=np.arange(7)+12, first=first,
                net=np.ones(7), rise=np.ones(7), fall=np.ones(7),
                adverse=np.zeros((7,2,2)), mask=s.h.labels(state)[1])
    q = np.full((7,5), .5)
    q[:,2] = [.5,.5,.6,.3,.4,.7,.8]
    return book, q, s.h.law(q), np.full_like(q,.5)


def test_factorization_and_control():
    book, q, p, base = data()
    r = s.report(book,q,p,base)
    json.dumps(r, allow_nan=False)
    assert [t["n"] for t in r["tasks"].values()] == [6,5,4,2,2]
    losses = sum(t["logloss"]*t["n"] for t in r["tasks"].values())
    assert r["six"]["logloss"] == pytest.approx(losses/6)
    assert r["six"]["brier"] == pytest.approx(
        np.mean([np.sum((p[i+1]-e)**2) for i,e in enumerate(np.eye(6))]))
    u = r["tasks"]["U"]
    assert u["correct"] == 2 and u["auc"] == .5 and u["balanced_accuracy"] == .5
    assert sum(z["n"] for z in u["calibration"]) == 4
    assert r["marginals"]["both"]["positive"] == 3
    assert r["marginals"]["activity"]["brier"] == r["without_direction"]["marginals"]["activity"]["brier"]
    assert r["path"]["minutes_between_hits"] == 5.
    assert r["followup"]["all"]["net_vs_continuation"] == 0
    assert r["order"]["n"] == 2 and r["order"]["simultaneous"] == 1


def test_ties_are_misses_and_same_rows_in_pairs():
    book, q, p, base = data()
    ties = s.report(book,base,s.h.law(base),base)
    assert ties["tasks"]["U"]["correct"] == 0 and ties["tasks"]["U"]["ties"] == 4
    assert ties["followup"]["all"]["false_reversals"] == 0
    assert ties["followup"]["all"]["lost_continuations"] == 2
    z = s.pairs(book, {"S":q, "T1":base})["T1__S"]
    assert (z["fixed_by_b"],z["broken_by_b"],z["both_wrong"],z["disagreement"]) == (2,0,2,4)


def test_empty_support_and_corruption():
    book,q,p,base = data()
    tiny = s.report({k: v[:2] for k,v in book.items()}, q[:2], p[:2], base[:2])
    assert tiny["tasks"]["U"]["auc"] is None
    json.dumps(tiny, allow_nan=False)
    with pytest.raises(ValueError, match="ALIGNMENT"):
        s.report(book,q,p[::-1],base)
    book["mask"][0,0] = True
    with pytest.raises(ValueError, match="MASK"):
        s.report(book,q,p,base)
