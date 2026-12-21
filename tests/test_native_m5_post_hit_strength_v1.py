"""Synthetic checks of selection, score support, clocks and admission."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_strength_v1 as s
from tests import test_native_m5_first_passage_sequence_forward_v1 as routing


def test_protected_route(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "f", s)
    validate = routing.run.validate_route
    monkeypatch.setattr(
        routing.run, "validate_route", lambda *args: validate(*args, job=s)
    )
    for dry in (False, True):
        routing.test_exact_protected_route(dry)
    routing.test_shell_matches_only_the_exact_new_pair(tmp_path)


def test_training_limits_keep_ties_and_do_not_rerank_later_data():
    x = np.arange(101) / 250
    x[-3:] = 0.45
    cuts = s.boundaries(x)
    assert cuts["1"] == dict(target=2, cut=0.45, ties=3, selected=3)
    assert [v["selected"] for v in cuts.values()] == [3, 6, 11, 21]
    gap = np.array([0.0, 0.03, -0.03, 0.4, -0.4])
    np.testing.assert_allclose(
        s.confidence(gap), abs(1 / (1 + np.exp(-gap)) - 0.5), atol=1.0e-15
    )
    assert np.array_equal(s.confidence(gap), s.confidence(-gap))
    later = cases()
    below = s.bands(later, later["issued"], 0.1, cuts)
    assert all(below[k]["selected"] == 0 and below[k]["vs_raw"] is None for k in cuts)
    with pytest.raises(ValueError, match="STRENGTH_DOMAIN"):
        s.boundaries(np.array([0.4, np.nan]))


def cases():
    start = np.datetime64("2026-01-01T00:00", "ns").astype(np.int64)
    return dict(
        issue=start + np.array([0, 1, 2, 12, 13, 14, 2016, 2017]) * 5 * s.level.MINUTE,
        issued=np.array([1, 1, 0, 1, 1, 1, 1, 1], bool),
        raw=np.array([0.1, 0.2, 1.0, -0.1, 0.2, 0.3, -0.4, -0.1]),
        pred=np.array([-0.6, 0.5, -5.0, -0.5, 0.1, 0.3, 0.7, -0.3]),
        side=np.array([-1, 1, -1, 0, 2, 1, 2, 2]),
    )


def test_outcomes_do_not_choose_issues_and_two_references_match_support():
    d = cases()
    cuts = {"top": dict(cut=s.confidence(np.array([0.3]))[0])}
    full = s.bands(d, d["issued"], 0.1, cuts, thin=True)
    top = full["top"]
    assert full["all"]["selected"] == 7 and top["selected"] == 6
    assert top["missing"] == top["equal"] == 1
    assert top["candidate"]["n"] == top["prior"]["n"] == top["raw"]["n"] == 4
    assert top["candidate"]["correct"] == 3 and top["always_up"] == 0.5
    assert (
        top["candidate"]["recall_up"] == 1.0 and top["candidate"]["recall_down"] == 0.5
    )
    assert top["call_precision"] == dict(up=2 / 3, down=1.0)
    assert top["weeks"] == 2 and top["vs_prior"]["accuracy"]["delta"] == pytest.approx(
        0.25
    )
    assert top["spaced"]["selected"] == 3 and top["spaced"]["candidate"]["n"] == 1
    d["side"][:] = -1
    unknown = s.bands(d, d["issued"], 0.1, cuts, thin=True)["top"]
    assert (
        unknown["selected"] == 6
        and unknown["missing"] == 6
        and unknown["spaced"]["selected"] == 3
    )
    assert unknown["candidate"] == {"n": 0} and unknown["vs_prior"] is None
    assert unknown["always_up"] is None and unknown["call_precision"]["up"] is None


def test_local_clock_dst_and_overlapping_sessions():
    times = np.array(
        [
            "2025-01-02T07:00",
            "2025-06-02T07:00",
            "2025-06-02T12:00",
            "2025-01-02T12:00",
            "2025-06-02T22:00",
            "2025-01-02T13:00",
        ],
        dtype="datetime64[ns]",
    ).view(np.int64)
    clock = dict(s.sessions(times))
    assert clock["Asia/Tokyo"].tolist() == [True, True, False, False, False, False]
    assert clock["Europe/London"].tolist() == [False, True, True, True, False, True]
    assert clock["America/New_York"].tolist() == [
        False,
        False,
        True,
        False,
        False,
        True,
    ]
    assert clock["outside"].tolist() == [False, False, False, False, True, False]


def test_one_class_and_single_week_keep_unknowns():
    d = cases()
    z = s.scores(
        d["issue"][:2], np.array([1, 1]), d["raw"][:2], np.array([0.0, 0.1]), 0.1
    )
    assert z["weeks"] == 1 and z["vs_prior"] is z["vs_raw"] is None
    assert z["issued_ties"] == 1 and z["candidate"]["correct"] == 1
    assert (
        z["candidate"]["balanced"]
        is z["candidate"]["auc"]
        is z["candidate"]["recall_down"]
        is None
    )
