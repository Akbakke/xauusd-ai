"""No host commands or market data. Only clocks, conditional controls and gates."""

import json

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_irecheck_v1 as j


def flat(n):
    return np.arange(n, dtype=np.int64) * j.BAR, np.full((n, 4), 100.), np.ones(n)


def test_hit_survives_gap_after_it_and_has_no_future_dependency():
    t, px, d = flat(16)
    px[4, 1] += 1
    before = j.clock(t[:5], px[:5], d[:5])
    assert before[0][4] == 1 and before[1][4].tolist() == [4, 0, 0]
    for gap in (False, True):
        if gap:
            t[5:] += j.BAR
        px[5:, 2] -= 2
        side, counts = j.clock(t, px, d)
        assert np.array_equal(side[:5], before[0]) and np.array_equal(counts[:5], before[1])
        assert counts[5, 1] == int(not gap)
        assert counts[6, 1] == 1


def test_crossing_on_bar_twelve_and_gap_before_crossing():
    t, px, d = flat(14)
    px[-1, 2] -= 1
    side, counts = j.clock(t, px, d)
    assert side[-1] == -1 and counts[-1].tolist() == [0, 12, 0]
    t[10:] += j.BAR
    assert j.clock(t, px, d)[1][-1].tolist() == [0, 3, 0]
    d[10:] = 1.1
    assert not j.clock(t, px, d)[1].any()


def test_opposed_origins_and_intrabar_uncertainty():
    t, px, d = flat(3)
    px[1, :] += .5
    px[2, 1:3] = (101., 99.5)
    side, count = j.clock(t, px, d)
    assert not side.any() and count[2].tolist() == [1, 1, 0]
    px[2, 1] = 101.5
    side, count = j.clock(t, px, d)
    assert not side.any() and count[2].tolist() == [1, 0, 1]
    d[0] = np.nan
    with pytest.raises(ValueError, match="IRECHECK_GRID"):
        j.clock(t, px, d)


def test_independent_walk_and_complete_reference():
    rng = np.random.default_rng(777)
    t, px, d = flat(800)
    t += np.datetime64("2023-01-09T00:00", "ns").astype(np.int64)
    t[500:] += j.BAR
    px += np.cumsum(rng.normal(0, .3, size=len(t)))[:, None]
    px[:, 1] += .2
    px[:, 2] -= .2
    d *= rng.uniform(.4, 1.2, len(t))
    _, counts = j.clock(t, px, d)
    z = j.score.hour.task.targets(t, px, np.arange(len(t)-12), d[:-12], cutoff=int(t[-1]+j.BAR))
    _, short = j.clock(t[:-12], px[:-12], d[:-12])
    assert np.array_equal(short, counts[:-12])
    proof = j.verify_clock(t[:-12], px[:-12], d[:-12], short, z)
    assert proof["complete_origins"] > 100 and proof["already_hit_before_missing"] > 0
    short[0, 1] += 1
    with pytest.raises(ValueError, match="IRECHECK_ORACLE"):
        j.verify_clock(t[:-12], px[:-12], d[:-12], short, z)


def test_count_scored_once_and_require_paired_controls():
    side = np.tile([1, 1, -1, -1], 144)
    first = np.tile([1, -1, 1, -1], 144)
    week = np.repeat(np.arange(12), 48)
    mask = side != 0
    hour = side.astype(float)
    hour[0] = np.nan
    d = dict(first=first, net=side, shared=first * .2, known=mask, valid=mask, prior=np.full(len(side), .5),
             weeks=week, slots=week, hour=hour)
    p = j.panel(d, mask, np.ones((12, 12)), detail=True)
    assert p["n"] == p["correct"] == p["carry"]["n"] == 576 and p["hour"]["n"] == 575
    assert p["change_hits"] == p["continuations"] == 288 and p["fit_brier"] == .25
    pages = {y: json.loads(json.dumps(p, allow_nan=False)) for y in j.score.pool.WINDOWS}
    assert j.verdict(pages, dict(worsening=[]))["status"] == "DESCRIPTIVE_ONLY"
    pages["2024"]["conditioned"]["down"]["interval"]["lo"] = .5
    assert j.verdict(pages, dict(worsening=[1]))["stops"] == ["2024_auc_down", "holm"]
    pages["2022"]["conditioned"]["up"]["supported"] = False
    assert j.verdict(pages, dict(worsening=[]))["status"] == "UNRESOLVED"


def test_context_rejects_a_different_predecessor(monkeypatch):
    b = j.boot
    data = [dict(plan=1, status="COMPLETE", exit_code=0, remaining_invocations=0, source_unchanged=True,
                 test_data_used=False, relaunch_allowed=False),
            dict(parent_terminal=2, parent_plan=3, expected_boot={}), dict(plan=3),
            dict(name=b.IREAD, reboot=4), dict(name=b.IREAD, status="PASS_SHARED_PHYSICAL_BOOT_QUALIFIED",
                 after={"physical_windows_boot_id": 114}, TEST_authorized=False)]
    monkeypatch.setattr(b.host, "read", lambda ref, *args: data[0 if ref == j.PARENT else ref])
    with pytest.raises(ValueError, match="IRECHECK_PREDECESSOR"):
        b.passage_boot(j.NAME)
    data[1]["expected_boot"] = data[-1]["after"]
    assert b.passage_boot(j.NAME) == b.BootContext(j.NAME, j.PARENT, 4, j.NAME.lower())
