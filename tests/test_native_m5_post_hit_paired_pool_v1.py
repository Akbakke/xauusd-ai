"""Pooled TRAIN windows keep their own clocks, references and denominators."""

import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_paired_pool_v1 as j
from tests.test_native_m5_post_hit_ten_score_v1 import panel_data


def test_stratification_includes_empty_weeks_and_never_bridges():
    week = j.blocks.WEEK
    a = np.array([0, week, 4 * week, 5 * week])
    b = a + 5 * week + 1
    calendar, slots, wt = j.stratified([a, b], 127)
    assert calendar[3] == calendar[4] and slots[3] + 1 == slots[4]
    assert slots.tolist() == [0, 1, 4, 5, 6, 7, 10, 11]
    assert (wt[:, :6].sum(1) == 6).all() and (wt[:, 6:].sum(1) == 6).all()
    assert not np.array_equal(wt[:, :6], wt[:, 6:])
    assert np.array_equal(wt, j.stratified([a, b], 127)[2])
    with pytest.raises(ValueError, match="POOL_OVERLAP"):
        j.stratified([a, a + 5 * week])
    with pytest.raises(ValueError, match="POOL_CLOCK"):
        j.stratified([a[::-1], b])


def test_unresolved_tests_retained_and_corrected_jointly():
    pages = {k: {"all": {"inference": {}}, "top_1": {"inference": {}}} for k in j.WINDOWS}
    pages["2023"]["all"]["inference"]["brier"] = dict(p_worse=0.001, point=0.0002)
    pages["pooled"]["top_1"]["inference"]["up_down"] = dict(p_worse=0.002, point=0.0003)
    result = j.adjusted(pages)
    assert result["family"] == 40 and result["unresolved"] == 38
    assert result["worsening"] == [["2023", "all", "brier"]]
    assert result["adjusted"]["pooled"]["top_1"]["up_down"] == pytest.approx(0.078)
    assert result["adjusted"]["2024"]["all"]["brier"] is None
    del pages["2022"]["top_1"]
    with pytest.raises(ValueError, match="POOL_GROUPS"):
        j.adjusted(pages)


def test_variable_priors_and_support_on_identical_pairs():
    d = {k: np.concatenate([v] * 80) for k, v in panel_data().items()}
    n = len(d["side"])
    week = np.repeat(np.arange(16), n // 16)
    d["recent"] = -d["history"]
    d["history_prior"] = np.where(week < 8, -0.02, 0.06)
    d["recent_prior"] = -d["history_prior"]
    masks = dict(all=np.ones(n, bool), thin=week < 2)
    wt = j.blocks.draws(16, np.random.default_rng(81), 35)
    result = j.evaluate(d, masks, week, week, wt)
    g = result["all"]
    assert g["support"]["recent"]["supported"] and not g["support"]["pcontrast"]["supported"]
    assert result["thin"]["inference"] == {} and "brier_vs_pcontrast" not in g["inference"]
    assert g["report"]["up"] == g["report"]["down"] == 240
    assert g["report"]["path"]["history"]["ordered_n"] == 560
    ci = g["inference"]["brier_vs_history_prior"]
    report = g["report"]["direction"]
    assert ci["point"] == pytest.approx(report["history"]["brier"] - report["history_prior"]["brier"])
    assert ci["lo"] < ci["hi"] < 0
    assert g["inference"]["auc"]["point"] == 1


def test_pooled_success_cannot_override_2024_or_incomplete_precision():
    table = j.scored.panel(panel_data(), slice(None))
    valid = j.scored.verdict(table, [table])
    annual = dict.fromkeys(j.WINDOWS[:-1], valid)
    ci = {k: {"upper95": -0.1} for k in j.blocks.LOSSES}
    clean = {"worsening": []}
    assert j.decision(annual, valid, ci, clean)["status"] == "POINT_AND_INTERVAL_CHECKS_ONLY"
    assert j.decision(annual, valid, dict(ci, log_loss=None), clean)["status"] == "FAIL"
    assert j.decision(annual, valid, dict(ci, brier={"upper95": 0}), clean)["status"] == "FAIL"
    assert j.decision(annual, valid, ci, {"worsening": ["one"]})["status"] == "FAIL"
    annual["2024"] = dict(valid, status="FAIL")
    assert j.decision(annual, valid, ci, clean)["status"] == "FAIL"
    assert j.protocol()["gate"] == j.last.protocol()["gate"]
    assert j.protocol()["seed"] == 20261221 and j.protocol()["draws"] == 10000


def test_consensus_uses_only_eligible_pairs_and_respects_ties_and_week_support():
    from gx1.audit import native_m5_post_hit_agreement_v1 as a

    week = np.repeat(np.arange(12), 120)
    slot = np.tile(np.arange(120), 12)
    cell = (slot // 2) % 4
    up = slot % 2 == 0
    d = dict(
        issued=np.ones(len(week), bool),
        side=np.where(up, 1, 2),
        recent=np.where(cell < 2, 2.0, -2.0) + up,
        pcontrast=np.where(cell % 2 == 0, 2.0, -2.0) - up,
    )
    d["side"][::120] = 0
    d["side"][1::120] = -1
    d["issued"][1::120] = False
    mask = np.ones(len(week), bool)
    result = a.joint(d, mask, week, (week, np.ones((25, 12))))
    assert result["UU"]["up"] == result["UU"]["down"] == 14 * 12
    for key, c in result.items():
        assert c["auc"] == [1.0, 0.0]
        assert c["supported"]
        if key in ("UU", "DD"):
            assert c["interval"]["lo"] == 1.0
        else:
            assert "interval" not in c
    pages = {k: {"all": result} for k in (*a.PRIMARY, "June_2026")}
    assert a.verdict(pages)["status"] == "DIAGNOSTIC_ONLY"
    pages["2024"] = {"all": a.joint(d, week < 7, week)}
    assert a.verdict(pages)["status"] == "UNRESOLVED"
    result["DD"]["interval"]["lo"] = 0.5
    assert "Q2_2026_DD" in a.verdict(pages)["stops"]
    d["recent"][3] = 0
    with pytest.raises(ValueError, match="AGREEMENT_CALL"):
        a.joint(d, mask, week)


def test_joint_disagreements_count_both_rescued_and_lost_forecasts():
    from gx1.audit import native_m5_post_hit_agreement_v1 as a

    d = dict(
        issued=np.ones(6, bool),
        side=np.array([1, 2, 2, 2, 1, 1]),
        recent=np.array([1, 1, 1, 1, -1, -1]),
        pcontrast=np.array([-1, -1, -1, 1, 1, -1]),
    )
    z = a.joint(d, d["issued"], np.arange(6))
    assert z["UD"]["up"] == 1 and z["UD"]["down"] == 2
    assert z["DU"]["up"] == 1 and z["DU"]["down"] == 0
    assert z["UU"]["down"] == z["DD"]["up"] == 1
    assert not z["UU"]["supported"] and z["UU"]["auc"] == [None, None]


def test_identical_groups_reconcile_to_frozen_train_and_dev(monkeypatch):
    from gx1.audit import native_m5_post_hit_agreement_v1 as a

    d = panel_data()
    d["recent"] = d["history"]
    d["pcontrast"] = -d["history"]
    d["issue"] = np.arange(8) * j.blocks.WEEK
    report = a.scored.panel(d, slice(None))
    train = dict(
        path=report["path"]["recent"],
        arms=dict(
            control=report["direction"]["recent"],
            pcontrast=report["direction"]["pcontrast"],
        ),
    )
    ids = ["all"] + [str(i) for i in range(49)]
    monkeypatch.setattr(
        a.blocks, "masks", lambda *_: ((k, np.ones(8, bool)) for k in ids)
    )
    first = a.window("2022", d, slice(None), {}, {}, dict.fromkeys(ids, train))
    assert first["all"]["UD"]["up"] == first["all"]["DU"]["down"] == 3
    assert first == a.window(
        "2025", d, slice(None), {}, {}, dict.fromkeys(ids, dict(report=report))
    )
    train["arms"]["control"]["correct"] -= 1
    with pytest.raises(ValueError, match="AGREEMENT_TRAIN"):
        a.window("2024", d, slice(None), {}, {}, dict.fromkeys(ids, train))
