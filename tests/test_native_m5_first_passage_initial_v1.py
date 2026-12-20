"""Synthetic integration tests. No launch, dataset, or optimizer access."""

import numpy as np
import pytest
import torch
from gx1.audit import native_m5_first_passage_initial_v1 as audit


def components():
    norm = dict(
        input_mean=np.zeros(audit.base.WIDTH),
        input_scale=np.ones(audit.base.WIDTH),
        range_pairs=np.array([[k, k + 11] for k in range(11)]),
    )
    x = np.zeros((audit.B + 1, audit.base.WIDTH), np.float32)
    x[:, 11:22] = 1
    x[0, 11] = 0
    x[-1, :11] = 0.5
    codes = np.arange(len(x)) % 4
    end = np.where(codes > 0, 2, 288)
    labels = dict(risk_end_lead=end, outcome=codes)
    opened = torch.ones((len(x), 288), dtype=torch.bool)
    counts = audit.risk.exposure_counts(*audit.tensors(labels), opened)
    return audit.CompactPassage(norm, counts), x, labels, opened


def test_exact_factory_gradients_and_tail_after_restore():
    model, x, z, o = components()
    state = audit.state_arrays(model)
    score = audit.population_score(model, x, z, o, gradients=True)
    assert score["head_contact_batches"] == 2 and score["shared_contact_batches"] == 0
    assert score["tail"] == 1 and score["by_lead"][0] == [65, 64, 64, 64]
    assert score["by_lead"][-1] == [65, 0, 0, 0]
    with torch.no_grad():
        audit.restore_exact(model, state)
        assert audit.population_score(model, x, z, o, gradients=True) == score
    state["model_readout__weight"][0, 0] = 1
    with pytest.raises(ValueError, match="FROZEN_INITIAL"):
        audit.restore_exact(model, state)


def test_state_uses_observation_mask_before_forward():
    model, x, *_ = components()
    x[0, 0] = 1
    with pytest.raises(ValueError, match="RANGE_STORAGE"):
        model(torch.tensor(x))


def test_frozen_a_all_rows_reanchored():
    z = dict(
        risk_end_lead=np.array([2, 3, 3, 2, 0, 288]),
        event_lead=np.array([2, 3, 3, 0, 0, 0]),
        outcome=np.array([1, 2, 3, -1, -1, 0]),
    )
    pack = dict(current_sign=np.array([2, 2, 2, 2, 2, 2]))
    a = np.ones((6, 288), np.int8)
    a[1, 2:] = -1
    stats = audit.score_first(pack, z, a)
    first, last = stats["by_lead"][0], stats["by_lead"][-1]
    assert (
        first["minutes"] == 10
        and first["A"] == 1
        and first["remaining"] == 4
        and first["unknown"] == 1
    )
    assert last["minutes"] == 1440 and last["LONG"] == 1 and last["A"] == 2
    assert last["same_bar"] == 1 and last["unknown"] == 2 and last["remaining"] == 1
    assert stats["wins_both"] == 286


def test_original_parity_clock_and_marks():
    tick = audit.base.BAR
    grid = (
        int(np.datetime64("2021-02-01", "ns").astype(np.int64)) + np.arange(940) * tick
    )
    px = np.tile([100.0, 100.5, 99.5, 100.0], (len(grid), 1))
    px[104:110] = [100.0, 101.0, 99.9, 100.0]
    px[355:366] = [100.0, 100.1, 99.0, 100.0]
    tape = audit.base.path_targets.native.build_native_m5_targets(
        grid,
        px,
        source_ref={"path": "/synthetic/MANIFEST.json", "sha256": "a" * 64},
        cutoff_ns=int(grid[-1]) + tick * 2,
    )
    pack = dict(issue_ns=tape.issue_ns[25:625], source_rows=tape.source_row[25:625])
    facts = audit.base.path_targets.gather_horizon_path(
        tape,
        pack["issue_ns"],
        source_rows=pack["source_rows"],
        horizon_minutes=audit.base.HORIZONS,
        fold_upper_ns=tape.cutoff_ns,
    )
    pack["target_bps"] = facts["target_bps"].astype(np.float32)
    assert audit.verify_original(tape, pack, tape.cutoff_ns) == 556
    pack["target_bps"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="CANONICAL_YEAR"):
        audit.verify_original(tape, pack, tape.cutoff_ns)


def test_reusable_ledger_strict_output_identity(tmp_path):
    plan = dict(output_names=["Y.npz"], output_root=str(tmp_path))
    data = dict(outcome=np.array([-1, 0, 1, 2, 3], np.int8))
    with pytest.raises(ValueError, match="DECLARED_OUTPUT"):
        audit.save(plan, "X.npz", data)
    out = audit.save(plan, "Y.npz", data)
    saved = audit.load_named(out["arrays"], {}, tuple(data))
    np.testing.assert_equal(saved["outcome"], data["outcome"])


def test_new_shared_initial_contacts_and_restore_with_nonzero_rows():
    original, x, z, o = components()
    norm = {
        k: getattr(original, k).numpy()
        for k in ("input_mean", "input_scale", "range_pairs")
    }
    model = audit.CompactPassage(norm, original.readout.train_counts, shared_time=True)
    state = audit.state_arrays(model)
    result = audit.population_score(model, x, z, o, gradients=True)
    before = audit.population_score(original, x, z, o, gradients=True)
    for k, v in before.items():
        if k != "gradient_sha256":
            assert v == result[k]
    assert before["gradient_sha256"] != result["gradient_sha256"]
    assert result["active_readout_parameters"] == result["readout_parameters"] == 1032
    audit.restore_exact(model, state)
    assert audit.population_score(model, x, z, o, gradients=True) == result
    with pytest.raises(ValueError, match="FROZEN_INITIAL"):
        audit.restore_exact(model, audit.state_arrays(original))


def test_risk_support_by_time_and_ordered_membership():
    _, _, z, opened = components()
    z.update(
        event_lead=np.where(z["outcome"] > 0, 2, 0),
        atr_asof=np.ones(len(opened)),
        anchor_known=np.ones(len(opened), bool),
        risk_mark_atr=np.zeros((len(opened), 2, 2)),
    )
    pack = dict(current_sign=np.full(len(opened), 2))
    pack["current_sign"][1] = 3
    a = audit.scale_summary(pack, z, opened)
    pack["current_sign"][[1, 2]] = [2, 3]
    b = audit.scale_summary(pack, z, opened)
    assert (
        a["by_lead"] == b["by_lead"] and a["row_masks_sha256"] != b["row_masks_sha256"]
    )
    assert a["bands"][0]["up"] == 64 and a["bands"][-1]["risk_cells"] == 65 * 144
    z["risk_mark_atr"][1, 0] = [1, 0]
    with pytest.raises(ValueError, match="ADVERSE_ORDER"):
        audit.scale_summary(pack, z, opened)


def test_unit_atr_uses_closed_tf_only_and_keeps_control():
    tick = audit.base.BAR
    grid = (
        int(np.datetime64("2021-02-01", "ns").astype(np.int64)) + np.arange(480) * tick
    )
    px = np.tile([100.0, 100.5, 99.5, 100.0], (len(grid), 1))
    px[103, 1] = 101.0
    tape = audit.base.path_targets.native.build_native_m5_targets(
        grid,
        px,
        source_ref={"path": "/synthetic/MANIFEST.json", "sha256": "a" * 64},
        cutoff_ns=int(grid[-1]) + tick * 2,
    )
    pack = dict(issue_ns=tape.issue_ns[[99]], source_rows=tape.source_row[[99]])

    def read(tf, delay=1):
        return audit.first.competing_passage(
            tape, pack, tape.cutoff_ns, delay=delay, unit_atr_tf=tf
        )

    assert read(None)["outcome"][0] == 3
    for tf in ("M5", "M15"):
        y = read(tf)
        assert (
            y["atr_asof"][0] == 1 and y["event_lead"][0] == 4 and y["outcome"][0] == 1
        )
    assert read("D1")["outcome"][0] == -1
    for args in (("M1",), ("H1", 0)):
        with pytest.raises(ValueError, match="UNIT_ATR_SCOPE"):
            read(*args)


def test_native_sequence_probe_replays_only_feature_inputs_and_separates_gradients():
    from gx1.audit import native_m5_first_passage_sequence_v1 as seq

    class Body(torch.nn.Module):
        def forward(
            self,
            seq_x,
            research_representation_only,
            research_timeframe_representations,
        ):
            assert research_representation_only and research_timeframe_representations
            return {"entry_q_timeframe_hidden": seq_x}

    assert seq.select(101).tolist() == [0, 50, 100]
    with pytest.raises(ValueError, match="PROBE_ROWS"):
        seq.select(2)
    model = seq.SequencePassage(
        Body(), torch.ones(4, dtype=torch.int64), {"seq_x"}, 2
    ).eval()
    x = torch.ones((3, 5, 2), requires_grad=True)
    z = dict(risk_end_lead=np.array([2, 3, 0]), outcome=np.array([1, 2, -1]))
    opened = torch.ones((3, 288), dtype=torch.bool)
    first, c = seq.probe(model, dict(seq_x=x), z, opened)
    assert (
        first["head_contact"] > 0
        and first["sensitivity_fields"] == {"seq_x": 2}
        and len(c) == 1
    )
    before = audit.state_arrays(model)
    audit.restore_exact(model, before)
    assert seq.probe(model, dict(seq_x=x), z, opened)[0] == first
    with pytest.raises(ValueError, match="SEQUENCE_FEATURES"):
        model(seq_x=x, outcome=z["outcome"])
    with pytest.raises(ValueError, match="SEQUENCE_HIDDEN"):
        model(seq_x=x[:, :4])
    with torch.no_grad():
        model.readout.bias[0] += 1
    with pytest.raises(ValueError, match="SEQUENCE_PRIOR"):
        seq.probe(model, dict(seq_x=x), z, opened)


def test_frozen_sides_include_marked_open_position_and_costs():
    from gx1.audit import native_m5_first_passage_frozen_sides_v1 as s

    trades = [
        dict(gross_bps=10.0, side=1, elapsed_seconds=4.0, terminal_open=False),
        dict(gross_bps=-3.0, side=-1, elapsed_seconds=2.0, terminal_open=True),
    ]
    scenario = dict(
        round_trip_execution_cost_bps=2.0, annual_financing_cost_bps=[5.0, 10.0]
    )
    summary = dict(trades_opened=2, open_positions_at_end=1, net_total_bps=-1.0)
    sides = s.by_side(trades, scenario, 10.0, summary)
    assert (
        sides["LONG"]["net_bps"] == 6
        and sides["SHORT"]["net_bps"] == -7
        and sides["SHORT"]["open_at_end"] == 1
    )
    with pytest.raises(ValueError, match="ALL_SIDE_NET"):
        s.by_side(trades[:1], scenario, 10.0, summary)
    with pytest.raises(ValueError, match="TRADE_DIRECTION"):
        s.by_side([dict(trades[0], side=0)], scenario, 10.0, summary)


@pytest.mark.parametrize(
    "prices, expected",
    [
        ([100, 115, 120, 98], (False, False)),
        ([100, 115, 115, 98], (False, False)),
        ([100, 115, 110, 98], (True, True)),
        ([100, 100.03, 100.02, 99.98], (True, False)),
    ],
)
def test_frozen_sides_require_local_hold_for_each_cost(monkeypatch, prices, expected):
    from gx1.audit import native_m5_first_passage_frozen_sides_v1 as s

    g = s.gates
    bar = g.frozen.BAR
    px = np.asarray(prices, dtype=float)
    tape = g.frozen.Tape(np.arange(1, 5) * bar, px, px, px, px)
    monkeypatch.setattr(g.frozen, "quotes", lambda *_: tape)
    for module in (g.learning, s.base):
        monkeypatch.setattr(module, "year_bounds", lambda _: (0, 5 * bar, None))
    issue = np.arange(3) * bar
    pack = dict(issue_ns=issue)
    vote = np.array([1, 0, -1], dtype=np.int8)
    votes = {arm: vote for arm in g.ARMS}
    votes.update(flat=np.zeros_like(vote), long=np.ones_like(vote))
    scenarios = {
        key: dict(
            round_trip_execution_cost_bps=fee, annual_financing_cost_bps=[0.0, 0.0]
        )
        for key, fee in (("low", 2.0), ("central", 4.0))
    }
    p = dict(scenarios=scenarios, seconds_per_year=31557600.0)
    old = {k: g.frozen.ledger(p, tape, issue, v, 0, 5 * bar) for k, v in votes.items()}
    prior = g.evaluate_actions(
        p, {}, 2026, pack, votes, dict(economics=dict(full=dict(ledger=old)))
    )

    def report():
        return s.economics(p, {}, 2026, pack, votes, prior, old)["A"]

    result = report()
    cases = result["cases"]
    assert cases["low"]["gate"]["passes"]
    assert cases["low"]["local_delta"] == pytest.approx((prices[1] - prices[2]) * 100)
    assert tuple(cases[k]["passes_with_local_hold"] for k in scenarios) == expected
    assert result["passes"] is prior["A"]["passes"] is all(expected)
    changes = prior["A"]["changes"]
    with monkeypatch.context() as m:
        m.setitem(prior["A"]["cases"]["low"]["increment"], "LONG", 1e20)
        with pytest.raises(ValueError, match="NET_REFERENCE"):
            report()
    with monkeypatch.context() as m:
        m.setitem(changes["scenarios"]["low"], "to_flat", float("inf"))
        with pytest.raises(ValueError, match="P0_INCREMENT"):
            report()
    with monkeypatch.context() as m:
        m.setitem(changes, "continuations", 0)
        with pytest.raises(ValueError, match="CHANGE_JOIN"):
            report()
    del changes["scenarios"]["central"]
    with pytest.raises(ValueError, match="COST_COVERAGE"):
        report()


def test_first_h1_endpoints_exclude_censored_ties_and_unclear_last():
    from gx1.audit import native_m5_first_passage_frozen_sides_v1 as s

    pack = dict(current_sign=np.array([2, 0, 1, 3, 2, 0, 2], dtype=np.int8))
    z = dict(
        outcome=np.array([1, 2, 1, 2, 3, -1, 1]),
        event_lead=np.array([2, 3, 2, 2, 2, 0, 4]),
    )
    sign = np.array([1, 0, 1, 1, 1, 1, -1])
    assert s.direction(pack, z, sign, 15) == dict(
        common=2, LONG=1, last=2, hits=1, zero=1
    )
    assert s.direction(pack, z, sign, 30)["common"] == 3
    with pytest.raises(ValueError, match="GROUP_PARTITION"):
        s.groups_from(dict(groups={}))


def test_directional_short_check_rejects_one_sided_win_and_invalid_support():
    from gx1.audit import native_m5_first_passage_frozen_sides_v1 as s

    rows = [
        dict(
            minutes=m,
            common=10,
            known_side=12,
            up=3,
            down=9,
            LONG=2,
            A=7,
            last=5,
            A_zero=0,
        )
        for m in s.base.HORIZONS[1:]
    ]
    assert s.side_diagnostic(rows)["wins_over_all_three"] == 0
    rows[1]["A"] = 9
    r = s.side_diagnostic(rows)
    assert r["wins_over_all_three"] == 1 and r["endpoints"]["15"]["always_down"] == 8
    rows[2]["LONG"] = 0
    with pytest.raises(ValueError, match="DIRECTION_SUPPORT"):
        s.side_diagnostic(rows)
