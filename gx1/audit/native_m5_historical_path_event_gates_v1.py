"""Qualify event support, matched-training eligibility and incremental executable value."""

import hashlib

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch

from gx1.audit import native_m5_historical_path_session_v1 as session
from gx1.contracts import native_m5_event_probability_v1 as event

frozen, diag, learning, host, ref, read, need = (
    session.frozen,
    session.diag,
    session.learning,
    session.host,
    session.ref,
    session.read,
    session.need,
)
NAME = "M5_HISTORICAL_PATH_EVENT_GATES_20261218_001"
ROOT = host.EVIDENCE / NAME
PARENT = {
    "path": str(session.ROOT / "TERMINAL.json"),
    "sha256": "9b90a28945ce68b9eef39e08ae07f7de5e2099de7b09f4df764f36f6cb5c3b89",
}
SCI = "m5_price_fact_aux0_sci_20261212_005"
ARMS = ("A", "terminal", "agree")
SCENARIOS = {
    "fee2_funding1x",
    "fee4_funding1x",
    "fee8_funding1x",
    "fee4_two_sided_funding1x",
}


def training_evidence(p):
    policy = read(ref(host.POLICY))
    s = policy[SCI]
    c = policy[learning.NAMES["fit"].lower()]
    for lane in (s, c):
        t = read(lane["terminal"])
        need(
            t["exit_code"] == 0
            and t["plan"] == lane["plan"]
            and t["result"] == lane["result"]
            and not t["test_data_used"]
            and not lane["execution_authorized"]
            and lane["remaining_invocations"] == 0,
            "CLOSED_TRAINING",
        )
    sp = read(s["plan"])
    cp = read(c["plan"])
    proof = read(policy[frozen.JUNE]["result"])["matched_ablation"][
        "checkpoint_authentication"
    ]
    auth = read(proof)
    (rec,) = [
        v
        for v in read(s["FINAL_manifest"])["files"]
        if v["path"].endswith("/FINAL003694_RECEIPT.json")
    ]
    sr = {k: rec[k] for k in ("path", "sha256")}
    receipt = read(sr)
    task_ref = sp["inputs"]["price_fact_task_contract"]
    task = read(task_ref)
    cr = read(c["result"])
    years = read(cp["data_result"])["years"]
    need(
        auth["original_plan"] == s["plan"] == receipt["plan"]
        and receipt["checkpoint"] == auth["checkpoint"]
        and receipt["cursor"]
        == sp["limits"]["optimizer_updates"]
        == sp["metadata"]["batch_support"]["batches"]
        and receipt["cursor_semantics"] == "complete_consecutive_TRAIN_prefix"
        and sp["recipe"]["passes"] == 1
        and sp["recipe"]["train_batch_rows"] == task["nominal_batch_rows"]
        and task["rows"] == sp["metadata"]["batch_support"]["rows"],
        "SEQUENCE_VISITS",
    )
    support = sp["metadata"]["batch_support"]
    need(
        support["all_batches_any_known"] is True
        and len(support["any_known_by_batch"]) == support["batches"]
        and all(v is True for v in support["any_known_by_batch"])
        and support["batch_rows"] == task["nominal_batch_rows"]
        and support["batches"]
        == (task["rows"] + support["batch_rows"] - 1) // support["batch_rows"],
        "SEQUENCE_FULL_PASS",
    )
    parts = [years[str(y)] for y in cp["fit_years"]]
    need(
        cr["history"][0]["checkpoint"] == p["epoch1_record"]
        and cr["plan"] == c["plan"]
        and cr["selected_epoch"] == cr["epochs_completed"] == 1
        and cp["data_result"] == p["data_result"]
        and sum(v["rows"] for v in parts) == cr["fit_rows"]
        and sum((v["rows"] + cp["batch_rows"] - 1) // cp["batch_rows"] for v in parts)
        == cr["optimizer_steps"],
        "COMPACT_VISITS",
    )
    # Unavailable comparable controls remain absent, never defaulted to equality.
    sequence = dict(
        fit_lower_ns=task["lower_ns"],
        fit_cutoff_ns=task["fit_cutoff_ns"],
        fit_rows=task["rows"],
        target_sha256=task["target_contract"]["contract_sha256"],
        timeframes=task["timeframes"],
        horizons=task["target_contract"]["horizon_minutes"],
        epochs=sp["recipe"]["passes"],
        batch_rows=task["nominal_batch_rows"],
        updates=receipt["cursor"],
        epochs_completed=1,  # The authenticated cursor exhausted the single full pass above.
        optimizer_updates=receipt["cursor"],
        batch_visits=support["batches"],
        rows_per_partition=[task["rows"]],
        skipped_unsupported_batches=[],
        fit_receipt_sha256=sr["sha256"],
        seed=sp["recipe"]["seed"],
    )
    compact = dict(
        fit_lower_ns=parts[0]["bounds"][0],
        fit_cutoff_ns=parts[-1]["bounds"][2],
        fit_rows=cr["fit_rows"],
        target_sha256=cp["target_contract"]["contract_sha256"],
        timeframes=cp["timeframes"],
        horizons=cp["horizons"],
        epochs=cr["epochs_completed"],
        batch_rows=cp["batch_rows"],
        updates=cr["optimizer_steps"],
        epochs_completed=cr["epochs_completed"],
        optimizer_updates=cr["optimizer_steps"],
        batch_visits=sum(
            (v["rows"] + cp["batch_rows"] - 1) // cp["batch_rows"] for v in parts
        ),
        rows_per_partition=[v["rows"] for v in parts],
        skipped_unsupported_batches=[],
        fit_receipt_sha256=c["result"]["sha256"],
        seed=cp["seed"],
    )
    return dict(sequence=sequence, compact=compact), [
        s["terminal"],
        s["plan"],
        s["FINAL_manifest"],
        sr,
        proof,
        task_ref,
        c["terminal"],
        c["plan"],
        c["result"],
    ]


def plan():
    p = session.admission(NAME, PARENT, session.NAME)
    cal = read(p["parent_plan"])
    follow = read(cal["parent_plan"])
    old = read(follow["parent_plan"])
    result = read(follow["parent_result"])
    need(
        not read(p["parent_result"])["operational_calendar_changed"]
        and old["name"] == frozen.NAME
        and old["data_result"] == p["data_result"]
        and old["epoch1_record"] == p["epoch1_record"]
        and result["optimizer_updates"] == 0
        and not result["test_data_used"]
        and set(old["scenarios"]) == SCENARIOS
        and old["horizons"] == list(event.HORIZONS),
        "REUSE_ONLY",
    )
    inputs = {
        k: old["inputs"][k]
        for k in (
            "2025",
            "2026",
            "raw_plan",
            "raw_result",
            "raw_tape",
            "quote_2025",
            "quote_2026",
            "epoch1",
        )
    }
    for b in inputs.values():
        host.typed(b)
    trained, proof = training_evidence(p)
    evidence = [
        cal["parent_plan"],
        follow["parent_plan"],
        follow["parent_result"],
        p["origin"],
        p["snapshot"],
        old["native_manifest"],
        old["cost_recipe"],
        inputs["raw_plan"],
        inputs["raw_result"],
        *proof,
    ]
    return dict(
        **p,
        **{
            k: old[k]
            for k in (
                "central",
                "seconds_per_year",
                "scenarios",
                "cost_recipe",
                "native_manifest",
            )
        },
        inputs=inputs,
        comparison_arms=trained,
        evidence=evidence,
        years=[2025, 2026],
        frozen_result=follow["parent_result"],
        specification=event.specification(),
        arms=list(ARMS),
        question="Do observable events support separate proper scores, are historical training budgets genuinely matched, and do the frozen actions add value vs holding?",
        design="Canonical H288 before any model access. Separate order, late extreme, censored first 0.5 ATR hit and interval marks. Architecture equality mandatory. Reproduce full votes and all P0 costs before comparison to same-origin first position HOLD and decision-level continuation.",
        stop="Fail any identity or P0 reconciliation. For each rule require strictly positive incremental net vs FLAT, first-fill HOLD and LONG in both periods and every scenario. Require positive incremental aggregate when changing an existing position. No refit, scaling or promotion.",
        resources="One CPU thread, 12G/512M. Prior replay and five-part evaluation 170.81s. Estimate 120-360s for H288 timing reconstruction and extra risk labels, single unchanged epoch plus ledger.",
    )


def events(tape, pack, year, old):
    issue = pack["issue_ns"]
    cutoff = learning.year_bounds(year)[2]
    clock = event.hit.declared_open_mask(issue, event.HORIZONS)
    counts = {}
    censored = np.zeros((2, 4), np.int64)
    for start in range(0, len(issue), 2048):
        sl = slice(start, start + 2048)
        facts = learning.path_targets.gather_horizon_path(
            tape,
            issue[sl],
            source_rows=pack["source_rows"][sl],
            horizon_minutes=event.HORIZONS,
            fold_upper_ns=cutoff,
        )
        need(
            np.array_equal(facts["native_source_rows"], pack["source_rows"][sl])
            and np.array_equal(
                facts["target_bps"].astype(np.float32),
                pack["target_bps"][sl],
                equal_nan=True,
            ),
            "YEAR_TARGETS",
        )
        targets, ledger = event.classify(facts, clock[sl])
        for key, z in targets.items():
            classes = 2 if key.startswith(("late_", "hazard_")) else 3
            n = np.stack([(z == i).sum(0, dtype=np.int64) for i in range(classes)], -1)
            counts.setdefault(key, np.zeros_like(n))[:] += n
        for i in range(2):
            censored[i] += np.bincount(ledger["censor_code"][:, i], minlength=4)
        del facts, targets, ledger
    timing = old["timing"]
    prior = timing["summary"]
    need(
        counts["order"].sum() == prior["known"]
        and counts["order"][:, 2].sum() == prior["same_bar"]
        and np.array_equal(
            counts["order"].sum(1), [v["known"] for v in timing["by_lead"]]
        ),
        "CANONICAL_ORDER",
    )
    for i, side in enumerate(("up", "down")):
        at = counts["hazard_" + side]
        need(
            at[:, 1].sum() == censored[i, 0] == counts["at_hit_" + side].sum()
            and censored[i].sum() == len(issue)
            and np.array_equal(counts["adverse_" + side].sum(1), counts["order"].sum(1))
            and np.array_equal(
                counts["late_" + side].sum(1), [v["both"] for v in timing["by_lead"]]
            ),
            "SIDE_MASKS",
        )
    return dict(
        rows=len(issue),
        censor_codes=censored.tolist(),
        counts={k: v.tolist() for k, v in counts.items()},
        canonical_support_verified=True,
        probabilities_fitted=False,
    )


def transitions(tape, issue, vote, scenarios, seconds, *, split=False):
    """Executable HOLD comparison over each disjoint interval until next change or final mark."""
    at, valid = frozen.locate(tape.time_ns, issue + frozen.BAR)
    wanted = vote[valid]
    changed = wanted != np.r_[0, wanted[:-1]]
    idx = at[valid][changed]
    side = wanted[changed]
    if not len(idx):
        empty = dict(
            changes=0,
            continuations=0,
            scenarios={
                k: dict(
                    total=0.0,
                    increment_vs_local_hold=0.0,
                    reversals=0.0,
                    to_flat=0.0,
                    from_flat=0.0,
                )
                for k in scenarios
            },
        )
        if split:
            for result in empty["scenarios"].values():
                result["same_turn"] = dict(
                    rows=0,
                    close_minus_hold=0.0,
                    reverse_minus_close=0.0,
                    reverse_minus_hold=0.0,
                    close_wins=0,
                    reopen_wins=0,
                    both_win=0,
                    gross_new_side=0.0,
                    new_financing=0.0,
                    new_fees=0.0,
                )
        return empty
    stop = np.r_[idx[1:], len(tape.time_ns) - 1]
    previous = np.r_[0, side[:-1]]
    prev_idx = np.r_[idx[0], idx[:-1]]
    entry = np.where(side > 0, tape.ask_open[idx], tape.bid_open[idx])
    original = np.where(previous > 0, tape.ask_open[prev_idx], tape.bid_open[prev_idx])
    mark = np.where(side > 0, tape.bid_open[stop], tape.ask_open[stop])
    oldmark = np.where(
        previous > 0,
        tape.bid_open[stop] - tape.bid_open[idx],
        tape.ask_open[stop] - tape.ask_open[idx],
    )
    gross = side * 1e4 * (mark - entry) / entry
    carry = previous * 1e4 * oldmark / original
    elapsed = (tape.time_ns[stop] - tape.time_ns[idx]) / 1e9
    need((elapsed >= 0).all(), "INCREASING_CHANGES")
    out = {}
    for k, c in scenarios.items():

        def cost(x):
            rates = c["annual_financing_cost_bps"]
            return abs(x) * np.where(x > 0, rates[0], rates[1]) * elapsed / seconds

        traded = gross - abs(side) * c["round_trip_execution_cost_bps"] - cost(side)
        held = carry - cost(previous)
        delta = traded - held
        out[k] = dict(
            total=float(traded.sum()),
            increment_vs_local_hold=float(delta[previous != 0].sum()),
            reversals=float(delta[previous * side < 0].sum()),
            to_flat=float(delta[side == 0].sum()),
            from_flat=float(traded[previous == 0].sum()),
        )
        if split:
            # Original entry and exit reserve are sunk in all three alternatives.
            # At the same reversal instant, closing leaves zero incremental exposure.
            turn = previous * side < 0
            close = -held[turn]
            reopen = traded[turn]
            both = delta[turn]
            need(np.allclose(close + reopen, both, rtol=1e-10, atol=1e-9), "SAME_TURN")
            out[k]["same_turn"] = dict(
                rows=int(turn.sum()),
                close_minus_hold=float(close.sum()),
                reverse_minus_close=float(reopen.sum()),
                reverse_minus_hold=float(both.sum()),
                close_wins=int((close > 0).sum()),
                reopen_wins=int((reopen > 0).sum()),
                both_win=int(((close > 0) & (reopen > 0)).sum()),
                gross_new_side=float(gross[turn].sum()),
                new_financing=float(cost(side)[turn].sum()),
                new_fees=float(turn.sum() * c["round_trip_execution_cost_bps"]),
            )
    return dict(
        changes=len(idx), continuations=int((previous != 0).sum()), scenarios=out
    )


def hold_vote(issue, vote, tape):
    _, valid = frozen.locate(tape.time_ns, issue + frozen.BAR)
    index = np.flatnonzero(valid & (vote != 0))
    hold = np.zeros_like(vote)
    if len(index):
        hold[index[0] :] = vote[index[0]]
    return hold


def economic_cases(scenarios, model, flat, kept, long, changes):
    """Keep the three static comparisons distinct from the full local HOLD test."""
    ledgers = (model, flat, kept, long)
    keys = set(scenarios)
    need(
        keys
        and set(changes["scenarios"]) == keys
        and all(set(r["scenarios"]) == keys for r in ledgers),
        "COST_COVERAGE",
    )
    need(
        changes["changes"] == model["account"]["executed_signal_changes"]
        and all(
            row["trades_closed"] == changes["continuations"]
            for row in model["scenarios"].values()
        ),
        "CHANGE_JOIN",
    )
    cases, passed = {}, {}
    for k in scenarios:
        net, *references = [r["scenarios"][k]["net_total_bps"] for r in ledgers]
        delta = changes["scenarios"][k]
        local = delta["increment_vs_local_hold"]
        need(
            np.isfinite(local)
            and np.isclose(net, delta["total"], rtol=1e-10, atol=1e-6)
            and np.isclose(
                local, delta["reversals"] + delta["to_flat"], rtol=1e-10, atol=1e-6
            ),
            "P0_INCREMENT",
        )
        cases[k] = event.net_gate(net, *references)
        passed[k] = bool(
            cases[k]["passes"] and changes["continuations"] > 0 and local > 0
        )
    return cases, passed


def evaluate_actions(p, guard, year, pack, votes, old):
    issue = pack["issue_ns"]
    lo, hi, _ = learning.year_bounds(year)
    tape = frozen.quotes(p, guard, year, pack)
    previous = old["economics"]["full"]["ledger"]
    baseline = {
        a: frozen.ledger(p, tape, issue, votes[a], lo, hi) for a in ("flat", "long")
    }
    need(all(baseline[a] == previous[a] for a in baseline), "EXACT_REFERENCE")
    table = {}
    for name in ARMS:
        vote = votes[name]
        model = frozen.ledger(p, tape, issue, vote, lo, hi)
        need(model == previous[name], "EXACT_ARM_LEDGER")
        hold = hold_vote(issue, vote, tape)
        kept = frozen.ledger(p, tape, issue, hold, lo, hi)
        changes = transitions(tape, issue, vote, p["scenarios"], p["seconds_per_year"])
        cases, passed = economic_cases(
            p["scenarios"], model, baseline["flat"], kept, baseline["long"], changes
        )
        table[name] = dict(
            hold_side=int(hold[-1]),
            hold=kept,
            changes=changes,
            cases=cases,
            passes=all(passed.values()),
        )
    return table


def verified_forecasts(p, guard, old, packs, *, include_model=False):
    """Exhaust both years under no_grad. Every score and all vote grids must replay."""
    _, scores, stats, *_ = frozen.prior.metadata(read(p["origin"]))
    guard["active_inputs"] = [p["inputs"]["epoch1"]["path"]]
    model = learning.PathModel(stats)
    buffers = {k: x.clone() for k, x in model.named_buffers()}
    learning.restore(model, read(p["epoch1_record"]))
    need(
        all(torch.equal(x, buffers[k]) for k, x in model.named_buffers()),
        "UNCHANGED_STATS",
    )
    model.eval()
    before = {k: x.clone() for k, x in model.state_dict().items()}
    guard["active_inputs"] = []
    for year, pack in packs.items():
        key = str(year)
        preds = frozen.replay(pack, {"epoch1": model}, {"epoch1": scores[key]})
        signals = frozen.decisions(preds)
        hashes = {
            "full_" + k: hashlib.sha256(v.tobytes()).hexdigest()
            for k, v in signals.items()
        }
        need(
            all(h == old[key]["economics"]["frozen"][k] for k, h in hashes.items()),
            "FROZEN_SIGNALS",
        )
        votes = {k: np.sign(v.sum(1)).astype(np.int8) for k, v in signals.items()}
        for v in votes.values():
            v.flags.writeable = False
        if include_model:
            yield year, pack, preds["epoch1"][0], signals, votes, model
        else:
            yield year, pack, preds["epoch1"][0], signals, votes
        del preds, signals
    need(
        all(torch.equal(x, before[k]) for k, x in model.state_dict().items())
        and all(x.grad is None for x in model.parameters()),
        "FROZEN_BOOKEND",
    )


@torch.no_grad()
def measure(p, guard):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(learning.SEED)
    old = read(p["frozen_result"])["years"]
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = learning.raw_owner.load_tape(p)
    guard["active_inputs"] = []
    packs = {}
    results = {}
    for year in p["years"]:
        pack = packs[year] = learning.load_pack(p, year, guard)
        key = str(year)
        results[key] = dict(events=events(tape, pack, year, old[key]))
        print(
            "2_EVENT_SUPPORT", year, results[key]["events"]["censor_codes"], flush=True
        )
    del tape
    a = p["comparison_arms"]
    comparison = event.comparison(a["compact"], a["sequence"])
    need(
        not comparison["eligible"]
        and {"fit_rows", "fit_cutoff_ns", "batch_rows", "updates", "target_sha256"}
        <= set(comparison["different"]),
        "NO_ARCHITECTURE_CLAIM",
    )
    print("3_COMPARISON", comparison, flush=True)
    for year, pack, _, _, votes in verified_forecasts(p, guard, old, packs):
        key = str(year)
        results[key]["economic"] = evaluate_actions(
            p, guard, year, pack, votes, old[key]
        )
        print(
            "4_HOLD",
            key,
            {k: v["passes"] for k, v in results[key]["economic"].items()},
            flush=True,
        )
    gate = {a: all(b["economic"][a]["passes"] for b in results.values()) for a in ARMS}
    return dict(
        years=results,
        architecture=comparison,
        net_gate=gate,
        optimizer_updates=0,
        model_weights_unchanged=True,
        test_data_used=False,
        economic_edge_proven=False,
        scaling_authorized=False,
    )


if __name__ == "__main__":
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
