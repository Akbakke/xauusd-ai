"""Paired frozen audit of first passage, calendar sensitivity and reversal attribution."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch

from gx1.audit import native_m5_historical_path_event_gates_v1 as gates
from gx1.audit import native_m5_first_side_diagnostic_v1 as first


session, event, frozen, learning = (
    gates.session,
    gates.event,
    gates.frozen,
    gates.learning,
)
need, read = gates.need, gates.read
NAME = "M5_HISTORICAL_PATH_PAIRED_20261218_001"
PARENT = {
    "path": str(gates.ROOT / "TERMINAL.json"),
    "sha256": "8851cfc085456f7b4be4ed071be58854415c886e9e454cfd4e2d563cb912a477",
}


def plan():
    p = session.admission(NAME, PARENT, gates.NAME)
    base = read(p["parent_plan"])
    prior = read(p["parent_result"])
    need(
        base["name"] == gates.NAME
        and base["years"] == [2025, 2026]
        and base["arms"] == list(gates.ARMS)
        and set(base["scenarios"]) == gates.SCENARIOS
        and base["specification"] == event.specification()
        and base["horizons"] == list(learning.HORIZONS)
        and base["timeframes"] == list(learning.TIMEFRAMES)
        and prior["plan"] == p["parent_plan"]
        and prior["model_weights_unchanged"]
        and not prior["test_data_used"]
        and not prior["scaling_authorized"],
        "SAME_DEV_SCOPE",
    )
    for key in (
        "inputs",
        "years",
        "native_manifest",
        "central",
        "seconds_per_year",
        "scenarios",
        "cost_recipe",
        "comparison_arms",
        "frozen_result",
        "arms",
        "specification",
    ):
        p[key] = base[key]
    for v in p["inputs"].values():
        gates.host.typed(v)
    p["evidence"] = [*base["evidence"], base["parent_result"], base["parent_plan"]]
    pair = event.matched_evidence(**p["comparison_arms"])
    need(
        not pair["architecture"]["eligible"] and not pair["gc"]["eligible"],
        "UNMATCHED_DESIGNS",
    )
    return dict(
        **p,
        matched=pair,
        question="Does frozen A forecast first passage beyond last close and LONG? On the exact reversals, is closing or re-opening responsible? Does W beat issue ATR on all supported origins?",
        design="All 288 leads, weekly canonical clocks. Daily 17-18 New York sensitivity only. No future conditioning at issue. First 0.5 issue ATR with censoring, ties and pre-hit bounds. Full identical P0 signals, fees and funding at +5 min. Paired arithmetic through next change or final mark.",
        stop="Fail closed on target, score, signal, ledger or identity mismatch. Separate years, no tuning, fitting, calendar change, TEST, trading or scaling. Require both periods against simple controls. No architecture or GC claim.",
        resources="Frozen CPU inference, one thread, 12G/512M. Parent 128.64s, extra H288 rebuild and paired comparisons estimated 180-420s.",
    )


def references(pack, prices, atr, cutoff):
    """No matching exclusions. Equal lead weights, paired within lead, no imputation."""
    issue = pack["issue_ns"]
    need(
        atr.shape == issue.shape and np.isfinite(atr).all() and (atr >= 0).all(),
        "ATR_SNAPSHOT",
    )
    grid = frozen.scheduled_grid(issue[0], cutoff)
    origin = np.searchsorted(grid, issue)
    rows = []
    for j, minute in enumerate(learning.HORIZONS):
        slots = np.searchsorted(grid, issue + (j + 1) * frozen.BAR) - origin
        y = pack["target_bps"][:, j].astype(float)
        x = prices[:, j].astype(float)
        valid = np.isfinite(y[:, 1])
        end = np.isfinite(y[:, 0])
        need(
            valid.any()
            and end.any()
            and np.array_equal(valid, np.isfinite(y[:, 4]))
            and (slots[valid] > 0).all(),
            "PAIRED_SUPPORT",
        )
        w = y[valid, 1] + y[valid, 4]
        a = y[valid, 1] - y[valid, 4]
        w_hat = x[valid, 1] + x[valid, 4]
        a_hat = x[valid, 1] - x[valid, 4]
        baseline = atr[valid] * np.sqrt(slots[valid])
        terminal = y[end, 0]
        rows.append(
            dict(
                minutes=minute,
                path=int(valid.sum()),
                end=int(end.sum()),
                negative_width=int((w_hat < 0).sum()),
                width=float(np.mean((w_hat - w) ** 2)),
                atr_width=float(np.mean((baseline - w) ** 2)),
                asymmetry=float(np.mean((a_hat - a) ** 2)),
                zero_asymmetry=float(np.mean(a**2)),
                asymmetry_hit=float(np.mean(np.sign(a_hat) == np.sign(a))),
                long_hit=float(np.mean(a > 0)),
                terminal=float(np.mean((x[end, 0] - terminal) ** 2)),
                zero_terminal=float(np.mean(terminal**2)),
            )
        )
    summary = {
        k: float(np.mean([r[k] for r in rows]))
        for k in rows[0]
        if k not in ("minutes", "path", "end", "negative_width")
    }
    return dict(
        by_lead=rows,
        equal_lead=summary,
        negative_width=sum(r["negative_width"] for r in rows),
        zero_issue_atr=int((atr == 0).sum()),
        width_wins=sum(r["width"] < r["atr_width"] for r in rows),
    )


def split_changes(p, guard, year, pack, votes, prior):
    quotes = frozen.quotes(p, guard, year, pack)
    table = {}
    for name in gates.ARMS:
        changes = gates.transitions(
            quotes,
            pack["issue_ns"],
            votes[name],
            p["scenarios"],
            p["seconds_per_year"],
            split=True,
        )
        values = {}
        for k, result in changes["scenarios"].items():
            item = result.pop("same_turn")
            need(
                item["rows"] > 0
                and item["reverse_minus_hold"] == result["reversals"]
                and np.isclose(
                    item["close_minus_hold"] + item["reverse_minus_close"],
                    result["reversals"],
                    rtol=1e-10,
                    atol=1e-6,
                )
                and np.isclose(
                    item["gross_new_side"] - item["new_financing"] - item["new_fees"],
                    item["reverse_minus_close"],
                    rtol=1e-10,
                    atol=1e-6,
                ),
                "REVERSE_IDENTITY",
            )
            values[k] = item
        need(changes == prior[name]["changes"], "ORIGINAL_P0_CHANGES")
        table[name] = values
    return table


@torch.no_grad()
def measure(p, guard):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(learning.SEED)
    parent = read(p["parent_result"])["years"]
    old = read(p["frozen_result"])["years"]
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = learning.raw_owner.load_tape(p)
    guard["active_inputs"] = []
    packs = {y: learning.load_pack(p, y, guard) for y in p["years"]}
    col = read(p["data_result"])["columns"].index("snapshot:signal:ctx_cont.atr_bps")
    results = {}
    for year, pack, prices, signals, votes in gates.verified_forecasts(
        p, guard, old, packs
    ):
        key = str(year)
        cutoff = learning.year_bounds(year)[2]
        checks = references(pack, prices, pack["values"][:, col].astype(float), cutoff)
        del pack["values"]
        print("1_REFERENCES", year, checks["equal_lead"], flush=True)
        clock = session.horizon_sensitivity(tape, pack, year)
        need(
            clock["weekly"]["wall"] == [r["path"] for r in checks["by_lead"]]
            and clock["weekly"]["end"] == [r["end"] for r in checks["by_lead"]]
            and clock["sensitivity_only"]
            and not clock["operational_calendar_changed"],
            "CLOCK_SUPPORT",
        )
        print(
            "2_CLOCK",
            year,
            clock["weekly"]["both"][-1],
            clock["daily"]["both"][-1],
            flush=True,
        )
        first_side = first.measure(tape, pack, cutoff, signals["A"])
        need(first_side["rows"] == parent[key]["events"]["rows"], "EVENT_AXIS")
        print("3_FIRST", year, first_side["by_lead"][-1]["identified"], flush=True)
        turns = split_changes(p, guard, year, pack, votes, parent[key]["economic"])
        print(
            "4_TURNS",
            year,
            {k: v[p["central"]]["rows"] for k, v in turns.items()},
            flush=True,
        )
        results[key] = dict(
            references=checks, clock=clock, first_side=first_side, turns=turns
        )
        del prices, signals, votes
    need(set(results) == {"2025", "2026"}, "BOTH_PERIODS")
    return dict(
        years=results,
        matched=p["matched"],
        optimizer_updates=0,
        model_weights_unchanged=True,
        test_data_used=False,
        operational_calendar_changed=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        training_authorized=False,
        probabilities_fitted=False,
    )


if __name__ == "__main__":
    gates.diag.execute(NAME, PARENT, plan, measure, FIREWALL)
