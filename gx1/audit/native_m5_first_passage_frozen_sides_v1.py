"""Frozen first-side attribution and signed net ledger, no selection or training."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch
from gx1.audit import native_m5_first_passage_initial_v1 as a
from gx1.audit import native_m5_first_passage_sequence_v1 as seq

host, read, need, gates, base = a.host, a.read, a.need, a.gates, a.base
NAME = "M5_FIRST_PASSAGE_FROZEN_SIDES_20261219_001"
ENDS = a.BANDS[1:]
ARMS = gates.ARMS


def plan(parent):
    p = gates.session.admission(NAME, parent, seq.COLD)
    policy = read(host.file_ref(host.POLICY))

    def evidence(key):
        lane = policy[key.lower()]
        t = read(lane["terminal"])
        need(
            t["status"] == "COMPLETE"
            and t["exit_code"] == 0
            and not t["test_data_used"]
            and not lane["execution_authorized"]
            and lane["remaining_invocations"] == 0
            and lane["plan"] == t["plan"]
            and lane["result"] == t["result"],
            "CLOSED_PARENT",
        )
        return lane

    old = evidence(gates.NAME)
    decomposition = evidence(gates.frozen.prior.NAME)
    scale = evidence(a.SCALE)
    first = evidence(a.RESTORE)
    legacy = read(old["plan"])
    need(
        legacy["name"] == gates.NAME
        and legacy["years"] == list(a.DEV)
        and all(
            p[k] == legacy[k]
            for k in (
                "timeframes",
                "horizons",
                "data_result",
                "epoch1_record",
                "origin",
                "snapshot",
            )
        )
        and legacy["arms"] == list(ARMS)
        and set(legacy["scenarios"]) == gates.SCENARIOS
        and read(decomposition["result"])["columns"]
        == read(p["data_result"])["columns"]
        and read(first["plan"])["frozen_result"] == legacy["frozen_result"]
        and read(scale["plan"])["years"] == list(a.TRAIN)
        and read(p["parent_result"])["independent_restore_exact"] is True,
        "FROZEN_SCOPE",
    )
    for k in (
        "inputs",
        "native_manifest",
        "central",
        "scenarios",
        "seconds_per_year",
        "cost_recipe",
        "frozen_result",
        "years",
    ):
        p[k] = legacy[k]
    p.update(
        evidence=[
            *legacy["evidence"],
            legacy["frozen_result"],
            *(
                lane[k]
                for lane in (scale, old, decomposition, first)
                for k in ("plan", "result", "terminal")
            ),
        ],
        previous=old["result"],
        features=decomposition["result"],
        control=first["result"],
        specification=dict(
            alternative="one issue-known H1 ATR14 from +5 anchor",
            control=a.design(),
            ends=list(ENDS),
            arms=list(ARMS),
            attribution="replace each of eight families and five TFs with its archived TRAIN mean on the old compact A only. Keep last direction and support fixed.",
            economics="unchanged frozen full votes only; exact historical bid/ask +5; all four funding and fee scenarios; final positions marked",
        ),
        question="Does the frozen asymmetry signal beat both causal references at one H1 ATR across the six fixed endpoints? Are side-specific historical net results positive?",
        stop="No model selection, horizon tuning, modified votes for trading or feedback to fitting. Reject ledger or forecast mismatch. Reused DEV only.",
        resources="12 GiB CPU producer, single numerical thread. Earlier frozen replay 129s plus 13 intervened forwards, expected 180-600s.",
    )
    return p


def groups_from(record):
    groups = {}
    for prefix, n in (("family:", 8), ("tf:", len(base.TIMEFRAMES))):
        selected = {
            k: v
            for k, v in record["groups"].items()
            if k.startswith(prefix) and "+" not in k
        }
        need(
            len(selected) == n
            and sorted(i for group in selected.values() for i in group)
            == list(range(base.WIDTH)),
            "GROUP_PARTITION",
        )
        groups.update(selected)
    return groups


def direction(pack, z, signal, minutes):
    lead = minutes // 5
    event = (z["event_lead"] > 0) & (z["event_lead"] <= lead)
    code = z["outcome"]
    last = pack["current_sign"] - 1
    use = event & np.isin(code, [1, 2]) & (np.abs(last) == 1)
    target = np.where(code == 1, 1, -1)
    return dict(
        common=int(use.sum()),
        LONG=int((use & (target == 1)).sum()),
        last=int((use & (last == target)).sum()),
        hits=int((use & (signal == target)).sum()),
        zero=int((use & (signal == 0)).sum()),
    )


def side_diagnostic(records):
    """Secondary direction diagnostic on identical known-side cells; never a selector."""
    need(len(records) == base.H - 1, "DIRECTION_GRID")
    wins = 0
    endpoints = {}
    for minutes, row in zip(base.HORIZONS[1:], records, strict=True):
        n = row["common"]
        need(
            row["minutes"] == minutes
            and type(n) is int
            and 0 <= n <= row["known_side"] == row["up"] + row["down"]
            and all(
                type(row[k]) is int and 0 <= row[k] <= n
                for k in ("A", "A_zero", "LONG", "last")
            )
            and row["A"] + row["A_zero"] <= n
            and row["LONG"] <= row["up"]
            and n - row["LONG"] <= row["down"],
            "DIRECTION_SUPPORT",
        )
        short = n - row["LONG"]
        wins += int(row["A"] > max(row["LONG"], row["last"], short))
        if minutes in ENDS:
            endpoints[str(minutes)] = dict(
                common=n,
                signal=row["A"],
                always_up=row["LONG"],
                always_down=short,
                last=row["last"],
            )
    return dict(wins_over_all_three=wins, endpoints=endpoints)


def interventions(model, pack, labels, groups, original):
    indices = [base.HORIZONS.index(m) for m in ENDS]
    signs = {k: np.empty((len(original), len(ENDS)), dtype=np.int8) for k in groups}
    for sl in a.batches(len(original)):
        x = torch.from_numpy(pack["values"][sl])
        state = torch.from_numpy(pack["current_sign"][sl].astype(np.int64))
        for key, ids in groups.items():
            changed = x.clone()
            changed[:, ids] = model.input_mean[ids]
            v, _ = model(changed, state)
            need(torch.isfinite(v).all(), "GROUP_FINITE")
            signs[key][sl] = torch.sign(
                v[:, indices, 1].double() - v[:, indices, 4].double()
            ).numpy()
    reports = {}
    for j, m in enumerate(ENDS):
        old = original[:, indices[j]]
        ref = direction(pack, labels, old, m)
        effects = {}
        for k, v in signs.items():
            new = direction(pack, labels, v[:, j], m)
            need(all(new[i] == ref[i] for i in ("common", "LONG", "last")), "SAME_AXIS")
            effects[k] = dict(
                extra_hits_full=ref["hits"] - new["hits"],
                changed_forecasts=int((v[:, j] != old).sum()),
                zero=new["zero"],
            )
        reports[str(m)] = dict(full=ref, ablation=effects)
    return reports


def by_side(trades, scenario, seconds, summary):
    result = {}
    need(all(r["side"] in (-1, 1) for r in trades), "TRADE_DIRECTION")
    for j, label in enumerate(("LONG", "SHORT")):
        subset = [r for r in trades if r["side"] == (1 if j == 0 else -1)]
        net = [
            r["gross_bps"]
            - scenario["round_trip_execution_cost_bps"]
            - r["elapsed_seconds"] * scenario["annual_financing_cost_bps"][j] / seconds
            for r in subset
        ]
        result[label] = dict(
            entries=len(net),
            open_at_end=sum(int(r["terminal_open"]) for r in subset),
            wins=sum(int(v > 0) for v in net),
            losses=sum(int(v < 0) for v in net),
            ties=sum(int(v == 0) for v in net),
            gross_bps=sum(r["gross_bps"] for r in subset),
            net_bps=sum(net),
        )
    need(
        sum(v["entries"] for v in result.values()) == summary["trades_opened"]
        and sum(v["open_at_end"] for v in result.values())
        == summary["open_positions_at_end"]
        and np.isclose(
            sum(v["net_bps"] for v in result.values()),
            summary["net_total_bps"],
            rtol=1e-9,
            atol=1e-6,
        ),
        "ALL_SIDE_NET",
    )
    return result


def economics(p, guard, year, pack, votes, previous, old):
    quotes = gates.frozen.quotes(p, guard, year, pack)
    lo, hi, _ = base.year_bounds(year)
    output = {}
    for arm in ARMS:
        totals, _, trades, account = gates.frozen.p0_position_ledger(
            pack["issue_ns"],
            votes[arm],
            quotes,
            lo,
            hi,
            p["scenarios"],
            p["seconds_per_year"],
            quote_minutes=5,
        )
        need(
            totals == old[arm]["scenarios"] and account == old[arm]["account"],
            "FROZEN_COSTS",
        )
        prior = previous[arm]
        static, passed = gates.economic_cases(
            p["scenarios"],
            old[arm],
            old["flat"],
            prior["hold"],
            old["long"],
            prior["changes"],
        )
        need(
            static == prior["cases"] and all(passed.values()) == prior["passes"],
            "NET_REFERENCE",
        )
        cases = {}
        for key, scenario in p["scenarios"].items():
            summary = totals[key]
            cases[key] = dict(
                sides=by_side(trades, scenario, p["seconds_per_year"], summary),
                summary=summary,
                gate=static[key],
                local_delta=prior["changes"]["scenarios"][key][
                    "increment_vs_local_hold"
                ],
                passes_with_local_hold=passed[key],
            )
        output[arm] = dict(account=account, cases=cases, passes=all(passed.values()))
    return output


@torch.no_grad()
def measure(p, guard):
    a.reset()
    groups = groups_from(read(p["features"]))
    old = read(p["frozen_result"])["years"]
    gates_old = read(p["previous"])["years"]
    original = read(p["control"])["years"]
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = base.raw_owner.load_tape(p)
    guard["active_inputs"] = []
    packs = {y: a.bind_pack(p, guard, y) for y in a.DEV}
    years = {}
    for year, pack, prices, signals, votes, model in gates.verified_forecasts(
        p, guard, old, packs, include_model=True
    ):
        key = str(year)
        cutoff = base.year_bounds(year)[2]
        control = a.first.competing_passage(tape, pack, cutoff, delay=1)
        need(
            a.score_first(pack, control, signals["A"]) == original[key]["old_A"],
            "OLD_CONTROL",
        )
        z = a.first.competing_passage(tape, pack, cutoff, delay=1, unit_atr_tf="H1")
        need(
            np.array_equal(control["anchor_known"], z["anchor_known"]), "COMMON_ANCHOR"
        )
        scope = a.scale_summary(pack, z, a.clock(pack["issue_ns"]))
        sides = a.score_first(pack, z, signals["A"])
        print("SIDE", year, scope["rows"], sides["totals"], flush=True)
        comparison = interventions(model, pack, z, groups, signals["A"])
        for m in ENDS:
            full = comparison[str(m)]["full"]
            row = sides["by_lead"][m // 5 - 2]
            need(
                all(full[k] == row[k] for k in ("common", "last", "LONG"))
                and full["hits"] == row["A"]
                and full["zero"] == row["A_zero"],
                "ENDPOINT_MATCH",
            )
        cost = economics(
            p,
            guard,
            year,
            pack,
            votes,
            gates_old[key]["economic"],
            old[key]["economics"]["full"]["ledger"],
        )
        years[key] = dict(
            support=scope, sides=sides, interventions=comparison, economics=cost
        )
        print(
            "COSTS",
            year,
            {k: v["cases"][p["central"]]["sides"] for k, v in cost.items()},
            flush=True,
        )
        del prices, signals, votes
    need(set(years) == {str(y) for y in a.DEV}, "DEV_YEARS")
    return dict(
        years=years,
        specification=p["specification"],
        optimizer_updates=0,
        model_weights_unchanged=True,
        test_data_used=False,
        training_authorized=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    parent = read(host.file_ref(host.POLICY))[seq.COLD.lower()]["terminal"]
    host.typed(parent, host.EVIDENCE / seq.COLD / "TERMINAL.json")
    a.diag.execute(NAME, parent, lambda: plan(parent), measure, FIREWALL)
