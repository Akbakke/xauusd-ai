"""Audit delayed TRAIN close and first-hit support on all 288 M5 leads."""

from pathlib import Path

import numpy as np
import pandas as pd

from gx1.audit import native_m5_passage_close_agreement_v1 as agreement

purged, offsets, m = agreement.purged, agreement.offsets, agreement.m
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_LEAD_COVERAGE_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(agreement.ROOT / "TERMINAL.json"),
    sha256="b17033801a82fd3b4e48e99ad2101d106d32f8cd9b868c56627c659d1d0e9d45",
)
TF = ("M5", "M15", "H1", "H4", "D1")
YEARS = tuple(map(str, a.TRAIN))
LEADS = tuple(range(5, 1441, 5))
CLOSE = (*agreement.CATEGORIES, "up_after_gap", "down_after_gap", "zero_after_gap")
CLOCK = ("observed", "scheduled_closed", "missing_open", "issued", "at_risk")


def sources():
    return sorted(
        [
            *agreement.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_lead_coverage_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[agreement.NAME.lower()]
    old = x.m.closed(policy, agreement.NAME, PARENT)
    prev = read(lane["plan"], agreement.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_close_agreement"]
    need(
        q["source_commit"] == live["source_commit"] == head
        and q["name"] == NAME
        and q["sources"] == sources()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == g.cuda.GUARD_LIMITS
        and proof["terminal"] == PARENT
        and proof["result"] == lane["result"]
        and old["plan"] == proof["plan"] == lane["plan"]
        and agreement.check_result(old, prev)
        and proof["decision"] == "KEEP_FIRST_AND_CLOSE_SEPARATE_NO_EDGE"
        and proof["contract_audit"]["leads"] == 288
        and proof["validation"]["first_discrepancies"] == 0
        and old["all"]["paired_close"]["n"] == 208612
        and tuple(a.base.TIMEFRAMES) == TF
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and prev["distance"] == a.first.hit.THRESHOLD == 0.5
        and prev["minutes"] == [60]
        and prev["maximum_native_forwards"]
        == prev["maximum_sequence_forwards"]
        == prev["gradient_calls"]
        == 0
        and prev["maximum_invocations"] == 1
        and prev["output_names"] == []
        and prev["training_authorized"]
        is prev["TEST_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is False
        and prev["optimizer_updates"] == 0,
        "LEADS_SCOPE",
    )
    changed = {
        str(h.REPO / s)
        for s in (
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
            "scripts/collect_gx1_handover_readonly.py",
            "scripts/gx1_capped_run.sh",
            "tests/test_gx1_passage_handover_status.py",
            "tests/test_native_m5_passage_diagnosis_v1.py",
        )
    }
    pinned = {v["path"]: v for v in q["sources"]}
    need(
        {
            v["path"]
            for v in read(prev["qualification"])["sources"]
            if pinned[v["path"]] != v
        }
        == changed,
        "LEADS_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=agreement.NAME
    )
    audit = proof["contract_audit"]
    data = read(prev["data_result"])
    need(
        audit["data_plan"] == data["plan"]
        and audit["training_delay_bars"] == 1
        and tuple(read(data["plan"])["target_contract"]["horizon_minutes"])
        == LEADS
        == tuple(a.base.HORIZONS)
        and all(pinned[v["path"]] == v for v in audit["sources"])
        and prev["inputs"]
        == {offsets.SCORES: proof["score_archive"], "raw_tape": proof["raw_tape"]}
        and proof["raw_tape"]
        == prev["raw"]["raw_tape"]
        == read(prev["raw"]["raw_result"])["target_tape"]
        and proof["checkpoint_sha256"]
        == old["checkpoint_sha256"]
        == read(prev["long_result"])["final_sha256"]
        and prev["gap"] == purged.GAP == a.risk.H
        and prev["axes"] == read(prev["purge_plan"])["axes"],
        "LEADS_BIND",
    )
    return dict(
        prev,
        name=NAME,
        source_commit=head,
        runtime=runtime,
        qualification=qref,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        output_root=str(ROOT),
        minutes=list(LEADS),
        data_plan=data["plan"],
        question="Where do known first hits and the exact direction of the subsequent close disagree, and how much of the delayed TRAIN path remains observable through 24 hours?",
        metrics="All 288 issue-relative leads. The +5 close anchors the other 287. Per year and lead record observed endpoints, scheduled closures, missing open bars, exposure, first side including ambiguity and censoring, and exact anchored changes with and without intervening gaps. Full retained axis and common last-sign support on the known issue clock. Replay all +60 controls. Do not infer a side across an unknown first path or assign FLAT from a zero.",
        stop="No horizon selection, model calls, objective change, training, DEV evaluation or TEST. Stop on any divergence at +60, row identity drift or mask mismatch.",
        estimate="Single pass over TRAIN and the same stored +60 scores. About 15 to 90 seconds from the 6.7 second +60 check plus per-lead counts.",
    )


def classify(anchor, price, broken):
    """Retain the exact endpoint separately if an earlier expected bar was missing."""
    known = np.isfinite(anchor)
    present = np.isfinite(price)
    side = np.select([price > anchor, price < anchor], [1, 2], default=3)
    return np.where(
        ~known, 0, np.where(present, side + 5 * broken, np.where(broken, 4, 5))
    )


def collapse(grid):
    """Restore the stricter +60 close classification with a single prior-gap bin."""
    out = grid[..., :6].copy()
    out[..., 4] += grid[..., 6:].sum(-1)
    return out


def frequencies(first, close):
    return np.bincount(first * len(CLOSE) + close, minlength=5 * len(CLOSE)).reshape(
        5, len(CLOSE)
    )


def path_grid(price, present, opened, offset, last, end, code, steps):
    """One physical price per calendar slot. Only advance masks, never fill a gap."""
    need(
        price.shape == present.shape == opened.shape
        and not (present & ~opened).any()
        and np.isfinite(price[present]).all()
        and (price[present] > 0).all()
        and not np.isfinite(price[~present]).any()
        and (offset >= 0).all()
        and offset.max() + steps <= len(price)
        and offset.shape == last.shape == end.shape == code.shape,
        "LEADS_GRID",
    )
    anchor = price[offset]
    can_start = opened[offset]
    clock = []
    panels = []
    gap = np.zeros(len(offset), bool)
    seen = gap.copy()
    eligible = np.abs(last) == 1
    for j in range(steps):
        at = offset + j
        obs = present[at]
        active = opened[at]
        issued = risk = np.zeros(len(at), bool)
        if j:
            seen |= active
            issued = can_start & seen
            risk = active & can_start & (end >= j + 1)
            need(not np.any(risk & (~obs | gap)), "LEADS_RISK")
            first = m.dm.state(end, code, j + 1)
            close = classify(anchor, price[at], gap)
            common = issued & eligible
            panels.append(
                [frequencies(first, close), frequencies(first[common], close[common])]
            )
        clock.append(
            [
                int(np.count_nonzero(item))
                for item in (obs, ~active, active & ~obs, issued, risk)
            ]
        )
        gap |= active & ~obs
    return dict(clock=clock, counts=np.asarray(panels).tolist())


def validate_grid(row, prior, steps):
    tick = np.array(row["clock"])
    grid = np.array(row["counts"])
    n = prior["retained"]
    need(
        tick.shape == (steps, 5)
        and grid.shape == (steps - 1, 2, 5, 9)
        and tick.dtype.kind == grid.dtype.kind == "i"
        and (tick >= 0).all()
        and (grid >= 0).all()
        and (tick[:, :3].sum(1) == n).all()
        and not tick[0, 3:].any()
        and (np.diff(tick[:, 3]) >= 0).all()
        and (tick[:, 3] <= n).all()
        and (tick[:, 4] <= tick[:, 0]).all()
        and (grid[:, 0] >= grid[:, 1]).all(),
        "LEADS_COUNTS",
    )
    raw = grid[:, 0]
    total = raw.sum(1)
    new = np.diff(raw[:, 1:4].sum(2), axis=0, prepend=np.zeros((1, 3), int))
    need(
        (total.sum(1) == n).all()
        and (total[:, 0] == n - tick[0, 0]).all()
        and (grid[:, 1].sum((1, 2)) <= tick[1:, 3]).all()
        and (total[:, [1, 2, 3, 6, 7, 8]].sum(1) <= tick[1:, 0]).all()
        and (total[:, [4, 5]].sum(1) <= tick[1:, 1:3].sum(1)).all()
        and not raw[:, :4, 0].any()
        and not raw[:, 4, 1:4].any()
        and (new >= 0).all()
        and (new.sum(1) <= tick[1:, 4]).all(),
        "LEADS_SUPPORT",
    )
    if steps >= 12:
        need(
            np.array_equal(collapse(grid[10]), [prior["raw"], prior["available"]])
            and tick[11, 3] + prior["no_forecast"] == n,
            "LEADS_60",
        )
    return True


def check_result(out, p):
    prior = read(p["parent_result"])
    need(
        p["parent_terminal"] == PARENT
        and p["minutes"] == list(LEADS)
        and p["distance"] == 0.5
        and p["inputs"] == read(p["parent_plan"])["inputs"]
        and out["control_sha256"] == prior["close_sha256"]
        and all(
            out[k] == prior[k]
            for k in (
                "minimum_separation_ns",
                "source_rows_sha256",
                "checkpoint_sha256",
            )
        )
        and out["model_weights_unchanged"] is out["reference_replay"] is True
        and out["gradient_calls"]
        == out["optimizer_updates"]
        == out["native_forwards"]
        == out["sequence_forwards"]
        == p["maximum_native_forwards"]
        == p["maximum_sequence_forwards"]
        == 0
        and out["training_authorized"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["selection"]
        is out["economic_edge_proven"]
        is out["checkpoint_loaded"]
        is False
        and out["clock_fields"] == list(CLOCK)
        and out["first_order"] == list(m.dm.CLASSES)
        and out["close_order"] == list(CLOSE)
        and out["cohorts"] == ["retained", "comparable"]
        and set(out["years"]) == set(YEARS),
        "LEADS_RESULT",
    )
    for y in YEARS:
        validate_grid(out["years"][y], prior["years"][y], len(LEADS))
    return True


def measure(p, guard):
    prior = read(p["parent_result"])
    axis = a.load_named(p["inputs"][offsets.SCORES], guard, offsets.FIELDS)
    offsets.check_arrays(axis, read(p["score_result"])["outputs"][offsets.SCORES], axis)
    used, rows = purged.positions(p["axes"], p["blocks"])
    issue = axis["issue"]
    keep, lower = purged.separated(rows, issue, used)
    need(
        np.array_equal(rows, axis["source_rows"])
        and m.dx.sha(rows) == prior["source_rows_sha256"],
        "LEADS_ROWS",
    )
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = a.source._dynamic_train_prefix(
        a.base.raw_owner.load_tape({"inputs": p["raw"]}), a.base.FIT_END
    )
    guard["active_inputs"] = []
    need(
        agreement.signs.raw_clocks(tape)
        and np.array_equal(
            agreement.signs.last_adjacent(issue, tape, rows), axis["last"]
        ),
        "LEADS_SIGN",
    )
    z = a.first.competing_passage(
        tape, dict(issue_ns=issue, source_rows=rows), a.base.FIT_END, delay=1
    )
    end, code = z["risk_end_lead"], z["outcome"]
    # The slot starts at issue and its close is one five-minute bar later.
    wall = np.arange(
        issue[0], int(issue[-1]) + a.base.BAR * len(LEADS), a.base.BAR, dtype=np.int64
    )
    opened = ~a.first.hit.source.scheduled_weekly_closure_mask(
        pd.to_datetime(wall, utc=True)
    )
    at = np.searchsorted(tape.issue_ns, wall + a.base.BAR).clip(
        max=len(tape.issue_ns) - 1
    )
    present = tape.issue_ns[at] == wall + a.base.BAR
    price = np.where(present, tape.ohlc[at, 3], np.nan)
    offset = (issue - wall[0]) // a.base.BAR
    need(
        np.array_equal(wall[offset], issue)
        and wall[-1] + a.base.BAR < tape.cutoff_ns
        and np.array_equal(present[offset], z["anchor_known"])
        and np.isfinite(z["atr_asof"]).all()
        and (z["atr_asof"] > 0).all()
        and np.array_equal(m.dm.state(end, code, 12), axis["control"]),
        "LEADS_FIRST",
    )
    ix = offset[:, None] + np.arange(12)
    valid = opened[offset] & opened[ix[:, 1:]].any(1)
    close = agreement.price_side(price[ix], present[ix], opened[ix])
    need(
        all(np.array_equal(valid, np.isfinite(axis[k])) for k in agreement.SCORES[:2])
        and agreement.report(axis, close, keep) == prior["all"]
        and m.dx.sha(close) == prior["close_sha256"],
        "LEADS_REPLAY",
    )
    annual = {}
    for y in YEARS:
        year = p["axes"][y]
        use = (
            keep
            & (rows >= year["first_source_row"])
            & (rows <= year["last_source_row"])
        )
        need(
            agreement.report(axis, close, use) == prior["years"][y], "LEADS_REPLAY_" + y
        )
        annual[y] = path_grid(
            price,
            present,
            opened,
            offset[use],
            axis["last"][use],
            end[use],
            code[use],
            len(LEADS),
        )
    out = dict(
        years=annual,
        first_order=list(m.dm.CLASSES),
        close_order=list(CLOSE),
        clock_fields=list(CLOCK),
        cohorts=["retained", "comparable"],
        control_sha256=m.dx.sha(close),
        minimum_separation_ns=lower,
        checkpoint_sha256=prior["checkpoint_sha256"],
        source_rows_sha256=m.dx.sha(rows),
        checkpoint_loaded=False,
        model_weights_unchanged=True,
        reference_replay=True,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        native_forwards=0,
        sequence_forwards=0,
        gradient_calls=0,
        optimizer_updates=0,
        limitation="Clock includes the +5 anchor only in its first row. Counts start at +10. Comparable means the issue clock allows a first-side score and the last M5 move is known nonzero. Outcomes do not filter the initial cohort. Other leads are coverage checks only. TRAIN reuse and overlapping paths preclude an edge claim.",
    )
    check_result(out, p)
    return out
