"""Disentangle clock, price activity and directional ranking in the recorded +60 TRAIN cohort."""

from pathlib import Path


import numpy as np
import pandas as pd
import torch

from gx1.audit import native_m5_passage_solo_rank_v1 as solo_rank

ordered_check = solo_rank.ordered_check
purged, offsets, m = solo_rank.purged, solo_rank.offsets, solo_rank.m
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_PATH_CONTEXT_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(solo_rank.ROOT / "TERMINAL.json"),
    sha256="957f09cedf3bee308a32a9312812aea671b09b0ae5557d11d7bc124ebc8d2bb7",
)
TF = ("M5", "M15", "H1", "H4", "D1")
YEARS = tuple(map(str, a.TRAIN))
LEADS = tuple(range(5, 1441, 5))
agreement = solo_rank.agreement
ARMS = offsets.ARMS
SIDES = solo_rank.SIDES
SCORES = (*ARMS, "quiet")
CLOCKS = ("month_sign", "paired_rows", "month_sign_ny")


def sources():
    return sorted(
        [
            *solo_rank.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_path_context_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[solo_rank.NAME.lower()]
    old = x.m.closed(policy, solo_rank.NAME, PARENT)
    prev = read(lane["plan"], solo_rank.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_solo_rank"]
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
        and solo_rank.check_result(old, prev)
        and proof["decision"] == "DOWN_ONLY_SEQUENCE_RANK_PASSES_TRAIN_ONLY_NO_EDGE"
        and proof["validation"]["max_error"] == 0
        and proof["sides"]["down_only"]["sequence"]["passed"]
        and old["comparable"] == 235046
        and tuple(a.base.TIMEFRAMES) == TF
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and prev["distance"] == a.first.hit.THRESHOLD == 0.5
        and prev["minutes"] == [60]
        and prev["maximum_native_forwards"] == prev["maximum_sequence_forwards"] == 0
        and prev["gradient_calls"] == old["gradient_calls"] == 0
        and prev["maximum_invocations"] == 1
        and prev["output_names"] == []
        and prev["training_authorized"]
        is prev["TEST_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is False
        and prev["optimizer_updates"] == 0,
        "PATH_CONTEXT_SCOPE",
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
        "PATH_CONTEXT_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=solo_rank.NAME
    )
    need(
        prev["inputs"]
        == {offsets.SCORES: proof["score_archive"], "raw_tape": proof["raw_tape"]}
        and prev["data_plan"] == read(prev["data_result"])["plan"]
        and proof["raw_tape"]
        == prev["raw"]["raw_tape"]
        == read(prev["raw"]["raw_result"])["target_tape"]
        and proof["checkpoint_sha256"]
        == old["checkpoint_sha256"]
        == read(prev["long_result"])["final_sha256"]
        and prev["gap"] == purged.GAP == a.risk.H
        and prev["axes"] == read(prev["purge_plan"])["axes"]
        and prev["parent_terminal"] == solo_rank.PARENT
        and prev["parent_result"] == goal["evidence"]["passage_ordered_check"]["result"]
        and prev["seed"] == m.b.SEED
        and prev["quarter_draws"] == m.b.DRAWS,
        "PATH_CONTEXT_BIND",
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
        minutes=[60],
        gradient_calls=0,
        ordered_result=prev["parent_result"],
        question="Does the +60 DOWN-only ranking survive exact issue-time matching and beat a direction-free measure of quiet prices on identical pairs?",
        metrics="First reproduce every monthly pair count and doubled win by negative state from SOLO_RANK for both arms, within last adjacent M5 sign. Match additionally within exact New York five-minute issue slot. Recompute the base comparison on those still paired to isolate support changes. Compare to minus last fully closed M5 high-low over its as-of ATR14. Report unused rows, ties, all nine states, paired 16-quarter draws and calendar years on the same pairs. Contrast DOWN-only versus UP-only with both one-sided outcomes versus two-sided paths, using a constant orientation toward DOWN for this latter activity diagnostic.",
        criterion="Each original oriented score must exceed both 0.5 and the quiet reference in each year and at the paired 2.5th percentile for both one-sided targets after matching. Also require pure DOWN versus UP above 0.5 each year and at the 2.5th percentile. Exploratory TRAIN only.",
        stop="Stop on any replay discrepancy. No threshold, score selection, new forecasts, gradients, training, DEV, TEST or trading.",
        estimate="Single CPU TRAIN replay of two existing inputs, about 20 to 120 seconds.",
    )


def ny_slot(issue):
    need(
        issue.ndim == 1
        and len(issue) > 0
        and np.all(issue % a.base.BAR == 0)
        and np.all(np.diff(issue) > 0),
        "CONTEXT_ISSUE",
    )
    stamp = pd.to_datetime(issue, utc=True).tz_convert("America/New_York")
    return np.asarray(stamp.hour * 12 + stamp.minute // 5, np.int64)


def quietness(tape, issue, rows, atr):
    ix = np.searchsorted(tape.issue_ns, issue)
    need(
        (ix < len(tape.issue_ns)).all()
        and np.array_equal(tape.issue_ns[ix], issue)
        and np.array_equal(tape.bars_by_timeframe["M5"].available_ns[ix], issue)
        and np.array_equal(tape.source_row[ix], rows)
        and atr.shape == issue.shape
        and np.isfinite(atr).all()
        and (atr > 0).all(),
        "CONTEXT_ASOF",
    )
    spread = tape.ohlc[ix, 1] - tape.ohlc[ix, 2]
    need(np.isfinite(spread).all() and (spread >= 0).all(), "CONTEXT_RANGE")
    return -spread / atr


def pairs(groups, state, scores, side):
    """One row per negative state. Columns are pairs, three doubled wins and three ties."""
    yes, unknown = solo_rank.labels(state, side)
    need(
        groups.shape == state.shape
        and scores.shape == (len(state), 3)
        and np.isfinite(scores).all(),
        "CONTEXT_SCORES",
    )
    known = np.flatnonzero(~unknown)
    idx = known[np.argsort(groups[known], kind="stable")]
    table = np.zeros((9, 7), np.int64)
    paired = np.zeros(len(state), bool)
    for group in np.split(idx, 1 + np.flatnonzero(np.diff(groups[idx]))):
        positive = yes[group]
        n = int(positive.sum())
        if n == 0 or n == len(group):
            continue
        paired[group] = True
        neg = group[~positive]
        kind = state[neg]
        np.add.at(table[:, 0], kind, n)
        pos = np.sort(scores[group[positive]], axis=0)
        for k in range(3):
            v = scores[neg, k]
            low = np.searchsorted(pos[:, k], v, "left")
            high = np.searchsorted(pos[:, k], v, "right")
            np.add.at(table[:, k + 1], kind, 2 * n - low - high)
            np.add.at(table[:, k + 4], kind, high - low)
    return table, paired


def month(last, slot, state, scores, side):
    need(
        last.shape == slot.shape == state.shape
        and np.isin(last, [-1, 1]).all()
        and ((slot >= 0) & (slot < 288)).all(),
        "CONTEXT_SLOT",
    )
    base, full = pairs(last, state, scores, side)
    exact, subset = pairs(slot * 2 + (last > 0), state, scores, side)
    same, reused = pairs(last[subset], state[subset], scores[subset], side)
    need(full[subset].all() and reused.all(), "CONTEXT_SHARED_ROWS")
    return dict(
        month_sign=base.tolist(),
        paired_rows=same.tolist(),
        month_sign_ny=exact.tolist(),
        by_state=np.bincount(state[subset], minlength=9).tolist(),
        base_by_state=np.bincount(state[full], minlength=9).tolist(),
    )


def checked(item, side, parent):
    states = np.array(parent["states"])
    kept = np.asarray(item["by_state"])
    base = np.asarray(item["base_by_state"])
    need(
        kept.shape == base.shape == states.shape == (9,)
        and (kept >= 0).all()
        and (kept <= base).all()
        and (base <= states).all()
        and not base[[4, side + 6]].any(),
        "CONTEXT_COVERAGE",
    )
    tables = np.array([item[k] for k in CLOCKS])
    need(
        tables.shape == (3, 9, 7)
        and np.issubdtype(tables.dtype, np.integer)
        and (tables >= 0).all()
        and not tables[:, [side, 4, side + 6]].any(),
        "CONTEXT_TABLE",
    )
    n = tables[:, :, :1]
    wins = tables[:, :, 1:4]
    ties = tables[:, :, 4:]
    need(
        (n[:-1] >= n[1:]).all()
        and (ties <= wins).all()
        and (wins + ties <= 2 * n).all()
        and not ((wins - ties) % 2).any()
        and (n[0, :, 0] <= base[side] * base).all()
        and (n[1, :, 0] <= kept[side] * kept).all()
        and (n[2, :, 0] >= np.where(np.arange(9) == side, 0, kept)).all()
        and n[2].sum() >= kept[side],
        "CONTEXT_PAIRS",
    )
    for k, arm in enumerate(ARMS):
        need(
            np.array_equal(tables[0][:, [0, k + 1]], parent["by_negative"][arm]),
            "CONTEXT_ORIGINAL",
        )
    return tables


def rates(v):
    auc = v[..., 1:4] / (2 * v[..., :1])
    return np.concatenate((auc, auc[..., :2] - auc[..., 2:3]), axis=-1)


def report(table, draws):
    quarter = np.pad(table, ((1, 0), (0, 0))).reshape(16, 3, 7).sum(1)
    need((quarter[:, 0] > 0).all(), "CONTEXT_SUPPORT")
    values = quarter.sum(0)
    annual = rates(quarter.reshape(4, 4, 7).sum(1))
    low, high = np.quantile(rates(quarter[draws].sum(1)), [0.025, 0.975], axis=0)
    threshold = np.array([0.5, 0.5, 0.5, 0, 0])
    return dict(
        pairs=int(values[0]),
        ties=values[4:].tolist(),
        estimate=rates(values).tolist(),
        lower=low.tolist(),
        upper=high.tolist(),
        years=annual.tolist(),
        quarters_above=(rates(quarter) > threshold).sum(0).tolist(),
        stable=((annual > threshold).all(0) & (low > threshold)).tolist(),
    )


def summarize(ledger, prior):
    need(tuple(sorted(ledger)) == offsets.MONTHS, "CONTEXT_MONTHS")
    by_side = {}
    coverage = {}
    for name, side in SIDES.items():
        original = prior["sides"][name]
        by_side[name] = np.array(
            [
                checked(ledger[key][name], side, original["ledger"]["months"][key])
                for key in offsets.MONTHS
            ]
        )
        full, used = [
            np.array([ledger[key][name][field] for key in offsets.MONTHS]).sum(0)
            for field in ("base_by_state", "by_state")
        ]
        coverage[name] = dict(
            known=original["known"],
            positive=original["positive"],
            unknown=original["unknown"],
            base_rows=int(full.sum()),
            matched_rows=int(used.sum()),
            matched_positive=int(used[side]),
            lost=int(original["known"] - used.sum()),
        )
    draws = np.random.default_rng(m.b.SEED).integers(16, size=(m.b.DRAWS, 16))
    out = {}
    for k, clock in enumerate(CLOCKS):
        up, down = by_side["up_only"][:, k], by_side["down_only"][:, k]
        # With side-specific retention the two reduced base cohorts can differ.
        if clock != "paired_rows":
            need(
                np.array_equal(up[:, 2, :3], down[:, 1, :3])
                and np.array_equal(up[:, 2, 4:], down[:, 1, 4:])
                and np.array_equal(up[:, 2, 3] + down[:, 1, 3], 2 * down[:, 1, 0]),
                "CONTEXT_SYMMETRY",
            )
        single = up[:, [3, 5, 6]].sum(1)
        # For either one-sided path versus two hits use the fixed DOWN orientation.
        single[:, 1:3] = 2 * single[:, :1] - single[:, 1:3]
        single += down[:, [3, 5, 6]].sum(1)
        out[clock] = {
            tag: report(records, draws)
            for tag, records in (
                ("up_only", up.sum(1)),
                ("down_only", down.sum(1)),
                ("down_vs_up", down[:, 1]),
                ("single_vs_both", single),
            )
        }
    matched = out["month_sign_ny"]
    passes = {
        arm: all(
            matched[name]["stable"][i] and matched[name]["stable"][i + 3]
            for name in SIDES
        )
        and matched["down_vs_up"]["stable"][i]
        for i, arm in enumerate(ARMS)
    }
    return dict(
        coverage=coverage,
        comparisons=out,
        passed=passes,
        columns=[*SCORES, "compact_minus_quiet", "sequence_minus_quiet"],
    )


def check_result(out, p):
    prior = read(p["parent_result"])
    need(
        p["parent_terminal"] == PARENT
        and p["minutes"] == [60]
        and all(
            out[k] == prior[k]
            for k in (
                "checkpoint_sha256",
                "source_rows_sha256",
                "minimum_separation_ns",
                "control_sha256",
                "state_order",
                "state_sha256",
                "comparable_sha256",
                "comparable",
            )
        )
        and out["gradient_calls"]
        == out["optimizer_updates"]
        == out["native_forwards"]
        == out["sequence_forwards"]
        == p["gradient_calls"]
        == 0
        and out["training_authorized"]
        is out["selection"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is out["checkpoint_loaded"]
        is False
        and out["reference_replay"] is out["model_weights_unchanged"] is True
        and out["summary"] == summarize(out["ledger"], prior),
        "CONTEXT_RESULT",
    )
    return True


def replay_grid(p, guard, prior, reference, original):
    """Recover the same frozen +60 issue cohort for paired and chronological checks."""
    axis = a.load_named(p["inputs"][offsets.SCORES], guard, offsets.FIELDS)
    offsets.check_arrays(axis, read(p["score_result"])["outputs"][offsets.SCORES], axis)
    used, rows = purged.positions(p["axes"], p["blocks"])
    issue = axis["issue"]
    keep, lower = purged.separated(rows, issue, used)
    need(
        np.array_equal(rows, axis["source_rows"])
        and m.dx.sha(rows) == prior["source_rows_sha256"],
        "CONTEXT_ROWS",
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
        "CONTEXT_SIGN",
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
        "CONTEXT_FIRST",
    )
    ix = offset[:, None] + np.arange(12)
    valid = opened[offset] & opened[ix[:, 1:]].any(1)
    close = agreement.price_side(price[ix], present[ix], opened[ix])
    need(
        all(np.array_equal(valid, np.isfinite(axis[k])) for k in agreement.SCORES[:2])
        and agreement.report(axis, close, keep) == prior["all"]
        and m.dx.sha(close) == prior["close_sha256"],
        "CONTEXT_REPLAY",
    )

    torch.set_num_threads(1)

    states = np.full(len(issue), -1, np.int64)
    ids = np.flatnonzero(keep)
    batch = ordered_check.BATCH
    for start in range(0, len(ids), batch):
        i = ids[start : start + batch]
        slots = offset[i, None] + np.arange(len(LEADS))
        loc = at[slots]
        states[i] = ordered_check.facts(
            present[slots],
            opened[slots],
            tape.ohlc[loc, 1],
            tape.ohlc[loc, 2],
            price[offset[i]],
            z["atr_asof"][i] * p["distance"],
            end[i],
            code[i],
        )[-1]
    for y in (*YEARS, "all"):
        use = (
            keep
            if y == "all"
            else keep
            & (rows >= p["axes"][y]["first_source_row"])
            & (rows <= p["axes"][y]["last_source_row"])
        )
        record = reference["all"] if y == "all" else reference["years"][y]
        replay = ordered_check.choices(axis, use, states, close)
        need(replay == {k: record[k] for k in replay}, "CONTEXT_CHOICES_" + y)
    eligible = keep & valid & (np.abs(axis["last"]) == 1)
    ids = np.flatnonzero(eligible)
    tm = issue[ids]
    slot = ny_slot(tm)
    quiet = quietness(tape, tm, rows[ids], z["atr_asof"][ids])
    dates = tm.view("datetime64[ns]").astype("datetime64[M]")
    need(
        tuple(map(str, np.unique(dates))) == offsets.MONTHS
        and m.dx.sha(states[ids]) == original["state_sha256"]
        and m.dx.sha(rows[ids]) == original["comparable_sha256"],
        "CONTEXT_SELECTION",
    )
    cohort = axis, ids, dates, states, slot, quiet, close, lower
    grid = tape, at, offset, opened, present, price, z["atr_asof"] * p["distance"], end, code
    return cohort, grid


def replay_cohort(p, guard, prior, reference, original):
    return replay_grid(p, guard, prior, reference, original)[0]


def measure(p, guard):
    prior = read(p["agreement_result"])
    reference = read(p["ordered_result"])
    original = read(p["parent_result"])
    axis, ids, dates, states, slot, quiet, close, lower = replay_cohort(
        p, guard, prior, reference, original
    )
    rows = axis["source_rows"]
    ledger = {}
    for key in offsets.MONTHS:
        mask = dates == np.datetime64(key, "M")
        i = ids[mask]
        group = {}
        for name, side in SIDES.items():
            parent = original["sides"][name]["ledger"]["months"][key]
            need(
                np.bincount(states[i], minlength=9).tolist() == parent["states"],
                "CONTEXT_COUNTS",
            )
            orient = 1 if side == 1 else -1
            scores = np.column_stack(
                [*(orient * axis[k][i] for k in ARMS), quiet[mask]]
            )
            group[name] = month(axis["last"][i], slot[mask], states[i], scores, side)
        ledger[key] = group
    out = dict(
        ledger=ledger,
        summary=summarize(ledger, original),
        slot_sha256=m.dx.sha(slot),
        quiet_sha256=m.dx.sha(quiet),
        comparable=len(ids),
        comparable_sha256=m.dx.sha(rows[ids]),
        state_sha256=m.dx.sha(states[ids]),
        state_order=reference["state_order"],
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
        limitation="Reused TRAIN. Scores are for first side, never calibrated probabilities of a one-sided path. Quiet prices and clock matching do not establish causality. Resampling respects quarter blocks but does not prove independence or economic value.",
    )
    check_result(out, p)
    return out
