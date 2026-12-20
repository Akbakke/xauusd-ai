"""Verify +60 TRAIN ranking on one side versus all decidable paths."""

from pathlib import Path


import numpy as np
import pandas as pd
import torch

from gx1.audit import native_m5_passage_ordered_check_v1 as ordered_check

purged, offsets, m = ordered_check.purged, ordered_check.offsets, ordered_check.m
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_SOLO_RANK_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(ordered_check.ROOT / "TERMINAL.json"),
    sha256="e7a8037e78a81dda82352946c6fc8fd4a6912d83bc76f566033902476ef84910",
)
TF = ("M5", "M15", "H1", "H4", "D1")
YEARS = tuple(map(str, a.TRAIN))
LEADS = tuple(range(5, 1441, 5))
agreement = ordered_check.agreement
ARMS = offsets.ARMS
SIDES = {"up_only": 1, "down_only": 2}


def sources():
    return sorted(
        [
            *ordered_check.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_solo_rank_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[ordered_check.NAME.lower()]
    old = x.m.closed(policy, ordered_check.NAME, PARENT)
    prev = read(lane["plan"], ordered_check.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_ordered_check"]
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
        and ordered_check.check_result(old, prev)
        and proof["decision"] == "ORDERED_LOSS_VERIFIED_NO_STABLE_DIRECTION"
        and proof["validation"]["mismatches"] == 0
        and proof["all_issue_bounds"]["decision"]
        == "INCONSISTENT_DIRECTION_ACROSS_YEARS_NO_EDGE"
        and old["all"]["comparable"] == 235046
        and old["all"]["one_sided"] == 92146
        and tuple(a.base.TIMEFRAMES) == TF
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and prev["distance"] == a.first.hit.THRESHOLD == 0.5
        and prev["minutes"] == list(LEADS)
        and prev["maximum_native_forwards"] == prev["maximum_sequence_forwards"] == 0
        and old["parameter_gradient_calls"] == 0
        and prev["gradient_calls"] == old["gradient_calls"] == 721
        and prev["maximum_invocations"] == 1
        and prev["output_names"] == []
        and prev["training_authorized"]
        is prev["TEST_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is False
        and prev["optimizer_updates"] == 0,
        "SOLO_RANK_SCOPE",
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
        "SOLO_RANK_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=ordered_check.NAME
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
        and prev["parent_terminal"] == ordered_check.PARENT
        and prev["parent_result"] == goal["evidence"]["passage_opposite"]["result"]
        and prev["seed"] == m.b.SEED
        and prev["quarter_draws"] == m.b.DRAWS,
        "SOLO_RANK_BIND",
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
        question="Do archived first-side scores rank UP-only and DOWN-only by +60 against every decidable alternative, even within issue month and adjacent M5 sign?",
        metrics="Retain the exact ORDERED_CHECK cohort and nine states. A first UP followed by censoring cannot be DOWN-only and vice versa. Exclude unknown first or unresolved same side from the corresponding ranking. Use unaltered signed scores for UP and their negatives for DOWN. Compare only like dates and signs between scores. Report full issue counts, losses of support, day and month AUC within last sign, negative class contributions, all twelve fixed offsets, annual results and paired calendar-quarter resampling. Bound sign of excess wins under arbitrary completions of the missing labels.",
        criterion="Per arm require both directions to pass the original PURGED_SIDE calendar stability checks, plus positive worst-case excess wins within month and last sign. TRAIN diagnostic only. No threshold or horizon selection.",
        stop="Replay original choice ledgers before comparison. No new forecasts, gradients, model calls, fitting, DEV scoring, TEST or trading.",
        estimate="Single CPU TRAIN replay from the two existing inputs. About 20 to 120 seconds including month, day and offset rankings.",
    )


def labels(state, side):
    """An earlier opposite hit excludes the requested side even if a later bar is missing."""
    need(side in (1, 2) and np.isin(state, np.arange(9)).all(), "SOLO_STATE")
    return state == side, (state == 4) | (state == side + 6)


def contributions(score, state, side):
    """Group the known pairs by negative state and bound wins minus losses.

    With all rows included the net wins of a positive are its count of
    lower scores minus higher scores. Comparisons between positives cancel.
    Each missing label can therefore add its signed rank or zero.
    """
    yes, unknown = labels(state, side)
    need(score.shape == yes.shape and np.isfinite(score).all(), "SOLO_SCORES")
    values = np.sort(score)
    rank = (
        np.searchsorted(values, score, "left")
        + np.searchsorted(values, score, "right")
        - len(score)
    )
    margin = int(rank[yes].sum())
    extra = rank[unknown]
    bounds = [
        margin + int(extra[extra < 0].sum()),
        margin + int(extra[extra > 0].sum()),
    ]
    pos = np.sort(score[yes])
    known = ~(yes | unknown)
    neg = score[known]
    wins = (
        2 * len(pos)
        - np.searchsorted(pos, neg, "left")
        - np.searchsorted(pos, neg, "right")
    )
    pairs = np.zeros((9, 2), np.int64)
    np.add.at(pairs[:, 0], state[known], len(pos))
    np.add.at(pairs[:, 1], state[known], wins)
    return pairs, bounds


def diagnostic(axis, state, eligible, side):
    positive, unknown = labels(state[eligible], side)
    ids = np.flatnonzero(eligible)
    chosen = ids[~unknown]
    orient = 1 if side == 1 else -1
    signed = {k: orient * axis[k] for k in ARMS}
    # Use the existing purged calendar and its fixed offset grid with a new binary event.
    data = dict(
        signed,
        issue=axis["issue"],
        last=axis["last"],
        control=(state == side).astype(int),
    )
    use = np.zeros(len(state), bool)
    use[chosen] = True
    ledger = purged.monthly_grid(data, use)
    timeline = axis["issue"][ids].view("datetime64[ns]").astype("datetime64[M]")
    need(tuple(map(str, np.unique(timeline))) == offsets.MONTHS, "SOLO_DATES")
    for key, row in ledger["months"].items():
        group = ids[timeline == np.datetime64(key, "M")]
        row["states"] = np.bincount(state[group], minlength=9).tolist()
        row["by_negative"] = {}
        row["bounds"] = {}
        for arm in ARMS:
            pairs = np.zeros((9, 2), np.int64)
            bounds = np.zeros(2, np.int64)
            for sign in (-1, 1):
                part = group[axis["last"][group] == sign]
                c, b = contributions(signed[arm][part], state[part], side)
                pairs += c
                bounds += b
            row["by_negative"][arm] = pairs.tolist()
            row["bounds"][arm] = bounds.tolist()
    return dict(
        ledger=ledger,
        positive=int(positive.sum()),
        unknown=int(unknown.sum()),
        known=len(chosen),
        source_sha256=m.dx.sha(axis["source_rows"][chosen]),
        positive_sha256=m.dx.sha(axis["source_rows"][ids[positive]]),
        unknown_sha256=m.dx.sha(axis["source_rows"][ids[unknown]]),
    )


def summarize(item, side, prior):
    ledger = item["ledger"]
    need(tuple(sorted(ledger["months"])) == offsets.MONTHS, "SOLO_MONTHS")
    grid = []
    daily = []
    counts = []
    days = unpaired = 0
    for name in offsets.MONTHS:
        row = ledger["months"][name]
        entries = np.asarray(row["grid"])
        v = offsets.rows_checked(entries)
        d = np.array(row["day_counts"])
        states = np.array(row["states"])
        need(
            states.shape == (9,)
            and (states >= 0).all()
            and entries.shape == (13, 3, 5)
            and np.array_equal(entries[0, :, :2], entries[1:, :, :2].sum(0))
            and entries[0, 0, 0] == states.sum() - states[4] - states[6 + side]
            and entries[0, 0, 1] == states[side]
            and d.shape == (5, 3)
            and (d >= 0).all()
            and (d[:, 1:] <= 2 * d[:, :1]).all()
            and np.array_equal(d[1] + d[2], d[3])
            and np.array_equal(d[3] + d[4], d[0])
            and (d[:, 0] <= v[0, :, 0]).all(),
            "SOLO_SUPPORT",
        )
        for i, arm in enumerate(ARMS):
            c = np.array(row["by_negative"][arm])
            lo, hi = row["bounds"][arm]
            need(
                c.shape == (9, 2)
                and (c >= 0).all()
                and (c[:, 1] <= 2 * c[:, 0]).all()
                and not c[[side, 4, side + 6]].any()
                and c.sum(0).tolist() == v[0, 3, [0, 1 + i]].tolist()
                and lo <= hi,
                "SOLO_PAIRS",
            )
        counts.append(states)
        grid.append(v)
        daily.append(d)
        days += row["days"]
        unpaired += row["without_same_sign_pair"]
    counts = np.array(counts)
    grid = np.array(grid)
    for key in (*YEARS, "all"):
        prev = prior["all"] if key == "all" else prior["years"][key]
        rows = (
            counts
            if key == "all"
            else counts[[name.startswith(key) for name in offsets.MONTHS]]
        )
        need(
            np.array_equal(
                rows.sum(0), np.array(prev["scores"]["always_up"]["calls"]).sum(1)
            ),
            "SOLO_COUNTS",
        )
    need(
        item["positive"] == counts[:, side].sum()
        and item["unknown"] == counts[:, [4, 6 + side]].sum()
        and item["known"] + item["unknown"] == counts.sum(),
        "SOLO_AXIS",
    )
    out = offsets.summarize(grid, offsets.rows_checked(ledger["pooled"]))
    q = np.pad(daily, ((1, 0), (0, 0), (0, 0))).reshape(16, 3, 5, 3).sum(1)
    draws = np.random.default_rng(m.b.SEED).integers(16, size=(m.b.DRAWS, 16))
    lo, hi = np.quantile(offsets.rates(q[draws].sum(1)), [0.025, 0.975], axis=0)
    annual = offsets.rates(q.reshape(4, 4, 5, 3).sum(1))
    out.update(days=days, daily_unpaired=unpaired, daily_pairs=int(q[:, 3, 0].sum()))
    for i, arm in enumerate(ARMS):
        info = out[arm]
        bounds = np.array([ledger["months"][k]["bounds"][arm] for k in offsets.MONTHS])
        info["bounds"] = bounds.sum(0).tolist()
        info["daily"] = dict(
            auc=float(offsets.rates(q.sum(0))[3, i]),
            lower=float(lo[3, i]),
            upper=float(hi[3, i]),
            years=annual[:, 3, i].tolist(),
        )
        info["passes"] = bool(
            info["stable"]
            and lo[3, i] > 0.5
            and (annual[:, 3, i] > 0.5).all()
            and info["bounds"][0] > 0
        )
    return out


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
        and out["comparable"] == prior["all"]["comparable"]
        and set(out["sides"]) == set(SIDES),
        "SOLO_RESULT",
    )
    for name, side in SIDES.items():
        item = out["sides"][name]
        need(item["summary"] == summarize(item, side, prior), "SOLO_REPLAY")
    return True


def replay(p, guard):
    prior = read(p["agreement_result"])
    reference = read(p["parent_result"])
    axis = a.load_named(p["inputs"][offsets.SCORES], guard, offsets.FIELDS)
    offsets.check_arrays(axis, read(p["score_result"])["outputs"][offsets.SCORES], axis)
    used, rows = purged.positions(p["axes"], p["blocks"])
    issue = axis["issue"]
    keep, lower = purged.separated(rows, issue, used)
    need(
        np.array_equal(rows, axis["source_rows"])
        and m.dx.sha(rows) == prior["source_rows_sha256"],
        "SOLO_ROWS",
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
        "SOLO_SIGN",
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
        "SOLO_FIRST",
    )
    ix = offset[:, None] + np.arange(12)
    valid = opened[offset] & opened[ix[:, 1:]].any(1)
    close = agreement.price_side(price[ix], present[ix], opened[ix])
    need(
        all(np.array_equal(valid, np.isfinite(axis[k])) for k in agreement.SCORES[:2])
        and agreement.report(axis, close, keep) == prior["all"]
        and m.dx.sha(close) == prior["close_sha256"],
        "SOLO_REPLAY",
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
        need(replay == {k: record[k] for k in replay}, "SOLO_CHOICES_" + y)
    eligible = keep & valid & (np.abs(axis["last"]) == 1)
    return axis, keep, lower, close, states, eligible


def measure(p, guard):
    prior = read(p["agreement_result"])
    reference = read(p["parent_result"])
    axis, _, lower, close, states, eligible = replay(p, guard)
    rows = axis["source_rows"]
    sides = {}
    for name, side in SIDES.items():
        item = diagnostic(axis, states, eligible, side)
        item["summary"] = summarize(item, side, reference)
        sides[name] = item
    out = dict(
        sides=sides,
        comparable=int(eligible.sum()),
        comparable_sha256=m.dx.sha(rows[eligible]),
        state_sha256=m.dx.sha(states[eligible]),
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
        limitation="Reused TRAIN. Scores are for first side, never calibrated probabilities of a one-sided path. Bounds are net wins, not interval estimates. Resampling respects quarter blocks but does not prove independence or economic value.",
    )
    check_result(out, p)
    return out
