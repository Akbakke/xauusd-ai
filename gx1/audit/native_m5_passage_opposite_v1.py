"""Measure the ordered second barrier after a unique first hit on frozen TRAIN."""

from pathlib import Path


import numpy as np
import pandas as pd

from gx1.audit import native_m5_passage_lead_coverage_v1 as leads

purged, offsets, m = leads.purged, leads.offsets, leads.m
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_OPPOSITE_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(leads.ROOT / "TERMINAL.json"),
    sha256="199bdfb85d5643fdfe85c6c1239ebc7c8f0dfd0b5d8121805c3132d90ec195ac",
)
TF = ("M5", "M15", "H1", "H4", "D1")
YEARS = tuple(map(str, a.TRAIN))
LEADS = tuple(range(5, 1441, 5))
STATES = (*m.dm.CLASSES, "up_down", "down_up", "up_censored", "down_censored")
PROJECT = (0, 1, 2, 3, 4, 1, 2, 1, 2)


def sources():
    return sorted(
        [
            *leads.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_opposite_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[leads.NAME.lower()]
    old = x.m.closed(policy, leads.NAME, PARENT)
    prev = read(lane["plan"], leads.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_lead_coverage"]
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
        and leads.check_result(old, prev)
        and proof["decision"]
        == "PRESERVE_WEEKLY_CLOCK_AND_SEPARATE_PATH_SUPPORT_NO_EDGE"
        and proof["validation"]["mismatches"] == 0
        and proof["summary"]["all"]["samples"]["60"]["comparable"]["pairs"] == 208612
        and tuple(a.base.TIMEFRAMES) == TF
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and prev["distance"] == a.first.hit.THRESHOLD == 0.5
        and prev["minutes"] == list(LEADS)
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
        "OPPOSITE_SCOPE",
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
        "OPPOSITE_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=leads.NAME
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
        and prev["parent_terminal"] == leads.PARENT
        and prev["parent_result"]
        == goal["evidence"]["passage_close_agreement"]["result"],
        "OPPOSITE_BIND",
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
        agreement_result=prev["parent_result"],
        question="How often does a later M5 bar reach the opposite side of the same anchored band, even if the close still agrees with the first hit?",
        metrics="All 288 issue leads. Keep +5 as the anchor only. Continue observing the other 0.5 ATR barrier after a unique first side until the first missing expected open. Separate no hit, same bar, ordered pairs, censored and still one-sided paths. Count second exposures by initial side. On identical comparable pairs, split agreement by second hit. Reproduce the entire prior grid and the matched +10 by +60 table.",
        stop="No change to labels, training, threshold or horizon selection, model calls, DEV scoring or TEST. Stop on any disagreement with LEAD_COVERAGE.",
        estimate="One linear TRAIN pass over the same two inputs, about 15 to 90 seconds allowing for the additional second-barrier counts.",
    )


def ordered(
    price, high, low, present, opened, offset, last, end, code, width, steps, prior
):
    """Continue after a unique first bar. A gap censors only unresolved events."""
    need(
        price.shape == high.shape == low.shape == present.shape == opened.shape
        and offset.shape == last.shape == end.shape == code.shape == width.shape
        and (offset >= 0).all()
        and offset.max() + steps <= len(price)
        and not (present & ~opened).any()
        and np.array_equal(np.isfinite(price), present)
        and np.isfinite(high[present]).all()
        and np.isfinite(low[present]).all()
        and (low[present] > 0).all()
        and (high[present] >= price[present]).all()
        and (low[present] <= price[present]).all()
        and np.isfinite(width).all()
        and (width > 0).all(),
        "OPPOSITE_GRID",
    )
    anchor = price[offset]
    eligible = np.abs(last) == 1
    seen = np.zeros(len(offset), bool)
    gap = seen.copy()
    state = np.full(len(offset), 4)
    totals = []
    risk = []
    pairs = []
    matched = None
    for k in range(steps):
        at = offset + k
        obs = present[at]
        active = opened[at]
        issued = first_risk = np.zeros(len(offset), bool)
        if k:
            seen |= active
            issued = opened[offset] & seen
            first_risk = active & opened[offset] & (end >= k + 1)
            first = m.dm.state(end, code, k + 1)
            close = leads.classify(anchor, price[at], gap)
            comp = issued & eligible
            reference = [
                leads.frequencies(first, close),
                leads.frequencies(first[comp], close[comp]),
            ]
            need(np.array_equal(reference, prior["counts"][k - 1]), "OPPOSITE_PRIOR")
            up = state == 1
            down = state == 2
            risk.append([int((mask & obs).sum()) for mask in (up, down)])
            hit = obs & (
                (up & (anchor - low[at] >= width))
                | (down & (high[at] - anchor >= width))
            )
            # The previous state excludes same-bar ties, earlier gaps and repeat touches.
            state = np.where(state >= 5, state, first)
            state[hit] += 4
            state[(up | down) & active & ~obs] += 6
            need(
                np.array_equal(np.take(PROJECT, state), first)
                and not ((up | down) & gap).any(),
                "OPPOSITE_ORDER",
            )
            totals.append(np.bincount(state, minlength=len(STATES)))
            pair = comp & ((first == 1) | (first == 2)) & ((close == 1) | (close == 2))
            agree = first == close
            second = (state == 5) | (state == 6)
            need(not (pair & (state > 6)).any(), "OPPOSITE_PAIR")
            key = 4 * (first[pair] - 1) + 2 * second[pair] + agree[pair]
            pairs.append(np.bincount(key, minlength=8).reshape(2, 2, 2))
            if k == 1:
                early = pair
                initial = agree
            if k == 11:
                both = early & pair
                matched = (
                    np.bincount(2 * initial[both] + agree[both], minlength=4)
                    .reshape(2, 2)
                    .tolist()
                )
        values = [
            int(mask.sum())
            for mask in (obs, ~active, active & ~obs, issued, first_risk)
        ]
        need(values == prior["clock"][k], "OPPOSITE_CLOCK")
        gap |= active & ~obs
    return dict(
        states=np.asarray(totals).tolist(),
        second_risk=risk,
        pairs=np.asarray(pairs).tolist(),
        matched=matched,
    )


def validate(row, prior, steps):
    s, r, c = (np.asarray(row[k]) for k in ("states", "second_risk", "pairs"))
    ref_counts = np.asarray(prior["counts"])
    need(
        s.shape == (steps - 1, 9)
        and r.shape == (steps - 1, 2)
        and c.shape == (steps - 1, 2, 2, 2)
        and all(v.dtype.kind == "i" and (v >= 0).all() for v in (s, r, c)),
        "OPPOSITE_COUNTS",
    )
    prev = np.vstack((np.zeros((1, 2), int), s[:-1, 1:3]))
    delta = np.diff(s[:, 5:], axis=0, prepend=np.zeros((1, 4), int))
    need(
        np.array_equal(s @ np.eye(5, dtype=int)[list(PROJECT)], ref_counts[:, 0].sum(2))
        and (delta >= 0).all()
        and (delta[:, :2] <= r).all()
        and (delta[:, 2:] + r <= prev).all()
        and np.all(
            r.sum(1) + np.array(prior["clock"])[1:, 4]
            <= np.array(prior["clock"])[1:, 0]
        ),
        "OPPOSITE_SUPPORT",
    )
    for i in range(2):
        expected = ref_counts[:, 1, i + 1, [2 - i, 1 + i]]
        need(
            np.array_equal(c[:, i].sum(1), expected)
            and (c[:, i, 0].sum(1) <= s[:, 1 + i]).all()
            and (c[:, i, 1].sum(1) <= s[:, 5 + i]).all(),
            "OPPOSITE_MATCH",
        )
    return True


def check_result(out, p):
    prior = read(p["parent_result"])
    cross = read(ref(h.POLICY))["current_work"]["direction_low_adverse_work"][
        "paired_path_goal"
    ]["evidence"]["passage_lead_coverage"]["validation"]["crosscheck"]
    need(
        p["parent_terminal"] == PARENT
        and p["minutes"] == list(LEADS)
        and p["distance"] == 0.5
        and p["inputs"] == read(p["parent_plan"])["inputs"]
        and all(
            out[k] == prior[k]
            for k in (
                "control_sha256",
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
        and out["state_order"] == list(STATES)
        and set(out["years"]) == set(YEARS),
        "OPPOSITE_RESULT",
    )
    for y in YEARS:
        row = out["years"][y]
        need(
            row["matched"] == cross[y][3]
            and validate(row, prior["years"][y], len(LEADS)),
            "OPPOSITE_YEAR",
        )
    return True


def measure(p, guard):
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
        "OPPOSITE_ROWS",
    )
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = a.source._dynamic_train_prefix(
        a.base.raw_owner.load_tape({"inputs": p["raw"]}), a.base.FIT_END
    )
    guard["active_inputs"] = []
    need(
        leads.agreement.signs.raw_clocks(tape)
        and np.array_equal(
            leads.agreement.signs.last_adjacent(issue, tape, rows), axis["last"]
        ),
        "OPPOSITE_SIGN",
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
        "OPPOSITE_FIRST",
    )
    ix = offset[:, None] + np.arange(12)
    valid = opened[offset] & opened[ix[:, 1:]].any(1)
    close = leads.agreement.price_side(price[ix], present[ix], opened[ix])
    need(
        all(
            np.array_equal(valid, np.isfinite(axis[k]))
            for k in leads.agreement.SCORES[:2]
        )
        and leads.agreement.report(axis, close, keep) == prior["all"]
        and m.dx.sha(close) == prior["close_sha256"],
        "OPPOSITE_REPLAY",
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
            leads.agreement.report(axis, close, use) == prior["years"][y],
            "OPPOSITE_REPLAY_" + y,
        )
        annual[y] = ordered(
            price,
            tape.ohlc[at, 1],
            tape.ohlc[at, 2],
            present,
            opened,
            offset[use],
            axis["last"][use],
            end[use],
            code[use],
            z["atr_asof"][use] * p["distance"],
            len(LEADS),
            reference["years"][y],
        )
    out = dict(
        years=annual,
        state_order=list(STATES),
        pair_axes=[
            ["first_up", "first_down"],
            ["one_side", "opposite_later"],
            ["disagree", "agree"],
        ],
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
        limitation="States, second risk and matched pairs start at +10. Second risk counts open bars after a unique first hit until opposite hit or first gap. Pairs use the unchanged comparable continuous nonzero cohort from LEAD_COVERAGE. Descriptive retained TRAIN observations only, with no forecast filtering or execution evidence.",
    )
    check_result(out, p)
    return out
