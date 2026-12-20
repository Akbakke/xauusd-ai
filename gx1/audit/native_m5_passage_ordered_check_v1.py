"""Verify ordered labels, conditional reference loss and archived choices on TRAIN."""

from pathlib import Path


import hashlib
import numpy as np
import pandas as pd
import torch

from gx1.audit import native_m5_passage_opposite_v1 as opposite
from gx1.models import native_m5_ordered_passage_v1 as ordered

purged, offsets, m = opposite.purged, opposite.offsets, opposite.m
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_ORDERED_CHECK_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(opposite.ROOT / "TERMINAL.json"),
    sha256="d3181daff814627f928c032ac9b84001ec5c091918ab01fdabf8a3b1e462bac3",
)
TF = ("M5", "M15", "H1", "H4", "D1")
YEARS = tuple(map(str, a.TRAIN))
LEADS = tuple(range(5, 1441, 5))
agreement = opposite.leads.agreement
BATCH = 256


def sources():
    return sorted(
        [
            *opposite.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_ordered_check_v1.py"),
            ref(Path(ordered.__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_ordered_passage_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[opposite.NAME.lower()]
    old = x.m.closed(policy, opposite.NAME, PARENT)
    prev = read(lane["plan"], opposite.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_opposite"]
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
        and opposite.check_result(old, prev)
        and proof["decision"] == "QUALIFY_OPPOSITE_SYNTHETIC_ONLY_NO_EDGE"
        and proof["validation"]["mismatches"] == 0
        and proof["hour"]["all"]["second"] == 96019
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
        "ORDERED_CHECK_SCOPE",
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
        "ORDERED_CHECK_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=opposite.NAME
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
        and prev["parent_terminal"] == opposite.PARENT
        and prev["parent_result"]
        == goal["evidence"]["passage_lead_coverage"]["result"],
        "ORDERED_CHECK_BIND",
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
        gradient_calls=sum(
            (sum(old["years"][y]["states"][0]) + BATCH - 1) // BATCH for y in YEARS[1:]
        ),
        ordered_reference=verified_reference(goal, pinned, proof),
        question="Does the new second loss reproduce the verified later events, and do the unchanged issue choices distinguish persistent one-sided paths at +60?",
        metrics="Retained TRAIN axis. Verify second exposures and events by side at every lead, all nine +60 groups and comparable agreement tables. Score only the fixed earlier-year time reference on 2022-24 and verify derivatives on fixed logits, never weights. Use the exact +60 archived choices. Keep all comparable cases and count by state. Report one-sided AUC, balanced accuracy and correct counts against always UP and adjacent M5 as hindsight diagnostics only.",
        stop="Stop on any state or mask drift, reference discrepancy or gradient mismatch. No model calls, horizon or score selection, fitting, DEV or TEST.",
        estimate="Single TRAIN pass over the same two inputs. CPU gradients on frozen reference logits only. About 30 to 150 seconds.",
    )


def verified_reference(goal, pinned, proof):
    evidence = goal["evidence"]["passage_ordered_synthetic"]
    check = evidence["reference_check"]
    ctrl = evidence["clock_control"]
    need(
        evidence["basis"] == ctrl["basis"] == proof["result"]
        and ctrl["decision"] == "KEEP_AS_TIME_REFERENCE_ONLY"
        and check["decision"] == "RESEARCH_BENCHMARK_ONLY_NO_TRAINING"
        and check["focused_tests_passed"] == 54
        and all(pinned[row["path"]] == row for row in check["sources"][:2])
        and all(
            row["passed"] for k in YEARS[1:] for row in ctrl["annual"][k]["by_side"]
        ),
        "ORDERED_REFERENCE",
    )
    return dict(logits=check["logit_sha256"], years=ctrl["annual"], batch=BATCH)


def baseline(p, annual, y):
    past = [v for v in YEARS if v < y]
    counts = sum(np.array(annual[v]["second_risk"])[1:] for v in past)
    hits = sum(np.diff(np.array(annual[v]["states"])[:, 5:7], axis=0) for v in past)
    z, missing, _ = ordered.inverse_age_reference(
        torch.tensor(counts),
        torch.tensor(hits),
        last_maturity_ns=max(p["axes"][v]["last_target_maturity_ns"] for v in past),
        first_issue_ns=p["axes"][y]["first_issue_ns"],
    )
    need(
        hashlib.sha256(z.numpy().tobytes()).hexdigest()
        == p["ordered_reference"]["logits"][y]
        and missing.sum(0).tolist() == [13, 13],
        "ORDERED_LOGITS",
    )
    return z, missing


def facts(observed, opened, high, low, anchor, width, end, code):
    need(
        not (observed & ~opened).any()
        and np.isfinite(high[observed]).all()
        and np.isfinite(low[observed]).all()
        and (high[observed] >= low[observed]).all()
        and (low[observed] > 0).all()
        and np.array_equal(np.isfinite(anchor), observed[:, 0])
        and np.isfinite(width).all()
        and (width > 0).all(),
        "ORDERED_FACTS",
    )
    intact = np.logical_and.accumulate(observed | ~opened, axis=1) & observed[:, :1]
    flags = (high[:, 1:] - anchor[:, None] >= width[:, None]).astype(np.int64) + 2 * (
        anchor[:, None] - low[:, 1:] >= width[:, None]
    )
    signals = np.where(intact[:, 1:] & observed[:, 1:], flags, -1)
    args = (
        torch.tensor(end, dtype=torch.long),
        torch.tensor(code, dtype=torch.long),
        torch.from_numpy(opened),
        torch.from_numpy(observed),
        torch.from_numpy(signals),
    )
    use, hit = ordered.observed(*args)
    first = m.dm.state(end, code, 12)
    second = hit[:, :10].any((1, 2)).numpy()
    lost = np.isin(first, [1, 2]) & ~second & ~intact[:, 11]
    return args, use, hit, first + 4 * second + 6 * lost


def score(z, missing, args, use, hit):
    need(not use[:, missing].any(), "ORDERED_EXTRAPOLATION")
    raw = z.double()[None].expand(len(use), -1, -1).clone().requires_grad_()
    loss = ordered.second_nll(raw, *args, nominal_batch_rows=BATCH)
    (grad,) = torch.autograd.grad(loss, raw)
    target = hit.double()
    prob = raw.detach().sigmoid()
    need(
        torch.equal(grad != 0, use)
        and torch.equal(grad < 0, hit)
        and torch.allclose(grad, ((prob - target) * use) / BATCH, atol=1e-16, rtol=0),
        "ORDERED_DERIVATIVE",
    )
    nll = torch.where(
        hit,
        torch.nn.functional.softplus(-raw.detach()),
        torch.nn.functional.softplus(raw.detach()),
    )
    totals = torch.stack(
        [(v * use).sum((0, 1)) for v in (nll, (prob - target) ** 2, prob)], 1
    )
    need(abs(totals[:, 0].sum().item() - loss.item() * BATCH) < 1e-8, "ORDERED_NLL")
    return totals.numpy()


def choices(axis, mask, state, close):
    first = axis["control"]
    eligible = mask & np.isfinite(axis["sequence"]) & (np.abs(axis["last"]) == 1)
    solo = eligible & np.isin(state, [1, 2])
    scores = {}
    for k in agreement.SCORES:
        v = axis[k] if k != "always_up" else np.ones(len(first))
        need(np.isfinite(v[eligible]).all(), "ORDERED_SCORE")
        counts = np.bincount(
            state[eligible] * 3 + np.sign(v[eligible]).astype(np.int64) + 1,
            minlength=27,
        )
        scores[k] = dict(
            calls=counts.reshape(9, 3).tolist(),
            solo=m.dm.stats(v[solo], state[solo] == 1),
        )
    pairs = eligible & np.isin(first, [1, 2]) & np.isin(close, [1, 2])
    k = (
        4 * (first[pairs] - 1)
        + 2 * np.isin(state[pairs], [5, 6])
        + (first[pairs] == close[pairs])
    )
    return dict(
        retained=int(mask.sum()),
        comparable=int(eligible.sum()),
        one_sided=int(solo.sum()),
        one_sided_up=int((state[solo] == 1).sum()),
        one_sided_sha256=m.dx.sha(axis["source_rows"][solo]),
        states=np.bincount(state[mask], minlength=9).tolist(),
        pairs=np.bincount(k, minlength=8).reshape(2, 2, 2).tolist(),
        scores=scores,
    )


def check_result(out, p):
    old = read(p["parent_result"])
    need(
        p["parent_terminal"] == PARENT
        and p["minutes"] == list(LEADS)
        and out["gradient_calls"] == p["gradient_calls"] > 0
        and out["parameter_gradient_calls"]
        == out["optimizer_updates"]
        == out["native_forwards"]
        == out["sequence_forwards"]
        == 0
        and out["training_authorized"]
        is out["TEST_authorized"]
        is out["test_data_used"]
        is out["dev_scored"]
        is out["selection"]
        is out["checkpoint_loaded"]
        is out["economic_edge_proven"]
        is False
        and out["reference_replay"] is out["model_weights_unchanged"] is True
        and all(
            out[k] == old[k]
            for k in (
                "minimum_separation_ns",
                "source_rows_sha256",
                "checkpoint_sha256",
                "control_sha256",
                "state_order",
            )
        )
        and set(out["years"]) == set(YEARS),
        "ORDERED_RESULT",
    )
    for y in (*YEARS, "all"):
        r = out["all"] if y == "all" else out["years"][y]
        data = list(old["years"].values()) if y == "all" else [old["years"][y]]
        need(
            np.array_equal(r["states"], sum(np.array(v["states"][10]) for v in data))
            and np.array_equal(r["pairs"], sum(np.array(v["pairs"][10]) for v in data))
            and r["retained"] == sum(r["states"])
            and set(r["scores"]) == set(agreement.SCORES),
            "ORDERED_HOUR",
        )
        expected = None
        for info in r["scores"].values():
            counts = np.array(info["calls"])
            n = counts.sum(1)
            stats = info["solo"]
            need(
                counts.shape == (9, 3)
                and (counts >= 0).all()
                and (n <= r["states"]).all()
                and (expected is None or np.array_equal(n, expected))
                and n.sum() == r["comparable"]
                and n[1] == r["one_sided_up"]
                and n[1] + n[2] == r["one_sided"]
                and counts[1, 2] + counts[2, 0] == stats["correct"]
                and counts[1:3, 2].sum() == stats["positive"],
                "ORDERED_CALLS",
            )
            expected = n
        if y in YEARS[1:]:
            prior = p["ordered_reference"]["years"][y]["by_side"]
            need(
                np.allclose(
                    r["conditional"],
                    [k["inverse_age"] for k in prior],
                    rtol=0,
                    atol=1e-8,
                ),
                "ORDERED_LOSS",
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
        "ORDERED_ROWS",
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
        "ORDERED_SIGN",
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
        "ORDERED_FIRST",
    )
    ix = offset[:, None] + np.arange(12)
    valid = opened[offset] & opened[ix[:, 1:]].any(1)
    close = agreement.price_side(price[ix], present[ix], opened[ix])
    need(
        all(np.array_equal(valid, np.isfinite(axis[k])) for k in agreement.SCORES[:2])
        and agreement.report(axis, close, keep) == prior["all"]
        and m.dx.sha(close) == prior["close_sha256"],
        "ORDERED_REPLAY",
    )

    torch.set_num_threads(1)
    records = {}
    calls = 0
    states = np.full(len(issue), -1, np.int64)
    for y in YEARS:
        year = p["axes"][y]
        use = (
            keep
            & (rows >= year["first_source_row"])
            & (rows <= year["last_source_row"])
        )
        need(
            agreement.report(axis, close, use) == prior["years"][y],
            "ORDERED_REPLAY_" + y,
        )
        ids = np.flatnonzero(use)
        count = np.zeros((286, 2), np.int64)
        hits = count.copy()
        metrics = np.zeros((2, 3))
        law = baseline(p, reference["years"], y) if y != YEARS[0] else None
        for start in range(0, len(ids), BATCH):
            i = ids[start : start + BATCH]
            slots = offset[i, None] + np.arange(len(LEADS))
            loc = at[slots]
            args, r, e, st = facts(
                present[slots],
                opened[slots],
                tape.ohlc[loc, 1],
                tape.ohlc[loc, 2],
                price[offset[i]],
                z["atr_asof"][i] * p["distance"],
                end[i],
                code[i],
            )
            states[i] = st
            count += r.sum(0).numpy()
            hits += e.sum(0).numpy()
            if law is not None:
                metrics += score(*law, args, r, e)
                calls += 1
        original = reference["years"][y]
        need(
            np.array_equal(count, original["second_risk"][1:])
            and np.array_equal(
                hits, np.diff(np.array(original["states"])[:, 5:7], axis=0)
            ),
            "ORDERED_EXPOSURE_" + y,
        )
        records[y] = dict(
            choices(axis, use, states, close),
            risk=count.sum(0).tolist(),
            events=hits.sum(0).tolist(),
            conditional=(metrics / count.sum(0)[:, None]).tolist()
            if law is not None
            else None,
        )
    need(np.array_equal(states >= 0, keep), "ORDERED_ROWS")
    out = dict(
        years=records,
        all=choices(axis, keep, states, close),
        state_order=list(opposite.STATES),
        choice_order=["down", "tie", "up"],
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
        TEST_authorized=False,
        economic_edge_proven=False,
        native_forwards=0,
        sequence_forwards=0,
        gradient_calls=calls,
        parameter_gradient_calls=0,
        optimizer_updates=0,
        limitation="Only the fixed timing benchmark uses ordered-event labels to test its conditional log loss. No new model forecasts. Issue choices are made on all comparable rows before inspecting outcomes. One-sided persistence can only be identified after the fact. No directional calibration or economic inference.",
    )
    check_result(out, p)
    return out
