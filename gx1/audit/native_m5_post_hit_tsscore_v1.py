"""Evaluate two frozen step-586 continuations on matched TRAIN clocks."""

import hashlib
import numpy as np
import torch

from gx1.audit import native_m5_post_hit_turn_side_v1 as turn
from gx1.audit import native_m5_post_hit_signed_pilot_v1 as pilot

walk = turn.walk
score, base, d = walk.score, walk.base, walk.d
w, a, h, need, read, ref = walk.w, walk.a, walk.h, walk.need, walk.read, walk.ref
NAME = "M5_FIRST_PASSAGE_POST_HIT_TSSCORE_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
RUNTIME = base.runner.side(NAME, "RUNTIME")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT_NAME = "M5_FIRST_PASSAGE_TSPILOT_20261221_001"
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="50ebcba5a2486d8092d85b31063e22d0d091bb4d10897257416877a09357cc22",
)
CHECKPOINT = "4a5e78efcb5254ac5521af5560638f016b8ee58b1633937245b6d23b3ac524ee"
COUNTS = {2023: 8192, 2024: 70943}
CURSOR = pilot.START + pilot.STEPS
FORWARDS = 2 * sum((n + a.B - 1) // a.B for n in COUNTS.values())
KEYS = pilot.KEYS


def protocol():
    return dict(
        recipe=pilot.recipe(),
        issue="Primary scheduled +5 and +60. Score known order, known first side and unequal endpoints with separate matched masks. Event subsets only descriptive.",
        references="Separate preyear WALK and fitted 1109 and PCONTRAST endpoint gaps. Earlier years only for rate baselines. Also always UP and local continuation on common support.",
        uncertainty=turn.protocol()["uncertainty"],
        bias="Absolute aggregate and unweighted monthly mean of absolute UP call minus UP outcome share. Strict step-586 gates, no selection or scaling.",
        limitation="The arms stop before 2024, normalization and priors are shared TRAIN. No independent evaluation.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    p = read(ref(h.POLICY))
    goal = p["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    lane = p[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_tspilot"]
    t = read(PARENT)
    parent = read(t["plan"], h.EVIDENCE / (PARENT_NAME + "_PLAN.json"))
    result = read(t["result"], h.EVIDENCE / PARENT_NAME / "RESULT.json")
    tr = parent["trajectory"]
    need(
        lane["terminal"] == ev["terminal"] == PARENT
        and t["status"] == "COMPLETE"
        and t["exit_code"]
        == t["remaining_invocations"]
        == lane["remaining_invocations"]
        == 0
        and t["source_unchanged"]
        and result["source_unchanged"]
        and not any(
            (
                lane["training_authorized"],
                lane["execution_authorized"],
                t["test_data_used"],
                t["relaunch_allowed"],
                result["dev_scored"],
                result["selection"],
            )
        )
        and t["plan"] == result["plan"] == ev["plan"] == lane["plan"]
        and t["result"] == ev["result"] == lane["result"]
        and t["result"]["sha256"]
        == "684b4c1f47677e6a2a93e288aa4d4c91321e3944ad31e95ba2b8693cf44da233"
        and result["checkpoint_sha256"] == ev["checkpoint_sha256"] == CHECKPOINT
        and ev["final_archive"] == lane["final_archive"]
        and result["cursor"] == CURSOR == 586
        and result["optimizer_updates"] == 64
        and result["rows"] == COUNTS[2023]
        and parent["basis"]["rows_per_partition"][-1] == COUNTS[2024]
        and result["trajectory"] == tr
        and tr["post_hit_recipe"] == pilot.recipe()
        and tr["visits"] == [[i + 555, 1, 2023, i, 256] for i in range(32)]
        and result["contacts"]["step"] == 555
        and len(result["contacts"]["norms"]) == 16
        and len(result["steps"]) == 32
        and result["all_control_steps_match"]
        and result["final_sha256"] == CHECKPOINT
        and lane["final_archive"]["sha256"]
        == "e6081423a00b5c2b08e459fa67c5686b71ce83ee03bcffac5dd25f0ed654d202",
        "TSSCORE_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )
    q = read(ref(QUALIFICATION))
    live = read(ref(RUNTIME))
    w.f.cuda.core.future_cuda_require_runtime(live)
    first = goal["direction_program"]["first_comparison"]
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
        and q["first_comparison"] == first
        and not goal["direction_program"]["launch_authority"]
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["source_commit"] == head == live["source_commit"]
        and all(ref(h.typed(v)) == v for v in q["sources"])
        and all(
            live[k] == parent["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        ),
        "TSSCORE_SOURCE",
    )
    evs = goal["evidence"]
    history = read(tr["walk"])
    prior = read(history["plan"], walk.PLAN)
    initial = read(tr["initial_plan"])
    need(
        tr["walk"] == evs["post_hit_walk"]["result"]
        and tr["walk"]["sha256"]
        == "a68dfd57ee11b31556e33e4d017f70f40340a1c468de21f81066f1374a391ceb"
        and parent["previous_result"] == evs["post_hit_turn_side"]["result"]
        and parent["previous_result"]["sha256"] == pilot.PARENT
        and prior["execution"]["guard_limits"] == w.f.cuda.GUARD_LIMITS
        and prior["first_comparison"] == first
        and prior["train"] == tr["epoch_result"]
        and all(
            prior[k] == parent[k] == initial[k]
            for k in (
                "axes",
                "snapshot",
                "origins",
                "basis",
                "raw",
                "factory",
                "sequence_result",
            )
        )
        and parent["axes"]["2023"]["last_target_maturity_ns"]
        < parent["axes"]["2024"]["first_issue_ns"]
        and a.B == 256
        and score.c.src.AT == 11
        and KEYS == score.pilot.KEYS,
        "TSSCORE_REFERENCE",
    )
    files = {
        k: v for k, v in parent["inputs"].items() if k != pilot.ep.checkpoint(2022)
    }
    files.update({k: initial["inputs"][k] for k in ("2024", a.TARGETS[-1])})
    need(all(v == initial["inputs"][k] for k, v in files.items()), "TSSCORE_ORIGIN")
    files.update({f: history["outputs"][f]["arrays"] for f in walk.FILES[-2:]})
    files[w.CHECKPOINT] = result["outputs"][w.CHECKPOINT]["arrays"]
    need(
        len(files) == len({v["path"] for v in files.values()}) == 13
        and all(h.typed(v).is_file() for v in files.values()),
        "TSSCORE_FILES",
    )
    carry = {
        k: parent[k]
        for k in (
            "snapshot",
            "factory",
            "origins",
            "basis",
            "sequence_result",
            "scale_result",
            "data_result",
            "raw",
            "axes",
            "first_later_issue_ns",
            "trajectory",
        )
    }
    proof = [
        ref(RUNTIME),
        tr["walk"],
        history["plan"],
        tr["epoch_result"],
        parent["previous_result"],
        tr["initial_plan"],
        tr["initial_result"],
        parent["snapshot"],
        *parent["origins"].values(),
        parent["sequence_result"],
        parent["scale_result"],
        parent["data_result"],
    ]
    need(
        len({v["path"] for v in proof}) == len(proof)
        and all(ref(h.typed(v)) == v for v in proof),
        "TSSCORE_EVIDENCE",
    )
    return dict(
        name=NAME,
        source_commit=head,
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=t["plan"],
        parent_result=t["result"],
        parent_final=lane["final_archive"],
        evidence=proof,
        source_walk=tr["walk"],
        previous_result=parent["previous_result"],
        start_dev=prior["start_dev"],
        first_comparison=first,
        protocol=protocol(),
        execution=prior["execution"],
        inputs=files,
        output_root=str(ROOT),
        output_names=[],
        years=list(COUNTS),
        maximum_invocations=1,
        maximum_native_forwards=FORWARDS,
        optimizer_updates=0,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        selection=False,
        **carry,
    )


def turn_metrics(pair, state):
    event = np.isin(state, (5, 6))
    need(
        np.isin(state, turn.STATES).all()
        and pair.shape == (len(state), 2)
        and (pair >= 0).all()
        and (pair.sum(1) <= 1).all()
        and (pair[event] > 0).all()
        and event.any(),
        "TSSCORE_PAIR",
    )
    signed = (state == 6).astype(float) - (state == 5)
    gap = np.log(pair[event, 1]) - np.log(pair[event, 0])
    sq = (pair[:, 1] - pair[:, 0] - signed) ** 2
    return (
        dict(
            signed_mse=float(sq.mean()),
            turn=score.c.src.ordered_report(pair, state),
            direction=base.binary(gap, state[event] == 6),
        ),
        sq,
        gap,
    )


def summarize(record, forecasts, prior, previous, sl, deep):
    t, issued, y, state, last, ctx = (
        record[k][sl] for k in ("issue", "issued", "side", "state", "last", "ctx")
    )
    need(
        not ((y >= 0) & ~issued).any() and np.isin(last, [-1, 0, 1, 2]).all(),
        "TSSCORE_MASK",
    )
    use = issued & (y > 0)
    known = issued & np.isin(state, turn.STATES)
    events = issued & np.isin(state, (5, 6))
    both = events[use]
    local = np.abs(last[use]) == 1
    up = y[use] == 1
    di = np.sign(ctx[use, 0, 0])
    need(np.isin(di, [-1, 1]).all() and local.any() and both.any(), "TSSCORE_SUPPORT")
    pg = dict(
        rows=len(t),
        issued=int(issued.sum()),
        different=len(up),
        equal=int((y == 0).sum()),
        unknown=int((issued & (y < 0)).sum()),
        actual_up=int(up.sum()),
        known=int(known.sum()),
        events=int(events.sum()),
        first_n=int((issued & np.isin(state, (1, 2, 5, 6, 7, 8))).sum()),
        both_n=int(both.sum()),
        always_up_right=int(up.sum()),
        local_n=int(local.sum()),
        local_right=int(((last[use][local] > 0) == up[local]).sum()),
        prior=base.binary(np.full(len(up), prior), up),
    )

    def endpoint(gap):
        z = gap[use]
        return dict(
            **base.binary(z, up),
            issued_up=int((gap[issued] > 0).sum()),
            both=base.binary(z[both], up[both]),
            local_common_right=int((local & np.where(up, z > 0, z < 0)).sum()),
        )

    errors, turn_gaps, close = {}, {}, {}
    for k in ("step1109", "pcontrast", "walk"):
        pg[k] = endpoint(record[k][sl])
        close[k] = record[k][sl][use]
    for k in ("walk", *KEYS):
        signal = record if k == "walk" else forecasts[k]
        if k != "walk":
            pg[k] = endpoint(signal["raw"][sl])
            close[k] = signal["raw"][sl][use]
        first = signal["first"][sl]
        pair = signal["turn"][sl]
        refpair, _, _ = turn.alternatives(first[known], pair[known], previous)
        order, errors[k], turn_gaps[k] = turn_metrics(pair[known], state[known])
        pg[k].update(
            **order,
            first=score.first_score(
                dict(first=first[issued], constant=signal["constant"][sl][issued]),
                state[issued],
            ),
            past_rate=turn_metrics(refpair, state[known])[0],
        )
    l, r = KEYS
    pg.update(changed_calls=int((np.sign(close[r]) != np.sign(close[l])).sum()))
    if deep:
        pg.update(
            paired=d.interval(t[use], y[use], close[l], close[r]),
            rank_delta=score.ranking(t[use], y[use], di, close[l], close[r]),
            signed_delta=turn.interval(t[known], errors[r] - errors[l]),
            conditional_delta=d.interval(
                t[events],
                np.where(state[events] == 6, 1, 2),
                turn_gaps[l],
                turn_gaps[r],
            ),
            direction_rank=score.ranking(
                t[events],
                np.where(state[events] == 6, 1, 2),
                np.sign(ctx[events, 0, 0]),
                turn_gaps[l],
                turn_gaps[r],
            )["auc"],
            versus={
                k: d.interval(t[use], y[use], close[k], close[r])
                for k in ("walk", "step1109", "pcontrast")
            },
        )
    return pg


def compare(p, guard, year, tape, models, provider, source, previous):
    f = walk.FILES[walk.YEARS.index(year)]
    item = source["outputs"][f]
    origin = a.load_named(p["inputs"][f], guard, tuple(item["array_headers"]))
    need(
        all(
            hashlib.sha256(v.tobytes()).hexdigest()
            == item["array_headers"][k]["sha256"]
            for k, v in origin.items()
        ),
        "TSSCORE_HASH",
    )
    pack, y, clock, state = base.truth(p, guard, year, tape)
    t = pack["issue_ns"]
    n = COUNTS[year]
    need(
        n <= len(t)
        and t[-1] + 288 * base.task.TICK < p["start_dev"] <= a.first.hit.TEST_START_NS
        and np.array_equal(t, origin["issue"])
        and np.array_equal(provider.issue_ns[pack["source_rows"]], t)
        and np.array_equal(pack["source_rows"], origin["rows"])
        and np.array_equal(pack["current_sign"] - 1, origin["last"])
        and np.array_equal(y[-1][:, 11].numpy(), origin["side"])
        and np.array_equal(state, origin["state"])
        and np.array_equal((clock[:, 0] & clock[:, 11]).numpy(), origin["issued"]),
        "TSSCORE_TARGETS",
    )
    earlier = source["pages"][str(year)]
    prior = earlier["history"]["prior"]["gap"]
    values, calls = score.forecasts(models, provider, pack, clock, n)

    def page(sl, deep=False):
        return summarize(origin, values, prior, previous, sl, deep)

    total = page(slice(0, n), True)
    total["issue_bounds_ns"] = [int(t[0]), int(t[n - 1])]
    months = w._issue_months(t[:n], year)
    total["months"] = {k: page(sl) for k, sl in months.items() if sl.start < sl.stop}
    if year == 2024:
        total["q4"] = page(slice(months["2024-10"].start, n), True)
        for k in ("walk", "step1109", "pcontrast", "prior"):
            need(
                all(
                    total[k][v] == earlier[k][v]
                    for v in ("correct", "n", "up_calls", "auc", "log_loss", "brier")
                ),
                "TSSCORE_PARITY",
            )
    return total, calls


def monthly(pg, k):
    return float(np.mean([abs(m[k]["up_bias"]) for m in pg["months"].values()]))


def decide(pg):
    l, r = (pg[k] for k in KEYS)
    a, b = (pg["q4"][k] for k in KEYS)
    checks = dict(
        signed=r["signed_mse"] < l["signed_mse"],
        direction_auc=r["direction"]["auc"] > l["direction"]["auc"],
        direction_brier=r["direction"]["brier"] < l["direction"]["brier"],
        first_brier=r["first"]["brier"] <= l["first"]["brier"],
        first_auc=r["first"]["auc"] >= l["first"]["auc"],
        turn_brier=r["turn"]["brier"] <= l["turn"]["brier"],
        turn_auc=r["turn"]["auc"] >= l["turn"]["auc"],
        both=r["both"]["correct"] >= l["both"]["correct"],
        auc=r["auc"] > l["auc"],
        balanced=r["balanced"] > l["balanced"],
        log_loss=r["log_loss"] < l["log_loss"],
        brier=r["brier"] < l["brier"],
        correct=r["correct"] >= l["correct"],
        bias=abs(r["up_bias"]) <= abs(l["up_bias"]),
        monthly=monthly(pg, KEYS[1]) <= monthly(pg, KEYS[0]),
        q4_signed=b["signed_mse"] <= a["signed_mse"],
        q4_brier=b["brier"] <= a["brier"],
        q4_log_loss=b["log_loss"] <= a["log_loss"],
        q4_auc=b["auc"] >= a["auc"],
    )
    return dict(
        checks=checks,
        all_pass=all(checks.values()),
        mean_abs_monthly={k: monthly(pg, k) for k in KEYS},
    )


def check_result(out, p):
    need(
        p["protocol"] == protocol()
        and p["maximum_invocations"] == 1
        and out["checkpoint_sha256"] == CHECKPOINT
        and out["model_weights_unchanged"]
        and not out["outputs"]
        and out["native_forwards"] == p["maximum_native_forwards"] == FORWARDS
        and out["optimizer_updates"] == out["gradient_calls"] == 0
        and not any(
            out[k]
            for k in (
                "dev_scored",
                "test_data_used",
                "training_authorized",
                "selection",
                "scaling_authorized",
                "economic_edge_proven",
            )
        )
        and set(out["years"]) == set(map(str, COUNTS))
        and out["decision"] == decide(out["years"]["2024"]),
        "TSSCORE_RESULT",
    )
    known = read(p["previous_result"])["counts"]["2024"]
    for year, n in COUNTS.items():
        page = out["years"][str(year)]
        months = page["months"]
        need(
            page["rows"] == n
            and all(
                sum(m[k] for m in months.values()) == page[k]
                for k in (
                    "rows",
                    "issued",
                    "different",
                    "equal",
                    "unknown",
                    "known",
                    "events",
                    "both_n",
                    "actual_up",
                    "first_n",
                    "changed_calls",
                )
            ),
            "TSSCORE_MONTHS",
        )
        if year == 2024:
            need(
                len(months) == 12
                and page["known"] == sum(known)
                and page["events"] == sum(known[4:])
                and page["q4"]["rows"]
                == sum(m["rows"] for k, m in months.items() if k >= "2024-10"),
                "TSSCORE_YEAR",
            )
        for pg in [page, *months.values(), *([page["q4"]] if year == 2024 else [])]:
            need(
                pg["issued"] == pg["different"] + pg["unknown"] + pg["equal"]
                and pg["rows"]
                >= pg["issued"]
                >= pg["known"]
                >= pg["events"]
                >= pg["both_n"]
                > 0,
                "TSSCORE_CLOCK",
            )
            for k in (*KEYS, "step1109", "walk", "pcontrast"):
                v = pg[k]
                need(
                    v["n"] == pg["different"]
                    and v["up"] == pg["actual_up"]
                    and v["both"]["n"] == pg["both_n"]
                    and abs(v["up_bias"] - (v["up_calls"] - v["up"]) / v["n"]) < 1e-12,
                    "TSSCORE_ENDPOINT",
                )
                if k in (*KEYS, "walk"):
                    need(
                        v["direction"]["n"]
                        == v["past_rate"]["direction"]["n"]
                        == pg["events"]
                        and v["first"]["n"] == pg["first_n"]
                        and v["turn"]["n"] == pg["known"],
                        "TSSCORE_ORDER",
                    )
        for k in KEYS:
            v = page[k]
            need(
                sum(m[k]["correct"] for m in months.values()) == v["correct"]
                and abs(
                    sum(m[k]["signed_mse"] * m["known"] for m in months.values())
                    / page["known"]
                    - v["signed_mse"]
                )
                < 1e-12,
                "TSSCORE_REDUCE",
            )
        left, right = (page[k] for k in KEYS)
        need(
            abs(
                page["signed_delta"]["delta"]
                - (right["signed_mse"] - left["signed_mse"])
            )
            < 1e-12
            and abs(page["rank_delta"]["auc"]["delta"] - (right["auc"] - left["auc"]))
            < 1e-12
            and abs(
                page["direction_rank"]["delta"]
                - (right["direction"]["auc"] - left["direction"]["auc"])
            )
            < 1e-12,
            "TSSCORE_DELTAS",
        )
    return True


@torch.no_grad()
def measure(p, guard):
    tr = p["trajectory"]
    result = read(p["parent_result"])
    references, _, _ = base.task.year_reference(p, read(tr["initial_result"])["labels"])
    need(
        w.digest({k: v.numpy() for k, v in references.items()})
        == tr["reference_sha256"],
        "TSSCORE_PRIORS",
    )
    loaded, provider, *remaining = w.build(p, guard)
    del remaining
    model = loaded.pop("sequence")
    del loaded
    base.task.attach(model, references)
    need(
        w.digest(a.state_arrays(model)) == tr["initial_sha256"]["sequence"],
        "TSSCORE_INITIAL",
    )
    models, opts = pilot.pilot.twins(model)
    item = result["outputs"][w.CHECKPOINT]
    need(item["arrays"] == p["inputs"][w.CHECKPOINT], "TSSCORE_INPUT")
    arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    w.restore(models, opts, arrays, CURSOR, tr, CHECKPOINT)
    del arrays
    for m in models.values():
        m.eval()
    tape = base.task.native_train_tape(p, guard)
    source = read(p["source_walk"])
    counts = read(p["previous_result"])["counts"]
    years = {}
    total = 0
    for year in COUNTS:
        previous = np.sum([counts[str(y)] for y in a.TRAIN if y < year], axis=0)
        page, calls = compare(p, guard, year, tape, models, provider, source, previous)
        years[str(year)] = page
        total += calls
        print("TSSCORE", year, calls, page["rows"], flush=True)
    need(
        w.digest(w.snapshot(models, opts, CURSOR, tr)) == CHECKPOINT,
        "TSSCORE_UNCHANGED",
    )
    out = dict(
        years=years,
        decision=decide(years["2024"]),
        outputs={},
        checkpoint_sha256=CHECKPOINT,
        model_weights_unchanged=True,
        native_forwards=total,
        gradient_calls=0,
        optimizer_updates=0,
        dev_scored=False,
        training_authorized=False,
        test_data_used=False,
        selection=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out
