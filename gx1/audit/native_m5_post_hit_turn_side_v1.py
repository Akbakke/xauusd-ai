"""Separate the chance of a second passage from its signed direction on frozen TRAIN."""

import hashlib

import numpy as np
from gx1.audit import native_m5_post_hit_path_side_v1 as prev_job

walk = prev_job.walk
a, w, h, read, ref, need = walk.a, walk.w, walk.h, walk.read, walk.ref, walk.need
base, d = walk.base, walk.d
NAME = "M5_FIRST_PASSAGE_POST_HIT_TURN_SIDE_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
RUNTIME = base.runner.side(NAME, "RUNTIME")
PARENT_NAME = prev_job.NAME
PARENT = dict(
    path=str(prev_job.ROOT / "TERMINAL.json"),
    sha256="827f8540df917e185f1a4b9154e5e013f937fb38ff3e11af3e9a2406f91fc3ad",
)
YEARS, PREFIX, STATES = prev_job.YEARS, prev_job.PREFIX, prev_job.STATES


def protocol():
    return dict(
        question="Does the predicted direction of second touch add information at fixed probability of a turn?",
        primary=2024,
        years=list(YEARS),
        steps=walk.protocol()["steps"],
        anchor=5,
        horizon=60,
        control="Earlier TRAIN years' rates of a subsequent opposite touch given each first side, times the frozen probability of that first side. Normalize these two masses to the forecast total probability of any ordered second hit. Bound each by corresponding first-side mass and report constraints.",
        scoring="All scheduled rows with identifiable order. Map down then up to +1, up then down to -1, no ordered turn to zero including simultaneous firsts. Exclude missing or censored. Score signed squared error and three-way log loss unconditionally. Conditional sign is descriptive only.",
        close="Repeat PATH_SIDE with identical historical distributions and first-touch probabilities. Replace only the two predicted ordered masses. Compare over all unequal endpoints including unknown order.",
        decision="Every year: improve signed MSE, three-class log loss, conditional direction AUC, balanced accuracy and both conditional losses vs fixed-total control. Direction AUC and balanced accuracy above 0.5. Also improve all-endpoint direction AUC, accuracy and both losses. Require negative upper weekly bound on signed MSE difference, lower signed MSE at hourly spacing and no higher Q4 signed MSE in 2024. No scale.",
        uncertainty=walk.protocol()["uncertainty"],
        limitation=walk.protocol()["limitation"],
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    p = read(ref(h.POLICY))
    node = p["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    lane = p[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_path_side"]
    t = read(PARENT)
    prev = read(t["plan"], prev_job.PLAN)
    out = read(t["result"], prev_job.ROOT / "RESULT.json")
    q = read(ref(QUALIFICATION))
    live = read(ref(RUNTIME))
    w.f.cuda.core.future_cuda_require_runtime(live)
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
        and q["first_comparison"]
        == prev["first_comparison"]
        == goal["direction_program"]["first_comparison"]
        and not goal["direction_program"]["launch_authority"]
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["source_commit"] == head == live["source_commit"]
        and all(ref(h.typed(v)) == v for v in q["sources"])
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == w.f.cuda.GUARD_LIMITS,
        "TURN_SIDE_SOURCE",
    )
    need(
        lane == node[PARENT_NAME.lower()]
        and lane["terminal"] == ev["terminal"] == PARENT
        and lane["state"] == "COMPLETE_CONSUMED"
        and t["status"] == "COMPLETE"
        and t["source_unchanged"]
        and out["source_unchanged"]
        and t["exit_code"]
        == t["remaining_invocations"]
        == lane["remaining_invocations"]
        == 0
        and not any(
            (
                lane["training_authorized"],
                lane["execution_authorized"],
                t["test_data_used"],
                t["relaunch_allowed"],
                out["decision"]["all_pass"],
            )
        )
        and t["plan"] == out["plan"] == ev["plan"] == lane["plan"]
        and t["claim"] == out["claim"] == lane["claim"]
        and t["result"] == ev["result"] == lane["result"]
        and lane["final_archive"] == ev["final_archive"]
        and t["plan"]["sha256"]
        == "830c64940c5fc29d63ba47b553488c811b4052f485517b82490ca892d73f9551"
        and t["result"]["sha256"]
        == "b6e2b1eb6faea6ab0c3a4ca2ac23d306e56e084088e0c5429696324e02e5fdc6"
        and lane["final_archive"]["sha256"]
        == "9cadabee49f67cba812c59031b38f823961ed45c0a176903d1d295763c523706"
        and prev_job.check_result(out, prev),
        "TURN_SIDE_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )
    src = read(prev["source_walk"])
    inputs = {f: src["outputs"][f]["arrays"] for f in walk.FILES}
    inputs[PREFIX] = read(prev["prefix"])["outputs"][PREFIX]["arrays"]
    need(
        inputs == prev["inputs"]
        and all(h.typed(item).is_file() for item in inputs.values())
        and prev["folds"] == src["folds"]
        and prev["years"] == list(YEARS)
        and prev["axes"]["2024"]["last_target_maturity_ns"] < prev["start_dev"]
        and prev["output_names"] == []
        and prev["maximum_invocations"] == 1
        and not any(
            prev[k]
            for k in (
                "selection",
                "dev_scored",
                "TEST_authorized",
                "training_authorized",
                "optimizer_updates",
                "maximum_native_forwards",
            )
        ),
        "TURN_SIDE_AXES",
    )
    return dict(
        prev,
        name=NAME,
        source_commit=head,
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=t["plan"],
        parent_result=t["result"],
        parent_final=lane["final_archive"],
        protocol=protocol(),
        evidence=[ref(RUNTIME), *prev["evidence"][1:]],
        output_root=str(ROOT),
    )


def alternatives(first, turn, previous):
    """Columns UD, DU. Neither targets nor future masks enter these forecasts."""
    need(
        previous.shape == (6,)
        and np.issubdtype(previous.dtype, np.integer)
        and (previous >= 0).all()
        and (previous[[1, 2, 4, 5]] > 0).all(),
        "TURN_SIDE_HISTORY",
    )
    need(
        first.shape == (len(turn), 4)
        and turn.shape == (len(first), 2)
        and (first >= 0).all()
        and np.allclose(first.sum(1), 1, rtol=0, atol=1e-12)
        and (turn >= 0).all()
        and (turn <= first[:, 1:3] + 1e-12).all(),
        "TURN_SIDE_FIRST",
    )
    rates = previous[4:] / (previous[1:3] + previous[4:])
    mass = first[:, 1:3]
    reference = mass * rates
    q = turn.sum(1)
    total = reference.sum(1)
    du = q * np.divide(
        reference[:, 1], total, out=np.zeros_like(total), where=total > 0
    )
    bounded = np.clip(du, np.maximum(0, q - mass[:, 0]), np.minimum(q, mass[:, 1]))
    control = np.column_stack((q - bounded, bounded))
    need(
        (control >= 0).all()
        and (control <= mass + 1e-12).all()
        and np.allclose(control.sum(1), q, atol=1e-12, rtol=0),
        "TURN_SIDE_TOTAL",
    )
    return reference, control, np.abs(bounded - du) > 1e-12


def interval(t, delta):
    week = (t + 3 * 24 * 60 * d.level.MINUTE) // d.level.WEEK
    keys, index, n = np.unique(week, return_inverse=True, return_counts=True)
    m = len(keys)
    need(
        m >= 2 and delta.shape == t.shape and np.isfinite(delta).all(),
        "TURN_SIDE_WEEKS",
    )
    left = (delta.sum() - np.bincount(index, weights=delta)) / (len(t) - n)
    radius = float(1.96 * np.linalg.norm(left - left.mean()) * np.sqrt((m - 1) / m))
    avg = float(delta.mean())
    return dict(weeks=m, delta=avg, lo=avg - radius, hi=avg + radius)


def ordered(t, state, reference, control, model):
    """Only known outcomes. A turn ending UP corresponds to state 6."""
    need(np.isin(state, STATES).all(), "TURN_SIDE_IDENTIFIED")
    event = (state == 5) | (state == 6)
    truth = state[event] == 6
    signed = (state == 6).astype(float) - (state == 5)
    q = model.sum(1)
    need(
        (q >= 0).all()
        and (q < 1).all()
        and np.allclose(q, control.sum(1), rtol=0, atol=1e-12)
        and (q[event] > 0).all()
        and truth.any()
        and (~truth).any(),
        "TURN_SIDE_SUPPORT",
    )
    m, q0 = len(t), reference.sum(1)
    obs = np.column_stack((~event, state == 5, state == 6))

    def evaluate(pair):
        mass = np.column_stack((1 - q, pair))
        need(
            (pair[event] > 0).all()
            and (mass >= 0).all()
            and np.allclose(mass.sum(1), 1, atol=1e-12, rtol=0),
            "TURN_SIDE_LAW",
        )
        gap = np.log(pair[event, 1]) - np.log(pair[event, 0])
        metrics = base.binary(gap, truth)
        sq = (pair[:, 1] - pair[:, 0] - signed) ** 2
        brier = ((mass - obs) ** 2).sum(1)
        nll = -np.log(mass[obs])
        need(
            np.allclose(brier, 1.5 * (q - event) ** 2 + 0.5 * sq, atol=1e-12, rtol=0)
            and abs(
                nll.sum()
                + np.log(np.where(event, q, 1 - q)).sum()
                - len(truth) * metrics["log_loss"]
            )
            < 1e-9,
            "TURN_SIDE_DECOMPOSE",
        )
        return (
            dict(
                signed_mse=float(sq.mean()),
                brier3=float(brier.mean()),
                log_loss3=float(nll.mean()),
                direction=metrics,
            ),
            gap,
            sq,
            nll,
        )

    left, x, s0, l0 = evaluate(control)
    right, z, s1, l1 = evaluate(model)
    rank = d.rank_interval(t[event], z, truth, right["direction"]["auc"])
    return dict(
        n=m,
        events=len(truth),
        actual_up=int(truth.sum()),
        zero_total=int((q == 0).sum()),
        occurrence=dict(
            auc=w.side_metrics.exact_auc(q, event),
            brier=float(np.mean((q - event) ** 2)),
            mean=float(q.mean()),
            prior_auc=w.side_metrics.exact_auc(q0, event),
            prior_brier=float(np.mean((q0 - event) ** 2)),
        ),
        control=left,
        model=right,
        signed=interval(t, s1 - s0),
        log_loss3=interval(t, l1 - l0),
        paired=d.interval(t[event], np.where(truth, 1, 2), x, z),
        auc95=rank,
    )


def evaluate(record, old, history, year):
    t, issued, first, turn, probs = (
        record[k] for k in ("issue", "issued", "first", "turn", "probs")
    )
    reference, control, limited = alternatives(first, turn, history)
    prior = prev_job.rates(np.asarray(old["history"]))
    left = prev_job.predict(first, control, probs, prior)["double"]
    right = prev_job.predict(first, turn, probs, prior)["double"]
    side, state = record["side"], record["state"]
    identifiable = np.isin(state, STATES)
    known = issued & identifiable
    need(
        walk.score.c.src.ordered_report(turn, state) == old["double"]["ordered"]
        and not ((side >= 0) & ~issued).any(),
        "TURN_SIDE_MATCH",
    )
    index = np.flatnonzero(issued)
    thin = index[list(d.s.spaced(t[index]))]
    need((np.diff(t[thin]) >= 60 * d.level.MINUTE).all(), "TURN_SIDE_INTERVAL")

    def panel(sl, target):
        use = np.arange(len(t))[sl]
        idx = use[known[use]]
        review = ordered(t[idx], state[idx], reference[idx], control[idx], turn[idx])
        ix = use[issued[use] & (side[use] > 0)]
        truth = side[ix] == 1
        close = {
            k: base.binary(z[ix], truth)
            for k, z in (("control", left), ("model", right))
        }
        need(
            all(target["double"][f] == val for f, val in close["model"].items()),
            "TURN_SIDE_ENDPOINT",
        )
        close.update(paired=d.interval(t[ix], side[ix], left[ix], right[ix]))
        return dict(
            issued=int(issued[use].sum()),
            blocked=int((identifiable[use] & ~issued[use]).sum()),
            constrained=int(limited[use][issued[use]].sum()),
            censored=int((issued[use] & ~identifiable[use]).sum()),
            turn=review,
            close=close,
        )

    pg = panel(slice(None), old)
    months = w._issue_months(t, year)
    pg["months"] = {k: panel(sl, old["months"][k]) for k, sl in months.items()}
    pg["quarter"] = panel(slice(list(months.values())[-3].start, None), old["quarter"])
    use = thin[known[thin]]
    pg["spaced"] = ordered(t[use], state[use], reference[use], control[use], turn[use])
    pg["history"] = history.tolist()
    return pg


def verdict(pages):
    checks = {}
    for k, pg in pages.items():
        turn = pg["turn"]
        a, b = (turn[n]["direction"] for n in ("control", "model"))
        x, y = (pg["close"][n] for n in ("control", "model"))
        tests = dict(
            signed=turn["signed"]["delta"] < 0,
            nll=turn["log_loss3"]["delta"] < 0,
            direction_auc=b["auc"] > max(0.5, a["auc"]),
            direction_balanced=b["balanced"] > max(0.5, a["balanced"]),
            direction_brier=b["brier"] < a["brier"],
            direction_nll=b["log_loss"] < a["log_loss"],
            close_auc=y["auc"] > x["auc"],
            close_correct=y["correct"] > x["correct"],
            close_brier=y["brier"] < x["brier"],
            close_nll=y["log_loss"] < x["log_loss"],
        )
        if k == "2024":
            tests.update(
                upper=turn["signed"]["hi"] < 0,
                spaced=pg["spaced"]["signed"]["delta"] < 0,
                quarter=pg["quarter"]["turn"]["signed"]["delta"] <= 0,
            )
        checks[k] = tests
    return dict(
        checks=checks, all_pass=all(all(group.values()) for group in checks.values())
    )


def check_result(out, p):
    pages = out["pages"]
    original = read(p["parent_result"])
    need(
        set(pages) == set(map(str, YEARS))
        and p["protocol"] == protocol()
        and p["maximum_invocations"] == 1
        and out["checkpoint_sha256"] == base.FINAL
        and out["checkpoints"] == original["checkpoints"]
        and out["native_forwards"]
        == out["optimizer_updates"]
        == out["gradient_calls"]
        == p["maximum_native_forwards"]
        == 0
        and out["model_weights_unchanged"]
        and not any(
            out[k]
            for k in (
                "outputs",
                "test_data_used",
                "dev_scored",
                "selection",
                "training_authorized",
                "scaling_authorized",
                "economic_edge_proven",
            )
        )
        and out["decision"] == verdict(pages),
        "TURN_SIDE_CHECK",
    )
    for k, pg in pages.items():
        old = original["pages"][k]["double"]
        v = pg["turn"]
        months = pg["months"]
        need(
            pg["history"]
            == np.sum(
                [out["counts"][str(y)] for y in a.TRAIN if y < int(k)], axis=0
            ).tolist()
            and len(months) == 12
            and months.keys() == original["pages"][k]["months"].keys()
            and v["n"] + pg["blocked"] == old["ordered"]["n"]
            and v["n"] + pg["censored"] == pg["issued"]
            and all(
                v[f] == sum(m["turn"][f] for m in months.values())
                for f in ("n", "events", "actual_up")
            )
            and abs(
                v["log_loss3"]["delta"] * v["n"]
                - v["paired"]["log_loss"]["delta"] * v["events"]
            )
            < 1e-8
            and abs(
                v["signed"]["delta"]
                - 2 * (v["model"]["brier3"] - v["control"]["brier3"])
            )
            < 1e-12,
            "TURN_SIDE_TOTALS",
        )
        for name in ("control", "model"):
            for kind in ("turn", "close"):

                def point(x):
                    return (
                        x["turn"][name]["direction"]
                        if kind == "turn"
                        else x["close"][name]
                    )

                rows = [point(m) for m in months.values()]
                z = point(pg)
                need(
                    all(
                        z[f] == sum(m[f] for m in rows)
                        for f in ("correct", "n", "up", "up_calls", "ties")
                    )
                    and all(
                        abs(z[f] - sum(m[f] * m["n"] for m in rows) / z["n"]) < 1e-12
                        for f in ("brier", "log_loss", "mean_p_up")
                    ),
                    "TURN_SIDE_MONTHS",
                )
    return True


def measure(p, guard):
    original = read(p["parent_result"])
    source = read(p["source_walk"])
    pages, annual = {}, {}
    total = np.zeros(6, np.int64)
    for year, f in zip(a.TRAIN, (PREFIX, *walk.FILES), strict=True):
        k = str(year)
        if year in YEARS:
            need(
                p["inputs"][f]["path"] not in guard["physical_payload_opens"]
                and p["folds"][k]["last_target_ns"] < p["axes"][k]["first_issue_ns"],
                "TURN_SIDE_PREFIX",
            )
            previous = total.copy()
        item = (read(p["prefix"]) if year == 2021 else source)["outputs"][f]
        axes = p["axes"][k]
        record = a.load_named(p["inputs"][f], guard, tuple(item["array_headers"]))
        need(
            all(
                hashlib.sha256(record[field].tobytes()).hexdigest()
                == item["array_headers"][field]["sha256"]
                for field in record
            )
            and item["array_headers"]["issue"]["sha256"] == axes["issue_ns_sha256"]
            and item["array_headers"]["rows"]["sha256"] == axes["source_rows_sha256"]
            and record["issue"][0] == axes["first_issue_ns"]
            and record["issue"][-1] == axes["last_issue_ns"]
            and len(record["issue"]) == axes["rows"],
            "TURN_SIDE_INPUT",
        )
        if year in YEARS:
            pages[k] = evaluate(record, original["pages"][k], previous, year)
        state, side, issued = (record[k] for k in ("state", "side", "issued"))
        count = np.bincount(state[issued], minlength=9)[list(STATES)]
        need(
            prev_job.counts(state, side, issued).tolist() == original["counts"][k]
            and (count >= np.sum(original["counts"][k], axis=1)).all(),
            "TURN_SIDE_COUNTS",
        )
        if year in YEARS:
            need(
                count.sum() == pages[k]["turn"]["n"]
                and sum(count[4:]) == pages[k]["turn"]["events"],
                "TURN_SIDE_COUNT",
            )
        annual[k] = count.tolist()
        total += count
        del record
    out = dict(
        pages=pages,
        counts=annual,
        decision=verdict(pages),
        outputs={},
        checkpoint_sha256=base.FINAL,
        checkpoints=original["checkpoints"],
        model_weights_unchanged=True,
        native_forwards=0,
        gradient_calls=0,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        selection=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out
