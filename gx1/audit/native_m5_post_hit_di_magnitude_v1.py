"""Does M5 directional indicator magnitude rank reversals within each sign?"""

import hashlib

import numpy as np
from gx1.audit import native_m5_post_hit_tsscore_v1 as prev_job

walk = prev_job.walk
a, w, h, read, ref, need = walk.a, walk.w, walk.h, walk.read, walk.ref, walk.need
base, d = walk.base, walk.d
NAME = "M5_FIRST_PASSAGE_POST_HIT_DI_MAGNITUDE_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
RUNTIME = base.runner.side(NAME, "RUNTIME")
PARENT_NAME = prev_job.NAME
PARENT = dict(
    path=str(prev_job.ROOT / "TERMINAL.json"),
    sha256="ec73f486a3509b1b5582b53637d219b19b0c4bae83c3ac7707afac66429252dd",
)
YEARS = walk.YEARS
PCT = (1, 5, 10, 20)
ARMS = ("walk", "step1109", "pcontrast")


def protocol():
    return dict(
        question="Does magnitude of the last closed M5 directional spread rank subsequent reversals within each sign?",
        years=list(YEARS),
        primary=2024,
        metric="Higher -DI predicts UP. Zero spread excluded and counted. No change of sign, probability or threshold. Compare with sign alone, WALK and the separate fitted endpoints. First side and ordered direction are descriptive only.",
        samples="Scheduled +5 and +60. Score all unequal known endpoints. Greedy hourly thinning starts on the scheduled clock before the outcome mask. Weekly matched ranks use UTC weeks.",
        cutoffs="Lock 1, 5, 10 and 20 percent per direction with the corresponding kth largest magnitude, rounding k up, include ties. Use all earlier WALK years' scheduled issues with that direction. 2022 seeds 2023, both seed 2024. Report achieved support, coverage and weekly uncertainty without selecting a subset.",
        decision="Require both within-sign AUCs above half in all three years. Also within-sign mean above half in Q4 2024 and every hourly sample. Require positive lower weekly bound on 2024 mean gain vs sign and over WALK. Reject missing or failed gates. No automatic follow-up.",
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
    ev = goal["evidence"]["post_hit_tsscore"]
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
        "DI_MAGNITUDE_SOURCE",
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
        == "b3b8b08412840b3b5fa44e9ef1adbaa3c9a2d9774ef22540f7e003b6115ecdb1"
        and t["result"]["sha256"]
        == "a340a95454e2e48d83d9b20e8917c67f1b8d2082b11cd6d51b074ac501462bf5"
        and lane["final_archive"]["sha256"]
        == "21529a830bd69badabe99402925d7f0e1c2dc29f3e40b15d7467ba967f4c663b"
        and prev_job.check_result(out, prev),
        "DI_MAGNITUDE_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )
    src = read(prev["source_walk"])
    inputs = {f: src["outputs"][f]["arrays"] for f in walk.FILES}
    original = read(src["plan"], walk.PLAN)
    need(
        prev["source_walk"] == goal["evidence"]["post_hit_walk"]["result"]
        and prev["source_walk"]["sha256"]
        == "a68dfd57ee11b31556e33e4d017f70f40340a1c468de21f81066f1374a391ceb"
        and walk.check_result(src, original)
        and original["axes"] == prev["axes"]
        and original["folds"] == src["folds"]
        and all(h.typed(item).is_file() for item in inputs.values())
        and set(inputs) == set(walk.FILES)
        and prev["axes"]["2024"]["last_target_maturity_ns"] < prev["start_dev"]
        and walk.r.TF[0] == "M5"
        and walk.r.FIELDS[0] == "di_spread_signed"
        and not any(
            prev[k]
            for k in (
                "selection",
                "dev_scored",
                "TEST_authorized",
                "training_authorized",
                "optimizer_updates",
            )
        ),
        "DI_MAGNITUDE_AXES",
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
        protocol=protocol(),
        evidence=[ref(RUNTIME), prev["source_walk"], src["plan"]],
        output_root=str(ROOT),
        source_walk=prev["source_walk"],
        folds=src["folds"],
        axes=prev["axes"],
        start_dev=prev["start_dev"],
        first_comparison=prev["first_comparison"],
        execution=prev["execution"],
        inputs=inputs,
        output_names=[],
        years=list(YEARS),
        maximum_invocations=1,
        maximum_native_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        selection=False,
    )


def cutoffs(previous):
    need(
        previous.ndim == 1
        and np.isfinite(previous).all()
        and (np.abs(previous) <= 1).all(),
        "DI_HISTORY",
    )
    limits = {}
    for label, side in (("up", 1), ("down", -1)):
        values = np.sort(previous[previous * side > 0] * side)
        n = len(values)
        need(n > 0, "DI_TWO_SIDES")
        limits[label] = dict(
            n=n, levels={str(c): float(values[-((c * n + 99) // 100)]) for c in PCT}
        )
    return limits


def selected(t, issued, y, last, signal, other, limits):
    def support(eligible, mask):
        take = mask & (y > 0)
        hit = (signal[take] > 0) == (y[take] == 1)
        local = np.abs(last[take]) == 1
        n = int(mask.sum())
        weeks = (t[take] + 3 * 24 * 60 * d.level.MINUTE) // d.level.WEEK
        ci = (
            prev_job.turn.interval(t[take], hit.astype(float))
            if len(np.unique(weeks)) > 1
            else None
        )
        return dict(
            eligible=int(eligible.sum()),
            issued=n,
            coverage=n / int(eligible.sum()) if eligible.any() else None,
            n=len(hit),
            up=int((y[take] == 1).sum()),
            correct=int(hit.sum()),
            accuracy=float(hit.mean()) if len(hit) else None,
            interval=ci,
            local_n=int(local.sum()),
            local_right=int(((last[take][local] > 0) == (y[take][local] == 1)).sum()),
            common_right=int(hit[local].sum()),
            **{
                k: int(np.where(y[take] == 1, v[take] > 0, v[take] < 0).sum())
                for k, v in other.items()
            },
        )

    report = {}
    for level in map(str, PCT):
        entries = {}
        both = np.zeros(len(t), bool)
        for name, s in (("up", 1), ("down", -1)):
            eligible = issued & (signal * s > 0)
            chosen = eligible & (signal * s >= limits[name]["levels"][level])
            entries[name] = support(eligible, chosen)
            both |= chosen
        report[level] = dict(**entries, combined=support(issued, both))
    return report


def ranks(z, up, sign):
    def auc(k):
        return w.side_metrics.exact_auc(z[k], up[k])

    a, b = auc(sign < 0), auc(sign > 0)
    return dict(
        auc=auc(slice(None)),
        negative=a,
        positive=b,
        within=(a + b) / 2 if a is not None and b is not None else None,
    )


def evaluate(v, limits, year):
    t, issued, y, last, state = (
        v[k] for k in ("issue", "issued", "side", "last", "state")
    )
    signal = -v["ctx"][:, 0, 0].astype(float)
    need(
        np.isfinite(signal).all()
        and (np.abs(signal) <= 1).all()
        and np.isin(y, (-1, 0, 1, 2)).all()
        and not ((y >= 0) & ~issued).any()
        and (np.diff(t) > 0).all(),
        "DI_AXIS",
    )
    other = {k: v[k] for k in ARMS}
    valid = issued & (signal != 0)
    indices = np.flatnonzero(valid)
    hourly = indices[list(d.s.spaced(t[indices]))]
    need((np.diff(t[hourly]) >= 60 * d.level.MINUTE).all(), "DI_SPACE")

    def panel(sl, deep):
        use = sl[valid[sl] & (y[sl] > 0)]
        x = signal[use]
        sign = np.sign(-x)
        side = y[use]
        up = side == 1
        clock = t[use]
        gaps = dict(magnitude=x, sign=-sign, **{k: z[use] for k, z in other.items()})
        result = dict(
            issued=int(issued[sl].sum()),
            eligible=int(valid[sl].sum()),
            n=len(up),
            up=int(up.sum()),
            right=int(((x > 0) == up).sum()),
            **{k: ranks(z, up, sign) for k, z in gaps.items()},
        )
        if deep:
            result["delta"] = {
                k: walk.score.ranking(clock, side, sign, gaps[k], x)
                for k in ("sign", "walk")
            }
            result["week_sign"] = walk.within_week(clock, up, sign, gaps)
            result["negative"] = int((sign < 0).sum())
            result["positive"] = int((sign > 0).sum())
            for name, states, positive in (
                ("first", (1, 2, 5, 6, 7, 8), (1, 5, 7)),
                ("turn", (5, 6), (6,)),
            ):
                mask = sl[valid[sl] & np.isin(state[sl], states)]
                result[name] = dict(
                    n=len(mask),
                    **ranks(
                        signal[mask],
                        np.isin(state[mask], positive),
                        np.sign(-signal[mask]),
                    ),
                )
        return result

    idx = np.arange(len(t))
    page = panel(idx, True)
    months = w._issue_months(t, year)
    page.update(
        hourly=panel(hourly, False),
        q4=panel(idx[months[f"{year}-10"].start :], False),
        zero=int((issued & (signal == 0)).sum()),
        bounds=limits,
        tails=selected(t, issued, y, last, signal, other, limits) if limits else {},
        months={k: panel(idx[sl], False) for k, sl in months.items()},
    )
    return page, signal[issued]


def verdict(pages):
    checks = {}
    for k, v in pages.items():
        checks[k] = dict(
            negative=v["magnitude"]["negative"] > 0.5,
            positive=v["magnitude"]["positive"] > 0.5,
            hourly=v["hourly"]["magnitude"]["within"] > 0.5,
        )
    checks["2024"].update(
        q4=pages["2024"]["q4"]["magnitude"]["within"] > 0.5,
        **{k: pages["2024"]["delta"][k]["within"]["lo"] > 0 for k in ("sign", "walk")},
    )
    return dict(checks=checks, all_pass=all(all(v.values()) for v in checks.values()))


def check_result(out, p):
    pages = out["pages"]
    old = read(p["source_walk"])["pages"]
    need(
        set(pages) == set(map(str, YEARS))
        and p["protocol"] == protocol()
        and out["decision"] == verdict(pages)
        and p["maximum_invocations"] == 1
        and p["maximum_native_forwards"]
        == out["native_forwards"]
        == out["gradient_calls"]
        == out["optimizer_updates"]
        == 0
        and not out["outputs"]
        and out["checkpoint_sha256"] == base.FINAL
        and out["model_weights_unchanged"]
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
        ),
        "DI_RESULT",
    )
    history = dict(up=0, down=0)
    for year in YEARS:
        k = str(year)
        pg = pages[k]
        o = old[k]
        need(
            pg["issued"] == o["issued"] == pg["eligible"] + pg["zero"]
            and pg["zero"] == 0
            and pg["n"] == o["different"] == pg["positive"] + pg["negative"]
            and pg["negative"] == o["groups"]["sign"]["negative"]["different"]
            and pg["up"] == o["walk"]["up"]
            and pg["right"]
            == o["groups"]["sign"]["negative"]["up"]
            + pg["positive"]
            - o["groups"]["sign"]["positive"]["up"]
            and len(pg["months"]) == 12
            and all(
                sum(m[b] for m in pg["months"].values()) == pg[b]
                for b in ("n", "issued", "up", "right")
            )
            and all(pg[b]["auc"] == o[b]["auc"] for b in ARMS)
            and pg["sign"]["within"] == 0.5,
            "DI_PARITY",
        )
        for b in ("sign", "walk"):
            need(
                abs(
                    pg["delta"][b]["within"]["delta"]
                    - (pg["magnitude"]["within"] - pg[b]["within"])
                )
                < 1e-12,
                "DI_PAIRED",
            )
        if year > YEARS[0]:
            need(
                all(history[s] == pg["bounds"][s]["n"] for s in history)
                and set(pg["tails"]) == set(map(str, PCT)),
                "DI_BEFORE",
            )
            last = {s: 0 for s in (*history, "combined")}
            for level in map(str, PCT):
                row = pg["tails"][level]
                for s, u in row.items():
                    need(
                        last[s] <= u["issued"] <= u["eligible"]
                        and 0 <= u["correct"] <= u["n"] <= u["issued"],
                        "DI_NESTED",
                    )
                    last[s] = u["issued"]
                need(
                    row["up"]["correct"] == row["up"]["up"]
                    and row["down"]["correct"] == row["down"]["n"] - row["down"]["up"]
                    and all(
                        row["combined"][b] == row["up"][b] + row["down"][b]
                        for b in (
                            "n",
                            "issued",
                            "up",
                            "correct",
                            "eligible",
                            "local_n",
                            "common_right",
                            "local_right",
                            *ARMS,
                        )
                    ),
                    "DI_PARTS",
                )
        else:
            need(not pg["bounds"] and not pg["tails"], "DI_SEED")
        for s, sign in (("up", "negative"), ("down", "positive")):
            history[s] += o["groups"]["sign"][sign]["issued"]
    return True


def measure(p, guard):
    src = read(p["source_walk"])
    pages = {}
    hist = []
    for year, f in zip(YEARS, walk.FILES, strict=True):
        k = str(year)
        need(
            p["inputs"][f]["path"] not in guard["physical_payload_opens"]
            and p["folds"][k]["last_target_ns"] < p["axes"][k]["first_issue_ns"],
            "DI_UNOPENED",
        )
        limits = cutoffs(np.concatenate(hist)) if hist else None
        item = src["outputs"][f]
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
            "DI_INPUT",
        )
        pages[k], signal = evaluate(record, limits, year)
        hist.append(signal)
        del record
    out = dict(
        pages=pages,
        decision=verdict(pages),
        outputs={},
        checkpoint_sha256=base.FINAL,
        checkpoints=src["checkpoints"],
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
