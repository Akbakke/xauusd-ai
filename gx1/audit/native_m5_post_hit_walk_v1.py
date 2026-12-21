"""Compare the three pre-year sequence states with past-only direction benchmarks."""

import hashlib
from types import SimpleNamespace

import numpy as np
import torch

from gx1.audit import native_m5_post_hit_years_v1 as yr

a, w, h, read, ref, need = yr.a, yr.w, yr.h, yr.read, yr.ref, yr.need
score, base, d, ep = yr.score, yr.base, yr.d, yr.ep
r = score.r
NAME = "M5_FIRST_PASSAGE_POST_HIT_WALK_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
RUNTIME = base.runner.side(NAME, "RUNTIME")
PARENT_NAME = "M5_FIRST_PASSAGE_PRESID_20261221_001"
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="65ce7f2b009f1605dfd17581c71d179e25438a35468f54efa5610da9f172b9bf",
)
YEARS = (2022, 2023, 2024)
FILES = tuple(f"WALK_{y}.npz" for y in YEARS)
COUNTS = (70855, 70881, 70684, 70943)
CALLS = sum((n + a.B - 1) // a.B for n in COUNTS[1:])
ARMS = ("walk", "step1109", "pcontrast")


def protocol():
    return dict(
        question="Can the last pre-year sequence state rank the next TRAIN year beyond the previous years' empirical M5 sign rates?",
        primary=2024,
        years=list(YEARS),
        steps=[277, 554, 831],
        anchor=5,
        horizon=60,
        selection=False,
        benchmark="Past years only for marginal and M5 DI sign-specific empirical UP fractions. Fixed before next-year pack. Always UP and direction of previous consecutive non-flat M5 on common rows only.",
        regimes="Previous scheduled issues determine H1 ADX and ATR thirds. Use closed M5 M15 H1 H4 D1 DI patterns, predeclared sessions and regimes. Descriptive only.",
        ordering="Pooled and same Monday UTC week AUC. Partition again by signed M5 DI and H1 regime. Weight each up/down pair equally, half for ties. Delete a common week at a time. Unsupported results are unknown.",
        decision="Require higher accuracy than always UP and last available local sign, lower Brier and log loss than both past references, balanced accuracy and AUC above 0.5 and AUC above 0.5 within both M5 signs in each year. Require lower end of descriptive week-by-sign AUC interval above 0.5 in 2024 and positive point estimates over 0.5 in both earlier years. No scaling.",
        limitation="No next-year AdamW visits. Normalization and original priors use all four TRAIN years. Step 1109 and PCONTRAST also trained on all years. No independent or economic inference.",
        uncertainty=yr.protocol()["uncertainty"],
    )


def boundaries(visits, axes):
    need(list(a.TRAIN) == [2021, *YEARS], "WALK_YEARS")
    folds = {}
    for y, end in zip(YEARS, protocol()["steps"], strict=True):
        earlier = visits[:end]
        k = str(y)
        cut = axes[k]["first_issue_ns"]
        mature = max(axes[str(i)]["last_target_maturity_ns"] for i in a.TRAIN if i < y)
        need(
            mature < cut
            and ep.TAILS[y - 1][0] == end
            and visits[end][2] == y
            and all(b[2] < y for b in earlier)
            and all(b[2] >= y for b in visits[end:])
            and sum(b[-1] for b in earlier) == sum(COUNTS[: y - 2021]),
            "WALK_BOUNDARY",
        )
        folds[k] = dict(
            step=end,
            last_target_ns=mature,
            first_issue_ns=cut,
            previous_rows=sum(b[-1] for b in earlier),
        )
    return folds


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    p = read(ref(h.POLICY))
    node = p["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    ev = goal["evidence"]
    lane = p[PARENT_NAME.lower()]
    t = read(PARENT)
    fitted = read(t["plan"], base.runner.side(PARENT_NAME, "PLAN"))
    out = read(t["result"])
    prev_ref = fitted["trajectory"]["evidence"][0]
    prev = read(prev_ref)
    q = read(ref(QUALIFICATION))
    live = read(ref(RUNTIME))
    w.f.cuda.core.future_cuda_require_runtime(live)
    first = goal["direction_program"]["first_comparison"]
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
        and q["first_comparison"] == first == prev["first_comparison"]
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
        "WALK_SOURCE",
    )
    own = ev["post_hit_presid"]
    need(
        lane == node[PARENT_NAME.lower()]
        and lane["terminal"] == own["terminal"] == PARENT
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
                out["dev_scored"],
                out["decision"]["all_pass"],
            )
        )
        and t["plan"] == out["plan"] == own["plan"] == lane["plan"]
        and t["result"] == own["result"] == lane["result"]
        and t["result"]["sha256"]
        == "034bd95c1cfd36e604df86e358eb35c617d9508c7c746e9642cf7b304e304a7d"
        and lane["final_archive"] == own["final_archive"]
        and lane["final_archive"]["sha256"]
        == "3ff61ef5144107b300d50bd86e5cb4263282a6b5218e7ade15e2e5f262cbf72a"
        and prev_ref == ev["post_hit_swap"]["plan"]
        and prev_ref["sha256"]
        == "5ad4e4fab19911a7bee7866b68212245bfcbfa6b1cf4469cb49ca3d4463bf473"
        and prev["parent_result"] == ev["post_hit_years"]["result"]
        and prev["parent_result"]["sha256"]
        == "ccc6facc44aa439f34bbcd22f760fa15ca4cb4be9d71fa779953010c89a6d039",
        "WALK_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )
    train = read(prev["train"])
    original = read(train["plan"])
    tr = prev["trajectory"]
    pop = read(prev["sequence_result"])["population"]
    need(
        prev["train"] == ev["post_hit_pepoch"]["result"]
        and train["plan"]["sha256"]
        == "264045172d6aa93177c0c14e969789e4170d30185b5d1ec75aacef3e847aa2f3"
        and original["inputs"] == tr["inputs"]
        and tr == train["trajectory"] == original["trajectory"]
        and tr["visits"] == ep.visits(prev["basis"])
        and original["axes"] == prev["axes"]
        and prev["basis"]["rows_per_partition"] == list(COUNTS)
        and pop["cutoff_ns"] == prev["basis"]["fit_cutoff_ns"]
        and pop["issue_rows"] == sum(COUNTS)
        and prev["axes"]["2024"]["last_target_maturity_ns"] < prev["start_dev"]
        and train["final_sha256"] == base.FINAL
        and not prev["optimizer_updates"]
        and not any(
            prev[k]
            for k in (
                "selection",
                "dev_scored",
                "TEST_authorized",
                "training_authorized",
            )
        ),
        "WALK_TRAIN",
    )
    folds = boundaries(tr["visits"], prev["axes"])
    inputs = dict(prev["inputs"])
    inputs.update(original["inputs"])
    for y in YEARS:
        name = ep.checkpoint(y - 1)
        inputs[name] = train["outputs"][name]["arrays"]
    proof = [
        ref(RUNTIME),
        prev_ref,
        prev["parent_result"],
        *(v for v in prev["evidence"] if v != prev["runtime"]),
    ]
    need(
        len(inputs) == 20
        and all(inputs[k] == v for k, v in prev["inputs"].items())
        and all(h.typed(x).is_file() for x in inputs.values())
        and len({v["path"] for v in proof}) == len(proof)
        and all(ref(h.typed(v)) == v for v in proof),
        "WALK_INPUTS",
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
        annual=prev["parent_result"],
        evidence=proof,
        protocol=protocol(),
        inputs=inputs,
        output_root=str(ROOT),
        output_names=list(FILES),
        years=list(YEARS),
        maximum_native_forwards=CALLS,
        folds=folds,
        normalization=pop,
    )


def past(ctx, side):
    """Benchmarks for a later year, computed only from the completed prefix."""
    signed = np.sign(ctx[:, 0, 0])
    need(
        len(signed) == len(side)
        and np.isin(signed, (-1, 1)).all()
        and np.isin(side, (-1, 0, 1, 2)).all(),
        "WALK_HISTORY",
    )

    def rate(mask):
        v = side[mask & (side > 0)]
        n = len(v)
        up = int((v == 1).sum())
        need(0 < up < n, "WALK_RATE")
        return dict(n=n, up=up, gap=float(np.log(up / (n - up))))

    return dict(
        issues=len(side),
        prior=rate(signed != 0),
        negative=rate(signed < 0),
        positive=rate(signed > 0),
        cuts=r.boundaries(ctx),
    )


def within_week(t, up, bucket, gaps):
    """Pool only comparisons within week and known-at-issue bucket."""
    need(
        t.shape == bucket.shape == up.shape and len(up) > 0 and up.dtype == bool,
        "WALK_SHAPES",
    )
    week = (t + 3 * 24 * 60 * d.level.MINUTE) // d.level.WEEK
    unique, index = np.unique(week, return_inverse=True)
    groups = np.column_stack([index, bucket])
    _, ix = np.unique(groups, axis=0, return_inverse=True)
    seq = np.argsort(ix, kind="stable")
    groups = np.split(seq, np.flatnonzero(np.diff(ix[seq])) + 1)
    mass = np.zeros(len(unique), np.int64)
    wins = {k: np.zeros(len(unique)) for k in gaps}
    supported = 0
    for entries in groups:
        y = up[entries]
        m = int(y.sum())
        pairs = m * (len(y) - m)
        if not pairs:
            continue
        i = index[entries[0]]
        supported += len(y)
        mass[i] += pairs
        for k, z in gaps.items():
            wins[k][i] += w.side_metrics.exact_auc(z[entries], y) * pairs
    valid = mass > 0
    total = int(mass.sum())
    n = int(valid.sum())
    result = dict(rows=len(t), usable_rows=supported, pairs=total, weeks=n)
    for k, counts in wins.items():
        value = float(counts.sum() / total) if total else None
        lo = hi = None
        if n > 1:
            left = (counts.sum() - counts[valid]) / (total - mass[valid])
            radius = 1.96 * float(
                np.linalg.norm(left - left.mean()) * np.sqrt((n - 1) / n)
            )
            lo, hi = value - radius, value + radius
        result[k] = dict(auc=value, lo=lo, hi=hi)
    return result


def subsets(record, history):
    ctx = record["ctx"]
    t = record["issue"]
    issued = record["issued"]
    groups = dict(r.groups(ctx, history["cuts"]))
    groups["session"] = dict(d.s.sessions(t))
    groups["sign"] = dict(negative=ctx[:, 0, 0] < 0, positive=ctx[:, 0, 0] > 0)

    def describe(take):
        mask = issued & take
        use = mask & (record["side"] > 0)
        truth = record["side"][use] == 1
        v = dict(issued=int(mask.sum()), different=len(truth), up=int(truth.sum()))
        for label in ARMS:
            z = record[label][use]
            v[label] = base.binary(z, truth)
            v[label]["issued_up"] = int((record[label][mask] > 0).sum())
        return v

    return {
        kind: {k: describe(v) for k, v in items.items()}
        for kind, items in groups.items()
    }


def summarize(record, control, origin, prior, year, history):
    t, issued, y, ctx = (record[k] for k in ("issue", "issued", "side", "ctx"))
    di = np.sign(ctx[:, 0, 0])
    use = issued & (y > 0)
    arms = dict(zip(score.pilot.KEYS, (control, origin), strict=True))

    def summary(sl):
        v = score.panel(origin, di, arms, record["pcontrast"], prior, sl, deep=False)
        need(v["sequence"] == v["step1109"], "WALK_STATIC")
        return dict(
            walk=v["control_sequence"],
            **{
                k: v[k]
                for k in (
                    "step1109",
                    "pcontrast",
                    "local_n",
                    "local_right",
                    "rows",
                    "issued",
                    "different",
                    "unknown",
                    "equal",
                )
            },
        )

    pg = summary(slice(None))
    months = w._issue_months(t, year)
    pg["months"] = {k: summary(sl) for k, sl in months.items()}
    pg["quarter"] = summary(slice(list(months.values())[-3].start, None))
    ts = t[use]
    truth = y[use] == 1
    sign = di[use]
    gaps = {k: record[k][use] for k in ARMS}
    refsign = np.where(sign > 0, history["positive"]["gap"], history["negative"]["gap"])
    flat = np.full_like(refsign, history["prior"]["gap"])
    z = gaps["walk"]
    last = record["last"][use]
    known = np.abs(last) == 1
    need(
        np.isin(sign, (-1, 1)).all() and np.isin(last, (-1, 0, 1, 2)).all(),
        "WALK_SIGNS",
    )
    cmp = {
        k: d.interval(ts, y[use], g, z)
        for k, g in (
            ("prior", flat),
            ("di", refsign),
            ("step1109", gaps["step1109"]),
            ("pcontrast", gaps["pcontrast"]),
        )
    }
    cmp["always_up"] = d.interval(ts, y[use], np.ones_like(z), z)["accuracy"]
    cmp["local"] = d.interval(
        ts[known], y[use][known], last[known].astype(float), z[known]
    )["accuracy"]
    cmp["auc95"] = d.rank_interval(ts, z, truth, pg["walk"]["auc"])
    cmp["negative95"] = d.rank_interval(
        ts[sign < 0], z[sign < 0], truth[sign < 0], pg["walk"]["negative"]["auc"]
    )
    cmp["positive95"] = d.rank_interval(
        ts[sign > 0], z[sign > 0], truth[sign > 0], pg["walk"]["positive"]["auc"]
    )
    phase = next(r.groups(ctx[use], history["cuts"]))[1]
    group = np.argmax(np.stack(list(phase.values())), axis=0) * 2 + (sign > 0)
    pg.update(
        history=history,
        comparisons=cmp,
        di=base.binary(refsign, truth),
        prior=base.binary(flat, truth),
        within={
            k: within_week(ts, truth, s, gaps)
            for k, s in (
                ("week", np.zeros_like(group)),
                ("week_sign", sign),
                ("week_sign_regime", group),
            )
        },
        groups=subsets(record, history),
    )
    return pg


def verdict(pages):
    checks = {}
    for k, page in pages.items():
        tests = yr.verdict(page["walk"], page["comparisons"])["checks"]
        rank = page["within"]["week_sign"]["walk"]
        value = rank["lo"] if k == "2024" else rank["auc"]
        tests["same_week_sign"] = value is not None and value > 0.5
        checks[k] = tests
    return dict(checks=checks, all_pass=all(all(g.values()) for g in checks.values()))


def check_result(out, p):
    pages = out["pages"]
    need(
        p["protocol"] == protocol()
        and p["maximum_invocations"] == 1
        and out["native_forwards"] == p["maximum_native_forwards"] == CALLS
        and out["gradient_calls"] == out["optimizer_updates"] == 0
        and out["model_weights_unchanged"]
        and not any(
            out[k]
            for k in (
                "test_data_used",
                "dev_scored",
                "selection",
                "training_authorized",
                "scaling_authorized",
                "economic_edge_proven",
            )
        )
        and set(out["outputs"]) == set(FILES)
        and out["checkpoint_sha256"] == base.FINAL
        and out["checkpoints"] == read(p["train"])["year_checkpoints"]
        and set(pages) == set(map(str, YEARS))
        and out["decision"] == verdict(pages)
        and out["folds"] == p["folds"],
        "WALK_RESULT",
    )
    baseline = read(p["baseline"])["years"]
    fit = read(p["fit"])["years"]
    for k, v in pages.items():
        raw = baseline[k]["close"]
        fold = p["folds"][k]
        diag = v["comparisons"]
        need(
            v["step"] == fold["step"]
            and v["max_error"] < 1e-5
            and v["clocks"]["rows"] == v["rows"] == p["axes"][k]["rows"]
            and set(v["clocks"]["closed"]) == set(r.TF)
            and v["local_n"] == raw["last_n"]
            and v["local_right"] == raw["last_right"]
            and v["step1109"]["local_common_right"]
            == raw["sequence"]["last_common_right"]
            and v["issued"] == v["unknown"] + v["equal"] + v["different"]
            and v["history"]["issues"] <= fold["previous_rows"]
            and len(v["months"]) == 12
            and abs(
                diag["local"]["delta"] * v["local_n"]
                + v["local_right"]
                - v["walk"]["local_common_right"]
            )
            < 1e-7,
            "WALK_SUPPORT",
        )
        for name, alt in (("raw", "step1109"), ("fixed", "pcontrast")):
            need(
                all(
                    v[alt][f] == fit[k][name][f]
                    for f in ("correct", "n", "auc", "up_calls", "brier", "log_loss")
                ),
                "WALK_MATCH",
            )
        for arm in ARMS:
            rows = [m[arm] for m in v["months"].values()]
            need(
                all(
                    sum(b[f] for b in rows) == v[arm][f]
                    for f in (
                        "correct",
                        "n",
                        "up",
                        "up_calls",
                        "issued_up",
                        "local_common_right",
                    )
                )
                and all(
                    abs(sum(b[f] * b["n"] for b in rows) / v[arm]["n"] - v[arm][f])
                    < 1e-12
                    for f in ("brier", "log_loss", "mean_p_up", "accuracy")
                ),
                "WALK_MONTHS",
            )
            for kind in ("sign", "regime", "volatility", "mtf"):
                parts = v["groups"][kind].values()
                need(
                    sum(b["issued"] for b in parts) == v["issued"]
                    and sum(b["different"] for b in parts) == v["different"]
                    and all(
                        sum(b[arm].get(f, 0) for b in parts) == v[arm][f]
                        for f in ("correct", "up_calls", "issued_up", "up")
                    ),
                    "WALK_GROUPS",
                )
        for label in ("prior", "di", "step1109", "pcontrast"):
            need(
                all(
                    abs(diag[label][f]["delta"] - v["walk"][f] + v[label][f]) < 1e-12
                    for f in ("brier", "log_loss", "accuracy")
                ),
                "WALK_COMPARISON",
            )
    # Independently match step 831. Historical local_common_right included missing signs.
    old = read(p["annual"])["pages"]["2023"]

    def comparable(x):
        return {k: v for k, v in x.items() if k != "local_common_right"}

    need(
        comparable(pages["2024"]["walk"]) == comparable(old["summary"])
        and all(
            comparable(m["walk"]) == comparable(old["months"][k])
            for k, m in pages["2024"]["months"].items()
        )
        and pages["2024"]["comparisons"]["local"] == old["comparisons"]["local"],
        "WALK_831",
    )
    return True


@torch.no_grad()
def measure(p, guard):
    epoch = read(p["train"])
    reference = base.checked_reference(p)
    loaded, provider, *rest = w.build(p, guard)
    del rest
    models, opts = base.post.twins(loaded, reference)
    need(
        {k: w.digest(a.state_arrays(m)) for k, m in loaded.items()}
        == p["trajectory"]["initial_sha256"],
        "WALK_INITIAL",
    )
    tape = base.task.native_train_tape(p, guard)
    src = read(p["source"])
    control = read(p["baseline"])["years"]
    fit = read(p["fit"])
    ck = fit["outputs"][score.pc.CK]
    fixed = a.load_named(ck["arrays"], guard, tuple(ck["array_headers"]))
    prior = src["prior"]
    need(
        w.digest(fixed) == fit["checkpoint_sha256"]
        and fixed["prior"].tolist() == [prior],
        "WALK_PCONTRAST",
    )
    tail = None
    fields = []
    sides = []
    pages = {}
    outputs = {}
    calls = 0
    hashes = {k: hashlib.sha256() for k in ("issue", "rows")}
    for year, name in zip(a.TRAIN, score.dr.FILES, strict=True):
        k = str(year)
        if year in YEARS:
            need(
                all(
                    p["inputs"][f]["path"] not in guard["physical_payload_opens"]
                    for f in (name, k, a.TARGETS[a.TRAIN.index(year)])
                ),
                "WALK_PREFIX",
            )
            history = past(np.concatenate(fields), np.concatenate(sides))
        origin, pred, _, tail = d.s.replay_year(
            p, guard, year, name, src, control, fit, fixed["coefficients"], tail
        )
        for key, sha in hashes.items():
            sha.update(origin[key].tobytes())
        t = origin["issue"]
        issued = origin["issued"]
        ctx, clocks = r.closed_context(provider, t, year)
        need(
            len(t) == COUNTS[year - 2021]
            and int(t[0]) == p["axes"][k]["first_issue_ns"]
            and int(t[-1]) == p["axes"][k]["last_issue_ns"]
            and np.isin(origin["last"], (-1, 0, 1, 2)).all(),
            "WALK_CLOCK",
        )
        if year in YEARS:
            pack, y, clock, state = base.truth(p, guard, year, tape)
            need(
                np.array_equal(pack["issue_ns"], t)
                and np.array_equal(pack["source_rows"], origin["rows"])
                and np.array_equal(state, origin["state"])
                and np.array_equal(y[-1][:, 11].numpy(), origin["side"])
                and np.array_equal(pack["current_sign"] - 1, origin["last"])
                and np.array_equal((clock[:, 0] & clock[:, 11]).numpy(), issued),
                "WALK_TARGETS",
            )
            window = SimpleNamespace(
                models=models,
                opts=opts,
                provider=provider,
                pack=pack,
                clock=clock,
                origin=origin,
                prior=prior,
            )
            values, head, n = yr.frozen_year(p, guard, epoch, window, year - 1)
            calls += n
            del pack, y, window, clock
            record = {
                f: origin[f]
                for f in ("issue", "rows", "issued", "last", "side", "state")
            }
            record.update(
                ctx=ctx,
                step1109=origin["raw"],
                pcontrast=pred,
                walk=values["raw"],
                **{
                    f: values[f]
                    for f in ("first", "turn", "constant", "parts", "probs")
                },
            )
            path = FILES[YEARS.index(year)]
            out = a.save(p, path, record)
            back = a.load_named(out["arrays"], guard, tuple(record))
            need(w.digest(record) == w.digest(back), "WALK_READBACK")
            outputs[path] = out
            page = summarize(back, values, origin, prior, year, history)
            page.update(
                step=ep.TAILS[year - 1][0], clocks=clocks, max_error=head["max_error"]
            )
            pages[k] = page
            del record, back, values
            print("WALK_FORWARD", year, page["step"], calls, flush=True)
        fields.append(ctx[issued])
        sides.append(origin["side"][issued])
    pop = p["normalization"]
    need(
        hashes["issue"].hexdigest() == pop["selected_issue_ns_sha256"]
        and hashes["rows"].hexdigest() == pop["selected_source_rows_sha256"]
        and w.digest(fixed) == fit["checkpoint_sha256"],
        "WALK_POPULATION",
    )
    result = dict(
        pages=pages,
        decision=verdict(pages),
        outputs=outputs,
        folds=p["folds"],
        checkpoints=epoch["year_checkpoints"],
        checkpoint_sha256=base.FINAL,
        model_weights_unchanged=True,
        native_forwards=calls,
        gradient_calls=0,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        selection=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
    check_result(result, p)
    return result
