"""Matched pilot evaluation on TRAIN only. Frozen before comparison."""

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_di_rank_v1 as dr

d = dr.d
a, w, h, need, read, ref = d.a, d.w, d.h, d.need, d.read, d.ref
base, r, c, pc = d.base, d.r, d.c, d.pc
pilot = base.runner.pilot

NAME = "M5_FIRST_PASSAGE_POST_HIT_DRSCORE_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
RUNTIME = base.runner.side(NAME, "RUNTIME")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT_NAME = "M5_FIRST_PASSAGE_DRPILOT_20261221_003"
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="5b4775b627623ef2b11cf3e6cd42cddcea61f44dd3f8bf3b7f489c8363660be8",
)
CHECKPOINT = "466a4a35261b0aff0d568096b81da3ca3045f6c90bb1c82597b9f6989006d53c"
COUNTS = {2021: 8192, 2024: 70943}
FORWARDS = 2 * sum((n + a.B - 1) // a.B for n in COUNTS.values())


def protocol():
    return dict(
        recipe=pilot.recipe(),
        horizon_minutes=60,
        anchor_minutes=5,
        comparison="Same issues and original label masks. Actual trajectory vs the matched arm after 32 updates each. 2021 fitted prefix and all TRAIN 2024 reported separately.",
        references="1109 TRAIN checkpoint and its PCONTRAST transform. Original chronological replay with seven-day tail. Earlier fitted TRAIN rates, prior and simple references are descriptive.",
        uncertainty=c.protocol()["uncertainty"],
        rank="Unweighted average of the two within-sign AUCs. Delete identical weeks for both signs and arms.",
        rule="All bound 2024 checks required. Higher pair AUC on the prefix alone cannot pass. No extra tuning, DEV, TEST or scaling.",
        ordered="First Brier on known first signs. Ordered opposite Brier on identifiable order outcomes. Both-hit close direction only diagnostic, never an issuance filter.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    p = read(ref(h.POLICY))
    goal = p["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    lane = p[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_drpilot"]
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
        == "bbe204fb87ac35dad67cb807b34a0d36716d69dbae57dd3f440d17445f11b804"
        and result["checkpoint_sha256"] == ev["checkpoint_sha256"] == CHECKPOINT
        and ev["final_archive"] == lane["final_archive"]
        and result["cursor"] == pilot.STEPS == 32
        and result["optimizer_updates"] == 64
        and result["rows"] == COUNTS[2021]
        and parent["basis"]["rows_per_partition"][-1] == COUNTS[2024]
        and result["trajectory"] == tr
        and tr["post_hit_recipe"] == pilot.recipe()
        and tr["visits"] == [[i + 1, 1, 2021, i, 256] for i in range(32)]
        and result["contacts"]["step"] == 3
        and len(result["contacts"]["norms"]) == 16
        and len(result["steps"]) == 32
        and all(
            z["original_arms_match"] and z["original_loss_delta"] == 0
            for z in result["steps"]
        ),
        "DRSCORE_PARENT",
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
        "DRSCORE_SOURCE",
    )
    di_ref = goal["evidence"]["post_hit_di"]["plan"]
    history = read(di_ref, d.PLAN)
    initial = read(tr["initial_plan"])
    need(
        di_ref["sha256"]
        == "98df07b330eda758f7f183530ebe72e010b111a19b1c118c7bdd346a74a0c180"
        and history["source"] == goal["evidence"]["post_hit_level"]["result"]
        and history["fit"] == goal["evidence"]["post_hit_pcontrast"]["result"]
        and history["snapshot"] == parent["snapshot"] == initial["snapshot"]
        and history["execution"]["guard_limits"] == w.f.cuda.GUARD_LIMITS
        and history["first_comparison"] == first
        and a.B == 256
        and c.src.AT == 11,
        "DRSCORE_REFERENCE",
    )
    files = parent["inputs"].copy()
    files.update({k: initial["inputs"][k] for k in ("2024", a.TARGETS[-1])})
    files.update({k: history["inputs"][k] for k in (*dr.FILES, pc.CK)})
    files[w.CHECKPOINT] = result["outputs"][w.CHECKPOINT]["arrays"]
    need(
        files["feature_archive"] == history["inputs"]["feature_archive"]
        and all(h.typed(z).is_file() for z in files.values())
        and len(files) == 14
        and len({v["path"] for v in files.values()}) == 14,
        "DRSCORE_INPUTS",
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
        di_ref,
        history["source"],
        history["baseline"],
        history["fit"],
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
        "DRSCORE_EVIDENCE",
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
        source=history["source"],
        baseline=history["baseline"],
        fit=history["fit"],
        start_dev=history["start_dev"],
        first_comparison=first,
        protocol=protocol(),
        execution=history["execution"],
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


def ranking(t, side, di, left, right):
    # A common deleted week preserves covariance across arms and DI signs.
    week = (t + 3 * 24 * 60 * d.level.MINUTE) // d.level.WEEK
    keys = np.unique(week)
    need(
        len(keys) > 1 and np.isin(di, (-1, 1)).all() and np.isin(side, (1, 2)).all(),
        "DRSCORE_WEEK_SUPPORT",
    )

    def delta(use):
        def diff(mask):
            a, b = [
                w.side_metrics.exact_auc(z[mask], side[mask] == 1)
                for z in (left, right)
            ]
            need(a is not None and b is not None, "DRSCORE_AUC_SUPPORT")
            return b - a

        neg, pos = diff(use & (di < 0)), diff(use & (di > 0))
        return [diff(use), neg, pos, (neg + pos) / 2]

    full = delta(np.ones(len(side), bool))
    leave = np.array([delta(week != k) for k in keys])
    m = len(keys)
    radius = 1.96 * np.linalg.norm(leave - leave.mean(0), axis=0) * np.sqrt((m - 1) / m)
    return {
        k: dict(delta=float(x), lo=float(x - r), hi=float(x + r), weeks=m)
        for k, x, r in zip(
            ("auc", "negative", "positive", "within"), full, radius, strict=True
        )
    }


def first_score(data, state):
    known = np.isin(state, [1, 2, 5, 6, 7, 8])
    f = data["first"][known]
    gap = w.side_metrics.side_log_odds(f[:, 1], f[:, 2], data["constant"][known])
    return base.binary(gap, np.isin(state[known], [1, 5, 7]))


def panel(origin, di, forecasts, contrast, prior, sl, *, deep):
    t, issued, side, state, last = (
        origin[k][sl] for k in ("issue", "issued", "side", "state", "last")
    )
    use = issued & (side > 0)
    need(
        use.any()
        and not ((side >= 0) & ~issued).any()
        and np.isin(di[sl][issued], [-1, 1]).all(),
        "DRSCORE_AXIS",
    )
    x, ts, y = di[sl][use], t[use], side[use]
    up = y == 1
    ordered = np.isin(state[use], [5, 6])
    local = last[use]
    # current_sign - 1 maps a missing preceding bar to 2, a flat close to 0.
    need(np.isin(local, (-1, 0, 1, 2)).all(), "DRSCORE_LAST_SIGN")
    comparable = np.abs(local) == 1

    def describe(z):
        values = base.binary(z, up)
        values["mean_bias"] = values["mean_p_up"] - float(up.mean())
        for key, take in (("negative", x < 0), ("positive", x > 0), ("both", ordered)):
            values[key] = base.binary(z[take], up[take])
        values["within"] = (values["negative"]["auc"] + values["positive"]["auc"]) / 2
        return values

    result = dict(
        rows=len(t),
        issued=int(issued.sum()),
        unknown=int((issued & (side < 0)).sum()),
        equal=int((issued & (side == 0)).sum()),
        actual_up=int(up.sum()),
        different=len(y),
        always_up_right=int(up.sum()),
        continuation_right=int(((x > 0) == up).sum()),
        opposite_right=int(((x < 0) == up).sum()),
        local_n=int(comparable.sum()),
        local_right=int((comparable & ((local > 0) == up)).sum()),
        train_di=base.binary(d.ref_gap(x), up),
        constant=base.binary(np.full_like(contrast[sl][use], prior, dtype=float), up),
    )
    gaps = {}
    for k, signal in dict(step1109=origin, pcontrast=origin, **forecasts).items():
        z = (contrast if k == "pcontrast" else signal["raw"])[sl][use]
        gaps[k] = z
        entry = describe(z)
        entry["issued_up"] = int(
            (((contrast if k == "pcontrast" else signal["raw"])[sl]) > 0)[issued].sum()
        )
        entry["first"] = first_score(
            {f: signal[f][sl] for f in ("first", "constant")}, state
        )
        entry["ordered"] = c.src.ordered_report(signal["turn"][sl], state)
        entry["local_common_right"] = int(
            (comparable & np.where(up, z > 0, z < 0)).sum()
        )
        result[k] = entry
    a, b = (gaps[k] for k in pilot.KEYS)
    result["changed_calls"] = int((np.sign(a) != np.sign(b)).sum())
    result["paired"] = d.interval(ts, y, a, b)
    if deep:
        result["rank_delta"] = ranking(ts, y, x, a, b)
        result["per_sign"] = {
            k: d.interval(ts[m], y[m], a[m], b[m])
            for k, m in (("negative", x < 0), ("positive", x > 0), ("both", ordered))
        }
        result["vs_references"] = {
            k: d.interval(ts, y, z, b)
            for k, z in (
                ("step1109", gaps["step1109"]),
                ("pcontrast", gaps["pcontrast"]),
                ("di", d.ref_gap(x)),
            )
        }
    return result


def decide(page):
    left, right = (page[k] for k in pilot.KEYS)
    checks = dict(
        brier=right["brier"] < left["brier"],
        log_loss=right["log_loss"] < left["log_loss"],
        within=right["within"] > left["within"],
        auc=right["auc"] >= left["auc"],
        balanced=right["balanced"] >= left["balanced"],
        up_bias=abs(right["up_bias"]) <= abs(left["up_bias"]),
        first=right["first"]["brier"] <= left["first"]["brier"],
        ordered=right["ordered"]["brier"] <= left["ordered"]["brier"],
        both=right["both"]["correct"] >= left["both"]["correct"],
    )
    return dict(checks=checks, encouraging=all(checks.values()))


def forecasts(models, provider, pack, clock, n):
    need(
        not torch.is_grad_enabled()
        and set(models) == set(pilot.KEYS)
        and all(not m.training for m in models.values()),
        "DRSCORE_FROZEN",
    )
    parts = {k: [] for k in models}
    for sl in a.batches(n):
        features = {
            k: torch.from_numpy(v).to("cuda:0")
            for k, v in provider.gather(pack["source_rows"][sl], max_rows=a.B).items()
        }
        for key, model in models.items():
            output, _ = model(**features)
            v = base.issue_values({"sequence": output}, clock[sl])
            parts[key].append(
                dict(
                    raw=v["sequence_gap"][:, 11],
                    first=v["sequence_first"],
                    turn=v["sequence_turn"],
                    constant=v["sequence_constant"],
                )
            )
    return {
        k: {f: np.concatenate([b[f] for b in batches]) for f in batches[0]}
        for k, batches in parts.items()
    }, sum(map(len, parts.values()))


def compare(p, guard, year, tape, models, provider, origin, contrast, prior):
    pack, y, clock, state = base.truth(p, guard, year, tape)
    t = pack["issue_ns"]
    n = COUNTS[year]
    need(
        n <= len(t)
        and t[-1] + 288 * base.task.TICK < p["start_dev"] <= a.first.hit.TEST_START_NS
        and np.array_equal(t, origin["issue"])
        and np.array_equal(pack["source_rows"], origin["rows"])
        and np.array_equal(pack["current_sign"] - 1, origin["last"])
        and np.array_equal(y[-1][:, 11].numpy(), origin["side"])
        and np.array_equal(state, origin["state"])
        and np.array_equal((clock[:, 0] & clock[:, 11]).numpy(), origin["issued"]),
        "DRSCORE_TARGETS",
    )
    ctx, lag = r.closed_context(provider, t[:n], year)
    di = np.sign(ctx[:, 0, 0])
    values, calls = forecasts(models, provider, pack, clock, n)

    def page(sl, deep):
        return panel(origin, di, values, contrast, prior, sl, deep=deep)

    totals = page(slice(0, n), True)
    months = w._issue_months(t[:n], year)
    totals["months"] = {
        k: page(sl, False) for k, sl in months.items() if sl.stop > sl.start
    }
    totals["clocks"] = lag
    totals["issue_bounds_ns"] = [int(t[0]), int(t[n - 1])]
    return totals, calls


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
        "DRSCORE_RESULT",
    )
    for year, n in COUNTS.items():
        pg = out["years"][str(year)]
        need(
            pg["rows"] == n
            and pg["issued"] == pg["equal"] + pg["unknown"] + pg["different"]
            and sum(z["rows"] for z in pg["months"].values()) == n
            and (year != 2024 or len(pg["months"]) == 12)
            and isinstance(pg["paired"], dict)
            and pg["clocks"]["rows"] == n
            and set(pg["clocks"]["closed"]) == set(r.TF),
            "DRSCORE_PERIOD",
        )
        for key in (*pilot.KEYS, "step1109", "pcontrast"):
            v = pg[key]
            need(
                v["n"] == pg["different"] == v["negative"]["n"] + v["positive"]["n"]
                and v["up"] == pg["actual_up"]
                and v["both"]["n"] == pg["step1109"]["both"]["n"]
                and v["first"]["n"] == pg["step1109"]["first"]["n"]
                and v["ordered"]["n"] == pg["step1109"]["ordered"]["n"]
                and all(
                    sum(z[key][k] for z in pg["months"].values()) == v[k]
                    for k in ("correct", "n", "up_calls", "up")
                )
                and all(
                    abs(
                        sum(z[key][k] * z[key]["n"] for z in pg["months"].values())
                        / v["n"]
                        - v[k]
                    )
                    < 1.0e-12
                    for k in ("brier", "log_loss", "accuracy", "mean_p_up")
                ),
                "DRSCORE_MONTHS",
            )
        left, right = (pg[k] for k in pilot.KEYS)
        for metric in ("brier", "log_loss", "accuracy", "within", "auc"):
            pair = pg["rank_delta"] if metric in ("within", "auc") else pg["paired"]
            need(
                abs(right[metric] - left[metric] - pair[metric]["delta"]) < 1.0e-12,
                "DRSCORE_DELTA",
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
        "DRSCORE_PRIORS",
    )
    loaded, provider, *remaining = w.build(p, guard)
    del remaining
    model = loaded.pop("sequence")
    del loaded
    base.task.attach(model, references)
    need(
        w.digest(a.state_arrays(model)) == tr["initial_sha256"]["sequence"],
        "DRSCORE_INITIAL",
    )
    models, opts = pilot.twins(model)
    item = result["outputs"][w.CHECKPOINT]
    need(item["arrays"] == p["inputs"][w.CHECKPOINT], "DRSCORE_INPUT")
    arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    w.restore(models, opts, arrays, pilot.STEPS, tr, CHECKPOINT)
    del arrays
    for m in models.values():
        m.eval()
    tape = base.task.native_train_tape(p, guard)
    archives = read(p["source"])
    control = read(p["baseline"])["years"]
    fit = read(p["fit"])
    item = fit["outputs"][pc.CK]
    state = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    prior = archives["prior"]
    need(
        w.digest(state) == fit["checkpoint_sha256"]
        and state["prior"].tolist() == [prior]
        and archives["checkpoint_sha256"] == base.FINAL,
        "DRSCORE_PC",
    )
    beta = state["coefficients"]
    beta.setflags(write=False)
    tail = None
    years = {}
    total = 0
    for year, name in zip(a.TRAIN, dr.FILES, strict=True):
        data, pred, _, tail = d.s.replay_year(
            p, guard, year, name, archives, control, fit, beta, tail
        )
        if year in COUNTS:
            page, calls = compare(
                p, guard, year, tape, models, provider, data, pred, prior
            )
            if year == 2024:
                for key, refpage in (
                    ("step1109", archives["years"]["2024"]["raw"]),
                    ("pcontrast", fit["years"]["2024"]["fixed"]),
                ):
                    need(
                        all(
                            page[key][f] == refpage[f]
                            for f in (
                                "correct",
                                "n",
                                "up_calls",
                                "auc",
                                "log_loss",
                                "brier",
                            )
                        ),
                        "DRSCORE_PARITY",
                    )
            years[str(year)] = page
            total += calls
            print("DRSCORE", year, calls, page["rows"], flush=True)
        del data, pred
    need(
        w.digest(w.snapshot(models, opts, pilot.STEPS, tr)) == CHECKPOINT
        and w.digest(state) == fit["checkpoint_sha256"],
        "DRSCORE_UNCHANGED",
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
