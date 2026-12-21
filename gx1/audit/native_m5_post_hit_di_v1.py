"""Within-direction ranking, probability calibration and paired M5 references."""

import numpy as np
from gx1.audit import native_m5_post_hit_regime_v1 as r

a, w, h, need, read, ref = r.a, r.w, r.h, r.need, r.read, r.ref
s, base, level, pc, c = r.s, r.base, r.level, r.pc, r.c
NAME = "M5_FIRST_PASSAGE_POST_HIT_DI_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
RUNTIME = base.runner.side(NAME, "RUNTIME")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT_NAME = r.NAME
PARENT = dict(
    path=str(r.ROOT / "TERMINAL.json"),
    sha256="54ede3fc1c0d7134a2b4fca23ff556b6e177067daca0b69b3a5f6e35410afddf",
)
LIMITS_FILE = ROOT / "TRAIN_REFERENCE.json"
# Existing aggregate TRAIN evidence only, higher and unequal. These are references.
COUNTS = {"negative": [69242, 135239], "positive": [66969, 135480]}


def protocol():
    return dict(
        task="Frozen +5 to +60. Compare step 1109 and PCONTRAST within each signed M5 DI and pooled. No policy, fit or subgroup selection.",
        references="TRAIN overall and existing two TRAIN frequencies for proper scores. Follow and oppose signed M5 DI only as hard calls. Compare last observed local sign on common nonzero support.",
        support="Known unequal endpoints. Count missing, equal and zero DI separately. Require zero DI absent as in parent. No tie credit. Same issue schedule and native feature archive as parent.",
        contrast="On identical rows split the direct global logit term and the remainder relative to the fixed intercept. Average both orders of addition for probability and threshold effects. Not causal feature attribution.",
        dependence=c.protocol()["uncertainty"],
        timing="Annual, UTC DEV months, Q2, 60 minute spacing selected before outcome masks. Ordered double touches are retrospective checks only.",
        train_counts=COUNTS,
        selection=False,
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    base.recent.require_dev(goal)
    lane = policy[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_regime"]
    term = read(PARENT)
    prev = read(term["plan"], r.PLAN)
    out = read(term["result"])
    live = read(ref(RUNTIME))
    w.f.cuda.core.future_cuda_require_runtime(live)
    q = read(ref(QUALIFICATION))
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
        "DI_SOURCE",
    )
    need(
        lane["terminal"] == ev["terminal"] == PARENT
        and term["status"] == "COMPLETE"
        and term["source_unchanged"]
        and out["source_unchanged"]
        and term["exit_code"]
        == term["remaining_invocations"]
        == lane["remaining_invocations"]
        == 0
        and not any(
            (
                term["test_data_used"],
                lane["execution_authorized"],
                lane["training_authorized"],
                lane["relaunch_allowed"],
            )
        )
        and term["plan"] == lane["plan"] == ev["plan"] == out["plan"]
        and term["result"] == lane["result"] == ev["result"]
        and term["result"]["sha256"]
        == "eee381a37db230a39aecf62ca9955bf58b7448fc17e1ae88688a3729117c1509"
        and lane["final_archive"] == ev["final_archive"]
        and ev["lock"] == out["lock"]
        and out["lock"]["sha256"]
        == "6560a84b2df9f831ff6f22f9f743a6fb3e779c38383495943d1055f92271dbd8"
        and out["checkpoint_sha256"] == ev["checkpoint_sha256"]
        and r.check_result(out, prev),
        "DI_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], term["plan"], "FINAL", name=PARENT_NAME
    )
    need(
        all(
            [
                sum(ev["report"][str(k)]["m5_" + sig][name] for k in a.TRAIN)
                for name in ("higher", "n")
            ]
            == z
            for sig, z in COUNTS.items()
        ),
        "DI_REFERENCE",
    )
    proof = [ref(RUNTIME), out["lock"], prev["parent_result"], *prev["evidence"]]
    need(
        len({v["path"] for v in proof}) == len(proof)
        and all(ref(h.typed(v)) == v for v in proof)
        and prev["snapshot"] == ev["feature_snapshot"]
        and prev["source"] == goal["evidence"]["post_hit_level"]["result"]
        and prev["fit"] == goal["evidence"]["post_hit_pcontrast"]["result"]
        and prev["strength"] == goal["evidence"]["post_hit_strength"]["result"]
        and set(prev["inputs"]) == {"feature_archive", pc.CK, *c.src.FILES}
        and all(h.typed(v).is_file() for v in prev["inputs"].values()),
        "DI_PROOF",
    )
    return dict(
        prev,
        name=NAME,
        source_commit=head,
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=term["plan"],
        parent_result=term["result"],
        parent_final=lane["final_archive"],
        output_root=str(ROOT),
        evidence=proof,
        protocol=protocol(),
    )


def split(gap, direct, remainder, anchor):
    """Exact two-part accounting, symmetrized over order at the nonlinear boundary."""
    need(
        direct.shape == remainder.shape == gap.shape
        and np.allclose(gap, anchor + direct + remainder, atol=1.0e-10, rtol=0),
        "DI_LOGITS",
    )

    def levels(x):
        return np.stack(
            [x, np.exp(-np.logaddexp(0.0, -x)), (x > 0).astype(float)], axis=1
        )

    start = levels(np.full_like(gap, anchor))
    end = levels(gap)
    g = levels(anchor + direct)
    other = levels(anchor + remainder)
    both = np.stack(
        [start, (g - start + end - other) * 0.5, (other - start + end - g) * 0.5]
    )
    need(np.allclose(both.sum(0), end, rtol=0, atol=1e-12), "DI_SPLIT")
    return {
        k: dict(zip(("base", "global", "rest"), col.tolist(), strict=True))
        for k, col in zip(
            ("logit", "probability", "call"), both.mean(axis=1).T, strict=True
        )
    }


def interval(t, y, control, candidate):
    key = (t + 3 * 24 * 60 * level.MINUTE) // level.WEEK
    if len(np.unique(key)) < 2:
        return None
    return c.jackknife(t, y, control, candidate)


def rank_interval(t, gap, truth, auc):
    weeks = (t + 3 * 24 * 60 * level.MINUTE) // level.WEEK
    keys = np.unique(weeks)
    if len(keys) < 2 or auc is None:
        return None
    values = []
    for k in keys:
        keep = weeks != k
        z = w.side_metrics.exact_auc(gap[keep], truth[keep])
        if z is None:
            return None
        values.append(z)
    m = len(keys)
    radius = 1.96 * float(
        np.linalg.norm(values - np.mean(values)) * np.sqrt((m - 1) / m)
    )
    return dict(weeks=m, lo=auc - radius, hi=auc + radius)


def ref_gap(di):
    need((np.isin(di, [-1, 1])).all(), "DI_SIGN")
    lo, hi = (np.log(u / (n - u)) for u, n in (COUNTS["negative"], COUNTS["positive"]))
    need(lo > 0 > hi, "DI_REFERENCE_SIGN")
    return np.where(di < 0, lo, hi)


def comparison(t, y, di, raw, pred, prior):
    truth = y == 1
    need(len(y) > 0 and np.isin(y, [1, 2]).all(), "DI_TRUTH")
    refgap = ref_gap(di)
    rates = base.binary(refgap, truth)
    constant = np.full_like(pred, prior)
    opposite = int(((di < 0) == truth).sum())
    need(rates["correct"] == opposite, "DI_BENCHMARK")

    def metrics(gap):
        z = base.binary(gap, truth)
        continuation = interval(t, y, di.astype(float), gap)
        paired = interval(t, y, refgap, gap)
        if paired:
            need(
                all(
                    abs(paired[k]["delta"] - (z[k] - rates[k])) < 1.0e-12
                    for k in ("brier", "log_loss", "accuracy")
                ),
                "DI_PAIRED",
            )
        return dict(
            summary=z,
            auc_interval=rank_interval(t, gap, truth, z["auc"]),
            vs_train_di=paired,
            vs_prior=interval(t, y, constant, gap),
            vs_continuation=continuation["accuracy"] if continuation else None,
        )

    return dict(
        n=len(y),
        up=int(truth.sum()),
        opposite=opposite,
        continuation=len(y) - opposite,
        train_di=rates,
        raw=metrics(raw),
        candidate=metrics(pred),
    )


def evaluation(d, take, prior, bias, *, deep):
    scheduled = take & d["issued"]
    valid = scheduled & (d["side"] > 0)
    ts, y, di, raw, pred, last = (
        d[k][valid] for k in ("issue", "side", "di", "raw", "pred", "last")
    )
    result = dict(
        issued=int(scheduled.sum()),
        unknown=int((scheduled & (d["side"] < 0)).sum()),
        equal=int((scheduled & (d["side"] == 0)).sum()),
        zero_di=int((scheduled & (d["di"] == 0)).sum()),
    )
    need(
        result["zero_di"] == 0
        and result["issued"] == result["unknown"] + result["equal"] + len(y),
        "DI_SUPPORT",
    )
    result["all"] = comparison(ts, y, di, raw, pred, prior)
    for key, mask in (("negative", di < 0), ("positive", di > 0)):
        if not mask.any():
            result[key] = None
            continue
        part = comparison(ts[mask], y[mask], di[mask], raw[mask], pred[mask], prior)
        direct = d["direct"][valid][mask]
        weighted = d["weighted"][valid][mask]
        x = raw[mask]
        part["raw"]["split"] = split(
            x, direct, x - (prior + bias) - direct, prior + bias
        )
        part["candidate"]["split"] = split(
            pred[mask], weighted[:, 0], weighted[:, 1], prior
        )
        result[key] = part
    if deep:
        chosen = np.zeros(len(take), bool)
        issued = np.flatnonzero(scheduled)
        chosen[issued[np.fromiter(s.spaced(d["issue"][issued]), dtype=np.int64)]] = True
        local = np.abs(last) == 1
        keep = chosen[valid]
        both = np.isin(d["state"][valid], [5, 6])
        for key, mask in (("ordered", both), ("spaced", keep)):
            result[key] = (
                comparison(ts[mask], y[mask], di[mask], raw[mask], pred[mask], prior)
                if mask.any()
                else None
            )
        choice = last[local].astype(float)
        result["last"] = dict(
            n=int(local.sum()), right=int(((choice > 0) == (y[local] == 1)).sum())
        )
        for k, gap in (("raw", raw), ("candidate", pred)):
            iv = interval(ts[local], y[local], choice, gap[local])
            result["last"][k] = dict(
                correct=int(
                    np.where(y[local] == 1, gap[local] > 0, gap[local] < 0).sum()
                ),
                delta=iv["accuracy"] if iv else None,
            )
    return result


def check_result(out, p):
    need(
        p["protocol"] == protocol()
        and p["maximum_invocations"] == 1
        and not out["outputs"]
        and out["model_weights_unchanged"]
        and out["matched_first_and_turn"]
        and out["dev_scored"]
        and out["native_forwards"]
        == out["optimizer_updates"]
        == out["gradient_calls"]
        == 0
        and out["training_authorized"]
        is out["dev_fit"]
        is out["test_data_used"]
        is out["selection"]
        is out["economic_edge_proven"]
        is False,
        "DI_FROZEN",
    )
    old = read(p["strength"])
    control = read(p["baseline"])["years"]
    lock = read(out["lock"], LIMITS_FILE)
    need(
        lock["plan"] == ref(PLAN)
        and lock["train_counts"] == COUNTS
        and lock["train_issues"] == read(p["cutoffs"])["train_issues"]
        and not lock["dev_forecasts_opened"]
        and set(lock["opened_inputs"]) == train_paths(p)
        and lock["snapshot"] == p["snapshot"]
        and out["checkpoint_sha256"] == old["checkpoint_sha256"]
        and set(out["years"]) == set(old["years"]),
        "DI_LOCK",
    )
    parent = read(p["parent_result"])
    for k, z in out["years"].items():
        orig = old["years"][k]
        need(
            set(z["months"]) == set(orig["months"])
            and ("quarter" in z) == ("quarter" in orig),
            "DI_MONTHS",
        )
        pages = [
            (z, orig),
            *((m, orig["months"][month]) for month, m in z["months"].items()),
        ]
        if "quarter" in z:
            pages.append((z["quarter"], orig["quarter"]))
        for pg, src in pages:
            totals = pg["all"]
            need(
                pg["issued"] == src["all"]["selected"]
                and pg["unknown"] == src["all"]["missing"]
                and pg["equal"] == src["all"]["equal"]
                and pg["zero_di"] == 0
                and all(
                    totals[arm]["summary"] == src["all"][arm]
                    for arm in ("raw", "candidate")
                )
                and totals["opposite"] + totals["continuation"]
                == totals["n"]
                == sum(
                    block["n"] for block in (pg["negative"], pg["positive"]) if block
                ),
                "DI_REPLAY",
            )
            if "spaced" in pg:
                need(
                    pg["spaced"]["candidate"]["summary"]
                    == src["all"]["spaced"]["candidate"],
                    "DI_SPACING",
                )
        need(
            z["last"]["n"] == control[k]["close"]["last_n"]
            and z["last"]["right"] == control[k]["close"]["last_right"]
            and z["all"]["opposite"]
            == sum(
                v["all"]["higher" if sig[0] == "D" else "lower"]
                for sig, v in parent["years"][k]["mtf"].items()
                if v
            ),
            "DI_BASELINE",
        )
    return True


train_paths = r.train_paths


def measure(p, guard):
    parent = read(p["parent_result"])
    fit = read(p["fit"])
    archives = read(p["source"])
    control = read(p["baseline"])["years"]
    item = fit["outputs"][pc.CK]
    state = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    signature = w.digest(state)
    prior, bias = archives["prior"], archives["bias"]
    need(
        signature == parent["checkpoint_sha256"]
        and state["prior"].tolist() == [prior]
        and c.src.PARTS[3] == "global",
        "DI_CHECKPOINT",
    )
    beta = state["coefficients"]
    beta.setflags(write=False)
    guard["active_inputs"] = [p["inputs"]["feature_archive"]["path"]]
    provider = a.base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    tail = lock = None
    years = {}
    for year, name in zip(base.YEARS, c.src.FILES, strict=True):
        if year == a.DEV[0]:
            need(
                set(guard["physical_payload_opens"]) == train_paths(p)
                and not guard["denied_attempts"]
                and set(years) == set(map(str, a.TRAIN)),
                "DI_TRAIN",
            )
            counts = {
                sig: [
                    sum(pg[sig][metric] for pg in years.values())
                    for metric in ("up", "n")
                ]
                for sig in COUNTS
            }
            need(counts == COUNTS, "DI_TRAIN_PARITY")
            lock = h.publish(
                LIMITS_FILE,
                dict(
                    plan=ref(PLAN),
                    snapshot=p["snapshot"],
                    train_issues=sum(pg["issued"] for pg in years.values()),
                    train_counts=counts,
                    opened_inputs=sorted(guard["physical_payload_opens"]),
                    dev_forecasts_opened=False,
                ),
            )
            need(read(lock, LIMITS_FILE)["train_counts"] == counts, "DI_PERSIST")
            print("DI_TRAIN_VERIFIED", lock["sha256"], flush=True)
        need(year in a.TRAIN or (year in a.DEV and lock is not None), "DI_YEAR")
        data, pred, x, tail = s.replay_year(
            p, guard, year, name, archives, control, fit, beta, tail
        )
        t = data["issue"]
        ctx, evidence = r.closed_context(provider, t, year)
        need(
            dict(evidence, unscheduled=int((~data["issued"]).sum()))
            == parent["clocks"][str(year)]
            and np.array_equal(provider.issue_ns[data["rows"]], t)
            and np.allclose(
                data["raw"], prior + bias + data["parts"].sum(1), atol=1.0e-5, rtol=0
            ),
            "DI_FROZEN_ROWS",
        )
        data.update(
            di=np.sign(ctx[:, 0, 0]),
            pred=pred,
            direct=data["parts"][:, 3],
            weighted=x * beta,
        )
        all_rows = np.ones(len(t), bool)
        pg = evaluation(data, all_rows, prior, bias, deep=True)
        months = w._issue_months(t, year)
        pg["months"] = {}
        for m, sl in months.items():
            use = np.zeros(len(t), bool)
            use[sl] = True
            pg["months"][m] = evaluation(data, use, prior, bias, deep=m == "2026-06")
        if "quarter" in control[str(year)]:
            pg["quarter"] = evaluation(
                data,
                np.arange(len(t)) >= list(months.values())[-3].start,
                prior,
                bias,
                deep=True,
            )
        years[str(year)] = pg
        del data
    need(w.digest(state) == signature, "DI_WEIGHTS")
    result = dict(
        years=years,
        lock=lock,
        checkpoint_sha256=signature,
        outputs={},
        model_weights_unchanged=True,
        matched_first_and_turn=True,
        native_forwards=0,
        optimizer_updates=0,
        gradient_calls=0,
        training_authorized=False,
        dev_scored=True,
        dev_fit=False,
        selection=False,
        test_data_used=False,
        economic_edge_proven=False,
    )
    check_result(result, p)
    return result
