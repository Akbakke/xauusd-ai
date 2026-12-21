"""Attribute the change in conditional direction on exactly matched TRAIN issues."""

import hashlib

import numpy as np
from gx1.audit import native_m5_post_hit_di_blend_v1 as prev_job
from gx1.audit import native_m5_post_hit_recenter_v1 as audit

walk = prev_job.walk
a, w, h, read, ref, need = walk.a, walk.w, walk.h, walk.read, walk.ref, walk.need
base, d = walk.base, walk.d
NAME = "M5_FIRST_PASSAGE_POST_HIT_DI_SCALE_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
RUNTIME = base.runner.side(NAME, "RUNTIME")
PARENT_NAME = prev_job.NAME
PARENT = dict(
    path=str(prev_job.ROOT / "TERMINAL.json"),
    sha256="103496fd830aef34e1b8edd5793235987b43f36ade00de0010b3c1561c6680f3",
)
YEARS = walk.YEARS


def protocol():
    return dict(
        years=list(YEARS),
        primary=2024,
        anchor=5,
        horizon=60,
        question="What drove the increase in UP calls and loss of DOWN recall when blending? Can restoring preyear WALK dispersion alone correct it?",
        intervention="Keep DI_BLEND location and standardized deviation, replace only its logit scale with WALK scale. Use all scheduled issues on [t-7d,t) within year, independent of direction and labels. Before a complete window or with degenerate scales, preserve both endpoints and assign differences to the residual.",
        method="Attribute changes in hits, calls, Brier, log loss, and AUC by averaging marginal effects over all six orders of replacing the forecast level, dispersion and standardized residual. The residual is not pure rank. Report actual AUC separately. Only scale restoration is a candidate.",
        gates=audit.protocol()["decision"],
        extra="Require the prior DI_BLEND gate suite unchanged vs WALK. Also reduce annual and mean absolute monthly UP bias vs blend and recover DOWN recall vs blend in all years. Preserve 2024 Q4 and hourly balanced accuracy vs WALK. Reject any failed or unknown gate. No selection or scaling.",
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
    ev = goal["evidence"]["post_hit_di_blend"]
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
        "DI_SCALE_SOURCE",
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
        == "5b57cef530cd017a00b7d8fcbaae720c3ba32bc70259407a80b8e05351eadecf"
        and t["result"]["sha256"]
        == "06bd80b20aac9be2d04c7260c9c0b7fe0edf350ea390f15ba8efccda3800424f"
        and lane["final_archive"]["sha256"]
        == "875be64746216df6dc6f90adee59be492e02d26cfded311532d8ce30232bd8e2"
        and sum(
            not v
            for checks in out["decision"]["checks"].values()
            for v in checks.values()
        )
        == 25
        and prev_job.check_result(out, prev),
        "DI_SCALE_PARENT",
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
        and inputs == prev["inputs"]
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
        "DI_SCALE_AXES",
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


def contrasts(t, issued, raw, mix):
    """Bit 0 selects the blended level, bit 1 the scale, bit 2 the residual."""
    need(
        t.ndim == 1
        and len(t) > 0
        and t.dtype == np.int64
        and t.shape == issued.shape == raw.shape == mix.shape
        and issued.dtype == bool
        and np.isfinite(raw).all()
        and np.isfinite(mix).all()
        and (np.diff(t) > 0).all()
        and np.array_equal(raw[~issued], mix[~issued]),
        "SCALE_AXIS",
    )
    left = np.searchsorted(t, t - audit.level.WEEK)

    def total(z):
        sums = np.r_[
            np.longdouble(0), np.cumsum(np.where(issued, z, 0), dtype=np.longdouble)
        ]
        return sums[:-1] - sums[left]

    n = total(issued).astype(np.int64)

    def moments(x):
        mu = total(x) / np.maximum(n, 1)
        var = total(x.astype(np.longdouble) ** 2) / np.maximum(n, 1) - mu**2
        return mu.astype(float), np.sqrt(np.maximum(var, 0)).astype(float)

    stats = [moments(z) for z in (raw, mix)]
    ok = issued & (t - t[0] >= audit.level.WEEK) & (n >= 2)
    for mu, s in stats:
        ok &= s > np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(mu))
    components = []
    for x, (mu, s) in zip((raw, mix), stats, strict=True):
        mu[~ok] = 0.0
        s[~ok] = 1.0
        components.append((mu, s, (x - mu) / s))
    arms = [
        components[i & 1][0] + components[(i >> 1) & 1][1] * components[i >> 2][2]
        for i in range(8)
    ]
    need(
        all(np.isfinite(x).all() for x in arms)
        and np.allclose(arms[0], raw, atol=1e-12, rtol=0)
        and np.allclose(arms[7], mix, atol=1e-12, rtol=0)
        and np.array_equal(arms[5][~ok], mix[~ok]),
        "SCALE_ENDPOINTS",
    )
    arms[0], arms[7] = raw, mix
    return arms, np.where(ok, n, 0)


def allocate(values):
    need(
        len(values) == 8 and all(v.keys() == values[0].keys() for v in values),
        "SCALE_CELLS",
    )
    keys = list(values[0])
    table = np.array([[v[k] for k in keys] for v in values], float)
    need(np.isfinite(table).all(), "SCALE_FINITE")
    report = {}
    for bit, name in ((1, "level"), (2, "dispersion"), (4, "residual")):
        delta = (
            sum(
                (table[i + bit] - table[i]) * (2 if i.bit_count() in (0, 2) else 1)
                for i in range(8)
                if not i & bit
            )
            / 6
        )
        report[name] = dict(zip(keys, delta.tolist(), strict=True))
    need(
        all(
            abs(sum(v[k] for v in report.values()) - (values[-1][k] - values[0][k]))
            < 1e-9
            for k in keys
        ),
        "SCALE_SUM",
    )
    return report


def explain(arms, side, rows):
    up = side[rows] == 1
    need(
        up.any() and (~up).any() and np.isin(side[rows], (1, 2)).all(), "SCALE_SUPPORT"
    )
    values = []
    for gap in arms:
        z = gap[rows]
        v = base.binary(z, up)
        values.append(
            dict(
                up_hits=int((up & (z > 0)).sum()),
                down_hits=int((~up & (z < 0)).sum()),
                **{
                    k: v[k]
                    for k in (
                        "up_calls",
                        "correct",
                        "ties",
                        "balanced",
                        "brier",
                        "log_loss",
                        "auc",
                        "mean_p_up",
                    )
                },
            )
        )
    return dict(
        n=len(rows),
        up=int(up.sum()),
        walk=values[0],
        mix=values[7],
        restored=values[5],
        dispersion_only=values[2],
        contributions=allocate(values),
    )


def evaluate(record, old, year):
    t, issued, y, raw, probs = (
        record[k] for k in ("issue", "issued", "side", "walk", "probs")
    )
    mix, _, _ = prev_job.blend(t, issued, record["ctx"][:, 0, 0], raw, probs)
    arms, count = contrasts(t, issued, raw, mix)
    fixed = arms[5]
    updated = audit.level.replace_side(probs, fixed)
    updated[~issued] = probs[~issued]
    need(
        np.array_equal(updated[:, 0], probs[:, 0])
        and (updated[:, 1:] > 0).all()
        and np.allclose(
            np.log(updated[:, 1]) - np.log(updated[:, 2]), fixed, atol=1e-12, rtol=0
        ),
        "SCALE_MASS",
    )
    months = w._issue_months(t, year)
    checked = 0
    for sl in months.values():
        rows = np.flatnonzero(issued[sl]) + sl.start
        for i in rows[[0, -1]]:
            mask = issued & (t >= t[i] - audit.level.WEEK) & (t < t[i])
            if t[i] - t[0] >= audit.level.WEEK:
                need(count[i] > 0 and count[i] == mask.sum(), "SCALE_HISTORY")
                for k, x in enumerate((raw, mix)):
                    expected = mix[mask].mean() + np.std(raw[mask]) * (
                        x[i] - np.mean(x[mask])
                    ) / np.std(x[mask])
                    need(abs(arms[1 + 4 * k][i] - expected) < 1e-11, "SCALE_REFERENCE")
            else:
                need(count[i] == 0 and fixed[i] == mix[i], "SCALE_COLD")
            checked += 1
    pg = audit.compare_gaps(record, old, year, fixed, updated, count)
    idx = np.flatnonzero(issued)
    rows = idx[y[idx] > 0]
    quarter = rows[rows >= months[f"{year}-10"].start]
    hourly = idx[list(d.s.spaced(t[idx]))]
    thin = hourly[y[hourly] > 0]
    need((np.diff(t[thin]) >= 60 * d.level.MINUTE).all(), "SCALE_HOUR")
    pg.update(
        checked=checked,
        compared=d.interval(t[rows], y[rows], mix[rows], fixed[rows]),
        attribution={
            k: explain(arms, y, z)
            for k, z in (
                ("annual", rows),
                ("quarter", quarter),
                ("hourly", thin),
                ("warm", rows[count[rows] > 0]),
            )
        },
        hourly=dict(
            issued=len(hourly),
            walk=base.binary(raw[thin], y[thin] == 1),
            fixed=base.binary(fixed[thin], y[thin] == 1),
            paired=d.interval(t[thin], y[thin], raw[thin], fixed[thin]),
        ),
    )
    return pg


def verdict(pages, old, blended):
    checks = prev_job.verdict(pages, old)["checks"]
    for k, v in pages.items():
        f, m = v["fixed"], blended[k]["fixed"]
        checks[k].update(
            vs_mix_down=f["recall_down"] > m["recall_down"],
            vs_mix_bias=abs(f["up_bias"]) < abs(m["up_bias"]),
            vs_mix_month=v["month_bias"]["fixed"] < blended[k]["month_bias"]["fixed"],
        )
    z = pages["2024"]
    checks["2024"].update(
        q4_balanced=z["quarter"]["fixed"]["balanced"]
        >= old["2024"]["quarter"]["walk"]["balanced"],
        hourly_balanced=z["hourly"]["fixed"]["balanced"]
        >= z["hourly"]["walk"]["balanced"],
    )
    return dict(checks=checks, all_pass=all(all(v.values()) for v in checks.values()))


def check_result(out, p):
    src = read(p["source_walk"])
    pages = out["pages"]
    need(
        set(pages) == set(map(str, YEARS))
        and p["protocol"] == protocol()
        and out["decision"]
        == verdict(pages, src["pages"], read(p["parent_result"])["pages"])
        and p["maximum_invocations"] == 1
        and p["maximum_native_forwards"]
        == out["native_forwards"]
        == out["gradient_calls"]
        == out["optimizer_updates"]
        == 0
        and not out["outputs"]
        and out["checkpoint_sha256"] == base.FINAL
        and out["checkpoints"] == src["checkpoints"]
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
        )
        and audit.check_pages(pages, src),
        "SCALE_RESULT",
    )
    prior = read(p["parent_result"])["pages"]
    for yr, v in pages.items():
        thin = v["hourly"]
        need(
            v["checked"] == 24
            and thin["walk"]["n"]
            == thin["fixed"]["n"]
            == prior[yr]["hourly"]["fixed"]["n"]
            and thin["walk"]["auc"] == prior[yr]["hourly"]["walk"]["auc"]
            and thin["walk"]["up"] == thin["fixed"]["up"]
            and v["fixed"]["n"] == prior[yr]["fixed"]["n"]
            and abs(
                thin["paired"]["accuracy"]["delta"]
                - thin["fixed"]["accuracy"]
                + thin["walk"]["accuracy"]
            )
            < 1e-12,
            "SCALE_CLOCK",
        )
        for part in ("annual", "quarter", "hourly"):
            old = src["pages"][yr]
            left = (
                old["walk"]
                if part == "annual"
                else prior[yr][part]["walk"]
                if part == "hourly"
                else old[part]["walk"]
            )
            before, after = (
                z["fixed"] if part == "annual" else z[part]["fixed"]
                for z in (prior[yr], v)
            )
            report = v["attribution"][part]
            for arm, metric in (("walk", left), ("mix", before), ("restored", after)):
                need(
                    report["n"] == metric["n"]
                    and report["up"] == metric["up"]
                    and all(
                        report[arm][k] == metric[k]
                        for k in (
                            "up_calls",
                            "correct",
                            "ties",
                            "balanced",
                            "brier",
                            "log_loss",
                            "auc",
                            "mean_p_up",
                        )
                    ),
                    "SCALE_PARITY",
                )
            for k in report["mix"]:
                need(
                    abs(
                        sum(r[k] for r in report["contributions"].values())
                        - report["mix"][k]
                        + report["walk"][k]
                    )
                    < 1e-9,
                    "SCALE_RECHECK",
                )
    return True


def measure(p, guard):
    src = read(p["source_walk"])
    pages = {}
    for year, f in zip(YEARS, walk.FILES, strict=True):
        k = str(year)
        need(
            p["inputs"][f]["path"] not in guard["physical_payload_opens"]
            and p["folds"][k]["last_target_ns"] < p["axes"][k]["first_issue_ns"],
            "DI_UNOPENED",
        )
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
        pages[k] = evaluate(record, src["pages"][k], year)
        del record
    out = dict(
        pages=pages,
        decision=verdict(pages, src["pages"], read(p["parent_result"])["pages"]),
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
