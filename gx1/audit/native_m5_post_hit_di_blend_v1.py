"""Test a single fixed same-sign combination with the earlier WALK predictions."""

import hashlib

import numpy as np
from gx1.audit import native_m5_post_hit_di_magnitude_v1 as prev_job
from gx1.audit import native_m5_post_hit_recenter_v1 as audit

walk = prev_job.walk
a, w, h, read, ref, need = walk.a, walk.w, walk.h, walk.read, walk.ref, walk.need
base, d = walk.base, walk.d
NAME = "M5_FIRST_PASSAGE_POST_HIT_DI_BLEND_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
RUNTIME = base.runner.side(NAME, "RUNTIME")
PARENT_NAME = prev_job.NAME
PARENT = dict(
    path=str(prev_job.ROOT / "TERMINAL.json"),
    sha256="bfc4cdaf9f07087520379baae684c96b2fab1f0c1f5a9953148587cd04019e0f",
)
YEARS = walk.YEARS


def protocol():
    return dict(
        years=list(YEARS),
        primary=2024,
        anchor=5,
        horizon=60,
        question="Can DI magnitude add ranking to preyear WALK without degrading calibration?",
        intervention="Within each M5 sign in each TRAIN year use prior scheduled issues in [t-7d,t). Rank current -DI by fraction below plus half ties. Take that linearly interpolated quantile of past WALK logits. Average this and current raw WALK logit equally. Cold start and closures unchanged. Preserve equality, first and ordered probabilities.",
        gates=audit.protocol()["decision"],
        extra="Also require within-sign mean AUC above WALK in each year, higher accuracy at hourly spacing in 2024, positive lower weekly limit on 2024 within-sign rank gain and no Q4 AUC loss. All gates required. No tuning of mixing ratio or lookback.",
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
    ev = goal["evidence"]["post_hit_di_magnitude"]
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
        "DI_BLEND_SOURCE",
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
        == "a9d4c8379866ea30647019b783533957b1ea1de5d491742411566f322ca60569"
        and t["result"]["sha256"]
        == "7b489f78ce5513ee09f3a48efd3be088e44bef4a33ff54eae41351cca63ca889"
        and lane["final_archive"]["sha256"]
        == "19f68739b1c8611be780e35919495b087f817065c1a0e1662cf72dc7364add08"
        and [
            k
            for checks in out["decision"]["checks"].values()
            for k, v in checks.items()
            if not v
        ]
        == ["walk"]
        and prev_job.check_result(out, prev),
        "DI_BLEND_PARENT",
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
        "DI_BLEND_AXES",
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


def blend(t, issued, di, raw, probs):
    """Raw prior forecasts only. No realized outcome enters the mapping."""
    need(
        t.ndim == 1
        and t.dtype == np.int64
        and len(t) > 0
        and (np.diff(t) > 0).all()
        and t.shape == issued.shape == di.shape == raw.shape
        and issued.dtype == bool
        and raw.dtype == np.float64
        and np.isfinite(raw).all()
        and np.isfinite(di).all()
        and (np.abs(di) <= 1).all()
        and (di[issued] != 0).all()
        and probs.shape == (len(raw), 3)
        and (probs[:, 1:] > 0).all()
        and np.allclose(
            np.log(probs[:, 1]) - np.log(probs[:, 2]), raw, rtol=0, atol=1e-12
        ),
        "BLEND_AXIS",
    )
    z = raw.copy()
    count = np.zeros(len(t), np.int64)
    for s in (-1, 1):
        ids = np.flatnonzero(issued & (di * s > 0))
        starts = np.searchsorted(t[ids], t[ids] - audit.level.WEEK)
        count[ids] = np.arange(len(ids)) - starts
        rank = -di[ids].astype(float)
        gap = raw[ids]
        for j, start in enumerate(starts):
            if j == start:
                continue
            prev = rank[start:j]
            q = (
                np.count_nonzero(prev < rank[j])
                + 0.5 * np.count_nonzero(prev == rank[j])
            ) / len(prev)
            index = q * (len(prev) - 1)
            lo = int(index)
            hi = min(lo + 1, len(prev) - 1)
            values = np.partition(gap[start:j], (lo, hi))
            quantile = values[lo] + (values[hi] - values[lo]) * (index - lo)
            z[ids[j]] = 0.5 * (gap[j] + quantile)
    updated = audit.level.replace_side(probs, z)
    updated[count == 0] = probs[count == 0]
    need(
        np.array_equal(updated[:, 0], probs[:, 0])
        and np.array_equal(z[count == 0], raw[count == 0])
        and np.allclose(
            np.log(updated[:, 1]) - np.log(updated[:, 2]), z, atol=1e-12, rtol=0
        ),
        "BLEND_MASS",
    )
    return z, updated, count


def evaluate(record, old, year):
    t, issued, y, raw, probs = (
        record[k] for k in ("issue", "issued", "side", "walk", "probs")
    )
    di = record["ctx"][:, 0, 0]
    z, updated, count = blend(t, issued, di, raw, probs)
    # Independently recompute a boundary pair every month, including week and month crossings.
    checked = 0
    for sl in w._issue_months(t, year).values():
        rows = np.flatnonzero(issued[sl]) + sl.start
        for i in rows[[0, -1]]:
            take = (
                issued
                & (t >= t[i] - audit.level.WEEK)
                & (t < t[i])
                & (np.sign(di) == np.sign(di[i]))
            )
            need(int(take.sum()) == count[i], "BLEND_HISTORY")
            if count[i]:
                q = np.where(
                    di[take] > di[i], 1.0, np.where(di[take] == di[i], 0.5, 0.0)
                ).mean()
                need(
                    abs(0.5 * (raw[i] + np.quantile(raw[take], q)) - z[i]) < 1e-12,
                    "BLEND_REFERENCE",
                )
            checked += 1
    pg = audit.compare_gaps(record, old, year, z, updated, count)
    idx = np.flatnonzero(issued)
    hourly = idx[list(d.s.spaced(t[idx]))]
    use = hourly[y[hourly] > 0]
    need((np.diff(t[use]) >= 60 * d.level.MINUTE).all(), "BLEND_HOUR")
    pg.update(
        checked=checked,
        hourly=dict(
            issued=len(hourly),
            walk=base.binary(raw[use], y[use] == 1),
            fixed=base.binary(z[use], y[use] == 1),
            paired=d.interval(t[use], y[use], raw[use], z[use]),
        ),
    )
    return pg


def verdict(pages, original):
    checks = audit.verdict(pages, original)["checks"]
    for k, pg in pages.items():
        checks[k]["within"] = pg["rank_delta"]["within"]["delta"] > 0
    end = pages["2024"]
    checks["2024"].update(
        hourly=end["hourly"]["fixed"]["correct"] > end["hourly"]["walk"]["correct"],
        within_lower=end["rank_delta"]["within"]["lo"] > 0,
        q4_auc=end["quarter"]["fixed"]["auc"]
        >= original["2024"]["quarter"]["walk"]["auc"],
    )
    return dict(checks=checks, all_pass=all(all(v.values()) for v in checks.values()))


def check_result(out, p):
    src = read(p["source_walk"])
    pages = out["pages"]
    need(
        set(pages) == set(map(str, YEARS))
        and p["protocol"] == protocol()
        and out["decision"] == verdict(pages, src["pages"])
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
        "BLEND_RESULT",
    )
    prior = read(p["parent_result"])["pages"]
    for yr, v in pages.items():
        thin = v["hourly"]
        need(
            v["checked"] == 24
            and thin["walk"]["n"] == thin["fixed"]["n"] == prior[yr]["hourly"]["n"]
            and thin["walk"]["auc"] == prior[yr]["hourly"]["walk"]["auc"]
            and thin["walk"]["up"] == thin["fixed"]["up"]
            and v["fixed"]["n"] == prior[yr]["n"]
            and abs(
                thin["paired"]["accuracy"]["delta"]
                - thin["fixed"]["accuracy"]
                + thin["walk"]["accuracy"]
            )
            < 1e-12,
            "BLEND_CLOCK",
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
        decision=verdict(pages, src["pages"]),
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
