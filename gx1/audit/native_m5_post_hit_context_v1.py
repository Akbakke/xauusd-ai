"""Paired +60 intervention at the frozen, gated readout. Six archives only."""

import numpy as np
from gx1.audit import native_m5_post_hit_level_v1 as src

a, w, h, need, read, ref = src.a, src.w, src.h, src.need, src.read, src.ref
level, base = src.level, src.base
ep, path = src.ep, src.path
NAME = "M5_FIRST_PASSAGE_POST_HIT_CONTEXT_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
RUNTIME = base.runner.side(NAME, "RUNTIME")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT_NAME = src.NAME
PARENT = dict(
    path=str(src.ROOT / "TERMINAL.json"),
    sha256="b81892153a9b301755f448769b976ea502d0b99e97a56f81439f75caac5e41a0",
)


def protocol():
    return dict(
        control=base.FINAL,
        lead_minutes=60,
        anchor_minutes=5,
        change="Subtract only the direct global projection in the UP minus DOWN contrast at observed LayerNorm and GELU gates. No trailing adjustment, threshold shift, retraining or change in other probabilities.",
        train_basis="Direct global contribution dominates monthly mean logit covariance in all four TRAIN years. Treat this as a local intervention, not removal of context from the network.",
        primary=src.protocol()["primary"],
        comparison=src.protocol()["comparison"],
        uncertainty="Paired Monday UTC week delete-one jackknife of differences to control. Descriptive normal intervals. Overlap and cross-week dependence remain.",
        inputs=list(src.FILES),
        test_data_used=False,
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    base.recent.require_dev(goal)
    lane = policy[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_level"]
    term = read(PARENT)
    prev = read(term["plan"], src.PLAN)
    out = read(term["result"])
    live = read(ref(RUNTIME))
    w.f.cuda.core.future_cuda_require_runtime(live)
    q = read(ref(QUALIFICATION))
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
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
        "CONTEXT_SOURCE",
    )
    need(
        term["status"] == "COMPLETE"
        and term["source_unchanged"]
        and not term["test_data_used"]
        and lane["terminal"] == ev["terminal"] == PARENT
        and lane["final_archive"] == ev["final_archive"]
        and term["exit_code"]
        == term["remaining_invocations"]
        == lane["remaining_invocations"]
        == 0
        and not lane["execution_authorized"]
        and term["plan"] == lane["plan"] == out["plan"] == ev["plan"]
        and term["plan"]["sha256"]
        == "e92abd83132154758713fc23db27cbe1eb9520a9665cb40f510c8babbb8a9c64"
        and lane["result"] == term["result"] == ev["result"]
        and term["result"]["sha256"]
        == "fa4a5ba109c394093ee8f4b7091524d95247efeb7abfd4fbed710970c9b3a002"
        and src.check_result(out, prev)
        and src.PARTS[3] == "global"
        and ev["parts"] == list(src.PARTS)
        and all(
            ev["decomposition"][str(y)]["monthly_logit_covariance_shares"][3] > 0.5
            for y in a.TRAIN
        )
        and ev["decision"] == "REJECT_WHOLE_GAP_CENTERING_2025_LOSS_WORSE",
        "CONTEXT_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=PARENT_NAME
    )
    inputs = {k: out["outputs"][k]["arrays"] for k in src.FILES}
    need(
        len(inputs) == 6
        and all(h.typed(v, src.ROOT / k).is_file() for k, v in inputs.items()),
        "CONTEXT_INPUTS",
    )
    refs = [
        ref(RUNTIME),
        prev["parent_plan"],
        prev["parent_terminal"],
        prev["parent_result"],
        prev["parent_final"],
        *prev["evidence"],
    ]
    need(
        len({v["path"] for v in refs}) == len(refs)
        and all(ref(h.typed(v)) == v for v in refs),
        "CONTEXT_PROOF",
    )
    return dict(
        prev,
        name=NAME,
        source_commit=head,
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=term["result"],
        parent_final=lane["final_archive"],
        baseline_result=prev["parent_result"],
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        maximum_native_forwards=0,
        evidence=refs,
        protocol=protocol(),
    )


def jackknife(issue, side, raw, fixed):
    """Preserve all matched observations within each UTC calendar week."""
    use = side > 0
    y = side[use] == 1
    day = 24 * 60 * level.MINUTE
    week = (issue[use] + 3 * day) // level.WEEK
    keys, ix, count = np.unique(week, return_inverse=True, return_counts=True)
    n = len(week)
    m = len(keys)
    need(m >= 2 and (count > 0).all(), "CONTEXT_WEEKS")

    def metrics(x):
        g = x[use]
        p = np.exp(-np.logaddexp(0.0, -g))
        return np.stack(
            [
                np.square(p - y),
                np.logaddexp(0.0, np.where(y, -g, g)),
                np.where(y, g > 0, g < 0) * 1.0,
            ]
        )

    out = dict(weeks=m)
    for name, d in zip(
        ("brier", "log_loss", "accuracy"), metrics(fixed) - metrics(raw), strict=True
    ):
        sums = np.bincount(ix, weights=d)
        estimates = (sums.sum() - sums) / (n - count)
        se = float(np.linalg.norm(estimates - estimates.mean()) * np.sqrt((m - 1) / m))
        z = float(d.mean())
        out[name] = dict(
            delta=z,
            lo=z - 1.96 * se,
            hi=z + 1.96 * se,
            weeks_lower=int((sums < 0).sum()),
            weeks_higher=int((sums > 0).sum()),
        )
    return out


def intervene(data, prior, bias):
    gap, prob = level.without_direct_global(data["raw"], data["probs"], data["parts"])
    other = data["parts"][:, [0, 1, 2, 4]].sum(1)
    need(
        np.array_equal(prob[:, 0], data["probs"][:, 0])
        and np.allclose(gap, other + prior + bias, rtol=0, atol=1e-5)
        and np.allclose(
            gap, np.log(prob[:, 1]) - np.log(prob[:, 2]), rtol=0, atol=1e-12
        ),
        "CONTEXT_INTERVENTION",
    )
    return dict(data, fixed=gap, drift=data["parts"][:, 3])


def panel(data, year, previous, old):
    year_report = src.panels(data, year, old)
    months = w._issue_months(data["issue"], year)

    def check(z, d, sl):
        need(
            all(
                z[k] == d[k]
                for k in ("rows", "counts", "states", "issued", "first", "turn", "raw")
            ),
            "CONTEXT_REPLAY",
        )
        z["direct_mean"] = z.pop("past_mean")
        need(
            abs(z["raw"]["mean_gap"] - z["fixed"]["mean_gap"] - z["direct_mean"])
            < 1e-12,
            "CONTEXT_GAP",
        )
        z["paired"] = jackknife(
            *(data[k][sl] for k in ("issue", "side", "raw", "fixed"))
        )
        for k in ("brier", "log_loss", "accuracy"):
            need(
                abs(z["paired"][k]["delta"] - z["fixed"][k] + z["raw"][k]) < 1e-12,
                "CONTEXT_PAIR",
            )

    check(year_report, previous, slice(None))
    check(year_report["both"], previous["both"], np.isin(data["state"], [5, 6]))
    for k, v in months.items():
        check(year_report["months"][k], previous["months"][k], v)
    if "quarter" in previous:
        check(
            year_report["quarter"],
            previous["quarter"],
            slice(list(months.values())[-3].start, None),
        )
    return year_report


def decisions(years, control):
    out = {
        k: src.decision(years[k], list(years[k]["months"].values()), control[k])
        for k in ("2025", "2026")
    }
    out["Q2"] = src.decision(
        years["2026"]["quarter"],
        list(years["2026"]["months"].values())[-3:],
        control["2026"]["quarter"],
    )
    return out


def check_result(out, p):
    need(
        p["protocol"] == protocol()
        and p["maximum_invocations"] == 1
        and not p["output_names"]
        and not out["outputs"]
        and out["checkpoint_sha256"] == base.FINAL
        and out["native_forwards"] == p["maximum_native_forwards"] == 0
        and out["optimizer_updates"] == out["gradient_calls"] == 0
        and out["dev_scored"]
        and out["matched_first_and_turn"]
        and out["equal_mass_unchanged"]
        and out["test_data_used"]
        is out["training_authorized"]
        is out["selection"]
        is out["dev_fit"]
        is out["economic_edge_proven"]
        is False,
        "CONTEXT_BOUNDARY",
    )
    before = read(p["parent_result"])["years"]
    control = read(p["baseline_result"])["years"]
    years = out["years"]
    need(
        set(years) == set(before) == set(control)
        and out["decision"] == decisions(years, control),
        "CONTEXT_YEARS",
    )
    for key, z in years.items():
        need(
            z["rows"]
            == sum(m["rows"] for m in z["months"].values())
            == before[key]["rows"]
            and z["raw"] == before[key]["raw"]
            and z["raw"]["n"] == z["fixed"]["n"] == sum(z["counts"][2:])
            and z["turn"] == before[key]["turn"]
            and z["first"] == before[key]["first"],
            "CONTEXT_MATCH",
        )
    return True


def measure(p, guard):
    prev = read(p["parent_result"])
    old = read(p["baseline_result"])["years"]
    years = {}
    for year, name in zip(base.YEARS, src.FILES, strict=True):
        data = a.load_named(
            p["inputs"][name], guard, tuple(prev["outputs"][name]["array_headers"])
        )
        k = str(year)
        issue = data["issue"]
        need(
            len(issue) == old[k]["rows"]
            and issue[-1] == old[k]["last_issue_ns"]
            and issue[-1] + 288 * src.task.TICK < src.a.first.hit.TEST_START_NS
            and (np.diff(issue) > 0).all()
            and (issue % src.task.TICK == 0).all()
            and not ((data["side"] >= 0) & ~data["issued"]).any(),
            "CONTEXT_ISSUES",
        )
        current = intervene(data, prev["prior"], prev["bias"])
        need(
            all(
                current[key] is data[key]
                for key in data
                if key not in ("fixed", "drift")
            ),
            "CONTEXT_IMMUTABLE",
        )
        years[k] = panel(current, year, prev["years"][k], old[k])
        del data, current
        print("CONTEXT_ARCHIVE", year, len(issue), flush=True)
    out = dict(
        years=years,
        outputs={},
        native_forwards=0,
        optimizer_updates=0,
        gradient_calls=0,
        training_authorized=False,
        matched_first_and_turn=True,
        equal_mass_unchanged=True,
        checkpoint_sha256=base.FINAL,
        model_weights_unchanged=True,
        decision=decisions(years, old),
        test_data_used=False,
        selection=False,
        dev_scored=True,
        dev_fit=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out
