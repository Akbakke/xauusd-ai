"""One frozen TRAIN intervention on +60 level, with a separate clock per M5 sign."""

import hashlib

import numpy as np

from gx1.audit import native_m5_post_hit_walk_v1 as walk
from gx1.models import native_m5_close_level_v1 as level

a, w, h, read, ref, need = walk.a, walk.w, walk.h, walk.read, walk.ref, walk.need
score, base, d = walk.score, walk.base, walk.d
NAME = "M5_FIRST_PASSAGE_POST_HIT_RECENTER_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
RUNTIME = base.runner.side(NAME, "RUNTIME")
PARENT_NAME = walk.NAME
PARENT = dict(
    path=str(walk.ROOT / "TERMINAL.json"),
    sha256="25bd1a76436cffdc2b953e3e0e17dddd744d941c2bb6d3c975e4cc42276d25ef",
)
YEARS = walk.YEARS


def protocol():
    return dict(
        question="Does removing recent within-sign level drift improve pre-year sequence forecasts and preserve ranking?",
        primary=2024,
        years=list(YEARS),
        steps=walk.protocol()["steps"],
        anchor=5,
        horizon=60,
        correction="Raw log odds minus mean of earlier scheduled raw log odds from the same M5 DI sign on [t-7d,t), plus that sign's previous-years empirical log odds. Separate cold start per checkpoint. Use sign prior alone until a past forecast exists.",
        invariant="No outcome in the correction, no current or future forecast in the mean. Fixed zero logit cutoff. Preserve equality mass, first and ordered turn. No model or normalization changes.",
        evaluation="Same issues, local support and weeks as WALK. Keep step 1109 and PCONTRAST separate. Report quarterly tail, each month, weekly paired intervals, within-sign AUC and within-week same-sign AUC.",
        decision="All WALK gates and each year vs raw: reduce aggregate absolute call bias and mean absolute monthly call bias, increase balanced accuracy and AUC, lower Brier and log loss, no fewer correct overall or on ordered double hits. No lower Q4 accuracy or higher Q4 losses in 2024. No scaling.",
        limitation=walk.protocol()["limitation"],
        uncertainty=walk.protocol()["uncertainty"],
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    p = read(ref(h.POLICY))
    node = p["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    lane = p[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_walk"]
    t = read(PARENT)
    prev = read(t["plan"], walk.PLAN)
    out = read(t["result"], walk.ROOT / "RESULT.json")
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
        "RECENTER_SOURCE",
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
        == "da7407d3aa260514237f163c05638fae5b379b034cfc2de0866679b589b5c3b4"
        and t["result"]["sha256"]
        == "a68dfd57ee11b31556e33e4d017f70f40340a1c468de21f81066f1374a391ceb"
        and lane["final_archive"]["sha256"]
        == "d19376dace2337ad55e9db04aa56071973b6c20afeb25d809a73e5722c52f6f5"
        and walk.check_result(out, prev),
        "RECENTER_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )
    inputs = {f: out["outputs"][f]["arrays"] for f in walk.FILES}
    need(
        inputs == ev["outputs"]
        and all(
            h.typed(item) == walk.ROOT / f and h.typed(item).is_file()
            for f, item in inputs.items()
        )
        and prev["folds"] == walk.boundaries(prev["trajectory"]["visits"], prev["axes"])
        and prev["axes"]["2024"]["last_target_maturity_ns"] < prev["start_dev"]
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
        "RECENTER_AXES",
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
        evidence=[ref(RUNTIME)],
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        maximum_invocations=1,
        maximum_native_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        selection=False,
        **{
            k: prev[k]
            for k in (
                "years",
                "axes",
                "folds",
                "execution",
                "first_comparison",
                "start_dev",
            )
        },
    )


def recenter(t, issued, sign, raw, probs, history):
    """Inputs exclude current-year targets. Never use unissued or corrected logits as history."""
    need(
        t.shape == issued.shape == sign.shape == raw.shape
        and raw.dtype == np.float64
        and issued.dtype == bool
        and probs.shape == (len(raw), 3)
        and np.isin(sign[issued], (-1, 1)).all()
        and (probs[:, 1:] > 0).all()
        and np.allclose(
            np.log(probs[:, 1]) - np.log(probs[:, 2]), raw, rtol=0, atol=1e-12
        ),
        "RECENTER_AXIS",
    )
    fixed = raw.copy()
    count = np.zeros(len(raw), np.int64)
    for s, k in ((-1, "negative"), (1, "positive")):
        prior = history[k]
        n, up = prior["n"], prior["up"]
        need(
            0 < up < n and prior["gap"] == float(np.log(up / (n - up))), "RECENTER_RATE"
        )
        take = issued & (sign == s)
        avg, seen = level.gap_from_history(t, take, raw)
        count[take] = seen[take]
        fixed[take] = prior["gap"] + np.where(
            seen[take] > 0, raw[take] - avg[take], 0.0
        )
    new = level.replace_side(probs, fixed)
    new[~issued] = probs[~issued]
    need(
        np.array_equal(new[:, 0], probs[:, 0])
        and np.allclose(
            np.log(new[:, 1]) - np.log(new[:, 2]), fixed, rtol=0, atol=1e-12
        ),
        "RECENTER_MASS",
    )
    return fixed, new, count


def evaluate(record, old, year):
    gaps = recenter(
        record["issue"],
        record["issued"],
        np.sign(record["ctx"][:, 0, 0]),
        record["walk"],
        record["probs"],
        old["history"],
    )
    return compare_gaps(record, old, year, *gaps)


def compare_gaps(record, old, year, z, updated, count):
    """Score a frozen endpoint intervention on exactly the WALK support."""
    t, issued, y, raw = (record[k] for k in ("issue", "issued", "side", "walk"))
    history = old["history"]
    sign = np.sign(record["ctx"][:, 0, 0])
    control = dict(record, raw=raw)
    candidate = dict(record, raw=z, probs=updated)
    arms = dict(zip(score.pilot.KEYS, (control, candidate), strict=True))

    # Only the WALK checkpoint's path arrays are present. Compare +60 only for the other frozen models.
    def panel(sl, target):
        v = score.panel(
            dict(record, raw=record["step1109"]),
            sign,
            arms,
            record["pcontrast"],
            history["prior"]["gap"],
            sl,
            deep=False,
        )
        left, right = v["control_sequence"], v["sequence"]
        need(
            left == target["walk"]
            and left["first"] == right["first"]
            and left["ordered"] == right["ordered"]
            and all(
                v[k] == target[k]
                for k in (
                    "rows",
                    "issued",
                    "unknown",
                    "different",
                    "equal",
                    "local_n",
                    "local_right",
                )
            )
            and all(
                v[k][f] == target[k][f]
                for k in ("step1109", "pcontrast")
                for f in (
                    "correct",
                    "n",
                    "up_calls",
                    "auc",
                    "brier",
                    "log_loss",
                    "local_common_right",
                )
            ),
            "RECENTER_MATCH",
        )
        return dict(
            fixed=right,
            paired=v["paired"],
            changed=v["changed_calls"],
            cold=int((issued[sl] & (count[sl] == 0)).sum()),
        )

    months = w._issue_months(t, year)
    page = panel(slice(None), old)
    page["months"] = {k: panel(sl, old["months"][k]) for k, sl in months.items()}
    page["quarter"] = panel(
        slice(list(months.values())[-3].start, None), old["quarter"]
    )
    use = issued & (y > 0)
    ts, side, di, obs, fixed, last = (
        x[use] for x in (t, y, sign, raw, z, record["last"])
    )
    b = np.where(di < 0, history["negative"]["gap"], history["positive"]["gap"])
    cmp = {
        k: d.interval(ts, side, v, fixed)
        for k, v in (
            ("prior", np.full_like(obs, history["prior"]["gap"])),
            ("di", b),
            ("pcontrast", record["pcontrast"][use]),
            ("step1109", record["step1109"][use]),
        )
    }
    cmp["always_up"] = d.interval(ts, side, np.ones_like(obs), fixed)["accuracy"]
    match = np.abs(last) == 1
    cmp["local"] = d.interval(
        ts[match], side[match], last[match].astype(float), fixed[match]
    )["accuracy"]
    cmp["auc95"] = d.rank_interval(ts, fixed, side == 1, page["fixed"]["auc"])
    page["comparisons"] = cmp
    page["rank_delta"] = score.ranking(ts, side, di, obs, fixed)
    page["matched_week"] = walk.within_week(
        ts, side == 1, di, dict(walk=obs, fixed=fixed)
    )
    need(
        page["matched_week"]["walk"] == old["within"]["week_sign"]["walk"],
        "RECENTER_WEEK",
    )
    page["month_bias"] = {
        label: float(np.mean([abs(m[label]["up_bias"]) for m in pg["months"].values()]))
        for label, pg in (("fixed", page), ("walk", old))
    }
    return page


def verdict(pages, original):
    checks = {}
    for k, pg in pages.items():
        raw = original[k]["walk"]
        v = pg["fixed"]
        tests = walk.yr.verdict(v, pg["comparisons"])["checks"]
        rank = pg["matched_week"]["fixed"]["lo" if k == "2024" else "auc"]
        tests.update(
            same_week_sign=rank is not None and rank > 0.5,
            bias=abs(v["up_bias"]) < abs(raw["up_bias"]),
            month_bias=pg["month_bias"]["fixed"] < pg["month_bias"]["walk"],
            raw_balance=v["balanced"] > raw["balanced"],
            raw_auc=v["auc"] > raw["auc"],
            raw_brier=v["brier"] < raw["brier"],
            raw_log_loss=v["log_loss"] < raw["log_loss"],
            raw_correct=v["correct"] >= raw["correct"],
            both=v["both"]["correct"] >= raw["both"]["correct"],
        )
        if k == "2024":
            left, right = original[k]["quarter"]["walk"], pg["quarter"]["fixed"]
            tests.update(
                q4_correct=right["correct"] >= left["correct"],
                q4_brier=right["brier"] <= left["brier"],
                q4_log_loss=right["log_loss"] <= left["log_loss"],
            )
        checks[k] = tests
    return dict(checks=checks, all_pass=all(all(v.values()) for v in checks.values()))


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
        and out["decision"] == verdict(pages, original["pages"]),
        "RECENTER_CHECK",
    )
    return check_pages(pages, original)


def check_pages(pages, original):
    for k, pg in pages.items():
        old = original["pages"][k]
        v = pg["fixed"]
        months = pg["months"]
        need(
            len(months) == 12
            and months.keys() == old["months"].keys()
            and 2 <= pg["cold"] <= old["issued"]
            and sum(m["cold"] for m in months.values()) == pg["cold"]
            and sum(m["changed"] for m in months.values()) == pg["changed"]
            and all(v[b] == old["walk"][b] for b in ("n", "up", "first", "ordered"))
            and all(
                sum(m["fixed"][f] for m in months.values()) == v[f]
                for f in (
                    "n",
                    "up",
                    "up_calls",
                    "correct",
                    "issued_up",
                    "local_common_right",
                )
            )
            and all(
                abs(
                    sum(m["fixed"][f] * m["fixed"]["n"] for m in months.values())
                    / v["n"]
                    - v[f]
                )
                < 1e-12
                for f in ("mean_p_up", "brier", "log_loss")
            )
            and abs(pg["rank_delta"]["auc"]["delta"] - v["auc"] + old["walk"]["auc"])
            < 1e-12,
            "RECENTER_SUMS",
        )
        for label in ("walk", "prior", "di", "step1109", "pcontrast"):
            paired = pg["paired"] if label == "walk" else pg["comparisons"][label]
            need(
                all(
                    abs(paired[f]["delta"] - v[f] + old[label][f]) < 1e-12
                    for f in ("accuracy", "brier", "log_loss")
                ),
                "RECENTER_DELTA",
            )
    return True


def measure(p, guard):
    original = read(p["parent_result"])
    pages = {}
    for year, f in zip(YEARS, walk.FILES, strict=True):
        k = str(year)
        item = original["outputs"][f]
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
            and p["folds"][k]["last_target_ns"]
            < record["issue"][0]
            == axes["first_issue_ns"]
            and record["issue"][-1] == axes["last_issue_ns"]
            and len(record["issue"]) == axes["rows"],
            "RECENTER_INPUT",
        )
        pages[k] = evaluate(record, original["pages"][k], year)
        print("RECENTER", year, pages[k]["fixed"]["n"], flush=True)
    out = dict(
        pages=pages,
        decision=verdict(pages, original["pages"]),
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
