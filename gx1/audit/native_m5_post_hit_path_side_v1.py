"""Isolate how predicted order after first touch affects +60 side at issue."""

import hashlib

import numpy as np

from gx1.audit import native_m5_post_hit_recenter_v1 as prev_job
from gx1.models import native_m5_ordered_passage_v1 as ordered
from gx1.models import native_m5_close_level_v1 as level

walk = prev_job.walk
a, w, h, read, ref, need = walk.a, walk.w, walk.h, walk.read, walk.ref, walk.need
score, base, d = walk.score, walk.base, walk.d
NAME = "M5_FIRST_PASSAGE_POST_HIT_PATH_SIDE_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
RUNTIME = base.runner.side(NAME, "RUNTIME")
PARENT_NAME = prev_job.NAME
PARENT = dict(
    path=str(prev_job.ROOT / "TERMINAL.json"),
    sha256="0641721282a76a2a9c6e87dd667875f6f7acdfbcbebab05b43d2192f00990fba",
)
YEARS = walk.YEARS


PREFIX = "CLOSE_LEVEL_2021.npz"
STATES = (0, 1, 2, 3, 5, 6)


def protocol():
    return dict(
        question="Does predicted second passage improve the +5 to +60 close direction beyond predicted first passage alone?",
        primary=2024,
        years=list(YEARS),
        steps=walk.protocol()["steps"],
        anchor=5,
        horizon=60,
        states=list(ordered.STATES),
        observed=list(STATES),
        method="Integrate earlier TRAIN years' empirical P(equal,up,down | path) over issue-time path probabilities. Merge by first outcome for control or retain both ordered directions for candidate. Compare conditional up/down odds and leave close equality mass intact.",
        support="Rates from identical prior scheduled rows with known endpoint and identifiable path. No invented order for a simultaneous bar or censoring. Score all scheduled unequal endpoints regardless of future path. Cold year 2021 supplies counts only.",
        decision="Each year requires lower Brier and log loss, more correct, improved balanced accuracy and AUC versus first alone and WALK. No fewer correct on ordered double hits. Retain WALK benchmark and same-week same-sign gates. Require positive lower 95% bound on AUC gain over first in 2024 and no worse Q4 2024 accuracy and losses. No scaling.",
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
    ev = goal["evidence"]["post_hit_recenter"]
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
        "PATH_SIDE_SOURCE",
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
        == "457a19c64a15df08cb8866daaf28058a309958ac085ad58536454e121446433f"
        and t["result"]["sha256"]
        == "b7b941614f168d920396c1c71af06c0b0f48658f73c9da4670b7e5390403e5aa"
        and lane["final_archive"]["sha256"]
        == "775afa43419cb49d7d73f6038ad715baf0fe300d5598c551b29cb2e594ad8ab7"
        and prev_job.check_result(out, prev),
        "PATH_SIDE_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )
    src = read(prev["parent_plan"])
    archive = read(prev["parent_result"])
    level_ref = next(
        it
        for it in src["evidence"]
        if it["sha256"]
        == "fa4a5ba109c394093ee8f4b7091524d95247efeb7abfd4fbed710970c9b3a002"
    )
    extra = read(level_ref)["outputs"][PREFIX]["arrays"]
    inputs = dict(prev["inputs"], **{PREFIX: extra})
    need(
        src["name"] == walk.NAME
        and walk.check_result(archive, src)
        and prev["inputs"] == {f: archive["outputs"][f]["arrays"] for f in walk.FILES}
        and src["inputs"][PREFIX] == extra
        and h.typed(extra).name == PREFIX
        and all(h.typed(item).is_file() for item in inputs.values())
        and src["folds"]
        == prev["folds"]
        == walk.boundaries(src["trajectory"]["visits"], src["axes"])
        and prev["axes"] == src["axes"]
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
        )
        and ordered.STATES
        == ("remaining", "up_only", "down_only", "same_M5", "up_down", "down_up"),
        "PATH_SIDE_AXES",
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
        evidence=[
            ref(RUNTIME),
            prev["parent_plan"],
            prev["parent_result"],
            level_ref,
            src["baseline"],
        ],
        inputs=inputs,
        source_walk=prev["parent_result"],
        prefix=level_ref,
        baseline=src["baseline"],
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


def counts(state, side, issued):
    need(
        state.shape == side.shape == issued.shape
        and issued.dtype == bool
        and np.isin(state, np.arange(9)).all()
        and np.isin(side, (-1, 0, 1, 2)).all()
        and not ((side >= 0) & ~issued).any(),
        "PATH_SIDE_LABELS",
    )
    good = issued & (side >= 0)
    return np.array(
        [np.bincount(side[good & (state == i)], minlength=3) for i in STATES]
    )


def rates(table):
    # Both arms learn the same conditional price distribution on identical mature prefixes.
    need(
        table.shape == (6, 3)
        and np.issubdtype(table.dtype, np.integer)
        and (table >= 0).all()
        and (table[:, 1:] > 0).all(),
        "PATH_SIDE_SUPPORT",
    )
    pooled = table[:4].copy()
    pooled[1:3] += table[4:]
    return pooled / pooled.sum(1, keepdims=True), table / table.sum(1, keepdims=True)


def predict(first, turn, probs, prior):
    """Only probabilities available on the decision clock enter the forecast."""
    need(
        first.shape == (len(turn), 4)
        and turn.shape == (len(first), 2)
        and (turn >= 0).all()
        and (first >= 0).all()
        and np.allclose(first.sum(1), 1, atol=1e-12, rtol=0)
        and (turn <= first[:, 1:3] + 1e-12).all(),
        "PATH_SIDE_ORDER",
    )
    path = np.column_stack((first, turn))
    path[:, 1:3] -= turn
    need(
        (path >= -1e-12).all() and np.allclose(path.sum(1), 1, atol=1e-12, rtol=0),
        "PATH_SIDE_MASS",
    )
    result = {}
    for key, weights, dist in zip(
        ("single", "double"), (first, path), prior, strict=True
    ):
        joint = weights @ dist
        need(
            np.allclose(joint.sum(1), 1, atol=1e-12, rtol=0)
            and (joint[:, 1:] > 0).all(),
            "PATH_SIDE_JOINT",
        )
        gap = np.log(joint[:, 1]) - np.log(joint[:, 2])
        prob = level.replace_side(probs, gap)
        need(
            np.array_equal(prob[:, 0], probs[:, 0])
            and np.allclose(
                np.log(prob[:, 1]) - np.log(prob[:, 2]), gap, atol=1e-12, rtol=0
            ),
            "PATH_SIDE_EQUAL",
        )
        result[key] = gap
    return result


def evaluate(record, old, year, values):
    t, issued, y = (record[k] for k in ("issue", "issued", "side"))
    sign = np.sign(record["ctx"][:, 0, 0])
    history = old["history"]
    arms = dict(
        zip(
            score.pilot.KEYS,
            (dict(record, raw=values[k]) for k in ("single", "double")),
            strict=True,
        )
    )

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
        one, two = v["control_sequence"], v["sequence"]
        need(
            all(
                one[k] == two[k] == target["walk"][k]
                for k in ("first", "ordered", "n", "up")
            )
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
            "PATH_SIDE_MATCH",
        )
        return dict(
            single=one, double=two, paired=v["paired"], changed=v["changed_calls"]
        )

    months = w._issue_months(t, year)
    page = panel(slice(None), old)
    page["months"] = {k: panel(sl, old["months"][k]) for k, sl in months.items()}
    page["quarter"] = panel(
        slice(list(months.values())[-3].start, None), old["quarter"]
    )
    use = issued & (y > 0)
    ts, side, di, obs, one, two, last = (
        x[use]
        for x in (
            t,
            y,
            sign,
            record["walk"],
            values["single"],
            values["double"],
            record["last"],
        )
    )
    b = np.where(di < 0, history["negative"]["gap"], history["positive"]["gap"])
    cmp = {
        k: d.interval(ts, side, v, two)
        for k, v in (
            ("prior", np.full_like(obs, history["prior"]["gap"])),
            ("di", b),
            ("walk", obs),
            ("pcontrast", record["pcontrast"][use]),
            ("step1109", record["step1109"][use]),
        )
    }
    cmp["always_up"] = d.interval(ts, side, np.ones_like(obs), two)["accuracy"]
    match = np.abs(last) == 1
    cmp["local"] = d.interval(
        ts[match], side[match], last[match].astype(float), two[match]
    )["accuracy"]
    cmp["auc95"] = d.rank_interval(ts, two, side == 1, page["double"]["auc"])
    page["comparisons"] = cmp
    page["rank_delta"] = score.ranking(ts, side, di, one, two)
    page["matched_week"] = walk.within_week(
        ts, side == 1, di, dict(walk=obs, single=one, double=two)
    )
    need(
        page["matched_week"]["walk"] == old["within"]["week_sign"]["walk"],
        "PATH_SIDE_WEEK",
    )
    return page


def verdict(pages, original):
    checks = {}
    for k, page in pages.items():
        v = page["double"]
        tests = walk.yr.verdict(v, page["comparisons"])["checks"]
        rank = page["matched_week"]["double"]["lo" if k == "2024" else "auc"]
        tests["same_week_sign"] = rank is not None and rank > 0.5
        for name, benchmark in (("single", page), ("walk", original[k])):
            left = benchmark[name]
            for field in ("auc", "balanced", "correct"):
                tests[name + "_" + field] = v[field] > left[field]
            for field in ("brier", "log_loss"):
                tests[name + "_" + field] = v[field] < left[field]
            tests[name + "_both"] = v["both"]["correct"] >= left["both"]["correct"]
            if k == "2024":
                q, b = page["quarter"]["double"], benchmark["quarter"][name]
                tests[name + "_q4"] = (
                    q["correct"] >= b["correct"]
                    and q["brier"] <= b["brier"]
                    and q["log_loss"] <= b["log_loss"]
                )
        if k == "2024":
            tests["positive_bound"] = page["rank_delta"]["auc"]["lo"] > 0
        checks[k] = tests
    return dict(checks=checks, all_pass=all(all(v.values()) for v in checks.values()))


def check_result(out, p):
    pages = out["pages"]
    original = read(p["source_walk"])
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
        "PATH_SIDE_CHECK",
    )
    for k, pg in pages.items():
        old = original["pages"][k]
        monthly = pg["months"]
        cells = np.sum([out["counts"][str(y)] for y in a.TRAIN if y < int(k)], axis=0)
        need(
            pg["history"] == cells.tolist()
            and pg["history"]
            and len(monthly) == 12
            and monthly.keys() == old["months"].keys()
            and sum(m["changed"] for m in monthly.values()) == pg["changed"]
            and abs(
                pg["rank_delta"]["auc"]["delta"]
                - pg["double"]["auc"]
                + pg["single"]["auc"]
            )
            < 1e-12,
            "PATH_SIDE_HISTORY",
        )
        for label in ("single", "double"):
            z = pg[label]
            need(
                all(z[b] == old["walk"][b] for b in ("n", "up", "first", "ordered"))
                and all(
                    sum(m[label][f] for m in monthly.values()) == z[f]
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
                        sum(m[label][f] * m[label]["n"] for m in monthly.values())
                        / z["n"]
                        - z[f]
                    )
                    < 1e-12
                    for f in ("mean_p_up", "brier", "log_loss")
                ),
                "PATH_SIDE_SUMS",
            )
        for label in ("single", "walk", "prior", "di", "step1109", "pcontrast"):
            paired = pg["paired"] if label == "single" else pg["comparisons"][label]
            left = pg["single"] if label == "single" else old[label]
            need(
                all(
                    abs(paired[f]["delta"] - pg["double"][f] + left[f]) < 1e-12
                    for f in ("accuracy", "brier", "log_loss")
                ),
                "PATH_SIDE_DELTA",
            )
    return True


def measure(p, guard):
    original = read(p["source_walk"])
    source = read(p["baseline"])["years"]
    pages, annual = {}, {}
    total = np.zeros((6, 3), np.int64)
    for year, f in zip(a.TRAIN, (PREFIX, *walk.FILES), strict=True):
        k = str(year)
        if year in YEARS:
            need(
                p["inputs"][f]["path"] not in guard["physical_payload_opens"]
                and p["folds"][k]["last_target_ns"] < p["axes"][k]["first_issue_ns"],
                "PATH_SIDE_PREFIX",
            )
            prior = rates(total)
        item = (read(p["prefix"]) if year == 2021 else original)["outputs"][f]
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
            "PATH_SIDE_INPUT",
        )
        if year in YEARS:
            values = predict(record["first"], record["turn"], record["probs"], prior)
            page = evaluate(record, original["pages"][k], year, values)
            page["history"] = total.tolist()
            pages[k] = page
            print("PATH_SIDE", year, page["double"]["n"], flush=True)
        table = counts(record["state"], record["side"], record["issued"])
        refpage = source[k]
        need(
            np.bincount(record["state"], minlength=9).tolist() == refpage["states"]
            and np.bincount(record["side"] + 1, minlength=4).tolist()
            == refpage["close"]["counts"]
            and all(
                table[i].tolist() == refpage["after"][label]["counts"][1:]
                for i, label in ((3, "same_bar"), (4, "up_down"), (5, "down_up"))
            )
            and table[1:3].sum(0).tolist()
            == refpage["after"]["one_side"]["counts"][1:],
            "PATH_SIDE_LABEL_MATCH",
        )
        annual[k] = table.tolist()
        total += table
        del record
    out = dict(
        pages=pages,
        counts=annual,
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
