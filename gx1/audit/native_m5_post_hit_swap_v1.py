"""Change only the +60 UP-minus-DOWN weights at fixed 554 and 831 states."""

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_years_v1 as yr

a, w, h, need, read, ref = yr.a, yr.w, yr.h, yr.need, yr.read, yr.ref
score, base, ep = yr.score, yr.base, yr.ep
NAME = "M5_FIRST_PASSAGE_POST_HIT_SWAP_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
RUNTIME = base.runner.side(NAME, "RUNTIME")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT_NAME = yr.NAME
PARENT = dict(
    path=str(yr.ROOT / "TERMINAL.json"),
    sha256="12be34c828fe6c4d9299f567e0e1911ec8ff0552500a86c0a1229c0ce0c5b644",
)
YEARS = (2022, 2023)
FILES = tuple(map(ep.checkpoint, YEARS))
CALLS = len(YEARS) * ((score.COUNTS[2024] + a.B - 1) // a.B)


def protocol():
    return dict(
        primary=831,
        replication=554,
        threshold=0.5,
        selection=False,
        question="Do the new weights improve ordering, or mostly push predictions across zero? Compare W831 minus W554 on each fixed state, own bias and own prior. No bias exchange or recentering.",
        support="Same issues from TRAIN 2024. Check native predictions against YEARS overall and each month. Report all issued and all decidable separately. Never filter on a later crossing.",
        score="Report decision flips by true sign, monthly rates, ranking inside each DI sign and paired proper losses. Partition Brier change into squared mean bias, probability variance and covariance.",
        falsifier="Reverting only the +60 contrast at 831 must reduce absolute aggregate and monthly call bias and both losses, improve balanced accuracy, AUC and both sign AUCs, preserve first, ordered and both-hit direction and pass the original ten level and discrimination checks. Otherwise reject. The second representation checks sensitivity only.",
        uncertainty=yr.protocol()["uncertainty"],
        scope="No selection or scaling. 2024 contributed to original normalization and priors. Both 1109 and PCONTRAST are fitted references.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    p = read(ref(h.POLICY))
    goal = p["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    lane = p[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_years"]
    t = read(PARENT)
    prev = read(t["plan"], yr.PLAN)
    out = read(t["result"])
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
        "SWAP_SOURCE",
    )
    need(
        lane["terminal"] == ev["terminal"] == PARENT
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
            )
        )
        and t["plan"] == out["plan"] == ev["plan"] == lane["plan"]
        and t["result"] == ev["result"] == lane["result"]
        and t["result"]["sha256"]
        == "ccc6facc44aa439f34bbcd22f760fa15ca4cb4be9d71fa779953010c89a6d039"
        and ev["final_archive"] == lane["final_archive"]
        and yr.check_result(out, prev)
        and not out["decision"]["all_pass"]
        and not out["decision"]["checks"]["always_up"]
        and t["plan"]["sha256"]
        == "b5bf2e1c1516910d8497535e441b0eed4f0047497dcd865b4c467723f5a9184f"
        and lane["final_archive"]["sha256"]
        == "e1e1ee8d3930ab827ccab6861a686f4b5868f6b3fa8fbeb6a1e92bdf6bf8185d",
        "SWAP_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )
    inputs = {
        k: v for k, v in prev["inputs"].items() if k not in yr.FILES or k in FILES
    }
    proof = [
        ref(RUNTIME),
        prev["parent_result"],
        *(v for v in prev["evidence"] if v != prev["runtime"]),
    ]
    need(
        len(inputs) == 15
        and set(inputs) & set(yr.FILES) == set(FILES)
        and all(h.typed(v).is_file() for v in inputs.values())
        and len({v["path"] for v in proof}) == len(proof)
        and all(ref(h.typed(v)) == v for v in proof)
        and prev["years"] == [2024]
        and prev["maximum_invocations"] == 1
        and prev["trajectory"]["visits"] == ep.visits(prev["basis"])
        and prev["axes"]["2023"]["last_target_maturity_ns"]
        < prev["axes"]["2024"]["first_issue_ns"]
        and prev["optimizer_updates"] == 0
        and not prev["output_names"]
        and not any(
            prev[k]
            for k in (
                "TEST_authorized",
                "training_authorized",
                "dev_scored",
                "selection",
            )
        ),
        "SWAP_SCOPE",
    )
    return dict(
        prev,
        name=NAME,
        output_root=str(ROOT),
        source_commit=head,
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        inputs=inputs,
        evidence=proof,
        maximum_native_forwards=CALLS,
        parent_terminal=PARENT,
        parent_plan=t["plan"],
        parent_result=t["result"],
        parent_final=lane["final_archive"],
    )


def transfer(values, own, other, prior):
    """Keep the observed logit, intercept and every other forecast unchanged."""
    x = values["hidden"].astype(np.float64)
    delta = x @ (other["weight"] - own["weight"])
    gap = values["raw"] + delta
    direct = x @ other["weight"] + prior + own["bias"]
    err = float(np.max(np.abs(gap - direct)))
    need(
        gap.shape == direct.shape == (len(x),)
        and err < 1e-5
        and np.isfinite(gap).all(),
        "SWAP_IDENTITY",
    )
    # Only the scoring inputs. Do not propagate stale probabilities or components.
    return dict(raw=gap, **{k: values[k] for k in ("turn", "constant", "first")}), err


def changes(old, new, issued, side):
    use = issued & (side > 0)
    y = side[use] == 1
    x, z = old[use], new[use]

    def terms(logit):
        p = np.exp(-np.logaddexp(0.0, -logit))
        return np.array(
            [
                (p.mean() - y.mean()) ** 2,
                p.var(),
                -2 * ((p - p.mean()) * (y - y.mean())).mean(),
            ]
        )

    terms_delta = terms(z) - terms(x)
    flip = {}
    for k, take in (("to_up", (x < 0) & (z > 0)), ("to_down", (x > 0) & (z < 0))):
        flip[k] = dict(up=int((take & y).sum()), down=int((take & ~y).sum()))
    flip["with_tie"] = int(((np.sign(x) != np.sign(z)) & ((x == 0) | (z == 0))).sum())
    diff = new[issued] - old[issued]
    return dict(
        delta_mean=float(diff.mean()),
        delta_sd=float(diff.std()),
        raised=int((diff > 0).sum()),
        issued=len(diff),
        delta_auc=w.side_metrics.exact_auc(z - x, y),
        flips=flip,
        brier_parts=dict(
            zip(
                ("squared_bias", "variance", "negative_twice_covariance"),
                terms_delta.tolist(),
                strict=True,
            )
        ),
    )


def compare(window, arms):
    origin, pred, prior, di = window.origin, window.pred, window.prior, window.di
    left, right = arms
    entries = dict(zip(score.pilot.KEYS, arms, strict=True))

    def panel(sl, deep=False):
        pg = score.panel(origin, di, entries, pred, prior, sl, deep=deep)
        values = dict(w554=pg["control_sequence"], w831=pg["sequence"])
        if not deep:
            return values
        return dict(
            values,
            changed_calls=pg["changed_calls"],
            paired=pg["paired"],
            per_sign=pg["per_sign"],
            rank_delta=pg["rank_delta"],
            shifts=changes(left["raw"], right["raw"], origin["issued"], origin["side"]),
            references=yr.references(origin, di, left, prior),
        )

    months = w._issue_months(origin["issue"], 2024)
    return dict(
        panel(slice(None), True), months={k: panel(sl) for k, sl in months.items()}
    )


def verdict(v):
    # Test restoring W554 on the later state. All reported effects are W831 - W554.
    x, z = v["w554"], v["w831"]

    def monthly(arm):
        return float(np.mean([abs(m[arm]["up_bias"]) for m in v["months"].values()]))

    checks = yr.verdict(x, v["references"])["checks"]
    checks.update(
        bias=abs(x["up_bias"]) < abs(z["up_bias"]),
        monthly=monthly("w554") < monthly("w831"),
        lower_brier=x["brier"] < z["brier"],
        lower_log_loss=x["log_loss"] < z["log_loss"],
        better_balanced=x["balanced"] > z["balanced"],
        better_auc=x["auc"] > z["auc"],
        better_negative=x["negative"]["auc"] > z["negative"]["auc"],
        better_positive=x["positive"]["auc"] > z["positive"]["auc"],
        preserved=x["first"] == z["first"] and x["ordered"] == z["ordered"],
        both=x["both"]["correct"] >= z["both"]["correct"],
    )
    return dict(
        checks=checks,
        all_pass=all(checks.values()),
        monthly_mae={k: monthly(k) for k in ("w554", "w831")},
    )


def reconcile(v, prior, native):
    x, z = v["w554"], v["w831"]
    diff = v["shifts"]
    flips = diff["flips"]
    need(
        v[native] == prior["summary"]
        and len(v["months"]) == 12
        and {k: m[native] for k, m in v["months"].items()} == prior["months"]
        and x["first"] == z["first"]
        and x["ordered"] == z["ordered"]
        and diff["issued"] == 70343
        and x["n"] == z["n"] == 67788
        and x["up"] == z["up"] == 35412
        and v["changed_calls"]
        == sum(sum(flips[k].values()) for k in ("to_up", "to_down")) + flips["with_tie"]
        and abs(sum(diff["brier_parts"].values()) - z["brier"] + x["brier"]) < 1e-12
        and all(
            abs(z[k] - x[k] - v["paired"][k]["delta"]) < 1e-12
            for k in ("accuracy", "brier", "log_loss")
        )
        and abs(z["auc"] - x["auc"] - v["rank_delta"]["auc"]["delta"]) < 1e-12,
        "SWAP_MATCH",
    )
    for key in ("w554", "w831"):
        months = [m[key] for m in v["months"].values()]
        need(
            all(
                sum(m[f] for m in months) == v[key][f]
                for f in ("n", "correct", "up", "up_calls", "issued_up")
            )
            and all(
                abs(sum(m["n"] * m[f] for m in months) / v[key]["n"] - v[key][f])
                < 1e-12
                for f in ("brier", "log_loss", "mean_p_up")
            )
            and all(
                m["first"] == prior["months"][k]["first"]
                and m["ordered"] == prior["months"][k]["ordered"]
                for k, m in zip(v["months"], months, strict=True)
            ),
            "SWAP_MONTH",
        )


def check_result(out, p):
    parent = read(p["parent_result"])
    pages = out["pages"]
    need(
        p["protocol"] == protocol()
        and p["maximum_invocations"] == 1
        and out["model_weights_unchanged"]
        and out["native_forwards"] == p["maximum_native_forwards"] == CALLS
        and out["optimizer_updates"] == out["gradient_calls"] == 0
        and not out["outputs"]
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
        and out["checkpoints"] == {str(y): parent["checkpoints"][str(y)] for y in YEARS}
        and out["checkpoint_sha256"] == parent["checkpoints"]["2023"]
        and out["clocks"] == parent["clocks"]
        and set(pages) == {"554", "831"}
        and out["decision"] == verdict(pages["831"])
        and abs(
            0.5 * sum(v["shifts"]["delta_mean"] for v in pages.values())
            - parent["shifts"]["2023"]["weights"]
        )
        < 1e-10,
        "SWAP_RESULT",
    )
    for year in YEARS:
        key = str(ep.TAILS[year][0])
        need(pages[key]["max_error"] < 1e-5, "SWAP_LOGITS")
        reconcile(pages[key], parent["pages"][str(year)], "w" + key)
    return True


@torch.no_grad()
def measure(p, guard):
    saved = read(p["train"])
    window = yr.window_2024(p, guard)
    prior, clocks = window.prior, window.clocks
    states = {}
    total = 0
    for year in YEARS:
        states[year] = yr.frozen_year(p, guard, saved, window, year)
        total += states[year][2]
        print("SWAP_FROZEN", ep.TAILS[year][0], total, flush=True)
    pages = {}
    for year, other in (YEARS, YEARS[::-1]):
        values, head, _ = states[year]
        alt, err = transfer(values, head, states[other][1], prior)
        arms = (values, alt) if year == YEARS[0] else (alt, values)
        pages[str(ep.TAILS[year][0])] = dict(compare(window, arms), max_error=err)
    checkpoints = {str(k): saved["year_checkpoints"][str(k)] for k in YEARS}
    out = dict(
        pages=pages,
        clocks=clocks,
        decision=verdict(pages["831"]),
        outputs={},
        checkpoints=checkpoints,
        checkpoint_sha256=checkpoints["2023"],
        model_weights_unchanged=True,
        native_forwards=total,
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
