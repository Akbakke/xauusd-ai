"""One frozen change to side calls. The probability, ranking and network stay fixed."""

import numpy as np

from gx1.audit import native_m5_post_hit_strength_v1 as s

a, w, h, need, read, ref = s.a, s.w, s.h, s.need, s.read, s.ref
base, level, pc, c = s.base, s.level, s.pc, s.c
NAME = "M5_FIRST_PASSAGE_POST_HIT_BIAS_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
RUNTIME = base.runner.side(NAME, "RUNTIME")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT_NAME = s.NAME
PARENT = dict(
    path=str(s.ROOT / "TERMINAL.json"),
    sha256="9e526aed94e8de8f363ee1b3e3d3a2d7378632c009f53e4f226ccb88a9b63cc3",
)
DECISIONS = (
    "up_calls",
    "ties",
    "correct",
    "accuracy",
    "up_bias",
    "recall_up",
    "recall_down",
    "balanced",
)


def protocol():
    return dict(
        task="Direction +5 to +60. Replace only the zero log odds call boundary with the fixed conditional TRAIN prior. No data dependent threshold search. Exact ties have no direction and get no credit.",
        invariants="Keep probabilities, AUC, Brier, log loss, forecasts of first hit and ordered opposite unchanged. Replay every annual and monthly report. No fitting, selection or TEST.",
        attribution="On issued forecasts only, remove prior, weighted direct global or weighted remainder one at a time. Recount sides and support at each frozen absolute strength boundary. Effects overlap. No outcome based inclusion or trading rule.",
        support="All scheduled issues for asymmetry, known unequal pairs for accuracy. Both ordered hits only as retrospective outcome check. Report months, 2025, H1 2026, Q2 and June.",
        uncertainty=c.protocol()["uncertainty"],
        gate="Against unchanged PCONTRAST require lower absolute pooled AND mean absolute monthly call bias in each of 2025, H1 2026 and Q2. No fewer correct, no lower balanced accuracy and no fewer correct on known ordered double hits in any of the three. Otherwise reject this rule. No scale.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    base.recent.require_dev(goal)
    lane = policy[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_strength"]
    term = read(PARENT)
    prev = read(term["plan"], s.PLAN)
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
        "BIAS_SOURCE",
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
        == "9df47e12e1921e1e1a6429767fc558a51bed07ae70919b025cc67e5ecc911c5c"
        and lane["final_archive"] == ev["final_archive"]
        and ev["lock"] == out["lock"]
        and out["lock"]["sha256"]
        == "2c24ebdcaa920c47cbb9e750a3641d295186644e155c367d8e12983fbbf5f158"
        and out["checkpoint_sha256"] == ev["checkpoint_sha256"]
        and s.check_result(out, prev),
        "BIAS_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], term["plan"], "FINAL", name=PARENT_NAME
    )
    inputs = prev["inputs"]
    fit = read(prev["parent_result"])
    need(
        prev["parent_result"] == goal["evidence"]["post_hit_pcontrast"]["result"]
        and fit["trajectory"]["recipe"] == pc.recipe()
        and fit["trajectory"]["checkpoint"] == base.FINAL
        and fit["checkpoint_sha256"] == out["checkpoint_sha256"]
        and inputs
        == dict(fit["trajectory"]["inputs"], **{pc.CK: fit["outputs"][pc.CK]["arrays"]})
        and set(inputs) == {pc.CK, *c.src.FILES}
        and all(
            h.typed(
                v, (h.EVIDENCE / s.PARENT_NAME if k == pc.CK else c.src.ROOT) / k
            ).is_file()
            for k, v in inputs.items()
        ),
        "BIAS_INPUTS",
    )
    proof = [ref(RUNTIME), prev["parent_result"], out["lock"], *prev["evidence"]]
    need(
        len({v["path"] for v in proof}) == len(proof)
        and all(ref(h.typed(v)) == v for v in proof),
        "BIAS_PROOF",
    )
    return dict(
        name=NAME,
        source_commit=head,
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=term["plan"],
        parent_result=term["result"],
        parent_final=lane["final_archive"],
        source=prev["source"],
        baseline=prev["baseline"],
        start_dev=prev["start_dev"],
        fit=prev["parent_result"],
        lock=out["lock"],
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        execution=prev["execution"],
        evidence=proof,
        protocol=protocol(),
        first_comparison=first,
        maximum_invocations=1,
        maximum_native_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        TEST_authorized=False,
        dev_scored=True,
        years=list(base.YEARS),
    )


def decision(issue, side, pred, prior):
    """The intervention changes hard calls only. Proper scores use original logits."""
    known = side > 0
    truth = side[known] == 1
    gap = pred[known]
    vote = gap - prior
    before = base.binary(gap, truth)
    if not len(gap):
        return dict(
            before=before,
            after=before,
            accuracy_interval=None,
            changed=0,
            gained=0,
            lost=0,
        )
    changed = base.binary(vote, truth)
    after = dict(before, **{k: changed[k] for k in DECISIONS})
    win = np.where(truth, gap > 0, gap < 0)
    new = np.where(truth, vote > 0, vote < 0)
    gained = int((new & ~win).sum())
    lost = int((win & ~new).sum())
    need(
        after["correct"] - before["correct"] == gained - lost
        and np.array_equal(vote > 0, gap > prior)
        and np.array_equal(vote < 0, gap < prior),
        "BIAS_VOTES",
    )
    weeks = np.unique((issue[known] + 3 * 24 * 60 * level.MINUTE) // level.WEEK)
    interval = None
    if len(weeks) > 1:
        paired = c.jackknife(issue, side, pred, pred - prior)
        interval = dict(weeks=paired["weeks"], **paired["accuracy"])
        need(
            abs(interval["delta"] - (gained - lost) / len(gap)) < 1e-12, "BIAS_INTERVAL"
        )
    return dict(
        before=before,
        after=after,
        accuracy_interval=interval,
        changed=int((np.sign(gap) != np.sign(vote)).sum()),
        gained=gained,
        lost=lost,
    )


def attribution(pred, parts, prior, cuts):
    """One-at-a-time removals in log odds. Do not evaluate newly selected subsets."""
    need(
        parts.shape == (len(pred), 2)
        and np.isfinite(parts).all()
        and np.allclose(pred, prior + parts.sum(axis=1), atol=1e-12, rtol=0),
        "BIAS_SUM",
    )
    variables = dict(
        full=pred,
        without_prior=pred - prior,
        without_global=prior + parts[:, 1],
        without_remainder=prior + parts[:, 0],
    )

    def counts(gap):
        mag = s.confidence(gap)

        def at(cut):
            selected = mag >= cut
            return dict(
                up=int((selected & (gap > 0)).sum()),
                down=int((selected & (gap < 0)).sum()),
                ties=int((selected & (gap == 0)).sum()),
            )

        return dict(all=at(0.0), **{k: at(x["cut"]) for k, x in cuts.items()})

    return {k: counts(v) for k, v in variables.items()}


def periods(year, data, prior, cuts, old, previous):
    months = w._issue_months(data["issue"], year)

    def panel(sl, refpage, pcpage):
        use = np.zeros(len(data["issue"]), bool)
        use[sl] = True
        use &= data["issued"]
        t, y, gap, raw, parts, state = (
            data[k][use] for k in ("issue", "side", "pred", "raw", "weighted", "state")
        )
        votes = decision(t, y, gap, prior)
        both = np.isin(state, [5, 6])
        turn = decision(t[both], y[both], gap[both], prior)
        refall = refpage["all"]
        need(
            votes["before"] == refall["candidate"]
            and all(pcpage["fixed"][k] == v for k, v in votes["before"].items())
            and base.binary(raw[y > 0], y[y > 0] == 1) == refall["raw"]
            and len(y) == refall["selected"]
            and int((y == 0).sum()) == refall["equal"]
            and int((y < 0).sum()) == refall["missing"],
            "BIAS_PARITY",
        )
        effects = attribution(gap, parts, prior, cuts)
        need(
            all(
                z
                == {
                    name: refpage[k]["issued_" + name]
                    for name in ("up", "down", "ties")
                }
                for k, z in effects["full"].items()
            ),
            "BIAS_REPLAY",
        )
        return dict(
            **votes,
            raw=refall["raw"],
            prior=refall["prior"],
            issued=len(y),
            effects=effects,
            ordered=turn,
        )

    result = panel(slice(None), old, previous)
    need(
        all(
            previous["both"]["fixed"][k] == v
            for k, v in result["ordered"]["before"].items()
        ),
        "BIAS_TURN",
    )
    result["months"] = {
        k: panel(sl, old["months"][k], previous["months"][k])
        for k, sl in months.items()
    }
    if "quarter" in old:
        result["quarter"] = panel(
            slice(list(months.values())[-3].start, None),
            old["quarter"],
            previous["quarter"],
        )
    return result


def gates(years):
    result = {}
    for k in ("2025", "2026", "Q2"):
        year = years["2026" if k == "Q2" else k]
        page = year["quarter"] if k == "Q2" else year
        months = [year["months"][m] for m in sorted(year["months"])][
            -3 if k == "Q2" else 0 :
        ]
        need(
            len(months) == {"2025": 12, "2026": 6, "Q2": 3}[k]
            and sum(m["before"]["n"] for m in months) == page["before"]["n"],
            "BIAS_MONTHS",
        )
        av = {
            name: float(np.mean([abs(m[name]["up_bias"]) for m in months]))
            for name in ("before", "after")
        }
        x, z = page["before"], page["after"]
        turns = page["ordered"]
        tests = dict(
            pooled=abs(z["up_bias"]) < abs(x["up_bias"]),
            monthly=av["after"] < av["before"],
            correct=z["correct"] >= x["correct"],
            balanced=z["balanced"] >= x["balanced"],
            ordered=turns["after"]["correct"] >= turns["before"]["correct"],
        )
        result[k] = dict(monthly_absolute=av, tests=tests, passed=all(tests.values()))
    return result


def check_result(out, p):
    need(
        p["protocol"] == protocol()
        and p["maximum_invocations"] == 1
        and not out["outputs"]
        and out["lock"] == p["lock"]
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
        "BIAS_FROZEN",
    )
    old = read(p["parent_result"])
    years = out["years"]
    need(
        set(years) == set(old["years"])
        and out["checkpoint_sha256"] == old["checkpoint_sha256"]
        and out["prior_log_odds"] == read(p["source"])["prior"],
        "BIAS_STATE",
    )
    for k, year in years.items():
        original = old["years"][k]
        months = year["months"]
        need(
            set(months) == set(original["months"])
            and ("quarter" in year) == ("quarter" in original),
            "BIAS_CALENDAR",
        )
        pages = [
            (year, original),
            *((v, original["months"][m]) for m, v in months.items()),
        ]
        if "quarter" in year:
            pages.append((year["quarter"], original["quarter"]))
        for page, src in pages:
            need(
                page["before"] == src["all"]["candidate"]
                and page["raw"] == src["all"]["raw"]
                and page["prior"] == src["all"]["prior"],
                "BIAS_PARENT_PARITY",
            )
            for pair in (page, page["ordered"]):
                oldscore, newscore = pair["before"], pair["after"]
                need(
                    all(
                        newscore[q] == v
                        for q, v in oldscore.items()
                        if q not in DECISIONS
                    )
                    and newscore.get("correct", 0) - oldscore.get("correct", 0)
                    == pair["gained"] - pair["lost"]
                    and 0
                    <= pair["gained"] + pair["lost"]
                    <= pair["changed"]
                    <= oldscore["n"],
                    "BIAS_INVARIANTS",
                )
        need(
            all(
                sum(z["after"][field] for z in months.values()) == year["after"][field]
                for field in ("correct", "n", "up_calls", "ties")
            ),
            "BIAS_COUNTS",
        )
    need(
        out["gates"] == gates(years)
        and out["passed"] == all(v["passed"] for v in out["gates"].values()),
        "BIAS_GATE",
    )
    return True


def measure(p, guard):
    old = read(p["parent_result"])
    fit = read(p["fit"])
    archives = read(p["source"])
    control = read(p["baseline"])["years"]
    lock = read(p["lock"], s.LIMITS_FILE)
    item = fit["outputs"][pc.CK]
    state = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    signature = w.digest(state)
    prior = archives["prior"]
    need(
        signature == old["checkpoint_sha256"] == lock["checkpoint"]
        and state["prior"].tolist() == [prior],
        "BIAS_CHECKPOINT",
    )
    beta = state["coefficients"]
    beta.setflags(write=False)
    years = {}
    tail = None
    train = []
    for year, name in zip(base.YEARS, c.src.FILES, strict=True):
        if year == a.DEV[0]:
            need(
                set(guard["physical_payload_opens"]) == s.train_paths(p)
                and not guard["denied_attempts"]
                and s.boundaries(np.concatenate(train)) == lock["cuts"],
                "BIAS_TRAIN",
            )
        k = str(year)
        data, pred, x, tail = s.replay_year(
            p, guard, year, name, archives, control, fit, beta, tail
        )
        if year in a.TRAIN:
            train.append(s.confidence(pred[data["issued"]]))
        data.update(pred=pred, weighted=x * beta)
        years[k] = periods(
            year, data, prior, lock["cuts"], old["years"][k], fit["years"][k]
        )
        del data
    need(w.digest(state) == signature, "BIAS_WEIGHTS")
    checks = gates(years)
    result = dict(
        years=years,
        prior_log_odds=prior,
        lock=p["lock"],
        checkpoint_sha256=signature,
        gates=checks,
        passed=all(v["passed"] for v in checks.values()),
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
