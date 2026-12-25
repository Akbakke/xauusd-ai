"""TRAIN-only probe of +60 direction left in the frozen sequence representation."""

from pathlib import Path

import numpy as np

from gx1.audit import native_m5_post_hit_contrast_v1 as pc

a, w, h, need, read, level = pc.a, pc.w, pc.h, pc.need, pc.read, pc.level
ROLE = "presid"
CK = "CLOSE_RESIDUAL.npz"
STEPS = 4
WIDTH = 128
FIT = (2021, 2022, 2023)
LATER = 2024
QUESTION = "Is there extra direction information in the last-layer hidden state beyond the frozen PCONTRAST score?"


def recipe():
    return dict(
        role=ROLE,
        question=QUESTION,
        steps=STEPS,
        fit=list(FIT),
        later=LATER,
        task="Conditional higher vs lower +60 close relative to +5. All issued unequal closes with known side.",
        control="Identical PCONTRAST logits. Zero residual at start. Step 1109 separate.",
        features="128 hidden coordinates minus the mean on earlier scheduled issues in [t-7d,t), carried across year boundaries. Zero without history.",
        frozen=[
            "sequence",
            "PCONTRAST",
            "equal",
            "first",
            "opposite",
            "other_leads",
            "threshold_0.5",
        ],
        loss="Same monthly weights as PCONTRAST on the first three TRAIN years. Add a linear correction without intercept. L2 coefficient is mean diagonal of initial weighted logistic Hessian on those years. Four Newton steps in double precision. No search.",
        decision="On TRAIN 2024 require lower Brier and log loss, higher AUC, balanced and ordinary accuracy than PCONTRAST. Lower absolute call bias overall and monthly, no fewer correct close directions on ordered double hits, unchanged first and ordered forecasts. Beat TRAIN prior on both losses, always UP and last direction on accuracy, and 0.5 on AUC and balanced accuracy. A fit-only improvement fails. No automatic scale.",
        scope="The 1109 backbone and PCONTRAST were fitted on all four TRAIN years. Only this residual has not fitted 2024. No independent confirmation, DEV, TEST or trading.",
    )


def inputs(policy, full, lane, origins):
    from gx1.audit import native_m5_post_hit_swap_v1 as swap

    prev = read(lane["plan"], swap.PLAN)
    result = read(lane["result"])
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    ev = goal["evidence"]["post_hit_swap"]
    src, fit = read(prev["source"]), read(prev["fit"])
    need(
        lane["state"] == "COMPLETE_CONSUMED"
        and lane["terminal"] == ev["terminal"]
        and lane["result"] == ev["result"]
        and lane["final_archive"] == ev["final_archive"]
        and ev["decision"] == "REJECT_W554_ON_831_NO_SCALE"
        and swap.check_result(result, prev)
        and not result["decision"]["all_pass"]
        and result["plan"] == lane["plan"]
        and prev["origins"] == origins
        and prev["basis"] == full["basis"]
        and prev["snapshot"] == full["snapshot"]
        and src["checkpoint_sha256"] == fit["frozen_sequence_sha256"] == swap.base.FINAL
        and prev["fit"] == goal["evidence"]["post_hit_pcontrast"]["result"]
        and tuple(a.TRAIN) == (*FIT, LATER)
        and level.AT == 11
        and max(prev["axes"][str(k)]["last_target_maturity_ns"] for k in FIT)
        < prev["axes"][str(LATER)]["first_issue_ns"]
        and prev["axes"][str(LATER)]["last_target_maturity_ns"] < prev["start_dev"],
        "RESIDUAL_PARENT",
    )
    names = tuple(swap.score.dr.FILES)
    selected = {name: src["outputs"][name]["arrays"] for name in names}
    selected[pc.CK] = fit["outputs"][pc.CK]["arrays"]
    need(
        names == tuple(f"CLOSE_LEVEL_{k}.npz" for k in a.TRAIN)
        and all(
            prev["inputs"][k] == v and h.typed(v).is_file() for k, v in selected.items()
        )
        and all(
            src["outputs"][name]["array_headers"]["hidden"]["shape"]
            == [src["years"][str(y)]["rows"], WIDTH]
            for name, y in zip(names, a.TRAIN, strict=True)
        ),
        "RESIDUAL_INPUTS",
    )
    evidence = [
        lane["plan"],
        lane["terminal"],
        prev["source"],
        prev["baseline"],
        prev["fit"],
    ]
    need(all(h.file_ref(h.typed(v)) == v for v in evidence), "RESIDUAL_CHAIN")
    return dict(
        recipe=recipe(),
        origins=origins,
        inputs=selected,
        checkpoint=swap.base.FINAL,
        evidence=evidence,
        source=prev["source"],
        baseline=prev["baseline"],
        fit=prev["fit"],
        prior=src["prior"],
        start_dev=prev["start_dev"],
        names=list(names),
    ), selected


def innovations(t, issued, hidden, count, tail):
    """Each coordinate uses the identical historical clock to PCONTRAST."""
    need(
        hidden.shape == (len(t), WIDTH) and len(t) > 0 and count.shape == t.shape,
        "RESIDUAL_FEATURE_AXIS",
    )
    cols = t, issued, hidden
    if tail is not None:
        cols = tuple(
            np.concatenate((old, now)) for old, now in zip(tail, cols, strict=True)
        )
    times, opened, hist = cols
    x = np.empty_like(hidden, dtype=np.float64)
    for i, vec in enumerate(hist.T):
        drift, observed = level.gap_from_history(times, opened, vec.astype(np.float64))
        need(np.array_equal(observed[-len(t) :], count), "RESIDUAL_PREFIX")
        x[:, i] = np.where(count > 0, hidden[:, i] - drift[-len(t) :], 0.0)
    start = np.searchsorted(times, times[-1] - level.WEEK)
    return x, tuple(col[start:].copy() for col in cols)


def objective(beta, x, y, weight, offset, ridge):
    loss, g, hess = pc.objective(beta, x, y, weight, offset)
    return (
        loss + float(0.5 * ridge * (beta @ beta)),
        g + ridge * beta,
        hess + ridge * np.eye(len(beta)),
    )


def fit(x, y, weight, offset, *, steps=STEPS, backtrack=False, unit_ridge=False, reference_ridge=None):
    need(
        x.ndim == 2
        and len(x) == len(y) > x.shape[1]
        and y.dtype == bool
        and y.shape == offset.shape == weight.shape
        and y.any()
        and not y.all()
        and np.isfinite(x).all()
        and np.isfinite(offset).all()
        and np.isfinite(weight).all()
        and (weight > 0).all(),
        "RESIDUAL_FIT_AXIS",
    )
    need(type(steps) is int and steps >= STEPS, "RESIDUAL_STEPS")
    beta = np.zeros(x.shape[1])
    initial = pc.objective(beta, x, y, weight, offset)
    # A matched reweighting changes the likelihood alone, not the reference penalty.
    need(type(unit_ridge) is bool, "RESIDUAL_RIDGE_MODE")
    curvature = pc.objective(beta, x, y, np.ones_like(weight), offset)[2] if unit_ridge else initial[2]
    ridge = float(np.trace(curvature) / len(beta))
    if reference_ridge is not None:
        need(not unit_ridge and type(reference_ridge) is float, "RESIDUAL_REFERENCE_RIDGE")
        ridge = reference_ridge
    need(np.isfinite(ridge) and ridge > 0, "RESIDUAL_CURVATURE")
    need(type(backtrack) is bool, "RESIDUAL_BACKTRACK")
    losses, changes = [], []

    def evaluate(candidate, *, start=False):
        need(np.isfinite(candidate).all(), "RESIDUAL_DESCENT")
        if start:
            # Reuse the zero-start derivatives with the locked penalty.
            value, grad, H = initial
            H = H + ridge * np.eye(len(candidate))
        else:
            value, grad, H = objective(candidate, x, y, weight, offset, ridge)
        need(
            np.isfinite(value) and np.isfinite(grad).all() and np.isfinite(H).all(),
            "RESIDUAL_DESCENT",
        )
        return value, grad, H

    value, grad, H = evaluate(beta, start=True)
    losses.append(value)
    for step in range(1, steps + 1):
        delta = np.linalg.solve(H, grad)
        trial = beta - delta
        value, g, hess = evaluate(trial)
        before = losses[-1]
        if value > before + 1e-12:
            need(backtrack, "RESIDUAL_DESCENT")
            from gx1.audit import native_m5_five_tf_probability_model_v1 as search

            slope = -float(grad @ delta)
            need(np.isfinite(slope) and slope < 0, "RESIDUAL_SLOPE")
            rejected, fraction = value, 1.0
            # The full Newton step already consumed trial one.
            for trials in range(2, search.LINE_SEARCH_TRIALS + 1):
                fraction *= search.BACKTRACK_FACTOR
                trial = beta - fraction * delta
                value, g, hess = evaluate(trial)
                if value <= before + search.ARMIJO_FRACTION * fraction * slope and not np.array_equal(trial, beta):
                    changes.append(dict(
                        step=step, before=before, rejected=rejected, rejected_fraction=1.0,
                        fraction=fraction, after=value, slope=slope, trials=trials,
                    ))
                    break
            else:
                need(False, "RESIDUAL_LINE_SEARCH")
        beta, grad, H = trial, g, hess
        losses.append(value)
        if step == STEPS:
            norm_at_four = float(np.max(np.abs(grad)))
    norm = float(np.max(np.abs(grad)))
    need(norm < 1e-9 and losses[-1] < losses[0], "RESIDUAL_CONVERGENCE")
    return beta, dict(
        objective=losses,
        **({"backtracks": changes} if changes else {}),
        ridge=ridge,
        max_gradient=norm,
        **({"max_gradient_at_four": norm_at_four} if steps != STEPS else {}),
        rows=len(y),
        initial_gradient=float(np.linalg.norm(initial[1])),
        norm=float(np.linalg.norm(beta)),
    )


def paired_rank(t, up, left, right):
    """Paired sensitivity to removing one UTC Monday week from both arms."""
    weeks = (t + 3 * 24 * 60 * level.MINUTE) // level.WEEK
    keys = np.unique(weeks)
    need(len(keys) > 1, "RESIDUAL_WEEKS")

    def delta(mask):
        truth = up[mask]
        need(truth.any() and not truth.all(), "RESIDUAL_SIGN_SUPPORT")

        def stats(gap):
            z = gap[mask]
            return np.array(
                [
                    w.side_metrics.exact_auc(z, truth),
                    0.5 * ((z[truth] > 0).mean() + (z[~truth] < 0).mean()),
                ]
            )

        return stats(right) - stats(left)

    full = delta(slice(None))
    leave = np.stack([delta(weeks != k) for k in keys])
    n = len(keys)
    radius = 1.96 * np.linalg.norm(leave - leave.mean(0), axis=0) * np.sqrt((n - 1) / n)
    return {
        k: dict(delta=float(v), lo=float(v - d), hi=float(v + d), weeks=n)
        for k, v, d in zip(("auc", "balanced"), full, radius, strict=True)
    }


def compare(c, data, pc_gap, x, beta, year, archives, controls, frozen):
    gap = pc_gap + x @ beta
    probs = level.replace_side(data["probs"], gap)
    need(
        np.array_equal(probs[:, 0], data["probs"][:, 0])
        and np.allclose(
            np.log(probs[:, 1]) - np.log(probs[:, 2]), gap, atol=1e-12, rtol=0
        ),
        "RESIDUAL_MASS",
    )
    k = str(year)
    page = c.panel(
        dict(data, fixed=gap, drift=data["raw"] - gap),
        year,
        archives["years"][k],
        controls[k],
    )
    comparison = frozen["years"][k]

    def pair(report, control, sl):
        need(
            all(
                report[f] == control[f]
                for f in ("rows", "first", "turn", "states", "counts", "raw", "issued")
            ),
            "RESIDUAL_MATCH",
        )
        report["pcontrast"] = control["fixed"]
        report["raw_minus_candidate"] = report.pop("direct_mean")
        report["vs_pcontrast"] = c.jackknife(
            data["issue"][sl], data["side"][sl], pc_gap[sl], gap[sl]
        )
        need(
            all(
                abs(
                    report["fixed"][m]
                    - report["pcontrast"][m]
                    - report["vs_pcontrast"][m]["delta"]
                )
                < 1e-12
                for m in ("accuracy", "brier", "log_loss")
            ),
            "RESIDUAL_PAIR",
        )

    pair(page, comparison, slice(None))
    pair(page["both"], comparison["both"], np.isin(data["state"], [5, 6]))
    months = w._issue_months(data["issue"], year)
    for key, sl in months.items():
        pair(page["months"][key], comparison["months"][key], sl)
    if "quarter" in comparison:
        pair(
            page["quarter"],
            comparison["quarter"],
            slice(list(months.values())[-3].start, None),
        )
    use = data["side"] > 0
    last = use & (np.abs(data["last"]) == 1)
    page["vs_local"] = c.jackknife(
        data["issue"][last],
        data["side"][last],
        data["last"][last].astype(float),
        gap[last],
    )
    page["local_n"] = int(last.sum())
    for label, value in (("prior", archives["prior"]), ("always_up", 1.0)):
        page["vs_" + label] = c.jackknife(
            data["issue"], data["side"], np.full_like(gap, value), gap
        )
    if year == LATER:
        page["paired_rank"] = paired_rank(
            data["issue"][use], data["side"][use] == 1, pc_gap[use], gap[use]
        )
        need(
            all(
                abs(v["delta"] - page["fixed"][k] + page["pcontrast"][k]) < 1e-12
                for k, v in page["paired_rank"].items()
            ),
            "RESIDUAL_PAIRED_RANK",
        )
    return page


def verdict(page):
    def mae(key):
        return float(np.mean([abs(m[key]["up_bias"]) for m in page["months"].values()]))

    x, z = page["pcontrast"], page["fixed"]
    both = page["both"]
    checks = dict(
        brier=z["brier"] < x["brier"],
        log_loss=z["log_loss"] < x["log_loss"],
        auc=z["auc"] > max(x["auc"], 0.5),
        balanced=z["balanced"] > max(x["balanced"], 0.5),
        accuracy=z["correct"] > x["correct"],
        bias=abs(z["up_bias"]) < abs(x["up_bias"]),
        monthly=mae("fixed") < mae("pcontrast"),
        both=both["fixed"]["correct"] >= both["pcontrast"]["correct"],
        prior_brier=page["vs_prior"]["brier"]["delta"] < 0,
        prior_log_loss=page["vs_prior"]["log_loss"]["delta"] < 0,
        always_up=page["vs_always_up"]["accuracy"]["delta"] > 0,
        local=page["vs_local"]["accuracy"]["delta"] > 0,
    )
    return dict(
        checks=checks,
        all_pass=all(checks.values()),
        monthly_mae={k: mae(k) for k in ("raw", "pcontrast", "fixed")},
    )


def measure(p, guard):
    from gx1.audit import native_m5_post_hit_strength_v1 as s

    tr = p["trajectory"]
    need(
        p["role"] == ROLE
        and tr["recipe"] == recipe()
        and p["inputs"] == tr["inputs"]
        and p["updates_per_arm"] == STEPS
        and p["output_names"] == [CK]
        and not any(
            p[k]
            for k in (
                "dev_scored",
                "selection",
                "TEST_authorized",
                "full_epoch",
                "scaling_authorized",
            )
        ),
        "RESIDUAL_SCOPE",
    )
    archives = read(tr["source"])
    controls = read(tr["baseline"])["years"]
    frozen = read(tr["fit"])
    item = frozen["outputs"][pc.CK]
    state = a.load_named(p["inputs"][pc.CK], guard, tuple(item["array_headers"]))
    need(
        w.digest(state) == frozen["checkpoint_sha256"]
        and state["prior"].tolist() == [tr["prior"]],
        "RESIDUAL_CONTROL",
    )
    seq_tail = hidden_tail = None

    def load(year, name):
        nonlocal seq_tail, hidden_tail
        data, offset, _, seq_tail = s.replay_year(
            p,
            guard,
            year,
            name,
            archives,
            controls,
            frozen,
            state["coefficients"],
            seq_tail,
        )
        x, hidden_tail = innovations(
            data["issue"], data["issued"], data["hidden"], data["count"], hidden_tail
        )
        return data, offset, x

    names = dict(zip(a.TRAIN, tr["names"], strict=True))
    train = {y: load(y, names[y]) for y in FIT}
    issue, side = (
        np.concatenate([data[k] for data, _, _ in train.values()])
        for k in ("issue", "side")
    )
    keep, y, weights = pc.reweight(issue, side, tr["prior"])
    expected = {p["inputs"][k]["path"] for k in (pc.CK, *(names[i] for i in FIT))}
    need(
        len(y) == 202931
        and len(issue) == 212420
        and set(guard["physical_payload_opens"]) == expected
        and not guard["denied_attempts"],
        "RESIDUAL_TRAIN_ONLY",
    )
    beta, trace = fit(
        np.concatenate([x for _, _, x in train.values()])[keep],
        y,
        weights,
        np.concatenate([o for _, o, _ in train.values()])[keep],
    )
    stored = dict(coefficients=beta, ridge=np.array([trace["ridge"]]))
    checkpoint = a.save(p, CK, stored)
    back = a.load_named(checkpoint["arrays"], guard, tuple(stored))
    expected.add(str(Path(p["output_root"]) / CK))
    digest = w.digest(back)
    need(
        w.digest(stored) == digest
        and set(guard["physical_payload_opens"]) == expected
        and not guard["denied_attempts"],
        "RESIDUAL_FREEZE",
    )

    def report(year, entry):
        return compare(
            s.c, *entry, back["coefficients"], year, archives, controls, frozen
        )

    pages = {str(year): report(year, entry) for year, entry in train.items()}
    del train
    later = load(LATER, names[LATER])
    need(
        issue[-1] + 288 * s.c.src.task.TICK < later[0]["issue"][0], "RESIDUAL_MATURITY"
    )
    pages[str(LATER)] = report(LATER, later)
    need(
        w.digest(back) == digest and w.digest(state) == frozen["checkpoint_sha256"],
        "RESIDUAL_FROZEN",
    )
    return dict(
        outputs={CK: checkpoint},
        role=ROLE,
        years=pages,
        decision=verdict(pages[str(LATER)]),
        trace=trace,
        trajectory=tr,
        updates_per_arm=STEPS,
        optimizer_updates=STEPS,
        backbone_updates=0,
        training_authorized=True,
        model_weights_unchanged=False,
        backbone_unchanged=True,
        checkpoint_sha256=digest,
        frozen_sequence_sha256=tr["checkpoint"],
        train_issues=len(issue),
        train_unequal=len(y),
        later_issues=len(later[0]["issue"]),
        dev_issues=0,
        matched_first_and_turn=True,
        equal_mass_unchanged=True,
        inputs_at_freeze=sorted(expected),
        dev_scored=False,
        dev_fit=False,
        test_data_used=False,
        selection=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
