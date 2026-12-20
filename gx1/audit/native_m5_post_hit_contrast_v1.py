"""A two-parameter, TRAIN-only conditional side head for a frozen sequence."""

from pathlib import Path
import numpy as np
from gx1.audit import native_m5_first_passage_training_v1 as w
from gx1.models import native_m5_close_level_v1 as level

a, h, read, need = w.a, w.f.h, w.read, w.need
ROLE = "pcontrast"
CK = "CLOSE_CONTRAST.npz"
STEPS = 4
QUESTION = "Can separating recent deviations in the global contribution and remainder improve +60 direction while preserving the trained ordered forecasts?"


def recipe():
    return dict(
        role=ROLE,
        steps=STEPS,
        features=["direct_global", "remaining_contrast"],
        prior="frozen TRAIN conditional close log odds",
        anchor=5,
        horizon=60,
        lookback_ns=level.WEEK,
        history="Raw eligible forecasts on [t-7 days,t), no outcomes. Carry across years. Prior alone without history.",
        objective="Reweight each TRAIN issue month to the same TRAIN side prior while preserving its eligible count. Binary logistic loss on unequal known closes only. Two slopes, no fitted intercept.",
        initial=[0.0, 0.0],
        method="Full-batch double precision Newton, four fixed steps. No search. Reject singular Hessian or unverified gradient.",
        threshold=0.0,
        years=list(a.TRAIN),
        dev=list(a.DEV),
        baseline="Raw step 1109. Also report prior and unit slopes (whole-gap centering).",
        decision="Same predeclared checks as POST_HIT_LEVEL in every window plus lower Brier and log loss than TRAIN prior, AUC and balanced above .5. Report comparison to unit slopes separately. No selection, TEST, trading or scaling.",
        frozen=["sequence", "prior", "equal", "first", "turn", "all_other_leads"],
        test_data_used=False,
    )


def inputs(policy, full, lane, origins):
    from gx1.audit import native_m5_post_hit_context_v1 as c

    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    c.base.recent.require_dev(goal)
    parent = read(lane["plan"], c.PLAN)
    evidence = goal["evidence"]
    previous = read(lane["result"])
    source = read(parent["parent_result"])
    bound = policy[c.src.NAME.lower()]
    earlier = read(parent["parent_plan"])
    version = read(parent["baseline_result"])
    need(
        evidence["post_hit_context"]["terminal"] == lane["terminal"]
        and c.check_result(previous, parent)
        and evidence["post_hit_context"]["decision"]
        == "REJECT_DIRECT_GLOBAL_REMOVAL_AUC_DOWN_IN_ALL_WINDOWS"
        and bound["result"] == parent["parent_result"]
        and bound["terminal"] == parent["parent_terminal"] == c.PARENT
        and earlier["parent_result"]
        == parent["baseline_result"]
        == evidence["post_hit_score_002"]["result"]
        and source["checkpoint_sha256"]
        == previous["checkpoint_sha256"]
        == version["checkpoint_sha256"]
        == c.base.FINAL
        and parent["basis"] == full["basis"]
        and parent["snapshot"] == full["snapshot"]
        and parent["origins"] == origins
        and parent["protocol"] == c.protocol()
        and parent["maximum_invocations"] == 1
        and tuple(parent["years"]) == c.base.YEARS
        and all(
            v["last_target_maturity_ns"] < parent["first_later_issue_ns"]
            for v in parent["axes"].values()
        ),
        "CONTRAST_PARENT",
    )
    selected = {name: source["outputs"][name]["arrays"] for name in c.src.FILES}
    need(
        parent["inputs"] == selected
        and all(h.typed(v, c.src.ROOT / k).is_file() for k, v in selected.items()),
        "CONTRAST_ARCHIVES",
    )
    proof = [
        lane["plan"],
        parent["parent_plan"],
        parent["parent_terminal"],
        parent["parent_result"],
        parent["parent_final"],
        parent["baseline_result"],
    ]
    need(all(h.file_ref(h.typed(v)) == v for v in proof), "CONTRAST_CHAIN")
    tr = dict(
        recipe=recipe(),
        origins=origins,
        inputs=selected,
        checkpoint=c.base.FINAL,
        evidence=proof,
        source=parent["parent_result"],
        baseline=parent["baseline_result"],
        start_dev=parent["first_later_issue_ns"],
        prior=source["prior"],
        first_dev_after_train=True,
    )
    return tr, selected


def reweight(issue, side, prior):
    need(
        issue.dtype == np.int64
        and issue.ndim == 1
        and issue.shape == side.shape
        and np.all(np.diff(issue) > 0)
        and np.isin(side, [-1, 0, 1, 2]).all()
        and np.isfinite(prior),
        "CONTRAST_LABELS",
    )
    months = issue.view("datetime64[ns]").astype("datetime64[M]")
    keep = side > 0
    up = side[keep] == 1
    classes, groups, n = np.unique(
        months[keep], return_inverse=True, return_counts=True
    )
    need(len(classes) > 0 and np.all(np.isin(months, classes)), "CONTRAST_MONTHS")
    positives = np.bincount(groups, weights=up.astype(np.float64))
    need(np.all((positives > 0) & (positives < n)), "CONTRAST_BOTH_SIDES")
    target = np.exp(-np.logaddexp(0.0, -prior))
    weights = np.where(
        up,
        target * n[groups] / positives[groups],
        (1 - target) * n[groups] / (n - positives)[groups],
    )
    need(
        np.allclose(np.bincount(groups, weights=weights), n, rtol=1e-11, atol=1e-9)
        and np.allclose(
            np.bincount(groups, weights=weights * up), n * target, rtol=1e-11, atol=1e-9
        ),
        "CONTRAST_BALANCE",
    )
    return keep, up, weights


def objective(beta, x, y, weight, prior):
    gap = prior + x @ beta
    prob = np.exp(-np.logaddexp(0.0, -gap))
    loss = float(weight @ np.logaddexp(0.0, np.where(y, -gap, gap)) / len(y))
    grad = (x.T @ (weight * (prob - y))) / len(y)
    hessian = (x.T @ (x * (weight * prob * (1 - prob))[:, None])) / len(y)
    return loss, grad, hessian


def fit(x, y, weight, prior):
    need(
        x.shape == (len(y), 2)
        and y.shape == weight.shape
        and y.dtype == bool
        and len(y) > 2
        and np.isfinite(prior)
        and np.isfinite(x).all()
        and np.isfinite(weight).all()
        and (weight > 0).all(),
        "CONTRAST_SHAPE",
    )
    beta = np.zeros(2)
    losses = []
    for i in range(STEPS + 1):
        val, g, H = objective(beta, x, y, weight, prior)
        need(
            np.isfinite(val)
            and np.isfinite(g).all()
            and np.linalg.eigvalsh(H).min() > 1e-12,
            "CONTRAST_CURVATURE",
        )
        if not i:
            contact = g.copy()
            need((contact != 0).all(), "CONTRAST_CONTACT")
        else:
            need(val <= losses[-1] + 1e-12, "CONTRAST_DESCENT")
        losses.append(val)
        if i < STEPS:
            beta -= np.linalg.solve(H, g)
    need(val < losses[0] and abs(g).max() < 1e-10, "CONTRAST_CONVERGED")
    return beta, dict(
        losses=losses,
        initial_gradient=contact.tolist(),
        max_final_gradient=float(abs(g).max()),
        train_rows=len(y),
    )


def design(data, prior, tail):
    cols = data["issue"], data["issued"], data["raw"], data["parts"][:, 3]
    n = len(cols[0])
    joint = (
        cols
        if tail is None
        else tuple(
            np.concatenate([past, cur]) for past, cur in zip(tail, cols, strict=True)
        )
    )
    features, count = level.innovations(*joint, prior)
    x = features[-n:]
    end = joint[0][-1] - level.WEEK
    start = np.searchsorted(joint[0], end)
    need(
        np.array_equal(count[-n:], data["count"])
        and np.allclose(
            prior + x.sum(1),
            np.where(data["count"] > 0, data["fixed"], prior),
            atol=1e-10,
            rtol=0,
        ),
        "CONTRAST_PREFIX",
    )
    return x, tuple(col[start:].copy() for col in joint)


def score(data, x, beta, prior, year, original, control):
    from gx1.audit import native_m5_post_hit_context_v1 as c

    pred, _ = level.conditional_close(x, beta, prior, data["probs"])
    changed = dict(data, fixed=pred, drift=data["raw"] - pred)
    report = c.panel(changed, year, original, control)

    def compare(z, sl):
        z["raw_minus_fitted_mean"] = z.pop("direct_mean")
        z["vs_unit"] = c.jackknife(
            data["issue"][sl], data["side"][sl], data["fixed"][sl], pred[sl]
        )

    compare(report, slice(None))
    compare(report["both"], np.isin(data["state"], [5, 6]))
    months = w._issue_months(data["issue"], year)
    for k, s in months.items():
        compare(report["months"][k], s)
    if "quarter" in report:
        compare(report["quarter"], slice(list(months.values())[-3].start, None))
    return report


def measure(p, guard):
    from gx1.audit import native_m5_post_hit_context_v1 as c

    tr = p["trajectory"]
    need(
        p["role"] == ROLE
        and tr["recipe"] == recipe()
        and p["inputs"] == tr["inputs"]
        and p["updates_per_arm"] == STEPS
        and p["output_names"] == [CK]
        and not p["selection"]
        and not p["TEST_authorized"],
        "CONTRAST_EXACT",
    )
    prior = tr["prior"]
    archives = read(tr["source"])
    controls = read(tr["baseline"])["years"]
    names = dict(zip(c.base.YEARS, c.src.FILES, strict=True))
    tail = None

    def load(year):
        nonlocal tail
        name = names[year]
        keys = tuple(archives["outputs"][name]["array_headers"])
        data = a.load_named(p["inputs"][name], guard, keys)
        times = data["issue"]
        need(
            times[-1] == controls[str(year)]["last_issue_ns"]
            and times[-1] + 288 * c.src.task.TICK < a.first.hit.TEST_START_NS
            and (
                (
                    year in a.TRAIN
                    and times[-1] + 288 * c.src.task.TICK < tr["start_dev"]
                )
                or (year in a.DEV and times[0] >= tr["start_dev"])
            ),
            "CONTRAST_AXIS",
        )
        x, tail = design(data, prior, tail)
        return data, x

    train = {year: load(year) for year in a.TRAIN}

    def cat(k):
        return np.concatenate([d[k] for d, _ in train.values()])

    x = np.concatenate([v for _, v in train.values()])
    keep, y, weight = reweight(cat("issue"), cat("side"), prior)
    train_inputs = {p["inputs"][names[y]]["path"] for y in a.TRAIN}
    need(
        len(x) == 283363
        and len(y) == 270719
        and set(guard["physical_payload_opens"]) == train_inputs
        and len(train) == 4
        and not guard["denied_attempts"],
        "CONTRAST_TRAIN_ONLY",
    )
    beta, trace = fit(x[keep], y, weight, prior)
    state = dict(coefficients=beta, prior=np.array([prior]))
    checkpoint = a.save(p, CK, state)
    back = a.load_named(checkpoint["arrays"], guard, tuple(state))
    expected = train_inputs | {str(Path(p["output_root"]) / CK)}
    need(
        w.digest(state) == w.digest(back)
        and set(guard["physical_payload_opens"]) == expected
        and not guard["denied_attempts"],
        "CONTRAST_FROZEN_BEFORE_DEV",
    )
    signature = w.digest(back)
    frozen = back["coefficients"]
    frozen.setflags(write=False)
    print("TRAIN_FROZEN", len(y), signature, flush=True)
    years = {}
    for year in c.base.YEARS:
        k = str(year)
        data, local = train.pop(year) if year in train else load(year)
        years[k] = score(
            data, local, frozen, prior, year, archives["years"][k], controls[k]
        )
        del data, local
    need(w.digest(back) == signature and not train, "CONTRAST_UNCHANGED")
    decisions = c.decisions(years, controls)
    for k, d in decisions.items():
        z = years[k] if k != "Q2" else years["2026"]["quarter"]
        m = z["fixed"]
        d["direction_gate"] = (
            d["passed"] and d["beats_prior"] and min(m["balanced"], m["auc"]) > 0.5
        )
        d["better_losses_than_unit"] = all(
            z["vs_unit"][key]["delta"] < 0 for key in ("brier", "log_loss")
        )
    return dict(
        outputs={CK: checkpoint},
        role=ROLE,
        years=years,
        decision=decisions,
        trace=trace,
        trajectory=tr,
        updates_per_arm=STEPS,
        optimizer_updates=STEPS,
        backbone_updates=0,
        training_authorized=True,
        model_weights_unchanged=False,
        backbone_unchanged=True,
        checkpoint_sha256=signature,
        frozen_sequence_sha256=tr["checkpoint"],
        train_issues=len(x),
        train_unequal=len(y),
        dev_issues=sum(years[str(i)]["rows"] for i in a.DEV),
        matched_first_and_turn=True,
        equal_mass_unchanged=True,
        inputs_at_freeze=sorted(expected),
        dev_scored=True,
        dev_fit=False,
        selection=False,
        test_data_used=False,
        economic_edge_proven=False,
    )
