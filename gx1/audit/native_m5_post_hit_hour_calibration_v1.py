"""Matched calibrations of frozen rolling H1 probabilities."""

import numpy as np
from scipy.optimize import brentq

from gx1.audit import native_m5_post_hit_rolling_readout_v1 as v

need, prob = v.need, v.r.blocks.prob


def any_gap(features, ck):
    head = {k[4:]: x for k, x in ck.items() if k.startswith("any_")}
    gap = v.m.predict(features, head)
    need(gap.shape == (len(features), 2) and np.isfinite(gap).all(), "H1CAL_LOGITS")
    return gap


def fit_rows(features, ck, state):
    """Verify the complete frozen fit prefix before taking any subgroups."""
    need(
        features.shape == (len(state), 129)
        and state.ndim == 1
        and np.isin(state, np.arange(-1, 6)).all(),
        "H1CAL_FIT_AXIS",
    )
    counts = np.bincount(state[state >= 0], minlength=6)
    use = (state >= 0) & (state < 5)
    x = features[use]
    n, positive = len(x), int(counts[1:5].sum())
    need(0 < positive < n and np.isfinite(x).all(), "H1CAL_FIT_SUPPORT")
    rate = positive / n
    target = np.log(rate / (1 - rate))
    sd = x.std(0)
    sd[sd == 0] = 1.0
    need(
        np.array_equal(ck["frequency"], counts / counts.sum())
        and np.array_equal(
            ck["same_probability"], [(counts[5] + 1) / (counts.sum() + 2)]
        )
        and np.array_equal(ck["any_mu"], x.mean(0))
        and np.array_equal(ck["any_sd"], sd)
        and np.array_equal(ck["any_prior"], [target]),
        "H1CAL_FIT_CHECKPOINT",
    )
    return use, any_gap(x, ck)


def intercept(gap, hit):
    n, positive = len(gap), int(hit.sum())
    need(0 < positive < n, "H1CAL_FIT_SUPPORT")
    rate = positive / n
    target = np.log(rate / (1 - rate))

    def solve(g):
        # Strictly increasing, bracketed by putting every shifted logit below or above the target.
        return brentq(
            lambda d: prob(g + d).mean() - rate,
            target - g.max() - 1,
            target - g.min() + 1,
            xtol=1e-14,
        )

    delta = np.array([solve(g) for g in gap.T])
    after = prob(gap + delta).mean(0)
    need(
        np.isfinite(delta).all() and np.allclose(after, rate, rtol=0, atol=1e-13),
        "H1CAL_ROOT",
    )
    return delta, dict(
        n=n,
        positive=positive,
        rate=rate,
        mean_before=prob(gap).mean(0).tolist(),
        mean_after=after.tolist(),
        delta=delta.tolist(),
    )


def fit(features, ck, state):
    use, gap = fit_rows(features, ck, state)
    return intercept(gap, state[use] > 0)


def check_group(group, n):
    need(
        group.shape == (n,)
        and np.issubdtype(group.dtype, np.integer)
        and np.isin(group, (-1, 0, 1)).all(),
        "H1CAL_GROUP",
    )


def fit_split(features, ck, state, group):
    check_group(group, len(state))
    use, gap = fit_rows(features, ck, state)
    labels, hit = group[use], state[use] > 0
    delta = np.empty((2, 2))
    report = dict(missing=int((labels < 0).sum()))
    for k, name in enumerate(("quiet", "large")):
        take = labels == k
        delta[k], report[name] = intercept(gap[take], hit[take])
    return delta, report


def geometry(q):
    need((q > 0).all() and np.allclose(q.sum(2), 1, rtol=0, atol=1e-13), "H1CAL_MASS")
    none, only_up, only_down, up_down, down_up, _ = q.transpose(2, 0, 1)
    up, down = only_up + up_down, only_down + down_up
    odds = np.log(up + down) - np.log(none)
    conditional = np.stack((up / (up + down), up_down / up, down_up / down))
    return odds, conditional, np.sign(up - down)


def shifted(features, ck, original, delta):
    need(
        original.shape == (len(features), 2, 6) and np.isfinite(delta).all(),
        "H1CAL_AXIS",
    )
    # The existing predictor adds prior[0] across both columns. Use one intercept per arm.
    adjusted = v.predict(features, dict(ck, any_prior=ck["any_prior"] + delta[None, :]))
    old, before, calls = geometry(original)
    new, after, revised = geometry(adjusted)
    need(
        np.allclose(old, any_gap(features, ck), rtol=0, atol=1e-12)
        and np.allclose(new - old, delta, rtol=0, atol=1e-12)
        and np.allclose(after, before, rtol=0, atol=1e-14)
        and np.array_equal(calls, revised)
        and np.array_equal(original[:, :, 5], adjusted[:, :, 5]),
        "H1CAL_CONDITIONALS",
    )
    return adjusted


def predict(features, ck, original, delta):
    need(delta.shape == (2,), "H1CAL_AXIS")
    return shifted(features, ck, original, delta)


def predict_split(features, ck, original, delta, group):
    check_group(group, len(features))
    need(delta.shape == (2, 2) and np.isfinite(delta).all(), "H1CAL_AXIS")
    known = group >= 0
    offsets = np.zeros((len(features), 2))
    offsets[known] = delta[group[known]]
    adjusted = shifted(features, ck, original, offsets)
    need(np.array_equal(adjusted[~known], original[~known]), "H1CAL_GAPS")
    return adjusted


def first_terms(di, original):
    need(
        di.shape == (len(di), 5)
        and original.shape == (len(di), 2, 6)
        and di.dtype == original.dtype == np.float64
        and (np.abs(di) <= 1).all(),
        "H1CAL_DI",
    )
    odds, conditional, _ = geometry(original)
    up = original[:, :, 1] + original[:, :, 3]
    down = original[:, :, 2] + original[:, :, 4]
    return np.log(up) - np.log(down), up, down, odds, conditional


def fit_first(di, state, original):
    """Fit only the five signed DI slopes on the frozen conditional first logits."""
    from gx1.audit import native_m5_post_hit_side_prior_v1 as direct

    gap, *_ = first_terms(di, original)
    use = (state >= 1) & (state <= 4)
    y = (state == 1) | (state == 3)
    need(
        state.shape == (len(di),)
        and np.isin(state, np.arange(-1, 6)).all()
        and use.sum() > di.shape[1]
        and 0 < y.sum() < use.sum()
        and v.r.STEPS == 12,
        "H1CAL_FIRST_SUPPORT",
    )
    coeff, trace = np.empty((2, 15)), {}
    for arm, name in enumerate(direct.ARMS):
        coeff[arm], trace[name] = direct.direct_fit(di, use, use, y, gap[:, arm])
    return coeff, trace


def predict_first(di, original, coeff):
    """Redistribute the unique-first mass, preserving both returns given first."""
    from gx1.audit import native_m5_post_hit_side_prior_v1 as direct

    gap, up, down, odds, conditional = first_terms(di, original)
    need(
        coeff.shape == (2, 15)
        and coeff.dtype == np.float64
        and np.isfinite(coeff).all()
        and (coeff[:, 5:10] > 0).all()
        and np.array_equal(coeff[0, :10], coeff[1, :10]),
        "H1CAL_FIRST_COEFF",
    )
    known = np.ones(len(di), bool)
    shifted = np.column_stack(
        [
            direct.direct_predict(di, known, g, c)[:, 1]
            for g, c in zip(gap.T, coeff, strict=True)
        ]
    )
    adjusted = original.copy()
    for ids, mass, logit in (([1, 3], up, shifted), ([2, 4], down, -shifted)):
        branch = original[:, :, ids] / mass[:, :, None]
        adjusted[:, :, ids] = branch * ((up + down) * prob(logit))[:, :, None]
    new, _, _, after, rates = first_terms(di, adjusted)
    need(
        np.array_equal(original[:, :, [0, 5]], adjusted[:, :, [0, 5]])
        and np.allclose(new, shifted, rtol=0, atol=1e-12)
        and np.allclose(after, odds, rtol=0, atol=1e-12)
        and np.allclose(rates[1:], conditional[1:], rtol=0, atol=1e-14),
        "H1CAL_FIRST_INVARIANTS",
    )
    return adjusted


def event_weights(issue, state, first):
    """Give each observed (M5 hit close, first side) equal total fit weight."""
    bar = v.task.BAR
    need(
        issue.dtype == np.int64
        and issue.ndim == 1
        and len(issue)
        and 0 <= issue[0] <= issue[-1] <= np.iinfo(np.int64).max - 12 * bar
        and not (issue % bar).any()
        and (np.diff(issue) > 0).all()
        and state.shape == issue.shape
        and np.isin(state, np.arange(-1, 6)).all()
        and first.shape == (len(issue), 2)
        and np.issubdtype(first.dtype, np.integer)
        and ((first >= -1) & (first <= 12)).all(),
        "H1CAL_EVENT_AXIS",
    )
    full = state >= 0
    u, d = first.T
    order = np.select(
        [(u == 0) & (d == 0), d == 0, u == 0, u < d, d < u],
        [0, 1, 2, 3, 4],
        default=5,
    )
    need(
        (first[full] >= 0).all() and np.array_equal(order[full], state[full]),
        "H1CAL_EVENT_ORDER",
    )
    take = (state >= 1) & (state <= 4)
    up = np.isin(state[take], (1, 3))
    need(up.any() and not up.all(), "H1CAL_EVENT_SUPPORT")
    lead = np.where(up, u[take], d[take]).astype(np.int64)
    hits = issue[take] + lead * bar
    keys, inverse, count = np.unique(
        np.column_stack((hits, up)), axis=0, return_inverse=True, return_counts=True
    )
    need(count.max() <= 12, "H1CAL_EVENT_MULTIPLICITY")
    report = {
        name: np.bincount(count[keys[:, 1] == side], minlength=13)[1:].tolist()
        for name, side in (("up", 1), ("down", 0))
    }
    weight = len(hits) / (len(keys) * count[inverse.ravel()])
    return weight, report


def fit_overlap(x, state, ck, weights):
    """Change only likelihood weights. Keep the original first-side moments and offset."""
    need(
        x.shape == (len(state), 129)
        and state.ndim == 1
        and np.isin(state, np.arange(-1, 6)).all()
        and v.r.STEPS == 12,
        "H1CAL_OVERLAP_AXIS",
    )
    take = (state >= 1) & (state <= 4)
    z, y = x[take], np.isin(state[take], (1, 3))
    need(
        len(y) > z.shape[1]
        and 0 < y.sum() < len(y)
        and np.isfinite(z).all()
        and weights.shape == y.shape
        and np.isfinite(weights).all()
        and (weights > 0).all()
        and np.isclose(weights.sum(), len(y), rtol=1e-14, atol=1e-12),
        "H1CAL_OVERLAP_SUPPORT",
    )
    mu, sd = z.mean(0), z.std(0)
    sd[sd == 0] = 1.0
    prior = np.log(y.mean() / (1 - y.mean()))
    need(
        np.array_equal(mu, ck["first_up_mu"])
        and np.array_equal(sd, ck["first_up_sd"])
        and np.array_equal([prior], ck["first_up_prior"]),
        "H1CAL_OVERLAP_CHECKPOINT",
    )
    z = (z - mu) / sd
    coeff, trace = {}, {}
    for arm, width in (("control", 1), ("trial", 129)):
        coeff[arm], trace[arm] = v.r.solver.fit(
            z[:, :width],
            y,
            weights,
            np.full(len(y), prior),
            steps=v.r.STEPS,
            backtrack=True,
            unit_ridge=True,
        )
    return coeff, trace


def ece_change(state, pair, week, wt):
    """Paired ECE change for UP and DOWN, with signed errors reduced by week and bin."""
    need(
        state.shape == week.shape == (len(pair),)
        and pair.shape == (len(pair), 2, 6)
        and np.isin(state, np.arange(-1, 6)).all()
        and np.any(state >= 0)
        and (pair >= 0).all()
        and np.allclose(pair.sum(2), 1, rtol=0, atol=1e-13)
        and wt.ndim == 2
        and len(wt) > 0
        and np.isfinite(wt).all()
        and (wt >= 0).all()
        and np.issubdtype(week.dtype, np.integer)
        and ((week >= 0) & (week < wt.shape[1])).all(),
        "H1CAL_ECE_AXIS",
    )
    full = state >= 0
    q, slots = pair[full], week[full].astype(np.int64)
    n = wt.shape[1]
    sizes = wt @ np.bincount(slots, minlength=n)

    def errors(p, y):
        bins = 10 * slots + np.minimum(9, (10 * p).astype(int))
        sums = np.bincount(bins, weights=p - y, minlength=10 * n).reshape(n, 10)
        return np.abs(wt @ sums).sum(1)

    report = {}
    for side in ("up", "down"):
        yes, no = v.EVENTS[side]
        y = np.isin(state[full], yes)
        pos, neg = (q[:, :, ids].sum(2) for ids in (yes, no))
        old, new = (pos / (pos + neg)).T
        before, after = v.calibration(old, y), v.calibration(new, y)
        upper = None
        if (sizes > 0).all():
            upper = float(np.quantile((errors(new, y) - errors(old, y)) / sizes, 0.95))
        report[side] = dict(
            before=before, after=after, delta=after - before, upper95=upper
        )
    return report


def direct_input(context):
    regimes = v.r.blocks.regimes
    need(
        tuple(regimes.TF) == tuple(v.r.SCALES) == ("M5", "M15", "H1", "H4", "D1")
        and tuple(regimes.FIELDS) == ("di_spread_signed", "adx14", "atr_bps_14")
        and context.shape == (len(context), 5, 3)
        and context.dtype == np.float32,
        "H1CAL_DI_CONTEXT",
    )
    di = context[:, :, regimes.FIELDS.index("di_spread_signed")].astype(float)
    need(np.isfinite(di).all() and (np.abs(di) <= 1).all(), "H1CAL_DI_DOMAIN")
    return di


def recipe():
    return dict(
        v.recipe(v.r.H1READ),
        role=v.r.H1CAL,
        scope="H1CAL 004. Compare weighting by unique hit bar and side to H1READ 003. No shifts or DI correction. Later predictions unweighted. No selection, sequence updates, DEV, TEST or scaling.",
        control="Reproduce both frozen arms first. Preserve the original fit mean, standard deviation, first prior, initial unweighted ridge and 12 zero-start Newton steps for first-UP. Use exactly the original rows, features and other fitted heads.",
        trial="Count complete, unique firsts on mature earlier TRAIN only. Match the UTC bar and side against independent raw high and low crossings. Require repeated events in each fit. Divide the common N per distinct event by that event's multiplicity. Same weights in both arms.",
        primary="Require first-side AUC above 0.5 and frozen sequence, both paired lower bounds above zero. Both losses below frozen sequence and earlier fit rate with paired upper bounds below zero vs frozen. Ten-bin ECE no worse. Require lower absolute UP call bias with positive paired lower bound on reduction, no ties, neither recall lower. Require the original first-side gates against equally adjusted control.",
        stop="Stop if either joint loss rises or either loss increases for a touch or return, or if a supported group loses AUC and both scores for first or either touch vs frozen sequence. Report all original gates separately.",
    )


def sources(policy, ctx):
    r = v.r
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    decade = goal["direction_program"]["decade"]
    closed = v.pool.scored.check.closed
    parent = closed(policy, r.boot.H1CAL_003, ctx.previous_terminal)
    current = v.read(parent["plan"])
    second = closed(policy, r.boot.H1CAL_002, current["previous_terminal"])
    split = v.read(second["plan"])
    first = closed(policy, r.boot.H1CAL_001, split["previous_terminal"])
    prior = v.read(first["plan"])
    lane = closed(policy, r.boot.H1READ, prior["previous_terminal"])
    plan, old = v.read(lane["plan"]), v.read(lane["result"])
    need(
        ctx.previous_terminal
        == work["latest_terminal"]
        == goal["evidence"]["post_hit_h1cal_003"]["terminal"]
        and parent["result"] == decade["h1cal_003_evidence"]
        and second["terminal"] == goal["evidence"]["post_hit_h1cal_002"]["terminal"]
        and second["result"] == decade["h1cal_002_evidence"]
        and first["terminal"] == goal["evidence"]["post_hit_h1cal"]["terminal"]
        and first["result"] == decade["h1cal_evidence"]
        and current["previous_result"] == second["result"]
        and split["previous_result"] == first["result"]
        and current["h1read_result"] == split["h1read_result"] == lane["result"]
        and lane["terminal"] == goal["evidence"]["post_hit_h1read"]["terminal"]
        and lane["result"] == decade["h1read_evidence"]
        and old["plan"] == lane["plan"]
        and old["claim"] == lane["claim"]
        and old["decision"] == v.decision(old["pages"])
        and old["decision"]["status"] == "FAIL"
        and plan["trajectory"]["recipe"] == v.recipe(r.H1READ)
        and old["trajectory"] == plan["trajectory"]
        and plan["previous_result"] == decade["fresh_scale_evidence"]
        and plan["rread_result"] == decade["rread_evidence"]
        and plan["inputs"]
        == v.read(goal["evidence"]["post_hit_rread"]["plan"])["inputs"]
        and len(plan["inputs"]) == 22
        and old["source_unchanged"]
        and old["matched_inputs_unchanged"]
        and not old["payload"]["denied_attempts"]
        and not plan["TEST_authorized"]
        and not any(
            old[k]
            for k in (
                "dev_scored",
                "test_data_used",
                "selection",
                "sequence_updates",
                "scaling_authorized",
            )
        )
        and goal["automatic_offline"]["train_on_train"]
        and not decade["scaling_authorized"],
        "H1CAL_PARENT",
    )
    v.hour.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=r.boot.H1READ
    )
    ck = old["outputs"][r.ROLL_CK]["arrays"]
    r.h.typed(ck, r.h.EVIDENCE / r.boot.H1READ / r.ROLL_CK)
    evidence = [
        *plan["evidence"],
        *(lane[k] for k in ("terminal", "plan", "claim", "result", "final_archive")),
    ]
    need(
        prior["previous_result"] == lane["result"]
        and prior["inputs"] == {**plan["inputs"], r.ROLL_CK: ck}
        and prior["evidence"] == evidence
        and prior["scale_result"] == plan["previous_result"]
        and all(
            prior[k] == plan[k]
            for k in (
                "rread_result",
                "folds",
                "fit_states",
                "source_spec",
                "source_metadata",
            )
        ),
        "H1CAL_REFERENCE",
    )
    for entry, name, spec in (
        (first, r.boot.H1CAL_001, prior),
        (second, r.boot.H1CAL_002, split),
        (parent, r.boot.H1CAL_003, current),
    ):
        v.hour.diag.context.archive_verified(
            entry["final_archive"], entry["plan"], "FINAL", name=name
        )
        if entry is not first:
            need(
                spec["evidence"] == evidence
                and all(
                    spec[k] == prior[k]
                    for k in (
                        "inputs",
                        "rread_result",
                        "folds",
                        "fit_states",
                        "source_spec",
                        "source_metadata",
                        "scale_result",
                    )
                ),
                "H1CAL_PREDECESSOR",
            )
        evidence.extend(
            entry[k] for k in ("terminal", "plan", "claim", "result", "final_archive")
        )
    for fold in current["folds"].values():
        key = fold["file"]
        source = v.read(fold["result"])
        need(
            source["outputs"][key]["arrays"] == current["inputs"][key]
            and source["source_unchanged"]
            and not source["test_data_used"],
            "H1CAL_DI_SOURCE",
        )
    return parent, current, current["inputs"], evidence


def decision(pages, original):
    stops, missing = [], []
    prior = v.decision(pages)

    def worse(a, b):
        return all(a[k]["trial"] > b[k]["trial"] for k in ("brier", "log_loss"))

    for year, current in pages.items():
        baseline = original[year]
        prefix = year + "_first_"
        stops.extend(name for name in prior["stops"] if name.startswith(prefix))
        missing.extend(name for name in prior["missing"] if name == year + "_first")
        first, shift = current["paired"]["first"], current["bias"]
        if not first["supported"] or not first["bounds"] or not all(first["bounds"]):
            missing.append(prefix + "paired")
        else:
            if (
                first["auc"] <= max(0.5, first["control_auc"])
                or min(b["lo"] for b in first["bounds"]) <= 0
            ):
                stops.append(prefix + "frozen_auc")
            for k in ("brier", "log_loss"):
                loss = first[k]
                if (
                    loss["trial"] >= min(loss["control"], loss["prior"])
                    or loss["ci"][1] >= 0
                ):
                    stops.append(prefix + "frozen_" + k)
            if first["ece"][1] > first["ece"][0]:
                stops.append(prefix + "frozen_calibration")
            for k in ("true_positive", "true_negative"):
                if first[k][1] < first[k][0]:
                    stops.append(prefix + k)
        if shift["ci"] is None:
            missing.append(prefix + "bias")
        elif abs(shift["bias"][1]) >= abs(shift["bias"][0]) or shift["ci"][0] <= 0:
            stops.append(prefix + "bias")
        if any(shift["ties"]):
            stops.append(prefix + "ties")
        for side in ("up", "down", "back_up", "back_down"):
            p = current["paired"][side]
            if not p["supported"]:
                missing.append(year + "_" + side)
            elif any(p[k]["delta"] > 0 for k in ("brier", "log_loss")):
                stops.append(year + "_" + side)
        for group, panel in current["groups"].items():
            for side, after in panel.items():
                before = baseline["groups"][group][side]
                if (
                    after["supported"]
                    and after["auc"] < before["auc"]
                    and worse(after, before)
                ):
                    stops.append(year + "_" + group + "_" + side)
            f = current["first_groups"][group]
            if (
                f["supported"]
                and f["auc"] < f["control_auc"]
                and all(f[m]["trial"] > f[m]["control"] for m in ("brier", "log_loss"))
            ):
                stops.append(year + "_" + group + "_first")
        for k in ("brier", "log_loss"):
            if current["joint"][k]["trial"] > baseline["joint"][k]["trial"]:
                stops.append(year + "_joint_" + k)
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "FIRST_ONLY",
        missing=sorted(missing),
        stops=sorted(stops),
        original_gates=prior,
    )


def measure(p, guard, data, axis, expected, events):
    from gx1.audit.native_m5_post_hit_rolling_swap_v1 import matches
    from gx1.audit.native_m5_post_hit_rolling_offset_v1 import sensitivity

    r = v.r
    original = v.read(p["h1read_result"])
    reference = original["pages"]
    source = original["outputs"][r.ROLL_CK]
    need(
        p["inputs"][r.ROLL_CK] == source["arrays"] and len(p["inputs"]) == 23,
        "H1CAL_INPUTS",
    )
    frozen = v.a.load_named(source["arrays"], guard, tuple(source["array_headers"]))
    digest = r.w.digest(frozen)
    need(digest == original["checkpoint_sha256"], "H1CAL_FROZEN")
    baseline, heads, weights, params, trace, pages = {}, {}, {}, {}, {}, {}

    def score(year, q):
        d, _, state, prefix, later, back, _, _ = data[year]
        prior = heads[year]["frequency"]
        subset = {k: x[later] for k, x in d.items()}
        page = v.assess(
            subset,
            state[later],
            q[later],
            prior,
            back,
            v.read(p["folds"][year]["plan"]),
            int(year),
            expected[year],
            first_monthly=True,
        )
        _, slots, _ = v.pool.stratified([d["issue"][prefix]], draws=1)
        page["fit"] = {
            k: v.panel(state[prefix], q[prefix], slots, prior, *ev)
            for k, ev in v.EVENTS.items()
        }
        return page

    # Reproduce the original forecasts and verify all event counts before any fit.
    need(set(events) == set(data), "H1CAL_EVENT_YEARS")
    for year, (d, x, state, prefix, _, _, tag, _) in data.items():
        first, multiplicity = events[year]
        w, hist = event_weights(d["issue"][prefix], state[prefix], first)
        total = sum(map(sum, hist.values()))
        need(
            w.shape == multiplicity.shape
            and 0 < total < len(w)
            and np.allclose(w * multiplicity, len(w) / total, rtol=1e-13, atol=0)
            and np.isclose(w.sum(), len(w), rtol=1e-13, atol=0),
            "H1CAL_EVENT_PARITY:" + year,
        )
        weights[year] = w
        trace[year] = dict(events=hist)
        ck = heads[year] = {
            k.removeprefix(tag): w for k, w in frozen.items() if k.startswith(tag)
        }
        axis[year]["same_probability"] = ck["same_probability"].item()
        need(axis[year] == original["axis"][year], "H1CAL_AXIS:" + year)
        q = baseline[year] = v.predict(x, ck)
        need(matches(score(year, q), reference[year]), "H1CAL_REPLAY:" + year)

    for year, (_, x, state, prefix, _, _, tag, _) in data.items():
        fitted, steps = fit_overlap(
            x[prefix], state[prefix], heads[year], weights[year]
        )
        trace[year].update(steps)
        for arm in ("control", "trial"):
            ref = original["trace"][year]["first_up"][arm]
            need(
                steps[arm]["rows"] == ref["rows"] == len(weights[year])
                and np.isclose(steps[arm]["ridge"], ref["ridge"], atol=1e-14, rtol=0),
                "H1CAL_FIXED_RIDGE",
            )
            params[tag + "first_up_" + arm] = fitted[arm]
    item = v.a.save(p, r.CAL_CK, params)
    saved = v.a.load_named(item["arrays"], guard, tuple(params))
    need(r.w.digest(params) == r.w.digest(saved), "H1CAL_READBACK")

    for year, (d, x, state, _, later, back, tag, sig) in data.items():
        before = baseline[year]
        ck = dict(heads[year])
        for arm in ("control", "trial"):
            ck["first_up_" + arm] = saved[tag + "first_up_" + arm]
        q = v.predict(x, ck)
        need(
            np.array_equal(q[:, :, [0, 5]], before[:, :, [0, 5]])
            and np.allclose(
                geometry(q)[1][1:], geometry(before)[1][1:], atol=1e-14, rtol=0
            ),
            "H1CAL_FROZEN_HEADS",
        )
        page = pages[year] = score(year, q)
        need(r.w.digest(d) == sig, "H1CAL_UNCHANGED:" + year)
        pair = np.stack((before[later, 1], q[later, 1]), axis=1)
        _, slots, wt = v.pool.stratified([d["issue"][later]])
        page["bias"] = sensitivity(state[later], pair, slots, wt)
        freq = heads[year]["frequency"]
        fold = v.read(p["folds"][year]["plan"])
        subset = {k: a[later] for k, a in d.items()}
        page["first_groups"] = {
            k: v.panel(state[later][i], pair[i], slots[i], freq, *v.EVENTS["first"])
            for k, i in r.blocks.masks(subset, fold["cuts"], fold["limits"])
            if k in page["groups"]
        }
        need(page["first_groups"].keys() == page["groups"].keys(), "H1CAL_GROUPS")
        page["calibration"] = ece_change(state[later], pair, slots, wt)
        page["paired"] = {}
        for key in v.MAIN:
            i = (
                back == (-1 if key == "back_up" else 1)
                if key.startswith("back_")
                else slice(None)
            )
            paired = page["paired"][key] = v.panel(
                state[later][i],
                pair[i],
                slots[i],
                freq,
                *v.EVENTS[key.removeprefix("back_")],
                wt,
            )
            old, new = reference[year]["primary"][key], page["primary"][key]
            need(
                all(
                    paired[k] == old[k] == new[k]
                    for k in ("n", "positive", "supported")
                )
                and (
                    not paired["supported"]
                    or (
                        matches(paired["control_auc"], old["auc"])
                        and matches(paired["auc"], new["auc"])
                        and matches(paired["ece"], [old["ece"][1], new["ece"][1]])
                        and all(
                            matches(paired[k]["control"], old[k]["trial"])
                            and matches(paired[k]["trial"], new[k]["trial"])
                            for k in ("brier", "log_loss")
                        )
                    )
                ),
                "H1CAL_PAIRED:" + key,
            )
    need(
        r.w.digest(saved) == r.w.digest(params)
        and r.w.digest(frozen) == digest
        and not guard["denied_attempts"],
        "H1CAL_COMPLETE",
    )
    return dict(
        role=r.H1CAL,
        trajectory=p["trajectory"],
        outputs={r.CAL_CK: item},
        checkpoint_sha256=r.w.digest(saved),
        frozen_sha256=digest,
        axis=axis,
        trace=trace,
        pages=pages,
        decision=decision(pages, reference),
        matched_inputs_unchanged=True,
        native_forwards=0,
        sequence_updates=0,
        updates_per_arm=r.STEPS,
        optimizer_updates=6 * r.STEPS,
        full_epoch=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )
