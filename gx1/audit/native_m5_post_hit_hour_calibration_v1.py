"""Fit-only intercept correction for non-simultaneous rolling H1 touches."""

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


def recipe():
    return dict(
        v.recipe(v.r.H1READ),
        role=v.r.H1CAL,
        scope="H1CAL 002. Split the shared any-touch intercept by a known 15-minute move per H1READ 003 arm and year. Earlier TRAIN only. No change of side, thresholds or sequence. No DEV, TEST, selection or scaling.",
        control="Reproduce H1READ 003 first. Match complete non-simultaneous earlier hit rates below and at or above one absolute H1 ATR14 measured at the earlier close, without crossing split boundaries. Exclude gaps from fit and leave those probabilities unchanged. Freeze slopes, side and return conditionals and same-bar mass.",
        trial="Compare adjusted sequence to the frozen sequence, and to the equally adjusted M5 control. Verify unchanged conditional first-side probabilities and calls.",
        primary="Both UP and DOWN occurrences each year. Ten-bin ECE improvement with one-sided 95 percent paired upper bound below zero. Brier and log loss improvement with two-sided 95 percent paired upper bounds below zero against the frozen sequence.",
        stop="Both joint losses must improve. Both AUC lower bounds positive against 0.5 and adjusted control. Require lower Brier and log loss for each return direction with paired two-sided 95 percent upper bounds below zero. Stop if a supported group loses both and AUC against the frozen sequence. Report the original gates separately.",
    )


def sources(policy, ctx):
    r = v.r
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    decade = goal["direction_program"]["decade"]
    closed = v.pool.scored.check.closed
    parent = closed(policy, r.boot.H1CAL_001, ctx.previous_terminal)
    prior = v.read(parent["plan"])
    lane = closed(policy, r.boot.H1READ, prior["previous_terminal"])
    plan, old = v.read(lane["plan"]), v.read(lane["result"])
    need(
        ctx.previous_terminal
        == work["latest_terminal"]
        == goal["evidence"]["post_hit_h1cal"]["terminal"]
        and parent["result"] == decade["h1cal_evidence"]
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
    v.hour.diag.context.archive_verified(
        parent["final_archive"], parent["plan"], "FINAL", name=r.boot.H1CAL_001
    )
    evidence.extend(
        parent[k] for k in ("terminal", "plan", "claim", "result", "final_archive")
    )
    return parent, prior, prior["inputs"], evidence


def decision(pages, original):
    stops, missing = [], []

    def worse(new, old):
        return all(new[k]["trial"] > old[k]["trial"] for k in ("brier", "log_loss"))

    for year, current in pages.items():
        baseline = original[year]
        for side in ("up", "down"):
            name = year + "_" + side
            row, paired = current["primary"][side], current["paired"][side]
            change = current["calibration"][side]
            if (
                not row["supported"]
                or not row["bounds"]
                or not all(row["bounds"])
                or not paired["supported"]
                or change["upper95"] is None
            ):
                missing.append(name)
                continue
            if max(change["delta"], change["upper95"]) >= 0:
                stops.append(name + "_calibration")
            for k in ("brier", "log_loss"):
                err = paired[k]
                if err["delta"] >= 0 or err["ci"][1] >= 0:
                    stops.append(name + "_" + k)
            if (
                row["auc"] <= max(0.5, row["control_auc"])
                or min(a["lo"] for a in row["bounds"]) <= 0
            ):
                stops.append(name + "_auc")
            k = "back_" + side
            back = current["paired"][k]
            if not current["primary"][k]["supported"] or not back["supported"]:
                missing.append(year + "_" + k)
            else:
                for metric in ("brier", "log_loss"):
                    loss = back[metric]
                    label = year + "_" + k + "_" + metric
                    if not loss.get("ci"):
                        missing.append(label)
                    elif max(loss["delta"], loss["ci"][1]) >= 0:
                        stops.append(label)
            for group, panel in current["groups"].items():
                after = panel[side]
                before = baseline["groups"][group][side]
                if (
                    after["supported"]
                    and after["auc"] < before["auc"]
                    and worse(after, before)
                ):
                    stops.append(year + "_" + group + "_" + side)
        for k in ("brier", "log_loss"):
            if current["joint"][k]["trial"] >= baseline["joint"][k]["trial"]:
                stops.append(year + "_joint_" + k)
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "CALIBRATION_ONLY",
        missing=sorted(missing),
        stops=sorted(stops),
        original_gates=v.decision(pages),
    )


def measure(p, guard, data, axis, expected, groups):
    from gx1.audit.native_m5_post_hit_rolling_swap_v1 import matches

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
    baseline, heads, shifts, trace, pages = {}, {}, {}, {}, {}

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

    # Verify all prior predictions on the frozen axes before changing an intercept.
    need(set(groups) == set(data), "H1CAL_GROUP_YEARS")
    for year, (_, x, _, _, later, back, tag, _) in data.items():
        check_group(groups[year], len(x))
        need(np.array_equal(groups[year][later] == 1, back != 0), "H1CAL_GROUP_BACK")
        ck = heads[year] = {
            k.removeprefix(tag): w for k, w in frozen.items() if k.startswith(tag)
        }
        axis[year]["same_probability"] = ck["same_probability"].item()
        need(axis[year] == original["axis"][year], "H1CAL_AXIS:" + year)
        q = baseline[year] = v.predict(x, ck)
        need(matches(score(year, q), reference[year]), "H1CAL_REPLAY:" + year)

    for year, (_, x, state, prefix, _, _, tag, _) in data.items():
        shifts[tag + "delta"], trace[year] = fit_split(
            x[prefix], heads[year], state[prefix], groups[year][prefix]
        )
    item = v.a.save(p, r.CAL_CK, shifts)
    saved = v.a.load_named(item["arrays"], guard, tuple(shifts))
    need(r.w.digest(shifts) == r.w.digest(saved), "H1CAL_READBACK")

    for year, (d, x, state, _, later, back, tag, sig) in data.items():
        full = groups[year][later][state[later] >= 0]
        trace[year]["later"] = dict(
            missing=int((full < 0).sum()),
            quiet=int((full == 0).sum()),
            large=int((full == 1).sum()),
        )
        before = baseline[year]
        q = predict_split(x, heads[year], before, saved[tag + "delta"], groups[year])
        page = pages[year] = score(year, q)
        need(
            matches(page["primary"]["first"], reference[year]["primary"]["first"])
            and all(
                matches(m["first"], reference[year]["months"][key]["first"])
                for key, m in page["months"].items()
            )
            and r.w.digest(d) == sig,
            "H1CAL_DIRECTION:" + year,
        )
        pair = np.stack((before[later, 1], q[later, 1]), axis=1)
        _, slots, wt = v.pool.stratified([d["issue"][later]])
        page["calibration"] = ece_change(state[later], pair, slots, wt)
        page["paired"] = {}
        for side in ("up", "down"):
            record = v.panel(
                state[later], pair, slots, heads[year]["frequency"], *v.EVENTS[side], wt
            )
            change = page["calibration"][side]
            need(
                matches(record["ece"], [change["before"], change["after"]])
                and matches(record["auc"], page["primary"][side]["auc"])
                and matches(
                    record["control_auc"], reference[year]["primary"][side]["auc"]
                ),
                "H1CAL_PAIRED",
            )
            page["paired"][side] = record
            take = back == (-1 if side == "up" else 1)
            key = "back_" + side
            paired = page["paired"][key] = v.panel(
                state[later][take],
                pair[take],
                slots[take],
                heads[year]["frequency"],
                *v.EVENTS[side],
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
                    or all(
                        matches(paired[k]["control"], old[k]["trial"])
                        and matches(paired[k]["trial"], new[k]["trial"])
                        for k in ("brier", "log_loss")
                    )
                ),
                "H1CAL_PAIRED_BACK",
            )
    need(
        r.w.digest(saved) == r.w.digest(shifts)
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
        updates_per_arm=2,
        optimizer_updates=12,
        full_epoch=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )
