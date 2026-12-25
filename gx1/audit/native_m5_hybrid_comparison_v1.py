"""Locked HYBRID v1 comparison. Only verified, out-of-prefix probabilities enter here."""

import numpy as np

from gx1.audit import native_m5_hybrid_scores_v1 as scores
from gx1.audit import native_m5_post_hit_paired_pool_v1 as pool
from gx1.audit import native_m5_hybrid_data_v1 as data

law, blocks, legacy = scores.h, pool.blocks, data.frozen
need, read = law.need, data.read
YEARS = ("2022", "2023", "2024")
PRIMARY = {"T1": "pooled", "constant": "active"}
DRAWS = 100_000


def bind(source, include, inputs, headers, refs):
    """Pin original fold masks, contemporaneous labels and separate T75 logits."""
    first = source(legacy.NAME)
    plan = read(first["plan"])
    need(
        first["control_exact"]
        and not first["optimizer_updates"]
        and plan["protocol"] == legacy.protocol()
        and not plan["TEST_authorized"],
        "T75_BIND",
    )
    for fold, file in zip(pool.FOLDS, legacy.FILES, strict=True):
        old = source(fold.NAME)
        (key,) = fold.FILES
        entry = plan["folds"][str(fold.YEAR)]
        cuts = read(old["plan"])
        need(
            old["plan"] == entry["plan"]
            and entry["file"] == key
            and fold.check_result(old, cuts)
            and plan["inputs"][key] == old["outputs"][key]["arrays"]
            and all(
                old["outputs"][key]["array_headers"][k]
                == first["outputs"][file]["array_headers"][k]
                for k in ("issue", "rows")
            ),
            "OLD_FOLD",
        )
        include(old, key)
        include(first, file)


def _regimes(reg):
    z, efficiency, sign, _ = reg.T
    groups = dict(
        relative_low=z < np.log(0.8),
        relative_high=z > np.log(1.25),
        relative_normal=(z >= np.log(0.8)) & (z <= np.log(1.25)),
        new_sideways=efficiency < 0.25,
        new_transition=(efficiency >= 0.25) & (efficiency < 0.5),
        new_up=(efficiency >= 0.5) & (sign > 0),
        new_down=(efficiency >= 0.5) & (sign < 0),
    )
    need(
        np.isfinite(reg).all() and (np.stack(list(groups.values())).sum(0) == 2).all(),
        "REGIMES",
    )
    return groups


def _receipt(p, path):
    items = [x for x in p["evidence"] if x["path"] == str(path)]
    need(len(items) and all(v == items[0] for v in items), "REPORT_REFERENCE")
    return read(items[0])


def _frozen(p, guard, book):
    from gx1.audit import native_m5_hybrid_experiment_v1 as exp
    from gx1.audit import native_m5_h1_linear_host_v1 as boot

    forecasts, controls, groups, weights = {}, {}, {}, {}
    names = dict(exp.METHODS, hyfixed="fixed", hyconst="constant", hyregime="regime")
    costs = {}
    for role, name in names.items():
        receipt = _receipt(p, exp.h.EVIDENCE / boot.HYBRID[role] / "RESULT.json")
        costs[name] = dict(years=receipt["years"], peak_rss_kib=receipt["peak_rss_kib"])
    for owner, file in zip(pool.FOLDS, legacy.FILES, strict=True):
        y = owner.YEAR
        fit, later = exp.origin(book, y)
        base = np.broadcast_to(law.prior(book["state"][fit]), (len(later), 5))
        year = dict(prior=(base, law.law(base)))
        for role, name in names.items():
            v = exp.read_previous(p, guard, role, y, book, fit, later)
            need(np.array_equal(v["base"], base), "REPLAY_PRIOR")
            year[name] = v["q"], v["p"]
            if name == "T1":
                controls.setdefault("close", []).append(v["T0_close"])
            if name in ("fixed", "constant", "regime"):
                stack = np.stack([year[k][1] for k in ("T1", "S", "R")], axis=1)
                need(
                    np.all(v["component_fit_ns"] == book["issue"][fit[-1]]), "MIX_TIME"
                )
                wt = v["weights"]
                if y == 2022 or name == "fixed":
                    need((wt == 1 / 3).all(), "WARM_START")
                else:
                    ck = {k: v["gate_" + k] for k in ("mu", "sd", "coef")}
                    expected = law.weights(ck, book["regime"][later])
                    tr = fit[book["year"][fit] >= 2022]
                    trace = costs[name]["years"][str(y)]["trace"]
                    need(
                        trace["last"] == book["issue"][tr[-1]]
                        and trace["n"] == book["mask"][tr, 2].sum()
                        and np.array_equal(expected, wt),
                        "GATE_REPLAY",
                    )
                need(np.array_equal(law.combine(stack, wt), v["p"]), "MIX_REPLAY")
                weights.setdefault(name, []).append(wt)
                if name == "fixed":
                    for tag, cols in (("TS", [0, 1]), ("TR", [0, 2]), ("SR", [1, 2])):
                        pm = stack[:, cols].mean(1)
                        need(
                            np.array_equal(pm, v[tag + "_p"])
                            and np.array_equal(
                                law.condition(pm, base)[0], v[tag + "_q"]
                            ),
                            "PAIR_REPLAY",
                        )
                        year[tag] = v[tag + "_q"], pm
        for name, pair in year.items():
            forecasts.setdefault(name, []).append(pair)
        (key,) = owner.FILES
        old, first = (
            exp.a.load_named(p["inputs"][k], guard, p["headers"][k])
            for k in (key, file)
        )
        for x in (old, first):
            exp.compare_keys(book, later, x)
        close = controls["close"][-1]
        need(
            np.allclose(
                np.log(close[:, 1]) - np.log(close[:, 2]),
                old["recent"],
                atol=1e-12,
                rtol=0,
            ),
            "T0_REPLAY",
        )
        controls.setdefault("side", []).append(old["side"])
        controls.setdefault("T75", []).append(blocks.prob(first["shared_fresh"]))
        cut = _receipt(p, owner.PLAN)
        masks = dict(blocks.masks(old, cut["cuts"], cut["limits"]))
        need(len(masks) == 50 and masks["all"].all(), "FROZEN_GROUPS")
        masks.update(_regimes(book["regime"][later]))
        for k, mask in masks.items():
            groups.setdefault(k, []).append(mask)

    def stack(d):
        return {k: np.concatenate(v) for k, v in d.items()}

    return (
        {
            k: tuple(np.concatenate(v) for v in zip(*rows, strict=True))
            for k, rows in forecasts.items()
        },
        stack(controls),
        stack(groups),
        stack(weights),
        costs,
    )


def _weights(w, take):
    out = {}
    for name, source in w.items():
        x = source[take]
        out[name] = dict(
            n=len(x),
            mean=x.mean(0).tolist() if len(x) else None,
            dominant=(x > 0.95).sum(0).tolist(),
        )
    return out


def _page(book, f, old, w, take, detailed):
    ix = np.flatnonzero(take)
    rows = {k: v[ix] for k, v in book.items()}
    models = {}
    for k, (q, p) in f.items():
        r = scores.report(rows, q[ix], p[ix], f["prior"][0][ix], detail=detailed)
        if not detailed:
            r = dict(
                U=r["tasks"]["U"],
                six=r["six"],
                activity=r["marginals"]["activity"],
                follow=r["followup"]["all"],
            )
        models[k] = r
    close = old["close"][ix]
    side = old["side"][ix]
    known = side >= 0
    directional = side > 0
    t0 = scores._binary(
        side[directional] == 1,
        close[directional, 1] / close[directional, 1:].sum(1),
        detailed,
        True,
    )
    prob = close[known]
    t0["three_class"] = dict(
        n=len(prob),
        equal=int((side == 0).sum()),
        logloss=scores._mean(-np.log(prob[np.arange(len(prob)), side[known]])),
        brier=scores._mean(((prob - np.eye(3)[side[known]]) ** 2).sum(1)),
    )
    use = rows["mask"][:, 2]
    t75 = scores._binary(rows["mask"][use, 3], old["T75"][ix][use], detailed, True)
    page = dict(
        n=len(ix),
        models=models,
        T0_close_5_to_60=t0,
        T75_first=t75,
        weights=_weights(w, take),
    )
    if detailed:
        page["pairs"] = scores.pairs(rows, {k: v[0][ix] for k, v in f.items()})
    return page


def _support(y, calls, week):
    return all(blocks.counts(x - 0.5, y, week)["supported"] for x in calls)


def _loss(y, u):
    return np.stack((-np.log(np.where(y, u, 1 - u)), (u - y) ** 2), axis=1)


def _weekly(delta, slots, n):
    return np.stack(
        [
            np.bincount(slots, weights=x, minlength=n)
            for x in (np.ones(len(delta)), *delta.T)
        ],
        axis=1,
    )


def _intervals(wt, aggregates):
    # One denominator per group. Keep missing resamples, never redraw.
    values = wt @ aggregates
    den = values[:, 0]
    cv = {}
    for i, name in enumerate(("logloss", "brier"), 1):
        cv[name] = (
            blocks.summary(
                aggregates[:, i].sum() / aggregates[:, 0].sum(), values[:, i] / den
            )
            if den.min() > 0
            else None
        )
    return cv


def _infer(book, f, masks, periods):
    axis = [book["issue"][book["year"] == int(y)] for y in YEARS]
    need(
        (blocks.DRAWS, blocks.SEED, blocks.BLOCK) == (10000, 20261221, 4),
        "BLOCK_PROTOCOL",
    )
    week, slots, wt = pool.stratified(axis)
    known = book["mask"][:, 2]
    truth = book["mask"][known, 3]
    u = {k: q[known, 2] for k, (q, _) in f.items()}
    losses = {k: _loss(truth, v) for k, v in u.items()}
    wk, loc = week[known], slots[known]
    cells = {k: m[known] for k, m in periods.items()}
    pairs = [
        ("regime", "T1"),
        ("regime", "constant"),
        ("regime", "fixed"),
        ("constant", "fixed"),
        ("S", "S0"),
        ("R", "MultiRocket"),
        ("R", "HYDRA"),
    ]
    pairs += [
        ("fixed", k)
        for k in ("TS", "TR", "SR", "T1", "S0", "S", "MultiRocket", "HYDRA", "R")
    ]
    pairs += [(k, "T1") for k in ("S0", "S", "MultiRocket", "HYDRA", "R")]
    contrasts = {}
    for a, b in pairs:
        delta = losses[a] - losses[b]
        current = contrasts[a + "_vs_" + b] = {}
        for label, t in cells.items():
            if "constant" in (a, b) and label in ("pooled", "2022"):
                continue
            support = _support(truth[t], [u[k][t] for k in (a, b)], wk[t])
            current[label] = dict(
                n=int(t.sum()),
                supported=support,
                **_intervals(wt, _weekly(delta[t], loc[t], wt.shape[1])),
            )
    week2, slots2, robust = pool.stratified(axis, draws=DRAWS)
    need(np.array_equal(week2, week) and np.array_equal(slots2, slots), "REPLICATES")
    records, tests = {}, []
    for baseline in PRIMARY:
        windows = ("pooled", *YEARS) if baseline == "T1" else ("active", *YEARS[1:])
        diff = losses["regime"] - losses[baseline]
        for label in windows:
            rows = records[baseline + "_" + label] = {}
            for group, mask in masks.items():
                t = cells[label] & mask[known]
                supported = _support(
                    truth[t], [u[k][t] for k in ("regime", baseline)], wk[t]
                )
                sample = _weekly(diff[t], loc[t], wt.shape[1])
                ci = _intervals(robust, sample) if supported else {}
                rows[group] = dict(n=int(t.sum()), supported=supported, confidence=ci)
                for metric in ("logloss", "brier"):
                    tests.append((baseline, label, group, metric, ci.get(metric)))
    need(DRAWS >= 100_000 and 1 / (DRAWS + 1) <= 0.05 / len(tests), "HOLM_RESOLUTION")
    adjusted = blocks.holm([item["p_worse"] if item else 1.0 for *_, item in tests])
    harm, unresolved = [], 0
    for (arm, period, group, loss, obj), value in zip(tests, adjusted, strict=True):
        if obj is None:
            unresolved += 1
            continue
        obj["holm"] = value
        if value <= 0.05 and obj["point"] > 0:
            harm.append([arm, period, group, loss])
    worst = {}
    for period, page in records.items():
        supported = [
            (v["confidence"]["logloss"]["point"], k)
            for k, v in page.items()
            if v["confidence"].get("logloss")
        ]
        worst[period] = max(supported)[1] if supported else None
    return contrasts, dict(
        family=len(tests),
        unresolved=unresolved,
        harm=harm,
        worst=worst,
        groups=records,
        draws=DRAWS,
        primary_draws=blocks.DRAWS,
        block_weeks=blocks.BLOCK,
        seed=blocks.SEED,
    )


def _context(book, f, wt, take, weeks):
    use = np.flatnonzero(take & book["mask"][:, 2])
    up = book["mask"][use, 3]
    models = {}
    for name, (q, _) in f.items():
        pred = q[use, 2]
        models[name] = dict(
            scores._binary(up, pred, direction=True),
            supported=_support(up, [pred], weeks[use]),
        )
    return dict(
        n=int(take.sum()),
        complete=int((take & book["full"]).sum()),
        models=models,
        weights=_weights(wt, take),
    )


def _decision(windows, contrasts, robust):
    failed, missing, uncertain = [], [], []
    for baseline, period in PRIMARY.items():
        pair = contrasts["regime_vs_" + baseline]
        active = YEARS if baseline == "T1" else YEARS[1:]
        for label in (period, *active):
            if not pair[label]["supported"] or not pair[label]["logloss"]:
                missing.append(baseline + "_" + label)
        if not pair[period]["logloss"] or not pair["2024"]["logloss"]:
            continue
        if pair[period]["logloss"]["hi"] >= 0:
            uncertain.append(baseline + "_adjusted_upper")
        for loss in ("logloss", "brier"):
            if pair[period][loss]["point"] >= 0:
                failed.append(baseline + "_" + period + "_" + loss)
        if pair["2024"]["logloss"]["point"] >= 0 or not any(
            pair[y]["logloss"] and pair[y]["logloss"]["point"] < 0 for y in active[:-1]
        ):
            failed.append(baseline + "_stability")
        for label in (period, "2024"):
            items = windows[label]["models"]
            a, b = items["regime"], items[baseline]

            def limits(x):
                u = x["tasks"]["U"]
                turn = x["followup"]["all"]
                return dict(
                    six_log=x["six"]["logloss"],
                    six_brier=x["six"]["brier"],
                    activity=x["marginals"]["activity"]["brier"],
                    up=-u["correct_up"],
                    down=-u["correct_down"],
                    turns=-turn["caught_reversals"],
                    stay=-turn["kept_continuations"],
                )

            right = limits(b)
            failed.extend(
                baseline + "_" + label + "_" + k
                for k, v in limits(a).items()
                if v > right[k]
            )
            for model in ("regime", baseline):
                if not windows[label]["followup_supported"][model]:
                    missing.append(model + "_" + label + "_followup")
    fixed = contrasts["regime_vs_fixed"]["active"]
    if not fixed["supported"] or not fixed["logloss"]:
        missing.append("regime_vs_fixed_active")
    elif any(fixed[k]["point"] >= 0 for k in ("brier", "logloss")):
        failed.append("regime_vs_fixed_active")
    if robust["harm"]:
        failed.append("holm_harm")
    status = (
        "UAVKLART"
        if missing
        else "AVVIST"
        if failed
        else "UAVKLART"
        if uncertain
        else "PASS"
    )
    return dict(
        status=status,
        failed=failed,
        missing=sorted(set(missing)),
        uncertain=uncertain,
        family_size=2,
        upper_percentile=0.975,
        candidate="regime",
        development_authorized=False,
        independent_confirmation=False,
    )


def evaluate(p, guard, book):
    f, old, masks, weights, costs = _frozen(p, guard, book)
    cols = (
        "issue",
        "year",
        "state",
        "mask",
        "full",
        "recheck",
        "past",
        "valid",
        "mature_ns",
        "first",
        "net",
        "rise",
        "fall",
        "adverse",
    )
    d = {k: book[k][book["year"] >= 2022] for k in cols}
    t, y = d["issue"], d["year"]
    need(
        len(t) == 212508
        and (np.diff(t) > 0).all()
        and len(f) == 13
        and len(masks) == 57,
        "REPORT_SIZE",
    )
    periods = {str(k): y == k for k in (2022, 2023, 2024)}
    periods.update(pooled=masks["all"], active=y >= 2023)
    weeks = (t + 3 * law.DAY) // blocks.WEEK
    monthly = t.astype("datetime64[ns]").astype("datetime64[M]")
    months = {
        str(m): _page(d, f, old, weights, monthly == m, False)
        for m in np.unique(monthly)
    }
    need(
        len(months) == 36 and sum(v["n"] for v in months.values()) == len(t),
        "REPORT_MONTHS",
    )
    windows, contexts = {}, {}
    for label, take in periods.items():
        page = windows[label] = _page(d, f, old, weights, take, True)
        sel = take & d["mask"][:, 2] & (d["recheck"] != 0)
        prior_up = d["recheck"][sel] > 0
        same = d["mask"][sel, 3] == prior_up
        page["followup_supported"] = {
            k: _support(
                same, [np.where(prior_up, q[sel, 2], 1 - q[sel, 2])], weeks[sel]
            )
            for k, (q, _) in f.items()
        }
        contexts[label] = {
            k: _context(d, f, weights, take & mask, weeks) for k, mask in masks.items()
        }
    need(
        windows["pooled"]["T75_first"]["correct"] == 42107
        and windows["pooled"]["T75_first"]["n"] == 82796
        and windows["active"]["models"]["regime"]["six"]["n"] == 135447
        and windows["2022"]["models"]["fixed"]
        == windows["2022"]["models"]["regime"]
        == windows["2022"]["models"]["constant"],
        "REPORT_REFERENCE",
    )
    contrasts, robustness = _infer(d, f, masks, periods)
    return dict(
        outputs={},
        optimizer_updates=0,
        windows=windows,
        months=months,
        contexts=contexts,
        costs=costs,
        contrasts=contrasts,
        robustness=robustness,
        weight_order=["T1", "S", "R"],
        decision=_decision(windows, contrasts, robustness),
    )
