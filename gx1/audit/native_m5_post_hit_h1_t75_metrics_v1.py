"""Frozen paired touch probabilities and signed first-side rankings on later TRAIN."""

import numpy as np

from gx1.audit import native_m5_post_hit_fresh_metrics_v1 as fresh


pool, blocks, need = fresh.pool, fresh.blocks, fresh.need
YEARS, ARMS, SIDES = fresh.YEARS, fresh.ARMS, ("up", "down")
PRIMARY = ("up", "down", "up_vs_prior", "down_vs_prior", "symmetric", "direction_vs_control")


def mean(x):
    return float(x.mean()) if len(x) else None


def ranking(gap, up, week):
    """Zero is a missed call. AUC gives equal scores half credit."""
    support = blocks.counts(gap, up, week)
    correct = support["up"]["correct"] + support["down"]["correct"]
    ru = mean(gap[up] > 0)
    rd = mean(gap[~up] < 0)
    return dict(
        n=len(up),
        up=int(up.sum()),
        up_calls=int((gap > 0).sum()),
        ties=int((gap == 0).sum()),
        correct=correct,
        accuracy=correct / len(up) if len(up) else None,
        up_bias=float((gap > 0).mean() - up.mean()) if len(up) else None,
        auc=blocks.w.side_metrics.exact_auc(gap, up),
        recall_up=ru,
        recall_down=rd,
        balanced=(ru + rd) / 2 if ru is not None and rd is not None else None,
        mean_gap_up=mean(gap[up]),
        mean_gap_down=mean(gap[~up]),
        support=support,
        supported=support["supported"],
    )


def terms(state, logits, prior):
    """All arrays here are complete windows. No normalization across sides."""
    y = np.column_stack([np.isin(state, fresh.rolling.EVENTS[k][0]) for k in SIDES])
    p = blocks.prob(logits)
    error = p - y[:, None, :]
    loss = error**2
    base = (prior - y) ** 2
    symmetric = ((p.mean(2, keepdims=True) - y[:, None, :]) ** 2).mean(2)
    direction = loss.mean(2) - symmetric
    half = (p[:, :, 0] - p[:, :, 1]) / 2
    aligned = half * (y[:, 0].astype(float) - y[:, 1])[:, None]
    need(np.allclose(direction, half**2 - aligned, rtol=0, atol=1e-14), "T75_DIRECTION")
    delta = np.column_stack(
        (
            loss[:, 1] - loss[:, 0],
            loss[:, 1] - base,
            direction[:, 1],
            direction[:, 1] - direction[:, 0],
        )
    )
    return y, p, loss, base, symmetric, direction, delta


def panel(state, logits, prior, past, week):
    rows = len(state)
    prior = np.broadcast_to(prior, (rows, 2))
    need(
        logits.dtype == np.float64
        and logits.shape == (rows, 2, 2)
        and np.isfinite(logits).all()
        and state.shape == past.shape == week.shape == (rows,)
        and np.isin(state, np.arange(-1, 6)).all()
        and np.isin(past, (-1, 0, 1)).all()
        and ((prior > 0) & (prior < 1)).all(),
        "T75_PANEL",
    )
    full = state >= 0
    state, logits, past, week = (x[full] for x in (state, logits, past, week))
    y, p, loss, base, symmetric, direction, delta = terms(state, logits, prior[full])
    first = (state >= 1) & (state <= 4)
    exclusive = (state == 1) | (state == 2)
    up = (state == 1) | (state == 3)
    arms = {}
    for j, arm in enumerate(ARMS):
        gap = p[:, j, 0] - p[:, j, 1]
        item = arms[arm] = ranking(gap[first], up[first], week[first])
        item["exclusive"] = ranking(gap[exclusive], up[exclusive], week[exclusive])
        error = p[:, j] - y
        item.update(
            mean_brier=mean(loss[:, j]),
            symmetric_brier=mean(symmetric[:, j]),
            direction=mean(direction[:, j]),
            activity=mean(error.mean(1) ** 2),
            direction_error=mean(((error[:, 0] - error[:, 1]) / 2) ** 2),
            marginal={},
        )
        for i, side in enumerate(SIDES):
            prob, actual, g = p[:, j, i], y[:, i], logits[:, j, i]
            item["marginal"][side] = dict(
                frequency=mean(actual),
                mean_probability=mean(prob),
                probability_bias=mean(error[:, i]),
                brier=mean(loss[:, j, i]),
                log_loss=mean(np.logaddexp(0.0, np.where(actual, -g, g))),
                ece=fresh.rolling.calibration(prob, actual) if len(actual) else None,
            )
    after = {}
    for i, (side, sign) in enumerate(fresh.SIGNS):
        take = past == sign
        opposite = y[:, 1 - i]
        outcomes = {
            key: dict(n=int(mask.sum()), weeks=len(np.unique(week[mask])))
            for key, mask in (("present", take & opposite), ("absent", take & ~opposite))
        }
        after[side] = dict(
            full=int(take.sum()),
            opposite=outcomes["present"]["n"],
            n=int((take & first).sum()),
            up=int((take & up).sum()),
            down=int((take & first & ~up).sum()),
            outcomes=outcomes,
            supported=all(v["n"] >= 100 and v["weeks"] >= 8 for v in outcomes.values()),
            brier={k: mean(loss[take, j, 1 - i]) for j, k in enumerate(ARMS)},
        )
    counts = np.bincount(state, minlength=6).tolist()
    return dict(
        rows=rows,
        incomplete=rows - len(state),
        n=int(first.sum()),
        up=int(up.sum()),
        down=int((first & ~up).sum()),
        states=dict(zip(fresh.rolling.task.STATES, counts, strict=True)),
        occurrence=dict(zip(SIDES, y.sum(0).tolist(), strict=True)),
        prior={key: mean(base[:, i]) for i, key in enumerate(SIDES)},
        delta=dict(zip(PRIMARY, map(mean, delta.T), strict=True)),
        after=after,
        supported=all(v["supported"] for v in arms.values()),
        **arms,
    )


def paired_bounds(state, logits, prior, slots, weights):
    """Use the same four-week blocks and year-specific priors in all six differences."""
    full = state >= 0
    ids = slots[full]
    delta = terms(state[full], logits[full], prior[full])[-1]
    width = weights.shape[1]
    count = weights @ np.bincount(ids, minlength=width)
    if not len(ids) or not (count > 0).all():
        return dict.fromkeys(PRIMARY)
    totals = np.column_stack([np.bincount(ids, weights=d, minlength=width) for d in delta.T])
    draws = (weights @ totals) / count[:, None]
    return {
        k: blocks.summary(mean(d), sample, test=False)
        for k, d, sample in zip(PRIMARY, delta.T, draws.T, strict=True)
    }


def decision(pages, months, bounds):
    need(
        set(pages) == set(pool.WINDOWS)
        and set(months) == {f"{year}-{m:02d}" for year in YEARS for m in range(1, 13)}
        and set(bounds) == set(PRIMARY),
        "T75_WINDOWS",
    )
    checks, missing, monthly_bias = {}, [], {}
    for year in pool.WINDOWS:
        page = pages[year]["all"]
        gate = year in ("pooled", "2024")
        for side in SIDES:
            after = page["after"][side]
            key = year + "_after_" + side
            if not after["supported"]:
                missing.append(key)
            elif gate:
                checks[key] = after["brier"]["shared"] <= after["brier"]["control"]
        if not page["supported"]:
            missing.append(year + "_direction")
            continue
        a, b = (page[k] for k in ARMS)
        checks[year + "_both"] = min(b["recall_up"], b["recall_down"]) > 0
        if not gate:
            continue
        for key in PRIMARY:
            checks[year + "_" + key] = page["delta"][key] < 0
        for k in ("auc", "balanced"):
            checks[year + "_" + k] = b[k] > max(0.5, a[k])
        for side in SIDES:
            key = "recall_" + side
            checks[year + "_" + key] = b[key] >= a[key]
            checks[year + "_ece_" + side] = b["marginal"][side]["ece"] <= a["marginal"][side]["ece"]
        left, right = abs(a["up_bias"]), abs(b["up_bias"])
        checks[year + "_bias"] = right < left if year == "pooled" else right <= left
        subset = [months[k] for k in sorted(months) if year == "pooled" or k.startswith(year)]
        if any(not m["n"] for m in subset):
            missing.append(year + "_monthly")
        else:
            x, z = (sum(abs(m[k]["up_bias"]) for m in subset) / len(subset) for k in ARMS)
            monthly_bias[year] = dict(control=x, shared=z)
            checks[year + "_monthly"] = z < x if year == "pooled" else z <= x
    for k in PRIMARY:
        checks["earlier_" + k] = any(
            pages[y]["all"]["delta"][k] is not None and pages[y]["all"]["delta"][k] < 0 for y in YEARS[:-1]
        )
        if bounds[k] is None:
            missing.append(k + "_bounds")
        else:
            checks[k + "_upper95"] = bounds[k]["upper95"] < 0
    stops = sorted(k for k, ok in checks.items() if not ok)
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "TRAIN_ONLY",
        checks=checks,
        stops=stops,
        missing=sorted(missing),
        monthly_bias=monthly_bias,
    )


def evaluate(arrays, masks, forecasts, targets, moves, priors):
    need(all(set(x) == set(YEARS) for x in (arrays, masks, forecasts, targets, moves, priors)), "T75_YEARS")
    weeks, slots, weights = pool.stratified([arrays[y]["issue"] for y in YEARS])
    pages, months, data = {}, {}, {}
    start = 0
    for y in YEARS:
        issue, z = arrays[y]["issue"], targets[y]
        n = len(issue)
        side = fresh.prefix.sides(z)
        state = np.where(z["seen"].all(1), z["state"], -1)
        need(
            state.shape == (n,)
            and z["seen"].shape == (n, 12)
            and np.array_equal(side >= 0, (state >= 1) & (state <= 4))
            and set(masks[y]) == set(masks[YEARS[0]])
            and masks[y]["all"].all()
            and np.shape(priors[y]) == (2,)
            and forecasts[y].shape == (n, 2, 2)
            and moves[y].shape == (n,),
            "T75_MASK:" + y,
        )
        data[y] = state, forecasts[y], np.broadcast_to(priors[y], (n, 2)), moves[y], weeks[start : start + n]
        start += n
        for month, sl in blocks.w._issue_months(issue, int(y)).items():
            months[month] = panel(*(v[sl] for v in data[y]))
    pooled = tuple(np.concatenate(col) for col in zip(*data.values(), strict=True))
    for y in pool.WINDOWS:
        fields = pooled if y == "pooled" else data[y]
        pages[y] = {}
        for k in masks[YEARS[0]]:
            take = np.concatenate([masks[j][k] for j in YEARS]) if y == "pooled" else masks[y][k]
            need(take.dtype == bool and take.shape == fields[0].shape, "T75_GROUP")
            pages[y][k] = panel(*(v[take] for v in fields))
    bounds = paired_bounds(*pooled[:3], slots, weights)
    report = pages["pooled"]["all"]
    if sum(report["states"].values()):
        a, b = (report[k] for k in ARMS)
        ctl, trial = (np.array([arm["marginal"][s]["brier"] for s in SIDES]) for arm in (a, b))
        prior = np.array([report["prior"][s] for s in SIDES])
        expected = (
            *trial - ctl,
            *trial - prior,
            b["mean_brier"] - b["symmetric_brier"],
            b["direction"] - a["direction"],
        )
        for k, value in zip(PRIMARY, expected, strict=True):
            need(
                abs(value - report["delta"][k]) < 1e-12
                and (bounds[k] is None or abs(bounds[k]["point"] - value) < 1e-12),
                "T75_PAIRED",
            )
    return dict(pages=pages, months=months, bounds=bounds, decision=decision(pages, months, bounds))


def start_verdict(pages):
    """Additional matched tests. The full T75 gates still apply to the new pair."""
    need(set(pages) == set(pool.WINDOWS), "T75_START_WINDOWS")
    checks, missing = {}, []
    for year in pool.WINDOWS:
        page = pages[year]
        old, control, shared = (page[k] for k in ("previous", *ARMS))
        if page["accuracy_delta"] is None:
            missing.append(year + "_uncertainty")
        if not page["up"] or not page["down"]:
            missing.append(year + "_direction")
            continue
        if year not in ("pooled", "2024"):
            continue
        # Identical denominators. Exact counts keep mirrored call gaps tied.
        checks[year + "_bias"] = abs(shared["up_calls"] - page["up"]) < abs(old["up_calls"] - page["up"])
        checks[year + "_accuracy"] = shared["accuracy"] > old["accuracy"]
        checks[year + "_balanced"] = shared["balanced"] > old["balanced"]
        checks[year + "_control_accuracy"] = shared["accuracy"] > control["accuracy"]
    stops = sorted(k for k, ok in checks.items() if not ok)
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "TRAIN_ONLY",
        checks=checks,
        stops=stops,
        missing=sorted(missing),
    )


def compare_starts(arrays, logits, targets, previous):
    """Pair final calls with the original issued shared logits, including ties as misses."""
    need(all(set(x) == set(YEARS) for x in (arrays, logits, targets, previous)), "T75_START_YEARS")
    issues = [arrays[y]["issue"] for y in YEARS]
    weeks, slots, weights = pool.stratified(issues)
    rows, data, pages = {}, {}, {}
    start = 0
    for year, issue in zip(YEARS, issues, strict=True):
        n = rows[year] = len(issue)
        old, new, z = previous[year], logits[year], targets[year]
        need(
            old.dtype == new.dtype == np.float64
            and old.shape == (n, 2)
            and new.shape == (n, 2, 2)
            and np.isfinite(old).all()
            and np.isfinite(new).all()
            and z["seen"].shape == (n, 12)
            and z["first"].shape == (n, 2)
            and z["state"].shape == (n,),
            "T75_START_AXIS:" + year,
        )
        side = fresh.prefix.sides(z)
        use = side >= 0
        p = blocks.prob(np.concatenate((old[use, None, :], new[use]), axis=1))
        sl = slice(start, start + n)
        data[year] = side[use] == 1, p[:, :, 0] - p[:, :, 1], weeks[sl][use], slots[sl][use]
        start += n
    rows["pooled"] = start
    data["pooled"] = tuple(np.concatenate(col) for col in zip(*data.values(), strict=True))
    width = weights.shape[1]
    for year, (up, gaps, week, ids) in data.items():
        arms = {k: ranking(g, up, week) for k, g in zip(("previous", *ARMS), gaps.T, strict=True)}
        hit = np.sign(gaps) == np.where(up[:, None], 1, -1)
        change = hit[:, 2].astype(np.int8) - hit[:, 0]
        won, lost = int((change > 0).sum()), int((change < 0).sum())
        need(won - lost == arms["shared"]["correct"] - arms["previous"]["correct"], "T75_START_PAIRS")
        # All issues define the calendar. Only unique firsts contribute to either score.
        count = weights @ np.bincount(ids, minlength=width)
        interval = None
        if len(up) and (count > 0).all():
            totals = np.bincount(ids, weights=change, minlength=width)
            interval = blocks.summary(mean(change), (weights @ totals) / count, test=False)
        pages[year] = dict(
            rows=rows[year],
            n=len(up),
            up=int(up.sum()),
            down=int((~up).sum()),
            won=won,
            lost=lost,
            accuracy_delta=interval,
            **arms,
        )
    return dict(pages=pages, **start_verdict(pages))
