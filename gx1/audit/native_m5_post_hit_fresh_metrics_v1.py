"""Locked conditional first-side comparisons on later chronological TRAIN years."""

import numpy as np

from gx1.audit import native_m5_post_hit_fresh_prefix_v1 as prefix
from gx1.audit import native_m5_post_hit_rolling_readout_v1 as rolling

pool, need = rolling.pool, rolling.need
blocks = pool.blocks
YEARS = pool.WINDOWS[:-1]
ARMS = ("control", "shared")
LOSSES = ("brier", "log_loss")
SIGNS = (("up", 1), ("down", -1))


def arm(gap, up, week, *, strict=False):
    # Earlier campaigns count zero as DOWN. The ordered T75 gate scores zero as a miss.
    call = gap > 0
    support = blocks.counts(gap if strict else np.where(call, 1, -1), up, week)
    report = pool.scored.score.binary(gap, up)
    report.update(support=support, supported=support["supported"])
    if not len(up):
        return report
    report["calls_up"] = report.pop("up_calls")
    prob = blocks.prob(gap)
    down = support["down"]
    if report["ties"] and not strict:
        report["correct"] = support["up"]["correct"] + down["correct"]
        report["accuracy"] = report["correct"] / len(up)
        if down["outcomes"]["n"]:
            report["recall_down"] = down["correct"] / down["outcomes"]["n"]
            if up.any():
                report["balanced"] = (report["recall_up"] + report["recall_down"]) / 2
    reliability = {}
    for sign, p, actual, calls in (("up", prob, up, call), ("down", 1 - prob, ~up, (gap < 0) if strict else ~call)):
        reliability[sign] = dict(
            frequency=float(actual.mean()), mean_probability=float(p.mean()),
            probability_bias=float(p.mean() - actual.mean()),
            call_bias=float(calls.mean() - actual.mean()),
            ece=rolling.calibration(p, actual),
        )
    report.update(ece=reliability["up"]["ece"], reliability=reliability)
    return report


def panel(state, logits, prior, past, week, *, strict=False):
    """Count both touches on complete hours. Score only an unambiguous first side."""
    n = len(state)
    prior = np.broadcast_to(prior, (n,))
    need(
        logits.shape == (n, 2) and np.isfinite(logits).all()
        and state.shape == past.shape == week.shape == (n,)
        and np.isin(state, np.arange(-1, 6)).all() and np.isin(past, (-1, 0, 1)).all()
        and ((prior > 0) & (prior < 1)).all(),
        "FRESH_PANEL",
    )
    counts = np.bincount(state + 1, minlength=7).tolist()
    states = dict(zip(rolling.task.STATES, counts[1:], strict=True))
    occurrence = dict(up=counts[2] + sum(counts[4:]), down=counts[3] + sum(counts[4:]))
    take = (state >= 1) & (state <= 4)
    up = np.isin(state[take], (1, 3))
    x, base, weeks = logits[take], prior[take], week[take]
    arms = {k: arm(g, up, weeks, strict=strict) for k, g in zip(ARMS, x.T, strict=True)}
    reference = dict(
        mean_p_up=float(base.mean()) if len(up) else None,
        brier=float(np.mean((base - up) ** 2)) if len(up) else None,
        log_loss=float(-np.log(np.where(up, base, 1 - base)).mean()) if len(up) else None,
    )
    after = {}
    for sign, value in SIGNS:
        full = state[(past == value) & (state >= 0)]
        opposite = (full == (2 if value == 1 else 1)) | (full >= 3)
        select = past[take] == value
        y, w = up[select], weeks[select]
        actual = {
            k: dict(n=int(m.sum()), weeks=len(np.unique(w[m])))
            for k, m in (("up", y), ("down", ~y))
        }
        after[sign] = dict(
            full=len(full), opposite=int(opposite.sum()), n=len(y), up=int(y.sum()),
            down=int((~y).sum()), outcomes=actual,
            supported=all(v["n"] >= 100 and v["weeks"] >= 8 for v in actual.values()),
            brier={
                k: float(np.mean((blocks.prob(g) - y) ** 2)) if len(y) else None
                for k, g in zip(ARMS, x[select].T, strict=True)
            },
        )
    return dict(
        rows=n, incomplete=counts[0], states=states, occurrence=occurrence,
        n=len(up), up=int(up.sum()), down=int((~up).sum()), after=after,
        supported=all(a["supported"] for a in arms.values()), prior=reference, **arms,
    )


def paired_bounds(state, logits, prior, slots, weights):
    """Resample the same whole weeks for all four differences, retaining fold priors."""
    take = (state >= 1) & (state <= 4)
    up, ids = np.isin(state[take], (1, 3)), slots[take]
    p = prior[take]
    g = logits[take]
    losses = dict(
        brier=np.column_stack((blocks.prob(g), p)) - up[:, None],
        log_loss=np.column_stack((
            np.logaddexp(0.0, np.where(up[:, None], -g, g)),
            -np.log(np.where(up, p, 1 - p)),
        )),
    )
    losses["brier"] **= 2
    width = weights.shape[1]
    count = weights @ np.bincount(ids, minlength=width)
    result = {}
    for key, values in losses.items():
        for name, col in ((key, 0), (key + "_vs_prior", 2)):
            delta = values[:, 1] - values[:, col]
            if not len(delta) or not (count > 0).all():
                result[name] = None
                continue
            totals = np.bincount(ids, weights=delta, minlength=width)
            result[name] = blocks.summary(float(delta.mean()), (weights @ totals) / count)
    return result


def decision(pages, months, bounds, *, later_half=False):
    need(
        set(pages) == set(pool.WINDOWS)
        and set(months) == {f"{year}-{i:02d}" for year in YEARS for i in range(7 if later_half else 1, 13)}
        and set(bounds) == {k + s for k in LOSSES for s in ("", "_vs_prior")},
        "FRESH_WINDOWS",
    )
    checks, missing = {}, []
    primary, monthly_bias = {}, {}
    for year in pool.WINDOWS:
        p = pages[year]["all"]
        trial, control = p["shared"], p["control"]
        if not p["supported"]:
            missing.append(year + "_direction")
        for sign, _ in SIGNS:
            v = p["after"][sign]
            if not v["supported"]:
                missing.append(year + "_after_" + sign)
            elif year in ("pooled", "2024"):
                checks[year + "_after_" + sign] = v["brier"]["shared"] <= v["brier"]["control"]
        if not p["supported"]:
            continue
        primary[year] = all(trial[k] < min(control[k], p["prior"][k]) for k in LOSSES)
        checks[year + "_both"] = min(trial["recall_up"], trial["recall_down"]) > 0
        if year not in ("pooled", "2024"):
            continue
        checks[year + "_losses"] = primary[year]
        for k in ("auc", "balanced"):
            checks[year + "_" + k] = trial[k] > max(0.5, control[k])
        for k in ("recall_up", "recall_down"):
            checks[year + "_" + k] = trial[k] >= control[k]
        checks[year + "_ece"] = trial["ece"] <= control["ece"]
        left, right = (abs(v["up_bias"]) for v in (trial, control))
        checks[year + "_bias"] = left < right if year == "pooled" else left <= right
        subset = [months[k] for k in sorted(months) if year == "pooled" or k.startswith(year)]
        if any(not m["n"] for m in subset):
            missing.append(year + "_monthly")
        else:
            a, b = (sum(abs(m[k]["up_bias"]) for m in subset) / len(subset) for k in ARMS)
            monthly_bias[year] = dict(control=a, shared=b)
            checks[year + "_monthly"] = b < a if year == "pooled" else b <= a
    checks["earlier_losses"] = any(primary.get(y, False) for y in YEARS[:-1])
    for name, interval in bounds.items():
        if interval is None:
            missing.append(name + "_bounds")
        else:
            checks[name + "_upper95"] = interval["upper95"] < 0
    stops = sorted(k for k, ok in checks.items() if not ok)
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "TRAIN_ONLY",
        checks=checks, stops=stops, missing=sorted(missing), monthly_bias=monthly_bias,
    )


def evaluate(arrays, masks, forecasts, targets, moves, priors, *, strict=False, later_half=False):
    need(all(set(x) == set(YEARS) for x in (arrays, masks, forecasts, targets, moves, priors)), "FRESH_YEARS")
    weeks, slots, weights = pool.stratified([arrays[y]["issue"] for y in YEARS])
    pages, months, data = {}, {}, {}
    start = 0
    for y in YEARS:
        issue, z = arrays[y]["issue"], targets[y]
        side = prefix.sides(z)
        state = np.where(z["seen"].all(1), z["state"], -1)
        n = len(issue)
        need(
            state.shape == (n,) and z["seen"].shape == (n, 12)
            and np.array_equal(side >= 0, (state >= 1) & (state <= 4))
            and set(masks[y]) == set(masks[YEARS[0]]) and masks[y]["all"].all()
            and forecasts[y].dtype == np.float64 and np.ndim(priors[y]) == 0,
            "FRESH_MASK:" + y,
        )
        data[y] = state, forecasts[y], np.full(n, priors[y]), moves[y], weeks[start:start + n]
        start += n
        for month, sl in blocks.w._issue_months(issue, int(y)).items():
            if later_half and int(month[-2:]) < 7:
                need(sl.start == sl.stop, "FRESH_HALF_OVERLAP")
                continue
            months[month] = panel(*(v[sl] for v in data[y]), strict=strict)
    pooled = tuple(np.concatenate(col) for col in zip(*data.values(), strict=True))
    for y in pool.WINDOWS:
        fields = pooled if y == "pooled" else data[y]
        pages[y] = {}
        for key in masks[YEARS[0]]:
            take = np.concatenate([masks[j][key] for j in YEARS]) if y == "pooled" else masks[y][key]
            need(take.dtype == bool and take.shape == fields[0].shape, "FRESH_GROUP")
            pages[y][key] = panel(*(v[take] for v in fields), strict=strict)
    # An observed touch can survive censoring. Keep it outside the conditional score.
    for y in YEARS:
        z, report = targets[y], pages[y]["all"]
        full = z["seen"].all(1)
        touches = z["observed"] > 0
        need(
            all(int(touches[full, j].sum()) == report["occurrence"][k] for j, (k, _) in enumerate(SIGNS))
            and sum(v["n"] for k, v in months.items() if k.startswith(y)) == report["n"],
            "FRESH_OCCURRENCE:" + y,
        )
        report["partial_occurrence"] = dict(zip(("up", "down"), touches[~full].sum(0).tolist(), strict=True))
        order = ("unknown", "neither", "up_only", "down_only", "up_down", "down_up", "ambiguous")
        report["running_legs"] = dict(zip(order, np.bincount(z["order"][full] + 1, minlength=7).tolist(), strict=True))
    all_rows = pages["pooled"]["all"]
    for field in ("partial_occurrence", "running_legs"):
        all_rows[field] = {
            k: sum(pages[y]["all"][field][k] for y in YEARS) for k in pages[YEARS[0]]["all"][field]
        }
    bounds = paired_bounds(*pooled[:3], slots, weights)
    for loss in LOSSES:
        for name, ref in ((loss, "control"), (loss + "_vs_prior", "prior")):
            if bounds[name] is not None:
                point = all_rows["shared"][loss] - all_rows[ref][loss]
                need(abs(bounds[name]["point"] - point) < 1e-11, "FRESH_LOSS_PARITY")
    return dict(pages=pages, months=months, bounds=bounds, decision=decision(pages, months, bounds, later_half=later_half))
