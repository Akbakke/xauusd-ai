"""Locked, paired TRAIN contrasts for one matched trial and its frozen controls."""

import numpy as np

from gx1.audit import native_m5_hybrid_check_v1 as check
from gx1.audit import native_m5_hybrid_comparison_v1 as c

need, scores, blocks = c.need, c.scores, c.blocks
FAMILY = 10
ALPHA = 0.05 / FAMILY
DRAWS = 200_000
METRICS = ("logloss", "brier")
COUNTS = {
    2022: (70881, 67740, 27928),
    2023: (70684, 67600, 26928),
    2024: (70943, 67847, 27940),
}
COLUMNS = (
    "issue",
    "mature_ns",
    "state",
    "mask",
    "past",
    "valid",
    "recheck",
    "first",
    "net",
    "rise",
    "fall",
    "adverse",
)


def protocol(*, family=FAMILY, draws=DRAWS):
    need((family, draws) in ((10, 200000), (16, 400000)), "MATCHED_DESIGN")
    return dict(
        family_size=family,
        upper_percentile=1 - 0.05 / family,
        seed=blocks.SEED,
        block_weeks=blocks.BLOCK,
        primary_draws=blocks.DRAWS,
        draws=draws,
        risk_alpha=0.05 / family,
        max_holm_tests=4 * 57 * 2 * 2,
        support=blocks.protocol()["support"],
        primary="trial minus baseline, conditional first-side logloss. Require the same tests against T1 when distinct.",
        periods="2022-24 and pooled, gate trials 2023-24 and active only. Same three annual draw matrices even when 2022 has zero weight.",
        risk="Joint Holm per trial across both distinct comparators, all periods, 57 strata, U logloss and Brier. Missing tests enter at p=1.",
        pass_rule="Pooled U logloss upper bound and Brier delta strictly below zero. Negative U logloss delta in 2024 and an earlier included year. No worsening of six logloss/Brier, activity Brier, either side, caught reversals or retained continuations for pooled and 2024. No corrected harm.",
    )


def _validate(d, q, groups):
    n = len(d["issue"])
    need(
        d["issue"].dtype == np.int64
        and d["mask"].dtype == bool
        and all(len(d[k]) == n for k in COLUMNS),
        "MATCHED_CLOCK",
    )
    _, use, _ = check.ledger(d)
    need(
        len(groups) == 57
        and "all" in groups
        and all(m.shape == (n,) and m.dtype == bool for m in groups.values())
        and groups["all"].all(),
        "MATCHED_GROUPS",
    )
    for x in q.values():
        need(x.shape == (n, 5) and x.dtype == np.float64, "MATCHED_FORECAST")
        c.law.validate(x, 5)
    y = d["year"]
    need(set(np.unique(y)) == set(COUNTS), "MATCHED_SCOPE")
    for year, expected in COUNTS.items():
        take = y == year
        need(
            (take.sum(), use[take, 0].sum(), use[take, 2].sum()) == expected,
            "MATCHED_AXIS",
        )
        rates = q["prior"][take]
        need(
            (rates == rates[0]).all() and (rates > 0).all() and (rates < 1).all(),
            "MATCHED_PRIOR",
        )


def _bias(truth, x, prior, report):
    """Decompose UP call bias and Brier delta with year-specific priors in pooled rows."""
    if not len(truth):
        return None
    pi, mean, base = map(float, (truth.mean(), x.mean(), prior.mean()))
    call = report["selected_up_fraction"]
    parts = dict(
        prior_error=base - pi, probability_shift=mean - base, threshold=call - mean
    )
    brier = dict(
        mean_error=(mean - pi) ** 2 - (base - pi) ** 2,
        dispersion=float(x.var() - prior.var()),
        covariance=-2 * float((((x - mean) - (prior - base)) * (truth - pi)).mean()),
    )
    need(
        abs(sum(parts.values()) - (call - pi)) < 1e-12
        and abs(sum(brier.values()) + np.square(prior - truth).mean() - report["brier"])
        < 1e-12,
        "MATCHED_BIAS",
    )
    return dict(
        truth=pi,
        prior=base,
        mean_p_up=mean,
        calls=call,
        up_bias=call - pi,
        call_bias_parts=parts,
        brier_minus_prior=brier,
    )


def _page(d, q, take, weeks, detail):
    rows = {k: d[k][take] for k in COLUMNS}
    forecasts = {k: x[take] for k, x in q.items()}
    page = dict(n=len(rows["issue"]), models={})
    if detail:
        page["pairs"] = scores.pairs(rows, forecasts)
        page["followup_supported"] = {}
        page["bias"] = {}
        known = rows["mask"][:, 2]
        page["first_issue_ns"] = int(rows["issue"][0])
        after = rows["mask"][:, 2] & (rows["recheck"] != 0)
        prior_up = rows["recheck"][after] > 0
        same = rows["mask"][after, 3] == prior_up
        follow_weeks = weeks[take][after]
    for name, x in forecasts.items():
        report = scores.report(rows, x, c.law.law(x), forecasts["prior"], detail=detail)
        if detail:
            side = np.where(prior_up, x[after, 2], 1 - x[after, 2])
            page["followup_supported"][name] = c._support(same, [side], follow_weeks)
            page["bias"][name] = _bias(
                rows["mask"][known, 3],
                x[known, 2],
                forecasts["prior"][known, 2],
                report["tasks"]["U"],
            )
            page["models"][name] = report
        else:
            page["models"][name] = dict(
                U=report["tasks"]["U"],
                six=report["six"],
                activity=report["marginals"]["activity"],
                follow=report["followup"]["all"],
            )
    return page


def _bounds(sample, totals, column, primary, *, family=FAMILY):
    # Never replace a missing replicate. Each block replicate uses its own row count.
    if not (sample[:, 0] > 0).all():
        return None
    v = sample[:, column] / sample[:, 0]
    info = blocks.summary(totals[column] / totals[0], v)
    if primary and info:
        info["upper995" if family == FAMILY else "upper_adjusted"] = float(
            np.quantile(v, 1 - 0.05 / family)
        )
    return info


def _intervals(
    axis,
    known,
    periods,
    groups,
    q,
    controls,
    *,
    primary,
    family=FAMILY,
    risk_draws=DRAWS,
):
    """Share clocks, draws and denominators. Multiply at most eight strata at once."""
    draws = blocks.DRAWS if primary else risk_draws
    week, slots, matrix = c.pool.stratified(axis, draws=draws)
    labels = known[:, 2]
    wk, loc = week[labels], slots[labels]
    truth = known[labels, 3]
    u = {k: x[labels, 2] for k, x in q.items() if k != "prior"}
    trial = c._loss(truth, u["trial"])
    delta = np.column_stack([trial - c._loss(truth, u[k]) for k in controls])
    output = {}
    for label, period in periods.items():
        used = period[labels]
        start, stop = int(loc[used].min()), int(loc[used].max()) + 1
        width = stop - start
        target = {k: {} for k in controls}
        pending = []

        def flush():
            if not pending:
                return
            samples = matrix[:, start:stop] @ np.column_stack(
                [row[0] for row in pending]
            )
            parts = np.split(samples, len(pending), axis=1)
            for (stats, rows), sample in zip(pending, parts, strict=True):
                totals = stats.sum(0)
                for i, k in enumerate(controls):
                    if primary or rows[k]["supported"]:
                        rows[k]["confidence"] = {
                            m: _bounds(
                                sample, totals, 1 + 2 * i + j, primary, family=family
                            )
                            for j, m in enumerate(METRICS)
                        }
            pending.clear()

        for group, mask in groups.items():
            use = used & mask[labels]
            supported = {
                k: c._support(truth[use], [v[use]], wk[use]) for k, v in u.items()
            }
            rows = {}
            for key in controls:
                rows[key] = target[key][group] = dict(
                    n=int(use.sum()),
                    supported=supported["trial"] and supported[key],
                    confidence={},
                )
            if primary or any(row["supported"] for row in rows.values()):
                pending.append((c._weekly(delta[use], loc[use] - start, width), rows))
            if len(pending) == 8:
                flush()
        flush()
        for key in controls:
            if primary:
                item = target[key]["all"]
                output.setdefault("trial_vs_" + key, {})[label] = dict(
                    n=item["n"], supported=item["supported"], **item["confidence"]
                )
            else:
                output[key + "_" + label] = target[key]
    return output


def _risk(records, *, family=FAMILY, draws=DRAWS):
    alpha = 0.05 / family
    tests, worst = [], {}
    for page, groups in records.items():
        worst[page] = {}
        for loss in METRICS:
            resolved = []
            for group, row in groups.items():
                value = row["confidence"].get(loss)
                tests.append((page, group, loss, value))
                if value:
                    resolved.append((value["point"], group))
            worst[page][loss] = max(resolved)[1] if resolved else None
    n = len(tests)
    need(
        n <= 4 * 57 * 2 * 2 and 1 / (draws + 1) <= alpha / n, "MATCHED_HOLM_RESOLUTION"
    )
    adjusted = blocks.holm([item["p_worse"] if item else 1.0 for *_, item in tests])
    harm, unresolved = [], 0
    for (page, group, loss, item), value in zip(tests, adjusted, strict=True):
        if item is None:
            unresolved += 1
            continue
        item["holm"] = value
        if value <= alpha and item["point"] > 0:
            harm.append([page, group, loss])
    return dict(
        family=n,
        alpha=alpha,
        draws=draws,
        unresolved=unresolved,
        harm=harm,
        worst=worst,
        groups=records,
    )


def _limits(x):
    u, follow = x["tasks"]["U"], x["followup"]["all"]
    return dict(
        six_log=x["six"]["logloss"],
        six_brier=x["six"]["brier"],
        activity=x["marginals"]["activity"]["brier"],
        up=-u["correct_up"],
        down=-u["correct_down"],
        turns=-follow["caught_reversals"],
        stay=-follow["kept_continuations"],
    )


def _decision(windows, contrasts, risk, controls, active, *, family=FAMILY):
    years = c.YEARS[1:] if active else c.YEARS
    pool = "active" if active else "pooled"

    def verdict(failed, missing, uncertain):
        state = (
            "UAVKLART"
            if missing
            else "AVVIST"
            if failed
            else "UAVKLART"
            if uncertain
            else "PASS"
        )
        return dict(status=state, failed=failed, missing=missing, uncertain=uncertain)

    detail = {}
    for key in controls:
        pair = contrasts["trial_vs_" + key]
        failed, missing, uncertain = [], [], []
        for label in (*years, pool):
            row = pair[label]
            if not row["supported"] or any(not row[m] for m in METRICS):
                missing.append(label)
        for loss in METRICS:
            obj = pair[pool][loss]
            if obj and obj["point"] >= 0:
                failed.append(pool + "_" + loss)
        if (
            pair[pool]["logloss"]
            and pair[pool]["logloss"][
                "upper995" if family == FAMILY else "upper_adjusted"
            ]
            >= 0
        ):
            uncertain.append("adjusted_upper")
        wins = [
            y for y in years if pair[y]["logloss"] and pair[y]["logloss"]["point"] < 0
        ]
        if "2024" not in wins or len(wins) < 2:
            failed.append("stability")
        for label in (pool, "2024"):
            page = windows[label]
            for name in ("trial", key):
                if not page["followup_supported"][name]:
                    missing.append(label + "_" + name + "_followup")
            trial, control = (_limits(page["models"][k]) for k in ("trial", key))
            failed.extend(label + "_" + k for k, v in trial.items() if v > control[k])
        if any(page.startswith(key + "_") for page, _, _ in risk["harm"]):
            failed.append("holm_harm")
        detail[key] = verdict(failed, missing, uncertain)
    combined = verdict(
        *(
            [k + "_" + s for k, r in detail.items() for s in r[test]]
            for test in ("failed", "missing", "uncertain")
        )
    )
    return dict(
        **combined,
        comparators=detail,
        same_as_T1="T1" not in controls,
        eligible_for_followup=combined["status"] == "PASS",
        development_authorized=False,
        independent_confirmation=False,
        family_size=family,
        upper_percentile=1 - 0.05 / family,
    )


def compare(
    book,
    forecasts,
    baseline,
    reference,
    prior,
    groups,
    *,
    active=False,
    family=FAMILY,
    draws=DRAWS,
):
    """Compare aligned 2022-24 TRAIN rows only. The caller authenticates all frozen files."""
    need(
        isinstance(active, bool)
        and (blocks.DRAWS, blocks.SEED, blocks.BLOCK) == (10000, 20261221, 4),
        "MATCHED_PROTOCOL",
    )
    locked = protocol(family=family, draws=draws)
    q = dict(trial=forecasts, baseline=baseline, T1=reference, prior=prior)
    _validate(book, q, groups)
    years, t = book["year"], book["issue"]
    take = years >= (2023 if active else 2022)
    controls = (
        ("baseline",)
        if np.array_equal(baseline[take], reference[take])
        else ("baseline", "T1")
    )
    axis = [t[years == int(y)] for y in c.YEARS]
    periods = {k: years == int(k) for k in (c.YEARS[1:] if active else c.YEARS)}
    periods["active" if active else "pooled"] = take
    weeks = (t + 3 * c.law.DAY) // blocks.WEEK
    month = t.astype("datetime64[ns]").astype("datetime64[M]")
    months = {
        str(m): _page(book, q, month == m, weeks, False) for m in np.unique(month[take])
    }
    need(
        len(months) == (24 if active else 36)
        and sum(p["n"] for p in months.values()) == take.sum(),
        "MATCHED_MONTHS",
    )
    windows = {k: _page(book, q, v, weeks, True) for k, v in periods.items()}
    args = axis, book["mask"], periods
    contrasts = _intervals(
        *args, {"all": groups["all"]}, q, controls, primary=True, family=family
    )
    for key in controls:
        for label, row in contrasts["trial_vs_" + key].items():
            page = windows[label]["models"]
            trial, control = (page[k]["tasks"]["U"] for k in ("trial", key))
            need(
                row["n"] == trial["n"] == control["n"]
                and all(
                    not row[m] or abs(row[m]["point"] - (trial[m] - control[m])) < 1e-12
                    for m in METRICS
                ),
                "MATCHED_PAIRED",
            )
    risk = _risk(
        _intervals(
            *args, groups, q, controls, primary=False, family=family, risk_draws=draws
        ),
        family=family,
        draws=draws,
    )
    return dict(
        protocol=locked,
        active=active,
        windows=windows,
        months=months,
        contrasts=contrasts,
        robustness=risk,
        decision=_decision(windows, contrasts, risk, controls, active, family=family),
    )
