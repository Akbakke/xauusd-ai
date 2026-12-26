"""Post-issuance T75 audit. No model access, fitting or selection."""

import numpy as np
from gx1.audit import native_m5_volatility_v1 as j
from gx1.audit import native_m5_volatility_check_v1 as check

ex, m, need = j.ex, j.m, j.need
c, matched, scores = j.mx.old, j.mx.scores, j.mx.old.scores
METRICS = ("logloss", "brier")


def _load(p, guard, book):
    isolated, raw, groups, samples = [], [], [], []
    for fold in c.pool.FOLDS:
        y = fold.YEAR
        fit, later = ex.origin(book, y)

        def previous(name):
            return ex.read_previous(p, guard, name, y, book, fit, later)

        base = previous("hyt1")
        prior = np.broadcast_to(m.prior(book["state"][fit]), base["q"].shape)
        need(np.array_equal(prior, base["base"]), "VOL_PRIOR")
        q = dict(T1=base["q"], prior=prior)
        q["half"] = base["q"].copy()
        q["half"][:, 2] = 0.5 + 0.5 * (base["q"][:, 2] - 0.5)
        r = {}
        sample = np.zeros(len(later), bool)
        sample[j.prior_report.sample(len(later))] = True
        samples.append(sample)
        whole = previous("vwhole")
        for role, arms in j.ARMS.items():
            data = whole if role == "vwhole" else previous(role)
            need(
                np.array_equal(base["q"], data["control"])
                and np.array_equal(sample, data["discovery"])
                and all(
                    np.array_equal(whole[k], data[k])
                    for k in ("week_rows", "week_issue")
                ),
                "VOL_PAIRED",
            )
            for k in arms:
                lag = k if role == "vwhole" else "week"
                need(
                    np.all(
                        data[lag + "_issue"] + j.LAGS[lag] * j.routes.HOUR
                        <= data["issue"]
                    )
                    and np.all(data[lag + "_rows"] < data["rows"]),
                    "VOL_ASOF",
                )
                r[k], q[k] = data[k + "_raw"], data[k + "_q"]
                need(
                    np.array_equal(q[k], j.isolate(base["q"], r[k]))
                    and np.array_equal(m.law(r[k]), data[k + "_raw_p"])
                    and np.array_equal(m.law(q[k]), data[k + "_p"]),
                    "VOL_SEALED",
                )
        isolated.append(q)
        raw.append(r)
        key = fold.FILES[0]
        v = ex.a.load_named(p["inputs"][key], guard, p["headers"][key])
        ex.compare_keys(book, later, v)
        cut = c._receipt(p, fold.PLAN)
        masks = dict(c.blocks.masks(v, cut["cuts"], cut["limits"]))
        masks.update(c._regimes(book["regime"][later]))
        groups.append(masks)

    def join(rows):
        need(all(d.keys() == rows[0].keys() for d in rows), "VOL_JOIN")
        return {k: np.concatenate([v[k] for v in rows]) for k in rows[0]}

    return join(isolated), join(raw), join(groups), np.concatenate(samples)


def _interval(delta, take, slots, matrix):
    a = c._weekly(delta[take], slots[take], matrix.shape[1])
    sample = matrix @ a
    need((sample[:, 0] > 0).all(), "VOL_DRAW")
    q = np.quantile(
        sample[:, 1:] / sample[:, 0, None], [0.025, 0.975, 1 - 0.05 / j.FAMILY], axis=0
    )
    return {
        name: dict(
            point=float(a[:, i + 1].sum() / a[:, 0].sum()),
            lo=float(lo),
            hi=float(hi),
            upper_adjusted=float(hi_adj),
        )
        for i, (name, (lo, hi, hi_adj)) in enumerate(zip(METRICS, q.T, strict=True))
    }


def summary(d, q, raw, samples, periods, axis):
    week, slots, matrix = c.pool.stratified(axis, draws=j.DRAWS)
    use = d["mask"]
    up, active = use[:, 3], use[:, 1]
    losses = {k: c._loss(up, x[:, 2]) for k, x in q.items()}
    out = {}
    for a, b in j.PAIRS:
        pair = out[a + "_vs_" + b] = {}
        delta = losses[a] - losses[b]
        for name, take in samples.items():
            rows = pair[name] = {}
            for label, period in periods.items():
                keep = take & period & use[:, 2]
                supported = c._support(
                    up[keep], [q[k][keep, 2] for k in (a, b)], week[keep]
                )
                rows[label] = dict(
                    n=int(keep.sum()),
                    supported=supported,
                    **_interval(delta, keep, slots, matrix),
                )
    a0 = c._loss(active, q["T1"][:, 0])
    activity = {
        k: {
            label: _interval(
                c._loss(active, x[:, 0]) - a0, mask & use[:, 0], slots, matrix
            )
            for label, mask in periods.items()
        }
        for k, x in raw.items()
    }
    return out, activity, week


def _replicate(p, comp, q, d, sample):
    old = p["discovery_reference"]
    row = comp["week_vs_T1"]["discovery"]
    shift = abs(q["T1"][sample, 2] - q["week"][sample, 2])
    need(
        old["n"] == row["pooled"]["n"] == 9548
        and old["changed"] == (shift > 1e-12).sum()
        and abs(shift.mean() - old["mean_abs"]) < 1e-12
        and abs(row["pooled"]["logloss"]["point"] - old["delta_log"]) < 1e-12
        and abs(row["pooled"]["brier"]["point"] - old["delta_brier"]) < 1e-12
        and all(
            abs(row[k]["logloss"]["point"] - v) < 1e-12
            for k, v in old["annual"].items()
        ),
        "VOL_REPLICATE",
    )
    # Check overlap between actual future M5 intervals. A one-hour offset shares no future candle.
    u = d["mask"][:, 2]
    t = d["issue"][u & ~sample]
    s = d["issue"][u & sample]
    common = np.searchsorted(s, t + j.routes.HOUR, side="left") > np.searchsorted(
        s, t - j.routes.HOUR, side="right"
    )
    return dict(
        reproduced=True,
        reference=old,
        other=len(t),
        other_shares_label_bar=int(common.sum()),
    )


def explain(y, a, b):
    # Delta Brier = change in squared mean error + variance - 2 covariance.
    delta = c._loss(y, a) - c._loss(y, b)
    mean = (a.mean() - y.mean()) ** 2 - (b.mean() - y.mean()) ** 2
    var = a.var() - b.var()
    cov = -2 * ((a - b) * (y - y.mean())).mean()
    need(abs(mean + var + cov - delta[:, 1].mean()) < 1e-12, "VOL_BRIER_EXACT")
    changed = np.sign(a - 0.5) != np.sign(b - 0.5)

    def correct(v):
        return np.where(y, v > 0.5, v < 0.5)

    fixed = correct(a) & ~correct(b)
    lost = ~correct(a) & correct(b)
    return dict(
        n=len(y),
        changed_probability=int((abs(a - b) > 1e-12).sum()),
        mean_abs_change=float(abs(a - b).mean()),
        mean_confidence=float(abs(a - 0.5).mean()),
        control_confidence=float(abs(b - 0.5).mean()),
        brier_mean=float(mean),
        brier_dispersion=float(var),
        brier_covariance=float(cov),
        switched=int(changed.sum()),
        fixed=int(fixed.sum()),
        lost=int(lost.sum()),
        log_switched=float(delta[changed, 0].sum() / len(y)),
        log_retained=float(delta[~changed, 0].sum() / len(y)),
    )


def _mechanism(d, q, raw, periods):
    truth, use = m.labels(d["state"])
    out = {}
    for label, take in periods.items():
        full = take & use[:, 0]
        u = take & use[:, 2]
        result = out[label] = {}
        for k, x in q.items():
            if k == "T1":
                continue
            result[k] = explain(truth[u, 2], x[u, 2], q["T1"][u, 2])
            if k not in raw:
                continue
            v = raw[k]
            # Factor the change in joint log score by task, weighting every complete hour once.
            contributions = {}
            for i, key in enumerate(m.HEADS):
                chosen = take & use[:, i]
                y = truth[chosen, i]
                alt = c._loss(y, v[chosen, i])
                base = c._loss(y, q["T1"][chosen, i])
                contributions[key] = float((alt[:, 0] - base[:, 0]).sum() / full.sum())

            def six(z):
                return scores._six(d["state"][full], m.law(z[full]))

            joint = six(v)
            need(
                abs(
                    joint["logloss"]
                    - six(q["T1"])["logloss"]
                    - sum(contributions.values())
                )
                < 1e-12,
                "VOL_RAW_CHAIN",
            )
            result[k].update(
                raw_six=joint,
                raw_contributions=contributions,
                raw_activity=scores._binary(truth[full, 0], v[full, 0], True),
            )
    return out


def _assessment(d, q, groups, periods, axis, windows, comp):
    records = {}
    for control in ("T1", "half"):
        values = {"trial": q["week"], control: q[control]}
        groups_by_year = matched._intervals(
            axis,
            d["mask"],
            periods,
            groups,
            values,
            (control,),
            primary=False,
            family=j.FAMILY,
            risk_draws=j.RISK_DRAWS,
        )
        records[control] = matched._risk(
            groups_by_year, family=j.FAMILY, draws=j.RISK_DRAWS
        )
    harm = [case for r in records.values() for case in r["harm"]]
    decisions = {}
    for sample in ("full", "other"):
        # Alias the primary for the shared project gate without modifying stored pages.
        pages = {}
        for label, v in windows[sample].items():
            pages[label] = {
                key: dict(v[key], trial=v[key]["week"])
                for key in ("models", "followup_supported")
            }
        contrasts = {
            "trial_vs_" + k: comp["week_vs_" + k][sample] for k in ("T1", "half")
        }
        decisions[sample] = matched._decision(
            pages, contrasts, dict(harm=harm), ("T1", "half"), False, family=j.FAMILY
        )
    states = [row["status"] for row in decisions.values()]
    verdict = (
        "AVVIST"
        if "AVVIST" in states
        else "PASS"
        if states == ["PASS"] * 2
        else "UAVKLART"
    )
    return dict(
        status="VERIFIED",
        candidate=verdict,
        checks=decisions,
        development_authorized=False,
        selection=False,
    ), records


def collect(p, guard):
    book = ex.a.load_named(p["inputs"][ex.data.FILE], guard, ex.data.KEYS)
    d = {k: v[book["year"] >= 2022] for k, v in book.items() if k not in ex.data.WARMUP}
    q, raw, groups, discovery = _load(p, guard, book)
    matched._validate(d, q, groups)
    prior = q.pop("prior")
    axis = [d["issue"][d["year"] == y] for y in ex.COUNTS]
    periods = {str(y): d["year"] == y for y in ex.COUNTS}
    periods["pooled"] = d["year"] >= 2022
    samples = dict(full=periods["pooled"], other=~discovery, discovery=discovery)
    comp, activity, week = summary(d, q, raw, samples, periods, axis)
    repro = _replicate(p, comp, q, d, discovery)
    verified = check.verify(
        d, q, discovery, j.PAIRS, comp, family=j.FAMILY, draws=j.DRAWS
    )
    need(verified["support"] == j.EXPECTED, "VOL_RECONCILE")
    print("U-only comparisons verified", verified, flush=True)
    views = dict(q, prior=prior)
    windows = {
        k: {
            label: matched._page(d, views, mask & take, week, True)
            for label, take in periods.items()
        }
        for k, mask in samples.items()
    }
    for a, b in j.PAIRS:
        for k, sample in windows.items():
            for label, page in sample.items():
                rows = page["models"]
                diff = comp[a + "_vs_" + b][k][label]
                for metric in METRICS:
                    need(
                        abs(
                            rows[a]["tasks"]["U"][metric]
                            - rows[b]["tasks"]["U"][metric]
                            - diff[metric]["point"]
                        )
                        < 1e-12,
                        "VOL_PAGE",
                    )
    month = d["issue"].astype("datetime64[ns]").astype("datetime64[M]")
    months = {
        str(x): matched._page(d, views, month == x, week, False)
        for x in np.unique(month)
    }
    need(
        len(months) == 36 and sum(w["n"] for w in months.values()) == 212508,
        "VOL_MONTHS",
    )
    decision, risk = _assessment(d, q, groups, periods, axis, windows, comp)
    return dict(
        outputs={},
        optimizer_updates=0,
        decision=decision,
        independent=verified,
        discovery=repro,
        comparisons=comp,
        raw_activity_delta=activity,
        windows=windows,
        months=months,
        support=verified["support"],
        groups=risk,
        mechanism=_mechanism(d, q, raw, periods),
    )
