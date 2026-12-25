"""Audit all matched forecasts with the single frozen GX1 hour ledger."""

import numpy as np

from gx1.audit import native_m5_hybrid_matched_v1 as j

ex, m, need, old, control = j.ex, j.m, j.need, j.old, j.control
GATES = ("hyconst", "hyregime", "mxgate")


def _group_stats(w, effective, take):
    def stat(x):
        v = x[take]
        return dict(
            mean=v.mean(0).tolist(),
            sd=v.std(0).tolist(),
            max=v.max(0).tolist(),
            dominant=(v > 0.95).sum(0).tolist(),
        )

    return (
        dict(n=int(take.sum()), weights=stat(w), direction=stat(effective))
        if take.any()
        else dict(n=0)
    )


def effective_weights(w, stack, mix):
    # Directional shares must be renormalized by each model's unambiguous mass.
    mass = stack[:, :, 1:5].sum(2)
    weights = w * mass
    need((mass > m.EPS).all() and (weights.sum(1) > m.EPS).all(), "MX_MASS")
    effective = weights / weights.sum(1, keepdims=True)
    u = (stack[:, :, 1] + stack[:, :, 3]) / mass
    need(np.max(abs((effective * u).sum(1) - mix[:, 2])) < 1e-12, "MX_GATE_LAW")
    return effective


def _gate_report(q, w, d, groups):
    stack = np.stack([m.law(q[k]) for k in ex.ARMS], axis=1)
    month = d["issue"].astype("datetime64[ns]").astype("datetime64[M]")
    active = d["year"] >= 2023
    names = [f"{k}_{v}" for k in j.GATE_LEVELS for v in j.VOL]
    cells = dict(zip(names, j.cells(d["regime"]).T.astype(bool), strict=True))
    periods = {str(y): d["year"] == y for y in ex.COUNTS}
    periods.update(active=active)
    out = {}
    for k in GATES:
        wt = w[k]
        eff = effective_weights(wt, stack, q[k])

        def stats(take):
            return _group_stats(wt, eff, take)

        rep = dict(
            months={str(x): stats(month == x) for x in np.unique(month)}, periods={}
        )
        for period, take in periods.items():
            cmp = (q[k][:, 2] - 0.5) * (q["hyconst"][:, 2] - 0.5) < 0
            rep["periods"][period] = dict(
                all=stats(take),
                groups={label: stats(take & v) for label, v in groups.items()},
                cells={label: stats(take & v) for label, v in cells.items()},
                changed_vs_const=int((take & cmp).sum()),
                changed_known=int((take & cmp & d["mask"][:, 2]).sum()),
            )
        out[k] = rep
    return out


def _load(p, guard, book):
    scores, weights, groups = {}, {}, {}
    for fold in old.pool.FOLDS:
        y = fold.YEAR
        fit, later = ex.origin(book, y)
        base = np.broadcast_to(m.prior(book["state"][fit]), (len(later), 5))
        scores.setdefault("prior", []).append(base)
        stack = []
        for k in (*ex.ARMS, *(key for key in j.REPORT if key not in ex.ARMS)):
            v = ex.read_previous(p, guard, k, y, book, fit, later)
            need(np.array_equal(v["base"], base), "MX_PRIORED")
            scores.setdefault(k, []).append(v["q"])
            if k in ex.ARMS:
                stack.append(v["p"])
            if k not in GATES:
                continue
            wt = v["weights"]
            need(
                np.array_equal(m.combine(np.stack(stack, axis=1), wt), v["p"])
                and np.all(v["component_fit_ns"] == book["issue"][fit[-1]])
                and not v["reserve"].any(),
                "MX_GATE_REPLAY",
            )
            if y == 2022:
                need((wt == 1 / 3).all(), "MX_START")
            else:
                name = (j.boot.MATCHED if k in j.boot.MATCHED else j.boot.HYBRID)[k]
                row = old._receipt(p, ex.h.EVIDENCE / name / "RESULT.json")["years"][
                    str(y)
                ]
                trace = row["trace"]
                history = fit[book["year"][fit] >= 2022]
                reg = book["regime"][later]
                if k == "mxgate":
                    reg = j.cells(reg)
                need(
                    trace["last"] == book["issue"][history[-1]]
                    and trace["n"] == int(book["mask"][history, 2].sum())
                    and np.array_equal(wt, m.weights(j.extract(v, "gate_"), reg)),
                    "MX_WEIGHTS",
                )
            weights.setdefault(k, []).append(wt)
        (key,) = fold.FILES
        raw = ex.a.load_named(p["inputs"][key], guard, p["headers"][key])
        ex.compare_keys(book, later, raw)
        cut = old._receipt(p, fold.PLAN)
        masks = dict(old.blocks.masks(raw, cut["cuts"], cut["limits"]))
        masks.update(old._regimes(book["regime"][later]))
        for label, mask in masks.items():
            groups.setdefault(label, []).append(mask)

    def merge(rows):
        return {k: np.concatenate(parts) for k, parts in rows.items()}

    return merge(scores), merge(weights), merge(groups)


def _audit(q, d, ledger, result, a, b):
    s, use, truth = ledger
    period = "active" if a == "mxgate" else "pooled"
    sel = d["year"] >= (2023 if a == "mxgate" else 2022)
    data = result["windows"][period]["models"]
    errors = {}
    for key, model in dict(trial=a, baseline=b, T1="hyt1", prior="prior").items():
        values = q[model][sel]
        errors[key] = control.verify(
            values, m.law(values), truth[sel], use[sel], s[sel], data[key]
        )
    axis = [d["issue"][d["year"] == yr] for yr in ex.COUNTS]
    for key, parts in result["contrasts"].items():
        delta = np.full(len(sel), np.nan)
        delta[sel] = np.where(
            use[sel, 2], errors["trial"] - errors[key.removeprefix("trial_vs_")], np.nan
        )
        byyear = [
            delta[d["year"] == yr] if yr != 2022 or period == "pooled" else None
            for yr in ex.COUNTS
        ]
        if parts[period]["logloss"]:
            bounds = control.resample(axis, byyear)
            need(
                max(
                    abs(parts[period]["logloss"][k] - v)
                    for k, v in zip(("lo", "hi"), bounds, strict=True)
                )
                < 1e-12,
                "MX_CI",
            )
    result["verified"] = True


def _diagnostics(q, d):
    # Secondary only. Same, fixed 50/50 distribution rule with T1 for every bank.
    out = {}
    models = (
        "hys0",
        "hys",
        "mxend",
        "mxpool",
        "mxlong",
        "mxtwo",
        "hymr",
        "mxmr",
        "hyhydra",
        "mxhd",
        "hyr",
    )
    for tag, sel in [(str(y), d["year"] == y) for y in ex.COUNTS] + [
        ("pooled", d["year"] >= 2022)
    ]:
        rows = {k: d[k][sel] for k in j.scores.COLUMNS}
        prior = q["prior"][sel]
        proba = m.law(q["hyt1"][sel])
        mixtures = {}
        for k in models:
            joint = (proba + m.law(q[k][sel])) / 2
            conditional, reserve = m.condition(joint, prior)
            need(not reserve.any(), "MX_DIAGNOSTIC_MASS")
            report = old.scores.report(rows, conditional, joint, prior, detail=False)
            mixtures[k] = dict(
                U=report["tasks"]["U"],
                six=report["six"],
                activity=report["marginals"]["activity"],
            )
        known = rows["mask"][:, 2]
        prior_removed = {}
        for k, x in q.items():
            u = x[sel, 2][known]
            prior_removed[k] = dict(
                up=int((u > 0.5).sum()),
                above_base=int((u > prior[known, 2]).sum()),
                ties=int((u == 0.5).sum()),
                n=len(u),
            )
        out[tag] = dict(
            fixed_half=mixtures,
            threshold_decomposition=prior_removed,
            pairs=old.scores.pairs(
                rows, dict(T1=q["hyt1"][sel], **{k: q[k][sel] for k in models})
            ),
        )
    return out


def collect(p, guard, book):
    d = {k: v[book["year"] >= 2022] for k, v in book.items() if k not in ex.data.WARMUP}
    ledger = control.ledger(d)
    q, w, groups = _load(p, guard, book)
    gates = _gate_report(q, w, d, groups)
    diagnostics = _diagnostics(q, d)
    comparisons = {}
    for a, b in j.PAIRS:
        rep = j.scores.compare(
            d, q[a], q[b], q["hyt1"], q["prior"], groups, active=a == "mxgate"
        )
        _audit(q, d, ledger, rep, a, b)
        comparisons[a + "_vs_" + b] = rep
        print("verified", a, b, flush=True)
    status = {k: v["decision"]["status"] for k, v in comparisons.items()}
    decision = dict(
        status="VERIFIED", paired=status, development_authorized=False, selection=False
    )
    return dict(
        comparisons=comparisons,
        decision=decision,
        outputs={},
        optimizer_updates=0,
        specialization=gates,
        diagnostics=diagnostics,
        unique_issued=len(d["issue"]),
        support=ledger[1].sum(0).tolist(),
    )
