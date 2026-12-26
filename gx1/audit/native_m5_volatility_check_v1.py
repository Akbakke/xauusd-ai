"""Independent, in-memory replay of the T1 U-only volatility comparisons."""

import numpy as np

from gx1.audit import native_m5_hybrid_check_v1 as qa
from gx1.audit import native_m5_hybrid_scores_v1 as scores

need = qa.need
COUNTS = {
    2022: (70881, 67740, 27928),
    2023: (70684, 67600, 26928),
    2024: (70943, 67847, 27940),
}
STATES = (9321, 120064, 39069, 39353, 2158, 2216, 327)
PROBES, FOUND = 8192, 9548
DRAWS, FAMILY = 100000, 32
METRICS = ("logloss", "brier")
TOL = 1e-12


def _axis(d, discovery):
    s, use, truth = qa.ledger(d)
    need(
        d["issue"].dtype == np.int64
        and s.shape == (sum(STATES),)
        and d["seen"].shape == d["opened"].shape == (len(s), 12)
        and not np.any(d["seen"] & ~d["opened"])
        and np.all((d["first"] >= -1) & (d["first"] <= 12))
        and np.all(d["first"][s >= 0] >= 0)
        and np.array_equal(np.bincount(s + 1, minlength=7), STATES),
        "VOL_CHECK_COUNTS",
    )
    reason = (~d["opened"]).any(1).astype(int) + 2 * (d["opened"] & ~d["seen"]).any(1)
    need(np.array_equal(reason, d["reason"]), "VOL_CHECK_REASON")
    expected = np.zeros(len(s), bool)
    periods = {}
    for y, counts in COUNTS.items():
        ix = np.flatnonzero(d["year"] == y)
        need((len(ix), use[ix, 0].sum(), use[ix, 2].sum()) == counts, "VOL_CHECK_YEAR")
        # FXPROBE sampled before the outcome join. Ignore only its last partial GPU batch.
        last = (len(ix) // 256) * 256 - 1
        expected[ix[np.arange(PROBES) * last // (PROBES - 1)]] = True
        periods[str(y)] = d["year"] == y
    need(
        discovery.dtype == bool
        and np.array_equal(discovery, expected)
        and (expected & use[:, 2]).sum() == FOUND,
        "VOL_CHECK_PROBES",
    )
    periods["pooled"] = np.ones(len(s), bool)
    samples = dict(
        full=use[:, 2], other=use[:, 2] & ~expected, discovery=use[:, 2] & expected
    )
    return s, use, truth, periods, samples


def _loss(x, t1, s, use, truth):
    need(
        x.shape == (len(s), 5)
        and x.dtype == np.float64
        and np.all((x > 0) & (x < 1))
        and np.array_equal(x[:, :2], t1[:, :2])
        and np.array_equal(x[:, 3:], t1[:, 3:]),
        "VOL_CHECK_U_ONLY",
    )
    p = qa.ex.model.law(x)
    full = use[:, 0]
    tasks = {
        k: scores._binary(truth[t, i], x[t, i])
        for i, (k, t) in enumerate(zip(qa.KEYS, use.T, strict=True))
    }
    row = dict(tasks=tasks, six=scores._six(s[full], p[full]))
    # Recover five conditionals from the six masses and verify all masked losses.
    ll = qa.verify(x, p, truth, use, s, row)
    joint = -np.log(p[full, s[full]])
    return np.column_stack((ll, (x[:, 2] - truth[:, 2]) ** 2)), joint


def _replay(d, samples, delta, draws, family):
    """Visit the actual four-week blocks, independently of the scoring weight matrix."""
    rng = np.random.default_rng(20261221)
    totals = np.zeros((draws, 2, 3))
    for year in COUNTS:
        keep = d["year"] == year
        calendar = (d["issue"][keep] + 3 * qa.DAY) // (7 * qa.DAY)
        week = calendar - calendar[0]
        n = int(week[-1]) + 1
        # Preserve weeks with no eligible labels. Only nonmembers' contributions are zero.
        sums = np.zeros((n, 2, 3))
        for i, name in enumerate(("other", "discovery")):
            t = samples[name][keep]
            np.add.at(sums[:, i, :2], week[t], delta[keep][t])
            sums[:, i, 2] = np.bincount(week[t], minlength=n)
        starts = rng.integers(n - 3, size=(draws, (n + 3) // 4))
        for start in range(0, draws, 2048):
            b = starts[start : start + 2048]
            ids = (b[:, :, None] + np.arange(4)).reshape(len(b), -1)[:, :n]
            totals[start : start + len(b)] += sums[ids].sum(1)
    need((totals[:, :, 2] > 0).all(), "VOL_CHECK_EMPTY_DRAW")
    out = {}
    for name, m in (
        ("full", totals.sum(1)),
        ("other", totals[:, 0]),
        ("discovery", totals[:, 1]),
    ):
        out[name] = np.quantile(
            m[:, :2] / m[:, 2, None], [0.025, 0.975, 1 - 0.05 / family], axis=0
        )
    return out


def verify(d, q, discovery, pairs, summary, *, family, draws):
    """Reconcile all points and independently replay the three pooled week vs T1 intervals."""
    need(
        draws == DRAWS
        and family == FAMILY
        and ("week", "T1") in pairs
        and len(set(pairs)) == len(pairs)
        and all(a != b and a in q and b in q for a, b in pairs),
        "VOL_CHECK_SCOPE",
    )
    s, use, truth, periods, samples = _axis(d, discovery)
    losses = {}
    base, ref = _loss(q["T1"], q["T1"], s, use, truth)
    losses["T1"] = base
    full = use[:, 0]
    chain = 0.0
    for name, x in q.items():
        if name == "T1":
            continue
        losses[name], joint = _loss(x, q["T1"], s, use, truth)
        change = (losses[name][:, 0] - base[:, 0]) * use[:, 2]
        chain = max(chain, float(np.max(abs(joint - ref - change[full]))))
    need(chain <= TOL, "VOL_CHECK_CHAIN")
    errors = []
    for trial, control in pairs:
        delta = losses[trial] - losses[control]
        reports = summary[trial + "_vs_" + control]
        for sample, eligible in samples.items():
            for period, mask in periods.items():
                entry = reports[sample][period]
                take = eligible & mask
                need(entry["n"] == take.sum() and entry["n"] > 0, "VOL_CHECK_N")
                for metric, estimate in zip(METRICS, delta[take].mean(0), strict=True):
                    measured = entry[metric]["point"]
                    errors.append(float(abs(estimate - measured)))
    need(np.all(np.less_equal(errors, TOL)), "VOL_CHECK_POINTS")
    points = len(errors)
    replay = _replay(d, samples, losses["week"] - base, draws, family)
    for sample, bounds in replay.items():
        entry = summary["week_vs_T1"][sample]["pooled"]
        for metric, expected in zip(METRICS, bounds.T, strict=True):
            reported = np.array(
                [entry[metric][k] for k in ("lo", "hi", "upper_adjusted")]
            )
            errors.extend(abs(reported - expected).tolist())
    need(np.all(np.less_equal(errors[points:], TOL)), "VOL_CHECK_INTERVALS")
    return dict(
        verified=True,
        rows=len(s),
        support=use.sum(0).tolist(),
        discovery=int(samples["discovery"].sum()),
        other=int(samples["other"].sum()),
        pairs=len(pairs),
        points=points,
        intervals=len(replay) * len(METRICS),
        max_error=max(errors),
        max_chain_error=chain,
        draws=int(draws),
        family=int(family),
    )
