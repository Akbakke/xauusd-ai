"""Compare the long-history models and two fixed combinations with the tree model on identical rows.

PLAN, fixed before any network score was read:
- Epoch count (TRANSFORMER) and ridge strength (TS2VEC, UNTRAINED) in a year come from earlier forecast years only.
- EQUAL: mean of TREES, BOTH, TRANSFORMER and TS2VEC, each divided by its 2015 spread.
- STACK: logistic weights on the same four scores, learned separately for three UTC sessions on
  decided rows of all earlier forecast years; 2016 learns from 2015. This is the primary candidate.
- Sessions 22-06, 06-12 and 12-22 were chosen after an audit had seen that trend direction holds
  mostly at night, on these same years. They are therefore not an independent finding.
- RULE: side of the M5 EMA200 without any fitting. Every model must beat it, also per session.
- EPOCH_1 shows what a single pass gives, so the value of more training is visible.
- Success: STACK beats TREES in the surest 10 percent with a paired week-block interval above zero
  and no period below TREES. 2025-2026H1 is reused DEV, so success here is not confirmation.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from gx1.audit import long_history_banks_v1 as banks
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

PARTS = ("TREES", "BOTH", "TRANSFORMER", "TS2VEC")
SESSIONS = ("22-06", "06-12", "12-22")


def session(bars):
    """Session of the moment a bar is known, which is five minutes after its open time."""
    hour = (model.clock(bars) + model.BAR_NS) // (3600 * 10**9) % 24
    return np.where((hour >= 22) | (hour < 6), 0, np.where(hour < 12, 1, 2))


def rule(bars, like):
    """Side of the M5 EMA200 on the rows of another forecast. Tiny noise separates equal limits, never the sign."""
    away = (bars.close - bars.close.ewm(span=200, adjust=False).mean()).to_numpy()
    p = 0.5 + np.sign(away) * (0.01 + 1e-9 * np.random.default_rng(1).random(len(away)))
    return {y: (like[y][0], p[like[y][0]]) for y in run.YEARS}


def by_session(forecasts, side, resolved, years, part):
    """Hit rates per session at the limits already set for the whole day. The rule has no confidence."""
    out = {}
    for name, f in forecasts.items():
        rows, p, level = [], [], []
        for y in range(2016, 2027):
            before_rows, before = f[y - 1]
            level.append(model.tier(f[y][1], model.cutoffs(before[resolved[before_rows]])))
            rows.append(f[y][0]), p.append(f[y][1])
        rows, p, level = map(np.concatenate, (rows, p, level))
        hit = resolved[rows] & (side[rows] != 0)
        rows, right, level = rows[hit], np.where(p[hit] > 0.5, 1, -1) == side[rows[hit]], level[hit]
        out[name] = {}
        for i, s in enumerate(SESSIONS):
            for t, least in (("every_bar", 0), ("surest_10_percent", 1), ("surest_2_percent", 2)):
                if name == "RULE" and least:
                    continue
                cell = {}
                for label, (a, b) in {"all": (2016, 2026), **run.PERIODS}.items():
                    m = (part[rows] == i) & (level >= least) & (years[rows] >= a) & (years[rows] <= b)
                    cell[label] = dict(reached=int(m.sum()), hit_percent=round(100 * float(right[m].mean()), 1) if m.any() else None)
                out[name].setdefault(s, {})[t] = cell
    return out


def pick(scores, side):
    """scores[year] = (rows, {setting: p}). Middle setting in 2015, afterwards the best earlier mean AUC."""
    out, chosen = {}, {}
    for year in run.YEARS:
        keys = list(scores[year][1])
        earlier = [y for y in run.YEARS if y < year]

        def value(k):
            got = []
            for y in earlier:
                rows, p = scores[y][0], scores[y][1][k]
                hit = side[rows] != 0
                got.append(banks.auc(p[hit], side[rows][hit] > 0))
            return np.mean(got)

        chosen[year] = max(keys, key=value) if earlier else keys[len(keys) // 2]
        out[year] = scores[year][0], scores[year][1][chosen[year]]
    return out, chosen


def centred(forecasts, parts=PARTS):
    scale = {k: np.std(forecasts[k][2015][1]) for k in parts}
    return {y: np.stack([(forecasts[k][y][1] - 0.5) / scale[k] for k in parts], 1) for y in run.YEARS}


def logistic(x, up, ridge=1e-3):
    """Newton steps, intercept unpenalized."""
    a = np.c_[np.ones(len(x)), x]
    w, penalty = np.zeros(a.shape[1]), ridge * np.r_[0.0, np.ones(x.shape[1])]
    for _ in range(25):
        p = 1 / (1 + np.exp(-a @ w))
        gradient = a.T @ (p - up) / len(a) + penalty * w
        w -= np.linalg.solve((a * (p * (1 - p))[:, None]).T @ a / len(a) + np.diag(penalty), gradient)
    model.need(np.abs(gradient).max() < 1e-8, "STACK_FIT")
    return w


def stack(forecasts, side, part):
    x, out, weights = centred(forecasts), {}, {}
    rows = {y: forecasts["TREES"][y][0] for y in run.YEARS}
    for year in run.YEARS:
        earlier = [y for y in run.YEARS if y < year] or [2015]
        p = np.empty(len(rows[year]))
        weights[year] = {}
        for i, name in enumerate(SESSIONS):
            if year == 2015:  # only sets the first confidence limits, never judged
                w = np.r_[0.0, np.ones(x[2015].shape[1]) * 0.05]
            else:
                keep = {y: (side[rows[y]] != 0) & (part[rows[y]] == i) for y in earlier}
                w = logistic(np.concatenate([x[y][k] for y, k in keep.items()]),
                             np.concatenate([side[rows[y]][k] > 0 for y, k in keep.items()]))
            here = part[rows[year]] == i
            p[here] = 1 / (1 + np.exp(-(w[0] + x[year][here] @ w[1:])))
            weights[year][name] = [round(float(v), 4) for v in w]
        out[year] = rows[year], p
    return out, weights


def load(paths, name, side):
    """Average seeds, collect settings, and require the same rows as the tree model."""
    scores = {}
    for path in paths:
        with np.load(path / "SCORES.npz") as z:
            for key in z.files:
                year, kind, *rest = key.split("|")
                if kind == name:
                    rows, got = scores.setdefault(int(year), (z[f"{year}|rows"], {}))
                    got.setdefault(float(rest[0]), []).append(z[key])
    model.need(sorted(scores) == list(run.YEARS), "YEARS_" + name)
    return {y: (r, {k: np.mean(g[k], axis=0) for k in sorted(g)}) for y, (r, g) in scores.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--banks", type=Path, required=True)
    parser.add_argument("--networks", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    bars = run.load_tape()
    side, resolved, _ = model.first_side(bars)
    years, week = bars.time.dt.year.to_numpy(), (model.clock(bars) // 10**9 // 86400 + 3) // 7
    week, forecasts, chosen = week - week.min(), {}, {}
    with np.load(a.banks / "FORECASTS.npz") as z:
        rows = z["rows"]
        for name in ("TREES", "BOTH"):
            forecasts[name] = {y: (rows[years[rows] == y], z[name][years[rows] == y]) for y in run.YEARS}
    for name in ("TRANSFORMER", "TS2VEC", "UNTRAINED"):
        scores = load(a.networks, name, side)
        for y in run.YEARS:
            model.need(np.array_equal(scores[y][0], forecasts["TREES"][y][0]), "SAME_ROWS")
        forecasts[name], chosen[name] = pick(scores, side)
        if name == "TRANSFORMER":
            forecasts["EPOCH_1"] = {y: (scores[y][0], scores[y][1][1.0]) for y in run.YEARS}
            curve = {e: round(float(np.mean([banks.auc(scores[y][1][e][side[scores[y][0]] != 0], side[scores[y][0]][side[scores[y][0]] != 0] > 0)
                                             for y in range(2016, 2027)])), 4) for e in scores[2016][1]}
    x = centred(forecasts)
    forecasts["EQUAL"] = {y: (forecasts["TREES"][y][0], 0.5 + 0.01 * x[y].mean(1)) for y in run.YEARS}
    part = session(bars)
    forecasts["STACK"], weights = stack(forecasts, side, part)
    forecasts["RULE"] = rule(bars, forecasts["TREES"])
    sessions = by_session(forecasts, side, resolved, years, part)
    result = dict(plan=__doc__, inputs=[str(p) for p in (a.banks, *a.networks)], chosen=chosen, transformer_auc_by_epoch=curve,
                  stack_weights=dict(order=["intercept", *PARTS], **weights),
                  result=banks.summary(forecasts, side, resolved, years, week), sessions=sessions)
    run.publish(a.out, (json.dumps(result, indent=1) + "\n").encode())
    show(result)


def show(result):
    print("epochs", result.get("transformer_auc_by_epoch"), "chosen", result["chosen"])
    for name, page in result["result"].items():
        for t in ("every_bar", "surest_10_percent", "surest_2_percent"):
            cells = [f"{k[:9]} {v['hit_percent']} n{v['reached']}" for k, v in page[t].items()]
            gap = page.get("minus_TREES", {}).get(t, {})
            print(f"{name:12} {t:18}", " | ".join(cells), " || vs trees",
                  " ".join(f"{v['difference']:+} {v['week_block_95']}" for v in gap.values()))
        print(f"{name:12} auc", page["auc"])
    for name, page in result["sessions"].items():
        for s, tiers in page.items():
            print(f"{name:12} {s}", " || ".join(f"{t[:10]} " + " ".join(f"{v['hit_percent']}" for v in c.values())
                                               + f" n{c['all']['reached']}" for t, c in tiers.items()))


if __name__ == "__main__":
    main()
