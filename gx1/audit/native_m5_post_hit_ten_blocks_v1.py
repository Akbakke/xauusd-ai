"""Fixed diagnostic of probability levels, calls and paired errors on reused DEV."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_ten_score_v1 as scored

h, diag, need, read, ref = scored.h, scored.diag, scored.need, scored.read, scored.ref
boot, a, w, s, regimes = scored.check.boot, scored.a, scored.w, scored.s, scored.regimes
NAME = "M5_FIRST_PASSAGE_POST_HIT_TEN_BLOCKS_20261221_001"
PARENT_NAME = scored.NAME
PARENT = dict(
    path=str(scored.ROOT / "TERMINAL.json"),
    sha256="44a7f2f8764c041e7d57b57458bdc48cb92de2822545c6ee739f307887a50521",
)
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
SEED, DRAWS, BLOCK = 20261221, 10000, 4
WEEK = 7 * scored.check.decade.DAY
LOSSES = ("brier", "log_loss", "first_nll", "up_down", "down_up")
ARMS = ("history", "recent", "pcontrast")


def protocol():
    return dict(
        gate=scored.ten.evaluation(),
        seed=SEED,
        draws=DRAWS,
        block=BLOCK,
        scope="Two already scored reused DEV archives only. Repeat every period and monthly score. No new forecast, option choice or threshold fitting.",
        level="UP call bias = prior minus prevalence + mean probability minus prior + call share minus mean probability. Split Brier vs prior into mean error, dispersion and covariance. Report AUC and both recalls independently.",
        groups="All rows, frozen PCONTRAST top 1/5/10/20 percent on scheduled issues including boundary ties, regime, volatility, M5/M15/H1/H4/D1 signs and sessions. No future-based selection. Show both directions, unknown and equal counts.",
        support="At least 100 known outcomes and calls of each sign over at least eight distinct UTC weeks for both compared arms. Show unsupported groups without inference.",
        blocks="Common four-week moving blocks of calendar weeks inside each window, Monday UTC. Keep partial edge weeks, include empty weeks, sample blocks with replacement, trim final block to original number of weeks. 10000 draws, 20261221. Two-sided 95 percentiles, one-sided 95 upper bound and paired errors. Unknown if any replicate lacks support.",
        multiplicity="Holm over every scheduled group and the five worsening losses vs 1109 across 2025, H1 and Q2 2026. Unresolved tests contribute p=1. One-sided bootstrap null from centered differences, plus-one correction. Report worst adequately supported group by Brier change per window.",
        limitation="Descriptive breakdown of an already rejected candidate on reused, overlapping windows. No independent replications, tuning, economic claim, TEST or escalation.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    scored.score.recent.require_dev(goal)
    program = goal["direction_program"]
    parent = scored.check.closed(policy, PARENT_NAME, PARENT)
    prev = read(parent["plan"], scored.PLAN)
    r = read(parent["result"], scored.ROOT / "RESULT.json")
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and program["decade"]["one_epoch_gate"] == scored.ten.evaluation()
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"],
        "BLOCKS_SCOPE",
    )
    need(
        r["plan"] == parent["plan"]
        and r["source_unchanged"]
        and scored.check_result(r, prev)
        and parent["result"]
        == program["decade"]["ten_score_evidence"]
        == goal["evidence"]["post_hit_ten_score"]["result"]
        and prev["protocol"] == scored.protocol()
        and r["dev_scored"]
        and not r["dev_fit"]
        and read(prev["regimes"])["cutoffs"] == prev["cutoffs"]
        and read(prev["cutoffs"])["checkpoint"] == r["contrast_sha256"]
        and not program["decade"]["scaling_authorized"],
        "BLOCKS_PARENT",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=PARENT_NAME)
    files = {k: r["outputs"][k]["arrays"] for k in scored.FILES}
    for k, v in files.items():
        h.typed(v, scored.ROOT / k)
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=[prev["cutoffs"], prev["regimes"], prev["strength"]],
        cutoffs=prev["cutoffs"],
        regimes=prev["regimes"],
        strength=prev["strength"],
        years=list(a.DEV),
        axes=prev["axes"],
        inputs=files,
        output_root=str(ROOT),
        output_names=[],
        expected_boot=read(q["host_observation"])["boot"],
        maximum_invocations=1,
        model_forwards=0,
        optimizer_updates=0,
        selection=False,
        training_authorized=False,
        dev_scored=True,
        TEST_authorized=False,
    )


def prob(gap):
    return np.exp(-np.logaddexp(0.0, -gap))


def accounting(gap, prior, up, report):
    if not len(up):
        return None
    p = prob(gap)
    pi = float(up.mean())
    base = float(prob(prior))
    mean = float(p.mean())
    calls = float((gap > 0).mean())
    change = dict(prior_error=base - pi, probability_shift=mean - base, threshold=calls - mean)
    pieces = dict(
        mean_error=(mean - pi) ** 2 - (base - pi) ** 2,
        dispersion=float(p.var()),
        covariance=-2 * float(((p - mean) * (up - pi)).mean()),
    )
    need(
        abs(sum(change.values()) - report["up_bias"]) < 1e-12
        and abs(mean - report["mean_p_up"]) < 1e-12
        and abs(sum(pieces.values()) + np.square(base - up).mean() - report["brier"]) < 1e-12,
        "BLOCKS_IDENTITY",
    )
    return dict(
        truth=pi,
        prior=base,
        mean=mean,
        calls=calls,
        call_bias_parts=change,
        brier_minus_prior=pieces,
        std_p=float(p.std()),
        under_one_point=float((np.abs(p - 0.5) < 0.01).mean()),
    )


def counts(gap, up, week):
    def column(mask):
        return dict(n=int(mask.sum()), weeks=len(np.unique(week[mask])))

    rows = {}
    for label, outcome, call in (("up", up, gap > 0), ("down", ~up, gap < 0)):
        rows[label] = dict(
            outcomes=column(outcome),
            calls=column(call),
            correct=int((outcome & call).sum()),
            precision=float(outcome[call].mean()) if call.any() else None,
        )
    ok = all(v[k]["n"] >= 100 and v[k]["weeks"] >= 8 for v in rows.values() for k in ("outcomes", "calls"))
    return dict(rows, supported=ok)


def draws(n, rng, n_draws=DRAWS):
    need(n >= BLOCK, "BLOCKS_WEEKS")
    start = rng.integers(0, n - BLOCK + 1, size=(n_draws, (n + BLOCK - 1) // BLOCK))
    index = (start[:, :, None] + np.arange(BLOCK)).reshape(n_draws, -1)[:, :n]
    weight = np.zeros((n_draws, n))
    np.add.at(weight, (np.arange(n_draws)[:, None], index), 1.0)
    need((weight.sum(1) == n).all(), "BLOCKS_RESAMPLE")
    return weight


def summary(point, values, *, test=True):
    if not np.isfinite(values).all():
        return None
    low, upper, high = np.quantile(values, [0.025, 0.95, 0.975])
    # Center the empirical error distribution for the H0: delta <= 0 test.
    p = (1 + int(np.count_nonzero(values - point >= point))) / (len(values) + 1)
    return dict(
        point=float(point),
        lo=float(low),
        hi=float(high),
        upper95=float(upper),
        p_worse=float(p) if test else None,
    )


def holm(raw):
    x = np.asarray(raw, dtype=float)
    need(x.ndim == 1 and len(x) and np.all((0 <= x) & (x <= 1)), "BLOCKS_HOLM")
    order = x.argsort(kind="stable")
    out = np.empty_like(x)
    out[order] = np.minimum(1, np.maximum.accumulate(x[order] * np.arange(len(x), 0, -1)))
    return out.tolist()


def weighted_auc(week, gap, up, wt):
    """Count within- and cross-week comparisons, with half credit for ties."""
    m = wt.shape[1]
    wins = np.zeros((m, m))
    pos, ids = gap[up], week[up]
    for k in np.unique(week[~up]):
        neg = np.sort(gap[(week == k) & ~up])
        rank = (np.searchsorted(neg, pos, side="left") + np.searchsorted(neg, pos, side="right")) * 0.5
        wins[:, k] = np.bincount(ids, weights=rank, minlength=m)
    pairs = (wt @ np.bincount(ids, minlength=m)) * (wt @ np.bincount(week[~up], minlength=m))
    return np.divide(np.sum((wt @ wins) * wt, axis=1), pairs, out=np.full(len(wt), np.nan), where=pairs > 0)


def inference(d, take, week, wt, base):
    known = take & (d["side"] > 0)
    y = d["side"][known] == 1
    key = week[known]
    gap = d["history"][known]
    result = {}
    m = wt.shape[1]

    def average(ids, values):
        n = wt @ np.bincount(ids, minlength=m)
        total = wt @ np.bincount(ids, weights=values, minlength=m)
        return np.divide(total, n, out=np.full(len(wt), np.nan), where=n > 0)

    def diff(name, ids, delta, point):
        if len(delta):
            need(abs(delta.mean() - point) < 1e-11, "BLOCKS_LOSS:" + name)
            result[name] = summary(point, average(ids, delta))

    h = base["direction"]["history"]
    auc = weighted_auc(key, gap, y, np.vstack([np.ones(m), wt]))
    need(abs(auc[0] - h["auc"]) < 1e-12, "BLOCKS_AUC")
    result["auc"] = summary(h["auc"], auc[1:], test=False)
    up = average(key[y], (gap[y] > 0).astype(float))
    down = average(key[~y], (gap[~y] < 0).astype(float))
    result["balanced"] = summary(h["balanced"], (up + down) / 2, test=False)
    result["bias"] = summary(h["up_bias"], average(key, (gap > 0).astype(float) - y), test=False)

    def errors(g):
        return dict(brier=np.square(prob(g) - y), log_loss=np.logaddexp(0.0, np.where(y, -g, g)))

    left = errors(gap)
    for compare in ("recent", "history_prior", "pcontrast"):
        for metric, rhs in errors(d[compare][known]).items():
            name = metric if compare == "recent" else metric + "_vs_" + compare
            diff(name, key, left[metric] - rhs, h[metric] - base["direction"][compare][metric])
    path = base["path"]
    lhs, rhs = path["history"], path["recent"]
    hit = take & (d["event"] >= 0)
    if hit.any():
        index = (hit, d["event"][hit])
        diff(
            "first_nll",
            week[hit],
            np.log(d["recent_first"][index]) - np.log(d["history_first"][index]),
            lhs["competing_nll"] - rhs["competing_nll"],
        )
    turn = take & np.isin(d["state"], [0, 1, 2, 3, 5, 6])
    if turn.any():
        for i, k in enumerate(("up_down", "down_up")):
            truth = d["state"][turn] == 5 + i
            z = (d["history_turn"][turn, i] - truth) ** 2 - (d["recent_turn"][turn, i] - truth) ** 2
            diff(k, week[turn], z, lhs["opposite_brier"][i] - rhs["opposite_brier"][i])
    return result


def masks(d, cuts, regime):
    yield "all", np.ones(len(d["issue"]), bool)
    confidence = s.confidence(d["pcontrast"])
    for k, v in cuts.items():
        yield "top_" + k, d["issued"] & (confidence >= v["cut"])
    for k, mask in s.sessions(d["issue"]):
        yield "session_" + k, mask
    for kind, entries in regimes.groups(d["context"], regime):
        for k, mask in entries.items():
            yield kind + "_" + k, mask


def analyze(d, sl, cuts, limits, control, rng):
    data = {k: x[sl] for k, x in d.items()}
    key = (data["issue"] + 3 * scored.check.decade.DAY) // WEEK
    week = key - key[0]
    n = int(week[-1]) + 1
    wt = draws(n, rng) if n >= 8 else None
    groups = {}
    for group, mask in masks(data, cuts, limits):
        report = scored.panel(data, mask)
        if group == "all":
            need(report == control, "BLOCKS_ORIGINAL")
        known = mask & (data["side"] > 0)
        y = data["side"][known] == 1
        accounting_by_arm = {}
        support = {}
        for arm in ARMS:
            prior = data["history_prior" if arm == "history" else "recent_prior"]
            need(np.ptp(prior) == 0, "BLOCKS_FIXED_PRIOR")
            gaps = data[arm][known]
            support[arm] = counts(gaps, y, week[known])
            accounting_by_arm[arm] = accounting(gaps, prior[0], y, report["direction"][arm])
        ok = all(support[k]["supported"] for k in ("history", "recent"))
        ci = inference(data, mask, week, wt, report) if ok and wt is not None else {}
        groups[group] = dict(
            report=report,
            coverage=report["issued"] / control["issued"] if control["issued"] else None,
            support=support,
            components=accounting_by_arm,
            inference=ci,
        )
    covered = [k for k, z in groups.items() if k != "all" and z["inference"].get("brier") is not None]
    worst = max(covered, key=lambda k: groups[k]["inference"]["brier"]["point"]) if covered else None
    return dict(weeks=n, groups=groups, supported_groups=len(covered), worst_brier_group=worst)


def adjust(pages):
    entries = []
    for k in ("2025", "H1_2026", "Q2_2026"):
        for name, v in pages[k]["groups"].items():
            for metric in LOSSES:
                entries.append((k, name, metric, v["inference"].get(metric)))
    adjusted = holm([item["p_worse"] if item is not None else 1.0 for *_, item in entries])
    rejected = []
    for (k, name, metric, item), p in zip(entries, adjusted, strict=True):
        if item is not None:
            item["holm_p_worse"] = p
            if p <= 0.05 and item["point"] > 0:
                rejected.append([k, name, metric])
    return dict(family=len(entries), worsening=rejected)


def measure(p, guard):
    origin = read(p["parent_result"])
    cutoff = read(p["cutoffs"])["cuts"]
    limits = read(p["regimes"])["limits"]
    previous = read(p["strength"])["years"]
    rng = np.random.default_rng(SEED)
    pages, monthly = {}, {}
    for yr, file in zip(a.DEV, scored.FILES, strict=True):
        k = str(yr)
        record = origin["outputs"][file]
        data = a.load_named(p["inputs"][file], guard, tuple(record["array_headers"]))
        axis = p["axes"][k]
        issue = data["issue"]
        need(
            len(issue) == axis["rows"]
            and (np.diff(issue) > 0).all()
            and scored.check.decade.digest(issue) == axis["issue_ns_sha256"]
            and scored.check.decade.digest(data["rows"]) == axis["source_rows_sha256"]
            and issue[-1] + scored.check.decade.DAY
            == axis["last_target_maturity_ns"]
            < scored.init.base.TEST_START
            and scored.tables(data, yr) == origin["years"][k],
            "BLOCKS_REPLAY",
        )
        clock = a.clock(issue)
        need(np.array_equal(data["issued"], (clock[:, 0] & clock[:, scored.AT]).numpy()), "BLOCKS_ISSUE")
        months = w._issue_months(issue, yr)
        monthly.update(
            {
                m: {
                    arm: accounting(
                        data[arm][sl][data["side"][sl] > 0],
                        data["history_prior" if arm == "history" else "recent_prior"][0],
                        data["side"][sl][data["side"][sl] > 0] == 1,
                        origin["years"][k]["months"][m]["direction"][arm],
                    )
                    for arm in ARMS
                }
                for m, sl in months.items()
            }
        )
        slices = [("2025" if yr == 2025 else "H1_2026", slice(None), origin["years"][k]["overall"], previous[k])]
        if yr == 2026:
            slices.extend(
                [
                    (
                        "Q2_2026",
                        slice(months["2026-04"].start, None),
                        origin["years"][k]["quarter"],
                        previous[k]["quarter"],
                    ),
                    (
                        "June_2026",
                        months["2026-06"],
                        origin["years"][k]["months"]["2026-06"],
                        previous[k]["months"]["2026-06"],
                    ),
                ]
            )
        for name, sl, base, prior in slices:
            page = pages[name] = analyze(data, sl, cutoff, limits, base, rng)
            for pct in cutoff:
                z = page["groups"]["top_" + pct]["report"]
                need(
                    z["issued"] == prior[pct]["selected"]
                    and z["direction"]["pcontrast"] == prior[pct]["candidate"]
                    and z["direction"]["recent"] == prior[pct]["raw"],
                    "BLOCKS_FIXED_CUTS",
                )
            print(name, page["weeks"], page["supported_groups"], flush=True)
    multiplicity = adjust(pages)
    need(
        set(guard["physical_payload_opens"]) == {x["path"] for x in p["inputs"].values()}
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"],
        "BLOCKS_FINAL",
    )
    return dict(
        pages=pages,
        monthly=monthly,
        holm=multiplicity,
        dev_scored=True,
        test_data_used=False,
        dev_fit=False,
        selection=False,
        optimizer_updates=0,
        model_forwards=0,
        training_authorized=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "TEN_BLOCKS_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "TEN_BLOCKS_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
