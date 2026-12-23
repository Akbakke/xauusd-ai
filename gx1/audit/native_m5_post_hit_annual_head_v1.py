"""Account for annual +60 readout changes on identical frozen TRAIN features."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import json
import sys
import numpy as np
from gx1.audit import native_m5_post_hit_clock_moments_v1 as mom
from gx1.audit import native_m5_post_hit_di_close_v1 as price

h, diag, boot, need, ref, read = mom.h, mom.diag, mom.boot, mom.need, mom.ref, mom.read
cache, scored, blocks = mom.prior, mom.scored, mom.blocks
NAME = "M5_FIRST_PASSAGE_POST_HIT_ANNUAL_HEAD_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION = (h.EVIDENCE / (NAME + "_" + s + ".json") for s in ("PLAN", "SOURCE_QUALIFICATION"))
PARENT = dict(
    path=str(mom.CENTER_ROOT / "TERMINAL.json"),
    sha256="62a1a4ddbe9e7b29e27f616e56b81d6d46f892a9f9e3376141c7b27f89d857c7",
)
PRIMARY = ("all", "regime_trend_up", "regime_trend_down", "regime_range_proxy", "regime_transition")


def protocol():
    return dict(
        scope="Three earlier-only chronological TRAIN folds. No new forecasts, model calls, training, calibration, DEV, TEST, selection or scaling.",
        question="Does the last training year dominate the positive +60 logit offset on the frozen final features in both multi-year fits?",
        terms="Start at zero weights and bias. On identical final hidden vectors compute each annual UP minus DOWN weight change and bias change. Keep prior and replay rounding separate. Never score mixed checkpoints.",
        gate="On all scheduled rows in 2023 and 2024 require last mean minus absolute prior minus sum of absolute earlier annual means strictly positive in every month. Also require positive lower 2.5 percentiles overall and in each of four prespecified regimes. One conjunction. Require 100 outcomes per side over eight weeks for each interval. Missing support or any failed condition bars a dominance claim. 2022 is a one-year replay only.",
        diagnostic="For each term also report its dispersion and mean on actual UP minus mean on DOWN among known unequal pairs. Monthly, subgroup and separation statistics are descriptive only. No causal attribution to the hidden network.",
        primary=list(PRIMARY),
        seed=blocks.SEED,
        draws=blocks.DRAWS,
        block_weeks=blocks.BLOCK,
    )


def schedule(arm, start, end):
    year = int(arm["key"][:4])
    rows = start["schedule"]
    tr = start["trajectory"]
    need(
        [v["year"] for v in rows] == list(range(2021, year))
        and end["trajectory"] == tr
        and end["plan"] == arm["plan"]
        and end["source_unchanged"]
        and end["full_epoch"]
        and not end["dev_scored"]
        and not end["test_data_used"]
        and arm["steps"] == end["cursor"] == len(tr["visits"]) == sum(v["batches"] for v in rows)
        and tr["initial_sha256"] == start["initial_sha256"],
        "ANNUAL_TRAIN",
    )
    annual = end.get("annual_sha256", {str(year - 1): end["final_sha256"]})
    cursor = 0
    for row in rows:
        y = str(row["year"])
        filename = "PAIRED_STATE_" + y + ".npz"
        cursor += row["batches"]
        need(
            tr["visits"][cursor - 1][2] == row["year"]
            and (cursor < arm["steps"] or annual[y] == end["final_sha256"]),
            "ANNUAL_STEP",
        )
        key = arm["key"] + ("_final" if cursor == arm["steps"] else "_" + y)
        yield key, end["outputs"][filename], cursor, annual[y]


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    prog = goal["direction_program"]
    parent = scored.check.closed(policy, mom.CENTER_NAME, PARENT)
    prior = read(parent["plan"])
    out = read(parent["result"])
    folds, inputs, evidence = mom.frozen(policy)
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == prog["first_comparison"]
        and not prog["launch_authority"]
        and not prog["regime_robustness"]["scale_authority"]
        and not prog["decade"]["scaling_authorized"]
        and prior["protocol"] == mom.center_protocol()
        and prior["inputs"] == inputs
        and prior["folds"] == folds
        and prior["parent_result"] == goal["evidence"]["post_hit_clock_grad"]["result"]
        and parent["result"]
        == goal["evidence"]["post_hit_clock_center"]["result"]
        == prog["decade"]["clock_center_evidence"]
        and out["plan"] == parent["plan"]
        and out["decision"] == mom.center_decision(out["pages"])
        and out["decision"]["status"] == "FAIL"
        and not out["dev_scored"]
        and not out["optimizer_updates"],
        "ANNUAL_SCOPE",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=mom.CENTER_NAME)
    starts = goal["evidence"]["post_hit_starts"]["result"]
    initial = read(starts)
    for year, entry in folds.items():
        arm = read(entry["plan"])["arms"]["recent"]
        start, end = read(arm["plan"]), read(arm["result"])
        tag = arm["key"]
        record = initial["starts"][tag]
        need(
            tag == year + "_recent"
            and start["starts"] == starts
            and start["inputs"][tag] == record["output"]["arrays"]
            and start["initial_sha256"] == record["initial_sha256"]
            and arm["result"] == goal["evidence"]["post_hit_f" + year[-2:] + "r"]["result"],
            "ANNUAL_START",
        )
        inputs[tag] = start["inputs"][tag]
        for key, item, _, _ in schedule(arm, start, end):
            need(inputs.setdefault(key, item["arrays"]) == item["arrays"], "ANNUAL_INPUT")
    need(len(inputs) == len({h.typed(v) for v in inputs.values()}) == 15, "ANNUAL_FILES")
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        inputs=inputs,
        years=list(cache.YEARS),
        folds=folds,
        starts=starts,
        evidence=[
            q["host_observation"],
            starts,
            *prior["evidence"],
            prior["parent_result"],
            prior["parent_plan"],
            prior["parent_final"],
        ],
        expected_boot=read(q["host_observation"])["boot"],
        output_root=str(ROOT),
        output_names=[],
        maximum_invocations=1,
        optimizer_updates=0,
        model_forwards=0,
        training_authorized=False,
        dev_scored=False,
        TEST_authorized=False,
        selection=False,
    )


def head(data, prefix):
    def contrast(name, width):
        v = data[prefix + "readout__close_" + name]
        need(v.dtype == np.float32 and np.isfinite(v).all(), "ANNUAL_TENSOR")
        z = v.astype(float).reshape(cache.H, 3, width)[cache.AT]
        return z[1] - z[2]

    return contrast("base", 1).item(), np.r_[contrast("weight", 128), contrast("bias", 1)]


def states(p, guard, fold):
    arm = fold["arms"]["recent"]
    tag = arm["key"]
    start, end = read(arm["plan"]), read(arm["result"])

    def load(key, item):
        need(p["inputs"][key] == item["arrays"], "ANNUAL_PATH")
        return mom.a.load_named(item["arrays"], guard, tuple(item["array_headers"]))

    init = load(tag, read(p["starts"])["starts"][tag]["output"])
    prior, zero = head(init, "model_")
    need(
        not init["model_readout__close_weight"].any()
        and not init["model_readout__close_bias"].any()
        and cache.w.digest({k: v for k, v in init.items() if k.startswith("model_")})
        == start["initial_sha256"],
        "ANNUAL_ZERO",
    )
    heads = [zero]
    for key, item, cursor, digest in schedule(arm, start, end):
        data = load(key, item)
        m = json.loads(data["manifest"].tobytes())
        base, contrast = head(data, "sequence_model_")
        need(
            m["contract"] == start["trajectory"]
            and m["cursor"] == cursor
            and set(m["owners"]) == {"sequence"}
            and m["recipe"] == start["trajectory"]["post_hit_recipe"]
            and cache.w.digest(data) == digest
            and base == prior
            and np.array_equal(init["model_readout__close_base"], data["sequence_model_readout__close_base"]),
            "ANNUAL_STATE",
        )
        heads.append(contrast)
    need(digest == fold["weights"]["recent"], "ANNUAL_FINAL")
    return prior, np.stack(heads)


def decompose(x, prior, heads, gap, prob):
    need(
        x.shape == (len(gap), 128)
        and heads.shape[1:] == (129,)
        and not heads[0].any()
        and prob.shape == (len(gap), 3)
        and (prob > 0).all(),
        "ANNUAL_SHAPE",
    )
    final = x @ heads[-1, :-1] + heads[-1, -1] + prior
    err = float(np.max(abs(final - gap)))
    need(err < 1e-5 and np.max(abs(np.log(prob[:, 1]) - np.log(prob[:, 2]) - gap)) < 1e-12, "ANNUAL_REPLAY")
    jump = np.diff(heads, axis=0)
    terms = x @ jump[:, :-1].T + jump[:, -1]
    residue = float(np.max(abs(prior + terms.sum(1) - final)))
    need(residue < 1e-12, "ANNUAL_SUM")
    return terms, dict(replay=err, telescope=residue, bias=jump[:, -1].tolist(), prior=prior)


def margin(means, prior):
    return means[..., -1] - abs(prior) - np.abs(means[..., :-1]).sum(-1)


def panel(d, terms, prior, take, slots, wt=None):
    mask = take & d["issued"]
    v = terms[mask]
    up, down = (mask & (d["side"] == k) for k in (1, 2))
    row = dict(n=len(v), up=int(up.sum()), down=int(down.sum()))
    if not len(v):
        return row
    mu = v.mean(0)
    level = float(prior + mu.sum())
    original = float(d["recent"][mask].mean())
    need(abs(level - original) < 1e-5, "ANNUAL_LEVEL")
    row.update(means=mu.tolist(), sd=v.std(0).tolist(), original=original, margin=float(margin(mu, prior)))
    if up.any() and down.any():
        sep = terms[up].mean(0) - terms[down].mean(0)
        gap = float(d["recent"][up].mean() - d["recent"][down].mean())
        need(abs(gap - sep.sum()) < 2e-5, "ANNUAL_SEPARATION")
        row.update(separation=sep.tolist(), gap=gap)
    if wt is not None:
        row["interval"] = None
        if all(m.sum() >= 100 and len(np.unique(slots[m])) >= 8 for m in (up, down)):

            def total(z=None):
                return wt @ np.bincount(slots[mask], weights=z, minlength=wt.shape[1])

            count = total()
            if (count > 0).all():
                sampled = np.column_stack([total(z) / count for z in v.T])
                row["interval"] = blocks.summary(row["margin"], margin(sampled, prior), test=False)
    return row


def verdict(pages):
    failed, missing = [], []
    for y in ("2023", "2024"):
        page = pages[y]
        need(len(page["months"]) == 12, "ANNUAL_MONTHS")
        for k in PRIMARY:
            ci = page["groups"][k].get("interval")
            if ci is None:
                missing.append(y + "_" + k)
            elif ci["lo"] <= 0:
                failed.append(y + "_" + k)
        for k, v in page["months"].items():
            if not v["n"]:
                missing.append(k)
            elif v["margin"] <= 0:
                failed.append(k)
    return dict(
        status="FAIL" if failed else "UNRESOLVED" if missing else "FIXED_FEATURE_DOMINANCE_ONLY",
        stops=sorted(failed),
        missing=sorted(missing),
    )


LIMIT_NAME = "M5_FIRST_PASSAGE_POST_HIT_ANNUAL_LIMIT_20261223_001"
LIMIT_ROOT = h.EVIDENCE / LIMIT_NAME
LIMIT_PARENT = dict(
    path=str(ROOT / "TERMINAL.json"),
    sha256="74e7a7e1283f8d579a813337dd22d4e676588fcd3fe4368072325c64ded01c80",
)
LIMIT_QUALIFICATION = h.EVIDENCE / (LIMIT_NAME + "_SOURCE_QUALIFICATION.json")


def limit_protocol():
    return dict(
        scope="Mathematical envelope on the three original TRAIN folds only. No search for a parameter, predictions at alternative weights, model calls, optimization, DEV, TEST, selection or scaling.",
        method="For the overcalled direction count every possible recovery of a missed correct call under attenuation in [0,1]. The next lost correct call bounds the possible reduction of false calls. Disallow ties. Use exact binary rational comparisons. Record counts only.",
        check="Both original recalls must be protected. Bound is optimistic. A positive floor rules out removing all excess calls. Separately verify exact derivative of conditional logistic loss at zero attenuation against the published aggregate bounds. Increasing loss on either side excludes simultaneous preservation of side losses. 2022 single-year reference only.",
        uncertainty="Bounds deterministic on these rows. Paired 2.5 and 97.5 percentiles of the total loss derivative over consecutive four-week UTC blocks within each year. Require 100 outcomes and 100 calls per direction over eight weeks. No independent claims.",
        seed=blocks.SEED,
        draws=blocks.DRAWS,
        block_weeks=blocks.BLOCK,
    )


def followup(name, parent, terminal, qualification, spec, key):
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, p = read(ref(qualification)), read(ref(h.POLICY))
    goal = p["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    prog = goal["direction_program"]
    lane = scored.check.closed(p, parent, terminal)
    old = read(lane["plan"], h.EVIDENCE / (parent + "_PLAN.json"))
    result = read(lane["result"], h.EVIDENCE / parent / "RESULT.json")
    need(
        q["name"] == name
        and q["source_commit"] == head
        and q["protocol"] == spec
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == prog["first_comparison"]
        and not prog["launch_authority"]
        and not prog["regime_robustness"]["scale_authority"]
        and not prog["decade"]["scaling_authorized"]
        and lane["result"]
        == goal["evidence"]["post_hit_" + key]["result"]
        == prog["decade"][key + "_evidence"]
        and result["plan"] == lane["plan"]
        and len(old["inputs"]) == 15
        and old["maximum_invocations"] == 1
        and not any(
            old[k]
            for k in (
                "dev_scored",
                "training_authorized",
                "TEST_authorized",
                "selection",
                "optimizer_updates",
                "model_forwards",
            )
        ),
        "ANNUAL_SCOPE",
    )
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=parent)
    plan = dict(
        old,
        name=name,
        source_commit=head,
        qualification=ref(qualification),
        protocol=spec,
        parent_terminal=terminal,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        evidence=[
            q["host_observation"],
            *old["evidence"],
            old["parent_terminal"],
            old["parent_plan"],
            old["parent_result"],
            old["parent_final"],
        ],
        expected_boot=read(q["host_observation"])["boot"],
        output_root=str(h.EVIDENCE / name),
    )
    return plan, old, result, goal, q


def limit_plan():
    plan, old, result, goal, q = followup(
        LIMIT_NAME, NAME, LIMIT_PARENT, LIMIT_QUALIFICATION, limit_protocol(), "annual_head"
    )
    need(
        result["decision"]
        == verdict(result["pages"])
        == dict(status="FIXED_FEATURE_DOMINANCE_ONLY", stops=[], missing=[])
        and old["protocol"] == protocol()
        and old["parent_terminal"] == PARENT
        and q["bounds"] == goal["evidence"]["post_hit_annual_head"]["loss_bounds"],
        "LIMIT_SCOPE",
    )
    return dict(plan, bounds=q["bounds"])


def call_bound(gap, last, up):
    """On strict calls a retained recall caps losses by all potentially recovered hits."""
    from fractions import Fraction

    need(
        len(gap) == len(last) == len(up)
        and np.isfinite(gap).all()
        and np.isfinite(last).all()
        and (gap != 0).all()
        and up.dtype == bool,
        "LIMIT_GAP",
    )
    diff = int((gap > 0).sum()) - int(up.sum())
    g, z, truth = (gap, last, up) if diff >= 0 else (-gap, -last, ~up)
    possible = int((truth & (g < 0) & (z < g)).sum())

    # g - t*z changes sign only beyond t = g/z. No threshold is selected or saved.
    def crossings(mask):
        return [
            Fraction(float(g[i])) / Fraction(float(z[i])) for i in np.flatnonzero(mask & (g > 0) & (z > g))
        ]

    lost = sorted(crossings(truth))
    false = crossings(~truth)
    ceiling = sum(r < lost[possible] for r in false) if len(lost) > possible else len(false)
    return dict(
        excess=diff,
        possible_recovery=possible,
        at_risk=len(lost),
        false_at_risk=len(false),
        reduction_cap=min(abs(diff), ceiling),
        floor=max(0, abs(diff) - ceiling),
    )


def limit_panel(d, z, slots, wt, bound):
    mask = d["side"] > 0
    up = d["side"][mask] == 1
    g, last, week = d["recent"][mask], z[mask], slots[mask]
    need(blocks.counts(g, up, week)["supported"], "LIMIT_SUPPORT")
    prob = blocks.prob(g)
    slope = last * (up - prob)
    a, b = float(slope[up].mean()), -float(slope[~up].mean())
    average = float(slope.mean())
    curvature = float(np.mean(last**2 * prob * (1 - prob)))
    need(curvature > 0 and abs(average - (a * up.mean() - b * (~up).mean())) < 1e-12, "LIMIT_DERIVATIVE")
    if bound is not None:
        need(
            a >= max(bound["attenuate_up"], bound["alt_up"]) > 0
            and b >= max(bound["amplify_down"], bound["alt_down"]) > 0
            and bound["joint_lower"] <= average <= bound["joint_upper"],
            "LIMIT_BOUNDS",
        )
    draws = (wt @ np.bincount(week, weights=slope, minlength=wt.shape[1])) / (
        wt @ np.bincount(week, minlength=wt.shape[1])
    )
    interval = blocks.summary(average, draws, test=False)
    need(interval is not None, "LIMIT_INTERVAL")
    ordered = np.isin(d["state"][mask], (5, 6))
    return dict(
        n=len(up),
        calls=call_bound(g, last, up),
        negative=int((last < 0).sum()),
        positive=int((last > 0).sum()),
        attenuate_up=a,
        amplify_down=b,
        total=interval,
        curvature=curvature,
        ordered=int(ordered.sum()),
        ordered_slope=float(slope[ordered].mean()) if ordered.any() else None,
    )


def limit_decision(pages):
    blocked = [y for y in ("2023", "2024") if pages[y]["calls"]["floor"] > 0]
    return dict(status="POSITIVE_FLOOR_BOTH" if len(blocked) == 2 else "UNRESOLVED", positive_floor=blocked)


HOUR_NAME = "M5_FIRST_PASSAGE_POST_HIT_HOUR_CHANGE_20261223_001"
HOUR_ROOT = h.EVIDENCE / HOUR_NAME
HOUR_PARENT = dict(
    path=str(LIMIT_ROOT / "TERMINAL.json"),
    sha256="276dd3ff7f46d7b883a6a60fbc276e0fcecd227d969f1724c174850d397bdaf1",
)
HOUR_QUALIFICATION = h.EVIDENCE / (HOUR_NAME + "_SOURCE_QUALIFICATION.json")


def hour_protocol():
    return dict(
        scope="HOUR_CHANGE 001. Reuse three chronological TRAIN folds. July to December 2022, 2023 and 2024. The sole change is the difference between the original +60 direction logits exactly one hour apart, equivalent to the frozen projection of the hidden change. Keep original if either issue is unscheduled or the lag is absent. Reuse DIFIT controls and decision, require positive AUC change lower bound in 2024 and pooled too. No fitting, selection, model calls, DEV, TEST or scaling.",
        coverage="Same year and same model. Check the exact UTC match by two lookups. Count gaps, unscheduled and eligible rows. Require complete control and PCONTRAST replay, unchanged first and ordered forecasts.",
        reference=price.price_recipe()["decision"],
        support=price.protocol()["support"],
        uncertainty=price.protocol()["uncertainty"],
        seed=blocks.SEED,
        draws=blocks.DRAWS,
        block_weeks=blocks.BLOCK,
    )


def hour_plan():
    plan, old, result, goal, _ = followup(
        HOUR_NAME, LIMIT_NAME, HOUR_PARENT, HOUR_QUALIFICATION, hour_protocol(), "annual_limit"
    )
    other = goal["evidence"]["post_hit_difit"]
    need(
        result["decision"] == limit_decision(result["pages"])
        and result["decision"]["status"] == "POSITIVE_FLOOR_BOTH"
        and old["protocol"] == limit_protocol()
        and old["parent_terminal"] == LIMIT_PARENT
        and other["result"] == goal["direction_program"]["decade"]["difit_evidence"]
        and read(other["result"])["plan"] == other["plan"]
        and old["folds"] == read(other["plan"])["folds"],
        "HOUR_SCOPE",
    )
    plan.pop("bounds")
    plan["evidence"].extend([other["plan"], other["result"]])
    return dict(plan, reference=other["result"])


def hourly(t, issued, gap, x, w, start=0):
    hour = cache.DAY // 24
    need(
        t.ndim == 1
        and t.dtype == np.int64
        and 0 <= start < len(t)
        and (np.diff(t) > 0).all()
        and issued.dtype == bool
        and issued.shape == gap.shape == t.shape
        and np.isfinite(gap).all()
        and x.shape == (len(t), 128)
        and w.shape == (128,),
        "HOUR_INPUT",
    )
    before = np.searchsorted(t, t - hour)
    exists = t[before] == t - hour
    current = issued & (np.arange(len(t)) >= start)
    here = np.flatnonzero(exists & current & issued[before])
    past = before[here]
    i = np.flatnonzero(issued)
    j = np.flatnonzero(current)
    _, a, b = np.intersect1d(t[j], t[i] + hour, assume_unique=True, return_indices=True)
    need(np.array_equal(here, j[a]) and np.array_equal(past, i[b]) and (past < here).all(), "HOUR_MATCH")
    trial = gap.astype(np.float64, copy=True)
    trial[here] -= gap[past]
    proj = (x[here].astype(np.float64) - x[past]) @ w
    err = float(np.max(abs(proj - trial[here]), initial=0.0))
    need(err < 2e-5, "HOUR_PROJECTION")
    return trial, dict(
        scheduled=int(current.sum()),
        paired=len(here),
        missing=int((current & ~exists).sum()),
        unscheduled_lag=int((current & exists & ~issued[before]).sum()),
        replay=err,
    )


def hour_decision(pages, months):
    result = price.price_verdict(pages, months)
    for y in ("2024", "pooled"):
        ci = pages[y]["all"]["auc_change"]
        if ci is None:
            result["missing"].append(y + "_auc_interval")
        elif ci["lo"] <= 0:
            result["stops"].append(y + "_auc_interval")
    if result["stops"]:
        result["status"] = "FAIL"
    elif result["missing"]:
        result["status"] = "UNRESOLVED"
    return result


def hour_assess(p, rows, masks, coverage):
    prev = read(p["reference"])
    pages, months = price.assess(rows, masks, arms=("control", "trial", "pcontrast"))
    for group, original in [(months, prev["months"])] + [
        (pages[y], prev["pages"][y]) for y in mom.pool.WINDOWS
    ]:
        need(
            group.keys() == original.keys()
            and all(
                all(
                    v[k] == original[name][k]
                    for k in ("path", "rows", "n", "equal", "unscheduled", "unknown")
                )
                and all(v["arms"][k] == original[name]["arms"][k] for k in ("control", "pcontrast"))
                and all(
                    v["ordered"][k] == original[name]["ordered"][k] for k in ("n", "control", "pcontrast")
                )
                for name, v in group.items()
            ),
            "HOUR_CONTROLS",
        )
    for y, c in coverage.items():
        a = pages[y]["all"]
        need(
            c["scheduled"]
            == c["paired"] + c["missing"] + c["unscheduled_lag"]
            == a["rows"] - a["unscheduled"]
            and c["paired"] > 0,
            "HOUR_COVERAGE",
        )
    return dict(pages=pages, months=months, coverage=coverage, decision=hour_decision(pages, months))


def measure(p, guard):
    hour = p["name"] == HOUR_NAME
    rows, masks, coverage = {}, {}, {}
    limits = p["name"] == LIMIT_NAME
    previous = read(p["parent_result"])["pages"] if limits else None
    rng = np.random.default_rng(blocks.SEED)
    pages = {}
    for year, file in zip(cache.YEARS, cache.FILES, strict=True):
        y = str(year)
        entry = p["folds"][y]
        fold, source = read(entry["plan"]), read(entry["result"])
        d = mom.a.load_named(p["inputs"][entry["file"]], guard, mom.pool.first.KEYS)
        saved = mom.a.load_named(p["inputs"][file], guard, cache.KEYS)
        axis = entry["axis"]
        need(
            all(np.array_equal(saved[k], d[k]) for k in ("rows", "issue"))
            and scored.check.decade.digest(d["issue"]) == axis["issue_ns_sha256"]
            and scored.check.decade.digest(d["rows"]) == axis["source_rows_sha256"]
            and d["issue"][-1] + cache.DAY
            == axis["last_target_maturity_ns"]
            < mom.pool.first.init.warm.cut_ns(year + 1)
            and not ((d["side"] >= 0) & ~d["issued"]).any()
            and scored.tables(d, year) == source["table"],
            "ANNUAL_ROWS",
        )
        prior, heads = states(p, guard, fold)
        need((prior == d["recent_prior"]).all() and len(heads) == year - 2020, "ANNUAL_PRIOR")
        terms, meta = decompose(saved["hidden"], prior, heads, d["recent"], saved["probs"])
        if hour:
            _, later = price.r.prior.split(d["issue"], year)
            fields = ("issue", "issued", "side", "pcontrast", "recent_first", "recent_turn", "event", "state")
            rows[y] = {k: d[k][later] for k in fields}
            trial, coverage[y] = hourly(
                d["issue"], d["issued"], d["recent"], saved["hidden"], heads[-1, :-1], later.start
            )
            rows[y].update(control=d["recent"][later], trial=trial[later])
            masks[y] = {k: v[later] for k, v in blocks.masks(d, fold["cuts"], fold["limits"])}
            continue
        weeks = (d["issue"] + 3 * cache.DAY) // blocks.WEEK
        slots = weeks - weeks[0]
        wt = blocks.draws(int(slots[-1]) + 1, rng)
        if limits:
            original = previous[y]["groups"]["all"]
            check = panel(d, terms, prior, np.ones(len(terms), bool), slots)
            need(
                meta == previous[y]["meta"] and all(original[k] == v for k, v in check.items()),
                "LIMIT_REPLAY",
            )
            pages[y] = limit_panel(d, terms[:, -1], slots, wt, p["bounds"].get(y))
            continue
        groups, months = {}, {}
        old = source["analysis"]["groups"]
        for k, take in blocks.masks(d, fold["cuts"], fold["limits"]):
            need(scored.panel(d, take) == old[k]["report"], "ANNUAL_GROUP")
            groups[k] = panel(d, terms, prior, take, slots, wt if k in PRIMARY and year > 2022 else None)
        for m, sl in cache.w._issue_months(d["issue"], year).items():
            take = np.zeros(len(terms), bool)
            take[sl] = True
            months[m] = panel(d, terms, prior, take, slots)
        need(
            len(groups) == 50
            and len(months) == 12
            and set(groups) == set(old)
            and sum(v["n"] for v in months.values()) == groups["all"]["n"] == int(d["issued"].sum()),
            "ANNUAL_COVERAGE",
        )
        pages[y] = dict(meta=meta, groups=groups, months=months)
    results = (
        hour_assess(p, rows, masks, coverage)
        if hour
        else dict(pages=pages, decision=limit_decision(pages) if limits else verdict(pages))
    )
    need(
        not guard["denied_attempts"]
        and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()}
        and h.current_live_boot() == p["expected_boot"],
        "ANNUAL_COMPLETE",
    )
    return dict(
        **results,
        model_forwards=0,
        optimizer_updates=0,
        dev_scored=False,
        dev_fit=False,
        test_data_used=False,
        selection=False,
        training_authorized=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )


if __name__ == "__main__":
    limit = sys.argv[1:] == ["limit", "run"]
    hour = sys.argv[1:] == ["hour", "run"]
    if limit or hour:
        sys.argv.pop(1)
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "ANNUAL_ENTRY")
    q = read(ref(HOUR_QUALIFICATION if hour else LIMIT_QUALIFICATION if limit else QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "ANNUAL_BOOT")
    if hour:
        diag.execute(HOUR_NAME, HOUR_PARENT, hour_plan, measure, FIREWALL)
    elif limit:
        diag.execute(LIMIT_NAME, LIMIT_PARENT, limit_plan, measure, FIREWALL)
    else:
        diag.execute(NAME, PARENT, plan, measure, FIREWALL)
