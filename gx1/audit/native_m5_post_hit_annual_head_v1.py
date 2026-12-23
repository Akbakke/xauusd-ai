"""Account for annual +60 readout changes on identical frozen TRAIN features."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import json
import sys
import numpy as np
import torch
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


class AnnualStep:
    """Use the guarded frozen-forward route for the two missing endpoints only."""

    h = h
    NAME = "M5_FIRST_PASSAGE_POST_HIT_ANNUAL_STEP_20261223_001"
    ROOT = h.EVIDENCE / NAME
    PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
    QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
    RUNTIME = h.EVIDENCE / (NAME + "_RUNTIME.json")
    PARENT = dict(
        path=str(HOUR_ROOT / "TERMINAL.json"),
        sha256="a619a116ea2b3603fd9adc4bcc1671a5cf152a9529db297cc235e09117c00f3d",
    )
    YEARS = (2023, 2024)
    FILES = ("BEFORE_2023.npz", "BEFORE_2024.npz")
    KEYS = ("rows", "issue", "history", "history_first", "history_turn", "hidden")
    CALLS = 555

    @staticmethod
    def protocol():
        return dict(
            scope="ANNUAL_STEP 001. Only the missing penultimate full-model predictions in F23R and F24R on the original 2023 and 2024 TRAIN rows. Test whether the last annual readout change dominates the hidden change toward UP under both orders of decomposition. Preserve all five clocks and compare both sides, first hit and ordered reversals. No fit, selection, DEV, TEST or scaling.",
            primary=list(PRIMARY),
            roles=dict(history="penultimate", recent="final"),
            accounting="Final minus penultimate +60 UP minus DOWN logit on all scheduled issues. Decompose once with final hidden and once with earlier hidden fixed. Verify both paths including bias, prior, and rounding. No predictions at mixed states.",
            gate="One conjunction. Require mean readout change above absolute mean hidden change by over 2e-5 in both orders every month and a paired 2.5 percentile over 2e-5 on both years and each of four regimes within each year. Require at least 100 known outcomes per side over eight weeks per interval. Missing support unresolved. Any failure rules out the dominance claim.",
            quality="Report both strict recalls, AUC, signed bias, losses, first and ordered hits and reversals on all original rows. 50 groups and 12 months per year. Paired metrics are penultimate minus final. All secondary statistics descriptive only. This diagnostic cannot select a checkpoint.",
            seed=blocks.SEED,
            draws=blocks.DRAWS,
            block_weeks=blocks.BLOCK,
            support=blocks.protocol()["support"],
            groups=blocks.protocol()["groups"],
        )

    @classmethod
    def plan(cls):
        p, prev, result, goal, q = followup(
            cls.NAME, HOUR_NAME, cls.PARENT, cls.QUALIFICATION, cls.protocol(), "hour_change"
        )
        live = read(ref(cls.RUNTIME))
        cache.cuda.core.future_cuda_require_runtime(live)
        host = read(q["host_observation"])
        boot.require_idle_queue(host["observation"], q["queued_maintenance"])
        original = goal["evidence"]["post_hit_annual_head"]
        origin = read(original["plan"])
        need(
            prev["protocol"] == hour_protocol()
            and prev["parent_terminal"] == HOUR_PARENT
            and result["decision"] == hour_decision(result["pages"], result["months"])
            and result["decision"]["status"] == "FAIL"
            and prev["inputs"] == origin["inputs"]
            and prev["folds"] == origin["folds"]
            and prev["starts"] == origin["starts"]
            and original["result"] == goal["direction_program"]["decade"]["annual_head_evidence"]
            and read(original["result"])["plan"] == original["plan"]
            and goal["direction_program"]["decade"]["one_epoch_gate"] == scored.ten.evaluation()
            and not host["training_authority"]
            and host["blocker_count"] == 0
            and live["source_commit"] == p["source_commit"]
            and all(host["boot"][k] == live[k] for k in ("physical_windows_boot_id", "wsl_boot_id")),
            "STEP_SOURCE",
        )
        folds = {str(y): prev["folds"][str(y)] for y in cls.YEARS}
        base = read(folds["2023"]["plan"])
        inputs = dict(archive=base["inputs"]["archive"])
        evidence = [*p["evidence"], ref(cls.RUNTIME), base["snapshot"], original["plan"], original["result"]]
        for y, entry in folds.items():
            fold = read(entry["plan"])
            arm = fold["arms"]["recent"]
            train, out = read(arm["plan"]), read(arm["result"])
            annual = list(schedule(arm, train, out))
            previous, final = annual[-2:]
            key = arm["key"]
            need(
                key == y + "_recent"
                and arm["result"] == goal["evidence"]["post_hit_f" + y[-2:] + "r"]["result"]
                and entry["axis"] == fold["axes"][y]
                and entry["axis"]["rows"] == mom.pool.first.year_contract(int(y))[0]
                and train["chronology"][y]["recent"]["last_target_maturity_ns"]
                < mom.pool.first.init.warm.cut_ns(int(y))
                <= entry["axis"]["first_issue_ns"]
                and entry["axis"]["last_target_maturity_ns"] < mom.pool.first.init.warm.cut_ns(int(y) + 1)
                and fold["execution"] == base["execution"]
                and fold["execution"]["guard_limits"] == cache.cuda.GUARD_LIMITS
                and previous[2] + train["schedule"][-1]["batches"] == final[2] == arm["steps"]
                and final[3] == fold["weights"]["recent"]
                and previous[3] != final[3]
                and train["starts"] == p["starts"]
                and train["inputs"][key] == prev["inputs"][key]
                and all(
                    v["snapshot"] == base["snapshot"]
                    and v["inputs"]["archive"] == inputs["archive"]
                    and v["cublas_workspace_config"] == ":4096:8"
                    and all(v["metadata"]["runtime"][k] == live[k] for k in ("gpu", "library_versions"))
                    for v in (fold, train)
                ),
                "STEP_FOLD:" + y,
            )
            inputs[key] = prev["inputs"][key]
            for tag, item, _, _ in annual:
                need(prev["inputs"][tag] == item["arrays"], "STEP_STATE")
                inputs[tag] = item["arrays"]
            for file in (entry["file"], "CLOCK_HEAD_" + y + ".npz"):
                inputs[file] = prev["inputs"][file]
            evidence.extend([arm["plan"], arm["result"], entry["plan"], entry["result"]])
        need(len(inputs) == len({v["path"] for v in inputs.values()}) == 12, "STEP_INPUTS")
        p.pop("model_forwards")
        p.pop("reference")
        return dict(
            p,
            folds=folds,
            inputs=inputs,
            years=list(cls.YEARS),
            annual_result=original["result"],
            axes={y: e["axis"] for y, e in folds.items()},
            snapshot=base["snapshot"],
            execution=base["execution"],
            evidence=list({b["path"]: b for b in evidence}.values()),
            runtime=ref(cls.RUNTIME),
            metadata=dict(runtime=live),
            cublas_workspace_config=":4096:8",
            output_names=list(cls.FILES),
            maximum_native_forwards=cls.CALLS,
        )

    @staticmethod
    def changes(before, after, heads, prior, g0, g1):
        """Return [output change, readout on final, hidden at old, readout on old, hidden at final]."""
        need(
            before.shape == after.shape == (len(g1), 128)
            and heads.shape == (2, 129)
            and g0.shape == g1.shape,
            "STEP_SHAPE",
        )
        x0, x1 = before.astype(float), after.astype(float)
        w0, w1 = heads[:, :-1]
        b0, b1 = heads[:, -1]
        err = max(
            float(np.max(abs(x @ w + b + prior - g))) for x, w, b, g in ((x0, w0, b0, g0), (x1, w1, b1, g1))
        )
        v = np.column_stack(
            (g1 - g0, x1 @ (w1 - w0) + (b1 - b0), (x1 - x0) @ w0, x0 @ (w1 - w0) + (b1 - b0), (x1 - x0) @ w1)
        )
        r1, r2 = v[:, 1] + v[:, 2], v[:, 3] + v[:, 4]
        need(err < 1e-5 and np.max(abs(r1 - r2)) < 1e-12 and np.max(abs(v[:, 0] - r1)) < 2e-5, "STEP_REPLAY")
        return v, err

    @staticmethod
    def attribution(d, v, take, slots, wt=None):
        mask = take & d["issued"]
        q = v[mask]
        out = dict(n=len(q))
        if not len(q):
            return out

        def margin(x):
            return np.minimum(x[..., 1] - abs(x[..., 2]), x[..., 3] - abs(x[..., 4]))

        mu = q.mean(0)
        out.update(means=mu.tolist(), margin=float(margin(mu)), toward_up=int((q[:, 0] > 0).sum()))
        if wt is not None:
            out["interval"] = None
            halves = [mask & (d["side"] == k) for k in (1, 2)]
            if all(m.sum() >= 100 and len(np.unique(slots[m])) >= 8 for m in halves):

                def total(z=None):
                    return wt @ np.bincount(slots[mask], weights=z, minlength=wt.shape[1])

                counts = total()
                if (counts > 0).all():
                    out["interval"] = blocks.summary(
                        out["margin"], margin(np.column_stack([total(z) / counts for z in q.T])), test=False
                    )
        return out

    @classmethod
    def assess(cls, d, fold, entry, v, original):
        year = fold["years"][0]
        masks = dict(blocks.masks(d, fold["cuts"], fold["limits"]))
        weeks, slots, wt = mom.pool.stratified([d["issue"]])
        groups = mom.pool.evaluate(d, masks, weeks, slots, wt)
        months = {}
        for k, sl in cache.w._issue_months(d["issue"], year).items():
            months[k] = scored.panel(d, sl)
            take = masks[k] = np.zeros(len(slots), bool)
            take[sl] = True
        old = read(entry["result"])
        effects = {}
        for k, take in masks.items():
            refpanel = old["table"]["months"][k] if k in months else old["analysis"]["groups"][k]["report"]
            r = months[k] if k in months else groups[k]["report"]
            part = original["months" if k in months else "groups"][k]
            a = effects[k] = cls.attribution(d, v, take, slots, wt if k in PRIMARY else None)
            need(
                r["issued"] == part["n"] == a["n"]
                and (not a["n"] or abs(a["means"][1] - part["means"][-1]) < 1e-11)
                and r["path"]["recent"] == refpanel["path"]["recent"]
                and all(
                    r["direction"][arm] == refpanel["direction"][arm]
                    for arm in ("recent", "pcontrast", "recent_prior")
                ),
                "STEP_CONTROL:" + k,
            )
        use = d["side"] > 0
        comp = cache.previous.paired(dict(d, candidate=d["history"], week=slots), use, wt)
        scores = groups["all"]["report"]["direction"]
        need(
            comp["scores"]["candidate"] == scores["history"]
            and comp["scores"]["recent"] == scores["recent"]
            and len(groups) == 50
            and len(months) == 12,
            "STEP_MATCH",
        )
        ordered = use & np.isin(d["state"], [5, 6])
        both = {k: scored.score.binary(d[k][ordered], d["side"][ordered] == 1) for k in ("history", "recent")}
        transitions = {}
        for side in (1, 2):
            mask = d["side"] == side
            idx = 3 * (1 + np.sign(d["history"][mask])) + (1 + np.sign(d["recent"][mask]))
            transitions[str(side)] = np.bincount(idx.astype(int), minlength=9).reshape(3, 3).tolist()
        return dict(
            groups=groups,
            months=months,
            effects=effects,
            delta=comp["delta"],
            ordered=both,
            transitions=transitions,
        )

    @classmethod
    def decision(cls, pages):
        failed, missing = [], []
        for y in map(str, cls.YEARS):
            part = pages[y]
            for k in PRIMARY:
                ci = part["effects"][k].get("interval")
                if ci is None:
                    missing.append(y + "_" + k)
                elif ci["lo"] <= 2e-5:
                    failed.append(y + "_" + k)
            for k in part["months"]:
                effect = part["effects"][k]
                if not effect["n"]:
                    missing.append(k)
                elif effect["margin"] <= 2e-5:
                    failed.append(k)
        return dict(
            status="FAIL" if failed else "UNRESOLVED" if missing else "READOUT_DOMINATES_BOTH_ORDERS",
            stops=sorted(failed),
            missing=sorted(missing),
        )

    @classmethod
    @torch.no_grad()
    def measure(cls, p, guard):
        a, pair = mom.a, mom.pool.first
        need(
            p["protocol"] == cls.protocol()
            and p["expected_boot"] == h.current_live_boot()
            and p["output_names"] == list(cls.FILES),
            "STEP_START",
        )
        a.reset()
        provider = scored.check.load_provider(p, "archive", guard)
        models, axes, tails, forecasts = {}, {}, {}, {}
        opened = {"archive"}
        for y, entry in p["folds"].items():
            fold = read(entry["plan"])
            rows, issue = scored.check.axis_rows(entry["axis"], int(y), provider, False)
            need(pair.init.decade.year_axis(y, rows, issue) == p["axes"][y], "STEP_AXIS")
            tails[y] = scored.check.check_tails(provider, rows, issue)
            axes[y] = rows, issue, a.clock(issue)
            models[y] = pair.restore(fold, guard, provider, "recent", penultimate=True)
            opened.update((y + "_recent", y + "_recent_" + str(int(y) - 2)))
        device = cache.cuda.core.future_cuda_seed_and_runtime(
            dict(recipe=dict(seed=pair.init.base.SEED), metadata=p["metadata"])
        )["device"]
        torch.set_num_threads(1)
        rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        calls = 0
        for y, (rows, issue, clock) in axes.items():
            model, before, prior = models.pop(y)
            actual, n = cache.level.unroll(
                model.to(device), provider, dict(source_rows=rows, issue_ns=issue), clock
            )
            need(n == (len(rows) + a.B - 1) // a.B and actual["prior"][0] == prior, "STEP_CALLS")
            a.bookend(model, before)
            del model, before
            forecasts[y] = dict(
                rows=rows,
                issue=issue,
                history=actual["raw"],
                history_first=actual["first"],
                history_turn=actual["turn"],
                hidden=actual["hidden"],
            )
            calls += n
            print("predicted", y, n, flush=True)
        need(
            calls == cls.CALLS
            and not models
            and torch.equal(rng[0], torch.get_rng_state())
            and torch.equal(rng[1], torch.cuda.get_rng_state())
            and not guard["denied_attempts"]
            and set(guard["physical_payload_opens"]) == {p["inputs"][k]["path"] for k in opened},
            "STEP_BEFORE_LABELS",
        )
        pages, outputs = {}, {}
        original = read(p["annual_result"])["pages"]
        for y, file in zip(axes, cls.FILES, strict=True):
            entry = p["folds"][y]
            fold = read(entry["plan"])
            data = forecasts.pop(y)
            item = outputs[file] = a.save(p, file, data)
            back = a.load_named(item["arrays"], guard, cls.KEYS)
            d = a.load_named(p["inputs"][entry["file"]], guard, pair.KEYS)
            saved = a.load_named(p["inputs"]["CLOCK_HEAD_" + y + ".npz"], guard, cache.KEYS)
            clock = axes[y][2]
            prior, heads = states(p, guard, fold)
            need(
                cache.w.digest(data) == cache.w.digest(back)
                and all(np.array_equal(d[k], src[k]) for k in ("issue", "rows") for src in (back, saved))
                and np.array_equal((clock[:, 0] & clock[:, cache.AT]).numpy(), d["issued"])
                and (d["recent_prior"] == prior).all()
                and scored.tables(d, int(y)) == read(entry["result"])["table"],
                "STEP_REFERENCE",
            )
            _, meta = decompose(saved["hidden"], prior, heads, d["recent"], saved["probs"])
            need(meta == original[y]["meta"], "STEP_FINAL")
            v, err = cls.changes(
                back["hidden"], saved["hidden"], heads[-2:], prior, back["history"], d["recent"]
            )
            combined = dict(
                d,
                history_prior=d["recent_prior"],
                **{k: back[k] for k in ("history", "history_first", "history_turn")},
            )
            pages[y] = dict(cls.assess(combined, fold, entry, v, original[y]), replay=err)
            print("scored", y, flush=True)
        out = dict(
            pages=pages,
            decision=cls.decision(pages),
            outputs=outputs,
            tails=tails,
            native_forwards=calls,
            model_weights_unchanged=True,
            control_exact=True,
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            optimizer_updates=0,
            gradient_calls=0,
            training_authorized=False,
            dev_scored=False,
            test_data_used=False,
            selection=False,
            scaling_authorized=False,
            independent_confirmation=False,
            economic_edge_proven=False,
        )
        cls.check_result(out, p)
        return out

    @classmethod
    def check_result(cls, out, p):
        pages = out["pages"]
        need(
            p["protocol"] == cls.protocol()
            and p["years"] == list(cls.YEARS)
            and set(pages) == set(map(str, cls.YEARS))
            and p["maximum_native_forwards"] == out["native_forwards"] == cls.CALLS
            and out["decision"] == cls.decision(pages)
            and out["control_exact"]
            and out["model_weights_unchanged"]
            and set(out["outputs"]) == set(cls.FILES)
            and 0 < out["cuda_peak_reserved_bytes"] <= cache.cuda.core.LARGER_VRAM_MAX
            and not any(
                out[k]
                for k in (
                    "optimizer_updates",
                    "gradient_calls",
                    "training_authorized",
                    "dev_scored",
                    "test_data_used",
                    "selection",
                    "scaling_authorized",
                    "independent_confirmation",
                    "economic_edge_proven",
                )
            ),
            "STEP_RESULT",
        )
        for year, file in zip(cls.YEARS, cls.FILES, strict=True):
            y = str(year)
            page = pages[y]
            old = read(p["folds"][y]["result"])["table"]["overall"]
            now = page["groups"]["all"]["report"]
            need(
                set(out["outputs"][file]["array_headers"]) == set(cls.KEYS)
                and len(out["tails"][y]) == 5
                and len(page["months"]) == 12
                and len(page["groups"]) == 50
                and len(page["effects"]) == 62
                and now["direction"]["recent"] == old["direction"]["recent"]
                and now["path"]["recent"] == old["path"]["recent"]
                and all(
                    now["direction"][arm][k] == sum(m["direction"][arm][k] for m in page["months"].values())
                    for arm in ("history", "recent")
                    for k in ("correct", "up_calls", "n", "ties", "up")
                ),
                "STEP_TOTALS",
            )
        return True


SIGNAL_NAME = "M5_FIRST_PASSAGE_POST_HIT_ANNUAL_SIGNAL_20261223_001"
SIGNAL_ROOT = h.EVIDENCE / SIGNAL_NAME
SIGNAL_QUALIFICATION = h.EVIDENCE / (SIGNAL_NAME + "_SOURCE_QUALIFICATION.json")
SIGNAL_PARENT = dict(
    path=str(AnnualStep.ROOT / "TERMINAL.json"),
    sha256="99fb56a006369a51c6704ac796ec7c5f090499d48aa124f4793af5408bd4043d",
)


def signal_protocol():
    return dict(
        scope="ANNUAL_SIGNAL 001. Reuse frozen F23R and F24R TRAIN forecasts and hidden arrays only. Attribute within-month changes in UP versus DOWN mean +60 logit separation to the readout and hidden signals in both orders. No mixed predictions, fit, selection, DEV, TEST or scaling.",
        statistic="Sum UP minus DOWN differences over all opposing pairs within each UTC month, divided by total pairs. Recompute pair counts inside each four-week resample. No cross-month pairs. A constant cancels.",
        columns=[
            "history",
            "recent",
            "total_change",
            "readout_final",
            "hidden_early",
            "readout_early",
            "hidden_final",
        ],
        gate="Two component claims. For either require a strictly positive one-sided lower 2.5 percentile in both years under both orders and positive point estimates in each of four regimes. Bonferroni across components, conjunction within each. No inference on ranking or retraining.",
        support="Known unequal +5/+60 outcomes. Require at least 100 per side over eight UTC weeks per year and regime and 100 per side each full month. No pairs in a draw or insufficient support means unresolved. Regime intervals descriptive.",
        primary=list(PRIMARY),
        seed=blocks.SEED,
        draws=blocks.DRAWS,
        block_weeks=blocks.BLOCK,
    )


def signal_plan():
    # Inherit the CPU-only contract. The immediate predecessor supplies the two saved states.
    p, prev, _, goal, _ = followup(
        SIGNAL_NAME, HOUR_NAME, AnnualStep.PARENT, SIGNAL_QUALIFICATION, signal_protocol(), "hour_change"
    )
    lane = scored.check.closed(read(ref(h.POLICY)), AnnualStep.NAME, SIGNAL_PARENT)
    old, result = read(lane["plan"]), read(lane["result"])
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=AnnualStep.NAME)
    inputs = {k: v for k, v in old["inputs"].items() if k != "archive"}
    need(
        AnnualStep.check_result(result, old)
        and result["decision"] == dict(status="READOUT_DOMINATES_BOTH_ORDERS", stops=[], missing=[])
        and result["plan"] == lane["plan"]
        and lane["result"]
        == goal["evidence"]["post_hit_annual_step"]["result"]
        == goal["direction_program"]["decade"]["annual_step_evidence"]
        and old["parent_plan"] == p["parent_plan"]
        and old["parent_terminal"] == AnnualStep.PARENT
        and old["parent_result"] == p["parent_result"]
        and old["starts"] == prev["starts"]
        and old["annual_result"] == goal["evidence"]["post_hit_annual_head"]["result"]
        and old["folds"] == {str(y): prev["folds"][str(y)] for y in AnnualStep.YEARS}
        and all(prev["inputs"][k] == v for k, v in inputs.items()),
        "SIGNAL_SOURCE",
    )
    inputs.update({k: result["outputs"][k]["arrays"] for k in AnnualStep.FILES})
    need(len(inputs) == len({b["path"] for b in inputs.values()}) == 13, "SIGNAL_INPUTS")
    p.pop("reference")
    return dict(
        p,
        parent_terminal=SIGNAL_PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        inputs=inputs,
        folds=old["folds"],
        years=old["years"],
        annual_result=old["annual_result"],
        evidence=old["evidence"] + [p["evidence"][0]],
    )


def separation(side, values, month, slots, wt, take):
    """Within-month contrast using week counts, without expanding every UP x DOWN pair."""
    valid = take & (side > 0)
    need(
        values.shape == (len(side), 7)
        and np.isfinite(values[valid]).all()
        and np.isin(side[valid], (1, 2)).all()
        and ((month >= 0) & (month < 12)).all(),
        "SIGNAL_ROWS",
    )
    sums = np.zeros((wt.shape[1], 12, 2, 8))
    np.add.at(
        sums,
        (slots[valid], month[valid], side[valid] - 1),
        np.column_stack((np.ones(valid.sum()), values[valid])),
    )
    # Column zero counts outcomes. Empty months in any draw carry zero weight.
    obs = sums.sum(0)
    by_month = obs[:, :, 0].astype(int)
    sizes = by_month.sum(0)
    out = dict(
        counts=by_month.tolist(),
        weeks=[len(np.unique(slots[valid & (side == k)])) for k in (1, 2)],
        intervals=None,
    )
    sample = (wt @ sums.reshape(len(sums), -1)).reshape(-1, 12, 2, 8)
    up, dn = np.concatenate([obs[None], sample]).transpose(2, 0, 1, 3)
    weights = up[:, :, :1] * dn[:, :, :1]
    diff = up[:, :, 1:] * dn[:, :, :1] - dn[:, :, 1:] * up[:, :, :1]
    denom = weights.sum(1)
    out["pairs"] = int(denom[0, 0])
    out["months"] = [(d / w).tolist() if w[0] else None for d, w in zip(diff[0], weights[0], strict=True)]
    if min(sizes) < 100 or min(out["weeks"]) < 8 or not (denom > 0).all():
        return out
    gaps = diff.sum(1) / denom
    need(
        np.max(abs(gaps[:, 1] - gaps[:, 0] - gaps[:, 2])) < 1e-11
        and np.max(abs(gaps[:, 3] + gaps[:, 4] - gaps[:, 5] - gaps[:, 6])) < 1e-11
        and np.max(abs(gaps[:, 2] - gaps[:, 3] - gaps[:, 4])) < 4e-5,
        "SIGNAL_IDENTITIES",
    )
    out["intervals"] = {
        k: blocks.summary(z[0], z[1:], test=False)
        for k, z in zip(signal_protocol()["columns"], gaps.T, strict=True)
    }
    return out


def signal_decision(pages):
    result = {}
    for kind, terms in (
        ("readout", ("readout_early", "readout_final")),
        ("hidden", ("hidden_early", "hidden_final")),
    ):
        stops, missing = [], []
        for y in map(str, AnnualStep.YEARS):
            for k in PRIMARY:
                panel = pages[y]["groups"][k]
                if k == "all" and np.min(panel["counts"]) < 100:
                    missing.append(y + "_months")
                if panel["intervals"] is None:
                    missing.append(y + "_" + k)
                    continue
                for term in terms:
                    item = panel["intervals"][term]
                    if item["point"] <= 0 or (k == "all" and item["lo"] <= 0):
                        stops.append(y + "_" + k + "_" + term)
        result[kind] = dict(
            status="FAIL" if stops else "UNRESOLVED" if missing else "CONSISTENT",
            stops=stops,
            missing=missing,
        )
    return result


def signal_page(p, guard, y, d, saved, heads, prior, slots, wt, fold, previous):
    back = mom.a.load_named(p["inputs"]["BEFORE_" + y + ".npz"], guard, AnnualStep.KEYS)
    need(all(np.array_equal(d[k], back[k]) for k in ("rows", "issue")), "SIGNAL_AXIS")
    v, err = AnnualStep.changes(
        back["hidden"], saved["hidden"], heads[-2:], prior, back["history"], d["recent"]
    )
    need(abs(err - previous["replay"]) < 1e-12, "SIGNAL_REPLAY")
    combined = dict(
        d,
        history_prior=d["recent_prior"],
        **{k: back[k] for k in ("history", "history_first", "history_turn")},
    )
    values = np.column_stack((back["history"], d["recent"], v))
    idx = np.full(len(v), -1, int)
    months = cache.w._issue_months(d["issue"], int(y))
    for k, sl in months.items():
        idx[sl] = int(k[-2:]) - 1
        need(scored.panel(combined, sl) == previous["months"][k], "SIGNAL_MONTH")
    groups = {}
    for k, take in blocks.masks(d, fold["cuts"], fold["limits"]):
        if k not in PRIMARY:
            continue
        r = previous["groups"][k]["report"]
        panel = groups[k] = separation(d["side"], values, idx, slots, wt, take)
        need(
            scored.panel(combined, take) == r
            and np.array_equal(np.sum(panel["counts"], axis=0), [r["up"], r["down"]]),
            "SIGNAL_GROUP",
        )
    original = read(p["annual_result"])["pages"][y]["months"]
    for k, sl in months.items():
        i = int(k[-2:]) - 1
        m = groups["all"]["months"][i]
        a = original[k]
        need(groups["all"]["counts"][i] == [a["up"], a["down"]], "SIGNAL_COUNTS")
        if m is not None:
            need(abs(m[1] - a["gap"]) < 1e-11 and abs(m[3] - a["separation"][-1]) < 1e-11, "SIGNAL_MATCH")
    return dict(groups=groups, replay=err)


def measure(p, guard):
    signal = p["name"] == SIGNAL_NAME
    hour = p["name"] == HOUR_NAME
    rows, masks, coverage = {}, {}, {}
    limits = p["name"] == LIMIT_NAME
    previous = read(p["parent_result"])["pages"] if limits or signal else None
    rng = np.random.default_rng(blocks.SEED)
    pages = {}
    for year, file in zip(cache.YEARS, cache.FILES, strict=True):
        if signal and year not in AnnualStep.YEARS:
            continue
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
        if signal:
            pages[y] = signal_page(p, guard, y, d, saved, heads, prior, slots, wt, fold, previous[y])
            continue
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
        else dict(
            pages=pages,
            decision=signal_decision(pages)
            if signal
            else limit_decision(pages)
            if limits
            else verdict(pages),
        )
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
    signal = sys.argv[1:] == ["signal", "run"]
    if limit or hour or signal:
        sys.argv.pop(1)
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "ANNUAL_ENTRY")
    q = read(
        ref(
            SIGNAL_QUALIFICATION
            if signal
            else HOUR_QUALIFICATION
            if hour
            else LIMIT_QUALIFICATION
            if limit
            else QUALIFICATION
        )
    )
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "ANNUAL_BOOT")
    if signal:
        diag.execute(SIGNAL_NAME, SIGNAL_PARENT, signal_plan, measure, FIREWALL)
    elif hour:
        diag.execute(HOUR_NAME, HOUR_PARENT, hour_plan, measure, FIREWALL)
    elif limit:
        diag.execute(LIMIT_NAME, LIMIT_PARENT, limit_plan, measure, FIREWALL)
    else:
        diag.execute(NAME, PARENT, plan, measure, FIREWALL)
