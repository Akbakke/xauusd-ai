"""Account for annual +60 readout changes on identical frozen TRAIN features."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import json
import sys
import numpy as np
from gx1.audit import native_m5_post_hit_clock_moments_v1 as mom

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


def measure(p, guard):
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
        weeks = (d["issue"] + 3 * cache.DAY) // blocks.WEEK
        slots = weeks - weeks[0]
        wt = blocks.draws(int(slots[-1]) + 1, rng)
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
    need(
        not guard["denied_attempts"]
        and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()}
        and h.current_live_boot() == p["expected_boot"],
        "ANNUAL_COMPLETE",
    )
    return dict(
        pages=pages,
        decision=verdict(pages),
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
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "ANNUAL_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "ANNUAL_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
