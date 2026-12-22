"""Test whether within-clock TRAIN ranking translates to a causal score per issue."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_matched_clock_v1 as prior

pool = prior.pool

h, diag, need, read, ref = pool.h, pool.diag, pool.need, pool.read, pool.ref
boot, a, blocks, scored = pool.boot, pool.a, pool.blocks, pool.scored
NAME = "M5_FIRST_PASSAGE_POST_HIT_PRIOR_CLOCK_20261222_001"
PARENT_NAME = prior.NAME
PARENT = dict(
    path=str(prior.ROOT / "TERMINAL.json"),
    sha256="7b5795ec7e9adf7b36d0bd778e91a9091997ab276834bec7cd4f3b45b1ba77c9",
)
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
SCOPE = "Single causal TRAIN check. Score each issue once. With an earlier match use current frozen recent logit minus the mean of earlier matched logits. Otherwise retain raw. No conditioning on outcome availability. No refit, tuning, new model forwards, DEV, TEST, trading or scaling."
MODELS = ("candidate", "recent", "history", "pcontrast", "recent_prior")
METRICS = ("abs_bias", "brier", "log_loss", "balanced", "auc")


def protocol():
    return dict(
        scope=SCOPE,
        seed=blocks.SEED,
        draws=blocks.DRAWS,
        support=blocks.protocol()["support"],
        hypothesis="The higher relative score seen in matched pairs improves the individual +5 to +60 forecast before knowing either outcome.",
        history=prior.protocol()["match"],
        contrast="Use only earlier scheduled matches in the same TRAIN year. The logistic of the difference is a hypothesis. Ties remain ties. Cold starts keep raw. First and ordered opposite probabilities are untouched. Do not weight issues by counterpart count.",
        gate="One conjunction versus untouched recent. Require smaller absolute UP bias and both losses, no loss of balanced accuracy or AUC, on all known unequal issues and separately eligible issues every year and pooled. Require support for both sides. For all issues in 2024 and pooled also require one-sided 95 percent bounds on the improving side for all five metrics. Otherwise reject. Controls, monthly and regime panels descriptive only.",
        uncertainty="Pair the two scores in 10000 draws of four consecutive UTC weeks per validation year. Preserve all partial weeks, year sizes and ties. One row per decision. No search across groups.",
        limitation="Reused chronological TRAIN only. This is not a model fit, independent confirmation, economic evidence or permission to scale.",
    )


def frozen(policy):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    parent = scored.check.closed(policy, PARENT_NAME, PARENT)
    old = read(parent["plan"], prior.PLAN)
    out = read(parent["result"], prior.ROOT / "RESULT.json")
    folds, inputs, evidence = pool.folds(policy)
    need(
        parent["result"]
        == goal["evidence"]["post_hit_matched_clock"]["result"]
        == goal["direction_program"]["decade"]["matched_clock_evidence"]
        and old["protocol"] == prior.protocol()
        and old["folds"] == folds
        and out["plan"] == parent["plan"]
        and out["source_unchanged"]
        and all(old["inputs"][k] == v for k, v in inputs.items())
        and len(inputs) == 3
        and old["evidence"] == evidence
        and out["decision"]
        == prior.verdict(out["pages"])
        == dict(status="SUPPORTED_MATCHED_RANK_ONLY", stops=[])
        and not any(
            out[k] for k in ("model_forwards", "optimizer_updates", "dev_scored", "test_data_used")
        ),
        "PRIOR_CLOCK_PARENT",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=PARENT_NAME)
    return folds, inputs, evidence


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    parent = scored.check.closed(policy, PARENT_NAME, PARENT)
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
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"],
        "CLOCK_SCOPE",
    )
    results, inputs, evidence = frozen(policy)
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=evidence,
        folds=results,
        years=[job.YEAR for job in pool.FOLDS],
        axes={k: v["axis"] for k, v in results.items()},
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        expected_boot=read(q["host_observation"])["boot"],
        maximum_invocations=1,
        model_forwards=0,
        optimizer_updates=0,
        selection=False,
        training_authorized=False,
        dev_scored=False,
        TEST_authorized=False,
    )


def translate(issue, scheduled, direction, raw):
    week, lhs, rhs = prior.match(issue, scheduled, direction)
    need(
        raw.shape == issue.shape
        and np.isfinite(raw).all()
        and (issue[lhs] < issue[rhs]).all()
        and (lhs < rhs).all(),
        "PRIOR_CLOCK_ORDER",
    )
    n = np.bincount(rhs, minlength=len(raw))
    total = np.bincount(rhs, weights=raw[lhs], minlength=len(raw))
    use = n > 0
    z = raw.copy()
    z[use] -= total[use] / n[use]
    need(
        scheduled[use].all() and np.array_equal(z[~use], raw[~use]) and np.isfinite(z).all(),
        "PRIOR_CLOCK_COLD",
    )
    return z, use, week, lhs, rhs


def scores(d, mask):
    up = d["side"][mask] == 1
    return {k: scored.score.binary(d[k][mask], up) for k in MODELS}


def paired(d, mask, wt):
    page = scores(d, mask)
    up, week = d["side"][mask] == 1, d["week"][mask]
    weights = np.vstack([np.ones(wt.shape[1]), wt])
    m = weights.shape[1]

    def mean(ids, v):
        n = weights @ np.bincount(ids, minlength=m)
        s = weights @ np.bincount(ids, weights=v, minlength=m)
        return np.divide(s, n, out=np.full(len(n), np.nan), where=n > 0)

    def metrics(z):
        return dict(
            abs_bias=np.abs(mean(week, (z > 0).astype(float) - up)),
            brier=mean(week, (blocks.prob(z) - up) ** 2),
            log_loss=mean(week, np.logaddexp(0.0, np.where(up, -z, z))),
            balanced=(mean(week[up], z[up] > 0) + mean(week[~up], z[~up] < 0)) / 2,
            auc=blocks.weighted_auc(week, z, up, weights),
        )

    models = ("candidate", "recent")
    support = {k: blocks.counts(d[k][mask], up, week) for k in models}
    delta = {}
    if all(v["supported"] for v in support.values()):
        a, b = (metrics(d[k][mask]) for k in models)
        for k in METRICS:
            for owner, r in zip(models, (a, b), strict=True):
                ref = page[owner]
                need(
                    abs(r[k][0] - (abs(ref["up_bias"]) if k == "abs_bias" else ref[k])) < 1e-11,
                    "PRIOR_CLOCK_REPLAY",
                )
            gap = a[k] - b[k]
            ci = blocks.summary(gap[0], gap[1:], test=False)
            if ci is not None:
                ci["lower95"] = float(np.quantile(gap[1:], 0.05))
            delta[k] = ci
    return dict(scores=page, support=support, delta=delta)


def verdict(pages):
    stops = []
    for win in pool.WINDOWS:
        for subset in ("all", "eligible"):
            pane = pages[win][subset]
            label = win + "_" + subset
            if not all(pane["support"][k]["supported"] for k in ("candidate", "recent")):
                stops.append(label + "_support")
                continue
            for k in METRICS:
                x = pane["delta"][k]
                higher = k in ("balanced", "auc")
                if x is None or (x["point"] < 0 if higher else x["point"] >= 0):
                    stops.append(label + "_" + k)
                if (
                    subset == "all"
                    and win in ("2024", "pooled")
                    and (x is None or (x["lower95"] <= 0 if higher else x["upper95"] >= 0))
                ):
                    stops.append(label + "_" + k + "_bound")
    return dict(status="FAIL" if stops else "SUPPORTED_TRAIN_ONLY", stops=stops)


def panels(d, wt):
    known = d["side"] > 0
    return dict(
        all=paired(d, known, wt),
        eligible=paired(d, known & d["eligible"], wt),
        coverage=dict(
            scheduled=int(d["issued"].sum()),
            matched=int(d["eligible"].sum()),
            known=int(known.sum()),
            known_matched=int((known & d["eligible"]).sum()),
        ),
    )


def measure(p, guard):
    old = read(p["parent_result"])
    pages, months, groups = {}, {}, {}
    rng = np.random.default_rng(blocks.SEED)
    rows, draws, offset = [], [], 0
    for yr in pool.WINDOWS[:-1]:
        entry = p["folds"][yr]
        fold = read(entry["plan"])
        original = read(entry["result"])
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        issue = d["issue"]
        gap, use, week, left, right = translate(issue, d["issued"], d["context"][:, 0, 0], d["recent"])
        n = int(week[-1]) + 1
        digest = scored.check.decade.digest
        need(
            dict(weeks=n, issued=int(d["issued"].sum()), left=digest(left), right=digest(right))
            == old["axes"][yr]
            and len(left) == old["counts"][yr]["scheduled"]
            and digest(issue) == entry["axis"]["issue_ns_sha256"]
            and digest(d["rows"]) == entry["axis"]["source_rows_sha256"]
            and scored.tables(d, int(yr)) == original["table"],
            "PRIOR_CLOCK_INDEX",
        )
        d.update(week=week, candidate=gap, eligible=use)
        wt = blocks.draws(n, rng)
        pages[yr] = panels(d, wt)
        need(
            all(
                pages[yr]["all"]["scores"][k] == original["table"]["overall"]["direction"][k]
                for k in MODELS[1:]
            ),
            "PRIOR_CLOCK_SCORES",
        )
        for month, sl in scored.w._issue_months(issue, int(yr)).items():
            mask = np.zeros(len(gap), bool)
            mask[sl] = True
            months[month] = scores(d, mask & (d["side"] > 0))
        groups[yr] = {}
        for label, take in blocks.masks(d, fold["cuts"], fold["limits"]):
            mask = take & (d["side"] > 0)
            target = d["side"][mask] == 1
            panel = scores(d, mask)
            need(
                panel["recent"] == original["analysis"]["groups"][label]["report"]["direction"]["recent"],
                "PRIOR_CLOCK_GROUP",
            )
            supported = all(
                blocks.counts(d[k][mask], target, week[mask])["supported"] for k in ("candidate", "recent")
            )
            groups[yr][label] = dict(
                supported=supported, candidate=panel["candidate"], recent=panel["recent"]
            )
        rows.append(dict(week=week + offset, **{k: d[k] for k in (*MODELS, "side", "issued", "eligible")}))
        offset += n
        draws.append(wt)
    pooled = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
    pages["pooled"] = panels(pooled, np.column_stack(draws))
    need(
        len(months) == 36
        and all(len(v) == 50 for v in groups.values())
        and pages["pooled"]["coverage"]["known"] == 203026
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()}
        and p["expected_boot"] == h.current_live_boot(),
        "PRIOR_CLOCK_COMPLETE",
    )
    return dict(
        pages=pages,
        months=months,
        groups=groups,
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
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "PRIOR_CLOCK_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "PRIOR_CLOCK_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
