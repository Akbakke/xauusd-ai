"""Identify the source of the apparent next-week benefit of the frozen marginal head."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import json
import sys
import torch
import numpy as np
from gx1.audit import native_m5_post_hit_clock_grad_v1 as prior

pool = prior.pool

h, diag, need, read, ref = pool.h, pool.diag, pool.need, pool.read, pool.ref
boot, a, blocks, scored = pool.boot, pool.a, pool.blocks, pool.scored
NAME = "M5_FIRST_PASSAGE_POST_HIT_CLOCK_MOMENTS_20261222_001"
PARENT_NAME = prior.NAME
PARENT = dict(
    path=str(prior.ROOT / "TERMINAL.json"),
    sha256="ea3afab10abda69975903dcb16656559f6a2dd798b154ccc78a41d02664fa1b2",
)
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
SCOPE = "On unchanged earlier-only TRAIN probes isolate the current marginal gradient against an explicit zero gradient with identical incoming AdamW moments. No update, model forward, fitting, tuning, DEV, TEST, trading or scaling."
KEYS = ("original", "carry", "ordinary")


def protocol():
    return dict(
        scope=SCOPE,
        seed=blocks.SEED,
        draws=blocks.DRAWS,
        optimizer=prior.w.OPT,
        split=prior.protocol()["split"],
        uncertainty=prior.protocol()["uncertainty"],
        hypothesis="The ordinary +60 proposal improves next-week direction because of preceding-week observations, beyond the stored AdamW carry.",
        control="Original model, explicit zero gradient through the same one-step AdamW equations with both moments and step, then ordinary gradient at identical state. The first contrast is carry, the second includes the new gradient and its effect on both moment updates. No assignments or backpropagation. One comparison per issue.",
        gate="For ordinary versus carry require better log loss, Brier and AUC for each year and pooled. Paired 95 percent intervals wholly improving in 2024 and pooled. No point deterioration in balanced accuracy or absolute UP bias or log losses on UP, DOWN and ordered outcomes in any year or pooled. Require both sides supported. Carry and total versus original are attribution only. No choice among arms.",
        limitation="Secondary analysis after observing the ordinary versus frozen difference. No re-use of the failed auxiliary. Earlier-only TRAIN. Local weekly head proposals, no change of model, deployment, training decision, economic or independent claim.",
    )


def frozen(policy):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    parent = scored.check.closed(policy, PARENT_NAME, PARENT)
    old = read(parent["plan"], prior.PLAN)
    out = read(parent["result"], prior.ROOT / "RESULT.json")
    folds, inputs, evidence = pool.folds(policy)
    need(
        parent["result"]
        == goal["evidence"]["post_hit_clock_grad"]["result"]
        == goal["direction_program"]["decade"]["clock_grad_evidence"]
        and out["plan"] == parent["plan"]
        and out["source_unchanged"]
        and old["folds"] == folds
        and old["protocol"] == prior.protocol()
        and prior.check_result(out, old)
        and out["decision"]["status"] == "FAIL"
        and all(old["inputs"][k] == v for k, v in inputs.items()),
        "CARRY_PARENT",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=PARENT_NAME)
    for year, file in zip(prior.YEARS, prior.FILES, strict=True):
        key = str(year)
        fold = read(folds[key]["plan"])
        arm = fold["arms"]["recent"]
        name = arm["key"] + "_final"
        origin = pool.first.pcfit.source(year)[0]
        need(
            old["inputs"][name]
            == fold["inputs"]["recent"]
            == read(arm["result"])["outputs"][origin.CHECKPOINT]["arrays"]
            and read(arm["plan"])["chronology"][key]["recent"]["last_target_maturity_ns"]
            < folds[key]["axis"]["first_issue_ns"],
            "CARRY_CHECKPOINT",
        )
        evidence.extend([arm["plan"], arm["result"]])
        inputs[name] = old["inputs"][name]
        inputs[file] = out["outputs"][file]["arrays"]
        h.typed(inputs[file], prior.ROOT / file)
    need(len(inputs) == len({v["path"] for v in inputs.values()}) == 9, "CARRY_INPUTS")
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
        "CARRY_SCOPE",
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


def readout(p, guard, fold, year):
    arm = fold["arms"]["recent"]
    origin = pool.first.pcfit.source(year)[0]
    item = read(arm["result"])["outputs"][origin.CHECKPOINT]
    data = a.load_named(p["inputs"][arm["key"] + "_final"], guard, tuple(item["array_headers"]))
    manifest = json.loads(data["manifest"].tobytes())
    names = manifest["owners"]["sequence"]
    step = arm["steps"]
    need(
        prior.w.digest(data) == fold["weights"]["recent"]
        and manifest["cursor"] == step
        and manifest["contract"] == read(arm["plan"])["trajectory"],
        "CARRY_STATE",
    )
    groups = [[], [], []]
    for kind in ("close_weight", "close_bias"):
        name = "readout." + kind
        slot = "sequence_adam_" + str(names.index(name)) + "_"
        need(names.count(name) == 1 and data[slot + "step"].item() == step, "CARRY_OWNER")
        for dest, k in zip(
            groups, ("sequence_model_readout__" + kind, slot + "exp_avg", slot + "exp_avg_sq"), strict=True
        ):
            dest.append(torch.from_numpy(data[k]).reshape(prior.H, 3, -1)[prior.AT])
    theta, m, v = (torch.cat(vec, 1) for vec in groups)
    need(
        all(
            z.shape == (3, 129) and z.dtype == torch.float32 and torch.isfinite(z).all()
            for z in (theta, m, v)
        )
        and (v >= 0).all(),
        "CARRY_FINITE",
    )
    return theta, m, v, step


def marginal(features, prob, side):
    # Independent closed form of the original masked three-way gradient.
    mask = side >= 0
    errors = prob - np.eye(3)[np.maximum(side, 0)]
    errors[~mask] = 0
    g = torch.from_numpy(errors).T @ features / (len(side) * prior.H)
    need(
        torch.isfinite(g).all() and g.norm() < prior.w.CLIP and g.sum(0).abs().max() < 1e-12,
        "CARRY_GRADIENT",
    )
    return g


def proposal(params, grad, x):
    theta, m, v, step = params
    delta = prior.adam.directions(theta, m, v, step, grad.float())[-1]
    return (x @ (delta[1] - delta[2])).numpy()


def replay(d, data, params, year, cycles):
    x = torch.from_numpy(np.column_stack([data["hidden"], np.ones(len(d["issue"]))]))
    t = params[0].double()
    gap = (x @ (t[1] - t[2])).numpy() + d["recent_prior"]
    prob = data["probs"]
    need(
        np.max(abs(gap - d["recent"])) < 1e-5
        and np.max(abs(np.log(prob[:, 1]) - np.log(prob[:, 2]) - d["recent"])) < 1e-12,
        "CARRY_LOGITS",
    )
    pieces = []
    for (src, dst), record in zip(prior.schedule(d["issue"], year), cycles, strict=True):
        step = marginal(x[src], prob[src], d["side"][src])
        need(
            abs(float(step.norm()) - record["ordinary_norm"]) < 1e-12
            and d["issue"][src.stop - 1] + prior.DAY
            == record["last_mature_ns"]
            < d["issue"][dst.start]
            == record["first_probe_ns"],
            "CARRY_MATURITY",
        )
        original = d["recent"][dst]
        carry = original + proposal(params, torch.zeros_like(step), x[dst])
        ordinary = original + proposal(params, step, x[dst])
        pieces.append(
            dict(
                original=original,
                carry=carry,
                ordinary=ordinary,
                week=np.full(len(original), record["cycle"], dtype=np.int64),
                **{
                    k: d[k][dst]
                    for k in ("issue", "side", "issued", "state", "history", "pcontrast", "recent_prior")
                },
            )
        )
    return {k: np.concatenate([v[k] for v in pieces]) for k in pieces[0]}


def report(d, wt):
    valid = d["side"] > 0
    up = d["side"][valid] == 1
    ordered = np.isin(d["state"][valid], [5, 6])
    scores = {k: scored.score.binary(d[k][valid], up) for k in KEYS}
    subsets = {k: prior.losses(d[k][valid], up, ordered) for k in KEYS}
    changes = {}
    for name, lhs, rhs in (
        ("carry", "carry", "original"),
        ("current", "ordinary", "carry"),
        ("total", "ordinary", "original"),
    ):
        panel = prior.previous.paired(dict(d, candidate=d[lhs], recent=d[rhs]), valid, wt)
        need(
            panel["scores"]["candidate"] == scores[lhs] and panel["scores"]["recent"] == scores[rhs],
            "CARRY_ESTIMATOR",
        )
        changes[name] = dict(
            delta=panel["delta"],
            support=panel["support"],
            flips=int(np.count_nonzero(np.sign(d[lhs][valid]) != np.sign(d[rhs][valid]))),
            correct=scores[lhs]["correct"] - scores[rhs]["correct"],
        )
    return dict(scores=scores, subsets=subsets, changes=changes)


def decision(pages):
    # Reuse the same conjunction, now testing ordinary minus zero current gradient.
    recoded = {}
    for year, r in pages.items():
        current = r["changes"]["current"]
        recoded[year] = dict(
            support=dict(control=current["support"]["recent"], trial=current["support"]["candidate"]),
            delta=current["delta"],
            subsets=dict(control=r["subsets"]["carry"], trial=r["subsets"]["ordinary"]),
        )
    return prior.verdict(recoded)


def verify(report, reference):
    for name, key in (("original", "original"), ("ordinary", "control")):
        old = reference[key]
        new = report[name]
        need(
            old.keys() == new.keys()
            and all(
                abs(old[k] - new[k]) < 1e-11 if isinstance(old[k], float) else old[k] == new[k] for k in old
            ),
            "CARRY_REPLAY",
        )


@torch.no_grad()
def measure(p, guard):
    torch.set_num_threads(1)
    old = read(p["parent_result"])
    pages, months = {}, {}
    rows, draws = [], []
    rng = np.random.default_rng(blocks.SEED)
    for year, file in zip(prior.YEARS, prior.FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        fold = read(entry["plan"])
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        data = a.load_named(p["inputs"][file], guard, prior.KEYS)
        need(
            all(np.array_equal(d[k], data[k]) for k in ("issue", "rows"))
            and scored.check.decade.digest(d["issue"]) == entry["axis"]["issue_ns_sha256"]
            and scored.check.decade.digest(d["rows"]) == entry["axis"]["source_rows_sha256"]
            and scored.tables(d, year) == read(entry["result"])["table"],
            "CARRY_AXIS",
        )
        sample = replay(d, data, readout(p, guard, fold, year), year, old["cycles"][key])
        wt = blocks.draws(prior.CYCLES, rng)
        pages[key] = report(sample, wt)
        verify(pages[key]["scores"], old["pages"][key]["scores"])
        for m, sl in prior.w._issue_months(sample["issue"], year).items():
            mask = sample["side"][sl] > 0
            months[m] = {
                k: scored.score.binary(sample[k][sl][mask], sample["side"][sl][mask] == 1) for k in KEYS
            }
            verify(months[m], old["months"][m])
        rows.append(dict(sample, week=sample["week"] + len(draws) * prior.CYCLES))
        draws.append(wt)
    joint = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    pages["pooled"] = report(joint, np.column_stack(draws))
    verify(pages["pooled"]["scores"], old["pages"]["pooled"]["scores"])
    need(
        len(months) == 36
        and pages["pooled"]["scores"]["ordinary"]["n"] == 99973
        and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()}
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"],
        "CARRY_COMPLETE",
    )
    return dict(
        pages=pages,
        months=months,
        decision=decision(pages),
        model_forwards=0,
        optimizer_updates=0,
        gradient_calls=0,
        analytic_gradients=3 * prior.CYCLES,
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
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "CLOCK_MOMENTS_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "CLOCK_MOMENTS_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
