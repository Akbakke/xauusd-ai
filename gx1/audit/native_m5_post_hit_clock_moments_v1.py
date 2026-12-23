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


CENTER_NAME = "M5_FIRST_PASSAGE_POST_HIT_CLOCK_CENTER_20261223_001"
CENTER_ROOT = h.EVIDENCE / CENTER_NAME
CENTER_QUALIFICATION = h.EVIDENCE / (CENTER_NAME + "_SOURCE_QUALIFICATION.json")
CENTER_PARENT = dict(
    path=str(h.EVIDENCE / "M5_FIRST_PASSAGE_POST_HIT_AGREEMENT_20261223_001" / "TERMINAL.json"),
    sha256="663c991f4c063514129f2ab4e8e6d8eed17bac385eebdc7b1cf985aa09ef9e6e",
)


def center_protocol():
    return dict(
        scope="One analytical +60 readout displacement at frozen TRAIN checkpoints. No model calls, updates, DEV, TEST, selection or scaling.",
        hypothesis="Removing only the common directional residual will reduce later absolute bias without losing either recall.",
        change="Subtract the source-week mean of conditional UP probability minus the UP indicator on known unequal pairs only. Preserve the marginal equality derivative, unknown mask and denominator. No subtraction at inference.",
        control=prior.protocol()["control"],
        split=prior.protocol()["split"],
        gate=prior.protocol()["gate"]
        + " Require strictly smaller absolute bias and neither recall lower in each year and pooled. No ties. Require both outcomes and calls at least 100 each over eight probes. Retain 50 issue groups descriptively. Weak coverage remains unresolved.",
        uncertainty=prior.protocol()["uncertainty"],
        seed=blocks.SEED,
        draws=blocks.DRAWS,
        optimizer=prior.w.OPT,
        limitation=prior.protocol()["limitation"],
    )


PROJECT_NAME = "M5_FIRST_PASSAGE_POST_HIT_CLOCK_PROJECT_20261223_001"
PROJECT_ROOT = h.EVIDENCE / PROJECT_NAME
PROJECT_QUALIFICATION = h.EVIDENCE / (PROJECT_NAME + "_SOURCE_QUALIFICATION.json")
PROJECT_PARENT = dict(
    path=str(h.EVIDENCE / "M5_FIRST_PASSAGE_POST_HIT_ANNUAL_SIGNAL_20261223_001" / "TERMINAL.json"),
    sha256="b4072da713fc87cf951fcf377c8d5f923d366d56ef858af80de823fb12d20c74",
)


def project_protocol():
    return dict(
        center_protocol(),
        scope="CLOCK_PROJECT 001. On the same 78 TRAIN week pairs as CLOCK_GRAD, remove only the component of the AdamW +60 weight contrast update parallel to the scheduled source-week mean of the hidden vector. Preserve the bias update, gradient, moments and other outputs. Apply the exact CLOCK_CENTER gates. No model calls, updates, threshold choice, DEV, TEST or scaling.",
        hypothesis="An ordinary AdamW weight step moves the whole distribution of UP versus DOWN log odds. Suppress that component after adaptive scaling to reduce bias without loss of discrimination or either recall.",
        change="Use actual FP32 AdamW displacement. In double precision project only its UP minus DOWN weight difference onto the orthogonal complement of the scheduled source hidden mean. Keep the bias step and the equality and common terms intact. Apply to the next week once. No use of next-week inputs for the projection.",
    )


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


def plan(*, center=False, project=False):
    name = CENTER_NAME if center else NAME
    qualification = CENTER_QUALIFICATION if center else QUALIFICATION
    spec = center_protocol() if center else protocol()
    predecessor = CENTER_PARENT
    if project:
        need(not center, "PROJECT_EXCLUSIVE")
        name, qualification, spec, predecessor = (
            PROJECT_NAME,
            PROJECT_QUALIFICATION,
            project_protocol(),
            PROJECT_PARENT,
        )
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(qualification))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    parent = scored.check.closed(policy, PARENT_NAME, PARENT)
    need(
        q["name"] == name
        and q["source_commit"] == head
        and q["protocol"] == spec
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
    out = dict(
        name=name,
        source_commit=head,
        qualification=ref(qualification),
        protocol=spec,
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=evidence,
        folds=results,
        years=[job.YEAR for job in pool.FOLDS],
        axes={k: v["axis"] for k, v in results.items()},
        inputs=inputs,
        output_root=str(h.EVIDENCE / name),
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
    if center or project:
        moments = scored.check.closed(policy, NAME, goal["evidence"]["post_hit_clock_moments"]["terminal"])
        previous = read(moments["plan"], PLAN)
        need(
            previous["protocol"] == protocol()
            and previous["inputs"] == inputs
            and previous["parent_result"] == parent["result"]
            and previous["folds"] == results
            and moments["result"]
            == program["decade"]["clock_moments_evidence"]
            == goal["evidence"]["post_hit_clock_moments"]["result"],
            "CENTER_REFERENCE",
        )
        diag.context.archive_verified(moments["final_archive"], moments["plan"], "FINAL", name=NAME)
        evidence.extend([moments[k] for k in ("terminal", "plan", "result", "final_archive")])
        if project:
            signal = goal["evidence"]["post_hit_annual_signal"]
            need(
                signal["terminal"] == predecessor
                and signal["result"] == program["decade"]["annual_signal_evidence"]
                and all(signal["decision"][k]["status"] == "FAIL" for k in ("readout", "hidden")),
                "PROJECT_EVIDENCE",
            )
            evidence.append(signal["result"])
        evidence.append(predecessor)
        need(predecessor == policy["current_work"]["latest_terminal"], "CENTER_PREDECESSOR")
        out.update(moments=moments["result"], predecessor=predecessor)
    return out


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


def centered_step(x, prob, side, ordinary):
    valid = side > 0
    need(
        np.isin(side, (-1, 0, 1, 2)).all()
        and (side == 1).any()
        and (side == 2).any()
        and np.isfinite(prob).all()
        and (prob > 0).all()
        and np.max(abs(prob.sum(1) - 1)) < 1e-12,
        "CENTER_SUPPORT",
    )
    p = prob[valid]
    q = p[:, 1] / (p[:, 1] + p[:, 2])
    residual = q - (side[valid] == 1)
    mean = float(residual.mean())
    scale = len(side) * prior.H
    offset = mean * x[valid].sum(0) / scale
    trial = ordinary.clone()
    trial[1] -= offset
    trial[2] += offset
    # Independent decomposition of the equal/unequal and conditional direction terms.
    error = prob - np.eye(3)[np.maximum(side, 0)]
    error[side < 0] = 0
    error[valid, 1] = -p[:, 0] * q + (residual - mean)
    error[valid, 2] = -p[:, 0] * (1 - q) - (residual - mean)
    exact = torch.from_numpy(error).T @ x / scale
    diff = float((trial - exact).abs().max())
    need(
        diff < 1e-12
        and float(trial.norm()) < prior.w.CLIP
        and torch.equal(trial[0], ordinary[0])
        and float(trial.sum(0).abs().max()) < 1e-12,
        "CENTER_DERIVATIVE",
    )
    return trial, dict(pairs=len(q), mean=mean, derivative_error=diff, shift_norm=float(offset.norm()))


def center_decision(pages):
    stops = prior.verdict(pages)["stops"]
    for name, page in pages.items():
        a, b = (page["scores"][k] for k in ("control", "trial"))
        if a["ties"] or b["ties"]:
            stops.append(name + "_ties")
        if abs(a["up_calls"] - a["up"]) == abs(b["up_calls"] - b["up"]):
            stops.append(name + "_unchanged_bias")
        for k in ("recall_up", "recall_down"):
            if a[k] is None or b[k] is None or b[k] < a[k]:
                stops.append(name + "_" + k)
    return dict(status="FAIL" if stops else "LOCAL_TRANSFER_ONLY", stops=stops)


def center_groups(d, masks):
    out = {}
    for group, mask in masks.items():
        take = mask & (d["side"] > 0)
        up = d["side"][take] == 1
        out[group] = {
            k: dict(
                scored.score.binary(d[k][take], up),
                supported=blocks.counts(d[k][take], up, d["week"][take])["supported"],
            )
            for k in ("control", "trial")
        }
    need(len(out) == 50 and masks["all"].all(), "CENTER_GROUPS")
    return out


def projected_step(delta, x, issued):
    """Closest weight change neutral on the scheduled source mean, with the bias step intact."""
    need(
        delta.shape == (x.shape[1],)
        and issued.shape == (len(x),)
        and issued.dtype == np.bool_
        and issued.any()
        and (x[:, -1] == 1).all(),
        "PROJECT_SUPPORT",
    )
    h = x[issued, :-1]
    mu = h.mean(0)
    n2 = mu @ mu
    need(torch.isfinite(n2) and n2 > 0, "PROJECT_MEAN")
    w = delta[:-1]
    removed = mu * ((mu @ w) / n2)
    trial = delta.clone()
    trial[:-1] -= removed
    residue = abs(float((h @ trial[:-1]).mean()))
    need(
        residue < 1e-12
        and trial[-1] == delta[-1]
        and abs(float(trial[:-1] @ removed)) < 1e-12
        and abs(float((h @ w).mean() - mu @ w)) < 1e-12,
        "PROJECT_NEUTRAL",
    )
    return trial, dict(
        issued=len(h),
        bias=float(delta[-1]),
        source_weight_move=float(mu @ w),
        residue=residue,
        ordinary_norm_w=float(w.norm()),
        projected_norm_w=float(trial[:-1].norm()),
        removed_norm=float(removed.norm()),
    )


def contrast_step(params, grad):
    theta, m, v, step = params
    delta = prior.adam.directions(theta, m, v, step, grad.float())[-1]
    return delta[1] - delta[2]


def proposal(params, grad, x):
    return (x @ contrast_step(params, grad)).numpy()


def replay(d, data, params, year, cycles, history=None, *, project=False):
    need(not project or history is not None, "PROJECT_AUDIT")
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
        delta = contrast_step(params, step)
        ordinary = original + (x[dst] @ delta).numpy()
        if history is not None:
            need(
                record["first_ns"] == d["issue"][src.start]
                and record["last_probe_ns"] == d["issue"][dst.stop - 1]
                and record["source_rows"] == src.stop - src.start
                and record["probe_rows"] == len(original),
                "CENTER_CLOCK",
            )
            if project:
                trial, audit = projected_step(delta, x[src], d["issued"][src])
                variant = dict(trial=original + (x[dst] @ trial).numpy())
            else:
                adjusted, audit = centered_step(x[src], prob[src], d["side"][src], step)
                variant = dict(trial=original + proposal(params, adjusted, x[dst]))
            history.append(dict(audit, year=year, cycle=record["cycle"], ordinary_norm=float(step.norm())))
        else:
            variant = dict(carry=original + proposal(params, torch.zeros_like(step), x[dst]))
        pieces.append(
            dict(
                original=original,
                **variant,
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


def verify(report, reference, control="ordinary"):
    for name, key in (("original", "original"), (control, "control")):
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
    project = p["name"] == PROJECT_NAME
    center = project or p["name"] == CENTER_NAME
    history = [] if center else None
    groups, selections = {}, []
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
        sample = replay(
            d, data, readout(p, guard, fold, year), year, old["cycles"][key], history, project=project
        )
        wt = blocks.draws(prior.CYCLES, rng)
        if center:
            sample["control"] = sample["ordinary"]
            loc = np.searchsorted(d["issue"], sample["issue"])
            need(np.array_equal(d["issue"][loc], sample["issue"]), "CENTER_PROBES")
            masks = {k: m[loc] for k, m in blocks.masks(d, fold["cuts"], fold["limits"])}
            selections.append(masks)
            pages[key] = prior.summary(sample, wt)
            verify(pages[key]["scores"], old["pages"][key]["scores"], "control")
            groups[key] = center_groups(sample, masks)
        else:
            pages[key] = report(sample, wt)
            verify(pages[key]["scores"], old["pages"][key]["scores"])
        for m, sl in prior.w._issue_months(sample["issue"], year).items():
            mask = sample["side"][sl] > 0
            months[m] = {
                k: scored.score.binary(sample[k][sl][mask], sample["side"][sl][mask] == 1)
                for k in (("original", "ordinary", "trial") if center else KEYS)
            }
            verify(months[m], old["months"][m])
        rows.append(dict(sample, week=sample["week"] + len(draws) * prior.CYCLES))
        draws.append(wt)
    joint = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if center:
        pages["pooled"] = prior.summary(joint, np.column_stack(draws))
        verify(pages["pooled"]["scores"], old["pages"]["pooled"]["scores"], "control")
        groups["pooled"] = center_groups(
            joint, {k: np.concatenate([m[k] for m in selections]) for k in selections[0]}
        )
        baseline = read(p["moments"])
        for year in pool.WINDOWS:
            verify(
                pages[year]["scores"],
                dict(
                    original=baseline["pages"][year]["scores"]["original"],
                    control=baseline["pages"][year]["scores"]["ordinary"],
                ),
                "control",
            )
        need(len(history) == 78, "CENTER_COVERAGE")
    else:
        pages["pooled"] = report(joint, np.column_stack(draws))
        verify(pages["pooled"]["scores"], old["pages"]["pooled"]["scores"])
    need(
        len(months) == 36
        and pages["pooled"]["scores"]["control" if center else "ordinary"]["n"] == 99973
        and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()}
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"],
        "CARRY_COMPLETE",
    )
    return dict(
        pages=pages,
        months=months,
        decision=center_decision(pages) if center else decision(pages),
        **(dict(history=history, groups=groups) if center else {}),
        model_forwards=0,
        optimizer_updates=0,
        gradient_calls=0,
        analytic_gradients=(6 if center and not project else 3) * prior.CYCLES,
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
    center = sys.argv[1:] == ["center", "run"]
    project = sys.argv[1:] == ["project", "run"]
    if center or project:
        sys.argv.pop(1)
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "CLOCK_MOMENTS_ENTRY")
    q = read(ref(PROJECT_QUALIFICATION if project else CENTER_QUALIFICATION if center else QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "CLOCK_MOMENTS_BOOT")
    if project:
        diag.execute(PROJECT_NAME, PROJECT_PARENT, lambda: plan(project=True), measure, FIREWALL)
    elif center:
        diag.execute(CENTER_NAME, CENTER_PARENT, lambda: plan(center=True), measure, FIREWALL)
    else:
        diag.execute(NAME, PARENT, plan, measure, FIREWALL)
