"""Matched short sequence experiment. Fit only the original TRAIN prefix."""

import copy
import time

import numpy as np
import torch

from gx1.audit import native_m5_post_hit_epoch_v1 as epoch
from gx1.models import native_m5_post_hit_di_rank_v1 as rank

post = epoch.post
w, a, task, h, read, need = post.w, post.a, post.task, post.h, post.read, post.need
ROLE = "drpilot"
STEPS = 32
KEYS = ("control_sequence", "sequence")


def recipe():
    return dict(
        role=ROLE,
        original=post.recipe()["function"],
        steps=STEPS,
        arms=list(KEYS),
        change="Sequence only. Add the +60 within-sign pair term to the three unchanged post-hit losses. Same signed DI, >=60 min spacing inside chronological 32 rows.",
        order="First 32 full optimizer batches of the identical 1109 schedule. 8192 rows in 2021. Same dropout draws per microbatch, initialization, AdamW, clipping, update count, and targets.",
        field="di_spread_signed",
        index=rank.DI_INDEX,
        lead=rank.AT + 1,
        batch=a.B,
        micro=w.MICRO,
        seed=a.base.SEED,
        optimizer=w.OPT,
        clip=w.CLIP,
        first="Same first prefix and ordered opposite supervision. Both versions start at the verified post-hit INITIAL.",
        score="Freeze both arms before separate scoring on all 2024 TRAIN rows. 2024 is also in original normalization and priors and cannot confirm generalization. Report 2021 prefix separately.",
        decision="For encouragement require lower +60 conditional side log loss and Brier, higher mean within-sign AUC, no deterioration of pooled AUC, balanced accuracy or absolute call bias, no loss of first-hit or ordered opposite Brier, and no fewer correct close directions on ordered double hits vs the matched arm in 2024. Report paired week intervals, either-sign losses and fit gap. No automatic scale.",
        references="Matched post-hit control at step 32 is primary. Report step 1109, frozen PCONTRAST, empirical sign frequencies, always UP, local sign, continuation and opposite M5 DI separately on the same issues.",
        full_epoch=False,
        DEV=False,
        TEST=False,
    )


def inputs(policy, full, rank_result, origins):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    previous = goal["evidence"]["post_hit_di_rank"]
    result = read(rank_result)
    need(
        rank_result == previous["result"]
        and result["checkpoint_sha256"] == previous["checkpoint_sha256"]
        and result["gradient_calls"] == 8857
        and result["optimizer_updates"] == 0
        and result["dev_scored"]
        is result["training_authorized"]
        is result["test_data_used"]
        is False,
        "DRPILOT_PARENT",
    )
    past = goal["evidence"]["post_hit_pepoch"]["result"]
    need(
        past["sha256"]
        == "ce0e986378a038d7e6e1c2ad188a18bffe720fa3d7c272c48e6cbc215108aed9",
        "DRPILOT_EPOCH",
    )
    source = read(past)
    tr = source["trajectory"]
    initial = read(tr["initial_result"])
    original = read(tr["initial_plan"])
    visits = epoch.visits(full["basis"])[:STEPS]
    need(
        tr["initial_result"] == goal["evidence"]["post_hit_initial"]["result"]
        and tr["initial_result"]["sha256"]
        == "ac9ca25ded56184c5011340e72cd5cf388f954894de91bb0f89c63177bfea55c"
        and tr["initial_plan"] == initial["plan"]
        and initial["optimizer_updates"] == 0
        and initial["model_weights_unchanged"]
        and tr["post_hit_recipe"] == epoch.recipe()
        and tr["origins"] == origins == original["origins"]
        and tr["initial_sha256"] == initial["initial_sha256"]
        and tr["reference_sha256"] == initial["reference_sha256"]
        and all(
            original[k] == full[k]
            for k in (
                "basis",
                "factory",
                "scale_result",
                "sequence_result",
                "snapshot",
                "data_result",
                "train_masks",
            )
        )
        and visits
        == tr["visits"][:STEPS]
        == [[i + 1, 1, 2021, i, 256] for i in range(STEPS)]
        and read(full["snapshot"])["timeframes"]["M5"]["columns"][rank.DI_INDEX]
        == "di_spread_signed"
        and rank.AT == 11
        and rank.TICK == task.TICK
        and w.MICRO == 32
        and a.B == 256,
        "DRPILOT_INITIAL",
    )
    files = {
        key: original["inputs"][key]
        for key in (
            "2021",
            a.TARGETS[0],
            w.seq.STATE,
            a.SHARED_STATE,
            "raw_tape",
            "feature_archive",
        )
    }
    need(
        all(
            tr["inputs"][key] == v and h.typed(v).is_file() for key, v in files.items()
        ),
        "DRPILOT_FILES",
    )
    trajectory = dict(
        post_hit_recipe=recipe(),
        visits=visits,
        inputs=files.copy(),
        epoch_result=past,
        **{
            k: tr[k]
            for k in (
                "basis",
                "initial_plan",
                "initial_result",
                "masks",
                "origins",
                "factory",
                "initial_sha256",
                "reference_sha256",
            )
        },
    )
    return trajectory, files


def complete_plan(p, q):
    tr = p["trajectory"]
    need(
        q["trajectory"] == tr
        and q["recipe"] == tr["post_hit_recipe"] == recipe()
        and p["updates_per_arm"] == STEPS,
        "DRPILOT_FROZEN",
    )
    origin = read(tr["initial_plan"])
    p.update(
        {
            k: origin[k]
            for k in (
                "raw",
                "axes",
                "blocks",
                "order_result",
                "lead_result",
                "first_later_issue_ns",
            )
        }
    )
    p.update(
        dev_scored=False,
        selection=False,
        question="Does within-sign +60 ranking improve later TRAIN direction vs the identical post-hit sequence from INITIAL?",
        estimate="32 paired sequence steps. Prior 13 seconds per paired step plus load and save. Internal limit 870 seconds.",
        stop="Stop on source, clocks, optimizer, RNG, first loss, support or checkpoint drift. No DEV, TEST, scaling or restart.",
    )


def twins(model):
    models = {KEYS[0]: model, KEYS[1]: copy.deepcopy(model)}
    opts = {k: w.optimizer(m) for k, m in models.items()}
    need(
        not any(opt.state for opt in opts.values())
        and all(
            k == j and x.data_ptr() != y.data_ptr() and torch.equal(x, y)
            for (k, x), (j, y) in zip(
                model.named_parameters(),
                models[KEYS[1]].named_parameters(),
                strict=True,
            )
        ),
        "DRPILOT_TWINS",
    )
    return models, opts


def projection_contact(model, loss):
    # At update two the zero local output projection first receives a gradient.
    weight = model.backbone.specialist_out.weight
    need(not weight.detach().count_nonzero(), "DRPILOT_EXPECT_ZERO_PROJECTION")
    projection = torch.autograd.grad(loss, weight, retain_graph=True)[0].detach().norm()
    norms = post.contact_norms(model, loss)
    need(
        torch.isfinite(projection)
        and projection > 0
        and len(norms) == 16
        and all(
            np.isfinite(v)
            and (v == 0 if k.startswith("specialist_encoder.") else v > 0)
            for k, v in norms.items()
        ),
        "DRPILOT_PROJECTION_GRADIENTS",
    )
    return dict(norms=norms, projection=float(projection))


def train_step(models, opts, data, visit, contacts):
    cursor, _, year, index, size = visit
    need(year == 2021 and size == a.B and cursor == index + 1, "DRPILOT_ORDER")
    dev = next(models["sequence"].parameters()).device
    for model in models.values():
        model.train()
    totals = {key: np.zeros(4) for key in KEYS}
    rows = 0
    for _, features, y, clock in w.batches(*data, index, dev, expected_rows=size):
        left = index * a.B + rows
        rows += len(clock)
        issue = torch.tensor(data[1]["issue_ns"][left : left + len(clock)], device=dev)
        args = (*y[:3], y[3].long(), y[4].long(), clock)
        start = post.rng_state(dev)
        for key, model in models.items():
            trial = key == "sequence"
            if trial:
                post.reset_rng(start, dev)
            out, _hidden = model(**features)
            if trial:
                costs = rank.terms(
                    out,
                    *args,
                    issue_ns=issue,
                    seq_m5=features["seq_m5"],
                    nominal_batch_rows=a.B,
                )
                if (
                    cursor == 2
                    and "second" not in contacts
                    and hasattr(model, "backbone")
                    and costs[-1].detach().item() > 0
                ):
                    contacts["second"] = dict(
                        micro_end=rows, **projection_contact(model, costs[-1])
                    )
                if (
                    cursor == 3
                    and "norms" not in contacts
                    and costs[-1].detach().item() > 0
                ):
                    contacts.update(
                        step=cursor,
                        micro_end=rows,
                        norms=post.contact(model, costs[-1]),
                    )
            else:
                costs = task.path.terms(out, *args, nominal_batch_rows=a.B)
            parts = torch.stack(costs)
            need(torch.isfinite(parts).all(), "DRPILOT_FINITE")
            parts.sum().backward()
            totals[key][: len(costs)] += parts.detach().cpu().numpy()
            if not trial:
                after = post.rng_state(dev)
            else:
                need(post.same_rng(after, post.rng_state(dev)), "DRPILOT_RNG")
            del out, _hidden, parts, costs
    need(
        rows == a.B
        and totals["sequence"][-1] > 0
        and totals["control_sequence"][-1] == 0,
        "DRPILOT_SUPPORT",
    )
    if cursor == 1:
        need(
            np.array_equal(totals["sequence"][:3], totals["control_sequence"][:3]),
            "DRPILOT_INITIAL_LOSSES",
        )
    applied = {}
    for key, m in models.items():
        applied[key] = w.apply_step(m, opts[key], cursor)
        for weight in (
            m.readout.close_weight,
            m.readout.opposite.weight,
            m.readout.weight,
        ):
            state = opts[key].state[weight]
            need(
                state["step"].item() == cursor
                and state["exp_avg"].count_nonzero() > 0
                and state["exp_avg_sq"].count_nonzero() > 0,
                "DRPILOT_ADAM",
            )
    delta = (
        (models[KEYS[0]].readout.close_weight - models[KEYS[1]].readout.close_weight)
        .detach()
        .view(rank.path.H, 3, -1)
    )
    need(
        torch.isfinite(delta).all() and delta[rank.AT, 1:].abs().max() > 0,
        "DRPILOT_NO_EFFECT",
    )
    return dict(
        cursor=cursor,
        visit=visit,
        losses={k: v.tolist() for k, v in totals.items()},
        arms=applied,
        max_side_weight_difference=float(delta[rank.AT, 1:].abs().max()),
    )


def measure(p, guard):
    tr = p["trajectory"]
    need(p["role"] == ROLE and tr["post_hit_recipe"] == recipe(), "DRPILOT_ROLE")
    initial = read(tr["initial_result"])
    reference, _, _ = task.year_reference(p, initial["labels"])
    need(
        w.digest({k: v.numpy() for k, v in reference.items()})
        == tr["reference_sha256"],
        "DRPILOT_REFERENCE",
    )
    loaded, provider, pack, first, clock = w.build(p, guard)
    for key, model in loaded.items():
        task.attach(model, reference)
        need(
            w.digest(a.state_arrays(model)) == tr["initial_sha256"][key],
            "DRPILOT_IDENTITY",
        )
    models, opts = twins(loaded["sequence"])
    del loaded
    tape = task.native_train_tape(p, guard)
    kept = task.retained_rows(p, tape)
    y, report = task.prepare_year(p, guard, 2021, tape, kept[2021])
    need(
        report == initial["labels"]["2021"]
        and task.target_digest(pack, clock, y) == report["label_sha256"]
        and np.array_equal(provider.issue_ns[pack["source_rows"]], pack["issue_ns"])
        and all(torch.equal(u, v) for u, v in zip(first, y[:2], strict=True)),
        "DRPILOT_TARGETS",
    )
    del tape, kept
    data = (provider, pack, y, clock)
    visits = tr["visits"]
    source = read(tr["epoch_result"])["steps"][:STEPS]
    contacts = {}
    records = []
    for visit, origin in zip(visits, source, strict=True):
        start = time.monotonic()
        z = train_step(models, opts, data, visit, contacts)
        need(z["visit"] == origin["visit"], "DRPILOT_VISIT")
        old = origin["candidate"]
        z["original_loss_delta"] = float(
            np.max(
                abs(
                    np.asarray(z["losses"]["control_sequence"][:3])
                    - old["losses"]["sequence"]
                )
            )
        )
        z["original_arms_match"] = (
            z["arms"]["control_sequence"] == old["arms"]["sequence"]
        )
        z["seconds"] = time.monotonic() - start
        records.append(z)
        print(
            "RANK_PILOT",
            visit[0],
            round(z["seconds"], 3),
            z["original_loss_delta"],
            flush=True,
        )
    need(
        len(records) == STEPS
        and contacts["step"] == 3
        and len(contacts["second"]["norms"]) == 16
        and len(contacts["norms"]) == 16
        and records[0]["original_loss_delta"] == 0
        and torch.cuda.max_memory_reserved() <= w.f.cuda.core.LARGER_VRAM_MAX,
        "DRPILOT_MECHANICS",
    )
    state = w.snapshot(models, opts, STEPS, tr)
    sha = w.digest(state)
    output = a.save(p, w.CHECKPOINT, state)
    saved = a.load_named(output["arrays"], guard, tuple(state))
    w.restore(models, opts, saved, STEPS, tr, sha)
    return dict(
        role=ROLE,
        trajectory=tr,
        steps=records,
        cursor=STEPS,
        updates_per_arm=STEPS,
        optimizer_updates=2 * STEPS,
        rows=sum(z[-1] for z in visits),
        outputs={w.CHECKPOINT: output},
        final_sha256=sha,
        checkpoint_sha256=sha,
        contacts=contacts,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        label_sha256=report["label_sha256"],
        dev_scored=False,
        test_data_used=False,
        selection=False,
        full_epoch=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
