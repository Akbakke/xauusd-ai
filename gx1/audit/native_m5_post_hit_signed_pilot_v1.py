"""One equal-state pair of short 2023 continuations, starting from the frozen 2022 close."""

import copy
import hashlib
import time
import numpy as np
import torch
from gx1.audit import native_m5_post_hit_rank_pilot_v1 as pilot
from gx1.models import native_m5_post_hit_signed_v1 as signed

ep, post, w, a, task, h, read, need = (
    pilot.epoch,
    pilot.post,
    pilot.w,
    pilot.a,
    pilot.task,
    pilot.h,
    pilot.read,
    pilot.need,
)
ROLE = "tspilot"
START = 554
STEPS = 32
KEYS = pilot.KEYS
PARENT = "75aad3ca073bb3dac7ad052926ce7fb95ca39f2bab20387d984e7834d77ff986"
START_SHA = "907c42f9815e296528b40a0fa076fdc403e3f7c2aa10ee99ac08277e05f27369"


def recipe():
    return dict(
        role=ROLE,
        original=post.recipe()["function"],
        start=START,
        steps=STEPS,
        arms=list(KEYS),
        change="Add half squared error on P(down then up) minus P(up then down) at +60, divided by nominal rows. Same first, opposite and close losses. Differentiate through opposite hazards only, including shared representation.",
        label="On scheduled +5 and +60 with known order: DU +1, UD -1, all other known paths 0. First both on same bar stays simultaneous. A later gap keeps an established order. Unknown carries zero weight.",
        order="Restore exact 2022 state, AdamW and RNG. Match the original visits 555 to 586, 8192 rows in 2023. Reset dropout within each pair. Require identical historical control on every step.",
        batch=a.B,
        micro=w.MICRO,
        seed=a.base.SEED,
        optimizer=w.OPT,
        clip=w.CLIP,
        lead=signed.HOUR,
        score="Freeze both arms. Measure the 8192 fit issues and all TRAIN 2024 including Q4, months, and same-week paired intervals. Also step 1109, PCONTRAST, pre-2024 WALK, past rates, always UP and local continuation. Shared TRAIN priors and normalization. No independent inference.",
        decision="Require lower 2024 signed MSE, higher turn-direction AUC and lower conditional Brier, no loss of first side or turn occurrence Brier or AUC, no fewer correct endpoints on ordered doubles. Require higher endpoint AUC and balanced accuracy, lower log loss and Brier, no fewer correct, no greater absolute aggregate or mean monthly call bias versus matched control. No higher Q4 signed MSE or endpoint Brier or log loss, no lower Q4 endpoint AUC. Reject fit-only gains, unknown or any failed gate. No scale.",
        full_epoch=False,
        DEV=False,
        TEST=False,
    )


def inputs(policy, full, lane, origins):
    ev = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"][
        "evidence"
    ]
    last = read(lane["result"])
    p = read(lane["plan"])
    need(
        lane["result"] == ev["post_hit_turn_side"]["result"]
        and lane["result"]["sha256"] == PARENT
        and lane["terminal"] == ev["post_hit_turn_side"]["terminal"]
        and lane["plan"] == last["plan"]
        and lane["final_archive"] == ev["post_hit_turn_side"]["final_archive"]
        and lane["final_archive"]["sha256"]
        == "e13afc91fca77d4ad97549d118204847950f3ab921a4edee3405e13b3f4e35aa"
        and not last["decision"]["all_pass"]
        and not last["decision"]["checks"]["2024"]["direction_auc"]
        and last["optimizer_updates"] == 0
        and not any(
            last[k]
            for k in (
                "training_authorized",
                "test_data_used",
                "dev_scored",
                "selection",
            )
        )
        and p["source_walk"] == ev["post_hit_walk"]["result"],
        "TS_PARENT",
    )
    source = ev["post_hit_pepoch"]["result"]
    epoch = read(source)
    tr = epoch["trajectory"]
    initial = read(tr["initial_result"])
    original = read(tr["initial_plan"])
    checkpoint = ep.checkpoint(2022)
    visits = ep.visits(full["basis"])[START : START + STEPS]
    need(
        source["sha256"]
        == "ce0e986378a038d7e6e1c2ad188a18bffe720fa3d7c272c48e6cbc215108aed9"
        and ep.TAILS[2022][0] == START
        and epoch["year_checkpoints"]["2022"] == START_SHA
        and tr["initial_result"] == ev["post_hit_initial"]["result"]
        and tr["initial_plan"] == initial["plan"]
        and tr["post_hit_recipe"] == ep.recipe()
        and tr["origins"] == origins == original["origins"]
        and tr["inputs"] == original["inputs"]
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
        and p["axes"] == original["axes"]
        and p["axes"]["2022"]["last_target_maturity_ns"]
        < p["axes"]["2023"]["first_issue_ns"]
        and p["axes"]["2023"]["last_target_maturity_ns"]
        < p["axes"]["2024"]["first_issue_ns"]
        and visits
        == tr["visits"][START : START + STEPS]
        == [[START + i + 1, 1, 2023, i, 256] for i in range(STEPS)]
        and w.MICRO == 32
        and a.B == 256
        and signed.HOUR == 12,
        "TS_MATCHED",
    )
    files = {
        k: tr["inputs"][k]
        for k in (
            "2021",
            a.TARGETS[0],
            "2023",
            a.TARGETS[2],
            w.seq.STATE,
            a.SHARED_STATE,
            "raw_tape",
            "feature_archive",
        )
    }
    files[checkpoint] = epoch["outputs"][checkpoint]["arrays"]
    need(all(h.typed(v).is_file() for v in files.values()), "TS_FILES")
    return dict(
        post_hit_recipe=recipe(),
        visits=visits,
        inputs=files.copy(),
        epoch_result=source,
        walk=p["source_walk"],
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
    ), files


def complete_plan(p, q):
    tr = p["trajectory"]
    need(
        q["trajectory"] == tr
        and q["recipe"] == tr["post_hit_recipe"] == recipe()
        and p["updates_per_arm"] == STEPS,
        "TS_LOCK",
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
        question="Does an explicit signed opposite objective improve later TRAIN direction when the first distribution is detached?",
        estimate="32 matched sequence steps after step 554. Internal cap 870 seconds.",
        stop="Reject if any clock, label, first or ordered law, historical control, contact, optimizer, RNG, guard or checkpoint invariant fails. No DEV, TEST or scale.",
    )


def branch(model, opt):
    """Fork weights, moments and counters without advancing either RNG."""
    trial = copy.deepcopy(model)
    other = w.optimizer(trial)
    other.load_state_dict(copy.deepcopy(opt.state_dict()))
    models = dict(zip(KEYS, (model, trial), strict=True))
    opts = dict(zip(KEYS, (opt, other), strict=True))
    for u, v in zip(
        opt.param_groups[0]["params"], other.param_groups[0]["params"], strict=True
    ):
        x, y = opt.state.get(u, {}), other.state.get(v, {})
        need(
            x.keys() == y.keys()
            and u.data_ptr() != v.data_ptr()
            and torch.equal(u, v)
            and all(
                x[k].data_ptr() != y[k].data_ptr() and torch.equal(x[k], y[k])
                for k in x
            ),
            "TS_FORK",
        )
    return models, opts


def order_labels(y, clock):
    states = []
    use = []
    for i in range(0, len(clock), 2048):
        sl = slice(i, i + 2048)
        state, eligible = signed.labels(
            y[0][sl], y[1][sl], clock[sl], y[2][sl], y[3][sl].long()
        )
        states.append(state)
        use.append(eligible)
    return torch.cat(states), torch.cat(use)


def check_contact(model, out, clock, loss):
    # Compare closed form to the full issued distribution before taking a step.
    with torch.no_grad():
        ref = signed.path.ordered.distribution(out.first, out.opposite, clock)[
            :, signed.HOUR - 1, 4:
        ]
        error = float((signed.probabilities(out, clock) - ref).abs().max())
    grad = torch.autograd.grad(
        loss, (out.first, out.opposite, out.close), retain_graph=True, allow_unused=True
    )
    need(
        error < 1e-12
        and grad[0] is grad[2] is None
        and torch.isfinite(grad[1]).all()
        and not grad[1][:, signed.HOUR - 2 :].count_nonzero()
        and (grad[1].abs().sum((0, 1)) > 0).all(),
        "TS_CONTACT",
    )
    return dict(
        norms=post.contact(model, loss),
        maximum_error=error,
        head_norm=grad[1].norm(dim=(0, 1)).tolist(),
    )


def update(models, opts, data, visit, probes):
    cursor, epoch, year, index, size = visit
    need(
        year == 2023
        and epoch == 1
        and size == a.B
        and cursor == START + index + 1
        and 0 <= index < STEPS,
        "TS_ORDER",
    )
    need(tuple(models) == KEYS == tuple(opts), "TS_ARM_ORDER")
    dev = next(models["sequence"].parameters()).device
    totals = {k: np.zeros(4) for k in KEYS}
    for m in models.values():
        m.train()
    rows = support = 0
    for _, features, y, clock in w.batches(*data, index, dev, expected_rows=size):
        start = post.rng_state(dev)
        after = None
        args = (*y[:3], y[3].long(), y[4].long(), clock)
        state, eligible = y[5:]
        rows += len(state)
        support += int(eligible.sum())
        for key, model in models.items():
            trial = key == "sequence"
            if trial:
                post.reset_rng(start, dev)
            out, _ = model(**features)
            parts = torch.stack(task.path.terms(out, *args, nominal_batch_rows=a.B))
            loss = parts.sum()
            if trial:
                extra = signed.loss(out, clock, state, eligible, nominal_batch_rows=a.B)
                if not probes and eligible.any():
                    probes.update(
                        step=cursor, **check_contact(model, out, clock, extra)
                    )
                loss = loss + extra
                totals[key][3] += float(extra.detach())
                del extra
            need(torch.isfinite(loss), "TS_FINITE")
            loss.backward()
            totals[key][:3] += parts.detach().cpu().numpy()
            if trial:
                need(
                    after is not None and post.same_rng(after, post.rng_state(dev)),
                    "TS_RNG",
                )
            else:
                after = post.rng_state(dev)
            del out, parts, loss
    need(
        rows == size
        and 0 < support <= rows
        and totals["sequence"][3] > 0
        and totals["control_sequence"][3] == 0
        and (
            index > 0
            or np.array_equal(totals["sequence"][:3], totals["control_sequence"][:3])
        ),
        "TS_BATCH",
    )
    applied = {
        key: w.apply_step(model, opts[key], cursor) for key, model in models.items()
    }
    for key, model in models.items():
        for weight in (
            model.readout.weight,
            model.readout.opposite.weight,
            model.readout.close_weight,
        ):
            state = opts[key].state[weight]
            need(
                state["step"].item() == cursor
                and state["exp_avg"].count_nonzero() > 0
                and state["exp_avg_sq"].count_nonzero() > 0,
                "TS_ADAM",
            )
    diff = (
        (
            models[KEYS[0]].readout.opposite.weight
            - models[KEYS[1]].readout.opposite.weight
        )
        .detach()
        .abs()
        .max()
    )
    need(torch.isfinite(diff) and diff > 0, "TS_EFFECT")
    return dict(
        cursor=cursor,
        visit=visit,
        losses={k: v.tolist() for k, v in totals.items()},
        arms=applied,
        support=support,
        opposite_weight_delta=float(diff),
    )


def restore_epoch(p, guard):
    tr = p["trajectory"]
    saved = read(tr["epoch_result"])
    initial = read(tr["initial_result"])
    reference, _, _ = task.year_reference(p, initial["labels"])
    need(
        w.digest({k: v.numpy() for k, v in reference.items()})
        == tr["reference_sha256"],
        "TS_REFERENCE",
    )
    loaded, provider, *old = w.build(p, guard)
    del old
    joint, opts = post.twins(loaded, reference)
    need(
        {k: w.digest(a.state_arrays(v)) for k, v in loaded.items()}
        == tr["initial_sha256"],
        "TS_INITIAL",
    )
    name = ep.checkpoint(2022)
    item = saved["outputs"][name]
    need(
        item["arrays"] == p["inputs"][name]
        and saved["year_checkpoints"]["2022"] == START_SHA,
        "TS_YEAR",
    )
    arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    w.restore(joint, opts, arrays, START, saved["trajectory"], START_SHA)
    del arrays
    models, arms = branch(joint["sequence"], opts["sequence"])
    return models, arms, provider


def prepare(p, guard, provider):
    tr = p["trajectory"]
    initial = read(tr["initial_result"])
    tape = task.native_train_tape(p, guard)
    kept = task.retained_rows(p, tape)
    y, report = task.prepare_year(p, guard, 2023, tape, kept[2023])
    pack, z, clock = w.partition(p, guard, 2023)
    state, keep = order_labels(y, clock)
    header = read(tr["walk"])["outputs"]["WALK_2023.npz"]["array_headers"]
    ash = hashlib.sha256(state.numpy().astype(np.int8).tobytes()).hexdigest()
    need(
        report == initial["labels"]["2023"]
        and task.target_digest(pack, clock, y) == report["label_sha256"]
        and np.array_equal(provider.issue_ns[pack["source_rows"]], pack["issue_ns"])
        and all(torch.equal(u, v) for u, v in zip(a.tensors(z), y[:2], strict=True))
        and header["state"]["sha256"] == ash
        and read(p["previous_result"])["counts"]["2023"]
        == torch.bincount(state[keep], minlength=9)[[0, 1, 2, 3, 5, 6]].tolist(),
        "TS_TARGETS",
    )
    return (provider, pack, (*y, state, keep), clock), report["label_sha256"], ash


def measure(p, guard):
    tr = p["trajectory"]
    need(p["role"] == ROLE and tr["post_hit_recipe"] == recipe(), "TS_ROLE")
    models, opts, provider = restore_epoch(p, guard)
    data, label, ash = prepare(p, guard, provider)
    original = read(tr["epoch_result"])["steps"][START : START + STEPS]
    probes = {}
    records = []
    for visit, origin in zip(tr["visits"], original, strict=True):
        start = time.monotonic()
        row = update(models, opts, data, visit, probes)
        control = origin["candidate"]
        need(
            row["visit"] == origin["visit"]
            and row["losses"][KEYS[0]][:3] == control["losses"]["sequence"]
            and row["arms"][KEYS[0]] == control["arms"]["sequence"],
            "TS_CONTROL",
        )
        row["seconds"] = time.monotonic() - start
        records.append(row)
        print(
            "TS_PILOT", visit[0], row["support"], round(row["seconds"], 2), flush=True
        )
    need(
        len(records) == STEPS
        and probes["step"] == START + 1
        and len(probes["norms"]) == 16
        and torch.cuda.max_memory_reserved() <= w.f.cuda.core.LARGER_VRAM_MAX,
        "TS_COMPLETE",
    )
    cursor = START + STEPS
    state = w.snapshot(models, opts, cursor, tr)
    digest = w.digest(state)
    output = a.save(p, w.CHECKPOINT, state)
    back = a.load_named(output["arrays"], guard, tuple(state))
    w.restore(models, opts, back, cursor, tr, digest)
    return dict(
        role=ROLE,
        trajectory=tr,
        steps=records,
        cursor=cursor,
        updates_per_arm=STEPS,
        optimizer_updates=2 * STEPS,
        rows=sum(v["visit"][-1] for v in records),
        outputs={w.CHECKPOINT: output},
        final_sha256=digest,
        checkpoint_sha256=digest,
        contacts=probes,
        all_control_steps_match=True,
        label_sha256=label,
        order_sha256=ash,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        dev_scored=False,
        test_data_used=False,
        selection=False,
        full_epoch=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
