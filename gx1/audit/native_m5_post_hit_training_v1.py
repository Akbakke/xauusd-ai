"""Paired post-hit updates. Rehearsal uses a separate local optimizer cursor."""

import copy
import time
from pathlib import Path

import numpy as np
import torch

from gx1.audit import native_m5_post_hit_v1 as task

w, a, path, need = task.train, task.a, task.path, task.need
h, read = w.f.h, w.read
ARMS = w.ARMS
BASE = 274
END = 278
RESUME = 2
STEPS = {"pwarm": 4, "pcold": 2, "pepoch": 1109}
INITIAL = "M5_FIRST_PASSAGE_POST_HIT_INITIAL_20261220_001"
CK = w.CHECKPOINT


def recipe():
    return dict(
        function=path.FUNCTION,
        arms=list(ARMS),
        versions=["control", "post_hit"],
        order="Actual TRAIN positions 275..278. Qualification only. Local AdamW steps 1..4.",
        first="unchanged prefix_nll",
        opposite="second_nll",
        close="three-way exact close divided by 288",
        nominal=a.B,
        micro=w.MICRO,
        optimizer="AdamW",
        parameters=w.OPT,
        clip=w.CLIP,
        seed=a.base.SEED,
        checkpoint_after=RESUME,
        full_epoch=False,
        DEV=False,
        TEST=False,
    )


def sources(policy):
    primary = read(policy[INITIAL.lower()]["qualification"])["sources"]
    files = {Path(item["path"]) for item in primary}
    files.update(
        [
            Path(__file__).resolve(),
            h.REPO / "tests/test_native_m5_post_hit_training_v1.py",
        ]
    )
    return [h.file_ref(f) for f in sorted(files)]


def visits(basis):
    result = list(w.epoch_visits(basis, completed=BASE, stop=END))
    need(
        result
        == [
            (275, 1, 2021, 274, 256),
            (276, 1, 2021, 275, 256),
            (277, 1, 2021, 276, 199),
            (278, 1, 2022, 0, 256),
        ],
        "POST_MECHANICS_ORDER",
    )
    return [list(x) for x in result]


def inputs(role, policy, parent, full, lane):
    item = policy[INITIAL.lower()]
    proof = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"][
        "evidence"
    ]["post_hit_initial"]
    init = read(item["result"])
    original = read(item["plan"])
    need(
        role in STEPS
        and item["state"] == "COMPLETE_CONSUMED"
        and proof["terminal"] == item["terminal"]
        and item["remaining_invocations"] == 0,
        "POST_STAGE",
    )
    need(
        item["result"] == proof["result"] == read(item["terminal"])["result"]
        and item["result"]["sha256"]
        == "ac9ca25ded56184c5011340e72cd5cf388f954894de91bb0f89c63177bfea55c"
        and init["plan"] == item["plan"] == proof["plan"]
        and init["optimizer_updates"] == 0
        and init["full_train_forward"]
        and init["model_weights_unchanged"]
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
        and original["origins"] == parent["origins"]
        and original["function"] == path.FUNCTION,
        "POST_INITIAL_MATCH",
    )
    files = {
        k: original["inputs"][k]
        for k in (
            "2021",
            "2022",
            *a.TARGETS[:2],
            "raw_tape",
            "feature_archive",
            a.SHARED_STATE,
            w.seq.STATE,
        )
    }
    tr = dict(
        post_hit_recipe=recipe(),
        initial_plan=item["plan"],
        initial_result=item["result"],
        basis=full["basis"],
        visits=visits(full["basis"]),
        masks=full["train_masks"],
        inputs=files.copy(),
        origins=parent["origins"],
        factory=parent["factory"],
        initial_sha256=init["initial_sha256"],
        reference_sha256=init["reference_sha256"],
    )
    if role == "pepoch":
        from gx1.audit import native_m5_post_hit_epoch_v1 as epoch

        return epoch.bind(policy, lane, tr, original)
    if role == "pwarm":
        need(item == lane, "POST_WARM_BOOT")
    else:
        prev = read(lane["result"])
        need(
            prev["trajectory"] == tr
            and prev["role"] == "pwarm"
            and prev["cursor"] == 4
            and prev["updates_per_arm"] == 4
            and prev["checkpoint_cursor"] == RESUME
            and prev["dev_scored"] is prev["test_data_used"] is False,
            "POST_COLD_PARENT",
        )
        files[CK] = prev["outputs"][CK]["arrays"]
        h.typed(files[CK], Path(lane["result"]["path"]).parent / CK)
    return tr, files


def complete_plan(plan, q, policy):
    tr = plan["trajectory"]
    from gx1.audit import native_m5_post_hit_epoch_v1 as epoch

    files = epoch.sources(policy) if plan["role"] == epoch.ROLE else sources(policy)
    need(tr == q["trajectory"] and q["sources"] == files, "POST_SOURCE_FREEZE")
    original = read(tr["initial_plan"])
    plan.update(
        {
            k: original[k]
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
    plan.update(
        selection=False,
        dev_scored=False,
        question="Can a paired control and post-hit update both real backbones through a short tail and year boundary with exact physical replay?",
        stop="Stop on any label drift, nonfinite value, missing gradient contact, changed ordering, wrong optimizer or restart mismatch. No fit-state reuse, DEV or TEST.",
        estimate="Two TRAIN partitions. Four or two paired updates for each of control and candidate, 870 seconds internal.",
    )
    if plan["role"] == epoch.ROLE:
        epoch.complete_plan(plan)


def rng_state(device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(
        device
    ) if device.type == "cuda" else None


def reset_rng(state, device):
    torch.set_rng_state(state[0])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state[1], device)


def same_rng(left, right):
    return all(
        (x is None and y is None)
        or (x is not None and y is not None and torch.equal(x, y))
        for x, y in zip(left, right, strict=True)
    )


def group(items, candidate):
    return {k: items[k if candidate else "control_" + k] for k in ARMS}


def twins(models, reference):
    joint = {"control_" + k: copy.deepcopy(m) for k, m in models.items()}
    for k, m in models.items():
        task.attach(m, reference)
        need(
            all(
                torch.equal(x, m.state_dict()[name])
                for name, x in joint["control_" + k].state_dict().items()
            ),
            "POST_START",
        )
        joint[k] = m
    return joint, {k: w.optimizer(m) for k, m in joint.items()}


def step(models, opts, data, cursor, position, *, full_epoch=False):
    """Dropout consumes the same random draws for matched control and candidate."""
    number, epoch, year, index, size = position
    offset = 0 if full_epoch else BASE
    need(number == offset + cursor and epoch == 1, "POST_STEP")
    dev = next(models["sequence"].parameters()).device
    control = group(models, False)
    trial = group(models, True)
    provider, pack, y, clock = data
    start = rng_state(dev)
    original = w.train_step(
        control,
        group(opts, False),
        (provider, pack, y[:2], clock),
        cursor,
        index=index,
        expected_rows=size,
    )
    after = rng_state(dev)
    reset_rng(start, dev)
    scores = update(trial, group(opts, True), data, cursor, index, size)
    need(
        same_rng(after, rng_state(dev)) and original["support"] == scores["support"],
        "POST_COMMON",
    )
    if cursor == 1:
        need(
            all(original["losses"][k] == scores["losses"][k][0] for k in ARMS),
            "POST_FIRST_PARITY",
        )
    return dict(cursor=cursor, visit=position, control=original, candidate=scores)


def contact_norms(model, loss):
    """Direct term gradients for each family on a single microbatch."""
    groups = {}
    if hasattr(model, "backbone"):
        for scope in ("specialist_encoder", "mtf_family_encoder"):
            families = getattr(model.backbone, scope)
            need(len(families) == 8, "POST_FAMILIES")
            for name, child in families.items():
                groups[scope + "." + name] = [
                    t for t in child.parameters() if t.requires_grad
                ]
    else:
        groups["shared"] = list(model.shared.parameters())
    params = [v for group in groups.values() for v in group]
    grad = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    active = {
        id(v): g.detach().norm()
        for v, g in zip(params, grad, strict=True)
        if g is not None
    }
    norms = {
        k: float(torch.stack([active[id(t)] for t in group if id(t) in active]).norm())
        for k, group in groups.items()
    }
    return norms


def contact(model, loss):
    norms = contact_norms(model, loss)
    need(all(np.isfinite(v) and v > 0 for v in norms.values()), "POST_DIRECT_GRADIENTS")
    return norms


def update(models, opts, data, cursor, index, size):
    for model in models.values():
        model.train()
    need(set(models) == set(opts) and set(models) in (set(ARMS), {"sequence"}), "POST_ARMS")
    totals = {arm: np.zeros(3) for arm in models}
    extra = {"sequence_only": True} if set(models) == {"sequence"} else {}
    support = 0
    probes = {}
    for j, (x, features, values, clock) in enumerate(
        w.batches(*data, index, "cuda:0", expected_rows=size, **extra)
    ):
        end, outcome, present, crossings, close = values
        support += int(a.risk._observed(end, outcome, clock)[0].sum())
        for arm, out in w.forward(models, x, features).items():
            costs = path.terms(
                out,
                end,
                outcome,
                present,
                crossings.long(),
                close.long(),
                clock,
                nominal_batch_rows=a.B,
            )
            terms = torch.stack(costs)
            need(torch.isfinite(terms).all(), "POST_LOSS")
            if cursor == 3 and j == 0:
                probes[arm] = dict(
                    opposite=contact(models[arm], costs.opposite),
                    close=contact(models[arm], costs.close),
                )
            terms.sum().backward()
            totals[arm] += terms.detach().cpu().numpy()
    need(support > 0, "POST_EMPTY")
    changed = {}
    for arm, model in models.items():
        heads = {
            "close": model.readout.close_weight,
            "opposite": model.readout.opposite.weight,
        }
        before = {k: v.detach().clone() for k, v in heads.items()}
        need(
            all(
                v.grad is not None and torch.count_nonzero(v.grad) > 0
                for v in heads.values()
            ),
            "POST_HEAD_GRADIENTS",
        )
        changed[arm] = w.apply_step(model, opts[arm], cursor)
        for k, v in heads.items():
            state = opts[arm].state[v]
            need(
                state["step"].item() == cursor
                and not torch.equal(v, before[k])
                and state["exp_avg"].count_nonzero() > 0
                and state["exp_avg_sq"].count_nonzero() > 0,
                "POST_HEAD_UPDATE",
            )
    return dict(
        cursor=cursor,
        support=support,
        losses={k: v.tolist() for k, v in totals.items()},
        arms=changed,
        contacts=probes,
    )


def require_replay(actual, source):
    need(
        actual["trajectory"] == source["trajectory"]
        and actual["steps"] == source["steps"][RESUME:]
        and len(actual["steps"]) == 2
        and actual["final_sha256"] == source["final_sha256"]
        and actual["checkpoint_sha256"] == source["checkpoint_sha256"]
        and actual["cursor"] == source["cursor"] == 4,
        "POST_EXACT_REPLAY",
    )


def measure(p, guard):
    need(p["role"] in ("pwarm", "pcold"), "POST_REHEARSAL_ONLY")
    tr = p["trajectory"]
    initial = read(tr["initial_result"])
    reference, _, _ = task.year_reference(p, initial["labels"])
    need(
        w.digest({k: v.numpy() for k, v in reference.items()})
        == tr["reference_sha256"],
        "POST_REFERENCE",
    )
    loaded, provider, old, _, _ = w.build(p, guard)
    del old
    models, opts = twins(loaded, reference)
    need(
        {k: w.digest(a.state_arrays(v)) for k, v in loaded.items()}
        == tr["initial_sha256"],
        "POST_MODEL_IDENTITY",
    )
    cold = p["role"] == "pcold"
    outputs = {}
    checkpoint = None
    if cold:
        prior = read(p["previous_result"])
        item = prior["outputs"][CK]
        need(item["arrays"] == p["inputs"][CK], "POST_COLD_FILE")
        arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
        checkpoint = prior["checkpoint_sha256"]
        w.restore(models, opts, arrays, RESUME, tr, checkpoint)
        del arrays
    tape = task.native_train_tape(p, guard)
    retained = task.retained_rows(p, tape)
    steps = []
    times = []
    positions = visits(p["basis"])
    need(positions == tr["visits"], "POST_VISITS")
    for year in (2021, 2022):
        y, report = task.prepare_year(p, guard, year, tape, retained[year])
        need(report == initial["labels"][str(year)], "POST_LABEL_REPLAY")
        pack, z, clock = w.partition(p, guard, year)
        need(
            np.array_equal(provider.issue_ns[pack["source_rows"]], pack["issue_ns"])
            and task.target_digest(pack, clock, y) == report["label_sha256"]
            and all(
                torch.equal(u, v) for u, v in zip(a.tensors(z), y[:2], strict=True)
            ),
            "POST_TRAIN_YEAR",
        )
        del z
        for cursor, visit in enumerate(positions, 1):
            if visit[2] != year or (cold and cursor <= RESUME):
                continue
            t = time.monotonic()
            steps.append(step(models, opts, (provider, pack, y, clock), cursor, visit))
            times.append(time.monotonic() - t)
            if cursor == RESUME:
                saved = w.snapshot(models, opts, cursor, tr)
                checkpoint = w.digest(saved)
                outputs[CK] = a.save(p, CK, saved)
                restored = a.load_named(outputs[CK]["arrays"], guard, tuple(saved))
                need(w.digest(restored) == checkpoint, "POST_SAVE")
                del saved, restored
            print("POST_MATCH", cursor, visit, times[-1], flush=True)
        del pack, y, clock
    end = steps[-1]["cursor"]
    final = w.digest(w.snapshot(models, opts, end, tr))
    need(
        end == 4
        and len(steps) == p["updates_per_arm"] == STEPS[p["role"]]
        and checkpoint != final
        and torch.cuda.max_memory_reserved() <= w.f.cuda.core.LARGER_VRAM_MAX,
        "POST_MECHANICS_COMPLETE",
    )
    result = dict(
        role=p["role"],
        trajectory=tr,
        steps=steps,
        cursor=end,
        updates_per_arm=len(steps),
        optimizer_updates=4 * len(steps),
        checkpoint_sha256=checkpoint,
        checkpoint_cursor=RESUME,
        final_sha256=final,
        exact_replay=cold,
        outputs=outputs,
        step_seconds=times,
        rows=sum(v["visit"][4] for v in steps),
        full_epoch=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        scaling_authorized=False,
    )
    if cold:
        require_replay(result, prior)
    return result
