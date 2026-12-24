"""Paired chronological TRAIN updates with exact historical control replay."""

import json
import time

import numpy as np
import torch

from gx1.audit import native_m5_post_hit_fresh_initial_v1 as initial
from gx1.audit import native_m5_post_hit_prefix_training_v1 as fold
from gx1.audit import native_m5_post_hit_signed_pilot_v1 as signed
from gx1.models import native_m5_fresh_first_v1 as fresh

a, w, post, ten, need, read = fold.a, fold.w, fold.post, fold.ten, fold.need, fold.read
KEYS = signed.KEYS
FILES = {key: f"FRESH_{key[:4]}.npz" for key in initial.CONTROLS}


EPOCHS = {"fresh23r": ("2022_recent", "2023_recent"), "fresh24r": ("2024_recent",)}
BUDGET = {"fresh23r": 830, "fresh24r": 831}
GROUPS = {
    "fresh": (fold.run.FRESH, fold.run.FRESH_FIT),
    "h1": (fold.run.H1_FRESH, fold.run.H1_FRESH_FIT),
    "h1_touch": (fold.run.H1_TOUCH, fold.run.H1_TOUCH_FIT),
    "h1_t75": (fold.run.H1_T75, fold.run.H1_T75_FIT),
    "h1_t75_equal": (fold.run.H1_T75_EQUAL, fold.run.H1_T75_EQUAL_FIT),
    "h1_t75_first": (fold.run.H1_T75_FIRST, fold.run.H1_T75_FIRST_FIT),
}
# The original scorer iterates EPOCHS for M5 only.
FIT_EPOCHS = {}
for _, roles in GROUPS.values():
    for alias, original in zip(roles, EPOCHS, strict=True):
        FIT_EPOCHS[alias] = EPOCHS[original]
        BUDGET[alias] = BUDGET[original]


def group(role):
    matches = [
        (tag, pair, fits) for tag, (pair, fits) in GROUPS.items() if role in pair + fits
    ]
    need(len(matches) == 1, "FRESH_ROLE")
    return matches[0]


def checkpoint(key, year=None):
    if year is None:
        return FILES[key]
    need(key in FILES and 2021 <= year < int(key[:4]), "FRESH_CHECKPOINT_YEAR")
    return f"FRESH_{key[:4]}_{year}.npz"


def recipe(full=False, *, touch=False):
    if touch:
        return dict(
            recipe(full),
            role="touch_epoch" if full else "touch_mechanics",
            fresh="FreshTouch",
            change="Both add touch_brier on fused M5, summing UP and DOWN squared errors per nominal 2 × 256. Only sequence backpropagates it through hidden.",
        )
    if full:
        return dict(
            recipe(),
            role="fresh_epoch",
            full_epoch=True,
            order="One chronological TRAIN pass from each original INITIAL. Pair dropout draws and retain the F22R, F23R and F24R groups and tails.",
            checks="Separate norm clipping for the fresh head. One AdamW per arm. Match both arms at step one, every historical control step and each year-end state including moments and RNG.",
            checkpoint_unit="year",
            checkpoint_after="each fold year",
        )
    return dict(
        ten.recipe(False),
        role="fresh_mechanics",
        arms=list(KEYS),
        versions=["detached", "shared"],
        fresh=fresh.FUNCTION,
        order="Original four chronological F22W, F23W and F24W groups. Reset each fold to its own INITIAL and pair each dropout draw.",
        change="Both add first_nll per nominal 256 on fused M5. Only sequence backpropagates it through hidden.",
        fresh_clip=w.CLIP,
        checks="Separate norm clipping for the fresh head. One AdamW per arm. Match both arms at step one and recover the original detached checkpoint including moments and RNG at steps two and four.",
    )


def branch(model, counts):
    dev = model.readout.weight.device
    rng = post.rng_state(dev)
    need(not hasattr(model.readout, "fresh"), "FRESH_ALREADY_ATTACHED")
    cls = fresh.FreshTouch if counts.shape == (2, 2) else fresh.FreshFirst
    model.readout.fresh = cls(model.width, counts).to(dev)
    models, opts = signed.branch(model, w.optimizer(model))
    need(
        post.same_rng(rng, post.rng_state(dev))
        and not any(o.state for o in opts.values()),
        "FRESH_BRANCH",
    )
    return models, opts


def legacy_digest(arrays, trajectory):
    """Project the paired checkpoint onto the exact original sequence and AdamW layout."""
    manifest = json.loads(arrays["manifest"].tobytes())
    names = manifest["owners"][KEYS[0]]
    need(
        names == manifest["owners"][KEYS[1]]
        and names[-2:] == ["readout.fresh.weight", "readout.fresh.bias"],
        "FRESH_OWNERS",
    )
    original = dict(
        cursor=manifest["cursor"],
        contract=trajectory,
        owners={"sequence": names[:-2]},
        recipe=trajectory["post_hit_recipe"],
    )
    result = {k: v for k, v in arrays.items() if k.startswith("rng_")}
    result["manifest"] = np.frombuffer(w.f.h.encoded(original), dtype=np.uint8)
    prefix = KEYS[0] + "_"
    for key, value in arrays.items():
        if not key.startswith(prefix):
            continue
        name = key[len(prefix) :]
        if name.startswith(a.base.state_key("readout.fresh.")):
            continue
        if name.startswith("adam_") and int(name.split("_")[1]) >= len(names) - 2:
            continue
        result["sequence_" + name] = value
    return w.digest(result)


def apply(model, opt, cursor, report):
    head = model.readout
    weights = (head.opposite.weight, head.close_weight, head.fresh.weight)
    before = [v.detach().clone() for v in weights]

    def active(v, values):
        # Each marginal must contribute and update independently.
        if v is head.fresh.weight:
            return values.any(dim=1).all()
        return values.count_nonzero()

    need(
        all(v.grad is not None and active(v, v.grad) for v in weights),
        "FRESH_HEAD_GRADIENT",
    )
    metrics = w.apply_step(model, opt, cursor, separate_fresh=True)
    for v, prior in zip(weights, before, strict=True):
        state = opt.state[v]
        need(
            state["step"].item() == cursor
            and active(v, v != prior)
            and active(v, state["exp_avg"])
            and active(v, state["exp_avg_sq"]),
            "FRESH_HEAD_UPDATE",
        )
    for k in ("norm_before_clip", "active", "changed"):
        report[k] = metrics.pop("fresh_" + k)
    return metrics


def update(models, opts, data, cursor, index, size):
    need(tuple(models) == KEYS == tuple(opts), "FRESH_ARM_ORDER")
    dev = models["sequence"].readout.weight.device
    totals = {k: np.zeros(3) for k in KEYS}
    reports = {k: dict(loss=0.0, hidden_norm=0.0) for k in KEYS}
    contacts, support = {}, 0
    for model in models.values():
        model.train()
    labels = data[2][-1][index * a.B : index * a.B + size]
    counts = initial._support(labels.numpy())
    need(len(labels) == size and counts[0] < size, "FRESH_SUPPORT")
    for j, (_, features, y, clock) in enumerate(
        w.batches(*data, index, dev, expected_rows=size, sequence_only=True)
    ):
        support += int(a.risk._observed(y[0], y[1], clock)[0].sum())
        rng = post.rng_state(dev)
        after = None
        for key, model in models.items():
            shared = key == "sequence"
            if shared:
                post.reset_rng(rng, dev)
            out, hidden = model(**features)
            costs = post.path.terms(out, *y[:5], clock, nominal_batch_rows=a.B)
            terms = torch.stack(costs)
            logit = model.readout.fresh(hidden[:, 0], shared=shared)
            extra = initial._loss(logit, y[5])
            (grad,) = torch.autograd.grad(
                extra, hidden, retain_graph=True, allow_unused=True
            )
            need((grad is not None) == shared, "FRESH_ROUTE")
            report = reports[key]
            if shared:
                masked = (y[5][:, 0] if y[5].ndim == 2 else y[5]) < 0
                need(
                    torch.isfinite(grad).all()
                    and not grad[:, 1:].count_nonzero()
                    and not grad[masked].count_nonzero(),
                    "FRESH_MASK",
                )
                report["hidden_norm"] += float(grad.square().sum())
            if cursor == 3 and j == 0:
                contacts[key] = dict(
                    opposite=post.contact(model, costs.opposite),
                    close=post.contact(model, costs.close),
                )
            if shared and cursor == 3 and "contact" not in report and (y[5] >= 0).any():
                report["contact"] = post.contact(model, extra)
            loss = terms.sum() + extra
            need(torch.isfinite(loss), "FRESH_LOSS")
            loss.backward()
            totals[key] += terms.detach().cpu().numpy()
            report["loss"] += float(extra.detach())
            if shared:
                need(post.same_rng(after, post.rng_state(dev)), "FRESH_PAIRED_RNG")
            else:
                after = post.rng_state(dev)
            del out, hidden, costs, terms, logit, extra, grad, loss
    reports["sequence"]["hidden_norm"] **= 0.5
    need(
        support > 0
        and all(r["loss"] > 0 for r in reports.values())
        and (reports["sequence"]["hidden_norm"] > 0) == (cursor > 1)
        and ("contact" in reports["sequence"]) == (cursor == 3),
        "FRESH_TRANSITION",
    )
    arms = {k: apply(m, opts[k], cursor, reports[k]) for k, m in models.items()}
    if cursor == 1:
        left, right = KEYS
        need(
            np.array_equal(totals[left], totals[right])
            and reports[left] == reports[right]
            and arms[left] == arms[right],
            "FRESH_FIRST_STEP",
        )
    return dict(
        cursor=cursor,
        support=support,
        losses={k: v.tolist() for k, v in totals.items()},
        arms=arms,
        contacts=contacts,
        fresh=reports,
        fresh_support=counts,
    )


def check_step(step, reference):
    """Compare the original part of the detached arm with its historical step."""
    actual = {k: step[k] for k in ("cursor", "support", "visit", "support_by_loss")}
    for k in ("losses", "arms", "contacts"):
        actual[k] = {"sequence": step[k][KEYS[0]]} if step[k] else {}
    need(actual == reference, "FRESH_HISTORICAL_STEP")


def annual_digest(original, year):
    """F22R has just one year and stored only its final digest."""
    role = original["role"]
    need(
        role in ("f22r", "f23r", "f24r") and original["full_epoch"], "FRESH_ANNUAL_ROLE"
    )
    years = [str(y) for y in range(2021, 2000 + int(role[1:3]))]
    states = original.get("annual_sha256", {"2021": original["final_sha256"]})
    need(
        str(year) in years
        and set(states) == set(years)
        and len(set(states.values())) == len(years)
        and all(len(v) == 64 for v in states.values())
        and states[years[-1]]
        == original["final_sha256"]
        == original["checkpoint_sha256"],
        "FRESH_ANNUAL_DIGEST",
    )
    return states[str(year)]


def snapshot(models, opts, cursor, tr, original, *, year=None):
    arrays = w.snapshot(models, opts, cursor, tr)
    if cursor == 1:
        left, right = (
            w.digest(
                {
                    k[len(arm) + 1 :]: v
                    for k, v in arrays.items()
                    if k.startswith(arm + "_")
                }
            )
            for arm in KEYS
        )
        need(left == right, "FRESH_IDENTICAL_STEP")
    else:
        expected = (
            annual_digest(original, year)
            if year is not None
            else original[
                "checkpoint_sha256" if cursor == post.RESUME else "final_sha256"
            ]
        )
        need(
            legacy_digest(arrays, original["trajectory"]) == expected,
            "FRESH_HISTORICAL_STATE",
        )
        need(
            any(
                not torch.equal(v, u)
                for (k, v), u in zip(
                    models[KEYS[0]].named_parameters(),
                    models[KEYS[1]].parameters(),
                    strict=True,
                )
                if v.requires_grad and not k.startswith("readout.")
            ),
            "FRESH_SHARED_CHANGE",
        )
    return arrays


def run_fold(p, guard, key, model, baseline, previous, outputs, partition):
    tr, full = p["trajectory"], p["full_epoch"]
    cold = previous is not None
    page = p["pages"][key[:4]]
    counts = initial.start_counts(page, equal=p.get("equal_start", False))
    models, opts = branch(model, torch.tensor(counts, dtype=torch.long))
    visits = fold.visits(p["schedules"][key], full, cut=int(key[:4]))
    original = read(tr["controls"][key])
    need(
        w.digest(a.state_arrays(model))
        == tr["fresh_sha256"][key]
        == baseline["fresh_sha256"]
        and visits == tr["visits"][key] == original["trajectory"]["visits"]
        and original["trajectory"]["initial_sha256"] == tr["initial_sha256"][key],
        "FRESH_START",
    )
    saved, annual = None, {}
    if cold:
        name = checkpoint(key)
        item = previous["outputs"][name]
        need(item["arrays"] == p["inputs"][name], "FRESH_COLD_INPUT")
        arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
        saved = previous["checkpoint_sha256"][key]
        w.restore(models, opts, arrays, post.RESUME, tr, saved)
        need(
            legacy_digest(arrays, original["trajectory"])
            == original["checkpoint_sha256"],
            "FRESH_COLD_CONTROL",
        )
        del arrays
    steps, times = [], []
    for cursor, visit in enumerate(visits, 1):
        if cold and cursor <= post.RESUME:
            continue
        start = time.monotonic()
        _, _, year, index, size = visit
        data = partition(key, year)
        row = baseline["years"][str(year)]
        support = fold.epoch.support(data[2][:5], data[3], index, size)
        need(support == row["support"][index], "FRESH_ORIGINAL_SUPPORT")
        step = update(models, opts, data, cursor, index, size)
        del data
        need(
            step["fresh_support"] == row["fresh"]["support"][index],
            "FRESH_BATCH_SUPPORT",
        )
        step.update(visit=visit, support_by_loss=support)
        check_step(step, original["steps"][cursor - 1])
        steps.append(step)
        if cursor == 1:
            snapshot(models, opts, cursor, tr, original)
        end = full and (cursor == len(visits) or visits[cursor][2] != year)
        if end or (not full and cursor == post.RESUME):
            boundary = year if end else None
            name = checkpoint(key, boundary)
            arrays = snapshot(models, opts, cursor, tr, original, year=boundary)
            saved = w.digest(arrays)
            item = outputs[name] = a.save(p, name, arrays)
            keys = tuple(arrays)
            del arrays
            back = a.load_named(item["arrays"], guard, keys)
            if full:
                w.restore(models, opts, back, cursor, tr, saved)
                annual[str(year)] = saved
            else:
                need(w.digest(back) == saved, "FRESH_SAVE")
            del back
        torch.cuda.synchronize()
        times.append(time.monotonic() - start)
        if not full or cursor == 1 or cursor % 50 == 0 or end:
            print(
                "FRESH",
                key,
                cursor,
                year,
                index,
                size,
                round(times[-1], 2),
                saved if end else "",
                flush=True,
            )
    if full:
        # w.restore has already re-snapshotted and verified the final live state.
        final = saved
        need(
            set(annual) == set(baseline["years"])
            and len(set(annual.values())) == len(annual)
            and cursor == len(steps) == len(visits) == original["cursor"]
            and sum(s["visit"][-1] for s in steps) == page["rows"],
            "FRESH_EPOCH",
        )
    else:
        final = w.digest(snapshot(models, opts, cursor, tr, original))
        need(
            saved
            and saved != final
            and cursor == 4
            and len(steps) == p["updates_per_arm"],
            "FRESH_FOLD",
        )
    report = dict(
        steps=steps,
        step_seconds=times,
        cursor=cursor,
        checkpoint_sha256=saved,
        final_sha256=final,
        rows=sum(s["visit"][-1] for s in steps),
    )
    if full:
        report["annual_sha256"] = annual
    if cold:
        post.require_replay(
            dict(report, trajectory=tr),
            dict(previous["folds"][key], trajectory=previous["trajectory"]),
        )
    return report


def measure(p, guard):
    role, tr = p["role"], p["trajectory"]
    tag, (warm, cold_role), fits = group(role)
    touch = tag in ("h1_touch", "h1_t75", "h1_t75_equal")
    cold, full = role == cold_role, role in fits
    keys = FIT_EPOCHS.get(role, tuple(FILES))
    budget = BUDGET[role] if full else 2 if cold else 4
    need(
        (full or role in (warm, cold_role))
        and p.get("equal_start", False) is (tag == "h1_t75_equal")
        and p["full_epoch"] is full
        and tr["post_hit_recipe"] == recipe(full, touch=touch)
        and tr["initial_sha256"] == p["initial_sha256"]
        and p["updates_per_arm"] == budget
        and set(tr["visits"]) == set(tr["controls"]) == set(keys),
        "FRESH_ROLE",
    )
    baseline = read(tr["initial_result"])["arms"]
    previous = None
    if cold:
        previous = read(
            p["previous_result"],
            initial.h.EVIDENCE / fold.run.ROLES[warm] / "RESULT.json",
        )
        need(
            previous["role"] == warm and previous["trajectory"] == tr,
            "FRESH_WARM_RECEIPT",
        )
    provider = initial.prefix.s.check.load_provider(p, "archive", guard)
    starts = read(p["starts"])["starts"]
    field = "touch" if touch else "side"
    digest_key, _ = initial._keys(touch)
    side = a.load_named(p["inputs"]["fresh"], guard, (field,))[field]
    first = p["axes"]["2021"]["first_source_row"]
    n = p["pages"]["2024"]["rows"]
    need(
        side.dtype == np.int8 and side.shape == ((n, 2) if touch else (n,)),
        "FRESH_LABELS",
    )
    models = {}
    for key in keys:
        page = p["pages"][key[:4]]
        labels = side[: page["rows"]]
        need(
            initial.digest(labels) == page[digest_key] == baseline[key][digest_key]
            and (not touch or initial._support(labels) == page["support"]),
            "FRESH_SIDE_HASH",
        )
        a.reset()
        model, before = initial.init.cold.restore(p, key, starts[key], guard, provider)
        need(
            w.digest(before) == tr["initial_sha256"][key]
            and not model.training
            and not torch.cuda.is_initialized(),
            "FRESH_CPU",
        )
        models[key] = model
        del before, model
    dev = torch.device(
        initial.cuda.core.future_cuda_seed_and_runtime(
            dict(recipe=dict(seed=initial.init.base.SEED), metadata=p["metadata"])
        )["device"]
    )
    torch.set_num_threads(1)
    rng = post.rng_state(dev)
    records = read(p["label_result"])["years"]
    cache, opened = {}, []

    def partition(key, year):
        if (key, year) in cache:
            return cache[key, year]
        if year not in cache:
            need(year not in opened, "FRESH_REREAD")
            cache.clear()
            cache[year] = initial.init.partition(
                p, guard, year, records[str(year)], provider
            )
            opened.append(year)
        item = p["schedules"][key][year - 2021]
        rows, y, clock = initial.prefix.partition(
            cache[year], item, provider, int(key[:4])
        )
        labels = side[item["first"] - first : item["stop"] - first]
        need(
            initial.digest(labels)
            == baseline[key]["years"][str(year)]["fresh"][digest_key],
            "FRESH_ANNUAL_LABELS",
        )
        cache[key, year] = (
            provider,
            dict(source_rows=rows),
            (*y, torch.from_numpy(labels)),
            clock,
        )
        return cache[key, year]

    outputs, folds = {}, {}
    for key in keys:
        post.reset_rng(rng, dev)
        folds[key] = run_fold(
            p,
            guard,
            key,
            models.pop(key).to(dev),
            baseline[key],
            previous,
            outputs,
            partition,
        )
    peak = torch.cuda.max_memory_reserved()
    updates = sum(len(f["steps"]) for f in folds.values()) * len(KEYS)
    need(
        opened == p["years"] == list(range(2021, int(keys[-1][:4])))
        and set(outputs) == set(p["output_names"])
        and updates == (2 * budget if full else 12 if cold else 24)
        and 0 < peak <= initial.cuda.core.LARGER_VRAM_MAX,
        "FRESH_COMPLETE",
    )
    return dict(
        role=role,
        trajectory=tr,
        folds=folds,
        cursor=budget if full else 4,
        updates_per_arm=p["updates_per_arm"],
        optimizer_updates=updates,
        outputs=outputs,
        rows=sum(f["rows"] for f in folds.values()),
        checkpoint_sha256={k: f["checkpoint_sha256"] for k, f in folds.items()},
        final_sha256={k: f["final_sha256"] for k, f in folds.items()},
        replay_exact=cold,
        full_epoch=full,
        **(
            dict(annual_sha256={k: f["annual_sha256"] for k, f in folds.items()})
            if full
            else {}
        ),
        cuda_peak_reserved_bytes=peak,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        selection=False,
        scaling_authorized=False,
    )
