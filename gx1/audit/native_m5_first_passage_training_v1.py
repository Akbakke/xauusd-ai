"""Paired first-passage TRAIN steps and exact tensor-only resume. No DEV or execution authority."""

import hashlib
import json

import numpy as np
import torch

from gx1.audit import native_m5_first_passage_sequence_forward_v1 as f

a, seq, need, read = f.a, f.seq, f.need, f.read
ARMS = ("compact", "sequence")
CURSOR = 2
STEPS = {"warm": 4, "cold": 4, "scientific": 32}
MICRO = 32
OPT = dict(
    lr=1e-4,
    weight_decay=1e-4,
    betas=[0.9, 0.999],
    eps=1e-8,
    amsgrad=False,
    foreach=False,
    fused=False,
)
CLIP = 1.0
CHECKPOINT = "PAIRED_STATE.npz"


def recipe():
    return dict(
        arms=list(ARMS),
        batch=a.B,
        micro=MICRO,
        steps=STEPS,
        checkpoint_after=CURSOR,
        order="chronological TRAIN prefix 2021 with frozen 2021-24 normalization and prior",
        optimizer="AdamW",
        parameters=OPT,
        clip=CLIP,
        seed=a.base.SEED,
        objective="prefix_nll, nominal 256, unchanged 0.5 M5 control",
        empty_support="stop: all selected batches previously had support",
        initial_backbone="no decay or momentum for zero residual on update one",
        selection=False,
        full_epoch=False,
        DEV=False,
        TEST=False,
    )


def digest(arrays):
    sha = hashlib.sha256()
    for key, x in sorted(arrays.items()):
        sha.update(json.dumps([key, x.dtype.str, x.shape]).encode())
        sha.update(x.tobytes())
    return sha.hexdigest()


def allowed(k):
    if k.startswith(("readout.", "shared.")):
        return True
    return k.startswith("backbone.") and not k.split(".")[1].startswith(
        ("exit_", "head_", "task_log_variances", "entry_decision_token", "unified_exit")
    )


def optimizer(m):
    selected = {}
    for name, param in m.named_parameters():
        if not allowed(name):
            param.requires_grad_(False)
        if param.requires_grad:
            selected[name] = param
    need(
        set(selected) >= {"readout.weight", "readout.bias"} and len(selected) > 2,
        "ENTRY_PARAMETERS",
    )
    opt = torch.optim.AdamW(
        list(selected.values()), **{**OPT, "betas": tuple(OPT["betas"])}
    )
    return opt


def manifest(models, opts, cursor, contract):
    owners = {}
    for key, m in models.items():
        names = {id(v): k for k, v in m.named_parameters() if v.requires_grad}
        group = opts[key].param_groups
        need(
            len(group) == 1 and {id(x) for x in group[0]["params"]} == set(names),
            "OPTIMIZER_OWNERS",
        )
        owners[key] = [names[id(x)] for x in group[0]["params"]]
    return dict(cursor=cursor, contract=contract, owners=owners, recipe=recipe())


def snapshot(models, opts, cursor, contract):
    arrays = {
        "manifest": np.frombuffer(
            f.h.encoded(manifest(models, opts, cursor, contract)), dtype=np.uint8
        ),
        "rng_cpu": torch.get_rng_state().numpy().copy(),
    }
    if next(next(iter(models.values())).parameters()).is_cuda:
        arrays["rng_cuda"] = torch.cuda.get_rng_state().numpy().copy()
    for key, model in models.items():
        arrays.update({key + "_" + k: v for k, v in a.state_arrays(model).items()})
        state = opts[key].state_dict()["state"]
        for i, slot in state.items():
            need(set(slot) == {"step", "exp_avg", "exp_avg_sq"}, "ADAM_SLOTS")
            for name, t in slot.items():
                x = t.detach().cpu().numpy().copy()
                need(np.isfinite(x).all(), "FINITE_MOMENTS")
                arrays[f"{key}_adam_{i}_{name}"] = x
    return arrays


def restore(models, opts, arrays, cursor, contract, expected):
    need(
        digest(arrays) == expected
        and arrays["manifest"].tobytes()
        == f.h.encoded(manifest(models, opts, cursor, contract)),
        "CHECKPOINT_IDENTITY",
    )
    for key, m in models.items():
        state = {}
        for name, v in m.state_dict().items():
            x = torch.from_numpy(arrays[key + "_" + a.base.state_key(name)])
            need(x.shape == v.shape and x.dtype == v.dtype, "STATE_HEADER")
            state[name] = x
        m.load_state_dict(state, strict=True)
        opt = opts[key]
        saved = opt.state_dict()
        for i, param in enumerate(opt.param_groups[0]["params"]):
            prefix = f"{key}_adam_{i}_"
            if prefix + "step" in arrays:
                slots = {
                    k: torch.from_numpy(arrays[prefix + k].copy())
                    for k in ("step", "exp_avg", "exp_avg_sq")
                }
                need(
                    slots["step"].item() in (cursor, cursor - 1)
                    and all(
                        slots[k].shape == param.shape for k in ("exp_avg", "exp_avg_sq")
                    ),
                    "STEP_CURSOR",
                )
                saved["state"][i] = slots
        opt.load_state_dict(saved)
    torch.set_rng_state(torch.from_numpy(arrays["rng_cpu"]))
    if "rng_cuda" in arrays:
        torch.cuda.set_rng_state(torch.from_numpy(arrays["rng_cuda"]))
    need(digest(snapshot(models, opts, cursor, contract)) == expected, "EXACT_RESTORE")


def build(p, guard):
    a.reset()
    pack = a.bind_pack(p, guard, a.TRAIN[0])
    del pack["target_bps"]
    z = a.load_named(
        p["inputs"][a.TARGETS[0]],
        guard,
        (
            "issue_ns",
            "source_rows",
            "outcome",
            "event_lead",
            "risk_end_lead",
            "anchor_known",
            "atr_asof",
            "risk_mark_atr",
        ),
    )
    need(
        all(np.array_equal(pack[k], z[k]) for k in ("issue_ns", "source_rows")),
        "TRAIN_ROWS",
    )
    opened = a.clock(pack["issue_ns"])
    mask, ledger = a.passage_masks(pack, z, opened)
    control = read(p["scale_result"])["years"]["2021"]["control"]
    need(
        control["row_masks_sha256"] == mask and control["by_lead"] == ledger.tolist(),
        "TRAIN_MASKS",
    )
    verified = read(p["sequence_result"])
    counts = torch.tensor(verified["train_counts"], dtype=torch.int64)
    guard["active_inputs"] = [p["inputs"]["feature_archive"]["path"]]
    provider = a.base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    need(
        np.array_equal(provider.issue_ns[pack["source_rows"]], pack["issue_ns"]),
        "NATIVE_CLOCK",
    )
    models = {}
    for key, filename in zip(ARMS, (a.SHARED_STATE, seq.STATE), strict=True):
        rec = read(p["origins"][key])["outputs"][filename]
        need(p["inputs"][filename] == rec["arrays"], "INITIAL_FILE")
        saved = a.load_named(rec["arrays"], guard, tuple(rec["array_headers"]))
        rng = saved.pop("rng")
        if key == "compact":
            norm = {
                k: saved[a.base.state_key(k)]
                for k in ("input_mean", "input_scale", "range_pairs")
            }
            torch.manual_seed(a.base.SEED)
            model = a.CompactPassage(norm, counts, shared_time=True).eval()
        else:
            norm = json.loads(saved.pop("normalization").tobytes())
            binding = provider.input_binding(norm)
            need(
                binding == verified["input_binding"]
                and norm["fit_population"] == verified["population"],
                "NATIVE_NORMALIZATION",
            )
            model = seq.factory(p["factory"], norm, binding, counts)
        a.restore_exact(model, saved)
        need(np.array_equal(rng, torch.get_rng_state().numpy()), "INITIAL_RNG")
        models[key] = model
    need(not torch.cuda.is_initialized(), "NO_EARLY_CUDA")
    runtime = f.cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=a.base.SEED), metadata=p["metadata"])
    )
    torch.set_num_threads(1)
    for m in models.values():
        before = a.state_arrays(m)
        m.to(runtime["device"])
        a.bookend(m, before)
    return models, provider, pack, a.tensors(z), opened


def batches(provider, pack, targets, opened, index, device):
    start = index * a.B
    need(start + a.B <= len(opened) and index >= 0, "FULL_BATCH")
    rows = pack["source_rows"][start : start + a.B]
    raw = provider.gather(rows, max_rows=a.B)
    for left in range(0, a.B, MICRO):
        s = slice(left, left + MICRO)
        t = slice(start + left, start + left + MICRO)
        features = {k: torch.from_numpy(v[s]).to(device) for k, v in raw.items()}
        yield (
            torch.from_numpy(pack["values"][t]).to(device),
            features,
            tuple(v[t].to(device) for v in targets),
            opened[t].to(device),
        )


def forward(m, x, features):
    return {"compact": m["compact"](x), "sequence": m["sequence"](**features)[0]}


def score(models, data, count, initial):
    for m in models.values():
        m.eval()
    scores = dict.fromkeys(ARMS, 0.0)
    signatures = {k: hashlib.sha256() for k in ARMS}
    with torch.no_grad():
        for i in range(count):
            for x, features, target, clock in batches(*data, i, "cuda:0"):
                for k, out in forward(models, x, features).items():
                    if initial:
                        need(
                            torch.equal(
                                out, models[k].readout.base_logits.expand_as(out)
                            ),
                            "INITIAL_LOGITS",
                        )
                    scores[k] += (
                        float(
                            a.risk.prefix_nll(
                                out, *target, clock, nominal_batch_rows=a.B
                            )
                        )
                        / count
                    )
                    signatures[k].update(out.cpu().contiguous().numpy().tobytes())
    return {
        k: dict(prefix_nll=v, forecast_sha256=signatures[k].hexdigest())
        for k, v in scores.items()
    }


def family_contact(backbone, changed, cursor):
    """The zero output head gates all hidden layers on step 1.
    Local specialists also feed a second zero projection, unlike the TF tokens.
    """

    def touched(group):
        return sorted(
            name
            for name in getattr(backbone, group)
            if any(
                k.startswith("backbone." + group + "." + name + ".") for k in changed
            )
        )

    local = touched("specialist_encoder")
    mtf = touched("mtf_family_encoder")
    message = f"step={cursor} local={local} mtf={mtf}"
    need(
        "backbone.specialist_out.weight" in changed and len(mtf) == 8,
        "PROJECTION_AND_MTF " + message,
    )
    need(
        (cursor == 2 and not local) or (cursor >= 3 and len(local) == 8),
        "LOCAL_AFTER_PROJECTION " + message,
    )
    return local, mtf


def apply_step(model, opt, cursor):
    pairs = [(n, p) for n, p in model.named_parameters() if p.grad is not None]
    need(
        pairs and all(allowed(k) and v.requires_grad for k, v in pairs),
        "ENTRY_GRADIENTS",
    )
    norms = torch.stack([p.grad.detach().norm() for _, p in pairs]).cpu()
    need(bool(torch.isfinite(norms).all()), "NONFINITE_GRADIENT")
    live = {
        name for (name, _), norm in zip(pairs, norms.tolist(), strict=True) if norm > 0
    }
    shared = {k for k in live if not k.startswith("readout.")}
    need(
        "readout.weight" in live
        and "readout.bias" in live
        and bool(shared) == (cursor > 1),
        "GRADIENT_TRANSITION",
    )
    if cursor == 1:
        for k, v in pairs:
            if not k.startswith("readout."):
                v.grad = None
    before = {n: v.detach().clone() for n, v in pairs if n in live}
    norm = torch.nn.utils.clip_grad_norm_(
        opt.param_groups[0]["params"], CLIP, error_if_nonfinite=True, foreach=False
    )
    opt.step()
    delta = torch.stack(
        [(v.detach() - before[k]).abs().max() for k, v in pairs if k in before]
    ).cpu()
    need(bool(torch.isfinite(delta).all()), "FINITE_CHANGE")
    changed = {k for k, d in zip(before, delta.tolist(), strict=True) if d > 0}
    need(
        "readout.weight" in changed
        and (cursor == 1 or bool(changed & shared))
        and opt.state[model.readout.weight]["step"].item() == cursor,
        "REAL_UPDATE",
    )
    families, mtf = [], []
    if hasattr(model, "backbone") and cursor > 1:
        families, mtf = family_contact(model.backbone, changed, cursor)
    opt.zero_grad(set_to_none=True)
    return dict(
        norm_before_clip=float(norm),
        active=len(live),
        changed=len(changed),
        shared_changed=len(changed & shared),
        families=families,
        mtf_families=mtf,
    )


def train_step(models, opts, data, cursor):
    for m in models.values():
        m.train()
    losses = dict.fromkeys(ARMS, 0.0)
    support = 0
    for x, features, target, clock in batches(*data, cursor - 1, "cuda:0"):
        support += int(a.risk._observed(*target, clock)[0].sum())
        for k, out in forward(models, x, features).items():
            loss = a.risk.prefix_nll(out, *target, clock, nominal_batch_rows=a.B)
            need(bool(torch.isfinite(loss)), "FINITE_LOSS")
            loss.backward()
            losses[k] += float(loss.detach())
    need(support > 0, "EMPTY_PREQUALIFIED_BATCH")
    return dict(
        cursor=cursor,
        support=support,
        losses=losses,
        arms={k: apply_step(m, opts[k], cursor) for k, m in models.items()},
    )


def require_replay(actual, reference):
    need(
        actual["steps"] == reference["steps"][CURSOR:]
        and actual["final_sha256"] == reference["final_sha256"]
        and actual["after"] == reference["after"]
        and actual["before"] == reference["before"],
        "REPLAY_DIVERGED",
    )


def measure(p, guard):
    role = p["role"]
    count = STEPS[role]
    models, *data = build(p, guard)
    need(
        not models["sequence"].backbone.specialist_out.weight.count_nonzero(),
        "LOCAL_ZERO_PROJECTION",
    )
    opts = {k: optimizer(m) for k, m in models.items()}
    contract = p["trajectory"]
    before = score(models, data, count, True)
    need(before["compact"] == before["sequence"], "SAME_INITIAL")
    out = {}
    start = 0
    if role == "cold":
        reference = read(p["previous_result"])
        item = reference["outputs"][CHECKPOINT]
        saved = a.load_named(
            p["inputs"][CHECKPOINT], guard, tuple(item["array_headers"])
        )
        restore(models, opts, saved, CURSOR, contract, reference["checkpoint_sha256"])
        start = CURSOR
        del saved
    steps = []
    for cursor in range(start + 1, count + 1):
        steps.append(train_step(models, opts, data, cursor))
        if (role == "warm" and cursor == CURSOR) or (
            role == "scientific" and cursor == count
        ):
            saved = snapshot(models, opts, cursor, contract)
            checkpoint = digest(saved)
            out[CHECKPOINT] = a.save(p, CHECKPOINT, saved)
            back = a.load_named(out[CHECKPOINT]["arrays"], guard, tuple(saved))
            need(digest(back) == checkpoint, "PUBLISHED_STATE")
            del saved, back
        if cursor in (1, 2, count):
            print("UPDATED", cursor, steps[-1]["support"], flush=True)
    final = digest(snapshot(models, opts, count, contract))
    after = score(models, data, count, False)
    need(
        all(after[k]["forecast_sha256"] != before[k]["forecast_sha256"] for k in ARMS),
        "UNCHANGED_OUTPUT",
    )
    result = dict(
        steps=steps,
        before=before,
        after=after,
        role=role,
        outputs=out,
        final_sha256=final,
        updates_per_arm=len(steps),
        cursor=count,
        rows=count * a.B,
        optimizer_updates=len(steps) * len(models),
        trajectory=contract,
        checkpoint_sha256=checkpoint if out else None,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        full_epoch=False,
    )
    if role == "cold":
        require_replay(result, reference)
        result["exact_replay"] = True
    if role == "scientific":
        need(final == checkpoint, "FINAL_STATE")
    return result
