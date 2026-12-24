"""Paired first-passage TRAIN steps and exact tensor-only resume. Frozen DEV scoring only on the registered continuation."""

import hashlib
import json

import numpy as np
import torch

from gx1.audit import native_m5_first_passage_sequence_forward_v1 as f
from gx1.audit import native_m5_passage_side_metrics_v1 as side_metrics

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
        need(type(opts[key]) is torch.optim.AdamW
             and all(group[0][k] == (tuple(v) if k == "betas" else v) for k, v in OPT.items())
             and not any(group[0].get(k, False) for k in ("maximize", "capturable", "differentiable")),
             "ADAMW_GROUP_CONTRACT")
        owners[key] = [names[id(x)] for x in group[0]["params"]]
    bound = recipe()
    if any(hasattr(m.readout, "opposite") for m in models.values()):
        from gx1.audit import native_m5_post_hit_training_v1 as post

        bound = post.recipe()
        if contract.get("post_hit_recipe", {}).get("full_epoch") is True:
            from gx1.audit import native_m5_post_hit_epoch_v1 as epoch

            bound = epoch.recipe()
        if contract.get("post_hit_recipe", {}).get("role") == "drpilot":
            from gx1.audit import native_m5_post_hit_rank_pilot_v1 as pilot

            bound = pilot.recipe()
        if contract.get("post_hit_recipe", {}).get("role") == "tspilot":
            from gx1.audit import native_m5_post_hit_signed_pilot_v1 as signed

            bound = signed.recipe()
        if contract.get("post_hit_recipe", {}).get("role") in ("ten_mechanics", "tepoch"):
            from gx1.audit import native_m5_post_hit_ten_training_v1 as ten
            bound = ten.recipe(contract["post_hit_recipe"]["role"] == "tepoch")
            need(set(models) == {"sequence"}, "TEN_SEQUENCE_ONLY")
        role = contract.get("post_hit_recipe", {}).get("role")
        if role in ("s22_mechanics", "s22r", "s23_mechanics", "s23r", "s24_mechanics", "s24r"):
            from gx1.audit import native_m5_post_hit_prefix_training_v1 as fold
            bound = fold.recipe(role.endswith("r"), cut=2000+int(role[1:3]), spread=True)
            need(set(models) == {"sequence"}, "SPREAD_SEQUENCE_ONLY")
        if role in ("f24_mechanics", "f24r", "h24_mechanics", "h24r"):
            from gx1.audit import native_m5_post_hit_prefix_training_v1 as fold
            bound = fold.recipe(role in ("f24r", "h24r"), history=role in ("h24_mechanics", "h24r"), cut=2024)
            need(set(models) == {"sequence"}, "FOLD24_SEQUENCE_ONLY")
        if role in ("f23_mechanics", "f23r", "h23_mechanics", "h23r"):
            from gx1.audit import native_m5_post_hit_prefix_training_v1 as fold
            bound = fold.recipe(role in ("f23r", "h23r"), history=role in ("h23_mechanics", "h23r"), cut=2023)
            need(set(models) == {"sequence"}, "FOLD23_SEQUENCE_ONLY")
        if role in ("f22_mechanics", "f22r", "h22_mechanics", "h22r"):
            from gx1.audit import native_m5_post_hit_prefix_training_v1 as fold
            bound = fold.recipe(role in ("f22r", "h22r"), history=role in ("h22_mechanics", "h22r"))
            need(set(models) == {"sequence"}, "FOLD22_SEQUENCE_ONLY")
        if role in ("fresh_mechanics", "fresh_epoch", "touch_mechanics", "touch_epoch"):
            from gx1.audit import native_m5_post_hit_fresh_training_v1 as fresh

            touch = role in ("touch_mechanics", "touch_epoch")
            bound = fresh.recipe(role in ("fresh_epoch", "touch_epoch"), touch=touch)
            need(set(models) == {"control_sequence", "sequence"}
                 and all(hasattr(m.readout, "fresh") and m.readout.fresh.weight.shape[0] == (2 if touch else 1)
                         for m in models.values()), "FRESH_PAIR")
        need(contract.get("post_hit_recipe") == bound, "POST_CHECKPOINT_CONTRACT")
    return dict(cursor=cursor, contract=contract, owners=owners, recipe=bound)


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


def partition(p, guard, year, *, keep_price_targets=False):
    need(year in a.TRAIN, "TRAIN_ONLY")
    pack = a.bind_pack(p, guard, year)
    if not keep_price_targets:
        del pack["target_bps"]
    z = a.load_named(
        p["inputs"][a.TARGETS[a.TRAIN.index(year)]],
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
    control = read(p["scale_result"])["years"][str(year)]["control"]
    need(
        control["row_masks_sha256"] == mask and control["by_lead"] == ledger.tolist(),
        "TRAIN_MASKS",
    )
    return pack, z, opened


def restore_initial_models(p, guard, provider, verified, counts):
    """Load the two original starts before any device or optimizer setup."""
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
    return models


def build(p, guard):
    a.reset()
    pack, z, opened = partition(p, guard, a.TRAIN[0])
    verified = read(p["sequence_result"])
    counts = torch.tensor(verified["train_counts"], dtype=torch.int64)
    guard["active_inputs"] = [p["inputs"]["feature_archive"]["path"]]
    provider = a.base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    need(
        np.array_equal(provider.issue_ns[pack["source_rows"]], pack["issue_ns"]),
        "NATIVE_CLOCK",
    )
    models = restore_initial_models(p, guard, provider, verified, counts)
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


def epoch_visits(basis, *, completed, stop):
    """Yield (update, epoch, TRAIN year, batch index, rows) after an exact cursor."""
    counts = basis["rows_per_partition"]
    need(
        basis["batch_rows"] == a.B
        and len(counts) == len(a.TRAIN)
        and all(type(n) is int and n > 0 for n in counts)
        and sum(counts) == basis["fit_rows"]
        and basis["skipped_unsupported_batches"] == []
        and type(completed) is type(stop) is int
        and 0 <= completed <= stop,
        "EPOCH_BASIS",
    )
    visits = tuple(
        (y, i, s.stop - s.start)
        for y, n in zip(a.TRAIN, counts, strict=True)
        for i, s in enumerate(a.batches(n))
    )
    for done in range(completed, stop):
        epoch, offset = divmod(done, len(visits))
        yield done + 1, epoch + 1, *visits[offset]


def batches(provider, pack, targets, opened, index, device, *, expected_rows=a.B, sequence_only=False):
    start = index * a.B
    n = len(opened)
    # Legacy fixed-budget callers still require a full batch. Only a declared
    # partition tail may be shorter. Never invent rows or repeat the last one.
    need(
        type(expected_rows) is int
        and 0 < expected_rows <= a.B
        and index >= 0
        and min(a.B, n - start) == expected_rows,
        "FULL_BATCH",
    )
    need(
        len(pack["source_rows"]) == n
        and (("values" not in pack) if sequence_only else len(pack["values"]) == n)
        and all(len(x) == n for x in targets),
        "BATCH_AXES",
    )
    rows = pack["source_rows"][start : start + expected_rows]
    raw = provider.gather(rows, max_rows=a.B)
    need(all(len(x) == expected_rows for x in raw.values()), "BATCH_FEATURES")
    for left in range(0, expected_rows, MICRO):
        right = min(left + MICRO, expected_rows)
        s = slice(left, right)
        t = slice(start + left, start + right)
        features = {k: torch.from_numpy(v[s]).to(device) for k, v in raw.items()}
        yield (
            None if sequence_only else torch.from_numpy(pack["values"][t]).to(device),
            features,
            tuple(v[t].to(device=device, dtype=torch.long)
                  if sequence_only and v.dtype != torch.bool else v[t].to(device)
                  for v in targets),
            opened[t].to(device),
        )


def forward(m, x, features):
    if x is None:
        need(set(m) == {"sequence"}, "TEN_FORWARD")
        return {"sequence": m["sequence"](**features)[0]}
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


def apply_step(model, opt, cursor, *, separate_fresh=False):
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
    params = opt.param_groups[0]["params"]
    extra = {}
    if separate_fresh:
        # Even a detached auxiliary head changes the original update if clipped jointly.
        fresh = {n: v for n, v in pairs if n.startswith("readout.fresh.")}
        need(set(fresh) == {"readout.fresh.weight", "readout.fresh.bias"}, "FRESH_GRADS")
        ids = {id(v) for v in fresh.values()}
        main = [v for v in params if id(v) not in ids]
        need(len(ids) == len(params) - len(main) == 2, "FRESH_OWNERS")
        extra["fresh_norm_before_clip"] = float(torch.nn.utils.clip_grad_norm_(
            list(fresh.values()), CLIP, error_if_nonfinite=True, foreach=False
        ))
        params = main
    norm = torch.nn.utils.clip_grad_norm_(
        params, CLIP, error_if_nonfinite=True, foreach=False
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
    if separate_fresh:
        extra["fresh_active"] = len(live.intersection(fresh))
        extra["fresh_changed"] = len(changed.intersection(fresh))
        live.difference_update(fresh)
        changed.difference_update(fresh)
    opt.zero_grad(set_to_none=True)
    return dict(
        **extra,
        norm_before_clip=float(norm),
        active=len(live),
        changed=len(changed),
        shared_changed=len(changed & shared),
        families=families,
        mtf_families=mtf,
    )


def train_step(models, opts, data, cursor, *, index=None, expected_rows=a.B):
    for m in models.values():
        m.train()
    losses = dict.fromkeys(ARMS, 0.0)
    support = 0
    for x, features, target, clock in batches(
        *data,
        cursor - 1 if index is None else index,
        "cuda:0",
        expected_rows=expected_rows,
    ):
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


# One continuation of the closed prefix. No selection based on labels or scores.
LEADS = (2, 3, 4, 5, 6, 9, 12)
KEYS = ("prior", *ARMS)


def schedule(rows):
    need(len(rows) == 4 and a.B == 256, "FOUR_PARTITIONS")
    order = {}
    for y, n in zip(a.TRAIN, rows, strict=True):
        first = 32 if y == 2021 else 0
        axis = np.linspace(first, n // a.B - 1, 12, dtype=np.int64).tolist()
        need(
            len(set(axis)) == 12
            and axis == sorted(axis)
            and axis[0] == first
            and (axis[-1] + 1) * a.B <= n,
            "VISIT_BUDGET",
        )
        order[str(y)] = axis
    return dict(
        start=32,
        end=80,
        extra_batches=order,
        rows_added=48 * a.B,
        update_count_per_arm=48,
        horizons_minutes=[5 * j for j in LEADS],
        dev_years=list(a.DEV),
        references=[
            "fixed TRAIN pooled hazard",
            "always UP",
            "last nonzero adjacent close change on common axis",
        ],
        timing="Brier for any first hit by each horizon including same-bar events; unknown excluded, no ranking on DEV",
        magnitude="0.5 M5-ATR crossing and rank correlation with peak high/low excursion on complete continuous paths",
        direction="UP vs DOWN cumulative probability, exact ties counted as no correct call",
        initial_recipe=recipe(),
        fit_after_dev=False,
        selection=False,
        TEST=False,
    )


def peak_move(tape, z, lead):
    # Require the anchor and every intervening M5 slot, even after a known first hit.
    t = z["issue_ns"]
    idx = np.searchsorted(tape.issue_ns, t)
    eligible = np.flatnonzero(
        (idx + lead < len(tape.issue_ns))
        & z["anchor_known"]
        & np.isfinite(z["atr_asof"])
        & (z["atr_asof"] > 0)
    )
    eligible = eligible[
        tape.issue_ns[idx[eligible] + lead] == t[eligible] + lead * a.base.BAR
    ]
    prices = tape.ohlc
    anchor = prices[idx[eligible] + 1, 3]
    axis = idx[eligible, None] + np.arange(2, lead + 1)
    peak = (
        np.maximum(prices[axis, 1].max(1) - anchor, anchor - prices[axis, 2].min(1))
        / z["atr_asof"][eligible]
    )
    result = np.full(len(t), np.nan)
    result[eligible] = peak
    return result


def _forecast_details(logits, clock):
    # +5 is the anchor. At +10 the first risk interval has index 1 in the CDF.
    indices = [j - 1 for j in LEADS]
    masses = a.risk.cumulative(logits, clock)[:, indices].numpy()
    gap = side_metrics.readout_gap(logits, None)
    fixed = np.column_stack([side_metrics.constant_gap(gap, clock, k) for k in indices])
    return masses, fixed


def _issued_calls(prob, fixed, valid):
    """Count all forecasts admitted by the issue clock, including future gaps."""
    need(
        valid.dtype == np.bool_
        and valid.shape == fixed.shape == (len(prob),)
        and not prob[~valid, 1:].any()
        and np.isnan(fixed[~valid]).all(),
        "ISSUE_CLOCK",
    )
    _, probability, signal = side_metrics._side_values(
        prob[valid, 1], prob[valid, 2], fixed[valid]
    )
    calls = side_metrics._signs(signal)
    return dict(
        **calls,
        ineligible_clock=int((~valid).sum()),
        up_share=calls["up"] / len(signal) if len(signal) else None,
        mean_p_up=float(probability.mean()) if len(signal) else None,
        std_p_up=float(probability.std()) if len(signal) else None,
    )


def _issue_months(issue, year):
    """UTC issue time assigns the month. Include months with no issues explicitly."""
    lo, hi, _ = a.base.year_bounds(year)
    need(
        issue.dtype == np.int64
        and issue.ndim == 1
        and len(issue) > 0
        and lo <= issue[0]
        and issue[-1] < hi
        and (issue[1:] > issue[:-1]).all(),
        "MONTHLY_ISSUE_AXIS",
    )
    start, end = np.asarray([lo, hi - 1], dtype="datetime64[ns]").astype(
        "datetime64[M]"
    )
    months = np.arange(start, end + 1)
    at = np.searchsorted(issue, months.astype("datetime64[ns]").view(np.int64))
    return {
        str(m): slice(int(i), int(j))
        for m, i, j in zip(months, at, [*at[1:], len(issue)], strict=True)
    }


def _monthly_direction(slices, issue, lead, prob, fixed, issued, side, truth, last):
    """Reuse the annual predictions and masks. No new inference or fitting."""
    result = {}
    for month, sl in slices.items():
        times = issue[sl]
        take = np.flatnonzero(side[sl]) + sl.start
        stats = side_metrics._side_metrics(
            prob[take, 1],
            prob[take, 2],
            truth[take] == 1,
            last[take],
            fixed[take],
            include_separation=True,
        )
        for label in ("up", "down"):
            stats["recall_" + label] = side_metrics._ratio(
                stats["correct_" + label], stats["actual_" + label]
            )
        stats["up_gap"] = (
            (stats["mean_p_up"] - stats["actual_up"] / len(take)) if len(take) else None
        )
        result[month] = dict(
            rows=len(times),
            first_issue_ns=int(times[0]) if len(times) else None,
            last_issue_ns=int(times[-1]) if len(times) else None,
            last_horizon_ns=int(times[-1]) + lead * a.base.BAR if len(times) else None,
            issued_side=_issued_calls(prob[sl], fixed[sl], issued[sl]),
            conditional_side=stats,
        )
    return result


def _original_votes(prob, gap, truth):
    """Replay the original comparisons on the same rows, preserving exact odds separately."""
    raw = np.sign(prob[:, 1] - prob[:, 2])
    exact = np.where(np.isnan(gap), raw, np.sign(gap))
    return dict(
        correct=int((raw == truth).sum()),
        up_calls=int((raw > 0).sum()),
        ties=int((raw == 0).sum()),
        changed_with_exact_odds=int((raw != exact).sum()),
    )


def _check_original_year(year, reference):
    """Compare against the original EXTEND report before accepting additional metrics."""
    by_minute = {}
    need(set(year["by_minute"]) == {str(5 * j) for j in LEADS}, "LATER_HORIZONS")
    for minute, item in year["by_minute"].items():
        need(set(item["scores"]) == set(KEYS), "LATER_MODELS")
        scores = {}
        for arm, score in item["scores"].items():
            old = score["original_mass_votes"]
            scores[arm] = {k: old[k] for k in ("correct", "up_calls", "ties")}
            scores[arm].update(
                {k: score[k] for k in ("mean_probability", "brier", "peak_spearman")}
            )
        by_minute[minute] = {
            k: item[k]
            for k in (
                "common",
                "always_up",
                "last",
                "known",
                "actual_rate",
                "peak_rows",
            )
        }
        by_minute[minute]["scores"] = scores
    need(dict(year, by_minute=by_minute) == reference, "LATER_ORIGINAL_YEAR")


def diagnostics(
    z,
    last,
    probs,
    lead,
    peak,
    baseline,
    *,
    constant_gaps=None,
    issued=None,
    issue_months=None,
):
    """Score any barrier on known rows and conditional UP on unambiguous common rows."""
    if constant_gaps is not None:
        need(set(constant_gaps) == set(probs), "SIDE_GAP_KEYS")
    event = (z["outcome"] > 0) & (z["event_lead"] <= lead)
    known = event | (z["risk_end_lead"] >= lead)
    side = event & np.isin(z["outcome"], [1, 2]) & (np.abs(last) == 1)
    truth = np.where(z["outcome"] == 1, 1, -1)
    eligible = np.isfinite(peak)
    need(
        np.all(known[eligible])
        and np.array_equal(peak[eligible] >= 0.5, event[eligible]),
        "EXCURSION_PARITY",
    )
    common = int(side.sum())
    actual = event[known].astype(float)
    need(common > 0 and len(actual) > 0 and eligible.any(), "OBSERVED_SUPPORT")
    positive = truth[side] == 1
    up = int(positive.sum())
    down = common - up
    persist = int((last[side] == truth[side]).sum())
    need(
        (common, up, persist) == tuple(baseline[k] for k in ("common", "LONG", "last"))
        and baseline["unknown"] == int((~known).sum()),
        "FIXED_REFERENCE",
    )
    import pandas as pd

    rank = pd.Series(peak[eligible]).rank().to_numpy()
    scores = {}
    for key, prob in probs.items():
        need(
            prob.shape == (len(side), 4)
            and np.isfinite(prob).all()
            and (prob >= 0).all()
            and np.allclose(prob.sum(1), 1, atol=1e-10, rtol=0),
            "LAW_MASS",
        )
        # Exact logit ties can be lost to roundoff in cumulative masses.
        fixed = np.full(len(side), np.nan)
        if constant_gaps is not None:
            fixed = constant_gaps[key]
            need(fixed.shape == side.shape, "SIDE_GAP_AXIS")
            exact = np.isfinite(fixed)
            need(
                not np.isinf(fixed).any()
                and np.allclose(
                    prob[exact, 1],
                    prob[exact, 1:3].sum(1) * np.exp(-np.logaddexp(0.0, -fixed[exact])),
                    atol=0.0,
                    rtol=1e-11,
                ),
                "SIDE_GAP_MASS",
            )
        direction = side_metrics._side_metrics(
            prob[side, 1],
            prob[side, 2],
            positive,
            last[side],
            fixed[side],
            include_separation=True,
        )
        up_calls, down_calls = direction["up"], direction["down"]
        tp, tn = direction["correct_up"], direction["correct_down"]
        recall_up = tp / up if up else None
        recall_down = tn / down if down else None
        chance = 1 - prob[:, 0]
        ranks = pd.Series(chance[eligible]).rank().to_numpy()
        rho = (
            float(np.corrcoef(rank, ranks)[0, 1])
            if np.ptp(ranks) > 0 and np.ptp(rank) > 0
            else None
        )
        error = chance[known] - actual
        hit = dict(
            rows=len(actual),
            mean_probability=float(chance[known].mean()),
            brier=float(error @ error / len(error)),
        )
        scores[key] = dict(
            correct=tp + tn,
            correct_up=tp,
            correct_down=tn,
            recall_up=recall_up,
            recall_down=recall_down,
            balanced_accuracy=(recall_up + recall_down) / 2 if up and down else None,
            up_calls=up_calls,
            up_call_share=up_calls / common,
            ties=direction["ties"],
            observed_up_given_up_call=tp / up_calls if up_calls else None,
            observed_up_given_down_call=(down_calls - tn) / down_calls
            if down_calls
            else None,
            conditional_side=dict(
                rows=common,
                mean_p_up=direction["mean_p_up"],
                up_gap=direction["mean_p_up"] - up / common,
                brier=direction["brier"],
                log_loss=direction["log_loss"],
                auc=direction["auc"],
                last_auc=direction["last_auc"],
                separation=direction["separation"],
            ),
            any_hit=hit,
            # Preserve the historical any-hit fields for existing readers.
            mean_probability=hit["mean_probability"],
            brier=hit["brier"],
            peak_spearman=rho,
        )
        if issued is not None:
            calls = _issued_calls(prob, fixed, issued)
            need(not (side & ~issued).any(), "ISSUE_SUPPORT")
            scores[key]["issued_side"] = calls
            if issue_months is not None:
                scores[key]["original_mass_votes"] = _original_votes(
                    prob[side], fixed[side], truth[side]
                )
                scores[key]["by_issue_month"] = _monthly_direction(
                    issue_months,
                    z["issue_ns"],
                    lead,
                    prob,
                    fixed,
                    issued,
                    side,
                    truth,
                    last,
                )
    return dict(
        common=common,
        always_up=up,
        always_down=down,
        actual_up_share=up / common,
        last=persist,
        known=len(actual),
        actual_rate=float(actual.mean()),
        peak_rows=int(eligible.sum()),
        scores=scores,
    )


@torch.no_grad()
def frozen_scores(models, provider, pack, target, clock, *, details):
    rows = pack["source_rows"]
    need(
        np.array_equal(provider.issue_ns[rows], pack["issue_ns"])
        and all(not m.training for m in models.values()),
        "FROZEN_CLOCK",
    )
    losses = dict.fromkeys(KEYS, 0.0)
    curves = {k: [] for k in KEYS}
    gaps = {k: [] for k in KEYS}
    for sl in a.batches(len(rows)):
        raw = provider.gather(rows[sl], max_rows=a.B)
        x = torch.from_numpy(pack["values"][sl]).to("cuda:0")
        features = {k: torch.from_numpy(v).to("cuda:0") for k, v in raw.items()}
        values = forward(models, x, features)
        values["prior"] = models["compact"].readout.base_logits.expand_as(
            values["compact"]
        )
        for k, v in values.items():
            logits = v.cpu()
            losses[k] += (
                float(
                    a.risk.prefix_nll(
                        logits,
                        *(t[sl] for t in target),
                        clock[sl],
                        nominal_batch_rows=a.B,
                    )
                )
                * a.B
            )
            if details:
                masses, fixed = _forecast_details(logits, clock[sl])
                curves[k].append(masses)
                gaps[k].append(fixed)
    need(all(np.isfinite(v) for v in losses.values()), "FROZEN_NLL")
    return {k: v / len(rows) for k, v in losses.items()}, (
        {k: (np.concatenate(curves[k]), np.concatenate(gaps[k])) for k in KEYS}
        if details
        else {}
    )


def _check_first_support(z, last, reference):
    """Verify the archived non-model counts at every +10 through +1440 lead."""
    end, code = z["risk_end_lead"], z["outcome"]
    h = a.base.H
    need(
        end.shape == code.shape == last.shape
        and end.ndim == 1
        and end.dtype.kind == "i"
        and ((end >= 0) & (end <= h)).all()
        and ((code >= -1) & (code <= 3)).all()
        and (end[code > 0] >= 2).all()
        and np.array_equal(code == 0, (code <= 0) & (end == h))
        and len(reference) == h - 1,
        "LATER_LEADS",
    )

    # ledger_report has already required end == event_lead for every hit.
    def counts(mask):
        return np.bincount(end[mask], minlength=h + 1).cumsum()

    up, down, both = (counts(code == c)[2:] for c in (1, 2, 3))
    unknown = counts(code < 0)[1:-1]  # first unknown *after* last known step
    common = ((code == 1) | (code == 2)) & (np.abs(last) == 1)
    axes = dict(
        minutes=a.base.HORIZONS[1:],
        up=up,
        down=down,
        same_bar=both,
        known_side=up + down,
        unknown=unknown,
        remaining=len(end) - up - down - both - unknown,
        common=counts(common)[2:],
        LONG=counts(common & (code == 1))[2:],
        last=counts(common & (last == np.where(code == 1, 1, -1)))[2:],
    )
    for key, values in axes.items():
        need(
            np.array_equal(values, [v.get(key) for v in reference]),
            "LATER_SUPPORT_" + key,
        )


def later(p, guard, models, provider, *, original_dev=None, restored_opts=None):
    """Only the original extension can produce a new reference."""
    if original_dev is None:
        need(
            p.get("role") == "extension" and restored_opts is None,
            "LATER_ORIGINAL_REQUIRED",
        )
        return _later(p, guard, models, provider, None)
    need(set(original_dev) == set(map(str, a.DEV)), "LATER_PERIODS")
    need(restored_opts is not None and "long_result" in p, "LATER_RESTORE_REQUIRED")
    original = read(p["long_result"])
    contract = original["trajectory"]
    expected = original["checkpoint_sha256"]
    held = ("raw_tape", *map(str, a.DEV))
    need(
        original["role"] == "extension"
        and original["cursor"] == 80
        and original["source_unchanged"] is original["dev_scored"] is True
        and original["dev_fit"] is original["test_data_used"] is False
        and original["final_sha256"] == expected
        and p["trajectory"] == contract
        and original["dev"] == original_dev
        and p["inputs"][CHECKPOINT] == original["outputs"][CHECKPOINT]["arrays"]
        and all(
            v == contract["files"][k] for k, v in p["inputs"].items() if k != CHECKPOINT
        ),
        "LATER_RESTORE_BINDING",
    )
    need(
        guard["enabled"]
        and not guard["active_inputs"]
        and not guard["denied_attempts"]
        and not any(
            p["inputs"][k]["path"] in guard["physical_payload_opens"] for k in held
        ),
        "EARLY_DEV_ACCESS",
    )

    def unchanged():
        need(
            set(models) == set(restored_opts) == set(ARMS)
            and all(not sub.training for m in models.values() for sub in m.modules())
            and all(v.grad is None for m in models.values() for v in m.parameters())
            and digest(snapshot(models, restored_opts, 80, contract)) == expected,
            "LATER_FROZEN_STATE",
        )

    from unittest.mock import patch
    from gx1.audit.native_m5_passage_adamw_v1 import forbid

    with torch.no_grad(), patch.object(torch.optim.AdamW, "step", forbid):
        unchanged()
        report = _later(p, guard, models, provider, original_dev)
        unchanged()
    return report


def _later(p, guard, models, provider, original_dev):
    tr = p["trajectory"]
    ref = read(tr["dev_result"])["years"]
    raw = read(tr["dev_plan"])
    if original_dev is not None:
        need(
            all(
                p["inputs"][k] == raw["inputs"][k]
                for k in ("raw_tape", *map(str, a.DEV))
            ),
            "LATER_SOURCE",
        )
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = a.base.raw_owner.load_tape(raw)
    guard["active_inputs"] = []
    reports = {}
    for y in a.DEV:
        pack = a.bind_pack(p, guard, y)
        del pack["target_bps"]
        base = ref[str(y)]
        z = a.first.competing_passage(tape, pack, a.base.year_bounds(y)[2], delay=1)
        z["issue_ns"] = pack["issue_ns"]
        need(a.ledger_report(z) == base["coverage"], "LATER_TARGETS")
        _check_first_support(z, pack["current_sign"] - 1, base["old_A"]["by_lead"])
        issue_months = _issue_months(pack["issue_ns"], y)
        clock = a.clock(pack["issue_ns"])
        losses, curves = frozen_scores(
            models,
            provider,
            pack,
            a.tensors(z),
            clock,
            details=True,
        )
        need(
            abs(losses["prior"] - base["initial"]["prefix_nll_per_issue"]) < 1e-9,
            "PRIOR_RECONCILIATION",
        )
        opened = a.risk._clock(clock).numpy()
        by_time = {}
        for i, j in enumerate(LEADS):
            by_time[str(j * 5)] = diagnostics(
                z,
                pack["current_sign"] - 1,
                {k: v[:, i] for k, (v, _) in curves.items()},
                j,
                peak_move(tape, z, j),
                base["old_A"]["by_lead"][j - 2],
                constant_gaps={k: g[:, i] for k, (_, g) in curves.items()},
                issued=opened[:, : j - 1].any(1),
                issue_months=issue_months,
            )
        reports[str(y)] = dict(
            rows=len(z["issue_ns"]),
            coverage=base["coverage"],
            prefix_nll=losses,
            by_minute=by_time,
        )
        if original_dev is not None:
            _check_original_year(reports[str(y)], original_dev[str(y)])
        print("FROZEN_DEV", y, len(z["issue_ns"]), flush=True)
        del pack, curves, z
    return reports


def extend(p, guard):
    tr = p["trajectory"]
    spec = schedule(p["basis"]["rows_per_partition"])
    need(tr["continuation"] == spec and p["inputs"] == tr["files"], "BOUND_EXTENSION")
    models, provider, pack, target, clock = build(p, guard)
    opts = {k: optimizer(m) for k, m in models.items()}
    prior = read(p["previous_result"])
    rec = prior["outputs"][CHECKPOINT]
    saved = a.load_named(p["inputs"][CHECKPOINT], guard, tuple(rec["array_headers"]))
    restore(models, opts, saved, 32, tr["parent"], prior["checkpoint_sha256"])
    del saved
    steps = []
    sample = []
    for y in a.TRAIN:
        if y != a.TRAIN[0]:
            pack, z, clock = partition(p, guard, y)
            target = a.tensors(z)
            del z
        need(
            np.array_equal(provider.issue_ns[pack["source_rows"]], pack["issue_ns"]),
            "YEAR_CLOCK",
        )
        indices = spec["extra_batches"][str(y)]
        for index in indices:
            step = train_step(
                models,
                opts,
                (provider, pack, target, clock),
                33 + len(steps),
                index=index,
            )
            steps.append(dict(step, year=y, batch_index=index))
        used = (list(range(32)) if y == 2021 else []) + indices
        idx = np.concatenate([np.arange(j * a.B, (j + 1) * a.B) for j in used])
        sample.append(
            (
                {k: pack[k][idx] for k in ("issue_ns", "source_rows", "values")},
                tuple(t[idx] for t in target),
                clock[idx],
            )
        )
        del pack, target, clock
        print("TRAIN_ADDED", y, len(steps), flush=True)
    need(len(steps) == 48 and steps[-1]["cursor"] == 80, "STOP_AT_80")
    models = {k: m.eval() for k, m in models.items()}
    saved = snapshot(models, opts, 80, tr)
    final = digest(saved)
    out = a.save(p, CHECKPOINT, saved)
    back = a.load_named(out["arrays"], guard, tuple(saved))
    need(digest(back) == final, "STEP80_READBACK")
    del saved, back
    held = {p["inputs"][key]["path"] for key in ("raw_tape", *map(str, a.DEV))}
    need(not held.intersection(guard["physical_payload_opens"]), "EARLY_DEV_ACCESS")
    selected = {k: np.concatenate([x[0][k] for x in sample]) for k in sample[0][0]}
    target = tuple(torch.cat(col) for col in zip(*(x[1] for x in sample), strict=True))
    clock = torch.cat([x[2] for x in sample])
    del sample
    need(
        len(clock) == 80 * a.B
        and all(np.all(np.diff(selected[k]) > 0) for k in ("issue_ns", "source_rows")),
        "VISIT_ORDER",
    )
    fit, _ = frozen_scores(models, provider, selected, target, clock, details=False)
    visits = hashlib.sha256(selected["source_rows"].tobytes()).hexdigest()
    del selected, clock, target
    dev = later(p, guard, models, provider)
    need(digest(snapshot(models, opts, 80, tr)) == final, "FROZEN_DEV_STATE")
    return dict(
        role=p["role"],
        steps=steps,
        trajectory=tr,
        outputs={CHECKPOINT: out},
        cursor=80,
        checkpoint_sha256=final,
        final_sha256=final,
        updates_per_arm=len(steps),
        optimizer_updates=2 * len(steps),
        rows=80 * a.B,
        rows_added=48 * a.B,
        visited_rows_sha256=visits,
        train_prefix_nll=fit,
        dev=dev,
        dev_scored=True,
        dev_fit=False,
        full_epoch=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
