"""One TRAIN-only continuation. Hold batch order and compact AdamW fixed."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from gx1.audit import native_m5_passage_early_v1 as ea

w, a, h, need, read, ref, run = ea.w, ea.a, ea.h, ea.need, ea.read, ea.ref, ea.g.runner
CK = w.CHECKPOINT
START = dict(
    path=str(h.EVIDENCE / run.ROLES["scientific"] / "TERMINAL.json"),
    sha256="341f515b5e4ed2886cc21786c637d0a1bb54342d4a31f26d513abb1f12a8666b",
)


def sources():
    return sorted(
        [
            *ea.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_momentum_v1.py"),
        ],
        key=lambda x: x["path"],
    )


def closed(policy, name, terminal):
    key = name.lower()
    lane = policy[key]
    t = read(terminal, h.EVIDENCE / name / "TERMINAL.json")
    need(
        lane == policy["current_work"]["direction_low_adverse_work"][key]
        and lane["terminal"] == terminal
        and lane["result"] == t["result"]
        and lane["plan"] == t["plan"]
        and t["status"] == "COMPLETE"
        and t["exit_code"] == lane["remaining_invocations"] == 0
        and lane["execution_authorized"]
        is lane["relaunch_allowed"]
        is t["test_data_used"]
        is False,
        "MATCHED_PREDECESSOR",
    )
    return read(t["result"], h.EVIDENCE / name / "RESULT.json")


def require_replay(steps, final, warm):
    need(
        steps == warm["steps"][2:]
        and len(steps) == 2
        and final == warm["final_sha256"],
        "MATCHED_REPLAY",
    )


def inputs(role, policy, parent, full, lane):
    start = closed(policy, run.ROLES["scientific"], START)
    control = closed(policy, run.ROLES["extension"], ea.d.PARENT)
    frozen = closed(policy, ea.NAME, run.boot.EARLY_TERMINAL)
    plan = read(frozen["plan"], ea.PLAN)
    order = w.schedule(parent["basis"]["rows_per_partition"])
    need(
        start["trajectory"] == parent == control["trajectory"]["parent"]
        and control["trajectory"]["continuation"] == order
        and start["cursor"] == 32
        and control["cursor"] == 80
        and len(control["steps"]) == 48
        and start["checkpoint_sha256"] == start["final_sha256"]
        and control["checkpoint_sha256"]
        == control["final_sha256"]
        == frozen["checkpoint_sha256"]
        and frozen["panel_rows"] == 8192
        and frozen["panel_rows_sha256"] == plan["panel_rows_sha256"]
        and plan["long_result"] == read(ea.d.PARENT)["result"]
        and plan["origins"] == parent["origins"]
        and plan["years"] == list(a.TRAIN)
        and all(
            plan[k] == full[k]
            for k in (
                "factory",
                "snapshot",
                "sequence_result",
                "scale_result",
                "data_result",
                "basis",
            )
        ),
        "MATCHED_PARENT",
    )
    files = dict(parent["inputs"])
    files.update({k: full["inputs"][k] for k in (*map(str, a.TRAIN), *a.TARGETS)})
    need(
        {**files, CK: control["outputs"][CK]["arrays"]} == plan["inputs"],
        "MATCHED_TRAIN_ONLY",
    )
    tr = dict(
        start_result=read(START)["result"],
        control_result=plan["long_result"],
        early_result=read(run.boot.EARLY_TERMINAL)["result"],
        early_plan=frozen["plan"],
        origins=parent["origins"],
        blocks=plan["blocks"],
        panel_rows_sha256=plan["panel_rows_sha256"],
        extra_batches=order["extra_batches"],
        recipe=w.recipe(),
        change="Zero incoming sequence readout.weight exp_avg[:4,:] immediately before each AdamW step 33..80. Preserve step, second moment and clipping.",
        gate="Require better pooled and 2023 separation and AUC at +60, no increase in side NLL, prefix NLL, absolute UP calibration error, +10/+60 hit Brier or +60 conditional direction Brier. TRAIN screening only.",
    )
    if role != "mwarm":
        prior = read(lane["result"])
        need(
            prior["trajectory"] == tr
            and prior["role"] == ("mwarm" if role == "mcold" else "mcold")
            and prior["cursor"] == 36
            and not prior["dev_scored"]
            and not prior["test_data_used"],
            "MATCHED_MECHANICS",
        )
        if role == "mfit":
            need(prior["exact_replay"] is True, "MATCHED_COLD")
            require_replay(
                prior["steps"],
                prior["final_sha256"],
                read(read(prior["plan"])["previous_result"]),
            )
    selected = files if role == "mfit" else dict(parent["inputs"])
    source = prior if role == "mcold" else start
    selected[CK] = source["outputs"][CK]["arrays"]
    h.typed(
        selected[CK],
        h.EVIDENCE / run.ROLES["mwarm" if role == "mcold" else "scientific"] / CK,
    )
    if role == "mfit":
        selected["control80"] = plan["inputs"][CK]
    return tr, selected


def install_mask(model, opt, start):
    weight = model.readout.weight
    calls = []

    @torch.no_grad()
    def mask(owner, args, kwargs):
        state = owner.state[weight]
        step = int(state["step"].item())
        first = state["exp_avg"]
        need(
            owner is opt
            and first.shape == weight.shape == (8, 128)
            and step == start + len(calls)
            and 32 <= step < 80
            and weight.grad is not None
            and state["exp_avg_sq"].shape == first.shape
            and bool(torch.isfinite(first).all())
            and bool(first[:4].count_nonzero()),
            "MOMENTUM_SLOT",
        )
        first[:4].zero_()
        calls.append(step + 1)

    return opt.register_step_pre_hook(mask), calls


def parity(step, control):
    need(
        all(step[k] == control[k] for k in ("cursor", "year", "batch_index", "support"))
        and all(step[k]["compact"] == control[k]["compact"] for k in ("losses", "arms"))
        and (
            step["cursor"] != 33
            or (
                step["losses"] == control["losses"]
                and step["arms"]["sequence"]["norm_before_clip"]
                == control["arms"]["sequence"]["norm_before_clip"]
            )
        ),
        "MATCHED_TRAJECTORY",
    )


def probe(model, provider, data):
    pack, target, clock = data
    last = torch.tensor(pack["current_sign"], dtype=torch.long) - 1
    # Keep the original gradient-enabled forward path and detach before scoring.
    chunks = [
        model(**features)[0].detach().cpu()
        for i in range(32)
        for _, features, _, _ in w.batches(provider, *data, i, "cuda:0")
    ]
    z = torch.cat(chunks)
    years = (
        pack["issue_ns"].astype("datetime64[ns]").astype("datetime64[Y]").astype(int)
        + 1970
    )
    need(
        np.array_equal(years, np.repeat(a.TRAIN, 2048)) and not model.training,
        "MATCHED_YEAR",
    )
    groups = {}
    for key in ("all", *map(str, a.TRAIN)):
        ii = (
            slice(None)
            if key == "all"
            else slice(
                a.TRAIN.index(int(key)) * 2048, (a.TRAIN.index(int(key)) + 1) * 2048
            )
        )
        selected = tuple(t[ii] for t in target)
        scores = ea.d.summarize(model, z[ii], selected, clock[ii], last[ii])
        sums = np.zeros(len(ea.AXES))
        n = np.zeros(len(ea.AXES), dtype=np.int64)
        hits = np.zeros(2, dtype=np.int64)
        for sl in a.batches(len(z[ii])):
            vals, counts, events = ea.axes(
                z[ii][sl], tuple(t[sl] for t in selected), clock[ii][sl], last[ii][sl]
            )
            sums += np.array([float(x) * a.B for x in vals])
            n += counts
            hits += events
        base = ea.baseline(sums, n, hits)
        risk = scores["by_minute"]["60"]
        need(
            abs(risk["common"]["mean_p_up"] - base["p_up60"]) < 1e-11
            and abs(scores["nll"]["model"]["side_per_directional_hit"] - base["side"])
            < 1e-11
            and abs(scores["nll"]["model"]["prefix_nll_per_issue"] - base["prefix"])
            < 1e-11,
            "MATCHED_METRICS",
        )
        groups[key] = dict(baseline=base, scores=scores)
    return dict(
        logits_sha256=hashlib.sha256(z.numpy().tobytes()).hexdigest(), groups=groups
    )


def screen(candidate, control):
    rows = {}
    for scope in ("all", "2023"):

        def measures(out):
            group = out["groups"][scope]
            base = group["baseline"]
            side = group["scores"]["by_minute"]["60"]["common"]
            return dict(
                separation=base["separation60"],
                auc=side["auc"],
                side=base["side"],
                prefix=base["prefix"],
                abs_up_error=abs(base["p_up60"] - base["observed_up60"]),
                hit10=base["brier10"],
                hit60=base["brier60"],
                direction_brier=side["brier"],
            )

        left, right = measures(candidate), measures(control)
        rows[scope] = {
            k: (
                left[k] > right[k]
                if k in ("separation", "auc")
                else left[k] <= right[k]
            )
            for k in left
        }
    return dict(criteria=rows, passed=all(all(v.values()) for v in rows.values()))


def restore(p, guard, models, source, key, cursor):
    item = source["outputs"][CK]
    need(p["inputs"][key] == item["arrays"], "MATCHED_FILE")
    arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    opts = {k: w.optimizer(m) for k, m in models.items()}
    w.restore(
        models, opts, arrays, cursor, source["trajectory"], source["checkpoint_sha256"]
    )
    return opts


def compact_digest(state):
    return w.digest(
        {k: v for k, v in state.items() if k.startswith(("compact_", "rng_"))}
    )


def fitted_score(models, provider, sample, control):
    pack = {k: np.concatenate([d[0][k] for d in sample]) for k in sample[0][0]}
    target = tuple(torch.cat(c) for c in zip(*(d[1] for d in sample), strict=True))
    clock = torch.cat([d[2] for d in sample])
    digest = hashlib.sha256(pack["source_rows"].tobytes()).hexdigest()
    need(
        digest == control["visited_rows_sha256"] and len(clock) == 20480, "MATCHED_ROWS"
    )
    fit, _ = w.frozen_scores(models, provider, pack, target, clock, details=False)
    need(
        all(fit[k] == control["train_prefix_nll"][k] for k in ("prior", "compact")),
        "MATCHED_FIT",
    )
    return dict(visited_rows_sha256=digest, train_prefix_nll=fit)


def measure(p, guard):
    tr, role = p["trajectory"], p["role"]
    control = read(tr["control_result"])
    models, provider, pack, target, clock = w.build(p, guard)
    result = {}
    if role == "mfit":
        panel = ea.g.panel(p, guard, (pack, target, clock))
        rows = panel[0]["source_rows"]
        digest = hashlib.sha256(rows.tobytes()).hexdigest()
        need(
            digest == p["panel_rows_sha256"]
            and np.array_equal(provider.issue_ns[rows], panel[0]["issue_ns"]),
            "MATCHED_PROBE",
        )
        opts = restore(p, guard, models, control, "control80", 80)
        for model in models.values():
            model.eval()
        original = probe(models["sequence"], provider, panel)
        prior = read(tr["early_result"])
        need(
            original["logits_sha256"] == prior["logits_sha256"]
            and original["groups"]["all"]["scores"] == prior["scores"],
            "MATCHED_ORIGINAL",
        )
        state = w.snapshot(models, opts, 80, control["trajectory"])
        need(w.digest(state) == control["final_sha256"], "FROZEN_CONTROL")
        reference = compact_digest(state)
        del state, opts
        result.update(control=original, panel_rows_sha256=digest, panel_rows=len(rows))
    source = read(p["previous_result"] if role == "mcold" else tr["start_result"])
    start = 34 if role == "mcold" else 32
    opts = restore(p, guard, models, source, CK, start)
    hook, calls = install_mask(models["sequence"], opts["sequence"], start)
    steps, outputs, sample = [], {}, []
    final = start + p["updates_per_arm"]
    checkpoint = None
    for y in a.TRAIN:
        if y != a.TRAIN[0]:
            pack, z, clock = w.partition(p, guard, y)
            target = a.tensors(z)
            del z
        need(
            np.array_equal(provider.issue_ns[pack["source_rows"]], pack["issue_ns"]),
            "MATCHED_CLOCK",
        )
        indices = tr["extra_batches"][str(y)]
        for i, index in enumerate(indices):
            cursor = 33 + a.TRAIN.index(y) * 12 + i
            if not start < cursor <= final:
                continue
            step = w.train_step(
                models, opts, (provider, pack, target, clock), cursor, index=index
            )
            step.update(year=y, batch_index=index)
            parity(step, control["steps"][cursor - 33])
            steps.append(step)
            if (role == "mwarm" and cursor == 34) or (role == "mfit" and cursor == 80):
                saved = w.snapshot(models, opts, cursor, tr)
                checkpoint = w.digest(saved)
                outputs[CK] = a.save(p, CK, saved)
                back = a.load_named(outputs[CK]["arrays"], guard, tuple(saved))
                need(w.digest(back) == checkpoint, "MATCHED_READBACK")
                del saved, back
            if cursor == 36 and role == "mfit":
                warm = read(read(read(p["previous_result"])["plan"])["previous_result"])
                need(
                    steps == warm["steps"]
                    and w.digest(w.snapshot(models, opts, 36, tr))
                    == warm["final_sha256"],
                    "MATCHED_PREFIX",
                )
        print("MATCHED", role, y, len(steps), flush=True)
        if role != "mfit":
            break
        used = ([*range(32)] if y == 2021 else []) + indices
        need(used == tr["blocks"][str(y)]["visited"], "MATCHED_VISITS")
        ids = np.concatenate([np.arange(j * a.B, (j + 1) * a.B) for j in used])
        need(
            not np.intersect1d(pack["source_rows"][ids], rows).size, "MATCHED_DISJOINT"
        )
        sample.append(
            (
                {k: pack[k][ids] for k in ("issue_ns", "source_rows", "values")},
                tuple(t[ids] for t in target),
                clock[ids],
            )
        )
        del pack, target, clock
    hook.remove()
    need(
        calls == list(range(start + 1, final + 1))
        and len(steps) == p["updates_per_arm"],
        "MATCHED_CALLS",
    )
    state = w.snapshot(models, opts, final, tr)
    end = w.digest(state)
    if role == "mcold":
        require_replay(steps, end, source)
    if role == "mfit":
        need(
            end == checkpoint and compact_digest(state) == reference,
            "MATCHED_COMPACT_RNG",
        )
        del state
        for model in models.values():
            model.eval()
        result.update(fitted_score(models, provider, sample, control))
        candidate = probe(models["sequence"], provider, panel)
        need(
            candidate["logits_sha256"] != original["logits_sha256"]
            and w.digest(w.snapshot(models, opts, 80, tr)) == end,
            "MATCHED_BOOKEND",
        )
        result.update(
            candidate=candidate,
            compact_rng_sha256=reference,
            screen=screen(candidate, original),
        )
    return dict(
        result,
        role=role,
        trajectory=tr,
        outputs=outputs,
        steps=steps,
        cursor=final,
        checkpoint_sha256=checkpoint,
        final_sha256=end,
        updates_per_arm=len(steps),
        optimizer_updates=2 * len(steps),
        rows_added=len(steps) * a.B,
        mask_at=calls,
        exact_replay=role != "mwarm",
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        full_epoch=False,
        economic_edge_proven=False,
    )
