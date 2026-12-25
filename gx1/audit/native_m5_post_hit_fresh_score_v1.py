"""Frozen paired fresh-hour forecasts on the three later TRAIN calendars."""

import sys

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_spread_score_v1 as old
from gx1.audit import native_m5_post_hit_fresh_plan_v1 as plans
from gx1.audit import native_m5_post_hit_fresh_metrics_v1 as metrics
from gx1.audit import native_m5_post_hit_rolling_readout_v1 as rolling

fit, train, hour = old.fit, plans.training, rolling.hour
pool, blocks, scored, pair = old.pool, old.blocks, old.scored, old.pair
h, diag, need, ref, read = old.h, old.diag, old.need, old.ref, old.read
a, w, cuda, boot = old.a, old.w, old.cuda, old.boot
NAME = "M5_FIRST_PASSAGE_POST_HIT_FRESH_SCORE_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
TERMINALS = {
    "fresh23r": "2bac866663d08d4e0e5d4320d7e1017aa6b978290ca05056834fceb98c812354",
    "fresh24r": "5735df7f9fc595ac909d0b95485aea7c973251597ec6cac491134cf8adc493df",
}
PARENT = dict(
    path=str(h.EVIDENCE / fit.run.ROLES["fresh24r"] / "TERMINAL.json"),
    sha256=TERMINALS["fresh24r"],
)
YEARS, CALLS = old.YEARS, old.CALLS
FILES = tuple(f"FRESH_SCORE_{y}.npz" for y in YEARS)
KEYS = (
    "rows",
    "issue",
    "shared",
    "shared_first",
    "shared_turn",
    "shared_short",
    "control_short",
    "short_side",
    "control_fresh",
    "shared_fresh",
)
ARMS = dict(history="shared", recent="detached")
verify_control = old.verify_control
TOUCH = ("h1_t75", "h1_t75_equal")


def protocol():
    return dict(
        scope="One frozen comparison on matched later TRAIN issues in 2022, 2023 and 2024. Only final checkpoints. Predict both arms before opening labels, outcome prices or paired scores. No optimization, DEV, TEST, selection or scaling.",
        hypothesis="Passing the conditional fresh first-side gradient to fused M5 improves probability, balance and both directions versus the detached head.",
        target=hour.task.specification(),
        panel_keys=ARMS,
        recipe=train.recipe(True),
        preserve=fit.ten.evaluation()["preserve"],
        checks="Match original final weights, AdamW and RNG for each detached control. Replay +5, +10, +60, first-hit and ordered outputs. Reproduce all three ROLLING_HOUR target hashes.",
        groups=blocks.protocol()["groups"],
        uncertainty=pool.protocol()["blocks"],
        multiplicity=pool.protocol()["multiplicity"],
        resolution=old.holm.DRAWS,
        seed=blocks.SEED,
        estimate="1664 CUDA batches. SPREAD_SCORE took 996.4 s and ROLLING_HOUR 363.5 s. Allow time for the paired metrics within the 2370 s guard.",
    )


def _campaign(job):
    if job is None:
        return sys.modules[__name__], fit.run.FRESH_FIT, "fresh"
    if tuple(job.TERMINALS) == fit.run.H1_T75_FIRST_FIT:
        return job, fit.run.H1_T75_FIRST_FIT, "h1_t75_first"
    if tuple(job.TERMINALS) == fit.run.H1_T75_EQUAL_FIT:
        return job, fit.run.H1_T75_EQUAL_FIT, "h1_t75_equal"
    if tuple(job.TERMINALS) == fit.run.H1_T75_FIT:
        return job, fit.run.H1_T75_FIT, "h1_t75"
    return job, fit.run.H1_FRESH_FIT, "h1"


def _gate(tag):
    return tag + ("_fit_gate" if tag in (*TOUCH, "h1_t75_first") else "_first_gate")


def matched(policy, goal, folds, live, inputs, evidence, *, job=None):
    owner, roles, tag = _campaign(job)
    base = read(folds["2022"]["plan"])
    inputs["archive"] = base["inputs"]["archive"]
    ev = goal["evidence"]
    for role in roles:
        keys = train.FIT_EPOCHS[role]
        record = ev["post_hit_" + role]
        plan, result, _ = plans.receipt(policy, goal, role, evidence)
        tr = plan["trajectory"]
        need(
            record["terminal"]["sha256"] == owner.TERMINALS[role]
            and plan["full_epoch"]
            and plan.get("equal_start", False) is (tag == "h1_t75_equal")
            and result["full_epoch"]
            and not result["selection"]
            and not result["scaling_authorized"]
            and tr["post_hit_recipe"] == train.recipe(True, touch=tag in TOUCH)
            and tr["evaluation"]
            == goal["direction_program"]["decade"][_gate(tag)]
            and tr["initial_result"] == ev["post_hit_" + tag + "_initial"]["result"]
            and result["cursor"] == plan["updates_per_arm"] == train.BUDGET[role]
            and result["optimizer_updates"] == 2 * result["cursor"]
            and set(result["folds"]) == set(keys)
            and plan["inputs"]["archive"] == inputs["archive"]
            and (
                role != roles[1]
                or plan["previous_terminal"] == ev["post_hit_" + roles[0]]["terminal"]
            ),
            "FRESH_SCORE_EPOCH",
        )
        diag.context.archive_verified(
            record["final_archive"], record["plan"], "FINAL", name=plan["name"]
        )
        evidence.extend((record["final_archive"], plan["starts"], tr["initial_result"]))
        for name in keys:
            key = name[:4]
            year = int(key)
            entry = folds[key]
            control = read(entry["plan"])
            arm = control["arms"]["recent"]
            report = result["folds"][name]
            axis = plan["chronology"][key]
            file = train.checkpoint(name, year - 1)
            state = result["outputs"][file]["arrays"]
            h.typed(state, h.EVIDENCE / plan["name"] / file)
            need(
                arm["key"] == name
                and tr["controls"][name] == arm["result"]
                and arm["steps"] == report["cursor"] == len(tr["visits"][name])
                and report["rows"] == axis["recent"]["rows"]
                and report["final_sha256"]
                == result["checkpoint_sha256"][name]
                == result["final_sha256"][name]
                == result["annual_sha256"][name][str(year - 1)]
                and plan["inputs"][name] == control["inputs"][name]
                and all(
                    entry["axis"][k] == axis["validation"][k] for k in entry["axis"]
                )
                and axis["recent"]["last_target_maturity_ns"]
                < pair.init.warm.cut_ns(year)
                <= entry["axis"]["first_issue_ns"]
                and entry["axis"]["last_target_maturity_ns"]
                < pair.init.warm.cut_ns(year + 1)
                and control["execution"] == base["execution"]
                and control["execution"]["guard_limits"] == cuda.GUARD_LIMITS
                and all(
                    plan[k] == control[k] == base[k]
                    for k in ("snapshot", "label_result")
                )
                and all(
                    t["cublas_workspace_config"] == ":4096:8"
                    and all(
                        t["metadata"]["runtime"][k] == live[k]
                        for k in ("gpu", "library_versions")
                    )
                    for t in (plan, control)
                ),
                "FRESH_SCORE_MATCH:" + key,
            )
            inputs.update(
                {key: control["inputs"][key], name: plan["inputs"][name], file: state}
            )
            entry.update(
                train=record["plan"],
                result_fit=record["result"],
                checkpoint=file,
                prior=plan["pages"][key]["prior" if tag in TOUCH else "prior_up"],
            )
            evidence.append(arm["result"])
    return base


def _scale_reference(scale, policy, goal, source, hashes, evidence):
    entry = goal["evidence"]["post_hit_fresh_scale"]
    lane = scored.check.closed(policy, scale.NAME, entry["terminal"])
    pl, out = read(lane["plan"]), read(lane["result"])
    fields = ("folds", "inputs", "source_spec", "source_metadata", "label_result")
    need(
        lane["result"]
        == entry["result"]
        == goal["direction_program"]["decade"]["fresh_scale_evidence"]
        and lane["plan"] == out["plan"] == entry["plan"]
        and lane["claim"] == out["claim"]
        and out["source_unchanged"]
        and scale.check_result(out, pl)
        and out["decision"]["geometry"] == "GEOMETRY_ONLY"
        and pl["frozen_targets"] == hashes
        and pl["axes"] == {k: v["axis"] for k, v in source["folds"].items()}
        and all(pl[k] == source[k] for k in fields),
        "H1_SCORE_SCALE",
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=scale.NAME
    )
    evidence.extend(lane[k] for k in ("terminal", "plan", "result", "final_archive"))
    return out["h1_target_sha256"], dict(m5_targets=hashes, scale_result=lane["result"])


def plan(*, job=None):
    owner, roles, tag = _campaign(job)
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, live, policy = (
        read(ref(owner.QUALIFICATION)),
        read(ref(owner.RUNTIME)),
        read(ref(h.POLICY)),
    )
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    program, ev = goal["direction_program"], goal["evidence"]
    host = read(q["host_observation"])
    cuda.core.future_cuda_require_runtime(live)
    boot.require_idle_queue(host["observation"], q["queued_maintenance"])
    parent = ev["post_hit_" + roles[-1]]
    need(
        q["name"] == owner.NAME
        and q["source_commit"] == live["source_commit"] == head
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["protocol"] == owner.protocol()
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and host["blocker_count"] == 0
        and not host["training_authority"]
        and all(
            host["boot"][k] == live[k]
            for k in ("physical_windows_boot_id", "wsl_boot_id")
        )
        and q["first_comparison"] == program["first_comparison"]
        and q["evaluation"] == program["decade"][_gate(tag)]
        and program["decade"]["one_epoch_gate"] == fit.ten.evaluation()
        and work["latest_terminal"] == owner.PARENT
        and parent["terminal"] == (owner.FIT if tag in TOUCH else owner.PARENT)
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"],
        "FRESH_SCORE_SCOPE",
    )
    folds, inputs, evidence = pool.folds(policy)
    for key, module in (("rolling_hour", hour), ("spread_score", old)):
        entry = ev["post_hit_" + key]
        lane = scored.check.closed(policy, module.NAME, entry["terminal"])
        need(
            lane["result"] == entry["result"] == program["decade"][key + "_evidence"]
            and lane["plan"] == entry["plan"],
            "FRESH_SCORE_REFERENCE",
        )
        evidence.extend((lane["terminal"], lane["plan"], lane["result"]))
    roll = ev["post_hit_rolling_hour"]
    source, truth = read(roll["plan"]), read(roll["result"])
    prev = read(ev["post_hit_spread_score"]["result"])
    need(
        source["protocol"] == hour.protocol()
        and source["folds"] == folds
        and all(source["inputs"][k] == v for k, v in inputs.items())
        and truth["decision"]
        == hour.verdict(truth["pages"])
        == dict(status="TARGET_ONLY")
        and truth["plan"] == roll["plan"]
        and truth["source_unchanged"]
        and source["source_spec"]["cutoff_ns"] == hour.moves.decade.END
        and len(source["source_spec"]["parts"]) == 16
        and prev["control_exact"]
        and prev["source_unchanged"],
        "FRESH_SCORE_TRUTH",
    )
    inputs.update(
        {f"year={y}": source["inputs"][f"year={y}"] for y in range(2009, 2025)}
    )
    hashes = {k: v["target_sha256"] for k, v in truth["pages"].items()}
    extra = {}
    if job is not None:
        hashes, extra = _scale_reference(
            job.scale, policy, goal, source, hashes, evidence
        )
    base = matched(policy, goal, folds, live, inputs, evidence, job=job)
    need(
        len(inputs) == len({v["path"] for v in inputs.values()}) == 29
        and source["label_result"] == base["label_result"],
        "FRESH_SCORE_FILES",
    )
    evidence.extend(
        (
            ref(owner.RUNTIME),
            q["host_observation"],
            base["snapshot"],
            base["label_result"],
            source["source_spec"]["manifest"],
        )
    )
    return dict(
        name=owner.NAME,
        source_commit=head,
        qualification=ref(owner.QUALIFICATION),
        protocol=owner.protocol(),
        parent_terminal=parent["terminal"],
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evaluation=q["evaluation"],
        evidence=list({v["path"]: v for v in evidence}.values()),
        folds=folds,
        inputs=inputs,
        source_spec=source["source_spec"],
        source_metadata=source["source_metadata"],
        frozen_targets=hashes,
        **extra,
        short_control=ev["post_hit_spread_score"]["result"],
        output_root=str(owner.ROOT),
        output_names=list(owner.FILES),
        years=list(YEARS),
        axes={k: v["axis"] for k, v in folds.items()},
        label_result=base["label_result"],
        snapshot=base["snapshot"],
        execution=base["execution"],
        runtime=ref(owner.RUNTIME),
        metadata=dict(runtime=live),
        cublas_workspace_config=":4096:8",
        expected_boot=host["boot"],
        maximum_invocations=1,
        maximum_native_forwards=owner.CALLS,
        optimizer_updates=0,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        selection=False,
    )


def restore(p, guard, provider, key):
    a.reset()
    entry = p["folds"][key]
    plan, result = read(entry["train"]), read(entry["result_fit"])
    tag, _, fits = train.group(plan["role"])
    equal = tag == "h1_t75_equal"
    need(
        plan["role"] in fits and plan.get("equal_start", False) is equal,
        "FRESH_SCORE_ROLE",
    )
    name = key + "_recent"
    start = read(plan["starts"])["starts"][name]
    model, before = pair.init.cold.restore(plan, name, start, guard, provider)
    page = plan["pages"][key]
    counts = train.initial.start_counts(page, equal=equal)
    models, opts = train.branch(model, torch.tensor(counts))
    tr, cursor = plan["trajectory"], result["folds"][name]["cursor"]
    need(
        w.digest(before) == tr["initial_sha256"][name]
        and w.digest(a.state_arrays(model)) == tr["fresh_sha256"][name],
        "FRESH_SCORE_INITIAL",
    )
    del before
    file = entry["checkpoint"]
    item = result["outputs"][file]
    digest = result["final_sha256"][name]
    control = read(tr["controls"][name])
    need(
        p["inputs"][file] == item["arrays"]
        and control["final_sha256"] == read(entry["plan"])["weights"]["recent"],
        "FRESH_SCORE_CONTROL",
    )
    arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    need(
        not torch.cuda.is_initialized()
        and w.digest(arrays) == digest
        and train.legacy_digest(arrays, control["trajectory"])
        == control["final_sha256"],
        "FRESH_SCORE_STATE",
    )
    rng = arrays.pop("rng_cuda")
    w.restore(models, opts, arrays, cursor, tr, w.digest(arrays))
    del arrays
    scored.check.intact((models, opts, rng), plan, cursor, digest)
    head = model.readout.close_base[scored.AT].double()
    return models, float(head[1] - head[2])


@torch.no_grad()
def fixed_touches(model, provider, rows, *, shared, pad_index=0):
    """Pad only the feature tensors for reproducible single-issue CUDA inference."""
    need(not model.training and 0 < len(rows) <= a.B == 256, "TOUCH_FIXED_SIZE")
    raw = provider.gather(rows, max_rows=a.B)
    device = next(model.parameters()).device
    missing = a.B - len(rows)
    features = {}
    for k, v in raw.items():
        x = torch.from_numpy(v).to(device)
        if missing:
            x = torch.cat((x, x[pad_index:pad_index + 1].expand(missing, *x.shape[1:])))
        features[k] = x
    _, hidden = model(**features)
    logits = model.readout.fresh(hidden[:, 0], shared=shared)
    need(
        logits.shape == ((a.B,) if isinstance(model.readout.fresh, train.fresh.FreshFirst) else (a.B, 2))
        and torch.isfinite(logits).all(),
        "TOUCH_FIXED_OUTPUT",
    )
    return logits[:len(rows)].double().cpu().numpy()


def forecast(model, provider, rows, clock, *, shared, fixed=False):
    """Capture the new logit from the very same forward as all original outputs."""
    chunks = []

    def capture(module, args, output):
        logits = module.readout.fresh(output[1][:, 0], shared=shared)
        chunks.append(logits.double().cpu().numpy())

    with model.register_forward_hook(capture):
        data, n = scored.forecast(model, provider, rows, clock, short=True)
    data["fresh"] = np.concatenate(chunks)
    need(
        len(chunks) == n
        and data["fresh"].shape == (
            (len(rows), 2) if isinstance(model.readout.fresh, train.fresh.FreshTouch) else rows.shape
        )
        and np.isfinite(data["fresh"]).all(),
        "FRESH_SCORE_LOGITS",
    )
    if fixed:
        tail = len(rows) % a.B
        need(tail, "FRESH_SCORE_FIXED_TAIL")
        data["fresh"][-tail:] = fixed_touches(model, provider, rows[-tail:], shared=shared)
        n += 1
        if data["fresh"].ndim == 1:
            # Preserve chronological outputs. Only the conditional logit uses padded inference.
            need(tail > 1, "FIRST75_PADDING_SUPPORT")
            other = fixed_touches(model, provider, rows[-tail:], shared=shared, pad_index=tail - 1)
            need(np.array_equal(other, data["fresh"][-tail:]), "FIRST75_PADDING_INVARIANCE")
            n += 1
    return data, n


def preserve(pages, months, holm):
    checks, missing = {}, []
    for key in ("pooled", "2024"):
        report = pages[key]["all"]["report"]
        subset = [
            v for m, v in months.items() if key == "pooled" or m.startswith(key + "-")
        ]
        verdict = scored.verdict(report, subset)
        if verdict["status"] == "UNRESOLVED":
            missing.append(key + "_original")
            continue
        checks.update(
            {
                key + "_" + k: verdict["checks"][k]
                for k in ("first", "up_down", "down_up", "pooled_bias", "monthly_bias")
            }
        )
        d = report["direction"]
        checks.update(
            {
                key + "_" + k: d["history"][k] <= d["recent"][k]
                for k in ("brier", "log_loss")
            }
        )
    checks["holm"] = not holm["worsening"]
    return dict(
        checks=checks, stops=[k for k, v in checks.items() if not v], missing=missing
    )


def decision(fresh, preservation, evaluator=metrics, starts=None):
    primary = evaluator.decision(fresh["pages"], fresh["months"], fresh["bounds"])
    need(fresh["decision"] == primary, "FRESH_SCORE_DECISION")
    stops = primary["stops"] + ["original_" + k for k in preservation["stops"]]
    missing = primary["missing"] + preservation["missing"]
    if "benchmarks" in fresh:
        for key in ("stops", "missing"):
            issues = fresh["benchmarks"]["decision"][key]
            (stops if key == "stops" else missing).extend("benchmark_" + k for k in issues)
    if starts is not None:
        verdict = evaluator.start_verdict(starts["pages"])
        need(starts == dict(pages=starts["pages"], **verdict), "FRESH_SCORE_STARTS")
        stops.extend("start_" + k for k in verdict["stops"])
        missing.extend("start_" + k for k in verdict["missing"])
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "TRAIN_ONLY",
        stops=stops,
        missing=missing,
    )


def check_result(out, p, *, job=None):
    owner, _, tag = _campaign(job)
    evaluator = job.metrics if tag in TOUCH else metrics
    pages, fresh = out["pages"], out["fresh"]
    if job is not None:
        need(
            out["m5_target_sha256"] == p["m5_targets"]
            and isinstance(out["rolling_pairs"], dict),
            "H1_SCORE_RESULT",
        )
    need(
        p["protocol"] == owner.protocol()
        and p["years"] == list(YEARS)
        and p["maximum_native_forwards"] == out["native_forwards"] == owner.CALLS
        and out["panel_keys"] == ARMS
        and out["control_exact"]
        and out["model_weights_unchanged"]
        and out["target_sha256"] == p["frozen_targets"]
        and set(out["outputs"]) == set(owner.FILES)
        and len(out["months"]) == 36
        and set(pages) == set(fresh["pages"]) == set(pool.WINDOWS)
        and all(
            set(page) == set(fresh["pages"][k]) and len(page) == 50
            for k, page in pages.items()
        )
        and out["holm"]["family"] == 1000
        and out["preservation"] == preserve(pages, out["months"], out["holm"])
        and out["decision"] == decision(
            fresh, out["preservation"], evaluator, out["starts"] if tag == "h1_t75_equal" else None
        )
        and 0 < out["cuda_peak_reserved_bytes"] <= cuda.core.LARGER_VRAM_MAX
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "gradient_calls",
                "training_authorized",
                "dev_scored",
                "test_data_used",
                "selection",
                "scaling_authorized",
                "independent_confirmation",
                "economic_edge_proven",
            )
        ),
        "FRESH_SCORE_RESULT",
    )
    reference = read(p["short_control"])["outputs"]
    for key, file, prior in zip(pool.WINDOWS[:-1], owner.FILES, old.FILES, strict=True):
        control = read(p["folds"][key]["result"])
        headers = out["outputs"][file]["array_headers"]
        need(
            set(headers) == set(KEYS)
            and all(
                headers[k] == reference[prior]["array_headers"][k]
                for k in ("rows", "issue", "control_short", "short_side")
            )
            and len(out["tails"][key]) == 5
            and all(
                pages[key][name]["report"]["direction"]["recent"]
                == v["report"]["direction"]["recent"]
                for name, v in control["analysis"]["groups"].items()
            )
            and all(
                out["months"][m]["direction"]["recent"] == v["direction"]["recent"]
                for m, v in control["table"]["months"].items()
            )
            and fresh["pages"][key]["all"]["rows"] == p["axes"][key]["rows"],
            "FRESH_SCORE_REPLAY:" + key,
        )
    for arm in ARMS:
        overall = pages["pooled"]["all"]["report"]["direction"][arm]
        need(
            overall["n"] == 203026
            and all(
                overall[k]
                == sum(m["direction"][arm][k] for m in out["months"].values())
                for k in ("n", "up", "up_calls", "correct", "ties")
            ),
            "FRESH_SCORE_ORIGINAL_COUNTS",
        )
    need(
        all(
            fresh["pages"]["pooled"]["all"][k]
            == sum(v[k] for v in fresh["months"].values())
            for k in ("rows", "n", "up", "down", "incomplete")
        ),
        "FRESH_SCORE_COUNTS",
    )
    return True


def predict(p, guard, provider):
    axes, tails, pairs, forecasts = {}, {}, {}, {}
    allowed = {"archive"}
    for key, entry in p["folds"].items():
        rows, issue = scored.check.axis_rows(entry["axis"], int(key), provider, False)
        tails[key] = scored.check.check_tails(provider, rows, issue)
        axes[key] = rows, issue, a.clock(issue)
        pairs[key] = restore(p, guard, provider, key)
        allowed.update((key + "_recent", entry["checkpoint"]))
    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=pair.init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    calls = 0
    for key, (rows, _, clock) in axes.items():
        models, prior = pairs.pop(key)
        values = []
        for arm in train.KEYS:
            model = models.pop(arm).eval()
            before = a.state_arrays(model)
            result, n = forecast(
                model.to(device), provider, rows, clock, shared=arm == "sequence",
                fixed=p["protocol"].get("equal_start", False) or p["protocol"].get("fixed_first", False),
            )
            a.bookend(model, before)
            values.append(result)
            del model, before
            calls += n
            print("FRESH_SCORE", key, arm, n, flush=True)
        forecasts[key] = (*values, prior)
    need(
        calls == p["maximum_native_forwards"]
        and not pairs
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state())
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {p["inputs"][k]["path"] for k in allowed},
        "FRESH_SCORE_BEFORE_OUTCOMES",
    )
    return axes, tails, forecasts, calls


@torch.no_grad()
def measure(p, guard, *, job=None):
    owner, _, tag = _campaign(job)
    evaluator = job.metrics if tag in TOUCH else metrics
    need(
        p["protocol"] == owner.protocol()
        and p["output_names"] == list(owner.FILES)
        and p["expected_boot"] == h.current_live_boot(),
        "FRESH_SCORE_BOOT",
    )
    a.reset()
    provider = scored.check.load_provider(p, "archive", guard)
    axes, tails, forecasts, calls = predict(p, guard, provider)
    # No outcome or earlier paired forecast has been opened at this point.
    t, prices, m5 = hour.moves.size_source(p, guard)
    atr = m5
    if job is not None:
        scale = job.scale.checked_h1(t, prices)
        atr, m5_hashes = scale[0], {}
    if tag in (*TOUCH, "h1_t75_first"):
        reduced = {}
    labels = read(p["label_result"])["years"]
    arrays, masks, outputs, logits, targets, moves, priors, hashes = (
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
    )
    previous = {}
    for key, file in zip(pool.WINDOWS[:-1], owner.FILES, strict=True):
        entry = p["folds"][key]
        control, shared, prior = forecasts.pop(key)
        frozen = a.load_named(p["inputs"][entry["file"]], guard, pair.KEYS)
        verify_control(frozen, control, prior)
        rows, issue, clock = axes[key]
        if tag in ("h1_t75_equal", "h1_t75_first"):
            previous[key] = job.reference_logits(p, guard, key, rows, issue)
        cut = read(entry["plan"])
        masks[key] = dict(blocks.masks(frozen, cut["cuts"], cut["limits"]))
        ids, y, actual = pair.init.partition(p, guard, int(key), labels[key], provider)
        state, event, side = pair.outcomes(y, clock)
        need(
            np.array_equal(rows, ids)
            and torch.equal(clock, actual)
            and np.array_equal(t[rows], issue)
            and all(
                np.array_equal(frozen[k], v)
                for k, v in dict(
                    rows=rows,
                    issue=issue,
                    state=state,
                    event=event,
                    side=side,
                    issued=(clock[:, 0] & clock[:, scored.AT]).numpy(),
                ).items()
            )
            and scored.tables(frozen, int(key)) == read(entry["result"])["table"],
            "FRESH_SCORE_LABELS:" + key,
        )
        _, stop, _ = a.base.year_bounds(int(key))
        if job is not None:
            job.scale.verify_context(t, prices, rows, m5, scale, frozen["context"])
            m5_hashes[key] = w.digest(
                hour.task.targets(t, prices, rows, m5[rows], cutoff=int(stop))
            )
            need(m5_hashes[key] == p["m5_targets"][key], "H1_SCORE_M5:" + key)
        targets[key] = hour.task.targets(t, prices, rows, atr[rows], cutoff=int(stop))
        hashes[key] = w.digest(targets[key])
        need(hashes[key] == p["frozen_targets"][key], "FRESH_SCORE_TARGET:" + key)
        if tag in (*TOUCH, "h1_t75_first"):
            targets[key], reduced[key] = job.paths.retarget(
                t, prices, rows, atr, int(stop), targets[key]
            )
        moves[key] = rolling.previous_move(issue, rows, prices, atr)
        priors[key] = entry["prior"]
        data = dict(
            rows=rows,
            issue=issue,
            shared=shared["history"],
            shared_first=shared["history_first"],
            shared_turn=shared["history_turn"],
            shared_short=shared["short"],
            control_short=control["short"],
            short_side=np.ascontiguousarray(y[-1][:, :2].numpy()),
            control_fresh=control["fresh"],
            shared_fresh=shared["fresh"],
        )
        item = outputs[file] = a.save(p, file, data)
        back = a.load_named(item["arrays"], guard, KEYS)
        need(w.digest(back) == w.digest(data), "FRESH_SCORE_READBACK")
        logits[key] = np.stack((back["control_fresh"], back["shared_fresh"]), axis=1)
        # The original comparison takes the candidate in its history slot.
        arrays[key] = dict(
            frozen,
            history=back["shared"],
            history_first=back["shared_first"],
            history_turn=back["shared_turn"],
            history_prior=frozen["recent_prior"],
            spread_short=back["shared_short"],
            control_short=back["control_short"],
            short_side=back["short_side"],
        )
        del y, actual
    need(
        not guard["denied_attempts"]
        and all(
            guard["physical_payload_opens"][v["path"]] == (3 if k == "archive" else 2)
            for k, v in p["inputs"].items()
        ),
        "FRESH_SCORE_READ_ONCE",
    )
    original = old.compare(arrays, masks)
    preservation = preserve(original["pages"], original["months"], original["holm"])
    starts = None
    if tag == "h1_t75_first":
        fresh = metrics.evaluate(arrays, masks, logits, targets, moves, priors, strict=True)
        fresh["benchmarks"] = job.compare(p, arrays, masks, logits, targets, previous, t, prices)
    else:
        fresh = evaluator.evaluate(arrays, masks, logits, targets, moves, priors)
        if previous:
            starts = evaluator.compare_starts(arrays, logits, targets, previous)
    out = dict(
        original,
        fresh=fresh,
        preservation=preservation,
        decision=decision(fresh, preservation, evaluator, starts),
        panel_keys=ARMS,
        outputs=outputs,
        tails=tails,
        native_forwards=calls,
        target_sha256=hashes,
        control_exact=True,
        model_weights_unchanged=True,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        optimizer_updates=0,
        gradient_calls=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        selection=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )
    if job is not None:
        out["m5_target_sha256"] = m5_hashes
        out["rolling_pairs"] = job.rolling_pairs(arrays, logits, targets)
    if tag in (*TOUCH, "h1_t75_first"):
        out["reduced"] = reduced
    if starts is not None:
        out["starts"] = starts
    owner.check_result(out, p)
    return out
