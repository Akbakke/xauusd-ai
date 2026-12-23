"""Frozen TRAIN comparison of one stratified epoch with its chronological twin."""

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_prefix_training_v1 as fit
from gx1.audit import native_m5_post_hit_paired_holm_v1 as holm
from gx1.audit import native_m5_post_hit_prior_clock_v1 as paired

pool, blocks, scored = holm.pool, holm.blocks, holm.scored
h, diag, need, ref, read = pool.h, pool.diag, pool.need, pool.ref, pool.read
pair, a, w, cuda, boot = pool.first, pool.a, blocks.w, scored.cuda, pool.boot
NAME = "M5_FIRST_PASSAGE_POST_HIT_SPREAD_SCORE_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
PARENT = dict(
    path=str(h.EVIDENCE / fit.run.ROLES["s24r"] / "TERMINAL.json"),
    sha256="bf76fdf940758d3ecd57d230785cafc8d6477a32b457dc75cc2c97ceda4fa566",
)
YEARS = tuple(job.YEAR for job in pool.FOLDS)
FILES = tuple(f"SPREAD_{y}.npz" for y in YEARS)
KEYS = (
    "rows",
    "issue",
    "spread",
    "spread_first",
    "spread_turn",
    "spread_short",
    "control_short",
    "short_side",
)
CALLS = 2 * sum((pair.year_contract(y)[0] + a.B - 1) // a.B for y in YEARS)
ARMS = dict(history="spread", recent="chronological")


def protocol():
    return dict(
        scope="Score the six frozen one-epoch endpoints only. Restore before CUDA and predict before opening any labels or paired forecasts. Require exact replay of chronological +60 gaps, first and ordered probabilities. No selection, refit, DEV or TEST.",
        locks={str(y): fit.evaluation(cut=y, spread=True) for y in YEARS},
        panel_keys=ARMS,
        groups=blocks.protocol()["groups"],
        support=blocks.protocol()["support"],
        short="Use each lead's known unequal labels at +5 and +10, strict signs and no threshold search.",
        uncertainty=pool.protocol()["blocks"],
        multiplicity=pool.protocol()["multiplicity"],
        resolution=holm.DRAWS,
        seed=blocks.SEED,
        decision="Apply the locked conjunction pooled and in 2024. Holm 5% loss increases block escalation. Unsupported groups remain inconclusive. No launch authority.",
        estimate="1664 native batches as in FOLD_PARTS (958 s), plus weekly checks and Holm (about 70 s).",
    )


def matched(policy, key, entry, live, inputs, evidence):
    year = int(key)
    role = "s" + key[-2:] + "r"
    ev = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"][
        "evidence"
    ]
    name = fit.run.ROLES[role]
    record = ev["post_hit_" + role]
    lane = scored.check.closed(
        policy, name, PARENT if year == YEARS[-1] else record["terminal"]
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=name
    )
    old = read(entry["plan"])
    arm = old["arms"]["recent"]
    original = read(arm["plan"])
    train, out = read(lane["plan"]), read(lane["result"])
    origin = pair.pcfit.source(year)[0]
    state = out["outputs"][origin.CHECKPOINT]["arrays"]
    start = key + "_recent"
    axis = train["chronology"][key]["recent"]
    need(
        all(
            record[k] == lane[k]
            for k in ("terminal", "plan", "result", "final_archive")
        )
        and arm["key"] == start
        and arm["plan"] == ev["post_hit_f" + key[-2:] + "r"]["plan"]
        and train["name"] == name
        and train["role"] == out["role"] == role
        and out["source_unchanged"]
        and out["full_epoch"]
        and out["plan"] == lane["plan"]
        and train["trajectory"] == out["trajectory"]
        and train["trajectory"]["evaluation"] == fit.evaluation(cut=year, spread=True)
        and train["trajectory"]["post_hit_recipe"]
        == fit.recipe(True, cut=year, spread=True)
        and original["trajectory"]["post_hit_recipe"] == fit.recipe(True, cut=year)
        and train["trajectory"]["visits"] == original["trajectory"]["visits"]
        and all(
            train[k] == original[k]
            for k in (
                "snapshot",
                "factory",
                "starts",
                "initial_sha256",
                "schedule",
                "inputs",
                "axes",
                "years",
                "label_result",
                "updates_per_arm",
            )
        )
        and train["years"] == list(range(2021, year))
        and axis == original["chronology"][key]["recent"]
        and axis["rows"] == out["rows"]
        and axis["last_target_maturity_ns"]
        < pair.init.warm.cut_ns(year)
        <= entry["axis"]["first_issue_ns"]
        and entry["axis"]["last_target_maturity_ns"] < pair.init.warm.cut_ns(year + 1)
        and arm["steps"]
        == out["cursor"]
        == out["optimizer_updates"]
        == fit.BUDGET[role]
        and out["checkpoint_sha256"] == out["final_sha256"] != old["weights"]["recent"]
        and train["inputs"][start] == old["inputs"][start]
        and train["inputs"]["archive"] == old["inputs"]["archive"] == inputs["archive"]
        and train["label_result"] == old["label_result"]
        and train["snapshot"] == old["snapshot"]
        and old["execution"]["guard_limits"] == cuda.GUARD_LIMITS
        and all(
            t["cublas_workspace_config"] == ":4096:8"
            and all(
                t["metadata"]["runtime"][k] == live[k]
                for k in ("gpu", "library_versions")
            )
            for t in (train, old)
        )
        and not any(
            out[k]
            for k in ("selection", "test_data_used", "dev_scored", "scaling_authorized")
        ),
        "SPREAD_MATCH:" + key,
    )
    inputs.update(
        {
            key: old["inputs"][key],
            start: old["inputs"][start],
            key + "_recent_final": old["inputs"]["recent"],
            key + "_spread_final": state,
        }
    )
    evidence.extend(
        [
            arm["plan"],
            arm["result"],
            train["starts"],
            *(lane[k] for k in ("terminal", "plan", "result", "final_archive")),
        ]
    )
    entry["spread"] = dict(
        years=[year],
        arms=dict(recent=dict(arm, plan=lane["plan"], result=lane["result"])),
        weights=dict(recent=out["final_sha256"]),
        inputs=dict(recent=state),
    )
    return lane


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, live, policy = read(ref(QUALIFICATION)), read(ref(RUNTIME)), read(ref(h.POLICY))
    program = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"][
        "direction_program"
    ]
    cuda.core.future_cuda_require_runtime(live)
    host = read(q["host_observation"])
    boot.require_idle_queue(host["observation"], q["queued_maintenance"])
    need(
        q["name"] == NAME
        and q["source_commit"] == live["source_commit"] == head
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["protocol"] == protocol()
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
        and program["decade"]["one_epoch_gate"] == fit.ten.evaluation()
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"],
        "SPREAD_SCORE_SCOPE",
    )
    folds, inputs, evidence = pool.folds(policy)
    base = read(folds["2022"]["plan"])
    inputs["archive"] = base["inputs"]["archive"]
    evidence.extend(
        [ref(RUNTIME), q["host_observation"], base["snapshot"], base["label_result"]]
    )
    for key, entry in folds.items():
        old = read(entry["plan"])
        need(
            all(old[k] == base[k] for k in ("snapshot", "execution", "label_result")),
            "SPREAD_SNAPSHOT",
        )
        parent = matched(policy, key, entry, live, inputs, evidence)
    need(
        len(inputs) == len({x["path"] for x in inputs.values()}) == 16
        and parent["terminal"] == PARENT,
        "SPREAD_INPUTS",
    )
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
        folds=folds,
        inputs=inputs,
        output_root=str(ROOT),
        output_names=list(FILES),
        years=list(YEARS),
        axes={k: v["axis"] for k, v in folds.items()},
        label_result=base["label_result"],
        snapshot=base["snapshot"],
        execution=base["execution"],
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        cublas_workspace_config=":4096:8",
        expected_boot=host["boot"],
        maximum_invocations=1,
        maximum_native_forwards=CALLS,
        optimizer_updates=0,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        selection=False,
    )


def short_report(d):
    out = {}
    for i, label in enumerate(("5", "10")):
        y = d["short_side"][:, i]
        take = y > 0
        need(np.isin(y, [-1, 0, 1, 2]).all(), "SPREAD_SHORT")
        out[label] = {
            arm: scored.score.binary(d[k][take, i], y[take] == 1)
            for arm, k in (("history", "spread_short"), ("recent", "control_short"))
        }
    return out


def checks(report, months, short):
    lhs, rhs = (report["direction"][k] for k in ARMS)
    a1, b1 = (report["path"][k] for k in ARMS)
    monthly = scored.verdict(report, months)["monthly_bias"]
    need(lhs["n"] == rhs["n"] > 0 and None not in monthly.values(), "SPREAD_SUPPORT")
    gates = dict(
        absolute_bias=abs(lhs["up_bias"]) < abs(rhs["up_bias"]),
        monthly_bias=monthly["history"] < monthly["recent"],
        balanced=lhs["balanced"] > rhs["balanced"],
        **{k: lhs[k] >= rhs[k] for k in ("recall_up", "recall_down", "auc", "correct")},
        **{k: lhs[k] <= rhs[k] for k in ("brier", "log_loss")},
        first=a1["competing_nll"] <= b1["competing_nll"],
        **{
            k: a1["opposite_brier"][i] <= b1["opposite_brier"][i]
            for i, k in enumerate(("up_down", "down_up"))
        },
        **{
            "short_" + k: v["history"]["balanced"] >= v["recent"]["balanced"]
            for k, v in short.items()
        },
    )
    return dict(monthly=monthly, checks=gates, short=short)


def decision(pages, months, short, adjusted):
    windows, stops = {}, []
    for year in pool.WINDOWS:
        group = pages[year]["all"]
        subset = [
            v for m, v in months.items() if year == "pooled" or m.startswith(year + "-")
        ]
        windows[year] = checks(group["report"], subset, short[year])
        if year in ("pooled", "2024"):
            stops.extend(
                year + "_" + k for k, v in windows[year]["checks"].items() if not v
            )
            if not all(group["support"][k]["supported"] for k in ARMS):
                stops.append(year + "_support")
    if adjusted["worsening"]:
        stops.append("holm_worsening")
    unresolved = sum(
        not v or "empty" in v
        for page in adjusted["cells"].values()
        for group in page.values()
        for v in group.values()
    )
    status = "REJECT" if stops else ("INCONCLUSIVE" if unresolved else "TRAIN_ONLY")
    return dict(status=status, stops=stops, unresolved=unresolved, windows=windows)


def compare(arrays, masks):
    pages, months, short, risks, delta, sizes = {}, {}, {}, {}, {}, []
    for key in pool.WINDOWS:
        pooled = key == "pooled"
        rows = list(arrays.values()) if pooled else [arrays[key]]
        if pooled:
            d = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
            take = {
                k: np.concatenate([x[k] for x in masks.values()]) for k in masks["2022"]
            }
        else:
            d, take = rows[0], masks[key]
            months.update(
                {
                    m: scored.panel(d, sl)
                    for m, sl in w._issue_months(d["issue"], int(key)).items()
                }
            )
        weeks, slots, weights = pool.stratified([x["issue"] for x in rows])
        n = weights.shape[1]
        if not pooled:
            sizes.append(n)
        pages[key] = pool.evaluate(d, take, weeks, slots, weights)
        short[key] = short_report(d)
        panel = paired.paired(
            dict(d, candidate=d["history"], week=slots), d["side"] > 0, weights
        )
        need(
            panel["scores"]["candidate"]
            == pages[key]["all"]["report"]["direction"]["history"],
            "SPREAD_PAIRED",
        )
        delta[key] = panel["delta"]
        table = holm.weekly(d, take, slots, n, pages[key])
        risks[key] = (
            holm.risk_counts(sizes if pooled else [n], table) if table[0] else {}
        )
        print("scored", key, len(risks[key]), flush=True)
    adjusted = holm.adjust(pages, risks)
    return dict(
        pages=pages,
        months=months,
        short=short,
        delta=delta,
        holm=adjusted,
        decision=decision(pages, months, short, adjusted),
    )


def check_result(out, p):
    pages = out["pages"]
    need(
        p["protocol"] == protocol()
        and p["years"] == list(YEARS)
        and p["maximum_native_forwards"] == out["native_forwards"] == CALLS == 1664
        and out["panel_keys"] == ARMS
        and out["control_exact"]
        and out["model_weights_unchanged"]
        and set(out["outputs"]) == set(FILES)
        and len(out["months"]) == 36
        and set(pages) == set(pool.WINDOWS)
        and all(len(v) == 50 for v in pages.values())
        and out["holm"]["family"] == 1000
        and out["decision"] == decision(pages, out["months"], out["short"], out["holm"])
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
        "SPREAD_SCORE_RESULT",
    )
    for key, file in zip(pool.WINDOWS[:-1], FILES, strict=True):
        old = read(p["folds"][key]["result"])
        need(
            set(out["outputs"][file]["array_headers"]) == set(KEYS)
            and len(out["tails"][key]) == 5
            and all(
                pages[key][name]["report"]["direction"]["recent"]
                == v["report"]["direction"]["recent"]
                for name, v in old["analysis"]["groups"].items()
            )
            and all(
                out["months"][m]["direction"]["recent"] == v["direction"]["recent"]
                for m, v in old["table"]["months"].items()
            ),
            "SPREAD_SCORE_REPLAY",
        )
    for k in ARMS:
        overall = pages["pooled"]["all"]["report"]["direction"][k]
        need(
            overall["n"] == 203026
            and all(
                overall[f] == sum(x["direction"][k][f] for x in out["months"].values())
                for f in ("n", "up", "up_calls", "correct", "ties")
            ),
            "SPREAD_SCORE_COUNTS",
        )
    return True


def verify_control(old, control, prior):
    need(
        all(
            np.array_equal(old["recent" + k], control["history" + k])
            for k in ("", "_turn", "_first")
        )
        and np.all(old["recent_prior"] == prior),
        "SPREAD_CONTROL_DRIFT",
    )


@torch.no_grad()
def measure(p, guard):
    need(
        p["protocol"] == protocol()
        and p["output_names"] == list(FILES)
        and p["expected_boot"] == h.current_live_boot(),
        "SPREAD_SCORE_BOOT",
    )
    a.reset()
    provider = scored.check.load_provider(p, "archive", guard)
    axes, tails, models, forecasts = {}, {}, {}, {}
    for key, entry in p["folds"].items():
        rows, issue = scored.check.axis_rows(entry["axis"], int(key), provider, False)
        tails[key] = scored.check.check_tails(provider, rows, issue)
        axes[key] = rows, issue, a.clock(issue)
        for arm, plan_value in (
            ("control", read(entry["plan"])),
            ("spread", entry["spread"]),
        ):
            models[key, arm] = pair.restore(plan_value, guard, provider, "recent")
    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=pair.init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    calls = 0
    for key, (rows, issue, clock) in axes.items():
        for arm in ("control", "spread"):
            model, before, prior = models.pop((key, arm))
            values, n = scored.forecast(
                model.to(device), provider, rows, clock, short=True
            )
            a.bookend(model, before)
            del model, before
            forecasts[key, arm] = values, prior
            calls += n
            print("predicted", key, arm, n, flush=True)
    withheld = set(axes) | {entry["file"] for entry in p["folds"].values()}
    need(
        calls == CALLS
        and not models
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state())
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {v["path"] for k, v in p["inputs"].items() if k not in withheld},
        "SPREAD_BEFORE_OUTCOMES",
    )
    arrays, masks, outputs = {}, {}, {}
    for key, file in zip(pool.WINDOWS[:-1], FILES, strict=True):
        entry = p["folds"][key]
        old = a.load_named(p["inputs"][entry["file"]], guard, pair.KEYS)
        control, prior = forecasts.pop((key, "control"))
        spread, start = forecasts.pop((key, "spread"))
        verify_control(old, control, prior)
        rows, issue, clock = axes[key]
        fold = read(entry["plan"])
        masks[key] = dict(blocks.masks(old, fold["cuts"], fold["limits"]))
        labels = read(p["label_result"])["years"][key]
        ids, y, actual_clock = pair.init.partition(p, guard, int(key), labels, provider)
        state, event, side = pair.outcomes(y, clock)
        need(
            prior == start
            and np.array_equal(rows, ids)
            and torch.equal(clock, actual_clock)
            and all(
                np.array_equal(old[k], v)
                for k, v in dict(
                    rows=rows,
                    issue=issue,
                    state=state,
                    event=event,
                    side=side,
                    issued=(clock[:, 0] & clock[:, scored.AT]).numpy(),
                ).items()
            )
            and scored.tables(old, int(key)) == read(entry["result"])["table"],
            "SPREAD_LABELS",
        )
        data = dict(
            rows=rows,
            issue=issue,
            spread=spread["history"],
            spread_first=spread["history_first"],
            spread_turn=spread["history_turn"],
            spread_short=spread["short"],
            control_short=control["short"],
            short_side=np.ascontiguousarray(y[-1][:, :2].numpy()),
        )
        item = outputs[file] = a.save(p, file, data)
        back = a.load_named(item["arrays"], guard, KEYS)
        need(w.digest(back) == w.digest(data), "SPREAD_READBACK")
        # Only the in-memory left slot of the paired scorer changes. The frozen pair stays intact.
        arrays[key] = dict(
            old,
            history=back["spread"],
            history_first=back["spread_first"],
            history_turn=back["spread_turn"],
            history_prior=old["recent_prior"],
            **{k: back[k] for k in ("spread_short", "control_short", "short_side")},
        )
        del y, actual_clock
    out = dict(
        compare(arrays, masks),
        panel_keys=ARMS,
        outputs=outputs,
        tails=tails,
        native_forwards=calls,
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
    check_result(out, p)
    return out
