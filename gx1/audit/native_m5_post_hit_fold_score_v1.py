"""Frozen multi-year TRAIN forecasts for the earlier-only contrast control."""

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_f22_score_v1 as src
from gx1.audit import native_m5_post_hit_fold_initial_v1 as init

s, fit, a, w, h, cuda = src.s, src.fit, src.a, src.w, src.h, src.cuda
read, ref, need = src.read, src.ref, src.need
NAME = "M5_FIRST_PASSAGE_POST_HIT_F23_SCORE_20261222_001"
PARENT_NAME = fit.run.ROLES["f23r"]
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="e5d2f9397c4c3d48236f4151b9893766fde1f41381fca8dd763dcd489938114f",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
FINAL = "0b820e2744d71096e5a3fe24ef91184c939d7faa2476c1ef9f816bbac383778c"
CUT = 2023
KEY, ROWS, STEPS = "2023_recent", 141736, 554
YEARS = (2021, 2022)
CHECKPOINT = fit.epoch.checkpoint(YEARS[-1])
FILES = ("F23_TRAIN.npz",)
KEYS = src.KEYS


def protocol():
    return dict(
        src.protocol(),
        scope="Frozen 2023_recent step 554 on its own complete 2021 and 2022 TRAIN inputs. Compare fixed annual and overall loss to matched INITIAL. Carry all prior-only history across January without using realized availability. Save only this final network's forecasts.",
        gate=fit.ten.evaluation(),
    )


def contract(cut):
    if cut == CUT:
        return KEY, ROWS, STEPS, YEARS, 140548, FINAL, FILES
    need(cut == 2024, "FOLD_SCORE_CUT")
    return (
        "2024_recent", 212420, 831, (2021, 2022, 2023), 210632,
        "9c9cc5c639d7877e6c692807dfb716f0ab61b64784e33671b45aa6f98bd8585a",
        ("F24_TRAIN.npz",),
    )


def plan():
    return build_plan(CUT, NAME, PARENT_NAME, PARENT, protocol())


def build_plan(cut, name, parent_name, terminal, spec):
    key, rows, steps, years, issued, final, files = contract(cut)
    checkpoint = fit.epoch.checkpoint(years[-1])
    if cut == 2024:
        from gx1.audit import native_m5_post_hit_f24_initial_v1 as source
    else:
        source = init
    role = f"f{cut % 100:02}"
    qualification, runtime = (fit.run.side(name, k) for k in ("SOURCE_QUALIFICATION", "RUNTIME"))
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(qualification))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    ev = goal["evidence"]
    parent = s.check.closed(policy, parent_name, terminal)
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
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and program["decade"]["one_epoch_gate"] == fit.ten.evaluation()
        and parent["result"]
        == ev["post_hit_" + role + "r"]["result"]
        == program["decade"][role + "r_evidence"],
        "FOLD_SOURCE",
    )
    init.diag.context.archive_verified(
        parent["final_archive"], parent["plan"], "FINAL", name=parent_name
    )
    train = read(parent["plan"], fit.run.side(parent_name, "PLAN"))
    result = read(parent["result"])
    tr = result["trajectory"]
    base = read(tr["initial_plan"], source.PLAN)
    initial = read(tr["initial_result"])
    prefix = ev["post_hit_prefix"]["result"]
    lock = read(prefix)["locks"][str(cut)]
    live = read(ref(runtime))
    cuda.core.future_cuda_require_runtime(live)
    inputs = {k: base["inputs"][k] for k in ("archive", key, *map(str, years))}
    need(
        live["source_commit"] == head
        and all(
            live[k] == base["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and base["cublas_workspace_config"] == ":4096:8"
        and base["execution"]["guard_limits"] == cuda.GUARD_LIMITS
        and result["plan"] == parent["plan"]
        and result["full_epoch"]
        and train["full_epoch"]
        and result["final_sha256"]
        == result["checkpoint_sha256"]
        == result["annual_sha256"][str(cut - 1)]
        == final
        and result["cursor"] == result["optimizer_updates"] == steps
        and result["rows"] == lock["fit_rows"] == rows
        and tr == train["trajectory"]
        and tr["visits"] == fit.visits(train["schedule"], True, cut=cut)
        and tr["post_hit_recipe"] == fit.recipe(True, cut=cut)
        and tr["evaluation"] == fit.evaluation(cut=cut)
        and train["schedule"] == base["schedules"][key]
        and train["inputs"] == inputs
        and train["starts"] == base["starts"]
        and train["snapshot"] == base["snapshot"]
        and tr["initial_sha256"]
        == train["initial_sha256"]
        == base["initial_sha256"][key]
        and train["chronology"] == base["chronology"]
        and train["label_result"] == base["label_result"]
        and train["years"] == list(years)
        and train["axes"] == {str(y): base["axes"][str(y)] for y in years}
        and prefix == program["decade"]["prefix_evidence"]
        and lock["issued"] == issued
        and tr["initial_result"] == program["decade"][role + "_initial_evidence"]
        and tr["initial_plan"] == initial["plan"]
        and base["protocol"] == source.protocol()
        and source.check_result(initial, base),
        "FOLD_SCORE_INPUTS",
    )
    inputs[checkpoint] = result["outputs"][checkpoint]["arrays"]
    h.typed(inputs[checkpoint], h.EVIDENCE / parent_name / checkpoint)
    return dict(
        name=name,
        source_commit=head,
        qualification=ref(qualification),
        protocol=spec,
        parent_terminal=terminal,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=[
            ref(runtime),
            tr["initial_plan"],
            tr["initial_result"],
            base["starts"],
            base["snapshot"],
            base["label_result"],
            prefix,
            base["support_source"],
        ],
        metadata=dict(runtime=live),
        runtime=ref(runtime),
        execution=base["execution"],
        cublas_workspace_config=":4096:8",
        inputs=inputs,
        output_root=str(h.EVIDENCE / name),
        output_names=list(files),
        years=list(years),
        schedule=train["schedule"],
        initial=tr["initial_result"],
        prefix_result=prefix,
        label_result=base["label_result"],
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        maximum_native_forwards=steps,
        selection=False,
    )


def slices(issue, years):
    """Use absolute offsets when aggregating monthly evidence over several years."""
    need(
        issue.ndim == 1
        and issue.dtype == np.int64
        and len(issue) > 0
        and (np.diff(issue) > 0).all(),
        "FOLD_SCORE_AXIS",
    )
    months, annual = {}, {}
    at = 0
    for yr in years:
        stop = int(np.searchsorted(issue, a.base.year_bounds(yr)[1]))
        block = issue[at:stop]
        for m, sl in w._issue_months(block, yr).items():
            months[m] = slice(at + sl.start, at + sl.stop)
        annual[str(yr)] = slice(at, stop)
        at = stop
    need(at == len(issue) and len(months) == 12 * len(years), "FOLD_SCORE_RANGE")
    return annual, months


def check_totals(all_years, parts):
    for k in ("rows", "issued"):
        need(all_years[k] == sum(x[k] for x in parts), "FOLD_SCORE_ROWS")
    need(
        np.array_equal(all_years["counts"], np.sum([x["counts"] for x in parts], 0)),
        "FOLD_SCORE_COUNTS",
    )
    for arm in ("raw", "prior"):
        r = all_years[arm]
        for k in ("n", "up", "up_calls", "correct", "ties"):
            need(r[k] == sum(v[arm][k] for v in parts), "FOLD_SCORE_CALLS")
        for k in ("brier", "log_loss"):
            need(
                abs(r[k] - sum(v[arm][k] * v[arm]["n"] for v in parts) / r["n"])
                < 1e-12,
                "FOLD_SCORE_METRIC",
            )


def check_result(out, p, cut=CUT):
    _, rows, steps, years, issued, final, files = contract(cut)
    r = out["overall"]
    labels = read(p["label_result"])["years"]
    costs = np.asarray(out["loss_sums"])
    lead = np.asarray(out["lead_nll_sums"])
    need(
        r["rows"] == rows
        and r["issued"] == issued
        and set(out["years"]) == set(out["annual_losses"]) == set(map(str, years))
        and [item["year"] for item in p["schedule"]] == list(years)
        and p["years"] == list(years) and p["output_names"] == list(files)
        and set(out["months"]) == {f"{y}-{m:02}" for y in years for m in range(1, 13)}
        and costs.shape == (3,)
        and lead.shape == (288,)
        and np.isfinite(costs).all()
        and np.isfinite(lead).all()
        and min(lead) > 0
        and abs(lead.mean() - costs[2]) < 1e-7
        and np.allclose(
            costs, np.sum(list(out["annual_losses"].values()), 0), rtol=0, atol=1e-8
        )
        and out["checkpoint_sha256"] == final
        and out["model_weights_unchanged"]
        and out["native_forwards"] == steps == p["maximum_native_forwards"]
        and set(out["outputs"]) == set(files)
        and set(out["outputs"][files[0]]["array_headers"]) == set(KEYS)
        and 0 < out["cuda_peak_reserved_bytes"] <= cuda.core.LARGER_VRAM_MAX
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "test_data_used",
                "dev_scored",
                "training_authorized",
                "scaling_authorized",
                "economic_edge_proven",
                "selection",
                "confidence_fitted",
            )
        ),
        "FOLD_SCORE_COMPLETE",
    )
    check_totals(r, list(out["years"].values()))
    for item in p["schedule"]:
        year = str(item["year"])
        annual = out["years"][year]
        c = labels[year]["counts"][s.AT]
        need(
            annual["rows"] == item["rows"]
            and annual["counts"] == [item["rows"] - sum(c), *c]
            and annual["raw"]["n"] == annual["prior"]["n"] == sum(c[1:]),
            "FOLD_SCORE_LABELS",
        )
        check_totals(
            annual, [v for k, v in out["months"].items() if k.startswith(year + "-")]
        )
    return True


def measure(p, guard, cut=CUT):
    key, _, steps, years, _, final, files = contract(cut)
    checkpoint = fit.epoch.checkpoint(years[-1])
    train = read(p["parent_plan"])
    result = read(p["parent_result"])
    provider, model = src.init.build(train, guard, key=key)
    models, opts = {"sequence": model}, {"sequence": w.optimizer(model)}
    meta = result["outputs"][checkpoint]
    arrays = a.load_named(p["inputs"][checkpoint], guard, tuple(meta["array_headers"]))
    w.restore(models, opts, arrays, steps, train["trajectory"], final)
    del arrays
    model.eval()
    chunks, losses, leads = {}, {}, []
    calls = 0
    labels = read(p["label_result"])["years"]
    for item in p["schedule"]:
        y = str(item["year"])
        annual = init.init.partition(train, guard, item["year"], labels[y], provider)
        rows, target, clock = init.prefix.partition(annual, item, provider, cut)
        with torch.inference_mode():
            raw, cost, lead, num = src.forward(model, provider, rows, target, clock)
        raw.update(
            issue=provider.issue_ns[rows],
            issued=(clock[:, 0] & clock[:, s.AT]).numpy(),
            side=target[-1][:, s.AT].numpy().copy(),
        )
        chunks[y] = raw
        losses[y] = cost.tolist()
        leads.append(lead)
        calls += num
        del annual, rows, target, clock
    raw = {
        k: np.concatenate([x[k] for x in chunks.values()])
        for k in chunks[str(years[0])]
    }
    issue, mask = raw["issue"], raw["issued"]
    prior = float(raw["prior"][0])
    lock = read(p["prefix_result"])["locks"][str(cut)]
    axis = train["chronology"][str(cut)]["recent"]
    need(
        init.prefix.decade.digest(issue) == axis["issue_ns_sha256"]
        and issue[-1] + init.init.decade.DAY
        == axis["last_target_maturity_ns"]
        < init.init.warm.cut_ns(cut)
        and init.prefix.decade.digest(issue[mask]) == lock["scheduled_sha256"]
        and int(mask.sum()) == lock["issued"]
        and np.ptp(raw["prior"]) == np.ptp(raw["bias"]) == 0
        and w.digest(w.snapshot(models, opts, steps, train["trajectory"])) == final,
        "FOLD_SCORE_BOOKEND",
    )
    # Shift once on the full clock. A January boundary cannot erase known December issues.
    data = src.prepare(raw, issue, raw["side"], mask, prior)
    annual, months = slices(issue, years)
    output = a.save(p, files[0], data)
    back = a.load_named(output["arrays"], guard, KEYS)
    need(w.digest(data) == w.digest(back), "FOLD_SCORE_ARCHIVE")
    out = dict(
        overall=src.summarize(back, prior, slice(None)),
        prior=prior,
        learned_bias=float(raw["bias"][0]),
        max_decomposition_error=float(raw["error"].max()),
        annual_losses=losses,
        loss_sums=np.sum(list(losses.values()), 0).tolist(),
        lead_nll_sums=np.sum(leads, 0).tolist(),
        months={k: src.summarize(back, prior, sl) for k, sl in months.items()},
        years={k: src.summarize(back, prior, sl) for k, sl in annual.items()},
        outputs={files[0]: output},
        checkpoint_sha256=final,
        model_weights_unchanged=True,
        native_forwards=calls,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        optimizer_updates=0,
        dev_scored=False,
        test_data_used=False,
        selection=False,
        training_authorized=False,
        scaling_authorized=False,
        confidence_fitted=False,
        economic_edge_proven=False,
    )
    check_result(out, p, cut)
    return out
