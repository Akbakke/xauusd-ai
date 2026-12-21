"""Diagnose direction at saved annual boundaries without training or checkpoint selection."""

from types import SimpleNamespace

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_drscore_v1 as score

a, w, h, need, read, ref = score.a, score.w, score.h, score.need, score.read, score.ref
d, base, level, ep = score.d, score.base, score.c.src, score.base.ep
NAME = "M5_FIRST_PASSAGE_POST_HIT_YEARS_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
RUNTIME = base.runner.side(NAME, "RUNTIME")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT_NAME = score.NAME
PARENT = dict(
    path=str(score.ROOT / "TERMINAL.json"),
    sha256="af4ec4692379fb3214fc7ac3a0347b8e6894e930cba17f641a3392b7947488d4",
)
YEARS = (2021, 2022, 2023)
CALLS = len(YEARS) * ((score.COUNTS[2024] + a.B - 1) // a.B)
FILES = tuple(map(ep.checkpoint, a.TRAIN))


def protocol():
    return dict(
        steps=[ep.TAILS[k][0] for k in a.TRAIN],
        primary=ep.TAILS[2023][0],
        question="Does the original post-hit sequence already separate +60 closes in TRAIN 2024 before its first AdamW step on 2024? Describe the change from earlier boundaries, with no checkpoint selection.",
        scope="2024 contributes to priors and normalization. The final 1109 and PCONTRAST also used these labels. No independent confirmation.",
        outcomes="Unchanged frozen 2024 support, known first and ordered opposite outcomes and terminal direction on both hits. Use the matched pilot audit clocks and outcome definitions.",
        shifts="Exact symmetric changes of readout and hidden vector on equal scheduled issues. Bias and direct global contribution reported separately. Descriptive only.",
        signal="At the last 2023 update require strictly better Brier and log loss than TRAIN prior and empirical DI rates, higher accuracy than always UP and last available sign, AUC and balanced accuracy above 0.5, positive direction for both within-sign AUCs. Report paired week intervals separately. No scaling authority.",
        uncertainty=score.c.protocol()["uncertainty"],
        selection=False,
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    p = read(ref(h.POLICY))
    goal = p["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    lane = p[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_drscore"]
    t = read(PARENT)
    prev = read(t["plan"], score.PLAN)
    out = read(t["result"])
    q = read(ref(QUALIFICATION))
    live = read(ref(RUNTIME))
    w.f.cuda.core.future_cuda_require_runtime(live)
    first = goal["direction_program"]["first_comparison"]
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
        and q["first_comparison"] == first == prev["first_comparison"]
        and not goal["direction_program"]["launch_authority"]
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["source_commit"] == head == live["source_commit"]
        and all(ref(h.typed(v)) == v for v in q["sources"])
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == w.f.cuda.GUARD_LIMITS,
        "YEARS_SOURCE",
    )
    need(
        lane["terminal"] == ev["terminal"] == PARENT
        and t["status"] == "COMPLETE"
        and t["source_unchanged"]
        and out["source_unchanged"]
        and t["exit_code"]
        == t["remaining_invocations"]
        == lane["remaining_invocations"]
        == 0
        and not any(
            (
                lane["training_authorized"],
                lane["execution_authorized"],
                t["test_data_used"],
                t["relaunch_allowed"],
            )
        )
        and t["plan"] == out["plan"] == ev["plan"] == lane["plan"]
        and t["result"] == ev["result"] == lane["result"]
        and t["result"]["sha256"]
        == "de808c459e88ed700e0975863f9aba1040c1a4a895442fdfe8f8b961f4e81574"
        and ev["final_archive"] == lane["final_archive"]
        and score.check_result(out, prev)
        and not out["decision"]["encouraging"],
        "YEARS_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )
    train = goal["evidence"]["post_hit_pepoch"]["result"]
    saved = read(train)
    tr = saved["trajectory"]
    fitted = read(saved["plan"])
    keys = (
        "snapshot",
        "factory",
        "origins",
        "basis",
        "sequence_result",
        "scale_result",
        "data_result",
        "raw",
        "axes",
        "first_later_issue_ns",
    )
    need(
        train["sha256"]
        == "ce0e986378a038d7e6e1c2ad188a18bffe720fa3d7c272c48e6cbc215108aed9"
        and saved["plan"]["sha256"]
        == "264045172d6aa93177c0c14e969789e4170d30185b5d1ec75aacef3e847aa2f3"
        and tr == fitted["trajectory"]
        and saved["final_sha256"] == base.FINAL
        and tr["visits"] == ep.visits(prev["basis"])
        and all(fitted[k] == prev[k] for k in keys)
        and set(saved["outputs"]) == set(FILES)
        and set(saved["year_checkpoints"]) == set(map(str, a.TRAIN))
        and all(
            fitted["axes"][str(k)]["last_target_maturity_ns"]
            < fitted["axes"]["2024"]["first_issue_ns"]
            for k in YEARS
        ),
        "YEARS_FROZEN",
    )
    inputs = {k: v for k, v in prev["inputs"].items() if k != w.CHECKPOINT}
    inputs.update({k: saved["outputs"][k]["arrays"] for k in FILES})
    need(
        len(inputs) == 17 and all(h.typed(b).is_file() for b in inputs.values()),
        "YEARS_ONLY",
    )
    proof = [
        ref(RUNTIME),
        train,
        saved["plan"],
        *(v for v in prev["evidence"] if v != prev["runtime"]),
    ]
    need(
        len({v["path"] for v in proof}) == len(proof)
        and all(ref(h.typed(v)) == v for v in proof),
        "YEARS_PROOF",
    )
    return dict(
        name=NAME,
        source_commit=head,
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=t["plan"],
        parent_result=t["result"],
        parent_final=lane["final_archive"],
        evidence=proof,
        train=train,
        trajectory=tr,
        first_comparison=first,
        protocol=protocol(),
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        years=[2024],
        maximum_invocations=1,
        maximum_native_forwards=CALLS,
        optimizer_updates=0,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        selection=False,
        **{
            k: prev[k]
            for k in (*keys, "source", "fit", "baseline", "start_dev", "execution")
        },
    )


def endpoints(model, values, issued, prior):
    """Use exactly the sign contrast of the saved +60 readout."""
    h = model.readout
    w = h.close_weight.detach().double().cpu().numpy().reshape(288, 3, -1)[11]
    b = h.close_bias.detach().double().cpu().numpy().reshape(288, 3)[11]
    p = h.close_base.detach().double().cpu().numpy()[11]
    weight = w[1] - w[2]
    bias = float(b[1] - b[2])
    hidden = values["hidden"].astype(np.float64)
    raw = values["raw"]
    parts = values["parts"]
    err = max(
        abs(hidden @ weight + prior + bias - raw).max(),
        abs(parts.sum(1) + prior + bias - raw).max(),
    )
    need(
        prior == float(p[1] - p[2]) and err < 1e-5 and level.PARTS[3] == "global",
        "YEARS_RECONSTRUCTION",
    )
    return dict(
        mean_hidden=hidden[issued].mean(0),
        weight=weight,
        bias=bias,
        mean_gap=float(raw[issued].mean()),
        parts=dict(zip(level.PARTS, parts[issued].mean(0).tolist(), strict=True)),
        max_error=float(err),
    )


def shift(left, right):
    a, b = left["mean_hidden"], right["mean_hidden"]
    x, y = left["weight"], right["weight"]
    by_weight = float((a + b) @ (y - x) * 0.5)
    by_hidden = float((b - a) @ (x + y) * 0.5)
    by_bias = right["bias"] - left["bias"]
    change = right["mean_gap"] - left["mean_gap"]
    part = {k: right["parts"][k] - v for k, v in left["parts"].items()}
    need(
        abs(change - by_weight - by_hidden - by_bias) < 2e-5
        and abs(change - sum(part.values()) - by_bias) < 2e-5,
        "YEARS_ADDITIVITY",
    )
    return dict(
        delta=change,
        weights=by_weight,
        hidden=by_hidden,
        bias=by_bias,
        channel_deltas=part,
    )


def references(origin, di, values, prior):
    use = origin["issued"] & (origin["side"] > 0)
    t = origin["issue"][use]
    y = origin["side"][use]
    z = values["raw"][use]
    last = origin["last"][use]
    common = abs(last) == 1
    sign = di[use]
    out = {
        k: d.interval(t, y, g, z)
        for k, g in (("prior", np.full_like(z, prior)), ("di", d.ref_gap(sign)))
    }
    out["always_up"] = d.interval(t, y, np.ones_like(z), z)["accuracy"]
    out["local"] = d.interval(
        t[common], y[common], last[common].astype(float), z[common]
    )["accuracy"]
    out["auc95"] = d.rank_interval(t, z, y == 1, w.side_metrics.exact_auc(z, y == 1))
    return out


def verdict(summary, comparison):
    checks = {
        k + "_" + field: comparison[k][field]["delta"] < 0
        for k in ("prior", "di")
        for field in ("brier", "log_loss")
    }
    checks.update({k: comparison[k]["delta"] > 0 for k in ("local", "always_up")})
    checks.update(
        auc=summary["auc"] > 0.5,
        balanced=summary["balanced"] > 0.5,
        negative=summary["negative"]["auc"] > 0.5,
        positive=summary["positive"]["auc"] > 0.5,
    )
    return dict(checks=checks, all_pass=all(checks.values()))


def check_result(out, p):
    need(
        out["checkpoint_sha256"] == base.FINAL
        and out["model_weights_unchanged"]
        and not out["outputs"]
        and out["native_forwards"] == p["maximum_native_forwards"] == CALLS
        and out["optimizer_updates"] == out["gradient_calls"] == 0
        and p["protocol"] == protocol()
        and p["maximum_invocations"] == 1
        and not any(
            out[k]
            for k in (
                "dev_scored",
                "test_data_used",
                "training_authorized",
                "selection",
                "scaling_authorized",
                "economic_edge_proven",
            )
        )
        and out["checkpoints"] == read(p["train"])["year_checkpoints"]
        and out["clocks"]["rows"] == score.COUNTS[2024]
        and set(out["pages"]) == set(map(str, a.TRAIN))
        and set(out["shifts"]) == set(map(str, a.TRAIN[1:])),
        "YEARS_RESULT",
    )
    reference = read(p["parent_result"])["years"]["2024"]
    for yr, page in out["pages"].items():
        v = page["summary"]
        months = list(page["months"].values())
        need(
            len(months) == 12
            and v["n"] == reference["different"]
            and v["up"] == reference["actual_up"]
            and v["both"]["n"] == reference["step1109"]["both"]["n"]
            and all(
                sum(m[k] for m in months) == v[k]
                for k in ("n", "up", "correct", "up_calls", "issued_up")
            )
            and all(
                abs(sum(m[k] * m["n"] for m in months) / v["n"] - v[k]) < 1e-12
                for k in ("log_loss", "brier", "accuracy", "mean_p_up")
            )
            and page["step"] == ep.TAILS[int(yr)][0]
            and page["head"]["max_error"] < 1e-5,
            "YEARS_MONTHLY",
        )
        for label, baseline in (("prior", "constant"), ("di", "train_di")):
            for k in ("accuracy", "brier", "log_loss"):
                need(
                    abs(
                        v[k]
                        - reference[baseline][k]
                        - page["comparisons"][label][k]["delta"]
                    )
                    < 1.0e-12,
                    "YEARS_AGREEMENT",
                )
    last = out["pages"]["2023"]
    need(
        out["pages"]["2024"]["summary"] == reference["step1109"]
        and out["decision"] == verdict(last["summary"], last["comparisons"]),
        "YEARS_PRIMARY",
    )
    return True


@torch.no_grad()
def window_2024(p, guard):
    tr = p["trajectory"]
    reference = base.checked_reference(p)
    loaded, provider, *remaining = w.build(p, guard)
    del remaining
    models, opts = base.post.twins(loaded, reference)
    need(
        {k: w.digest(a.state_arrays(m)) for k, m in loaded.items()}
        == tr["initial_sha256"],
        "YEARS_INITIAL",
    )
    tape = base.task.native_train_tape(p, guard)
    pack, y, clock, state = base.truth(p, guard, 2024, tape)
    del tape
    archives = read(p["source"])
    control = read(p["baseline"])["years"]
    fit = read(p["fit"])
    item = fit["outputs"][score.pc.CK]
    fixed = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    prior = archives["prior"]
    need(
        w.digest(fixed) == fit["checkpoint_sha256"]
        and fixed["prior"].tolist() == [prior],
        "YEARS_PCONTRAST",
    )
    tail = None
    for year, name in zip(a.TRAIN, score.dr.FILES, strict=True):
        origin, pred, _, tail = d.s.replay_year(
            p, guard, year, name, archives, control, fit, fixed["coefficients"], tail
        )
    t = pack["issue_ns"]
    issued = origin["issued"]
    need(
        len(t) == score.COUNTS[2024]
        and np.array_equal(t, origin["issue"])
        and np.array_equal(pack["source_rows"], origin["rows"])
        and np.array_equal(pack["current_sign"] - 1, origin["last"])
        and np.array_equal(state, origin["state"])
        and np.array_equal(y[-1][:, 11].numpy(), origin["side"])
        and np.array_equal((clock[:, 0] & clock[:, 11]).numpy(), issued),
        "YEARS_TARGETS",
    )
    ctx, clocks = score.r.closed_context(provider, t, 2024)
    di = np.sign(ctx[:, 0, 0])
    return SimpleNamespace(
        models=models,
        opts=opts,
        provider=provider,
        pack=pack,
        clock=clock,
        origin=origin,
        pred=pred,
        prior=prior,
        di=di,
        clocks=clocks,
    )


@torch.no_grad()
def frozen_year(p, guard, saved, window, year):
    models, opts, origin = window.models, window.opts, window.origin
    tr = p["trajectory"]
    filename = ep.checkpoint(year)
    issued = origin["issued"]
    calls = 0
    end = ep.TAILS[year][0]
    digest = saved["year_checkpoints"][str(year)]
    item = saved["outputs"][filename]
    need(item["arrays"] == p["inputs"][filename], "YEARS_STATE")
    arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    w.restore(models, opts, arrays, end, tr, digest)
    del arrays
    for m in models.values():
        m.eval()
    if year == 2024:
        values = origin
    else:
        values, calls = level.unroll(
            models["sequence"], window.provider, window.pack, window.clock
        )
    head = endpoints(models["sequence"], values, issued, window.prior)
    need(w.digest(w.snapshot(models, opts, end, tr)) == digest, "YEARS_IMMUTABLE")
    return values, head, calls


@torch.no_grad()
def measure(p, guard):
    saved = read(p["train"])
    window = window_2024(p, guard)
    origin, pred, prior, di, clocks = (
        window.origin,
        window.pred,
        window.prior,
        window.di,
        window.clocks,
    )
    issued, t = origin["issued"], origin["issue"]
    slices = w._issue_months(t, 2024)
    pages, shifts = {}, {}
    total = 0
    previous = None
    for year in a.TRAIN:
        end = ep.TAILS[year][0]
        values, head, calls = frozen_year(p, guard, saved, window, year)
        total += calls
        if previous is not None:
            shifts[str(year)] = shift(previous, head)
        previous = head
        arms = dict(zip(base.runner.pilot.KEYS, (values, origin), strict=True))

        def summarize(sl, forecasts=arms):
            return score.panel(origin, di, forecasts, pred, prior, sl, deep=False)[
                "control_sequence"
            ]

        v = summarize(slice(None))
        comparisons = references(origin, di, values, prior)
        pages[str(year)] = dict(
            step=end,
            summary=v,
            comparisons=comparisons,
            months={k: summarize(sl) for k, sl in slices.items()},
            head={k: v for k, v in head.items() if k not in ("mean_hidden", "weight")},
        )
        if year != 2024:
            use = issued & (origin["side"] > 0)
            pages[str(year)]["to_final"] = score.ranking(
                t[use],
                origin["side"][use],
                di[use],
                values["raw"][use],
                origin["raw"][use],
            )
        del values, arms, summarize
        print("YEAR_REPLAY", year, end, total, flush=True)
    last = pages["2023"]
    out = dict(
        pages=pages,
        shifts=shifts,
        clocks=clocks,
        decision=verdict(last["summary"], last["comparisons"]),
        outputs={},
        checkpoints=saved["year_checkpoints"],
        checkpoint_sha256=base.FINAL,
        model_weights_unchanged=True,
        native_forwards=total,
        gradient_calls=0,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        selection=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out
