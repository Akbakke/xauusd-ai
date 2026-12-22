"""One frozen, head-only gradient transfer check on earlier-only TRAIN clocks."""

import json
import numpy as np
import torch
from gx1.audit import native_m5_post_hit_prior_clock_v1 as previous
from gx1.audit import native_m5_passage_adamw_v1 as adam

clock, parts = previous.prior, previous.prior.parts

pool = previous.pool
pair, blocks, scored = pool.first, pool.blocks, pool.scored
level, cuda, a, w = pair.src.level, pair.cuda, pair.a, pair.w
h, diag, need, ref, read = pair.h, pair.diag, pair.need, pair.ref, pair.read
NAME = "M5_FIRST_PASSAGE_POST_HIT_CLOCK_GRAD_20261222_002"
PARENT_NAME = "M5_FIRST_PASSAGE_POST_HIT_CLOCK_GRAD_20261222_001"
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="d868889d3bec8af5348cda6819a12662a521ce1e9c745fda8db72e0f3ea91e6e",
)
REFERENCE = dict(
    path=str(previous.ROOT / "TERMINAL.json"),
    sha256="8853c116229001408c014d94db4bd9594869e8f3764ac80991bacf4a99664682",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    pair.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
YEARS = parts.YEARS
FILES = tuple(f"CLOCK_HEAD_{year}.npz" for year in YEARS)
KEYS = ("rows", "issue", "hidden", "probs")
CALLS = parts.CALLS // 2
DAY = clock.DAY
AT = level.AT
CYCLES = 26
H = level.base.path.H


def protocol():
    return dict(
        hypothesis="A clock-matched direction loss in the +60 readout alone adds next-week discrimination while keeping the marginal three-way target and ordinary single-issue inference.",
        control="Restore recent sequence and AdamW at each preceding year end. Use the marginal equal, UP and DOWN +60 cross-entropy gradient on a full source interval, divided by source rows times 288. Other leads and first and opposite heads are disjoint. No clipping in this head-only check unless the head norm reaches the native limit, then stop.",
        change="Add 2 times softplus of DOWN minus UP log odds for each opposite pair, divided by max scheduled degree and the same denominator. Only the two direction rows have auxiliary gradients. Same M5 DI sign, New York five-minute slot, different days and same UTC week. No subtraction at inference. Unlike DI_RANK, no microbatch pairing and no gradient into shared layers.",
        match=clock.protocol()["match"],
        split="2022, 2023, 2024 separately. From first Monday UTC take 26 disjoint fortnights. Source and probe each Monday inclusive to Sunday exclusive. Require all 24-hour targets mature before next interval. No week or optimizer state carried between comparisons. Retain all eligible issues, including missing outcomes in capacity.",
        comparison="One local analytical AdamW displacement of +60 head only, with each year's frozen incoming moments, current FP32 recipe and bias correction. Contrast against the identical marginal displacement on the same hidden rows. Save the unmodified hidden rows for verification. Do not assign parameters, accumulate steps or change any model.",
        gate="One conjunction. Compared with marginal alone, require lower conditional +5 to +60 log loss and Brier and higher AUC each year and pooled. Require two-sided 95 percent intervals wholly improving for all three in 2024 and pooled. Require no point deterioration in either side log loss, ordered-event direction loss, balanced accuracy or absolute call bias per year and pooled. Require exact first and both turn scores. No fit if any failure or unsupported.",
        uncertainty="Resample four adjacent fortnight cycles at once within each year, including paired probe rows. Stratify pooled by year. Same draws for all terms. Monthly and per-cycle diagnostics descriptive only.",
        draws=blocks.DRAWS,
        seed=blocks.SEED,
        optimizer=w.OPT,
        columns=list(KEYS),
        limitation="Reused TRAIN only. Frozen hidden features and moments, weekly gradients isolated from the shared network. This does not model a training trajectory, clipping across all heads, dropout or out-of-sample economic performance. No training, DEV, TEST, selection, trading or scaling.",
    )


def frozen(policy, live):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    parent = scored.check.closed(policy, previous.NAME, REFERENCE)
    old = read(parent["plan"], previous.PLAN)
    out = read(parent["result"], previous.ROOT / "RESULT.json")
    folds, inputs, evidence = previous.frozen(policy)
    need(
        parent["result"]
        == goal["evidence"]["post_hit_prior_clock"]["result"]
        == goal["direction_program"]["decade"]["prior_clock_evidence"]
        and old["protocol"] == previous.protocol()
        and old["folds"] == folds
        and old["inputs"] == inputs
        and old["evidence"] == evidence
        and out["source_unchanged"]
        and out["plan"] == parent["plan"]
        and out["decision"] == previous.verdict(out["pages"])
        and out["decision"]["status"] == "FAIL"
        and not any(
            out[k] for k in ("optimizer_updates", "dev_scored", "test_data_used", "scaling_authorized")
        ),
        "CLOCK_GRAD_PARENT",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=previous.NAME)
    _, checked, bound, proof, base = parts.frozen(policy, live)
    need(folds == checked and all(bound[k] == v for k, v in inputs.items()), "CLOCK_GRAD_FOLDS")
    for key, v in bound.items():
        if key == "archive" or key.endswith(("_recent", "_recent_final")):
            inputs[key] = v
    evidence.extend([*proof, old["parent_plan"], old["parent_result"]])
    evidence = list({x["path"]: x for x in evidence}.values())
    need(
        len(inputs) == 10 and AT == 11 and H == 288 and CALLS == 832 and adam.w.OPT == w.OPT,
        "CLOCK_GRAD_BINDINGS",
    )
    node = policy["current_work"]["direction_low_adverse_work"]
    lane = policy[PARENT_NAME.lower()]
    receipt = goal["evidence"]["post_hit_clock_grad_abort"]
    stopped = read(PARENT)
    prior = read(lane["plan"], pair.fit.run.side(PARENT_NAME, "PLAN"))
    need(
        lane == node[PARENT_NAME.lower()]
        and lane["state"] == "ABORTED_CONSUMED"
        and lane["terminal"]
        == receipt["terminal"]
        == goal["direction_program"]["decade"]["clock_grad_abort"]
        == PARENT
        and lane["remaining_invocations"] == stopped["remaining_invocations"] == 0
        and not any(lane[k] for k in ("training_authorized", "execution_authorized", "relaunch_allowed"))
        and stopped["status"] == "ABORTED"
        and stopped["exit_code"] == 1
        and stopped["failure"] == receipt["failure"] == "Object of type int64 is not JSON serializable"
        and "result" not in stopped
        and not stopped["test_data_used"]
        and not stopped["relaunch_allowed"]
        and stopped["plan"] == lane["plan"] == receipt["plan"]
        and lane["plan"]["sha256"] == "8477a8ddc60b1f1d310dd8968cd6cef7990bfa5cb29b73a615f3c8f91b85271b"
        and stopped["claim"] == lane["claim"] == receipt["claim"]
        and lane["final_archive"] == receipt["final_archive"]
        and prior["parent_terminal"] == REFERENCE
        and prior["protocol"] == protocol()
        and prior["folds"] == folds
        and prior["inputs"] == inputs
        and prior["output_names"] == list(FILES)
        and prior["maximum_native_forwards"] == CALLS
        and prior["execution"] == base["execution"]
        and prior["snapshot"] == base["snapshot"]
        and prior["evidence"][1:] == evidence
        and all(prior["metadata"]["runtime"][k] == live[k] for k in ("gpu", "library_versions")),
        "CLOCK_GRAD_PREDECESSOR",
    )
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=PARENT_NAME)
    evidence.extend([REFERENCE, parent["plan"], parent["result"], parent["final_archive"]])
    return lane, folds, inputs, evidence, base


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    live = read(ref(RUNTIME))
    cuda.core.future_cuda_require_runtime(live)
    need(
        live["source_commit"] == head
        and q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and program["decade"]["one_epoch_gate"] == scored.ten.evaluation()
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"],
        "CLOCK_GRAD_SCOPE",
    )
    parent, results, inputs, evidence, base = frozen(policy, live)
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_claim=parent["claim"],
        parent_final=parent["final_archive"],
        evidence=[ref(RUNTIME), *evidence],
        folds=results,
        years=[job.YEAR for job in pool.FOLDS],
        axes={k: v["axis"] for k, v in results.items()},
        inputs=inputs,
        output_root=str(ROOT),
        output_names=list(FILES),
        snapshot=base["snapshot"],
        execution=base["execution"],
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        cublas_workspace_config=":4096:8",
        expected_boot=read(q["host_observation"])["boot"],
        maximum_invocations=1,
        maximum_native_forwards=CALLS,
        optimizer_updates=0,
        selection=False,
        training_authorized=False,
        dev_scored=False,
        TEST_authorized=False,
    )


def schedule(issue, year):
    lo, hi = (pair.init.warm.cut_ns(k) for k in (year, year + 1))
    first = lo + (-(lo // DAY + 3) % 7) * DAY
    need(
        year in YEARS
        and lo <= issue[0] < issue[-1] < hi
        and (np.diff(issue) > 0).all()
        and first + ((CYCLES - 1) * 14 + 13) * DAY <= hi,
        "CLOCK_GRAD_AXIS",
    )
    last = None
    for i in range(CYCLES):
        at = first + i * 14 * DAY
        s, t, u, v = np.searchsorted(issue, [at, at + 6 * DAY, at + 7 * DAY, at + 13 * DAY])
        need(
            s < t <= u < v
            and issue[t - 1] + DAY < issue[u]
            and issue[v - 1] + DAY < hi
            and (last is None or last < issue[s]),
            "CLOCK_GRAD_EMBARGO",
        )
        last = issue[v - 1] + DAY
        yield slice(s, t), slice(u, v)


def capacity(issue, issued, di):
    week, lhs, rhs = clock.match(issue, issued, di)
    need(week[0] == week[-1], "CLOCK_GRAD_WEEK")
    size = len(issue)
    degree = np.bincount(np.r_[lhs, rhs], minlength=size)
    weight = 1.0 / np.maximum(degree[lhs], degree[rhs])
    share = np.bincount(np.r_[lhs, rhs], weights=np.tile(weight, 2), minlength=size)
    need((share <= 1 + 1e-12).all() and not share[~issued].any(), "CLOCK_GRAD_WEIGHT")
    return lhs, rhs, weight


def state(p, guard, fold, year, model):
    arm = fold["arms"]["recent"]
    origin = pair.pcfit.source(year)[0]
    item = read(arm["result"])["outputs"][origin.CHECKPOINT]
    data = a.load_named(p["inputs"][arm["key"] + "_final"], guard, tuple(item["array_headers"]))
    manifest = json.loads(data["manifest"].tobytes())
    names = manifest["owners"]["sequence"]
    step = arm["steps"]
    need(
        w.digest(data) == fold["weights"]["recent"]
        and manifest["cursor"] == step
        and manifest["contract"] == read(arm["plan"])["trajectory"],
        "CLOCK_GRAD_STATE",
    )
    theta, first, second = [], [], []
    for k in ("close_weight", "close_bias"):
        actual = getattr(model.readout, k).detach().cpu()
        name = "readout." + k
        slot = "sequence_adam_" + str(names.index(name)) + "_"
        need(
            names.count(name) == 1
            and data[slot + "step"].item() == step
            and np.array_equal(data["sequence_model_readout__" + k], actual.numpy()),
            "CLOCK_GRAD_OWNER",
        )
        for dest, src in (
            (theta, actual.numpy()),
            (first, data[slot + "exp_avg"]),
            (second, data[slot + "exp_avg_sq"]),
        ):
            need(
                src.shape == actual.shape and src.dtype == np.float32 and np.isfinite(src).all(),
                "CLOCK_GRAD_VIEW",
            )
            dest.append(torch.from_numpy(src).reshape(H, 3, -1)[AT])
    value, m, v = (torch.cat(vec, 1) for vec in (theta, first, second))
    need((v >= 0).all() and value.shape == (3, 129), "CLOCK_GRAD_MOMENTS")
    return value, m, v, step


@torch.enable_grad()
def gradients(x, prob, side, edges):
    """Differentiate at the actual forward scores. Perturbation starts at exactly zero."""
    left, right, weight = edges
    n = len(x)
    scale = n * H
    target = torch.as_tensor(side, dtype=torch.long)
    need(
        x.dtype == torch.float64
        and prob.shape == (n, 3)
        and np.isin(side, [-1, 0, 1, 2]).all()
        and np.isfinite(prob).all()
        and (prob > 0).all()
        and np.max(abs(prob.sum(1) - 1)) < 1e-12,
        "CLOCK_GRAD_INPUT",
    )
    delta = torch.zeros((3, x.shape[1]), dtype=x.dtype, requires_grad=True)
    logits = torch.from_numpy(prob).double().log() + x @ delta.T
    main = torch.nn.functional.cross_entropy(logits, target, ignore_index=-1, reduction="sum") / scale
    gap = logits[:, 1] - logits[:, 2]
    valid = (side[left] > 0) & (side[right] > 0) & (side[left] != side[right])
    i, j = left[valid], right[valid]
    up = np.where(side[i] == 1, i, j)
    down = np.where(side[i] == 2, i, j)
    weights = torch.from_numpy(weight[valid])
    margin = gap[up] - gap[down]
    extra = 2 * (weights * torch.nn.functional.softplus(-margin)).sum() / scale
    control = torch.autograd.grad(main, delta, retain_graph=True)[0]
    addition = torch.autograd.grad(extra, delta)[0]
    # Independent closed form, including support, degree and sign.
    y = target.numpy()
    error = (prob - np.eye(3)[np.maximum(y, 0)]) * (y >= 0)[:, None]
    wanted = error.T @ x.numpy() / scale
    g = 2 * weight[valid] / (1 + np.exp(margin.detach().numpy())) / scale
    force = np.bincount(down, weights=g, minlength=n) - np.bincount(up, weights=g, minlength=n)
    row = force @ x.numpy()
    exact = np.stack([np.zeros_like(row), row, -row])
    err = max(float(np.max(abs(wanted - control.numpy()))), float(np.max(abs(exact - addition.numpy()))))
    need(
        err < 1e-12
        and float(addition[:, -1].abs().max()) < 1e-12
        and not addition[0].any()
        and not np.any(force[y <= 0])
        and torch.equal(addition[1], -addition[2]),
        "CLOCK_GRAD_DERIVATIVE",
    )
    return (
        control,
        addition,
        dict(
            capacity=len(left),
            opposite=len(up),
            rows=int(np.count_nonzero(force)),
            effective_weight=float(weights.sum()),
            gradient_error=err,
        ),
    )


def effects(params, x, base, extra):
    theta, m, v, step = params
    need(
        all(torch.isfinite(g).all() and float(g.norm()) < w.CLIP for g in (base, base + extra)),
        "CLOCK_GRAD_HEAD_NORM",
    )

    def proposal(g):
        return adam.directions(theta, m, v, step, g.float())[-1]

    def change(delta):
        return (x @ (delta[1] - delta[2]).double()).numpy()

    control, trial = (proposal(g) for g in (base, base + extra))
    need(
        torch.equal(control[0], trial[0]) and torch.equal(control[:, -1], trial[:, -1]),
        "CLOCK_GRAD_DISJOINT",
    )
    return change(control), change(trial), change(-extra)


def transfer(data, x, params, year):
    issue = data["issue"]
    results, plans = [], []
    for cycle, (src, dst) in enumerate(schedule(issue, year)):
        edges = capacity(issue[src], data["issued"][src], data["context"][src, 0, 0])
        main, pair_grad, stats = gradients(x[src], data["probs"][src], data["side"][src], edges)
        need(
            stats["opposite"] and stats["effective_weight"] > 0 and float(pair_grad.norm()) > 0,
            "CLOCK_GRAD_CONTACT",
        )
        control, trial, direct = effects(params, x[dst], main, pair_grad)
        base = data["recent"][dst]
        side = data["side"][dst]
        valid = side > 0
        up = side[valid] == 1
        need(up.any() and (~up).any(), "CLOCK_GRAD_PROBE")

        def nll(z):
            return np.logaddexp(0.0, np.where(up, -z[valid], z[valid]))

        diff = nll(base + trial) - nll(base + control)
        records = {
            k: data[k][dst]
            for k in ("issue", "side", "issued", "history", "recent_prior", "pcontrast", "state")
        }
        results.append(
            dict(
                records,
                original=base,
                control=base + control,
                trial=base + trial,
                week=np.full(len(side), cycle, dtype=np.int64),
            )
        )
        plans.append(
            dict(
                stats,
                cycle=cycle,
                source_rows=int(src.stop - src.start),
                probe_rows=len(side),
                first_ns=int(issue[src.start]),
                last_mature_ns=int(issue[src.stop - 1]) + DAY,
                first_probe_ns=int(issue[dst.start]),
                last_probe_ns=int(issue[dst.stop - 1]),
                ordinary_norm=float(main.norm()),
                extra_norm=float(pair_grad.norm()),
                gradient_loss_derivative=float(((blocks.prob(base[valid]) - up) * direct[valid]).mean()),
                paired_minus_control_log_loss=float(diff.mean()),
                mean_gap_change=float((trial - control)[valid].mean()),
            )
        )
    return {k: np.concatenate([r[k] for r in results]) for k in results[0]}, plans


def losses(gap, up, ordered):
    nll = np.logaddexp(0.0, np.where(up, -gap, gap))
    return dict(
        up=float(nll[up].mean()),
        down=float(nll[~up].mean()),
        ordered=float(nll[ordered].mean()),
        separation=float(gap[up].mean() - gap[~up].mean()),
    )


def summary(d, wt):
    # Explicitly remap the two local displacements to the existing paired estimator.
    valid = d["side"] > 0
    x = previous.paired(dict(d, candidate=d["trial"], recent=d["control"]), valid, wt)
    for group in ("scores", "support"):
        values = x[group]
        values["trial"] = values.pop("candidate")
        values["control"] = values.pop("recent")
    up = d["side"][valid] == 1
    ordered = np.isin(d["state"][valid], [5, 6])
    x["scores"]["original"] = scored.score.binary(d["original"][valid], up)
    x["subsets"] = {k: losses(d[k][valid], up, ordered) for k in ("original", "control", "trial")}
    x.update(rows=len(valid), scheduled=int(d["issued"].sum()), ordered=int(ordered.sum()))
    need(
        up.any()
        and (~up).any()
        and ordered.any()
        and all(
            abs(
                (up.mean() * x["subsets"][k]["up"] + (1 - up.mean()) * x["subsets"][k]["down"])
                - x["scores"][k]["log_loss"]
            )
            < 1e-12
            for k in x["subsets"]
        ),
        "CLOCK_GRAD_LOSS",
    )
    return x


def verdict(pages):
    stops = []
    for year in pool.WINDOWS:
        p = pages[year]
        if not all(p["support"][k]["supported"] for k in ("control", "trial")):
            stops.append(year + "_support")
            continue
        for k in ("auc", "brier", "log_loss", "balanced", "abs_bias"):
            r = p["delta"][k]
            if r is None:
                stops.append(year + "_" + k + "_unknown")
                continue
            point = r["point"]
            bad = dict(
                auc=point <= 0,
                brier=point >= 0,
                log_loss=point >= 0,
                balanced=point < 0,
                abs_bias=point > 0,
            )
            if bad[k]:
                stops.append(year + "_" + k)
            if (
                year in ("2024", "pooled")
                and k in ("auc", "brier", "log_loss")
                and (r["lo"] <= 0 if k == "auc" else r["hi"] >= 0)
            ):
                stops.append(year + "_" + k + "_interval")
        for k in ("up", "down", "ordered"):
            if p["subsets"]["trial"][k] > p["subsets"]["control"][k]:
                stops.append(year + "_" + k)
    return dict(status="FAIL" if stops else "LOCAL_TRANSFER_ONLY", stops=stops)


def check_result(out, p):
    need(
        p["years"] == list(YEARS)
        and p["protocol"] == protocol()
        and p["maximum_native_forwards"] == out["native_forwards"] == CALLS
        and out["gradient_calls"] == 2 * CYCLES * len(YEARS)
        and set(out["outputs"]) == set(FILES)
        and len(out["months"]) == 36
        and out["decision"] == verdict(out["pages"])
        and out["model_weights_unchanged"]
        and out["predictions_identical"]
        and 0 < out["cuda_peak_reserved_bytes"] <= cuda.core.LARGER_VRAM_MAX
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "training_authorized",
                "dev_scored",
                "test_data_used",
                "selection",
                "scaling_authorized",
                "independent_confirmation",
                "economic_edge_proven",
            )
        ),
        "CLOCK_GRAD_RESULT",
    )
    for year, file in zip(YEARS, FILES, strict=True):
        key = str(year)
        cycles = out["cycles"][key]
        need(
            set(out["outputs"][file]["array_headers"]) == set(KEYS)
            and len(out["tails"][key]) == 5
            and len(cycles) == CYCLES
            and all(
                v["last_mature_ns"] < v["first_probe_ns"]
                and v["opposite"] > 0
                and v["gradient_error"] < 1e-12
                for v in cycles
            )
            and out["pages"][key]["rows"] == sum(v["probe_rows"] for v in cycles)
            and out["pages"][key]["scores"]["trial"]["n"]
            == sum(v["trial"]["n"] for k, v in out["months"].items() if k.startswith(key)),
            "CLOCK_GRAD_REPLAY",
        )
    return True


@torch.no_grad()
def measure(p, guard):
    need(
        p["protocol"] == protocol()
        and p["output_names"] == list(FILES)
        and p["years"] == list(YEARS)
        and p["expected_boot"] == h.current_live_boot(),
        "CLOCK_GRAD_SCOPE",
    )
    a.reset()
    provider = scored.check.load_provider(p, "archive", guard)
    models, axes, tails = {}, {}, {}
    for year in YEARS:
        key = str(year)
        fold = read(p["folds"][key]["plan"])
        rows, issue = scored.check.axis_rows(p["axes"][key], year, provider, False)
        need(pair.init.decade.year_axis(key, rows, issue) == p["axes"][key], "CLOCK_GRAD_CLOCK")
        tails[key] = scored.check.check_tails(provider, rows, issue)
        axes[key] = rows, issue, a.clock(issue)
        models[key] = pair.restore(fold, guard, provider, "recent")

    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=pair.init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    replayed, params = {}, {}
    calls = 0
    for key, (rows, issue, opened) in axes.items():
        model, before, prior = models.pop(key)
        fold = read(p["folds"][key]["plan"])
        params[key] = state(p, guard, fold, int(key), model)
        actual, n = level.unroll(model.to(device), provider, dict(source_rows=rows, issue_ns=issue), opened)
        need(
            actual["prior"][0] == prior
            and n == (len(rows) + a.B - 1) // a.B
            and actual["hidden"].shape == (len(rows), 128)
            and np.isfinite(actual["hidden"]).all(),
            "CLOCK_GRAD_FORWARD",
        )
        a.bookend(model, before)
        replayed[key] = actual
        calls += n
        del model, before
        print("frozen", key, n, flush=True)
    withheld = {v["file"] for v in p["folds"].values()}
    need(
        calls == CALLS
        and not guard["denied_attempts"]
        and not models
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state())
        and set(guard["physical_payload_opens"])
        == {v["path"] for k, v in p["inputs"].items() if k not in withheld},
        "CLOCK_GRAD_BEFORE_LABELS",
    )
    pages, months, cycles, outputs = {}, {}, {}, {}
    draws, pieces = [], []
    random = np.random.default_rng(blocks.SEED)
    for year, file in zip(YEARS, FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        old = a.load_named(p["inputs"][entry["file"]], guard, pair.KEYS)
        rows, issue, opened = axes[key]
        actual = replayed.pop(key)
        need(
            np.array_equal(rows, old["rows"])
            and np.array_equal(issue, old["issue"])
            and np.array_equal((opened[:, 0] & opened[:, AT]).numpy(), old["issued"])
            and np.all(old["recent_prior"] == actual["prior"][0])
            and all(
                np.array_equal(old["recent" + suffix], actual[k])
                for suffix, k in (("", "raw"), ("_first", "first"), ("_turn", "turn"))
            )
            and scored.tables(old, year) == read(entry["result"])["table"],
            "CLOCK_GRAD_EXACT",
        )
        data = dict(rows=rows, issue=issue, hidden=actual["hidden"], probs=actual["probs"])
        item = a.save(p, file, {k: np.ascontiguousarray(data[k]) for k in KEYS})
        back = a.load_named(item["arrays"], guard, KEYS)
        need(w.digest(back) == w.digest(data), "CLOCK_GRAD_READBACK")
        outputs[file] = item
        x = torch.from_numpy(np.column_stack((back["hidden"], np.ones(len(issue)))))
        theta = params[key][0].double()
        check = (x @ (theta[1] - theta[2])).numpy() + old["recent_prior"]
        prob = back["probs"]
        need(
            np.max(abs(check - old["recent"])) < 1e-5
            and np.allclose(np.log(prob[:, 1]) - np.log(prob[:, 2]), old["recent"], atol=1e-12, rtol=0),
            "CLOCK_GRAD_LOGIT",
        )
        d, cycles[key] = transfer(dict(old, probs=prob), x, params[key], year)
        wt = blocks.draws(CYCLES, random)
        pages[key] = summary(d, wt)
        draws.append(wt)
        pieces.append(dict(d, week=d["week"] + CYCLES * (year - YEARS[0])))
        for m, sl in w._issue_months(d["issue"], year).items():
            mask = d["side"][sl] > 0
            months[m] = {
                k: scored.score.binary(d[k][sl][mask], d["side"][sl][mask] == 1)
                for k in ("original", "control", "trial")
            }
    joint = {k: np.concatenate([v[k] for v in pieces]) for k in pieces[0]}
    pages["pooled"] = summary(joint, np.column_stack(draws))
    need(
        torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state())
        and h.current_live_boot() == p["expected_boot"],
        "CLOCK_GRAD_RNG",
    )
    out = dict(
        pages=pages,
        cycles=cycles,
        months=months,
        outputs=outputs,
        tails=tails,
        decision=verdict(pages),
        model_weights_unchanged=True,
        predictions_identical=True,
        native_forwards=calls,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        optimizer_updates=0,
        gradient_calls=2 * sum(len(v) for v in cycles.values()),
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
