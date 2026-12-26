"""One-shot, prior-TRAIN-only feature and conditional readout stages."""

import resource
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from gx1.audit import native_m5_hybrid_v1 as model
from gx1.audit import native_m5_hybrid_encoders_v1 as enc
from gx1.audit import native_m5_hybrid_run_v1 as route
from gx1.audit import native_m5_post_hit_clock_grad_v1 as clock

data, t, h, a, read, ref, need = (
    route.data,
    route.transformer,
    route.h,
    route.data.a,
    route.read,
    route.ref,
    route.need,
)
ORDER = (
    "hyinit",
    "hywarm",
    "hycold",
    "hyt1",
    "hys0",
    "hys",
    "hymr",
    "hyhydra",
    "hyr",
    "hyfixed",
    "hyconst",
    "hyregime",
    "hyreport",
)
METHODS = dict(
    hyt1="T1", hys0="S0", hys="S", hymr="MultiRocket", hyhydra="HYDRA", hyr="R"
)
ARMS = ("hyt1", "hys", "hyr")
FULL = ("hys",)
ZERO = ("hyinit", "hyfixed", "hyreport")
LINKS = dict(
    hyinit=(),
    hywarm=("hyinit",),
    hycold=("hywarm",),
    hyt1=("hycold",),
    hys0=("hycold", "hyinit"),
    hys=("hycold", "hyinit"),
    hymr=("hycold",),
    hyhydra=("hycold",),
    hyr=("hymr", "hyhydra"),
    hyfixed=ARMS,
    hyconst=ARMS,
    hyregime=ARMS,
    hyreport=(*METHODS, "hyfixed", "hyconst", "hyregime"),
)
COUNTS = {2022: (70590, 70881), 2023: (141736, 70684), 2024: (212420, 70943)}
SEED = 20261225


def filename(role, y):
    return f"{role.upper()}_{y}.npz"


def protocol(role):
    need(role in ORDER, "HYBRID_STAGE")
    return dict(
        role=role,
        methods=METHODS,
        dependencies=list(LINKS[role]),
        encoders=enc.recipe(),
        full_epoch=role in FULL,
        heads=list(model.HEADS),
        states=list(model.ORDER),
        readout=dict(
            ridge=model.RIDGE,
            gate_ridge=model.GATE_RIDGE,
            steps=model.MAX_STEPS,
            eps=model.EPS,
            start="zero",
            prior="Jeffreys, half count",
            supported="100 per side across 8 weeks each",
        ),
        axes={str(k): list(v) for k, v in COUNTS.items()},
        seed=SEED,
        test=False,
        dev=False,
        scaling=False,
    )


def pack(arrays):
    out = {}
    for k, v in arrays.items():
        need("__dot__" not in k and not k.startswith("utf__"), "HYBRID_NAME")
        key = k.replace(".", "__dot__")
        if v.dtype.kind == "U":
            key = "utf__" + key
            v = v.astype("S" + str(v.dtype.itemsize // 4))
        out[key] = v if v.ndim == 0 else np.ascontiguousarray(v)
    return out


def unpack(arrays):
    return {
        k.removeprefix("utf__").replace("__dot__", "."): (
            v.astype("U" + str(v.dtype.itemsize)) if k.startswith("utf__") else v
        )
        for k, v in arrays.items()
    }


def output(p, guard, y, arrays):
    filename_y = filename(p["role"], y)
    safe = pack(arrays)
    item = a.save(p, filename_y, safe)
    back = a.load_named(item["arrays"], guard, tuple(safe))
    need(enc.digest(safe) == enc.digest(back), "HYBRID_RELOAD")
    need(enc.digest(arrays) == enc.digest(unpack(back)), "HYBRID_LOGICAL_RELOAD")
    return item, unpack(back)


def origin(book, y):
    fit, later = model.clock(y, book["issue"], COUNTS[y])
    need(
        np.all(book["year"][later] == y)
        and np.all(book["year"][fit] < y)
        and book["day_mature_ns"][fit[-1]] < book["issue"][later[0]],
        "HYBRID_FOLD",
    )
    return fit, later


def prices(book):
    issue = np.r_[book["pre_issue"], book["issue"]]
    x = enc.channels(issue, np.vstack([book["pre_ohlc"], book["ohlc"]]))
    need(len(issue) == len(book["issue"]) + enc.LENGTH, "HYBRID_INPUTS")
    return issue, x


def forecast_arrays(raw, trained, score, book, ck):
    q, p = model.predict(raw, ck)
    return dict(
        q=q,
        p=p,
        rows=book["rows"][score],
        issue=book["issue"][score],
        last_fit_ns=np.full(len(q), book["issue"][trained[-1]], dtype=np.int64),
        base=np.broadcast_to(ck["prior"], q.shape).copy(),
    )


def compare_keys(book, indices, raw):
    need(
        all(np.array_equal(raw[k], book[k][indices]) for k in ("rows", "issue")),
        "HYBRID_JOIN",
    )


def prefix_matrices(p, guard, book, y, train, later):
    i = y - 2022
    arrays = []
    for key, idx in ((t.FILES[i], train), (clock.FILES[i], later)):
        v = a.load_named(p["inputs"][key], guard, t.KEYS)
        compare_keys(book, idx, v)
        need(
            v["hidden"].shape == (len(idx), 128) and np.isfinite(v["hidden"]).all(),
            "HYBRID_T_INPUT",
        )
        arrays.append(v["hidden"])
    return *arrays, v["probs"]


def read_previous(p, guard, role, y, book, fit, later):
    key = filename(role, y)
    v = unpack(a.load_named(p["inputs"][key], guard, p["headers"][key]))
    compare_keys(book, later, v)
    need(
        np.all(v["last_fit_ns"] == book["issue"][fit[-1]])
        and len(v["issue"]) == len(later),
        "HYBRID_PARENT_MODEL",
    )
    if "p" in v:
        need(
            np.allclose(model.law(v["q"]), v["p"], rtol=0, atol=model.EPS),
            "HYBRID_SEALED_LAW",
        )
    return v


def history(book, train, y, features):
    ns, x = features
    return enc.Prefix(
        x,
        ns,
        train + enc.LENGTH,
        int(np.datetime64(f"{y}-01-01", "ns").astype(np.int64)),
    )


def gradients(x, s):
    truth, mask = model.labels(s)
    z = torch.from_numpy(x.astype(float))
    w = torch.zeros(z.shape[1], 5, dtype=z.dtype, requires_grad=True)
    offset = torch.logit(torch.from_numpy(model.prior(s)))
    logits = z @ w + offset
    logits.retain_grad()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, torch.from_numpy(truth).double(), reduction="none"
    )
    value = (loss * torch.from_numpy(mask)).sum(0) / torch.from_numpy(mask.sum(0))
    value.sum().backward()
    need(
        np.array_equal(logits.grad.numpy() != 0, mask)
        and (w.grad.abs().sum(0) > 0).all().item(),
        "HYBRID_GRADIENT",
    )
    return dict(
        initial_loss=value.detach().tolist(),
        gradient=w.grad.norm(dim=0).tolist(),
        support=mask.sum(0).tolist(),
    )


def feature_stage(p, guard, book, features, y, fit, later):
    role = p["role"]
    prefix = history(book, fit, y, features)
    if role in ("hyinit", "hywarm", "hycold"):
        warm = None
        if role == "hycold":
            warm = read_previous(p, guard, "hywarm", y, book, fit, later)
        model_state = enc.ts_stage(
            prefix, dict(hyinit="INITIAL", hywarm="WARM", hycold="COLD")[role], warm
        )
        report = dict(
            updates=int(model_state["updates"]), initial=str(model_state["initial_sha"])
        )
        if role == "hyinit":
            hidden = enc.encode(model_state, features[1], fit + enc.LENGTH)
            report.update(gradients(hidden, book["state"][fit]))
            report["prior"] = model.prior(book["state"][fit]).tolist()
        if role == "hywarm":
            initial = read_previous(p, guard, "hyinit", y, book, fit, later)
            need(
                model_state["initial_sha"] == initial["initial_sha"],
                "HYBRID_WARM_START",
            )
        result = dict(
            **model_state,
            rows=book["rows"][later],
            issue=book["issue"][later],
            last_fit_ns=np.full(len(later), book["issue"][fit[-1]], np.int64),
        )
        return result, report
    start = time.perf_counter()
    extra = {}
    kind = METHODS[role]
    if role == "hyt1":
        tr, sc, extra["T0_close"] = prefix_matrices(p, guard, book, y, fit, later)
    elif role == "hyr":
        bank = [read_previous(p, guard, k, y, book, fit, later) for k in LINKS[role]]
        tr, sc = (np.column_stack([v[f] for v in bank]) for f in ("z_train", "z_score"))
        need(
            tr.shape == (len(fit), 128) and sc.shape == (len(later), 128),
            "HYBRID_ROCKET_SHAPE",
        )
    else:
        if role in ("hys0", "hys"):
            initial = read_previous(p, guard, "hyinit", y, book, fit, later)
            for k in ("issue", "rows", "last_fit_ns"):
                initial.pop(k)
        state = initial if kind == "S0" else enc.fit(prefix, kind)
        need(
            all(np.array_equal(state[k], v) for k, v in prefix.meta.items()),
            "HYBRID_FEATURE_CLOCK",
        )
        if role == "hys":
            need(
                state["initial_sha"] == initial["initial_sha"]
                and int(state["updates"]) == len(enc._batches(fit)),
                "HYBRID_TS_ORIGIN",
            )
        digest = enc.digest(state)
        tr = enc.encode(state, prefix.x, fit + enc.LENGTH)
        sc = enc.encode(
            state, features[1][: later[-1] + enc.LENGTH + 1], later + enc.LENGTH
        )
        need(digest == enc.digest(state), "HYBRID_FROZEN_ENCODER")
        extra.update({"encoder_" + k: v for k, v in state.items()})
        if role in ("hymr", "hyhydra"):
            extra.update(z_train=tr, z_score=sc)
    end = time.perf_counter()
    ck, traces = model.readout(tr, book["state"][fit], book["issue"][fit])
    frozen = enc.digest(ck)
    now = time.perf_counter()
    forecasts = forecast_arrays(sc, fit, later, book, ck)
    elapsed = time.perf_counter() - now
    need(enc.digest(ck) == frozen, "HYBRID_FROZEN_READOUT")
    extra.update({"readout_" + k: v for k, v in ck.items()})
    return dict(**forecasts, **extra), dict(
        trace=traces,
        readout_sha256=frozen,
        width=sc.shape[1],
        transform_seconds=end - start,
        readout_seconds=now - end,
        prediction_us=1e6 * elapsed / len(sc),
        updates=sum(v.get("steps", 0) for v in traces.values())
        + int(extra.get("encoder_updates", 0)),
    )


def forecast_stack(p, guard, book):
    samples = []
    for y in COUNTS:
        fit, later = origin(book, y)
        rows = [read_previous(p, guard, k, y, book, fit, later) for k in ARMS]
        need(
            all(np.array_equal(v["base"], rows[0]["base"]) for v in rows),
            "HYBRID_SAME_PRIOR",
        )
        samples.append(
            (
                np.stack([v["p"] for v in rows], axis=1),
                np.column_stack([v["last_fit_ns"] for v in rows]),
                rows[0]["base"],
            )
        )
    return tuple(np.concatenate(v) for v in zip(*samples, strict=True))


def fuse(role, book, stack, y):
    ps, trained, base = stack
    score = np.flatnonzero(book["year"] >= 2022)
    times = book["issue"][score]
    here = book["year"][score] == y
    cut = int(np.datetime64(f"{y}-01-01", "ns").astype(np.int64))
    history = times < cut - model.DAY
    rows = score[here]
    out = dict(
        rows=book["rows"][rows],
        issue=times[here],
        last_fit_ns=trained[here, 0],
        component_fit_ns=trained[here],
        base=base[here],
    )
    rep = dict(updates=0)
    if role == "hyfixed":
        for label, ix in (("TS", [0, 1]), ("TR", [0, 2]), ("SR", [1, 2])):
            p = ps[here][:, ix].mean(1)
            out[label + "_p"] = p
            out[label + "_q"], out[label + "_reserve"] = model.condition(p, out["base"])
    if y == 2022 or role == "hyfixed":
        wt = np.full((len(rows), 3), 1 / 3)
    else:
        idx = score[history]
        need(book["regime_known"][np.r_[idx, rows]].all(), "HYBRID_REGIME_HISTORY")
        reg = book["regime"]
        ck, trace = model.gate_fit(
            ps[history],
            reg[idx],
            book["state"][idx],
            times[history],
            trained[history],
            y,
            role == "hyregime",
        )
        wt = model.weights(ck, reg[rows])
        rep.update(trace=trace, updates=trace["steps"])
        out.update({"gate_" + k: v for k, v in ck.items()})
    p = model.combine(ps[here], wt)
    q, rare = model.condition(p, out["base"])
    need(np.allclose(p, model.law(q), rtol=0, atol=model.EPS), "HYBRID_POOL_LAW")
    out.update(weights=wt, q=q, p=p, reserve=rare)
    rep.update(mean=wt.mean(0).tolist(), reserved=rare.sum(0).tolist())
    return out, rep


def materialize(p, guard):
    role = p["role"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    book = a.load_named(p["inputs"][data.FILE], guard, data.KEYS)
    need(
        np.array_equal(model.labels(book["state"])[1], book["mask"])
        and book["regime_known"].all(),
        "HYBRID_LEDGER",
    )
    if role == "hyreport":
        from gx1.audit import native_m5_hybrid_comparison_v1 as compare

        return compare.evaluate(p, guard, book)
    mixing = role in ("hyfixed", "hyconst", "hyregime")
    feats = None if mixing else prices(book)
    stack = forecast_stack(p, guard, book) if mixing else None
    outputs, years = {}, {}
    for y in COUNTS:
        start = time.perf_counter()
        fit, later = origin(book, y)
        if mixing:
            arrays, row = fuse(role, book, stack, y)
        else:
            arrays, row = feature_stage(p, guard, book, feats, y, fit, later)
        item, loaded = output(p, guard, y, arrays)
        if role in METHODS:
            ck = {
                k.removeprefix("readout_"): v
                for k, v in loaded.items()
                if k.startswith("readout_")
            }
            need(enc.digest(ck) == row["readout_sha256"], "HYBRID_READOUT_RELOAD")
        compare_keys(book, later, loaded)
        elapsed = time.perf_counter() - start
        row.update(
            seconds=elapsed,
            train=len(fit),
            issued=len(later),
            fit_last_ns=int(book["issue"][fit[-1]]),
            mature_ns=int(book["day_mature_ns"][fit[-1]]),
            first_ns=int(book["issue"][later[0]]),
            last_ns=int(book["issue"][later[-1]]),
            bytes=sum(v.nbytes for v in arrays.values()),
        )
        years[str(y)] = row
        outputs[filename(role, y)] = item
        print(role, y, len(fit), len(later), elapsed, flush=True)
    return dict(
        outputs=outputs,
        years=years,
        decision=dict(status="FROZEN_ONLY"),
        optimizer_updates=sum(v["updates"] for v in years.values()),
    )


def measure(p, guard):
    need(
        p["protocol"] == protocol(p["role"])
        and not any(
            p[k]
            for k in (
                "selection",
                "TEST_authorized",
                "dev_scored",
                "scaling_authorized",
            )
        ),
        "HYBRID_BOUND",
    )
    with threadpool_limits(1, "blas"):
        out = materialize(p, guard)
    need(
        set(out["outputs"]) == set(p["output_names"])
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()}
        | {str(h.EVIDENCE / p["name"] / k) for k in p["output_names"]},
        "HYBRID_ALL_INPUTS",
    )
    need(
        h.current_live_boot() == p["expected_boot"] and not guard["denied_attempts"],
        "HYBRID_BOOKEND",
    )
    return dict(
        out,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        updates_per_arm=p["updates_per_arm"],
        role=p["role"],
        native_forwards=0,
        selection=False,
        dev_scored=False,
        dev_fit=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )


def declared(role):
    return {y: filename(role, y) for y in COUNTS} if role != "hyreport" else {}


def parent_lane(policy, name):
    node = policy["current_work"]["direction_low_adverse_work"]
    lane = node[name.lower()]
    closed = clock.scored.check.closed(policy, name, lane["terminal"])
    route.diag.context.archive_verified(
        closed["final_archive"], closed["plan"], "FINAL", name=name
    )
    return closed


def bindings(policy, role):
    refs, inputs, headers = [], {}, {}
    from gx1.audit import native_m5_h1_linear_host_v1 as boot

    def source(name):
        lane = parent_lane(policy, name)
        out = read(lane["result"])
        need(
            out["plan"] == lane["plan"]
            and out["claim"] == lane["claim"]
            and out["source_unchanged"]
            and not out["test_data_used"]
            and not out["dev_scored"],
            "HYBRID_REUSE",
        )
        refs.extend(lane[k] for k in ("plan", "terminal", "result", "final_archive"))
        return out

    def include(out, key):
        item = out["outputs"][key]
        inputs[key] = item["arrays"]
        headers[key] = list(item["array_headers"])

    ledger = source(route.DATA)
    need(
        ledger["decision"]["status"] == "TARGET_ONLY"
        and ledger["audit"]["pooled"]["support"]
        == dict(A=203187, J=83123, U=82796, Rup=41227, Rdown=41569)
        and ledger["audit"]["context"]["regime_missing"] == [0] * 4,
        "HYBRID_TAPE",
    )
    include(ledger, data.FILE)
    for prior in LINKS[role]:
        out = source(boot.HYBRID[prior])
        need(
            out["role"] == prior
            and read(out["plan"])["protocol"] == protocol(prior)
            and out["decision"]["status"] == "FROZEN_ONLY",
            "HYBRID_LINEAGE",
        )
        if prior == "hycold":
            continue
        for key in declared(prior).values():
            include(out, key)
    if role == "hyt1":
        out = source(route.T)
        need(
            t.check_result(out, read(out["plan"]))
            and out["decision"]["status"] == "FROZEN_PREFIX_ONLY",
            "HYBRID_T_QUALIFIED",
        )
        for file in t.FILES:
            include(out, file)
        original = source(clock.NAME)
        need(original["plan"] == read(t.REFERENCE)["plan"], "HYBRID_ORIGINAL")
        for file in clock.FILES:
            include(original, file)
    if role == "hyreport":
        from gx1.audit import native_m5_hybrid_comparison_v1 as compare

        compare.bind(source, include, inputs, headers, refs)
    need(len(inputs) == len({v["path"] for v in inputs.values()}), "HYBRID_DUPLICATE")
    return dict(
        evidence=refs,
        inputs=inputs,
        headers=headers,
        output_names=list(declared(role).values()),
    )


def budget(role):
    if role in ("hyinit", "hyfixed", "hyreport"):
        return 0
    if role in ("hywarm", "hycold"):
        return 6 if role == "hywarm" else 3
    if role in ("hyconst", "hyregime"):
        return 2 * model.MAX_STEPS
    return 15 * model.MAX_STEPS + (
        sum((n + 31) // 32 for n, _ in COUNTS.values()) if role == "hys" else 0
    )


def make(role):
    from gx1.audit import native_m5_first_passage_training_run_v1 as run
    from gx1.audit import native_m5_h1_linear_host_v1 as boot

    owner = None
    if role in boot.MATCHED:
        from gx1.audit import native_m5_hybrid_matched_v1 as owner
    if role in boot.FAIR:
        from gx1.audit import native_m5_hybrid_fair_v1 as owner
    if role in boot.VOL:
        from gx1.audit import native_m5_volatility_v1 as owner
    name = (boot.VOL if role in boot.VOL else boot.FAIR if role in boot.FAIR else boot.MATCHED if owner else boot.HYBRID)[role]
    study = owner.DOC if owner else route.DOC
    recipe = owner.protocol(role) if owner else protocol(role)
    qref = ref(route.side(name, "SOURCE_QUALIFICATION"))
    q, policy = read(qref), read(ref(h.POLICY))
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    bound = goal["direction_program"]["volatility_v1" if role in boot.VOL else "hybrid_fair_v1" if role in boot.FAIR else "hybrid_matched_v1" if owner else "hybrid_v1"]
    head = q["source_commit"]
    h.head_clear(head)
    parent = q["parent"]
    stop = q["stopped"] if role in ("fxaudit", "fxinit", "fxprobe") else None
    need(
        q["name"] == name
        and q["protocol"] == recipe == bound["protocols"][name]
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["study"] == ref(study) == bound["study"]
        and qref == bound["qualification"][name]
        and not bound["scale_authority"]
        and (stop or parent)
        == work["latest_terminal"]
        == work["direction_low_adverse_work"]["latest_terminal"]
        and goal["automatic_offline"]["train_on_train"]
        and not goal["direction_program"]["launch_authority"],
        "HYBRID_QUALIFICATION",
    )
    previous = parent_lane(policy, q["parent_name"])
    need(parent == previous["terminal"], "HYBRID_PREVIOUS")
    ctx = boot.passage_boot(name)
    post = ref(ctx.post_path)
    proof = boot.require_current_boot(
        post, source_commit=head, source_qualification=qref, context=ctx
    )
    rt = ref(route.side(name, "RUNTIME"))
    live = read(rt)
    run.cuda.core.future_cuda_require_runtime(live)
    need(
        live["source_commit"] == head
        and all(
            live[k] == proof["after"][k]
            for k in ("wsl_boot_id", "physical_windows_boot_id")
        ),
        "HYBRID_BOOT",
    )
    spec = owner.bindings(policy, role) if owner else bindings(policy, role)
    if stop:
        stopped_name = dict(fxaudit=boot.FAIR_AUDIT_STOP, fxinit=boot.FAIR_INIT_STOP,
                            fxprobe=boot.FAIR_PROBE_STOP)[role]
        prior = policy[stopped_name.lower()]
        need(prior == work["direction_low_adverse_work"][stopped_name.lower()]
             and prior["state"] == "FAILED_CONSUMED" and prior["terminal"] == stop
             and prior["plan"] == read(stop)["plan"] and prior["claim"] == read(stop)["claim"]
             and prior["result"] is None and ctx.previous_terminal == stop, "FAIR_STOP_ARCHIVE")
        archive, label = ("final_archive", "FINAL") if role != "fxinit" else ("guard_stop_archive", "GUARD_STOP_FINAL")
        if role == "fxprobe":
            old = read(prior["plan"])
            need(old["protocol"] == recipe and old["execution"]["guard_limits"] == run.limits(role)
                 and all(old[k] == spec[k] for k in ("inputs", "output_names", "headers", "folds",
                     "maximum_native_forwards", "maximum_gradient_calls")), "FXPROBE_UNCHANGED")
        if role == "fxinit":
            old = read(prior["plan"])
            need(prior["guard_stop"] == stop and old["protocol"] == recipe
                 and old["execution"]["guard_limits"] == run.limits(role)
                 and all(old[k] == spec[k] for k in ("inputs", "output_names", "headers")), "FXINIT_UNCHANGED")
        route.diag.context.archive_verified(prior[archive], prior["plan"], label, name=stopped_name)
        spec["evidence"].extend(prior[k] for k in ("terminal", "plan", "claim", archive))
    spec["evidence"].extend(
        [
            q["study"],
            parent,
            previous["plan"],
            previous["result"],
            previous["final_archive"],
        ]
    )
    spec["evidence"] = list({item["path"]: item for item in spec["evidence"]}.values())
    return dict(
        spec,
        role=role,
        name=name,
        source_commit=head,
        qualification=qref,
        previous_terminal=stop or parent,
        previous_result=previous["result"],
        parent_final=previous["final_archive"],
        expected_boot=proof["after"],
        reboot=post,
        runtime=rt,
        metadata=dict(runtime=live),
        output_root=str(h.EVIDENCE / name),
        protocol=recipe,
        updates_per_arm=owner.budget(role) if owner else budget(role),
        full_epoch=role in (owner.FULL if owner else FULL),
        maximum_invocations=1,
        execution=dict(
            guard_limits=run.limits(role),
            memory="20G",
            swap="512M",
            job_class="trainer",
        ),
        TEST_authorized=False,
        selection=False,
        dev_scored=False,
        scaling_authorized=False,
    )


def valid_updates(role, out):
    n = out["optimizer_updates"]
    if role in ZERO + ("hywarm", "hycold"):
        return n == budget(role)
    if role not in ORDER or not (0 < n <= budget(role)):
        return False
    annual = out["years"]
    if set(annual) != set(map(str, COUNTS)):
        return False

    def valid(v):
        return (
            0 < v.get("steps", 0) <= model.MAX_STEPS
            and v["initial_gradient"] > 0
            and v["final"] < v["initial"]
            and v["max_gradient"] < 1e-5
        )

    for y, (size, _) in COUNTS.items():
        row = annual[str(y)]
        if role in METHODS:
            trace = row["trace"]
            active = [proof for proof in trace.values() if not proof["reserve"]]
            steps = sum(v["steps"] for v in active)
            if role == "hys":
                steps += (size + enc.TRAIN_BATCH - 1) // enc.TRAIN_BATCH
            if (
                set(trace) != set(model.HEADS)
                or not all(valid(v) for v in active)
                or row["updates"] != steps
            ):
                return False
        elif y == 2022:
            if row["updates"] != 0:
                return False
        elif not valid(row["trace"]) or row["updates"] != row["trace"]["steps"]:
            return False
    return n == sum(row["updates"] for row in annual.values())
