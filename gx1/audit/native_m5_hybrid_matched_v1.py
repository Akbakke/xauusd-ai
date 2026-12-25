"""Prospective, single-change comparisons on the frozen 2022–24 TRAIN tape."""

import resource
import time

import numpy as np
import torch
from scipy.special import expit
from threadpoolctl import threadpool_limits

from gx1.audit import native_m5_h1_linear_host_v1 as boot
from gx1.audit import native_m5_hybrid_experiment_v1 as ex
from gx1.audit import native_m5_hybrid_check_v1 as control
from gx1.audit import native_m5_hybrid_comparison_v1 as old
from gx1.audit import native_m5_hybrid_compression_v1 as compression
from gx1.audit import native_m5_hybrid_matched_scores_v1 as scores

m, enc, need, read, h = ex.model, ex.enc, ex.need, ex.read, ex.h
DOC = h.REPO / "docs/NATIVE_M5_HYBRID_MATCHED_V1.md"
PARENT_SHA = "db71b84a0d0432c1be55fc08d0043fc0d55d0f228dbea18e940421d15d6057a1"
FULL = ("mxend", "mxlong", "mxtwo")
MECH = ("mxinit", "mxwarm", "mxcold")
BANKS = {"mxmr": "hymr", "mxhd": "hyhydra"}
TWO = ("mxlong", "mxtwo")
PAIRS = (
    ("mxend", "hys"),
    ("mxpool", "hys"),
    ("mxlong", "hys"),
    ("mxtwo", "mxlong"),
    ("mxtwo", "mxend"),
    ("mxmr", "hymr"),
    ("mxhd", "hyhydra"),
    ("mxgate", "hyregime"),
    ("mxgate", "hyconst"),
    ("mxbias", "hyt1"),
)
REPORT = tuple(dict.fromkeys([*sum(PAIRS, ()), "hyr", "hys0"]))
LINKS = dict(
    mxinit=("hyinit",),
    mxwarm=("mxinit",),
    mxcold=("mxwarm",),
    mxend=("mxinit",),
    mxpool=("hys",),
    mxlong=("hys",),
    mxtwo=("mxend",),
    mxmr=("hymr",),
    mxhd=("hyhydra",),
    mxgate=ex.ARMS,
    mxbias=("hyt1",),
    mxscore=REPORT,
)
GATE_LEVELS = ("sideways", "transition", "up", "down")
VOL = ("low", "normal", "high")


def budget(role):
    if role in (*MECH, "mxscore"):
        return dict(mxinit=0, mxwarm=6, mxcold=3, mxscore=0)[role]
    if role in ("mxgate", "mxbias"):
        return (2 if role == "mxgate" else 3) * m.MAX_STEPS
    n = sum((n + enc.TRAIN_BATCH - 1) // enc.TRAIN_BATCH for n, _ in ex.COUNTS.values())
    return 15 * m.MAX_STEPS + (n * (1 + int(role in TWO)) if role in FULL else 0)


def protocol(role):
    need(role in boot.MATCHED and tuple(boot.MATCHED) == tuple(LINKS), "MX_SCOPE")
    return dict(
        role=role,
        parent_sha=PARENT_SHA,
        reference_sha=control.REPORT_SHA,
        inputs=list(LINKS[role]),
        comparison=[list(x) for x in PAIRS],
        endpoint=enc.endpoint_recipe(),
        encoders=enc.recipe(),
        compression=compression.recipe(),
        axes={str(y): list(v) for y, v in ex.COUNTS.items()},
        ts_epochs=2 if role in TWO else int(role == "mxend"),
        anchored=role in (*MECH, "mxend", "mxtwo"),
        pool="mean of maxima on last 1, 12, 96 encoded points of v1 S",
        gate="Replace four continuous coordinates by 12 one-hot cells. Same softmax, ridge and past out-of-fold scores.",
        regime=dict(
            order=list(GATE_LEVELS),
            efficiency=[0.25, 0.5],
            atr_ratio=[0.8, 1.25],
            vol=list(VOL),
        ),
        bias="Only free U intercept on v1 T1. Same frozen hidden, normalization, prior logit, labels, ridge on slopes and solver.",
        readout=ex.protocol("hyt1")["readout"],
        inference=scores.protocol(),
        max_updates=budget(role),
        real_trading=False,
        dev=False,
        TEST=False,
        selection=False,
    )


def bindings(policy, role):
    g = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    bound = g["direction_program"]["hybrid_matched_v1"]
    need(
        not bound["DEV_authorized"]
        and not bound["TEST_authorized"]
        and not bound["scale_authority"]
        and bound["parent"]["sha256"] == PARENT_SHA
        and g["direction_program"]["hybrid_v1"]["verdict"] == "AVVIST",
        "MX_FROZEN",
    )
    refs, inputs, headers = [], {}, {}

    def source(name):
        lane = ex.parent_lane(policy, name)
        r = read(lane["result"])
        need(
            r["claim"] == lane["claim"]
            and r["plan"] == lane["plan"]
            and r["source_unchanged"]
            and not r["dev_scored"]
            and not r["test_data_used"]
            and not r["scaling_authorized"],
            "MX_SOURCE:" + name,
        )
        refs.extend(lane[k] for k in ("plan", "terminal", "result", "final_archive"))
        return r

    def add(r, k):
        item = r["outputs"][k]
        inputs[k] = item["arrays"]
        headers[k] = list(item["array_headers"])

    check = source(boot.MATCHED_PARENT)
    need(
        read(bound["parent"])["result"] == policy[boot.MATCHED_PARENT.lower()]["result"]
        and check["decision"] == dict(status="VERIFIED", candidate_status="AVVIST")
        and read(check["plan"])["report"]["sha256"] == control.REPORT_SHA,
        "MX_HISTORY",
    )
    ledger = source(ex.route.DATA)
    need(
        ledger["audit"]["pooled"]["support"]
        == dict(A=203187, J=83123, U=82796, Rup=41227, Rdown=41569),
        "MX_LEDGER",
    )
    add(ledger, ex.data.FILE)
    if role in FULL:
        mechanics = source(boot.MATCHED["mxcold"])
        need(
            mechanics["optimizer_updates"] == 3
            and mechanics["decision"]["status"] == "FROZEN_ONLY"
            and read(mechanics["plan"])["protocol"] == protocol("mxcold"),
            "MX_COLD",
        )
    for key in LINKS[role]:
        name = (boot.MATCHED if key in boot.MATCHED else boot.HYBRID)[key]
        result = source(name)
        need(
            result["decision"]["status"] == "FROZEN_ONLY"
            and result["role"] == key
            and read(result["plan"])["protocol"]
            == (protocol(key) if key in boot.MATCHED else ex.protocol(key)),
            "MX_PARENT:" + key,
        )
        for year in ex.COUNTS:
            add(result, ex.filename(key, year))
    if role == "mxbias":
        for name, files in ((ex.route.T, ex.t.FILES), (ex.clock.NAME, ex.clock.FILES)):
            parent = source(name)
            for k in files:
                add(parent, k)
    if role == "mxscore":
        for owner in old.pool.FOLDS:
            bank = source(owner.NAME)
            need(owner.check_result(bank, read(bank["plan"])), "MX_FOLD")
            add(bank, owner.FILES[0])
    need(len(inputs) == len({v["path"] for v in inputs.values()}), "MX_ALIASES")
    return dict(
        inputs=inputs,
        headers=headers,
        evidence=refs,
        output_names=[] if role == "mxscore" else list(ex.declared(role).values()),
    )


def extract(row, part):
    return {k.removeprefix(part): v for k, v in row.items() if k.startswith(part)}


def cells(reg):
    v, eff, sign, _ = reg.T
    need(np.isfinite(reg).all() and not np.any((eff >= 0.5) & (sign == 0)), "MX_REGIME")
    trend = np.select([eff < 0.25, eff < 0.5, sign > 0], [0, 1, 2], default=3)
    vol = np.select([v < np.log(0.8), v > np.log(1.25)], [0, 2], default=1)
    return np.eye(12)[trend * 3 + vol]


def anchored_evidence(state):
    fields = {
        k: v.tolist()
        for k, v in state.items()
        if k.startswith("endpoint_")
        or k
        in (
            "epoch_loss",
            "first_sha",
            "examples",
            "average_loss",
            "first_gradient",
            "parameters",
            "initial_sha",
        )
    }
    direct = state["endpoint_direct"]
    visible = state["endpoint_visible"]
    live = state["endpoint_input_grad"]
    hidden = state["endpoint_hidden_grad"]
    need(
        direct.shape == (12,)
        and (live <= visible).all()
        and np.all(hidden <= direct[None, :])
        and state["endpoint_original_direct"][-1] == 0,
        "MX_ENDPOINT_COUNTS",
    )
    if bool(state["endpoint_anchored"]):
        need(
            (direct == state["examples"]).all()
            and (hidden > 0).all()
            and (live > 0).all(),
            "MX_ENDPOINT_CONTACT",
        )
    else:
        need(
            np.array_equal(direct, state["endpoint_original_direct"])
            and np.all(hidden[:, -1] == 0),
            "MX_ORIGINAL",
        )
    return fields


@torch.inference_mode()
def recent(state, x, idx):
    net = enc._initial().eval().requires_grad_(False)
    enc._restore(state, net)
    original = []
    multi = []
    for ids in enc._chunks(idx):
        z = net(enc._batch(x, ids))
        full = z.amax(1)
        original.append(full.numpy())
        multi.append(((full + z[:, -12:].amax(1) + z[:, -1]) / 3).numpy())
    return np.concatenate(multi), np.concatenate(original)


def objective(beta, design, truth, offset):
    # Unpenalized scalar at the end. The same fixed prior logit and slope penalty remain.
    loss, grad = m.binary_objective(beta[:-1], design, truth, offset + beta[-1])
    raw = design @ beta[:-1] + offset + beta[-1]
    return loss, np.r_[grad, (expit(raw) - truth).mean()]


def intercept(x, state, frozen):
    y, use = m.labels(state)
    keep = use[:, 2]
    a = (x[keep] - frozen["mu"]) / frozen["sd"]
    b = y[keep, 2]
    off = frozen["offset"][2]
    base = np.zeros(a.shape[1] + 1)
    solution, proof = m.solve(lambda v: objective(v, a, b, off), base)
    ck = {k: v.copy() for k, v in frozen.items()}
    ck["beta"][:, 2] = solution[:-1]
    ck["offset"][2] += solution[-1]

    def mean(v):
        return float(expit(a @ v["beta"][:, 2] + v["offset"][2]).mean())

    proof.update(
        delta=float(solution[-1]),
        prior_logit=float(off),
        train_up=float(b.mean()),
        control_train_mean=mean(frozen),
        trial_train_mean=mean(ck),
        n=len(b),
    )
    need(abs(proof["trial_train_mean"] - proof["train_up"]) < 1e-5, "MX_INTERCEPT")
    return ck, proof


def _clock(book, fit, later):
    return dict(
        rows=book["rows"][later],
        issue=book["issue"][later],
        last_fit_ns=np.full(len(later), book["issue"][fit[-1]], np.int64),
    )


def step(p, guard, book, features, y, fit, later):
    role = p["role"]

    def previous(k):
        return ex.read_previous(p, guard, k, y, book, fit, later)

    row = {}
    extra = {}
    updates = 0
    if role == "mxbias":
        control_t = previous("hyt1")
        tr, sc, _ = ex.prefix_matrices(p, guard, book, y, fit, later)
        ref = extract(control_t, "readout_")
        need(
            np.array_equal(m.predict(sc, ref)[0], control_t["q"])
            and all(
                np.array_equal(r, ref[k])
                for k, r in zip(("mu", "sd"), m.standardized(tr), strict=True)
            ),
            "MX_T_REPLAY",
        )
        ck, trace = intercept(tr, book["state"][fit], ref)
        out = ex.forecast_arrays(sc, fit, later, book, ck)
        need(
            np.array_equal(out["q"][:, [0, 1, 3, 4]], control_t["q"][:, [0, 1, 3, 4]]),
            "MX_T_INVARIANT",
        )
        out.update({"readout_" + k: v for k, v in ck.items()})
        return out, dict(
            updates=trace["steps"], trace=trace, readout_sha256=enc.digest(ck)
        )
    prefix = ex.history(book, fit, y, features)
    if role in MECH:
        stage = dict(mxinit="INITIAL", mxwarm="WARM", mxcold="COLD")[role]
        base = previous(LINKS[role][0])
        state = enc.ts_stage(
            prefix, stage, base if role == "mxcold" else None, endpoint=True
        )
        need(state["initial_sha"] == base["initial_sha"], "MX_INITIAL")
        if role == "mxinit":
            need(all(np.array_equal(base[k], v) for k, v in state.items()), "MX_S0")
            hidden = enc.encode(state, prefix.x, prefix.idx)
            row.update(ex.gradients(hidden, book["state"][fit]))
        else:
            row.update(anchored_evidence(state))
        row.update(updates=int(state["updates"]), initial=str(state["initial_sha"]))
        return dict(state, **_clock(book, fit, later)), row

    xs = features[1][: later[-1] + enc.LENGTH + 1]
    ix = later + enc.LENGTH
    parent = previous(LINKS[role][0])
    start = time.monotonic()
    if role in FULL:
        epochs = 2 if role in TWO else 1
        state = enc.ts_stage(
            prefix,
            "FIT",
            endpoint=role != "mxlong",
            epochs=epochs,
            first_fit=extract(parent, "encoder_") if epochs == 2 else None,
        )
        updates = int(state["updates"])
        need(
            updates == epochs * len(enc._batches(fit))
            and state["initial_sha"]
            == parent[("encoder_" if epochs == 2 else "") + "initial_sha"],
            "MX_S_START",
        )
        row.update(anchored_evidence(state))
        digest = enc.digest(state)
        tr = enc.encode(state, prefix.x, prefix.idx)
        sc = enc.encode(state, xs, ix)
        need(digest == enc.digest(state), "MX_S_FROZEN")
        extra.update({"encoder_" + k: v for k, v in state.items()})
        row["encoder_sha256"] = digest
    elif role == "mxpool":
        state = extract(parent, "encoder_")
        need(
            all(np.array_equal(v, state[k]) for k, v in prefix.meta.items()),
            "MX_POOL_CLOCK",
        )
        ref = extract(parent, "readout_")
        tr, original = recent(state, prefix.x, prefix.idx)
        sc, original_score = recent(state, xs, ix)
        need(
            all(
                np.array_equal(v, ref[k])
                for k, v in zip(("mu", "sd"), m.standardized(original), strict=True)
            )
            and np.array_equal(m.predict(original_score, ref)[0], parent["q"]),
            "MX_POOL_CONTROL",
        )
        row["encoder_sha256"] = enc.digest(state)
    else:
        need(role in BANKS, "MX_BANK")
        state = extract(parent, "encoder_")
        ref = extract(parent, "readout_")
        need(
            np.array_equal(m.predict(parent["z_score"], ref)[0], parent["q"]),
            "MX_BANK_CONTROL",
        )
        tr, sc, projector, evidence = compression.fit_project(
            state, prefix, xs, ix, parent["z_train"], parent["z_score"]
        )
        row["compression"] = evidence
        extra.update({"pca_" + k: v for k, v in projector.items()})
    now = time.monotonic()
    row["initial"] = ex.gradients(tr, book["state"][fit])
    ck, traces = m.readout(tr, book["state"][fit], book["issue"][fit])
    cast = time.monotonic()
    out = ex.forecast_arrays(sc, fit, later, book, ck)
    row.update(
        trace=traces,
        readout_sha256=enc.digest(ck),
        width=sc.shape[1],
        transform_seconds=now - start,
        fit_seconds=cast - now,
        prediction_us=1e6 * (time.monotonic() - cast) / len(sc),
        updates=updates + sum(v.get("steps", 0) for v in traces.values()),
    )
    out.update({"readout_" + k: v for k, v in ck.items()})
    out.update(extra)
    if role in FULL or role == "mxpool":
        row["intervention"] = sensitivity(state, ck, xs, ix, role == "mxpool", sc)
    else:
        test = compression.project(state, projector, xs, ix[: enc.BATCH])
        need(np.allclose(test, sc[: len(test)], rtol=2e-5, atol=2e-5), "MX_PCA_REPLAY")
    return out, row


@torch.inference_mode()
def sensitivity(state, ck, x, ix, pool, sc):
    # A fixed 64-issue diagnostic. Substitute a real earlier candle, never a future value.
    pos = np.linspace(0, len(ix) - 1, enc.BATCH, dtype=int)
    ids = ix[pos]

    net = enc._initial().eval().requires_grad_(False)
    enc._restore(state, net)
    batch = enc._batch(x, ids)

    def emit(data):
        z = net(data)
        full = z.amax(1)
        return ((full + z[:, -12:].amax(1) + z[:, -1]) / 3 if pool else full).numpy()

    control_z = emit(batch)
    need(np.allclose(control_z, sc[pos], rtol=2e-5, atol=2e-5), "MX_S_REPLAY")
    original = m.predict(control_z, ck)[0]
    result = {}
    for lag in (0, 1, 5, 11):
        v = batch.clone()
        v[:, -1 - lag, :7] = batch[:, -13 - lag, :7]
        z = emit(v)
        diff = np.abs(m.predict(z, ck)[0] - original)
        result[str(lag)] = dict(
            representation=int(np.any(z != control_z, axis=1).sum()),
            direction=int((diff[:, 2] > 1e-12).sum()),
            mean_delta=diff.mean(0).tolist(),
        )
    return result


def check_fit(v):
    return (
        0 < v["steps"] <= m.MAX_STEPS
        and v["initial_gradient"] > 0
        and v["final"] < v["initial"]
        and v["max_gradient"] < 1e-5
    )


def valid_updates(role, out):
    n = out["optimizer_updates"]
    if role == "mxscore":
        return n == 0 and set(out["comparisons"]) == {a + "_vs_" + b for a, b in PAIRS}
    rows = out["years"]
    if role in MECH:
        return (
            n == budget(role)
            and [v["updates"] for v in rows.values()] == [budget(role) // 3] * 3
        )
    if not 0 < n <= budget(role) or set(rows) != set(map(str, ex.COUNTS)):
        return False
    for y, (size, _) in ex.COUNTS.items():
        rec = rows[str(y)]
        trace = rec.get("trace")
        if role == "mxgate" and y == 2022:
            if rec["updates"] != 0:
                return False
            continue
        if role in ("mxgate", "mxbias"):
            active = [trace]
        else:
            if set(trace) != set(m.HEADS):
                return False
            active = [v for v in trace.values() if not v["reserve"]]
            if [k for k, v in trace.items() if v["reserve"]] != (
                ["J"] if y == 2022 else []
            ):
                return False
        expected = sum(v["steps"] for v in active)
        if role in FULL:
            expected += (1 + int(role in TWO)) * (
                (size + enc.TRAIN_BATCH - 1) // enc.TRAIN_BATCH
            )
        if not all(check_fit(v) for v in active) or rec["updates"] != expected:
            return False
    return n == sum(v["updates"] for v in rows.values())


def materialize(p, guard):
    role = p["role"]
    book = ex.a.load_named(p["inputs"][ex.data.FILE], guard, ex.data.KEYS)
    need(
        np.array_equal(m.labels(book["state"])[1], book["mask"])
        and book["regime_known"].all(),
        "MX_TAPE",
    )
    if role == "mxscore":
        from gx1.audit import native_m5_hybrid_matched_report_v1 as report

        return report.collect(p, guard, book)
    if role == "mxgate":
        stack = ex.forecast_stack(p, guard, book)
        features = None
        design = cells(book["regime"])
    else:
        features = ex.prices(book) if role != "mxbias" else None
    years, outputs = {}, {}
    for y in ex.COUNTS:
        start = time.monotonic()
        fit, later = ex.origin(book, y)
        if role == "mxgate":
            arrays, row = ex.fuse("hyregime", dict(book, regime=design), stack, y)
            row["spread"] = np.std(arrays["weights"], axis=0).tolist()
        else:
            arrays, row = step(p, guard, book, features, y, fit, later)
        item, after = ex.output(p, guard, y, arrays)
        ex.compare_keys(book, later, after)
        if "readout_sha256" in row:
            need(
                row["readout_sha256"] == enc.digest(extract(after, "readout_")),
                "MX_RELOAD",
            )
        if role in FULL:
            need(
                row["encoder_sha256"] == enc.digest(extract(after, "encoder_")),
                "MX_NET",
            )
        if role == "mxgate" and y > 2022:
            need(
                np.array_equal(
                    m.weights(extract(after, "gate_"), design[later]), after["weights"]
                ),
                "MX_GATE",
            )
        outputs[ex.filename(role, y)] = item
        row.update(
            seconds=time.monotonic() - start,
            train=len(fit),
            issued=len(later),
            fit_last_ns=int(book["issue"][fit[-1]]),
            mature_ns=int(book["day_mature_ns"][fit[-1]]),
            first_ns=int(book["issue"][later[0]]),
            last_ns=int(book["issue"][later[-1]]),
        )
        years[str(y)] = row
        print(role, y, row["seconds"], row["updates"], flush=True)
    return dict(
        years=years,
        outputs=outputs,
        decision=dict(status="FROZEN_ONLY"),
        optimizer_updates=sum(v["updates"] for v in years.values()),
    )


def measure(p, guard):
    role = p["role"]
    need(
        p["protocol"] == protocol(role)
        and not any(
            p[k]
            for k in (
                "selection",
                "TEST_authorized",
                "dev_scored",
                "scaling_authorized",
            )
        ),
        "MX_BOUND",
    )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(1, "blas"):
        out = materialize(p, guard)
    need(
        set(out["outputs"]) == set(p["output_names"])
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()}
        | {str(h.EVIDENCE / p["name"] / k) for k in p["output_names"]}
        and h.current_live_boot() == p["expected_boot"]
        and not guard["denied_attempts"],
        "MX_BOOKEND",
    )
    return dict(
        out,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        updates_per_arm=p["updates_per_arm"],
        role=role,
        native_forwards=0,
        selection=False,
        dev_scored=False,
        dev_fit=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )
