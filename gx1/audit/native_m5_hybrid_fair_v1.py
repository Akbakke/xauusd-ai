"""Controlled architecture, context, full price banks and matched Transformer inputs on TRAIN."""

import os
import resource
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from gx1.audit import native_m5_hybrid_matched_v1 as mx
from gx1.audit import native_m5_hybrid_fair_context_v1 as context
from gx1.audit import native_m5_hybrid_original_ts_v1 as ts
from gx1.audit import native_m5_hybrid_wide_v1 as wide
from gx1.audit import native_m5_hybrid_foundation_v1 as foundation

ex, boot, m, need, read, h, enc = mx.ex, mx.boot, mx.m, mx.need, mx.read, mx.h, mx.enc
DOC = h.REPO / "docs/NATIVE_M5_HYBRID_FAIR_V1.md"
PARENT_SHA = "28fd6f4c4528e8b521f9f3efc34eae233bfcb82108663ae3be96cce41c17d542"
FULL = ("fxorig", "fxcompact", "fxlong", "fxmtf", "fxmarket")
MECH = ("fxinit", "fxwarm", "fxcold")
BANKS = {"fxmr": "hymr", "fxhd": "hyhydra"}
PLUSES = {
    "fxraw": (),
    "fxsplus": ("fxorig",),
    "fxzplus": ("fxzero",),
    "fxmrplus": ("fxmr",),
    "fxhdplus": ("fxhd",),
    "fxrplus": ("fxmr", "fxhd"),
}
DERIVED = {"fxzero": "initial", "fxpool": "pool"}
PAIRS = (
    ("fxorig", "fxcompact"),
    ("fxorig", "fxpool"),
    ("fxorig", "fxzero"),
    ("fxlong", "fxorig"),
    ("fxmtf", "fxorig"),
    ("fxmr", "hymr"),
    ("fxhd", "hyhydra"),
    ("fxr", "hyr"),
    ("fxr", "fxmr"),
    ("fxr", "fxhd"),
    ("fxsplus", "fxraw"),
    ("fxmrplus", "fxraw"),
    ("fxhdplus", "fxraw"),
    ("fxrplus", "fxraw"),
    ("fxsplus", "fxzplus"),
    ("fxmarket", "fxorig"),
)
REPORT = tuple(
    dict.fromkeys((*sum(PAIRS, ()), "hyt1", "hys", "hys0", "mxmr", "mxhd", "mxtwo"))
)
LINKS = dict(
    fxaudit=(),
    fxinit=(),
    fxwarm=("fxinit",),
    fxcold=("fxwarm",),
    **{k: ("fxinit",) for k in FULL},
    **{k: ("fxorig",) for k in DERIVED},
    **{k: (v,) for k, v in BANKS.items()},
    fxr=tuple(BANKS),
    **PLUSES,
    fxprobe=("hyt1",),
    fxscore=(*REPORT, "fxprobe"),
)
SHAPES = {
    k: dict(
        length=192 if k == "fxlong" else 96,
        compact=k == "fxcompact",
        market=k == "fxmarket",
    )
    for k in FULL
}
SCOPE = dict(family=16, draws=400000)
PROBES = 8192
ROUTES = 14


def budget(role):
    if role in (*MECH, "fxaudit", "fxprobe", "fxscore"):
        return 3 * len(FULL) * {"fxwarm": 2, "fxcold": 1}.get(role, 0)
    return 15 * m.MAX_STEPS + (
        sum((n + ts.BATCH - 1) // ts.BATCH for n, _ in ex.COUNTS.values())
        if role in FULL
        else 0
    )


def protocol(role):
    need(
        role in boot.FAIR
        and set(boot.FAIR) == set(LINKS)
        and len(PAIRS) == SCOPE["family"],
        "FX_ROLE",
    )
    return dict(
        role=role,
        source_terminal_sha=PARENT_SHA,
        inputs=list(LINKS[role]),
        pairs=[list(v) for v in PAIRS],
        prefix={str(y): list(size) for y, size in ex.COUNTS.items()},
        encoders=ts.recipe(),
        shapes=SHAPES,
        wide=wide.recipe(),
        price=enc.recipe()["channels"],
        htf="Last closed M15, H1, H4 and D1 ten price channels plus log1p age/period, native bins. 54 channels including M5.",
        readout=ex.protocol("hyt1")["readout"],
        fair="T1 frozen 128 values plus one price representation, same 96 M5 clock. Flattened 960 raw channel values as matched control.",
        support=mx.scores.protocol(**SCOPE),
        max_updates=budget(role),
        foundation=foundation.protocol() if role == "fxaudit" else None,
        probes=dict(
            n_per_year=PROBES,
            groups=ROUTES,
            donor="last ready at least 7 days earlier",
            mode="diagnostic only",
        ),
        selection=False,
        dev=False,
        TEST=False,
        scale=False,
    )


def outputs(role):
    if role == "fxaudit":
        return [context.FILE]
    if role == "fxscore":
        return []
    return list(ex.declared(role).values())


def bindings(policy, role):
    prog = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"][
        "direction_program"
    ]
    study = prog["hybrid_fair_v1"]
    need(
        study["parent"]["sha256"] == PARENT_SHA
        and not any(
            study[k]
            for k in (
                "DEV_authorized",
                "TEST_authorized",
                "scale_authority",
                "selection",
            )
        )
        and prog["hybrid_matched_v1"]["verdict"] == "AVVIST",
        "FX_BOUND",
    )
    refs = []
    files = {}
    headers = {}
    extra = {}

    def source(name):
        lane = ex.parent_lane(policy, name)
        r = read(lane["result"])
        need(
            r["claim"] == lane["claim"]
            and r["plan"] == lane["plan"]
            and r["source_unchanged"]
            and not any(
                r[k] for k in ("dev_scored", "test_data_used", "scaling_authorized")
            ),
            "FX_SOURCE:" + name,
        )
        refs.extend(lane[k] for k in ("plan", "terminal", "result", "final_archive"))
        return r

    def include(result, key):
        item = result["outputs"][key]
        files[key] = item["arrays"]
        headers[key] = list(item["array_headers"])

    def fold_source(key):
        table = (
            boot.FAIR
            if key in boot.FAIR
            else boot.MATCHED
            if key in boot.MATCHED
            else boot.HYBRID
        )
        r = source(table[key])
        expected = (
            protocol(key)
            if key in boot.FAIR
            else mx.protocol(key)
            if key in boot.MATCHED
            else ex.protocol(key)
        )
        need(
            r["role"] == key
            and r["decision"]["status"] == "FROZEN_ONLY"
            and read(r["plan"])["protocol"] == expected,
            "FX_FOLD:" + key,
        )
        return r

    def merge(spec):
        refs.extend(spec["evidence"])
        files.update(spec["inputs"])
        headers.update(spec.get("headers", {}))
        extra.update(
            {
                k: v
                for k, v in spec.items()
                if k
                not in ("evidence", "inputs", "output_names", "headers", "execution")
            }
        )

    parent = source(boot.FAIR_PARENT)
    need(
        study["parent"] == policy[boot.FAIR_PARENT.lower()]["terminal"]
        and parent["decision"]["status"] == "VERIFIED"
        and parent["support"] == [203187, 83123, 82796, 41227, 41569],
        "FX_HISTORY",
    )
    if role == "fxaudit":
        merge(foundation.bindings(policy))
    else:
        audit = source(boot.FAIR["fxaudit"])
        need(
            audit["decision"]["status"] == "FOUNDATION_ONLY"
            and foundation.check_result(audit, read(audit["plan"])),
            "FX_FOUNDATION",
        )
        if role in (*FULL, *MECH, "fxraw"):
            include(audit, context.FILE)
        ledger = source(ex.route.DATA)
        include(ledger, ex.data.FILE)
        if role in FULL:
            proof = fold_source("fxcold")
            need(proof["optimizer_updates"] == budget("fxcold"), "FX_MECHANICS")
            if role not in ("fxorig", "fxlong"):
                reference = fold_source("fxorig")
                extra["reference_views"] = {
                    y: v["encoder"]["views_sha"] for y, v in reference["years"].items()
                }
        if role == "fxprobe":
            merge(ex.t.bindings(policy))
            extra.update(
                maximum_native_forwards=len(ex.COUNTS) * (PROBES // ex.a.B) * (1 + ROUTES),
                maximum_gradient_calls=0,
            )
        for key in LINKS[role]:
            r = fold_source(key)
            for year in ex.COUNTS:
                include(r, ex.filename(key, year))
        if role in PLUSES:
            for name, names in (
                (ex.route.T, ex.t.FILES),
                (ex.clock.NAME, ex.clock.FILES),
            ):
                r = source(name)
                for key in names:
                    include(r, key)
        if role == "fxscore":
            for fold in mx.old.pool.FOLDS:
                r = source(fold.NAME)
                need(fold.check_result(r, read(r["plan"])), "FX_GROUP_SOURCE")
                include(r, fold.FILES[0])
    need(files and len(files) == len({x["path"] for x in files.values()}), "FX_INPUTS")
    return dict(
        **extra,
        inputs=files,
        headers=headers,
        evidence=refs,
        output_names=outputs(role),
    )


def _state_summary(state):
    return {
        k: v.tolist()
        for k, v in state.items()
        if not k.startswith(("net_", "adam_", "live_", "decoder_"))
    }


def _prefix(x, fit, length):
    ids = fit + context.L
    prefix = x[: ids[-1] + 1]
    need(
        ids[0] >= length and np.isfinite(prefix[ids[0] + 1 - length :]).all(), "FX_CUT"
    )
    return prefix, ids


def _named_state(dst, name, state):
    dst.update({name + "_" + k: v for k, v in state.items()})


def _mechanics(p, book, year, fit, later, features, prev, device):
    role = p["role"]
    mode = dict(fxinit="INITIAL", fxwarm="WARM", fxcold="COLD")[role]
    base = prev(LINKS[role][0]) if LINKS[role] else None
    out = mx._clock(book, fit, later)
    proof = {}
    for arm, shape in SHAPES.items():
        start = time.monotonic()
        x, ids = _prefix(features[arm == "fxmtf"], fit, shape["length"])
        reference = None if base is None else mx.extract(base, arm + "_")
        state = ts.stage(
            x,
            ids,
            mode=mode,
            device=device,
            **shape,
            warm=reference if mode == "COLD" else None,
        )
        if reference is not None:
            need(state["initial_sha"] == reference["initial_sha"], "FX_START")
        if mode == "COLD":
            need(
                state["verified_cold_sha"] == reference["expected_cold_sha"], "FX_COLD"
            )
        _named_state(out, arm, state)
        proof[arm] = _state_summary(state)
        if mode == "INITIAL":
            # Each head's initial masked gradient is evaluated again on the full design before its actual fit.
            ix = np.linspace(0, len(ids) - 1, min(16384, len(ids)), dtype=int)
            sample = ids[ix]
            rep = ts.encode(state, x, sample, device=device, length=shape["length"])
            need(np.array_equal(rep["last"], rep["initial"]), "FX_ZERO")
            proof[arm]["initial_repr_sha"] = enc.digest(rep)
            proof[arm]["initial_readout"] = wide.gradients(rep["last"], book["state"][fit[ix]])
        proof[arm]["elapsed_s"] = time.monotonic() - start
        print(role, year, arm, proof[arm]["elapsed_s"], flush=True)
    return out, dict(arms=proof, updates=sum(a["updates"] for a in proof.values()))


def _effect(net, readout, x, idx, length, device):
    # One independent input window per probe, replacing only the seven price channels at t.
    rows = idx[np.linspace(0, len(idx) - 1, 64, dtype=int)]
    need(np.diff(rows).min() > length, "FX_ISOLATED")

    def emit(a):
        return ts.encode(net, a, rows, length=length, device=device, outputs=("last",))[
            "last"
        ]

    raw = emit(x)
    modified = x.copy()
    modified[rows, :7] = x[rows - 12, :7]
    z = emit(modified)
    delta = abs(wide.predict(raw, readout)[0] - wide.predict(z, readout)[0])
    return dict(
        changed_repr=int((raw != z).any(1).sum()),
        changed_u=int((delta[:, 2] > 1e-12).sum()),
        mean_delta=delta.mean(0).tolist(),
    )


def _expanded(x, ids):
    # Chronological order. Flatten the same 96 points and ten raw price channels.
    z = np.empty((len(ids), enc.LENGTH * 10), np.float32)
    for i in range(0, len(ids), wide.ROWS):
        sl = slice(i, i + wide.ROWS)
        z[sl] = enc._batch(x, ids[sl]).numpy().reshape(-1, z.shape[1])
    return z


def _design(p, guard, book, year, fit, later, features, prev, device):
    role = p["role"]
    extras = {}
    proof = {}
    updates = 0
    probe = None
    if role in FULL:
        shape = SHAPES[role]
        length = shape["length"]
        x = features[role == "fxmtf"]
        xp, ids = _prefix(x, fit, length)
        control = mx.extract(prev("fxinit"), role + "_")
        state = ts.stage(xp, ids, mode="FIT", device=device, **shape)
        need(
            all(
                np.array_equal(state[k], control[k])
                for k in (
                    "initial_sha",
                    "input_sha",
                    "index_sha",
                    "channels",
                    "train_rows",
                    "seed",
                    "length",
                    "compact",
                    "market",
                )
            )
            and int(state["examples"]) == len(fit)
            and int(state["swa_count"]) == len(enc._batches(fit)) + 1,
            "FX_REPLAY",
        )
        if "reference_views" in p:
            need(str(state["views_sha"]) == p["reference_views"][str(year)], "FX_VIEWS")
        updates = int(state["updates"])
        proof.update(encoder=_state_summary(state), encoder_sha=enc.digest(state))
        _named_state(extras, "encoder", state)
        start = time.monotonic()
        options = ("last", "initial", "pool") if role == "fxorig" else ("last",)
        train = ts.encode(state, xp, ids, length=length, device=device, outputs=options)
        ix = later + context.L
        xs = x[: ix[-1] + 1]
        t0 = time.monotonic()
        score = ts.encode(state, xs, ix, length=length, device=device, outputs=options)
        proof.update(
            train_encoding_s=t0 - start, score_encoding_s=time.monotonic() - t0
        )
        need(proof["encoder_sha"] == enc.digest(state), "FX_FROZEN")
        if role == "fxorig":
            for k in options:
                extras["repr_" + k + "_train"] = train[k]
                extras["repr_" + k + "_score"] = score[k]
        tr, sc = train["last"], score["last"]
        probe = (state, xs, ix, length, device)
    elif role in DERIVED:
        source = prev("fxorig")
        tr, sc = (
            source["repr_" + DERIVED[role] + "_" + side] for side in ("train", "score")
        )
        if role == "fxzero":
            extras.update(z_train=tr, z_score=sc)
    elif role in BANKS:
        old = prev(BANKS[role])
        need(
            np.array_equal(
                m.predict(old["z_score"], mx.extract(old, "readout_"))[0], old["q"]
            ),
            "FX_PROJECTION",
        )
        prefix = ex.history(book, fit, year, features)
        tr, sc, proof["bank"] = wide.project(
            mx.extract(old, "encoder_"),
            prefix,
            features[1][: later[-1] + enc.LENGTH + 1],
            later + enc.LENGTH,
            old["z_train"],
            old["z_score"],
        )
        extras.update(z_train=tr, z_score=sc)
    else:
        before = []
        after = []
        if role in PLUSES:
            a, b, _ = ex.prefix_matrices(p, guard, book, year, fit, later)
            before.append(a)
            after.append(b)
            proof["tape_sha"] = enc.digest(dict(tr=a, sc=b))
        if role == "fxraw":
            before.append(_expanded(features[False], fit + context.L))
            after.append(_expanded(features[False], later + context.L))
        for k in LINKS[role]:
            old = prev(k)
            stem = "repr_last_" if k == "fxorig" else "z_"
            before.append(old[stem + "train"])
            after.append(old[stem + "score"])
            need(
                np.allclose(
                    wide.predict(after[-1], mx.extract(old, "readout_"))[0],
                    old["q"],
                    atol=1e-12,
                    rtol=0,
                ),
                "FX_REPLAY_DESIGN",
            )
        tr, sc = tuple(before), tuple(after)
    return tr, sc, extras, proof, updates, probe


def _fit(p, guard, book, year, fit, later, features, prev, device):
    before = time.monotonic()
    tr, sc, extra, proof, updates, probe = _design(
        p, guard, book, year, fit, later, features, prev, device
    )
    formatted = time.monotonic()
    s = book["state"][fit]
    proof["initial"] = wide.gradients(tr, s)
    ck, trace = wide.readout(tr, s, book["issue"][fit])
    start = time.monotonic()
    q, law = wide.predict(sc, ck)
    elapsed = time.monotonic() - start
    if probe is not None:
        state, x, ids, length, dev = probe
        proof["sensitivity"] = _effect(state, ck, x, ids, length, dev)
        need(proof["encoder_sha"] == enc.digest(state), "FX_FROZEN_AFTER")
    row = mx._clock(book, fit, later)
    row.update(base=np.broadcast_to(ck["prior"], q.shape).copy(), q=q, p=law)
    _named_state(row, "readout", ck)
    row.update(extra)
    proof.update(
        trace=trace,
        updates=updates + sum(v.get("steps", 0) for v in trace.values()),
        width=len(ck["mu"]),
        readout_sha=enc.digest(ck),
        design_seconds=formatted - before,
        fit_seconds=start - formatted,
        readout_us=elapsed * 1e6 / len(later),
    )
    return row, proof


def _check_fit_year(role, year, size, v):
    if role in MECH:
        return (
            set(v["arms"]) == set(FULL)
            and all(
                r["updates"] == {"fxinit": 0, "fxwarm": 2, "fxcold": 1}[role]
                for r in v["arms"].values()
            )
            and v["updates"] == budget(role) // 3
        )
    trace = v["trace"]
    active = [r for r in trace.values() if not r["reserve"]]
    expected = sum(r["steps"] for r in active)
    if role in FULL:
        steps = (size + ts.BATCH - 1) // ts.BATCH
        if v["encoder"]["updates"] != steps or v["encoder"]["examples"] != size:
            return False
        expected += steps
    return (
        set(trace) == set(m.HEADS)
        and all(mx.check_fit(r) for r in active)
        and v["updates"] == expected
        and {k for k, x in trace.items() if x["reserve"]}
        == ({"J"} if year == 2022 else set())
    )


def valid_updates(role, out):
    n = out["optimizer_updates"]
    if role == "fxaudit":
        return (
            n == 0
            and set(out["outputs"]) == {context.FILE}
            and out["decision"]["status"] in ("FOUNDATION_ONLY", "UNRESOLVED")
        )
    if role == "fxscore":
        return (
            n == 0
            and set(out["comparisons"]) == {a + "_vs_" + b for a, b in PAIRS}
            and all(v["verified"] for v in out["comparisons"].values())
        )
    if role == "fxprobe":
        return n == 0 and out["native_forwards"] == len(ex.COUNTS) * (
            PROBES // ex.a.B
        ) * (1 + ROUTES)
    rows = out["years"]
    return (
        0 <= n <= budget(role)
        and set(rows) == set(map(str, ex.COUNTS))
        and n == sum(v["updates"] for v in rows.values())
        and all(
            _check_fit_year(role, y, size, rows[str(y)])
            for y, (size, _) in ex.COUNTS.items()
        )
    )


def materialize(p, guard, device):
    role = p["role"]
    if role == "fxaudit":
        return foundation.measure(
            p, guard, publish=lambda t, px, b: context.publish(p, guard, t, px, b)
        )
    book = ex.a.load_named(p["inputs"][ex.data.FILE], guard, ex.data.KEYS)
    need(np.array_equal(m.labels(book["state"])[1], book["mask"]), "FX_MASK")
    if role in ("fxscore", "fxprobe"):
        from gx1.audit import native_m5_hybrid_fair_report_v1 as report

        return (report.collect if role == "fxscore" else report.probe)(p, guard, book)
    features = None
    if role in (*FULL, *MECH, "fxraw"):
        tape = ex.a.load_named(p["inputs"][context.FILE], guard, context.KEYS)
        context.replay(tape, book)
        features = {v: context.features(tape, v) for v in (False, True)}
    if role in BANKS:
        features = ex.prices(book)
    years = {}
    files = {}
    for y in ex.COUNTS:
        start = time.monotonic()
        fit, later = ex.origin(book, y)

        def prev(key):
            return ex.read_previous(p, guard, key, y, book, fit, later)

        fn = _mechanics if role in MECH else _fit
        arrays, row = (
            fn(p, book, y, fit, later, features, prev, device)
            if role in MECH
            else fn(p, guard, book, y, fit, later, features, prev, device)
        )
        item, back = ex.output(p, guard, y, arrays)
        ex.compare_keys(book, later, back)
        if role not in MECH:
            need(
                row["readout_sha"] == enc.digest(mx.extract(back, "readout_"))
                and np.allclose(m.law(back["q"]), back["p"], atol=1e-12, rtol=0),
                "FX_SERIAL",
            )
            if role in FULL:
                need(
                    row["encoder_sha"] == enc.digest(mx.extract(back, "encoder_")),
                    "FX_NET",
                )
        files[ex.filename(role, y)] = item
        del back, arrays
        row.update(
            train=len(fit),
            issued=len(later),
            last_fit_ns=int(book["issue"][fit[-1]]),
            mature_ns=int(book["day_mature_ns"][fit[-1]]),
            first_ns=int(book["issue"][later[0]]),
            last_ns=int(book["issue"][later[-1]]),
            seconds=time.monotonic() - start,
        )
        years[str(y)] = row
        print(role, y, row["updates"], row["seconds"], flush=True)
    return dict(
        years=years,
        outputs=files,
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
                "dev_scored",
                "TEST_authorized",
                "scaling_authorized",
            )
        ),
        "FX_SCOPE",
    )
    device = "cpu"
    if role in (*FULL, *MECH):
        device = ex.t.cuda.core.future_cuda_seed_and_runtime(
            dict(recipe=dict(seed=ts.SEED), metadata=p["metadata"])
        )["device"]
        need(
            device == "cuda:0" and os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8",
            "FX_CUDA",
        )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(1, "blas"):
        out = materialize(p, guard, device)
    if device != "cpu":
        out.update(cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    need(
        set(out["outputs"]) == set(outputs(role))
        and valid_updates(role, out)
        and h.current_live_boot() == p["expected_boot"]
        and not guard["denied_attempts"],
        "FX_OUTPUTS",
    )
    out.update(
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        role=role,
        updates_per_arm=budget(role),
        dev_scored=False,
        dev_fit=False,
        selection=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )
    return out
