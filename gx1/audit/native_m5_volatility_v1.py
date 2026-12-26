"""Frozen TRAIN-only volatility substitutions against the original chronological T1."""

import resource
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from gx1.audit import native_m5_hybrid_fair_v1 as f
from gx1.audit import native_m5_hybrid_fair_report_v1 as prior_report
from gx1.audit import native_m5_volatility_encoder_v1 as encoder
from gx1.audit import native_m5_volatility_routes_v1 as routes

ex, boot, m, need, read, h, mx = f.ex, f.boot, f.m, f.need, f.read, f.h, f.mx
t = ex.t
DOC = h.REPO / "docs/NATIVE_M5_VOLATILITY_V1.md"
PARENT_SHA = boot.VOL_SHA
FULL = ()
ARMS = dict(
    vwhole=("hour", "week", "fortnight"),
    vparts=tuple(routes.FIELDS),
    vpath=tuple(encoder.SWAPS),
)
LAGS = dict(zip(ARMS["vwhole"], routes.HOURS, strict=True))
TRIALS = sum(ARMS.values(), ())
PAIRS = tuple((k, "T1") for k in (*TRIALS, "half")) + (("week", "half"),)
FAMILY, DRAWS, RISK_DRAWS = 32, 100000, 400000
EXPECTED = [203187, 83123, 82796, 41227, 41569]


def budget(role):
    need(role in boot.VOL, "VOL_ROLE")
    return 0


def calls(role, n):
    batches = (n + ex.a.B - 1) // ex.a.B
    return dict(
        vwhole=5 * batches - 2 * (f.PROBES // ex.a.B),
        vparts=4 * batches,
        vpath=5 * batches,
        vscore=0,
    )[role]


def outputs(role):
    return [] if role == "vscore" else list(ex.declared(role).values())


def protocol(role):
    need(
        list(boot.VOL) == [*ARMS, "vscore"]
        and ex.a.B == routes.BATCH == 256
        and f.PROBES == 8192,
        "VOL_PROTOCOL",
    )
    return dict(
        role=role,
        source_terminal_sha=PARENT_SHA,
        optimizer_updates=budget(role),
        arms=list(ARMS.get(role, ())),
        pairs=[list(pair) for pair in PAIRS],
        raw=routes.protocol(),
        encoder=encoder.protocol(),
        hours=LAGS,
        rows={str(y): list(v) for y, v in ex.COUNTS.items()},
        support=EXPECTED,
        max_calls=sum(calls(role, n) for _, n in ex.COUNTS.values()),
        readout=ex.protocol("hyt1")["readout"],
        reuse="FXPROBE 002 week only, 8192 issuance positions per year. All other positions issued before scoring.",
        primary="week vs T1 and week vs half, pooled outside discovery and all. U-only, A J and both R frozen.",
        half="0.5 + 0.5 * (U - 0.5). All other pairs diagnostic.",
        uncertainty=dict(
            draws=DRAWS,
            group_draws=RISK_DRAWS,
            family=FAMILY,
            block_weeks=4,
            seed=20261221,
            alpha=0.05 / FAMILY,
            support=mx.scores.blocks.protocol()["support"],
        ),
        dev=False,
        TEST=False,
        scale=False,
        selection=False,
    )


def bindings(policy, role):
    study = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"][
        "direction_program"
    ]["volatility_v1"]
    need(
        study["parent"] == policy[boot.VOL_PARENT.lower()]["terminal"]
        and study["parent"]["sha256"] == PARENT_SHA
        and not any(
            study[k]
            for k in (
                "DEV_authorized",
                "TEST_authorized",
                "scale_authority",
                "selection",
                "relaunch_allowed",
            )
        ),
        "VOL_BOUND",
    )
    refs, files, headers, extra = [], {}, {}, {}

    def source(name):
        lane = ex.parent_lane(policy, name)
        r = read(lane["result"])
        need(
            r["claim"] == lane["claim"]
            and r["plan"] == lane["plan"]
            and r["source_unchanged"]
            and not r["test_data_used"]
            and not r["dev_scored"],
            "VOL_SOURCE:" + name,
        )
        refs.extend(lane[k] for k in ("plan", "terminal", "result", "final_archive"))
        return r

    def include(r, k):
        item = r["outputs"][k]
        files[k] = item["arrays"]
        headers[k] = list(item["array_headers"])

    def years(name, key, recipe):
        r = source(name)
        need(
            r["role"] == key
            and r["decision"]["status"] == "FROZEN_ONLY"
            and not r["scaling_authorized"]
            and read(r["plan"])["protocol"] == recipe,
            "VOL_FOLD:" + key,
        )
        if key in ARMS:
            need(valid_updates(key, r), "VOL_INFERENCE")
        for y in ex.COUNTS:
            include(r, ex.filename(key, y))
        return r

    prev = source(boot.VOL_PARENT)
    need(
        prev["decision"]["status"] == "VERIFIED" and prev["support"] == EXPECTED,
        "VOL_FXSCORE",
    )
    extra["discovery_reference"] = prev["indicator_donors"]["routes"][routes.FAMILY]
    years(boot.HYBRID["hyt1"], "hyt1", ex.protocol("hyt1"))
    if role == "vscore":
        include(source(ex.route.DATA), ex.data.FILE)
        for key in ARMS:
            years(boot.VOL[key], key, protocol(key))
        for fold in mx.old.pool.FOLDS:
            r = source(fold.NAME)
            need(fold.check_result(r, read(r["plan"])), "VOL_GROUP_SOURCE")
            include(r, fold.FILES[0])
    else:
        spec = t.bindings(policy)
        files.update(spec.pop("inputs"))
        refs.extend(spec.pop("evidence"))
        extra.update(
            {k: v for k, v in spec.items() if k not in ("execution", "output_names")}
        )
        if role == "vwhole":
            probe = years(boot.FAIR["fxprobe"], "fxprobe", f.protocol("fxprobe"))
            order = list(t.donors._layout()[1])
            need(
                all(row["routes"] == order for row in probe["years"].values()),
                "VOL_DISCOVERY_ORDER",
            )
    need(
        len(files) == len({v["path"] for v in files.values()})
        and ex.data.FILE in files,
        "VOL_INPUTS",
    )
    extra.update(
        maximum_native_forwards=protocol(role)["max_calls"], maximum_gradient_calls=0
    )
    return dict(
        **extra,
        inputs=files,
        headers=headers,
        evidence=refs,
        output_names=outputs(role),
    )


def isolate(base, alt):
    need(base.shape == alt.shape and base.dtype == alt.dtype == np.float64, "VOL_SHAPE")
    m.validate(alt, 5)
    q = base.copy()
    q[:, 2] = alt[:, 2]
    return q


def discovery(out, obs, provider):
    i = prior_report.sample(len(out["rows"]))
    sel = out["discovery"]
    need(
        np.array_equal(i, obs["positions"])
        and np.array_equal(i, np.flatnonzero(sel))
        and all(np.array_equal(out[k][i], obs[k]) for k in ("rows", "issue", "control"))
        and np.array_equal(out["week_rows"][i], obs["donor_rows"])
        and np.array_equal(provider.issue_ns[obs["donor_rows"]], obs["donor_issue"]),
        "VOL_DISCOVERY_KEYS",
    )
    j = list(t.donors._layout()[1]).index(routes.FAMILY)
    out["week_raw"][i] = obs["alternatives"][:, j]


def schedule(role, sample):
    ix = np.arange(len(sample))
    if role == "vwhole":
        yield ix, ("hour", "fortnight")
        yield ix[~sample], ("week",)
    else:
        yield ix, ARMS[role]


def _run(net, provider, role, out, cache, ck):
    profile, _, exact, _ = routes._layout()
    counts = []
    changed = dict.fromkeys(ARMS[role], 0)
    with net.register_forward_hook(lambda *_: counts.append(1)):
        for positions, arms in schedule(role, out["discovery"]):
            for sl in ex.a.batches(len(positions)):
                ii = positions[sl]
                now = provider.gather(out["rows"][ii], max_rows=ex.a.B)
                t.donors._check(now, profile, exact)
                z, _ = t.emit(net, now)
                prior_report._control(out["control"][ii], z, cache["hidden"][ii], ck)
                if role == "vwhole":
                    for k in arms:
                        other = routes.gather(provider, out[k + "_rows"][ii])
                        t.donors._check(other, profile, exact)
                        a, _ = t.emit(net, routes.replace(now, other, "whole"))
                        out[k + "_raw"][ii] = m.predict(a, ck)[0]
                        changed[k] += int((a != z).any(1).sum())
                else:
                    other = routes.gather(provider, out["week_rows"][ii])
                    t.donors._check(other, profile, exact)
                    effects = (
                        encoder.effects(net, now, other, t.emit)
                        if role == "vpath"
                        else {
                            k: t.emit(net, routes.replace(now, other, k))[0]
                            for k in arms
                        }
                    )
                    need(tuple(effects) == arms, "VOL_ARMS")
                    for k, a in effects.items():
                        out[k + "_raw"][ii] = m.predict(a, ck)[0]
                        changed[k] += int((a != z).any(1).sum())
    return len(counts), changed


@torch.no_grad()
def infer(p, guard):
    role = p["role"]
    book = ex.data.load_inputs(p["inputs"][ex.data.FILE], guard)
    need(
        set(book) == set(ex.data.INPUTS)
        and not ({"mask", "state", "seen", "first"} & book.keys()),
        "VOL_CAUSAL",
    )
    t.a.reset()
    provider = t.check.load_provider(p, "archive", guard)
    models = {}
    for y, entry in p["folds"].items():
        net, before, _ = t.pair.restore(read(entry["plan"]), guard, provider, "recent")
        need(
            provider.input_binding(net.backbone._input_normalization_contract)
            == p["lineage"][y]["binding"],
            "VOL_RESTORE",
        )
        models[y] = net, before
    dev = t.cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=t.pair.init.base.SEED), metadata=p["metadata"])
    )["device"]
    need(dev == "cuda:0", "VOL_DEVICE")
    torch.set_num_threads(1)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    years, files = {}, {}
    for y in ex.COUNTS:
        start = time.monotonic()
        net, before = models.pop(str(y))
        net.to(dev)
        fit, later = f.foundation._input_origin(book, y)
        n = len(later)
        base = ex.read_previous(p, guard, "hyt1", y, book, fit, later)
        ck = mx.extract(base, "readout_")
        cache = ex.a.load_named(p["inputs"][ex.clock.FILES[y - 2022]], guard, t.KEYS)
        ex.compare_keys(book, later, cache)
        out = mx._clock(book, fit, later)
        out.update(control=base["q"], discovery=np.zeros(n, bool))
        out["discovery"][prior_report.sample(n)] = True
        need(np.array_equal(out["issue"], provider.issue_ns[out["rows"]]), "VOL_CLOCK")
        delays = {}
        for k, hours in LAGS.items() if role == "vwhole" else [("week", 168)]:
            rows = routes.donor_rows(provider, out["rows"], hours)
            ns = provider.issue_ns[rows]
            lag = (out["issue"] - ns) / routes.HOUR
            need((lag >= hours).all(), "VOL_LAG")
            out[k + "_rows"], out[k + "_issue"] = rows, ns
            delays[k] = dict(
                median=float(np.median(lag)),
                maximum=float(lag.max()),
                older=int((lag > hours).sum()),
                distinct=len(np.unique(rows)),
            )
        for k in ARMS[role]:
            out[k + "_raw"] = np.full_like(base["q"], np.nan)
        if role == "vwhole":
            name = ex.filename("fxprobe", y)
            discovery(
                out,
                ex.a.load_named(p["inputs"][name], guard, p["headers"][name]),
                provider,
            )
        count, changed = _run(net, provider, role, out, cache, ck)
        t.a.bookend(net, before)
        need(
            count == calls(role, n) and all(v > 0 for v in changed.values()),
            "VOL_CONTACT",
        )
        for k in ARMS[role]:
            raw = out[k + "_raw"]
            q = out[k + "_q"] = isolate(base["q"], raw)
            out[k + "_p"] = m.law(q)
            out[k + "_raw_p"] = m.law(raw)
        item, back = ex.output(p, guard, y, out)
        files[ex.filename(role, y)] = item
        ex.compare_keys(book, later, back)
        years[str(y)] = dict(
            issued=n,
            train=len(fit),
            calls=count,
            donor_hours=delays,
            last_fit_ns=int(out["last_fit_ns"][0]),
            first_ns=int(out["issue"][0]),
            last_ns=int(out["issue"][-1]),
            new_changed_hidden=changed,
            readout_sha=f.enc.digest(ck),
            seconds=time.monotonic() - start,
        )
        print(role, y, count, years[str(y)]["seconds"], flush=True)
        del net, before, cache, out, back
    need(
        not models
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state()),
        "VOL_RNG",
    )
    return dict(
        outputs=files,
        years=years,
        native_forwards=sum(r["calls"] for r in years.values()),
        optimizer_updates=0,
        model_weights_unchanged=True,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        decision=dict(status="FROZEN_ONLY"),
    )


def valid_updates(role, out):
    if out["optimizer_updates"] != 0 or set(out["outputs"]) != set(outputs(role)):
        return False
    if role == "vscore":
        v = out["independent"]
        return (
            v["verified"]
            and v["support"] == EXPECTED
            and v["points"] == 24 * len(PAIRS)
            and v["intervals"] == 6
            and out["decision"]["status"] == "VERIFIED"
            and set(out["comparisons"]) == {a + "_vs_" + b for a, b in PAIRS}
        )
    return (
        out["model_weights_unchanged"]
        and out["decision"]["status"] == "FROZEN_ONLY"
        and out["native_forwards"] == protocol(role)["max_calls"]
        and all(
            (
                out["years"][str(y)]["train"],
                out["years"][str(y)]["issued"],
                out["years"][str(y)]["calls"],
            )
            == (a, b, calls(role, b))
            for y, (a, b) in ex.COUNTS.items()
        )
    )


def measure(p, guard):
    role = p["role"]
    need(
        p["protocol"] == protocol(role)
        and p["updates_per_arm"] == p["maximum_gradient_calls"] == 0
        and p["maximum_native_forwards"] == protocol(role)["max_calls"]
        and not any(
            p[k]
            for k in (
                "full_epoch",
                "dev_scored",
                "selection",
                "TEST_authorized",
                "scaling_authorized",
            )
        ),
        "VOL_SCOPE",
    )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(1, "blas"):
        if role == "vscore":
            from gx1.audit import native_m5_volatility_report_v1 as report

            out = report.collect(p, guard)
        else:
            out = infer(p, guard)
    need(
        valid_updates(role, out)
        and h.current_live_boot() == p["expected_boot"]
        and not guard["denied_attempts"],
        "VOL_OUTPUTS",
    )
    out.update(
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        role=role,
        updates_per_arm=0,
        dev_scored=False,
        dev_fit=False,
        selection=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )
    return out
