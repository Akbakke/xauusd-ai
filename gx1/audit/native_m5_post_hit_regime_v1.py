"""Frozen native context and matched regional support for issued forecasts."""

from itertools import product

import numpy as np

from gx1.audit import native_m5_post_hit_bias_v1 as b
from gx1.features import htf_features as htf

a, w, h, need, read, ref = b.a, b.w, b.h, b.need, b.read, b.ref
s, base, level, pc, c = b.s, b.base, b.level, b.pc, b.c
NAME = "M5_FIRST_PASSAGE_POST_HIT_REGIME_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
RUNTIME = base.runner.side(NAME, "RUNTIME")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT_NAME = b.NAME
PARENT = dict(
    path=str(b.ROOT / "TERMINAL.json"),
    sha256="6149e0cddb85467066e5b7949bcd8270b59041757e003f083ac42945a4dbc9cf",
)
LIMITS_FILE = ROOT / "TRAIN_REGIMES.json"
TF = ("M5", "M15", "H1", "H4", "D1")
FIELDS = ("di_spread_signed", "adx14", "atr_bps_14")
DURATIONS = (5, 15, 60, 240, 1440)


def protocol():
    return dict(
        task="Frozen +5 to +60 PCONTRAST vs raw step 1109, TRAIN prior and always UP, all issues and each original strength cutoff. No threshold or subgroup choice.",
        inputs=list(FIELDS),
        timeframes=list(TF),
        minutes=list(DURATIONS),
        clock="Same feature archive as sequence forward. Match all five latest closed bars to provider tails and verify sampled actual gathers at month boundaries. No target information in grouping.",
        cuts="Lower inverse empirical CDF at one and two thirds on TRAIN scheduled H1 fields, M5 issue weighting, exact ties in lower group. Persist before any DEV forecast file. Shared feature archive spans TRAIN and DEV.",
        regime="H1 ADX14 bottom third as sideways proxy, middle as transition, upper as trend by H1 signed DI spread. Zero trend sign separate. H1 ATR14 bps in thirds independently.",
        interaction="Report all 32 simultaneous signed DI patterns in M5,M15,H1,H4,D1 order and any exact zero separately. Empty support stays unknown. Context at issue, not model attribution.",
        uncertainty=c.protocol()["uncertainty"],
        scope="Annual TRAIN and reused DEV separately with last quarter and June 2026. Predeclared overlapping confidence thresholds. No ranking of subgroups, refit, scale, TEST or economics.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    base.recent.require_dev(goal)
    lane = policy[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_bias"]
    term = read(PARENT)
    prev = read(term["plan"], b.PLAN)
    out = read(term["result"])
    live = read(ref(RUNTIME))
    w.f.cuda.core.future_cuda_require_runtime(live)
    q = read(ref(QUALIFICATION))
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
        "REGIME_SOURCE",
    )
    need(
        lane["terminal"] == ev["terminal"] == PARENT
        and term["status"] == "COMPLETE"
        and term["source_unchanged"]
        and out["source_unchanged"]
        and term["exit_code"]
        == term["remaining_invocations"]
        == lane["remaining_invocations"]
        == 0
        and not any(
            (
                term["test_data_used"],
                lane["execution_authorized"],
                lane["training_authorized"],
                lane["relaunch_allowed"],
            )
        )
        and term["plan"] == lane["plan"] == ev["plan"] == out["plan"]
        and term["result"] == lane["result"] == ev["result"]
        and term["result"]["sha256"]
        == "d1d503e2b30adf0791b526a1af4d2053c7af24b2efd82f6b48514769bf6af60a"
        and lane["final_archive"] == ev["final_archive"]
        and ev["parent_cutoffs"] == out["lock"] == prev["lock"]
        and out["checkpoint_sha256"] == ev["checkpoint_sha256"]
        and b.check_result(out, prev)
        and not out["passed"],
        "REGIME_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], term["plan"], "FINAL", name=PARENT_NAME
    )
    source = read(prev["source"])
    saved = read(source["plan"], c.src.PLAN)
    snapshot = read(saved["snapshot"])
    inputs = dict(prev["inputs"], feature_archive=saved["inputs"]["feature_archive"])
    need(
        source["plan"] == goal["evidence"]["post_hit_level"]["plan"]
        and prev["source"] == goal["evidence"]["post_hit_level"]["result"]
        and prev["fit"] == goal["evidence"]["post_hit_pcontrast"]["result"]
        and prev["parent_result"] == goal["evidence"]["post_hit_strength"]["result"]
        and saved["snapshot"]["sha256"]
        == "a01de76521d9c831302ff3f2509815fadc8f90448b1f997732307caa7ac1088c"
        and snapshot["archive"] == inputs["feature_archive"]
        and snapshot["archive"]["sha256"]
        == "5630e2d383f26dc90e4cab1aed56947b143968ddc09f5b9eb8fa61c7bbb5b58b"
        and snapshot["surfaces_metadata"]["axes"]["issue_end_ns"]
        == a.first.hit.TEST_START_NS
        and not snapshot["surfaces_metadata"]["provider_contract"][
            "external_macro_inputs_consumed"
        ]
        and saved["timeframes"] == list(TF)
        and set(snapshot["timeframes"]) == set(TF)
        and all(
            set(FIELDS) <= set(t["columns"]) for t in snapshot["timeframes"].values()
        )
        and set(inputs) == {"feature_archive", pc.CK, *c.src.FILES}
        and all(h.typed(v).is_file() for v in inputs.values()),
        "REGIME_INPUTS",
    )
    proof = [ref(RUNTIME), prev["parent_result"], saved["snapshot"], *prev["evidence"]]
    need(
        source["plan"] in proof
        and len({v["path"] for v in proof}) == len(proof)
        and all(ref(h.typed(v)) == v for v in proof),
        "REGIME_PROOF",
    )
    return dict(
        name=NAME,
        source_commit=head,
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=term["plan"],
        parent_result=term["result"],
        parent_final=lane["final_archive"],
        source=prev["source"],
        baseline=prev["baseline"],
        start_dev=prev["start_dev"],
        fit=prev["fit"],
        strength=prev["parent_result"],
        cutoffs=prev["lock"],
        snapshot=saved["snapshot"],
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        execution=prev["execution"],
        evidence=proof,
        protocol=protocol(),
        first_comparison=first,
        maximum_invocations=1,
        maximum_native_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        TEST_authorized=False,
        dev_scored=True,
        years=list(base.YEARS),
    )


def closed_context(provider, issue, year):
    """Use pre-normalization inputs and independently reconstruct the as-of rows."""
    rows = np.searchsorted(provider.issue_ns, issue)
    need(
        len(issue) > 0
        and (np.diff(issue) > 0).all()
        and (rows < len(provider.issue_ns)).all()
        and np.array_equal(provider.issue_ns[rows], issue)
        and provider.input_ready[rows].all()
        and issue[-1] < a.first.hit.TEST_START_NS,
        "REGIME_ISSUE",
    )
    slices = w._issue_months(issue, year)
    sample = np.unique(
        [
            i
            for sl in slices.values()
            if sl.stop > sl.start
            for i in (sl.start, sl.stop - 1)
        ]
    )
    batch = provider.gather(rows[sample], max_rows=a.B)
    result = []
    lag = {}
    for tf, minutes in zip(TF, DURATIONS, strict=True):
        step = minutes * level.MINUTE
        times = provider.tf_times[tf]
        tail = np.searchsorted(times + step, issue, side="right") - 1
        need(
            step == int(htf.MULTI_TF_SHIFT[tf].value)
            and (tail >= 0).all()
            and np.array_equal(tail, provider.tf_tails[tf][rows]),
            "REGIME_TAIL",
        )
        age = issue - (times[tail] + step)
        need((age >= 0).all() and (tf != "M5" or not age.any()), "REGIME_CAUSAL")
        cols = list(provider.surfaces["multi_tf_sources"][tf].columns)
        vec = provider.tf_values[tf]
        need(
            len(cols) == len(set(cols)) == vec.shape[1]
            and np.array_equal(batch["seq_" + tf.lower()][:, -1, :], vec[tail[sample]]),
            "REGIME_GATHER",
        )
        result.append(vec[tail[:, None], [cols.index(k) for k in FIELDS]])
        lag[tf] = dict(
            max_ns=int(age.max()),
            same_close=int((age == 0).sum()),
            unique_bars=int(np.count_nonzero(np.diff(tail)) + 1),
        )
    fields = np.stack(result, axis=1)
    need(
        fields.shape == (len(issue), 5, 3)
        and np.isfinite(fields).all()
        and (np.abs(fields[:, :, 0]) <= 1).all()
        and (fields[:, :, 1] >= 0).all()
        and (fields[:, :, 1] <= 100).all()
        and (fields[:, :, 2] > 0).all(),
        "REGIME_DOMAIN",
    )
    return fields, dict(rows=len(issue), full_gathers=len(sample), closed=lag)


def boundaries(context):
    h1 = context[:, 2, :]
    n = len(h1)
    need(n >= 3 and np.isfinite(h1).all(), "REGIME_TRAIN")
    cuts = {}
    for i, k in enumerate(FIELDS[1:], 1):
        ordered = np.sort(h1[:, i])
        lo, hi = (float(ordered[(n * p - 1) // 3]) for p in (1, 2))
        need(lo < hi, "REGIME_COLLAPSED")
        cuts[k] = [lo, hi]
    return cuts


def groups(ctx, cuts):
    di = ctx[:, :, 0]
    phase = np.searchsorted(cuts["adx14"], ctx[:, 2, 1], side="left")
    vol = np.searchsorted(cuts["atr_bps_14"], ctx[:, 2, 2], side="left")
    regime = dict(
        range_proxy=phase == 0,
        transition=phase == 1,
        trend_up=(phase == 2) & (di[:, 2] > 0),
        trend_down=(phase == 2) & (di[:, 2] < 0),
        undirected=(phase == 2) & (di[:, 2] == 0),
    )
    volatility = {k: vol == i for i, k in enumerate(("low", "middle", "high"))}
    pattern = np.where(di > 0, 1, 0) @ (1 << np.arange(4, -1, -1))
    flat = (di == 0).any(axis=1)
    mtf = {
        "".join(name): (pattern == i) & ~flat
        for i, name in enumerate(product("DU", repeat=5))
    }
    mtf["zero"] = flat
    for kind, items in (("regime", regime), ("volatility", volatility), ("mtf", mtf)):
        need((np.stack(list(items.values())).sum(0) == 1).all(), "REGIME_PARTITION")
        yield kind, items


def panel(d, choose, prior, limits, cuts, reference):
    use = choose & d["issued"]
    out = {}
    for kind, masks in groups(d["ctx"], limits):
        page = {}
        for tag, mask in masks.items():
            hit = use & mask
            if not hit.any():
                page[tag] = None
                continue
            page[tag] = s.bands(d, hit, prior, cuts)
        out[kind] = page
    reconcile(out, reference)
    return out


def reconcile(report, refpage):
    need(
        set(report) == {"regime", "volatility", "mtf"}
        and [len(report[k]) for k in ("regime", "volatility", "mtf")] == [5, 3, 33],
        "REGIME_GROUPS",
    )
    for items in report.values():
        for key in ("all", *map(str, s.PERCENT)):
            r = refpage[key]
            scores = [sub[key] for sub in items.values() if sub is not None]
            need(
                all(
                    sum(m[k] for m in scores) == r[k]
                    for k in (
                        "issued_up",
                        "issued_down",
                        "issued_ties",
                        "selected",
                        "missing",
                        "equal",
                        "higher",
                        "lower",
                    )
                ),
                "REGIME_SUPPORT",
            )
            for owner in ("candidate", "raw", "prior"):
                known = [m[owner] for m in scores if m[owner]["n"]]
                total = r[owner]
                need(
                    all(
                        sum(z.get(k, 0) for z in known) == total.get(k, 0)
                        for k in ("n", "correct", "up", "up_calls", "ties")
                    )
                    and (
                        not known
                        or all(
                            abs(
                                sum(z["n"] * z[k] for z in known) / total["n"]
                                - total[k]
                            )
                            < 1e-12
                            for k in ("mean_p_up", "brier", "log_loss")
                        )
                    ),
                    "REGIME_SCORE",
                )


def check_result(out, p):
    need(
        p["protocol"] == protocol()
        and p["maximum_invocations"] == 1
        and not out["outputs"]
        and out["model_weights_unchanged"]
        and out["matched_first_and_turn"]
        and out["dev_scored"]
        and out["native_forwards"]
        == out["optimizer_updates"]
        == out["gradient_calls"]
        == 0
        and out["training_authorized"]
        is out["dev_fit"]
        is out["test_data_used"]
        is out["selection"]
        is out["economic_edge_proven"]
        is False,
        "REGIME_FROZEN",
    )
    old = read(p["strength"])
    lock = read(out["lock"], LIMITS_FILE)
    need(
        lock["plan"] == ref(PLAN)
        and lock["cutoffs"] == p["cutoffs"] == old["lock"]
        and lock["train_issues"] == read(p["cutoffs"])["train_issues"]
        and lock["dev_forecasts_opened"] is False
        and set(lock["opened_inputs"]) == train_paths(p)
        and lock["snapshot"] == p["snapshot"]
        and out["checkpoint_sha256"] == old["checkpoint_sha256"]
        and set(out["clocks"]) == set(old["years"])
        and set(out["years"]) == {*old["years"], "Q2", "Jun"},
        "REGIME_LOCK",
    )
    for k, refpage in old["years"].items():
        need(
            out["clocks"][k]["rows"]
            == refpage["all"]["selected"] + out["clocks"][k]["unscheduled"]
            and out["clocks"][k]["closed"]["M5"]["max_ns"] == 0,
            "REGIME_ROWS",
        )
        reconcile(out["years"][k], refpage)
    reconcile(out["years"]["Q2"], old["years"]["2026"]["quarter"])
    reconcile(out["years"]["Jun"], old["years"]["2026"]["months"]["2026-06"])
    return True


def train_paths(p):
    return s.train_paths(p) | {p["inputs"]["feature_archive"]["path"]}


def measure(p, guard):
    old = read(p["strength"])
    fit = read(p["fit"])
    archives = read(p["source"])
    control = read(p["baseline"])["years"]
    cuts = read(p["cutoffs"], s.LIMITS_FILE)["cuts"]
    item = fit["outputs"][pc.CK]
    state = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    signature = w.digest(state)
    prior = archives["prior"]
    need(
        signature == old["checkpoint_sha256"] and state["prior"].tolist() == [prior],
        "REGIME_CHECKPOINT",
    )
    beta = state["coefficients"]
    beta.setflags(write=False)
    guard["active_inputs"] = [p["inputs"]["feature_archive"]["path"]]
    provider = a.base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    clocks, records = {}, {}
    tail = lock = None
    for year, name in zip(base.YEARS, c.src.FILES, strict=True):
        if year == a.DEV[0]:
            need(
                set(guard["physical_payload_opens"]) == train_paths(p)
                and not guard["denied_attempts"]
                and set(records) == set(a.TRAIN),
                "REGIME_ORDER",
            )
            train = np.concatenate([d["ctx"][d["issued"]] for d in records.values()])
            levels = boundaries(train)
            lock = h.publish(
                LIMITS_FILE,
                dict(
                    plan=ref(PLAN),
                    snapshot=p["snapshot"],
                    train_issues=len(train),
                    limits=levels,
                    cutoffs=p["cutoffs"],
                    opened_inputs=sorted(guard["physical_payload_opens"]),
                    dev_forecasts_opened=False,
                ),
            )
            need(read(lock, LIMITS_FILE)["limits"] == levels, "REGIME_PERSIST")
            print("TRAIN_REGIMES_LOCKED", len(train), lock["sha256"], flush=True)
        need(year in a.TRAIN or (year in a.DEV and lock is not None), "REGIME_YEAR")
        data, pred, _, tail = s.replay_year(
            p, guard, year, name, archives, control, fit, beta, tail
        )
        ctx, evidence = closed_context(provider, data["issue"], year)
        clocks[str(year)] = dict(evidence, unscheduled=int((~data["issued"]).sum()))
        records[year] = dict(
            issue=data["issue"],
            side=data["side"],
            raw=data["raw"],
            pred=pred,
            issued=data["issued"],
            ctx=ctx,
        )
        del data
    del provider
    years = {}
    for year, d in records.items():
        k = str(year)
        previous = old["years"][k]
        years[k] = panel(
            d, np.ones(len(d["issue"]), bool), prior, levels, cuts, previous
        )
        if year == 2026:
            months = w._issue_months(d["issue"], year)
            for name, m, src in (
                ("Q2", "2026-04", previous["quarter"]),
                ("Jun", "2026-06", previous["months"]["2026-06"]),
            ):
                years[name] = panel(
                    d,
                    np.arange(len(d["issue"])) >= months[m].start,
                    prior,
                    levels,
                    cuts,
                    src,
                )
    need(w.digest(state) == signature, "REGIME_WEIGHTS")
    result = dict(
        years=years,
        clocks=clocks,
        lock=lock,
        checkpoint_sha256=signature,
        outputs={},
        model_weights_unchanged=True,
        matched_first_and_turn=True,
        native_forwards=0,
        optimizer_updates=0,
        gradient_calls=0,
        training_authorized=False,
        dev_scored=True,
        dev_fit=False,
        selection=False,
        test_data_used=False,
        economic_edge_proven=False,
    )
    check_result(result, p)
    return result
