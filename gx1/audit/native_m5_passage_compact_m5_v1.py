"""Frozen compact +60 drift. Exchange one predeclared clock, originally M5."""

from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from gx1.audit import native_m5_passage_compact_blocks_v1 as b

dx, dm, d = b.dx, b.dm, b.dx.d
h, x, g, a, w = b.h, b.x, b.g, b.a, b.w
read, ref, need = b.read, b.ref, b.need
NAME = "M5_FIRST_PASSAGE_COMPACT_M5_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(b.ROOT / "TERMINAL.json"),
    sha256="bf12d248fbf995e933624b0334dce4344d489fbcae117dd8b31f22087e8b2b1d",
)
ROUTE = "tf:M5"
LAG = 4096
K = dm.side.INDEX[dm.side.MINUTES.index(60)]
EXTRA = ("prior", "readout_bias", "hidden_bias", "rounding")


def sources():
    return sorted(
        [
            *b.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_compact_m5_v1.py"),
        ],
        key=lambda v: v["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    qref, runtime = ref(QUALIFICATION), ref(RUNTIME)
    q, live = read(qref), read(runtime)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[b.NAME.lower()]
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_compact_blocks"]
    parent = x.m.closed(policy, b.NAME, PARENT)
    prev = read(lane["plan"], b.PLAN)
    diag = read(prev["diagnosis_plan"], d.PLAN)
    original = read(prev["diagnosis_result"])
    need(
        q["source_commit"] == live["source_commit"] == head
        and q["name"] == NAME
        and q["sources"] == sources()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == g.cuda.GUARD_LIMITS
        and proof["terminal"] == PARENT
        and proof["result"] == lane["result"]
        and parent["plan"] == proof["plan"] == lane["plan"]
        and proof["decision"] == "REJECT_COMPACT_STABILITY_AT_BOTH_DISTANCES"
        and b.check_result(parent, prev)
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["parent_terminal"] == b.REFERENCE
        and prev["years"] == list(a.TRAIN)
        and prev["blocks"] == diag["blocks"]
        and diag["donor_lag_rows"] == LAG == d.OFFSET * a.B
        and prev["long_result"] == diag["parent_result"]
        and prev["inputs"] == diag["inputs"]
        and parent["checkpoint_sha256"]
        == original["checkpoint_sha256"]
        == read(prev["long_result"])["final_sha256"]
        and prev["factory"]["prior"]["threshold"] == 0.5
        and prev["factory"]["prior"]["delay_bars"] == 1
        and original["columns"][ROUTE]["compact"] == 795
        and K == 11
        and a.B == 256,
        "DRIFT_SCOPE",
    )
    changed = {
        str(h.REPO / name)
        for name in (
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
            "scripts/collect_gx1_handover_readonly.py",
            "scripts/gx1_capped_run.sh",
            "tests/test_gx1_passage_handover_status.py",
            "tests/test_native_m5_passage_diagnosis_v1.py",
        )
    }
    pinned = {v["path"]: v for v in q["sources"]}
    need(
        {
            v["path"]
            for v in read(prev["qualification"])["sources"]
            if pinned[v["path"]] != v
        }
        == changed,
        "DRIFT_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=b.NAME
    )

    per_year = prev["basis"]["rows_per_partition"]
    passes = sum(
        (n + a.B - 1) // a.B - len(prev["blocks"][str(y)]["visited"])
        for y, n in zip(a.TRAIN, per_year, strict=True)
    )
    need(passes == 1029 and prev["output_names"] == [], "DRIFT_BUDGET")
    fields = (
        "years",
        "blocks",
        "basis",
        "factory",
        "origins",
        "snapshot",
        "data_result",
        "sequence_result",
        "long_result",
        "diagnosis_result",
        "diagnosis_plan",
        "scale_result",
        "execution",
    )
    return dict(
        {key: prev[key] for key in fields},
        name=NAME,
        source_commit=head,
        runtime=runtime,
        qualification=qref,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_final=lane["final_archive"],
        parent_result=lane["result"],
        distance_result=prev["parent_result"],
        inputs={k: v for k, v in prev["inputs"].items() if k != "raw_tape"},
        output_root=str(ROOT),
        output_names=[],
        maximum_invocations=1,
        maximum_native_forwards=2 * passes,
        sequence_forwards=0,
        gradient_calls=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        TEST_authorized=False,
        route=ROUTE,
        lag=LAG,
        minutes=[60],
        distance=0.5,
        seed=b.SEED,
        quarter_draws=b.DRAWS,
        question="Does the existing M5 route explain the monthly compact probability drift or add within-month discrimination?",
        metrics="Step 80. Exchange only 795 M5 projections for the same columns 4096 earlier TRAIN source rows. All 262883 rows outside optimizer batches, carrying history across adjacent years. Primary level on all clock-valid issues before labels. Original 0.5 ATR only. Compare signed UP calls, mean probability, weighted monthly standard deviation, and probability contributions from all five clocks. Rank, Brier and loss on the same 239936 unique outcomes with known last M5. Same paired 16-quarter resampling as COMPACT_BLOCKS. Report all 47 months and 2023.",
        accounting="For each time step, allocate probability minus half to its side log odds using actual predicted unique-hit mass and the sigmoid secant. Split both readout endpoints using the observed SiLU gate. Sum disjoint clocks, biases, prior and numerical remainder. Report signed covariance with monthly mean forecast and within-month probability separation. No causal interpretation or feature selection.",
        stop="Require immutable parent, chronological donor, full prior 32-probe replay, original scores, all months, clocks, source rows, checkpoint and RNG. Do not infer a fit decision from the swap. No DEV, TEST or inversion.",
        estimate="Two compact passes per unvisited batch, including original accounting. About 2 to 6 minutes.",
    )


def score_at_hour(z, clock):
    """Return corrected log odds and step weights without reading a target or a hit time."""
    curve = a.risk.cumulative(z, clock)[:, : K + 1, 1:3]
    gap = dm.side.readout_gap(z, None)
    exact = dm.side.constant_gap(gap, clock, K)
    active = clock[:, 0] & clock[:, 1 : K + 1].any(1)
    mass = curve[:, -1]
    need((mass[active] > 0).all() and not mass[~active].any(), "DRIFT_CLOCK")
    scores = np.full(len(z), np.nan)
    scores[active.numpy()] = dm.side.side_log_odds(
        *mass[active].numpy().T, exact[active.numpy()]
    )
    # A closed risk step has zero mass. The limit of (sigmoid(t)-1/2)/t at zero is 1/4.
    step = curve.diff(dim=1).sum(2)
    den = torch.where(active, mass.sum(1), 1.0)
    side = gap[:, :K]
    factor = torch.where(side == 0, 0.25, 0.5 * torch.tanh(0.5 * side) / side)
    load = step / den[:, None] * factor
    probability = mass[active, 0] / den[active]
    need(
        (step >= 0).all()
        and torch.allclose(
            (load * side).sum(1)[active], probability - 0.5, atol=2e-14, rtol=0
        ),
        "DRIFT_PROBABILITY",
    )
    j = torch.arange(1, K + 1, dtype=torch.double)
    early = (load / j).sum(1)
    return scores, torch.stack((early, load.sum(1) - early), 1)


def decompose(model, normalized, preactivation, weights, scores, groups):
    """Account for the observed forecast at its own gate values. No ablation here."""
    linear = model.shared[0]
    out = model.readout
    need(
        isinstance(model.shared[1], torch.nn.SiLU)
        and isinstance(out, a.risk.SharedTimePassageReadout),
        "DRIFT_FORM",
    )
    weight = weights.to(normalized.device)

    def gaps(v):
        return v[[1, 5]].double() - v[[2, 6]].double()

    gate = (weight @ gaps(out.weight)) * torch.sigmoid(preactivation.double())
    contributions = (gate @ linear.weight.double()) * normalized.double()
    columns = [contributions[:, ids].sum(1) for ids in groups.values()]
    base = out.base_logits.double()
    columns.extend(
        (
            weight.sum(1) * (base[1] - base[2]),
            weight @ gaps(out.bias),
            gate @ linear.bias.double(),
        )
    )
    pieces = torch.stack(columns, 1).cpu().numpy()
    remainder = np.tanh(0.5 * scores) * 0.5 - pieces.sum(1)
    ok = np.isfinite(scores)
    need(
        np.isfinite(pieces).all() and (np.abs(remainder[ok]) < 2e-6).all(),
        "DRIFT_ACCOUNTING",
    )
    return np.column_stack((pieces, remainder)), contributions


def routes(profile, columns, reference):
    specs = d.donor.routes(profile)
    all_groups = d.compact_routes(profile, columns, specs)
    need(
        len(specs) == 14
        and all(len(ids) == reference[k]["compact"] for k, ids in all_groups.items()),
        "DRIFT_ROUTE_MAP",
    )
    use = {tf: all_groups["tf:" + tf] for tf in ("M5", "M15", "H1", "H4", "D1")}
    need(
        sorted(i for col in use.values() for i in col) == list(range(len(columns)))
        and len(columns) == 2947
        and len(use["M5"]) == 795
        and set(all_groups["native_D1"]) <= set(use["D1"]),
        "DRIFT_DISJOINT",
    )
    return use


def donor_history(pack, cols, tail):
    """The preceding tail is needed for the first 4096 issues of years 2 through 4."""
    ids = pack["source_rows"]
    times = pack["issue_ns"]
    need(
        len(ids) > LAG and np.all(np.diff(ids) == 1) and np.all(np.diff(times) > 0),
        "DRIFT_ORDER",
    )
    now = pack["values"][:, cols]
    if tail is None:
        before = now[:-LAG]
        offset = LAG
    else:
        values, last_id, last_time = tail
        need(
            len(values) == LAG and last_id + 1 == ids[0] and last_time < times[0],
            "DRIFT_BOUNDARY",
        )
        before = np.concatenate((values, now[:-LAG]))
        offset = 0
    return before, offset, (now[-LAG:].copy(), ids[-1], times[-1])


def exchanged(pack, sl, cols, history, offset):
    start = sl.start - offset
    original = pack["values"][sl]
    need(
        start >= 0
        and 0 < len(original) <= a.B
        and sl.start + len(original) <= len(history) + offset,
        "DRIFT_DONOR",
    )
    changed = original.copy()
    changed[:, cols] = history[start : start + len(original)]
    return changed


def probe(z, lag, target, clock):
    delta = d.loss_triplet(lag, target, clock) - d.loss_triplet(z, target, clock)
    return (
        delta / a.B,
        float((lag - z).abs().mean()),
        int(((lag - z).abs().amax((1, 2)) > 0).sum()),
    )


def reconcile(records, truth):
    changes, moves, changed = zip(*records, strict=True)
    delta = np.stack(changes)
    cols = ("timing", "ambiguity", "side", "total")
    need(
        len(records) == truth["batches"]
        and sum(changed) == truth["changed_rows"]
        and (delta > 0).sum(0).tolist() == truth["positive_blocks"]
        and float(np.mean(moves)) == truth["mean_abs_logit_change"]
        and dict(zip(cols, delta.mean(0).tolist(), strict=True))
        == truth["delta_nll_per_issue"],
        "DRIFT_PROBE",
    )
    return True


def conditional_probability(z):
    return np.exp(-np.logaddexp(0.0, -z))


def measure_month(axis, ids):
    a0, a1 = (axis[field][ids] for field in ("score", "lag"))
    p0, p1 = map(conditional_probability, (a0, a1))
    parts = axis["parts"][ids]
    need(
        len(a0) > 0
        and np.isfinite(a0).all()
        and np.isfinite(a1).all()
        and np.allclose(parts.sum(1), p0 - 0.5, atol=2e-14, rtol=0),
        "DRIFT_LEVEL",
    )
    # First measure all issued predictions, independently of observed prices.
    level = dict(
        rows=len(a0),
        original=dm.side._signs(a0),
        lagged=dm.side._signs(a1),
        mean_p_up=[float(p0.mean()), float(p1.mean())],
        mean_abs_move=float(np.abs(p1 - p0).mean()),
        changed=int((np.sign(a0) != np.sign(a1)).sum()),
        parts=parts.mean(0).tolist(),
    )
    take = np.isin(axis["control"][ids], (1, 2)) & (np.abs(axis["last"][ids]) == 1)
    up = axis["control"][ids][take] == 1
    need(up.any() and (~up).any(), "DRIFT_UNIQUE")
    contrast = parts[take][up].mean(0) - parts[take][~up].mean(0)
    original = dm.forecast_stats(a0[take], up)
    lagged = dm.forecast_stats(a1[take], up)
    need(abs(contrast.sum() - original["separation"]) < 2e-14, "DRIFT_CONTRAST")
    return dict(
        issued=level,
        rows=len(up),
        up=int(up.sum()),
        original=original,
        lagged=lagged,
        parts=contrast.tolist(),
        changed=int((np.sign(a0[take]) != np.sign(a1[take])).sum()),
    )


def drift_summary(months, keys):
    names = sorted(months)
    need(tuple(names) == b.MONTHS[1:], "DRIFT_MONTHS")
    rows = [months[m] for m in names]
    issued = [row["issued"] for row in rows]
    n = np.array([x["rows"] for x in issued])
    rates = np.array(
        [[x[arm]["up"] / x["rows"] for arm in ("original", "lagged")] for x in issued]
    )
    levels = np.array([x["mean_p_up"] for x in issued])
    parts = np.array([x["parts"] for x in issued])
    scores = [z["original"] for z in rows]
    lag = [z["lagged"] for z in rows]
    pairs = np.array([v["pairs"] for v in scores])
    wins = np.array(
        [[v["wins2"], recent["wins2"]] for v, recent in zip(scores, lag, strict=True)]
    )
    need(
        (pairs > 0).all()
        and (n > 0).all()
        and all(x["pairs"] == y["pairs"] for x, y in zip(scores, lag, strict=True)),
        "DRIFT_PAIRS",
    )

    def center(v):
        return v - np.average(v, axis=0, weights=n)

    def std(v):
        return np.sqrt(np.average(center(v) ** 2, axis=0, weights=n))

    between = std(levels)
    cov = np.average(center(levels)[:, 0, None] * center(parts), axis=0, weights=n)
    within = np.average([row["parts"] for row in rows], axis=0, weights=pairs)
    need(
        abs(cov.sum() - between[0] ** 2) < 1e-14
        and abs(
            within.sum() - np.average([v["separation"] for v in scores], weights=pairs)
        )
        < 2e-14,
        "DRIFT_PARTS",
    )

    def auc(sl):
        return (wins[sl].sum(0) / (2 * pairs[sl].sum())).tolist()

    # Identical calendar quarter draws for the two predictions, with the empty January preserved.
    draws = np.random.default_rng(b.SEED).integers(16, size=(b.DRAWS, 16))

    def sample(v):
        return np.pad(v, (1, 0)).reshape(16, 3).sum(1)[draws].sum(1)

    def interval(v):
        return np.quantile(v, [0.025, 0.975]).tolist()

    def resampled_sd(y):
        return np.sqrt(
            np.maximum(
                0.0, sample(y * y * n) / sample(n) - (sample(y * n) / sample(n)) ** 2
            )
        )

    annual = {}
    for year in a.TRAIN:
        sl = np.array([m.startswith(str(year)) for m in names])
        annual[str(year)] = auc(sl)
    return dict(
        monthly_auc=auc(slice(None)),
        annual_monthly_auc=annual,
        auc_change_interval=interval(
            sample(wins[:, 1] - wins[:, 0]) / (2 * sample(pairs))
        ),
        monthly_rate_sd=std(rates).tolist(),
        monthly_p_sd=between.tolist(),
        mean_p_sd_change_interval=interval(
            resampled_sd(levels[:, 1] - 0.5) - resampled_sd(levels[:, 0] - 0.5)
        ),
        rate_sd_change_interval=interval(
            resampled_sd(rates[:, 1]) - resampled_sd(rates[:, 0])
        ),
        level_covariance=dict(zip(keys, cov.tolist(), strict=True)),
        within_month_separation=dict(zip(keys, within.tolist(), strict=True)),
    )


def column_summary(months, sums, groups, columns, summary):
    names = sorted(months)
    n = np.array([months[key]["issued"]["rows"] for key in names])
    averages = np.stack([sums[key] for key in names]) / n[:, None]
    level = np.array([months[key]["issued"]["mean_p_up"][0] for key in names])
    cov = np.average(
        (level - np.average(level, weights=n))[:, None] * averages, axis=0, weights=n
    )
    need(
        all(
            abs(cov[ids].sum() - summary["level_covariance"][name]) < 1e-14
            for name, ids in groups.items()
        ),
        "DRIFT_COLUMNS",
    )
    return dict(columns=len(columns), covariance=cov.tolist(), route_indices=groups)


def yearly(
    model,
    pack,
    target,
    clock,
    visit,
    history,
    offset,
    groups,
    sums,
    device,
    *,
    exchanged_tf="M5",
):
    rows = []
    records = []
    cached = []
    input_layer = model.shared[0]

    def capture(layer, args, out):
        cached.append((args[0], out))

    for i, sl in enumerate(a.batches(len(clock))):
        if i in visit["visited"]:
            continue
        x0 = torch.from_numpy(pack["values"][sl]).to(device)
        alt = exchanged(pack, sl, groups[exchanged_tf], history, offset)
        hook = input_layer.register_forward_hook(capture)
        try:
            z = model(x0).cpu()
        finally:
            hook.remove()
        need(len(cached) == 1, "DRIFT_TAP")
        z1 = model(torch.from_numpy(alt).to(device)).cpu()
        c = clock[sl]
        if i in visit["probe"]:
            records.append(probe(z, z1, tuple(t[sl] for t in target), c))
        score, weights = score_at_hour(z, c)
        lag, _ = score_at_hour(z1, c)
        pieces, terms = decompose(model, *cached.pop(), weights, score, groups)
        valid = np.isfinite(score)
        issue = pack["issue_ns"][sl]
        need(
            np.array_equal(valid, np.isfinite(lag))
            and np.array_equal(valid, (c[:, 0] & c[:, 1 : K + 1].any(1)).numpy()),
            "DRIFT_MATCH",
        )
        month = issue.view("datetime64[ns]").astype("datetime64[M]")
        for m in np.unique(month[valid]):
            idx = torch.tensor(
                np.flatnonzero((month == m) & valid), device=terms.device
            )
            total = terms.index_select(0, idx).sum(0).cpu().numpy()
            sums[str(m)] = sums.get(str(m), 0) + total
        rows.append(
            dict(
                issue=issue,
                source_rows=pack["source_rows"][sl],
                last=pack["current_sign"][sl].astype(np.int64) - 1,
                control=dm.state(target[0][sl].numpy(), target[1][sl].numpy(), 12),
                score=score,
                lag=lag,
                parts=pieces,
            )
        )
    return dx.join(rows), records, 2 * len(rows)


def check_result(out, p):
    previous = read(p.get("blocks_result", p["parent_result"]))
    history = read(p["distance_result"])["unvisited"]
    diag = read(p["diagnosis_result"])
    anchors = previous["sections"]["control"]["available"]
    months = out["months"]
    names = tuple(out["columns"]["route_indices"])
    need(
        set(names) == {"M5", "M15", "H1", "H4", "D1"} and len(names) == 5,
        "DRIFT_CLOCKS",
    )
    # JSON is canonical and key-sorted, so projection order is explicit.
    keys = ("M5", "M15", "H1", "H4", "D1", *EXTRA)
    need(
        out["model_weights_unchanged"]
        is out["probe_replay"]
        is out["reference_replay"]
        is True
        and out["native_forwards"] == p["maximum_native_forwards"]
        and out["sequence_forwards"]
        == out["optimizer_updates"]
        == out["gradient_calls"]
        == 0
        and out["dev_scored"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is out["selection"]
        is out["training_authorized"]
        is False
        and out["checkpoint_sha256"] == previous["checkpoint_sha256"]
        and out["source_rows_sha256"]
        == previous["source_rows_sha256"]
        == history["source_rows_sha256"]
        and out["rows"] == history["rows"]
        and out["all"]["rows"] == 239936
        and out["all"]["original"]
        == history["by_minute"]["60"]["control"]["available"]["compact"]
        and out["all"]["issued"]["rows"]
        == sum(
            r["sides"]["unvisited"]["compact"]["by_minute"]["60"]["all_valid"]["rows"]
            for r in diag["years"].values()
        )
        and out["peak_rounding"] < 2e-6
        and out["keys"] == list(keys)
        and out["summary"] == drift_summary(months, keys),
        "DRIFT_FINAL",
    )
    for name, item in months.items():
        ref_month = anchors["months"][name]
        need(
            item["up"] == ref_month["up"]
            and item["rows"] == ref_month["rows"]
            and all(
                item["original"][k] == ref_month[k]
                for k in ("wins2", "pairs", "positive", "correct")
            ),
            "DRIFT_MONTH_REFERENCE",
        )
    cols = out["columns"]
    cov = np.array(cols["covariance"])
    need(
        len(cov) == cols["columns"] == 2947
        and np.isfinite(cov).all()
        and all(
            abs(cov[ids].sum() - out["summary"]["level_covariance"][key]) < 1e-14
            for key, ids in cols["route_indices"].items()
        ),
        "DRIFT_RECONCILE",
    )
    return True


@torch.no_grad()
def frozen(p, guard):
    models, provider, *first = w.build(p, guard)
    source = read(p["long_result"])
    opts = x.m.restore(p, guard, models, source, w.CHECKPOINT, 80)
    for m in models.values():
        m.eval()
    previous = read(p.get("blocks_result", p["parent_result"]))
    distance = read(p["distance_result"])
    diag = read(p["diagnosis_result"])
    columns = read(p["data_result"])["columns"]
    groups = routes(provider.profile, columns, diag["columns"])
    route = p["route"]
    need(route in (ROUTE, "tf:D1") and p["lag"] == LAG, "DRIFT_ONE_CLOCK")
    exchanged_tf = route.removeprefix("tf:")
    sums = {}
    parts = []
    probes = []
    tail = None
    calls = 0
    annual = {}
    for year in a.TRAIN:
        key = str(year)
        if year == a.TRAIN[0]:
            pack, target, clock = first
            del first
        else:
            pack, z, clock = w.partition(p, guard, year)
            target = a.tensors(z)
            del z
        need(
            np.array_equal(provider.issue_ns[pack["source_rows"]], pack["issue_ns"]),
            "DRIFT_SOURCE_ROWS",
        )
        history, offset, tail = donor_history(pack, groups[exchanged_tf], tail)
        part, records, count = yearly(
            models["compact"],
            pack,
            target,
            clock,
            p["blocks"][key],
            history,
            offset,
            groups,
            sums,
            "cuda:0",
            exchanged_tf=exchanged_tf,
        )
        calls += count
        cmp = distance["years"][key]["unvisited"]
        active = np.isfinite(part["score"])
        need(
            dx.sha(part["source_rows"]) == cmp["source_rows_sha256"]
            and dm.side._signs(part["score"][active])
            == diag["years"][key]["sides"]["unvisited"]["compact"]["by_minute"]["60"][
                "all_valid"
            ],
            "DRIFT_REFERENCE",
        )
        b.eligible(part, "control", False, cmp["by_minute"]["60"])
        annual[key] = measure_month(part, active)
        reconcile(records, diag["years"][key]["routes"][route]["compact"])
        parts.append(part)
        probes.extend(records)
        print("DRIFT", key, len(part["score"]), calls, flush=True)
        del pack, history, target, clock
    reconcile(probes, diag["interventions"][route]["compact"])
    axis = dx.join(parts)
    counts = b.supported_months(axis["issue"])
    need(
        previous["unvisited_by_month"] == counts
        and b.calendar(
            *b.eligible(
                axis, "control", False, distance["unvisited"]["by_minute"]["60"]
            ),
            support=tuple(counts),
        )
        == previous["sections"]["control"]["available"],
        "DRIFT_CALENDAR",
    )
    active = np.isfinite(axis["score"])
    calendar = axis["issue"].view("datetime64[ns]").astype("datetime64[M]")
    months = {
        key: measure_month(axis, active & (calendar == np.datetime64(key, "M")))
        for key in counts
    }
    keys = (*groups, *EXTRA)
    summary = drift_summary(months, keys)
    digest = w.digest(w.snapshot(models, opts, 80, source["trajectory"]))
    need(
        digest == source["final_sha256"]
        and all(not m.training for model in models.values() for m in model.modules())
        and all(
            v.grad is None for model in models.values() for v in model.parameters()
        ),
        "DRIFT_FROZEN",
    )
    out = dict(
        months=months,
        all=measure_month(axis, active),
        years=annual,
        keys=list(keys),
        summary=summary,
        columns=column_summary(months, sums, groups, columns, summary),
        peak_rounding=float(np.abs(axis["parts"][active, -1]).max()),
        rows=len(active),
        source_rows_sha256=dx.sha(axis["source_rows"]),
        probe_replay=True,
        reference_replay=True,
        checkpoint_sha256=digest,
        model_weights_unchanged=True,
        native_forwards=calls,
        sequence_forwards=0,
        gradient_calls=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        limitation="TRAIN only. One earlier input clock and the four current clocks need not form a physically observed path. Signed allocations hold observed timing and gates fixed. No removal, independent effect, fit or economic proof.",
    )
    check_result(out, p)
    return out


def measure(p, guard):
    with patch.object(torch.optim.AdamW, "step", dx.ci.ht.ea.ad.forbid):
        return frozen(p, guard)
