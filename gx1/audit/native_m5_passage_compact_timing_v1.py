"""Account for frozen +60 compact loss by realized hit time after forecasting."""

from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from gx1.audit import native_m5_passage_compact_d1_v1 as daily

m = daily.m
dx, dm = m.dx, m.dm
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_COMPACT_TIMING_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(daily.ROOT / "TERMINAL.json"),
    sha256="fff4396cb2babd3e089093712c5b03b6130c78f51ec92fa3398daf5c2c336d68",
)
GROUPS = ("first", "later")


def sources():
    return sorted(
        [
            *daily.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_compact_timing_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[daily.NAME.lower()]
    old = x.m.closed(policy, daily.NAME, PARENT)
    prev = read(lane["plan"], daily.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_compact_d1"]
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
        and old["plan"] == proof["plan"] == lane["plan"]
        and daily.check_result(old, prev)
        and proof["decision"] == "RETAIN_ORIGINAL_INPUTS_NO_SELECTION"
        and proof["prior_month_review"]["passed"] is False
        and proof["timing_support"]["horizon_sizes"] == [171030, 239936]
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and prev["factory"]["prior"]["delay_bars"] == 1
        and prev["distance"] == prev["factory"]["prior"]["threshold"] == 0.5
        and prev["minutes"] == [60]
        and prev["maximum_native_forwards"] == 2058
        and prev["maximum_invocations"] == 1
        and prev["output_names"] == []
        and prev["quarter_draws"] == m.b.DRAWS
        and prev["seed"] == m.b.SEED
        and prev["training_authorized"]
        is prev["TEST_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is False
        and prev["gradient_calls"]
        == prev["optimizer_updates"]
        == prev["sequence_forwards"]
        == 0,
        "TIMING_SCOPE",
    )
    changed = {
        str(h.REPO / s)
        for s in (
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
        "TIMING_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=daily.NAME
    )
    # All parent restrictions and inputs stay fixed. There is no donor pass.
    keep = {k: v for k, v in prev.items() if k not in ("route", "lag", "accounting")}
    return dict(
        keep,
        name=NAME,
        source_commit=head,
        runtime=runtime,
        qualification=qref,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_final=lane["final_archive"],
        parent_result=lane["result"],
        output_root=str(ROOT),
        maximum_native_forwards=1029,
        question="Which actual hit times account for the frozen within-month Brier loss at +60?",
        metrics="Prior to scoring issue one +60 forecast per row outside optimization. Post hoc split by +10 versus +15 through +60 hits, fixed whole-month eligible mean in both. Sum loss reductions, divide by all eligible rows, also report per-group means and within-month ranks. All years including 2023, paired 16-quarter percentiles. No selection.",
        stop="Replay the original 47 months, TRAIN row identity, step 80, +60 scores, +10 support and optimizer state. No training, DEV or TEST.",
        estimate="One frozen compact pass per unvisited batch. About two minutes.",
    )


def month(score, up, lead, original):
    need(
        score.shape == up.shape == lead.shape
        and score.ndim == 1
        and up.dtype == np.bool_
        and np.issubdtype(lead.dtype, np.integer)
        and np.all((lead >= 2) & (lead <= 12))
        and dm.forecast_stats(score, up) == original,
        "TIMING_ORIGINAL",
    )
    # This mean is retrospective. Crucially, it is shared by both groups.
    p = m.conditional_probability(score)
    level = original["mean_p_up"]
    delta = p - level
    gain = (level - up) ** 2 - (p - up) ** 2
    need(
        np.allclose(gain, 2 * delta * (up - level) - delta**2, rtol=0, atol=5e-16),
        "TIMING_GAIN",
    )
    out = {}
    for key, ids in zip(GROUPS, (lead == 2, lead > 2), strict=True):
        y = up[ids]
        out[key] = dict(
            rows=len(y),
            up=int(y.sum()),
            score=dm.forecast_stats(score[ids], y),
            gain_sum=float(gain[ids].sum()),
            variance_sum=float(np.square(delta[ids]).sum()),
            cross_sum=float(2 * np.dot(delta[ids], y - level)),
        )
    return out


def validate(groups, base):
    ref = base["original"]
    n = base["rows"]
    level = ref["mean_p_up"]
    need(
        set(groups) == set(GROUPS)
        and sum(g["rows"] for g in groups.values()) == n
        and sum(g["up"] for g in groups.values()) == base["up"],
        "TIMING_COUNTS",
    )
    for k in ("correct", "ties", "positive"):
        need(sum(g["score"][k] for g in groups.values()) == ref[k], "TIMING_CALLS")
    for k in ("brier", "log_loss", "mean_p_up"):
        need(
            abs(
                sum(g["rows"] * (g["score"][k] or 0.0) for g in groups.values()) / n
                - ref[k]
            )
            < 1e-14,
            "TIMING_LOSS",
        )
    for g in groups.values():
        b = g["score"]
        count, u = g["rows"], g["up"]
        baseline = u * (1 - level) ** 2 + (count - u) * level**2
        need(
            0 <= u <= count
            and b["pairs"] == u * (count - u)
            and 0 <= b["wins2"] <= 2 * b["pairs"]
            and g["variance_sum"] >= 0
            and abs(g["gain_sum"] - (g["cross_sum"] - g["variance_sum"])) < 1e-10
            and abs(g["gain_sum"] - (baseline - count * (b["brier"] or 0.0))) < 1e-10,
            "TIMING_DECOMPOSITION",
        )
    return True


def aggregate(months, which):
    entries = [v[which] for v in months.values()]
    denom = sum(g["rows"] for v in months.values() for g in v.values())
    n = sum(g["rows"] for g in entries)
    gain = sum(g["gain_sum"] for g in entries)
    pairs = sum(g["score"]["pairs"] for g in entries)
    wins = sum(g["score"]["wins2"] for g in entries)
    need(n > 0 and pairs > 0 and n < denom, "TIMING_SUPPORT")
    return dict(
        rows=n,
        up=sum(g["up"] for g in entries),
        correct=sum(g["score"]["correct"] for g in entries),
        pairs=pairs,
        auc=wins / (2 * pairs),
        gain=gain / n,
        contribution=gain / denom,
        variance=sum(g["variance_sum"] for g in entries) / denom,
        cross=sum(g["cross_sum"] for g in entries) / denom,
    )


def summarize(months):
    keys = sorted(months)
    need(tuple(keys) == m.b.MONTHS[1:], "TIMING_MONTHS")
    draws = np.random.default_rng(m.b.SEED).integers(16, size=(m.b.DRAWS, 16))

    def totals(values):
        return (
            np.pad(np.asarray(values, float), (1, 0))
            .reshape(16, 3)
            .sum(1)[draws]
            .sum(1)
        )

    def interval(x):
        return np.quantile(x, [0.025, 0.975]).tolist()

    sizes = totals([sum(g["rows"] for g in months[k].values()) for k in keys])
    summary = {}
    effects = []
    for name in GROUPS:
        rows = [months[k][name] for k in keys]
        effects.append(totals([z["gain_sum"] for z in rows]) / sizes)
        pairs = totals([z["score"]["pairs"] for z in rows])
        need((pairs > 0).all(), "TIMING_PAIRS")
        ranks = totals([z["score"]["wins2"] for z in rows]) / (2 * pairs)
        summary[name] = dict(
            **aggregate(months, name),
            contribution_interval=interval(effects[-1]),
            auc_interval=interval(ranks),
            years={
                str(y): aggregate(
                    {k: months[k] for k in keys if k.startswith(str(y))}, name
                )
                for y in a.TRAIN
            },
        )
    summary["combined_interval"] = interval(sum(effects))
    return summary


def check_result(out, p):
    previous = read(p["parent_result"])
    distance = read(p["distance_result"])
    data = out["months"]
    need(
        p["parent_terminal"] == PARENT
        and p["minutes"] == [60]
        and p["distance"] == 0.5
        and "lag" not in p
        and "route" not in p
        and "raw_tape" not in p["inputs"]
        and out["native_forwards"] == p["maximum_native_forwards"] == 1029
        and out["sequence_forwards"]
        == out["gradient_calls"]
        == out["optimizer_updates"]
        == 0
        and out["model_weights_unchanged"] is out["reference_replay"] is True
        and out["training_authorized"]
        is out["selection"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is False
        and out["rows"] == previous["rows"] == 262883
        and out["checkpoint_sha256"] == previous["checkpoint_sha256"]
        and out["source_rows_sha256"]
        == previous["source_rows_sha256"]
        == distance["unvisited"]["source_rows_sha256"]
        and data.keys() == previous["months"].keys()
        and all(validate(v, previous["months"][k]) for k, v in data.items())
        and out["summary"] == summarize(data),
        "TIMING_FINAL",
    )
    for y in (None, *a.TRAIN):
        root = distance if y is None else distance["years"][str(y)]
        history = root["unvisited"]["by_minute"]
        first, later = (
            out["summary"][k] if y is None else out["summary"][k]["years"][str(y)]
            for k in GROUPS
        )
        for k in ("rows", "up"):
            need(
                first[k] == history["10"]["control"]["available"][k]
                and first[k] + later[k] == history["60"]["control"]["available"][k],
                "TIMING_SUPPORT",
            )
    return True


def predict(model, pack, clock, visited, device):
    # No targets, lead times or previous forecasts enter the network or its mask.
    batches = []
    for i, sl in enumerate(a.batches(len(clock))):
        if i in visited:
            continue
        logits = model(torch.from_numpy(pack["values"][sl]).to(device)).cpu()
        score, _ = m.score_at_hour(logits, clock[sl])
        batches.append(dict(index=np.arange(sl.start, sl.stop), score=score))
    return dx.join(batches), len(batches)


@torch.no_grad()
def frozen(p, guard):
    models, provider, *first = w.build(p, guard)
    source = read(p["long_result"])
    opts = x.m.restore(p, guard, models, source, w.CHECKPOINT, 80)
    for model in models.values():
        model.eval()
    previous = read(p["parent_result"])
    distance = read(p["distance_result"])
    calls = 0
    parts = []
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
            "TIMING_CLOCK",
        )
        part, count = predict(
            models["compact"], pack, clock, p["blocks"][key]["visited"], "cuda:0"
        )
        calls += count
        ids = part.pop("index")
        end, code = (t.numpy()[ids] for t in target)
        part.update(
            issue=pack["issue_ns"][ids],
            source_rows=pack["source_rows"][ids],
            control=dm.state(end, code, 12),
            lead=end,
            last=pack["current_sign"][ids].astype(np.int64) - 1,
        )
        expected = distance["years"][key]["unvisited"]
        need(
            dx.sha(part["source_rows"]) == expected["source_rows_sha256"],
            "TIMING_ROW_ORDER",
        )
        m.b.eligible(part, "control", False, expected["by_minute"]["60"])
        parts.append(part)
        print("COMPACT_TIMING", year, len(ids), calls, flush=True)
        del pack, target, clock
    axis = dx.join(parts)
    m.b.eligible(axis, "control", False, distance["unvisited"]["by_minute"]["60"])
    calendar = axis["issue"].view("datetime64[ns]").astype("datetime64[M]")
    active = np.isfinite(axis["score"])
    take = np.isin(axis["control"], (1, 2)) & (np.abs(axis["last"]) == 1)
    need(
        active[take].all()
        and int(take.sum()) == 239936
        and int(active.sum()) == 262521,
        "TIMING_ELIGIBLE",
    )
    months = {}
    for key, entry in previous["months"].items():
        same = calendar == np.datetime64(key, "M")
        issued = axis["score"][same & active]
        need(
            dm.side._signs(issued) == entry["issued"]["original"]
            and m.conditional_probability(issued).mean()
            == entry["issued"]["mean_p_up"][0],
            "TIMING_ISSUED",
        )
        hit = same & take
        months[key] = month(
            axis["score"][hit],
            axis["control"][hit] == 1,
            axis["lead"][hit],
            entry["original"],
        )
    digest = w.digest(w.snapshot(models, opts, 80, source["trajectory"]))
    need(
        digest == source["final_sha256"]
        and all(
            not module.training
            for model in models.values()
            for module in model.modules()
        )
        and all(
            v.grad is None for model in models.values() for v in model.parameters()
        ),
        "TIMING_FROZEN",
    )
    out = dict(
        months=months,
        summary=summarize(months),
        rows=len(active),
        source_rows_sha256=dx.sha(axis["source_rows"]),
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
        limitation="Frozen TRAIN. Outcomes and the monthly mean are observed in hindsight. Only the original +60 score is issued. No deployable timing filter, independent forecast proof or economic conclusion.",
    )
    check_result(out, p)
    return out


def measure(p, guard):
    with patch.object(torch.optim.AdamW, "step", dx.ci.ht.ea.ad.forbid):
        return frozen(p, guard)
