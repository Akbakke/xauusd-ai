"""Frozen sequence vs compact within issue months, with a previous-month reference."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from gx1.audit import native_m5_passage_schedule_coverage_v1 as coverage

m = coverage.m
dx, dm = m.dx, m.dm
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_MONTHLY_SIDE_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(coverage.ROOT / "TERMINAL.json"),
    sha256="83aa825c2ddc265e8fa48e99524e670a7376976a831f06231f17664a398b08ad",
)
TF = ("M5", "M15", "H1", "H4", "D1")
YEARS = tuple(map(str, a.TRAIN))
ARMS = ("compact", "sequence")
MONTHS = m.b.MONTHS[1:]


def sources():
    return sorted(
        [
            *coverage.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_monthly_side_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[coverage.NAME.lower()]
    old = x.m.closed(policy, coverage.NAME, PARENT)
    prev = read(lane["plan"], coverage.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_schedule_coverage"]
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
        and coverage.check_result(old, prev)
        and proof["decision"]
        == "REJECT_ORIGINAL_EXTENSION_AS_REPRESENTATIVE_NO_SHIFT_SELECTION"
        and proof["sampling_review"]["passed"] is False
        and proof["forecast_review"]["checks"] == 511
        and tuple(a.base.TIMEFRAMES) == TF
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and prev["factory"]["prior"]["delay_bars"] == 1
        and prev["distance"] == prev["factory"]["prior"]["threshold"] == 0.5
        and prev["minutes"] == [1440]
        and prev["maximum_native_forwards"] == 0
        and prev["maximum_invocations"] == 1
        and prev["output_names"] == []
        and prev["training_authorized"]
        is prev["TEST_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is False
        and prev["gradient_calls"]
        == prev["optimizer_updates"]
        == prev["sequence_forwards"]
        == 0,
        "MONTHLY_SCOPE",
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
        "MONTHLY_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=coverage.NAME
    )
    original = read(prev["parent_plan"])
    daily = goal["evidence"]["passage_compact_d1"]
    distance = read(prev["distance_result"])
    keep = (
        "basis",
        "blocks",
        "data_result",
        "dev_scored",
        "distance",
        "distance_result",
        "execution",
        "factory",
        "gradient_calls",
        "long_result",
        "maximum_invocations",
        "optimizer_updates",
        "output_names",
        "scale_result",
        "selection",
        "sequence_result",
        "training_authorized",
        "years",
        "TEST_authorized",
    )
    inputs = {k: v for k, v in original["inputs"].items() if k != "raw_tape"}
    need(
        all(prev[k] == original[k] for k in keep)
        and all(inputs[k] == v for k, v in prev["inputs"].items())
        and original["clock_reference"] == daily["result"]
        and read(daily["result"])["source_rows_sha256"]
        == old["source_sha256"]["unvisited"]
        and distance["checkpoint_sha256"]
        == old["checkpoint_sha256"]
        == read(daily["result"])["checkpoint_sha256"]
        and original["inputs"] == read(original["diagnosis_plan"])["inputs"]
        and distance["native_forwards"] == 1365
        and len(inputs) == 12,
        "MONTHLY_INPUTS",
    )
    return dict(
        {k: prev[k] for k in keep},
        name=NAME,
        source_commit=head,
        runtime=runtime,
        qualification=qref,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_final=lane["final_archive"],
        parent_result=lane["result"],
        inputs=inputs,
        output_root=str(ROOT),
        origins=original["origins"],
        snapshot=original["snapshot"],
        clock_reference=daily["result"],
        original_plan=prev["parent_plan"],
        diagnosis_plan=original["diagnosis_plan"],
        minutes=[60],
        prior=prev["prior"],
        maximum_native_forwards=1365,
        maximum_sequence_forwards=1365,
        quarter_draws=m.b.DRAWS,
        seed=m.b.SEED,
        question="At frozen step 80 on TRAIN does sequence discriminate inside UTC issue months and improve upon last month's forecast level?",
        metrics="Replay both models at the original batch sizes. Check the 8192 panel logit digests and all yearly +60 totals. Original 0.5 M5 ATR. Outside optimizer rows, use all available forecasts to form the next month's reference before selecting unique hits with an adjacent nonzero last movement. Pool within-month pairs. Compare Brier to same-month mean on scored rows (diagnostic only) and Brier and log loss to prior month's available mean. Verify compact month records. Use paired resamples of sixteen intact quarters. Require positive lower 2.5 percentiles for AUC minus 0.5 and both previous-month gains and positive effects each year. Report both arms without selection.",
        stop="No change to weights or optimizer, no fit, gradients, blend, DEV or TEST. February 2021 has no previous reference. Do not fill missing months.",
        estimate="Same as frozen M5_DISTANCE without alternative labels. About 12 to 16 minutes.",
    )


def month(scores, control, last):
    """Only issued forecasts enter the mean used by the following month."""
    valid = np.isfinite(scores["sequence"])
    need(
        np.array_equal(valid, np.isfinite(scores["compact"]))
        and valid.any()
        and all(not np.isinf(v).any() for v in scores.values()),
        "MONTHLY_CLOCK",
    )
    levels = {
        arm: float(m.conditional_probability(scores[arm][valid]).mean()) for arm in ARMS
    }
    take = np.isin(control, [1, 2]) & (np.abs(last) == 1)
    y = control[take] == 1
    need(valid[take].all() and y.any() and (~y).any(), "MONTHLY_SUPPORT")
    return dict(
        issued=int(valid.sum()),
        rows=len(y),
        up=int(y.sum()),
        means=levels,
        last=dm.stats(last[take], y),
        **{arm: dm.forecast_stats(scores[arm][take], y) for arm in ARMS},
    )


def reference(row, arm, prior):
    need(0 < prior < 1 and 0 < row["up"] < row["rows"], "MONTHLY_PRIOR")
    freq = row["up"] / row["rows"]
    brier = freq * (1 - prior) ** 2 + (1 - freq) * prior**2
    ll = -freq * np.log(prior) - (1 - freq) * np.log1p(-prior)
    return np.array([brier - row[arm]["brier"], ll - row[arm]["log_loss"]])


def monthly_values(months, arm):
    need(tuple(sorted(months)) == MONTHS and arm in ARMS, "MONTHLY_PERIOD")
    values = []
    for i, key in enumerate(MONTHS):
        r = months[key]
        n = r["rows"]
        v = r[arm]
        within = reference(r, arm, v["mean_p_up"])[0]
        prior = (
            reference(r, arm, months[MONTHS[i - 1]]["means"][arm]) if i else np.zeros(2)
        )
        values.append(
            [
                n,
                v["wins2"],
                v["pairs"],
                n * within,
                n if i else 0,
                n * prior[0],
                n * prior[1],
            ]
        )
    return np.array(values)


def effects(t):
    rows, wins, pairs, level, n, brier, ll = np.moveaxis(t, -1, 0)
    need((n > 0).all() and (pairs > 0).all() and (rows >= n).all(), "MONTHLY_PAIRS")
    return np.stack(
        [wins / (2 * pairs) - 0.5, level / rows, brier / n, ll / n], axis=-1
    )


def summary(months):
    draws = np.random.default_rng(m.b.SEED).integers(16, size=(m.b.DRAWS, 16))
    intervals = {}
    out = {}
    for arm in ARMS:
        values = monthly_values(months, arm)
        q = np.pad(values, ((1, 0), (0, 0))).reshape(16, 3, -1).sum(1)
        annual = effects(q.reshape(4, 4, -1).sum(1))
        total = values.sum(0)
        bootstrap = effects(q[draws].sum(1))
        lo, hi = np.quantile(bootstrap, [0.025, 0.975], axis=0)
        primary = [0, 2, 3]
        intervals[arm] = bootstrap
        out[arm] = dict(
            rows=int(total[0]),
            previous_rows=int(total[4]),
            all=effects(total).tolist(),
            years={k: v.tolist() for k, v in zip(YEARS, annual, strict=True)},
            lower=lo.tolist(),
            upper=hi.tolist(),
            positive_months=(values[1:, 5:] > 0).sum(0).tolist(),
            stable=bool((lo[primary] > 0).all() and (annual[:, primary] > 0).all()),
        )
    delta = intervals["sequence"] - intervals["compact"]
    out["paired_effect_difference_interval"] = np.quantile(
        delta, [0.025, 0.975], axis=0
    ).tolist()
    return out


def verify(axis, expected):
    need(
        dx.sha(axis["source_rows"]) == expected["source_rows_sha256"], "MONTHLY_SOURCE"
    )
    scores = expected["by_minute"]["60"]["control"]["available"]
    take = np.isin(axis["control"], [1, 2]) & (np.abs(axis["last"]) == 1)
    y = axis["control"][take] == 1
    need(
        len(y) == scores["rows"]
        and int(y.sum()) == scores["up"]
        and dm.stats(axis["last"][take], y) == scores["last"]
        and all(dm.forecast_stats(axis[arm][take], y) == scores[arm] for arm in ARMS),
        "MONTHLY_REPLAY",
    )
    return take


def check_result(out, p):
    distance = read(p["distance_result"])
    previous = read(p["clock_reference"])
    months = out["months"]
    need(
        p["parent_terminal"] == PARENT
        and p["minutes"] == [60]
        and "raw_tape" not in p["inputs"]
        and out["native_forwards"]
        == out["sequence_forwards"]
        == p["maximum_native_forwards"]
        == p["maximum_sequence_forwards"]
        == 1365
        and out["gradient_calls"] == out["optimizer_updates"] == 0
        and out["model_weights_unchanged"] is out["reference_replay"] is True
        and out["training_authorized"]
        is out["selection"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is False
        and out["checkpoint_sha256"]
        == distance["checkpoint_sha256"]
        == previous["checkpoint_sha256"]
        and out["source_rows_sha256"] == distance["unvisited"]["source_rows_sha256"]
        and out["panel_logits_sha256"] == distance["panel_logits_sha256"]
        and out["rows"] == distance["unvisited"]["rows"] == 262883
        and sum(v["issued"] for v in months.values()) == 262521
        and sum(v["rows"] for v in months.values()) == 239936
        and out["summary"] == summary(months)
        and out["summary"]["sequence"]["previous_rows"] == 237655,
        "MONTHLY_RESULT",
    )
    for key, v in months.items():
        old = previous["months"][key]
        need(
            v["issued"] == old["issued"]["rows"]
            and v["means"]["compact"] == old["issued"]["mean_p_up"][0]
            and v["up"] == old["up"]
            and v["rows"] == old["rows"]
            and v["compact"] == old["original"],
            "MONTHLY_COMPACT",
        )
    return True


@torch.no_grad()
def replay(p, guard):
    """Return the original monthly measurements and their ordered, unvisited TRAIN axis."""
    models, provider, *first = w.build(p, guard)
    source = read(p["long_result"])
    opts = x.m.restore(p, guard, models, source, w.CHECKPOINT, 80)
    for model in models.values():
        model.eval()
    distance = read(p["distance_result"])
    hashes = {k: hashlib.sha256() for k in ARMS}
    calls = 0
    parts = []
    for y in a.TRAIN:
        key = str(y)
        if y == a.TRAIN[0]:
            pack, target, clock = first
            del first
        else:
            pack, z, clock = w.partition(p, guard, y)
            target = a.tensors(z)
            del z
        visit = p["blocks"][key]
        logits, count = dx.annual_logits(provider, pack, models)
        scores = {k: dm.issue_scores(v, clock)[0] for k, v in logits.items()}
        _, _, drift, extra = dx.panel_replay(
            models, provider, pack, target, clock, visit, scores, logits, hashes
        )
        expected = distance["years"][key]
        need(drift == expected["panel_drift"], "MONTHLY_PANEL")
        calls += count + extra
        end, code = (x0.numpy() for x0 in target)
        axis = dict(
            issue=pack["issue_ns"],
            source_rows=pack["source_rows"],
            control=dm.state(end, code, 12),
            last=pack["current_sign"].astype(np.int64) - 1,
            **{arm: v[:, dm.side.MINUTES.index(60)] for arm, v in scores.items()},
        )
        for part, ids in dx.d.cohort(visit, len(clock)).items():
            subset = dx.select(axis, ids)
            verify(subset, expected[part])
            if part == "unvisited":
                parts.append(subset)
        print("MONTHLY_SIDE", key, len(clock), calls, flush=True)
        del pack, target, clock, logits, scores, axis
    axis = dx.join(parts)
    take = verify(axis, distance["unvisited"])
    dates = axis["issue"].view("datetime64[ns]").astype("datetime64[M]")
    need(
        tuple(map(str, np.unique(dates))) == MONTHS
        and (np.diff(axis["issue"]) > 0).all(),
        "MONTHLY_AXIS",
    )
    months = {}
    for key in MONTHS:
        ids = dates == np.datetime64(key, "M")
        months[key] = month(
            {arm: axis[arm][ids] for arm in ARMS},
            axis["control"][ids],
            axis["last"][ids],
        )
    for arm in ARMS:
        # One independent rank computation grouped by issue month on all matched rows.
        measured = dm.timed(axis[arm][take], axis["control"][take] == 1, dates[take])
        need(
            measured["wins2"] == sum(v[arm]["wins2"] for v in months.values())
            and measured["pairs"] == sum(v[arm]["pairs"] for v in months.values()),
            "MONTHLY_RANK",
        )
    digest = w.digest(w.snapshot(models, opts, 80, source["trajectory"]))
    need(
        digest == source["final_sha256"]
        and all(
            not sub.training for model in models.values() for sub in model.modules()
        )
        and all(
            v.grad is None for model in models.values() for v in model.parameters()
        ),
        "MONTHLY_FROZEN",
    )
    out = dict(
        rows=len(dates),
        months=months,
        summary=summary(months),
        source_rows_sha256=dx.sha(axis["source_rows"]),
        panel_logits_sha256={k: v.hexdigest() for k, v in hashes.items()},
        checkpoint_sha256=digest,
        model_weights_unchanged=True,
        native_forwards=calls,
        sequence_forwards=calls,
        reference_replay=True,
        gradient_calls=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        effects=[
            "monthly_auc_minus_half",
            "same_month_scored_mean_brier_gain",
            "previous_issued_mean_brier_gain",
            "previous_issued_mean_log_gain",
        ],
        limitation="Frozen TRAIN. Issue time determines month. Previous month means use all valid unvisited forecasts before outcome filtering. Calendar blocks may overlap in inputs and outcomes. The model saw other TRAIN observations.",
    )
    return out, axis


def frozen(p, guard):
    out, _ = replay(p, guard)
    check_result(out, p)
    return out


def measure(p, guard):
    from unittest.mock import patch

    with patch.object(torch.optim.AdamW, "step", dx.ci.ht.ea.ad.forbid):
        return frozen(p, guard)
