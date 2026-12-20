"""Frozen first passage vs open-to-open and close-to-close facts on all five clocks."""

from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from gx1.audit import native_m5_passage_compact_timing_v1 as timing

m = timing.m
dx, dm = m.dx, m.dm
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_CLOSED_SIGNS_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(timing.ROOT / "TERMINAL.json"),
    sha256="8ad28b2983da03518980f8fca9b28d18c586998444f490c130c6d841c48f3257",
)
TF = ("M5", "M15", "H1", "H4", "D1")
FIELDS = tuple(tf + "_" + item for tf in TF for item in ("open", "close"))
GROUPS = ("all", "first", "later")


def sources():
    return sorted(
        [
            *timing.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_closed_signs_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[timing.NAME.lower()]
    old = x.m.closed(policy, timing.NAME, PARENT)
    prev = read(lane["plan"], timing.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_compact_timing"]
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
        and timing.check_result(old, prev)
        and proof["decision"] == "NO_TIMING_FILTER_NO_SELECTION"
        and proof["horizon_review"]["passed"] is False
        and proof["scored"] == 239936
        and tuple(a.base.TIMEFRAMES) == TF
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and prev["factory"]["prior"]["delay_bars"] == 1
        and prev["distance"] == prev["factory"]["prior"]["threshold"] == 0.5
        and prev["minutes"] == [60]
        and prev["maximum_native_forwards"] == 1029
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
        "SIGN_SCOPE",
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
        "SIGN_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=timing.NAME
    )
    raw = read(prev["diagnosis_plan"])["raw"]
    inputs = read(read(prev["data_result"])["plan"])["inputs"]
    tape = read(raw["raw_result"])
    need(
        raw == {k: inputs[k] for k in ("raw_tape", "raw_plan", "raw_result")}
        and raw["raw_tape"] == tape["target_tape"]
        and raw["raw_plan"] == tape["plan"]
        and a.base.FIT_END < tape["source_spec"]["cutoff_ns"] == a.base.TEST_START
        and tape["test_data_used"] is False
        and prev["inputs"]
        == {
            k: v
            for k, v in read(prev["diagnosis_plan"])["inputs"].items()
            if k != "raw_tape"
        },
        "SIGN_TAPE",
    )
    return dict(
        prev,
        name=NAME,
        source_commit=head,
        runtime=runtime,
        qualification=qref,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_final=lane["final_archive"],
        parent_result=lane["result"],
        clock_reference=prev["parent_result"],
        raw=raw,
        inputs=dict(prev["inputs"], raw_tape=raw["raw_tape"]),
        output_root=str(ROOT),
        fields=list(FIELDS),
        groups=list(GROUPS),
        maximum_native_forwards=1029,
        question="Do the ten last fully closed open and close signs agree with observed first side at +60 and the frozen forecast on identical rows?",
        metrics="Before scoring check all TRAIN source times, previous observed bars, gaps, sign masks, current return and candle projection. Replay original adjacent M5. Score unique +60 outcomes outside optimizer batches. Keep equality and unknown separate. Primary comparison where all ten move. Conditional UP frequency and predicted probability contrast for positive vs negative sign centered within issue month, weighted by n_plus*n_minus/n. Ten paired two-sided 0.25 to 99.75 percentiles using the same 10000 draws of 16 quarters. Require positive lower endpoint and positive contrast each year for consistent continuation. Also report first and later contributions descriptively. No ranking or selection of clocks.",
        stop="Require step 80, original monthly and yearly controls, same mask and source order, unchanged weights and optimizer, no future bar, no refit, no DEV scoring or TEST. Report correspondence failures before interpreting any signal.",
        estimate="One frozen compact pass per unvisited batch with as-of reconstruction. About 2 to 4 minutes.",
    )


def raw_clocks(tape):
    """Rebuild observed opens and closes directly from M5, without using future bins."""
    from gx1.contracts import market_state_native_m5_targets_v1 as native

    issue = tape.issue_ns
    origin = issue - a.base.BAR
    need(
        tape.cutoff_ns == a.base.FIT_END
        and np.all(np.diff(issue) > 0)
        and issue[-1] < tape.cutoff_ns
        and np.array_equal(tape.source_gap, np.r_[False, np.diff(issue) != a.base.BAR]),
        "SIGN_PREFIX",
    )
    for tf in TF:
        b = tape.bars_by_timeframe[tf]
        span = int(native.MULTI_TF_SHIFT[tf].value)
        phase = int(native.MULTI_TF_RESAMPLE_ORIGIN_OFFSET[tf].value)
        label = (origin - phase) // span * span + phase
        first = np.flatnonzero(np.r_[True, label[1:] != label[:-1]])
        last = np.r_[first[1:] - 1, len(issue) - 1]
        gap = np.logical_or.reduceat(tape.source_gap, first)
        gap[1:] |= np.diff(label[first]) != span
        n = int((label[first] + span < tape.cutoff_ns).sum())
        first, last = first[:n], last[:n]
        need(
            len(b.available_ns) == n
            and np.array_equal(b.bar_start_ns, label[first])
            and np.array_equal(b.available_ns, label[first] + span)
            and np.array_equal(b.open_available_ns, issue[first])
            and (issue[last] <= b.available_ns).all()
            and np.array_equal(b.source_gap, gap[:n])
            and np.array_equal(b.m5_count, last - first + 1)
            and np.array_equal(b.observed_previous, np.arange(n) > 0),
            "SIGN_RAW_CLOCK_" + tf,
        )
        for item, slot, pos in (("open", 0, first), ("close", 3, last)):
            price = tape.ohlc[pos, slot]
            known = getattr(b, "previous_" + item)
            direction = getattr(b, item + "_sign")
            need(
                np.array_equal(b.ohlc[:, slot], price)
                and np.isnan(known[0])
                and np.array_equal(known[1:], price[:-1])
                and direction[0] == 0
                and np.array_equal(direction[1:], np.sign(np.diff(price))),
                "SIGN_OBSERVED_" + tf,
            )
    return True


def asof(b, issue, stamps, tails):
    """Select only completed bars. Code 2 means no predecessor, zero is known."""
    idx = np.searchsorted(b.available_ns, issue, side="right") - 1
    need(
        len(issue) > 0
        and np.all(idx >= 0)
        and np.all(b.available_ns[idx] <= issue)
        and np.all(tails >= 0)
        and np.all(tails < len(stamps))
        and np.array_equal(stamps[tails], b.bar_start_ns[idx]),
        "SIGN_LAST_CLOSED",
    )
    observed = b.observed_previous[idx]
    values = np.stack([b.open_sign[idx], b.close_sign[idx]], axis=1)
    return idx, np.where(observed[:, None], values, 2).astype(np.int8)


def last_adjacent(issue, tape, rows):
    at = np.searchsorted(tape.issue_ns, issue)
    need(
        np.all(at < len(tape.issue_ns))
        and np.array_equal(tape.issue_ns[at], issue)
        and np.array_equal(tape.source_row[at], rows),
        "SIGN_RAW_JOIN",
    )
    prior = np.maximum(at - 1, 0)
    valid = (at > 0) & (tape.issue_ns[prior] + a.base.BAR == issue)
    sign = np.sign(tape.ohlc[at, 3] - tape.ohlc[prior, 3])
    return np.where(valid, sign, 2).astype(np.int64)


def closed_signs(tape, provider, pack, columns):
    issue, rows = pack["issue_ns"], pack["source_rows"]
    adjacent = last_adjacent(issue, tape, rows)
    need(
        np.array_equal(adjacent, pack["current_sign"].astype(np.int64) - 1)
        and np.array_equal(provider.issue_ns[rows], issue)
        and provider.input_ready[rows].all(),
        "SIGN_ADJACENT",
    )
    signs = []
    checks = {}
    for tf in TF:
        b = tape.bars_by_timeframe[tf]
        tails = provider.tf_tails[tf][rows]
        idx, s = asof(b, issue, provider.tf_times[tf], tails)
        if tf == "M5":
            need(
                np.array_equal(b.available_ns[idx], issue)
                and np.array_equal(adjacent, np.where(b.source_gap[idx], 2, s[:, 1])),
                "SIGN_M5",
            )
        signs.append(s)
        gaps = b.source_gap[idx]
        info = dict(
            issues=len(rows),
            known=int((s[:, 1] != 2).sum()),
            gap=int(gaps.sum()),
            max_age_minutes=int((issue - b.available_ns[idx]).max() // 60000000000),
        )
        names = provider.profile["physical_field_names"]["mtf"]
        for field, label in (
            ("ret_1", "ret"),
            ("mtf_candle_raw_close_change_local_geometry", "geometry"),
        ):
            actual = provider.tf_values[tf][tails, names.index(field)]
            local = (
                "ret_1" if label == "ret" else "candle.raw_close_change_local_geometry"
            )
            name = "snapshot:" + ("signal:" + local if tf == "M5" else tf + ":" + field)
            need(
                np.isfinite(actual).all()
                and np.array_equal(actual, pack["values"][:, columns.index(name)]),
                "SIGN_COMPACT_" + tf,
            )
            diff = (np.sign(actual) != s[:, 1]) & (s[:, 1] != 2)
            info[label] = dict(
                disagree=int(diff.sum()),
                at_gap=int((diff & gaps).sum()),
                opposite=int((diff & (np.sign(actual) * s[:, 1] == -1)).sum()),
                value_zero=int((diff & (actual == 0)).sum()),
                price_equal=int((diff & (s[:, 1] == 0)).sum()),
            )
        checks[tf] = info
    return np.column_stack(signs), checks


def masks(axis):
    known = np.isin(axis["control"], (1, 2))
    last = axis["last"]
    signs = axis["signs"]
    need(
        signs.shape == (len(last), len(FIELDS))
        and np.isin(signs, (-1, 0, 1, 2)).all()
        and np.isin(last, (-1, 0, 1, 2)).all()
        and np.isfinite(axis["score"][known]).all()
        and np.all((last == 2) | (last == signs[:, 1])),
        "SIGN_COVERAGE",
    )
    typical = known & (np.abs(last) == 1)
    actual = known & (np.abs(signs[:, 1]) == 1)
    joint = known & (np.abs(signs) == 1).all(1)
    return known, typical, actual, joint


def coverage(axis):
    known, typical, actual, joint = masks(axis)
    last = axis["last"]
    signs = axis["signs"]

    def report(ids):
        score = axis["score"][ids]
        up = axis["control"][ids] == 1
        s = signs[ids, 1]
        return dict(
            rows=len(up),
            up=int(up.sum()),
            compact=dm.forecast_stats(score, up),
            m5=dm.stats(s, up) if np.all(np.abs(s) == 1) else None,
            source_rows_sha256=dx.sha(axis["source_rows"][ids]),
        )

    return dict(
        unique=report(known),
        adjacent=report(typical),
        observed=report(actual),
        gap_additions=report(actual & ~typical),
        matched=report(joint),
        missing_adjacent=int((known & (last == 2)).sum()),
        equal_adjacent=int((known & (last == 0)).sum()),
        excluded_unknown=int((known & (signs == 2).any(1)).sum()),
        excluded_equal_known=int(
            (known & ~(signs == 2).any(1) & (signs == 0).any(1)).sum()
        ),
        signs={
            key: np.bincount(signs[known, i] + 1, minlength=4).tolist()
            for i, key in enumerate(FIELDS)
        },
    )


def cell(s, up, score):
    """One common row set. Retain margins for an independent recalculation."""
    need(
        s.shape == (len(up), len(FIELDS))
        and score.shape == up.shape
        and up.dtype == np.bool_
        and np.all(np.abs(s) == 1)
        and np.isfinite(score).all(),
        "SIGN_CELL",
    )
    plus = s > 0
    p = m.conditional_probability(score)
    return dict(
        rows=len(up),
        up=int(up.sum()),
        positive=plus.sum(0).tolist(),
        both=plus[up].sum(0).tolist(),
        sum_p=float(p.sum()),
        plus_p=(plus * p[:, None]).sum(0).tolist(),
        compact=dm.forecast_stats(score, up),
    )


def monthly(axis, reference):
    known, typical, actual, joint = masks(axis)
    dates = axis["issue"].view("datetime64[ns]").astype("datetime64[M]")
    need(
        tuple(sorted(reference)) == m.b.MONTHS[1:]
        and np.all((axis["lead"][known] >= 2) & (axis["lead"][known] <= 12)),
        "SIGN_MONTHS",
    )
    months = {}
    for key, old in reference.items():
        current = dates == np.datetime64(key, "M")
        ref = current & typical
        need(
            dm.forecast_stats(axis["score"][ref], axis["control"][ref] == 1)
            == old["original"],
            "SIGN_PREVIOUS_MONTH",
        )
        use = current & joint
        first = axis["lead"] == 2
        months[key] = {
            name: cell(
                axis["signs"][ids], axis["control"][ids] == 1, axis["score"][ids]
            )
            for name, ids in zip(GROUPS, (use, use & first, use & ~first), strict=True)
        }
    need(
        sum(v["all"]["rows"] for v in months.values()) == int(joint.sum()),
        "SIGN_RETAIN_ALL",
    )
    return months


def measures(records):
    n = np.array([r["rows"] for r in records], np.int64)[:, None]
    u = np.array([r["up"] for r in records], np.int64)[:, None]
    y = np.array([r["positive"] for r in records], np.int64)
    yes = np.array([r["both"] for r in records], np.int64)
    total = np.array([r["sum_p"] for r in records])[:, None]
    prob = np.array([r["plus_p"] for r in records])
    need(
        y.shape == yes.shape == prob.shape == (len(records), len(FIELDS))
        and (n > 0).all()
        and ((yes >= 0) & (yes <= u) & (yes <= y) & (n - u - y + yes >= 0)).all()
        and (
            (prob >= 0) & (prob <= y) & (total - prob >= 0) & (total - prob <= n - y)
        ).all(),
        "SIGN_MARGINS",
    )
    # Sum of within-month cross products divided by sign sum of squares.
    weight = y * (n - y) / n
    real = yes - u * y / n
    predicted = prob - total * y / n
    correct = n - u - y + 2 * yes
    return n[:, 0], weight, real, predicted, correct


def summary(months):
    keys = sorted(months)
    need(tuple(keys) == m.b.MONTHS[1:], "SIGN_PERIOD")
    quarters = np.arange(1, 48) // 3
    draws = np.random.default_rng(m.b.SEED).integers(16, size=(m.b.DRAWS, 16))
    out = {}
    for name in GROUPS:
        records = [months[k][name] for k in keys]
        n, w, real, pred, correct = measures(records)

        def stats(ids):
            div = w[ids].sum(0)
            need((div > 0).all(), "SIGN_BOTH_SIDES")
            return dict(
                rows=int(n[ids].sum()),
                actual=(real[ids].sum(0) / div).tolist(),
                forecast=(pred[ids].sum(0) / div).tolist(),
                correct=correct[ids].sum(0).tolist(),
                compact_correct=sum(
                    r["compact"]["correct"]
                    for r, take in zip(records, ids, strict=True)
                    if take
                ),
                compact_monthly_auc=sum(
                    r["compact"]["wins2"]
                    for r, take in zip(records, ids, strict=True)
                    if take
                )
                / (
                    2
                    * sum(
                        r["compact"]["pairs"]
                        for r, take in zip(records, ids, strict=True)
                        if take
                    )
                ),
            )

        v = stats(quarters >= 0)
        v["years"] = {str(y): stats(quarters // 4 == y - 2021) for y in a.TRAIN}
        if name == "all":

            def resample(arr):
                block = np.pad(arr, ((1, 0), (0, 0))).reshape(16, 3, len(FIELDS)).sum(1)
                return block[draws].sum(1)

            den = resample(w)
            need((den > 0).all(), "SIGN_RESAMPLE")
            lo, hi = np.quantile(resample(real) / den, [0.0025, 0.9975], axis=0)
            v["lower"], v["upper"] = lo.tolist(), hi.tolist()
            v["consistent"] = (
                (lo > 0)
                & (np.array([a["actual"] for a in v["years"].values()]) > 0).all(0)
            ).tolist()
        out[name] = v
    return out


def check_result(out, p):
    previous = read(p["parent_result"])
    distance = read(p["distance_result"])
    coverage = out["coverage"]
    need(
        p["parent_terminal"] == PARENT
        and p["minutes"] == [60]
        and p["distance"] == 0.5
        and p["fields"] == list(FIELDS)
        and "raw_tape" in p["inputs"]
        and out["native_forwards"] == p["maximum_native_forwards"] == 1029
        and out["sequence_forwards"]
        == out["gradient_calls"]
        == out["optimizer_updates"]
        == 0
        and out["model_weights_unchanged"]
        is out["reference_replay"]
        is out["source_bars_replayed"]
        is True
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
        and out["summary"] == summary(out["months"])
        and out["summary"]["all"]["rows"]
        == coverage["matched"]["rows"]
        == out["summary"]["first"]["rows"] + out["summary"]["later"]["rows"]
        and coverage["unique"]["rows"] == 241636
        and coverage["adjacent"]["rows"] == 239936,
        "SIGN_FINAL",
    )
    for y in (None, *a.TRAIN):
        root = distance if y is None else distance["years"][str(y)]
        control = root["unvisited"]["by_minute"]["60"]["control"]
        base = control["available"]
        row = coverage if y is None else out["years"][str(y)]["coverage"]
        actual = row["observed"]
        legacy = row["adjacent"]
        unique = row["unique"]["rows"]
        need(
            legacy["rows"] == base["rows"]
            and legacy["up"] == base["up"]
            and legacy["compact"] == base["compact"]
            and legacy["m5"] == base["last"]
            and actual["rows"] == legacy["rows"] + row["gap_additions"]["rows"]
            and unique
            == sum(control["classes"][1:3])
            == legacy["rows"] + row["missing_adjacent"] + row["equal_adjacent"]
            and unique
            == row["matched"]["rows"]
            + row["excluded_unknown"]
            + row["excluded_equal_known"]
            and all(sum(c) == unique for c in row["signs"].values()),
            "SIGN_RECOVERY",
        )
    return True


@torch.no_grad()
def frozen(p, guard):
    models, provider, *first = w.build(p, guard)
    source = read(p["long_result"])
    opts = x.m.restore(p, guard, models, source, w.CHECKPOINT, 80)
    for model in models.values():
        model.eval()
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = a.source._dynamic_train_prefix(
        a.base.raw_owner.load_tape({"inputs": p["raw"]}), a.base.FIT_END
    )
    guard["active_inputs"] = []
    verified = raw_clocks(tape)
    reference = read(p["clock_reference"])
    distance = read(p["distance_result"])
    columns = read(p["data_result"])["columns"]
    need(
        len(columns) == 2947
        and len(provider.profile["local_specialists"]) == 8
        and len(provider.profile["native_xau_d1_context_fields"]) == 4,
        "SIGN_ALL_FAMILIES",
    )
    calls = 0
    parts = []
    years = {}
    for year in a.TRAIN:
        key = str(year)
        if year == a.TRAIN[0]:
            pack, target, clock = first
            del first
        else:
            pack, z, clock = w.partition(p, guard, year)
            target = a.tensors(z)
            del z
        signs, checks = closed_signs(tape, provider, pack, columns)
        part, count = timing.predict(
            models["compact"], pack, clock, p["blocks"][key]["visited"], "cuda:0"
        )
        calls += count
        ids = part.pop("index")
        end, code = (t.numpy()[ids] for t in target)
        part.update(
            issue=pack["issue_ns"][ids],
            source_rows=pack["source_rows"][ids],
            signs=signs[ids],
            control=dm.state(end, code, 12),
            lead=end,
            last=pack["current_sign"][ids].astype(np.int64) - 1,
        )
        expected = distance["years"][key]["unvisited"]
        need(
            dx.sha(part["source_rows"]) == expected["source_rows_sha256"],
            "SIGN_ROW_ORDER",
        )
        m.b.eligible(part, "control", False, expected["by_minute"]["60"])
        years[key] = dict(coverage=coverage(part), clocks=checks)
        parts.append(part)
        print("CLOSED_SIGNS", year, len(ids), calls, flush=True)
        del pack, target, clock
    axis = dx.join(parts)
    m.b.eligible(axis, "control", False, distance["unvisited"]["by_minute"]["60"])
    months = monthly(axis, reference["months"])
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
        "SIGN_FROZEN",
    )
    out = dict(
        months=months,
        summary=summary(months),
        coverage=coverage(axis),
        years=years,
        rows=len(axis["issue"]),
        source_rows_sha256=dx.sha(axis["source_rows"]),
        source_bars_replayed=verified,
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
        limitation="Frozen TRAIN. Sign counts are down, equal, up, unknown. Conditional on realized unique hits. Hit time unavailable at issue. Marginal association is not causal attribution or proof of edge. The sign observations do not change any forecast.",
    )
    check_result(out, p)
    return out


def measure(p, guard):
    with patch.object(torch.optim.AdamW, "step", dx.ci.ht.ea.ad.forbid):
        return frozen(p, guard)
