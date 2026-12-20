"""Separate TRAIN target windows and test the original sign-matched ranking."""

from pathlib import Path

import numpy as np

from gx1.audit import native_m5_passage_sign_offsets_v1 as offsets

m = offsets.m
dx, dm = m.dx, m.dm
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_PURGED_SIDE_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(offsets.ROOT / "TERMINAL.json"),
    sha256="af0ac816c8eec9fa22a1eb50838b313625f7dc7ef04914637aaff26b42507072",
)
TF = ("M5", "M15", "H1", "H4", "D1")
YEARS = tuple(map(str, a.TRAIN))
ARMS = ("compact", "sequence")
MONTHS = offsets.MONTHS
OFFSETS = offsets.OFFSETS
GAP = 288


def sources():
    return sorted(
        [
            *offsets.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_purged_side_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[offsets.NAME.lower()]
    old = x.m.closed(policy, offsets.NAME, PARENT)
    prev = read(lane["plan"], offsets.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_sign_offsets"]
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
        and offsets.check_result(old, prev)
        and proof["decision"] == "REJECT_STABILITY_ACROSS_SIGNS_AND_OFFSETS"
        and proof["scored"] == 239936
        and proof["validation"]["checks"] == 713
        and tuple(a.base.TIMEFRAMES) == TF
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and prev["factory"]["prior"]["delay_bars"] == 1
        and prev["distance"] == prev["factory"]["prior"]["threshold"] == 0.5
        and prev["minutes"] == [60]
        and prev["maximum_native_forwards"] == prev["maximum_sequence_forwards"] == 1365
        and prev["maximum_invocations"] == 1
        and prev["output_names"] == [offsets.SCORES]
        and prev["training_authorized"]
        is prev["TEST_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is False
        and prev["gradient_calls"] == prev["optimizer_updates"] == 0,
        "PURGE_SCOPE",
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
        "PURGE_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=offsets.NAME
    )
    payload = old["outputs"][offsets.SCORES]["arrays"]
    schedule = goal["evidence"]["passage_schedule_coverage"]
    need(
        proof["score_archive"] == payload
        and old["score_readback"] is True
        and old["source_rows_sha256"] == schedule["source_sha256"]["unvisited"]
        and old["checkpoint_sha256"] == schedule["checkpoint_sha256"]
        and prev["blocks"] == read(schedule["plan"])["blocks"]
        and a.base.H == GAP
        and a.B == 256
        and prev["seed"] == m.b.SEED
        and prev["quarter_draws"] == m.b.DRAWS,
        "PURGE_IDS",
    )
    axes = {
        k: v["axis"]
        for k, v in read(prev["data_result"])["years"].items()
        if k in YEARS
    }
    visited, rest = positions(axes, prev["blocks"])
    need(
        len(visited) == 20480
        and len(rest) == 262883
        and dx.sha(visited) == read(prev["long_result"])["visited_rows_sha256"]
        and dx.sha(rest) == old["source_rows_sha256"],
        "PURGE_AXIS",
    )
    keep = (
        "basis",
        "blocks",
        "data_result",
        "dev_scored",
        "distance",
        "execution",
        "gradient_calls",
        "long_result",
        "maximum_invocations",
        "optimizer_updates",
        "scale_result",
        "selection",
        "sequence_result",
        "training_authorized",
        "years",
        "TEST_authorized",
        "prior",
        "minutes",
        "quarter_draws",
        "seed",
        "blocks_result",
        "offsets",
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
        schedule_plan=schedule["plan"],
        monthly_result=prev["parent_result"],
        axes=axes,
        gap=GAP,
        inputs={offsets.SCORES: payload},
        output_root=str(ROOT),
        output_names=[],
        maximum_native_forwards=0,
        maximum_sequence_forwards=0,
        question="Does the sign-matched +60 sequence ranking remain after separating all TRAIN target windows from optimizer batches?",
        metrics="One fixed exclusion before looking at outcomes. Retain issues more than 288 original positions from every visited issue across year boundaries. Replay full +60 control and measure exact same-sign AUC within UTC months on retained rows, both signs, all twelve offsets, years and paired quarter draws as before. Also condition on same UTC issue date. Require original stability and a positive lower 2.5 percentile and all years above half for the daily same-sign AUC. Separate target windows only. Shared inputs, normalization, prior and other training history remain.",
        stop="One immutable SIGN_OFFSETS score archive. No model or new data, optimizer, fit, resampling of training rows, selected lags, selection, DEV or TEST.",
        estimate="CPU-only summary of 262883 stored comparisons under the frozen guards. About 10 to 40 seconds.",
    )


def positions(axes, blocks):
    used = []
    other = []
    for year in YEARS:
        meta = axes[year]
        rows = np.arange(
            meta["first_source_row"], meta["last_source_row"] + 1, dtype=np.int64
        )
        need(
            len(rows) == meta["rows"] and dx.sha(rows) == meta["source_rows_sha256"],
            "PURGE_CONTIGUOUS",
        )
        cohort = dx.d.cohort(blocks[year], len(rows))
        used.append(rows[cohort["visited"]])
        other.append(rows[cohort["unvisited"]])
    used, other = map(np.concatenate, (used, other))
    need(
        (np.diff(np.sort(np.r_[used, other])) == 1).all()
        and (np.diff(used) > 0).all()
        and (np.diff(other) > 0).all(),
        "PURGE_PARTITION",
    )
    return used, other


def separated(source, issue, used):
    """Two-sided exclusion. Adjacent observed unvisited timestamps bound the unseen edges."""
    need(
        len(used) > 0
        and len(issue) == len(source)
        and (np.diff(used) > 0).all()
        and (np.diff(source) > 0).all()
        and (np.diff(issue) >= a.base.BAR).all()
        and (issue % a.base.BAR == 0).all()
        and not np.isin(source, used).any(),
        "PURGE_CLOCK",
    )
    i = np.searchsorted(used, source)
    prior = i > 0
    after = i < len(used)
    take = np.ones(len(source), bool)
    take[prior] &= source[prior] - used[i[prior] - 1] > GAP
    take[after] &= used[i[after]] - source[after] > GAP
    need(take.any(), "PURGE_EMPTY")
    distances = []
    # First unvisited after an earlier training row is strictly later than it.
    # Last unvisited before a later training row is strictly earlier than it.
    for side in (True, False):
        mask = take & (prior if side else after)
        if mask.any():
            edges = used[i[mask] - int(side)]
            idx = np.searchsorted(source, edges) - (0 if side else 1)
            need(((idx >= 0) & (idx < len(source))).all(), "PURGE_BOUND")
            gap = (issue[mask] - issue[idx]) * (1 if side else -1)
            distances.append(int(gap.min()))
    lower = min(distances)
    need(lower >= GAP * a.base.BAR, "PURGE_WINDOW")
    return take, lower


def stratify(axis, ids):
    return offsets.groups(
        {k: axis[k][ids] for k in ARMS}, axis["control"][ids] == 1, axis["last"][ids]
    )


def monthly_grid(axis, keep):
    ids = np.flatnonzero(keep)
    issue = axis["issue"][ids]
    phase = offsets.split(issue)
    date = issue.view("datetime64[ns]").astype("datetime64[D]")
    months = date.astype("datetime64[M]")
    need(tuple(map(str, np.unique(months))) == MONTHS, "PURGE_MONTHS")

    def aggregate(part):
        return stratify(axis, ids[part])

    table = {}
    for key in MONTHS:
        sel = np.flatnonzero(months == np.datetime64(key, "M"))
        grid = [aggregate(sel)] + [aggregate(sel[phase[sel] == j]) for j in range(12)]
        cuts = 1 + np.flatnonzero(np.diff(date[sel].astype(np.int64)))
        days = [aggregate(v) for v in np.split(sel, cuts)]
        daily = offsets.rows_checked(days)
        table[key] = dict(
            grid=grid,
            days=len(days),
            day_counts=daily.sum(0).tolist(),
            without_same_sign_pair=sum(
                v[g][0] for v in days for g in (1, 2) if v[g][2] == 0
            ),
        )
    return dict(months=table, pooled=[aggregate(phase == i) for i in range(12)])


def summary(table, original):
    grid = []
    daily = []
    counts = []
    full = []
    for k in MONTHS:
        v = table["months"][k]
        entries = np.asarray(v["grid"], dtype=np.int64)
        need(
            np.array_equal(entries[0, :, :2], entries[1:, :, :2].sum(0)), "PURGE_CELLS"
        )
        grid.append(offsets.rows_checked(entries))
        d = np.array(v["day_counts"], dtype=np.int64)
        need(
            d.shape == (5, 3)
            and (d >= 0).all()
            and (d[:, 1:] <= 2 * d[:, 0, None]).all()
            and np.array_equal(d[1] + d[2], d[3])
            and np.array_equal(d[3] + d[4], d[0])
            and (d[:, 0] <= grid[-1][0, :, 0]).all(),
            "PURGE_DAYS",
        )
        daily.append(d)
        full.append(offsets.rows_checked([original["months"][k]["all"]])[0])
        counts.append([entries[0, 0, 0], v["days"], v["without_same_sign_pair"]])
    grid = np.stack(grid)
    daily = np.stack(daily)
    pooled = offsets.rows_checked(table["pooled"])
    need((grid[:, 1:, :, 0].sum(0) <= pooled[:, :, 0]).all(), "PURGE_POOLS")
    out = offsets.summarize(grid, pooled)
    q = np.pad(daily, ((1, 0), (0, 0), (0, 0))).reshape(16, 3, 5, 3).sum(1)
    draws = np.random.default_rng(m.b.SEED).integers(16, size=(m.b.DRAWS, 16))
    lo, hi = np.quantile(offsets.rates(q[draws].sum(1)), [0.025, 0.975], axis=0)
    years = offsets.rates(q.reshape(4, 4, 5, 3).sum(1))
    touched = np.stack(full) - grid[:, 0]
    need(
        (touched >= 0).all() and (touched[:, :, 1:] <= 2 * touched[:, :, [0]]).all(),
        "PURGE_EXCLUDED",
    )
    out["rows"], out["days"], out["daily_unpaired_rows"] = np.sum(counts, 0).tolist()
    out["daily_pairs"] = daily.sum(0)[:, 0].tolist()
    out["pairs_touching_excluded"] = touched.sum(0)[:, 0].tolist()
    for i, arm in enumerate(ARMS):
        v = out[arm]
        v["daily"] = dict(
            auc=offsets.rates(daily.sum(0))[:, i].tolist(),
            lower=lo[:, i].tolist(),
            upper=hi[:, i].tolist(),
            years=dict(zip(YEARS, years[:, :, i].tolist(), strict=True)),
        )
        v["touching_excluded"] = offsets.rates(touched.sum(0))[:, i].tolist()
        v["passes"] = bool(
            v["stable"] and lo[3, i] > 0.5 and (years[:, 3, i] > 0.5).all()
        )
    return out


def check_result(out, p):
    parent = read(p["parent_result"])
    need(
        p["parent_terminal"] == PARENT
        and p["gap"] == GAP
        and p["minutes"] == [60]
        and list(p["inputs"]) == [offsets.SCORES]
        and p["inputs"][offsets.SCORES] == parent["outputs"][offsets.SCORES]["arrays"]
        and out["source_rows_sha256"] == parent["source_rows_sha256"]
        and out["checkpoint_sha256"] == parent["checkpoint_sha256"]
        and out["model_weights_unchanged"] is out["reference_replay"] is True
        and out["training_authorized"]
        is out["selection"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is out["checkpoint_loaded"]
        is False
        and out["gradient_calls"]
        == out["optimizer_updates"]
        == out["native_forwards"]
        == out["sequence_forwards"]
        == p["maximum_native_forwards"]
        == p["maximum_sequence_forwards"]
        == 0
        and out["minimum_separation_ns"] >= GAP * a.base.BAR
        and out["retained"] + out["excluded"] == 262883
        and out["summary"] == summary(out["ledger"], parent["ledger"])
        and out["summary"]["rows"] + out["excluded_scored"] == 239936
        and out["summary"]["rows"] == sum(v["scored"] for v in out["years"].values()),
        "PURGE_RESULT",
    )
    return True


def measure(p, guard):
    old = read(p["parent_result"])
    record = old["outputs"][offsets.SCORES]
    axis = a.load_named(p["inputs"][offsets.SCORES], guard, offsets.FIELDS)
    offsets.check_arrays(axis, record, axis)
    used, remaining = positions(p["axes"], p["blocks"])
    issue = axis["issue"]
    need(
        np.array_equal(remaining, axis["source_rows"])
        and dx.sha(remaining) == old["source_rows_sha256"],
        "PURGE_JOIN",
    )
    # Eligibility uses only issue order and the fixed TRAIN membership.
    far, lower = separated(remaining, issue, used)
    valid = np.isin(axis["control"], [1, 2]) & (np.abs(axis["last"]) == 1)
    ref = read(p["blocks_result"])["sections"]["control"]["available"]
    need(offsets.ledger(axis, valid, ref) == old["ledger"], "PURGE_REPLAY")
    scored = valid & far
    ledger = monthly_grid(axis, scored)
    years = {}
    for k, meta in p["axes"].items():
        ids = (remaining >= meta["first_source_row"]) & (
            remaining <= meta["last_source_row"]
        )
        need(
            np.all(
                issue[ids].view("datetime64[ns]").astype("datetime64[Y]")
                == np.datetime64(k, "Y")
            ),
            "PURGE_YEAR",
        )
        years[k] = dict(
            available=int(ids.sum()),
            retained=int((ids & far).sum()),
            before=int((ids & valid).sum()),
            scored=int((ids & scored).sum()),
            retained_sha256=dx.sha(remaining[ids & scored]),
        )
    out = dict(
        years=years,
        ledger=ledger,
        summary=summary(ledger, old["ledger"]),
        retained=int(far.sum()),
        excluded=int((~far).sum()),
        excluded_scored=int((~far & valid).sum()),
        minimum_separation_ns=lower,
        source_rows_sha256=dx.sha(remaining),
        scored_sha256=dx.sha(remaining[scored]),
        checkpoint_sha256=old["checkpoint_sha256"],
        checkpoint_loaded=False,
        model_weights_unchanged=True,
        reference_replay=True,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        native_forwards=0,
        sequence_forwards=0,
        gradient_calls=0,
        optimizer_updates=0,
        limitation="Only the future evaluation intervals are separated from optimizer targets. The TRAIN model, calibration prior, input histories and evaluation paths are not independent.",
    )
    check_result(out, p)
    return out
