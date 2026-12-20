"""Attribute daily TRAIN concordance and measure ranks against past scores only."""

from pathlib import Path

import numpy as np

from gx1.audit import native_m5_passage_purged_side_v1 as purged

m = purged.m
dx = m.dx
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_PAST_RANK_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(purged.ROOT / "TERMINAL.json"),
    sha256="d4efa01d9bb7f53fbee2caa910736d1e97b767e59c42bf32238f2eb922c7a055",
)
TF = ("M5", "M15", "H1", "H4", "D1")
YEARS = tuple(map(str, a.TRAIN))
ARMS = ("compact", "sequence")
MONTHS = purged.MONTHS
OFFSETS = purged.OFFSETS
offsets = purged.offsets
HOUR = 12 * a.base.BAR
SIGNS = (1, -1)


def sources():
    return sorted(
        [
            *purged.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_past_rank_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[purged.NAME.lower()]
    old = x.m.closed(policy, purged.NAME, PARENT)
    prev = read(lane["plan"], purged.PLAN)
    origin = read(prev["parent_plan"], offsets.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_purged_side"]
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
        and purged.check_result(old, prev)
        and proof["decision"] == "REJECT_STABLE_DIRECTION_AFTER_TARGET_SEPARATION"
        and proof["summary"]["rows"] == 216369
        and proof["validation"]["checks"] == 696
        and tuple(a.base.TIMEFRAMES) == TF
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and origin["factory"]["prior"]["delay_bars"] == 1
        and prev["distance"] == origin["factory"]["prior"]["threshold"] == 0.5
        and prev["minutes"] == [60]
        and prev["maximum_native_forwards"] == prev["maximum_sequence_forwards"] == 0
        and prev["maximum_invocations"] == 1
        and prev["output_names"] == []
        and prev["training_authorized"]
        is prev["TEST_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is False
        and prev["gradient_calls"] == prev["optimizer_updates"] == 0,
        "PAST_SCOPE",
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
        "PAST_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=purged.NAME
    )
    record = read(prev["parent_result"])
    need(
        prev["parent_terminal"] == purged.PARENT
        and record["plan"] == prev["parent_plan"]
        and origin["prior"] == prev["prior"]
        and record["score_readback"]
        and record["outputs"][offsets.SCORES]["arrays"]
        == proof["score_archive"]
        == prev["inputs"][offsets.SCORES]
        and prev["offsets"] == list(OFFSETS)
        and prev["gap"] == purged.GAP
        and prev["prior"] == 0.499952018261103
        and prev["seed"] == m.b.SEED
        and prev["quarter_draws"] == m.b.DRAWS
        and old["scored_sha256"] == proof["scored_sha256"]
        and old["checkpoint_sha256"] == record["checkpoint_sha256"],
        "PAST_BIND",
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
        score_result=prev["parent_result"],
        score_plan=prev["parent_plan"],
        output_root=str(ROOT),
        minimum_age_ns=HOUR,
        question="Does the current +60 score anticipate its own outcome when compared with already issued scores?",
        metrics="On PURGED_SIDE TRAIN, decompose daily same-sign AUC excess into later-label and earlier-label terms centered at the fixed prior. Repeat for pairs separated by at least an hour. Separately, rank each retained finite score against all same-sign finite scores retained on the same UTC date at least 60 minutes earlier, regardless of outcome. Use mean signed difference in order with ties zero. Among unique current outcomes with history, weight issues equally. Test mean rank times (UP minus prior) and report mean UP rank minus mean DOWN rank. Require both positive in both signs, every year, each of twelve offsets and at the pooled lower paired quarter percentile. No ranking by future availability.",
        stop="One stored TRAIN archive only. No model call, weight or score change, decision rule, inversion, fit, selection, DEV or TEST.",
        estimate="Two CPU comparisons over 262883 stored records under the same guards. About 10 to 40 seconds.",
    )


def past_ranks(issue, scores):
    """One date and last sign. Use all older scores, including unresolved outcomes."""
    need(
        issue.ndim == 1
        and np.all(np.diff(issue) > 0)
        and scores.shape == (len(issue), 2)
        and np.isfinite(scores).all(),
        "PAST_ORDER",
    )
    count = np.searchsorted(issue, issue - HOUR, side="right")
    later, earlier = np.tril_indices(len(issue), -1)
    order = np.sign(scores[later] - scores[earlier]).astype(np.int64)
    old = earlier < count[later]
    ranks = np.full_like(scores, np.nan, dtype=np.float64)
    for i in range(2):
        values = np.bincount(later[old], weights=order[old, i], minlength=len(issue))
        np.divide(values, count, out=ranks[:, i], where=count > 0)
    return ranks, (later, earlier, order, old)


def pair_totals(pairs, labels):
    # Keep equal-outcome pairs in both terms. They cancel only in the difference.
    later, earlier, order, old = pairs
    y = labels == 1
    ok = np.isin(labels, [1, 2])
    both = ok[later] & ok[earlier]

    def counts(take):
        z = order[take]
        a, b = y[later[take]], y[earlier[take]]
        return [int(np.count_nonzero(a != b)), *z.sum(0), *z[a].sum(0), *z[b].sum(0)]

    return np.array([counts(both), counts(both & old)], dtype=np.int64)


def ledger(axis, eligible):
    ids = np.flatnonzero(eligible)
    issue = axis["issue"][ids]
    phase = offsets.split(issue)
    date = issue.view("datetime64[ns]").astype("datetime64[D]")
    months = date.astype("datetime64[M]")
    cal, index = np.unique(months, return_inverse=True)
    need(tuple(map(str, cal)) == MONTHS, "PAST_CALENDAR")
    sign = axis["last"][ids]
    scores = np.column_stack([axis[k][ids] for k in ARMS])
    ranks = np.full_like(scores, np.nan)
    pairs = np.zeros((len(cal), 2, 2, 7), dtype=np.int64)
    for day in np.split(
        np.arange(len(ids)), 1 + np.flatnonzero(np.diff(date.astype(np.int64)))
    ):
        for i, side in enumerate(SIGNS):
            ix = day[sign[day] == side]
            if not len(ix):
                continue
            ranks[ix], pair = past_ranks(issue[ix], scores[ix])
            pairs[index[ix[0]], i] += pair_totals(pair, axis["control"][ids[ix]])
    known = np.isin(axis["control"][ids], [1, 2])
    ready = np.isfinite(ranks).all(1)
    take = known & ready
    up = (axis["control"][ids] == 1) & take
    ranks[~take] = 0.0
    fields = np.column_stack(
        [np.ones(len(ids)), ready, known, take, up, ranks, ranks * up[:, None]]
    )
    grid = np.zeros((len(cal), 2, 12, fields.shape[-1]))
    np.add.at(grid, (index, (sign == -1).astype(int), phase), fields)
    return dict(pairs=pairs.tolist(), issues=grid.tolist()), ids[take]


def parts(counts, prior):
    den = counts[..., 0, None] * 2
    need((den > 0).all(), "PAST_NO_PAIRS")
    later = (counts[..., 3:5] - prior * counts[..., 1:3]) / den
    earlier = (prior * counts[..., 1:3] - counts[..., 5:]) / den
    auc = 0.5 + (counts[..., 3:5] - counts[..., 5:]) / den
    need(np.allclose(auc, 0.5 + later + earlier, rtol=0, atol=3e-16), "PAST_SUM")
    return np.stack((auc, later, earlier), axis=-1)


def association(data, prior):
    n, u = data[..., 3, None], data[..., 4, None]
    need(((n > u) & (u > 0)).all(), "PAST_CLASSES")
    total, positive = data[..., 5:7], data[..., 7:]
    return np.stack(
        ((positive - prior * total) / n, positive / u - (total - positive) / (n - u)),
        axis=-1,
    )


def summary(book, parent, prior):
    pairs = np.array(book["pairs"], dtype=np.int64)
    data = np.array(book["issues"], dtype=np.float64)
    need(
        pairs.shape == (47, 2, 2, 7)
        and data.shape == (47, 2, 12, 9)
        and np.isfinite(data).all()
        and (pairs[:, :, 0, 0] >= pairs[:, :, 1, 0]).all()
        and (pairs[..., 0] >= 0).all(),
        "PAST_SHAPES",
    )
    counts = data[..., :5].astype(np.int64)
    issued, ready, known, n, u = np.moveaxis(counts, -1, 0)
    need(
        (counts == data[..., :5]).all()
        and (counts >= 0).all()
        and (issued >= known).all()
        and (issued >= ready).all()
        and (n <= known).all()
        and (ready >= n).all()
        and (u <= n).all()
        and (n >= known + ready - issued).all()
        and (np.abs(data[..., 7:]) <= u[..., None]).all()
        and (
            np.abs(data[..., 5:7] - data[..., 7:]) <= ((n - u)[..., None] + 1e-9)
        ).all(),
        "PAST_COUNTS",
    )
    for idx, key in enumerate(MONTHS):
        row = parent["ledger"]["months"][key]
        for j in range(2):
            pp = pairs[idx, j, 0]
            need(
                np.array_equal(
                    [pp[0], *(pp[0] + pp[3:5] - pp[5:])], row["day_counts"][1 + j]
                )
                and int(known[idx, j].sum()) == row["grid"][0][1 + j][0],
                "PAST_REPLAY",
            )

    def quarters(x):
        pad = np.concatenate([np.zeros_like(x[:1]), x])
        return pad.reshape(16, 3, *x.shape[1:]).sum(1)

    def years(x):
        return x.reshape(4, 4, *x.shape[1:]).sum(1)

    draws = np.random.default_rng(m.b.SEED).integers(16, size=(m.b.DRAWS, 16))
    q = quarters(data.sum((1, 2)))
    d = quarters(pairs.sum(1))
    p = parts(d.sum(0), prior)
    ps = parts(years(d), prior)
    pl, ph = np.quantile(parts(d[draws].sum(1), prior), [0.025, 0.975], axis=0)
    both = association(q.sum(0), prior)
    annual = association(years(q), prior)
    signs = association(data.sum((0, 2)), prior)
    slots = association(data.sum((0, 1)), prior)
    lo, hi = np.quantile(association(q[draws].sum(1), prior), [0.025, 0.975], axis=0)
    out = dict(
        support=counts.sum((0, 1, 2)).tolist(),
        years=years(q)[:, :5].astype(int).tolist(),
        signs=counts.sum((0, 2)).tolist(),
        offsets=counts.sum((0, 1)).tolist(),
        pairs=d.sum(0)[:, 0].tolist(),
    )
    need(
        out["support"][2] == parent["summary"]["rows"]
        and out["pairs"][0] == parent["summary"]["daily_pairs"][3],
        "PAST_COVERAGE",
    )
    for i, k in enumerate(ARMS):
        out[k] = dict(
            terms=p[:, i].tolist(),
            terms_lower=pl[:, i].tolist(),
            terms_upper=ph[:, i].tolist(),
            annual_terms=ps[:, :, i].tolist(),
            pooled=both[i].tolist(),
            years=annual[:, i].tolist(),
            signs=signs[:, i].tolist(),
            offsets=slots[:, i].tolist(),
            lower=lo[i].tolist(),
            upper=hi[i].tolist(),
            passes=bool(
                all(
                    (v > 0).all()
                    for v in (both[i], annual[:, i], signs[:, i], slots[:, i], lo[i])
                )
            ),
        )
    return out


def check_result(out, p):
    old = read(p["parent_result"])
    need(
        p["parent_terminal"] == PARENT
        and p["minimum_age_ns"] == HOUR
        and p["gap"] == purged.GAP
        and p["minutes"] == [60]
        and p["inputs"]
        == {
            offsets.SCORES: read(p["score_result"])["outputs"][offsets.SCORES]["arrays"]
        }
        and all(
            out[k] == old[k]
            for k in (
                "source_rows_sha256",
                "scored_sha256",
                "checkpoint_sha256",
                "minimum_separation_ns",
                "retained",
            )
        )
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
        and out["summary"] == summary(out["ledger"], old, p["prior"])
        and out["summary"]["support"][0] + out["no_forecast_or_sign"]
        == old["retained"],
        "PAST_RESULT",
    )
    return True


def measure(p, guard):
    old = read(p["parent_result"])
    axis = a.load_named(p["inputs"][offsets.SCORES], guard, offsets.FIELDS)
    offsets.check_arrays(axis, read(p["score_result"])["outputs"][offsets.SCORES], axis)
    used, remaining = purged.positions(p["axes"], p["blocks"])
    far, lower = purged.separated(remaining, axis["issue"], used)
    finite = np.isfinite(axis["sequence"])
    need(
        np.array_equal(finite, np.isfinite(axis["compact"]))
        and np.array_equal(remaining, axis["source_rows"]),
        "PAST_MATCH",
    )
    eligible = far & (np.abs(axis["last"]) == 1) & finite
    book, take = ledger(axis, eligible)
    scored = eligible & np.isin(axis["control"], [1, 2])
    stats = summary(book, old, p["prior"])
    need(len(take) == stats["support"][3] and (np.diff(take) > 0).all(), "PAST_IDS")
    out = dict(
        ledger=book,
        summary=stats,
        checkpoint_sha256=old["checkpoint_sha256"],
        source_rows_sha256=dx.sha(remaining),
        scored_sha256=dx.sha(remaining[scored]),
        evaluated_sha256=dx.sha(remaining[take]),
        minimum_separation_ns=lower,
        retained=int(far.sum()),
        no_forecast_or_sign=int((far & ~eligible).sum()),
        support_fields=[
            "issued_known_sign",
            "has_history",
            "resolved",
            "resolved_with_history",
            "up_with_history",
        ],
        pair_fields=[
            "opposite_pairs",
            "signed_order_by_arm",
            "signed_later_up_by_arm",
            "signed_earlier_up_by_arm",
        ],
        term_fields=["auc", "later_outcome_term", "earlier_outcome_term"],
        minimum_age_minutes=[0, 60],
        issue_fields=["mean_rank_times_up_minus_prior", "up_minus_down_mean_rank"],
        arm_order=list(ARMS),
        sign_order=list(SIGNS),
        year_order=list(YEARS),
        offset_minutes=list(OFFSETS),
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
        limitation="The pair decomposition is descriptive. Only the reference scores in the separate issue statistic are time restricted. TRAIN inputs, normalization, weights and overlapping outcomes remain shared. No trade or edge claim.",
    )
    check_result(out, p)
    return out
