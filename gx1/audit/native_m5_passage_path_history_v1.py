"""Evaluate +60 ranks computable at issue time from strictly older matched TRAIN scores."""

from pathlib import Path


import numpy as np


from gx1.audit import native_m5_passage_path_context_v1 as path_context

purged, offsets, m = path_context.purged, path_context.offsets, path_context.m
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_PATH_HISTORY_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(path_context.ROOT / "TERMINAL.json"),
    sha256="fd917f21fff6a45eacb566247b4050c80cc88b5034b990d78330c28882d65fe9",
)
TF = ("M5", "M15", "H1", "H4", "D1")
ARMS = path_context.ARMS
SCORES = path_context.SCORES
# Positive, negative, possible positive, possible negative. States 4,7,8 are unresolved.
GROUPS = {
    "up_only": ((1,), (0, 2, 3, 5, 6, 8), (4, 7), (4, 7)),
    "down_only": ((2,), (0, 1, 3, 5, 6, 7), (4, 8), (4, 8)),
    "down_vs_up": ((2,), (1,), (4, 8), (4, 7)),
    "single_vs_both": ((1, 2), (3, 5, 6), (4, 7, 8), (4, 7, 8)),
}


def sources():
    return sorted(
        [
            *path_context.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_path_history_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[path_context.NAME.lower()]
    old = x.m.closed(policy, path_context.NAME, PARENT)
    prev = read(lane["plan"], path_context.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_path_context"]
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
        and path_context.check_result(old, prev)
        and proof["decision"]
        == "CLOCK_MATCH_REMOVES_STABLE_DOWN_RANK_NO_DIRECTIONAL_EDGE"
        and proof["validation"]["max_error"] == 0
        and not any(proof["passed"].values())
        and old["comparable"] == 235046
        and tuple(a.base.TIMEFRAMES) == TF
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and prev["distance"] == a.first.hit.THRESHOLD == 0.5
        and prev["minutes"] == [60]
        and prev["maximum_native_forwards"] == prev["maximum_sequence_forwards"] == 0
        and prev["gradient_calls"] == old["gradient_calls"] == 0
        and prev["maximum_invocations"] == 1
        and prev["output_names"] == []
        and prev["training_authorized"]
        is prev["TEST_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is False
        and prev["optimizer_updates"] == 0,
        "PATH_HISTORY_SCOPE",
    )
    changed = {
        str(h.REPO / s)
        for s in (
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
            "gx1/audit/native_m5_passage_path_context_v1.py",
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
        "PATH_HISTORY_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=path_context.NAME
    )
    need(
        prev["inputs"]
        == {offsets.SCORES: proof["score_archive"], "raw_tape": proof["raw_tape"]}
        and prev["data_plan"] == read(prev["data_result"])["plan"]
        and proof["raw_tape"]
        == prev["raw"]["raw_tape"]
        == read(prev["raw"]["raw_result"])["target_tape"]
        and proof["checkpoint_sha256"]
        == old["checkpoint_sha256"]
        == read(prev["long_result"])["final_sha256"]
        and prev["gap"] == purged.GAP == a.risk.H
        and prev["axes"] == read(prev["purge_plan"])["axes"]
        and prev["ordered_result"]
        == goal["evidence"]["passage_ordered_check"]["result"]
        and prev["parent_terminal"] == path_context.PARENT
        and prev["parent_result"] == goal["evidence"]["passage_solo_rank"]["result"]
        and prev["seed"] == m.b.SEED
        and prev["quarter_draws"] == m.b.DRAWS,
        "PATH_HISTORY_BIND",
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
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        output_root=str(ROOT),
        minutes=[60],
        gradient_calls=0,
        question="Does a score ranked only against older forecasts at the same local time separate this issue's one-sided outcomes, and what explains compact's below-half DOWN versus UP AUC?",
        metrics="Exact PATH_CONTEXT ledger and clock. Rank with +1/0/-1 for higher/equal/lower versus all strictly earlier scores in the same UTC month, NY slot and last M5 sign, including unresolved paths. Average per new issue before observing labels. Contrast class means in each of the original four comparisons. Use the original side orientation and fixed negative range. Bound unknown labels by separate worst class means. Split pure directional AUC around 0.5 into older and later terms including equal outcomes. Paired quarter draws, all four years.",
        criterion="Require positive contrast in each year and at paired 2.5th percentile, and positive conservative lower bound. Both one-sided targets and pure direction must pass for directional evidence. Compare against quiet on the same support. Diagnostic only.",
        stop="No cutoffs, new model calls, reversed decisions, fitting, DEV scoring, TEST or trading. Never condition historical scores on outcomes.",
        estimate="Single frozen CPU pass over 235046 TRAIN issues in roughly 20 to 90 seconds.",
    )


def oriented(name):
    return np.array([1, 1, 1] if name == "up_only" else [-1, -1, 1], np.int64)


def past(issue, slot, last, scores):
    """Use no labels, even for the comparators. The first issue has no rank."""
    need(
        issue.shape == slot.shape == last.shape == (len(issue),)
        and len(issue) > 0
        and np.all(np.diff(issue) > 0)
        and np.isin(last, [-1, 1]).all()
        and ((slot >= 0) & (slot < 288)).all()
        and len(np.unique(issue.view("datetime64[ns]").astype("datetime64[M]"))) == 1
        and scores.shape == (len(issue), 3)
        and np.isfinite(scores).all(),
        "HISTORY_CLOCK",
    )
    key = slot * 2 + (last > 0)
    ids = np.argsort(key, kind="stable")
    cell = key[ids]
    depth = np.bincount(cell).max()
    need(depth <= 32, "HISTORY_DEPTH")
    left = []
    right = []
    for lag in range(1, depth):
        valid = cell[lag:] == cell[:-lag]
        right.append(ids[lag:][valid])
        left.append(ids[:-lag][valid])
    early = np.concatenate(left) if left else ids[:0]
    late = np.concatenate(right) if right else ids[:0]
    need(np.all(issue[late] - issue[early] >= 12 * a.base.BAR), "HISTORY_OLDER")
    delta = np.sign(scores[late] - scores[early]).astype(np.int64)
    count = np.bincount(late, minlength=len(issue))
    net = np.zeros_like(scores, dtype=np.int64)
    np.add.at(net, late, delta)
    rank = net / np.maximum(count[:, None], 1)
    return rank, count, (late, early, delta)


def record(state, rank, count, pairs, parent):
    ready = count > 0
    panel = np.zeros((9, 5))
    np.add.at(panel, state, np.column_stack([np.ones(len(state)), ready, rank]))
    late, early, delta = pairs
    # Count all cross-class pairs explicitly against the prior month ledger.
    for name, side in path_context.SIDES.items():
        pos, unknown = path_context.solo_rank.labels(state, side)
        take = (pos[late] != pos[early]) & ~unknown[late] & ~unknown[early]
        negative = np.where(pos[late], state[early], state[late])[take]
        order = delta[take] * oriented(name) * np.where(pos[late[take]], 1, -1)[:, None]
        table = np.zeros((9, 7), np.int64)
        np.add.at(
            table,
            negative,
            np.column_stack([np.ones(len(order), np.int64), 1 + order, order == 0]),
        )
        need(table.tolist() == parent[name]["month_sign_ny"], "HISTORY_PAIR_REPLAY")
    both = np.isin(state, [1, 2])
    use = both[late] & both[early]
    # Both positive and negative same-label pairs cancel in the sum, not in each term.
    direction = delta[use] * oriented("down_vs_up")
    newer = state[late[use]]
    older = state[early[use]]
    new_term = (direction * (2 * newer - 3)[:, None]).sum(0)
    old_term = (direction * (3 - 2 * older)[:, None]).sum(0)
    return dict(
        states=panel.tolist(),
        older_comparisons=int(count.sum()),
        direction=[int((newer != older).sum()), *new_term.tolist(), *old_term.tolist()],
    )


def mean_bounds(fixed, possible):
    """Each endpoint can add any prefix of the sorted unresolved cases, including none."""
    need(len(fixed) > 0, "HISTORY_CLASS")
    values = np.sort(possible, axis=0)

    def prefixes(v):
        return (fixed.sum(0) + np.vstack([np.zeros(3), np.cumsum(v, 0)])) / (
            len(fixed) + np.arange(len(v) + 1)[:, None]
        )

    return prefixes(values).min(0), prefixes(values[::-1]).max(0)


def limits(rank, state, name):
    scores = rank * oriented(name)
    pos, neg, p_pos, p_neg = GROUPS[name]

    def bound(g, h):
        return mean_bounds(scores[np.isin(state, g)], scores[np.isin(state, h)])

    lo1, hi1 = bound(pos, p_pos)
    lo2, hi2 = bound(neg, p_neg)
    return [list(lo1 - hi2), list(hi1 - lo2)]


def parts(x):
    need(np.all(x[..., 0] > 0), "HISTORY_DIRECTION")
    terms = x[..., 1:].reshape(*x.shape[:-1], 2, 3) / (4 * x[..., 0, None, None])
    return np.concatenate((0.5 + terms.sum(-2, keepdims=True), terms), axis=-2)


def contrast(panel, name):
    pos, neg = GROUPS[name][:2]

    def average(ids):
        v = panel[..., list(ids), :].sum(-2)
        need(np.all(v[..., 1] > 0), "HISTORY_SUPPORT")
        return v[..., 2:] / v[..., 1:2]

    diff = (average(pos) - average(neg)) * oriented(name)
    return np.concatenate((diff, diff[..., :2] - diff[..., 2:]), axis=-1)


def summary(ledger, bounds, prior):
    need(
        tuple(sorted(ledger)) == offsets.MONTHS and set(bounds) == set(GROUPS),
        "HISTORY_MONTHS",
    )
    panel = np.array([ledger[key]["states"] for key in offsets.MONTHS])
    pair = np.array([ledger[key]["direction"] for key in offsets.MONTHS])
    need(
        panel.shape == (47, 9, 5)
        and np.isfinite(panel).all()
        and (panel[:, :, 0] >= panel[:, :, 1]).all()
        and (np.abs(panel[:, :, 2:]) <= panel[:, :, 1:2]).all()
        and panel[:, :, 0].sum() == prior["comparable"]
        and pair.shape == (47, 7)
        and np.issubdtype(pair.dtype, np.integer),
        "HISTORY_COUNTS",
    )
    ref = np.array(
        [
            prior["ledger"][key]["down_only"]["month_sign_ny"][1][:4]
            for key in offsets.MONTHS
        ]
    )
    need(
        np.array_equal(ref[:, 0], pair[:, 0])
        and np.array_equal(2 * (ref[:, 1:] - ref[:, :1]), pair[:, 1:4] + pair[:, 4:]),
        "HISTORY_REPLAY",
    )
    draws = np.random.default_rng(m.b.SEED).integers(16, size=(m.b.DRAWS, 16))
    multiplicity = np.stack([(draws == v).sum(1) for v in range(16)], axis=1)

    def aggregate(series):
        shape = series.shape[1:]
        q = (
            np.concatenate([np.zeros_like(series[:1]), series])
            .reshape(16, 3, -1)
            .sum(1)
        )
        return [
            q.sum(0).reshape(shape),
            q.reshape(4, 4, -1).sum(1).reshape(4, *shape),
            (multiplicity @ q).reshape(-1, *shape),
        ]

    p, y, b = aggregate(pair)
    lo, hi = np.quantile(parts(b), [0.025, 0.975], axis=0)
    decomp = dict(
        pairs=int(p[0]),
        estimate=parts(p).tolist(),
        years=parts(y).tolist(),
        lower=lo.tolist(),
        upper=hi.tolist(),
    )
    overall, years, samples = aggregate(panel)
    reports = {}
    for name, (pos, neg, _, _) in GROUPS.items():
        point = contrast(overall, name)
        annual = contrast(years, name)
        lo, hi = np.quantile(contrast(samples, name), [0.025, 0.975], axis=0)
        interval = np.array(bounds[name])
        need(
            interval.shape == (2, 3)
            and np.all(interval[0] <= point[:3] + 1e-12)
            and np.all(point[:3] <= interval[1] + 1e-12),
            "HISTORY_BOUNDS",
        )
        reports[name] = dict(
            positive=int(overall[list(pos), 1].sum()),
            negative=int(overall[list(neg), 1].sum()),
            estimate=point.tolist(),
            lower=lo.tolist(),
            upper=hi.tolist(),
            years=annual.tolist(),
            conservative=interval.tolist(),
            stable=(
                (lo[:3] > 0) & (annual[:, :3] > 0).all(0) & (interval[0] > 0)
            ).tolist(),
        )
    return dict(
        with_older=int(overall[:, 1].sum()),
        history_pairs=sum(v["older_comparisons"] for v in ledger.values()),
        direction=decomp,
        contrasts=reports,
        columns=[*SCORES, "compact_minus_quiet", "sequence_minus_quiet"],
        passed={
            arm: all(
                reports[k]["stable"][i] for k in ("up_only", "down_only", "down_vs_up")
            )
            for i, arm in enumerate(ARMS)
        },
    )


def check_result(out, p):
    prior = read(p["parent_result"])
    need(
        p["parent_terminal"] == PARENT
        and p["minutes"] == [60]
        and all(
            out[k] == prior[k]
            for k in (
                "checkpoint_sha256",
                "source_rows_sha256",
                "minimum_separation_ns",
                "control_sha256",
                "state_order",
                "state_sha256",
                "comparable_sha256",
                "comparable",
                "slot_sha256",
                "quiet_sha256",
            )
        )
        and out["gradient_calls"]
        == out["optimizer_updates"]
        == out["native_forwards"]
        == out["sequence_forwards"]
        == p["gradient_calls"]
        == 0
        and out["training_authorized"]
        is out["selection"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is out["checkpoint_loaded"]
        is False
        and out["reference_replay"] is out["model_weights_unchanged"] is True
        and out["summary"] == summary(out["ledger"], out["bounds"], prior),
        "HISTORY_RESULT",
    )
    return True


def measure(p, guard):
    prior = read(p["parent_result"])
    axis, ids, dates, states, slot, quiet, close, lower = path_context.replay_cohort(
        p, guard, read(p["agreement_result"]), read(p["ordered_result"]), prior
    )
    rows = axis["source_rows"]
    rank = np.zeros((len(ids), 3))
    count = np.zeros(len(ids), int)
    ledger = {}
    for key in offsets.MONTHS:
        mask = dates == np.datetime64(key, "M")
        i = ids[mask]
        scores = np.column_stack([axis[k][i] for k in ARMS] + [quiet[mask]])
        r, n, pairs = past(axis["issue"][i], slot[mask], axis["last"][i], scores)
        rank[mask] = r
        count[mask] = n
        ledger[key] = record(states[i], r, n, pairs, prior["ledger"][key])
    use = count > 0
    bounds = {k: limits(rank[use], states[ids[use]], k) for k in GROUPS}
    out = dict(
        ledger=ledger,
        bounds=bounds,
        summary=summary(ledger, bounds, prior),
        ready_rows_sha256=m.dx.sha(rows[ids[use]]),
        depth_sha256=m.dx.sha(count),
        rank_sha256=m.dx.sha(rank),
        slot_sha256=m.dx.sha(slot),
        quiet_sha256=m.dx.sha(quiet),
        comparable=len(ids),
        comparable_sha256=m.dx.sha(rows[ids]),
        state_sha256=m.dx.sha(states[ids]),
        state_order=prior["state_order"],
        control_sha256=m.dx.sha(close),
        minimum_separation_ns=lower,
        checkpoint_sha256=read(p["agreement_result"])["checkpoint_sha256"],
        source_rows_sha256=m.dx.sha(rows),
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
        limitation="TRAIN reuses history and normalization. Chronological ranks use no later scores, but the model was fitted on batches from all four years. No independent or economic inference.",
    )
    check_result(out, p)
    return out
