"""Fixed TRAIN ranking within issue month, adjacent sign and UTC offset."""

from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

from gx1.audit import native_m5_passage_monthly_side_v1 as monthly

m = monthly.m
dx, dm = m.dx, m.dm
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_SIGN_OFFSETS_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(monthly.ROOT / "TERMINAL.json"),
    sha256="cf9953a61110f5872cec15ae79380edae0a5f5d0667783e6006a2a7faf0127b2",
)
TF = ("M5", "M15", "H1", "H4", "D1")
YEARS = tuple(map(str, a.TRAIN))
ARMS = ("compact", "sequence")
MONTHS = monthly.MONTHS
OFFSETS = tuple(str(5 * i) for i in range(12))
SCORES = "UNVISITED_TRAIN_60.npz"
FIELDS = ("issue", "source_rows", "last", "control", *ARMS)


def sources():
    return sorted(
        [
            *monthly.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_sign_offsets_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[monthly.NAME.lower()]
    old = x.m.closed(policy, monthly.NAME, PARENT)
    prev = read(lane["plan"], monthly.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_monthly_side"]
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
        and monthly.check_result(old, prev)
        and proof["decision"] == "WEAK_SEQUENCE_WITHIN_MONTH_RANK_NO_STABLE_SCORE_GAIN"
        and proof["level_review"]["passed"] is False
        and proof["validation"]["checks"] == 469
        and tuple(a.base.TIMEFRAMES) == TF
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and prev["factory"]["prior"]["delay_bars"] == 1
        and prev["distance"] == prev["factory"]["prior"]["threshold"] == 0.5
        and prev["minutes"] == [60]
        and prev["maximum_native_forwards"] == prev["maximum_sequence_forwards"] == 1365
        and prev["maximum_invocations"] == 1
        and prev["output_names"] == []
        and prev["training_authorized"]
        is prev["TEST_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is False
        and prev["gradient_calls"] == prev["optimizer_updates"] == 0,
        "OFFSET_SCOPE",
    )
    changed = {
        str(h.REPO / s)
        for s in (
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
            "gx1/audit/native_m5_passage_monthly_side_v1.py",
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
        "OFFSET_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=monthly.NAME
    )
    blocks = goal["evidence"]["passage_compact_blocks"]["result"]
    old_blocks = read(blocks)
    need(
        blocks == read(prev["original_plan"])["blocks_result"]
        and old_blocks["checkpoint_sha256"] == old["checkpoint_sha256"]
        and old_blocks["source_rows_sha256"] == old["source_rows_sha256"]
        and prev["seed"] == m.b.SEED
        and prev["quarter_draws"] == m.b.DRAWS
        and len(prev["inputs"]) == 12
        and "raw_tape" not in prev["inputs"],
        "OFFSET_CONTROLS",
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
        blocks_result=blocks,
        output_root=str(ROOT),
        output_names=[SCORES],
        fields=list(FIELDS),
        offsets=list(OFFSETS),
        question="Does sequence +60 ranking at frozen step 80 survive matching on the sign of the last adjacent M5 movement and all twelve UTC offsets?",
        metrics="Reproduce MONTHLY_SIDE for both arms and COMPACT_BLOCKS control.available. Original 0.5 M5 ATR. All 239936 eligible unvisited TRAIN hits. AUC weighted by pairs from the same issue month, split into positive, negative and combined same last signs. Compute all again within each minute offset, also all-month pooled AUC per offset. Use the previous paired quarter draws. Report annual results including 2023 and 2024. Stable ranking requires above half for both signs and each year separately, positive 2.5 percentile excess for combined same sign and both within-month and within-month same-sign AUC above half in all 12 offsets. No choice of signs, hours or adjustments.",
        stop="Abort on any change to original rows, weights, panel logit hashes or monthly metrics. Keep only the ordered local unvisited TRAIN +60 assessment axis and forecasts. No tuning, training, DEV or TEST.",
        estimate="One frozen paired pass with reference panel. About 12 to 16 minutes.",
    )


def groups(scores, up, last):
    """Counts include exact score ties at half weight. Do not pool across months."""
    need(
        up.dtype == np.bool_
        and up.shape == last.shape == (len(up),)
        and len(up) > 0
        and np.all(np.abs(last) == 1)
        and all(
            scores[k].shape == up.shape and np.isfinite(scores[k]).all() for k in ARMS
        ),
        "OFFSET_GROUP",
    )

    def row(ids):
        y = up[ids]
        u = int(y.sum())
        return [
            len(y),
            u,
            u * (len(y) - u),
            *(dm.ht.wins(scores[k][ids], y) if 0 < u < len(y) else 0 for k in ARMS),
        ]

    return [row(slice(None)), row(last == 1), row(last == -1)]


def split(issue):
    need(
        issue.dtype == np.int64
        and len(issue) > 0
        and np.all(np.diff(issue) > 0)
        and (issue % a.base.BAR == 0).all(),
        "OFFSET_TIME",
    )
    offsets = (issue // a.base.BAR) % 12
    need(
        np.all(np.bincount(offsets, minlength=12) > 0)
        and all(
            np.all(np.diff(issue[offsets == i]) >= 12 * a.base.BAR) for i in range(12)
        ),
        "OFFSET_HOURS",
    )
    return offsets


def ledger(axis, take, reference):
    issue, last = axis["issue"][take], axis["last"][take]
    y = axis["control"][take] == 1
    scores = {k: axis[k][take] for k in ARMS}
    need(
        m.b.calendar(issue, scores["compact"], y, last, support=MONTHS) == reference,
        "OFFSET_BLOCKS",
    )
    offsets = split(issue)
    dates = issue.view("datetime64[ns]").astype("datetime64[M]")

    def group(ids):
        return groups({k: v[ids] for k, v in scores.items()}, y[ids], last[ids])

    def by_offset(ids):
        return {key: group(ids[offsets[ids] == i]) for i, key in enumerate(OFFSETS)}

    rows = {}
    for name in MONTHS:
        ids = np.flatnonzero(dates == np.datetime64(name, "M"))
        rows[name] = dict(all=group(ids), **by_offset(ids))
    return dict(months=rows, pooled=by_offset(np.arange(len(y))))


def rows_checked(records):
    z = np.asarray(records, dtype=np.int64)
    need(z.ndim == 3 and z.shape[1:] == (3, 5) and (z >= 0).all(), "OFFSET_COUNTS")
    n, u, pairs = z[:, :, 0], z[:, :, 1], z[:, :, 2]
    need(
        (n[:, 0] > 0).all()
        and (u <= n).all()
        and np.array_equal(pairs, u * (n - u))
        and np.array_equal(z[:, 0, :2], z[:, 1:, :2].sum(1))
        and (z[:, :, 3:] <= 2 * pairs[:, :, None]).all(),
        "OFFSET_MARGINS",
    )
    same = z[:, 1:].sum(1)
    cross = z[:, 0, 2:] - same[:, 2:]
    need(
        (cross >= 0).all() and (cross[:, 1:] <= 2 * cross[:, 0, None]).all(),
        "OFFSET_CROSS",
    )
    return np.concatenate([z[:, :, 2:], same[:, None, 2:], cross[:, None, :]], axis=1)


def checked_grid(table, parent, reference):
    need(
        tuple(sorted(table["months"])) == MONTHS
        and set(table["pooled"]) == set(OFFSETS),
        "OFFSET_KEYS",
    )
    grid = []
    offsets = np.zeros((12, 3, 2), dtype=np.int64)

    def check(row, v):
        all_rows, plus, minus = row
        need(
            all_rows[:4] == [v[k] for k in ("rows", "up", "pairs", "wins2")]
            and plus[2] + minus[2] == v["same_pairs"]
            and plus[3] + minus[3] == v["same_wins2"]
            and plus[1] + minus[0] - minus[1] == v["last"],
            "OFFSET_COMPACT",
        )

    for key in MONTHS:
        v = table["months"][key]
        scope = parent[key]
        need(set(v) == {"all", *OFFSETS}, "OFFSET_MONTH")
        entries = [v[i] for i in ("all", *OFFSETS)]
        g = rows_checked(entries)
        totals = np.array(entries, dtype=np.int64)[:, :, :2]
        need(
            np.array_equal(totals[0], totals[1:].sum(0))
            and v["all"][1][0] == scope["last"]["positive"]
            and all(
                v["all"][0][3 + i] == scope[k]["wins2"] for i, k in enumerate(ARMS)
            ),
            "OFFSET_REPLAY",
        )
        check(v["all"], reference["months"][key])
        grid.append(g)
        offsets += totals[1:]
    raw = [table["pooled"][k] for k in OFFSETS]
    pooled = rows_checked(raw)
    need(
        np.array_equal(offsets, np.array(raw)[:, :, :2])
        and offsets[:, 0, 0].sum() == 239936,
        "OFFSET_COVERAGE",
    )
    for key, row in zip(OFFSETS, raw, strict=True):
        check(row, reference["offsets"][key])
    return np.stack(grid), pooled


def rates(t):
    need((t[..., 0] > 0).all(), "OFFSET_EMPTY_PAIRS")
    return t[..., 1:] / (2 * t[..., 0, None])


def summarize(grid, pooled):
    # Calendar shapes are month x (all + 12 offsets) x (all, positive, negative, same, opposite) x counts.
    q = np.pad(grid, ((1, 0), (0, 0), (0, 0), (0, 0))).reshape(16, 3, 13, 5, 3).sum(1)
    annual = rates(q.reshape(4, 4, 13, 5, 3).sum(1))
    totals = rates(grid.sum(0))
    draws = np.random.default_rng(m.b.SEED).integers(16, size=(m.b.DRAWS, 16))
    boot = rates(q[:, 0][draws].sum(1))
    quant = np.quantile(boot, [0.025, 0.975], axis=0)
    out = {}
    for i, arm in enumerate(ARMS):
        main = totals[0, :, i]
        by_year = annual[:, 0, :, i]
        all_offsets = totals[1:, :, i]
        out[arm] = dict(
            auc=main.tolist(),
            years=dict(zip(YEARS, by_year.tolist(), strict=True)),
            lower=quant[0, :, i].tolist(),
            upper=quant[1, :, i].tolist(),
            offsets=all_offsets[:, [0, 3]].tolist(),
            pooled_offsets=rates(pooled)[:, [0, 3], i].tolist(),
            offsets_above_half=(all_offsets[:, [0, 3]] > 0.5).sum(0).tolist(),
            annual_offsets_above_half=(annual[:, 1:, :, i][:, :, [0, 3]] > 0.5)
            .sum(1)
            .tolist(),
            stable=bool(
                (main[1:3] > 0.5).all()
                and (by_year[:, 1:4] > 0.5).all()
                and quant[0, 3, i] > 0.5
                and (all_offsets[:, [0, 3]] > 0.5).all()
            ),
        )
    out["paired_sequence_minus_compact"] = np.quantile(
        boot[:, :, 1] - boot[:, :, 0], [0.025, 0.975], axis=0
    ).tolist()
    out["pairs"] = grid[:, 0, :, 0].sum(0).tolist()
    return out


def check_arrays(axis, artifact, loaded):
    need(
        set(axis) == set(loaded) == set(artifact["array_headers"]) == set(FIELDS),
        "OFFSET_FIELDS",
    )
    for k, x0 in axis.items():
        header = artifact["array_headers"][k]
        need(
            x0.shape == loaded[k].shape == (len(axis["issue"]),)
            and x0.dtype == loaded[k].dtype
            and dx.sha(x0) == dx.sha(loaded[k]) == header["sha256"]
            and header["dtype"] == x0.dtype.str
            and header["shape"] == list(x0.shape),
            "OFFSET_READBACK",
        )


def check_result(out, p):
    parent = read(p["parent_result"])
    reference = read(p["blocks_result"])["sections"]["control"]["available"]
    grid, pooled = checked_grid(out["ledger"], parent["months"], reference)
    score = out["outputs"][SCORES]
    need(
        p["parent_terminal"] == PARENT
        and p["minutes"] == [60]
        and p["distance"] == 0.5
        and p["output_names"] == [SCORES]
        and p["fields"] == list(FIELDS)
        and p["offsets"] == list(OFFSETS)
        and set(out["outputs"]) == {SCORES}
        and score["arrays"]["path"] == str(ROOT / SCORES)
        and set(score["array_headers"]) == set(FIELDS)
        and all(v["shape"] == [262883] for v in score["array_headers"].values())
        and out["source_rows_sha256"]
        == score["array_headers"]["source_rows"]["sha256"]
        == parent["source_rows_sha256"]
        and out["checkpoint_sha256"] == parent["checkpoint_sha256"]
        and out["panel_logits_sha256"] == parent["panel_logits_sha256"]
        and out["rows"] == parent["rows"] == 262883
        and out["scored"] == 239936
        and out["native_forwards"]
        == out["sequence_forwards"]
        == p["maximum_native_forwards"]
        == p["maximum_sequence_forwards"]
        == 1365
        and out["gradient_calls"] == out["optimizer_updates"] == 0
        and out["model_weights_unchanged"]
        is out["reference_replay"]
        is out["score_readback"]
        is True
        and out["training_authorized"]
        is out["selection"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is False
        and out["summary"] == summarize(grid, pooled),
        "OFFSET_RESULT",
    )
    return True


def measure(p, guard):
    with patch.object(torch.optim.AdamW, "step", dx.ci.ht.ea.ad.forbid):
        replay, axis = monthly.replay(p, guard)
    parent = read(p["parent_result"])
    need(all(v == parent[k] for k, v in replay.items()), "OFFSET_MONTHLY_REPLAY")
    old = read(p["blocks_result"])
    need(
        m.b.supported_months(axis["issue"]) == old["unvisited_by_month"],
        "OFFSET_ISSUES",
    )
    reference = old["sections"]["control"]["available"]
    take = monthly.verify(axis, read(p["distance_result"])["unvisited"])
    table = ledger(axis, take, reference)
    grid, pooled = checked_grid(table, parent["months"], reference)
    artifact = a.save(p, SCORES, axis)
    loaded = a.load_named(artifact["arrays"], guard, FIELDS)
    check_arrays(axis, artifact, loaded)
    out = dict(
        {
            k: v
            for k, v in replay.items()
            if k not in ("months", "summary", "effects", "limitation")
        },
        scored=int(take.sum()),
        score_readback=True,
        outputs={SCORES: artifact},
        ledger=table,
        summary=summarize(grid, pooled),
        columns=["rows", "up", "pairs", "twice_compact_wins", "twice_sequence_wins"],
        auc_order=[
            "month",
            "last_positive",
            "last_negative",
            "same_last",
            "opposite_last",
        ],
        offset_order=["month", "same_last"],
        offset_minutes=list(OFFSETS),
        limitation="Frozen TRAIN only. Annual rows begin with 2021. Issuance months in UTC. Each offset has disjoint +60 forecast intervals. Shared observations and dependence remain. No selection or economic inference.",
    )
    check_result(out, p)
    return out
