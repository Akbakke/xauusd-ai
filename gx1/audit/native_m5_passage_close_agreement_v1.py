"""Compare the +60 first side with actual price direction from the same +5 close."""

from pathlib import Path

import numpy as np

from gx1.audit import native_m5_passage_hidden_center_v1 as center

from gx1.audit import native_m5_passage_purged_side_v1 as purged
from gx1.audit import native_m5_passage_closed_signs_v1 as signs

offsets = purged.offsets
m = center.m
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_CLOSE_AGREEMENT_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(center.ROOT / "TERMINAL.json"),
    sha256="5b477952db534cfe6a76a1d21e5cdad413497565eb874df908700eca338a2e80",
)
TF = ("M5", "M15", "H1", "H4", "D1")
YEARS = tuple(map(str, a.TRAIN))
PURGED = dict(
    path=str(purged.ROOT / "TERMINAL.json"),
    sha256="d4efa01d9bb7f53fbee2caa910736d1e97b767e59c42bf32238f2eb922c7a055",
)
CLOCK = dict(
    path=str(signs.ROOT / "TERMINAL.json"),
    sha256="4708b710a84e13ef909099b9eb3d30607c18f83f13b186e7d49b7100c0e3d48f",
)
CATEGORIES = ("no_anchor", "up", "down", "zero", "open_gap", "no_terminal")
SCORES = ("sequence", "compact", "last", "always_up")


def sources():
    return sorted(
        [
            *center.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_close_agreement_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[center.NAME.lower()]
    old = x.m.closed(policy, center.NAME, PARENT)
    prev = read(lane["plan"], center.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_hidden_center"]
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
        and center.check_result(old, prev)
        and proof["decision"] == "REJECT_HIDDEN_CENTER_FOR_FIT"
        and proof["panel_rows"] == 8192
        and proof["validation"]["checks"] == 1862
        and proof["pair_review"]["checks"] == 1369
        and tuple(a.base.TIMEFRAMES) == TF
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and prev["factory"]["prior"]["threshold"] == 0.5
        and prev["factory"]["prior"]["delay_bars"] == 1
        and prev["maximum_native_forwards"] == 512
        and prev["maximum_invocations"] == 1
        and prev["output_names"] == []
        and prev["training_authorized"]
        is prev["TEST_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is False
        and prev["optimizer_updates"] == 0,
        "AGREE_SCOPE",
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
        "AGREE_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=center.NAME
    )
    e = goal["evidence"]
    ps = e["passage_purged_side"]
    cs = e["passage_closed_signs"]
    result = x.m.closed(policy, purged.NAME, PURGED)
    check = x.m.closed(policy, signs.NAME, CLOCK)
    scope = read(ps["plan"], purged.PLAN)
    c = read(cs["plan"], signs.PLAN)
    raw = c["raw"]
    tape = read(raw["raw_result"])
    need(
        ps["terminal"] == PURGED
        and ps["result"] == read(PURGED)["result"]
        and result["plan"] == ps["plan"]
        and purged.check_result(result, scope)
        and result["summary"]["rows"] == 216369
        and cs["terminal"] == CLOCK
        and cs["result"] == read(CLOCK)["result"]
        and check["plan"] == cs["plan"]
        and check["source_unchanged"]
        and check["test_data_used"] is False
        and raw["raw_tape"] == tape["target_tape"]
        and raw["raw_plan"] == tape["plan"]
        and tape["test_data_used"] is False
        and a.base.FIT_END < tape["source_spec"]["cutoff_ns"] == a.base.TEST_START
        and all(
            scope[k] == prev[k] == c[k]
            for k in (
                "data_result",
                "sequence_result",
                "scale_result",
                "blocks",
                "execution",
            )
        )
        and scope["long_result"] == c["long_result"]
        and scope["minutes"] == [60]
        and scope["distance"] == a.first.hit.THRESHOLD == 0.5
        and scope["inputs"] == {offsets.SCORES: ps["score_archive"]}
        and result["checkpoint_sha256"] == check["checkpoint_sha256"]
        and all(
            scope[k] == 0
            for k in (
                "maximum_sequence_forwards",
                "maximum_native_forwards",
                "gradient_calls",
                "optimizer_updates",
            )
        )
        and scope["training_authorized"]
        is scope["TEST_authorized"]
        is scope["dev_scored"]
        is scope["selection"]
        is False,
        "AGREE_TARGET",
    )
    return dict(
        scope,
        name=NAME,
        source_commit=head,
        runtime=runtime,
        qualification=qref,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_final=lane["final_archive"],
        parent_result=lane["result"],
        purge_terminal=PURGED,
        purge_plan=ps["plan"],
        purge_result=ps["result"],
        clock_terminal=CLOCK,
        clock_plan=cs["plan"],
        clock_result=cs["result"],
        score_result=scope["parent_result"],
        raw=raw,
        inputs=dict(scope["inputs"], raw_tape=raw["raw_tape"]),
        output_root=str(ROOT),
        question="Does the first side reached within 60 minutes represent the direction of the +60 close from the same +5 anchor?",
        metrics="Bind the PURGED_SIDE axis and original logits. Require exact +5 anchor and +60 endpoint, and all intervening scheduled open bars for terminal direction. Reconstruct source rows, latest adjacent move, M5 ATR14, first crossings including same-bar ties and old +60 labels. Keep zeros, unknowns and missing anchors distinct. Report joint counts and original choices, accuracy, balanced accuracy and ranking on identical known rows, and terminal-only coverage without conditioning on hits. Compare both models, always UP and adjacent M5. Report all years and pooled. No reuse of side probabilities as calibrated close probabilities.",
        stop="No target, threshold or score changes. TRAIN prefix only. Stop on drift, no fitting, weight loads, DEV evaluation, TEST or selection.",
        estimate="Raw TRAIN prefix, fixed clocks and two archived inputs, no model calls. About 15 to 90 seconds from the 106 s sign control with compact calls.",
    )


def price_side(price, present, opened):
    """A missing open censors the close comparison even if a hit was observed earlier."""
    need(
        price.shape == present.shape == opened.shape == (len(price), 12)
        and present.dtype == opened.dtype == np.bool_
        and not (present & ~opened).any()
        and np.isfinite(price[present]).all()
        and (price[present] > 0).all(),
        "AGREE_PRICE",
    )
    change = price[:, -1] - price[:, 0]
    gap = (opened[:, 1:-1] & ~present[:, 1:-1]).any(1)
    return np.select(
        [~present[:, 0], gap, ~present[:, -1], change > 0, change < 0],
        [0, 4, 5, 1, 2],
        default=3,
    ).astype(np.int64)


def rebuild(axis, tape):
    issue, rows = axis["issue"], axis["source_rows"]
    need(
        signs.raw_clocks(tape)
        and np.array_equal(signs.last_adjacent(issue, tape, rows), axis["last"]),
        "AGREE_CLOCK",
    )
    labels = a.first.competing_passage(
        tape, dict(issue_ns=issue, source_rows=rows), a.base.FIT_END, delay=1
    )
    need(
        np.array_equal(
            m.dm.state(labels["risk_end_lead"], labels["outcome"], 12), axis["control"]
        )
        and (labels["atr_asof"] > 0).all()
        and np.isfinite(labels["atr_asof"]).all(),
        "AGREE_FIRST",
    )
    opened = a.first.hit.declared_open_mask(issue, tuple(range(5, 61, 5)))
    issued = opened[:, 0] & opened[:, 1:].any(1)
    need(
        all(np.array_equal(issued, np.isfinite(axis[k])) for k in SCORES[:2]),
        "AGREE_ISSUED",
    )
    grid = issue[:, None] + a.base.BAR * np.arange(1, 13)
    at = np.searchsorted(tape.issue_ns, grid).clip(max=len(tape.issue_ns) - 1)
    present = tape.issue_ns[at] == grid
    price = tape.ohlc[at, 3]
    need(
        np.array_equal(present[:, 0], labels["anchor_known"])
        and grid.max() < tape.cutoff_ns,
        "AGREE_ANCHOR",
    )
    return price_side(price, present, opened)


def cross(first, close):
    return np.bincount(first * 6 + close, minlength=30).reshape(5, 6).tolist()


def report(axis, close, keep):
    first, last = axis["control"], axis["last"]
    finite = np.isfinite(axis["sequence"])
    available = keep & finite & (np.abs(last) == 1)
    hit = available & np.isin(first, [1, 2])
    final = available & np.isin(close, [1, 2])
    common = hit & final

    def scores(mask, y):
        use = y[mask] == 1
        vals = {
            k: m.dm.stats(axis[k][mask] if k != "always_up" else np.ones(len(use)), use)
            for k in SCORES
        }
        return dict(
            n=len(use),
            up=int(use.sum()),
            rows_sha256=m.dx.sha(axis["source_rows"][mask]),
            forecasts=vals,
        )

    return dict(
        retained=int(keep.sum()),
        no_forecast=int((keep & ~finite).sum()),
        missing_last=int((keep & finite & (last == 2)).sum()),
        zero_last=int((keep & finite & (last == 0)).sum()),
        raw=cross(first[keep], close[keep]),
        available=cross(first[available], close[available]),
        original=scores(hit, first),
        terminal=scores(final, close),
        paired_first=scores(common, first),
        paired_close=scores(common, close),
        agree=int((common & (first == close)).sum()),
    )


def require_counts(row):
    raw, valid = (np.array(row[k]) for k in ("raw", "available"))
    need(
        raw.shape == valid.shape == (5, 6)
        and (raw >= valid).all()
        and (valid >= 0).all()
        and raw.sum() == row["retained"]
        and (raw - valid).sum()
        == sum(row[k] for k in ("no_forecast", "missing_last", "zero_last"))
        and row["agree"] == valid[1, 1] + valid[2, 2]
        and row["paired_first"]["rows_sha256"] == row["paired_close"]["rows_sha256"],
        "AGREE_SUPPORT",
    )
    for k, counts in (
        ("original", valid[1:3].sum(1)),
        ("terminal", valid[:, 1:3].sum(0)),
        ("paired_first", valid[1:3, 1:3].sum(1)),
        ("paired_close", valid[1:3, 1:3].sum(0)),
    ):
        s = row[k]
        up, down = map(int, counts)
        need(
            s["n"] == up + down
            and s["up"] == up
            and min(up, down) > 0
            and set(s["forecasts"]) == set(SCORES),
            "AGREE_DENOM",
        )
        for arm, item in s["forecasts"].items():
            n = up + down
            pos = item["positive"]
            tie = item["ties"]
            need(
                item["pairs"] == up * down
                and 0 <= item["wins2"] <= 2 * up * down
                and item["auc"] == item["wins2"] / (2 * up * down)
                and 0 <= pos <= n - tie <= n
                and 0 <= item["correct"] <= n - tie
                and item["accuracy"] == item["correct"] / n
                and 0 <= item["balanced"] <= 1,
                "AGREE_SCORE",
            )
            if arm == "always_up":
                need(
                    pos == n
                    and item["correct"] == up
                    and item["auc"] == item["balanced"] == 0.5,
                    "AGREE_UP",
                )
    for arm in SCORES:
        a1, b = (row[k]["forecasts"][arm] for k in ("paired_first", "paired_close"))
        need(
            all(a1[k] == b[k] for k in ("positive", "ties"))
            and abs(a1["correct"] - b["correct"])
            <= row["paired_first"]["n"] - row["agree"],
            "AGREE_FIXED",
        )


def check_result(out, p):
    old = read(p["purge_result"])
    need(
        p["parent_terminal"] == PARENT
        and p["purge_terminal"] == PURGED
        and p["clock_terminal"] == CLOCK
        and p["minutes"] == [60]
        and p["distance"] == 0.5
        and p["gap"] == purged.GAP
        and p["inputs"]
        == dict(read(p["purge_plan"])["inputs"], raw_tape=p["raw"]["raw_tape"])
        and out["source_rows_sha256"] == old["source_rows_sha256"]
        and out["checkpoint_sha256"] == old["checkpoint_sha256"]
        and out["model_weights_unchanged"] is out["reference_replay"] is True
        and out["gradient_calls"]
        == out["optimizer_updates"]
        == out["native_forwards"]
        == out["sequence_forwards"]
        == p["maximum_native_forwards"]
        == p["maximum_sequence_forwards"]
        == 0
        and out["training_authorized"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["selection"]
        is out["economic_edge_proven"]
        is out["checkpoint_loaded"]
        is False
        and out["minimum_separation_ns"] == old["minimum_separation_ns"]
        and out["all"]["retained"] == old["retained"]
        and out["all"]["original"]["rows_sha256"] == old["scored_sha256"]
        and out["all"]["original"]["n"] == old["summary"]["rows"]
        and set(out["years"]) == set(YEARS),
        "AGREE_SCOPE",
    )
    require_counts(out["all"])
    for y in YEARS:
        part = out["years"][y]
        prior = old["years"][y]
        require_counts(part)
        need(
            part["original"]["rows_sha256"] == prior["retained_sha256"]
            and part["original"]["n"] == prior["scored"]
            and part["retained"] == prior["retained"],
            "AGREE_YEAR",
        )
    for key in ("raw", "available", "agree"):
        need(
            np.array_equal(
                np.sum([out["years"][y][key] for y in YEARS], axis=0), out["all"][key]
            ),
            "AGREE_SUMS",
        )
    for col in ("paired_first", "paired_close", "terminal", "original"):
        for arm in SCORES:
            need(
                all(
                    sum(v[col]["forecasts"][arm][k] for v in out["years"].values())
                    == out["all"][col]["forecasts"][arm][k]
                    for k in ("correct", "positive", "ties")
                ),
                "AGREE_POOLED",
            )
    return True


def measure(p, guard):
    old = read(p["purge_result"])
    axis = a.load_named(p["inputs"][offsets.SCORES], guard, offsets.FIELDS)
    offsets.check_arrays(axis, read(p["score_result"])["outputs"][offsets.SCORES], axis)
    used, rows = purged.positions(p["axes"], p["blocks"])
    keep, lower = purged.separated(rows, axis["issue"], used)
    need(
        np.array_equal(rows, axis["source_rows"])
        and m.dx.sha(rows) == old["source_rows_sha256"],
        "AGREE_ROWS",
    )
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = a.source._dynamic_train_prefix(
        a.base.raw_owner.load_tape({"inputs": p["raw"]}), a.base.FIT_END
    )
    guard["active_inputs"] = []
    close = rebuild(axis, tape)
    year = axis["issue"].view("datetime64[ns]").astype("datetime64[Y]")
    out = dict(
        all=report(axis, close, keep),
        years={
            k: report(axis, close, keep & (year == np.datetime64(k, "Y")))
            for k in YEARS
        },
        first_order=list(m.dm.CLASSES),
        close_order=list(CATEGORIES),
        minimum_separation_ns=lower,
        source_rows_sha256=m.dx.sha(rows),
        close_sha256=m.dx.sha(close),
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
        limitation="Ex post TRAIN label agreement only. Conditioning on a unique first hit is unavailable at issue. Terminal direction uses exact observed closes, never a FLAT target or profit. Unchanged first-side scores do not give calibrated terminal probabilities.",
    )
    check_result(out, p)
    return out
