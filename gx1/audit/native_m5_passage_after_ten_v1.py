"""Frozen TRAIN update at +10. The forward label starts at the +15 close."""

import numpy as np

from gx1.audit import native_m5_passage_close_activity_v1 as parent

h, read, ref, need = parent.h, parent.read, parent.ref, parent.need
runner, MONTHS, BAR = parent.runner, parent.MONTHS, parent.parent.BAR
leads = parent.context.ordered_check.opposite.leads
NAME = "M5_FIRST_PASSAGE_AFTER_TEN_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = runner.side(NAME, "PLAN")
RUNTIME = runner.side(NAME, "RUNTIME")
QUALIFICATION = runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="6e2cc46c6f048009bc63360848fa9afbeb392307ead0882fa35d3535e5fed1c0",
)
LABELS = ("missing_anchor", "up", "down", "equal", "gap", "missing_endpoint")
SHAPE = (6, 5, 9, 6, 6)


def plan():
    p = parent.session.admission(NAME, PARENT, parent.NAME)
    live = read(ref(RUNTIME))
    parent.windows.parent.ta.cuda.core.future_cuda_require_runtime(live)
    prev = read(p["parent_plan"], parent.PLAN)
    result = read(p["parent_result"])
    s, term, linked = parent.windows.lineage()
    ordered = read(s["parent_result"])
    opposite = read(read(ordered["plan"])["parent_result"])
    cover = read(opposite["plan"])["parent_result"]
    history = read(cover)
    need(
        live["source_commit"] == p["source_commit"]
        and p["parent_result"]["sha256"]
        == "5ddd719cb3beea4949fee93b9aabe094da5422e878d91705af6c35e7f68ec569"
        and parent.check_result(result, prev)
        and prev["replay_plan"] == term["plan"]
        and prev["replay_result"] == term["result"]
        and prev["inputs"] == s["inputs"]
        and prev["execution"] == s["execution"]
        and prev["evidence"][1 : 1 + len(linked)] == linked
        and cover in linked
        and history["cohorts"] == ["retained", "comparable"]
        and history["first_order"] == ["no_hit", "up", "down", "both", "unknown"]
        and history["source_rows_sha256"] == result["source_rows_sha256"]
        and prev["distance"] == 0.5
        and prev["months"] == list(MONTHS)
        and prev["years"] == [2024]
        and prev["minutes"] == [60]
        and tuple(p["timeframes"]) == parent.windows.solo.TF,
        "TEN_PLAN",
    )
    for key in (
        "replay_plan",
        "replay_result",
        "inputs",
        "execution",
        "years",
        "months",
        "minutes",
        "distance",
        "maximum_native_forwards",
        "maximum_sequence_forwards",
        "gradient_calls",
        "dev_scored",
        "selection",
        "resources",
    ):
        p[key] = prev[key]
    p.update(
        runtime=ref(RUNTIME),
        metadata={"runtime": live},
        coverage=cover,
        window_result=prev["window_result"],
        evidence=[ref(RUNTIME), *prev["evidence"][1:], prev["parent_result"]],
        update=10,
        delayed_anchor=15,
        question="At the +10 close, does the observed first-bar state add future direction beyond the change from +5 to +10?",
        mechanism="Reproduce CLOSE_ACTIVITY and LEAD_COVERAGE. Use only the closed +5 and +10 bars and issue ATR for predictors. Keep unknown and unchanged prices separate. UTC update month, mature January through month t-2. Compare early sign versus early sign and state. No smoothing.",
        decision="Primary +15 to +60, nonzero continuous closes, retaining no hit and both. Require both historical classes, lower Brier and log loss and AUC above half within update month and sign for both signs in March-December, Q4 and December. +5 to +60 accounting only.",
    )
    return p


def observed(anchor, close, high, low, width):
    """No observations after +10 enter either predictor."""
    known = np.isfinite(close)
    need(
        anchor.shape == close.shape == high.shape == low.shape == width.shape
        and close.ndim == 1
        and np.isfinite(width).all()
        and (width > 0).all()
        and np.array_equal(known, np.isfinite(high))
        and np.array_equal(known, np.isfinite(low))
        and (low[known] > 0).all()
        and (low[known] <= close[known]).all()
        and (high[known] >= close[known]).all()
        and (anchor[np.isfinite(anchor)] > 0).all(),
        "TEN_INPUT",
    )
    sign = leads.classify(anchor, close, np.zeros_like(known))
    touch = (high - anchor >= width).astype(np.int64) + 2 * (anchor - low >= width)
    return sign, np.where(known & np.isfinite(anchor), touch, 4)


def remaining(price, present, opened):
    """Strict +15 to +60, with exactly ten M5 closes including the endpoints."""
    need(
        price.shape == present.shape == opened.shape == (len(price), 10)
        and opened.dtype == present.dtype == np.bool_
        and np.array_equal(np.isfinite(price), present)
        and (price[present] > 0).all()
        and not (present & ~opened).any(),
        "TEN_REMAINING",
    )
    gap = (opened[:, 1:-1] & ~present[:, 1:-1]).any(1)
    v = leads.classify(price[:, 0], price[:, -1], gap)
    return np.where(v > 5, 4, v)


def pack(sign, state, final, accounting, future):
    data = np.column_stack((sign, state, final, accounting, future))
    need(data.dtype.kind == "i" and ((data >= 0) & (data < SHAPE)).all(), "TEN_KEYS")
    keys, n = np.unique(data, axis=0, return_counts=True)
    return np.column_stack((keys, n)).tolist()


def table(rows):
    v = np.array(rows)
    need(
        v.ndim == 2
        and v.shape[1] == 6
        and v.dtype.kind == "i"
        and (v[:, -1] > 0).all()
        and len(np.unique(v[:, :5], axis=0)) == len(v)
        and ((v[:, :5] >= 0) & (v[:, :5] < SHAPE)).all(),
        "TEN_TABLE",
    )
    a = np.zeros(SHAPE, dtype=np.int64)
    a[tuple(v[:, :5].T)] = v[:, 5]
    need(
        not a[4].any() and not a[1:4, 4].any() and not a[[0, 5], :4].any(), "TEN_PREFIX"
    )
    for first, possible in ((1, (1, 5, 7)), (2, (2, 6, 8)), (3, (3,)), (4, (4,))):
        need(not a[:, first, ~np.isin(np.arange(9), possible)].any(), "TEN_TRANSITION")
    return a


def monthly(ledger):
    """The current and intervening month cannot influence either forecast."""
    need(set(ledger) == set(MONTHS), "TEN_MONTHS")
    out = {}
    for i, m in enumerate(MONTHS):
        if i < 2:
            continue
        past = [ledger[k] for k in MONTHS[: i - 1]]
        need(
            max(v["last_maturity_ns"] for v in past) < ledger[m]["first_update_ns"],
            "TEN_MATURITY",
        )
        prior = sum(table(v["cells"]) for v in past)
        out[m] = {}
        for name, axis in (("remaining", 3), ("accounting", 4)):
            counts = prior.sum((2, axis))[1:3, :4, 1:3]
            pooled = counts.sum(1)
            if not (counts > 0).all():
                out[m][name] = None
            else:
                out[m][name] = dict(
                    sign=(pooled[:, 0] / pooled.sum(1)).tolist(),
                    state=(counts[:, :, 0] / counts.sum(2)).tolist(),
                )
    return out


def check_result(out, p):
    old = read(p["parent_result"])
    cl = read(p["window_result"])["year"]
    grid = read(p["coverage"])["years"]["2024"]["counts"][0][1]
    ledger = out["ledger"]
    need(
        out["outputs"] == {}
        and out["labels"] == list(LABELS)
        and out["reference_replay"] is out["model_weights_unchanged"] is True
        and out["training_authorized"]
        is out["selection"]
        is out["test_data_used"]
        is out["checkpoint_loaded"]
        is out["dev_scored"]
        is out["economic_edge_proven"]
        is False
        and out["native_forwards"]
        == out["sequence_forwards"]
        == out["optimizer_updates"]
        == out["gradient_calls"]
        == 0
        and all(
            out[k] == old[k]
            for k in (
                "checkpoint_sha256",
                "source_rows_sha256",
                "control_sha256",
                "state_sha256",
                "minimum_separation_ns",
                "comparable_sha256",
                "quiet_sha256",
                "slot_sha256",
            )
        )
        and out["references"] == monthly(ledger),
        "TEN_SCOPE",
    )
    whole = sum(table(v["cells"]) for v in ledger.values())
    need(
        np.array_equal(whole.sum((2, 3, 4)).T, leads.collapse(np.asarray(grid)))
        and np.array_equal(whole.sum((0, 1, 3, 4)), cl["eligible_states"])
        and np.array_equal(whole.sum((0, 1, 2, 4)), np.sum(cl["available"], 0)),
        "TEN_ORIGINAL",
    )
    for m, v in ledger.items():
        a = table(v["cells"])
        eligible = a[1:3, :4]
        need(
            v["n"] == int(a.sum())
            and v["issued"] + v["scheduled_out"] == int(eligible.sum())
            and v["issued"] >= int(eligible[:, :, :, :, 1:3].sum())
            and v["first_update_ns"] <= v["last_maturity_ns"] - 10 * BAR
            and np.datetime64(v["first_update_ns"], "ns").astype("datetime64[M]")
            == np.datetime64(m)
            and np.datetime64(v["last_maturity_ns"] - 10 * BAR, "ns").astype(
                "datetime64[M]"
            )
            == np.datetime64(m),
            "TEN_COVERAGE",
        )
    return True


def measure(p, guard):
    replay, axis, ids, states, close, grid = parent.replay(
        read(p["parent_plan"]), guard
    )
    original = read(p["parent_result"])
    need(all(original[k] == v for k, v in replay.items()), "TEN_PREVIOUS")
    tape, at, offset, opened, present, price, width, end, code = grid
    issue = axis["issue"]
    update = issue + 2 * BAR
    dates = update.view("datetime64[ns]").astype("datetime64[M]")
    i = ids[dates[ids].astype("datetime64[Y]") == np.datetime64("2024")]
    need(
        np.array_equal(
            i,
            ids[
                issue[ids].view("datetime64[ns]").astype("datetime64[Y]")
                == np.datetime64("2024")
            ],
        ),
        "TEN_YEAR",
    )
    slots = offset[i, None] + np.arange(12)
    valid = present[slots]
    clock = opened[slots]
    times = issue[i, None] + np.arange(1, 13) * BAR
    expected = times[valid]
    actual = at[slots[valid]]
    need(
        clock[:, :2].all()
        and np.array_equal(tape.issue_ns[actual], expected)
        and np.array_equal(tape.bars_by_timeframe["M5"].available_ns[actual], expected)
        and np.array_equal(update[i], times[:, 1]),
        "TEN_AVAILABLE",
    )
    px = price[slots]
    idx = at[slots[:, 1]]
    high, low = (np.where(valid[:, 1], tape.ohlc[idx, k], np.nan) for k in (1, 2))
    sign, state = observed(px[:, 0], px[:, 1], high, low, width[i])
    future = remaining(px[:, 2:], valid[:, 2:], clock[:, 2:])
    need(
        np.array_equal(state, parent.context.m.dm.state(end[i], code[i], 2)),
        "TEN_STATE",
    )
    scheduled = clock[:, 2] & clock[:, -1]
    issued = np.isin(sign, [1, 2]) & scheduled
    need(not (np.isin(future, (1, 2)) & ~scheduled).any(), "TEN_CLOCK")
    ledger = {}
    for month in MONTHS:
        keep = dates[i] == np.datetime64(month)
        rows = i[keep]
        ledger[month] = dict(
            n=len(rows),
            issued=int(issued[keep].sum()),
            scheduled_out=int((np.isin(sign[keep], [1, 2]) & ~scheduled[keep]).sum()),
            changed_month=int(
                (
                    issue[rows].view("datetime64[ns]").astype("datetime64[M]")
                    != np.datetime64(month)
                ).sum()
            ),
            first_update_ns=int(update[rows].min()),
            last_maturity_ns=int(times[keep, -1].max()),
            cells=pack(
                sign[keep], state[keep], states[rows], close[rows], future[keep]
            ),
        )
    out = {
        k: v
        for k, v in replay.items()
        if k not in ("references", "ledger", "limitation")
    }
    out.update(
        ledger=ledger,
        references=monthly(ledger),
        labels=list(LABELS),
        limitation="TRAIN reuse, updated at +10. No claim on the known move or market execution. +5 to +60 is accounting only.",
    )
    check_result(out, p)
    return out
