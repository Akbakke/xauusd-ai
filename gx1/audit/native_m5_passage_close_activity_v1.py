"""Last fully closed M5 range in the expanding 2024 TRAIN direction reference."""

import numpy as np

from gx1.audit import native_m5_passage_close_sign_v1 as parent
from gx1.audit import native_m5_passage_path_context_v1 as context

h, read, ref, need = parent.h, parent.read, parent.ref, parent.need
windows, runner, MONTHS = parent.parent, parent.runner, parent.MONTHS
session = windows.parent.ta.initial.session
NAME = "M5_FIRST_PASSAGE_CLOSE_ACTIVITY_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = runner.side(NAME, "PLAN")
RUNTIME = runner.side(NAME, "RUNTIME")
QUALIFICATION = runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="0b7a76b2b2474aed638f8a6acbc73ec2c503feaede6b69d56dd2484ba02bd5e0",
)
CONTEXT = dict(
    path=str(context.ROOT / "TERMINAL.json"),
    sha256="fd917f21fff6a45eacb566247b4050c80cc88b5034b990d78330c28882d65fe9",
)
TARGETS = ("terminal", "original")


def plan():
    p = session.admission(NAME, PARENT, parent.NAME)
    runtime = ref(RUNTIME)
    live = read(runtime)
    windows.parent.ta.cuda.core.future_cuda_require_runtime(live)
    previous = read(p["parent_plan"], parent.PLAN)
    old = read(p["parent_result"])
    t = read(CONTEXT)
    cp = read(t["plan"], context.PLAN)
    s, terminal, evidence = windows.lineage()
    need(
        live["source_commit"] == p["source_commit"]
        and p["parent_result"]["sha256"]
        == "7774688632b9dd94bbeb5a78ace3c711f5bc4aa3bfd56fe6623fca654c2ef7d5"
        and t["status"] == "COMPLETE"
        and t["exit_code"] == t["remaining_invocations"] == 0
        and not t["test_data_used"]
        and t["source_unchanged"]
        and parent.check_result(old, previous)
        and previous["evidence"] == [previous["runtime"], *evidence]
        and previous["inputs"] == s["inputs"]
        and previous["execution"] == s["execution"]
        and cp["parent_result"] == terminal["result"] == previous["replay_result"]
        and cp["ordered_result"] == s["parent_result"]
        and previous["replay_plan"] == terminal["plan"]
        and all(
            s[k] == cp[k]
            for k in (
                "inputs",
                "axes",
                "blocks",
                "distance",
                "agreement_result",
                "raw",
                "score_result",
            )
        )
        and cp["distance"] == 0.5
        and previous["months"] == list(MONTHS)
        and tuple(p["timeframes"]) == windows.solo.TF,
        "ACTIVITY_PLAN",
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
        p[key] = previous[key]
    w = previous["parent_result"]
    p.update(
        runtime=runtime,
        metadata={"runtime": live},
        window_result=w,
        context_result=t["result"],
        evidence=[runtime, *evidence, w, CONTEXT, t["plan"], t["result"]],
        question="Does last M5 high-low >= half the issue ATR14 improve direction beyond last sign?",
        mechanism="Replay PATH_CONTEXT as-of ratios and CLOSE_SIGN strata. Count both close and first outcomes independently. Compare expanding 2024 through month t-2 by sign with and without this single split. Require both historical outcomes. No smoothing.",
        decision="For the nonzero +60 close require lower Brier and log loss and within-month-and-sign AUC above half in March to December, Q4 and December, both signs separately. First side is diagnostic only. No search or trading.",
    )
    return p


def counts(sign, quiet, label):
    """Axes: UP/DOWN last, below/at least half ATR, UP/DOWN outcome."""
    need(
        sign.shape == quiet.shape == label.shape
        and sign.ndim == 1
        and (np.abs(sign) == 1).all()
        and np.isfinite(quiet).all()
        and (quiet <= 0).all()
        and np.isin(label, range(6)).all(),
        "ACTIVITY_CELLS",
    )
    use = (label == 1) | (label == 2)
    idx = 4 * (sign[use] < 0) + 2 * (quiet[use] <= -0.5) + (label[use] == 2)
    return np.bincount(idx, minlength=8).reshape(2, 2, 2).tolist()


def references(history):
    """Only earlier mature counts. Return unknown for an unsupported partition."""
    past = np.asarray(history)
    need(
        past.ndim == 4
        and past.shape[1:] == (2, 2, 2)
        and len(past) > 0
        and past.dtype.kind == "i"
        and (past >= 0).all(),
        "ACTIVITY_HISTORY",
    )
    v = past.sum(0)
    if not (v > 0).all():
        return None
    both = v.sum(1)
    return dict(
        last=(both[:, 0] / both.sum(1)).tolist(),
        activity=(v[:, :, 0] / v.sum(2)).tolist(),
    )


def calendar(ledger):
    need(set(ledger) == set(MONTHS), "ACTIVITY_MONTHS")
    return {
        m: {k: references([ledger[q][k] for q in MONTHS[: i - 1]]) for k in TARGETS}
        for i, m in enumerate(MONTHS)
        if i >= 2
    }


def validate(v, panel):
    grid = np.asarray(v)
    need(
        grid.shape == (2, 2, 2) and grid.dtype.kind == "i" and (grid >= 0).all(),
        "ACTIVITY_GRID",
    )
    u, d = grid.sum(1).tolist()
    last = panel["forecasts"]["last"]
    need(
        int(grid.sum()) == panel["n"]
        and u[0] + d[0] == panel["up"]
        and last["positive"] == sum(u)
        and last["correct"] == u[0] + d[1]
        and last["ties"] == 0,
        "ACTIVITY_MARGINALS",
    )


def check_result(out, p):
    cl = read(p["window_result"])
    prev = read(p["parent_result"])
    ctx = read(p["context_result"])
    ledger = out["ledger"]
    need(
        out["reference_replay"] is out["model_weights_unchanged"] is True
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
        and out["outputs"] == {}
        and set(ledger) == set(MONTHS)
        and all(
            out[k] == ctx[k] == prev[k]
            for k in (
                "checkpoint_sha256",
                "source_rows_sha256",
                "control_sha256",
                "state_sha256",
                "minimum_separation_ns",
                "comparable_sha256",
            )
        )
        and out["quiet_sha256"] == ctx["quiet_sha256"]
        and out["slot_sha256"] == ctx["slot_sha256"],
        "ACTIVITY_REPLAY",
    )
    for m in MONTHS:
        for k in TARGETS:
            validate(ledger[m][k], cl["months"][m][k])
    need(
        calendar(ledger) == out["references"]
        and sum(np.sum(ledger[m]["terminal"]) for m in MONTHS[2:]) == 48491,
        "ACTIVITY_REFERENCE",
    )
    return True


def replay(p, guard):
    s = read(p["replay_plan"])
    prior = read(s["agreement_result"])
    old = read(p["parent_result"])
    cl = read(p["window_result"])
    cohort, grid = context.replay_grid(
        s, guard, prior, read(s["parent_result"]), read(p["replay_result"])
    )
    axis, ids, dates, states, slot, quiet, close, lower = cohort
    ledger = {}
    for m in MONTHS:
        use = dates == np.datetime64(m, "M")
        take = ids[use]
        row = cl["months"][m]
        mask = np.zeros(len(close), bool)
        mask[take] = True
        need(
            parent.partition(axis, close, states, mask, row["terminal"])
            == old["months"][m]
            and windows.agreement.report(axis, close, mask)["original"]
            == row["original"],
            "ACTIVITY_ROWS",
        )
        ledger[m] = {
            k: counts(axis["last"][take], quiet[use], y[take])
            for k, y in zip(TARGETS, (close, axis["control"]), strict=True)
        }
    sha = context.m.dx.sha
    rows = axis["source_rows"]
    out = dict(
        outputs={},
        ledger=ledger,
        references=calendar(ledger),
        checkpoint_sha256=prior["checkpoint_sha256"],
        source_rows_sha256=sha(rows),
        control_sha256=sha(close),
        state_sha256=sha(states[ids]),
        comparable_sha256=sha(rows[ids]),
        slot_sha256=sha(slot),
        quiet_sha256=sha(quiet),
        minimum_separation_ns=lower,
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
        limitation="TRAIN only. Last closed range is known at issue. Distinct masks for first and close. No entry gate, independent test or economic inference.",
    )
    check_result(out, p)
    return out, axis, ids, states, close, grid


def measure(p, guard):
    return replay(p, guard)[0]
