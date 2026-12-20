"""Frozen +60 first side, opposite touch and close on the 2024 TRAIN calendar."""

import numpy as np

from gx1.audit import native_m5_passage_side_anchor_v1 as parent
from gx1.audit import native_m5_passage_solo_rank_v1 as solo

h, read, ref, need = parent.h, parent.read, parent.ref, parent.need
agreement, ordered = solo.agreement, solo.ordered_check
NAME = "M5_FIRST_PASSAGE_CLOSE_WINDOWS_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = solo.g.runner.side(NAME, "PLAN")
RUNTIME = solo.g.runner.side(NAME, "RUNTIME")
QUALIFICATION = solo.g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="c4847f171b853c7216f6cb9672d40b27da098f02924407fcaf8ecac61542d7e8",
)
REPLAY = dict(
    path=str(solo.ROOT / "TERMINAL.json"),
    sha256="957f09cedf3bee308a32a9312812aea671b09b0ae5557d11d7bc124ebc8d2bb7",
)
MONTHS = tuple(f"2024-{m:02d}" for m in range(1, 13))
QUARTERS = {f"Q{i + 1}": MONTHS[3 * i : 3 * i + 3] for i in range(4)}
PANELS = ("original", "terminal", "paired_first", "paired_close")


def lineage():
    terminal = read(REPLAY)
    s = read(terminal["plan"], solo.PLAN)
    result = read(terminal["result"])
    oc = read(s["parent_result"])
    op = read(oc["plan"])["parent_result"]
    lc = read(read(op)["plan"])["parent_result"]
    ca = read(read(lc)["plan"])["parent_result"]
    need(
        terminal["status"] == "COMPLETE"
        and terminal["exit_code"] == terminal["remaining_invocations"] == 0
        and terminal["source_unchanged"]
        and not terminal["test_data_used"]
        and s["parent_terminal"] == solo.PARENT
        and s["agreement_result"] == ca
        and s["inputs"]
        == {
            solo.offsets.SCORES: read(s["score_result"])["outputs"][
                solo.offsets.SCORES
            ]["arrays"],
            "raw_tape": read(s["raw"]["raw_result"])["target_tape"],
        }
        and s["inputs"]["raw_tape"] == s["raw"]["raw_tape"]
        and s["raw"]["raw_plan"] == read(s["raw"]["raw_result"])["plan"]
        and s["years"] == list(solo.a.TRAIN)
        and s["gap"] == 288
        and s["distance"] == 0.5
        and s["minutes"] == [60]
        and s["axes"]["2023"]["last_target_maturity_ns"]
        < s["axes"]["2024"]["first_issue_ns"]
        and result["checkpoint_sha256"] == read(s["long_result"])["final_sha256"]
        and all(
            v["checkpoint_sha256"] == result["checkpoint_sha256"]
            and v["source_rows_sha256"] == result["source_rows_sha256"]
            and v.get("control_sha256", v.get("close_sha256"))
            == result["control_sha256"]
            and v["optimizer_updates"] == v["native_forwards"] == 0
            and v["training_authorized"]
            is v["dev_scored"]
            is v["test_data_used"]
            is v["checkpoint_loaded"]
            is False
            for v in (result, oc, read(op), read(lc), read(ca))
        ),
        "WINDOW_SOURCE",
    )
    return (
        s,
        terminal,
        [
            REPLAY,
            terminal["plan"],
            terminal["result"],
            s["parent_result"],
            op,
            lc,
            ca,
            s["score_result"],
            s["long_result"],
            s["purge_result"],
            s["raw"]["raw_plan"],
            s["raw"]["raw_result"],
        ],
    )


def plan():
    p = parent.ta.initial.session.admission(NAME, PARENT, parent.NAME)
    runtime = ref(RUNTIME)
    live = read(runtime)
    parent.ta.cuda.core.future_cuda_require_runtime(live)
    s, terminal, evidence = lineage()
    need(
        live["source_commit"] == p["source_commit"]
        and p["data_result"] == s["data_result"]
        and p["parent_result"]["sha256"]
        == "d3c0ccc7e592608d96da6f98881f22afb71421c0927d3c262bc6d0f7bf90a383"
        and s["execution"] == read(p["parent_plan"])["execution"]
        and tuple(p["timeframes"]) == solo.TF,
        "WINDOW_PLAN",
    )
    p.update(
        runtime=runtime,
        metadata={"runtime": live},
        evidence=[runtime, *evidence],
        replay_plan=terminal["plan"],
        replay_result=terminal["result"],
        inputs=s["inputs"],
        execution=s["execution"],
        years=[2024],
        months=list(MONTHS),
        minutes=[60],
        distance=0.5,
        maximum_native_forwards=0,
        maximum_sequence_forwards=0,
        gradient_calls=0,
        dev_scored=False,
        selection=False,
        question="Does the first barrier still represent anchored close direction in each 2024 TRAIN month and quarter?",
        mechanism="Exact annual replay, then partition only by UTC issue month. Compare the same step-80 choices on each label and their intersection. Keep UNKNOWN, equal prices, missing opens and same-bar ties separate.",
        decision="Descriptive target check. Use 2021-23 counts only for the proportion closing on the first side, by first side alone vs also knowing a later opposite touch. Compare log loss and Brier on identical resolved pairs in each 2024 month and quarter for both first sides. The realized path is unavailable at issue. No selection or trading.",
        resources="One guarded CPU replay of the two original inputs. No checkpoint, model forward, gradient, optimization, new outputs, DEV score or TEST.",
    )
    return p


def rates(annual):
    # Counts in each cell are (disagreement, agreement), never model inputs.
    past = sum(
        np.array(annual[y]["pairs"], dtype=np.int64) for y in ("2021", "2022", "2023")
    )
    need(past.shape == (2, 2, 2) and (past > 0).all(), "WINDOW_SUPPORT")
    return np.stack(
        (
            np.repeat((past[:, :, 1].sum(1) / past.sum((1, 2)))[:, None], 2, axis=1),
            past[:, :, 1] / past.sum(2),
        )
    )


def losses(pairs, prob):
    counts = np.asarray(pairs)
    need(
        counts.shape == (2, 2, 2)
        and counts.dtype.kind == "i"
        and (counts >= 0).all()
        and (counts.sum((1, 2)) > 0).all()
        and prob.shape == (2, 2, 2)
        and ((prob > 0) & (prob < 1)).all(),
        "WINDOW_LOSS",
    )
    actual = np.stack([1 - prob, prob], axis=-1)
    # Each model in this comparison describes labels conditional on a realized path.
    return {
        name: ((values * counts).sum((2, 3)) / counts.sum((1, 2))).tolist()
        for name, values in (
            ("brier", (1 - actual) ** 2),
            ("log_loss", -np.log(actual)),
        )
    }


def window(axis, close, states, use, prob):
    row = agreement.report(axis, close, use)
    detail = ordered.choices(axis, use, states, close)
    row["pairs"] = detail["pairs"]
    row["states"] = detail["states"]
    row["eligible_states"] = (
        np.asarray(detail["scores"]["always_up"]["calls"]).sum(1).tolist()
    )
    row["path_losses"] = losses(row["pairs"], prob)
    return row


def validate(row, prob):
    agreement.require_counts(row)
    v = np.array(row["available"])
    pairs = np.array(row["pairs"])
    need(
        row["path_losses"] == losses(pairs, prob)
        and sum(row["states"]) == row["retained"]
        and np.all(np.asarray(row["states"]) >= row["eligible_states"])
        and np.all(np.asarray(row["eligible_states"]) >= 0)
        and np.array_equal(
            np.bincount(ordered.opposite.PROJECT, weights=row["eligible_states"]),
            v.sum(1),
        )
        and all(
            np.array_equal(pairs[i].sum(0), v[1 + i, [2 - i, 1 + i]]) for i in (0, 1)
        ),
        "WINDOW_LABELS",
    )


def reconcile(parent_row, children):
    for k in (
        "raw",
        "available",
        "no_forecast",
        "missing_last",
        "zero_last",
        "pairs",
        "states",
        "eligible_states",
        "retained",
        "agree",
    ):
        need(
            np.array_equal(parent_row[k], sum(np.asarray(c[k]) for c in children)),
            "WINDOW_TOTALS",
        )
    for panel in PANELS:
        for arm, stats in parent_row[panel]["forecasts"].items():
            need(
                all(
                    stats[k] == sum(c[panel]["forecasts"][arm][k] for c in children)
                    for k in ("correct", "positive", "ties")
                ),
                "WINDOW_SCORES",
            )


def check_result(out, p):
    s = read(p["replay_plan"])
    previous = read(p["replay_result"])
    old = read(s["parent_result"])
    reference = read(s["agreement_result"])["years"]["2024"]
    prob = rates(old["years"])
    year = out["year"]
    need(
        out["reference"] == prob.tolist()
        and out["outputs"] == {}
        and all(
            out[k] == previous[k]
            for k in (
                "checkpoint_sha256",
                "source_rows_sha256",
                "minimum_separation_ns",
                "comparable_sha256",
                "state_sha256",
                "control_sha256",
            )
        )
        and out["training_authorized"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is out["checkpoint_loaded"]
        is out["selection"]
        is False
        and out["optimizer_updates"]
        == out["native_forwards"]
        == out["sequence_forwards"]
        == out["gradient_calls"]
        == p["maximum_native_forwards"]
        == 0
        and out["reference_replay"] is out["model_weights_unchanged"] is True
        and sorted(out["months"]) == p["months"] == list(MONTHS)
        and set(out["quarters"]) == set(QUARTERS)
        and all(year[k] == v for k, v in reference.items())
        and all(year[k] == old["years"]["2024"][k] for k in ("pairs", "states")),
        "WINDOW_REPLAY",
    )
    for row in (year, *out["quarters"].values(), *out["months"].values()):
        validate(row, prob)
    for q, months in QUARTERS.items():
        reconcile(out["quarters"][q], [out["months"][m] for m in months])
    reconcile(year, list(out["quarters"].values()))
    return True


def replay(p, guard):
    s = read(p["replay_plan"])
    need(p["inputs"] == s["inputs"], "WINDOW_INPUTS")
    prior = read(s["agreement_result"])
    old = read(s["parent_result"])
    prob = rates(old["years"])
    axis, keep, lower, close, states, eligible = solo.replay(s, guard)
    rows = axis["source_rows"]
    months = axis["issue"].astype("datetime64[ns]").astype("datetime64[M]")
    use = keep & (months.astype("datetime64[Y]") == np.datetime64("2024"))
    need(
        np.array_equal(
            use,
            keep
            & (rows >= s["axes"]["2024"]["first_source_row"])
            & (rows <= s["axes"]["2024"]["last_source_row"]),
        ),
        "WINDOW_YEAR",
    )

    def group(keys):
        return window(
            axis,
            close,
            states,
            use & np.isin(months, np.array(keys, dtype="datetime64[M]")),
            prob,
        )

    sha = solo.m.dx.sha
    out = dict(
        outputs={},
        reference=prob.tolist(),
        year=group(MONTHS),
        quarters={q: group(v) for q, v in QUARTERS.items()},
        months={m: group([m]) for m in MONTHS},
        checkpoint_sha256=prior["checkpoint_sha256"],
        source_rows_sha256=sha(rows),
        minimum_separation_ns=lower,
        comparable_sha256=sha(rows[eligible]),
        state_sha256=sha(states[eligible]),
        control_sha256=sha(close),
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
        limitation="Reused TRAIN, no refit. Conditional path losses use realized states. No issued close probabilities, executable strategy or edge.",
    )
    check_result(out, p)
    return out, axis, close, states, use, months


def measure(p, guard):
    return replay(p, guard)[0]
