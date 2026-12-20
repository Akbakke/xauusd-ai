"""Frozen +60 close ranking on identical issue-month and last-sign strata."""

import numpy as np

from gx1.audit import native_m5_passage_close_windows_v1 as parent

h, read, ref, need = parent.h, parent.read, parent.ref, parent.need
runner, metrics = parent.solo.g.runner, parent.agreement.m.dm
MONTHS = parent.MONTHS
SIGNS = {"up": 1, "down": -1}
ARMS = ("compact", "sequence")
BAR = 300_000_000_000
NAME = "M5_FIRST_PASSAGE_CLOSE_SIGN_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = runner.side(NAME, "PLAN")
RUNTIME = runner.side(NAME, "RUNTIME")
QUALIFICATION = runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="5ca426b2b435ffe703cef2a61324600185418070b7c2642ddb07a19770c9672a",
)


def plan():
    p = parent.parent.ta.initial.session.admission(NAME, PARENT, parent.NAME)
    runtime = ref(RUNTIME)
    live = read(runtime)
    parent.parent.ta.cuda.core.future_cuda_require_runtime(live)
    previous = read(p["parent_plan"], parent.PLAN)
    old = read(p["parent_result"])
    s, terminal, evidence = parent.lineage()
    need(
        live["source_commit"] == p["source_commit"]
        and p["parent_result"]["sha256"]
        == "9f82ce97595b30714934ba4e239a5fd6d5085a8822df4555b4af66593d034998"
        and parent.check_result(old, previous)
        and old["year"]["terminal"]["n"] == 58374
        and previous["evidence"] == [previous["runtime"], *evidence]
        and previous["replay_plan"] == terminal["plan"]
        and previous["replay_result"] == terminal["result"]
        and previous["inputs"] == s["inputs"]
        and previous["execution"] == s["execution"]
        and previous["months"] == list(MONTHS)
        and previous["years"] == [2024]
        and previous["minutes"] == [60]
        and tuple(p["timeframes"]) == parent.solo.TF,
        "CLOSE_SIGN_PLAN",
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
    p.update(
        runtime=runtime,
        metadata={"runtime": live},
        evidence=[runtime, *evidence],
        question="Does the unchanged first-side score rank +60 close direction within issue month and last M5 sign?",
        mechanism="Reconcile every CLOSE_WINDOWS group. Split terminal outcomes by known last sign, never by a future first event. Compare every UP/DOWN pair within each month and sign, ties half. Also report pairs at least 60 minutes apart.",
        decision="Require AUC above 0.5 for both last signs in 2024, Q4 and December including the spacing check. Report calls, recalls and pair counts. No reversal, threshold selection, calibration or edge claim.",
    )
    return p


def ranks(score, up, issue):
    """Subtract the exact near pairs from all pairs without a quadratic matrix."""
    need(
        score.shape == up.shape == issue.shape
        and issue.ndim == 1
        and issue.dtype == np.int64
        and up.dtype == np.bool_
        and (issue % BAR == 0).all()
        and (np.diff(issue) >= BAR).all(),
        "CLOSE_SIGN_CLOCK",
    )
    info = metrics.stats(score, up)
    pairs, wins = info["pairs"], info["wins2"]
    for k in range(1, min(12, len(up))):
        near = (issue[k:] - issue[:-k] < 12 * BAR) & (up[k:] != up[:-k])
        left, right = score[:-k][near], score[k:][near]
        win = np.where(up[:-k][near], left > right, right > left)
        pairs -= len(left)
        wins -= int(2 * win.sum() + (left == right).sum())
    info.update(
        up_correct=int(((score > 0) & up).sum()),
        down_correct=int(((score < 0) & ~up).sum()),
        hour_pairs=pairs,
        hour_wins2=wins,
    )
    return info


def partition(axis, close, states, use, reference):
    """Only known, nonzero closes on the original availability mask."""
    mask = (
        use
        & np.isfinite(axis["sequence"])
        & (np.abs(axis["last"]) == 1)
        & np.isin(close, (1, 2))
    )
    sha = parent.solo.m.dx.sha
    rows = axis["source_rows"]
    need(
        sha(rows[mask]) == reference["rows_sha256"]
        and np.isfinite(axis["compact"][mask]).all(),
        "CLOSE_SIGN_ROWS",
    )
    result = {}
    for key, sign in SIGNS.items():
        take = mask & (axis["last"] == sign)
        up = close[take] == 1
        result[key] = dict(
            rows_sha256=sha(rows[take]),
            n=len(up),
            up=int(up.sum()),
            states=np.bincount(states[take], minlength=9).tolist(),
            forecasts={
                arm: ranks(axis[arm][take], up, axis["issue"][take]) for arm in ARMS
            },
        )
    validate(result, reference)
    return result


def validate(groups, reference):
    need(set(groups) == set(SIGNS), "CLOSE_SIGN_KEYS")
    last = reference["forecasts"]["last"]
    need(
        sum(g["n"] for g in groups.values()) == reference["n"]
        and sum(g["up"] for g in groups.values()) == reference["up"]
        and last["positive"] == groups["up"]["n"]
        and last["ties"] == 0
        and last["correct"]
        == groups["up"]["up"] + groups["down"]["n"] - groups["down"]["up"],
        "CLOSE_SIGN_MARGINAL",
    )
    for g in groups.values():
        n, u = g["n"], g["up"]
        d = n - u
        states = g["states"]
        need(
            min(u, d) >= 0
            and len(states) == 9
            and sum(states) == n
            and min(states) >= 0
            and states[4] == states[7] == states[8] == 0
            and set(g["forecasts"]) == set(ARMS),
            "CLOSE_SIGN_LABEL",
        )
        for s in g["forecasts"].values():
            tp, tn = s["up_correct"], s["down_correct"]
            pairs, far = s["pairs"], s["hour_pairs"]
            need(
                0 <= tp <= min(u, s["positive"])
                and 0 <= tn <= min(d, n - s["positive"] - s["ties"])
                and 0 <= s["ties"] <= n
                and tp + tn == s["correct"]
                and s["accuracy"] == (s["correct"] / n if n else None)
                and s["balanced"] == ((tp / u + tn / d) / 2 if u and d else None)
                and 0 <= far <= pairs == u * d
                and 0 <= s["hour_wins2"] <= 2 * far
                and 0 <= s["wins2"] - s["hour_wins2"] <= 2 * (pairs - far)
                and s["auc"] == (s["wins2"] / (2 * pairs) if pairs else None),
                "CLOSE_SIGN_STATS",
            )
    for arm in ARMS:
        base = reference["forecasts"][arm]
        cells = [g["forecasts"][arm] for g in groups.values()]
        delta = base["wins2"] - sum(s["wins2"] for s in cells)
        need(
            all(
                sum(s[k] for s in cells) == base[k]
                for k in ("correct", "positive", "ties")
            )
            and 0 <= delta <= 2 * (base["pairs"] - sum(s["pairs"] for s in cells)),
            "CLOSE_SIGN_TOTALS",
        )


def check_result(out, p):
    old = read(p["parent_result"])
    need(
        out["outputs"] == {}
        and sorted(out["months"]) == p["months"] == list(MONTHS)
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
        == p["maximum_native_forwards"]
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
            )
        ),
        "CLOSE_SIGN_SCOPE",
    )
    for key, groups in out["months"].items():
        row = old["months"][key]
        validate(groups, row["terminal"])
        counts = sum(np.asarray(v["states"]) for v in groups.values())
        a = np.array(row["available"])[:, 1:3].sum(1)
        need(
            np.array_equal(
                np.bincount(parent.ordered.opposite.PROJECT, weights=counts), a
            )
            and np.all(counts <= row["eligible_states"]),
            "CLOSE_SIGN_PATHS",
        )
    return True


def measure(p, guard):
    original = read(p["parent_result"])
    replay, axis, close, states, use, months = parent.replay(p, guard)
    need(all(v == original[k] for k, v in replay.items()), "CLOSE_SIGN_REPLAY")
    groups = {
        k: partition(
            axis, close, states, use & (months == np.datetime64(k)), row["terminal"]
        )
        for k, row in replay["months"].items()
    }
    out = {
        k: v
        for k, v in replay.items()
        if k not in ("months", "quarters", "year", "reference", "limitation")
    }
    out.update(
        months=groups,
        limitation="Overlapping reused TRAIN rows. Original first-side scores rank close direction only. No close probability or independent economic evidence.",
    )
    check_result(out, p)
    return out
