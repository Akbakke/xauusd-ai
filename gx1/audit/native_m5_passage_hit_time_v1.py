"""TRAIN-only ranking within year and observed first-hit lead, after forecasting."""

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_momentum_v1 as m

ea, g = m.ea, m.ea.g
w, a, h, need, read, ref = m.w, m.a, m.h, m.need, m.read, m.ref
NAME = "M5_FIRST_PASSAGE_HIT_TIME_20261219_001"
ROOT = h.EVIDENCE / NAME
PLAN = m.run.side(NAME, "PLAN")
RUNTIME = m.run.side(NAME, "RUNTIME")
QUALIFICATION = m.run.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(h.EVIDENCE / m.run.ROLES["mfit"] / "TERMINAL.json"),
    sha256="63d9dc981bce4e28e3314fe1bbd8b2c92a1e2e4325358cb9db12a63ca5f1dbd0",
)
STATES = (
    ("start32", 32, m.CK, "short_result"),
    ("original80", 80, "control80", "long_result"),
    ("reset80", 80, "reset80", "parent_result"),
)
INDEX = a.risk.HORIZONS.index(60)


def sources():
    return sorted(
        [
            *m.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_hit_time_v1.py"),
        ],
        key=lambda x: x["path"],
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    qref, runtime = ref(QUALIFICATION), ref(RUNTIME)
    q, live = read(qref), read(runtime)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    key = m.run.ROLES["mfit"].lower()
    lane = policy[key]
    parent = m.closed(policy, m.run.ROLES["mfit"], PARENT)
    prev = read(lane["plan"])
    tr = prev["trajectory"]
    evidence = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"][
        "evidence"
    ]["passage_mfit"]
    review = evidence["review"]
    grad = read(review["grad_result"], g.ROOT / "RESULT.json")
    early = read(tr["early_plan"], ea.PLAN)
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
        and early["execution"]["guard_limits"] == g.cuda.GUARD_LIMITS,
        "TIME_SOURCES",
    )
    pinned = {v["path"]: v for v in q["sources"]}
    changes = {
        str(h.REPO / p)
        for p in (
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
            "scripts/collect_gx1_handover_readonly.py",
            "scripts/gx1_capped_run.sh",
            "tests/test_gx1_passage_handover_status.py",
            "tests/test_native_m5_passage_diagnosis_v1.py",
        )
    }
    need(
        all(
            pinned[x["path"]] == x or x["path"] in changes
            for x in read(prev["qualification"])["sources"]
        ),
        "TIME_SOURCE_DRIFT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=prev["name"]
    )
    start = read(tr["start_result"])
    control = read(tr["control_result"])
    need(
        evidence["terminal"] == PARENT
        and evidence["result"] == lane["result"]
        and review["decision"] == "REJECT_MASKED_MOMENTUM"
        and parent["screen"]["passed"]
        is parent["dev_scored"]
        is parent["test_data_used"]
        is False
        and parent["trajectory"] == tr
        and parent["cursor"] == control["cursor"] == 80
        and start["cursor"] == 32
        and grad["step32_sha256"] == start["final_sha256"] == start["checkpoint_sha256"]
        and grad["checkpoint_sha256"]
        == control["final_sha256"]
        == control["checkpoint_sha256"]
        and parent["checkpoint_sha256"] == parent["final_sha256"]
        and grad["panel_rows_sha256"]
        == parent["panel_rows_sha256"]
        == tr["panel_rows_sha256"]
        == early["panel_rows_sha256"]
        and grad["panel_rows"] == parent["panel_rows"] == g.N == 8192
        and early["years"] == list(a.TRAIN)
        and early["blocks"] == tr["blocks"]
        and early["long_result"] == tr["control_result"]
        and len(early["inputs"]) == 12
        and early["training_authorized"]
        is early["dev_scored"]
        is early["TEST_authorized"]
        is False,
        "TIME_PARENT",
    )
    inputs = dict(early["inputs"])
    inputs["control80"] = inputs.pop(m.CK)
    inputs[m.CK] = start["outputs"][m.CK]["arrays"]
    need(
        inputs == prev["inputs"]
        and inputs["control80"] == control["outputs"][m.CK]["arrays"],
        "TIME_TRAIN_ONLY",
    )
    inputs["reset80"] = parent["outputs"][m.CK]["arrays"]
    common = {
        k: early[k]
        for k in (
            "years",
            "origins",
            "data_result",
            "sequence_result",
            "scale_result",
            "snapshot",
            "basis",
            "factory",
            "blocks",
            "panel_rows_sha256",
            "execution",
        )
    }
    return dict(
        common,
        name=NAME,
        source_commit=head,
        qualification=qref,
        runtime=runtime,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_result=lane["result"],
        parent_plan=lane["plan"],
        parent_final=lane["final_archive"],
        short_result=tr["start_result"],
        long_result=tr["control_result"],
        gradient_result=review["grad_result"],
        early_plan=tr["early_plan"],
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        maximum_native_forwards=3 * g.N // w.MICRO,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        TEST_authorized=False,
        selection=False,
        maximum_invocations=1,
        question="Can the original sequence rank first side by +60 within the same TRAIN year and exact first-hit lead, overall and in 2023? Compare compact, last sign, constant prior, step 32 and the rejected reset as controls.",
        metrics="Use fixed +60 cumulative conditional UP, pair-weighted AUC at equal year and lead, conditional probability separation, Brier and log loss. Report +10, later and within-batch sensitivity. Per-lead conditional logits at observed lead are retrospective only. No prediction receives realized lead.",
        stop="Require exact historical scores, complete matched support and unchanged checkpoints, optimizer and RNG. No gradients, updates, selection or DEV/TEST.",
        estimate="Three frozen passes of 8192 rows with microbatch 32. Approximately 3 to 6 minutes.",
    )


def wins(score, up):
    # Twice the number of wins with exact ties receiving one unit.
    other = np.sort(score[~up])
    yes = score[up]
    count = int(
        np.searchsorted(other, yes, "left").sum()
        + np.searchsorted(other, yes, "right").sum()
    )
    pairs = len(yes) * len(other)
    auc = ea.d.side.exact_auc(score, up)
    need(
        (auc is None and not pairs)
        or (pairs > 0 and abs(auc - count / (2 * pairs)) < 1e-14),
        "TIME_RANK",
    )
    return count


def group(log_odds, up, last, prior):
    n = len(up)
    need(
        n
        and up.dtype == np.bool_
        and up.shape == last.shape == log_odds.shape
        and np.isfinite(log_odds).all()
        and (np.abs(last) == 1).all(),
        "TIME_GROUP",
    )
    a1 = int(up.sum())
    a0 = n - a1
    p = np.exp(-np.logaddexp(0.0, -log_odds))
    p0 = float(np.exp(-np.logaddexp(0.0, -prior)))
    mean = float(p.mean())
    # Pair sum, including the zero contribution of single-class strata.
    separation = float(a0 * p[up].sum() - a1 * p[~up].sum())
    return dict(
        rows=n,
        up=a1,
        pairs=a1 * a0,
        rank2=wins(log_odds, up),
        last2=wins(last, up),
        separation_sum=separation,
        supported=n if a1 * a0 else 0,
        correct=int(((2.0 * up - 1) * log_odds > 0).sum()),
        last_correct=int(((2.0 * up - 1) * last > 0).sum()),
        p_sum=float(p.sum()),
        squared=float(((p - up) ** 2).sum()),
        constant=float(((mean - up) ** 2).sum()),
        prior_squared=float(((p0 - up) ** 2).sum()),
        loss=float(np.logaddexp(0.0, np.where(up, -log_odds, log_odds)).sum()),
        prior_loss=float(np.logaddexp(0.0, np.where(up, -prior, prior)).sum()),
    )


def combine(groups):
    if not groups:
        return None
    total = {k: sum(v[k] for v in groups) for k in groups[0]}
    n, pairs = total["rows"], total["pairs"]
    return dict(
        rows=n,
        up=total["up"],
        pairs=pairs,
        rows_without_pair=n - total["supported"],
        auc=total["rank2"] / (2 * pairs) if pairs else None,
        last_auc=total["last2"] / (2 * pairs) if pairs else None,
        conditional_separation=total["separation_sum"] / pairs if pairs else None,
        accuracy=total["correct"] / n,
        always_up_accuracy=total["up"] / n,
        last_accuracy=total["last_correct"] / n,
        mean_p_up=total["p_sum"] / n,
        brier=total["squared"] / n,
        prior_brier=total["prior_squared"] / n,
        excess_vs_group_mean=(total["squared"] - total["constant"]) / n,
        log_loss=total["loss"] / n,
        prior_log_loss=total["prior_loss"] / n,
    )


def stratify(score, up, last, prior, year, lead, batch):
    def split(code):
        parts = {}
        for label in np.unique(code):
            mask = code == label
            parts[int(label)] = group(score[mask], up[mask], last[mask], prior)
        return parts

    buckets = split(year * 100 + lead)
    years = split(year)

    def report(parts):
        return combine(list(parts.values()))

    return dict(
        overall=report(split(np.zeros_like(year))),
        year_only=report(years),
        matched=report(buckets),
        batch_matched=report(split(batch * 100 + lead)),
        first=combine([v for k, v in buckets.items() if k % 100 == 2]),
        later=combine([v for k, v in buckets.items() if k % 100 > 2]),
        years={
            str(y): dict(
                pooled=combine([v]),
                matched=combine([val for k, val in buckets.items() if k // 100 == y]),
            )
            for y, v in years.items()
        },
        strata={f"{k // 100}_{5 * (k % 100)}": v for k, v in buckets.items()},
    )


def reports(logits, target, clock, last, years, batches, prior, *, side=None):
    end, code = target
    a.risk._observed(end, code, clock)
    keep = (end <= INDEX + 1) & ((code == 1) | (code == 2)) & (last.abs() == 1)
    need(bool(keep.any()), "TIME_EMPTY")
    # Compute both complete issue-time forecasts before forming observed-time groups.
    cumulative = torch.cat(
        [
            a.risk.cumulative(logits[i], clock[i])[:, INDEX, 1:3]
            for i in a.batches(len(last))
        ]
    )
    need(bool((cumulative[keep] > 0).all()), "TIME_MASS")
    gap = ea.d.side.readout_gap(logits, side)
    constant = ea.d.side.constant_gap(gap, clock, INDEX)
    up, down = cumulative[keep].numpy().T
    fixed = ea.d.side.side_log_odds(up, down, constant[keep.numpy()])
    diagnostic = gap[keep, end[keep] - 2].numpy()
    take = keep.numpy()
    args = (
        (code[keep] == 1).numpy(),
        last[keep].numpy(),
        prior,
        years[take],
        end[keep].numpy(),
        batches[take],
    )
    return dict(
        fixed=stratify(fixed, *args),
        at_hit=stratify(diagnostic, *args),
    )


def check_ranks(report, reference):
    total = report["overall"]
    need(
        total["rows"] == reference["rows"]
        and total["up"] == reference["actual_up"]
        and all(
            abs(total[k] - reference[k]) < 1e-11
            for k in (
                "auc",
                "last_auc",
                "mean_p_up",
                "brier",
                "log_loss",
                "accuracy",
                "last_accuracy",
                "always_up_accuracy",
            )
        )
        and abs(total["prior_brier"] - reference["prior"]["brier"]) < 1e-11
        and abs(total["prior_log_loss"] - reference["prior"]["log_loss"]) < 1e-11,
        "TIME_PARITY",
    )


def verify_strata(report):
    raw = report["strata"]
    need(
        report["matched"]
        == combine(
            [raw[k] for k in sorted(raw, key=lambda k: tuple(map(int, k.split("_"))))]
        )
        and report["matched"]["rows"]
        == report["batch_matched"]["rows"]
        == report["overall"]["rows"]
        and 0
        < report["batch_matched"]["pairs"]
        <= report["matched"]["pairs"]
        <= report["year_only"]["pairs"]
        <= report["overall"]["pairs"]
        and report["first"]["rows"] + report["later"]["rows"]
        == report["overall"]["rows"]
        and set(report["years"]) == set(map(str, a.TRAIN)),
        "TIME_COUNTS",
    )
    for year, item in report["years"].items():
        selected = [v for k, v in raw.items() if k.startswith(year + "_")]
        need(
            item["matched"]["rows"]
            == sum(q["rows"] for q in selected)
            == item["pooled"]["rows"]
            and item["matched"]["pairs"] == sum(q["pairs"] for q in selected)
            and item["matched"]["auc"] == combine(selected)["auc"],
            "TIME_YEAR",
        )


def check_result(out, p):
    parent = read(p["parent_result"])
    gradient = read(p["gradient_result"])
    need(
        out["frozen_hit_time"] is out["model_weights_unchanged"] is True
        and out["training_authorized"]
        is out["dev_scored"]
        is out["test_data_used"]
        is False
        and out["optimizer_updates"] == out["gradient_calls"] == 0
        and out["panel_rows"] == g.N
        and out["panel_rows_sha256"] == p["panel_rows_sha256"]
        and out["native_forwards"] == p["maximum_native_forwards"]
        and out["checkpoint_sha256"] == gradient["checkpoint_sha256"]
        and set(out["runs"]) == {k for k, *_ in STATES},
        "TIME_RESULT",
    )
    support = None
    for label, step, _, key in STATES:
        state = out["runs"][label]
        need(
            state["after_sha256"] == read(p[key])["final_sha256"]
            and set(state["arms"]) == set(w.ARMS),
            "TIME_BOOKEND",
        )
        for arm, data in state["arms"].items():
            fixed = data["fixed"]
            at_hit = data["at_hit"]
            ref_scores = gradient["scores"][str(step)][arm]
            if arm == "sequence" and step == 80:
                prev = parent["candidate" if label == "reset80" else "control"]
                ref_scores = prev["groups"]["all"]["scores"]
                need(data["logits_sha256"] == prev["logits_sha256"], "TIME_LOGITS")
                for year, summary in fixed["years"].items():
                    check_ranks(
                        {"overall": summary["pooled"]},
                        prev["groups"][year]["scores"]["by_minute"]["60"]["common"],
                    )
            if arm == "compact" and label == "reset80":
                need(
                    data == out["runs"]["original80"]["arms"]["compact"], "TIME_COMPACT"
                )
            check_ranks(fixed, ref_scores["by_minute"]["60"]["common"])
            need(
                fixed["first"]["rows"]
                == ref_scores["by_minute"]["10"]["common"]["rows"]
                and abs(
                    at_hit["first"]["log_loss"]
                    - ref_scores["by_minute"]["10"]["common"]["log_loss"]
                )
                < 1e-11
                and abs(
                    at_hit["first"]["brier"]
                    - ref_scores["by_minute"]["10"]["common"]["brier"]
                )
                < 1e-11,
                "TIME_FIRST",
            )
            for report in (fixed, at_hit):
                verify_strata(report)
                matched = {
                    k: tuple(
                        row[x] for x in ("rows", "up", "pairs", "last2", "last_correct")
                    )
                    for k, row in report["strata"].items()
                }
                if support is None:
                    support = matched
                need(support == matched, "TIME_SUPPORT")
    return True


def measure(p, guard):
    with patch.object(torch.optim.AdamW, "step", ea.ad.forbid):
        return frozen(p, guard)


def frozen(p, guard):
    models, provider, *initial = w.build(p, guard)
    pack, target, clock = g.panel(p, guard, initial)
    del initial
    rows = pack["source_rows"]
    digest = hashlib.sha256(rows.tobytes()).hexdigest()
    years = (
        pack["issue_ns"].astype("datetime64[ns]").astype("datetime64[Y]").astype(int)
        + 1970
    )
    need(
        digest == p["panel_rows_sha256"]
        and np.array_equal(provider.issue_ns[rows], pack["issue_ns"])
        and np.array_equal(years, np.repeat(a.TRAIN, 2048)),
        "TIME_TRAIN_PANEL",
    )
    batches = np.arange(len(rows)) // a.B
    last = torch.tensor(pack["current_sign"], dtype=torch.long) - 1
    runs = {}
    calls = 0
    for label, step, key, result in STATES:
        saved = read(p[result])
        opts = m.restore(p, guard, models, saved, key, step)
        for model in models.values():
            model.eval()
        # Use the identical forward route and microbatch size of the signed probe.
        chunks = {k: [] for k in models}
        for i in range(g.BLOCKS):
            for x, features, _, _ in w.batches(
                provider, pack, target, clock, i, "cuda:0"
            ):
                for k, z in w.forward(models, x, features).items():
                    chunks[k].append(z.detach().cpu())
                calls += 1
        arms = {}
        for arm, model in models.items():
            z = torch.cat(chunks[arm])
            base = model.readout.base_logits
            prior = float(base[1]) - float(base[2])
            scores = ea.d.summarize(model, z, target, clock, last)
            expected = (
                read(p["gradient_result"])["scores"][str(step)][arm]
                if label != "reset80" or arm == "compact"
                else saved["candidate"]["groups"]["all"]["scores"]
            )
            need(scores == expected, "TIME_ORIGINAL_SCORES")
            arms[arm] = dict(
                logits_sha256=hashlib.sha256(z.numpy().tobytes()).hexdigest(),
                **reports(z, target, clock, last, years, batches, prior),
            )
        after = w.digest(w.snapshot(models, opts, step, saved["trajectory"]))
        need(
            after == saved["final_sha256"]
            and all(
                not sub.training for model in models.values() for sub in model.modules()
            )
            and all(
                param.grad is None
                for model in models.values()
                for param in model.parameters()
            ),
            "TIME_FROZEN",
        )
        runs[label] = dict(after_sha256=after, arms=arms)
        print("HIT_TIME", label, calls, flush=True)
        del chunks, opts, z
    out = dict(
        frozen_hit_time=True,
        model_weights_unchanged=True,
        optimizer_updates=0,
        gradient_calls=0,
        native_forwards=calls,
        training_authorized=False,
        test_data_used=False,
        dev_scored=False,
        selection=False,
        economic_edge_proven=False,
        panel_rows=len(rows),
        panel_rows_sha256=digest,
        checkpoint_sha256=runs["original80"]["after_sha256"],
        runs=runs,
        limitations="Overlapping TRAIN windows. Condition on unambiguous observable outcomes and known last sign. Grouping by realized lead is retrospective only. No independent evaluation, refit or decision threshold.",
    )
    check_result(out, p)
    return out
