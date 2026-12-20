"""Does the first AdamW direction transfer across the original 32 TRAIN batches?"""

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_conditional_initial_v1 as ci

h, x, g, a, w = ci.h, ci.x, ci.g, ci.a, ci.w
read, ref, need = ci.read, ci.ref, ci.need
NAME = "M5_FIRST_PASSAGE_CONDITIONAL_BATCHES_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(ci.ROOT / "TERMINAL.json"),
    sha256="5b1142b2a0063658ac25f5bca0b36a57b64e658e97ba6b29712a603ccec4d993",
)
VERSIONS = ("reference", "conditional")


def sources():
    return sorted(
        [
            *ci.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_conditional_batches_v1.py"),
        ],
        key=lambda v: v["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    qref, runtime = ref(QUALIFICATION), ref(RUNTIME)
    q, live = read(qref), read(runtime)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[ci.NAME.lower()]
    old = x.m.closed(policy, ci.NAME, PARENT)
    prev = read(lane["plan"], ci.PLAN)
    fit = read(prev["short_result"])
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_conditional_initial"]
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
        and prev["parent_terminal"] == ci.PARENT
        and ci.check_result(old, prev)
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and proof["terminal"] == PARENT
        and proof["initial_sha256"] == old["initial_sha256"]
        and proof["initial_artifact"] == old["outputs"][ci.STATE]["arrays"]
        and prev["initial"] == ci.specification(prev)
        and fit["role"] == "scientific"
        and fit["rows"] == g.N == 8192
        and fit["cursor"]
        == fit["updates_per_arm"]
        == len(fit["steps"])
        == g.BLOCKS
        == 32
        and prev["blocks"]["2021"]["visited"][: g.BLOCKS] == list(range(g.BLOCKS))
        and prev["years"] == list(a.TRAIN)
        and g.N == g.BLOCKS * a.B
        and prev["optimizer_updates"] == 0
        and prev["maximum_invocations"] == 1
        and prev["training_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is prev["TEST_authorized"]
        is False,
        "BATCH_REFERENCE",
    )
    changed = {
        str(h.REPO / name)
        for name in (
            "gx1/audit/native_m5_passage_conditional_initial_v1.py",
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
        "BATCH_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=ci.NAME
    )
    inputs = {**prev["inputs"], ci.STATE: proof["initial_artifact"]}
    need(
        set(inputs)
        == {
            *map(str, a.TRAIN),
            *a.TARGETS,
            "feature_archive",
            a.SHARED_STATE,
            w.seq.STATE,
            ci.STATE,
        },
        "BATCH_INPUTS",
    )
    return dict(
        {
            k: prev[k]
            for k in (
                "years",
                "basis",
                "blocks",
                "factory",
                "origins",
                "snapshot",
                "data_result",
                "scale_result",
                "sequence_result",
                "short_result",
                "panel_rows_sha256",
                "execution",
                "initial",
            )
        },
        name=NAME,
        source_commit=head,
        qualification=qref,
        runtime=runtime,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        rank_result=prev["parent_result"],
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        maximum_invocations=1,
        maximum_native_forwards=3 * g.N // w.MICRO,
        maximum_gradient_calls_per_arm=2 * g.N // w.MICRO,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        TEST_authorized=False,
        question="Does the conditional side readout consistently improve first-direction ranking and separation or mainly damp the mean across 32 original chronological 2021 TRAIN batches?",
        metrics="Use the same INITIAL and same dropout mask on each batch, no incoming moments. Measure +60 probability derivatives on the same disjoint 8192 TRAIN rows. Compare mean, separation, Brier and side NLL, rank of slopes overall and within year and hit lead. Equal weight per source batch. No best-batch selection.",
        stop="Stop on identity drift, support mismatch, nonfinite or analytical errors. Validate against the first batch. No adoption on a mean shift or pooled result alone. Require agreement in matched rank, separation and calibration including 2023 and 2024 before considering training. No optimizer step, DEV, TEST or selection.",
        estimate="About 6 to 12 minutes from 200 seconds for 272 paired forwards, now 768 forwards including 512 training-mode gradient probes.",
    )


def slopes(delta, target, last, years, base):
    """Rank first derivatives only. Ties split credit. Condition on outcomes after scoring."""
    result = ci.derivative_report(delta, target, last, years, base)
    end, code = (v.numpy() for v in target)
    keep = (
        np.isin(code, [1, 2]) & (end <= ci.ht.INDEX + 1) & (np.abs(last.numpy()) == 1)
    )
    d, up, group = delta.numpy()[keep], code[keep] == 1, years[keep] * 100 + end[keep]
    wins = pairs = 0
    for k, row in result.items():
        mask = (years[keep] == int(k)) if k != "all" else np.ones(len(up), bool)
        m, n = row["actual_up"], row["rows"]
        need(mask.sum() == n and up[mask].sum() == m, "BATCH_SIDE")
        row["slope_auc"] = ci.ht.wins(d[mask], up[mask]) / (2 * m * (n - m))
        if k == "all":
            continue
        count = den = 0
        for key in np.unique(group[mask]):
            part = group == key
            pos = int(up[part].sum())
            den += pos * (int(part.sum()) - pos)
            count += ci.ht.wins(d[part], up[part])
        need(den > 0, "BATCH_PAIRS")
        row.update(
            matched_pairs=den, matched_wins2=count, matched_slope_auc=count / (2 * den)
        )
        wins += count
        pairs += den
    result["all"].update(
        matched_pairs=pairs, matched_wins2=wins, matched_slope_auc=wins / (2 * pairs)
    )
    return result


def representations(models, provider, pack, target, clock, old):
    hidden = {k: [] for k in w.ARMS}
    digests = {k: hashlib.sha256() for k in w.ARMS}
    for block in range(g.BLOCKS):
        for x0, f, _, _ in w.batches(provider, pack, target, clock, block, "cuda:0"):
            out, z = ci.forward(models, (x0, f))
            for arm in models:
                hidden[arm].append(z[arm].detach().cpu())
                digests[arm].update(
                    out[arm][0].detach().cpu().contiguous().numpy().tobytes()
                )
            del out, z
    need(
        all(
            digests[k].hexdigest() == old["panel"][k]["log_mass_sha256"]
            and len(hidden[k]) == g.N // w.MICRO
            for k in models
        ),
        "BATCH_PANEL",
    )
    return {k: torch.cat(v) for k, v in hidden.items()}


def check_scores(report, prev, ref, *, first):
    need(set(report) == set(prev), "BATCH_SCOPE")
    for year, item in report.items():
        paired = ref["matched"] if year == "all" else ref["years"][year]["matched"]
        baseline = prev[year]
        n, u = item["rows"], item["actual_up"]
        den, count = item["matched_pairs"], item["matched_wins2"]
        need(
            n == baseline["rows"] == paired["rows"]
            and u == baseline["actual_up"] == paired["up"]
            and den == paired["pairs"]
            and 0 <= count <= 2 * den
            and item["matched_slope_auc"] == count / (2 * den)
            and 0 <= item["slope_auc"] <= 1
            and all(np.isfinite(v) for v in item.values())
            and abs(item["separation"] - item["on_up"] + item["on_down"]) < 1e-14
            and (not first or all(item[k] == v for k, v in baseline.items())),
            "BATCH_SCORE_" + year,
        )
    for key in ("matched_pairs", "matched_wins2"):
        need(
            sum(v[key] for k, v in report.items() if k != "all") == report["all"][key],
            "BATCH_SUM",
        )


def check_result(out, p):
    old, fit = read(p["parent_result"]), read(p["short_result"])
    fixed = read(p["rank_result"])["cases"]["80_80"]["fixed"]
    need(
        out["initial_sha256"] == out["checkpoint_sha256"] == old["initial_sha256"]
        and out["model_weights_unchanged"] is out["rng_unchanged"] is True
        and out["optimizer_updates"] == 0
        and out["training_authorized"]
        is out["dev_scored"]
        is out["selection"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is False
        and out["fit_rows"] == out["panel_rows"] == g.N
        and out["panel_overlap"] == 0
        and out["panel_rows_sha256"] == p["panel_rows_sha256"]
        and out["native_forwards"] == p["maximum_native_forwards"]
        and out["gradient_calls_per_arm"] == p["maximum_gradient_calls_per_arm"]
        and len(out["batches"]) == g.BLOCKS
        and out["batches"][0]["start"] == old["start"],
        "BATCH_COMPLETE",
    )
    for i, row in enumerate(out["batches"]):
        start = row["start"]
        need(
            row["index"] == i
            and row["support"] == fit["steps"][i]["support"]
            and row["source_up"] + row["source_down"] <= a.B,
            "BATCH_ORDER",
        )
        for arm in w.ARMS:
            orig, new = (start[v][arm] for v in VERSIONS)
            need(
                orig["hidden_sha256"] == new["hidden_sha256"]
                and abs(orig["loss"] - new["loss"]) < 1e-12
                and all(
                    s["cells"] == row["support"]
                    and s["calls"] == a.B // w.MICRO
                    and s["norm"] > 0
                    and 0 < s["clip"] <= 1
                    and s["gradient_error"] < 1e-6
                    and s["dropout_rng_after"]
                    == old["start"]["reference"][arm]["dropout_rng_after"]
                    for s in (orig, new)
                ),
                "BATCH_PROBE",
            )
            for version in VERSIONS:
                check_scores(
                    row["scores"][arm][version],
                    old["panel"][arm]["directional_derivatives"][version],
                    fixed,
                    first=i == 0,
                )
    return True


def measure(p, guard):
    with (
        patch.object(torch.optim.AdamW, "step", ci.ht.ea.ad.forbid),
        patch.object(w, "optimizer", ci.ht.ea.ad.forbid),
    ):
        return frozen(p, guard)


def frozen(p, guard):
    old = read(p["parent_result"])
    original, provider, *first = w.build(p, guard)
    spec = p["initial"]
    before = w.digest(ci.state(original, spec))
    models = ci.candidate(original, spec["train_counts"])
    saved = old["outputs"][ci.STATE]
    restored = a.load_named(p["inputs"][ci.STATE], guard, tuple(saved["array_headers"]))
    ci.verify_initial(models, spec, restored, old["initial_sha256"])
    del restored
    pack, target, clock = g.panel(p, guard, first)
    rows = pack["source_rows"]
    fit = first[0]["source_rows"][: g.N]
    years = (
        pack["issue_ns"].astype("datetime64[ns]").astype("datetime64[Y]").astype(int)
        + 1970
    )
    last = torch.tensor(pack["current_sign"], dtype=torch.long) - 1
    order = hashlib.sha256(rows.tobytes()).hexdigest()
    overlap = len(np.intersect1d(fit, rows))
    need(
        order == p["panel_rows_sha256"]
        and len(np.unique(rows)) == len(np.unique(fit)) == g.N
        and not overlap
        and np.array_equal(provider.issue_ns[rows], pack["issue_ns"])
        and np.array_equal(provider.issue_ns[fit], first[0]["issue_ns"][: g.N])
        and np.all(np.diff(provider.issue_ns[fit]) > 0)
        and np.array_equal(years, np.repeat(a.TRAIN, g.N // len(a.TRAIN)))
        and hashlib.sha256(fit[: a.B].tobytes()).hexdigest() == old["fit_rows_sha256"],
        "BATCH_ROWS",
    )
    hidden = representations(models, provider, pack, target, clock, old)
    need(w.digest(ci.state(models, spec)) == old["initial_sha256"], "BATCH_PANEL_STATE")
    print("FROZEN_REPRESENTATIONS", len(rows), flush=True)
    batches = []
    for i in range(g.BLOCKS):
        sl = slice(i * a.B, (i + 1) * a.B)
        use, labels = a.risk._observed(*(v[sl] for v in first[1]), first[2][sl])
        start = {}
        scores = {k: {} for k in models}
        for key, arm_set in zip(VERSIONS, (original, models), strict=True):
            # Only the batch varies. Rewind dropout and use the same zero moments every time.
            start[key], moves = ci.first_batch(arm_set, (provider, *first), index=i)
            for arm, m in arm_set.items():
                base = m.readout.base_logits.cpu()
                delta = ci.changes(
                    hidden[arm], clock, moves[arm], key == "conditional", base
                )
                scores[arm][key] = slopes(delta, target, last, years, base)
        if i == 0:
            need(
                start == old["start"]
                and all(
                    all(scores[k][m][y][field] == v for field, v in d.items())
                    for k in models
                    for m in VERSIONS
                    for y, d in old["panel"][k]["directional_derivatives"][m].items()
                ),
                "BATCH_FIRST",
            )
        batches.append(
            dict(
                index=i,
                support=int(use.sum()),
                source_up=int((labels[use] == 1).sum()),
                source_down=int((labels[use] == 2).sum()),
                start=start,
                scores=scores,
            )
        )
    final = w.digest(ci.state(models, spec))
    need(
        w.digest(ci.state(original, spec)) == before
        and final == old["initial_sha256"]
        and all(
            v.grad is None
            for group in (original, models)
            for m in group.values()
            for v in m.parameters()
        ),
        "BATCH_BOOKEND",
    )
    calls = sum(
        r["start"][version]["sequence"]["calls"]
        for r in batches
        for version in VERSIONS
    )
    out = dict(
        initial_sha256=old["initial_sha256"],
        checkpoint_sha256=final,
        model_weights_unchanged=True,
        rng_unchanged=True,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        fit_rows=len(fit),
        fit_rows_sha256=hashlib.sha256(fit.tobytes()).hexdigest(),
        panel_rows=len(rows),
        panel_rows_sha256=order,
        panel_overlap=overlap,
        batches=batches,
        native_forwards=calls + len(rows) // w.MICRO,
        gradient_calls_per_arm=calls,
        limitation="32 alternative first gradients on 2021 TRAIN, one fixed dropout stream. Rank of infinitesimal slopes, not forecasts or a trajectory. Repeated correlated panel, no independent validation.",
    )
    check_result(out, p)
    return out
