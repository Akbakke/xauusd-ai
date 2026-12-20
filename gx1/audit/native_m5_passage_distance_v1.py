"""Step 80, full TRAIN. Compare frozen side rank at half and one M5 ATR."""

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_interleave_v1 as il
from gx1.audit import native_m5_passage_distance_metrics_v1 as dm
from gx1.audit import native_m5_passage_diagnosis_v1 as d

ci = il.ci

h, x, g, a, w = ci.h, ci.x, ci.g, ci.a, ci.w
read, ref, need = ci.read, ci.ref, ci.need
NAME = "M5_FIRST_PASSAGE_M5_DISTANCE_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(il.ROOT / "TERMINAL.json"),
    sha256="f1e9e840fa555949450553bfe08bdc19daaa2804a2949bb5292a68f13d122963",
)


def sources():
    return sorted(
        [
            *il.sources(),
            ref(Path(__file__).resolve()),
            ref(Path(dm.__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_distance_v1.py"),
        ],
        key=lambda v: v["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    qref, runtime = ref(QUALIFICATION), ref(RUNTIME)
    q, live = read(qref), read(runtime)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[il.NAME.lower()]
    old = x.m.closed(policy, il.NAME, PARENT)
    prev = read(lane["plan"], il.PLAN)

    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_interleave"]
    review = proof["scale_review"]
    origin = policy[d.NAME.lower()]
    diagnosed = x.m.closed(policy, d.NAME, origin["terminal"])
    base = read(origin["plan"], d.PLAN)
    fit = x.m.closed(policy, d.runner.ROLES["extension"], d.PARENT)
    scale = read(base["scale_plan"])
    need(
        q["source_commit"] == live["source_commit"] == head
        and q["name"] == NAME
        and q["sources"] == sources()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and all(
            live[k] == prev["metadata"]["runtime"][k] == base["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == g.cuda.GUARD_LIMITS
        and prev["parent_terminal"] == il.PARENT
        and il.check_result(old, prev)
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and proof["terminal"] == PARENT
        and proof["decision"] == "REJECT_INTERLEAVE_FOR_FIT"
        and review["diagnosis"] == origin["result"]
        and review["scale"] == base["scale_result"] == prev["scale_result"]
        and proof["rank_receipt"] == prev["rank_result"]
        and old["panel_rows_sha256"] == prev["panel_rows_sha256"]
        and base["parent_terminal"] == d.PARENT
        and base["parent_result"] == read(d.PARENT)["result"]
        and fit["cursor"] == 80
        and fit["rows"] == 20480
        and fit["dev_fit"] is fit["test_data_used"] is False
        and fit["final_sha256"]
        == fit["checkpoint_sha256"]
        == diagnosed["checkpoint_sha256"]
        == read(prev["rank_result"])["checkpoint_sha256"]
        and fit["trajectory"]["parent"]["recipe"] == w.recipe()
        and diagnosed["full_train_diagnosis"]
        and diagnosed["optimizer_updates"] == 0
        and prev["years"] == scale["years"] == list(a.TRAIN)
        and prev["factory"]["prior"]["threshold"] == 0.5
        and prev["factory"]["prior"]["delay_bars"] == 1
        and base["minutes"] == list(dm.side.MINUTES)
        and sum(prev["basis"]["rows_per_partition"]) == 283363
        and a.B == 256
        and w.MICRO == 32
        and g.N == 8192,
        "DISTANCE_REFERENCE",
    )
    changed = {
        str(h.REPO / name)
        for name in (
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
        "DISTANCE_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=il.NAME
    )

    need(all(v in q["sources"] for v in d.sources()), "DISTANCE_DIAGNOSIS_SOURCES")
    a.diag.context.archive_verified(
        origin["final_archive"], origin["plan"], "FINAL", name=d.NAME
    )
    common = (
        "years",
        "basis",
        "blocks",
        "factory",
        "origins",
        "snapshot",
        "data_result",
        "scale_result",
        "sequence_result",
        "execution",
    )
    files = base["inputs"]
    need(
        all(base[k] == prev[k] for k in common)
        and base["raw"]
        == {k: scale["inputs"][k] for k in ("raw_tape", "raw_plan", "raw_result")}
        and files
        == {
            **prev["inputs"],
            w.CHECKPOINT: fit["outputs"][w.CHECKPOINT]["arrays"],
            "raw_tape": base["raw"]["raw_tape"],
        }
        and set(files)
        == {
            *map(str, a.TRAIN),
            *a.TARGETS,
            "feature_archive",
            a.SHARED_STATE,
            w.seq.STATE,
            w.CHECKPOINT,
            "raw_tape",
        },
        "DISTANCE_INPUTS",
    )
    return dict(
        {k: prev[k] for k in (*common, "rank_result", "panel_rows_sha256")},
        name=NAME,
        source_commit=head,
        qualification=qref,
        runtime=runtime,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        long_result=base["parent_result"],
        diagnosis_plan=origin["plan"],
        diagnosis_result=origin["result"],
        scale_plan=base["scale_plan"],
        raw=base["raw"],
        inputs=files,
        output_root=str(ROOT),
        output_names=[],
        maximum_invocations=1,
        maximum_native_forwards=1109 + g.N // w.MICRO,
        gradient_calls=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        TEST_authorized=False,
        classes=list(dm.CLASSES),
        minutes=list(dm.side.MINUTES),
        distances=[0.5, 1.0],
        question="Does the original frozen step-80 directional rank transfer from 0.5 to 1 M5 ATR on identical TRAIN rows when side can change?",
        metrics="Primary unvisited TRAIN +60. Intersect unique first hits and known last M5 direction at both distances. Same frozen score, compact and last references. Report individual years, within-year joint hit-lead pairs, flips, coverage, timing, pre-hit adverse bounds, unknowns and six horizons. Visited TRAIN separate. Replay B256 DIAGNOSIS and B32 RANK panel on their own axes.",
        stop="Stop on source, checkpoint, membership, clock, raw event, mask, replay or metric drift. No threshold selection, training, DEV or TEST. A smaller ambiguous set alone cannot justify a new fit.",
        estimate="About 12 to 22 minutes using 932.53 s at 1557 DIAGNOSIS forwards and one additional microbatch replay of the 8192 rows. Frozen, no optimizer step.",
    )


def sha(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


@torch.no_grad()
def annual_logits(provider, pack, models):
    rows = pack["source_rows"]
    need(
        np.array_equal(provider.issue_ns[rows], pack["issue_ns"]),
        "DISTANCE_SOURCE_ROWS",
    )
    arrays = {arm: [] for arm in models}
    for sl in a.batches(len(rows)):
        raw = provider.gather(rows[sl], max_rows=a.B)
        x0 = torch.from_numpy(pack["values"][sl]).to("cuda:0")
        for arm, z in w.forward(models, x0, d.to_gpu(raw)).items():
            arrays[arm].append(z.cpu())
    return {k: torch.cat(v) for k, v in arrays.items()}, len(arrays["compact"])


def verify_reference(axes, arm, scores, expected, *, label):
    # Reconcile DIAGNOSIS under its original log-mass ranking before using the
    # exact constant-odds correction. RANK already used the corrected definition.
    for i, minute in enumerate(dm.side.MINUTES):
        code = dm.state(axes["control_end"], axes["control_code"], minute // 5)
        keep = np.isin(code, [1, 2]) & (np.abs(axes["last"]) == 1)
        up = code[keep] == 1
        z = dm.forecast_stats(scores[keep, i], up)
        r = expected["by_minute"][str(minute)]["common"]
        need(
            len(up) == r["rows"]
            and int(up.sum()) == r["actual_up"]
            and z["auc"] == r["auc"]
            and z["positive"] == r["up"]
            and z["ties"] == r["ties"]
            and dm.stats(axes["last"][keep], up)["auc"] == r["last_auc"]
            and all(
                (z[k] is r[k] is None)
                or (z[k] is not None and r[k] is not None and abs(z[k] - r[k]) < 1e-12)
                for k in ("mean_p_up", "brier", "log_loss", "accuracy")
            ),
            f"DISTANCE_REPLAY_{label}_{arm}_{minute} n={len(up)} auc={z['auc'], r['auc']} brier={z['brier'], r['brier']}",
        )


def select(axis, ids):
    return {key: v[ids] for key, v in axis.items()}


def join(rows):
    return {k: np.concatenate([v[k] for v in rows]) for k in rows[0]}


def report(axis):
    data = {str(m): dm.compare(axis, m) for m in dm.side.MINUTES}
    return dict(
        rows=len(axis["source_rows"]),
        source_rows_sha256=sha(axis["source_rows"]),
        by_minute=data,
    )


def year_data(tape, pack, z, clock, logits, index, expected, reference, year):
    d.transfer._bind(
        tape,
        pack,
        clock,
        index,
        {part: {k: v[ids] for k, v in logits.items()} for part, ids in index.items()},
    )
    axis = dict(
        source_rows=pack["source_rows"],
        last=pack["current_sign"].astype(np.int64) - 1,
        year=np.full(len(clock), year, np.int64),
    )
    # Build all six issue-time forecasts once, before comparing future labels.
    old = {}
    for k, v in logits.items():
        axis[k], old[k] = dm.issue_scores(v, clock)
    unit = a.first.competing_passage(
        tape, pack, a.base.FIT_END, delay=1, unit_atr_tf="M5"
    )
    dm.verify_prices(tape, pack["issue_ns"], clock, z, unit)
    support = {}
    for k, data in zip(dm.SCALES, (z, unit), strict=True):
        need(a.scale_summary(pack, data, clock) == expected[k], "DISTANCE_LEDGER_" + k)
        support[k] = w.digest(
            dict(
                issue_ns=pack["issue_ns"],
                source_rows=pack["source_rows"],
                **{
                    f: data[f]
                    for f in ("outcome", "event_lead", "risk_end_lead", "atr_asof")
                },
            )
        )
        axis[k + "_end"] = data["risk_end_lead"]
        axis[k + "_code"] = data["outcome"]
        known = np.isin(data["outcome"], (1, 2))
        marks = np.full((len(clock), 2), np.nan)
        marks[known] = data["risk_mark_atr"][known, data["outcome"][known] - 1]
        axis[k + "_marks"] = marks
    need(
        support["control"]
        == reference["scale"]["support"]["control"]["ordered_targets_sha256"],
        "DISTANCE_CONTROL",
    )
    for part, ids in index.items():
        scope = select(axis, ids)
        for arm in logits:
            verify_reference(
                scope,
                arm,
                old[arm][ids],
                reference["sides"][part][arm],
                label=str(year) + part,
            )
    return axis, support


def panel_replay(models, provider, pack, target, clock, visit, axis, logits, hashes):
    ids = np.concatenate([np.arange(i * a.B, (i + 1) * a.B) for i in visit["probe"]])
    need(
        len(ids) == 2048
        and np.isin(ids, d.cohort(visit, len(clock))["unvisited"]).all(),
        "DISTANCE_PANEL",
    )
    micro = {k: [] for k in models}
    # Historical RANK used autograd-enabled eval in groups of 32. No backward.
    with torch.enable_grad():
        for i in visit["probe"]:
            for values, features, _, _ in w.batches(
                provider, pack, target, clock, i, "cuda:0"
            ):
                out = w.forward(models, values, features)
                for arm, z in out.items():
                    micro[arm].append(z.detach().cpu())
                del out
    panel = select(axis, ids)
    drift = {}
    for arm in models:
        small = torch.cat(micro[arm])
        hashes[arm].update(small.numpy().tobytes())
        difference = (small - logits[arm][ids]).abs()
        corrected, _ = dm.issue_scores(small, clock[ids])
        native = panel[arm]
        active = np.isfinite(native)
        need(
            np.array_equal(active, np.isfinite(corrected))
            and torch.isfinite(difference).all(),
            "DISTANCE_PANEL_CLOCK",
        )
        drift[arm] = dict(
            logits_max=float(difference.max()),
            values_different=int(difference.count_nonzero()),
            log_odds_max=float(np.max(np.abs(native[active] - corrected[active]))),
            sign_changes=int(
                (np.sign(native[active]) != np.sign(corrected[active])).sum()
            ),
        )
        panel[arm] = corrected
    return panel, ids, drift, len(micro["sequence"])


def check_result(res, p):
    source = read(p["long_result"])
    reference = read(p["rank_result"])["cases"]["80_80"]
    need(
        res["model_weights_unchanged"]
        is res["price_replay"]
        is res["reference_replay"]
        is True
        and res["dev_scored"]
        is res["test_data_used"]
        is res["training_authorized"]
        is res["economic_edge_proven"]
        is res["selection"]
        is False
        and res["native_forwards"] == p["maximum_native_forwards"]
        and res["optimizer_updates"] == res["gradient_calls"] == 0
        and res["checkpoint_sha256"] == source["final_sha256"]
        and res["classes"] == p["classes"] == list(dm.CLASSES)
        and res["panel_logits_sha256"]["sequence"] == reference["logits_sha256"]
        and res["panel"]["source_rows_sha256"]
        == res["full_panel"]["source_rows_sha256"]
        == p["panel_rows_sha256"]
        and res["panel"]["rows"] == res["full_panel"]["rows"] == g.N
        and res["visited"]["source_rows_sha256"] == source["visited_rows_sha256"]
        and res["visited"]["rows"] == source["rows"]
        and res["unvisited"]["rows"] == 262883
        and set(res["years"]) == set(map(str, a.TRAIN)),
        "DISTANCE_FINAL",
    )
    matched = res["panel"]["by_minute"]["60"]["control"]["available"]
    need(
        matched["sequence"]["auc"] == reference["fixed"]["overall"]["auc"]
        and matched["rows"] == reference["fixed"]["overall"]["rows"],
        "DISTANCE_ORIGINAL_RANK",
    )
    scale = read(p["scale_result"])["years"]
    for m in p["minutes"]:
        minute = str(m)
        for part in ("visited", "unvisited", "panel", "full_panel"):
            row = res[part]["by_minute"][minute]
            need(
                dm.validate(row, m) and row["rows"] == res[part]["rows"],
                "DISTANCE_SUMMARY",
            )
        need(
            res["panel"]["by_minute"][minute]["transition"]
            == res["full_panel"]["by_minute"][minute]["transition"],
            "DISTANCE_PANEL_TRUTH",
        )
        for part in ("visited", "unvisited"):
            annual = [v[part]["by_minute"][minute] for v in res["years"].values()]
            need(
                all(dm.validate(v, m) for v in annual)
                and np.array_equal(
                    np.sum([v["transition"] for v in annual], axis=0),
                    res[part]["by_minute"][minute]["transition"],
                ),
                "DISTANCE_ANNUAL",
            )
        for y, yr in res["years"].items():
            for k in dm.SCALES:
                count = np.sum(
                    [
                        yr[part]["by_minute"][minute][k]["classes"]
                        for part in ("visited", "unvisited")
                    ],
                    axis=0,
                )
                lead = np.array(scale[y][k]["by_lead"])[: m // 5 - 1, 1:].sum(0)
                need(
                    count.sum() == scale[y][k]["rows"]
                    and np.array_equal(lead, count[1:4]),
                    "DISTANCE_EXPOSURE",
                )
    return True


def measure(p, guard):
    with patch.object(torch.optim.AdamW, "step", ci.ht.ea.ad.forbid):
        return frozen(p, guard)


def frozen(p, guard):
    models, provider, *first = w.build(p, guard)
    source = read(p["long_result"])
    opts = x.m.restore(p, guard, models, source, w.CHECKPOINT, 80)
    for model in models.values():
        model.eval()
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = a.source._dynamic_train_prefix(
        a.base.raw_owner.load_tape({"inputs": p["raw"]}), a.base.FIT_END
    )
    guard["active_inputs"] = []
    expected = read(p["scale_result"])["years"]
    previous = read(p["diagnosis_result"])["years"]
    years = {}
    parts = {k: [] for k in ("visited", "unvisited", "panel", "full_panel")}
    hashes = {arm: hashlib.sha256() for arm in w.ARMS}
    count = 0
    for y in a.TRAIN:
        key = str(y)
        if y == 2021:
            pack, target, clock = first
            del first
            z = a.load_named(
                p["inputs"][a.TARGETS[0]],
                guard,
                (
                    "issue_ns",
                    "source_rows",
                    "outcome",
                    "event_lead",
                    "risk_end_lead",
                    "anchor_known",
                    "atr_asof",
                    "risk_mark_atr",
                ),
            )
            need(
                all(
                    torch.equal(i, j) for i, j in zip(target, a.tensors(z), strict=True)
                ),
                "DISTANCE_FIRST",
            )
        else:
            pack, z, clock = w.partition(p, guard, y)
            target = a.tensors(z)
        visit = p["blocks"][key]
        index = d.cohort(visit, len(clock))
        logits, passes = annual_logits(provider, pack, models)
        axis, support = year_data(
            tape, pack, z, clock, logits, index, expected[key], previous[key], y
        )
        panel, ids, drift, extra = panel_replay(
            models, provider, pack, target, clock, visit, axis, logits, hashes
        )
        count += passes + extra
        parts["panel"].append(panel)
        parts["full_panel"].append(select(axis, ids))
        years[key] = dict(support=support, panel_drift=drift)
        for part, idx in index.items():
            subset = select(axis, idx)
            parts[part].append(subset)
            years[key][part] = report(subset)
        print("DISTANCE_TRAIN", key, len(clock), count, flush=True)
        del pack, target, clock, z, logits, axis
    panel = join(parts["panel"])
    reference = read(p["rank_result"])["cases"]["80_80"]
    verify_reference(
        panel, "sequence", panel["sequence"], reference["scores"], label="RANK"
    )
    digest = w.digest(w.snapshot(models, opts, 80, source["trajectory"]))
    need(
        digest == source["final_sha256"]
        and all(not mod.training for m in models.values() for mod in m.modules())
        and all(v.grad is None for m in models.values() for v in m.parameters()),
        "DISTANCE_FROZEN",
    )
    out = dict(
        years=years,
        **{k: report(join(v)) for k, v in parts.items()},
        classes=list(dm.CLASSES),
        panel_logits_sha256={k: v.hexdigest() for k, v in hashes.items()},
        checkpoint_sha256=digest,
        price_replay=True,
        reference_replay=True,
        model_weights_unchanged=True,
        native_forwards=count,
        optimizer_updates=0,
        gradient_calls=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        limitation="Frozen 0.5 M5 ATR score at both distances. TRAIN uses shared priors and normalization. Observed outcome intersections and timing are diagnostics only. No selection, refit, independent validation or economic evidence.",
    )
    check_result(out, p)
    return out
