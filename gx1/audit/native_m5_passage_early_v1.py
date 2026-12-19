"""Isolate the incoming first moment on four sequence readout rows. Frozen TRAIN only."""

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_readout_v1 as ro

ad = ro.ad

g, w, d, a, h, need, read, ref = ad.g, ad.w, ad.d, ad.a, ad.h, ad.need, ad.read, ad.ref
NAME = "M5_FIRST_PASSAGE_EARLY_20261219_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(ro.ROOT / "TERMINAL.json"),
    sha256="3ae0d61f9690e4e22c0bf18f1ac701a85cb594778a41b284467c08075a2d2ef4",
)

AXES = (
    *ad.METRICS,
    "cond_up",
    "cond_down",
    "unique60",
    "hit60",
    "brier60",
    "hit10",
    "brier10",
)
METRICS = (
    "prefix",
    "side",
    "gap60",
    "separation60",
    "p_up60",
    "conditional_separation60",
    "unique60",
    "hit60",
    "brier60",
    "hit10",
    "brier10",
)
SCOPES = ("others", "eval2023", "other_years")
CASES = ("native", "masked")


def sources():
    return sorted(
        [*ro.sources(), ref(Path(__file__).resolve())], key=lambda x: x["path"]
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    qref, runtime = ref(QUALIFICATION), ref(RUNTIME)
    q, live = read(qref), read(runtime)
    g.cuda.core.future_cuda_require_runtime(live)
    need(
        q["source_commit"] == live["source_commit"] == head
        and q["name"] == NAME
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and q["sources"] == sources(),
        "EARLY_SOURCE",
    )
    policy = read(ref(h.POLICY))
    lane = policy[ro.NAME.lower()]
    t = read(PARENT)
    old = read(t["plan"], ro.PLAN)
    prev = read(t["result"], ro.ROOT / "RESULT.json")
    need(
        lane == policy["current_work"]["direction_low_adverse_work"][ro.NAME.lower()]
        and lane["terminal"] == PARENT
        and lane["state"] == "COMPLETE_CONSUMED"
        and lane["remaining_invocations"]
        == t["remaining_invocations"]
        == t["exit_code"]
        == 0
        and t["status"] == "COMPLETE"
        and t["plan"] == prev["plan"] == lane["plan"]
        and t["claim"] == prev["claim"] == lane["claim"]
        and t["result"] == lane["result"]
        and t["source_unchanged"] is prev["source_unchanged"] is True
        and t["relaunch_allowed"]
        is lane["execution_authorized"]
        is t["test_data_used"]
        is False
        and ro.check_result(prev, old),
        "EARLY_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=ro.NAME
    )
    unchanged = {v["path"]: v for v in q["sources"]}
    extra = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"][
        "evidence"
    ]["passage_readout"]
    need(
        extra["terminal"] == PARENT
        and extra["result"] == t["result"]
        and extra["early_projection"]["source"] == ref(Path(ro.__file__).resolve())
        and old["parent_terminal"] == ro.PARENT
        and old["parent_result"] == read(ro.PARENT)["result"],
        "EARLY_PREVIOUS",
    )
    allowed = {
        str(h.REPO / k)
        for k in (
            "gx1/audit/native_m5_passage_readout_v1.py",
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
            "scripts/gx1_capped_run.sh",
            "scripts/collect_gx1_handover_readonly.py",
            "tests/test_gx1_passage_handover_status.py",
            "tests/test_native_m5_passage_diagnosis_v1.py",
        )
    }
    need(
        all(
            unchanged[v["path"]] == v or v["path"] in allowed
            for v in read(old["qualification"])["sources"]
        )
        and ref(Path(ad.__file__).resolve())["sha256"]
        == "5fc33b49022e6e79445b19eebf96d56726ac2bff627b71e254a6339888c659d4",
        "EARLY_SOURCES_CHANGED",
    )
    lib = Path(torch.__file__).resolve().parent
    saved = read(old["long_result"])
    need(
        old["torch_pins"]
        == ad.geometry.SOURCE_PINS
        == dict(
            torch_version=str(torch.__version__),
            adamw_py_sha256=ref(lib / "optim/adamw.py")["sha256"],
            clip_grad_py_sha256=ref(lib / "nn/utils/clip_grad.py")["sha256"],
        )
        and all(
            live[k] == old["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and old["execution"]["guard_limits"] == g.cuda.GUARD_LIMITS
        and saved["final_sha256"]
        == prev["checkpoint_sha256"]
        == saved["checkpoint_sha256"]
        and old["inputs"][w.CHECKPOINT] == saved["outputs"][w.CHECKPOINT]["arrays"]
        and len(old["inputs"]) == 12
        and "step32" not in old["inputs"]
        and old["component_result"] == read(ad.sp.PARENT)["result"]
        and old["checkpoint_step"] == saved["cursor"] == 80
        and old["years"] == list(a.TRAIN)
        and old["maximum_invocations"] == 1
        and old["optimizer_updates"] == 0
        and old["training_authorized"]
        is old["TEST_authorized"]
        is old["selection"]
        is old["dev_scored"]
        is False
        and old["maximum_native_forwards"] * w.MICRO == g.BLOCKS * a.B == g.N == 8192
        and saved["trajectory"]["parent"]["recipe"] == w.recipe(),
        "EARLY_PINS",
    )
    return dict(
        old,
        name=NAME,
        source_commit=head,
        qualification=qref,
        runtime=runtime,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=t["plan"],
        parent_result=t["result"],
        parent_final=lane["final_archive"],
        output_root=str(ROOT),
        output_names=[],
        metrics=list(METRICS),
        directions=["sequence.readout.weight[:4].exp_avg"],
        cases=list(CASES),
        adamw_result=old["parent_result"],
        maximum_gradient_calls_per_arm=len(AXES) * old["maximum_native_forwards"],
        question="Does masking only the incoming first moment of readout.weight[:4] reduce the UP gap and improve side separation without damaging losses and hit probabilities? Primary +60, early +10 incidence check. Separate proposals from 2023 and evaluation on 2023.",
        stop="Frozen sequence first-order projections on other batches only, matched clock and prior gradients. Same global clip, bias, late rows, shared update, current gradient, incoming second moment and counters. No step, changed-weight forward, DEV, TEST or selection.",
        estimate="About 20 to 26 minutes using 256 frozen forwards and 12 sequence gradients per microbatch. Reuse the compact model state only for checkpoint identity.",
    )


def axes(z, t, c, last):
    values, n = ad.measurements(z, t, c, last)
    end, code = (x.cpu() for x in t)
    clock = c.cpu()
    probs = a.risk.cumulative(z.cpu(), clock)
    up, down = probs[:, ad.INDEX, 1:3].unbind(1)
    unique = up + down
    valid = clock[:, 0] & clock[:, 1 : ad.INDEX + 1].any(1)
    common = (
        (end <= ad.INDEX + 1) & (last.cpu().abs() == 1) & ((code == 1) | (code == 2))
    )
    need(bool((unique[common] > 0).all()), "EARLY_SUPPORT")
    probability = up / torch.where(common, unique, 1.0)
    extra = [probability[common & (code == k)].sum() / a.B for k in (1, 2)]
    extra.append(unique[valid].sum() / a.B)
    n.extend([n[3], n[4], n[2]])
    hits = []
    for minute in (60, 10):
        i = a.risk.HORIZONS.index(minute)
        event = (code > 0) & (end <= i + 1)
        known = event | (end >= i + 1)
        chance = 1 - probs[known, i, 0]
        error = chance - event[known].double()
        extra.extend([chance.sum() / a.B, error.square().sum() / a.B])
        n.extend([int(known.sum())] * 2)
        hits.append(int(event.sum()))
    return (
        (*values, *extra),
        np.array(n, dtype=np.int64),
        np.array(hits, dtype=np.int64),
    )


def gradients(values, named, active):
    need(len(values) == len(AXES), "EARLY_AXIS")
    matrices = []
    for i, loss in enumerate(values):
        grad = torch.autograd.grad(
            loss,
            tuple(named.values()),
            retain_graph=i + 1 < len(values),
            allow_unused=True,
        )
        need(
            [k for k, v in zip(named, grad, strict=True) if v is not None]
            == list(active),
            "EARLY_GRAD_" + AXES[i],
        )
        matrices.append(torch.cat([v.flatten() for v in grad if v is not None]))
    return torch.stack(matrices)


def masked_vectors(slot, grad, width):
    """The optimizer m buffer stays untouched. Only readout weight rows 0..3 lose history."""
    theta, m, v, step = slot
    need(
        theta.numel() == m.numel() == v.numel() == grad.numel() == 8 * width + 8
        and width > 0
        and step == 80,
        "EARLY_LAYOUT",
    )
    masked = m.clone()
    masked[: 4 * width] = 0
    original = ad.directions(*slot, grad)[-1]
    alternate = ad.directions(theta, masked, v, step, grad)[-1]
    need(
        torch.equal(original[4 * width :], alternate[4 * width :])
        and torch.equal(masked[4 * width :], m[4 * width :]),
        "EARLY_ONLY",
    )
    return original, alternate


def proposal(active, state, raw, prev):
    lengths = [v.numel() for v in active.values()]
    grad = {
        k: x.view_as(v)
        for (k, v), x in zip(active.items(), raw.split(lengths), strict=True)
    }
    clipped, norm = ad.clipped(active, grad)
    need(norm == prev["before_clip"]["native"], "EARLY_CLIP")
    flat = torch.cat([v.flatten() for v in clipped.values()])
    width = active["readout.weight"].shape[1]
    edge = state["shared"][0].numel()
    body = ad.directions(*state["shared"], flat[:edge])[-1]
    native, masked = masked_vectors(state["readout"], flat[edge:], width)
    need(bool((native[: 4 * width] != masked[: 4 * width]).any()), "EARLY_NO_EFFECT")
    for group, vector in (("readout", native), ("shared", body)):
        ro.close(
            float(vector.norm()),
            prev["cases"]["native"][group]["norms"]["adamw"],
            "EARLY_NORM",
        )
    return torch.cat((body, native)), masked - native


def project(jac, full, change):
    base = jac @ full
    delta = jac[:, -change.numel() :] @ change
    return torch.stack((base, base + delta)).cpu().numpy() * a.B


def rates(totals, n):
    need((n > 0).all() and np.isfinite(totals).all(), "EARLY_FINITE")
    x, y, gap, u, v, cu, cd, unique, h60, b60, h10, b10 = totals / n
    p = (totals[5] + totals[6]) / (n[5] + n[6])
    return dict(
        zip(
            METRICS,
            map(float, (x, y, gap, u - v, p, cu - cd, unique, h60, b60, h10, b10)),
            strict=True,
        )
    )


def scopes(year, n, counts, products, own):
    """Subtract the source once from exactly one of the disjoint evaluation sets."""
    blocks = {}
    for k, inside in (("eval2023", year == 2023), ("other_years", year != 2023)):
        blocks[k] = (
            counts[k] - n if inside else counts[k],
            products[k] - own if inside else products[k],
        )
    blocks["others"] = tuple(
        x + y for x, y in zip(blocks["eval2023"], blocks["other_years"], strict=True)
    )
    return {
        k: dict(
            counts=count.tolist(),
            **{
                name: rates(value, count)
                for name, value in zip(CASES, pair, strict=True)
            },
        )
        for k, (count, pair) in blocks.items()
    }


def baseline(values, counts, hits):
    row = rates(values, counts)
    row.update(
        counts=counts.tolist(),
        observed_up60=float(counts[3] / (counts[3] + counts[4])),
        observed_hit60=float(hits[0] / counts[8]),
        observed_hit10=float(hits[1] / counts[10]),
    )
    return row


def summary(records):
    def describe(rows, scope):
        out = {}
        for k in METRICS:
            u = np.array([[v[scope][case][k] for case in CASES] for v in rows])
            need(np.isfinite(u).all(), "EARLY_SUMMARY")
            change = u[:, 1] - u[:, 0]
            out[k] = dict(
                native=float(u[:, 0].mean()),
                masked=float(u[:, 1].mean()),
                delta=float(change.mean()),
                median_delta=float(np.median(change)),
                native_positive=int((u[:, 0] > 0).sum()),
                masked_positive=int((u[:, 1] > 0).sum()),
                higher=int((change > 0).sum()),
                lower=int((change < 0).sum()),
            )
        return out

    groups = {
        "all": records,
        "from2023": [r for r in records if r["year"] == 2023],
        "outside2023": [r for r in records if r["year"] != 2023],
    }
    return {k: {s: describe(rows, s) for s in SCOPES} for k, rows in groups.items()}


def verify_records(records, old, previous):
    need(len(records) == len(old) == len(previous) == 32, "EARLY_BLOCKS")
    replay, approx = [], []
    for r, p, b in zip(records, old, previous, strict=True):
        core = p["cases"]["native"]["all"]
        for scope in ("own", "others"):
            for key, value in core[scope]["adamw"].items():
                x = r[scope]["native"][key]
                ro.close(x, value, "EARLY_NATIVE_" + key)
                replay.append(abs(x - value))
        first = b["locations"]["momentum"]["first_weights"]
        actual = r["others"]["masked"]["separation60"]
        expected = core["others"]["adamw"]["separation60"] - first
        ro.close(actual, expected, "EARLY_ESTIMATE")
        approx.append(abs(actual - expected))
        need(
            r["own"]["counts"][:5] == b["counts"] == p["counts"]
            and r["own"]["counts"][0] == a.B
            and r["others"]["counts"][0] == g.N - a.B
            and r["eval2023"]["counts"][0] == a.B * (8 - int(r["year"] == 2023))
            and all(
                k == x + y
                for k, x, y in zip(
                    r["others"]["counts"],
                    r["eval2023"]["counts"],
                    r["other_years"]["counts"],
                    strict=True,
                )
            ),
            "EARLY_EXCLUSION",
        )
    return dict(max_native_error=max(replay), max_linear_estimate_error=max(approx))


def check_result(out, p):
    orig = read(p["parent_result"])
    old = read(p["adamw_result"])
    need(
        out["frozen_early"]
        is out["model_weights_unchanged"]
        is out["other_entries_equal"]
        is True
        and out["training_authorized"]
        is out["dev_scored"]
        is out["test_data_used"]
        is False
        and out["optimizer_updates"] == 0
        and out["panel_rows"] == orig["panel_rows"] == g.N
        and out["panel_rows_sha256"]
        == orig["panel_rows_sha256"]
        == p["panel_rows_sha256"]
        and out["checkpoint_sha256"] == orig["checkpoint_sha256"] == out["after_sha256"]
        and out["logits_sha256"] == orig["logits_sha256"]["sequence"]
        and out["scores"] == orig["scores"]["sequence"]
        and out["native_forwards"] == p["maximum_native_forwards"]
        and out["gradient_calls"] == p["maximum_gradient_calls_per_arm"]
        and out["masked_coordinates"] == 512
        and [x["year"] for x in out["batches"]]
        == [y for y in a.TRAIN for _ in p["blocks"][str(y)]["probe"]],
        "EARLY_PARITY",
    )
    base = out["baseline"]["all"]
    info = out["scores"]
    need(
        base["counts"][:5] == old["arms"]["sequence"]["counts"]
        and out["baseline"]["eval2023"]["counts"][0] == 2048,
        "EARLY_TOTALS",
    )
    ro.close(
        base["prefix"], info["nll"]["model"]["prefix_nll_per_issue"], "EARLY_PREFIX"
    )
    ro.close(
        base["side"], info["nll"]["model"]["side_per_directional_hit"], "EARLY_SIDE"
    )
    ro.close(base["p_up60"], info["by_minute"]["60"]["common"]["mean_p_up"], "EARLY_UP")
    need(
        out["checks"]
        == verify_records(
            out["batches"],
            old["arms"]["sequence"]["batches"],
            orig["arms"]["sequence"]["batches"],
        )
        and out["summary"] == summary(out["batches"]),
        "EARLY_SUMMARY",
    )
    return True


def measure(p, guard):
    with patch.object(torch.optim.AdamW, "step", ad.forbid):
        return frozen(p, guard)


def frozen(p, guard):
    models, provider, *first = w.build(p, guard)
    pack, target, clock = g.panel(p, guard, first)
    del first
    rows = pack["source_rows"]
    digest = hashlib.sha256(rows.tobytes()).hexdigest()
    need(
        digest == p["panel_rows_sha256"]
        and np.array_equal(provider.issue_ns[rows], pack["issue_ns"]),
        "EARLY_PANEL",
    )
    years = [y for y in a.TRAIN for _ in p["blocks"][str(y)]["probe"]]
    need(
        all(years.count(y) == 8 for y in a.TRAIN)
        and np.array_equal(
            pack["issue_ns"]
            .astype("datetime64[ns]")
            .astype("datetime64[Y]")
            .astype(int)
            + 1970,
            np.repeat(years, a.B),
        ),
        "EARLY_YEARS",
    )
    saved = read(p["long_result"])
    ck = saved["outputs"][w.CHECKPOINT]
    arrays = a.load_named(ck["arrays"], guard, tuple(ck["array_headers"]))
    opts = {k: w.optimizer(m) for k, m in models.items()}
    w.restore(models, opts, arrays, 80, saved["trajectory"], saved["final_sha256"])
    del arrays
    for model in models.values():
        model.eval()
    model, opt = models["sequence"], opts["sequence"]
    named, active = ad.groups(model, opt)
    need(
        tuple(active["readout.weight"].shape) == (8, 128)
        and list(active)[-2:] == ["readout.weight", "readout.bias"],
        "EARLY_ROWS",
    )
    state = ad.state_vectors(active, opt)
    prior = read(p["adamw_result"])["arms"]["sequence"]["batches"]
    previous = read(p["parent_result"])["arms"]["sequence"]["batches"]
    last = torch.tensor(pack["current_sign"], dtype=torch.int64) - 1
    totals = {}
    counts, values, hits = (
        {k: np.zeros(n, dtype=dtype) for k in SCOPES[1:]}
        for n, dtype in ((len(AXES), np.int64), (len(AXES), float), (2, np.int64))
    )
    calls = 0
    saved_proposals = []
    logits = []
    for b, year in enumerate(years):
        group = "eval2023" if year == 2023 else "other_years"
        summed = None
        n = np.zeros(len(AXES), dtype=np.int64)
        for _, features, t, c in w.batches(provider, pack, target, clock, b, "cuda:0"):
            z = model(**features)[0]
            logits.append(z.detach().cpu())
            sl = slice(calls * w.MICRO, (calls + 1) * w.MICRO)
            losses, number, events = axes(z, t, c, last[sl])
            values[group] += np.array([v.detach().item() * a.B for v in losses])
            hits[group] += events
            n += number
            jac = gradients(losses, named, active)
            if summed is None:
                summed = jac
            else:
                summed.add_(jac)
            calls += 1
            del jac, z, losses
        need(
            bool(torch.isfinite(summed).all()) and n[:5].tolist() == prior[b]["counts"],
            "EARLY_BATCH",
        )
        counts[group] += n
        full, change = proposal(active, state, summed[0], prior[b])
        matrix = summed.double()
        own = project(matrix, full, change)
        saved_proposals.append((year, full.cpu(), change.cpu(), n, own))
        if group in totals:
            totals[group].add_(matrix)
        else:
            totals[group] = matrix
        del full, change, summed, matrix
        if (b + 1) % d.PROBES == 0:
            print("EARLY", b + 1, calls, flush=True)
    del provider, pack
    joined = torch.cat(logits)
    scores = d.summarize(model, joined, target, clock, last)
    logit_hash = hashlib.sha256(joined.numpy().tobytes()).hexdigest()
    baselines = {k: baseline(values[k], counts[k], hits[k]) for k in counts}
    baselines["all"] = baseline(
        sum(values.values()), sum(counts.values()), sum(hits.values())
    )
    records = []
    for year, full, change, n, own in saved_proposals:
        vec, delta = full.to("cuda:0"), change.to("cuda:0")
        products = {k: project(v, vec, delta) for k, v in totals.items()}
        reports = scopes(year, n, counts, products, own)
        records.append(
            dict(
                year=year,
                own=dict(counts=n.tolist(), native=rates(own[0], n)),
                **reports,
            )
        )
    checks = verify_records(records, prior, previous)
    after = w.digest(w.snapshot(models, opts, 80, saved["trajectory"]))
    need(
        after == saved["final_sha256"]
        and all(not m.training for model in models.values() for m in model.modules())
        and all(
            v.grad is None for model in models.values() for v in model.parameters()
        ),
        "EARLY_BOOKEND",
    )
    out = dict(
        frozen_early=True,
        model_weights_unchanged=True,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        panel_rows=g.N,
        panel_rows_sha256=digest,
        checkpoint_sha256=saved["final_sha256"],
        after_sha256=after,
        native_forwards=calls,
        gradient_calls=calls * len(AXES),
        logits_sha256=logit_hash,
        scores=scores,
        baseline=baselines,
        masked_coordinates=512,
        other_entries_equal=True,
        batches=records,
        checks=checks,
        summary=summary(records),
        limitations="Local projections in eval at step 80 with overlapping TRAIN windows. Source batch always excluded from evaluation. No forecast at changed weights, no fitting, selection, independent generalization or trading result.",
    )
    check_result(out, p)
    return out
