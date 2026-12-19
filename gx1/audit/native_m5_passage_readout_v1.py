"""Frozen decomposition of the readout contribution to 60-minute side separation."""

import hashlib
import math
from pathlib import Path
import statistics
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_adamw_v1 as ad

g, w, d, a, h, need, read, ref = ad.g, ad.w, ad.d, ad.a, ad.h, ad.need, ad.read, ad.ref
NAME = "M5_FIRST_PASSAGE_READOUT_20261219_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(ad.ROOT / "TERMINAL.json"),
    sha256="a23dc11ebb9810f3315b092f7475584b81645d06fa5cff3e972a832c13db1a55",
)
PARTS = (*g.PARTS, "momentum")
# The first five gradients must reproduce ADAMW 001. Two further pairs
# separate cumulative side balance from the probability of a unique hit.
AXES = (
    *ad.METRICS,
    "timing",
    "ambiguity",
    "conditional_up",
    "conditional_down",
    "mix_up",
    "mix_down",
)
METRICS = (
    "prefix",
    "side",
    "gap60",
    "separation60",
    "conditional60",
    "mix60",
    "mass60",
)
LOCATIONS = ("first_weights", "late_weights", "bias", "up_down_contrast")


def sources():
    return sorted(
        [*ad.sources(), ref(Path(__file__).resolve())], key=lambda x: x["path"]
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
        "READOUT_SOURCE",
    )
    policy = read(ref(h.POLICY))
    lane = policy[ad.NAME.lower()]
    t = read(PARENT)
    old = read(t["plan"], ad.PLAN)
    prev = read(t["result"], ad.ROOT / "RESULT.json")
    need(
        lane == policy["current_work"]["direction_low_adverse_work"][ad.NAME.lower()]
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
        and ad.check_result(prev, old),
        "READOUT_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=ad.NAME
    )
    unchanged = {v["path"]: v for v in q["sources"]}
    allowed = {
        str(h.REPO / k)
        for k in (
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
        "READOUT_SOURCES_CHANGED",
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
        "READOUT_PINS",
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
        directions=list(PARTS),
        cases=["native", "fixed_denominator", "omit_one"],
        maximum_gradient_calls_per_arm=len(AXES) * old["maximum_native_forwards"],
        question="What drives readout separation on the other 31 TRAIN batches? Hold shared and global clip fixed. Separate timing, ambiguity, side and incoming first moment. Split unique-hit mass from conditional balance.",
        stop="No optimizer steps, changed-weight forward, fitting, selection, DEV or TEST. Verify native projections batch by batch. Recompute second moment for single omissions with the incoming second moment and counters unchanged.",
        estimate="One forward per microbatch with readout-only gradients. Less work than the 679 second full AdamW diagnosis.",
    )


def gradients(model, z, t, c, last):
    values, counts = ad.measurements(z, t, c, last)
    use, labels = a.risk._observed(*t, c)
    losses = d.side.components(z, use, labels[use], *t, c) / a.B
    end, code = t
    common = ((end <= ad.INDEX + 1) & ((code == 1) | (code == 2))).cpu() & (
        last.cpu().abs() == 1
    )
    masks = (common & (code.cpu() == 1), common & (code.cpu() == 2))
    up, down = a.risk.cumulative(z.cpu(), c.cpu())[:, ad.INDEX, 1:3].unbind(1)
    mass = up + down
    need(bool((mass[common] > 0).all()), "READOUT_MASS")
    balance = (up - down) / torch.where(common, mass, 1.0)
    # G = P(unique hit) * conditional balance. The detached mass gives
    # just the balance term of the product rule. G - mix is the mass term.
    extra = tuple(
        x[mask].sum() / a.B
        for x in (balance, mass.detach() * balance)
        for mask in masks
    )
    head = dict(model.readout.named_parameters())
    need(
        list(head) == ["weight", "bias"]
        and head["weight"].shape[0] == len(head["bias"]) == 8,
        "READOUT_LAYOUT",
    )
    objectives = (*values, losses[0], losses[1], *extra)
    need(len(objectives) == len(AXES), "READOUT_AXES")
    matrix = []
    for i, loss in enumerate(objectives):
        weight, bias = torch.autograd.grad(
            loss, tuple(head.values()), retain_graph=i + 1 < len(objectives)
        )
        matrix.append(torch.cat((weight.flatten(), bias)))
    return torch.stack(matrix), counts


def state(model, opt):
    _, active = ad.groups(model, opt)
    head = [active["readout." + k] for k in ("weight", "bias")]
    return (
        torch.cat([p.detach().flatten() for p in head]),
        *(
            torch.cat([opt.state[p][slot].flatten() for p in head])
            for slot in ("exp_avg", "exp_avg_sq")
        ),
        int(opt.state[head[0]]["step"].item()),
    )


def close(x, y, name):
    need(
        math.isfinite(x)
        and math.isfinite(y)
        and math.isclose(x, y, rel_tol=ad.sp.RTOL, abs_tol=ad.sp.ATOL),
        name,
    )


@torch.no_grad()
def split_step(slot, rows, norm):
    """Use the original global clip for every term, including single omissions."""
    theta, m, v, step = slot
    scalar = theta.new_tensor(norm)
    scale = (w.CLIP / (scalar + 1e-6)).clamp(max=1.0)
    raw = dict(zip(g.PARTS, (rows[5], rows[6], rows[1]), strict=True))
    err = float((rows[0].double() - sum(x.double() for x in raw.values())).norm())
    need(
        err <= ad.sp.ATOL + ad.sp.RTOL * float(rows[0].double().norm()),
        "READOUT_FACTOR",
    )
    grad = rows[0] * scale
    native = ad.directions(*slot, grad)
    b1, b2 = w.OPT["betas"]
    rate = w.OPT["lr"] / (1 - b1 ** (step + 1))
    denom = (v * b2).addcmul(grad, grad, value=1 - b2).sqrt() / math.sqrt(
        1 - b2 ** (step + 1)
    ) + w.OPT["eps"]
    factors = {
        k: (x * scale).double() * (-rate * (1 - b1)) / denom.double()
        for k, x in raw.items()
    }
    factors["momentum"] = native[2]
    # Drop one source at a time. Keep v, step, all shared contributions
    # and the original global clip factor fixed. Recompute v_next for each.
    omit = {k: ad.directions(*slot, (rows[0] - x) * scale)[-1] for k, x in raw.items()}
    omit["momentum"] = ad.directions(theta, torch.zeros_like(m), v, step, grad)[-1]
    return native, factors, omit, err, float(scale)


def evaluate(jac, counts, vector):
    """Project a readout-only direction on the complementary rows."""
    dot = (jac @ vector).cpu().numpy() * a.B
    prefix, side, gap, up, down = dot[:5] / counts

    def diff(pair):
        return float(pair[0] / counts[3] - pair[1] / counts[4])

    separation = float(up - down)
    mix = diff(dot[9:11])
    return dict(
        prefix=float(prefix),
        side=float(side),
        gap60=float(gap),
        separation60=separation,
        conditional60=diff(dot[7:9]),
        mix60=mix,
        mass60=separation - mix,
    )


def locate(jac, counts, vector):
    """First and late rows + biases partition the head. Contrast is a separate projection."""
    terms = (jac[3] / int(counts[3]) - jac[4] / int(counts[4])) * a.B
    width = (vector.numel() - 8) // 2
    weights = terms * vector

    def contrast(x):
        return torch.cat(
            [
                rows[:, 1] - rows[:, 2]
                for rows in (x[:-8].view(2, 4, -1), x[-8:].view(2, 4, 1))
            ],
            1,
        )

    return dict(
        first_weights=float(weights[:width].sum()),
        late_weights=float(weights[width:-8].sum()),
        bias=float(weights[-8:].sum()),
        up_down_contrast=float((contrast(terms) * contrast(vector)).sum() * 0.5),
    )


def batch(slot, rows, total, previous, counts, component):
    n = np.array(previous["counts"])
    norm = previous["before_clip"]["native"]
    close(float(rows[0].double().norm()), previous["readout_norm"], "READOUT_NORM")
    for label, k in zip(g.PARTS, (5, 6, 1), strict=True):
        close(
            float(rows[k].double().norm()), component["norm"][label], "READOUT_" + label
        )
    native, factors, omit, err, scale = split_step(slot, rows, norm)
    other = total - rows.double()
    support = counts - n
    need(bool((support > 0).all()) and bool((n > 0).all()), "READOUT_SUPPORT")
    prior = previous["cases"]["native"]
    # Check every original head projection, both inside and outside the batch.
    max_diff = 0.0
    for name, vec in zip(ad.DIRECTIONS, native, strict=True):
        close(float(vec.norm()), prior["readout"]["norms"][name], "READOUT_PROPOSAL")
        for where, jac, c in (("own", rows.double(), n), ("others", other, support)):
            result = evaluate(jac, c, vec)
            for key, value in prior["readout"][where][name].items():
                close(result[key], value, "READOUT_REPLAY_" + key)
                max_diff = max(max_diff, abs(result[key] - value))
    vectors = {"native": native[-1], **factors}
    effects = {k: evaluate(other, support, v) for k, v in vectors.items()}
    locations = {k: locate(other, support, v) for k, v in vectors.items()}
    removed = {k: evaluate(other, support, v) for k, v in omit.items()}
    return dict(
        counts=n.tolist(),
        clip=scale,
        factor_error=err,
        max_replay_error=max_diff,
        effects=effects,
        locations=locations,
        omitted=removed,
    )


def stats(vals):
    need(
        len(vals) == g.BLOCKS and all(math.isfinite(x) for x in vals), "READOUT_FINITE"
    )
    return dict(
        mean=statistics.fmean(vals),
        median=statistics.median(vals),
        positive=sum(x > 0 for x in vals),
        negative=sum(x < 0 for x in vals),
    )


def summarize(records, prior):
    need(len(records) == len(prior) == g.BLOCKS, "READOUT_BATCHES")
    shared = []
    for r, p in zip(records, prior, strict=True):
        original = p["cases"]["native"]
        fixed = original["shared"]["others"]["adamw"]
        shared.append(fixed)
        need(
            r["counts"] == p["counts"]
            and 0 < r["clip"] <= 1
            and math.isfinite(r["factor_error"])
            and math.isfinite(r["max_replay_error"]),
            "READOUT_ROWS",
        )
        for metric, value in original["readout"]["others"]["adamw"].items():
            close(r["effects"]["native"][metric], value, "READOUT_BASE")
            close(
                value + fixed[metric],
                original["all"]["others"]["adamw"][metric],
                "READOUT_SHARED",
            )
        for name in ("native", *PARTS):
            values, loc = r["effects"][name], r["locations"][name]
            close(
                sum(loc[k] for k in LOCATIONS[:3]),
                values["separation60"],
                "READOUT_LOCATION",
            )
            close(
                values["mix60"] + values["mass60"],
                values["separation60"],
                "READOUT_PRODUCT",
            )

    def collect(name, section, keys):
        return {k: stats([r[section][name][k] for r in records]) for k in keys}

    effects = {name: collect(name, "effects", METRICS) for name in ("native", *PARTS)}
    loc = {name: collect(name, "locations", LOCATIONS) for name in ("native", *PARTS)}
    residual = {
        key: max(
            abs(
                r["effects"]["native"][key]
                - math.fsum(r["effects"][k][key] for k in PARTS)
            )
            for r in records
        )
        for key in METRICS
    }
    # Explicitly retain numerical residuals from FP32 reduction and weight rounding.
    need(all(x < 1e-7 for x in residual.values()), "READOUT_RESIDUAL")
    controls = {}
    for name in PARTS:
        controls[name] = dict(
            head=collect(name, "omitted", METRICS),
            change={
                k: stats(
                    [r["omitted"][name][k] - r["effects"]["native"][k] for r in records]
                )
                for k in METRICS
            },
            combined={
                k: stats(
                    [
                        s[k] + r["omitted"][name][k]
                        for r, s in zip(records, shared, strict=True)
                    ]
                )
                for k in shared[0]
            },
        )
    return dict(
        head=effects,
        locations=loc,
        without=controls,
        max_abs_residual=residual,
        max_replay_error=max(r["max_replay_error"] for r in records),
        max_factor_error=max(r["factor_error"] for r in records),
    )


def check_result(out, p):
    prev = read(p["parent_result"])
    need(
        out["frozen_readout"] is out["model_weights_unchanged"] is True
        and out["training_authorized"]
        is out["dev_scored"]
        is out["test_data_used"]
        is False
        and out["optimizer_updates"] == 0
        and out["panel_rows"] == prev["panel_rows"] == g.N
        and out["panel_rows_sha256"]
        == prev["panel_rows_sha256"]
        == p["panel_rows_sha256"]
        and out["checkpoint_sha256"] == prev["checkpoint_sha256"] == out["after_sha256"]
        and out["logits_sha256"] == prev["logits_sha256"]
        and out["scores"] == prev["scores"]
        and out["native_forwards"] == p["maximum_native_forwards"]
        and out["gradient_calls_per_arm"] == p["maximum_gradient_calls_per_arm"]
        and set(out["arms"]) == set(w.ARMS),
        "READOUT_PARITY",
    )
    for arm, rec in out["arms"].items():
        need(
            rec["summary"] == summarize(rec["batches"], prev["arms"][arm]["batches"]),
            "READOUT_SUMMARY",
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
        "READOUT_PANEL",
    )
    saved = read(p["long_result"])
    ck = saved["outputs"][w.CHECKPOINT]
    arrays = a.load_named(ck["arrays"], guard, tuple(ck["array_headers"]))
    opts = {k: w.optimizer(m) for k, m in models.items()}
    w.restore(models, opts, arrays, 80, saved["trajectory"], saved["final_sha256"])
    del arrays
    for model in models.values():
        model.eval()
    old = read(p["parent_result"])
    component = read(p["component_result"])
    last = torch.tensor(pack["current_sign"], dtype=torch.int64) - 1
    panels, laws = ({k: [] for k in w.ARMS} for _ in range(2))
    calls = 0
    for b in range(g.BLOCKS):
        sums = {}
        counts = {k: np.zeros(5, dtype=np.int64) for k in w.ARMS}
        for x, features, t, c in w.batches(provider, pack, target, clock, b, "cuda:0"):
            outputs = w.forward(models, x, features)
            sl = slice(calls * w.MICRO, (calls + 1) * w.MICRO)
            for k, z in outputs.items():
                laws[k].append(z.detach().cpu())
                jac, n = gradients(models[k], z, t, c, last[sl])
                counts[k] += n
                if k in sums:
                    sums[k].add_(jac)
                else:
                    sums[k] = jac
            calls += 1
            del outputs, z
        for k, mat in sums.items():
            need(
                counts[k].tolist() == old["arms"][k]["batches"][b]["counts"]
                and mat.shape[0] == len(AXES)
                and torch.isfinite(mat).all(),
                "READOUT_MASKS",
            )
            panels[k].append(mat)
        if (b + 1) % d.PROBES == 0:
            print("READOUT", b + 1, calls, flush=True)
    del provider, pack
    arms, scores, hashes = {}, {}, {}
    for k, model in models.items():
        logits = torch.cat(laws[k])
        hashes[k] = hashlib.sha256(logits.numpy().tobytes()).hexdigest()
        scores[k] = d.summarize(model, logits, target, clock, last)
        need(
            hashes[k] == old["logits_sha256"][k] and scores[k] == old["scores"][k],
            "READOUT_LOGITS",
        )
        slot = state(model, opts[k])
        total = sum(v.double() for v in panels[k])
        prior = old["arms"][k]
        records = [
            batch(slot, v, total, prev, np.array(prior["counts"]), parts[k]["readout"])
            for v, prev, parts in zip(
                panels[k], prior["batches"], component["per_batch"], strict=True
            )
        ]
        arms[k] = dict(batches=records, summary=summarize(records, prior["batches"]))
        print("FROZEN_READOUT", k, len(records), flush=True)
    after = w.digest(w.snapshot(models, opts, 80, saved["trajectory"]))
    need(
        after == saved["final_sha256"]
        and all(not m.training for model in models.values() for m in model.modules())
        and all(
            v.grad is None for model in models.values() for v in model.parameters()
        ),
        "READOUT_BOOKEND",
    )
    out = dict(
        frozen_readout=True,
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
        gradient_calls_per_arm=calls * len(AXES),
        logits_sha256=hashes,
        scores=scores,
        arms=arms,
        limitations="Local eval derivatives only on overlapping TRAIN windows. Shared proposals and clipping fixed. Incoming momentum is the whole first moment. No attribution of its training history, score change, generalization or economic edge.",
    )
    check_result(out, p)
    return out


def early_comparison():
    """Post-run, linear sensitivity from verified receipts only. No model access."""
    policy = read(ref(h.POLICY))
    lane = policy[NAME.lower()]
    t = read(lane["terminal"], ROOT / "TERMINAL.json")
    p = read(t["plan"], PLAN)
    result = read(t["result"], ROOT / "RESULT.json")
    need(
        lane == policy["current_work"]["direction_low_adverse_work"][NAME.lower()]
        and lane["state"] == "COMPLETE_CONSUMED"
        and t["status"] == "COMPLETE"
        and t["exit_code"]
        == lane["remaining_invocations"]
        == t["remaining_invocations"]
        == 0
        and lane["execution_authorized"] is t["relaunch_allowed"] is False
        and t["result"] == lane["result"]
        and t["plan"] == lane["plan"] == result["plan"]
        and t["claim"] == result["claim"] == lane["claim"]
        and p["parent_terminal"] == PARENT
        and p["parent_result"] == read(PARENT)["result"]
        and check_result(result, p),
        "READOUT_CLOSED",
    )
    prev = read(p["parent_result"])
    years = [y for y in a.TRAIN for _ in p["blocks"][str(y)]["probe"]]
    return {
        arm: early_effect(
            result["arms"][arm]["batches"], prev["arms"][arm]["batches"], years
        )
        for arm in w.ARMS
    }


def early_effect(rows, prior, years):
    """Subtract just the first 4 weight rows' projected incoming term.

    Momentum changes the numerator only. Its removal leaves the denominator
    unchanged. The original FP32 rounding residual is retained, so this is
    a post-hoc linear estimate, not an exact masked FP32 step.
    """
    need(
        len(years) == g.BLOCKS and all(years.count(y) == 8 for y in a.TRAIN),
        "READOUT_YEARS",
    )
    original, masked = [], []
    for row, parent in zip(rows, prior, strict=True):
        control = parent["cases"]["native"]
        total = control["all"]["others"]["adamw"]["separation60"]
        momentum = row["locations"]["momentum"]
        first = momentum["first_weights"]
        # Independent reconstruction from the single omission, late and bias.
        retain = (
            control["shared"]["others"]["adamw"]["separation60"]
            + row["omitted"]["momentum"]["separation60"]
            + momentum["late_weights"]
            + momentum["bias"]
        )
        close(total - first, retain, "READOUT_EARLY")
        original.append(total)
        masked.append(total - first)

    def summarize_axis(seq):
        return dict(
            **stats(seq),
            by_proposal_year={
                str(y): statistics.fmean(
                    x for x, k in zip(seq, years, strict=True) if k == y
                )
                for y in a.TRAIN
            },
        )

    return dict(
        native=summarize_axis(original),
        without_early=summarize_axis(masked),
        improved=sum(x > y for x, y in zip(masked, original, strict=True)),
    )
