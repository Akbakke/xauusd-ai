"""Frozen matched decomposition of the +60 close gap. No optimizer or selection."""

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_score_v1 as base
from gx1.models import native_m5_close_level_v1 as level

ep, post, w, a, h = base.ep, base.post, base.w, base.a, base.h
path, task, read, ref, need = base.path, base.task, base.read, base.ref, base.need
NAME = "M5_FIRST_PASSAGE_POST_HIT_LEVEL_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
RUNTIME = base.runner.side(NAME, "RUNTIME")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT_NAME = base.NAME
PARENT = dict(
    path=str(base.ROOT / "TERMINAL.json"),
    sha256="0a5cc87aef9c81095ae301f72464e0693c33724f143afbf195ca9beaca69bb0a",
)
FILES = tuple(f"CLOSE_LEVEL_{year}.npz" for year in base.YEARS)
PARTS = ("base", "fused", "attended_m5", "global", "gated_intercept")
AT = level.AT


def protocol():
    return dict(
        control=base.FINAL,
        lead_minutes=60,
        anchor_minutes=5,
        lookback_ns=level.WEEK,
        history="Only preceding raw issued gaps minus fixed TRAIN prior. Use scheduled +5 and +60 even if outcomes are missing. No current row. No backward fill. Carry history across partitions.",
        change="Subtract trailing mean residual from direct conditional log odds. Preserve equal mass, other leads, first side and ordered probability. No training.",
        primary="Require lower monthly mean absolute UP-call bias, Brier and log loss versus unchanged control in 2025, 2026 H1, Q2. Require AUC and balanced accuracy improvements and both recalls positive. Report June separately. No threshold search.",
        comparison="Also compare proper scores against TRAIN prior and accuracy against always UP. Report per year and month. No selection, scaling or TEST.",
        parts=list(PARTS),
        equality="Separate exact close equality, censoring and same-bar ambiguity.",
        test_data_used=False,
    )


def plan():
    qref = ref(QUALIFICATION)
    q = read(qref)
    h.head_clear(q["source_commit"])
    policy = read(ref(h.POLICY))
    lane = policy[PARENT_NAME.lower()]
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    base.recent.require_dev(goal)
    need(
        q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["name"] == NAME
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["protocol"] == protocol()
        and all(ref(h.typed(v)) == v for v in q["sources"]),
        "LEVEL_SOURCE",
    )
    term = read(PARENT)
    prev = read(term["plan"], base.PLAN)
    out = read(term["result"])
    live = read(ref(RUNTIME))
    w.f.cuda.core.future_cuda_require_runtime(live)
    need(
        term["status"] == "COMPLETE"
        and term["exit_code"]
        == term["remaining_invocations"]
        == lane["remaining_invocations"]
        == 0
        and lane["terminal"]
        == PARENT
        == goal["evidence"]["post_hit_score_002"]["terminal"]
        and not lane["execution_authorized"]
        and not term["test_data_used"]
        and term["source_unchanged"]
        and lane["result"] == term["result"]
        and term["result"]["sha256"]
        == "ccb462088f58febe484e7bba0f173c3c69b77bec1a90d2ce8db3a79ab18a4e59"
        and lane["plan"] == term["plan"] == out["plan"]
        and term["plan"]["sha256"]
        == "93ed59a832f99b021cacb205df22d0a40cf5dde2ff56488d1d1f109719b666a0"
        and base.check_result(out, prev)
        and out["outputs"] == {}
        and prev["score"] == ep.evaluation()
        and prev["execution"]["guard_limits"] == w.f.cuda.GUARD_LIMITS
        and live["source_commit"] == q["source_commit"]
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        ),
        "LEVEL_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], term["plan"], "FINAL", name=PARENT_NAME
    )
    base.checked_reference(prev)
    p = dict(prev)
    proof = [
        ref(RUNTIME),
        prev["parent_plan"],
        prev["parent_terminal"],
        prev["parent_result"],
        prev["parent_final"],
        *prev["evidence"],
    ]
    need(
        len({v["path"] for v in proof}) == len(proof)
        and all(ref(h.typed(v)) == v for v in proof),
        "LEVEL_PROOF",
    )
    p.update(
        name=NAME,
        qualification=qref,
        runtime=ref(RUNTIME),
        source_commit=q["source_commit"],
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=term["plan"],
        parent_result=term["result"],
        parent_final=lane["final_archive"],
        train_result=prev["parent_result"],
        output_root=str(ROOT),
        output_names=list(FILES),
        evidence=proof,
        protocol=protocol(),
        maximum_native_forwards=1522,
    )
    need(
        p["maximum_invocations"] == 1
        and p["training_authorized"] is p["TEST_authorized"] is p["selection"] is False
        and p["years"] == list(base.YEARS)
        and p["optimizer_updates"] == 0,
        "LEVEL_DOMAIN",
    )
    return p


def contributions(net, head, source, projected, hidden, gap):
    """Resolve the actual LayerNorm and GELU gates, not independent TF effects."""
    layer = net.entry_q_joint_norm
    affine = net.entry_q_joint_in
    width = affine.out_features
    need(
        source.shape == (len(gap), 4 * width)
        and projected.shape == hidden.shape == (len(gap), width),
        "LEVEL_WIDTH",
    )
    x = source.double()
    x = (x - x.mean(1, keepdim=True)) * torch.rsqrt(
        x.var(1, keepdim=True, unbiased=False) + layer.eps
    )
    scaled = x * layer.weight.double()
    matrix = affine.weight.double()
    shift = matrix @ layer.bias.double() + affine.bias.double()
    parts = torch.stack(
        [u @ m.T for u, m in zip(scaled.chunk(4, 1), matrix.chunk(4, 1), strict=True)],
        1,
    )
    z = projected.double()
    cdf = torch.special.ndtr(z)
    need(
        torch.allclose(parts.sum(1) + shift, z, atol=5e-5, rtol=2e-5)
        and torch.allclose(z * cdf, hidden.double(), atol=1e-6, rtol=2e-6),
        "LEVEL_GATES",
    )
    t = AT * 3

    def direction(v):
        return v[t + 1].double() - v[t + 2].double()

    contrast = direction(head.close_weight)
    prior = head.close_base[AT, 1].double() - head.close_base[AT, 2].double()
    bias = direction(head.close_bias)
    weight = cdf * contrast
    signals = torch.cat(
        ((parts * weight[:, None, :]).sum(2), (weight * shift).sum(1, keepdim=True)), 1
    )
    exact = hidden.double() @ contrast + prior + bias
    errors = torch.stack(
        [(gap - exact).abs().max(), (gap - prior - bias - signals.sum(1)).abs().max()]
    )
    need(float(errors.max()) < 1e-5, "LEVEL_GAP_RECONSTRUCTION")
    return signals.cpu().numpy(), errors.cpu().numpy(), float(prior), float(bias)


def unroll(model, provider, pack, clock):
    rows = pack["source_rows"]
    need(
        np.array_equal(provider.issue_ns[rows], pack["issue_ns"])
        and not model.training
        and not torch.is_grad_enabled(),
        "LEVEL_FROZEN",
    )
    net = model.backbone
    captured = {}

    def observe(layer, args, out):
        if args[0].ndim == 3:
            need(
                args[0].shape[1] == 5 and layer not in captured, "LEVEL_SINGLE_TF_PASS"
            )
            captured[layer] = (args[0][:, 0], out[:, 0])

    handles = [
        layer.register_forward_hook(observe)
        for layer in (net.entry_q_joint_norm, net.entry_q_joint_in)
    ]
    chunks = []
    try:
        for sl in a.batches(len(rows)):
            features = {
                k: torch.from_numpy(v).to("cuda:0")
                for k, v in provider.gather(rows[sl], max_rows=a.B).items()
            }
            captured.clear()
            out, all_hidden = model(**features)
            need(len(captured) == 2, "LEVEL_CAPTURE")
            hidden = all_hidden[:, 0]
            gap = out.close[:, AT, 1].double() - out.close[:, AT, 2].double()
            parts, error, prior, bias = contributions(
                net,
                model.readout,
                captured[net.entry_q_joint_norm][0],
                captured[net.entry_q_joint_in][1],
                hidden,
                gap,
            )
            curve = base.issue_values({"sequence": out}, clock[sl])
            need(
                np.array_equal(curve["sequence_gap"][:, AT], gap.cpu().numpy()),
                "LEVEL_GAP_AXIS",
            )
            chunks.append(
                dict(
                    raw=gap.cpu().numpy(),
                    probs=curve["sequence_close"][:, AT],
                    first=curve["sequence_first"],
                    constant=curve["sequence_constant"],
                    turn=curve["sequence_turn"],
                    hidden=hidden.cpu().numpy(),
                    parts=parts,
                    error=error[None],
                    prior=np.array([prior]),
                    bias=np.array([bias]),
                )
            )
    finally:
        for hook in handles:
            hook.remove()
    arrays = {
        k: np.ascontiguousarray(np.concatenate([c[k] for c in chunks]))
        for k in chunks[0]
    }
    need(np.ptp(arrays["prior"]) == np.ptp(arrays["bias"]) == 0, "LEVEL_CONSTANTS")
    return arrays, len(chunks)


def ordered_report(prob, state):
    k = np.isin(state, [0, 1, 2, 3, 5, 6])
    y = np.isin(state[k], [5, 6])
    q = prob[k].sum(1)
    return dict(
        n=int(k.sum()),
        brier=float(np.square(q - y).mean()),
        auc=w.side_metrics.exact_auc(q, y),
    )


def stats(data, sl, old=None):
    def take(k):
        return data[k][sl]

    side = take("side")
    state = take("state")
    keep = side > 0
    pos = side[keep] == 1
    issued = take("issued")
    first = np.isin(state, [1, 2, 5, 6, 7, 8])
    pair = take("first")[first]
    fg = w.side_metrics.side_log_odds(pair[:, 1], pair[:, 2], take("constant")[first])
    first_report = base.binary(fg, np.isin(state[first], [1, 5, 7]))
    ordered = ordered_report(take("turn"), state)
    out = dict(
        rows=len(side),
        issued=int(issued.sum()),
        counts=np.bincount(side + 1, minlength=4).tolist(),
        states=np.bincount(state, minlength=9).tolist(),
        turn=ordered,
        first=first_report,
    )
    for k in ("raw", "fixed"):
        x = take(k)
        score = base.binary(x[keep], pos)
        score["issued_up"] = int((x[issued] > 0).sum())
        score["issued_mean"] = float(x[issued].mean())
        score["mean_gap"] = float(x[keep].mean())
        score["sd_gap"] = float(x[keep].std())
        score["within_1pp"] = int((np.abs(x[keep]) < np.log(51 / 49)).sum())
        out[k] = score
    raw, fixed = take("raw"), take("fixed")
    out.update(
        parts=take("parts")[keep].mean(0).tolist(),
        issued_parts=take("parts")[issued].mean(0).tolist(),
        past_mean=float(take("drift")[keep].mean()),
        flipped=int(((raw[keep] > 0) != (fixed[keep] > 0)).sum()),
        changes_by_side=[
            int((keep & (raw > 0) & (fixed <= 0)).sum()),
            int((keep & (raw <= 0) & (fixed > 0)).sum()),
        ],
    )
    if old is not None:
        need(
            out["counts"] == old["close"]["counts"]
            and out["states"] == old["states"]
            and all(
                value == out["raw"][k]
                for k, value in old["close"]["sequence"].items()
                if k in out["raw"]
            )
            and all(old["first"]["sequence"][k] == v for k, v in first_report.items())
            and old["turns"]["n"] == ordered["n"]
            and all(
                old["turns"]["sequence"][k] == ordered[k] for k in ("brier", "auc")
            ),
            "LEVEL_PAIRED_ROWS",
        )
    return out


def panels(data, year, old):
    issue = data["issue"]
    full = stats(data, slice(None), old)
    months = w._issue_months(issue, year)
    report = {
        k: stats(data, v, old.get("months", {}).get(k)) for k, v in months.items()
    }
    full["months"] = report
    if "quarter" in old:
        full["quarter"] = stats(
            data, slice(list(months.values())[-3].start, None), old["quarter"]
        )
    both = np.isin(data["state"], [5, 6])
    full["both"] = stats(data, both, None)
    need(
        full["both"]["raw"]["correct"] == old["after"]["both"]["sequence"]["correct"],
        "LEVEL_AFTER_BOTH",
    )
    return full


def decision(z, months, old):
    def mae(k):
        return float(np.mean([abs(m[k]["up_bias"]) for m in months]))

    x, y = z["raw"], z["fixed"]
    tests = dict(
        bias=mae("fixed") < mae("raw"),
        brier=y["brier"] < x["brier"],
        log_loss=y["log_loss"] < x["log_loss"],
        auc=y["auc"] > x["auc"],
        balanced=y["balanced"] > x["balanced"],
        recall=min(y["recall_up"], y["recall_down"]) > 0,
    )
    return dict(
        checks=tests,
        passed=all(tests.values()),
        mae_raw=mae("raw"),
        mae_fixed=mae("fixed"),
        beats_prior=y["brier"] < old["close"]["prior"]["brier"]
        and y["log_loss"] < old["close"]["prior"]["log_loss"],
    )


def check_result(out, p):
    need(
        out["checkpoint_sha256"] == base.FINAL
        and out["native_forwards"] == p["maximum_native_forwards"] == 1522
        and set(out["outputs"]) == set(FILES)
        and out["optimizer_updates"] == out["gradient_calls"] == 0
        and out["model_weights_unchanged"]
        and out["dev_scored"]
        and out["matched_first_and_turn"]
        and out["test_data_used"]
        is out["training_authorized"]
        is out["selection"]
        is out["dev_fit"]
        is out["economic_edge_proven"]
        is False
        and out["max_reconstruction_error"] < 1e-5
        and 0 < out["cuda_peak_reserved_bytes"] <= w.f.cuda.core.LARGER_VRAM_MAX,
        "LEVEL_BOUNDARY",
    )
    old = read(p["parent_result"])["years"]
    for key, z in out["years"].items():
        need(
            z["rows"]
            == old[key]["rows"]
            == sum(m["rows"] for m in z["months"].values())
            and z["raw"]["n"] == z["fixed"]["n"] == sum(z["counts"][2:])
            and z["turn"]["brier"] == old[key]["turns"]["sequence"]["brier"]
            and z["first"]["auc"] == old[key]["first"]["sequence"]["auc"],
            "LEVEL_RESULT",
        )
    need(
        set(out["years"]) == set(map(str, base.YEARS))
        and set(out["decision"]) == {"2025", "2026", "Q2"},
        "LEVEL_YEARS",
    )
    return True


def collect_year(models, provider, p, guard, year, tape):
    pack, y, clock, states = base.truth(p, guard, year, tape)
    data, calls = unroll(models["sequence"], provider, pack, clock)
    side = y[-1][:, AT].numpy()
    issue = pack["issue_ns"]
    issued = (clock[:, 0] & clock[:, AT]).numpy()
    need(not ((side >= 0) & ~issued).any(), "LEVEL_SCHEDULE")
    # Independent raw close comparison at exactly +5 and +60. No high/low sign inference.
    targets = issue[:, None] + np.array([1, AT + 1]) * task.TICK
    index = np.searchsorted(tape.issue_ns, targets).clip(max=len(tape.issue_ns) - 1)
    prices = tape.ohlc[index, 3]
    actual = np.where(
        (tape.issue_ns[index] == targets).all(1),
        np.sign(prices[:, 1] - prices[:, 0]),
        -2,
    )
    need(
        np.array_equal(actual, np.array([-2, 0, 1, -1])[side + 1]), "LEVEL_DIRECT_CLOSE"
    )
    data.update(
        issue=issue,
        rows=pack["source_rows"],
        side=side,
        state=states,
        issued=issued,
        last=pack["current_sign"] - 1,
    )
    return data, calls


@torch.no_grad()
def measure(p, guard):
    original = read(p["train_result"])
    ref_values = base.checked_reference(p)
    loaded, provider, *remaining = w.build(p, guard)
    del remaining
    models, opts = post.twins(loaded, ref_values)
    item = original["outputs"][w.CHECKPOINT]
    need(item["arrays"] == p["inputs"][w.CHECKPOINT], "LEVEL_CHECKPOINT")
    arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    w.restore(models, opts, arrays, ep.STEPS, p["trajectory"], base.FINAL)
    del arrays
    for m in models.values():
        m.eval()
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = a.base.raw_owner.load_tape({"inputs": p["raw"]})
    guard["active_inputs"] = []
    evidence = read(p["parent_result"])["years"]
    outputs, years = {}, {}
    total = 0
    tail = None
    worst = 0.0
    constants = None
    for year, name in zip(base.YEARS, FILES, strict=True):
        data, calls = collect_year(models, provider, p, guard, year, tape)
        total += calls
        worst = max(worst, float(data.pop("error").max()))
        prior, bias = [float(data.pop(k)[0]) for k in ("prior", "bias")]
        if constants is None:
            constants = (prior, bias)
        need(constants == (prior, bias), "LEVEL_SHARED_INTERCEPT")
        fields = ("issue", "issued", "raw", "probs")
        history = {
            k: data[k] if tail is None else np.concatenate([tail[k], data[k]])
            for k in fields
        }
        fixed, prob, drift, count = level.forecast(
            history["issue"], history["issued"], history["raw"], prior, history["probs"]
        )
        n = len(data["issue"])
        data.update(fixed=fixed[-n:], drift=drift[-n:], count=count[-n:])
        prob = prob[-n:]
        need(
            np.array_equal(prob[:, 0], data["probs"][:, 0])
            and np.allclose(
                np.log(prob[:, 1]) - np.log(prob[:, 2]),
                data["fixed"],
                atol=1e-12,
                rtol=0,
            ),
            "LEVEL_PROBABILITY",
        )
        start = np.searchsorted(history["issue"], history["issue"][-1] - level.WEEK)
        tail = {k: v[start:].copy() for k, v in history.items()}
        for i in (0, 1, n // 2, n - 1):
            now = data["issue"][i]
            keep = (
                history["issued"]
                & (history["issue"] < now)
                & (history["issue"] >= now - level.WEEK)
            )
            manual = float((history["raw"][keep] - prior).mean()) if keep.any() else 0.0
            need(
                keep.sum() == data["count"][i]
                and abs(manual - data["drift"][i]) < 1e-11,
                "LEVEL_PREFIX",
            )
        years[str(year)] = panels(data, year, evidence[str(year)])
        outputs[name] = a.save(p, name, data)
        back = a.load_named(outputs[name]["arrays"], guard, tuple(data))
        need(w.digest(back) == w.digest(data), "LEVEL_ARCHIVE")
        print("LEVEL_FROZEN", year, n, total, flush=True)
        del data, back
    need(
        w.digest(w.snapshot(models, opts, ep.STEPS, p["trajectory"])) == base.FINAL,
        "LEVEL_IMMUTABLE",
    )
    gates = {
        k: decision(years[k], list(years[k]["months"].values()), evidence[k])
        for k in ("2025", "2026")
    }
    gates["Q2"] = decision(
        years["2026"]["quarter"],
        list(years["2026"]["months"].values())[-3:],
        evidence["2026"]["quarter"],
    )
    out = dict(
        years=years,
        outputs=outputs,
        native_forwards=total,
        gradient_calls=0,
        optimizer_updates=0,
        model_weights_unchanged=True,
        checkpoint_sha256=base.FINAL,
        matched_first_and_turn=True,
        prior=prior,
        bias=bias,
        max_reconstruction_error=worst,
        decision=gates,
        training_authorized=False,
        dev_scored=True,
        dev_fit=False,
        selection=False,
        test_data_used=False,
        economic_edge_proven=False,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    check_result(out, p)
    return out
