"""Chronological TRAIN INITIAL. Two fresh heads share each frozen sequence pass."""

import math
import sys

import numpy as np
import torch

from gx1.audit import native_m5_post_hit_fresh_prefix_v1 as prev
from gx1.audit import native_m5_post_hit_spread_initial_v1 as old
from gx1.models.native_m5_fresh_first_v1 import (
    FreshFirst,
    FreshTouch,
    first_nll,
    touch_brier,
)

init, prefix, ten, cuda = old.init, old.prefix, old.ten, old.cuda
h, need, read, ref, diag, boot = old.h, old.need, old.read, old.ref, old.diag, prev.boot
a, w, digest, TF, CONTROLS = old.a, old.w, old.digest, old.TF, old.CONTROLS
NAME = "M5_FIRST_PASSAGE_POST_HIT_FRESH_INITIAL_20261223_001"
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="5d52074770d023a397e15a55f10aaa83e3c1f09bd8151152c0f6c72b48c5c957",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    ten.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
TOL = 1e-6


def protocol():
    return dict(
        scope="Mature chronological 2021 through each TRAIN cut. One sequence pass per fold, 1661 batches plus three CPU contact probes.",
        starts=list(CONTROLS),
        target=prev.protocol()["side"],
        checks="Exact prior INITIAL hidden hashes, losses, supports and gradients. Verify all five clocks, eight families, frozen weights and RNG.",
        arms="Identical independent zero residuals over each prefix's own empirical log odds on fused M5. Only shared receives a hidden gradient, zero initially.",
        loss="Conditional BCE per nominal 256, masked rows zero. Check both end batches against analytical weight and bias derivatives.",
        max_gradient_error=TOL,
        limit="No updates, selection, DEV or TEST. Shared encoder learning requires separate WARM and COLD.",
    )


def plan():
    return bound_plan(sys.modules[__name__], prev, "fresh_prefix")


def bound_plan(job, prev, tag):
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, live, policy = (
        read(ref(job.QUALIFICATION)),
        read(ref(job.RUNTIME)),
        read(ref(h.POLICY)),
    )
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    program, ev = goal["direction_program"], goal["evidence"]
    host = read(q["host_observation"])
    cuda.core.future_cuda_require_runtime(live)
    boot.require_idle_queue(host["observation"], q["queued_maintenance"])
    need(
        q["name"] == job.NAME
        and q["source_commit"] == live["source_commit"] == head
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["protocol"] == job.protocol()
        and (
            tag not in ("h1_touch", "h1_t75", "h1_t75_equal", "h1_t75_first")
            or q["protocol"]["gate"] == program["decade"][tag + "_initial_gate"]
        )
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and host["blocker_count"] == 0
        and not host["training_authority"]
        and all(
            host["boot"][k] == live[k]
            for k in ("physical_windows_boot_id", "wsl_boot_id")
        )
        and q["first_comparison"] == program["first_comparison"]
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"]
        and program["decade"]["one_epoch_gate"] == ten.evaluation(),
        "FRESH_SCOPE",
    )
    closed = prefix.s.check.closed
    equal = tag == "h1_t75_equal"
    target_tag = "h1_t75" if equal else tag
    parent = closed(policy, prev.NAME, job.TARGET if equal else job.PARENT)
    source = closed(policy, old.NAME, ev["post_hit_spread_initial"]["terminal"])
    for lane, module, key in (
        (parent, prev, target_tag),
        (source, old, "spread_initial"),
    ):
        need(
            all(
                lane[k] == ev["post_hit_" + key][k]
                for k in ("terminal", "plan", "result", "final_archive")
            ),
            "FRESH_BINDING",
        )
        diag.context.archive_verified(
            lane["final_archive"], lane["plan"], "FINAL", name=module.NAME
        )
    pl, result = read(parent["plan"]), read(parent["result"])
    base, prior = read(source["plan"], old.PLAN), read(source["result"])
    need(
        work["latest_terminal"] == job.PARENT
        and parent["result"] == program["decade"][target_tag + "_evidence"]
        and pl["protocol"] == prev.protocol()
        and result["plan"] == parent["plan"]
        and result["decision"] == prev.verdict(result["pages"])
        and result["source_unchanged"]
        and not result["model_forwards"]
        and not result["optimizer_updates"]
        and not result["test_data_used"]
        and set(result["outputs"]) == {prev.FILE}
        and prior["plan"] == source["plan"]
        and prior["source_unchanged"]
        and base["protocol"] == old.protocol()
        and old.check_result(prior, base)
        and base["execution"]["guard_limits"] == cuda.GUARD_LIMITS
        and base["cublas_workspace_config"] == ":4096:8"
        and all(
            base["metadata"]["runtime"][k] == live[k]
            for k in ("gpu", "library_versions")
        )
        and all(base[k] == pl[k] for k in ("axes", "years", "label_result"))
        and set(base["inputs"]) == {"archive", *CONTROLS, *map(str, prev.YEARS)}
        and all(
            pl["folds"][str(control.CUT)]
            == dict(
                schedule=base["schedules"][key],
                axis=base["chronology"][str(control.CUT)]["recent"],
            )
            for key, (control, _) in CONTROLS.items()
        ),
        "FRESH_BASIS",
    )
    fresh = result["outputs"][prev.FILE]["arrays"]
    h.typed(fresh, prev.ROOT / prev.FILE)
    return dict(
        base,
        name=job.NAME,
        output_root=str(job.ROOT),
        source_commit=head,
        qualification=ref(job.QUALIFICATION),
        protocol=job.protocol(),
        runtime=ref(job.RUNTIME),
        metadata=dict(runtime=live),
        parent_terminal=job.PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=[
            ref(job.RUNTIME),
            q["host_observation"],
            source["terminal"],
            source["plan"],
            source["result"],
            source["final_archive"],
            *base["evidence"],
        ],
        inputs=dict(base["inputs"], fresh=fresh),
        pages=result["pages"],
        maximum_native_forwards=1664,
        **({"allow_masked": True} if tag in ("h1_prefix", "h1_touch", "h1_t75", "h1_t75_equal", "h1_t75_first") else {}),
        **({"touch": True} if tag in ("h1_touch", "h1_t75", "h1_t75_equal") else {}),
    )


def heads(width, counts):
    cls = FreshTouch if counts.shape == (2, 2) else FreshFirst
    return tuple(cls(width, counts).eval() for _ in range(2))


def start_counts(page, *, equal=False):
    """Only the initial odds use pooled counts. Both sides share the same denominator."""
    if not equal:
        return page["counts"] if "counts" in page else [page["down"], page["up"]]
    c = np.asarray(page.get("counts"))
    need(
        c.shape == (2, 2)
        and np.issubdtype(c.dtype, np.integer)
        and (c > 0).all()
        and c[0].sum() == c[1].sum(),
        "FRESH_EQUAL_SUPPORT",
    )
    return np.repeat(c.sum(0, keepdims=True), 2, axis=0).tolist()


def _equal_start(p):
    equal = p.get("equal_start", False)
    need(
        type(equal) is bool
        and equal is p.get("protocol", {}).get("equal_start", False)
        and (not equal or p.get("touch") is True),
        "FRESH_EQUAL_ROLE",
    )
    return equal


def _loss(logits, target):
    fn = touch_brier if target.ndim == 2 else first_nll
    return fn(logits, target, nominal_batch_rows=a.B)


def _support(side):
    if side.ndim == 2:
        from gx1.audit.native_m5_post_hit_h1_touch_v1 import support

        return support(side)
    return np.bincount(side + 1, minlength=3).tolist()


def _keys(touch):
    return ("touch_sha256", "brier_sum") if touch else ("side_sha256", "nll_sum")


@torch.inference_mode(False)
def probe(pair, hidden, side, *, masked=False):
    """Use the same endpoint features, outside inference mode, with no model replay."""
    x = hidden.detach().clone().requires_grad_(True)
    y = side.clone()
    need(
        type(masked) is bool and bool((y < 0).all()) == masked,
        "FRESH_PROBE_SUPPORT",
    )
    gradients = []
    for shared, head in zip((False, True), pair, strict=True):
        logits = head(x, shared=shared)
        loss = _loss(logits, y)
        g, weight, bias, grad_x = torch.autograd.grad(
            loss, (logits, head.weight, head.bias, x), allow_unused=True
        )
        need(
            (grad_x is not None and not grad_x.count_nonzero())
            if shared
            else grad_x is None,
            "FRESH_HIDDEN_GRADIENT",
        )
        need(
            torch.equal(logits, head.base_log_odds.expand_as(logits))
            and not g[y < 0].count_nonzero(),
            "FRESH_PROBE",
        )
        if masked:
            need(
                loss == 0 and not weight.count_nonzero() and not bias.count_nonzero(),
                "FRESH_MASKED",
            )
        gradients.append((g, weight, bias))
    need(
        all(torch.equal(u, v) for u, v in zip(*gradients, strict=True)),
        "FRESH_PAIR_GRADIENT",
    )
    p = pair[0].base_log_odds.double().sigmoid()
    d = ((p - y) / a.B).masked_fill(y < 0, 0)
    if y.ndim == 2:
        d = d * p * (1 - p)
        if not masked:
            need(gradients[0][0].ne(0).any(0).all(), "TOUCH_GRADIENT")
    matrix = d.reshape(len(y), -1)
    want = (d, matrix.T @ x.detach().double(), matrix.sum(0))
    error = max(
        float((u.double() - v).abs().max())
        for u, v in zip(gradients[0], want, strict=True)
    )
    _, weight, bias = gradients[0]
    need(
        error <= TOL and torch.isfinite(weight).all() and torch.isfinite(bias).all(),
        "FRESH_GRADIENT",
    )
    return dict(
        weight_norm=float(weight.norm()), bias_norm=float(bias.norm()), max_error=error
    )


def _probe_batches(informative, allow_masked):
    active = np.flatnonzero(informative)
    need(
        len(active) and (allow_masked or (informative[0] and informative[-1])),
        "FRESH_PROBE_SUPPORT",
    )
    return sorted({0, len(informative) - 1, int(active[0]), int(active[-1])})


def evaluate(model, provider, data, pair, side, *, allow_masked=False):
    rows, y, clock = data
    issue = provider.issue_ns[rows]
    need(
        not model.training
        and len(pair) == 2
        and pair[0] is not pair[1]
        and all(
            not m.training
            and not m.weight.count_nonzero()
            and not m.bias.count_nonzero()
            for m in pair
        )
        and side.dtype == np.int8
        and side.shape in (rows.shape, (len(rows), 2))
        and np.isin(side, [-1, 0, 1]).all()
        and np.all(np.diff(rows) == 1)
        and np.all(np.diff(issue) > 0),
        "FRESH_AXIS",
    )
    touch = side.ndim == 2
    digest_key, loss_key = _keys(touch)
    valid = side[:, 0] >= 0 if touch else side >= 0
    informative = np.logical_or.reduceat(valid, np.arange(0, len(side), a.B))
    probes = _probe_batches(informative, allow_masked)
    tails = prefix.s.check.check_tails(provider, rows, issue)
    labels = torch.from_numpy(side).to(
        device=model.readout.weight.device, dtype=torch.long
    )
    cursor, support, losses, gradients = 0, [], [], []

    def capture(module, args, output):
        nonlocal cursor
        hidden = output[1][:, 0]
        stop = cursor + len(hidden)
        target = labels[cursor:stop]
        need(len(hidden) == min(a.B, len(rows) - cursor), "FRESH_GROUP")
        left = pair[0](hidden, shared=False)
        right = pair[1](hidden, shared=True)
        need(
            torch.equal(left, right)
            and torch.equal(left, pair[0].base_log_odds.expand_as(left)),
            "FRESH_PRIOR",
        )
        losses.append(float(_loss(left, target)))
        support.append(_support(side[cursor:stop]))
        index = cursor // a.B
        if not informative[index]:
            need(losses[-1] == 0, "FRESH_MASKED")
        if index in probes:
            gradients.append(probe(pair, hidden, target, masked=not informative[index]))
        cursor = stop

    with model.register_forward_hook(capture):
        row = init.evaluate(model, provider, rows, y, clock)
    need(cursor == len(rows) and row["batches"] == len(losses), "FRESH_CAPTURE")
    fresh = {
        "support": support,
        loss_key: math.fsum(losses),
        "gradients": gradients,
        digest_key: digest(side),
    }
    if allow_masked:
        fresh["probe_batches"] = probes
    return dict(
        row,
        tails=tails,
        rows_sha256=digest(rows),
        issue_sha256=digest(issue),
        fresh=fresh,
    )


def check_year(row, item, control, counts, *, allow_masked=False):
    init.check_year(row, item, control["loss_sums"])
    fresh = row["fresh"]
    support = np.asarray(fresh["support"])
    touch = np.shape(counts) == (2, 2)
    digest_key, loss_key = _keys(touch)
    n, size = item["rows"], item["batches"]
    need(
        all(row[k] == v for k, v in control.items())
        and row["rows_sha256"]
        == digest(np.arange(item["first"], item["first"] + n, dtype=np.int64))
        and set(row["tails"]) == set(TF)
        and len(row["issue_sha256"]) == len(fresh[digest_key]) == 64
        and support.shape == (size, 5 if touch else 3)
        and np.issubdtype(support.dtype, np.integer)
        and (support >= 0).all()
        and support.sum(1).tolist() == [min(a.B, n - i * a.B) for i in range(size)],
        "FRESH_CONTROL",
    )
    informative = support[:, 1:].any(1)
    probes = _probe_batches(informative, allow_masked)
    need(
        (not allow_masked or fresh.get("probe_batches") == probes)
        and len(fresh["gradients"]) == len(probes)
        and all(
            0 <= g["max_error"] <= TOL
            and 0 <= g["weight_norm"] < math.inf
            and 0 <= g["bias_norm"] < math.inf
            and (
                informative[i]
                or g["max_error"] == g["weight_norm"] == g["bias_norm"] == 0
            )
            for i, g in zip(probes, fresh["gradients"], strict=True)
        ),
        "FRESH_CONTROL",
    )
    if touch:
        from gx1.audit.native_m5_post_hit_h1_touch_v1 import expected as touch_expected

        expected = touch_expected(support.sum(0), counts)
    else:
        _, down, up = support.sum(0)
        z = float(np.float32(math.log(counts[1] / counts[0])))
        expected = (down * np.logaddexp(0, z) + up * np.logaddexp(0, -z)) / a.B
    need(math.isclose(fresh[loss_key], expected, rel_tol=1e-12), "FRESH_LOSS")
    return True


def check_result(out, p):
    starts, restored = read(p["starts"])["starts"], read(p["restore"])["starts"]
    calls = len(CONTROLS)
    equal = _equal_start(p)
    touch = p.get("touch", False)
    digest_key, loss_key = _keys(touch)
    if touch:
        from gx1.audit.native_m5_post_hit_h1_touch_v1 import expected, verdict

        verdict(p["pages"])
    need(
        set(out["arms"]) == set(CONTROLS)
        and out["initial_sha256"] == p["initial_sha256"]
        and out["full_train_forward"]
        and out["model_weights_unchanged"]
        and out["rng_unchanged"]
        and 0 < out["cuda_peak_reserved_bytes"] <= cuda.core.LARGER_VRAM_MAX
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "test_data_used",
                "dev_scored",
                "selection",
                "training_authorized",
                "scaling_authorized",
                "economic_edge_proven",
            )
        ),
        "FRESH_STATE",
    )
    for key, arm in out["arms"].items():
        control = old.control_rows(read(p["controls"][key]), key)
        page = p["pages"][str(CONTROLS[key][0].CUT)]
        counts = start_counts(page, equal=equal)
        total = page[loss_key]
        if equal:
            # Independently verify the measured FP32 logits against the true rates.
            rate = sum(page["prior"]) / 2
            z = float(np.float32(math.log(rate / (1 - rate))))
            bias = 1 / (1 + math.exp(-z)) - np.asarray(page["prior"])
            need(
                arm["start_logits"] == [z, z]
                and len(arm["start_bias"]) == 2
                and np.allclose(arm["start_bias"], bias, rtol=0, atol=1e-14),
                "FRESH_EQUAL_BIAS",
            )
            total = expected(page["support"], counts)
        need(
            set(arm["years"]) == set(control)
            and arm["contact"]["family_contact"]
            == starts[key]["probe"]["family_contact"]
            and all(
                arm["contact"][k] == restored[key][k] for k in ("numeric", "embedded")
            )
            and len(arm["fresh_sha256"]) == 64
            and arm["fresh_sha256"] != p["initial_sha256"][key]
            and arm[digest_key] == page[digest_key],
            "FRESH_ARM",
        )
        support, losses = [], []
        for item in p["schedules"][key]:
            y = str(item["year"])
            row = arm["years"][y]
            check_year(
                row, item, control[y], counts, allow_masked=p.get("allow_masked", False)
            )
            calls += row["batches"]
            support.extend(row["fresh"]["support"])
            losses.append(row["fresh"][loss_key])
        need(
            len(support) == page["batches"]
            and np.sum(support, 0).tolist()
            == (page["support"] if touch else [page["masked"], *counts])
            and math.isclose(math.fsum(losses), total, rel_tol=1e-12),
            "FRESH_TOTALS",
        )
    need(
        calls == out["native_forwards"] == p["maximum_native_forwards"] == 1664,
        "FRESH_CALLS",
    )
    return True


def start_digest(model, pair, original):
    """Match the later readout.fresh state keys without changing the original model."""
    state = a.state_arrays(model)
    need(
        w.digest(state) == original
        and all(
            not m.training and all(t.grad is None for t in m.parameters())
            for m in (model, *pair)
        ),
        "FRESH_FROZEN",
    )
    need(
        all(
            torch.equal(v, pair[1].state_dict()[k])
            for k, v in pair[0].state_dict().items()
        ),
        "FRESH_MATCH",
    )
    state.update(
        {
            a.base.state_key("readout.fresh." + k): v.detach().cpu().numpy()
            for k, v in pair[0].state_dict().items()
        }
    )
    return w.digest(state)


def measure(p, guard):
    equal = _equal_start(p)
    provider = prefix.s.check.load_provider(p, "archive", guard)
    starts, restored = read(p["starts"])["starts"], read(p["restore"])["starts"]
    touch = p.get("touch", False)
    field = "touch" if touch else "side"
    digest_key, _ = _keys(touch)
    side = a.load_named(p["inputs"]["fresh"], guard, (field,))[field]
    n = p["pages"]["2024"]["rows"]
    need(
        side.dtype == np.int8 and side.shape == ((n, 2) if touch else (n,)),
        "FRESH_SIDE",
    )
    models, pairs, arms = {}, {}, {}
    first = p["axes"]["2021"]["first_source_row"]
    for key, (job, _) in CONTROLS.items():
        page = p["pages"][str(job.CUT)]
        labels = side[: page["rows"]]
        need(
            digest(labels) == page[digest_key]
            and _support(labels)
            == (
                page["support"] if touch else [page["masked"], page["down"], page["up"]]
            )
            and p["schedules"][key][-1]["stop"] == first + len(labels),
            "FRESH_PREFIX",
        )
        a.reset()
        model, before = init.cold.restore(p, key, starts[key], guard, provider)
        need(
            w.digest(before) == p["initial_sha256"][key]
            and not torch.cuda.is_initialized()
            and not model.training
            and model.width == 128,
            "FRESH_CPU_START",
        )
        models[key] = model
        arms[key] = dict(
            years={},
            contact=old.contact(model, provider, starts[key], restored[key]),
            **{digest_key: digest(labels)},
        )
        del before
    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    for key, model in models.items():
        page = p["pages"][str(CONTROLS[key][0].CUT)]
        model.to(device)
        counts = torch.tensor(start_counts(page, equal=equal), dtype=torch.int64)
        pairs[key] = tuple(m.to(device) for m in heads(model.width, counts))
        if equal:
            logits = pairs[key][0].base_log_odds.cpu().double()
            arms[key].update(
                start_logits=logits.tolist(),
                start_bias=(logits.sigmoid().numpy() - page["prior"]).tolist(),
            )
        arms[key]["fresh_sha256"] = start_digest(
            model, pairs[key], p["initial_sha256"][key]
        )
    records = read(p["label_result"])["years"]
    calls = len(models)
    for year in p["years"]:
        y = str(year)
        annual = init.partition(p, guard, year, records[y], provider)
        for key, (job, _) in CONTROLS.items():
            if year >= job.CUT:
                continue
            item = p["schedules"][key][year - 2021]
            data = prefix.partition(annual, item, provider, job.CUT)
            labels = side[item["first"] - first : item["stop"] - first]
            row = evaluate(
                models[key],
                provider,
                data,
                pairs[key],
                labels,
                allow_masked=p.get("allow_masked", False),
            )
            arms[key]["years"][y] = row
            calls += row["batches"]
            stage = (
                p["name"].split("POST_HIT_")[1].rsplit("_", 2)[0]
                if touch
                else "H1_INITIAL"
                if p.get("allow_masked")
                else "FRESH_INITIAL"
            )
            print(stage, key, y, row["rows"], row["batches"], flush=True)
            del data
        del annual
    need(
        all(
            start_digest(m, pairs[k], p["initial_sha256"][k]) == arms[k]["fresh_sha256"]
            for k, m in models.items()
        )
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state()),
        "FRESH_BOOKEND",
    )
    out = dict(
        arms=arms,
        initial_sha256=p["initial_sha256"],
        native_forwards=calls,
        full_train_forward=True,
        model_weights_unchanged=True,
        rng_unchanged=True,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        optimizer_updates=0,
        test_data_used=False,
        dev_scored=False,
        selection=False,
        training_authorized=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out
