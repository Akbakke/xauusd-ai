"""Frozen directional contributions and input paths of the equal-start touch heads."""

import sys
from contextlib import ExitStack

import numpy as np
import torch

from gx1.audit import native_m5_post_hit_h1_t75_equal_score_v1 as parent
from gx1.audit import native_m5_post_hit_h1_t75_replay_v1 as replay
from gx1.contracts.entry_exit_feature_base_v1 import ENTRY_MTF_CONTEXT_TIMEFRAMES
from gx1.features.entry_specialist_feature_groups_v1 import MODEL_NATIVE_TRAINING_SPECIALISTS

base, score, a = replay.base, replay.score, replay.a
h, diag, ref, read, need = parent.h, parent.diag, parent.ref, parent.read, parent.need
boot, cuda = parent.boot, parent.cuda
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_EQUAL_PROBE_20261224_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="a5e3c2465d84ad723222bd616d803a075a4779bbb144afee6de87c906d05c81d",
)
COMPONENTS = replay.parent.COMPONENTS
FAMILIES = {
    clock + "." + family
    for clock in ("local", *ENTRY_MTF_CONTEXT_TIMEFRAMES)
    for family in MODEL_NATIVE_TRAINING_SPECIALISTS
}


def protocol():
    return dict(
        scope="Six frozen CUDA endpoints, two inference calls and one derivative forward per model, 18 gradients. No outcomes or updates.",
        fields=base.protocol()["fields"],
        max_logit_error=base.protocol()["max_logit_error"],
        gate={
            "question": "Does the 2022 all-DOWN ranking persist in the feature-dependent part of the trained logit gap after removing the explicit learned intercept, or is it caused by the intercept? Are any timeframes or specialist families disconnected?",
            "control": "Use the two frozen H1_T75_EQUAL_SCORE 001 arms for 2022, 2023 and 2024. Do not load outcomes. For every issued UP and DOWN logit and their difference record fixed prior, learned bias and remaining state projection. Count positive, zero and negative values before and after removing those explicit constants. Measure common and directional variation without changing the calls. On first, middle and last M5 of each axis compare issued values at fixed size 256 with padded and earlier-neighbour inputs. Independently reconstruct each logit from weights and hidden state. Use the qualified 32-row training microbatch with padding excluded for derivatives of the three probes. Check each logit and their gap through all active channels, observed codes, eight local encoders and each of eight families on M5, M15, H1, H4 and D1. Enable derivatives in the detached control for sensitivity only.",
            "stop": "Equal base logits must cancel. Require exact 256-row replay, unchanged signs including ties, absolute error at most 1e-5 for the gradient forward and decomposition, finite nonzero contact for every required path and no padding contribution. Flag any failure or missing support as unresolved. A negative state maximum means the explicit bias alone cannot explain a negative gap. Scores after removing constants are diagnostics only. No threshold tuning, updates, selection, scaling, DEV, TEST, trading or utility inference.",
        },
    )


def plan():
    p = base.plan(job=sys.modules[__name__])
    q, live, original = read(p["qualification"]), read(ref(RUNTIME)), read(p["parent_plan"])
    host = read(q["host_observation"])
    boot.require_idle_queue(host["observation"], q["queued_maintenance"])
    cuda.core.future_cuda_require_runtime(live)
    need(
        q["evaluation"] == protocol()["gate"]
        and live["source_commit"] == p["source_commit"]
        and host["blocker_count"] == 0 and not host["training_authority"]
        and all(host["boot"][k] == live[k] for k in ("physical_windows_boot_id", "wsl_boot_id"))
        and original["execution"]["guard_limits"] == cuda.GUARD_LIMITS
        and original["cublas_workspace_config"] == ":4096:8"
        and all(original["metadata"]["runtime"][k] == live[k] for k in ("gpu", "library_versions"))
        and original["protocol"]["equal_start"]
        and sum(f["axis"]["rows"] for f in p["folds"].values()) == 212508
        and score.w.MICRO == 32 and a.B == 256,
        "EQUAL_PROBE_SCOPE",
    )
    return dict(
        p,
        evidence=[*p["evidence"], ref(RUNTIME)],
        execution=original["execution"],
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        cublas_workspace_config=":4096:8",
        maximum_native_forwards=18,
        maximum_gradient_calls=18,
    )


def decompose(head, saved):
    """The residual is the whole state projection, which may itself have a nonzero mean."""
    prior, bias = (t.detach().cpu().double().numpy() for t in (head.base_log_odds, head.bias))
    need(
        saved.ndim == 2 and saved.shape[1] == 2 and saved.dtype == np.float64 and len(saved)
        and prior.shape == bias.shape == (2,) and prior[0] == prior[1]
        and np.isfinite(saved).all() and np.isfinite(prior).all() and np.isfinite(bias).all(),
        "EQUAL_PROBE_LOGITS",
    )

    def split(x, start, learned):
        fixed = float(start + learned)
        r = x - fixed
        need(np.isfinite(r).all(), "EQUAL_PROBE_PROJECTION")
        return dict(
            rows=len(x), prior=float(start), bias=float(learned), fixed=fixed,
            minimum=float(x.min()), maximum=float(x.max()), mean=float(x.mean()),
            positive=int((x > 0).sum()), ties=int((x == 0).sum()),
            residual_mean=float(r.mean()), residual_sd=float(r.std()),
            residual_min=float(r.min()), residual_max=float(r.max()),
            residual_positive=int((r > 0).sum()), residual_negative=int((r < 0).sum()),
        )

    return dict(
        up=split(saved[:, 0], prior[0], bias[0]),
        down=split(saved[:, 1], prior[1], bias[1]),
        difference=split(saved[:, 0] - saved[:, 1], 0.0, bias[0] - bias[1]),
    )


def traced_forward(model, features):
    """Keep separate tensors per MTF call even though the five clocks share weights."""
    net = model.backbone
    outputs = {}
    with ExitStack() as hooks:
        for branch, clocks in (
            (net.specialist_encoder, ("local",)),
            (net.mtf_family_encoder, ENTRY_MTF_CONTEXT_TIMEFRAMES),
        ):
            for name, encoder in branch.items():
                def capture(module, inputs, output, name=name, order=iter(clocks)):
                    key = next(order) + "." + name
                    need(key not in outputs and output.requires_grad, "EQUAL_PROBE_ENCODER")
                    outputs[key] = output

                hooks.enter_context(encoder.register_forward_hook(capture))
        padded = {
            k: torch.cat([v, v[:1].detach().expand(score.w.MICRO - len(v), *v.shape[1:])])
            for k, v in features.items()
        }
        _, hidden = model(**padded)
    need(
        set(outputs) == FAMILIES and len(outputs) == 48
        and all(x.ndim == 3 and len(x) == score.w.MICRO for x in outputs.values()),
        "EQUAL_PROBE_FAMILIES",
    )
    return hidden[:, 0], outputs


def isolate(model, provider, rows, history, expected, shared):
    ids = np.array([0, len(rows) // 2, len(rows) - 1])
    picked = rows[ids]
    head = model.readout.fresh
    components = decompose(head, expected)
    fixed = score.fixed_touches(model, provider, picked, shared=shared)
    batch = np.concatenate((history[:-3], picked))
    mixed = score.fixed_touches(model, provider, batch, shared=shared)[-3:]
    device = next(model.parameters()).device
    x = {
        k: torch.from_numpy(v).to(device).requires_grad_(v.dtype == np.float32)
        for k, v in provider.gather(picked, max_rows=a.B).items()
    }
    hidden, encoders = traced_forward(model, x)
    # Only derivatives of the three real rows, including through the frozen control.
    logits = head(hidden, shared=True)[:3]
    values = logits.detach().cpu().double().numpy()
    matrix = head.weight.detach().cpu().double().numpy()
    offset = np.array([components[k]["fixed"] for k in ("up", "down")])
    reconstructed = hidden[:3].detach().cpu().double().numpy() @ matrix.T + offset
    up, down = logits.unbind(1)
    paths = {
        name: base.restored.logit_contact(
            model, provider, x, v, retain_graph=name != "difference", encoders=encoders
        )
        for name, v in zip(COMPONENTS, (up, down, up - down), strict=True)
    }
    return dict(
        components=components,
        common_sd=float(expected.mean(1).std()),
        fixed=replay.compare(fixed, expected[ids]),
        mixed=replay.compare(mixed, fixed),
        gradient=replay.compare(values, expected[ids]),
        reconstruction=replay.compare(reconstructed, values),
        paths=paths,
    ), 3


def decision(pages):
    stops = []
    for y, arms in pages.items():
        for arm, item in arms.items():
            prefix = y + "_" + arm + "_"
            for key in ("fixed", "mixed", "gradient", "reconstruction"):
                v = item[key]
                limit = 0 if key in ("fixed", "mixed") else protocol()["max_logit_error"]
                if v["changed"] or not 0 <= v["logit_error"] <= limit:
                    stops.append(prefix + key)
            for component, obs in item["paths"].items():
                names = prefix + component + "_"
                for kind in ("numeric", "embedded"):
                    for k, row in obs[kind].items():
                        if row["missing"] or row["contact"] != row["expected"]:
                            stops.append(names + k)
                for k, v in obs["families"].items():
                    if not np.isfinite(v) or v <= 0:
                        stops.append(names + k)
    return dict(status="UNRESOLVED" if stops else "CONTACT_ONLY", stops=sorted(stops))


def check_result(out, p):
    need(
        p["protocol"] == protocol() and p["output_names"] == []
        and out["native_forwards"] == p["maximum_native_forwards"] == 18
        and out["gradient_calls"] == p["maximum_gradient_calls"] == 18
        and out["model_weights_unchanged"] and out["rng_unchanged"]
        and out["decision"] == decision(out["pages"])
        and set(out["pages"]) == set(score.metrics.YEARS)
        and 0 < out["cuda_peak_reserved_bytes"] <= cuda.core.LARGER_VRAM_MAX
        and not any(out[k] for k in (
            "optimizer_updates", "training_authorized", "test_data_used", "dev_scored",
            "selection", "scaling_authorized", "independent_confirmation", "economic_edge_proven",
        )),
        "EQUAL_PROBE_RESULT",
    )
    for y, arms in out["pages"].items():
        need(set(arms) == set(score.metrics.ARMS), "EQUAL_PROBE_ARMS")
        for item in arms.values():
            c = item["components"]
            need(
                set(c) == set(item["paths"]) == set(COMPONENTS)
                and c["difference"]["prior"] == 0
                and all(t["rows"] == p["folds"][y]["axis"]["rows"] for t in c.values())
                and all(item[k]["rows"] == 3 for k in ("fixed", "mixed", "gradient", "reconstruction"))
                and all(
                    set(v["families"]) == FAMILIES
                    and len(v["numeric"]) == 8 and len(v["embedded"]) == 7
                    and sum(t["expected"] for t in v["numeric"].values()) == 1795
                    for v in item["paths"].values()
                ),
                "EQUAL_PROBE_PATHS",
            )
    return True


def measure(p, guard):
    return replay.measure(p, guard, job=sys.modules[__name__])
