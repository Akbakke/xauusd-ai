"""Trace both hourly touch heads and decompose their fixed versus varying gap."""

import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_h1_probe_v1 as base
from gx1.audit import native_m5_post_hit_h1_t75_score_v1 as parent

h, ref, read, need, diag, boot = (
    base.h,
    base.ref,
    base.read,
    base.need,
    base.diag,
    base.boot,
)
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_PROBE_20261224_002"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="501b8d631de1ef9f9418854fa27b159966454af0a92c31f3092607cadfb264ae",
)
COMPONENTS = ("up", "down", "difference")


def protocol():
    return dict(
        base.protocol(),
        scope="Six frozen CPU forwards, 18 gradients. H1_PROBE took 55.7 s for six gradients. No outcomes.",
        gate={
            "question": "At the fixed 0.75 distance, does the observed one-sided ranking come from a fixed gap between the two intercepts, from the shared state contribution, or from missing input paths?",
            "control": "Use the six final endpoints and preissued H1_T75_SCORE 002 logits only. No labels. On each full issue axis split the signed UP minus DOWN logit gap into frozen prior, learned bias and residual feature contribution. Verify on first, middle and last M5 inputs of each later TRAIN year against the head weights, reproduce both logits within 1e-5 and the same strict ranking. Trace both logits and their difference separately through all active numeric columns, timeframes and observed categorical rows. Use the same forward in both arms and allow derivatives through the detached head for attribution only.",
            "stop": "Flag any absent path, call mismatch, replay error, nonfinite value or changed state. A fixed contribution dominates the sign only if it offsets every residual on the axis. Report unchanged fields separately. Input sensitivity does not establish utility. No changes to forecasts, no thresholds or fitting, selection, scaling, DEV, TEST or trading.",
        },
    )


def plan():
    return base.plan(job=sys.modules[__name__])


def split(head, saved):
    """Log-odds contributions over every issue, before any knowledge of hits."""
    need(
        saved.ndim == 2
        and saved.shape[1] == 2
        and len(saved)
        and np.isfinite(saved).all(),
        "T75_PROBE_SAVED",
    )
    prior, bias = (
        float(v[0] - v[1])
        for v in (head.base_log_odds.detach().double(), head.bias.detach().double())
    )
    fixed = prior + bias
    gap = saved[:, 0] - saved[:, 1]
    residual = gap - fixed
    need(np.isfinite(residual).all(), "T75_PROBE_RESIDUAL")
    return dict(
        rows=len(gap),
        up=int((gap > 0).sum()),
        ties=int((gap == 0).sum()),
        prior=prior,
        bias=bias,
        fixed=fixed,
        minimum=float(gap.min()),
        maximum=float(gap.max()),
        mean=float(gap.mean()),
        residual_mean=float(residual.mean()),
        residual_sd=float(residual.std()),
        residual_min=float(residual.min()),
        residual_max=float(residual.max()),
        fixed_dominates=bool(np.all(abs(fixed) > np.abs(residual))),
    )


def probe(model, raw, provider, saved, ids):
    model.eval()
    before, rng = base.a.state_arrays(model), torch.get_rng_state()
    features = {
        k: torch.from_numpy(v)
        .to(next(model.parameters()).device)
        .requires_grad_(v.dtype == np.float32)
        for k, v in raw.items()
    }
    _, hidden = model(**features)
    head = model.readout.fresh
    logits = head(hidden[:, 0], shared=True)
    values = logits.detach().cpu().double().numpy()
    expected = saved[ids]
    need(
        values.shape == expected.shape == (3, 2) and np.isfinite(values).all(),
        "T75_PROBE_LOGITS",
    )
    observed = split(head, saved)
    weights = head.weight.detach().cpu().double()
    residual = hidden[:, 0].detach().cpu().double() @ (weights[0] - weights[1])
    check = residual.numpy() + observed["fixed"]
    up, down = logits.unbind(1)
    paths = {
        name: base.restored.logit_contact(
            model, provider, features, value, retain_graph=name != "difference"
        )
        for name, value in zip(COMPONENTS, (up, down, up - down), strict=True)
    }
    base.a.bookend(model, before)
    need(torch.equal(torch.get_rng_state(), rng), "T75_PROBE_RNG")
    return dict(
        split=observed,
        paths=paths,
        same_calls=bool(
            np.array_equal(
                np.sign(values[:, 0] - values[:, 1]),
                np.sign(expected[:, 0] - expected[:, 1]),
            )
        ),
        max_error=float(np.max(np.abs(values - expected))),
        decomposition_error=float(
            np.max(np.abs(check - (values[:, 0] - values[:, 1])))
        ),
    )


def verdict(pages):
    stops = []
    for name in COMPONENTS:
        group = {
            year: {
                arm: dict(
                    item["paths"][name],
                    same_calls=item["same_calls"],
                    max_error=max(item["max_error"], item["decomposition_error"]),
                )
                for arm, item in arms.items()
            }
            for year, arms in pages.items()
        }
        stops.extend(name + "_" + k for k in base.verdict(group)["stops"])
    return dict(status="UNRESOLVED" if stops else "CONTACT_ONLY", stops=stops)


def measure(p, guard):
    return base.measure(p, guard, job=sys.modules[__name__])


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "T75_PROBE_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "T75_PROBE_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
