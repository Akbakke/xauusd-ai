"""Reconcile execution modes and test each encoder directly in frozen inference."""

import sys
from contextlib import contextmanager, ExitStack

import numpy as np
import torch

from gx1.audit import native_m5_post_hit_h1_t75_equal_probe_v1 as probe

base, parent, replay, score = probe.base, probe.parent, probe.replay, probe.score
h, diag, ref, read, need = probe.h, probe.diag, probe.ref, probe.read, probe.need
boot, cuda, a = probe.boot, probe.cuda, probe.a
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_EQUAL_PATHS_20261224_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
PARENT = dict(
    path=str(probe.ROOT / "TERMINAL.json"),
    sha256="d9baf8c7035d0ec823fb4ef1f5a198628ee8f718092444f0700c62c6805fe183",
)
WEEK = 7 * 24 * 3600 * 10**9


def protocol():
    return dict(
        scope="Six frozen CUDA forwards per endpoint including the gradient-enabled diagnostic forward. No backward, outcomes or updates.",
        fields=probe.protocol()["fields"],
        max_logit_error=probe.protocol()["max_logit_error"],
        gate={
            "question": "Does the MHA fast path explain the five failed gradient replays with the same scores and parameters? Verify whether direction also responds on the ordinary fixed 256-row inference path without relying on those derivatives.",
            "control": "Same ten bindings, six endpoints and first, middle and last issues as H1_T75_EQUAL_PROBE 001. Reproduce its 32-row gradient-enabled forward, with no backward. Compare gradient-free 32 and 256 with and without the PyTorch MHA fast path. Change only this flag for the paired kernel comparison and restore immediately. For independent confirmation in the original inference path, align three causal donor rows to the last ready close at least seven days earlier each. In 48 separate sets of three cloned slots replace exactly one encoder output using the corresponding donor. Check all eight local and eight per M5, M15, H1, H4 and D1 at once. Aggregate changes in both logits and their difference. No labels or modification of issued predictions.",
            "stop": "Require exact ordinary replay at 256, exact reproduction of the earlier gradient errors, exact agreement between gradient-enabled and unfused 32, unchanged ranking and at most 1e-5 absolute logit error for size alone in both modes. Attribute the failures to MHA only if switching the flag at 32 reproduces them. Require exact untouched and donor controls and finite changes. For every arm and encoder require at least one changed donor activation and one nonzero response in each logit and their difference. Report any missing responses as unresolved. No relaxation of previous stops, outcome access, updates, scaling, DEV, TEST or trading. These are sensitivity checks, not independent evidence of predictive value.",
        },
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, live, policy = read(ref(QUALIFICATION)), read(ref(RUNTIME)), read(ref(h.POLICY))
    host = read(q["host_observation"])
    boot.require_idle_queue(host["observation"], q["queued_maintenance"])
    cuda.core.future_cuda_require_runtime(live)
    work = policy["current_work"]
    program = work["direction_low_adverse_work"]["paired_path_goal"]["direction_program"]
    d = program["decade"]
    lane = base.check.closed(policy, probe.NAME, PARENT)
    p, r = read(lane["plan"]), read(lane["result"])
    need(
        q["name"] == NAME and work["latest_terminal"] == PARENT
        and q["source_commit"] == live["source_commit"] == head
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["protocol"] == protocol() and q["cases_passed"] > 0
        and q["sources"] and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and host["blocker_count"] == 0 and not host["training_authority"]
        and all(host["boot"][k] == live[k] for k in ("physical_windows_boot_id", "wsl_boot_id"))
        and q["first_comparison"] == program["first_comparison"]
        and d["h1_t75_equal_paths_gate"] == q["evaluation"] == protocol()["gate"]
        and not program["launch_authority"] and not d["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"]
        and lane["result"] == d["h1_t75_equal_probe_evidence"]
        and r["plan"] == lane["plan"] and r["source_unchanged"] and probe.check_result(r, p)
        and r["decision"]["status"] == "UNRESOLVED" and len(r["decision"]["stops"]) == 5
        and all(k.endswith("_gradient") for k in r["decision"]["stops"])
        and p["parent_terminal"] == probe.PARENT and len(p["inputs"]) == 10
        and p["execution"]["guard_limits"] == cuda.GUARD_LIMITS
        and p["cublas_workspace_config"] == ":4096:8"
        and all(p["metadata"]["runtime"][k] == live[k] for k in ("gpu", "library_versions")),
        "EQUAL_PATHS_SCOPE",
    )
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=probe.NAME)
    return dict(
        p, name=NAME, output_root=str(ROOT), source_commit=head, qualification=ref(QUALIFICATION),
        parent_terminal=PARENT, parent_plan=lane["plan"], parent_result=lane["result"],
        parent_final=lane["final_archive"], expected_boot=host["boot"], protocol=protocol(),
        evidence=[*p["evidence"], p["parent_terminal"], p["parent_plan"], p["parent_result"],
                  q["host_observation"], ref(RUNTIME)],
        runtime=ref(RUNTIME), metadata=dict(runtime=live),
        maximum_native_forwards=36, maximum_gradient_calls=0,
    )


@contextmanager
def slow_attention():
    mha = torch.backends.mha
    previous = mha.get_fastpath_enabled()
    need(previous, "EQUAL_PATHS_MHA")
    try:
        mha.set_fastpath_enabled(False)
        yield
    finally:
        mha.set_fastpath_enabled(previous)


def exchange(output, slot):
    need(output.ndim == 3 and len(output) == 256 and 0 <= slot < 48, "EQUAL_PATHS_SLOT")
    copy = output.clone()
    copy[3 + 3 * slot : 6 + 3 * slot] = output[147:150]
    return copy


def donors(provider, picked):
    ready = np.flatnonzero(provider.input_ready)
    t = provider.issue_ns
    limit = t[picked] - WEEK
    pos = np.searchsorted(t[ready], limit, side="right") - 1
    need((pos >= 0).all() and (t[ready[pos]] <= limit).all(), "EQUAL_PATHS_HISTORY")
    return ready[pos]


@torch.no_grad()
def intervene(model, features, shared):
    """Original and 48 one-at-a-time swaps, with untouched donors and control copies."""
    labels, changed = [], {}
    with ExitStack() as hooks:
        for branch, clocks in (
            (model.backbone.specialist_encoder, ("local",)),
            (model.backbone.mtf_family_encoder, probe.ENTRY_MTF_CONTEXT_TIMEFRAMES),
        ):
            for family, encoder in branch.items():
                def swap(module, args, out, family=family, order=iter(clocks)):
                    k = next(order) + "." + family
                    slot = len(labels)
                    labels.append(k)
                    first = 3 + slot * 3
                    changed[k] = int((out[first:first+3] != out[147:150]).flatten(1).any(1).sum())
                    return exchange(out, slot)
                hooks.enter_context(encoder.register_forward_hook(swap))
        _, hidden = model(**features)
    need(len(labels) == 48 and set(labels) == probe.FAMILIES, "EQUAL_PATHS_FAMILIES")
    logits = model.readout.fresh(hidden[:, 0], shared=shared).double().cpu().numpy()
    need(logits.shape == (256, 2) and np.isfinite(logits).all(), "EQUAL_PATHS_VALUES")
    effects = {}
    for i, k in enumerate(labels):
        d = logits[3+i*3:6+i*3] - logits[:3]
        effects[k] = dict(
            changed=changed[k], up=float(abs(d[:, 0]).max()), down=float(abs(d[:, 1]).max()),
            difference=float(abs(d[:, 0] - d[:, 1]).max()),
        )
    return logits, effects


def isolate(model, provider, rows, history, expected, shared):
    ids = np.array([0, len(rows)//2, len(rows)-1])
    pick = rows[ids]
    earlier = donors(provider, pick)
    device = next(model.parameters()).device

    def inputs(indices):
        return {
            k: torch.from_numpy(v).to(device).requires_grad_(v.dtype == np.float32)
            for k, v in provider.gather(indices, max_rows=a.B).items()
        }

    x = inputs(pick)
    head = model.readout.fresh
    h32, encoders = probe.traced_forward(model, x)
    grad = head(h32, shared=True)[:3].detach().cpu().double().numpy()
    del h32, encoders

    @torch.no_grad()
    def predict(features):
        _, hidden = model(**features)
        return head(hidden[:, 0], shared=shared).double().cpu().numpy()

    with torch.no_grad():
        micro = {k: torch.cat([v, v[:1].expand(29, *v.shape[1:])]) for k, v in x.items()}
        past = inputs(earlier)
        full = {
            k: torch.cat([*([v] * 49), past[k], v[:1].expand(106, *v.shape[1:])])
            for k, v in x.items()
        }
        small = predict(micro)[:3]
        original = predict(full)
        with slow_attention():
            slow = predict(micro)[:3]
            large = predict(full)[:3]
        need(torch.backends.mha.get_fastpath_enabled(), "EQUAL_PATHS_RESTORE")
        trial, effects = intervene(model, full, shared)
    untouched = np.r_[0:3, 147:256]
    return dict(
        issue_ns=provider.issue_ns[pick].tolist(),
        donor_ns=provider.issue_ns[earlier].tolist(),
        fixed=replay.compare(original[:3], expected[ids]),
        copies=replay.compare(original[:147], np.tile(expected[ids], (49, 1))),
        untouched=replay.compare(trial[untouched], original[untouched]),
        gradient=replay.compare(grad, expected[ids]),
        fast_size=replay.compare(small, original[:3]),
        slow_size=replay.compare(slow, large),
        no_gradient=replay.compare(slow, grad),
        mha32=replay.compare(slow, small),
        mha256=replay.compare(large, original[:3]),
        effects=effects,
    ), 6


def decision(pages):
    earlier = read(read(PARENT)["result"])["pages"]
    limit = protocol()["max_logit_error"]
    stops = []
    for y, arms in pages.items():
        for arm, item in arms.items():
            prefix = y + "_" + arm + "_"
            known = earlier[y][arm]["gradient"]
            if item["gradient"] != known:
                stops.append(prefix + "gradient_replay")
            if (item["mha32"]["logit_error"] > limit) != (known["logit_error"] > limit):
                stops.append(prefix + "mha32")
            for key in ("fixed", "copies", "untouched", "no_gradient", "fast_size", "slow_size"):
                bound = limit if key.endswith("size") else 0.0
                if item[key]["changed"] or not 0 <= item[key]["logit_error"] <= bound:
                    stops.append(prefix + key)
            for key in ("gradient", "mha32", "mha256"):
                if item[key]["changed"]:
                    stops.append(prefix + key + "_sign")
            for name, counts in item["effects"].items():
                if not all(np.isfinite(v) and v > 0 for v in counts.values()):
                    stops.append(prefix + name)
    return dict(status="UNRESOLVED" if stops else "SENSITIVITY_ONLY", stops=sorted(stops))


def check_result(out, p):
    need(
        p["protocol"] == protocol() and p["output_names"] == []
        and out["native_forwards"] == p["maximum_native_forwards"] == 36
        and out["gradient_calls"] == p["maximum_gradient_calls"] == 0
        and out["model_weights_unchanged"] and out["rng_unchanged"]
        and out["decision"] == decision(out["pages"]) and set(out["pages"]) == set(score.metrics.YEARS)
        and 0 < out["cuda_peak_reserved_bytes"] <= cuda.core.LARGER_VRAM_MAX
        and not any(out[k] for k in (
            "optimizer_updates", "training_authorized", "test_data_used", "dev_scored",
            "selection", "scaling_authorized", "independent_confirmation", "economic_edge_proven",
        )),
        "EQUAL_PATHS_RESULT",
    )
    for arms in out["pages"].values():
        need(set(arms) == set(score.metrics.ARMS), "EQUAL_PATHS_ARMS")
        for item in arms.values():
            need(
                set(item["effects"]) == probe.FAMILIES
                and all(set(v) == {"changed", *probe.COMPONENTS} for v in item["effects"].values())
                and len(item["donor_ns"]) == len(item["issue_ns"]) == 3
                and all(t - d >= WEEK for t, d in zip(item["issue_ns"], item["donor_ns"], strict=True))
                and item["copies"]["rows"] == 147 and item["untouched"]["rows"] == 109 + 3,
                "EQUAL_PATHS_PANELS",
            )
    return True


def measure(p, guard):
    return replay.measure(p, guard, job=sys.modules[__name__])
