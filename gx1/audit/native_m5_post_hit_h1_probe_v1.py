"""Trace frozen conditional first-side logits to their actual indicator inputs."""

import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_h1_score_v1 as parent
from gx1.audit import native_m5_post_hit_restore_v1 as restored

h, ref, read, need = parent.h, parent.ref, parent.read, parent.need
diag, boot, score = parent.diag, parent.boot, parent.score
a, check = score.a, score.scored.check
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_PROBE_20261224_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="d52afa74ed66859c544a467f8a098f30360f6e1e87398bd951697888507dc04a",
)


def protocol():
    return dict(
        scope="Frozen CPU first-side input gradients on three issues per later TRAIN year and both final arms. TEN_AUDIT took 148 s for ten CPU batches plus labels.",
        max_logit_error=1e-5,
        fields=["rows", "issue", "control_fresh", "shared_fresh"],
        gate={
            "question": "Does the trained conditional first-side logit actually depend on each active numeric channel and observed categorical code, and which fields show no variation in these probes?",
            "control": "Reconstruct the six exact H1_SCORE endpoints on CPU, first, middle and last issue of 2022, 2023 and 2024. Match saved logits to absolute error 1e-5 and the same calls. Enable derivatives through the frozen head in both arms for attribution only. Verify immutable state, RNG, original initialization, axes and archive. Only scores and model inputs, no label array or raw outcome tape.",
            "stop": "Flag every missing path, mismatch, nonfinite value and guard violation. Report constant fields separately. A path does not establish information, utility, unbiased choices or out-of-sample edge. No updates, selection, scaling, DEV, TEST or trading.",
        },
    )


def plan(*, job=None):
    owner = sys.modules[__name__] if job is None else job
    tag = "h1" if job is None else "h1_t75"
    source = owner.parent
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(owner.QUALIFICATION)), read(ref(h.POLICY))
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    lane = check.closed(policy, source.NAME, owner.PARENT)
    prior, result = read(lane["plan"]), read(lane["result"])
    need(
        work["latest_terminal"] == owner.PARENT
        and q["name"] == owner.NAME
        and q["source_commit"] == head
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["protocol"] == owner.protocol()
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and program["decade"][tag + "_probe_gate"] == owner.protocol()["gate"]
        and not program["launch_authority"]
        and not program["decade"]["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"]
        and lane["result"]
        == program["decade"][tag + "_score_evidence"]
        == goal["evidence"]["post_hit_" + tag + "_score"]["result"]
        and result["plan"] == lane["plan"]
        and result["source_unchanged"]
        and result["decision"]["status"] == ("FAIL" if job is None else "UNRESOLVED")
        and source.check_result(result, prior),
        "H1_PROBE_SCOPE",
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=source.NAME
    )
    inputs = {"archive": prior["inputs"]["archive"]}
    evidence = [q["host_observation"], prior["snapshot"], prior["scale_result"]]
    for y, file in zip(score.metrics.YEARS, source.FILES, strict=True):
        fold = prior["folds"][y]
        for key in (y + "_recent", fold["checkpoint"]):
            inputs[key] = prior["inputs"][key]
        inputs[file] = result["outputs"][file]["arrays"]
        h.typed(inputs[file], source.ROOT / file)
        evidence.extend((fold["train"], fold["result_fit"], fold["plan"]))
    need(
        len({v["path"] for v in inputs.values()}) == len(inputs) == 10, "H1_PROBE_FILES"
    )
    return dict(
        name=owner.NAME,
        output_root=str(owner.ROOT),
        source_commit=head,
        protocol=owner.protocol(),
        qualification=ref(owner.QUALIFICATION),
        expected_boot=read(q["host_observation"])["boot"],
        parent_terminal=owner.PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        evidence=list({x["path"]: x for x in evidence}.values()),
        inputs=inputs,
        output_names=[],
        folds=prior["folds"],
        years=prior["years"],
        snapshot=prior["snapshot"],
        maximum_invocations=1,
        maximum_native_forwards=6,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=False,
        TEST_authorized=False,
        selection=False,
        scaling_authorized=False,
    )


def forecasts(binding, guard):
    """Read only the saved time axis and preissued logits. Do not unpack outcomes."""
    guard["active_inputs"] = [binding["path"]]
    path = h.typed(binding)
    need(ref(path) == binding, "H1_PROBE_BYTES")
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in protocol()["fields"]}
    need(ref(path) == binding, "H1_PROBE_BOOKEND")
    guard["active_inputs"] = []
    return out


def probe(model, raw, provider, expected):
    model.eval()
    before, rng = a.state_arrays(model), torch.get_rng_state()
    features = {
        k: torch.from_numpy(v).requires_grad_(v.dtype == np.float32)
        for k, v in raw.items()
    }
    _, hidden = model(**features)
    # Training detaches the control. For this derivative both use the same forward.
    logits = model.readout.fresh(hidden[:, 0], shared=True)
    values = logits.detach().double().numpy()
    need(
        values.shape == expected.shape == (3,)
        and np.isfinite(values).all()
        and np.isfinite(expected).all(),
        "H1_PROBE_LOGIT",
    )
    paths = restored.logit_contact(model, provider, features, logits)
    a.bookend(model, before)
    need(torch.equal(torch.get_rng_state(), rng), "H1_PROBE_RNG")
    return dict(
        **paths,
        max_error=float(np.max(np.abs(values - expected))),
        same_calls=bool(np.array_equal(values > 0, expected > 0)),
    )


def verdict(pages):
    need(
        set(pages) == set(score.metrics.YEARS)
        and all(set(d) == set(score.metrics.ARMS) for d in pages.values()),
        "H1_PROBE_ARMS",
    )
    stops = []
    for y, arms in pages.items():
        for arm, item in arms.items():
            if (
                not item["same_calls"]
                or not 0 <= item["max_error"] <= protocol()["max_logit_error"]
            ):
                stops.append(y + "_" + arm + "_replay")
            for kind, size in (("numeric", 8), ("embedded", 7)):
                need(len(item[kind]) == size, "H1_PROBE_DOMAINS")
                for field, info in item[kind].items():
                    if info["expected"] != info["contact"] or info["missing"]:
                        stops.append(y + "_" + arm + "_" + field)
    return dict(status="UNRESOLVED" if stops else "CONTACT_ONLY", stops=stops)


def measure(p, guard, *, job=None):
    owner = sys.modules[__name__] if job is None else job
    a.reset()
    provider = check.load_provider(p, "archive", guard)
    pages = {}
    for y, file in zip(score.metrics.YEARS, owner.parent.FILES, strict=True):
        rows, issue = check.axis_rows(p["folds"][y]["axis"], int(y), provider, False)
        saved = forecasts(p["inputs"][file], guard)
        need(
            np.array_equal(saved["rows"], rows)
            and np.array_equal(saved["issue"], issue),
            "H1_PROBE_AXIS",
        )
        ids = np.array([0, len(rows) // 2, len(rows) - 1])
        raw = provider.gather(rows[ids], max_rows=a.B)
        models, _ = score.restore(p, guard, provider, y)
        pages[y] = {
            arm: (
                probe(models[key], raw, provider, saved[arm + "_fresh"][ids])
                if job is None else job.probe(models[key], raw, provider, saved[arm + "_fresh"], ids)
            )
            for arm, key in zip(score.metrics.ARMS, score.train.KEYS, strict=True)
        }
        del models
    need(
        not torch.cuda.is_initialized()
        and h.current_live_boot() == p["expected_boot"]
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()}
        and not guard["denied_attempts"],
        "H1_PROBE_COMPLETE",
    )
    return dict(
        pages=pages,
        decision=owner.verdict(pages),
        model_forwards=6,
        gradient_calls=6 if job is None else 18,
        model_weights_unchanged=True,
        optimizer_updates=0,
        training_authorized=False,
        dev_fit=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        scaling_authorized=False,
        independent_confirmation=False,
        selection=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "H1_PROBE_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "H1_PROBE_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
