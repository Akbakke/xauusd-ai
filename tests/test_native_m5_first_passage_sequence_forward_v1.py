"""Synthetic frozen-forward and restricted route tests. Never launch CUDA."""

import hashlib
import subprocess
import numpy as np
import pytest
import torch
from gx1.audit import native_m5_first_passage_sequence_forward_run_v1 as run

f = run.f
a = f.a


class Fixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = a.risk.SharedTimePassageReadout(2, torch.tensor([1, 2, 3, 4]))

    def gather(self, rows, *, max_rows):
        assert len(rows) <= max_rows
        return dict(features=np.stack([rows, rows], 1).astype(np.float32))

    def forward(self, features):
        return self.readout(features), features


def test_every_row_and_partial_batch():
    model = Fixture().eval()
    n = a.B + 3
    axis = np.arange(n, dtype=np.int64)
    proxy = f.OrderedForward(model, model, axis)
    labels = dict(risk_end_lead=np.where(axis % 4 == 0, a.base.H, 2), outcome=axis % 4)
    opened = torch.ones(n, a.base.H, dtype=torch.bool)
    with torch.inference_mode():
        report = a.population_score(proxy, axis, labels, opened, gradients=False)
    assert proxy.visits == 2 and proxy.offset == n and report["tail"] == 3
    assert (
        proxy.hidden.hexdigest()
        == hashlib.sha256(
            model.gather(axis, max_rows=n)["features"].tobytes()
        ).hexdigest()
    )
    f.compare(report, dict(report, gradient_sha256="extra"))
    for k in report:
        with pytest.raises(ValueError, match="FULL_INITIAL_SCORES"):
            f.compare(report, {**report, k: None})


@pytest.mark.parametrize("breakage", ["order", "short", "grad", "train"])
def test_reject_visit(breakage):
    model = Fixture().eval()
    axis = np.arange(3, dtype=np.int64)
    proxy = f.OrderedForward(model, model, axis)
    x = torch.from_numpy(axis)
    if breakage == "train":
        model.train()
    if breakage == "order":
        x = x.flip(0)
    if breakage == "short":
        x = x[:2]
    with (
        torch.set_grad_enabled(breakage == "grad"),
        pytest.raises(ValueError, match="FROZEN_VISIT_ORDER"),
    ):
        proxy(x)


@pytest.mark.parametrize("dry", [True, False])
def test_exact_protected_route(dry):
    ref = {"path": str(f.PLAN), "sha256": "1" * 64}
    args = ["--plan-json", str(f.PLAN), "--plan-sha256", ref["sha256"]] + (
        ["--preflight"] if dry else []
    )
    prefix = run.cuda.PREFIX
    env = {
        prefix: "true",
        prefix + "_PLAN_JSON": str(f.PLAN),
        prefix + "_PLAN_SHA256": ref["sha256"],
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    env.update({"GX1_TRAINER_" + k: str(v) for k, v in run.cuda.GUARD_LIMITS.items()})
    run.validate_route(ref, dry, env, args)
    for key in list(env) + ["GX1_NATIVE_OTHER"]:
        with pytest.raises(ValueError, match="FORWARD_ROUTE"):
            run.validate_route(ref, dry, {**env, key: "other"}, args)
    with pytest.raises(ValueError, match="FORWARD_ARGS"):
        run.validate_route(ref, not dry, env, args)


def test_shell_matches_only_the_exact_new_pair(tmp_path):
    script = (f.h.REPO / "scripts/gx1_capped_run.sh").read_text()
    start = script.index("configure_frozen_sequence_cuda_cache()")
    block = script[
        start : script.index(
            "# END GX1 FROZEN NATIVE SEQUENCE CUDA CACHE MATCHER", start
        )
    ]
    root = str(f.h.EVIDENCE)
    assert block.count(root) == 2
    block = block.replace(root, str(tmp_path))
    plan = tmp_path / f.PLAN.name
    plan.write_bytes(b"test")
    digest = hashlib.sha256(plan.read_bytes()).hexdigest()
    shell = (
        block
        + """
REPO_ROOT="$PWD"; CANONICAL_TRAINER_PYTHON=python
JOB_CLASS=trainer; MEM=20G; SWAP=512M; ATTENDED_SMOKE=false; CUDA_PRODUCER_GUARD=false
configure_frozen_sequence_cuda_cache "$@"
[[ "$TRAINER_GPU_MAX_POWER_LIMIT_W" == 200 && "$TRAINER_GPU_MAX_CORE_TEMP_C" == 75 && "$TRAINER_GPU_MAX_MEMORY_TEMP_C" == 80 && "$TRAINER_MAX_WALL_SECONDS" == 2400 && "$TRAINER_GPU_MAX_MEMORY_USED_MIB" == 12288 ]]
"""
    )
    args = [
        "python",
        "-m",
        run.__name__,
        "--plan-json",
        str(plan),
        "--plan-sha256",
        digest,
    ]

    def status(x):
        return subprocess.run(
            ["bash", "-c", shell, "bash", *x], capture_output=True
        ).returncode

    assert status(args) == status(args + ["--preflight"]) == 0
    assert status(args + ["--bad"]) == 75
    assert status(args[:-1] + ["0" * 64]) == 75
    assert status([*args[:2], run.cuda.__name__, *args[3:]]) == 75
    (tmp_path / f.NAME).mkdir()
    assert status(args) == 75


def test_metadata_final_has_no_gpu_route(monkeypatch):
    with pytest.raises(ValueError, match="METADATA_ONLY"):
        f.metadata_phase(["run"], {})
    seen = []
    monkeypatch.setattr(run, "finalize", lambda ref: seen.append(ref))
    monkeypatch.setattr(f.h, "file_ref", lambda path: str(path))
    monkeypatch.setattr(
        f.a.diag.data.frozen,
        "_price_fact_dev_payload_guard",
        lambda p: dict(denied_attempts=0),
    )
    f.metadata_phase(["final"], dict(denied_attempts=0))
    assert seen == [str(f.PLAN)]
