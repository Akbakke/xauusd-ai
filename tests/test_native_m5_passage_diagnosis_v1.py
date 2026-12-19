"""Frozen controls, exact TRAIN partitions and fail-closed admission."""

import hashlib
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from gx1.audit import native_m5_first_passage_sequence_forward_run_v1 as run
from gx1.audit import native_m5_passage_diagnosis_v1 as d
from gx1.audit import native_m5_passage_gradient_v1 as grad
import torch


def test_cohort_replays_all_steps_and_separates_probes():
    rows = [70855, 70881, 70684, 70943]
    total = 0
    for year, n in zip(d.a.TRAIN, rows, strict=True):
        visit = d.blocks(year, n)
        index = d.cohort(visit, n)
        assert np.array_equal(
            np.sort(np.concatenate(list(index.values()))), np.arange(n)
        )
        assert len(visit["probe"]) == 8
        assert all(
            d.OFFSET <= j < n // d.a.B and j not in visit["visited"]
            for j in visit["probe"]
        )
        total += len(index["visited"])
    assert sum(rows) == 283363 and total == 20480
    with pytest.raises(ValueError, match="FULL_FIT_BATCHES"):
        d.cohort({"visited": [0, 0]}, 512)


def test_signed_delta_is_loss_after_replacement_less_intact():
    def rec(s):
        item = dict(
            changed=129, mean_shift=0.01, parts=np.array([1, 2, s, 3 + s]) * d.a.B
        )
        return dict(
            reference={arm: np.array([1, 2, 1, 4]) * d.a.B for arm in d.w.ARMS},
            changes={"route": {arm: item for arm in d.w.ARMS}},
        )

    out = d.interventions([rec(1.5), rec(0.75)])
    for score in out["route"].values():
        assert score["positive_blocks"] == [0, 0, 1, 1] and score["changed_rows"] == 258
        assert score["delta_nll_per_issue"] == dict(
            side=0.125, timing=0, ambiguity=0, total=0.125
        )


def test_only_one_successful_exit_with_healthy_host(tmp_path):
    log = tmp_path / "guard"
    good = (
        "t event=start child=1\n"
        "t event=exit child_status=0 telemetry_samples=7 peak_core_temp_c=40 "
        "peak_memory_temp_c=45 peak_power_draw_w=29 peak_memory_used_mib=79 "
        "peak_cpu_temp_c=39 peak_cpu_package_power_w=37 min_host_available_bytes=8589934592 "
        "min_host_commit_headroom_bytes=8589934592\n"
    )
    log.write_text(good)
    assert run.check_monitor(log, True)["telemetry_samples"] == "7"
    for bad in [
        good + "t event=exit child_status=2 reason=unknown\n",
        good.replace("=39 ", "=81 "),
        good.replace("=37 ", "=127 "),
        good.replace("=8589934592", "=8589934591"),
    ]:
        log.write_text(bad)
        with pytest.raises(ValueError, match="HOST_MONITOR"):
            run.check_monitor(log, True)


@pytest.mark.parametrize("dry", [True, False])
def test_only_frozen_diagnosis(dry):
    ref = dict(path=str(d.PLAN), sha256="1" * 64)
    args = ["--plan-json", ref["path"], "--plan-sha256", ref["sha256"]] + (
        ["--preflight"] if dry else []
    )
    prefix = d.cuda.PREFIX
    env = {
        prefix: "true",
        prefix + "_PLAN_JSON": ref["path"],
        prefix + "_PLAN_SHA256": ref["sha256"],
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    env.update({"GX1_TRAINER_" + k: str(v) for k, v in d.cuda.GUARD_LIMITS.items()})
    run.validate_route(ref, dry, env, args, job=d)
    with pytest.raises(ValueError, match="FROZEN_JOB"):
        run.validate_route(ref, dry, env, args, job=SimpleNamespace(PLAN=d.PLAN))
    with pytest.raises(ValueError, match="FORWARD_ARGS"):
        run.validate_route(ref, dry, env, args)
    with pytest.raises(ValueError, match="FORWARD_ROUTE"):
        run.validate_route(
            ref, dry, {**env, "GX1_TRAINER_GPU_MAX_POWER_DRAW_W": "220"}, args, job=d
        )


@pytest.mark.parametrize("job", [d, grad])
def test_protected_shell_only_uses_exact_fresh_output(tmp_path, job):
    script = (d.h.REPO / "scripts/gx1_capped_run.sh").read_text()
    start = script.index("configure_frozen_sequence_cuda_cache()")
    shell = script[
        start : script.index(
            "# END GX1 FROZEN NATIVE SEQUENCE CUDA CACHE MATCHER", start
        )
    ]
    shell = (
        shell.replace(str(d.h.EVIDENCE), str(tmp_path))
        + """
REPO_ROOT="$PWD"; CANONICAL_TRAINER_PYTHON=python
JOB_CLASS=trainer; MEM=20G; SWAP=512M; ATTENDED_SMOKE=false; CUDA_PRODUCER_GUARD=false
configure_frozen_sequence_cuda_cache "$@"
[[ "$TRAINER_OUT_BUNDLE_DIR" == "${5%_PLAN.json}" && "$TRAINER_MAX_WALL_SECONDS" == 2400 && "$TRAINER_MODEL_MAX_WALL_SECONDS" == 2370 ]]
"""
    )
    plan = tmp_path / job.PLAN.name
    plan.write_bytes(b"test")
    digest = hashlib.sha256(plan.read_bytes()).hexdigest()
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
    other = tmp_path / job.PLAN.name.replace("_001_", "_002_")
    other.write_bytes(b"test")
    for bad in (
        args + ["--extra"],
        [*args[:4], str(other), *args[5:]],
        [*args[:2], d.cuda.__name__, *args[3:]],
    ):
        assert status(bad) == 75
    (tmp_path / job.NAME).mkdir()
    assert status(args) == 75


@pytest.mark.parametrize("role", ["preflight", "cuda_preflight"])
def test_final_rejects_duplicate_logs_unpinned_preflight_or_unknown_exit(role):
    term = dict(
        plan="plan",
        status="COMPLETE",
        exit_code=0,
        source_unchanged=True,
        result="r",
        test_data_used=False,
        relaunch_allowed=False,
        remaining_invocations=0,
    )
    claim = dict(
        plan="plan",
        policy="policy",
        source_archive="src",
        execution=dict(guard_log_path="job"),
        TEST_authorized=False,
        remaining_invocations=0,
        **{role: "dry"},
    )
    dry = dict(
        plan="plan",
        source_archive="src",
        status=d.cuda.PREFLIGHT_PASS,
        execution=dict(guard_log_path="dry"),
    )
    lane = dict(source_archive="src", **{role: "dry"})

    def check(t, c, pre):
        d.runner.check_terminal(
            t, c, pre, binding="plan", policy="policy", lane=lane, preflight_key=role
        )

    check(term, claim, dry)
    abort = dict(term, status="ABORTED", exit_code=1, failure="runtime")
    del abort["result"], abort["source_unchanged"]
    check(abort, claim, dry)
    for bad in [
        dict(term, exit_code=False),
        dict(term, relaunch_allowed=True),
        dict(abort, failure=""),
        dict(abort, status="UNKNOWN"),
        dict(abort, exit_code=0),
        dict(abort, result="r"),
    ]:
        with pytest.raises(ValueError, match="PAIRED_TERMINAL"):
            check(bad, claim, dry)
    for bad in [
        dict(claim, execution=dry["execution"]),
        dict(claim, **{role: "other"}),
        dict(claim, remaining_invocations=False),
        dict(claim, TEST_authorized=True),
    ]:
        with pytest.raises(ValueError, match="PAIRED_TERMINAL"):
            check(term, bad, dry)


def test_three_components_reproduce_all_native_gradients_without_mutation():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(717)
        model = torch.nn.Module()
        model.shared = torch.nn.Linear(3, 7)
        model.readout = d.a.risk.SharedTimePassageReadout(7, torch.tensor([4, 3, 5, 2]))
        model.eval()
        with torch.no_grad():
            model.readout.weight.normal_(std=0.1)
        before = {k: x.clone() for k, x in model.state_dict().items()}
        x = torch.randn(6, 3)
        t = torch.tensor([2, 3, 4, 5, 288, 0]), torch.tensor([1, 2, 3, -1, 0, -1])
        c = torch.ones(6, 288, dtype=torch.bool)
        c[-1] = False
        z = model.readout(model.shared(x))
        true = torch.autograd.grad(
            d.a.risk.prefix_nll(z, *t, c, nominal_batch_rows=256),
            tuple(model.parameters()),
        )
        z = model.readout(model.shared(x))
        parts = grad.gradient_parts(model, z, t, c)
        for k, actual in (("shared", true[:2]), ("readout", true[2:])):
            flat = torch.cat([v.flatten() for v in actual])
            torch.testing.assert_close(
                parts[k].sum(0) / 256, flat, atol=2e-7, rtol=2e-5
            )
            assert grad.describe(parts[k])["norm"]["side"] > 0
        assert all(p.grad is None for p in model.parameters())
        assert all(torch.equal(before[k], p) for k, p in model.state_dict().items())


def test_alignment_distinguishes_zero_from_conflicting_signals():
    values = grad.describe(torch.tensor([[2.0, 0.0], [0.0, 0.0], [-1.0, 0.0]]))
    assert values["timing_side_cos"] == values["total_side_cos"] == -1
    assert values["ambiguity_side_cos"] is None
    assert values["total_side_dot"] == -1 / 256**2
    with pytest.raises(ValueError, match="GRADIENT_AXIS"):
        grad.describe(torch.full((3, 2), float("nan")))


@pytest.mark.parametrize("codes", [(1, 2, 3, -1), (3, 3, 3, -1), (-1, -1, -1, -1)])
def test_side_primary_matches_independent_losses_and_skips_unsupported_groups(codes):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(72)
        m = torch.nn.Module()
        m.shared = torch.nn.Linear(2, 4)
        m.readout = d.a.risk.SharedTimePassageReadout(4, torch.tensor([4, 2, 3, 1]))
        m.eval()
        with torch.no_grad():
            m.readout.weight.uniform_(-0.1, 0.1)
        x = torch.randn(4, 2)
        t = (torch.tensor([2 if k > 0 else 0 for k in codes]), torch.tensor(codes))
        clock = torch.ones(4, 288, dtype=torch.bool)
        before = {k: v.clone() for k, v in m.state_dict().items()}
        z = m.readout(m.shared(x))
        grads, support = grad.side_primary_gradients(m, z, t, clock)
        assert support == dict(
            cells=sum(k > 0 for k in codes),
            unique=sum(k in (1, 2) for k in codes),
            denominator=256,
        )
        if support["cells"]:
            expected_z = m.readout(m.shared(x))
            expected = torch.autograd.grad(
                d.a.risk.prefix_nll(expected_z, *t, clock, nominal_batch_rows=256),
                tuple(m.readout.parameters()),
            )
            for k, v in zip(("weight", "bias"), expected, strict=True):
                torch.testing.assert_close(grads["readout." + k], v)
        else:
            assert all(v is None for v in grads.values())
        if support["unique"]:
            independent = m.readout(m.shared(x))[:2, 0, 1:3].double()
            direct = (
                torch.nn.functional.cross_entropy(
                    independent, torch.tensor([0, 1]), reduction="sum"
                )
                / 256
            )
            expected = torch.autograd.grad(direct, tuple(m.shared.parameters()))
            for k, v in zip(("weight", "bias"), expected, strict=True):
                torch.testing.assert_close(
                    grads["shared." + k], v, atol=1e-9, rtol=1e-5
                )
        else:
            assert grads["shared.weight"] is grads["shared.bias"] is None
        assert all(v.grad is None for v in m.parameters())
        assert all(torch.equal(before[k], x) for k, x in m.state_dict().items())
        m.train()
        with pytest.raises(ValueError, match="SIDE_PRIMARY_EVAL"):
            grad.side_primary_gradients(m, m.readout(m.shared(x)), t, clock)
