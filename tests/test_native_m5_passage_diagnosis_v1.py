"""Frozen controls, exact TRAIN partitions and fail-closed admission."""

import hashlib
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from gx1.audit import native_m5_first_passage_sequence_forward_run_v1 as run
from gx1.audit import native_m5_passage_diagnosis_v1 as d
from gx1.audit import native_m5_passage_gradient_v1 as grad
from gx1.audit import native_m5_passage_side_primary_v1 as primary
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


@pytest.mark.parametrize(
    "job",
    [
        d,
        grad,
        primary,
        run.adam,
        run.head,
        run.early,
        run.hit_time,
        run.cross,
        run.rank,
        run.conditional,
        run.batches,
        run.interleave,
        run.distance,
        run.blocks,
        run.drift,
        run.daily,
        run.timing,
        run.signs,
        run.coverage,
        run.monthly,
        run.offsets,
        run.purged,
        run.past,
        run.center,
        run.agreement,
        run.leads,
        run.opposite,
        run.ordered_check,
        run.solo_rank,
        run.path_context,
        run.path_history,
        run.swing,
        run.prefix_forward,
        run.timing_adamw,
        run.pair_scale,
        run.side_anchor,
        run.close_windows,
        run.close_sign,
        run.close_activity,
        run.after_ten,
        run.recent,
        run.pair_rank,
    ],
)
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
    suffix = "_001_" if "_001_" in job.PLAN.name else "_002_"
    other = tmp_path / job.PLAN.name.replace(
        suffix, "_002_" if suffix == "_001_" else "_001_"
    )
    assert other != plan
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


def test_side_primary_real_route_logic_on_mixed_synthetic_prefixes():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(72)
        model = torch.nn.Module()
        model.shared = torch.nn.Linear(2, 4)
        model.readout = d.a.risk.SharedTimePassageReadout(4, torch.tensor([4, 2, 3, 1]))
        model.eval()
        with torch.no_grad():
            model.readout.weight.uniform_(-0.1, 0.1)
        x = torch.randn(7, 2)
        target = (
            torch.tensor([2, 7, 4, 0, 6, 288, 2]),
            torch.tensor([2, 1, 3, -1, -1, 0, 1]),
        )
        clock = torch.ones(7, 288, dtype=torch.bool)
        clock[1, 2:5] = False
        clock[3] = False
        logits = model.readout(model.shared(x))
        candidate = grad.side_primary_gradients(model, logits, target, clock)
        xr = x.clone().requires_grad_()
        repeat = model.readout(model.shared(xr))
        with pytest.raises(ValueError, match="SIDE_OUTPUT"):
            primary.check_micro(
                model, candidate, logits, repeat + 1, target, clock, {"x": xr}
            )
        actual, contact, rec = primary.check_micro(
            model, candidate, logits, repeat, target, clock, {"x": xr}
        )
        assert contact["x"].all() and xr.grad is None
        assert (
            rec["cells"] == 1 + 3 + 3 + 5 + 287 + 1
            and rec["unique"] == 3
            and rec["calls"] == 6
        )
        assert rec["no_cells"] == 1 and rec["no_unique"] == 3
        assert rec["comparisons"]["readout"]["max_abs"] == 0
        assert primary.summarize([rec, rec])["unique"] == 6
        for key in ("readout.weight", "shared.bias"):
            with pytest.raises(ValueError, match="SIDE_MISMATCH"):
                primary.compare({**actual, key: actual[key] + 1}, actual)
            with pytest.raises(ValueError, match="SIDE_PARAMETER_SUPPORT"):
                primary.compare({**actual, key: None}, actual)
        assert all(p.grad is None for p in model.parameters())


def test_side_primary_terminal_requires_same_rows_scores_and_full_support(monkeypatch):
    scores = {
        k: {
            "nll": dict(
                observed_cells=8300,
                directional_hits=8100,
                cells_by_class=[150, 4000, 4100, 50],
            )
        }
        for k in d.w.ARMS
    }
    parent = dict(
        panel_rows=8192,
        panel_rows_sha256="rows",
        checkpoint_sha256="ck",
        scores={"80": scores},
        per_batch=[{k: {"shared": {"norm": {"side": 0.005}}} for k in d.w.ARMS}] * 32,
    )
    monkeypatch.setattr(primary, "read", lambda ref: parent)
    plan = dict(
        parent_result="p",
        panel_rows_sha256="rows",
        maximum_native_forwards=512,
        maximum_gradient_calls_per_arm=1536,
    )
    profile = d.a.profiles.compile_technical_only_entry_execution_profile()
    families = profile["mtf_indices_by_specialist"]
    swing_index = profile["physical_field_names"]["mtf"].index("mtf_smc_swing_state")
    tf = d.a.base.TIMEFRAMES
    paths = dict(
        local=list(families),
        mtf=list(families),
        sequence_fields={
            k: {f: len(v) - int(swing_index in v) for f, v in families.items()}
            for k in tf
        },
        compact_columns=dict.fromkeys(
            ["native_D1", *("tf:" + k for k in tf), *("family:" + k for k in families)],
            1,
        ),
    )
    comparisons = {
        k: dict(elements=1, different=0, microbatches=256)
        for k in ("readout", "shared")
    }
    rec = dict(
        cells=8300,
        unique=8100,
        no_cells=42,
        no_unique=50,
        microbatches=256,
        calls=1124,
        no_unique_checks=50,
        shared_norms=[0.005] * 32,
        comparisons=comparisons,
    )
    out = dict(
        side_primary_check=True,
        panel_rows=8192,
        panel_rows_sha256="rows",
        checkpoint_sha256="ck",
        restored_after_sha256="ck",
        native_forwards=512,
        optimizer_updates=0,
        model_weights_unchanged=True,
        scores=scores,
        test_data_used=False,
        training_authorized=False,
        dev_scored=False,
        arms=dict.fromkeys(d.w.ARMS, rec),
        coverage=paths,
        contact_complete=True,
        replayed_logits_sha256=dict.fromkeys(d.w.ARMS, "a" * 64),
    )
    assert primary.check_result(out, plan)
    for diff in (
        dict(panel_rows_sha256="other"),
        dict(scores={}),
        dict(coverage=dict(paths, sequence_fields={})),
        dict(coverage=dict(paths, local=[])),
        dict(
            coverage=dict(
                paths, sequence_fields={k: dict.fromkeys(families, 1) for k in tf}
            )
        ),
        dict(arms=dict.fromkeys(d.w.ARMS, dict(rec, shared_norms=[0.1] * 32))),
        dict(arms=dict.fromkeys(d.w.ARMS, dict(rec, calls=0))),
        dict(optimizer_updates=1),
        dict(restored_after_sha256="bad"),
        dict(arms=dict.fromkeys(d.w.ARMS, dict(rec, no_unique=49))),
    ):
        with pytest.raises(ValueError, match="SIDE_"):
            primary.check_result(dict(out, **diff), plan)


def test_side_primary_readout_cannot_change_shared_scale_or_exceed_total_norm():
    shared = torch.tensor([0.12, -0.16])
    head = torch.tensor([3.0, -4.0])

    def call(h, s=shared):
        return primary.side_primary_clip(
            {"shared.weight": s, "readout.weight": h, "shared.bias": None}
        )

    clipped = call(head)
    assert torch.equal(clipped["shared.weight"], shared)
    assert clipped["shared.bias"] is None
    assert torch.equal(head, torch.tensor([3.0, -4.0]))
    assert (
        float(torch.cat([shared, clipped["readout.weight"]]).double().norm())
        <= d.w.CLIP
    )
    torch.testing.assert_close(
        clipped["readout.weight"] / clipped["readout.weight"].norm(), head / head.norm()
    )
    assert torch.equal(call(head / 100)["readout.weight"], head / 100)
    assert call(head, None)["shared.weight"] is None
    assert all(v is None for v in call(None, None).values())
    with pytest.raises(ValueError, match="SIDE_CLIP_NO_HEAD_ROOM"):
        call(head, torch.tensor([d.w.CLIP]))
    with pytest.raises(RuntimeError, match="non-finite"):
        call(torch.tensor([float("nan")]))


@pytest.mark.parametrize("step", [79, 80])
def test_frozen_adamw_matches_installed_kernel_on_scratch_vectors(step):
    from torch.optim.adamw import _single_tensor_adamw

    adam = run.adam
    theta = torch.tensor([1.0, -0.75, 0.0, -0.018])
    m = torch.tensor([0.04, -0.03, 0.001, 0.0])
    v = torch.tensor([0.3, 0.11, 0.12, 0.0])
    grad = torch.tensor([-0.05, -0.03, 0.6, 0.0])
    originals = [x.clone() for x in (theta, m, v, grad)]
    raw, blend, old, new, delta = adam.directions(theta, m, v, step, grad)
    assert all(
        torch.equal(x, y) for x, y in zip((theta, m, v, grad), originals, strict=True)
    )
    # Numeric oracle on four synthetic entries. No model, checkpoint or optimizer.
    copy = theta.clone()
    cfg = adam.w.OPT
    _single_tensor_adamw(
        [copy],
        [grad.clone()],
        [m.clone()],
        [v.clone()],
        [],
        [torch.tensor(float(step))],
        None,
        None,
        amsgrad=False,
        beta1=cfg["betas"][0],
        beta2=cfg["betas"][1],
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        eps=cfg["eps"],
        maximize=False,
        capturable=False,
        differentiable=False,
        has_complex=False,
    )
    assert torch.equal(delta, (copy - theta).double())
    assert torch.equal(raw, -grad.double())
    assert old[0] < 0 < new[0] and blend[0] < 0
    torch.testing.assert_close(
        theta.double() + old + new,
        copy.double(),
        atol=torch.finfo(theta.dtype).eps,
        rtol=0,
    )
    with pytest.raises(RuntimeError, match="NO_UPDATES"):
        adam.forbid()


def test_frozen_adamw_observations_clock_side_and_directional_derivative():
    adam = run.adam
    target = torch.tensor([2, 12, 13, 6, 0, 3]), torch.tensor([1, 2, 2, 3, -1, 1])
    clock = torch.ones(6, 288, dtype=torch.bool)
    clock[4] = False
    last = torch.tensor([1, -1, 1, -1, -1, 0])
    z = torch.zeros((6, 287, 4), requires_grad=True, dtype=torch.float64)
    values, counts = adam.measurements(z, target, clock, last)
    assert counts == [6, 4, 5, 1, 1]
    assert values[1].item() == 4 * np.log(2) / 256
    # Uniform four-way logits. Gap derivative at first open lead wrt UP is 1/4.
    jac = torch.autograd.grad(values[2], z, retain_graph=True)[0]
    torch.testing.assert_close(jac[:, 0, 1], clock[:, 0].double() / 4 / 256)
    for i, expected in [(3, 0), (4, 1)]:
        grad = torch.autograd.grad(values[i], z, retain_graph=True)[0]
        assert torch.where(grad.flatten(1).ne(0).any(1))[0].tolist() == [expected]
    side = torch.autograd.grad(values[1], z)[0]
    assert not side[3:5].any() and side[1, 10, 2] < 0 and side[2, 11, 2] < 0
    assert z.grad is None


def test_adamw_frozen_projection_uses_other_rows_and_preserves_state():
    adam = run.adam
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(70)
        m = torch.nn.Module()
        m.shared = torch.nn.Linear(3, 4)
        m.readout = d.a.risk.SharedTimePassageReadout(4, torch.tensor([5, 2, 4, 1]))
        m.eval()
        with torch.no_grad():
            m.readout.weight.uniform_(-0.1, 0.1)
        opt = adam.w.optimizer(m)
        for name, v in m.named_parameters():
            opt.state[v] = dict(
                step=torch.tensor(80.0 if name.startswith("readout.") else 79.0),
                exp_avg=torch.ones_like(v) * 0.01,
                exp_avg_sq=torch.ones_like(v) * 0.002,
            )
        named, active = adam.groups(m, opt)
        snapshots = {
            k: {n: v.clone() for n, v in s.items()} for k, s in opt.state.items()
        }
        state = adam.state_vectors(active, opt)
        x = torch.randn(8, 3)
        t = (
            torch.tensor([2, 3, 4, 5, 6, 2, 12, 13]),
            torch.tensor([1, 1, 2, 3, 2, 2, 1, 2]),
        )
        c = torch.ones(8, 288, dtype=torch.bool)
        z = m.readout(m.shared(x))
        values, counts = adam.measurements(z, t, c, torch.ones(8))
        rows = adam.batch_gradients(values, named, active)
        assert len(rows) == 5 and set(active) == set(named)
        variants, pre = adam.proposals(active, rows)
        totals = rows.double() * 3
        for case, grad in variants.items():
            report = adam.projections(
                state, grad, rows, totals, np.array(counts), 2 * np.array(counts)
            )
            for axis in ("prefix", "side", "gap60", "separation60"):
                own = report["all"]["own"]["adamw"][axis]
                assert report["all"]["others"]["adamw"][axis] == pytest.approx(2 * own)
                assert own == pytest.approx(
                    sum(report[k]["own"]["adamw"][axis] for k in ("shared", "readout"))
                )
        assert all(p.grad is None for p in m.parameters())
        assert all(
            torch.equal(y, snapshots[param][key])
            for param, slot in opt.state.items()
            for key, y in slot.items()
        )
        opt.state[m.shared.bias]["step"].add_(1)
        with pytest.raises(ValueError, match="ADAMW_COUNTER"):
            adam.groups(m, opt)


def test_frozen_adamw_receipt_rejects_changed_summary_identity_or_updates(monkeypatch):
    import json

    job = run.adam
    info = dict(
        all_valid=dict(rows=8192), common=dict(actual_up=4096, actual_down=4096)
    )
    scores = {k: dict(by_minute={"60": info}) for k in job.w.ARMS}
    prev = dict(
        arms={k: dict(unique=8192) for k in job.w.ARMS},
        scores=scores,
        panel_rows=8192,
        checkpoint_sha256="fixed",
        panel_rows_sha256="rows",
        replayed_logits_sha256="logits",
    )
    monkeypatch.setattr(job, "read", lambda _: prev)
    plan = dict(
        parent_result="prev",
        panel_rows_sha256="rows",
        maximum_native_forwards=256,
        maximum_gradient_calls_per_arm=1280,
    )
    axes = dict(prefix=-0.5, side=-0.2, gap60=-0.1, separation60=0.01)
    effects = {name: axes for name in job.DIRECTIONS}
    cases = {
        case: {
            group: dict(own=effects, others=effects)
            for group in ("shared", "readout", "all")
        }
        for case in job.CASES
    }
    batches = [dict(counts=[256, 256, 256, 128, 128], cases=cases)] * 32
    rec = dict(
        counts=[8192] * 3 + [4096, 4096],
        batches=batches,
        incoming_steps=dict(shared=79, readout=80),
        summary=job.summary(batches),
    )
    result = dict(
        frozen_adamw=True,
        optimizer_updates=0,
        model_weights_unchanged=True,
        test_data_used=False,
        dev_scored=False,
        training_authorized=False,
        panel_rows_sha256="rows",
        checkpoint_sha256="fixed",
        after_sha256="fixed",
        panel_rows=8192,
        scores=scores,
        logits_sha256="logits",
        native_forwards=256,
        gradient_calls_per_arm=1280,
        arms={k: rec for k in job.w.ARMS},
    )
    restored = json.loads(job.h.encoded(result))
    assert job.check_result(restored, plan)
    for key, value in [
        ("optimizer_updates", 1),
        ("panel_rows_sha256", "changed"),
        ("after_sha256", "changed"),
    ]:
        with pytest.raises(ValueError, match="ADAMW_PARITY"):
            job.check_result({**restored, key: value}, plan)
    stats = restored["arms"]["sequence"]["summary"]["native"]["all"]["others"]
    assert stats["separation60"]["positive"] == stats["side"]["negative"] == 32
    stats["gap60"]["mean"] = 0
    with pytest.raises(ValueError, match="ADAMW_SUMMARY"):
        job.check_result(restored, plan)


def test_readout_replay_partitions_and_one_at_a_time_omissions():
    import json

    head, adam = run.head, run.adam
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(815)
        model = torch.nn.Module()
        model.shared = torch.nn.Linear(3, 4)
        model.readout = d.a.risk.SharedTimePassageReadout(4, torch.tensor([5, 2, 4, 1]))
        model.eval()
        with torch.no_grad():
            model.readout.weight.uniform_(-0.12, 0.12)
        opt = adam.w.optimizer(model)
        for name, p in model.named_parameters():
            opt.state[p] = dict(
                step=torch.tensor(80.0 if name.startswith("readout.") else 79.0),
                exp_avg=torch.randn_like(p) * 0.01,
                exp_avg_sq=torch.rand_like(p) * 0.0003,
            )
        x = torch.randn(8, 3) * 12
        target = (
            torch.tensor([2, 3, 4, 5, 6, 2, 12, 13]),
            torch.tensor([1, 1, 2, 3, 2, 2, 1, 2]),
        )
        c = torch.ones(8, 288, dtype=torch.bool)
        last = torch.tensor([1, 0, 1, 1, 1, 1, 1, -1])
        named, active = adam.groups(model, opt)
        hidden = model.shared(x)
        values, counts = adam.measurements(model.readout(hidden), target, c, last)
        rows = adam.batch_gradients(values, named, active)
        proposals, norm = adam.proposals(active, rows)
        original = adam.projections(
            adam.state_vectors(active, opt),
            proposals["native"],
            rows,
            rows.double() * 32,
            np.array(counts),
            32 * np.array(counts),
        )
        prev = dict(
            counts=counts,
            before_clip=norm,
            readout_norm=float(rows[0, -40:].double().norm()),
            cases=dict(native=original),
        )
        component = grad.describe(
            grad.gradient_parts(model, model.readout(model.shared(x)), target, c)[
                "readout"
            ]
        )
        slot = head.state(model, opt)
        matrix, n = head.gradients(
            model, model.readout(model.shared(x)), target, c, last
        )
        assert counts == n
        torch.testing.assert_close(matrix[:5], rows[:, -40:], rtol=0, atol=0)
        rec = head.batch(
            slot, matrix, matrix.double() * 32, prev, np.array(n) * 32, component
        )
        report = head.summarize([rec] * 32, [prev] * 32)
        assert report["max_replay_error"] < 1e-12
        assert json.loads(head.h.encoded(report)) == report
        assert report["max_abs_residual"]["separation60"] < 1e-7
        assert set(report["without"]) == set(head.PARTS)
        native, parts, omit, err, scale = head.split_step(slot, matrix, norm["native"])
        torch.testing.assert_close(sum(parts.values()), native[-1], rtol=0, atol=2e-8)
        for key, ix in zip(grad.PARTS, [5, 6, 1], strict=True):
            expected = adam.directions(*slot, (matrix[0] - matrix[ix]) * scale)[-1]
            assert torch.equal(omit[key], expected)
        assert torch.equal(
            omit["momentum"],
            adam.directions(
                slot[0], torch.zeros_like(slot[1]), slot[2], slot[3], matrix[0] * scale
            )[-1],
        )
        # Direct finite difference of the unique-hit mass, with balance frozen.
        z = model.readout(model.shared(x)).detach().double()
        vec = native[-1]
        shift = torch.nn.functional.linear(
            hidden.detach().double(), vec[:-8].view(8, 4), vec[-8:]
        )
        delta = model.readout._steps(shift)

        def masses(z):
            return d.a.risk.cumulative(z, c)[:, adam.INDEX, 1:3]

        mass = masses(z)
        q = (mass[:, 0] - mass[:, 1]) / mass.sum(1)
        derivative = (
            q * (masses(z + delta * 0.01) - masses(z - delta * 0.01)).sum(1) / 0.02
        )
        direct = derivative[[0, 6]].mean() - derivative[[2, 4, 5]].mean()
        assert rec["effects"]["native"]["mass60"] == pytest.approx(
            float(direct), abs=2e-9
        )
        assert all(v.grad is None for v in model.parameters())
        broken = matrix.clone()
        broken[5, 0] += 1
        with pytest.raises(ValueError, match="READOUT_FACTOR"):
            head.split_step(slot, broken, norm["native"])
        rec["effects"]["native"]["separation60"] += 1
        with pytest.raises(ValueError, match="READOUT_BASE"):
            head.summarize([rec] * 32, [prev] * 32)


def test_readout_no_unique_or_missing_observations():
    head = run.head
    m = torch.nn.Module()
    m.readout = d.a.risk.SharedTimePassageReadout(2, torch.tensor([4, 3, 2, 1]))
    m.eval()
    clock = torch.zeros(2, 288, dtype=torch.bool)
    clock[0] = True
    t = torch.tensor([2, 0]), torch.tensor([3, -1])
    z = m.readout(torch.ones(2, 2))
    matrix, n = head.gradients(m, z, t, clock, torch.tensor([1, 1]))
    assert n == [2, 0, 1, 0, 0]
    assert not matrix[1].any() and not matrix[3:5].any() and not matrix[7:].any()
    assert matrix[5].any() and matrix[6].any()
    torch.testing.assert_close(matrix[0], matrix[5] + matrix[6])


def test_readout_clip_is_set_by_complete_model_and_counter_is_unchanged():
    head = run.head
    rows = torch.zeros(len(head.AXES), 16)
    rows[1, 0] = 0.2
    rows[6, 1] = -0.08
    rows[5, 2] = 0.12
    rows[0] = rows[1] + rows[5] + rows[6]
    slot = torch.ones(16), torch.full((16,), 0.01), torch.full((16,), 0.02), 80
    snapshots = [x.clone() for x in slot[:3]]
    native, parts, omit, _, scale = head.split_step(slot, rows, 2.0)
    assert scale == pytest.approx(1 / (2 + 1e-6))
    assert torch.equal(native[0], -(rows[0] * scale).double())
    assert set(omit) == set(parts) == set(head.PARTS)
    assert all(torch.equal(x, y) for x, y in zip(slot[:3], snapshots, strict=True))


def test_readout_early_momentum_projection_preserves_late_and_bias():
    head = run.head
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(83)
        theta, m, v, grad = [torch.rand(40) * 0.02 for _ in range(4)]
        copy = m.clone()
        copy[:16] = 0
        counts = np.array([256, 228, 255, 110, 109])
        jac = torch.randn(len(head.AXES), 40, dtype=torch.double) * 0.001
        base = run.adam.directions(theta, m, v, 80, grad)
        masked = run.adam.directions(theta, copy, v, 80, grad)
        assert torch.equal(masked[-1][16:], base[-1][16:])

        def project(vector):
            return head.evaluate(jac, counts, vector)["separation60"]

        location = head.locate(jac, counts, base[2])
        assert project(masked[2]) == pytest.approx(
            project(base[2]) - location["first_weights"], abs=1e-15
        )
        assert project(masked[-1]) == pytest.approx(
            project(base[-1]) - location["first_weights"], abs=1e-10
        )


def test_readout_early_report_checks_independent_reconstruction():
    head = run.head

    def arm(v):
        return dict(others=dict(adamw=dict(separation60=v)))

    prior = dict(cases=dict(native=dict(all=arm(-4e-6), shared=arm(3e-6))))
    row = dict(
        locations=dict(momentum=dict(first_weights=-8e-6, late_weights=2e-6, bias=0.0)),
        omitted=dict(momentum=dict(separation60=-1e-6)),
    )
    years = [y for y in head.a.TRAIN for _ in range(8)]
    stats = head.early_effect([row] * 32, [prior] * 32, years)
    assert stats["improved"] == 32 and stats["without_early"]["mean"] == pytest.approx(
        4e-6
    )
    with pytest.raises(ValueError, match="READOUT_YEARS"):
        head.early_effect([row] * 32, [prior] * 32, years[1:])
    row["locations"]["momentum"]["late_weights"] = -2e-6
    with pytest.raises(ValueError, match="READOUT_EARLY"):
        head.early_effect([row] * 32, [prior] * 32, years)


def test_early_first_moment_matches_pytorch_on_only_four_weight_rows():
    from torch.optim.adamw import _single_tensor_adamw

    job = run.early
    width = 128
    size = 8 * width + 8
    x = torch.linspace(-0.5, 0.5, size)
    theta, m, v, grad = x.clone(), 0.013 + 0.002 * x, 0.004 + x.square(), x.clone()
    initial = [z.clone() for z in (theta, m, v, grad)]
    native, masked = job.masked_vectors((theta, m, v, 80), grad, width)
    assert torch.equal(native[512:], masked[512:])
    assert (native[:512] != masked[:512]).all()
    cfg = job.w.OPT
    for pred, select in ((native, False), (masked, True)):
        inputs = [theta[:-8].view(8, -1).clone(), theta[-8:].clone()]
        mm = [m[:-8].view(8, -1).clone(), m[-8:].clone()]
        if select:
            mm[0][:4] = 0
        _single_tensor_adamw(
            inputs,
            [grad[:-8].view(8, -1).clone(), grad[-8:].clone()],
            mm,
            [v[:-8].view(8, -1).clone(), v[-8:].clone()],
            [],
            [torch.tensor(80.0), torch.tensor(80.0)],
            None,
            None,
            amsgrad=False,
            beta1=cfg["betas"][0],
            beta2=cfg["betas"][1],
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            eps=cfg["eps"],
            maximize=False,
            capturable=False,
            differentiable=False,
            has_complex=False,
        )
        assert torch.equal(
            pred, (torch.cat([t.flatten() for t in inputs]) - theta).double()
        )
    assert all(
        torch.equal(a, b) for a, b in zip(initial, (theta, m, v, grad), strict=True)
    )
    with pytest.raises(ValueError, match="EARLY_LAYOUT"):
        job.masked_vectors((theta, m, v, 79), grad, width)


def test_early_hit_probability_keeps_same_bar_and_excludes_unknown():
    job = run.early
    z = torch.zeros(7, 287, 4, dtype=torch.float64, requires_grad=True)
    clock = torch.ones(7, 288, dtype=torch.bool)
    clock[-1] = False
    t = torch.tensor([2, 3, 2, 12, 13, 6, 0]), torch.tensor([1, 2, 3, -1, 1, -1, -1])
    last = torch.tensor([1, -1, 1, 1, -1, 1, 1])
    values, n, hits = job.axes(z, t, clock, last)
    assert n.tolist() == [7, 3, 6, 1, 1, 1, 1, 6, 5, 5, 6, 6]
    assert hits.tolist() == [3, 2]
    base = job.baseline(np.array([x.item() * 256 for x in values]), n, hits)
    assert base["hit60"] == pytest.approx(1 - 0.25**11)
    assert base["hit10"] == pytest.approx(0.75)
    assert base["brier10"] == pytest.approx((2 * 0.25**2 + 4 * 0.75**2) / 6)
    assert base["observed_hit60"] == 0.6 and base["observed_up60"] == 0.5
    assert (
        base["p_up60"] == 0.5
        and base["conditional_separation60"] == base["separation60"] == 0.0
    )
    assert base["unique60"] == pytest.approx((1 - 0.25**11) * 2 / 3)
    gradient = torch.autograd.grad(values[-1], z)[0]
    assert gradient[2, 0, 0] > 0 and gradient[3, 0, 0] < 0 and not gradient[-1].any()


@pytest.mark.parametrize("year", [2022, 2023])
def test_early_eval_year_always_excludes_source_and_weights_by_support(year):
    job = run.early
    n = np.arange(50, 62)
    m = np.arange(52, 64)
    p = np.arange(24).reshape(2, 12).astype(float)
    q = 2 * p + 1
    counts = dict(eval2023=n * 8, other_years=m * 24)
    products = dict(eval2023=p * 8, other_years=q * 24)
    source = (n, p) if year == 2023 else (m, q)
    view = job.scopes(year, source[0], counts, products, source[1])
    u, v = (7, 24) if year == 2023 else (8, 23)
    assert view["eval2023"]["counts"] == (u * n).tolist()
    assert view["other_years"]["counts"] == (v * m).tolist()
    assert view["others"]["masked"] == job.rates(p[1] * u + q[1] * v, n * u + m * v)
    assert view["eval2023"]["native"] == job.rates(p[0], n)
    assert view["other_years"]["masked"] == job.rates(q[1], m)
    with pytest.raises(ValueError, match="EARLY_FINITE"):
        job.rates(p[0], np.zeros_like(n))


def test_early_native_and_masked_projections_against_full_vector():
    job, adam = run.early, run.adam
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(930)
        model = torch.nn.Module()
        model.shared = torch.nn.Linear(3, 4)
        model.readout = d.a.risk.SharedTimePassageReadout(4, torch.tensor([5, 2, 4, 1]))
        model.eval()
        with torch.no_grad():
            model.readout.weight.uniform_(-0.1, 0.1)
        opt = adam.w.optimizer(model)
        for k, v in model.named_parameters():
            opt.state[v] = dict(
                step=torch.tensor(80.0 if k.startswith("readout.") else 79.0),
                exp_avg=torch.randn_like(v) * 0.01,
                exp_avg_sq=torch.rand_like(v) * 0.002,
            )
        t = (
            torch.tensor([2, 3, 4, 5, 6, 2, 12, 13]),
            torch.tensor([1, 1, 2, 3, 2, 2, 1, 2]),
        )
        clock = torch.ones(8, 288, dtype=torch.bool)
        clock[-1, 4:6] = False
        z = model.readout(model.shared(torch.randn(8, 3)))
        values, n, _ = job.axes(z, t, clock, torch.ones(8))
        named, active = adam.groups(model, opt)
        matrix = job.gradients(values, named, active)
        proposals, norm = adam.proposals(active, matrix)
        state = adam.state_vectors(active, opt)
        src = adam.projections(
            state,
            proposals["native"],
            matrix[:5],
            matrix[:5].double() * 4,
            n[:5],
            n[:5] * 4,
        )
        prev = dict(before_clip=norm, cases=dict(native=src))
        full, change = job.proposal(active, state, matrix[0], prev)
        assert not change[16:].any() and change[:16].abs().sum() > 0
        actual = job.project(matrix.double(), full, change)
        masked = full.clone()
        masked[-40:] += change
        np.testing.assert_allclose(
            actual[1], (matrix.double() @ masked).numpy() * 256, rtol=1e-10, atol=1e-12
        )
        for key, x in src["all"]["own"]["adamw"].items():
            assert job.rates(actual[0], n)[key] == pytest.approx(x)
        assert all(v.grad is None for v in model.parameters())
