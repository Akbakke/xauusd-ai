"""CPU-only paired dropout, clipping and recovery for fresh-hour mechanics."""

import copy

import pytest
import torch

from gx1.audit import native_m5_first_passage_training_run_v1 as run
from gx1.audit import native_m5_post_hit_fresh_plan_v1 as plan
from gx1.audit import native_m5_post_hit_fresh_training_v1 as fresh
from gx1.audit import native_m5_post_hit_training_v1 as post
from tests.test_native_m5_passage_conditional_initial_v1 import Toy
from tests.test_native_m5_post_hit_training_v1 import synthetic
from tests.test_native_m5_post_hit_v1 import refs

w = post.w


@pytest.mark.parametrize("role", ["freshw", "freshc"])
def test_fresh_route_cannot_swap_roles_or_skip_preflight(role):
    assert run.FRESH == ("freshw", "freshc")
    assert tuple(run.ROLES[k] for k in run.FRESH) == tuple(run.boot.FRESH)
    path = str(run.side(run.ROLES[role], "PLAN"))
    ref = dict(path=path, sha256="1" * 64)
    prefix = run.PREFIX
    env = {
        prefix: "true",
        prefix + "_ROLE": role,
        prefix + "_PLAN_JSON": path,
        prefix + "_PLAN_SHA256": ref["sha256"],
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
        **{"GX1_TRAINER_" + k: str(v) for k, v in run.LIMITS.items()},
    }
    args = ["--plan-json", path, "--plan-sha256", ref["sha256"]]
    other = "freshc" if role == "freshw" else "freshw"
    for dry in (False, True):
        argv = args + (["--preflight"] if dry else [])
        run.route(ref, role, dry, argv, env)
        with pytest.raises(ValueError, match="EXACT_ROUTE"):
            run.route(ref, role, not dry, argv, env)
        with pytest.raises(ValueError, match="EXACT_ROUTE"):
            run.route(ref, other, dry, argv, {**env, prefix + "_ROLE": other})


def test_cold_requires_all_three_warm_checkpoints(monkeypatch, tmp_path):
    monkeypatch.setattr(plan.h, "EVIDENCE", tmp_path)
    root = tmp_path / run.boot.FRESH[0]
    root.mkdir()
    files = {}
    for name in fresh.FILES.values():
        (root / name).touch()
        files[name] = plan.h.file_ref(root / name)
    assert len(files) == 3
    trajectory = dict(post_hit_recipe=fresh.recipe())
    outputs = {k: dict(arrays=v) for k, v in files.items()}
    prior = dict(
        role="freshw",
        trajectory=trajectory,
        cursor=4,
        updates_per_arm=4,
        optimizer_updates=24,
        source_unchanged=True,
        full_epoch=False,
        replay_exact=False,
        outputs=outputs,
    )
    assert plan.cold_inputs(prior, trajectory) == files
    for defect in (
        dict(role="freshc"),
        dict(optimizer_updates=12),
        dict(trajectory={}),
        dict(outputs={}),
        dict(source_unchanged=False),
    ):
        with pytest.raises(ValueError, match="FRESH_WARM_RECEIPT"):
            plan.cold_inputs(dict(prior, **defect), trajectory)


class Sequence(Toy):
    width = 11

    def forward(self, x):
        out, hidden = super().forward(x)
        return out, hidden[:, None].expand(-1, 5, -1)


def initial():
    model = Sequence(True)
    model.shared = torch.nn.Sequential(model.shared, torch.nn.Dropout(0.25))
    post.task.attach(model, refs())
    return model.eval()


def test_large_fresh_gradient_cannot_rescale_the_original_adam_step():
    old = initial()
    old_opt = w.optimizer(old)
    models, opts = fresh.branch(copy.deepcopy(old), torch.tensor([3, 1]))
    model, opt = models["sequence"], opts["sequence"]
    for m in (old, model):
        for p in (m.readout.weight, m.readout.bias):
            p.grad = torch.full_like(p, 0.25)
    with pytest.raises(ValueError, match="FRESH_GRADS"):
        w.apply_step(model, opt, 1, separate_fresh=True)
    assert not opt.state
    for p in model.readout.fresh.parameters():
        p.grad = torch.full_like(p, 1000.0)
    expected = w.apply_step(old, old_opt, 1)
    got = w.apply_step(model, opt, 1, separate_fresh=True)
    assert got["fresh_norm_before_clip"] > 1000
    assert got["fresh_active"] == got["fresh_changed"] == 2
    assert {k: got[k] for k in expected} == expected
    for a, b in (
        (old.readout.weight, model.readout.weight),
        (old.readout.bias, model.readout.bias),
    ):
        assert torch.equal(a, b)
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(old_opt.state[a][key], opt.state[b][key])
    moments = torch.cat(
        [opt.state[p]["exp_avg"].flatten() for p in model.readout.fresh.parameters()]
    )
    assert moments.norm().item() == pytest.approx(
        (1 - w.OPT["betas"][0]) * w.CLIP, rel=1e-5
    )


def test_exact_dropout_control_and_cold_replay(monkeypatch):
    torch.manual_seed(1284)
    batches = w.batches

    def cpu(provider, pack, target, clock, index, device, **kwargs):
        return batches(provider, pack, target, clock, index, "cpu", **kwargs)

    monkeypatch.setattr(w, "batches", cpu)
    model = initial()
    old = {"sequence": model}, {"sequence": w.optimizer(model)}
    counts = torch.tensor([3, 1])
    start = torch.get_rng_state()
    warm = fresh.branch(copy.deepcopy(model), counts)
    assert torch.equal(start, torch.get_rng_state())
    tr = dict(post_hit_recipe=fresh.recipe())
    prior = dict(post_hit_recipe=post.recipe())
    history = []
    for cursor, n in enumerate((33, 33, 33, 28), 1):
        provider, pack, y, clock = synthetic(n, cursor)
        del pack["values"]
        side = torch.arange(n) % 3 - 1
        data = provider, pack, (*y, side), clock
        start = torch.get_rng_state()
        control = post.update(*old, (provider, pack, y, clock), cursor, 0, n)
        after = torch.get_rng_state()
        legacy = w.digest(w.snapshot(*old, cursor, prior))
        torch.set_rng_state(start)
        row = fresh.update(*warm, data, cursor, 0, n)
        assert torch.equal(after, torch.get_rng_state())
        for k in ("arms", "losses"):
            assert row[k]["control_sequence"] == control[k]["sequence"]
        assert row["fresh_support"] == torch.bincount(side + 1).tolist()
        heads = row["fresh"]
        assert heads["control_sequence"]["hidden_norm"] == 0
        assert (heads["sequence"]["hidden_norm"] > 0) == (cursor > 1)
        if cursor == 3:
            assert heads["sequence"]["contact"]["shared"] > 0
        state = w.snapshot(*warm, cursor, tr)
        assert fresh.legacy_digest(state, prior) == legacy
        a, b = warm[0].values()
        assert torch.equal(a.shared[0].weight, b.shared[0].weight) == (cursor == 1)
        if cursor == 2:
            saved = state
        if cursor > 2:
            history.append((data, cursor, n, row))
    final = w.digest(state)
    cold = fresh.branch(initial(), counts)
    sha = w.digest(saved)
    for key in (
        "rng_cpu",
        "sequence_model_readout__fresh__weight",
        "control_sequence_adam_0_exp_avg",
    ):
        bad = dict(saved)
        bad[key] = saved[key].copy()
        bad[key].flat[0] = 0 if bad[key].flat[0] else 1
        with pytest.raises(ValueError, match="CHECKPOINT_IDENTITY"):
            w.restore(*cold, bad, 2, tr, sha)
    w.restore(*cold, saved, 2, tr, sha)
    for data, cursor, n, row in history:
        assert fresh.update(*cold, data, cursor, 0, n) == row
    assert w.digest(w.snapshot(*cold, 4, tr)) == final
