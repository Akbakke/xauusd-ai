"""Synthetic paired controls, exact recovery and one chronological TRAIN epoch."""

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


@pytest.mark.parametrize(
    "role",
    [
        "freshw",
        "freshc",
        "fresh23r",
        "fresh24r",
        "h1freshw",
        "h1freshc",
        "h1fresh23r",
        "h1fresh24r",
    ],
)
def test_fresh_route_cannot_swap_roles_or_skip_preflight(role):
    assert run.FRESH == ("freshw", "freshc")
    assert run.H1_FRESH == ("h1freshw", "h1freshc")
    assert (
        [run.ROLES[k] for k in run.H1_FRESH]
        == list(run.boot.H1_FRESH)
        == [
            "M5_FIRST_PASSAGE_H1FRESHW_20261223_001",
            "M5_FIRST_PASSAGE_H1FRESHC_20261223_001",
        ]
    )
    assert tuple(run.ROLES[k] for k in run.FRESH) == tuple(run.boot.FRESH)
    assert run.FRESH_FIT == ("fresh23r", "fresh24r")
    assert run.H1_FRESH_FIT == ("h1fresh23r", "h1fresh24r")
    assert (
        [run.ROLES[k] for k in run.H1_FRESH_FIT]
        == list(run.boot.H1_FRESH_FIT)
        == [
            "M5_FIRST_PASSAGE_H1FRESH23R_20261223_001",
            "M5_FIRST_PASSAGE_H1FRESH24R_20261223_001",
        ]
    )
    assert tuple(run.ROLES[k] for k in run.FRESH_FIT) == tuple(run.boot.FRESH_FIT)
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
        **{"GX1_TRAINER_" + k: str(v) for k, v in run.limits(role).items()},
    }
    args = ["--plan-json", path, "--plan-sha256", ref["sha256"]]
    roles = next(
        g
        for g in (run.FRESH, run.H1_FRESH, run.FRESH_FIT, run.H1_FRESH_FIT)
        if role in g
    )
    other = roles[1 - roles.index(role)]
    for dry in (False, True):
        argv = args + (["--preflight"] if dry else [])
        run.route(ref, role, dry, argv, env)
        with pytest.raises(ValueError, match="EXACT_ROUTE"):
            run.route(ref, role, not dry, argv, env)
        with pytest.raises(ValueError, match="EXACT_ROUTE"):
            run.route(ref, other, dry, argv, {**env, prefix + "_ROLE": other})


@pytest.mark.parametrize("cold", ["freshc", "h1freshc"])
def test_cold_requires_all_three_warm_checkpoints(monkeypatch, tmp_path, cold):
    from gx1.audit import native_m5_post_hit_h1_initial_v1 as h1

    monkeypatch.setattr(plan.h, "EVIDENCE", tmp_path)
    warm, other = (
        ("h1freshw", "freshw") if cold == "h1freshc" else ("freshw", "h1freshw")
    )
    plans = dict(freshw=str(plan.initial.PLAN), h1freshw=str(h1.PLAN))
    root = tmp_path / run.ROLES[warm]
    root.mkdir()
    files = {}
    for name in fresh.FILES.values():
        (root / name).touch()
        files[name] = plan.h.file_ref(root / name)
    assert len(files) == 3
    trajectory = dict(post_hit_recipe=fresh.recipe(), initial_plan=plans[warm])
    outputs = {k: dict(arrays=v) for k, v in files.items()}
    prior = dict(
        role=warm,
        trajectory=trajectory,
        cursor=4,
        updates_per_arm=4,
        optimizer_updates=24,
        source_unchanged=True,
        full_epoch=False,
        replay_exact=False,
        outputs=outputs,
    )
    assert plan.cold_inputs(prior, trajectory, role=cold) == files
    for defect in (
        dict(role=cold),
        dict(role=other),
        dict(trajectory=dict(trajectory, initial_plan=plans[other])),
        dict(optimizer_updates=12),
        dict(outputs={}),
        dict(source_unchanged=False),
    ):
        with pytest.raises(ValueError, match="FRESH_WARM_RECEIPT"):
            plan.cold_inputs(dict(prior, **defect), trajectory, role=cold)

    # Same role, trajectory, filename and digest, but the wrong WARM directory.
    name = next(iter(files))
    wrong = tmp_path / run.ROLES[other] / name
    wrong.parent.mkdir()
    wrong.touch()
    outputs[name] = dict(arrays=plan.h.file_ref(wrong))
    with pytest.raises(ValueError, match="REF_CANONICAL_PATH"):
        plan.cold_inputs(prior, trajectory, role=cold)


def test_single_epoch_keeps_the_rehearsed_method():
    warm, fit = fresh.recipe(), fresh.recipe(True)
    assert warm.keys() == fit.keys()
    assert {k for k in fit if warm[k] != fit[k]} == {
        "role",
        "full_epoch",
        "order",
        "checks",
        "checkpoint_after",
        "checkpoint_unit",
    }
    assert fit["full_epoch"] and fit["role"] == "fresh_epoch"
    assert fit["checkpoint_unit"] == "year"
    assert not any(fit[k] for k in ("DEV", "TEST"))


@pytest.mark.parametrize(
    "role, cuts, budget",
    [
        ("fresh23r", (2022, 2023), 830),
        ("fresh24r", (2024,), 831),
        ("h1fresh23r", (2022, 2023), 830),
        ("h1fresh24r", (2024,), 831),
    ],
)
def test_single_epoch_has_exact_fold_inputs_and_boundaries(role, cuts, budget):
    from tests.test_native_m5_post_hit_prefix_training_v1 import schedule
    from tests.test_native_m5_post_hit_ten_training_v1 import schedule as decade

    keys = tuple(f"{cut}_recent" for cut in cuts)
    assert set(fresh.EPOCHS) == set(run.FRESH_FIT)
    assert fresh.FIT_EPOCHS[role] == keys and fresh.BUDGET[role] == budget
    schedules = {
        "2022_recent": schedule(),
        "2023_recent": decade()[6:8],
        "2024_recent": decade()[6:9],
    }
    all_inputs = dict.fromkeys(
        ("archive", "fresh", "2021", "2022", "2023", *schedules, *fresh.FILES.values())
    )
    base = dict(inputs=all_inputs, schedules=schedules)
    years, inputs, outputs = plan.fit_files(role, base)
    assert years == list(range(2021, max(cuts)))
    assert set(inputs) == {"archive", "fresh", *keys, *map(str, years)}
    assert outputs == [
        f"FRESH_{cut}_{year}.npz" for cut in cuts for year in range(2021, cut)
    ]
    assert (
        sum(
            len(plan.fold.visits(schedules[key], True, cut=cut))
            for key, cut in zip(keys, cuts, strict=True)
        )
        == budget
    )
    with pytest.raises(ValueError, match="FRESH_CHECKPOINT_YEAR"):
        fresh.checkpoint(keys[-1], cuts[-1])
    tr = dict(
        post_hit_recipe=fresh.recipe(True),
        initial_sha256={},
        visits=keys,
        controls=keys,
    )
    cfg = dict(
        role=role,
        trajectory=tr,
        full_epoch=True,
        updates_per_arm=budget,
        initial_sha256={},
    )
    for defect in (
        dict(full_epoch=False),
        dict(updates_per_arm=budget + 1),
        dict(trajectory=dict(tr, controls=())),
    ):
        with pytest.raises(ValueError, match="FRESH_ROLE"):
            fresh.measure(dict(cfg, **defect), {})
    schedules[keys[-1]][-1]["batches"] += 1
    with pytest.raises(ValueError, match="FRESH_FIT_FILES"):
        plan.fit_files(role, base)


def test_h1_fit_requires_its_own_initial_and_exact_rehearsal(monkeypatch):
    initial = dict(plan="h1_plan", result="h1_start")
    goal = dict(evidence=dict(post_hit_h1_initial=initial))
    base = dict(initial_sha256={}, inputs={"fresh": "h1_labels"})
    start = dict(arms={k: dict(fresh_sha256=k) for k in fresh.FILES})
    tr = dict(
        initial_result=initial["result"],
        initial_plan=initial["plan"],
        initial_sha256={},
        fresh_sha256={k: k for k in fresh.FILES},
        post_hit_recipe=fresh.recipe(),
    )

    def receipt(policy, goal, role, refs):
        assert role in ("h1freshw", "h1freshc")
        cold = role == "h1freshc"
        parent = "warm" if cold else initial["result"]
        state = dict(checkpoint_sha256="two", final_sha256="four", cursor=4)
        fold = dict(state, steps=[3, 4] if cold else [1, 2, 3, 4])
        out = dict(
            state,
            trajectory=tr,
            optimizer_updates=12 if cold else 24,
            full_epoch=False,
            replay_exact=cold,
            folds=dict.fromkeys(fresh.FILES, fold),
        )
        return (
            dict(previous_result=parent, inputs=base["inputs"]),
            out,
            "cold" if cold else "warm",
        )

    monkeypatch.setattr(plan, "receipt", receipt)
    args = {}, goal, base, start, [], fresh.recipe(True)
    assert plan.require_mechanics(*args, h1=True) == "cold"
    tr["initial_plan"] = "m5_plan"
    with pytest.raises(ValueError, match="FRESH_REHEARSAL"):
        plan.require_mechanics(*args, h1=True)


def test_epoch_reference_requires_the_correct_year_and_final_checkpoint():
    first, last = "a" * 64, "b" * 64
    ref = dict(
        role="f23r",
        full_epoch=True,
        annual_sha256={"2021": first, "2022": last},
        final_sha256=last,
        checkpoint_sha256=last,
    )
    assert fresh.annual_digest(ref, 2021) == first
    assert fresh.annual_digest(ref, 2022) == last
    for defect in (
        dict(full_epoch=False),
        dict(role="f23w"),
        dict(final_sha256=first),
        dict(checkpoint_sha256=first),
    ):
        with pytest.raises(ValueError, match="FRESH_ANNUAL_"):
            fresh.annual_digest(dict(ref, **defect), 2022)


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
        meta = dict(
            visit=[cursor, 1, 2021, 0, n],
            support_by_loss=plan.fold.epoch.support(y, clock, 0, n),
        )
        step = dict(row, **meta)
        fresh.check_step(step, dict(control, **meta))
        with pytest.raises(ValueError, match="FRESH_HISTORICAL_STEP"):
            fresh.check_step(step, dict(control, **meta, cursor=cursor + 1))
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

    epoch = dict(post_hit_recipe=fresh.recipe(True))
    prior_epoch = dict(post_hit_recipe=plan.fold.recipe(True, cut=2022))
    control_sha = w.digest(w.snapshot(*old, 4, prior_epoch))
    ref = dict(
        role="f22r",
        full_epoch=True,
        trajectory=prior_epoch,
        final_sha256=control_sha,
        checkpoint_sha256=control_sha,
    )
    annual = fresh.snapshot(*warm, 4, epoch, ref, year=2021)
    assert fresh.legacy_digest(annual, prior_epoch) == control_sha
    assert w.digest(annual) != final
    with pytest.raises(ValueError, match="FRESH_HISTORICAL_STATE"):
        fresh.snapshot(
            *warm,
            4,
            epoch,
            dict(ref, final_sha256=legacy, checkpoint_sha256=legacy),
            year=2021,
        )
    cold = fresh.branch(initial(), counts)
    sha = w.digest(saved)
    with pytest.raises(ValueError, match="CHECKPOINT_IDENTITY"):
        w.restore(*cold, saved, 2, epoch, sha)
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
