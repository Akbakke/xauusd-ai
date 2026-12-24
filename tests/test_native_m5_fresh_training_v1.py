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
        "h1touchw",
        "h1touchc",
        "h1touch23r",
        "h1touch24r",
        "h1t75w",
        "h1t75c",
        "h1t7523r",
        "h1t7524r",
        "h1t75eqw",
        "h1t75eqc",
        "h1t75eq23r",
        "h1t75eq24r",
        "h1t75fw",
        "h1t75fc",
        "h1t75f23r",
        "h1t75f24r",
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
    assert run.H1_TOUCH == ("h1touchw", "h1touchc")
    assert run.H1_TOUCH_FIT == ("h1touch23r", "h1touch24r")
    assert (
        [run.ROLES[k] for k in run.H1_TOUCH + run.H1_TOUCH_FIT]
        == list(run.boot.H1_TOUCH) + list(run.boot.H1_TOUCH_FIT)
        == [
            f"M5_FIRST_PASSAGE_H1TOUCH{k}_20261224_001"
            for k in ("W", "C", "23R", "24R")
        ]
    )
    assert run.H1_T75 == ("h1t75w", "h1t75c")
    assert run.H1_T75_FIT == ("h1t7523r", "h1t7524r")
    assert (
        [run.ROLES[k] for k in run.H1_T75 + run.H1_T75_FIT]
        == list(run.boot.H1_T75) + list(run.boot.H1_T75_FIT)
        == [
            f"M5_FIRST_PASSAGE_H1T75{k}_20261224_001"
            for k in ("W", "C", "23R", "24R")
        ]
    )
    assert run.H1_T75_EQUAL == ("h1t75eqw", "h1t75eqc")
    assert run.H1_T75_EQUAL_FIT == ("h1t75eq23r", "h1t75eq24r")
    assert (
        [run.ROLES[k] for k in run.H1_T75_EQUAL + run.H1_T75_EQUAL_FIT]
        == list(run.boot.H1_T75_EQUAL) + list(run.boot.H1_T75_EQUAL_FIT)
        == [
            f"M5_FIRST_PASSAGE_H1T75EQ{k}_20261224_001"
            for k in ("W", "C", "23R", "24R")
        ]
    )
    assert run.H1_T75_FIRST == ("h1t75fw", "h1t75fc")
    assert run.H1_T75_FIRST_FIT == ("h1t75f23r", "h1t75f24r")
    assert (
        [run.ROLES[k] for k in run.H1_T75_FIRST + run.H1_T75_FIRST_FIT]
        == list(run.boot.H1_T75_FIRST) + list(run.boot.H1_T75_FIRST_FIT)
        == [
            f"M5_FIRST_PASSAGE_H1T75F{k}_20261224_001"
            for k in ("W", "C", "23R", "24R")
        ]
    )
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
        for g in (
            run.FRESH,
            run.H1_FRESH,
            run.FRESH_FIT,
            run.H1_FRESH_FIT,
            run.H1_TOUCH,
            run.H1_TOUCH_FIT,
            run.H1_T75,
            run.H1_T75_FIT,
            run.H1_T75_EQUAL,
            run.H1_T75_EQUAL_FIT,
            run.H1_T75_FIRST,
            run.H1_T75_FIRST_FIT,
        )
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


@pytest.mark.parametrize(
    "cold, warm, other",
    [
        ("freshc", "freshw", "h1freshw"),
        ("h1freshc", "h1freshw", "freshw"),
        ("h1touchc", "h1touchw", "h1freshw"),
        ("h1t75c", "h1t75w", "h1touchw"),
        ("h1t75eqc", "h1t75eqw", "h1t75w"),
        ("h1t75fc", "h1t75fw", "h1freshw"),
    ],
)
def test_cold_requires_all_three_warm_checkpoints(
    monkeypatch, tmp_path, cold, warm, other
):
    from gx1.audit import native_m5_post_hit_h1_initial_v1 as h1
    from gx1.audit import native_m5_post_hit_h1_t75_equal_initial_v1 as equal
    from gx1.audit import native_m5_post_hit_h1_t75_first_initial_v1 as first
    from gx1.audit import native_m5_post_hit_h1_t75_initial_v1 as t75
    from gx1.audit import native_m5_post_hit_h1_touch_initial_v1 as touch

    monkeypatch.setattr(plan.h, "EVIDENCE", tmp_path)
    plans = dict(
        freshw=str(plan.initial.PLAN),
        h1freshw=str(h1.PLAN),
        h1touchw=str(touch.PLAN),
        h1t75w=str(t75.PLAN),
        h1t75eqw=str(equal.PLAN),
        h1t75fw=str(first.PLAN),
    )
    root = tmp_path / run.ROLES[warm]
    root.mkdir()
    files = {}
    for name in fresh.FILES.values():
        (root / name).touch()
        files[name] = plan.h.file_ref(root / name)
    assert len(files) == 3
    trajectory = dict(
        post_hit_recipe=fresh.recipe(touch=warm in ("h1touchw", "h1t75w", "h1t75eqw")),
        initial_plan=plans[warm],
    )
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


@pytest.mark.parametrize("touch", [False, True], ids=["first", "touch"])
def test_single_epoch_keeps_the_rehearsed_method(touch):
    warm, fit = fresh.recipe(touch=touch), fresh.recipe(True, touch=touch)
    assert warm.keys() == fit.keys()
    assert {k for k in fit if warm[k] != fit[k]} == {
        "role",
        "full_epoch",
        "order",
        "checks",
        "checkpoint_after",
        "checkpoint_unit",
    }
    assert warm["role"] == ("touch_mechanics" if touch else "fresh_mechanics")
    assert fit["full_epoch"] and fit["role"] == (
        "touch_epoch" if touch else "fresh_epoch"
    )
    if touch:
        assert fit["fresh"] == "FreshTouch" and "touch_brier" in fit["change"]
    assert fit["checkpoint_unit"] == "year"
    assert not any(fit[k] for k in ("DEV", "TEST"))


@pytest.mark.parametrize(
    "role, cuts, budget",
    [
        ("fresh23r", (2022, 2023), 830),
        ("fresh24r", (2024,), 831),
        ("h1fresh23r", (2022, 2023), 830),
        ("h1fresh24r", (2024,), 831),
        ("h1touch23r", (2022, 2023), 830),
        ("h1touch24r", (2024,), 831),
        ("h1t7523r", (2022, 2023), 830),
        ("h1t7524r", (2024,), 831),
        ("h1t75eq23r", (2022, 2023), 830),
        ("h1t75eq24r", (2024,), 831),
        ("h1t75f23r", (2022, 2023), 830),
        ("h1t75f24r", (2024,), 831),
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
        post_hit_recipe=fresh.recipe(
            True, touch=role in run.H1_TOUCH_FIT + run.H1_T75_FIT + run.H1_T75_EQUAL_FIT
        ),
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
    if role in run.H1_T75_EQUAL_FIT:
        with pytest.raises(ValueError, match="FRESH_ROLE"):
            fresh.measure(cfg, {})
        cfg["equal_start"] = True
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


@pytest.mark.parametrize(
    "variant, tag, roles, other",
    [
        ("h1", "h1", run.H1_FRESH, "m5"),
        ("touch", "h1_touch", run.H1_TOUCH, "h1"),
        ("t75", "h1_t75", run.H1_T75, "h1_touch"),
        ("equal", "h1_t75_equal", run.H1_T75_EQUAL, "h1_t75"),
        ("first", "h1_t75_first", run.H1_T75_FIRST, "h1"),
    ],
)
def test_h1_fit_requires_its_own_initial_and_exact_rehearsal(
    monkeypatch, variant, tag, roles, other
):
    touch = variant in ("touch", "t75", "equal")
    initial = dict(plan=tag + "_plan", result=tag + "_start")
    goal = dict(evidence={"post_hit_" + tag + "_initial": initial})
    base = dict(initial_sha256={}, inputs={"fresh": "h1_labels"})
    start = dict(arms={k: dict(fresh_sha256=k) for k in fresh.FILES})
    tr = dict(
        initial_result=initial["result"],
        initial_plan=initial["plan"],
        initial_sha256={},
        fresh_sha256={k: k for k in fresh.FILES},
        post_hit_recipe=fresh.recipe(touch=touch),
    )

    def receipt(policy, goal, role, refs):
        assert role in roles
        cold = role == roles[1]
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
            dict(
                previous_result=parent, inputs=base["inputs"], equal_start=variant == "equal"
            ),
            out,
            "cold" if cold else "warm",
        )

    monkeypatch.setattr(plan, "receipt", receipt)
    args = {}, goal, base, start, []
    options = {variant: True}
    fit = fresh.recipe(True, touch=touch)
    assert plan.require_mechanics(*args, fit, **options) == "cold"
    with pytest.raises(ValueError, match="FRESH_REHEARSAL"):
        plan.require_mechanics(*args, fresh.recipe(True, touch=not touch), **options)
    if variant in ("t75", "equal", "first"):
        with pytest.raises(ValueError, match="FRESH_ROLE"):
            plan.require_mechanics(*args, fit, touch=True, **options)
    for key, suffix in (("initial_plan", "_plan"), ("initial_result", "_start")):
        tr[key] = other + suffix
        with pytest.raises(ValueError, match="FRESH_REHEARSAL"):
            plan.require_mechanics(*args, fit, **options)
        tr[key] = tag + suffix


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


def test_t75_first_uses_only_ordered_support_and_earlier_conditional_odds():
    for role in run.H1_T75_FIRST + run.H1_T75_FIRST_FIT:
        assert fresh.group(role) == (
            "h1_t75_first", run.H1_T75_FIRST, run.H1_T75_FIRST_FIT
        )
    side = torch.tensor([-1, 0, 1, 0, -1, 0])
    masked, down, up = fresh.initial._support(side.numpy())
    assert (masked, down, up) == (2, 3, 1)
    counts = fresh.initial.start_counts(dict(masked=masked, down=down, up=up))
    models, _ = fresh.branch(initial(), torch.tensor(counts))
    for model in models.values():
        head = model.readout.fresh
        assert isinstance(head, fresh.fresh.FreshFirst)
        logits = head(torch.zeros(len(side), model.width), shared=True)
        assert logits.shape == side.shape
        assert torch.allclose(logits.sigmoid(), torch.full_like(logits, 0.25))
        loss = fresh.initial._loss(logits, side)
        (grad,) = torch.autograd.grad(loss, logits)
        assert torch.allclose(grad, torch.tensor([0, 0.25, -0.75, 0.25, 0, 0.25]) / 256)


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


@pytest.mark.parametrize("touch", [False, True], ids=["first", "touch"])
def test_exact_dropout_control_and_cold_replay(monkeypatch, touch):
    torch.manual_seed(1284)
    batches = w.batches

    def cpu(provider, pack, target, clock, index, device, **kwargs):
        return batches(provider, pack, target, clock, index, "cpu", **kwargs)

    monkeypatch.setattr(w, "batches", cpu)
    model = initial()
    old = {"sequence": model}, {"sequence": w.optimizer(model)}
    counts = torch.tensor([[3, 1], [2, 2]] if touch else [3, 1])
    start = torch.get_rng_state()
    warm = fresh.branch(copy.deepcopy(model), counts)
    assert torch.equal(start, torch.get_rng_state())
    with pytest.raises(ValueError, match="FRESH_PAIR"):
        w.manifest(*warm, 0, dict(post_hit_recipe=fresh.recipe(touch=not touch)))
    tr = dict(post_hit_recipe=fresh.recipe(touch=touch))
    prior = dict(post_hit_recipe=post.recipe())
    history = []
    for cursor, n in enumerate((33, 33, 33, 28), 1):
        provider, pack, y, clock = synthetic(n, cursor)
        del pack["values"]
        if touch:
            labels = torch.tensor(
                [[-1, -1], [0, 0], [1, 0], [0, 1], [1, 1]], dtype=torch.int8
            )
            codes = torch.tensor([0, 1, 2, 2, 3, 4, 4])[torch.arange(n) % 7]
            side = labels[codes]
        else:
            codes = torch.arange(n) % 3
            side = codes - 1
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
        assert row["fresh_support"] == torch.bincount(codes).tolist()
        heads = row["fresh"]
        if touch and cursor == 1:
            error = side[codes > 0] - torch.tensor([0.25, 0.5])
            assert heads["sequence"]["loss"] == pytest.approx(
                error.square().sum().item() / 512
            )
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

    epoch = dict(post_hit_recipe=fresh.recipe(True, touch=touch))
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
