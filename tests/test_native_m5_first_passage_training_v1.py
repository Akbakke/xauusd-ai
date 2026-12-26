"""Synthetic state, update, replay and protected shell tests. No GX1 payloads."""

import copy
import hashlib
import subprocess
import pytest
import torch
from gx1.audit import native_m5_first_passage_training_run_v1 as r

w = r.work


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Dropout(0.1))
        self.readout = torch.nn.Linear(3, 2)
        torch.nn.init.zeros_(self.readout.weight)
        torch.nn.init.zeros_(self.readout.bias)
        self.exit_x = torch.nn.Linear(3, 3)


def make():
    models = {k: Toy() for k in w.ARMS}
    return models, {k: w.optimizer(m) for k, m in models.items()}


def step(pair, i):
    models, opts = pair
    for k, m in models.items():
        y = m.readout(m.shared(torch.arange(12, dtype=torch.float32).view(4, 3)))
        (y - 1).square().mean().backward()
        out = w.apply_step(m, opts[k], i)
        assert (out["shared_changed"] > 0) == (i > 1)


def test_toy_exact_replay_and_exit_exclusion():
    torch.manual_seed(123)
    pair = make()
    old = pair[0]["compact"].exit_x.weight.detach().clone()
    for i in [1, 2]:
        step(pair, i)
    saved = w.snapshot(*pair, 2, {"v": "A"})
    sha = w.digest(saved)
    for i in [3, 4]:
        step(pair, i)
    expected = w.digest(w.snapshot(*pair, 4, {"v": "A"}))
    restored = make()
    w.restore(*restored, saved, 2, {"v": "A"}, sha)
    for i in [3, 4]:
        step(restored, i)
    assert w.digest(w.snapshot(*restored, 4, {"v": "A"})) == expected
    assert torch.equal(old, restored[0]["compact"].exit_x.weight)
    for cursor, contract in [(1, {"v": "A"}), (2, {"v": "B"})]:
        with pytest.raises(ValueError, match="CHECKPOINT_IDENTITY"):
            w.restore(*make(), saved, cursor, contract, sha)
    for key in ("rng_cpu", "compact_adam_0_exp_avg", "sequence_model_readout__weight"):
        bad = copy.deepcopy(saved)
        bad[key].flat[0] += 1
        with pytest.raises(ValueError, match="CHECKPOINT_IDENTITY"):
            w.restore(*make(), bad, 2, {"v": "A"}, sha)


@pytest.mark.parametrize("field", ["before", "after", "steps", "final_sha256"])
def test_reject_partial_match(field):
    baseline = dict(steps=[1, 2, 3, 4], before=0, after=1, final_sha256="a" * 64)
    replay = dict(baseline, steps=[3, 4])
    w.require_replay(replay, baseline)
    replay[field] = None
    with pytest.raises(ValueError, match="REPLAY_DIVERGED"):
        w.require_replay(replay, baseline)


def test_nonfinite_gradient():
    m = Toy()
    opt = w.optimizer(m)
    m.readout.bias.grad = torch.full_like(m.readout.bias, float("nan"))
    with pytest.raises(ValueError, match="NONFINITE_GRADIENT"):
        w.apply_step(m, opt, 1)
    assert not opt.state


@pytest.mark.parametrize("role", list(r.ROLES))
def test_shell_pins(role, tmp_path):
    script = (r.h.REPO / "scripts/gx1_capped_run.sh").read_text()
    start = script.index("matches_bound_m5_first_hit_training()")
    text = script[
        start : script.index("# END GX1 FIRST HIT TRAINING ROUTE", start)
    ].replace(str(r.h.EVIDENCE), str(tmp_path))
    fn = tmp_path / (r.ROLES[role] + "_PLAN.json")
    fn.write_bytes(b"abc")
    sha = hashlib.sha256(fn.read_bytes()).hexdigest()
    shell = (
        text
        + """
REPO_ROOT="$PWD"; CANONICAL_TRAINER_PYTHON=python
JOB_CLASS=trainer; MEM=20G; SWAP=512M; ATTENDED_SMOKE=false; CUDA_PRODUCER_GUARD=false
configure_m5_first_hit_training "$@"
echo "$NATIVE_M5_FIRST_HIT_OPPORTUNITY_ROLE" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_LIMIT_W" "$TRAINER_GPU_MAX_POWER_DRAW_W"
"""
    )
    args = ["python", "-m", r.__name__, "--plan-json", str(fn), "--plan-sha256", sha]

    def run(args):
        return subprocess.run(
            ["bash", "-c", shell, "bash", *args], capture_output=True, text=True
        )

    for call in (args, args + ["--preflight"]):
        ret = run(call)
        bounds = "3630 3600" if role in ("tresume", "f22r", "s22r", "hys", "hymr", "mxend", "mxlong", "mxtwo", "mxmr", "mxhd", "mxscore", "fxorig", "fxcompact", "fxlong", "fxmtf", "fxmarket", "fxmr", "fxhd", "fxr", "fxraw", "fxmrplus", "fxhdplus", "fxrplus", "fxprobe", "fxscore", *r.boot.VOL) else "21630 21600" if role in ("pepoch", "tepoch", "h22r", "f23r", "h23r", "h23s", "f24r", "h24r", "s23r", "s24r", "fresh23r", "fresh24r", "h1fresh23r", "h1fresh24r", "h1touch23r", "h1touch24r", "h1t7523r", "h1t7524r", "h1t75eq23r", "h1t75eq24r", "h1t75f23r", "h1t75f24r") else "900 870"
        assert ret.returncode == 0 and ret.stdout.strip() == f"{role} {bounds} 200 210"
    if role in ("fxaudit", "fxinit", "fxprobe"):
        old = dict(fxaudit=r.boot.FAIR_AUDIT_STOP, fxinit=r.boot.FAIR_INIT_STOP,
                   fxprobe=r.boot.FAIR_PROBE_STOP)[role]
        prior = tmp_path / (old + "_PLAN.json")
        prior.write_bytes(fn.read_bytes())
        assert run([*args[:4], str(prior), *args[5:]]).returncode == 75
    if role == "h1cal":
        for name in (r.boot.H1CAL_001, r.boot.H1CAL_002, r.boot.H1CAL_003):
            prior = tmp_path / (name + "_PLAN.json")
            prior.write_bytes(fn.read_bytes())
            assert run([*args[:4], str(prior), *args[5:]]).returncode == 75
    assert run(args + ["--other"]).returncode == 75
    assert run(args[:-1] + ["a" * 64]).returncode == 75
    (tmp_path / r.ROLES[role]).mkdir()
    assert run(args).returncode == 75


@pytest.mark.parametrize("role", list(r.ROLES))
def test_binding(role):
    name = r.ROLES[role]
    key = name.lower()
    b = {"path": str(r.side(name, "PLAN")), "sha256": "a" * 64}
    plan = dict(name=name, role=role, previous_terminal={"path": "x"}, full_epoch=role in ("fxorig", "fxcompact", "fxlong", "fxmtf", "fxmarket","mxend", "mxlong", "mxtwo","hys","pepoch","tepoch","tresume","f22r","h22r","f23r","h23r","h23s","f24r","h24r","s22r","s23r","s24r","fresh23r","fresh24r","h1fresh23r","h1fresh24r","h1touch23r","h1touch24r","h1t7523r","h1t7524r","h1t75eq23r","h1t75eq24r","h1t75f23r","h1t75f24r"))
    lane = dict(
        plan=b,
        state="ACTIVE",
        remaining_invocations=1,
        relaunch_allowed=False,
        execution_authorized=True,
        training_authorized=role not in ("hyinit", "hyfixed", "hyreport", "mxinit", "mxscore", "fxaudit", "fxinit", "fxprobe", "fxscore", *r.boot.VOL),
        research_fit_authorized=role in ("fxorig", "fxcompact", "fxzero", "fxpool", "fxlong", "fxmtf", "fxmr", "fxhd", "fxr", "fxraw", "fxsplus", "fxzplus", "fxmrplus", "fxhdplus", "fxrplus", "fxmarket", "mxend", "mxpool", "mxlong", "mxtwo", "mxmr", "mxhd", "mxgate", "mxbias", "hyt1", "hys0", "hys", "hymr", "hyhydra", "hyr", "hyconst", "hyregime", "scientific", "extension", "mfit", "pepoch", "pcontrast", "presid", "drpilot", "tspilot", "tepoch", "tresume", "f22r", "f22pc", "f23pc", "f24pc", "hread", "sread", "oread", "diread", "difit", "mread", "rread", "h1read", "h1cal", "iread", "rfit", "h22r", "f23r", "h23r", "h23s", "f24r", "h24r", "s23r", "s24r", "s22r", "fresh23r", "fresh24r", "h1fresh23r", "h1fresh24r", "h1touch23r", "h1touch24r", "h1t7523r", "h1t7524r", "h1t75eq23r", "h1t75eq24r", "h1t75f23r", "h1t75f24r"),
        TEST_authorized=False,
    )
    x = dict(
        active_stage=key,
        active_plan=b,
        prepared_plan=None,
        latest_terminal=plan["previous_terminal"],
    )
    n = dict(x, TEST_authorized=False)
    n[key] = lane
    p = dict.fromkeys(r.h.FLAGS, False)
    p.update(
        training_enabled=role not in ("hyinit", "hyfixed", "hyreport", "mxinit", "mxscore", "fxaudit", "fxinit", "fxprobe", "fxscore", *r.boot.VOL),
        full_epoch_training_allowed=role in ("fxorig", "fxcompact", "fxlong", "fxmtf", "fxmarket","mxend", "mxlong", "mxtwo","hys","pepoch","tepoch","tresume","f22r","h22r","f23r","h23r","h23s","f24r","h24r","s22r","s23r","s24r","fresh23r","fresh24r","h1fresh23r","h1fresh24r","h1touch23r","h1touch24r","h1t7523r","h1t7524r","h1t75eq23r","h1t75eq24r","h1t75f23r","h1t75f24r"),
        tf32_allowed=False,
        current_work=dict(x, direction_low_adverse_work=n),
    )
    p[key] = lane
    assert r.gate(p, plan, b, True) == lane
    for k in ["training_enabled", "full_epoch_training_allowed", "tf32_allowed"]:
        with pytest.raises(ValueError, match="EXACT_PAIRED_ADMISSION"):
            r.gate({**p, k: not p[k]}, plan, b, True)
    if role in ("rread", "h1read", "h1cal", "h1fresh23r", "h1fresh24r", "h1touch23r", "h1touch24r", "h1t7523r", "h1t7524r", "h1t75eq23r", "h1t75eq24r", "h1t75f23r", "h1t75f24r"):
        lane["research_fit_authorized"] = False
        with pytest.raises(ValueError, match="EXACT_PAIRED_ADMISSION"):
            r.gate(p, plan, b, True)
        lane["research_fit_authorized"] = True
    lane["remaining_invocations"] = 0
    with pytest.raises(ValueError, match="EXACT_PAIRED_ADMISSION"):
        r.gate(p, plan, b, True)


def test_t75_reboots_after_stop_and_only_shares_warm(monkeypatch):
    b = r.boot
    old = b.BootContext(b.H1_TOUCH_FIT[0], {}, {}, "", {"old": True})
    warm = b.BootContext(b.H1_T75[0], {"initial": True}, {"old": True}, "")
    stop = dict(status="FAILED_CONSUMED", exit_code=75, reason="telemetry_unavailable",
                boot_proof=warm.previous_boot, remaining_invocations=0, relaunch_allowed=False,
                worker_terminal_present=False, worker_result_present=False, test_data_used=False,
                TEST_authorized=False)
    monkeypatch.setattr(b.host, "read", lambda ref: stop)
    assert b._t75_origin(old, {}, warm.previous_boot, dict(name=old.name)) is None
    stop["worker_result_present"] = True
    with pytest.raises(ValueError, match="T75_GUARD_STOP"):
        b._t75_origin(old, {}, warm.previous_boot, dict(name=old.name))

    scope = dict(previous_terminal=warm.previous_terminal, previous_boot=warm.previous_boot,
                 physical_reboot_authorized=True)
    proof = dict(name=warm.name, dispatch=warm.dispatch_path, scope=warm.scope_path, after="new")
    plan = dict(previous_terminal=warm.previous_terminal)
    monkeypatch.setattr(b.host, "file_ref", lambda path: path)
    monkeypatch.setattr(b.host, "read", lambda ref, *args: scope if args else
                        proof if ref == warm.post_path else dict(after="old"))
    monkeypatch.setattr(b.host, "advances", lambda old, new: (old, new) == ("old", "new"))
    shared = b._t75_origin(warm, plan, warm.post_path, proof)
    assert shared == dict(observation=warm.post_path, dispatch=warm.dispatch_path)
    with pytest.raises(ValueError, match="T75_NEW_BOOT"):
        b._t75_origin(warm, plan, warm.post_path, dict(proof, after="old"))
    cold = b.BootContext(b.H1_T75[1], {"warm": True}, {}, "", shared)
    prior = dict(previous_terminal=cold.previous_terminal)
    same = dict(proof, name=cold.name)
    assert b._t75_origin(cold, prior, cold.post_path, same) == shared
    with pytest.raises(ValueError, match="T75_WARM_BOOT"):
        b._t75_origin(cold, prior, cold.post_path, dict(same, dispatch=old.dispatch_path))


def test_schedule():
    assert 0 < w.CURSOR < w.STEPS["warm"] == w.STEPS["cold"] < w.STEPS["scientific"]
    assert w.STEPS["scientific"] * w.a.B == 8192 and w.a.B % w.MICRO == 0
    assert not any(w.recipe()[k] for k in ["DEV", "TEST", "selection", "full_epoch"])
    assert all(
        not w.allowed("backbone." + k + ".weight")
        for k in [
            "head_exit_action",
            "exit_path_proj",
            "head_side_mae",
            "entry_decision_token",
        ]
    )


def test_metadata_refresh_requires_exact_idle_identity():
    boot = r.boot
    path = "\\Microsoft\\Windows\\Device Setup\\"
    name = "Metadata Refresh"
    digest = boot.QUEUED_WINDOWS_MAINTENANCE[(path, name)]
    task = dict(
        path=path,
        name=name,
        xml_sha256=digest,
        project_reference=False,
        identity_proven=True,
        state="Queued",
        running_instances=[],
    )
    o = dict(windows=dict(scheduled_tasks=[task]))
    row = dict(task, where="windows_scheduled_task")
    targets = boot.prereboot_queue_targets([row], o)
    assert len(targets) == 1
    for k, v in (
        ("xml_sha256", "x"),
        ("state", "Running"),
        ("project_reference", True),
        ("running_instances", [1]),
    ):
        assert not boot.prereboot_queue_targets([{**row, k: v}], o)
    observed = dict(
        targets[0],
        state="Queued",
        registered_state=2,
        registered_path=path + name,
        instances=0,
        running_including_hidden=0,
    )
    boot.verify_queued_maintenance(targets, [observed])
    with pytest.raises(ValueError):
        boot.verify_queued_maintenance(
            targets, [dict(observed, running_including_hidden=1)]
        )


def test_two_zero_projections_stagger_gradient_contact():
    from types import SimpleNamespace

    names = ["family" + str(i) for i in range(8)]
    backbone = SimpleNamespace(specialist_encoder=names, mtf_family_encoder=names)
    mtf = {"backbone.mtf_family_encoder." + k + ".weight" for k in names}
    local = {"backbone.specialist_encoder." + k + ".weight" for k in names}
    projected = mtf | {"backbone.specialist_out.weight"}
    assert w.family_contact(backbone, projected, 2) == ([], names)
    assert w.family_contact(backbone, projected | local, 3) == (names, names)
    for bad, i in [
        (mtf, 2),
        (projected | local, 2),
        (projected, 3),
        (projected | set(sorted(local)[1:]), 3),
        (projected - set(sorted(mtf)[:1]), 2),
    ]:
        with pytest.raises(ValueError):
            w.family_contact(backbone, bad, i)


def test_fixed_window_blocks_and_no_repeats():
    sizes = [70855, 70881, 70684, 70943]
    tr = w.schedule(sizes)
    assert (
        tr["dev_years"] == [2025, 2026] and not tr["fit_after_dev"] and not tr["TEST"]
    )
    for i, (year, count) in enumerate(zip(w.a.TRAIN, sizes, strict=True)):
        axis = tr["extra_batches"][str(year)]
        assert len(set(axis)) == 12 and sorted(axis) == axis
        assert axis[0] == (32 if i == 0 else 0) and (axis[-1] + 1) * 256 <= count
    with pytest.raises(ValueError, match="VISIT_BUDGET"):
        w.schedule([256 * 40] + sizes[1:])
    with pytest.raises(ValueError, match="TRAIN_ONLY"):
        w.partition(None, None, 2025)


def test_extension_full_state_from_32():
    torch.manual_seed(911)
    pair = make()
    for i in range(1, 33):
        step(pair, i)
    saved = w.snapshot(*pair, 32, {"v": "base"})
    restored = make()
    w.restore(*restored, saved, 32, {"v": "base"}, w.digest(saved))
    step(restored, 33)
    live = w.snapshot(*restored, 33, {"v": "new"})
    w.restore(*make(), live, 33, {"v": "new"}, w.digest(live))


def test_observed_hits_ambiguity_and_censoring():
    import numpy as np

    z = dict(
        outcome=np.array([1, 2, 3, -1, 1]),
        event_lead=np.array([2, 2, 2, 0, 5]),
        risk_end_lead=np.array([2, 2, 2, 1, 5]),
    )
    last = np.array([1, 1, -1, 1, -1])
    peak = np.array([0.7, 0.8, 1, np.nan, 0.2])
    ref = dict(common=2, LONG=1, last=1, unknown=1)
    prob = np.array(
        [
            [0.2, 0.6, 0.1, 0.1],
            [0.1, 0.2, 0.6, 0.1],
            [0.05, 0.25, 0.1, 0.6],
            [1, 0, 0, 0],
            [0.8, 0.1, 0.1, 0],
        ]
    )
    r = w.diagnostics(z, last, {"x": prob}, 2, peak, ref)
    assert r["common"] == 2 and r["known"] == 4 and r["peak_rows"] == 4
    assert r["actual_rate"] == 0.75 and r["scores"]["x"]["correct"] == 2
    assert r["scores"]["x"]["peak_spearman"] == pytest.approx(1)
    assert r["scores"]["x"]["brier"] == pytest.approx((0.04 + 0.01 + 0.0025 + 0.04) / 4)
    s = r["scores"]["x"]
    assert s["any_hit"]["rows"] == 4
    assert s["conditional_side"]["rows"] == 2
    assert s["conditional_side"]["brier"] == pytest.approx(((1 / 7) ** 2 + 0.25**2) / 2)
    assert s["conditional_side"]["auc"] == 1
    assert s["observed_up_given_down_call"] == 0
    invalid = prob.copy()
    invalid[0] = [0.2, 0, 0, 0.8]
    with pytest.raises(ValueError, match="SIDE_MASS"):
        w.diagnostics(z, last, {"x": invalid}, 2, peak, ref)
    with pytest.raises(ValueError, match="FIXED_REFERENCE"):
        w.diagnostics(z, last, {"x": prob}, 2, peak, dict(ref, last=2))
    peak[0] = 0.4
    with pytest.raises(ValueError, match="EXCURSION_PARITY"):
        w.diagnostics(z, last, {"x": prob}, 2, peak, ref)


def test_frozen_direction_separates_class_mix_from_skill():
    import numpy as np

    # Three UP, one DOWN. Exclude one same-bar hit and one missing prior sign.
    z = dict(
        outcome=np.array([1, 1, 1, 2, 3, 2]),
        event_lead=np.full(6, 2),
        risk_end_lead=np.full(6, 2),
    )
    last = np.array([1, 1, 1, 1, -1, 0])
    probs = np.tile([0.1, 0.6, 0.2, 0.1], (6, 1))
    mixed = probs.copy()
    mixed[2, 1:3] = 0.4  # A tie gets no directional credit.
    mixed[3, 1:3] = [0.2, 0.6]
    ref = dict(common=4, LONG=3, last=3, unknown=0)
    r = w.diagnostics(z, last, {"long": probs, "mixed": mixed}, 2, np.ones(6), ref)
    assert r["known"] == 6 and r["common"] == 4 and r["always_down"] == 1
    assert r["actual_up_share"] == 0.75
    majority, other = r["scores"]["long"], r["scores"]["mixed"]
    assert majority["correct"] == other["correct"] == 3
    assert majority["balanced_accuracy"] == 0.5
    assert majority["up_call_share"] == 1.0 and majority["recall_down"] == 0
    assert (other["correct_up"], other["correct_down"], other["ties"]) == (2, 1, 1)
    assert other["balanced_accuracy"] == pytest.approx(5 / 6)
    assert other["recall_up"] == pytest.approx(2 / 3) and other["recall_down"] == 1
    assert other["up_call_share"] == 0.5

    # A missing side cannot be counted as a failure or a perfect score.
    last[3] = 0
    one = w.diagnostics(z, last, {"x": mixed}, 2, np.ones(6), dict(ref, common=3))
    assert one["scores"]["x"]["recall_down"] is None
    assert one["scores"]["x"]["balanced_accuracy"] is None
    d = one["scores"]["x"]["conditional_side"]
    assert d["separation"] is d["auc"] is d["last_auc"] is None
    assert d["rows"] == 3 and d["brier"] > 0
    assert (
        other["observed_up_given_up_call"] == 1
        and other["observed_up_given_down_call"] == 0
    )


def test_equal_hit_scores_and_calls_do_not_identify_direction_quality():
    import numpy as np
    import json

    z = dict(
        outcome=np.array([1, 2, 1, 2]),
        event_lead=np.full(4, 2),
        risk_end_lead=np.full(4, 2),
    )
    last = np.array([1, 1, -1, -1])
    baseline = dict(common=4, LONG=2, last=2, unknown=0)
    p = np.array([0.85, 0.55, 0.75, 0.65])

    def forecast(q):
        return np.column_stack(
            [np.full(4, 0.25), 0.5 * q, 0.5 * (1 - q), np.full(4, 0.25)]
        )

    scores = w.diagnostics(
        z, last, {"a": forecast(p), "b": forecast(p[::-1])}, 2, np.ones(4), baseline
    )["scores"]
    json.dumps(scores, allow_nan=False)
    good, bad = scores.values()
    assert good["up_calls"] == bad["up_calls"] == 4
    assert good["correct"] == bad["correct"] == 2
    assert (
        good["observed_up_given_up_call"] == 0.5
        and good["observed_up_given_down_call"] is None
    )
    assert (
        good["any_hit"]
        == bad["any_hit"]
        == dict(rows=4, mean_probability=0.75, brier=0.0625)
    )
    assert good["brier"] == bad["brier"] == 0.0625
    a, b = good["conditional_side"], bad["conditional_side"]
    assert (a["auc"], b["auc"], a["last_auc"]) == (1.0, 0.0, 0.5)
    assert a["separation"] == pytest.approx(0.2)
    assert b["separation"] == pytest.approx(-0.2)
    assert a["up_gap"] == pytest.approx(0.2)
    y = z["outcome"] == 1
    assert a["brier"] == pytest.approx(np.mean((p - y) ** 2))
    assert a["log_loss"] == pytest.approx(-np.log(np.where(y, p, 1 - p)).mean())
    assert a["brier"] < b["brier"] and a["log_loss"] < b["log_loss"]


def test_ordered_details_preserve_constant_odds_and_missing_opportunities():
    import numpy as np

    clock = torch.ones((5, 288), dtype=torch.bool)
    clock[2, 2:10] = False
    clock[4, 0] = False
    logits = torch.zeros(5, 287, 4)
    logits[:, :, 1] = 0.25
    logits[:, :, 0] = torch.arange(5)[:, None] - 0.5
    probs, gaps = w._forecast_details(logits, clock)
    z = dict(
        outcome=np.array([1, 2, 1, 2, -1]),
        event_lead=np.array([2, 2, 2, 2, 0]),
        risk_end_lead=np.array([2, 2, 2, 2, 0]),
    )
    last = np.array([1, -1, 1, -1, 1])
    peak = np.array([0.9, 0.9, 0.9, 0.9, np.nan])
    ref = dict(common=4, LONG=2, last=4, unknown=1)
    assert probs.shape == (5, 7, 4) and gaps.shape == (5, 7)
    for i, j in enumerate(w.LEADS):
        assert np.array_equal(
            probs[:, i], w.a.risk.cumulative(logits, clock)[:, j - 1].numpy()
        )
        assert (gaps[:4, i] == 0.25).all() and np.isnan(gaps[4, i])
        score = w.diagnostics(
            z, last, {"x": probs[:, i]}, j, peak, ref, constant_gaps={"x": gaps[:, i]}
        )["scores"]["x"]
        d = score["conditional_side"]
        assert d["rows"] == 4 and d["auc"] == 0.5 and d["last_auc"] == 1
        assert d["separation"] == 0 and d["mean_p_up"] == pytest.approx(
            1 / (1 + np.exp(-0.25))
        )
    with pytest.raises(ValueError, match="SIDE_GAP_MASS"):
        w.diagnostics(
            z,
            last,
            {"x": probs[:, -1]},
            12,
            peak,
            ref,
            constant_gaps={"x": gaps[:, -1] + 0.01},
        )
    logits[:, 2, 1] = 0.75
    _, gaps = w._forecast_details(logits, clock)
    assert gaps[0, 1] == 0.25 and np.isnan(gaps[0, 2]) and gaps[2, 2] == 0.25


def test_issued_side_survives_unknown_future_tie_and_unchanged_last():
    import numpy as np

    z = dict(
        outcome=np.array([1, 2, 3, -1, 1, -1]),
        event_lead=np.array([2, 2, 2, 0, 2, 0]),
        risk_end_lead=np.array([2, 2, 2, 1, 2, 0]),
    )
    last = np.array([1, 1, 1, -1, 0, 1])
    peak = np.array([1.0, 1.0, 1.0, np.nan, 1.0, np.nan])
    prob = np.array(
        [
            [0.2, 0.6, 0.1, 0.1],
            [0.2, 0.1, 0.6, 0.1],
            [0.2, 0.3, 0.3, 0.2],
            [0.2, 0.2, 0.4, 0.2],
            [0.2, 0.5, 0.2, 0.1],
            [1.0, 0.0, 0.0, 0.0],
        ]
    )
    prob[2, 1] = np.nextafter(0.3, 1.0)
    fixed = np.array([np.nan, np.nan, 0.0, np.nan, np.nan, np.nan])
    mask = np.arange(6) < 5

    def report():
        return w.diagnostics(
            z,
            last,
            {"x": prob},
            2,
            peak,
            dict(common=2, LONG=1, last=1, unknown=2),
            constant_gaps={"x": fixed},
            issued=mask,
        )["scores"]["x"]

    score = report()
    issued = score["issued_side"]
    expect = np.array([6 / 7, 1 / 7, 1 / 2, 1 / 3, 5 / 7])
    assert issued == dict(
        rows=5,
        up=2,
        down=2,
        ties=1,
        ineligible_clock=1,
        up_share=0.4,
        mean_p_up=pytest.approx(expect.mean()),
        std_p_up=pytest.approx(expect.std()),
    )
    assert (score["correct"], score["ties"]) == (2, 0)
    z["outcome"][:2] = [2, 1]
    newer = report()
    assert newer["issued_side"] == issued and newer["correct"] == 0
    fixed[3] = 1.0
    with pytest.raises(ValueError, match="SIDE_GAP_MASS"):
        report()
    fixed[3] = np.nan
    mask[3] = False
    with pytest.raises(ValueError, match="ISSUE_CLOCK"):
        report()
    empty = w._issued_calls(prob[-1:], fixed[-1:], mask[-1:])
    assert (
        empty["rows"] == 0
        and empty["up_share"] is empty["mean_p_up"] is empty["std_p_up"] is None
    )


def test_first_support_catches_shift_hidden_between_reported_horizons():
    import numpy as np

    pack = dict(current_sign=np.array([2, 0, 2, 0, 2, 1, 1, 2, 3], np.int8))
    z = dict(
        outcome=np.array([1, 2, 1, 2, 3, 1, 0, -1, -1], np.int8),
        event_lead=np.array([2, 2, 7, 8, 23, 288, 0, 0, 0]),
        risk_end_lead=np.array([2, 2, 7, 8, 23, 288, 288, 6, 0]),
        anchor_known=np.array([True] * 8 + [False]),
    )

    def reference(v):
        return w.a.score_first(pack, v, np.zeros((9, 288), np.int8))["by_lead"]

    last = pack["current_sign"] - 1
    expected = reference(z)
    w._check_first_support(z, last, expected)
    moved = copy.deepcopy(z)
    moved["event_lead"][2] = moved["risk_end_lead"][2] = 8
    shifted = reference(moved)
    assert w.a.ledger_report(z) == w.a.ledger_report(moved)
    assert all(expected[j - 2] == shifted[j - 2] for j in w.LEADS)
    assert [a["minutes"] for a, b in zip(expected, shifted, strict=True) if a != b] == [
        35
    ]
    with pytest.raises(ValueError, match="LATER_SUPPORT_up"):
        w._check_first_support(moved, last, expected)
    with pytest.raises(ValueError, match="LATER_LEADS"):
        w._check_first_support(z, last, expected[:-1])
    for name in (
        "minutes",
        "up",
        "down",
        "same_bar",
        "remaining",
        "unknown",
        "known_side",
        "common",
        "LONG",
        "last",
    ):
        alt = copy.deepcopy(expected)
        alt[-1][name] += 1
        with pytest.raises(ValueError, match="LATER_SUPPORT_" + name):
            w._check_first_support(z, last, alt)


def test_original_report_requires_mass_votes_and_keeps_exact_ties():
    import numpy as np

    p = np.full((2, 4), 0.25)
    p[0, 1] = p[1, 2] = np.nextafter(0.25, 1.0)
    z = dict(
        outcome=np.array([1, 2]),
        event_lead=np.array([2, 2]),
        risk_end_lead=np.array([2, 2]),
        issue_ns=np.array(["2025-02-01", "2025-02-02"], dtype="datetime64[ns]").view(
            np.int64
        ),
    )
    actual = w.diagnostics(
        z,
        np.array([1, -1]),
        {k: p for k in w.KEYS},
        2,
        np.ones(2),
        dict(common=2, LONG=1, last=2, unknown=0),
        issued=np.ones(2, bool),
        issue_months=w._issue_months(z["issue_ns"], 2025),
        constant_gaps={k: np.zeros(2) for k in w.KEYS},
    )
    old = dict(
        common=2,
        always_up=1,
        last=2,
        known=2,
        actual_rate=1.0,
        peak_rows=2,
        scores={
            k: dict(
                correct=2,
                up_calls=1,
                ties=0,
                mean_probability=0.75,
                brier=0.0625,
                peak_spearman=None,
            )
            for k in w.KEYS
        },
    )

    def year(report):
        return dict(
            rows=2,
            coverage={"up": 1, "down": 1},
            prefix_nll={k: 1.0 for k in w.KEYS},
            by_minute={str(j * 5): copy.deepcopy(report) for j in w.LEADS},
        )

    observed = year(actual)
    expected = year(old)
    w._check_original_year(observed, expected)
    now = actual["scores"]["compact"]
    assert (
        now["correct"],
        now["ties"],
        now["original_mass_votes"]["changed_with_exact_odds"],
    ) == (0, 2, 2)
    assert now["by_issue_month"]["2025-02"]["conditional_side"]["ties"] == 2
    for field in old["scores"]["compact"]:
        changed = copy.deepcopy(expected)
        changed["by_minute"]["60"]["scores"]["compact"][field] = -1
        with pytest.raises(ValueError, match="LATER_ORIGINAL_YEAR"):
            w._check_original_year(observed, changed)
    expected["prefix_nll"]["sequence"] = 1.01
    with pytest.raises(ValueError, match="LATER_ORIGINAL_YEAR"):
        w._check_original_year(observed, expected)


def test_frozen_reporting_requires_restored_state_at_both_boundaries(monkeypatch):
    from gx1.audit import native_m5_passage_momentum_v1 as owner

    available = ("raw_tape", "2025", "2026")
    inputs = {k: dict(path="fixture/" + k) for k in (*available, w.CHECKPOINT)}
    start = dict(path="fixture/step32")
    tr = dict(
        files={**inputs, w.CHECKPOINT: start},
        dev_plan={"inputs": copy.deepcopy(inputs)},
        dev_result={"years": {}},
    )
    pair = make()
    for opt in pair[1].values():
        for param in opt.param_groups[0]["params"]:
            opt.state[param] = dict(
                step=torch.tensor(80.0),
                exp_avg=torch.zeros_like(param),
                exp_avg_sq=torch.ones_like(param),
            )
    saved = w.snapshot(*pair, 80, tr)
    expected = w.digest(saved)
    original = dict(
        role="extension",
        cursor=80,
        source_unchanged=True,
        dev_scored=True,
        dev_fit=False,
        test_data_used=False,
        final_sha256=expected,
        checkpoint_sha256=expected,
        dev={"2025": {}, "2026": {}},
        trajectory=tr,
        outputs={
            w.CHECKPOINT: dict(
                arrays=inputs[w.CHECKPOINT], array_headers=dict.fromkeys(saved)
            )
        },
    )
    plan = dict(inputs=inputs.copy(), trajectory=tr, long_result=original)
    guard = dict(
        enabled=True, denied_attempts=0, active_inputs=[], physical_payload_opens={}
    )
    monkeypatch.setattr(w, "read", lambda x: x)
    monkeypatch.setattr(w.a, "load_named", lambda *args: saved)
    monkeypatch.setattr(
        w.a.base.raw_owner, "load_tape", lambda *_: pytest.fail("unexpected data read")
    )
    models, opts = make()
    for m in models.values():
        m.eval()

    def run():
        return w.later(
            plan, guard, models, None, original_dev=original["dev"], restored_opts=opts
        )

    with pytest.raises(ValueError, match="LATER_RESTORE_REQUIRED"):
        w.later(plan, guard, models, None, original_dev=original["dev"])
    with pytest.raises(ValueError, match="LATER_FROZEN_STATE"):
        run()
    opts = owner.restore(plan, guard, models, original, w.CHECKPOINT, 80)
    with monkeypatch.context() as fault:
        fault.setitem(plan["inputs"], w.CHECKPOINT, start)
        with pytest.raises(ValueError, match="LATER_RESTORE_BINDING"):
            run()
    for k in available:
        with monkeypatch.context() as fault:
            fault.setitem(guard["physical_payload_opens"], inputs[k]["path"], 1)
            with pytest.raises(ValueError, match="EARLY_DEV_ACCESS"):
                run()
    models["sequence"].shared.train()
    with pytest.raises(ValueError, match="LATER_FROZEN_STATE"):
        run()
    models["sequence"].eval()
    with monkeypatch.context() as fault:
        fault.setitem(tr["dev_plan"]["inputs"], "raw_tape", start)
        with pytest.raises(ValueError, match="LATER_FROZEN_STATE"):
            run()

    optimizer_step = torch.optim.AdamW.step

    def synthetic(*args):
        assert not torch.is_grad_enabled()
        with pytest.raises(RuntimeError, match="ADAMW_NO_UPDATES"):
            opts["compact"].step()
        return {"synthetic": True}

    monkeypatch.setattr(w, "_later", synthetic)
    assert run() == {"synthetic": True}
    assert torch.optim.AdamW.step is optimizer_step
    assert w.digest(w.snapshot(models, opts, 80, tr)) == expected

    def drift(kind):
        if kind == "rng":
            torch.rand(1)
        elif kind == "weights":
            models["sequence"].readout.bias.add_(1.0)
        else:
            next(iter(opts["compact"].state.values()))["exp_avg"].add_(1.0)

    for kind in ("rng", "weights", "momentum"):
        opts = owner.restore(plan, guard, models, original, w.CHECKPOINT, 80)
        monkeypatch.setattr(w, "_later", lambda *_, k=kind: drift(k))
        with pytest.raises(ValueError, match="LATER_FROZEN_STATE"):
            run()
        assert torch.optim.AdamW.step is optimizer_step


def test_later_counts_only_open_opportunities_before_each_deadline(monkeypatch):
    import numpy as np

    # Known calendar. First two rows have outcomes, fifth cannot start.
    clock = torch.ones((5, 288), dtype=torch.bool)
    clock[2, 1] = False
    clock[3, 1:11] = False
    clock[4, 0] = False
    data = dict(
        issue_ns=np.array(
            [
                "2025-01-31T23:55",
                "2025-02-01",
                "2025-02-02",
                "2025-04-03",
                "2025-04-04",
            ],
            dtype="datetime64[ns]",
        ).view(np.int64),
        current_sign=np.array([2, 0, 2, 1, 0]),
        target_bps=None,
    )
    z = dict(
        outcome=np.array([1, 2, -1, -1, -1]),
        event_lead=np.array([2, 2, 0, 0, 0]),
        risk_end_lead=np.array([2, 2, 0, 0, 0]),
    )
    mock = dict(
        coverage={},
        initial=dict(prefix_nll_per_issue=0),
        old_A=w.a.score_first(data, z, np.zeros((5, 288), np.int8)),
    )
    plan = dict(
        trajectory=dict(dev_result=dict(years={"2025": mock}), dev_plan={}),
        inputs=dict(raw_tape=dict(path="fake")),
    )
    monkeypatch.setattr(w, "read", lambda x: x)
    monkeypatch.setattr(w.a.base.raw_owner, "load_tape", lambda x: None)
    monkeypatch.setattr(w.a, "DEV", (2025,))
    monkeypatch.setattr(w.a, "bind_pack", lambda *args: data)
    monkeypatch.setattr(w.a, "clock", lambda x: clock)
    monkeypatch.setattr(w.a.first, "competing_passage", lambda *a, **kw: z)
    monkeypatch.setattr(w.a, "ledger_report", lambda x: {})
    monkeypatch.setattr(
        w, "peak_move", lambda *a: np.array([1.0, 1.0, np.nan, np.nan, np.nan])
    )
    logits = torch.zeros(5, 287, 4)
    logits[:, :, 1] = torch.tensor([1.0, -1.0, 0.0, 1.0, -1.0])[:, None]
    monkeypatch.setattr(
        w,
        "frozen_scores",
        lambda *a, **kw: ({"prior": 0.0}, {"x": w._forecast_details(logits, a[-1])}),
    )
    with pytest.raises(ValueError, match="LATER_ORIGINAL_REQUIRED"):
        w.later(plan, {}, None, None)
    with pytest.raises(ValueError, match="LATER_PERIODS"):
        w.later(plan, {}, None, None, original_dev={})
    # An altered +35 count must block the forward pass, even when +30 and +45 agree.
    mid = mock["old_A"]["by_lead"][5]
    assert mid["minutes"] == 35
    mid["unknown"] -= 1
    with monkeypatch.context() as patch:
        patch.setattr(w.a, "bind_pack", lambda *args: data.copy())
        patch.setattr(w, "frozen_scores", lambda *a, **kw: pytest.fail("early forward"))
        with pytest.raises(ValueError, match="LATER_SUPPORT_unknown"):
            w.later(dict(plan, role="extension"), {}, None, None)
    mid["unknown"] += 1
    report = w.later(dict(plan, role="extension"), {}, None, None)["2025"]["by_minute"]
    for j in w.LEADS:
        score = report[str(5 * j)]["scores"]["x"]
        issued = score["issued_side"]
        assert score["conditional_side"]["rows"] == score["correct"] == 2
        assert (issued["up"], issued["down"], issued["ties"]) == (
            1 + (j == 12),
            1,
            int(j > 2),
        )
        assert (
            issued["rows"] == 2 + (j > 2) + (j == 12) == 5 - issued["ineligible_clock"]
        )

        months = score["by_issue_month"]
        assert len(months) == 12
        jan, feb, mar, apr = list(months.values())[:4]
        assert jan["last_issue_ns"] == data["issue_ns"][0]
        assert jan["last_horizon_ns"] > feb["first_issue_ns"]
        assert (
            jan["conditional_side"]["recall_up"]
            == feb["conditional_side"]["recall_down"]
            == 1
        )
        assert (
            jan["conditional_side"]["recall_down"]
            is feb["conditional_side"]["auc"]
            is None
        )
        assert (
            mar["rows"] == 0
            and mar["last_issue_ns"] is mar["conditional_side"]["brier"] is None
        )
        assert apr["conditional_side"]["rows"] == 0 and apr["issued_side"][
            "rows"
        ] == int(j == 12)
        assert apr["issued_side"]["ineligible_clock"] == 2 - int(j == 12)


def test_monthly_direction_exposes_late_failure_hidden_by_pooled_accuracy():
    import numpy as np

    # The same probabilities are evaluated once on their original issue months.
    axis = np.array(
        [
            "2026-05-01",
            "2026-05-02",
            "2026-05-03",
            "2026-05-04",
            "2026-06-01",
            "2026-06-02",
        ],
        dtype="datetime64[ns]",
    ).view(np.int64)
    y = np.array([1, 2, 1, 2, 1, 2])
    z = dict(
        issue_ns=axis, outcome=y, event_lead=np.full(6, 2), risk_end_lead=np.full(6, 2)
    )
    p = np.array([0.8, 0.2, 0.8, 0.2, 0.2, 0.8])
    prob = np.column_stack((np.zeros(6), p, 1 - p, np.zeros(6)))
    score = w.diagnostics(
        z,
        np.ones(6),
        {"x": prob},
        12,
        np.ones(6),
        dict(common=6, LONG=3, last=3, unknown=0),
        issued=np.ones(6, bool),
        issue_months=w._issue_months(axis, 2026),
    )["scores"]["x"]
    assert score["balanced_accuracy"] == pytest.approx(2 / 3)
    may, june = (
        score["by_issue_month"][month]["conditional_side"]
        for month in ["2026-05", "2026-06"]
    )
    assert may["auc"] == may["balanced_accuracy"] == 1
    assert june["auc"] == june["balanced_accuracy"] == 0
    assert june["recall_up"] == june["recall_down"] == 0
    assert june["brier"] == pytest.approx(0.64)
    assert june["log_loss"] == pytest.approx(-np.log(0.2))
    assert june["separation"] == pytest.approx(-0.6)
    assert june["up_gap"] == pytest.approx(0.0)


def test_issue_months_reject_duplicate_and_outside_period():
    import numpy as np

    t = np.datetime64("2026-06-29T23:55", "ns").astype(np.int64)
    assert list(w._issue_months(np.array([t]), 2026)) == [
        f"2026-{m:02}" for m in range(1, 7)
    ]
    for invalid in (
        [t, t],
        [t, t - 1],
        [0],
        [np.datetime64("2026-07-01", "ns").astype(np.int64)],
    ):
        with pytest.raises(ValueError, match="MONTHLY_ISSUE_AXIS"):
            w._issue_months(np.array(invalid), 2026)


def test_excursion_anchor_excludes_gap_and_anchor_bar():
    import numpy as np
    from types import SimpleNamespace

    tape = SimpleNamespace(
        issue_ns=np.array([1, 2, 3, 5, 6]) * w.a.base.BAR,
        ohlc=np.array(
            [
                [10, 11, 9, 10],
                [10, 20, 5, 12],
                [12, 12.4, 11, 11],
                [12, 14, 10, 13],
                [13, 15, 10, 14],
            ],
            float,
        ),
    )
    z = dict(
        issue_ns=tape.issue_ns[:2],
        atr_asof=np.array([2.0, 1.0]),
        anchor_known=np.array([True, True]),
    )
    x = w.peak_move(tape, z, 2)
    assert x[0] == 0.5 and np.isnan(x[1])


def test_nested_extension_plan(monkeypatch, tmp_path):
    from types import SimpleNamespace

    ctx = SimpleNamespace(
        name=r.ROLES["extension"],
        post_path=tmp_path / "boot",
        previous_terminal={"t": 1},
    )
    live = dict(
        source_commit="abc",
        wsl_boot_id="b",
        physical_windows_boot_id=104,
        library_versions={},
        gpu={},
    )
    full = dict(
        metadata=dict(runtime=dict(live, physical_windows_boot_id=103)),
        basis={},
        factory={},
        snapshot={},
        sequence_result={},
        scale_result={},
        data_result={},
    )
    origins = {"sequence": "s", "compact": "c"}
    tr = dict(parent=dict(origins=origins), continuation={"start": 32})
    lane = dict(result={"sha256": "p"}, final_archive={})
    monkeypatch.setattr(r, "qualify_inputs", lambda role: (ctx, full, tr, {}, lane))
    monkeypatch.setattr(
        r, "qualified", lambda context: ({}, dict(source_commit="abc", trajectory=tr))
    )
    monkeypatch.setattr(r, "ref", lambda path: {"path": str(path)})
    monkeypatch.setattr(r, "read", lambda ref: live)
    monkeypatch.setattr(
        r.boot, "require_current_boot", lambda *args, **kwargs: dict(after=live)
    )
    monkeypatch.setattr(r.cuda.core, "future_cuda_require_runtime", lambda m: None)
    plan = r.make("extension")
    assert (
        plan["origins"] == origins
        and plan["updates_per_arm"] == 48
        and not plan["TEST_authorized"]
    )
    assert plan["previous_result"] == lane["result"]


def test_complete_train_pass_and_exact_next_cursor():
    counts = [70855, 70881, 70684, 70943]
    basis = dict(
        rows_per_partition=counts,
        batch_rows=256,
        fit_rows=sum(counts),
        skipped_unsupported_batches=[],
    )
    visits = list(w.epoch_visits(basis, completed=0, stop=1109))
    for year, n in zip(w.a.TRAIN, counts, strict=True):
        chunks = [
            (index, size) for _, ep, y, index, size in visits if ep == 1 and y == year
        ]
        assert chunks == [(i // 256, min(n - i, 256)) for i in range(0, n, 256)]
    assert [z[-1] for z in visits if z[-1] < 256] == [199, 225, 28, 31]
    for s in [0, 1, 276, 277, 554, 831, 1108]:
        assert list(w.epoch_visits(basis, completed=s, stop=1109)) == visits[s:]
    assert list(w.epoch_visits(basis, completed=1109, stop=1110)) == [
        (1110, 2, 2021, 0, 256)
    ]
    assert list(w.epoch_visits(basis, completed=33269, stop=33270)) == [
        (33270, 30, 2024, 277, 31)
    ]
    for bad in (
        dict(fit_rows=1),
        dict(batch_rows=32),
        dict(rows_per_partition=counts[:3]),
        dict(skipped_unsupported_batches=[9]),
    ):
        with pytest.raises(ValueError, match="EPOCH_BASIS"):
            list(w.epoch_visits({**basis, **bad}, completed=0, stop=1))
    for lo, hi in [(-1, 1), (3, 2), (True, 1)]:
        with pytest.raises(ValueError, match="EPOCH_BASIS"):
            list(w.epoch_visits(basis, completed=lo, stop=hi))


def synthetic_partition(n):
    import numpy as np

    class Provider:
        def gather(self, rows, *, max_rows):
            assert max_rows == 256 and len(rows) == len(set(rows))
            return dict(features=rows[:, None].copy())

    axis = np.arange(n, dtype=np.int64)
    pack = dict(source_rows=axis, values=axis[:, None])
    target = (torch.arange(n), torch.arange(n) + 17)
    return Provider(), pack, target, torch.arange(n) + 19


@pytest.mark.parametrize("count", [1, 28, 31, 32, 33, 199, 225, 255, 256])
def test_exact_tail_membership_and_default_full_batch(count):
    provider, pack, target, clock = synthetic_partition(256 + count)
    args = (provider, pack, target, clock, 1, "cpu")
    if count < 256:
        with pytest.raises(ValueError, match="FULL_BATCH"):
            list(w.batches(*args))
    with pytest.raises(ValueError, match="FULL_BATCH"):
        list(w.batches(*args, expected_rows=count - 1))
    seen = []
    for x, features, t, c in w.batches(*args, expected_rows=count):
        ids = x[:, 0]
        assert 0 < len(x) <= 32 and torch.equal(x, features["features"])
        assert (
            torch.equal(t[0], ids)
            and torch.equal(t[1], ids + 17)
            and torch.equal(c, ids + 19)
        )
        seen += ids.tolist()
    assert seen == list(range(256, 256 + count))
    with pytest.raises(ValueError, match="BATCH_AXES"):
        list(
            w.batches(
                provider,
                pack,
                (target[0][:-1], target[1]),
                clock,
                1,
                "cpu",
                expected_rows=count,
            )
        )


def test_actual_prefix_tail_loss_and_adamw_resume(monkeypatch):
    from tests.test_native_m5_passage_conditional_initial_v1 import toys
    import numpy as np

    torch.manual_seed(624)

    def create():
        models = toys()
        return models, {k: w.optimizer(m) for k, m in models.items()}

    class Provider:
        def gather(self, rows, *, max_rows):
            return {"x": values[rows]}

    values = np.random.default_rng(187).normal(size=(455, 7)).astype("float32")
    labels = (2 + torch.arange(455) % 3, 1 + torch.arange(455) % 3)
    clock = torch.ones(455, 288, dtype=torch.bool)
    data = (Provider(), dict(source_rows=np.arange(455), values=values), labels, clock)
    gen = w.batches

    def cpu(*args, **kw):
        assert args[-1] == "cuda:0"
        return gen(*args[:-1], "cpu", **kw)

    monkeypatch.setattr(w, "batches", cpu)
    pair = create()
    w.train_step(*pair, data, 1, index=0)
    spec = {"rows": 455}
    saved = w.snapshot(*pair, 1, spec)
    with torch.no_grad():
        x = torch.from_numpy(values[256:])
        logits = w.forward(pair[0], x, {"x": x})
        ref = {
            k: float(
                w.a.risk.prefix_nll(
                    z, *(v[256:] for v in labels), clock[256:], nominal_batch_rows=256
                )
            )
            for k, z in logits.items()
        }
    step2 = w.train_step(*pair, data, 2, index=1, expected_rows=199)
    assert step2["losses"] == pytest.approx(ref, abs=1e-7)
    step3 = w.train_step(*pair, data, 3, index=0)
    resumed = create()
    w.restore(*resumed, saved, 1, spec, w.digest(saved))
    assert w.train_step(*resumed, data, 2, index=1, expected_rows=199) == step2
    assert w.train_step(*resumed, data, 3, index=0) == step3
    assert w.digest(w.snapshot(*resumed, 3, spec)) == w.digest(
        w.snapshot(*pair, 3, spec)
    )


@pytest.mark.parametrize("variant", ["h1t75eq", "h1t75f"])
def test_t75_clock_uses_exact_adjusted_observation_only_for_this_boot(monkeypatch, variant):
    b = r.boot
    if variant == "h1t75f":
        stages = b.H1_T75_FIRST + b.H1_T75_FIRST_FIT
        clock, error = b.H1_T75_FIRST_CLOCK, "T75_FIRST_CLOCK_IDENTITY"
        assert clock != b.H1_T75_EQUAL_CLOCK
    else:
        stages = b.H1_T75_EQUAL + b.H1_T75_EQUAL_FIT
        clock, error = b.H1_T75_EQUAL_CLOCK, "T75_EQUAL_CLOCK_IDENTITY"
    before = dict(physical_windows_boot_id=114, event_record_id=25433,
                  windows_boot_utc="2026-12-24T06:17:20.500000+00:00",
                  wsl_boot_id="wsl", event_utc="timestamp")
    after = dict(before, windows_boot_utc="2026-12-24T06:17:19.501341+00:00")

    def read(link):
        assert link == clock
        return {"boot": after}

    monkeypatch.setattr(b.host, "read", read)
    monkeypatch.setattr(b, "fresh_boot", lambda name: name)
    assert b._t75_shared_identity(b.H1_T75[0], before) == before
    for suffix, name in zip(("w", "c", "23r", "24r"), stages, strict=True):
        role = variant + suffix
        assert b.passage_boot(name) == r.ROLES[role] == f"M5_FIRST_PASSAGE_{role.upper()}_20261224_001"
        assert b._t75_shared_identity(name, before) == after
    for field, value in (("physical_windows_boot_id", 115), ("event_record_id", 25434),
                         ("wsl_boot_id", "other"), ("event_utc", "changed"),
                         ("windows_boot_utc", "2026-12-24T06:17:20.500001+00:00")):
        with pytest.raises(ValueError, match=error):
            b._t75_shared_identity(stages[0], dict(before, **{field: value}))
    after["windows_boot_utc"] = "2026-12-24T06:17:19.501342+00:00"
    with pytest.raises(ValueError, match=error):
        b._t75_shared_identity(stages[0], before)
