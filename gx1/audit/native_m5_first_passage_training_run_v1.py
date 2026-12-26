"""Exact paired campaign roles. Only the protected GPU command may claim."""

import os
from pathlib import Path
import re
import signal
import sys
import time
from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    FIREWALL = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_first_passage_training_v1 as work
from gx1.audit import native_m5_h1_linear_host_v1 as boot
from gx1.audit import native_m5_post_hit_training_v1 as post
from gx1.audit import native_m5_post_hit_epoch_v1 as epoch
from gx1.audit import native_m5_post_hit_contrast_v1 as contrast
from gx1.audit import native_m5_post_hit_residual_v1 as residual
from gx1.audit import native_m5_post_hit_rank_pilot_v1 as pilot
from gx1.audit import native_m5_post_hit_signed_pilot_v1 as signed

f = work.f
a, h, cuda, need = f.a, f.h, f.cuda, f.need
ref, read = h.file_ref, h.read
ROLES = dict(
    zip(("warm", "cold", "scientific", "extension"), boot.PASSAGE_STAGES, strict=True)
)
MOMENTUM = {"mwarm": 4, "mcold": 2, "mfit": 48}
ROLES.update(zip(MOMENTUM, boot.MOMENTUM_STAGES, strict=True))
ROLES.update(zip(post.STEPS, boot.POST_HIT_STAGES, strict=True))
ROLES[contrast.ROLE] = boot.POST_CONTRAST
ROLES[residual.ROLE] = boot.POST_RESIDUAL
READOUTS = {contrast.ROLE: contrast, residual.ROLE: residual}
ROLES[pilot.ROLE] = boot.RANK_PILOT
ROLES[signed.ROLE] = boot.SIGNED_PILOT
TEN = ("twarm", "tcold", "tepoch")
ROLES.update(zip(TEN, boot.TEN_STAGES, strict=True))
TEN += ("tresume", "h23s")
ROLES["h23s"] = boot.H23_RESUME
ROLES["tresume"] = boot.TEN_RESUME
ROLES["f22pc"] = boot.F22PC
ROLES["f23pc"] = boot.F23PC
ROLES["f24pc"] = boot.F24PC
ROLES["hread"] = boot.HREAD
ROLES["sread"] = boot.SREAD
ROLES["oread"] = boot.OREAD
ROLES["diread"] = boot.DIREAD
ROLES["difit"] = boot.DIFIT
ROLES["mread"] = boot.MREAD
ROLES["rread"] = boot.RREAD
ROLES["h1read"] = boot.H1READ
ROLES["h1cal"] = boot.H1CAL
ROLES["iread"] = boot.IREAD
ROLES["rfit"] = boot.RFIT
ROLES.update(boot.HYBRID)
ROLES.update(boot.MATCHED)
ROLES.update(boot.FAIR)
ROLES.update(boot.VOL)
NO_FIT = ("hyinit", "hyfixed", "hyreport", "mxinit", "mxscore", "fxaudit", "fxinit", "fxprobe", "fxscore", *boot.VOL)
HYBRID_FITS = tuple(k for k in (*boot.HYBRID, *boot.MATCHED, *boot.FAIR) if k not in (*NO_FIT, "hywarm", "hycold", "mxwarm", "mxcold", "fxwarm", "fxcold"))
FOLD22 = ("f22w", "f22c", "f22r")
ROLES.update(zip(FOLD22, boot.FOLD22, strict=True))
HISTORY22 = ("h22w", "h22c", "h22r")
ROLES.update(zip(HISTORY22, boot.HISTORY22, strict=True))
FOLD23 = ("f23w", "f23c", "f23r")
ROLES.update(zip(FOLD23, boot.FOLD23, strict=True))
HISTORY23 = ("h23w", "h23c", "h23r")
ROLES.update(zip(HISTORY23, boot.HISTORY23, strict=True))
FOLD24 = ("f24w", "f24c", "f24r")
ROLES.update(zip(FOLD24, boot.FOLD24, strict=True))
HISTORY24 = ("h24w", "h24c", "h24r")
ROLES.update(zip(HISTORY24, boot.HISTORY24, strict=True))
SPREAD = tuple(name.split("_")[3].lower() for name in boot.SPREAD)
ROLES.update(zip(SPREAD, boot.SPREAD, strict=True))
FRESH = ("freshw", "freshc")
ROLES.update(zip(FRESH, boot.FRESH, strict=True))
H1_FRESH = ("h1freshw", "h1freshc")
ROLES.update(zip(H1_FRESH, boot.H1_FRESH, strict=True))
H1_TOUCH = ("h1touchw", "h1touchc")
ROLES.update(zip(H1_TOUCH, boot.H1_TOUCH, strict=True))
H1_T75 = ("h1t75w", "h1t75c")
ROLES.update(zip(H1_T75, boot.H1_T75, strict=True))
H1_T75_EQUAL = ("h1t75eqw", "h1t75eqc")
ROLES.update(zip(H1_T75_EQUAL, boot.H1_T75_EQUAL, strict=True))
H1_T75_FIRST = ("h1t75fw", "h1t75fc")
ROLES.update(zip(H1_T75_FIRST, boot.H1_T75_FIRST, strict=True))
FRESH_FIT = ("fresh23r", "fresh24r")
ROLES.update(zip(FRESH_FIT, boot.FRESH_FIT, strict=True))
H1_FRESH_FIT = ("h1fresh23r", "h1fresh24r")
ROLES.update(zip(H1_FRESH_FIT, boot.H1_FRESH_FIT, strict=True))
H1_TOUCH_FIT = ("h1touch23r", "h1touch24r")
ROLES.update(zip(H1_TOUCH_FIT, boot.H1_TOUCH_FIT, strict=True))
H1_T75_FIT = ("h1t7523r", "h1t7524r")
ROLES.update(zip(H1_T75_FIT, boot.H1_T75_FIT, strict=True))
H1_T75_EQUAL_FIT = ("h1t75eq23r", "h1t75eq24r")
ROLES.update(zip(H1_T75_EQUAL_FIT, boot.H1_T75_EQUAL_FIT, strict=True))
H1_T75_FIRST_FIT = ("h1t75f23r", "h1t75f24r")
ROLES.update(zip(H1_T75_FIRST_FIT, boot.H1_T75_FIRST_FIT, strict=True))
LIMITS = cuda.timing.GUARD_LIMITS
PREFIX = "GX1_NATIVE_M5_FIRST_HIT_OPPORTUNITY"


def limits(role):
    # The single full traversal has its own deadline. All hardware limits stay fixed.
    need(role in ROLES, "REGISTERED_TRAINER")
    if role in ("tresume", "f22r", "s22r", "hys", "hymr", "mxend", "mxlong", "mxtwo", "mxmr", "mxhd", "mxscore", "fxorig", "fxcompact", "fxlong", "fxmtf", "fxmarket", "fxmr", "fxhd", "fxr", "fxraw", "fxmrplus", "fxhdplus", "fxrplus", "fxprobe", "fxscore", *boot.VOL):
        return dict(LIMITS, MAX_WALL_SECONDS=3630, MODEL_MAX_WALL_SECONDS=3600)
    if role in (epoch.ROLE, "tepoch", "h22r", "f23r", "h23r", "h23s", "f24r", "h24r", "s23r", "s24r", *FRESH_FIT, *H1_FRESH_FIT, *H1_TOUCH_FIT, *H1_T75_FIT, *H1_T75_EQUAL_FIT, *H1_T75_FIRST_FIT):
        return dict(LIMITS, MAX_WALL_SECONDS=21630, MODEL_MAX_WALL_SECONDS=21600)
    return LIMITS


def side(name, suffix):
    return h.EVIDENCE / (name + "_" + suffix + ".json")


def verify_base():
    policy = read(ref(h.POLICY))
    lane = policy[f.NAME.lower()]
    basis = a.matched_train_basis()
    masks = a.matched_train_masks(basis)
    initial = a.sequence_initial_receipt(basis, masks)
    full = read(lane["plan"])
    compact = policy[a.SHARED.lower()]["result"]
    need(
        initial == lane["result"]["sha256"]
        and compact["sha256"] == basis["compact_initial_receipt_sha256"]
        and basis["skipped_unsupported_batches"] == []
        and basis["batch_rows"] == a.B == 256
        and basis["seed"] == a.base.SEED
        and full["basis"] == basis
        and full["train_masks"] == masks
        and read(full["sequence_result"])["input_binding"]["execution_profile"]
        == full["factory"]["profile"]
        and read(full["snapshot"])["archive"] == full["inputs"]["feature_archive"],
        "PAIRED_BASE",
    )
    return (
        full,
        dict(sequence=full["warm_result"], compact=compact),
        dict(compact=compact, sequence=lane["result"]),
    )


def qualify_inputs(role):
    ctx = boot.passage_boot(ROLES[role])
    full, origins, initial = verify_base()
    previous = read(ctx.previous_terminal)
    policy = read(ref(h.POLICY))
    name = read(previous["plan"])["name"]
    lane = policy[name.lower()]
    need(
        lane["terminal"] == ctx.previous_terminal
        and (
            (role in ("warm", pilot.ROLE) and "result" not in previous and "result" not in lane)
            or (role not in ("warm", pilot.ROLE) and previous["result"] == lane["result"])
        )
        and previous["plan"] == lane["plan"]
        and lane["remaining_invocations"] == 0
        and lane["execution_authorized"] is lane["relaunch_allowed"] is False
        and policy["current_work"]["latest_terminal"] == ctx.previous_terminal,
        "CLOSED_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=name
    )
    files = {
        k: full["inputs"][k]
        for k in (str(a.TRAIN[0]), a.TARGETS[0], f.seq.STATE, "feature_archive")
    }
    files[a.SHARED_STATE] = read(origins["compact"])["outputs"][a.SHARED_STATE][
        "arrays"
    ]
    trajectory = dict(
        recipe=work.recipe(),
        initial=initial,
        inputs=files.copy(),
        origins=origins,
        factory=full["factory"]["contract_sha256"],
        masks=full["train_masks"],
        basis=full["basis"],
    )
    if role == signed.ROLE:
        tr, selected = signed.inputs(policy, full, lane, origins)
        return ctx, full, tr, selected, lane
    if role == pilot.ROLE:
        failed = read(lane["plan"])
        tr, selected = pilot.inputs(policy, full, failed["previous_result"], origins)
        need(lane["state"] == "ABORTED_CONSUMED" and not lane["training_authorized"]
             and lane["claim"] == previous["claim"]
             and lane["final_archive"]["sha256"] == "7120f0850ad185d873d4638f5ce06efbbde4784a2e03991fcac28820c572030f"
             and failed["trajectory"] == tr and failed["inputs"] == selected
             and failed["role"] == role and failed["name"] != ctx.name
             and failed["reboot"] == ctx.previous_boot, "DRPILOT_FRESH_INITIAL")
        return ctx, full, tr, selected, lane
    if role in READOUTS:
        tr, selected = READOUTS[role].inputs(policy, full, lane, origins)
        return ctx, full, tr, selected, lane
    if role in post.STEPS:
        tr, selected = post.inputs(role, policy, trajectory, full, lane)
        return ctx, full, tr, selected, lane
    if role in MOMENTUM:
        from gx1.audit import native_m5_passage_momentum_v1 as momentum

        tr, selected = momentum.inputs(role, policy, trajectory, full, lane)
        return ctx, full, tr, selected, lane
    if role == "extension":
        parent = read(lane["result"])
        need(
            parent["trajectory"] == trajectory
            and parent["role"] == "scientific"
            and parent["cursor"] == parent["updates_per_arm"] == 32
            and parent["rows"] == 8192
            and parent["final_sha256"] == parent["checkpoint_sha256"]
            and parent["test_data_used"] is parent["dev_scored"] is False,
            "EXTEND_PREDECESSOR",
        )
        ck = parent["outputs"][work.CHECKPOINT]["arrays"]
        h.typed(ck, h.EVIDENCE / ROLES["scientific"] / work.CHECKPOINT)
        files[work.CHECKPOINT] = ck
        files.update({k: full["inputs"][k] for k in (*map(str, a.TRAIN), *a.TARGETS)})
        dev = read(policy[a.RESTORE.lower()]["plan"])
        need(
            dev["name"] == a.RESTORE
            and dev["years"] == list(a.DEV)
            and dev["data_result"] == full["data_result"]
            and dev["snapshot"] == full["snapshot"],
            "LATER_PLAN",
        )
        files.update({k: dev["inputs"][k] for k in (*map(str, a.DEV), "raw_tape")})
        trajectory = dict(
            parent=trajectory,
            continuation=work.schedule(full["basis"]["rows_per_partition"]),
            dev_plan=policy[a.RESTORE.lower()]["plan"],
            dev_result=policy[a.RESTORE.lower()]["result"],
            files=files.copy(),
        )
    elif role != "warm":
        prior = read(lane["result"])
        need(
            prior["trajectory"] == trajectory
            and prior["role"] == ("warm" if role == "cold" else "cold")
            and prior["cursor"] == 4
            and prior["test_data_used"] is False
            and prior["dev_scored"] is False,
            "REQUIRED_PREDECESSOR",
        )
        if role == "cold":
            item = prior["outputs"][work.CHECKPOINT]
            files[work.CHECKPOINT] = item["arrays"]
            h.typed(item["arrays"], h.EVIDENCE / ROLES["warm"] / work.CHECKPOINT)
        else:
            need(
                prior["exact_replay"] is True and work.CHECKPOINT not in files,
                "FRESH_FIT",
            )
            work.require_replay(prior, read(read(lane["plan"])["previous_result"]))
    return ctx, full, trajectory, files, lane


def qualified(ctx):
    qref = ref(ctx.qual_path)
    q = read(qref)
    h.head_clear(q["source_commit"])
    need(
        q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["real_models_or_data_loaded"] is False
        and q["cases_passed"] > 0
        and q["name"] == ctx.name
        and q["recipe"] == (signed.recipe() if ctx.name == boot.SIGNED_PILOT else pilot.recipe() if ctx.name == boot.RANK_PILOT else residual.recipe() if ctx.name == boot.POST_RESIDUAL else contrast.recipe() if ctx.name == boot.POST_CONTRAST else epoch.recipe() if ctx.name == ROLES[epoch.ROLE] else post.recipe() if ctx.name in boot.POST_HIT_STAGES else work.recipe())
        and all(ref(h.typed(b)) == b for b in q["sources"]),
        "PAIRED_SOURCES",
    )
    return qref, q


def make(role):
    if role in boot.HYBRID or role in boot.MATCHED or role in boot.FAIR or role in boot.VOL:
        from gx1.audit import native_m5_hybrid_experiment_v1 as hybrid
        return hybrid.make(role)
    if role in FRESH + H1_FRESH + H1_TOUCH + H1_T75 + H1_T75_EQUAL + H1_T75_FIRST + FRESH_FIT + H1_FRESH_FIT + H1_TOUCH_FIT + H1_T75_FIT + H1_T75_EQUAL_FIT + H1_T75_FIRST_FIT:
        from gx1.audit import native_m5_post_hit_fresh_plan_v1 as fresh_plan
        return fresh_plan.make(role)
    if role in ("sread", "oread", "diread", "difit", "mread", "rread", "h1read", "h1cal", "iread", "rfit"):
        from gx1.audit import native_m5_post_hit_state_readout_v1 as state_readout
        return state_readout.make(role)
    if role == "hread":
        from gx1.audit import native_m5_post_hit_hidden_v1 as hidden
        return hidden.make()
    if role in ("f22pc", "f23pc", "f24pc"):
        from gx1.audit import native_m5_post_hit_f22_contrast_v1 as fold_contrast
        return fold_contrast.make({"f22pc": 2022, "f23pc": 2023, "f24pc": 2024}[role])
    if role in FOLD22 + HISTORY22 + FOLD23 + HISTORY23 + FOLD24 + HISTORY24 + SPREAD:
        from gx1.audit import native_m5_post_hit_prefix_training_v1 as fold
        return fold.make(role)
    if role in TEN:
        from gx1.audit import native_m5_post_hit_ten_training_v1 as ten
        return ten.make(role)
    ctx, full, trajectory, files, lane = qualify_inputs(role)
    qref, q = qualified(ctx)
    name = ctx.name
    reboot_ref = ref(ctx.post_path)
    proof = boot.require_current_boot(
        reboot_ref, source_commit=q["source_commit"], source_qualification=qref, context=ctx
    )
    runtime = ref(side(name, "RUNTIME"))
    live = read(runtime)
    cuda.core.future_cuda_require_runtime(live)
    need(
        live["source_commit"] == q["source_commit"]
        and all(
            live[k] == proof["after"][k]
            for k in ("wsl_boot_id", "physical_windows_boot_id")
        )
        and all(
            live[k] == full["metadata"]["runtime"][k]
            for k in ("library_versions", "gpu")
        )
        and live["physical_windows_boot_id"]
        > full["metadata"]["runtime"]["physical_windows_boot_id"],
        "FRESH_RUNTIME",
    )
    plan = dict(
        schema="gx1_paired_first_passage_updates_v1",
        role=role,
        name=name,
        source_commit=q["source_commit"],
        qualification=qref,
        previous_terminal=ctx.previous_terminal,
        previous_result=None if role == pilot.ROLE else lane["result"]
        if role != "warm"
        else trajectory["initial"]["sequence"],
        parent_final=lane["final_archive"],
        reboot=reboot_ref,
        runtime=runtime,
        metadata=dict(runtime=live),
        inputs=files,
        origins=trajectory["parent"]["origins"]
        if role == "extension"
        else trajectory["origins"],
        trajectory=trajectory,
        basis=full["basis"],
        factory=full["factory"],
        snapshot=full["snapshot"],
        sequence_result=full["sequence_result"],
        scale_result=full["scale_result"],
        data_result=full["data_result"],
        output_root=str(h.EVIDENCE / name),
        output_names=[READOUTS[role].CK] if role in READOUTS else [] if role in ("cold", "mcold", "pcold") else [work.CHECKPOINT],
        maximum_invocations=1,
        updates_per_arm=signed.STEPS if role == signed.ROLE else pilot.STEPS if role == pilot.ROLE else READOUTS[role].STEPS if role in READOUTS else post.STEPS[role]
        if role in post.STEPS
        else MOMENTUM[role]
        if role in MOMENTUM
        else 48
        if role == "extension"
        else work.STEPS[role] - (work.CURSOR if role == "cold" else 0),
        execution=dict(
            guard_limits=limits(role), memory="20G", swap="512M", job_class="trainer"
        ),
        full_epoch=False,
        TEST_authorized=False,
        scaling_authorized=False,
        question="Can both restored heads transmit supervised gradients to the shared representation and reduce TRAIN prefix loss after a fresh bounded fit?",
        stop="Stop on nonfinite state, absent contact, differing replay, changed boot, policy, payload or guard. Never use qualification states for fit.",
        estimate="Full frozen 1109 batches took 587s. Allow 1-6 minutes for load, two score passes and up to 32 backward steps per arm. Hard limit 900s.",
    )

    if role == "extension":
        need(q["trajectory"] == trajectory, "FROZEN_SCHEDULE")
        plan.update(
            question="After 48 additional TRAIN steps per arm, does the frozen first-passage law improve on TRAIN prior, always UP and last sign on both reused DEV windows?",
            estimate="48 backward batches, 80 TRAIN and 413 later forward batches. Approx 10-13 minutes. Existing 870s internal deadline.",
            stop="All paired guards. Freeze and read back step 80 before DEV. No selection, no TEST, no replay.",
        )
    if role in MOMENTUM:
        from gx1.audit import native_m5_passage_momentum_v1 as momentum

        need(
            q["trajectory"] == trajectory and q["sources"] == momentum.sources(),
            "MOMENTUM_CONTRACT",
        )
        plan.update(
            blocks=trajectory["blocks"],
            panel_rows_sha256=trajectory["panel_rows_sha256"],
            dev_scored=False,
            selection=False,
            question="Does resetting only incoming exp_avg for the first four sequence readout weight rows improve +60 separation overall and in 2023 without worsening direction, prefix loss or calibration?",
            stop="Exact replay through step 36, compact parity every step, one continuation from original step 32, no qualification weights in fit. No DEV or TEST.",
            estimate="4 or 2 replay steps or 48 matched steps and frozen TRAIN scores. Internal limit 870 seconds.",
        )
    if role == residual.ROLE:
        need(q["trajectory"] == trajectory and q["recipe"] == residual.recipe(), "RESIDUAL_LOCK")
        plan.update(dev_scored=False, selection=False, question=residual.QUESTION,
                    start_dev=trajectory["start_dev"],
                    stop="Only TRAIN 2021-23 residual fit. Checkpoint before TRAIN 2024 opens. No DEV or TEST.",
                    estimate="Five existing inputs. Four CPU Newton steps. Internal limit 870 seconds.")
    if role == contrast.ROLE:
        need(q["trajectory"] == trajectory and q["recipe"] == contrast.recipe(), "CONTRAST_LOCK")
        plan.update(dev_scored=True, selection=False, question=contrast.QUESTION,
                    stop="One TRAIN fit, freeze before reused DEV. No backbone updates, TEST, threshold tuning or selection.",
                    estimate="Six cached archives and four two-dimensional Newton updates. Hard limit 870 seconds.")
    if role == signed.ROLE:
        signed.complete_plan(plan, q)
    if role == pilot.ROLE:
        plan.update(stopped_plan=lane["plan"], rank_reference=read(lane["plan"])["previous_result"],
                    probe="At step 2 require signal on the projection and eight MTF families, zero local. At step 3 require all sixteen directly.")
        pilot.complete_plan(plan, q)
    if role in post.STEPS:
        post.complete_plan(plan, q, read(ref(h.POLICY)))
    return plan


def gate(policy, p, binding, active):
    w = policy["current_work"]
    n = w["direction_low_adverse_work"]
    key = p["name"].lower()
    lane = policy[key]
    need(
        lane == n[key]
        and lane["plan"] == binding
        and lane["state"] == ("ACTIVE" if active else "PREPARED")
        and lane["remaining_invocations"] == 1
        and lane["relaunch_allowed"] is False
        and lane["execution_authorized"] is active
        and lane["training_authorized"] is policy["training_enabled"] is (active and p["role"] not in NO_FIT)
        and lane["research_fit_authorized"]
        is (active and p["role"] in (*HYBRID_FITS, "scientific", "extension", "mfit", epoch.ROLE, contrast.ROLE, residual.ROLE, pilot.ROLE, signed.ROLE, "tepoch", "tresume", "f22r", "f22pc", "f23pc", "f24pc", "hread", "sread", "oread", "diread", "difit", "mread", "rread", "h1read", "h1cal", "iread", "rfit", "h22r", "f23r", "h23r", "h23s", "f24r", "h24r", "s22r", "s23r", "s24r", *FRESH_FIT, *H1_FRESH_FIT, *H1_TOUCH_FIT, *H1_T75_FIT, *H1_T75_EQUAL_FIT, *H1_T75_FIRST_FIT))
        and p["full_epoch"] is (p["role"] in ("hys", "mxend", "mxlong", "mxtwo", "fxorig", "fxcompact", "fxlong", "fxmtf", "fxmarket", epoch.ROLE, "tepoch", "tresume", "f22r", "h22r", "f23r", "h23r", "h23s", "f24r", "h24r", "s22r", "s23r", "s24r", *FRESH_FIT, *H1_FRESH_FIT, *H1_TOUCH_FIT, *H1_T75_FIT, *H1_T75_EQUAL_FIT, *H1_T75_FIRST_FIT))
        and policy["full_epoch_training_allowed"] is (active and p["role"] in ("hys", "mxend", "mxlong", "mxtwo", "fxorig", "fxcompact", "fxlong", "fxmtf", "fxmarket", epoch.ROLE, "tepoch", "tresume", "f22r", "h22r", "f23r", "h23r", "h23s", "f24r", "h24r", "s22r", "s23r", "s24r", *FRESH_FIT, *H1_FRESH_FIT, *H1_TOUCH_FIT, *H1_T75_FIT, *H1_T75_EQUAL_FIT, *H1_T75_FIRST_FIT))
        and lane["TEST_authorized"]
        is n["TEST_authorized"]
        is policy["tf32_allowed"]
        is False
        and all(policy[k] is False for k in h.FLAGS if k not in ("training_enabled", "full_epoch_training_allowed"))
        and all(
            x["latest_terminal"] == p["previous_terminal"]
            and x["active_stage"] == (key if active else None)
            and x["active_plan"] == (binding if active else None)
            and x["prepared_plan"] == (None if active else binding)
            for x in (w, n)
        ),
        "EXACT_PAIRED_ADMISSION",
    )
    return lane


def route(binding, role, dry, args, env):
    expect = ["--plan-json", binding["path"], "--plan-sha256", binding["sha256"]] + (
        ["--preflight"] if dry else []
    )
    flags = {
        PREFIX: "true",
        PREFIX + "_ROLE": role,
        PREFIX + "_PLAN_JSON": binding["path"],
        PREFIX + "_PLAN_SHA256": binding["sha256"],
        "GX1_TRAINER_ATTENDED_STAGE_REQUIRED": "false",
        "GX1_POWER_BENCHMARK_SCOPE_JSON": "",
        "GX1_POWER_BENCHMARK_SCOPE_SHA256": "",
    }
    flags.update({"GX1_TRAINER_" + k: str(v) for k, v in limits(role).items()})
    need(
        args == expect
        and binding["path"] == str(side(ROLES[role], "PLAN"))
        and all(env.get(k) == v for k, v in flags.items())
        and all(
            k in flags or v in ("", "false")
            for k, v in env.items()
            if k.startswith("GX1_NATIVE_")
        ),
        "EXACT_ROUTE",
    )


def monitor(name, path):
    log = Path(path)
    need(
        log.parent == h.EVIDENCE
        and re.fullmatch(
            r"\." + re.escape(name) + r"\.guard\.[A-Za-z0-9]+\.log", log.name
        )
        and log.is_file()
        and log.resolve() == log
        and not log.is_symlink(),
        "SIGNED_MONITOR",
    )
    return log


def run(binding, role, dry):
    need(
        sys.dont_write_bytecode
        and Path(sys.executable).absolute() == h.REPO / ".venv/bin/python"
        and Path(sys.argv[0]).resolve() == Path(__file__).resolve(),
        "PAIRED_EXECUTABLE",
    )
    route(binding, role, dry, sys.argv[1:], os.environ)
    name = ROLES[role]
    root = h.EVIDENCE / name
    cap = cuda.guards.require_guarded_cuda_trainer_execution()
    log = monitor(name, os.environ["GX1_TRAINER_GUARD_LOG_PATH"])
    p = read(binding, side(name, "PLAN"))
    guard = a.diag.data.frozen._price_fact_dev_payload_guard(p)
    need(p == make(role) and not root.exists() and not root.is_symlink(), "FRESH_PLAN")
    policy = ref(h.POLICY)
    lane = gate(read(policy), p, binding, not dry)
    src = lane["source_archive"]
    a.diag.context.archive_verified(src, binding, "SOURCE", name=name)
    live = cuda.core.collect_future_cuda_runtime_metadata()
    cuda.core.future_cuda_runtime_matches(p["metadata"]["runtime"], live)
    scope = dict(plan_value=p, live_runtime=live)
    power = cuda.guards._native_ta_accuracy_bias_evaluation_power_proof
    execution = dict(cap, guard_log_path=str(log), power_proof_before=power(scope))
    need(
        not guard["physical_payload_opens"]
        and not guard["denied_attempts"]
        and not FIREWALL["denied_attempts"],
        "DRY_GUARD",
    )
    if dry:
        return h.publish(
            side(name, "PREFLIGHT"),
            dict(
                status=cuda.PREFLIGHT_PASS,
                plan=binding,
                execution=execution,
                source_archive=src,
            ),
        )
    check = read(lane["preflight"], side(name, "PREFLIGHT"))
    need(
        check["plan"] == binding
        and check["status"] == cuda.PREFLIGHT_PASS
        and check["source_archive"] == src,
        "VERIFIED_PREFLIGHT",
    )
    cuda.monitor_exit(monitor(name, check["execution"]["guard_log_path"]), True)
    root.mkdir()
    claim = h.publish(
        root / "CLAIM.json",
        dict(
            plan=binding,
            policy=policy,
            execution=execution,
            source_archive=src,
            preflight=lane["preflight"],
            remaining_invocations=0,
            TEST_authorized=False,
        ),
    )
    start = time.monotonic()
    base = dict(
        plan=binding,
        claim=claim,
        remaining_invocations=0,
        relaunch_allowed=False,
        test_data_used=False,
    )

    def timeout(*_):
        raise TimeoutError("PAIRED_DEADLINE")

    old = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(limits(role)["MODEL_MAX_WALL_SECONDS"])
    try:
        guard["enabled"] = True
        if role in FRESH + H1_FRESH + H1_TOUCH + H1_T75 + H1_T75_EQUAL + H1_T75_FIRST + FRESH_FIT + H1_FRESH_FIT + H1_TOUCH_FIT + H1_T75_FIT + H1_T75_EQUAL_FIT + H1_T75_FIRST_FIT:
            from gx1.audit import native_m5_post_hit_fresh_training_v1 as fresh
            out = fresh.measure(p, guard)
        elif role in boot.VOL:
            from gx1.audit import native_m5_volatility_v1 as hybrid
            out = hybrid.measure(p, guard)
        elif role in boot.FAIR:
            from gx1.audit import native_m5_hybrid_fair_v1 as hybrid
            out = hybrid.measure(p, guard)
        elif role in boot.MATCHED:
            from gx1.audit import native_m5_hybrid_matched_v1 as hybrid
            out = hybrid.measure(p, guard)
        elif role in boot.HYBRID:
            from gx1.audit import native_m5_hybrid_experiment_v1 as hybrid
            out = hybrid.measure(p, guard)
        elif role == "rfit":
            from gx1.audit import native_m5_post_hit_recheck_fit_v1 as recheck_fit
            out = recheck_fit.measure(p, guard)
        elif role == "iread":
            from gx1.audit import native_m5_post_hit_indicator_first_v1 as indicators
            out = indicators.measure(p, guard)
        elif role in ("rread", "h1read", "h1cal"):
            from gx1.audit import native_m5_post_hit_rolling_readout_v1 as rolling
            out = rolling.measure(p, guard)
        elif role == "mread":
            from gx1.audit import native_m5_post_hit_move_readout_v1 as movement
            out = movement.measure(p, guard)
        elif role == "difit":
            from gx1.audit import native_m5_post_hit_di_close_v1 as di_close
            out = di_close.fit_price(p, guard)
        elif role == "diread":
            from gx1.audit import native_m5_post_hit_side_prior_v1 as direct
            out = direct.fit_direct(p, guard)
        elif role in ("sread", "oread"):
            from gx1.audit import native_m5_post_hit_state_readout_v1 as state_readout
            out = state_readout.measure(p, guard)
        elif role == "hread":
            from gx1.audit import native_m5_post_hit_hidden_v1 as hidden
            out = hidden.measure(p, guard)
        elif role in ("f22pc", "f23pc", "f24pc"):
            from gx1.audit import native_m5_post_hit_f22_contrast_v1 as fold_contrast
            out = fold_contrast.measure(p, guard)
        elif role in FOLD22:
            from gx1.audit import native_m5_post_hit_prefix_training_v1 as fold
            out = fold.measure(p, guard)
        elif role in TEN + HISTORY22 + FOLD23 + HISTORY23 + FOLD24 + HISTORY24 + SPREAD:
            from gx1.audit import native_m5_post_hit_ten_training_v1 as ten
            out = ten.measure(p, guard)
        elif role == signed.ROLE:
            out = signed.measure(p, guard)
        elif role == pilot.ROLE:
            out = pilot.measure(p, guard)
        elif role in READOUTS:
            out = READOUTS[role].measure(p, guard)
        elif role == epoch.ROLE:
            out = epoch.measure(p, guard)
        elif role in post.STEPS:
            out = post.measure(p, guard)
        elif role in MOMENTUM:
            from gx1.audit import native_m5_passage_momentum_v1 as momentum

            out = momentum.measure(p, guard)
        else:
            out = (
                work.extend(p, guard) if role == "extension" else work.measure(p, guard)
            )
        guard["enabled"] = False
        end = power(scope)
        need(
            out["updates_per_arm"] == p["updates_per_arm"]
            and (hybrid.valid_updates(role, out) if role in boot.HYBRID or role in boot.MATCHED or role in boot.FAIR or role in boot.VOL else
                 out["optimizer_updates"] == (2 if role in FRESH_FIT + H1_FRESH_FIT + H1_TOUCH_FIT + H1_T75_FIT + H1_T75_EQUAL_FIT + H1_T75_FIRST_FIT else 6 if role in FRESH + H1_FRESH + H1_TOUCH + H1_T75 + H1_T75_EQUAL + H1_T75_FIRST else 24 if role in ("rread", "h1read") else 6 if role in ("mread", "h1cal", "iread") else 3 if role in ("difit", "rfit") else 15 if role == "diread" else 30 if role == "oread" else 45 if role == "sread" else 3 if role == "hread" else 1 if role in READOUTS or role in TEN + FOLD22 + HISTORY22 + FOLD23 + HISTORY23 + FOLD24 + HISTORY24 + SPREAD + ("f22pc", "f23pc", "f24pc") else 4 if role in post.STEPS else 2) * p["updates_per_arm"])
            and ref(h.POLICY) == policy
            and p == make(role)
            and not guard["denied_attempts"]
            and not FIREWALL["denied_attempts"]
            and set(guard["physical_payload_opens"])
            == {v["path"] for v in p["inputs"].values()}
            | {str(root / k) for k in p["output_names"]},
            "PAIRED_BOOKEND",
        )
        result = h.publish(
            root / "RESULT.json",
            dict(
                out,
                plan=binding,
                claim=claim,
                payload=guard,
                source_unchanged=True,
                power_proof_after=end,
            ),
        )
    except BaseException as exc:
        h.publish(
            root / "TERMINAL.json",
            dict(
                base,
                status="ABORTED",
                exit_code=1,
                failure=str(exc) or type(exc).__name__,
                wall_seconds=time.monotonic() - start,
            ),
        )
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    return h.publish(
        root / "TERMINAL.json",
        dict(
            base,
            status="COMPLETE",
            exit_code=0,
            result=result,
            source_unchanged=True,
            wall_seconds=time.monotonic() - start,
        ),
    )


def check_terminal(term, claim, dry, *, binding, policy, lane, preflight_key):
    """Only a single consumed terminal may associate two distinct guarded calls."""
    need(
        term["plan"] == claim["plan"] == dry["plan"] == binding
        and claim["policy"] == policy
        and claim["source_archive"] == dry["source_archive"] == lane["source_archive"]
        and claim[preflight_key] == lane[preflight_key]
        and dry["status"] == cuda.PREFLIGHT_PASS
        and claim["execution"]["guard_log_path"] != dry["execution"]["guard_log_path"]
        and term["test_data_used"]
        is term["relaunch_allowed"]
        is claim["TEST_authorized"]
        is False
        and all(
            type(rec["remaining_invocations"]) is int
            and rec["remaining_invocations"] == 0
            for rec in (term, claim)
        )
        and type(term["exit_code"]) is int
        and (
            (
                term["status"] == "COMPLETE"
                and term["exit_code"] == 0
                and term["source_unchanged"] is True
                and "result" in term
                and "failure" not in term
            )
            or (
                term["status"] == "ABORTED"
                and term["exit_code"] == 1
                and "result" not in term
                and isinstance(term.get("failure"), str)
                and term["failure"].strip()
            )
        ),
        "PAIRED_TERMINAL",
    )


def archive(role, final):
    h.capped()
    name = ROLES[role]
    binding = ref(side(name, "PLAN"))
    p = read(binding)
    need(p == make(role), "ARCHIVE_PLAN")
    root = Path(p["output_root"])
    refs = [binding]
    if not final:
        ctx = boot.passage_boot(name)
        if role in boot.HYBRID or role in boot.MATCHED or role in boot.FAIR or role in boot.VOL or role in FRESH + H1_FRESH + H1_TOUCH + H1_T75 + H1_T75_EQUAL + H1_T75_FIRST + FRESH_FIT + H1_FRESH_FIT + H1_TOUCH_FIT + H1_T75_FIT + H1_T75_EQUAL_FIT + H1_T75_FIRST_FIT + TEN + FOLD22 + HISTORY22 + FOLD23 + HISTORY23 + FOLD24 + HISTORY24 + SPREAD + ("f22pc", "f23pc", "f24pc", "hread", "sread", "oread", "diread", "difit", "mread", "rread", "h1read", "h1cal", "iread", "rfit"):
            refs += [p["qualification"], *read(p["qualification"])["sources"], p["runtime"],
                     *p["evidence"], *boot.boot_archive_refs(p["reboot"], context=ctx)]
            return a.diag.bundle("SOURCE", binding, refs, name=name)
        if role in READOUTS:
            refs.extend(p["trajectory"]["evidence"])
        if role == signed.ROLE:
            tr = p["trajectory"]
            refs.extend([tr["initial_plan"], tr["initial_result"], tr["epoch_result"], tr["walk"], p["order_result"], p["lead_result"]])
        if role == pilot.ROLE:
            tr = p["trajectory"]
            refs.extend([p["stopped_plan"], tr["initial_plan"], tr["initial_result"], tr["epoch_result"], p["order_result"], p["lead_result"]])
        if role in post.STEPS:
            tr = p["trajectory"]
            refs.extend([tr["initial_plan"], p["order_result"], p["lead_result"]])
            if role in ("pcold", epoch.ROLE):
                refs.append(tr["initial_result"])
            if role == epoch.ROLE:
                refs.extend([tr["dev_plan"], tr["dev_result"], tr["rehearsal"]])
        if role in MOMENTUM:
            tr = p["trajectory"]
            refs.extend([tr["start_result"], tr["control_result"], tr["early_plan"]])
            if role != "mwarm":
                refs.append(tr["early_result"])
        if role == "extension":
            tr = p["trajectory"]
            refs.extend([tr["dev_plan"], tr["dev_result"]])
        refs.extend(
            [
                p["qualification"],
                *read(p["qualification"])["sources"],
                p["runtime"],
                p["rank_reference"] if role == pilot.ROLE else p["previous_result"],
                p["parent_final"],
                *p["origins"].values(),
                p["sequence_result"],
                p["scale_result"],
                p["data_result"],
                p["snapshot"],
                *boot.boot_archive_refs(p["reboot"], context=ctx),
            ]
        )
    else:
        term = ref(root / "TERMINAL.json")
        t = read(term)
        claim = read(t["claim"], root / "CLAIM.json")
        policy = ref(h.POLICY)
        lane = gate(read(policy), p, binding, True)
        pre = read(claim["preflight"], side(name, "PREFLIGHT"))
        check_terminal(
            t,
            claim,
            pre,
            binding=binding,
            policy=policy,
            lane=lane,
            preflight_key="preflight",
        )
        refs.extend(
            [
                term,
                t["claim"],
                claim["policy"],
                claim["preflight"],
                claim["source_archive"],
                ref(h.EVIDENCE / (name + "_RUN.log")),
            ]
        )
        for rec in (claim, pre):
            log = monitor(name, rec["execution"]["guard_log_path"])
            cuda.monitor_exit(log, rec is not claim or t["status"] == "COMPLETE")
            refs.append(ref(log))
        if t["status"] == "COMPLETE":
            result = read(t["result"], root / "RESULT.json")
            need(
                t["exit_code"] == 0
                and result["plan"] == binding
                and result["claim"] == t["claim"]
                and result["source_unchanged"] is True
                and set(result["outputs"]) == set(p["output_names"])
                and result["updates_per_arm"] == p["updates_per_arm"],
                "FINAL_OUTPUTS",
            )
            refs.append(t["result"])
            for k, v in result["outputs"].items():
                h.typed(v["arrays"], root / k)
                refs.append(v["arrays"])
    return a.diag.bundle("FINAL" if final else "SOURCE", binding, refs, name=name)


if __name__ == "__main__":
    stage = os.environ[PREFIX + "_ROLE"]
    print(
        run(ref(side(ROLES[stage], "PLAN")), stage, sys.argv[-1] == "--preflight"),
        flush=True,
    )
