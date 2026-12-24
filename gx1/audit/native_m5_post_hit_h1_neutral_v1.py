"""Does the trained orientation improve the frozen two-sided activity forecast?"""

import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_post_hit_h1_probe_v1 as parent
from gx1.audit import native_m5_post_hit_rolling_swap_v1 as swap
from gx1.audit.native_m5_post_hit_h1_score_v1 import rechecks

x, r, h, ref, read, need = swap.x, swap.r, swap.h, swap.ref, swap.read, swap.need
boot, diag = swap.boot, swap.diag
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_NEUTRAL_20261224_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="b8e8703c03e5327c955ebb58556c148e224617b7fcde89ea5e07a50fcfea0cb2",
)
FROZEN = dict(
    path=str(h.EVIDENCE / boot.H1READ / "TERMINAL.json"),
    sha256="7dfb7a9804900e8f71a6a830ed0bd1c1fc47b60028f7c66662111b4e7f146166",
)
ARMS = ("range", "sequence")


def protocol():
    return dict(
        scope="H1_NEUTRAL 001. Replay both frozen H1READ 003 arms once per TRAIN year. CPU only. H1CAL 004 took 37 s for the same inputs and a refit.",
        gate={
            "question": "Does the orientation of the H1READ 003 frozen sequence improve forecasts beyond its own expected movement and two-sided activity?",
            "control": "At each issue average the six-state distribution with its UP/DOWN mirror. Exchange only up_only with down_only and up_down with down_up. Preserve neither, both-touched mass, tied first and total activity exactly to 1e-13. Neutral UP given a unique first is always 0.5. Ties have no direction. Repeat for the frozen M5 range reference.",
            "coverage": "Use original July-December TRAIN 2022, 2023 and 2024, including 2024 separately. Same M5 closes, twelve complete future M5 bars, H1 ATR14 already closed at issue. Check hashes, raw first order, masks, start and end clocks, frozen earlier fits and coefficients. Match original later H1READ primary, joint, month and market reports to 1e-12. Reused development windows only.",
            "test": "For the sequence versus its own neutral forecast require the five H1READ panels in each year: each touch, UP given unique first and the opposite touch after each signed 15-minute move of at least one previously closed H1 ATR14. Require AUC above both 0.5 and neutral with positive lower bounds, lower Brier and log loss with negative paired upper bounds. Also require lower joint losses and no higher ten-bin calibration error or supported group with worse AUC and both losses worse. Retain H1READ prior hurdles in the original rule. All gates conjunctive. Report each violation.",
            "evidence": "Both outcomes must each have at least 100 rows across at least eight UTC weeks per primary panel. Same paired 10000 draws in contiguous four-week UTC blocks per year, seed 20261221, central 95% intervals. Missing support or bounds is unresolved. Insufficient descriptive cells cannot support a claim.",
            "detail": "Report the mean marginal Brier difference and its exact split into directional forecast magnitude and agreement with the observed sign. Compare the orientation gains in sequence and range with the same paired blocks. Report BOTH and first given one touch only, direction after each earlier move and preissued rechecks at first hit on their own fresh hours as descriptive evidence. No post hoc filter, choice or retuning.",
            "stop": "No training, new models, DEV, TEST, scaling, trading, threshold change or selection. This audit cannot reopen H1_SCORE or establish economic value.",
        },
        states=list(x.task.STATES),
        seed=r.blocks.SEED,
        draws=r.blocks.DRAWS,
        block=r.blocks.BLOCK,
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    d = program["decade"]
    prev = x.pool.scored.check.closed(policy, parent.NAME, PARENT)
    last = read(prev["result"])
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and q["protocol"] == protocol()
        and d["h1_neutral_gate"] == protocol()["gate"]
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not d["scaling_authorized"]
        and goal["automatic_offline"]["train_on_train"]
        and work["latest_terminal"]
        == PARENT
        == goal["evidence"]["post_hit_h1_probe"]["terminal"]
        and prev["result"]
        == d["h1_probe_evidence"]
        == goal["evidence"]["post_hit_h1_probe"]["result"]
        and last["plan"] == prev["plan"]
        and last["source_unchanged"]
        and last["decision"]
        == parent.verdict(last["pages"])
        == dict(status="CONTACT_ONLY", stops=[])
        and not last["optimizer_updates"]
        and not last["test_data_used"],
        "NEUTRAL_SCOPE",
    )
    frozen = x.pool.scored.check.closed(policy, boot.H1READ, FROZEN)
    pl, original = read(frozen["plan"]), read(frozen["result"])
    ck = original["outputs"][r.ROLL_CK]["arrays"]
    h.typed(ck, h.EVIDENCE / boot.H1READ / r.ROLL_CK)
    inputs = {**pl["inputs"], r.ROLL_CK: ck}
    need(
        FROZEN == goal["evidence"]["post_hit_h1read"]["terminal"]
        and frozen["result"]
        == d["h1read_evidence"]
        == goal["evidence"]["post_hit_h1read"]["result"]
        and original["plan"] == frozen["plan"]
        and original["claim"] == frozen["claim"]
        and original["decision"] == x.decision(original["pages"])
        and original["decision"]["status"] == "FAIL"
        and pl["trajectory"]["recipe"] == x.recipe(r.H1READ)
        and original["trajectory"] == pl["trajectory"]
        and pl["previous_result"] == d["fresh_scale_evidence"]
        and pl["rread_result"] == d["rread_evidence"]
        and pl["inputs"] == read(goal["evidence"]["post_hit_rread"]["plan"])["inputs"]
        and len({v["path"] for v in inputs.values()}) == len(inputs) == 23
        and original["matched_inputs_unchanged"]
        and original["source_unchanged"]
        and not original["payload"]["denied_attempts"]
        and not pl["TEST_authorized"]
        and not any(
            original[k]
            for k in (
                "dev_scored",
                "selection",
                "test_data_used",
                "scaling_authorized",
                "sequence_updates",
            )
        ),
        "NEUTRAL_FROZEN",
    )
    for lane, name in ((prev, parent.NAME), (frozen, boot.H1READ)):
        diag.context.archive_verified(
            lane["final_archive"], lane["plan"], "FINAL", name=name
        )
    evidence = [
        q["host_observation"],
        *pl["evidence"],
        *(frozen[k] for k in ("terminal", "plan", "claim", "result", "final_archive")),
    ]
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=prev["plan"],
        parent_result=prev["result"],
        parent_final=prev["final_archive"],
        frozen_plan=frozen["plan"],
        frozen_result=frozen["result"],
        evidence=evidence,
        folds=pl["folds"],
        source_spec=pl["source_spec"],
        source_metadata=pl["source_metadata"],
        years=list(x.m.grad.YEARS),
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        expected_boot=read(q["host_observation"])["boot"],
        maximum_invocations=1,
        model_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        scaling_authorized=False,
        dev_scored=False,
        TEST_authorized=False,
    )


def symmetric(q):
    """Average opposite outcomes without changing no-hit, single or both mass."""
    if not (
        q.ndim == 2
        and q.shape[1] == 6
        and len(q)
        and q.dtype == np.float64
        and np.isfinite(q).all()
        and (q > 0).all()
        and np.allclose(q.sum(1), 1.0, atol=1e-13, rtol=0)
    ):
        raise ValueError("NEUTRAL_PROBABILITIES")
    z = (q + q[:, [0, 2, 1, 4, 3, 5]]) / 2
    need(
        np.array_equal(z[:, [0, 5]], q[:, [0, 5]])
        and np.array_equal(z[:, 1], z[:, 2])
        and np.array_equal(z[:, 3], z[:, 4])
        and np.allclose(q[:, 3:].sum(1), z[:, 3:].sum(1), atol=1e-13, rtol=0)
        and np.allclose(q[:, 1:3].sum(1), z[:, 1:3].sum(1), atol=1e-13, rtol=0),
        "NEUTRAL_MASS",
    )
    return z


def direction(state, pair, week, wt, report):
    """For two binary events, mean squared error change = half-gap² minus signed agreement."""
    full = state >= 0
    y = np.column_stack(
        [np.isin(state[full], x.EVENTS[k][0]) for k in ("up", "down")]
    ).astype(np.float64)
    prob = np.stack(
        [pair[full][:, :, x.EVENTS[k][0]].sum(2) for k in ("up", "down")], axis=2
    )
    errors = ((prob - y[:, None, :]) ** 2).mean(2)
    half = (prob[:, 1, 0] - prob[:, 1, 1]) / 2
    aligned = half * (y[:, 0] - y[:, 1])
    change = half**2 - aligned
    score = r.losses(errors, week[full], wt)
    need(
        np.allclose(prob[:, 0, 0], prob[:, 1].mean(1), rtol=0, atol=1e-13)
        and np.allclose(change, errors[:, 1] - errors[:, 0], rtol=0, atol=1e-13)
        and all(
            abs(score[k] - sum(report[side]["brier"][k] for side in ("up", "down")) / 2)
            < 1e-12
            for k in ("control", "trial", "delta")
        ),
        "NEUTRAL_DIRECTION",
    )
    return change, dict(
        score, magnitude=float((half**2).mean()), agreement=float(aligned.mean())
    )


def assess(
    sub, state, pair, back, week, wt, fold, year, replay, prior, expected, later
):
    """Use identical times, complete-hour masks and block draws for both arms."""
    pages, changes = {}, []
    for col, arm in enumerate(ARMS):
        q = pair[:, col]
        arm0 = ("control", "trial")[col]
        control = symmetric(q)
        compared = np.stack((control, q), axis=1)
        page = x.assess(
            sub, state, compared, prior, back, fold, year, expected, first_monthly=True
        )
        main = page["primary"]
        for k in x.MAIN:
            now, old = main[k], replay["primary"][k]
            need(
                now["n"] == old["n"]
                and now["positive"] == old["positive"]
                and all(
                    abs(now[t]["trial"] - old[t][arm0]) < 1e-12
                    for t in ("brier", "log_loss")
                ),
                "NEUTRAL_ORIGINAL",
            )
        first = main["first"]
        need(
            first["control_auc"] == 0.5
            and first["calls"][0] == first["true_negative"][0] == 0
            and first["brier"]["control"] == 0.25,
            "NEUTRAL_NO_CALL",
        )
        change, page["direction"] = direction(state, compared, week, wt, main)
        changes.append(change)
        page["extra"] = {
            k: x.panel(state, compared, week, prior, *ev, wt)
            for k, ev in swap.EXTRA.items()
        }
        for k, sign in (("after_up", 1), ("after_down", -1)):
            idx = back == sign
            page["extra"][k] = x.panel(
                state[idx], compared[idx], week[idx], prior, *x.EVENTS["first"], wt
            )
        pages[arm] = page
    pages["difference"] = r.paired(changes[1] - changes[0], week[state >= 0], wt)
    # A neutral tie is never assigned a side. Only recheck the two original arms.
    gap = (pair[:, :, 1] + pair[:, :, 3]) - (pair[:, :, 2] + pair[:, :, 4])
    need((gap[np.isin(state, (1, 2, 3, 4))] != 0).all(), "NEUTRAL_FIRST_TIE")
    pairs = rechecks(sub["issue"], gap, later)
    for item in pairs.values():
        item["range"] = item.pop("control")
        item["sequence"] = item.pop("shared")
    pages["rechecks"] = pairs
    return pages


def verdict(pages):
    need(set(pages) == {"2022", "2023", "2024"}, "NEUTRAL_YEARS")
    result = {arm: x.decision({y: v[arm] for y, v in pages.items()}) for arm in ARMS}
    result["status"] = result["sequence"]["status"]
    return result


def measure(p, guard):
    return swap.measure(p, guard, probe=assess, decide=verdict, h1=True)


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "NEUTRAL_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "NEUTRAL_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
