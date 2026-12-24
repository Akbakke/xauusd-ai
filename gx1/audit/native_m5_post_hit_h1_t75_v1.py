"""Compare 0.75 against 1.00 H1 ATR on identical earlier-only M5 issues."""

import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import native_m5_post_hit_h1_touch_v1 as touch

h, ref, read, need, diag, boot = (
    touch.h,
    touch.ref,
    touch.read,
    touch.need,
    touch.diag,
    touch.boot,
)
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_20261224_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
FILE, YEARS, verdict = touch.FILE, touch.YEARS, touch.verdict
STOP = "M5_FIRST_PASSAGE_H1TOUCH23R_20261224_001"
PARENT = dict(
    path=str(h.EVIDENCE / STOP / "GUARD_STOP.json"),
    sha256="1aeb9ca2f99dfc1267cb583bbe34e18aa4632d1ee57ebf9f22eb1ed75ab74049",
)


def protocol():
    gate = dict(
        question="Does a fixed reduction in both hourly distances admit more moves on the same earlier TRAIN issues without treating incomplete, quiet or ambiguous outcomes as directional wins?",
        change="Only the two inclusive hourly touch distances change to 0.75 times the latest fully closed H1 Wilder ATR14 from the issue M5 close. Use the same twelve future M5 bars. UP and DOWN each count even if both occur. A same-bar first has unknown order. Neither is 00 and incomplete is masked on both. Keep local quiet below 0.50 of the full H1 ATR and all original path losses and clocks unchanged.",
        control="One source pass. Verify original H1_TOUCH and H1_PREFIX at 1.00 on identical axes and visits. Require unchanged coverage and quiet labels, nested touches on each side, first hits no later and correct side and order against raw extrema and leads at 0.75. Reconcile every state, ties, and counts. Report added hits and changes to two-sided paths. Require strictly more UP, DOWN and unique firsts on each prefix. No threshold search or target class quota.",
        loss=touch.protocol()["gate"]["loss"],
        later="New target prior, frozen baseline and matched WARM and COLD precede a new paired epoch. Initial controls, visits, all genuine features and five clocks stay fixed. Require direction beyond activity and matched detached fitting. Estimate quiet and reversals separately. These two forecasts cannot identify the joint events. No scale, DEV, TEST or trading.",
    )
    return dict(
        scope="H1_T75 001. TRAIN targets and gradients only.",
        gate=gate,
        side=gate["change"],
        distance=0.75,
        quiet_fraction=0.50,
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    work = policy["current_work"]
    node = work["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    program = goal["direction_program"]
    d = program["decade"]
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and d["h1_t75_gate"] == protocol()["gate"]
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and not q["real_models_or_data_loaded"]
        and q["cases_passed"] > 0
        and q["sources"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and not program["launch_authority"]
        and not d["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"],
        "T75_SCOPE",
    )
    stop = read(PARENT)
    failed = policy[STOP.lower()]
    archive = failed["guard_stop_archive"]
    need(
        failed == node[STOP.lower()]
        and failed["terminal"] == work["latest_terminal"] == PARENT
        and failed["state"] == stop["status"] == "FAILED_CONSUMED"
        and failed["result"] is None
        and not stop["worker_result_present"]
        and failed["plan"] == stop["plan"]
        and failed["claim"] == stop["claim"]
        and failed["remaining_invocations"] == stop["remaining_invocations"] == 0
        and not stop["relaunch_allowed"]
        and not stop["test_data_used"]
        and archive["sha256"]
        == "11ecc63b4fe103c0cb4dd94cb492f8447608f3b64b361389ea450ab18fc0f89c",
        "T75_STOP",
    )
    diag.context.archive_verified(archive, stop["plan"], "GUARD_STOP_FINAL", name=STOP)
    e = goal["evidence"]["post_hit_h1_touch"]
    lane = touch.base.v.pool.scored.check.closed(policy, touch.NAME, e["terminal"])
    pl, out = read(lane["plan"]), read(lane["result"])
    need(
        all(e[k] == lane[k] for k in ("plan", "result", "final_archive"))
        and lane["result"] == d["h1_touch_evidence"]
        and pl["protocol"] == touch.protocol()
        and out["decision"] == verdict(out["pages"])
        and out["source_unchanged"]
        and out["claim"] == lane["claim"]
        and out["plan"] == lane["plan"]
        and not out["payload"]["denied_attempts"]
        and pl["reference_result"] == d["h1_prefix_evidence"]
        and pl["maximum_invocations"] == 1
        and len(pl["inputs"]) == 16
        and pl["years"] == list(YEARS)
        and pl["output_names"] == [FILE]
        and not pl["TEST_authorized"]
        and not any(
            out[k]
            for k in (
                "model_forwards",
                "optimizer_updates",
                "training_authorized",
                "selection",
                "dev_scored",
                "test_data_used",
                "scaling_authorized",
            )
        ),
        "T75_CONTROL",
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=touch.NAME
    )
    return dict(
        pl,
        name=NAME,
        output_root=str(ROOT),
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=stop["plan"],
        parent_result=None,
        parent_final=archive,
        control_result=lane["result"],
        expected_boot=read(q["host_observation"])["boot"],
        evidence=[
            q["host_observation"],
            stop["claim"],
            lane["plan"],
            lane["terminal"],
            lane["result"],
            lane["final_archive"],
            *pl["evidence"],
        ],
    )


def retarget(t, prices, rows, atr, cutoff, old):
    """Retain the original 24-hour purge and quiet scale on later TRAIN issues."""
    need(t[rows[-1]] + touch.old.moves.decade.DAY < cutoff, "T75_MATURITY")
    z, audit = touch.base.t75(t, prices, rows, atr, cutoff, old, return_targets=True)
    full = z["seen"].all(1)
    i = rows[full]
    bars = i[:, None] + np.arange(1, 13)
    high = np.maximum(prices[i, 3], prices[bars, 1].max(1))
    low = np.minimum(prices[i, 3], prices[bars, 2].min(1))
    quiet = (high - low) < 0.5 * atr[i]
    prior = old["state"][full]
    need(
        np.all(prior[quiet] == 0) and np.all(z["state"][full][quiet] == 0),
        "T75_QUIET",
    )
    neither, u, d, ud, du, same = audit["full_states"]
    both = ud + du + same
    unique = audit["unique_first"]
    return z, dict(
        target_sha256=audit["target_sha256"],
        full=len(i),
        incomplete=audit["incomplete"],
        unique=unique,
        ambiguous=same,
        up=u + both,
        down=d + both,
        both=both,
        neither=neither,
        quiet=int(quiet.sum()),
        up_only=u,
        down_only=d,
        up_down=ud,
        down_up=du,
        first_up=u + ud,
        first_down=d + du,
        added_up=audit["added_up"],
        added_down=audit["added_down"],
        added_either=audit["added_either"],
        delta_unique=unique - int(((prior >= 1) & (prior <= 4)).sum()),
        delta_ambiguous=same - int((prior == 5).sum()),
        delta_both=both - int((prior >= 3).sum()),
    )


def rolling_pairs(arrays, logits, targets):
    from gx1.audit import native_m5_post_hit_h1_score_v1 as h1

    return {
        k: h1.rechecks(arrays[k]["issue"], logits[k], targets[k], marginal=True)
        for k in h1.score.metrics.YEARS
    }


def measure(p, guard):
    out = touch.base.measure(p, guard, touch=touch, relabel=touch.base.t75)
    control = read(p["control_result"])
    need(out["annual"] == control["annual"], "T75_BASELINE")
    for cut, page in out["pages"].items():
        ref_page = control["pages"][cut]
        prior = read(p["reference_result"])["pages"][cut]
        s, old = page["support"], ref_page["support"]
        # For a purged prefix use even the worst possible allocation of the removed tail.
        unique = sum(v["unique_first"] for y, v in out["comparison"].items() if y < cut)
        need(
            all(page[k] == ref_page[k] for k in ("rows", "batches", "tails"))
            and s[0] == old[0]
            and s[1] < old[1]
            and s[4] >= old[4]
            and all(s[k] + s[4] > old[k] + old[4] for k in (2, 3))
            and unique - p["folds"][cut]["axis"]["excluded_tail"]
            > prior["up"] + prior["down"],
            "T75_PREFIX:" + cut,
        )
    return out


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "T75_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "T75_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
