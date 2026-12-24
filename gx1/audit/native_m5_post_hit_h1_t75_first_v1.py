"""Qualify conditional first-side labels at the frozen 0.75 H1 ATR14 distance."""

import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_post_hit_h1_prefix_v1 as base
from gx1.audit import native_m5_post_hit_h1_t75_turns_v1 as previous
from gx1.audit import native_m5_post_hit_h1_t75_v1 as touch

h, ref, read, need, diag, boot = base.h, base.ref, base.read, base.need, base.diag, base.boot
FILE, YEARS, verdict, first75 = base.FILE, base.YEARS, base.verdict, base.first75
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_FIRST_20261224_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(path=str(previous.ROOT / "TERMINAL.json"), sha256="8e98a6034ec22fbdc0f6026d9fc390ff30021283994bf278488fe770644581a0")


def protocol():
    return dict(
        scope="Conditional first side on the three mature TRAIN prefixes, no model calls or updates.",
        side="At each M5 close, 0.75 times the latest closed H1 ATR14. Next 12 observed M5 bars. UP first 1, DOWN first 0. Incomplete, neither and simultaneous firsts -1.",
        loss=base.protocol()["loss"],
        gate={
            "question": "Can the existing conditional first-direction task at a 0.75 H1 ATR14 distance restore both orders of double touches and exactly preserve the three mature TRAIN schedules before 2022, 2023 and 2024?",
            "change": "Only the symmetric distance changes from 1.00 to 0.75 versus H1_PREFIX. Use latest fully closed H1 Wilder ATR14 at each M5 close. Among the next twelve M5 bars encode UP first 1, DOWN first 0. Both in distinct bars retain their first direction. Same-bar firsts, neither and incomplete windows stay masked at -1 only for this loss. No marginal probabilities inferred from the conditional score.",
            "control": "Regenerate raw first leads and both orders. Require identical T75 target hashes, quiet labels, touch counts, H1_PREFIX chronology, inputs, 24-hour purge, 424746 visits and all 1661 batches. Reload one int8 side per row. Compute conditional earlier-only odds and verify nominal-256 masked BCE and all derivatives. Count empty and one-sided batches for training admission.",
            "stop": "Stop on any mismatch, missing first sign in a prefix, nonfinite value, nonzero masked derivative, gradient error over 1e-14 or loss mismatch over 1e-12 relative. Report support issues before training. No model calls, updates, threshold changes, selection, scale, DEV, TEST or trading.",
            "later": "Before any fit require a fresh frozen INITIAL, then qualified paired WARM and COLD. Preserve all original losses, families and M5 to D1. Compare shared against detached, frozen T75 and trailing-hour direction, both recalls, bias, first and both-leg performance with paired blocks and 2024 separately. No scaling on reused TRAIN evidence.",
        },
    )


def sources(policy):
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    d = goal["direction_program"]["decade"]
    refs = []

    def closed(owner, tag):
        item = goal["evidence"]["post_hit_" + tag]
        lane = base.v.pool.scored.check.closed(policy, owner.NAME, item["terminal"])
        spec, out = read(lane["plan"]), read(lane["result"])
        need(
            all(item[k] == lane[k] for k in ("plan", "result", "final_archive"))
            and lane["result"] == d[tag + "_evidence"] and spec["protocol"] == owner.protocol()
            and spec["maximum_invocations"] == 1 and not spec["TEST_authorized"]
            and out["plan"] == lane["plan"] and out["claim"] == lane["claim"] and out["source_unchanged"]
            and out["decision"] == owner.verdict(out["pages"]) and not out["payload"]["denied_attempts"]
            and not any(out[k] for k in ("model_forwards", "optimizer_updates", "training_authorized",
                                         "selection", "dev_scored", "test_data_used", "scaling_authorized")),
            "FIRST75_SOURCE:" + tag,
        )
        diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=owner.NAME)
        refs.extend(lane[k] for k in ("terminal", "plan", "claim", "result", "final_archive"))
        return lane, spec, out

    parent, _, last = closed(previous, "h1_t75_turns")
    baseline, spec, original = closed(base, "h1_prefix")
    marginal, smaller, narrow = closed(touch, "h1_t75")
    need(
        parent["terminal"] == work["latest_terminal"] == PARENT and last["decision"]["status"] == "FAIL"
        and original["decision"] == narrow["decision"] and original["decision"]["status"] == "TARGET_ONLY"
        and original["annual"] == narrow["annual"] and smaller["reference_result"] == baseline["result"]
        and all(spec[k] == smaller[k] for k in ("years", "axes", "inputs", "folds", "source_spec", "source_metadata",
                                                "label_result", "m5_targets", "frozen_targets"))
        and len(spec["inputs"]) == 16 and spec["years"] == list(YEARS) and spec["output_names"] == [FILE]
        and all(v["schedule"] == base.old.prefix.init.cold.batches(spec["axes"], v["axis"])
                for v in spec["folds"].values())
        and not any(spec[k] for k in ("training_authorized", "optimizer_updates", "selection", "dev_scored", "model_forwards")),
        "FIRST75_MATCH",
    )
    return dict(
        spec, reference_result=baseline["result"], touch_result=marginal["result"],
        parent_terminal=PARENT, parent_plan=parent["plan"], parent_result=parent["result"],
        parent_final=parent["final_archive"], evidence=refs + spec["evidence"],
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    program = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]["direction_program"]
    need(
        q["name"] == NAME and q["source_commit"] == head and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"] and q["sources"] and all(ref(h.typed(s)) == s for s in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and program["decade"]["h1_t75_first_gate"] == protocol()["gate"]
        and not program["launch_authority"] and not program["decade"]["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"],
        "FIRST75_SCOPE",
    )
    p = sources(policy)
    p["evidence"].append(q["host_observation"])
    return dict(
        p, name=NAME, output_root=str(ROOT), source_commit=head, qualification=ref(QUALIFICATION),
        expected_boot=read(q["host_observation"])["boot"], protocol=protocol(),
    )


def measure(p, guard):
    out = base.measure(p, guard, relabel=first75)
    baseline, narrow = read(p["reference_result"]), read(p["touch_result"])
    need(
        out["annual"] == baseline["annual"] == narrow["annual"] and out["comparison"] == narrow["comparison"],
        "FIRST75_TARGETS",
    )
    for cut, page in out["pages"].items():
        original, matched = baseline["pages"][cut], narrow["pages"][cut]
        masked, neither, up, down, both = matched["support"]
        need(
            all(page[k] == original[k] == matched[k] for k in ("rows", "batches", "tails"))
            and page["up"] >= up and page["down"] >= down
            and masked + neither <= page["masked"] <= masked + neither + both
            and all(page[k] == out["batch_support"][cut][k] for k in ("up", "down")),
            "FIRST75_SUPPORT:" + cut,
        )
    return out


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "FIRST75_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "FIRST75_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
