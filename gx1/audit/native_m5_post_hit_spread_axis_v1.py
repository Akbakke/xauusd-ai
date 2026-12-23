"""Resolve one ordered projection contrast using only the chronological hidden cache."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_spread_variance_v1 as prev
from gx1.audit import native_m5_post_hit_clock_grad_v1 as cache

h, need, ref, read, diag, boot = (
    prev.h,
    prev.need,
    prev.ref,
    prev.read,
    prev.diag,
    prev.boot,
)
score, a, blocks = prev.score, prev.a, prev.blocks
NAME = "M5_FIRST_PASSAGE_POST_HIT_SPREAD_AXIS_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION = (
    score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION")
)
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="b565472d57a31bf1b21eba8110d499cfd215d603fe2353ee81f5a37447463b91",
)
CACHE = dict(
    path=str(cache.ROOT / "TERMINAL.json"),
    sha256="ea3afab10abda69975903dcb16656559f6a2dd798b154ccc78a41d02664fa1b2",
)


def protocol():
    return dict(
        scope="Reuse the same six TRAIN checkpoints, predictions and all 203026 pairs. Add only the matching chronological CLOCK_GRAD 002 hidden states. Require original logit replay within 1e-5 and probability log odds within 1e-12.",
        hypothesis="Changing the hidden representations along the stratified direction explains more of the previous projection increase than changing last-layer direction on fixed chronological hidden states.",
        method="Chronological unit axis on chronological states, then stratified unit axis on the identical states, then stratified unit axis on its own states. Within each month split the previous projection contribution along this fixed path using the same fold mean squared norm. Repeat the parent draws exactly.",
        original=prev.protocol(),
        gate="Require positive lower 2.5 percentiles for the projection contribution and for the hidden minus rotation contribution in every year and pooled. Reverse claim requires upper 97.5 percentiles below zero for that difference throughout. Otherwise unresolved.",
        limits="Path dependent. The second term includes interaction of hidden values and unit direction, plus endpoint rounding. No exchange of fitted models for prediction, fitting, selection, DEV, TEST or scaling.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"],
        "AXIS_SCOPE",
    )

    def source(job, terminal, tag):
        lane = score.scored.check.closed(policy, job.NAME, terminal)
        old = read(lane["plan"], job.PLAN)
        result = read(lane["result"], job.ROOT / "RESULT.json")
        need(
            lane["result"]
            == goal["evidence"]["post_hit_" + tag]["result"]
            == program["decade"][tag + "_evidence"]
            and result["source_unchanged"]
            and result["plan"] == lane["plan"]
            and old["protocol"] == job.protocol()
            and not any(
                result[k]
                for k in (
                    "optimizer_updates",
                    "dev_scored",
                    "test_data_used",
                    "scaling_authorized",
                )
            ),
            "AXIS_SOURCE",
        )
        diag.context.archive_verified(
            lane["final_archive"], lane["plan"], "FINAL", name=job.NAME
        )
        return lane, old, result

    lane, old, result = source(prev, PARENT, "spread_variance")
    cached, prod, original = source(cache, CACHE, "clock_grad")
    need(
        result["decision"] == prev.verdict(result["pages"]) == "UNRESOLVED"
        and result["order_rejected"]
        and old["parent_terminal"] == prev.PARENT
        and cache.check_result(original, prod),
        "AXIS_PARENT",
    )
    inputs = dict(old["inputs"])
    for key, file in zip(prev.pool.WINDOWS[:-1], cache.FILES, strict=True):
        fold = old["folds"][key]
        need(
            prod["folds"][key] == {k: v for k, v in fold.items() if k != "spread"}
            and prod["inputs"][fold["file"]] == inputs[fold["file"]],
            "AXIS_FOLD",
        )
        inputs[file] = original["outputs"][file]["arrays"]
        h.typed(inputs[file], cache.ROOT / file)
    need(len(inputs) == len({r["path"] for r in inputs.values()}) == 15, "AXIS_INPUTS")
    return dict(
        old,
        name=NAME,
        source_commit=head,
        protocol=protocol(),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        inputs=inputs,
        output_root=str(ROOT),
        expected_boot=read(q["host_observation"])["boot"],
        evidence=[
            q["host_observation"],
            *old["evidence"],
            old["parent_plan"],
            old["parent_result"],
            *(cached[k] for k in ("terminal", "plan", "result", "final_archive")),
        ],
    )


def projections(x, prob, gap, weights, other, constant):
    need(
        x.shape == (len(gap), 128)
        and prob.shape == (len(gap), 3)
        and (prob > 0).all()
        and np.isfinite(x).all()
        and np.isfinite(other).all(),
        "AXIS_SHAPE",
    )
    error = float(np.max(np.abs(x @ weights + constant - gap)))
    need(
        error < 1e-5
        and np.allclose(
            np.log(prob[:, 1]) - np.log(prob[:, 2]), gap, atol=1e-12, rtol=0
        ),
        "AXIS_REPLAY",
    )
    return x @ other, error


def separate(gaps, squared, slots, weights):
    prior = prev.split(np.ascontiguousarray(gaps[:, [0, 2]]), squared, slots, weights)
    bridge = prev.split(gaps[:, :2], squared, slots, weights)
    rotation = bridge[:, 6]
    hidden = prior[:, 6] - rotation
    need(
        np.allclose(
            hidden,
            (prior[:, 4] - bridge[:, 4]) * squared.mean(),
            atol=1e-10,
            rtol=1e-10,
        ),
        "AXIS_TELESCOPE",
    )
    return np.column_stack([prior, rotation, hidden])


def report(total, original):
    page = prev.report(total[:, :7])
    need(page == original, "AXIS_PARENT_REPLAY")

    def ci(x):
        y = x / total[:, 0]
        return blocks.summary(y[0], y[1:], test=False)

    rotate, hidden = total[:, 7:].T
    return dict(
        n=page["n"],
        projection=page["projection"],
        rotation=ci(rotate),
        hidden=ci(hidden),
        difference=ci(hidden - rotate),
    )


def verdict(pages):
    need(set(pages) == set(prev.pool.WINDOWS), "AXIS_WINDOWS")
    if all(v["projection"]["lo"] > 0 for v in pages.values()):
        if all(v["difference"]["lo"] > 0 for v in pages.values()):
            return "HIDDEN_ON_NEW_AXIS"
        if all(v["difference"]["hi"] < 0 for v in pages.values()):
            return "ROTATION_ON_OLD_STATES"
    return "UNRESOLVED"


def measure(p, guard):
    parent = read(p["parent_result"])
    rng = np.random.default_rng(blocks.SEED)
    pages, months, errors, joint = {}, {}, {}, []
    for year, file, hidden in zip(score.YEARS, score.FILES, cache.FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        old = a.load_named(p["inputs"][entry["file"]], guard, score.pair.KEYS)
        new = a.load_named(p["inputs"][file], guard, score.KEYS)
        saved = a.load_named(p["inputs"][hidden], guard, cache.KEYS)
        issue = old["issue"]
        need(
            all(
                np.array_equal(v[k], old[k])
                for k in ("rows", "issue")
                for v in (new, saved)
            )
            and score.pair.init.decade.year_axis(key, old["rows"], issue)
            == entry["axis"],
            "AXIS_ROWS",
        )
        (wc, pc, bc), (ws, ps, bs) = (prev.head(p, key, k, guard) for k in prev.ARMS)
        squared = np.array([wc @ wc, ws @ ws])
        heads = parent["heads"][key]
        need(
            pc == ps == heads["prior"]
            and [bc, bs] == heads["bias"]
            and np.sqrt(squared).tolist() == heads["norm"],
            "AXIS_WEIGHTS",
        )
        cross, errors[key] = projections(
            saved["hidden"], saved["probs"], old["recent"], wc, ws, pc + bc
        )
        week = (issue + 3 * score.pair.init.decade.DAY) // blocks.WEEK
        slot = week - week[0]
        wt = blocks.draws(int(slot[-1]) + 1, rng)
        weights = np.vstack([np.ones(wt.shape[1]), wt])
        annual = []
        for m, sl in prev.w._issue_months(issue, year).items():
            known = old["side"][sl] > 0
            gaps = np.column_stack([old["recent"][sl], cross[sl], new["spread"][sl]])[
                known
            ]
            item = separate(gaps, squared, slot[sl][known], weights)
            n = int(item[0, 0])
            need(n == parent["months"][m]["n"] and n > 0, "AXIS_MONTH")
            months[m] = dict(
                n=n,
                bridge=float(np.var(gaps[:, 1])),
                rotation=float(item[0, 7] / n),
                hidden=float(item[0, 8] / n),
            )
            annual.append(item)
        total = np.sum(annual, axis=0)
        pages[key] = report(total, parent["pages"][key])
        joint.append(total)
    pages["pooled"] = report(np.sum(joint, axis=0), parent["pages"]["pooled"])
    need(
        pages["pooled"]["n"] == 203026
        and len(months) == 36
        and h.current_live_boot() == p["expected_boot"]
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {x["path"] for x in p["inputs"].values()},
        "AXIS_COMPLETE",
    )
    return dict(
        pages=pages,
        months=months,
        replay_errors=errors,
        decision=verdict(pages),
        order_rejected=True,
        model_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "AXIS_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "AXIS_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
