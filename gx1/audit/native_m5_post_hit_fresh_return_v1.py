"""Does the frozen fresh-hour forecast miss the first reversal after a known move?"""

import sys
from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()
import numpy as np
from gx1.audit import native_m5_post_hit_rolling_offset_v1 as prev

x, swap, r, h, ref, read, need, boot, diag = (
    prev.x,
    prev.swap,
    prev.r,
    prev.h,
    prev.ref,
    prev.read,
    prev.need,
    prev.boot,
    prev.diag,
)
NAME = "M5_FIRST_PASSAGE_POST_HIT_FRESH_RETURN_20261223_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="9988ffe2c89c91c86615e18bf90b2eb14d96f8cc23bd457cdb58d3f92d597cac",
)


def protocol():
    return dict(
        scope="FRESH_RETURN 001. At the fresh M5 close following a signed 15-minute move of at least one earlier ATR, test whether first UP occurs more after DOWN than after UP and whether the frozen RREAD underestimates this difference in all three later TRAIN halves. No fit, threshold search, DEV, TEST or scaling.",
        base=x.recipe(),
        panels="Same fresh RREAD +15 resets in July-December per year. Count all complete windows, first UP on known unique firsts only. Report neither, same bar, ordered second, opposite anytime and both frozen forecasts. No invented first on ties.",
        test="After DOWN minus after UP in unique first-UP fraction. Also in unique outcome minus frozen RREAD conditional probability. Require positive paired lower 2.5 percentile for both contrasts in each year. Each group needs at least 100 UP and 100 DOWN firsts each across eight UTC weeks. Any failure stops, insufficient support unresolved. Monthly and regime panels descriptive. No action or trading inference.",
        uncertainty=x.pool.protocol()["blocks"],
        draws=r.blocks.DRAWS,
        seed=r.blocks.SEED,
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, p = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    w = p["current_work"]
    g = w["direction_low_adverse_work"]["paired_path_goal"]
    parent = x.pool.scored.check.closed(p, prev.NAME, PARENT)
    pl, out = read(parent["plan"]), read(parent["result"])
    prior = x.pool.scored.check.closed(p, boot.RREAD, swap.PARENT)
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and q["first_comparison"] == g["direction_program"]["first_comparison"]
        and not g["direction_program"]["launch_authority"]
        and not g["direction_program"]["decade"]["scaling_authorized"]
        and not g["direction_program"]["regime_robustness"]["scale_authority"]
        and w["latest_terminal"] == PARENT
        and parent["result"]
        == g["evidence"]["post_hit_rolling_offset"]["result"]
        == g["direction_program"]["decade"]["rolling_offset_evidence"]
        and pl["protocol"] == prev.protocol()
        and pl["frozen_result"] == prior["result"]
        and pl["frozen_plan"] == prior["plan"]
        and out["plan"] == parent["plan"]
        and out["decision"] == prev.verdict(out["pages"])
        and out["source_unchanged"]
        and not out["test_data_used"]
        and not out["optimizer_updates"]
        and len(pl["inputs"]) == 23
        and pl["maximum_invocations"] == 1
        and not any(
            pl[k]
            for k in (
                "training_authorized",
                "dev_scored",
                "TEST_authorized",
                "selection",
                "output_names",
            )
        ),
        "FRESH_PARENT",
    )
    diag.context.archive_verified(
        parent["final_archive"], parent["plan"], "FINAL", name=prev.NAME
    )
    return dict(
        pl,
        name=NAME,
        output_root=str(ROOT),
        source_commit=head,
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        expected_boot=read(q["host_observation"])["boot"],
        evidence=[q["host_observation"], *pl["evidence"]],
        protocol=protocol(),
    )


def contrasts(state, q, back, week, wt=None):
    stats = {}
    draws = []
    for key, sign in (("down", -1), ("up", 1)):
        full = (back == sign) & (state >= 0)
        i = full & (state >= 1) & (state <= 4)
        y = (state[i] == 1) | (state[i] == 3)
        w = week[i]
        pos = q[i, :, 1] + q[i, :, 3]
        neg = q[i, :, 2] + q[i, :, 4]
        prob = pos / (pos + neg)
        enough = all(
            mask.sum() >= 100 and len(np.unique(w[mask])) >= 8 for mask in (y, ~y)
        )
        stats[key] = dict(
            n=len(w),
            up=int(y.sum()),
            states=np.bincount(state[full], minlength=6).tolist(),
            supported=enough,
            predicted=prob.sum(0).tolist(),
            calls=(pos > neg).sum(0).tolist(),
        )
        if wt is not None and enough:
            n = wt.shape[1]
            counts = wt @ np.bincount(w, minlength=n)
            if (counts > 0).all():
                draws.append(
                    [
                        (wt @ np.bincount(w, weights=v, minlength=n)) / counts
                        for v in (y, y - prob[:, 1])
                    ]
                )
    intervals = None
    if len(draws) == 2:
        intervals = np.quantile(np.subtract(*draws), [0.025, 0.975], axis=1).T.tolist()
    return dict(by_previous=stats, ci=intervals)


def assess(d, state, q, back, week, wt, fold, year, replay):
    full = contrasts(state, q, back, week, wt)
    for key, opp, tag in (("down", 1, "back_up"), ("up", 2, "back_down")):
        c = full["by_previous"][key]["states"]
        frozen = replay["primary"][tag]
        need(
            sum(c) == frozen["n"] and c[opp] + sum(c[3:]) == frozen["positive"],
            "FRESH_PARITY",
        )

    def sub(i):
        return contrasts(state[i], q[i], back[i], week[i])["by_previous"]

    months = {
        k: sub(i)
        for k, i in x.moves.w._issue_months(d["issue"], year).items()
        if i.start < i.stop
    }
    groups = {
        k: sub(i)
        for k, i in r.blocks.masks(d, fold["cuts"], fold["limits"])
        if k.startswith(("regime_", "volatility_", "session_", "mtf_"))
    }
    for side in ("up", "down"):
        need(
            np.array_equal(
                np.sum([m[side]["states"] for m in months.values()], axis=0),
                full["by_previous"][side]["states"],
            ),
            "FRESH_MONTHS",
        )
    return dict(full, groups=groups, months=months)


def verdict(pages):
    need(set(pages) == {"2022", "2023", "2024"}, "FRESH_YEARS")
    missing = [y for y, d in pages.items() if d["ci"] is None]
    stops = [
        y + "_" + k
        for y, d in pages.items()
        if d["ci"] is not None
        for k, b in zip(("outcome", "residual"), d["ci"], strict=True)
        if b[0] <= 0
    ]
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "CONTRAST_ONLY",
        missing=sorted(missing),
        stops=sorted(stops),
    )


def measure(p, guard):
    return swap.measure(p, guard, probe=assess, decide=verdict)


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "FRESH_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "FRESH_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
