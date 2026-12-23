"""Check the same causal rank on unchanged step 1109, using only the two reused DEV score files."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_past_rank_v1 as train

h, need, ref, read, diag, boot = (
    train.h,
    train.need,
    train.ref,
    train.read,
    train.diag,
    train.boot,
)
blocks, a, w = train.blocks, train.a, train.w
scored = blocks.scored
NAME = "M5_FIRST_PASSAGE_POST_HIT_DEV_RANK_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION = (
    train.prev.score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION")
)
PARENT = dict(
    path=str(train.ROOT / "TERMINAL.json"),
    sha256="c8e4b3d5f8727263d166161082e77ae2d5e4fb47fd061fcad35f933f4b9af246",
)
SCORES = dict(
    path=str(blocks.ROOT / "TERMINAL.json"),
    sha256="e86c9ed833afedad425c43b654f27e10267921a562add6db8597329efbd9ec1f",
)
PRIMARY = ("2025", "H1_2026", "Q2_2026")


def protocol():
    return dict(
        train.protocol(),
        scope="Original chronological step 1109 only. Use the two frozen TEN_SCORE files and the group definitions from TEN_BLOCKS. 2025, H1 2026 and Q2 separately. June is a descriptive subset. No selection, altered scores, threshold fit, training or TEST.",
        gate="Same two positive lower 2.5 percentiles for every primary DEV window and both point values positive in all twelve phases pooled over disjoint 2025 and H1. June has under eight weeks so display only. Q2 is part of H1. Retain failed TRAIN status regardless.",
        limits="Scores and fixed cutoffs already used in research. These are not independent confirmations. No trading or scaling.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    scored.score.recent.require_dev(goal)
    program = goal["direction_program"]
    lane = scored.check.closed(policy, train.NAME, PARENT)
    original = scored.check.closed(policy, blocks.NAME, SCORES)
    base = scored.check.closed(policy, scored.NAME, blocks.PARENT)
    data = read(original["plan"], blocks.PLAN)
    test = read(lane["result"], train.ROOT / "RESULT.json")
    src = read(base["plan"], scored.PLAN)
    valid = read(base["result"], scored.ROOT / "RESULT.json")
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
        and not program["decade"]["scaling_authorized"]
        and test["plan"] == lane["plan"]
        and read(lane["plan"])["protocol"] == train.protocol()
        and test["decision"] == train.verdict(test["pages"])
        and test["decision"]["status"] == "FAIL"
        and data["protocol"] == blocks.protocol()
        and src["protocol"] == scored.protocol()
        and valid["source_unchanged"]
        and valid["dev_scored"]
        and not valid["dev_fit"]
        and scored.check_result(valid, src)
        and valid["plan"] == base["plan"] == data["parent_plan"]
        and base["result"] == data["parent_result"]
        and all(src[k] == data[k] for k in ("axes", "cutoffs", "regimes"))
        and data["inputs"] == {k: valid["outputs"][k]["arrays"] for k in scored.FILES}
        and data["years"] == list(a.DEV) == [2025, 2026]
        and not data["TEST_authorized"]
        and data["dev_scored"]
        and all(
            ax["last_target_maturity_ns"] < scored.init.base.TEST_START
            for ax in data["axes"].values()
        ),
        "DEV_RANK_SCOPE",
    )
    for job, link, tag in (
        (train, lane, "past_rank"),
        (blocks, original, "ten_blocks"),
        (scored, base, "ten_score"),
    ):
        need(
            link["result"]
            == goal["evidence"]["post_hit_" + tag]["result"]
            == program["decade"][tag + "_evidence"],
            "DEV_RANK_REFERENCE",
        )
        diag.context.archive_verified(
            link["final_archive"], link["plan"], "FINAL", name=job.NAME
        )
    return dict(
        data,
        name=NAME,
        source_commit=head,
        protocol=protocol(),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        score_result=base["result"],
        control=original["result"],
        output_root=str(ROOT),
        expected_boot=read(q["host_observation"])["boot"],
        dev_fit=False,
        evidence=[
            q["host_observation"],
            *data["evidence"],
            *(
                entry[k]
                for entry in (base, original)
                for k in ("terminal", "plan", "result", "final_archive")
            ),
        ],
    )


def verdict(pages, phases):
    need(
        set(pages) == set(PRIMARY) | {"June_2026"}
        and set(phases) == set(map(str, range(12))),
        "DEV_RANK_PERIODS",
    )
    stops, missing = [], []
    for key in PRIMARY:
        z = pages[key]["groups"]["all"]
        for metric in ("association", "separation"):
            ci = z.get("intervals", {}).get(metric)
            if not z["supported"] or not ci:
                missing.append(key + "_" + metric)
            elif ci["lo"] <= 0:
                stops.append(key + "_" + metric)
    for k, r in phases.items():
        if not r["supported"]:
            missing.append("phase_" + k)
        elif min(r["association"], r["separation"]) <= 0:
            stops.append("phase_" + k)
    return dict(
        status="FAIL"
        if stops
        else ("UNRESOLVED" if missing else "SUPPORTED_DIAGNOSTIC_ONLY"),
        stops=stops,
        missing=missing,
    )


def measure(p, guard):
    result = read(p["score_result"])
    old = read(p["control"])
    cutoff, limits = read(p["cutoffs"])["cuts"], read(p["regimes"])["limits"]
    pages, months, rows, chosen = {}, {}, [], []
    for year, file in zip(a.DEV, scored.FILES, strict=True):
        k = str(year)
        d = a.load_named(
            p["inputs"][file], guard, tuple(result["outputs"][file]["array_headers"])
        )
        issue = d["issue"]
        axis = p["axes"][k]
        clock = a.clock(issue)
        need(
            len(issue) == axis["rows"]
            and scored.check.decade.digest(issue) == axis["issue_ns_sha256"]
            and scored.check.decade.digest(d["rows"]) == axis["source_rows_sha256"]
            and issue[-1] + scored.check.decade.DAY
            == axis["last_target_maturity_ns"]
            < scored.init.base.TEST_START
            and np.array_equal((clock[:, 0] & clock[:, scored.AT]).numpy(), d["issued"])
            and np.ptp(d["recent_prior"]) == 0
            and scored.tables(d, year) == result["years"][k],
            "DEV_RANK_TABLE",
        )
        data = train.monthly(d, k, months)
        masks = dict(blocks.masks(d, cutoff, limits))
        rows.append(data)
        chosen.append(masks)
        times = w._issue_months(issue, year)
        windows = (
            {"2025": slice(None)}
            if year == 2025
            else {
                "H1_2026": slice(None),
                "Q2_2026": slice(times["2026-04"].start, None),
                "June_2026": times["2026-06"],
            }
        )
        for label, sl in windows.items():
            window = train.window(
                [{n: v[sl] for n, v in data.items()}],
                [{n: v[sl] for n, v in masks.items()}],
            )
            for name, g in window["groups"].items():
                prior = old["pages"][label]["groups"][name]["report"]
                need(
                    g["known"] == prior["direction"]["recent"]["n"]
                    and g["scheduled"] == prior["issued"],
                    "DEV_RANK_SUPPORT",
                )
                if label == "June_2026":
                    g.pop("intervals", None)
            pages[label] = window
    phases = train.window(rows, chosen)["phases"]
    need(
        len(months) == 18
        and h.current_live_boot() == p["expected_boot"]
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()},
        "DEV_RANK_COMPLETE",
    )
    return dict(
        pages=pages,
        months=months,
        phases=phases,
        decision=verdict(pages, phases),
        order_rejected=True,
        model_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=True,
        dev_fit=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "DEV_RANK_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "DEV_RANK_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
