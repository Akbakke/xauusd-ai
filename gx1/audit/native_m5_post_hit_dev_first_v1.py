"""Reference only. Start a fresh hour at each archived development M5 close."""

import sys
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_frozen_raw_input_prefix_v1 as raw
from gx1.audit import native_m5_post_hit_dev_rank_v1 as dev
from gx1.audit import native_m5_post_hit_score_change_v1 as prev

check, h, ref, read, need = prev.check, prev.h, prev.ref, prev.read, prev.need
boot, diag, blocks, score = prev.boot, prev.diag, dev.blocks, prev.score
scored, source = dev.scored, raw.raw_owner
NAME = "M5_FIRST_PASSAGE_POST_HIT_DEV_FIRST_20261225_001"
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"), sha256="f1188bf034703a2fd55b577762399ef8a938f6e86531f96e1915d9ffdab75074"
)


def protocol():
    return dict(
        scope="DEV_FIRST 001. Establish references only on all 70657 and 34658 TEN_SCORE issues in reused 2025 and H1 2026. Replay old tables for identity and 50 locked groups only. Neither old forecasts nor old eligibility determine new targets. No fitted parameter, selection, TEST or trading.",
        clock="Use exact source rows and M5 closes before July 2026. Retain 24h purge. First side reaching 0.75 of closed H1 ATR14 from now within next 12 M5 bars. Account separately for incomplete, neither, simultaneous and both resolved orders. Only complete uniquely resolved hours score.",
        references="Sign and rank of trailing 12-bar log return on contiguous active histories. Zero is a miss. Independently freeze IRECHECK carry at each distinct agreed first-hit close before outcomes. Reset pending origins each issue year, stop at gaps. Compare continuation minus trailing sign at common resolved clocks including reversals. Report both prior sides and recalls.",
        uncertainty="2025, H1 2026 and nested Q2. Paired 95 percent intervals with 10000 four-week block draws per window at issue, seed 20261221. At least 100 up and 100 down across eight weeks each. June, months, phases and groups are counts only. No subgroup tests, selection or model decision. Do not add overlapping windows.",
    )


def boundary(spec, meta):
    stop = source.SEALED_TEST_START_NS
    need(
        spec["cutoff_ns"] == stop == scored.init.base.TEST_START and len(spec["parts"]) == len(meta) == 18,
        "DEV_FIRST_LIMIT",
    )
    for part in spec["parts"]:
        m = meta[part["path"]]
        groups = m["selected_groups"]
        need(
            part["row_groups"] == list(range(m["total_row_groups"])) == [v["index"] for v in groups]
            and sum(v["rows"] for v in groups) == m["total_rows"]
            and all(v["first_bar_ns"] <= v["last_bar_ns"] <= stop - check.BAR for v in groups),
            "DEV_FIRST_SEAL",
        )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    policy, q = read(ref(h.POLICY)), read(ref(QUALIFICATION))
    work = policy["current_work"]
    g = work["direction_low_adverse_work"]["paired_path_goal"]
    scored.score.recent.require_dev(g)
    program = g["direction_program"]
    dec = program["decade"]
    lane = scored.check.closed(policy, prev.NAME, PARENT)
    p, result = read(lane["plan"]), read(lane["result"])
    need(
        work["latest_terminal"] == PARENT
        and p["protocol"] == prev.protocol() == dec["score_change_gate"]
        and result["plan"] == lane["plan"]
        and result["claim"] == lane["claim"]
        and result["source_unchanged"]
        and result["decision"] == prev.parent.verdict(result["pages"], result["holm"])
        and result["decision"]["status"] == "FAIL"
        and not result["dev_scored"]
        and not (
            program["launch_authority"]
            or program["regime_robustness"]["scale_authority"]
            or dec["scaling_authorized"]
        )
        and (blocks.BLOCK, blocks.SEED, blocks.DRAWS) == (4, 20261221, 10000),
        "DEV_FIRST_PARENT",
    )
    original = scored.check.closed(policy, blocks.NAME, dev.SCORES)
    base = scored.check.closed(policy, scored.NAME, blocks.PARENT)
    data = read(original["plan"], blocks.PLAN)
    src, valid = read(base["plan"], scored.PLAN), read(base["result"], scored.ROOT / "RESULT.json")
    need(
        data["protocol"] == blocks.protocol()
        and src["protocol"] == scored.protocol()
        and valid["source_unchanged"]
        and valid["dev_scored"]
        and not valid["dev_fit"]
        and scored.check_result(valid, src)
        and valid["plan"] == base["plan"] == data["parent_plan"]
        and base["result"] == data["parent_result"]
        and all(src[k] == data[k] for k in ("axes", "cutoffs", "regimes"))
        and data["inputs"] == {k: valid["outputs"][k]["arrays"] for k in scored.FILES}
        and data["years"] == list(dev.a.DEV) == [2025, 2026]
        and data["dev_scored"]
        and not data["TEST_authorized"]
        and [data["axes"][str(y)]["rows"] for y in data["years"]] == [70657, 34658]
        and all(v["last_target_maturity_ns"] < scored.init.base.TEST_START for v in data["axes"].values()),
        "DEV_FIRST_ARCHIVE",
    )
    for job, link, tag in (
        (prev, lane, "score_change"),
        (blocks, original, "ten_blocks"),
        (scored, base, "ten_score"),
    ):
        need(
            link["result"] == g["evidence"]["post_hit_" + tag]["result"] == dec[tag + "_evidence"], "DEV_FIRST_REF"
        )
        diag.context.archive_verified(link["final_archive"], link["plan"], "FINAL", name=job.NAME)
    host = read(q["host_observation"])
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol() == dec["dev_first_gate"]
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and host["boot"] == read(p["reboot"])["after"] == p["expected_boot"] == h.current_live_boot()
        and not host["blocker_count"]
        and not host["training_authority"],
        "DEV_FIRST_SOURCE",
    )
    original_raw, _, _ = raw._completed(raw.RAW_PLAN, raw.RAW_RESULT, raw.RAW_TERMINAL)
    spec, meta = original_raw["source_spec"], original_raw["source_metadata"]
    boundary(spec, meta)
    inputs = dict(data["inputs"])
    inputs.update({f"native_{i}": v for i, v in enumerate(raw.declared_raw_inputs())})
    need(len(inputs) == 20 and all(source.stamp(k) == m["stat"] for k, m in meta.items()), "DEV_FIRST_INPUTS")
    return dict(
        data,
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        output_root=str(ROOT),
        inputs=inputs,
        score_result=base["result"],
        source_spec=spec,
        source_metadata=meta,
        dev_fit=False,
        expected_boot=host["boot"],
        reboot=p["reboot"],
        evidence=[
            q["host_observation"],
            p["reboot"],
            raw.RAW_PLAN,
            raw.RAW_RESULT,
            raw.RAW_TERMINAL,
            data["cutoffs"],
            data["regimes"],
            *(entry[k] for entry in (base, original) for k in ("terminal", "plan", "result", "final_archive")),
        ],
    )


def tape(p, guard):
    import pandas as pd

    boundary(p["source_spec"], p["source_metadata"])
    guard["active_inputs"] = [x["path"] for x in p["source_spec"]["parts"]]
    source.checked_inputs(p)
    bars, prices, decoded = source.read_source(p)
    source.checked_inputs(p)
    guard["active_inputs"] = []
    t = bars + check.BAR
    need(len(t) + 1 == decoded == 1215514 and t[-1] == source.SEALED_TEST_START_NS - check.BAR, "DEV_FIRST_CUTOFF")
    m5 = score.hour.moves.labels.native.wilder_atr(*(pd.Series(prices[:, i]) for i in (1, 2, 3)), 14).to_numpy()
    return t, prices, m5, check.ir.first.scale.checked_h1(t, prices)


def clocks(t, prices, rows, atr):
    issue = t[rows]
    distance = 0.75 * atr[rows]
    carry, counts = check.clock(issue, prices[rows], distance)
    past = check.turns.prev.past(t, prices[:, 3], rows)
    net = np.where(past["valid"], past["net"], np.nan)
    return dict(issue=issue, carry=carry, net=net, counts=counts)


def counts(d, take):
    sign, first, carry = np.sign(d["net"]), d["first"], d["carry"]
    resolved = take & (first != 0)
    usable = np.isfinite(sign)
    hourly = resolved & usable
    agreed = resolved & (carry != 0)
    common = agreed & usable
    stay, hit = carry == first, sign == first
    total = dict(
        issued=int(take.sum()),
        resolved=int(resolved.sum()),
        hour_n=int(hourly.sum()),
        hour_correct=int((hourly & hit).sum()),
        carry_n=int(agreed.sum()),
        carry_correct=int((agreed & stay).sum()),
        n=int(common.sum()),
        carry=int((common & stay).sum()),
        hour=int((common & hit).sum()),
        hour_ties=int((common & (sign == 0)).sum()),
        changes=int((common & ~stay).sum()),
        hour_change_hits=int((common & ~stay & hit).sum()),
        hour_stay_hits=int((common & stay & hit).sum()),
    )
    for key, side in check.SIDES:
        mask = common & (first == side)
        total[key] = dict(n=int(mask.sum()), carry=int((mask & stay).sum()), hour=int((mask & hit).sum()))
    need(
        total["changes"] + total["carry"] == total["n"] == total["up"]["n"] + total["down"]["n"]
        and total["hour"] == total["hour_stay_hits"] + total["hour_change_hits"],
        "DEV_FIRST_PAIRED",
    )
    return total


def panel(d, interval):
    issue, first, carry, net = (d[k] for k in ("issue", "first", "carry", "net"))
    weeks, slots, weights = score.pool.stratified([issue])
    all_rows = np.ones(len(issue), bool)
    hourly = np.isfinite(net) & (first != 0)
    common = hourly & (carry != 0)
    report = counts(d, all_rows)
    for k, take in (
        ("hour_all", hourly),
        ("common", common),
        ("after_up", common & (carry == 1)),
        ("after_down", common & (carry == -1)),
    ):
        up = first[take] == 1
        enough = check.supported(up, weeks[take])
        stats = scored.score.binary(net[take], up)
        page = report[k] = {
            n: v
            for n, v in stats.items()
            if n in ("n", "up", "up_calls", "ties", "correct", "recall_up", "recall_down", "auc")
        }
        page.update(supported=enough, auc_interval=None)
        if interval and enough:
            scores = blocks.weighted_auc(
                slots[take], net[take], up, np.vstack((np.ones(weights.shape[1]), weights))
            )
            need(abs(scores[0] - page["auc"]) < 1e-12, "DEV_FIRST_AUC")
            page["auc_interval"] = blocks.summary(page["auc"], scores[1:], test=False)
        if k == "hour_all":
            continue
        pair = check.turns.paired(
            carry[take] == first[take], np.sign(net[take]) == first[take], weeks[take], slots[take], weights
        )
        if not (interval and enough):
            pair["delta"] = None
        page["carry_minus_hour"] = pair
    need(
        report["common"]["carry_minus_hour"]["shared"] == report["carry"]
        and report["common"]["correct"] == report["hour"]
        and report["n"] == report["after_up"]["n"] + report["after_down"]["n"],
        "DEV_FIRST_MATCH",
    )
    return report


def measure(p, guard):
    old = read(p["score_result"])
    cuts, limits = read(p["cutoffs"])["cuts"], read(p["regimes"])["limits"]
    t, prices, m5, scale = tape(p, guard)
    pages, months, book = {}, {}, {}
    for year, file in zip(dev.a.DEV, scored.FILES, strict=True):
        key = str(year)
        data = dev.a.load_named(p["inputs"][file], guard, tuple(old["outputs"][file]["array_headers"]))
        rows, issue, axis = data["rows"], data["issue"], p["axes"][key]
        end = int(dev.a.base.year_bounds(year)[1])
        need(
            len(issue) == axis["rows"]
            and np.array_equal(t[rows], issue)
            and (np.diff(rows) == 1).all()
            and scored.check.decade.digest(issue) == axis["issue_ns_sha256"]
            and scored.check.decade.digest(rows) == axis["source_rows_sha256"]
            and issue[-1] + scored.check.decade.DAY == axis["last_target_maturity_ns"] < end
            and scored.tables(data, year) == old["years"][key],
            "DEV_FIRST_REPLAY",
        )
        context = check.ir.first.scale.verify_context(t, prices, rows, m5, scale, data["context"])
        groups = dict(blocks.masks(data, cuts, limits))
        need(len(groups) == 50 and groups["all"].all(), "DEV_FIRST_GROUPS")
        before = clocks(t, prices, rows, scale[0])
        digest = dev.w.digest(before)
        original = score.hour.task.targets(t, prices, rows, scale[0][rows], cutoff=end)
        z, summary = check.ir.first.paths.retarget(t, prices, rows, scale[0], end, original)
        side = check.ir.metrics.prefix.sides(z)
        d = dict(issue=issue, carry=before["carry"], net=before["net"], first=np.where(side >= 0, 2 * side - 1, 0))
        audit = check.coverage(d["carry"], before["counts"], z)
        oracle = check.verify_clock(issue, prices[rows], 0.75 * scale[0][rows], before["counts"], z)
        book[key] = dict(
            context=context,
            target=summary,
            clocks=audit,
            oracle=oracle,
            clock_sha256=digest,
            last_issue_ns=int(issue[-1]),
            last_resolved_ns=int(issue[side >= 0][-1]),
        )
        times = dev.w._issue_months(issue, year)
        for label, sl in times.items():
            months[label] = counts({k: v[sl] for k, v in d.items()}, groups["all"][sl])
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
            part = {k: v[sl] for k, v in d.items()}
            page = pages[label] = panel(part, label != "June_2026")
            page["groups"] = {k: counts(part, mask[sl]) for k, mask in groups.items()}
            phase = part["issue"] // check.BAR % 12
            page["phases"] = {str(i): counts(part, phase == i) for i in range(12)}
            need(
                page["groups"]["all"]["n"] == page["n"] == sum(m["n"] for m in page["phases"].values()),
                "DEV_FIRST_PHASE",
            )
        main = pages["2025" if year == 2025 else "H1_2026"]
        need(
            digest == dev.w.digest(before)
            and main["resolved"] == summary["unique"]
            and main["carry_n"] == audit["scored"]
            and all(
                main[k] == sum(months[m][k] for m in times)
                for k in ("issued", "resolved", "hour_n", "carry_n", "n", "carry", "hour")
            ),
            "DEV_FIRST_TOTAL",
        )
    need(
        len(months) == 18
        and h.current_live_boot() == p["expected_boot"]
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()},
        "DEV_FIRST_COMPLETE",
    )
    return dict(
        pages=pages,
        months=months,
        coverage=book,
        reference_only=True,
        dev_scored=True,
        dev_fit=False,
        model_forwards=0,
        gradient_calls=0,
        optimizer_updates=0,
        selection=False,
        training_authorized=False,
        scaling_authorized=False,
        test_data_used=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "DEV_FIRST_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
