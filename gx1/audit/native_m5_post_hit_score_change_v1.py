"""Does a frozen directional score change beat its level at causal first-hit closes?"""

import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_post_hit_close_holm_v1 as audit

check, parent, precision = audit.check, audit.parent, audit.precision
h, ref, read, need = check.h, check.ref, check.read, check.need
boot, diag, blocks, score = check.boot, check.diag, check.blocks, check.score
NAME = "M5_FIRST_PASSAGE_POST_HIT_SCORE_CHANGE_20261225_001"
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(path=str(audit.ROOT / "TERMINAL.json"),
              sha256="3c30826a91f89c93f763d867ff2c7a3d8f9f816bf82da342953d794e8414c394")


def protocol():
    return dict(
        scope="SCORE_CHANGE 001. Chronological IREAD control, identical 16248 IRECHECK clocks including 9644 resolved new hours. July through December TRAIN 2022-24. No fitting, model forwards, DEV, TEST, scaling, selection or trading.",
        change="For each agreed hit close j average g(j)-g(i) over only origins i first crossing at j. g is the frozen UP log odds. Form before future labels. Count each j once. Positive calls UP, negative DOWN, zero misses. No probability interpretation.",
        comparison="Within each observed hit side compare next UP-first AUC of change with level on identical resolved hours. Give ties half rank credit. Report paired accuracy against level, carry and trailing hour sign on common histories, by side and by outcome, including continuations and changes.",
        gate="Require at least 100 of each outcome over eight weeks each per side and year. Pooled and 2024 require both AUC lower limits above 0.5 and both paired change-minus-level AUC lower limits above zero. Both rank improvements and both AUC above 0.5 also in one earlier year. Require lower accuracy deltas above zero vs all three controls and no UP or DOWN recall loss pooled and 2024. Missing support unresolved. Stop on any failure. At most descriptive.",
        precision="Original common 10000 paired four-week within-year draws at j, seed 20261221, two-sided 95 percent intervals. Check 600 accuracy losses (50 groups x four windows x three controls) with Holm at 5 percent on 1000000 draws including the original 10000, retaining unsupported or empty cells as p=1. Stop for adjusted harm.",
    )


def plan():
    precision.require_resolution(600, precision.DRAWS)
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    policy, q = read(ref(h.POLICY)), read(ref(QUALIFICATION))
    work = policy["current_work"]
    g = work["direction_low_adverse_work"]["paired_path_goal"]
    program = g["direction_program"]
    dec = program["decade"]
    lane = score.scored.check.closed(policy, audit.NAME, PARENT)
    p, result = read(lane["plan"]), read(lane["result"])
    base = read(p["parent_plan"])
    frozen = read(dec["irecheck_evidence"])
    need(work["latest_terminal"] == PARENT and lane["result"] == dec["close_holm_evidence"]
         == g["evidence"]["post_hit_close_holm"]["result"]
         and p["protocol"] == audit.protocol() == dec["close_holm_gate"] and p["iread_result"] == dec["iread_evidence"]
         and result["plan"] == lane["plan"] and result["claim"] == lane["claim"] and result["source_unchanged"]
         and p["parent_result"] == dec["hit_close_evidence"] and base["parent_result"] == dec["irecheck_evidence"]
         and p["inputs"] == base["inputs"] and base["protocol"] == parent.protocol()
         and result["precision_only"] and result["draws"] == precision.DRAWS == 1_000_000
         and result["parent_decision"]["status"] == "FAIL" and len(result["holm"]["stable"]) == 31
         and check.verdict(frozen["pages"], frozen["holm"]) == frozen["decision"] and frozen["decision"]["status"] == "FAIL"
         and not any(result[k] for k in ("optimizer_updates", "test_data_used", "dev_scored", "selection"))
         and len(p["inputs"]) == 23 and p["source_spec"]["cutoff_ns"] == score.hour.moves.decade.END
         and not (program["launch_authority"] or program["regime_robustness"]["scale_authority"] or dec["scaling_authorized"])
         and (blocks.BLOCK, blocks.SEED, blocks.DRAWS) == (4, 20261221, 10000), "SCORE_CHANGE_PARENT")
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=audit.NAME)
    host = read(q["host_observation"])
    need(q["name"] == NAME and q["source_commit"] == head and q["protocol"] == protocol() == dec["score_change_gate"]
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and not q["real_models_or_data_loaded"] and q["sources"] and all(ref(h.typed(s)) == s for s in q["sources"])
         and host["boot"] == read(p["reboot"])["after"] == p["expected_boot"] == h.current_live_boot()
         and not host["blocker_count"] and not host["training_authority"], "SCORE_CHANGE_SOURCE")
    return dict(p, previous_terminal=PARENT, recheck_result=dec["irecheck_evidence"], name=NAME, source_commit=head, qualification=ref(QUALIFICATION), protocol=protocol(),
                parent_terminal=PARENT, parent_plan=lane["plan"], parent_result=lane["result"],
                parent_final=lane["final_archive"], output_root=str(ROOT),
                evidence=[q["host_observation"], p["parent_terminal"], p["parent_plan"], p["parent_result"],
                          p["parent_final"], *p["evidence"]])


def ranked(data, take, weights, *, signal="change", lower_tail=None):
    result = {}
    for k, sign in check.SIDES:
        use = take & data["valid"] & data["known"] & (data["net"] == sign)
        truth = data["first"][use] == 1
        row = result[k] = dict(n=len(truth), up=int(truth.sum()), auc=None, level=None, delta=None)
        if not check.supported(truth, data["weeks"][use]):
            continue
        estimates = []
        wt = np.vstack((np.ones(weights.shape[1]), weights))
        for key in (signal, "shared"):
            values = data[key][use]
            res = blocks.weighted_auc(data["slots"][use], values, truth, wt)
            expected = score.scored.score.w.side_metrics.exact_auc(values, truth)
            need(abs(res[0] - expected) < 1e-12, "SCORE_CHANGE_AUC")
            estimates.append(res)
        change, level = estimates
        for name, a in (("auc", change), ("level", level), ("delta", change - level)):
            row[name] = blocks.summary(a[0], a[1:], test=False)
            if lower_tail is not None and row[name] is not None:
                row[name]["lower_adjusted"] = float(np.quantile(a[1:], lower_tail))
    return result


def compare(folds, groups, original):
    data = {k: np.concatenate([f[k] for f in folds]) for k in folds[0]}
    data["weeks"], slots, weights = score.pool.stratified([f["issue"] for f in folds])
    data["slots"] = slots
    # The common paired routine codes a positive call as continuation.
    data["strength"] = data["net"] * np.sign(data["change"])
    masks = {k: np.concatenate([groups[y][k] for y in check.ir.YEARS]) for k in groups["2022"]}
    pages, cells, months, sizes = {}, {}, {}, []
    for y in score.pool.WINDOWS:
        take = masks["all"] if y == "pooled" else data["year"] == int(y)
        page = pages[y] = parent.summary(data, take, weights, detail=True, retention=False)
        page["by_side"] = ranked(data, take, weights)
        prev = original["pages"][y]
        parent.verify(page, prev)
        need(page["pairs"]["hour"]["n"] == prev["hour"]["n"] and page["pairs"]["hour"]["net"] == prev["hour"]["net"]
             and page["correct"] == int((take & data["valid"] & data["known"] &
                                        (np.sign(data["change"]) == data["first"])).sum()), "SCORE_CHANGE_CALLS")
        for k, b in page["by_side"].items():
            prior = prev["conditioned"][k]
            need((b["n"], b["up"]) == (prior["n"], prior["up"])
                 and b["level"] and prior["interval"] and all(abs(b["level"][f]-prior["interval"][f]) < 1e-12
                                                                for f in ("point", "lo", "hi", "upper95")),
                 "SCORE_CHANGE_LEVEL")
        cells[y] = {}
        for k, mask in masks.items():
            cell = cells[y][k] = page if k == "all" else parent.summary(data, take & mask, weights)
            parent.verify(cell, original["contexts"][y][k])
        if y == "pooled":
            continue
        need(slots[take][0] == sum(sizes), "SCORE_CHANGE_AXIS")
        sizes.append(int(slots[take][-1] - slots[take][0]) + 1)
        for m, sl in check.ir.w._issue_months(data["issue"][take], int(y)).items():
            if sl.start == sl.stop:
                continue
            at = np.zeros(len(take), bool)
            at[np.flatnonzero(take)[sl]] = True
            months[m] = parent.summary(data, at)
            parent.verify(months[m], original["months"][m])
    for y, page in pages.items():
        parts = [v for m, v in months.items() if y == "pooled" or m.startswith(y)]
        need(all(page[k] == sum(v[k] for v in parts) for k in parts[0]), "SCORE_CHANGE_MONTHS")
    inference, weekly = audit.table(data, masks, slots, sizes, cells)
    return pages, months, cells, inference, weekly, sizes


def measure(p, guard):
    old = read(p["recheck_result"])
    folds, groups, coverage, digest = check.collect(p, guard, with_change=True)
    need(coverage == old["coverage"] and digest == old["frozen_sha256"], "SCORE_CHANGE_CLOCKS")
    pages, months, cells, inference, weekly, sizes = compare(folds, groups, old)
    need(len(months) == 18 and pages["pooled"]["n"] == 9644 and pages["pooled"]["issued"] == 16248
         and len(weekly[0]) == len(set(weekly[0])) == 243 and sizes == [27, 27, 27], "SCORE_CHANGE_SUPPORT")
    counts = precision.risk_counts(sizes, weekly)
    by_year = {y: {} for y in score.pool.WINDOWS}
    for (y, name, metric), value in counts.items():
        by_year[y][name, metric] = value
    harm = precision.adjust(inference, by_year, metrics=parent.CONTROLS)
    need(harm["family"] == 600 and h.current_live_boot() == p["expected_boot"]
         and not guard["denied_attempts"] and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()},
         "SCORE_CHANGE_COMPLETE")
    return dict(pages=pages, months=months, contexts=cells, coverage=coverage, frozen_sha256=digest,
                change_sha256=check.ir.w.digest({y:f["change"] for y,f in zip(check.ir.YEARS, folds, strict=True)}),
                holm=harm, decision=parent.verdict(pages, harm), model_forwards=0, gradient_calls=0, optimizer_updates=0,
                training_authorized=False, selection=False, dev_scored=False, test_data_used=False,
                scaling_authorized=False, independent_confirmation=False, economic_edge_proven=False)


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "SCORE_CHANGE_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
