"""Resolve the bootstrap floor in the 600 pre-existing HIT_CLOSE harm comparisons."""

import sys
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_post_hit_hit_close_v1 as parent
from gx1.audit import native_m5_post_hit_paired_holm_v1 as precision

check = parent.check
h, ref, read, need = check.h, check.ref, check.read, check.need
boot, diag, blocks, score = check.boot, check.diag, check.blocks, check.score
ABORT = "M5_FIRST_PASSAGE_POST_HIT_CLOSE_HOLM_20261225_001"
NAME = "M5_FIRST_PASSAGE_POST_HIT_CLOSE_HOLM_20261225_002"
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(path=str(h.EVIDENCE / ABORT / "TERMINAL.json"),
              sha256="d8eedb09f8194de679c8d845b0776b196cbf63205c803b9a5b7032cfee6a411f")
REFERENCE = dict(path=str(parent.ROOT / "TERMINAL.json"),
              sha256="d45f73647ea07c003d5e71cb85c6eeb6ead1b65b398e4b2d352409ec77010223")
FAMILY = 600


def protocol():
    return dict(scope="Secondary resolution check of HIT_CLOSE 001 only. No parameter changes, new forecasts, thresholds, selection, fit, DEV, TEST, scaling or trading. Keep rejection and all primary intervals exactly as published.",
                comparisons=FAMILY, controls=list(parent.CONTROLS), alpha=precision.ALPHA,
                draws=precision.DRAWS, chunk=precision.CHUNK, seed=blocks.SEED, block=blocks.BLOCK,
                replay="Require the same 18 months, 50 groups, four windows, 600 labels, support and point estimates. Replay all 243 estimable p-values on the same first 10000 paired draws before extension. Use the same joint calendar across all windows.",
                adjustment="PAIRED_HOLM add-one centered accuracy loss against each original control. Unsupported and newly empty cells keep p=1. Marginal Wilson endpoints passed through the same Holm calculation only as sensitivity to Monte Carlo noise.")


def plan():
    precision.require_resolution(FAMILY, precision.DRAWS)
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    policy, q = read(ref(h.POLICY)), read(ref(QUALIFICATION))
    work = policy["current_work"]
    g = work["direction_low_adverse_work"]["paired_path_goal"]
    program = g["direction_program"]
    dec = program["decade"]
    lane = score.scored.check.closed(policy, parent.NAME, REFERENCE)
    p, result = read(lane["plan"]), read(lane["result"])
    need(work["latest_terminal"] == PARENT and lane["result"] == dec["hit_close_evidence"]
         == g["evidence"]["post_hit_hit_close"]["result"]
         and p["protocol"] == parent.protocol() == dec["hit_close_gate"] and p["iread_result"] == dec["iread_evidence"]
         and result["plan"] == lane["plan"] and result["claim"] == lane["claim"] and result["source_unchanged"]
         and parent.verdict(result["pages"], result["holm"]) == result["decision"] and result["decision"]["status"] == "FAIL"
         and not any(result[k] for k in ("optimizer_updates", "test_data_used", "dev_scored", "selection"))
         and len(p["inputs"]) == 23 and p["source_spec"]["cutoff_ns"] == score.hour.moves.decade.END
         and not (program["launch_authority"] or program["regime_robustness"]["scale_authority"] or dec["scaling_authorized"])
         and (blocks.BLOCK, blocks.SEED, blocks.DRAWS) == (4, 20261221, 10000), "HIT_CLOSE_PARENT")
    need(result["holm"] == dict(family=FAMILY, estimable=243, worsening=[])
         and FAMILY / (precision.CHUNK + 1) > precision.ALPHA
         and precision.CHUNK == blocks.DRAWS and precision.DRAWS == 1_000_000, "CLOSE_HOLM_PRECISION")
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=parent.NAME)
    abort = policy[ABORT.lower()]
    stop, prior = read(PARENT), read(abort["plan"])
    need(abort == work["direction_low_adverse_work"][ABORT.lower()] and abort["state"] == "ABORTED_CONSUMED"
         and abort["terminal"] == PARENT == dec["close_holm_abort"] and stop["status"] == "ABORTED"
         and stop["failure"] == "'slots'" and stop["exit_code"] == 1 and "result" not in stop
         and stop["plan"] == abort["plan"] and stop["claim"] == abort["claim"]
         and not any(abort[k] for k in ("training_authorized", "execution_authorized", "relaunch_allowed", "TEST_authorized"))
         and not stop["test_data_used"] and not stop["relaunch_allowed"]
         and abort["remaining_invocations"] == stop["remaining_invocations"] == 0
         and prior["name"] == ABORT and prior["protocol"] == protocol() and prior["parent_terminal"] == REFERENCE
         and prior["parent_result"] == lane["result"] and prior["inputs"] == p["inputs"], "CLOSE_HOLM_ABORT")
    diag.context.archive_verified(abort["final_archive"], abort["plan"], "FINAL", name=ABORT)
    host = read(q["host_observation"])
    need(q["name"] == NAME and q["source_commit"] == head and q["protocol"] == protocol() == dec["close_holm_gate"]
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and not q["real_models_or_data_loaded"] and q["sources"] and all(ref(h.typed(s)) == s for s in q["sources"])
         and host["boot"] == read(p["reboot"])["after"] == p["expected_boot"] == h.current_live_boot()
         and not host["blocker_count"] and not host["training_authority"], "HIT_CLOSE_SOURCE")
    return dict(p, name=NAME, source_commit=head, qualification=ref(QUALIFICATION), protocol=protocol(),
                previous_terminal=PARENT, parent_terminal=REFERENCE, parent_plan=lane["plan"], parent_result=lane["result"],
                parent_final=lane["final_archive"], output_root=str(ROOT),
                evidence=[PARENT, abort["plan"], abort["claim"], abort["final_archive"],
                          q["host_observation"], p["parent_terminal"], p["parent_plan"], p["parent_result"],
                          p["parent_final"], *p["evidence"]])


def table(data, masks, slots, sizes, contexts):
    # Use the same year-stratified weights for every cell, including single-year windows.
    use = data["valid"] & data["known"]
    first = data["first"]
    correct = (np.sign(data["strength"]) * data["net"] == first).astype(np.int8)
    vectors = {}
    for k, raw in zip(parent.CONTROLS, (data["net"], data["shared"], data["hour"]), strict=True):
        ok = use & np.isfinite(raw)
        vectors[k] = ok, (np.sign(raw) == first).astype(np.int8) - correct
    pages, tables = {}, []
    for y in score.pool.WINDOWS:
        take = masks["all"] if y == "pooled" else data["year"] == int(y)
        local = {k: m & take for k, m in masks.items()}
        page = pages[y] = {}
        for k, mask in local.items():
            original = contexts[y][k]
            v = parent.summary(data, mask)
            need(all(v[key] == original[key] for key in v), "CLOSE_HOLM_COUNTS")
            entry = page[k] = dict(inference={})
            for label, (ok, delta) in vectors.items():
                c = original["pairs"][label]
                selected = mask & ok
                diff = delta[selected]
                need(len(diff) == c["n"] and (diff > 0).sum() == c["lost"]
                     and (diff < 0).sum() == c["won"] and diff.sum() == c["net"] - c["shared"]
                     and c["supported"] == check.supported(first[selected] == 1, data["weeks"][selected]),
                     "CLOSE_HOLM_PAIRS")
                entry["inference"][label] = c["harm"]
        tables.append(precision.weekly_vectors(vectors, local, slots, sum(sizes), page, parent.CONTROLS))
    labels = [(y, *label) for y, t in zip(score.pool.WINDOWS, tables, strict=True) for label in t[0]]
    return pages, (labels, *[np.concatenate([t[i] for t in tables], axis=-1) for i in range(1, 5)])


def measure(p, guard):
    old = read(p["parent_result"])
    folds, groups, audit, digest = check.collect(p, guard, with_held=True)
    need(audit == old["coverage"] and digest == old["frozen_sha256"], "CLOSE_HOLM_REPLAY")
    data = {k: np.concatenate([f[k] for f in folds]) for k in folds[0]}
    data["weeks"], slots, _ = score.pool.stratified([f["issue"] for f in folds], draws=1)
    data["slots"] = slots
    sizes = []
    for y in check.ir.YEARS:
        take = data["year"] == int(y)
        size = int(slots[take][-1] - slots[take][0]) + 1
        need(slots[take][0] == sum(sizes), "CLOSE_HOLM_AXIS")
        sizes.append(size)
        for m, sl in check.ir.w._issue_months(data["issue"][take], int(y)).items():
            if sl.start == sl.stop:
                continue
            at = np.zeros(len(take), bool)
            at[np.flatnonzero(take)[sl]] = True
            need(parent.summary(data, at) == old["months"][m], "CLOSE_HOLM_MONTH")
    masks = {k: np.concatenate([groups[y][k] for y in check.ir.YEARS]) for k in groups["2022"]}
    pages, weekly = table(data, masks, slots, sizes, old["contexts"])
    need(len(masks) == 50 and len(old["months"]) == 18 and len(weekly[0]) == len(set(weekly[0])) == 243
         and (weekly[2] == 1 / (precision.CHUNK + 1)).sum() == 31, "CLOSE_HOLM_FAMILY")
    counts = precision.risk_counts(sizes, weekly)
    by_year = {y: {} for y in score.pool.WINDOWS}
    for (y, name, metric), value in counts.items():
        by_year[y][name, metric] = value
    report = precision.adjust(pages, by_year, metrics=parent.CONTROLS)
    need(report["family"] == FAMILY and h.current_live_boot() == p["expected_boot"]
         and not guard["denied_attempts"] and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()},
         "CLOSE_HOLM_COMPLETE")
    return dict(holm=report, parent_decision=old["decision"], precision_only=True, replayed=len(counts),
                draws=precision.DRAWS, weeks=sizes, model_forwards=0, gradient_calls=0, optimizer_updates=0,
                training_authorized=False, selection=False, dev_scored=False, test_data_used=False,
                scaling_authorized=False, independent_confirmation=False, economic_edge_proven=False)


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "CLOSE_HOLM_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
