"""Compare persistence after a retained crossing and a close back inside, once per clock."""

import sys
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_post_hit_irecheck_v1 as check

h, ref, read, need = check.h, check.ref, check.read, check.need
boot, diag, blocks, score = check.boot, check.diag, check.blocks, check.score
NAME = "M5_FIRST_PASSAGE_POST_HIT_HIT_CLOSE_20261225_001"
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(path=str(check.ROOT / "TERMINAL.json"),
              sha256="7fa9a2a01c8db91564e6906a4cb2d9af8c008e59e18db0a2d242c136f4dbe0d5")
CONTROLS = ("carry", "frozen", "hour")


def protocol():
    return dict(
        question="Is the next first side more often a continuation when the crossing bar closes at or beyond the original boundary, holding observed hit side fixed?",
        clocks="Identical IRECHECK 001 eligible TRAIN rechecks, July to December 2022-24. Require exact clock hashes, oracle counts, 16248 unique agreements, 9644 resolved new hours, all IREAD predictions and controls before interpretation.",
        score="Among agreeing origins at j use the fraction still at or beyond their own 0.75 H1 ATR14 boundary at the close of j. Each j has unit weight. Above half calls continuation, below half calls change. Exact half is separate and a strict miss. Score ranks continuation within prior side, never a probability. Nothing fitted.",
        contrasts="Report full eligibility, subsequent unique-first support, retention and actual continuation by prior side. Compare correct on the same rows to carry, frozen IREAD and the previous-hour sign (last restricted to shared valid histories). Check both directions and frozen conditional calibration without treating ranks as probabilities.",
        gate="Require at least 100 of each outcome in 8 weeks each per majority and prior side each year. Both side AUC lower limits above 0.5, both retained-minus-inside continuation lower limits above 0, positive lower accuracy limits versus all three controls, no directional recall loss pooled and 2024. Both side AUC and rate point improvements simultaneously in one earlier year. Missing support unresolved. At most descriptive.",
        uncertainty="Four-week within-year block resampling of the original j axis, 10000 draws with seed 20261221. Two-sided 95% intervals. Holm 5% harm on accuracy against each control over all 50 groups and four windows, unsupported p=1. Any adjusted harm stops. No threshold tuning, filters, model updates, DEV, TEST, scaling or trading.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    policy, q = read(ref(h.POLICY)), read(ref(QUALIFICATION))
    work = policy["current_work"]
    g = work["direction_low_adverse_work"]["paired_path_goal"]
    program = g["direction_program"]
    dec = program["decade"]
    lane = score.scored.check.closed(policy, check.NAME, PARENT)
    p, result = read(lane["plan"]), read(lane["result"])
    need(work["latest_terminal"] == PARENT and lane["result"] == dec["irecheck_evidence"]
         == g["evidence"]["post_hit_irecheck"]["result"]
         and p["protocol"] == check.protocol() == dec["irecheck_gate"] and p["iread_result"] == dec["iread_evidence"]
         and result["plan"] == lane["plan"] and result["claim"] == lane["claim"] and result["source_unchanged"]
         and check.verdict(result["pages"], result["holm"]) == result["decision"] and result["decision"]["status"] == "FAIL"
         and not any(result[k] for k in ("optimizer_updates", "test_data_used", "dev_scored", "selection"))
         and len(p["inputs"]) == 23 and p["source_spec"]["cutoff_ns"] == score.hour.moves.decade.END
         and not (program["launch_authority"] or program["regime_robustness"]["scale_authority"] or dec["scaling_authorized"])
         and (blocks.BLOCK, blocks.SEED, blocks.DRAWS) == (4, 20261221, 10000), "HIT_CLOSE_PARENT")
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=check.NAME)
    host = read(q["host_observation"])
    need(q["name"] == NAME and q["source_commit"] == head and q["protocol"] == protocol() == dec["hit_close_gate"]
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and not q["real_models_or_data_loaded"] and q["sources"] and all(ref(h.typed(s)) == s for s in q["sources"])
         and host["boot"] == read(p["reboot"])["after"] == p["expected_boot"] == h.current_live_boot()
         and not host["blocker_count"] and not host["training_authority"], "HIT_CLOSE_SOURCE")
    return dict(p, name=NAME, source_commit=head, qualification=ref(QUALIFICATION), protocol=protocol(),
                parent_terminal=PARENT, parent_plan=lane["plan"], parent_result=lane["result"],
                parent_final=lane["final_archive"], output_root=str(ROOT),
                evidence=[q["host_observation"], p["parent_terminal"], p["parent_plan"], p["parent_result"],
                          p["parent_final"], *p["evidence"]])


def contrast(side, strength, stay, gap, weeks, slots, weights):
    """Continuation likelihood by the closing position. Half ties kept in support and AUC."""
    out = {}
    for k, sign in check.SIDES:
        take = side == sign
        cell = out[k] = dict(n=int(take.sum()), auc=None, delta=None)
        estimates = []
        for label, mask in (("held", strength > 0), ("inside", strength < 0), ("tied", strength == 0)):
            sel = take & mask
            truth = stay[sel]
            n = len(truth)
            part = cell[label] = dict(n=n, same=int(truth.sum()), supported=check.supported(truth, weeks[sel]))
            if n:
                prob = blocks.prob(gap[sel] * sign)
                part.update(rate=float(truth.mean()), frozen=float(prob.mean()),
                            frozen_brier=float(np.square(prob - truth).mean()))
            if label == "tied" or not part["supported"]:
                continue
            width = weights.shape[1]
            support = weights @ np.bincount(slots[sel], minlength=width)
            if (support > 0).all():
                numer = weights @ np.bincount(slots[sel], weights=truth.astype(float), minlength=width)
                estimates.append(numer / support)
        need(sum(cell[label]["n"] for label in ("held", "inside", "tied")) == cell["n"], "HIT_CLOSE_PARTITION")
        if len(estimates) == 2:
            cell["delta"] = blocks.summary(cell["held"]["rate"] - cell["inside"]["rate"],
                                           estimates[0] - estimates[1], test=False)
            point = score.scored.score.w.side_metrics.exact_auc(strength[take], stay[take])
            v = blocks.weighted_auc(slots[take], strength[take], stay[take],
                                    np.vstack((np.ones(weights.shape[1]), weights)))
            need(abs(v[0] - point) < 1e-12, "HIT_CLOSE_AUC")
            cell["auc"] = blocks.summary(point, v[1:], test=False)
    return out


def summary(data, take, weights=None, *, detail=False, retention=True):
    use = take & data["known"] & data["valid"]
    side, strength, first, gap, weeks, slots, hour = (
        data[k][use] for k in ("net", "strength", "first", "shared", "weeks", "slots", "hour"))
    stay = first == side
    call = side * np.sign(strength)
    hit = call == first
    need(np.isin(side, [-1, 1]).all() and np.isin(first, [-1, 1]).all()
         and (abs(strength) <= 1).all(), "HIT_CLOSE_VALUES")
    v = dict(n=len(first), issued=int((take & data["valid"]).sum()), up=int((first == 1).sum()),
             up_calls=int((call == 1).sum()), ties=int((call == 0).sum()), correct=int(hit.sum()),
             continuation_hits=int((hit & stay).sum()), change_hits=int((hit & ~stay).sum()),
             carry=int(stay.sum()), frozen=int((np.sign(gap) == first).sum()))
    if weights is None:
        return v
    if detail and retention:
        v["by_side"] = contrast(side, strength, stay, gap, weeks, slots, weights)
    pairs = v["pairs"] = {}
    for label, raw in zip(CONTROLS, (side, gap, hour), strict=True):
        ok = np.isfinite(raw)
        right = np.sign(raw) == first
        pair = pairs[label] = check.turns.paired(hit[ok], right[ok], weeks[ok], slots[ok], weights)
        pair["supported"] = check.supported(first[ok] == 1, weeks[ok])
        if detail:
            for k, sign in check.SIDES:
                mask = ok & (first == sign)
                pair[k] = dict(n=int(mask.sum()), correct=int(hit[mask].sum()), reference=int(right[mask].sum()))
        harm = right[ok].astype(np.int8) - hit[ok]
        pair["harm"] = check.loss_bounds(harm, slots[ok], weights) if pair["supported"] else None
        if pair["harm"]:
            need(abs(pair["harm"]["point"] + pair["delta"]["point"]) < 1e-12, "HIT_CLOSE_SIGN")
    return v


def verdict(pages, harm):
    need(set(pages) == set(score.pool.WINDOWS), "HIT_CLOSE_WINDOWS")
    missing, stops, earlier = [], [], False
    for y, v in pages.items():
        primary = y in ("pooled", "2024")
        improved = True
        for k, _ in check.SIDES:
            for field, threshold in (("auc", .5), ("delta", 0.)):
                value = v["by_side"][k][field]
                if not value:
                    missing.append("_".join((y, k, field)))
                    improved = False
                else:
                    improved &= value["point"] > threshold
                    if primary and value["lo"] <= threshold:
                        stops.append("_".join((y, k, field)))
        earlier |= not primary and improved
        for label in CONTROLS:
            pair = v["pairs"][label]
            if not pair["supported"] or not pair["delta"]:
                missing.append(y + "_" + label)
            elif primary:
                if pair["delta"]["lo"] <= 0:
                    stops.append(y + "_" + label)
                for k, _ in check.SIDES:
                    if pair[k]["correct"] < pair[k]["reference"]:
                        stops.append("_".join((y, label, k)))
    if not earlier:
        stops.append("earlier")
    if harm["worsening"]:
        stops.append("holm")
    return dict(status="UNRESOLVED" if missing else "FAIL" if stops else "DESCRIPTIVE_ONLY",
                missing=sorted(missing), stops=sorted(stops))


def verify(v, old):
    need(v["n"] == old["n"] and v["issued"] == old["issued"]
         and v["up"] == old.get("up", 0) and v["carry"] == old.get("continuations", 0)
         and v["frozen"] == old.get("correct", 0) and v["correct"] == v["continuation_hits"] + v["change_hits"],
         "HIT_CLOSE_REPLAY")


def measure(p, guard):
    frozen = read(p["parent_result"])
    folds, groups, audit, digest = check.collect(p, guard, with_held=True)
    need(audit == frozen["coverage"] and digest == frozen["frozen_sha256"], "HIT_CLOSE_INPUTS")
    data = {k: np.concatenate([f[k] for f in folds]) for k in folds[0]}
    data["weeks"], data["slots"], wt = score.pool.stratified([f["issue"] for f in folds])
    masks = {k: np.concatenate([groups[y][k] for y in check.ir.YEARS]) for k in groups["2022"]}
    pages, months, groups_out, tests = {}, {}, {}, {}
    for y in score.pool.WINDOWS:
        take = masks["all"] if y == "pooled" else data["year"] == int(y)
        page = pages[y] = summary(data, take, wt, detail=True)
        parent = frozen["pages"][y]
        verify(page, parent)
        hr = page["pairs"]["hour"]
        need(hr["n"] == parent["hour"]["n"] and hr["net"] == parent["hour"]["net"], "HIT_CLOSE_HOUR")
        groups_out[y] = {}
        for label, mask in masks.items():
            cell = groups_out[y][label] = page if label == "all" else summary(data, take & mask, wt)
            verify(cell, frozen["contexts"][y][label])
            for k in CONTROLS:
                tests[(y, label, k)] = cell["pairs"][k]["harm"]
        if y == "pooled":
            continue
        for m, sl in check.ir.w._issue_months(data["issue"][take], int(y)).items():
            if sl.start == sl.stop:
                continue
            at = np.zeros(len(take), bool)
            at[np.flatnonzero(take)[sl]] = True
            months[m] = summary(data, at)
            verify(months[m], frozen["months"][m])
    for y, page in pages.items():
        cells = [v for m, v in months.items() if y == "pooled" or m.startswith(y)]
        need(all(page[k] == sum(v[k] for v in cells) for k in cells[0]), "HIT_CLOSE_MONTHS")
    adjusted = blocks.holm([v["p_worse"] if v else 1. for v in tests.values()])
    harm = dict(family=len(tests), estimable=sum(v is not None for v in tests.values()),
                worsening=[list(k) for k, v in zip(tests, adjusted, strict=True) if v <= .05])
    need(len(months) == 18 and harm["family"] == 600 and pages["pooled"]["n"] == 9644
         and pages["pooled"]["issued"] == 16248 and h.current_live_boot() == p["expected_boot"]
         and not guard["denied_attempts"] and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()},
         "HIT_CLOSE_COMPLETE")
    return dict(pages=pages, months=months, contexts=groups_out, coverage=audit, frozen_sha256=digest,
                decision=verdict(pages, harm), holm=harm, model_forwards=0, gradient_calls=0, optimizer_updates=0,
                training_authorized=False, selection=False, dev_scored=False, test_data_used=False,
                scaling_authorized=False, independent_confirmation=False, economic_edge_proven=False)


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "HIT_CLOSE_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
