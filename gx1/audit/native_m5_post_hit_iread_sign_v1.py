"""Rank the frozen chronological readout separately within each previous-hour sign."""

import sys
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_post_hit_indicator_first_v1 as ir

h, read, need, turns, score = ir.h, ir.read, ir.need, ir.turns, ir.score
diag, ref, boot, blocks = ir.first.diag, h.file_ref, ir.first.boot, turns.blocks
NAME = "M5_FIRST_PASSAGE_POST_HIT_IREAD_SIGN_20261225_001"
ROOT = h.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
QUALIFICATION = ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(path=str(h.EVIDENCE / boot.IREAD / "TERMINAL.json"),
              sha256="9ef9027470505e7ea875adbe32ebcae06e113b0a6510ff9d4c43d72a271ad7db")


def protocol():
    return dict(
        question="Given only the sign of the trailing hour, does the unchanged frozen-state IREAD control still rank UP-first higher within each nonzero sign?",
        sample="Same later TRAIN issues July through December 2022-24. 0.75 closed H1 ATR14. Replay 41637 unique firsts and 41194 on matched histories. Zero return remains a miss in sign comparisons and is separate for conditional ranking. No new fits, filters, cutoffs or model selection.",
        replay="Use only the original 128 hidden coordinates and IREAD control checkpoint. Verify all 18 monthly and three annual calls, ties, hits and rank metrics, H1 hashes, four windows and all matched pair counts including distinct clocks. Exact counts, probability and AUC tolerance 1e-12. Produce all scores before labels.",
        gate="Both sign-specific UP AUC lower two-sided 95% limits above 0.5 pooled and in 2024, both point estimates above 0.5 in at least one earlier year. At least 100 of each outcome across 8 weeks per sign each year. Also require the original TURNS first, side, order and continuation gates against the previous-hour sign. Any missing support unresolved, any failed gate stops. At most descriptive.",
        uncertainty="Resample the same four-week blocks within years 10000 times with seed 20261221. AUC includes half credit for tied scores. Retain months and all 50 prespecified groups descriptively. No claim conditional on magnitude or other variables.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    policy, q = read(ref(h.POLICY)), read(ref(QUALIFICATION))
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    dec = program["decade"]
    lane = score.scored.check.closed(policy, boot.IREAD, PARENT)
    p, out = read(lane["plan"]), read(lane["result"])
    need(
        work["latest_terminal"] == PARENT and lane["result"] == dec["iread_evidence"] == goal["evidence"]["post_hit_iread"]["result"]
        and p["name"] == boot.IREAD and p["trajectory"]["recipe"] == dec["iread_gate"] == ir.recipe()
        and out["plan"] == lane["plan"] and out["claim"] == lane["claim"] and out["source_unchanged"]
        and out["decision"] == ir.verdict(out["fresh"], out["matched"], out["holm"]) and out["decision"]["status"] == "FAIL"
        and not (out["sequence_updates"] or out["dev_scored"] or out["test_data_used"] or out["scaling_authorized"])
        and p["source_spec"]["cutoff_ns"] == score.hour.moves.decade.END
        and not (program["launch_authority"] or program["regime_robustness"]["scale_authority"] or dec["scaling_authorized"])
        and (blocks.BLOCK, blocks.SEED, blocks.DRAWS) == (4, 20261221, 10000),
        "ISIGN_PARENT",
    )
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=boot.IREAD)
    need(q["name"] == NAME and q["source_commit"] == head and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and q["protocol"] == protocol() == dec["iread_sign_gate"] and q["cases_passed"] > 0
         and not q["real_models_or_data_loaded"] and q["sources"] and all(ref(h.typed(s)) == s for s in q["sources"]),
         "ISIGN_SOURCE")
    ck = ir.r.INDICATOR_CK
    inputs = {k: v for k, v in p["inputs"].items() if k != "archive"}
    inputs[ck] = out["outputs"][ck]["arrays"]
    h.typed(inputs[ck], h.EVIDENCE / boot.IREAD / ck)
    need(len(inputs) == len({v["path"] for v in inputs.values()}) == 23, "ISIGN_INPUTS")
    return dict(
        name=NAME, source_commit=head, protocol=protocol(), qualification=ref(QUALIFICATION),
        output_names=[], output_root=str(ROOT), maximum_invocations=1, inputs=inputs,
        evidence=[q["host_observation"], *p["evidence"]], expected_boot=read(q["host_observation"])["boot"],
        parent_terminal=PARENT, parent_plan=lane["plan"], parent_result=lane["result"], parent_final=lane["final_archive"],
        source_spec=p["source_spec"], source_metadata=p["source_metadata"], folds=p["folds"], axes=p["axes"],
        selection=False, model_forwards=0, training_authorized=False, optimizer_updates=0, dev_scored=False, TEST_authorized=False,
    )


def rank(data, take, weights=None):
    result = {}
    use = take & data["known"] & data["valid"]
    for label, sign in (("up", 1), ("down", -1), ("zero", 0)):
        sub = use & (np.sign(data["net"]) == sign)
        truth = data["first"][sub] == 1
        gap = data["shared"][sub]
        row = result[label] = score.scored.score.binary(gap, truth)
        if weights is None or not sign:
            continue
        week = data["weeks"][sub]
        row["supported"] = all(m.sum() >= 100 and len(np.unique(week[m])) >= 8 for m in (truth, ~truth))
        row["interval"] = None
        if row["supported"]:
            values = blocks.weighted_auc(data["slots"][sub], gap, truth, np.vstack((np.ones(weights.shape[1]), weights)))
            need(abs(values[0]-row["auc"]) < 1e-12, "ISIGN_AUC")
            row["interval"] = blocks.summary(row["auc"], values[1:], test=False)
    need(sum(v["n"] for v in result.values()) == use.sum(), "ISIGN_PARTITION")
    return result


def decision(pages):
    base = turns.verdict(pages)
    missing, stops = base["missing"][:], base["stops"][:]
    earlier = False
    for y, page in pages.items():
        pair = [page["rank"][k] for k in ("up", "down")]
        for k, row in zip(("up", "down"), pair, strict=True):
            if not row["supported"] or row["interval"] is None:
                missing.append(y + "_rank_" + k)
            elif y in ("pooled", "2024") and row["interval"]["lo"] <= .5:
                stops.append(y + "_rank_" + k)
        if y in ("2022", "2023") and all(v.get("auc") is not None and v["auc"] > .5 for v in pair):
            earlier = True
    if not earlier:
        stops.append("earlier_rank")
    return dict(status="UNRESOLVED" if missing else "FAIL" if stops else "DESCRIPTIVE_ONLY",
                missing=sorted(missing), stops=sorted(stops))


def reconcile(gap, side, original):
    known = side >= 0
    s = score.scored.score.binary(gap[known], side[known] == 1)
    need(s["n"] == original["n"] and s["up_calls"] == original["calls_up"]
         and all(s[k] == original[k] for k in ("correct", "up", "ties"))
         and all(abs(s[k] - original[k]) < 1e-12 for k in ("mean_p_up", "auc", "brier", "log_loss")),
         "ISIGN_REPLAY")


def measure(p, guard):
    prior = read(p["parent_result"])
    key = ir.r.INDICATOR_CK
    ck = ir.a.load_named(p["inputs"][key], guard, prior["outputs"][key]["array_headers"])
    need(ir.w.digest(ck) == prior["checkpoint_sha256"], "ISIGN_CHECKPOINT")
    predictions = {}
    for y, file in zip(ir.YEARS, ir.r.prior.grad.FILES, strict=True):
        cache = ir.a.load_named(p["inputs"][file], guard, ir.r.prior.grad.KEYS)
        rows, issue = cache["rows"], cache["issue"]
        tag = ir.tag_for(y, "control")
        need(score.scored.check.decade.year_axis(y, rows, issue) == p["axes"][y], "ISIGN_CLOCK")
        gap = ir.predict(cache["hidden"], {k[len(tag):]: v for k, v in ck.items() if k.startswith(tag)})
        predictions[y] = rows, issue, gap
    t, prices, m5 = score.hour.moves.size_source(p, guard)
    scale = ir.first.scale.checked_h1(t, prices)
    groups, folds, months = {}, [], {}
    for y, (rows, issue, gaps) in predictions.items():
        entry = p["folds"][y]
        d = ir.a.load_named(p["inputs"][entry["file"]], guard, score.pair.KEYS)
        need(np.array_equal(t[rows], issue) and np.array_equal(rows, d["rows"]) and np.array_equal(issue, d["issue"]), "ISIGN_ROWS")
        ir.first.scale.verify_context(t, prices, rows, m5, scale, d["context"])
        stop = int(ir.a.base.year_bounds(int(y))[1])
        z = score.hour.task.targets(t, prices, rows, scale[0][rows], cutoff=stop)
        z, audit = ir.first.paths.retarget(t, prices, rows, scale[0], stop, z)
        need(audit["target_sha256"] == prior["axis"][y]["target_sha256"], "ISIGN_TARGET")
        fit, sl = ir.r.prior.split(issue, int(y))
        side = ir.metrics.prefix.sides(z)
        reconcile(gaps[fit], side[fit], prior["fit"][y]["control"])
        reconcile(gaps[sl], side[sl], prior["fresh"]["pages"][y]["all"]["control"])
        past = turns.prev.past(t, prices[:, 3], rows[sl])
        part = ir.linked_record(issue[sl], {k: v[sl] for k,v in z.items()}, np.column_stack((gaps[sl],gaps[sl])), past)
        part.update(year=np.full(len(gaps[sl]), int(y)), net=part["sign"])
        folds.append(part)
        cuts = read(entry["plan"])
        groups[y] = {k:v[sl] for k,v in blocks.masks(d, cuts["cuts"], cuts["limits"])}
        for month, at in ir.w._issue_months(issue[sl], int(y)).items():
            if at.start == at.stop:
                continue
            reconcile(gaps[sl][at], side[sl][at], prior["fresh"]["months"][month]["control"])
            subset = np.zeros(len(gaps[sl]), bool)
            subset[at] = True
            months[month] = rank(part, subset)
    data = {k: np.concatenate([f[k] for f in folds]) for k in folds[0]}
    data["weeks"], data["slots"], weights = score.pool.stratified([f["issue"] for f in folds])
    idx, linked, events = turns.samples(data)
    pages, contexts = {}, {}
    masks = {k:np.concatenate([groups[y][k] for y in ir.YEARS]) for k in groups["2022"]}
    for y in score.pool.WINDOWS:
        take = masks["all"] if y == "pooled" else data["year"] == int(y)
        page = pages[y] = turns.evaluate(data, take, idx, linked, events, weights)
        for label, result in page["metrics"].items():
            for arm, col in (("control","shared"), ("sign","net")):
                original = prior["matched"][arm]["pages"][y]["metrics"][label]
                need(result["n"] == original["n"] and result[col] == original["net"]
                     and result.get("distinct") == original.get("distinct"), "ISIGN_PAIRS")
        page["rank"] = rank(data, take, weights)
        contexts[y] = {k:rank(data, take & mask) for k,mask in masks.items()}
        for sign, row in page["rank"].items():
            need(row["n"] == sum(v[sign]["n"] for m,v in months.items() if y=="pooled" or m.startswith(y)), "ISIGN_MONTHS")
    need(len(months)==18 and len(masks)==50 and data["known"].sum()==41637
         and pages["pooled"]["metrics"]["first"]["n"]==41194
         and h.current_live_boot()==p["expected_boot"] and not guard["denied_attempts"]
         and set(guard["physical_payload_opens"])=={v["path"] for v in p["inputs"].values()}, "ISIGN_COMPLETE")
    return dict(pages=pages, months=months, contexts=contexts, decision=decision(pages), model_forwards=0,
                gradient_calls=0, optimizer_updates=0, training_authorized=False, selection=False, dev_scored=False,
                test_data_used=False, scaling_authorized=False, independent_confirmation=False, economic_edge_proven=False)


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "ISIGN_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "ISIGN_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
