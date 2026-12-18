"""Frozen M5/M15 agreement and confidence on the four historical folds."""

import argparse
import time
from pathlib import Path

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit

from gx1.audit import native_m5_historical_fold_calibration_v1 as folds
from gx1.scripts.research_m5_intraday_recheck_v1 import Tape, p0_position_ledger

model, data, host, archive, context = folds.model, folds.data, folds.host, folds.archive, folds.context
need, ref, read = data.need, host.file_ref, host.read
NAME = "M5_HISTORICAL_M5_M15_ECONOMICS_20261218_001"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PARENT = archive.HISTORICAL_ALL_TF_NAME
PARENT_TERMINAL = {"path": str(host.EVIDENCE / PARENT / "TERMINAL.json"),
                   "sha256": "27217f2d796286543f64af53fe3bcb52fb875cd11ea978db33c1fc469283026e"}
COST_RECIPE = host.REPO / "configs/research/P0_FACTORIAL_NEW_FL_PREPARATION_20261017.json"
CURRENT = ("values", *model.LABEL_KEYS[:2], *(k for k in model.LABEL_KEYS if k.startswith("current_")))
CONFIDENCE_QUANTILE = .5
RULES = {
    "combined_confident": ("candidate", ("M5", "M15")),
    "M5_confident": ("candidate", ("M5",)),
    "M15_confident": ("candidate", ("M15",)),
    "persistence_confident": ("persistence", ("M5", "M15")),
}
COST_NAMES = ("fee2_funding1x", "fee4_funding1x", "fee8_funding1x", "fee4_two_sided_funding1x")
CENTRAL = "fee4_funding1x"
BAR_NS = 300_000_000_000


def side_and_confidence(predictions, arm, tfs):
    columns = [model.TIMEFRAMES.index(tf) for tf in tfs]
    p_side = expit(predictions["side"][arm][:, columns])
    p_activity = expit(predictions["activity"][arm][:, columns])
    signal = p_activity * (2 * p_side - 1)
    directions = np.sign(signal)
    agree = np.all(directions == directions[:, :1], axis=1) & (directions[:, 0] != 0)
    side = np.where(agree, directions[:, 0], 0).astype(np.int8)
    confidence = np.where(agree, np.min(np.abs(signal), axis=1), 0.)
    return side, confidence


def cutoffs(predictions):
    result = {}
    for name, (arm, tfs) in RULES.items():
        side, confidence = side_and_confidence(predictions, arm, tfs)
        need(np.any(side != 0), "FIT_CONFIDENCE_SUPPORT:" + name)
        result[name] = {"cutoff": float(np.quantile(confidence[side != 0], CONFIDENCE_QUANTILE)),
                        "eligible": int(np.count_nonzero(side))}
    return result


def decisions(predictions, thresholds):
    result = {}
    for name, (arm, tfs) in RULES.items():
        side, confidence = side_and_confidence(predictions, arm, tfs)
        result[name] = np.where(confidence >= thresholds[name]["cutoff"], side, 0).astype(np.int8)
        if name == "combined_confident":
            result["combined_all_agreement"] = side
    result["always_long"] = np.ones(len(result["combined_confident"]), np.int8)
    return result


def annual_inputs(binding):
    need(ref(Path(binding["path"])) == binding, "ANNUAL_ARCHIVE_SHA")
    with np.load(binding["path"], allow_pickle=False) as arr:
        need(set(arr.files) == {"values", *model.LABEL_KEYS}, "ANNUAL_ARCHIVE_INVENTORY")
        return {k: arr[k] for k in CURRENT}


def read_quotes(binding, year, manifest):
    path = Path(binding["path"])
    need(ref(path) == binding, "EXACT_QUOTE_PART")
    columns = ("time", "bid_open", "ask_open", "bid_close", "ask_close")
    with path.open("rb") as stream:
        frame = pq.ParquetFile(stream).read(columns=list(columns))
    t = frame["time"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    prices = [frame[k].to_numpy().astype(np.float64) for k in columns[1:]]
    key = f"year={year}"
    lower, upper = (int(np.datetime64(str(y), "ns").astype(np.int64)) for y in (year, year+1))
    need(len(t) == manifest["year_rows"][key] and np.all(np.diff(t) > 0)
         and t[0] >= lower and t[-1] < upper and upper <= folds.EDGES[-1]
         and np.all(t % BAR_NS == 0) and all(np.isfinite(p).all() and np.all(p > 0) for p in prices)
         and np.all(prices[1] >= prices[0]) and np.all(prices[3] >= prices[2]), "EXACT_PRETEST_M5_QUOTES")
    return Tape(t, *prices)


def economics(tape, issue, actions, lower, upper, scenarios, seconds_per_year):
    summaries, daily, trades, account = p0_position_ledger(
        issue, actions, tape, lower, upper, scenarios, seconds_per_year, quote_minutes=5)
    gross = sum(t["gross_bps"] for t in trades)
    mid = (tape.bid_open + tape.ask_open) / 2
    mid_gross = 0.
    for trade in trades:
        a, b = np.searchsorted(tape.time_ns, [trade["entry_ns"], trade["mark_or_exit_ns"]])
        mid_gross += trade["side"] * 1e4 * (mid[b] - mid[a]) / trade["entry_price"]
    need(all(np.isclose(value["net_total_bps"], gross - value["execution_cost_and_exit_reserve_bps"]
                        - value["financing_bps"], atol=1e-7, rtol=1e-12) for value in summaries.values()),
         "ALL_TRADES_PLUS_TERMINAL_MARK_ACCOUNTING")
    need(mid_gross >= gross - 1e-7 and len(trades) == summaries[CENTRAL]["trades_opened"], "QUOTE_SPREAD_AND_TRADE_COUNTS")
    quarter_net = {}
    for name, series in daily.items():
        close = series.groupby(series.index.quarter).last()
        changes = np.diff(np.r_[0., close.to_numpy()])
        need(len(close) == 4 and np.isclose(changes.sum(), summaries[name]["net_total_bps"]), "QUARTER_BOOKEND")
        quarter_net[name] = {f"Q{q}": float(v) for q,v in zip(close.index, changes, strict=True)}
    return {"scenarios": summaries, "quarter_net_bps": quarter_net, "account": account, "mid_gross_bps": float(mid_gross),
            "quote_gross_bps": float(gross), "spread_cost_bps": float(mid_gross-gross),
            "signal_counts": {str(side): int(np.sum(actions == side)) for side in (-1, 0, 1)},
            "trades": trades}


def plan():
    qref = ref(ROOT.with_name(NAME + "_SOURCE_QUALIFICATION_002.json"))
    q = read(qref)
    host.head_clear(q["source_commit"])
    need(q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and q["real_models_or_data_loaded"] is False, "SOURCE_QUALIFICATION")
    terminal = read(PARENT_TERMINAL)
    parent_plan = read(terminal["plan"])
    parent_result = read(terminal["result"])
    parent_final = ref(context.archive_paths("FINAL", name=PARENT)[2])
    context.archive_verified(parent_final, terminal["plan"], "FINAL", name=PARENT)
    need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0 and terminal["test_data_used"] is False
         and parent_result["calibrated_side_heads"] == 20 and parent_result["test_data_used"] is False
         and parent_result["plan"] == terminal["plan"], "VERIFIED_ALL_FIVE_PARENT")
    boot = read(parent_plan["boot"])
    live = host.current_live_boot()
    boot_keys = ("physical_windows_boot_id", "event_record_id", "event_utc", "wsl_boot_id")
    # This no-fit replay reuses the physical boot. The boot event and WSL
    # identity are stable; the collector's calculated LastBootUpTime drifts.
    need(boot["status"] == "PASS_NEW_PHYSICAL_BOOT_QUALIFIED"
         and all(boot["after"][k] == live[k] for k in boot_keys), "CURRENT_ALREADY_QUALIFIED_BOOT")
    data_terminal, data_result, data_final, prepared = folds.data_parent()
    need(parent_plan["data_terminal"] == data_terminal and parent_plan["data_result"] == data_result
         and parent_plan["data_final"] == data_final, "SAME_ANNUAL_DATA")
    metadata = folds.targets.inspect()
    manifest_ref = metadata["refs"]["native_manifest"]
    manifest = read(manifest_ref)
    need(manifest["prices"] == "MBA" and manifest["timeframe"] == "M5"
         and manifest["timestamp_semantics"] == "bar_start_utc"
         and manifest["requested_end_utc_exclusive"] == "2026-07-01T00:00:00+00:00", "NATIVE_QUOTE_MANIFEST")
    inputs = {str(y): prepared["years"][str(y)]["arrays"] for y in folds.YEARS}
    need(inputs == parent_plan["inputs"], "SAME_FOLD_ARRAYS")
    for y in folds.YEARS[1:]:
        partition = f"year={y}"
        inputs[f"quote_{y}"] = {"path": str(Path(manifest["out_root"]) / partition / "part-000.parquet"),
                                 "sha256": manifest["year_sha256"][partition]}
    cost_ref = ref(COST_RECIPE)
    config = read(cost_ref)["economics_sensitivity"]
    scenarios = {name: config[name] for name in COST_NAMES}
    need(scenarios[CENTRAL]["round_trip_execution_cost_bps"] == 4.
         and scenarios[CENTRAL]["annual_financing_cost_bps"] == [569., 0.], "PREREGISTERED_COST_CENTRAL")
    return {"name": NAME, "source_commit": q["source_commit"], "qualification": qref,
            "parent_terminal": PARENT_TERMINAL, "parent_plan": terminal["plan"], "parent_result": terminal["result"],
            "parent_final": parent_final, "data_terminal": data_terminal, "data_result": data_result,
            "data_final": data_final, "boot": parent_plan["boot"], "current_boot_identity": {k: live[k] for k in boot_keys},
            "native_manifest": manifest_ref,
            "cost_recipe": cost_ref, "scenarios": scenarios, "seconds_per_year": 31557600.,
            "central": CENTRAL, "inputs": inputs, "output_root": str(ROOT), "output_names": [],
            "folds": parent_result["folds"], "timeframes": list(model.TIMEFRAMES), "feature_width": model.FEATURE_WIDTH,
            "rules": {k: [arm, list(tfs)] for k, (arm, tfs) in RULES.items()},
            "confidence_quantile": CONFIDENCE_QUANTILE, "confidence_source": "FIT-Q4 mature issues; agreement strengths only",
            "comparison_arms": ["combined_all_agreement", "always_long"],
            "execution": "Hourly existing issues, one position, 5m delayed exact M5 open, hold until changed signal; annual terminal mark with reserved exit cost",
            "historical_cost_truth_qualified": False, "TEST_authorized": False, "training_authorized": False,
            "fit_calls": 0, "maximum_invocations": 1}


def policy(binding, active):
    policy_ref = ref(host.POLICY)
    p = read(policy_ref); work = p["current_work"]; node = work["direction_low_adverse_work"]
    lane = p[KEY]
    need(lane == node[KEY] and lane["plan"] == binding and lane["remaining_invocations"] == 1
         and all(p.get(k) is False for k in (*host.FLAGS, "tf32_allowed"))
         and lane["training_authorized"] is lane["research_fit_authorized"] is lane["TEST_authorized"] is node["TEST_authorized"] is False
         and lane["execution_authorized"] is active and work["latest_terminal"] == PARENT_TERMINAL, "EXACT_POLICY")
    if active:
        need(lane["state"] == "ACTIVE" and all(o["active_plan"] == binding and o["active_stage"] == KEY for o in (work,node))
             and lane["preflight"] == ref(ROOT.with_name(NAME + "_PREFLIGHT.json")), "ACTIVE")
    else:
        need(lane["state"] == "PREPARED" and all(o["prepared_plan"] == binding and o["active_plan"] is None for o in (work,node)), "PREPARED")
    return policy_ref, lane


def measure(p, guard):
    manifest = read(p["native_manifest"])
    records = {}; members = []
    for year in folds.YEARS[:-1]:
        score_year = year+1
        parent = p["folds"][str(score_year)]
        previous = read(parent["fit"])
        frozen = previous["frozen"]; cal = previous["calibration"]
        need(previous["fit_year"] == year and previous["frozen_before_score"] is True and previous["test_data_used"] is False
             and cal["base_frozen_sha256"] == frozen["frozen_sha256"] and cal["calibration_sha256"] ==
             model._seal({k:v for k,v in cal.items() if k != "calibration_sha256"})
             and parent["scales"] == {tf: h["scale"] for tf,h in cal["heads"].items()}, "EXACT_FROZEN_PARENT")
        fit_ref = p["inputs"][str(year)]
        guard["active_inputs"] = [fit_ref["path"]]
        fit = annual_inputs(fit_ref)
        need(model._axis_report(fit["issue_ns"],fit["source_rows"]) == frozen["fit_axis"], "EXACT_ORIGINAL_FIT_AXIS")
        q4 = fit["issue_ns"] >= int(np.datetime64(f"{year}-10-01","ns").astype(np.int64))
        fit = {k: v[q4] for k,v in fit.items()}
        need(model._axis_report(fit["issue_ns"],fit["source_rows"]) == cal["calibration_axis"], "EXACT_FIT_Q4_AXIS")
        predictions = model.predict_current(frozen, fit.pop("values"), fit, fit_year=year, side_residual_scales=parent["scales"])
        thresholds = cutoffs(predictions)
        rule = host.publish(ROOT / f"FREEZE_{year}.json",
                  {"fit": parent["fit"], "frozen_sha256": frozen["frozen_sha256"], "calibration_sha256": cal["calibration_sha256"],
                   "scales": parent["scales"], "fit_q4_axis": cal["calibration_axis"], "thresholds": thresholds,
                   "rules": p["rules"], "costs": p["scenarios"], "frozen_before_score": True, "test_data_used": False})
        need(read(rule)["thresholds"] == thresholds, "FROZEN_THRESHOLD_READBACK")
        del fit, predictions
        score_ref = p["inputs"][str(score_year)]
        guard["active_inputs"] = [score_ref["path"]]
        sample = annual_inputs(score_ref)
        _, edges = model.annual_bounds(year)
        quarter = np.searchsorted(edges, sample["issue_ns"], side="right")-1
        need(np.array_equal(np.unique(quarter), np.arange(4)), "EXACT_QUARTERS")
        take = sample["issue_ns"] + model.MATURITY_NS < edges[quarter+1]
        sample = {k:v[take] for k,v in sample.items()}
        issue, rows = sample["issue_ns"], sample["source_rows"]
        axis = model._axis_report(issue, rows)
        old_score = read(parent["score"])
        need(axis == old_score["original"]["score_axis"] and len(issue) == parent["score_rows"], "EXACT_PREVIOUS_SCORE_AXIS")
        predictions = model.predict_current(frozen,sample.pop("values"),sample,fit_year=year,side_residual_scales=parent["scales"])
        actions = decisions(predictions,thresholds)
        signals = host.publish(ROOT / f"SIGNALS_{score_year}.json",
                  {"freeze": rule, "axis": axis, "issue_ns": issue.tolist(), "source_rows": rows.tolist(),
                   "actions": {name: x.tolist() for name,x in actions.items()},
                   "all_five_prediction_shapes": {task: list(predictions[task]["candidate"].shape) for task in model.TASKS},
                   "frozen_before_quote_access": True, "test_data_used": False})
        held = read(signals)
        need(held["freeze"] == rule and held["actions"] == {k:v.tolist() for k,v in actions.items()}, "SIGNALS_READBACK")
        quote_ref = p["inputs"][f"quote_{score_year}"]
        guard["active_inputs"] = [quote_ref["path"]]
        tape = read_quotes(quote_ref, score_year, manifest)
        offset = sum(v for k,v in manifest["year_rows"].items() if int(k.split("=")[1]) < score_year)
        at = np.searchsorted(tape.time_ns,issue-BAR_NS)
        need(np.all(at < len(tape.time_ns)) and np.array_equal(tape.time_ns[at],issue-BAR_NS)
             and np.array_equal(at+offset,rows), "EXACT_ISSUE_NATIVE_QUOTE_JOIN")
        results = {name: economics(tape,issue,np.asarray(side,np.int8),int(edges[0]),int(edges[-1]),
                                   p["scenarios"],p["seconds_per_year"]) for name,side in held["actions"].items()}
        need(read(signals)==held and read(rule)["thresholds"]==thresholds, "UNCHANGED_BEFORE_AND_AFTER_QUOTES")
        measured = host.publish(ROOT / f"SCORE_{score_year}.json",
                                {"freeze":rule,"signals":signals,"quote":quote_ref,"axis":axis,"arms":results,"test_data_used":False})
        members.extend((rule,signals,measured))
        records[str(score_year)] = {"freeze":rule,"signals":signals,"score":measured,"rows":len(issue)}
        print(score_year, {name: round(v["scenarios"][CENTRAL]["net_total_bps"],2) for name,v in results.items()}, flush=True)
        del tape, sample, predictions
    guard["active_inputs"] = []
    return {"folds":records,"members":members,"fit_calls":0,"threshold_fits":4,"score_rows":sum(v["rows"] for v in records.values())}


def bundle(label,binding,refs):
    return archive.write_local_archive(NAME,KEY,label,binding,{host.typed(v):v for v in refs},
                                       context.archive_paths(label,name=NAME))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase",choices=("plan","preflight","run","final"))
    phase = parser.parse_args().phase
    if phase != "run":
        host.capped()
    plan_path = ROOT.with_name(NAME + "_PLAN.json")
    if phase == "plan":
        data.frozen._price_fact_dev_payload_guard({"inputs":{},"output_root":str(ROOT),"output_names":[]})
        print(host.publish(plan_path,plan())); return
    binding = ref(plan_path); p = read(binding)
    guard = data.frozen._price_fact_dev_payload_guard(p)
    need(p == plan(), "EXACT_PLAN")
    if phase == "preflight":
        policy(binding,False)
        need(not ROOT.exists() and guard["physical_payload_opens"] == {}, "FRESH_PREFLIGHT")
        pf = host.publish(ROOT.with_name(NAME+"_PREFLIGHT.json"),{"status":"READY","plan":binding,"physical_payload_opens":{},"test_data_used":False})
        refs = [binding,pf,p["qualification"],*read(p["qualification"])["sources"],
                *(p[k] for k in ("parent_terminal","parent_plan","parent_result","parent_final","data_terminal",
                                 "data_result","data_final","boot","native_manifest","cost_recipe")),
                *(f["fit"] for f in p["folds"].values())]
        print(bundle("SOURCE",binding,refs)); return
    if phase == "run":
        cap = data.execution_proof(); policy_ref,lane = policy(binding,True)
        context.archive_verified(lane["source_archive"],binding,"SOURCE",name=NAME)
        need(read(lane["preflight"])["physical_payload_opens"] == {}, "NO_PREFLIGHT_PAYLOAD")
        ROOT.mkdir()
        claim = host.publish(ROOT/"CLAIM.json",{"plan":binding,"policy":policy_ref,"source_archive":lane["source_archive"],
                             "execution":cap,"remaining_invocations":0,"TEST_authorized":False})
        start=time.monotonic()
        try:
            guard["enabled"]=True
            result=measure(p,guard)
            guard["enabled"]=False
            host.head_clear(p["source_commit"])
            need(ref(host.POLICY)==policy_ref and not guard["denied_attempts"] and not FIREWALL["denied_attempts"],"SOURCE_AND_PAYLOAD_BOOKEND")
            result=host.publish(ROOT/"RESULT.json",{**result,"plan":binding,"claim":claim,"payload":guard,
                    "source_unchanged":True,"test_data_used":False,"historical_cost_truth_qualified":False})
        except Exception as exc:
            guard["enabled"]=False
            host.publish(ROOT/"TERMINAL.json",{"status":"ABORTED","exit_code":1,"plan":binding,"claim":claim,
                         "remaining_invocations":0,"relaunch_allowed":False,"test_data_used":False,
                         "failure":str(exc),"wall_seconds":time.monotonic()-start})
            raise
        print(host.publish(ROOT/"TERMINAL.json",{"status":"COMPLETE","exit_code":0,"plan":binding,"claim":claim,"result":result,
                           "remaining_invocations":0,"relaunch_allowed":False,"source_unchanged":True,"test_data_used":False,
                           "wall_seconds":time.monotonic()-start})); return
    terminal=ref(ROOT/"TERMINAL.json"); t=read(terminal)
    need(t["plan"]==binding and t["remaining_invocations"]==0 and t["test_data_used"] is False,"EXACT_TERMINAL")
    refs=[binding,terminal,t["claim"],ref(ROOT.with_name(NAME+"_RUN.log"))]
    if t["exit_code"]==0:
        refs.extend((t["result"],*read(t["result"])["members"]))
    print(bundle("FINAL",binding,refs))


if __name__ == "__main__":
    main()
