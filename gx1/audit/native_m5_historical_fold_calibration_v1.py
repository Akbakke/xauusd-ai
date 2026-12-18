"""Materialize annual historical cohorts, then run four prebound calibrated folds."""

import argparse
import time
from pathlib import Path

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np

from gx1.audit import build_native_m5_ta_feature_cache_v1 as cache
from gx1.audit import native_m5_early_development_calibration_v1 as calibration
from gx1.audit import native_m5_early_development_data_run_v1 as data
from gx1.audit import native_m5_early_development_features_v1 as features
from gx1.audit import native_m5_early_development_model_v1 as model
from gx1.audit import native_m5_early_development_run_v1 as prior
from gx1.audit import native_m5_early_development_targets_v1 as targets
from gx1.audit import native_m5_five_tf_genuine_features_v1 as genuine

host, archive, context = data.host, data.archive, data.context
need, ref, read = data.need, host.file_ref, host.read
NAMES = {"data": archive.HISTORICAL_FOLD_DATA_NAME, "folds": archive.HISTORICAL_FOLD_NAME}
ALL_TIMEFRAMES = False


def select_all_timeframes():
    global ALL_TIMEFRAMES
    ALL_TIMEFRAMES = True
    NAMES["folds"] = archive.HISTORICAL_ALL_TF_NAME


def boot_context():
    return archive.historical_all_tf_boot() if ALL_TIMEFRAMES else archive.historical_fold_boot()


YEARS = tuple(range(2021, 2026))
EDGES = tuple(int(np.datetime64(str(y), "ns").astype(np.int64)) for y in range(2021, 2027))
CACHE = Path("/home/andre2/GX1_RUNS/NATIVE_M5_TECHNICAL_ONLY_CACHE_20261129_001")
SNAPSHOT = {"path": str(CACHE / "FEATURE_INPUTS.json"),
            "sha256": "a01de76521d9c831302ff3f2509815fadc8f90448b1f997732307caa7ac1088c"}
CACHE_RESULT = {"path": str(CACHE / "RESULT.json"),
                "sha256": "0062bb4da89b357688bbdd4bb14d93964a34b613c723407965ca9d8d3ef8281a"}
CACHE_TERMINAL = {"path": str(CACHE / "TERMINAL.json"),
                  "sha256": "a0d4e1d68132634ecfcbf495f758840ccdb8ec1ad65736fa5800ea704d36f440"}


def path(stage, suffix=""):
    return host.EVIDENCE / (NAMES[stage] + suffix)


def data_inputs():
    snap, result, terminal = map(read, (SNAPSHOT, CACHE_RESULT, CACHE_TERMINAL))
    report = result["report"]
    source = snap["surfaces_metadata"]["source_binding"]
    axes = snap["surfaces_metadata"]["axes"]
    t = targets.bindings()
    targets.inspect(t)
    need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
         and terminal["result"] == CACHE_RESULT and terminal["plan"] == result["plan"]
         and result["status"] == "COMPLETE_TECHNICAL_ONLY_CACHE"
         and report["snapshot"] == SNAPSHOT and report["archive"] == snap["archive"]
         and snap["reload_all_arrays_dtype_shape_equal_nan_and_bytes_sha256"] is True
         and snap["model_forwards"] == snap["optimizer_steps"] == report["counts"]["target_values_decoded"] == 0
         and source["native_m5_manifest"] == t["native_manifest"]
         and axes["issue_start_ns"] == EDGES[0] and axes["issue_end_ns"] == source["source_spec"]["cutoff_ns"]
         and EDGES[-1] <= axes["issue_end_ns"] == targets._RAW_CUTOFF_NS
         and axes["parameter_available_ns"] < EDGES[0],
         "EXACT_PRETEST_RAW_TECHNICAL_SNAPSHOT")
    return {"snapshot": SNAPSHOT, "cache_result": CACHE_RESULT, "cache_terminal": CACHE_TERMINAL,
            "feature_archive": snap["archive"], **t}


def data_parent():
    t_ref = ref(path("data") / "TERMINAL.json")
    t = read(t_ref)
    final = ref(context.archive_paths("FINAL", name=NAMES["data"])[2])
    context.archive_verified(final, t["plan"], "FINAL", name=NAMES["data"])
    need(t["status"] == "COMPLETE" and t["test_data_used"] is False, "COMPLETE_DATA_OWNER")
    result = read(t["result"])
    need(result["fit_calls"] == result["score_calls"] == 0
         and set(result["years"]) == {str(year) for year in YEARS}, "FIVE_DATA_ONLY_YEARS")
    return t_ref, t["result"], final, result


def original_campaign():
    terminal = boot_context().previous_terminal
    t = read(terminal)
    name = archive.HISTORICAL_FOLD_NAME
    final = ref(context.archive_paths("FINAL", name=name)[2])
    context.archive_verified(final, t["plan"], "FINAL", name=name)
    need(t["status"] == "COMPLETE" and t["test_data_used"] is False and t["remaining_invocations"] == 0,
         "EXACT_MATCHED_ORIGINAL_CAMPAIGN")
    result = read(t["result"])
    need(result["fit_calls"] == result["score_calls"] == 8 and result["test_data_used"] is False
         and set(result["folds"]) == {str(year) for year in YEARS[1:]}, "COMPLETE_ORIGINAL_FOLDS")
    return {"terminal": terminal, "plan": t["plan"], "result": t["result"], "final": final,
            "folds": {year: {k: f[k] for k in ("fit", "score")} for year, f in result["folds"].items()}}


def plan(stage):
    qualification = ref(path(stage, "_SOURCE_QUALIFICATION.json"))
    q = read(qualification)
    host.head_clear(q["source_commit"])
    need(q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and q["real_models_or_data_loaded"] is False and q["cases_passed"] > 0, "QUALIFICATION")
    result = {"name": NAMES[stage], "stage": stage, "source_commit": q["source_commit"],
              "qualification": qualification, "output_root": str(path(stage)),
              "TEST_authorized": False, "native_training_authorized": False, "maximum_invocations": 1,
              "years": list(YEARS), "timeframes": list(model.TIMEFRAMES),
              "design": "Adjacent annual FIT and SCORE, 24h maturity purge, Q4 calibration after pre-Q4 FIT, only M15 residual scale."}
    if stage == "data":
        result.update(inputs=data_inputs(), output_names=[f"YEAR_{y}.npz" for y in YEARS],
                      fit_calls=0, score_calls=0)
    else:
        boot = boot_context()
        post = ref(boot.post_path)
        archive.require_current_boot(post, source_commit=q["source_commit"], source_qualification=qualification, context=boot)
        terminal, data_result, final, prepared = data_parent()
        result.update(boot=post, data_terminal=terminal, data_result=data_result, data_final=final,
                      inputs={str(y): prepared["years"][str(y)]["arrays"] for y in YEARS},
                      output_names=[], calibration_fits=4, score_calls=8)
        if ALL_TIMEFRAMES:
            result.update(design="Same adjacent annual folds and purges; five independent Q4 side residual scales.",
                          fit_calls=4, reused_full_fits=4, calibrated_side_heads=20,
                          original_campaign=original_campaign())
        else:
            result.update(fit_calls=8, preceding_failed_terminal=archive.HISTORICAL_FOLD_FAILED,
                          solver_diagnosis=archive.HISTORICAL_FOLD_DIAGNOSIS)
    return result


def policy(stage, binding, *, active):
    policy_ref = ref(host.POLICY)
    p = read(policy_ref)
    work = p["current_work"]
    node = work["direction_low_adverse_work"]
    key = NAMES[stage].lower()
    lane = p[key]
    need(lane == node[key] and lane["plan"] == binding and lane["remaining_invocations"] == 1
         and all(p.get(k) is False for k in (*host.FLAGS, "tf32_allowed"))
         and lane["training_authorized"] is lane["TEST_authorized"] is node["TEST_authorized"] is False
         and lane["execution_authorized"] is active
         and lane["research_fit_authorized"] is (active and stage == "folds"), "EXACT_STAGE_POLICY")
    if active:
        need(lane["state"] == "ACTIVE" and all(o["active_plan"] == binding and o["active_stage"] == key
             for o in (work,node)) and lane["preflight"] == ref(path(stage,"_PREFLIGHT.json")), "ACTIVE")
    else:
        need(lane["state"] == "PREPARED" and all(o["prepared_plan"] == binding and o["active_plan"] is None
             for o in (work,node)), "PREPARED")
    return policy_ref, lane


def bundle(stage, label, binding, refs):
    return archive.write_local_archive(NAMES[stage], NAMES[stage].lower(), label, binding,
          {host.typed(item): item for item in refs}, context.archive_paths(label, name=NAMES[stage]))


def materialize(p):
    provider = cache.load_snapshot(p["inputs"]["snapshot"])
    layout = genuine._layout(provider.surfaces)
    need(len(layout["names"]) == model.FEATURE_WIDTH and layout["snapshot_width"] == 1378
         and set(provider.tf_values) == set(model.TIMEFRAMES)
         and len(provider.profile["local_specialists"]) == 8
         and len(provider.profile["native_xau_d1_context_fields"]) == 4, "EXACT_FIVE_TF_FEATURE_LAYOUT")
    rows, partition, coverage = features._selected_rows(provider,
         partitions=tuple((str(y), None) for y in YEARS), bounds=EDGES)
    issue = provider.issue_ns[rows]
    values = genuine._project(provider, layout, issue, rows)
    del provider
    tape = targets.open_archive(targets.bindings(), fold_edges_ns=EDGES)
    years = {}
    for i, year in enumerate(YEARS):
        select = partition == i
        labels = targets.gather(tape, issue[select], rows[select], fold_upper_ns=EDGES[i+1])
        pack = {"values": values[select], **{k: labels[k] for k in model.LABEL_KEYS}}
        model._inputs(pack["values"], labels)
        years[str(year)] = data.study._publish_direction_path_npz(path("data"), f"YEAR_{year}.npz", pack)
        print(year, int(select.sum()), flush=True)
    return {"years": years, "coverage": coverage, "columns": list(layout["names"]),
            "timeframes": list(model.TIMEFRAMES), "fit_calls": 0, "score_calls": 0}


def matched(first, second, *, all_timeframes=False):
    need(first["score_axis"] == second["score_axis"], "MATCHED_ISSUE_AXIS")
    pairs = [(first["pooled"], second["pooled"]), *zip(first["quarters"].values(), second["quarters"].values(), strict=True)]
    for a, b in pairs:
        for tf in model.TIMEFRAMES:
            x, y = a["timeframes"][tf], b["timeframes"][tf]
            if all_timeframes:
                need(x["support"] == y["support"]
                     and all(x["arms"][arm] == y["arms"][arm] for arm in ("prior", "persistence"))
                     and x["arms"]["candidate"]["activity"] == y["arms"]["candidate"]["activity"],
                     "EXACT_FIVE_TF_MATCHED_CONTROL")
            else:
                need(x == y if tf != "M15" else x["support"] == y["support"] and
                     all(x["arms"][arm] == y["arms"][arm] for arm in ("prior","persistence")), "EXACT_MATCHED_CONTROL")


def run_folds(p, guard):
    folds = {}
    members = []
    for year in YEARS[:-1]:
        fit_ref = p["inputs"][str(year)]
        guard["active_inputs"] = [fit_ref["path"]]
        previous = dict(guard["physical_payload_opens"])
        train = prior.load(fit_ref, ("values", *model.LABEL_KEYS))
        values = train.pop("values")
        original_refs = p["original_campaign"]["folds"][str(year+1)] if ALL_TIMEFRAMES else None
        if ALL_TIMEFRAMES:
            old_fit = read(original_refs["fit"])
            need(old_fit["fit_year"] == year and old_fit["frozen_before_score"] is True
                 and old_fit["test_data_used"] is False, "MATCHED_FULL_YEAR_FIT")
            fitted = old_fit["frozen"]
        else:
            fitted = model.fit(values, train, fit_year=year)
        cal = calibration.fit(values, train, fitted, fit_year=year, all_timeframes=ALL_TIMEFRAMES)
        del values, train
        need({k for k, v in guard["physical_payload_opens"].items() if v != previous.get(k, 0)}
             == {fit_ref["path"]}, "FIT_ONLY_OWN_YEAR")
        frozen = host.publish(path("folds") / f"FIT_{year}.json", {"frozen": fitted, "calibration": cal,
                  "fit_year": year, "frozen_before_score": True, "test_data_used": False,
                  **({"reused_full_fit": original_refs["fit"]} if ALL_TIMEFRAMES else {})})
        held = read(frozen)
        fitted, cal = held["frozen"], held["calibration"]
        if ALL_TIMEFRAMES:
            scales = calibration.verify_all(cal, fitted, fit_year=year, legacy=old_fit["calibration"])
        else:
            calibration.verify(cal, fitted, fit_year=year)
        need(fitted["frozen_sha256"] == model._seal({k:v for k,v in fitted.items() if k != "frozen_sha256"}),
             "FROZEN_BEFORE_SCORE_OUTCOME_ACCESS")
        score_ref = p["inputs"][str(year+1)]
        guard["active_inputs"] = [score_ref["path"]]
        previous = dict(guard["physical_payload_opens"])
        dev = prior.load(score_ref, ("values", *model.LABEL_KEYS))
        _, edges = model.annual_bounds(year)
        quarter = np.searchsorted(edges, dev["issue_ns"], side="right") - 1
        need(np.array_equal(np.unique(quarter), np.arange(4)), "FOUR_SCORE_QUARTERS")
        take = dev["issue_ns"] + model.MATURITY_NS < edges[quarter+1]
        values = dev.pop("values")[take]
        labels = {k: v[take] for k,v in dev.items()}
        original = model.score(fitted, values, labels, fit_year=year)
        if ALL_TIMEFRAMES:
            adjusted = model.score(fitted, values, labels, fit_year=year, side_residual_scales=scales)
            old_score = read(original_refs["score"])
            need(original == old_score["original"], "EXACT_PREVIOUS_UNCALIBRATED_SCORE")
            panels = [(adjusted["pooled"], old_score["calibrated"]["pooled"]),
                      *zip(adjusted["quarters"].values(), old_score["calibrated"]["quarters"].values(), strict=True)]
            need(all(x["timeframes"]["M15"] == y["timeframes"]["M15"] for x, y in panels),
                 "EXACT_PREVIOUS_CALIBRATED_M15_SCORE")
            controls = {"reference_arms_and_candidate_activity_identical": True,
                        "previous_original_and_calibrated_M15_identical": True}
        else:
            adjusted = model.score(fitted, values, labels, fit_year=year, m15_residual_scale=cal["scale"])
            controls = {"other_timeframes_identical": True}
        matched(original, adjusted, all_timeframes=ALL_TIMEFRAMES)
        need({k for k,v in guard["physical_payload_opens"].items() if v != previous.get(k,0)}
             == {score_ref["path"]} and read(frozen) == held, "SCORE_ONLY_AFTER_UNCHANGED_FROZEN_FIT")
        measured = host.publish(path("folds") / f"SCORE_{year+1}.json",
             {"fit_year": year,"score_year": year+1,"frozen": frozen,"calibration": cal,
              "original": original,"calibrated": adjusted,**controls,"test_data_used":False})
        members.extend((frozen,measured))
        scale_record = {"scales": scales} if ALL_TIMEFRAMES else {"scale": cal["scale"]}
        folds[str(year+1)] = {"fit": frozen, "score": measured, **scale_record,
                              "score_rows": original["score_axis"]["rows"]}
        print(year+1, scale_record, original["score_axis"]["rows"], flush=True)
        del values, labels, dev
    guard["active_inputs"] = []
    counts = {"fit_calls": 4, "reused_full_fits": 4, "calibrated_side_heads": 20} if ALL_TIMEFRAMES else {"fit_calls": 8}
    return {"folds": folds, "members": members, **counts, "calibration_fits": 4, "score_calls": 8}


def run(stage, p, binding, guard):
    cap = data.execution_proof()
    policy_ref,lane = policy(stage,binding,active=True)
    context.archive_verified(lane["source_archive"],binding,"SOURCE",name=NAMES[stage])
    check = read(lane["preflight"])
    need(check["plan"] == binding and check["physical_payload_opens"] == {}, "EMPTY_PREFLIGHT")
    root = path(stage)
    root.mkdir()
    claim = host.publish(root/"CLAIM.json", {"plan":binding,"policy":policy_ref,"execution":cap,
          "source_archive":lane["source_archive"],"remaining_invocations":0,"TEST_authorized":False})
    start = time.monotonic()
    try:
        guard["enabled"] = True
        result = materialize(p) if stage == "data" else run_folds(p,guard)
        guard["enabled"] = False
        host.head_clear(p["source_commit"])
        need(ref(host.POLICY) == policy_ref and not guard["denied_attempts"] and not FIREWALL["denied_attempts"],
             "SOURCE_AND_PAYLOAD_BOOKEND")
        result = host.publish(root/"RESULT.json", {**result,"plan":binding,"claim":claim,"payload":guard,
                         "source_unchanged":True,"test_data_used":False})
    except Exception as exc:
        guard["enabled"] = False
        host.publish(root/"TERMINAL.json", {"status":"ABORTED","exit_code":1,"plan":binding,
            "claim":claim,"remaining_invocations":0,"relaunch_allowed":False,"test_data_used":False,
            "failure":str(exc),"wall_seconds":time.monotonic()-start})
        raise
    return host.publish(root/"TERMINAL.json", {"status":"COMPLETE","exit_code":0,"plan":binding,"claim":claim,
           "result":result,"remaining_invocations":0,"relaunch_allowed":False,"source_unchanged":True,
           "test_data_used":False,"wall_seconds":time.monotonic()-start})


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage",choices=("data","folds"))
    parser.add_argument("phase",choices=("plan","preflight","run","final","inspect-pre","dispatch","inspect-post"))
    parser.add_argument("--all-timeframes", action="store_true")
    args = parser.parse_args()
    stage, phase = args.stage, args.phase
    if args.all_timeframes:
        need(stage == "folds", "ALL_TIMEFRAMES_FOLDS_ONLY")
        select_all_timeframes()
    if phase != "run":
        cap=host.capped()
    if phase in ("inspect-pre","dispatch","inspect-post"):
        need(stage == "folds", "FOLDS_BOOT_ONLY")
        boot=boot_context()
        q=read(ref(boot.qual_path))
        print(archive.boot_phase(phase,ref(boot.scope_path),q["source_commit"],cap,context=boot))
        return
    if phase == "plan":
        guard=data.frozen._price_fact_dev_payload_guard({"inputs":{},"output_root":str(path(stage)),"output_names":[]})
        print(host.publish(path(stage,"_PLAN.json"),plan(stage)))
        return
    binding=ref(path(stage,"_PLAN.json"))
    p=read(binding)
    guard=data.frozen._price_fact_dev_payload_guard(p)
    need(p == plan(stage), "EXACT_PLAN")
    if phase == "preflight":
        policy(stage,binding,active=False)
        need(not path(stage).exists() and not guard["denied_attempts"], "FRESH_OUTPUT")
        receipt=host.publish(path(stage,"_PREFLIGHT.json"),{"status":"READY","plan":binding,
                              "physical_payload_opens":guard["physical_payload_opens"],"test_data_used":False})
        q=read(p["qualification"])
        members=[binding,p["qualification"],receipt,*q["sources"]]
        if stage == "data":
            members.extend(item for item in p["inputs"].values() if Path(item["path"]).suffix == ".json")
        else:
            members.extend((p["data_terminal"], p["data_result"], p["data_final"]))
            if ALL_TIMEFRAMES:
                campaign = p["original_campaign"]
                members.extend(campaign[k] for k in ("terminal", "plan", "result", "final"))
                members.extend(f["fit"] for f in campaign["folds"].values())
            else:
                members.extend((p["preceding_failed_terminal"], p["solver_diagnosis"]))
            members.extend(archive.boot_archive_refs(p["boot"], context=boot_context()))
        print(bundle(stage,"SOURCE",binding,list({v["path"]:v for v in members}.values())))
    elif phase == "run":
        print(run(stage,p,binding,guard))
    else:
        term_ref=ref(path(stage)/"TERMINAL.json"); term=read(term_ref)
        need(term["plan"] == binding and term["test_data_used"] is False and term["remaining_invocations"] == 0, "CLOSED_TERMINAL")
        members=[binding,term_ref,term["claim"],ref(path(stage,"_RUN.log"))]
        if term["exit_code"]==0:
            result=read(term["result"]); members.extend((term["result"],*result.get("members",[])))
        print(bundle(stage,"FINAL",binding,members))


if __name__=="__main__":
    main()
