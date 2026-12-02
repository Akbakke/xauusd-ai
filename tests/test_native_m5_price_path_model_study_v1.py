"""Synthetic bounded-worker checks; no genuine model/memory/process qualification."""
import copy
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_price_path_model_study_v1 as w
from gx1.models import native_m5_price_path_research_v1 as m

NORM = "a" * 64
TARGET = "b" * 64
TICK = 300_000_000_000
BASE = 1609459200000000000


def targets(n=97, offset=0):
    i = np.arange(n, dtype=np.int64); issue = BASE + (i + offset) * TICK
    y = np.column_stack(((i % 3-1).astype(np.float64), np.zeros(n), np.full(n, np.nan)))
    e = np.column_stack((i % 2 == 0, np.zeros(n, np.bool_), np.zeros(n, np.bool_)))
    mask = np.broadcast_to(np.array([True, True, False]), y.shape).copy()
    available = np.where(mask, issue[:, None] + TICK, -1)
    return {"issue_ns": issue, "regression": y, "regression_mask": mask,
            "regression_available_ns": available.copy(), "regression_names": ("terminal", "zero", "unknown"),
            "event": e, "event_mask": mask.copy(), "event_available_ns": available.copy(),
            "event_names": ("hit", "one_class", "unknown"), "target_contract_sha256": TARGET}


def view(n):
    c = m.contract(); sequence = np.zeros((n, *c["sequence_shape"]), np.float32)
    sequence[:, :, 0] = np.arange(n, dtype=np.float32)[:, None] / max(n, 1)
    category = np.zeros((n, 1), np.int64); static = np.zeros((n, 4), np.float32); static[:, 0] = 1
    return {"sequence_f32": sequence, "static_cat_i64": category, "static_onehot_f32": static,
            "flat_f32": np.concatenate((sequence.reshape(n, -1), static), axis=1),
            "contract_sha256": c["contract_sha256"], "normalization_sha256": NORM}


def fixture(monkeypatch, n=97):
    fit, score = targets(n), targets(4, n+3)
    cutoff = int(fit["issue_ns"][-1] + 2*TICK); heads = w.supported_heads(fit, cutoff_ns=cutoff)
    populations = {p: {"targets": t, "active_targets": w._subset(t, heads["active"]),
                       "source_rows": np.arange(len(t["issue_ns"]), dtype=np.int64)+100,
                       "rows": np.arange(len(t["issue_ns"]), dtype=np.int64)} for p,t in (("fit",fit),("score",score))}
    refs = {key: {"path": "/synthetic/"+key+".json", "sha256": "c"*64} for key in
            ("old_fold_manifest", "fit_population_certificate", "score_population_certificate")}
    identity = {"fold_id": "F1", "inputs": refs, "populations": {"fit": {"upper_ns": cutoff}},
                "identity_sha256": "d"*64}
    c = m.contract(); prepared = {"identity": identity, "view": c, "normalization": {"contract_sha256": NORM},
        "heads": heads, "populations": populations, "stats": m.fit_stats(populations["fit"]["active_targets"], populations["fit"]["rows"], cutoff_ns=cutoff),
        "feature_gathers": 0, "feature_rows": 0, "target_support_scan_passes": 1, "target_statistics_passes": 1,
        "event_prior_fit_passes": 1, "regression_loss_scale_fit_passes": 1}
    views = {p: view(len(data["rows"])) for p,data in populations.items()}
    def reader(prepared, population):
        def read(rows):
            prepared["feature_gathers"] += 1; prepared["feature_rows"] += len(rows)
            return {key: value[rows].copy() if isinstance(value,np.ndarray) else value for key,value in views[population].items()}
        return read
    monkeypatch.setattr(w, "_reader", reader)
    plan = {"fold_id": "F1", "role": "initial", "kind": "linear_logistic", "device": "cpu", "inputs": refs}
    return prepared, plan, views


def test_head_support_retains_unknown_zero_and_oneclass_without_fitted_prior():
    t = targets(); h = w.supported_heads(t, cutoff_ns=int(t["issue_ns"][-1]+2*TICK))
    assert h["active"] == {"regression": [0], "event": [0]}
    assert [row["status"] for row in h["status"]["regression"]] == ["SUPPORTED", "DEGENERATE_ZERO_RMS", "UNKNOWN_NO_FIT_SUPPORT"]
    assert [row["status"] for row in h["status"]["event"]] == ["SUPPORTED", "DEGENERATE_ONE_CLASS", "UNKNOWN_NO_FIT_SUPPORT"]
    assert h["no_fitted_prior_for_unsupported"] is True
    assert h["status"]["event"][1]["empirical_FIT_positive_probability"] == 0


def test_future_fit_availability_stops_before_head_fit():
    t=targets(); cutoff=int(t["issue_ns"][-1]+2*TICK); t["event_available_ns"][0,0]=cutoff
    with pytest.raises(ValueError,match="FIT_MATURITY"): w.supported_heads(t,cutoff_ns=cutoff)


def test_score_prediction_validity_does_not_use_future_outcome_masks(monkeypatch):
    prepared, _, _=fixture(monkeypatch)
    t=prepared["populations"]["score"]["targets"]; t["regression_mask"][:]=False; t["event_mask"][:]=False
    prediction={"regression": np.ones((4,1),np.float64), "event_logits": np.zeros((4,1),np.float64)}
    p=w.primitive_predictions(prepared,"score",prediction)
    assert p["regression_prediction_valid"][:,0].all() and p["event_prediction_valid"][:,0].all()
    assert not p["regression_prediction_valid"][:,1:].any() and np.isnan(p["regression"][:,1:]).all()
    assert len(p["issue_ns"])==4 and len(p["head_status"]["event"])==3


def test_full_qualification_is_streamed_and_has_whole_population_array_proof(monkeypatch):
    prepared, plan, views=fixture(monkeypatch); plan["role"]="feature_qualification"; writes=[]
    r=w.qualify_features(plan,prepared,view_writer=lambda p,rows,value:writes.append((p,len(rows))))
    assert writes==[("fit",96),("fit",1),("score",4)]
    assert r["populations"]["fit"]["flat_array_sha256"]==hashlib.sha256(views["fit"]["flat_f32"].tobytes()).hexdigest()
    assert r["normalization_fits"]==r["model_fits"]==r["optimizer_updates"]==0
    assert r["full_population_checked"] is True and r["full_native_equal_information_claim"] is False


def test_own_whole_fit_initial_before_any_optimizer(monkeypatch):
    prepared, plan, _=fixture(monkeypatch)
    monkeypatch.setattr(m,"_optimizer",lambda model:pytest.fail("INITIAL must not build optimizer"))
    initial=w.run_stage(plan,prepared)
    assert initial["optimizer_updates"]==0 and initial["full_FIT_rows"]==97 and initial["complete"] is True
    assert initial["factory"]["optimizer_updates"]==0
    assert initial["full_FIT_predictions"]["regression"].shape==(97,3)


def test_wrong_initial_factory_stops_before_technical_optimizer(monkeypatch):
    prepared, plan, _=fixture(monkeypatch); initial=w.run_stage(plan,prepared); plan["role"]="warm"
    initial["factory"]["model_sha256"]="f"*64
    monkeypatch.setattr(m,"_optimizer",lambda model:pytest.fail("unqualified INITIAL reached optimizer"))
    with pytest.raises(ValueError,match="OWN_COMPLETED_INITIAL_FACTORY"):w.run_stage(plan,prepared,initial_reference=initial)


def test_warm_real_tail_cold_next_state_and_live_parent_stop(monkeypatch):
    # Synthetic same-process mock proves mechanics only. Root must run real processes.
    prepared, plan, _=fixture(monkeypatch); initial=w.run_stage(plan,prepared); plan["role"]="warm"
    parent={"pid":1,"start_ticks":1,"boot_id":"synthetic"}
    monkeypatch.setattr(w,"_process_identity",lambda:parent)
    warm=w.run_stage(plan,prepared,initial_reference=initial)
    assert [s["rows"] for s in warm["steps"]]+[warm["next_step"]["rows"]]==[96,1,96]
    assert warm["checkpoint"]["cursor"]==2 and warm["optimizer_updates"]==3
    plan["role"]="cold"
    with pytest.raises(ValueError,match="SEPARATE_COLD_PROCESS"):
        w.run_stage(plan,prepared,resume_checkpoint=warm["checkpoint"],expected_next_proof=warm)
    monkeypatch.setattr(w,"_process_identity",lambda:{**parent,"pid":2})
    def live(identity):raise ValueError("PARENT_STILL_RUNNING")
    monkeypatch.setattr(w,"_stopped",live)
    with pytest.raises(ValueError,match="PARENT_STILL_RUNNING"):
        w.run_stage(plan,prepared,resume_checkpoint=warm["checkpoint"],expected_next_proof=warm)
    stopped=[]; monkeypatch.setattr(w,"_stopped",lambda identity:stopped.append(identity))
    cold=w.run_stage(plan,prepared,resume_checkpoint=warm["checkpoint"],expected_next_proof=warm)
    assert stopped==[parent] and cold["checkpoint_proof"]==warm["next_checkpoint_proof"]
    assert cold["next_step"]==warm["next_step"] and cold["optimizer_updates"]==1


def test_scientific_is_fresh_two_passes_with_same_initial_and_fixed_score(monkeypatch):
    prepared, plan, _=fixture(monkeypatch,n=4); initial=w.run_stage(plan,prepared); plan["role"]="scientific"
    result=w.run_stage(plan,prepared,initial_reference=initial)
    assert [r["updates"] for r in result["curves"]]==[0,1,2]
    assert result["curves"][0]["metrics"]==initial["metrics"] and result["optimizer_updates"]==2
    assert result["target_statistics_passes"]==2 and result["event_prior_fit_passes"]==2
    assert result["target_support_scan_passes"]==1
    assert result["SCORE_predictions"]["regression_prediction_valid"][:,0].all()
    with pytest.raises(ValueError,match="COLD_ONLY_TECHNICAL_RESUME"):
        w.run_stage(plan,prepared,initial_reference=initial,resume_checkpoint=result["checkpoint"])


def test_scientific_wrong_initial_stops_in_factory_before_optimizer(monkeypatch):
    prepared, plan, _=fixture(monkeypatch,n=4); initial=w.run_stage(plan,prepared); plan["role"]="scientific"
    initial["identity"]={"wrong":True}
    monkeypatch.setattr(m,"_optimizer",lambda model:pytest.fail("scientific INITIAL mismatch reached optimizer"))
    with pytest.raises(ValueError,match="OWN_COMPLETED_INITIAL_FACTORY"):
        w.run_stage(plan,prepared,initial_reference=initial)


def test_no_supported_fit_tasks_cannot_create_fake_model(monkeypatch):
    prepared, plan, _=fixture(monkeypatch,n=4); prepared["stats"]=None
    monkeypatch.setattr(m,"build_model",lambda *a,**k:pytest.fail("unknown tasks constructed model"))
    with pytest.raises(ValueError,match="NO_SUPPORTED_FIT_TASKS"):w.run_stage(plan,prepared)


def test_gbdt_missing_capacity_or_dense_view_stops_before_library(monkeypatch):
    prepared, plan, _=fixture(monkeypatch,n=4); plan.update(kind="lightgbm",role="scientific")
    monkeypatch.setattr(m,"fit_lightgbm",lambda *a,**k:pytest.fail("unmeasured GBDT allocation"))
    with pytest.raises(ValueError,match="GBDT_QUALIFIED_F32_VIEWS_REQUIRED"):w.run_stage(plan,prepared)
    with pytest.raises(ValueError,match="GBDT_SCIENTIFIC_ONLY"):
        w.run_stage({**plan,"role":"warm"},prepared)


def test_exact_old_issue_source_join_and_normalization_are_required(monkeypatch):
    fit, score=targets(4),targets(4,7); all_issue=np.concatenate((fit["issue_ns"],score["issue_ns"]))
    source=np.arange(8,dtype=np.int64)+100; refs={key:{"path":"/synthetic/"+key,"sha256":"a"*64} for key in
        ("old_fold_manifest","fit_population_certificate","score_population_certificate")}
    levels={"path":"/synthetic/levels","sha256":"b"*64}; schema=w.dataset.model_schema("F1",levels)
    def expand(t):
        t=copy.deepcopy(t)
        for group,width in (("regression",35),("event",40)):
            for suffix in ("","_mask","_available_ns"):t[group+suffix]=np.repeat(t[group+suffix][:,:1],width,axis=1)
            t[group+"_names"]=tuple(schema[group+"_names"])
        t["target_contract_sha256"]=schema["contract_sha256"]; return t
    fit,score=expand(fit),expand(score)
    old={"fold_id":"F1","source_snapshot":{"source":1},"source_dataset":{"data":1},"input_binding":{"binding":1}}
    certs={}; tasks={}; schema_ref={"path":"/synthetic/schema","sha256":"c"*64}
    for p,t,rows in (("fit",fit,source[:4]),("score",score,source[4:])):
        d={"rows":4,"lower_ns":int(t["issue_ns"][0]),"upper_ns":int(t["issue_ns"][-1]+2*TICK),
           "issue_ns_sha256":m._array_sha(t["issue_ns"]),"source_rows_sha256":m._array_sha(rows),
           "arrays":{"old":p},"certificate":{"oldcert":p}}
        old[p]=d; certs[p]={**d,"schema_version":w.dataset.SCHEMA+"_population_certificate","fold_id":"F1","population_role":p.upper(),
            "source_snapshot":old["source_snapshot"],"source_dataset":old["source_dataset"],"original_arrays":d["arrays"],
            "original_certificate":d["certificate"],"TEST_rows":0,"M1_used":False,"levels":levels,"model_schema":schema_ref,
            "target_contract_sha256":schema["contract_sha256"]}; tasks[p]=t
    provider=SimpleNamespace(issue_ns=all_issue,source_row=source,input_ready=np.ones(8,np.bool_),input_binding=lambda norm:old["input_binding"])
    norm={"contract_sha256":NORM,"execution_profile":m.contract()["profile_binding"]}
    monkeypatch.setattr(w.prefix,"metadata",lambda binding:{"manifest_value":old,"normalization":norm})
    monkeypatch.setattr(w.prefix,"_owners",lambda:(None,None,None,None))
    def population(binding):return "fit" if binding==refs["fit_population_certificate"] else "score"
    monkeypatch.setattr(w,"read",lambda binding:schema if binding==schema_ref else certs[population(binding)])
    monkeypatch.setattr(w.dataset,"load_model_targets",lambda binding:tasks[population(binding)])
    plan={"fold_id":"F1","inputs":refs}
    prepared=w.prepare_fold(plan,shared_provider=provider)
    assert prepared["feature_archive_decodes"]==0 and prepared["identity"]["normalization_sha256"]==NORM
    provider.source_row=source.copy(); provider.source_row[0]+=1
    with pytest.raises(ValueError,match="EXACT_PROVIDER_SOURCE_ROWS"):w.prepare_fold(plan,shared_provider=provider)
    provider.source_row=source; provider.input_binding=lambda norm:{"wrong":1}
    with pytest.raises(ValueError,match="EXACT_OLD_INPUT_NORMALIZATION"):w.prepare_fold(plan,shared_provider=provider)
