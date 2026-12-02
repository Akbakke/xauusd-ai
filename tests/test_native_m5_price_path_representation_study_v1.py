"""Synthetic worker/serialization/scope tests; no genuine fitting or cold proof."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_price_path_representation_study_v1 as w
from gx1.audit import native_m5_price_path_model_study_v1 as controls
from gx1.models import native_m5_price_path_research_v1 as math_owner
from gx1.models import native_m5_price_path_representation_v1 as representation

NORM="a"*64
TICK=300_000_000_000
BASE=1609459200000000000


def binding(path):return {"path":str(path),"sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def document(path,value):
    path.write_text(json.dumps(value,sort_keys=True,allow_nan=False));return binding(path)


def view(n):
    c=math_owner.contract();seq=np.zeros((n,*c["sequence_shape"]),np.float32)
    seq[:,:,0]=(np.arange(n,dtype=np.float32)[:,None]+1)/100
    cat=(np.arange(n)%4).astype(np.int64)[:,None];static=np.eye(4,dtype=np.float32)[cat[:,0]]
    return np.concatenate((seq.reshape(n,-1),static),axis=1),cat


def ae_plan(tmp_path,monkeypatch,n=4):
    flat,cat=view(n);np.save(tmp_path/'FIT_FLAT.npy',flat);np.save(tmp_path/'FIT_CATEGORY.npy',cat)
    c=math_owner.contract();issue=BASE+np.arange(n,dtype=np.int64)*TICK
    fit={"rows":n,"lower_ns":int(issue[0]),"upper_ns":int(issue[-1]+2*TICK),
         "issue_ns_sha256":math_owner._array_sha(issue),"source_rows_sha256":math_owner._array_sha(np.arange(n,dtype=np.int64)+100),
         "certificate":{"path":str(tmp_path/'ORIGINAL_FIT_CERTIFICATE_NOT_OPENED.json'),"sha256":"b"*64}}
    norm={"contract_sha256":NORM,"execution_profile":c["profile_binding"],"fit_population":{
        "issue_rows":n,"cutoff_ns":fit["upper_ns"],"selected_issue_ns_sha256":fit["issue_ns_sha256"],
        "selected_source_rows_sha256":fit["source_rows_sha256"]}}
    normref=document(tmp_path/'NORMALIZATION.json',norm)
    manifest={"schema_version":"gx1_native_future_state_oof_fold_manifest_v1","fold_id":"F1","TEST_rows":0,
        "fit":fit,"normalization":normref,"normalization_sha256":normref["sha256"],
        "input_binding":{"input_normalization_sha256":NORM}}
    mref=document(tmp_path/'F1_MANIFEST.json',manifest)
    identity={"fold_id":"F1","inputs":{"old_fold_manifest":mref},"normalization_sha256":NORM,
              "view_contract_sha256":c["contract_sha256"],"populations":{"fit":{k:fit[k]for k in
              ("rows","lower_ns","upper_ns","issue_ns_sha256","source_rows_sha256")}}}
    scoreflat,_=view(4)
    qual={"identity":identity,"full_population_checked":True,"populations":{"fit":{
        "shape":list(flat.shape),"flat_array_sha256":math_owner._array_sha(flat)},
        "score":{"shape":list(scoreflat.shape),"flat_array_sha256":math_owner._array_sha(scoreflat)}}}
    qref=document(tmp_path/'FEATURE_QUALIFICATION.json',qual)
    monkeypatch.setattr(math_owner.normalization,"require_native_m5_input_normalization_contract",lambda value:value)
    inputs={"old_fold_manifest":mref,"normalization":normref,"feature_qualification":qref,
            "fit_flat_view":binding(tmp_path/'FIT_FLAT.npy'),"fit_category_view":binding(tmp_path/'FIT_CATEGORY.npy')}
    return {"kind":"past_autoencoder","role":"initial","fold_id":"F1","device":"cpu","inputs":inputs},flat,cat,issue


def completed_ae(plan):
    prepared=w.prepare(plan);initial=w.run_stage(plan,prepared)
    science={**plan,"role":"scientific"};trained=w.run_stage(science,w.prepare(science),initial_reference=json.loads(json.dumps(initial)))
    path=Path(plan["inputs"]["old_fold_manifest"]["path"]).parent
    torch.save(trained["checkpoint"],path/'AE_COMPLETE.pt')
    reference={**trained,"checkpoint":binding(path/'AE_COMPLETE.pt')}
    ref=document(path/'AE_RESULT.json',reference)
    return initial,trained,ref


def generic(issue):
    n=len(issue);i=np.arange(n);y=np.repeat((i%3-1).astype(np.float64)[:,None],35,axis=1)
    event=np.repeat((i%2==0)[:,None],40,axis=1)
    rm=np.ones(y.shape,np.bool_);em=np.ones(event.shape,np.bool_)
    y[:,1]=0;rm[:,2]=False;y[:,2]=np.nan;event[:,1]=False;em[:,2]=False;event[:,2]=False
    return {"issue_ns":issue,"regression":y,"regression_mask":rm,"regression_available_ns":np.where(rm,issue[:,None]+TICK,-1),
            "event":event,"event_mask":em,"event_available_ns":np.where(em,issue[:,None]+TICK,-1),
            "regression_names":tuple("r"+str(j)for j in range(35)),"event_names":tuple("e"+str(j)for j in range(40)),
            "target_contract_sha256":"c"*64}


def probe_plan(tmp_path,monkeypatch,n=4):
    plan,flat,cat,issue=ae_plan(tmp_path,monkeypatch,n);_,trained,ref=completed_ae(plan)
    scoreflat,scorecat=view(4);np.save(tmp_path/'SCORE_FLAT.npy',scoreflat);np.save(tmp_path/'SCORE_CATEGORY.npy',scorecat)
    qual=json.loads(Path(plan["inputs"]["feature_qualification"]["path"]).read_text())
    reference=json.loads(Path(ref["path"]).read_text())
    plan.update(kind="frozen_probe")
    plan["inputs"].update(score_flat_view=binding(tmp_path/'SCORE_FLAT.npy'),score_category_view=binding(tmp_path/'SCORE_CATEGORY.npy'),
        fit_population_certificate={"path":str(tmp_path/'FIT_TARGET_CERT.json'),"sha256":"d"*64},
        score_population_certificate={"path":str(tmp_path/'SCORE_TARGET_CERT.json'),"sha256":"e"*64},
        pretrained_checkpoint=reference["checkpoint"],pretraining_reference=ref)
    fit=generic(issue);score=generic(BASE+(np.arange(4,dtype=np.int64)+n+3)*TICK)
    heads=controls.supported_heads(fit,cutoff_ns=int(issue[-1]+2*TICK))
    data={p:{"targets":t,"active_targets":controls._subset(t,heads["active"]),"rows":np.arange(len(t["issue_ns"]),dtype=np.int64),
             "source_rows":np.arange(len(t["issue_ns"]),dtype=np.int64)+100}for p,t in (("fit",fit),("score",score))}
    stats=math_owner.fit_stats(data["fit"]["active_targets"],data["fit"]["rows"],cutoff_ns=int(issue[-1]+2*TICK))
    norm=json.loads(Path(plan["inputs"]["normalization"]["path"]).read_text())
    state={"identity":qual["identity"],"populations":data,"normalization":norm,"view":math_owner.contract(),"stats":stats,"heads":heads,
           "feature_archive_decodes":1,"target_support_scan_passes":1,"target_statistics_passes":1,"event_prior_fit_passes":1,
           "regression_loss_scale_fit_passes":1,"feature_gathers":0,"feature_rows":0,"provider":object()}
    calls=[]
    def prepared(plan):calls.append(plan["kind"]);return copy.deepcopy(state)
    monkeypatch.setattr(controls,"prepare_fold",prepared)
    return plan,calls,trained


def test_ae_prepare_opens_only_own_fit_npy_and_three_json_metadata(tmp_path,monkeypatch):
    plan,_,_,_=ae_plan(tmp_path,monkeypatch);opened=[];loads=[];read=w.read;load=np.load
    monkeypatch.setattr(w,"read",lambda b:(opened.append(Path(b["path"]).name),read(b))[1])
    def allowed(path,*a,**k):
        assert Path(path).suffix==".npy";loads.append(Path(path).name);return load(path,*a,**k)
    monkeypatch.setattr(np,"load",allowed);monkeypatch.setattr(torch,"load",lambda *a,**k:pytest.fail("AE loaded a checkpoint or target"))
    monkeypatch.setattr(w,"_controls",lambda:pytest.fail("AE invoked labeled prepare_fold"))
    prepared=w.prepare(plan)
    assert opened==["F1_MANIFEST.json","NORMALIZATION.json","FEATURE_QUALIFICATION.json"]
    assert loads==["FIT_FLAT.npy","FIT_CATEGORY.npy"]
    assert prepared["counts"]["target_archive_loads"]==prepared["counts"]["SCORE_view_array_loads"]==0
    assert prepared["counts"]["FIT_qualification_rows"]==4 and prepared["counts"]["FIT_qualification_batches"]==1
    assert prepared["prepare_seconds"]>=0


@pytest.mark.parametrize("extra",["score_flat_view","fit_population_certificate","target_archive","Y","event_mask","availability"])
def test_ae_rejects_future_or_score_input_refs_before_any_read(extra,tmp_path,monkeypatch):
    plan,_,_,_=ae_plan(tmp_path,monkeypatch);plan["inputs"][extra]={"path":str(tmp_path/'FUTURE.npz'),"sha256":"f"*64}
    monkeypatch.setattr(w,"read",lambda b:pytest.fail("invalid AE scope reached IO"))
    with pytest.raises(ValueError,match="WHITELISTED_INPUTS_ONLY"):w.prepare(plan)


@pytest.mark.parametrize("fault",["flat_dtype","category","array_sha","norm_axis"])
def test_exact_view_and_own_axis_failure_stops_before_model(fault,tmp_path,monkeypatch):
    plan,flat,cat,_=ae_plan(tmp_path,monkeypatch)
    if fault=="flat_dtype":np.save(tmp_path/'FIT_FLAT.npy',flat.astype(np.float64));plan["inputs"]["fit_flat_view"]=binding(tmp_path/'FIT_FLAT.npy')
    elif fault=="category":cat[0,0]=3;np.save(tmp_path/'FIT_CATEGORY.npy',cat);plan["inputs"]["fit_category_view"]=binding(tmp_path/'FIT_CATEGORY.npy')
    elif fault=="array_sha":flat[0,0]+=1;np.save(tmp_path/'FIT_FLAT.npy',flat);plan["inputs"]["fit_flat_view"]=binding(tmp_path/'FIT_FLAT.npy')
    else:
        q=json.loads(Path(plan["inputs"]["feature_qualification"]["path"]).read_text());q["identity"]["populations"]["fit"]["source_rows_sha256"]="f"*64
        plan["inputs"]["feature_qualification"]=document(tmp_path/'FEATURE_QUALIFICATION.json',q)
    monkeypatch.setattr(representation,"build_autoencoder",lambda **kw:pytest.fail("invalid view built a model"))
    with pytest.raises(ValueError):w.prepare(plan)


def test_ae_probe_times_only_first_batch_and_real_tail_not_io(tmp_path,monkeypatch):
    plan,_,_,_=ae_plan(tmp_path,monkeypatch,97);plan["role"]="probe";result=w.run_stage(plan,w.prepare(plan))
    assert result["probe_rows"]==97 and [p["rows"]for p in result["probe_panels"]]==[96,1]
    assert result["probe_compute_seconds"]==sum(p["model_loss_compute_seconds"]for p in result["probe_panels"])
    assert result["stage_counts"]["model_forwards"]==2 and result["stage_counts"]["model_constructions"]==1
    assert result["optimizer_updates"]==result["stage_counts"]["backward_calls"]==0 and not result["whole_FIT_INITIAL"]


def test_ae_initial_science_json_roundtrip_counts_and_fresh_only(tmp_path,monkeypatch):
    plan,_,_,_=ae_plan(tmp_path,monkeypatch);initial,trained,_=completed_ae(plan)
    assert initial["stage_counts"]["model_forwards"]==1 and initial["optimizer_updates"]==0
    assert trained["optimizer_updates"]==2 and trained["stage_counts"]["model_forwards"]==5
    assert trained["stage_counts"]["optimizer_constructions"]==1 and trained["stage_counts"]["model_constructions"]==1
    assert trained["curves"][0]["metrics"]==initial["metrics"] and not trained["future_labels_used"]
    assert trained["counts"]["target_archive_loads"]==trained["counts"]["target_statistics_passes"]==0
    science={**plan,"role":"scientific"}
    with pytest.raises(ValueError,match="COLD_ONLY_TECHNICAL_RESUME"):
        w.run_stage(science,w.prepare(science),initial_reference=initial,resume_checkpoint=trained["checkpoint"])


def test_wrong_initial_stops_before_optimizer(tmp_path,monkeypatch):
    plan,_,_,_=ae_plan(tmp_path,monkeypatch);initial=w.run_stage(plan,w.prepare(plan));initial["factory_INITIAL"]["factory"]["model_sha256"]="f"*64
    monkeypatch.setattr(representation,"optimizer",lambda model:pytest.fail("wrong INITIAL reached optimizer"))
    with pytest.raises(ValueError,match="OWN_COMPLETED_INITIAL_FACTORY"):
        w.run_stage({**plan,"role":"scientific"},w.prepare(plan),initial_reference=initial)


def test_ae_warm_cold_actual_tail_stopped_process_and_serialized_parent(tmp_path,monkeypatch):
    # Distinct/stopped processes are mocked: genuine new-process qualification remains required.
    plan,_,_,_=ae_plan(tmp_path,monkeypatch,97);initial=w.run_stage(plan,w.prepare(plan));parent={"pid":1,"start_ticks":1,"boot_id":"synthetic"}
    monkeypatch.setattr(w,"_process_identity",lambda:parent)
    warm=w.run_stage({**plan,"role":"warm"},w.prepare(plan),initial_reference=json.loads(json.dumps(initial)))
    cp=warm["checkpoint"];warm={**warm,"checkpoint":{"path":str(tmp_path/'WARM.pt'),"sha256":"f"*64}}
    warm=json.loads(json.dumps(warm));cold={**plan,"role":"cold","inputs":{**plan["inputs"],"warm_checkpoint":warm["checkpoint"]}}
    with pytest.raises(ValueError,match="SEPARATE_COLD_PROCESS"):
        w.run_stage(cold,w.prepare(cold),resume_checkpoint=cp,expected_next_proof=warm)
    monkeypatch.setattr(w,"_process_identity",lambda:{**parent,"pid":2});stopped=[];monkeypatch.setattr(w,"_stopped",lambda p:stopped.append(p))
    result=w.run_stage(cold,w.prepare(cold),resume_checkpoint=cp,expected_next_proof=warm)
    assert stopped==[parent] and result["checkpoint_proof"]==warm["next_checkpoint_proof"]
    assert [v["rows"]for v in warm["steps"]]+[warm["next_step"]["rows"]]==[96,1,96]
    assert [v["rows"]for v in warm["technical_timing"]]==[96,1,96]
    assert all(v["compute_seconds"]>0 for v in warm["technical_timing"])
    assert all("compute_seconds" not in v for v in warm["steps"]+[warm["next_step"]])
    assert len(result["technical_timing"])==1 and result["technical_timing"][0]["rows"]==96
    assert result["stage_counts"]["model_constructions"]==result["stage_counts"]["model_restores"]==result["stage_counts"]["model_forwards"]==1
    assert result["optimizer_updates"]==1


def test_probe_uses_complete_own_pretraining_and_existing_labeled_loader(tmp_path,monkeypatch):
    plan,calls,_=probe_plan(tmp_path,monkeypatch);prepared=w.prepare(plan)
    assert calls==["frozen_probe"] and prepared["control"]["provider"] is None
    assert prepared["counts"]["target_archive_loads"]==2 and prepared["counts"]["generic_and_source_arrays_decoded"]==16
    assert prepared["counts"]["pretraining_checkpoint_loads"]==1 and prepared["counts"]["target_statistics_passes"]==1
    result=w.run_stage(plan,prepared)
    assert result["stage_counts"]["target_statistics_passes"]==1 and result["counts"]["target_statistics_passes"]==2
    assert result["optimizer_updates"]==0


@pytest.mark.parametrize("fault",["not_complete","technical","other_view","wrong_cp"])
def test_probe_rejects_bad_pretraining_before_parameter_copy(fault,tmp_path,monkeypatch):
    plan,_,_=probe_plan(tmp_path,monkeypatch);ref=plan["inputs"]["pretraining_reference"];value=json.loads(Path(ref["path"]).read_text())
    if fault=="not_complete":value["complete_two_passes"]=False
    elif fault=="technical":value["role"]="warm"
    elif fault=="other_view":value["identity"]["FIT_input_bindings"]["fit_flat_view"]["sha256"]="f"*64
    else:value["checkpoint"]["sha256"]="f"*64
    plan["inputs"]["pretraining_reference"]=document(tmp_path/'AE_RESULT.json',value)
    monkeypatch.setattr(torch,"load",lambda *a,**k:pytest.fail("bad pretraining reached model payload"))
    with pytest.raises(ValueError,match="OWN_COMPLETE_AE_RESULT"):w.prepare(plan)


def test_probe_science_frozen_encoder_counts_full_axes_and_publisher(tmp_path,monkeypatch):
    plan,_,_=probe_plan(tmp_path,monkeypatch);initial=w.run_stage(plan,w.prepare(plan));science={**plan,"role":"scientific"}
    prepared=w.prepare(science);prepared["control"]["populations"]["score"]["targets"]["event_mask"][:]=False
    result=w.run_stage(science,prepared,initial_reference=json.loads(json.dumps(initial)))
    assert result["optimizer_updates"]==2 and result["stage_counts"]["model_forwards"]==6
    assert result["stage_counts"]["FIT_forward_rows"]==20 and result["stage_counts"]["SCORE_forward_rows"]==4
    assert result["counts"]["target_statistics_passes"]==2 and result["frozen_encoder_grad_none"]
    prediction=result["SCORE_predictions"]
    assert prediction["regression"].shape==(4,35) and prediction["event_logits"].shape==(4,40)
    assert prediction["event_prediction_valid"][:,0].all() and not prediction["event_prediction_valid"][:,1:3].any()
    assert result["encoder_sha256"]==prepared["pretraining_reference"]["encoder_sha256"]
    metadata={k:v for k,v in result.items()if k not in ("checkpoint","SCORE_predictions")}
    json.loads(json.dumps(metadata,allow_nan=False))


def test_no_old_source_or_launch_authority_is_owned():
    assert not hasattr(w,"main") and not hasattr(w,"run")
    assert w.AE_INPUTS.isdisjoint({"score_flat_view","fit_population_certificate","score_population_certificate","pretrained_checkpoint"})



def test_frozen_probe_cold_observes_direct_restored_factory_and_real_tail(tmp_path,monkeypatch):
    plan,_,_=probe_plan(tmp_path,monkeypatch,97);initial=w.run_stage(plan,w.prepare(plan))
    parent={"pid":1,"start_ticks":1,"boot_id":"synthetic"};monkeypatch.setattr(w,"_process_identity",lambda:parent)
    warm=w.run_stage({**plan,"role":"warm"},w.prepare(plan),initial_reference=json.loads(json.dumps(initial)))
    cp=warm["checkpoint"];warm={**warm,"checkpoint":{"path":str(tmp_path/'PROBE_WARM.pt'),"sha256":"f"*64}}
    warm=json.loads(json.dumps(warm));cold={**plan,"role":"cold","inputs":{**plan["inputs"],"warm_checkpoint":warm["checkpoint"]}}
    monkeypatch.setattr(w,"_process_identity",lambda:{**parent,"pid":2});monkeypatch.setattr(w,"_stopped",lambda identity:None)
    result=w.run_stage(cold,w.prepare(cold),resume_checkpoint=cp,expected_next_proof=warm)
    assert result["checkpoint_proof"]==warm["next_checkpoint_proof"] and result["optimizer_updates"]==1
    assert result["stage_counts"]["model_constructions"]==result["stage_counts"]["model_restores"]==result["stage_counts"]["model_forwards"]==1
    assert [step["rows"]for step in warm["steps"]]+[warm["next_step"]["rows"]]==[96,1,96]
    assert [v["rows"]for v in warm["technical_timing"]]==[96,1,96]
    assert all(v["compute_seconds"]>0 for v in warm["technical_timing"])
    assert all("compute_seconds" not in v for v in warm["steps"]+[warm["next_step"]])
    assert len(result["technical_timing"])==1


def test_observation_keeps_original_autoencoder_math_and_checkpoint(tmp_path,monkeypatch):
    plan,_,_,_=ae_plan(tmp_path,monkeypatch);prepared=w.prepare(plan);initial=w.run_stage(plan,prepared)
    science={**plan,"role":"scientific"};observed=w.run_stage(science,w.prepare(science),initial_reference=initial)
    direct=representation.fit_autoencoder(lambda rows:w._read_fit(prepared,rows),prepared["fit_rows"],
        fit_population_binding=prepared["fit_population_binding"],profile_binding=prepared["view"]["profile_binding"],
        device="cpu",initial_reference=initial["factory_INITIAL"])
    assert observed["checkpoint_proof"]==direct["checkpoint_proof"] and observed["curves"]==direct["curves"]
