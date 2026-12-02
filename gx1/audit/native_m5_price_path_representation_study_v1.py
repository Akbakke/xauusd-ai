"""Bounded CPU representation worker; caller owns admission, IO firewall and FINAL.

AE opens only its own qualified FIT NPY view and three JSON metadata files.
It never invokes the labeled loader or resolves target/SCORE refs embedded in
metadata. Probe target IO is explicit and separately counted. No CLI/launch.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import gc
import hashlib
from pathlib import Path
import resource
import time
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit.native_m5_price_path_research_v1 import read, ref
from gx1.models import native_m5_price_path_research_v1 as math_owner
from gx1.models import native_m5_price_path_representation_v1 as representation

SCHEMA = "gx1_native_m5_price_path_representation_study_v1"
KINDS = ("past_autoencoder", "frozen_probe")
ROLES = ("probe", "initial", "warm", "cold", "scientific")
AE_INPUTS = {"old_fold_manifest", "normalization", "feature_qualification", "fit_flat_view", "fit_category_view"}
PROBE_INPUTS = AE_INPUTS | {"fit_population_certificate", "score_population_certificate", "score_flat_view",
                          "score_category_view", "pretrained_checkpoint", "pretraining_reference"}
PARENT_METADATA = {"source_qualification", "source_design", "feature_result", "feature_terminal", "feature_FINAL_receipt",
                   "feature_FINAL_manifest", "initial_reference", "initial_terminal", "initial_FINAL_receipt", "initial_FINAL_manifest",
                   "warm_reference", "warm_terminal", "warm_FINAL_receipt", "warm_FINAL_manifest",
                   "cold_reference", "cold_terminal", "cold_FINAL_receipt", "cold_FINAL_manifest",
                   "pretraining_terminal", "pretraining_FINAL_receipt", "pretraining_FINAL_manifest"}


def need(ok, reason):
    if not bool(ok): raise ValueError("REPRESENTATION_STUDY_" + reason)


def _rss():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024


def _binding(value, suffix):
    need(type(value) is dict and set(value) == {"path", "sha256"} and type(value["path"]) is str, "TYPED_INPUT")
    path=Path(value["path"])
    math_owner._digest(value["sha256"])
    need(path.is_absolute() and path.resolve() == path and not path.is_symlink() and path.suffix == suffix, "INPUT_SUFFIX_AND_PATH")


def _plan(plan):
    need(type(plan) is dict and plan.get("kind") in KINDS and plan.get("role") in ROLES
         and plan.get("fold_id") in ("F1","F2","F3","F4") and plan.get("device") == "cpu", "EXACT_CPU_STAGE")
    required=set(AE_INPUTS if plan["kind"] == "past_autoencoder" else PROBE_INPUTS)
    if plan["role"] == "cold":required.add("warm_checkpoint")
    inputs=plan.get("inputs")
    need(type(inputs) is dict and required <= set(inputs) <= required | PARENT_METADATA, "WHITELISTED_INPUTS_ONLY")
    for key,binding in inputs.items():
        suffix=".npy" if key.endswith("_view") else ".pt" if key in ("pretrained_checkpoint","warm_checkpoint") else ".json"
        _binding(binding,suffix)
    return required


def _json(prepared, binding):
    _binding(binding,".json"); value=read(binding); prepared["counts"]["own_JSON_metadata_reads"]+=1
    return value


def _common(plan, prepared):
    inputs=plan["inputs"]; manifest=_json(prepared,inputs["old_fold_manifest"])
    norm=_json(prepared,inputs["normalization"]); qualified=_json(prepared,inputs["feature_qualification"])
    need(manifest["schema_version"] == "gx1_native_future_state_oof_fold_manifest_v1"
         and manifest["fold_id"] == plan["fold_id"] and manifest["TEST_rows"] == 0
         and manifest["normalization"] == inputs["normalization"]
         and manifest["normalization_sha256"] == inputs["normalization"]["sha256"], "ORIGINAL_FIT_MANIFEST")
    math_owner.normalization.require_native_m5_input_normalization_contract(norm)
    view=math_owner.contract(norm["execution_profile"]); fit=manifest["fit"]; population=norm["fit_population"]
    need(population["issue_rows"] == fit["rows"] and population["cutoff_ns"] == fit["upper_ns"]
         and population["selected_issue_ns_sha256"] == fit["issue_ns_sha256"]
         and population["selected_source_rows_sha256"] == fit["source_rows_sha256"]
         and manifest["input_binding"]["input_normalization_sha256"] == norm["contract_sha256"], "EXACT_OWN_INPUT_NORMALIZATION")
    identity=qualified["identity"]
    need(qualified["full_population_checked"] is True and identity["fold_id"] == plan["fold_id"]
         and identity["inputs"]["old_fold_manifest"] == inputs["old_fold_manifest"]
         and identity["view_contract_sha256"] == view["contract_sha256"]
         and identity["normalization_sha256"] == norm["contract_sha256"]
         and identity["populations"]["fit"] == {k:fit[k] for k in ("rows","lower_ns","upper_ns","issue_ns_sha256","source_rows_sha256")},
         "COMPLETED_OWN_FEATURE_QUALIFICATION")
    binding={"fold_id":plan["fold_id"],"rows":fit["rows"],"issue_ns_sha256":fit["issue_ns_sha256"],
             "source_rows_sha256":fit["source_rows_sha256"],"input_normalization_sha256":norm["contract_sha256"],
             "view_contract_sha256":view["contract_sha256"],"original_FIT_certificate":copy.deepcopy(fit["certificate"])}
    # Original target certificate is an opaque identity anchor here: never open it.
    _binding(binding["original_FIT_certificate"],".json")
    representation._population(binding,view["profile_binding"])
    prepared.update(manifest=manifest,normalization=norm,view=view,qualification=qualified,fit_population_binding=binding,
                    fit_rows=np.arange(fit["rows"],dtype=np.int64))


def _ae_views(plan, prepared):
    arrays={}
    for key in ("fit_flat_view","fit_category_view"):
        binding=plan["inputs"][key]; need(ref(binding["path"]) == binding,"FIT_VIEW_FILE_SHA")
        arrays[key]=np.load(binding["path"],mmap_mode="r",allow_pickle=False)
        prepared["counts"]["FIT_view_array_loads"]+=1
    flat=arrays["fit_flat_view"]; category=arrays["fit_category_view"]
    expected=prepared["qualification"]["populations"]["fit"]; n=len(prepared["fit_rows"])
    need(isinstance(flat,np.memmap) and flat.mode == "r" and flat.dtype == np.float32
         and list(flat.shape) == expected["shape"] == [n,prepared["view"]["flat_width"]]
         and isinstance(category,np.memmap) and category.mode == "r" and category.dtype == np.int64
         and category.shape == (n,len(prepared["view"]["ctx_cat_names"])),"FIT_VIEW_AXES")
    prepared["FIT_views"]=(flat,category); sha=hashlib.sha256()
    for start in range(0,n,math_owner.BATCH_ROWS):
        take=prepared["fit_rows"][start:start+math_owner.BATCH_ROWS]
        value=_read_fit(prepared,take,qualification=True); sha.update(value["flat_f32"].tobytes())
    need(sha.hexdigest() == expected["flat_array_sha256"],"FULL_FIT_VIEW_ARRAY_SHA")


def _read_fit(prepared, rows, *, qualification=False):
    rows=np.asarray(rows); n=len(prepared["fit_rows"])
    need(rows.dtype == np.int64 and rows.ndim == 1 and 0 < len(rows) <= math_owner.BATCH_ROWS
         and rows.min() >= 0 and rows.max() < n and len(np.unique(rows)) == len(rows),"BOUNDED_FIT_ROWS")
    if "control" in prepared:
        value=_controls()._reader(prepared["control"],"fit")(rows)
    else:
        flat,category=prepared["FIT_views"]; part=np.array(flat[rows],dtype=np.float32,copy=True)
        shape=prepared["view"]["sequence_shape"]; width=int(np.prod(shape))
        value={"flat_f32":part,"sequence_f32":part[:,:width].reshape(len(rows),*shape),
               "static_onehot_f32":part[:,width:],"static_cat_i64":np.array(category[rows],copy=True),
               "contract_sha256":prepared["view"]["contract_sha256"],
               "normalization_sha256":prepared["normalization"]["contract_sha256"]}
    need(type(value) is dict and representation.VIEW_KEYS <= set(value) <= representation.VIEW_KEYS | {"coverage"},"NO_FUTURE_VIEW_FIELDS")
    math_owner._view(value,prepared["view"],prepared["normalization"]["contract_sha256"])
    token="FIT_qualification" if qualification else "FIT_read"
    prepared["counts"][token+"_batches"]+=1;prepared["counts"][token+"_rows"]+=len(rows)
    return value


def _controls():
    # The unlabeled path never invokes or imports this labeled dataset owner.
    from gx1.audit import native_m5_price_path_model_study_v1
    return native_m5_price_path_model_study_v1


def _pretraining(plan, prepared):
    reference=_json(prepared,plan["inputs"]["pretraining_reference"])
    need(reference.get("kind") == "past_autoencoder" and reference.get("role") == "scientific"
         and reference.get("complete") is True and reference.get("complete_two_passes") is True
         and reference.get("checkpoint") == plan["inputs"]["pretrained_checkpoint"]
         and reference.get("fit_population_binding") == prepared["fit_population_binding"]
         and reference.get("identity",{}).get("kind") == "past_autoencoder"
         and reference["identity"].get("FIT_input_bindings") == {k:plan["inputs"][k]for k in sorted(AE_INPUTS)}
         and reference["identity"].get("representation_recipe_sha256") == representation.recipe()["recipe_sha256"],"OWN_COMPLETE_AE_RESULT")
    binding=plan["inputs"]["pretrained_checkpoint"];need(ref(binding["path"]) == binding,"PRETRAINING_CHECKPOINT_FILE_SHA")
    checkpoint=torch.load(binding["path"],map_location="cpu",weights_only=True)
    prepared["counts"]["pretraining_checkpoint_loads"]+=1
    need(ref(binding["path"]) == binding and math_owner.state_proof(checkpoint) == reference["checkpoint_proof"],"PRETRAINING_CHECKPOINT_PROOF")
    representation._pretraining(checkpoint,reference,prepared["fit_population_binding"],prepared["view"])
    prepared.update(pretrained_checkpoint=checkpoint,pretraining_reference=reference)


def prepare(plan):
    started=time.monotonic(); required=_plan(plan)
    fields=("own_JSON_metadata_reads","FIT_view_array_loads","SCORE_view_array_loads","FIT_qualification_batches","FIT_qualification_rows",
            "FIT_read_batches","FIT_read_rows","SCORE_read_batches","SCORE_read_rows","feature_cache_payload_loads",
            "target_archive_loads","generic_and_source_arrays_decoded","target_support_scan_passes","target_statistics_passes",
            "event_prior_fit_passes","regression_loss_scale_fit_passes","pretraining_checkpoint_loads","model_constructions",
            "model_restores","optimizer_constructions","model_forwards","FIT_forward_rows","SCORE_forward_rows","optimizer_steps","backward_calls")
    prepared={"counts":dict.fromkeys(fields,0),"kind":plan["kind"],"required_inputs":{k:copy.deepcopy(plan["inputs"][k])for k in required}}
    _common(plan,prepared)
    if plan["kind"] == "past_autoencoder":
        _ae_views(plan,prepared)
        need(prepared["counts"]["target_archive_loads"] == prepared["counts"]["SCORE_view_array_loads"] == 0,"UNLABELED_WITHHOLDING")
    else:
        control=_controls(); state=control.prepare_fold(plan)
        control.attach_qualified_views(state,plan["inputs"]["feature_qualification"],
            {pop:{key:plan["inputs"][pop+"_"+key+"_view"] for key in ("flat","category")}for pop in ("fit","score")})
        need(state["normalization"] == prepared["normalization"] and state["view"] == prepared["view"]
             and state["stats"] is not None,"SAME_LABELED_FIT_AND_VIEW")
        state["provider"]=None;gc.collect();prepared["control"]=state
        prepared["counts"].update(FIT_view_array_loads=2,SCORE_view_array_loads=2,
            feature_cache_payload_loads=state["feature_archive_decodes"],target_archive_loads=2,
            generic_and_source_arrays_decoded=2*(len(control.dataset.GENERIC_ARRAYS)+1),
            **{k:state[k]for k in ("target_support_scan_passes","target_statistics_passes","event_prior_fit_passes","regression_loss_scale_fit_passes")})
        _pretraining(plan,prepared)
    identity={"kind":plan["kind"],"fit_population_binding":prepared["fit_population_binding"],
        "FIT_input_bindings":{k:copy.deepcopy(plan["inputs"][k])for k in sorted(AE_INPUTS)},
        "representation_recipe_sha256":representation.recipe()["recipe_sha256"],
        "representation_contract_sha256":representation.contract(prepared["view"]["profile_binding"])["contract_sha256"]}
    if plan["kind"] == "frozen_probe":
        original={k:v for k,v in prepared["control"]["identity"].items()if k != "identity_sha256"}
        identity={**original,**identity,"head_profile":prepared["control"]["heads"],
            "pretraining_checkpoint":plan["inputs"]["pretrained_checkpoint"],"pretraining_reference":plan["inputs"]["pretraining_reference"]}
    prepared["identity"]={**identity,"identity_sha256":math_owner._sha(identity)}
    prepared["prepare_seconds"]=time.monotonic()-started
    return prepared


@contextmanager
def _measured(prepared):
    """Narrow existing-factory/step observation; no changed math or generic IO layer."""
    counts=prepared["counts"]; handles=[]; phase={"population":"FIT"}; seen=set()
    def observe(model):
        if id(model) in seen:return model
        seen.add(id(model));counts["model_constructions"]+=1
        def forward(module,args):
            counts["model_forwards"]+=1;counts[phase["population"]+"_forward_rows"]+=len(args[0])
        handles.append(model.register_forward_pre_hook(forward));return model
    build_ae=representation.build_autoencoder;build_probe=representation.build_frozen_probe;make_optimizer=representation.optimizer
    backward=torch.Tensor.backward; stats=math_owner.fit_stats
    restore_ae=representation.restore_autoencoder;restore_probe=representation.restore_frozen_probe
    def ae(*a,**k):return observe(build_ae(*a,**k))
    def probe(*a,**k):return observe(build_probe(*a,**k))
    def restored_ae(*a,**k):
        model,actual=restore_ae(*a,**k);observe(model);return model,actual
    def restored_probe(*a,**k):
        model,actual=restore_probe(*a,**k);observe(model);return model,actual
    def opt(model):
        value=make_optimizer(model);counts["optimizer_constructions"]+=1
        handles.append(value.register_step_post_hook(lambda *a:counts.__setitem__("optimizer_steps",counts["optimizer_steps"]+1)))
        return value
    def back(tensor,*a,**k):counts["backward_calls"]+=1;return backward(tensor,*a,**k)
    def fitted(targets,*a,**k):
        value=stats(targets,*a,**k);counts["target_statistics_passes"]+=1
        counts["event_prior_fit_passes"]+=int(bool(value["event_names"]))
        counts["regression_loss_scale_fit_passes"]+=int(bool(value["regression_names"]))
        return value
    try:
        with patch.object(representation,"build_autoencoder",ae),patch.object(representation,"build_frozen_probe",probe),             patch.object(representation,"optimizer",opt),patch.object(torch.Tensor,"backward",back),patch.object(math_owner,"fit_stats",fitted),\
             patch.object(representation,"restore_autoencoder",restored_ae),patch.object(representation,"restore_frozen_probe",restored_probe):
            yield phase
    finally:
        for handle in handles:handle.remove()


def _build(plan, prepared):
    kwargs={"fit_population_binding":prepared["fit_population_binding"],"profile_binding":prepared["view"]["profile_binding"],"device":"cpu"}
    if plan["kind"] == "past_autoencoder":return representation.build_autoencoder(**kwargs)
    return representation.build_frozen_probe(prepared["pretrained_checkpoint"],
        own_complete_pretraining_reference=prepared["pretraining_reference"],stats=prepared["control"]["stats"],**kwargs)


def _initial(plan, prepared, reference):
    need(type(reference) is dict and reference.get("role") == "initial" and reference.get("kind") == plan["kind"]
         and reference.get("identity") == prepared["identity"] and reference.get("complete") is True
         and reference.get("optimizer_updates") == 0,"OWN_COMPLETED_INITIAL")
    value=reference["factory_INITIAL"]
    need(value.get("role") == "initial" and value.get("complete") is True and value.get("optimizer_updates") == 0
         and value.get("full_FIT_rows") == len(prepared["fit_rows"]),"TYPED_FACTORY_INITIAL")
    return value


def _checkpoint(plan, model, optimizer, cursor):
    fn=representation.checkpoint_autoencoder if plan["kind"] == "past_autoencoder" else representation.checkpoint_frozen_probe
    return fn(model,optimizer,cursor=cursor,curves=[],trajectory="technical")


def _step(plan, prepared, model, actual, rows):
    value=_read_fit(prepared,rows);started=time.monotonic()
    if plan["kind"] == "past_autoencoder":result=representation.reconstruction_step(model,actual,value)
    else:result=representation.supervised_step(model,actual,value,prepared["control"]["populations"]["fit"]["active_targets"],rows)
    elapsed=time.monotonic()-started
    prepared.setdefault("technical_timing",[]).append({"rows":len(rows),"compute_seconds":elapsed,
        "scope":"pure model/loss/backward/optimizer step after FIT view read; excludes IO"})
    return {**result,"row_indices_sha256":math_owner._array_sha(rows),"flat_view_sha256":math_owner._array_sha(value["flat_f32"])}


def _process_identity():
    from gx1.audit.qualify_native_m5_full_gc_direction_v1 import future_cpu_process_identity
    return future_cpu_process_identity()


def _stopped(identity):
    from gx1.audit.qualify_native_m5_full_gc_direction_v1 import future_cpu_parent_stopped
    future_cpu_parent_stopped(identity)


def _probe(plan, prepared, model):
    rows=prepared["fit_rows"];tail=len(rows)%math_owner.BATCH_ROWS
    panels=[rows[:math_owner.BATCH_ROWS]]+([rows[-tail:]]if tail and len(rows)>math_owner.BATCH_ROWS else [])
    before=representation._factory(model); mode=model.training;records=[];seconds=0.
    try:
        model.eval()
        with torch.no_grad():
            for take in panels:
                value=_read_fit(prepared,take);tensors=math_owner._tensors(model,value);started=time.monotonic()
                output=model(*tensors)
                loss=(output["reconstruction_flat"]-tensors[2]).square().mean() if plan["kind"] == "past_autoencoder" else math_owner.masked_loss(
                    output,prepared["control"]["populations"]["fit"]["active_targets"],take,model.stats)[0]
                elapsed=time.monotonic()-started;need(bool(torch.isfinite(loss)),"FINITE_PROBE_LOSS");seconds+=elapsed
                records.append({"rows":len(take),"row_indices_sha256":math_owner._array_sha(take),
                    "flat_view_sha256":math_owner._array_sha(value["flat_f32"]),"model_loss_compute_seconds":elapsed,"loss":float(loss)})
    finally:model.train(mode)
    need(before == representation._factory(model),"PROBE_NONMUTATION")
    return {"probe_rows":sum(len(t)for t in panels),"probe_compute_seconds":seconds,"probe_panels":records,
            "whole_FIT_INITIAL":False,"optimizer_updates":0,"complete":True}


def run_stage(plan, prepared, *, initial_reference=None, resume_checkpoint=None, expected_next_proof=None):
    required=_plan(plan);need(prepared["kind"] == plan["kind"]
        and prepared["required_inputs"] == {k:plan["inputs"][k]for k in required}
        and prepared["fit_population_binding"]["fold_id"] == plan["fold_id"],"PREPARED_STAGE_IDENTITY")
    role=plan["role"];need((resume_checkpoint is not None) == (role == "cold"),"COLD_ONLY_TECHNICAL_RESUME")
    started=time.monotonic();counts_before=copy.deepcopy(prepared["counts"]);rows=prepared["fit_rows"]
    timing_start=len(prepared.get("technical_timing",[]))
    reader=lambda take:_read_fit(prepared,take)
    base={"schema_version":SCHEMA+"_result","kind":plan["kind"],"role":role,"identity":copy.deepcopy(prepared["identity"]),
          "fit_population_binding":copy.deepcopy(prepared["fit_population_binding"]),"prepare_seconds":prepared["prepare_seconds"],
          "recipe":representation.recipe(),"research_only":True,"forecast_authority":False,"normalization_fits":0,
          "event_probability_scope":"not applicable to AE; frozen probe is conditional known-outcome benchmark, not unconditional survival probability",
          "separate_process_cold_proven":False}
    with _measured(prepared) as phase:
        if role == "probe":result=_probe(plan,prepared,_build(plan,prepared))
        elif role == "initial":
            model=_build(plan,prepared)
            value=representation.initial_autoencoder(model,reader,rows) if plan["kind"] == "past_autoencoder" else representation.initial_frozen_probe(
                model,reader,prepared["control"]["populations"]["fit"]["active_targets"],rows)
            result={"factory_INITIAL":value,"factory":value["factory"],"metrics":value["metrics"],
                    "full_FIT_rows":len(rows),"optimizer_updates":0,"complete":True}
        elif role in ("warm","cold"):
            tail=len(rows)%math_owner.BATCH_ROWS;need(len(rows)>math_owner.BATCH_ROWS and tail>0,"REAL_OWN_TECHNICAL_TAIL")
            first,last=rows[:math_owner.BATCH_ROWS],rows[-tail:]
            if role == "warm":
                model=_build(plan,prepared);representation._require_initial(model,_initial(plan,prepared,initial_reference),rows)
                actual=representation.optimizer(model);steps=[_step(plan,prepared,model,actual,take)for take in (first,last)]
                cp2=_checkpoint(plan,model,actual,2);third=_step(plan,prepared,model,actual,first);cp3=_checkpoint(plan,model,actual,3)
                result={"checkpoint":cp2,"checkpoint_proof":math_owner.state_proof(cp2),"next_checkpoint_proof":math_owner.state_proof(cp3),
                        "next_step":third,"steps":steps,"process_identity":_process_identity(),"optimizer_updates":3,"technical_only":True,"complete":True}
            else:
                warm=expected_next_proof
                need(type(warm) is dict and warm.get("kind") == plan["kind"] and warm.get("role") == "warm"
                     and warm.get("identity") == prepared["identity"] and warm.get("complete") is True
                     and warm.get("checkpoint") == plan["inputs"]["warm_checkpoint"]
                     and resume_checkpoint["trajectory"] == "technical" and resume_checkpoint["cursor"] == 2 and resume_checkpoint["curves"] == []
                     and math_owner.state_proof(resume_checkpoint) == warm["checkpoint_proof"],"OWN_TECHNICAL_CP2")
                need(warm["process_identity"] != _process_identity(),"SEPARATE_COLD_PROCESS");_stopped(warm["process_identity"])
                kwargs={"fit_population_binding":prepared["fit_population_binding"],"profile_binding":prepared["view"]["profile_binding"],"device":"cpu"}
                if plan["kind"] == "past_autoencoder":model,actual=representation.restore_autoencoder(resume_checkpoint,**kwargs)
                else:model,actual=representation.restore_frozen_probe(resume_checkpoint,stats=prepared["control"]["stats"],**kwargs)
                prepared["counts"]["model_restores"]+=1
                third=_step(plan,prepared,model,actual,first);cp3=_checkpoint(plan,model,actual,3)
                need(math_owner.state_proof(cp3) == warm["next_checkpoint_proof"] and third == warm["next_step"],"EXACT_NEXT_STEP")
                result={"checkpoint":cp3,"checkpoint_proof":math_owner.state_proof(cp3),"next_step":third,
                        "optimizer_updates":1,"technical_only":True,"separate_process_cold_proven":True,"complete":True}
        else:
            initial=_initial(plan,prepared,initial_reference)
            kwargs={"fit_population_binding":prepared["fit_population_binding"],"profile_binding":prepared["view"]["profile_binding"],"device":"cpu","initial_reference":initial}
            if plan["kind"] == "past_autoencoder":trained=representation.fit_autoencoder(reader,rows,**kwargs)
            else:trained=representation.fit_frozen_probe(reader,prepared["control"]["populations"]["fit"]["active_targets"],rows,
                pretrained_checkpoint=prepared["pretrained_checkpoint"],own_complete_pretraining_reference=prepared["pretraining_reference"],
                cutoff_ns=prepared["manifest"]["fit"]["upper_ns"],**kwargs)
            result={k:trained[k]for k in ("checkpoint","checkpoint_proof","curves","optimizer_updates","complete_two_passes","encoder_sha256")}
            result.update(complete=True,future_labels_used=plan["kind"] != "past_autoencoder")
            if plan["kind"] == "frozen_probe":
                phase["population"]="SCORE";control=prepared["control"]
                def score_reader(take):
                    value=_controls()._reader(control,"score")(take)
                    prepared["counts"]["SCORE_read_batches"]+=1;prepared["counts"]["SCORE_read_rows"]+=len(take)
                    return value
                prediction=representation.predict_frozen_probe(trained["model"],score_reader,control["populations"]["score"]["rows"])
                result["SCORE_predictions"]=_controls().primitive_predictions(control,"score",prediction)
                result["SCORE_predictions"]["identity"]=copy.deepcopy(prepared["identity"])
                result["head_status"]=copy.deepcopy(control["heads"]["status"])
                result["frozen_encoder_grad_none"]=all(p.grad is None and not p.requires_grad for p in trained["model"].encoder.parameters())
    if role in ("warm","cold"):
        result["technical_timing"]=copy.deepcopy(prepared["technical_timing"][timing_start:])
    stage_counts={k:prepared["counts"][k]-counts_before[k]for k in counts_before}
    batches=(len(rows)+math_owner.BATCH_ROWS-1)//math_owner.BATCH_ROWS
    expected_updates={"probe":0,"initial":0,"warm":3,"cold":1,"scientific":math_owner.PASSES*batches}[role]
    need(stage_counts["optimizer_steps"] == stage_counts["backward_calls"] == expected_updates == result["optimizer_updates"],"EXACT_STAGE_UPDATE_COUNTS")
    return {**base,**result,"counts":copy.deepcopy(prepared["counts"]),"stage_counts":stage_counts,
            "seconds":time.monotonic()-started,"peak_RSS_bytes":_rss()}
