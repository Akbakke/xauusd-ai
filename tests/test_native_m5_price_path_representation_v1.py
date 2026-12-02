"""Synthetic source/mechanics tests, not genuine fit, capacity or transfer utility."""
import copy
import inspect

import numpy as np
import pytest
import torch

from gx1.models import native_m5_price_path_research_v1 as owner
from gx1.models import native_m5_price_path_representation_v1 as r

NORM = "a"*64
TICK = 300_000_000_000
BASE = 1609459200000000000


def fixture(n=4):
    c=owner.contract(); sequence=np.zeros((n,*c["sequence_shape"]),np.float32)
    sequence[:,:,0]=(np.arange(n,dtype=np.float32)[:,None]+1)/10
    categories=(np.arange(n)%4).astype(np.int64)[:,None]; static=np.eye(4,dtype=np.float32)[categories[:,0]]
    flat=np.concatenate((sequence.reshape(n,-1),static),axis=1)
    view={"sequence_f32":sequence,"static_cat_i64":categories,"static_onehot_f32":static,"flat_f32":flat,
          "contract_sha256":c["contract_sha256"],"normalization_sha256":NORM,
          "coverage":{"fixture_only":True}}
    issue=BASE+np.arange(n,dtype=np.int64)*TICK
    binding={"fold_id":"F1","rows":n,"issue_ns_sha256":owner._array_sha(issue),
             "source_rows_sha256":owner._array_sha(np.arange(n,dtype=np.int64)+100),
             "input_normalization_sha256":NORM,"view_contract_sha256":c["contract_sha256"],
             "original_FIT_certificate":{"path":"/synthetic/F1_FIT_CERTIFICATE.json","sha256":"b"*64}}
    rows=np.arange(n,dtype=np.int64)
    def read(take):return {k:v[take].copy() if isinstance(v,np.ndarray) else copy.deepcopy(v) for k,v in view.items()}
    return binding,rows,read,view,issue


def target_packet(issue):
    i=np.arange(len(issue)); y=np.column_stack(((i%3-1).astype(np.float64),(1+i%2).astype(np.float64)))
    event=(i%2==0)[:,None]
    return {"issue_ns":issue,"regression":y,"regression_mask":np.ones_like(y,np.bool_),
            "regression_available_ns":np.broadcast_to(issue[:,None]+TICK,y.shape).copy(),
            "regression_names":("terminal","mfe"),"event":event,"event_mask":np.ones_like(event),
            "event_available_ns":issue[:,None]+TICK,"event_names":("hit",),"target_contract_sha256":"c"*64}


def pretrained(n=4):
    binding,rows,read,view,issue=fixture(n); kwargs={"fit_population_binding":binding,"device":"cpu"}
    initial=r.initial_autoencoder(r.build_autoencoder(**kwargs),read,rows)
    result=r.fit_autoencoder(read,rows,initial_reference=initial,**kwargs)
    return binding,rows,read,view,issue,initial,result


def probe_fixture(n=4):
    binding,rows,read,view,issue,initial,trained=pretrained(n); targets=target_packet(issue)
    stats=owner.fit_stats(targets,rows,cutoff_ns=int(issue[-1]+2*TICK))
    kwargs={"own_complete_pretraining_reference":trained,"fit_population_binding":binding,"stats":stats,"device":"cpu"}
    probe=r.build_frozen_probe(trained["checkpoint"],**kwargs)
    return binding,rows,read,view,targets,stats,trained,probe


def test_declared_recipe_reports_extra_compute_and_architecture():
    recipe=r.recipe(); c=r.contract()
    assert recipe["self_supervised_passes"]==recipe["frozen_probe_passes"]==recipe["reference_TCN_passes"]==2
    assert "Linear36-to32" in recipe["architecture_difference"]
    assert not recipe["equal_compute_claim"] and not recipe["equal_architecture_claim"]
    assert not recipe["causal_representation_effect_proven"] and not recipe["forecast_authority"]
    assert c["view_contract"]==owner.contract()


def test_unlabeled_api_has_no_future_arguments_and_rejects_labeled_kwargs():
    for function in (r.build_autoencoder,r.initial_autoencoder,r.fit_autoencoder,r.reconstruction_step,r.restore_autoencoder):
        names=set(inspect.signature(function).parameters)
        assert not names & {"targets","event","regression","mask","availability","issue_ns","cutoff_ns"}
    binding,rows,read,_,issue=fixture(); future=target_packet(issue)
    with pytest.raises(TypeError):r.build_autoencoder(fit_population_binding=binding,device="cpu",targets=future)
    with pytest.raises(TypeError):r.fit_autoencoder(read,rows,fit_population_binding=binding,device="cpu",initial_reference={},targets=future)


@pytest.mark.parametrize("extra",["event","event_mask","event_available_ns","regression","issue_ns","Y","mask","availability"])
def test_unlabeled_view_rejects_target_and_future_extra_keys_before_forward(extra,monkeypatch):
    binding,rows,read,view,issue=fixture(); model=r.build_autoencoder(fit_population_binding=binding,device="cpu")
    value=read(rows); value[extra]=target_packet(issue)
    monkeypatch.setattr(model,"forward",lambda *a:pytest.fail("future packet reached encoder"))
    with pytest.raises(ValueError,match="UNLABELED_VIEW_FIELDS_ONLY"):
        r.reconstruction_step(model,r.optimizer(model),value)


def test_zero_decoder_initial_is_actual_full_fit_reconstruction_baseline():
    binding,rows,read,view,_=fixture(); model=r.build_autoencoder(fit_population_binding=binding,device="cpu")
    before=owner.state_proof(model.state_dict()); rng=owner.state_proof(owner._rng())
    initial=r.initial_autoencoder(model,read,rows)
    expected=float(np.square(view["flat_f32"].astype(np.float64)).mean())
    assert abs(initial["metrics"]["coordinate_weighted_MSE"]-expected)<1e-15
    assert initial["metrics"]["whole_FIT_rows"]==4 and initial["metrics"]["genuine_coordinates"]==4*6264
    assert not initial["decoder_zero_is_FIT_mean_optimum_claim"] and initial["optimizer_updates"]==0
    assert owner.state_proof(model.state_dict())==before and owner.state_proof(owner._rng())==rng


def test_complete_bound_fit_population_rejects_subset_and_target_fields():
    binding,rows,read,_,_=fixture(); model=r.build_autoencoder(fit_population_binding=binding,device="cpu")
    with pytest.raises(ValueError,match="COMPLETE_FIXED_FIT_ROWS"):r.initial_autoencoder(model,read,rows[:2])
    bad={**binding,"event_mask":np.ones((4,40),np.bool_)}
    with pytest.raises(ValueError,match="EXACT_OWN_FIT_BINDING"):r.build_autoencoder(fit_population_binding=bad,device="cpu")


def test_fresh_two_pass_autoencoder_has_whole_fit_curves_and_no_future_state():
    binding,rows,_,_,_,initial,trained=pretrained()
    assert trained["complete_two_passes"] and trained["optimizer_updates"]==2
    assert [v["pass"] for v in trained["curves"]]==[0,1,2]
    assert trained["curves"][0]["metrics"]==initial["metrics"]
    assert all(v["metrics"]["whole_FIT_rows"]==binding["rows"] for v in trained["curves"])
    assert "stats" not in trained["checkpoint"] and not trained["future_labels_used"]
    assert trained["checkpoint"]["trajectory"]=="scientific" and not trained["separate_process_cold_proven"]


def test_bad_initial_stops_before_optimizer(monkeypatch):
    binding,rows,read,_,_=fixture(); initial=r.initial_autoencoder(r.build_autoencoder(fit_population_binding=binding,device="cpu"),read,rows)
    initial["factory"]["model_sha256"]="f"*64
    monkeypatch.setattr(r,"optimizer",lambda model:pytest.fail("wrong INITIAL reached optimizer"))
    with pytest.raises(ValueError,match="OWN_COMPLETED_INITIAL_FACTORY"):
        r.fit_autoencoder(read,rows,fit_population_binding=binding,device="cpu",initial_reference=initial)


def test_autoencoder_cold_restores_next_step_optimizer_rng_and_actual_tail():
    # Synthetic same-process math only; caller still owes real new-process proof.
    binding,rows,read,_,_=fixture(97); model=r.build_autoencoder(fit_population_binding=binding,device="cpu"); actual=r.optimizer(model)
    r.reconstruction_step(model,actual,read(rows[:96])); r.reconstruction_step(model,actual,read(rows[-1:]))
    cp2=r.checkpoint_autoencoder(model,actual,cursor=2,curves=[])
    step3=r.reconstruction_step(model,actual,read(rows[:96])); cp3=r.checkpoint_autoencoder(model,actual,cursor=3,curves=[])
    restored,opt=r.restore_autoencoder(cp2,fit_population_binding=binding,device="cpu")
    replay=r.reconstruction_step(restored,opt,read(rows[:96])); saved=r.checkpoint_autoencoder(restored,opt,cursor=3,curves=[])
    assert step3==replay and owner.state_proof(saved)==owner.state_proof(cp3)
    other={**binding,"fold_id":"F2"}
    with pytest.raises(ValueError,match="EXACT_COLD_CONTRACT"):r.restore_autoencoder(cp2,fit_population_binding=other,device="cpu")


def test_unlabeled_checkpoint_rejects_future_payload_in_curve():
    binding,_,_,_,issue=fixture(); model=r.build_autoencoder(fit_population_binding=binding,device="cpu")
    with pytest.raises(ValueError,match="UNLABELED_CURVE_FIELDS_ONLY"):
        r.checkpoint_autoencoder(model,r.optimizer(model),cursor=0,curves=[{"event":target_packet(issue)}])


def test_probe_rejects_technical_or_otherfold_pretraining():
    binding,rows,read,_,issue,_,trained=pretrained(); targets=target_packet(issue)
    stats=owner.fit_stats(targets,rows,cutoff_ns=int(issue[-1]+2*TICK))
    technical=copy.deepcopy(trained["checkpoint"]); technical["trajectory"]="technical"
    ref={**trained,"checkpoint_proof":owner.state_proof(technical)}
    kwargs={"own_complete_pretraining_reference":ref,"fit_population_binding":binding,"stats":stats,"device":"cpu"}
    with pytest.raises(ValueError,match="OWN_COMPLETE_SCIENTIFIC_PRETRAINING_ONLY"):r.build_frozen_probe(technical,**kwargs)
    kwargs.update(own_complete_pretraining_reference=trained,fit_population_binding={**binding,"fold_id":"F2"})
    with pytest.raises(ValueError,match="OWN_COMPLETE_SCIENTIFIC_PRETRAINING_ONLY"):r.build_frozen_probe(trained["checkpoint"],**kwargs)


def test_probe_transfers_only_own_encoder_and_starts_fresh_fit_mean_prior_head():
    binding,rows,read,_,targets,stats,trained,model=probe_fixture()
    assert owner.state_proof(model.encoder.state_dict())==trained["encoder_sha256"]
    assert not any(p.requires_grad for p in model.encoder.parameters()) and not model.encoder.training
    assert not hasattr(model,"decoder") and torch.count_nonzero(model.output.weight).item()==0
    initial=r.initial_frozen_probe(model,read,targets,rows)
    for metric in initial["metrics"]["regression"].values():assert abs(metric["MSE"]-metric["own_FIT_mean_MSE"])<1e-6
    for metric in initial["metrics"]["event"].values():assert abs(metric["Brier_mean"]-metric["TRAIN_prior_Brier_mean"])<1e-6


def test_frozen_probe_two_passes_update_only_new_head_and_use_same_initial():
    binding,rows,read,_,targets,stats,trained,model=probe_fixture()
    initial=r.initial_frozen_probe(model,read,targets,rows); frozen=owner.state_proof(model.encoder.state_dict())
    result=r.fit_frozen_probe(read,targets,rows,pretrained_checkpoint=trained["checkpoint"],
        own_complete_pretraining_reference=trained,fit_population_binding=binding,cutoff_ns=stats["cutoff_ns"],device="cpu",initial_reference=initial)
    assert result["optimizer_updates"]==2 and [x["pass"] for x in result["curves"]]==[0,1,2]
    assert result["curves"][0]["metrics"]==initial["metrics"]
    assert result["encoder_sha256"]==frozen==owner.state_proof(result["model"].encoder.state_dict())
    assert torch.count_nonzero(result["model"].output.weight).item()>0
    assert all(p.grad is None for p in result["model"].encoder.parameters())


def test_probe_cold_replays_next_head_step_with_encoder_bitidentical():
    binding,rows,read,_,targets,stats,trained,model=probe_fixture(); actual=r.optimizer(model)
    r.supervised_step(model,actual,read(rows),targets,rows)
    saved=r.checkpoint_frozen_probe(model,actual,cursor=1,curves=[])
    next_step=r.supervised_step(model,actual,read(rows),targets,rows); expected=r.checkpoint_frozen_probe(model,actual,cursor=2,curves=[])
    restored,opt=r.restore_frozen_probe(saved,fit_population_binding=binding,stats=stats,device="cpu")
    replay=r.supervised_step(restored,opt,read(rows),targets,rows); cold=r.checkpoint_frozen_probe(restored,opt,cursor=2,curves=[])
    assert next_step==replay and owner.state_proof(cold)==owner.state_proof(expected)
    assert owner.state_proof(restored.encoder.state_dict())==trained["encoder_sha256"]


def test_supervised_oneclass_head_is_not_invented_by_representation():
    _,rows,_,_,issue=fixture(); targets=target_packet(issue); targets["event"][:]=True
    with pytest.raises(ValueError,match="BOTH_TRAIN_EVENT_CLASSES"):
        owner.fit_stats(targets,rows,cutoff_ns=int(issue[-1]+2*TICK))
