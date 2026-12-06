"""CPU-only arithmetic fixtures; no model, checkpoint, CUDA or real arrays."""
import copy
from fractions import Fraction
import json
import math
import subprocess
import sys

import pytest
import torch

from gx1.audit import native_m5_low_adverse_optimizer_geometry_v1 as owner


def fixture():
    named = (
        ("backbone.encoder.weight", torch.tensor([.25, -.5], dtype=torch.float32)),
        ("readout.bias", torch.tensor([.75, -.25], dtype=torch.float32)))
    canonical = (torch.tensor([2., -1.]), torch.tensor([.5, -.25]))
    parts = {name: tuple(torch.zeros_like(p) for _, p in named) for name in owner.COMPONENT_NAMES}
    parts["terminal"] = (torch.tensor([.5, -.25]), torch.tensor([.125, -.0625]))
    parts["lower"] = (torch.tensor([1., -.5]), torch.tensor([.25, -.125]))
    parts["contrast"] = (torch.tensor([.5, -.25]), torch.tensor([.125, -.0625]))
    opt = {"lr": .0001, "betas": [.9,.999], "eps": 1e-8, "weight_decay": .0001,
           "amsgrad": False, "maximize": False, "capturable": False,
           "differentiable": False, "foreach": None, "fused": None}
    recipe = {"optimizer": opt, "gradient_clip_norm": 1.}
    group = {**copy.deepcopy(opt), "betas": tuple(opt["betas"]), "params": [71, -4]}
    state = {"state": {
        71: {"step": torch.tensor(7.), "exp_avg": torch.tensor([-.2,.1]),
             "exp_avg_sq": torch.tensor([.25,.5])},
        -4: {"step": torch.tensor([3.], dtype=torch.float64),
             "exp_avg": torch.tensor([.01,-.02]), "exp_avg_sq": torch.tensor([.0625,.125])}},
        "param_groups": [group]}
    total = torch.linalg.vector_norm(torch.cat(canonical))
    coefficient = (1. / (total+owner.SOURCE_CLIP_EPSILON)).clamp(max=1.)
    clipping = {"actual_total_norm": float(total), "clip_coefficient": float(coefficient),
        "max_norm": 1., "source_epsilon": owner.SOURCE_CLIP_EPSILON, "source_dtype": "torch.float32"}
    return named,canonical,parts,state,recipe,clipping


def invoke(values):
    named,canonical,parts,state,recipe,clipping = values
    return owner.optimizer_geometry(named,canonical,parts,optimizer_state=state,
        optimizer_parameter_names=[n for n,_ in named],recipe=recipe,clipping=clipping)


def direct_reference(values):
    # Independent scalar loops over original values; no helper decomposition.
    named,canonical,parts,state,recipe,clipping = values
    opt = recipe["optimizer"];b1,b2=opt["betas"]
    rows=[]
    for (name,parameter),g,pid in zip(named,canonical,state["param_groups"][0]["params"]):
        incoming=state["state"][pid]
        t=float((incoming["step"]+1).item())
        for theta,raw,m,v,cg in zip(parameter.tolist(),g.tolist(),
                incoming["exp_avg"].tolist(),incoming["exp_avg_sq"].tolist(),
                parts["contrast"][0 if name.startswith("backbone.") else 1].tolist()):
            clipped=clipping["clip_coefficient"]*raw
            moment=b1*m+(1-b1)*clipped
            variance=b2*v+(1-b2)*clipped*clipped
            denominator=math.sqrt(variance/(1-b2**t))+opt["eps"]
            delta=-opt["lr"]*opt["weight_decay"]*theta-opt["lr"]*moment/((1-b1**t)*denominator)
            rows.append((name,delta,cg,raw))
    return rows


def fixture_bound(magnitude,operations=128):
    # Only the bounded scalar fixtures in this file; no native-step error claim.
    eps=torch.finfo(torch.float64).eps
    return operations*eps/(1-operations*eps)*magnitude


def test_import_is_lazy_and_does_not_import_torch():
    run=subprocess.run([sys.executable,"-c",
        "import sys; from gx1.audit import native_m5_low_adverse_optimizer_geometry_v1; "
        "assert 'torch' not in sys.modules"],capture_output=True,text=True)
    assert run.returncode==0,run.stderr


def test_streaming_total_matches_independent_scalar_AdamW_reference_and_mapping():
    values=fixture()
    report=invoke(values)
    rows=direct_reference(values)
    dot=sum(delta*contrast for _,delta,contrast,_ in rows)
    magnitude=sum(abs(delta*contrast) for _,delta,contrast,_ in rows)
    actual=report["global"]["terms"]["direct_proposal"]["dot_contrast"]
    assert abs(actual-dot)<=fixture_bound(magnitude)
    assert report["incoming_step_range"]==[3.,7.]
    assert report["next_source_dtype_step_range"]==[4.,8.]
    assert set(report["by_root"])=={"encoder","readout"}
    assert report["global"]["parameters"]==2
    assert report["body"]["parameters"]==report["readout"]["parameters"]==1
    assert report["shared_total_second_moment_denominator"]
    assert report["transformed_native_VJP_residual_reported_separately"]
    json.dumps(report,allow_nan=False)


def test_exact_fractional_equation_with_nonzero_momentum_and_actual_per_parameter_t():
    values=list(fixture())
    named,canonical,parts,state,recipe,clipping=values
    recipe["optimizer"].update(lr=.125,betas=[.5,0.],eps=.125,weight_decay=.25)
    state["param_groups"][0].update(copy.deepcopy(recipe["optimizer"]))
    state["param_groups"][0]["betas"]=tuple(recipe["optimizer"]["betas"])
    canonical=(torch.tensor([.25,-.125]),torch.tensor([.125,-.0625]))
    parts={name:tuple(torch.zeros_like(p) for _,p in named) for name in owner.COMPONENT_NAMES}
    parts["contrast"]=canonical
    clipping.update(actual_total_norm=float(torch.linalg.vector_norm(torch.cat(canonical))),clip_coefficient=1.)
    values=(named,canonical,parts,state,recipe,clipping)
    report=invoke(values)
    exact=Fraction(0)
    for (_,parameter),g,pid in zip(named,canonical,state["param_groups"][0]["params"]):
        entry=state["state"][pid];t=int(entry["step"].item())+1
        for theta,gradient,m in zip(parameter.tolist(),g.tolist(),entry["exp_avg"].tolist()):
            theta,gradient,m=map(Fraction,(theta,gradient,m))
            delta=-Fraction(1,8)*Fraction(1,4)*theta-Fraction(1,8)*(
                Fraction(1,2)*m+Fraction(1,2)*gradient)/(
                (1-Fraction(1,2)**t)*(abs(gradient)+Fraction(1,8)))
            exact+=gradient*delta
    value=report["global"]["terms"]["direct_proposal"]["dot_contrast"]
    assert abs(value-float(exact))<=fixture_bound(abs(float(exact)))
    assert report["global"]["terms"]["incoming_momentum"]["squared_L2"]>0


def test_shared_clip_and_total_denominator_are_not_separate_AdamW_steps():
    values=list(fixture())
    named,canonical,parts,state,recipe,clipping=values
    canonical=(torch.tensor([2.,2.]),torch.tensor([2.,2.]))
    parts={name:tuple(torch.zeros_like(p) for _,p in named) for name in owner.COMPONENT_NAMES}
    parts["contrast"]=tuple(torch.full_like(p,3.) for _,p in named)
    parts["lower"]=tuple(torch.full_like(p,-1.) for _,p in named)
    for entry in state["state"].values():
        entry["step"].zero_();entry["exp_avg"].zero_();entry["exp_avg_sq"].zero_()
    recipe["optimizer"].update(betas=[0.,0.],eps=.125,weight_decay=0.)
    state["param_groups"][0].update(copy.deepcopy(recipe["optimizer"]))
    clipping["actual_total_norm"]=4.
    clipping["clip_coefficient"]=float((torch.tensor(1.)/(torch.tensor(4.)+1e-6)).clamp(max=1.))
    values=(named,canonical,parts,state,recipe,clipping)
    report=invoke(values)
    c=clipping["clip_coefficient"];lr=recipe["optimizer"]["lr"]
    direct=-lr*(2*c)/(abs(2*c)+.125)
    separate=-lr*(3*c)/(abs(3*c)+.125)+lr*c/(c+.125)
    assert direct!=separate
    measured=report["global"]["terms"]["direct_proposal"]["dot_contrast"]
    assert abs(measured-4*3*direct)<=fixture_bound(abs(measured))
    assert abs(measured-4*3*separate)>fixture_bound(abs(measured))


def test_real_F32_clip_coefficient_need_not_equal_F64_formula():
    values=fixture()
    report=invoke(values)
    assert report["clipping"]["source_dtype_coefficient_minus_F64_formula"]!=0
    assert report["clipping"]["CPU_norm_never_substituted_for_measured_coefficient"]


def test_VJP_residual_is_transformed_and_not_silently_absorbed():
    values=list(fixture())
    values[2]["contrast"]=(values[2]["contrast"][0]+.125,values[2]["contrast"][1])
    report=invoke(values)
    assert report["global"]["raw_VJP_residual_L2"]>0
    assert report["global"]["terms"]["vjp_closure_residual"]["squared_L2"]>0
    total=report["global"]["terms"]["direct_proposal"]
    summed=report["global"]["terms"]["additive_sum"]
    assert abs(total["dot_contrast"]-summed["dot_contrast"])<=fixture_bound(
        sum(abs(z["dot_contrast"]) for name,z in report["global"]["terms"].items() if name in owner.TERM_NAMES))


def test_source_defined_ideal_decay_is_distinct_from_F32_scalar_rounding():
    report=invoke(fixture())
    record=report["decay_factors"]["torch.float32"]
    assert record["ideal_factor_F64"]==.99999999
    assert record["factor_rounded_to_parameter_dtype"]==1.
    assert record["scalar_factor_has_no_shrink"]
    assert report["global"]["terms"]["ideal_decay"]["squared_L2"]>0
    ideal=report["global"]["terms"]["ideal_decay"]["dot_contrast"]
    correction=report["global"]["terms"]["decay_factor_rounding_correction"]["dot_contrast"]
    assert ideal+correction==0


def test_None_skips_momentum_and_decay_but_connected_zero_does_not():
    values=list(fixture())
    canonical=(None,torch.zeros(2))
    parts={name:(None,torch.zeros(2)) for name in owner.COMPONENT_NAMES}
    values[1],values[2]=canonical,parts
    values[5].update(actual_total_norm=0.,clip_coefficient=1.)
    report=invoke(values)
    assert report["skipped_canonical_None_parameters"]==1
    assert report["body"]["parameters"]==0
    assert report["readout"]["terms"]["incoming_momentum"]["squared_L2"]>0
    assert report["readout"]["terms"]["ideal_decay"]["squared_L2"]>0


def test_lazy_zero_state_is_explicit_and_partial_state_never_filled():
    values=list(fixture())
    values[3]["state"]={}
    report=invoke(values)
    assert report["source_defined_lazy_initialization_parameters"]==2
    assert report["incoming_step_range"]==[0.,0.]
    assert report["next_source_dtype_step_range"]==[1.,1.]
    values[3]["state"]={71:{"step":torch.tensor(0.)}}
    with pytest.raises(ValueError,match="COMPLETE_EXISTING_STATE"):
        invoke(values)


def test_noncontiguous_parameter_IDs_negative_moments_and_zero_step_are_valid():
    values=fixture()
    values[3]["state"][71]["step"].zero_()
    report=invoke(values)
    assert report["incoming_step_range"]==[0.,3.]
    assert report["parameters"]==2


def test_source_counter_increment_uses_actual_scalar_dtype():
    values=fixture()
    values[3]["state"][71]["step"].fill_(2**24)
    report=invoke(values)
    assert report["next_source_dtype_step_range"][1]==float(2**24)


@pytest.mark.parametrize("change",["names","duplicate_ID","unbound_state_ID","negative_v",
    "nan_m","partial_state","wrong_m_dtype","wrong_gradient_dtype","wrong_gradient_shape",
    "negative_step","fractional_step","wrong_group_recipe","wrong_clip_epsilon",
    "wrong_clip_max","unrepresented_clip","missing_component"])
def test_mapping_dtype_domain_and_source_identity_fail_closed(change):
    values=list(fixture())
    named,canonical,parts,state,recipe,clipping=values
    if change=="names":named=(("unexpected",named[0][1]),named[1])
    elif change=="duplicate_ID":state["param_groups"][0]["params"]=[71,71]
    elif change=="unbound_state_ID":state["state"][99]=copy.deepcopy(state["state"][71])
    elif change=="negative_v":state["state"][71]["exp_avg_sq"][0]=-1
    elif change=="nan_m":state["state"][71]["exp_avg"][0]=float("nan")
    elif change=="partial_state":del state["state"][71]["exp_avg"]
    elif change=="wrong_m_dtype":state["state"][71]["exp_avg"]=state["state"][71]["exp_avg"].double()
    elif change=="wrong_gradient_dtype":canonical=(canonical[0].double(),canonical[1])
    elif change=="wrong_gradient_shape":canonical=(canonical[0][:1],canonical[1])
    elif change=="negative_step":state["state"][71]["step"].fill_(-1)
    elif change=="fractional_step":state["state"][71]["step"].fill_(.5)
    elif change=="wrong_group_recipe":state["param_groups"][0]["lr"]=.2
    elif change=="wrong_clip_epsilon":clipping["source_epsilon"]=1e-8
    elif change=="wrong_clip_max":clipping["max_norm"]=2.
    elif change=="unrepresented_clip":clipping["clip_coefficient"]=.123456789
    elif change=="missing_component":del parts["common"]
    with pytest.raises(ValueError):
        owner.optimizer_geometry(named,canonical,parts,optimizer_state=state,
            optimizer_parameter_names=[n for n,_ in values[0]],recipe=recipe,clipping=clipping)


def test_all_supplied_parameters_moments_counters_gradients_and_RNG_are_unchanged():
    values=fixture()
    before=copy.deepcopy(values)
    rng=torch.get_rng_state().clone()
    report=invoke(values)
    def equal(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,dict):return set(a)==set(b) and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        return a==b
    assert equal(values,before)
    assert torch.equal(torch.get_rng_state(),rng)
    assert report["parameter_updates"]==0 and not report["optimizer_constructed"]
    assert not any("PASS" in key for key in report)


def test_CPU_geometry_is_independent_of_ambient_default_device():
    values=fixture()
    with torch.device("meta"):
        report=invoke(values)
    assert report["parameters"]==2
    assert report["global"]["terms"]["direct_proposal"]["squared_L2"]>0
