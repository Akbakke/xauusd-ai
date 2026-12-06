"""Synthetic loss-only tests: no native factory, payload, CUDA or fitting."""
import copy
from fractions import Fraction
import hashlib
import json
import subprocess
import sys

import pytest
import torch

from gx1.audit import native_m5_low_adverse_no_direct_lower_loss_v1 as owner
from gx1.models import native_m5_low_adverse_mean_v1 as original


def supplied(mode="all"):
    prediction = torch.tensor([
        [.25,.75,.0625,.3125,.5,.125,.625],
        [-.5,.25,.25,.75,.75,.0625,.3125],
        [.5,1.,.125,.5,.25,.25,.75]],dtype=torch.float32,requires_grad=True)
    target = torch.tensor([
        [.5,.5,.125,.5,.25,.0625,.375],
        [-.25,.5,.125,.5,.5,.125,.5],
        [0.,.75,.25,.625,.5,.125,.5]],dtype=torch.float64)
    known = torch.ones_like(target,dtype=torch.bool)
    if mode=="mixed":
        known[0,0]=False;known[1,1:]=False
    elif mode=="separate":
        known[0,1:]=False;known[2,0]=False
    target[~known]=float("nan")
    rms=torch.tensor([1.,.5,.25,1.,.75,.5,1.25],dtype=torch.float64)
    return prediction,target,known,rms


def fraction_reference(values):
    p,y,known,rms=values
    p=p.detach()
    return sum(sum(((Fraction(float(p[i,j]))-Fraction(float(y[i,j])))
                    /Fraction(float(rms[j])))**2 for i in range(len(p)) if known[i,j])
               /int(known[:,j].sum()) for j in owner.ACTIVE_COLUMNS)/7


def fixture_bound(magnitude,operations=192):
    # Applies only to these small scalar fixtures, never native VJP parity.
    eps=torch.finfo(torch.float64).eps
    return operations*eps/(1-operations*eps)*magnitude


def test_import_is_lazy_and_does_not_import_torch():
    result=subprocess.run([sys.executable,"-c",
        "import sys; from gx1.audit import native_m5_low_adverse_no_direct_lower_loss_v1; "
        "assert 'torch' not in sys.modules"],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_explicit_objective_identity_and_mean_semantics():
    value=owner.objective_contract()
    raw={k:v for k,v in value.items() if k!="contract_sha256"}
    assert value["contract_sha256"]==hashlib.sha256(json.dumps(
        raw,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    assert value["directly_supervised_columns"]==[0,1,3,4,6]
    assert value["removed_direct_supervision_columns"]==[2,5]
    assert value["loss_divisor"]==7
    assert "not_fitted_lower_conditional_mean" in value["lower_output_role"]
    assert value["lower_target_information_in_initialization"]=="retained_matched_original_factory"
    assert value["training_admitted"] is False


@pytest.mark.parametrize("mode",["all","mixed","separate"])
def test_fractional_reference_original_seven_diagnostics_and_original_divisor(mode):
    values=supplied(mode)
    result=owner.masked_mse_without_direct_lower(*values)
    baseline=original.masked_mse(*values)
    exact=fraction_reference(values)
    actual=float(result["loss"].detach())
    assert abs(actual-float(exact))<=fixture_bound(abs(float(exact)))
    five_average=float(exact*Fraction(7,5))
    assert actual!=five_average
    assert result["known_counts"]==baseline["known_counts"]
    assert torch.equal(result["loss_sums"],baseline["loss_sums"])
    assert torch.equal(result["raw_squared_sums"],baseline["raw_squared_sums"])
    assert torch.equal(result["canonical_comparison_loss"],baseline["loss"].detach())
    assert not result["canonical_comparison_loss"].requires_grad
    assert "not_training_loss" in result["canonical_comparison_loss_role"]


@pytest.mark.parametrize("mode",["all","mixed","separate"])
def test_removed_known_output_adjoints_exact_zero_active_and_UNKNOWN_adjoints_preserved(mode):
    values=supplied(mode)
    p,y,known,rms=values
    result=owner.masked_mse_without_direct_lower(*values)
    baseline=original.masked_mse(*values)
    actual,=torch.autograd.grad(result["loss"],p)
    old,=torch.autograd.grad(baseline["loss"],p)
    assert bool(torch.count_nonzero(old[:,owner.REMOVED_COLUMNS]))  # non-vacuous deletion
    assert torch.equal(actual[:,owner.REMOVED_COLUMNS],torch.zeros_like(actual[:,owner.REMOVED_COLUMNS]))
    assert torch.equal(actual[:,owner.ACTIVE_COLUMNS],old[:,owner.ACTIVE_COLUMNS])
    assert torch.equal(actual[~known],torch.zeros_like(actual[~known]))
    assert p.grad is None


def test_changing_only_valid_lower_labels_does_not_change_loss_or_gradient():
    values=supplied()
    p,y,known,rms=values
    changed=y.clone()
    changed[:,2]=0
    changed[:,5]=0
    first=owner.masked_mse_without_direct_lower(*values)
    second=owner.masked_mse_without_direct_lower(p,changed,known,rms)
    assert torch.equal(first["loss"],second["loss"])
    g1,=torch.autograd.grad(first["loss"],p)
    g2,=torch.autograd.grad(second["loss"],p)
    assert torch.equal(g1,g2)
    assert first["canonical_comparison_loss"]!=second["canonical_comparison_loss"]


def test_actual_Linear7_decode_preserves_nonzero_upper_gradient_to_lower_latents_and_parameters():
    head=torch.nn.Linear(3,7)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.copy_(torch.tensor([.25,.75,.5,1.,.5,.25,.75]))
    hidden=torch.tensor([[1.,.5,-.25],[.5,-.25,1.]])
    latent=head(hidden)
    prediction=original.decode_latents(latent)
    target=torch.tensor([[.5,.5,.125,.75,.25,.125,1.],
                         [0.,.5,.0625,.75,.25,.25,1.]],dtype=torch.float64)
    known=torch.ones_like(target,dtype=torch.bool)
    rms=torch.tensor([1.,.5,.25,1.,.75,.5,1.25],dtype=torch.float64)
    result=owner.masked_mse_without_direct_lower(prediction,target,known,rms)
    mean_grad,latent_grad,weight_grad,bias_grad=torch.autograd.grad(
        result["loss"],(prediction,latent,head.weight,head.bias))
    assert torch.equal(mean_grad[:,(2,5)],torch.zeros_like(mean_grad[:,(2,5)]))
    expected_up=2*latent[:,2]*mean_grad[:,3]
    expected_down=2*latent[:,5]*mean_grad[:,6]
    assert torch.equal(latent_grad[:,2],expected_up)
    assert torch.equal(latent_grad[:,5],expected_down)
    assert torch.count_nonzero(latent_grad[:,(2,5)])==4
    assert bool(torch.count_nonzero(weight_grad[(2,5),:]))
    assert bool(torch.count_nonzero(bias_grad[(2,5),]))
    assert all(p.grad is None for p in head.parameters())


def test_lower_upper_partition_is_not_identified_by_remaining_loss():
    a=torch.tensor([[.25,.75,.375,.5,.5,.25,.75]],requires_grad=True)
    b=a.detach().clone().requires_grad_()
    with torch.no_grad():b[0,2]=.5;b[0,3]=.375
    pa,pb=original.decode_latents(a),original.decode_latents(b)
    assert pa[0,2]!=pb[0,2] and pa[0,3]==pb[0,3]
    target=torch.tensor([[.5,.5,.0625,.5,.25,.125,1.]],dtype=torch.float64)
    known=torch.ones_like(target,dtype=torch.bool)
    rms=torch.tensor([1.,.5,.25,1.,.75,.5,1.25],dtype=torch.float64)
    ra=owner.masked_mse_without_direct_lower(pa,target,known,rms)
    rb=owner.masked_mse_without_direct_lower(pb,target,known,rms)
    assert torch.equal(ra["loss"],rb["loss"])
    assert ra["canonical_comparison_loss"]!=rb["canonical_comparison_loss"]


def test_unknown_garbage_is_excluded_before_arithmetic():
    p,y,known,rms=supplied("mixed")
    y[~known]=float("inf")
    with torch.no_grad():p[~known]=float("nan")
    result=owner.masked_mse_without_direct_lower(p,y,known,rms)
    assert torch.isfinite(result["loss"])
    grad,=torch.autograd.grad(result["loss"],p)
    assert torch.isfinite(grad).all()
    assert torch.equal(grad[~known],torch.zeros_like(grad[~known]))


@pytest.mark.parametrize("unsupported",["terminal","path","all"])
def test_original_zero_support_remains_None(unsupported):
    p,y,known,rms=supplied()
    if unsupported in ("terminal","all"):known[:,0]=False
    if unsupported in ("path","all"):known[:,1:]=False
    y[~known]=float("nan")
    actual=owner.masked_mse_without_direct_lower(p,y,known,rms)
    baseline=original.masked_mse(p,y,known,rms)
    assert actual["loss"] is baseline["loss"] is actual["canonical_comparison_loss"] is None
    assert actual["known_counts"]==baseline["known_counts"]


@pytest.mark.parametrize("bad",["lower_domain","known_lower_nan","unequal_path_masks",
    "prediction_dtype","target_dtype","mask_dtype","inactive_RMS_zero"])
def test_original_validation_remains_for_all_seven_fields(bad):
    p,y,known,rms=supplied()
    if bad=="lower_domain":y[0,2]=y[0,3]+1
    elif bad=="known_lower_nan":y[0,2]=float("nan")
    elif bad=="unequal_path_masks":known[0,2]=False;y[0,2]=float("nan")
    elif bad=="prediction_dtype":p=p.double()
    elif bad=="target_dtype":y=y.float()
    elif bad=="mask_dtype":known=known.long()
    elif bad=="inactive_RMS_zero":rms[2]=0
    with pytest.raises(ValueError):original.masked_mse(p,y,known,rms)
    with pytest.raises(ValueError):owner.masked_mse_without_direct_lower(p,y,known,rms)


def test_helper_has_no_data_model_CUDA_or_mutation_side_effects(monkeypatch):
    values=supplied()
    snapshots=tuple(value.detach().clone() for value in values)
    rng=torch.get_rng_state().clone()
    def forbidden(*args,**kwargs):raise AssertionError("no model/payload/CUDA")
    monkeypatch.setattr(torch,"load",forbidden)
    monkeypatch.setattr(torch.nn.Module,"__init__",forbidden)
    monkeypatch.setattr(torch.cuda,"_lazy_init",forbidden)
    result=owner.masked_mse_without_direct_lower(*values)
    assert torch.isfinite(result["loss"])
    for actual,before in zip(values,snapshots):assert torch.equal(actual.detach(),before)
    assert torch.equal(torch.get_rng_state(),rng)
    assert values[0].grad is None
