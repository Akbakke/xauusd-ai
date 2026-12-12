"""Synthetic scalar/adjoint/gradient-accounting tests; no native model or payload."""
import math
from fractions import Fraction
import subprocess
import sys

import pytest
import torch

from gx1.audit import native_m5_low_adverse_gradient_metrics_v1 as owner


def supplied(mask_mode="all"):
    prediction = torch.tensor([
        [.25, .75, .0625, .3125, .5, .125, .625],
        [-.5, .25, .25, .75, .75, .0625, .3125],
        [.5, 1., .125, .5, .25, .25, .75]], dtype=torch.float32, requires_grad=True)
    target = torch.tensor([
        [.5, .5, .125, .5, .25, .0625, .375],
        [-.25, .5, .125, .5, .5, .125, .5],
        [0., .75, .25, .625, .5, .125, .5]], dtype=torch.float64)
    known = torch.ones_like(target, dtype=torch.bool)
    if mask_mode == "mixed":
        known[0, 0] = False
        known[1, 1:] = False
    elif mask_mode == "separate":
        known[0, 1:] = False
        known[2, 0] = False
    target[~known] = float("nan")
    rms = torch.tensor([1., .5, .25, 1., .75, .5, 1.25], dtype=torch.float64)
    return prediction, target, known, rms


def fractional_components(prediction, target, known, rms):
    # Exact rational arithmetic over supplied finite binary floats.
    p, y, mask, scales = prediction.detach().tolist(), target.tolist(), known.tolist(), rms.tolist()
    residual = [[Fraction(float(p[i][j])) - Fraction(float(y[i][j]))
                 for i in range(len(p)) if mask[i][j]] for j in range(7)]
    a = [1 / Fraction(float(v)) ** 2 for v in scales]
    out = {name: Fraction(0) for name in owner.COMPONENT_NAMES}
    out["terminal"] = a[0] * sum(v*v for v in residual[0]) / len(residual[0]) / 7
    out["lower"] = sum(a[j] * sum(v*v for v in residual[j]) / len(residual[j]) / 7 for j in (2, 5))
    for up, down in owner.PAIRS:
        for eu, ed in zip(residual[up], residual[down]):
            m, c = (eu + ed) / 2, (eu - ed) / 2
            out["common"] += (a[up] + a[down]) * m*m / len(residual[up]) / 7
            out["contrast"] += (a[up] + a[down]) * c*c / len(residual[up]) / 7
            out["signed_cross"] += 2 * (a[up] - a[down]) * m*c / len(residual[up]) / 7
    canonical = sum(a[j] * sum(v*v for v in residual[j]) / len(residual[j]) / 7 for j in range(7))
    return out, canonical


def assert_fixture_roundoff(actual, reference):
    # This bounded, three-row fixture has <=64 scalar adjoint operations per
    # coordinate, plus the final F32 cast. This is not a native VJP bound.
    a = actual.detach().to(torch.float64)
    r = reference.detach().to(torch.float64)
    eps64 = torch.finfo(torch.float64).eps
    gamma = 64 * eps64 / (1 - 64 * eps64)
    cast_error = torch.finfo(torch.float32).eps * r.abs()
    allowance = gamma * r.abs() + cast_error + 64 * torch.finfo(torch.float32).tiny
    assert bool(((a-r).abs() <= allowance).all())


def test_import_is_lazy_and_has_no_torch_model_side_effect():
    result = subprocess.run([sys.executable, "-c",
        "import sys; from gx1.audit import native_m5_low_adverse_gradient_metrics_v1; "
        "assert 'torch' not in sys.modules"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("mask_mode", ["all", "mixed", "separate"])
def test_exact_real_fractional_identity_and_measured_scalar_closure(mask_mode):
    values = supplied(mask_mode)
    result = owner.loss_components(*values)
    exact, canonical = fractional_components(*values)
    assert sum(exact.values()) == canonical
    assert tuple(result["components"]) == owner.COMPONENT_NAMES
    assert all(v.dtype == torch.float64 and v.requires_grad for v in result["components"].values())
    actual = result["canonical_loss"]
    summed = sum(result["components"].values())
    assert result["scalar_closure"]["signed_residual"] == float((summed-actual).detach())
    # The exact-real identity holds independently of floating-point residual.
    magnitude = sum(abs(float(v)) for v in exact.values())
    operations = 128 + len(values[0]) * 32
    eps = torch.finfo(torch.float64).eps
    gamma = operations*eps/(1-operations*eps)
    assert abs(float(actual.detach())-float(canonical)) <= gamma*magnitude
    for name, value in result["components"].items():
        assert abs(float(value.detach())-float(exact[name])) <= gamma*magnitude


@pytest.mark.parametrize("mask_mode", ["all", "mixed", "separate"])
def test_all_six_output_adjoints_match_analytic_oracle_and_unknown_is_zero(mask_mode):
    values = supplied(mask_mode)
    prediction, target, known, rms = values
    result = owner.loss_components(*values)
    oracle = owner.prediction_adjoint_oracle(*values)
    scalars = {**result["components"], "canonical": result["canonical_loss"]}
    for name, scalar in scalars.items():
        gradient, = torch.autograd.grad(scalar, prediction, retain_graph=True)
        assert not oracle[name].requires_grad
        assert torch.equal(gradient[~known], torch.zeros_like(gradient[~known]))
        assert torch.equal(oracle[name][~known], torch.zeros_like(oracle[name][~known]))
        assert_fixture_roundoff(gradient, oracle[name])
    assert prediction.grad is None


def test_signed_cross_may_be_negative_and_is_not_a_standalone_positive_loss():
    prediction, target, known, rms = supplied()
    prediction = prediction.detach().clone().requires_grad_()
    with torch.no_grad():
        prediction[:, 1] = target[:, 1].float()
        prediction[:, 4] = target[:, 4].float() + 1
        prediction[:, 3] = target[:, 3].float()
        prediction[:, 6] = target[:, 6].float() + 1
    result = owner.loss_components(prediction, target, known, rms)
    assert float(result["components"]["signed_cross"].detach()) < 0


def test_full_seven_head_latent_chain_rule_and_connected_zero():
    from gx1.models.native_m5_low_adverse_mean_v1 import decode_latents
    latent = torch.tensor([[.25, .5, 0., .5, .75, .5, .25],
                           [-.25, .75, .25, .5, .5, .25, .5]], requires_grad=True)
    prediction = decode_latents(latent)
    target = torch.tensor([[.5, .75, .0625, .5, .5, .125, .5],
                           [0., .5, .125, .5, .75, .0625, .5]], dtype=torch.float64)
    known = torch.ones_like(target, dtype=torch.bool)
    rms = torch.tensor([1., .5, .25, 1., .75, .5, 1.25], dtype=torch.float64)
    result = owner.loss_components(prediction, target, known, rms)
    mean_grad, latent_grad = torch.autograd.grad(result["canonical_loss"], (prediction, latent))
    expected = mean_grad.clone()
    expected[:, 2] = 2*latent[:, 2]*(mean_grad[:, 2]+mean_grad[:, 3])
    expected[:, 3] = 2*latent[:, 3]*mean_grad[:, 3]
    expected[:, 5] = 2*latent[:, 5]*(mean_grad[:, 5]+mean_grad[:, 6])
    expected[:, 6] = 2*latent[:, 6]*mean_grad[:, 6]
    assert_fixture_roundoff(latent_grad, expected)
    assert latent_grad[0, 2] == 0  # connected derivative at exact latent zero
    assert latent.grad is None


def test_zero_supported_coordinate_and_unequal_path_masks_fail():
    prediction, target, known, rms = supplied()
    known[:, 0] = False
    target[:, 0] = float("nan")
    with pytest.raises(ValueError, match="SUPPORT"):
        owner.loss_components(prediction, target, known, rms)
    prediction, target, known, rms = supplied()
    known[0, 1] = False
    target[0, 1] = float("nan")
    with pytest.raises(ValueError, match="PATH_MASK"):
        owner.loss_components(prediction, target, known, rms)


@pytest.mark.parametrize("field", ["prediction_dtype", "target_dtype", "mask_dtype", "zero_rms", "nan_rms"])
def test_original_contract_invalid_inputs_fail(field):
    prediction, target, known, rms = supplied()
    if field == "prediction_dtype": prediction = prediction.double()
    if field == "target_dtype": target = target.float()
    if field == "mask_dtype": known = known.to(torch.int64)
    if field == "zero_rms": rms[1] = 0
    if field == "nan_rms": rms[1] = float("nan")
    with pytest.raises(ValueError):
        owner.loss_components(prediction, target, known, rms)


def test_gradient_summary_distinguishes_real_disconnected_and_connected_zero():
    a = torch.tensor([2.], requires_grad=True)
    b = torch.tensor([3.], requires_grad=True)
    c = torch.tensor([4.], requires_grad=True)
    gradients = torch.autograd.grad(a.square().sum()+0*b.sum(), (a,b,c), allow_unused=True)
    result = owner.gradient_summary(("backbone.encoder.a","readout.b","unused.c"), gradients)
    assert result["disconnected_tensors"] == 1
    assert result["connected_exact_zero_tensors"] == 1
    assert result["by_root"]["encoder"]["squared_L2"] == 16
    assert all(x.grad is None for x in (a,b,c))


def test_inner_products_preserve_signed_opposition_and_undefined_zero_cosine():
    names = ("a", "b", "c")
    left = (torch.tensor([1.,-2.]), torch.tensor([0.]), None)
    right = (torch.tensor([-2.,4.]), None, torch.tensor([3.]))
    report = owner.gradient_comparison(names,left,right)
    assert report["dot"] == -10
    assert report["left_only_connected_tensors"] == 1
    assert report["right_only_connected_tensors"] == 1
    assert report["cosine"] == -10/(math.sqrt(5)*math.sqrt(29))
    empty = owner.gradient_comparison(("x",),(None,),(torch.tensor([0.]),))
    assert empty["cosine"] is None


def test_parameter_closure_reports_residual_without_tolerance_or_false_bound():
    names = ("a","b","c")
    parts = {name:(torch.tensor([float(i+1)]),None,torch.tensor([0.]))
             for i,name in enumerate(owner.COMPONENT_NAMES)}
    actual = (torch.tensor([15.]),None,torch.tensor([0.]))
    report = owner.parameter_gradient_closure(names,actual,parts)
    assert report["absolute_max_residual"] == report["residual_L2"] == 0
    assert report["native_VJP_error_bound_qualified"] is False
    assert "PASS" not in report and "tolerance" not in report
    changed = owner.parameter_gradient_closure(names,(torch.tensor([14.]),None,None),parts)
    assert changed["absolute_max_residual"] == 1
    assert changed["different_disconnected_support_tensors"] == 1


def test_gradient_accounting_rejects_bad_names_nonfinite_or_shape_mismatch():
    with pytest.raises(ValueError, match="NAMES"):
        owner.gradient_summary(("a","a"),(None,None))
    with pytest.raises(ValueError, match="FINITE"):
        owner.gradient_summary(("a",),(torch.tensor([float("nan")]),))
    with pytest.raises(ValueError, match="SHAPE"):
        owner.gradient_comparison(("a",),(torch.zeros(2),),(torch.zeros(3),))


def test_price_gradient_RMS_uses_scalar_elements_and_keeps_None():
    p=(torch.zeros(2,3),torch.zeros(4))
    names=('backbone.encoder.weight','readout.bias')
    result=owner.gradient_rms(names,(torch.ones(2,3),None),p)
    assert result['encoder']['parameter_elements']==6
    assert result['encoder']['RMS_over_parameter_elements']==1
    assert result['readout']['parameter_elements']==4
    assert result['readout']['connected_elements']==0
    assert result['readout']['RMS_over_connected_elements'] is None


def test_price_three_VJP_closure_and_zero_initial_delta_have_no_guessed_tolerance():
    names=('backbone.encoder.weight','readout.bias')
    left=(torch.tensor([1.,2.]),None);right=(torch.tensor([-1.,1.]),torch.tensor([2.]))
    total=(torch.tensor([0.,3.]),torch.tensor([2.]))
    result=owner.additive_gradient_closure(names,total,left,right)
    assert result['residual_L2']==0 and result['native_VJP_error_bound_qualified'] is False
    current=(('backbone.encoder.weight',torch.tensor([0.,2.])),('readout.bias',torch.tensor([1.])))
    delta=owner.parameter_delta(current,{'backbone.encoder.weight':torch.zeros(2),'readout.bias':torch.ones(1)})
    record=delta['by_root_and_bias_role']['encoder.weight_or_embedding']
    assert record['changed_elements']==1 and record['relative_L2_to_initial'] is None
    assert delta['parameter_elements']==3
