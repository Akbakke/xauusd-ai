"""Pure differentiable M5 loss diagnosis; no IO, model construction or admission.

The five components are an exact-real re-expression of the existing seven-head
objective. Floating-point scalar/adjoint residuals are reported explicitly.
Six separate native VJPs have no inferred summation-only error bound.
"""
from __future__ import annotations

import math

SCHEMA = "gx1_native_m5_low_adverse_gradient_metrics_v1"
COMPONENT_NAMES = ("terminal", "lower", "common", "contrast", "signed_cross")
PAIRS = ((1, 4), (3, 6))


def _need(ok, reason):
    if not bool(ok):
        raise ValueError("M5_GRADIENT_METRICS_" + reason)


def _prepared(prediction_atr, target_atr, target_known, fit_rms_atr):
    # The canonical owner owns all dtype, shape, mask and MAE-domain checks.
    from gx1.models.native_m5_low_adverse_mean_v1 import masked_mse
    canonical = masked_mse(prediction_atr, target_atr, target_known, fit_rms_atr)
    _need(canonical["loss"] is not None, "ALL_SEVEN_COORDINATES_NEED_SUPPORT")
    residuals = tuple(prediction_atr[:, j][target_known[:, j]].to(target_atr.dtype)
                      - target_atr[:, j][target_known[:, j]] for j in range(7))
    return canonical, residuals


def loss_components(prediction_atr, target_atr, target_known, fit_rms_atr):
    """Return five differentiable F64 scalars and the unchanged canonical loss."""
    import torch
    canonical, residuals = _prepared(
        prediction_atr, target_atr, target_known, fit_rms_atr)
    counts = canonical["known_counts"]
    terms = {"terminal": (residuals[0] / fit_rms_atr[0]).square().sum() / counts[0] / 7,
             "lower": sum((residuals[j] / fit_rms_atr[j]).square().sum()
                          / counts[j] / 7 for j in (2, 5))}
    collected = {name: [] for name in ("common", "contrast", "signed_cross")}
    for up, down in PAIRS:
        _need(counts[up] == counts[down], "PAIR_COUNTS")
        a, b = fit_rms_atr[up].reciprocal().square(), fit_rms_atr[down].reciprocal().square()
        _need(bool(torch.isfinite(torch.stack((a, b))).all())
              and bool((torch.stack((a, b)) > 0).all()), "FINITE_PAIR_RECIPROCAL_SQUARE")
        common = (residuals[up] + residuals[down]) / 2
        contrast = (residuals[up] - residuals[down]) / 2
        collected["common"].append((a + b) * common.square().sum() / counts[up] / 7)
        collected["contrast"].append((a + b) * contrast.square().sum() / counts[up] / 7)
        collected["signed_cross"].append(2 * (a - b) * (common * contrast).sum() / counts[up] / 7)
    terms.update({name: sum(parts) for name, parts in collected.items()})
    terms = {name: terms[name] for name in COMPONENT_NAMES}
    _need(all(value.dtype == torch.float64 and value.ndim == 0
              and bool(torch.isfinite(value)) for value in terms.values()), "FINITE_F64_COMPONENTS")
    total = sum(terms.values())
    actual = canonical["loss"]
    delta = float((total - actual).detach())
    operands = sum(abs(float(value.detach())) for value in terms.values())
    return {"schema_version": SCHEMA, "canonical_loss": actual, "components": terms,
            "known_counts": counts,
            "scalar_closure": {"component_sum": float(total.detach()),
                "canonical_loss": float(actual.detach()), "signed_residual": delta,
                "absolute_residual": abs(delta), "component_absolute_operand_sum": operands,
                "relative_to_operand_sum": abs(delta) / operands if operands else None,
                "exact_real_algebra": "a*eU^2+b*eD^2=(a+b)*m^2+(a+b)*c^2+2*(a-b)*m*c",
                "floating_point_residual_is_measured_not_a_native_VJP_bound": True}}


def prediction_adjoint_oracle(prediction_atr, target_atr, target_known, fit_rms_atr):
    """Analytic detached F64 output adjoints; UNKNOWN never enters arithmetic.

    These formulas are an oracle for the seven output coordinates, not bounds
    for separate native backbone VJP roundoff.
    """
    import torch
    canonical, residuals = _prepared(
        prediction_atr, target_atr, target_known, fit_rms_atr)
    residuals = tuple(value.detach() for value in residuals)
    rms = fit_rms_atr.detach()
    counts = canonical["known_counts"]
    result = {name: torch.zeros_like(prediction_atr, dtype=torch.float64)
              for name in (*COMPONENT_NAMES, "canonical")}
    for j in range(7):
        result["canonical"][target_known[:, j], j] = (
            2 * residuals[j] / rms[j] / rms[j] / counts[j] / 7)
    result["terminal"][:, 0] = result["canonical"][:, 0]
    for j in (2, 5):
        result["lower"][:, j] = result["canonical"][:, j]
    for up, down in PAIRS:
        a, b = rms[up].reciprocal().square(), rms[down].reciprocal().square()
        common = (residuals[up] + residuals[down]) / 2
        contrast = (residuals[up] - residuals[down]) / 2
        m = (a + b) * common / counts[up] / 7
        c = (a + b) * contrast / counts[up] / 7
        x_up = (a - b) * (common + contrast) / counts[up] / 7
        x_down = (a - b) * (contrast - common) / counts[up] / 7
        for name, gu, gd in (("common", m, m), ("contrast", c, -c),
                             ("signed_cross", x_up, x_down)):
            result[name][target_known[:, up], up] = gu
            result[name][target_known[:, down], down] = gd
    _need(all(bool(torch.isfinite(value).all()) and not value.requires_grad
              for value in result.values()), "FINITE_DETACHED_ADJOINT_ORACLE")
    return result


def _named(names, gradients):
    import torch
    names = tuple(item[0] if isinstance(item, tuple) else item for item in names)
    gradients = tuple(gradients)
    _need(len(names) == len(gradients) > 0 and len(set(names)) == len(names)
          and all(type(name) is str and name for name in names), "GRADIENT_NAMES")
    _need(all(value is None or (isinstance(value, torch.Tensor)
              and value.dtype in (torch.float32, torch.float64)
              and bool(torch.isfinite(value).all())) for value in gradients), "FINITE_GRADIENTS")
    return names, gradients


def _root(name):
    return name.removeprefix("backbone.").split(".")[0]


def gradient_summary(names, gradients):
    """Summarize returned gradients, preserving None versus connected exact zero."""
    import torch
    names, gradients = _named(names, gradients)
    roots = {}
    for name, value in zip(names, gradients):
        record = roots.setdefault(_root(name), {"parameters": 0, "disconnected_tensors": 0,
            "connected_tensors": 0, "connected_exact_zero_tensors": 0,
            "nonzero_gradient_cells": 0, "squared_L2": 0.})
        record["parameters"] += 1
        if value is None:
            record["disconnected_tensors"] += 1
            continue
        z = value.detach().to(device="cpu", dtype=torch.float64)
        nonzero = int(torch.count_nonzero(z))
        record["connected_tensors"] += 1
        record["connected_exact_zero_tensors"] += int(nonzero == 0)
        record["nonzero_gradient_cells"] += nonzero
        record["squared_L2"] += float(z.square().sum())
    for record in roots.values():
        _need(math.isfinite(record["squared_L2"]), "FINITE_GRADIENT_NORM")
        record["L2"] = math.sqrt(record["squared_L2"])
    return {"by_root": roots, "disconnected_tensors": sum(r["disconnected_tensors"] for r in roots.values()),
            "connected_exact_zero_tensors": sum(r["connected_exact_zero_tensors"] for r in roots.values()),
            "squared_L2": sum(r["squared_L2"] for r in roots.values()),
            "None_and_connected_zero_distinguished": True}


def gradient_comparison(names, left, right):
    """Signed inner product/cosine; None is zero only for vector accounting."""
    import torch
    names, left = _named(names, left)
    _, right = _named(names, right)
    dot = aa = bb = 0.
    both_connected = left_only = right_only = neither = 0
    for a, b in zip(left, right):
        if a is None and b is None:
            neither += 1
            continue
        if a is not None:
            a = a.detach().to(device="cpu", dtype=torch.float64)
            aa += float(a.square().sum())
        if b is not None:
            b = b.detach().to(device="cpu", dtype=torch.float64)
            bb += float(b.square().sum())
        if a is not None and b is not None:
            _need(a.shape == b.shape, "GRADIENT_COMPARISON_SHAPE")
            dot += float((a * b).sum())
            both_connected += 1
        else:
            left_only += int(a is not None)
            right_only += int(b is not None)
    _need(all(math.isfinite(v) for v in (dot, aa, bb)), "FINITE_INNER_PRODUCT")
    denominator = math.sqrt(aa) * math.sqrt(bb)
    return {"dot": dot, "cosine": dot / denominator if denominator else None,
            "left_squared_L2": aa, "right_squared_L2": bb,
            "both_connected_tensors": both_connected, "left_only_connected_tensors": left_only,
            "right_only_connected_tensors": right_only, "both_disconnected_tensors": neither,
            "None_is_zero_only_for_vector_accounting": True,
            "no_arbitrary_cosine_or_usefulness_threshold": True}


def parameter_gradient_closure(names, actual, component_gradients):
    """Report actual full-native VJP residuals; deliberately no tolerance or PASS."""
    import torch
    names, actual = _named(names, actual)
    _need(type(component_gradients) is dict and tuple(component_gradients) == COMPONENT_NAMES,
          "EXACT_FIVE_COMPONENT_GRADIENTS")
    parts = {name: _named(names, values)[1] for name, values in component_gradients.items()}
    residual_sq = actual_sq = expected_sq = operands_l1 = 0.
    maximum = 0.
    mismatched_support = 0
    for index, value in enumerate(actual):
        values = [parts[name][index] for name in COMPONENT_NAMES]
        connected = [v for v in values if v is not None]
        mismatched_support += int((value is None) != (not connected))
        if value is None and not connected:
            continue
        shape = value.shape if value is not None else connected[0].shape
        _need(all(v.shape == shape for v in connected), "CLOSURE_SHAPE")
        expected = torch.zeros(shape, dtype=torch.float64, device="cpu")
        for part in connected:
            z = part.detach().to(device="cpu", dtype=torch.float64)
            expected += z
            operands_l1 += float(z.abs().sum())
        a = torch.zeros_like(expected) if value is None else value.detach().to(device="cpu", dtype=torch.float64)
        _need(a.shape == shape, "ACTUAL_CLOSURE_SHAPE")
        residual = a - expected
        residual_sq += float(residual.square().sum())
        actual_sq += float(a.square().sum())
        expected_sq += float(expected.square().sum())
        if residual.numel():
            maximum = max(maximum, float(residual.abs().max()))
    _need(all(math.isfinite(v) for v in (residual_sq, actual_sq, expected_sq, operands_l1, maximum)),
          "FINITE_CLOSURE")
    return {"absolute_max_residual": maximum, "residual_L2": math.sqrt(residual_sq),
            "actual_L2": math.sqrt(actual_sq), "summed_component_L2": math.sqrt(expected_sq),
            "relative_L2_to_actual": math.sqrt(residual_sq / actual_sq) if actual_sq else None,
            "component_absolute_operand_L1_sum": operands_l1,
            "different_disconnected_support_tensors": mismatched_support,
            "None_is_zero_only_for_vector_accounting": True,
            "native_VJP_error_bound_qualified": False,
            "interpretation": "measured_separate_VJP_roundoff_and_component_residual_no_PASS_or_tolerance"}


# Explicit7250 diagnostics reuse the generic vector accounting above. They do
# not reuse the old seven-coordinate loss decomposition or change its results.
def gradient_rms(names, gradients, parameters):
    """Report scalar-element denominators; zero/None are not usefulness claims."""
    import torch
    names, gradients = _named(names, gradients)
    parameters = tuple(parameters)
    _need(len(parameters) == len(names), "RMS_PARAMETER_AXES")
    records = {}
    for name, value, parameter in zip(names, gradients, parameters):
        _need(isinstance(parameter, torch.Tensor), "RMS_PARAMETER")
        group_name = name.rsplit(".",1)[0] if name.startswith("readout.") else _root(name)
        group = records.setdefault(group_name, {"parameter_tensors": 0,
            "parameter_elements": 0, "connected_elements": 0, "squared_L2": 0.,
            "disconnected_tensors": 0})
        group["parameter_tensors"] += 1
        group["parameter_elements"] += parameter.numel()
        if value is None:
            group["disconnected_tensors"] += 1
        else:
            _need(value.shape == parameter.shape, "RMS_SHAPE")
            group["connected_elements"] += value.numel()
            group["squared_L2"] += float(value.detach().to(device="cpu", dtype=torch.float64).square().sum())
    for group in records.values():
        group["RMS_over_parameter_elements"] = math.sqrt(group["squared_L2"] / group["parameter_elements"])
        group["RMS_over_connected_elements"] = (math.sqrt(group["squared_L2"] / group["connected_elements"])
            if group["connected_elements"] else None)
    return records


def additive_gradient_closure(names, total, left, right):
    """Measure three separate native VJPs; no inferred roundoff gate."""
    import torch
    names, total = _named(names, total)
    _, left = _named(names, left)
    _, right = _named(names, right)
    square = total_square = maximum = 0.
    support_mismatch = 0
    for actual, a, b in zip(total, left, right):
        support_mismatch += int((actual is None) != (a is None and b is None))
        parts = [v for v in (actual, a, b) if v is not None]
        if not parts:
            continue
        _need(all(v.shape == parts[0].shape for v in parts), "ADDITIVE_CLOSURE_SHAPE")
        zero = torch.zeros_like(parts[0], dtype=torch.float64, device="cpu")
        cast = lambda v: zero if v is None else v.detach().to(device="cpu", dtype=torch.float64)
        z = cast(actual); residual = z - cast(a) - cast(b)
        square += float(residual.square().sum()); total_square += float(z.square().sum())
        if residual.numel(): maximum = max(maximum, float(residual.abs().max()))
    _need(all(math.isfinite(v) for v in (square, total_square, maximum)), "FINITE_ADDITIVE_CLOSURE")
    return {"residual_L2": math.sqrt(square), "absolute_max_residual": maximum,
        "relative_L2_to_total": math.sqrt(square / total_square) if total_square else None,
        "different_disconnected_support_tensors": support_mismatch,
        "native_VJP_error_bound_qualified": False,
        "interpretation": "measured_three_separate_VJP_residual_no_PASS_or_tolerance"}


def parameter_delta(named_parameters, factory_parameters):
    """Aggregate initial-to-current deltas; never publish tensor contents."""
    import torch
    named_parameters = tuple(named_parameters)
    _need(type(factory_parameters) is dict
        and set(factory_parameters) == {name for name, _ in named_parameters}, "DELTA_EXACT_NAMES")
    groups = {}
    for name, current in named_parameters:
        initial = factory_parameters[name]
        _need(current.shape == initial.shape and current.dtype == initial.dtype, "DELTA_AXES")
        a = current.detach().to(device="cpu", dtype=torch.float64)
        b = initial.detach().to(device="cpu", dtype=torch.float64)
        _need(bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()), "DELTA_FINITE")
        root = name.rsplit(".",1)[0] if name.startswith("readout.") else _root(name)
        kind = "bias" if name.endswith(".bias") else "weight_or_embedding"
        key = root + "." + kind
        r = groups.setdefault(key, {"parameter_tensors": 0, "parameter_elements": 0,
            "initial_squared_L2": 0., "current_squared_L2": 0., "delta_squared_L2": 0.,
            "changed_elements": 0})
        delta = a-b
        r["parameter_tensors"] += 1; r["parameter_elements"] += a.numel()
        r["initial_squared_L2"] += float(b.square().sum())
        r["current_squared_L2"] += float(a.square().sum())
        r["delta_squared_L2"] += float(delta.square().sum())
        r["changed_elements"] += int(torch.count_nonzero(delta))
    for r in groups.values():
        r["delta_RMS"] = math.sqrt(r["delta_squared_L2"] / r["parameter_elements"])
        r["relative_L2_to_initial"] = (math.sqrt(r["delta_squared_L2"] / r["initial_squared_L2"])
            if r["initial_squared_L2"] else None)
    return {"by_root_and_bias_role": groups, "zero_initial_norm_relative_is_undefined": True,
        "parameter_elements": sum(v["parameter_elements"] for v in groups.values()),
        "delta_is_not_predictive_utility": True}
