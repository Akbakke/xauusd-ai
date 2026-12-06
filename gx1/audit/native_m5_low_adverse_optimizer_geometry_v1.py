"""Read-only CPU/F64 AdamW proposal geometry, not an optimizer or native step.

The original checkpoint and installed-source identity are authenticated upstream.
All current terms share the canonical clip coefficient and total-based second
moment denominator. No parameter, gradient, optimizer state or RNG is mutated.
"""
from __future__ import annotations

import math

from gx1.audit.native_m5_low_adverse_gradient_metrics_v1 import COMPONENT_NAMES

SCHEMA = "gx1_native_m5_low_adverse_optimizer_geometry_v1"
SOURCE_CLIP_EPSILON = 1e-6
SOURCE_PINS = {
    "torch_version": "2.6.0+cu124",
    "adamw_py_sha256": "e680a255db9c53c4248a55f414b7af9aab90bb672312ac960bb459903a161c1d",
    "clip_grad_py_sha256": "3a801d779d96cb5055c9ae81b8aee3ec5e550bd768ab906f7076c3a5b8249cb2",
}
TERM_NAMES = ("incoming_momentum", *COMPONENT_NAMES, "vjp_closure_residual", "ideal_decay")
REPORTED_DIRECTIONS = (*TERM_NAMES, "direct_proposal", "additive_sum", "decay_factor_rounding_correction")


def _need(ok, reason):
    if not bool(ok):
        raise ValueError("M5_OPTIMIZER_GEOMETRY_" + reason)


def _number(value, reason):
    _need(type(value) in (int, float) and math.isfinite(value), reason)
    return float(value)


def _tensor(value, shape, dtype, reason):
    import torch
    _need(isinstance(value, torch.Tensor) and value.device.type == "cpu"
          and value.dtype == dtype and value.shape == shape
          and bool(torch.isfinite(value).all()), reason)
    return value.detach()


def _root(name):
    return name.removeprefix("backbone.").split(".")[0]


def _accumulator():
    return {"parameters": 0, "coordinates": 0, "terms": {name: {
        "squared_L2": 0., "dot_contrast": 0., "dot_canonical": 0.}
        for name in REPORTED_DIRECTIONS}, "closure_squared_L2": 0.,
        "closure_max_abs": 0., "raw_VJP_residual_squared_L2": 0.}


def _accumulate(record, directions, contrast, canonical, raw_residual):
    import torch
    record["parameters"] += 1
    record["coordinates"] += canonical.numel()
    for name, value in directions.items():
        _need(bool(torch.isfinite(value).all()), "FINITE_PROPOSAL:" + name)
        item = record["terms"][name]
        item["squared_L2"] += float(value.square().sum())
        item["dot_contrast"] += float((contrast * value).sum())
        item["dot_canonical"] += float((canonical * value).sum())
    residual = directions["additive_sum"] - directions["direct_proposal"]
    record["closure_squared_L2"] += float(residual.square().sum())
    if residual.numel():
        record["closure_max_abs"] = max(record["closure_max_abs"], float(residual.abs().max()))
    record["raw_VJP_residual_squared_L2"] += float(raw_residual.square().sum())


def _finish(record):
    for item in record["terms"].values():
        _need(all(math.isfinite(value) for value in item.values()), "FINITE_REPORTED_DIRECTION")
        item["L2"] = math.sqrt(item["squared_L2"])
    record["closure_L2"] = math.sqrt(record["closure_squared_L2"])
    record["raw_VJP_residual_L2"] = math.sqrt(record["raw_VJP_residual_squared_L2"])
    _need(all(math.isfinite(record[name]) for name in (
        "closure_L2", "closure_max_abs", "raw_VJP_residual_L2")), "FINITE_CLOSURE")
    return record


def optimizer_geometry(named_parameters_cpu, canonical_gradients_cpu,
                       component_gradients_cpu, *, optimizer_state,
                       optimizer_parameter_names, recipe, clipping):
    """Stream supplied CPU tensors to aggregate source-defined F64 geometry.

    None canonical gradients follow AdamW's skip rule, including no decay.
    Empty/missing state follows AdamW's explicitly reported lazy-zero state
    initialization; partial malformed state is never filled.
    """
    import torch
    named = tuple(named_parameters_cpu)
    _need(named and all(isinstance(item, tuple) and len(item) == 2
          and type(item[0]) is str and item[0] for item in named), "NAMED_PARAMETERS")
    names, parameters = tuple(item[0] for item in named), tuple(item[1] for item in named)
    _need(len(set(names)) == len(names)
          and type(optimizer_parameter_names) in (list, tuple)
          and tuple(optimizer_parameter_names) == names, "EXACT_PARAMETER_NAMES")
    _need(type(component_gradients_cpu) is dict
          and set(component_gradients_cpu) == set(COMPONENT_NAMES), "EXACT_FIVE_COMPONENTS")
    gradients = tuple(canonical_gradients_cpu)
    components = {name: tuple(component_gradients_cpu[name]) for name in COMPONENT_NAMES}
    _need(len(gradients) == len(names) and all(len(values) == len(names) for values in components.values()),
          "GRADIENT_MEMBERSHIP")
    _need(type(optimizer_state) is dict and set(optimizer_state) == {"state", "param_groups"}
          and type(optimizer_state["state"]) is dict
          and type(optimizer_state["param_groups"]) is list
          and len(optimizer_state["param_groups"]) == 1, "SINGLE_ORIGINAL_PARAMETER_GROUP")
    group = optimizer_state["param_groups"][0]
    _need(type(group) is dict and type(group.get("params")) in (list, tuple), "PARAMETER_GROUP")
    ids = tuple(group["params"])
    _need(len(ids) == len(names) and all(type(value) is int for value in ids)
          and len(set(ids)) == len(ids) and set(optimizer_state["state"]) <= set(ids), "STATE_ID_MAPPING")
    if "param_names" in group:
        _need(tuple(group["param_names"]) == names, "GROUP_PARAMETER_NAMES")
    _need(type(recipe) is dict and type(recipe.get("optimizer")) is dict, "RECIPE")
    opt = recipe["optimizer"]
    keys = {"lr", "betas", "eps", "weight_decay", "amsgrad", "maximize", "capturable",
            "differentiable", "foreach", "fused"}
    _need(set(opt) == keys and all(opt[k] is False for k in (
        "amsgrad", "maximize", "capturable", "differentiable"))
        and (opt["foreach"] is None or type(opt["foreach"]) is bool)
        and opt["fused"] in (None, False), "SUPPORTED_ORIGINAL_ADAMW_PROFILE")
    for key in keys:
        left, right = group.get(key), opt[key]
        if key == "betas":
            _need(type(left) in (list, tuple) and type(right) in (list, tuple)
                  and len(left) == len(right) == 2 and tuple(left) == tuple(right), "GROUP_BETAS")
        else:
            _need(type(left) is type(right) and left == right, "GROUP_RECIPE:" + key)
    lr, decay, eps = (_number(opt[k], "FINITE_" + k) for k in ("lr", "weight_decay", "eps"))
    b1, b2 = (_number(v, "FINITE_BETA") for v in opt["betas"])
    _need(lr >= 0 and decay >= 0 and eps > 0 and 0 <= b1 < 1 and 0 <= b2 < 1, "ADAMW_DOMAINS")
    _need(type(clipping) is dict and clipping.get("source_dtype") in ("torch.float32", "torch.float64"), "CLIP_METADATA")
    norm = _number(clipping.get("actual_total_norm"), "MEASURED_TOTAL_NORM")
    coefficient = _number(clipping.get("clip_coefficient"), "MEASURED_CLIP_COEFFICIENT")
    maximum = _number(clipping.get("max_norm"), "CLIP_MAX")
    clip_eps = _number(clipping.get("source_epsilon"), "CLIP_EPSILON")
    _need(norm >= 0 and 0 <= coefficient <= 1 and maximum > 0
          and maximum == _number(recipe.get("gradient_clip_norm"), "RECIPE_CLIP_MAX")
          and clip_eps == SOURCE_CLIP_EPSILON, "ORIGINAL_CLIP_DOMAINS")
    clip_dtype = torch.float32 if clipping["source_dtype"] == "torch.float32" else torch.float64
    _need(float(torch.tensor(norm, dtype=clip_dtype, device="cpu")) == norm
          and float(torch.tensor(coefficient, dtype=clip_dtype, device="cpu")) == coefficient, "EXACT_MEASURED_CLIP_DTYPE")
    # Deliberately do not require equality to an F64 recomputation of the F32
    # coefficient captured by the canonical installed CUDA clipping owner.
    f64_coefficient = min(1., maximum / (norm + clip_eps))
    totals = {name: _accumulator() for name in ("global", "body", "readout")}
    roots = {}
    skipped = initialized = 0
    steps = []
    next_steps = []
    counter_dtypes = set()
    decay_factors = {}
    parameter_count = {name: 0 for name in COMPONENT_NAMES}
    raw_gradient_sq = 0.
    for index, (name, parameter) in enumerate(named):
        _need(isinstance(parameter, torch.Tensor) and parameter.device.type == "cpu"
              and parameter.dtype in (torch.float32, torch.float64)
              and bool(torch.isfinite(parameter).all()), "CPU_PARAMETER:" + name)
        shape, dtype = parameter.shape, parameter.dtype
        theta = parameter.detach().to(torch.float64)
        value = gradients[index]
        per_component = {}
        for component in COMPONENT_NAMES:
            grad = components[component][index]
            if grad is not None:
                grad = _tensor(grad, shape, dtype, "COMPONENT_GRADIENT:" + component)
                parameter_count[component] += 1
            per_component[component] = None if grad is None else grad.to(torch.float64)
        if value is None:
            skipped += 1
            continue
        g = _tensor(value, shape, dtype, "CANONICAL_GRADIENT").to(torch.float64)
        raw_gradient_sq += float(g.square().sum())
        state = optimizer_state["state"].get(ids[index], {})
        _need(type(state) is dict, "STATE_ENTRY")
        if not state:
            # Exactly AdamW._init_group's zero initialization, not imputation.
            m, v = torch.zeros_like(theta), torch.zeros_like(theta)
            step, next_step = 0., 1.
            counter_dtypes.add("source_defined_lazy_zero_then_one")
            initialized += 1
        else:
            _need({"step", "exp_avg", "exp_avg_sq"} <= set(state), "COMPLETE_EXISTING_STATE")
            m = _tensor(state["exp_avg"], shape, dtype, "FIRST_MOMENT").to(torch.float64)
            v = _tensor(state["exp_avg_sq"], shape, dtype, "SECOND_MOMENT").to(torch.float64)
            s = state["step"]
            _need(isinstance(s, torch.Tensor) and s.device.type == "cpu"
                  and s.dtype in (torch.float32, torch.float64) and s.numel() == 1
                  and bool(torch.isfinite(s).all()), "STEP_SCALAR")
            step = float(s.detach().item())
            _need(step >= 0 and step.is_integer(), "NONNEGATIVE_INTEGRAL_STEP")
            next_step = float((s.detach() + 1).item())
            counter_dtypes.add(str(s.dtype))
        _need(bool((v >= 0).all()) and next_step > 0 and math.isfinite(next_step), "MOMENT_AND_COUNTER_DOMAINS")
        steps.append(step)
        next_steps.append(next_step)
        bc1, bc2 = 1 - b1 ** next_step, 1 - b2 ** next_step
        _need(bc1 > 0 and bc2 > 0, "BIAS_CORRECTIONS")
        clipped = coefficient * g
        second = b2 * v + (1-b2) * clipped.square()
        denominator = torch.sqrt(second / bc2) + eps
        _need(bool(torch.isfinite(denominator).all()) and bool((denominator > 0).all()), "FINITE_POSITIVE_SHARED_DENOMINATOR")
        scale = (lr / bc1) / denominator
        zero = torch.zeros_like(g)
        parts = {component: (zero if per_component[component] is None else per_component[component])
                 for component in COMPONENT_NAMES}
        summed_gradient = sum(parts.values())
        raw_residual = g - summed_gradient
        directions = {"incoming_momentum": -scale * b1 * m,
            **{component: -scale * (1-b1) * coefficient * parts[component]
               for component in COMPONENT_NAMES},
            "vjp_closure_residual": -scale * (1-b1) * coefficient * raw_residual,
            "ideal_decay": -lr * decay * theta}
        directions["direct_proposal"] = -lr * decay * theta - scale * (b1*m + (1-b1)*clipped)
        directions["additive_sum"] = sum(directions[term] for term in TERM_NAMES)
        factor = 1 - lr * decay
        rounded_factor = float(torch.tensor(factor, dtype=dtype, device="cpu"))
        directions["decay_factor_rounding_correction"] = ((rounded_factor-1)+lr*decay) * theta
        factor_key = str(dtype)
        record = decay_factors.setdefault(factor_key, {
            "ideal_factor_F64": factor, "factor_rounded_to_parameter_dtype": rounded_factor,
            "parameters": 0, "scalar_factor_has_no_shrink": rounded_factor == 1.})
        record["parameters"] += 1
        contrast = parts["contrast"]
        root = _root(name)
        for record in (totals["global"], totals["readout" if root == "readout" else "body"],
                       roots.setdefault(root, _accumulator())):
            _accumulate(record, directions, contrast, g, raw_residual)
    _need(math.isfinite(raw_gradient_sq), "FINITE_RAW_GRADIENT_NORM")
    return {"schema_version": SCHEMA, "scope": "read_only_CPU_F64_source_defined_AdamW_proposal_geometry",
        "source_pins": SOURCE_PINS.copy(), "source_identity_authenticated_upstream_not_here": True,
        "parameter_names": list(names), "parameters": len(named),
        "skipped_canonical_None_parameters": skipped,
        "source_defined_lazy_initialization_parameters": initialized,
        "component_connected_parameter_counts": parameter_count,
        "incoming_step_range": [min(steps), max(steps)] if steps else None,
        "next_source_dtype_step_range": [min(next_steps), max(next_steps)] if next_steps else None,
        "counter_dtypes": sorted(counter_dtypes),
        "clipping": {**clipping, "CPU_F64_raw_gradient_norm": math.sqrt(raw_gradient_sq),
            "source_dtype_coefficient_minus_F64_formula": coefficient-f64_coefficient,
            "common_coefficient_used_for_all_components": True,
            "CPU_norm_never_substituted_for_measured_coefficient": True},
        "optimizer": {k: opt[k] for k in ("lr", "betas", "eps", "weight_decay")},
        "decay_factors": decay_factors,
        **{name: _finish(record) for name, record in totals.items()},
        "by_root": {name: _finish(record) for name, record in roots.items()},
        "original_tensors_modified": False, "optimizer_constructed": False, "parameter_updates": 0,
        "shared_total_second_moment_denominator": True,
        "transformed_native_VJP_residual_reported_separately": True,
        "limitations": [
            "These terms condition on one common actual clip coefficient and total-based denominator; they are not separate AdamW steps or causal component-removal effects.",
            "The incoming first moment mixes original training history; it is not attributed to historical loss components.",
            "F64 moment/denominator/proposal arithmetic is not bitwise native foreach/fused/single-tensor F32 step parity.",
            "The separate decay correction reports scalar-factor rounding only, not complete finite parameter multiplication/addcdiv rounding.",
            "A negative contrast dot proposal is a local first-order eval-panel statement, not finite-step improvement, train/dropout behavior, historical optimizer causation, generalization or edge.",
            "Geometry and VJP closure residuals are measurements; no invented tolerance or hard native numerical PASS is applied."]}
