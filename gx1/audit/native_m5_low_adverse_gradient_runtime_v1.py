"""One-forward native M5 gradient accounting; caller owns IO, restore and admission.

No constructor, file IO, optimizer, parameter update or market-data loading runs
here. Input partial derivatives condition on the actual packet and masks; they
are not independent indicator interventions or predictive-utility estimates.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import itertools
import math

from gx1.audit import native_m5_low_adverse_gradient_metrics_v1 as metrics

SCHEMA = "gx1_native_m5_low_adverse_gradient_runtime_v1"


def _need(ok, reason):
    if not bool(ok):
        raise ValueError("M5_GRADIENT_RUNTIME_" + reason)


def _digest(array):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _packet(ctx, take):
    from gx1.audit.native_future_state_oof_prefix_data_v1 import packet
    return packet(ctx, take)


def _layout(ctx):
    from gx1.audit.native_ta_feature_evidence_v1 import compile_technical_evidence_layout
    return compile_technical_evidence_layout(input_normalization=ctx["normalization"])


@contextmanager
def _forward_scope(device):
    import torch
    from gx1.models.entry_v10 import entry_v10_ctx_hybrid_transformer as body
    with torch.autocast(device_type=device.type, enabled=False), body.model_finite_check_scope("grouped"):
        yield


def _cpu_gradient(value):
    return None if value is None else value.detach().to(device="cpu", copy=True)


def _norm(value):
    import torch
    if value is None:
        return {"autograd_connected": False, "nonzero_cells": None, "squared_L2": None, "L2": None}
    z = value.detach().to(device="cpu", dtype=torch.float64)
    _need(bool(torch.isfinite(z).all()), "FINITE_GRADIENT")
    squared = float(z.square().sum())
    return {"autograd_connected": True, "nonzero_cells": int(torch.count_nonzero(z)),
            "squared_L2": squared, "L2": math.sqrt(squared)}


@contextmanager
def _routes(model, layout):
    """Observe each real projection/gate once and its six separate VJP hooks."""
    import torch
    captures, phase, snapshots, cpu_gradients, last, handles = {}, [None], {}, {}, {}, []
    def capture(key, value):
        _need(key not in captures and isinstance(value, torch.Tensor), "ROUTE_FORWARD_ONCE:" + key)
        captures[key] = {"actual_forward_calls": 1, "activation_shape": list(value.shape),
                         "forward_requires_grad": value.requires_grad}
        if value.requires_grad:
            def hook(gradient, key=key):
                _need(phase[0] is not None and key not in snapshots[phase[0]], "ROUTE_VJP_ONCE:" + key)
                cpu = _cpu_gradient(gradient)
                cpu_gradients[phase[0]][key] = cpu
                snapshots[phase[0]][key] = {"hook_observed": True, **_norm(cpu)}
            handles.append(value.register_hook(hook))
    try:
        for family in layout["families"]:
            handles.append(model.backbone.specialist_proj[family].register_forward_hook(
                lambda module, args, output, family=family: capture("local." + family, output)))
            for tf in layout["timeframes"]:
                def gate(module, args, output, family=family, tf=tf):
                    _need(family not in last, "GATE_WITHOUT_PREVIOUS_PROJECTION")
                    last[family] = tf
                    capture("gate." + tf + "." + family, output)
                handles.append(model.backbone.mtf_feature_context_gate[tf.lower() + "__" + family].register_forward_hook(gate))
            def projection(module, args, output, family=family):
                _need(family in last, "PROJECTION_WITHOUT_GATE")
                capture("family_tf." + last.pop(family) + "." + family, output)
            handles.append(model.backbone.mtf_family_proj[family].register_forward_hook(projection))
        yield captures, phase, snapshots, cpu_gradients
        expected = {"local." + f for f in layout["families"]} | {
            kind + "." + tf + "." + f for kind in ("gate", "family_tf")
            for tf in layout["timeframes"] for f in layout["families"]}
        _need(set(captures) == expected and not last, "EXACT_ROUTE_FORWARD_COVERAGE")
    finally:
        for handle in handles:
            handle.remove()


def _input_report(key, gradient, raw, surface, normalization):
    """Per-column partial derivatives, with genuine observed-value support separate."""
    import torch
    names = surface["field_names"]
    _need(gradient is None or gradient.shape == raw.shape, "INPUT_GRADIENT_SHAPE")
    pairs = dict(surface["mask_pairs"])
    masks, constants = set(surface["preserved_mask_indices"]), set(surface["preserved_constant_indices"])
    binary = set(surface["binary_indices"])
    families = {i: family for family, indices in surface["family_indices"].items() for i in indices}
    sources = normalization["scale_source"]
    z = None if gradient is None else gradient.detach().to(device="cpu", dtype=torch.float64)
    x = raw.detach().to(device="cpu")
    fields = []
    for index, name in enumerate(names):
        role = ("observation_mask" if index in masks else "source_constant" if index in constants else
                "nominal_category" if name in surface["categorical_domains"] else
                "binary_market_event" if index in binary else
                "signed_ternary_market_state" if sources[index] == "semantic_signed_ternary_unit_scale" else
                "continuous_value")
        eligible = torch.ones(x[..., index].shape, dtype=torch.bool) if index not in pairs else x[..., pairs[index]] != 0
        column = None if z is None else z[..., index]
        item = {"index": index, "field": name, "family": families[index], "role": role,
                "derivative_interpretation": ("raw_category_cast_has_no_numeric_derivative" if role == "nominal_category" else
                    "conditioning_or_fixed_source_coordinate_not_value_liveness" if role in ("observation_mask", "source_constant") else
                    "continuous_extension_only_not_legal_discrete_change" if role in ("binary_market_event", "signed_ternary_market_state") else
                    "packet_partial_derivative_conditioning_on_other_inputs"),
                "packet_cells": int(eligible.numel()), "observed_value_cells": int(eligible.sum()),
                **_norm(column)}
        if index in pairs:
            item.update(observation_mask_index=pairs[index], observation_mask_field=names[pairs[index]],
                        observed_value_gradient=_norm(None if column is None else column[eligible]),
                        unobserved_placeholder_gradient=_norm(None if column is None else column[~eligible]))
        fields.append(item)
    return {"surface": key, "shape": list(raw.shape), "dtype": str(raw.dtype), "fields": fields,
            "partial_derivatives_are_not_independent_indicator_effects": True}


def _root(name):
    return name.removeprefix("backbone.").split(".")[0]


def audit(model, ctx, target, plan, counts, *, optimizer_geometry=None):
    """Use one exact first-96 FIT packet and six VJPs without populating .grad."""
    import numpy as np
    import torch
    meta = plan["metadata"]
    panel = meta["gradient_panel"]
    _need(panel["population"] == "FIT" and panel["mode"] == "eval"
          and panel["axis_positions"] == {"start": 0, "stop": 96}
          and panel["FIT_rows"] == ctx["rows"] == len(target["issue_ns"]), "EXACT_PANEL")
    _need(np.asarray(target["target_mask"]).sum(axis=0).tolist() == panel["FIT_known_counts"], "FULL_FIT_KNOWN_COUNTS")
    take = np.arange(96, dtype=np.int64)
    _need(_digest(target["issue_ns"][take]) == meta["panel_issue_ns_sha256"]
          and _digest(target["source_rows"][take]) == meta["panel_source_rows_sha256"]
          and np.asarray(target["target_mask"])[take].sum(axis=0).tolist() == meta["panel_known_counts"], "PANEL_AXES_AND_MASK_COUNTS")
    named = tuple(model.trainable_named_parameters())
    _need(named and all(p.requires_grad and p.grad is None for _, p in named), "PARAMETER_GRAD_NONE_BEFORE")
    names, parameters = tuple(n for n, _ in named), tuple(p for _, p in named)
    device = parameters[0].device
    layout = _layout(ctx)
    packet = _packet(ctx, take)
    counts["provider_packet_gathers"] += 1
    _need(set(packet["features"]) == set(layout["surfaces"]), "EXACT_NINE_SURFACES")
    features = {}
    for key, value in packet["features"].items():
        surface = layout["surfaces"][key]
        _need(value.dtype == (torch.float32 if surface["dtype"] == "float32" else torch.int64)
              and value.shape == ((96, surface["rows"], len(surface["field_names"])) if surface["rows"] is not None
                                  else (96, len(surface["field_names"]))), "PACKET_DTYPE_SHAPE:" + key)
        features[key] = value.to(device).detach().requires_grad_(value.is_floating_point())
    _need(torch.equal(features["seq_x"][:, -1], features["snap_x"])
          and all(torch.equal(features["snap_x"][:, a["signal_index"]], features["ctx_cont"][:, a["ctx_cont_index"]])
                  for a in layout["aliases"]), "EXACT_PACKET_SNAPSHOT_ALIASES")
    float_keys = tuple(k for k, value in features.items() if value.is_floating_point())
    _need(len(features) == 9 and len(float_keys) == 8
          and all(features[k].is_leaf and features[k].grad is None for k in float_keys)
          and not features["ctx_cat"].requires_grad, "EIGHT_FLOAT_LEAVES_INTEGER_CATEGORY_UNCHANGED")
    packet_value_hashes = {key: _digest(value.detach().cpu().numpy()) for key, value in packet["features"].items()}
    truth = torch.as_tensor(target["target_atr"][take], device=device)
    known = torch.as_tensor(target["target_mask"][take], device=device)
    order = ("canonical", *metrics.COMPONENT_NAMES)
    parameter_gradients, input_gradients, route_reports, adjoints = {}, {}, {}, {}
    clipping = None
    modes = {name: module.training for name, module in model.named_modules()}
    try:
        model.eval()
        with _routes(model, layout) as (route_captures, phase, route_snapshots, route_cpu_gradients):
            with _forward_scope(device):
                output = model(**features)
            counts["NN_forwards"] += 1
            counts["forward_rows"] += 96
            prediction = output["m5_low_adverse_mean_atr"]
            _need(prediction.shape == (96, 7) and output["m5_low_adverse_prediction_valid"].shape == prediction.shape
                  and bool(output["m5_low_adverse_prediction_valid"].all()), "SEVEN_VALID_OUTPUTS")
            losses = metrics.loss_components(prediction, truth, known, model.m5_low_adverse_fit_rms_atr)
            oracle = metrics.prediction_adjoint_oracle(prediction, truth, known, model.m5_low_adverse_fit_rms_atr)
            scalars = {"canonical": losses["canonical_loss"], **losses["components"]}
            requested = (*parameters, *(features[k] for k in float_keys), prediction)
            for index, name in enumerate(order):
                phase[0] = name
                route_snapshots[name] = {}
                route_cpu_gradients[name] = {}
                returned = torch.autograd.grad(scalars[name], requested, retain_graph=index < len(order)-1,
                                               create_graph=False, allow_unused=True)
                if optimizer_geometry is not None and name == "canonical":
                    from torch.nn.utils.clip_grad import _get_total_norm
                    _need(all(g is not None for g in returned[:len(parameters)]), "ALL_CANONICAL_GRADIENTS_FOR_CLIPPING")
                    total_norm = _get_total_norm(returned[:len(parameters)], norm_type=2.0,
                        error_if_nonfinite=True, foreach=None)
                    max_norm = plan["recipe"]["gradient_clip_norm"]
                    coefficient = (float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0)
                    clipping = {"actual_total_norm": float(total_norm), "clip_coefficient": float(coefficient),
                        "max_norm": float(max_norm), "source_epsilon": 1e-6, "source_dtype": str(total_norm.dtype)}
                pgrads = tuple(_cpu_gradient(g) for g in returned[:len(parameters)])
                igrads = tuple(_cpu_gradient(g) for g in returned[len(parameters):-1])
                actual = _cpu_gradient(returned[-1])
                _need(actual is not None and bool(torch.isfinite(actual).all()), "CONNECTED_FINITE_OUTPUT_ADJOINT")
                expected = oracle[name].detach().to(device="cpu", dtype=torch.float64)
                actual64 = actual.to(torch.float64)
                adjoints[name] = {"actual_minus_analytic_F64_max_abs": float((actual64-expected).abs().max()),
                    "actual_minus_analytic_F32_cast_max_abs": float((actual64-expected.to(torch.float32).to(torch.float64)).abs().max()),
                    "unknown_actual_gradient_exact_zero": bool(torch.equal(actual[~known.cpu()], torch.zeros_like(actual[~known.cpu()]))),
                    "unknown_analytic_gradient_exact_zero": bool(torch.equal(expected[~known.cpu()], torch.zeros_like(expected[~known.cpu()]))),
                    "native_VJP_error_bound_qualified": False}
                parameter_gradients[name], input_gradients[name] = pgrads, igrads
                route_reports[name] = {key: {**record, **route_snapshots[name].get(key,
                    {"hook_observed": False, "autograd_connected": False if not record["forward_requires_grad"] else None,
                     "nonzero_cells": None, "squared_L2": None, "L2": None})} for key, record in route_captures.items()}
                del returned, actual, actual64
            phase[0] = None
    finally:
        for name, module in model.named_modules():
            module.training = modes[name]
    _need(all(p.grad is None for _, p in named) and all(features[k].grad is None for k in float_keys), "ALL_GRAD_ATTRIBUTES_NONE_AFTER")
    _need(packet_value_hashes == {key: _digest(value.detach().cpu().numpy()) for key, value in packet["features"].items()}
          and all(torch.equal(value.detach().cpu(), packet["features"][key]) for key, value in features.items()), "PACKET_VALUE_BYTES_UNCHANGED")
    normalizations = ctx["normalization"]["surfaces"]
    surface_norm = lambda k: normalizations["signal" if k in ("seq_x", "snap_x") else "ctx_cont" if k == "ctx_cont" else "mtf_" + k[4:]]
    inputs = {name: {key: _input_report(key, gradient, packet["features"][key], layout["surfaces"][key], surface_norm(key))
                    for key, gradient in zip(float_keys, input_gradients[name])} for name in order}
    comparisons = {}
    roots = tuple(dict.fromkeys(_root(n) for n in names))
    for left, right in itertools.combinations(order, 2):
        a, b = parameter_gradients[left], parameter_gradients[right]
        by_root = {}
        for root in roots:
            indices = [i for i, n in enumerate(names) if _root(n) == root]
            by_root[root] = metrics.gradient_comparison(tuple(names[i] for i in indices),
                tuple(a[i] for i in indices), tuple(b[i] for i in indices))
        comparisons[left + "__" + right] = {**metrics.gradient_comparison(names, a, b), "by_root": by_root}
    route_comparisons, route_closures = {}, {}
    for key in route_captures:
        vectors = {name: (route_cpu_gradients[name].get(key),) for name in order}
        route_comparisons[key] = {left + "__" + right:
            metrics.gradient_comparison((key,), vectors[left], vectors[right])
            for left, right in itertools.combinations(order, 2)}
        route_closures[key] = {**metrics.parameter_gradient_closure((key,), vectors["canonical"],
            {name: vectors[name] for name in metrics.COMPONENT_NAMES}),
            "hook_missing_is_not_a_measured_zero": True}
    route_cpu_bytes = sum(value.numel()*value.element_size()
        for phase_values in route_cpu_gradients.values() for value in phase_values.values())
    report = {"schema_version": SCHEMA, "scope": "one_exact_FINAL_first96_FIT_eval_forward_six_zero_update_VJPs",
        "panel": panel, "panel_issue_ns_sha256": meta["panel_issue_ns_sha256"],
        "panel_source_rows_sha256": meta["panel_source_rows_sha256"], "panel_known_counts": list(losses["known_counts"]),
        "layout_sha256": layout["contract_sha256"], "scalar_closure": losses["scalar_closure"],
        "components": {name: float(losses["components"][name].detach()) for name in metrics.COMPONENT_NAMES},
        "autograd_order": list(order), "parameter_gradients": {name: metrics.gradient_summary(names, parameter_gradients[name]) for name in order},
        "parameter_comparisons": comparisons,
        "parameter_gradient_closure": metrics.parameter_gradient_closure(names, parameter_gradients["canonical"],
            {name: parameter_gradients[name] for name in metrics.COMPONENT_NAMES}),
        "input_gradient_closure": metrics.parameter_gradient_closure(float_keys, input_gradients["canonical"],
            {name: input_gradients[name] for name in metrics.COMPONENT_NAMES}),
        "prediction_adjoint_oracle": adjoints, "routes": route_reports,
        "route_comparisons": route_comparisons, "route_gradient_closure": route_closures,
        "route_gradient_storage": {"device": "cpu", "retained_gradient_bytes": route_cpu_bytes,
            "passes": len(order), "total_host_peak_measured_by_this_runtime": False,
            "host_limit_is_external_20G_capped_guard_not_a_memory_guarantee": True},
        "input_fields": inputs,
        "integer_categories": {"ctx_cat": {"shape": list(features["ctx_cat"].shape), "dtype": "torch.int64",
            "field_names": layout["surfaces"]["ctx_cat"]["field_names"],
            "domains": layout["surfaces"]["ctx_cat"]["categorical_domains"], "numeric_derivative_defined": False}},
        "alias_binding": {"snap_x_equals_last_seq_x": True, "signal_ctx_alias_pairs": layout["aliases"],
            "no_alias_cotangents_summed": True,
            "meaning": "independent packet partial derivatives are not independent market variables; repeated issue/history ownership is not resolved"},
        "context_offsets": {key: {"sequence_axis": 1 if layout["surfaces"][key]["rows"] is not None else None,
            "oldest_to_newest": True, "relative_row_offsets": [-layout["surfaces"][key]["rows"]+1, 0] if layout["surfaces"][key]["rows"] is not None else None}
            for key in features},
        "grad_attributes_none_before_after": True, "packet_value_bytes_preserved": True,
        "model_fits": 0, "optimizer_updates": 0,
        "limits": ["None, missing hooks and connected zero remain distinct; zero is not uselessness.",
            "Discrete-coordinate derivatives are continuous-extension bookkeeping, not legal category/event changes.",
            "Observed-value support is separate from unobserved zero placeholders and conditioning masks.",
            "Input requires_grad leaves do not change packet values; no new forward parity experiment was performed.",
            "This panel measures contact/cancellation, not predictive feature or TF utility, generalization or economics.",
            "Separate native VJP residuals are measured; no tolerance, PASS or summation-only error bound is inferred."]}

    if optimizer_geometry is not None:
        _need(callable(optimizer_geometry) and clipping is not None, "OPTIMIZER_GEOMETRY_CALLBACK")
        report["optimizer_geometry"] = optimizer_geometry(
            named_parameters_cpu=tuple((name, p.detach().to(device="cpu", copy=True)) for name, p in named),
            canonical_gradients_cpu=parameter_gradients["canonical"],
            component_gradients_cpu={name: parameter_gradients[name] for name in metrics.COMPONENT_NAMES},
            clipping=clipping)
    return report
