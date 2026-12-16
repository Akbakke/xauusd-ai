"""Isolated certified side BCE on native whole-provider readouts."""

from contextlib import ExitStack, contextmanager
from math import isfinite, pi, sqrt

import numpy as np

from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.audit.native_m5_price_fact_centered_up_gradient_probe_work_v1 import _same_bits
from gx1.contracts.entry_exit_feature_base_v1 import ENTRY_MTF_CONTEXT_TIMEFRAMES as TIMEFRAMES


H1 = TIMEFRAMES.index("H1")
EXTRA_SIDE_TIMEFRAMES = tuple(tf for tf in TIMEFRAMES if tf != "H1")
BATCH = 96
H1_PREFIX = "readout.state.side_heads.H1."
METHOD = "whole_provider_H1_certified_S_only_v1"


def _need(ok, reason):
    if not bool(ok):
        raise ValueError("WHOLE_H1_MECHANICS_" + reason)


@contextmanager
def observe_h1_side(model):
    """Observe one unmodified forward before the side logits are stacked."""
    trace = {}

    def observe_side(_module, args, output):
        _need(len(args) == 1 and "logit" not in trace, "ONE_LIVE_H1_SIDE_CALL")
        trace.update(hidden=args[0], logit=output)

    def observe_projection(_module, args, output):
        if output.ndim == 3:
            _need(len(args) == 1 and "projection_output" not in trace, "ONE_LIVE_TIMEFRAME_PROJECTION")
            trace.update(projection_input=args[0], projection_output=output)

    with ExitStack() as hooks:
        side = model.readout.state.side_heads["H1"]
        hooks.callback(side.register_forward_hook(observe_side).remove)
        hooks.callback(model.backbone.entry_q_joint_in.register_forward_hook(observe_projection).remove)
        yield trace
    _need(set(trace) == {"hidden", "logit", "projection_input", "projection_output"}, "EXACT_LIVE_NATIVE_TRACE")


@contextmanager
def observe_other_tf_side_heads(model):
    """Capture the live logits from the four side heads outside the H1 route."""
    logits = {}

    def observe_side(timeframe, args, output):
        _need(len(args) == 1 and timeframe not in logits, "ONE_LIVE_EXTRA_SIDE_CALL:" + timeframe)
        logits[timeframe] = output

    with ExitStack() as hooks:
        for tf in EXTRA_SIDE_TIMEFRAMES:
            head = model.readout.state.side_heads[tf]
            handle = head.register_forward_hook(
                lambda _module, args, output, timeframe=tf: observe_side(timeframe, args, output)
            )
            hooks.callback(handle.remove)
        yield logits
    _need(set(logits) == set(EXTRA_SIDE_TIMEFRAMES), "EXACT_LIVE_EXTRA_SIDE_TRACE")


def certified_h1_side(truth, *, fold_upper_ns, observation_contracts):
    """Use the original TRAIN certified-side mask for the first wholly future H1 bar."""
    from gx1.contracts.market_state_ta_integrated_objective_v1 import _joint_state_path_masks

    masks = _joint_state_path_masks(truth, rows=len(truth["issue_ns"]), fold_upper_ns=fold_upper_ns,
                                  observation_contracts=observation_contracts, observation_role="TRAIN")
    return np.ascontiguousarray(masks["S"][:, H1]), np.ascontiguousarray(truth["side_up"][:, H1])


def _scale(fit_rows, train_m, rows):
    _need(type(fit_rows) is int and type(train_m) is int and fit_rows >= rows and train_m > 0
          and 0 < rows <= BATCH, "FROZEN_AUX0_SCALE")
    return fit_rows / BATCH / train_m


def h1_side_term(output, trace, known, up, *, fit_rows, train_m):
    """Select certified H1 sides before arithmetic, leaving empty batches disconnected."""
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    raw = trace["logit"]
    rows = len(raw)
    _scale(fit_rows, train_m, rows)
    _need(raw.dtype == torch.float32 and raw.shape == (rows, 1) and raw.requires_grad
          and isinstance(output["side_logits"], torch.Tensor) and output["side_logits"].shape == (rows, len(TIMEFRAMES))
          and _same_bits(raw[:, 0], output["side_logits"][:, H1]) and bool(torch.isfinite(raw).all()),
          "EXACT_PRESTACK_H1_LOGIT_BITS")
    _need(all(isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.shape == (rows,) for mask in (known, up))
          and not np.any(up & ~known), "CERTIFIED_H1_SIDE_MASKS")
    n = int(known.sum())
    positives = int(up.sum())
    report = {"known": n, "DOWN": n - positives, "UP": positives}
    if not n:
        return {**report, "loss": None, "numerator": None}
    mask = torch.tensor(known, device=raw.device)
    labels = torch.tensor(up[known], dtype=torch.float64, device=raw.device)
    numerator = binary_cross_entropy_with_logits(raw[mask, 0].to(torch.float64), labels, reduction="sum")
    return {**report, "loss": (fit_rows / BATCH) * numerator / train_m, "numerator": numerator}


def extra_side_term(output, logits, known, up, *, fit_rows, train_m):
    """Add certified BCE for each nonempty pre-stack side head outside H1."""
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    side = output["side_logits"]
    _need(isinstance(side, torch.Tensor) and side.dtype == torch.float32
          and side.ndim == 2 and side.shape[1] == len(TIMEFRAMES), "EXTRA_SIDE_OUTPUT")
    _scale(fit_rows, train_m, len(side))
    _need(set(logits) == set(EXTRA_SIDE_TIMEFRAMES), "EXACT_LIVE_EXTRA_SIDE_TRACE")
    shape = tuple(side.shape)
    _need(all(isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.shape == shape
              for mask in (known, up)) and not np.any(up & ~known), "CERTIFIED_EXTRA_SIDE_MASKS")

    support = {}
    numerators = {}
    for tf in EXTRA_SIDE_TIMEFRAMES:
        column = TIMEFRAMES.index(tf)
        raw = logits[tf]
        _need(isinstance(raw, torch.Tensor) and raw.dtype == torch.float32 and raw.shape == (len(side), 1)
              and raw.device == side.device and raw.requires_grad and _same_bits(raw[:, 0], side[:, column])
              and bool(torch.isfinite(raw).all()), "EXACT_PRESTACK_EXTRA_SIDE_LOGIT_BITS:" + tf)
        selected = known[:, column]
        count = int(selected.sum())
        positives = int(up[:, column].sum())
        support[tf] = {"known": count, "DOWN": count - positives, "UP": positives}
        if count:
            mask = torch.tensor(selected, device=raw.device)
            labels = torch.tensor(up[selected, column], dtype=torch.float64, device=raw.device)
            numerators[tf] = binary_cross_entropy_with_logits(raw[mask, 0].to(torch.float64), labels, reduction="sum")
    if not numerators:
        return {"loss": None, "numerator": None, "support": support, "loss_by_tf": {}}
    numerator = torch.stack(tuple(numerators.values())).sum()
    loss_by_tf = {tf: (fit_rows / BATCH) * value / train_m for tf, value in numerators.items()}
    return {"loss": (fit_rows / BATCH) * numerator / train_m, "numerator": numerator,
            "support": support, "loss_by_tf": loss_by_tf}


def backward_with_h1_priority(model, price_loss, h1_loss):
    """Keep ordinary backward; remove conflicting price gradient on the backbone only."""
    import torch

    named = tuple(model.named_parameters())
    _need(all(parameter.grad is None for _, parameter in named), "PROJECTION_REQUIRES_FRESH_GRADIENTS")
    if h1_loss is None:
        price_loss.backward()
        return {"conflict": False, "projection_coefficient": 0.0, "shared_price_squared_L2": None,
                "shared_h1_squared_L2": 0.0, "shared_cross_dot": 0.0,
                "shared_parameter_tensors": 0, "autograd_grad_calls": 0}

    backbone = tuple(parameter for name, parameter in named if name.startswith("backbone.") and parameter.requires_grad)
    _need(backbone and all(parameter.device == price_loss.device for parameter in backbone)
          and h1_loss.device == price_loss.device, "PROJECTION_SHARED_BACKBONE_DEVICE")
    price_grad = torch.autograd.grad(price_loss, backbone, retain_graph=True, allow_unused=True)
    h1_grad = torch.autograd.grad(h1_loss, backbone, retain_graph=True, allow_unused=True)
    price_squares, h1_squares, dots = [], [], []
    for p, h in zip(price_grad, h1_grad, strict=True):
        p64 = None if p is None else p.to(torch.float64)
        h64 = None if h is None else h.to(torch.float64)
        if p64 is not None:
            price_squares.append(p64.square().sum())
        if h64 is not None:
            h1_squares.append(h64.square().sum())
        if p64 is not None and h64 is not None:
            dots.append((p64 * h64).sum())
    del price_grad
    zero = price_loss.new_zeros((), dtype=torch.float64)
    price_sq, h1_sq, dot = torch.stack(tuple(torch.stack(parts).sum() if parts else zero
                                           for parts in (price_squares, h1_squares, dots))).tolist()
    _need(all(isfinite(value) for value in (price_sq, h1_sq, dot)) and (dot >= 0.0 or h1_sq > 0.0),
          "PROJECTION_FINITE_SHARED_GEOMETRY")
    conflict = dot < 0.0
    coefficient = -dot / h1_sq if conflict else 0.0
    _need(isfinite(coefficient), "PROJECTION_FINITE_COEFFICIENT")
    if not conflict:
        del h1_grad

    (price_loss + h1_loss).backward()
    if conflict:
        with torch.no_grad():
            _need(all(h is None or parameter.grad is not None for parameter, h in zip(backbone, h1_grad, strict=True)),
                  "PROJECTION_CANONICAL_SHARED_GRADIENT")
            for parameter, h in zip(backbone, h1_grad, strict=True):
                if h is not None:
                    # Match the qualified F32 proposal, retaining direct backward's rounding.
                    parameter.grad.add_(h, alpha=coefficient)
    return {"conflict": conflict, "projection_coefficient": coefficient, "shared_price_squared_L2": price_sq,
            "shared_h1_squared_L2": h1_sq, "shared_cross_dot": dot,
            "shared_parameter_tensors": len(backbone), "autograd_grad_calls": 2}


def _max_error(actual, expected, magnitude, *, terms):
    import torch

    value = actual.to(torch.float64)
    error = (value - expected).abs()
    bound = torch.finfo(torch.float32).eps * ((16 + 4 * terms) * magnitude + 16 * expected.abs())
    _need(bool(torch.isfinite(value).all()) and bool((error <= bound).all()), "NATIVE_F64_VJP_ORACLE")
    return float(error.max())


def _h1_vjp(trace, direct, head, known, up, scale):
    import torch

    raw, hidden = (trace[key].detach().to(torch.float64) for key in ("logit", "hidden"))
    mask = torch.tensor(known, device=raw.device)
    label = torch.tensor(up[known], device=raw.device)
    z = raw[mask, 0]
    expected = torch.zeros_like(raw)
    expected[mask, 0] = scale * torch.where(label, -torch.sigmoid(-z), torch.sigmoid(z))
    error = {"h1_logit": _max_error(direct["h1_logit"], expected, torch.full_like(expected, scale), terms=1)}
    _need(bool((direct["h1_logit"][~mask] == 0).all()), "ZERO_H1_OFFMASK_GRADIENT")
    # Native affine backward consumes a rounded F32 logit derivative.
    grad = direct["h1_logit"].to(torch.float64)
    weight = head.weight.detach().to(torch.float64)
    expected_weight = grad.T @ hidden
    expected_hidden = grad @ weight
    error["h1_weight"] = _max_error(direct["h1_weight"], expected_weight, grad.abs().T @ hidden.abs(), terms=len(raw))
    error["h1_bias"] = _max_error(direct["h1_bias"], grad.sum(dim=0), grad.abs().sum(dim=0), terms=len(raw))
    error["h1_hidden"] = _max_error(direct["h1_hidden"], expected_hidden, expected_hidden.abs(), terms=1)
    _need(bool((direct["h1_hidden"][~mask] == 0).all()), "ZERO_H1_OFFMASK_HIDDEN_GRADIENT")
    return error


def _shared_vjp(trace, base, combined):
    import torch

    source = trace["projection_input"].detach().to(torch.float64)
    preactivation = trace["projection_output"].detach()[:, H1].to(torch.float64)
    auxiliary_hidden = combined["h1_hidden"].to(torch.float64)
    gelu_prime = (0.5 * torch.erfc(-preactivation / sqrt(2.0))
                  + preactivation * torch.exp(-0.5 * preactivation.square()) / sqrt(2.0 * pi))
    expected = auxiliary_hidden * gelu_prime
    base_out, combined_out = (values["projection_output"] for values in (base, combined))
    untouched = [j for j in range(len(TIMEFRAMES)) if j != H1]
    _need(bool((base_out[:, H1] == 0).all()) and _same_bits(base_out[:, untouched], combined_out[:, untouched]),
          "UNCHANGED_NON_H1_DIRECT_QUERY_VJPS")
    query_error = _max_error(combined_out[:, H1], expected, auxiliary_hidden.abs() * (1 + preactivation.abs()), terms=1)
    contribution = combined_out[:, H1].to(torch.float64)
    flat_source = source.reshape(-1, source.shape[-1])
    flat_base = base_out.to(torch.float64).reshape(-1, base_out.shape[-1])
    delta = combined["projection_weight"].to(torch.float64) - base["projection_weight"].to(torch.float64)
    envelope = flat_base.abs().T @ flat_source.abs() + contribution.abs().T @ source[:, H1].abs()
    shared_error = _max_error(delta, contribution.T @ source[:, H1], envelope, terms=len(flat_source))
    return query_error, shared_error, float(torch.linalg.vector_norm(delta))


def compare(model, output, trace, price_loss, term, known, up, *, fit_rows, train_m, price_truth, fit_rms_bps):
    """Check same-forward ordinary and H1-augmented VJPs without storing grads or consuming the graph."""
    import torch

    head = model.readout.state.side_heads["H1"]
    projection = model.backbone.entry_q_joint_in
    hidden = trace["hidden"]
    n = len(hidden)
    scale = _scale(fit_rows, train_m, n)
    proj_out = trace["projection_output"]
    _need(hidden.shape == (n, head.in_features) and head.out_features == 1
          and trace["projection_input"].shape == (n, len(TIMEFRAMES), projection.in_features)
          and proj_out.shape == (n, len(TIMEFRAMES), projection.out_features)
          and _same_bits(hidden, torch.nn.functional.gelu(proj_out.detach().contiguous())[:, H1])
          and _same_bits(trace["logit"][:, 0], output["side_logits"][:, H1]), "EXACT_LIVE_H1_QUERY_AND_OUTPUT")
    _need(price_loss is not None and price_loss.dtype == torch.float64 and bool(torch.isfinite(price_loss))
          and all(param.grad is None for param in model.parameters()), "FINITE_BASE_LOSS_AND_FRESH_VJP")
    supported = term["known"] > 0
    _need(supported == (term["loss"] is not None) == (term["numerator"] is not None)
          and term["known"] == int(known.sum()) and term["UP"] == int(up.sum()), "EXACT_TERM_SUPPORT")
    prices = {key: output[key] for key in price.PRICE_KEYS}
    for key, block in model.readout.price_fact_heads.items():
        prices.update({key + ".weight": block.weight, key + ".bias": block.bias})
    other = {name: param for name, param in model.named_parameters()
             if name.startswith("readout.") and not name.startswith(("readout.price_fact_heads.", H1_PREFIX))
             and param.requires_grad}
    parameters = {**prices, **other, "h1_weight": head.weight, "h1_bias": head.bias,
                  "h1_logit": trace["logit"], "h1_hidden": hidden,
                  "projection_output": proj_out, "projection_weight": projection.weight}

    def vjp(loss):
        values = torch.autograd.grad(loss, tuple(parameters.values()), retain_graph=True, allow_unused=True)
        return dict(zip(parameters, values, strict=True))

    base = vjp(price_loss)
    combined = vjp(price_loss + term["loss"]) if supported else base
    h1_keys = ("h1_logit", "h1_weight", "h1_bias", "h1_hidden")
    _need(all(base[key] is not None and _same_bits(base[key], combined[key]) for key in prices)
          and all(base[key] is combined[key] is None for key in other)
          and all(base[key] is None and (combined[key] is not None) == supported for key in h1_keys),
          "UNCHANGED_PRICE_AND_ISOLATED_H1_VJPS")
    expected, masks = price._price_direct_oracle(output, price_truth, fit_rms_bps=fit_rms_bps, scale=scale)
    for key, oracle, mask in zip(price.PRICE_KEYS, expected, masks, strict=True):
        _need(bool((base[key][~mask] == 0).all()), "UNCHANGED_PRICE_OFFMASK_VJPS")
        _max_error(base[key], oracle, oracle.abs().clamp_min(scale), terms=1)
    nonzero_before = bool(torch.count_nonzero(head.weight))
    evidence = dict.fromkeys((*h1_keys, "h1_projection", "shared_projection_weight_delta"), 0.0)
    errors = {}
    if supported:
        errors = _h1_vjp(trace, combined, head, known, up, scale)
        query_error, shared_error, shared = _shared_vjp(trace, base, combined)
        evidence.update({key: float(torch.linalg.vector_norm(combined[key].to(torch.float64))) for key in h1_keys})
        evidence["h1_projection"] = float(torch.linalg.vector_norm(combined["projection_output"][:, H1].to(torch.float64)))
        evidence["shared_projection_weight_delta"] = shared
        errors.update(h1_projection=query_error, shared_projection_weight_delta=shared_error)
        if not nonzero_before:
            _need(evidence["h1_hidden"] == evidence["h1_projection"] == shared == 0.0,
                  "FACTORY_H1_WEIGHT_BLOCKS_REPRESENTATION_VJP")
    _need(all(param.grad is None for param in model.parameters()), "NO_ACCUMULATED_GRADIENTS")
    return {
        "method": METHOD, "autograd_grad_calls": 2 if supported else 1,
        "h1_support": {key: term[key] for key in ("known", "DOWN", "UP")},
        "same_forward_h1_bits": True, "native_price_vjps_bitexact": True, "other_auxiliary_vjps_absent": True,
        "head_weight_nonzero_before": nonzero_before, "h1_graph_materialized": supported,
        "h1_logit_gradient_l2": evidence["h1_logit"], "h1_weight_gradient_l2": evidence["h1_weight"],
        "h1_bias_gradient_l2": evidence["h1_bias"], "h1_hidden_gradient_l2": evidence["h1_hidden"],
        "h1_projection_gradient_l2": evidence["h1_projection"],
        "shared_projection_weight_delta_l2": evidence["shared_projection_weight_delta"], "max_vjp_errors": errors,
    }
