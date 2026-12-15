"""A passive capture and five-lead diagnostic decoder for frozen AUX0."""

from contextlib import ExitStack, contextmanager
from hashlib import sha256

import numpy as np
from scipy.special import logit

from gx1.audit import native_m5_five_tf_history_order_v1 as residual
from gx1.audit import native_m5_price_fact_order_scores_v1 as scores
from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as june
from gx1.contracts import native_m5_price_fact_targets_v1 as targets
from gx1.contracts.market_state_five_endpoint_contract_v1 import LEAD_MINUTES


LEAD_COLUMNS = tuple(targets.PRICE_FACT_HORIZONS.index(lead) for lead in LEAD_MINUTES)
SCHEMA = "gx1_native_m5_price_fact_frozen_side_readout_v1"


@contextmanager
def capture_up_input(model, rows, *, verify_backbone=False):
    """Observe the tensor consumed by the original UP head without changing the forward."""
    import torch

    head = model.readout.price_fact_heads[scores.UP]
    captured = {}

    def observe_up(_module, args):
        scores.need("hidden" not in captured and len(args) == 1, "ONE_UP_CALL")
        value = args[0]
        scores.need(isinstance(value, torch.Tensor) and value.dtype == torch.float32
                    and tuple(value.shape) == (rows, head.in_features), "UP_INPUT_SHAPE")
        captured["hidden"] = value.detach()

    def observe_backbone(_module, _args, result):
        scores.need("backbone" not in captured, "ONE_BACKBONE_CALL")
        captured["backbone"] = result["entry_q_timeframe_hidden"][:, 0].detach()

    with ExitStack() as hooks:
        hooks.callback(head.register_forward_pre_hook(observe_up).remove)
        if verify_backbone:
            hooks.callback(model.backbone.register_forward_hook(observe_backbone).remove)
        yield captured
    scores.need("hidden" in captured, "MISSING_UP_INPUT")
    if verify_backbone:
        hidden = captured["hidden"]
        backbone = captured.pop("backbone", None)
        scores.need(backbone is not None and backbone.dtype == hidden.dtype and backbone.device == hidden.device
                    and backbone.shape == hidden.shape
                    and torch.equal(backbone.contiguous().view(torch.int32),
                                    hidden.contiguous().view(torch.int32)), "EXACT_M5_UP_INPUT")


def _same_axes(left, right):
    return all(isinstance(left[key], np.ndarray) and left[key].dtype == right[key].dtype
               and np.array_equal(left[key], right[key]) for key in scores.AXES)


def _matched_hidden(captured, truth, *, lower, upper):
    issue, source = (truth[key] for key in scores.AXES)
    values = captured["hidden"]
    scores.need(isinstance(values, np.ndarray) and values.ndim == 2 and values.shape[1] > 0
                and values.dtype == np.float32 and len(values) == len(issue)
                and len(issue) > 0 and np.all(np.diff(issue) > 0) and np.all(np.diff(source) > 0)
                and issue[0] >= lower and issue[-1] < upper
                and _same_axes(captured, truth), "MATCHED_CAPTURE_AXES")
    size = targets.PRICE_FACT_MAX_CHUNK_ROWS
    for start in range(0, len(issue), size):
        take = slice(start, start + size)
        scores.need(np.isfinite(values[take]).all(), "FINITE_CAPTURE")
        targets.require_price_fact_truth(scores._slice_truth(truth, take), fold_upper_ns=upper)
    return values


def fit_side(captured, truth, fit_statistics):
    """Fit only on the bound TRAIN representation and the observed nonzero price side."""
    values = _matched_hidden(captured, truth, lower=1, upper=june.TRAIN_UPPER_NS)
    targets._sealed(fit_statistics, "FROZEN_SIDE_TRAIN_STATISTICS")
    scores.need(fit_statistics["schema_version"] == targets.PRICE_FACT_SCHEMA + "_FIT_statistics"
                and fit_statistics["rows"] == len(values) and fit_statistics["fit_cutoff_ns"] == june.TRAIN_UPPER_NS
                and all(fit_statistics[key + "_sha256"] == sha256(truth[key].tobytes()).hexdigest()
                        for key in scores.AXES), "EXACT_TRAIN_STATISTICS_AXES")
    net = truth["net_change_bps"][:, LEAD_COLUMNS]
    known = truth["net_price_known"][:, LEAD_COLUMNS] & (net != 0)
    up = net > 0
    counts = known.sum(axis=0)
    positives = (known & up).sum(axis=0)
    prior = np.asarray(fit_statistics["prior_probability_float64"][scores.UP])[list(LEAD_COLUMNS)]
    scores.need(np.array_equal(prior, (positives + 1) / (counts + 2)), "EXACT_TRAIN_SIDE_PRIOR")
    fitted = residual._fit(values, np.arange(len(values)), np.broadcast_to(logit(prior), known.shape), up, known)
    witness = fitted["fit"]
    scores.need(witness["converged"] is True, "CERTIFIED_SIDE_FIT")
    witness["heads"] = {str(lead): witness["heads"][slot]
                        for lead, slot in zip(LEAD_MINUTES, residual.optimizer.TIMEFRAMES, strict=True)}
    # The shared five-slot solver supplies numerics. These are price horizons.
    del witness["solver"]["timeframes"]
    return targets._seal({"schema": SCHEMA, "lead_minutes": list(LEAD_MINUTES),
                          "fit_statistics_sha256": fit_statistics["contract_sha256"], "fit": fitted})


def score_side(frozen, captured, truth, original, fit_statistics):
    """Compare the replacement UP head on the five selected leads and identical rows."""
    targets._sealed(frozen, "EXACT_FROZEN_SIDE_FIT")
    targets._sealed(fit_statistics, "EXACT_FROZEN_SIDE_REFERENCE")
    scores.need(frozen["schema"] == SCHEMA and frozen["lead_minutes"] == list(LEAD_MINUTES)
                and frozen["fit"]["fit"]["converged"] is True
                and frozen["fit_statistics_sha256"] == fit_statistics["contract_sha256"], "MATCHED_SIDE_FIT")
    values = _matched_hidden(captured, truth, lower=june.LOWER_NS, upper=june.UPPER_NS)
    scores.need(_same_axes(original, truth), "MATCHED_ORIGINAL_AXES")
    scores._price_logits(original, truth["net_price_known"].shape)
    prior = logit(np.asarray(fit_statistics["prior_probability_float64"][scores.UP])[list(LEAD_COLUMNS)])
    candidate = original[scores.UP].copy()
    candidate[:, LEAD_COLUMNS] = residual._correction(values, np.arange(len(values)), frozen["fit"]) + prior
    offset_only = original[scores.UP].copy()
    offset_only[:, LEAD_COLUMNS] = prior
    logits = {scores.NONZERO: original[scores.NONZERO]}
    arms = {"original": original, "same_nonzero_train_side_prior": {**logits, scores.UP: offset_only},
            "side_readout": {**logits, scores.UP: candidate}, "full_train_prior": None}
    return {name: scores.score_price_arm(truth, fit_statistics, output, lead_minutes=LEAD_MINUTES)
            for name, output in arms.items()}
