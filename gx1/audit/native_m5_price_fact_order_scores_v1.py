"""Compact frozen price readout for a matched whole-batch order trial.

The caller owns admission, archive authentication and the single fit. This
consumer needs only the matched TRAIN panels and the existing June price view.
"""
import hashlib
import math

import numpy as np

from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import exact_auc
from gx1.audit.native_m5_price_fact_evidence_v1 import _fixed_reference, _logs
from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as june
from gx1.contracts.native_m5_low_adverse_gradient_diagnosis_v1 import price_panels
from gx1.contracts.native_m5_price_fact_targets_v1 import (
    PRICE_FACT_ARRAY_DTYPES,
    PRICE_FACT_HORIZONS,
    PRICE_FACT_LOGIT_KEYS,
    PRICE_FACT_MAX_CHUNK_ROWS,
    require_price_fact_truth,
)

AXES = ("issue_ns", "source_rows")
NONZERO, UP = PRICE_FACT_LOGIT_KEYS
BATCH_ROWS = june.BATCH_ROWS


def need(condition, reason):
    if not bool(condition):
        raise ValueError("PRICE_FACT_ORDER_SCORE_" + reason)


def _price_logits(output, shape):
    need(all(isinstance(output.get(key), np.ndarray) and output[key].shape == shape
             and output[key].dtype == np.float32 and np.isfinite(output[key]).all()
             for key in PRICE_FACT_LOGIT_KEYS), "FINITE_F32_PRICE_LOGITS")


def score_price_arm(truth, fit_statistics, output=None, *, lead_minutes=PRICE_FACT_HORIZONS):
    """Score the registered leads on the original ternary truth and price logits."""
    lead_minutes = tuple(lead_minutes)
    need(bool(lead_minutes) and all(type(lead) is int for lead in lead_minutes)
         and lead_minutes == tuple(h for h in PRICE_FACT_HORIZONS if h in lead_minutes), "ORDERED_PRICE_LEADS")
    known, net = truth["net_price_known"], truth["net_change_bps"]
    if output is not None:
        _price_logits(output, known.shape)
    classes = np.zeros(3, np.int64)
    choices = np.zeros(4, np.int64)
    nll, brier, p_up = [], [], []
    leads = {}
    for lead in lead_minutes:
        index = PRICE_FACT_HORIZONS.index(lead)
        selected = known[:, index]
        values = net[selected, index]
        labels = np.sign(values).astype(np.int64) + 1
        lead_classes = np.bincount(labels, minlength=3)
        classes += lead_classes
        if output is None:
            _, logp = _fixed_reference(fit_statistics, index, len(values))
        else:
            up = output[UP][selected, index]
            nonzero = output[NONZERO][selected, index]
            logp = _logs(nonzero.astype(np.float64), up.astype(np.float64))
        probability = np.exp(logp)
        choice = probability.argmax(axis=1)
        choice[(probability == probability.max(axis=1, keepdims=True)).sum(axis=1) != 1] = 3
        choices += np.bincount(choice, minlength=4)
        nll.append(float(-logp[np.arange(len(labels)), labels].sum(dtype=np.float64)))
        brier.append(float(np.square(probability - np.eye(3)[labels]).sum(dtype=np.float64)))
        p_up.append(float(probability[:, 2].sum(dtype=np.float64)))
        pairs = int(lead_classes[0] * lead_classes[2])
        auc = None
        if pairs:
            auc = 0.5 if output is None else exact_auc(up[labels != 1], labels[labels != 1] == 2)
        leads[str(lead)] = {"known": len(labels), "pairs": pairs, "UP_AUC": auc}
    count = int(classes.sum())
    pairs = sum(cell["pairs"] for cell in leads.values())
    return {
        "known": count,
        "unknown": int(len(known) * len(lead_minutes) - count),
        "actual_DOWN_ZERO_UP": classes.tolist(),
        "actual_UP": int(classes[2]),
        "choices_DOWN_ZERO_UP_tie": choices.tolist(),
        "NLL": math.fsum(nll) / count if count else None,
        "Brier": math.fsum(brier) / count if count else None,
        "mean_P_UP": math.fsum(p_up) / count if count else None,
        "comparable_pairs": pairs,
        "pair_weighted_UP_AUC": (
            math.fsum(cell["pairs"] * cell["UP_AUC"] for cell in leads.values() if cell["pairs"]) / pairs
            if pairs else None
        ),
        "per_lead": leads,
    }


def _slice_truth(truth, take):
    return {name: truth[name][take] for name in PRICE_FACT_ARRAY_DTYPES}


def validate_score_inputs(ctx, *, june_truth, june_control, train_control):
    """Validate matched axes/support and originally sealed June maturity before fit."""
    issue = june_truth["issue_ns"]
    need(len(issue) == june.REGISTERED_ROWS
         and issue[0] >= june.LOWER_NS
         and np.all(np.diff(issue) > 0)
         and np.all(np.diff(june_truth["source_rows"]) > 0)
         and all(np.array_equal(june_control[key], june_truth[key]) for key in AXES),
         "EXACT_JUNE_CONTROL_AXES")
    _price_logits(june_control, june_truth["net_price_known"].shape)
    for start in range(0, len(issue), PRICE_FACT_MAX_CHUNK_ROWS):
        require_price_fact_truth(_slice_truth(june_truth, slice(start, start + PRICE_FACT_MAX_CHUNK_ROWS)),
                                 fold_upper_ns=june.UPPER_NS)

    # Same full observed/causal provider join as registered frozen June scoring.
    from gx1.audit.native_m5_price_fact_frozen_eval_v1 import _qualify_provider
    qualification = _qualify_provider(ctx["provider"], issue, june_truth["source_rows"],
                                      ctx["normalization"], ctx["input_binding"])
    for panel in price_panels():
        selected = _slice_truth(ctx["price_truth"], slice(panel["start"], panel["stop"]))
        archived = train_control["panel"][str(panel["canonical_batch"])]
        mask, net = selected["net_price_known"], selected["net_change_bps"]
        need(len(selected["issue_ns"]) == BATCH_ROWS
             and int(mask.sum()) == archived["natural"]["known"]
             and int((net[mask] > 0).sum()) == archived["natural"]["actual_UP"],
             "EXACT_TRAIN_PANEL_SUPPORT")
    return qualification


def _predict(model, ctx, source_rows, counts):
    from gx1.audit.native_m5_price_fact_study_v1 import _price_forward

    local = {**ctx, "target": {"source_rows": source_rows}}
    output = {key: np.empty((len(source_rows), len(PRICE_FACT_HORIZONS)), np.float32)
              for key in PRICE_FACT_LOGIT_KEYS}
    for start in range(0, len(source_rows), BATCH_ROWS):
        take = np.arange(start, min(start + BATCH_ROWS, len(source_rows)), dtype=np.int64)
        raw = _price_forward(model, local, take, counts)
        for key in output:
            output[key][take] = raw[key].cpu().numpy()
    return output


def _offset(output, truth, fit_statistics, bias):
    selected = truth["net_price_known"]
    logits = output[UP].astype(np.float64)
    projected = logits - bias
    initial = np.asarray(fit_statistics["factory_logits_float32"][UP], np.float32).astype(np.float64)
    return {
        "mean_UP_logit": float(logits[selected].mean()),
        "mean_UP_logit_shift_from_INITIAL": float((logits - initial)[selected].mean()),
        "W_h_known_mean": float(projected[selected].mean()),
        "W_h_row_SD_by_horizon_median": float(np.median(projected.std(axis=0))),
    }


def _panel(model, ctx, counts, panel, bias, train_control):
    truth = _slice_truth(ctx["price_truth"], slice(panel["start"], panel["stop"]))
    fit = ctx["price_statistics"]
    output = _predict(model, ctx, truth["source_rows"], counts)
    candidate = score_price_arm(truth, fit, output)
    natural = train_control["natural"]
    projection = train_control["UP_projection"]
    reference_wh = projection["remaining_W_h_at_clamp"]["known_mean"] + projection["gate_effect_W_delta_h"]["known_mean"]
    initial = np.asarray(fit["factory_logits_float32"][UP], np.float32).astype(np.float64)
    count_by_lead = truth["net_price_known"].sum(axis=0)
    ref_initial_mean = float(np.average(initial, weights=count_by_lead))
    candidate_offset = _offset(output, truth, fit, bias)
    return {
        "panel": panel,
        "candidate": candidate,
        "candidate_offset": candidate_offset,
        "chronological_AUX0": natural,
        "chronological_offset": {
            "W_h_known_mean": reference_wh,
            "W_h_row_SD_by_horizon_median": natural["row_SD_by_horizon_median"],
            "mean_UP_logit": natural["mean_UP_logit"],
            "mean_UP_logit_shift_from_INITIAL": natural["mean_UP_logit"] - ref_initial_mean,
        },
        "frozen_TRAIN_F64": score_price_arm(truth, fit),
    }


def _june_review(candidate, reference, prior):
    need(candidate["actual_DOWN_ZERO_UP"] == reference["actual_DOWN_ZERO_UP"] == prior["actual_DOWN_ZERO_UP"]
         and candidate["known"] == reference["known"] == prior["known"] > 0
         and candidate["comparable_pairs"] == reference["comparable_pairs"] == prior["comparable_pairs"] > 0,
         "EXACT_JUNE_METRIC_SUPPORT")
    checks = {
        "UP_AUC_above_chronological_AUX0_and_half": candidate["pair_weighted_UP_AUC"] > max(
            reference["pair_weighted_UP_AUC"], 0.5),
        "NLL_below_frozen_TRAIN_F64": candidate["NLL"] < prior["NLL"],
        "Brier_below_frozen_TRAIN_F64": candidate["Brier"] < prior["Brier"],
    }
    return {"criteria": checks, "all_predeclared_june_criteria_passed": all(checks.values())}


def score_order_candidate(model, ctx, counts, *, june_truth, june_control, train_control):
    """Use 68 frozen forwards, with the authenticated control arm read from disk upstream."""
    import torch
    from gx1.audit.native_m5_price_fact_study_v1 import _old

    # The caller runs validate_score_inputs before its first fit step.
    old = _old()
    before, outside = old._state(model), old._outside(model)
    fit = ctx["price_statistics"]
    bias = model.readout.price_fact_heads[UP].bias.detach().cpu().numpy().astype(np.float64)
    try:
        model.eval()
        with torch.inference_mode():
            train = {
                str(panel["canonical_batch"]): _panel(
                    model, ctx, counts, panel, bias, train_control["panel"][str(panel["canonical_batch"])])
                for panel in price_panels()
            }
            predicted = _predict(model, ctx, june_truth["source_rows"], counts)
    finally:
        for name, module in model.named_modules():
            module.training = before["modes"][name]
    need(old._state(model) == before and old._outside(model) == outside, "MODEL_RNG_MODES_UNCHANGED")
    candidate = score_price_arm(june_truth, fit, predicted)
    reference = score_price_arm(june_truth, fit, june_control)
    prior = score_price_arm(june_truth, fit)
    axis_keys = (*AXES, "net_price_known")
    return {
        "TRAIN": {"panels": train},
        "June_DEV": {
            "rows": len(june_truth["issue_ns"]),
            "exact_axes_and_mask_sha256": {
                name: hashlib.sha256(np.ascontiguousarray(june_truth[name]).tobytes()).hexdigest() for name in axis_keys
            },
            "candidate": candidate,
            "candidate_offset": _offset(predicted, june_truth, fit, bias),
            "chronological_AUX0": reference,
            "frozen_TRAIN_F64": prior,
            **_june_review(candidate, reference, prior),
        },
        "state_RNG_modes_preserved": True,
        "optimizer_updates": 0,
        "TEST_rows": 0,
        "June_is_reused_development": True,
        "generalization_or_economic_edge_proven": False,
    }
