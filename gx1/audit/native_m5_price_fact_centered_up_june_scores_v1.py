"""Pure scoring of the frozen centered-UP and SCI005 June 2026 forecasts."""

from math import fsum

import numpy as np
from scipy.special import logit

from gx1.audit import native_future_state_accuracy_bias_metrics_v1 as binary
from gx1.audit import native_m5_price_fact_order_scores_v1 as price
from gx1.audit import native_m5_turn_quiet_score_v1 as quiet
from gx1.audit import native_ta_feature_evidence_v1 as direction
from gx1.audit.native_m5_price_fact_frozen_side_readout_work_v1 import WEEK_LENGTH, WEEK_START
from gx1.audit.native_m5_price_fact_persistence_v1 import LEAD_COLUMNS, LEAD_MINUTES
from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as june
from gx1.contracts import native_m5_price_fact_targets_v1 as targets


ROWS = june.REGISTERED_ROWS
PRICE_LEADS = targets.PRICE_FACT_HORIZONS
ACTIVITY = quiet.ACTIVITY_KEY
TRUTH_KEYS = (*targets.PRICE_FACT_ARRAY_DTYPES, "state_activity", "state_activity_known")
FORECAST_KEYS = (*price.AXES, price.NONZERO, price.UP, ACTIVITY)


def _need(ok, reason):
    if not ok:
        raise ValueError("CENTERED_UP_JUNE_" + reason)


def _array(values, shape, dtype, reason):
    _need(isinstance(values, np.ndarray) and values.shape == shape and values.dtype == dtype, reason)
    return values


def _prior(stats, key, shape):
    _need(stats.get("fit_cutoff_ns") == june.TRAIN_UPPER_NS, "TRAIN_PRIOR_CUTOFF")
    value = np.asarray(stats["prior_probability_float64"][key], dtype=np.float64)
    _need(value.shape == shape and np.all((value > 0.0) & (value < 1.0)), "TRAIN_PRIOR_PROBABILITIES")
    return value


def _matched_truth(candidate, sci005, truth, persistence_up_logit):
    _need(set(TRUTH_KEYS) <= set(truth), "TRUTH_INVENTORY")
    _need(all(set(FORECAST_KEYS) <= set(arm) for arm in (candidate, sci005)), "FORECAST_INVENTORY")
    issue = _array(truth.get("issue_ns"), (ROWS,), np.int64, "JUNE_ISSUE_AXIS")
    source = _array(truth.get("source_rows"), (ROWS,), np.int64, "JUNE_SOURCE_AXIS")
    _need(june.LOWER_NS <= issue[0] <= issue[-1] < june.UPPER_NS, "JUNE_CUTOFF")
    packed = {key: truth[key] for key in targets.PRICE_FACT_ARRAY_DTYPES}
    for start in range(0, ROWS, targets.PRICE_FACT_MAX_CHUNK_ROWS):
        chunk = slice(start, start + targets.PRICE_FACT_MAX_CHUNK_ROWS)
        targets.require_price_fact_truth({key: value[chunk] for key, value in packed.items()},
                                         fold_upper_ns=june.UPPER_NS)

    activity_shape = (ROWS, len(quiet.TIMEFRAMES), len(quiet.HORIZONS))
    active = _array(truth.get("state_activity"), activity_shape, np.bool_, "QUIET_ACTIVITY")
    known = _array(truth.get("state_activity_known"), activity_shape, np.bool_, "QUIET_MASK")
    mature = issue[:, None] + np.asarray(quiet.HORIZONS, dtype=np.int64) * quiet.MINUTE_NS < june.UPPER_NS
    _need(not np.any(active & ~known) and not np.any(known & ~mature[:, None, :]), "QUIET_MATURITY_AND_SUPPORT")

    for forecast in (candidate, sci005):
        for key, axis in zip(price.AXES, (issue, source), strict=True):
            bound = _array(forecast.get(key), (ROWS,), np.int64, "FORECAST_AXIS_HEADER")
            _need(np.array_equal(bound, axis), "MATCHED_FORECAST_AXES")
        price._price_logits(forecast, (ROWS, len(PRICE_LEADS)))
        values = _array(forecast.get(ACTIVITY), activity_shape, np.float32, "QUIET_LOGIT_HEADER")
        _need(np.isfinite(values).all(), "FINITE_QUIET_LOGITS")
    persisted = _array(persistence_up_logit, (ROWS, len(LEAD_MINUTES)), np.float32, "PERSISTENCE_HEADER")
    _need(np.isfinite(persisted).all(), "FINITE_PERSISTENCE_LOGITS")
    return packed


def _lead_cell(net, known, logits, prior):
    valid = known & (net != 0.0)
    labels = net[valid] > 0.0
    up = int(labels.sum())
    down = len(labels) - up
    arms = {}
    for arm, values in logits.items():
        cell = binary.binary_summary(values[valid], labels, train_positive_prior=float(prior))
        arms[arm] = {
            "NLL": cell["log_loss_mean"], "Brier": cell["Brier_mean"],
            "NLL_sum": cell["log_loss_sum"], "Brier_sum": cell["Brier_sum"],
            "mean_P_UP_given_nonzero": cell["mean_probability_positive"],
            "observed_UP_fraction": cell["observed_positive_fraction"],
            "AUC": cell["AUC"],
        }
    return {"support": {"DOWN": down, "EXACT_ZERO": int(known.sum()) - len(labels), "UP": up,
                        "UNKNOWN": len(known) - int(known.sum()), "comparable_pairs": down * up}, "arms": arms}


def _pool_conditional(cells):
    first = cells[0]
    support = {key: sum(cell["support"][key] for cell in cells) for key in first["support"]}
    n = support["DOWN"] + support["UP"]
    pairs = support["comparable_pairs"]
    arms = {}
    for name in first["arms"]:
        nll = fsum(cell["arms"][name]["NLL_sum"] for cell in cells)
        brier = fsum(cell["arms"][name]["Brier_sum"] for cell in cells)
        predicted_up = fsum((cell["support"]["DOWN"] + cell["support"]["UP"])
                           * cell["arms"][name]["mean_P_UP_given_nonzero"]
                           for cell in cells if cell["support"]["DOWN"] + cell["support"]["UP"])
        arms[name] = {
            "NLL": nll / n if n else None, "Brier": brier / n if n else None,
            "NLL_sum": nll, "Brier_sum": brier,
            "mean_P_UP_given_nonzero": predicted_up / n if n else None,
            "observed_UP_fraction": support["UP"] / n if n else None,
            "AUC": (fsum(cell["support"]["comparable_pairs"] * cell["arms"][name]["AUC"]
                         for cell in cells if cell["support"]["comparable_pairs"]) / pairs if pairs else None),
        }
    return {"support": support, "arms": arms}


def _conditional_panel(truth, logits, up_prior, part):
    net = truth["net_change_bps"][part]
    known = truth["net_price_known"][part]
    cells = {str(lead): _lead_cell(net[:, column], known[:, column],
                                  {key: value[part, index] for key, value in logits.items()}, up_prior[column])
             for index, (lead, column) in enumerate(zip(LEAD_MINUTES, LEAD_COLUMNS, strict=True))}
    return {"pooled": _pool_conditional(list(cells.values())), "per_lead": cells}


def _conditional(truth, logits, up_prior):
    full = _conditional_panel(truth, logits, up_prior, slice(None))
    days = truth["issue_ns"].astype("datetime64[ns]").astype("datetime64[D]")
    monday = WEEK_START + ((days - WEEK_START) // WEEK_LENGTH) * WEEK_LENGTH
    breaks = np.r_[0, np.flatnonzero(monday[1:] != monday[:-1]) + 1, len(monday)]
    weeks = {str(monday[left]): _conditional_panel(truth, logits, up_prior, slice(left, right))
             for left, right in zip(breaks[:-1], breaks[1:], strict=True)}
    def within_week(cells):
        pooled = _pool_conditional(cells)
        return {"comparable_pairs": pooled["support"]["comparable_pairs"],
                "arms": {name: cell["AUC"] for name, cell in pooled["arms"].items()}}

    within = within_week([week["pooled"] for week in weeks.values()])
    within["per_lead"] = {lead: within_week([week["per_lead"][lead] for week in weeks.values()])
                          for lead in full["per_lead"]}
    return {**full, "weeks": weeks, "within_week_AUC": within}


def _quiet_support(labels, cells):
    positives = int(labels.sum())
    return {"known": len(labels), "UNKNOWN": cells - len(labels), "QUIET": positives, "ACTIVE": len(labels) - positives}


def _quiet_pooled(logits, labels):
    acc = direction._direction_path_score_acc(2, 1)
    direction._direction_path_binary_add(acc, logits, labels, np.zeros(len(labels), dtype=np.int64))
    n = acc["n"]
    return {"NLL": acc["nll"] / n if n else None, "Brier": acc["brier"] / n if n else None}


def _quiet_native(logits, labels):
    result = quiet._binary(logits, labels)
    positives = int(labels.sum())
    return {"NLL": result["NLL"], "Brier": result["Brier"], "AUC": result["AUC"],
            "QUIET_recall": result["confusion_true_by_prediction_with_unresolved"][1][1] / positives
            if positives else None}


def _quiet(candidate, sci005, truth, active_prior):
    frozen = -logit(active_prior)
    report = {}
    for index, timeframe in enumerate(quiet.TIMEFRAMES):
        known = truth["state_activity_known"][:, index]
        active = truth["state_activity"][:, index]
        logits = {"centered_up": candidate[ACTIVITY][:, index], "sci005": sci005[ACTIVITY][:, index]}
        pooled_labels = ~active[known]
        pooled_arms = {key: _quiet_pooled(-values[known].astype(np.float64), pooled_labels)
                       for key, values in logits.items()}
        pooled_arms["train_prior"] = _quiet_pooled(np.broadcast_to(frozen[index], known.shape)[known], pooled_labels)

        lead = quiet.NATIVE_LEADS[timeframe]
        column = quiet.HORIZONS.index(lead)
        select = known[:, column]
        native_labels = ~active[select, column]
        native_arms = {key: _quiet_native(-values[select, column].astype(np.float64), native_labels)
                       for key, values in logits.items()}
        native_arms["train_prior"] = _quiet_native(np.full(len(native_labels), frozen[index, column]), native_labels)
        report[timeframe] = {
            "pooled288": {"support": _quiet_support(pooled_labels, known.size), "arms": pooled_arms},
            "native": {"lead_minutes": lead, "support": _quiet_support(native_labels, ROWS), "arms": native_arms},
        }
    return report


def score(candidate, sci005, truth, *, fit_statistics, direction_fit_statistics, persistence_up_logit):
    """Score matched, caller-authenticated arrays under the fixed June cutoffs and masks."""
    packed = _matched_truth(candidate, sci005, truth, persistence_up_logit)
    shape = (len(PRICE_LEADS),)
    up_prior = _prior(fit_statistics, price.UP, shape)
    _prior(fit_statistics, price.NONZERO, shape)
    active_prior = _prior(direction_fit_statistics, ACTIVITY, (len(quiet.TIMEFRAMES), len(quiet.HORIZONS)))
    selected = list(LEAD_COLUMNS)
    logits = {"centered_up": candidate[price.UP][:, selected], "sci005": sci005[price.UP][:, selected],
              "train_prior": np.broadcast_to(logit(up_prior[selected]), persistence_up_logit.shape),
              "persistence": persistence_up_logit}

    persisted = sci005[price.UP].copy()
    persisted[:, selected] = persistence_up_logit
    ternary = {
        "native288": {"centered_up": price.score_price_arm(packed, fit_statistics, candidate),
                      "sci005": price.score_price_arm(packed, fit_statistics, sci005),
                      "train_prior": price.score_price_arm(packed, fit_statistics)},
        "five_lead_reference_replay": {
            "sci005": price.score_price_arm(packed, fit_statistics, sci005, lead_minutes=LEAD_MINUTES),
            "train_prior": price.score_price_arm(packed, fit_statistics, lead_minutes=LEAD_MINUTES),
            "persistence_same_sci005_nonzero": price.score_price_arm(
                packed, fit_statistics, {price.UP: persisted, price.NONZERO: sci005[price.NONZERO]},
                lead_minutes=LEAD_MINUTES),
        },
    }
    return {"rows": ROWS, "lead_minutes": list(LEAD_MINUTES),
            "axis_proof": {"rows": ROWS, **{key + "_sha256": binary.digest(packed[key]) for key in price.AXES}},
            "conditional_side": _conditional(packed, logits, up_prior), "price_ternary": ternary,
            "QUIET": _quiet(candidate, sci005, truth, active_prior),
            "reused_development_only": True, "test_data_used": False, "fit_calls": 0, "optimizer_updates": 0}
