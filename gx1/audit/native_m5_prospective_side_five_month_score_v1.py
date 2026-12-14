"""Verify and pool five registered months of issued native SIDE forecasts."""

import numpy as np

from gx1.audit import native_m5_prospective_issue_receipt_v1 as receipts
from gx1.audit import native_m5_prospective_month_score_v1 as calendar_owner
from gx1.audit import native_m5_prospective_side_score_v1 as side
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256


SCHEMA = "gx1_native_m5_prospective_side_five_month_score_v1"
TIMEFRAMES = side.predictor.TIMEFRAMES
REFERENCES = ("prior", "persistence")
SLOT_COUNTS = ("scheduled_slots", "maturity_excluded_slots", "eligible_slots", "issued_slots")
SUPPORT_FIELDS = ("rows", "QUIET", "activity_UNKNOWN", "active_side_UNKNOWN", "UP", "DOWN")
MONTH_FIELDS = {"month", "calendar_sha256", "coverage_sha256", "issued_receipt_sha256", "coverage",
                "support_by_timeframe", "score", "rank_witness"}


def _need(ok, reason):
    if not ok:
        raise ValueError("PROSPECTIVE_SIDE_FIVE_MONTH_" + reason)


def _counts(values, keys):
    return isinstance(values, dict) and values.keys() == set(keys) and all(
        type(n) is int and n >= 0 for n in values.values()
    )


def _verify_month(product, month, calendar_sha256, expected_product_sha256):
    _need(isinstance(product, dict) and product.keys() == MONTH_FIELDS
          and receipts._sha256(expected_product_sha256)
          and canonical_json_sha256(product) == expected_product_sha256, "AUTHENTIC_MONTH_PRODUCT")
    _need(product["month"] == month and product["calendar_sha256"] == calendar_sha256, "EXACT_MONTH_BINDING")
    _need(receipts._sha256(product["coverage_sha256"]), "COVERAGE_EVIDENCE")
    coverage, support = product["coverage"], product["support_by_timeframe"]
    schedule = calendar_owner.month_schedule(month)
    _need(isinstance(coverage, dict) and coverage.keys() == {*SLOT_COUNTS, "missing_by_reason", "issued_origin_states"}
          and _counts({key: coverage[key] for key in SLOT_COUNTS}, SLOT_COUNTS)
          and _counts(coverage["missing_by_reason"], calendar_owner.MISSING_REASONS), "COVERAGE_FIELDS")
    issued = coverage["issued_slots"]
    _need(coverage["scheduled_slots"] == len(schedule["scheduled_issue_ns"])
          and coverage["eligible_slots"] == len(schedule["eligible_issue_ns"])
          and coverage["scheduled_slots"] == coverage["maturity_excluded_slots"] + coverage["eligible_slots"]
          and coverage["eligible_slots"] == issued + sum(coverage["missing_by_reason"].values()), "MONTH_COVERAGE")
    origins = coverage["issued_origin_states"]
    states = side.state_model.STATES
    _need(isinstance(origins, dict) and origins.keys() == set(TIMEFRAMES) and all(
        _counts(origins[tf], states) and sum(origins[tf].values()) == issued for tf in TIMEFRAMES
    ), "ORIGIN_STATE_SUPPORT")
    _need(isinstance(support, dict) and support.keys() == set(TIMEFRAMES) and all(
        _counts(support[tf], SUPPORT_FIELDS) and support[tf]["rows"] == issued
        and sum(support[tf][key] for key in SUPPORT_FIELDS if key != "rows") == issued for tf in TIMEFRAMES
    ), "OUTCOME_SUPPORT")

    witness, saved = product["rank_witness"], product["score"]
    if issued == 0:
        _need(witness is saved is product["issued_receipt_sha256"] is None, "EMPTY_MONTH_WITHOUT_PUBLICATION_OR_SCORE")
        return None

    _need(receipts._sha256(product["issued_receipt_sha256"]), "PUBLICATION_EVIDENCE")
    replay = side.score_rank_witness(witness, observation_cutoff_ns=schedule["end_ns"])
    _need(replay["rows"] == issued and np.isin(witness["issue_ns"], schedule["eligible_issue_ns"]).all(),
          "WITNESS_ELIGIBLE_AXIS")
    codes = np.asarray(witness["state_codes"], dtype=np.int8)
    _need(all(
        int(np.count_nonzero(codes[:, i] == code)) == origins[tf][state]
        for i, tf in enumerate(TIMEFRAMES) for code, state in enumerate(states)
    ), "WITNESS_ORIGIN_STATE_SUPPORT")
    _need(all(replay["targets"][tf]["support"] == support[tf] for tf in TIMEFRAMES), "WITNESS_OUTCOME_SUPPORT")
    _need(canonical_json_sha256(replay) == canonical_json_sha256(saved), "EXACT_MONTH_SCORE_REPLAY")
    return witness


def _pool_witness(witnesses):
    for key in side.predictor.AXIS_KEYS:
        _need(all(left[key][-1] < right[key][0] for left, right in zip(witnesses, witnesses[1:])),
              "CROSS_MONTH_ORDER:" + key)

    pooled = {key: [] for key in (*side.predictor.AXIS_KEYS, "state_codes")}
    pooled["labels"] = {key: [] for key in side.LABEL_FIELDS}
    pooled["logits"] = {
        tf: {arm: {"conditional_up_logit": [], "activity_logit": None if tf == "D1" else []}
             for arm in side.predictor.ARMS} for tf in TIMEFRAMES
    }
    for witness in witnesses:
        for key in (*side.predictor.AXIS_KEYS, "state_codes"):
            pooled[key].extend(witness[key])
        for key, values in pooled["labels"].items():
            values.extend(witness["labels"][key])
        for tf in TIMEFRAMES:
            for arm in side.predictor.ARMS:
                for key, values in pooled["logits"][tf][arm].items():
                    if values is not None:
                        values.extend(witness["logits"][tf][arm][key])
    return pooled


def _side_gains(score, tf, reference):
    arms = score["targets"][tf]["arms"]
    return side.state_model._gains(arms["candidate"]["side"], arms[reference]["side"], side.state_model.SIDE_METRICS)


def _decision(pooled, products, tf):
    references = {}
    for ref in REFERENCES:
        gains = _side_gains(pooled, tf, ref) if pooled is not None else dict.fromkeys(side.state_model.SIDE_METRICS)
        pooled_pass = all(gain is not None and gain > 0 for gain in gains.values())
        monthly_gains = {
            month: _side_gains(product["score"], tf, ref) if product["score"] is not None else None
            for month, product in products.items()
        }
        won = [month for month, month_gains in monthly_gains.items() if month_gains is not None and all(
            month_gains[key] is not None and month_gains[key] > 0 for key in ("NLL", "Brier")
        )]
        references[ref] = {"pooled_gains": gains, "pooled_pass": pooled_pass, "monthly_gains": monthly_gains,
                           "months_won_both_proper_scores": won, "passes": pooled_pass and len(won) >= 3}
    return {"references": references, "passes": all(item["passes"] for item in references.values())}


def decide(calendar, months, *, expected_calendar_sha256, expected_month_sha256):
    """Use admitted hashes bound to the calendar and independent month terminals.

    Replay uses only verified monthly logits and outcome masks. No source,
    model, feature or checkpoint is opened by this function.
    """
    calendar_owner._verify_calendar(calendar, expected_calendar_sha256)
    sequence = calendar["months"]
    _need(isinstance(months, dict) and isinstance(expected_month_sha256, dict)
          and months.keys() == expected_month_sha256.keys() == set(sequence), "EXACT_FIVE_MONTH_PRODUCTS")
    products = {month: months[month] for month in sequence}
    witnesses = []
    for month, product in products.items():
        witness = _verify_month(product, month, expected_calendar_sha256, expected_month_sha256[month])
        if witness is not None:
            witnesses.append(witness)

    pooled = None
    if witnesses:
        end = calendar_owner.month_schedule(sequence[-1])["end_ns"]
        pooled = side.score_rank_witness(_pool_witness(witnesses), observation_cutoff_ns=end)

    by_timeframe = {}
    for tf in TIMEFRAMES:
        support = {key: sum(item["support_by_timeframe"][tf][key] for item in products.values())
                   for key in SUPPORT_FIELDS}
        score = pooled["targets"][tf] if pooled is not None else {
            "status": "SIDE_ONLY" if tf == "D1" else "JOINT", "support": support, "arms": None,
        }
        _need(support == score["support"], "EXACT_POOLED_OUTCOME_SUPPORT:" + tf)
        by_timeframe[tf] = {**score, "decision": _decision(pooled, products, tf)}

    coverage = {key: sum(item["coverage"][key] for item in products.values()) for key in SLOT_COUNTS}
    coverage["missing_by_reason"] = {reason: sum(item["coverage"]["missing_by_reason"][reason]
                                                for item in products.values())
                                     for reason in calendar_owner.MISSING_REASONS}
    coverage["issued_origin_states"] = {
        tf: {name: sum(item["coverage"]["issued_origin_states"][tf][name] for item in products.values())
             for name in side.state_model.STATES} for tf in TIMEFRAMES
    }
    passes = {tf: item["decision"]["passes"] for tf, item in by_timeframe.items()}
    return {
        "schema_version": SCHEMA,
        "calendar_sha256": expected_calendar_sha256,
        "coverage": coverage,
        "observed_months": list(sequence),
        "monthly": {
            month: {
                **{key: product[key] for key in ("coverage_sha256", "issued_receipt_sha256", "coverage",
                                                 "support_by_timeframe", "score")},
                "product_sha256": expected_month_sha256[month],
            }
            for month, product in products.items()
        },
        "targets": by_timeframe,
        "passes_by_timeframe": passes,
        "passes": all(passes.values()),
    }
