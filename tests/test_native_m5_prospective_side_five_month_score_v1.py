import json

import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import average_precision_score

from gx1.audit import native_m5_prospective_side_five_month_score_v1 as five
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256


MONTHS = [f"2026-{month:02d}" for month in range(1, 6)]


def _calendar():
    owner = five.calendar_owner
    start = owner.month_schedule(MONTHS[0])["start_ns"]
    return {
        "schema_version": owner.CALENDAR_SCHEMA, "months": MONTHS.copy(),
        "published_utc_ns": [start - 2, start - 1],
        "clock_evidence_sha256": "a" * 64, "frozen_fit_sha256": "b" * 64,
    }


def _month(calendar, index, *, with_score=True, offset=0.0, d1_single_class=False):
    month = MONTHS[index]
    schedule = five.calendar_owner.month_schedule(month)
    axis = schedule["eligible_issue_ns"]
    width = len(five.TIMEFRAMES)
    rows = 5 * (index + 1) if with_score else 0
    truth = np.broadcast_to(np.arange(rows)[:, None] % 5, (rows, width)).copy()
    if d1_single_class:
        truth[truth[:, -1] == 4, -1] = 3
    states = (np.arange(rows)[:, None] + np.arange(width)[None, :]) % len(five.side.state_model.STATES)
    score = witness = None
    if rows:
        witness = {
            "issue_ns": axis[:rows].tolist(), "source_rows": (100 * (index + 1) + np.arange(rows)).tolist(),
            "state_codes": states.tolist(),
            "labels": {
                "state_activity": (truth >= 2).tolist(), "state_activity_known": (truth > 0).tolist(),
                "state_up": (truth == 4).tolist(), "state_direction_known": (truth >= 3).tolist(),
            },
            "logits": {
                tf: {arm: {
                    "conditional_up_logit": (
                        np.where(truth[:, column] == 4, 2.0, -2.0) + offset
                        if arm == "candidate" else np.full(rows, 0.35 if arm == "prior" else -0.25)
                    ).tolist(),
                    "activity_logit": None if tf == "D1" else np.where(truth[:, column] >= 2, 1.0, -1.0).tolist(),
                } for arm in five.side.predictor.ARMS} for column, tf in enumerate(five.TIMEFRAMES)
            },
        }
        score = five.side.score_rank_witness(witness, observation_cutoff_ns=schedule["end_ns"])
    missing = dict.fromkeys(five.calendar_owner.MISSING_REASONS, 0)
    missing["INPUT_UNAVAILABLE"] = len(axis) - rows
    support = {tf: score["targets"][tf]["support"] if score else dict.fromkeys(five.SUPPORT_FIELDS, 0)
               for tf in five.TIMEFRAMES}
    return {
        "month": month, "calendar_sha256": canonical_json_sha256(calendar), "coverage_sha256": "c" * 64,
        "issued_receipt_sha256": "d" * 64 if rows else None,
        "coverage": {
            "scheduled_slots": len(schedule["scheduled_issue_ns"]), "eligible_slots": len(axis),
            "maturity_excluded_slots": len(schedule["scheduled_issue_ns"]) - len(axis),
            "issued_slots": rows, "missing_by_reason": missing,
            "issued_origin_states": {
                tf: {key: int(np.count_nonzero(states[:, column] == code))
                     for code, key in enumerate(five.side.state_model.STATES)}
                for column, tf in enumerate(five.TIMEFRAMES)
            },
        },
        "support_by_timeframe": support, "score": score, "rank_witness": witness,
    }


def _decide(calendar, products, *, hashes=None):
    return five.decide(calendar, products, expected_calendar_sha256=canonical_json_sha256(calendar),
                       expected_month_sha256=hashes if hashes is not None else {
                           key: canonical_json_sha256(product) for key, product in products.items()
                       })


def test_pooled_losses_and_ranks_are_computed_on_rows_crossing_months(monkeypatch):
    calendar = _calendar()
    products = {month: _month(calendar, i, offset=7.0 * (i - 2)) for i, month in enumerate(MONTHS)}

    def forbidden(*_args, **_kwargs):
        pytest.fail("Aggregate tried to use a source loader or issue scorer")

    monkeypatch.setattr(np, "load", forbidden)
    monkeypatch.setattr(five.side, "score_issued", forbidden)
    result = _decide(calendar, products)
    json.dumps(result, allow_nan=False)
    m15 = result["targets"]["M15"]
    scored = m15["arms"]["candidate"]["side"]
    joined_z, joined_y = [], []
    for product in products.values():
        witness = product["rank_witness"]
        keep = np.asarray(witness["labels"]["state_direction_known"])[:, 1]
        joined_z.extend(np.asarray(witness["logits"]["M15"]["candidate"]["conditional_up_logit"])[keep])
        joined_y.extend(np.asarray(witness["labels"]["state_up"])[:, 1][keep])
    z, y = np.asarray(joined_z), np.asarray(joined_y)
    pair = z[y, None] - z[None, ~y]
    assert all(product["score"]["targets"]["M15"]["arms"]["candidate"]["side"]["positive_AUC"] == 1.0
               for product in products.values())
    assert scored["positive_AUC"] == pytest.approx(((pair > 0) + 0.5 * (pair == 0)).mean())
    assert scored["positive_AUC"] < 1.0
    assert scored["positive_AP"] == pytest.approx(average_precision_score(y, z))
    assert scored["negative_AP"] == pytest.approx(average_precision_score(~y, -z))
    assert scored["NLL"] == pytest.approx(np.logaddexp(0.0, np.where(y, -z, z)).mean())
    assert scored["Brier"] == pytest.approx(np.square(expit(z) - y).mean())
    assert m15["support"] == dict(zip(five.SUPPORT_FIELDS, (75, 15, 15, 15, 15, 15)))
    assert m15["arms"]["candidate"]["joint"]["known"] == 45
    d1 = result["targets"]["D1"]
    assert d1["status"] == "SIDE_ONLY" and d1["arms"]["candidate"]["joint"] is None


@pytest.mark.parametrize(("empty", "passes"), [(2, True), (3, False), (5, False)])
def test_empty_months_keep_the_registered_denominator(empty, passes):
    calendar = _calendar()
    products = {month: _month(calendar, i, with_score=i >= empty) for i, month in enumerate(MONTHS)}
    result = _decide(calendar, products)
    assert result["observed_months"] == MONTHS
    assert result["passes"] is passes
    assert all(result["monthly"][month]["score"] is None for month in MONTHS[:empty])
    for tf in five.TIMEFRAMES:
        decisions = result["targets"][tf]["decision"]
        assert decisions["passes"] is passes
        assert all(item["months_won_both_proper_scores"] == MONTHS[empty:]
                   for item in decisions["references"].values())
    assert result["coverage"]["issued_slots"] == sum(month["coverage"]["issued_slots"] for month in products.values())


def test_undefined_pooled_rank_fails_only_affected_timeframe():
    calendar = _calendar()
    products = {month: _month(calendar, i, d1_single_class=True) for i, month in enumerate(MONTHS)}
    result = _decide(calendar, products)
    assert result["passes_by_timeframe"] == {tf: tf != "D1" for tf in five.TIMEFRAMES}
    d1 = result["targets"]["D1"]
    assert d1["arms"]["candidate"]["side"]["positive_AUC"] is None
    assert len(d1["decision"]["references"]["prior"]["months_won_both_proper_scores"]) == 5
    assert not result["passes"]


def test_candidate_must_beat_each_reference_separately():
    calendar = _calendar()
    products = {month: _month(calendar, i) for i, month in enumerate(MONTHS)}
    for month, product in products.items():
        witness = product["rank_witness"]
        arms = witness["logits"]["H1"]
        arms["persistence"]["conditional_up_logit"] = arms["candidate"]["conditional_up_logit"].copy()
        product["score"] = five.side.score_rank_witness(
            witness, observation_cutoff_ns=five.calendar_owner.month_schedule(month)["end_ns"],
        )
    result = _decide(calendar, products)
    h1 = result["targets"]["H1"]["decision"]
    assert h1["references"]["prior"]["passes"]
    assert not h1["references"]["persistence"]["passes"]
    assert h1["references"]["persistence"]["months_won_both_proper_scores"] == []
    assert result["passes_by_timeframe"] == {tf: tf != "H1" for tf in five.TIMEFRAMES}


@pytest.mark.parametrize(("failure", "reason"), [
    ("missing_month", "EXACT_FIVE_MONTH_PRODUCTS"),
    ("stale_hash", "AUTHENTIC_MONTH_PRODUCT"),
    ("wrong_month", "EXACT_MONTH_BINDING"),
    ("wrong_cutoff_axis", "WITNESS_ELIGIBLE_AXIS"),
    ("wrong_source_order", "CROSS_MONTH_ORDER:source_rows"),
    ("wrong_score", "EXACT_MONTH_SCORE_REPLAY"),
    ("wrong_origin_counts", "WITNESS_ORIGIN_STATE_SUPPORT"),
    ("wrong_publication_hash", "PUBLICATION_EVIDENCE"),
])
def test_bad_month_products_do_not_reach_the_decision(failure, reason):
    calendar = _calendar()
    products = {month: _month(calendar, i) for i, month in enumerate(MONTHS)}
    february = products["2026-02"]
    hashes = None
    if failure == "missing_month":
        del products["2026-02"]
    elif failure == "stale_hash":
        hashes = {key: canonical_json_sha256(product) for key, product in products.items()}
        hashes["2026-02"] = "e" * 64
    elif failure == "wrong_month":
        february["month"] = "2026-01"
    elif failure == "wrong_cutoff_axis":
        february["rank_witness"]["issue_ns"][0] = products["2026-01"]["rank_witness"]["issue_ns"][0]
    elif failure == "wrong_source_order":
        february["rank_witness"]["source_rows"] = list(range(february["coverage"]["issued_slots"]))
    elif failure == "wrong_score":
        february["score"]["targets"]["H4"]["arms"]["candidate"]["side"]["NLL"] += 0.1
    elif failure == "wrong_origin_counts":
        origin = february["coverage"]["issued_origin_states"]["M15"]
        origin["UNKNOWN"] -= 1
        origin["QUIET"] += 1
    else:
        february["issued_receipt_sha256"] = None
    with pytest.raises(ValueError, match=reason):
        _decide(calendar, products, hashes=hashes)


def test_held_month_product_enters_aggregate_without_outcome_reload():
    from tests.test_native_m5_prospective_side_month_score_v1 import _case, _run

    issued, labels, receipt, calendar, coverage, _ = _case()
    product = _run(issued, receipt, calendar, coverage, loader=lambda _: labels)
    products = {month: _month(calendar, i, with_score=False) for i, month in enumerate(MONTHS)}
    products[product["month"]] = product
    result = _decide(calendar, products)

    for tf, target in product["score"]["targets"].items():
        assert all(result["targets"][tf][key] == value for key, value in target.items())
    assert result["coverage"]["issued_slots"] == len(issued["issue_ns"])
    assert result["monthly"][product["month"]]["product_sha256"] == canonical_json_sha256(product)
    assert not result["passes"]
