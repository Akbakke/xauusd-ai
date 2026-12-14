"""Apply the registered M15 first-turn decision to five mature month reports."""

from math import fsum, isfinite

import numpy as np

from gx1.audit import native_m5_prospective_issue_receipt_v1 as receipts
from gx1.audit import native_m5_prospective_month_score_v1 as monthly
from gx1.audit import native_m5_prospective_turn_score_v1 as turn
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256


ARMS = turn.score.ARMS
REFERENCES = ARMS[:-1]
STARTS = (("DOWN", False), ("UP", True))
PROPER = ("NLL", "Brier")
RANK = ("AUC", "positive_AP", "negative_AP")
SUPPORT = ("known_count", "unknown_count", "positive_count", "negative_count")
FULL_SUPPORT = (*SUPPORT, "unknown_issue_mode_count", "right_censored_count")
WITNESS = {"issue_ns", "source_rows", "start_up", "hit", "logits", "event_ids", "event_ns"}
COVERAGE = ("scheduled_slots", "maturity_excluded_slots", "eligible_slots", "issued_slots", "issued_unknown_start")
LEAD_NS = turn.score.LEADS_NS[turn.NATIVE_INDEX]
TICK_NS = turn.targets.TICK_NS


def _need(ok, field):
    if not ok:
        raise ValueError("M15_PROSPECTIVE_FIVE_MONTH_" + field)


def _natural(value):
    return type(value) is int and value >= 0


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _coverage(report, month):
    scope = report["coverage"]
    _need(isinstance(scope, dict) and set(scope) == {*COVERAGE, "missing_by_reason"}
          and all(_natural(scope[k]) for k in COVERAGE), "COVERAGE_FIELDS")
    missing = scope["missing_by_reason"]
    _need(isinstance(missing, dict) and set(missing) == set(monthly.MISSING_REASONS)
          and all(_natural(v) for v in missing.values()), "MISSING_COUNTS")
    schedule = monthly.month_schedule(month)
    _need(scope["scheduled_slots"] == len(schedule["scheduled_issue_ns"])
          and scope["eligible_slots"] == len(schedule["eligible_issue_ns"])
          and scope["scheduled_slots"] == scope["eligible_slots"] + scope["maturity_excluded_slots"]
          and scope["eligible_slots"] == scope["issued_slots"] + sum(missing.values())
          and scope["issued_unknown_start"] <= scope["issued_slots"], "MONTH_COVERAGE")
    return schedule, scope


def _support(report, keys):
    support = report["support"]
    _need(isinstance(support, dict) and set(support) == set(keys)
          and all(_natural(support[k]) for k in keys)
          and support["known_count"] == support["positive_count"] + support["negative_count"],
          "SCORE_SUPPORT")
    if keys == FULL_SUPPORT:
        _need(support["unknown_count"] == support["unknown_issue_mode_count"] + support["right_censored_count"],
              "CENSOR_SUPPORT")
    return support


def _read_witness(value, eligible):
    _need(isinstance(value, dict) and set(value) == WITNESS, "RANK_WITNESS_FIELDS")
    issue, rows, up, hit, event_ids, event_ns = (value[key] for key in
                                                ("issue_ns", "source_rows", "start_up", "hit", "event_ids", "event_ns"))
    n = len(issue) if isinstance(issue, list) else -1
    _need(all(isinstance(x, list) and len(x) == n for x in (rows, up, hit, event_ids, event_ns))
          and all(type(t) is int and 0 <= t <= np.iinfo(np.int64).max for t in (*issue, *rows))
          and all(type(b) is bool for b in (*up, *hit))
          and all(type(t) is int and -1 <= t <= np.iinfo(np.int64).max for t in event_ns), "RANK_WITNESS_HEADER")
    _need(all(isinstance(e, str) and e.isascii() and len(e) <= 64 and "\0" not in e for e in event_ids),
          "RANK_EVENT_IDENTITIES")
    logits = value["logits"]
    _need(isinstance(logits, dict) and set(logits) == set(ARMS)
          and all(isinstance(z, list) and len(z) == n and all(type(x) is float and isfinite(x) for x in z)
                  for z in logits.values()), "RANK_WITNESS_LOGITS")
    issue, rows, event_ns = (np.asarray(axis, np.int64) for axis in (issue, rows, event_ns))
    up, hit = np.asarray(up, np.bool_), np.asarray(hit, np.bool_)
    ids = np.asarray(event_ids, dtype="S64")
    _need(np.all(issue[1:] > issue[:-1]) and np.all(rows[1:] > rows[:-1]) and np.isin(issue, eligible).all(),
          "RANK_WITNESS_MONTH_AXIS")
    _need(np.array_equal(ids != b"", hit) and np.all(event_ns[~hit] == -1)
          and np.all(event_ns[hit] > issue[hit]) and np.all(event_ns[hit] <= issue[hit] + LEAD_NS)
          and np.all(event_ns[hit] % TICK_NS == 0), "EXACT_PLUS15_EVENTS")
    return {"issue_ns": issue, "source_rows": rows, "start_up": up, "hit": hit,
            "event_ns": event_ns, "event_ids": ids, "logits": {arm: np.asarray(logits[arm], np.float64) for arm in ARMS}}


def _ranked(logits, hit):
    return turn.score._rank_report(logits, np.ones(hit.shape, np.bool_), hit)


def _attach_events(native, witness):
    hit = witness["hit"]
    events = turn.score.existing._Events(witness["issue_ns"], hit, witness["event_ns"], witness["event_ids"])
    turn._attach_event_capture(native, events, hit, ~hit, witness["logits"])


def _ranked_by_start(witness):
    up = witness["start_up"]
    return {side: _ranked({arm: z[up == start] for arm, z in witness["logits"].items()},
                          witness["hit"][up == start]) for side, start in STARTS}


def _verify_rank(saved, replayed, keys):
    support = _support(saved, keys)
    _need(all(support[k] == replayed["support"][k] for k in ("known_count", "positive_count", "negative_count"))
          and set(saved["arms"]) == set(ARMS), "RANK_WITNESS_SUPPORT")
    for arm in ARMS:
        a, b = saved["arms"][arm], replayed["arms"][arm]
        _need(all((a[k] is b[k] is None) or (_finite(a[k]) and _finite(b[k])
                  and np.isclose(a[k], b[k], rtol=1e-12, atol=1e-12))
                  for k in (*RANK, "NLL_sum", "Brier_sum", *PROPER)), "RANK_WITNESS_SCORE")


def _month_scores(report, schedule, scope):
    score, packed = report["score"], report["rank_witness"]
    if not scope["issued_slots"]:
        _need(score is None and packed is None, "EMPTY_MONTH_WITHOUT_SCORE")
        return None
    _need(isinstance(score, dict) and isinstance(packed, dict), "EXACT_MONTH_SCORE")
    full, native = score["pooled"], score["native_query"]
    full_support = _support(full, FULL_SUPPORT)
    support = _support(native, FULL_SUPPORT)
    _need(sum(support[k] for k in ("known_count", "unknown_count")) == scope["issued_slots"]
          and support["unknown_issue_mode_count"] == scope["issued_unknown_start"]
          and full_support["known_count"] + full_support["unknown_count"] == scope["issued_slots"] * len(turn.score.HORIZONS)
          and full_support["unknown_issue_mode_count"] == scope["issued_unknown_start"] * len(turn.score.HORIZONS)
          and set(native["by_issue_mode"]) == {side for side, _ in STARTS}
          and set(full["arms"]) == set(ARMS), "EXACT_MONTH_SUPPORT")

    proper = _pooled_proper([full])["arms"]
    _need(all(full["arms"][arm][key] == proper[arm][key] for arm in ARMS for key in PROPER),
          "EXACT_MONTH_PROPER_MEANS")
    witness = _read_witness(packed, schedule["eligible_issue_ns"])
    replay = _ranked(witness["logits"], witness["hit"])
    _verify_rank(native, replay, FULL_SUPPORT)
    _attach_events(replay, witness)
    _need(native["event_universe"] == replay["event_universe"]
          and all(native["arms"][arm]["event_capture"] == replay["arms"][arm]["event_capture"] for arm in ARMS),
          "EXACT_MONTH_EVENT_CAPTURE")
    for side, replayed in _ranked_by_start(witness).items():
        _verify_rank(native["by_issue_mode"][side], replayed, SUPPORT)
    _need(sum(group["support"]["unknown_count"] for group in native["by_issue_mode"].values())
          == support["right_censored_count"], "START_CENSOR_SUPPORT")
    return witness


def _sum_support(reports, keys):
    return {key: sum(report["support"][key] for report in reports) for key in keys}


def _pooled_proper(reports):
    support = _sum_support(reports, FULL_SUPPORT)
    totals = {}
    for arm in ARMS:
        mass = []
        for metric in PROPER:
            values = [(group["support"]["known_count"], group["arms"][arm][metric + "_sum"]) for group in reports]
            _need(all((not n and value is None) or (n > 0 and _finite(value) and value >= 0)
                      for n, value in values), "MONTH_PROPER_SUMS")
            mass.append(fsum(value for n, value in values if n))
        totals[arm] = turn.score._proper(support["known_count"], *mass)
    return {"support": support, "arms": totals}


def _pooled_query(reports, witnesses):
    def vector(key, dtype):
        return np.concatenate([w[key] for w in witnesses]) if witnesses else np.empty(0, dtype)

    joined = {"issue_ns": vector("issue_ns", np.int64), "start_up": vector("start_up", np.bool_),
              "hit": vector("hit", np.bool_), "event_ns": vector("event_ns", np.int64),
              "event_ids": vector("event_ids", "S64"),
              "logits": {arm: np.concatenate([w["logits"][arm] for w in witnesses]) if witnesses
                         else np.empty(0, np.float64) for arm in ARMS}}
    native = _ranked(joined["logits"], joined["hit"])
    native["support"] = _sum_support(reports, FULL_SUPPORT)
    native["by_issue_mode"] = _ranked_by_start(joined)
    for side, group in native["by_issue_mode"].items():
        group["support"] = _sum_support([r["by_issue_mode"][side] for r in reports], SUPPORT)
    _attach_events(native, joined)
    return native


def _beats(group, ref, lower, higher=()):
    candidate, reference = (group["arms"][arm] for arm in ("candidate", ref))
    return (all(_finite(candidate[k]) and _finite(reference[k]) and candidate[k] < reference[k] for k in lower)
            and all(_finite(candidate[k]) and _finite(reference[k]) and candidate[k] > reference[k] for k in higher))


def _passes(full, native, ref):
    return _beats(full, ref, PROPER) and all(
        _beats(group, ref, PROPER, RANK)
        for group in (native, *(native["by_issue_mode"][side] for side, _ in STARTS))
    )


def decide(calendar, months, *, expected_calendar_sha256, expected_month_sha256):
    """Evaluate the registered numeric rule from authenticated monthly products.

    Expected month digests must be supplied by the admitted aggregate plan,
    bound to the calendar and each month terminal. This function neither opens
    a target nor authorizes execution, source access or economic decisions.
    """
    monthly._verify_calendar(calendar, expected_calendar_sha256)
    sequence = calendar["months"]
    _need(isinstance(months, dict) and isinstance(expected_month_sha256, dict)
          and set(months) == set(expected_month_sha256) == set(sequence), "EXACT_FIVE_MONTH_PRODUCTS")
    coverages, scores, witnesses = {}, {}, []
    for month in sequence:
        report = months[month]
        expected = expected_month_sha256[month]
        _need(isinstance(report, dict) and receipts._sha256(expected) and canonical_json_sha256(report) == expected,
              "AUTHENTIC_MONTH_PRODUCT")
        _need(report["month"] == month and report["calendar_sha256"] == expected_calendar_sha256, "EXACT_MONTH_BINDING")
        schedule, coverage = _coverage(report, month)
        coverages[month] = coverage
        witness = _month_scores(report, schedule, coverage)
        if witness is not None:
            scores[month] = report["score"]
            witnesses.append(witness)

    full = _pooled_proper([score["pooled"] for score in scores.values()])
    native = _pooled_query([score["native_query"] for score in scores.values()], witnesses)
    refs = {}
    for ref in REFERENCES:
        won = [m for m in sequence if m in scores and _passes(scores[m]["pooled"], scores[m]["native_query"], ref)]
        pooled_pass = _passes(full, native, ref)
        refs[ref] = {"pooled_pass": pooled_pass, "months_passed": won, "passes": pooled_pass and len(won) >= 3}
    coverage = {key: sum(scope[key] for scope in coverages.values()) for key in COVERAGE}
    coverage["missing_by_reason"] = {reason: sum(scope["missing_by_reason"][reason] for scope in coverages.values())
                                    for reason in monthly.MISSING_REASONS}
    return {"calendar_sha256": expected_calendar_sha256, "coverage": coverage, "monthly_coverage": coverages,
            "pooled": {"all_horizons": full, "native_query": native}, "references": refs,
            "passes": all(ref["passes"] for ref in refs.values())}
