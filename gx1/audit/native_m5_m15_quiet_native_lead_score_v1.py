"""Replace the archived all-lead M15 QUIET forecast at +15 on a matched score axis."""

import math

import numpy as np

from gx1.audit import native_m5_m15_quiet_offset_score_v1 as quiet


NATIVE_MINUTES = str(quiet.NATIVE_LEAD)
ARCHIVE_ARMS = (*quiet.FIXED, "all_288")
SUMS = ("NLL_sum", "Brier_sum", "probability_sum")
MEANS = ("NLL", "Brier", "mean_probability")
RANK_FIELDS = (*quiet.RANK, "confusion_true_by_prediction_with_unresolved")
MODES = ("UP", "DOWN", "UNKNOWN")


def _need(ok, detail):
    if not ok:
        raise ValueError("M15_QUIET_NATIVE_LEAD_SCORE_" + detail)


def _matching_fields(actual, archived, fields):
    return all(quiet._same_sum(actual[field], archived[field]) for field in fields)


def _rank_scope(logits, known, positive, selected, archived, name):
    masked = known[selected]
    predictions = {key: values[selected] for key, values in logits.items()}
    ranked = quiet.score._rank_report(predictions, masked, positive[selected])
    arms = ranked["arms"]
    for arm, values in predictions.items():
        total = float(quiet._probability(values[masked]).sum()) if masked.any() else None
        arms[arm]["probability_sum"] = total
        arms[arm]["mean_probability"] = total / int(masked.sum()) if total is not None else None
    _need(ranked["support"] == archived["support"], "ARCHIVED_NATIVE_SUPPORT:" + name)
    for arm in ARCHIVE_ARMS:
        expected = archived["full_lead"] if arm == "all_288" else archived["references"][arm]
        actual = arms[arm]
        _need(_matching_fields(actual, expected, (*SUMS, *MEANS))
              and all(actual[field] == expected[field] for field in RANK_FIELDS),
              "ARCHIVED_NATIVE_ARM:" + name + ":" + arm)
    return {"support": ranked["support"], "full_lead": arms["split"],
            "references": {key: arms[key] for key in ARCHIVE_ARMS}}, (
                1 + len(ARCHIVE_ARMS) * (len(SUMS) + len(MEANS) + len(RANK_FIELDS))
            )


def _archived_totals(known, active, archived):
    leads = archived["full_lead_by_lead_minutes"]
    expected_leads = tuple(str(lead) for lead in quiet.HORIZONS)
    _need(set(leads) == set(expected_leads), "EXACT_ARCHIVED_288_LEADS")
    counts = np.count_nonzero(known, axis=0)
    positives = np.count_nonzero(known & ~active, axis=0)
    count, positive = int(counts.sum()), int(positives.sum())
    pooled_support = quiet.score._support(len(known) * len(counts), count, positive)
    _need(pooled_support == archived["scores"]["pooled"]["support"], "ARCHIVED_POOLED_SUPPORT")
    other_sums = [[] for _ in SUMS]
    native_sums = None
    for i, lead in enumerate(expected_leads):
        item = leads[lead]
        support = quiet.score._support(len(known), int(counts[i]), int(positives[i]))
        _need(support == item["support"], "ARCHIVED_LEAD_SUPPORT:" + lead)
        proper = item["full_lead"]
        for total_key, mean_key in zip(SUMS, MEANS):
            total = proper[total_key]
            _need((total is None and proper[mean_key] is None) if not counts[i] else
                  (type(total) in (int, float) and math.isfinite(total) and total >= 0
                   and type(proper[mean_key]) in (int, float)
                   and quiet._same_sum(total / counts[i], proper[mean_key])),
                  "ARCHIVED_LEAD_PROPER:" + lead + ":" + total_key)
        values = [proper[field] or 0.0 for field in SUMS]
        if lead == NATIVE_MINUTES:
            native_sums = values
        else:
            for totals, value in zip(other_sums, values):
                totals.append(value)
    others = [math.fsum(values) for values in other_sums]
    total = [math.fsum((amount, native)) for amount, native in zip(others, native_sums)]
    pooled = archived["scores"]["pooled"]["full_lead"]
    combined = quiet._proper_report(count, positive, len(known) * len(counts), (total,), ("all_288",))
    _need(_matching_fields(combined["arms"]["all_288"], pooled, (*SUMS, *MEANS)), "ARCHIVED_POOLED_ARM")
    other_count = count - int(counts[quiet.NATIVE])
    other_positive = positive - int(positives[quiet.NATIVE])
    other_rows = len(known) * (len(counts) - 1)
    retained = quiet._proper_report(other_count, other_positive, other_rows, (others,), ("all_288",))
    checks = 1 + len(counts) * (1 + len(SUMS)) + len(SUMS) + len(MEANS)
    return pooled_support, retained, others, checks


def compare(labels, reference, anchor_eta, full_eta, short_eta, archived):
    """Replay saved +15 baselines and splice only the new +15 score into the frozen 287."""
    zero = np.zeros(len(quiet.HORIZONS), dtype=np.float64)
    issue, tables, _ = quiet._inputs(labels, reference, anchor_eta, {arm: zero for arm in quiet.OFFSET_ARMS})
    _need(all(isinstance(eta, np.ndarray) and eta.shape == issue.shape and eta.dtype == np.float64
              and np.isfinite(eta).all() for eta in (full_eta, short_eta)), "EXACT_RESIDUAL_AXES")
    known = labels["state_activity_known"][:, quiet.TF_INDEX]
    active = labels["state_activity"][:, quiet.TF_INDEX]
    _need(not np.any(active & ~known)
          and not np.any(known & (labels["endpoint_source_rows"] <= labels["source_rows"][:, None])),
          "EXACT_QUIET_ACTIVITY_SUPPORT")
    states = quiet.score.prior.own_state(labels, quiet.TF_INDEX)
    prefix, own = (table[quiet.TF_INDEX, ..., quiet.NATIVE] for table in tables)
    own = own[states]
    logits = {"prefix_prior": np.full(len(issue), prefix), "own_state": own,
              "native": own + anchor_eta, "all_288": own + full_eta, "split": own + short_eta}
    _need(all(np.isfinite(values).all() for values in logits.values()), "FINITE_NATIVE_LOGITS")

    support, retained, other_sums, checks = _archived_totals(known, active, archived)
    mode = labels["current_direction_known"][:, quiet.TF_INDEX]
    up = labels["current_up"][:, quiet.TF_INDEX]
    selections = (("native_query", slice(None)), *(
        (f"native_{name}", mask) for name, mask in zip(MODES, (mode & up, mode & ~up, ~mode))
    ))
    scores = {}
    for name, selected in selections:
        scores[name], replayed = _rank_scope(logits, known[:, quiet.NATIVE], ~active[:, quiet.NATIVE],
                                             selected, archived["scores"][name], name)
        checks += replayed
    native = scores["native_query"]
    old_native = archived["full_lead_by_lead_minutes"][NATIVE_MINUTES]
    _need(_matching_fields(native["references"]["all_288"], old_native["full_lead"], (*SUMS, *MEANS)),
          "EXACT_NATIVE_RANK_AND_LEAD")
    checks += len(SUMS) + len(MEANS)

    split_sums = [math.fsum((old, native["full_lead"][field] or 0.0)) for old, field in zip(other_sums, SUMS)]
    pooled = quiet._proper_report(support["known_count"], support["positive_count"],
                                  len(issue) * len(quiet.HORIZONS), (split_sums,), ("split",))
    frozen_pool = archived["scores"]["pooled"]
    split, incumbent = pooled["arms"]["split"], frozen_pool["full_lead"]
    scores["pooled"] = {"support": support, "full_lead": split,
                        "references": {**frozen_pool["references"], "all_288": incumbent}}
    gain = {key: incumbent[key] - split[key] if split[key] is not None else None for key in quiet.PROPER}
    frozen_287 = {"support": retained["support"], "all_288": retained["arms"]["all_288"],
                  "split_minus_all_288": {key: 0.0 if retained["support"]["known_count"] else None for key in SUMS}}
    return {"scores": scores, "archive_checks": checks, "frozen_287": frozen_287, "pooled_gain_vs_all_288": gain}
