"""Paired H4 drift attribution for the single frozen Newton candidate."""

import numpy as np
from scipy.special import expit

from gx1.audit import native_m5_five_tf_probability_model_v1 as model
from gx1.audit import native_m5_h1_dynamic_linear_v1 as metrics


H4 = model.TIMEFRAMES.index("H4")
TICK_NS = model.links.targets.TICK_NS
H4_NS = model.links.LEADS["H4"] * model.clock.MINUTE_NS
METRICS = ("NLL", "Brier")


def _require(ok, key):
    if not ok:
        raise ValueError("H4_TRANSFER_" + key)


def _score_units(group, gain):
    _, idx, n = np.unique(group, return_inverse=True, return_counts=True)
    sums = np.bincount(idx, weights=gain)
    return {"units": len(n), "max_known_rows_per_unit": int(n.max()),
            "mean_gain_equal_unit": float((sums / n).mean()),
            "candidate_wins": int((sums > 0).sum()), "ties": int((sums == 0).sum()),
            "reference_wins": int((sums < 0).sum())}


def _period(arrays, rows, table, archive):
    mask = metrics._masks({key: arrays[key][:, H4] for key in metrics._LABELS}, rows)
    side, up = mask[2:]
    _require(metrics._support(mask, slice(None)) == archive["support"] and side.any(), "MATCHED_H4_SCOPE")
    take = rows[side]
    current = np.column_stack([metrics._current_state({
        key: arrays[key][take, i] for key in metrics._LABELS if key.startswith("current_")
    }) for i in range(len(model.TIMEFRAMES))])
    codes = np.ravel_multi_index(current.T, model.CODE_SHAPE)
    n_code = len(model.TRUTH_TABLE)
    actual = up[side]
    counts = np.bincount(codes, minlength=n_code)
    wins = np.bincount(codes[actual], minlength=n_code)
    outcomes = np.where(actual, -1, 1)
    vectors = {"candidate": table["side_by_code"][codes], "persistence": table["side_persistence"][current[:, H4]],
               "prior": np.full(len(take), table["side_prior"])}
    losses = {}
    for key, z in vectors.items():
        losses[key] = {"NLL": np.logaddexp(0.0, outcomes * z), "Brier": (expit(z) - actual) ** 2}
        for name, values in losses[key].items():
            original = archive["arms"][key]["side"]
            _require(len(values) == original["known"] and np.isclose(values.sum(), original[name + "_sum"],
                     rtol=1e-12, atol=1e-12), "MATCHED_ARCHIVED_LOSS:" + key + ":" + name)
    issue = arrays["issue_ns"][take]
    endpoint = issue + H4_NS
    fixed_h4_unit = issue // H4_NS
    week = (issue - 4 * model.clock.DAY_NS) // (7 * model.clock.DAY_NS)
    episode = np.cumsum(np.r_[True, (issue[1:] - issue[:-1] != TICK_NS) | (actual[1:] != actual[:-1])])
    totals, group_sum, units = {}, {}, {}
    for name in METRICS:
        gain = losses["persistence"][name] - losses["candidate"][name]
        totals[name] = float(gain.mean())
        group_sum[name] = np.bincount(codes, weights=gain, minlength=n_code)
        units[name] = {"four_hour_UTC_issuance_block": _score_units(fixed_h4_unit, gain),
                       "UTC_week": _score_units(week, gain),
                       "contiguous_known_side_M5_run": _score_units(episode, gain)}
    summary = {"scope": archive["support"], "known_side_rows": len(take), "known_side_UP": int(actual.sum()),
               "distinct_mature_M5_endpoints": len(np.unique(endpoint)), "observed_state_codes": int((counts > 0).sum()),
               "candidate_minus_persistence_gain": totals, "dependence_sensitivity": units}
    return counts, wins, group_sum, summary


def _decompose(left, right):
    n0, k0, totals0, s0 = left
    n1, k1, totals1, s1 = right
    w0, w1 = n0 / n0.sum(), n1 / n1.sum()
    shared = (n0 > 0) & (n1 > 0)
    old_only, later_only = (n0 > 0) & ~shared, (n1 > 0) & ~shared
    report = {"shared_codes": int(shared.sum()), "old_only_codes": int(old_only.sum()),
              "later_only_codes": int(later_only.sum()), "shared_old_rows": int(n0[shared].sum()),
              "shared_later_rows": int(n1[shared].sum()), "old_only_rows": int(n0[old_only].sum()),
              "later_only_rows": int(n1[later_only].sum()),
              "shared_old_UP_fraction": float(k0[shared].sum() / n0[shared].sum()) if shared.any() else None,
              "shared_later_UP_fraction": float(k1[shared].sum() / n1[shared].sum()) if shared.any() else None}
    for name in METRICS:
        g0, g1 = totals0[name][shared] / n0[shared], totals1[name][shared] / n1[shared]
        state_mix = float(np.dot(w1[shared] - w0[shared], (g0 + g1) / 2.0))
        outcome_mix = float(np.dot((w1[shared] + w0[shared]) / 2.0, g1 - g0))
        disjoint_later = float(totals1[name][later_only].sum() / n1.sum())
        disjoint_old = -float(totals0[name][old_only].sum() / n0.sum())
        observed = s1["candidate_minus_persistence_gain"][name] - s0["candidate_minus_persistence_gain"][name]
        _require(np.isclose(state_mix + outcome_mix + disjoint_later + disjoint_old, observed,
                            rtol=1e-12, atol=1e-12), "EXACT_DRIFT_DECOMPOSITION:" + name)
        report[name] = {"observed_gain_change": observed, "shared_composition": state_mix,
                        "shared_conditional_outcome": outcome_mix, "disjoint_later": disjoint_later,
                        "disjoint_older": disjoint_old}
    return report


def _issue_axis(a):
    issue = a["issue_ns"]
    _require(issue.ndim == 1 and issue.dtype == np.int64 and len(issue) > 0
             and np.all(issue % TICK_NS == 0) and np.all(issue[1:] > issue[:-1]), "EXACT_M5_ISSUE_AXIS")
    for key in metrics._LABELS:
        _require(a[key].shape == (len(issue), len(model.TIMEFRAMES)) and a[key].dtype == np.bool_, "ARRAYS:" + key)
    return issue


def review_h4(older_arrays, later_arrays, fit_result, later_result):
    """Apply both fixed forecasts and exactly partition their matched-score change."""
    table = model.frozen_later_tables(fit_result)["H4"]
    frozen = fit_result["scores"]["folds"][model.FROZEN_FOLD]
    former = frozen["targets"]["H4"]
    score = later_result["scores"]
    later_h4 = score["targets"]["H4"]
    _require(later_result["test_data_used"] is score["test_data_used"] is False and score["fit_calls"] == 0
             and score["frozen_fit_fold"] == model.FROZEN_FOLD
             and score["frozen_fit_end_exclusive_ns"] == frozen["fit_end_exclusive_ns"]
             and score["common_monthly_maturity_purge_minutes"] == model.links.PURGE_NS // model.clock.MINUTE_NS
             and set(later_h4["monthly"]) == set(model.LATER_MONTHS), "MATCHED_FROZEN_FIT")
    old_issue, issue = _issue_axis(older_arrays), _issue_axis(later_arrays)
    old_rows = np.flatnonzero((old_issue >= frozen["score_start_ns"]) & (old_issue < frozen["score_end_exclusive_ns"]))
    month = issue.astype("datetime64[ns]").astype("datetime64[M]")
    cutoff = (month + np.timedelta64(1, "M")).astype("datetime64[ns]").astype(np.int64)
    mature = issue + model.links.PURGE_NS < cutoff
    _require(len(old_rows) == frozen["score_rows"] and score["date_start_ns"] <= issue[0] <= issue[-1] < score["date_end_exclusive_ns"]
             and later_arrays["score_mature"].dtype == np.bool_ and np.array_equal(mature, later_arrays["score_mature"])
             and len(issue) == score["input_rows"] and int(mature.sum()) == score["score_rows"], "MATCHED_SCORE_CLOCKS")
    old = _period(older_arrays, old_rows, table, {"support": former["score_support"], "arms": former["arms"]})
    late = _period(later_arrays, np.flatnonzero(mature), table, later_h4["pooled"])
    monthly = {}
    for name in model.LATER_MONTHS:
        result = _period(later_arrays, np.flatnonzero(mature & (month == np.datetime64(name, "M"))),
                         table, later_h4["monthly"][name])
        monthly[name] = {"paired": result[3], "change_from_2025": _decompose(old, result)}
    _require(sum(one["paired"]["known_side_rows"] for one in monthly.values()) == late[3]["known_side_rows"],
             "EXACT_MONTHLY_SUPPORT")
    return {"schema_version": "gx1_h4_frozen_transfer_review_v1", "fit_calls": 0, "test_data_used": False,
            "scope": "Same H4 at +240 minutes, same frozen through-2024 candidate and persistence, exact five-state code",
            "dependence_scope": "Descriptive aggregation only; contiguous runs require adjacent observed M5 closes and the same known future side.",
            "2025": old[3], "2026-01_through_05": late[3], "later_change_from_2025": _decompose(old, late),
            "monthly": monthly}
