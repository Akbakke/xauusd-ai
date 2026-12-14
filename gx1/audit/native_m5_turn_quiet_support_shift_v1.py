"""Decompose observed full-day outcome-rate drift on archived support counts."""

import numpy as np

from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score


SOURCE = "gx1/audit/native_m5_turn_quiet_support_shift_v1.py"
SCHEMA = "gx1_native_m5_turn_quiet_support_shift_v1"
TIMEFRAMES = score.TIMEFRAMES
STATE_AXIS = score.prior.STATE_AXIS
HORIZONS = score.HORIZONS
SHAPE = (len(TIMEFRAMES), len(STATE_AXIS), len(HORIZONS))
HEADS = ("first_turn", "QUIET")


def _need(ok, field):
    if not ok:
        raise ValueError("TURN_QUIET_SUPPORT_SHIFT_" + field)


def _counts(known, positive):
    _need(all(isinstance(a, np.ndarray) and a.dtype == np.int64 and a.shape == SHAPE for a in (known, positive))
          and np.all((positive >= 0) & (known >= positive)), "EXACT_BINOMIAL_COUNT_ARRAYS")
    return {"known": known, "positive": positive}


def prefix_counts(reference):
    """Convert discrete prefix risk counts into cumulative score support."""
    _need(tuple(reference["timeframes"]) == TIMEFRAMES and tuple(reference["state_axis"]) == STATE_AXIS
          and tuple(reference["horizons_minutes"]) == HORIZONS, "EXACT_PREFIX_AXES")

    def head(name):
        table = reference[name]["by_state"]
        return _counts(np.asarray(table["known_counts"]), np.asarray(table["positive_counts"]))

    hazard = head("turn_hazard")
    risk, event = hazard["known"], hazard["positive"]
    _need(np.all(risk[..., 1:] <= risk[..., :-1] - event[..., :-1]), "EXACT_CENSORED_RISK_SETS")
    positives = np.cumsum(event, axis=-1, dtype=np.int64)
    # Events at this lead are already at risk in this bin. An earlier
    # event remains a known positive even beyond its own last at-risk bin.
    return {"first_turn": _counts(risk + (positives - event), positives), "QUIET": head("quiet")}


def _support_value(support, field):
    value = support[field]
    _need(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
          and 0 <= value <= np.iinfo(np.int64).max, "EXACT_ARCHIVED_SUPPORT_COUNT")
    return value


def _support_pair(support):
    return _support_value(support, "known_count"), _support_value(support, "positive_count")


def attribution_counts(report):
    """Recover the archived per-NOW-state count cubes; cross-check published totals."""
    _need(tuple(report["state_axis"]) == STATE_AXIS and set(report["timeframes"]) == set(TIMEFRAMES),
          "EXACT_ARCHIVED_ATTRIBUTION_AXES")
    result = {}
    for head in HEADS:
        known = np.empty(SHAPE, dtype=np.int64)
        positive = np.empty_like(known)
        for j, tf in enumerate(TIMEFRAMES):
            timeframe = report["timeframes"][tf]
            source = timeframe[head]
            native = score.NATIVE_LEADS[tf]
            _need(timeframe["native_query_minutes"] == native
                  and set(source["by_lead_minutes"]) == {str(h) for h in HORIZONS}, "EXACT_ARCHIVED_LEADS")
            for k, lead in enumerate(HORIZONS):
                cell = source["by_lead_minutes"][str(lead)]
                by_state = cell["support_by_now_state"]
                _need(set(by_state) == set(STATE_AXIS), "EXACT_ARCHIVED_NOW_STATES")
                for s, state in enumerate(STATE_AXIS):
                    known[j, s, k], positive[j, s, k] = _support_pair(by_state[state])
                total = (int(known[j, :, k].sum()), int(positive[j, :, k].sum()))
                _need(total == _support_pair(cell["support"]), "EXACT_ARCHIVED_LEAD_TOTAL")
                if lead == native:
                    _need(total == _support_pair(source["native_query"]["support"]), "EXACT_ARCHIVED_NATIVE_TOTAL")
            _need((int(known[j].sum()), int(positive[j].sum())) == _support_pair(source["pooled"]["support"]),
                  "EXACT_ARCHIVED_POOLED_TOTAL")
        result[head] = _counts(known, positive)
    return result


def _population(known, positive):
    n, p = int(known.sum()), int(positive.sum())
    return {"known_count": n, "positive_count": p, "rate": p / n if n else None}


def _part(known, positive, population, select):
    n, p, whole = int(known[select].sum()), int(positive[select].sum()), population["known_count"]
    return {"cells": int(select.sum()), "known_count": n, "positive_count": p,
            "weight": n / whole if whole else None,
            "rate_contribution": p / whole if whole else None}


def _compare(train_n, train_y, later_n, later_y):
    train, later = _population(train_n, train_y), _population(later_n, later_y)
    train_supported, later_supported = train_n > 0, later_n > 0
    common = train_supported & later_supported
    train_only = _part(train_n, train_y, train, train_supported & ~later_supported)
    later_only = _part(later_n, later_y, later, later_supported & ~train_supported)
    result = {
        "train": train, "later": later,
        "common_support": {"cells": int(common.sum()), "train": _part(train_n, train_y, train, common),
                           "later": _part(later_n, later_y, later, common)},
        "train_only_support": train_only, "later_only_support": later_only,
        "rate_change": None, "composition": None, "conditional": None, "unmatched": None,
    }
    if train["rate"] is None or later["rate"] is None:
        return result
    train_weight = train_n[common] / train["known_count"]
    later_weight = later_n[common] / later["known_count"]
    train_rate = train_y[common] / train_n[common]
    later_rate = later_y[common] / later_n[common]
    composition = float(np.sum((later_weight - train_weight) * (later_rate + train_rate) * 0.5))
    conditional = float(np.sum((later_weight + train_weight) * (later_rate - train_rate) * 0.5))
    unmatched = later_only["rate_contribution"] - train_only["rate_contribution"]
    change = later["rate"] - train["rate"]
    _need(abs(change - (composition + conditional + unmatched)) <= 32 * np.finfo(np.float64).eps,
          "EXACT_RATE_SHIFT_RECONSTRUCTION")
    return {**result, "rate_change": change, "composition": composition, "conditional": conditional,
            "unmatched": unmatched}


def compare_counts(prefix, later):
    """Compare whole observed support; use unrenormalized period weights in shared cells."""
    _need(set(prefix) == set(later) == set(HEADS), "EXACT_TARGET_HEADS")
    cubes = {}
    for head in HEADS:
        train_counts, later_counts = (_counts(**period[head]) for period in (prefix, later))
        cubes[head] = (train_counts["known"], train_counts["positive"], later_counts["known"], later_counts["positive"])

    result = {}
    for j, tf in enumerate(TIMEFRAMES):
        native = score.NATIVE_LEADS[tf]
        k = HORIZONS.index(native)
        result[tf] = {"native_query_minutes": native}
        for head, counts in cubes.items():
            tf_counts = tuple(a[j] for a in counts)
            result[tf][head] = {"pooled": _compare(*tf_counts),
                                "native_query": _compare(*(a[:, k] for a in tf_counts))}
    return {"timeframes": result}


def analyze(reference, months):
    """Compare each frozen score month and later pooled counts to the same fit prefix."""
    _need(bool(months), "NONEMPTY_ARCHIVED_MONTHS")
    prefix = prefix_counts(reference)
    totals = {head: {field: np.zeros(SHAPE, dtype=np.int64) for field in ("known", "positive")} for head in HEADS}
    reports = {}
    for month, report in sorted(months.items()):
        _need(report["month"] == month, "EXACT_ARCHIVED_MONTH")
        counts = attribution_counts(report)
        for head, fields in counts.items():
            for field, values in fields.items():
                totals[head][field] += values
        reports[month] = compare_counts(prefix, counts)
    return {"schema_version": SCHEMA, "state_axis": list(STATE_AXIS), "horizons_minutes": list(HORIZONS),
            "weighting": "Each period's share of all known counts over NOW states and respective leads.",
            "months": reports, "pooled": compare_counts(prefix, totals)}
