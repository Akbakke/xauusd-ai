import json

import numpy as np
import pytest

from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score
from gx1.audit import native_m5_turn_quiet_support_shift_v1 as shift


def _reference(risk=None, event=None, quiet_n=None, quiet_y=None):
    def head(known, positive):
        return {"by_state": {"known_counts": np.zeros(shift.SHAPE, dtype=np.int64) if known is None else known,
                             "positive_counts": np.zeros(shift.SHAPE, dtype=np.int64) if positive is None else positive}}
    return {"timeframes": shift.TIMEFRAMES, "state_axis": shift.STATE_AXIS, "horizons_minutes": shift.HORIZONS,
            "turn_hazard": head(risk, event), "quiet": head(quiet_n, quiet_y)}


def test_prefix_conversion_reproduces_early_events_and_right_censoring():
    tick = score.prior.TICK_NS
    issue = tick * np.arange(100, 104, dtype=np.int64)
    mode = np.ones(4, dtype=bool)
    observed = np.array([True, True, False, False])
    through = issue + tick * np.array([1, 3, 2, 0], dtype=np.int64)
    event_time = np.where(observed, through, -1)
    states = np.full(4, 3, dtype=np.int8)
    at_risk, events = score.prior._risk_counts(issue, mode, through, observed, event_time, states)
    reference = _reference()
    hazard = reference["turn_hazard"]["by_state"]
    hazard["known_counts"][0] = at_risk
    hazard["positive_counts"][0] = events
    result = shift.prefix_counts(reference)
    known, hit = score._first_turn_known(issue[:, None], score.LEADS_NS, mode[:, None], observed[:, None],
                                         event_time[:, None], through[:, None])
    np.testing.assert_array_equal(result["first_turn"]["known"][0, 3], known.sum(axis=0))
    np.testing.assert_array_equal(result["first_turn"]["positive"][0, 3], (known & hit).sum(axis=0))
    np.testing.assert_array_equal(result["first_turn"]["known"][0, 3, :4], [3, 3, 2, 2])
    np.testing.assert_array_equal(result["first_turn"]["positive"][0, 3, :4], [1, 1, 2, 2])
    assert result["QUIET"]["known"].dtype == np.int64


def test_symmetric_shift_keeps_exclusive_support_in_whole_population_weights():
    prefix, later = (_counts() for _ in range(2))
    tf, lead = shift.TIMEFRAMES.index("M15"), shift.HORIZONS.index(15)
    prefix["QUIET"]["known"][tf, :4, lead] = [40, 20, 40, 0]
    prefix["QUIET"]["positive"][tf, :4, lead] = [20, 5, 8, 0]
    later["QUIET"]["known"][tf, :4, lead] = [20, 40, 0, 40]
    later["QUIET"]["positive"][tf, :4, lead] = [12, 20, 0, 24]
    reports = shift.compare_counts(prefix, later)["timeframes"]["M15"]["QUIET"]
    native = reports["native_query"]
    assert reports["pooled"] == native
    assert native["train"] == {"known_count": 100, "positive_count": 33, "rate": 0.33}
    assert native["later"] == {"known_count": 100, "positive_count": 56, "rate": 0.56}
    for term, expected in (("rate_change", 0.23), ("composition", -0.035), ("conditional", 0.105),
                           ("unmatched", 0.16)):
        assert native[term] == pytest.approx(expected)
    assert native["common_support"]["train"]["weight"] == native["common_support"]["later"]["weight"] == 0.6
    assert native["train_only_support"]["weight"] == native["later_only_support"]["weight"] == 0.4
    assert native["train_only_support"]["known_count"] == native["later_only_support"]["known_count"] == 40
    assert shift.compare_counts(_counts(), later)["timeframes"]["M15"]["QUIET"]["native_query"]["rate_change"] is None


def _counts():
    return {head: {field: np.zeros(shift.SHAPE, dtype=np.int64) for field in ("known", "positive")}
            for head in shift.HEADS}


def _archived_month(month, counts):
    def support(n, p):
        return {"known_count": int(n), "positive_count": int(p)}
    timeframes = {}
    for j, tf in enumerate(shift.TIMEFRAMES):
        native = score.NATIVE_LEADS[tf]
        timeframes[tf] = {"native_query_minutes": native}
        for head, arr in counts.items():
            n, p = arr["known"][j], arr["positive"][j]
            leaves = {str(lead): {"support": support(n[:, k].sum(), p[:, k].sum()),
                                  "support_by_now_state": {state: support(n[s, k], p[s, k])
                                                           for s, state in enumerate(shift.STATE_AXIS)}}
                      for k, lead in enumerate(shift.HORIZONS)}
            timeframes[tf][head] = {"pooled": {"support": support(n.sum(), p.sum())}, "by_lead_minutes": leaves,
                                   "native_query": leaves[str(native)]}
    return {"month": month, "state_axis": shift.STATE_AXIS, "timeframes": timeframes}


def test_pooled_counts_recompute_support_without_reweighting_months():
    first, second = (_counts() for _ in range(2))
    first["QUIET"]["known"][0, 0, :2] = [10, 20]
    first["QUIET"]["positive"][0, 0, :2] = [1, 2]
    second["QUIET"]["known"][0, 1, :2] = [60, 10]
    second["QUIET"]["positive"][0, 1, :2] = [12, 5]
    prefix = _counts()
    prefix["QUIET"]["known"][0, :2, :2] = 20
    prefix["QUIET"]["positive"][0, :2, :2] = 3
    ref = _reference(quiet_n=prefix["QUIET"]["known"], quiet_y=prefix["QUIET"]["positive"])
    months = {"2026-01": _archived_month("2026-01", first), "2026-02": _archived_month("2026-02", second)}
    result = shift.analyze(ref, months)
    json.dumps(result, allow_nan=False)
    get = lambda scope: scope["timeframes"]["M5"]["QUIET"]["pooled"]
    assert get(result["months"]["2026-01"])["later"]["rate"] == pytest.approx(0.1)
    assert get(result["months"]["2026-02"])["later"]["rate"] == pytest.approx(17 / 70)
    pooled = get(result["pooled"])
    assert pooled["later"] == {"known_count": 100, "positive_count": 20, "rate": 0.2}
    assert pooled["train_only_support"]["weight"] == 0
    assert pooled["later_only_support"]["weight"] == 0
    assert pooled["rate_change"] == pytest.approx(0.05)


def test_invalid_archive_masses_and_non_int64_counts_are_rejected():
    counts = _counts()
    report = _archived_month("2026-01", counts)
    report["timeframes"]["M5"]["first_turn"]["by_lead_minutes"]["5"]["support"]["known_count"] = 1
    with pytest.raises(ValueError, match="EXACT_ARCHIVED_LEAD_TOTAL"):
        shift.attribution_counts(report)
    counts["QUIET"]["known"] = counts["QUIET"]["known"].astype(np.int32)
    with pytest.raises(ValueError, match="EXACT_BINOMIAL_COUNT_ARRAYS"):
        shift.compare_counts(counts, _counts())
    impossible_risk = np.zeros(shift.SHAPE, dtype=np.int64)
    impossible_risk[0, 1, 1] = 1
    with pytest.raises(ValueError, match="EXACT_CENSORED_RISK_SETS"):
        shift.prefix_counts(_reference(risk=impossible_risk))
