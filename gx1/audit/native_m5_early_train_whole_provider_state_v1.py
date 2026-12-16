"""Project original joint50 semantics on the separately qualified 2019–2020 axis."""

import hashlib
import json

import numpy as np

from gx1.contracts import market_state_native_m5_targets_v1 as native
from gx1.contracts import native_future_state_provider_hlc_v1 as provider
from gx1.contracts import native_m5_low_adverse_targets_v1 as joint


EARLY_LOWER_NS = int(np.datetime64("2019-01-01", "ns").astype(np.int64))
EARLY_UPPER_NS = provider.ALL_TF_TRAIN_LOWER_NS
TRAIN_UPPER_NS = provider.TRAIN_UPPER_NS
TIMEFRAMES = native.TIMEFRAMES
PROVIDER_TIMEFRAMES = TIMEFRAMES[1:]
PROVIDER_KEYS = ("target_start_ns", "validity_ns", "hlc")
ARRAY_KEYS = (*joint.TARGET_KEYS, *("state__" + key for key in joint.JOINT_STATE_KEYS))
SCHEMA = "gx1_native_m5_early_TRAIN_whole_provider_joint50_v2"
HORIZONS = np.asarray(joint.JOINT_HORIZONS, np.int64)
HORIZONS.flags.writeable = False


def _need(ok, reason):
    if not ok:
        raise ValueError("EARLY_TRAIN_WHOLE_PROVIDER_STATE_" + reason)


def _header(array):
    return {"shape": list(array.shape), "dtype": array.dtype.str,
            "sha256": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()}


def projection_contract():
    """A prospective target identity separate from the original TRAIN certificate."""
    legacy = provider.all_tf_provider_hlc_state_contract()
    body = {"schema_version": SCHEMA, "issue_lower_ns": EARLY_LOWER_NS,
            "issue_upper_ns_exclusive": EARLY_UPPER_NS, "fold_upper_ns_exclusive": TRAIN_UPPER_NS,
            "timeframes": list(TIMEFRAMES), "provider_timeframes": list(PROVIDER_TIMEFRAMES),
            "native_state_contract_sha256": native.fully_future_state_contract()["contract_sha256"],
            "legacy_provider_semantics_sha256": legacy["contract_sha256"],
            "issue_path_contract_sha256": native.issue_path_contract()["contract_sha256"],
            "candidate": "first_native_observed_whole_bar_start_at_or_after_issue",
            "coverage": "native_M5_complete_and_exact_mature_higher_TF_provider_mid_HLC",
            "archived_close_only_difference": "exact_range_retained_HLC_and_side_unobserved",
            "continuous_coordinates": [coordinate["name"] for coordinate in joint._joint_coordinates()]}
    seal = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {**body, "contract_sha256": seal}


def _provider_joins(state, issue_ns, provider_by_tf, fold_upper_ns, archived_differences):
    _need(type(provider_by_tf) is dict and set(provider_by_tf) == set(PROVIDER_TIMEFRAMES), "PROVIDER_TIMEFRAMES")
    spec = native.fully_future_state_contract()
    matched = np.zeros_like(state["mature"])
    uncertain_close = np.zeros_like(matched)
    headers, checks = {}, {}
    for j, tf in enumerate(PROVIDER_TIMEFRAMES, start=1):
        arrays = provider_by_tf[tf]
        _need(type(arrays) is dict and set(arrays) == set(PROVIDER_KEYS), "PROVIDER_KEYS:" + tf)
        start, close, hlc = (arrays[key] for key in PROVIDER_KEYS)
        duration, origin = spec["tf_duration_ns"][tf], spec["tf_origin_ns"][tf]
        _need(isinstance(start, np.ndarray) and start.ndim == 1 and start.dtype == np.int64 and start.size > 0
              and isinstance(close, np.ndarray) and close.dtype == np.int64 and close.shape == start.shape
              and np.all(start > 0) and np.all(start[1:] > start[:-1]) and np.all((start - origin) % duration == 0)
              and np.all(close - start == duration) and np.all(close < fold_upper_ns), "PROVIDER_CLOCK:" + tf)
        _need(isinstance(hlc, np.ndarray) and hlc.dtype == np.float64 and hlc.shape == (start.size, 3)
              and np.isfinite(hlc).all() and np.all((hlc[:, 1] > 0) & (hlc[:, 1] <= hlc[:, 2])
                                                    & (hlc[:, 2] <= hlc[:, 0])), "PROVIDER_HLC:" + tf)
        ready = state["mature"][:, j]
        native_start, native_close = state["target_start_ns"][ready, j], state["validity_ns"][ready, j]
        selected = np.searchsorted(start, native_start)
        _need(np.all(selected < len(start)) and np.array_equal(start[selected], native_start)
              and np.array_equal(close[selected], native_close), "EXACT_NATIVE_PROVIDER_CLOCK:" + tf)
        first_provider = start[np.searchsorted(start, issue_ns[ready])]
        earlier = first_provider < native_start
        expected = archived_differences.get(tf, {})
        _need(np.all(first_provider <= native_start)
              and set(first_provider[earlier].tolist()) <= set(expected.get("provider_only_starts", ())),
              "UNPROVED_FIRST_PROVIDER_CLOCK_DIFFERENCE:" + tf)
        actual, wanted = state["target_ohlc"][ready, j][:, [1, 2, 3]], hlc[selected]
        same_extrema = np.all(actual[:, :2] == wanted[:, :2], axis=1)
        _need(same_extrema.all(), "EXACT_PROVIDER_MID_HLC:" + tf)
        different_close = actual[:, 2] != wanted[:, 2]
        archived_closes = expected.get("close_pairs", {})
        _need(all(archived_closes.get(str(int(at))) == [float(nc), float(pc)]
                  for at, nc, pc in zip(native_start[different_close], actual[different_close, 2], wanted[different_close, 2])),
              "EXACT_PROVIDER_MID_HLC:" + tf)
        matched[ready, j] = ~different_close
        uncertain_close[ready, j] = different_close
        headers[tf] = {key: _header(value) for key, value in arrays.items()}
        checks[tf] = {"earlier_direct_provider_issues": int(earlier.sum()),
                      "earlier_direct_provider_starts": np.unique(first_provider[earlier]).tolist(),
                      "archived_close_difference_issues": int(different_close.sum()),
                      "archived_close_difference_starts": np.unique(native_start[different_close]).tolist()}
    return matched, uncertain_close, headers, checks


def _observable_states(state, provider_matched, uncertain_close, issue_ns, fold_upper_ns):
    present, mature, complete = (state[key] for key in ("target_present", "mature", "state_window_complete"))
    starts, closes = state["target_start_ns"], state["validity_ns"]
    issued = np.broadcast_to(issue_ns[:, None], mature.shape)
    observed = (complete | provider_matched) & ~uncertain_close
    range_observed = observed | uncertain_close
    _need(np.all(starts[present] >= issued[present]) and np.array_equal(mature, present & (closes < fold_upper_ns))
          and not np.any(complete & ~mature) and np.array_equal(complete[:, 0], mature[:, 0])
          and np.array_equal((provider_matched | uncertain_close)[:, 1:], mature[:, 1:])
          and not np.any(provider_matched & uncertain_close)
          and not np.any((provider_matched | uncertain_close)[:, 0]), "MATURITY_AND_NATIVE_M5")
    atr, available = state["atr14_asof"], state["atr_asof_available_ns"]
    valid_scale = np.isfinite(atr) & (atr >= 0)
    scale = np.where(valid_scale, 0.5 * atr, np.nan)
    _need(np.array_equal(scale, state["state_activity_scale"], equal_nan=True)
          and np.all((available[valid_scale] > 0) & (available[valid_scale] <= issued[valid_scale])), "CAUSAL_ATR_SCALE")

    ranges = state["target_range"]
    _, high, low, close = np.moveaxis(state["target_ohlc"], -1, 0)
    _need(np.array_equal(ranges[mature], (high - low)[mature])
          and np.all(np.isnan(state["target_ohlc"][~mature])) and np.all(np.isnan(ranges[~mature])), "MATURE_HLC_ONLY")
    active = mature & valid_scale & (ranges > 0) & (ranges >= scale)
    quiet = range_observed & ((ranges == 0) | (valid_scale & (ranges < scale)))
    up = np.where(scale > 0, close - low >= scale, close - low > 0)
    down = np.where(scale > 0, high - close >= scale, high - close > 0)
    known, side = active | quiet, observed & active & (up ^ down)
    _need(np.array_equal(active, state["activity"]) and np.array_equal(active & ~complete, state["partial_range_active"])
          and not np.any(state["activity_known"] & ~known)
          and not np.any(state["side_known"] & ~side & ~uncertain_close)
          and np.array_equal(state["side_up"][state["side_known"] & ~uncertain_close],
                             up[state["side_known"] & ~uncertain_close]), "PRESERVED_NATIVE_STATE_FACTS")
    return {**state, "provider_hlc_observed": provider_matched, "state_hlc_observed": observed,
            "activity_known": known, "side_known": side, "side_up": side & up}


def _continuous(raw, issue_ns, source_rows, fold_upper_ns):
    end = raw["endpoint_ns"]
    _need(np.array_equal(raw["issue_ns"], issue_ns) and np.array_equal(raw["source_row"], source_rows)
          and np.array_equal(raw["horizon_minutes"], HORIZONS)
          and np.array_equal(end, issue_ns[:, None] + HORIZONS * 60_000_000_000)
          and raw["events"] is None and raw["event_labels_generated"] is False, "CANONICAL_RAW35_AXES_AND_NO_FIT")
    y = np.full((issue_ns.size, len(TIMEFRAMES), 7), np.nan, np.float64)
    mask = np.zeros(y.shape, np.bool_)
    for index, coordinate in enumerate(joint._joint_coordinates()):
        field, (tf, *side) = coordinate["field"], coordinate["index"]
        observed = raw["terminal_observed"] if field == "terminal_move_atr" else raw["path_observed"]
        known = observed[:, tf] & raw["scale_known"][:, tf]
        value = raw[field][(slice(None), tf, *side)]
        _need(np.all(end[known, tf] < fold_upper_ns) and np.isfinite(value[known]).all(), "RAW35_MATURE_VALID:" + field)
        slot = index % y.shape[2]
        y[known, tf, slot] = value[known]
        mask[:, tf, slot] = known
    return {"target_atr": y, "target_mask": mask, "target_available_ns": np.where(mask, end[:, :, None], -1)}


def _coverage(state):
    starts, mature = state["target_start_ns"], state["mature"]
    known, active, observed = (state[key] for key in ("activity_known", "activity", "state_hlc_observed"))
    side, up = (state[key] for key in ("side_known", "side_up"))
    cells = {"A": known, "C": known & active & observed, "S": side, "QUIET": known & ~active,
             "ACTIVE_SIDE_UNKNOWN": known & active & observed & ~side,
             "ACTIVE_OBSERVATION_UNKNOWN": known & active & ~observed,
             "ACTIVITY_UNKNOWN": ~known, "DOWN": side & ~up, "UP": side & up}
    return {tf: {"mature": int(mature[:, j].sum()), "provider_HLC": int(state["provider_hlc_observed"][:, j].sum()),
                 "distinct_certified_bars": int(np.unique(starts[side[:, j], j]).size),
                 "distinct_cross_year_mature_targets": int(np.unique(starts[mature[:, j] & (starts[:, j] >= EARLY_UPPER_NS), j]).size),
                 **{key: int(mask[:, j].sum()) for key, mask in cells.items()}} for j, tf in enumerate(TIMEFRAMES)}


def project(native_tape, issue_ns, source_rows, provider_by_tf, *, fold_upper_ns, source_closure_contract,
            archived_differences=None):
    """Return immutable joint50 arrays and an axis/schema proof for a new DATA stage."""
    _need(isinstance(native_tape, native.NativeM5Targets) and type(fold_upper_ns) is int
          and native_tape.cutoff_ns == fold_upper_ns == TRAIN_UPPER_NS
          and source_closure_contract == native.fully_future_state_contract()["source_closure_contract"], "EXACT_TRAIN_TAPE_CUTOFF")
    _need(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64 and issue_ns.ndim == 1 and issue_ns.size > 0
          and EARLY_LOWER_NS <= issue_ns[0] <= issue_ns[-1] < EARLY_UPPER_NS and np.all(np.diff(issue_ns) > 0)
          and np.all(issue_ns % native.TICK_NS == 0) and isinstance(source_rows, np.ndarray)
          and source_rows.dtype == np.int64 and source_rows.shape == issue_ns.shape
          and np.all(source_rows >= 0) and np.all(np.diff(source_rows) > 0), "EARLY_ISSUE_SOURCE_AXES")
    at = np.searchsorted(native_tape.issue_ns, issue_ns)
    _need(np.all(at < native_tape.issue_ns.size) and np.array_equal(native_tape.issue_ns[at], issue_ns)
          and np.array_equal(native_tape.source_row[at], source_rows), "EXACT_NATIVE_ISSUE_SOURCE_JOIN")
    state = native_tape.gather_fully_future_state(issue_ns, fold_upper_ns=fold_upper_ns,
                                                source_closure_contract=source_closure_contract)
    matched, uncertain_close, provider_headers, provider_checks = _provider_joins(
        state, issue_ns, provider_by_tf, fold_upper_ns, archived_differences or {},
    )
    state = _observable_states(state, matched, uncertain_close, issue_ns, fold_upper_ns)
    raw = native_tape.gather_issue_path(issue_ns, fold_upper_ns=fold_upper_ns, fit_levels=None)
    arrays = {"issue_ns": issue_ns.copy(), "source_rows": source_rows.copy(),
              **_continuous(raw, issue_ns, source_rows, fold_upper_ns),
              **{"state__" + key: state[key] for key in joint.JOINT_STATE_KEYS}}
    _need(tuple(arrays) == ARRAY_KEYS and np.array_equal(arrays["issue_ns"], arrays["state__issue_ns"]), "CANONICAL_JOINT50_MEMBERS")
    for array in arrays.values():
        array.flags.writeable = False
    report = {"projection_contract": projection_contract(), "rows": int(issue_ns.size),
              "first_issue_ns": int(issue_ns[0]), "last_issue_ns": int(issue_ns[-1]),
              "provider_clock_and_close_checks": provider_checks,
              "provider_array_headers": provider_headers, "array_headers": {key: _header(value) for key, value in arrays.items()},
              "state_support": _coverage(state), "continuous_known_per_coordinate": arrays["target_mask"].sum(axis=0).tolist(),
              "target_statistics_fits": 0, "model_forwards": 0, "test_data_used": False}
    return arrays, report
