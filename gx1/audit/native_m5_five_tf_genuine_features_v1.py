"""Authenticated native snapshots and fixed summaries of earlier closed bars."""

import numpy as np

from gx1.audit import native_m5_h1_dynamic_linear_data_v1 as source
from gx1.contracts import market_state_native_m5_feature_inputs_v1 as native
from gx1.contracts.entry_model_native_input_normalization_v1 import (
    CTX_CAT_DOMAINS, MTF_SEMANTIC_CATEGORICAL_DOMAINS, SIGNAL_SEMANTIC_CATEGORICAL_DOMAINS,
)

ROW_CHUNK = 4096
COLUMN_CHUNK = 16
SCHEMA = "gx1_native_m5_five_tf_genuine_features_v1"
HISTORY_CONTRAST_ARMS = ("ordered", "interleaved")


def _require(ok, reason):
    if not ok:
        raise ValueError("FIVE_TF_GENUINE_FEATURES_" + reason)


def _columns(fields, domains, lane):
    _require(set(domains).issubset(fields), "NOMINAL_OWNER:" + lane)
    return [
        (i, level, lane + ":" + name if level is None else f"{lane}:{name}={level}")
        for i, name in enumerate(fields)
        for level in domains.get(name, (None,))
    ]


def _layout(metadata):
    contract = metadata["provider_contract"]
    fields = contract["field_names"]
    _require(contract == native.native_m5_feature_provider_contract(technical_only=True)
             and set(fields) == {"signal", "ctx_cont", "ctx_cat", "mtf"}
             and tuple(fields["ctx_cat"]) == tuple(CTX_CAT_DOMAINS),
             "EXACT_TECHNICAL_ONLY_CONTRACT")
    local_fields = fields["signal"]
    mtf_fields = fields["mtf"]
    signal_aliases = [(local_fields.index("ctx_cont." + name), i)
                      for i, name in enumerate(fields["ctx_cont"])]
    declared = contract["local_value_owners"]["same_M5_exact_aliases"]
    lineage = metadata["field_lineage"]
    m5_aliases = [(local_fields.index(local), mtf_fields.index(mtf))
                  for local, mtf in declared
                  if local in local_fields and mtf in mtf_fields
                  and lineage[local] == "same_native_M5_owner:" + mtf]
    m5_omitted = {mtf for _, mtf in m5_aliases}
    _require(len(signal_aliases) == 75 and len(m5_aliases) == len(m5_omitted) == 187
             and len({local for local, _ in m5_aliases}) == len(m5_aliases),
             "DECLARED_SNAPSHOT_ALIAS_INVENTORY")
    profile = native.owners.compile_technical_only_entry_execution_profile()
    families = profile["local_specialists"]
    _require(len(families) == 8
             and all(profile["local_signal_indices_by_specialist"][f]
                     and profile["mtf_indices_by_specialist"][f] for f in families)
             and len(profile["native_xau_d1_context_fields"]) == 4
             and all("ctx_cont." + n in local_fields for n in profile["native_xau_d1_context_fields"]),
             "ALL_EIGHT_FAMILIES_AND_NATIVE_D1_CONTEXT")
    windows = {"signal": contract["local_sequence_rows"], **contract["window_rows"]}
    columns = {
        "signal": _columns(local_fields, SIGNAL_SEMANTIC_CATEGORICAL_DOMAINS, "signal"),
        "ctx_cat": _columns(fields["ctx_cat"], CTX_CAT_DOMAINS, "ctx_cat"),
        **{tf: _columns(mtf_fields, MTF_SEMANTIC_CATEGORICAL_DOMAINS, tf)
           for tf in native.TIMEFRAMES},
    }
    snapshots = {
        lane: [j for j, (i, _, _) in enumerate(coords) if lane != "M5" or i not in m5_omitted]
        for lane, coords in columns.items()
    }
    snap_names = ["snapshot:" + columns[lane][j][2]
                  for lane, selections in snapshots.items() for j in selections]
    history_names = ["history:" + name for coords in columns.values() for _, _, name in coords]
    names = snap_names + history_names
    _require(len(snap_names) == 1378 and len(history_names) == 1569
             and len(names) == len(set(names)), "EXACT_ENCODED_FEATURE_LAYOUT")
    return {
        "profile": profile, "fields": fields, "windows": windows, "columns": columns,
        "snapshots": snapshots, "signal_aliases": signal_aliases, "m5_aliases": m5_aliases,
        "names": names, "snapshot_width": len(snap_names),
    }


def validate_feature_metadata(refs):
    """Check prior immutable target/provider metadata without opening arrays."""
    certificate, snapshot = source.validate_input_metadata(refs)
    return certificate, snapshot, _layout(snapshot["surfaces_metadata"])


def history_contrast_contract(layout):
    """Bind the two partitions before opening authenticated feature arrays."""
    histories = layout["names"][layout["snapshot_width"]:]
    windows = {lane: layout["windows"]["signal" if lane == "ctx_cat" else lane]
               for lane in layout["columns"]}
    _require(len(histories) == 1569 and all(w >= 4 and w % 2 == 0 for w in windows.values()),
             "MATCHED_ODD_EARLIER_WINDOW_CONTRAST_LAYOUT")
    return {
        "schema_version": "gx1_native_m5_five_tf_history_contrasts_v1",
        "history_width": len(histories), "feature_columns": histories,
        "history_group_counts": {
            lane: {"earlier_closed_rows": w - 1, "negative_count": (w - 1) // 2,
                   "positive_count": w // 2}
            for lane, w in windows.items()
        },
        "arms": {
            "ordered": "Negative group is the oldest floor((W-1)/2) earlier bars.",
            "interleaved": "Negative group is the odd zero-based offsets from the oldest earlier bar.",
        },
        "formula": "Positive-group mean minus negative-group mean, on the same earlier W-1 closed bars.",
        "last_closed_snapshot_included_in_contrast": False,
        "pre_fit_normalization": False,
    }


def _expected_axis(certificate, later):
    if not later:
        return certificate, source.FIT_START_NS, source.FIT_END_NS
    from gx1.audit import native_m5_h1_m5_later_dev_v1 as dev
    from gx1.audit.native_m5_price_path_research_v1 import read

    terminal = read(dev.REVIEW_PARENT_TERMINAL)
    verdict = read(dev.REVIEW_PARENT_RESULT)
    coverage = verdict["data_coverage"]
    _require(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
             and terminal["result"] == dev.REVIEW_PARENT_RESULT
             and verdict["test_data_used"] is terminal["test_data_used"] is False
             and coverage["candidate_rows"] == dev.CANDIDATE_ROWS
             and coverage["state_observation_cutoff_exclusive_ns"] == dev.UPPER_NS,
             "FROZEN_LATER_DEV_AXIS_REFERENCE")
    return {**coverage, "rows": coverage["candidate_rows"]}, dev.LOWER_NS, dev.UPPER_NS


def _prove_snapshot_aliases(provider, layout, positions, m5_tails):
    signal = provider.surfaces["signal"]
    for left, right, pairs, left_rows, right_rows in (
        (signal, provider.surfaces["ctx_cont"], layout["signal_aliases"], positions, positions),
        (signal, provider.tf_values["M5"], layout["m5_aliases"], positions, m5_tails),
    ):
        i, j = (np.array(items, dtype=np.intp) for items in zip(*pairs))
        for start in range(0, len(positions), ROW_CHUNK):
            stop = start + ROW_CHUNK
            a = left[left_rows[start:stop, None], i]
            b = right[right_rows[start:stop, None], j]
            _require(np.array_equal(a.view(np.uint32), b.view(np.uint32)),
                     "SAME_CLOCK_SNAPSHOT_ALIAS_BYTES")


def _fill_lane(snapshot, history, values, tails, *, window, columns, current_slots, contrasts=None):
    """One bounded slab of physical bars at a time, without overlapping windows."""
    first = int(tails[0]) - window + 1
    stop = int(tails[-1]) + 1
    _require(window > 1 and 0 <= first < stop <= len(values)
             and np.all(tails[1:] >= tails[:-1]), "CAUSAL_LANE_BOUNDS")
    relative = tails - first
    left = relative - (window - 1)
    negative_count = (window - 1) // 2
    positive_count = window - 1 - negative_count
    _require(contrasts is None or window >= 4 and window % 2 == 0, "MATCHED_ODD_EARLIER_WINDOW")
    active = set(current_slots)
    snap_start = 0
    for start in range(0, len(columns), COLUMN_CHUNK):
        block = columns[start:start + COLUMN_CHUNK]
        encoded = np.empty((len(block), stop - first), dtype=np.float64)
        selected = []
        for i, (column, level, _) in enumerate(block):
            raw = values[first:stop, column]
            if level is None:
                encoded[i] = raw
                invalid = ~np.isfinite(encoded[i])
                if invalid.any():
                    bad = np.r_[0, np.cumsum(invalid, dtype=np.int64)]
                    _require(np.all(bad[relative + 1] == bad[left]), "UNOBSERVED_REQUIRED_HISTORY")
                    # Unused physical rows may be missing. They cancel from every requested sum.
                    encoded[i, invalid] = 0
            else:
                np.equal(raw, level, out=encoded[i])
            if start + i in active:
                selected.append(i)
        prefix = np.empty((len(block), encoded.shape[1] + 1), dtype=np.float64)
        prefix[:, 0] = 0
        np.cumsum(encoded, axis=1, out=prefix[:, 1:])
        if contrasts is not None:
            parity_prefixes = []
            for parity in (0, 1):
                strided = encoded[:, parity::2]
                cumulative = np.empty((len(block), strided.shape[1] + 1), dtype=np.float64)
                cumulative[:, 0] = 0
                np.cumsum(strided, axis=1, out=cumulative[:, 1:])
                parity_prefixes.append(cumulative)
        for row in range(0, len(tails), ROW_CHUNK):
            use = slice(row, row + ROW_CHUNK)
            current = relative[use]
            older = left[use]
            total = prefix[:, current] - prefix[:, older]
            coords = slice(start, start + len(block))
            history[use, coords] = (total / (window - 1)).T
            if contrasts is not None:
                negative_ordered = prefix[:, older + negative_count] - prefix[:, older]
                negative_interleaved = np.empty_like(total)
                for parity, cumulative in enumerate(parity_prefixes):
                    # The first negative offset is 1 relative to the oldest bar.
                    take = (older + 1) % 2 == parity
                    begin = (older[take] + 1) // 2
                    negative_interleaved[:, take] = (
                        cumulative[:, begin + negative_count] - cumulative[:, begin]
                    )
                for arm, negative in zip(HISTORY_CONTRAST_ARMS, (negative_ordered, negative_interleaved)):
                    contrasts[arm][use, coords] = ((total - negative) / positive_count
                                                   - negative / negative_count).T
            if selected:
                snapshot[use, snap_start:snap_start + len(selected)] = encoded[selected, current[:, None]]
        snap_start += len(selected)
    _require(snap_start == len(current_slots), "EXACT_LANE_SNAPSHOT_WIDTH")


def _project(provider, layout, issue, rows, *, contrasts=None):
    _require(provider.profile == layout["profile"] and rows[0] >= 0
             and rows[-1] < len(provider.issue_ns) and provider.input_ready[rows].all()
             and np.array_equal(provider.issue_ns[rows], issue)
             and np.array_equal(provider.source_row[rows], rows), "EXACT_READY_PROVIDER_JOIN")
    positions = provider._feature_positions(rows)
    windows = layout["windows"]
    earliest = positions - windows["signal"] + 1
    _require(np.all(earliest >= 0) and np.array_equal(provider.retained_source_rows[positions], rows)
             and np.array_equal(provider.retained_source_rows[earliest], rows - windows["signal"] + 1)
             and np.all(provider.bar_start_ns[rows] + native.BAR_NS == issue),
             "LOCAL_CLOSED_HISTORY")
    tails = {tf: provider.tf_tails[tf][rows] for tf in native.TIMEFRAMES}
    for tf, selected in tails.items():
        begin = selected - windows[tf] + 1
        times = provider.tf_times[tf]
        owner_rows = provider.tf_source_rows[tf]
        delay = int(native.htf.MULTI_TF_SHIFT[tf].value)
        _require(np.all(begin >= 0) and np.all(selected < len(times))
                 and np.all(owner_rows[selected] - owner_rows[begin] == windows[tf] - 1)
                 and np.all(times[selected] + delay <= issue)
                 and np.array_equal(selected, np.searchsorted(times, issue - delay, side="right") - 1),
                 "EXACT_LATEST_CLOSED_TF_WINDOW:" + tf)
    _require(np.array_equal(provider.tf_times["M5"][tails["M5"]], provider.bar_start_ns[rows]),
             "SAME_CLOCK_M5_ALIASES")
    _prove_snapshot_aliases(provider, layout, positions, tails["M5"])

    matrix = np.empty((len(rows), len(layout["names"])), dtype=np.float32)
    values = {lane: provider.surfaces[lane] for lane in ("signal", "ctx_cat")}
    values.update(provider.tf_values)
    lane_tails = {"signal": positions, "ctx_cat": positions, **tails}
    domains = {"signal": SIGNAL_SEMANTIC_CATEGORICAL_DOMAINS, "ctx_cat": CTX_CAT_DOMAINS,
               **{tf: MTF_SEMANTIC_CATEGORICAL_DOMAINS for tf in native.TIMEFRAMES}}
    start, history_start = 0, layout["snapshot_width"]
    for lane, columns in layout["columns"].items():
        selected = layout["snapshots"][lane]
        end = start + len(selected)
        history_end = history_start + len(columns)
        window = windows["signal" if lane == "ctx_cat" else lane]
        fields = layout["fields"][lane if lane in ("signal", "ctx_cat") else "mtf"]
        lane_rows = lane_tails[lane]
        for name, domain in domains[lane].items():
            raw = values[lane][:, fields.index(name)]
            invalid = ~np.isin(raw, domain)
            if invalid.any():
                bad = np.r_[0, np.cumsum(invalid, dtype=np.int64)]
                _require(np.all(bad[lane_rows + 1] == bad[lane_rows - window + 1]),
                         "INVALID_NOMINAL_ON_REQUIRED_HISTORY:" + lane)
        lane_contrasts = None
        if contrasts is not None:
            first = history_start - layout["snapshot_width"]
            last = history_end - layout["snapshot_width"]
            lane_contrasts = {arm: value[:, first:last] for arm, value in contrasts.items()}
        _fill_lane(matrix[:, start:end], matrix[:, history_start:history_end], values[lane],
                   lane_rows, window=window, columns=columns, current_slots=selected, contrasts=lane_contrasts)
        start, history_start = end, history_end
    for row in range(0, len(rows), ROW_CHUNK):
        _require(np.isfinite(matrix[row:row + ROW_CHUNK]).all(), "FINITE_COMPACT_PROJECTION")
    return matrix


def _load_projection(refs, issue_ns, source_rows, *, later, with_history_contrasts):
    from gx1.audit.build_native_m5_ta_feature_cache_v1 import load_snapshot

    _require(type(later) is bool, "EXACT_LATER_FLAG")
    certificate, snapshot, layout = validate_feature_metadata(refs)
    expected, lower, upper = _expected_axis(certificate, later)
    issue, rows = issue_ns, source_rows
    _require(isinstance(issue, np.ndarray) and isinstance(rows, np.ndarray)
             and issue.dtype == rows.dtype == np.int64
             and issue.shape == rows.shape == (expected["rows"],)
             and lower <= issue[0] < issue[-1] < upper <= source.SOURCE_END_NS
             and np.all(issue[1:] > issue[:-1]) and np.all(rows[1:] > rows[:-1])
             and source._digest(issue) == expected["issue_ns_sha256"]
             and source._digest(rows) == expected["source_rows_sha256"], "EXACT_BOUND_ISSUE_ROWS")
    provider = load_snapshot(refs["feature_snapshot"])
    contrasts = None
    contract = None
    if with_history_contrasts:
        contract = history_contrast_contract(layout)
        contrasts = {
            arm: np.empty((len(rows), contract["history_width"]), dtype=np.float32)
            for arm in HISTORY_CONTRAST_ARMS
        }
    matrix = _project(provider, layout, issue, rows, contrasts=contrasts)
    base_geometry = {
        "schema_version": SCHEMA, "rows": len(rows), "feature_width": matrix.shape[1],
        "snapshot_width": layout["snapshot_width"], "history_width": matrix.shape[1] - layout["snapshot_width"],
        "feature_columns": layout["names"], "feature_matrix_sha256": source._digest(matrix),
        "feature_snapshot": refs["feature_snapshot"], "feature_archive": refs["feature_archive"],
        "provider_axes_sha256": snapshot["surfaces_metadata"]["axes"]["contract_sha256"],
        "issue_ns_sha256": expected["issue_ns_sha256"], "source_rows_sha256": expected["source_rows_sha256"],
        "execution_profile": snapshot["surfaces_metadata"]["provider_contract"]["execution_profile"],
        "native_windows": layout["windows"], "session_history_window": layout["windows"]["signal"],
        "history_numeric": "mean of earlier W-1 closed rows in that native window",
        "history_nominal": "occupancy by declared level over the earlier W-1 closed rows",
        "families": list(layout["profile"]["local_specialists"]),
        "native_D1_context_fields": list(layout["profile"]["native_xau_d1_context_fields"]),
        "context_snapshot_aliases_removed": len(layout["signal_aliases"]),
        "same_clock_M5_snapshot_aliases_removed": len(layout["m5_aliases"]),
        "M5_alias_histories_retained_at_each_distinct_window": True,
        "pre_fit_normalization": False, "target_fields_as_features": False,
        "later_dev": later, "TEST_rows": 0,
    }
    return matrix, base_geometry, contrasts, contract


def load_features(refs, issue_ns, source_rows, *, later=False):
    """Return one raw F32 matrix on the exact caller's TRAIN or prior later-DEV axis."""
    matrix, geometry, _, _ = _load_projection(refs, issue_ns, source_rows,
                                             later=later, with_history_contrasts=False)
    return matrix, geometry


def load_features_and_history_contrasts(refs, issue_ns, source_rows, *, later=False):
    """Return the unchanged base plus two matched F32 history matrices from one projection."""
    base, geometry, contrasts, contract = _load_projection(
        refs, issue_ns, source_rows, later=later, with_history_contrasts=True)
    for matrix in contrasts.values():
        for row in range(0, len(matrix), ROW_CHUNK):
            _require(np.isfinite(matrix[row:row + ROW_CHUNK]).all(), "FINITE_HISTORY_CONTRAST")
    return base, geometry, contrasts, {
        **contract, "rows": geometry["rows"], "issue_ns_sha256": geometry["issue_ns_sha256"],
        "source_rows_sha256": geometry["source_rows_sha256"],
        "base_feature_matrix_sha256": geometry["feature_matrix_sha256"],
        "matrix_sha256": {arm: source._digest(matrix) for arm, matrix in contrasts.items()},
        "later_dev": later, "TEST_rows": 0,
    }
