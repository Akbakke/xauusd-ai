"""Observed direction support on consecutive TRAIN B96, without predictions."""

import numpy as np

from gx1.audit.native_m5_price_fact_train_up_gradient_v1 import TRAIN_LOWER_NS
from gx1.contracts.market_state_five_endpoint_contract_v1 import LEAD_MINUTES
from gx1.contracts.market_state_native_m5_targets_v1 import TICK_NS
from gx1.contracts.native_m5_price_fact_frozen_eval_v1 import BATCH_ROWS, TRAIN_UPPER_NS


def _lead_summary(down, zero, up, unknown):
    mixed = (down > 0) & (up > 0)
    down_only = (down > 0) & (up == 0)
    up_only = (up > 0) & (down == 0)
    no_side = (down == 0) & (up == 0)
    down_rows, zero_rows, up_rows, unknown_rows = (int(value.sum()) for value in (down, zero, up, unknown))
    mixed_down, mixed_up = int(down[mixed].sum()), int(up[mixed].sum())
    n_mixed, n_down, n_up = (int(mask.sum()) for mask in (mixed, down_only, up_only))
    return {
        "DOWN": down_rows, "EXACT_ZERO": zero_rows, "UP": up_rows, "UNKNOWN": unknown_rows,
        "known": down_rows + zero_rows + up_rows, "known_nonzero": down_rows + up_rows,
        "rows_known_nonzero_in_mixed": mixed_down + mixed_up,
        "within_batch_pairs": int(down @ up), "pooled_pairs": down_rows * up_rows,
        "pooled_pairs_in_mixed": mixed_down * mixed_up,
        "batches_mixed": n_mixed, "batches_single_class": n_down + n_up,
        "batches_down_only": n_down, "batches_up_only": n_up,
        "batches_no_known_nonzero": int(no_side.sum()),
        "batches_only_exact_zero": int((no_side & (unknown == 0)).sum()),
        "batches_only_unknown": int((no_side & (zero == 0)).sum()),
        "batches_zero_and_unknown": int((no_side & (zero > 0) & (unknown > 0)).sum()),
    }


def _summary(counts, group):
    return {str(lead): _lead_summary(*(value[group, col] for value in counts))
            for col, lead in enumerate(LEAD_MINUTES)}


def analyze(net, known, issue_ns, lead_minutes):
    """Count observed labels and comparable pairs without splitting canonical batches.

    The caller authenticates the complete TRAIN and batch axes. This function
    also accepts shorter synthetic panels under the same clock and batch rules.
    """
    if (not isinstance(lead_minutes, (tuple, list, np.ndarray)) or tuple(lead_minutes) != LEAD_MINUTES
            or any(not isinstance(lead, (int, np.integer)) or isinstance(lead, (bool, np.bool_))
                   for lead in lead_minutes)):
        raise ValueError("TRAIN_UP_BATCH_SUPPORT_LEADS")
    if (not isinstance(issue_ns, np.ndarray) or issue_ns.ndim != 1 or issue_ns.dtype != np.int64
            or len(issue_ns) == 0 or not TRAIN_LOWER_NS <= issue_ns[0] <= issue_ns[-1] < TRAIN_UPPER_NS
            or not np.all(issue_ns % TICK_NS == 0) or not np.all(issue_ns[1:] > issue_ns[:-1])):
        raise ValueError("TRAIN_UP_BATCH_SUPPORT_TRAIN_CLOCK")
    rows = len(issue_ns)
    shape = (rows, len(LEAD_MINUTES))
    if (not isinstance(net, np.ndarray) or net.dtype != np.float64 or net.shape != shape
            or not isinstance(known, np.ndarray) or known.dtype != np.bool_ or known.shape != shape
            or not np.isfinite(net[known]).all() or not np.isnan(net[~known]).all()):
        raise ValueError("TRAIN_UP_BATCH_SUPPORT_LABELS")

    starts = np.arange(0, rows, BATCH_ROWS, dtype=np.int64)
    sizes = np.diff(np.r_[starts, rows])
    classes = (known & (net < 0), known & (net == 0), known & (net > 0), ~known)
    counts = tuple(np.add.reduceat(mask, starts, axis=0, dtype=np.int64) for mask in classes)
    years = issue_ns[starts].astype("datetime64[ns]").astype("datetime64[Y]").astype(str)
    by_year = {}
    for year in np.unique(years):
        selected = years == year
        by_year[year] = {"rows": int(sizes[selected].sum()), "batches": int(selected.sum()),
                         "leads": _summary(counts, selected)}

    tail_rows = rows % BATCH_ROWS
    tail = None
    if tail_rows:
        tail = {"rows": tail_rows, "batch_index": len(starts) - 1,
                "first_issue_ns": int(issue_ns[starts[-1]]), "last_issue_ns": int(issue_ns[-1]),
                "batch_start_year": str(years[-1]), "leads": _summary(counts, slice(-1, None))}
    mixed_full = np.flatnonzero((sizes == BATCH_ROWS) & ((counts[0] > 0) & (counts[2] > 0)).all(axis=1))
    first_mixed = None
    if len(mixed_full):
        index = int(mixed_full[0])
        start = starts[index]
        first_mixed = {"batch_index": index, "rows": BATCH_ROWS, "first_issue_ns": int(issue_ns[start]),
                       "last_issue_ns": int(issue_ns[start + BATCH_ROWS - 1]),
                       "leads": _summary(counts, slice(index, index + 1))}
    return {"rows": rows, "batch_rows": BATCH_ROWS, "batches": len(starts), "tail_rows": tail_rows,
            "earliest_full_mixed_all_leads": first_mixed,
            "lead_minutes": list(LEAD_MINUTES), "leads": _summary(counts, slice(None)),
            "by_year": by_year, "tail": tail, "fit_calls": 0, "optimizer_updates": 0, "test_data_used": False}
