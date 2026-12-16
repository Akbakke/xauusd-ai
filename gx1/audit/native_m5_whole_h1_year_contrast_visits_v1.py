"""Pure visit census for matched native TRAIN year exposures."""

import hashlib

import numpy as np


BATCH_ROWS = 96
HORIZONS = 288
H1 = 2
TF_COUNT = 5
TICK_NS = 300_000_000_000
EARLY_ROWS = 141_725
ORIGINAL_ROWS = 354_550
EARLY_LOWER_NS = 1_546_300_800_000_000_000
ORIGINAL_LOWER_NS = 1_609_459_200_000_000_000
TRAIN_UPPER_NS = 1_767_225_600_000_000_000
AXES = ("issue_ns", "source_rows")
PRICE_KEYS = {*AXES, "net_price_known"}
STATE_KEYS = {*AXES, "state__side_known", "state__side_up"}
EARLY_AXES = {
    "issue_ns": "81bdb3265e3a9852c2de8e010d023d78c4f88ebe0b8ca7d411a01632b4e49e61",
    "source_rows": "28da0b8e78d96dc6a4a2a3b6e81161c618e20c57888ebf3c6913b127584d9d51",
}
ORIGINAL_AXES = {
    "issue_ns": "c0805f39affb9bd80e679e0b41f69a558ea975d0e479ddeee815c7dd370997ea",
    "source_rows": "9fa3aabd86cc726c0dca3e1ac9b6629bc549f3f2524626d69075fa255f382cae",
}
SUPPORT_COUNTS = ("price_known_points", "observed_denominator", "h1_known", "h1_DOWN", "h1_UP")


def _need(condition, detail):
    if not bool(condition):
        raise ValueError("WHOLE_H1_YEAR_CONTRAST_VISITS_" + detail)


def _digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def _check_segment(price, state, *, rows, axes, lower_ns, upper_ns):
    _need(type(price) is dict and type(state) is dict and set(price) == PRICE_KEYS and set(state) == STATE_KEYS,
          "EXACT_ARCHIVE_ARRAYS")
    for key in AXES:
        p, s = price[key], state[key]
        _need(isinstance(p, np.ndarray) and isinstance(s, np.ndarray) and p.shape == s.shape == (rows,)
              and p.dtype == s.dtype == np.int64 and np.array_equal(p, s)
              and _digest(p) == axes[key], "EXACT_SEGMENT_AXIS:" + key)
    issue, source = (price[key] for key in AXES)
    _need(0 <= source[0] and np.all(np.diff(source) == 1)
          and lower_ns <= issue[0] <= issue[-1] < upper_ns
          and np.all(issue % TICK_NS == 0) and np.all(np.diff(issue) > 0), "ORIGINAL_TRAIN_CLOCK")
    for value, shape in ((price["net_price_known"], (rows, HORIZONS)),
                         (state["state__side_known"], (rows, TF_COUNT)), (state["state__side_up"], (rows, TF_COUNT))):
        _need(isinstance(value, np.ndarray) and value.dtype == np.bool_ and value.shape == shape, "EXACT_MASK_SHAPE")
    known = state["state__side_known"][:, H1]
    up = state["state__side_up"][:, H1]
    _need(not np.any(up & ~known), "H1_UP_REQUIRES_CERTIFIED_SIDE")
    return issue, source, price["net_price_known"], known, up


def _census(segment, *, rows, global_start):
    issue, source, price_known, h1_known, h1_up = segment
    visits = []
    for batch, left in enumerate(range(0, rows, BATCH_ROWS)):
        right = min(left + BATCH_ROWS, rows)
        selected = slice(left, right)
        price_mask, h1_mask, h1_up_mask = price_known[selected], h1_known[selected], h1_up[selected]
        points, h1_count, up = (int(mask.sum()) for mask in (price_mask, h1_mask, h1_up_mask))
        visits.append({
            "global_visit": global_start + batch, "segment_batch": batch, "source_offset_start": left,
            "source_offset_stop_exclusive": right, "rows": right - left,
            "issue_ns_sha256": _digest(issue[selected]), "source_rows_sha256": _digest(source[selected]),
            "price_known_sha256": _digest(price_mask), "price_known_points": points,
            "observed_denominator": 2 * points, "price_update": points > 0,
            "h1_known_sha256": _digest(h1_mask), "h1_up_sha256": _digest(h1_up_mask),
            "h1_known": h1_count, "h1_DOWN": h1_count - up, "h1_UP": up, "h1_update": h1_count > 0,
        })
    return {
        "rows": rows, "visit_count": len(visits), "tail_rows": visits[-1]["rows"],
        "first_global_visit": global_start, "global_stop_exclusive": global_start + len(visits),
        "issue_ns_sha256": _digest(issue[:rows]), "source_rows_sha256": _digest(source[:rows]),
        "price_updates": sum(visit["price_update"] for visit in visits),
        "h1_updates": sum(visit["h1_update"] for visit in visits),
        **{key: sum(visit[key] for visit in visits) for key in SUPPORT_COUNTS},
        "visits": visits,
    }


def _verify_original(visits, steps):
    _need(type(steps) is list and len(steps) == len(visits), "COMPLETE_SCI002_STEP_HISTORY")
    h1_steps = 0
    for visit, step in zip(visits, steps, strict=True):
        batch = visit["segment_batch"]
        h1_steps += int(visit["h1_update"])
        _need(type(step) is dict and visit["price_update"] is step["optimizer_update_applied"] is True
              and step["logical_index"] == step["canonical_batch"] == batch
              and step["price_optimizer_step"] == batch + 1 and step["h1_optimizer_step"] == h1_steps
              and step["h1_state_preserved_without_support"] is (None if visit["h1_update"] else True)
              and all(step[key] == visit[key] for key in ("rows", "issue_ns_sha256", "source_rows_sha256",
                                                        "observed_denominator", "h1_known", "h1_DOWN", "h1_UP")),
              f"EXACT_SCI002_VISIT:{batch}")


def measure(*, early_price, early_state, original_price, original_state, original_steps):
    """Bind equal-budget prefixes and preserve all canonical original suffix batches."""
    early = _check_segment(early_price, early_state, rows=EARLY_ROWS, axes=EARLY_AXES,
                           lower_ns=EARLY_LOWER_NS, upper_ns=ORIGINAL_LOWER_NS)
    original = _check_segment(original_price, original_state, rows=ORIGINAL_ROWS, axes=ORIGINAL_AXES,
                              lower_ns=ORIGINAL_LOWER_NS, upper_ns=TRAIN_UPPER_NS)
    _need(0 < EARLY_ROWS < ORIGINAL_ROWS and early[1][-1] + 1 == original[1][0], "EXACT_DISJOINT_TRAIN_SEGMENTS")
    earlier = _census(early, rows=EARLY_ROWS, global_start=0)
    control = _census(original, rows=EARLY_ROWS, global_start=0)
    suffix = _census(original, rows=ORIGINAL_ROWS, global_start=earlier["visit_count"])
    _verify_original(suffix["visits"], original_steps)
    _need([visit["rows"] for visit in earlier["visits"]] == [visit["rows"] for visit in control["visits"]],
          "MATCHED_PREFIX_PACKET_GEOMETRY")
    equal_price_steps = [visit["price_update"] for visit in earlier["visits"]] == [
        visit["price_update"] for visit in control["visits"]]
    return {
        "schema_version": "gx1_native_m5_whole_h1_year_contrast_visits_v1", "batch_rows": BATCH_ROWS,
        "prefix_visits": earlier["visit_count"], "suffix_visits": suffix["visit_count"],
        "visits_per_arm": earlier["visit_count"] + suffix["visit_count"], "rows_per_arm": EARLY_ROWS + ORIGINAL_ROWS,
        "prefixes": {"earlier_2019_2020": earlier, "matched_budget_original_prefix": control},
        "shared_original_suffix": suffix, "matched_prefix_price_update_schedule": equal_price_steps,
        "control_repeated_original_rows": EARLY_ROWS, "original_steps_verified": len(original_steps),
        "primary_score_support": {key: suffix[key] for key in ("rows", "issue_ns_sha256", "source_rows_sha256",
                                                                *SUPPORT_COUNTS)},
        "optimizer_updates": 0, "model_forwards": 0, "fit_calls": 0, "test_data_used": False,
    }
