import hashlib

import numpy as np
import pytest

from gx1.audit import native_m5_whole_h1_year_contrast_visits_v1 as work


def _fixture(rows, start_ns, first_source):
    axes = {"issue_ns": start_ns + np.arange(rows, dtype=np.int64) * work.TICK_NS,
            "source_rows": np.arange(first_source, first_source + rows, dtype=np.int64)}
    price_mask = np.ones((rows, 288), dtype=np.bool_)
    price_mask[::2, -1] = False
    known = np.zeros((rows, 5), dtype=np.bool_)
    known[:30, 2] = True
    up = np.zeros_like(known)
    up[:20, 2] = True
    price = {**axes, "net_price_known": price_mask}
    state = {**axes, "state__side_known": known, "state__side_up": up}
    digests = {key: hashlib.sha256(array.tobytes()).hexdigest() for key, array in axes.items()}
    return price, state, digests


def test_segment_tails_preserve_original_visits_and_price_only_denominator(monkeypatch):
    early_rows, old_rows = 125, 214
    early, early_state, early_digests = _fixture(early_rows, work.EARLY_LOWER_NS, 300)
    original, orig_state, original_digests = _fixture(old_rows, work.ORIGINAL_LOWER_NS, 425)
    for key, value in (("EARLY_ROWS", early_rows), ("ORIGINAL_ROWS", old_rows),
                       ("EARLY_AXES", early_digests), ("ORIGINAL_AXES", original_digests)):
        monkeypatch.setattr(work, key, value)
    step_support = [(96, 30, 20, 55_200), (96, 0, 0, 55_200), (22, 0, 0, 12_650)]
    steps = []
    for batch, (rows, h1_known, h1_up, price_denominator) in enumerate(step_support):
        step = {"canonical_batch": batch, "logical_index": batch, "rows": rows,
                "optimizer_update_applied": True, "price_optimizer_step": batch + 1, "h1_optimizer_step": 1,
                "h1_state_preserved_without_support": None if batch == 0 else True,
                "observed_denominator": price_denominator, "h1_known": h1_known,
                "h1_DOWN": h1_known - h1_up, "h1_UP": h1_up}
        part = slice(batch * 96, batch * 96 + rows)
        step.update({key + "_sha256": hashlib.sha256(original[key][part].tobytes()).hexdigest()
                     for key in ("issue_ns", "source_rows")})
        steps.append(step)
    inputs = {"early_price": early, "early_state": early_state, "original_price": original,
              "original_state": orig_state, "original_steps": steps}
    report = work.measure(**inputs)
    assert report["visits_per_arm"] == 5 and report["rows_per_arm"] == 339
    assert [value["tail_rows"] for value in report["prefixes"].values()] == [29, 29]
    assert [visit["rows"] for visit in report["shared_original_suffix"]["visits"]] == [96, 96, 22]
    assert report["shared_original_suffix"]["visits"][1]["global_visit"] == 3
    assert report["primary_score_support"]["observed_denominator"] == 123_050
    assert report["primary_score_support"]["h1_known"] == 30
    assert report["matched_prefix_price_update_schedule"] is True

    steps[0]["observed_denominator"] += steps[0]["h1_known"]
    with pytest.raises(ValueError, match="EXACT_SCI002_VISIT:0"):
        work.measure(**inputs)
    orig_state["state__side_up"][32, 2] = True
    with pytest.raises(ValueError, match="H1_UP_REQUIRES_CERTIFIED_SIDE"):
        work.measure(**inputs)
