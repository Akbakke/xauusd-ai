"""Targeted regression tests for matched five-side visit and restore authority."""

import hashlib
import json

import numpy as np
import pytest

from gx1.audit import native_m5_five_side_year_work_v1 as year
from gx1.audit import native_m5_whole_h1_year_contrast_visits_v1 as visits


def _signed_visit():
    known = np.array([[True, False, True, False, False], [False, False, True, True, False]])
    up = np.array([[False, False, True, False, False], [False, False, True, False, False]])
    visit = {"global_visit": 0, "segment_batch": 0, "source_offset_start": 0,
             "source_offset_stop_exclusive": 2, "rows": 2}
    cells = []
    for k, y in zip(known.T, up.T, strict=True):
        cells.append({"known": int(k.sum()), "UP": int(y.sum()), "DOWN": int((k & ~y).sum()),
                      "update": bool(k.any()), "known_sha256": visits._digest(k), "up_sha256": visits._digest(y)})
    return known, up, visit, {**visit, "TF": cells}


def test_visit_mask_hash_detects_same_counts_on_wrong_rows():
    known, up, visit, signed = _signed_visit()
    context = {"target": {"state_truth": {"side_up": up}}}
    _, _, cells, hashes = year._visit_masks(context, known, np.arange(2), visit, signed)
    assert set(cells) == set(year.TIMEFRAMES)
    assert hashes["M5"] == [signed["TF"][0]["known_sha256"], signed["TF"][0]["up_sha256"]]
    wrong = known.copy()
    wrong[:, 0] = wrong[::-1, 0]
    with pytest.raises(ValueError, match="SIGNED_FIVE_SIDE_MASK_AND_COUNTS:M5"):
        year._visit_masks(context, wrong, np.arange(2), visit, signed)


def test_checkpoint_slots_obey_signed_prefix_masks(monkeypatch):
    known, up, visit, signed = _signed_visit()
    context = {"target": {"state_truth": {"side_up": up}}}
    _, _, cells, hashes = year._visit_masks(context, known, np.arange(2), visit, signed)
    report = {"DATA003_visit_map": year.train._WHOLE_H1_YEAR_VISIT_SCHEDULE,
              "timeframes": year.TIMEFRAMES, "test_data_used": False,
              "segments": {"earlier_2019_2020": [signed], "shared_original_suffix": [None] * 5170}}
    support = json.dumps(report).encode()
    bound = {"path": "fixture", "sha256": hashlib.sha256(support).hexdigest()}
    monkeypatch.setattr(year.train, "FIVE_SIDE_YEAR_VISITS", bound)
    trajectory = {"year_contrast_arm": "earlier_2019_2020",
                  "whole_five_tf_side_year": {"method": year.METHOD, "visit_support": bound}}
    extras = ("M5", "M15", "H4", "D1")
    step = {"logical_index": 0, "segment_batch": 0, "rows": 2, "five_side_mask_sha256": hashes,
            "extra_side_support": {tf: {key: cells[tf][key] for key in ("known", "DOWN", "UP")} for tf in extras}}
    names = enumerate(f"readout.state.side_heads.{tf}.{kind}" for tf in extras for kind in ("weight", "bias"))
    ids = {name: index for index, name in names}
    assert year.train._five_side_year_slots(trajectory, [step], 1, ids, support) == {0: 1, 1: 1, 4: 1, 5: 1}
    with pytest.raises(ValueError, match="SIGNED_SUPPORT_BYTES"):
        year.train._five_side_year_slots(trajectory, [step], 1, ids, support + b" ")
    step["five_side_mask_sha256"]["D1"] = hashes["H4"]
    with pytest.raises(ValueError, match="MATCHED_VISIT"):
        year.train._five_side_year_slots(trajectory, [step], 1, ids, support)
