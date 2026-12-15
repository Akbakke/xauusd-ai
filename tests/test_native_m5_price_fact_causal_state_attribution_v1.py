"""Verify exact known-nonzero AUC accounting across causal states."""

import numpy as np
import pytest

from gx1.audit.native_m5_price_fact_causal_state_attribution_v1 import pair_decomposition
from gx1.audit.native_m5_price_fact_persistence_v1 import DOWN, EXACT_ZERO, UNKNOWN, UP


def _cell(pairs, concordant, ties, discordant, auc):
    return {"pairs": pairs, "concordant": concordant, "ties": ties,
            "discordant": discordant, "UP_AUC": auc}


def test_within_state_signal_can_be_concealed_by_between_state_reversals():
    # DOWN varies and has a tie. EXACT_ZERO is constant. UNKNOWN contains a
    # matched pair. UP has only a negative, so it contributes only across states.
    logits = np.array([5., -2., 4., 1., 3., 1., -1., 4., 6.], dtype=np.float32)
    labels = np.array([True, False, False, True, False, False, True, True, False])
    state = np.array([DOWN, UNKNOWN, DOWN, EXACT_ZERO, DOWN, EXACT_ZERO, UNKNOWN, DOWN, UP], dtype=np.int8)
    result = pair_decomposition(logits, labels, state)

    assert result == {
        "actual_DOWN_UP": [5, 4],
        "pooled": _cell(20, 9, 2, 9, .5),
        "within_state": _cell(6, 4, 2, 0, 5 / 6),
        "between_state": _cell(14, 5, 0, 9, 5 / 14),
        "by_state": {
            "DOWN": {"actual_DOWN_UP": [2, 2], **_cell(4, 3, 1, 0, 7 / 8)},
            "EXACT_ZERO": {"actual_DOWN_UP": [1, 1], **_cell(1, 0, 1, 0, .5)},
            "UP": {"actual_DOWN_UP": [1, 0], **_cell(0, 0, 0, 0, None)},
            "UNKNOWN": {"actual_DOWN_UP": [1, 1], **_cell(1, 1, 0, 0, 1.)},
        },
    }
    assert pair_decomposition(logits[::-1], labels[::-1], state[::-1]) == result


@pytest.mark.parametrize("rows", [0, 2])
def test_empty_or_one_class_support_has_no_auc(rows):
    result = pair_decomposition(np.zeros(rows, dtype=np.float64), np.ones(rows, dtype=np.bool_),
                                np.full(rows, UNKNOWN, dtype=np.int8))
    assert result["actual_DOWN_UP"] == [0, rows]
    assert result["by_state"]["UNKNOWN"]["actual_DOWN_UP"] == [0, rows]
    for key in ("pooled", "within_state", "between_state"):
        assert result[key] == _cell(0, 0, 0, 0, None)
