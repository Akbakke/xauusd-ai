from __future__ import annotations

import ast
from pathlib import Path

import pytest

from gx1.contracts.entry_model_native_signal_v1 import (
    MODEL_NATIVE_MANDATORY_SELECTED_FIELDS,
    MODEL_NATIVE_STRUCTURAL_AUX_LABEL_SIGNAL_CONTRACT,
    model_native_signal_contract_metadata,
)
from gx1.contracts.entry_structural_aux_label_signal_v1 import (
    STRUCTURAL_AUX_LABEL_SIGNAL_REQUIREMENTS,
    structural_aux_label_signal_contract_metadata,
)
from tests.model_native_signal_support import canonical_model_native_selected_fields


def test_every_structural_aux_requirement_is_code_owned_and_mandatory() -> None:
    mandatory = set(MODEL_NATIVE_MANDATORY_SELECTED_FIELDS)
    assert MODEL_NATIVE_STRUCTURAL_AUX_LABEL_SIGNAL_CONTRACT == (
        structural_aux_label_signal_contract_metadata(
            MODEL_NATIVE_MANDATORY_SELECTED_FIELDS
        )
    )
    for candidates in STRUCTURAL_AUX_LABEL_SIGNAL_REQUIREMENTS.values():
        # Schema v7 (2026-09-21, F-9): a candidate is a single column name or
        # the explicit ("difference", minuend, subtrahend) pair; both column
        # forms must be mandatory for the candidate to satisfy the label.
        satisfied = False
        for candidate in candidates:
            fields = (
                (candidate,)
                if isinstance(candidate, str)
                else tuple(candidate[1:])
            )
            if all(field in mandatory for field in fields):
                satisfied = True
        assert satisfied, candidates

    signal_contract = model_native_signal_contract_metadata(
        canonical_model_native_selected_fields()
    )
    assert signal_contract["structural_aux_label_signal_contract"] == (
        MODEL_NATIVE_STRUCTURAL_AUX_LABEL_SIGNAL_CONTRACT
    )


def test_structural_aux_contract_rejects_ranking_owned_prerequisite() -> None:
    mandatory = list(MODEL_NATIVE_MANDATORY_SELECTED_FIELDS)
    mandatory.remove("ctx_cont._v1h1_ema_diff")
    with pytest.raises(
        RuntimeError,
        match="STRUCTURAL_AUX_LABEL_SIGNAL_REQUIREMENTS_NOT_MANDATORY",
    ):
        structural_aux_label_signal_contract_metadata(mandatory)
