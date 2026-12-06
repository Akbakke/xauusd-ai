"""Pure ablation: remove direct lower-MAE supervision, retain five terms / 7.

The seven original targets, diagnostic sums, validation, masks and support rule
remain intact. Lower outputs remain coupled to upper through the unchanged
decoder; they are not independently fitted lower conditional means here.
"""
from __future__ import annotations

import hashlib
import json

SCHEMA = "gx1_native_m5_low_adverse_no_direct_lower_loss_v1"
OBJECTIVE_IDENTITY = SCHEMA
ACTIVE_COLUMNS = (0, 1, 3, 4, 6)
REMOVED_COLUMNS = (2, 5)
LOSS_DIVISOR = 7


def objective_contract():
    from gx1.contracts.native_m5_low_adverse_targets_v1 import TARGET_NAMES
    value = {
        "schema_version": SCHEMA,
        "objective_identity": OBJECTIVE_IDENTITY,
        "target_names": list(TARGET_NAMES),
        "directly_supervised_columns": list(ACTIVE_COLUMNS),
        "removed_direct_supervision_columns": list(REMOVED_COLUMNS),
        "loss_divisor": LOSS_DIVISOR,
        "loss": "sum_j_in_ACTIVE(original_known_normalized_SSE_j/count_j)/original_7",
        "validation_and_all_seven_support_rule": "unchanged_original_masked_mse",
        "target_masks_and_statistics_changed": False,
        "physical_upper_equals_lower_plus_gap_squared": "unchanged",
        "lower_target_information_in_initialization": "retained_matched_original_factory",
        "lower_output_role": "unidentified_upper_decomposition_not_fitted_lower_conditional_mean",
        "canonical_seven_coordinate_loss": "detached_diagnostic_comparison_only",
        "input_target_or_model_construction": False,
        "training_admitted": False,
    }
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {**value, "contract_sha256": hashlib.sha256(raw).hexdigest()}


def masked_mse_without_direct_lower(prediction_atr, target_atr, target_known, fit_rms_atr):
    """Use original validation; form only the five retained positive terms / 7."""
    import torch
    from gx1.models.native_m5_low_adverse_mean_v1 import WIDTH, masked_mse
    if WIDTH != LOSS_DIVISOR:
        raise ValueError("M5_NO_DIRECT_LOWER_ORIGINAL_WIDTH")
    original = masked_mse(prediction_atr, target_atr, target_known, fit_rms_atr)
    canonical = original["loss"]
    if canonical is None:
        loss = None
    else:
        counts = original["known_counts"]
        loss = torch.stack(tuple(original["loss_sums"][j] / counts[j]
                                 for j in ACTIVE_COLUMNS)).sum() / LOSS_DIVISOR
    return {**original, "loss": loss,
            "objective_identity": OBJECTIVE_IDENTITY,
            "objective_contract": objective_contract(),
            "canonical_comparison_loss": None if canonical is None else canonical.detach(),
            "canonical_comparison_loss_role": "detached_seven_coordinate_diagnostic_not_training_loss"}
