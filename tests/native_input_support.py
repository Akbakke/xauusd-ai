"""Made-up inputs that obey the rules of the 256 fields. Used by several tests. Moved here when the tests that owned them were archived."""

import numpy as np
import pandas as pd
import torch

from gx1.contracts.entry_model_native_input_normalization_v1 import MTF_SEMANTIC_CATEGORICAL_DOMAINS
from gx1.features import gc_native_context_v1 as gc_context
from gx1.features.basic_v1 import session_native_binary_event_fields
from gx1.features.htf_features import HTF_V4_MATRIX_CONTRACT, MULTI_TF_PER_BAR_FEATURES_V4, MULTI_TF_STRUCTURAL_BINARY_FEATURES_V4
from gx1.features.micro_structure_v1 import range_observation_binary_fields, range_observation_masking_pairs


def _valid_range_observation_input(raw: torch.Tensor, field_names) -> torch.Tensor:
    """Synthetic inputs obey source event/binary/range-storage contracts."""
    names = list(field_names)
    for name in (range_observation_binary_fields(names) | session_native_binary_event_fields(names)
                 | gc_context.binary_fields(names)):
        index = names.index(name)
        raw[..., index] = (raw[..., index] > 0).to(raw.dtype)
    for value, mask in range_observation_masking_pairs(names):
        raw[..., value] = torch.where(raw[..., mask] == 1,
            raw[..., value].clamp(0.0, 1.0), torch.zeros_like(raw[..., value]))
    for value, mask in gc_context.masking_pairs(names):
        raw[..., value] = torch.where(raw[..., mask] == 1, raw[..., value], torch.zeros_like(raw[..., value]))
    return raw


def _valid_observation_storage(values: np.ndarray, names) -> None:
    positions = {name: i for i, name in enumerate(names)}
    row = np.arange(len(values))
    binary = (gc_context.binary_fields(names) | range_observation_binary_fields(names)
              | session_native_binary_event_fields(names)
              | set(MULTI_TF_STRUCTURAL_BINARY_FEATURES_V4).intersection(names))
    for name in binary:
        # Preserve the distinct source-valid patterns already supplied by MTF fixtures.
        if not np.isin(values[:, positions[name]], (0.0, 1.0)).all():
            values[:, positions[name]] = row % 2
    for vi, mi in (*gc_context.masking_pairs(names), *range_observation_masking_pairs(names)):
        values[values[:, mi] == 0, vi] = 0


def _mtf_values(rows: int) -> np.ndarray:
    row = np.arange(rows, dtype=np.float32)[:, None]
    column = np.arange(len(MULTI_TF_PER_BAR_FEATURES_V4), dtype=np.float32)[None, :]
    values = (
        row * (np.float32(0.25) + (column % 7.0) * np.float32(0.01))
        + np.sin((row + column) * np.float32(0.17)).astype(np.float32)
    ).astype(np.float32)
    ema_stack = list(MULTI_TF_PER_BAR_FEATURES_V4).index("ema_stack_aligned_v2")
    values[:, ema_stack] = (np.arange(rows) % 3 - 1).astype(np.float32)
    for offset, name in enumerate(MULTI_TF_STRUCTURAL_BINARY_FEATURES_V4):
        index = list(MULTI_TF_PER_BAR_FEATURES_V4).index(name)
        values[:, index] = (np.arange(rows) % (offset + 2) == offset).astype(np.float32)
    # Every declared MTF semantic categorical must carry exact in-domain integers.
    for name, domain in MTF_SEMANTIC_CATEGORICAL_DOMAINS.items():
        position = list(MULTI_TF_PER_BAR_FEATURES_V4).index(name)
        values[:, position] = np.asarray(domain, dtype=np.float32)[np.arange(rows) % len(domain)]
    _valid_observation_storage(values, MULTI_TF_PER_BAR_FEATURES_V4)
    return values


def _mtf_frame(timestamps_ns: np.ndarray, values: np.ndarray, *, warmup_rows: int = 0) -> pd.DataFrame:
    index = pd.DatetimeIndex(np.asarray(timestamps_ns, dtype=np.int64).astype("datetime64[ns]"), tz="UTC")
    verified = np.ascontiguousarray(values, dtype=np.float32)
    frame = pd.DataFrame(verified, index=index, columns=MULTI_TF_PER_BAR_FEATURES_V4, copy=False)
    frame.attrs["ts_int64"] = np.ascontiguousarray(timestamps_ns, dtype=np.int64)
    frame.attrs["feats_np"] = verified
    frame.attrs["causal_warmup_rows"] = int(warmup_rows)
    frame.attrs["htf_feature_contract"] = HTF_V4_MATRIX_CONTRACT
    return frame
