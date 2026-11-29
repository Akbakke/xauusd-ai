"""Immutable shared TRAIN-only input normalization for Entry and Exit.

The model consumes raw, finite XAU feature tensors. This contract fits the
shared local encoder on the deduplicated physical M5+M1 TRAIN union, context on
the Entry+Exit TRAIN decision union, and MTF surfaces on actual +5m/+1m route
consumption. A field receives an identity transform only when a contract owner
DECLARES its complete categorical or structural-binary domain; every other
field -- including a field whose fit window happens to show two values -- is
median-centered, robustly scaled, then mapped by an invertible ``asinh``. No
tail observation is clipped, saturated or collapsed onto a boundary.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np

from gx1.contracts.entry_model_native_signal_v1 import (
    MODEL_NATIVE_CTX_CAT_DOMAINS,
)
from gx1.features.htf_features import (
    MULTI_TF_STRUCTURAL_BINARY_FEATURES_V4,
    MULTI_TF_TIMEFRAMES,
)

from gx1.contracts.entry_model_native_training_objective_v1 import (
    ENTRY_ONLY_DYNAMIC_M5_PATH_TRAINING_PHASE, JOINT_FITTED_Q_TRAINING_PHASE,
    require_entry_training_phase,
)

from gx1.features import gc_native_field_catalog_v1 as _gc_context
from gx1.features import micro_structure_v1 as _micro_context
from gx1.features.basic_v1 import session_native_binary_event_fields

SCHEMA_VERSION = "entry_model_native_input_normalization_v11"
NATIVE_M5_NORMALIZATION_SCHEMA = 'gx1_native_m5_input_normalization_v2'
NATIVE_M5_FULL_GC_NORMALIZATION_SCHEMA = 'gx1_native_m5_full_gc_input_normalization_v1'
NATIVE_GC_UNOBSERVED_UNIT_SOURCE = 'native_gc_unobserved_declared_source_unit'
NATIVE_GC_RARE_UNIT_SOURCE = 'native_gc_unestimable_dispersion_declared_source_unit'
NATIVE_M5_TRAIN_FIT_CUTOFF_NS = 1780272000000000000  # 2026-06-01T00:00:00Z, exclusive TRAIN ceiling
TRANSFORM = "shared_entry_exit_train_only_median_raw_iqr_asinh_v7"
FIT_POPULATION = "unique_physical_train_rows_entry_exit_union_v2"
DYNAMIC_M5_FIT_POPULATION = "unique_physical_train_rows_entry_only_dynamic_m5_path_v1"


def normalization_fit_population_for_phase(entry_training_phase: str) -> str:
    phase = require_entry_training_phase(entry_training_phase, context="ENTRY_NORMALIZATION")
    return (DYNAMIC_M5_FIT_POPULATION
            if phase == ENTRY_ONLY_DYNAMIC_M5_PATH_TRAINING_PHASE else FIT_POPULATION)

CONTINUOUS_TRANSFORM = "asinh_affine_invertible_non_saturating"
FIT_COLUMN_CHUNK = 32
FIT_ROW_CHUNK = 4096
FIT_MAX_WORKING_BLOCK_BYTES = 128 * 1024 * 1024
EXPECTED_SURFACES = (
    "signal",
    "ctx_cont",
    "mtf_m5",
    "mtf_m15",
    "mtf_h1",
    "mtf_h4",
    "mtf_d1",
)
EXPECTED_TFS = MULTI_TF_TIMEFRAMES
CTX_CAT_DOMAINS = MODEL_NATIVE_CTX_CAT_DOMAINS
SIGNAL_SEMANTIC_CATEGORICAL_DOMAINS = {
    "smc_swing_state": (0, 1, 2, 3, 4),
}
CTX_CONT_SEMANTIC_CATEGORICAL_DOMAINS: dict[str, tuple[int, ...]] = {}
# 2026-09-21 (F-18): the per-TF surface carries the same four-state pivot
# enum the local lane has always had (mtf_smc_structure_bias mapped state 1
# and state 2 both to 0.0 on 38.8% of measured M5 rows).  Same domain, same
# embedding consumption, one categorical convention across both lanes.
MTF_SEMANTIC_CATEGORICAL_DOMAINS: dict[str, tuple[int, ...]] = {
    "mtf_smc_swing_state": (0, 1, 2, 3, 4),
}
MTF_SEMANTIC_BINARY_FIELDS = frozenset(
    MULTI_TF_STRUCTURAL_BINARY_FEATURES_V4
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LINEAGE_KEYS = {
    "dataset_run_id",
    "train_parquet_path",
    "train_parquet_sha256",
    "train_manifest_path",
    "train_manifest_sha256",
    "train_row_count",
    "entry_train_decision_row_count",
    "exit_train_decision_row_count",
    "local_fit_row_count",
    "context_fit_row_count",
    "val_fit_row_count",
    "test_fit_row_count",
    "train_time_min_utc",
    "train_time_max_utc",
    "m5_prebuilt_path",
    "m5_prebuilt_sha256",
    "mtf_cache_manifest_path",
    "mtf_cache_manifest_sha256",
    "mtf_builder_version",
    "mtf_feature_names_sha256",
    "per_tf_seq_lens",
    "per_tf_shift_seconds",
    "per_tf_fit_windows",
}


@dataclass(frozen=True)
class MatrixPopulationPart:
    """One physical matrix plus an optional sorted unique row selection.

    A fit may contain several physically distinct sources (Entry M5 and Exit
    M1).  Keeping the source matrix and row indices separate lets the fit owner
    scan the exact union repeatedly without concatenating a multi-gigabyte
    matrix in RAM.
    """

    values: Any
    row_indices: Any = None
    source: str = ""


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


SIGNED_TERNARY_UNIT_SCALE_SOURCE = 'semantic_signed_ternary_unit_scale'
NATIVE_M5_BOUNDED_UNIT_SOURCE = 'native_m5_bounded_unestimable_dispersion_source_unit'


def signed_ternary_unit_fields(surface):
    """Exact htf_features EMA-stack numeric domains; never inferred from samples."""
    aliases = tuple(tf.lower() + '_ema_stack_aligned_v2' for tf in EXPECTED_TFS)
    if surface == 'signal':
        return tuple('ctx_cont.' + name for name in aliases)
    if surface == 'ctx_cont':
        return aliases
    if surface in tuple('mtf_' + tf.lower() for tf in EXPECTED_TFS):
        return ('ema_stack_aligned_v2',)
    return ()


def signed_ternary_unit_contract():
    payload = {
        'schema_version': 'native_m5_signed_ema_stack_units_v1',
        'formula_owner': 'gx1.features.htf_features.compute_per_bar_features_v4',
        'formula': 'strict_bull_EMA20_50_100_200:+1_strict_bear:-1_other:0',
        'domain': [-1, 0, 1], 'center': 0, 'scale': 1,
        'transform': 'asinh_numeric_not_binary_or_categorical',
        'fields_by_surface': {surface: list(signed_ternary_unit_fields(surface))
                              for surface in EXPECTED_SURFACES},
    }
    return {**payload, 'contract_sha256': _canonical_sha256(payload)}


def native_m5_binary_fields(surface, field_names):
    from gx1.features.entry_model_native_feature_layers_v1 import model_native_m5_local_per_bar_exact_aliases
    pairs = model_native_m5_local_per_bar_exact_aliases()
    local = {name for name, native in pairs if native in MTF_SEMANTIC_BINARY_FIELDS}
    if surface == 'signal':
        declared = local
    elif surface == 'ctx_cont':
        declared = {name.removeprefix('ctx_cont.') for name in local if name.startswith('ctx_cont.')}
    elif surface in tuple('mtf_' + tf.lower() for tf in EXPECTED_TFS):
        declared = MTF_SEMANTIC_BINARY_FIELDS
    else:
        declared = set()
    return set(field_names).intersection(declared)


def native_m5_bounded_unit_contract():
    payload={'schema_version':'native_m5_named_bounded_dispersion_unit_v1',
        'fields_by_surface':{'mtf_m5':{'geomchan_apex_proximity':{
            'lower':0.,'upper':1.,'unit_scale':1.,
            'formula_owner':'gx1.features.trendline_registry_v1._channel_block',
            'formula':'min(max(1-apex_distance/sequence_length,0),1)'}}},
        'eligibility':'empirical_IQR_and_MAD_failed_with_exactly_one_positive_deviation',
        'center':'TRAIN_median','dispersion_estimate':None,
        'transform':'asinh_continuous_not_binary_or_constant',
        'unit_origin':'complete_code_owned_bounded_range_not_observed_event_size'}
    return {**payload,'contract_sha256':_canonical_sha256(payload)}


def native_m5_input_domain_contract():
    from gx1.features.entry_model_native_feature_layers_v1 import model_native_m5_local_per_bar_exact_aliases
    pairs = model_native_m5_local_per_bar_exact_aliases()
    local = [name for name, native in pairs if native in MTF_SEMANTIC_BINARY_FIELDS]
    payload = {'schema_version': 'native_m5_exact_owner_input_domains_v2',
        'signed_ternary': signed_ternary_unit_contract(),
        'named_bounded_dispersion_units':native_m5_bounded_unit_contract(),
        'binary_domain': [0, 1], 'binary_transform': 'identity_center_0_scale_1',
        'binary_same_M5_aliases': [[name, native] for name, native in pairs if name in local],
        'binary_fields_by_surface': {'signal': local,
            'ctx_cont': [name.removeprefix('ctx_cont.') for name in local if name.startswith('ctx_cont.')],
            **{'mtf_' + tf.lower(): sorted(MTF_SEMANTIC_BINARY_FIELDS) for tf in EXPECTED_TFS}},
        'continuous_constants': 'fail_closed_without_declared_source_units',
        'observation_inference_used': False}
    return {**payload, 'contract_sha256': _canonical_sha256(payload)}


def _field_names_sha256(field_names: Sequence[str]) -> str:
    return _canonical_sha256([str(name) for name in field_names])


def _parse_utc(value: Any, *, field: str) -> datetime:
    text = str(value or "").strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_TIMESTAMP_INVALID] field={field}"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_TIMESTAMP_NOT_UTC] field={field}"
        )
    return parsed


def _require_lineage(
    value: Mapping[str, Any], *, fit_population: str = FIT_POPULATION,
) -> dict[str, Any]:
    if fit_population not in (FIT_POPULATION, DYNAMIC_M5_FIT_POPULATION):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_FIT_POPULATION_INVALID]")
    entry_only = fit_population == DYNAMIC_M5_FIT_POPULATION
    if not isinstance(value, Mapping) or set(value) != _LINEAGE_KEYS:
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_LINEAGE_SCHEMA_INVALID]")
    data = dict(value)
    if not str(data["dataset_run_id"]).strip():
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_DATASET_RUN_ID_MISSING]")
    for field in (
        "train_parquet_path",
        "train_manifest_path",
        "m5_prebuilt_path",
        "mtf_cache_manifest_path",
        "mtf_builder_version",
    ):
        if not str(data[field]).strip():
            raise RuntimeError(
                f"[ENTRY_INPUT_NORMALIZATION_LINEAGE_FIELD_MISSING] field={field}"
            )
    for field in (
        "train_parquet_sha256",
        "train_manifest_sha256",
        "m5_prebuilt_sha256",
        "mtf_cache_manifest_sha256",
        "mtf_feature_names_sha256",
    ):
        if _SHA256_RE.fullmatch(str(data[field])) is None:
            raise RuntimeError(
                f"[ENTRY_INPUT_NORMALIZATION_LINEAGE_SHA_INVALID] field={field}"
            )
    population_counts = (
        "train_row_count",
        "entry_train_decision_row_count",
        "exit_train_decision_row_count",
        "local_fit_row_count",
        "context_fit_row_count",
    )
    if any(
        isinstance(data[field], bool)
        or not isinstance(data[field], int)
        or int(data[field]) < (2 if field != "exit_train_decision_row_count" else (0 if entry_only else 1))
        for field in population_counts
    ):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_TRAIN_ROWS_INVALID]")
    if entry_only and data["exit_train_decision_row_count"] != 0:
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_ENTRY_ONLY_EXIT_ROWS_FORBIDDEN]")
    if (
        int(data["context_fit_row_count"])
        != int(data["entry_train_decision_row_count"])
        + int(data["exit_train_decision_row_count"])
        or int(data["train_row_count"]) != int(data["context_fit_row_count"])
        or int(data["local_fit_row_count"])
        < int(data["context_fit_row_count"])
    ):
        raise RuntimeError(
            "[ENTRY_INPUT_NORMALIZATION_SHARED_POPULATION_COUNT_INVALID]"
        )
    if data["val_fit_row_count"] != 0 or data["test_fit_row_count"] != 0:
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_OOS_FIT_ROWS_FORBIDDEN]")
    time_min = _parse_utc(data["train_time_min_utc"], field="train_time_min_utc")
    time_max = _parse_utc(data["train_time_max_utc"], field="train_time_max_utc")
    if time_min > time_max:
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_TRAIN_TIME_ORDER_INVALID]")
    seq_lens = data["per_tf_seq_lens"]
    shifts = data["per_tf_shift_seconds"]
    windows = data["per_tf_fit_windows"]
    if (
        not isinstance(seq_lens, Mapping)
        or set(seq_lens) != set(EXPECTED_TFS)
        or not isinstance(shifts, Mapping)
        or set(shifts) != set(EXPECTED_TFS)
        or not isinstance(windows, Mapping)
        or set(windows) != set(EXPECTED_TFS)
    ):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_MTF_LINEAGE_INVALID]")
    for tf in EXPECTED_TFS:
        if (
            isinstance(seq_lens[tf], bool)
            or int(seq_lens[tf]) < 1
            or isinstance(shifts[tf], bool)
            or int(shifts[tf]) < 1
        ):
            raise RuntimeError(
                f"[ENTRY_INPUT_NORMALIZATION_MTF_PARAMETER_INVALID] tf={tf}"
            )
        window = windows[tf]
        expected_window_keys = {
            "left_index_inclusive",
            "right_index_exclusive",
            "selected_unique_row_count",
            "selected_row_indices_sha256",
            "selected_row_values_sha256",
            "time_min_utc",
            "time_max_utc",
        }
        if not isinstance(window, Mapping) or set(window) != expected_window_keys:
            raise RuntimeError(
                f"[ENTRY_INPUT_NORMALIZATION_MTF_WINDOW_SCHEMA_INVALID] tf={tf}"
            )
        left = window["left_index_inclusive"]
        right = window["right_index_exclusive"]
        count = window["selected_unique_row_count"]
        if (
            isinstance(left, bool)
            or isinstance(right, bool)
            or isinstance(count, bool)
            or int(left) < 0
            or int(right) <= int(left)
            or int(count) < 2
            or int(count) > int(right) - int(left)
        ):
            raise RuntimeError(
                f"[ENTRY_INPUT_NORMALIZATION_MTF_WINDOW_INDEX_INVALID] tf={tf}"
            )
        if _SHA256_RE.fullmatch(
            str(window["selected_row_indices_sha256"])
        ) is None:
            raise RuntimeError(
                "[ENTRY_INPUT_NORMALIZATION_MTF_WINDOW_SELECTION_HASH_INVALID] "
                f"tf={tf}"
            )
        if _SHA256_RE.fullmatch(
            str(window["selected_row_values_sha256"])
        ) is None:
            raise RuntimeError(
                "[ENTRY_INPUT_NORMALIZATION_MTF_WINDOW_VALUES_HASH_INVALID] "
                f"tf={tf}"
            )
        window_min = _parse_utc(window["time_min_utc"], field=f"{tf}.time_min")
        window_max = _parse_utc(window["time_max_utc"], field=f"{tf}.time_max")
        if window_min > window_max:
            raise RuntimeError(
                f"[ENTRY_INPUT_NORMALIZATION_MTF_WINDOW_TIME_INVALID] tf={tf}"
            )
    return data


def _require_aliases(
    aliases: Sequence[Mapping[str, Any]],
    *,
    signal: Mapping[str, Any],
    ctx_cont: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not isinstance(aliases, (list, tuple)):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_ALIASES_INVALID]")
    normalized: list[dict[str, Any]] = []
    expected_keys = {
        "signal_field",
        "signal_index",
        "ctx_cont_field",
        "ctx_cont_index",
        "specialist",
    }
    seen_signal: set[int] = set()
    seen_ctx: set[int] = set()
    signal_names = list(signal["field_names"])
    ctx_names = list(ctx_cont["field_names"])
    signal_center = np.asarray(signal["center"], dtype=np.float32)
    signal_scale = np.asarray(signal["scale"], dtype=np.float32)
    signal_binary = np.asarray(signal["binary_mask"], dtype=np.uint8)
    signal_categorical = np.asarray(signal["categorical_mask"], dtype=np.uint8)
    ctx_center = np.asarray(ctx_cont["center"], dtype=np.float32)
    ctx_scale = np.asarray(ctx_cont["scale"], dtype=np.float32)
    ctx_binary = np.asarray(ctx_cont["binary_mask"], dtype=np.uint8)
    ctx_categorical = np.asarray(
        ctx_cont["categorical_mask"], dtype=np.uint8
    )
    for raw in aliases:
        if not isinstance(raw, Mapping) or set(raw) != expected_keys:
            raise RuntimeError(
                "[ENTRY_INPUT_NORMALIZATION_ALIAS_SCHEMA_INVALID]"
            )
        alias = dict(raw)
        signal_index = alias["signal_index"]
        ctx_index = alias["ctx_cont_index"]
        if (
            isinstance(signal_index, bool)
            or isinstance(ctx_index, bool)
            or not isinstance(signal_index, int)
            or not isinstance(ctx_index, int)
            or signal_index < 0
            or signal_index >= len(signal_names)
            or ctx_index < 0
            or ctx_index >= len(ctx_names)
            or signal_index in seen_signal
            or ctx_index in seen_ctx
            or alias["signal_field"] != signal_names[signal_index]
            or alias["ctx_cont_field"] != ctx_names[ctx_index]
            or alias["signal_field"] != f"ctx_cont.{alias['ctx_cont_field']}"
            or not str(alias["specialist"]).strip()
        ):
            raise RuntimeError(
                "[ENTRY_INPUT_NORMALIZATION_ALIAS_IDENTITY_INVALID]"
            )
        if (
            signal_center[signal_index].tobytes() != ctx_center[ctx_index].tobytes()
            or signal_scale[signal_index].tobytes() != ctx_scale[ctx_index].tobytes()
            or signal_binary[signal_index] != ctx_binary[ctx_index]
            or signal_categorical[signal_index] != ctx_categorical[ctx_index]
            or signal["scale_source"][signal_index]
            != ctx_cont["scale_source"][ctx_index]
            or (
                signal["categorical_domains"].get(alias["signal_field"])
                != ctx_cont["categorical_domains"].get(alias["ctx_cont_field"])
            )
        ):
            raise RuntimeError(
                "[ENTRY_INPUT_NORMALIZATION_ALIAS_STATS_NOT_SHARED] "
                f"signal={alias['signal_field']} ctx={alias['ctx_cont_field']}"
            )
        if (signal.get('native_gc_unfitted_dispersion_estimates',{}).get(alias['signal_field'])
            != ctx_cont.get('native_gc_unfitted_dispersion_estimates',{}).get(alias['ctx_cont_field'])):
            raise RuntimeError('NATIVE_GC_ALIAS_DISPERSION_PROOF_NOT_SHARED')
        seen_signal.add(signal_index)
        seen_ctx.add(ctx_index)
        normalized.append(alias)
    if normalized != sorted(normalized, key=lambda item: item["signal_index"]):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_ALIAS_ORDER_INVALID]")
    ctx_lookup = {name: index for index, name in enumerate(ctx_names)}
    expected_pairs = [
        (signal_index, ctx_lookup[signal_field.removeprefix("ctx_cont.")])
        for signal_index, signal_field in enumerate(signal_names)
        if signal_field.startswith("ctx_cont.")
        and signal_field.removeprefix("ctx_cont.") in ctx_lookup
    ]
    observed_pairs = [
        (int(alias["signal_index"]), int(alias["ctx_cont_index"]))
        for alias in normalized
    ]
    if observed_pairs != expected_pairs:
        raise RuntimeError(
            "[ENTRY_INPUT_NORMALIZATION_ALIAS_COVERAGE_INVALID] "
            f"observed={len(observed_pairs)} expected={len(expected_pairs)}"
        )
    return normalized


def _stats_sha256(
    *,
    field_names: Sequence[str],
    center: np.ndarray,
    scale: np.ndarray,
    binary_mask: np.ndarray,
    categorical_mask: np.ndarray,
    categorical_domains: Mapping[str, Sequence[int]],
    train_transformed_min: np.ndarray,
    train_transformed_max: np.ndarray,
    zero_support_profile_sha256: str | None = None,
    unobserved_units_profile_sha256: str | None = None,
    observed_fit_counts: Sequence[int] | None = None,
    native_gc_domain_contract_sha256: str | None = None,
    scale_source: Sequence[str] | None = None,
    native_gc_dispersion_estimates: Mapping[str, Any] | None = None,
    native_bounded_unit_dispersion_estimates: Mapping[str, Any] | None = None,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"entry_model_native_input_normalization_surface_v3_asinh\0")
    digest.update(CONTINUOUS_TRANSFORM.encode("ascii") + b"\0")
    digest.update(bytes.fromhex(_field_names_sha256(field_names)))
    digest.update(np.ascontiguousarray(center, dtype="<f4").tobytes(order="C"))
    digest.update(np.ascontiguousarray(scale, dtype="<f4").tobytes(order="C"))
    digest.update(np.ascontiguousarray(binary_mask, dtype=np.uint8).tobytes(order="C"))
    digest.update(
        np.ascontiguousarray(categorical_mask, dtype=np.uint8).tobytes(order="C")
    )
    digest.update(
        np.ascontiguousarray(
            train_transformed_min,
            dtype="<f8",
        ).tobytes(order="C")
    )
    digest.update(
        np.ascontiguousarray(
            train_transformed_max,
            dtype="<f8",
        ).tobytes(order="C")
    )
    digest.update(
        json.dumps(
            {
                str(name): [int(item) for item in domain]
                for name, domain in categorical_domains.items()
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    if scale_source is not None:
        bounded = [i for i, source in enumerate(scale_source) if source == "source_bounded_unit_scale"]
        if bounded:
            digest.update(b"source_bounded_unit_scale\0")
            digest.update(np.ascontiguousarray(bounded, dtype="<i4").tobytes())
    if zero_support_profile_sha256 is not None:
        digest.update(b"research_structural_zero\0" + bytes.fromhex(zero_support_profile_sha256))
    if unobserved_units_profile_sha256 is not None:
        if observed_fit_counts is None or len(observed_fit_counts) != len(field_names):
            raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_COUNTS")
        digest.update(b"research_unobserved_units\0" + bytes.fromhex(unobserved_units_profile_sha256))
        digest.update(np.ascontiguousarray(observed_fit_counts, dtype="<i8").tobytes())
    if native_gc_domain_contract_sha256 is not None:
        digest.update(b'native_gc_units\0' + bytes.fromhex(native_gc_domain_contract_sha256))
        digest.update(np.ascontiguousarray(observed_fit_counts,dtype='<i8').tobytes())
        digest.update(json.dumps({'scale_source':list(scale_source),
            'unfitted_dispersion_estimates':native_gc_dispersion_estimates},sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    if native_bounded_unit_dispersion_estimates is not None:
        digest.update(b'native_M5_named_bounded_dispersion\0'+json.dumps(native_bounded_unit_dispersion_estimates,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    return digest.hexdigest()


def fit_ctx_cat_contract(
    values: Any,
    *,
    field_names: Sequence[str],
) -> dict[str, Any]:
    parts, population_rows, width = _as_population_parts(
        values,
        surface="ctx_cat",
    )
    names = [str(name) for name in field_names]
    if names != list(CTX_CAT_DOMAINS) or int(width) != len(names):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_CTX_CAT_FIELDS_INVALID]")
    observed_counts: dict[str, dict[str, int]] = {
        name: {str(value): 0 for value in CTX_CAT_DOMAINS[name]}
        for name in names
    }
    observed_rows = 0
    for numeric in _iter_population_column_blocks(
        parts,
        start=0,
        stop=width,
    ):
        if (
            not np.isfinite(numeric).all()
            or not np.equal(numeric, np.floor(numeric)).all()
        ):
            raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_CTX_CAT_VALUE_INVALID]")
        for index, name in enumerate(names):
            domain = CTX_CAT_DOMAINS[name]
            values_i = numeric[:, index].astype(np.int64)
            if not np.isin(values_i, domain).all():
                raise RuntimeError(
                    f"[ENTRY_INPUT_NORMALIZATION_CTX_CAT_DOMAIN_INVALID] field={name}"
                )
            for value in domain:
                observed_counts[name][str(value)] += int(
                    np.count_nonzero(values_i == value)
                )
        observed_rows += int(numeric.shape[0])
    if observed_rows != population_rows:
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_CTX_CAT_SCAN_MISMATCH]")
    payload = {
        "policy": "categorical_embedding_no_numeric_transform",
        "field_names": names,
        "field_names_sha256": _field_names_sha256(names),
        "fit_row_count": int(population_rows),
        "domains": {
            name: list(CTX_CAT_DOMAINS[name])
            for name in names
        },
        "observed_train_counts": observed_counts,
    }
    payload["contract_sha256"] = _canonical_sha256(payload)
    return payload


def require_ctx_cat_contract(
    value: Mapping[str, Any],
    *,
    field_names: Sequence[str],
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_CTX_CAT_CONTRACT_MISSING]")
    data = dict(value)
    expected_keys = {
        "policy",
        "field_names",
        "field_names_sha256",
        "fit_row_count",
        "domains",
        "observed_train_counts",
        "contract_sha256",
    }
    names = [str(name) for name in field_names]
    if (
        set(data) != expected_keys
        or data["policy"] != "categorical_embedding_no_numeric_transform"
        or names != list(CTX_CAT_DOMAINS)
        or data["field_names"] != names
        or data["field_names_sha256"] != _field_names_sha256(names)
        or int(data["fit_row_count"]) < 2
        or data["domains"]
        != {name: list(CTX_CAT_DOMAINS[name]) for name in names}
    ):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_CTX_CAT_CONTRACT_INVALID]")
    counts = data["observed_train_counts"]
    if not isinstance(counts, Mapping) or set(counts) != set(names):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_CTX_CAT_COUNTS_INVALID]")
    for name in names:
        expected_count_keys = {str(value) for value in CTX_CAT_DOMAINS[name]}
        field_counts = counts[name]
        if (
            not isinstance(field_counts, Mapping)
            or set(field_counts) != expected_count_keys
            or any(
                isinstance(count, bool) or int(count) < 0
                for count in field_counts.values()
            )
            or sum(int(count) for count in field_counts.values())
            != int(data["fit_row_count"])
        ):
            raise RuntimeError(
                f"[ENTRY_INPUT_NORMALIZATION_CTX_CAT_COUNTS_INVALID] field={name}"
            )
    without_hash = dict(data)
    observed_hash = str(without_hash.pop("contract_sha256") or "")
    if observed_hash != _canonical_sha256(without_hash):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_CTX_CAT_HASH_MISMATCH]")
    return data


def _as_population_parts(
    values: Any,
    *,
    surface: str,
) -> tuple[list[tuple[np.ndarray, np.ndarray | None, str]], int, int]:
    """Validate one bounded fit population without concatenating its sources."""

    if isinstance(values, MatrixPopulationPart):
        raw_parts = [values]
    elif (
        isinstance(values, (list, tuple))
        and values
        and all(isinstance(item, MatrixPopulationPart) for item in values)
    ):
        raw_parts = list(values)
    elif (
        isinstance(values, (list, tuple))
        and values
        and all(np.asarray(item).ndim == 2 for item in values)
    ):
        raw_parts = [
            MatrixPopulationPart(item, source=f"{surface}:{index}")
            for index, item in enumerate(values)
        ]
    else:
        raw_parts = [MatrixPopulationPart(values, source=surface)]

    normalized: list[tuple[np.ndarray, np.ndarray | None, str]] = []
    width: int | None = None
    total_rows = 0
    for part_index, part in enumerate(raw_parts):
        matrix = np.asarray(part.values)
        if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
            raise RuntimeError(
                f"[ENTRY_INPUT_NORMALIZATION_MATRIX_INVALID] "
                f"surface={surface} part={part_index} shape={tuple(matrix.shape)}"
            )
        if not np.issubdtype(matrix.dtype, np.number):
            raise RuntimeError(
                f"[ENTRY_INPUT_NORMALIZATION_MATRIX_DTYPE_INVALID] "
                f"surface={surface} part={part_index} dtype={matrix.dtype}"
            )
        if width is None:
            width = int(matrix.shape[1])
        elif int(matrix.shape[1]) != width:
            raise RuntimeError(
                f"[ENTRY_INPUT_NORMALIZATION_MATRIX_WIDTH_MISMATCH] "
                f"surface={surface} part={part_index} "
                f"observed={int(matrix.shape[1])} expected={width}"
            )
        indices: np.ndarray | None = None
        if part.row_indices is not None:
            raw_indices = np.asarray(part.row_indices)
            if (
                raw_indices.ndim != 1
                or raw_indices.size < 1
                or not np.issubdtype(raw_indices.dtype, np.integer)
            ):
                raise RuntimeError(
                    f"[ENTRY_INPUT_NORMALIZATION_ROW_SELECTION_INVALID] "
                    f"surface={surface} part={part_index}"
                )
            indices = np.asarray(raw_indices, dtype=np.int64)
            if (
                int(indices[0]) < 0
                or int(indices[-1]) >= int(matrix.shape[0])
                or np.any(np.diff(indices) <= 0)
            ):
                raise RuntimeError(
                    f"[ENTRY_INPUT_NORMALIZATION_ROW_SELECTION_INVALID] "
                    f"surface={surface} part={part_index}"
                )
            selected_rows = int(indices.size)
        else:
            selected_rows = int(matrix.shape[0])
        normalized.append((matrix, indices, str(part.source or surface)))
        total_rows += selected_rows
    if total_rows < 2 or width is None:
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_MATRIX_INVALID] "
            f"surface={surface} rows={total_rows}"
        )
    return normalized, total_rows, width


def _iter_population_column_blocks(
    parts: Sequence[tuple[np.ndarray, np.ndarray | None, str]],
    *,
    start: int,
    stop: int,
    row_chunk: int = FIT_ROW_CHUNK,
    dtype: np.dtype[Any] = np.dtype(np.float64),
):
    for matrix, indices, _source in parts:
        selected_rows = int(matrix.shape[0]) if indices is None else int(indices.size)
        for row_start in range(0, selected_rows, int(row_chunk)):
            row_stop = min(selected_rows, row_start + int(row_chunk))
            if indices is None:
                raw = matrix[row_start:row_stop, start:stop]
            else:
                raw = matrix[indices[row_start:row_stop], start:stop]
            yield np.asarray(raw, dtype=dtype)


def _materialize_population_columns(
    parts: Sequence[tuple[np.ndarray, np.ndarray | None, str]],
    *,
    total_rows: int,
    start: int,
    stop: int,
) -> np.ndarray:
    block = np.empty((int(total_rows), int(stop - start)), dtype=np.float64)
    offset = 0
    for source_block in _iter_population_column_blocks(
        parts,
        start=start,
        stop=stop,
    ):
        next_offset = offset + int(source_block.shape[0])
        block[offset:next_offset] = source_block
        offset = next_offset
    if offset != int(total_rows):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_POPULATION_SCAN_MISMATCH]")
    return block


def _population_transformed_extrema(
    parts: Sequence[tuple[np.ndarray, np.ndarray | None, str]],
    *,
    width: int,
    field_names: Sequence[str],
    center: np.ndarray,
    scale: np.ndarray,
    binary_mask: np.ndarray,
    categorical_mask: np.ndarray,
    column_chunk: int,
    native_gc_domain: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure exact TRAIN output support, including source-owned hard masks."""

    transformed_min = np.full(int(width), np.inf, dtype=np.float64)
    transformed_max = np.full(int(width), -np.inf, dtype=np.float64)
    for start in range(0, int(width), int(column_chunk)):
        stop = min(int(width), start + int(column_chunk))
        for block in _iter_population_column_blocks(
            parts,
            start=start,
            stop=stop,
        ):
            if not np.isfinite(block).all():
                raise RuntimeError(
                    "[ENTRY_INPUT_NORMALIZATION_NONFINITE] "
                    f"field_offset={start}"
                )
            transformed = (
                block - center[start:stop].astype(np.float64)
            ) / scale[start:stop].astype(np.float64)
            identity = np.logical_or(
                binary_mask[start:stop].astype(bool),
                categorical_mask[start:stop].astype(bool),
            )
            if identity.any():
                transformed[:, identity] = block[:, identity]
            continuous = ~identity
            if continuous.any():
                transformed[:, continuous] = np.arcsinh(
                    transformed[:, continuous]
                )
            if not np.isfinite(transformed).all():
                raise RuntimeError(
                    "[ENTRY_INPUT_NORMALIZATION_TRANSFORM_NONFINITE] "
                    f"field_offset={start}"
                )
            transformed_min[start:stop] = np.minimum(
                transformed_min[start:stop],
                transformed.min(axis=0),
            )
            transformed_max[start:stop] = np.maximum(
                transformed_max[start:stop],
                transformed.max(axis=0),
            )
    observation_pairs = dict((
        *(native_gc_masking_pairs(field_names) if native_gc_domain else _gc_context.masking_pairs(field_names)),
        *_micro_context.range_observation_masking_pairs(field_names),
    ))
    population_rows = sum(
        len(matrix) if indices is None else len(indices)
        for matrix, indices, _source in parts
    )
    for value_index, mask_index in observation_pairs.items():
        raw_value = _materialize_population_columns(parts, total_rows=population_rows,
            start=value_index, stop=value_index + 1)[:, 0]
        mask = _materialize_population_columns(parts, total_rows=population_rows,
            start=mask_index, stop=mask_index + 1)[:, 0]
        if not np.isin(mask, (0.0, 1.0)).all() or np.any(raw_value[mask == 0.0] != 0.0):
            raise RuntimeError('ENTRY_INPUT_OBSERVATION_MASKED_STORAGE_INVALID')
        if binary_mask[value_index] or categorical_mask[value_index]:
            transformed = raw_value.copy()
        else:
            transformed = np.arcsinh(
                (raw_value - float(center[value_index])) / float(scale[value_index])
            )
        transformed[mask == 0.0] = 0.0
        transformed_min[value_index] = transformed.min()
        transformed_max[value_index] = transformed.max()

    if (
        not np.isfinite(transformed_min).all()
        or not np.isfinite(transformed_max).all()
        or np.any(transformed_min > transformed_max)
    ):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_TRAIN_SUPPORT_INVALID]")
    return transformed_min, transformed_max


def fit_surface_normalization(
    values: Any,
    *,
    surface: str,
    field_names: Sequence[str],
    row_count: int | None = None,
    column_chunk: int = FIT_COLUMN_CHUNK,
    semantic_categorical_domains: Mapping[str, Sequence[int]] | None = None,
    semantic_binary_fields: Sequence[str] | None = None,
    semantic_signed_ternary_units: bool = False,
    native_gc_domain: bool = False,
    semantic_native_bounded_units: bool = False,
    allow_constant_train_fields: bool = False,
    allow_unobserved_train_fields: bool = False,
    zero_support_profile: Mapping[str, Any] | None = None,
    unobserved_units_profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit an invertible robust transform without materializing the matrix.

    The input may be a memmap.  Columns are copied in small chunks so fitting
    the full TRAIN snapshot does not create another multi-gigabyte array.
    Continuous values use ``asinh((x - median) / scale)``. The scale is the
    raw TRAIN IQR, falling back only when that exact IQR is zero to the median
    strictly-positive deviation observed in TRAIN. There is no numeric floor,
    quantile cap, clipping or saturated-mask exception.
    """

    parts, population_rows, width = _as_population_parts(
        values,
        surface=surface,
    )
    if type(native_gc_domain) is not bool or (native_gc_domain and any((zero_support_profile,unobserved_units_profile,allow_constant_train_fields,allow_unobserved_train_fields))):
        raise RuntimeError('NATIVE_GC_NORMALIZATION_POLICY_CONFLICT')
    native_specs = _native_gc_specs() if native_gc_domain else {}
    if type(semantic_native_bounded_units) is not bool:
        raise RuntimeError('NATIVE_M5_BOUNDED_UNIT_POLICY_FLAG')
    bounded_specs=native_m5_bounded_unit_contract()['fields_by_surface'].get(surface,{}) if semantic_native_bounded_units else {}
    bounded_dispersion={}
    native_unfitted = {}
    native_dispersion = {}
    names = [str(name) for name in field_names]
    if (
        not names
        or any(not name for name in names)
        or len(names) != len(set(names))
        or len(names) != int(width)
    ):
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_FIELDS_INVALID] "
            f"surface={surface} fields={len(names)} width={int(width)}"
        )
    structural = {}
    profile_sha = None
    if zero_support_profile is not None:
        from gx1.contracts import entry_native_direction_prefix_normalization_v1 as prefix
        spec = prefix.require_december_zero_support_profile(zero_support_profile)
        profile_sha = spec["contract_sha256"]
        if (allow_unobserved_train_fields or surface not in spec["surfaces"]
                or _field_names_sha256(names) != spec["field_names_sha256"][surface]):
            raise RuntimeError("ENTRY_INPUT_RESEARCH_ZERO_SUPPORT_SURFACE")
        structural = {e["value_index"]: e["field"] for e in spec["surfaces"][surface]}
    unit_columns, units_profile_sha = {}, None
    if unobserved_units_profile is not None:
        from gx1.contracts import entry_native_direction_prefix_units_v1 as units
        if zero_support_profile is not None or allow_unobserved_train_fields is not False:
            raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_PROFILE_CONFLICT")
        spec = units.require_prefix_units_profile(unobserved_units_profile)
        unit_columns = units.prefix_units_surface_columns(spec, surface=surface, field_names=names)
        if unit_columns:
            units_profile_sha = spec["contract_sha256"]
    if row_count is not None and int(row_count) != int(population_rows):
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_ROW_COUNT_MISMATCH] "
            f"surface={surface} declared={int(row_count)} "
            f"observed={int(population_rows)}"
        )
    if isinstance(column_chunk, bool) or int(column_chunk) < 1:
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_CHUNK_INVALID] {column_chunk!r}"
        )

    max_columns_by_budget = max(
        1,
        int(FIT_MAX_WORKING_BLOCK_BYTES) // (int(population_rows) * 8),
    )
    effective_column_chunk = min(int(column_chunk), max_columns_by_budget)
    center = np.empty(width, dtype=np.float32)
    scale = np.empty(width, dtype=np.float32)
    binary_mask = np.zeros(width, dtype=np.uint8)
    categorical_mask = np.zeros(width, dtype=np.uint8)
    scale_source: list[str] = [""] * width
    if type(allow_constant_train_fields) is not bool:
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_CONSTANT_POLICY_INVALID]")
    if type(allow_unobserved_train_fields) is not bool:
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_UNOBSERVED_POLICY_INVALID]")
    observed_fit_counts = ([int(population_rows)] * width
                           if allow_unobserved_train_fields or units_profile_sha is not None or native_gc_domain else None)
    categorical_domains = {
        str(name): tuple(int(value) for value in domain)
        for name, domain in (semantic_categorical_domains or {}).items()
    }
    if semantic_binary_fields is None:
        binary_fields = (
            set(MTF_SEMANTIC_BINARY_FIELDS).intersection(names)
            if str(surface).startswith("mtf_")
            else _gc_context.binary_fields(names)
        )
    else:
        binary_fields = {str(name) for name in semantic_binary_fields} | _gc_context.binary_fields(names)
    binary_fields |= _micro_context.range_observation_binary_fields(names)
    binary_fields |= session_native_binary_event_fields(names)
    # New GC histories retain source-declared first-retouch event units; legacy surfaces stay unchanged.
    if str(surface) in ("gc_mtf_m5", "gc_mtf_m15", "gc_mtf_h1", "gc_mtf_h4", "gc_mtf_d1"):
        binary_fields |= _gc_context.mtf_history_binary_fields(names)
    if (
        not set(categorical_domains).issubset(names)
        or not binary_fields.issubset(names)
        or binary_fields.intersection(categorical_domains)
        or any(
            not domain or len(domain) != len(set(domain))
            for domain in categorical_domains.values()
        )
        # A declared domain must be the exact 0-based range ``0..len-1``.
        # Origin (rule 2a): every consumer of a declared domain builds
        # ``nn.Embedding(len(domain), d_model)`` and indexes it with the RAW
        # field value cast by ``.long()`` -- entry_v10_ctx_hybrid_transformer
        # does this for the signal surface, for the per-specialist ctx_cont
        # nominal block and for every MTF lane. A domain such as (-1, 0, 1)
        # passes every other check here and in the runtime value guard (which
        # compares against ``min(domain)``/``max(domain)``), then indexes an
        # embedding table out of range. Fail at declaration instead.
        or any(
            tuple(domain) != tuple(range(len(domain)))
            for domain in categorical_domains.values()
        )
    ):
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_CATEGORICAL_FIELDS_INVALID] "
            f"surface={surface}"
        )

    if type(semantic_signed_ternary_units) is not bool:
        raise RuntimeError('ENTRY_INPUT_NORMALIZATION_SIGNED_UNIT_POLICY_INVALID')
    signed_fields = set(signed_ternary_unit_fields(surface)) if semantic_signed_ternary_units else set()
    observation_pairs = dict((*(native_gc_masking_pairs(names) if native_gc_domain else _gc_context.masking_pairs(names)), *_micro_context.range_observation_masking_pairs(names)))
    for index, entry in unit_columns.items():
        if (observation_pairs.get(index) != entry["mask_index"]
                or (names[index] in binary_fields) != entry["binary"]
                or names[index] in categorical_domains):
            raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_COLUMN_DOMAIN:" + names[index])
    for start in range(0, width, effective_column_chunk):
        stop = min(width, start + effective_column_chunk)
        block = _materialize_population_columns(
            parts,
            total_rows=population_rows,
            start=start,
            stop=stop,
        )
        if not np.isfinite(block).all():
            bad = np.argwhere(~np.isfinite(block))[0]
            raise RuntimeError(
                "[ENTRY_INPUT_NORMALIZATION_NONFINITE] "
                f"surface={surface} row={int(bad[0])} "
                f"field={names[start + int(bad[1])]}"
            )
        if structural and any(start <= i < stop for i in structural):
            # Structurally excluded source values have no empirical quantiles, even on their zero storage.
            active = [i - start for i in range(start, stop) if i not in structural]
            quantiles = np.empty((3, stop - start), dtype=np.float64)
            if active:
                quantiles[:, active] = np.quantile(block[:, active], [0.25, 0.5, 0.75], axis=0)
            q25, median, q75 = quantiles
        else:
            q25, median, q75 = np.quantile(block, [0.25, 0.5, 0.75], axis=0)
        for local in range(stop - start):
            index = start + local
            column = block[:, local]
            if index in observation_pairs:
                mask_index = observation_pairs[index]
                observed = (block[:, mask_index - start] if start <= mask_index < stop else
                    _materialize_population_columns(parts, total_rows=population_rows,
                        start=mask_index, stop=mask_index + 1)[:, 0])
                if not np.isin(observed, (0.0, 1.0)).all() or np.any(column[observed == 0.0] != 0.0):
                    raise RuntimeError('ENTRY_INPUT_OBSERVATION_MASKED_STORAGE_INVALID')
                column = column[observed == 1.0]
                if observed_fit_counts is not None:
                    observed_fit_counts[index] = int(len(column))
                if index in structural:
                    if len(column):
                        raise RuntimeError("ENTRY_INPUT_RESEARCH_FIELD_OBSERVED:" + names[index])
                    # The coordinate is masked on every use. These are fixed operator constants, never fitted estimates.
                    center[index], scale[index] = 0., 1.
                    binary_mask[index] = int(names[index] in binary_fields)
                    scale_source[index] = prefix.DECEMBER_ZERO_SCALE_SOURCE
                    continue
                if index in unit_columns:
                    if len(column):
                        raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_FIELD_OBSERVED:" + names[index])
                    # These exact source units are not estimates. Preserve the
                    # original mask and later values; no structural projection.
                    center[index], scale[index] = 0., 1.
                    binary_mask[index] = int(unit_columns[index]["binary"])
                    scale_source[index] = ("semantic_binary_identity" if unit_columns[index]["binary"]
                                           else units.UNIT_SCALE_SOURCE)
                    continue
                if len(column) == 0:
                    if native_gc_domain:
                        spec = native_specs.get(names[index].removeprefix('ctx_cont.'))
                        if spec is None:
                            raise RuntimeError('NATIVE_GC_UNKNOWN_WITHOUT_SOURCE_UNIT:' + names[index])
                        center[index],scale[index] = 0.,_native_gc_declared_unit(spec)
                        binary_mask[index] = int(names[index] in binary_fields)
                        scale_source[index] = ('semantic_binary_identity' if binary_mask[index] else NATIVE_GC_UNOBSERVED_UNIT_SOURCE)
                        native_unfitted[names[index]] = None
                        continue
                    if not allow_unobserved_train_fields:
                        raise RuntimeError('ENTRY_INPUT_NO_PHYSICAL_TRAIN_OBSERVATIONS:' + names[index])
                    # Prefix-only opt-in: these are declared units/domains, not
                    # estimates from masked zeros or later observations.
                    center[index] = np.float32(0.0)
                    scale[index] = np.float32(1.0)
                    if names[index] in binary_fields:
                        binary_mask[index] = np.uint8(1)
                        scale_source[index] = "semantic_binary_identity"
                    elif names[index] in categorical_domains:
                        categorical_mask[index] = np.uint8(1)
                        scale_source[index] = "categorical_embedding_identity"
                    else:
                        scale_source[index] = "unobserved_prefix_unit_scale"
                    continue
                q25[local], median[local], q75[local] = np.quantile(column, [0.25, 0.5, 0.75])
            if names[index] in signed_fields:
                if not np.isin(column, (-1., 0., 1.)).all():
                    raise RuntimeError('ENTRY_INPUT_NORMALIZATION_SIGNED_TERNARY_DOMAIN_INVALID:' + names[index])
                center[index], scale[index] = 0., 1.
                scale_source[index] = SIGNED_TERNARY_UNIT_SCALE_SOURCE
                continue
            if names[index] in binary_fields:
                if not np.logical_or(column == 0.0, column == 1.0).all():
                    raise RuntimeError(
                        "[ENTRY_INPUT_NORMALIZATION_BINARY_DOMAIN_INVALID] "
                        f"surface={surface} field={names[index]}"
                    )
                center[index] = np.float32(0.0)
                scale[index] = np.float32(1.0)
                binary_mask[index] = np.uint8(1)
                scale_source[index] = "semantic_binary_identity"
                continue
            if names[index] in categorical_domains:
                domain = categorical_domains[names[index]]
                if (
                    not np.equal(column, np.floor(column)).all()
                    or not np.isin(column.astype(np.int64), domain).all()
                ):
                    raise RuntimeError(
                        "[ENTRY_INPUT_NORMALIZATION_CATEGORICAL_DOMAIN_INVALID] "
                        f"surface={surface} field={names[index]}"
                    )
                center[index] = np.float32(0.0)
                scale[index] = np.float32(1.0)
                categorical_mask[index] = np.uint8(1)
                scale_source[index] = "categorical_embedding_identity"
                continue
            if (allow_constant_train_fields or index in observation_pairs) and np.all(column == column[0]):
                # Explicit finite-prefix mode: dispersion is not estimable.
                # Retain raw feature units, TRAIN center and invertible asinh;
                # do not infer a binary domain, clip later values, invent
                # observations or use later data to obtain a nonzero scale.
                center[index] = np.float32(column[0])
                scale[index] = np.float32(1.0)
                scale_source[index] = "constant_train_unit_scale"
                continue
            # v7 (2026-08-19): the sample-inferred binary branch is REMOVED.
            # It read ``all(x in {0,1}) and any(x==0) and any(x==1)`` off the
            # fit window and stamped ``binary_mask``, which
            # ``apply_surface_normalization`` and the runtime encoder then
            # enforce as a hard {0,1} domain for the life of the bundle. That
            # made a window statistic into immutable bundle state with no
            # declared origin (rule 2a) and no way to fail closed (rule 18).
            #
            # PROVEN FROM SOURCE: ``ema_stack_aligned_v2`` emits exactly
            # {-1.0, 0.0, +1.0} post-warmup -- htf_features fills every defined
            # row with 0.0, then ``stack[bull] = 1`` / ``stack[bear] = -1`` over
            # two mutually exclusive strict EMA orderings. Three further signed
            # ternaries share that construction: ``mtf_level_retest_hold_signed``
            # and ``mtf_level_retest_fail_signed`` (level_registry_v1, a pure
            # ``(s > 0) - (s < 0)`` sign extraction), and the five ctx_cont
            # projections ``{tf}_ema_stack_aligned_v2`` of the first field.
            # REPORTED MEASUREMENT, not taken by this change (operator, on the
            # declared TRAIN window 2025-06-01..2026-05-31): the two
            # ``ema_stack`` names observed only {0, +1} there, were fitted as
            # binary, and the first D1 bear stack at serve raised
            # [ENTRY_INPUT_NORMALIZATION_BINARY_VALUE_INVALID] instead of
            # producing a decision -- so the system could not emit any Entry
            # action, not even FLAT, in a daily downtrend. Which of the signed
            # ternaries is captured depends only on which sign the window
            # happens to contain, which is the defect, not the field.
            #
            # No sample-inferred branch replaces it. A field uses identity only
            # where a contract owner DECLARES its exact domain above; everything
            # else takes the continuous branch below. Two properties of that branch are
            # proven from the algebra, not assumed:
            #   * it is injective on two points (a positive affine map followed
            #     by the strictly increasing asinh), so no evidence is lost and
            #     the first Linear layer absorbs the change of units; and
            #   * a two-valued column with at least two minority observations
            #     has a positive empirical scale. A single minority event is
            #     intentionally UNSCALEABLE unless its source declares a unit.
            # Removing this exception is what rule 2b permits; inferring a
            # domain from a sample is what it forbids.
            field_center = np.float32(median[local])
            field_scale = np.float32(q75[local] - q25[local])
            source = "raw_iqr"
            if not np.isfinite(field_scale) or field_scale <= np.float32(0.0):
                deviations = np.abs(column - float(field_center))
                positive = deviations[deviations > 0.0]
                # A scale supported by a single deviating observation is not
                # a statistic: one large TRAIN event would become the
                # denominator and asinh-flatten the whole column for the
                # bundle's life. Require at least two positive deviations —
                # the same minimum-support convention the sizing ECDF already
                # enforces (unique >= 2); below it the field is UNSCALEABLE.
                if positive.size >= 2:
                    field_scale = np.float32(np.median(positive))
                    source = "median_positive_abs_deviation"
            if (not np.isfinite(field_scale) or field_scale <= np.float32(0.0)) and (
                allow_constant_train_fields and unobserved_units_profile is not None
                and surface == "mtf_m5" and names[index] == "geomchan_apex_proximity"
                and positive.size == 1 and field_center == 0.0
            ):
                # trendline_registry_v1._channel_block clamps this exact field
                # to [0,1]. One observed TRAIN event cannot set an empirical
                # denominator; one full source unit is fixed and invertible.
                if np.any(column < 0.0) or np.any(column > 1.0):
                    raise RuntimeError("ENTRY_INPUT_SOURCE_BOUNDED_UNIT_DOMAIN_INVALID")
                field_center, field_scale = np.float32(0.0), np.float32(1.0)
                source = "source_bounded_unit_scale"
            if (not np.isfinite(field_scale) or field_scale <= np.float32(0.0)) and names[index] in bounded_specs and positive.size == 1:
                spec=bounded_specs[names[index]]
                if np.any(column<spec['lower']) or np.any(column>spec['upper']):
                    raise RuntimeError('NATIVE_M5_BOUNDED_UNIT_DOMAIN:'+names[index])
                field_scale=np.float32(spec['unit_scale'])
                source=NATIVE_M5_BOUNDED_UNIT_SOURCE
                bounded_dispersion[names[index]]={'dispersion_estimate':None,
                    'positive_deviations':int(positive.size),'observed_rows':int(len(column))}
            if (not np.isfinite(field_scale) or field_scale <= np.float32(0.0)) and native_gc_domain and index in observation_pairs and positive.size < 2:
                spec = native_specs.get(names[index].removeprefix('ctx_cont.'))
                if spec is not None:
                    field_scale = np.float32(_native_gc_declared_unit(spec))
                    source = NATIVE_GC_RARE_UNIT_SOURCE
                    native_dispersion[names[index]] = {'dispersion_estimate':None,
                        'positive_deviations':int(positive.size),'observed_rows':int(len(column))}
            if not np.isfinite(field_scale) or field_scale <= np.float32(0.0):
                raise RuntimeError(
                    "[ENTRY_INPUT_NORMALIZATION_UNSCALEABLE] "
                    f"surface={surface} field={names[index]} "
                    f"center={float(field_center)!r} scale={float(field_scale)!r}"
                )
            center[index] = field_center
            scale[index] = field_scale
            scale_source[index] = source

    if (
        not np.isfinite(center).all()
        or not np.isfinite(scale).all()
        or not (scale > np.float32(0.0)).all()
    ):
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_FLOAT32_STATS_INVALID] surface={surface}"
        )
    transformed_min, transformed_max = _population_transformed_extrema(
        parts,
        width=width,
        field_names=names,
        center=center,
        scale=scale,
        binary_mask=binary_mask,
        categorical_mask=categorical_mask,
        column_chunk=effective_column_chunk, native_gc_domain=native_gc_domain,
    )

    stats_hash = _stats_sha256(
        field_names=names,
        center=center,
        scale=scale,
        binary_mask=binary_mask,
        categorical_mask=categorical_mask,
        categorical_domains=categorical_domains,
        train_transformed_min=transformed_min,
        train_transformed_max=transformed_max,
        zero_support_profile_sha256=profile_sha,
        unobserved_units_profile_sha256=units_profile_sha,
        observed_fit_counts=observed_fit_counts if units_profile_sha is not None or native_gc_domain else None,
        native_gc_domain_contract_sha256=native_m5_gc_domain_contract()['contract_sha256'] if native_gc_domain else None,
        scale_source=scale_source,
        native_gc_dispersion_estimates=native_dispersion if native_gc_domain else None,
        native_bounded_unit_dispersion_estimates=bounded_dispersion or None,
    )
    result = {
        "surface": str(surface),
        "continuous_transform": CONTINUOUS_TRANSFORM,
        "field_count": width,
        "field_names": names,
        "field_names_sha256": _field_names_sha256(names),
        "fit_row_count": int(population_rows),
        "center": [float(value) for value in center],
        "scale": [float(value) for value in scale],
        "binary_mask": [int(value) for value in binary_mask],
        "binary_field_count": int(binary_mask.sum()),
        "categorical_mask": [int(value) for value in categorical_mask],
        "categorical_field_count": int(categorical_mask.sum()),
        "categorical_domains": {
            name: list(domain) for name, domain in categorical_domains.items()
        },
        "scale_source": scale_source,
        "train_transformed_min": [float(value) for value in transformed_min],
        "train_transformed_max": [float(value) for value in transformed_max],
        "stats_sha256": stats_hash,
    }
    if profile_sha is not None:
        result["zero_support_profile_sha256"] = profile_sha
        result["unfitted_estimates"] = {name: None for name in structural.values()}
    if allow_unobserved_train_fields:
        result["allow_unobserved_train_fields"] = True
        result["observed_fit_counts"] = observed_fit_counts
    if units_profile_sha is not None:
        result["unobserved_units_profile_sha256"] = units_profile_sha
        result["unfitted_estimates"] = {entry["field"]: None for entry in unit_columns.values()}
        result["observed_fit_counts"] = observed_fit_counts
    if bounded_dispersion:
        result['native_bounded_unit_dispersion_estimates']=bounded_dispersion
    if native_gc_domain:
        result['native_gc_domain_contract_sha256'] = native_m5_gc_domain_contract()['contract_sha256']
        result['observed_fit_counts'] = observed_fit_counts
        result['native_gc_unfitted_estimates'] = native_unfitted
        result['native_gc_unfitted_dispersion_estimates'] = native_dispersion
    return result


def require_surface_normalization(
    value: Mapping[str, Any],
    *,
    surface: str,
    field_names: Sequence[str],
    unobserved_units_profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_SURFACE_MISSING] surface={surface}"
        )
    data = dict(value)
    native_domain = data.get('native_domain_contract_sha256')
    native_gc_sha = data.get('native_gc_domain_contract_sha256')
    native_gc_domain = native_gc_sha is not None
    native_gc_specs = None

    def validation_gc_specs():
        nonlocal native_gc_specs
        if native_gc_specs is None:
            native_gc_specs = _native_gc_specs()
        return native_gc_specs

    if native_gc_domain and (unobserved_units_profile is not None or native_gc_sha != native_m5_gc_domain_contract()['contract_sha256']):
        raise RuntimeError('NATIVE_GC_SURFACE_DOMAIN_POLICY')
    if native_domain is not None and native_domain != native_m5_input_domain_contract()['contract_sha256']:
        raise RuntimeError('NATIVE_M5_NORMALIZATION_SURFACE_DOMAIN_POLICY')
    expected_keys = {
        "surface",
        "continuous_transform",
        "field_count",
        "field_names",
        "field_names_sha256",
        "fit_row_count",
        "center",
        "scale",
        "binary_mask",
        "binary_field_count",
        "categorical_mask",
        "categorical_field_count",
        "categorical_domains",
        "scale_source",
        "train_transformed_min",
        "train_transformed_max",
        "stats_sha256",
    }
    if native_domain is not None:
        expected_keys.add('native_domain_contract_sha256')
    bounded_proof=data.get('native_bounded_unit_dispersion_estimates')
    if bounded_proof is not None:
        expected_keys.add('native_bounded_unit_dispersion_estimates')
    if native_gc_domain:
        expected_keys.update(('native_gc_domain_contract_sha256','observed_fit_counts','native_gc_unfitted_estimates','native_gc_unfitted_dispersion_estimates'))
        if 'native_gc_statistics_source' in data:
            if surface != 'ctx_cont' or data['native_gc_statistics_source'] != 'signal_alias':
                raise RuntimeError('NATIVE_GC_STATISTICS_SOURCE')
            expected_keys.add('native_gc_statistics_source')
    structural = {}
    profile_sha = data.get("zero_support_profile_sha256")
    if profile_sha is not None:
        from gx1.contracts import entry_native_direction_prefix_normalization_v1 as prefix
        spec = prefix.december_zero_support_profile()
        if (profile_sha != spec["contract_sha256"] or surface not in spec["surfaces"]
                or _field_names_sha256(field_names) != spec["field_names_sha256"][surface]):
            raise RuntimeError("ENTRY_INPUT_RESEARCH_ZERO_SUPPORT_BINDING")
        structural = {e["value_index"]: e for e in spec["surfaces"][surface]}
        if data.get("unfitted_estimates") != {e["field"]: None for e in structural.values()}:
            raise RuntimeError("ENTRY_INPUT_RESEARCH_ZERO_SUPPORT_ESTIMATES")
        expected_keys.update(("zero_support_profile_sha256", "unfitted_estimates"))
    unit_columns = {}
    units_profile_sha = data.get("unobserved_units_profile_sha256")
    observed_fit_counts = None
    if units_profile_sha is not None and unobserved_units_profile is None:
        raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_OPT_IN_REQUIRED")
    if unobserved_units_profile is not None:
        from gx1.contracts import entry_native_direction_prefix_units_v1 as units
        if profile_sha is not None:
            raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_PROFILE_CONFLICT")
        spec = units.require_prefix_units_profile(unobserved_units_profile)
        unit_columns = units.prefix_units_surface_columns(spec, surface=surface, field_names=field_names)
        if (units_profile_sha != (spec["contract_sha256"] if unit_columns else None)):
            raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_BINDING")
        if unit_columns:
            if data.get("unfitted_estimates") != {e["field"]: None for e in unit_columns.values()}:
                raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_ESTIMATES")
            observed_fit_counts = data.get("observed_fit_counts")
            rows = data.get("fit_row_count")
            if (type(rows) is not int or not isinstance(observed_fit_counts, list)
                    or len(observed_fit_counts) != len(field_names)
                    or any(type(n) is not int or n < 0 or n > rows for n in observed_fit_counts)):
                raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_COUNTS")
            pairs = dict((*_gc_context.masking_pairs(field_names),
                          *_micro_context.range_observation_masking_pairs(field_names)))
            for index, count in enumerate(observed_fit_counts):
                if ((index in unit_columns and count != 0)
                        or (index not in unit_columns and count == 0)
                        or (index not in pairs and count != rows)):
                    raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_COUNTS")
            if any(pairs.get(i) != e["mask_index"] for i, e in unit_columns.items()):
                raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_COLUMN_DOMAIN")
            expected_keys.update(("unobserved_units_profile_sha256", "unfitted_estimates", "observed_fit_counts"))
    if set(data) != expected_keys:
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_SURFACE_SCHEMA_INVALID] "
            f"surface={surface} missing={sorted(expected_keys - set(data))} "
            f"extra={sorted(set(data) - expected_keys)}"
        )
    names = [str(name) for name in field_names]
    if (
        data["surface"] != surface
        or data["continuous_transform"] != CONTINUOUS_TRANSFORM
        or data["field_names"] != names
        or int(data["field_count"]) != len(names)
        or data["field_names_sha256"] != _field_names_sha256(names)
        or int(data["fit_row_count"]) < 2
    ):
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_SURFACE_IDENTITY_INVALID] surface={surface}"
        )
    center = np.asarray(data["center"], dtype=np.float32)
    scale = np.asarray(data["scale"], dtype=np.float32)
    binary_mask = np.asarray(data["binary_mask"], dtype=np.uint8)
    categorical_mask = np.asarray(data["categorical_mask"], dtype=np.uint8)
    categorical_domains = data["categorical_domains"]
    scale_source = [str(item) for item in data["scale_source"]]
    transformed_min = np.asarray(data["train_transformed_min"], dtype=np.float64)
    transformed_max = np.asarray(data["train_transformed_max"], dtype=np.float64)
    expected_shape = (len(names),)
    if (
        center.shape != expected_shape
        or scale.shape != expected_shape
        or binary_mask.shape != expected_shape
        or categorical_mask.shape != expected_shape
        or len(scale_source) != len(names)
        or transformed_min.shape != expected_shape
        or transformed_max.shape != expected_shape
        or not np.isfinite(center).all()
        or not np.isfinite(scale).all()
        or not (scale > 0.0).all()
        or not np.isin(binary_mask, [0, 1]).all()
        or not np.isin(categorical_mask, [0, 1]).all()
        or np.logical_and(binary_mask, categorical_mask).any()
        or int(binary_mask.sum()) != int(data["binary_field_count"])
        or int(categorical_mask.sum()) != int(data["categorical_field_count"])
        or not isinstance(categorical_domains, Mapping)
        or set(categorical_domains)
        != {names[index] for index in np.flatnonzero(categorical_mask)}
        or not np.isfinite(transformed_min).all()
        or not np.isfinite(transformed_max).all()
        or np.any(transformed_min > transformed_max)
    ):
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_SURFACE_VALUES_INVALID] surface={surface}"
        )
    expected_binary_fields = (
        set(MTF_SEMANTIC_BINARY_FIELDS).intersection(names)
        if str(surface).startswith("mtf_")
        else _gc_context.binary_fields(names)
    )
    expected_binary_fields |= _micro_context.range_observation_binary_fields(names)
    expected_binary_fields |= session_native_binary_event_fields(names)
    # New GC histories retain source-declared first-retouch event units; legacy surfaces stay unchanged.
    if str(surface) in ("gc_mtf_m5", "gc_mtf_m15", "gc_mtf_h1", "gc_mtf_h4", "gc_mtf_d1"):
        expected_binary_fields |= _gc_context.mtf_history_binary_fields(names)
    if native_domain is not None:
        expected_binary_fields = native_m5_binary_fields(surface, names)
    if native_gc_domain:
        expected_binary_fields = native_gc_binary_fields(surface,names)
    observed_binary_fields = {
        names[index] for index in np.flatnonzero(binary_mask)
    }
    if observed_binary_fields != expected_binary_fields:
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_BINARY_CONTRACT_INVALID] "
            f"surface={surface} "
            f"expected={sorted(expected_binary_fields)} "
            f"observed={sorted(observed_binary_fields)}"
        )
    if native_gc_domain:
        observed_fit_counts = data['observed_fit_counts']
        if (not isinstance(observed_fit_counts,list) or len(observed_fit_counts)!=len(names)
            or any(type(n) is not int or n<0 or n>data['fit_row_count'] for n in observed_fit_counts)):
            raise RuntimeError('NATIVE_GC_OBSERVED_FIT_COUNTS')
        pairs = native_gc_masking_pairs(names)
        expected_unfitted = {names[vi]:None for vi,mi in pairs if observed_fit_counts[vi]==0
            and (scale_source[vi]==NATIVE_GC_UNOBSERVED_UNIT_SOURCE or binary_mask[vi])}
        if data['native_gc_unfitted_estimates'] != expected_unfitted:
            raise RuntimeError('NATIVE_GC_UNFITTED_ESTIMATES')
        dispersion=data['native_gc_unfitted_dispersion_estimates']
        rare={name for name,source in zip(names,scale_source) if source==NATIVE_GC_RARE_UNIT_SOURCE}
        if not isinstance(dispersion,Mapping) or set(dispersion)!=rare:
            raise RuntimeError('NATIVE_GC_DISPERSION_ESTIMATES')
        pair_values = {vi for vi,mi in (*pairs,*_micro_context.range_observation_masking_pairs(names))}
        if any(count != data['fit_row_count'] for i,count in enumerate(observed_fit_counts) if i not in pair_values):
            raise RuntimeError('NATIVE_GC_UNMASKED_COUNTS')
    bounded_tags={name for name,source in zip(names,scale_source) if source==NATIVE_M5_BOUNDED_UNIT_SOURCE}
    if bounded_tags or bounded_proof is not None:
        if (native_domain is None or not isinstance(bounded_proof,Mapping)
            or not bounded_tags or set(bounded_proof)!=bounded_tags):
            raise RuntimeError('NATIVE_M5_BOUNDED_UNIT_PROOF')
    for index in range(len(names)):
        is_binary = bool(binary_mask[index])
        is_categorical = bool(categorical_mask[index])
        if scale_source[index] == NATIVE_M5_BOUNDED_UNIT_SOURCE:
            spec=native_m5_bounded_unit_contract()['fields_by_surface'].get(surface,{}).get(names[index])
            proof=bounded_proof[names[index]]
            if (spec is None or is_binary or is_categorical
                or not isinstance(proof,Mapping) or set(proof)!={'dispersion_estimate','positive_deviations','observed_rows'}
                or proof['dispersion_estimate'] is not None or type(proof['positive_deviations']) is not int
                or proof['positive_deviations']!=1 or type(proof['observed_rows']) is not int
                or proof['observed_rows']!=data['fit_row_count'] or proof['observed_rows']<3
                or scale[index]!=np.float32(spec['unit_scale'])
                or not spec['lower']<=center[index]<=spec['upper']
                or transformed_min[index]<float(np.arcsinh((spec['lower']-float(center[index]))/float(scale[index])))
                or transformed_max[index]>float(np.arcsinh((spec['upper']-float(center[index]))/float(scale[index])))):
                raise RuntimeError('NATIVE_M5_BOUNDED_UNIT_CONTRACT')
        if scale_source[index] == NATIVE_GC_UNOBSERVED_UNIT_SOURCE:
            if (not native_gc_domain or observed_fit_counts[index] != 0 or is_binary or is_categorical
                or center[index] != 0. or scale[index] != np.float32(_native_gc_declared_unit(validation_gc_specs()[names[index].removeprefix('ctx_cont.')]))
                or transformed_min[index] != 0. or transformed_max[index] != 0.
                or names[index] not in data['native_gc_unfitted_estimates']):
                raise RuntimeError('NATIVE_GC_DECLARED_UNIT_CONTRACT')
            continue
        if scale_source[index] == NATIVE_GC_RARE_UNIT_SOURCE:
            spec=validation_gc_specs().get(names[index].removeprefix('ctx_cont.')) if native_gc_domain else None
            proof=data.get('native_gc_unfitted_dispersion_estimates',{}).get(names[index])
            if (spec is None or is_binary or is_categorical
                or scale[index] != np.float32(_native_gc_declared_unit(spec))
                or not isinstance(proof,Mapping) or set(proof)!={'dispersion_estimate','positive_deviations','observed_rows'}
                or proof['dispersion_estimate'] is not None or type(proof['positive_deviations']) is not int
                or proof['positive_deviations']!=1 or type(proof['observed_rows']) is not int or proof['observed_rows']<2
                or (data.get('native_gc_statistics_source')!='signal_alias' and proof['observed_rows']!=observed_fit_counts[index])):
                raise RuntimeError('NATIVE_GC_RARE_SOURCE_UNIT_CONTRACT')
        if index in unit_columns:
            entry = unit_columns[index]
            mask = entry["mask_index"]
            expected_source = "semantic_binary_identity" if entry["binary"] else units.UNIT_SCALE_SOURCE
            if (is_categorical or is_binary != entry["binary"] or scale_source[index] != expected_source
                    or center[index] != 0. or scale[index] != 1.
                    or any(transformed_min[j] != 0. or transformed_max[j] != 0. for j in (index, mask))):
                raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_CONSTANTS")
            continue
        if index in structural:
            mask = structural[index]["mask_index"]
            if (is_categorical or scale_source[index] != prefix.DECEMBER_ZERO_SCALE_SOURCE
                    or center[index] != 0. or scale[index] != 1.
                    or any(transformed_min[j] != 0. or transformed_max[j] != 0. for j in (index, mask))):
                raise RuntimeError("ENTRY_INPUT_RESEARCH_ZERO_SUPPORT_CONSTANTS")
            continue
        if is_binary:
            if (
                center[index] != np.float32(0.0)
                or scale[index] != np.float32(1.0)
                or scale_source[index] != "semantic_binary_identity"
                or transformed_min[index] not in (0.0, 1.0)
                or transformed_max[index] not in (0.0, 1.0)
            ):
                raise RuntimeError(
                    "[ENTRY_INPUT_NORMALIZATION_BINARY_CONTRACT_INVALID] "
                    f"surface={surface} field={names[index]}"
                )
        if is_categorical:
            domain = categorical_domains.get(names[index])
            if (
                center[index] != np.float32(0.0)
                or scale[index] != np.float32(1.0)
                or scale_source[index] != "categorical_embedding_identity"
                or not isinstance(domain, list)
                or not domain
                or any(isinstance(item, bool) or not isinstance(item, int) for item in domain)
                or len(domain) != len(set(domain))
                # Same 0-based-range requirement the fit enforces: the runtime
                # encoder indexes an ``nn.Embedding(len(domain), d_model)`` with
                # the raw value, so a stored domain outside ``0..len-1`` is an
                # out-of-range table lookup, not a strict-load failure.
                or domain != list(range(len(domain)))
            ):
                raise RuntimeError(
                    f"[ENTRY_INPUT_NORMALIZATION_CATEGORICAL_CONTRACT_INVALID] "
                    f"surface={surface} field={names[index]}"
                )
            if (
                transformed_min[index] not in domain
                or transformed_max[index] not in domain
            ):
                raise RuntimeError(
                    "[ENTRY_INPUT_NORMALIZATION_CATEGORICAL_TRAIN_SUPPORT_INVALID] "
                    f"surface={surface} field={names[index]}"
                )
        signed_unit = scale_source[index] == SIGNED_TERNARY_UNIT_SCALE_SOURCE
        if signed_unit and (
            names[index] not in signed_ternary_unit_fields(surface)
            or is_binary or is_categorical or center[index] != 0. or scale[index] != 1.
            or transformed_min[index] not in (-float(np.arcsinh(1.)), 0., float(np.arcsinh(1.)))
            or transformed_max[index] not in (-float(np.arcsinh(1.)), 0., float(np.arcsinh(1.)))
        ):
            raise RuntimeError('ENTRY_INPUT_NORMALIZATION_SIGNED_UNIT_CONTRACT_INVALID')
        bounded_unit = scale_source[index] == "source_bounded_unit_scale"
        if bounded_unit and (
            surface != "mtf_m5" or names[index] != "geomchan_apex_proximity"
            or unobserved_units_profile is None or is_binary or is_categorical
            or center[index] != 0. or scale[index] != 1.
            or transformed_min[index] != 0.
            or not 0. < transformed_max[index] <= float(np.arcsinh(1.0))
        ):
            raise RuntimeError("ENTRY_INPUT_SOURCE_BOUNDED_UNIT_CONTRACT_INVALID")
        constant_unit = scale_source[index] == "constant_train_unit_scale"
        if constant_unit and (
            is_binary or is_categorical or scale[index] != np.float32(1.0)
            or transformed_min[index] != transformed_max[index]
        ):
            raise RuntimeError(
                f"[ENTRY_INPUT_NORMALIZATION_CONSTANT_UNIT_INVALID] "
                f"surface={surface} field={names[index]}"
            )
        if not is_binary and not is_categorical and scale_source[index] not in {
            "raw_iqr",
            "median_positive_abs_deviation",
            "constant_train_unit_scale",
            "source_bounded_unit_scale",
            NATIVE_GC_RARE_UNIT_SOURCE,
            NATIVE_M5_BOUNDED_UNIT_SOURCE,
            SIGNED_TERNARY_UNIT_SCALE_SOURCE,
        }:
            raise RuntimeError(
                f"[ENTRY_INPUT_NORMALIZATION_SCALE_SOURCE_INVALID] "
                f"surface={surface} field={names[index]}"
            )
        if (
            not is_binary
            and not is_categorical
            and not constant_unit
            and not signed_unit
            and not (native_gc_domain and data.get('native_gc_statistics_source')=='signal_alias')
            and transformed_min[index] >= transformed_max[index]
        ):
            raise RuntimeError(
                f"[ENTRY_INPUT_NORMALIZATION_CONTINUOUS_TRAIN_SUPPORT_INVALID] "
                f"surface={surface} field={names[index]}"
            )
    expected_hash = _stats_sha256(
        field_names=names,
        center=center,
        scale=scale,
        binary_mask=binary_mask,
        categorical_mask=categorical_mask,
        categorical_domains=categorical_domains,
        train_transformed_min=transformed_min,
        train_transformed_max=transformed_max,
        zero_support_profile_sha256=profile_sha,
        unobserved_units_profile_sha256=units_profile_sha,
        observed_fit_counts=observed_fit_counts if units_profile_sha is not None or native_gc_domain else None,
        native_gc_domain_contract_sha256=native_gc_sha,
        scale_source=scale_source,
        native_gc_dispersion_estimates=data.get('native_gc_unfitted_dispersion_estimates'),
        native_bounded_unit_dispersion_estimates=bounded_proof,
    )
    if data["stats_sha256"] != expected_hash:
        raise RuntimeError(
            f"[ENTRY_INPUT_NORMALIZATION_STATS_HASH_MISMATCH] surface={surface}"
        )
    return data


def share_temporal_alias_stats_from_signal(
    ctx_cont_surface: Mapping[str, Any],
    signal_surface: Mapping[str, Any],
    *,
    temporal_aliases: Sequence[Mapping[str, Any]],
    ctx_cont_values: Any,
    unobserved_units_profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Make the shared local signal population own temporal-alias statistics.

    Entry/Exit local rows are a superset of their current decision rows.  The
    local encoder therefore owns each duplicated temporal field once; the
    ctx_cont surface reuses those exact center/scale values while recording
    its own TRAIN-only transformed support without modifying observations.
    """

    ctx_cont = dict(ctx_cont_surface)
    signal = dict(signal_surface)
    ctx_names = [str(name) for name in ctx_cont["field_names"]]
    signal_names = [str(name) for name in signal["field_names"]]
    units_marked = any("unobserved_units_profile_sha256" in x for x in (ctx_cont, signal))
    if units_marked or unobserved_units_profile is not None:
        if unobserved_units_profile is None:
            raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_OPT_IN_REQUIRED")
        require_surface_normalization(ctx_cont, surface="ctx_cont", field_names=ctx_names,
                                      unobserved_units_profile=unobserved_units_profile)
        require_surface_normalization(signal, surface="signal", field_names=signal_names,
                                      unobserved_units_profile=unobserved_units_profile)
    center = np.asarray(ctx_cont["center"], dtype=np.float32).copy()
    scale = np.asarray(ctx_cont["scale"], dtype=np.float32).copy()
    binary = np.asarray(ctx_cont["binary_mask"], dtype=np.uint8).copy()
    categorical = np.asarray(
        ctx_cont["categorical_mask"], dtype=np.uint8
    ).copy()
    scale_source = [str(value) for value in ctx_cont["scale_source"]]
    categorical_domains = {
        str(name): [int(item) for item in domain]
        for name, domain in ctx_cont["categorical_domains"].items()
    }
    signal_center = np.asarray(signal["center"], dtype=np.float32)
    signal_scale = np.asarray(signal["scale"], dtype=np.float32)
    signal_binary = np.asarray(signal["binary_mask"], dtype=np.uint8)
    signal_categorical = np.asarray(
        signal["categorical_mask"], dtype=np.uint8
    )
    for raw in temporal_aliases:
        alias = dict(raw)
        signal_index = int(alias["signal_index"])
        ctx_index = int(alias["ctx_cont_index"])
        if (
            signal_names[signal_index] != alias["signal_field"]
            or ctx_names[ctx_index] != alias["ctx_cont_field"]
            or alias["signal_field"] != f"ctx_cont.{alias['ctx_cont_field']}"
        ):
            raise RuntimeError(
                "[ENTRY_INPUT_NORMALIZATION_ALIAS_IDENTITY_INVALID]"
            )
        center[ctx_index] = signal_center[signal_index]
        scale[ctx_index] = signal_scale[signal_index]
        binary[ctx_index] = signal_binary[signal_index]
        categorical[ctx_index] = signal_categorical[signal_index]
        scale_source[ctx_index] = signal["scale_source"][signal_index]
        categorical_domains.pop(alias["ctx_cont_field"], None)
        signal_domain = signal["categorical_domains"].get(
            alias["signal_field"]
        )
        if signal_domain is not None:
            categorical_domains[alias["ctx_cont_field"]] = [
                int(item) for item in signal_domain
            ]

    parts, population_rows, width = _as_population_parts(
        ctx_cont_values,
        surface="ctx_cont",
    )
    if (
        width != len(ctx_names)
        or population_rows != int(ctx_cont["fit_row_count"])
    ):
        raise RuntimeError(
            "[ENTRY_INPUT_NORMALIZATION_ALIAS_CTX_POPULATION_MISMATCH]"
        )
    max_columns_by_budget = max(
        1,
        int(FIT_MAX_WORKING_BLOCK_BYTES) // (int(population_rows) * 8),
    )
    transformed_min, transformed_max = _population_transformed_extrema(
        parts,
        width=width,
        field_names=ctx_names,
        center=center,
        scale=scale,
        binary_mask=binary,
        categorical_mask=categorical,
        column_chunk=min(FIT_COLUMN_CHUNK, max_columns_by_budget),
        native_gc_domain='native_gc_domain_contract_sha256' in ctx_cont,
    )
    ctx_cont.update(
        {
            "center": [float(value) for value in center],
            "scale": [float(value) for value in scale],
            "binary_mask": [int(value) for value in binary],
            "binary_field_count": int(binary.sum()),
            "categorical_mask": [int(value) for value in categorical],
            "categorical_field_count": int(categorical.sum()),
            "categorical_domains": categorical_domains,
            "scale_source": scale_source,
            "train_transformed_min": [
                float(value) for value in transformed_min
            ],
            "train_transformed_max": [
                float(value) for value in transformed_max
            ],
        }
    )
    if 'native_gc_domain_contract_sha256' in ctx_cont:
        ctx_cont['native_gc_statistics_source'] = 'signal_alias'
        ctx_cont['native_gc_unfitted_dispersion_estimates'] = {}
        for alias in temporal_aliases:
            proof=signal.get('native_gc_unfitted_dispersion_estimates',{}).get(alias['signal_field'])
            if proof is not None:
                ctx_cont['native_gc_unfitted_dispersion_estimates'][alias['ctx_cont_field']]=dict(proof)
        ctx_cont['native_gc_unfitted_estimates'] = {ctx_names[vi]:None
            for vi,mi in native_gc_masking_pairs(ctx_names) if ctx_cont['observed_fit_counts'][vi]==0
            and (scale_source[vi]==NATIVE_GC_UNOBSERVED_UNIT_SOURCE or binary[vi])}
    ctx_cont["stats_sha256"] = _stats_sha256(
        field_names=ctx_names,
        center=center,
        scale=scale,
        binary_mask=binary,
        categorical_mask=categorical,
        categorical_domains=categorical_domains,
        train_transformed_min=transformed_min,
        train_transformed_max=transformed_max,
        zero_support_profile_sha256=ctx_cont.get("zero_support_profile_sha256"),
        unobserved_units_profile_sha256=ctx_cont.get("unobserved_units_profile_sha256"),
        observed_fit_counts=ctx_cont.get('observed_fit_counts') if units_marked or 'native_gc_domain_contract_sha256' in ctx_cont else None,
        native_gc_domain_contract_sha256=ctx_cont.get('native_gc_domain_contract_sha256'),
        native_gc_dispersion_estimates=ctx_cont.get('native_gc_unfitted_dispersion_estimates'),
        scale_source=scale_source if 'native_gc_domain_contract_sha256' in ctx_cont else None,
    )
    if units_marked:
        require_surface_normalization(ctx_cont, surface="ctx_cont", field_names=ctx_names,
                                      unobserved_units_profile=unobserved_units_profile)
    return ctx_cont


def _require_unobserved_units_base_lineage(lineage, *, fit_population, profile):
    """Check available prefix metadata; the prefix owner binds exact axis hashes."""
    from gx1.contracts.entry_native_direction_prefix_units_v1 import require_prefix_units_profile
    spec = require_prefix_units_profile(profile)
    prefix = spec["fit_prefix"]
    if (fit_population != DYNAMIC_M5_FIT_POPULATION
            or lineage["train_row_count"] != prefix["rows"]
            or lineage["entry_train_decision_row_count"] != prefix["rows"]
            or lineage["exit_train_decision_row_count"] != 0):
        raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_PREFIX_LINEAGE")
    last_bar = _parse_utc(lineage["train_time_max_utc"], field="train_time_max_utc")
    elapsed = last_bar - datetime(1970, 1, 1, tzinfo=timezone.utc)
    last_bar_ns = (elapsed.days * 86400 + elapsed.seconds) * 1_000_000_000 + elapsed.microseconds * 1000
    if last_bar_ns + 300_000_000_000 >= prefix["cutoff_ns"]:
        raise RuntimeError("ENTRY_INPUT_RESEARCH_UNITS_PREFIX_CUTOFF")


def build_input_normalization_contract(
    *,
    fit_start_utc: str,
    fit_end_utc: str,
    surfaces: Mapping[str, Mapping[str, Any]],
    ctx_cat: Mapping[str, Any],
    lineage: Mapping[str, Any],
    temporal_aliases: Sequence[Mapping[str, Any]],
    entry_training_phase: str = JOINT_FITTED_Q_TRAINING_PHASE,
    unobserved_units_profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    fit_population = normalization_fit_population_for_phase(entry_training_phase)
    if tuple(surfaces) != EXPECTED_SURFACES:
        raise RuntimeError(
            "[ENTRY_INPUT_NORMALIZATION_SURFACES_INVALID] "
            f"observed={tuple(surfaces)} expected={EXPECTED_SURFACES}"
        )
    normalized_surfaces = {
        name: require_surface_normalization(
            surfaces[name],
            surface=name,
            field_names=list(surfaces[name].get("field_names") or []),
            unobserved_units_profile=unobserved_units_profile,
        )
        for name in EXPECTED_SURFACES
    }
    surface_hashes = {
        name: str(normalized_surfaces[name]["stats_sha256"])
        for name in EXPECTED_SURFACES
    }
    normalized_lineage = _require_lineage(lineage, fit_population=fit_population)
    if unobserved_units_profile is not None:
        _require_unobserved_units_base_lineage(normalized_lineage, fit_population=fit_population,
                                             profile=unobserved_units_profile)
    normalized_ctx_cat = require_ctx_cat_contract(
        ctx_cat,
        field_names=list(CTX_CAT_DOMAINS),
    )
    if int(normalized_ctx_cat["fit_row_count"]) != int(
        normalized_lineage["context_fit_row_count"]
    ):
        raise RuntimeError(
            "[ENTRY_INPUT_NORMALIZATION_CTX_CAT_LINEAGE_ROWS_MISMATCH]"
        )
    expected_shared_rows = {
        "signal": int(normalized_lineage["local_fit_row_count"]),
        "ctx_cont": int(normalized_lineage["context_fit_row_count"]),
    }
    for surface, expected_rows in expected_shared_rows.items():
        if int(normalized_surfaces[surface]["fit_row_count"]) != expected_rows:
            raise RuntimeError(
                "[ENTRY_INPUT_NORMALIZATION_SURFACE_LINEAGE_ROWS_MISMATCH] "
                f"surface={surface}"
            )
    for tf in EXPECTED_TFS:
        surface = f"mtf_{tf.lower()}"
        if int(normalized_surfaces[surface]["fit_row_count"]) != int(
            normalized_lineage["per_tf_fit_windows"][tf][
                "selected_unique_row_count"
            ]
        ):
            raise RuntimeError(
                "[ENTRY_INPUT_NORMALIZATION_MTF_LINEAGE_ROWS_MISMATCH] "
                f"tf={tf}"
            )
    if (
        _parse_utc(fit_start_utc, field="fit_start_utc")
        != _parse_utc(
            normalized_lineage["train_time_min_utc"],
            field="lineage.train_time_min_utc",
        )
        or _parse_utc(fit_end_utc, field="fit_end_utc")
        != _parse_utc(
            normalized_lineage["train_time_max_utc"],
            field="lineage.train_time_max_utc",
        )
    ):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_FIT_LINEAGE_MISMATCH]")
    normalized_aliases = _require_aliases(
        temporal_aliases,
        signal=normalized_surfaces["signal"],
        ctx_cont=normalized_surfaces["ctx_cont"],
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "transform": TRANSFORM,
        "fit_scope": "train_only",
        "fit_population": fit_population,
        "fit_start_utc": str(fit_start_utc),
        "fit_end_utc": str(fit_end_utc),
        "continuous_transform": CONTINUOUS_TRANSFORM,
        "continuous_inverse": "x=sinh(z)*scale+center",
        "lineage": normalized_lineage,
        "ctx_cat": normalized_ctx_cat,
        "temporal_aliases": normalized_aliases,
        "temporal_aliases_sha256": _canonical_sha256(normalized_aliases),
        "surfaces": {
            name: dict(normalized_surfaces[name]) for name in EXPECTED_SURFACES
        },
        "surface_stats_sha256": surface_hashes,
    }
    payload["contract_sha256"] = _canonical_sha256(payload)
    return payload



def project_ta_input_normalization_contract(
    value: Mapping[str, Any], *,
    unobserved_units_profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Exactly select existing TRAIN statistics for the canonical TA profile.

    No fit, scale invention, clipping or zero projection occurs. The original
    validated contract and optional units authority remain embedded provenance,
    including the bounded M5 apex unit used by the mature first fold.
    """
    from gx1.features.entry_specialist_feature_groups_v1 import (
        compile_full_ta_entry_execution_profile,
    )
    profile = compile_full_ta_entry_execution_profile()
    if not isinstance(value, Mapping) or "ta_projection" in value:
        raise RuntimeError("TA_NORMALIZATION_SOURCE_INVALID")
    source_fields = profile["source_field_names"]
    source = require_input_normalization_contract(
        value,
        expected_field_names={surface: source_fields[
            "mtf" if surface.startswith("mtf_") else surface]
            for surface in EXPECTED_SURFACES},
        expected_ctx_cat_names=source_fields["ctx_cat"],
        expected_entry_training_phase=ENTRY_ONLY_DYNAMIC_M5_PATH_TRAINING_PHASE,
        unobserved_units_profile=unobserved_units_profile,
    )
    # JSON round-trip follows the contract's canonical immutable representation.
    result = json.loads(json.dumps(source))
    takes = {"signal": profile["source_signal_indices"],
             "ctx_cont": profile["source_ctx_cont_indices"]}
    for surface, indices in takes.items():
        old = source["surfaces"][surface]
        names = [old["field_names"][i] for i in indices]
        counts = old.get("observed_fit_counts")
        if counts is not None and any(counts[i] == 0 for i in indices):
            raise RuntimeError("TA_NORMALIZATION_RETAINED_UNOBSERVED_FIELD")
        stats = result["surfaces"][surface]
        for key in ("center", "scale", "binary_mask", "categorical_mask",
                    "scale_source", "train_transformed_min", "train_transformed_max"):
            stats[key] = [old[key][i] for i in indices]
        for key in ("unobserved_units_profile_sha256", "unfitted_estimates",
                    "observed_fit_counts"):
            stats.pop(key, None)
        stats.update(field_names=names, field_count=len(names),
                     field_names_sha256=_field_names_sha256(names),
                     binary_field_count=sum(stats["binary_mask"]),
                     categorical_field_count=sum(stats["categorical_mask"]),
                     categorical_domains={name: old["categorical_domains"][name]
                                          for name in names
                                          if name in old["categorical_domains"]})
        stats["stats_sha256"] = _stats_sha256(
            field_names=names, center=np.asarray(stats["center"], dtype=np.float32),
            scale=np.asarray(stats["scale"], dtype=np.float32),
            binary_mask=np.asarray(stats["binary_mask"], dtype=np.uint8),
            categorical_mask=np.asarray(stats["categorical_mask"], dtype=np.uint8),
            categorical_domains=stats["categorical_domains"],
            train_transformed_min=np.asarray(stats["train_transformed_min"], dtype=np.float64),
            train_transformed_max=np.asarray(stats["train_transformed_max"], dtype=np.float64),
            scale_source=stats["scale_source"],
        )
    maps = {surface: {old: new for new, old in enumerate(indices)}
            for surface, indices in takes.items()}
    result["temporal_aliases"] = [
        {**alias, "signal_index": maps["signal"][alias["signal_index"]],
         "ctx_cont_index": maps["ctx_cont"][alias["ctx_cont_index"]]}
        for alias in source["temporal_aliases"]
        if alias["signal_index"] in maps["signal"]
        and alias["ctx_cont_index"] in maps["ctx_cont"]
    ]
    result["temporal_aliases_sha256"] = _canonical_sha256(result["temporal_aliases"])
    result["surface_stats_sha256"] = {
        name: stats["stats_sha256"] for name, stats in result["surfaces"].items()}
    result["ta_projection"] = {
        "schema_version": "gx1_ta_existing_train_normalization_projection_v1",
        "profile": {key: profile[key] for key in ("name", "contract_sha256")},
        "source_contract": json.loads(json.dumps(source)),
        "unobserved_units_profile": (None if unobserved_units_profile is None
                                    else json.loads(json.dumps(unobserved_units_profile))),
        "new_fit_performed": False,
    }
    result.pop("contract_sha256")
    result["contract_sha256"] = _canonical_sha256(result)
    return result


def _require_ta_input_normalization_contract(
    value: Mapping[str, Any], *, expected_field_names: Mapping[str, Sequence[str]],
    expected_ctx_cat_names: Sequence[str], expected_entry_training_phase: str | None,
    unobserved_units_profile: Mapping[str, Any] | None,
) -> dict[str, Any]:
    provenance = value.get("ta_projection")
    if (unobserved_units_profile is not None or not isinstance(provenance, Mapping)
            or set(provenance) != {"schema_version", "profile", "source_contract",
                                   "unobserved_units_profile", "new_fit_performed"}):
        raise RuntimeError("TA_NORMALIZATION_PROVENANCE_INVALID")
    expected = project_ta_input_normalization_contract(
        provenance["source_contract"],
        unobserved_units_profile=provenance["unobserved_units_profile"])
    if _canonical_sha256(value) != _canonical_sha256(expected):
        raise RuntimeError("TA_NORMALIZATION_EXACT_PROJECTION_MISMATCH")
    fields = {name: stats["field_names"] for name, stats in expected["surfaces"].items()}
    if ({key: list(names) for key, names in expected_field_names.items()} != fields
            or list(expected_ctx_cat_names) != list(CTX_CAT_DOMAINS)
            or expected_entry_training_phase not in (None, ENTRY_ONLY_DYNAMIC_M5_PATH_TRAINING_PHASE)):
        raise RuntimeError("TA_NORMALIZATION_CONSUMER_BINDING")
    return expected

def require_input_normalization_contract(
    value: Mapping[str, Any],
    *,
    expected_field_names: Mapping[str, Sequence[str]],
    expected_ctx_cat_names: Sequence[str],
    expected_entry_training_phase: str | None = None,
    unobserved_units_profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_CONTRACT_MISSING]")
    if value.get('schema_version') == NATIVE_M5_FULL_GC_NORMALIZATION_SCHEMA:
        if unobserved_units_profile is not None:
            raise RuntimeError('NATIVE_GC_LEGACY_UNIT_PROFILE_FORBIDDEN')
        return require_native_m5_full_gc_input_normalization_contract(value,expected_field_names=expected_field_names,
            expected_ctx_cat_names=expected_ctx_cat_names,expected_entry_training_phase=expected_entry_training_phase)
    if value.get("schema_version") == NATIVE_M5_NORMALIZATION_SCHEMA:
        if unobserved_units_profile is not None:
            raise RuntimeError("NATIVE_M5_NORMALIZATION_LEGACY_UNITS_PROFILE")
        return require_native_m5_input_normalization_contract(
            value, expected_field_names=expected_field_names,
            expected_ctx_cat_names=expected_ctx_cat_names,
            expected_entry_training_phase=expected_entry_training_phase)
    if "ta_projection" in value:
        return _require_ta_input_normalization_contract(
            value, expected_field_names=expected_field_names,
            expected_ctx_cat_names=expected_ctx_cat_names,
            expected_entry_training_phase=expected_entry_training_phase,
            unobserved_units_profile=unobserved_units_profile)
    if "anchor_span_extension" in value:
        from gx1.contracts.entry_anchor_span_normalization_v1 import require_anchor_span_normalization
        return require_anchor_span_normalization(
            value, expected_field_names=expected_field_names,
            expected_ctx_cat_names=expected_ctx_cat_names,
            expected_entry_training_phase=expected_entry_training_phase,
            unobserved_units_profile=unobserved_units_profile)
    data = dict(value)
    expected_keys = {
        "schema_version",
        "transform",
        "fit_scope",
        "fit_population",
        "fit_start_utc",
        "fit_end_utc",
        "continuous_transform",
        "continuous_inverse",
        "lineage",
        "ctx_cat",
        "temporal_aliases",
        "temporal_aliases_sha256",
        "surfaces",
        "surface_stats_sha256",
        "contract_sha256",
    }
    if set(data) != expected_keys:
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_CONTRACT_SCHEMA_INVALID]")
    fit_population = data.get("fit_population")
    if fit_population not in (FIT_POPULATION, DYNAMIC_M5_FIT_POPULATION):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_FIT_POPULATION_INVALID]")
    if (expected_entry_training_phase is not None and fit_population
            != normalization_fit_population_for_phase(expected_entry_training_phase)):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_PHASE_POPULATION_MISMATCH]")
    exact = {
        "schema_version": SCHEMA_VERSION,
        "transform": TRANSFORM,
        "fit_scope": "train_only",
        "fit_population": fit_population,
        "continuous_transform": CONTINUOUS_TRANSFORM,
        "continuous_inverse": "x=sinh(z)*scale+center",
    }
    if any(data.get(key) != expected for key, expected in exact.items()):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_CONTRACT_IDENTITY_INVALID]")
    lineage = _require_lineage(data["lineage"], fit_population=fit_population)
    if unobserved_units_profile is not None:
        _require_unobserved_units_base_lineage(lineage, fit_population=fit_population,
                                             profile=unobserved_units_profile)
    ctx_cat = require_ctx_cat_contract(
        data["ctx_cat"],
        field_names=expected_ctx_cat_names,
    )
    if int(ctx_cat["fit_row_count"]) != int(
        lineage["context_fit_row_count"]
    ):
        raise RuntimeError(
            "[ENTRY_INPUT_NORMALIZATION_CTX_CAT_LINEAGE_ROWS_MISMATCH]"
        )
    if (
        _parse_utc(data["fit_start_utc"], field="fit_start_utc")
        != _parse_utc(lineage["train_time_min_utc"], field="train_time_min_utc")
        or _parse_utc(data["fit_end_utc"], field="fit_end_utc")
        != _parse_utc(lineage["train_time_max_utc"], field="train_time_max_utc")
        or not isinstance(data["surfaces"], Mapping)
        or set(data["surfaces"]) != set(EXPECTED_SURFACES)
        or set(expected_field_names) != set(EXPECTED_SURFACES)
    ):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_CONTRACT_LINEAGE_INVALID]")
    normalized_surfaces: dict[str, Any] = {}
    for name in EXPECTED_SURFACES:
        normalized_surfaces[name] = require_surface_normalization(
            data["surfaces"][name],
            surface=name,
            field_names=expected_field_names[name],
            unobserved_units_profile=unobserved_units_profile,
        )
    expected_shared_rows = {
        "signal": int(lineage["local_fit_row_count"]),
        "ctx_cont": int(lineage["context_fit_row_count"]),
    }
    for surface, expected_rows in expected_shared_rows.items():
        if int(normalized_surfaces[surface]["fit_row_count"]) != expected_rows:
            raise RuntimeError(
                "[ENTRY_INPUT_NORMALIZATION_SURFACE_LINEAGE_ROWS_MISMATCH] "
                f"surface={surface}"
            )
    for tf in EXPECTED_TFS:
        surface = f"mtf_{tf.lower()}"
        if int(normalized_surfaces[surface]["fit_row_count"]) != int(
            lineage["per_tf_fit_windows"][tf]["selected_unique_row_count"]
        ):
            raise RuntimeError(
                "[ENTRY_INPUT_NORMALIZATION_MTF_LINEAGE_ROWS_MISMATCH] "
                f"tf={tf}"
            )
    expected_surface_hashes = {
        name: normalized_surfaces[name]["stats_sha256"]
        for name in EXPECTED_SURFACES
    }
    if data["surface_stats_sha256"] != expected_surface_hashes:
        raise RuntimeError(
            "[ENTRY_INPUT_NORMALIZATION_SURFACE_HASH_MAP_INVALID]"
        )
    normalized_aliases = _require_aliases(
        data["temporal_aliases"],
        signal=normalized_surfaces["signal"],
        ctx_cont=normalized_surfaces["ctx_cont"],
    )
    if (
        data["temporal_aliases"] != normalized_aliases
        or data["temporal_aliases_sha256"] != _canonical_sha256(normalized_aliases)
    ):
        raise RuntimeError(
            "[ENTRY_INPUT_NORMALIZATION_ALIAS_HASH_INVALID]"
        )
    without_hash = dict(data)
    observed_hash = str(without_hash.pop("contract_sha256") or "")
    if observed_hash != _canonical_sha256(without_hash):
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_CONTRACT_HASH_MISMATCH]")
    return data


def apply_surface_normalization(
    values: Any,
    surface_contract: Mapping[str, Any],
) -> np.ndarray:
    """Reference NumPy transform used by tests and offline parity audits."""

    matrix = np.asarray(values, dtype=np.float32)
    center = np.asarray(surface_contract["center"], dtype=np.float32)
    scale = np.asarray(surface_contract["scale"], dtype=np.float32)
    binary = np.asarray(surface_contract["binary_mask"], dtype=np.uint8).astype(bool)
    categorical = np.asarray(
        surface_contract["categorical_mask"], dtype=np.uint8
    ).astype(bool)
    field_names = [str(name) for name in surface_contract["field_names"]]
    if surface_contract.get("continuous_transform") != CONTINUOUS_TRANSFORM:
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_TRANSFORM_MISMATCH]")
    if matrix.shape[-1] != center.shape[0]:
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_APPLY_WIDTH_MISMATCH]")
    if not np.isfinite(matrix).all():
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_APPLY_NONFINITE]")
    for index, source in enumerate(surface_contract['scale_source']):
        if source == SIGNED_TERNARY_UNIT_SCALE_SOURCE and not np.isin(matrix[..., index], (-1., 0., 1.)).all():
            raise RuntimeError('ENTRY_INPUT_NORMALIZATION_SIGNED_TERNARY_DOMAIN_INVALID:' + field_names[index])
        if source == NATIVE_M5_BOUNDED_UNIT_SOURCE:
            spec=native_m5_bounded_unit_contract()['fields_by_surface'][surface_contract['surface']][field_names[index]]
            if np.any(matrix[...,index]<spec['lower']) or np.any(matrix[...,index]>spec['upper']):
                raise RuntimeError('NATIVE_M5_BOUNDED_UNIT_DOMAIN:'+field_names[index])
    # Binary identity is reserved for source-declared structural 0/1 fields.
    # The stored mask is validated against that registry before apply.
    if binary.any():
        binary_values = matrix[..., binary]
        if not np.logical_or(binary_values == 0.0, binary_values == 1.0).all():
            raise RuntimeError(
                "[ENTRY_INPUT_NORMALIZATION_BINARY_VALUE_INVALID]"
            )
    if categorical.any():
        for index in np.flatnonzero(categorical):
            domain = surface_contract["categorical_domains"][field_names[index]]
            categorical_values = matrix[..., index]
            if (
                not np.equal(categorical_values, np.floor(categorical_values)).all()
                or not np.isin(categorical_values.astype(np.int64), domain).all()
            ):
                raise RuntimeError(
                    "[ENTRY_INPUT_NORMALIZATION_CATEGORICAL_VALUE_INVALID]"
                )
    # Compute the affine ratio in float64.  Both the observation and fitted
    # statistics are exact float32 values, but their mathematically finite
    # ratio may exceed float32 before ``asinh`` compresses it back into a
    # small finite number (for example a valid tail against a tiny learned
    # scale).  Float32 intermediate overflow would silently reintroduce a
    # numeric tail boundary even though the transform itself is non-saturating.
    normalized = (
        matrix.astype(np.float64) - center.astype(np.float64)
    ) / scale.astype(np.float64)
    identity = binary | categorical
    continuous = ~identity
    normalized[..., continuous] = np.arcsinh(normalized[..., continuous])
    normalized[..., identity] = matrix[..., identity].astype(np.float64)
    if not np.isfinite(normalized).all():
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_OUTPUT_NONFINITE]")
    mask_owner = mask_native_gc_numpy if 'native_gc_domain_contract_sha256' in surface_contract else _gc_context.mask_normalized_numpy
    result = mask_owner(matrix, np.asarray(normalized, dtype=np.float32), field_names)
    result = _micro_context.mask_normalized_range_numpy(matrix, result, field_names)
    if "zero_support_profile_sha256" in surface_contract:
        from gx1.contracts import entry_native_direction_prefix_normalization_v1 as prefix
        result[..., list(prefix.december_surface_columns(surface_contract))] = 0.
    return result


def invert_surface_normalization(
    normalized_values: Any,
    surface_contract: Mapping[str, Any],
) -> np.ndarray:
    """Invert the continuous TRAIN-fitted transform exactly up to FP32 error."""

    normalized = np.asarray(normalized_values, dtype=np.float32)
    center = np.asarray(surface_contract["center"], dtype=np.float32)
    scale = np.asarray(surface_contract["scale"], dtype=np.float32)
    binary = np.asarray(surface_contract["binary_mask"], dtype=np.uint8).astype(bool)
    categorical = np.asarray(
        surface_contract["categorical_mask"], dtype=np.uint8
    ).astype(bool)
    if surface_contract.get("continuous_transform") != CONTINUOUS_TRANSFORM:
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_TRANSFORM_MISMATCH]")
    if normalized.shape[-1] != center.shape[0]:
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_INVERSE_WIDTH_MISMATCH]")
    if not np.isfinite(normalized).all():
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_INVERSE_NONFINITE]")
    if "zero_support_profile_sha256" in surface_contract:
        from gx1.contracts import entry_native_direction_prefix_normalization_v1 as prefix
        if normalized[..., list(prefix.december_surface_columns(surface_contract))].any():
            raise RuntimeError("ENTRY_INPUT_MASKED_COORDINATE_NOT_INVERTIBLE")
    identity = binary | categorical
    continuous = ~identity
    # ``sinh(z) * scale`` is evaluated in float64 for the inverse reason: the
    # intermediate may exceed float32 while the final restored value remains
    # a valid float32 observation after multiplication by a tiny scale.
    restored = normalized.astype(np.float64)
    restored[..., continuous] = (
        np.sinh(restored[..., continuous])
        * scale[continuous].astype(np.float64)
        + center[continuous].astype(np.float64)
    )
    if not np.isfinite(restored).all():
        raise RuntimeError("[ENTRY_INPUT_NORMALIZATION_INVERSE_OUTPUT_NONFINITE]")
    mask_owner = mask_native_gc_numpy if 'native_gc_domain_contract_sha256' in surface_contract else _gc_context.mask_normalized_numpy
    result = mask_owner(normalized, np.asarray(restored, dtype=np.float32),
        surface_contract["field_names"])
    return _micro_context.mask_normalized_range_numpy(normalized, result, surface_contract["field_names"])


_NATIVE_M5_NORMALIZATION_KEYS = frozenset({
    'schema_version', 'source_clock_contract', 'native_m5_manifest',
    'feature_provider_contract_sha256', 'source_axes_sha256', 'fit_population',
    'surfaces', 'ctx_cat', 'temporal_aliases', 'semantic_domain_contract_sha256', 'contract_sha256',
})
_NATIVE_M5_POPULATION_KEYS = frozenset({
    'cutoff_ns', 'first_issue_ns', 'last_issue_ns', 'issue_rows',
    'selected_issue_ns_sha256', 'selected_source_rows_sha256',
    'local_rows', 'context_rows', 'per_tf',
})


def _native_m5_need(ok, reason):
    if not bool(ok):
        raise RuntimeError('NATIVE_M5_NORMALIZATION_' + reason)


def require_native_m5_input_normalization_contract(
    value, *, expected_field_names=None, expected_ctx_cat_names=None,
    expected_entry_training_phase=None, _native_gc_history=None,
):
    """Validate fresh native M5 statistics without historical Entry/Exit lineage."""
    from gx1.features.entry_specialist_feature_groups_v1 import (
        compile_full_ta_entry_execution_profile, compile_technical_only_entry_execution_profile)
    technical = isinstance(value, Mapping) and 'execution_profile' in value
    if technical:
        _native_m5_need(_native_gc_history is None, 'TECHNICAL_GC_FORBIDDEN')
        profile = compile_technical_only_entry_execution_profile()
        _native_m5_need(value['execution_profile'] == {
            'name': profile['name'], 'contract_sha256': profile['contract_sha256']},
            'TECHNICAL_EXECUTION_PROFILE')
    elif _native_gc_history is None:
        profile = compile_full_ta_entry_execution_profile()
    else:
        from gx1.features.entry_specialist_feature_groups_v1 import compile_native_m5_full_gc_entry_execution_profile
        profile = compile_native_m5_full_gc_entry_execution_profile(_native_gc_history)
    names = profile['physical_field_names']
    canonical = {'signal': list(names['signal']), 'ctx_cont': list(names['ctx_cont']),
                 **{'mtf_' + tf.lower(): list(names['mtf']) for tf in EXPECTED_TFS}}
    keys = _NATIVE_M5_NORMALIZATION_KEYS | ({'gc_mtf_history','native_gc_source_binding_sha256','native_gc_domain_contract_sha256'} if _native_gc_history is not None else set()) | ({'execution_profile'} if technical else set())
    _native_m5_need(type(value) is dict and set(value) == keys, 'KEYS')
    data = dict(value)
    _native_m5_need(data['semantic_domain_contract_sha256'] == native_m5_input_domain_contract()['contract_sha256'], 'DOMAIN_POLICY')
    reference = data['native_m5_manifest']
    expected_schema = NATIVE_M5_NORMALIZATION_SCHEMA if _native_gc_history is None else NATIVE_M5_FULL_GC_NORMALIZATION_SCHEMA
    _native_m5_need(data['schema_version'] == expected_schema
        and data['source_clock_contract'] == 'native_m5_and_closed_higher_no_m1_v1'
        and expected_entry_training_phase in (None, ENTRY_ONLY_DYNAMIC_M5_PATH_TRAINING_PHASE)
        and (expected_field_names is None or {
            key: list(fields) for key, fields in expected_field_names.items()} == canonical)
        and (expected_ctx_cat_names is None or list(expected_ctx_cat_names) == list(CTX_CAT_DOMAINS))
        and type(reference) is dict and set(reference) == {'path', 'sha256'}
        and isinstance(reference['path'], str) and reference['path'].startswith('/')
        and '..' not in reference['path'].split('/'), 'IDENTITY')
    for digest in (reference['sha256'], data['source_axes_sha256'],
                   data['feature_provider_contract_sha256']):
        _native_m5_need(isinstance(digest, str) and _SHA256_RE.fullmatch(digest), 'DIGEST')
    population = data['fit_population']
    _native_m5_need(type(population) is dict and set(population) == _NATIVE_M5_POPULATION_KEYS,
                    'POPULATION_KEYS')
    for key in ('cutoff_ns', 'first_issue_ns', 'last_issue_ns'):
        _native_m5_need(type(population[key]) is int and population[key] > 0
                        and population[key] % 300_000_000_000 == 0, 'CLOCK')
    _native_m5_need(population['cutoff_ns'] <= NATIVE_M5_TRAIN_FIT_CUTOFF_NS,
                    'TRAIN_FIT_CUTOFF')
    _native_m5_need(population['first_issue_ns'] <= population['last_issue_ns']
                    < population['cutoff_ns'], 'CUTOFF')
    for key in ('issue_rows', 'local_rows', 'context_rows'):
        _native_m5_need(type(population[key]) is int and population[key] > 0, 'FIT_ROWS')
    _native_m5_need(population['issue_rows'] == population['context_rows']
                    and population['local_rows'] >= population['issue_rows'], 'FIT_ROWS')
    for key in ('selected_issue_ns_sha256', 'selected_source_rows_sha256'):
        _native_m5_need(isinstance(population[key], str)
                        and _SHA256_RE.fullmatch(population[key]), 'AXIS_DIGEST')
    _native_m5_need(type(population['per_tf']) is dict
                    and set(population['per_tf']) == set(EXPECTED_TFS), 'TF_POPULATION')
    expected_rows = {'signal': population['local_rows'], 'ctx_cont': population['context_rows']}
    for tf, item in population['per_tf'].items():
        _native_m5_need(type(item) is dict
            and set(item) == {'rows', 'source_rows_sha256', 'available_ns_sha256'}
            and type(item['rows']) is int and item['rows'] > 0
            and all(isinstance(item[key], str) and _SHA256_RE.fullmatch(item[key])
                    for key in ('source_rows_sha256', 'available_ns_sha256')), 'TF_ROWS')
        expected_rows['mtf_' + tf.lower()] = item['rows']
    _native_m5_need(isinstance(data['surfaces'], Mapping)
                    and set(data['surfaces']) == set(EXPECTED_SURFACES), 'SURFACES')
    surfaces = {}
    for surface in EXPECTED_SURFACES:
        surfaces[surface] = require_surface_normalization(
            data['surfaces'][surface], surface=surface, field_names=canonical[surface])
        _native_m5_need(surfaces[surface]['fit_row_count'] == expected_rows[surface],
                        'SURFACE_POPULATION')
        _native_m5_need(surfaces[surface].get('native_domain_contract_sha256') == native_m5_input_domain_contract()['contract_sha256'], 'SURFACE_DOMAIN_POLICY')
        for index, name in enumerate(canonical[surface]):
            if name in signed_ternary_unit_fields(surface):
                _native_m5_need(surfaces[surface]['scale_source'][index] == SIGNED_TERNARY_UNIT_SCALE_SOURCE, 'SIGNED_DOMAIN_POLICY')
    if _native_gc_history is not None:
        history = _native_gc_history
        _native_m5_need(data['native_gc_domain_contract_sha256']==native_m5_gc_domain_contract()['contract_sha256']
            and data['native_gc_source_binding_sha256']==history['normalization']['source_binding_sha256']
            and data['source_axes_sha256']==history['normalization']['source_axes_sha256'], 'GC_SOURCE_JOIN')
        for surface in ('signal','ctx_cont'):
            _native_m5_need(surfaces[surface].get('native_gc_domain_contract_sha256')==data['native_gc_domain_contract_sha256'], 'GC_SURFACE_DOMAIN')
        for tf in EXPECTED_TFS:
            row = population['per_tf'][tf]
            actual = history['normalization']['provenance']['row_union'][tf]
            _native_m5_need(actual=={'rows':row['rows'],'native_row_indices_sha256':row['source_rows_sha256'],
                'available_ns_sha256':row['available_ns_sha256']}, 'GC_TF_POPULATION:'+tf)
    ctx_cat = require_ctx_cat_contract(data['ctx_cat'], field_names=list(CTX_CAT_DOMAINS))
    _native_m5_need(ctx_cat['fit_row_count'] == population['context_rows'], 'CTX_ROWS')
    aliases = _require_aliases(data['temporal_aliases'],
                              signal=surfaces['signal'], ctx_cont=surfaces['ctx_cont'])
    _native_m5_need(data['temporal_aliases'] == aliases, 'ALIASES')
    payload = {key: item for key, item in data.items() if key != 'contract_sha256'}
    _native_m5_need(data['contract_sha256'] == _canonical_sha256(payload), 'HASH')
    return json.loads(json.dumps(data))


def build_native_m5_input_normalization_contract(
    *, native_m5_manifest, feature_provider_contract_sha256, source_axes_sha256,
    fit_population, surfaces, ctx_cat, temporal_aliases, execution_profile=None,
):
    payload = {
        'schema_version': NATIVE_M5_NORMALIZATION_SCHEMA,
        'source_clock_contract': 'native_m5_and_closed_higher_no_m1_v1',
        'native_m5_manifest': native_m5_manifest,
        'feature_provider_contract_sha256': feature_provider_contract_sha256,
        'source_axes_sha256': source_axes_sha256, 'fit_population': fit_population,
        'surfaces': surfaces, 'ctx_cat': ctx_cat, 'temporal_aliases': temporal_aliases,
        'semantic_domain_contract_sha256': native_m5_input_domain_contract()['contract_sha256'],
    }
    if execution_profile is not None:
        payload['execution_profile'] = json.loads(json.dumps(execution_profile))
    return require_native_m5_input_normalization_contract(
        {**payload, 'contract_sha256': _canonical_sha256(payload)})


def fit_native_m5_surface_normalization(values, **kwargs):
    """Native-only explicit source-unit policy; historical fit defaults stay unchanged."""
    if 'semantic_native_bounded_units' in kwargs:
        raise RuntimeError('NATIVE_M5_BOUNDED_UNIT_POLICY_OVERRIDE')
    if 'semantic_signed_ternary_units' in kwargs:
        raise RuntimeError('NATIVE_M5_NORMALIZATION_DOMAIN_OVERRIDE')
    if 'semantic_binary_fields' in kwargs:
        raise RuntimeError('NATIVE_M5_NORMALIZATION_BINARY_DOMAIN_OVERRIDE')
    result = fit_surface_normalization(values, semantic_signed_ternary_units=True,semantic_native_bounded_units=True,
        semantic_binary_fields=native_m5_binary_fields(kwargs['surface'], kwargs['field_names']), **kwargs)
    result['native_domain_contract_sha256'] = native_m5_input_domain_contract()['contract_sha256']
    return result




def _native_gc_declared_unit(spec):
    value=spec.get('unit_scale')
    if (type(value) not in (int,float) or not math.isfinite(value) or value<=0
        or not isinstance(spec.get('unit'),str) or not spec['unit']
        or not isinstance(spec.get('unit_owner'),str) or not spec['unit_owner']):
        raise RuntimeError('NATIVE_GC_SOURCE_UNIT_NOT_DECLARED:'+str(spec.get('name')))
    return float(value)


def native_m5_gc_domain_contract():
    from gx1.features.gc_native_m5_features_v1 import native_m5_field_catalog
    catalog = native_m5_field_catalog()
    for item in catalog['fields']:
        _native_gc_declared_unit(item)
    value = {'schema_version':'native_m5_gc_source_domains_v2',
        'native_field_catalog_sha256':catalog['contract_sha256'],
        'unit_policy_sha256':catalog['unit_policy_sha256'],
        'ta_domain_contract_sha256':native_m5_input_domain_contract()['contract_sha256'],
        'unobserved':'declared_unit_only_unfitted_estimate_null_masked_zero',
        'observed_constant':'existing_masked_value_constant_train_unit_scale',
        'observed_insufficient_dispersion':'IQR_MAD_failed_less_than_two_positive_deviations_use_declared_physical_unit_with_TRAIN_median_and_null_dispersion_estimate',
        'statistics_owner':'signal_for_exact_context_alias_parameters'}
    return {**value,'contract_sha256':_canonical_sha256(value)}


def _native_gc_specs():
    from gx1.features.gc_native_m5_features_v1 import native_m5_field_catalog
    native_m5_gc_domain_contract()
    return {item['name']:item for item in native_m5_field_catalog()['fields']}


def native_gc_masking_pairs(names):
    positions = {name:i for i,name in enumerate(names)}
    pairs = []
    for field,item in _native_gc_specs().items():
        for prefix in ('','ctx_cont.'):
            if prefix+field in positions:
                mask = prefix+item['availability_field']
                if mask not in positions:
                    raise RuntimeError('NATIVE_GC_OBSERVATION_FIELD_MISSING:' + field)
                pairs.append((positions[prefix+field],positions[mask]))
    return tuple(pairs)


def native_gc_binary_fields(surface,names):
    fields = set(native_m5_binary_fields(surface,names))
    declared = set()
    for name,item in _native_gc_specs().items():
        declared.add(item['availability_field'])
        if item['binary_value'] or item['structural_mask_value']:
            declared.add(name)
    return fields | {name for name in names if name.removeprefix('ctx_cont.') in declared}


def mask_native_gc_numpy(raw,normalized,names):
    for value,observed in native_gc_masking_pairs(names):
        mask = raw[...,observed]
        if not np.isin(mask,(0.,1.)).all() or np.any(raw[...,value][mask==0.] != 0.):
            raise RuntimeError('NATIVE_GC_MASKED_STORAGE_INVALID')
        normalized[...,value] = np.where(mask==1.,normalized[...,value],0.)
    return normalized


def mask_native_gc_torch(raw,normalized,names):
    import torch
    pairs = native_gc_masking_pairs(names)
    if not pairs:
        return normalized
    vi = torch.tensor([v for v,m in pairs],device=raw.device)
    mi = torch.tensor([m for v,m in pairs],device=raw.device)
    mask,value = raw.index_select(-1,mi),raw.index_select(-1,vi)
    if bool((((mask!=0.)&(mask!=1.))|((mask==0.)&(value!=0.))).any()):
        raise RuntimeError('NATIVE_GC_MASKED_STORAGE_INVALID')
    result = normalized.clone()
    result.index_copy_(-1,vi,torch.where(mask==1.,normalized.index_select(-1,vi),0.))
    return result


def fit_native_m5_gc_surface_normalization(values,**kwargs):
    if any(key in kwargs for key in ('semantic_native_bounded_units','native_gc_domain','semantic_binary_fields','semantic_signed_ternary_units','allow_unobserved_train_fields','unobserved_units_profile','zero_support_profile','allow_constant_train_fields')):
        raise RuntimeError('NATIVE_GC_NORMALIZATION_POLICY_OVERRIDE')
    names,surface = kwargs['field_names'],kwargs['surface']
    result = fit_surface_normalization(values,native_gc_domain=True,semantic_native_bounded_units=True,
        semantic_binary_fields=native_gc_binary_fields(surface,names),
        semantic_signed_ternary_units=True,**kwargs)
    result['native_domain_contract_sha256'] = native_m5_input_domain_contract()['contract_sha256']
    return result


def require_native_m5_full_gc_input_normalization_contract(value,**kwargs):
    from gx1.contracts.entry_gc_mtf_history_v1 import require_gc_mtf_history,NATIVE_M5_LAYOUT_SCHEMA
    if not isinstance(value,dict) or not isinstance(value.get('gc_mtf_history'),dict):
        raise RuntimeError('NATIVE_GC_INPUT_NORMALIZATION_HISTORY')
    history = require_gc_mtf_history(value['gc_mtf_history'])
    if history['layout']['schema_version']!=NATIVE_M5_LAYOUT_SCHEMA:
        raise RuntimeError('NATIVE_GC_INPUT_NORMALIZATION_LEGACY_HISTORY')
    return require_native_m5_input_normalization_contract(value,_native_gc_history=history,**kwargs)


def build_native_m5_full_gc_input_normalization_contract(*,native_m5_manifest,
        feature_provider_contract_sha256,source_axes_sha256,fit_population,surfaces,ctx_cat,
        temporal_aliases,gc_mtf_history,native_gc_source_binding_sha256):
    payload = {'schema_version':NATIVE_M5_FULL_GC_NORMALIZATION_SCHEMA,
        'source_clock_contract':'native_m5_and_closed_higher_no_m1_v1',
        'native_m5_manifest':native_m5_manifest,'feature_provider_contract_sha256':feature_provider_contract_sha256,
        'source_axes_sha256':source_axes_sha256,'fit_population':fit_population,'surfaces':surfaces,
        'ctx_cat':ctx_cat,'temporal_aliases':temporal_aliases,
        'semantic_domain_contract_sha256':native_m5_input_domain_contract()['contract_sha256'],
        'gc_mtf_history':gc_mtf_history,'native_gc_source_binding_sha256':native_gc_source_binding_sha256,
        'native_gc_domain_contract_sha256':native_m5_gc_domain_contract()['contract_sha256']}
    return require_native_m5_full_gc_input_normalization_contract({**payload,'contract_sha256':_canonical_sha256(payload)})
