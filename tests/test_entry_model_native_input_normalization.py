from __future__ import annotations

import copy
import inspect

import numpy as np
import pytest
import torch

from gx1.contracts import entry_model_native_input_normalization_v1 as normalization_contract
from gx1.contracts.entry_model_native_input_normalization_v1 import (
    CTX_CAT_DOMAINS,
    EXPECTED_SURFACES,
    MatrixPopulationPart,
    apply_surface_normalization,
    build_input_normalization_contract,
    fit_ctx_cat_contract,
    fit_surface_normalization,
    invert_surface_normalization,
    require_input_normalization_contract,
)


def test_retired_ctx_owned_temporal_alias_statistics_api_is_absent() -> None:
    assert not hasattr(
        normalization_contract,
        "share_temporal_alias_stats_from_ctx",
    )


def _surface(name: str, *, width: int = 3) -> tuple[dict, list[str], np.ndarray]:
    names = [f"{name}_{index}" for index in range(width)]
    rows = np.arange(1, 129, dtype=np.float32)
    matrix = np.column_stack(
        [
            rows * 1000.0,
            (rows % 2 == 0).astype(np.float32),
            np.where(rows % 31 == 0, rows * 0.25, 0.0),
        ][:width]
    ).astype(np.float32)
    return (
        fit_surface_normalization(
            matrix,
            surface=name,
            field_names=names,
            column_chunk=2,
        ),
        names,
        matrix,
    )


def _contract() -> tuple[dict, dict[str, list[str]], dict[str, np.ndarray]]:
    surfaces = {}
    names = {}
    matrices = {}
    for surface in EXPECTED_SURFACES:
        fitted, field_names, matrix = _surface(surface)
        surfaces[surface] = fitted
        names[surface] = field_names
        matrices[surface] = matrix
    tf_lens = {tf: 96 for tf in ("M5", "M15", "H1", "H4", "D1")}
    tf_shifts = {"M5": 300, "M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}
    tf_windows = {
        tf: {
            "left_index_inclusive": 10,
            "right_index_exclusive": 138,
            "selected_unique_row_count": 128,
            "selected_row_indices_sha256": "6" * 64,
            "selected_row_values_sha256": "7" * 64,
            "time_min_utc": "2021-01-04T00:00:00+00:00",
            "time_max_utc": "2026-05-31T23:55:00+00:00",
        }
        for tf in tf_lens
    }
    lineage = {
        "dataset_run_id": "NORMALIZATION_TEST_RUN",
        "train_parquet_path": "/immutable/train.parquet",
        "train_parquet_sha256": "1" * 64,
        "train_manifest_path": "/immutable/train.manifest.json",
        "train_manifest_sha256": "2" * 64,
        "train_row_count": 128,
        "entry_train_decision_row_count": 96,
        "exit_train_decision_row_count": 32,
        "local_fit_row_count": 128,
        "context_fit_row_count": 128,
        "val_fit_row_count": 0,
        "test_fit_row_count": 0,
        "train_time_min_utc": "2021-01-05T00:00:00+00:00",
        "train_time_max_utc": "2026-05-31T23:59:59+00:00",
        "m5_prebuilt_path": "/immutable/xauusd_m5.parquet",
        "m5_prebuilt_sha256": "3" * 64,
        "mtf_cache_manifest_path": "/immutable/mtf/manifest.json",
        "mtf_cache_manifest_sha256": "4" * 64,
        "mtf_builder_version": "test_mtf_v2",
        "mtf_feature_names_sha256": "5" * 64,
        "per_tf_seq_lens": tf_lens,
        "per_tf_shift_seconds": tf_shifts,
        "per_tf_fit_windows": tf_windows,
    }
    ctx_rows = np.column_stack(
        [
            np.arange(128) % len(domain)
            for domain in CTX_CAT_DOMAINS.values()
        ]
    )
    return (
        build_input_normalization_contract(
            fit_start_utc="2021-01-05T00:00:00+00:00",
            fit_end_utc="2026-05-31T23:59:59+00:00",
            surfaces=surfaces,
            ctx_cat=fit_ctx_cat_contract(
                ctx_rows,
                field_names=list(CTX_CAT_DOMAINS),
            ),
            lineage=lineage,
            temporal_aliases=[],
        ),
        names,
        matrices,
    )


def test_robust_fit_scales_large_two_valued_and_sparse_fields_alike() -> None:
    # v7: a two-valued column has no identity exception any more. It is fitted
    # by the same median/IQR route as everything else, which is injective on
    # two points, so nothing about the evidence changes -- only the claim that
    # the fit knew the field's domain.
    fitted, _, matrix = _surface("signal")
    transformed = apply_surface_normalization(matrix, fitted)

    assert fitted["binary_mask"] == [0, 0, 0]
    assert fitted["binary_field_count"] == 0
    assert fitted["scale_source"][0] == "raw_iqr"
    assert fitted["scale_source"][1] == "raw_iqr"
    assert fitted["scale_source"][2] == "median_positive_abs_deviation"
    assert np.unique(transformed[:, 1]).size == np.unique(matrix[:, 1]).size
    order = np.argsort(matrix[:, 1], kind="stable")
    assert np.all(np.diff(transformed[order, 1]) >= 0.0)
    assert np.isfinite(transformed).all()
    np.testing.assert_allclose(
        invert_surface_normalization(transformed, fitted),
        matrix,
        rtol=2e-6,
        atol=2e-6,
    )


def test_sparse_burst_uses_data_deviation_without_tail_collapse() -> None:
    # Sparse-event evidence has a zero raw IQR. The scale is fitted from the
    # observed positive deviations; no tail-rate threshold changes it.
    rng = np.random.default_rng(7)
    values = np.zeros(10_000, dtype=np.float32)
    burst = rng.uniform(0.5, 1.0, size=1_500).astype(np.float32)
    values[:1_500] = burst
    matrix = values.reshape(-1, 1)

    fitted = fit_surface_normalization(
        matrix,
        surface="signal",
        field_names=["sparse_burst"],
    )
    assert fitted["scale_source"] == ["median_positive_abs_deviation"]
    transformed = apply_surface_normalization(matrix, fitted)
    assert np.isfinite(transformed).all()
    positive_raw = matrix[:, 0] > 0.0
    assert np.unique(transformed[positive_raw, 0]).size == np.unique(
        matrix[positive_raw, 0]
    ).size
    order = np.argsort(matrix[:, 0], kind="stable")
    assert np.all(np.diff(transformed[order, 0]) >= 0.0)


def test_extreme_tails_remain_distinct_monotonic_and_invertible() -> None:
    train = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]], dtype=np.float32)
    fitted = fit_surface_normalization(
        train,
        surface="signal",
        field_names=["tail"],
    )
    runtime = np.array(
        [[-1.0e20], [-1.0e12], [0.0], [1.0e12], [1.0e20]],
        dtype=np.float32,
    )
    transformed = apply_surface_normalization(runtime, fitted)
    assert np.isfinite(transformed).all()
    assert np.all(np.diff(transformed[:, 0]) > 0.0)
    assert np.unique(transformed[:, 0]).size == len(runtime)
    np.testing.assert_allclose(
        invert_surface_normalization(transformed, fitted),
        runtime,
        rtol=3e-6,
    )


def test_fit_rejects_nonfinite_and_constant_nonbinary_fields() -> None:
    with pytest.raises(RuntimeError, match="NONFINITE"):
        fit_surface_normalization(
            np.array([[1.0], [np.nan]], dtype=np.float32),
            surface="signal",
            field_names=["bad"],
        )
    with pytest.raises(RuntimeError, match="UNSCALEABLE"):
        fit_surface_normalization(
            np.full((8, 1), 2.0, dtype=np.float32),
            surface="signal",
            field_names=["constant"],
        )
    # Constant-one presence masks are not granted a binary identity exception:
    # TRAIN cannot learn the effect of their absent state.
    with pytest.raises(RuntimeError, match="UNSCALEABLE"):
        fit_surface_normalization(
            np.ones((8, 1), dtype=np.float32),
            surface="mtf_d1",
            field_names=["level_present"],
        )


def test_require_rejects_a_surface_that_carries_an_inferred_binary_mask() -> None:
    # A pre-v7 surface stamped ``binary_mask`` from its fit window. Those
    # center/scale values are a window artefact, not a fitted statistic, so the
    # surface is stale immutable bundle state and must not be re-admitted. The
    # mask is checked before the stats hash, so this test fails -- on the wrong
    # error code -- if the check is removed.
    fitted, names, _ = _surface("signal")
    stale = copy.deepcopy(fitted)
    stale["binary_mask"][1] = 1
    stale["binary_field_count"] = 1
    stale["center"][1] = 0.0
    stale["scale"][1] = 1.0
    stale["scale_source"][1] = "semantic_binary_identity"
    stale["train_transformed_min"][1] = 0.0
    stale["train_transformed_max"][1] = 1.0
    with pytest.raises(RuntimeError, match="BINARY_CONTRACT_INVALID"):
        normalization_contract.require_surface_normalization(
            stale,
            surface="signal",
            field_names=names,
        )


def test_source_declared_binary_field_preserves_constant_train_support() -> None:
    fitted = fit_surface_normalization(
        np.ones((8, 1), dtype=np.float32),
        surface="mtf_d1",
        field_names=["ema50_200_bull_state"],
    )
    assert fitted["binary_mask"] == [1]
    assert fitted["center"] == [0.0]
    assert fitted["scale"] == [1.0]
    assert fitted["scale_source"] == ["semantic_binary_identity"]
    assert fitted["train_transformed_min"] == [1.0]
    assert fitted["train_transformed_max"] == [1.0]
    assert normalization_contract.require_surface_normalization(
        fitted,
        surface="mtf_d1",
        field_names=["ema50_200_bull_state"],
    ) == fitted
    np.testing.assert_array_equal(
        apply_surface_normalization(
            np.array([[0.0], [1.0]], dtype=np.float32),
            fitted,
        ),
        np.array([[0.0], [1.0]], dtype=np.float32),
    )


def test_source_declared_binary_field_rejects_out_of_domain_train_value() -> None:
    with pytest.raises(RuntimeError, match="BINARY_DOMAIN_INVALID"):
        fit_surface_normalization(
            np.array([[0.0], [2.0]], dtype=np.float32),
            surface="mtf_d1",
            field_names=["ema50_200_bull_state"],
        )


def test_contract_binds_all_surface_names_stats_and_fit_lineage() -> None:
    contract, names, _ = _contract()

    assert require_input_normalization_contract(
        contract,
        expected_field_names=names,
        expected_ctx_cat_names=list(CTX_CAT_DOMAINS),
    ) == contract
    assert len(contract["contract_sha256"]) == 64
    assert tuple(contract["surfaces"]) == EXPECTED_SURFACES

    tampered = copy.deepcopy(contract)
    tampered["surfaces"]["ctx_cont"]["scale"][0] *= 2.0
    with pytest.raises(RuntimeError, match="STATS_HASH_MISMATCH"):
        require_input_normalization_contract(
            tampered,
            expected_field_names=names,
            expected_ctx_cat_names=list(CTX_CAT_DOMAINS),
        )
    support_mutation = copy.deepcopy(contract)
    support_mutation["surfaces"]["ctx_cont"]["train_transformed_max"][0] += 1.0
    with pytest.raises(RuntimeError, match="STATS_HASH_MISMATCH"):
        require_input_normalization_contract(
            support_mutation,
            expected_field_names=names,
            expected_ctx_cat_names=list(CTX_CAT_DOMAINS),
        )
    transform_mutation = copy.deepcopy(contract)
    transform_mutation["continuous_transform"] = "clipped"
    with pytest.raises(RuntimeError, match="CONTRACT_IDENTITY_INVALID"):
        require_input_normalization_contract(
            transform_mutation,
            expected_field_names=names,
            expected_ctx_cat_names=list(CTX_CAT_DOMAINS),
        )


def test_two_valued_fit_window_never_becomes_an_immutable_binary_domain() -> None:
    # THE regression this contract version exists for.
    #
    # ``ema_stack_aligned_v2`` emits exactly {-1.0, 0.0, +1.0} by construction:
    # htf_features fills every EMA-defined row with 0.0, then writes 1 on a
    # strictly ascending EMA stack and -1 on a strictly descending one. A TRAIN
    # window containing no bear stack therefore shows only {0, +1}. The pre-v7
    # fit read that window, stamped ``binary_mask``, and the first served -1
    # raised [ENTRY_INPUT_NORMALIZATION_BINARY_VALUE_INVALID] -- so no Entry
    # action at all, not even FLAT, could be produced in a daily downtrend.
    train = np.where(
        np.arange(256) % 3 == 0,
        1.0,
        0.0,
    ).astype(np.float32).reshape(-1, 1)
    fitted = fit_surface_normalization(
        train,
        surface="mtf_d1",
        field_names=["ema_stack_aligned_v2"],
    )
    assert fitted["binary_mask"] == [0]
    assert fitted["categorical_mask"] == [0]
    assert fitted["scale_source"] == ["raw_iqr"]

    served = np.array([[-1.0], [0.0], [1.0]], dtype=np.float32)
    transformed = apply_surface_normalization(served, fitted)
    assert np.isfinite(transformed).all()
    assert np.all(np.diff(transformed[:, 0]) > 0.0)
    assert np.unique(transformed[:, 0]).size == 3
    np.testing.assert_allclose(
        invert_surface_normalization(transformed, fitted),
        served,
        rtol=2e-6,
        atol=2e-6,
    )


def test_declared_domain_must_be_the_zero_based_range_the_embedding_indexes() -> None:
    # The runtime encoder builds ``nn.Embedding(len(domain), d_model)`` and
    # indexes it with the raw field value, so a signed domain is an
    # out-of-range table lookup rather than a strict-load failure. Declaring
    # one must fail at the contract, both on fit and on load.
    signed = np.array([[-1.0], [0.0], [1.0]] * 8, dtype=np.float32)
    with pytest.raises(RuntimeError, match="CATEGORICAL_FIELDS_INVALID"):
        fit_surface_normalization(
            signed,
            surface="mtf_d1",
            field_names=["signed_state"],
            semantic_categorical_domains={"signed_state": (-1, 0, 1)},
        )
    gapped = np.array([[0.0], [1.0], [3.0]] * 8, dtype=np.float32)
    with pytest.raises(RuntimeError, match="CATEGORICAL_FIELDS_INVALID"):
        fit_surface_normalization(
            gapped,
            surface="mtf_d1",
            field_names=["gapped_state"],
            semantic_categorical_domains={"gapped_state": (0, 1, 3)},
        )

    values = np.column_stack(
        [
            np.arange(25, dtype=np.float32),
            np.arange(25, dtype=np.float32) % 5,
        ]
    )
    fitted = fit_surface_normalization(
        values,
        surface="mtf_m5",
        field_names=["momentum", "regime_class_id"],
        semantic_categorical_domains={"regime_class_id": (0, 1, 2, 3, 4)},
    )
    stored = copy.deepcopy(fitted)
    stored["categorical_domains"]["regime_class_id"] = [0, 1, 2, 3, 5]
    with pytest.raises(RuntimeError, match="CATEGORICAL_CONTRACT_INVALID"):
        normalization_contract.require_surface_normalization(
            stored,
            surface="mtf_m5",
            field_names=["momentum", "regime_class_id"],
        )


def test_semantic_categorical_field_is_domain_checked_and_not_scaled() -> None:
    values = np.column_stack(
        [
            np.arange(25, dtype=np.float32),
            np.arange(25, dtype=np.float32) % 5,
        ]
    )
    fitted = fit_surface_normalization(
        values,
        surface="mtf_m5",
        field_names=["momentum", "regime_class_id"],
        semantic_categorical_domains={"regime_class_id": (0, 1, 2, 3, 4)},
    )
    transformed = apply_surface_normalization(values, fitted)

    assert fitted["categorical_mask"] == [0, 1]
    np.testing.assert_array_equal(transformed[:, 1], values[:, 1])
    changed = values.copy()
    changed[0, 1] = 5.0
    with pytest.raises(RuntimeError, match="CATEGORICAL_VALUE_INVALID"):
        apply_surface_normalization(changed, fitted)


def test_shared_population_fit_accepts_selected_sources_without_concatenation() -> None:
    entry = np.arange(1, 41, dtype=np.float32).reshape(-1, 1)
    exit_ = np.arange(101, 181, dtype=np.float32).reshape(-1, 1)
    fitted = fit_surface_normalization(
        [
            MatrixPopulationPart(entry, source="entry_m5"),
            MatrixPopulationPart(
                exit_,
                row_indices=np.arange(0, len(exit_), 2, dtype=np.int64),
                source="exit_m1",
            ),
        ],
        surface="signal",
        field_names=["shared_local"],
        row_count=80,
        column_chunk=32,
    )
    expected = np.concatenate([entry[:, 0], exit_[::2, 0]])
    assert fitted["fit_row_count"] == 80
    assert np.float32(fitted["center"][0]) == np.float32(np.median(expected))
    assert fitted["train_transformed_min"][0] < fitted["train_transformed_max"][0]


def test_numpy_torch_asinh_transform_parity_and_source_guards() -> None:
    values = np.array(
        [
            [-1.0e12, 0.0, 0.0],
            [-2.0, 1.0, 1.0],
            [0.0, 0.0, 2.0],
            [3.0, 1.0, 3.0],
            [1.0e12, 0.0, 4.0],
        ],
        dtype=np.float32,
    )
    fitted = fit_surface_normalization(
        values,
        surface="ctx_cont",
        field_names=["continuous", "two_valued", "category"],
        semantic_categorical_domains={"category": (0, 1, 2, 3, 4)},
    )
    numpy_result = apply_surface_normalization(values, fitted)
    raw = torch.from_numpy(values.copy())
    center = torch.tensor(fitted["center"], dtype=torch.float32)
    scale = torch.tensor(fitted["scale"], dtype=torch.float32)
    identity = torch.tensor(
        np.logical_or(fitted["binary_mask"], fitted["categorical_mask"]),
        dtype=torch.bool,
    )
    torch_result = torch.where(
        identity,
        raw.to(dtype=torch.float64),
        torch.asinh(
            (
                raw.to(dtype=torch.float64)
                - center.to(dtype=torch.float64)
            )
            / scale.to(dtype=torch.float64)
        ),
    ).to(dtype=raw.dtype)
    np.testing.assert_allclose(
        torch_result.numpy(),
        numpy_result,
        rtol=2e-6,
        atol=2e-6,
    )
    # Only the DECLARED categorical passes through as identity. The
    # two-valued column is fitted and transformed like any other field.
    np.testing.assert_array_equal(numpy_result[:, 2], values[:, 2])
    assert not np.array_equal(numpy_result[:, 1], values[:, 1])

    contract_source = inspect.getsource(normalization_contract)
    for retired in (
        "CLIP_ABS",
        "MAX_TRAIN_CLIP_RATE",
        "SCALE_FLOOR",
        "clip_cap_quantile",
        "saturated_presence_mask_identity",
        "np.clip",
    ):
        assert retired not in contract_source
    from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import (
        EntryV10CtxHybridTransformer,
    )

    model_source = inspect.getsource(
        EntryV10CtxHybridTransformer._normalize_input_surface
    )
    assert "torch.asinh(" in model_source
    assert "torch.clamp(" not in model_source


def test_asinh_affine_avoids_float32_intermediate_overflow() -> None:
    train = np.array(
        [[-2.0e-38], [-1.0e-38], [0.0], [1.0e-38], [2.0e-38]],
        dtype=np.float32,
    )
    fitted = fit_surface_normalization(
        train,
        surface="signal",
        field_names=["tiny_scale"],
    )
    runtime = np.array(
        [[-np.finfo(np.float32).max], [np.finfo(np.float32).max]],
        dtype=np.float32,
    )
    transformed = apply_surface_normalization(runtime, fitted)
    assert np.isfinite(transformed).all()
    assert transformed[0, 0] < transformed[1, 0]
    np.testing.assert_allclose(
        invert_surface_normalization(transformed, fitted),
        runtime,
        rtol=2e-5,
    )


def test_trainer_cgroup_preflight_rejects_uncapped_and_audit_without_training() -> None:
    from gx1.models.entry_v10 import entry_v10_ctx_train_v3 as trainer

    main_source = inspect.getsource(trainer.main)
    assert main_source.index("_require_trainer_cgroup_preflight()") < (
        main_source.index("_enforce_canonical_train_env_contract()")
    )
    assert main_source.index("_require_trainer_cgroup_preflight()") < (
        main_source.index("_resolve_explicit_train_split_artifacts(")
    )

    reads: list[str] = []
    memory = 10 * 1024**3
    swap = 512 * 1024**2
    files = {
        "/proc/self/cgroup": "0::/gx1-test.scope\n",
        "/sys/fs/cgroup/gx1-test.scope/memory.max": str(memory),
        "/sys/fs/cgroup/gx1-test.scope/memory.high": str(memory),
        "/sys/fs/cgroup/gx1-test.scope/memory.swap.max": str(swap),
        "/sys/fs/cgroup/gx1-test.scope/pids.max": "128",
    }

    def read_text(path) -> str:
        key = str(path)
        reads.append(key)
        return files[key]

    base_env = {
        "GX1_CAPPED_MEMORY_BYTES": str(memory),
        "GX1_CAPPED_SWAP_BYTES": str(swap),
        "GX1_CAPPED_TASKS_MAX": "128",
    }
    with pytest.raises(RuntimeError, match="CGROUP_CLASS_INVALID"):
        trainer._require_trainer_cgroup_preflight(
            environ=base_env,
            read_text=read_text,
        )
    assert reads == []
    with pytest.raises(RuntimeError, match="CGROUP_CLASS_INVALID"):
        trainer._require_trainer_cgroup_preflight(
            environ={**base_env, "GX1_CAPPED_CLASS": "audit"},
            read_text=read_text,
        )
    assert reads == []

    proof = trainer._require_trainer_cgroup_preflight(
        environ={**base_env, "GX1_CAPPED_CLASS": "trainer"},
        read_text=read_text,
    )
    assert proof["memory_max"] == proof["memory_high"] == memory
    assert proof["swap"] == swap
    assert proof["pids"] == 128

    with pytest.raises(RuntimeError, match="ENV_LIMIT_EXCEEDED"):
        trainer._require_trainer_cgroup_preflight(
            environ={
                **base_env,
                "GX1_CAPPED_CLASS": "trainer",
                "GX1_CAPPED_TASKS_MAX": "129",
            },
            read_text=read_text,
        )

    with pytest.raises(RuntimeError, match="ENV_ACTUAL_MISMATCH"):
        trainer._require_trainer_cgroup_preflight(
            environ={
                **base_env,
                "GX1_CAPPED_CLASS": "trainer",
                "GX1_CAPPED_MEMORY_BYTES": str(9 * 1024**3),
            },
            read_text=read_text,
        )


def test_cuda_trainer_guard_requires_exact_execution_tier_before_cuda_probe() -> None:
    from gx1.models.entry_v10 import entry_v10_ctx_train_v3 as trainer

    memory = 10 * 1024**3
    swap = 512 * 1024**2
    files = {
        "/proc/self/cgroup": "0::/gx1-cuda-trainer.scope\n",
        "/sys/fs/cgroup/gx1-cuda-trainer.scope/memory.max": str(memory),
        "/sys/fs/cgroup/gx1-cuda-trainer.scope/memory.high": str(memory),
        "/sys/fs/cgroup/gx1-cuda-trainer.scope/memory.swap.max": str(swap),
        "/sys/fs/cgroup/gx1-cuda-trainer.scope/pids.max": "64",
    }
    guarded_env = {
        "GX1_CAPPED_CLASS": "trainer",
        "GX1_CAPPED_MEMORY_BYTES": str(memory),
        "GX1_CAPPED_SWAP_BYTES": str(swap),
        "GX1_CAPPED_TASKS_MAX": "64",
        "GX1_CUDA_PRODUCER_GUARD": "false",
        "GX1_TRAINER_DEVICE": "cuda",
        "GX1_TRAINER_EXECUTION_MODE": "canonical",
    }

    proof = trainer._require_cuda_trainer_guard_execution(
        execution_tier="canonical",
        environ=guarded_env,
        read_text=lambda path: files[str(path)],
    )
    assert proof["class"] == "trainer"
    assert proof["memory_max"] == memory

    with pytest.raises(
        RuntimeError,
        match="ENTRY_TRAIN_CUDA_GUARD_GX1_TRAINER_EXECUTION_MODE_INVALID",
    ):
        trainer._require_cuda_trainer_guard_execution(
            execution_tier="attended_only",
            environ=guarded_env,
            read_text=lambda _path: pytest.fail("must fail before cgroup read"),
        )


@pytest.mark.parametrize("surface,field", [
    ("signal", "ctx_cont.d1_ema_stack_aligned_v2"),
    ("ctx_cont", "d1_ema_stack_aligned_v2"),
    ("mtf_d1", "bull_divergence_strength"),
])
@pytest.mark.parametrize("observed", [-1.0, 0.0, 1.0, 2.5])
def test_explicit_constant_prefix_preserves_unseen_values(surface, field, observed):
    values = np.full((8, 1), observed, dtype=np.float32)
    fitted = fit_surface_normalization(values, surface=surface, field_names=[field],
                                      allow_constant_train_fields=True)
    assert fitted["scale_source"] == ["constant_train_unit_scale"]
    assert fitted["center"] == [observed] and fitted["scale"] == [1.0]
    assert fitted["binary_mask"] == fitted["categorical_mask"] == [0]
    normalization_contract.require_surface_normalization(fitted, surface=surface, field_names=[field])
    # Future values are not selected from or limited to observed TRAIN support.
    served = np.array([[-9.0], [-1.0], [0.0], [1.0], [17.0]], dtype=np.float32)
    transformed = apply_surface_normalization(served, fitted)
    assert np.isfinite(transformed).all() and np.all(np.diff(transformed[:, 0]) > 0)
    np.testing.assert_allclose(invert_surface_normalization(transformed, fitted), served, atol=3e-6)
    with pytest.raises(RuntimeError, match="UNSCALEABLE"):
        fit_surface_normalization(values, surface=surface, field_names=[field])


@pytest.mark.parametrize("event", [0.5902255773544312, 1.0])
def test_october_m5_single_apex_event_uses_source_bounded_unit(event):
    from gx1.contracts import entry_native_direction_prefix_units_v1 as units

    profile = units.october_prefix_units_profile()
    values = np.zeros((12, 1), dtype=np.float32)
    values[7, 0] = np.float32(event)
    args = dict(surface="mtf_m5", field_names=["geomchan_apex_proximity"],
                allow_constant_train_fields=True)
    with pytest.raises(RuntimeError, match="UNSCALEABLE"):
        fit_surface_normalization(values, **args)
    fitted = fit_surface_normalization(values, **args, unobserved_units_profile=profile)
    assert fitted["center"] == [0.] and fitted["scale"] == [1.]
    assert fitted["scale_source"] == ["source_bounded_unit_scale"]
    normalization_contract.require_surface_normalization(
        fitted, surface="mtf_m5", field_names=args["field_names"],
        unobserved_units_profile=profile)
    transformed = apply_surface_normalization(values, fitted)
    assert transformed[7, 0] > 0 and np.count_nonzero(transformed) == 1
    np.testing.assert_allclose(invert_surface_normalization(transformed, fitted), values, atol=1e-7)
    with pytest.raises(RuntimeError, match="SOURCE_BOUNDED_UNIT_CONTRACT_INVALID"):
        normalization_contract.require_surface_normalization(
            fitted, surface="mtf_m5", field_names=args["field_names"])
    stale = copy.deepcopy(fitted)
    stale["scale_source"] = ["raw_iqr"]
    with pytest.raises(RuntimeError, match="STATS_HASH_MISMATCH"):
        normalization_contract.require_surface_normalization(
            stale, surface="mtf_m5", field_names=args["field_names"],
            unobserved_units_profile=profile)


def test_october_m5_source_unit_rejects_out_of_domain_and_other_fields():
    from gx1.contracts import entry_native_direction_prefix_units_v1 as units

    profile = units.october_prefix_units_profile()
    values = np.zeros((12, 1), dtype=np.float32)
    values[7, 0] = 1.25
    with pytest.raises(RuntimeError, match="SOURCE_BOUNDED_UNIT_DOMAIN_INVALID"):
        fit_surface_normalization(values, surface="mtf_m5",
            field_names=["geomchan_apex_proximity"],
            allow_constant_train_fields=True, unobserved_units_profile=profile)
    values[7, 0] = 0.5
    for surface, field in (("mtf_m15", "geomchan_apex_proximity"),
                           ("mtf_m5", "unrelated_feature")):
        with pytest.raises(RuntimeError, match="UNSCALEABLE"):
            fit_surface_normalization(values, surface=surface, field_names=[field],
                allow_constant_train_fields=True, unobserved_units_profile=profile)


def test_constant_opt_in_does_not_change_nonconstant_statistics():
    values = np.array([[0., 1.], [0., 2.], [0., 3.], [4., 4.]], dtype=np.float32)
    args = dict(surface="signal", field_names=["rare", "continuous"])
    assert fit_surface_normalization(values, **args) == fit_surface_normalization(
        values, **args, allow_constant_train_fields=True)


@pytest.mark.parametrize("fault", ["scale", "support", "policy"])
def test_constant_unit_contract_fails_closed(fault):
    values = np.zeros((8, 1), dtype=np.float32)
    if fault == "policy":
        with pytest.raises(RuntimeError, match="CONSTANT_POLICY_INVALID"):
            fit_surface_normalization(values, surface="signal", field_names=["f"],
                                      allow_constant_train_fields=1)
        return
    fitted = fit_surface_normalization(values, surface="signal", field_names=["f"],
                                      allow_constant_train_fields=True)
    if fault == "scale": fitted["scale"] = [2.0]
    else: fitted["train_transformed_max"] = [1.0]
    with pytest.raises(RuntimeError, match="CONSTANT_UNIT_INVALID"):
        normalization_contract.require_surface_normalization(fitted, surface="signal", field_names=["f"])


@pytest.mark.parametrize("surface,prefix", [("mtf_h4", ""), ("mtf_d1", ""), ("ctx_cont", "ctx_cont.")])
def test_source_range_observation_mask_has_unit_identity_even_when_always_one(surface, prefix):
    names = [prefix + "close_distance_below_high_range_fraction", prefix + "close_range_observed"]
    raw = np.column_stack((np.linspace(0.1, 0.9, 12), np.ones(12))).astype(np.float32)
    fitted = fit_surface_normalization(raw, surface=surface, field_names=names)
    assert fitted["binary_mask"] == [0, 1]
    assert fitted["center"][1] == 0.0 and fitted["scale"][1] == 1.0
    assert fitted["scale_source"][1] == "semantic_binary_identity"
    served = apply_surface_normalization(raw, fitted)
    np.testing.assert_array_equal(served[:, 1], raw[:, 1])


def test_unobserved_range_fraction_is_excluded_from_fit_and_hard_zero_in_both_transforms():
    from gx1.features.micro_structure_v1 import mask_normalized_range_torch
    names = ["close_distance_below_high_range_fraction", "close_range_observed"]
    raw = np.asarray([[0.0, 0.0], [0.2, 1.0], [0.4, 1.0], [0.8, 1.0]], np.float32)
    fitted = fit_surface_normalization(raw, surface="mtf_d1", field_names=names)
    assert fitted["center"][0] == np.float32(0.4)
    expected_iqr = np.float32(np.quantile(raw[1:, 0], .75) - np.quantile(raw[1:, 0], .25))
    assert fitted["scale"][0] == expected_iqr
    served = apply_surface_normalization(raw, fitted)
    assert served[0, 0] == 0.0 and served[0, 1] == 0.0
    tensor = torch.from_numpy(raw)
    normalized = torch.asinh((tensor - torch.tensor(fitted["center"])) / torch.tensor(fitted["scale"]))
    normalized[:, 1] = tensor[:, 1]
    normalized = mask_normalized_range_torch(tensor, normalized, names)
    np.testing.assert_allclose(normalized.numpy(), served, atol=np.finfo(np.float32).eps)
    np.testing.assert_allclose(invert_surface_normalization(served, fitted), raw, atol=np.finfo(np.float32).eps)
    bad = raw.copy(); bad[0, 0] = 0.5
    with pytest.raises(RuntimeError, match="OBSERVATION.*STORAGE"):
        fit_surface_normalization(bad, surface="mtf_d1", field_names=names)
    with pytest.raises(RuntimeError, match="OBSERVATION.*STORAGE"):
        apply_surface_normalization(bad, fitted)
    with pytest.raises(RuntimeError, match="OBSERVATION.*STORAGE"):
        mask_normalized_range_torch(torch.from_numpy(bad), torch.from_numpy(bad), names)


def test_range_fraction_without_its_source_observation_mask_fails_closed():
    with pytest.raises(RuntimeError, match="MICRO_RANGE_OBSERVATION_MASK_MISSING"):
        fit_surface_normalization(np.arange(8, dtype=np.float32).reshape(-1, 1),
            surface="ctx_cont", field_names=["ctx_cont.close_distance_below_high_range_fraction"])


@pytest.mark.parametrize("observed_constant", [0.0, 1.0, 2.5])
@pytest.mark.parametrize("partitioned", [False, True])
def test_temporal_alias_support_preserves_observed_gc_constants(observed_constant, partitioned):
    gc = normalization_contract._gc_context
    value = "gc_m15_observed_executed_trade_size_min_contracts"
    assert value in gc.VALUE_FIELDS and value not in gc.STRUCTURAL_VALUE_FIELDS
    other = next(name for name in gc.VALUE_FIELDS
                 if name != value and name not in gc.STRUCTURAL_VALUE_FIELDS)
    observed_fields = dict(zip(gc.VALUE_FIELDS, gc.OBSERVED_FIELDS))
    names = [value, "ordinary", observed_fields[value], other, observed_fields[other]]
    mask = np.asarray([0., 1., 1., 0., 1., 1., 1., 0.], np.float32)
    raw = np.column_stack((mask * observed_constant, np.arange(8, dtype=np.float32),
                           mask, mask * 3., mask)).astype(np.float32)
    values = ([MatrixPopulationPart(raw[:3], source="first"),
               MatrixPopulationPart(raw[3:], source="last")] if partitioned else raw)
    original = raw.copy()
    fitted = fit_surface_normalization(values, surface="ctx_cont", field_names=names, column_chunk=1)
    signal_names = ["ctx_cont." + name for name in names]
    signal = fit_surface_normalization(values, surface="signal", field_names=signal_names, column_chunk=1)
    # The other GC field is deliberately NOT an alias: recomputing support
    # must preserve every field's mask, not just the fields receiving statistics.
    aliases = [{"signal_index": i, "ctx_cont_index": i,
                "signal_field": signal_names[i], "ctx_cont_field": names[i]} for i in (0, 2)]
    shared = normalization_contract.share_temporal_alias_stats_from_signal(
        fitted, signal, temporal_aliases=aliases, ctx_cont_values=values)
    assert shared == fitted
    normalization_contract.require_surface_normalization(shared, surface="ctx_cont", field_names=names)
    served = apply_surface_normalization(raw, shared)
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_array_equal(served[:, (0, 3)], np.zeros((8, 2), np.float32))
    np.testing.assert_array_equal(served[:, (2, 4)], raw[:, (2, 4)])
    for i in (0, 3):
        assert shared["scale_source"][i] == "constant_train_unit_scale"
        assert shared["center"][i] == raw[mask == 1., i][0]
        assert shared["scale"][i] == 1.0 and shared["binary_mask"][i] == 0
    for i in (2, 4):
        assert shared["scale_source"][i] == "semantic_binary_identity"
        assert shared["center"][i] == 0.0 and shared["scale"][i] == 1.0
    # Contract support is measured in float64; the serving result is float32.
    np.testing.assert_allclose(np.min(served, axis=0), shared["train_transformed_min"],
                               rtol=np.finfo(np.float32).eps, atol=np.finfo(np.float32).eps)
    np.testing.assert_allclose(np.max(served, axis=0), shared["train_transformed_max"],
                               rtol=np.finfo(np.float32).eps, atol=np.finfo(np.float32).eps)


@pytest.mark.parametrize("fault", ["mask_domain", "unobserved_storage"])
def test_temporal_alias_support_rejects_invalid_gc_mask_or_storage(fault):
    gc = normalization_contract._gc_context
    value = "gc_m15_observed_executed_trade_size_min_contracts"
    observed = dict(zip(gc.VALUE_FIELDS, gc.OBSERVED_FIELDS))[value]
    names = [value, observed]
    raw = np.asarray([[0., 0.], [1., 1.], [1., 1.]], np.float32)
    fitted = fit_surface_normalization(raw, surface="ctx_cont", field_names=names, column_chunk=1)
    bad = raw.copy()
    if fault == "mask_domain":
        bad[0, 1] = 0.5
    else:
        bad[0, 0] = 1.0
    with pytest.raises(RuntimeError, match="OBSERVATION.*STORAGE"):
        normalization_contract.share_temporal_alias_stats_from_signal(
            fitted, fitted, temporal_aliases=[], ctx_cont_values=bad)


# 209: synthetic source-pair fixtures; no market payload or model instance.
def _unobserved_prefix_case(kind: str, *, observed: bool = False):
    gc = normalization_contract._gc_context
    value = ("gc_d1_observed_proxy_ob_bear_active" if kind == "binary" else
             "gc_m15_observed_executed_trade_size_min_contracts")
    assert kind in {"continuous", "binary", "categorical"}
    assert value in gc.VALUE_FIELDS
    mask = dict(zip(gc.VALUE_FIELDS, gc.OBSERVED_FIELDS))[value]
    raw = np.zeros((8, 3), dtype=np.float32)
    raw[:, 2] = np.arange(1, 9, dtype=np.float32)
    if observed:
        raw[:, 1] = [0., 1., 1., 0., 1., 1., 1., 0.]
        supported = {"continuous": [1., 2., 3., 4., 5.],
                     "binary": [0., 1., 0., 1., 1.],
                     "categorical": [0., 1., 2., 1., 0.]}
        raw[raw[:, 1] == 1., 0] = supported[kind]
    kwargs = dict(surface="ctx_cont", field_names=[value, mask, "ordinary"],
                  column_chunk=1)
    if kind == "binary":
        kwargs["semantic_binary_fields"] = [value]
    if kind == "categorical":
        # Explicit synthetic nominal schema on a real source-defined pair;
        # this does not assign a nominal domain to the market producer.
        kwargs["semantic_categorical_domains"] = {value: (0, 1, 2)}
    return raw, kwargs


def test_unobserved_prefix_default_retains_legacy_schema_and_hash():
    raw = np.asarray([[0.], [1.], [0.], [1.]], dtype=np.float32)
    kwargs = dict(surface="mtf_d1", field_names=["ema50_200_bull_state"])
    default = fit_surface_normalization(raw, **kwargs)
    explicit = fit_surface_normalization(raw, **kwargs,
                                         allow_unobserved_train_fields=False)
    assert default == explicit
    assert len(default) == 17
    assert "allow_unobserved_train_fields" not in default
    assert "observed_fit_counts" not in default
    assert default["center"] == [0.] and default["scale"] == [1.]
    assert default["binary_mask"] == [1]
    assert default["train_transformed_min"] == [0.]
    assert default["train_transformed_max"] == [1.]
    assert default["stats_sha256"] == "3d197c1314914bc6b773fdd0c851b788a1c8004b357720a383bc7537d4b0bbfc"
    normalization_contract.require_surface_normalization(default, **kwargs)
    assert inspect.signature(fit_surface_normalization).parameters[
        "allow_unobserved_train_fields"].default is False


@pytest.mark.parametrize("flag", [
    pytest.param(0, id="integer-zero"), pytest.param(1, id="integer-one"),
    pytest.param(None, id="none"), pytest.param("true", id="string"),
    pytest.param(np.bool_(True), id="numpy-bool"),
])
def test_unobserved_prefix_policy_requires_strict_bool(flag):
    raw, kwargs = _unobserved_prefix_case("continuous", observed=True)
    with pytest.raises(RuntimeError, match="POLICY_INVALID"):
        fit_surface_normalization(raw, **kwargs,
                                  allow_unobserved_train_fields=flag)


@pytest.mark.parametrize("kind", ["continuous", "binary"])
@pytest.mark.parametrize("policy", ["omitted", "false"])
def test_unobserved_prefix_default_rejects_empty_source_mask(kind, policy):
    raw, kwargs = _unobserved_prefix_case(kind)
    if policy == "false":
        kwargs["allow_unobserved_train_fields"] = False
    with pytest.raises(RuntimeError, match="NO_PHYSICAL_TRAIN_OBSERVATIONS"):
        fit_surface_normalization(raw, **kwargs)


@pytest.mark.parametrize("kind", ["continuous", "binary", "categorical"])
@pytest.mark.parametrize("partitioned", [False, True])
def test_unobserved_prefix_opt_in_preserves_empty_domains_and_inference(kind, partitioned):
    raw, kwargs = _unobserved_prefix_case(kind)
    original = raw.copy()
    population = ([MatrixPopulationPart(raw[:3], source="first"),
                   MatrixPopulationPart(raw[3:], source="last")]
                  if partitioned else raw)
    fitted = fit_surface_normalization(population, **kwargs,
                                      allow_unobserved_train_fields=True)
    assert fitted["allow_unobserved_train_fields"] is True
    assert fitted["observed_fit_counts"] == [0, 8, 8]
    assert all(type(n) is int for n in fitted["observed_fit_counts"])
    assert fitted["center"][0] == 0. and fitted["scale"][0] == 1.
    assert fitted["train_transformed_min"][0] == 0.
    assert fitted["train_transformed_max"][0] == 0.
    expected_source = {"continuous": "unobserved_prefix_unit_scale",
                       "binary": "semantic_binary_identity",
                       "categorical": "categorical_embedding_identity"}[kind]
    assert fitted["scale_source"][0] == expected_source
    assert fitted["binary_mask"][0] == int(kind == "binary")
    assert fitted["categorical_mask"][0] == int(kind == "categorical")
    np.testing.assert_array_equal(raw, original)
    train_encoded = apply_surface_normalization(raw, fitted)
    np.testing.assert_array_equal(train_encoded[:, :2], np.zeros((8, 2), np.float32))
    served = np.asarray([[0., 0., 1.], [0., 1., 2.],
                         [0., 1., 3.], [0., 1., 4.]], dtype=np.float32)
    served[:, 0] = {"continuous": [0., 0., -3., 7.],
                    "binary": [0., 0., 1., 1.],
                    "categorical": [0., 0., 2., 1.]}[kind]
    served_original = served.copy()
    encoded = apply_surface_normalization(served, fitted)
    expected = (np.arcsinh(served[:, 0].astype(np.float64)).astype(np.float32)
                if kind == "continuous" else served[:, 0])
    np.testing.assert_array_equal(encoded[:, 0], expected)
    np.testing.assert_array_equal(encoded[:, 1], served[:, 1])
    assert encoded[0, 0] == encoded[1, 0] == 0.
    assert encoded[0, 1] == 0. and encoded[1, 1] == 1.
    np.testing.assert_allclose(invert_surface_normalization(encoded, fitted), served,
                               rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(served, served_original)


@pytest.mark.parametrize("kind", ["continuous", "binary", "categorical"])
def test_unobserved_prefix_opt_in_preserves_nonempty_statistics(kind):
    raw, kwargs = _unobserved_prefix_case(kind, observed=True)
    default = fit_surface_normalization(raw, **kwargs)
    explicit = fit_surface_normalization(raw, **kwargs,
                                         allow_unobserved_train_fields=False)
    opt_in = fit_surface_normalization(raw, **kwargs,
                                       allow_unobserved_train_fields=True)
    assert default == explicit
    assert set(opt_in) - set(default) == {
        "allow_unobserved_train_fields", "observed_fit_counts"}
    assert {k: v for k, v in opt_in.items() if k in default} == default
    assert opt_in["stats_sha256"] == default["stats_sha256"]
    assert opt_in["allow_unobserved_train_fields"] is True
    assert opt_in["observed_fit_counts"] == [5, 8, 8]
    assert all(type(n) is int for n in opt_in["observed_fit_counts"])
    if kind == "continuous":
        assert opt_in["center"] == [3., 0., 4.5]
        assert opt_in["scale"] == [2., 1., 3.5]
    np.testing.assert_array_equal(apply_surface_normalization(raw, opt_in),
                                  apply_surface_normalization(raw, default))


@pytest.mark.parametrize("observed_constant", [0., 0.25])
def test_unobserved_prefix_is_distinct_from_observed_constant(observed_constant):
    raw, kwargs = _unobserved_prefix_case("continuous")
    observed = np.asarray([0., 1., 1., 0., 1., 1., 1., 0.], np.float32)
    raw = np.column_stack((raw[:, :2], observed * observed_constant,
                           observed, raw[:, 2])).astype(np.float32)
    kwargs["field_names"] = kwargs["field_names"][:2] + [
        "close_distance_below_high_range_fraction", "close_range_observed", "ordinary"]
    fitted = fit_surface_normalization(raw, **kwargs,
                                      allow_unobserved_train_fields=True)
    assert fitted["observed_fit_counts"] == [0, 8, 5, 8, 8]
    assert fitted["center"][0] == 0. and fitted["center"][2] == observed_constant
    assert fitted["scale"][0] == fitted["scale"][2] == 1.
    assert fitted["scale_source"][0] == "unobserved_prefix_unit_scale"
    assert fitted["scale_source"][2] == "constant_train_unit_scale"
    np.testing.assert_array_equal(apply_surface_normalization(raw, fitted)[:, (0, 2)],
                                  np.zeros((8, 2), np.float32))


@pytest.mark.parametrize("fault", ["missing_mask", "mask_domain", "masked_storage",
    "nonfinite", "binary_domain", "categorical_domain", "category_declaration",
    "unpaired_constant"])
def test_unobserved_prefix_opt_in_rejects_invalid_fit_evidence(fault):
    kind = ("binary" if fault == "binary_domain" else
            "categorical" if fault in {"categorical_domain", "category_declaration"}
            else "continuous")
    raw, kwargs = _unobserved_prefix_case(kind)
    if fault == "missing_mask":
        raw = raw[:, (0, 2)]
        kwargs["field_names"] = [kwargs["field_names"][i] for i in (0, 2)]
        error = "OBSERVATION_FIELD_MISSING"
    elif fault == "mask_domain":
        raw[0, 1] = 0.5
        error = "OBSERVATION"
    elif fault == "masked_storage":
        raw[0, 0] = 1.
        error = "OBSERVATION"
    elif fault == "nonfinite":
        raw[0, 0] = np.nan
        error = "NONFINITE"
    elif fault == "binary_domain":
        raw[0, :2] = [2., 1.]
        error = "BINARY_DOMAIN_INVALID"
    elif fault == "categorical_domain":
        raw[0, :2] = [3., 1.]
        error = "CATEGORICAL_DOMAIN_INVALID"
    elif fault == "category_declaration":
        kwargs["semantic_categorical_domains"][kwargs["field_names"][0]] = (0, 2)
        error = "CATEGORICAL_FIELDS_INVALID"
    else:
        raw[:, 2] = 0.
        error = "UNSCALEABLE"
    with pytest.raises(RuntimeError, match=error):
        fit_surface_normalization(raw, **kwargs,
                                  allow_unobserved_train_fields=True)


@pytest.mark.parametrize("fault", ["mask_domain", "masked_storage", "nonfinite",
                                   "binary_domain", "categorical_domain"])
def test_unobserved_prefix_opt_in_keeps_inference_guards(fault):
    kind = ("binary" if fault == "binary_domain" else
            "categorical" if fault == "categorical_domain" else "continuous")
    raw, kwargs = _unobserved_prefix_case(kind)
    fitted = fit_surface_normalization(raw, **kwargs,
                                      allow_unobserved_train_fields=True)
    served = raw[:2].copy()
    if fault == "mask_domain":
        served[0, 1] = 0.5
        error = "BINARY_VALUE_INVALID"
    elif fault == "masked_storage":
        served[0, 0] = 1.
        error = "MASKED_STORAGE_INVALID"
    elif fault == "nonfinite":
        served[0, 0] = np.inf
        error = "NONFINITE"
    elif fault == "binary_domain":
        served[0, :2] = [2., 1.]
        error = "BINARY_VALUE_INVALID"
    else:
        served[0, :2] = [3., 1.]
        error = "CATEGORICAL_VALUE_INVALID"
    with pytest.raises(RuntimeError, match=error):
        apply_surface_normalization(served, fitted)


@pytest.mark.parametrize("metadata", ["both", "flag_only", "counts_only"])
def test_unobserved_prefix_metadata_is_rejected_by_native_validator(metadata):
    raw, kwargs = _unobserved_prefix_case("continuous", observed=True)
    fitted = fit_surface_normalization(raw, **kwargs,
                                      allow_unobserved_train_fields=True)
    extra = {k: fitted[k] for k in ("allow_unobserved_train_fields", "observed_fit_counts")}
    native = {k: v for k, v in fitted.items() if k not in extra}
    normalization_contract.require_surface_normalization(
        native, surface=kwargs["surface"], field_names=kwargs["field_names"])
    if metadata != "both":
        extra.pop("observed_fit_counts" if metadata == "flag_only" else
                  "allow_unobserved_train_fields")
    with pytest.raises(RuntimeError, match="SURFACE_SCHEMA_INVALID"):
        normalization_contract.require_surface_normalization(
            {**native, **extra}, surface=kwargs["surface"],
            field_names=kwargs["field_names"])


def native_m5_normalization_fixture(*, technical_only=False):
    """Fresh synthetic native statistics without an Entry/Exit lineage packet."""
    from gx1.contracts import entry_model_native_input_normalization_v1 as owner
    from gx1.features import entry_specialist_feature_groups_v1 as groups
    from tests.test_entry_v10_ctx_model_shapes import _valid_range_observation_input
    profile = (groups.compile_technical_only_entry_execution_profile() if technical_only
               else groups.compile_full_ta_entry_execution_profile())
    fields = profile['physical_field_names']
    rows = 32
    axis = np.arange(rows, dtype=np.float32)
    surfaces, raw = {}, {}
    names_by_surface = {'signal': list(fields['signal']), 'ctx_cont': list(fields['ctx_cont']),
                        **{'mtf_' + tf.lower(): list(fields['mtf']) for tf in owner.EXPECTED_TFS}}
    if technical_only:
        # The technical profile uses its own projected context column indices.
        aliases = [dict(signal_index=i, ctx_cont_index=j, signal_field=fields['signal'][i],
                        ctx_cont_field=fields['ctx_cont'][j],
                        specialist=groups.classify_entry_specialist_feature(fields['signal'][i]))
                   for i, j in zip(profile['temporal_alias_signal_indices'],
                                   profile['temporal_alias_ctx_cont_indices'], strict=True)]
    else:
        aliases = groups.model_native_context_temporal_alias_policy(fields['signal'])['aliases']
    for surface, names in names_by_surface.items():
        values = np.column_stack([axis * (.01 + (i + 1) / 1000) + i % 3 for i in range(len(names))])
        values = _valid_range_observation_input(torch.from_numpy(values.astype(np.float32)), names).numpy()
        domains = (owner.MTF_SEMANTIC_CATEGORICAL_DOMAINS if surface.startswith('mtf_')
                   else owner.SIGNAL_SEMANTIC_CATEGORICAL_DOMAINS if surface == 'signal'
                   else owner.CTX_CONT_SEMANTIC_CATEGORICAL_DOMAINS)
        domains = {name: domain for name, domain in domains.items() if name in names}
        for name, domain in domains.items():
            values[:, names.index(name)] = np.asarray(domain)[np.arange(rows) % len(domain)]
        for name in owner.signed_ternary_unit_fields(surface):
            if name in names:
                values[:, names.index(name)] = axis % 3 - 1
        for name in owner.native_m5_binary_fields(surface, names):
            values[:, names.index(name)] = axis % 2
        raw[surface] = _valid_range_observation_input(torch.from_numpy(values), names).numpy()
    for alias in aliases:
        raw['signal'][:, alias['signal_index']] = raw['ctx_cont'][:, alias['ctx_cont_index']]
    for surface, names in names_by_surface.items():
        domains = (owner.MTF_SEMANTIC_CATEGORICAL_DOMAINS if surface.startswith('mtf_')
                   else owner.SIGNAL_SEMANTIC_CATEGORICAL_DOMAINS if surface == 'signal'
                   else owner.CTX_CONT_SEMANTIC_CATEGORICAL_DOMAINS)
        surfaces[surface] = owner.fit_native_m5_surface_normalization(
            raw[surface], surface=surface, field_names=names,
            semantic_categorical_domains={name: domain for name, domain in domains.items() if name in names})
    surfaces['ctx_cont'] = owner.share_temporal_alias_stats_from_signal(
        surfaces['ctx_cont'], surfaces['signal'], temporal_aliases=aliases,
        ctx_cont_values=raw['ctx_cont'])
    cats = np.column_stack([np.arange(rows) % len(domain) for domain in owner.CTX_CAT_DOMAINS.values()])
    ctx_cat = owner.fit_ctx_cat_contract(cats, field_names=list(owner.CTX_CAT_DOMAINS))
    population = {'cutoff_ns': 1727740800000000000, 'first_issue_ns': 1714521600000000000,
        'last_issue_ns': 1714530900000000000, 'issue_rows': rows,
        'selected_issue_ns_sha256': '1' * 64, 'selected_source_rows_sha256': '2' * 64,
        'local_rows': rows, 'context_rows': rows,
        'per_tf': {tf: {'rows': rows, 'source_rows_sha256': '3' * 64,
                       'available_ns_sha256': '4' * 64} for tf in owner.EXPECTED_TFS}}
    from gx1.contracts.market_state_native_m5_feature_inputs_v1 import native_m5_feature_provider_contract
    provider = native_m5_feature_provider_contract(technical_only=technical_only)
    normalization = owner.build_native_m5_input_normalization_contract(
        native_m5_manifest={'path': '/synthetic/NATIVE_M5_MANIFEST.json', 'sha256': '5' * 64},
        feature_provider_contract_sha256=provider['contract_sha256'],
        execution_profile=provider['execution_profile'] if technical_only else None,
        source_axes_sha256='7' * 64,
        fit_population=population, surfaces=surfaces, ctx_cat=ctx_cat, temporal_aliases=aliases)
    return normalization, raw, cats


def test_native_m5_normalization_has_independent_schema_and_rejects_legacy_lineage():
    from gx1.contracts import entry_model_native_input_normalization_v1 as owner
    normalization, _, _ = native_m5_normalization_fixture()
    names = {key: value['field_names'] for key, value in normalization['surfaces'].items()}
    result = owner.require_input_normalization_contract(
        normalization, expected_field_names=names, expected_ctx_cat_names=list(owner.CTX_CAT_DOMAINS))
    assert result == normalization and 'ta_projection' not in result
    legacy = dict(normalization, ta_projection={'source': '/forbidden/M1'})
    with pytest.raises(RuntimeError, match='NATIVE_M5_NORMALIZATION_KEYS'):
        owner.require_native_m5_input_normalization_contract(legacy)
    bad = dict(normalization, source_clock_contract='closed_ohlcv_native_clock_v1')
    with pytest.raises(RuntimeError, match='NATIVE_M5_NORMALIZATION_IDENTITY'):
        owner.require_native_m5_input_normalization_contract(bad)
    late = dict(normalization, fit_population={**normalization['fit_population'],
        'cutoff_ns': owner.NATIVE_M5_TRAIN_FIT_CUTOFF_NS + 300_000_000_000})
    with pytest.raises(RuntimeError, match='NATIVE_M5_NORMALIZATION_TRAIN_FIT_CUTOFF'):
        owner.require_native_m5_input_normalization_contract(late)


@pytest.mark.parametrize('surface,field', [
    ('signal', 'ctx_cont.' + tf.lower() + '_ema_stack_aligned_v2') for tf in ('M5','M15','H1','H4','D1')
] + [('ctx_cont', tf.lower() + '_ema_stack_aligned_v2') for tf in ('M5','M15','H1','H4','D1')]
  + [('mtf_' + tf.lower(), 'ema_stack_aligned_v2') for tf in ('M5','M15','H1','H4','D1')])
def test_native_signed_ema_units_preserve_bear_flat_bull_after_constant_fit(surface, field):
    owner = normalization_contract
    train = np.ones((8, 1), np.float32)
    fitted = owner.fit_native_m5_surface_normalization(train, surface=surface, field_names=[field])
    assert fitted['center'] == [0.] and fitted['scale'] == [1.]
    assert fitted['binary_mask'] == fitted['categorical_mask'] == [0]
    assert fitted['scale_source'] == [owner.SIGNED_TERNARY_UNIT_SCALE_SOURCE]
    served = np.array([[-1.], [0.], [1.]], np.float32)
    actual = owner.apply_surface_normalization(served, fitted)
    np.testing.assert_allclose(actual, np.arcsinh(served), rtol=1e-7)
    assert np.all(np.diff(actual[:, 0]) > 0.)
    np.testing.assert_allclose(owner.invert_surface_normalization(actual, fitted), served, atol=1e-7)
    with pytest.raises(RuntimeError, match='SIGNED_TERNARY_DOMAIN_INVALID'):
        owner.apply_surface_normalization(np.array([[2.]], np.float32), fitted)
    with pytest.raises(RuntimeError, match='SIGNED_TERNARY_DOMAIN_INVALID'):
        owner.fit_native_m5_surface_normalization(np.full((8, 1), 2., np.float32), surface=surface, field_names=[field])
    with pytest.raises(RuntimeError, match='UNSCALEABLE'):
        owner.fit_native_m5_surface_normalization(train, surface=surface, field_names=['unknown_continuous'])


def test_native_normalization_requires_explicit_signed_domain_policy():
    owner = normalization_contract
    fitted, _, _ = native_m5_normalization_fixture()
    bad = dict(fitted, semantic_domain_contract_sha256='0' * 64)
    with pytest.raises(RuntimeError, match='NATIVE_M5_NORMALIZATION_DOMAIN_POLICY'):
        owner.require_native_m5_input_normalization_contract(bad)
    import copy
    bad = copy.deepcopy(fitted)
    i = bad['surfaces']['signal']['field_names'].index('ctx_cont.d1_ema_stack_aligned_v2')
    bad['surfaces']['signal']['scale_source'][i] = 'constant_train_unit_scale'
    with pytest.raises(RuntimeError):
        owner.require_native_m5_input_normalization_contract(bad)


@pytest.mark.parametrize('surface,field', [
    ('signal', 'smc_bos_up'), ('ctx_cont', 'swing_impulse_present'),
    ('mtf_m5', 'mtf_smc_bos_up'), ('mtf_d1', 'mtf_smc_bos_up'),
])
@pytest.mark.parametrize('constant', [0., 1.])
def test_native_source_binary_flags_keep_opposite_future_state(surface, field, constant):
    owner = normalization_contract
    fitted = owner.fit_native_m5_surface_normalization(
        np.full((8, 1), constant, np.float32), surface=surface, field_names=[field])
    assert fitted['binary_mask'] == [1] and fitted['categorical_mask'] == [0]
    assert fitted['center'] == [0.] and fitted['scale'] == [1.]
    owner.require_surface_normalization(fitted, surface=surface, field_names=[field])
    served = np.array([[0.], [1.]], np.float32)
    np.testing.assert_array_equal(owner.apply_surface_normalization(served, fitted), served)
    with pytest.raises(RuntimeError, match='BINARY_VALUE_INVALID'):
        owner.apply_surface_normalization(np.array([[-1.]], np.float32), fitted)
    forged = dict(fitted, native_domain_contract_sha256='0'*64)
    with pytest.raises(RuntimeError, match='SURFACE_DOMAIN_POLICY'):
        owner.require_surface_normalization(forged, surface=surface, field_names=[field])


def test_native_m5_single_apex_uses_named_continuous_unit_without_legacy_metadata():
    from types import SimpleNamespace
    from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import EntryV10CtxHybridTransformer
    owner=normalization_contract;field='geomchan_apex_proximity';surface='mtf_m5'
    train=np.zeros((29978,1),np.float32);train[123,0]=np.float32(.5902255773544312)
    fitted=owner.fit_native_m5_surface_normalization(train,surface=surface,field_names=[field])
    assert fitted['center']==[0.] and fitted['scale']==[1.]
    assert fitted['binary_mask']==fitted['categorical_mask']==[0]
    assert fitted['scale_source']==[owner.NATIVE_M5_BOUNDED_UNIT_SOURCE]
    assert fitted['native_bounded_unit_dispersion_estimates']=={field:{
        'dispersion_estimate':None,'positive_deviations':1,'observed_rows':29978}}
    owner.require_surface_normalization(fitted,surface=surface,field_names=[field])
    later=np.array([[0.],[.2],[.59],[1.]],np.float32)
    result=owner.apply_surface_normalization(later,fitted)
    assert np.all(np.diff(result[:,0])>0.)
    np.testing.assert_allclose(owner.invert_surface_normalization(result,fitted),later,atol=1e-7)
    runtime=SimpleNamespace(**{
        'input_norm_mtf_m5_center':torch.tensor(fitted['center']),
        'input_norm_mtf_m5_scale':torch.tensor(fitted['scale']),
        'input_norm_mtf_m5_binary_mask':torch.tensor(fitted['binary_mask'],dtype=torch.bool),
        'input_norm_mtf_m5_categorical_mask':torch.tensor(fitted['categorical_mask'],dtype=torch.bool),
        '_input_normalization_field_names':{surface:[field]},
        '_input_normalization_contract':{'surfaces':{surface:fitted}},'gc_mtf_history':None})
    raw=torch.tensor(later,requires_grad=True)
    actual=EntryV10CtxHybridTransformer._normalize_input_surface(runtime,raw,surface=surface)
    np.testing.assert_allclose(actual.detach().numpy(),result,atol=1e-7)
    actual.sum().backward();assert torch.all(raw.grad>0.)
    for invalid in (-.01,1.01):
        with pytest.raises(RuntimeError,match='NATIVE_M5_BOUNDED_UNIT_DOMAIN'):
            owner.apply_surface_normalization(np.array([[invalid]],np.float32),fitted)
        with pytest.raises(RuntimeError,match='NATIVE_M5_BOUNDED_UNIT_DOMAIN'):
            EntryV10CtxHybridTransformer._normalize_input_surface(runtime,torch.tensor([[invalid]]),surface=surface)
    for fit,surf,name in ((owner.fit_surface_normalization,surface,field),
        (owner.fit_native_m5_surface_normalization,surface,'ordinary_unmasked'),
        (owner.fit_native_m5_surface_normalization,'mtf_m15',field)):
        with pytest.raises(RuntimeError,match='UNSCALEABLE'):
            fit(train,surface=surf,field_names=[name])
    bad=copy.deepcopy(fitted);bad['native_bounded_unit_dispersion_estimates'][field]['positive_deviations']=2
    with pytest.raises(RuntimeError,match='NATIVE_M5_BOUNDED_UNIT_CONTRACT'):
        owner.require_surface_normalization(bad,surface=surface,field_names=[field])
    bad=copy.deepcopy(fitted);bad.pop('native_bounded_unit_dispersion_estimates')
    with pytest.raises(RuntimeError,match='NATIVE_M5_BOUNDED_UNIT_PROOF'):
        owner.require_surface_normalization(bad,surface=surface,field_names=[field])


def test_native_gc_validation_catalog_work_is_bounded_and_guards_revalidate(monkeypatch):
    from gx1.features.gc_native_m5_features_v1 import native_m5_field_catalog
    owner=normalization_contract
    fields=[field for field in native_m5_field_catalog()['fields']
        if field['timeframe']=='D1' and not field['binary_value'] and not field['structural_mask_value']
        and field['transform']is None and field['availability_field']==field['name']+'_observed']
    assert len(fields)>48
    cases=[]
    for unknown_count in (1,48):
        selected=fields[:unknown_count]+[fields[48]]
        names=[name for field in selected for name in (field['name'],field['availability_field'])]
        values=np.zeros((8,len(names)),np.float32)
        values[:,-2:]=[3.,1.];values[0,-2]=2.
        fitted=owner.fit_native_m5_gc_surface_normalization(values,surface='gc_mtf_d1',
            field_names=names,semantic_categorical_domains={})
        assert len(fitted['native_gc_unfitted_estimates'])==unknown_count
        assert fitted['scale_source'][-2]==owner.NATIVE_GC_RARE_UNIT_SOURCE
        cases.append((fitted,names))
    original=owner._native_gc_specs;calls=[];changed_unit=[False]
    def counted_specs():
        calls.append(1);specs=original()
        if changed_unit[0]:
            specs=copy.deepcopy(specs);specs[fields[0]['name']]['unit_scale']=2.
        return specs
    monkeypatch.setattr(owner,'_native_gc_specs',counted_specs)
    work=[]
    for fitted,names in cases:
        before=copy.deepcopy(fitted);calls.clear()
        assert owner.require_surface_normalization(fitted,surface='gc_mtf_d1',field_names=names)==before
        assert fitted==before
        work.append(len(calls))
    # Validation work must not grow with the number of unavailable fields.
    assert work[0]==work[1] and 0<work[1]<=4
    fitted,names=cases[-1]
    bad=copy.deepcopy(fitted);bad['scale'][0]=2.
    with pytest.raises(RuntimeError,match='NATIVE_GC_DECLARED_UNIT_CONTRACT'):
        owner.require_surface_normalization(bad,surface='gc_mtf_d1',field_names=names)
    bad=copy.deepcopy(fitted);bad['observed_fit_counts'][0]=1
    with pytest.raises(RuntimeError,match='NATIVE_GC_UNFITTED_ESTIMATES'):
        owner.require_surface_normalization(bad,surface='gc_mtf_d1',field_names=names)
    # A later invocation still reads and validates the current declared units.
    changed_unit[0]=True
    with pytest.raises(RuntimeError,match='NATIVE_GC_DECLARED_UNIT_CONTRACT'):
        owner.require_surface_normalization(fitted,surface='gc_mtf_d1',field_names=names)
    changed_unit[0]=False
    owner.require_surface_normalization(fitted,surface='gc_mtf_d1',field_names=names)
