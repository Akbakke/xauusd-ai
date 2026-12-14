"""Omit one block of a frozen native probability readout at its fit mean."""

from types import SimpleNamespace

import numpy as np

from gx1.audit import native_m5_frozen_sequence_readout_v1 as readout


paired = readout.paired
BLOCKS = tuple(paired.model.TIMEFRAMES)
FULL = "full"
VARIANTS = (FULL, *BLOCKS)
WIDTH = readout.WIDTH * len(BLOCKS)
SOURCE = "gx1/audit/native_m5_frozen_sequence_block_effect_v1.py"
SOURCES = tuple(dict.fromkeys((SOURCE, "tests/test_native_m5_frozen_sequence_block_effect_v1.py", *readout.SOURCES)))


def need(ok, detail):
    if not ok:
        raise ValueError("FROZEN_NATIVE_SEQUENCE_BLOCK_EFFECT_" + detail)


def contract():
    return {
        "variants": list(VARIANTS),
        "input_blocks": list(BLOCKS),
        "output_heads": list(BLOCKS),
        "width_per_block": readout.WIDTH,
        "matrix_width": WIDTH,
        "full": "Exact original paired readout correction.",
        "omission": "Set all normalized coordinates of one input block to zero. Keep its fit mean, frozen coefficients, remaining normalized coordinates and all five output heads.",
        "numerics": "Original F32 standardization and F64 prediction, with literal zeroing before multiplication.",
        "scope": "Dependence of the fitted readout on a globally fused native hidden block.",
        "fit_calls": 0,
        "native_forwards": 0,
        "test_data_used": False,
    }


def block_corrections(x, rows, fitted):
    """Score an authenticated flattened representation arm on the exact ordered subset."""
    need(isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[1] == WIDTH
         and x.dtype == np.dtype("<f4") and x.flags.c_contiguous,
         "EXACT_FLAT_C_F32_CACHE_ARM")
    need(isinstance(rows, np.ndarray) and rows.ndim == 1 and rows.dtype == np.int64
         and len(rows) > 0 and 0 <= rows[0] <= rows[-1] < len(x)
         and np.all(rows[1:] > rows[:-1]), "EXACT_CHRONOLOGICAL_ROWS")

    full = paired._correction(x, rows, fitted)
    scaler = SimpleNamespace(
        mean_=np.asarray(fitted["prefix"]["mean"], dtype=np.float64),
        scale_=np.asarray(fitted["prefix"]["scale"], dtype=np.float64),
    )
    coefficients = np.asarray(fitted["coefficients"], dtype=np.float64)
    omitted = {block: np.empty_like(full) for block in BLOCKS}
    for start in range(0, len(rows), paired.feature.MODEL_CHUNK):
        take = slice(start, start + paired.feature.MODEL_CHUNK)
        normalized = paired.feature._standardize(x, rows[take], scaler)
        offset = np.zeros_like(full[take])
        for index, block in enumerate(BLOCKS):
            columns = slice(index * readout.WIDTH, (index + 1) * readout.WIDTH)
            view = normalized[:, columns]
            original = view.copy()
            view.fill(0)
            omitted[block][take] = paired.optimizer.predict_residual(normalized, offset, coefficients)
            view[:] = original
    return {FULL: full, **omitted}
