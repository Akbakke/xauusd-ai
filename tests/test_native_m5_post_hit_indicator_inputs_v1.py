"""In-memory closed-bar snapshots. No archives, targets, checkpoints or runtime calls."""

import json

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_indicator_inputs_v1 as inp
from gx1.contracts import market_state_native_m5_feature_inputs_v1 as native


@pytest.fixture
def sample():
    # Three M5 issues around a simultaneous five-clock close at timestamp zero.
    p = native.NativeM5FeatureProvider.__new__(native.NativeM5FeatureProvider)
    p.profile = native.owners.compile_technical_only_entry_execution_profile()
    f = p.profile["physical_field_names"]
    n = native.MODEL_NATIVE_SEQ_LEN + 2
    p.source_row = np.arange(n, dtype=np.int64)
    p.retained_source_rows = p.source_row
    p.issue_ns = (p.source_row - n + 2) * native.BAR_NS
    p.bar_start_ns = p.issue_ns - native.BAR_NS
    p.input_ready = np.ones(n, dtype=bool)
    p.tf_times, p.tf_tails, p.tf_values, p.tf_source_rows = {}, {}, {}, {}
    for tf in native.TIMEFRAMES:
        step = int(native.htf.MULTI_TF_SHIFT[tf].value)
        count = native.WINDOWS[tf] + 4
        idx = np.arange(count, dtype=np.int64)
        p.tf_source_rows[tf] = idx
        p.tf_times[tf] = (idx - count + 3) * step
        p.tf_tails[tf] = np.searchsorted(p.tf_times[tf] + step, p.issue_ns, side="right") - 1
        p.tf_values[tf] = np.zeros((count, len(f["mtf"])), dtype=np.float32)
    swing = f["mtf"].index("mtf_smc_swing_state")
    h1 = p.tf_tails["H1"][-1]
    p.tf_values["H1"][h1 - 1:h1 + 2, swing] = (1, 4, 2)
    signal = np.zeros((n, len(f["signal"])), dtype=np.float32)
    signal[-2:, f["signal"].index("ctx_cont.XAU_USD_logret_1D")] = 0.25
    p.surfaces = dict(
        signal=signal, ctx_cont=signal[:, [f["signal"].index("ctx_cont." + k) for k in f["ctx_cont"]]],
        ctx_cat=np.zeros((n, 1), dtype=np.int64), parameter_available_ns=int(p.issue_ns[0]),
        d1_technical_binding=dict(external_macro_sources_read=False, binding_sha256="0" * 64),
    )
    return p, p.source_row[-3:], p.issue_ns[-3:]


def test_real_gather_closed_at_issue_and_fixed_categories(sample):
    x, proof = inp.indicator_matrix(*sample)
    assert x.shape == (3, 1350) and x.dtype == np.float32
    names = inp.column_names()
    np.testing.assert_array_equal(x[:, names.index("H1:mtf_smc_swing_state=4")], [0, 1, 1])
    np.testing.assert_array_equal(x[:, proof["d1"]["columns"]["XAU_USD_logret_1D"]], [0, 0.25, 0.25])
    assert "M5:mtf_smc_swing_state=4" not in names and "H1:atr_bps_14" not in names
    assert sum(proof["verified_aliases"].values()) == 290
    assert sum(sum(counts.values()) for counts in proof["families"].values()) == inp.WIDTH
    assert proof["clocks"]["D1"]["distinct"] == 2 and proof["clocks"]["M5"]["same_close"] == 3
    assert len(inp.range_pairs()) == 5 and not any(proof["range_observed"].values())
    assert json.loads(json.dumps(proof, allow_nan=False)) == proof


@pytest.mark.parametrize("shift", [-1, 1])
def test_reject_stale_or_future_bar(sample, shift):
    sample[0].tf_tails["H1"][-2] += shift
    with pytest.raises(ValueError, match="ASOF_H1"):
        inp.indicator_matrix(*sample)


@pytest.mark.parametrize("field,value,reason", [
    ("atr_bps_14", 1, "ALIAS_H1"),
    ("mtf_smc_swing_state", 5, "CATEGORY"),
    ("close_distance_below_high_range_fraction", 1, "RANGE"),
    ("session_change_flag", np.nan, "NONFINITE"),
])
def test_reject_invalid_snapshots(sample, field, value, reason):
    p, *_ = sample
    idx = p.profile["physical_field_names"]["mtf"].index(field)
    p.tf_values["H1"][p.tf_tails["H1"][-1], idx] = value
    with pytest.raises(ValueError, match=reason):
        inp.indicator_matrix(*sample)


def test_reject_daily_change_within_same_asof(sample):
    p, *_ = sample
    f = p.profile["physical_field_names"]
    name = "XAU_USD_rv_20D"
    p.surfaces["signal"][-1, f["signal"].index("ctx_cont." + name)] = 1
    p.surfaces["ctx_cont"][-1, f["ctx_cont"].index(name)] = 1
    with pytest.raises(ValueError, match="DAILY_CONTEXT"):
        inp.indicator_matrix(*sample)
