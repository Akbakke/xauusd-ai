"""Raw synthetic features only. No payloads, model, labels or optimizer."""

import numpy as np
import pytest

from gx1.audit import native_m5_passage_donors_v1 as donors
from gx1.contracts import market_state_native_m5_feature_inputs_v1 as native
from gx1.features import htf_features as htf


@pytest.fixture(scope="module")
def profile():
    return native.owners.compile_technical_only_entry_execution_profile()


def batch(profile, bit):
    fields = profile["physical_field_names"]
    signal, mtf = fields["signal"], fields["mtf"]
    out = {
        "seq_x": np.full(
            (2, native.MODEL_NATIVE_SEQ_LEN, len(signal)), bit, np.float32
        ),
        "ctx_cat": np.full((2, len(fields["ctx_cat"])), bit, np.int64),
    }
    local = out["seq_x"]
    for tf in native.TIMEFRAMES:
        seq = np.full((2, native.WINDOWS[tf], len(mtf)), bit, np.float32)
        seq[..., mtf.index("mtf_smc_choch_down")] = 0
        for wick in ("upper_wick_share", "lower_wick_share"):
            seq[..., mtf.index("mtf_candle_raw_" + wick)] = 0
        seq[..., mtf.index("close_distance_below_high_range_fraction")] = 0
        seq[1, :, mtf.index("mtf_smc_swing_state")] = bit + 2
        out["seq_" + tf.lower()] = seq
        local[..., signal.index("ctx_cont." + tf.lower() + "_rsi14_canon_v2")] = (
            50 + 50 * bit
        )
    for name, alias in native.layers.model_native_m5_local_per_bar_exact_aliases():
        if name in signal and alias in mtf:
            local[..., signal.index(name)] = out["seq_m5"][:, -1:, mtf.index(alias)]
    out["snap_x"] = local[:, -1].copy()
    out["ctx_cont"] = out["snap_x"][
        :, [signal.index("ctx_cont." + f) for f in fields["ctx_cont"]]
    ].copy()
    return out


def test_coverage_and_clocks(profile):
    specs = donors.routes(profile)
    families = profile["local_specialists"]
    tfs = native.TIMEFRAMES
    assert list(specs) == [
        *("family:" + f for f in families),
        *("tf:" + tf for tf in tfs),
        "native_D1",
    ]
    assert len(specs) == 14
    fields = profile["physical_field_names"]
    for family in families:
        spec = specs["family:" + family]
        assert set(profile["local_signal_indices_by_specialist"][family]) <= set(
            spec["seq_x"]
        )
        assert set(profile["ctx_cont_indices_by_specialist"][family]) <= set(
            spec["ctx_cont"]
        )
        assert spec["ctx_cat"] == ((0,) if family == "session_regime_encoder" else ())
        for tf in tfs:
            assert set(profile["mtf_indices_by_specialist"][family]) <= set(
                spec["seq_" + tf.lower()]
            )
    for lane, values in batch(profile, 0).items():
        assert sorted(i for tf in tfs for i in specs["tf:" + tf][lane]) == list(
            range(values.shape[-1])
        )
    for tf in tfs:
        spec = specs["tf:" + tf]
        assert spec["seq_" + tf.lower()] == tuple(range(len(fields["mtf"])))
        for field in htf.MODEL_NATIVE_MTF_SCALAR_FIELDS_BY_TIMEFRAME_V4[tf]:
            assert fields["ctx_cont"].index(field) in spec["ctx_cont"]
    for lane in ("seq_x", "snap_x", "ctx_cont"):
        assert len(specs["native_D1"][lane]) == 4
        assert set(specs["native_D1"][lane]) <= set(specs["tf:D1"][lane])
        assert set(specs["native_D1"][lane]) <= set(
            specs["family:session_regime_encoder"][lane]
        )
    assert sum(map(len, specs["native_D1"].values())) == 12


def test_all_routes_copy_entire_histories_without_alias_mutation(profile):
    current, donor = batch(profile, 0), batch(profile, 1)
    for item in (current, donor):
        for a in item.values():
            a.flags.writeable = False
    for route in donors.routes(profile).values():
        out = donors.replace(current, donor, route)
        assert route["seq_x"] == route["snap_x"]
        for key, a in out.items():
            assert not np.shares_memory(a, current[key]) and not np.shares_memory(
                a, donor[key]
            )
            selected = np.isin(np.arange(a.shape[-1]), route[key])
            np.testing.assert_array_equal(
                a, np.where(selected, donor[key], current[key])
            )
        for tf in native.TIMEFRAMES:
            fields = profile["physical_field_names"]["mtf"]
            ids = [
                fields.index(n)
                for n in ("smc_choch", "mtf_smc_choch_up", "mtf_smc_choch_down")
            ]
            assert len(set(ids).intersection(route["seq_" + tf.lower()])) in (0, 3)


def test_reject_invalid_profile_partial_route_shape_category_and_alias(profile):
    current, donor = batch(profile, 0), batch(profile, 1)
    route = donors.routes(profile)["tf:D1"]
    with pytest.raises(ValueError, match="PROFILE"):
        donors.routes(dict(profile, contract_sha256="other"))
    with pytest.raises(ValueError, match="ROUTE"):
        donors.replace(current, donor, dict(route, ctx_cont=()))
    with pytest.raises(ValueError, match="BATCH"):
        donors.replace(current, dict(donor, seq_d1=donor["seq_d1"][:1]), route)
    with pytest.raises(ValueError, match="CATEGORY"):
        donors.replace(
            dict(current, ctx_cat=np.full((2, 1), 4, np.int64)), donor, route
        )
    fields = profile["physical_field_names"]["mtf"]
    for field, value, reason in (
        ("mtf_smc_swing_state", 0.5, "CATEGORY"),
        ("close_range_observed", 0.5, "RANGE"),
        ("atr_bps_14", 0.25, "ALIAS_D1"),
    ):
        altered = donor["seq_d1"].copy()
        altered[:, -1, fields.index(field)] = value
        with pytest.raises(ValueError, match=reason):
            donors.replace(current, dict(donor, seq_d1=altered), route)
