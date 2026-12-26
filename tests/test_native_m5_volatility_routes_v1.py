"""Synthetic clocks and array identities only. No model or market data."""

import json
import numpy as np
import pytest

from gx1.audit import native_m5_passage_donors_v1 as donors
from gx1.audit import native_m5_volatility_routes_v1 as vol


TF_INDICES = {
    "atr": [0, 193],
    "compression": [20, 27, 28, 29, 198, 203],
    "range": [196, 197, 200, 201, 237],
}
LOCAL = {
    "atr": [0, 190, 210, 214, 218],
    "compression": [10, 11, 187, 188, 189],
    "range": [3, 5, 7, 12, 220, 224],
}
CTX = {"atr": [0, 21, 26, 30], "compression": [], "range": [33, 37]}


def test_locked_fields_partition_and_json():
    result = vol.protocol()
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["cells_per_row"] == dict(whole=8370, atr=1537, compression=3629, range=3204)
    assert list(map(len, result["exact_signal_mtf_pairs"].values())) == [11, 1, 1, 1, 2]
    assert len(result["other_family_overlap_columns"]) == 7
    assert not any(result["other_family_overlap_columns"].values())
    assert "XAU_USD_rv_20D" in result["retained"]["xau_daily"]
    for name in TF_INDICES:
        route = result["groups"][name]
        assert route["seq_x"]["indices"] == route["snap_x"]["indices"] == LOCAL[name]
        assert route["ctx_cont"]["indices"] == CTX[name]
        assert not route["ctx_cat"]["indices"]
        for tf in donors.native.TIMEFRAMES:
            assert route["seq_" + tf.lower()]["indices"] == TF_INDICES[name]
    result["groups"]["atr"]["seq_x"]["indices"].clear()
    assert vol.protocol()["groups"]["atr"]["seq_x"]["indices"] == LOCAL["atr"]


def batch(offset):
    p, specs, exact = donors._layout()
    f = p["physical_field_names"]
    route = specs[vol.FAMILY]
    local = np.zeros((2, 96, len(f["signal"])), np.float32)
    local[..., route["seq_x"]] = np.arange(96)[None, :, None] + offset
    out = {"seq_x": local, "ctx_cat": np.full((2, 1), int(offset > 0), np.int64)}
    for j, tf in enumerate(donors.native.TIMEFRAMES):
        k = "seq_" + tf.lower()
        n = donors.native.WINDOWS[tf]
        z = np.zeros((2, n, len(f["mtf"])), np.float32)
        z[..., route[k]] = np.arange(n)[None, :, None] + j + offset
        z[1, :, route[k]] += 10000
        out[k] = z
        for i, c in exact[tf]:
            window = n if tf == "M5" else 1
            local[:, -window:, i] = z[:, -window:, c]
    out["snap_x"] = local[:, -1].copy()
    out["ctx_cont"] = out["snap_x"][:, [f["signal"].index("ctx_cont." + v)
                                       for v in f["ctx_cont"]]].copy()
    donors._check(out, p, exact)
    return out


def test_every_timestep_only_selected_and_original_whole_reproduced():
    a, b = batch(0), batch(400)
    p, specs, aliases = donors._layout()
    for x in (*a.values(), *b.values()):
        x.flags.writeable = False
    reference = donors.replace(a, b, specs[vol.FAMILY])
    groups = vol.protocol()["groups"]
    combined = a
    for name, route in groups.items():
        out = vol.replace(a, b, name)
        donors._check(out, p, aliases)
        for k, new in out.items():
            mask = np.isin(np.arange(new.shape[-1]), route[k]["indices"])
            np.testing.assert_array_equal(new, np.where(mask, b[k], a[k]))
            assert not np.shares_memory(new, a[k]) and not np.shares_memory(new, b[k])
            if name == "whole":
                np.testing.assert_array_equal(new, reference[k])
        if name != "whole":
            combined = vol.replace(combined, b, name)
    for k, z in reference.items():
        np.testing.assert_array_equal(combined[k], z)


def test_reject_changed_alias_mask_shape_group_and_nonfinite():
    a, b = batch(0), batch(400)
    with pytest.raises(ValueError, match="GROUP"):
        vol.replace(a, b, "other")
    with pytest.raises(ValueError, match="BATCH"):
        vol.replace(a, dict(b, seq_m5=b["seq_m5"][:1]), "atr")
    with pytest.raises(ValueError, match="KEYS"):
        vol.replace(a, dict(b, mask=np.array([1])), "compression")
    b["seq_d1"][0, -1, 0] += 1
    with pytest.raises(ValueError, match="ALIAS_D1"):
        vol.replace(a, b, "atr")
    b = batch(400)
    a["seq_d1"][0, 0, 225] = .5
    with pytest.raises(ValueError, match="RANGE"):
        vol.replace(a, b, "compression")
    a = batch(0)
    a["seq_x"][0, 0, 3] = np.nan
    with pytest.raises(ValueError, match="NONFINITE"):
        vol.replace(a, b, "atr")


class Provider:
    def __init__(self):
        self.issue_ns = np.array([0, 1, 2, 8, 13, 15, 16, 167, 168, 169, 171, 172, 336,
                                  337, 340, 350], np.int64) * vol.HOUR
        self.input_ready = np.ones(len(self.issue_ns), bool)
        self.input_ready[2] = False
        self.calls = []

    def gather(self, rows, max_rows):
        assert max_rows == 256 and len(rows) == len(np.unique(rows))
        self.calls.append(rows.copy())
        return dict(x=rows[:, None], y=self.issue_ns[rows])


def test_ready_at_or_before_lag_and_multiplicity_after_gap():
    p = Provider()
    rows = np.arange(12, 16, dtype=np.int64)
    for lag, expected in [(1, [11, 12, 13, 14]), (168, [8, 9, 11, 11]), (336, [0, 1, 1, 4])]:
        earlier = vol.donor_rows(p, rows, lag)
        np.testing.assert_array_equal(earlier, expected)
        assert (p.issue_ns[earlier] <= p.issue_ns[rows] - lag * vol.HOUR).all()
        batch = vol.gather(p, earlier)
        np.testing.assert_array_equal(batch["x"][:, 0], earlier)
        np.testing.assert_array_equal(p.calls[-1], np.unique(earlier))
    assert len(p.calls) == 3


def test_invalid_lag_unavailable_or_bad_rows_and_duplicates_on_clock():
    p = Provider()
    for lag in (0, 2, 24, True, 168.0, -168):
        with pytest.raises(ValueError, match="LAG"):
            vol.donor_rows(p, np.array([14]), lag)
    for rows in (np.array([-1]), np.array([0.]), np.array([2]), np.array([16]), np.array([])):
        with pytest.raises(ValueError, match="ROWS|CLOCK"):
            vol.donor_rows(p, rows, 1)
    with pytest.raises(ValueError, match="HISTORY"):
        vol.donor_rows(p, np.array([1]), 168)
    with pytest.raises(ValueError, match="BATCH"):
        vol.gather(p, np.zeros(257, np.int64))
    p.issue_ns[7] = p.issue_ns[6]
    with pytest.raises(ValueError, match="CLOCK"):
        vol.donor_rows(p, np.array([15]), 1)
