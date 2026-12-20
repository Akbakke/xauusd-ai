"""Synthetic paired-denominator tests. No optimizer state or market data."""

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_pair_scale_v1 as job


@pytest.mark.parametrize("amplitude", [1e-8, 0.01, 3.0])
def test_only_side_denominators_and_direct_formula(amplitude):
    g = torch.tensor([1, 3, 1, -2, 1, -2, 1, 0], dtype=torch.float32) * amplitude
    w = g[:, None].expand(8, 128).clone()
    w[:, 0] = 0
    original = w.clone()
    moves, norm, clip = job.compare(w, g)
    assert norm > 0 and 0 < clip <= 1.0 and torch.equal(w, original)
    assert moves["diagnostic"]["same_unequal"] == 128
    for i, v in enumerate((w, g)):
        old, new = moves["original"][i], moves["paired"][i]
        assert torch.equal(old[::4], new[::4]) and torch.equal(old[3::4], new[3::4])
        for start in (1, 5):
            sg = v[start : start + 2].double() * clip
            rms = (sg.square().sum(0) / 2).sqrt()
            expected = -job.w.OPT["lr"] * sg / (rms + job.w.OPT["eps"])
            torch.testing.assert_close(
                new[start : start + 2], expected, rtol=0, atol=1e-10
            )
    assert not moves["paired"][0][:, 0].count_nonzero()
    with pytest.raises(ValueError, match="PAIR_NUMERATOR"):
        job.pair(g * clip, moves["original"][1] + 1e-6)


def test_source_boundaries_tails_and_missing_month():
    times = np.concatenate(
        [
            np.datetime64(f"2023-{m:02d}-01", "ns")
            + np.arange(512) * np.timedelta64(5, "m")
            for m in range(1, 13)
        ]
    ).astype(np.int64)
    assert job.indices(times) == list(range(1, 24, 2))
    assert job.indices(times[:-1])[-1] == 22
    with pytest.raises(ValueError, match="PAIR_MONTHS"):
        job.indices(times[512:])
    with pytest.raises(ValueError, match="PAIR_CLOCK"):
        job.indices(times[::-1])


def test_delete_one_is_on_matched_metrics_not_ensemble():
    def row(month, mode):
        x = dict.fromkeys(job.FIELDS, 0.0)
        x["matched_auc"] = 0.5
        if mode == "paired":
            x.update(
                separation=1.0 if month == "12" else 0.0,
                matched_auc=0.51,
                brier=-1.0,
                side_nll=-2.0,
            )
        return x

    data = {
        month: {
            mode: {
                arm: {key: row(month, mode) for key in job.PRIMARY}
                for arm in job.w.ARMS
            }
            for mode in job.MODES
        }
        for month in job.MONTHS
    }
    res = job.screens(data)["sequence"]["Q4"]
    assert res["all"]["passed"] and not res["12"]["passed"] and res["01"]["passed"]
    assert res["all"]["paired"]["separation"] == 1 / 12
