"""Small deterministic controls only, no archive or trained weights."""

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_historical_path_decomposition_v1 as audit


def test_signed_sides_and_cross():
    u = np.array([[-2.0, 7.0], [5.0, 6.0]])
    d = np.array([[4.0, -3.0], [0.0, 6.0]])
    rms = np.ones((2, 7))
    rms[:, 1] = 2.0
    got = audit.parts(u, d, rms)
    np.testing.assert_allclose(got[..., 2] + got[..., 3], 2 * (u * u + d * d))
    np.testing.assert_allclose(got[..., 7], (u * u / 4 + d * d) / 2)
    np.testing.assert_allclose(got[..., 4:7].sum(2), got[..., 7])
    assert got[0, 0, 6] > 0 and got[0, 1, 6] < 0
    with pytest.raises(ValueError, match="IDENTITY"):
        audit.parts(u * np.nan, d, rms)


def test_proofs_unknown_and_wrong_order():
    y = np.array([[[1, 3, 0, 1, 2, 1, 3], [1, 3, 0, 2, 2, 1, 1], [1, 3, 0, 2, 2, 1, 3]]], float)
    times = np.array([[[1, 2], [2, 1], [1, 1]]])
    known = np.ones((1, 3), bool)
    proof = audit.ordering(y, known, times)
    assert [int(proof[k].sum()) for k in ("up_proven", "down_proven", "unknown_order", "same_bar")] == [1] * 4
    with pytest.raises(ValueError, match="FALSE_PROOF"):
        audit.ordering(y, known, times[..., ::-1])


def test_week_group_weighting_and_empty():
    n = np.array([[1, 2], [2, 1], [2, 3]])
    report = audit.weeks_summary(n[..., None] * 4, n)
    assert report["aggregate"]["min"] == [4.0]
    assert report["aggregate"]["jackknife_se"] == [0.0]
    with pytest.raises(ValueError, match="DELETE_WEEK_SUPPORT"):
        audit.weeks_summary(n[:1, ..., None], n[:1])


def test_complete_frozen_report_and_rejection():
    torch.set_num_threads(1)
    torch.manual_seed(audit.learning.SEED)
    h, w = audit.H, audit.learning.WIDTH
    stats = dict(
        rms=np.ones((h, 7)),
        input_mean=np.zeros(w),
        input_scale=np.ones(w),
        conditional=np.zeros((4, h, 7)),
        persistence=np.full((4, h, 3), 1 / 3),
    )
    initial = audit.learning.PathModel(stats)
    net = audit.learning.PathModel(stats)
    torch.nn.init.normal_(net.head.weight, 0.0, 0.001)
    n = 64
    x = np.zeros((n, w), np.float32)
    x[:, 0] = 1
    x[:, 2] = np.arange(n)
    x[:, 4] = 1
    x[0, 4] = 0
    y = np.ones((n, h, 7), np.float32)
    y[1, 0, 1:] = np.nan
    pack = dict(
        issue_ns=np.arange(n) * audit.learning.BAR * 288,
        values=x,
        current_sign=np.zeros(n, np.int8),
        target_bps=y,
    )
    base = audit.learning.score(initial, pack, stats)
    candidate = audit.learning.score(net, pack, stats)
    args = (
        {"range_mask": [4], "tf:M5": [0, 2, 3, 4], "tf:D1": [1]},
        ["snapshot:ctx_cat:session_id=0", "snapshot:signal:atr_z"],
        np.broadcast_to(np.arange(1, h + 1), (n, h)),
        stats,
    )
    with torch.no_grad():
        out = audit.evaluate(pack, net, initial, base, candidate, *args)
        assert out["published_scores_exact"] and out["known"][0] == 63
        assert abs(out["gain"][-1] - (base["MFE_MSE"] - candidate["MFE_MSE"])) < 1e-6
        assert out["probe"]["per_column_rms_bp_norm_changed_rows"][2][2] == n - 1
        assert out["probe"]["per_column_rms_bp_norm_changed_rows"][1][2] == 0
        candidate["normalized_MSE_by_lead"][0][0] += 1
        with pytest.raises(ValueError, match="ALL_PUBLISHED_SCORES"):
            audit.evaluate(pack, net, initial, base, candidate, *args)


def test_supported_zero_and_absence_are_distinct_and_differentiable():
    pairs = np.array([[0, 1]])
    x = np.array([[0.0, 0.0], [0.0, 1.0], [0.25, 0.5], [1.0, 1.0]], np.float32)
    mean, scale, n = audit.learning.range_moments([x], pairs)
    assert n[0] == 3 and mean[0] == 0.5 and scale[0] == pytest.approx(np.std([0, 0.5, 1.0]))
    tensor = torch.tensor(x, requires_grad=True)
    z = audit.learning.normalize_compact(
        tensor, torch.tensor([0.5, 0.0]), torch.tensor([0.25, 1.0]), torch.from_numpy(pairs)
    )
    assert z[:, 0].tolist() == [0.0, -2.0, 0.0, 2.0]
    assert torch.equal(z[:, 1], tensor[:, 1])
    z.sum().backward()
    assert tensor.grad[0, 0] == 0 and tensor.grad[1, 0] != 0
    with pytest.raises(ValueError, match="RANGE_STORAGE"):
        audit.learning.range_fit_values(np.array([[0.3, 0.0]], np.float32), pairs)
    with pytest.raises(ValueError, match="RANGE_FIT_SUPPORT"):
        audit.learning.range_moments([x[:1]], pairs)


def test_range_history_uses_only_earlier_observed_values():
    value, support = audit.source_means(
        np.array([0.6, 0.0, 0.0, 1.0, 0.25]), np.array([1, 0, 1, 1, 1]), np.array([3, 4]), 4
    )
    np.testing.assert_allclose(value, [0.3, 0.5])
    np.testing.assert_allclose(support, [2 / 3, 2 / 3])


def test_independent_day_close_inclusive_and_no_future():
    from types import SimpleNamespace

    day = 288 * audit.learning.BAR
    end = (np.arange(25) + 1) * day - 24 * audit.learning.BAR
    close = np.arange(25, dtype=float) + 100
    tape = SimpleNamespace(issue_ns=end, ohlc=np.tile(close[:, None], (1, 4)))
    got = audit.d1_oracle(tape, np.array([end[-1] - audit.learning.BAR, end[-1]]))
    for j, n in enumerate((1, 5, 20)):
        np.testing.assert_allclose(got[:, j], np.log(close[-2:] / close[-2 - n : -n]))
    np.testing.assert_allclose(got[-1, 3], np.std(np.diff(np.log(close[-21:])), ddof=1))
    with pytest.raises(ValueError, match="D1_WARMUP"):
        audit.d1_oracle(tape, end[:2])


def test_model_normalization_identity_rejects_partial_metadata():
    with pytest.raises(ValueError, match="INCOMPLETE_RANGE_IDENTITY"):
        audit.learning.PathModel({"range_pairs": []})


def test_fresh_checkpoint_cannot_cross_the_legacy_input_boundary(tmp_path):
    owner = audit.learning
    h, w = audit.H, owner.WIDTH
    legacy = dict(
        rms=np.ones((h, 7)),
        input_mean=np.zeros(w),
        input_scale=np.ones(w),
        conditional=np.zeros((4, h, 7)),
        persistence=np.full((4, h, 3), 1 / 3),
    )
    bound = dict(
        legacy,
        normalization="observed_close_range_v1",
        range_pairs=np.arange(22).reshape(11, 2),
        range_known=np.ones(11, int),
    )
    net = owner.PathModel(bound)
    x = torch.zeros((3, w))
    x[1:, 1:22:2] = 1.0
    x[2, 0:22:2] = 1.0
    state = torch.zeros(3, dtype=torch.long)
    with torch.no_grad():
        price, logit = net(x, state)
    assert price.shape == (3, h, 7) and logit.shape == (3, h, 3)
    path = tmp_path / "synthetic.npz"
    np.savez(path, **{owner.state_key(k): v.numpy() for k, v in net.state_dict().items()})
    event = {"checkpoint": {"arrays": audit.ref(path)}}
    owner.restore(owner.PathModel(bound), event)
    with pytest.raises(ValueError, match="EXACT_MODEL_NORMALIZATION_VERSION"):
        owner.restore(owner.PathModel(legacy), event)
    with pytest.raises(ValueError, match="CHECKPOINT_RANGE_IDENTITY"):
        owner.restore(owner.PathModel(dict(bound, input_mean=np.ones(w))), event)
