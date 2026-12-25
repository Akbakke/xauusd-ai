"""Matched IREAD recheck control. Synthetic exercise of both scoring paths."""
import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_recheck_fit_v1 as j


def test_only_likelihood_rows_change():
    rng = np.random.default_rng(33)
    x = rng.normal(size=(900, 128)).astype(np.float32)
    y = rng.choice([-1, 0, 1], len(x))
    hit = np.where(x[:, 0] > -.25, np.sign(x[:, 1]), 0)
    ctrl, info = j.ir.fit(x, y)
    same, t = j.fit(x, y, np.ones_like(hit), ctrl, info)
    assert j.w.digest(same) == j.w.digest(ctrl)
    ck, trace = j.fit(x, y, hit, ctrl, info)
    assert info["ridge"] == t["ridge"] == trace["ridge"]
    assert trace["rows"] == ((hit != 0) & (y >= 0)).sum()
    assert all(np.array_equal(ck[k], ctrl[k]) for k in ("mu", "sd", "prior"))
    assert not np.array_equal(ck["beta"], ctrl["beta"])
    use = (hit != 0) & (y >= 0)
    z = (x[use] - ctrl["mu"]) / ctrl["sd"]
    pred = j.ir.predict(x[use], ck)
    g = z.T @ (1 / (1 + np.exp(-pred)) - y[use]) / len(z)
    assert abs(g + info["ridge"] * ck["beta"]).max() < 1e-9
    with pytest.raises(ValueError, match="RFIT_REFERENCE"):
        j.fit(x, y, hit, ctrl, dict(info, ridge=1.1 * info["ridge"]))
    with pytest.raises(ValueError, match="RFIT_SAME_START"):
        j.fit(x, y, hit, dict(ctrl, mu=ck["mu"]+.01), info)


def test_scopes_are_distinct_and_errors_paired():
    n = 26 * 80
    rng = np.random.default_rng(44)
    first = rng.choice([-1, 1], n)
    weeks = np.arange(n) // 80
    ok = np.ones(n, bool)
    d = dict(first=first, net=rng.choice([-1, 1], n), shared=rng.normal(size=n),
             trial=first * .4, known=ok, valid=np.arange(n)%3 != 1, prior=np.full(n, .5),
             weeks=weeks, slots=weeks, hour=np.full(n, np.nan), issue=weeks)
    v = j.vector_losses(d)
    assert v["all_brier"][0].all() and v["recheck_error"][0].sum() == d["valid"].sum()
    for weights in (None, np.ones((25, 26))):
        out = j.report(d, ok, weights)
        assert out["all"]["trial"]["correct"] == n
        assert out["trial"]["correct"] == d["valid"].sum()
        assert out["trial"]["change_hits"] + out["trial"]["continuation_hits"] == d["valid"].sum()


def test_exact_irecheck_inference_is_independent_of_outer_blas_width():
    g = np.random.default_rng(116)
    x = g.normal(size=(3021, 128))
    ctrl = dict(mu=np.zeros(128), sd=np.ones(128), beta=g.normal(size=128), prior=np.array([.1]))
    with j.threadpool_limits(limits=1, user_api="blas"):
        expected = j.ir.predict(x, ctrl)
    with j.threadpool_limits(limits=2, user_api="blas"):
        assert np.array_equal(j.predict(x, ctrl), expected)


def test_three_year_checkpoint_through_real_archive_owner(tmp_path):
    study = j.ir.a.base.data.study
    with pytest.raises(ValueError, match="DIRECTION_PATH_NPZ_ARRAY_NAME"):
        study._direction_path_npz_array_headers({"2022_beta": np.zeros(128)})
    with pytest.raises(ValueError, match="RFIT_YEAR"):
        j.checkpoint_tag("2025")
    checkpoints = {
        y: dict(mu=np.zeros(128), sd=np.ones(128), prior=np.array([float(i)]), beta=np.full(128, i / 128.))
        for i, y in enumerate(j.ir.YEARS)
    }
    values = {j.checkpoint_tag(y) + k: v for y, ck in checkpoints.items() for k, v in ck.items()}
    headers = study._direction_path_npz_array_headers(values)
    assert len(headers) == 12
    result = j.ir.a.save(dict(output_root=str(tmp_path), output_names=[j.CK]), j.CK, values)
    assert result["array_headers"] == headers
    saved = j.ir.a.load_named(result["arrays"], {}, tuple(values))
    assert j.w.digest(saved) == j.w.digest(values)
    for y, ck in checkpoints.items():
        tag = j.checkpoint_tag(y)
        restored = {k.removeprefix(tag): v for k, v in saved.items() if k.startswith(tag)}
        assert j.w.digest(restored) == j.w.digest(ck)
