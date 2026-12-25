"""Small synthetic price banks. No stored market windows or target arrays."""

import json
import time
from io import BytesIO
from resource import RUSAGE_SELF, getrusage

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from gx1.audit import native_m5_hybrid_compression_v1 as pca
from gx1.audit import native_m5_hybrid_encoders_v1 as enc


@pytest.fixture(scope="module", params=("MultiRocket", "HYDRA"))
def bank(request):
    with threadpool_limits(1):
        rng = np.random.default_rng(827)
        ns = np.arange(330, dtype=np.int64) * enc.M5_NS
        ns[242:] += 576 * enc.M5_NS
        c = 2000. + rng.normal(size=len(ns)).cumsum()
        o = c + rng.normal(size=len(ns))
        prices = np.column_stack((o, np.maximum(o, c) + .3, np.minimum(o, c) - .6, c))
        prices[158] = c[158]
        x = enc.channels(ns, prices)
        fit = np.arange(100, 237, dtype=np.int64)
        later = np.arange(248, 315, dtype=np.int64)
        prefix = enc.Prefix(x, ns, fit, int(ns[242]))
        state = enc.fit(prefix, request.param)
        yield (state, prefix, x, later, enc.encode(state, x, fit),
               enc.encode(state, x, later)), ns, prices


def test_dense_svd_reference_and_frozen_reload(bank, monkeypatch):
    args, _, _ = bank
    state, prefix, x, later, a, b = args
    before = enc.digest(state)
    # Force both a whole and partial Gram block, plus partial raw batches.
    monkeypatch.setattr(pca, "GRAM_BATCH", 2 * enc.BATCH)
    start = time.perf_counter()
    train, score, ck, proof = pca.fit_project(*args)
    elapsed = time.perf_counter() - start
    print(str(state["kind"]), "137+67 windows", round(elapsed, 3), "s",
          getrusage(RUSAGE_SELF).ru_maxrss, "peak KiB")
    json.dumps([proof, pca.recipe()], allow_nan=False)
    assert enc.digest(state) == before == proof["state_sha"]
    assert proof["train_max_abs"] == proof["score_max_abs"] == 0
    assert train.shape == a.shape and score.shape == b.shape
    assert train.dtype == score.dtype == np.float32
    # Independent small dense SVD and variances, never used by the production fit.
    # Match the original 64-window BLAS geometry before the dense decomposition.
    raw = np.vstack([enc._raw(state, enc._batch(prefix.x, idx))
                     for idx in enc._chunks(prefix.idx)])
    active = state["scale"] > 0
    if str(state["kind"]) == "HYDRA":
        assert np.any(raw == 0)
        active = active & (raw != 0)
    z = np.divide(raw - state["mean"], state["scale"], where=active,
                  out=np.zeros_like(raw)).astype(np.float64)
    centered = z - z.mean(0)
    singular = np.linalg.svd(centered, compute_uv=False)
    expected = singular[:64] ** 2 / len(z)
    np.testing.assert_allclose(ck["center"], z.mean(0), atol=1e-12)
    np.testing.assert_allclose(ck["eigenvalues"], expected, rtol=1e-8)
    q = ck["projection"].astype(np.float64)
    np.testing.assert_allclose(q.T @ q, np.eye(64), atol=1e-6)
    assert np.all(q[np.abs(q).argmax(axis=0), np.arange(64)] > 0)
    np.testing.assert_allclose(z @ q, train, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(centered.T @ (centered @ q) / len(z), q * expected,
                               atol=1e-5, rtol=1e-5)
    variance = z.var(0).sum()
    assert proof["pca_variance_fraction"] == pytest.approx(expected.sum() / variance)
    assert proof["v1_variance_fraction"] == pytest.approx(a.astype(float).var(0).sum()/variance)
    assert proof["pca_variance_fraction"] > proof["v1_variance_fraction"]
    assert not np.array_equal(a, train) and not np.array_equal(b, score)
    buf = BytesIO()
    np.savez(buf, **ck)
    buf.seek(0)
    with np.load(buf, allow_pickle=False) as saved:
        restored = dict(saved.items())
    assert enc.digest(restored) == proof["checkpoint_sha"]
    np.testing.assert_array_equal(score, pca.project(state, restored, x, later))
    np.testing.assert_array_equal(train, pca.project(state, restored, x, prefix.idx))
    np.testing.assert_allclose(score[7:8], pca.project(state, restored, x, later[7:8]),
                               atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError, match="BINDING"):
        pca.project(dict(state, mean=state["mean"] + .01), restored, x, later)


def test_future_prices_do_not_reach_fit_or_earlier_coordinates(bank):
    args, ns, prices = bank
    state, prefix, _, later, old, _ = args
    train, score, ck, _ = pca.fit_project(*args)
    changed = prices.copy()
    cut = int(later[12]) + 1
    changed[cut:] *= np.linspace(1.1, 1.4, len(ns) - cut)[:, None]
    x = enc.channels(ns, changed)
    tr, sc, other, _ = pca.fit_project(state, prefix, x, later, old,
                                       enc.encode(state, x, later))
    assert enc.digest(other) == enc.digest(ck)
    np.testing.assert_array_equal(tr, train)
    np.testing.assert_array_equal(sc[:13], score[:13])
    assert not np.array_equal(sc[13:], score[13:])


def test_admission_and_full_row_reconstruction_traps(bank):
    args, _, _ = bank
    state, prefix, x, later, a, b = args
    with pytest.raises(ValueError, match="PREFIX"):
        pca.fit_project(*args[:3], later - 20, a, b)
    with pytest.raises(ValueError, match="PREFIX"):
        pca.fit_project(dict(state, input_sha=np.array("another_prefix")), *args[1:])
    with pytest.raises(ValueError, match="STATE"):
        pca.fit_project(dict(state, label=np.array(0)), *args[1:])
    if str(state["kind"]) == "MultiRocket":
        future = state["source_0_1"].copy()
        future[-1] = later[0]
        with pytest.raises(ValueError, match="THRESHOLD_SOURCE"):
            pca.fit_project(dict(state, source_0_1=future), *args[1:])
    changed = x.copy()
    changed[prefix.idx[-1], 2] += 1
    with pytest.raises(ValueError, match="PREFIX"):
        pca.fit_project(state, prefix, changed, later, a, b)
    for i in [4, 5]:
        corrupt = list(args)
        corrupt[i] = args[i].copy()
        corrupt[i][-1, -1] += .01
        with pytest.raises(ValueError, match="REPLAY"):
            pca.fit_project(*corrupt)
