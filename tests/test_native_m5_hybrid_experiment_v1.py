"""Synthetic end-to-end checks of the hybrid runner. No GX1 source data or policy writes."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

from gx1.audit import native_m5_hybrid_experiment_v1 as run


@pytest.fixture
def plan():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(1, "blas"), TemporaryDirectory() as root:
            yield dict(output_root=root, inputs={}, headers={}, output_names=[])
    finally:
        torch.set_num_threads(before)


def synthetic(n):
    rng = np.random.default_rng(191)
    year = np.repeat(np.arange(2021, 2025), n)
    issue = np.concatenate([np.datetime64(f"{y}-01-04", "ns").astype(np.int64)
                            + np.arange(n) * 24 * run.data.BAR for y in range(2021, 2025)])
    state = np.tile(np.arange(-1, 6, dtype=np.int8), len(year) // 7)
    rng.shuffle(state.reshape(4, n).T, axis=0)
    start = 100 + np.cumsum(rng.normal(0., .1, len(year) + run.enc.LENGTH))
    close = start + rng.normal(0., .08, len(start))
    px = np.column_stack((start, np.maximum(start, close)+.15, np.minimum(start, close)-.1, close))
    return dict(year=year, issue=issue, day_mature_ns=issue+run.model.DAY, state=state,
                rows=np.arange(500, 500+len(year)), regime=rng.normal(size=(len(year), 4)),
                regime_known=np.ones((len(year), 4), bool), ohlc=px[run.enc.LENGTH:],
                pre_ohlc=px[:run.enc.LENGTH], pre_issue=issue[0]-run.data.BAR*np.arange(run.enc.LENGTH, 0, -1))


def save(plan, role, y, arrays):
    """The actual immutable publisher, then verify members independently of unpack()."""
    name = run.filename(role, y)
    assert name == role.upper() + "_" + str(y) + ".npz" == run.declared(role)[y]
    plan.update(role=role, output_names=list(run.declared(role).values()))
    item, restored = run.output(plan, {}, y, arrays)
    file = Path(plan["output_root"]) / name
    assert item["arrays"] == dict(path=str(file), sha256=sha256(file.read_bytes()).hexdigest())
    with np.load(file, allow_pickle=False) as archive:
        assert set(archive.files) == set(item["array_headers"]) == set(run.pack(arrays))
        for key in archive.files:
            value = archive[key]
            assert item["array_headers"][key] == dict(
                shape=list(value.shape), dtype=value.dtype.str, sha256=sha256(value.tobytes()).hexdigest())
    assert set(arrays) == set(restored)
    for key, value in arrays.items():
        assert value.dtype == restored[key].dtype
        np.testing.assert_array_equal(value, restored[key])
    plan["inputs"][name] = item["arrays"]
    plan["headers"][name] = list(item["array_headers"])
    return restored


def test_checkpoint_names_and_small_branches(plan, monkeypatch):
    n = 140
    monkeypatch.setattr(run, "COUNTS", {2022: (n, n)})
    book = synthetic(n)
    fit, later = run.origin(book, 2022)
    features = run.prices(book)
    start_sha = run.enc.digest(book)
    saved = {}
    for role in ("hyinit", "hywarm", "hycold", "hys0", "hys", "hymr", "hyhydra", "hyr"):
        plan["role"] = role
        arrays, proof = run.feature_stage(plan, {}, book, features, 2022, fit, later)
        row = saved[role] = save(plan, role, 2022, arrays)
        assert proof["updates"] <= run.budget(role)
        assert np.array_equal(row["issue"], book["issue"][later])
        assert np.all(row["last_fit_ns"] == book["issue"][fit[-1]])
        if role in run.METHODS:
            assert all(v["reserve"] for v in proof["trace"].values())
            assert row["q"].shape == (n, 5) and row["p"].shape == (n, 6)
            np.testing.assert_allclose(row["q"], row["base"])
            np.testing.assert_allclose(row["p"].sum(1), 1, rtol=0, atol=1e-15)
    assert saved["hycold"]["verified_cold_sha"] == saved["hywarm"]["expected_cold_sha"]
    assert saved["hys"]["encoder_initial_sha"] == saved["hys0"]["encoder_initial_sha"]
    assert saved["hys"]["encoder_updates"] == 5 and saved["hys0"]["encoder_updates"] == 0
    assert saved["hyr"]["readout_mu"].shape == (128,)
    np.testing.assert_array_equal(saved["hyr"]["readout_mu"], np.r_[
        saved["hymr"]["readout_mu"], saved["hyhydra"]["readout_mu"]])
    assert start_sha == run.enc.digest(book)
    with pytest.raises(ValueError, match="NAME"):
        run.pack({"utf__reserved": np.ones(1)})
    with pytest.raises(ValueError, match="NAME"):
        run.pack({"x__dot__y": np.ones(1)})


def test_t1_supported_readout_and_immutable_forecast(plan, monkeypatch):
    n = 840
    monkeypatch.setattr(run, "COUNTS", {2022: (n, n)})
    book = synthetic(n)
    fit, later = run.origin(book, 2022)
    features = run.prices(book)
    rng = np.random.default_rng(35)
    plan["role"] = "hyt1"
    for name, ix in ((run.t.FILES[0], fit), (run.clock.FILES[0], later)):
        x = rng.normal(size=(len(ix), 128)).astype("f4")
        probs = rng.dirichlet([1, 1, 1], size=len(ix))
        plan["output_names"] = [name]
        item = run.a.save(plan, name, dict(rows=book["rows"][ix], issue=book["issue"][ix], hidden=x, probs=probs))
        plan["inputs"][name] = item["arrays"]
    result, proof = run.feature_stage(plan, {}, book, features, 2022, fit, later)
    assert all(not v["reserve"] and v["initial_gradient"] > 0 and v["final"] < v["initial"]
               for v in proof["trace"].values())
    receipt = dict(years={"2022": proof}, optimizer_updates=proof["updates"])
    assert run.valid_updates("hyt1", receipt)
    assert not run.valid_updates("hyt1", dict(receipt, optimizer_updates=proof["updates"]+1))
    saved = save(plan, "hyt1", 2022, result)
    ck = {k.removeprefix("readout_"): v for k, v in saved.items() if k.startswith("readout_")}
    assert run.enc.digest(ck) == proof["readout_sha256"]
    np.testing.assert_array_equal(saved["T0_close"], probs)
    q, p = run.model.predict(x[:1], ck)
    np.testing.assert_allclose(saved["q"][:1], q, rtol=0, atol=1e-14)
    np.testing.assert_allclose(saved["p"][:1], p, rtol=0, atol=1e-14)
    # A year of different resolution masks must not change any T1 output.
    book["state"][later] = -1
    other, _ = run.feature_stage(plan, {}, book, features, 2022, fit, later)
    assert run.enc.digest(other) == run.enc.digest(result)
    bad = dict(book, rows=book["rows"].copy())
    bad["rows"][later[5]] += 1
    with pytest.raises(ValueError, match="JOIN"):
        run.read_previous(plan, {}, "hyt1", 2022, bad, fit, later)
    bad = dict(book, issue=book["issue"].copy())
    bad["issue"][fit[-1]] += 1
    with pytest.raises(ValueError, match="PARENT_MODEL"):
        run.read_previous(plan, {}, "hyt1", 2022, bad, fit, later)

def test_gate_only_uses_earlier_out_of_fold_predictions(plan, monkeypatch):
    n = 210
    monkeypatch.setattr(run, "COUNTS", {y: (n*(y-2021), n) for y in (2022, 2023, 2024)})
    book = synthetic(n)
    rng = np.random.default_rng(36)
    for y in run.COUNTS:
        fit, later = run.origin(book, y)
        for role in run.ARMS:
            q = rng.uniform(.1, .9, size=(len(later), 5))
            state = book["state"][fit]
            arrays = dict(rows=book["rows"][later], issue=book["issue"][later],
                          last_fit_ns=np.full(n, book["issue"][fit[-1]]),
                          base=np.tile(run.model.prior(state), (n, 1)), p=run.model.law(q), q=q)
            save(plan, role, y, arrays)
    stack = run.forecast_stack(plan, {}, book)
    before = run.enc.digest(dict(enumerate(stack)))
    annual = {role: {} for role in ("hyfixed", "hyconst", "hyregime")}
    for i, y in enumerate(run.COUNTS):
        prob = stack[0][n*i:n*(i+1)]
        here = book["year"] == y
        for role in ("hyfixed", "hyconst", "hyregime"):
            out, trace = run.fuse(role, book, stack, y)
            annual[role][str(y)] = trace
            restored = save(plan, role, y, out)
            assert len(out["p"]) == n
            wt = out["weights"]
            np.testing.assert_allclose(wt.sum(1), 1, rtol=0, atol=1e-14)
            assert np.all(wt >= 0)
            if y == 2022 or role == "hyfixed":
                np.testing.assert_array_equal(wt, np.full((n, 3), 1/3))
                assert trace["updates"] == 0
            else:
                assert trace["trace"]["last"] == book["issue"][book["year"] == y-1][-1]
                assert trace["trace"]["n"] == np.isin(book["state"][(book["year"] >= 2022)
                                                                  & (book["year"] < y)], (1, 2, 3, 4)).sum()
                ck = {k.removeprefix("gate_"): v for k, v in restored.items() if k.startswith("gate_")}
                np.testing.assert_allclose(run.model.weights(ck, book["regime"][here]), wt)
                assert ck["coef"].shape == ((1, 3) if role == "hyconst" else (5, 3))
                if role == "hyconst":
                    assert np.all(wt == wt[0])
            if role == "hyfixed":
                for key, arms in (("TS", (0,1)), ("TR", (0,2)), ("SR", (1,2))):
                    np.testing.assert_array_equal(out[key+"_p"], prob[:, arms].mean(1))
            mix = (prob * wt[:, :, None]).sum(1)
            np.testing.assert_allclose(restored["p"], mix, rtol=0, atol=1e-15)
            oracle = (mix[:, 1] + mix[:, 3]) / mix[:, 1:5].sum(1)
            np.testing.assert_allclose(restored["q"][:, 2], oracle, rtol=0, atol=1e-15)
            changed = dict(book, state=book["state"].copy(), regime=book["regime"].copy())
            changed["state"][book["year"] >= y] = -1
            changed["regime"][book["issue"] > out["issue"][0]] *= 10.
            frozen, _ = run.fuse(role, changed, stack, y)
            np.testing.assert_array_equal(frozen["weights"][0], wt[0])
            np.testing.assert_array_equal(frozen["p"][0], out["p"][0])
    assert before == run.enc.digest(dict(enumerate(stack)))
    for role, traces in annual.items():
        count = sum(t["updates"] for t in traces.values())
        assert run.valid_updates(role, dict(years=traces, optimizer_updates=count))
        assert not run.valid_updates(role, dict(years=traces, optimizer_updates=count+1))
    bad = stack[1].copy()
    bad[0, 1] = book["issue"][n]
    with pytest.raises(ValueError, match="LINEAGE"):
        run.fuse("hyregime", book, (stack[0], bad, stack[2]), 2023)
    book["regime_known"][n, 1] = False
    with pytest.raises(ValueError, match="REGIME_HISTORY"):
        run.fuse("hyregime", book, stack, 2023)

def test_one_issue_and_causal_batch_preserve_real_readout_and_initial_state(plan, monkeypatch):
    n = 840
    monkeypatch.setattr(run, "COUNTS", {2022: (n, n)})
    book = synthetic(n)
    fit, later = run.origin(book, 2022)
    features = run.prices(book)
    plan["role"] = "hyinit"
    initial, _ = run.feature_stage(plan, {}, book, features, 2022, fit, later)
    save(plan, "hyinit", 2022, initial)
    plan["role"] = "hys0"
    base, trace = run.feature_stage(plan, {}, book, features, 2022, fit, later)
    assert trace["trace"]["U"]["initial_gradient"] > 0
    book["ohlc"][later[0]+1:] *= 1.5
    book["state"][later] = -1
    changed = run.prices(book)
    actual, _ = run.feature_stage(plan, {}, book, changed, 2022, fit, later)
    np.testing.assert_array_equal(actual["p"][0], base["p"][0])
    assert not np.array_equal(actual["p"][1:], base["p"][1:])
    ck = {k.removeprefix("readout_"): v for k, v in actual.items() if k.startswith("readout_")}
    idx = later[:1] + run.enc.LENGTH
    x = run.enc.encode(initial, changed[1][:idx[0]+1], idx)
    q, p = run.model.predict(x, ck)
    # The convolution uses different float32 kernels for batch size 1 vs. 64.
    np.testing.assert_allclose(q, base["q"][:1], atol=1e-5, rtol=0)
    np.testing.assert_allclose(p, base["p"][:1], atol=1e-5, rtol=0)
