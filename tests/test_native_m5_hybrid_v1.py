import numpy as np
import pytest
import torch
from scipy.optimize import check_grad
from gx1.audit import native_m5_hybrid_v1 as j


def test_probability_tree_and_noncommuting_mixture():
    q = np.random.default_rng(56).uniform(size=(1024, 5))
    p = j.law(q)
    assert np.allclose(p.sum(1), 1, rtol=0, atol=1e-14)
    assert np.allclose(j.condition(p, q)[0], q)
    assert j.marginals(j.law([[0.6, 1, 0, 0, 0]]))["both"][0] == 0.6
    assert j.condition(j.law([[0, 1, 0.5, 0, 1]]), q[:1])[1].sum() == 4
    with pytest.raises(ValueError):
        j.law([[0.1, 0.2, 0.3, 1.1, 0]])
    with pytest.raises(ValueError):
        j.condition(p + 0.01, q)
    with pytest.raises(ValueError):
        j.law([[np.nan] * 5])
    stack = np.stack((p, p[::-1], p), axis=1)
    assert np.array_equal(j.combine(stack, np.tile([1.0, 0.0, 0.0], (len(p), 1))), p)
    mix = j.combine(stack, np.full((len(p), 3), 1 / 3))
    assert np.allclose(mix, stack.mean(1))
    assert (
        abs(j.condition(mix, q)[0][:, 2] - (2 * q[:, 2] + q[::-1, 2]) / 3).max() > 0.2
    )


def test_unresolved_has_no_gradient_to_free_direction_parameters():
    s = np.arange(-1, 6)
    y, m = j.labels(s)
    x = torch.eye(7, dtype=torch.float64)
    beta = torch.zeros((7, 5), dtype=x.dtype, requires_grad=True)
    logits = x @ beta
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, torch.tensor(y, dtype=x.dtype), reduction="none"
    )
    loss[torch.from_numpy(m)].sum().backward()
    assert np.array_equal(beta.grad.numpy() != 0, m)
    assert m.sum(0).tolist() == [6, 5, 4, 2, 2] and not m[[0, 1, 6], 2].any()


def test_gate_gradient_and_exclusion():
    rng = np.random.default_rng(155)
    n = 800
    p = np.stack([j.law(rng.random((n, 5))) for _ in range(3)], axis=1)
    s = rng.integers(-1, 6, n)
    r = rng.normal(size=(n, 4))
    ok, a, b = j.gate_terms(p, s)
    d = np.column_stack((np.ones(n), r))[ok]
    assert (
        check_grad(
            lambda v: j.gate_objective(v, d, a, b)[0],
            lambda v: j.gate_objective(v, d, a, b)[1],
            np.zeros(15),
        )
        < 1e-6
    )
    issue = (
        np.datetime64("2022-01-01", "ns").astype(np.int64)
        + j.DAY
        + np.arange(n) * 300_000_000_000
    )
    fitted = np.tile(issue[:, None] - 40 * j.DAY, (1, 3))
    c, _ = j.gate_fit(p, r, s, issue, fitted, 2023, False)
    z, _ = j.gate_fit(p, r, s, issue, fitted, 2023, True)
    assert np.allclose(
        j.weights(c, r),
        j.weights(dict(z, coef=np.vstack((c["coef"], np.zeros((4, 3))))), r),
    )
    assert np.allclose(j.weights(dict(z, coef=np.zeros((5, 3))), r), 1 / 3)
    fitted[0, 2] = issue[0] - j.DAY
    with pytest.raises(ValueError, match="LINEAGE"):
        j.gate_fit(p, r, s, issue, fitted, 2023, True)


def test_negative_permutation_control_and_reserve():
    rng = np.random.default_rng(11)
    n = 6000
    x = rng.normal(size=(n, 5))
    s = np.where(x[:, 0] > 0, 1, 2)
    s[::5] = 0
    s[::10] = 3
    s[1::10] = 4
    issue = np.arange(n) * j.DAY
    for states, shuffled in [(s, False), (rng.permutation(s), True)]:
        ck, t = j.readout(x[:3000], states[:3000], issue[:3000])
        assert t["J"]["reserve"] and np.all(ck["beta"][:, 1] == 0)
        pred = j.predict(x[3000:], ck)[0][:, 2]
        truth, mask = j.labels(states[3000:])
        acc = np.mean((pred[mask[:, 2]] > 0.5) == truth[mask[:, 2], 2])
        assert (0.45 < acc < 0.55) if shuffled else acc > 0.8
        assert all(
            trace["reserve"] or trace["initial_gradient"] > 0 for trace in t.values()
        )


def test_calendar_guard_and_registered_route():
    from gx1.audit import native_m5_first_passage_sequence_forward_run_v1 as route
    from gx1.audit import native_m5_hybrid_run_v1 as job

    assert (
        route.hybrid_prefix is job.prefix
        and job.protocol(job.T) == job.transformer.protocol()
    )
    with pytest.raises(ValueError):
        job.protocol("TEST")
    cut = np.datetime64("2024-01-01", "ns").astype(np.int64)
    issue = cut + np.array([-j.DAY - 1, -j.DAY, -1, 0, 1])
    a, b = j.clock(2024, issue, (1, 2))
    assert list(a) == [0] and list(b) == [3, 4]
    with pytest.raises(ValueError):
        j.clock(2024, issue, (2, 2))
