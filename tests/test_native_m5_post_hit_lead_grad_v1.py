import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_lead_grad_v1 as j


@pytest.mark.parametrize("dry", [True, False])
def test_cublas_required_for_frozen_route(monkeypatch, dry, tmp_path):
    from tests import test_native_m5_first_passage_sequence_forward_v1 as route

    monkeypatch.setattr(route, "f", j)
    validate = route.run.validate_route

    def check(ref, preflight, env, args):
        if preflight == dry:
            with pytest.raises(ValueError, match="FORWARD_ROUTE"):
                validate(ref, preflight, env, args, job=j)
            with pytest.raises(ValueError, match="FORWARD_ROUTE"):
                validate(
                    ref,
                    preflight,
                    dict(env, CUBLAS_WORKSPACE_CONFIG=":16:8"),
                    args,
                    job=j,
                )
        return validate(
            ref, preflight, dict(env, CUBLAS_WORKSPACE_CONFIG=":4096:8"), args, job=j
        )

    monkeypatch.setattr(route.run, "validate_route", check)
    route.test_exact_protected_route(dry)
    route.test_shell_matches_only_the_exact_new_pair(tmp_path)
    assert j.PARENT_NAME.endswith("_001") and j.NAME.endswith("_002")


def fixture():
    torch.manual_seed(312)
    n, h = 8, j.path.H
    head = j.path.PathReadout(
        9,
        torch.tensor([15, 4, 4, 1]),
        torch.full((h - 2, 2), -2.0),
        torch.ones(h, 3, dtype=torch.int64),
    )
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(std=0.03)
    head.eval().requires_grad_(False)
    x = torch.randn(n, 9)
    clock = torch.ones((n, h), dtype=torch.bool)
    end = torch.tensor([2, 4, 3, 2, h, 0, 10, h])
    side = torch.tensor([1, 2, 3, 1, 0, -1, -1, 0])
    seen = clock.clone()
    seen[5, 0] = False
    seen[6, 10] = False
    cross = torch.zeros((n, h - 1), dtype=torch.int64)
    cross[0, 0], cross[0, 2] = 1, 2
    cross[1, 2], cross[1, 6] = 2, 1
    cross[2, 1] = 3
    cross[3, 0] = 1
    cross[5] = -1
    cross[6, 9:] = -1
    y = torch.randint(0, 3, (n, h))
    y[:, 11] = torch.tensor([1, 2, 0, 1, 2, 1, 1, 2])
    y[~(seen & seen[:, :1])] = -1
    return head, x, (end, side, seen, cross, y), clock


def test_six_hidden_gradients_coupled_and_masked():
    head, x, y, clock = fixture()
    m, err, _ = j.gradient(head, x, y, clock)
    assert m.shape == (8, 6, 6) and max(err) < 1e-8
    assert not m[5].any() and m[6, 5, 5] > 0 and m[2, 5, 5] == 0 and m[2, 3, 3] > 0
    assert m[0, 1, 1] > 0 and m[1, 1, 1] > 0 and m[2, 1, 1] == 0
    z = j.geometry(m.sum(0))
    assert z["later_norm"] > 0 and z["hour"]["total_norm"] > 0
    assert all(p.grad is None for p in head.parameters())


def test_equal_mass_and_finite_difference():
    head, x, y, clock = fixture()
    m, _, _ = j.gradient(head, x, y, clock)
    assert j.NEAR * 12 + j.FAR * 276 == 288 and j.AT == 11
    u = x.clone().requires_grad_()
    out = head(u)
    first, opp, close = j.path.terms(out, *y, clock, nominal_batch_rows=256)
    weighted = torch.nn.functional.cross_entropy(
        out.close.double().transpose(1, 2), y[-1], ignore_index=-1, reduction="none"
    )
    cost = (
        first + opp + (weighted[:, :12].sum() / 24 + weighted[:, 12:].sum() / 552) / 256
    )
    g = torch.autograd.grad(cost, u)[0].double()
    vec = np.array([1.0, 1.0, 12.0, 12.0, 12 / 23, 0.0])
    np.testing.assert_allclose(
        g.square().sum(1).numpy(), vec @ m @ vec, rtol=2e-5, atol=1e-14
    )
    v = g.float() / g.norm().float()

    def f(x):
        out = head(x)
        l, r, _ = j.path.terms(out, *y, clock, nominal_batch_rows=256)
        loss = torch.nn.functional.cross_entropy(
            out.close.double().transpose(1, 2), y[-1], ignore_index=-1, reduction="none"
        )
        return float(l + r + (loss[:, :12].mean(1) + loss[:, 12:].mean(1)).sum() / 512)

    assert (f(x + 0.01 * v) - f(x - 0.01 * v)) / 0.02 == pytest.approx(
        g.norm().item(), rel=0.001
    )


def test_gram_uses_matched_rows_and_sign():
    z = np.eye(6)
    z[2, 5] = z[5, 2] = 0.25
    z[4, 5] = z[5, 4] = -0.25
    p = j.geometry(z)
    assert p["hour"]["without"] > 0 and p["equal"]["without"] == 0
    assert p["near_other"] == 0.25 and p["later"] == -0.25
    assert j.improved(p)
    with pytest.raises(ValueError, match="EMPTY"):
        j.panel(np.array([z]), np.arange(0))
    with pytest.raises(ValueError, match="SUPPORT"):
        j.geometry(z * 0)


def test_self_weighting_alone_fails():
    z = np.eye(6)
    z[3, 5] = z[5, 3] = 0.75
    p = j.geometry(z)
    assert p["hour"]["full"] > p["equal"]["full"]
    assert not j.improved(p)
    bad = z.copy()
    bad[1, 2] = 7.0
    with pytest.raises(ValueError, match="GRAM"):
        j.geometry(bad)


def test_reject_mutable_parameters_or_bad_pair_membership():
    head, x, y, clock = fixture()
    with pytest.raises(ValueError, match="FROZEN"):
        j.gradient(head.train(), x, y, clock)
    y[-1][0, 2] = -1
    with pytest.raises(ValueError, match="MEMBERSHIP"):
        j.gradient(head.eval(), x, y, clock)
