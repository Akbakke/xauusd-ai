import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_transfer_v1 as j
from tests.test_native_m5_post_hit_lead_grad_v1 import fixture


def test_fixed_schedule_and_embargo():
    t = np.arange(
        np.datetime64("2024-01-01", "ns"),
        np.datetime64("2025-01-01", "ns"),
        np.timedelta64(5, "m"),
    ).view(np.int64)
    pairs = j.schedule(t)
    assert len(pairs) == 48
    before = -1
    for month, left, right in pairs:
        assert t[left.start] > before and t[left.stop - 1] + j.GAP < t[right.start]
        assert len(t[left]) == len(t[right]) == 256
        before = t[right.stop - 1] + j.GAP
    with pytest.raises(ValueError, match="TRANSFER_CLOCK"):
        j.schedule(t[::-1])
    with pytest.raises(ValueError, match="TRANSFER_OVERLAP"):
        j.schedule(t[::3])


def test_affine_cross_batch_gradient_and_sign():
    head, x, y, clock = fixture()
    layer = torch.nn.Linear(9, 9)
    probe = x.flip(0)

    def obtain(v, z):
        return j.gradients(
            layer, head, v, y, clock, z, torch.nn.functional.gelu(layer(v)).detach()
        )[0]

    ordered = torch.tensor([True, True, False, True, True, False, False, False])
    src = obtain(x, None)
    future = obtain(probe, ordered)
    scores, norms = j.effects(src, future)
    assert len(scores) == len(norms) == 4 and all(
        p.grad is None for p in layer.parameters()
    )
    assert np.allclose(np.array(scores)[:, 0], np.array(scores)[:, 1:3].sum(1))
    d = (src[1] / norms[1]).reshape(9, 10)

    def evaluate(eps):
        a = layer.weight.double() - eps * d[:, :-1]
        b = layer.bias.double() - eps * d[:, -1]
        hidden = torch.nn.functional.gelu(
            torch.nn.functional.linear(probe.double(), a, b)
        )
        return (
            torch.stack(j.losses(head(hidden.float()), y, clock, ordered))
            .detach()
            .numpy()
        )

    np.testing.assert_allclose(
        (evaluate(-0.005) - evaluate(0.005)) / 0.01, scores[1], atol=1e-6, rtol=5e-4
    )
    assert np.linalg.norm(src[1].numpy() - src[3].numpy()) > 0


def test_replay_and_probe_support_required():
    head, x, y, c = fixture()
    layer = torch.nn.Linear(9, 9)
    with pytest.raises(ValueError, match="TRANSFER_PROJECT"):
        j.gradients(layer, head, x, y, c, None, x)
    with pytest.raises(ValueError, match="TRANSFER_SUPPORT"):
        j.losses(head(x), y, c, torch.zeros(len(x), dtype=torch.bool))


def test_transfer_veto():
    z = np.zeros((48, 4, 8))
    z[:, 1::2] = 1.0
    z[:, 1::2, 0] = 2.0

    def verdict():
        return j.verdict([dict(scores=a.tolist()) for a in z])

    assert verdict()["all_pass"]
    z[:, 1, -1] = -1
    assert not verdict()["checks"]["later"]
    z[:, 1, -1] = 1
    z[:16, 1, :3] *= -1
    decision = verdict()
    assert decision["means"]["hour"]["direction"] > 0
    assert (
        not decision["all_pass"]
        and not decision["checks"]["block"]
        and not decision["checks"]["months"]
    )


@pytest.mark.parametrize("dry", [True, False])
def test_protected_route(monkeypatch, tmp_path, dry):
    from tests import test_native_m5_first_passage_sequence_forward_v1 as route

    monkeypatch.setattr(route, "f", j)
    validate = route.run.validate_route

    def check(ref, preflight, env, args):
        if dry == preflight:
            with pytest.raises(ValueError, match="FORWARD_ROUTE"):
                validate(ref, preflight, env, args, job=j)
        validate(
            ref, preflight, dict(env, CUBLAS_WORKSPACE_CONFIG=":4096:8"), args, job=j
        )

    monkeypatch.setattr(route.run, "validate_route", check)
    route.test_exact_protected_route(dry)
    route.test_shell_matches_only_the_exact_new_pair(tmp_path)
