import torch
import pytest
from gx1.audit import native_m5_post_hit_shift_v1 as j
from tests.test_native_m5_post_hit_lead_grad_v1 import fixture


def test_mean_uses_only_schedule():
    head, x, y, c = fixture()
    out = head(x)
    c[0, 0] = False
    c[4, 11] = False
    gap = out.close[:, 11, 1].double() - out.close[:, 11, 2].double()
    assert y[-1][5, 11] < 0 and y[-1][2, 11] == 0
    torch.testing.assert_close(j.tr.level_loss(out, c), -gap[[1, 2, 3, 5, 6, 7]].mean())
    with pytest.raises(ValueError, match="ISSUED"):
        j.tr.level_loss(out, c & False)


def test_project_before_probe_and_finite_difference():
    h, x, y, c = fixture()
    layer = torch.nn.Linear(9, 9)

    def obtain(x, ordered, level):
        hidden = torch.nn.functional.gelu(layer(x)).detach()
        return j.tr.gradients(layer, h, x, y, c, ordered, hidden, level=level)[0]

    a = obtain(x, None, True)
    torch.testing.assert_close(a[0], obtain(x, None, False)[0], atol=0, rtol=0)
    ordered = torch.tensor([True, True, False, True, True, False, False, False])
    probe = torch.randn_like(x)
    b = obtain(probe, ordered, True)
    scores, norms = j.effects(a, b)
    steps, _ = j.project(a)
    assert norms[0] > norms[1] and abs(scores[1][-1]) < 1e-12
    assert j.effects(a, b * 2)[0][1][-1] == scores[1][-1]
    # Double precision reference. Constant priors and biases cancel in the difference.
    weight = h.close_weight.reshape(-1, 3, 9)[11].double()
    contrast = weight[2] - weight[1]
    for i in (0, 1):
        d = steps[i].reshape(9, 10)

        def run(eps):
            u = torch.nn.functional.linear(
                probe.double(),
                layer.weight.double() - eps * d[:, :-1],
                layer.bias.double() - eps * d[:, -1],
            )
            return ((u * torch.special.ndtr(u)) @ contrast).mean().item()

        assert (run(-0.0001) - run(0.0001)) / 0.0002 == pytest.approx(
            scores[i][-2], abs=1e-8, rel=1e-5
        )


def test_no_arbitrary_axis():
    a = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="SUPPORT"):
        j.project(a)
    a[1, 1] = 2.0
    with pytest.raises(ValueError, match="PROJECTION"):
        j.project(a)
    a[1] = torch.tensor([1.0, 0.0])
    steps, norms = j.project(a)
    assert torch.equal(steps[0], steps[1]) and norms[1] == norms[0]


def test_veto():
    data = torch.zeros(48, 3, 10)
    data[:, 0, 8] = 1
    data[:, 1:, :8] = 1
    data[:, 1:, 0] = 2

    def verdict():
        return j.verdict([dict(scores=z.tolist()) for z in data])

    assert verdict()["all_pass"]
    data[:, 1, 7] = -1
    data[:, 1, 8] = 1
    assert (
        not verdict()["all_pass"]
        and not verdict()["checks"]["later"]
        and not verdict()["checks"]["shift"]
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
