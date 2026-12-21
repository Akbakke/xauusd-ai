"""Independent AdamW and finite-window checks on synthetic parameters."""

import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_ten_moments_v1 as j


def test_unroll_second_moment():
    x = np.arange(42, dtype=float).reshape(7, 6) / 10
    original = np.linspace(0.0, 1.0, 6)
    z = original.copy()
    beta = 0.999
    for g in x:
        z = z * beta + (1 - beta) * g * g
    expected = np.average(x * x, axis=0, weights=beta ** np.arange(6, -1, -1))
    assert np.allclose(
        j.annual_energy(original, z, len(x), beta), expected, atol=1e-12, rtol=0
    )
    with pytest.raises(ValueError, match="MOMENTS_DECAY"):
        j.annual_energy(z, z * 0, 1, beta)


def test_last_adamw_movement_on_toy():
    x = torch.nn.Parameter(torch.zeros(6, dtype=torch.float32))
    optimizer = torch.optim.AdamW([x], **dict(j.w.OPT, betas=tuple(j.w.OPT["betas"])))
    for i in range(1, 8):
        x.grad = torch.linspace(-0.5, 0.5, 6) * i
        before = x.detach().clone()
        optimizer.step()
        state = optimizer.state[x]
        expected = j.normalized(
            state["exp_avg"].double().numpy(),
            state["exp_avg_sq"].double().numpy(),
            i,
            j.w.OPT,
        )
        assert np.max(np.abs((x - before).detach().numpy() - expected)) < 1e-10


def test_exclude_equal_and_preserve_time_axis():
    n = j.H * 3
    shape = (n, 128)
    params = np.zeros(shape, np.float32)
    params[::3] = 20
    params[1::3] = 2
    params[2::3] = 1
    params[37::3] = 4
    data = {
        "sequence_model_readout__close_weight": params,
        "sequence_adam_0_exp_avg": params,
        "sequence_adam_0_exp_avg_sq": params**2,
        "sequence_adam_0_step": np.array(54),
    }

    def run(names, step):
        return j.measure_field(
            data,
            names,
            "close_weight",
            np.zeros(shape),
            np.zeros(shape),
            step,
            0,
            j.w.OPT,
        )

    _, _, report = run(["readout.close_weight"], 54)
    assert report["annual_change"]["ratio"] == 9
    assert np.isclose(report["gradient_marginals"]["ratio"], 17 / 5)
    assert report["annual_change"]["at_60"] == 1
    with pytest.raises(ValueError, match="MOMENTS_OWNER"):
        run(["readout.close_bias"], 54)
    with pytest.raises(ValueError, match="MOMENTS_CURSOR"):
        run(["readout.close_weight"], 55)
    data["sequence_adam_0_exp_avg_sq"][1, 0] = -1
    with pytest.raises(ValueError, match="MOMENTS_SLOT"):
        run(["readout.close_weight"], 54)
