"""Synthetic checks on the earlier-only direction attribution."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_fold_parts_v1 as j
from tests import test_native_m5_post_hit_ten_initial_v1 as full


@pytest.mark.parametrize("dry", [True, False])
def test_exact_route(monkeypatch, tmp_path, dry):
    monkeypatch.setattr(full, "j", j)
    full.test_protected_route(monkeypatch, tmp_path, dry)


def test_slot_arithmetic_and_gate_reconstruction():
    torch.manual_seed(39)
    net = SimpleNamespace(
        entry_q_joint_norm=torch.nn.LayerNorm(16).double(), entry_q_joint_in=torch.nn.Linear(16, 4).double()
    )
    t = j.level.AT * 3
    head = SimpleNamespace(close_weight=torch.randn(t + 3, 4, dtype=torch.float64))
    x = torch.randn(10, 16, dtype=torch.float64)
    x[0] = 0
    x[1, -4:] = 0
    x[2, :-4] = 0
    parts = j.slot_terms(net, head, x)
    h = torch.nn.functional.gelu(net.entry_q_joint_in(net.entry_q_joint_norm(x)))
    torch.testing.assert_close(parts.sum(1), h @ (head.close_weight[t + 1] - head.close_weight[t + 2]))
    assert parts[0, 1:].abs().max() < 1e-12
    assert parts[1, 2:].abs().max() < 1e-12
    assert parts[2, [1, 3]].abs().max() < 1e-12
    assert parts[3:, 3].abs().max() > 1e-4
    with pytest.raises(ValueError, match="PARTS_WIDTH"):
        j.slot_terms(net, head, x[:, :-1])


@pytest.mark.parametrize("field", ["", "_first", "_turn", "_prior"])
def test_exact_predictions_including_path(field):
    old = {"recent" + suffix: np.ones(4) for suffix in ("", "_first", "_turn", "_prior")}
    parts = np.ones((4, len(j.NAMES)))
    scores = {k: np.ones(4) for k in ("raw", "first", "turn")}
    j.confirm(old, parts, scores, "recent")
    old["recent" + field][1] += 1e-10
    with pytest.raises(ValueError, match="PARTS_ORIGINAL_PREDICTIONS"):
        j.confirm(old, parts, scores, "recent")


def test_level_shift_moves_calls_but_keeps_exact_order():
    up = np.tile([True, False, False, True], 128)
    x = np.tile([0.25, -0.25, -0.125, 0.125], 128)
    gap = x + 0.5
    parts = np.zeros((len(up), len(j.NAMES)))
    parts[:, j.NAMES.index("base")] = x
    parts[:, j.NAMES.index("global")] = 0.5
    parts[:, j.NAMES.index("local")] = gap
    ids = np.arange(len(up)) // 32
    page = j.compare(gap, up, parts, ids, j.blocks.draws(16, np.random.default_rng(17), 100))
    assert page["switched_from_up"] == 256 and page["switched_up"] == 0
    assert page["difference"]["abs_bias"]["point"] == -0.5
    assert page["difference"]["auc"]["lo"] == page["difference"]["auc"]["hi"] == 0
    assert page["difference"]["log_loss"]["upper95"] < 0
    assert page["terms"]["global"]["up_minus_down"] == 0
    assert not page["support"]["raw"]["supported"] and page["support"]["without_direct_global"]["supported"]


def test_all_years_required_and_interval_stop():
    def page():
        return dict(
            support={k: dict(supported=True) for k in ("raw", "without_direct_global")},
            difference={
                **{k: dict(point=-1, upper95=-0.1) for k in ("abs_bias", "brier", "log_loss")},
                "auc": dict(point=0, lower95=0),
            },
        )

    pages = {k: {owner: page() for owner in j.OWNERS} for k in ("2022", "2023", "2024", "pooled")}
    assert not j.decision(pages)["stops"]
    pages["2023"]["history"]["difference"]["auc"]["point"] = -1e-5
    pages["2024"]["recent"]["difference"]["brier"]["upper95"] = 0
    pages["2024"]["recent"]["difference"]["log_loss"] = None
    result = j.decision(pages)
    assert result["status"] == "FAIL"
    assert set(result["stops"]) == {
        "2023_history_auc",
        "2024_recent_brier_bound",
        "2024_recent_log_loss",
        "2024_recent_log_loss_bound",
    }
