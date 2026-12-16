import numpy as np
import pytest
import torch
from torch import nn

from gx1.audit import native_m5_price_fact_whole_h1_mechanics_work_v1 as work


class SmallNativeReadout(nn.Module):
    """Use the same distinct H1, sibling and price graphs on a short CPU batch."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.entry_q_joint_in = nn.Linear(4, 4)
        self.readout = nn.Module()
        self.readout.state = nn.Module()
        self.readout.state.side_heads = nn.ModuleDict({tf: nn.Linear(4, 1) for tf in work.h1.TIMEFRAMES})
        self.readout.price_fact_heads = nn.ModuleDict({key: nn.Linear(4, 288) for key in work.PRICE_KEYS})
        with torch.no_grad():
            for param in self.parameters():
                param.zero_()
            self.backbone.entry_q_joint_in.weight.copy_(torch.eye(4))

    def trainable_named_parameters(self):
        return tuple(self.named_parameters())

    def forward(self, features):
        hidden = torch.nn.functional.gelu(self.backbone.entry_q_joint_in(features))
        side = torch.stack([self.readout.state.side_heads[tf](hidden[:, index]).squeeze(-1)
                            for index, tf in enumerate(work.h1.TIMEFRAMES)], dim=1)
        return {"side_logits": side,
                **{key: head(hidden[:, 0]) for key, head in self.readout.price_fact_heads.items()}}


def test_worker_preserves_h1_slots_on_empty_support_and_keeps_price_updates(monkeypatch):
    model = SmallNativeReadout()
    recipe = work.execution.RECIPE
    optimizer = torch.optim.AdamW(model.parameters(), **recipe["optimizer"])
    features = torch.arange(4 * 5 * 4, dtype=torch.float32).reshape(4, 5, 4) / 32 - 1
    monkeypatch.setattr(work, "_forward", lambda model, *_: model(features))
    rows = 4
    issue = work.support.LOWER_NS + np.arange(rows, dtype=np.int64) * 300_000_000_000
    packet = {"issue_ns": issue, "source_rows": np.arange(rows, dtype=np.int64) + 826029,
              "issue_close_price": np.full(rows, 2000.0), "net_price_known": np.ones((rows, 288), dtype=np.bool_),
              "net_change_bps": np.repeat(np.array([-2., 3., -1., 1.])[:, None], 288, axis=1)}
    ctx = {"price_statistics": {"rows": work.support.ROWS, "global_TRAIN_M": 743949693,
                                "fit_cutoff_ns": work.support.UPPER_NS, "RMS_bps_float64": [1.] * 288}}
    mixed_known = np.array([True, True, True, False])
    mixed_up = np.array([False, True, True, False])
    empty = np.zeros(rows, dtype=np.bool_)
    tail_up = np.array([False, True, False, False])
    counts = dict.fromkeys(work.COUNT_KEYS, 0)
    result = []
    for logical, (canonical, known, up) in enumerate(zip(work.WARM_BATCHES, (mixed_known, mixed_known, empty, tail_up),
                                                         (mixed_up, mixed_up, empty, tail_up), strict=True)):
        observed = dict(zip(work.support.CLASSES,
                            (int((known & ~up).sum()), int(up.sum()), int((~known).sum()), 0, 0), strict=True))
        result.append(work._training_step(model, optimizer, ctx, (packet, known, up, observed), counts,
                                          logical=logical, canonical=canonical, recipe=recipe))
    assert [step["h1_optimizer_step"] for step in result] == [1, 2, 2, 3]
    assert [step["price_optimizer_step"] for step in result] == [1, 2, 3, 4]
    assert result[0]["preclip"]["h1_hidden_gradient_l2"] == 0.0
    assert result[1]["preclip"]["shared_projection_weight_delta_l2"] > 0.0
    assert result[2]["h1_state_preserved_without_support"] is True and result[2]["h1_loss"] is None
    assert result[2]["loss"] == result[2]["price_loss"]
    assert all(step["exact_clip_coefficient"] and 0 < step["applied_clip_scale"] <= 1 for step in result)
    assert counts["optimizer_updates"] == counts["backward_calls"] == 4 and counts["autograd_grad_calls"] == 7
    assert all(param.grad is None for param in model.parameters())
    for name, param in model.named_parameters():
        if name.startswith("readout.state.side_heads.") and name not in work.H1_PARAMETER_NAMES:
            assert param not in optimizer.state


def test_cold_parity_rejects_wrong_slot_hash_and_mismatched_step_history():
    reference = {"proof": dict.fromkeys(work.frozen.FULL10, "1" * 64), "outside": {"same": True}, "plan": {"fixture": "warm"},
                 "cursor": 4, "selected_canonical_batches": list(work.WARM_BATCHES), "parent_process": {"pid": 100}}
    replay = {**reference, "parent_process": {"pid": 101}}
    steps = [{"canonical_batch": i} for i in work.WARM_BATCHES]
    assert work._cold_parity(replay, reference, steps, steps)["full10_bitexact"] is True
    wrong_slots = {**replay, "proof": {**replay["proof"], "optimizer_state": "2" * 64}}
    with pytest.raises(RuntimeError, match="COLD_FULL10_BITEXACT"):
        work._cold_parity(wrong_slots, reference, steps, steps)
    with pytest.raises(RuntimeError, match="COLD_FULL10_BITEXACT"):
        work._cold_parity(replay, reference, steps[:-1], steps)
