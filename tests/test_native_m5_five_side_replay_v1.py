"""Synthetic checks for the exact five-side replay schedule and support."""

import copy

import numpy as np
import pytest

from gx1.audit import native_m5_five_side_replay_work_v1 as replay


def _case():
    batch = replay.whole.BATCH
    rows = replay.SOURCE_STOP * batch
    issues = 300_000_000_000 * np.arange(1, rows + 1, dtype=np.int64)
    physical = 9000 + np.arange(rows, dtype=np.int64)
    known = np.zeros((rows, 5), dtype=bool)
    up = np.zeros_like(known)
    context = {"target": {"issue_ns": issues, "source_rows": physical, "state_truth": {"side_up": up}}}
    expected = {tf: [] for tf in replay.five.TIMEFRAMES}
    steps = [{"logical_index": index} for index in range(replay.SOURCE_START)]
    h1_step = 253
    for index in range(replay.SOURCE_START, replay.SOURCE_STOP):
        start = index * batch
        axes = slice(start, start + batch)
        offset = index - replay.SOURCE_START
        h1 = int(offset < 255)
        h1_step += h1
        support = {}
        for column, tf in enumerate(replay.five.TIMEFRAMES):
            count = h1 if tf == "H1" else int(offset < replay.EXTRA_UPDATES[tf])
            positive = int(count > 0 and index % 2 == 0)
            known[start, column], up[start, column] = bool(count), bool(positive)
            counts = {"known": count, "DOWN": count - positive, "UP": positive}
            expected[tf].append(counts)
            if tf != "H1":
                support[tf] = counts
        steps.append({"logical_index": index, "canonical_batch": index, "rows": batch,
                      "issue_ns_sha256": replay.frozen.digest(issues[axes]),
                      "source_rows_sha256": replay.frozen.digest(physical[axes]), "observed_denominator": 96 * 288,
                      "h1_known": h1, "h1_UP": int(up[start, replay.bar.H1]),
                      "h1_DOWN": h1 - int(up[start, replay.bar.H1]), "h1_optimizer_step": h1_step,
                      "extra_side_support": support})
    fit = np.arange(replay.SOURCE_START * batch, replay.SOURCE_STOP * batch)
    return context, fit, steps, {"S": known}, expected


@pytest.mark.parametrize("corrupt", [False, True])
def test_replay_binds_every_physical_batch_before_any_update(monkeypatch, corrupt):
    ctx, fit, steps, masks, expected = _case()
    prefix = copy.deepcopy(steps)
    calls = []
    counts = {"optimizer_updates": 0}

    def step(model, optimizer, context, parameters, take, counters, *, index, canonical_batch,
             h1_before, expected_known, extra_side):
        relative = index - replay.START
        prior = prefix[canonical_batch]
        calls.append((index, canonical_batch))
        assert context is ctx and counters is counts
        assert canonical_batch == replay.SOURCE_START + relative
        assert extra_side["before"] == {tf: replay.EXTRA_UPDATES[tf] + min(relative, replay.EXTRA_UPDATES[tf])
                                        for tf in replay.EXTRA}
        assert expected_known == prior["h1_known"]
        np.testing.assert_array_equal(extra_side["known"], masks["S"][take])
        np.testing.assert_array_equal(extra_side["up"], ctx["target"]["state_truth"]["side_up"][take])
        counters["optimizer_updates"] += 1
        return {**prior, "logical_index": index, "h1_optimizer_step": h1_before + expected_known,
                "price_optimizer_step": index + 1, "optimizer_update_applied": True, "extra_side_gradient_witness": {}}

    monkeypatch.setattr(replay.whole, "_step", step)
    args = (None, None, ctx, None, fit, counts, steps, masks, expected, replay.EXTRA_UPDATES)
    if corrupt:
        ctx["target"]["source_rows"][-1] += 1
        with pytest.raises(ValueError, match="REPLAY_SOURCE_BEFORE_UPDATE"):
            replay._repeat_steps(*args)
        assert calls == [] and steps == prefix
        return

    increments = replay._repeat_steps(*args)
    assert increments == replay.EXTRA_UPDATES
    assert calls == list(zip(range(512, 768), range(256, 512), strict=True))
    assert steps[:512] == prefix and counts["optimizer_updates"] == 256
    assert steps[-1]["price_optimizer_step"] == 768 and steps[-1]["h1_optimizer_step"] == 763


def test_replay_descriptor_adds_only_parent_receipt_and_exact_repeated_cursors():
    trajectory = {"schedule": {"logical_batches": 3694}, "whole_five_tf_side_continuation": {"method": "old"}}
    parent = {"path": "/archive/FIVE_SIDE_CURSOR000512_RECEIPT.json", "sha256": replay.PARENT_RECEIPT_SHA256}
    continued = replay._replay_trajectory(trajectory, parent)
    assert continued.pop("whole_five_tf_side_replay") == {
        "method": replay.METHOD, "start_cursor": 512, "stop_cursor": 768,
        "source_start_cursor": 256, "source_stop_cursor": 512, "parent_checkpoint_receipt": parent,
    }
    assert continued == trajectory
