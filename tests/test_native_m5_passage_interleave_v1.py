import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_interleave_v1 as il


def test_all_source_slots_once_with_eight_from_each_block():
    ids = il.assignment()
    il.check_order(ids)
    actual = ids.reshape(32, 256)
    for i, row in enumerate(actual):
        for k in range(32):
            start = (i + k) % 32 * 256 + 8 * k
            assert row[8 * k : 8 * k + 8].tolist() == list(range(start, start + 8))


@pytest.mark.parametrize("swap", [(0, 1), (8, 264), (255, 8191)])
def test_wrong_assignment_including_a_swap_that_preserves_slots_is_rejected(swap):
    ids = il.assignment()
    ids[list(swap)] = ids[list(swap)[::-1]]
    with pytest.raises(ValueError, match="INTERLEAVE_ORDER"):
        il.check_order(ids)


def test_unsorted_gather_keeps_feature_target_and_clock_of_every_row():
    ix = np.arange(il.g.N + 17)
    t = torch.from_numpy(ix)
    pack = dict(source_rows=ix + 34, values=ix[:, None] * 5, issue_ns=ix + 10000)
    target = (t % 287, t % 4)
    clock = (t[:, None] + torch.arange(9)) % 2 == 0
    ids = il.assignment()
    raw, y, c = il.mix((pack, target, clock), ids)
    orig = raw["source_rows"] - 34
    assert np.array_equal(orig, ids)
    assert np.array_equal(raw["values"][:, 0], 5 * orig) and np.array_equal(
        raw["issue_ns"], orig + 10000
    )
    assert all(torch.equal(v, u[orig]) for u, v in zip(target, y, strict=True))
    assert torch.equal(c, clock[orig])
    assert np.array_equal(pack["source_rows"], ix + 34)


def test_hidden_must_be_bit_exact_after_inverse_permutation():
    order = il.assignment()
    rows = np.arange(len(order) * 3, dtype=np.float32).reshape(len(order), 3)
    base = [
        dict(
            start=dict(
                reference={k: dict(hidden_sha256=il.digest(part)) for k in il.w.ARMS}
            )
        )
        for part in np.split(rows, 32)
    ]
    chunks = {k: np.split(rows[order], 256) for k in il.w.ARMS}
    il.check_hidden(chunks, order, base)
    chunks["sequence"][0][0, 0] = -0.0
    with pytest.raises(ValueError, match="INTERLEAVE_HIDDEN_sequence_0"):
        il.check_hidden(chunks, order, base)
