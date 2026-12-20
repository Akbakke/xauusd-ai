"""Check exact anchor and terminal times independently of first-side selection."""

import copy
import numpy as np
import pytest
from gx1.audit import native_m5_passage_close_agreement_v1 as c


@pytest.mark.parametrize("first", [1, 2])
def test_first_passage_control_cannot_distinguish_a_later_reversal(first):
    """Hold the issue and +15 hit fixed. Only the +60 close changes side."""
    import torch
    from tests.test_native_m5_first_side_diagnostic_v1 import _cohort, _passage_tape

    head = c.a.risk.SharedTimePassageReadout(2, torch.tensor([8, 5, 4, 1]))
    hidden = torch.tensor([[1.0, -0.5]])
    bar = (
        [100.0, 100.75, 99.875, 100.0] if first == 1 else [100.0, 100.125, 99.25, 100.0]
    )
    results = []
    for side, close in [(1, 100.75), (2, 99.25)]:
        tape = _passage_tape(bars={33: bar, 42: [100.0, 100.75, 99.25, close]})
        pack = _cohort(tape, [30])
        labels = c.a.first.competing_passage(tape, pack, tape.cutoff_ns, delay=1)
        end, outcome = c.a.tensors(labels)
        assert (end.item(), outcome.item()) == (3, first)
        opened = c.a.clock(pack["issue_ns"])
        grid = pack["issue_ns"][:, None] + np.arange(1, 13) * c.a.first.hit.TICK_NS
        at = np.searchsorted(tape.issue_ns, grid)
        present = tape.issue_ns[at] == grid
        assert present.all()
        price = tape.ohlc[at, 3]
        assert c.price_side(price, present, opened[:, :12].numpy()).item() == side
        logits = head(hidden)
        loss = c.a.risk.prefix_nll(logits, end, outcome, opened, nominal_batch_rows=256)
        grad, dw, db = torch.autograd.grad(loss, (logits, head.weight, head.bias))
        assert grad[:, :2].count_nonzero() and not grad[:, 2:].count_nonzero()
        assert dw.count_nonzero() and db.count_nonzero()
        results.append((loss.detach(), dw, db))
    assert all(torch.equal(u, v) for u, v in zip(*results, strict=True))


def test_missing_open_after_known_hit_still_censors_terminal_and_closed_slots_do_not():
    price = np.ones((7, 12), np.float64)
    price[:, -1] = [2, 0.5, 1, 2, 2, 2, 2]
    present = np.ones_like(price, dtype=bool)
    opened = present.copy()
    present[3, 0] = present[4, -1] = present[5, 4] = present[6, 3] = False
    opened[6, 3] = False
    assert c.price_side(price, present, opened).tolist() == [1, 2, 3, 0, 5, 4, 1]
    opened[0, 1] = False
    with pytest.raises(ValueError, match="AGREE_PRICE"):
        c.price_side(price, present, opened)


def test_stamp_calendar_is_twelve_issues_and_close_follows_five_minute_anchor():
    one = np.array([np.datetime64("2023-01-04T12:00", "ns").astype(int)])
    clock = c.a.first.hit.declared_open_mask(one, tuple(range(5, 61, 5)))
    assert clock.shape == (1, 12) and clock.all()
    price = np.full((1, 12), 108.0)
    price[0, 0] = 110.0
    assert c.price_side(price, clock, clock).item() == 2


def test_same_forecasts_have_different_results_and_censoring_never_becomes_a_tie():
    n = 11
    axis = dict(
        source_rows=np.arange(n),
        last=np.array([1, -1, 1, -1, 1, -1, 1, 1, 0, 2, 1]),
        control=np.array([1, 2, 1, 2, 3, 0, 4, 1, 1, 2, 4]),
        sequence=np.array([1.0] * 10 + [np.nan]),
        compact=np.array(
            [1.0, -1.0, 0.0, -1.0, 0.0, 1.0, -1.0, 1.0, 2.0, -1.0, np.nan]
        ),
    )
    close = np.array([2, 1, 1, 2, 1, 2, 4, 3, 2, 1, 0])
    result = c.report(axis, close, np.ones(n, bool))
    c.require_counts(result)
    assert [
        result[k]["n"] for k in ("paired_first", "paired_close", "original", "terminal")
    ] == [4, 4, 5, 6]
    assert (
        result["agree"] == 2
        and result["available"][3][1] == 1
        and result["raw"][4][0] == 1
    )
    a, b = (result[k]["forecasts"]["compact"] for k in ("paired_first", "paired_close"))
    assert (a["correct"], b["correct"], a["ties"], b["ties"]) == (3, 1, 1, 1)
    for key in ("agree", "retained", "no_forecast"):
        altered = copy.deepcopy(result)
        altered[key] += 1
        with pytest.raises(ValueError, match="AGREE_SUPPORT"):
            c.require_counts(altered)
