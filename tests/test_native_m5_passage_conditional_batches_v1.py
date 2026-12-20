"""Independent small pair counts and unchanged frozen batch addressing."""

import copy
import itertools
import numpy as np
import torch
import pytest

from gx1.audit import native_m5_passage_conditional_batches_v1 as b
from tests.test_native_m5_passage_conditional_initial_v1 import toys, COUNTS


def small():
    yr = np.repeat(b.a.TRAIN, 9)
    end = torch.tensor([2, 2, 3, 3, 4, 4, 13, 5, 6] * 4)
    y = torch.tensor([1, 2, 1, 2, 1, 2, 2, 3, 1] * 4)
    last = torch.tensor([1, -1, 1, 1, 1, -1, 1, 1, 0] * 4)
    d = torch.tensor(
        [2, 0, 0, 2, 1, 1, 7, 99, 99] * 4, dtype=torch.float64
    ) + torch.from_numpy(yr - 2021)
    d[0] = -2
    return d, (end, y), last, yr, torch.zeros(4)


def expected(d, up, years, leads):
    hits = pairs = 0
    for i, j in itertools.product(range(len(up)), repeat=2):
        if (up[i] and not up[j]) and years[i] == years[j] and leads[i] == leads[j]:
            pairs += 1
            hits += int(d[i] > d[j]) + int(d[i] >= d[j])
    return hits, pairs


@pytest.mark.parametrize("scale", [-1.0, 0.0, 1.0])
def test_slope_ranks_count_all_ties_and_match_lead_only_after_forecast(scale):
    d, t, last, years, base = small()
    d = d * scale
    result = b.slopes(d, t, last, years, base)
    for yr, item in result.items():
        mask = np.isin(np.arange(len(years)) % 9, range(6)) & (
            (years == int(yr)) if yr != "all" else True
        )
        take = d.numpy()[mask]
        up = t[1].numpy()[mask] == 1
        y = years[mask]
        count, n = expected(take, up, y, t[0].numpy()[mask])
        wins, pairs = expected(take, up, y * 0, y * 0)
        assert item["rows"] == len(take)
        assert item["matched_pairs"] == n and item["matched_wins2"] == count
        assert item["matched_slope_auc"] == count / (2 * n)
        assert item["slope_auc"] == wins / (2 * pairs)
        assert item["separation"] == pytest.approx(take[up].mean() - take[~up].mean())


def test_old_first_slope_and_exact_paired_count_required():
    d, t, last, years, base = small()
    rep = b.slopes(d, t, last, years, base)
    baseline = b.ci.derivative_report(d, t, last, years, base)

    def ref(s):
        return dict(pairs=s["matched_pairs"], rows=s["rows"], up=s["actual_up"])

    old = dict(
        matched=ref(rep["all"]),
        years={k: dict(matched=ref(v)) for k, v in rep.items() if k != "all"},
    )
    b.check_scores(rep, baseline, old, first=True)
    for key in (
        "matched_pairs",
        "matched_wins2",
        "matched_slope_auc",
        "on_up",
        "brier",
        "side_nll",
    ):
        altered = copy.deepcopy(rep)
        altered["2023"][key] += 1
        with pytest.raises(ValueError, match="BATCH_SCORE"):
            b.check_scores(altered, baseline, old, first=True)


def test_first_gradient_rewinds_same_rng_and_uses_only_requested_block(monkeypatch):
    original = toys()
    models = b.ci.candidate(original, COUNTS.tolist())
    called = []
    state = b.w.digest(b.ci.state(models, {}))

    def fake_batches(index, device):
        called.append(index)
        for _ in range(8):
            x = torch.randn((32, 7))
            t = (torch.full((32,), 2), torch.full((32,), 1 + index % 2))
            yield x, dict(x=x), t, torch.ones((32, 288), dtype=torch.bool)

    fork = torch.random.fork_rng

    def rewound(devices):
        assert devices == [0]
        return fork(devices=[])

    monkeypatch.setattr(torch.random, "fork_rng", rewound)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: torch.get_rng_state())
    monkeypatch.setattr(b.w, "batches", fake_batches)

    def probe(index):
        return b.ci.first_batch(models, (), index=index)

    first, moves = probe(0)
    last, late = probe(31)
    again, replay = probe(0)
    assert called == [0, 31, 0] and again == first
    assert b.w.digest(b.ci.state(models, {})) == state
    for k in b.w.ARMS:
        assert first[k]["hidden_sha256"] == last[k]["hidden_sha256"]
        assert all(torch.equal(a, c) for a, c in zip(moves[k], replay[k], strict=True))
        assert moves[k][1][2] > 0 > late[k][1][2]
