import json
from itertools import combinations
import numpy as np
import pytest
import torch
from gx1.audit import native_m5_post_hit_interleave_v1 as j


@pytest.mark.parametrize("n", [256, 257, 512, 1237, 70590, 71107])
def test_bijection_and_tail(n):
    order = j.allocation(n, 2021)
    assert np.array_equal(np.sort(order), np.arange(n))
    assert np.array_equal(order, j.allocation(n, 2021))
    cuts = np.arange(257) * n // 256
    for sl in j.a.batches(n):
        idx = order[sl]
        strata = np.searchsorted(cuts, idx, side="right") - 1
        expected = np.arange(256) if len(idx) == 256 else np.flatnonzero(np.diff(cuts) > n // 256)
        assert np.array_equal(strata, expected)
    if n > 512:
        assert not np.array_equal(order, j.allocation(n, 2022))
    with pytest.raises(ValueError, match="INTERLEAVE_AXIS"):
        j.allocation(n, 2025)


@pytest.mark.parametrize("lead", j.ov.LEADS)
def test_overlap_real_time_and_finite_population(lead):
    n = 546
    t = np.arange(n, dtype=np.int64)
    t[261:] += 732
    tick = j.ov.init.task.TICK
    mask = t % 19 != 0
    raw = (np.sin(t / 8) * mask).astype(float)
    order = j.allocation(n, 2021)
    z, _ = j.overlap(t * tick, mask, raw, lead, order)
    for key, ids in (("control", np.arange(n)), ("spread", order)):
        number = 0
        sums = []
        for sl in j.a.batches(n):
            i = ids[sl]
            i = i[mask[i]]
            number += sum(abs(t[left] - t[right]) < max(lead - 1, 1) for left, right in combinations(i, 2))
            sums.append(sum(raw[i] - raw[mask].mean()))
        assert z[key]["overlap_pairs"] == number
        assert z[key]["power"] == pytest.approx(np.dot(sums, sums))
        smooth = np.convolve(sums, 0.1 * 0.9 ** np.arange(len(sums)))[: len(sums)]
        assert z[key]["filtered"] == pytest.approx(smooth @ smooth)
    assert json.loads(json.dumps(z, allow_nan=False)) == z


def test_hidden_tail_unknown_equal_and_wrong_logit():
    n = 535
    g = np.random.default_rng(61)
    x = g.normal(size=(n, 128)).astype(np.float32)
    p = g.uniform(0.1, 1, (n, 3))
    p /= p.sum(1, keepdims=True)
    z = np.log(p[:, 1] / p[:, 2])
    side = g.integers(-1, 3, n)
    d = dict(side=side, issued=side >= 0, recent=z)
    cache = dict(hidden=x, probs=p)
    v = j.hidden(d, cache, 2024)
    x[side < 0] = 1e4
    assert j.hidden(d, cache, 2024) == v and v["batches"] == 3
    assert json.loads(json.dumps(v, allow_nan=False)) == v
    z[-1] += 0.0001
    with pytest.raises(ValueError, match="INTERLEAVE_HEAD"):
        j.hidden(d, cache, 2024)


def test_all_leads_replay(monkeypatch):
    n = 821
    rank = np.arange(n, dtype=np.int64)
    t = rank * j.ov.init.task.TICK
    y = np.random.default_rng(999).integers(0, 3, (n, 288), dtype=np.int16)
    y[::31] = -1
    clock = np.ones_like(y, dtype=bool)
    data = dict(issue_ns=t, source_rows=rank, clock=clock, close=y)
    for k in j.ov.init.warm.labels.FIELDS[:-1]:
        data[k] = y >= 0
    monkeypatch.setattr(j.a, "clock", lambda t: torch.from_numpy(clock))
    monkeypatch.setattr(j.ov.init.task, "target_digest", lambda *_: "fixed")
    monkeypatch.setattr(j.ov.init.decade, "year_axis", lambda *_: dict())
    meta = dict(counts=np.stack([(y == k).sum(0) for k in range(3)], 1).tolist(), label_sha256="fixed")
    base = dict(loss_sums=[0, 0, float((y >= 0).sum() * np.log(3) / 288)], batches=4)
    logits = torch.zeros(288, 3)
    original = j.ov.year(data, {}, "2021", meta, base, logits)
    v = j.initial(data, {}, "2021", meta, base, original, logits)
    assert v["tail"] == 53 and len(v["leads"]) == 5
    assert json.loads(json.dumps(v, allow_nan=False)) == v
    original["leads"]["60"]["known"] += 1
    with pytest.raises(ValueError, match="INTERLEAVE_REPLAY"):
        j.initial(data, {}, "2021", meta, base, original, logits)


def test_all_gates_conjunctive():
    def sample(overlaps):
        return dict(
            control=dict(overlap_pairs=100 * overlaps, power=2, filtered=2),
            spread=dict(overlap_pairs=overlaps, power=1, filtered=1),
        )

    years = {"2023": dict(leads={k: sample(int(int(k) > 10)) for k in j.LEADS})}
    heads = {"2023": dict(weights=sample(1))}
    assert j.verdict(years, heads)["status"] == "MECHANICS_ONLY"
    years["2023"]["leads"]["60"]["spread"]["overlap_pairs"] += 1
    heads["2023"]["weights"]["spread"]["filtered"] += 0.0001
    assert j.verdict(years, heads)["stops"] == ["2023_overlap", "2023_weights"]
