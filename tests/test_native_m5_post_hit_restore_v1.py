"""Physical tails and exact category paths of the independent restore."""

import pytest
import torch
from gx1.audit import native_m5_post_hit_restore_v1 as r


def test_exclusive_year_tail():
    axes = {
        "2021": dict(first_source_row=0, last_source_row=256, rows=257),
        "2022": dict(first_source_row=257, last_source_row=513, rows=257),
    }
    where = dict(first_source_row=0, last_source_row=512, rows=513)
    pieces = r.batches(axes, where)
    assert [(v["batches"], v["tail"]) for v in pieces] == [(2, 1), (1, 0)]
    assert pieces[1]["stop"] == 513
    with pytest.raises(ValueError, match="RESTORE_CONTIGUOUS"):
        r.batches(
            {**axes, "2022": dict(first_source_row=258, last_source_row=513, rows=256)},
            where,
        )


def test_no_fake_padding():
    axes = {"2024": dict(first_source_row=4, last_source_row=29, rows=26)}
    with pytest.raises(ValueError, match="RESTORE_COVERAGE"):
        r.batches(axes, dict(first_source_row=4, last_source_row=30, rows=27))


@pytest.mark.parametrize("bad", ["", "null", "missing", "wrong", "nan"])
def test_embedding_rows(bad):
    x = torch.tensor([[0, 2], [1, 2]], dtype=torch.long)
    emb = torch.nn.Embedding(5, 4)
    g = torch.autograd.grad(emb(x).sum(), emb.weight)[0]
    if bad == "null":
        g = None
    if bad == "missing":
        g[1].zero_()
    if bad == "wrong":
        g[3].fill_(1.0)
    if bad == "nan":
        g[4].fill_(float("nan"))
    if bad:
        with pytest.raises(ValueError, match="RESTORE_"):
            r.touched(g, x)
    else:
        assert r.touched(g, x) == [0, 1, 2]


@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 4)])
def test_same_number_wrong_field_fails(shape):
    g = torch.ones(shape)
    g[..., 1] = 0
    assert r.exact_columns(g, {0, 2, 3}) == 3
    with pytest.raises(ValueError, match="RESTORE_FIELDS"):
        r.exact_columns(g, {0, 1, 3})
