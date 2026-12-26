"""Synthetic CPU-only route and cleanup checks."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from gx1.audit import native_m5_volatility_encoder_v1 as v


def fixture(n=3):
    net = nn.Module()
    body = net.backbone = nn.Module()
    for name in ("specialist_encoder", "mtf_family_encoder"):
        setattr(body, name, nn.ModuleDict({v.FAMILY: nn.Identity()}))
    body.mtf_feature_context_gate = nn.ModuleDict(
        {tf.lower() + "__" + v.FAMILY: nn.Identity() for tf in v.CLOCKS[1:]}
    )
    raw = {key: (np.arange(n * length, dtype=np.float32).reshape(n, length, 1) + i + 1)
           for i, (key, length) in enumerate(zip(
               ["seq_x", "seq_m5", "seq_m15", "seq_h1", "seq_h4", "seq_d1"],
               [4, 1, 2, 4, 4, 6], strict=True))}
    return net.eval(), raw, {k: -x[::-1].copy() for k, x in raw.items()}


def synthetic(net, raw, route=v.CLOCKS[1:]):
    assert not torch.is_grad_enabled()
    b = net.backbone
    x = torch.from_numpy(raw["seq_x"])
    values = [b.specialist_encoder[v.FAMILY](x)]
    for tf in route:
        b.mtf_feature_context_gate[tf.lower() + "__" + v.FAMILY](x)
        values.append(b.mtf_family_encoder[v.FAMILY](torch.from_numpy(raw["seq_" + tf.lower()])))
    z = torch.cat([a.flatten(1) for a in values], 1)
    return nn.functional.pad(z, (0, 128 - z.size(1))).numpy(), None


@pytest.mark.parametrize("n", [1, 3, 28, 225, 256])
def test_full_sequences_preserve_pairing_and_inputs(n):
    net, now, other = fixture(n)
    assert json.loads(json.dumps(v.protocol(), allow_nan=False)) == v.protocol()
    before = [x.copy() for raw in (now, other) for x in raw.values()]
    calls = []

    def emit(model, raw):
        calls.append(raw is other)
        return synthetic(model, raw)

    out = v.effects(net, now, other, emit)
    assert calls == [True, False, False, False]
    assert set(out) == {"encoder", "local", "mtf"}
    for name, z in out.items():
        expected = [other[k] if name == "encoder" or (name == "local") == (k == "seq_x")
                    else now[k] for k in now]
        values = np.concatenate(expected, 1)[:, :, 0]
        np.testing.assert_array_equal(z, np.pad(values, ((0, 0), (0, 128 - values.shape[1]))))
    assert all(not m._forward_hooks for m in net.modules())
    for x, y in zip(before, [x for raw in (now, other) for x in raw.values()], strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("fault", ["ORDER", "INCOMPLETE", "SHAPE", "RAISED"])
def test_stops_and_removes_hooks_after_donor(fault):
    net, now, other = fixture()

    def emit(model, raw):
        if raw is other:
            return synthetic(model, raw)
        if fault == "RAISED":
            raise ValueError(fault)
        if fault == "SHAPE":
            return synthetic(model, dict(raw, seq_h1=raw["seq_h1"][:, :-1]))
        route = ("M5", "M15", "H4", "H1", "D1") if fault == "ORDER" else v.CLOCKS[1:-1]
        return synthetic(model, raw, route)

    with pytest.raises(ValueError, match=fault):
        v.effects(net, now, other, emit)
    assert all(not m._forward_hooks for m in net.modules())


def test_mismatch_or_train_mode_stops_before_emit():
    net, now, other = fixture()
    with pytest.raises(ValueError, match="BATCH"):
        v.effects(net, now, dict(other, seq_x=other["seq_x"][:-1]), None)
    with pytest.raises(ValueError, match="INPUT"):
        v.effects(net.train(), now, other, None)
