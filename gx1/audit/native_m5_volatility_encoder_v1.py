"""Frozen T1 interventions at the volatility encoder outputs, before pooling."""

from contextlib import ExitStack

import numpy as np
import torch

from gx1.contracts.entry_exit_feature_base_v1 import ENTRY_MTF_CONTEXT_TIMEFRAMES

FAMILY = "vol_compression_encoder"
CLOCKS = ("local", *ENTRY_MTF_CONTEXT_TIMEFRAMES)
SWAPS = {"encoder": CLOCKS, "local": CLOCKS[:1], "mtf": CLOCKS[1:]}


def protocol():
    return dict(
        family=FAMILY,
        swaps={k: list(v) for k, v in SWAPS.items()},
        native_forwards_per_batch=4,
        donor="One separate forward on aligned donors at least seven days earlier. Caller binds issue times and keys.",
        change="Replace full encoder sequences before mean plus last. Downstream gates and interactions run normally on each current pass.",
        order="Local, then five separate shared-encoder calls identified by their clock-specific feature gates. Preserve batch and residual sizes.",
        output="Frozen 128-column FP32 hidden states. Control and readout handled separately.",
    )


def _need(ok, why):
    if not ok:
        raise ValueError("VOL_ENCODER_" + why)


@torch.no_grad()
def effects(net, now, other, emit):
    """One donor pass and three current passes. Never modify inputs or weights."""
    _need(not net.training and now.keys() == other.keys(), "INPUT")
    n = len(now["seq_x"])
    _need(n > 0 and all(
        v.shape == other[k].shape and v.dtype == other[k].dtype and len(v) == n
        for k, v in now.items()
    ), "BATCH")
    body = net.backbone
    local = body.specialist_encoder[FAMILY]
    shared = body.mtf_family_encoder[FAMILY]
    # H1 and H4 may have identical lengths. Verify the actual clock at its gate.
    events = [(local, "local")]
    for tf in CLOCKS[1:]:
        gate = body.mtf_feature_context_gate[tf.lower() + "__" + FAMILY]
        events.extend(((gate, None), (shared, tf)))
    _need(len(CLOCKS) == 6 and len({m for m, _ in events}) == 7, "MODULES")
    saved = {}

    def forward(raw, swap):
        order = iter(events)

        def hook(module, args, out):
            expected, clock = next(order, (None, None))
            _need(module is expected, "ORDER")
            if clock is None:
                return
            key = "seq_x" if clock == "local" else "seq_" + clock.lower()
            _need(
                out.ndim == 3 and out.shape == args[0].shape
                and out.shape[:2] == raw[key].shape[:2] and out.shape[2] > 0
                and not out.requires_grad, "SHAPE_" + clock,
            )
            if swap is None:
                saved[clock] = out.clone()
                return
            donor = saved[clock]
            _need(out.shape == donor.shape and out.dtype == donor.dtype
                  and out.device == donor.device, "PAIR_" + clock)
            if clock in swap:
                return donor

        with ExitStack() as hooks:
            for module in dict.fromkeys(m for m, _ in events):
                hooks.enter_context(module.register_forward_hook(hook))
            z, _ = emit(net, raw)
        _need(next(order, None) is None, "INCOMPLETE")
        _need(z.shape == (n, 128) and z.dtype == np.float32 and np.isfinite(z).all(), "Z")
        return z

    forward(other, None)
    _need(tuple(saved) == CLOCKS and torch.stack(
        [torch.isfinite(v).all() for v in saved.values()]
    ).all().item(), "DONOR")
    return {name: forward(now, clocks) for name, clocks in SWAPS.items()}
