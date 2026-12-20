"""Exercise both real passage wrappers on synthetic CPU inputs. No fit or data."""

import copy

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_first_passage_training_v1 as train
from gx1.features import entry_specialist_feature_groups_v1 as families
from gx1.audit import native_m5_passage_side_metrics_v1 as score
from gx1.models import native_m5_first_passage_conditional_v1 as alt
from tests.test_entry_model_native_input_normalization import (
    native_m5_normalization_fixture,
)
from gx1.contracts import market_state_native_m5_feature_inputs_v1 as inputs

audit, seq, risk = train.a, train.seq, train.a.risk
COUNTS = torch.tensor([128043, 130279, 130304, 19622])


class ScoredReadout(alt.ConditionalPassageReadout):
    """Expose the unrounded side through the existing one-argument wrappers."""

    def forward(self, hidden):
        return super().forward(hidden, with_side=True)


def sequence():
    norm, raw, cats = native_m5_normalization_fixture(technical_only=True)
    binding = inputs.require_native_m5_input_binding(
        inputs._seal(
            dict(
                schema_version=inputs.BINDING_SCHEMA,
                source_bar_seconds=300,
                timeframes=list(inputs.TIMEFRAMES),
                source_clock_contract=inputs.CLOCK_CONTRACT,
                feature_provider_contract_sha256=norm[
                    "feature_provider_contract_sha256"
                ],
                source_axes_sha256=norm["source_axes_sha256"],
                input_normalization_sha256=norm["contract_sha256"],
                execution_profile=norm["execution_profile"],
                warmstart_used=False,
            )
        )
    )
    arch = dict(
        dropout=0.05,
        multi_tf_num_layers=2,
        multi_tf_scale=0.5,
        specialist_num_layers=1,
        specialist_fusion_scale=0.25,
        cross_family_fusion_scale=0.25,
    )
    spec = dict(
        function=seq.FUNCTION,
        profile=binding["execution_profile"],
        architecture=arch,
        hidden_width=128,
        prior=dict(function=risk.SHARED_FUNCTION, seed=audit.base.SEED),
    )
    model = seq.factory(spec, norm, binding, COUNTS)
    lengths = seq.native.native_bar_backbone_geometry()

    def window(name, key):
        values = raw[key]
        return torch.from_numpy(
            values[np.arange(lengths[name]) % len(values)][None]
        ).requires_grad_()

    local = window("local", "signal")
    # One perturbation must follow the same source into its current aliases.
    row = (lengths["local"] - 1) % len(raw["signal"])
    aliases = sorted(norm["temporal_aliases"], key=lambda a: a["ctx_cont_index"])
    assert [a["ctx_cont_index"] for a in aliases] == list(range(75))
    indices = [a["signal_index"] for a in aliases]
    features = dict(
        seq_x=local,
        ctx_cat=torch.from_numpy(cats[row : row + 1]),
    )
    for tf in audit.base.TIMEFRAMES:
        features["seq_" + tf.lower()] = window(tf, "mtf_" + tf.lower())
    assert (
        len(model.backbone.specialist_encoder) == 8 and len(audit.base.TIMEFRAMES) == 5
    )

    def run(m):
        ctx = local[:, -1, indices]
        assert torch.equal(ctx, torch.from_numpy(raw["ctx_cont"][row : row + 1]))
        output, h = m(**features, snap_x=local[:, -1], ctx_cont=ctx)
        assert h.shape == (1, 5, 128)
        return output, h

    return (
        model,
        run,
        [local, *(features["seq_" + tf.lower()] for tf in audit.base.TIMEFRAMES)],
    )


def compact():
    norm = dict(
        input_mean=np.zeros(audit.base.WIDTH),
        input_scale=np.ones(audit.base.WIDTH),
        range_pairs=np.array([[k, k + 11] for k in range(11)]),
    )
    model = audit.CompactPassage(norm, COUNTS, shared_time=True).eval()
    x = torch.zeros(1, audit.base.WIDTH)
    x[:, 11:22] = 1
    x.requires_grad_()

    def run(m):
        return m(x), None

    return model, run, [x]


@pytest.mark.parametrize("factory", [compact, sequence])
def test_synthetic_start_identity_masks_and_connectivity(factory):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(audit.base.SEED)
        original, run, inputs = factory()
        rng = torch.get_rng_state()
        candidate = copy.deepcopy(original)
        width = original.readout.weight.shape[1]
        candidate.readout = ScoredReadout(width, COUNTS).eval()
        state = audit.state_arrays(original)
        with pytest.raises(ValueError, match="FROZEN_INITIAL"):
            audit.restore_exact(candidate, state)
        audit.bookend(original, state)
        stored = audit.state_arrays(candidate)
        audit.restore_exact(candidate, stored)
        # Attention may use different kernels with and without autograd.
        # Require exact representation parity in each matched mode separately.
        with torch.no_grad():
            frozen, before = run(original)
            (masses, _), after = run(candidate)
            if before is not None:
                assert torch.equal(before, after)
        ref, hidden = run(original)
        (z, side), new_hidden = run(candidate)
        assert torch.equal(frozen, ref) and torch.equal(masses, z)
        if hidden is not None:
            assert torch.equal(hidden, new_hidden)
        assert torch.equal(torch.get_rng_state(), rng)
        clock = torch.ones(1, risk.H, dtype=torch.bool)
        clock[0, 2:4] = False
        torch.testing.assert_close(z, ref.double().log_softmax(-1), rtol=0, atol=2e-15)
        torch.testing.assert_close(
            risk.cumulative(z, clock), risk.cumulative(ref, clock), rtol=0, atol=2e-15
        )
        assert len(inputs) == (6 if factory is sequence else 1)
        end, y = torch.tensor([5]), torch.tensor([1])
        loss = alt.prefix_nll(z, end, y, clock, nominal_batch_rows=audit.B)
        torch.testing.assert_close(
            loss,
            risk.prefix_nll(ref, end, y, clock, nominal_batch_rows=audit.B),
            rtol=0,
            atol=1e-14,
        )
        w, b = tuple(candidate.readout.parameters())
        gw, gb, *upstream = torch.autograd.grad(loss, (w, b, *inputs))
        assert not any(g.count_nonzero() for g in upstream)
        assert gw[2::3].count_nonzero() and (gb[2::3] < 0).all()
        audit.bookend(candidate, stored)

        # Fixed, nonzero synthetic weights. No data-derived update.
        with torch.no_grad():
            w.copy_(torch.linspace(-0.01, 0.01, w.numel()).view_as(w))
        (z, side), _ = run(candidate)
        for stop, code in ((1, -1), (5, -1), (5, 3), (5, 2), (5, 1)):
            end, y = torch.tensor([stop]), torch.tensor([code])
            loss = alt.prefix_nll(z, end, y, clock, nominal_batch_rows=audit.B)
            report = score.conditional_summary(
                z,
                end,
                y,
                clock,
                candidate.readout.base_logits,
                torch.ones_like(y),
                b,
                side=side,
            )
            assert report["nll"]["model"]["prefix_nll_sum"] == pytest.approx(
                loss.item() * audit.B, abs=1e-12
            )
            gw, gb = torch.autograd.grad(loss, (w, b), retain_graph=True)
            for g in (gw, gb):
                assert bool(g[0::3].count_nonzero()) == (stop > 1)
                assert bool(g[1::3].count_nonzero()) == (code > 0)
                assert bool(g[2::3].count_nonzero()) == (code in (1, 2))
        # Synthetic nonzero readout, but the local residual projection starts
        # at zero. Check the expected delay before probing the local encoders.
        direction = torch.nn.functional.softplus(-side[0, 3])
        paths = list(inputs)
        local = []
        if factory is sequence:
            body = candidate.backbone
            projection = body.specialist_out.weight
            assert not projection.count_nonzero()
            local = [next(m.parameters()) for m in body.specialist_encoder.values()]
            mtf = [next(m.parameters()) for m in body.mtf_family_encoder.values()]
            assert len(local) == len(mtf) == 8
            embeddings = [m.weight for m in body.mtf_nominal_embeddings.values()]
            assert len(embeddings) == 5
            paths.extend([projection, *mtf, *embeddings])
        gradients = torch.autograd.grad(direction, [*paths, *local])
        for i, g in enumerate(gradients):
            assert torch.isfinite(g).all() and bool(g.count_nonzero()) == (
                i < len(paths)
            ), i
        if factory is sequence:
            # Activate only that projection in the disposable copy, without
            # taking a gradient step. The eight local paths must now respond.
            with torch.no_grad():
                projection.copy_(torch.eye(width) * 0.01)
            (_, side), _ = run(candidate)
            direction = torch.nn.functional.softplus(-side[0, 3])
            gradients = torch.autograd.grad(direction, [*paths, *local])
            for i, g in enumerate(gradients):
                assert torch.isfinite(g).all() and g.count_nonzero(), i
            profile = families.compile_technical_only_entry_execution_profile()
            columns = profile["physical_field_names"]["signal"]
            daily = [
                columns.index("ctx_cont." + name)
                for name in families.NATIVE_XAU_D1_TECHNICAL_FIELDS
            ]
            assert len(daily) == 4
            assert (gradients[0][:, :, daily].abs().sum((0, 1)) > 0).all()
            # Check every continuous field, rather than an aggregate per TF.
            mtf_fields = profile["physical_field_names"]["mtf"]
            category = mtf_fields.index("mtf_smc_swing_state")
            for g in gradients[1:6]:
                supported = g.abs().sum((0, 1)) > 0
                assert supported.sum() == 255 and not supported[category]
        audit.bookend(original, state)
        assert torch.equal(torch.get_rng_state(), rng)
