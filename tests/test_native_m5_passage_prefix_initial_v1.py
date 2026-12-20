"""Synthetic pre-2024 CPU checks, no real checkpoint or market data."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_prefix_initial_v1 as job


def init_pair(missing=False):
    class Body(torch.nn.Module):
        def forward(
            self,
            *,
            ctx_cont,
            seq_x,
            research_representation_only,
            research_timeframe_representations,
            **frames,
        ):
            assert research_representation_only and research_timeframe_representations
            vector = seq_x.mean((1, 2)) + ctx_cont.sum(1)
            for k, v in frames.items():
                if not (missing and k == "seq_d1"):
                    vector = vector + v.sum((1, 2))
            return {"entry_q_timeframe_hidden": vector[:, None, None].expand(-1, 5, 8)}

    def gather(rows, *, max_rows):
        assert max_rows == job.a.B
        return {
            "ctx_cont": np.ones((len(rows), 4), np.float32),
            **{k: np.ones((len(rows), 2, 8), np.float32) for k in keys - {"ctx_cont"}},
        }

    keys = {"ctx_cont", "seq_x", *("seq_" + tf.lower() for tf in job.base.TIMEFRAMES)}
    fields = list("abcd")
    profile = dict(
        native_xau_d1_context_fields=fields,
        physical_field_names={"ctx_cont": fields},
        mtf_indices_by_specialist={str(i): [i] for i in range(8)},
    )
    provider = SimpleNamespace(profile=profile, gather=gather)
    counts = torch.tensor([4, 3, 5, 1])
    model = job.seq.SequencePassage(Body(), counts, keys, 8).eval()
    norm = dict(
        input_mean=np.zeros(job.base.WIDTH),
        input_scale=np.ones(job.base.WIDTH),
        range_pairs=np.arange(22).reshape(-1, 2),
    )
    compact = job.a.CompactPassage(norm, counts, shared_time=True).eval()
    rows = np.arange(7, dtype=np.int64)
    pack = dict(values=np.zeros((7, job.base.WIDTH), np.float32), source_rows=rows)
    labels = dict(outcome=np.array([1, 2, 3, 2, 3, 2, 1]), risk_end_lead=np.full(7, 3))
    return (
        provider,
        compact,
        model,
        pack,
        labels,
        torch.ones((7, 288), dtype=torch.bool),
    )


def test_optional_timing_head_on_both_paths():
    provider, compact, sequence, pack, z, opened = init_pair()
    ledger = torch.zeros(287, 4, dtype=torch.int64)
    ledger[:2] = torch.tensor([[1, 2, 2, 1], [3, 1, 1, 1]])
    for model in (compact, sequence):
        model.readout = job.a.risk.FirstStepTimingReadout(
            model.readout.weight.shape[1], ledger.sum(0), ledger
        ).eval()
    report = job.probes(provider, compact, sequence, pack, z, opened)
    assert report["probe_rows"] == 3 and report["head_contact"] > 0
    score = job.a.population_score(compact, pack["values"], z, opened, gradients=True)
    logits = compact.readout.base_logits
    job.a._reference_year(score, logits, None)
    with pytest.raises(ValueError, match="REFERENCE_PRIOR"):
        job.a._reference_year(score, logits[0], None)
    with pytest.raises(ValueError, match="PRIOR_AXIS"):
        job.a._reference_year(score, logits[:-1], None)
    full = job.a.risk.cumulative(logits.expand(7, -1, -1), opened)
    assert (full[:, 2, 1] / full[:, 2, 2] == 1).all()


def test_paired_gradient_and_clock_coverage():
    args = init_pair()
    first = job.probes(*args)
    assert first["probe_rows"] == 3 and first["source_sha256"] == job.prefix.digest(
        np.array([0, 3, 6])
    )
    assert set(first["mtf_fields_with_sensitivity"]) == set(job.base.TIMEFRAMES)
    assert first["native_D1_context_fields"] == list("abcd")
    args[4]["outcome"][2] = 1
    assert first == job.probes(*args)
    with pytest.raises(ValueError, match="PROBE_COVERAGE_D1"):
        job.probes(*init_pair(missing=True))
    args[0].profile["native_xau_d1_context_fields"] = list("abcx")
    with pytest.raises(ValueError, match="PROBE_COVERAGE_D1_CONTEXT"):
        job.probes(*args)


def test_changed_compact_prior_cannot_pass_same_sequence_probe():
    args = init_pair()
    head = args[1].readout
    head.base_logits[0] += 0.01
    with pytest.raises(ValueError, match="PRIOR_BINDING"):
        job.probes(*args)
    head.train_counts[0] += 1
    head.base_logits.copy_(job.a.risk.pooled_prior(head.train_counts).log().float())
    with pytest.raises(ValueError, match="PAIRED_PROBE"):
        job.probes(*args)


@pytest.mark.parametrize(
    "name",
    ["rng", "normalization", "model_readout__weight", "model_readout__base_logits"],
)
def test_restore_rejects_any_changed_byte(name):
    model = init_pair()[2]
    state = dict(
        **job.a.state_arrays(model),
        rng=torch.get_rng_state().numpy(),
        normalization=np.array([0], np.uint8),
    )
    copied = {k: v.copy() for k, v in state.items()}
    job.readback(model, state, copied)
    copied[name].view(np.uint8).flat[0] ^= 1
    with pytest.raises(ValueError, match="INITIAL_BYTES"):
        job.readback(model, state, copied)
