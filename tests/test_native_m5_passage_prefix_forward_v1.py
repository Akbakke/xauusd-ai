"""Exercise the frozen sequence path on synthetic rows with a CPU stand-in for CUDA."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_prefix_forward_v1 as job


class Model(torch.nn.Module):
    def __init__(self, counts):
        super().__init__()
        self.readout = job.a.risk.SharedTimePassageReadout(1, counts)

    def gather(self, rows, *, max_rows):
        assert 0 < len(rows) <= max_rows
        return dict(value=rows[:, None].astype(np.float32))

    def forward(self, value):
        return self.readout(value), value


def test_all_prefix_years_and_terminal_refusals(monkeypatch):
    years = list(job.prefix.YEARS)
    assert years == [2021, 2022, 2023]
    counts = torch.tensor([4, 3, 2, 1])
    model = Model(counts).eval()
    monkeypatch.setattr(
        job.f.cuda.core, "future_cuda_seed_and_runtime", lambda p: {"device": "cpu"}
    )
    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.get_rng_state)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 123)
    rows, labels, masks, expected = [], {}, {}, {}
    for y in years:
        ix = np.arange(job.a.B + y - 2020, dtype=np.int64)
        rows.append(ix)
        labels[y] = dict(
            risk_end_lead=np.where(ix % 4 == 0, job.a.base.H, 2), outcome=ix % 4
        )
        masks[y] = torch.ones(len(ix), job.a.base.H, dtype=torch.bool)
        with torch.inference_mode():
            score = job.a.population_score(
                job.f.OrderedForward(model, model, ix),
                ix,
                labels[y],
                masks[y],
                gradients=False,
            )
        expected[str(y)] = dict(compact=score)
    monkeypatch.setattr(job, "read", lambda ref: {"years": expected})
    p = dict(
        years=years,
        metadata={},
        train_masks={str(y): str(y) for y in years},
        cohort={"rows": sum(map(len, rows))},
        parent_result={},
        maximum_native_forwards=6,
    )

    def run():
        return job.f.frozen_forward(
            p,
            model,
            model,
            job.a.state_arrays(model),
            counts.numpy(),
            rows,
            labels,
            masks,
            {k: v["compact"] for k, v in expected.items()},
            17,
        )

    result = run()
    assert job.check_result(result, p)
    assert [value["tail"] for value in result["years"].values()] == [1, 2, 3]
    for field, change in (
        ("optimizer_updates", 1),
        ("dev_scored", True),
        ("test_data_used", True),
        ("model_weights_unchanged", False),
        ("train_row_masks_sha256", {}),
        ("cuda_peak_reserved_bytes", 0),
    ):
        with pytest.raises(ValueError, match="PREFIX_FORWARD_RESULT"):
            job.check_result({**result, field: change}, p)
    for k in job.f.SCORE_FIELDS:
        wrong = deepcopy(result)
        wrong["years"]["2023"][k] = (
            "bad" if k == "sha256" else wrong["years"]["2023"][k] + 1
        )
        with pytest.raises(ValueError, match="PREFIX_FORWARD_RESULT"):
            job.check_result(wrong, p)
    with pytest.raises(ValueError, match="PREFIX_FORWARD_RESULT"):
        job.check_result({**result, "years": dict(result["years"], **{"2024": {}})}, p)
    expected["2023"]["compact"]["cumulative_n_nll_brier_sums"] = []
    with pytest.raises(ValueError, match="FULL_INITIAL_SCORES"):
        run()
