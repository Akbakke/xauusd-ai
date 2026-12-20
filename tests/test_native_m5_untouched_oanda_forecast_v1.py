from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_full_direction_study_v1 as archive
from gx1.audit import native_m5_untouched_oanda_forecast_v1 as capture


class TestProvider:
    __test__ = False

    def __init__(self):
        start = int(np.datetime64("2027-10-01", "ns").astype(np.int64))
        self.issue_ns = start + capture.TICK_NS * np.arange(1, 105, dtype=np.int64)
        self.input_ready = np.ones(len(self.issue_ns), dtype=bool)
        self.gathered = []

    def gather(self, rows, *, max_rows):
        assert len(rows) == max_rows
        self.gathered.append(rows.copy())
        return {"fixture": rows.copy()}


@pytest.fixture
def candidate(monkeypatch):
    model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Dropout())
    model[1].eval()
    provider = TestProvider()
    rows = np.arange(3, 100, dtype=np.int64)
    causal = np.zeros((len(rows), 5), dtype=np.int8)
    availability = np.full_like(causal, -1, dtype=np.int64)

    def state(m):
        return {"state": m[0].weight.detach().numpy().tobytes(),
                "modes": {n: module.training for n, module in m.named_modules()},
                "grad_none": all(p.grad is None for p in m.parameters())}

    receipt = {"proof": {"model_state": state(model)["state"]}, "outside": {"fixture": "fixed"},
               "checkpoint": {"sha256": "0" * 64}}
    old = SimpleNamespace(_state=state, _outside=lambda m: receipt["outside"],
                          _publish_direction_path_npz=archive._publish_direction_path_npz)
    monkeypatch.setattr(capture.price, "_old", lambda: old)

    def forward(m, binding, features, n, counts):
        assert torch.is_inference_mode_enabled() and not any(x.training for x in m.modules())
        assert binding == {"original_normalization": "frozen"}
        counts["provider_packet_gathers"] += 1
        counts["NN_forwards"] += 1
        counts["forward_rows"] += n
        rows = torch.from_numpy(features["fixture"]).float()[:, None]
        return {**{k: rows.expand(n, 5) for k in capture.STATE_KEYS},
                **{k: rows.expand(n, 288) for k in capture.price.PRICE_KEYS}}

    monkeypatch.setattr(capture.price, "_price_packet_forward", forward)
    return model, provider, receipt, {"issue_ns": provider.issue_ns[rows], "source_rows": rows}, causal, availability


def issue(candidate, root):
    model, provider, receipt, axes, causal, availability = candidate
    return capture.capture_month(model, provider, {"original_normalization": "frozen"}, receipt,
                                 output_root=root, axes=axes, past_state=causal,
                                 past_state_available_ns=availability)


@pytest.mark.parametrize("date, reason", [
    ("2025-12-01", "CANDIDATE_FIT"),
    ("2026-06-01", "REUSED_DEV"),
    ("2027-10-31T22:00", "ONE_UTC_MONTH"),
])
def test_rejects_wrong_period_before_gather(candidate, tmp_path, date, reason):
    _, provider, _, axes, _, _ = candidate
    provider.issue_ns += int(np.datetime64(date, "ns").astype(np.int64)) - provider.issue_ns[0]
    axes["issue_ns"] = provider.issue_ns[axes["source_rows"]]
    with pytest.raises(ValueError, match=reason):
        issue(candidate, tmp_path)
    assert provider.gathered == [] and not list(tmp_path.iterdir())


def test_seals_all_native_outputs_without_outcomes_and_keeps_tail_and_model(candidate, tmp_path):
    model, provider, _, axes, _, _ = candidate
    receipt = issue(candidate, tmp_path)
    assert receipt["counts"] == {"provider_packet_gathers": 2, "NN_forwards": 2, "forward_rows": 97}
    assert [len(batch) for batch in provider.gathered] == [96, 1]
    assert model.training and not model[1].training
    with np.load(receipt["forecast"]["arrays"]["path"], allow_pickle=False) as archived:
        np.testing.assert_array_equal(archived["issue_ns"], axes["issue_ns"])
        np.testing.assert_array_equal(archived["source_rows"], axes["source_rows"])
        np.testing.assert_array_equal(archived["side_logits"][:, 0], axes["source_rows"])
        assert all(archived[k].shape == (97, 288) for k in capture.price.PRICE_KEYS)


@pytest.mark.parametrize("fault", ("MATCHED_READY_INPUTS", "FROZEN_MODEL_IDENTITY", "CAUSAL_FORECAST_INPUTS"))
def test_rejects_unready_rows_wrong_checkpoint_and_future_state_before_gather(candidate, tmp_path, fault):
    _, provider, receipt, axes, states, availability = candidate
    if fault == "MATCHED_READY_INPUTS":
        provider.input_ready[axes["source_rows"][0]] = False
    elif fault == "FROZEN_MODEL_IDENTITY":
        receipt["proof"]["model_state"] = "wrong"
    else:
        states[0, 0] = 1
        availability[0, 0] = axes["issue_ns"][0] + capture.TICK_NS
    with pytest.raises(ValueError, match=fault):
        issue(candidate, tmp_path)
    assert provider.gathered == [] and not list(tmp_path.iterdir())
