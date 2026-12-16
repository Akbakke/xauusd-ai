import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_price_fact_pairwise_up_worker_v1 as work


@pytest.fixture
def train_case(monkeypatch):
    rows = 96 + 22
    monkeypatch.setattr(work, "ROWS", rows)
    monkeypatch.setattr(work, "PACKETS", 2)
    issue = work.TRAIN_LOWER_NS + np.arange(rows, dtype=np.int64) * work.targets.TICK_NS
    source = 1000 + np.arange(rows, dtype=np.int64)
    axes = {"issue_ns": issue, "source_rows": source}
    hidden = np.zeros((rows, work.HIDDEN_WIDTH), dtype=np.float32)
    hidden[:6, 0] = [1, 5, 2, 3, 4, 4]
    hidden[96:, 0] = 0.25
    net = np.full((rows, work.WIDTH), np.nan)
    net[:6, 0] = [1.0, -1.0, 1.0, 0.0, np.nan, 1.0]
    net[96:, 0] = 1.0
    net[[0, 1, 96, 97], -1] = [-1.0, 1.0, -1.0, 1.0]
    net[:, 1] = 8.0  # Unregistered +10m entries never reach a head.
    known = np.isfinite(net)
    sci = np.arange(rows * 5, dtype=np.float32).reshape(rows, 5) / 100.0
    arrays = {
        "train_hidden": {**axes, "hidden": hidden},
        "train_truth": {**axes, "net_change_bps": net, "net_price_known": known, "issue_close_price": np.ones(rows)},
        "sci005_forecast": {**axes, work.SCI005_ARM: sci, work.replay.ARMS[1]: sci + 1.0},
    }
    initial = (torch.zeros((len(work.LEAD_MINUTES), work.HIDDEN_WIDTH)), torch.zeros(len(work.LEAD_MINUTES)))
    guard = {"enabled": True, "active_inputs": [], "physical_payload_opens": {}, "denied_attempts": 0}
    refs = {key: {"path": "/synthetic/" + key + (".pt" if key == "initial_checkpoint" else ".npz"),
                  "sha256": "1" * 64} for key in work.INPUT_KEYS}
    fields = {key: {"path": "/synthetic/" + key + ".json", "sha256": "2" * 64}
              for key in (*work.INITIAL_REFS, "archived_train")}

    def headers(values):
        return {key: {"shape": list(value.shape), "dtype": value.dtype.str, "sha256": work.digest(value)}
                for key, value in values.items()}

    counts = np.column_stack([(net < 0).sum(axis=0), (net == 0).sum(axis=0), (net > 0).sum(axis=0)])
    metadata = {**fields, **{key + "_headers": headers(arrays[key]) for key in arrays},
                "fit_statistics": work.targets._seal({
                    "rows": rows, "nominal_batch_rows": 96, "fit_cutoff_ns": work.TRAIN_UPPER_NS,
                    "TEST_rows": 0, "SCORE_statistics": False, "training_admitted": False,
                    "global_TRAIN_M": 900_000, "known_counts": known.sum(axis=0).tolist(),
                    "class_counts_down_zero_up": counts.tolist(),
                    **{key + "_sha256": work.digest(value) for key, value in axes.items()},
                })}
    opens = []

    def opened(ref, keys=None):
        role = next(key for key, value in refs.items() if value == ref)
        assert guard["active_inputs"] == [ref["path"]]
        assert ref["path"] not in guard["physical_payload_opens"]
        guard["physical_payload_opens"][ref["path"]] = 1
        opens.append((role, keys))
        return role

    def decode(ref, expected_headers, keys):
        role = opened(ref, keys)
        assert expected_headers == metadata[role + "_headers"]
        return {key: arrays[role][key] for key in keys}

    def read_initial(ref, seal, stats):
        assert seal == {"synthetic_initial": True} and stats == metadata["fit_statistics"]
        assert opened(ref) == "initial_checkpoint"
        return initial

    monkeypatch.setattr(work.host, "typed", lambda ref: Path(ref["path"]))
    monkeypatch.setattr(work, "_prepare_initial", lambda *_: {"synthetic_initial": True})
    monkeypatch.setattr(work, "_initial_tensors", read_initial)
    monkeypatch.setattr(work, "decode_selected", decode)
    return refs, metadata, guard, arrays, opens


def test_true_compact_fit_uses_batch_tail_and_only_pinned_train_roles(train_case, monkeypatch):
    refs, metadata, guard, arrays, opens = train_case
    call = work.math.step
    batches = []

    def count(head, optimizer, hidden, net, known, **kwargs):
        batches.append((len(hidden), kwargs["candidate"], kwargs["expected_update"]))
        assert net.shape == known.shape == (len(hidden), 5)
        assert kwargs["fit_rows"] == 118 and kwargs["train_m"] == 900_000
        return call(head, optimizer, hidden, net, known, **kwargs)

    monkeypatch.setattr(work.math, "step", count)
    packet, truth, frozen, measured = work.fit(refs, metadata, guard)
    assert opens == [("initial_checkpoint", None), ("train_hidden", (*work.AXES, "hidden")),
                     ("train_truth", (*work.AXES, *work.TRUTH)), ("sci005_forecast", (*work.AXES, work.SCI005_ARM))]
    assert batches == [(96, False, True), (96, True, True), (22, False, True), (22, True, True)]
    assert guard["active_inputs"] == []
    assert set(packet) == {*work.AXES, "ordinary", "pairwise", "sci005"}
    assert np.array_equal(packet["sci005"], arrays["sci005_forecast"][work.SCI005_ARM])
    assert np.array_equal(truth["net_change_bps"], arrays["train_truth"]["net_change_bps"][:, work.LEAD_COLUMNS],
                          equal_nan=True)
    assert all(not value.flags.writeable for value in (*packet.values(), *truth.values()))
    assert measured["optimizer_updates"] == {"ordinary": 2, "pairwise": 2}
    assert measured["known_nonzero_by_lead"] == [26, 0, 0, 0, 4]
    assert measured["mixed_batches_by_lead"] == [1, 0, 0, 0, 2]
    assert measured["within_batch_pairs_by_lead"] == [3, 0, 0, 0, 2]
    assert not np.array_equal(packet["ordinary"][:, 0], packet["pairwise"][:, 0])
    assert np.array_equal(packet["ordinary"][:, 1:4], packet["pairwise"][:, 1:4])
    assert measured["initial_sha256"] == frozen["initial_sha256"] and measured["cpu_rng_preserved"] is True
    assert all(state[parameter]["step"] == 2 for state in frozen["arms"].values() for parameter in ("weight", "bias"))
    json.dumps(frozen, allow_nan=False)


@pytest.mark.parametrize("mismatch", ["role", "axis_header"])
def test_preflight_failures_open_no_payload(train_case, mismatch):
    refs, metadata, guard, _, opens = train_case
    if mismatch == "role":
        refs["june_truth"] = refs.pop("train_truth")
    else:
        metadata["train_truth_headers"]["source_rows"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="INPUT_ROLES|EXACT_TRAIN_AXES_HEADERS_AND_SCHEDULE"):
        work.fit(refs, metadata, guard)
    assert opens == [] and guard["physical_payload_opens"] == {}


def test_reject_mismatched_actual_truth_axis_before_reference_or_optimizer(train_case, monkeypatch):
    refs, metadata, guard, arrays, opens = train_case
    arrays["train_truth"]["source_rows"] = arrays["train_truth"]["source_rows"] + 1
    monkeypatch.setattr(work.math, "build_optimizer", lambda *_: pytest.fail("optimizer opened after axis mismatch"))
    with pytest.raises(ValueError, match="MATCHED_TRUTH_AXES"):
        work.fit(refs, metadata, guard)
    assert [role for role, _ in opens] == ["initial_checkpoint", "train_hidden", "train_truth"]
    assert guard["active_inputs"] == []


def test_initial_checkpoint_extracts_actual_compact_rows_and_rejects_changed_state(monkeypatch):
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core

    ref = {"path": "/synthetic/INITIAL.pt", "sha256": "4" * 64}
    prefix = "readout.price_fact_heads." + work.UP + "."
    bias = torch.arange(work.WIDTH, dtype=torch.float32) / 100
    model = {prefix + "weight": torch.zeros(work.WIDTH, work.HIDDEN_WIDTH), prefix + "bias": bias}
    rng = torch.zeros(3, dtype=torch.uint8)
    modes = {"readout.price_fact_heads": False}
    factory = {"model_contract": {"fixture": "native factory"}, "optimizer_parameter_names": list(model),
               "factory_state": {"state": core.state_sha(model), "full_RNG": core.state_sha(rng), "modes": modes}}
    seal = {"plan": {"fixture": "own INITIAL"}, "process": {"fixture": "stopped"}, "factory": factory}
    checkpoint = {
        "schema_version": work.execution.SCHEMA + "_factory_checkpoint", "plan": seal["plan"],
        "model_function": work.execution.MODEL_FUNCTION, "model_contract": factory["model_contract"],
        "model_state": model, "rng_state": rng, "named_modes": modes,
        "optimizer_parameter_names": list(model), "optimizer_state": None, "scheduler_state": None,
        "optimizer_updates": 0, "authority": work.AUTHORITY, "forward_capture": seal,
    }
    stats = {"factory_logits_float32": {work.UP: bias.tolist()}}
    did = []

    def load(path, **kwargs):
        assert str(path) == ref["path"] and kwargs == {"map_location": "cpu", "weights_only": True}
        did.append("load")
        return checkpoint

    def stopped(process):
        assert process == seal["process"]
        did.append("stopped")

    def file_ref(path):
        assert str(path) == ref["path"]
        did.append("hash")
        return ref

    monkeypatch.setattr(core, "require_checkpoint_parent_stopped", stopped)
    monkeypatch.setattr(work.host, "typed", lambda ref: Path(ref["path"]))
    monkeypatch.setattr(work.host, "file_ref", file_ref)
    monkeypatch.setattr(torch, "load", load)
    weight, selected = work._initial_tensors(ref, seal, stats)
    assert did == ["stopped", "hash", "load", "hash"]
    assert tuple(weight.shape) == (5, 128) and torch.count_nonzero(weight) == 0
    assert torch.equal(selected, bias[list(work.LEAD_COLUMNS)])
    checkpoint["model_state"][prefix + "bias"] = -bias
    with pytest.raises(ValueError, match="AUTHENTICATED_NATIVE_INITIAL_STATE"):
        work._initial_tensors(ref, seal, stats)
