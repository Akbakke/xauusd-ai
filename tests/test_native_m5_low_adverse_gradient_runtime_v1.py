"""Small synthetic one-forward/VJP/mask/alias accounting; no native payload or GPU."""
import copy
from contextlib import nullcontext
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn

from gx1.audit import native_m5_low_adverse_gradient_runtime_v1 as owner
from gx1.models.native_m5_low_adverse_mean_v1 import decode_latents

FAMILIES = tuple("family" + str(i) for i in range(8))
TFS = ("M5", "M15", "H1", "H4", "D1")


class SmallModel(nn.Module):
    def __init__(self, route_mode="normal"):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.specialist_proj = nn.ModuleDict({f: nn.Linear(3, 2) for f in FAMILIES})
        self.backbone.mtf_feature_context_gate = nn.ModuleDict({t.lower()+"__"+f: nn.Linear(2, 3) for f in FAMILIES for t in TFS})
        self.backbone.mtf_family_proj = nn.ModuleDict({f: nn.Linear(3, 2) for f in FAMILIES})
        self.category = nn.Embedding(5, 2)
        self.session = nn.Embedding(4, 2)
        self.readout = nn.Linear(2, 7)
        self.unused = nn.Parameter(torch.ones(1))
        self.register_buffer("m5_low_adverse_fit_rms_atr", torch.ones(7, dtype=torch.float64))
        self.route_mode, self.forward_calls = route_mode, 0
        with torch.no_grad():
            for p in self.parameters():
                p.fill_(.03)
            self.readout.bias.fill_(.25)

    def trainable_named_parameters(self):
        return tuple(self.named_parameters())

    @staticmethod
    def numeric(value):
        return value * torch.tensor([1., 0., 1.])

    def forward(self, **features):
        self.forward_calls += 1
        local = []
        for f in FAMILIES:
            h = self.backbone.specialist_proj[f](self.numeric(features["seq_x"])).mean(1)
            if f == FAMILIES[0] and self.route_mode == "missing":
                continue
            local.append(h * (0 if f == FAMILIES[0] and self.route_mode == "zero" else 1))
        base = sum(local) + self.numeric(features["snap_x"])[:, [0, 2]] + features["ctx_cont"]
        base = base + self.category(features["seq_x"][:, -1, 1].long()) + self.session(features["ctx_cat"][:, 0])
        tokens = []
        for tf in TFS:
            raw = features["seq_" + tf.lower()]
            for f in FAMILIES:
                gate = torch.sigmoid(self.backbone.mtf_feature_context_gate[tf.lower()+"__"+f](base))
                token = self.backbone.mtf_family_proj[f](self.numeric(raw) * gate[:, None])
                tokens.append(token.mean(1) + self.category(raw[:, -1, 1].long()))
        z = self.readout(base + sum(tokens) / len(tokens))
        means = decode_latents(z)
        return {"m5_low_adverse_mean_atr": means, "m5_low_adverse_prediction_valid": torch.ones_like(means, dtype=torch.bool)}


def supplied(monkeypatch, *, route_mode="normal", mixed=False):
    model = SmallModel(route_mode)
    raw = torch.tensor([.2, 2., 1.]).view(1, 1, 3).expand(96, 2, 3).clone()
    raw[0, 0, 0], raw[0, 0, 2] = 0, 0
    features = {"seq_x": raw, "snap_x": raw[:, -1].clone(),
                "ctx_cont": raw[:, -1, [0, 2]].clone(), "ctx_cat": torch.zeros(96, 1, dtype=torch.int64)}
    features.update({"seq_" + tf.lower(): raw.clone() for tf in TFS})
    def surface(names, rows, categorical=False):
        cat = {"session_id": [0, 1, 2, 3]} if categorical else ({"state": [0, 1, 2, 3, 4]} if "state" in names else {})
        return {"field_names": names, "rows": rows, "dtype": "int64" if categorical else "float32",
            "family_indices": {f: (list(range(len(names))) if f == FAMILIES[0] else []) for f in FAMILIES},
            "mask_pairs": [[0, names.index("observed")]] if "observed" in names else [],
            "preserved_mask_indices": [names.index("observed")] if "observed" in names else [],
            "preserved_constant_indices": [], "categorical_domains": cat,
            "binary_indices": [names.index("observed")] if "observed" in names else []}
    surfaces = {"seq_x": surface(["x", "state", "observed"], 2),
                "snap_x": surface(["x", "state", "observed"], None),
                "ctx_cont": surface(["x", "observed"], None),
                "ctx_cat": surface(["session_id"], None, True)}
    surfaces.update({"seq_" + tf.lower(): surface(["x", "state", "observed"], 2) for tf in TFS})
    layout = {"contract_sha256": "a"*64, "families": list(FAMILIES), "timeframes": list(TFS), "surfaces": surfaces,
              "aliases": [{"signal_index": 0, "ctx_cont_index": 0}, {"signal_index": 2, "ctx_cont_index": 1}]}
    norms = {"signal": {"scale_source": ["raw_iqr", "categorical_embedding_identity", "semantic_binary_identity"]},
             "ctx_cont": {"scale_source": ["raw_iqr", "semantic_binary_identity"]}}
    norms.update({"mtf_"+tf.lower(): copy.deepcopy(norms["signal"]) for tf in TFS})
    target = {"issue_ns": np.arange(96, dtype=np.int64), "source_rows": np.arange(96, dtype=np.int64),
              "target_atr": np.tile(np.array([.1, .3, .02, .2, .4, .03, .3], np.float64), (96, 1)),
              "target_mask": np.ones((96, 7), dtype=bool)}
    if mixed:
        target["target_mask"][0, 0] = False
        target["target_mask"][1, 1:] = False
        target["target_atr"][~target["target_mask"]] = np.nan
    panel = {"population": "FIT", "mode": "eval", "axis_positions": {"start": 0, "stop": 96},
             "FIT_rows": 96, "FIT_known_counts": target["target_mask"].sum(0).tolist()}
    plan = {"metadata": {"gradient_panel": panel, "panel_known_counts": target["target_mask"].sum(0).tolist(),
             "panel_issue_ns_sha256": owner._digest(target["issue_ns"]),
             "panel_source_rows_sha256": owner._digest(target["source_rows"])}}
    ctx = {"rows": 96, "normalization": {"surfaces": norms}}
    calls = {"packet": 0}
    def packet(context, take):
        calls["packet"] += 1
        assert np.array_equal(take, np.arange(96))
        return {"features": features, "truth": {}}
    monkeypatch.setattr(owner, "_packet", packet)
    monkeypatch.setattr(owner, "_layout", lambda context: layout)
    monkeypatch.setattr(owner, "_forward_scope", lambda device: nullcontext())
    counts = dict.fromkeys(("provider_packet_gathers", "NN_forwards", "forward_rows", "autograd_grad_calls"), 0)
    real_grad = torch.autograd.grad
    def tracked_grad(*args, **kwargs):
        counts["autograd_grad_calls"] += 1
        return real_grad(*args, **kwargs)
    monkeypatch.setattr(torch.autograd, "grad", tracked_grad)
    return model, ctx, target, plan, counts, calls, features


def test_import_has_no_torch_or_model_side_effect():
    result = subprocess.run([sys.executable, "-c",
        "import sys; from gx1.audit import native_m5_low_adverse_gradient_runtime_v1; assert 'torch' not in sys.modules"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("mixed", [False, True])
def test_one_forward_six_vjps_and_exact_mask_category_alias_accounting(monkeypatch, mixed):
    model, ctx, target, plan, counts, calls, features = supplied(monkeypatch, mixed=mixed)
    model.train(True)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    rng = torch.get_rng_state().clone()
    result = owner.audit(model, ctx, target, plan, counts)
    assert counts == {"provider_packet_gathers": 1, "NN_forwards": 1, "forward_rows": 96, "autograd_grad_calls": 6}
    assert calls["packet"] == model.forward_calls == 1
    assert torch.equal(rng, torch.get_rng_state()) and model.training
    assert all(torch.equal(p, before[name]) and p.grad is None for name, p in model.named_parameters())
    assert all(value.grad is None and not value.requires_grad for value in features.values())
    assert result["parameter_gradients"]["canonical"]["disconnected_tensors"] >= 1
    assert len(result["routes"]["canonical"]) == 88
    assert all(len(v) == 88 for v in result["routes"].values())
    assert all(v["unknown_actual_gradient_exact_zero"] and v["unknown_analytic_gradient_exact_zero"]
               for v in result["prediction_adjoint_oracle"].values())
    assert "PASS" not in result["parameter_gradient_closure"]
    assert result["alias_binding"]["no_alias_cotangents_summed"]
    f = result["input_fields"]["canonical"]["seq_x"]["fields"]
    assert f[1]["role"] == "nominal_category" and f[1]["nonzero_cells"] == 0
    assert f[0]["observed_value_cells"] == 191 and f[0]["packet_cells"] == 192
    assert f[2]["role"] == "observation_mask"
    assert result["integer_categories"]["ctx_cat"]["numeric_derivative_defined"] is False
    assert len(result["parameter_comparisons"]) == 15


@pytest.mark.parametrize("mode,observed,connected", [("zero", True, True), ("missing", False, None)])
def test_route_connected_zero_is_distinct_from_unobserved_hook(monkeypatch, mode, observed, connected):
    model, ctx, target, plan, counts, _, _ = supplied(monkeypatch, route_mode=mode)
    result = owner.audit(model, ctx, target, plan, counts)
    route = result["routes"]["canonical"]["local."+FAMILIES[0]]
    assert route["hook_observed"] is observed and route["autograd_connected"] is connected
    assert route["nonzero_cells"] == (0 if observed else None)
    closure = result["route_gradient_closure"]["local."+FAMILIES[0]]
    comparison = result["route_comparisons"]["local."+FAMILIES[0]]["canonical__terminal"]
    assert closure["hook_missing_is_not_a_measured_zero"]
    assert comparison["both_disconnected_tensors"] == (0 if observed else 1)
    assert comparison["cosine"] is None
    assert closure["native_VJP_error_bound_qualified"] is False


def test_wrong_panel_axis_hash_stops_before_packet_or_forward(monkeypatch):
    model, ctx, target, plan, counts, calls, _ = supplied(monkeypatch)
    plan["metadata"]["panel_issue_ns_sha256"] = "0"*64
    with pytest.raises(ValueError, match="PANEL_AXES_AND_MASK_COUNTS"):
        owner.audit(model, ctx, target, plan, counts)
    assert calls["packet"] == model.forward_calls == 0
    assert all(v == 0 for v in counts.values())


def test_alias_mismatch_is_not_reported_as_independent_value(monkeypatch):
    model, ctx, target, plan, counts, _, features = supplied(monkeypatch)
    features["snap_x"][0, 0] += .1
    with pytest.raises(ValueError, match="EXACT_PACKET_SNAPSHOT_ALIASES"):
        owner.audit(model, ctx, target, plan, counts)
    assert model.forward_calls == 0 and counts["autograd_grad_calls"] == 0


def test_cpu_shared_storage_mutation_cannot_satisfy_packet_nonmutation(monkeypatch):
    model, ctx, target, plan, counts, _, features = supplied(monkeypatch)
    def mutate(module, args, kwargs):
        with torch.no_grad():
            kwargs["seq_x"][0, 0, 0] += .125
    handle = model.register_forward_pre_hook(mutate, with_kwargs=True)
    try:
        with pytest.raises(ValueError, match="PACKET_VALUE_BYTES_UNCHANGED"):
            owner.audit(model, ctx, target, plan, counts)
    finally:
        handle.remove()
    assert features["seq_x"][0, 0, 0] == .125
    assert counts["NN_forwards"] == 1 and counts["autograd_grad_calls"] == 6


def test_same_forward_reports_signed_route_opposition_and_measured_closure(monkeypatch):
    model, ctx, target, plan, counts, _, _ = supplied(monkeypatch)
    # A declared synthetic negative terminal residual opposes the positive
    # lower-MAE residual through the same positive-weight representation.
    target["target_atr"][:, 0] = 100.
    result = owner.audit(model, ctx, target, plan, counts)
    assert counts["NN_forwards"] == 1 and counts["autograd_grad_calls"] == 6
    assert len(result["route_comparisons"]) == len(result["route_gradient_closure"]) == 88
    comparison = result["route_comparisons"]["local."+FAMILIES[0]]["terminal__lower"]
    assert comparison["dot"] < 0 and comparison["cosine"] < 0
    assert comparison["both_connected_tensors"] == 1
    closure = result["route_gradient_closure"]["local."+FAMILIES[0]]
    assert closure["actual_L2"] > 0 and closure["native_VJP_error_bound_qualified"] is False
    assert result["route_gradient_storage"]["retained_gradient_bytes"] > 0
    assert result["route_gradient_storage"]["total_host_peak_measured_by_this_runtime"] is False
