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


class PriceToyBackbone(nn.Module):
    """SmallCPU route analogue; no native model, market payload or GPU."""
    def __init__(self):
        super().__init__()
        self._specialist_names=FAMILIES;self._mtf_specialist_names=FAMILIES
        self.specialist_proj=nn.ModuleDict({f:nn.Linear(3,2) for f in FAMILIES})
        self.mtf_feature_context_gate=nn.ModuleDict({t.lower()+'__'+f:nn.Linear(2,3) for f in FAMILIES for t in TFS})
        self.mtf_family_proj=nn.ModuleDict({f:nn.Linear(3,2) for f in FAMILIES})
        for name in ('specialist_out','cross_tf_out','family_tf_cooperation_out'):
            setattr(self,name,nn.Linear(2,2))
        for name,value in (('specialist_fusion_scale',.25),('multi_tf_scale',.5),('cross_family_fusion_scale',.25)):
            self.register_buffer(name,torch.tensor(value))

    def forward(self,**features):
        local=torch.stack([self.specialist_proj[f](features['seq_x']).mean(1) for f in FAMILIES],1)
        base=features['snap_x'][:,[0,2]]+.25*self.specialist_out(local.mean(1))
        tokens=[];fg=[]
        for tf in TFS:
            row=[];gates=[]
            for f in FAMILIES:
                gate=torch.sigmoid(self.mtf_feature_context_gate[tf.lower()+'__'+f](base))
                row.append(self.mtf_family_proj[f](features['seq_'+tf.lower()]*gate[:,None]).mean(1))
                gates.append(gate)
            tokens.append(torch.stack(row,1).mean(1));fg.append(torch.stack(gates,1))
        pool=torch.stack(tokens,1).mean(1)
        z=base+.5*self.cross_tf_out(pool)+.25*self.family_tf_cooperation_out(pool)
        n=len(z)
        return {'hidden':z,'specialist_gate':torch.softmax(local[...,0],dim=1),
            'tf_gate':torch.softmax(torch.stack(tokens,1)[...,0],dim=1),
            'family_tf_cooperation_gate':torch.full((n,40),1/40.),
            'family_tf_feature_gate':torch.stack(fg,1)}


class PriceToyModel(nn.Module):
    def __init__(self):
        super().__init__();self.backbone=PriceToyBackbone()
        self.readout=nn.ModuleDict({k:nn.Linear(2,288) for k in ('net_price_mean_bps','net_price_nonzero_logit','net_price_up_logit')})
        self.unused=nn.Parameter(torch.ones(1))
    def trainable_named_parameters(self):return tuple(self.named_parameters())
    def forward(self,**features):
        h=self.backbone(**features)['hidden']
        return {**{k:v(h) for k,v in self.readout.items()},'auxiliary_scalar':h.square().mean()}


def price_supplied(monkeypatch):
    from gx1.audit import native_m5_price_fact_study_v1 as price
    from gx1.contracts import native_m5_price_fact_objective_v1 as objective
    from gx1.contracts import native_m5_low_adverse_gradient_diagnosis_v1 as execution
    model=PriceToyModel()
    raw=torch.arange(96*2*3,dtype=torch.float32).reshape(96,2,3)/1000
    features={'seq_x':raw,'snap_x':raw[:,-1].clone(),'ctx_cont':raw[:,-1,[0,2]],'ctx_cat':torch.zeros(96,1,dtype=torch.int64)}
    features.update({'seq_'+tf.lower():raw.clone() for tf in TFS})
    issue=np.arange(96,dtype=np.int64)*300_000_000_000+1_609_459_200_000_000_000
    y=np.tile(np.linspace(-1,1,96)[:,None],(1,288));known=np.ones((96,288),bool)
    y[0,0]=np.nan;known[0,0]=False;y[1,0]=0
    truth={'issue_ns':issue,'source_rows':np.arange(96,dtype=np.int64),'issue_close_price':np.full(96,1800.),
        'net_change_bps':y,'net_price_known':known}
    stats={'RMS_bps_float64':[1.]*288,'mean_bps_float64':[0.]*288,'factory_mean_bps_float32':[0.]*288,
        'factory_logits_float32':{'net_price_nonzero_logit':[0.]*288,'net_price_up_logit':[0.]*288},
        'prior_probability_float64':{'net_price_nonzero_logit':[.5]*288,'net_price_up_logit':[.5]*288}}
    ctx={'rows':execution.PRICE_TRAIN_ROWS,'price_truth':truth,'price_statistics':stats,
        'target':{'issue_ns':issue,'source_rows':truth['source_rows']},'task':{'fit_cutoff_ns':1_767_225_600_000_000_000}}
    layout={'families':list(FAMILIES),'timeframes':list(TFS)}
    monkeypatch.setattr(owner,'_layout',lambda ctx:layout)
    def forward(m,ctx,take,counts):
        counts['provider_packet_gathers']+=1;counts['NN_forwards']+=1;counts['forward_rows']+=len(take)
        return m(**{k:v[take] for k,v in features.items()})
    def components(out,ctx,take):
        p=objective.price_fact_loss_sums(model_output={k:out[k] for k in objective.PRICE_FACT_OUTPUT_KEYS},
            price_truth={k:v[take] for k,v in truth.items()},fit_rms_bps=torch.ones(288,dtype=torch.float64),
            fold_upper_ns=ctx['task']['fit_cutoff_ns'])
        scale=(ctx['rows']/96)/execution.PRICE_GLOBAL_M;aux=out['auxiliary_scalar'].to(torch.float64)
        return {'loss':scale*(p['numerator']+aux),'frozen_TRAIN_M':execution.PRICE_GLOBAL_M,
            'price_MSE_sum':p['price_MSE_sum'],'price_ternary_NLL_sum':p['price_ternary_NLL_sum'],
            'base_full_day_sum':aux,'observed_denominator':p['observed_denominator']+1}
    monkeypatch.setattr(price,'_price_forward',forward);monkeypatch.setattr(price,'_price_components',components)
    counts=dict.fromkeys(('provider_packet_gathers','NN_forwards','forward_rows','autograd_grad_calls','panel_price_score_calls'),0)
    actual=torch.autograd.grad
    def tracked(*args,**kwargs):counts['autograd_grad_calls']+=1;return actual(*args,**kwargs)
    monkeypatch.setattr(torch.autograd,'grad',tracked)
    return model,ctx,counts,features


def test_price_three_component_VJPs_cover_all8x5_routes_preserve_RNG_and_unknown(monkeypatch):
    model,ctx,counts,features=price_supplied(monkeypatch)
    before={n:p.detach().clone() for n,p in model.named_parameters()};rng=torch.get_rng_state().clone()
    from gx1.contracts import native_m5_low_adverse_gradient_diagnosis_v1 as execution
    result=owner.price_audit_panel(model,ctx,{},execution.price_panels()[0],counts)
    assert counts=={'provider_packet_gathers':1,'NN_forwards':1,'forward_rows':96,'autograd_grad_calls':3,'panel_price_score_calls':1}
    assert len(result['routes'])==88 and len(result['actual_gates'])==4 and len(result['residual_activations'])==3
    assert len(result['actual_gates']['specialist_gate']['by_family'])==8
    assert len(result['actual_gates']['family_tf_cooperation_gate']['by_timeframe_family'])==5
    assert 'effective_feature_gate' in result['routes']['gate.M5.family0']
    assert torch.equal(rng,torch.get_rng_state()) and model.training
    assert all(p.grad is None and torch.equal(p,before[n]) for n,p in model.named_parameters())
    assert all(v.grad is None and not v.requires_grad for v in features.values())
    assert result['price_scores']['per_lead'][0]['known_count']==95
    assert result['price_scores']['factory_reference_is_new_NN_INITIAL'] is False
    assert result['additive_gradient_closure']['native_VJP_error_bound_qualified'] is False
    assert result['contact_or_gate_weight_is_not_predictive_feature_importance'] is True


def test_price_AUC_ties_and_single_class_are_reported_without_default():
    assert owner._price_auc([True,False],[1.,1.])==.5
    assert owner._price_auc([True,False],[2.,1.])==1
    assert owner._price_auc([True,True],[2.,1.]) is None


def test_price_exact_forecast_ties_remain_UNRESOLVED(monkeypatch):
    model,ctx,counts,features=price_supplied(monkeypatch)
    out={'net_price_mean_bps':torch.zeros(96,288),'net_price_nonzero_logit':torch.full((96,288),1000.),
        'net_price_up_logit':torch.zeros(96,288)}
    report=owner.price_panel_scores(out,ctx,np.arange(96,dtype=np.int64))
    cell=report['per_lead'][0]['references']['model']
    assert cell['predicted_DOWN_ZERO_UP_UNRESOLVED']==[0,0,0,95]
    assert cell['accuracy']==0
