"""One past-only reconstruction control and own frozen-encoder supervised probe.

Pure model math: no IO, CLI, admission, augmentation or future-data adapter.
The caller authenticates actual native FIT/view/normalizer source joins and
physical checkpoint/cold-process provenance. Technical states never pretrain
scientific probes. This comparison changes both compute and architecture.
"""
from __future__ import annotations

import copy
import math
from pathlib import PurePosixPath

import numpy as np
import torch
from torch import nn

from gx1.models import native_m5_price_path_research_v1 as owner

SCHEMA = "gx1_native_m5_price_path_representation_v1"
VIEW_KEYS = {"sequence_f32", "static_cat_i64", "static_onehot_f32", "flat_f32",
             "contract_sha256", "normalization_sha256"}
POPULATION_KEYS = {"fold_id", "rows", "issue_ns_sha256", "source_rows_sha256",
                   "input_normalization_sha256", "view_contract_sha256", "original_FIT_certificate"}


def need(ok, reason):
    if not bool(ok):
        raise ValueError("PRICE_PATH_REPRESENTATION_" + reason)


def recipe():
    source = owner.recipe()
    value = {"schema_version": SCHEMA + "_recipe", "source_recipe_sha256": source["recipe_sha256"],
        "seed": owner.SEED, "batch_rows": owner.BATCH_ROWS, "self_supervised_passes": owner.PASSES,
        "frozen_probe_passes": owner.PASSES, "reference_TCN_passes": owner.PASSES,
        "optimizer": source["sequence_optimizer"], "gradient_clip_norm": source["gradient_clip_norm"],
        "encoder": {"TCN": copy.deepcopy(owner.TCN), "temporal_readout": "existing _sequence_readout",
                    "session_projection": "Linear(TCN32+genuine_session_onehot4,32)"},
        "decoder": "Linear(32,6264); weight and bias exactly zero at factory",
        "reconstruction_loss": "mean squared error on all genuine observed normalized flat coordinates; no masks or augmentation",
        "decoder_initial_scope": "explicit zero factory baseline, not the FIT-mean reconstruction optimum",
        "probe": "only own complete TRAIN encoder+sessionprojection transferred; fresh FIT-mean/prior supervised head; encoder frozen",
        "compute_comparison": "2 past-only passes +2 supervised head passes versus reference TCN2 passes",
        "architecture_difference": "additional Linear36-to32 bottleneck before frozen-probe head; reference TCN uses temporal32+session4 directly",
        "equal_compute_claim": False, "equal_architecture_claim": False,
        "causal_representation_effect_proven": False, "HPO": False, "score_driven_selection": False,
        "research_only": True, "forecast_authority": False}
    return {**value, "recipe_sha256": owner._sha(value)}


def contract(profile_binding=None):
    view = owner.contract(profile_binding)
    need(view["sequence_shape"][0] == 4 and view["static_encoded_width"] == 4 and view["flat_width"] == 6264, "EXACT_MATCHED_VIEW")
    value = {"schema_version": SCHEMA + "_contract", "view_contract": view, "recipe": recipe(),
        "unlabeled_inputs": "genuine normalized adapter view only; no future labels, truth masks, availability or timestamps",
        "population_authentication": "caller exact original own FIT certificate/provider source joins; this pure helper binds their hashes"}
    return {**value, "contract_sha256": owner._sha(value)}


def _population(binding, profile_binding):
    need(type(binding) is dict and set(binding) == POPULATION_KEYS and binding["fold_id"] in ("F1", "F2", "F3", "F4")
         and type(binding["rows"]) is int and binding["rows"] > 0, "EXACT_OWN_FIT_BINDING")
    for key in ("issue_ns_sha256", "source_rows_sha256", "input_normalization_sha256", "view_contract_sha256"):
        owner._digest(binding[key])
    c = contract(profile_binding)
    need(binding["view_contract_sha256"] == c["view_contract"]["contract_sha256"], "OWN_VIEW")
    reference = binding["original_FIT_certificate"]
    need(type(reference) is dict and set(reference) == {"path", "sha256"} and type(reference["path"]) is str,
         "ORIGINAL_FIT_CERTIFICATE")
    path = PurePosixPath(reference["path"])
    need(path.is_absolute() and str(path) == reference["path"] and ".." not in path.parts, "ORIGINAL_FIT_CERTIFICATE")
    owner._digest(reference["sha256"])
    return copy.deepcopy(binding), c["view_contract"]


def _fit_rows(binding, rows):
    need(isinstance(rows, np.ndarray) and rows.dtype == np.int64 and rows.ndim == 1
         and np.array_equal(rows, np.arange(binding["rows"], dtype=np.int64)), "COMPLETE_FIXED_FIT_ROWS")
    return rows


def _read(model, read_view, rows):
    need(callable(read_view), "VIEW_READER")
    value = read_view(rows)
    need(type(value) is dict and VIEW_KEYS <= set(value) <= VIEW_KEYS | {"coverage"}, "UNLABELED_VIEW_FIELDS_ONLY")
    owner._view(value, model.view_contract, model.normalization_sha256)
    need(0 < len(value["flat_f32"]) == len(rows) <= owner.BATCH_ROWS, "BOUNDED_GENUINE_BATCH")
    return value


class _Encoder(nn.Module):
    """Same owned TCN block math; declared extra session bottleneck."""
    def __init__(self, view):
        super().__init__(); width = owner.TCN["width"]
        self.proj = nn.Conv1d(view["sequence_shape"][1], width, 1)
        self.layers = nn.ModuleList([nn.Conv1d(width, width, owner.TCN["kernel"], dilation=d) for d in owner.TCN["dilations"]])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in self.layers])
        self.session_projection = nn.Linear(width + view["static_encoded_width"], width)

    def forward(self, sequence, static):
        z = self.proj(sequence.transpose(1, 2))
        for layer, norm in zip(self.layers, self.norms):
            y = layer(z)
            z = z[:, :, -y.shape[-1]:] + torch.nn.functional.gelu(norm(y.transpose(1, 2))).transpose(1, 2)
        return self.session_projection(torch.cat((owner._sequence_readout(z.transpose(1, 2)), static), dim=1))


class _Autoencoder(nn.Module):
    kind = "past_only_tcn_autoencoder"
    def __init__(self, view, population):
        super().__init__(); self.view_contract = copy.deepcopy(view); self.fit_population_binding = copy.deepcopy(population)
        self.normalization_sha256 = population["input_normalization_sha256"]
        self.encoder = _Encoder(view); self.decoder = nn.Linear(owner.TCN["width"], view["flat_width"])
        with torch.no_grad(): self.decoder.weight.zero_(); self.decoder.bias.zero_()

    def forward(self, sequence, static, flat):
        return {"reconstruction_flat": self.decoder(self.encoder(sequence, static))}


class _FrozenProbe(nn.Module):
    kind = "frozen_past_only_probe"
    def __init__(self, view, population, stats, pretraining):
        super().__init__(); self.view_contract = copy.deepcopy(view); self.fit_population_binding = copy.deepcopy(population)
        self.normalization_sha256 = population["input_normalization_sha256"]; self.stats = copy.deepcopy(owner._stats(stats))
        self.pretraining = copy.deepcopy(pretraining); self.encoder = _Encoder(view)
        for parameter in self.encoder.parameters(): parameter.requires_grad_(False)
        self.output = nn.Linear(owner.TCN["width"], len(stats["regression_names"]) + len(stats["event_names"]))
        self.regression_width = len(stats["regression_names"])
        values = [mean / unit for mean, unit in zip(stats["regression_mean"], stats["regression_RMS"])]
        values += [math.log(p)-math.log1p(-p) for p in stats["event_positive_probability"]]
        with torch.no_grad(): self.output.weight.zero_(); self.output.bias.copy_(torch.tensor(values, dtype=torch.float32))
        self.encoder.eval()

    def train(self, mode=True):
        super().train(mode); self.encoder.eval(); return self

    def forward(self, sequence, static, flat):
        with torch.no_grad(): latent = self.encoder(sequence, static)
        z = self.output(latent)
        return {"regression_units": z[:, :self.regression_width], "event_logits": z[:, self.regression_width:]}


def _device(device):
    need(str(torch.__version__) == owner.TORCH_VERSION and type(device) is str and device in ("cpu", "cuda"), "EXACT_TORCH_DEVICE")
    torch.manual_seed(owner.SEED)


def build_autoencoder(*, fit_population_binding, profile_binding=None, device):
    population, view = _population(fit_population_binding, profile_binding); _device(device)
    return _Autoencoder(view, population).to(device)


def optimizer(model):
    need(type(model) in (_Autoencoder, _FrozenProbe), "OWN_MODEL")
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4, weight_decay=1e-4,
                            betas=(.9, .999), eps=1e-8, amsgrad=False)


def _optimizer(model, actual):
    need(type(actual) is torch.optim.AdamW and len(actual.param_groups) == 1, "OWN_FIXED_OPTIMIZER")
    group = actual.param_groups[0]
    need(tuple(map(id, group["params"])) == tuple(id(p) for p in model.parameters() if p.requires_grad)
         and all(group[k] == v for k,v in {"lr":1e-4,"weight_decay":1e-4,"betas":(.9,.999),"eps":1e-8,"amsgrad":False}.items()),
         "OWN_FIXED_OPTIMIZER")


def _factory(model):
    value = {"kind": model.kind, "fit_population_binding": model.fit_population_binding,
        "model_sha256": owner.state_proof(model.state_dict()), "RNG_sha256": owner.state_proof(owner._rng()),
        "module_modes": {key:part.training for key,part in model.named_modules()}, "recipe_sha256": recipe()["recipe_sha256"]}
    if type(model) is _FrozenProbe:
        value.update(stats_sha256=model.stats["stats_sha256"], pretraining=model.pretraining)
    return {**value, "factory_sha256": owner._sha(value)}


def reconstruction_metrics(model, read_view, fit_rows):
    need(type(model) is _Autoencoder, "UNLABELED_AUTOENCODER_ONLY")
    rows = _fit_rows(model.fit_population_binding, fit_rows); was_training = model.training
    before = owner.state_proof(model.state_dict()); rng = owner.state_proof(owner._rng()); total = 0.; count = 0
    try:
        model.eval()
        with torch.no_grad():
            for start in range(0,len(rows),owner.BATCH_ROWS):
                take = rows[start:start+owner.BATCH_ROWS]; value = _read(model,read_view,take)
                tensors = owner._tensors(model,value); difference = model(*tensors)["reconstruction_flat"] - tensors[2]
                total += float(difference.double().square().sum()); count += difference.numel()
    finally: model.train(was_training)
    need(owner.state_proof(model.state_dict()) == before and owner.state_proof(owner._rng()) == rng, "RECONSTRUCTION_SCORE_NONMUTATION")
    return {"whole_FIT_rows":len(rows), "genuine_coordinates":count, "coordinate_weighted_MSE":total/count,
            "future_labels_used":False, "unknown_values_imputed":0}


def initial_autoencoder(model, read_view, fit_rows):
    need(type(model) is _Autoencoder and torch.count_nonzero(model.decoder.weight).item() == 0
         and torch.count_nonzero(model.decoder.bias).item() == 0, "ZERO_DECODER_FACTORY")
    factory = _factory(model); metrics = reconstruction_metrics(model,read_view,fit_rows)
    need(factory == _factory(model), "INITIAL_NONMUTATION")
    return {"role":"initial", "kind":model.kind, "factory":factory, "metrics":metrics,
            "full_FIT_rows":len(fit_rows), "optimizer_updates":0, "complete":True,
            "decoder_zero_is_FIT_mean_optimum_claim":False}


def _require_initial(model, initial, rows):
    need(type(initial) is dict and initial.get("complete") is True and initial.get("role") == "initial"
         and initial.get("kind") == model.kind and initial.get("optimizer_updates") == 0
         and initial.get("full_FIT_rows") == len(rows) and initial.get("factory") == _factory(model), "OWN_COMPLETED_INITIAL_FACTORY")


def _finish_step(model, actual, loss):
    need(bool(torch.isfinite(loss)), "FINITE_LOSS")
    loss.backward(); torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), recipe()["gradient_clip_norm"], error_if_nonfinite=True)
    actual.step(); actual.zero_grad(set_to_none=True)
    need(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "FINITE_UPDATED_STATE")
    return float(loss.detach())


def reconstruction_step(model, actual_optimizer, view):
    """Pure bounded step. Caller owns fresh INITIAL, schedule and process admission."""
    need(type(model) is _Autoencoder, "UNLABELED_AUTOENCODER_ONLY"); _optimizer(model,actual_optimizer)
    value = _read(model,lambda rows:view,np.arange(len(view.get("flat_f32", [])),dtype=np.int64))
    model.train(); actual_optimizer.zero_grad(set_to_none=True); tensors = owner._tensors(model,value)
    loss = (model(*tensors)["reconstruction_flat"]-tensors[2]).square().mean()
    return {"loss":_finish_step(model,actual_optimizer,loss), "rows":len(value["flat_f32"]),
            "flat_view_sha256":owner._array_sha(value["flat_f32"]), "optimizer_updates":1}


def _checkpoint(model, actual, *, cursor, curves, trajectory):
    _optimizer(model,actual)
    need(type(cursor) is int and cursor >= 0 and type(curves) is list and trajectory in ("technical","scientific"), "CHECKPOINT_CURSOR")
    if type(model) is _Autoencoder:
        for entry in curves:
            need(type(entry) is dict and set(entry) == {"updates","pass","metrics"}
                 and type(entry["updates"]) is int and type(entry["pass"]) is int
                 and type(entry["metrics"]) is dict
                 and set(entry["metrics"]) == {"whole_FIT_rows","genuine_coordinates","coordinate_weighted_MSE","future_labels_used","unknown_values_imputed"}
                 and entry["metrics"]["future_labels_used"] is False
                 and type(entry["metrics"]["whole_FIT_rows"]) is int
                 and entry["metrics"]["whole_FIT_rows"] == model.fit_population_binding["rows"]
                 and type(entry["metrics"]["genuine_coordinates"]) is int
                 and entry["metrics"]["genuine_coordinates"] == model.fit_population_binding["rows"]*model.view_contract["flat_width"]
                 and type(entry["metrics"]["coordinate_weighted_MSE"]) is float
                 and math.isfinite(entry["metrics"]["coordinate_weighted_MSE"])
                 and entry["metrics"]["coordinate_weighted_MSE"] >= 0
                 and type(entry["metrics"]["unknown_values_imputed"]) is int
                 and entry["metrics"]["unknown_values_imputed"] == 0, "UNLABELED_CURVE_FIELDS_ONLY")
    value = {"schema_version":SCHEMA+"_checkpoint", "kind":model.kind, "model":owner._cpu(model.state_dict()),
        "optimizer":owner._cpu(actual.state_dict()), "RNG":owner._rng(), "cursor":cursor, "curves":copy.deepcopy(curves),
        "trajectory":trajectory, "training":model.training, "view_contract":copy.deepcopy(model.view_contract),
        "fit_population_binding":copy.deepcopy(model.fit_population_binding), "recipe":recipe(),
        "optimizer_parameter_names":tuple(n for n,p in model.named_parameters() if p.requires_grad)}
    if type(model) is _FrozenProbe: value.update(stats=copy.deepcopy(model.stats),pretraining=copy.deepcopy(model.pretraining))
    return value


def checkpoint_autoencoder(model, actual_optimizer, *, cursor, curves, trajectory="technical"):
    need(type(model) is _Autoencoder,"UNLABELED_AUTOENCODER_ONLY")
    return _checkpoint(model,actual_optimizer,cursor=cursor,curves=curves,trajectory=trajectory)


def _restore(value, model):
    need(value["schema_version"] == SCHEMA+"_checkpoint" and value["kind"] == model.kind
         and value["recipe"] == recipe() and value["view_contract"] == model.view_contract
         and value["fit_population_binding"] == model.fit_population_binding, "EXACT_COLD_CONTRACT")
    model.load_state_dict(value["model"],strict=True); actual=optimizer(model); actual.load_state_dict(value["optimizer"])
    need(tuple(n for n,p in model.named_parameters() if p.requires_grad) == value["optimizer_parameter_names"], "EXACT_COLD_PARAMETERS")
    model.train(value["training"]); actual.zero_grad(set_to_none=True); owner._restore_rng(value["RNG"])
    restored=_checkpoint(model,actual,cursor=value["cursor"],curves=value["curves"],trajectory=value["trajectory"])
    need(owner.state_proof(restored) == owner.state_proof(value), "EXACT_COLD_STATE")
    return model,actual


def restore_autoencoder(value, *, fit_population_binding, profile_binding=None, device):
    return _restore(value,build_autoencoder(fit_population_binding=fit_population_binding,profile_binding=profile_binding,device=device))


def fit_autoencoder(read_view, fit_rows, *, fit_population_binding, profile_binding=None, device, initial_reference):
    """Fresh scientific two passes only. No technical state or future-data argument."""
    model=build_autoencoder(fit_population_binding=fit_population_binding,profile_binding=profile_binding,device=device)
    rows=_fit_rows(model.fit_population_binding,fit_rows); _require_initial(model,initial_reference,rows)
    actual=optimizer(model); baseline=reconstruction_metrics(model,read_view,rows)
    need(baseline == initial_reference["metrics"], "SAME_WHOLE_FIT_INITIAL")
    curves=[{"updates":0,"pass":0,"metrics":baseline}]; cursor=0
    for epoch in range(owner.PASSES):
        for start in range(0,len(rows),owner.BATCH_ROWS):
            take=rows[start:start+owner.BATCH_ROWS]; reconstruction_step(model,actual,_read(model,read_view,take)); cursor+=1
        curves.append({"updates":cursor,"pass":epoch+1,"metrics":reconstruction_metrics(model,read_view,rows)})
    saved=checkpoint_autoencoder(model,actual,cursor=cursor,curves=curves,trajectory="scientific")
    return {"model":model,"optimizer":actual,"checkpoint":saved,"checkpoint_proof":owner.state_proof(saved),
        "encoder_sha256":owner.state_proof(model.encoder.state_dict()), "fit_population_binding":copy.deepcopy(model.fit_population_binding),
        "curves":curves,"optimizer_updates":cursor,"complete_two_passes":True,"role":"scientific",
        "future_labels_used":False,"recipe":recipe(),"separate_process_cold_proven":False}


def _pretraining(value, reference, population, view):
    maximum=owner.PASSES*((population["rows"]+owner.BATCH_ROWS-1)//owner.BATCH_ROWS)
    need(type(reference) is dict and reference.get("role") == "scientific" and reference.get("complete_two_passes") is True
         and reference.get("fit_population_binding") == population
         and reference.get("checkpoint_proof") == owner.state_proof(value)
         and value["schema_version"] == SCHEMA+"_checkpoint" and value["kind"] == _Autoencoder.kind
         and value["trajectory"] == "scientific" and value["cursor"] == maximum
         and value["recipe"] == recipe() and value["fit_population_binding"] == population and value["view_contract"] == view
         and [entry["pass"] for entry in value["curves"]] == [0,1,2]
         and [entry["updates"] for entry in value["curves"]] == [0,maximum//owner.PASSES,maximum]
         and all(entry["metrics"]["whole_FIT_rows"] == population["rows"] for entry in value["curves"])
         and reference.get("optimizer_updates") == maximum and reference.get("future_labels_used") is False, "OWN_COMPLETE_SCIENTIFIC_PRETRAINING_ONLY")
    encoder={key[len("encoder."):]:tensor for key,tensor in value["model"].items() if key.startswith("encoder.")}
    need(reference.get("encoder_sha256") == owner.state_proof(encoder), "ONLY_OWN_ENCODER_TRANSFER")
    return encoder,{"checkpoint_proof":reference["checkpoint_proof"],"encoder_sha256":reference["encoder_sha256"],
                    "fit_population_binding":copy.deepcopy(population),"self_supervised_passes":owner.PASSES}


def build_frozen_probe(pretrained_checkpoint, *, own_complete_pretraining_reference, fit_population_binding,
                       stats, profile_binding=None, device):
    population,view=_population(fit_population_binding,profile_binding); stats=owner._stats(stats)
    need(stats["rows"] == population["rows"] and stats["identity"]["issue_ns_sha256"] == population["issue_ns_sha256"], "SAME_OWN_SUPERVISED_FIT")
    encoder,provenance=_pretraining(pretrained_checkpoint,own_complete_pretraining_reference,population,view)
    _device(device); model=_FrozenProbe(view,population,stats,provenance).to(device); model.encoder.load_state_dict(encoder,strict=True)
    need(owner.state_proof(model.encoder.state_dict()) == provenance["encoder_sha256"], "EXACT_ENCODER_TRANSFER")
    return model


def predict_frozen_probe(model, read_view, rows):
    need(type(model) is _FrozenProbe,"OWN_FROZEN_PROBE")
    return owner.predict_model(model,lambda take:_read(model,read_view,take),rows)


def initial_frozen_probe(model, read_view, targets, fit_rows):
    need(type(model) is _FrozenProbe and torch.count_nonzero(model.output.weight).item() == 0,"FRESH_SUPERVISED_HEAD")
    rows=_fit_rows(model.fit_population_binding,fit_rows); stats=owner.fit_stats(targets,rows,cutoff_ns=model.stats["cutoff_ns"])
    need(stats == model.stats,"EXACT_SUPERVISED_TARGETS")
    factory=_factory(model); prediction=predict_frozen_probe(model,read_view,rows)
    metrics=owner.score_predictions(prediction,targets,rows,stats)
    need(factory == _factory(model),"PROBE_INITIAL_NONMUTATION")
    return {"role":"initial","kind":model.kind,"factory":factory,"metrics":metrics,
            "full_FIT_rows":len(rows),"optimizer_updates":0,"complete":True}


def supervised_step(model, actual_optimizer, view, targets, rows):
    need(type(model) is _FrozenProbe,"OWN_FROZEN_PROBE"); _optimizer(model,actual_optimizer)
    need(isinstance(rows,np.ndarray) and rows.dtype == np.int64 and rows.ndim == 1 and 0 < len(rows) <= owner.BATCH_ROWS
         and rows.min() >= 0 and rows.max() < model.fit_population_binding["rows"] and len(np.unique(rows)) == len(rows),"SUPERVISED_ROWS")
    for group in ("regression","event"):
        mask=targets[group+"_mask"][rows]
        need(np.all(targets[group+"_available_ns"][rows][mask] < model.stats["cutoff_ns"]),"STRICT_SUPERVISED_MATURITY")
    value=_read(model,lambda take:view,rows); frozen=owner.state_proof(model.encoder.state_dict())
    model.train(); actual_optimizer.zero_grad(set_to_none=True)
    loss,_=owner.masked_loss(model(*owner._tensors(model,value)),targets,rows,model.stats)
    report={"loss":_finish_step(model,actual_optimizer,loss),"rows":len(rows),"optimizer_updates":1}
    need(owner.state_proof(model.encoder.state_dict()) == frozen
         and all(p.grad is None and not p.requires_grad for p in model.encoder.parameters()),"ENCODER_FROZEN")
    return report


def checkpoint_frozen_probe(model, actual_optimizer, *, cursor, curves, trajectory="technical"):
    need(type(model) is _FrozenProbe,"OWN_FROZEN_PROBE")
    return _checkpoint(model,actual_optimizer,cursor=cursor,curves=curves,trajectory=trajectory)


def restore_frozen_probe(value, *, fit_population_binding, stats, profile_binding=None, device):
    population,view=_population(fit_population_binding,profile_binding); stats=owner._stats(stats)
    need(value["stats"] == stats and value["pretraining"]["fit_population_binding"] == population,"EXACT_PROBE_COLD_SOURCE")
    _device(device); model=_FrozenProbe(view,population,stats,value["pretraining"]).to(device)
    model,actual=_restore(value,model)
    need(owner.state_proof(model.encoder.state_dict()) == model.pretraining["encoder_sha256"],"COLD_FROZEN_ENCODER")
    return model,actual


def fit_frozen_probe(read_view, targets, fit_rows, *, pretrained_checkpoint, own_complete_pretraining_reference,
                     fit_population_binding, cutoff_ns, profile_binding=None, device, initial_reference):
    """Fresh head, exactly two passes, fixed FIT curves. No technical/head transfer."""
    rows=_fit_rows(fit_population_binding,fit_rows); stats=owner.fit_stats(targets,rows,cutoff_ns=cutoff_ns)
    model=build_frozen_probe(pretrained_checkpoint,own_complete_pretraining_reference=own_complete_pretraining_reference,
        fit_population_binding=fit_population_binding,stats=stats,profile_binding=profile_binding,device=device)
    _require_initial(model,initial_reference,rows); actual=optimizer(model); frozen=owner.state_proof(model.encoder.state_dict())
    baseline=owner.score_predictions(predict_frozen_probe(model,read_view,rows),targets,rows,stats)
    need(baseline == initial_reference["metrics"],"SAME_WHOLE_FIT_PROBE_INITIAL")
    curves=[{"updates":0,"pass":0,"metrics":baseline}]; cursor=0
    for epoch in range(owner.PASSES):
        for start in range(0,len(rows),owner.BATCH_ROWS):
            take=rows[start:start+owner.BATCH_ROWS]; supervised_step(model,actual,_read(model,read_view,take),targets,take); cursor+=1
        curves.append({"updates":cursor,"pass":epoch+1,"metrics":owner.score_predictions(predict_frozen_probe(model,read_view,rows),targets,rows,stats)})
    need(owner.state_proof(model.encoder.state_dict()) == frozen,"FINAL_FROZEN_ENCODER")
    saved=checkpoint_frozen_probe(model,actual,cursor=cursor,curves=curves,trajectory="scientific")
    return {"model":model,"optimizer":actual,"checkpoint":saved,"checkpoint_proof":owner.state_proof(saved),
        "curves":curves,"optimizer_updates":cursor,"complete_two_passes":True,"encoder_sha256":frozen,
        "recipe":recipe(),"research_only":True,"forecast_authority":False,"separate_process_cold_proven":False}
