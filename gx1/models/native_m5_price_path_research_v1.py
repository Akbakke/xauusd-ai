"""Pure matched M5 price-path research controls; no IO, launch or Entry authority.

All controls consume one explicitly compressed view, not the full native history.
The caller owns genuine source/target identities, normalization fitting, admitted
budgets and physical checkpoint publication. Historical GC/M1 runs authorize none
of these fits.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re

import numpy as np
import torch
from torch import nn

from gx1.contracts import entry_model_native_input_normalization_v1 as normalization
from gx1.contracts import market_state_tabular_lightgbm_v1 as lightgbm_owner
from gx1.contracts.market_state_native_m5_feature_inputs_v1 import native_m5_feature_provider_contract
from gx1.features.entry_specialist_feature_groups_v1 import (
    compile_technical_only_entry_execution_profile,
    model_native_context_specialist_routing_contract,
)
from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import _sequence_readout

SCHEMA = "gx1_native_m5_price_path_research_v1"
TF = ("M5", "M15", "H1", "H4", "D1")
TORCH_VERSION = "2.6.0+cu124"
SEED = 20260911
BATCH_ROWS = 96
PASSES = 2
TCN = {"width": 32, "kernel": 2, "dilations": [1, 2]}
TRANSFORMER = {"width": 32, "heads": 4, "feedforward": 64, "layers": 1,
               "dropout": 0.0, "position_init_std": 0.02}
LANDMARKS = 1 + (TCN["kernel"] - 1) * sum(TCN["dilations"])
SOURCE_RECIPES = {
    "encoder": {"path": "configs/research/GC_SEQUENCE_ALL_FEATURES_20261017_027.json",
                "sha256": "69dd929600a448611b2fe0bb701e8cb16029ef873bac097a8ef684fec177aa0d",
                "fields": ["tcn", "transformer"]},
    "native": {"path": "/home/andre2/GX1_RUNS/GX1_NATIVE_TA_OOF_PREFIX_PREPARATION_20261201_001/OOF_PROCEDURE.json",
               "sha256": "13f03491bc0e5687051d05b2aa7c1ac50c404a55c91db46a1258882ae02716c1",
               "fields": ["recipe.train_batch_rows", "recipe.seed", "recipe.optimizer", "recipe.passes"]},
    "lightgbm": {"owner": "gx1.contracts.market_state_tabular_lightgbm_v1.fixed_recipe"},
}


def _need(ok, reason):
    if not bool(ok):
        raise ValueError("PRICE_PATH_RESEARCH_" + reason)


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _digest(value):
    _need(type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None, "SHA256")
    return value


def recipe():
    """One fixed design; no search, later-window selection or early stopping."""
    value = {
        "schema_version": SCHEMA + "_recipe", "seed": SEED, "batch_rows": BATCH_ROWS, "passes": PASSES,
        "torch_version": TORCH_VERSION, "source_recipes": copy.deepcopy(SOURCE_RECIPES),
        "tcn": copy.deepcopy(TCN), "patch_encoder": copy.deepcopy(TRANSFORMER),
        "landmark_count": LANDMARKS,
        "linear_logistic_optimizer": {"name": "SGD", "lr": 1e-4, "weight_decay": 1e-4,
            "momentum": 0.0, "dampening": 0.0, "nesterov": False,
            "neutral_options_origin": "torch2.6 SGD constructor defaults; lr/decay reused from native recipe"},
        "sequence_optimizer": {"name": "AdamW", "lr": 1e-4, "weight_decay": 1e-4,
            "betas": [.9, .999], "eps": 1e-8, "amsgrad": False,
            "other_options_origin": "torch2.6 AdamW defaults, as in current native recipe"},
        "gradient_clip_norm": 1.0,
        "lightgbm": lightgbm_owner.fixed_recipe(),
        "lightgbm_continuous_objective": "regression_l2",
        "loss": "mean of supported coordinate-wise means: masked squared error in own FIT-RMS units and proper binary BCE",
        "rms": "sqrt(mean(y^2)) per observed TRAIN coordinate; no centering, clipping or guessed zero scale",
        "initial": "zero output weights; continuous bias own FIT mean/RMS, binary bias logit own FIT prevalence",
        "curve": "same complete fixed FIT population at INITIAL and each complete pass; never choose a pass on later years",
        "batch_order": "chronological whole batches, repeated identically; actual tail retained",
        "patch_scope": "Transformer on the same four quarter-window endpoint representatives; not full PatchTST or full native history",
        "research_only": True, "HPO": False, "score_driven_selection": False,
    }
    return {**value, "recipe_sha256": _sha(value)}


def contract(profile_binding=None):
    profile = compile_technical_only_entry_execution_profile()
    expected = {"name": profile["name"], "contract_sha256": profile["contract_sha256"]}
    _need(profile_binding is None or profile_binding == expected, "EXACT_TECHNICAL_PROFILE")
    provider = native_m5_feature_provider_contract(technical_only=True)
    fields = provider["field_names"]
    definitions = [("seq_x", provider["local_sequence_rows"], fields["signal"],
                    normalization.SIGNAL_SEMANTIC_CATEGORICAL_DOMAINS)]
    definitions += [("seq_" + tf.lower(), provider["window_rows"][tf], fields["mtf"],
                     normalization.MTF_SEMANTIC_CATEGORICAL_DOMAINS) for tf in TF]
    surfaces = []
    encoded_width = 0
    for key, length, names, domains in definitions:
        _need(length % LANDMARKS == 0 and all(n in names for n in domains), "SOURCE_WINDOW_PARTITION")
        indices = [(i + 1) * (length // LANDMARKS) - 1 for i in range(LANDMARKS)]
        encoded = []
        for name in names:
            encoded += [key + "." + name + "=" + str(v) for v in domains[name]] if name in domains else [key + "." + name]
        surfaces.append({"key": key, "window_rows": length, "field_names": list(names),
                         "categorical_domains": {k: list(v) for k, v in domains.items()},
                         "landmark_indices": indices, "encoded_names": encoded})
        encoded_width += len(encoded)
    ctx_alias = [fields["signal"].index("ctx_cont." + name) for name in fields["ctx_cont"]]
    static_domains = {k: list(v) for k, v in normalization.CTX_CAT_DOMAINS.items()}
    static_width = sum(len(v) for v in static_domains.values())
    value = {"schema_version": SCHEMA + "_view", "profile_binding": expected,
        "provider_contract_sha256": provider["contract_sha256"], "surfaces": surfaces,
        "ctx_cont_names": list(fields["ctx_cont"]), "ctx_cont_signal_alias_indices": ctx_alias,
        "ctx_cat_names": list(fields["ctx_cat"]), "static_categorical_domains": static_domains,
        "sequence_shape": [LANDMARKS, encoded_width], "static_encoded_width": static_width,
        "flat_width": LANDMARKS * encoded_width + static_width,
        "landmark_provenance": {"owner": "gc_sequence_research_v1.GCSequenceTCN.receptive_field",
                               "formula": "1+(kernel-1)*sum(dilations)", "recipe": copy.deepcopy(TCN)},
        "history_loss": {s["key"]: {"original_rows": s["window_rows"], "retained_observed_rows": LANDMARKS} for s in surfaces},
        "input_masks": "only actual provider-ready finite packets; no imputation or synthetic history",
        "normalization": "existing own-prefix native surface normalization, before landmark extraction; categorical domains preserved",
        "ctx_alias_rule": "omit ctx_cont only after actual F32 bit identity against current signal aliases",
        "full_native_equal_information_claim": False, "research_only": True}
    return {**value, "contract_sha256": _sha(value)}


def flat_column_lineage(profile_binding=None):
    """Describe the exact existing flat view without reading or changing inputs."""
    c = contract(profile_binding)
    profile = compile_technical_only_entry_execution_profile()
    families = tuple(profile["local_specialists"])

    def owners(names, routes):
        result = {}
        _need(set(routes) == set(families), "LINEAGE_FAMILY_PARTITION")
        for family, indices in routes.items():
            for index in indices:
                _need(type(index) is int and 0 <= index < len(names) and index not in result,
                      "LINEAGE_UNIQUE_FIELD_OWNER")
                result[index] = family
        _need(set(result) == set(range(len(names))), "LINEAGE_COMPLETE_FIELD_OWNERS")
        return result

    local_owners = owners(profile["physical_field_names"]["signal"],
                          profile["local_signal_indices_by_specialist"])
    mtf_owners = owners(profile["physical_field_names"]["mtf"],
                        profile["mtf_indices_by_specialist"])
    context = model_native_context_specialist_routing_contract()
    static_routes = {family: tuple(c["ctx_cat_names"].index(name)
        for name in context["ctx_cat_names"][family]) for family in families}
    static_owners = owners(c["ctx_cat_names"], static_routes)
    aliases = {signal_index: context_index for context_index, signal_index
               in enumerate(c["ctx_cont_signal_alias_indices"])}
    context_owners = owners(c["ctx_cont_names"], profile["ctx_cont_indices_by_specialist"])
    _need(all(local_owners[index] == context_owners[alias] for index, alias in aliases.items()),
          "LINEAGE_CONTEXT_ALIAS_OWNER")
    own_d1 = set(profile["native_xau_d1_context_fields"])
    columns = []
    for landmark in range(c["sequence_shape"][0]):
        for surface in c["surfaces"]:
            local = surface["key"] == "seq_x"
            names = surface["field_names"]
            _need(names == list(profile["physical_field_names"]["signal" if local else "mtf"]),
                  "LINEAGE_SURFACE_FIELDS")
            encoded = []
            for index, name in enumerate(names):
                for category in surface["categorical_domains"].get(name, [None]):
                    encoded_name = surface["key"] + "." + name + ("=" + str(category) if category is not None else "")
                    encoded.append(encoded_name)
                    columns.append({"index": len(columns), "surface": surface["key"],
                        "timeframe": "M5" if local else surface["key"][4:].upper(),
                        "landmark_position": landmark, "source_row": surface["landmark_indices"][landmark],
                        "field_name": name, "field_index": index, "encoded_name": encoded_name,
                        "category_value": category, "specialist": (local_owners if local else mtf_owners)[index],
                        "native_xau_d1": local and name.removeprefix("ctx_cont.") in own_d1,
                        "ctx_cont_alias_index": aliases.get(index) if local else None})
            _need(encoded == surface["encoded_names"], "LINEAGE_ENCODED_ORDER")
    for index, name in enumerate(c["ctx_cat_names"]):
        for category in c["static_categorical_domains"][name]:
            columns.append({"index": len(columns), "surface": "ctx_cat", "timeframe": None,
                "landmark_position": None, "source_row": None, "field_name": name, "field_index": index,
                "encoded_name": "ctx_cat." + name + "=" + str(category), "category_value": category,
                "specialist": static_owners[index], "native_xau_d1": False, "ctx_cont_alias_index": None})
    identities = [(v["surface"], v["landmark_position"], v["field_index"], v["category_value"]) for v in columns]
    _need(len(columns) == c["flat_width"] == len(set(identities))
          and [v["index"] for v in columns] == list(range(c["flat_width"])), "LINEAGE_EXACT_FLAT_PARTITION")
    value = {"schema_version": SCHEMA + "_flat_column_lineage", "view_contract_sha256": c["contract_sha256"],
        "profile_binding": c["profile_binding"], "flat_width": c["flat_width"], "columns": columns}
    return {**value, "contract_sha256": _sha(value)}


def _one_hot(values, names, domains):
    result = []
    for j, name in enumerate(names):
        x = values[..., j]
        if name in domains:
            domain = domains[name]
            _need(np.isfinite(x).all() and np.isin(x, domain).all(), "TRUE_CATEGORY_" + name)
            result.extend((x == v).astype(np.float32) for v in domain)
        else:
            result.append(x.astype(np.float32, copy=False))
    return np.ascontiguousarray(np.stack(result, axis=-1), dtype=np.float32)


def take(native_packet, *, profile_binding=None, input_normalization=None):
    """Keep genuine landmark rows. Raw inspection is allowed; RAW cannot fit."""
    c = contract(profile_binding); keys = {s["key"] for s in c["surfaces"]} | {"snap_x", "ctx_cont", "ctx_cat"}
    _need(type(native_packet) is dict and set(native_packet) == keys, "NINE_NATIVE_SURFACES")
    x = native_packet["snap_x"]
    _need(isinstance(x, np.ndarray) and x.dtype == np.float32 and x.ndim == 2 and len(x) > 0, "SNAPSHOT")
    n = len(x)
    context = native_packet["ctx_cont"]; cat = native_packet["ctx_cat"]
    _need(isinstance(context, np.ndarray) and context.dtype == np.float32 and context.shape == (n, len(c["ctx_cont_names"]))
          and isinstance(cat, np.ndarray) and cat.dtype == np.int64 and cat.shape == (n, len(c["ctx_cat_names"])), "CONTEXT_SHAPE")
    _need(np.array_equal(np.ascontiguousarray(x[:, c["ctx_cont_signal_alias_indices"]]).view(np.uint32),
                         np.ascontiguousarray(context).view(np.uint32)), "BITEXACT_CONTEXT_ALIAS")
    _need(np.isfinite(x).all() and np.isfinite(context).all(), "CONTEXT_FINITE")
    norm_sha = None
    if input_normalization is not None:
        normalization.require_native_m5_input_normalization_contract(input_normalization)
        _need(input_normalization["execution_profile"] == c["profile_binding"], "NORMALIZATION_PROFILE")
        norm_sha = input_normalization["contract_sha256"]
    sequences = []
    for s in c["surfaces"]:
        raw = native_packet[s["key"]]
        _need(isinstance(raw, np.ndarray) and raw.dtype == np.float32
              and raw.shape == (n, s["window_rows"], len(s["field_names"])) and np.isfinite(raw).all(), "OBSERVED_SURFACE_" + s["key"])
        if s["key"] == "seq_x":
            _need(np.array_equal(np.ascontiguousarray(raw[:, -1]).view(np.uint32),
                                 np.ascontiguousarray(x).view(np.uint32)), "EXACT_LAST_LOCAL_SNAPSHOT")
        surface = "signal" if s["key"] == "seq_x" else "mtf_" + s["key"][4:]
        values = normalization.apply_surface_normalization(raw, input_normalization["surfaces"][surface]) if input_normalization is not None else raw
        selected = values[:, s["landmark_indices"]]
        sequences.append(_one_hot(selected, s["field_names"], s["categorical_domains"]))
    sequence = np.ascontiguousarray(np.concatenate(sequences, axis=-1))
    static = _one_hot(cat, c["ctx_cat_names"], c["static_categorical_domains"])
    flat = np.ascontiguousarray(np.concatenate((sequence.reshape(n, -1), static), axis=1))
    _need(sequence.shape == (n, *c["sequence_shape"]) and flat.shape == (n, c["flat_width"])
          and np.isfinite(flat).all(), "EXACT_VIEW")
    return {"sequence_f32": sequence, "static_cat_i64": cat.copy(), "static_onehot_f32": static,
            "flat_f32": flat, "contract_sha256": c["contract_sha256"],
            "normalization_sha256": norm_sha,
            "coverage": {"genuine_surface_count": len(c["surfaces"]), "ctx_aliases_bitverified": len(c["ctx_cont_names"]),
                         "synthetic_rows": 0, "imputed_values": 0, "history_loss": c["history_loss"]}}


def _view(value, expected_contract, normalization_sha256):
    c = expected_contract
    _need(type(value) is dict and value.get("contract_sha256") == c["contract_sha256"]
          and value.get("normalization_sha256") == _digest(normalization_sha256), "FIT_READY_VIEW_IDENTITY")
    sequence, static, flat = (value[k] for k in ("sequence_f32", "static_onehot_f32", "flat_f32"))
    n = len(sequence)
    category = value.get("static_cat_i64")
    _need(isinstance(category, np.ndarray) and category.dtype == np.int64
          and category.shape == (n, len(c["ctx_cat_names"]))
          and np.array_equal(static, _one_hot(category, c["ctx_cat_names"], c["static_categorical_domains"])), "TRUE_STATIC_CATEGORY")
    _need(all(isinstance(a, np.ndarray) and a.dtype == np.float32 and np.isfinite(a).all() for a in (sequence, static, flat))
          and sequence.shape == (n, *c["sequence_shape"]) and static.shape == (n, c["static_encoded_width"])
          and flat.shape == (n, c["flat_width"])
          and np.array_equal(flat, np.concatenate((sequence.reshape(n, -1), static), axis=1)), "SAME_FLAT_SEQUENCE_INFORMATION")
    return sequence, static, flat


def _targets(t):
    keys = {"regression", "regression_mask", "regression_available_ns", "event", "event_mask",
            "event_available_ns", "issue_ns", "regression_names", "event_names", "target_contract_sha256"}
    _need(type(t) is dict and set(t) == keys, "TARGET_FIELDS")
    issue = t["issue_ns"]; _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
        and len(issue) > 0 and np.all(np.diff(issue) > 0), "TARGET_ISSUE_AXIS")
    _digest(t["target_contract_sha256"])
    for group in ("regression", "event"):
        y, mask, available = (t[k] for k in (group, group + "_mask", group + "_available_ns"))
        names = t[group + "_names"]
        _need(isinstance(y, np.ndarray) and y.ndim == 2 and y.shape[0] == len(issue)
              and isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.shape == y.shape
              and isinstance(available, np.ndarray) and available.dtype == np.int64 and available.shape == y.shape
              and type(names) is tuple and len(names) == y.shape[1] and len(set(names)) == len(names)
              and all(type(s) is str and s for s in names), "TARGET_SHAPE_" + group)
        _need(np.all(available[mask] > np.broadcast_to(issue[:, None], y.shape)[mask]), "FULLY_FUTURE_" + group)
        _need(y.dtype in (np.float32, np.float64) and np.isfinite(y[mask]).all() if group == "regression"
              else y.dtype == np.bool_, "TARGET_DOMAIN_" + group)
    _need(t["regression"].shape[1] + t["event"].shape[1] > 0, "NONEMPTY_TASKS")
    return len(issue)


def fit_stats(targets, train_rows, *, cutoff_ns):
    """Only explicit own mature TRAIN rows contribute any mean/RMS/prior."""
    n = _targets(targets); rows = np.asarray(train_rows)
    _need(rows.dtype == np.int64 and rows.ndim == 1 and len(rows) > 0 and np.all(np.diff(rows) > 0)
          and rows[0] >= 0 and rows[-1] < n and type(cutoff_ns) is int
          and np.all(targets["issue_ns"][rows] < cutoff_ns), "EXACT_TRAIN_POPULATION")
    means, units, counts, probabilities, binary_counts = [], [], [], [], []
    for group in ("regression", "event"):
        mask = targets[group + "_mask"][rows]
        _need(np.all(targets[group + "_available_ns"][rows][mask] < cutoff_ns), "STRICT_TRAIN_MATURITY_" + group)
        for j in range(mask.shape[1]):
            y = targets[group][rows, j][mask[:, j]].astype(np.float64)
            _need(len(y) > 0, "OBSERVED_TRAIN_TASK_" + group)
            if group == "regression":
                rms = float(np.sqrt(np.mean(y * y)))
                _need(math.isfinite(rms) and rms > 0, "POSITIVE_FIT_RMS")
                means.append(float(y.mean())); units.append(rms); counts.append(len(y))
            else:
                positive = int(y.sum()); _need(0 < positive < len(y), "BOTH_TRAIN_EVENT_CLASSES")
                probabilities.append(positive / len(y)); binary_counts.append([len(y) - positive, positive])
    identity = {"issue_ns_sha256": _array_sha(targets["issue_ns"][rows]), "train_rows_sha256": _array_sha(rows),
                **{k + "_sha256": _array_sha(targets[k][rows]) for k in
                   ("regression", "regression_mask", "regression_available_ns", "event", "event_mask", "event_available_ns")}}
    value = {"schema_version": SCHEMA + "_fit_stats", "target_contract_sha256": targets["target_contract_sha256"],
             "cutoff_ns": cutoff_ns, "rows": len(rows), "identity": identity,
             "regression_names": list(targets["regression_names"]), "event_names": list(targets["event_names"]),
             "regression_mean": means, "regression_RMS": units, "regression_counts": counts,
             "event_positive_probability": probabilities, "event_counts": binary_counts}
    return {**value, "stats_sha256": _sha(value)}


def _stats(s):
    _need(type(s) is dict and s.get("schema_version") == SCHEMA + "_fit_stats"
          and s.get("stats_sha256") == _sha({k: v for k, v in s.items() if k != "stats_sha256"}), "FROZEN_FIT_STATS")
    return s


class _ResearchNetwork(nn.Module):
    def __init__(self, kind, view_contract, stats):
        super().__init__()
        self.kind, self.view_contract, self.stats = kind, copy.deepcopy(view_contract), copy.deepcopy(_stats(stats))
        width = view_contract["sequence_shape"][1]; static = view_contract["static_encoded_width"]
        k = len(stats["regression_names"]); j = len(stats["event_names"]); output_width = k + j
        if kind == "linear_logistic":
            self.encoder = None; head_width = view_contract["flat_width"]
        elif kind == "tcn":
            self.proj = nn.Conv1d(width, TCN["width"], 1)
            self.encoder = nn.ModuleList([nn.Conv1d(TCN["width"], TCN["width"], TCN["kernel"], dilation=d) for d in TCN["dilations"]])
            self.norms = nn.ModuleList([nn.LayerNorm(TCN["width"]) for _ in self.encoder])
            head_width = TCN["width"] + static
        elif kind == "patch":
            d = TRANSFORMER
            self.proj = nn.Linear(width, d["width"]); self.position = nn.Parameter(torch.empty(1, LANDMARKS, d["width"]))
            nn.init.normal_(self.position, std=d["position_init_std"])
            layer = nn.TransformerEncoderLayer(d["width"], d["heads"], d["feedforward"], dropout=d["dropout"],
                        activation="gelu", batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, d["layers"], enable_nested_tensor=False)
            head_width = d["width"] + static
        else:
            raise ValueError("PRICE_PATH_RESEARCH_MODEL_KIND")
        self.output = nn.Linear(head_width, output_width)
        with torch.no_grad():
            self.output.weight.zero_()
            initial = [m / u for m, u in zip(stats["regression_mean"], stats["regression_RMS"])]
            initial += [math.log(p) - math.log1p(-p) for p in stats["event_positive_probability"]]
            self.output.bias.copy_(torch.tensor(initial, dtype=torch.float32))
        self.regression_width = k

    def forward(self, sequence, static, flat):
        if self.kind == "linear_logistic":
            hidden = flat
        elif self.kind == "tcn":
            z = self.proj(sequence.transpose(1, 2))
            for conv, norm in zip(self.encoder, self.norms):
                y = conv(z)
                z = z[:, :, -y.shape[-1]:] + torch.nn.functional.gelu(norm(y.transpose(1, 2))).transpose(1, 2)
            hidden = torch.cat((_sequence_readout(z.transpose(1, 2)), static), dim=1)
        else:
            hidden = torch.cat((_sequence_readout(self.encoder(self.proj(sequence) + self.position)), static), dim=1)
        z = self.output(hidden)
        return {"regression_units": z[:, :self.regression_width], "event_logits": z[:, self.regression_width:]}


def build_model(kind, *, profile_binding, stats, normalization_sha256, device):
    _need(str(torch.__version__) == TORCH_VERSION and type(device) is str and device in ("cpu", "cuda"), "EXACT_TORCH_DEVICE")
    _digest(normalization_sha256); torch.manual_seed(SEED)
    model = _ResearchNetwork(kind, contract(profile_binding), stats).to(device)
    model.normalization_sha256 = normalization_sha256
    return model


def _tensors(model, value):
    arrays = _view(value, model.view_contract, model.normalization_sha256)
    device = next(model.parameters()).device
    return tuple(torch.from_numpy(a.copy()).to(device=device) for a in arrays[:2] + arrays[2:])


def _terms(output, targets, rows, stats):
    _need(targets["target_contract_sha256"] == stats["target_contract_sha256"]
          and targets["regression_names"] == tuple(stats["regression_names"])
          and targets["event_names"] == tuple(stats["event_names"]), "SAME_OUTPUT_TARGET_SEMANTICS")
    device = output["regression_units"].device; terms = []
    for group, output_key, label in (("regression", "regression_units", "regression_names"), ("event", "event_logits", "event_names")):
        for j, name in enumerate(stats[label]):
            selected = targets[group + "_mask"][rows, j]
            n = int(selected.sum())
            if not n:
                terms.append((group + "." + name, None, 0)); continue
            take = torch.as_tensor(selected, device=device)
            pred = output[output_key][take, j]
            y = torch.as_tensor(targets[group][rows, j][selected].copy(), dtype=pred.dtype, device=device)
            loss = ((pred - y / stats["regression_RMS"][j]) ** 2).mean() if group == "regression" else torch.nn.functional.binary_cross_entropy_with_logits(pred, y)
            terms.append((group + "." + name, loss, n))
    return terms


def masked_loss(output, targets, rows, stats):
    terms = _terms(output, targets, rows, _stats(stats)); supported = [term for _, term, n in terms if n]
    _need(bool(supported), "OBSERVED_BATCH_SUPPORT")
    loss = torch.stack(supported).mean()
    _need(bool(torch.isfinite(loss)), "FINITE_MEAN_CONSISTENT_LOSS")
    return loss, {name: n for name, _, n in terms}


def predict_model(model, read_batch, rows):
    rows = np.asarray(rows); _need(rows.dtype == np.int64 and rows.ndim == 1 and len(rows) > 0, "PREDICT_ROWS")
    was_training = model.training; model.eval(); regression, logits = [], []
    try:
        with torch.no_grad():
            for start in range(0, len(rows), BATCH_ROWS):
                out = model(*_tensors(model, read_batch(rows[start:start + BATCH_ROWS])))
                regression.append(out["regression_units"].detach().cpu().numpy().astype(np.float64) * np.asarray(model.stats["regression_RMS"]))
                logits.append(out["event_logits"].detach().cpu().numpy().astype(np.float64))
    finally:
        model.train(was_training)
    result = {"regression": np.concatenate(regression), "event_logits": np.concatenate(logits)}
    _need(all(np.isfinite(v).all() for v in result.values()), "FINITE_PREDICTIONS")
    return result


def score_predictions(prediction, targets, rows, stats):
    from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import binary_summary
    stats = _stats(stats)
    _need(targets["target_contract_sha256"] == stats["target_contract_sha256"]
          and targets["regression_names"] == tuple(stats["regression_names"])
          and targets["event_names"] == tuple(stats["event_names"]), "SAME_SCORE_TARGET_SEMANTICS")
    result = {"regression": {}, "event": {}}
    for j, name in enumerate(stats["regression_names"]):
        mask = targets["regression_mask"][rows, j]; y = targets["regression"][rows, j][mask].astype(np.float64)
        p = prediction["regression"][mask, j]; n = len(y)
        result["regression"][name] = {"known_count": n,
            "MSE": float(np.mean((p-y)**2)) if n else None,
            "MAE_descriptive": float(np.mean(np.abs(p-y))) if n else None,
            "own_FIT_mean_MSE": float(np.mean((stats["regression_mean"][j]-y)**2)) if n else None}
    for j, name in enumerate(stats["event_names"]):
        mask = targets["event_mask"][rows, j]
        result["event"][name] = binary_summary(prediction["event_logits"][mask, j], targets["event"][rows, j][mask],
                                              train_positive_prior=stats["event_positive_probability"][j])
    return result


def _optimizer(model):
    if model.kind == "linear_logistic":
        return torch.optim.SGD(model.parameters(), lr=1e-4, weight_decay=1e-4, momentum=0., dampening=0., nesterov=False)
    return torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4, betas=(.9, .999), eps=1e-8, amsgrad=False)


def _cpu(value):
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, list): return [_cpu(v) for v in value]
    if isinstance(value, tuple): return tuple(_cpu(v) for v in value)
    return copy.deepcopy(value)


def _rng():
    return {"CPU": torch.get_rng_state().clone(), "CUDA": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def _restore_rng(value):
    torch.set_rng_state(value["CPU"])
    if value["CUDA"]:
        _need(torch.cuda.is_initialized(), "ALREADY_INITIALIZED_CUDA_RESTORE")
        torch.cuda.set_rng_state_all(value["CUDA"])


def state_proof(value):
    """Byte proof of the in-memory tree. A new-process proof belongs to the caller."""
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x, torch.Tensor):
            a = x.detach().cpu().contiguous().numpy(); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
        elif isinstance(x, dict):
            h.update(b"dict")
            for k in sorted(x, key=lambda q: (type(q).__name__, repr(q))): visit(k); visit(x[k])
        elif isinstance(x, (tuple, list)):
            h.update(type(x).__name__.encode())
            for v in x: visit(v)
        else:
            h.update(type(x).__name__.encode()); h.update(json.dumps(x, sort_keys=True, allow_nan=False).encode())
    visit(value); return h.hexdigest()


def checkpoint(model, optimizer, *, cursor, curves):
    return {"schema_version": SCHEMA + "_checkpoint", "kind": model.kind, "view_contract": copy.deepcopy(model.view_contract),
        "normalization_sha256": model.normalization_sha256, "stats": copy.deepcopy(model.stats), "recipe": recipe(),
        "model": _cpu(model.state_dict()), "optimizer": _cpu(optimizer.state_dict()), "RNG": _rng(),
        "optimizer_parameter_names": tuple(n for n, p in model.named_parameters() if p.requires_grad),
        "cursor": cursor, "curves": copy.deepcopy(curves), "training": model.training}


def restore_checkpoint(value, *, profile_binding, stats, normalization_sha256, device):
    _need(value["schema_version"] == SCHEMA + "_checkpoint" and value["recipe"] == recipe()
          and value["stats"] == _stats(stats) and value["view_contract"] == contract(profile_binding)
          and value["normalization_sha256"] == normalization_sha256, "EXACT_COLD_CONTRACT")
    model = build_model(value["kind"], profile_binding=profile_binding, stats=stats, normalization_sha256=normalization_sha256, device=device)
    optimizer = _optimizer(model); model.load_state_dict(value["model"], strict=True); optimizer.load_state_dict(value["optimizer"])
    _need(tuple(n for n, p in model.named_parameters() if p.requires_grad) == value["optimizer_parameter_names"], "EXACT_OPTIMIZER_PARAMETERS")
    model.train(value["training"]); optimizer.zero_grad(set_to_none=True); _restore_rng(value["RNG"])
    return model, optimizer


def fit_model(kind, read_batch, targets, train_rows, *, cutoff_ns, profile_binding,
              normalization_sha256, device, ending_updates=None, resume=None, factory_observer=None):
    """Exactly two fixed passes, or an explicit bounded technical prefix; no IO."""
    rows = np.asarray(train_rows); stats = fit_stats(targets, rows, cutoff_ns=cutoff_ns)
    batches = [rows[i:i+BATCH_ROWS] for i in range(0, len(rows), BATCH_ROWS)]
    maximum = PASSES * len(batches)
    ending = maximum if ending_updates is None else ending_updates
    _need(type(ending) is int and 0 < ending <= maximum, "FINITE_EXACT_UPDATE_BUDGET")
    _need(factory_observer is None or callable(factory_observer) and resume is None, "FACTORY_OBSERVER_FRESH_ONLY")
    if resume is None:
        model = build_model(kind, profile_binding=profile_binding, stats=stats, normalization_sha256=normalization_sha256, device=device)
        if factory_observer is not None:
            def factory_state():
                return {"model": model.state_dict(), "RNG": _rng(), "stats": model.stats, "view": model.view_contract,
                        "normalization_sha256": model.normalization_sha256,
                        "modes": {name: module.training for name, module in model.named_modules()}}
            before = state_proof(factory_state())
            factory_observer(model, stats)
            _need(state_proof(factory_state()) == before and stats == model.stats,
                  "FACTORY_OBSERVER_NONMUTATION")
        optimizer = _optimizer(model); cursor = 0; curves = []
        curves.append({"updates": 0, "pass": 0, "role": "same_whole_FIT_INITIAL",
                       "metrics": score_predictions(predict_model(model, read_batch, rows), targets, rows, stats)})
    else:
        _need(resume["kind"] == kind, "SAME_RESUMED_KIND")
        model, optimizer = restore_checkpoint(resume, profile_binding=profile_binding, stats=stats, normalization_sha256=normalization_sha256, device=device)
        cursor, curves = resume["cursor"], copy.deepcopy(resume["curves"])
        _need(type(cursor) is int and 0 <= cursor < ending, "FRESH_RESUME_SUFFIX")
    clip_norm = recipe()["gradient_clip_norm"]
    while cursor < ending:
        take_rows = batches[cursor % len(batches)]
        model.train(); optimizer.zero_grad(set_to_none=True)
        output = model(*_tensors(model, read_batch(take_rows)))
        loss, _ = masked_loss(output, targets, take_rows, stats); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
        optimizer.step(); optimizer.zero_grad(set_to_none=True); cursor += 1
        _need(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "FINITE_UPDATED_PARAMETERS")
        if cursor % len(batches) == 0:
            curves.append({"updates": cursor, "pass": cursor // len(batches), "role": "same_whole_FIT",
                           "metrics": score_predictions(predict_model(model, read_batch, rows), targets, rows, stats)})
    saved = checkpoint(model, optimizer, cursor=cursor, curves=curves)
    return {"model": model, "optimizer": optimizer, "stats": stats, "curves": curves, "checkpoint": saved,
            "checkpoint_proof": state_proof(saved), "optimizer_updates": cursor - (resume["cursor"] if resume is not None else 0),
            "complete_two_passes": cursor == maximum, "research_only": True}


def task_gradients(model, read_batch, targets, rows, *, training):
    """Support-aware same-panel gradient norms/cosines; no backward/step or utility claim."""
    _need(type(training) is bool and all(p.grad is None for p in model.parameters()), "GRADIENT_MODE_EMPTY_SLOTS")
    parameters = tuple(model.parameters()); before = state_proof(model.state_dict()); rng = _rng()
    modes = {name: module.training for name, module in model.named_modules()}
    reports, gradients = {}, {}
    try:
        model.train(training); output = model(*_tensors(model, read_batch(rows)))
        terms = _terms(output, targets, rows, model.stats); supported = [(name, term, n) for name, term, n in terms if n]
        for name, _, n in terms:
            if not n: reports[name] = {"support": 0, "status": "UNKNOWN_NO_SUPPORT"}
        for i, (name, term, n) in enumerate(supported):
            values = torch.autograd.grad(term / len(supported), parameters, retain_graph=i < len(supported)-1, allow_unused=True)
            vectors = tuple(None if g is None else g.detach().double().cpu() for g in values)
            norm2 = sum(float((g*g).sum()) for g in vectors if g is not None)
            gradients[name] = vectors; reports[name] = {"support": n, "status": "MEASURED", "task_mean_loss": float(term.detach()),
                                                       "equal_task_weighted_gradient_l2": math.sqrt(norm2)}
        pairs = {}
        names = list(gradients)
        for i, a in enumerate(names):
            for b in names[i+1:]:
                dot = sum(float((x*y).sum()) for x, y in zip(gradients[a], gradients[b]) if x is not None and y is not None)
                denominator = reports[a]["equal_task_weighted_gradient_l2"] * reports[b]["equal_task_weighted_gradient_l2"]
                pairs[a+"__"+b] = {"dot": dot, "cosine": dot/denominator if denominator > 0 else None}
    finally:
        for name, module in model.named_modules(): module.training = modes[name]
        _restore_rng(rng)
    _need(state_proof(model.state_dict()) == before and all(p.grad is None for p in parameters), "GRADIENT_NONMUTATION")
    return {"tasks": reports, "pairs": pairs, "optimizer_updates": 0, "training": training,
            "scope": "same-panel sensitivity/gradient interaction only; no feature utility or generalization claim"}


def fit_lightgbm(flat_features, targets, train_rows, *, cutoff_ns, view_contract, normalization_sha256):
    """Fixed 64-round CPU fits on the same caller-owned view; no matrix Gram/HPO."""
    _digest(normalization_sha256); stats = fit_stats(targets, train_rows, cutoff_ns=cutoff_ns)
    _need(view_contract == contract(view_contract["profile_binding"]) and isinstance(flat_features, np.ndarray)
          and flat_features.dtype == np.float32 and flat_features.ndim == 2
          and flat_features.shape == (len(targets["issue_ns"]), view_contract["flat_width"]), "EXACT_GBDT_MATRIX")
    for i in range(0, len(flat_features), BATCH_ROWS):
        _need(np.isfinite(flat_features[i:i+BATCH_ROWS]).all(), "FINITE_GBDT_INPUT")
    lgb = lightgbm_owner._import_lightgbm(); fixed = lightgbm_owner.fixed_recipe(); models = {"regression": [], "event": []}
    rows = np.asarray(train_rows)
    for group in ("regression", "event"):
        for j, name in enumerate(stats[group+"_names"]):
            take_rows = rows[targets[group+"_mask"][rows, j]]
            label = targets[group][take_rows, j].astype(np.float64)
            if group == "regression": label = label / stats["regression_RMS"][j]
            params = dict(fixed["params"]); params["objective"] = "regression_l2" if group == "regression" else "binary"
            dataset = lgb.Dataset(flat_features[take_rows], label=label, free_raw_data=True)
            model = lgb.train(params, dataset, num_boost_round=fixed["boost_rounds"], keep_training_booster=False)
            models[group].append(model)
    return {"models": models, "stats": stats, "view_contract": copy.deepcopy(view_contract),
            "normalization_sha256": normalization_sha256, "recipe": recipe(),
            "model_fits": sum(len(v) for v in models.values()), "later_labels_used": False, "research_only": True}


def predict_lightgbm(state, flat_features):
    _need(state["recipe"] == recipe() and isinstance(flat_features, np.ndarray) and flat_features.dtype == np.float32
          and flat_features.ndim == 2 and flat_features.shape[1] == state["view_contract"]["flat_width"], "GBDT_PREDICTION_IDENTITY")
    n = len(flat_features); k = len(state["models"]["regression"]); j = len(state["models"]["event"])
    result = {"regression": np.empty((n, k), np.float64), "event_logits": np.empty((n, j), np.float64)}
    for start in range(0, n, BATCH_ROWS):
        x = flat_features[start:start+BATCH_ROWS]; _need(np.isfinite(x).all(), "FINITE_GBDT_PREDICTION_INPUT")
        for i, model in enumerate(state["models"]["regression"]):
            result["regression"][start:start+len(x), i] = model.predict(x) * state["stats"]["regression_RMS"][i]
        for i, model in enumerate(state["models"]["event"]):
            result["event_logits"][start:start+len(x), i] = model.predict(x, raw_score=True)
    _need(all(np.isfinite(x).all() for x in result.values()), "FINITE_GBDT_PREDICTIONS")
    return result
