"""One-use, CPU-only attribution on the bound native TRAIN panels and June DEV."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
import random
from pathlib import Path
import signal
import tarfile
import sys
import time
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from scipy.stats import rankdata
import torch

from gx1.audit import native_m5_low_adverse_gradient_diagnosis_v1 as diagnosis
from gx1.audit import native_m5_price_fact_frozen_eval_v1 as june
from gx1.audit import native_m5_price_fact_study_v1 as price
from gx1.audit import native_future_state_training_v1 as training
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
from gx1.contracts import native_m5_low_adverse_gradient_diagnosis_v1 as panels
from gx1.contracts import native_m5_price_fact_objective_v1 as objective
from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution
from gx1.contracts.immutable_event_authority_v1 import _publish_bytes

BASE = diagnosis.base
REPO = BASE.REPO
POLICY = BASE.POLICY
EVIDENCE = diagnosis.EVIDENCE
NAME = "M5_PRICE_FACT_SESSION_GATE_20261213_003"
PLAN = EVIDENCE / (NAME + "_PLAN.json")
ROOT = EVIDENCE / NAME
UP, NONZERO = "net_price_up_logit", "net_price_nonzero_logit"
AXES = ("issue_ns", "source_rows")
TRUTH = (*AXES, "net_change_bps", "net_price_known")
BATCH = 96
DEADLINE = 3570


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(ref):
    return diagnosis._read(ref)


def arrays(ref, headers, names):
    need(BASE.ref(ref["path"]) == ref, "ARCHIVE_SHA")
    with np.load(ref["path"], allow_pickle=False) as archive:
        values = {name: archive[name] for name in names}
    for name, array in values.items():
        header = headers[name]
        need(list(array.shape) == header["shape"] and array.dtype.str == header["dtype"]
             and BASE.digest(array) == header["sha256"], "ARRAY_HEADER_AND_HASH:" + name)
    return values


def fixed_token_logit(base, token, index, target):
    """Replace one logit so native softmax uses target mass and preserves other ratios."""
    logits = base + token
    other = [i for i in range(logits.shape[1]) if i != index]
    result = token.clone()
    result[:, index] = torch.logsumexp(logits[:, other], dim=1) + torch.logit(target) - base[:, index]
    return result


@contextmanager
def observe(model, target=None):
    backbone = model.backbone
    index = backbone._specialist_names.index("session_regime_encoder")
    captured = {}

    def capture_base(_module, _args, value):
        captured["base"] = value

    def capture_tokens(_module, _args, value):
        token = value.squeeze(-1)
        captured["natural"] = (captured["base"] + token).softmax(dim=1)
        if target is not None:
            return fixed_token_logit(captured["base"], token, index, target).unsqueeze(-1)

    def capture_result(_module, _args, value):
        captured["gate"] = value["specialist_gate"]
        captured["hidden"] = value["entry_q_timeframe_hidden"][:, 0]

    with ExitStack() as stack:
        if target is not None:
            need(bool(torch.all((target > 0) & (target < 1))), "INTERIOR_INITIAL_MASS")
        stack.callback(backbone.specialist_gate.register_forward_hook(capture_base).remove)
        stack.callback(backbone.specialist_token_gate.register_forward_hook(capture_tokens).remove)
        stack.callback(backbone.register_forward_hook(capture_result).remove)
        yield captured
    expected = captured["natural"][:, index] if target is None else target
    torch.testing.assert_close(captured["gate"][:, index], expected, atol=2e-6, rtol=0)
    if target is not None:
        other = [i for i in range(captured["gate"].shape[1]) if i != index]
        torch.testing.assert_close(
            captured["gate"][:, other] / (1 - target[:, None]),
            captured["natural"][:, other] / captured["natural"][:, other].sum(1, keepdim=True),
            atol=2e-6, rtol=0)
    captured["session"] = captured["gate"][:, index].clone()


def forward(model, provider, source_rows, binding, counts, target=None):
    ctx = {"provider": provider, "input_binding": binding, "target": {"source_rows": source_rows}}
    with torch.no_grad(), observe(model, target) as trace:
        out = price._price_forward(model, ctx, np.arange(len(source_rows)), counts)
    return {UP: out[UP].numpy(), NONZERO: out[NONZERO].numpy(),
            "session": trace["session"].numpy(), "hidden": trace["hidden"].numpy()}


def projection(model):
    heads = model.readout.price_fact_heads
    return {name: (heads[name].weight.detach().numpy().astype(np.float64),
                   heads[name].bias.detach().numpy().astype(np.float64)) for name in (UP, NONZERO)}


def stats(trace, truth):
    known, net = truth["net_price_known"], truth["net_change_bps"]
    nonzero = known & (net != 0)
    logp = objective.price_fact_log_probabilities(model_output={
        objective.PRICE_FACT_OUTPUT_KEYS[0]: torch.zeros_like(torch.from_numpy(trace[UP]), dtype=torch.float64),
        **{name: torch.from_numpy(trace[name]).to(torch.float64) for name in (UP, NONZERO)}}).numpy()
    label = np.sign(np.where(known, net, 0)).astype(np.int64) + 1
    selected = np.take_along_axis(logp, label[..., None], axis=2)[..., 0]
    choice = logp.argmax(axis=2)
    choice[(logp == logp.max(axis=2, keepdims=True)).sum(axis=2) != 1] = 3
    positive = nonzero & (net > 0)
    pos_count = positive.sum(axis=0)
    neg_count = nonzero.sum(axis=0) - pos_count
    pairs = pos_count * neg_count
    ranks = rankdata(np.where(nonzero, trace[UP], np.nan), axis=0, nan_policy="omit")
    wins = np.where(positive, ranks, 0).sum(axis=0) - pos_count * (pos_count + 1) / 2
    return {"known": int(known.sum()), "actual_UP": int((label[known] == 2).sum()),
            "choices_DOWN_ZERO_UP_tie": np.bincount(choice[known], minlength=4).tolist(),
            "mean_P_UP": float(np.exp(logp[:, :, 2][known]).mean()),
            "NLL": float(-selected[known].mean()), "mean_UP_logit": float(trace[UP][known].mean()),
            "row_SD_by_horizon_median": float(np.median(trace[UP].std(axis=0))),
            "session_mass": float(trace["session"].mean()),
            "pair_weighted_UP_AUC": float(wins.sum() / pairs.sum()) if pairs.sum() else None,
            "comparable_pairs": int(pairs.sum()), "AUC_supported_leads": int((pairs > 0).sum())}


def decomposition(clean, clamp, initial, fitted, factory, truth):
    def describe(values):
        support = truth["net_price_known"]
        return {"known_mean": float(values[support].mean()),
                "row_SD_by_horizon_median": float(np.median(values.std(axis=0))),
                "row_mean_by_horizon": values.mean(axis=0).tolist()}
    weight, bias = fitted[UP]
    initial_bias = factory[UP][1]
    h_final, h_clamp, h_initial = (arm["hidden"].astype(np.float64) for arm in (clean, clamp, initial))
    gate = (h_final - h_clamp) @ weight.T
    residual = (h_clamp - h_initial) @ weight.T
    onto_initial = h_initial @ weight.T
    delta = np.broadcast_to(bias - initial_bias, gate.shape)
    np.testing.assert_allclose(clean[UP] - initial[UP], delta + gate + residual + onto_initial,
                               atol=3e-6, rtol=0)
    reset = {**clean, **{name: clean[name].astype(np.float64) - fitted[name][1] + factory[name][1]
                        for name in (UP, NONZERO)}}
    return {"explicit_delta_b": describe(delta), "gate_effect_W_delta_h": describe(gate),
            "residual_representation_W_delta_h": describe(residual),
            "learned_W_on_INITIAL_h": describe(onto_initial),
            "remaining_W_h_at_clamp": describe(residual + onto_initial),
            "reset_both_bias_vectors_only": stats(reset, truth)}


def load_model_state(model, state, wanted):
    need(core.state_sha(state) == wanted, "AUTHENTIC_STATE_BEFORE_COPY")
    before = torch.random.get_rng_state().clone()
    model.load_state_dict(state, strict=True)
    need(core.state_sha(model.state_dict()) == wanted and torch.equal(before, torch.random.get_rng_state()),
         "STRICT_COPY_AND_RNG_BOOKEND")


def restore_original(model, pin, parent_pin, parent):
    checkpoint, receipt = torch.load(pin["checkpoint"]["path"], map_location="cpu", weights_only=True), read(pin["receipt"])
    cursor = pin["cursor"]
    names = [name for name, _ in model.trainable_named_parameters()]
    trajectory = price._price_training_trajectory(parent, names)
    need(receipt["plan"] == parent_pin and receipt["checkpoint"] == pin["checkpoint"]
         and receipt["cursor"] == cursor and receipt["cursor_semantics"] == "complete_consecutive_TRAIN_prefix"
         and checkpoint["trajectory"] == trajectory and checkpoint["producer"]["original_plan"] == parent_pin
         and checkpoint["position"] == training.position(trajectory["schedule"], cursor)
         and checkpoint["optimizer_parameter_names"] == names and len(checkpoint["steps"]) == cursor
         and checkpoint["training"] is True and training.checkpoint_proof(checkpoint) == receipt["proof"],
         "ORIGINAL_FULL10_AUTHENTICATION")
    load_model_state(model, checkpoint["model_state"], receipt["proof"]["model_state"])
    need(training.checkpoint_proof(checkpoint) == receipt["proof"], "ORIGINAL_FULL10_BOOKEND")


def cat(pieces):
    return {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}


def evidence(plan):
    inputs = plan["inputs"]
    design, validation = read(inputs["diagnosis_plan"]), read(inputs["june_plan"])
    initial, result = read(inputs["initial_result"]), read(inputs["june_result"])
    cert = read(inputs["june_certificate"])
    initial_pin = initial["initial_checkpoint"]
    need(initial_pin == inputs["initial_checkpoint"] and initial["counts"]["optimizer_updates"] == 0
         and initial["complete"] and initial["test_data_used"] is False, "INITIAL_COMPLETE")
    need(design["metadata"]["panels"] == panels.price_panels() and result["plan"] == inputs["june_plan"]
         and result["complete"] and result["test_data_used"] is False and result["rows"] == cert["rows"] == 6024
         and result["target_arrays"] == cert["target_arrays"] == inputs["june_truth"]
         and result["target_certificate"] == inputs["june_certificate"]
         and cert["observation_cutoff_ns"] == june.contract.UPPER_NS and cert["TEST_rows"] == 0
         and result["matched_ablation"]["prediction"]["arrays"] == inputs["june_aux0_prediction"],
         "EXACT_SEALED_DIAGNOSIS_AND_JUNE")
    need(design["inputs"]["feature_archive"] == validation["inputs"]["feature_archive"] == inputs["feature_archive"]
         and design["inputs"]["price_fact_target_arrays"] == inputs["train_truth"]
         and validation["inputs"]["feature_snapshot"] == design["inputs"]["feature_snapshot"],
         "SHARED_BOUND_PROVIDER")
    docs = june._price_fact_dev_documents(validation)
    return design, validation, docs, initial, result, cert


def execute(plan, prepared, plan_ref):
    design, validation, docs, initial, result, cert = prepared
    ins = plan["inputs"]
    counts = dict.fromkeys(("context_loads", "feature_archive_decodes", "feature_arrays_decoded",
                            "provider_packet_gathers", "NN_forwards", "forward_rows"), 0)
    provider = june._load_provider(validation, counts)
    train_headers = docs["price_fact_task_contract"]["array_headers"]
    all_train = arrays(ins["train_truth"], train_headers, TRUTH)
    at = np.concatenate([np.arange(item["start"], item["stop"]) for item in panels.price_panels()])
    train_truth = {key: value[at] for key, value in all_train.items()}
    del all_train
    for i, panel in enumerate(design["metadata"]["panel_axes"]):
        limit = slice(i * BATCH, (i + 1) * BATCH)
        need(all(BASE.digest(train_truth[k][limit]) == panel[k + "_sha256"] for k in AXES),
             "EXACT_TRAIN_PANEL_AXES")
    june_truth = arrays(ins["june_truth"], cert["array_headers"], TRUTH)
    need(bool(((june_truth["issue_ns"] >= june.contract.LOWER_NS) & (june_truth["issue_ns"] < june.contract.UPPER_NS)).all()),
         "JUNE_ONLY")
    binding = docs["input_binding"]
    for truth in (train_truth, june_truth):
        june._qualify_provider(provider, truth["issue_ns"], truth["source_rows"], docs["normalization"], binding)
    archived = arrays(ins["june_aux0_prediction"], result["matched_ablation"]["prediction"]["array_headers"],
                      (*AXES, UP, NONZERO))
    need(all(np.array_equal(archived[k], june_truth[k]) for k in AXES), "EXACT_MATCHED_JUNE_REPLAY_AXES")

    seed = validation["recipe"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = price._build_price_model(validation, docs, {}, torch.device("cpu"))
    factory_modes = [(child, child.training) for child in model.modules()]
    model.eval()
    initial_state = torch.load(ins["initial_checkpoint"]["path"], map_location="cpu", weights_only=True)
    need(initial_state["plan"] == initial["plan"] and initial_state["model_contract"] == model.research_objective
         and initial_state["forward_capture"]["factory"] == initial["factory"]
         and initial_state["optimizer_updates"] == 0, "EXACT_INITIAL_CAPSULE")
    load_model_state(model, initial_state["model_state"], initial["factory"]["factory_state"]["state"])
    factory_state = initial_state["model_state"]
    del initial_state
    factory = projection(model)
    need(all(np.count_nonzero(factory[name][0]) == 0 for name in (UP, NONZERO)), "ZERO_INITIAL_PRICE_WEIGHTS")

    def outputs(truth, target=None):
        source_rows = truth["source_rows"]
        parts = []
        for start in range(0, len(source_rows), BATCH):
            part = slice(start, start + BATCH)
            desired = None if target is None else torch.from_numpy(target[part])
            parts.append(forward(model, provider, source_rows[part], binding, counts, desired))
        return cat(parts)

    initial_train = outputs(train_truth)

    def review(truth, initial_arm, clean, clamp=None):
        if clamp is None:
            return {"natural": stats(clean, truth)}
        return {"natural": stats(clean, truth), "clamped": stats(clamp, truth),
                "UP_projection": decomposition(clean, clamp, initial_arm, projection(model), factory, truth)}

    def train_panels(clean, clamp=None):
        report = {}
        for i, panel in enumerate(panels.price_panels()):
            batch = slice(i * BATCH, (i + 1) * BATCH)
            select = lambda values: {k: v[batch] for k, v in values.items()}
            report[str(panel["canonical_batch"])] = review(select(train_truth), select(initial_train),
                select(clean), clamp=None if clamp is None else select(clamp))
        return {"panel": report, "pooled": review(train_truth, initial_train, clean, clamp)}

    checkpoints = {}
    original = read(design["inputs"]["parent_scientific_plan"])
    for pin in plan["original_checkpoints"]:
        restore_original(model, pin, design["inputs"]["parent_scientific_plan"], original)
        natural = outputs(train_truth)
        clamped = outputs(train_truth, initial_train["session"]) if pin["cursor"] == 3694 else None
        checkpoints[str(pin["cursor"])] = train_panels(natural, clamped)
        need(core.state_sha(model.state_dict()) == read(pin["receipt"])["proof"]["model_state"], "ORIGINAL_IMMUTABLE")

    aux_plan, aux_docs = june._ablation_restore_inputs(validation, docs)
    checkpoint = torch.load(ins["aux0_checkpoint"]["path"], map_location="cpu", weights_only=True)
    for child, was_training in factory_modes:
        child.training = was_training
    auth = june._price_fact_dev_restore(model, checkpoint, aux_plan, aux_docs)
    aux_state = checkpoint["model_state"]
    del checkpoint
    model.eval()
    aux_train = train_panels(outputs(train_truth), outputs(train_truth, initial_train["session"]))
    train_report = {"initial_train": stats(initial_train, train_truth), "original_checkpoints": checkpoints,
                    "aux0_train": aux_train}
    train_ref = atomic_json(ROOT / "TRAIN_EVIDENCE.json", {"plan": plan_ref, **train_report})
    print(f"Five TRAIN panels complete: {train_ref['sha256']}", flush=True)
    load_model_state(model, factory_state, initial["factory"]["factory_state"]["state"])
    began_june = time.monotonic()
    initial_june = outputs(june_truth)
    initial_june_seconds = time.monotonic() - began_june
    print(f"INITIAL June gate measured in {initial_june_seconds:.1f}s", flush=True)
    load_model_state(model, aux_state, auth["full10_proof"]["model_state"])
    aux_june = outputs(june_truth)
    clamp_june = outputs(june_truth, initial_june["session"])
    archived["session"] = np.full(len(archived[UP]), read(ins["june_comparison"])["gates"]["ablation"]["local_post_attention_by_family"]["session_regime_encoder"])
    cpu_diff = {name: float(np.abs(aux_june[name] - archived[name]).max()) for name in (UP, NONZERO)}
    need(core.state_sha(model.state_dict()) == auth["full10_proof"]["model_state"]
         and not torch.cuda.is_initialized() and all(p.grad is None for p in model.parameters()),
         "AUX0_IMMUTABLE_NO_CUDA_OR_GRADIENTS")
    need(counts["NN_forwards"] == 5 * (1 + 3 + 1 + 2) + 3 * 63
         and counts["forward_rows"] == 96 * 5 * (1 + 3 + 1 + 2) + 3 * 6024, "EXACT_FORWARD_WORK")
    return {"train_evidence": train_ref, "initial_june": stats(initial_june, june_truth),
            "aux0_june": review(june_truth, initial_june, aux_june, clamp_june),
            "archived_GPU_June": stats(archived, june_truth), "CPU_vs_archived_GPU_max_abs_logits": cpu_diff,
            "initial_June_seconds": initial_june_seconds, "counts": counts}



def build_plan():
    def path(name):
        return EVIDENCE / name
    diagnosis_plan = {"path": str(path("M5_PRICE_FACT_LEARNING_DIAGNOSIS_20261212_002_PLAN.json")),
                      "sha256": "c5b61fbfd838ab1c989942e04590bc36dca1a1f2f8a2282308ee6576cb19b6ca"}
    june_plan = {"path": str(path("M5_PRICE_FACT_AUX0_MATCHED_DEV_20261212_002_PLAN.json")),
                 "sha256": "df930802936609d7999ccc5bd055ad08e1fe6345ee3e7d9367bdaf7958e9088d"}
    june_result = {"path": str(path("M5_PRICE_FACT_AUX0_MATCHED_DEV_20261212_002/RESULT.json")),
                   "sha256": "477d6baa1bfe5e31956aeb2aa00bba574b4c87a7eb942bbe0805390b1a8d2278"}
    design, validation, result = map(read, (diagnosis_plan, june_plan, june_result))
    initial_result = validation["inputs"]["initial_result"]
    initial = read(initial_result)
    manifest = read(design["inputs"]["parent_final_manifest"])
    member_hash = {item["path"]: item["sha256"] for item in manifest["files"]}
    originals = []
    for cursor, label in ((3328, "CURSOR003328"), (3584, "CURSOR003584"), (3694, "FINAL003694")):
        location = path("M5_PRICE_FACT_FULL_DAY_SCI_20261211_001")
        payload, receipt = str(location / (label + ".pt")), str(location / (label + "_RECEIPT.json"))
        originals.append({"cursor": cursor, "checkpoint": {"path": payload, "sha256": member_hash[payload]},
                          "receipt": {"path": receipt, "sha256": member_hash[receipt]}})
    owners = {key: BASE.ref(REPO / key)["sha256"] for key in validation["source_owners"]
              if key not in ("NEXT_RUN_POLICY.json", "CURRENT_HANDOVER.md")}
    for key, digest in validation["source_owners"].items():
        if key.startswith(("gx1/models/", "gx1/features/")):
            need(owners[key] == digest, "IMMUTABLE_MODEL_FEATURE_OWNER:" + key)
    self = Path(__file__).relative_to(REPO).as_posix()
    for key in (self, "gx1/audit/native_m5_low_adverse_gradient_diagnosis_v1.py",
                "gx1/contracts/native_m5_low_adverse_gradient_diagnosis_v1.py",
                "gx1/contracts/gx1_capped_execution_v1.py"):
        owners[key] = BASE.ref(REPO / key)["sha256"]
    return {"name": NAME, "commit": BASE.git("rev-parse", "HEAD"), "source_owners": owners,
            "execution": {"class": "producer", "device": "cpu", "memory": "12G", "swap": "512M",
                          "deadline_seconds": DEADLINE, "max_invocations": 1},
            "inputs": {"diagnosis_plan": diagnosis_plan, "june_plan": june_plan, "june_result": june_result,
                       "initial_result": initial_result, "initial_checkpoint": initial["initial_checkpoint"],
                       "feature_archive": validation["inputs"]["feature_archive"],
                       "train_truth": design["inputs"]["price_fact_target_arrays"],
                       "june_truth": result["target_arrays"], "june_certificate": result["target_certificate"],
                       "june_comparison": result["matched_comparison"],
                       "june_aux0_prediction": result["matched_ablation"]["prediction"]["arrays"],
                       "aux0_checkpoint": validation["inputs"]["ablation_checkpoint"]},
            "original_checkpoints": originals, "panels": panels.price_panels(),
            "hypotheses": ["Set only rowwise local session mass to INITIAL and renormalize other weights.",
                           "Measure residual UP projection including delta-b and W on INITIAL and clamped h.",
                           "Locate the rebound with original cursor 3328, 3584 and 3694 on the same five panels.",
                           "Measure AUX0 both ways on the entire existing June DEV support."],
            "fixed_scope": {"TRAIN_panels": 5, "June_DEV_rows": 6024, "TEST_rows": 0,
                            "optimizer_updates": 0, "normalization_or_calibration_fits": 0,
                            "threshold_or_checkpoint_selection": False}}


def atomic_json(path, document):
    _publish_bytes(path, (json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
    return BASE.ref(path)


def stream_sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def archive(label, refs, plan_ref):
    """Pack and independently read back each member from the final 3090 path."""
    prefix = EVIDENCE / (NAME + "_" + label)
    manifest = {"label": label, "plan": plan_ref,
                "members": [{**ref, "member": f"files/{i:04d}/{Path(ref['path']).name}"}
                            for i, ref in enumerate(refs)]}
    raw = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    archive_path = prefix.with_suffix(".tar.gz")
    temporary = Path("/tmp") / (prefix.name + ".tar.gz.staging")
    with temporary.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as bundle:
        import io
        entry = tarfile.TarInfo("MANIFEST.json")
        entry.size = len(raw)
        bundle.addfile(entry, io.BytesIO(raw))
        for item in manifest["members"]:
            bundle.add(item["path"], item["member"], recursive=False)
    os.link(temporary, archive_path)
    with archive_path.open("rb") as stream, tarfile.open(fileobj=stream, mode="r:gz") as bundle:
        member = bundle.next()
        need(member.name == "MANIFEST.json" and bundle.extractfile(member).read() == raw, "ARCHIVE_MANIFEST_READBACK")
        for wanted in manifest["members"]:
            member = bundle.next()
            need(member.name == wanted["member"] and member.isfile()
                 and stream_sha256(bundle.extractfile(member)) == wanted["sha256"],
                 "ARCHIVE_MEMBER_READBACK")
        need(bundle.next() is None, "ARCHIVE_EXACT_INVENTORY")
        os.fsync(stream.fileno())
    temporary.unlink()
    directory = os.open(EVIDENCE, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    manifest_ref = atomic_json(prefix.with_suffix(".manifest.json"), manifest)
    return atomic_json(prefix.with_suffix(".receipt.json"),
                       {"plan": plan_ref, "label": label, "manifest": manifest_ref,
                        "archive": BASE.ref(archive_path), "members_verified": len(refs),
                        "storage_scope": "local_3090", "independent_member_readback": True,
                        "fsync_file_and_parent": True, "separate_disk": False})


def finish(plan_ref, claim, result=None, error=None):
    value = {"plan": plan_ref, "claim": claim, "status": "COMPLETE" if error is None else "FAILED_CONSUMED",
             "result": result, "exit_code": int(error is not None), "test_data_used": False}
    if error is not None:
        value.update(error_type=type(error).__name__, error=str(error))
    return value


def self_test():
    base = torch.tensor([[0.2, 2.5, -0.2], [-0.8, 0.9, 0.3]])
    token = torch.tensor([[0.3, 1.4, 0.1], [-1.2, 0.4, 0.0]])
    target = torch.tensor([0.32, 0.64])
    before = (base + token).softmax(dim=1)
    after = (base + fixed_token_logit(base, token, 1, target)).softmax(dim=1)
    torch.testing.assert_close(after[:, 1], target)
    torch.testing.assert_close(after[:, 0] / after[:, 2], before[:, 0] / before[:, 2])
    sample = {UP: np.tile([[-1.0], [1.0], [-1.0]], (1, 288)),
              NONZERO: np.full((3, 288), 7.0), "session": np.array([0.1, 0.2, 0.3])}
    known = np.repeat([[True], [True], [False]], 288, axis=1)
    truth = {"net_price_known": known, "net_change_bps": np.tile([[-1.0], [1.0], [np.nan]], (1, 288))}
    score = stats(sample, truth)
    need(score["choices_DOWN_ZERO_UP_tie"] == [288, 0, 288, 0] and score["pair_weighted_UP_AUC"] == 1.0,
         "SYNTHETIC_MASKED_SCORES")
    need(finish({}, {}, result={})["status"] == "COMPLETE"
         and finish({}, {}, error=ValueError("probe"))["status"] == "FAILED_CONSUMED",
         "SYNTHETIC_TERMINAL_PATHS")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("prepare", "preflight", "source", "run", "final"))
    parser.add_argument("--sha")
    args = parser.parse_args()
    cap = require_capped_cpu_research_producer_execution()
    need(Path.cwd().resolve() == REPO and BASE.git("branch", "--show-current") == "work/gx1-current"
         and sys.dont_write_bytecode and torch.cuda.device_count() == 0 and not torch.cuda.is_initialized(), "EXACT_CAPPED_CPU_CURRENT")
    if args.phase == "prepare":
        self_test()
        print(atomic_json(PLAN, build_plan()), flush=True)
        return
    plan_ref = {"path": str(PLAN), "sha256": args.sha}
    plan = read(plan_ref)
    policy_ref = BASE.ref(POLICY)
    policy = read(policy_ref)
    need(all(policy.get(key) is False for key in BASE.CLOSED_FLAGS), "TRAINING_FLAGS_CLOSED")
    gate = policy["current_work"]["direction_low_adverse_work"]["price_fact_session_gate"]
    need(gate["plan"] == plan_ref and gate["training_authorized"] is False and gate["TEST_authorized"] is False,
         "EXACT_POLICY_SCOPE")
    need(plan == build_plan(), "SOURCE_AND_PLAN_BOOKEND")
    if args.phase == "final":
        terminal = json.loads((ROOT / "TERMINAL.json").read_text())
        need(terminal["plan"] == plan_ref and terminal["status"] in ("COMPLETE", "FAILED_CONSUMED"),
             "ONE_USE_TERMINAL")
        print(archive("FINAL", [BASE.ref(p) for p in sorted(ROOT.iterdir())], plan_ref), flush=True)
        return
    need(not ROOT.exists(), "FRESH_ONE_USE")
    prepared = evidence(plan)
    self_test()
    if args.phase == "preflight":
        need(gate["status"] == "PREPARED_NOT_ADMITTED", "PREFLIGHT_CLOSED")
        print("PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL", flush=True)
        return
    preflight = read(gate["preflight"])
    need(preflight == {"plan": plan_ref, "status": "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL"},
         "EXACT_CLOSED_PREFLIGHT_RECEIPT")
    if args.phase == "source":
        need(gate["status"] == "PREPARED_NOT_ADMITTED", "SOURCE_CLOSED")
        refs = [plan_ref, policy_ref, gate["preflight"], *[{"path": str(REPO / key), "sha256": digest}
                for key, digest in sorted(plan["source_owners"].items())]]
        refs += [ref for ref in plan["inputs"].values() if ref["path"].endswith(".json")]
        refs += [item["receipt"] for item in plan["original_checkpoints"]]
        print(archive("SOURCE", refs, plan_ref), flush=True)
        return
    need(gate["status"] == "ADMITTED_ONE_USE" and gate["remaining_invocations"] == 1
         and policy["current_work"]["active_plan"] == plan_ref, "RUN_EXACT_ONE_USE")
    source = read(gate["source_archive"])
    need(source["plan"] == plan_ref and source["label"] == "SOURCE"
         and source["independent_member_readback"] is source["fsync_file_and_parent"] is True,
         "LOCAL_SOURCE_VERIFIED")
    payloads = {key: ref for key, ref in plan["inputs"].items() if not ref["path"].endswith(".json")}
    payloads.update({str(item["cursor"]): item["checkpoint"] for item in plan["original_checkpoints"]})
    guard = diagnosis.price_payload_guard({"inputs": payloads, "payload_keys": list(payloads)})
    ROOT.mkdir()
    claim = atomic_json(ROOT / "CLAIM.json", {"plan": plan_ref, "policy": policy_ref, "pid": os.getpid(),
                                            "capped_execution": cap})
    def forbidden(*_args, **_kwargs):
        raise RuntimeError("FROZEN_CPU_AUDIT_FORBIDS_TRAINING_OR_MODEL_WRITES")
    def timeout(_signum, _frame):
        raise TimeoutError("FROZEN_CPU_AUDIT_DEADLINE")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(DEADLINE)
    before = time.monotonic()
    try:
        for ref in payloads.values():
            need(BASE.ref(ref["path"]) == ref, "PINNED_PAYLOAD_BEFORE")
        with patch.object(torch.optim.Optimizer, "__init__", forbidden), patch.object(torch.Tensor, "backward", forbidden), \
             patch.object(torch.autograd, "backward", forbidden), patch.object(torch.autograd, "grad", forbidden), \
             patch.object(torch, "save", forbidden):
            measured = execute(plan, prepared, plan_ref)
        for ref in payloads.values():
            need(BASE.ref(ref["path"]) == ref, "PINNED_PAYLOAD_AFTER")
        need(guard["denied_attempts"] == 0 and BASE.ref(POLICY) == policy_ref and plan == build_plan(),
             "PAYLOAD_POLICY_SOURCE_BOOKENDS")
        result = atomic_json(ROOT / "RESULT.json", {"plan": plan_ref, "elapsed_seconds": time.monotonic() - before,
                             "measured": measured, "payload_guard": guard, "test_data_used": False, "updates": 0})
        terminal = finish(plan_ref, claim, result=result)
    except BaseException as exc:
        atomic_json(ROOT / "TERMINAL.json", finish(plan_ref, claim, error=exc))
        raise
    finally:
        signal.alarm(0)
    atomic_json(ROOT / "TERMINAL.json", terminal)
    print(terminal, flush=True)


def sys_dont_write():
    import sys
    return sys.dont_write_bytecode


if __name__ == "__main__":
    main()
