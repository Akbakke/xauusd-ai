"""One H1-priority continuation versus the already trained SCI002 continuation."""

from pathlib import Path

import numpy as np

from gx1.audit import native_m5_price_fact_whole_h1_bar_readout_v1 as bars
from gx1.audit import native_m5_price_fact_whole_h1_scientific_scores_v1 as scores
from gx1.audit import native_m5_price_fact_whole_h1_train_work_v1 as whole
from gx1.audit import native_m5_price_fact_whole_h1_persistence_work_v1 as persist
from gx1.audit import native_m5_price_fact_later_readout_run_v1 as archive

START, STOP = 256, 512
SCORE_MONTHS = ("2022-01", "2022-02", "2022-03")
SCORE_DISTINCT_BARS = 787
METHOD = "price_gradient_projected_away_from_certified_whole_H1_on_conflict_v1"
CAPSULE = "PROJECTED_CURSOR000512"
BASELINE_FORECAST = "BASELINE_SCORE.npz"
PROJECTED_FORECAST = "PROJECTED_SCORE.npz"
PERSISTENCE = "M5_PRICE_FACT_WHOLE_H1_PERSISTENCE_20261216_001"
COUNTERFACTUAL = "M5_WHOLE_H1_ADAMW_CONFLICT_20261216_001"
host, train, price = bars.host, whole.train, whole.price
frozen = whole.frozen


def _need(flag, detail):
    if not bool(flag):
        raise ValueError("WHOLE_H1_CONFLICT_PAIR_" + detail)


def _consumed(policy, name):
    lane = policy[name.lower()]
    _need(lane["state"] == "COMPLETE_CONSUMED" and lane["remaining_invocations"] == 0, "SOURCE_CONSUMED")
    return archive.source_receipts(name, lane["terminal"], lane["FINAL_backup"])


def bindings():
    """Authenticate the original lineage and matched references without array access."""
    policy = host.read(host.file_ref(host.POLICY))
    parent, members, refs = archive.source_receipts(bars.SCI, bars.TERMINAL, bars.FINAL)
    _need(parent["measured"]["counts"]["optimizer_updates"] == whole.PACKETS, "ORIGINAL_SIGNED_EPOCH")
    measured = parent["measured"]
    steps = measured["steps"]
    _need(measured["TRAIN_only"] is True and measured["test_data_used"] is False
          and measured["strict_prefix_restore_verified"] is True and len(steps) == whole.PACKETS
          and measured["strict_prefix_restore"]["cursor"] == START, "ORIGINAL_SCI002_PREFIX")
    old_inputs = host.read(parent["plan"])["inputs"]
    original = whole.prepare(old_inputs)
    input_refs = {key: value for key, value in old_inputs.items() if key != "initial_prediction"}
    parents = [*refs, *[original["aux0"]["inputs"][key] for key in
               (*whole.mechanics.MODEL_DOCUMENTS, *whole.mechanics.INITIAL_DOCS, "feature_snapshot")]]
    capsules = {}
    for cursor, role in ((START, "start"), (STOP, "baseline")):
        capsule = measured["checkpoints"][f"CURSOR{cursor:06d}"]
        receipt = host.read(capsule["receipt"])
        _need(receipt == capsule["receipt_document"] and receipt["checkpoint"] == capsule["checkpoint"]
              and receipt["cursor"] == cursor and receipt["plan"] == parent["plan"]
              and receipt["selected_canonical_batches"] == [] and set(receipt["proof"]) == frozen.FULL10
              and all(members.get(capsule[key]["path"]) == capsule[key]["sha256"] for key in ("receipt", "checkpoint")),
              "AUTHENTIC_SCI002_CAPSULE")
        input_refs.update({role + "_checkpoint": capsule["checkpoint"], role + "_receipt": capsule["receipt"]})
        parents.append(capsule["receipt"])
        capsules[role] = capsule
    price_reference, _, price_refs = _consumed(policy, PERSISTENCE)
    level_reference, _, level_refs = _consumed(policy, COUNTERFACTUAL)
    control = price_reference["measured"]
    trial = level_reference["measured"]
    _need(control["distinct_H1_bars"] == bars.DISTINCT_BARS and control["test_data_used"] is False
          and trial["optimizer_updates"] == 0 and trial["counts"]["stateless_proposal_forwards"] == 12
          and trial["test_data_used"] is False, "AUTHENTIC_FROZEN_CONTROL")
    supports = [control["per_UTC_issue_month"][month]["frozen_TRAIN_prior"] for month in SCORE_MONTHS]
    _need(tuple((item["true_negative_count"], item["true_positive_count"]) for item in supports)
          == ((130, 134), (91, 134), (135, 163)), "EXACT_Q1_PHYSICAL_H1_SUPPORT")
    parents.extend([*price_refs, *level_refs, *[ref for ref in input_refs.values() if Path(ref["path"]).suffix==".json"]])
    return input_refs, parents, {"original": original, "original_inputs": old_inputs, "parent": parent,
                                "capsules": capsules, "controls": control}


def _context(prepared, counts, device):
    inputs, source = prepared["original_inputs"], prepared["original"]
    aux0, docs = source["aux0"], source["docs"]
    target, truth, known, up = whole._load_train(inputs, source)
    provider = frozen._load_provider(aux0, counts)
    stats = docs["price_fact_fit_statistics"]
    import torch

    return {"target": target, "rows": whole.ROWS, "provider": provider, "input_binding": docs["input_binding"],
            "h1_known": known, "h1_up": up, "price_truth": truth, "price_statistics": stats,
            "observations": source["labels"]["observation_contracts"],
            "price_rms": torch.as_tensor(stats["RMS_bps_float64"], dtype=torch.float64, device=device)}


def _score_axis(ctx, control):
    issue, source = (ctx["target"][key] for key in bars.AXES)
    state = ctx["target"]["state_truth"]
    all_months = issue.astype("datetime64[ns]").astype("datetime64[M]").astype(str)
    selected, starts, _ = bars._earliest_certified_by_bar(issue, state["target_start_ns"][:, bars.H1],
                                                         ctx["h1_up"], ctx["h1_known"])
    hashes = {key: bars.digest(value) for key, value in zip(persist.SELECTED_PROOFS,
              (starts, issue[selected], source[selected]), strict=True)}
    _need(hashes == control["selection_proof"], "SAME_PHYSICAL_H1_REFERENCE_COHORT")
    scored = np.flatnonzero(np.isin(all_months, SCORE_MONTHS))
    take = selected[np.isin(all_months[selected], SCORE_MONTHS)]
    fit_end = STOP * whole.BATCH
    price_matures = int(issue[fit_end-1]) + 1440 * 60_000_000_000
    mature_h1 = state["validity_ns"][:fit_end, bars.H1][ctx["h1_known"][:fit_end]]
    _need(len(scored) and len(take) and scored[0] >= fit_end and
          max(price_matures, int(mature_h1.max())) < int(issue[scored[0]]), "FIT_LABELS_MATURE_BEFORE_SCORE")
    _need(len(take) == SCORE_DISTINCT_BARS, "EXACT_Q1_BAR_COUNT")
    return scored, take


def _restore(model, optimizer, prepared, runtime, role, counts):
    import torch

    capsule = prepared["capsules"][role]
    receipt = capsule["receipt_document"]
    ref = capsule["checkpoint"]
    _need(host.file_ref(Path(ref["path"])) == ref, "CAPSULE_FILE_BEFORE")
    payload = torch.load(ref["path"], map_location="cpu", weights_only=True)
    parent = prepared["parent"]
    trajectory = parent["measured"]["trajectory"]
    _need(payload["steps"] == parent["measured"]["steps"][:receipt["cursor"]], "SIGNED_ORIGINAL_STEP_PREFIX")
    train.strict_restore(model, optimizer, payload, trajectory=trajectory, original_plan_ref=parent["plan"],
                         expected_cursor=receipt["cursor"], current_runtime=runtime,
                         expected_state_proof=receipt["proof"],
                         optimizer_parameter_names=trajectory["optimizer_parameter_names"])
    _need(price._old()._outside(model) == receipt["outside"]
          and host.file_ref(Path(ref["path"])) == ref, "CAPSULE_OUTSIDE_AND_FILE_AFTER")
    counts["checkpoint_loads"] += 1
    counts["model_restores"] += 1
    return payload["steps"], payload["scores"], trajectory


def _score(model, ctx, axis, controls, counts, root, filename, *, require_q1_reference=True,
           existing_forecast=None):
    import torch

    scored, take = axis
    issue, source = (ctx["target"][key] for key in bars.AXES)
    chosen = np.searchsorted(scored, take)
    _need(np.array_equal(scored[chosen], take), "EXACT_DISTINCT_TO_PRICE_ISSUE_JOIN")
    keys = ("side_logits", "activity_logits", "certifiability_logits")
    logits = {key: np.empty((len(scored), len(whole.mechanics.h1.TIMEFRAMES)), dtype=np.float32) for key in keys}
    votes = np.zeros((3, 288), dtype=np.int64)
    totals = np.zeros((3, 288), dtype=np.float64)
    rms = np.array(ctx["price_statistics"]["RMS_bps_float64"], dtype=np.float64)
    old = price._old()
    before, outside = old._state(model), old._outside(model)
    try:
        model.eval()
        with torch.inference_mode():
            for lo in range(0, len(scored), whole.BATCH):
                subset = scored[lo:lo + whole.BATCH]
                output = price._price_forward(model, ctx, subset, counts)
                for key in keys:
                    logits[key][lo:lo + len(subset)] = output[key].cpu().numpy()
                packet = {key: output[key].cpu().numpy() for key in whole.objective.PRICE_FACT_OUTPUT_KEYS}
                v, t = scores._price_batch(ctx["price_truth"]["net_change_bps"][subset],
                                          ctx["price_truth"]["net_price_known"][subset], packet, rms)
                votes += v
                totals += t
    finally:
        for name, module in model.named_modules():
            module.training = before["modes"][name]
    _need(old._state(model) == before and old._outside(model) == outside, "FROZEN_SCORE_NONMUTATION")
    pack = {"issue_ns": issue[scored], "source_rows": source[scored], **logits}
    truth = ctx["target"]["state_truth"]
    observed = bars.support.objective._joint_state_path_masks(
        truth, rows=len(issue), fold_upper_ns=bars.support.UPPER_NS,
        observation_contracts=ctx["observations"], observation_role="TRAIN")
    h1 = bars.H1
    activity = truth["activity"][scored, h1]
    a, c, side = (observed[k][scored, h1] for k in ("A", "C", "S"))
    support = {"QUIET": int((a & ~activity).sum()), "ACTIVITY_UNKNOWN": int((~a).sum()),
               "ACTIVE_SIDE_UNKNOWN": int((c & ~side).sum()), "ACTIVE_OBSERVATION_UNKNOWN": int((a & activity & ~c).sum()),
               "CERTIFIED_UP": int(ctx["h1_up"][scored].sum()), "CERTIFIED_DOWN": int((side & ~ctx["h1_up"][scored]).sum())}
    _need(sum(support.values()) == len(scored), "DISJOINT_TRUE_H1_ISSUE_SUPPORT")
    probabilities = {name: {label: float(probability[mask].mean()) if mask.any() else None for label, mask in groups.items()}
                     for name, probability, groups in (
                         ("P_QUIET", np.exp(-np.logaddexp(0.0, logits["activity_logits"][:, h1].astype(np.float64))),
                          {"true_QUIET": a & ~activity, "true_ACTIVE": a & activity}),
                         ("P_SIDE_CERTIFIED", np.exp(-np.logaddexp(0.0, -logits["certifiability_logits"][:, h1].astype(np.float64))),
                          {"true_UNKNOWN_given_observed_active": c & ~side, "true_CERTIFIED": side}))}
    if existing_forecast is None:
        saved = old._publish_direction_path_npz(root, filename, pack)
    else:
        _need(Path(existing_forecast["path"]).name == filename, "EXACT_EXISTING_FORECAST_NAME")
        headers = {key: {"shape": list(array.shape), "dtype": array.dtype.str, "sha256": bars.digest(array)}
                   for key, array in pack.items()}
        # The existing immutable forecast must match every restored state logit bit;
        # the new forwards recover the unpublished 288-horizon price scores.
        bars.decode_selected(existing_forecast, headers, tuple(pack))
        saved = {"arrays": existing_forecast, "array_headers": headers}
    summary = bars._score_selection(pack["side_logits"][chosen, bars.H1], ctx["h1_up"][take], pack["issue_ns"][chosen],
                                    controls["frozen_TRAIN_prior_P_UP"])
    if require_q1_reference:
        for month in SCORE_MONTHS:
            _need(summary["per_UTC_issue_month"][month]["frozen_TRAIN_prior"] ==
                  controls["per_UTC_issue_month"][month]["frozen_TRAIN_prior"], "EXACT_MONTHLY_CAUSAL_REFERENCE_SUPPORT")
    counts["score_calls"] += 1
    return {"forecast": saved, "H1": summary, "true_H1_issue_support": support, "H1_state_probabilities": probabilities, "price": scores._price_cell(len(scored) * 288, votes.sum(axis=1), totals.sum(axis=1)),
            "price_by_horizon": [scores._price_cell(len(scored), v, t) for v, t in zip(votes.T, totals.T, strict=True)]}


def run(inputs, *, runtime, binding, root, source_owners):
    """Extend only the projected arm, score both endpoints on disjoint original TRAIN months."""
    import torch

    expected_inputs, _, prepared = bindings()
    _need(inputs == expected_inputs and not torch.cuda.is_initialized(), "EXACT_PENDING_NATIVE_INPUTS")
    counts = dict.fromkeys(whole.COUNT_KEYS, 0)
    aux0, docs = (prepared["original"][key] for key in ("aux0", "docs"))
    live = whole.cuda_owner.future_cuda_seed_and_runtime({"recipe": aux0["recipe"], "metadata": {"runtime": runtime}})
    device = torch.device(live["device"])
    ctx = _context(prepared, counts, device)
    scored, chosen = _score_axis(ctx, prepared["controls"])
    fit = np.arange(START * whole.BATCH, STOP * whole.BATCH, dtype=np.int64)
    joined = np.concatenate((fit, scored))
    proof = frozen._qualify_provider(ctx["provider"], ctx["target"]["issue_ns"][joined],
                                    ctx["target"]["source_rows"][joined], docs["normalization"], ctx["input_binding"])
    model = price._build_price_model(aux0, docs, {}, device)
    counts["model_constructions"] += 1
    optimizer = torch.optim.AdamW(model.trainable_parameters(), **aux0["recipe"]["optimizer"])
    counts["optimizer_constructions"] += 1
    _restore(model, optimizer, prepared, runtime, "baseline", counts)
    baseline = _score(model, ctx, (scored, chosen), prepared["controls"], counts, root, BASELINE_FORECAST)
    steps, checkpoint_scores, trajectory = _restore(model, optimizer, prepared, runtime, "start", counts)
    parent_ref = prepared["parent"]["plan"]
    updated_trajectory = {**trajectory, "whole_h1_shared_gradient_projection": {
        "method": METHOD, "parent_plan": parent_ref, "start_checkpoint": inputs["start_checkpoint"],
        "original_checkpoint_trajectory_through": START, "source_owners": source_owners}}
    h1_steps = steps[-1]["h1_optimizer_step"]
    parameters = whole._readout_parameters(model)
    known_counts = prepared["original"]["labels"]["h1_known_per_batch"]["S"]
    comparison_steps = prepared["parent"]["measured"]["steps"]
    for index in range(START, STOP):
        take = np.arange(index * whole.BATCH, (index + 1) * whole.BATCH, dtype=np.int64)
        step = whole._step(model, optimizer, ctx, parameters, take, counts, index=index,
                          h1_before=h1_steps, expected_known=known_counts[index], h1_priority=True)
        _need(all(step[key] == comparison_steps[index][key] for key in
            ("rows", "issue_ns_sha256", "source_rows_sha256", "h1_known", "h1_DOWN", "h1_UP",
             "h1_optimizer_step", "price_optimizer_step", "observed_denominator")), "EXACT_MATCHED_FIT_SUPPORT")
        steps.append(step)
        h1_steps = step["h1_optimizer_step"]
    _need(counts["optimizer_updates"] == STOP - START and len(steps) == STOP, "EXACT_PROJECTED_CONTINUATION_BUDGET")
    saved = price._old().previous._checkpoint(model, optimizer, updated_trajectory, binding, STOP, steps,
                                              checkpoint_scores, live, root, CAPSULE, counts)
    receipt = saved["receipt_document"]
    candidate = torch.load(receipt["checkpoint"]["path"], map_location="cpu", weights_only=True)
    counts["checkpoint_loads"] += 1
    train.strict_restore(model, optimizer, candidate, trajectory=updated_trajectory, original_plan_ref=binding,
                         expected_cursor=STOP, current_runtime=runtime, expected_state_proof=receipt["proof"],
                         optimizer_parameter_names=updated_trajectory["optimizer_parameter_names"])
    counts["model_restores"] += 1
    live_after = train.make_checkpoint(model, optimizer, trajectory=updated_trajectory, original_plan_ref=binding,
                                      lane="scientific", cursor=STOP, steps=steps, scores=checkpoint_scores,
                                      producer_runtime=live, optimizer_parameter_names=updated_trajectory["optimizer_parameter_names"])
    _need(train.checkpoint_proof(live_after) == receipt["proof"]
          and price._old()._outside(model) == receipt["outside"], "PROJECTED_CHECKPOINT_FULL10_ROUNDTRIP")
    del candidate, live_after
    projected = _score(model, ctx, (scored, chosen), prepared["controls"], counts, root, PROJECTED_FORECAST)
    _need(counts["score_calls"] == 2 and baseline["price"]["known_count"] == projected["price"]["known_count"],
          "SCORE_BOTH_ARMS_IDENTICAL_SUPPORT")
    return {"method": METHOD, "counts": counts, "fit_batches": [START, STOP], "score_months": list(SCORE_MONTHS),
            "score_issue_rows": int(scored.size), "score_distinct_H1_bars": int(chosen.size),
            "original_checkpoint": inputs["start_checkpoint"], "baseline_end_checkpoint": inputs["baseline_checkpoint"],
            "projected_end_checkpoint": saved, "strict_candidate_restore_verified": True, "projection_steps": steps[START:], "input_qualification": proof,
            "scores": {"baseline": baseline, "projected": projected},
            "frozen_per_month_controls": {month: {key: prepared["controls"]["per_UTC_issue_month"][month][key] for key in
                ("frozen_TRAIN_prior", persist.ARM)} for month in SCORE_MONTHS},
            "test_data_used": False, "DEV_rows": 0, "TRAIN_only": True}
