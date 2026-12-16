"""One repeat of the same 256 native five-side TRAIN visits."""

from pathlib import Path

import numpy as np

from gx1.audit import native_m5_five_side_pair_work_v1 as five

pair, whole, bar = five.pair, five.whole, five.bar
host, train, price, frozen = five.host, five.train, five.price, five.frozen
EXTRA = five.EXTRA
PARENT = "M5_PRICE_FACT_AUX0_FIVE_SIDE_SCOUT_20261216_001"
PARENT_RESULT_SHA256 = "d09fc5ef5a5e5d51bf50733fbbae9fbc6b27af2b6bb93678f2572de084afd57d"
PARENT_CHECKPOINT_SHA256 = "d2cb39b44a0dd07e118fa3e9353985dddf5c8afe8ca590beaf8f83206a90297e"
PARENT_RECEIPT_SHA256 = "1144c02ea59e0ff1fd056f5790b087cc00e0342b5fffc6c6e7e391878acbe5c3"
METHOD = "repeat_five_certified_whole_bar_S_256_512_v1"
SOURCE_START, SOURCE_STOP = pair.START, pair.STOP
START, STOP = SOURCE_STOP, SOURCE_STOP + (SOURCE_STOP - SOURCE_START)
CAPSULE = "FIVE_SIDE_REPLAY_CURSOR000768"
REPLAY_FIT = "FIVE_SIDE_REPLAY_FIT.npz"
REPLAY_SCORE = "FIVE_SIDE_REPLAY_SCORE.npz"
EXTRA_UPDATES = {"M5": 256, "M15": 256, "H4": 236, "D1": 185}
MATCHED_STEP_KEYS = ("rows", "issue_ns_sha256", "source_rows_sha256", "h1_known", "h1_DOWN",
                     "h1_UP", "observed_denominator", "extra_side_support")


def _need(ok, detail):
    if not bool(ok):
        raise ValueError("FIVE_CERTIFIED_SIDE_REPLAY_" + detail)


def bindings():
    """Bind the consumed five-side capsule and metadata-only baseline scores."""
    original_inputs, original_parents, prepared = five.bindings()
    policy = host.read(host.file_ref(host.POLICY))
    lane = policy[PARENT.lower()]
    _need(lane["result"]["sha256"] == PARENT_RESULT_SHA256, "EXACT_PARENT_RESULT")
    source, members, parents = pair._consumed(policy, PARENT)
    _need(members.get(lane["result"]["path"]) == PARENT_RESULT_SHA256
          and host.read(source["plan"])["inputs"] == original_inputs, "EXACT_PARENT_PLAN")
    measured = source["measured"]
    capsule = measured["candidate_checkpoint"]
    receipt = host.read(capsule["receipt"])
    _need(receipt == capsule["receipt_document"] and receipt["plan"] == source["plan"]
          and receipt["checkpoint"] == capsule["checkpoint"]
          and capsule["checkpoint"]["sha256"] == PARENT_CHECKPOINT_SHA256
          and capsule["receipt"]["sha256"] == PARENT_RECEIPT_SHA256
          and receipt["cursor"] == START and receipt["selected_canonical_batches"] == []
          and set(receipt["proof"]) == frozen.FULL10
          and all(members.get(capsule[key]["path"]) == capsule[key]["sha256"]
                  for key in ("checkpoint", "receipt")), "EXACT_ARCHIVED_CURSOR512")
    _need(measured["method"] == five.METHOD and measured["fit_batches"] == [SOURCE_START, SOURCE_STOP]
          and measured["fit_issue_rows"] == (SOURCE_STOP - SOURCE_START) * whole.BATCH
          and measured["score_months"] == list(pair.SCORE_MONTHS) and measured["score_issue_rows"] == 17627
          and source["optimizer_updates"] == measured["counts"]["optimizer_updates"] == SOURCE_STOP - SOURCE_START
          and measured["extra_head_optimizer_updates"] == EXTRA_UPDATES
          and measured["strict_candidate_restore_verified"] is measured["TRAIN_only"] is True
          and measured["DEV_rows"] == 0 and measured["test_data_used"] is False, "EXACT_PARENT_SCOPE")
    for key in ("fit_candidate", "Q1_candidate"):
        forecast = measured["forecasts"][key]
        ref = forecast["arrays"]
        _need(members.get(ref["path"]) == ref["sha256"]
              and set(forecast["array_headers"]) == set(five.FORECAST_KEYS), "ARCHIVED_BASELINE_FORECAST:" + key)

    first_steps = prepared["parent"]["measured"]["steps"][:SOURCE_START]
    original_fit = measured["fit_steps"]
    expected = prepared["expected"]
    _need(len(original_fit) == SOURCE_STOP - SOURCE_START and all(
        step["logical_index"] == step["canonical_batch"] == SOURCE_START + offset
        and step["rows"] == whole.BATCH and step["optimizer_update_applied"] is True
        and step["extra_side_support"] == {tf: expected[tf][offset] for tf in EXTRA}
        and {kind: step["h1_" + kind] for kind in ("known", "DOWN", "UP")} == expected["H1"][offset]
        for offset, step in enumerate(original_fit)), "PARENT_SUPPORT_EQUALS_FIT_AUDIT")
    trajectory = {**prepared["parent"]["measured"]["trajectory"], "whole_five_tf_side_continuation": {
        "method": five.METHOD, "start_cursor": SOURCE_START, "stop_cursor": SOURCE_STOP,
        "support_result": original_inputs["five_tf_support"],
        "extra_update_flags": {tf: [row["known"] > 0 for row in expected[tf]] for tf in EXTRA},
    }}
    prefix = first_steps + original_fit
    historical_roles = {"start_checkpoint", "start_receipt", "baseline_checkpoint", "baseline_receipt", "baseline_score"}
    inputs = {key: ref for key, ref in original_inputs.items() if key not in historical_roles}
    inputs.update(replay_checkpoint=capsule["checkpoint"], replay_receipt=capsule["receipt"])
    return inputs, [*original_parents, *parents, capsule["receipt"]], {
        **prepared, "prefix": prefix, "capsule": capsule, "trajectory": trajectory, "reference": measured,
    }


def _replay_trajectory(trajectory, parent_receipt):
    return {**trajectory, "whole_five_tf_side_replay": {
        "method": METHOD, "start_cursor": START, "stop_cursor": STOP,
        "source_start_cursor": SOURCE_START, "source_stop_cursor": SOURCE_STOP,
        "parent_checkpoint_receipt": parent_receipt,
    }}


def _strict_load(model, optimizer, capsule, trajectory, steps, runtime, counts):
    import torch

    receipt = capsule["receipt_document"]
    ref = capsule["checkpoint"]
    _need(receipt["checkpoint"] == ref and receipt["cursor"] == len(steps)
          and host.file_ref(Path(ref["path"])) == ref, "CAPSULE_FILE_BEFORE")
    _need(train.core.state_sha(steps) == receipt["proof"]["steps"]
          and train.core.state_sha(trajectory) == receipt["proof"]["trajectory"],
          "SIGNED_STEPS_AND_TRAJECTORY_BEFORE_PAYLOAD")
    saved = torch.load(ref["path"], map_location="cpu", weights_only=True)
    _need(saved["steps"] == steps, "SIGNED_STEPS_BEFORE_RESTORE")
    position = train.strict_restore(model, optimizer, saved, trajectory=trajectory, original_plan_ref=receipt["plan"],
                                    expected_cursor=receipt["cursor"], current_runtime=runtime,
                                    expected_state_proof=receipt["proof"],
                                    optimizer_parameter_names=trajectory["optimizer_parameter_names"])
    _need(price._old()._outside(model) == receipt["outside"]
          and host.file_ref(Path(ref["path"])) == ref, "CAPSULE_OUTSIDE_AND_FILE_AFTER")
    counts["checkpoint_loads"] += 1
    counts["model_restores"] += 1
    return saved["steps"], saved["scores"], position


def _publish_replay(model, optimizer, updated, binding, runtime, live, root, steps, scores, counts):
    old = price._old()
    before, outside = old._state(model), old._outside(model)

    def snapshot():
        return train.make_checkpoint(model, optimizer, trajectory=updated, original_plan_ref=binding,
                                     lane="scientific", cursor=STOP, steps=steps, scores=scores,
                                     producer_runtime=live, optimizer_parameter_names=updated["optimizer_parameter_names"])

    saved = old.previous._checkpoint(model, optimizer, updated, binding, STOP, steps, scores, live,
                                     root, CAPSULE, counts)
    receipt = saved["receipt_document"]
    proof = receipt["proof"]
    _need(proof == train.checkpoint_proof(snapshot()), "TERMINAL_REPLAY_LIVE_BEFORE_RESTORE")
    _, _, position = _strict_load(model, optimizer, saved, updated, steps, runtime, counts)
    _need(position["logical_cursor"] == position["optimizer_updates"] == STOP
          and position["scoped_replay_terminal"] == 1 and position["next_batch_in_pass"] == -1
          and train.checkpoint_proof(snapshot()) == proof and old._state(model) == before
          and old._outside(model) == outside, "TERMINAL_REPLAY_FULL10")
    return saved


def _repeat_steps(model, optimizer, ctx, parameters, fit, counts, steps, masks, expected, original_extra_steps):
    source = steps[SOURCE_START:SOURCE_STOP]
    _need(len(steps) == START and len(fit) == len(source) * whole.BATCH, "REPLAY_INTERVAL")
    issue, source_rows = (ctx["target"][key] for key in bar.AXES)
    up = ctx["target"]["state_truth"]["side_up"]
    takes = fit.reshape((len(source), whole.BATCH))
    for take, previous in zip(takes, source, strict=True):
        _need(np.array_equal(take, np.arange(previous["canonical_batch"] * whole.BATCH,
                                             (previous["canonical_batch"] + 1) * whole.BATCH))
              and frozen.digest(issue[take]) == previous["issue_ns_sha256"]
              and frozen.digest(source_rows[take]) == previous["source_rows_sha256"], "REPLAY_SOURCE_BEFORE_UPDATE")
    h1_before = steps[-1]["h1_optimizer_step"]
    extra_before = original_extra_steps.copy()
    for relative, (take, previous) in enumerate(zip(takes, source, strict=True)):
        logical = START + relative
        update = whole._step(model, optimizer, ctx, parameters, take, counts, index=logical,
                             canonical_batch=SOURCE_START + relative, h1_before=h1_before,
                             expected_known=expected["H1"][relative]["known"], extra_side={
                                 "known": masks["S"][take], "up": up[take], "before": extra_before,
                                 "expected": {tf: expected[tf][relative] for tf in EXTRA},
                             })
        _need(update["logical_index"] == logical and update["canonical_batch"] == previous["canonical_batch"]
              and update["optimizer_update_applied"] is True and update["price_optimizer_step"] == logical + 1
              and not update["extra_side_gradient_witness"]
              and all(update[key] == previous[key] for key in MATCHED_STEP_KEYS), "REPLAY_MATCHED_STEP_SUPPORT")
        for tf in EXTRA:
            extra_before[tf] += int(expected[tf][relative]["known"] > 0)
        h1_before = update["h1_optimizer_step"]
        steps.append(update)
    increments = {tf: extra_before[tf] - original_extra_steps[tf] for tf in EXTRA}
    _need(len(steps) == STOP and increments == EXTRA_UPDATES, "REPLAY_EXACT_INCREMENTAL_SLOTS")
    return increments


def _check_score_support(actual, baseline):
    for tf in five.TIMEFRAMES:
        old, new = baseline[tf], actual[tf]
        old_side, new_side = old["side"], new["side"]
        rank_keys = ("comparable_pairs", "supported_months")
        _need(old["true_issue_support"] == new["true_issue_support"]
              and all(old_side["within_UTC_issue_month"][k] == new_side["within_UTC_issue_month"][k] for k in rank_keys)
              and old_side["pooled"]["frozen_TRAIN_prior"] == new_side["pooled"]["frozen_TRAIN_prior"]
              and {k: v["frozen_TRAIN_prior"] for k, v in old_side["per_UTC_issue_month"].items()}
              == {k: v["frozen_TRAIN_prior"] for k, v in new_side["per_UTC_issue_month"].items()},
              "MATCHED_FROZEN_SUPPORT:" + tf)


def run(inputs, *, runtime, binding, root, source_owners):
    """Replay the exact native visits once and score both existing TRAIN cohorts."""
    import torch

    expected_inputs, _, prepared = bindings()
    _need(inputs == expected_inputs and not torch.cuda.is_initialized(), "EXACT_NATIVE_SCOPE_BEFORE_GPU")
    counts = dict.fromkeys(whole.COUNT_KEYS, 0)
    aux0, docs = (prepared["original"][key] for key in ("aux0", "docs"))
    live = whole.cuda_owner.future_cuda_seed_and_runtime({"recipe": aux0["recipe"], "metadata": {"runtime": runtime}})
    device = torch.device(live["device"])
    ctx = pair._context(prepared, counts, device)
    controls = prepared["controls"]
    scored, q1_h1 = pair._score_axis(ctx, controls)
    fit = np.arange(SOURCE_START * whole.BATCH, SOURCE_STOP * whole.BATCH, dtype=np.int64)
    masks, choices = five._side_cohorts(ctx, prepared, fit, scored)
    reference = prepared["reference"]
    for key, rows in (("fit_candidate", fit), ("Q1_candidate", scored)):
        axis_headers = reference["forecasts"][key]["array_headers"]
        _need(all(axis_headers[axis]["sha256"] == frozen.digest(ctx["target"][axis][rows])
                  and axis_headers[axis]["shape"] == [len(rows)] for axis in bar.AXES), "ARCHIVED_REFERENCE_AXIS:" + key)
    joined = np.concatenate((fit, scored))
    data_proof = frozen._qualify_provider(ctx["provider"], ctx["target"]["issue_ns"][joined],
                                         ctx["target"]["source_rows"][joined], docs["normalization"], ctx["input_binding"])
    model = price._build_price_model(aux0, docs, {}, device)
    counts["model_constructions"] += 1
    optimizer = torch.optim.AdamW(model.trainable_parameters(), **aux0["recipe"]["optimizer"])
    counts["optimizer_constructions"] += 1
    steps, records, position = _strict_load(model, optimizer, prepared["capsule"], prepared["trajectory"],
                                            prepared["prefix"], runtime, counts)
    _need(position == train.position(prepared["trajectory"]["schedule"], START), "ORIGINAL_PARENT_POSITION")
    parameters = whole._readout_parameters(model, extra_heads=EXTRA)
    extra = _repeat_steps(model, optimizer, ctx, parameters, fit, counts, steps, masks,
                          prepared["expected"], reference["extra_head_optimizer_updates"])
    _need(counts["optimizer_updates"] == STOP - START and counts["autograd_grad_calls"] == 0, "EXACT_REPLAY_BUDGET")
    updated = _replay_trajectory(prepared["trajectory"], inputs["replay_receipt"])
    saved = _publish_replay(model, optimizer, updated, binding, runtime, live, root, steps, records, counts)
    post_fit = pair._score(model, ctx, (fit, choices["fit"]["H1"]), controls, counts, root,
                           REPLAY_FIT, require_q1_reference=False)
    post_score = pair._score(model, ctx, (scored, q1_h1), controls, counts, root, REPLAY_SCORE)
    prior = list(docs["fit_statistics"]["state_probability_float64"]["S"])
    prior[bar.H1] = controls["frozen_TRAIN_prior_P_UP"]
    scores, prices = {}, {}
    for view, rows, post in (("fit", fit, post_fit), ("score", scored, post_score)):
        baseline = reference["scores"][view]["candidate"]
        new = five._all_side_scores(ctx, view, post["forecast"], rows, choices, masks, prior)
        _check_score_support(new, baseline)
        old_price = reference["price"][view]["candidate"]
        _need(all(old_price[key] == post["price"][key] for key in ("class_counts_down_zero_up", "known_count", "UNKNOWN")),
              "MATCHED_PRIOR_PRICE_SUPPORT")
        scores[view] = {"baseline": baseline, "candidate": new}
        prices[view] = {"baseline": old_price, "candidate": post["price"]}
    return {"method": METHOD, "counts": counts, "replay_cursor": [START, STOP],
            "fit_batches": [SOURCE_START, SOURCE_STOP], "fit_issue_rows": len(fit),
            "score_months": list(pair.SCORE_MONTHS), "score_issue_rows": len(scored),
            "extra_head_optimizer_updates": extra, "fit_steps": steps[START:], "scores": scores, "price": prices,
            "forecasts": {"fit_baseline": reference["forecasts"]["fit_candidate"], "fit_candidate": post_fit["forecast"],
                          "Q1_baseline_reused": reference["forecasts"]["Q1_candidate"], "Q1_candidate": post_score["forecast"]},
            "candidate_checkpoint": saved, "strict_parent_restore_verified": True, "strict_candidate_restore_verified": True,
            "input_qualification": data_proof, "frozen_H1_causal_reference": reference["frozen_H1_causal_reference"],
            "TRAIN_only": True, "DEV_rows": 0, "test_data_used": False}
