"""Matched native year arms with certified side training on all five timeframes."""

import hashlib
import json
from pathlib import Path

import numpy as np

from gx1.audit import native_future_state_training_v1 as train
from gx1.audit import native_m5_price_fact_order_host_v1 as host
METHOD = train.FIVE_SIDE_YEAR_METHOD
RECOVERY_METHOD = "resume_matched_five_side_repeat_from_verified_prefix_1477_v1"
RECOVERY_PARENT = "M5_PRICE_FACT_AUX0_FIVE_SIDE_YEAR_REPEAT_20261217_001"
TIMEFRAMES = train.FIVE_SIDE_YEAR_TIMEFRAMES
CAPSULES = ("PREFIX001477", "FINAL005171")
FORECASTS = ("PREFIX_2025.npz", "FINAL_2025.npz")
SCORE_ROWS, START_2025_NS = 70922, 1735689600000000000
DATA_PARENT = {
    "path": str(host.EVIDENCE / "M5_PRICE_FACT_AUX0_WHOLE_H1_YEAR_EARLIER_20261216_001_PLAN.json"),
    "sha256": "90e7c05eee7f26150bcfb985e3c2283cf65d619702ef5a4443f1c73a6428b180",
}
ORIGINAL_ROLES = ("feature_archive", "train_truth", "joint_train_truth")
EARLIER_ROLES = ("earlier_feature_archive", "earlier_price", "earlier_state", *ORIGINAL_ROLES)
SUPPORT = "M5_FIVE_SIDE_YEAR_VISIT_SUPPORT_20261216_001"
REFERENCE = "M5_FIVE_SIDE_2025_CAUSAL_REFERENCE_20261216_001"
SUPPORT_RESULT = "ac6e757b3f57d8002576a3f84a0f4ca2695637837cf23ea6acd3c969927be844"
REFERENCE_RESULT = "40229d7b6304305c04c53d665a987892320f56d95c21ef4ecbf568aa56626607"


def _need(ok, reason):
    if not bool(ok):
        raise ValueError("FIVE_SIDE_YEAR_" + reason)


def _archived(policy, name, result_sha):
    # These two CPU terminals predate the optional source_unchanged field.
    lane = policy[name.lower()]
    terminal, final = map(host.read, (lane["terminal"], lane["FINAL_backup"]))
    result = host.read(lane["result"])
    manifest = host.read(final["manifest"])
    refs = [lane["terminal"], lane["FINAL_backup"], lane["result"], lane["plan"], lane["claim"], final["manifest"]]
    members = {item["path"]: item["sha256"] for item in manifest["members"]}
    _need(lane["state"] == "COMPLETE_CONSUMED" and lane["remaining_invocations"] == 0
          and lane["result"]["sha256"] == result_sha and terminal["status"] == "COMPLETE"
          and terminal["remaining_invocations"] == terminal["exit_code"] == 0
          and terminal["test_data_used"] is result["test_data_used"] is terminal["relaunch_allowed"] is False
          and terminal["result"] == lane["result"] and terminal["claim"] == result["claim"] == lane["claim"]
          and terminal["plan"] == result["plan"] == lane["plan"] == final["plan"] == manifest["plan"]
          and final["label"] == manifest["label"] == "FINAL" and final["name"] == manifest["name"] == name
          and final["storage_scope"] == "local_3090" and final["separate_disk"] is False
          and final["members_verified"] == len(members)
          and final["independent_member_readback"] is final["fsync_file_and_parent"] is True
          and all(members.get(lane[key]["path"]) == lane[key]["sha256"] for key in ("plan", "claim", "result", "terminal")),
          "ARCHIVED_PARENT:" + name)
    return result, members, refs


def _bind(arm):
    _need(arm in ("earlier", "repeat"), "EXACT_ARM")
    parent = host.read(DATA_PARENT)
    raw_inputs = parent["inputs"]
    parents = [DATA_PARENT, *parent["parents"]]
    _need(set(raw_inputs) == set(EARLIER_ROLES) and parent["TEST_authorized"] is False,
          "GENUINE_DATA003_NUMERICAL_ROLES")
    policy = host.read(host.file_ref(host.POLICY))
    support, support_members, support_refs = _archived(policy, SUPPORT, SUPPORT_RESULT)
    reference, reference_members, reference_refs = _archived(policy, REFERENCE, REFERENCE_RESULT)
    visit_ref = train.FIVE_SIDE_YEAR_VISITS
    _need(support["support"] == visit_ref and support_members.get(visit_ref["path"]) == visit_ref["sha256"]
          and support["qualifies_targets_and_update_flags_only"] is True
          and support["model_fits"] == support["DEV_rows"] == support["optimizer_updates"] == 0,
          "EXACT_SIGNED_FIVE_SIDE_VISIT_SUPPORT")
    fits, forecast = map(host.read, (reference["fits"], reference["forecast"]))
    reference_inputs = (reference["fits"], reference["forecast"], reference["prediction"]["arrays"])
    score_scope = support["chronological_2025_axis"]
    _need(reference["pre_2025_prior_and_persistence_only"] is reference["TRAIN_only"] is True
          and reference["retrospective_score_year"] == 2025
          and reference["optimizer_updates"] == reference["model_fits"] == reference["NN_forwards"] == 0
          and all(reference_members.get(ref["path"]) == ref["sha256"] for ref in reference_inputs)
          and fits["uses_2025_labels_for_rates"] is False and fits["FIT_exclusive_cutoff_ns"] == START_2025_NS
          and forecast["prediction"] == reference["prediction"]
          and forecast["2025_support_opened_for_scoring"] is False
          and score_scope["rows"] == SCORE_ROWS
          and set(reference["per_TF"]) == set(fits["table"]) == set(TIMEFRAMES)
          and all(reference["per_TF"][tf]["support"] == score_scope["timeframes"][tf] for tf in TIMEFRAMES),
          "EXACT_FROZEN_PRE_2025_REFERENCE")
    roles = EARLIER_ROLES if arm == "earlier" else ORIGINAL_ROLES
    parents = list({ref["path"]: ref for ref in
                    (*parents, *support_refs, visit_ref, *reference_refs, *reference_inputs[:2])}.values())
    return {role: raw_inputs[role] for role in roles}, parents, raw_inputs, support, reference, fits


def bindings(arm):
    inputs, parents, _, _, _, _ = _bind(arm)
    return inputs, parents


def _resume_parent(resume):
    _need(set(resume) == {"plan", "receipt", "checkpoint", "forecast"}, "EXACT_RESUME_REFERENCES")
    parent_root = host.EVIDENCE / RECOVERY_PARENT
    plan = host.read(resume["plan"], parent_root.with_name(RECOVERY_PARENT + "_PLAN.json"))
    receipt = host.read(resume["receipt"], parent_root / (CAPSULES[0] + "_RECEIPT.json"))
    host.typed(resume["checkpoint"], parent_root / (CAPSULES[0] + ".pt"))
    host.typed(resume["forecast"], parent_root / FORECASTS[0])
    _need(plan["name"] == RECOVERY_PARENT and plan["routing"] == METHOD and plan["TEST_authorized"] is False
          and receipt["plan"] == resume["plan"] and receipt["checkpoint"] == resume["checkpoint"]
          and receipt["cursor"] == 1477 and receipt["selected_canonical_batches"] == []
          and set(receipt["proof"]) == {"trajectory", "position", "model_state", "optimizer_state", "scheduler_state",
                                        "rng_state", "training", "optimizer_parameter_names", "steps", "scores"},
          "EXACT_DURABLE_PREFIX_CAPSULE")
    return plan, receipt


def recovery_bindings(resume):
    """Bind the stopped arm's exact prefix and forecast without opening either payload."""
    plan, _ = _resume_parent(resume)
    inputs, parents = bindings("repeat")
    _need(plan["inputs"] == inputs, "EXACT_PARENT_NUMERICAL_INPUTS")
    additions = {"prefix_checkpoint": resume["checkpoint"], "prefix_forecast": resume["forecast"]}
    return {**inputs, **additions}, [*parents, resume["plan"], resume["receipt"]]


def score_cohort(target, masks, scope, forecast):
    """Verify the common 2025 forecast and physical bar axes using target data only."""
    from gx1.audit import native_m5_price_fact_whole_h1_bar_readout_v1 as bar

    truth = target["state_truth"]
    issue, source = (target[key] for key in bar.AXES)
    selection = np.flatnonzero(issue >= START_2025_NS)
    _need(len(selection) == SCORE_ROWS and int(issue[selection[0]]) == scope["first_issue_ns"]
          and int(issue[selection[-1]]) == scope["last_issue_ns"]
          and all(bar.digest(arr[selection]) == forecast["array_headers"][key]["sha256"]
                  for key, arr in zip(bar.AXES, (issue, source), strict=True)), "2025_FROZEN_ISSUANCE_AXIS")
    choices = {}
    for j, tf in enumerate(TIMEFRAMES):
        selected, starts, _ = bar._earliest_certified_by_bar(
            issue, truth["target_start_ns"][:, j], truth["side_up"][:, j], masks["S"][:, j],
        )
        eligible = selected >= selection[0]
        chosen = choices[tf] = selected[eligible]
        up = truth["side_up"][chosen, j]
        signed = scope["timeframes"][tf]
        _need(len(chosen) == signed["bars"] and int(up.sum()) == signed["UP"]
              and len(up) - int(up.sum()) == signed["DOWN"]
              and all(bar.digest(array) == signed[key + "_sha256"] for key, array in (
                  ("issue_ns", issue[chosen]), ("source_rows", source[chosen]),
                  ("physical_start", starts[eligible]), ("labels_UP", up))),
              "SIGNED_2025_DISTINCT_PHYSICAL_BARS:" + tf)
    return selection, choices


def _score_context(ctx, masks, scope, forecast, reference, fits, name, model, counts, root, *, existing_forecast=None):
    from gx1.audit import native_m5_five_side_pair_work_v1 as five

    selection, choices = score_cohort(ctx["target"], masks, scope, forecast)
    priors = [fits["table"][tf]["P_UP"] for tf in TIMEFRAMES]
    scored = five.pair._score(model, ctx, (selection, choices["H1"]),
                             {"frozen_TRAIN_prior_P_UP": priors[five.bar.H1]}, counts, root, name,
                             require_q1_reference=False, existing_forecast=existing_forecast)
    by_tf = five._all_side_scores(ctx, name, scored["forecast"], selection, {name: choices}, masks, priors)
    for tf, measured in by_tf.items():
        support = measured["true_issue_support"]
        signed = scope["timeframes"][tf]["issue_support"]
        counts_names = {"CERTIFIED_UP": "UP", "CERTIFIED_DOWN": "DOWN"}
        frozen_scores = reference["per_TF"][tf]["estimated_persistence"]["score"]
        _need({counts_names.get(k, k): v for k, v in support.items()} == signed
              and measured["side"]["pooled"]["frozen_TRAIN_prior"] == frozen_scores["pooled"]["frozen_TRAIN_prior"]
              and all(measured["side"]["within_UTC_issue_month"][k] == frozen_scores["within_UTC_issue_month"][k]
                      for k in ("comparable_pairs", "supported_months")), "MATCHED_FROZEN_REFERENCE_SUPPORT:" + tf)
    return {"forecast": scored["forecast"], "side": by_tf, "price": scored["price"],
            "price_by_horizon": scored["price_by_horizon"]}


def _side_masks(prefix, original, observations):
    from gx1.audit import native_m5_price_fact_whole_h1_bar_readout_v1 as bar
    from gx1.audit import native_m5_whole_h1_year_contrast_packets_v1 as data

    truth = original["target"]["state_truth"]
    original["observations"] = observations
    masks = bar.support.objective._joint_state_path_masks(
        truth, rows=original["rows"], fold_upper_ns=data.visits.TRAIN_UPPER_NS,
        observation_contracts=observations, observation_role="TRAIN")
    _need(np.array_equal(masks["S"], truth["side_known"]), "ORIGINAL_CERTIFIED_SIDE_MASKS")
    if prefix is original:
        return masks["S"], masks
    earlier = prefix["target"]["state_truth"]
    known, up, mature, present, close, start = (earlier[key] for key in (
        "side_known", "side_up", "mature", "target_present", "validity_ns", "target_start_ns"))
    observed, provider, complete = (earlier[key] for key in (
        "state_hlc_observed", "provider_hlc_observed", "state_window_complete"))
    range_only = mature & ~provider
    range_only[:, 0] = False
    active = earlier["activity_known"] & earlier["activity"]
    _need(np.array_equal(mature, present & (close < data.visits.TRAIN_UPPER_NS))
          and not np.any(present & (start < earlier["issue_ns"][:, None]))
          and np.array_equal(observed, (complete | provider) & ~range_only)
          and not np.any(known & ~(mature & active & observed)) and not np.any(up & ~known),
          "EARLIER_RANGE_ONLY_AND_CERTIFIED_SIDE_MASKS")
    return known, masks


def _strict_restore_endpoint(model, optimizer, trajectory, binding, runtime, live, receipt, counts,
                             visits_bytes, side_bytes, name):
    import torch

    from gx1.audit import native_m5_price_fact_whole_h1_train_work_v1 as science

    old = science.price._old()
    cursor, checkpoint = receipt["cursor"], receipt["checkpoint"]
    _need(receipt["plan"] == binding and host.file_ref(Path(checkpoint["path"])) == checkpoint,
          "EXACT_CHECKPOINT_BEFORE_OPEN:" + name)
    payload = torch.load(checkpoint["path"], map_location="cpu", weights_only=True)
    counts["checkpoint_loads"] += 1
    position = train.strict_restore(
        model, optimizer, payload, trajectory=trajectory, original_plan_ref=binding, expected_cursor=cursor,
        current_runtime=runtime, expected_state_proof=receipt["proof"],
        optimizer_parameter_names=trajectory["optimizer_parameter_names"],
        year_contrast_visit_bytes=visits_bytes, five_side_year_visit_bytes=side_bytes)
    counts["model_restores"] += 1
    steps, scores = payload["steps"], payload["scores"]
    live_checkpoint = train.make_checkpoint(
        model, optimizer, trajectory=trajectory, original_plan_ref=binding, lane="scientific", cursor=cursor,
        steps=steps, scores=scores, producer_runtime=live, optimizer_parameter_names=trajectory["optimizer_parameter_names"])
    _need(position == train.position(trajectory["schedule"], cursor)
          and train.checkpoint_proof(live_checkpoint) == receipt["proof"]
          and old._outside(model) == receipt["outside"]
          and host.file_ref(Path(checkpoint["path"])) == checkpoint, "FULL10_RESTORE:" + name)
    return steps, scores


def _restore_endpoint(model, optimizer, trajectory, binding, runtime, live, root, steps, scores, counts,
                      visits_bytes, side_bytes, name):
    from gx1.audit import native_m5_price_fact_whole_h1_train_work_v1 as science

    old = science.price._old()
    saved = old.previous._checkpoint(model, optimizer, trajectory, binding, len(steps), steps,
                                     scores, live, root, name, counts)
    restored = _strict_restore_endpoint(model, optimizer, trajectory, binding, runtime, live,
                                        saved["receipt_document"], counts, visits_bytes, side_bytes, name)
    _need(restored == (steps, scores), "EXACT_PUBLISHED_ENDPOINT_LEDGER")
    return saved


def _visit_masks(context, truth, take, visit, signed):
    from gx1.audit import native_m5_whole_h1_year_contrast_visits_v1 as visits

    keys = ("global_visit", "segment_batch", "source_offset_start", "source_offset_stop_exclusive", "rows")
    _need(all(visit[k] == signed[k] for k in keys), "SIGNED_FIVE_SIDE_VISIT_ORDER")
    known, up = truth[take], context["target"]["state_truth"]["side_up"][take]
    cells = dict(zip(TIMEFRAMES, signed["TF"], strict=True))
    hashes = {}
    for j, tf in enumerate(TIMEFRAMES):
        k, y, cell = known[:, j], up[:, j], cells[tf]
        hashes[tf] = [visits._digest(k), visits._digest(y)]
        _need(not np.any(y & ~k) and hashes[tf] == [cell["known_sha256"], cell["up_sha256"]]
              and int(k.sum()) == cell["known"] and int(y.sum()) == cell["UP"]
              and int((k & ~y).sum()) == cell["DOWN"] and cell["update"] is (cell["known"] > 0),
              "SIGNED_FIVE_SIDE_MASK_AND_COUNTS:" + tf)
    return known, up, cells, hashes


def resume_repeat(inputs, *, runtime, binding, root, source_owners, resume):
    return run(inputs, arm="repeat", runtime=runtime, binding=binding, root=root, source_owners=source_owners,
               resume=resume)


def run(inputs, *, arm, runtime, binding, root, source_owners, resume=None):
    import torch

    from gx1.audit import native_m5_five_side_pair_work_v1 as five
    from gx1.audit import native_m5_whole_h1_year_scientific_work_v1 as year

    data, science = year.data, year.science
    expected, parents, raw_inputs, support, reference, fits = _bind(arm)
    data_inputs, data_parents = data.bindings()
    parent_refs = {ref["path"]: ref for ref in parents}
    _need(raw_inputs == data_inputs and all(parent_refs.get(ref["path"]) == ref for ref in data_parents),
          "EXACT_DATA003_INPUT_OWNER_LINEAGE")
    parent_plan, parent_receipt = (None, None)
    if resume is not None:
        _need(arm == "repeat", "RECOVERY_ONLY_FOR_REPEAT")
        parent_plan, parent_receipt = _resume_parent(resume)
        _need(parent_plan["inputs"] == expected, "EXACT_PARENT_NUMERICAL_INPUTS")
        expected = {**expected, "prefix_checkpoint": resume["checkpoint"], "prefix_forecast": resume["forecast"]}
    _need(expected == inputs and not torch.cuda.is_initialized(), "EXACT_ARM_AND_IDLE_CPU")
    arm_name, h1_expected = year.ARMS[arm]
    counts = dict.fromkeys(science.COUNT_KEYS, 0)
    prepared = data.prepare(raw_inputs)
    prefix, original, schedule, data_proof = data.load_scientific(raw_inputs, prepared, arm=arm_name, retain_early_state=True)
    visits_bytes = data_proof.pop("visit_bytes")
    side_bytes = Path(train.FIVE_SIDE_YEAR_VISITS["path"]).read_bytes()
    _need(hashlib.sha256(side_bytes).hexdigest() == train.FIVE_SIDE_YEAR_VISITS["sha256"], "SIGNED_SIDE_CENSUS_BYTES")
    signed = json.loads(side_bytes)
    _need(signed["DATA003_visit_map"] == data.VISITS and tuple(signed["timeframes"]) == TIMEFRAMES
          and signed["test_data_used"] is False and signed["prefix_maturity_2025"] == support["prefix_maturity_2025"]
          and signed["chronological_2025_axis"] == support["chronological_2025_axis"], "EXACT_SIGNED_SIDE_CENSUS")
    cohort = [*signed["segments"][arm_name], *signed["segments"]["shared_original_suffix"]]
    scope = signed["chronological_2025_axis"]
    maturity = signed["prefix_maturity_2025"][arm_name]
    _need(len(schedule) == len(cohort) == year.PACKETS and maturity["rows"] == data.visits.EARLY_ROWS
          and max(maturity["last_mature_state_end_ns"], maturity["last_price_endpoint_upper_ns"]) < scope["first_issue_ns"]
          and not torch.cuda.is_initialized(), "PREFIX_TARGETS_MATURE_BEFORE_2025")
    prefix_masks, masks = _side_masks(prefix, original, prepared["labels"]["observation_contracts"])
    contexts = 1 if prefix is original else 2
    counts.update(context_loads=contexts, feature_archive_decodes=contexts, feature_arrays_decoded=27 * contexts)
    aux0, docs = prepared["aux0"], prepared["docs"]
    old = science.price._old()
    live = science.cuda_owner.future_cuda_seed_and_runtime({"recipe": aux0["recipe"], "metadata": {"runtime": runtime}})
    device = torch.device(live["device"])
    model = science.price._build_price_model(aux0, docs, {}, device)
    names = [name for name, _ in model.trainable_named_parameters()]
    factory = {"initial_only": True, "authority": "INITIAL_ONLY_NOT_SCIENCE_INITIALIZER",
               "model_contract": model.research_objective, "factory_state": old._state(model),
               "outside": old._outside(model), "optimizer_parameter_names": names}
    _need(factory == prepared["initial"]["initial_result"]["factory"], "EXACT_OWN_INITIAL_FACTORY")
    optimizer = torch.optim.AdamW(model.trainable_parameters(), **aux0["recipe"]["optimizer"])
    counts.update(model_constructions=1, optimizer_constructions=1, model_fits=1)
    parameters = science._readout_parameters(model, extra_heads=five.EXTRA)
    model.train(True)
    outside = old._outside(model)
    prefix["price_rms"] = original["price_rms"] = torch.as_tensor(
        docs["price_fact_fit_statistics"]["RMS_bps_float64"], dtype=torch.float64, device=device)
    trajectory = year._trajectory(aux0, source_owners, names, runtime, arm_name, schedule,
                                  science.mechanics.SUPPORT_REFS["support_result"])
    trajectory["whole_five_tf_side_year"] = {"method": METHOD, "visit_support": train.FIVE_SIDE_YEAR_VISITS}
    checkpoints, steps, all_scores = {}, [], {}
    scores = {"INITIAL": aux0["inputs"]["initial_result"]}
    extra_steps = dict.fromkeys(five.EXTRA, 0)
    h1_steps = 0
    start_cursor = 0
    recovery = {}
    if resume is not None:
        prior_trajectory = {**trajectory, "source_owners": parent_plan["source_owners"]}
        steps, scores = _strict_restore_endpoint(model, optimizer, prior_trajectory, resume["plan"], runtime, live,
                                                parent_receipt, counts, visits_bytes, side_bytes, CAPSULES[0])
        start_cursor = len(steps)
        _need(start_cursor == year.PREFIX_PACKETS and scores == {"INITIAL": aux0["inputs"]["initial_result"]},
              "EXACT_PREFIX_CURSOR_AND_FROZEN_SCORES")
        h1_steps = steps[-1]["h1_optimizer_step"]
        extra_steps = {tf: sum(step["extra_side_support"][tf]["known"] > 0 for step in steps) for tf in five.EXTRA}
        restored_state = old._state(model)
        all_scores["prefix_2025"] = _score_context(
            original, masks, scope, reference["prediction"], reference, fits, FORECASTS[0], model, counts, root,
            existing_forecast=resume["forecast"])
        _need(old._state(model) == restored_state, "PREFIX_PRICE_RECONSTRUCTION_PRESERVES_FULL_RNG_AND_MODES")
        trajectory["five_side_year_recovery"] = {"method": RECOVERY_METHOD, "origin": resume["plan"],
                                                 "prefix_receipt": resume["receipt"], "cursor": start_cursor}
        del prefix, prefix_masks
        recovery = {"recovery_method": RECOVERY_METHOD, "start_cursor": start_cursor, "resume": resume,
                    "new_fit_rows": year.ORIGINAL_ROWS, "new_price_optimizer_steps": year.ORIGINAL_PACKETS,
                    "prefix_forecast_bitexact": True}
    for index in range(start_cursor, len(schedule)):
        visit, side_visit = schedule[index], cohort[index]
        early = index < year.PREFIX_PACKETS
        ctx, cert = (prefix, prefix_masks) if early else (original, masks["S"])
        take = data.validate_visit(ctx, visit)
        known, up, cells, hashes = _visit_masks(ctx, cert, take, visit, side_visit)
        expected_counts = {tf: {key: cells[tf][key] for key in ("known", "DOWN", "UP")} for tf in five.EXTRA}
        step = science._step(
            model, optimizer, ctx, parameters, take, counts, index=index, h1_before=h1_steps,
            expected_known=visit["h1_known"],
            extra_side={"known": known, "up": up, "expected": expected_counts, "before": extra_steps})
        _need(step["canonical_batch"] == visit["global_visit"] == index
              and all(step[k] == visit[k] for k in year.STEP_KEYS) and old._outside(model) == outside,
              "EXACT_NATIVE_VISIT_AND_FROZEN_OUTSIDE")
        steps.append({**step, "segment_batch": visit["segment_batch"], "five_side_mask_sha256": hashes,
                      **{key: visit[key] for key in year.STEP_MASK_KEYS}})
        h1_steps = step["h1_optimizer_step"]
        for tf in five.EXTRA:
            extra_steps[tf] += int(cells[tf]["update"])
        cursor = index + 1
        if cursor in (year.PREFIX_PACKETS, year.PACKETS):
            if early:
                del prefix, prefix_masks, ctx, cert
            phase = 0 if early else 1
            name = CAPSULES[phase]
            checkpoints[name] = _restore_endpoint(
                model, optimizer, trajectory, binding, runtime, live, root, steps, scores, counts,
                visits_bytes, side_bytes, name)
            if not early:
                train.release_phase_allocator_cache(model, optimizer, label="TRAIN_to_final_readout")
            all_scores[("prefix_2025", "final_2025")[phase]] = _score_context(
                original, masks, scope, reference["prediction"], reference, fits, FORECASTS[phase],
                model, counts, root)
    side_steps = {**extra_steps, "H1": h1_steps}
    per_segment = support["per_segment"]
    _need(all(side_steps[tf] == per_segment[arm_name][tf]["update"] + per_segment["shared_original_suffix"][tf]["update"]
              for tf in TIMEFRAMES)
          and h1_steps == h1_expected
          and counts["optimizer_updates"] == counts["backward_calls"] == year.PACKETS - start_cursor
          and counts["model_restores"] == len(CAPSULES)
          and tuple(checkpoints) == (CAPSULES if resume is None else CAPSULES[1:]),
          "MATCHED_NATIVE_UPDATE_AND_RESTORE_BUDGET")
    return {"year_arm": arm, "method": METHOD, "steps": steps, "trajectory": trajectory,
            "checkpoints": checkpoints, "counts": counts, "scores": all_scores,
            "price_optimizer_steps": year.PACKETS, "side_optimizer_steps": side_steps,
            "fit_rows": year.FIT_ROWS, "score_rows": SCORE_ROWS, "phase_scope": {
                "prefix_targets_mature_before_2025": True, "normalization_includes_2025": True,
                "final_weights_fit_on_2025": True},
            "strict_prefix_restore_verified": True, "strict_final_restore_verified": True,
            "TRAIN_only": True, "test_data_used": False, **recovery}
