"""Matched native price + H1 versus price + all five certified side heads."""

from pathlib import Path

import numpy as np

from gx1.audit import native_m5_whole_h1_conflict_pair_work_v1 as pair

whole, bar = pair.whole, pair.bars
host, train, price, frozen = pair.host, pair.train, pair.price, pair.frozen
TIMEFRAMES = whole.mechanics.h1.TIMEFRAMES
EXTRA = tuple(tf for tf in TIMEFRAMES if tf != "H1")
METHOD = "price_with_all_five_certified_whole_bar_S_v1"
SUPPORT = "M5_WHOLE_H1_SCI002_READER_FIT_AUDIT_20261216_002"
REFERENCE = "M5_PRICE_FACT_AUX0_WHOLE_H1_CONFLICT_SCOUT_20261216_001"
SUPPORT_SHA256 = "753a97ebef6172006d68cf6209fabe8928b2f392e754b2037a6bf2d4e705dab6"
REFERENCE_SHA256 = "fa9e1e0cc668e3c66108885a2231e1111425b70982c72b371454dd6d920823f9"
CAPSULE = "FIVE_SIDE_CURSOR000512"
BASELINE_FIT = "BASELINE_FIT.npz"
FIVE_FIT = "FIVE_SIDE_FIT.npz"
FIVE_SCORE = "FIVE_SIDE_SCORE.npz"
FORECAST_KEYS = (*bar.AXES, "side_logits", "activity_logits", "certifiability_logits")


def _need(ok, condition):
    if not bool(ok):
        raise ValueError("FIVE_CERTIFIED_SIDE_" + condition)


def bindings():
    """Bind the original SCI002 endpoints, signed support and prior Q1 predictions."""
    inputs, parents, prepared = pair.bindings()
    policy = host.read(host.file_ref(host.POLICY))
    support_lane = policy[SUPPORT.lower()]
    reference_lane = policy[REFERENCE.lower()]
    _need(support_lane["result"]["sha256"] == SUPPORT_SHA256
          and reference_lane["result"]["sha256"] == REFERENCE_SHA256, "EXACT_CONTRAST_SOURCES")
    census, _, census_refs = pair._consumed(policy, SUPPORT)
    backtest, members, backtest_refs = pair._consumed(policy, REFERENCE)
    summary = census["measured"]
    previous = backtest["measured"]
    _need(summary["native_forwards"] == summary["refit"] == summary["DEV_rows"] == 0
          and summary["canonical_B96_fit_interval"] == [pair.START, pair.STOP]
          and summary["test_data_used"] is previous["test_data_used"] is False
          and previous["baseline_end_checkpoint"] == inputs["baseline_checkpoint"]
          and previous["score_months"] == list(pair.SCORE_MONTHS), "AUTHENTIC_MATCHED_FIXED_SCOPE")
    baseline = previous["scores"]["baseline"]
    arrays = baseline["forecast"]["arrays"]
    _need(members.get(arrays["path"]) == arrays["sha256"]
          and set(baseline["forecast"]["array_headers"]) == set(FORECAST_KEYS), "AUTHENTIC_ARCHIVED_BASELINE_SCORE")
    supports = summary["five_TF_certified_support"]
    _need(set(supports) == set(TIMEFRAMES), "EXACT_FIVE_TF_CENSUS")
    expected = {}
    for tf in TIMEFRAMES:
        rows = supports[tf]["by_B96_from_cursor256"]
        _need(len(rows) == pair.STOP - pair.START and all(type(row) is list and len(row) == 2
              and all(type(count) is int and count >= 0 for count in row) and sum(row) <= whole.BATCH
              for row in rows), "EXACT_S_PER_B96:" + tf)
        expected[tf] = [{"DOWN": down, "UP": up, "known": down + up} for down, up in rows]
    for relative, step in enumerate(prepared["parent"]["measured"]["steps"][pair.START:pair.STOP]):
        _need(expected["H1"][relative] == {"known": step["h1_known"], "DOWN": step["h1_DOWN"], "UP": step["h1_UP"]},
              "EXACT_ARCHIVED_H1_CENSUS")
    inputs.update(five_tf_support=support_lane["result"], baseline_score=arrays)
    return inputs, [*parents, *census_refs, *backtest_refs], {
        **prepared, "baseline": baseline, "supports": supports, "expected": expected,
    }


def _side_cohorts(ctx, prepared, fit, scored):
    """Re-derive real target masks and physical-bar selections before the model."""
    issue, source = (ctx["target"][key] for key in bar.AXES)
    truth = ctx["target"]["state_truth"]
    canonical = bar.support.objective._joint_state_path_masks(
        truth, rows=len(issue), fold_upper_ns=bar.support.UPPER_NS,
        observation_contracts=ctx["observations"], observation_role="TRAIN")
    side = canonical["S"]
    up = truth["side_up"]
    _need(np.array_equal(side[:, bar.H1], ctx["h1_known"])
          and np.array_equal(up[:, bar.H1], ctx["h1_up"]) and not (up & ~side).any(), "AUTHENTIC_ALL_TF_S_MASK")
    choices = {"fit": {}, "score": {}}
    for j, tf in enumerate(TIMEFRAMES):
        starts = truth["target_start_ns"][:, j]
        chosen, distinct, _ = bar._earliest_certified_by_bar(issue, starts, up[:, j], side[:, j])
        _need(truth["validity_ns"][fit, j][side[fit, j]].max() < issue[scored[0]],
              "ALL_FIVE_FIT_LABELS_MATURE_BEFORE_SCORE:" + tf)
        qtake = (chosen >= scored[0]) & (chosen <= scored[-1])
        chosen_score = chosen[qtake]
        declared = prepared["supports"][tf]
        digests = {"target_start": bar.digest(distinct[qtake]), "issue_ns": bar.digest(issue[chosen_score]),
                   "source_rows": bar.digest(source[chosen_score])}
        _need(digests == declared["Q1_bar_axis_sha256"]
              and int(up[chosen_score, j].sum()) == declared["Q1_distinct_bar_UP"]
              and int((~up[chosen_score, j]).sum()) == declared["Q1_distinct_bar_DOWN"], "EXACT_DISTINCT_Q1_COHORT:" + tf)
        positions, _, _ = bar._earliest_certified_by_bar(issue[fit], starts[fit], up[fit, j], side[fit, j])
        choices["fit"][tf] = fit[positions]
        choices["score"][tf] = chosen_score
    return canonical, choices


def _all_side_scores(ctx, view, forecast, rows, choices, masks, prior):
    """Measure genuine direction on one certified issue per whole target bar."""
    issue, source = (ctx["target"][key][rows] for key in bar.AXES)
    archived = bar.decode_selected(forecast["arrays"], forecast["array_headers"], FORECAST_KEYS)
    _need(np.array_equal(archived["issue_ns"], issue) and np.array_equal(archived["source_rows"], source),
          "EXACT_FORECAST_CLOCK_JOIN")
    output = {}
    truth = ctx["target"]["state_truth"]
    for j, tf in enumerate(TIMEFRAMES):
        chosen = choices[view][tf]
        take = np.searchsorted(rows, chosen)
        _need(np.array_equal(rows[take], chosen), "EXACT_SCORE_SELECTION:" + tf)
        z = archived["side_logits"][take, j]
        labels = truth["side_up"][chosen, j]
        q = prior[j]
        figures = bar._score_selection(z, labels, issue[take], q)
        actual = truth["activity"][rows, j]
        a, c, s = (masks[k][rows, j] for k in ("A", "C", "S"))
        true_support = {"QUIET": int((a & ~actual).sum()), "ACTIVITY_UNKNOWN": int((~a).sum()),
                        "ACTIVE_SIDE_UNKNOWN": int((c & ~s).sum()),
                        "ACTIVE_OBSERVATION_UNKNOWN": int((a & actual & ~c).sum()),
                        "CERTIFIED_UP": int(truth["side_up"][rows, j].sum()),
                        "CERTIFIED_DOWN": int((s & ~truth["side_up"][rows, j]).sum())}
        _need(sum(true_support.values()) == len(rows), "DISJOINT_ISSUE_SUPPORT:" + tf)
        binary = bar.binary_summary(z, labels, train_positive_prior=q)
        output[tf] = {"side": figures, "true_issue_support": true_support,
                      "recall_UP": binary["recall_positive"], "recall_DOWN": binary["recall_negative"],
                      "balanced_accuracy": binary["balanced_accuracy"]}
    return output


def run(inputs, *, runtime, binding, root, source_owners):
    """Extend the one candidate by real native AdamW steps, then freeze its two readouts."""
    import torch

    expected_inputs, _, prepared = bindings()
    _need(inputs == expected_inputs and not torch.cuda.is_initialized(), "EXACT_NATIVE_SCOPE_BEFORE_GPU")
    counts = dict.fromkeys(whole.COUNT_KEYS, 0)
    aux0, docs = (prepared["original"][k] for k in ("aux0", "docs"))
    live = whole.cuda_owner.future_cuda_seed_and_runtime({"recipe": aux0["recipe"], "metadata": {"runtime": runtime}})
    device = torch.device(live["device"])
    ctx = pair._context(prepared, counts, device)
    controls = prepared["controls"]
    scored, q1_h1 = pair._score_axis(ctx, controls)
    fit = np.arange(pair.START * whole.BATCH, pair.STOP * whole.BATCH, dtype=np.int64)
    masks, choices = _side_cohorts(ctx, prepared, fit, scored)
    joined = np.concatenate((fit, scored))
    data_proof = frozen._qualify_provider(ctx["provider"], ctx["target"]["issue_ns"][joined],
                                         ctx["target"]["source_rows"][joined], docs["normalization"], ctx["input_binding"])
    baseline = prepared["baseline"]
    prior = list(docs["fit_statistics"]["state_probability_float64"]["S"])
    prior[bar.H1] = controls["frozen_TRAIN_prior_P_UP"]
    baseline_q1 = _all_side_scores(ctx, "score", baseline["forecast"], scored, choices, masks, prior)
    _need(baseline_q1["H1"]["side"] == baseline["H1"], "EXACT_ARCHIVED_NATIVE_H1_Q1_SCORE")
    model = price._build_price_model(aux0, docs, {}, device)
    counts["model_constructions"] += 1
    optimizer = torch.optim.AdamW(model.trainable_parameters(), **aux0["recipe"]["optimizer"])
    counts["optimizer_constructions"] += 1
    pair._restore(model, optimizer, prepared, runtime, "baseline", counts)
    fit_axis = (fit, choices["fit"]["H1"])
    base_fit = pair._score(model, ctx, fit_axis, controls, counts, root, BASELINE_FIT, require_q1_reference=False)
    steps, score_records, trajectory = pair._restore(model, optimizer, prepared, runtime, "start", counts)
    updated = {**trajectory, "whole_five_tf_side_continuation": {
        "method": METHOD, "start_cursor": pair.START, "stop_cursor": pair.STOP,
        "support_result": inputs["five_tf_support"],
        "extra_update_flags": {tf: [row["known"] > 0 for row in prepared["expected"][tf]] for tf in EXTRA}}}
    original = prepared["parent"]["measured"]["steps"]
    h1_before = steps[-1]["h1_optimizer_step"]
    extra_before = dict.fromkeys(EXTRA, 0)
    parameters = whole._readout_parameters(model, extra_heads=EXTRA)
    first_contacts = {tf: [] for tf in EXTRA}
    for relative, index in enumerate(range(pair.START, pair.STOP)):
        take = fit[relative*whole.BATCH:(relative+1)*whole.BATCH]
        expected = {tf: prepared["expected"][tf][relative] for tf in EXTRA}
        extra_side = {"known": masks["S"][take], "up": ctx["target"]["state_truth"]["side_up"][take],
                      "expected": expected, "before": extra_before}
        step = whole._step(model, optimizer, ctx, parameters, take, counts, index=index,
                          h1_before=h1_before, expected_known=original[index]["h1_known"], extra_side=extra_side)
        _need(all(step[key] == original[index][key] for key in
            ("rows", "issue_ns_sha256", "source_rows_sha256", "h1_known", "h1_DOWN", "h1_UP",
             "h1_optimizer_step", "price_optimizer_step", "observed_denominator")), "EXACT_BASELINE_FIT_SUPPORT")
        for tf, witness in step["extra_side_gradient_witness"].items():
            first_contacts[tf].append(witness)
        for tf in EXTRA:
            extra_before[tf] += int(expected[tf]["known"] > 0)
        h1_before = step["h1_optimizer_step"]
        steps.append(step)
    _need(counts["optimizer_updates"] == pair.STOP - pair.START and len(steps) == pair.STOP
          and all(len(witnesses) == 2 for witnesses in first_contacts.values()), "EXACT_ALL_FIVE_FIT_AND_CONTACT")
    saved = price._old().previous._checkpoint(model, optimizer, updated, binding, pair.STOP, steps,
                                              score_records, live, root, CAPSULE, counts)
    receipt = saved["receipt_document"]
    checkpoint = torch.load(receipt["checkpoint"]["path"], map_location="cpu", weights_only=True)
    counts["checkpoint_loads"] += 1
    train.strict_restore(model, optimizer, checkpoint, trajectory=updated, original_plan_ref=binding,
                         expected_cursor=pair.STOP, current_runtime=runtime, expected_state_proof=receipt["proof"],
                         optimizer_parameter_names=updated["optimizer_parameter_names"])
    counts["model_restores"] += 1
    live_after = train.make_checkpoint(model, optimizer, trajectory=updated, original_plan_ref=binding,
                                       lane="scientific", cursor=pair.STOP, steps=steps, scores=score_records,
                                       producer_runtime=live, optimizer_parameter_names=updated["optimizer_parameter_names"])
    _need(train.checkpoint_proof(live_after) == receipt["proof"]
          and price._old()._outside(model) == receipt["outside"], "FULL10_ALL_FIVE_ROUNDTRIP")
    del checkpoint, live_after
    candidate_fit = pair._score(model, ctx, fit_axis, controls, counts, root, FIVE_FIT, require_q1_reference=False)
    candidate_q1 = pair._score(model, ctx, (scored, q1_h1), controls, counts, root, FIVE_SCORE)
    scores = {"fit": {"baseline": _all_side_scores(ctx, "fit", base_fit["forecast"], fit, choices, masks, prior),
                      "candidate": _all_side_scores(ctx, "fit", candidate_fit["forecast"], fit, choices, masks, prior)},
              "score": {"baseline": baseline_q1,
                        "candidate": _all_side_scores(ctx, "score", candidate_q1["forecast"], scored, choices, masks, prior)}}
    return {"method": METHOD, "counts": counts, "fit_batches": [pair.START, pair.STOP], "fit_issue_rows": len(fit),
            "score_months": list(pair.SCORE_MONTHS), "score_issue_rows": len(scored), "extra_head_optimizer_updates": extra_before,
            "extra_head_first_and_second_contacts": first_contacts, "fit_steps": steps[pair.START:], "scores": scores,
            "price": {"fit": {"baseline": base_fit["price"], "candidate": candidate_fit["price"]},
                      "score": {"baseline": baseline["price"], "candidate": candidate_q1["price"]}},
            "forecasts": {"fit_baseline": base_fit["forecast"], "fit_candidate": candidate_fit["forecast"],
                          "Q1_baseline_reused": baseline["forecast"], "Q1_candidate": candidate_q1["forecast"]},
            "candidate_checkpoint": saved, "strict_candidate_restore_verified": True, "input_qualification": data_proof,
            "frozen_H1_causal_reference": {month: controls["per_UTC_issue_month"][month][pair.persist.ARM]
                                          for month in pair.SCORE_MONTHS},
            "TRAIN_only": True, "DEV_rows": 0, "test_data_used": False}
