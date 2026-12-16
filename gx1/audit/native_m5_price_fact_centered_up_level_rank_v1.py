"""Frozen per-horizon UP level and rank diagnostic on the same TRAIN and June issues."""

from collections import defaultdict
from math import fsum
from pathlib import Path

import numpy as np
from scipy.special import logit

from gx1.audit import native_future_state_accuracy_bias_metrics_v1 as binary
from gx1.audit import native_m5_price_fact_centered_up_june_inputs_v1 as june_inputs
from gx1.audit import native_m5_price_fact_centered_up_june_scores_v1 as june_score
from gx1.contracts import native_m5_price_fact_order_execution_v1 as control
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.audit.native_m5_price_fact_frozen_side_readout_work_v1 import WEEK_LENGTH, WEEK_START

NAME = "M5_PRICE_FACT_AUX0_CENTERED_UP_LEVEL_RANK_20261216_001"
LEADS = june_inputs.LEADS
COLUMNS = tuple(june_score.LEAD_COLUMNS)
AXES = ("issue_ns", "source_rows")
UP = june_score.price.UP
NET = "net_change_bps"
KNOWN = "net_price_known"
ROWS = 354550
LEVEL_SEAL = "TRAIN_LEVEL.json"
JUNE_SEAL = "FROZEN_JUNE_ADJUSTMENT.json"
host = june_inputs.host
pin = june_inputs.pin
JUNE = {
    "terminal": pin(june_inputs.SCORE + "/TERMINAL.json", "f812b760252cac7f92433eccf3f12431d81a26f18a7c5af22c66da6a0b4d2065"),
    "final": pin(june_inputs.SCORE + "_FINAL.receipt.json", "ec7bfcd123fe9ec4f29d454f97b65d61043b6c94e4525f28a15fa43dff32d07c"),
    "capture_terminal": pin(june_inputs.CAPTURE + "/TERMINAL.json", "7028b4e51f3aef13d7848df7c249b8eb44f4851bc131e7273ce9397ad60c8e64"),
    "capture_final": pin(june_inputs.CAPTURE + "_FINAL.receipt.json", "0e1ec19af209ebb6c0e9360537787bed109ec0c10f06e361303ce2857adc4b92"),
}
RULE = "Mean(candidate logit minus SCI005 logit) by lead on known nonzero TRAIN, then subtract this constant from candidate."
ARM_NAMES = ("sci005", "centered_up", "centered_at_sci005_level", "train_prior")


def need(ok, why):
    if not ok:
        raise ValueError("CENTERED_UP_LEVEL_RANK_" + why)


def _archive_metadata():
    scientific = june_inputs.SCIENCE
    candidate, members, manifest = june_inputs.complete_archive(scientific["terminal"], scientific["final"], june_inputs.SCI)
    original, _ = control.control_metadata()
    old_term = host.read(control.CONTROL["terminal"])
    old_members = june_inputs.manifest_members(host.read(control.CONTROL["manifest"]), "files")
    new_plan = host.read(candidate["plan"])
    keys = ("price_fact_task_contract", "price_fact_target_arrays", "price_fact_target_certificate",
            "price_fact_fit_statistics", "feature_archive", "normalization", "initial_prediction")
    need(all(new_plan["inputs"][key] == original["inputs"][key] for key in keys)
         and original["limits"]["optimizer_updates"] == new_plan["limits"]["optimizer_updates"] == 3694,
         "MATCHED_NATIVE_TRAIN_ORIGIN")
    scored, members_score, manifest_score = june_inputs.complete_archive(JUNE["terminal"], JUNE["final"], june_inputs.SCORE)
    score = host.read(scored["result"])
    need(score["score"]["historical_reference_replay_exact"] is True and score["fit_calls"] == score["optimizer_updates"] == 0
         and score["test_data_used"] is False, "COMPLETE_PAIRED_JUNE")
    june_inputs.members_include(members_score, scored["plan"], scored["result"])
    parents = [*scientific.values(), manifest, *(ref for key, ref in control.CONTROL.items() if key != "result"),
               JUNE["terminal"], JUNE["final"], manifest_score, scored["result"], scored["plan"]]
    for key in ("price_fact_target_certificate", "price_fact_fit_statistics"):
        parents.append(new_plan["inputs"][key])
    return new_plan, candidate, members, old_term, old_members, scored, parents


def authenticated_train_headers():
    """Make the source qualification from one matched read of each scientific result."""
    _, candidate, new_members, sci005, old_members, _, _ = _archive_metadata()
    result = {}
    for kind, terminal, members in (("train_candidate", candidate, new_members), ("train_sci005", sci005, old_members)):
        saved = host.read(terminal["result"])
        packet = saved["TRAIN_FINAL"]
        prediction = packet["prediction"]
        need(saved["complete"] is True and saved["SCORE_rows"] == 0 and saved["test_data_used"] is False
             and saved["plan"] == terminal["plan"] and saved["claim"] == terminal["claim"]
             and packet["all_TRAIN_issues_scored"] is packet["all_raw_published_arrays_finite"] is True
             and len(prediction["array_headers"]) == 16, "FROZEN_NATIVE_TRAIN_PROGNOSIS")
        june_inputs.members_include(members, prediction["arrays"], terminal["result"])
        result[kind] = {"result": terminal["result"], **prediction}
        del saved, packet
    return result


def bindings(q):
    new_plan, candidate, new_members, sci005, old_members, scored, parents = _archive_metadata()
    need(q["previous_terminal"] == JUNE["terminal"] and q["training_headers"].keys() == {"train_candidate", "train_sci005"}
         and q["rule"] == RULE, "PREBOUND_TRAIN_LEVEL_RULE")
    headers = {}
    inputs = {}
    for kind, terminal, members in (("train_candidate", candidate, new_members), ("train_sci005", sci005, old_members)):
        compiled = q["training_headers"][kind]
        need(compiled["result"] == terminal["result"] and len(compiled["array_headers"]) == 16
             and Path(compiled["arrays"]["path"]) == Path(terminal["result"]["path"]).with_name("TRAIN_FINAL.npz"),
             "EXACT_TRAIN_PREDICTION_SOURCE")
        june_inputs.members_include(members, compiled["arrays"], terminal["result"])
        inputs[kind], headers[kind] = compiled["arrays"], compiled["array_headers"]
    fit_ref = new_plan["inputs"]["price_fact_fit_statistics"]
    stats = host.read(fit_ref)
    cert = host.read(new_plan["inputs"]["price_fact_target_certificate"])
    inputs["train_truth"], headers["train_truth"] = new_plan["inputs"]["price_fact_target_arrays"], cert["array_headers"]
    need(cert["target_arrays"] == inputs["train_truth"] and cert["rows"] == stats["rows"] == ROWS
         and cert["TEST_rows"] == 0 and stats["fit_cutoff_ns"] == june_score.june.TRAIN_UPPER_NS,
         "EXACT_TRAIN_CUTOFF_AND_SUPPORT")
    for kind in ("train_candidate", "train_sci005", "train_truth"):
        for key in AXES:
            need(headers[kind][key] == {"shape": [ROWS], "dtype": "<i8", "sha256": stats[key + "_sha256"]},
                 "EXACT_TRAIN_AXIS")
    prior = june_score._prior(stats, UP, (len(june_score.PRICE_LEADS),))[list(COLUMNS)]
    june, metadata, june_parents = june_inputs.score_bindings(JUNE["capture_terminal"], JUNE["capture_final"])
    old_june_plan = host.read(scored["plan"])
    need(june == old_june_plan["inputs"] and metadata == old_june_plan["metadata"], "EXACT_COMPLETED_JUNE_BINDINGS")
    for kind, key in (("candidate", "candidate_headers"), ("sci005", "reference_headers"), ("truth", "truth_headers")):
        inputs["june_" + kind], headers["june_" + kind] = june[kind], metadata[key]
    parents = list({ref["path"]: ref for ref in [*parents, *june_parents]}.values())
    return inputs, {"headers": headers, "fit_statistics": fit_ref, "prior": prior.tolist(),
                    "persistence_forecast": metadata["persistence_forecast"],
                    "june_comparison": scored["result"], "rule": RULE}, parents, JUNE["terminal"]


def _selected(inputs, headers, key, columns):
    pack = decode_selected(inputs[key], headers[key], (*AXES, *columns))
    for name in columns:
        pack[name] = np.ascontiguousarray(pack[name][:, COLUMNS])
    return pack


def _match_axes(*packs):
    for pack in packs[1:]:
        need(all(np.array_equal(packs[0][axis], pack[axis]) for axis in AXES), "MATCHED_ISSUE_AND_SOURCE_AXES")


def derive_offsets(candidate, sci005, net, known):
    need(all(value.shape == net.shape for value in (candidate, sci005, known))
         and net.ndim == 2 and net.shape[1] == len(LEADS) and known.dtype == np.bool_
         and np.isfinite(net[known]).all() and np.isfinite(candidate).all() and np.isfinite(sci005).all(),
         "FINITE_MATCHED_TRAIN_PANEL")
    valid = known & (net != 0.0)
    counts = valid.sum(axis=0)
    need(np.all(counts > 0), "OBSERVED_TRAIN_NONZERO_SUPPORT")
    delta = candidate.astype(np.float64) - sci005.astype(np.float64)
    return np.sum(delta, where=valid, axis=0, dtype=np.float64) / counts, counts


def _preserve_order(raw, adjusted):
    order = np.argsort(raw, kind="stable")
    before, after = raw[order], adjusted[order]
    return np.array_equal(before[1:] > before[:-1], after[1:] > after[:-1]) and np.all(after[1:] >= after[:-1])


def _cell(net, known, arms, prior):
    cell = june_score._lead_cell(net, known, arms, prior)
    scores = cell["arms"]
    need(scores["centered_up"]["AUC"] == scores["centered_at_sci005_level"]["AUC"], "UNCHANGED_RANK_AUC")
    return cell


def _effects(cell):
    arms = cell["arms"]
    result = {}
    for key in ("NLL", "Brier"):
        candidate, adjusted, baseline = (arms[name][key] for name in ARM_NAMES[1:3] + (ARM_NAMES[0],))
        need(all(value is not None for value in (candidate, adjusted, baseline)), "OBSERVED_PROPER_SCORES")
        result[key] = {"total_candidate_minus_sci005": candidate - baseline,
                       "removed_by_TRAIN_level": candidate - adjusted,
                       "remaining_after_TRAIN_level": adjusted - baseline}
    return result


def _group_cells(issues, net, known, arms, priors, groups):
    need(issues.shape == groups.shape and np.all(groups[1:] >= groups[:-1]), "CHRONOLOGICAL_SCORE_GROUPS")
    first = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1, len(groups)]
    cells = defaultdict(list)
    for left, right in zip(first[:-1], first[1:], strict=True):
        take = slice(left, right)
        for index, lead in enumerate(LEADS):
            cell = _cell(net[take, index], known[take, index],
                         {name: logits[take, index] for name, logits in arms.items()}, priors[index])
            cells[str(lead)].append(cell)
    return dict(cells)


def evaluate(issues, net, known, arms, priors, groups):
    need(all(values.shape == net.shape for values in arms.values()) and len(priors) == len(LEADS),
         "MATCHED_SCORE_GEOMETRY")
    for index in range(len(LEADS)):
        valid = known[:, index] & (net[:, index] != 0.0)
        need(_preserve_order(arms["centered_up"][valid, index], arms["centered_at_sci005_level"][valid, index]),
             "UNCHANGED_TIES_AND_ORDER")
    by_lead = {str(lead): _cell(net[:, i], known[:, i], {key: values[:, i] for key, values in arms.items()}, priors[i])
               for i, lead in enumerate(LEADS)}
    pooled = june_score._pool_conditional(list(by_lead.values()))
    group_cells = _group_cells(issues, net, known, arms, priors, groups)
    by_group_lead = {lead: june_score._pool_conditional(cells) for lead, cells in group_cells.items()}
    group_pooled = june_score._pool_conditional(list(by_group_lead.values()))
    grouped = {"arms": {arm: cell["AUC"] for arm, cell in group_pooled["arms"].items()},
               "comparable_pairs": group_pooled["support"]["comparable_pairs"],
               "per_lead": {lead: {"arms": {arm: data["AUC"] for arm, data in cell["arms"].items()},
                                   "comparable_pairs": cell["support"]["comparable_pairs"]}
                            for lead, cell in by_group_lead.items()},
               "time_groups": int(len(np.unique(groups)))}
    return {"pooled": pooled, "per_lead": by_lead, "within_time_group": grouped,
            "proper_score_deltas": {"pooled": _effects(pooled), "per_lead": {
                lead: _effects(cell) for lead, cell in by_lead.items()}}}


def _matches_june(report, previous):
    for new, old in [(report["pooled"], previous["pooled"])] + [
            (report["per_lead"][lead], previous["per_lead"][lead]) for lead in report["per_lead"]]:
        need(new["support"] == old["support"] and all(new["arms"][key] == old["arms"][key]
             for key in ("centered_up", "sci005", "train_prior")), "EXACT_UNSHIFTED_HISTORICAL_JUNE")
    pairs = report["within_time_group"]
    old_pairs = previous["within_week_AUC"]
    need(pairs["comparable_pairs"] == old_pairs["comparable_pairs"] and all(
         pairs["arms"][key] == old_pairs["arms"][key] for key in ("centered_up", "sci005", "train_prior")),
         "EXACT_UNSHIFTED_WITHIN_WEEK_JUNE")


def _arms(candidate, sci005, offsets, priors):
    centered = candidate[UP].astype(np.float64)
    return {"centered_up": centered, "sci005": sci005[UP],
            "centered_at_sci005_level": centered - offsets,
            "train_prior": np.broadcast_to(logit(priors), centered.shape)}


def _same_persistence_score(issues, net, known, arms, persistence):
    """Within each week and horizon, keep only pairs with the same causal persistence state."""
    days = issues.astype("datetime64[ns]").astype("datetime64[D]")
    weeks = WEEK_START + ((days - WEEK_START) // WEEK_LENGTH) * WEEK_LENGTH
    results = {}
    for index, lead in enumerate(LEADS):
        valid = known[:, index] & (net[:, index] != 0.0)
        keys = np.unique(persistence[valid, index])
        total = 0
        wins = defaultdict(list)
        for week in np.unique(weeks):
            for key in keys:
                take = valid & (weeks == week) & (persistence[:, index] == key)
                side = net[take, index] > 0.0
                up = int(side.sum())
                pairs = up * (len(side) - up)
                if pairs:
                    total += pairs
                    for name in ("centered_up", "sci005"):
                        wins[name].append(pairs * binary.exact_auc(arms[name][take, index], side))
        results[str(lead)] = {"comparable_pairs": total, "persistence_score_strata": len(keys),
                              "arms": {name: fsum(values) / total for name, values in wins.items()} if total else {}}
    return results


def run(inputs, metadata, guard, root, binding, claim):
    headers = metadata["headers"]
    priors = np.asarray(metadata["prior"], dtype=np.float64)
    train_keys = ("train_candidate", "train_sci005", "train_truth")
    guard["active_inputs"] = [inputs[key]["path"] for key in train_keys]
    candidate, sci005 = (_selected(inputs, headers, key, (UP,)) for key in train_keys[:2])
    truth = _selected(inputs, headers, "train_truth", (NET, KNOWN))
    _match_axes(candidate, sci005, truth)
    offsets, counts = derive_offsets(candidate[UP], sci005[UP], truth[NET], truth[KNOWN])
    stats = host.read(metadata["fit_statistics"])
    expected = [stats["class_counts_down_zero_up"][column] for column in COLUMNS]
    arms = _arms(candidate, sci005, offsets, priors)
    months = truth["issue_ns"].astype("datetime64[ns]").astype("datetime64[M]")
    train = evaluate(truth["issue_ns"], truth[NET], truth[KNOWN], arms, priors, months)
    for index, lead in enumerate(LEADS):
        support = train["per_lead"][str(lead)]["support"]
        need([support[key] for key in ("DOWN", "EXACT_ZERO", "UP")] == expected[index]
             and support["DOWN"] + support["UP"] == counts[index], "EXACT_CALIBRATION_TRAIN_SUPPORT")
    del candidate, sci005, truth, arms
    need(set(guard["physical_payload_opens"]) == set(guard["active_inputs"]), "ONLY_TRAIN_BEFORE_OFFSET")
    level = host.publish(root / LEVEL_SEAL, {"plan": binding, "claim": claim, "rule": RULE,
        "lead_minutes": list(LEADS), "TRAIN_offsets_F64": offsets.tolist(), "TRAIN_nonzero_counts": counts.tolist(),
        "june_payload_opens": 0})
    sealed = host.read(level)
    need(sealed["plan"] == binding and sealed["claim"] == claim and sealed["june_payload_opens"] == 0
         and np.array_equal(offsets, sealed["TRAIN_offsets_F64"]), "IMMUTABLE_TRAIN_LEVEL")
    june_keys = ("june_candidate", "june_sci005")
    guard["active_inputs"] = [inputs[key]["path"] for key in june_keys]
    candidate, sci005 = (_selected(inputs, headers, key, (UP,)) for key in june_keys)
    _match_axes(candidate, sci005)
    arms = _arms(candidate, sci005, offsets, priors)
    path_truth = inputs["june_truth"]["path"]
    need(path_truth not in guard["physical_payload_opens"], "JUNE_TRUTH_CLOSED_BEFORE_FORECAST")
    adjusted_digest = binary.digest(arms["centered_at_sci005_level"])
    prediction = host.publish(root / JUNE_SEAL, {"plan": binding, "claim": claim, "train_level": level,
        "adjusted_UP_logit_F64_sha256": adjusted_digest, "rows": len(candidate["issue_ns"]),
        "axes": {axis + "_sha256": binary.digest(candidate[axis]) for axis in AXES},
        "june_truth_opens": 0})
    guard["active_inputs"] = [path_truth]
    truth = _selected(inputs, headers, "june_truth", (NET, KNOWN))
    _match_axes(candidate, truth)
    days = truth["issue_ns"].astype("datetime64[ns]").astype("datetime64[D]")
    weeks = WEEK_START + ((days - WEEK_START) // WEEK_LENGTH) * WEEK_LENGTH
    june = evaluate(truth["issue_ns"], truth[NET], truth[KNOWN], arms, priors, weeks)
    previous = host.read(metadata["june_comparison"])["score"]["conditional_side"]
    _matches_june(june, previous)
    forecast = host.read(metadata["persistence_forecast"])
    persistence = np.asarray(forecast["up_logit_float32"], dtype=np.float32)
    need(persistence.shape == truth[NET].shape and tuple(forecast["lead_minutes"]) == LEADS
         and np.isfinite(persistence).all() and binary.digest(persistence) == forecast["up_logit_sha256"],
         "AUTHENTIC_CAUSAL_PERSISTENCE_SCORE")
    june["within_week_equal_persistence_score"] = _same_persistence_score(
        truth["issue_ns"], truth[NET], truth[KNOWN], arms, persistence)
    need(host.read(prediction)["adjusted_UP_logit_F64_sha256"] == binary.digest(arms["centered_at_sci005_level"]),
         "UNCHANGED_ADJUSTED_FORECAST")
    return {"train_level": level, "june_adjustment": prediction, "TRAIN": train, "June": june,
            "june_original_scores_replayed": True, "rows_TRAIN": ROWS, "rows_June": len(truth["issue_ns"]),
            "forward_calls": 0, "optimizer_updates": 0, "fit_calls": 0, "test_data_used": False}
