"""One frozen prior-level comparison on archived five-side forecasts."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from gx1.audit import native_m5_five_side_pair_work_v1 as five

bar, host, support = five.bar, five.host, five.bar.support
NAME = "M5_FIVE_SIDE_PRIOR_LEVEL_20261216_001"
PARENT = "M5_PRICE_FACT_AUX0_FIVE_SIDE_SCOUT_20261216_001"
TERMINAL = support.control.pin(
    PARENT + "/TERMINAL.json", "ba2c94e46dda78db3f35c54ee8befed429bda6a2e633e589fba658e3b76d9516")
LEVEL_SEAL = "FROZEN_LEVEL.json"
FORECAST_SEAL = "FROZEN_FORECAST.json"
TF_INDICES = {"M5": 0, "M15": 1}
FIT_ROWS, SCORE_ROWS = 24576, 17627
RULE = "Match the unlabeled FIT issue mean to the fixed original TRAIN prior by one F64 logit intercept."


def _need(ok, reason):
    if not bool(ok):
        raise ValueError("FIVE_SIDE_PRIOR_LEVEL_" + reason)


def bindings():
    """Bind the two archived candidate forecast packets and original TRAIN truth."""
    policy = host.read(host.file_ref(host.POLICY))
    _need(policy[PARENT.lower()]["terminal"] == TERMINAL, "EXACT_FIVE_SIDE_PARENT")
    record, members, parents = five.pair._consumed(policy, PARENT)
    measured = record["measured"]
    _need(measured["method"] == five.METHOD and measured["TRAIN_only"] is True
          and measured["test_data_used"] is False and measured["DEV_rows"] == 0
          and measured["fit_issue_rows"] == FIT_ROWS and measured["score_issue_rows"] == SCORE_ROWS,
          "EXACT_ORIGINAL_TRAIN_SCOPE")
    inputs, truth, target_refs = support.bindings()
    plan = host.read(record["plan"])
    _need(inputs[support.ROLE] == plan["inputs"][support.ROLE], "EXACT_ORIGINAL_TARGET_LINEAGE")
    stats = support.control.control_metadata()[0]["inputs"]["fit_statistics"]
    priors = host.read(stats)["state_probability_float64"]["S"]
    metadata = {"truth": truth, "forecasts": {}, "prior": {}, "archived_Q1_score": {}, "rule": RULE, "rows": SCORE_ROWS}
    for role, owner, rows in (("fit", "fit_candidate", FIT_ROWS), ("score", "Q1_candidate", SCORE_ROWS)):
        packet = measured["forecasts"][owner]
        ref = packet["arrays"]
        headers = packet["array_headers"]
        _need(members[ref["path"]] == ref["sha256"]
              and all(headers[k]["shape"] == [rows] for k in bar.AXES)
              and headers["side_logits"]["shape"] == [rows, len(five.TIMEFRAMES)],
              "EXACT_FIVE_SIDE_ARCHIVE:" + role)
        inputs[role] = ref
        metadata["forecasts"][role] = headers
    for tf, index in TF_INDICES.items():
        _need(five.TIMEFRAMES[index] == tf and 0 < priors[index] < 1, "EXACT_PRIOR_TF_AXIS")
        metadata["prior"][tf] = priors[index]
        metadata["archived_Q1_score"][tf] = measured["scores"]["score"]["candidate"][tf]["side"]
    documents = {ref["path"]: ref for ref in [*parents, *target_refs, stats]}
    return inputs, metadata, list(documents.values()), TERMINAL


def prior_level(logits, probability):
    """Translate a frozen logit series without using labels or ranking changes."""
    _need(logits.ndim == 1 and logits.size > 0 and np.isfinite(logits).all() and 0 < probability < 1,
          "FINITE_PRIOR_AND_LOGITS")
    center = float(logit(probability))
    offset = brentq(lambda shift: float(expit(logits + shift).mean()) - probability,
                    center - float(logits.max()) - 1, center - float(logits.min()) + 1, xtol=1e-13)
    _need(abs(float(expit(logits + offset).mean()) - probability) < 1e-12, "EXACT_FIT_PRIOR_LEVEL")
    return float(offset)


def _decode(guard, ref, headers, keys):
    guard["active_inputs"] = [ref["path"]]
    try:
        return bar.decode_selected(ref, headers, keys)
    finally:
        guard["active_inputs"] = []


def run(inputs, metadata, guard, root, binding, claim):
    _need(guard["enabled"] and not guard["physical_payload_opens"], "FRESH_GUARD")
    keys = (*bar.AXES, "side_logits")
    headers = metadata["forecasts"]
    fit = _decode(guard, inputs["fit"], headers["fit"], keys)
    offsets = {tf: prior_level(fit["side_logits"][:, j].astype(np.float64), metadata["prior"][tf])
               for tf, j in TF_INDICES.items()}
    _need(set(guard["physical_payload_opens"]) == {inputs["fit"]["path"]}, "UNLABELED_FIT_ONLY")
    level = host.publish(root / LEVEL_SEAL, {"plan": binding, "claim": claim, "offsets": offsets,
                                            "FIT_rows": len(fit["issue_ns"]), "rule": RULE})
    fitted = host.read(level)["offsets"]
    score = _decode(guard, inputs["score"], headers["score"], keys)
    _need(fit["issue_ns"][-1] < score["issue_ns"][0], "FIT_ISSUES_PRECEDE_SCORE")
    adjusted = {tf: score["side_logits"][:, j].astype(np.float64) + fitted[tf] for tf, j in TF_INDICES.items()}
    _need(set(guard["physical_payload_opens"]) == {inputs["fit"]["path"], inputs["score"]["path"]},
          "NO_OUTCOME_OPEN_BEFORE_FORECAST_SEAL")
    sealed = host.publish(root / FORECAST_SEAL, {
        "plan": binding, "claim": claim, "level": level, "raw_Q1": inputs["score"],
        "adjusted_logit_sha256": {tf: bar.digest(z) for tf, z in adjusted.items()},
        "Q1_axis_sha256": {key: bar.digest(score[key]) for key in bar.AXES},
    })
    frozen = host.read(sealed)
    truth = _decode(guard, inputs[support.ROLE], metadata["truth"]["array_headers"], support.MEMBERS)
    target = {key: truth["state__" + key] for key in support.joint.JOINT_STATE_KEYS}
    target["target_observation_certificate_ref"] = metadata["truth"]["observation_certificate"]
    masks = support.objective._joint_state_path_masks(
        target, rows=support.ROWS, fold_upper_ns=support.UPPER_NS,
        observation_contracts=metadata["truth"]["observation_contracts"], observation_role="TRAIN")
    issue = truth["issue_ns"]
    positions = np.searchsorted(issue, score["issue_ns"])
    _need(np.all(positions < len(issue)) and np.array_equal(issue[positions], score["issue_ns"])
          and np.array_equal(truth["source_rows"][positions], score["source_rows"]), "EXACT_Q1_CLOCK_JOIN")
    report = {}
    for tf, j in TF_INDICES.items():
        up, starts = target["side_up"][:, j], target["target_start_ns"][:, j]
        chosen, _, _ = bar._earliest_certified_by_bar(issue, starts, up, masks["S"][:, j])
        chosen = chosen[(chosen >= positions[0]) & (chosen <= positions[-1])]
        take = np.searchsorted(positions, chosen)
        _need(np.array_equal(positions[take], chosen) and bar.digest(adjusted[tf]) == frozen["adjusted_logit_sha256"][tf],
              "EXACT_CERTIFIED_SCORE_AND_FROZEN_FORECAST")
        args = (up[chosen], issue[chosen], metadata["prior"][tf])
        raw = bar._score_selection(score["side_logits"][take, j], *args)
        translated = bar._score_selection(adjusted[tf][take], *args)
        _need(raw == metadata["archived_Q1_score"][tf]
              and raw["within_UTC_issue_month"] == translated["within_UTC_issue_month"], "EXACT_RAW_REPLAY_AND_RANK")
        decision = bar.binary_summary(adjusted[tf][take], up[chosen], train_positive_prior=metadata["prior"][tf])
        report[tf] = {"raw": raw, "adjusted": translated, "offset": fitted[tf],
                      "adjusted_recall_UP": decision["recall_positive"],
                      "adjusted_recall_DOWN": decision["recall_negative"]}
    return {"level": level, "forecast": sealed, "Q1": report, "rows": len(positions),
            "TRAIN_only": True, "outcome_opened_after_forecast_seal": True,
            "fit_calls": 0, "NN_forwards": 0, "test_data_used": False}
