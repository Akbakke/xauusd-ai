"""Score frozen M15 +15 SIDE and QUIET heads on their common outcome axis."""

import numpy as np

from gx1.audit import native_m5_five_tf_probability_model_v1 as five_tf
from gx1.audit import native_m5_h1_dynamic_linear_v1 as metrics
from gx1.audit import native_m5_m15_quiet_affine_v1 as affine


SCHEMA = "gx1_native_m5_m15_joint_composition_v1"
ACTIVITY_ARMS = ("persisted", "affine_own", "affine_native")
SIDE_ARMS = ("persistence", "ordered")
LABEL_KEYS = ("state_activity", "state_activity_known", "state_up", "state_direction_known")
PROPER_FIELDS = ("NLL", "Brier")
_FLOAT_FIELDS = (*PROPER_FIELDS, "NLL_sum", "Brier_sum", "mean_probability")


def _need(ok, reason):
    if not ok:
        raise ValueError("M15_JOINT_COMPOSITION_" + reason)


def _validate_logits(logits, arms, shape, name):
    _need(set(logits) == {*arms, "prior"} and all(
        isinstance(v, np.ndarray) and v.shape == shape and v.dtype == np.float64
        and np.isfinite(v).all() for v in logits.values()
    ), "EXACT_FINITE_" + name + "_LOGITS")


def _replay_side(actual, expected, context):
    for name, head in actual.items():
        archived = expected[name]
        _need(head.keys() == archived.keys() and all(
            affine.quiet._same_sum(v, archived[k]) if k in _FLOAT_FIELDS else v == archived[k]
            for k, v in head.items()
        ), "ARCHIVED_SIDE_ARM:" + context + ":" + name)


def _gain(candidate, reference):
    result = five_tf._gains(candidate, reference, five_tf.JOINT_METRICS)
    for name, rank in candidate["one_vs_rest"].items():
        rank_gain = five_tf._gains(rank, reference["one_vs_rest"][name], {"AUC": 1, "AP": 1})
        result.update({f"{name}_{metric}": value for metric, value in rank_gain.items()})
    return result


def _section(activity_logits, side_logits, masks, take, expected_side, expected_affine, context):
    support = metrics._support(masks, take)
    _need(support == expected_side["support"], "ARCHIVED_SIDE_SUPPORT:" + context)
    selected_masks = tuple(mask[take] for mask in masks)
    active, quiet, side, up = selected_masks
    activity = {arm: logits[take] for arm, logits in activity_logits.items()}
    conditional = {arm: logits[take] for arm, logits in side_logits.items()}

    original = {
        arm: metrics._summarize((activity["persisted"], conditional[arm]), selected_masks, slice(None))
        for arm in SIDE_ARMS
    }
    prior = metrics._summarize((activity["prior"], conditional["prior"]), selected_masks, slice(None))
    for arm, scored in {**original, "prior": prior}.items():
        _replay_side(scored, expected_side["arms"][arm], context + ":" + arm)

    calibrated = {"affine_own": -activity["affine_own"], "affine_native": -activity["affine_native"]}
    quiet_replay = affine._report(calibrated, active | quiet, quiet)
    _need(quiet_replay["support"] == expected_affine["support"], "ARCHIVED_QUIET_SUPPORT:" + context)
    for arm, archived in (
        ("affine_own", expected_affine["references"][affine.AFFINE_STATE]),
        ("affine_native", expected_affine["full_lead"]),
    ):
        affine._match_arm(quiet_replay["arms"][arm], archived, "ARCHIVED_JOINT_INPUT:" + context + ":" + arm)

    joint = {"persisted": {arm: original[arm]["joint"] for arm in SIDE_ARMS}}
    for arm in calibrated:
        joint[arm] = {side_arm: metrics._joint(activity[arm], conditional[side_arm], quiet, side, up)
                      for side_arm in SIDE_ARMS}
    activity_on_joint = {}
    resolved = quiet | side
    for arm, logits in activity.items():
        z, y = logits[resolved], active[resolved]
        nll = np.logaddexp(0.0, np.where(y, -z, z))
        activity_on_joint[arm] = metrics._proper(nll, (metrics.expit(z) - y) ** 2)

    pairings = [(arm, side_arm, joint[arm][side_arm], original[side_arm]["side"])
                for arm in ACTIVITY_ARMS for side_arm in SIDE_ARMS]
    pairings.append(("prior", "prior", prior["joint"], prior["side"]))
    for arm, side_arm, joint_score, side_score in pairings:
        activity_score = activity_on_joint[arm]
        _need(joint_score["known"] == activity_score["known"] == int(resolved.sum())
              and affine.quiet._same_sum(joint_score["NLL_sum"], activity_score["NLL_sum"] + side_score["NLL_sum"]),
              "JOINT_NLL_DECOMPOSITION:" + context + ":" + arm + ":" + side_arm)

    base = joint["persisted"]["persistence"]
    side_replacement = {arm: _gain(scores["ordered"], scores["persistence"]) for arm, scores in joint.items()}
    activity_replacement = {
        arm: {side_arm: _gain(joint[arm][side_arm], joint["persisted"][side_arm]) for side_arm in SIDE_ARMS}
        for arm in calibrated
    }
    native_vs_affine_own = {
        arm: _gain(joint["affine_native"][arm], joint["affine_own"][arm]) for arm in SIDE_ARMS
    }
    interaction = {}
    for arm in calibrated:
        interaction[arm] = {
            metric: (side_replacement[arm][metric] - side_replacement["persisted"][metric]
                     if base[metric] is not None else None)
            for metric in PROPER_FIELDS
        }
        _need(affine.quiet._same_sum(interaction[arm]["NLL"], 0.0 if base["NLL"] is not None else None),
              "ZERO_NLL_INTERACTION:" + context + ":" + arm)
    return {
        "support": support,
        "joint": joint,
        "conditional_side": {arm: scored["side"] for arm, scored in original.items()},
        "quiet_activity_known": quiet_replay,
        "activity_on_joint_rows": activity_on_joint,
        "original_prior": prior,
        "gains": {
            "side_replacement": side_replacement,
            "activity_replacement": activity_replacement,
            "affine_native_vs_affine_own": native_vs_affine_own,
            "both_replacements_vs_original_persistence": {arm: _gain(joint[arm]["ordered"], base) for arm in calibrated},
            "interaction": interaction,
        },
    }


def score(activity_logits, side_logits, labels, *, expected_side, expected_affine, months):
    """Compare six frozen cells and replay the original prior without fitting.

    Supply finite F64 logits for P(ACTIVE) and P(UP | ACTIVE), including each
    original fixed prior. The aligned labels are the four boolean M15 +15
    vectors. Months are the chronological integer month IDs 1 through 5.
    Archived SIDE is the later.targets.M15 object and archived affine QUIET
    is the later object. The caller authenticates all row axes.
    """
    names = five_tf.LATER_MONTHS
    _need(isinstance(months, np.ndarray) and months.ndim == 1
          and np.issubdtype(months.dtype, np.integer) and np.array_equal(np.unique(months), np.arange(1, 6))
          and np.all(months[1:] >= months[:-1]), "EXACT_CHRONOLOGICAL_MONTH_AXIS")
    shape = months.shape
    _need(set(labels) == set(LABEL_KEYS) and all(
        isinstance(v, np.ndarray) and v.shape == shape and v.dtype == np.bool_ for v in labels.values()
    ), "EXACT_NATIVE_LABEL_ARRAYS")
    _validate_logits(activity_logits, ACTIVITY_ARMS, shape, "ACTIVITY")
    _validate_logits(side_logits, SIDE_ARMS, shape, "SIDE")
    _need(set(expected_side["monthly"]) == set(expected_affine["months"]) == set(names), "ARCHIVED_MONTHS")

    masks = metrics._masks(labels, slice(None))
    pooled = _section(activity_logits, side_logits, masks, slice(None), expected_side["pooled"],
                      expected_affine["pooled"]["scores"]["native_query"], "pooled")
    monthly = {
        month: _section(activity_logits, side_logits, masks, months == i, expected_side["monthly"][month],
                        expected_affine["months"][month]["scores"]["native_query"], month)
        for i, month in enumerate(names, 1)
    }
    _need(all(sum(cell["support"][k] for cell in monthly.values()) == count
              for k, count in pooled["support"].items()), "EXACT_MONTH_PARTITION")
    return {"schema_version": SCHEMA, "timeframe": "M15", "lead_minutes": 15, "pooled": pooled, "monthly": monthly}
