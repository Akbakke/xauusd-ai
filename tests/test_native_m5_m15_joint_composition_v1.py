import json

import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from gx1.audit import native_m5_h1_dynamic_linear_v1 as metrics
from gx1.audit import native_m5_m15_quiet_affine_v1 as affine
from gx1.audit import native_m5_m15_joint_composition_v1 as joint


def _case():
    months = np.repeat(np.arange(1, 6, dtype=np.int8), 10)
    labels = {
        "state_activity": np.tile([0, 0, 1, 1, 1, 1, 1, 1, 0, 0], 5).astype(bool),
        "state_activity_known": np.tile([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], 5).astype(bool),
        "state_up": np.tile([0, 0, 0, 0, 1, 1, 0, 0, 0, 0], 5).astype(bool),
        "state_direction_known": np.tile([0, 0, 1, 1, 1, 1, 0, 0, 0, 0], 5).astype(bool),
    }
    position = np.linspace(-0.5, 0.5, len(months))
    activity = {
        "persisted": np.tile([0.5, 0.5, 0.6, 0.6, 0.4, 0.4, 0.7, 0.7, 0.9, 0.9], 5),
        "affine_own": np.tile([-1.0, 0.2, 0.1, 0.8, 0.6, 1.0, 0.9, 0.9, 0.1, 0.1], 5),
        "affine_native": np.tile([-1.3, -0.9, 2.1, 2.5, 0.8, 2.1, -9.0, 7.0, 0.7, 0.7], 5) + position,
        "prior": np.full(len(months), 1.25),
    }
    side = {
        "ordered": np.tile([0.1, 0.3, -1.7, -1.4, 1.0, 2.0, 0.4, 0.3, 0.7, 0.7], 5) + position,
        "persistence": np.tile([0.3, 0.5, 0.3, -0.6, -0.6, 0.5, 0.3, 0.1, 1.0, 1.0], 5),
        "prior": np.full(len(months), -0.26),
    }
    masks = metrics._masks(labels, slice(None))

    def archived(take):
        side_replay = {
            "support": metrics._support(masks, take),
            "arms": {arm: metrics._summarize((activity[key], side[arm]), masks, take)
                     for arm, key in (("ordered", "persisted"), ("persistence", "persisted"), ("prior", "prior"))},
        }
        active, quiet, _, _ = masks
        quiet_replay = affine._report(
            {arm: -activity[arm][take] for arm in ("affine_own", "affine_native")},
            (active | quiet)[take], quiet[take],
        )
        return side_replay, {"scores": {"native_query": {
            "support": quiet_replay["support"],
            "full_lead": quiet_replay["arms"]["affine_native"],
            "references": {"affine_own_state": quiet_replay["arms"]["affine_own"]},
        }}}

    side_pool, quiet_pool = archived(slice(None))
    side_months, quiet_months = {}, {}
    for month in range(1, 6):
        side_months[f"2026-{month:02d}"], quiet_months[f"2026-{month:02d}"] = archived(months == month)
    kwargs = {
        "expected_side": {"pooled": side_pool, "monthly": side_months},
        "expected_affine": {"pooled": quiet_pool, "months": quiet_months},
        "months": months,
    }
    return (activity, side, labels), kwargs


def test_matched_joint_probabilities_scores_and_interactions_use_same_outcomes():
    inputs, kwargs = _case()
    activity, side, labels = inputs
    result = joint.score(*inputs, **kwargs)
    json.dumps(result, allow_nan=False)
    pooled = result["pooled"]
    assert pooled["support"] == {"rows": 50, "QUIET": 10, "UP": 10, "DOWN": 10,
                                 "activity_UNKNOWN": 10, "active_side_UNKNOWN": 10}
    assert pooled["quiet_activity_known"]["support"]["known_count"] == 40
    assert pooled["conditional_side"]["ordered"]["known"] == 20
    assert pooled["original_prior"] == kwargs["expected_side"]["pooled"]["arms"]["prior"]
    assert pooled["joint"]["persisted"]["ordered"] == kwargs["expected_side"]["pooled"]["arms"]["ordered"]["joint"]
    assert len(result["monthly"]) == 5
    assert all(report["joint"]["affine_native"]["ordered"]["known"] == 6 for report in result["monthly"].values())

    resolved = labels["state_activity_known"] & (~labels["state_activity"] | labels["state_direction_known"])
    truth = np.where(labels["state_activity"][resolved], 1 + labels["state_up"][resolved], 0)
    for activity_arm in joint.ACTIVITY_ARMS:
        p_active = expit(activity[activity_arm][resolved])
        for side_arm in joint.SIDE_ARMS:
            scored = pooled["joint"][activity_arm][side_arm]
            p_up = expit(side[side_arm][resolved])
            p = np.column_stack((1 - p_active, p_active * (1 - p_up), p_active * p_up))
            assert scored["known"] == len(p)
            assert scored["NLL"] == pytest.approx(-np.log(p[np.arange(len(p)), truth]).mean())
            assert scored["Brier"] == pytest.approx(np.square(p - np.eye(3)[truth]).sum(axis=1).mean())
            for index, name in enumerate(("QUIET", "DOWN", "UP")):
                assert scored["one_vs_rest"][name]["AUC"] == pytest.approx(roc_auc_score(truth == index, p[:, index]))
                assert scored["one_vs_rest"][name]["AP"] == pytest.approx(average_precision_score(truth == index, p[:, index]))

    gains = pooled["gains"]
    interaction = gains["interaction"]["affine_native"]
    assert interaction["NLL"] == pytest.approx(0.0, abs=1e-15)
    assert abs(interaction["Brier"]) > 1e-3
    assert gains["activity_replacement"]["affine_native"]["ordered"]["NLL"] == pytest.approx(
        (pooled["activity_on_joint_rows"]["persisted"]["NLL"]
         - pooled["activity_on_joint_rows"]["affine_native"]["NLL"])
    )
    assert set(gains["affine_native_vs_affine_own"]["ordered"]) == {
        "NLL", "Brier", "UP_AUC", "UP_AP", "DOWN_AUC", "DOWN_AP", "QUIET_AUC", "QUIET_AP",
    }


@pytest.mark.parametrize("corrupt", ("side_rank", "prior", "affine_score", "months", "affine_sign"))
def test_archive_and_axis_changes_fail_closed(corrupt):
    inputs, kwargs = _case()
    activity, side, _ = inputs
    if corrupt == "side_rank":
        kwargs["expected_side"]["monthly"]["2026-03"]["arms"]["ordered"]["joint"]["one_vs_rest"]["UP"]["AUC"] += 0.1
        reason = "ARCHIVED_SIDE_ARM:2026-03:ordered:joint"
    elif corrupt == "prior":
        side["prior"] *= -1
        reason = "ARCHIVED_SIDE_ARM:pooled:prior:side"
    elif corrupt == "affine_score":
        kwargs["expected_affine"]["months"]["2026-04"]["scores"]["native_query"]["full_lead"]["NLL_sum"] += 1
        reason = "ARCHIVED_JOINT_INPUT:2026-04:affine_native"
    elif corrupt == "months":
        kwargs["months"][0] = 2
        reason = "EXACT_CHRONOLOGICAL_MONTH_AXIS"
    else:
        activity["affine_native"] *= -1
        reason = "ARCHIVED_JOINT_INPUT:pooled:affine_native"
    with pytest.raises(ValueError, match=reason):
        joint.score(*inputs, **kwargs)
