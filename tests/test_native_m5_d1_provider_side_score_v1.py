import numpy as np
import pytest

from gx1.audit import native_m5_d1_provider_side_score_v1 as score
from gx1.audit import native_m5_provider_d1_metrics_v1 as metrics


def _fixture():
    window = {
        "target_start_ns": np.array([10, 10, 10, 20, 30, 30, 40, -1], dtype=np.int64),
        "mature": np.array([1, 1, 1, 1, 1, 1, 1, 0], dtype=bool),
        "activity_known": np.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=bool),
        "activity": np.array([1, 1, 1, 1, 0, 1, 0, 0], dtype=bool),
        "side_known": np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=bool),
        "side_up": np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=bool),
    }
    prior = np.full(8, 0.2)
    persistence = np.array([0.2, 0.3, 0.1, 0.1, 0., 0., 0., 0.])
    genuine = np.array([0.3, 0.4, -0.1, 0.05, 0., 0., 0., 0.])
    native = np.array([0.4, 0.5, 0.2, -0.3, 0., 0., 0., 0.])
    activity = np.array([0.5, 0.4, 0.3, 0.25, -0.8, 0.6, 0., 0.])
    return window, (prior, persistence, genuine, native), activity


def test_uses_canonical_scores_and_per_head_bar_mass():
    window, side, activity = _fixture()
    report = score.score_side(window, *side, activity_logit=activity)
    canonical = metrics.score_provider(window, {
        "prior": np.column_stack((activity, side[0])),
        "persistence": np.column_stack((activity, side[1])),
        "candidate": np.column_stack((activity, side[3])),
    })
    for key in ("UP", "DOWN", "QUIET", "activity_UNKNOWN", "active_side_UNKNOWN", "side", "activity"):
        assert report["support"][key] == canonical["support"][key]
    assert report["support"]["UP"] == 3 and report["support"]["DOWN"] == 1
    assert report["support"]["QUIET"] == report["support"]["active_side_UNKNOWN"] == 1
    assert report["support"]["activity_UNKNOWN"] == 2

    issue, bars = report["issue_weighted"], report["equal_provider_bar"]
    assert issue["arms"]["native"]["weight"] == 4
    assert bars["arms"]["native"]["weight"] == pytest.approx(2)
    assert bars["shared_activity"]["weight"] == pytest.approx(3)
    assert issue["arms"]["native"]["positive_fraction"] == 0.75
    assert bars["arms"]["native"]["positive_fraction"] == pytest.approx(0.5)
    for name in ("issue_weighted", "equal_provider_bar"):
        result, expected = report[name], canonical[name]["arms"]["candidate"]
        for key, value in expected["side"].items():
            assert result["arms"]["native"][key] == value
        for key, value in expected["activity"].items():
            assert result["shared_activity"][key] == value
        native, genuine = (result["arms"][arm] for arm in ("native", "genuine"))
        assert native["mean_probability_error"] == native["mean_probability"] - native["positive_fraction"]
        gain = result["gains"]["native"]["genuine"]
        assert gain["NLL"] == genuine["NLL"] - native["NLL"]
        assert gain["Brier"] == genuine["Brier"] - native["Brier"]
        for key in ("positive_AUC", "positive_AP", "negative_AP"):
            assert gain[key] == native[key] - genuine[key]


def test_side_predictions_never_score_quiet_or_either_unknown():
    window, side, activity = _fixture()
    report = score.score_side(window, *side, activity_logit=activity)
    replaced = tuple(np.where(window["side_known"], z, 90.) for z in side)
    assert score.score_side(window, *replaced, activity_logit=activity) == report


@pytest.mark.parametrize("known_rows", (0, 3))
def test_missing_or_single_side_support_keeps_ranking_undefined(known_rows):
    window, side, _ = _fixture()
    window["side_known"][known_rows:] = False
    window["side_up"][known_rows:] = False
    report = score.score_side(window, *side)
    assert report["support"]["side"]["known_issue_rows"] == known_rows
    for scope in ("issue_weighted", "equal_provider_bar"):
        result = report[scope]
        assert "shared_activity" not in result
        for arm in result["arms"].values():
            assert arm["positive_AUC"] is arm["positive_AP"] is arm["negative_AP"] is None
            assert (arm["NLL"] is None) == (known_rows == 0)
            assert (arm["mean_signed_logit"] is None) == (known_rows == 0)


def test_rejects_noncanonical_prediction_dtype_and_support_masks():
    window, side, activity = _fixture()
    with pytest.raises(ValueError, match="EXACT_MATCHED_F64_LOGITS"):
        score.score_side(window, *side, activity_logit=activity.astype(np.float32))
    window["side_known"][4] = True
    with pytest.raises(ValueError, match="CANONICAL_PROVIDER_OBSERVABILITY"):
        score.score_side(window, *side)
