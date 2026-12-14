import json

import numpy as np
import pytest

from gx1.audit import native_m5_prospective_side_score_v1 as scoring
from tests.test_native_m5_frozen_side_issue_predict_v1 import _fixture, _forecast


def _issued_and_labels():
    current, warm, latent, axis, frozen, _ = _fixture()
    issued = _forecast(current, warm, latent, axis, frozen)
    rows = len(axis["issue_ns"])
    columns = len(scoring.predictor.TIMEFRAMES)
    truth = np.arange(rows * columns).reshape(rows, columns) % 6
    labels = {
        **{key: value.copy() for key, value in axis.items()},
        "state_activity": np.isin(truth, (2, 3, 4)),
        "state_activity_known": np.isin(truth, (1, 2, 3, 4)),
        "state_up": np.isin(truth, (4, 5)),
        "state_direction_known": np.isin(truth, (1, 3, 4, 5)),
    }
    maturity_ns = int(axis["issue_ns"][-1]) + max(scoring.predictor.LEADS_MINUTES) * scoring.MINUTE_NS
    return issued, labels, maturity_ns + scoring.TICK_NS


def test_five_held_forecasts_match_existing_scorer_with_exact_support():
    issued, labels, cutoff_ns = _issued_and_labels()
    result = scoring.score_issued(issued, labels, observation_cutoff_ns=cutoff_ns)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["observation_cutoff_ns"] == cutoff_ns
    assert tuple(result["targets"]) == scoring.predictor.TIMEFRAMES

    for index, tf in enumerate(scoring.predictor.TIMEFRAMES):
        expected_labels = {key: labels[key][:, index] for key in scoring.LABEL_FIELDS}
        masks = scoring.metrics._masks(expected_labels, slice(None))
        target = result["targets"][tf]
        assert target["support"] == scoring.metrics._support(masks, slice(None))
        assert all(target["support"][key] > 0 for key in ("QUIET", "activity_UNKNOWN", "active_side_UNKNOWN", "UP", "DOWN"))
        for arm, forecast in issued["forecasts"][tf].items():
            assert target["status"] == forecast["status"]
            expected = scoring.state_model._summarize(forecast["activity_logit"], forecast["conditional_up_logit"], masks)
            assert target["arms"][arm] == expected
            if tf == "D1":
                assert expected["joint"] is None
                assert expected["activity"]["NLL_infinite"] is True
                assert expected["activity"]["NLL"] is None
            else:
                assert expected["joint"]["one_vs_rest"]["UP"]["AUC"] is not None
                assert expected["joint"]["one_vs_rest"]["DOWN"]["AUC"] is not None


@pytest.mark.parametrize(("field", "flip", "error"), [
    ("issue_ns", lambda x: x + scoring.TICK_NS, "LABEL_JOIN:issue_ns"),
    ("source_rows", lambda x: x + 1, "LABEL_JOIN:source_rows"),
    ("state_activity_known", np.zeros_like, "LABEL_MASKS"),
    ("state_direction_known", np.zeros_like, "LABEL_MASKS"),
])
def test_bad_label_axes_and_masks_fail_before_scoring(monkeypatch, field, flip, error):
    issued, labels, cutoff_ns = _issued_and_labels()
    labels[field] = flip(labels[field])
    monkeypatch.setattr(scoring.state_model, "_summarize",
                        lambda *_: pytest.fail("Invalid label packet reached scoring"))
    with pytest.raises(ValueError, match=error):
        scoring.score_issued(issued, labels, observation_cutoff_ns=cutoff_ns)


def test_common_maturity_is_strict_and_overflow_safe():
    issued, labels, cutoff_ns = _issued_and_labels()
    with pytest.raises(ValueError, match="COMMON_MATURITY"):
        scoring.score_issued(issued, labels, observation_cutoff_ns=cutoff_ns - scoring.TICK_NS)

    limit = int(np.iinfo(np.int64).max)
    delta = limit - limit % scoring.TICK_NS - int(issued["issue_ns"][-1])
    issued["issue_ns"] += delta
    labels["issue_ns"] += delta
    with pytest.raises(ValueError, match="COMMON_MATURITY"):
        scoring.score_issued(issued, labels, observation_cutoff_ns=limit)


def test_rejects_inverted_leads_and_fabricated_d1_joint():
    issued, labels, cutoff_ns = _issued_and_labels()
    original_leads = issued["lead_minutes"]
    issued["lead_minutes"] = original_leads[::-1]
    with pytest.raises(ValueError, match="ISSUED_AXIS:lead_minutes"):
        scoring.score_issued(issued, labels, observation_cutoff_ns=cutoff_ns)
    issued["lead_minutes"] = original_leads
    issued["forecasts"]["D1"]["candidate"] = issued["forecasts"]["M15"]["candidate"]
    with pytest.raises(ValueError, match="FORECAST_STATUS:SIDE_ONLY"):
        scoring.score_issued(issued, labels, observation_cutoff_ns=cutoff_ns)


def test_rejects_values_not_matching_authenticated_logits():
    issued, labels, cutoff_ns = _issued_and_labels()
    issued["forecasts"]["M15"]["prior"]["joint_log_probability"][0, 0] += 0.25
    with pytest.raises(ValueError, match="FORECAST_VALUES:joint_log_probability"):
        scoring.score_issued(issued, labels, observation_cutoff_ns=cutoff_ns)


def test_unrepresented_side_keeps_rank_undefined():
    issued, labels, cutoff_ns = _issued_and_labels()
    labels["state_up"][:] = False
    result = scoring.score_issued(issued, labels, observation_cutoff_ns=cutoff_ns)
    for target in result["targets"].values():
        assert target["support"]["UP"] == 0
        side = target["arms"]["candidate"]["side"]
        assert side["positive_AP"] is side["negative_AP"] is side["positive_AUC"] is None



def test_rank_witness_roundtrips_exact_scores_and_keeps_typed_masks():
    issued, labels, cutoff_ns = _issued_and_labels()
    score, witness = scoring.score_issued_with_witness(issued, labels, observation_cutoff_ns=cutoff_ns)
    held = json.loads(json.dumps(witness, allow_nan=False))
    assert scoring.score_rank_witness(held, observation_cutoff_ns=cutoff_ns) == score
    held["labels"]["state_direction_known"][0][0] = 1
    with pytest.raises(ValueError, match="WITNESS_ARRAY_TYPE"):
        scoring.score_rank_witness(held, observation_cutoff_ns=cutoff_ns)
