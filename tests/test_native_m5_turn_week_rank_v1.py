import json

import numpy as np
import pytest

from gx1.audit import native_m5_turn_quiet_score_v1 as turn_score
from gx1.audit import native_m5_turn_week_rank_v1 as rank


def _case():
    issue = np.array(["2026-01-04T23:40", "2026-01-04T23:45", "2026-01-04T23:50", "2026-01-04T23:55",
                      "2026-01-05T00:00", "2026-01-05T00:05", "2026-01-05T00:10", "2026-01-05T00:15",
                      "2026-01-12T00:00", "2026-01-12T00:05", "2026-01-12T00:10"],
                     dtype="datetime64[ns]").astype(np.int64)
    mode = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, -1], dtype=np.int8)
    known = np.array([True] * 9 + [False, False])
    hit = np.array([True, True, True, False, True, False, True, False, True, False, False])
    ids = np.array([b"a", b"a", b"b", b"", b"b", b"", b"c", b"", b"d", b"", b""], dtype="S64")
    candidate = np.array([3., 2., -1., 1., -2., 0., 5., 5., -100., 1., np.nan])
    prior = np.array([0.] * 10 + [np.nan])
    own = np.where(mode == 1, 2., prior)
    return issue, known, hit, ids, mode, {"prefix_prior": prior, "own_state": own, "candidate": candidate}


def _weighted_ranks(z, y, w):
    """Independent pair and threshold definitions for small test cells."""
    positive, negative = y, ~y
    delta = z[positive, None] - z[None, negative]
    pairs = w[positive, None] * w[None, negative]
    auc = (pairs * ((delta > 0) + 0.5 * (delta == 0))).sum() / pairs.sum()

    def ap(scores, labels):
        precision = {q: w[labels & (scores >= q)].sum() / w[scores >= q].sum()
                     for q in scores[labels]}
        return np.average([precision[q] for q in scores[labels]], weights=w[labels])

    return [auc, ap(z, y), ap(-z, ~y)]


def test_issue_ranks_reuse_scores_within_exact_week_start_cells():
    issue, known, hit, ids, mode, logits = _case()
    out = rank.analyze(issue, known, hit, ids, mode, logits)
    row = out["reports"]["issue"]
    assert out["unknown_start_issues"] == 1
    assert out["unique_positive_events"] == 4
    assert row["by_start"]["DOWN"]["active_ISO_weeks"] == ["2026-W01", "2026-W02"]
    assert row["by_start"]["UP"]["active_ISO_weeks"] == ["2026-W02", "2026-W03"]
    assert row["by_start"]["UP"]["comparable_ISO_weeks"] == ["2026-W02"]
    assert row["by_start"]["UP"]["right_censored"] == 1
    assert row["pooled"]["metric_mass"] == {"AUC": 5., "positive_AP": 5., "negative_AP": 3.}
    assert row["pooled"]["known"] == 9
    assert row["cells"][-1]["arms"]["candidate"] == dict.fromkeys(rank.METRIC_WEIGHTS)
    expected_groups = ([0, 1, 2, 3], [4, 5], [6, 7])
    for group, cell in zip(expected_groups, row["cells"]):
        for arm in rank.ARMS:
            assert list(cell["arms"][arm].values()) == pytest.approx(
                turn_score._rank(logits[arm][group], hit[group])
            )
    assert row["pooled"]["arms"]["candidate"]["AUC"] == pytest.approx(0.5)
    assert row["pooled"]["arms"]["prefix_prior"]["AUC"] == 0.5
    json.dumps(out, allow_nan=False)


def test_event_weights_cross_weeks_and_combine_only_comparable_cells():
    issue, known, hit, ids, mode, logits = _case()
    report = rank.analyze(issue, known, hit, ids, mode, logits)["reports"]["equal_positive_event"]
    w = np.array([0.5, 0.5, 0.5, 1., 0.5, 1., 1., 1., 1., 1., 1.])
    expected_groups = ([0, 1, 2, 3], [4, 5], [6, 7])
    assert report["by_start"]["DOWN"]["unique_positive_events"] == 2
    assert report["by_start"]["DOWN"]["positive_mass"] == 2.
    assert report["by_start"]["UP"]["unique_positive_events"] == 2
    assert report["pooled"]["positive_mass"] == 4.
    assert report["pooled"]["negative_mass"] == 3.
    assert report["pooled"]["metric_mass"] == {"AUC": 3., "positive_AP": 3., "negative_AP": 3.}
    for group, cell in zip(expected_groups, report["cells"]):
        for arm in rank.ARMS:
            expected = _weighted_ranks(logits[arm][group], hit[group], w[group])
            assert list(cell["arms"][arm].values()) == pytest.approx(expected)
    assert report["pooled"]["arms"]["candidate"]["AUC"] == pytest.approx(0.5)


def test_no_cross_week_pair_even_when_both_classes_exist_in_whole_sample():
    issue, known, hit, ids, mode, logits = _case()
    indices = [1, 5, 10]
    report = rank.analyze(issue[indices], known[indices], hit[indices], ids[indices], mode[indices],
                          {arm: z[indices] for arm, z in logits.items()})
    for scheme in report["reports"].values():
        assert scheme["pooled"]["known"] == 2
        assert scheme["pooled"]["comparable_cells"] == 0
        assert scheme["pooled"]["arms"]["candidate"] == dict.fromkeys(rank.METRIC_WEIGHTS)


@pytest.mark.parametrize(("field", "modify", "error"), [
    (0, lambda x: x[::-1], "EXACT_ISSUE_AXIS"),
    (1, lambda x: np.zeros_like(x), "EXACT_KNOWN_HIT_MASKS"),
    (3, lambda x: x.astype("S5"), "EXACT_POSITIVE_EVENT_IDS"),
    (3, lambda x: np.roll(x, 1), "EXACT_POSITIVE_EVENT_IDS"),
    (4, lambda x: np.full_like(x, -1), "EXACT_START_MODES"),
    (5, lambda x: {"candidate": x["candidate"]}, "EXACT_FROZEN_ARMS"),
    (5, lambda x: {**x, "candidate": np.nan_to_num(x["candidate"])}, "EXACT_FROZEN_LOGITS"),
])
def test_rejects_inconsistent_inputs(field, modify, error):
    inputs = list(_case())
    inputs[field] = modify(inputs[field])
    with pytest.raises(ValueError, match=error):
        rank.analyze(*inputs)
