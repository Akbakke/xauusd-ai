import copy

import numpy as np
import pytest

from gx1.audit import native_m5_m15_quiet_full_lead_run_v1 as incumbent
from gx1.audit import native_m5_m15_quiet_native_lead_score_v1 as split
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as original
from tests.test_native_m5_turn_quiet_readout_score_v1 import _case


def _archived_case(*, missing_native=False):
    labels, reference, eta = _case()
    tf, native = split.quiet.TF_INDEX, split.quiet.NATIVE
    if missing_native:
        labels["state_activity_known"][:, :, native] = False
        labels["state_activity"][:, :, native] = False
        labels["endpoint_source_rows"][:, native] = -1
    levels = reference["quiet"]["by_state"]["logit"][tf]
    for i, level in enumerate(levels):
        levels[i] = (np.linspace(-0.8, -0.1, len(level)) + 0.1 * i).tolist()
    anchor = eta["quiet"][:, tf]
    all_288 = np.linspace(-0.5, 0.5, len(anchor))
    short = np.where(labels["state_activity"][:, tf, native], -4.0, 4.0)
    archived_anchor = original.score_targets(labels, reference, eta)["timeframes"]["M15"]["QUIET"]
    archived = incumbent.compare(labels, reference, anchor, all_288, archived_anchor)
    return labels, reference, anchor, all_288, short, archived


def test_splice_replaces_only_native_lead_and_scores_both_classes_by_start():
    labels, reference, anchor, full, short, archived = _archived_case()
    result = split.compare(labels, reference, anchor, full, short, archived)
    tf, native = split.quiet.TF_INDEX, split.quiet.NATIVE
    quiet = ~labels["state_activity"][:, tf]
    known = labels["state_activity_known"][:, tf]
    state = original.prior.own_state(labels, tf)
    own = np.asarray(reference["quiet"]["by_state"]["logit"])[tf, state]
    logits = own + full[:, None]
    logits[:, native] = own[:, native] + short
    z, y = logits[known], quiet[known]
    direct_nll = np.logaddexp(0.0, np.where(y, -z, z)).sum()
    direct_probability = np.exp(-np.logaddexp(0.0, -z))
    direct_brier = np.square(direct_probability - y).sum()

    pool = result["scores"]["pooled"]
    assert pool["support"] == archived["scores"]["pooled"]["support"]
    assert pool["full_lead"]["NLL_sum"] == pytest.approx(direct_nll)
    assert pool["full_lead"]["Brier_sum"] == pytest.approx(direct_brier)
    assert pool["full_lead"]["probability_sum"] == pytest.approx(direct_probability.sum())
    assert pool["references"]["all_288"] == archived["scores"]["pooled"]["full_lead"]
    assert result["frozen_287"]["support"]["known_count"] == int(known.sum() - known[:, native].sum())
    assert result["frozen_287"]["split_minus_all_288"] == {field: 0.0 for field in split.SUMS}
    other_z = np.delete(logits, native, axis=1)[np.delete(known, native, axis=1)]
    other_y = np.delete(quiet, native, axis=1)[np.delete(known, native, axis=1)]
    assert result["frozen_287"]["all_288"]["NLL_sum"] == pytest.approx(
        np.logaddexp(0.0, np.where(other_y, -other_z, other_z)).sum()
    )
    assert result["archive_checks"] > 1000
    scores = result["scores"]
    for side in ("native_UP", "native_DOWN"):
        assert scores[side]["full_lead"]["AUC"] == 1.0
        assert scores[side]["full_lead"]["positive_AP"] == 1.0
        assert scores[side]["full_lead"]["negative_AP"] == 1.0
    assert scores["native_UNKNOWN"]["support"]["known_count"] == 1
    assert scores["native_UNKNOWN"]["full_lead"]["negative_AP"] is None


def test_rejects_altered_archived_native_rank_and_other_lead_proper_sum():
    labels, reference, anchor, full, short, archived = _archived_case()
    wrong_rank = copy.deepcopy(archived)
    wrong_rank["scores"]["native_DOWN"]["references"]["own_state"]["negative_AP"] = 0.99
    with pytest.raises(ValueError, match="ARCHIVED_NATIVE_ARM:native_DOWN:own_state"):
        split.compare(labels, reference, anchor, full, short, wrong_rank)

    wrong_sum = copy.deepcopy(archived)
    item = wrong_sum["full_lead_by_lead_minutes"]["1440"]
    item["full_lead"]["NLL_sum"] += 1.0
    item["full_lead"]["NLL"] = item["full_lead"]["NLL_sum"] / item["support"]["known_count"]
    with pytest.raises(ValueError, match="ARCHIVED_POOLED_ARM"):
        split.compare(labels, reference, anchor, full, short, wrong_sum)

    labels["endpoint_source_rows"][0, split.quiet.NATIVE] = labels["source_rows"][0]
    with pytest.raises(ValueError, match="EXACT_QUIET_ACTIVITY_SUPPORT"):
        split.compare(labels, reference, anchor, full, short, archived)


def test_unsupported_native_lead_leaves_all_other_published_scores_intact():
    labels, reference, anchor, full, short, archived = _archived_case(missing_native=True)
    result = split.compare(labels, reference, anchor, full, short, archived)
    assert result["scores"]["native_query"]["support"]["known_count"] == 0
    assert result["scores"]["native_query"]["full_lead"]["NLL_sum"] is None
    pool = result["scores"]["pooled"]
    assert pool["full_lead"] == pytest.approx(pool["references"]["all_288"])
