import numpy as np

from gx1.audit import native_m5_price_fact_centered_up_level_rank_v1 as level


def test_train_level_ignores_zero_and_unknown_and_keeps_ties():
    net = np.tile(np.array([-2.0, 2.0, 0.0, np.nan])[:, None], (1, 5))
    known = np.isfinite(net)
    baseline = np.tile(np.array([-0.75, 0.75, -1.0, 1.0], dtype=np.float32)[:, None], (1, 5))
    changed = baseline.copy()
    changed[:2] += 0.25
    changed[2:] += 99.0
    offsets, counts = level.derive_offsets(changed, baseline, net, known)
    np.testing.assert_array_equal(offsets, np.full(5, 0.25))
    np.testing.assert_array_equal(counts, np.full(5, 2))
    issues = np.arange(len(net), dtype=np.int64)
    groups = np.zeros(len(net), dtype=np.int64)
    priors = np.full(5, 0.5)
    arms = level._arms({level.UP: changed}, {level.UP: baseline}, offsets, priors)
    report = level.evaluate(issues, net, known, arms, priors, groups)
    stats = report["pooled"]
    assert stats["support"] == {"DOWN": 5, "UP": 5, "EXACT_ZERO": 5, "UNKNOWN": 5, "comparable_pairs": 5}
    assert stats["arms"]["centered_at_sci005_level"] == stats["arms"]["sci005"]
    assert report["proper_score_deltas"]["pooled"]["NLL"]["remaining_after_TRAIN_level"] == 0


def test_rank_loss_survives_train_location_alignment_and_conditioning():
    values = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float32)
    baseline = np.tile(values[:, None], (1, 5))
    candidate = np.tile((0.25 - values)[:, None], (1, 5))
    truth = baseline.astype(np.float64)
    known = np.ones_like(truth, dtype=np.bool_)
    offset, _ = level.derive_offsets(candidate, baseline, truth, known)
    priors = np.full(5, 0.5)
    arms = level._arms({level.UP: candidate}, {level.UP: baseline}, offset, priors)
    issues = np.arange(len(truth), dtype=np.int64)
    groups = np.zeros(len(truth), dtype=np.int64)
    report = level.evaluate(issues, truth, known, arms, priors, groups)
    assert report["pooled"]["arms"]["sci005"]["AUC"] == 1.0
    assert report["pooled"]["arms"]["centered_up"]["AUC"] == 0.0
    assert report["pooled"]["arms"]["centered_at_sci005_level"]["AUC"] == 0.0
    matched = level._same_persistence_score(issues, truth, known, arms, np.zeros_like(candidate))
    assert matched["1440"] == {"comparable_pairs": 4, "persistence_score_strata": 1,
                               "arms": {"sci005": 1.0, "centered_up": 0.0}}
