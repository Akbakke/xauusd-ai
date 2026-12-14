from copy import deepcopy

import numpy as np
import pytest

from gx1.audit import native_m5_frozen_sequence_readout_v1 as readout


def _geometry(labels):
    digest = readout.paired.links.data._digest
    return {key + "_sha256": digest(array) for key, array in labels.items()}


def _cache(labels, rows):
    axes = {key: array[rows] for key, array in labels.items()}
    x = np.broadcast_to(np.arange(len(rows), dtype=np.float32)[:, None, None],
                        (len(rows), 5, 128)).copy()
    return axes, {"ordered": x, "anchored_reversed": x + np.float32(10)}


def _fit_witness():
    return {"optimizer_success": True, "optimizer_status": 0, "certificate_status": "COMPLETE",
            "heads": {tf: {"gradient_certificate_passed": True, "converged": True}
                      for tf in readout.model.TIMEFRAMES}}


def _scope(skill):
    metrics = {metric: 0.5 + direction * skill
               for metric, direction in readout.model.SIDE_METRICS.items()}
    baseline = {metric: 0.5 for metric in metrics}
    references = {key: {"activity": 0.3, "side": baseline, "joint": None}
                  for key in readout.review.REFERENCES}
    return {"support": {"known": 1, "QUIET": 1, "UNKNOWN": 1},
            "arms": {**references, "candidate": {"activity": 0.3, "side": metrics, "joint": None}}}


@pytest.fixture
def history(monkeypatch):
    labels = {"issue_ns": np.arange(10, 90, 10, dtype=np.int64),
              "source_rows": np.arange(101, 109, dtype=np.int64)}
    geometry = _geometry(labels)
    rows = np.arange(1, 8, dtype=np.int64)
    axes, cubes = _cache(labels, rows)
    warm_matrix = np.zeros((len(labels["issue_ns"]), 2947), dtype=np.float32)
    archived = {"frozen_feature_fit": {"fit_fold": "2025"}}
    docs = {"bindings": {"test": "synthetic"}, "archived": archived, "starts": {}}
    replay = {"test": "warm history score"}
    docs["warm"] = {"geometry": geometry, "scores": {
        "folds": {year: {"scores": replay} for year in readout.paired.YEARS}}}
    folds, bound_folds = {}, {}
    for index, year in enumerate(readout.paired.YEARS):
        start = 30 + 20 * index
        fit_rows = np.flatnonzero(labels["issue_ns"] < start)
        scores = np.flatnonzero((labels["issue_ns"] >= start) & (labels["issue_ns"] < start + 20))
        folds[year] = {"fit_end_exclusive_ns": start, "score_start_ns": start,
                       "score_end_exclusive_ns": start + 20, "fit_rows": len(fit_rows), "score_rows": len(scores)}
        rows_by_head = np.broadcast_to(fit_rows[:, None], (len(fit_rows), 5))
        bound_folds[year] = {"fit": fit_rows, "score": scores, "fit_offset": rows_by_head.astype(np.float64),
                             "fit_y": rows_by_head % 2 == 0, "fit_known": rows_by_head != 2,
                             "fit_end_exclusive_ns": start}
    docs["state"] = {"scores": {"folds": folds}}
    monkeypatch.setattr(readout.axes.donor, "ORIGINAL_CUTOFF", 20)
    monkeypatch.setattr(readout.axes, "COHORT_ROWS", {"HISTORY": 7, "LATER": 2})
    monkeypatch.setattr(readout.review, "bound_fold", lambda arrays, state, year: bound_folds[year])
    monkeypatch.setattr(readout.review, "_require_converged_warm_fold", lambda fold, bound: None)
    monkeypatch.setattr(readout.review, "_score_feature_bound", lambda arrays, fold, year, residual: replay)
    monkeypatch.setattr(readout.feature, "frozen_fold_feature_residual",
                        lambda X, rows, warm, starts, year: np.full((len(rows), 5), 0.25))
    seen = []

    def fit_stub(x, rows, offsets, up, known):
        assert x.dtype == np.float32 and x.flags.c_contiguous and x.shape == (7, 640)
        absolute = rows + 1
        np.testing.assert_array_equal(offsets[:, 0], absolute + 0.25)
        np.testing.assert_array_equal(up[:, 0], absolute % 2 == 0)
        np.testing.assert_array_equal(known[:, 0], absolute != 2)
        seen.append((rows.tolist(), x[0, 0]))
        return {"fit": _fit_witness(), "prefix": {"rows": len(rows)}}

    def correction_stub(x, rows, _):
        return np.broadcast_to(x[rows][:, :1], (len(rows), 5)).astype(np.float64)

    def year_stub(arrays, fold, warm, corrections, fits, year):
        assert len(corrections["ordered"]) == len(fold["score"])
        assert set(fits) == set(readout.paired.ARMS) and warm["scores"] == replay
        return {"targets": {
            tf: {**readout.paired._compare(_scope(0.01), _scope(0.03), _scope(0.02)),
                 "converged_by_arm": dict.fromkeys(readout.paired.ARMS, True)}
            for tf in readout.model.TIMEFRAMES}}

    monkeypatch.setattr(readout.paired, "_fit", fit_stub)
    monkeypatch.setattr(readout.paired, "_correction", correction_stub)
    monkeypatch.setattr(readout.paired, "_year_comparison", year_stub)
    cache_ref = {"sealed": {"HISTORY": {"sha256": "history"}, "LATER": {"sha256": "later"}}}
    fitted = readout.fit_history(docs, labels, warm_matrix, geometry, axes, cubes, cache_ref)
    return docs, cache_ref, fitted, seen, labels, axes, cubes


def test_history_uses_same_post_donor_rows_and_freezes_all_arms(history):
    docs, cache_ref, fitted, seen, *_ = history
    assert seen == [(list(range(count)), bias) for count in (1, 3, 5) for bias in (0, 10)]
    assert fitted["fit_calls"] == 6
    assert [part["readout_fit_rows"] for part in fitted["historical"].values()] == [1, 3, 5]
    assert set(fitted["fits"]["2025"]) == set(readout.ARMS)
    assert readout.validate_frozen(docs, fitted, cache_ref) == fitted["sha256"]

    with pytest.raises(ValueError, match="FROZEN_FITS_BEFORE_LATER_PAYLOAD"):
        readout.validate_frozen(docs, fitted, {"sealed": {"LATER": {"sha256": "changed"}}})

    failed = deepcopy(fitted)
    failed["fits"]["2025"]["ordered"]["fit"]["heads"]["D1"]["converged"] = False
    with pytest.raises(ValueError, match="FROZEN_FITS_BEFORE_LATER_PAYLOAD"):
        readout.validate_frozen(docs, failed, cache_ref)
    failed["sha256"] = readout.paired._digest({k: v for k, v in failed.items() if k != "sha256"})
    with pytest.raises(ValueError, match="ALL_PREFIX_READOUTS_CONVERGED"):
        readout.validate_frozen(docs, failed, cache_ref)


def test_cache_requires_exact_axis_shape_and_finite_bytes(history):
    *_, labels, axes, cubes = history
    rows = np.arange(1, 8, dtype=np.int64)
    with pytest.raises(ValueError, match="EXACT_CACHE_AXIS_AND_LABEL_ROWS"):
        readout._matched_arrays({**axes, "source_rows": axes["source_rows"][::-1]}, cubes, labels, rows)
    with pytest.raises(ValueError, match="EXACT_C_F32_CUBE"):
        readout._matched_arrays(axes, {**cubes, "ordered": cubes["ordered"].astype(np.float64)}, labels, rows)
    cubes["ordered"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="FINITE_LATENTS"):
        readout._matched_arrays(axes, cubes, labels, rows)


def test_later_scores_fixed_roster_without_fit_and_keeps_maturity_mask(history, monkeypatch):
    docs, cache_ref, fitted, seen, *_ = history
    late_axis = {"issue_ns": np.asarray([100, 110, 120]),
                 "source_rows": np.asarray([301, 302, 303])}
    arrays = {**late_axis, "score_mature": np.asarray([True, False, True])}
    geometry = _geometry(late_axis)
    axes, cubes = _cache(late_axis, [0, 2])
    warm_matrix = np.zeros((3, 2947), dtype=np.float32)
    coverage = {"test": "later coverage"}
    docs["later_state"] = {"scores": {}}
    docs["archived"].update(feature_geometry=geometry, data_coverage=coverage)

    def score_stub(arrays, state, old, residual):
        assert np.all(residual[1] == 0)
        skill = 0.01 if not residual.any() else (0.03 if residual[0, 0] == 0 else 0.02)
        return {"targets": {tf: {"pooled": _scope(skill),
                                 "monthly": dict.fromkeys(readout.model.LATER_MONTHS, _scope(skill))}
                            for tf in readout.model.TIMEFRAMES}}

    base = np.zeros((3, 5))
    monkeypatch.setattr(readout.feature, "frozen_later_residual",
                        lambda _matrix, _geometry, _warm: (base, docs["archived"]["frozen_feature_fit"]))
    monkeypatch.setattr(readout.review, "score_frozen_feature_later", score_stub)
    monkeypatch.setattr(readout.paired, "_later_h4_sensitivity", lambda *args: {})

    docs["archived"]["scores"] = score_stub(arrays, None, None, base)
    frozen = deepcopy(fitted)
    result = readout.score_later(docs, arrays, coverage, warm_matrix, geometry, axes, cubes, cache_ref, fitted)
    assert len(seen) == 6 and fitted == frozen and result["later_fit_calls"] == 0
    assert result["exact_archived_warm_and_reference_scores_replayed"] is True
    assert set(result["decision"]["by_timeframe"]) == set(readout.model.TIMEFRAMES)
    assert result["decision"]["all_five_timeframes_qualified"] is True
    for target in result["targets"].values():
        gains = target["pooled"]["gains"]["ordered"]["anchored_reversed"]["side"]
        assert set(gains) == set(readout.model.SIDE_METRICS)
        assert all(value > 0 for value in gains.values())
