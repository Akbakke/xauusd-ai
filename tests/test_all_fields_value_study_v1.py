"""The newest closed row is used, no outcome reaches the forecast year, and the comparison is on the same blocks."""

import copy

import numpy as np
import pytest

from gx1.audit import all_fields_value_study_v1 as study
from gx1.features import lean_direction_inputs_v1 as lean


def test_only_closed_rows_are_read(monkeypatch, tmp_path):
    names, _ = lean.stored_names()
    kept = lean.names("H1")
    column = next(k for k in kept if k not in lean.SLOTS and k != "geomchan_pos_0_1")
    rows = np.zeros((10, len(names)), np.float32)
    rows[:, names.index(column)] = np.arange(10)
    hour = 3600 * 10**9
    np.savez(tmp_path / "s.npz", tf_H1_ts_int64=np.arange(10) * hour, tf_H1_feats_np=rows)
    monkeypatch.setattr(study, "STORE", tmp_path / "s.npz")
    study._SHARED.update(now=np.array([hour, 2 * hour - 1, 2 * hour, 9 * hour]), keep=None)
    assert study.stored("H1")[:, kept.index(column)].tolist() == [0, 0, 1, 8]


@pytest.mark.parametrize("variant", list(study.VARIANTS))
def test_outcomes_stop_before_the_year_and_base_sees_only_its_columns(monkeypatch, variant):
    import sklearn.ensemble as ensemble

    seen = {}

    class Flat:
        def __init__(self, **k):
            seen["draw"] = k.get("max_features")

        def fit(self, x, y):
            seen.update(last=x[-1, 0], columns=x.shape[1])
            return self

        def predict(self, x):
            return np.zeros(len(x))

    monkeypatch.setattr(ensemble, "HistGradientBoostingRegressor", Flat)
    row = np.arange(0, 6000, 3)
    study._SHARED.update(x=np.c_[row, np.zeros((2000, 4))], value=[np.zeros(2000)] * 2, years=np.repeat([2016, 2017], 1000), row=row,
                         base=2, purge=288)
    study._forecast((variant, 1, 2017))
    assert seen["last"] == 3000 - 288 - 3 and seen["columns"] == (2 if variant == "BASE" else 5) and seen["draw"] == study.VARIANTS[variant]


def test_positions_follow_the_tape_and_not_the_thinned_rows(monkeypatch):
    monkeypatch.setattr(study, "YEARS", range(2017, 2019))
    years, row = np.repeat([2017, 2018], 10), np.arange(0, 60, 3)
    f = {2017: (np.zeros(10), np.linspace(0, 1, 10)), 2018: (np.zeros(10), np.full(10, 5.0))}
    got = study.pick(f, years, row, [np.zeros(20), np.ones(20)], [np.full(20, 7)] * 2, 0.9)
    assert np.diff(row[got[:, 0].astype(int)]).tolist() == [9, 9, 9]  # held seven bars, next decision after that


def test_a_method_compared_with_itself_has_no_difference():
    rng = np.random.default_rng(1)
    years, block = np.repeat(np.arange(2018, 2025), 300), np.arange(2100) // 30
    d = np.c_[np.arange(2100), rng.normal(0.1, 1, 2100), np.zeros(2100), np.ones(2100), np.ones(2100)]
    p = study.page(d, d, years, block)
    assert p["all"]["minus_base_95"] == [0.0, 0.0] and p["all"]["mean_r_975"][0] < p["all"]["mean_r"] < p["all"]["mean_r_975"][1]
    good = {k: dict(mean_r=0.1, long_mean_r=0.0, minus_base=0.05, mean_r_975=[0.01, 0.2]) for k in study.SPANS}
    assert study.verdict(good)["success"]
    for span, key, bad in (("all", "mean_r_975", [-0.01, 0.2]), ("2022-2024", "mean_r", -0.01), ("all", "minus_base", -0.01), ("all", "long_mean_r", 0.2)):
        case = copy.deepcopy(good)
        case[span][key] = bad
        assert not study.verdict(case)["success"]
