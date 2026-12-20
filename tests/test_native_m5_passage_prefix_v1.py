"""Causal TRAIN prefix tests. No external data, weights or optimizer."""

import copy

import numpy as np
import pytest

from gx1.audit import native_m5_passage_prefix_v1 as c


def parts():
    return (
        dict(years={}),
        dict(train={}, outputs={}, initial=dict(years={})),
        dict(years={}),
    )


def example():
    data, original, control = parts()
    for i, y in enumerate(c.YEARS):
        k = str(y)
        ids = np.arange(i * 8, (i + 1) * 8, dtype=np.int64)
        times = c.base.year_bounds(y)[0] + np.arange(8) * c.base.BAR
        axis = c.base.previous.model._axis_report(times, ids)
        headers = {
            name: dict(shape=[8], dtype="<i8", sha256=c.digest(x))
            for name, x in (("issue_ns", times), ("source_rows", ids))
        }
        original["train"][k] = dict(
            source=dict(compact_bit_exact=True, shared_axis=axis)
        )
        data["years"][k] = dict(
            axis=axis,
            bounds=list(c.base.year_bounds(y)),
            archive=dict(array_headers=headers),
        )
        original["outputs"][f"PASSAGE_{k}.npz"] = dict(
            array_headers=copy.deepcopy(headers)
        )
        leads = [[1] * 4, [1] * 4] + [[0] * 4 for _ in range(c.base.H - 3)]
        original["initial"]["years"][k] = dict(rows=8, by_lead=leads, counts=[2] * 4)
        control["years"][k] = dict(
            rows=8,
            control=dict(
                rows=8, by_lead=copy.deepcopy(leads), up=2, down=2, same_bar=2
            ),
        )
    return data, original, control


def test_prefix_excludes_later_counts_inputs_and_metadata():
    data, original, control = example()
    expected = c.population(data, original, control)
    assert expected["rows"] == 24 and expected["counts"] == [6] * 4
    for item in (data, original["initial"], control):
        item["years"]["2024"] = None
    assert c.population(data, original, control) == expected


def test_target_at_cutoff_is_already_too_late():
    data, _, _ = example()
    axis = data["years"]["2023"]["axis"]
    axis["last_target_maturity_ns"] = c.CUTOFF
    axis["last_issue_ns"] = c.CUTOFF - c.base.H * c.base.BAR
    with pytest.raises(ValueError, match="MATURE_PREFIX"):
        c.axis_rows(axis, 2023)
    axis["last_target_maturity_ns"] -= c.base.BAR
    axis["last_issue_ns"] -= c.base.BAR
    assert len(c.axis_rows(axis, 2023)) == 8


def test_same_size_wrong_source_labels_or_counts_fail():
    data, original, control = example()
    axis = data["years"]["2021"]["axis"]
    with pytest.raises(ValueError, match="PREFIX_SOURCE_ROWS"):
        c.axis_rows(dict(axis, first_source_row=1, last_source_row=8), 2021)
    original["outputs"]["PASSAGE_2021.npz"]["array_headers"]["issue_ns"]["sha256"] = (
        "0" * 64
    )
    with pytest.raises(ValueError, match="PREFIX_EVIDENCE"):
        c.population(data, original, control)
    data, original, control = example()
    control["years"]["2022"]["control"]["by_lead"][0][2] += 1
    with pytest.raises(ValueError, match="PREFIX_EVIDENCE"):
        c.population(data, original, control)
    data, original, control = example()
    original["initial"]["years"]["2023"]["counts"][0] += 1
    with pytest.raises(ValueError, match="PREFIX_RISK"):
        c.population(data, original, control)


def test_sequence_refuses_full_train_normalization_or_different_rows():
    rows = np.arange(12)
    issue = c.CUTOFF - 2 * 86400 * 10**9 + rows * c.base.BAR
    pop = dict(
        cutoff_ns=c.CUTOFF,
        issue_rows=len(rows),
        context_rows=len(rows),
        first_issue_ns=int(issue[0]),
        last_issue_ns=int(issue[-1]),
        selected_issue_ns_sha256=c.digest(issue),
        selected_source_rows_sha256=c.digest(rows),
        per_tf=dict.fromkeys(c.base.TIMEFRAMES),
    )
    c.verify_population(pop, rows, issue)
    for change in (
        dict(cutoff_ns=c.base.FIT_END),
        dict(per_tf={"M5": {}}),
        dict(selected_source_rows_sha256=c.digest(rows + 1)),
        dict(selected_issue_ns_sha256=c.digest(issue + 1)),
    ):
        with pytest.raises(ValueError, match="PREFIX_NORMALIZATION"):
            c.verify_population(dict(pop, **change), rows, issue)


def test_exact_old_compact_path_and_earlier_range_support(monkeypatch):
    x = np.zeros((4, c.base.WIDTH), np.float32)
    x[:, :11] = np.array([0, 0.25, 0.5, 0])[:, None]
    x[:, 11:22] = np.array([1, 0.5, 0.5, 0])[:, None]
    names = [f"col{i}" for i in range(c.base.WIDTH)]
    for i in range(11):
        label = ("snapshot" if i < 5 else "history") + f":lane{i}:"
        names[i] = label + "close_distance_below_high_range_fraction"
        names[i + 11] = label + "close_range_observed"
    stats = dict(
        input_mean=np.full(c.base.WIDTH, 2.0),
        input_scale=np.full(c.base.WIDTH, 3.0),
        fit_rows=len(x),
    )
    old = dict(statistics=stats, data_result=dict(columns=names))
    monkeypatch.setattr(c.a, "read", lambda d: d)
    packs = {y: dict(values=x[i : i + 1]) for i, y in enumerate(c.a.TRAIN)}
    norm, support = c.a.norm_inputs(old, packs)
    assert support == [3] * 11
    assert np.allclose(norm["input_mean"][:11], 0.5)
    assert np.allclose(norm["input_scale"][:11], np.std([0.0, 0.5, 1.0]))
    assert np.all(norm["input_mean"][11:] == 2.0) and np.all(
        norm["input_scale"][11:] == 3.0
    )
    del packs[2024]
    with pytest.raises(ValueError, match="FULL_TRAIN_PACKS"):
        c.a.norm_inputs(old, packs)
    with pytest.raises(ValueError, match="FIT_AXES"):
        c.a.compact_moments(stats, names, [x[:3]])
    first, counts = c.a.compact_moments(dict(stats, fit_rows=3), names, [x[:3]])
    assert counts == support
    for k in norm:
        np.testing.assert_array_equal(norm[k], first[k])
