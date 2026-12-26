"""The report averages both seeds, refuses gaps and mixed versions, and only calls the fixed rule a success."""

import copy
import json

import numpy as np
import pytest
import torch

from gx1.audit import shared_direction_report_v1 as report
from gx1.scripts import run_selective_direction_v1 as run


@pytest.fixture(autouse=True)
def two_years(monkeypatch):
    monkeypatch.setattr(run, "YEARS", range(2015, 2017))


def write(folder, seed, year, p, source="a"):
    folder.mkdir(exist_ok=True)
    torch.save(dict(bind=dict(source=source, passes=6, first=2015), rows=torch.arange(3), p=torch.full((3,), p).double()),
               folder / f"SHARED_{seed}_{year}.pt")


def test_seeds_are_averaged_and_restarts_must_agree(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for y in run.YEARS:
        write(a, 1, y, 0.4), write(b, 2, y, 0.6)
    np.testing.assert_allclose(report.load([a, b], "SHARED")[2016][1], 0.5)
    write(b, 1, 2016, 0.4)
    report.load([a, b], "SHARED")
    write(b, 1, 2016, 0.7)
    with pytest.raises(ValueError, match="TWO_VERSIONS"):
        report.load([a, b], "SHARED")


def test_missing_year_or_mixed_source_is_refused(tmp_path):
    for y in run.YEARS:
        write(tmp_path / "a", 1, y, 0.4)
    write(tmp_path / "a", 2, 2015, 0.4)
    with pytest.raises(ValueError, match="INCOMPLETE"):
        report.load([tmp_path / "a"], "SHARED")
    write(tmp_path / "a", 2, 2016, 0.4, source="b")
    with pytest.raises(ValueError, match="INCOMPLETE"):
        report.load([tmp_path / "a"], "SHARED")


def test_success_needs_every_part_of_the_rule():
    def gap(d, low):
        return dict(difference=np.float64(d), week_block_95=[low, 5.0])

    good = {"SHARED": dict(minus_TREES={"surest_10_percent": {k: gap(1.0, 0.2) for k in ("all", *run.PERIODS)}},
                           minus_TRANSFORMER={"surest_10_percent": {"all": gap(0.5, -1.0)}})}
    assert report.verdict(good)["success"] and json.dumps(report.verdict(good))
    for owner, period, bad in (("TREES", "all", gap(1.0, -0.1)), ("TREES", "2022-2024", gap(-0.1, -1.0)),
                               ("TRANSFORMER", "all", gap(-0.1, -1.0))):
        case = copy.deepcopy(good)
        case["SHARED"]["minus_" + owner]["surest_10_percent"][period] = bad
        assert not report.verdict(case)["success"]
