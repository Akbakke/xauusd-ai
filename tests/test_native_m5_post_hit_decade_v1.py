"""Synthetic coverage, chronology and bit parity. No market files."""

import io
import zipfile
from pathlib import Path
import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_decade_v1 as d


def test_scope():
    assert d.protocol()["years"] == list(range(2015, 2025))
    assert d.protocol()["schedule"] == [1, 3, 5, 10, 30]
    assert d.EARLY == 425103 and d.STOP - d.PRIOR == 283363 and d.ROWS == 708466
    assert d.DAY == 86400 * 10**9 and d.END == d.source.ns("2025-01-01T00:00:00+00:00")
    assert (
        set(d.features.TIMEFRAMES) == {"M5", "M15", "H1", "H4", "D1"}
        and d.features.WINDOWS["D1"] == 252
    )


@pytest.mark.parametrize(
    "bad", ["", "sealed", "year", "hash", "stat", "count", "future", "missing"]
)
def test_sources(monkeypatch, bad):
    monkeypatch.setattr(d.source, "stamp", lambda path: {"size": 12})
    spec = {"parts": [], "cutoff_ns": d.source.SEALED_TEST_START_NS, "manifest": {}}
    plan = {"source_spec": spec, "source_metadata": {}}
    manifest = dict(year_rows={}, year_time_bounds={}, year_sha256={})
    lengths = (
        [66000] * 5 + [70926] + [71000] * 5 + [70103] + [71000] * 2 + [70420, 71208]
    )
    for year, rows in enumerate(lengths, 2009):
        key = f"year={year}"
        path = str(Path("/synthetic") / key / "part.parquet")
        time = f"{year}-01-02T00:00:00+00:00"
        manifest["year_rows"][key] = rows
        manifest["year_time_bounds"][key] = dict(time_min_utc=time, time_max_utc=time)
        manifest["year_sha256"][key] = "a" * 64
        part = dict(path=path, sha256="a" * 64, row_groups=[0])
        spec["parts"].append(part)
        group = dict(
            index=0,
            rows=rows,
            first_bar_ns=d.source.ns(time),
            last_bar_ns=d.source.ns(time),
        )
        meta = dict(
            selected_groups=[group],
            total_rows=rows,
            total_row_groups=1,
            stat=dict(size=12),
        )
        plan["source_metadata"][path] = meta
    spec["parts"].append(dict(path="/synthetic/year=2025/future.parquet"))
    if bad == "sealed":
        spec["cutoff_ns"] += 1
    if bad == "year":
        part["path"] = spec["parts"][-1]["path"]
    if bad == "hash":
        part["sha256"] = "b" * 64
    if bad == "stat":
        meta["stat"]["size"] += 1
    if bad == "count":
        group["rows"] += 1
    if bad == "future":
        group["last_bar_ns"] = d.END
    if bad == "missing":
        part["row_groups"] = []
    if bad:
        with pytest.raises(ValueError, match="DECADE_SOURCE"):
            d.source_prefix(plan, manifest)
    else:
        prefix, groups, years = d.source_prefix(plan, manifest)
        assert (
            len(prefix["parts"]) == len(groups) == 16 and prefix["cutoff_ns"] == d.END
        )
        assert (
            years["2024"]["stop"] == 1109392
            and years["2024"]["stop"] - years["2024"]["first"] == 70943
        )
        assert set(groups) == set(plan["source_metadata"])


@pytest.mark.parametrize("bad", ["", "gap", "double", "maturity", "month", "type"])
def test_year(bad):
    rows = np.array([7, 8], dtype=np.int64)
    issues = np.array(
        [d.ISSUE_END - 2 * d.features.BAR_NS, d.ISSUE_END - d.features.BAR_NS],
        dtype=np.int64,
    )
    if bad == "gap":
        rows[-1] += 1
    if bad == "double":
        issues[0] = issues[1]
    if bad == "maturity":
        issues[1] = d.ISSUE_END
    if bad == "month":
        issues[0] = d.START
    if bad == "type":
        rows = rows.astype(np.float64)
    if bad:
        with pytest.raises(ValueError, match="DECADE_YEAR"):
            d.year_axis("2024", rows, issues)
    else:
        axis = d.year_axis("2024", rows, issues)
        assert axis["last_target_maturity_ns"] == d.END - d.features.BAR_NS
        assert axis["rows"] == 2 and axis["issue_ns_sha256"] == d.digest(issues)


def test_only_shared_prefix_is_compared():
    stream = io.BytesIO()
    x = np.arange(12, dtype="<i8").reshape(6, 2)
    np.savez_compressed(stream, key=x)
    y = x.copy()
    y[4:] = 100
    meta = dict(shape=[6, 2], dtype="<i8")
    with zipfile.ZipFile(stream) as archive:
        result = d.parity._compare_prefix(archive, meta, "key", 4, y)
        assert result == dict(rows=4, sha256=d.digest(x[:4]))
        y[3, 1] += 1
        with pytest.raises((ValueError, RuntimeError), match="OVERLAP_BITS"):
            d.parity._compare_prefix(archive, meta, "key", 4, y)


def test_deny_other_artifacts():
    with pytest.raises(ValueError, match="DECADE_OUTPUT"):
        d.publish("weights.pt", b"")
