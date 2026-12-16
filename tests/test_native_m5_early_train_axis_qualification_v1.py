import hashlib
import io
import zipfile

import numpy as np
import pytest

from gx1.audit import native_m5_early_train_axis_qualification_v1 as work


def test_ready_axis_allows_real_clock_gaps_but_requires_complete_original_ordinals():
    tick = work.features.BAR_NS
    issue = np.array([tick, 2 * tick, 5 * tick], dtype=np.int64)
    source = np.arange(10, 13, dtype=np.int64)
    ready = np.ones(3, dtype=np.bool_)
    expected = {"rows": 3, "source_row_start": 10, "source_row_stop_exclusive": 13,
                "first_issue_ns": tick, "last_issue_ns": 5 * tick}

    work._validate_candidate_axis(issue, source, ready, expected)
    for clock, rows, mask in ((issue + 1, source, ready), (issue, source[[0, 2, 2]], ready),
                               (issue, source, np.array([True, False, True]))):
        with pytest.raises(ValueError, match="EXACT_READY_CANDIDATE_AXIS"):
            work._validate_candidate_axis(clock, rows, mask, expected)


def test_overlap_compares_only_shared_prefix_and_preserves_float_bits(monkeypatch):
    monkeypatch.setattr(work, "CHUNK_ROWS", 1)
    archive_value = np.array([[1, -0.0], [np.nan, 9], [99, 99]], dtype=np.float32)
    historical = np.array([[22, 22], [1, -0.0], [np.nan, 9]], dtype=np.float32)
    header = {"shape": [3, 2], "dtype": "<f4"}
    positions = np.array([1, 2])
    buffer = io.BytesIO()
    np.savez_compressed(buffer, signal=archive_value)
    expected_archive_sha = hashlib.sha256(buffer.getvalue()).hexdigest()
    with zipfile.ZipFile(buffer) as archive:
        assert work._archive_sha(buffer) == expected_archive_sha
        assert buffer.tell() == 0
        proof = work._compare_prefix(archive, header, "signal", 2, historical, positions)
        assert proof == {"rows": 2, "sha256": work.cache.digest(archive_value[:2])}
        with pytest.raises(ValueError, match="ACTIVE_MEMBER_HEADER"):
            work._compare_prefix(archive, {**header, "shape": [2, 2]}, "signal", 2, historical, positions)
        historical[1, 1] = 0.0
        with pytest.raises(ValueError, match="OVERLAP_BITS"):
            work._compare_prefix(archive, header, "signal", 2, historical, positions)
        assert work._archive_sha(buffer) == expected_archive_sha
        assert buffer.tell() == 0
