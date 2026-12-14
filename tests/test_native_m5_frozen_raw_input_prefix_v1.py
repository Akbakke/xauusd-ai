import pytest

from gx1.audit import native_m5_frozen_raw_input_prefix_v1 as prefix


@pytest.mark.parametrize("changed_footer", [False, True])
def test_only_pretest_prefix_row_groups_through_the_strict_issue_cutoff(monkeypatch, changed_footer):
    cutoff = prefix.CUTOFF_NS
    m5 = prefix.features.BAR_NS
    older, newer = (f"/archive/year={year}/part-000.parquet" for year in (2025, 2026))
    original = {
        "manifest": {"path": "/archive/MANIFEST.json", "sha256": "0" * 64},
        "parts": [
            {"path": older, "sha256": "1" * 64, "row_groups": [0]},
            {"path": newer, "sha256": "2" * 64, "row_groups": [0, 1]},
        ],
    }
    metadata = {
        older: {
            "stat": {"inode": 10}, "total_rows": 2, "total_row_groups": 1,
            "selected_groups": [{"index": 0, "first_bar_ns": cutoff - 100 * m5,
                                 "last_bar_ns": cutoff - 99 * m5, "rows": 2}],
        },
        newer: {
            "stat": {"inode": 11}, "total_rows": 4, "total_row_groups": 2,
            "selected_groups": [
                {"index": 0, "first_bar_ns": cutoff - 3 * m5, "last_bar_ns": cutoff - m5, "rows": 3},
                {"index": 1, "first_bar_ns": cutoff, "last_bar_ns": cutoff, "rows": 1},
            ],
        },
    }
    overlay = {path: {"stat": value["stat"]} for path, value in metadata.items()}
    visited = []

    def inspect_footer(part):
        path = part["path"]
        visited.append((path, part["row_groups"]))
        result = {**metadata[path], "selected_groups": [metadata[path]["selected_groups"][0]]}
        if path == newer and changed_footer:
            result["total_rows"] += 1
        return result

    monkeypatch.setattr(prefix, "PART_COUNT", 2)
    monkeypatch.setattr(prefix, "ROW_GROUP_COUNT", 2)
    monkeypatch.setattr(prefix, "STORED_ROWS", 5)
    monkeypatch.setattr(prefix.raw_owner, "stamp", lambda path: metadata[path]["stat"])
    monkeypatch.setattr(prefix.raw_owner, "part_metadata", inspect_footer)

    if changed_footer:
        with pytest.raises(ValueError, match="EXACT_ROW_GROUP_FOOTER"):
            prefix._prefix_source(original, metadata, overlay)
    else:
        spec, observed = prefix._prefix_source(original, metadata, overlay)
        assert spec == {"manifest": original["manifest"], "parts": [
            original["parts"][0], {**original["parts"][1], "row_groups": [0]},
        ], "cutoff_ns": cutoff}
        assert observed[newer]["selected_groups"] == metadata[newer]["selected_groups"][:1]
    assert visited == [(older, [0]), (newer, [0])]



def test_stable_boot_proofs_across_windows_clock_adjustment(monkeypatch):
    from gx1.audit import native_m5_frozen_raw_input_prefix_run_v1 as runner

    verified = {
        "physical_windows_boot_id": 61, "event_record_id": 13822,
        "event_utc": "2026-12-14T15:06:46.079628+00:00", "wsl_boot_id": "same-instance",
        "windows_boot_utc": "2026-12-14T15:06:45.500000+00:00",
    }
    observed = {**verified, "windows_boot_utc": "2026-12-14T15:06:44.367130+00:00"}
    assert runner.same_boot_event(verified, observed)
    for field, changed in (("physical_windows_boot_id", 62), ("event_record_id", 13823),
                           ("event_utc", "2026-12-14T15:07:00+00:00"), ("wsl_boot_id", "another-instance")):
        assert not runner.same_boot_event(verified, {**observed, field: changed})


    idle = runner.readout.late_targets
    monkeypatch.setattr(idle.host, "clear_inventory", lambda *_: (verified, []))
    monkeypatch.setattr(idle.host, "current_live_boot", lambda: observed)
    freshness = []
    monkeypatch.setattr(idle.host, "fresh", freshness.append)
    binding = {"plan": "synthetic"}
    plan = {"collector": "synthetic"}
    proof = {"status": idle.PASS, "plan": binding, "payload_opens": 0, "boot": verified,
             "observation": {"completed_utc": "synthetic UTC"}, "nonexecuting_maintenance": None}
    with pytest.raises(ValueError, match="EXACT_BOOT_PREFLIGHT"):
        idle.verify_idle(plan, binding, proof)
    assert idle.verify_idle(plan, binding, proof, match_boot_event=True) == (verified, None)
    assert freshness == ["synthetic UTC"]
