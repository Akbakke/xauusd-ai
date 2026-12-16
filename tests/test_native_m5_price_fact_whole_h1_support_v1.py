import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_whole_h1_support_v1 as work


@pytest.fixture
def train_case(monkeypatch):
    rows = 4 * 96 + 22
    monkeypatch.setattr(work, "ROWS", rows)
    monkeypatch.setattr(work, "PACKETS", 5)
    monkeypatch.setattr(work, "UPPER_NS", work.LOWER_NS + 7 * 86_400_000_000_000)
    issue = work.LOWER_NS + np.arange(rows, dtype=np.int64) * 300_000_000_000
    source = 1000 + np.arange(rows, dtype=np.int64)
    spec = work.provider.all_tf_provider_hlc_state_contract()
    timeframes = spec["timeframes"]
    duration = np.asarray([spec["tf_duration_ns"][tf] for tf in timeframes])
    origin = np.asarray([spec["tf_origin_ns"][tf] for tf in timeframes])
    begin = ((issue[:, None] - origin + duration - 1) // duration) * duration + origin
    end = begin + duration
    shape = begin.shape
    present = np.ones(shape, dtype=np.bool_)
    complete = present.copy()
    complete[:48, work.H1] = False
    observed = present.copy()
    observed[:, 0] = False
    active = np.zeros(shape, dtype=np.bool_)
    active[:192, work.H1] = active[288:394, work.H1] = True
    side = active.copy()
    side[106:120, work.H1] = False
    label = np.zeros(shape, dtype=np.bool_)
    label[100:106, work.H1] = label[290:310, work.H1] = label[386:393, work.H1] = True
    known = present.copy()
    known[394:, work.H1] = False
    present[394:, work.H1] = False
    begin[394:, work.H1] = end[394:, work.H1] = -1
    complete[394:, work.H1] = observed[394:, work.H1] = False
    arrays = {"issue_ns": issue, "source_rows": source, "state__issue_ns": issue.copy(),
              "state__target_start_ns": begin, "state__validity_ns": end, "state__target_present": present,
              "state__mature": present.copy(), "state__nominal_complete": complete.copy(),
              "state__state_window_complete": complete, "state__partial_range_active": active & ~complete,
              "state__activity_known": known, "state__activity": active, "state__side_known": side, "state__side_up": label,
              "state__provider_hlc_observed": observed, "state__state_hlc_observed": observed | complete}
    row = work.H1
    batch_offsets = np.arange(0, rows, 96)
    a, c, s = known[:, row], active[:, row], side[:, row]
    metadata = {
        "axis_proof": {key: work.digest(arrays[key]) for key in work.AXES},
        "observation_contracts": {"TRAIN": spec, "DEV": work.provider.fully_future_state_contract()},
        "observation_certificate": {"path": "/synthetic/observability.json", "sha256": "1" * 64,
                                    "target_contract_sha256": spec["contract_sha256"],
                                    "source_binding_sha256": spec["provider_hlc_source_binding_sha256"]},
        "h1_class_counts": {"A": [int((a & ~c).sum()), int(c.sum())],
                            "C": [int((c & ~s).sum()), int(s.sum())],
                            "S": [int((s & ~label[:, row]).sum()), int(label[:, row].sum())]},
        "h1_known_per_batch": {key: np.add.reduceat(mask, batch_offsets, dtype=np.int64).tolist()
                               for key, mask in zip(("A", "C", "S"), (a, c, s), strict=True)},
        "h1_prior": {key: {"count": int(mask.sum()), "unique_target_starts": len(np.unique(begin[mask, row])),
                           "mask_sha256": work.digest(np.ascontiguousarray(mask)), "probabilities": [0.5, 0.5]}
                     for key, mask in (("activity", a), ("side", s))},
    }
    return arrays, metadata


def test_whole_h1_reports_repeated_labels_and_prefixed_witnesses(train_case):
    arrays, metadata = train_case
    report = work._analyze(arrays, metadata)
    assert report["earliest_mixed_full_batch"]["canonical_batch"] == 1
    assert report["second_earliest_mixed_full_batch"]["canonical_batch"] == 3
    assert report["earliest_empty_full_batch"]["canonical_batch"] == 2
    assert report["final_tail"]["canonical_batch"] == 4
    unknown = report["final_tail"]["support"]["activity_UNKNOWN"]
    assert unknown["rows"] == unknown["rows_without_target_start"] == 12
    assert unknown["unique_target_bars"] == unknown["repeated_rows_beyond_first_per_bar"] == 0
    assert report["final_tail"]["issue_ns_sha256"] == work.digest(arrays["issue_ns"][-22:])
    assert report["final_tail"]["source_rows_sha256"] == work.digest(arrays["source_rows"][-22:])
    assert report["support"]["side_known"]["rows"] == 284
    assert report["support"]["side_known"]["unique_target_bars"] < 284
    assert report["support"]["provider_side_without_state_window_complete"]["rows"] == 48
    assert report["support"]["nominal_complete_side"]["rows"] == 236
    assert report["test_data_used"] is False and report["model_forwards"] == report["score_calls"] == 0


@pytest.mark.parametrize("invalid", ["in_progress_at_issue", "mature_closes_on_cutoff", "quiet_has_side"])
def test_native_clock_and_mask_checks_reject_unqualified_whole_bar(train_case, invalid):
    arrays, metadata = train_case
    if invalid == "in_progress_at_issue":
        arrays["state__target_start_ns"][0, work.H1] -= 3_600_000_000_000
        arrays["state__validity_ns"][0, work.H1] -= 3_600_000_000_000
    elif invalid == "mature_closes_on_cutoff":
        arrays["state__target_start_ns"][-13, work.H1] = work.UPPER_NS - 3_600_000_000_000
        arrays["state__validity_ns"][-13, work.H1] = work.UPPER_NS
    else:
        arrays["state__activity"][0, work.H1] = False
        arrays["state__partial_range_active"][0, work.H1] = False
    with pytest.raises(ValueError, match="OBSERVABILITY|STATE_MASKS"):
        work._analyze(arrays, metadata)


@pytest.mark.parametrize("case", ["exact_source", "wrong_digest", "other_stage", "final"])
def test_whole_h1_external_certificate_archive_role(monkeypatch, case):
    from pathlib import Path

    from gx1.audit import native_m5_price_fact_later_readout_run_v1 as run

    stage = run.BATCH_SUPPORT if case == "other_stage" else run.WHOLE_H1_SUPPORT
    label = "FINAL" if case == "final" else "SOURCE"
    binding = {"path": str(stage.plan), "sha256": "a" * 64}
    refs = run.WHOLE_H1_PROVIDER_METADATA
    if case == "wrong_digest":
        refs = ({**refs[0], "sha256": "0" * 64}, refs[1])
    monkeypatch.setattr(run.host, "typed", lambda ref: Path(ref["path"]))
    monkeypatch.setattr(run.storage, "write_local_archive", lambda *args: args[4])
    if case == "exact_source":
        members = run.bundle(stage, label, binding, [binding, *refs])
        assert set(members) == {stage.plan, *(Path(ref["path"]) for ref in refs)}
    else:
        with pytest.raises(ValueError, match="ARCHIVE_SCOPE"):
            run.bundle(stage, label, binding, [binding, *refs])
