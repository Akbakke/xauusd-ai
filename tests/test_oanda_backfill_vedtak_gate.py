from __future__ import annotations

import gzip
import json
import struct
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import pandas as pd
import pytest

from gx1.contracts import xau_tape_provenance_v1 as tape_contract
from gx1.contracts.xau_tape_provenance_v1 import (
    CANONICAL_NATIVE_REQUIRED_COLUMNS,
    CANONICAL_NATIVE_SUCCESSOR_MODE,
    CANONICAL_NATIVE_SUCCESSOR_SOURCE_SCHEMA,
    NATIVE_TIMEFRAME_POLICY,
    canonical_json_sha256,
    canonical_native_frame_from_oanda_response,
    canonical_native_rows_bytes,
    canonical_xau_source_descriptor_v1,
)
from gx1.scripts import backfill_xauusd_m5_from_oanda as canonical_backfill
from gx1.execution import v12_m1_to_m5_downsample as m1_downsample
from gx1_guards.gates import GateError


class _FakeOandaClient:
    env = "practice"
    base_url = "https://api-fxpractice.oanda.com/v3"

    def __init__(
        self,
        *,
        fail: bool = False,
        incomplete_only: bool = False,
        incomplete_position: int | None = None,
        bad_geometry: bool = False,
        timeframe: str = "M5",
        response_timeframe: str | None = None,
        price_offset: float = 0.0,
    ) -> None:
        self.fail = fail
        self.incomplete_only = incomplete_only
        self.incomplete_position = incomplete_position
        self.bad_geometry = bad_geometry
        self.timeframe = timeframe
        self.response_timeframe = response_timeframe or timeframe
        self.price_offset = float(price_offset)
        self.requests: list[dict[str, Any]] = []

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        self.requests.append(
            {"method": method, "path": path, "params": dict(params)}
        )
        if self.fail:
            raise RuntimeError("network unavailable")
        start = pd.Timestamp(params["from"])
        end = pd.Timestamp(params["to"])
        bar_minutes = 1 if self.timeframe == "M1" else 5
        timestamps = pd.date_range(
            start,
            end - pd.Timedelta(minutes=bar_minutes),
            freq=f"{bar_minutes}min",
        )
        candles = []
        for position, timestamp in enumerate(timestamps):
            mid_high = (
                "1998.0"
                if self.bad_geometry and position == 0
                else str(2002.0 + self.price_offset)
            )
            candles.append(
                {
                    "complete": not (
                        self.incomplete_only
                        or position == self.incomplete_position
                    ),
                    "time": timestamp.isoformat().replace("+00:00", "Z"),
                    "volume": 10 + position,
                    "mid": {
                        "o": str(2000.0 + self.price_offset),
                        "h": mid_high,
                        "l": str(1999.0 + self.price_offset),
                        "c": str(2001.0 + self.price_offset),
                    },
                    "bid": {
                        "o": str(1999.5 + self.price_offset),
                        "h": str(2001.5 + self.price_offset),
                        "l": str(1998.5 + self.price_offset),
                        "c": str(2000.5 + self.price_offset),
                    },
                    "ask": {
                        "o": str(2000.5 + self.price_offset),
                        "h": str(2002.5 + self.price_offset),
                        "l": str(1999.5 + self.price_offset),
                        "c": str(2001.5 + self.price_offset),
                    },
                }
            )
        return {
            "instrument": "XAU_USD",
            "granularity": self.response_timeframe,
            "candles": candles,
        }


def _allow_clean_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        canonical_backfill,
        "_require_clean_repository",
        lambda _root, *, timeframe: "a" * 40,
    )


def materialize_native_xau_test_bundle(
    output: Path,
    *,
    timeframe: str = "M5",
    end_utc: str | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Build a real strict native bundle for downstream provenance fixtures."""

    with mock.patch.object(
        canonical_backfill,
        "_require_clean_repository",
        return_value="a" * 40,
    ):
        bar_minutes = 1 if timeframe == "M1" else 5
        return canonical_backfill.materialize_native_xau_snapshot(
            client=_FakeOandaClient(timeframe=timeframe),
            timeframe=timeframe,
            vedtak_id=f"XAU_NATIVE_{timeframe}_FIXTURE_V3",
            start_utc="2026-01-01T00:00:00Z",
            end_utc=(
                pd.Timestamp(end_utc)
                if end_utc is not None
                else pd.Timestamp("2026-01-01T00:00:00Z")
                + pd.Timedelta(minutes=bar_minutes)
            ),
            out_root=output,
        )


def test_backfill_cli_requires_vedtak_before_side_effect_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = canonical_backfill
    monkeypatch.setattr(sys, "argv", [str(module.__file__)])
    monkeypatch.setattr(
        module,
        "load_dotenv_if_present",
        lambda: pytest.fail("environment loading happened before the vedtak gate"),
    )

    with pytest.raises(SystemExit) as exc_info:
        module.main()

    assert exc_info.value.code == 2


def test_backfill_cli_rejects_invalid_vedtak_before_side_effect_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = canonical_backfill
    argv = [str(module.__file__), "--vedtak", "short"]
    argv.extend(["--publication-mode", "bootstrap"])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        module,
        "load_dotenv_if_present",
        lambda: pytest.fail("environment loading happened before the vedtak gate"),
    )

    with pytest.raises(GateError, match="blocked"):
        module.main()


def test_backfill_cli_rejects_unapproved_history_vedtak_before_side_effect_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = canonical_backfill
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(module.__file__),
            "--vedtak",
            "XAU_NATIVE_M5_SCOPE_TEST_001",
            "--publication-mode",
            "bootstrap",
            "--timeframe",
            "M5",
            "--start-utc",
            "2026-01-01T00:00:00Z",
            "--end-utc",
            "2026-01-02T00:00:00Z",
            "--out-root",
            "/tmp/gx1-oanda-scope-test",
        ],
    )
    monkeypatch.setattr(
        module,
        "load_dotenv_if_present",
        lambda: pytest.fail("environment loading happened before offline scope gate"),
    )

    with pytest.raises(GateError, match="GX1_OANDA_HISTORY_INGEST_FORBIDDEN"):
        module.main()


def test_backfill_cli_approved_pretest_history_authorization_precedes_side_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = canonical_backfill
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(module.__file__),
            "--vedtak",
            "OANDA_M5_PRETEST_CURRENT_20260829",
            "--publication-mode",
            "bootstrap",
            "--timeframe",
            "M5",
            "--start-utc",
            "2019-01-01T00:00:00Z",
            "--end-utc",
            "2026-07-01T00:00:00Z",
            "--out-root",
            "/tmp/gx1-oanda-authorized-pretest-test",
        ],
    )
    monkeypatch.setattr(
        module,
        "load_dotenv_if_present",
        lambda: pytest.fail("authorization should permit the next setup stage"),
    )

    with pytest.raises(pytest.fail.Exception, match="authorization should permit"):
        module.main()


def test_history_authorization_accepts_only_the_bound_successor_mode() -> None:
    from gx1.contracts.oanda_history_ingest_approval_v1 import (
        require_approved_oanda_history_ingest,
    )

    assert require_approved_oanda_history_ingest(
        vedtak_id="OANDA_M5_PRETEST_CURRENT_20260829",
        timeframe="M5",
        publication_mode=CANONICAL_NATIVE_SUCCESSOR_MODE,
        start_utc=None,
        end_utc="2026-08-29T14:55:00Z",
    ) == "OANDA_M5_PRETEST_CURRENT_20260829"


def test_history_authorization_keeps_m1_and_m5_decision_ids_separate() -> None:
    from gx1.contracts.oanda_history_ingest_approval_v1 import (
        require_approved_oanda_history_ingest,
    )

    assert require_approved_oanda_history_ingest(
        vedtak_id="OANDA_M1_PRETEST_CURRENT_20260829",
        timeframe="M1",
        publication_mode="bootstrap",
        start_utc="2019-01-01T00:00:00Z",
        end_utc="2026-07-01T00:00:00Z",
    ) == "OANDA_M1_PRETEST_CURRENT_20260829"
    with pytest.raises(GateError, match="GX1_OANDA_HISTORY_INGEST_FORBIDDEN"):
        require_approved_oanda_history_ingest(
            vedtak_id="OANDA_M5_PRETEST_CURRENT_20260829",
            timeframe="M1",
            publication_mode="bootstrap",
            start_utc="2019-01-01T00:00:00Z",
            end_utc="2026-07-01T00:00:00Z",
        )


def test_m1_downsample_cannot_write_canonical_m5_root() -> None:
    with pytest.raises(RuntimeError, match="CANONICAL_M5_SINGLE_OWNER_VIOLATION"):
        m1_downsample.main()


@pytest.fixture
def native_producer_source_metadata() -> dict[str, Any]:
    inventory = [
        {
            "repo_relative_path": relative,
            "snapshot_relative_path": f"producer_source/{relative}",
            "sha256": "a" * 64,
            "size_bytes": 1,
        }
        for relative in tape_contract.CANONICAL_NATIVE_PRODUCER_SOURCE_FILES
    ]
    return {
        "schema_version": tape_contract.CANONICAL_NATIVE_SOURCE_SCHEMA,
        "producer_owner": tape_contract.CANONICAL_NATIVE_PRODUCER_OWNER,
        "source_endpoint": tape_contract.CANONICAL_NATIVE_SOURCE_ENDPOINT,
        "instrument": tape_contract.XAU_INSTRUMENT,
        "timeframe": "M5",
        "producer_source_files": inventory,
        "producer_source_inventory_sha256": canonical_json_sha256(inventory),
    }


@pytest.mark.parametrize("timeframe", ["M1", "M5"])
@pytest.mark.parametrize("schema", [
    tape_contract.CANONICAL_NATIVE_SOURCE_SCHEMA,
    tape_contract.CANONICAL_NATIVE_SUCCESSOR_SOURCE_SCHEMA,
])
def test_native_producer_source_metadata_is_copied_without_filesystem_access(
    native_producer_source_metadata: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    timeframe: str,
    schema: str,
) -> None:
    manifest = native_producer_source_metadata
    manifest.update(timeframe=timeframe, schema_version=schema)
    original = json.loads(json.dumps(manifest))

    def forbidden_access(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("metadata validation accessed the filesystem")

    with monkeypatch.context() as filesystem_guard:
        filesystem_guard.setattr("builtins.open", forbidden_access)
        filesystem_guard.setattr(tape_contract, "sha256_file", forbidden_access)
        for method in (
            "open", "read_bytes", "read_text", "stat", "lstat",
            "iterdir", "rglob", "resolve",
        ):
            filesystem_guard.setattr(Path, method, forbidden_access)
        observed = tape_contract.require_native_producer_source_inventory_metadata(
            manifest
        )

    assert manifest == original
    assert observed == manifest["producer_source_files"]
    assert observed is not manifest["producer_source_files"]
    assert all(
        actual is not expected
        for actual, expected in zip(observed, manifest["producer_source_files"])
    )
    observed[0]["size_bytes"] = 2
    assert manifest == original


@pytest.mark.parametrize("manifest", [None, [], "native", 1])
def test_native_producer_source_metadata_requires_an_object(manifest: Any) -> None:
    with pytest.raises(RuntimeError, match="MANIFEST_SCHEMA_INVALID"):
        tape_contract.require_native_producer_source_inventory_metadata(manifest)


@pytest.mark.parametrize(("field", "value"), [
    ("schema_version", "xau_canonical_native_source_v2"),
    ("schema_version", None),
    ("schema_version", []),
    ("producer_owner", "another.producer"),
    ("producer_owner", None),
    ("instrument", "EUR_USD"),
    ("instrument", None),
    ("timeframe", "m5"),
    ("timeframe", " M5"),
    ("timeframe", "M15"),
    ("timeframe", None),
])
def test_native_producer_source_metadata_rejects_foreign_identity(
    native_producer_source_metadata: dict[str, Any], field: str, value: Any,
) -> None:
    native_producer_source_metadata[field] = value
    with pytest.raises(RuntimeError, match="XAU_CANONICAL"):
        tape_contract.require_native_producer_source_inventory_metadata(
            native_producer_source_metadata
        )


@pytest.mark.parametrize(("present", "endpoint"), [
    (False, None),
    (True, None),
    (True, 1),
    (True, {}),
    (True, ""),
    (True, "/home/andre2/payload.bin"),
    (True, "/instruments/EUR_USD/candles"),
    (True, "/instruments/XAU_USD/candles/"),
    (True, " /instruments/XAU_USD/candles"),
    (True, "https://api-fxpractice.oanda.com/v3/instruments/XAU_USD/candles"),
])
def test_native_producer_source_metadata_requires_exact_source_endpoint(
    native_producer_source_metadata: dict[str, Any], present: bool, endpoint: Any,
) -> None:
    manifest = native_producer_source_metadata
    if present:
        manifest["source_endpoint"] = endpoint
    else:
        manifest.pop("source_endpoint")
    with pytest.raises(RuntimeError, match="SOURCE_ENDPOINT_MISMATCH"):
        tape_contract.require_native_producer_source_inventory_metadata(manifest)


@pytest.mark.parametrize(("field", "value"), [
    ("repo_relative_path", None),
    ("repo_relative_path", 1),
    ("repo_relative_path", "/gx1/owner.py"),
    ("repo_relative_path", "../gx1/owner.py"),
    ("repo_relative_path", "gx1/./owner.py"),
    ("snapshot_relative_path", None),
    ("snapshot_relative_path", ["producer_source/owner.py"]),
    ("snapshot_relative_path", "/producer_source/owner.py"),
    ("snapshot_relative_path", "producer_source/../owner.py"),
    ("snapshot_relative_path", "producer_source//owner.py"),
    ("snapshot_relative_path", "producer_source/wrong.py"),
    ("sha256", None),
    ("sha256", 1),
    ("sha256", "A" * 64),
    ("sha256", "a" * 63),
    ("sha256", "g" * 64),
    ("sha256", " " + "a" * 64),
    ("size_bytes", None),
    ("size_bytes", True),
    ("size_bytes", False),
    ("size_bytes", 0),
    ("size_bytes", -1),
    ("size_bytes", 1.0),
    ("size_bytes", "1"),
])
def test_native_producer_source_metadata_rejects_invalid_rows(
    native_producer_source_metadata: dict[str, Any], field: str, value: Any,
) -> None:
    manifest = native_producer_source_metadata
    manifest["producer_source_files"][0][field] = value
    manifest["producer_source_inventory_sha256"] = canonical_json_sha256(
        manifest["producer_source_files"]
    )
    with pytest.raises(RuntimeError, match="PRODUCER_"):
        tape_contract.require_native_producer_source_inventory_metadata(manifest)


@pytest.mark.parametrize("mutation", [
    "not_list", "empty", "missing", "duplicate", "reordered",
    "unknown_source", "not_object", "extra_field", "missing_field",
])
def test_native_producer_source_metadata_requires_exact_ordered_inventory(
    native_producer_source_metadata: dict[str, Any], mutation: str,
) -> None:
    manifest = native_producer_source_metadata
    inventory = manifest["producer_source_files"]
    if mutation == "not_list":
        manifest["producer_source_files"] = tuple(inventory)
    elif mutation == "empty":
        inventory.clear()
    elif mutation == "missing":
        inventory.pop()
    elif mutation == "duplicate":
        inventory[-1] = dict(inventory[0])
    elif mutation == "reordered":
        inventory.reverse()
    elif mutation == "unknown_source":
        inventory[0].update(
            repo_relative_path="gx1/unknown.py",
            snapshot_relative_path="producer_source/gx1/unknown.py",
        )
    elif mutation == "not_object":
        inventory[0] = None
    elif mutation == "extra_field":
        inventory[0]["extra_path"] = "payload.bin"
    elif mutation == "missing_field":
        inventory[0].pop("sha256")
    manifest["producer_source_inventory_sha256"] = canonical_json_sha256(
        manifest["producer_source_files"]
    )
    with pytest.raises(RuntimeError, match="PRODUCER_SOURCE_"):
        tape_contract.require_native_producer_source_inventory_metadata(manifest)


@pytest.mark.parametrize("digest", [None, 1, "A" * 64, "a" * 63, "g" * 64, "0" * 64])
def test_native_producer_source_metadata_requires_exact_inventory_digest(
    native_producer_source_metadata: dict[str, Any], digest: Any,
) -> None:
    native_producer_source_metadata["producer_source_inventory_sha256"] = digest
    with pytest.raises(RuntimeError, match="PRODUCER_SOURCE_INVENTORY_"):
        tape_contract.require_native_producer_source_inventory_metadata(
            native_producer_source_metadata
        )


@pytest.mark.parametrize("timeframe", ["M1", "M5"])
@pytest.mark.parametrize("reject", [False, True])
def test_native_full_validator_uses_source_inventory_metadata_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timeframe: str, reject: bool,
) -> None:
    output = tmp_path / "native"
    manifest = materialize_native_xau_test_bundle(output, timeframe=timeframe)
    owner = tape_contract.require_native_producer_source_inventory_metadata
    calls: list[dict[str, Any]] = []

    def checked_owner(payload: dict[str, Any]) -> list[dict[str, Any]]:
        calls.append(payload)
        if reject:
            raise RuntimeError("PRODUCER_SOURCE_METADATA_REJECTED")
        return owner(payload)

    monkeypatch.setattr(
        tape_contract, "require_native_producer_source_inventory_metadata", checked_owner
    )
    if reject:
        with pytest.raises(RuntimeError, match="PRODUCER_SOURCE_METADATA_REJECTED"):
            canonical_xau_source_descriptor_v1(output, timeframe=timeframe)
    else:
        descriptor = canonical_xau_source_descriptor_v1(output, timeframe=timeframe)
        assert descriptor["producer_source_inventory_sha256"] == (
            manifest["producer_source_inventory_sha256"]
        )
    assert calls == [manifest]


@pytest.mark.parametrize("timeframe", ["M1", "M5"])
@pytest.mark.parametrize(("mutation", "error"), [
    ("same_size_tamper", "PRODUCER_SOURCE_BINDING_MISMATCH"),
    ("size_tamper", "PRODUCER_SOURCE_BINDING_MISMATCH"),
    ("missing", "PRODUCER_SOURCE_MISSING"),
    ("symlink", "PRODUCER_SOURCE_SYMLINK_FORBIDDEN"),
    ("extra_source", "PRODUCER_SOURCE_FILESYSTEM_MISMATCH"),
    ("extra_root", "FILESYSTEM_SURFACE_INVALID"),
])
def test_native_full_validator_preserves_source_filesystem_checks(
    tmp_path: Path, timeframe: str, mutation: str, error: str,
) -> None:
    output = tmp_path / "native"
    manifest = materialize_native_xau_test_bundle(output, timeframe=timeframe)
    inventory = manifest["producer_source_files"]
    snapshot = output / inventory[0]["snapshot_relative_path"]
    if mutation == "same_size_tamper":
        raw = snapshot.read_bytes()
        snapshot.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    elif mutation == "size_tamper":
        snapshot.write_bytes(snapshot.read_bytes() + b"tamper")
    elif mutation == "missing":
        snapshot.unlink()
    elif mutation == "symlink":
        snapshot.unlink()
        snapshot.symlink_to(output / inventory[1]["snapshot_relative_path"])
    elif mutation == "extra_source":
        (output / "producer_source" / "unexpected.py").write_bytes(b"extra")
    elif mutation == "extra_root":
        (output / "unexpected.bin").write_bytes(b"extra")
    assert tape_contract.require_native_producer_source_inventory_metadata(manifest) == inventory
    with pytest.raises(RuntimeError, match=error):
        canonical_xau_source_descriptor_v1(output, timeframe=timeframe)


@pytest.mark.parametrize("timeframe", ["M1", "M5"])
def test_native_materialization_is_source_bound_and_atomic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeframe: str,
) -> None:
    _allow_clean_repo(monkeypatch)
    output = tmp_path / f"native_{timeframe.lower()}"
    client = _FakeOandaClient(timeframe=timeframe)
    bar_minutes = 1 if timeframe == "M1" else 5
    trace: list[str] = []
    observations: dict[str, dict[str, Any]] = {}
    parse = canonical_backfill.canonical_native_frame_from_oanda_response
    fsync_directory = canonical_backfill._fsync_directory
    publish = canonical_backfill.publish_bundle_directory_noreplace

    def parsed(*args: Any, **kwargs: Any) -> Any:
        result = parse(*args, **kwargs)
        trace.append("source_parsed")
        return result

    def synced(path: Path) -> None:
        fsync_directory(path)
        if path.name == "source_chunks":
            trace.append("chunk_directory_fsynced")

    def published(source: Path, destination: Path) -> None:
        publish(source, destination)
        trace.append("publication_returned")

    def observe(event: str, data: dict[str, Any]) -> None:
        assert data["timeframe"] == timeframe
        if event == "bundle_published":
            assert trace[-1] == "publication_returned"
            assert output.is_dir()
            assert data["bundle_root"] == str(output)
            assert data["manifest_sha256"] == tape_contract.sha256_file(output / "MANIFEST.json")
        else:
            assert not output.exists()
            assert data["sequence"] == 0
            assert data["request"]["instrument"] == "XAU_USD"
            assert data["request"]["granularity"] == timeframe
            assert data["request"]["price"] == "MBA"
            if event == "request_begin":
                assert client.requests == []
            elif event == "source_response_received":
                assert len(client.requests) == 1
                assert trace[-1] == "request_begin"
                assert data["response"]["granularity"] == timeframe
            elif event == "source_chunk_durable":
                assert trace[-2:] == ["source_parsed", "chunk_directory_fsynced"]
                staging, = tmp_path.glob(f".{output.name}.staging.*")
                chunk = staging / data["relative_path"]
                assert chunk.stat().st_size == data["size_bytes"]
                assert tape_contract.sha256_file(chunk) == data["sha256"]
        trace.append(event)
        observations[event] = data

    monkeypatch.setattr(canonical_backfill, "canonical_native_frame_from_oanda_response", parsed)
    monkeypatch.setattr(canonical_backfill, "_fsync_directory", synced)
    monkeypatch.setattr(canonical_backfill, "publish_bundle_directory_noreplace", published)
    manifest = canonical_backfill.materialize_native_xau_snapshot(
        client=client,
        timeframe=timeframe,
        vedtak_id=f"XAU_NATIVE_{timeframe}_TEST_001",
        start_utc="2024-12-31T23:59:00Z"
        if timeframe == "M1"
        else "2024-12-31T23:55:00Z",
        end_utc="2025-01-01T00:02:00Z"
        if timeframe == "M1"
        else "2025-01-01T00:10:00Z",
        out_root=output,
        event_observer=observe,
    )

    assert output.is_dir()
    assert manifest["row_count"] == 3
    assert manifest["year_rows"] == {"year=2024": 1, "year=2025": 2}
    assert manifest["request_chunk_days"] == NATIVE_TIMEFRAME_POLICY[timeframe][
        "request_chunk_days"
    ]
    assert manifest["schema_required_cols"] == list(
        CANONICAL_NATIVE_REQUIRED_COLUMNS
    )
    assert list(output.glob(".*.staging.*")) == []
    assert [request["params"]["price"] for request in client.requests] == ["MBA"]
    descriptor = canonical_xau_source_descriptor_v1(
        output,
        timeframe=timeframe,
    )
    assert descriptor["row_count"] == 3
    assert descriptor["canonical_rows_sha256"] == manifest["canonical_rows_sha256"]
    assert descriptor["bar_duration_seconds"] == bar_minutes * 60

    chunk_path = output / manifest["source_chunks"][0]["relative_path"]
    payload = json.loads(gzip.decompress(chunk_path.read_bytes()).decode("utf-8"))
    assert payload["request"]["instrument"] == "XAU_USD"
    assert payload["response"]["candles"][0]["complete"] is True
    assert list(observations) == [
        "request_begin", "source_response_received", "source_chunk_durable", "bundle_published",
    ]
    assert observations["source_response_received"]["response"] == payload["response"]
    for name in ("request_begin", "source_response_received", "source_chunk_durable"):
        assert observations[name]["request"] == payload["request"]
    for name in ("relative_path", "sha256", "size_bytes"):
        assert observations["source_chunk_durable"][name] == manifest["source_chunks"][0][name]


def test_native_successor_reuses_history_and_refetches_only_exact_overlap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    parent = tmp_path / "native_m1_parent"
    child = tmp_path / "native_m1_child"
    vedtak = "XAU_NATIVE_M1_SUCCESSOR_TEST_001"
    parent_client = _FakeOandaClient(timeframe="M1")
    parent_manifest = canonical_backfill.materialize_native_xau_snapshot(
        client=parent_client,
        timeframe="M1",
        vedtak_id=vedtak,
        start_utc="2024-12-30T23:59:00Z",
        end_utc="2025-01-03T00:00:00Z",
        out_root=parent,
    )
    parent_descriptor = canonical_xau_source_descriptor_v1(
        parent,
        timeframe="M1",
    )
    successor_client = _FakeOandaClient(timeframe="M1")
    observations: list[tuple[str, dict[str, Any]]] = []

    child_manifest = canonical_backfill.materialize_native_xau_successor(
        client=successor_client,
        timeframe="M1",
        vedtak_id=vedtak,
        end_utc="2025-01-03T00:03:00Z",
        out_root=child,
        parent_root=parent,
        expected_parent_manifest_sha256=parent_descriptor["manifest_sha256"],
        event_observer=lambda event, data: observations.append((event, data)),
    )
    child_descriptor = canonical_xau_source_descriptor_v1(
        child,
        timeframe="M1",
    )

    overlap_start = parent_manifest["source_chunks"][-1][
        "request_from_utc"
    ]
    assert len(parent_client.requests) == 2
    assert len(successor_client.requests) == 1
    assert successor_client.requests[0]["params"]["from"] == pd.Timestamp(
        overlap_start
    ).strftime("%Y-%m-%dT%H:%M:%S.000000000Z")
    assert successor_client.requests[0]["params"]["from"] != (
        "2024-12-30T23:59:00.000000000Z"
    )
    assert child_manifest["schema_version"] == (
        CANONICAL_NATIVE_SUCCESSOR_SOURCE_SCHEMA
    )
    assert child_manifest["parent_source"]["root"] == str(parent)
    assert child_manifest["parent_source"]["manifest_sha256"] == (
        parent_descriptor["manifest_sha256"]
    )
    assert child_manifest["successor_append"] == {
        "overlap_start_utc": pd.Timestamp(overlap_start).isoformat(),
        "parent_end_utc_exclusive": "2025-01-03T00:00:00+00:00",
        "reused_source_chunks": 1,
        "refetched_source_chunks": 1,
        "parent_overlap_rows": 1,
        "appended_rows": 3,
        "overlap_rows_sha256": child_manifest["successor_append"][
            "overlap_rows_sha256"
        ],
    }
    assert child_descriptor["row_count"] == parent_descriptor["row_count"] + 3
    assert child_descriptor["requested_start_utc"] == (
        parent_descriptor["requested_start_utc"]
    )
    assert child_descriptor["requested_end_utc_exclusive"] == (
        "2025-01-03T00:03:00+00:00"
    )

    assert [event for event, _ in observations] == [
        "request_begin", "source_response_received", "source_chunk_durable", "bundle_published",
    ]
    assert [data["sequence"] for event, data in observations if event != "bundle_published"] == [1, 1, 1]
    assert all(data["timeframe"] == "M1" for _, data in observations)
    assert observations[-1][1] == {
        "timeframe": "M1", "bundle_root": str(child),
        "manifest_sha256": child_descriptor["manifest_sha256"],
    }


@pytest.mark.parametrize("publication_mode", ["snapshot", "successor"])
@pytest.mark.parametrize("failure_event", [
    "request_begin", "source_response_received", "source_chunk_durable", "bundle_published",
])
def test_native_observer_failure_is_closed_and_preserves_published_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    publication_mode: str,
    failure_event: str,
) -> None:
    _allow_clean_repo(monkeypatch)
    output = tmp_path / "observed_native_m5"
    client = _FakeOandaClient(timeframe="M5")
    args: dict[str, Any] = {
        "client": client, "timeframe": "M5", "vedtak_id": "XAU_NATIVE_M5_FIXTURE_V3",
        "end_utc": "2026-01-01T00:10:00Z", "out_root": output,
    }
    if publication_mode == "successor":
        parent = tmp_path / "native_m5_parent"
        materialize_native_xau_test_bundle(parent)
        args.update(parent_root=parent, expected_parent_manifest_sha256=
                    canonical_xau_source_descriptor_v1(parent, timeframe="M5")["manifest_sha256"])
        materialize = canonical_backfill.materialize_native_xau_successor
    else:
        args["start_utc"] = "2026-01-01T00:00:00Z"
        materialize = canonical_backfill.materialize_native_xau_snapshot
    events: list[str] = []
    published_evidence: dict[str, Any] = {}
    retained_stage: Path | None = None
    failure_inventory: dict[str, str | None] = {}

    def stage_inventory(stage: Path) -> dict[str, str | None]:
        return {str(path.relative_to(stage)):
                tape_contract.sha256_file(path) if path.is_file() else None
                for path in stage.rglob("*")}

    def fail_observer(event: str, data: dict[str, Any]) -> None:
        nonlocal retained_stage
        events.append(event)
        if event == "bundle_published":
            assert output.is_dir()
            published_evidence.update(data)
        if event == failure_event:
            if event != "bundle_published":
                retained_stage, = tmp_path.glob(f".{output.name}.staging.*")
                failure_inventory.update(stage_inventory(retained_stage))
            raise RuntimeError("observer failure: " + event)

    with pytest.raises(RuntimeError, match="observer failure: " + failure_event):
        materialize(**args, event_observer=fail_observer)

    expected = ["request_begin", "source_response_received", "source_chunk_durable", "bundle_published"]
    assert events == expected[:expected.index(failure_event) + 1]
    assert len(client.requests) == (0 if failure_event == "request_begin" else 1)
    assert output.exists() == (failure_event == "bundle_published")
    staging = list(tmp_path.glob(f".{output.name}.staging.*"))
    if output.exists():
        assert not staging
        descriptor = canonical_xau_source_descriptor_v1(output, timeframe="M5")
        assert descriptor["manifest_sha256"] == published_evidence["manifest_sha256"]
        assert descriptor["row_count"] == 2
    else:
        assert retained_stage is not None and staging == [retained_stage]
        assert (retained_stage / "producer_source").is_dir()
        assert stage_inventory(retained_stage) == failure_inventory
        assert not (retained_stage / "MANIFEST.json").exists()
        with pytest.raises(RuntimeError):
            canonical_xau_source_descriptor_v1(retained_stage, timeframe="M5")


def test_sealed_prices_are_never_asked_for(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="SEALED_PRICES"):
        canonical_backfill.materialize_native_xau_snapshot(
            client=None,
            timeframe="M5",
            vedtak_id="OANDA_PAIR_PRETEST_2009_WEEKCLOSED_20260927",
            start_utc="2026-06-01T00:00:00Z",
            end_utc="2026-07-01T00:05:00Z",
            out_root=tmp_path / "out",
        )
    source = Path(canonical_backfill.__file__).read_text()
    assert source.count("_refuse_sealed_prices(end, normalized)") == 2  # the snapshot and its successor


def test_native_successor_rejects_wrong_parent_cas_before_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    parent = tmp_path / "native_m5_parent"
    materialize_native_xau_test_bundle(parent, timeframe="M5")
    client = _FakeOandaClient(timeframe="M5")
    child = tmp_path / "native_m5_child"

    with pytest.raises(RuntimeError, match="PARENT_MANIFEST_CAS_MISMATCH"):
        canonical_backfill.materialize_native_xau_successor(
            client=client,
            timeframe="M5",
            vedtak_id="XAU_NATIVE_M5_FIXTURE_V3",
            end_utc="2026-01-01T00:10:00Z",
            out_root=child,
            parent_root=parent,
            expected_parent_manifest_sha256="f" * 64,
        )

    assert client.requests == []
    assert not child.exists()


def test_native_successor_rejects_output_nested_under_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    parent = tmp_path / "native_m5_parent"
    materialize_native_xau_test_bundle(parent, timeframe="M5")
    parent_descriptor = canonical_xau_source_descriptor_v1(
        parent,
        timeframe="M5",
    )
    child = parent / "nested_child"
    client = _FakeOandaClient(timeframe="M5")

    with pytest.raises(RuntimeError, match="OUTPUT_PARENT_INVALID"):
        canonical_backfill.materialize_native_xau_successor(
            client=client,
            timeframe="M5",
            vedtak_id="XAU_NATIVE_M5_FIXTURE_V3",
            end_utc="2026-01-01T00:10:00Z",
            out_root=child,
            parent_root=parent,
            expected_parent_manifest_sha256=parent_descriptor["manifest_sha256"],
        )

    assert client.requests == []
    assert not child.exists()


def test_native_successor_rejects_overlap_rewrite_and_publishes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    parent = tmp_path / "native_m5_parent"
    materialize_native_xau_test_bundle(parent, timeframe="M5")
    parent_descriptor = canonical_xau_source_descriptor_v1(
        parent,
        timeframe="M5",
    )
    client = _FakeOandaClient(timeframe="M5", price_offset=10.0)
    child = tmp_path / "native_m5_child"

    with pytest.raises(RuntimeError, match="SUCCESSOR_OVERLAP_REWRITE"):
        canonical_backfill.materialize_native_xau_successor(
            client=client,
            timeframe="M5",
            vedtak_id="XAU_NATIVE_M5_FIXTURE_V3",
            end_utc="2026-01-01T00:10:00Z",
            out_root=child,
            parent_root=parent,
            expected_parent_manifest_sha256=(
                parent_descriptor["manifest_sha256"]
            ),
        )

    assert len(client.requests) == 1
    assert not child.exists()
    assert len(list(tmp_path.glob(".native_m5_child.staging.*"))) == 1


def test_native_successor_descriptor_revalidates_parent_manifest_cas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    parent = tmp_path / "native_m5_parent"
    child = tmp_path / "native_m5_child"
    materialize_native_xau_test_bundle(parent, timeframe="M5")
    parent_descriptor = canonical_xau_source_descriptor_v1(
        parent,
        timeframe="M5",
    )
    canonical_backfill.materialize_native_xau_successor(
        client=_FakeOandaClient(timeframe="M5"),
        timeframe="M5",
        vedtak_id="XAU_NATIVE_M5_FIXTURE_V3",
        end_utc="2026-01-01T00:10:00Z",
        out_root=child,
        parent_root=parent,
        expected_parent_manifest_sha256=parent_descriptor["manifest_sha256"],
    )
    parent_manifest = parent / "MANIFEST.json"
    parent_manifest.write_bytes(parent_manifest.read_bytes() + b"\n")

    with pytest.raises(
        RuntimeError,
        match="SUCCESSOR_PARENT_MANIFEST_CAS_MISMATCH",
    ):
        canonical_xau_source_descriptor_v1(child, timeframe="M5")


def test_native_grandchild_revalidates_bootstrap_ancestor_manifest_cas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    parent = tmp_path / "native_m5_parent"
    child = tmp_path / "native_m5_child"
    grandchild = tmp_path / "native_m5_grandchild"
    materialize_native_xau_test_bundle(parent, timeframe="M5")
    parent_descriptor = canonical_xau_source_descriptor_v1(
        parent,
        timeframe="M5",
    )
    canonical_backfill.materialize_native_xau_successor(
        client=_FakeOandaClient(timeframe="M5"),
        timeframe="M5",
        vedtak_id="XAU_NATIVE_M5_FIXTURE_V3",
        end_utc="2026-01-01T00:10:00Z",
        out_root=child,
        parent_root=parent,
        expected_parent_manifest_sha256=parent_descriptor["manifest_sha256"],
    )
    child_descriptor = canonical_xau_source_descriptor_v1(
        child,
        timeframe="M5",
    )
    canonical_backfill.materialize_native_xau_successor(
        client=_FakeOandaClient(timeframe="M5"),
        timeframe="M5",
        vedtak_id="XAU_NATIVE_M5_FIXTURE_V3",
        end_utc="2026-01-01T00:15:00Z",
        out_root=grandchild,
        parent_root=child,
        expected_parent_manifest_sha256=child_descriptor["manifest_sha256"],
    )
    monkeypatch.setattr(
        tape_contract,
        "_MAX_CANONICAL_NATIVE_ANCESTOR_DEPTH",
        1,
    )
    with pytest.raises(RuntimeError, match="SUCCESSOR_ANCESTOR_DEPTH_EXCEEDED"):
        canonical_xau_source_descriptor_v1(grandchild, timeframe="M5")
    monkeypatch.setattr(
        tape_contract,
        "_MAX_CANONICAL_NATIVE_ANCESTOR_DEPTH",
        1_024,
    )
    parent_manifest = parent / "MANIFEST.json"
    parent_manifest.write_bytes(parent_manifest.read_bytes() + b"\n")

    with pytest.raises(
        RuntimeError,
        match="SUCCESSOR_ANCESTOR_MANIFEST_CAS_MISMATCH",
    ):
        canonical_xau_source_descriptor_v1(grandchild, timeframe="M5")


def test_native_successor_can_extend_a_valid_successor_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    parent = tmp_path / "native_m5_parent"
    child = tmp_path / "native_m5_child"
    grandchild = tmp_path / "native_m5_grandchild"
    materialize_native_xau_test_bundle(parent, timeframe="M5")
    parent_descriptor = canonical_xau_source_descriptor_v1(
        parent,
        timeframe="M5",
    )
    canonical_backfill.materialize_native_xau_successor(
        client=_FakeOandaClient(timeframe="M5"),
        timeframe="M5",
        vedtak_id="XAU_NATIVE_M5_FIXTURE_V3",
        end_utc="2026-01-01T00:10:00Z",
        out_root=child,
        parent_root=parent,
        expected_parent_manifest_sha256=parent_descriptor["manifest_sha256"],
    )
    child_descriptor = canonical_xau_source_descriptor_v1(
        child,
        timeframe="M5",
    )

    canonical_backfill.materialize_native_xau_successor(
        client=_FakeOandaClient(timeframe="M5"),
        timeframe="M5",
        vedtak_id="XAU_NATIVE_M5_FIXTURE_V3",
        end_utc="2026-01-01T00:15:00Z",
        out_root=grandchild,
        parent_root=child,
        expected_parent_manifest_sha256=child_descriptor["manifest_sha256"],
    )
    grandchild_descriptor = canonical_xau_source_descriptor_v1(
        grandchild,
        timeframe="M5",
    )

    assert grandchild_descriptor["parent_source"]["schema_version"] == (
        CANONICAL_NATIVE_SUCCESSOR_SOURCE_SCHEMA
    )
    assert grandchild_descriptor["parent_source"]["manifest_sha256"] == (
        child_descriptor["manifest_sha256"]
    )
    assert grandchild_descriptor["row_count"] == (
        child_descriptor["row_count"] + 1
    )


def test_native_successor_parent_change_before_publish_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    parent = tmp_path / "native_m5_parent"
    child = tmp_path / "native_m5_child"
    materialize_native_xau_test_bundle(parent, timeframe="M5")
    parent_descriptor = canonical_xau_source_descriptor_v1(
        parent,
        timeframe="M5",
    )

    def mutate_parent(**_kwargs: object) -> None:
        manifest_path = parent / "MANIFEST.json"
        manifest_path.write_bytes(manifest_path.read_bytes() + b"\n")

    monkeypatch.setattr(
        canonical_backfill,
        "_verify_producer_sources_unchanged",
        mutate_parent,
    )
    with pytest.raises(
        RuntimeError,
        match="SUCCESSOR_PARENT_CHANGED_BEFORE_PUBLISH",
    ):
        canonical_backfill.materialize_native_xau_successor(
            client=_FakeOandaClient(timeframe="M5"),
            timeframe="M5",
            vedtak_id="XAU_NATIVE_M5_FIXTURE_V3",
            end_utc="2026-01-01T00:10:00Z",
            out_root=child,
            parent_root=parent,
            expected_parent_manifest_sha256=(
                parent_descriptor["manifest_sha256"]
            ),
        )

    assert not child.exists()
    assert len(list(tmp_path.glob(".native_m5_child.staging.*"))) == 1


def test_native_successor_incomplete_refetch_publishes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    parent = tmp_path / "native_m5_parent"
    child = tmp_path / "native_m5_child"
    materialize_native_xau_test_bundle(parent, timeframe="M5")
    parent_descriptor = canonical_xau_source_descriptor_v1(
        parent,
        timeframe="M5",
    )

    with pytest.raises(RuntimeError, match="INCOMPLETE_CANDLE_FORBIDDEN"):
        canonical_backfill.materialize_native_xau_successor(
            client=_FakeOandaClient(
                timeframe="M5",
                incomplete_only=True,
            ),
            timeframe="M5",
            vedtak_id="XAU_NATIVE_M5_FIXTURE_V3",
            end_utc="2026-01-01T00:10:00Z",
            out_root=child,
            parent_root=parent,
            expected_parent_manifest_sha256=(
                parent_descriptor["manifest_sha256"]
            ),
        )

    assert not child.exists()
    assert len(list(tmp_path.glob(".native_m5_child.staging.*"))) == 1


def test_native_request_failure_publishes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    output = tmp_path / "native_m5"

    with pytest.raises(RuntimeError, match="network unavailable"):
        canonical_backfill.materialize_native_xau_snapshot(
            client=_FakeOandaClient(fail=True),
            timeframe="M5",
            vedtak_id="XAU_NATIVE_M5_TEST_002",
            start_utc="2024-12-31T23:55:00Z",
            end_utc="2025-01-01T00:10:00Z",
            out_root=output,
        )

    assert not output.exists()
    retained_stage, = tmp_path.glob(".native_m5.staging.*")
    # The failed publication is not an output, but its exact producer sources
    # remain available to the retention/evidence owner rather than disappearing.
    assert (retained_stage / "producer_source").is_dir()
    assert len(list((retained_stage / "producer_source").rglob("*.py"))) == len(
        tape_contract.CANONICAL_NATIVE_PRODUCER_SOURCE_FILES
    )


@pytest.mark.parametrize(
    ("client", "error"),
    [
        (_FakeOandaClient(incomplete_only=True), "INCOMPLETE_CANDLE_FORBIDDEN"),
        (_FakeOandaClient(bad_geometry=True), "OHLC_GEOMETRY_INVALID"),
    ],
)
def test_native_rejects_unproven_source_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: _FakeOandaClient,
    error: str,
) -> None:
    _allow_clean_repo(monkeypatch)
    output = tmp_path / f"native_m5_{error.lower()}"

    with pytest.raises(RuntimeError, match=error):
        canonical_backfill.materialize_native_xau_snapshot(
            client=client,
            timeframe="M5",
            vedtak_id="XAU_NATIVE_M5_TEST_003",
            start_utc="2024-12-31T23:55:00Z",
            end_utc="2025-01-01T00:10:00Z",
            out_root=output,
        )

    assert not output.exists()


def test_native_mixed_complete_response_fails_before_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    output = tmp_path / "native_m5_mixed_completion"

    with pytest.raises(RuntimeError, match="INCOMPLETE_CANDLE_FORBIDDEN"):
        canonical_backfill.materialize_native_xau_snapshot(
            client=_FakeOandaClient(
                timeframe="M5",
                incomplete_position=1,
            ),
            timeframe="M5",
            vedtak_id="XAU_NATIVE_M5_MIXED_COMPLETION",
            start_utc="2025-01-01T00:00:00Z",
            end_utc="2025-01-01T00:15:00Z",
            out_root=output,
        )

    assert not output.exists()
    assert len(list(tmp_path.glob(".native_m5_mixed_completion.staging.*"))) == 1


def test_native_validator_requires_zero_incomplete_candles(
    tmp_path: Path,
) -> None:
    output = tmp_path / "native_m5"
    materialize_native_xau_test_bundle(output, timeframe="M5")
    manifest_path = output / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_chunks"][0]["incomplete_candles"] = 1
    manifest["source_chunks_sha256"] = canonical_json_sha256(
        manifest["source_chunks"]
    )
    manifest_without_hash = dict(manifest)
    manifest_without_hash.pop("manifest_payload_sha256")
    manifest["manifest_payload_sha256"] = canonical_json_sha256(
        manifest_without_hash
    )
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="INCOMPLETE_CANDLES_FORBIDDEN"):
        canonical_xau_source_descriptor_v1(output, timeframe="M5")


@pytest.mark.parametrize(
    ("timeframe", "start_utc", "error"),
    [
        ("M1", "2024-12-31T23:55:30Z", "START_UTC_NOT_M1_ALIGNED"),
        ("M5", "2024-12-31T23:56:00Z", "START_UTC_NOT_M5_ALIGNED"),
    ],
)
def test_native_rejects_misaligned_interval_before_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    timeframe: str,
    start_utc: str,
    error: str,
) -> None:
    _allow_clean_repo(monkeypatch)
    client = _FakeOandaClient(timeframe=timeframe)

    with pytest.raises(RuntimeError, match=error):
        canonical_backfill.materialize_native_xau_snapshot(
            client=client,
            timeframe=timeframe,
            vedtak_id=f"XAU_NATIVE_{timeframe}_ALIGNMENT_TEST",
            start_utc=start_utc,
            end_utc="2025-01-01T00:10:00Z",
            out_root=tmp_path / f"native_{timeframe.lower()}",
        )

    assert client.requests == []


def test_native_rejects_response_timeframe_substitution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    output = tmp_path / "native_m1"

    with pytest.raises(
        RuntimeError,
        match="XAU_CANONICAL_M1_SOURCE_RESPONSE_GRANULARITY_MISMATCH",
    ):
        canonical_backfill.materialize_native_xau_snapshot(
            client=_FakeOandaClient(
                timeframe="M1",
                response_timeframe="M5",
            ),
            timeframe="M1",
            vedtak_id="XAU_NATIVE_M1_RESPONSE_TF_TEST",
            start_utc="2025-01-01T00:00:00Z",
            end_utc="2025-01-01T00:01:00Z",
            out_root=output,
        )

    assert not output.exists()


def test_native_parser_keeps_timeframe_identity_in_component_error() -> None:
    response = _FakeOandaClient(timeframe="M1")._request(
        "GET",
        "/instruments/XAU_USD/candles",
        params={
            "from": "2025-01-01T00:00:00.000000000Z",
            "to": "2025-01-01T00:01:00.000000000Z",
            "granularity": "M1",
            "price": "MBA",
        },
    )
    del response["candles"][0]["bid"]

    with pytest.raises(
        RuntimeError,
        match="XAU_CANONICAL_M1_SOURCE_PRICE_COMPONENT_MISSING",
    ):
        canonical_native_frame_from_oanda_response(
            response,
            timeframe="M1",
            request_start="2025-01-01T00:00:00Z",
            request_end="2025-01-01T00:01:00Z",
        )


def test_native_rejects_existing_output_before_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    output = tmp_path / "native_m5"
    output.mkdir()
    client = _FakeOandaClient()

    with pytest.raises(RuntimeError, match="IMMUTABLE_OUTPUT_EXISTS"):
        canonical_backfill.materialize_native_xau_snapshot(
            client=client,
            timeframe="M5",
            vedtak_id="XAU_NATIVE_M5_TEST_004",
            start_utc="2024-12-31T23:55:00Z",
            end_utc="2025-01-01T00:10:00Z",
            out_root=output,
        )

    assert client.requests == []


def test_native_source_tamper_is_detected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    output = tmp_path / "native_m5"
    manifest = canonical_backfill.materialize_native_xau_snapshot(
        client=_FakeOandaClient(),
        timeframe="M5",
        vedtak_id="XAU_NATIVE_M5_TEST_005",
        start_utc="2024-12-31T23:55:00Z",
        end_utc="2025-01-01T00:10:00Z",
        out_root=output,
    )
    chunk = output / manifest["source_chunks"][0]["relative_path"]
    chunk.write_bytes(chunk.read_bytes() + b"tamper")

    with pytest.raises(RuntimeError, match="SOURCE_CHUNK_BINDING_MISMATCH"):
        canonical_xau_source_descriptor_v1(output, timeframe="M5")


def test_native_descriptor_rejects_cross_timeframe_admission(
    tmp_path: Path,
) -> None:
    output = tmp_path / "native_m1"
    materialize_native_xau_test_bundle(output, timeframe="M1")

    with pytest.raises(RuntimeError, match="XAU_CANONICAL_TIMEFRAME_MISMATCH"):
        canonical_xau_source_descriptor_v1(output, timeframe="M5")


def test_native_removed_legacy_modes_are_not_parseable() -> None:
    parser = canonical_backfill.build_parser()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(
            [
                "--vedtak",
                "XAU_NATIVE_M5_TEST_006",
                "--timeframe",
                "M5",
                "--repair-mode",
            ]
        )

    assert exc_info.value.code == 2


def test_native_cli_requires_explicit_publication_mode() -> None:
    parser = canonical_backfill.build_parser()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(
            [
                "--vedtak",
                "XAU_NATIVE_M5_EXPLICIT_MODE",
                "--timeframe",
                "M5",
                "--start-utc",
                "2026-01-01T00:00:00Z",
                "--end-utc",
                "2026-01-01T00:10:00Z",
                "--out-root",
                "/tmp/native-m5-explicit-mode",
            ]
        )

    assert exc_info.value.code == 2


@pytest.mark.parametrize(
    "extra",
    [
        ["--publication-mode", "successor"],
        [
            "--publication-mode",
            "successor",
            "--parent-root",
            "/tmp/parent",
            "--expected-parent-manifest-sha256",
            "invalid",
        ],
        [
            "--publication-mode",
            "bootstrap",
            "--parent-root",
            "/tmp/parent",
            "--expected-parent-manifest-sha256",
            "f" * 64,
        ],
    ],
)
def test_native_cli_rejects_incomplete_or_mixed_successor_contract_before_setup(
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(canonical_backfill.__file__),
            "--vedtak",
            "XAU_NATIVE_CLI_SUCCESSOR_TEST",
            "--timeframe",
            "M5",
            "--start-utc",
            "2026-01-01T00:00:00Z",
            "--end-utc",
            "2026-01-01T00:10:00Z",
            "--out-root",
            "/tmp/native-child",
            *extra,
        ],
    )
    monkeypatch.setattr(
        canonical_backfill,
        "load_dotenv_if_present",
        lambda: pytest.fail("environment loaded before CLI contract failed"),
    )

    with pytest.raises(SystemExit) as exc_info:
        canonical_backfill.main()

    assert exc_info.value.code == 2


def test_native_vectorized_row_encoding_is_byte_identical() -> None:
    client = _FakeOandaClient()
    response = client._request(
        "GET",
        "/instruments/XAU_USD/candles",
        params={
            "from": "2026-01-01T00:00:00.000000000Z",
            "to": "2026-01-01T00:10:00.000000000Z",
            "granularity": "M5",
            "price": "MBA",
        },
    )
    frame, _ = canonical_native_frame_from_oanda_response(
        response,
        timeframe="M5",
        request_start="2026-01-01T00:00:00Z",
        request_end="2026-01-01T00:10:00Z",
    )
    reference = b"".join(
        struct.pack(
            ">q12dq",
            int(pd.Timestamp(row[0]).value),
            *(float(value) for value in row[1:-1]),
            int(row[-1]),
        )
        for row in frame.itertuples(index=False, name=None)
    )

    assert (
        canonical_native_rows_bytes(frame, timeframe="M5")
        == reference
    )


def test_native_chunk_policy_is_exact_4320_slot_window() -> None:
    assert NATIVE_TIMEFRAME_POLICY == {
        "M1": {
            "bar_seconds": 60,
            "request_chunk_days": 3,
            "max_theoretical_slots": 4_320,
        },
        "M5": {
            "bar_seconds": 300,
            "request_chunk_days": 15,
            "max_theoretical_slots": 4_320,
        },
    }


def test_native_m1_streams_exact_policy_chunks_into_year_partitions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_clean_repo(monkeypatch)
    output = tmp_path / "native_m1_streamed"
    client = _FakeOandaClient(timeframe="M1")

    manifest = canonical_backfill.materialize_native_xau_snapshot(
        client=client,
        timeframe="M1",
        vedtak_id="XAU_NATIVE_M1_TEST_008",
        start_utc="2024-12-30T23:59:00Z",
        end_utc="2025-01-03T00:00:00Z",
        out_root=output,
    )

    assert len(client.requests) == 2
    assert client.requests[0]["params"]["from"] == "2024-12-30T23:59:00.000000000Z"
    assert client.requests[0]["params"]["to"] == "2025-01-02T23:59:00.000000000Z"
    assert client.requests[1]["params"]["to"] == "2025-01-03T00:00:00.000000000Z"
    assert manifest["row_count"] == 4_321
    assert manifest["year_rows"] == {"year=2024": 1_441, "year=2025": 2_880}
    descriptor = canonical_xau_source_descriptor_v1(output, timeframe="M1")
    assert descriptor["canonical_rows_sha256"] == manifest["canonical_rows_sha256"]


def test_native_root_is_accepted_as_current_tape_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A strict native-v3 M5 root is complete tape provenance for the seq513
    # source cascade: no repair lineage, no collector snapshot.
    from gx1.contracts.xau_tape_provenance_v1 import (
        CANONICAL_NATIVE_SOURCE_SCHEMA,
        validate_xau_tape_provenance_v1,
    )

    _allow_clean_repo(monkeypatch)
    output = tmp_path / "m5_tape_native_v3"
    manifest = canonical_backfill.materialize_native_xau_snapshot(
        client=_FakeOandaClient(timeframe="M5"),
        timeframe="M5",
        vedtak_id="XAU_NATIVE_M5_TEST_002",
        start_utc="2024-12-31T23:55:00Z",
        end_utc="2025-01-01T00:10:00Z",
        out_root=output,
    )

    provenance = validate_xau_tape_provenance_v1(
        output,
        expected_run_id="XAU_SEQ513_TEST_RUN_01",
        require_current=True,
    )

    assert provenance["schema_version"] == CANONICAL_NATIVE_SOURCE_SCHEMA
    assert provenance["tape_root"] == str(output)
    assert provenance["explicit_vedtak_id"] == "XAU_NATIVE_M5_TEST_002"
    assert provenance["year_sha256"] == manifest["year_sha256"]
    assert provenance["time_max_utc"] == manifest["time_max_utc"]

    empty = tmp_path / "no_manifests"
    empty.mkdir()
    with pytest.raises(RuntimeError, match="XAU_TAPE_MANIFEST"):
        validate_xau_tape_provenance_v1(
            empty,
            expected_run_id="XAU_SEQ513_TEST_RUN_01",
            require_current=True,
        )


def test_history_authorization_binds_each_decision_to_its_own_start() -> None:
    from gx1.contracts.oanda_history_ingest_approval_v1 import (
        require_approved_oanda_history_ingest,
    )

    vedtak = "OANDA_PAIR_PRETEST_2005_20260927"
    for timeframe in ("M1", "M5"):
        # One pair decision admits both timeframes: the pair producer requires
        # M1 and M5 to carry the same source decision.
        assert require_approved_oanda_history_ingest(
            vedtak_id=vedtak,
            timeframe=timeframe,
            publication_mode="bootstrap",
            start_utc="2005-01-01T00:00:00Z",
            end_utc="2026-07-01T00:00:00Z",
        ) == vedtak
        # The 2005 decision cannot publish the 2019 interval, nor the reverse,
        # no decision may extend past the sealed TEST boundary, and the
        # superseded per-timeframe 2005 ids are no longer admitted.
        for rejected_vedtak, start, end in (
            (vedtak, "2019-01-01T00:00:00Z", "2026-07-01T00:00:00Z"),
            (f"OANDA_{timeframe}_PRETEST_CURRENT_20260829", "2005-01-01T00:00:00Z", "2026-07-01T00:00:00Z"),
            (vedtak, "2005-01-01T00:00:00Z", "2026-08-01T00:00:00Z"),
            (f"OANDA_{timeframe}_PRETEST_2005_20260926", "2005-01-01T00:00:00Z", "2026-07-01T00:00:00Z"),
        ):
            with pytest.raises(GateError, match="GX1_OANDA_HISTORY_INGEST_FORBIDDEN"):
                require_approved_oanda_history_ingest(
                    vedtak_id=rejected_vedtak,
                    timeframe=timeframe,
                    publication_mode="bootstrap",
                    start_utc=start,
                    end_utc=end,
                )


def test_history_authorization_admits_the_2009_pair_interval_only() -> None:
    from gx1.contracts.oanda_history_ingest_approval_v1 import (
        require_approved_oanda_history_ingest,
    )

    vedtak = "OANDA_PAIR_PRETEST_2009_20260927"
    for timeframe in ("M1", "M5"):
        assert require_approved_oanda_history_ingest(
            vedtak_id=vedtak,
            timeframe=timeframe,
            publication_mode="bootstrap",
            start_utc="2009-06-01T00:00:00Z",
            end_utc="2026-07-01T00:00:00Z",
        ) == vedtak
        with pytest.raises(GateError, match="GX1_OANDA_HISTORY_INGEST_FORBIDDEN"):
            require_approved_oanda_history_ingest(
                vedtak_id=vedtak,
                timeframe=timeframe,
                publication_mode="bootstrap",
                start_utc="2005-01-01T00:00:00Z",
                end_utc="2026-07-01T00:00:00Z",
            )


def test_scheduled_weekly_closure_window_follows_new_york_daylight_saving() -> None:
    times = pd.DatetimeIndex(
        [
            "2024-01-05T21:55:00Z",  # Fri 16:55 EST: open
            "2024-01-05T22:00:00Z",  # Fri 17:00 EST: closed
            "2024-01-06T12:00:00Z",  # Saturday: closed
            "2024-01-07T22:55:00Z",  # Sun 17:55 EST: closed
            "2024-01-07T23:00:00Z",  # Sun 18:00 EST: open
            "2024-07-05T20:55:00Z",  # Fri 16:55 EDT: open
            "2024-07-05T21:00:00Z",  # Fri 17:00 EDT: closed
            "2024-07-07T21:55:00Z",  # Sun 17:55 EDT: closed
            "2024-07-07T22:00:00Z",  # Sun 18:00 EDT: open
            "2024-07-08T12:00:00Z",  # Monday: open
        ],
        tz="UTC",
    )
    assert tape_contract.scheduled_weekly_closure_mask(times).tolist() == [
        False, True, True, True, False, False, True, True, False, False,
    ]


def test_market_closure_contracts_keep_or_drop_only_the_weekly_closure() -> None:
    frame = pd.DataFrame(
        {"time": pd.DatetimeIndex(["2024-01-05T21:55:00Z", "2024-01-06T12:00:00Z", "2024-01-07T23:00:00Z"], tz="UTC")}
    )
    v1 = tape_contract.apply_native_market_closure_contract(
        frame, contract=tape_contract.CANONICAL_NATIVE_CLOSURE_CONTRACT
    )
    assert v1 is frame
    v2 = tape_contract.apply_native_market_closure_contract(
        frame, contract=tape_contract.CANONICAL_NATIVE_WEEKLY_CLOSURE_EXCLUDED_CONTRACT
    )
    assert v2["time"].tolist() == [frame["time"][0], frame["time"][2]]
    with pytest.raises(RuntimeError, match="MARKET_CLOSURE_CONTRACT_UNKNOWN"):
        tape_contract.apply_native_market_closure_contract(frame, contract="other")


def test_weekly_closure_decision_publishes_v2_rows_that_the_validator_rederives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gx1.contracts.oanda_history_ingest_approval_v1 import (
        market_closure_contract_for_decision,
    )

    vedtak = "OANDA_PAIR_PRETEST_2009_WEEKCLOSED_20260927"
    assert market_closure_contract_for_decision(vedtak) == (
        tape_contract.CANONICAL_NATIVE_WEEKLY_CLOSURE_EXCLUDED_CONTRACT
    )
    assert market_closure_contract_for_decision("OANDA_PAIR_PRETEST_2009_20260927") == (
        tape_contract.CANONICAL_NATIVE_CLOSURE_CONTRACT
    )
    _allow_clean_repo(monkeypatch)
    output = tmp_path / "native_m5_weekclosed"
    manifest = canonical_backfill.materialize_native_xau_snapshot(
        client=_FakeOandaClient(timeframe="M5"),
        timeframe="M5",
        vedtak_id=vedtak,
        start_utc="2024-01-05T21:00:00Z",
        end_utc="2024-01-08T00:00:00Z",
        out_root=output,
    )
    # 51 hours of source candles; Friday 16:00-17:00 and Sunday 18:00-19:00 EST remain.
    assert manifest["market_closure_contract"] == (
        tape_contract.CANONICAL_NATIVE_WEEKLY_CLOSURE_EXCLUDED_CONTRACT
    )
    assert manifest["source_chunks"][0]["complete_candles"] == 51 * 12
    assert manifest["row_count"] == 24
    descriptor = canonical_xau_source_descriptor_v1(output, timeframe="M5")
    assert descriptor["row_count"] == 24
    assert descriptor["canonical_rows_sha256"] == manifest["canonical_rows_sha256"]
    rows = pd.read_parquet(output / "year=2024" / "part-000.parquet")
    assert not tape_contract.scheduled_weekly_closure_mask(rows["time"]).any()


def _isolate_oanda_factory_environment(monkeypatch, tmp_path):
    import os
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.chdir(tmp_path)
    for key in ("OANDA_ENV", "OANDA_API_TOKEN", "OANDA_API_KEY", "OANDA_ACCOUNT_ID", "GX1_DISABLE_DOTENV"):
        monkeypatch.delenv(key, raising=False)
    import requests
    monkeypatch.setattr(requests.sessions.Session, "request",
                        lambda *a, **k: pytest.fail("offline credential setup must never send HTTP"))


@pytest.mark.parametrize("ambient_token", [False, True])
def test_client_factory_loads_dotenv_before_building_authenticated_session(tmp_path, monkeypatch, ambient_token):
    _isolate_oanda_factory_environment(monkeypatch, tmp_path)
    (tmp_path / ".env").write_text(
        "OANDA_ENV=practice\nOANDA_API_TOKEN=synthetic-dotenv-token\n"
        "OANDA_ACCOUNT_ID=synthetic-account\n")
    if ambient_token:
        monkeypatch.setenv("OANDA_API_TOKEN", "synthetic-ambient-token")
    client = canonical_backfill._load_oanda_client()
    try:
        expected = "synthetic-ambient-token" if ambient_token else "synthetic-dotenv-token"
        assert client.session.headers["Authorization"] == "Bearer " + expected
        assert client.account_id == "synthetic-account" and client.env == "practice"
        assert client.session.headers["Accept-Datetime-Format"] == "RFC3339"
    finally:
        client.session.close()


@pytest.mark.parametrize("case", ["missing_token", "missing_account", "missing_file", "dotenv_disabled", "invalid_environment"])
def test_client_factory_rejects_missing_credentials_before_client_or_http(tmp_path, monkeypatch, case):
    _isolate_oanda_factory_environment(monkeypatch, tmp_path)
    lines = {"OANDA_ENV": "practice", "OANDA_API_TOKEN": "synthetic-token",
             "OANDA_ACCOUNT_ID": "synthetic-account"}
    if case == "missing_token": lines["OANDA_API_TOKEN"] = "   "
    if case == "missing_account": lines["OANDA_ACCOUNT_ID"] = ""
    if case == "invalid_environment": lines["OANDA_ENV"] = "unsupported"
    if case != "missing_file":
        (tmp_path / ".env").write_text("".join(f"{key}={value}\n" for key, value in lines.items()))
    if case == "dotenv_disabled": monkeypatch.setenv("GX1_DISABLE_DOTENV", "1")
    monkeypatch.setattr(canonical_backfill, "OandaClient",
                        lambda *a, **k: pytest.fail("invalid credentials must fail before client construction"))
    expected = "Invalid OANDA_ENV" if case == "invalid_environment" else "Missing OANDA credentials"
    with pytest.raises(ValueError, match=expected):
        canonical_backfill._load_oanda_client()
