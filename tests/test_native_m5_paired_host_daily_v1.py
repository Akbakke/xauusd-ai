"""Synthetic identity and time boundaries. Never call a real host command."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from gx1.audit import native_m5_h1_linear_host_v1 as b
from gx1.contracts.immutable_event_authority_v1 import ImmutableEventAuthorityError


def test_one_rolling_day_across_midnight_and_projects(tmp_path, monkeypatch):
    start = datetime(2026, 12, 20, 23, 59, 59, tzinfo=timezone.utc)
    boot = dict(
        physical_windows_boot_id=4,
        windows_boot_utc=start.isoformat(),
        event_utc=(start + timedelta(seconds=1)).isoformat(),
    )
    monkeypatch.setattr(b.host, "EVIDENCE", tmp_path)
    for secs in (-1, 10, 86400):
        monkeypatch.setattr(
            b.host, "stamp", lambda: (start + timedelta(seconds=secs)).isoformat()
        )
        with pytest.raises(ValueError, match="ROLLING_24H"):
            b.host.reserve_daily_reboot(boot, {"scope": "A"})
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(
        b.host, "stamp", lambda: (start + timedelta(seconds=86401)).isoformat()
    )
    ref = b.host.reserve_daily_reboot(boot, {"scope": "A"})
    with pytest.raises(ImmutableEventAuthorityError):
        b.host.reserve_daily_reboot(dict(boot, wsl_boot_id="another"), {"scope": "B"})
    assert b.host.read(ref)["scope"] == {"scope": "A"}


def queue():
    rows = [
        dict(
            path=p,
            name=n,
            xml_sha256=v,
            state="Queued",
            project_reference=False,
            identity_proven=True,
            running_instances=[],
        )
        for (p, n), v in b.QUEUED_WINDOWS_MAINTENANCE.items()
    ]
    unknown = [dict(t, where="windows_scheduled_task") for t in rows]
    obs = dict(
        windows=dict(scheduled_tasks=rows),
        classification=dict(unknowns=unknown),
        completed_utc=b.host.stamp(),
    )
    targets = b.prereboot_queue_targets(unknown, obs)
    proof = dict(
        method=b.QUEUE_METHOD,
        observed_utc=b.host.stamp(),
        tasks=[
            dict(
                t,
                state="Queued",
                registered_state=2,
                registered_path=t["path"] + t["name"],
                instances=0,
                running_including_hidden=0,
            )
            for t in targets
        ],
    )
    assert len(targets) == 3
    return obs, proof


@pytest.mark.parametrize(
    "flag,value",
    [
        ("running_including_hidden", 1),
        ("instances", 1),
        ("instances", False),
        ("registered_state", 4),
        ("registered_path", "unknown"),
        ("name", "unknown"),
        ("xml_sha256", "invalid"),
        ("state", "Running"),
    ],
)
def test_proof_requires_every_task_idle(flag, value):
    obs, proof = queue()
    b.require_idle_queue(obs, proof)
    proof["tasks"][-1][flag] = value
    with pytest.raises(ValueError):
        b.require_idle_queue(obs, proof)


def test_queue_cannot_be_replayed_missing_duplicated_or_foreign():
    obs, proof = queue()
    for p in (
        None,
        dict(proof, tasks=proof["tasks"][:-1]),
        dict(proof, observed_utc="2026-01-01T00:00:00Z"),
    ):
        with pytest.raises(ValueError):
            b.require_idle_queue(obs, p)
    unknown = obs["classification"]["unknowns"]
    for other in (
        unknown[0],
        dict(unknown[0], name="other"),
        dict(unknown[0], project_reference=True),
        "active",
    ):
        assert not b.prereboot_queue_targets(unknown + [other], obs)


@pytest.mark.parametrize(
    "extra", [[], ["update_or_installer_state"], ["active"], [dict(unclassified_pid=7)]]
)
def test_full_check_after_reboot_preserves_other_blocks(tmp_path, monkeypatch, extra):
    obs, proof = queue()
    source = b.host.publish(tmp_path / "collector.json", {})
    monkeypatch.setattr(
        b.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=json.dumps(obs))
    )
    monkeypatch.setattr(
        b.host,
        "clear_inventory",
        lambda *a: ({}, obs["classification"]["unknowns"] + extra),
    )
    queries = []

    def query(tasks):
        queries.append(tasks)
        return proof

    monkeypatch.setattr(b, "observe_queued_maintenance", query)
    ctx = SimpleNamespace(host_root=tmp_path)
    if extra:
        with pytest.raises(ValueError, match="INVENTORY_BLOCKED"):
            b.observe(source, {}, context=ctx)
        assert not queries
    else:
        assert b.observe(source, {}, context=ctx)[-1] == proof
        assert len(queries) == 1


@pytest.mark.parametrize("phase", ["inspect-pre", "dispatch"])
def test_reuse_has_no_restart_authority(phase, monkeypatch):
    monkeypatch.setattr(
        b, "scope_record", lambda *a, **kw: {"physical_reboot_authorized": False}
    )
    monkeypatch.setattr(b, "closed_policy", lambda *a, **kw: None)
    ctx = SimpleNamespace(shared_boot={"anchor": 1})
    with pytest.raises(ValueError, match="SHARED_NO_REBOOT"):
        b.boot_phase(phase, {}, None, None, context=ctx)


def test_reused_boot_must_match_windows_and_wsl_before_acceptance(
    tmp_path, monkeypatch
):
    a = dict(wsl_boot_id="a", physical_windows_boot_id=1)
    monkeypatch.setattr(
        b,
        "scope_record",
        lambda *args, **kw: {"physical_reboot_authorized": False, "collector": {}},
    )
    monkeypatch.setattr(b, "closed_policy", lambda *args, **kw: None)
    monkeypatch.setattr(b, "shared_origin", lambda *args: (({}, {}, {}, {}), a, []))
    ctx = SimpleNamespace(
        shared_boot={"anchor": 1}, host_root=tmp_path, post_path=tmp_path / "post.json"
    )
    for changed in (dict(a, wsl_boot_id="b"), dict(a, physical_windows_boot_id=2)):
        monkeypatch.setattr(b, "observe", lambda *args, **kw: (changed, {}, None))
        with pytest.raises(ValueError, match="SHARED_LIVE_BOOT"):
            b.boot_phase("inspect-post", {}, None, None, context=ctx)
    assert not ctx.post_path.exists()


def test_shared_inspection_requires_its_own_receipt_and_live_queue(
    tmp_path, monkeypatch
):
    before = dict(
        wsl_boot_id="a",
        physical_windows_boot_id=1,
        windows_boot_utc="2021-01-01T00:00:00Z",
        event_record_id=1,
        event_utc="2021-01-01T00:00:01Z",
    )
    after = dict(
        wsl_boot_id="b",
        physical_windows_boot_id=2,
        windows_boot_utc="2021-01-02T00:00:00Z",
        event_record_id=2,
        event_utc="2021-01-02T00:00:01Z",
    )
    ctx = SimpleNamespace(
        name="new",
        shared_boot={"anchor": 1},
        host_root=tmp_path,
        post_path=tmp_path / "post.json",
    )
    obs, proof = queue()
    obs.update(source={}, source_bookend={})
    dispatch = dict(observed_utc="2021-01-01T23:59:00Z")
    monkeypatch.setattr(
        b,
        "scope_record",
        lambda *a, **kw: {"physical_reboot_authorized": False, "collector": {}},
    )
    monkeypatch.setattr(b, "closed_policy", lambda *a, **kw: None)
    monkeypatch.setattr(
        b,
        "shared_origin",
        lambda *a: (({}, dict(boot=before), {}, dispatch), after, []),
    )
    monkeypatch.setattr(b, "observe", lambda *a, **kw: (after, obs, proof))
    monkeypatch.setattr(b.host, "current_live_boot", lambda: after)
    monkeypatch.setattr(b.host, "head_clear", lambda *a: None)
    ref = b.boot_phase("inspect-post", {}, "test", {}, context=ctx)

    def require(item):
        return b.require_current_boot(
            item, source_commit="test", source_qualification={}, context=ctx
        )

    result = require(ref)
    assert result["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
    assert result["nonexecuting_maintenance"] == proof
    with pytest.raises(ValueError, match="FRESH_POST_INSPECTION"):
        b.boot_phase("inspect-post", {}, "test", {}, context=ctx)
    ctx.post_path = tmp_path / "other.json"
    result["nonexecuting_maintenance"]["tasks"][0]["running_including_hidden"] = 1
    with pytest.raises(ValueError, match="QUEUE_INACTIVE"):
        require(b.host.publish(ctx.post_path, result))
