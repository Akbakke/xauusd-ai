"""First-passage host diagnostic. Requalify only the measured idle SCM service image."""

import hashlib
import json
from pathlib import Path

from gx1.audit import native_m5_aux0_codex_identity_261212_v1 as prior
from gx1.audit import native_m5_aux0_defender_identity_261110_v1 as parent
from gx1.audit import native_m5_price_fact_order_codex_identity_v1 as service
from gx1.audit import native_m5_price_fact_order_host_v1 as host

VERSION = "26.1215.5372.0"
IMAGE = prior.WINDOWS_IMAGE.replace(prior.VERSION, VERSION)
DIGEST = "48bb4bf90f49fec091dd870a4b318e5cc7c9c01d559d4f25ac5a48acd20bfb7b"
SIGNER = "1D47A8C0157255558C70884B5C748AE544424FAC"
PARENT = {
    "path": str(parent.RECEIPT_PATH),
    "sha256": "534f06822c6bedff36b314a167f63f910fa41f2b46dacca6a4f39918bfe7a48d",
}
ORIGINAL = {
    "path": str(parent.DERIVED_PATH),
    "sha256": "36cc58da260fd24229bae74e4f78d6d765e2f4488c0ccc7b26d2cc9a9f1fa58f",
}
OBSERVATION = {
    "path": str(
        host.EVIDENCE / "M5_PASSAGE_HOST_OBSERVATION_20261219T134727553530Z.json"
    ),
    "sha256": "4d4fca5bdf091445e57e80ae9ef9c9c4798923f2461ae45eafd18efeb2cd7725",
}
RECEIPT_PATH = host.EVIDENCE / "M5_PASSAGE_CODEX_IDENTITY_26_1215_5372_0.json"
DERIVED_PATH = host.EVIDENCE / "gx1_passage_host_inventory_codex_26_1215_5372_0.py"


def _service_image(windows):
    rows = [r for r in windows["processes"] if r["name"].casefold() == service.PROCESS]
    host.need(len(rows) == 1, "PASSAGE_ONE_SERVICE")
    row = rows[0]
    image = row["actual_image"]
    host.need(
        row["name"] == image["image"]["base"] == service.PROCESS
        and row["exe"] == image["image"]["path"] == IMAGE
        and image["status"] == "OBSERVED_FILE"
        and image["signature_status"] == "Valid"
        and image["publisher"] == service.PUBLISHER
        and image["signer_thumbprint"] == SIGNER
        and image["sha256"] == DIGEST
        and row["identity_proven"] is True
        and row["service_names"] == [service.SERVICE]
        and row["session_id"] == 0
        and row["cpu_time_delta_100ns"] == 0
        and row["children"] == []
        and row["window"] is None,
        "PASSAGE_EXACT_SIGNED_IDLE_SERVICE",
    )
    return row


def _verify_observation():
    record = host.read(OBSERVATION)
    o = record["observation"]
    raw = json.dumps(
        {k: v for k, v in o.items() if k != "contract_sha256"},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    host.need(
        o["contract_sha256"] == hashlib.sha256(raw).hexdigest()
        and o["schema_version"] == "gx1_first_side_host_inventory_v1"
        and o["source"] == o["source_bookend"] == ORIGINAL
        and o["complete"] is True
        and o["process_or_task_changes"] == o["reboot_dispatched"] == 0
        and record["training_authority"] is False
        and record["blocker_count"] > 0
        and record["boot"]["physical_windows_boot_id"]
        == o["windows"]["physical_windows_boot_id"]
        == 98,
        "PASSAGE_ORIGINAL_OBSERVATION",
    )
    row = _service_image(o["windows"])
    host.need(
        row["classification"] == "active_workload"
        and row["codex_service_candidate"] is False,
        "PASSAGE_PREVIOUSLY_BLOCKED",
    )


def _derived_bytes():
    host.need(
        parent.require_requalification(PARENT)["qualified_collector"] == ORIGINAL,
        "PASSAGE_COLLECTOR_PARENT",
    )
    raw = host.typed(ORIGINAL).read_bytes()
    host.need(
        hashlib.sha256(raw).hexdigest() == ORIGINAL["sha256"], "PASSAGE_PARENT_SHA"
    )
    for old, new in (
        (
            f"SELF=Path({str(parent.DERIVED_PATH)!r})",
            f"SELF=Path({str(DERIVED_PATH)!r})",
        ),
        (
            f"OpenAI.Codex_{prior.VERSION}_x64__2p2nqsd0c76g0",
            f"OpenAI.Codex_{VERSION}_x64__2p2nqsd0c76g0",
        ),
        (prior.NEW_DIGEST, DIGEST),
    ):
        host.need(
            raw.count(old.encode()) == 1 and new.encode() not in raw,
            "PASSAGE_EXACT_IDENTITY_DELTA",
        )
        raw = raw.replace(old.encode(), new.encode())
    compile(raw, str(DERIVED_PATH), "exec", dont_inherit=True)
    return raw


def _receipt(raw):
    _verify_observation()
    return dict(
        schema_version="gx1_passage_codex_identity_v1",
        version=VERSION,
        parent_requalification=PARENT,
        original_collector=ORIGINAL,
        blocked_observation=OBSERVATION,
        preparation_source=host.file_ref(Path(__file__).resolve()),
        qualified_collector=dict(
            path=str(DERIVED_PATH), sha256=hashlib.sha256(raw).hexdigest()
        ),
        service=service.SERVICE,
        image=dict(
            path=IMAGE,
            sha256=DIGEST,
            signer_thumbprint=SIGNER,
            publisher=service.PUBLISHER,
        ),
        delta=[
            "collector_self_path",
            "Codex_service.image.path",
            "Codex_service.image.sha256",
        ],
        training_authority=False,
        reboot_authority=False,
        requires_fresh_complete_host_observation=True,
    )


def require_requalification(receipt_ref):
    expected = _receipt(_derived_bytes())
    host.need(
        host.read(receipt_ref, RECEIPT_PATH) == expected
        and host.file_ref(DERIVED_PATH) == expected["qualified_collector"],
        "PASSAGE_EXACT_RECEIPT",
    )
    return expected


def prepare():
    """Publish immutable diagnostic identity evidence under a closed policy."""
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes

    host.need(
        Path.cwd().resolve() == host.REPO
        and host.git("branch", "--show-current") == "work/gx1-current",
        "PASSAGE_REPO",
    )
    p = host.read(host.file_ref(host.POLICY), host.POLICY)
    w = p["current_work"]
    n = w["direction_low_adverse_work"]
    key = "m5_first_passage_frozen_sides_20261219_001"
    lane = n[key]
    host.need(
        all(p.get(flag) is False for flag in host.FLAGS)
        and all(
            x.get(k) is None for x in (w, n) for k in ("active_plan", "active_stage")
        )
        and lane == p[key]
        and lane["state"] == "COMPLETE_CONSUMED"
        and lane["remaining_invocations"] == 0
        and lane["terminal"] == n["latest_terminal"]
        and all(
            lane[k] is False
            for k in (
                "execution_authorized",
                "training_authorized",
                "research_fit_authorized",
                "TEST_authorized",
                "relaunch_allowed",
            )
        ),
        "PASSAGE_IDLE_POLICY",
    )
    raw = _derived_bytes()
    expected = _receipt(raw)
    if not DERIVED_PATH.exists():
        _publish_bytes(DERIVED_PATH, raw)
    host.need(
        host.file_ref(DERIVED_PATH) == expected["qualified_collector"],
        "PASSAGE_COLLECTOR_READBACK",
    )
    if not RECEIPT_PATH.exists():
        host.publish(RECEIPT_PATH, expected)
    ref = host.file_ref(RECEIPT_PATH)
    require_requalification(ref)
    return ref
