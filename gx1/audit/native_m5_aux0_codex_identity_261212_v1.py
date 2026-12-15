"""Bind the measured Codex service update to the unchanged host classifier."""

import hashlib
import json
from pathlib import Path

from gx1.audit import native_m5_price_fact_order_codex_identity_v1 as previous
from gx1.audit import native_m5_price_fact_order_host_v1 as host

VERSION = "26.1212.2500.0"
NEW_DIGEST = "a906a256a33c3d93bd3f85d0efda2e80cfdbd2420958c535c92b24a436ffa25b"
SIGNER = "C677D4EEC34959856851071F942476C9A6F21603"
WINDOWS_IMAGE = previous.WINDOWS_IMAGE.replace(previous.VERSION, VERSION)
VERSION_SUFFIX = VERSION.replace(".", "_")
RECEIPT_PATH = host.EVIDENCE / f"AUX0_CODEX_IDENTITY_{VERSION_SUFFIX}.json"
DERIVED_PATH = host.EVIDENCE / f"gx1_direction_path_host_inventory_codex_{VERSION_SUFFIX}.py"
PARENT_REQUALIFICATION = {
    "path": str(previous.RECEIPT_PATH),
    "sha256": "c578014c94930de3bf943b2ae42be341f3503ff0d5c40a8d8a6aaf70aeb79bf1",
}
ORIGINAL = {
    "path": str(previous.DERIVED_PATH),
    "sha256": "fcb2889c6f56b37dcbac9a4bae60de5e0750af364f55ec27989a6662e7143a57",
}
BLOCKED_FIT = "M5_PRICE_FACT_AUX0_SIDE_READOUT_FIT_20261215_001"
BLOCKED_SCOPE = {
    "path": str(host.EVIDENCE / f"{BLOCKED_FIT}_HOST_SCOPE.json"),
    "sha256": "84f68d08db9a6fe543322325744ce455cb05cfba44f2ef4802bb48edee42bcff",
}
OBSERVATION = {
    "path": str(host.EVIDENCE / f"{BLOCKED_FIT}_PHYSICAL_REBOOT" / "BLOCKED_20261215T153446960362Z.json"),
    "sha256": "7c8511833da49e3080a0908b1ea69625844707dcfc29f7f774b4fd26551b760a",
}


def _observed_image():
    blocked = host.read(OBSERVATION)
    scope = host.read(BLOCKED_SCOPE)
    inventory = blocked["observation"]
    unsealed = {key: value for key, value in inventory.items() if key != "contract_sha256"}
    digest = hashlib.sha256(json.dumps(
        unsealed, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    host.need(
        blocked["scope"] == BLOCKED_SCOPE and scope["name"] == BLOCKED_FIT
        and scope["collector"] == ORIGINAL and scope["codex_requalification"] == PARENT_REQUALIFICATION
        and inventory["complete"] is True and inventory["contract_sha256"] == digest
        and inventory["source"] == inventory["source_bookend"] == ORIGINAL
        and blocked["boot"]["physical_windows_boot_id"] == inventory["windows"]["physical_windows_boot_id"] == 62
        and inventory["process_or_task_changes"] == inventory["reboot_dispatched"] == 0,
        "AUX0_CODEX_EXACT_SIGNED_OBSERVATION",
    )
    rows = [row for row in inventory["windows"]["processes"] if row["name"] == previous.PROCESS]
    host.need(len(rows) == 1, "AUX0_CODEX_EXACTLY_ONE_SERVICE_IMAGE")
    row = rows[0]
    image = row["actual_image"]
    host.need(
        row["exe"] == image["image"]["path"] == WINDOWS_IMAGE
        and image["image"]["base"] == previous.PROCESS and image["publisher"] == previous.PUBLISHER
        and image["sha256"] == NEW_DIGEST and image["signer_thumbprint"] == SIGNER
        and image["signature_status"] == "Valid" and image["status"] == "OBSERVED_FILE"
        and row["service_names"] == [previous.SERVICE] and row["identity_proven"] is True
        and row["session_id"] == 0 and row["cpu_time_delta_100ns"] == 0
        and row["children"] == [] and row["window"] is None
        and row["classification"] == "active_workload" and row["codex_service_candidate"] is False,
        "AUX0_CODEX_EXACT_SIGNED_SERVICE_IMAGE",
    )
    return {"path": WINDOWS_IMAGE, "sha256": NEW_DIGEST, "publisher": previous.PUBLISHER,
            "signature_status": image["signature_status"], "signer_thumbprint": SIGNER}


def _derived_bytes():
    parent = previous.require_requalification(PARENT_REQUALIFICATION)
    host.need(parent["qualified_collector"] == ORIGINAL, "AUX0_CODEX_EXACT_PREVIOUS_COLLECTOR")
    original = host.typed(ORIGINAL)
    raw = original.read_bytes()
    host.need(hashlib.sha256(raw).hexdigest() == ORIGINAL["sha256"], "AUX0_CODEX_PREVIOUS_COLLECTOR_SHA")
    # Keep the collector's own path check and change only the bound service image identity.
    replacements = (
        (f"SELF=Path({str(original)!r})", f"SELF=Path({str(DERIVED_PATH)!r})"),
        (f"OpenAI.Codex_{previous.VERSION}_x64__2p2nqsd0c76g0",
         f"OpenAI.Codex_{VERSION}_x64__2p2nqsd0c76g0"),
        (previous.NEW_DIGEST, NEW_DIGEST),
    )
    for old, new in replacements:
        old_bytes, new_bytes = old.encode(), new.encode()
        host.need(raw.count(old_bytes) == 1 and new_bytes not in raw, "AUX0_CODEX_EXACT_COLLECTOR_DELTA")
        raw = raw.replace(old_bytes, new_bytes)
    compile(raw, str(DERIVED_PATH), "exec", dont_inherit=True)
    return raw


def _receipt(raw):
    return {
        "schema_version": "gx1_aux0_codex_identity_requalification_v1",
        "scope": BLOCKED_FIT, "version": VERSION, "service": previous.SERVICE, "process": previous.PROCESS,
        "parent_requalification": PARENT_REQUALIFICATION, "blocked_host_scope": BLOCKED_SCOPE,
        "original_collector": ORIGINAL, "blocked_observation": OBSERVATION,
        "qualified_collector": {"path": str(DERIVED_PATH), "sha256": hashlib.sha256(raw).hexdigest()},
        "preparation_source": host.file_ref(Path(__file__).resolve()),
        "image": _observed_image(), "training_authority": False,
        "requires_fresh_complete_host_observation": True,
        "delta": ["collector_self_path", "Codex_service.image.path", "Codex_service.image.sha256"],
    }


def require_requalification(receipt_ref):
    """Verify the exact published receipt and collector bytes."""
    expected = _receipt(_derived_bytes())
    host.need(
        host.read(receipt_ref, RECEIPT_PATH) == expected
        and host.file_ref(DERIVED_PATH) == expected["qualified_collector"],
        "AUX0_CODEX_EXACT_REQUALIFICATION_RECEIPT",
    )
    return expected


def prepare():
    """Publish the narrow identity evidence without performing any host operation."""
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes

    host.need(Path.cwd().resolve() == host.REPO
              and host.git("branch", "--show-current") == "work/gx1-current", "AUX0_CODEX_REPO")
    policy = host.read(host.file_ref(host.POLICY), host.POLICY)
    work = policy["current_work"]
    node = work["direction_low_adverse_work"]
    fit_key = BLOCKED_FIT.lower()
    lane = node[fit_key]
    host.need(
        all(policy.get(flag) is False for flag in host.FLAGS)
        and all(state.get(key) is None for state in (work, node) for key in ("active_plan", "active_stage"))
        and lane == policy[fit_key] and lane["state"] == "HOST_IDLE_BLOCKED_BEFORE_REBOOT"
        and lane["host_scope"] == BLOCKED_SCOPE and lane["plan"] is None
        and lane["remaining_invocations"] == 0
        and all(lane[key] is False for key in ("execution_authorized", "reboot_dispatched", "TEST_authorized",
                                                "training_authorized", "research_fit_authorized")),
        "AUX0_CODEX_IDLE_POLICY",
    )
    raw = _derived_bytes()
    expected = _receipt(raw)
    if not DERIVED_PATH.exists():
        _publish_bytes(DERIVED_PATH, raw)
    host.need(host.file_ref(DERIVED_PATH) == expected["qualified_collector"], "AUX0_CODEX_DERIVED_READBACK")
    if not RECEIPT_PATH.exists():
        host.publish(RECEIPT_PATH, expected)
    ref = host.file_ref(RECEIPT_PATH)
    require_requalification(ref)
    return ref
