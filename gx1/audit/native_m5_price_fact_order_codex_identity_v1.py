"""Bind one authorized Codex image update to an unchanged host classifier."""

import hashlib
import json
from pathlib import Path, PureWindowsPath

from gx1.audit import native_m5_price_fact_order_host_v1 as host

VERSION = "26.1209.2770.0"
OLD_VERSION = "26.1201.5006.0"
SERVICE = "CodexSandboxService.OpenAI.Codex"
PROCESS = "codex-windows-sandbox-service.exe"
PUBLISHER = "OpenAI OpCo, LLC"
OLD_DIGEST = "3a7a0db6a3c922b61389948d45ebdbf4193160b7515a1f88616a04a51dbefcda"
NEW_DIGEST = "42ff4e3479d5de2df188ebd851d9a9a952b4bc893704e60f18849cedd3ddf331"
SIGNER = "6BE74F5397388678094A9742385A1089F816B91B"
ORIGINAL = {
    "path": str(host.EVIDENCE / "gx1_direction_path_host_inventory_20261210_002.py"),
    "sha256": "19986616c3c2ceac4a13ab0ff79eb37b0fbde74360dbf85b54f3f4c0ddf0b930",
}
OBSERVATION = {
    "path": str(host.HOST_ROOT / "BLOCKED_20261213T111755646228Z.json"),
    "sha256": "8e1dc16d1d20889381625e440489d533672594aba01ac48b4c310753c27b504c",
}
RECEIPT_PATH = host.EVIDENCE / (host.NAME + "_CODEX_IDENTITY_26_1209_2770_0.json")
DERIVED_PATH = host.EVIDENCE / "gx1_direction_path_host_inventory_codex_26_1209_2770_0.py"
WINDOWS_IMAGE = str(PureWindowsPath(
    r"C:\Program Files\WindowsApps", f"OpenAI.Codex_{VERSION}_x64__2p2nqsd0c76g0",
    "app", "resources", PROCESS))



def _observed_image():
    blocked = host.read(OBSERVATION)
    inventory = blocked["observation"]
    unsealed = {key: value for key, value in inventory.items() if key != "contract_sha256"}
    inventory_digest = hashlib.sha256(json.dumps(
        unsealed, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    host.need(inventory["complete"] is True and inventory["contract_sha256"] == inventory_digest
              and inventory["source"] == inventory["source_bookend"] == ORIGINAL
              and blocked["boot"]["physical_windows_boot_id"] == 35
              and inventory["process_or_task_changes"] == inventory["reboot_dispatched"] == 0,
              "CODEX_SIGNED_VERSION_OBSERVATION")
    rows = [row for row in inventory["windows"]["processes"] if row["name"] == PROCESS]
    host.need(len(rows) == 1, "CODEX_EXACTLY_ONE_IMAGE_OBSERVED")
    row = rows[0]
    image = row["actual_image"]
    host.need(row["exe"] == image["image"]["path"] == WINDOWS_IMAGE
              and image["image"]["base"] == PROCESS and image["publisher"] == PUBLISHER
              and image["sha256"] == NEW_DIGEST and image["signer_thumbprint"] == SIGNER
              and image["signature_status"] == "Valid" and image["status"] == "OBSERVED_FILE"
              and row["service_names"] == [SERVICE] and row["identity_proven"] is True
              and row["session_id"] == 0 and row["cpu_time_delta_100ns"] == 0
              and row["children"] == [] and row["window"] is None
              and row["classification"] == "active_workload" and row["codex_service_candidate"] is False,
              "CODEX_EXACT_SIGNED_VERSION")
    return {"path": WINDOWS_IMAGE, "sha256": NEW_DIGEST, "publisher": PUBLISHER,
            "signature_status": image["signature_status"], "signer_thumbprint": SIGNER}


def _derived_bytes():
    original = host.typed(ORIGINAL)
    raw = original.read_bytes()
    host.need(hashlib.sha256(raw).hexdigest() == ORIGINAL["sha256"], "CODEX_COLLECTOR_ORIGINAL_SHA")
    # SELF is an exact runtime guard in the original, so it follows the derived
    # file. The signed image path and hash are the only classification inputs
    # changed. SCM, idle measurements, guest coverage and all other code stay.
    replacements = (
        (str(original).encode(), str(DERIVED_PATH).encode()),
        (OLD_VERSION.encode(), VERSION.encode()),
        (OLD_DIGEST.encode(), NEW_DIGEST.encode()),
    )
    for old, new in replacements:
        host.need(raw.count(old) == 1 and new not in raw, "CODEX_EXACT_COLLECTOR_REPLACEMENT")
        raw = raw.replace(old, new)
    compile(raw, str(DERIVED_PATH), "exec", dont_inherit=True)
    return raw


def _receipt(raw):
    return {
        "schema_version": "gx1_order_codex_identity_requalification_v1",
        "scope": host.NAME, "version": VERSION, "service": SERVICE, "process": PROCESS,
        "original_collector": ORIGINAL, "blocked_observation": OBSERVATION,
        "qualified_collector": {"path": str(DERIVED_PATH), "sha256": hashlib.sha256(raw).hexdigest()},
        "preparation_source": host.file_ref(Path(__file__).resolve()),
        "image": _observed_image(), "training_authority": False,
        "requires_fresh_complete_host_observation": True,
        "delta": ["collector_self_path", "Codex_service.image.path", "Codex_service.image.sha256"],
    }


def require_requalification(receipt_ref):
    """Recompute the expected derived collector and require its exact durable bytes."""
    raw = _derived_bytes()
    expected = _receipt(raw)
    host.need(host.read(receipt_ref, RECEIPT_PATH) == expected
              and host.file_ref(DERIVED_PATH) == expected["qualified_collector"],
              "CODEX_EXACT_REQUALIFICATION_RECEIPT")
    return expected


def prepare():
    """Publish immutable source and provenance without performing host operations."""
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes

    host.need(Path.cwd().resolve() == host.REPO
              and host.git("branch", "--show-current") == "work/gx1-current", "CODEX_REPO")
    policy = host.read(host.file_ref(host.POLICY), host.POLICY)
    work = policy["current_work"]
    node = work["direction_low_adverse_work"]
    host.need(all(policy.get(flag) is False for flag in host.FLAGS)
              and all(work.get(key) is None and node.get(key) is None
                      for key in ("active_plan", "active_stage")), "CODEX_IDLE_POLICY")
    raw = _derived_bytes()
    expected = _receipt(raw)
    if not DERIVED_PATH.exists():
        _publish_bytes(DERIVED_PATH, raw)
    host.need(host.file_ref(DERIVED_PATH) == expected["qualified_collector"], "CODEX_DERIVED_READBACK")
    if not RECEIPT_PATH.exists():
        host.publish(RECEIPT_PATH, expected)
    ref = host.file_ref(RECEIPT_PATH)
    require_requalification(ref)
    return ref
