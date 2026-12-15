"""Bind the measured Defender platform update to the unchanged host classifier."""

import ast
import hashlib
import json
from itertools import accumulate
from pathlib import Path

from gx1.audit import native_m5_aux0_codex_identity_261212_v1 as previous
from gx1.audit import native_m5_price_fact_order_host_v1 as host

VERSION = "4.18.26110.10-0"
PUBLISHER = "Microsoft Windows"
ORGANIZATION = "Microsoft Corporation"
SIGNER = "5B01FA2CA9C64F22D51B4A714D1C3C758DAAB07F"
TASK_PATH = "\\Microsoft\\Windows\\Windows Defender\\"
ACTION_PATH = fr"C:\ProgramData\Microsoft\Windows Defender\Platform\{VERSION}\MpCmdRun.exe"
ACTION_PATH_SHA = "8b36696d5d48c7a1692dd1d741b6c6a652ce132043e8bbb841a8075e0e06878f"
ACTION_SHA = "0763c6dcf576282126fca1e305361abe094a418cfd3e58fed050279b6db1e0a6"
PROCESS_ROLES = {
    "MsMpEng.exe": (["WinDefend"],
                   "8ec25d8059aaec9dbfaec956eca66a15446b4905a0727aacaca839184a5d4726",
                   "b9175c4f26b9d50215a466af7cad95a73f5c0d01638ba8b7bf312ca27323fd5b"),
    "MpDefenderCoreService.exe": (["MDCoreSvc"],
                                "2e633df844d4f31a74277556d25079fe17b5ad8efa3bd38085346089610aa2ce",
                                "84a90b6d8fd6cbc69ec77a84ec747bd175feea1b8c0fe476f0b051734c8a5ad6"),
    "DefenderAiPlatformHost.exe": ([],
                                  "7e87de3d6f2ace19c7adcc1171c1dd48680e18c9bcb3cb428c4e8df3315691da",
                                  "fb01b93ee0ccea0b8da5e48921bf9581c6a684cf93678e5b6e690533a661f822"),
    "NisSrv.exe": (["WdNisSvc"],
                  "923c3ebb83193ada0cdfce4844eb769ca5128b8b706443531d8a8e3f6138616f",
                  "5a1d8a2b8a9f4d43301b29e580855e3dd2ec13add0f564db92c0b067d1d2cc57"),
}
TASK_XML = {
    "Windows Defender Cache Maintenance": "12b7e962947b744d23e44f5c546403031ef7b56248c95bc3dff7d089a3e4c7c7",
    "Windows Defender Cleanup": "e178c8295cf3ef939752e32293d287716a4cbed94e42aeb4b8859e91b0e53222",
    "Windows Defender Scheduled Scan": "8d2843e6752ff9f682052699cef45b2a48573fd60f421b06ee75206ed4725151",
    "Windows Defender Verification": "d3e516ca1a2667e2cd98cc930aa6ed60b131816d5fe6b0f833e136ee7ad06df2",
}
PARENT_REQUALIFICATION = {
    "path": str(previous.RECEIPT_PATH),
    "sha256": "35cdc77885d5aceba69d1f6458c201e3b859a783e7f7be234336eed0a0debd6a",
}
ORIGINAL = {
    "path": str(previous.DERIVED_PATH),
    "sha256": "98bb1f57f67c18081fe505dce854fcc0aeaffb74637ac2088531c594e916bd35",
}
BLOCKED_FIT = "M5_PRICE_FACT_AUX0_SIDE_READOUT_FIT_20261215_002"
BLOCKED_SCOPE = {
    "path": str(host.EVIDENCE / f"{BLOCKED_FIT}_HOST_SCOPE.json"),
    "sha256": "8bc658267b88b70097150fafe392f4f2a18bee0e0b09c0a4d62c79aeb78e6fe8",
}
BOOT_ROOT = host.EVIDENCE / f"{BLOCKED_FIT}_PHYSICAL_REBOOT"
OBSERVATION = {
    "path": str(BOOT_ROOT / "BLOCKED_20261215T164608628329Z.json"),
    "sha256": "adf213fc27565f590138bdba5269752788fbac5ac17ebe363366abc5220cf755",
}
QUEUE_PROOF = {
    "path": str(host.EVIDENCE / "AUX0_DEFENDER_261110_QUEUE_PROOF_20261215_001.json"),
    "sha256": "9d838d2ae712e21237b8581e09867b803317d6088665140a186deab1dbb283d6",
}
RECEIPT_PATH = host.EVIDENCE / "AUX0_DEFENDER_IDENTITY_4_18_26110_10_0.json"
DERIVED_PATH = host.EVIDENCE / "gx1_direction_path_host_inventory_codex_26_1212_2500_0_defender_4_18_26110_10_0.py"


def _require_image(image, path_sha, sha):
    host.need(
        image["status"] == "OBSERVED_FILE" and image["signature_status"] == "Valid"
        and image["publisher"] == PUBLISHER and image["subject_organization"] == ORGANIZATION
        and image["signer_thumbprint"] == SIGNER
        and image["image"]["path_sha256"] == path_sha and image["sha256"] == sha,
        "AUX0_DEFENDER_EXACT_SIGNED_IMAGE",
    )


def _one_named(rows, name, *, path=None):
    hits = [row for row in rows if row["name"] == name and (path is None or row["path"] == path)]
    host.need(len(hits) == 1, "AUX0_DEFENDER_ONE_EXACT_ROLE")
    return hits[0]


def _observed_roles(bindings):
    blocked = host.read(OBSERVATION)
    scope = host.read(BLOCKED_SCOPE)
    inventory = blocked["observation"]
    windows = inventory["windows"]
    unsealed = {key: value for key, value in inventory.items() if key != "contract_sha256"}
    digest = hashlib.sha256(json.dumps(
        unsealed, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    host.need(
        blocked["scope"] == BLOCKED_SCOPE and scope["name"] == BLOCKED_FIT
        and scope["collector"] == ORIGINAL and scope["codex_requalification"] == PARENT_REQUALIFICATION
        and inventory["complete"] is True and inventory["contract_sha256"] == digest
        and inventory["source"] == inventory["source_bookend"] == ORIGINAL
        and windows["is_administrator"] is True and not windows["errors"]
        and blocked["boot"]["physical_windows_boot_id"] == windows["physical_windows_boot_id"] == 63
        and inventory["process_or_task_changes"] == inventory["reboot_dispatched"] == 0,
        "AUX0_DEFENDER_EXACT_SIGNED_OBSERVATION",
    )

    processes = {name: _one_named(windows["processes"], name) for name in PROCESS_ROLES}
    core = processes["MpDefenderCoreService.exe"]
    child = processes["DefenderAiPlatformHost.exe"]
    host.need(child["ppid"] == core["pid"] and core["children"] == [child["pid"]],
              "AUX0_DEFENDER_EXACT_MDCORE_AI_LINEAGE")
    for name, (services, path_sha, sha) in PROCESS_ROLES.items():
        row = processes[name]
        role = _one_named(bindings["process_roles"], name)
        _require_image(row["actual_image"], path_sha, sha)
        host.need(
            role["service_names"] == row["service_names"] == services
            and role["path"] is None and role["publisher"] == "Microsoft Windows Publisher"
            and role["subject_organization"] == ORGANIZATION
            and row["identity_proven"] is True and row["session_id"] == 0
            and row["cpu_time_delta_100ns"] == 0 and row["window"] is None
            and row["children"] == (core["children"] if row is core else [])
            and row["classification"] == "unknown" and row["measured_role"]["matched"] is False,
            "AUX0_DEFENDER_EXACT_IDLE_PROCESS_ROLE",
        )

    queue = host.read(QUEUE_PROOF)
    safety = queue["safety"]
    host.need(
        queue["input"] == OBSERVATION and queue["boot"] == blocked["boot"]
        and queue["status"] == "PASS_FOUR_QUEUED_TASKS_NO_RUNNING_INSTANCES"
        and queue["TEST_authorized"] is queue["windows_tasks_modified"] is False
        and safety["method"] == "elevated_Task_Scheduler_COM_GetInstances_and_GetRunningTasks_including_hidden"
        and host.utc(inventory["completed_utc"]) <= host.utc(safety["observed_utc"]) <= host.utc(queue["observed_utc"])
        and len(safety["tasks"]) == len(TASK_XML),
        "AUX0_DEFENDER_EXACT_QUEUE_PROOF",
    )
    tasks = {}
    for name, xml in TASK_XML.items():
        row = _one_named(windows["scheduled_tasks"], name, path=TASK_PATH)
        measured = _one_named(safety["tasks"], name, path=TASK_PATH)
        role = _one_named(bindings["queued_tasks"], name, path=TASK_PATH)
        host.need(
            row["xml_sha256"] == measured["xml_sha256"] == xml
            and row["state"] == measured["state"] == "Queued"
            and row["identity_proven"] is row["enabled"] is True and row["project_reference"] is False
            and row["running_instances"] == [] and row["measured_role"]["qualified"] is False
            and measured["registered_path"] == TASK_PATH + name and measured["registered_state"] == 2
            and type(measured["instances"]) is type(measured["running_including_hidden"]) is int
            and measured["instances"] == measured["running_including_hidden"] == 0
            and len(row["actions"]) == len(row["action_proofs"]) == len(role["actions"]) == 1,
            "AUX0_DEFENDER_EXACT_IDLE_QUEUED_TASK",
        )
        action, proof, original = row["actions"][0], row["action_proofs"][0], role["actions"][0]
        _require_image(proof["execute"]["file"], ACTION_PATH_SHA, ACTION_SHA)
        host.need(
            proof["kind"] == original["kind"] == "Exec"
            and action["execute_path"] == ACTION_PATH and action["execute_sha256"] == ACTION_PATH_SHA
            and action["arguments_sha256"] == proof["arguments_sha256"] == original["arguments_sha256"]
            and original["file"]["path"] is None and original["file"]["subject_organization"] == ORGANIZATION
            and original["file"]["publisher"] == "Microsoft Windows Publisher",
            "AUX0_DEFENDER_EXACT_QUEUED_ACTION",
        )
        tasks[name] = {"xml_sha256": xml, "arguments_sha256": action["arguments_sha256"]}
    return tasks


def _fields(node):
    return {key.value: value for key, value in zip(node.keys, node.values, strict=True)}


def _find_role(nodes, name):
    matches = [_fields(node) for node in nodes.elts if _fields(node)["name"].value == name]
    host.need(len(matches) == 1, "AUX0_DEFENDER_ONE_BOUND_ROLE")
    return matches[0]


def _literal_changes(tree):
    assignments = {node.targets[0].id: node.value for node in tree.body
                   if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name)}
    self_path, = assignments["SELF"].args
    host.need(self_path.value == ORIGINAL["path"], "AUX0_DEFENDER_EXACT_SELF")
    bindings = assignments["WINDOWS_BINDINGS"]
    tasks = _observed_roles(ast.literal_eval(bindings))
    fields = _fields(bindings)
    changes = [(self_path, str(DERIVED_PATH))]
    for name, (_, path_sha, sha) in PROCESS_ROLES.items():
        role = _find_role(fields["process_roles"], name)
        changes.extend(((role["path_sha256"], path_sha), (role["sha256"], sha),
                        (role["publisher"], PUBLISHER)))
    for name, xml in TASK_XML.items():
        role = _find_role(fields["queued_tasks"], name)
        action, = role["actions"].elts
        file = _fields(_fields(action)["file"])
        changes.extend(((role["xml_sha256"], xml), (file["path_sha256"], ACTION_PATH_SHA),
                        (file["sha256"], ACTION_SHA), (file["publisher"], PUBLISHER)))
    host.need(len(changes) == 29, "AUX0_DEFENDER_EXACT_LITERAL_COUNT")
    return changes, tasks


def _derived():
    parent = previous.require_requalification(PARENT_REQUALIFICATION)
    host.need(parent["qualified_collector"] == ORIGINAL, "AUX0_DEFENDER_EXACT_PREVIOUS_COLLECTOR")
    original = host.typed(ORIGINAL).read_bytes()
    host.need(hashlib.sha256(original).hexdigest() == ORIGINAL["sha256"], "AUX0_DEFENDER_PREVIOUS_COLLECTOR_SHA")
    tree = ast.parse(original)
    changes, tasks = _literal_changes(tree)
    offsets = [0, *accumulate(map(len, original.splitlines(keepends=True)))]
    spans = []
    for node, new in changes:
        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        host.need(type(node.value) is str and node.value != new
                  and ast.literal_eval(original[start:end].decode()) == node.value, "AUX0_DEFENDER_EXACT_LITERAL")
        spans.append((start, end, repr(new).encode()))
        node.value = new
    parts = []
    end = 0
    for start, stop, value in sorted(spans):
        host.need(end <= start < stop, "AUX0_DEFENDER_DISJOINT_LITERAL_SPANS")
        parts.extend((original[end:start], value))
        end = stop
    raw = b"".join([*parts, original[end:]])
    host.need(ast.dump(ast.parse(raw)) == ast.dump(tree), "AUX0_DEFENDER_EXACT_COLLECTOR_AST_DELTA")
    compile(raw, str(DERIVED_PATH), "exec", dont_inherit=True)
    return raw, tasks


def _receipt(raw, tasks):
    action = {"path": ACTION_PATH, "path_sha256": ACTION_PATH_SHA, "sha256": ACTION_SHA}
    return {
        "schema_version": "gx1_aux0_defender_identity_requalification_v1",
        "scope": BLOCKED_FIT, "version": VERSION, "publisher": PUBLISHER, "subject_organization": ORGANIZATION,
        "signature_status": "Valid", "signer_thumbprint": SIGNER,
        "parent_requalification": PARENT_REQUALIFICATION, "blocked_host_scope": BLOCKED_SCOPE,
        "original_collector": ORIGINAL, "blocked_observation": OBSERVATION, "queue_proof": QUEUE_PROOF,
        "qualified_collector": {"path": str(DERIVED_PATH), "sha256": hashlib.sha256(raw).hexdigest()},
        "preparation_source": host.file_ref(Path(__file__).resolve()),
        "process_roles": {name: {"service_names": services, "path_sha256": path_sha, "sha256": sha}
                          for name, (services, path_sha, sha) in PROCESS_ROLES.items()},
        "queued_tasks": {"path": TASK_PATH, "action": action, "registrations": tasks},
        "training_authority": False, "requires_fresh_complete_host_observation": True,
    }


def require_requalification(receipt_ref):
    """Verify the exact published Defender identity evidence and collector bytes."""
    expected = _receipt(*_derived())
    host.need(
        host.read(receipt_ref, RECEIPT_PATH) == expected
        and host.file_ref(DERIVED_PATH) == expected["qualified_collector"],
        "AUX0_DEFENDER_EXACT_REQUALIFICATION_RECEIPT",
    )
    return expected


def prepare():
    """Publish immutable identity evidence without touching Windows or its tasks."""
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes

    host.need(Path.cwd().resolve() == host.REPO
              and host.git("branch", "--show-current") == "work/gx1-current", "AUX0_DEFENDER_REPO")
    policy = host.read(host.file_ref(host.POLICY), host.POLICY)
    work = policy["current_work"]
    node = work["direction_low_adverse_work"]
    key = BLOCKED_FIT.lower()
    lane = node[key]
    host.need(
        all(policy.get(flag) is False for flag in host.FLAGS)
        and all(state.get(key) is None for state in (work, node) for key in ("active_plan", "active_stage"))
        and lane == policy[key] and lane["state"] == "HOST_DEFENDER_IDENTITY_BLOCKED_BEFORE_DISPATCH"
        and lane["host_scope"] == BLOCKED_SCOPE and lane["latest_host_blocker"] == OBSERVATION
        and lane["plan"] is None and lane["remaining_invocations"] == 0
        and all(lane[key] is False for key in ("execution_authorized", "reboot_dispatched", "TEST_authorized",
                                              "training_authorized", "research_fit_authorized"))
        and not any(path.exists() or path.is_symlink()
                    for path in (BOOT_ROOT / "INTENT.json", BOOT_ROOT / "DISPATCH.json")),
        "AUX0_DEFENDER_CLOSED_UNCLAIMED_FIT_POLICY",
    )
    raw, tasks = _derived()
    expected = _receipt(raw, tasks)
    if not DERIVED_PATH.exists():
        _publish_bytes(DERIVED_PATH, raw)
    host.need(host.file_ref(DERIVED_PATH) == expected["qualified_collector"], "AUX0_DEFENDER_DERIVED_READBACK")
    if not RECEIPT_PATH.exists():
        host.publish(RECEIPT_PATH, expected)
    ref = host.file_ref(RECEIPT_PATH)
    require_requalification(ref)
    return ref
