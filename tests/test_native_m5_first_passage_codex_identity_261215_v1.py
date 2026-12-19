"""Only local identity evidence is read. No Windows or model operations."""

import pytest
from gx1.audit import native_m5_first_passage_codex_identity_261215_v1 as identity


def test_exact_delta():
    original = identity.parent.DERIVED_PATH.read_bytes()
    derived = identity._derived_bytes()
    edits = [
        (x, y)
        for x, y in zip(original.splitlines(), derived.splitlines(), strict=True)
        if x != y
    ]
    assert len(edits) == 3
    for (old, new), (a, b) in zip(
        edits,
        (
            (str(identity.parent.DERIVED_PATH), str(identity.DERIVED_PATH)),
            (identity.prior.VERSION, identity.VERSION),
            (identity.prior.NEW_DIGEST, identity.DIGEST),
        ),
        strict=True,
    ):
        assert old.replace(a.encode(), b.encode()) == new
    receipt = identity._receipt(derived)
    assert not receipt["training_authority"] and not receipt["reboot_authority"]
    assert receipt["requires_fresh_complete_host_observation"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("session_id", 1),
        ("children", [123]),
        ("window", {}),
        ("service_names", []),
        ("cpu_time_delta_100ns", 1),
        ("identity_proven", False),
        ("exe", "other"),
        ("sha256", "0" * 64),
        ("publisher", "other"),
        ("signature_status", "Invalid"),
        ("signer_thumbprint", "wrong"),
        ("name", "codex.exe"),
        ("duplicate", True),
    ],
)
def test_service_does_not_extend_to_active_or_unknown_image(key, value):
    windows = identity.host.read(identity.OBSERVATION)["observation"]["windows"]
    row = identity._service_image(windows)
    if key == "duplicate":
        windows["processes"].append(row.copy())
    else:
        target = row if key in row else row["actual_image"]
        assert key in target
        target[key] = value
    with pytest.raises(ValueError, match="PASSAGE_"):
        identity._service_image(windows)


def test_tampered_source_observation(monkeypatch):
    record = identity.host.read(identity.OBSERVATION)
    record["observation"]["complete"] = False
    monkeypatch.setattr(identity.host, "read", lambda _: record)
    with pytest.raises(ValueError, match="PASSAGE_ORIGINAL_OBSERVATION"):
        identity._verify_observation()
