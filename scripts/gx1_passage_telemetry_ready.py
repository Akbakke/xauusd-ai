#!/usr/bin/env python3
"""Initialize Windows memory performance counters before two signed probes.

No trainer launch, policy mutation, cached measurement, or change to any guard.
"""

from pathlib import Path
import subprocess
import time
import re

ROOT = Path(__file__).resolve().parents[1]


def probe():
    runner = (ROOT / "scripts/gx1_capped_run.sh").read_text()

    def setting(key):
        (value,) = re.findall(
            r"^TRAINER_HOST_TELEMETRY_" + key + r"=(.+)$", runner, re.MULTILINE
        )
        return value.strip("'")

    if setting("TIMEOUT_SECONDS") != "2":
        raise ValueError("unexpected guard timeout")
    args = [
        "bash",
        str(ROOT / "scripts/gx1_host_telemetry_bridge_query.sh"),
        *(setting(key) for key in ("URL", "CERT_PATH", "CERT_SHA256", "GPU_UUID")),
    ]
    start = time.monotonic()
    subprocess.run(
        [
            "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "$ErrorActionPreference='Stop'; $watch=[Diagnostics.Stopwatch]::StartNew(); "
            "$m=Get-CimInstance Win32_PerfRawData_PerfOS_Memory -ErrorAction Stop; "
            "if ($null -eq $m.AvailableBytes) {throw 'missing memory counter'}; "
            "Write-Output ('memory_counter_ms=' + $watch.ElapsedMilliseconds)",
        ],
        check=True,
        stdin=subprocess.DEVNULL,
        timeout=20,
    )
    print(
        f"memory_query_elapsed_ms={round((time.monotonic() - start) * 1000)}",
        flush=True,
    )
    for phase, timeout in [("normal1", 2), ("normal2", 2)]:
        start = time.monotonic()
        subprocess.run(
            [*args, str(timeout), "--host-resources"],
            check=True,
            stdout=subprocess.DEVNULL,
            timeout=timeout + 4,
        )
        print(
            f"{phase} verified elapsed_ms={round((time.monotonic() - start) * 1000)} request_limit_s={timeout}",
            flush=True,
        )


if __name__ == "__main__":
    probe()
