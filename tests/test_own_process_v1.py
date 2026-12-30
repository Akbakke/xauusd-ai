"""Test files that must have a process of their own are run here, one by one, so the whole suite can be one command."""

import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

TESTS = Path(__file__).resolve().parent
ALONE = sorted(p.name for p in TESTS.glob("test_*.py") if "mark.without_" + "torch" in p.read_text())  # as tests/conftest.py skips them


def test_the_list_is_not_empty():
    assert "test_build_native_m5_ta_feature_cache_v1.py" in ALONE


@pytest.mark.parametrize("name", ALONE)
def test_alone(name, tmp_path):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(TESTS.parent)}
    run = subprocess.run([sys.executable, "-B", "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider", f"--basetemp={tmp_path / 'own'}", "-q", str(TESTS / name)], cwd=TESTS.parent, env=env, capture_output=True, text=True, timeout=600)
    last = run.stdout.strip().splitlines()[-1]
    assert run.returncode == 0 and re.search(r"\d+ passed", last) and "skipped" not in last, run.stdout[-3000:]
