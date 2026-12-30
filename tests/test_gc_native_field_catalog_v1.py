"""Separate the pure layout/masks from explicit historical source inspection."""
from pathlib import Path
import subprocess
import sys


def _run_fresh(script):
    result = subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_legacy_registry_is_read_only_on_explicit_access_and_respects_override():
    _run_fresh(r'''
from gx1.features import gc_native_context_v1 as legacy
assert 'REGISTRY' not in vars(legacy)
calls = []
registry = {'fields': [], 'tables': {}}
def read():
    calls.append(True)
    return registry
legacy._read_registry = read
assert len(legacy.VALUE_FIELDS) == 1205
assert legacy.masking_pairs(['ret_1']) == ()
assert legacy.contract()['value_fields'] == list(legacy.VALUE_FIELDS)
assert calls == []
assert legacy.REGISTRY is registry
assert calls == [True]
override = {'fields': ['explicit override']}
legacy.REGISTRY = override
assert legacy._legacy_registry() is override
assert calls == [True]
''')
