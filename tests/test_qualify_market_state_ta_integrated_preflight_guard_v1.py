import builtins
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from gx1.audit import qualify_market_state_ta_integrated_preflight_v1 as legacy

ERROR = 'TA_INTEGRATED_PREFLIGHT_CONSUMED_HISTORICAL_CLI'


def test_consumed_main_refuses_with_closed_flags_and_missing_output(monkeypatch, tmp_path):
    closed = {k: False for k in ('training_enabled', 'native_training_enabled',
        'native_launch_authorized', 'full_epoch_training_allowed', 'full_val_allowed',
        'exit_training_and_evaluation_this_wave')}
    (tmp_path / 'NEXT_RUN_POLICY.json').write_text(json.dumps(closed))
    output = tmp_path / 'never_created'
    assert not output.exists()
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError('consumed CLI reached imports, source, or output work')

    monkeypatch.setattr(legacy, 'REPO', tmp_path)
    monkeypatch.setattr(legacy, 'ROOT', output)
    with pytest.raises(RuntimeError, match=ERROR):
        with monkeypatch.context() as guard:
            guard.setattr(Path, 'open', forbidden)
            guard.setattr(Path, 'mkdir', forbidden)
            guard.setattr(legacy, 'head_and_clean', forbidden)
            guard.setattr(legacy, 'read', forbidden)
            guard.setattr(builtins, '__import__', forbidden)
            legacy.main()
    assert calls == []
    assert not output.exists()
    assert list(tmp_path.iterdir()) == [tmp_path / 'NEXT_RUN_POLICY.json']


def test_real_module_cli_refuses_before_torch_or_candidate_imports():
    code = '\n'.join([
        'import builtins, runpy',
        'original = builtins.__import__',
        'def guarded(name, *args, **kwargs):',
        '    if name == "torch" or name.startswith(("gx1.contracts.", "gx1.models.")):',
        '        raise AssertionError("FORBIDDEN_MODEL_OR_SOURCE_IMPORT:" + name)',
        '    return original(name, *args, **kwargs)',
        'builtins.__import__ = guarded',
        'runpy.run_module("gx1.audit.qualify_market_state_ta_integrated_preflight_v1", run_name="__main__")',
    ])
    result = subprocess.run([sys.executable, '-c', code], text=True,
        capture_output=True, cwd=Path(__file__).resolve().parents[1])
    assert result.returncode != 0
    assert ERROR in result.stderr
    assert 'FORBIDDEN_MODEL_OR_SOURCE_IMPORT:' not in result.stderr
    assert result.stdout == ''


def test_importable_hash_and_bound_read_helpers_preserved(tmp_path):
    path = tmp_path / 'small.json'
    path.write_text('{"retained": true}\n')
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert legacy.sha(path) == expected
    assert legacy.read({'path': str(path), 'sha256': expected}) == {'retained': True}
    with pytest.raises(RuntimeError, match='SOURCE_REF'):
        legacy.read({'path': str(path), 'sha256': '0' * 64})
