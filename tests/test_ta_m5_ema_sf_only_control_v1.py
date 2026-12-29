"""Exact one-use EMA S/F-control launch boundaries."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path



REPO = Path('/home/andre2/src/GX1_CURRENT')
MODULE = 'gx1.audit.run_ta_m5_ema_sf_only_control_v1'
OUTPUT = '/home/andre2/GX1_RUNS/TA_M5_EMA_SF_ONLY_CONTROL_20261118_001'


def test_capped_route_accepts_only_bound_plan_and_preflight(tmp_path):
    script = (REPO / 'scripts/gx1_capped_run.sh').read_text()
    begin = script.index('matches_bound_ta_m5_ema_sf_only_control() {')
    end = script.index('\n}', begin) + 2
    function = script[begin:end]
    repo = tmp_path / 'repo'
    plan = repo / 'configs/research/TA_M5_EMA_SF_ONLY_CONTROL_20261118_001.json'
    plan.parent.mkdir(parents=True)
    plan.write_text('{"scope":"route-fixture"}\n')
    python = str(tmp_path / 'trainer-python')
    shell = (f'REPO_ROOT={repo}\nCANONICAL_TRAINER_PYTHON={python}\n'
             f'TA_M5_EMA_SF_ONLY_CONTROL_TRAINER_MODULE={MODULE}\n'
             + function + '\n' + 'matches_bound_ta_m5_ema_sf_only_control "$@"')
    digest = hashlib.sha256(plan.read_bytes()).hexdigest()

    def matches(*, sha=digest, out=OUTPUT, module=MODULE, device='cuda', extra=()):
        args = [python, '-m', module, '--plan', str(plan), '--plan-sha256', sha,
                '--device', device, '--out-dir', out, *extra]
        return subprocess.run(['bash', '-c', shell, 'bash', *args],
                              capture_output=True).returncode == 0

    assert matches()
    assert matches(extra=('--preflight',))
    assert not matches(sha='0' * 64)
    assert not matches(out=OUTPUT + '_OTHER')
    assert not matches(module=MODULE + '_OTHER')
    assert not matches(device='cpu')
    assert not matches(extra=('--unexpected',))
    real = tmp_path / 'real-plan.json'
    plan.replace(real)
    plan.symlink_to(real)
    assert not matches()


def test_capped_route_retains_guard_and_single_fit_cap():
    script = (REPO / 'scripts/gx1_capped_run.sh').read_text()
    begin = script.index('  if [[ "${3:-}" == "$TA_M5_EMA_SF_ONLY_CONTROL_TRAINER_MODULE" ]]; then')
    end = script.index('\n  fi', begin) + 5
    branch = script[begin:end]
    assert 'matches_bound_ta_m5_ema_sf_only_control "$@"' in branch
    assert 'TRAINER_MAX_WALL_SECONDS=10800' in branch
    assert 'TRAINER_MODEL_MAX_WALL_SECONDS=10800' in branch
    assert 'TRAINER_GPU_MAX_POWER_LIMIT_W=300' in branch
    assert 'TRAINER_GPU_MAX_POWER_DRAW_W=310' in branch
    assert 'TRAINER_GPU_MAX_CORE_TEMP_C=85' in branch
    assert f'TRAINER_OUT_BUNDLE_DIR={OUTPUT}' in branch
