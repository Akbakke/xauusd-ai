import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import ModuleType

import pytest

from gx1.contracts import gx1_capped_execution_v1 as guard
import gx1.audit as audit_package

REPO = Path(__file__).resolve().parents[1]
MODULE = 'gx1.audit.native_future_state_m5_side_mean_full_resume_v1'
PREFIX = guard._V3_M5_TECHNICAL_ONLY_FULL_RESUME_PREFIX
PATH_FLAG = guard._V3_M5_TECHNICAL_ONLY_FULL_RESUME_PATH_FLAG
SHA_FLAG = guard._V3_M5_TECHNICAL_ONLY_FULL_RESUME_SHA_FLAG
SHA = 'a' * 64
NAMES = {role: 'NATIVE_V3_M5_TECHNICAL_ONLY_RECOVERY_' + role.upper() + '_20261129_001'
    for role in ('reference', 'interrupted', 'cold')}
NAMES['main_resume'] = 'NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_20261130_001'


def fixture(monkeypatch, role='cold', preflight=False):
    name = NAMES[role]
    path = str(REPO / 'configs/research' / (name + '.json'))
    root = '/home/andre2/GX1_RUNS/' + name
    bound = {'plan': {'path': path, 'sha256': SHA}, 'plan_value': {'run_id': name,
        'role': role, 'lane': role, 'output_root': root, 'input_scope': 'native_XAU_technical_only'},
        'output_root': root, 'preflight': preflight, 'role': role}
    events = []
    owner = ModuleType(MODULE)
    def inspect(*, plan_path, plan_sha256, admitted=False):
        events.append(('metadata', plan_path, plan_sha256, admitted))
        return bound
    owner.require_current_ta_full_resume_metadata = inspect
    monkeypatch.setitem(sys.modules, MODULE, owner)
    monkeypatch.setattr(audit_package, MODULE.rsplit('.', 1)[1], owner, raising=False)
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(sys, 'executable', str(REPO / '.venv/bin/python'))
    argv = [str(REPO / 'gx1/audit/native_future_state_m5_side_mean_full_resume_v1.py'),
        PATH_FLAG, path, SHA_FLAG, SHA] + (['--preflight'] if preflight else [])
    monkeypatch.setattr(sys, 'argv', argv)
    for key in list(os.environ):
        if key.startswith(('GX1_NATIVE_', 'GX1_TRAINER_', 'GX1_POWER_BENCHMARK_')):
            monkeypatch.delenv(key)
    env = {PREFIX: 'true', PREFIX + '_PLAN_JSON': path, PREFIX + '_PLAN_SHA256': SHA,
        PREFIX + '_ROLE': role, 'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    main = role == 'main_resume'
    fields = {'MAX_WALL_SECONDS': 12000 if main else 1800, 'MODEL_MAX_WALL_SECONDS': 11970 if main else 1770,
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250,
        'GPU_MAX_POWER_DRAW_W': 250, 'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80,
        'GPU_MAX_MEMORY_USED_MIB': 12288, 'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80,
        'CPU_MAX_PACKAGE_POWER_W': 125, 'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592,
        'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    env.update({'GX1_TRAINER_' + key: str(value) for key, value in fields.items()})
    for key, value in env.items(): monkeypatch.setenv(key, value)
    monkeypatch.setattr(guard, 'require_guarded_cuda_trainer_execution',
        lambda: events.append(('kernel',)) or {'kernel_cgroup_verified': True})
    return bound, events, owner


@pytest.mark.parametrize('role', list(NAMES))
@pytest.mark.parametrize('preflight', [False, True])
def test_exact_role_and_cli_delegate_metadata_before_kernel_without_nn(monkeypatch, role, preflight):
    bound, events, _ = fixture(monkeypatch, role, preflight)
    proof = guard.require_native_v3_m5_side_mean_full_resume_execution(plan_sha256=SHA)
    assert events == [('metadata', bound['plan']['path'], SHA, not preflight), ('kernel',)]
    assert proof['plan'] == bound['plan'] and proof['output_root'] == bound['output_root']
    assert proof['training_authority_granted'] is (not preflight)
    assert proof['main_fit_authority_granted'] is (not preflight and role == 'main_resume')
    assert proof['preflight'] is preflight and proof['metadata_owner_verified_before_NN'] is True


@pytest.mark.parametrize('bad', ['extra', 'abbreviated', 'wrong_module', 'python', 'relative_path',
    'wrong_hash', 'role', 'lane', 'output', 'scope', 'preflight', 'plan_binding'])
def test_cli_or_metadata_mismatch_never_reaches_kernel_or_neural_work(monkeypatch, bad):
    bound, events, _ = fixture(monkeypatch)
    if bad == 'extra': sys.argv.append('--resume')
    elif bad == 'abbreviated': sys.argv[1] = '--v3-m5-technical-only-full-resume-plan'
    elif bad == 'wrong_module': sys.argv[0] = str(REPO / 'gx1/audit/native_future_state_m5_side_mean_full_run_v1.py')
    elif bad == 'python': monkeypatch.setattr(sys, 'executable', '/usr/bin/python')
    elif bad == 'relative_path': sys.argv[2] = 'configs/research/' + Path(sys.argv[2]).name
    elif bad == 'wrong_hash': sys.argv[4] = 'b' * 64
    elif bad == 'role': bound['role'] = 'reference'
    elif bad == 'lane': bound['plan_value']['lane'] = 'main_resume'
    elif bad == 'output': bound['output_root'] += '_other'
    elif bad == 'scope': bound['plan_value']['input_scope'] = 'legacy_macro'
    elif bad == 'preflight': bound['preflight'] = True
    elif bad == 'plan_binding': bound['plan']['sha256'] = 'c' * 64
    with pytest.raises(RuntimeError, match='TA_FULL_RESUME_'):
        guard.require_native_v3_m5_side_mean_full_resume_execution(plan_sha256=SHA)
    assert ('kernel',) not in events


@pytest.mark.parametrize('key,value', [
    (PREFIX + '_ROLE', 'reference'), (PREFIX + '_PLAN_JSON', '/tmp/other.json'),
    (PREFIX + '_PLAN_SHA256', 'b' * 64), (PREFIX + '_EXTRA', 'true'),
    ('GX1_NATIVE_TA_PERFORMANCE', 'true'), ('GX1_POWER_BENCHMARK_SCOPE_JSON', '/tmp/scope.json'),
    ('GX1_TRAINER_MAX_WALL_SECONDS', '12000'), ('GX1_TRAINER_MODEL_MAX_WALL_SECONDS', '1800'),
    ('GX1_TRAINER_GPU_MAX_POWER_DRAW_W', '260'), ('GX1_TRAINER_GPU_MAX_POWER_LIMIT_W', '300'),
    ('GX1_TRAINER_GPU_MAX_CORE_TEMP_C', '80'), ('GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C', '81'),
    ('GX1_TRAINER_GPU_MAX_MEMORY_USED_MIB', '16384'), ('GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES', '1'),
])
def test_protected_environment_drift_fails_before_kernel(monkeypatch, key, value):
    _, events, _ = fixture(monkeypatch)
    monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match='TA_FULL_RESUME_'):
        guard.require_native_v3_m5_side_mean_full_resume_execution(plan_sha256=SHA)
    assert ('kernel',) not in events


def test_metadata_owner_refusal_precedes_resources_and_no_fallback(monkeypatch):
    _, events, owner = fixture(monkeypatch)
    def refuse(**kwargs):
        events.append(('parent_or_snapshot_refusal',))
        raise RuntimeError('PARENT_ALIVE_OR_NO_ADMISSION')
    owner.require_current_ta_full_resume_metadata = refuse
    with pytest.raises(RuntimeError, match='PARENT_ALIVE_OR_NO_ADMISSION'):
        guard.require_native_v3_m5_side_mean_full_resume_execution(plan_sha256=SHA)
    assert events == [('parent_or_snapshot_refusal',)]


@pytest.mark.parametrize('role', list(NAMES))
def test_shell_exact_path_sha_and_role_resources(tmp_path, role):
    repo = tmp_path / 'repo'
    plan = repo / 'configs/research' / (NAMES[role] + '.json')
    plan.parent.mkdir(parents=True)
    plan.write_text('{"synthetic":true}\n')
    digest = hashlib.sha256(plan.read_bytes()).hexdigest()
    runs = tmp_path / 'runs'; runs.mkdir()
    state, functions, dispatch, _ = [item[1] for item in guard._V3_M5_TECHNICAL_ONLY_FULL_RESUME_SHELL_ADDITIONS]
    functions = functions.replace('/home/andre2/GX1_RUNS', str(runs))
    values = {'REPO_ROOT': str(repo), 'CANONICAL_TRAINER_PYTHON': str(repo / '.venv/bin/python'),
        'JOB_CLASS': 'trainer', 'MEM': '20G', 'SWAP': '512M', 'ATTENDED_SMOKE': 'false',
        'CUDA_PRODUCER_GUARD': 'false', 'POWER_BENCHMARK_SCOPE_JSON': '', 'POWER_BENCHMARK_SCOPE_SHA256': ''}
    script = 'set -eu\n' + ''.join(key + '=' + shlex.quote(value) + '\n' for key, value in values.items())
    script += state + functions + 'validate_target_command(){\n' + dispatch + 'return 88\n}\n'
    args = [values['CANONICAL_TRAINER_PYTHON'], '-m', MODULE, PATH_FLAG, str(plan), SHA_FLAG, digest]
    def run(argv):
        body = 'validate_target_command ' + ' '.join(map(shlex.quote, argv))
        body += '\nprintf "%s,%s,%s,%s,%s,%s,%s\\n" "$NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME_ROLE" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_MEMORY_USED_MIB" "$TRAINER_GPU_MAX_CORE_TEMP_C" "$TRAINER_GPU_MAX_MEMORY_TEMP_C"\n'
        return subprocess.run(['bash', '-c', script + body], cwd=repo, text=True, capture_output=True)
    for argv in (args, args + ['--preflight']):
        result = run(argv)
        assert result.returncode == 0, result.stderr
        seconds = '12000,11970' if role == 'main_resume' else '1800,1770'
        assert result.stdout.strip() == role + ',' + seconds + ',250,12288,75,80'
    for argv in (args + ['--resume'], ['python', *args[1:]], args[:-1] + ['f' * 64],
            args[:3] + [PATH_FLAG + '=' + str(plan), SHA_FLAG, digest],
            args[:4] + [str(plan.parent / '..' / 'research' / plan.name), *args[5:]]):
        result = run(argv)
        assert result.returncode != 0, result.stdout
    original = plan.read_bytes(); plan.unlink(); outside = tmp_path / 'outside.json'; outside.write_bytes(original); plan.symlink_to(outside)
    assert run(args).returncode != 0


def predecessor_hashes():
    design = json.loads(Path(guard._V3_M5_TECHNICAL_ONLY_FULL_RESUME_DESIGN['path']).read_text())
    return {name: design['source_before'][name]['sha256'] for name in
        ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')}


def test_guard_and_shell_revert_to_exact_frozen_pre_recovery_bytes():
    proof = guard.native_v3_m5_side_mean_full_resume_guard_source_bridge(predecessor_hashes())
    assert proof['old_guard_routes_preserved'] is True and proof['new_resume_requires_exact_admission'] is True
    assert len(proof['owners']) == 2


@pytest.mark.parametrize('mutation', ['producer_hash', 'old_resource', 'new_resource'])
def test_source_bridge_rejects_unapproved_predecessor_or_new_resource_change(monkeypatch, mutation):
    hashes = predecessor_hashes()
    if mutation == 'producer_hash':
        hashes['gx1/contracts/gx1_capped_execution_v1.py'] = '0' * 64
    else:
        original = Path.read_text
        def changed(path, *args, **kwargs):
            value = original(path, *args, **kwargs)
            if mutation == 'old_resource' and path == REPO / 'gx1/contracts/gx1_capped_execution_v1.py':
                value = value.replace('_MAX_MEMORY_BYTES = 20 * 1024**3', '_MAX_MEMORY_BYTES = 21 * 1024**3', 1)
            if mutation == 'new_resource' and path == REPO / 'scripts/gx1_capped_run.sh':
                fragment = guard._V3_M5_TECHNICAL_ONLY_FULL_RESUME_SHELL_ADDITIONS[1][1]
                value = value.replace(fragment, fragment.replace('TRAINER_GPU_MAX_POWER_DRAW_W=250', 'TRAINER_GPU_MAX_POWER_DRAW_W=260'), 1)
            return value
        monkeypatch.setattr(Path, 'read_text', changed)
    with pytest.raises(RuntimeError, match='TA_FULL_RESUME_'):
        guard.native_v3_m5_side_mean_full_resume_guard_source_bridge(hashes)
