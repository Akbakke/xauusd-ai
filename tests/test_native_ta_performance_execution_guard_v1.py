import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from gx1.contracts import gx1_capped_execution_v1 as guard
from gx1.contracts import local_power_benchmark_v1 as power_owner
from gx1.audit import measure_native_future_state_throughput_v1 as run

REPO = Path(__file__).resolve().parents[1]
SHA = 'a' * 64
GPU = 'GPU-8c6ac5f1-4254-6cec-9780-44b019cafd29'


def bound(power=200, preflight=True):
    name = 'NATIVE_V3_M5_TECHNICAL_ONLY_PERF_%dW_20261129_004' % power
    return {'plan': {'path': str(REPO / 'configs/research' / (name + '.json')), 'sha256': SHA},
        'plan_value': {'power_w': power, 'protocol': guard._TA_PERFORMANCE_PROTOCOL},
        'output_root': '/home/andre2/GX1_RUNS/' + name, 'preflight': preflight,
        'power_scope': {'path': '/tmp/exact-native-ta-scope/scope.json', 'sha256': 'b' * 64}}


@pytest.mark.parametrize('power,preflight', [(200, True), (250, True), (200, False), (250, False)])
def test_exact_cli_delegates_canonical_metadata_without_model(monkeypatch, power, preflight):
    value = bound(power, preflight)
    calls = []
    def inspect(digest, *, admitted):
        calls.append((digest, admitted))
        return value
    monkeypatch.setattr(run, 'current_ta_performance_inspect', inspect, raising=False)
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(sys, 'executable', str(REPO / '.venv/bin/python'))
    monkeypatch.setattr(sys, 'argv', [str(REPO / 'gx1/audit/measure_native_future_state_throughput_v1.py'),
        guard._TA_PERFORMANCE_FLAG, SHA] + (['--preflight'] if preflight else []))
    assert guard._native_ta_performance_bound_plan(SHA) is value
    assert calls == [(SHA, not preflight)]
    sys.argv.append('--unexpected')
    with pytest.raises(RuntimeError, match='TA_PERFORMANCE_EXACT_ARGV'):
        guard._native_ta_performance_bound_plan(SHA)
    assert len(calls) == 1


def resource_environment(monkeypatch, value):
    for key in list(os.environ):
        if key.startswith('GX1_NATIVE_'):
            monkeypatch.delenv(key)
    expected = {'GX1_NATIVE_TA_PERFORMANCE': 'true',
        'GX1_NATIVE_TA_PERFORMANCE_PLAN_SHA256': SHA,
        'GX1_NATIVE_TA_PERFORMANCE_POWER_W': str(value['plan_value']['power_w']),
        'GX1_POWER_BENCHMARK_SCOPE_JSON': value['power_scope']['path'],
        'GX1_POWER_BENCHMARK_SCOPE_SHA256': value['power_scope']['sha256']}
    fields = {'MAX_WALL_SECONDS': 1800, 'MODEL_MAX_WALL_SECONDS': 1770, 'ATTENDED_STAGE_REQUIRED': 'false',
        'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    expected.update({'GX1_TRAINER_' + k: str(v) for k, v in fields.items()})
    for key, value in expected.items():
        monkeypatch.setenv(key, value)


@pytest.mark.parametrize('power', [200, 250])
def test_both_arms_keep_250w_safety_ceiling_and_kernel_guard(monkeypatch, power):
    value = bound(power)
    resource_environment(monkeypatch, value)
    proof = {'kernel_cgroup_verified': True}
    monkeypatch.setattr(guard, 'require_guarded_cuda_trainer_execution', lambda: proof)
    assert guard._native_ta_performance_environment(SHA, value) is proof


@pytest.mark.parametrize('key,value', [
    ('GX1_TRAINER_GPU_MAX_POWER_DRAW_W', '260'),
    ('GX1_TRAINER_GPU_MAX_POWER_LIMIT_W', '200'),
    ('GX1_TRAINER_GPU_MAX_CORE_TEMP_C', '85'),
    ('GX1_TRAINER_GPU_MAX_MEMORY_TEMP_C', '81'),
    ('GX1_TRAINER_MODEL_MAX_WALL_SECONDS', '1800'),
    ('GX1_POWER_BENCHMARK_SCOPE_SHA256', 'c' * 64),
    ('GX1_NATIVE_TA_PERFORMANCE_POWER_W', '250'),
    ('GX1_NATIVE_TA_PERFORMANCE_UNKNOWN', 'true'),
    ('GX1_NATIVE_FUTURE_STATE_THROUGHPUT', 'true'),
])
def test_resource_tampering_refuses_before_kernel_or_model(monkeypatch, key, value):
    current = bound()
    resource_environment(monkeypatch, current)
    monkeypatch.setenv(key, value)
    calls = []
    monkeypatch.setattr(guard, 'require_guarded_cuda_trainer_execution', lambda: calls.append(True))
    with pytest.raises(RuntimeError, match='TA_PERFORMANCE_'):
        guard._native_ta_performance_environment(SHA, current)
    assert calls == []


@pytest.mark.parametrize('power', [200, 250])
def test_fresh_signed_host_and_nvml_must_match_exact_treatment(monkeypatch, power):
    current = bound(power)
    scope = {'gpu_uuid': GPU, 'target_power_limit_w': power, 'baseline_power_limit_w': 200,
        'baseline_restore_required': True, 'protocol': guard._TA_PERFORMANCE_PROTOCOL}
    monkeypatch.setattr(power_owner, 'read_active_native_ta_benchmark',
        lambda *a, **k: (scope, current['plan_value'], {'keeper_pid': 123}), raising=False)
    helper = REPO / 'scripts/gx1_host_telemetry_bridge_query.sh'
    for key, value in {'QUERY_PATH': str(helper), 'URL': 'http://172.30.224.1:38128/gx1/v1/telemetry/',
        'CERT_PATH': '/tmp/test-cert', 'CERT_SHA256': 'd' * 64, 'GPU_UUID': GPU, 'TIMEOUT_SECONDS': '2'}.items():
        monkeypatch.setenv('GX1_TRAINER_HOST_TELEMETRY_' + key, value)
    state = {'signed': power, 'nvml': power}
    calls = []
    def query(command, **kwargs):
        calls.append(command)
        if command[0] == str(helper):
            return '40,60,120,%s,1000,40,50,34359738368,21474836480,100,34359738368,false,false,false' % state['signed']
        assert command[0] == 'nvidia-smi' and '--id=' + GPU in command
        return '%s, %s' % (GPU, state['nvml'])
    monkeypatch.setattr(subprocess, 'check_output', query)
    proof = guard._native_ta_performance_power_proof(current)
    assert proof['target_power_limit_w'] == power and proof['exact_power_verified_before_NN'] is True
    assert len(calls) == 2
    state['signed'] = 250 if power == 200 else 200
    with pytest.raises(RuntimeError, match='SIGNED_EXACT_POWER'):
        guard._native_ta_performance_power_proof(current)
    state['signed'] = power
    state['nvml'] = 250 if power == 200 else 200
    with pytest.raises(RuntimeError, match='NVML_EXACT_POWER'):
        guard._native_ta_performance_power_proof(current)


def test_source_bridge_preserves_preexisting_guard_routes_exactly():
    import json
    protocol = json.loads(Path(guard._TA_PERFORMANCE_PROTOCOL['path']).read_text())
    names = ('gx1/contracts/gx1_capped_execution_v1.py', 'scripts/gx1_capped_run.sh')
    proof = guard.native_ta_performance_guard_source_bridge({n: protocol['parent_source_owners'][n] for n in names})
    assert proof['old_guard_routes_preserved'] is True
    current = {n: (REPO / n).read_text() for n in names}
    fragment = guard._TA_PERFORMANCE_SHELL_ADDITIONS[1][1]
    current[names[1]] = current[names[1]].replace(fragment, fragment.replace(
        'TRAINER_GPU_MAX_POWER_DRAW_W=250', 'TRAINER_GPU_MAX_POWER_DRAW_W=260'), 1)
    with pytest.raises(RuntimeError, match='EXACT_SHELL_ADDITION'):
        guard._native_ta_performance_without_additions(current)


@pytest.mark.parametrize('power', [200, 250])
def test_shell_requires_exact_fresh_plan_path_sha_and_unabbreviated_cli(tmp_path, power):
    import hashlib
    plan = tmp_path / 'configs/research' / ('NATIVE_V3_M5_TECHNICAL_ONLY_PERF_%dW_20261129_004.json' % power)
    plan.parent.mkdir(parents=True)
    plan.write_text('{"power_w":%d}\n' % power)
    digest = hashlib.sha256(plan.read_bytes()).hexdigest()
    python = tmp_path / '.venv/bin/python'
    code = guard._TA_PERFORMANCE_SHELL_ADDITIONS[1][1] + '\nREPO_ROOT="$1"; CANONICAL_TRAINER_PYTHON="$2"; shift 2; matches_bound_native_ta_performance "$@"\n'
    args = [str(python), '-m', 'gx1.audit.measure_native_future_state_throughput_v1', guard._TA_PERFORMANCE_FLAG, digest]
    def match(values):
        return subprocess.run(['bash', '-c', code, 'test', str(tmp_path), str(python), *values], cwd=tmp_path,
            capture_output=True, text=True).returncode
    assert match(args) == 0
    assert match(args + ['--preflight']) == 0
    assert match(args + ['--unexpected']) != 0
    assert match(args[:3] + [guard._TA_PERFORMANCE_FLAG + '=' + digest]) != 0
    assert match(args[:-1] + ['f' * 64]) != 0
    original = plan.read_bytes()
    plan.unlink()
    external = tmp_path / 'external.json'
    external.write_bytes(original)
    plan.symlink_to(external)
    assert match(args) != 0


def test_public_guard_retains_technical_only_authority_order(monkeypatch):
    order = []
    value = bound(preflight=False)
    monkeypatch.setattr(guard, '_native_ta_performance_bound_plan', lambda sha: order.append('metadata') or value)
    monkeypatch.setattr(guard, '_native_ta_performance_environment', lambda sha, b: order.append('containment') or {})
    monkeypatch.setattr(guard, '_native_ta_performance_power_proof', lambda b: order.append('power') or {})
    result = guard.require_native_ta_performance_benchmark_execution(plan_sha256=SHA)
    assert order == ['metadata', 'containment', 'power']
    assert result['optimizer_authority_granted'] is True
    assert result['main_fit_authority_granted'] is False


def _wrapper_fixture(tmp_path, *, native=True, treatment=200, samples=None, preflight=False):
    import json
    import shutil
    repo = tmp_path / 'repo'
    wrapper = repo / 'scripts/gx1_guarded_trainer_exec.sh'
    wrapper.parent.mkdir(parents=True)
    shutil.copyfile(REPO / 'scripts/gx1_guarded_trainer_exec.sh', wrapper)
    python = repo / '.venv/bin/python'
    python.parent.mkdir(parents=True)
    python.write_text('''#!/usr/bin/python3
import json, os, pathlib, sys, time
args = sys.argv[1:]
state = pathlib.Path(os.environ['TEST_SCOPE_STATE'])
log = pathlib.Path(os.environ['TEST_SCOPE_EVENTS'])
def event(value):
    with log.open('a') as stream: stream.write(json.dumps(value) + '\\n')
if args[:2] == ['-I', '-B']:
    action = args[3]
    event({'action': action, 'command': args[args.index('--') + 1:] if '--' in args else []})
    if action == 'inspect':
        if state.exists(): sys.exit(31)
        print(os.environ['TEST_TREATMENT'] + ' 250')
    elif action == 'claim':
        if state.exists(): sys.exit(32)
        state.write_text('claimed')
    elif action == 'heartbeat':
        if not state.exists() or state.read_text() != 'claimed': sys.exit(33)
    elif action == 'close':
        if not state.exists() or state.read_text() != 'claimed': sys.exit(34)
        state.write_text('closed')
    else: sys.exit(35)
else:
    event({'action': 'metadata_child' if '--preflight' in args else 'technical_child'})
    time.sleep(float(os.environ.get('TEST_CHILD_SECONDS', '0.1')))
''')
    python.chmod(0o755)
    telemetry = tmp_path / 'telemetry'
    telemetry.write_text('''#!/usr/bin/python3
import json, os, pathlib
counter = pathlib.Path(os.environ['TEST_TELEMETRY_COUNTER'])
n = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(n + 1))
samples = json.loads(os.environ['TEST_TELEMETRY_SAMPLES'])
power = samples[min(n, len(samples) - 1)]
print('40,60,120,%s,1000,40,50,68719476736,60129542144,100,68719476736,false,false,false' % power)
''')
    telemetry.chmod(0o755)
    relative = next(row.split(':', 2)[2] for row in Path('/proc/self/cgroup').read_text().splitlines()
        if row.split(':', 2)[0] == '0')
    group = Path('/sys/fs/cgroup') / relative.lstrip('/')
    controls = {key: (group / name).read_text().strip() for key, name in (
        ('MEMORY_BYTES', 'memory.max'), ('SWAP_BYTES', 'memory.swap.max'), ('TASKS_MAX', 'pids.max'))}
    if not all(value.isdigit() for value in controls.values()):
        pytest.skip('requires the canonical finite capped audit cgroup')
    assert (group / 'memory.high').read_text().strip() == controls['MEMORY_BYTES']
    env = {key: value for key, value in os.environ.items()
        if not key.startswith(('GX1_NATIVE_', 'GX1_TRAINER_', 'GX1_POWER_BENCHMARK_'))}
    env.update({'GX1_CAPPED_CLASS': 'trainer', **{'GX1_CAPPED_' + k: v for k, v in controls.items()},
        'GX1_POWER_BENCHMARK_SCOPE_JSON': str(tmp_path / 'scope.json'),
        'GX1_POWER_BENCHMARK_SCOPE_SHA256': 'b' * 64,
        'TEST_SCOPE_STATE': str(tmp_path / 'scope.state'), 'TEST_SCOPE_EVENTS': str(tmp_path / 'events.jsonl'),
        'TEST_TREATMENT': str(treatment), 'TEST_TELEMETRY_COUNTER': str(tmp_path / 'telemetry.count'),
        'TEST_TELEMETRY_SAMPLES': json.dumps(samples or [treatment])})
    fields = {'DEVICE': 'cuda', 'EXECUTION_MODE': 'canonical', 'MAX_WALL_SECONDS': 10,
        'MODEL_MAX_WALL_SECONDS': 10, 'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_POWER_LIMIT_W': 250 if native else treatment,
        'GPU_MAX_POWER_DRAW_W': 250 if native else treatment + 10, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592,
        'HOST_TELEMETRY_QUERY_PATH': str(telemetry), 'HOST_TELEMETRY_URL': 'http://172.30.224.1:38128/gx1/v1/telemetry/',
        'HOST_TELEMETRY_CERT_PATH': str(Path(__file__).resolve()), 'HOST_TELEMETRY_CERT_SHA256': 'd' * 64,
        'HOST_TELEMETRY_GPU_UUID': GPU, 'HOST_TELEMETRY_TIMEOUT_SECONDS': 2}
    env.update({'GX1_TRAINER_' + key: str(value) for key, value in fields.items()})
    command = [str(python), '-m', 'gx1.audit.measure_native_future_state_throughput_v1', guard._TA_PERFORMANCE_FLAG, SHA]
    if preflight: command.append('--preflight')
    if native:
        env.update(GX1_NATIVE_TA_PERFORMANCE='true', GX1_NATIVE_TA_PERFORMANCE_PLAN_SHA256=SHA,
            GX1_NATIVE_TA_PERFORMANCE_POWER_W=str(treatment))
    return wrapper, command, env


def _wrapper_run(wrapper, command, env):
    return subprocess.run(['bash', str(wrapper), *command], env=env, text=True, capture_output=True, timeout=20)


def _wrapper_events(env):
    import json
    path = Path(env['TEST_SCOPE_EVENTS'])
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize('power', [200, 250])
def test_actual_wrapper_preflight_then_claim_reuses_same_fresh_scope(tmp_path, power):
    wrapper, command, env = _wrapper_fixture(tmp_path, treatment=power, preflight=True)
    env['TEST_CHILD_SECONDS'] = '1.2'
    result = _wrapper_run(wrapper, command, env)
    assert result.returncode == 0, result.stderr
    events = _wrapper_events(env)
    assert [item['action'] for item in events] == ['inspect', 'metadata_child']
    assert events[0]['command'] == command
    assert not Path(env['TEST_SCOPE_STATE']).exists()
    # The unchanged fresh scope is still usable by the sole technical claim.
    result = _wrapper_run(wrapper, command[:-1], env)
    assert result.returncode == 0, result.stderr
    actions = [item['action'] for item in _wrapper_events(env)][2:]
    assert actions[0:2] == ['claim', 'technical_child'] and 'heartbeat' in actions
    assert actions[-1] == 'close' and actions.count('claim') == actions.count('close') == 1
    assert Path(env['TEST_SCOPE_STATE']).read_text() == 'closed'


@pytest.mark.parametrize('native,treatment,actual,accepted', [
    (True, 200, 200, True), (True, 200, 250, False), (True, 200, 199, False),
    (True, 250, 250, True), (True, 250, 200, False),
    (False, 160, 160, True), (False, 160, 159, False), (False, 200, 200, True), (False, 200, 199, False),
])
def test_actual_wrapper_exact_treatment_separate_from_safety_ceiling(tmp_path, native, treatment, actual, accepted):
    wrapper, command, env = _wrapper_fixture(tmp_path, native=native, treatment=treatment, samples=[actual])
    result = _wrapper_run(wrapper, command, env)
    assert result.returncode == (0 if accepted else 75), result.stderr
    actions = [item['action'] for item in _wrapper_events(env)]
    assert actions[0] == 'claim' and actions[-1] == 'close'
    assert ('technical_child' in actions) is accepted
    if not accepted:
        assert 'power limit' in result.stderr


@pytest.mark.parametrize('preflight,target,drift', [(True, 200, 250), (False, 200, 199), (False, 250, 251), (True, 250, 249)])
def test_actual_wrapper_detects_running_treatment_drift_both_directions(tmp_path, preflight, target, drift):
    wrapper, command, env = _wrapper_fixture(tmp_path, treatment=target, samples=[target, drift], preflight=preflight)
    env['TEST_CHILD_SECONDS'] = '5'
    result = _wrapper_run(wrapper, command, env)
    assert result.returncode == 75 and 'benchmark_treatment_changed' in result.stderr, result.stderr
    actions = [item['action'] for item in _wrapper_events(env)]
    if preflight:
        assert actions == ['inspect', 'metadata_child']
        assert not Path(env['TEST_SCOPE_STATE']).exists()
    else:
        assert actions[0] == 'claim' and actions[-1] == 'close' and 'heartbeat' in actions


def test_wrapper_bridge_checks_exact_original_and_rejects_unapproved_edit(monkeypatch):
    import hashlib
    original = subprocess.check_output(['git', 'show', guard._TA_PERFORMANCE_PARENT + ':scripts/gx1_guarded_trainer_exec.sh'], cwd=REPO)
    proof = guard.native_ta_performance_wrapper_source_bridge(hashlib.sha256(original).hexdigest())
    assert proof['old_wrapper_routes_preserved'] is True and proof['exact_known_changes'] == 4
    path = REPO / 'scripts/gx1_guarded_trainer_exec.sh'
    original_read = Path.read_text
    monkeypatch.setattr(Path, 'read_text', lambda self, *a, **kw:
        original_read(self, *a, **kw).replace('GX1_TRAINER_GPU_MAX_POWER_DRAW_W', 'UNAPPROVED_POWER') if self == path else original_read(self, *a, **kw))
    with pytest.raises(RuntimeError, match='TA_PERFORMANCE_EXACT_WRAPPER_CHANGE|TA_PERFORMANCE_PREDECESSOR_WRAPPER_UNCHANGED'):
        guard.native_ta_performance_wrapper_source_bridge(hashlib.sha256(original).hexdigest())


@pytest.mark.parametrize('preflight', [True, False])
def test_actual_wrapper_rejects_native_cli_mismatch_before_scope_or_child(tmp_path, preflight):
    wrapper, command, env = _wrapper_fixture(tmp_path, preflight=preflight)
    command[4] = 'f' * 64
    result = _wrapper_run(wrapper, command, env)
    assert result.returncode == 75 and 'exact protected command' in result.stderr
    assert _wrapper_events(env) == [] and not Path(env['TEST_SCOPE_STATE']).exists()


def test_actual_wrapper_preflight_power_mismatch_leaves_scope_fresh(tmp_path):
    wrapper, command, env = _wrapper_fixture(tmp_path, preflight=True, treatment=200, samples=[250])
    result = _wrapper_run(wrapper, command, env)
    assert result.returncode == 75 and 'exact benchmark treatment' in result.stderr
    assert [item['action'] for item in _wrapper_events(env)] == ['inspect']
    assert not Path(env['TEST_SCOPE_STATE']).exists()
