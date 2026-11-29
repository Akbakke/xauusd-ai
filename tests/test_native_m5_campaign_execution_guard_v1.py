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
MODULE = 'gx1.audit.native_future_state_m5_side_mean_campaign_v1'
PREFIX = guard._V3_M5_TECHNICAL_ONLY_CAMPAIGN_PREFIX
PATH_FLAG = guard._V3_M5_TECHNICAL_ONLY_CAMPAIGN_PATH_FLAG
SHA_FLAG = guard._V3_M5_TECHNICAL_ONLY_CAMPAIGN_SHA_FLAG
SHA = 'a' * 64
TOKENS = {'epoch': 'EPOCH', 'resume': 'RESUME', 'qualification_reference': 'QUAL_REFERENCE',
    'qualification_interrupted': 'QUAL_INTERRUPTED', 'qualification_cold': 'QUAL_COLD'}


def name(role):
    return 'NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_' + TOKENS[role] + '_20261129_001'


def campaign():
    return {'campaign_id': 'NATIVE_V3_M5_TECHNICAL_ONLY_30EPOCH_20261129_001', 'max_epochs': 30,
        'batches_per_epoch': 3694, 'TRAIN_rows': 354550, 'TEST_read_allowed': False,
        'early_stopping': {'metric': 'development_VAL_M5_certified_side_mean_BCE', 'mode': 'min',
            'patience': 3, 'min_delta': 0.0001},
        'development_VAL': {'start_inclusive': '2026-01-01', 'end_exclusive': '2026-07-01', 'rows': 34934,
            'manifest': {'path': '/tmp/EXACT_DEV_VAL_MANIFEST.json', 'sha256': 'b' * 64}}}


def fixture(monkeypatch, role='epoch', preflight=False):
    run_id = name(role)
    path = str(REPO / 'configs/research' / (run_id + '.json'))
    root = '/home/andre2/GX1_RUNS/' + run_id
    start, end = {'epoch': (0, 3694), 'resume': (256, 3694), 'qualification_reference': (0, 2),
        'qualification_interrupted': (0, 1), 'qualification_cold': (1, 2)}[role]
    plan = {'run_id': run_id, 'role': role, 'input_scope': 'native_XAU_technical_only', 'output_root': root,
        'campaign': campaign(), 'starting_cursor': start, 'ending_cursor': end,
        'resume_phase': 'BASELINE_VAL_PENDING' if role in ('epoch', 'qualification_reference') else 'TRAIN'}
    bound = {'plan': {'path': path, 'sha256': SHA}, 'plan_value': plan, 'output_root': root,
        'role': role, 'preflight': preflight}
    events = []
    owner = ModuleType(MODULE)
    def inspect(*, plan_path, plan_sha256, admitted=False):
        events.append(('metadata', plan_path, plan_sha256, admitted))
        return bound
    owner.require_current_ta_campaign_metadata = inspect
    monkeypatch.setitem(sys.modules, MODULE, owner)
    monkeypatch.setattr(audit_package, MODULE.rsplit('.', 1)[1], owner, raising=False)
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(sys, 'executable', str(REPO / '.venv/bin/python'))
    monkeypatch.setattr(sys, 'argv', [str(REPO / 'gx1/audit/native_future_state_m5_side_mean_campaign_v1.py'),
        PATH_FLAG, path, SHA_FLAG, SHA] + (['--preflight'] if preflight else []))
    for key in list(os.environ):
        if key.startswith(('GX1_NATIVE_', 'GX1_TRAINER_', 'GX1_POWER_BENCHMARK_')): monkeypatch.delenv(key)
    env = {PREFIX: 'true', PREFIX + '_PLAN_JSON': path, PREFIX + '_PLAN_SHA256': SHA, PREFIX + '_ROLE': role,
        'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    qualified = role.startswith('qualification_')
    fields = {'MAX_WALL_SECONDS': 1800 if qualified else 12000, 'MODEL_MAX_WALL_SECONDS': 1770 if qualified else 11970,
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288,
        'GPU_MONITOR_INTERVAL_SECONDS': 1, 'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    env.update({'GX1_TRAINER_' + key: str(value) for key, value in fields.items()})
    for key, value in env.items(): monkeypatch.setenv(key, value)
    monkeypatch.setattr(guard, 'require_guarded_cuda_trainer_execution',
        lambda: events.append(('kernel',)) or {'kernel_cgroup_verified': True})
    return bound, events, owner


@pytest.mark.parametrize('role', list(TOKENS))
@pytest.mark.parametrize('preflight', [False, True])
def test_exact_campaign_role_delegates_metadata_then_kernel(monkeypatch, role, preflight):
    bound, events, _ = fixture(monkeypatch, role, preflight)
    result = guard.require_native_v3_m5_side_mean_campaign_execution(plan_sha256=SHA)
    assert events == [('metadata', bound['plan']['path'], SHA, not preflight), ('kernel',)]
    assert result['training_authority_granted'] is (not preflight)
    assert result['optimizer_authority_granted'] is (not preflight)
    assert result['development_VAL_authority_granted'] is (not preflight and role in ('epoch', 'resume'))
    assert result['main_fit_authority_granted'] is (not preflight and role in ('epoch', 'resume'))
    assert result['ending_cursor'] - result['starting_cursor'] <= 3694


@pytest.mark.parametrize('phase', ['VAL_PENDING'])
def test_pending_phase_resume_allows_no_optimizer_update(monkeypatch, phase):
    bound, _, _ = fixture(monkeypatch, 'resume')
    bound['plan_value'].update(starting_cursor=3694, ending_cursor=3694, resume_phase=phase)
    result = guard.require_native_v3_m5_side_mean_campaign_execution(plan_sha256=SHA)
    assert result['optimizer_updates'] == 0 and result['optimizer_authority_granted'] is False
    assert result['main_fit_authority_granted'] is False and result['development_VAL_authority_granted'] is True


@pytest.mark.parametrize('role,changes', [
    ('epoch', {'campaign.max_epochs': 31}), ('epoch', {'campaign.max_epochs': True}),
    ('epoch', {'campaign.batches_per_epoch': 1}), ('epoch', {'campaign.TEST_read_allowed': True}),
    ('epoch', {'campaign.development_VAL.end_exclusive': '2026-08-01'}),
    ('epoch', {'campaign.development_VAL.rows': 34935}),
    ('epoch', {'campaign.development_VAL.manifest.sha256': 'unbound'}),
    ('epoch', {'campaign.early_stopping.metric': 'TEST_loss'}),
    ('epoch', {'campaign.early_stopping.patience': 0}), ('epoch', {'campaign.early_stopping.min_delta': 0}),
    ('epoch', {'starting_cursor': True}), ('epoch', {'ending_cursor': True}),
    ('epoch', {'ending_cursor': 110821}), ('epoch', {'ending_cursor': 7388}),
    ('epoch', {'ending_cursor': 3693}), ('epoch', {'starting_cursor': 1}),
    ('epoch', {'starting_cursor': 3694, 'ending_cursor': 3694, 'resume_phase': 'VAL_PENDING'}),
    ('resume', {'starting_cursor': 3693, 'ending_cursor': 3693, 'resume_phase': 'FINALIZE_PENDING'}),
    ('resume', {'starting_cursor': 3694, 'ending_cursor': 3694, 'resume_phase': 'TRAIN'}),
    ('resume', {'resume_phase': 'UNKNOWN'}),
    ('qualification_reference', {'ending_cursor': 3}),
    ('qualification_cold', {'starting_cursor': 1, 'ending_cursor': 1}),
])
def test_campaign_budget_test_seal_val_scope_and_cursor_tampering_rejected(monkeypatch, role, changes):
    bound, events, _ = fixture(monkeypatch, role)
    for dotted, value in changes.items():
        fields = dotted.split('.')
        target = bound['plan_value']
        for field in fields[:-1]: target = target[field]
        target[fields[-1]] = value
    with pytest.raises(RuntimeError, match='TA_CAMPAIGN_'):
        guard.require_native_v3_m5_side_mean_campaign_execution(plan_sha256=SHA)
    assert ('kernel',) not in events


@pytest.mark.parametrize('bad', ['extra', 'abbreviated', 'wrong_module', 'relative_path', 'wrong_hash', 'role'])
def test_cli_or_inspector_identity_drift_rejected_before_kernel(monkeypatch, bad):
    bound, events, _ = fixture(monkeypatch)
    if bad == 'extra': sys.argv.append('--continue')
    elif bad == 'abbreviated': sys.argv[1] = '--v3-m5-technical-only-campaign-plan'
    elif bad == 'wrong_module': sys.argv[0] = str(REPO / 'gx1/audit/native_future_state_m5_side_mean_full_resume_v1.py')
    elif bad == 'relative_path': sys.argv[2] = 'configs/research/' + Path(sys.argv[2]).name
    elif bad == 'wrong_hash': sys.argv[4] = 'c' * 64
    elif bad == 'role': bound['role'] = 'resume'
    with pytest.raises(RuntimeError, match='TA_CAMPAIGN_'):
        guard.require_native_v3_m5_side_mean_campaign_execution(plan_sha256=SHA)
    assert ('kernel',) not in events


@pytest.mark.parametrize('key,value', [(PREFIX + '_EXTRA', 'true'), (PREFIX + '_ROLE', 'resume'),
    ('GX1_NATIVE_V3_M5_TECHNICAL_ONLY_FULL_RESUME', 'true'), ('GX1_POWER_BENCHMARK_SCOPE_JSON', '/tmp/scope.json'),
    ('GX1_TRAINER_MAX_WALL_SECONDS', '24000'), ('GX1_TRAINER_GPU_MAX_POWER_DRAW_W', '260'),
    ('GX1_TRAINER_GPU_MAX_CORE_TEMP_C', '80'), ('GX1_TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES', '1')])
def test_resources_and_mixed_legacy_mode_remain_fail_closed(monkeypatch, key, value):
    _, events, _ = fixture(monkeypatch)
    monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match='TA_CAMPAIGN_'):
        guard.require_native_v3_m5_side_mean_campaign_execution(plan_sha256=SHA)
    assert ('kernel',) not in events


def test_owner_early_stop_or_parent_refusal_has_no_guard_fallback(monkeypatch):
    _, events, owner = fixture(monkeypatch)
    def refuse(**kwargs):
        raise RuntimeError('EARLY_STOP_OR_PARENT_ALIVE')
    owner.require_current_ta_campaign_metadata = refuse
    with pytest.raises(RuntimeError, match='EARLY_STOP_OR_PARENT_ALIVE'):
        guard.require_native_v3_m5_side_mean_campaign_execution(plan_sha256=SHA)
    assert events == []


@pytest.mark.parametrize('role', list(TOKENS))
def test_shell_exact_prefix_cli_sha_and_existing_resource_limits(tmp_path, role):
    repo = tmp_path / 'repo'; runs = tmp_path / 'runs'; runs.mkdir()
    plan = repo / 'configs/research' / (name(role) + '.json'); plan.parent.mkdir(parents=True)
    plan.write_text('{"synthetic":true}\n'); digest = hashlib.sha256(plan.read_bytes()).hexdigest()
    state, functions, dispatch, _ = [item[1] for item in guard._V3_M5_TECHNICAL_ONLY_CAMPAIGN_SHELL_ADDITIONS]
    functions = functions.replace('/home/andre2/GX1_RUNS', str(runs))
    values = {'REPO_ROOT': str(repo), 'CANONICAL_TRAINER_PYTHON': str(repo / '.venv/bin/python'),
        'JOB_CLASS': 'trainer', 'MEM': '20G', 'SWAP': '512M', 'ATTENDED_SMOKE': 'false',
        'CUDA_PRODUCER_GUARD': 'false', 'POWER_BENCHMARK_SCOPE_JSON': '', 'POWER_BENCHMARK_SCOPE_SHA256': ''}
    script = 'set -eu\n' + ''.join(key + '=' + shlex.quote(value) + '\n' for key, value in values.items())
    script += state + functions + 'validate_target_command(){\n' + dispatch + 'return 88\n}\n'
    args = [values['CANONICAL_TRAINER_PYTHON'], '-m', MODULE, PATH_FLAG, str(plan), SHA_FLAG, digest]
    def run(argv):
        body = 'validate_target_command ' + ' '.join(map(shlex.quote, argv))
        body += '\nprintf "%s,%s,%s,%s,%s,%s,%s\\n" "$NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_ROLE" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_MEMORY_USED_MIB" "$TRAINER_GPU_MAX_CORE_TEMP_C" "$TRAINER_GPU_MAX_MEMORY_TEMP_C"\n'
        return subprocess.run(['bash', '-c', script + body], cwd=repo, text=True, capture_output=True)
    for argv in (args, args + ['--preflight']):
        result = run(argv); assert result.returncode == 0, result.stderr
        seconds = '1800,1770' if role.startswith('qualification_') else '12000,11970'
        assert result.stdout.strip() == role + ',' + seconds + ',250,12288,75,80'
    for argv in (args + ['--continue'], ['python', *args[1:]], args[:-1] + ['f' * 64],
            args[:3] + [PATH_FLAG + '=' + str(plan), SHA_FLAG, digest]):
        assert run(argv).returncode != 0
    original = plan.read_bytes(); plan.unlink(); outside = tmp_path / 'outside.json'; outside.write_bytes(original); plan.symlink_to(outside)
    assert run(args).returncode != 0


def before_hashes():
    design = json.loads(Path(guard._V3_M5_TECHNICAL_ONLY_CAMPAIGN_DESIGN['path']).read_text())
    return {name: value['sha256'] for name, value in design['source_before'].items()}


def test_campaign_append_preserves_exact_historical_guard_bytes():
    proof = guard.native_v3_m5_side_mean_campaign_guard_source_bridge(before_hashes())
    assert proof['old_guard_routes_preserved'] is True and proof['new_campaign_requires_exact_admission'] is True
    assert len(proof['owners']) == len(proof['baseline_projection']) == 2


@pytest.mark.parametrize('mutation', ['producer_hash', 'old_resource', 'new_resource'])
def test_campaign_source_bridge_rejects_unapproved_old_or_new_resource_change(monkeypatch, mutation):
    hashes = before_hashes()
    if mutation == 'producer_hash': hashes['gx1/contracts/gx1_capped_execution_v1.py'] = '0' * 64
    else:
        original = Path.read_text
        def changed(path, *args, **kwargs):
            value = original(path, *args, **kwargs)
            if mutation == 'old_resource' and path == REPO / 'gx1/contracts/gx1_capped_execution_v1.py':
                value = value.replace('_MAX_MEMORY_BYTES = 20 * 1024**3', '_MAX_MEMORY_BYTES = 21 * 1024**3', 1)
            if mutation == 'new_resource' and path == REPO / 'scripts/gx1_capped_run.sh':
                fragment = guard._V3_M5_TECHNICAL_ONLY_CAMPAIGN_SHELL_ADDITIONS[1][1]
                value = value.replace(fragment, fragment.replace('TRAINER_GPU_MAX_POWER_DRAW_W=250', 'TRAINER_GPU_MAX_POWER_DRAW_W=260'), 1)
            return value
        monkeypatch.setattr(Path, 'read_text', changed)
    with pytest.raises(RuntimeError, match='TA_CAMPAIGN_'):
        guard.native_v3_m5_side_mean_campaign_guard_source_bridge(hashes)


@pytest.mark.parametrize('role,phase,start,end', [
    ('epoch', 'BASELINE_VAL_PENDING', 0, 3694),
    ('qualification_reference', 'BASELINE_VAL_PENDING', 0, 2),
    ('qualification_interrupted', 'TRAIN', 0, 1), ('qualification_cold', 'TRAIN', 1, 2),
    ('resume', 'TRAIN', 256, 3694), ('resume', 'EPOCH_COMPLETE', 3694, 7388),
    ('resume', 'EPOCH_COMPLETE', 107126, 110820), ('resume', 'VAL_PENDING', 110820, 110820),
])
def test_phase_taxonomy_matches_engine_fresh_next_epoch_and_last_val(monkeypatch, role, phase, start, end):
    bound, events, _ = fixture(monkeypatch, role)
    bound['plan_value'].update(starting_cursor=start, ending_cursor=end, resume_phase=phase)
    result = guard.require_native_v3_m5_side_mean_campaign_execution(plan_sha256=SHA)
    assert result['resume_phase'] == phase and result['optimizer_updates'] == end - start
    assert result['optimizer_authority_granted'] is (end > start)
    assert events[-1] == ('kernel',)


@pytest.mark.parametrize('role,phase,start,end', [
    ('epoch', 'TRAIN', 0, 3694), ('qualification_reference', 'TRAIN', 0, 2),
    ('resume', 'BASELINE_VAL_PENDING', 0, 3694), ('qualification_interrupted', 'BASELINE_VAL_PENDING', 0, 1),
    ('qualification_cold', 'EPOCH_COMPLETE', 1, 2), ('epoch', 'EPOCH_COMPLETE', 3694, 7388),
    ('resume', 'EPOCH_COMPLETE', 0, 3694), ('resume', 'EPOCH_COMPLETE', 256, 3950),
    ('resume', 'EPOCH_COMPLETE', 3694, 7387), ('resume', 'VAL_PENDING', 0, 0),
    ('resume', 'FINALIZE_PENDING', 3694, 3694), ('resume', 'EARLY_STOP', 3694, 3694),
    ('resume', 'MAX_EPOCHS', 110820, 110820),
])
def test_phase_forbidden_transitions_fail_before_kernel(monkeypatch, role, phase, start, end):
    bound, events, _ = fixture(monkeypatch, role)
    bound['plan_value'].update(starting_cursor=start, ending_cursor=end, resume_phase=phase)
    with pytest.raises(RuntimeError, match='TA_CAMPAIGN_'):
        guard.require_native_v3_m5_side_mean_campaign_execution(plan_sha256=SHA)
    assert ('kernel',) not in events


@pytest.mark.parametrize('preflight', [False, True])
def test_exact_fresh_campaign_002_uses_existing_guard_caps_and_admission(monkeypatch, preflight):
    bound, events, _ = fixture(monkeypatch, 'epoch', preflight)
    bound['plan_value']['campaign']['campaign_id'] = 'NATIVE_V3_M5_TECHNICAL_ONLY_30EPOCH_20261129_002'
    result = guard.require_native_v3_m5_side_mean_campaign_execution(plan_sha256=SHA)
    assert events[-1] == ('kernel',)
    assert result['optimizer_updates'] == 3694 and result['training_authority_granted'] is (not preflight)


@pytest.mark.parametrize('campaign_id', ['NATIVE_V3_M5_TECHNICAL_ONLY_30EPOCH_20261129_003', True, False])
def test_unapproved_campaign_003_or_boolean_identity_fails_before_kernel(monkeypatch, campaign_id):
    bound, events, _ = fixture(monkeypatch)
    bound['plan_value']['campaign']['campaign_id'] = campaign_id
    with pytest.raises(RuntimeError, match='TA_CAMPAIGN_FIXED_BUDGET_AND_TEST_SEAL'):
        guard.require_native_v3_m5_side_mean_campaign_execution(plan_sha256=SHA)
    assert ('kernel',) not in events
