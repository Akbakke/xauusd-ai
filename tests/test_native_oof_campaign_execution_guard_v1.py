"""Eight exact prefix stages; metadata/resource boundaries without any real job."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import ModuleType
import pytest
import gx1.audit as audit_package
from gx1.contracts import gx1_capped_execution_v1 as g

REPO = Path(__file__).resolve().parents[1]
MODULE = 'gx1.audit.native_future_state_oof_campaign_v1'
PREFIX = g._NATIVE_TA_OOF_ENV_PREFIX
CPU_FLAG = g._NATIVE_TA_OOF_CPU_FLAG
SHA = 'a' * 64
KINDS = tuple(g._NATIVE_TA_OOF_PREFIXES)
REAL_GPU = g.require_guarded_cuda_trainer_execution


def role(kind):
    return 'producer' if kind == 'data' else 'calibration_fit' if kind == 'meta' else 'evaluation' if kind in ('initial', 'readout') else 'technical_fit' if kind in ('warm', 'cold') else 'scientific_fit'


def limits(kind, fold_id='F1'):
    updates = 3 if kind == 'warm' else 1 if kind == 'cold' else {'F1': 736, 'F2': 1474, 'F3': 2210, 'F4': 2952}[fold_id] if kind in ('c1', 'c2', 'o1', 'o2') else 0
    value = {'optimizer_steps': updates, 'backward_calls': updates, 'normalization_fits': 4 if kind == 'data' else 0,
        'prior_fits': 4 if kind == 'data' else 0, 'calibration_fits': int(kind == 'meta'), 'TEST_rows': 0, 'M1_rows': 0, 'GC_rows': 0}
    if kind in ('meta', 'readout'):
        value.update(dict.fromkeys(('model_constructions', 'optimizer_constructions', 'model_forwards', 'backbone_forwards',
            'readout_forwards', 'scoring_forwards', 'checkpoint_loads', 'model_restores', 'feature_cache_payload_loads',
            'feature_packet_gathers', 'TRAIN_forward_rows', 'OOF_forward_rows'), 0))
        value['fitted_parameters'] = 35 if kind == 'meta' else 0
    return value


def fixture(monkeypatch, kind='data', preflight=False, sequence=1, fold_id='F1'):
    prefixes = g._native_ta_oof_prefixes(fold_id)
    design = g._NATIVE_TA_OOF_DESIGN if fold_id == 'F1' else g._NATIVE_TA_OOF_F2_DESIGN if fold_id == 'F2' else g._NATIVE_TA_OOF_GEN4_DESIGN
    name = prefixes[kind] + '_20261201_%03d' % sequence
    path = str(REPO / 'configs/research' / (name + '.json')); root = '/home/andre2/GX1_RUNS/' + name
    plan = {'kind': kind, 'run_id': name, 'role': role(kind), 'source_design': copy.deepcopy(design),
        'output_root': root, 'execution': g._native_ta_oof_execution(kind, fold_id), 'limits': limits(kind, fold_id)}
    if fold_id != 'F1': plan['fold_id'] = fold_id
    if fold_id in ('F3', 'F4'):
        plan['meta_seal'] = {'path': '/home/andre2/GX1_RUNS/META/FROZEN_META_SEALED.json', 'sha256': 'b' * 64}
        plan['inputs'] = {'meta_seal': copy.deepcopy(plan['meta_seal'])}
    bound = {'plan': {'path': path, 'sha256': SHA}, 'plan_value': plan, 'preflight': preflight, 'output_root': root, 'role': role(kind)}
    events = []; owner = ModuleType(MODULE); owner.DESIGN = copy.deepcopy(g._NATIVE_TA_OOF_DESIGN)
    owner.F2_DESIGN = copy.deepcopy(g._NATIVE_TA_OOF_F2_DESIGN)
    owner.GEN4_DESIGN = copy.deepcopy(g._NATIVE_TA_OOF_GEN4_DESIGN)
    owner.run_prefixes = lambda fold: dict(g._native_ta_oof_prefixes(fold))
    owner.role = role; owner.execution = g._native_ta_oof_execution; owner.limits = lambda p: limits(p['kind'], p.get('fold_id', 'F1'))
    def inspect(**kw): events.append(('metadata', kw)); return bound
    owner.inspect = inspect
    monkeypatch.setitem(sys.modules, MODULE, owner); monkeypatch.setattr(audit_package, MODULE.rsplit('.', 1)[1], owner, raising=False)
    monkeypatch.chdir(REPO); monkeypatch.setattr(sys, 'executable', str(REPO / '.venv/bin/python'))
    monkeypatch.setattr(sys, 'argv', [str(REPO / 'gx1/audit/native_future_state_oof_campaign_v1.py'), '--oof-plan-json', path, '--oof-plan-sha256', SHA] + (['--preflight'] if preflight else []))
    for key in list(os.environ):
        if key.startswith(('GX1_NATIVE_', 'GX1_TRAINER_', 'GX1_POWER_BENCHMARK_')): monkeypatch.delenv(key)
    cpu = kind in ('data', 'meta', 'readout'); ex = g._native_ta_oof_execution(kind, fold_id)
    env = {PREFIX: 'true', PREFIX + '_KIND': kind, PREFIX + '_PLAN_JSON': path, PREFIX + '_PLAN_SHA256': SHA,
        CPU_FLAG: str(cpu).lower(), 'GX1_CAPPED_CLASS': 'producer' if cpu else 'trainer', 'GX1_CUDA_PRODUCER_GUARD': 'false',
        'GX1_TRAINER_DEVICE': 'cpu' if cpu else 'cuda', 'GX1_TRAINER_EXECUTION_MODE': 'canonical',
        'GX1_CAPPED_MEMORY_BYTES': str(20 * 1024**3), 'GX1_CAPPED_SWAP_BYTES': str(512 * 1024**2), 'GX1_CAPPED_TASKS_MAX': '128',
        'GX1_POWER_BENCHMARK_SCOPE_JSON': '', 'GX1_POWER_BENCHMARK_SCOPE_SHA256': ''}
    fields = {'MAX_WALL_SECONDS': ex['outer_seconds'], 'MODEL_MAX_WALL_SECONDS': ex['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED': 'false', 'GPU_INDEX': 0, 'GPU_MAX_POWER_LIMIT_W': 250, 'GPU_MAX_POWER_DRAW_W': 250,
        'GPU_MAX_CORE_TEMP_C': 75, 'GPU_MAX_MEMORY_TEMP_C': 80, 'GPU_MAX_MEMORY_USED_MIB': 12288, 'GPU_MONITOR_INTERVAL_SECONDS': 1,
        'CPU_MAX_TEMP_C': 80, 'CPU_MAX_PACKAGE_POWER_W': 125, 'HOST_MIN_AVAILABLE_MEMORY_BYTES': 8589934592, 'HOST_MIN_COMMIT_HEADROOM_BYTES': 8589934592}
    env.update({'GX1_TRAINER_' + k: str(v) for k, v in fields.items()})
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'): env[key] = '1' if cpu else '8'
    env.update({'ARROW_NUM_THREADS': '1', 'POLARS_MAX_THREADS': '1'})
    for key, value in env.items(): monkeypatch.setenv(key, value)
    kernel = {'memory_max': 20 * 1024**3, 'memory_high': 20 * 1024**3, 'swap': 512 * 1024**2, 'pids': 128}
    def cgroup(**kw): events.append(('kernel', kw['max_memory_bytes'], kw['max_pids'])); return kernel
    monkeypatch.setattr(g, '_require_capped_cgroup_limits', cgroup)
    monkeypatch.setattr(g, 'require_capped_lock_ancestry', lambda: events.append(('FD9',)) or {'verified': True})
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(8 if cpu else 19)))
    monkeypatch.setattr(g, 'require_guarded_cuda_trainer_execution', lambda: events.append(('GPU_owner',)) or {'verified': True})
    actual_read = g._native_v3_development_read
    def read(path, digest=None):
        if path == design['path']:
            value = {'run_prefixes': dict(prefixes), 'GPU_power_target_W': 200, 'fold_id': fold_id}
            if fold_id in ('F3', 'F4') or fold_id is None:
                value.update(run_prefixes_by_fold={f: dict(g._native_ta_oof_prefixes(f)) for f in ('F3', 'F4')},
                    outer_seconds_by_fold={f: {k: g._native_ta_oof_execution(k, f)['outer_seconds'] for k in g._native_ta_oof_prefixes(f)} for f in ('F3', 'F4')},
                    meta_run_prefix='NATIVE_TA_OOF_META_FIT', meta_run_id='NATIVE_TA_OOF_META_FIT_20261201_001', meta_outer_seconds=1800)
            return value
        return actual_read(path, digest)
    monkeypatch.setattr(g, '_native_v3_development_read', read)
    monkeypatch.setattr(g, '_native_ta_accuracy_bias_evaluation_power_proof', lambda b: events.append(('signed_and_NVML_200W',)) or {'exact_power_verified_before_NN': True, 'target_power_limit_w': 200})
    return bound, events, owner, kernel


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('preflight', [False, True])
def test_exact_stage_role_count_authority_and_existing_power_guard(monkeypatch, kind, preflight):
    bound, events, _, _ = fixture(monkeypatch, kind, preflight)
    proof = g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)
    assert events[0][0] == 'metadata' and events[0][1]['admitted'] is (not preflight)
    assert proof['kind'] == kind and proof['role'] == role(kind)
    assert proof['training_authority_granted'] is (kind not in ('data', 'initial') and not preflight)
    assert proof['prefix_statistics_fit_authority_granted'] is (kind == 'data' and not preflight)
    assert proof['scientific_fit_authority_granted'] is (kind in ('c1', 'c2', 'o1', 'o2') and not preflight)
    assert proof['main_fit_authority_granted'] is proof['calibration_fit_authority_granted'] is False
    assert events[-1] == ('signed_and_NVML_200W',)
    if kind == 'data': assert events[1:3] == [('kernel', 20 * 1024**3, 128), ('FD9',)]
    else: assert events[1] == ('GPU_owner',)


@pytest.mark.parametrize('sequence', [1, 7, 999])
def test_only_positive_three_digit_sequence_is_accepted(monkeypatch, sequence):
    fixture(monkeypatch, 'initial', sequence=sequence)
    assert g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)['kind'] == 'initial'


@pytest.mark.parametrize('fault', ['extra', 'relative', 'wrong_module', 'old_flag', 'wrong_SHA', 'zero_sequence', 'four_digit_sequence', 'other_prefix', 'role', 'kind', 'design', 'output', 'resource'])
def test_CLI_identity_role_design_and_exact_resource_reject_before_capacity(monkeypatch, fault):
    b, events, _, _ = fixture(monkeypatch)
    if fault == 'extra': sys.argv.append('--continue')
    elif fault == 'relative': sys.argv[2] = 'configs/research/' + Path(sys.argv[2]).name
    elif fault == 'wrong_module': sys.argv[0] = str(REPO / 'gx1/audit/native_frozen_pool_qualification_v1.py')
    elif fault == 'old_flag': sys.argv[1] = '--pool-qualification-plan-json'
    elif fault == 'wrong_SHA': sys.argv[4] = 'b' * 64
    elif fault == 'zero_sequence': sys.argv[2] = sys.argv[2].replace('_001.json', '_000.json')
    elif fault == 'four_digit_sequence': sys.argv[2] = sys.argv[2].replace('_001.json', '_0001.json')
    elif fault == 'other_prefix': sys.argv[2] = str(REPO / 'configs/research/NATIVE_TA_TWO_NN_PARITY_20261201_002.json')
    elif fault == 'role': b['role'] = 'scientific_fit'
    elif fault == 'kind': b['plan_value']['kind'] = 'c1'
    elif fault == 'design': b['plan_value']['source_design'] = {'path': '/tmp/other', 'sha256': SHA}
    elif fault == 'output': b['output_root'] = '/tmp/other'
    else: b['plan_value']['execution']['outer_seconds'] += 1
    with pytest.raises(RuntimeError, match='OOF_'): g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)
    assert not any(x[0] in ('kernel', 'FD9', 'GPU_owner', 'signed_and_NVML_200W') for x in events)


@pytest.mark.parametrize('kind', ['data', 'initial', 'warm', 'cold', 'c1'])
@pytest.mark.parametrize('key,value', [('TEST_rows', 1), ('M1_rows', 1), ('GC_rows', 1), ('calibration_fits', 1),
    ('optimizer_steps', True), ('optimizer_steps', 0.0), ('normalization_fits', 5), ('prior_fits', 5)])
def test_wrong_counts_types_or_forbidden_work_reject_before_capacity(monkeypatch, kind, key, value):
    b, events, _, _ = fixture(monkeypatch, kind); b['plan_value']['limits'][key] = value
    with pytest.raises(RuntimeError, match='OOF_'): g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)
    assert len(events) == 1


@pytest.mark.parametrize('kind', KINDS)
def test_optimizer_ceiling_still_blocks_even_if_metadata_owner_repeats_a_bad_budget(monkeypatch, kind):
    b, events, owner, _ = fixture(monkeypatch, kind)
    owner.limits = lambda p: dict(p['limits'])
    b['plan_value']['limits']['optimizer_steps'] += 1
    with pytest.raises(RuntimeError, match='FINITE_OPTIMIZER_BOUND'):
        g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)
    assert len(events) == 1


@pytest.mark.parametrize('key,value', [(PREFIX + '_UNKNOWN', 'false'), (PREFIX + '_KIND', 'c1'), (CPU_FLAG, 'false'),
    ('GX1_NATIVE_FROZEN_POOL_CPU_REVIEW', 'true'), ('GX1_NATIVE_TA_STRUCTURED_CALIBRATION', 'true'),
    ('GX1_NATIVE_TA_BATCH_ORDER', 'true'), ('GX1_CUDA_PRODUCER_GUARD', 'true'), ('GX1_CAPPED_TASKS_MAX', '256'),
    ('GX1_CAPPED_MEMORY_BYTES', str(21 * 1024**3)), ('OMP_NUM_THREADS', '8'), ('GX1_TRAINER_MAX_WALL_SECONDS', '1801'),
    ('GX1_TRAINER_CPU_MAX_TEMP_C', '81'), ('GX1_TRAINER_GPU_MAX_POWER_DRAW_W', '251'), ('GX1_POWER_BENCHMARK_SCOPE_JSON', '/tmp/scope')])
def test_data_exception_cannot_borrow_old_flag_or_relax_capacity_vitals(monkeypatch, key, value):
    _, events, _, _ = fixture(monkeypatch); monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match='OOF_'): g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)
    assert len(events) == 1


@pytest.mark.parametrize('fault', ['affinity', 'kernel', 'lock', 'power'])
def test_actual_cpu_kernel_lock_and_fresh_power_proof_remain_required(monkeypatch, fault):
    _, _, _, kernel = fixture(monkeypatch)
    def reject(*a, **kw): raise RuntimeError('EXPLICIT_' + fault)
    if fault == 'affinity': monkeypatch.setattr(os, 'sched_getaffinity', lambda _: set(range(19)))
    elif fault == 'kernel': kernel['pids'] = 64
    elif fault == 'lock': monkeypatch.setattr(g, 'require_capped_lock_ancestry', reject)
    else: monkeypatch.setattr(g, '_native_ta_accuracy_bias_evaluation_power_proof', reject)
    with pytest.raises(RuntimeError): g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)


def test_cuda_still_uses_exact_existing_canonical_environment(monkeypatch):
    fixture(monkeypatch, 'initial'); monkeypatch.setattr(g, 'require_guarded_cuda_trainer_execution', REAL_GPU)
    assert g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)['kind'] == 'initial'
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    with pytest.raises(RuntimeError): g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)


@pytest.mark.parametrize('fold_id,kind', [(f, k) for f in ('F1', 'F2', 'F3', 'F4', None) for k in g._native_ta_oof_prefixes(f)])
@pytest.mark.parametrize('preflight', [False, True])
def test_shell_matcher_uses_same_exact_prefixes_and_canonical_file_hash(tmp_path, kind, preflight, fold_id):
    script = (REPO / 'scripts/gx1_capped_run.sh').read_text(); begin = '# BEGIN GX1 NATIVE TA OOF CAMPAIGN 20261201 001 ROUTE\n'
    fragment = script.split(begin, 1)[1].split('configure_native_ta_oof_campaign()', 1)[0]
    prefixes = g._native_ta_oof_prefixes(fold_id)
    name = prefixes[kind] + '_20261201_001'; folder = tmp_path / 'configs/research'; folder.mkdir(parents=True)
    path = folder / (name + '.json'); path.write_text('{}\n'); digest = hashlib.sha256(path.read_bytes()).hexdigest()
    argv = [str(tmp_path / '.venv/bin/python'), '-m', MODULE, '--oof-plan-json', str(path), '--oof-plan-sha256', digest] + (['--preflight'] if preflight else [])
    prefix = 'set -eu\nREPO_ROOT=' + shlex.quote(str(tmp_path)) + '\nCANONICAL_TRAINER_PYTHON=' + shlex.quote(str(tmp_path / '.venv/bin/python')) + '\n' + fragment
    result = subprocess.run(['bash', '-c', prefix + '\nmatches_bound_native_ta_oof_campaign ' + shlex.join(argv)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    path.write_text('{"changed":true}\n')
    result = subprocess.run(['bash', '-c', prefix + '\nmatches_bound_native_ta_oof_campaign ' + shlex.join(argv)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0


@pytest.mark.parametrize('kind', tuple(g._NATIVE_TA_OOF_F2_PREFIXES))
@pytest.mark.parametrize('preflight', [False, True])
def test_F2_exact_stage_fold_resources_and_authority(monkeypatch, kind, preflight):
    bound, events, _, _ = fixture(monkeypatch, kind, preflight, fold_id='F2')
    proof = g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)
    assert proof['fold_id'] == 'F2' and proof['kind'] == kind
    assert proof['scientific_fit_authority_granted'] is (kind in ('c1', 'c2', 'o1', 'o2') and not preflight)
    assert proof['prefix_statistics_fit_authority_granted'] is False
    assert events[1] == ('GPU_owner',)
    assert bound['plan_value']['execution']['outer_seconds'] == {
        'initial': 3660, 'warm': 900, 'cold': 900, 'c1': 4860, 'o1': 4860, 'c2': 5460, 'o2': 5460}[kind]


@pytest.mark.parametrize('kind', tuple(g._NATIVE_TA_OOF_F2_PREFIXES))
def test_F2_optimizer_ceiling_is_independent_of_metadata_owner(monkeypatch, kind):
    b, events, owner, _ = fixture(monkeypatch, kind, fold_id='F2')
    owner.limits = lambda p: dict(p['limits'])
    b['plan_value']['limits']['optimizer_steps'] += 1
    with pytest.raises(RuntimeError, match='FINITE_OPTIMIZER_BOUND'):
        g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)
    assert len(events) == 1


@pytest.mark.parametrize('fault', ['F1_fold', 'missing_fold', 'wrong_design', 'old_wall', 'F3_name', 'F4_name'])
def test_F2_cannot_borrow_F1_metadata_or_open_later_folds(monkeypatch, fault):
    b, events, _, _ = fixture(monkeypatch, 'c1', fold_id='F2')
    p = b['plan_value']
    if fault == 'F1_fold': p['fold_id'] = 'F1'
    elif fault == 'missing_fold': del p['fold_id']
    elif fault == 'wrong_design': p['source_design'] = copy.deepcopy(g._NATIVE_TA_OOF_DESIGN)
    elif fault == 'old_wall': p['execution'] = g._native_ta_oof_execution('c1')
    else: sys.argv[2] = sys.argv[2].replace('_F2_', '_' + fault[:2] + '_')
    with pytest.raises(RuntimeError, match='OOF_'):
        g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)
    assert not any(x[0] in ('GPU_owner', 'signed_and_NVML_200W') for x in events)


@pytest.mark.parametrize('kind,fold_id', [('data', 'F2'), ('data', 'F3'), ('data', 'F4'), ('initial', 'F5'), ('readout', 'F2'), ('meta', 'F3')])
def test_no_prefix_rebuild_or_undeclared_kind_fold_execution(kind, fold_id):
    with pytest.raises(RuntimeError, match='OOF_'):
        g._native_ta_oof_execution(kind, fold_id)


@pytest.mark.parametrize('fold_id,kind', [(f, k) for f in ('F1', 'F2', 'F3', 'F4', None) for k in g._native_ta_oof_prefixes(f)])
def test_shell_configuration_keeps_matching_walls_and_hardware(tmp_path, fold_id, kind):
    script = (REPO / 'scripts/gx1_capped_run.sh').read_text()
    fragment = script.split('# BEGIN GX1 NATIVE TA OOF CAMPAIGN 20261201 001 ROUTE\n', 1)[1].split('# END GX1 NATIVE TA OOF CAMPAIGN 20261201 001 ROUTE', 1)[0]
    output_parent = tmp_path / 'outputs'; output_parent.mkdir()
    fragment = fragment.replace('local output="/home/andre2/GX1_RUNS/$name"', 'local output="' + str(output_parent) + '/$name"')
    prefixes = g._native_ta_oof_prefixes(fold_id)
    name = prefixes[kind] + '_20261201_001'
    folder = tmp_path / 'configs/research'; folder.mkdir(parents=True)
    path = folder / (name + '.json'); path.write_text('{}\n')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    python = str(tmp_path / '.venv/bin/python')
    setup = 'set -eu\nREPO_ROOT=' + shlex.quote(str(tmp_path)) + '\nCANONICAL_TRAINER_PYTHON=' + shlex.quote(python)
    job_class = 'producer' if kind in ('data', 'meta', 'readout') else 'trainer'
    setup += '\nMEM=20G; SWAP=512M; ATTENDED_SMOKE=false; CUDA_PRODUCER_GUARD=false; POWER_BENCHMARK_SCOPE_JSON=; POWER_BENCHMARK_SCOPE_SHA256=; JOB_CLASS=' + job_class + '\n'
    argv = [python, '-m', MODULE, '--oof-plan-json', str(path), '--oof-plan-sha256', digest]
    suffix = '\nconfigure_native_ta_oof_campaign ' + shlex.join(argv)
    suffix += '\nprintf "%s %s %s %s %s %s %s" "$TRAINER_MAX_WALL_SECONDS" "$TRAINER_MODEL_MAX_WALL_SECONDS" "$TRAINER_GPU_MAX_POWER_DRAW_W" "$TRAINER_GPU_MAX_CORE_TEMP_C" "$TRAINER_GPU_MAX_MEMORY_USED_MIB" "$TRAINER_HOST_MIN_AVAILABLE_MEMORY_BYTES" "$TRAINER_HOST_MIN_COMMIT_HEADROOM_BYTES"'
    result = subprocess.run(['bash', '-c', setup + '\n' + fragment + suffix], cwd=tmp_path, capture_output=True, text=True)
    expected = g._native_ta_oof_execution(kind, fold_id)
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{expected['outer_seconds']} {expected['internal_seconds']} 250 75 12288 8589934592 8589934592"


@pytest.mark.parametrize('name', ['NATIVE_TA_OOF_F2_DATA_20261201_001', 'NATIVE_TA_OOF_F5_INITIAL_20261201_001', 'NATIVE_TA_OOF_F2_READOUT_20261201_001', 'NATIVE_TA_OOF_META_FIT_20261201_002'])
def test_shell_rejects_data_rebuild_and_undeclared_fold_or_meta_names(name):
    script = (REPO / 'scripts/gx1_capped_run.sh').read_text()
    fragment = script.split('# BEGIN GX1 NATIVE TA OOF CAMPAIGN 20261201 001 ROUTE\n', 1)[1].split('matches_bound_native_ta_oof_campaign()', 1)[0]
    result = subprocess.run(['bash', '-c', fragment + '\nnative_ta_oof_kind_for_name ' + shlex.quote(name)], capture_output=True, text=True)
    assert result.returncode != 0 and not result.stdout


@pytest.mark.parametrize('fold_id,kind', [(f, k) for f in ('F3', 'F4', None) for k in g._native_ta_oof_prefixes(f)])
@pytest.mark.parametrize('preflight', [False, True])
def test_GEN4_exact_role_resources_and_authority(monkeypatch, fold_id, kind, preflight):
    b, events, _, _ = fixture(monkeypatch, kind, preflight, fold_id=fold_id)
    proof = g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)
    cpu = kind in ('meta', 'readout')
    assert proof['fold_id'] == fold_id and proof['role'] == role(kind)
    assert proof['calibration_fit_authority_granted'] is (kind == 'meta' and not preflight)
    assert proof['evaluation_authority_granted'] is (kind in ('initial', 'meta', 'readout') and not preflight)
    assert proof['training_authority_granted'] is (kind in ('warm', 'cold', 'c1', 'c2', 'o1', 'o2') and not preflight)
    assert proof['prefix_statistics_fit_authority_granted'] is proof['main_fit_authority_granted'] is False
    if cpu: assert events[1:3] == [('kernel', 20 * 1024**3, 128), ('FD9',)]
    else: assert events[1] == ('GPU_owner',)
    assert b['plan_value']['execution'] == g._native_ta_oof_execution(kind, fold_id)


@pytest.mark.parametrize('fold_id', ['F3', 'F4'])
@pytest.mark.parametrize('kind', ['initial', 'warm', 'cold', 'c1', 'c2', 'o1', 'o2', 'readout'])
@pytest.mark.parametrize('fault', ['missing', 'mismatch', 'bad_sha'])
def test_later_fold_requires_explicit_same_meta_seal_before_capacity(monkeypatch, fold_id, kind, fault):
    b, events, _, _ = fixture(monkeypatch, kind, fold_id=fold_id)
    p = b['plan_value']
    if fault == 'missing': del p['meta_seal']
    elif fault == 'mismatch': p['inputs']['meta_seal'] = {'path': '/tmp/other.json', 'sha256': 'c' * 64}
    else:
        p['meta_seal']['sha256'] = 'bad'
        p['inputs']['meta_seal'] = copy.deepcopy(p['meta_seal'])
    with pytest.raises(RuntimeError, match='PREBOUND_META_SEAL'):
        g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)
    assert not any(x[0] in ('kernel', 'GPU_owner', 'signed_and_NVML_200W') for x in events)


@pytest.mark.parametrize('fold_id', ['F3', 'F4'])
def test_later_fold_optimizer_caps_do_not_trust_repeated_metadata_budget(monkeypatch, fold_id):
    b, events, owner, _ = fixture(monkeypatch, 'c1', fold_id=fold_id)
    owner.limits = lambda p: dict(p['limits'])
    b['plan_value']['limits']['optimizer_steps'] += 1
    with pytest.raises(RuntimeError, match='FINITE_OPTIMIZER_BOUND'):
        g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)
    assert len(events) == 1


@pytest.mark.parametrize('kind,fold_id', [('meta', None), ('readout', 'F3'), ('readout', 'F4')])
@pytest.mark.parametrize('key,value', [('calibration_fits', 2), ('fitted_parameters', 34), ('normalization_fits', 1),
    ('prior_fits', 1), ('model_constructions', 1), ('model_forwards', 1), ('feature_cache_payload_loads', 1),
    ('checkpoint_loads', 1), ('backward_calls', 1), ('optimizer_steps', 1)])
def test_CPU_meta_and_readout_cannot_borrow_NN_or_extra_fit_authority(monkeypatch, kind, fold_id, key, value):
    b, events, owner, _ = fixture(monkeypatch, kind, fold_id=fold_id)
    owner.limits = lambda p: dict(p['limits'])
    b['plan_value']['limits'][key] = value
    with pytest.raises(RuntimeError, match='OOF_'):
        g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)
    assert not any(x[0] in ('kernel', 'GPU_owner', 'signed_and_NVML_200W') for x in events)


def test_meta_run_is_one_exact_declared_id(monkeypatch):
    fixture(monkeypatch, 'meta', fold_id=None)
    sys.argv[2] = sys.argv[2].replace('_001.json', '_002.json')
    with pytest.raises(RuntimeError, match='EXACT_CLI'):
        g.require_native_ta_oof_campaign_execution(plan_sha256=SHA)
