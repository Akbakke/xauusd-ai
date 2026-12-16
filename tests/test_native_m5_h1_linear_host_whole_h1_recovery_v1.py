from copy import deepcopy

import pytest

from gx1.audit import native_m5_h1_linear_host_v1 as boot


@pytest.fixture
def recovery_case(monkeypatch):
    ctx = boot.WHOLE_H1_SCI_RECOVERY_BOOT
    commit = 'a' * 40
    q = {'path': str(ctx.qual_path), 'sha256': 'b' * 64}
    previous = {'status': 'COMPLETE', 'exit_code': 0, 'test_data_used': False}
    previous_boot = {'status': 'PASS_NEW_PHYSICAL_BOOT_QUALIFIED', 'name': boot.WHOLE_H1_SCI_NAME,
                     'source_commit': 'c' * 40, 'after': {'physical_windows_boot_id': 74}}
    base = boot.WHOLE_H1_SCI_RECOVERY_PLAN
    claim = boot.WHOLE_H1_SCI_RECOVERY_CLAIM
    stopped = boot.WHOLE_H1_SCI_RECOVERY_STOP
    receipt = boot.WHOLE_H1_SCI_RECOVERY_FINAL
    plan = {'name': previous_boot['name'], 'role': 'scientific', 'source_commit': previous_boot['source_commit'],
            'previous_terminal': ctx.previous_terminal, 'reboot': ctx.previous_boot}
    refs = {key: {'path': f'/fixtures/{key}', 'sha256': letter * 64}
            for key, letter in zip(('policy', 'guard', 'launcher', 'stdio', 'preflight', 'source', 'manifest', 'archive'),
                                   'def01234', strict=True)}
    stop = {'schema_version': 'gx1_whole_h1_scientific_external_guard_stop_v1', 'plan': base, 'claim': claim,
            'status': 'FAILED_CONSUMED_HARDWARE_GUARD', 'outer_exit_code': 75, 'active_policy': refs['policy'],
            'guard_log': refs['guard'], 'launcher_log': refs['launcher'], 'trainer_stdio_log': refs['stdio'],
            'guard_stop_line': '2026-12-16T02:52:36Z event=stop reason=power_draw pid=2970 stage=canonical',
            'draw_stop_w': 210, 'board_limit_w': 200, 'peak_draw_w': 277.79, 'source_unchanged': True,
            'child_process_and_cgroup_absent': True, 'worker_terminal_present': False, 'worker_result_present': False,
            'relaunch_allowed': False, 'TEST_authorized': False, 'optimizer_updates': None,
            'remaining_invocations': 0, 'published_checkpoints': 0}
    archive = {'plan': base, 'name': previous_boot['name'], 'label': 'GUARD_STOP_FINAL',
               'manifest': refs['manifest'], 'archive': refs['archive'], 'members_verified': 9,
               'storage_scope': 'local_3090', 'separate_disk': False,
               'independent_member_readback': True, 'fsync_file_and_parent': True}
    manifest = {key: archive[key] for key in ('plan', 'name', 'label')}
    manifest['members'] = [dict(ref) for ref in (base, stopped, claim, *(refs[key] for key in (
        'policy', 'guard', 'launcher', 'stdio', 'preflight', 'source')))]
    records = {binding['path']: value for binding, value in (
        (q, {'source_commit': commit, 'status': 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS',
             'cases_passed': 1, 'real_models_or_data_loaded': False}),
        (ctx.previous_terminal, previous), (ctx.previous_boot, previous_boot),
        (boot.WHOLE_H1_SCI_BOOT.previous_boot, {'status': 'PASS_NEW_PHYSICAL_BOOT_QUALIFIED'}),
        (base, plan), (stopped, stop), (claim, {'plan': base, 'policy': refs['policy'],
         'execution': {'guard_log_path': refs['guard']['path']}, 'remaining_invocations': 0}),
        (receipt, archive), (refs['manifest'], manifest))}
    monkeypatch.setattr(boot.host, 'read', lambda ref, expected=None: records[ref['path']])
    monkeypatch.setattr(boot.host, 'file_ref', lambda path: refs['archive'])
    monkeypatch.setattr(boot, 'collector_identity', lambda context: (q, {'qualified_collector': q}))
    return ctx, commit, q, records


def test_science_recovery_keeps_real_cold_terminal_and_only_new_scope_binds_failure(recovery_case):
    context, commit, qual, _ = recovery_case
    original = boot.WHOLE_H1_SCI_BOOT
    scope = boot.build_scope(commit, qual, context=context)
    old_scope = boot.build_scope(commit, qual, context=original)
    assert scope['previous_terminal'] == old_scope['previous_terminal'] == original.previous_terminal
    assert scope['previous_boot'] == context.previous_boot != old_scope['previous_boot']
    assert scope['recovery_from'] == {'guard_stop': boot.WHOLE_H1_SCI_RECOVERY_STOP,
                                      'archive': boot.WHOLE_H1_SCI_RECOVERY_FINAL,
                                      'claim': boot.WHOLE_H1_SCI_RECOVERY_CLAIM}
    assert scope['native_training_authority'] is scope['TEST_authorized'] is False
    assert 'recovery_from' not in old_scope
    assert boot._whole_h1_context(context) and boot._aux0_defender_context(context)


def test_recovery_rejects_wrong_old_boot_even_with_complete_cold(recovery_case):
    context, commit, qual, records = recovery_case
    records[context.previous_boot['path']]['after']['physical_windows_boot_id'] = 73
    with pytest.raises(ValueError, match='RECOVERY_BOOT_74_AND_COLD'):
        boot.build_scope(commit, qual, context=context)


@pytest.mark.parametrize('field,value', [('worker_terminal_present', True), ('remaining_invocations', 1),
                                       ('published_checkpoints', 1), ('optimizer_updates', 0)])
def test_recovery_rejects_unmatched_consumed_guard_stop(recovery_case, field, value):
    context, commit, qual, records = recovery_case
    records[boot.WHOLE_H1_SCI_RECOVERY_STOP['path']][field] = value
    with pytest.raises(ValueError, match='RECOVERY_EXACT_CONSUMED_GUARD_STOP'):
        boot.build_scope(commit, qual, context=context)


def test_recovery_rejects_archive_without_original_claim(recovery_case):
    context, commit, qual, records = recovery_case
    archive = records[boot.WHOLE_H1_SCI_RECOVERY_FINAL['path']]
    manifest = records[archive['manifest']['path']]
    manifest['members'][2]['sha256'] = '5' * 64
    with pytest.raises(ValueError, match='RECOVERY_EXACT_FAILED_ARCHIVE'):
        boot.build_scope(commit, qual, context=context)


def test_recovery_requires_closed_prior_lane_in_both_policy_views(monkeypatch):
    context = boot.WHOLE_H1_SCI_RECOVERY_BOOT
    failed = {'state': 'FAILED_CONSUMED', 'plan': boot.WHOLE_H1_SCI_RECOVERY_PLAN,
              'claim': boot.WHOLE_H1_SCI_RECOVERY_CLAIM, 'guard_stop': boot.WHOLE_H1_SCI_RECOVERY_STOP,
              'failed_FINAL_receipt': boot.WHOLE_H1_SCI_RECOVERY_FINAL, 'postboot_proof': context.previous_boot,
              'observed_boot': 74, 'checkpoint_count': 0, 'remaining_invocations': 0,
              'terminal': None, 'result': None, 'training_authorized': False, 'TEST_authorized': False,
              'execution_authorized': False, 'scientific_fit_authorized': False, 'research_fit_authorized': False,
              'relaunch_allowed': False}
    scope = {'path': str(context.scope_path), 'sha256': 'f' * 64}
    old_key = boot.WHOLE_H1_SCI_BOOT.policy_key
    lane = {'host_scope': scope, 'training_authorized': False, 'TEST_authorized': False}
    node = {'active_stage': None, 'active_plan': None, context.policy_key: lane, old_key: deepcopy(failed)}
    current = {'active_stage': None, 'active_plan': None, 'latest_terminal': context.previous_terminal,
               'direction_low_adverse_work': node}
    policy = {**dict.fromkeys(boot.host.FLAGS, False), 'current_work': current, old_key: failed}
    bound = {'path': str(boot.POLICY), 'sha256': '0' * 64}
    monkeypatch.setattr(boot.host, 'file_ref', lambda path: bound)
    monkeypatch.setattr(boot.host, 'read', lambda ref, expected: policy)
    assert boot.closed_policy(scope, context=context) == bound
    node[old_key]['remaining_invocations'] = 1
    with pytest.raises(ValueError, match='RECOVERY_PREVIOUS_POLICY_CONSUMED'):
        boot.closed_policy(scope, context=context)
