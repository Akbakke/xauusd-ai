from pathlib import Path
import hashlib
import json
import subprocess
import pytest
from scripts.collect_gx1_handover_readonly import current_status, next_run_readiness


def _git(repo, *args):
    return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()


@pytest.fixture
def fixture(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    _git(repo, 'init', '-q', '-b', 'work/gx1-current')
    _git(repo, 'config', 'user.name', 'Fixture')
    _git(repo, 'config', 'user.email', 'fixture@example.invalid')
    (repo / 'source.txt').write_text('source\n')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '-qm', 'fixture')
    return repo


def _policy(repo):
    source=Path(__file__).resolve().parents[1]
    p=json.loads((source/'NEXT_RUN_POLICY.json').read_text())
    # Historical fixtures do not inherit the live 20-step review or its paths.
    p.pop('native_twenty_step_qualification_20261123_001', None)
    p['canonical_source_repo']=str(repo)
    original=repo/'docs/ORIGINAL_PROJECT_GOAL.md'
    original.parent.mkdir(parents=True, exist_ok=True)
    original.write_text('Original fixture request: M5 Entry, all genuine indicators.\n')
    p['original_project_goal']={'path':str(original),'sha256':hashlib.sha256(original.read_bytes()).hexdigest()}
    # This fixture intentionally owns the historical joint profile after replacing
    # current_work; the live policy may now declare an explicit Entry-only scope.
    p['required_val_profile']={'policy_batch_size':256,'cpu_pipeline_workers':8,
                               'max_wall_seconds':10800,'progress_interval_forwards':64}
    terminal = repo.parent / 'terminal.json'
    terminal.write_text(json.dumps({'exit_code': 1, 'source_unchanged': True, 'test_data_used': False}))
    p['current_work'] = {
        'latest_terminal': {'path': str(terminal), 'sha256': hashlib.sha256(terminal.read_bytes()).hexdigest()},
        'terminal_exit_code': 1, 'source_unchanged_at_terminal': True,
        'full_benchmark_completed': False, 'sampler_selected': False,
    }
    p['required_evidence']={role:None for role in ('risk_objective','checkpoint_transition','learning_calibration',
                                                 'gpu_batch256_parity','end_to_end_throughput','resume_equivalence')}
    clock=repo/'clock.ps1';clock.write_text('fixture')
    p['gpu_clock_launcher']={'path':str(clock),'sha256':hashlib.sha256(clock.read_bytes()).hexdigest()}
    path=repo/'NEXT_RUN_POLICY.json';path.write_text(json.dumps(p))
    _git(repo,'add','.');_git(repo,'commit','-qm','policy fixture')
    return path,p


def test_current_terminal_replaces_historical_checkpoint_selection(fixture, monkeypatch):
    repo = fixture
    _policy(repo)
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    out = current_status(repo)
    assert out['latest_terminal_receipt']['exit_code'] == 1
    assert out['process_observation'] == 'NO_CURRENT_PYTHON_WORKLOAD_OBSERVED'
    assert not out['current_work']['full_benchmark_completed']
    assert not out['current_work']['sampler_selected']
    assert 'checkpoint' not in out
    assert out['test_accessed'] is False and out['state_payload_rehashed'] is False


def test_missing_test_witness_observes_failed_exit_but_blocks_any_native_readiness(fixture, monkeypatch):
    repo = fixture
    path, policy = _policy(repo)
    terminal = Path(policy['current_work']['latest_terminal']['path'])
    terminal.write_text(json.dumps({'exit_code': 1, 'source_unchanged': True}))
    policy['current_work']['latest_terminal']['sha256'] = hashlib.sha256(terminal.read_bytes()).hexdigest()
    path.write_text(json.dumps(policy))
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness',
                        lambda _: {'decision': 'READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES',
                                   'blocked_reasons': []})
    out = current_status(repo)
    assert out['latest_terminal_receipt'] == {'exit_code': 1, 'source_unchanged': True}
    assert out['latest_terminal_evidence_gaps'] == ['test_data_used_field_missing']
    assert out['next_run']['decision'] == 'BLOCKED'
    assert out['next_run']['blocked_reasons'] == ['latest_failed_terminal_test_isolation_unproven']


def _completed_research_terminal(repo):
    path, policy = _policy(repo)
    work = policy['current_work']
    terminal = Path(work['latest_terminal']['path'])
    value = {'exit_code': 0, 'status': 'COMPLETE', 'research_fit_completed': True,
             'native_training_started': False, 'test_accessed': False}
    terminal.write_text(json.dumps(value))
    work['latest_terminal']['sha256'] = hashlib.sha256(terminal.read_bytes()).hexdigest()
    work['terminal_exit_code'] = 0
    work['source_unchanged_at_terminal'] = None
    work['gc_m5_trade_probe_007'] = {
        'terminal_path': str(terminal), 'terminal_sha256': work['latest_terminal']['sha256'],
        'completed_invocations': 1, 'execution_authorized': False, 'relaunch_authorized': False,
    }
    path.write_text(json.dumps(policy))
    return path, policy, terminal, value


def test_bound_research_receipt_preserves_unknown_source_and_blocks_readiness(fixture, monkeypatch):
    _, _, terminal, value = _completed_research_terminal(fixture)
    before = terminal.read_bytes()
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness',
                        lambda _: {'decision': 'READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES',
                                   'blocked_reasons': []})
    out = current_status(fixture)
    assert terminal.read_bytes() == before
    assert out['latest_terminal_receipt'] == value
    assert out['latest_terminal_evidence_gaps'] == ['source_unchanged_field_missing']
    assert out['next_run']['decision'] == 'BLOCKED'
    assert out['next_run']['blocked_reasons'] == ['latest_research_terminal_source_witness_missing']


@pytest.mark.parametrize('mutation', ['unbound', 'native_fit', 'test_access', 'source_claim',
                                      'conflicting_test_witness', 'incomplete', 'relaunch'])
def test_research_receipt_cannot_bypass_native_terminal_guards(fixture, mutation):
    path, policy, terminal, value = _completed_research_terminal(fixture)
    work = policy['current_work']
    if mutation == 'native_fit':
        value['native_training_started'] = True
    elif mutation == 'test_access':
        value['test_accessed'] = True
    elif mutation == 'source_claim':
        work['source_unchanged_at_terminal'] = True
    elif mutation == 'conflicting_test_witness':
        value['test_data_used'] = True
    elif mutation == 'incomplete':
        value['status'] = 'RUNNING'
    elif mutation == 'relaunch':
        work['gc_m5_trade_probe_007']['relaunch_authorized'] = True
    terminal.write_text(json.dumps(value))
    work['latest_terminal']['sha256'] = hashlib.sha256(terminal.read_bytes()).hexdigest()
    work['gc_m5_trade_probe_007']['terminal_sha256'] = work['latest_terminal']['sha256']
    if mutation == 'unbound':
        work['gc_m5_trade_probe_007']['terminal_sha256'] = '0' * 64
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match='CURRENT_TERMINAL_STATE_MISMATCH'):
        current_status(fixture)


@pytest.mark.parametrize('exit_code,test_flag', [(0, 'absent'), (1, True), (1, None)])
def test_terminal_test_isolation_cannot_be_soft_passed(fixture, monkeypatch, exit_code, test_flag):
    repo = fixture
    path, policy = _policy(repo)
    terminal = Path(policy['current_work']['latest_terminal']['path'])
    value = {'exit_code': exit_code, 'source_unchanged': True}
    if test_flag != 'absent':
        value['test_data_used'] = test_flag
    terminal.write_text(json.dumps(value))
    policy['current_work']['terminal_exit_code'] = exit_code
    policy['current_work']['latest_terminal']['sha256'] = hashlib.sha256(terminal.read_bytes()).hexdigest()
    path.write_text(json.dumps(policy))
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    with pytest.raises(ValueError, match='CURRENT_TERMINAL_STATE_MISMATCH'):
        current_status(repo)


def _assert_current_direction_training_is_consumed(policy):
    work = policy['current_work']
    assert work['current_research_id'] == 'GX1_DIRECTION_LOW_ADVERSE_20261203_001'
    assert work['training_started'] is True
    for stage in ('m5_low_adverse_sci_20261205_001', 'm5_low_adverse_sci_20261206_001'):
        gate = policy[stage]
        assert gate['status'] == 'CLOSED_CONSUMED_COMPLETE'
        assert [gate[k] for k in ('max_invocations','claimed_invocations','completed_invocations','remaining_invocations')] == [1,1,1,0]
        for key in ('execution_authorized','training_authorized','TEST_authorized','relaunch_authorized'):
            assert gate[key] is False


def test_gc_source_resume_preserves_retraining_boundaries_and_gc_evidence():
    repo = Path(__file__).resolve().parents[1]
    policy = json.loads((repo / 'NEXT_RUN_POLICY.json').read_text())
    work = policy['current_work']
    gc = policy['gc_order_flow_research_20261006']
    execution = policy['native_v38_execution_20261005']
    prep = policy['native_v38_preparation_20261001']
    # This consumed source-admission owner remains closed independently of
    # the newer five-year TA preparation in current_work.
    active_gc = gc['continuous_source_admission_plan_004']
    assert active_gc == work['gc_continuous_source_plan_004']
    assert active_gc['training_authorized'] is False
    assert active_gc['test_authorized'] is False
    assert active_gc['execution_authorized'] is False
    assert active_gc['relaunch_authorized'] is False
    rebuild = policy['native_v38_rebuild_20261007']
    # The retained V38 evidence is historical; a later active goal owns current_work.
    assert Path(rebuild['run_root']).name == 'HISTORY2009W_NATIVE_V38_20261007'
    assert rebuild['run_root'] != prep['run_root']
    assert gc['indicator_removal_authorized'] is False
    assert gc['native_architecture_change_authorized'] is False
    _assert_current_direction_training_is_consumed(policy)
    # Consumed research keeps its scoped result while a later native goal owns
    # current status. Never project that old conclusion onto the new generation.
    assert gc['status'] != work['gc_goal_status']
    assert work['project_goal']['entry_timeframe'] == 'M5'
    assert work['native_gc_rebuild_20261017']['training_started'] is True
    assert work['native_gc_rebuild_20261017']['native_training_admitted'] is False
    current_main = policy['native_m5_ta_atr03_five_year_fit_20261120_001']
    assert current_main['main_training_started'] is False
    assert current_main['training_authorized'] is False
    assert current_main['test_authorized'] is False
    assert gc['goal_execution_requested'] is True
    assert gc['research_fit_authorized_after_qualification_and_frozen_recipe'] is False
    assert gc['source_fetch_authorized'] is False
    assert gc['free_source_investigation']['status'] == 'COMPLETE_INVESTIGATION_ONLY_GC_SOURCE_BLOCKED'
    assert [step['step'] for step in work['gc_goal_progress']] == gc['required_steps']
    assert work['gc_goal_progress'][0]['completed'] is (active_gc['completed_invocations'] == 1)
    assert all(step['completed'] is False for step in work['gc_goal_progress'][1:])
    assert execution['retraining_requested'] is True
    assert execution['new_retraining_plan_bound'] is False
    assert execution['approved_cpu_budget']['consumed'] is True
    assert execution['approved_cpu_budget']['relaunch_allowed'] is False
    assert execution['sampler_benchmark_authorized'] is False
    assert policy['training_enabled'] is False
    assert policy['full_epoch_training_allowed'] is False
    assert policy['full_val_allowed'] is False
    assert prep['input_build_authorized'] is False
    assert prep['normalization_fit_authorized'] is False
    for scope in (gc, execution):
        assert scope['test_authorized'] is False
        assert scope['broker_authorized'] is False
        assert scope['trading_authorized'] is False
        assert scope['spending_authorized'] is False


def test_new_train_capacity_authority_preserves_conditional_smoke_gates():
    repo = Path(__file__).resolve().parents[1]
    policy = json.loads((repo / 'NEXT_RUN_POLICY.json').read_text())
    rebuild = policy['native_v38_rebuild_20261007']
    capacity = rebuild['train_capacity_stage_002']
    previous = rebuild['train_capacity_stage_001']
    assert previous['authorized'] is False
    assert previous['capped_phase_started'] is False
    assert capacity['original_absolute_budget_preserved'] is True
    assert capacity['original_budget'] == previous['cpu_budget']
    smoke = rebuild['bounded_native_smoke_request_20261008']
    assert capacity['authorized'] is False and capacity['relaunch_allowed'] is False
    assert capacity['current_status'] == 'GENUINE_COMPLETE_MEASURED_TRAIN_CAPACITY_EXIT0_AUTHORITY_CONSUMED'
    assert capacity['terminal_exit_code'] == 0 and capacity['source_unchanged_at_terminal'] is True
    assert capacity['full_candidates_measured'] == 3
    assert capacity['selected_candidate']['transition_budget_per_epoch'] == 32768
    assert capacity['selected_candidate']['batch_size'] == 16
    assert capacity['entire_652552_population_or_nn_epoch_measured'] is False
    assert capacity['max_wall_seconds'] == 64800
    assert capacity['full_train_population'] == 652552
    assert capacity['cpu_budget'] != rebuild['pre_smoke_cpu_budget_001']['budget']
    assert capacity['focused_control_cases_passed'] == 16
    assert capacity['unchanged_existing_benchmark_owner_cases_passed'] == 48
    assert policy['training_enabled'] is False
    assert smoke['requested'] is True
    assert smoke['authorized_conditionally_on_existing_gates'] is True
    assert smoke['native_window_not_yet_bound'] is True
    assert smoke['max_optimizer_steps'] == 256
    assert smoke['max_trained_entry_rows'] == 4096
    for item in (capacity, smoke):
        assert item['native_launch_admitted'] is False
        assert item['test_access_authorized'] is False
    assert smoke['full_epoch_training_allowed'] is False
    assert smoke['full_val_allowed'] is False
    assert smoke['automatic_extension_allowed'] is False
    assert smoke['broker_trading_spending_authorized'] is False
    assert smoke['gc_resumed'] is False


def test_post_capacity_metadata_authority_cannot_open_native_or_reset_budget():
    repo = Path(__file__).resolve().parents[1]
    policy = json.loads((repo/'NEXT_RUN_POLICY.json').read_text())
    rebuild = policy['native_v38_rebuild_20261007']
    stage = rebuild['post_capacity_metadata_stage_001']
    capacity = rebuild['train_capacity_stage_002']
    assert stage['authorized'] is False
    assert stage['terminal_exit_code'] == 0
    assert stage['source_unchanged_at_terminal'] is True
    assert stage['current_status'] == 'GENUINE_METADATA_PUBLICATION_COMPLETE_EXIT0_AUTHORITY_CONSUMED'
    assert rebuild['native_preprocessing_stage_001']['terminal']['path'].startswith(rebuild['run_root'] + '/')
    # The v38 stage binds its own selected sampler; the mutable current_work flags
    # describe the live generation (reset for HISTORY2009W_FEATURE_REPAIR_20261010).
    assert stage['selected_sampler']['path'].startswith(rebuild['run_root'] + '/')
    assert len(stage['selected_sampler']['sha256']) == 64
    assert stage['original_cpu_budget'] == capacity['cpu_budget']
    assert stage['cpu_deadline_utc'] == capacity['cpu_deadline_utc']
    assert stage['relaunch_allowed'] is False
    assert stage['budget_reset_or_benchmark_relaunch_allowed'] is False
    for field in ('model_constructor_allowed', 'model_training_allowed', 'normalization_fit_allowed',
                  'test_access_authorized', 'cleanup_allowed', 'automatic_host_restart', 'native_launch_admitted'):
        assert stage[field] is False
    assert policy['training_enabled'] is False
    goal = policy['current_work']['restart_and_smoke_goal']
    assert goal['physical_reboot_executed'] is True
    assert goal['machine_wide_idle_writer_proof_complete'] is True
    assert goal['false_completion_allowed'] is False
    assert goal['new_goal_or_hourly_automation_required'] is False


def test_native_preprocessing_scope_cannot_fit_open_test_or_admit_a_model():
    repo = Path(__file__).resolve().parents[1]
    policy = json.loads((repo/'NEXT_RUN_POLICY.json').read_text())
    scope = policy['native_v38_rebuild_20261007']
    stage = scope['native_preprocessing_stage_001']
    assert stage['authorized'] is False
    assert stage['terminal_exit_code'] == 0 and stage['source_unchanged_at_terminal'] is True
    assert stage['physical_preprocessing_complete'] is True and stage['native_coordinates_published'] is True
    assert stage['genuine_learning_measured'] is False and stage['safe_machine_wide_restart_admitted'] is False
    assert set(stage['chronological_prefix']) == {'design','labels_result','normalization_result','native_coordinates'}
    assert stage['chronological_prefix']['design'] == scope['post_capacity_metadata_stage_001']['design']
    assert stage['terminal']['path'].startswith(scope['run_root'] + '/')
    assert stage['original_cpu_budget'] == scope['train_capacity_stage_002']['cpu_budget']
    assert stage['cpu_deadline_utc'] == scope['train_capacity_stage_002']['cpu_deadline_utc']
    assert stage['relaunch_allowed'] is False
    assert stage['budget_reset_or_benchmark_relaunch_allowed'] is False
    for key in ('model_constructor_allowed', 'model_training_allowed', 'normalization_fit_allowed',
                'test_access_authorized', 'cleanup_allowed', 'automatic_host_restart', 'native_launch_admitted'):
        assert stage[key] is False
    assert stage['focused_control_cases_passed'] == 37
    assert policy['training_enabled'] is False
    _assert_current_direction_training_is_consumed(policy)


def test_new_rebuild_plan_preserves_periods_and_requires_complete_m1_before_smoke():
    repo = Path(__file__).resolve().parents[1]
    policy = json.loads((repo / 'NEXT_RUN_POLICY.json').read_text())
    scope = policy['native_v38_rebuild_20261007']
    plan_path = repo / scope['plan']['path']
    assert hashlib.sha256(plan_path.read_bytes()).hexdigest() == scope['plan']['sha256']
    plan = json.loads(plan_path.read_text())
    prior = json.loads((repo / 'configs/research/NATIVE_V38_INPUT_PREPARATION_20261001.json').read_text())
    assert scope['input_build_authorized'] is False
    assert scope['core_complete'] is True
    assert scope['completed_core_relaunch_allowed'] is False
    assert scope['native_launch_admitted'] is False
    assert plan['run_id'] != prior['run_id']
    assert plan['event_root'] != prior['event_root']
    for key in ('history_start', 'train_start', 'train_end', 'val_start', 'val_end',
                'test_start', 'test_end', 'registry_fit_train_start',
                'registry_fit_train_end', 'registry_fit_inner_end'):
        assert plan[key] == prior[key]
    assert plan['pair_manifest'] == prior['pair_manifest']
    assert plan['squeeze_manifest'] == prior['squeeze_manifest']
    assert plan['complete_m1']['mandatory_before_normalization_or_smoke'] is True
    assert plan['complete_m1']['sealed_test_dataset_or_manifest_access_allowed'] is False
    assert plan['cleanup']['default_targets_authorized'] is False
    assert plan['smoke']['native_launch_authorized_by_plan'] is False
    assert plan['automatic_large_training'] is False
    assert scope['recovery_core_only'] is True  # The original core boundary was never full input admission.
    assert scope['input_build_authorized'] is False  # Its genuine terminal consumed the launch.
    assert scope['prior_attempt']['relaunch_allowed'] is False
    assert scope['prior_attempt']['old_exit_code_known'] is False
    assert scope['automatic_host_restart'] is False
    recovery = plan['recovery']
    assert recovery['input_event_root'] != plan['event_root']
    assert recovery['scope'] == 'CORE_CHAIN_ONLY_THEN_SAFE_REBOOT_BOUNDARY'
    assert recovery['whole_input_build_complete_at_this_boundary'] is False
    assert recovery['mandatory_next_stages'] == ['COMPLETE_M1', 'COMPLETE_INPUT_ORACLE', 'POST_REBUILD_READINESS']
    assert plan['common_build_deadline_utc'] == scope['common_build_deadline_utc']


def test_pre_smoke_goal_preserves_core_receipts_and_missing_input_boundaries():
    repo = Path(__file__).resolve().parents[1]
    policy = json.loads((repo / 'NEXT_RUN_POLICY.json').read_text())
    work = policy['current_work']
    scope = policy['native_v38_rebuild_20261007']
    plan = json.loads((repo / scope['plan']['path']).read_text())
    goal = plan['pre_smoke_goal']
    progress = scope['pre_smoke_progress']
    assert scope['runtime_plan']['sha256'] != scope['plan']['sha256']
    final_ready = progress['ready_for_bounded_research_smoke']
    latest = scope['native_preprocessing_stage_001']
    assert latest['native_coordinates_published'] is True
    assert latest['terminal']['path'].startswith(scope['run_root'] + '/')
    assert latest['terminal_exit_code'] == 0
    failed = scope['failed_input_validation_stage']
    assert failed['authorized'] is False and failed['relaunch_allowed'] is False
    assert failed['original_source_plan_and_receipts_preserved'] is True
    assert failed['no_oracle_or_readiness_published'] is True
    assert scope['whole_input_build_complete'] is final_ready
    assert goal['relaunch_completed_core_allowed'] is False
    assert goal['plan_itself_admits_heavy_execution'] is False
    assert [stage['id'] for stage in goal['stages']] == [
        'COMPLETE_M1', 'LABEL_COVERAGE_REVIEW', 'COMPLETE_INPUT_ORACLE',
        'POST_REBUILD_READINESS', 'NORMALIZATION_AND_PHYSICAL_VIEWS',
        'RETENTION_AND_BOUNDED_SMOKE_BINDING',
    ]
    for field, value in progress.items():
        assert value is (field in {'project_goal_requested', 'app_goal_created', 'new_heavy_stage_bound',
                                 'new_heavy_stage_started', 'complete_m1_complete', 'label_coverage_review_complete',
                                 'complete_input_oracle_complete', 'post_rebuild_readiness_complete',
                                 'fresh_whole_train_normalization_complete',
                                 'fresh_whole_train_base_normalization_complete',
                                 'fresh_whole_train_summary_normalization_complete',
                                 'physical_view_and_entry_exit_parity_complete',
                                 'full_physical_input_index_complete'} or (
                                     final_ready and field in {
                                         'new_sampler_smoke_plan_bound', 'ready_for_bounded_research_smoke'}))
    assert scope['native_launch_admitted'] is False
    assert latest['chronological_prefix']['native_coordinates']['path'].startswith(scope['run_root'] + '/')
    assert policy['training_enabled'] is False
    final = scope['final_readiness_stage']
    assert final['ready_for_bounded_research_smoke'] is final_ready
    for field in ('model_training_allowed', 'model_constructor_allowed',
                  'sampler_benchmark_allowed', 'test_access_authorized',
                  'cleanup_allowed', 'automatic_host_restart',
                  'native_launch_admitted', 'future_sampler_budget_authorized'):
        assert final[field] is False
    for field in ('diagnostic_is_input_acceptance',
                  'complete_m1_feature_build_assumed_to_recover_labels',
                  'unexplained_population_exclusion_may_be_silently_accepted',
                  'calendar_may_be_guessed_from_gap_shape',
                  'price_or_label_imputation_allowed',
                  'research_period_changes_allowed', 'source_substitution_authorized'):
        assert goal['label_coverage_acceptance'][field] is False
    assert scope['postbuild_review']['gap_cause_and_selection_review_complete'] is True
    assert scope['postbuild_review']['outside_weekly_source_absence_root_causes_resolved'] is False
    assert scope['postbuild_review']['unknown_gap_disposition_required_before_smoke'] is True
    assert goal['restart_checkpoint_alone_admits_reboot'] is False
    assert goal['automatic_mid_stage_host_restart'] is False
    assert goal['smoke_training_started_by_goal'] is False
    assert goal['large_training_allowed'] is False
    assert policy['limits']['fresh_physical_windows_boot_before_every_invocation'] is True
    # The old completed scope owns its receipt; current monitoring/preparation can advance.
    assert scope['final_readiness_stage']['pre_smoke_readiness']['path'].startswith(scope['run_root'] + '/')
    # Current GC source work can advance while native training remains closed.
    active_gc = work['gc_continuous_source_plan_004']
    assert active_gc['training_authorized'] is False
    assert active_gc['test_authorized'] is False
    assert active_gc['execution_authorized'] is False
    assert active_gc['relaunch_authorized'] is False
    assert work['restart_and_smoke_goal']['false_completion_allowed'] is False
    stage = scope['complete_m1_stage']
    assert stage['authorized'] is False  # Genuine terminal consumed this permission.
    assert stage['current_status'] == 'GENUINE_COMPLETE_M1_ORACLE_PASS_PHYSICAL_NORMALIZED_VIEWS_PENDING'
    assert stage['independent_oracle_accepted'] is True
    assert stage['owner_emitted_rows'] == stage['preflight_alignment_rows_after_owner_price_warmup']
    assert stage['status_at_binding'] == 'BOUND_NOT_STARTED_RECEIPTS_OWN_ACTUAL_PROGRESS'
    assert stage['execution_owner'] == 'scripts/entry_next_edge_control.sh/model-native-m1-feature-base'
    assert stage['common_build_deadline_utc'] == plan['common_build_deadline_utc']
    assert stage['output_parquet'] == plan['complete_m1']['output_parquet']
    assert stage['preflight_missing_alignment_rows_inside_source_span'] == 0
    for field in ('preflight_is_complete_input_acceptance', 'budget_renewed',
                  'relaunch_allowed', 'whole_input_build_complete',
                  'native_training_started', 'automatic_host_restart'):
        assert stage[field] is False
    validation = scope['input_validation_stage']
    assert validation['authorized'] is False  # Genuine terminal consumed it.
    assert validation['stage_id'] == 'INPUT_VALIDATION_002'
    assert validation['corrected_attempt_only_after_genuine_prior_failure'] is True
    assert validation['phase_order'] == ['LABEL_COVERAGE', 'COMPLETE_M1_ORACLE', 'POST_REBUILD_READINESS']
    assert validation['common_build_deadline_utc'] == plan['common_build_deadline_utc']
    assert validation['status_at_binding'] == 'BOUND_NOT_STARTED_RECEIPTS_OWN_ACTUAL_PROGRESS'
    for field in ('budget_renewed', 'relaunch_allowed', 'normalization_fit_started',
                  'native_training_started', 'automatic_host_restart'):
        assert validation[field] is False
    assert scope['label_coverage_stage']['authorized'] is False
    assert scope['label_coverage_stage']['diagnostic_is_input_acceptance'] is False
    from gx1.contracts.unified_exit_market_closure_authority_v1 import UNKNOWN_GAPS_ONLY_SOURCE_METHOD
    gaps = scope['gap_disposition_stage']
    assert gaps['stage_id'] == 'GAP_DISPOSITION_001'
    assert gaps['authorized'] is False  # Genuine terminal consumed the one-shot CPU admission.
    assert gaps['current_status'] == 'GENUINE_UNKNOWN_GAP_AUTHORITY_SUCCESS_PERMISSION_CONSUMED'
    assert gaps['source_method'] == UNKNOWN_GAPS_ONLY_SOURCE_METHOD
    assert gaps['actual_source_clock_reference_required'] is True
    assert gaps['known_market_closure_count_must_be_zero'] is True
    assert gaps['known_market_closure_count'] == 0
    assert gaps['observed_gap_count'] == gaps['unknown_source_gap_count']
    assert gaps['whole_input_or_model_admission'] is False
    assert gaps['historical_market_calendar_proved'] is False
    assert gaps['source_absence_root_causes_resolved'] is False
    assert gaps['unknown_gap_semantics'] == 'right_censor_before_gap'
    assert gaps['common_build_deadline_utc'] == plan['common_build_deadline_utc']
    for field in ('declared_market_closure_intervals_allowed', 'inference_from_gap_shape_allowed',
                  'whole_train_population_or_periods_changed', 'budget_renewed', 'relaunch_allowed',
                  'normalization_fit_started', 'native_training_started', 'automatic_host_restart', 'cleanup_started'):
        assert gaps[field] is False
    assert scope['complete_input_oracle_stage']['whole_input_or_model_admission_by_subgate'] is False
    assert scope['restart_boundary_observation']['machine_wide_idle_writer_proof_complete'] is False
    assert scope['restart_boundary_observation']['physical_reboot_executed'] is False


@pytest.mark.parametrize('change', ['bytes', 'state', 'missing'])
def test_current_terminal_fails_closed(fixture, monkeypatch, change):
    repo = fixture
    policy_path, policy = _policy(repo)
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    binding = policy['current_work']['latest_terminal']
    terminal = Path(binding['path'])
    if change == 'bytes':
        terminal.write_text('{}')
    elif change == 'state':
        terminal.write_text(json.dumps({'exit_code': 0, 'source_unchanged': True, 'test_data_used': False}))
        binding['sha256'] = hashlib.sha256(terminal.read_bytes()).hexdigest()
        policy_path.write_text(json.dumps(policy))
    else:
        terminal.unlink()
    with pytest.raises(ValueError):
        current_status(repo)


def test_source_only_never_reads_terminal_or_processes(fixture, monkeypatch):
    repo = fixture
    path, policy = _policy(repo)
    Path(policy['current_work']['latest_terminal']['path']).unlink()
    def unexpected(_):
        raise AssertionError('source-only must not inspect workloads')
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', unexpected)
    out = current_status(repo, source_only=True)
    assert 'latest_terminal_receipt' not in out
    assert 'current_processes' not in out


def test_current_policy_has_no_historical_fallback(fixture):
    path, policy = _policy(fixture)
    policy.pop('current_work')
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match='NO_HISTORICAL_FALLBACK'):
        current_status(fixture, source_only=True)


@pytest.mark.parametrize('kind', ['file', 'repo'])
def test_symlink_parent_cannot_hide_test_path(tmp_path, kind):
    from scripts.collect_gx1_handover_readonly import _regular_file, _repo
    sealed = tmp_path / 'TEST'
    sealed.mkdir()
    (sealed / 'terminal.json').write_text('{}')
    (sealed / 'repo').mkdir()
    alias = tmp_path / 'seemingly-safe'
    alias.symlink_to(sealed, target_is_directory=True)
    with pytest.raises(ValueError, match='canonical path'):
        if kind == 'file':
            _regular_file(str(alias / 'terminal.json'), label='terminal')
        else:
            _repo(str(alias / 'repo'))


@pytest.mark.parametrize('invocation', ['absolute', '.venv/bin/python', './.venv/bin/python'])
def test_current_process_observer_includes_external_benchmark_operator(fixture, monkeypatch, invocation):
    import scripts.collect_gx1_handover_readonly as collector
    repo = fixture
    prefix = (str(repo / '.venv/bin/python') if invocation == 'absolute' else invocation) + ' '
    snapshot = 'PID PPID ELAPSED PCPU RSS COMMAND\n'
    snapshot += '123 1 00:10 99.0 200 ' + prefix + '/outside/OPERATOR.py measure\n'
    snapshot += '124 1 00:10 99.0 200 /other/.venv/bin/python -m gx1.scripts.some_job\n'
    snapshot += '125 1 00:10 99.0 200 ' + prefix + '/outside/OPERATOR.py run\n'
    snapshot += '126 1 00:10 99.0 200 ' + prefix + '/outside/OPERATOR.py run\n'
    monkeypatch.setattr(collector.subprocess, 'run', lambda *_a, **_k: subprocess.CompletedProcess([], 0, snapshot))
    monkeypatch.setattr(collector.os, 'getpid', lambda: 999)
    def cwd(path):
        if path == '/proc/125/cwd':
            raise FileNotFoundError(path)
        if path == '/proc/126/cwd':
            return '/other'
        return str(repo)
    monkeypatch.setattr(collector.os, 'readlink', cwd)
    processes = collector._current_processes(repo)
    assert [p['pid'] for p in processes] == ['123']
    assert processes[0]['command'].endswith('OPERATOR.py measure')


def test_enabled_flag_alone_cannot_bypass_missing_proofs(fixture):
    repo=fixture;path,p=_policy(repo)
    p['training_enabled']=True;path.write_text(json.dumps(p))
    out=next_run_readiness(repo)
    assert out['decision']=='BLOCKED'
    for role in ('risk_objective','gpu_batch256_parity','end_to_end_throughput','resume_equivalence'):
        assert role+'_missing' in out['blocked_reasons']
    assert out['training_started'] is False


@pytest.mark.parametrize('field,value',[('policy_batch_size',128),('cpu_pipeline_workers',4),('max_wall_seconds',4200)])
def test_slower_profile_is_rejected(fixture,field,value):
    repo=fixture;path,p=_policy(repo)
    p['required_val_profile'][field]=value;path.write_text(json.dumps(p))
    with pytest.raises(ValueError,match='PERFORMANCE_PROFILE_INVALID'):next_run_readiness(repo)


@pytest.mark.parametrize('module',['gx1.models.entry_v10.entry_v10_ctx_train_v3','gx1.scripts.run_unified_exit_random_access_fixed_step_v1','gx1.scripts.run_unified_exit_random_access_val_v1'])
def test_retired_training_routes_stop_before_gpu(module):
    repo=Path(__file__).resolve().parents[1]
    result=subprocess.run(['bash',str(repo/'scripts/gx1_capped_run.sh'),'--class','trainer','--mem','20G','--swap','512M','--',str(repo/'.venv/bin/python'),'-m',module],cwd=repo,capture_output=True,text=True)
    assert result.returncode==75
    assert 'retired training route' in result.stderr


def test_native_route_cannot_start_while_review_is_pending():
    repo=Path(__file__).resolve().parents[1]
    result=subprocess.run(['bash',str(repo/'scripts/gx1_capped_run.sh'),'--class','trainer','--mem','20G','--swap','512M','--',str(repo/'.venv/bin/python'),'-m','gx1.scripts.run_unified_exit_native_candidate_window_v1'],cwd=repo,capture_output=True,text=True)
    assert result.returncode==75
    assert 'campaign' in result.stderr.lower()


def test_handover_has_no_legacy_fallback():
    source=Path(__file__).resolve().parents[1]/'scripts/gx1_handover.sh'
    text=source.read_text()
    assert 'NEXT_RUN_POLICY.json' in text
    assert 'COMPLETED_RUN.json' not in text and 'RUNNING_NATIVE_CALIBRATION.json' not in text
    assert 'PROJECT_STATE_xau_direction_launch' not in text
    assert '--require-next-run' not in text


@pytest.fixture
def bound_window(fixture, monkeypatch):
    from gx1.contracts import unified_exit_native_candidate_campaign_v1 as owner
    repo = fixture
    policy_path, policy = _policy(repo)
    # Bind the original economics-origin fixture, not the current operator run.
    for field in ('exit_backup_steps', 'exit_value_initialization',
                  'train_population_scope', 'gradient_clipping_policy', 'learning_gate',
                  'exit_reference_policy', 'reference_learning_plan'):
        policy.pop(field, None)
    monkeypatch.setattr(owner, '__file__', str(repo / 'gx1/contracts/native.py'))

    def write(name, value):
        path = repo.parent / name
        path.write_text(json.dumps(value))
        return {'path': str(path), 'sha256': owner.file_sha256(path)}

    risk = {'decision': 'PASS', 'test_data_used': False, 'maximum_holding_seconds': None,
            'absolute_loss_limit_bps': None, 'reward_accounting': 'liquidation_advantage_v1',
            'economics_objective_schema': 'gx1_unified_exit_economics_objective_v4'}
    policy['training_enabled'] = False
    policy['required_evidence']['risk_objective'] = write('risk.json', risk)
    policy['native_learning_calibration'] = {
        'schema_version': 'gx1_native_learning_calibration_scope_v1', 'optimizer_step_ceilings': [16, 32],
        'full_epoch_training_allowed': False, 'test_data_used': False,
    }
    recipe = {
        'schema_version': 'gx1_unified_exit_random_access_full_train_recipe_v1', 'profile': 'candidate',
        'test_data_used': False, 'source_repo': str(repo), 'source_bindings_sha256': 'a' * 64,
        'val_limits': policy['required_val_profile'], 'trainer_cli': {'batch_size': 16},
        'candidate_resume_origin': {'schema_version': 'gx1_candidate_economics_transition_origin_v1',
            'contract': write('origin-contract.json', {'fixture': 'contract'}),
            'pointer': write('origin-pointer.json', {'fixture': 'pointer'})},
        'files': {'economics_readiness': write('economics.json', {'economics_objective_contract': {
            'schema_version': risk['economics_objective_schema'], 'reward_accounting': risk['reward_accounting'],
            'contract_sha256': 'c' * 64}})},
    }
    window = {'schema_version': owner.WINDOW_SCHEMA, 'invocation_number': 1,
              'max_invocation_seconds': 12000, 'test_data_used': False,
              **{name: str(repo.parent / name) for name in
                 ('budget_path', 'progress_path', 'campaign_cursor_path', 'training_session_directory')}}

    def publish():
        policy_path.write_text(json.dumps(policy))
        if _git(repo, 'status', '--porcelain'):
            _git(repo, 'add', '.'); _git(repo, 'commit', '-qm', 'bound policy fixture')
        recipe['source_commit'] = _git(repo, 'rev-parse', 'HEAD')
        recipe['next_run_policy'] = {'path': str(policy_path), 'sha256': owner.file_sha256(policy_path)}
        recipe['recipe_sha256'] = owner.native_sha256({k: v for k, v in recipe.items() if k != 'recipe_sha256'})
        window['recipe'] = write('recipe.json', recipe)
        window['policy_sha256'] = owner.canonical_sha256({k: v for k, v in window.items() if k != 'policy_sha256'})
        binding = write('window.json', window)
        return {'native_window_policy': Path(binding['path']), 'native_window_policy_file_sha256': binding['sha256']}

    return repo, policy, recipe, window, write, publish


@pytest.mark.parametrize('invocation,ceiling', [(1, 16), (2, 32)])
def test_bound_native_window_admits_only_declared_calibration(bound_window, invocation, ceiling):
    repo, policy, recipe, window, write, publish = bound_window
    window['invocation_number'] = invocation
    arguments = publish()
    result = next_run_readiness(repo, **arguments)
    assert result['decision'] == 'READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES'
    assert result['blocked_reasons'] == []
    assert result['native_window_scope']['optimizer_step_ceiling'] == ceiling
    assert result['native_window_scope']['full_epoch_training_allowed'] is False
    assert result['training_started'] is False
    unbound = next_run_readiness(repo)
    assert unbound['decision'] == 'BLOCKED'
    assert 'native_window_binding_required' in unbound['blocked_reasons']
    assert 'operator_stop_not_resolved' in unbound['blocked_reasons']


@pytest.mark.parametrize('which', ['window', 'recipe', 'policy'])
def test_bound_native_window_rejects_modified_hash_bound_file(bound_window, which):
    repo, policy, recipe, window, write, publish = bound_window
    arguments = publish()
    path = {'window': arguments['native_window_policy'], 'recipe': Path(window['recipe']['path']),
            'policy': Path(recipe['next_run_policy']['path'])}[which]
    path.write_text(path.read_text() + '\n')
    with pytest.raises(RuntimeError, match='SHA-256 mismatch'):
        next_run_readiness(repo, **arguments)


@pytest.mark.parametrize('change', ['unbounded', 'third-window', 'full-without-proofs'])
def test_calibration_exception_cannot_become_unbounded_training(bound_window, change):
    repo, policy, recipe, window, write, publish = bound_window
    if change == 'unbounded':
        policy['native_learning_calibration']['optimizer_step_ceilings'] = [16, None]
    elif change == 'third-window':
        window['invocation_number'] = 3
    else:
        policy['training_enabled'] = True
    arguments = publish()
    with pytest.raises(RuntimeError):
        next_run_readiness(repo, **arguments)


def test_bound_full_scope_uses_all_owner_roles_and_native_profile(bound_window):
    repo, policy, recipe, window, write, publish = bound_window
    roles = ('checkpoint_transition', 'learning_calibration', 'gpu_batch256_parity',
             'end_to_end_throughput', 'resume_equivalence')
    proof = {'decision': 'PASS', 'test_data_used': False,
             'economics_objective_contract_sha256': 'c' * 64, 'source_bindings_sha256': 'a' * 64,
             'training_origin_pointer_sha256': recipe['candidate_resume_origin']['pointer']['sha256'],
             'native_val_profile': recipe['val_limits']}
    for role in roles:
        policy['required_evidence'][role] = write(role + '.json', {**proof, 'evidence_role': role})
    policy['training_enabled'] = True
    result = next_run_readiness(repo, **publish())
    assert result['decision'] == 'READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES'
    assert result['native_window_scope']['optimizer_step_ceiling'] is None
    assert result['native_window_scope']['full_epoch_training_allowed'] is True
    assert next_run_readiness(repo)['decision'] == 'BLOCKED'
    for role in roles:
        original = policy['required_evidence'][role]
        policy['required_evidence'][role] = write('invalid-' + role + '.json', {**proof, 'evidence_role': role,
                                                            'source_bindings_sha256': 'f' * 64})
        arguments = publish()
        with pytest.raises(RuntimeError, match='EVIDENCE_NOT_PASS'):
            next_run_readiness(repo, **arguments)
        policy['required_evidence'][role] = original


def test_bound_calibration_does_not_override_dirty_source_or_clock(bound_window):
    repo, policy, recipe, window, write, publish = bound_window
    arguments = publish()
    (repo / 'source.txt').write_text('uncommitted source change\n')
    result = next_run_readiness(repo, **arguments)
    assert result['decision'] == 'BLOCKED'
    assert 'source_not_clean_committed' in result['blocked_reasons']
    (repo / 'clock.ps1').write_text('unbound launcher bytes')
    with pytest.raises(ValueError, match='CLOCK_LAUNCHER_MISMATCH'):
        next_run_readiness(repo, **arguments)


def test_current_cleanup_policy_has_no_legacy_calibration_exception(bound_window):
    repo, policy, recipe, window, write, publish = bound_window
    policy.pop('native_learning_calibration')
    assert policy['training_enabled'] is False
    assert policy['current_work']['full_benchmark_completed'] is False
    assert policy['current_work']['sampler_selected'] is False
    with pytest.raises(RuntimeError, match='NATIVE_TRAINING_BLOCKED_CALIBRATION_SCOPE_REQUIRED'):
        next_run_readiness(repo, **publish())


def test_bound_calibration_keeps_risk_and_canonical_branch_checks(bound_window):
    repo, policy, recipe, window, write, publish = bound_window
    arguments = publish()
    _git(repo, 'checkout', '-qb', 'wrong-branch')
    with pytest.raises(ValueError, match='CANONICAL_BRANCH_REQUIRED'):
        next_run_readiness(repo, **arguments)
    _git(repo, 'checkout', '-q', 'work/gx1-current')
    risk = json.loads(Path(policy['required_evidence']['risk_objective']['path']).read_text())
    risk['maximum_holding_seconds'] = 30
    policy['required_evidence']['risk_objective'] = write('risk.json', risk)
    arguments = publish()
    with pytest.raises(RuntimeError, match='RISK_OBJECTIVE_INVALID'):
        next_run_readiness(repo, **arguments)


@pytest.mark.parametrize('arguments', [{'native_window_policy': Path('/missing')},
                                     {'native_window_policy_file_sha256': 'a' * 64}])
def test_native_window_keyword_pair_is_mandatory(fixture, arguments):
    repo = fixture
    with pytest.raises(ValueError, match='BINDING_PAIR_REQUIRED'):
        next_run_readiness(repo, **arguments)


@pytest.mark.parametrize('arguments', [
    ['--require-next-run', '--native-window-policy', '/missing'],
    ['--require-next-run', '--native-window-policy-file-sha256', 'a' * 64],
    ['--native-window-policy', '/missing', '--native-window-policy-file-sha256', 'a' * 64],
])
def test_native_window_cli_requires_pair_and_require_next_run(monkeypatch, arguments):
    from scripts.collect_gx1_handover_readonly import main
    monkeypatch.setattr('sys.argv', ['collector', *arguments])
    with pytest.raises(SystemExit) as rejected:
        main()
    assert rejected.value.code == 2


def _identity_repo(tmp_path):
    from scripts.collect_gx1_handover_readonly import LAUNCH_STATE_NAME
    repo=tmp_path/'identity'
    repo.mkdir()
    _git(repo,'init','-q','-b','work/gx1-current')
    _git(repo,'config','user.name','Fixture')
    _git(repo,'config','user.email','fixture@example.invalid')
    (repo/'.gitignore').write_text('*.log\n__pycache__/\n.pytest_cache/\n.venv/\n')
    state={'reviewed_local_runtime_exclusions':{'schema_version':'gx1_reviewed_local_runtime_exclusions_v1',
                                                'paths':['.claude/worktrees/','.env','.venv/']}}
    (repo/LAUNCH_STATE_NAME).write_text(json.dumps(state))
    (repo/'pkg').mkdir()
    (repo/'pkg'/'module.py').write_text('value = 1\n')
    _git(repo,'add','.')
    _git(repo,'commit','-qm','identity fixture')
    return repo


def test_source_identity_admits_reviewed_exclusions_and_caches(tmp_path):
    from scripts.collect_gx1_handover_readonly import source_identity
    repo=_identity_repo(tmp_path)
    (repo/'pkg'/'__pycache__').mkdir()
    (repo/'pkg'/'__pycache__'/'module.cpython-310.pyc').write_bytes(b'\0')
    (repo/'.pytest_cache').mkdir()
    (repo/'.pytest_cache'/'README.md').write_text('cache\n')
    (repo/'.venv').mkdir()
    (repo/'.venv'/'pyvenv.cfg').write_text('home = /usr/bin\n')
    identity=source_identity(repo)
    assert identity['source_identity_gate']=='READY_CLEAN_WORKTREE__REVIEWED_LOCAL_EXCLUSIONS'
    assert (identity['changed_path_count'],identity['prunable_worktree_count'],identity['unexpected_ignored_path_count'])==(0,0,0)
    assert identity['reviewed_ignored_path_count']==identity['ignored_path_count']==3
    assert identity['head_commit']==_git(repo,'rev-parse','HEAD')
    assert source_identity(repo)['worktree_fingerprint']==identity['worktree_fingerprint']


def test_source_identity_blocks_unreviewed_ignored_content(tmp_path):
    from scripts.collect_gx1_handover_readonly import source_identity
    repo=_identity_repo(tmp_path)
    (repo/'retired'/'__pycache__').mkdir(parents=True)
    (repo/'retired'/'__pycache__'/'gone.cpython-310.pyc').write_bytes(b'\0')
    (repo/'run.log').write_text('evidence\n')
    identity=source_identity(repo)
    assert identity['source_identity_gate']=='BLOCK_UNEXPECTED_IGNORED_CONTENT'
    assert identity['unexpected_ignored_paths']==['retired/','run.log']
    assert identity['unexpected_ignored_path_count']==2


def test_source_identity_binds_untracked_bytes_and_blocks_dirty_tree(tmp_path):
    from scripts.collect_gx1_handover_readonly import source_identity
    repo=_identity_repo(tmp_path)
    clean=source_identity(repo)['worktree_fingerprint']
    note=repo/'note.txt'
    note.write_text('a\n')
    first=source_identity(repo)
    note.write_text('b\n')
    second=source_identity(repo)
    assert first['source_identity_gate']==second['source_identity_gate']=='BLOCK_DIRTY_WORKTREE'
    assert len({clean,first['worktree_fingerprint'],second['worktree_fingerprint']})==3


def test_source_identity_rejects_symlinked_virtual_environment(tmp_path):
    from scripts.collect_gx1_handover_readonly import source_identity
    repo=_identity_repo(tmp_path)
    target=tmp_path/'other-venv'
    target.mkdir()
    (target/'pyvenv.cfg').write_text('home = /usr/bin\n')
    (repo/'.venv').symlink_to(target)
    with pytest.raises(ValueError,match='virtual environment'):
        source_identity(repo)


def test_source_identity_rejects_widened_exclusions(tmp_path):
    from scripts.collect_gx1_handover_readonly import LAUNCH_STATE_NAME, source_identity
    repo=_identity_repo(tmp_path)
    state=json.loads((repo/LAUNCH_STATE_NAME).read_text())
    state['reviewed_local_runtime_exclusions']['paths'].append('data/')
    (repo/LAUNCH_STATE_NAME).write_text(json.dumps(state))
    _git(repo,'commit','-qam','widen exclusions')
    with pytest.raises(ValueError,match='exclusions are invalid'):
        source_identity(repo)


@pytest.mark.parametrize('source_only,expected',[(False,0),(True,2)])
def test_handover_prints_identity_lines_and_source_only_blocks(monkeypatch,capsys,source_only,expected):
    import scripts.collect_gx1_handover_readonly as collector
    identity={'head_commit':'c'*40,'worktree_fingerprint':'f'*64,'changed_path_count':0,'ignored_path_count':1,
              'prunable_worktree_count':0,'reviewed_ignored_path_count':0,'unexpected_ignored_path_count':1,
              'source_identity_gate':'BLOCK_UNEXPECTED_IGNORED_CONTENT','unexpected_ignored_paths':['stale/']}
    monkeypatch.setattr(collector,'current_status',lambda *_a,**_k:{'decision':'OBSERVATION_ONLY_NOT_RUN_AUTHORITY'})
    monkeypatch.setattr(collector,'source_identity',lambda _repo:identity)
    monkeypatch.setattr('sys.argv',['collector',
                                    *(['--source-only'] if source_only else [])])
    assert collector.main()==expected
    lines=capsys.readouterr().out.splitlines()
    assert 'unexpected_ignored_path_count: 1' in lines and 'prunable_worktree_count: 0' in lines
    assert 'unexpected_ignored_paths: ["stale/"]' in lines


def test_current_handover_separates_new_rebuild_from_consumed_preprocessing():
    repo = Path(__file__).resolve().parents[1]
    policy = json.loads((repo / "NEXT_RUN_POLICY.json").read_text())
    work = policy["current_work"]
    assert work["restart_and_smoke_goal"]["status"] == "blocked"
    assert work["restart_and_smoke_goal"]["physical_reboot_executed"] is True
    repair = work['feature_repair_rebuild_20261010']
    current = work['native_d1_rebuild_20261011_003']
    # The current cause study owns its two completed scientific fits; historical
    # rebuilds and technical preparation never inherit that admission.
    assert work['current_research_id'] == 'GX1_DIRECTION_LOW_ADVERSE_20261203_001'
    goal = work['direction_low_adverse_work']['next_M5_matched_loss_ablation_design']
    assert goal['jobs']['scientific']['plan'] == policy['m5_low_adverse_sci_20261206_001']['plan']
    assert goal['training_authorized'] is False and goal['execution_authorized'] is False
    assert Path(current['run_root']).name == 'NATIVE_D1_REBUILD_20261011_003'
    native_terminal = work['native_preprocessing_terminal_20261013']
    assert native_terminal['path'].startswith(current['run_root'] + '/')
    assert not native_terminal['path'].startswith(repair['run_root'] + '/')
    assert not work['latest_terminal']['path'].startswith(current['run_root'] + '/')
    latest = policy[Path(work['latest_terminal']['path']).parent.name.lower()]
    assert work['latest_terminal'] == latest['terminal']
    assert latest['status'] == 'CLOSED_CONSUMED_COMPLETE'
    assert latest['remaining_invocations'] == 0
    assert latest['execution_authorized'] is False
    assert latest['training_authorized'] is False
    assert latest.get('relaunch_authorized', latest.get('relaunch_allowed')) is False
    assert repair['core_build_authorized'] is False
    assert repair['core_relaunch_allowed'] is False
    assert repair['complete_m1_stage']['authorized'] is False
    assert repair['native_optimizer_authorized'] is False
    assert repair['baseline_optimizer_steps'] == 0
    assert repair['test_outcome_access_authorized'] is False
    assert repair['completed_plan_relaunch_allowed'] is False
    _assert_current_direction_training_is_consumed(policy)
    assert repair['fresh_initial_baseline_stage']['training_sampler_admission'] is False
    previous = policy['native_v38_rebuild_20261007']['native_preprocessing_stage_001']
    assert previous['physical_preprocessing_complete'] is True
    assert previous['native_coordinates_published'] is True
    assert not previous['terminal']['path'].startswith(repair['run_root'] + '/')
    for name in ("app_goal_creation", "gc_goal_dependency_audit",
                 "source_head_before_cleanup", "termination"):
        assert name not in work
    assert work["cleanup_report"] == "CURRENT_HANDOVER.md"


def test_one_latest_handover_replaces_redundant_goal_roadmap_and_cleanup_reports():
    repo = Path(__file__).resolve().parents[1]
    retired = ("GX1_ARBEIDSMAAL.md", "VEIEN_VIDERE.md", "docs/REPO_REVIEW.md")
    consumers = ("AGENTS.md", "CLAUDE.md", "GX1_RULES.md", "README.md",
                 "DOC_INDEX.md", "CURRENT_HANDOVER.md", "scripts/gx1_handover.sh")
    for name in retired:
        assert not (repo / name).exists()
        for consumer in consumers:
            assert name not in (repo / consumer).read_text()
    script = (repo / "scripts/gx1_handover.sh").read_text()
    assert "for required in NEXT_RUN_POLICY.json CURRENT_HANDOVER.md docs/LEARNING_GATE.md docs/ORIGINAL_PROJECT_GOAL.md;" in script
    assert "CURRENT_HANDOVER.md" in (repo / "AGENTS.md").read_text()


@pytest.mark.parametrize("exit_code", [0, 1])
@pytest.mark.parametrize("running", [False, True])
def test_compact_handover_preserves_terminal_uncertainty_and_process_evidence(exit_code, running):
    from scripts.collect_gx1_handover_readonly import handover_view
    processes = [{"pid": "123", "command": "actual-observation"}] if running else []
    status = {
        "decision": "OBSERVATION_ONLY_NOT_RUN_AUTHORITY",
        "training_enabled": False,
        "latest_terminal_receipt": {"exit_code": exit_code, "source_unchanged": True},
        "latest_terminal_evidence_gaps": ["test_data_used_field_missing"],
        "current_processes": processes,
        "process_observation": "RUNNING" if running else "NO_CURRENT_PYTHON_WORKLOAD_OBSERVED",
        "next_run": {"decision": "BLOCKED", "blocked_reasons": ["required_proof_missing"]},
        "current_work": {
            "current_activity": "native-smoke-blocked",
            "full_benchmark_completed": True,
            "training_started": False,
            "current_blocker": {"id": "readable-windows-role-required"},
            "restart_and_smoke_goal": {
                "status": "blocked", "status_at_creation": "active",
                "physical_reboot_executed": False,
                "machine_wide_idle_writer_proof_complete": False,
            },
            "app_goal_creation": {"scope": "retired-ui-history"},
            "termination": "retired-stage-walkthrough",
            "gc_goal_dependency_audit": {"observed_utc": "old"},
        },
    }
    before = json.loads(json.dumps(status))
    view = handover_view(status)
    assert status == before
    for key, value in status.items():
        if key != "current_work":
            assert view[key] == value
    assert view["current_work"]["current_blocker"] == status["current_work"]["current_blocker"]
    assert view["current_work"]["restart_and_smoke_goal"] == {
        "status": "blocked", "physical_reboot_executed": False,
        "machine_wide_idle_writer_proof_complete": False,
    }
    assert "retired-" not in json.dumps(view)
    assert "status_at_creation" not in json.dumps(view)


def test_compact_source_only_view_does_not_invent_terminal_process_or_gate_evidence():
    from scripts.collect_gx1_handover_readonly import handover_view
    status = {"decision": "OBSERVATION_ONLY_NOT_RUN_AUTHORITY", "current_work": {
        "training_started": False, "termination": "obsolete",
    }}
    view = handover_view(status)
    assert view["current_work"] == {"training_started": False}
    for name in ("latest_terminal_receipt", "current_processes", "next_run",
                 "latest_terminal_evidence_gaps"):
        assert name not in view


@pytest.mark.parametrize("source_only", [False, True])
def test_default_cli_omits_history_but_retains_identity_and_current_gate(monkeypatch, capsys, source_only):
    import scripts.collect_gx1_handover_readonly as collector
    status = {
        "decision": "OBSERVATION_ONLY_NOT_RUN_AUTHORITY",
        "training_enabled": False,
        "current_work": {
            "training_started": False,
            "termination": "historical-walkthrough-do-not-print",
            "restart_and_smoke_goal": {"status": "blocked", "physical_reboot_executed": False},
        },
    }
    if not source_only:
        status.update({
            "latest_terminal_receipt": {"exit_code": 1},
            "latest_terminal_evidence_gaps": ["test_data_used_field_missing"],
            "current_processes": [{"pid": "123"}],
            "next_run": {"decision": "BLOCKED", "blocked_reasons": ["proof_missing"]},
        })
    identity = dict.fromkeys(collector.SOURCE_IDENTITY_KEYS, 0)
    identity.update({
        "head_commit": "c" * 40, "worktree_fingerprint": "f" * 64,
        "source_identity_gate": "READY_CLEAN_WORKTREE__REVIEWED_LOCAL_EXCLUSIONS",
        "unexpected_ignored_paths": [],
    })
    def observe(_repo, **arguments):
        assert arguments == {"source_only": source_only}
        return status
    monkeypatch.setattr(collector, "current_status", observe)
    monkeypatch.setattr(collector, "source_identity", lambda _repo: identity)
    monkeypatch.setattr("sys.argv", ["collector", *(["--source-only"] if source_only else [])])
    assert collector.main() == 0
    stdout = capsys.readouterr().out
    payload, _ = json.JSONDecoder().raw_decode(stdout)
    assert "historical-walkthrough" not in stdout
    assert payload["current_work"]["restart_and_smoke_goal"]["status"] == "blocked"
    assert "source_identity_gate: READY_CLEAN_WORKTREE__REVIEWED_LOCAL_EXCLUSIONS" in stdout
    if not source_only:
        assert payload["latest_terminal_evidence_gaps"] == ["test_data_used_field_missing"]
        assert payload["current_processes"] == [{"pid": "123"}]
        assert payload["next_run"]["decision"] == "BLOCKED"


@pytest.mark.parametrize('kind', ['development','review'])
@pytest.mark.parametrize('mutation', [None,'unbound','test_access','scope_open','relaunch','canonical_conflict'])
def test_p0_exact_bound_witness_is_observation_only(fixture,monkeypatch,kind,mutation):
    path,policy=_policy(fixture);work=policy['current_work']
    terminal=Path(work['latest_terminal']['path'])
    value={'status':'COMPLETE','exit_code':0,'source_unchanged':True,'TEST_accessed':False}
    if kind=='development':value['research_fit_completed']=True
    else:value['models_refitted']=0
    if mutation=='test_access':value['TEST_accessed']=True
    if mutation=='canonical_conflict':value['test_data_used']=True
    terminal.write_text(json.dumps(value));digest=hashlib.sha256(terminal.read_bytes()).hexdigest()
    work['latest_terminal']['sha256']=digest;work['terminal_exit_code']=0;work['source_unchanged_at_terminal']=True
    key='gc_p0_development_021' if kind=='development' else 'gc_p0_review_022'
    gate={'terminal_path':str(terminal),'terminal_sha256':digest,'completed_invocations':1,
          'status':'COMPLETE_DEVELOPMENT_CONSUMED' if kind=='development' else 'COMPLETE_NO_REFIT_REVIEW_CONSUMED',
          'execution_authorized':False,'relaunch_authorized':False,'test_authorized':False,
          'native_training_authorized':False,'model_fit_authorized':False}
    if mutation=='unbound':gate['terminal_sha256']='0'*64
    if mutation=='relaunch':gate['relaunch_authorized']=True
    if mutation=='scope_open':gate['native_training_authorized' if kind=='development' else 'model_fit_authorized']=True
    work[key]=gate;path.write_text(json.dumps(policy))
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes',lambda _:[])
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness',lambda _:{'decision':'BLOCKED','blocked_reasons':['native_closed']})
    before=terminal.read_bytes()
    if mutation is None:
        observed=current_status(fixture)
        assert observed['latest_terminal_receipt']==value
        assert observed['next_run']['decision']=='BLOCKED'
    else:
        with pytest.raises(ValueError):current_status(fixture)
    assert terminal.read_bytes()==before


def test_handover_shows_durable_project_goal_and_current_native_generation():
    from scripts.collect_gx1_handover_readonly import handover_view
    goal = {"entry_timeframe": "M5", "data_priority": "26month MBP1",
            "entry_objective_alignment": "minute-to-many-hour MFE and low pre-MFE MAE; days support"}
    native = {"status": "M1_FEATURES_COMPLETE_DYNAMIC_SOURCE_UNQUALIFIED", "physical_dataset_published": False,
              "physical_dataset_input_qualification_complete": False,
              "physical_dataset_normalization_complete": False,
              "training_started": False, "raw_stage": {"old_receipts": "omitted"},
              "derived_timeframe_stage": {"status": "FAILED_CONSUMED", "relaunch_allowed": False},
              "mbp1_completion_stage": {"status": "COMPLETE_CONSUMED", "completed_invocations": 1},
              "observed_smc_registry_stage": {"status": "COMPLETE_CONSUMED"},
              "trusted_record_restoration_stage": {"status": "COMPLETE_CONSUMED"},
              "final_train_registry_stage": {"status": "COMPLETE_CONSUMED"},
              "new_generation_m5_feature_stage": {"status": "COMPLETE_CONSUMED"},
              "new_generation_m1_feature_stage": {"status": "COMPLETE_CONSUMED"},
              "dynamic_m5_entry_implementation": {
                  "status": "IMPLEMENTING_SOURCE_NOT_QUALIFIED",
                  "training_phase": "entry_only_dynamic_m5_path",
                  "emission_scope": "m5_dynamic_observed",
                  "query_domain_minutes": {"first": 1, "last": 480},
                  "native_training_admitted": False,
                  "candidate_quality_value_admitted": False,
                  "prior_fixed95_draft_execution_authorized": False,
                  "exit_training_authorized": False, "test_data_used": False,
                  "physical_dataset_stage_032": {"old_receipts": "omitted"},
                  "train_rms_parity_resume4_stage_117": {"history": "omitted"}},
              "native_binding_gaps": ["new physical outputs unqualified"]}
    status = {"decision": "OBSERVATION_ONLY_NOT_RUN_AUTHORITY", "current_work": {
        "project_goal": goal, "native_gc_rebuild_20261017": native,
        "current_blocker": "normalization and parity", "historical_scope": {"do_not_dump": True}}}
    out = handover_view(status)
    assert out["current_work"]["project_goal"] == goal
    assert "historical_scope" not in out["current_work"]
    assert out["decision"] == "OBSERVATION_ONLY_NOT_RUN_AUTHORITY"
    shown = out["current_work"]["native_gc_rebuild_20261017"]
    assert shown["native_binding_gaps"] == native["native_binding_gaps"]
    dynamic = shown["dynamic_m5_entry_implementation"]
    assert dynamic["training_phase"] == "entry_only_dynamic_m5_path"
    assert dynamic["query_domain_minutes"] == {"first": 1, "last": 480}
    for name in ("native_training_admitted", "candidate_quality_value_admitted",
                 "prior_fixed95_draft_execution_authorized", "exit_training_authorized", "test_data_used"):
        assert dynamic[name] is False
    assert shown["physical_dataset_input_qualification_complete"] is False
    assert "old_receipts" not in json.dumps(out) and '"history"' not in json.dumps(out)
    assert "new_generation_m1_feature_stage" not in shown


def test_declared_failed_unknown_test_observation_is_visible_and_blocks_readiness(fixture, monkeypatch):
    path, policy = _policy(fixture)
    terminal = Path(policy["current_work"]["latest_terminal"]["path"])
    value = {"status": "FAILED_NO_ADMISSION", "exit_code": 1, "source_unchanged": True,
             "test_data_used": None, "test_access_observation": "unproved_after_failure"}
    terminal.write_text(json.dumps(value))
    policy["current_work"]["latest_terminal"]["sha256"] = hashlib.sha256(terminal.read_bytes()).hexdigest()
    path.write_text(json.dumps(policy))
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness',
                        lambda _: {"decision": "READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES", "blocked_reasons": []})
    out = current_status(fixture)
    assert out["latest_terminal_receipt"] == value
    assert out["latest_terminal_evidence_gaps"] == ["test_data_used_unproved_after_failure"]
    assert out["next_run"]["decision"] == "BLOCKED"
    assert out["next_run"]["blocked_reasons"] == ["latest_failed_terminal_test_isolation_unproven"]


@pytest.fixture
def dynamic_readiness_policy(fixture):
    from gx1.contracts.entry_model_native_training_objective_v1 import ENTRY_ONLY_DYNAMIC_M5_PATH_TRAINING_PHASE
    path, policy = _policy(fixture)
    policy["current_work"]["native_gc_rebuild_20261017"] = {"dynamic_m5_entry_implementation": {
        "training_phase": ENTRY_ONLY_DYNAMIC_M5_PATH_TRAINING_PHASE}}
    policy["required_val_profile"] = {"max_model_forwards": 16, "max_state_views": 256,
        "max_wall_seconds": 10800, "progress_interval_forwards": 16}
    path.write_text(json.dumps(policy))
    return path, policy


@pytest.mark.parametrize("enabled", [False, True])
def test_dynamic_readiness_profile_observation_never_grants_native_admission(fixture, dynamic_readiness_policy, enabled):
    path, policy = dynamic_readiness_policy
    policy["training_enabled"] = enabled
    path.write_text(json.dumps(policy))
    observed = next_run_readiness(fixture)
    assert observed["required_val_profile"] == policy["required_val_profile"]
    assert observed["decision"] == "BLOCKED"
    assert "native_window_binding_required" in observed["blocked_reasons"]
    assert "resume_equivalence_missing" in observed["blocked_reasons"]
    assert observed["training_started"] is False and "native_window_scope" not in observed
    assert observed["native_invocation_seconds"] == 12000 and observed["outer_guard_seconds"] == 13800


@pytest.mark.parametrize("fault", ["no_scope", "missing_phase", "legacy_phase", "malformed_scope", "legacy_profile",
    "missing_field", "extra_exit_field", "changed_value", "float_value", "bool_value", "invocation_cap", "outer_cap"])
def test_dynamic_readiness_profile_requires_explicit_scope_exact_types_and_unchanged_caps(fixture, dynamic_readiness_policy, fault):
    path, policy = dynamic_readiness_policy
    rebuild = policy["current_work"]["native_gc_rebuild_20261017"]
    if fault == "no_scope": rebuild.pop("dynamic_m5_entry_implementation")
    elif fault == "missing_phase": rebuild["dynamic_m5_entry_implementation"].pop("training_phase")
    elif fault == "legacy_phase": rebuild["dynamic_m5_entry_implementation"]["training_phase"] = "joint_fitted_q"
    elif fault == "malformed_scope": rebuild["dynamic_m5_entry_implementation"] = None
    elif fault == "legacy_profile": policy["required_val_profile"] = {"policy_batch_size": 256,
        "cpu_pipeline_workers": 8, "max_wall_seconds": 10800, "progress_interval_forwards": 64}
    elif fault == "missing_field": policy["required_val_profile"].pop("max_state_views")
    elif fault == "extra_exit_field": policy["required_val_profile"]["policy_batch_size"] = 256
    elif fault == "changed_value": policy["required_val_profile"]["max_model_forwards"] += 1
    elif fault == "float_value": policy["required_val_profile"]["max_model_forwards"] = 16.0
    elif fault == "bool_value": policy["required_val_profile"]["progress_interval_forwards"] = True
    elif fault == "invocation_cap": policy["native_invocation_seconds"] += 1
    else: policy["outer_guard_seconds"] += 1
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="NEXT_RUN_PERFORMANCE_PROFILE_INVALID"):
        next_run_readiness(fixture)


def test_readiness_legacy_profile_without_dynamic_scope_is_unchanged(fixture):
    path, policy = _policy(fixture)
    observed = next_run_readiness(fixture)
    assert observed["required_val_profile"] == policy["required_val_profile"] == {
        "policy_batch_size": 256, "cpu_pipeline_workers": 8,
        "max_wall_seconds": 10800, "progress_interval_forwards": 64}
    assert observed["decision"] == "BLOCKED" and observed["training_started"] is False
    assert "native_window_binding_required" in observed["blocked_reasons"]


@pytest.fixture
def native_scope_binding_witness(bound_window, monkeypatch, tmp_path):
    """Exercise the real collector gates and physical hash owner on small bytes."""
    from gx1.contracts import local_random_access_campaign_v2 as hashes
    from gx1.contracts import unified_exit_native_candidate_campaign_v1 as native
    repo, _policy_value, _recipe, _window, _write, publish = bound_window
    arguments = publish()
    shared = tmp_path / "shared-physical-binding.bin"
    shared.write_bytes(b"scoped native readiness witness\n" * 64)
    binding = {"path": str(shared), "sha256": hashlib.sha256(shared.read_bytes()).hexdigest()}
    reads = []
    faults = {}
    raw_hash = hashes._file_sha256_uncached
    original_window = native.require_native_window_policy
    original_scope = native.require_native_run_scope

    def counted_hash(path, **kwargs):
        if path == shared:
            reads.append(path)
        return raw_hash(path, **kwargs)

    def witness_window(*args, **kwargs):
        hashes.require_binding(binding, label="physical scope witness", verify_file=True)
        if faults.get("raise_at") == "window":
            raise RuntimeError("injected window validation failure")
        return original_window(*args, **kwargs)

    def witness_scope(*args, **kwargs):
        if faults.get("mutate"):
            shared.write_bytes(b"X" * shared.stat().st_size)
        hashes.require_binding(binding, label="physical scope witness", verify_file=True)
        if faults.get("raise_at") == "scope":
            raise RuntimeError("injected scope validation failure")
        return original_scope(*args, **kwargs)

    monkeypatch.setattr(hashes, "_file_sha256_uncached", counted_hash)
    monkeypatch.setattr(native, "require_native_window_policy", witness_window)
    monkeypatch.setattr(native, "require_native_run_scope", witness_scope)
    return repo, arguments, shared, reads, faults, hashes


def test_native_readiness_reuses_physical_digest_only_within_its_operation(native_scope_binding_witness):
    repo, arguments, shared, reads, _faults, hashes = native_scope_binding_witness
    assert hashes._FILE_VERIFICATION_MEMO.get() is None
    first = next_run_readiness(repo, **arguments)
    assert first["decision"] == "READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES"
    assert first["training_started"] is False
    assert len(reads) == 1
    assert hashes._FILE_VERIFICATION_MEMO.get() is None
    hashes.file_sha256(shared)
    assert len(reads) == 2
    second = next_run_readiness(repo, **arguments)
    assert second["decision"] == first["decision"]
    assert second["native_window_scope"] == first["native_window_scope"]
    assert second["training_started"] is False
    assert len(reads) == 3
    assert hashes._FILE_VERIFICATION_MEMO.get() is None


@pytest.mark.parametrize("where", ["window", "scope"])
def test_native_readiness_scope_resets_after_validation_exception(native_scope_binding_witness, where):
    repo, arguments, shared, reads, faults, hashes = native_scope_binding_witness
    faults["raise_at"] = where
    with pytest.raises(RuntimeError, match="injected .* validation failure"):
        next_run_readiness(repo, **arguments)
    assert len(reads) == 1
    assert hashes._FILE_VERIFICATION_MEMO.get() is None
    hashes.file_sha256(shared)
    assert len(reads) == 2


def test_native_readiness_rejects_changed_physical_binding_inside_scope(native_scope_binding_witness):
    repo, arguments, shared, reads, faults, hashes = native_scope_binding_witness
    faults["mutate"] = True
    with pytest.raises(hashes.RandomAccessCampaignError, match="SHA-256"):
        next_run_readiness(repo, **arguments)
    assert len(reads) == 2
    assert hashes._FILE_VERIFICATION_MEMO.get() is None
    hashes.file_sha256(shared)
    assert len(reads) == 3


@pytest.mark.parametrize("source_only", [False, True])
def test_original_goal_is_bound_without_granting_execution(fixture, monkeypatch, source_only):
    path, policy = _policy(fixture)
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    observed = current_status(fixture, source_only=source_only)
    assert observed['original_project_goal'] == policy['original_project_goal']
    assert observed['decision'] == 'OBSERVATION_ONLY_NOT_RUN_AUTHORITY'
    assert observed['training_enabled'] == policy['training_enabled']
    assert observed['full_epoch_training_allowed'] == policy['full_epoch_training_allowed']
    assert observed['full_val_allowed'] == policy['full_val_allowed']


@pytest.mark.parametrize("source_only", [False, True])
@pytest.mark.parametrize("fault", ["undeclared", "extra_field", "wrong_path", "relative_path", "hash", "bytes", "missing", "symlink"])
def test_original_goal_fails_closed_before_any_terminal_read(fixture, monkeypatch, source_only, fault):
    path, policy = _policy(fixture)
    original = Path(policy['original_project_goal']['path'])
    if fault == 'undeclared':
        policy.pop('original_project_goal')
    elif fault == 'extra_field':
        policy['original_project_goal']['authority'] = 'launch'
    elif fault in ('wrong_path', 'relative_path'):
        policy['original_project_goal']['path'] = str(fixture / 'source.txt') if fault == 'wrong_path' else 'docs/ORIGINAL_PROJECT_GOAL.md'
    elif fault == 'hash':
        policy['original_project_goal']['sha256'] = '0' * 64
    elif fault == 'bytes':
        original.write_text('Changed original request')
    elif fault == 'missing':
        original.unlink()
    else:
        original.unlink()
        original.symlink_to(fixture / 'source.txt')
    path.write_text(json.dumps(policy))
    terminal = Path(policy['current_work']['latest_terminal']['path'])
    terminal.unlink()
    def unexpected(_):
        raise AssertionError('invalid original goal must not inspect workloads')
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', unexpected)
    with pytest.raises(ValueError, match='ORIGINAL_PROJECT_GOAL|original_project_goal'):
        current_status(fixture, source_only=source_only)


def _prepared_five_year_fixture(repo):
    path, policy = _policy(repo)
    stage = 'native_m5_ta_atr03_five_year_fit_20261120_001'
    plan_path = repo / 'configs/research/NATIVE_M5_TA_ATR03_FIVE_YEAR_FIT_20261120_001.json'
    plan_path.parent.mkdir(parents=True)
    output_root = repo.parent / 'five_year_main'
    plan = {'stage': stage, 'mode': 'ta_five_year_main', 'output_root': str(output_root),
            'limits': {'optimizer_steps': 5540}}
    plan_path.write_text(json.dumps(plan))
    plan_ref = {'path': str(plan_path), 'sha256': hashlib.sha256(plan_path.read_bytes()).hexdigest()}
    readiness_path = repo.parent / 'TRAINING_READY.json'
    readiness = {'schema_version': 'gx1_five_year_training_readiness_v1',
                 'status': 'READY_NOT_ADMITTED_NOT_STARTED', 'main_plan': plan_ref,
                 'main_limits': plan['limits'], 'current_training_flags_closed': True,
                 'main_output_root_absent': True, 'test_data_used': False}
    readiness_path.write_text(json.dumps(readiness))
    policy['current_work']['current_research_id'] = 'native_m5_five_year_preparation_goal_20261120'
    policy[stage] = {'status': 'PREPARED_NOT_ADMITTED', 'plan': plan_ref,
                     'output_root': str(output_root), 'max_invocations': 1,
                     'claimed_invocations': 0, 'completed_invocations': 0, 'remaining_invocations': 0,
                     'execution_authorized': False, 'training_authorized': False,
                     'test_authorized': False, 'relaunch_allowed': False, 'main_training_started': False,
                     'ready_for_later_one_use_admission': True,
                     'training_readiness': {'path': str(readiness_path),
                         'sha256': hashlib.sha256(readiness_path.read_bytes()).hexdigest()}}
    for key in ('training_enabled', 'native_training_enabled', 'full_epoch_training_allowed', 'full_val_allowed'):
        policy[key] = False
    path.write_text(json.dumps(policy))
    return path, policy, stage, plan_path, readiness_path, output_root


def test_active_prepared_five_year_is_separate_from_legacy_entry_gates(fixture, monkeypatch):
    _prepared_five_year_fixture(fixture)
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness',
                        lambda _: {'decision': 'BLOCKED', 'blocked_reasons': ['gpu_batch256_parity_missing']})
    out = current_status(fixture)
    assert out['next_run']['decision'] == 'PREPARED_NOT_ADMITTED'
    assert out['next_run']['blocked_reasons'] == ['current_plan_not_admitted']
    assert out['next_run']['run_authority'] is False
    assert out['next_run']['admission_requires_fresh_source_and_hardware_checks'] is True
    legacy = out['legacy_native_campaign_readiness']
    assert legacy['scope'] == 'legacy_native_entry_window_campaign'
    assert legacy['blocked_reasons'] == ['gpu_batch256_parity_missing']


@pytest.mark.parametrize('mutation', ('plan_hash', 'readiness_hash', 'wrong_plan', 'wrong_limits',
    'output_exists', 'claimed', 'training_open', 'execution_open', 'test_used'))
def test_prepared_five_year_cannot_soft_pass_mismatches(fixture, mutation):
    from scripts.collect_gx1_handover_readonly import prepared_five_year_observation
    _, policy, stage, plan_path, readiness_path, output_root = _prepared_five_year_fixture(fixture)
    gate = policy[stage]
    readiness = json.loads(readiness_path.read_text())
    if mutation == 'plan_hash':
        plan_path.write_text(plan_path.read_text() + ' ')
    elif mutation == 'readiness_hash':
        readiness_path.write_text(readiness_path.read_text() + ' ')
    elif mutation == 'wrong_plan':
        readiness['main_plan'] = {'path': str(plan_path), 'sha256': '0' * 64}
    elif mutation == 'wrong_limits':
        readiness['main_limits'] = {'optimizer_steps': 1}
    elif mutation == 'output_exists':
        output_root.mkdir()
    elif mutation == 'claimed':
        gate['claimed_invocations'] = 1
    elif mutation == 'training_open':
        policy['training_enabled'] = True
    elif mutation == 'execution_open':
        gate['execution_authorized'] = True
    elif mutation == 'test_used':
        readiness['test_data_used'] = True
    if mutation in ('wrong_plan', 'wrong_limits', 'test_used'):
        readiness_path.write_text(json.dumps(readiness))
        gate['training_readiness']['sha256'] = hashlib.sha256(readiness_path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='CURRENT_FIVE_YEAR_'):
        prepared_five_year_observation(fixture, policy)


def test_later_five_year_state_never_inherits_prepared_or_legacy_ready(fixture):
    from scripts.collect_gx1_handover_readonly import prepared_five_year_observation
    _, policy, stage, _, _, _ = _prepared_five_year_fixture(fixture)
    policy[stage]['status'] = 'ADMITTED_ONE_USE'
    result = prepared_five_year_observation(fixture, policy)
    assert result['decision'] == 'BLOCKED'
    assert result['run_authority'] is False
    assert result['recorded_status'] == 'ADMITTED_ONE_USE'


def _twenty_review(repo, *, state='REVIEWING', complete=False):
    from scripts.collect_gx1_handover_readonly import qualification_observation
    definition = repo/'docs/NATIVE_QUALIFICATION_20_STEPS.json'
    definition.parent.mkdir(exist_ok=True)
    definition.write_text(json.dumps({'schema_version':'gx1_twenty_step_qualification_requirements_v1',
        'requirements':[{'id':f'{i:02d}','title':f'Gate {i}','acceptance':'Scoped evidence required'} for i in range(1,21)]}))
    receipt = repo/'receipt.json'; receipt.write_text('{"fixture_evidence_only":true}\n')
    binding = {'path':str(receipt),'sha256':hashlib.sha256(receipt.read_bytes()).hexdigest()}
    review = {'status':'ACTIVE_20_STEP_REVIEW_AND_REPAIR','qualification_complete':complete,
        'requirements':{'path':str(definition),'sha256':hashlib.sha256(definition.read_bytes()).hexdigest()},
        'steps':{f'{i:02d}':{'status':state,'evidence':[binding] if state=='PASS' else []} for i in range(1,21)}}
    return qualification_observation, {'native_twenty_step_qualification_20261123_001':review}, review


def test_qualification_review_absent_has_no_legacy_fallback(fixture):
    from scripts.collect_gx1_handover_readonly import qualification_observation
    assert qualification_observation(fixture,{}) is None


def test_qualification_review_reports_open_fail_unknown_and_no_run_authority(fixture):
    call,policy,review=_twenty_review(fixture)
    review['steps']['03']['status']='UNKNOWN';review['steps']['15']['status']='FAIL'
    result=call(fixture,policy)
    assert result['counts']=={'NOT_REVIEWED':0,'REVIEWING':18,'PASS':0,'FAIL':1,'UNKNOWN':1}
    assert len(result['open_steps'])==20 and result['decision']=='OPEN_QUALIFICATION_REQUIREMENTS'
    assert result['qualification_complete'] is False and result['run_authority'] is False


@pytest.mark.parametrize('complete,status',[(True,'ACTIVE_20_STEP_REVIEW_AND_REPAIR'),(False,'ALL_20_APPROVED')])
def test_qualification_review_cannot_approve_with_open_requirements(fixture,complete,status):
    call,policy,review=_twenty_review(fixture,complete=complete)
    review['status']=status
    with pytest.raises(ValueError,match='FALSE_COMPLETION_WITH_OPEN_STEPS'):call(fixture,policy)


@pytest.mark.parametrize('mutation',['missing_step','extra_step','invalid_state','definition_sha'])
def test_qualification_review_rejects_incomplete_or_tampered_record(fixture,mutation):
    call,policy,review=_twenty_review(fixture)
    if mutation=='missing_step':review['steps'].pop('20')
    elif mutation=='extra_step':review['steps']['21']={'status':'PASS','evidence':[]}
    elif mutation=='invalid_state':review['steps']['01']['status']='READY_CLEAN_WORKTREE'
    else:review['requirements']['sha256']='0'*64
    with pytest.raises(ValueError,match='QUALIFICATION_'):call(fixture,policy)


def test_qualification_review_pass_needs_bound_receipt(fixture):
    call,policy,review=_twenty_review(fixture)
    review['steps']['01']={'status':'PASS','evidence':[]}
    with pytest.raises(ValueError,match='PASS_EVIDENCE_REQUIRED_01'):call(fixture,policy)


def test_qualification_review_rejects_changed_pass_evidence(fixture):
    call,policy,review=_twenty_review(fixture,state='PASS',complete=True)
    (fixture/'receipt.json').write_text('{"changed":true}')
    with pytest.raises(ValueError,match='EVIDENCE_SHA_01'):call(fixture,policy)


def test_qualification_review_does_not_open_weight_payload(fixture,monkeypatch):
    from scripts import collect_gx1_handover_readonly as owner
    call,policy,review=_twenty_review(fixture)
    review['steps']['01']={'status':'PASS','evidence':[{'path':str(fixture/'weights.pt'),'sha256':'0'*64}]}
    opened=[];original=owner._regular_file
    def checked(path,*,label):
        opened.append(path);return original(path,label=label)
    monkeypatch.setattr(owner,'_regular_file',checked)
    with pytest.raises(ValueError,match='METADATA_RECEIPT_REQUIRED_01'):call(fixture,policy)
    assert str(fixture/'weights.pt') not in opened


def test_qualification_review_all_recorded_pass_still_grants_no_run(fixture):
    call,policy,review=_twenty_review(fixture,state='PASS',complete=True)
    result=call(fixture,policy)
    assert result['counts']['PASS']==20 and result['open_steps']==[]
    assert result['decision']=='RECORDED_20_STEP_APPROVAL' and result['run_authority'] is False


def test_qualification_review_is_retained_in_source_only_handover(fixture):
    from scripts.collect_gx1_handover_readonly import handover_view
    path,policy=_policy(fixture)
    _,addition,_=_twenty_review(fixture)
    policy.update(addition);path.write_text(json.dumps(policy))
    observed=handover_view(current_status(fixture,source_only=True))
    assert observed['qualification_review']['decision']=='OPEN_QUALIFICATION_REQUIREMENTS'
    assert observed['decision']=='OBSERVATION_ONLY_NOT_RUN_AUTHORITY'


def _active_twenty_status_fixture(repo, *, selector='active_stage', complete=False):
    path, policy = _policy(repo)
    _, addition, review = _twenty_review(repo, state='PASS', complete=complete)
    if not complete:
        for ident in ('14', '15', '16'):
            review['steps'][ident] = {'status': 'FAIL', 'evidence': []}
        for ident in ('17', '18', '19', '20'):
            review['steps'][ident] = {'status': 'UNKNOWN', 'evidence': []}
    policy.update(addition)
    policy['current_work'][selector] = 'native_twenty_step_qualification_20261123_001'
    for flag in ('training_enabled', 'native_training_enabled', 'native_launch_authorized',
                 'full_epoch_training_allowed', 'full_val_allowed'):
        policy[flag] = False
    path.write_text(json.dumps(policy))
    return path, policy, review


@pytest.mark.parametrize('selector', ['active_stage', 'current_research_id'])
def test_active_qualification_display_replaces_legacy_ready_without_run_authority(fixture, monkeypatch, selector):
    path, _, _ = _active_twenty_status_fixture(fixture, selector=selector)
    before = path.read_bytes()
    legacy = {'decision': 'READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES', 'blocked_reasons': []}
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness', lambda _: legacy)
    out = current_status(fixture)
    assert out['next_run']['decision'] == 'BLOCKED' and out['next_run']['run_authority'] is False
    assert out['next_run']['open_steps'] == ['14', '15', '16', '17', '18', '19', '20']
    assert out['next_run']['open_steps'] == out['qualification_review']['open_steps']
    assert 'current_plan_not_admitted' in out['next_run']['blocked_reasons']
    assert out['legacy_native_campaign_readiness'] == {'scope': 'legacy_native_entry_window_campaign', **legacy}
    assert legacy == {'decision': 'READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES', 'blocked_reasons': []}
    assert path.read_bytes() == before


def test_active_qualification_all_recorded_pass_still_does_not_admit_current_plan(fixture, monkeypatch):
    _active_twenty_status_fixture(fixture, complete=True)
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness',
        lambda _: {'decision': 'READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES', 'blocked_reasons': []})
    out = current_status(fixture)
    assert out['qualification_review']['qualification_complete'] is True
    assert out['next_run']['decision'] == 'BLOCKED' and out['next_run']['run_authority'] is False
    assert out['next_run']['open_steps'] == []
    assert out['next_run']['blocked_reasons'] == ['current_plan_not_admitted']


def test_inactive_qualification_record_preserves_legacy_readiness_behavior(fixture, monkeypatch):
    path, policy, _ = _active_twenty_status_fixture(fixture)
    policy['current_work']['active_stage'] = policy['current_work']['current_research_id'] = 'different_research'
    path.write_text(json.dumps(policy))
    legacy = {'decision': 'READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES', 'blocked_reasons': []}
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness', lambda _: legacy)
    out = current_status(fixture)
    assert out['next_run'] == legacy and 'legacy_native_campaign_readiness' not in out
    assert out['qualification_review']['open_steps'] == ['14', '15', '16', '17', '18', '19', '20']


def test_active_qualification_keeps_failed_terminal_test_gap_blocker(fixture, monkeypatch):
    path, policy, _ = _active_twenty_status_fixture(fixture)
    terminal = Path(policy['current_work']['latest_terminal']['path'])
    terminal.write_text(json.dumps({'exit_code': 1, 'source_unchanged': True}))
    policy['current_work']['latest_terminal']['sha256'] = hashlib.sha256(terminal.read_bytes()).hexdigest()
    path.write_text(json.dumps(policy))
    legacy = {'decision': 'READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES', 'blocked_reasons': []}
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness', lambda _: legacy)
    out = current_status(fixture)
    assert out['next_run']['decision'] == 'BLOCKED' and out['next_run']['run_authority'] is False
    assert 'latest_failed_terminal_test_isolation_unproven' in out['next_run']['blocked_reasons']
    assert out['legacy_native_campaign_readiness']['blocked_reasons'] == []


def test_active_qualification_display_requires_validated_record_before_readiness(fixture, monkeypatch):
    path, policy, review = _active_twenty_status_fixture(fixture)
    review['steps']['01']['status'] = 'READY_IS_NOT_QUALIFICATION'
    path.write_text(json.dumps(policy))
    def forbidden(*args): raise AssertionError('unvalidated qualification reached readiness or process observation')
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', forbidden)
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness', forbidden)
    with pytest.raises(ValueError, match='QUALIFICATION_STEP_STATE_01'):
        current_status(fixture)


def _accepted_all_tf_replay_status_fixture(repo, *, fault=None):
    path, policy, _ = _active_twenty_status_fixture(repo)
    name = 'NATIVE_PROVIDER_HLC_ALL_TF_COLD_REPLAY_20261124_001'
    stage = name.lower()
    root = repo.parent/(name+'_cold'); root.mkdir()
    def write(target, value):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value))
        return {'path': str(target), 'sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
    plan = write(repo/'configs/research'/(name+'.json'), {'stage': stage})
    claim = write(root/'CLAIM.json', {'plan': plan, 'lane': 'cold'})
    result = {'status': 'COMPLETE_ALL_TF_TECHNICAL_COLD_REPLAY', 'plan': plan, 'claim': claim,
              'source_inputs_policy_boot_unchanged': True, 'test_data_used': False}
    if fault == 'missing_TEST': result.pop('test_data_used')
    elif fault == 'true_TEST': result['test_data_used'] = True
    elif fault == 'missing_source': result.pop('source_inputs_policy_boot_unchanged')
    result_ref = write(root/'RESULT.json', result)
    terminal = {'status': 'COMPLETE', 'exit_code': 0, 'plan': plan, 'claim': claim,
                'result': result_ref, 'remaining_invocations': 0, 'relaunch_allowed': False}
    terminal_ref = write(root/'TERMINAL.json', terminal)
    cold = {'claim': claim, 'result': result_ref, 'terminal': terminal_ref}
    acceptance = {'schema_version': 'gx1_all_tf_segmented_replay_acceptance_v1',
        'status': 'ACCEPTED_OWN_ALL_TF_C2_TO_STEP3_COLD_REPLAY_TECHNICAL_ONLY', 'plan': plan,
        'all10_proofs_bitexact': True, 'both_lanes_complete_consumed': True,
        'all5_training_flags_false': True, 'lanes': {'cold': cold}}
    acceptance_ref = write(repo.parent/'ALL_TF_REPLAY_ACCEPTANCE001.json', acceptance)
    policy['native_twenty_step_qualification_20261123_001']['v2_all_TF_segmented_replay_acceptance'] = acceptance_ref
    policy[stage] = {'status': 'COMPLETE_CONSUMED_CLOSED', 'plan': plan, 'relaunch_allowed': False,
        'main_fit_authorized': False, 'test_authorized': False, 'full_epoch_training_allowed': False,
        'lanes': {lane: {'execution_authorized': False, 'remaining_invocations': 0} for lane in ('warm', 'cold')},
        'executions': {'cold': cold}}
    if fault == 'open_gate': policy[stage]['lanes']['warm']['execution_authorized'] = True
    policy['current_work'].update(latest_terminal=terminal_ref, terminal_exit_code=0,
        source_unchanged_at_terminal=True, training_started=False,
        training_started_scope='Technical replay only; main learning not started', current_function_main_started=False)
    path.write_text(json.dumps(policy))
    if fault == 'acceptance_hash':
        Path(acceptance_ref['path']).write_text(Path(acceptance_ref['path']).read_text()+' ')
    return path, root, terminal, result_ref, acceptance_ref


def test_active_qualification_observes_accepted_replay_RESULT_without_rewriting_terminal(fixture, monkeypatch):
    from scripts.collect_gx1_handover_readonly import handover_view
    path, root, terminal, result_ref, acceptance_ref = _accepted_all_tf_replay_status_fixture(fixture)
    before = {target: target.read_bytes() for target in (path, root/'TERMINAL.json', root/'RESULT.json')}
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness',
        lambda _: {'decision': 'READY_FOR_EXISTING_BOUND_CAMPAIGN_GATES', 'blocked_reasons': []})
    out = current_status(fixture)
    assert out['latest_terminal_receipt'] == terminal
    assert 'source_unchanged' not in terminal and 'test_data_used' not in terminal
    witness = out['latest_terminal_observation_witness']
    assert witness['acceptance'] == acceptance_ref and witness['result'] == result_ref
    assert witness['source_unchanged'] is True and witness['test_data_used'] is False
    assert witness['source_witness'] == 'RESULT.source_inputs_policy_boot_unchanged'
    assert witness['test_witness'] == 'RESULT.test_data_used'
    assert witness['run_authority'] is False and witness['original_terminal_unchanged'] is True
    assert out['next_run']['decision'] == 'BLOCKED' and out['next_run']['run_authority'] is False
    shown = handover_view(out)
    assert shown['current_work']['training_started_scope'] == out['current_work']['training_started_scope']
    assert shown['current_work']['current_function_main_started'] is False
    assert all(target.read_bytes() == raw for target, raw in before.items())


@pytest.mark.parametrize('fault', ['missing_TEST', 'true_TEST', 'missing_source', 'acceptance_hash', 'open_gate'])
def test_active_qualification_replay_observation_cannot_invent_witnesses_or_inherit_open_gate(fixture, monkeypatch, fault):
    _accepted_all_tf_replay_status_fixture(fixture, fault=fault)
    def forbidden(*args): raise AssertionError('invalid replay observation reached readiness or process observation')
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', forbidden)
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness', forbidden)
    with pytest.raises(ValueError, match='ALL_TF_REPLAY_OBSERVATION_'):
        current_status(fixture)


def _technical_closed_fixture(repo):
    from scripts import collect_gx1_handover_readonly as reader
    path,policy=_policy(repo)
    _,addition,review=_twenty_review(repo,state='PASS',complete=False)
    for ident in('03','07','09','19'):review['steps'][ident]={'status':'UNKNOWN','evidence':[]}
    for ident in('11','12','15'):review['steps'][ident]={'status':'FAIL','evidence':[]}
    policy.update(addition)
    def write(path,body):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(body,sort_keys=True))
        return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    main=reader.TECHNICAL_MAIN_STAGE;cold=reader.TECHNICAL_COLD_STAGE
    root=repo.parent/'runs'/cold.upper();evidence=repo.parent/'runs'/'GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001'
    plan=write(repo/'configs/research'/(cold.upper()+'.json'),{'run_id':cold.upper(),'stage':cold,'lane':'cold','output_root':str(root)})
    claim=write(root/'CLAIM.json',{'plan':plan,'run_id':cold.upper(),'remaining_invocations':0,'relaunch_allowed':False})
    result={'status':'COMPLETE_V3_M5_TECHNICAL_ONLY_COLD','plan':plan,'claim':claim,'error':None,
        'bookends':dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'),True),'test_data_used':False}
    result_ref=write(root/'RESULT.json',result)
    terminal={'status':'COMPLETE','exit_code':0,'plan':plan,'claim':claim,'result':result_ref,
        'remaining_invocations':0,'relaunch_allowed':False}
    terminal_ref=write(root/'TERMINAL.json',terminal)
    closed={k:False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','relaunch_allowed','test_authorized','spending_authorized')}
    policy[cold]={**closed,'status':'CLOSED_CONSUMED_COMPLETE','remaining_invocations':0,
        'plan':plan,'result':result_ref,'terminal':terminal_ref}
    source_owners={}
    for i in range(137):
        name=f'qualified_source/owner_{i:03d}.py';source=repo/name;source.parent.mkdir(exist_ok=True)
        source.write_text(f'# owner {i}\n');source_owners[name]=hashlib.sha256(source.read_bytes()).hexdigest()
    design=write(evidence/'execution_design.json',{'scope':'technical_only'})
    source_design=write(evidence/'source_design.json',{'scope':'technical_only'})
    scope=write(evidence/'scope_clearance.json',{'status':'PASS_TECHNICAL_ONLY_SCOPE'})
    q=write(evidence/'source_qualification.json',{'status':'PASS_SOURCE_ONLY','source_owners':source_owners,
        'design':design,'source_design':source_design})
    ready={'status':'READY_CLOSED_FOR_NEXT_AGENT_FULL_TRAINING','all6_flags_false':True,
        'remaining_MAIN_invocations':0,'MAIN_plan_ROOT_or_CLAIM_created':False,'full_epoch_trained':False,
        'large_training_this_agent_authorized':False,'design':design,'source_design':source_design,
        'scope_clearance':scope,'source_qualification':q,'source_owners':source_owners,
        'TRAIN_rows':354550,'TRAIN_batch_rows':96,'logical_batches':3694,'last_TRAIN_batch_rows':22,
        'FINAL_EVAL_forwards':1385,'EVAL_batch_rows':256,'last_EVAL_batch_rows':246,'checkpoint_publications':17}
    readiness=write(evidence/reader.TECHNICAL_CLOSED_READINESS_NAME,ready)
    policy[main]={**closed,'status':'SOURCE_PREPARATION_ONLY_NO_NN_ADMISSION','source_preparation_authorized':True,
        'remaining_invocations':0,'readiness':readiness,'readiness_status':ready['status'],
        'no_MAIN_plan_created':True,'design':design,'source_design':source_design,'scope_clearance':scope,
        'source_qualification':q,'source_owners':source_owners}
    for flag in('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave'):policy[flag]=False
    policy['current_work'].update(active_stage=main,current_research_id=main,latest_terminal=terminal_ref,
        latest_native_result=result_ref,terminal_exit_code=0,source_unchanged_at_terminal=True,
        training_started=False,current_function_main_started=False)
    path.write_text(json.dumps(policy));return path,policy,ready,write


def test_technical_closed_preparation_reports_both_scopes_without_approval(fixture,monkeypatch):
    path,policy,ready,write=_technical_closed_fixture(fixture)
    before=json.loads(json.dumps(policy['native_twenty_step_qualification_20261123_001']))
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes',lambda _:[])
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness',lambda _: {'decision':'BLOCKED','blocked_reasons':['legacy_entry_scope']})
    out=current_status(fixture)
    assert out['next_run']['decision']=='PREPARED_CLOSED_NOT_ADMITTED'
    assert out['next_run']['run_authority']is False and out['next_run']['training_started']is False
    assert out['next_run']['blocked_reasons']==['current_plan_not_admitted']
    assert out['qualification_review']['counts']['PASS']==13
    assert out['qualification_review']['counts']['FAIL']==3
    assert out['qualification_review']['counts']['UNKNOWN']==4
    assert out['qualification_review']['open_steps']==['03','07','09','11','12','15','19']
    assert out['qualification_review']['qualification_complete']is False
    assert policy['native_twenty_step_qualification_20261123_001']==before
    assert out['latest_terminal_observation_witness']['source_unchanged']is True
    assert out['latest_terminal_observation_witness']['original_terminal_unchanged']is True
    assert 'source_unchanged'not in out['latest_terminal_receipt']


@pytest.mark.parametrize('fault',['source','flag','gate','root','plan','readiness_hash','readiness_scope','qualification','selectors','terminal_binding'])
def test_technical_closed_preparation_rejects_stale_or_open_states(fixture,monkeypatch,fault):
    from scripts import collect_gx1_handover_readonly as reader
    path,policy,ready,write=_technical_closed_fixture(fixture);stage=reader.TECHNICAL_MAIN_STAGE;gate=policy[stage]
    if fault=='source':(fixture/next(iter(gate['source_owners']))).write_text('# changed\n')
    elif fault=='flag':policy['training_enabled']=True
    elif fault=='gate':gate['remaining_invocations']=True
    elif fault=='root':(Path(gate['readiness']['path']).parent.parent/stage.upper()).mkdir()
    elif fault=='plan':(fixture/'configs/research'/(stage.upper()+'.json')).write_text('{}')
    elif fault=='readiness_hash':Path(gate['readiness']['path']).write_text('{}')
    elif fault=='readiness_scope':
        ready['TRAIN_rows']=354549;gate['readiness']=write(Path(gate['readiness']['path']),ready)
    elif fault=='qualification':
        q=json.loads(Path(gate['source_qualification']['path']).read_text());q['status']='FAIL_SOURCE_ONLY'
        gate['source_qualification']=write(Path(gate['source_qualification']['path']),q)
        ready['source_qualification']=gate['source_qualification'];gate['readiness']=write(Path(gate['readiness']['path']),ready)
    elif fault=='selectors':policy['current_work']['active_stage']='native_twenty_step_qualification_20261123_001'
    else:policy['current_work']['latest_terminal']={'path':str(fixture/'old.json'),'sha256':'a'*64}
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError):reader.prepared_technical_only_observation(fixture,policy)


@pytest.mark.parametrize('fault',['result_sha','claim_plan','source_bookend','TEST','cold_open','plan_sha'])
def test_technical_cold_witness_is_exact_closed_result_claim_and_plan(fixture,fault):
    from scripts import collect_gx1_handover_readonly as reader
    path,policy,ready,write=_technical_closed_fixture(fixture);gate=policy[reader.TECHNICAL_COLD_STAGE]
    terminal=json.loads(Path(gate['terminal']['path']).read_text())
    if fault=='result_sha':Path(gate['result']['path']).write_text('{}')
    elif fault=='cold_open':gate['optimizer_authorized']=True
    elif fault=='plan_sha':Path(gate['plan']['path']).write_text('{}')
    elif fault=='claim_plan':
        claim=json.loads(Path(terminal['claim']['path']).read_text());claim['plan']={'path':'/tmp/wrong.json','sha256':'a'*64}
        terminal['claim']=write(Path(terminal['claim']['path']),claim)
    else:
        result=json.loads(Path(gate['result']['path']).read_text())
        if fault=='source_bookend':result['bookends']['sources']=False
        else:result['test_data_used']=True
        terminal['result']=write(Path(gate['result']['path']),result);gate['result']=terminal['result']
    with pytest.raises(ValueError):reader.completed_technical_only_terminal_observation(policy,gate['terminal'],terminal)


def test_later_main_status_does_not_inherit_closed_readiness_or_run_authority(fixture):
    from scripts import collect_gx1_handover_readonly as reader
    _,policy,_,_=_technical_closed_fixture(fixture)
    policy[reader.TECHNICAL_MAIN_STAGE]['status']='ADMITTED_EXACT_V3_M5_TECHNICAL_ONLY_FULL_TRAIN'
    policy['training_enabled']=True
    observed=reader.prepared_technical_only_observation(fixture,policy)
    assert observed['decision']=='BLOCKED'and observed['run_authority']is False
    assert observed['recorded_status']=='ADMITTED_EXACT_V3_M5_TECHNICAL_ONLY_FULL_TRAIN'
    assert observed['recorded_flags']['training_enabled']is True



def test_later_closed_main_terminal_can_be_observed_without_inheriting_preparation(fixture):
    from scripts import collect_gx1_handover_readonly as reader
    _,policy,_,write=_technical_closed_fixture(fixture);stage=reader.TECHNICAL_MAIN_STAGE
    root=fixture.parent/'runs'/stage.upper()
    plan=write(fixture/'configs/research'/(stage.upper()+'.json'),{'run_id':stage.upper(),'stage':stage,'lane':'main','output_root':str(root)})
    claim=write(root/'CLAIM.json',{'run_id':stage.upper(),'plan':plan,'remaining_invocations':0,'relaunch_allowed':False})
    result=write(root/'RESULT.json',{'status':'COMPLETE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN','plan':plan,'claim':claim,'error':None,
        'bookends':dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'),True),'test_data_used':False})
    terminal={'status':'COMPLETE','exit_code':0,'plan':plan,'claim':claim,'result':result,'remaining_invocations':0,'relaunch_allowed':False}
    binding=write(root/'TERMINAL.json',terminal)
    policy[stage].update(status='CLOSED_CONSUMED_COMPLETE',plan=plan,result=result,terminal=binding)
    observed=reader.completed_technical_only_terminal_observation(policy,binding,terminal)
    assert observed['scope']==stage and observed['run_authority']is False
    assert observed['source_unchanged']is True and observed['test_data_used']is False
    assert reader.prepared_technical_only_observation(fixture,policy)['decision']=='BLOCKED'


def _technical_published_fixture(repo, *, preflight=True, backup=True):
    from scripts import collect_gx1_handover_readonly as reader
    path,policy,ready,write=_technical_closed_fixture(repo);stage=reader.TECHNICAL_MAIN_STAGE;gate=policy[stage]
    root=Path(gate['readiness']['path']).parent.parent/stage.upper()
    plan={'schema_version':'gx1_native_v3_m5_side_mean_full_train_plan_v1','run_id':stage.upper(),'stage':stage,
        'lane':'main','output_root':str(root),'source_commit':reader._git(repo,'rev-parse','HEAD'),
        'source_owners':ready['source_owners'],'design':gate['design'],'source_design':gate['source_design'],
        'scope_clearance':gate['scope_clearance'],'main_source_qualification':gate['source_qualification'],
        'metadata_input_roles':['scope'],'inputs':{'scope':gate['scope_clearance']},'physical_input_identity':{'exact':'identity'}}
    plan['metadata']={'runtime':{'source_commit':plan['source_commit'],'status':'VERIFIED_IDLE_RUNTIME_CURRENT_BOOT',
        'cuda_initialized':False,'no_model_or_checkpoint_opened':True,
        'idle':{'gpu_compute_processes':[],'current_project_model_processes':[]},'observed_utc':'2026-11-29T10:00:00Z',
        'wsl_boot_id':'boot-id','physical_windows_boot_id':123}}
    gate.update(status='PREPARED_CLOSED_NOT_ADMITTED',no_MAIN_plan_created=False,lane='main',
        readiness_status='PREPARED_CLOSED_PLAN_PREFLIGHT_SOURCE_BACKUP_VERIFIED',
        plan=write(repo/'configs/research'/(stage.upper()+'.json'),plan))
    if preflight:
        proof={'status':'PREFLIGHT_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_METADATA_ONLY','plan':gate['plan'],
            'physical_input_identity':plan['physical_input_identity'],'models':0,'optimizers':0,'payloads_decoded':0,
            'CUDA_initialized':False,'CLAIM_created':False}
        receipt={'status':'PASS_METADATA_ONLY','canonical_outer_exit0':True,'preflight':proof,
            'hardware':{'accepted':True,'child_exit_code':0,'stop_or_fatal':False}}
        for key in ('hardware_guard_log','stdio_log','launch_log'):receipt[key]=write(root.parent/(key+'.log'),{'log':key})
        gate['preflight']=write(root.parent/'preflight.json',receipt)
    if backup:
        required=[gate[k]for k in('plan','design','source_design','source_qualification','scope_clearance','preflight')]
        required += [{'path':str(repo/n),'sha256':h}for n,h in ready['source_owners'].items()]
        required={v['path']:v for v in required}
        manifest=write(root.parent/'source_manifest.json',{'run_id':stage.upper(),'label':'SOURCE','files':list(required.values())})
        gate['source_backup']=write(root.parent/'source_backup.json',{'run_id':stage.upper(),'label':'SOURCE','manifest':manifest,
            'manifest_sha256':manifest['sha256'],'members_verified':len(required),'separate_mac_disk':True,
            'F_FULLFSYNC':True,'independent_member_readback':True})
    path.write_text(json.dumps(policy));return policy,gate,plan,write


@pytest.mark.parametrize('preflight,backup',[(False,False),(True,False),(True,True)])
def test_published_technical_main_reports_only_completed_prerequisites(fixture,monkeypatch,preflight,backup):
    from scripts import collect_gx1_handover_readonly as reader
    policy,gate,_,_=_technical_published_fixture(fixture,preflight=preflight,backup=backup)
    monkeypatch.setattr(reader,'_current_processes',lambda _:[])
    monkeypatch.setattr(reader,'next_run_readiness',lambda _: {'decision':'BLOCKED','blocked_reasons':['legacy_entry_scope']})
    out=current_status(fixture);observed=out['next_run']
    assert observed['decision']=='PREPARED_CLOSED_NOT_ADMITTED' and observed['run_authority']is False
    assert observed['training_started']is False and observed['plan']==gate['plan']
    assert ('signed hardware preflight'not in observed['pending_before_launch'])is preflight
    assert ('physical SOURCE backup'not in observed['pending_before_launch'])is backup
    assert 'snapshot-first one-use admission by next agent'in observed['pending_before_launch']
    assert out['qualification_review']['counts']=={'PASS':13,'FAIL':3,'UNKNOWN':4,'REVIEWING':0,'NOT_REVIEWED':0}


@pytest.mark.parametrize('fault',['plan_sha','runtime','flag','claimed_root','snapshot','preflight_sha','preflight_claim','backup_missing_member'])
def test_published_technical_main_rejects_stale_or_open_preparation(fixture,fault):
    from scripts import collect_gx1_handover_readonly as reader
    policy,gate,plan,write=_technical_published_fixture(fixture)
    root=Path(plan['output_root'])
    if fault=='plan_sha':Path(gate['plan']['path']).write_text('{}')
    elif fault=='runtime':
        plan['metadata']['runtime']['source_commit']='0'*40;gate['plan']=write(Path(gate['plan']['path']),plan)
    elif fault=='flag':policy['training_enabled']=True
    elif fault=='claimed_root':write(root/'CLAIM.json',{'claimed':True})
    elif fault=='snapshot':write(Path(gate['readiness']['path']).parent/(reader.TECHNICAL_MAIN_STAGE.upper()+'_ADMITTED_POLICY.json'),{})
    elif fault=='preflight_sha':Path(gate['preflight']['path']).write_text('{}')
    elif fault=='preflight_claim':
        receipt=json.loads(Path(gate['preflight']['path']).read_text());receipt['preflight']['CLAIM_created']=True
        gate['preflight']=write(Path(gate['preflight']['path']),receipt)
    else:
        receipt=json.loads(Path(gate['source_backup']['path']).read_text())
        manifest=json.loads(Path(receipt['manifest']['path']).read_text());manifest['files']=manifest['files'][1:]
        receipt['manifest']=write(Path(receipt['manifest']['path']),manifest)
        receipt['manifest_sha256']=receipt['manifest']['sha256'];receipt['members_verified']=len(manifest['files'])
        gate['source_backup']=write(Path(gate['source_backup']['path']),receipt)
    with pytest.raises(ValueError):reader.prepared_technical_only_observation(fixture,policy)


def _performance_policy_fixture(repo):
    from scripts import collect_gx1_handover_readonly as reader
    def binding(name,value):
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
        return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    parent=binding('configs/research/NATIVE_V3_M5_TECHNICAL_ONLY_FULL_TRAIN_20261129_001.json',{'output_root':str(repo/'not-created-MAIN')})
    protocol=binding('PROTOCOL.json',{'schema_version':'gx1_native_ta_performance_protocol_v1','stage':reader.PERFORMANCE_STAGE,'powers_w':[200,250],'baseline_restore_w':200,'parent_MAIN_plan':parent})
    p={'current_work':{'active_stage':reader.PERFORMANCE_STAGE,'current_research_id':reader.PERFORMANCE_STAGE},reader.PERFORMANCE_STAGE:{'status':'SOURCE_PREPARATION_ONLY_NOT_ADMITTED','protocol':protocol,'parent_MAIN_plan':parent},reader.TECHNICAL_MAIN_STAGE:{'status':'SUPERSEDED_CLOSED_UNCLAIMED_FOR_PERFORMANCE','plan':parent,'remaining_invocations':0,'execution_authorized':False},'full_epoch_training_allowed':False,'full_val_allowed':False,'exit_training_and_evaluation_this_wave':False}
    return p


def test_current_performance_preparation_never_reports_MAIN_authority(fixture):
    from scripts import collect_gx1_handover_readonly as reader
    p=_performance_policy_fixture(fixture);out=reader.performance_qualification_observation(fixture,p)
    assert out['decision']=='TECHNICAL_PERFORMANCE_QUALIFICATION_ONLY'and out['run_authority']is out['training_started']is False
    assert [v['recorded_status']for v in out['trials']]==['NOT_PREPARED','NOT_PREPARED']


@pytest.mark.parametrize('defect',['parent_exists','parent_open','full_epoch_open','wrong_protocol_hash'])
def test_current_performance_observation_rejects_wrong_scope(fixture,defect):
    from scripts import collect_gx1_handover_readonly as reader
    p=_performance_policy_fixture(fixture)
    if defect=='parent_exists':(fixture/'not-created-MAIN').mkdir()
    elif defect=='parent_open':p[reader.TECHNICAL_MAIN_STAGE]['execution_authorized']=True
    elif defect=='full_epoch_open':p['full_epoch_training_allowed']=True
    else:p[reader.PERFORMANCE_STAGE]['protocol']['sha256']='0'*64
    with pytest.raises(ValueError):reader.performance_qualification_observation(fixture,p)


def test_actual_current_performance_observation_matches_bound_protocol():
    repo = Path(__file__).resolve().parents[1]
    policy = json.loads((repo / 'NEXT_RUN_POLICY.json').read_text())
    from scripts.collect_gx1_handover_readonly import PERFORMANCE_STAGE, performance_qualification_observation
    policy['current_work'] = {**policy['current_work'], 'active_stage':PERFORMANCE_STAGE, 'current_research_id':PERFORMANCE_STAGE}
    protocol = json.loads(Path(policy[PERFORMANCE_STAGE]['protocol']['path']).read_text())
    expected = [protocol['trial_run_ids'][str(w)].lower() for w in (200, 250)]
    observed = performance_qualification_observation(repo, policy)
    assert [v['scope'] for v in observed['trials']] == expected
    assert [v['plan'] for v in observed['trials'] if 'plan' in v] == [policy[n]['plan'] for n in expected if 'plan' in policy.get(n, {})]
    assert observed['run_authority'] is False


def _recovery_policy_fixture(repo):
    from scripts import collect_gx1_handover_readonly as reader
    def binding(name, value):
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
        return {'path':str(path), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    roles={r:{'run_id':'NATIVE_V3_M5_TECHNICAL_ONLY_RECOVERY_'+r.upper()+'_20261129_001', 'updates':n} for r,n in (('reference',2),('interrupted',1),('cold',1))}
    design={'schema_version':'gx1_native_ta_main_recovery_source_design_v1', 'stage':reader.RECOVERY_STAGE, 'qualification_total_updates':4, 'qualification_roles':roles}
    ref=binding('recovery_design.json',design)
    p={'current_work':{'active_stage':reader.RECOVERY_STAGE,'current_research_id':reader.RECOVERY_STAGE}, reader.RECOVERY_STAGE:{'status':'SOURCE_PREPARATION_ONLY_NO_NN_ADMISSION','source_design':ref}, 'full_epoch_training_allowed':False,'full_val_allowed':False,'exit_training_and_evaluation_this_wave':False}
    return p, design, binding


def test_recovery_display_has_no_MAIN_authority(fixture):
    from scripts import collect_gx1_handover_readonly as reader
    p,_,_=_recovery_policy_fixture(fixture)
    out=reader.recovery_qualification_observation(fixture,p)
    assert out['run_authority'] is out['full_MAIN_started'] is out['full_epoch_training_allowed'] is False
    assert [v['role'] for v in out['trials']] == ['reference','interrupted','cold']
    assert all(v['recorded_status']=='NOT_PREPARED' for v in out['trials'])


@pytest.mark.parametrize('fault',['design_hash','full_epoch','selector','boolean_budget','wrong_plan'])
def test_recovery_display_rejects_scope_drift(fixture,fault):
    from scripts import collect_gx1_handover_readonly as reader
    p,design,binding=_recovery_policy_fixture(fixture)
    if fault=='design_hash':p[reader.RECOVERY_STAGE]['source_design']['sha256']='0'*64
    elif fault=='full_epoch':p['full_epoch_training_allowed']=True
    elif fault=='selector':p['current_work']['active_stage']='other'
    elif fault=='boolean_budget':
        design['qualification_roles']['cold']['updates']=True
        p[reader.RECOVERY_STAGE]['source_design']=binding('recovery_design.json',design)
    else:
        name=design['qualification_roles']['cold']['run_id']
        p[name.lower()]={'plan':binding('configs/research/'+name+'.json',{'run_id':name,'stage':name.lower(),'output_root':'wrong','limits':{'optimizer_steps':1}})}
    with pytest.raises(ValueError):reader.recovery_qualification_observation(fixture,p)


def test_actual_current_recovery_observation_matches_bound_design():
    from scripts import collect_gx1_handover_readonly as reader
    repo=Path(__file__).resolve().parents[1];p=json.loads((repo/'NEXT_RUN_POLICY.json').read_text())
    assert p['current_work']['current_research_id'] == 'GX1_DIRECTION_LOW_ADVERSE_20261203_001'
    assert reader.recovery_qualification_observation(repo,p) is None
    historical=json.loads(json.dumps(p))
    historical['current_work'].update(active_stage=reader.RECOVERY_STAGE,current_research_id=reader.RECOVERY_STAGE)
    out=reader.recovery_qualification_observation(repo,historical)
    design=json.loads(Path(p[reader.RECOVERY_STAGE]['source_design']['path']).read_text())
    assert out['source_design']==p[reader.RECOVERY_STAGE]['source_design']
    assert [x['scope'] for x in out['trials']]==[design['qualification_roles'][r]['run_id'].lower() for r in ('reference','interrupted','cold')]
    assert out['run_authority'] is False

def _completed_campaign_fixture(repo):
    _, policy, _, write = _technical_closed_fixture(repo)
    stage = 'native_v3_m5_technical_only_campaign_resume_20261129_005'
    root = repo.parent / 'runs' / stage.upper()
    plan = {'schema_version':'gx1_native_m5_technical_only_campaign_plan_v1',
        'run_id':stage.upper(),'stage':stage,'lane':'campaign','role':'resume',
        'input_scope':'native_XAU_technical_only','qualification_only':False,'output_root':str(root)}
    claim = {'run_id':stage.upper(),'role':'resume','remaining_invocations':0,'relaunch_allowed':False}
    result = {'status':'COMPLETE_CURRENT_TA_CAMPAIGN_SEGMENT','error':None,
        'bookends':dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'),True),
        'test_data_used':False,'firewall_denied_attempts':0}
    acceptance = {'status':'PASS','hardware':{'accepted':True,'stop_or_fatal':False,'child_exit_code':0}}
    gate = dict.fromkeys(('execution_authorized','training_authorized','optimizer_authorized',
        'main_fit_authorized','development_VAL_authorized','relaunch_allowed','test_authorized','spending_authorized'),False)
    gate.update(status='CLOSED_CONSUMED_COMPLETE',remaining_invocations=0,role='resume')
    policy[stage] = gate
    policy['current_work'].update(active_stage='native_v3_m5_technical_only_30epoch_preparation_20261129_002',
        current_research_id='native_v3_m5_technical_only_30epoch_preparation_20261129_002',
        terminal_exit_code=0,source_unchanged_at_terminal=True)

    def publish():
        plan_ref = write(repo/'configs/research'/(stage.upper()+'.json'),plan)
        claim['plan'] = plan_ref
        claim_ref = write(root/'CLAIM.json',claim)
        result.update(plan=plan_ref,claim=claim_ref)
        result_ref = write(root/'RESULT.json',result)
        terminal = {'status':'COMPLETE','exit_code':0,'plan':plan_ref,'claim':claim_ref,
            'result':result_ref,'remaining_invocations':0,'relaunch_allowed':False}
        binding = write(root/'TERMINAL.json',terminal)
        acceptance.update(plan=plan_ref,claim=claim_ref,result=result_ref,terminal=binding)
        gate.update(plan=plan_ref,acceptance=write(root.parent/'campaign_acceptance.json',acceptance))
        policy['current_work'].update(latest_terminal=binding,latest_native_result=result_ref)
        return binding, terminal

    publish()
    return policy, plan, result, acceptance, gate, write, publish


@pytest.mark.parametrize('next_training_active',[False,True])
def test_completed_campaign_observed_via_acceptance_without_new_admission(
    fixture,monkeypatch,next_training_active,
):
    policy,_,_,_,gate,_,publish = _completed_campaign_fixture(fixture)
    for flag in ('training_enabled','native_training_enabled','native_launch_authorized',
                 'full_epoch_training_allowed','full_val_allowed'):
        policy[flag] = next_training_active
    binding,terminal = publish()
    original_terminal = Path(binding['path']).read_bytes()
    (fixture/'NEXT_RUN_POLICY.json').write_text(json.dumps(policy))
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes',lambda _:[])
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness',
                        lambda _:{'decision':'BLOCKED','blocked_reasons':['legacy_scope']})
    out = current_status(fixture)
    witness = out['latest_terminal_observation_witness']
    assert witness['source_unchanged']is True and witness['test_data_used']is False
    assert witness['run_authority']is False and witness['original_terminal_unchanged']is True
    assert out['latest_terminal_receipt']==terminal and out['training_enabled']is next_training_active
    assert 'result'not in gate and 'terminal'not in gate
    assert out['qualification_review']['qualification_complete']is False
    assert Path(binding['path']).read_bytes()==original_terminal


@pytest.mark.parametrize('fault',['acceptance_sha','acceptance_terminal','gate_open','development_VAL_open',
    'source_bookend','TEST','firewall','role','hardware','qualification'])
def test_completed_campaign_witness_rejects_nonexact_or_open_metadata(fixture,fault):
    from scripts import collect_gx1_handover_readonly as reader
    policy,plan,result,acceptance,gate,write,publish = _completed_campaign_fixture(fixture)
    if fault=='gate_open':gate['optimizer_authorized']=True
    elif fault=='development_VAL_open':gate['development_VAL_authorized']=True
    elif fault=='source_bookend':result['bookends']['sources']=False
    elif fault=='TEST':result['test_data_used']=True
    elif fault=='firewall':result['firewall_denied_attempts']=1
    elif fault=='role':plan['role']='epoch'
    elif fault=='hardware':acceptance['hardware']['accepted']=False
    elif fault=='qualification':plan['qualification_only']=True
    binding,terminal = publish()
    if fault=='acceptance_sha':Path(gate['acceptance']['path']).write_text('{}')
    elif fault=='acceptance_terminal':
        acceptance['terminal']={'path':'/wrong/TERMINAL.json','sha256':'f'*64}
        gate['acceptance']=write(Path(gate['acceptance']['path']),acceptance)
    with pytest.raises(ValueError):
        reader.completed_technical_only_terminal_observation(policy,binding,terminal)


_OOF_CLOSED_PREFIXES = {'data':'PREFIX_DATA', 'initial':'F1_INITIAL', 'warm':'F1_WARM', 'cold':'F1_COLD',
    'c1':'F1_C_PASS1', 'c2':'F1_C_PASS2', 'o1':'F1_O_PASS1', 'o2':'F1_O_PASS2'}


def _completed_oof_fixture(repo, kind='o2', fold_id='F1'):
    _, policy, _, write = _technical_closed_fixture(repo)
    assert fold_id in ('F1', 'F2', 'F3', 'F4', None) and (kind == 'meta') == (fold_id is None)
    assert kind != 'data' or fold_id == 'F1'
    assert kind != 'readout' or fold_id in ('F3', 'F4')
    token = 'META_FIT' if kind == 'meta' else fold_id + '_READOUT' if kind == 'readout' else _OOF_CLOSED_PREFIXES[kind].replace('F1_', fold_id + '_', 1)
    name = 'NATIVE_TA_OOF_' + token + '_20261201_001'
    stage = name.lower(); root = repo.parent/'runs'/name
    role = 'producer' if kind == 'data' else 'calibration_fit' if kind == 'meta' else 'evaluation' if kind in ('initial', 'readout') else 'technical_fit' if kind in ('warm', 'cold') else 'scientific_fit'
    f1_design = write(root.parent/'oof_f1_design.json', {'scope':'closed_oof_fixture_F1'})
    f2_design = write(root.parent/'oof_f2_design.json', {'scope':'closed_oof_fixture_F2', 'fold_id':'F2'})
    gen4_design = write(root.parent/'oof_gen4_design.json', {'scope':'closed_oof_fixture_META_F3_F4'})
    design = {'F1':f1_design, 'F2':f2_design, 'F3':gen4_design, 'F4':gen4_design, None:gen4_design}[fold_id]
    plan = {'schema_version':'gx1_native_ta_oof_campaign_plan_v1', 'run_id':name, 'stage':stage,
        'kind':kind, 'role':role, 'source_design':design, 'output_root':str(root),
        'TEST_read_allowed':False, 'calibration_fit_authorized':kind == 'meta'}
    if fold_id != 'F1': plan['fold_id'] = fold_id
    claim = {'remaining_invocations':0, 'relaunch_allowed':False,
        'execution':{'kind':kind, 'role':role, 'output_root':str(root), 'preflight':False}}
    result = {'status':'COMPLETE_NATIVE_TA_OOF_PREFIX', 'kind':kind, 'error':None,
        'bookends':dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'), True),
        'test_data_used':False, 'firewall_denied_attempts':0, 'forbidden_attempts':{}}
    acceptance = {'status':'PASS', 'kind':kind, 'exact_operation_counts':True, 'all6_global_flags_false':True,
        'hardware':{'accepted':True, 'stop_or_fatal':False, 'child_exit_code':0}}
    gate = dict.fromkeys(('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized',
        'development_VAL_authorized','relaunch_allowed','test_authorized','spending_authorized'), False)
    gate.update(status='CLOSED_CONSUMED_COMPLETE', remaining_invocations=0, kind=kind, role=role,
        source_design=design, calibration_fit_authorized=False)
    policy[stage] = gate
    policy['current_work'].update(terminal_exit_code=0, source_unchanged_at_terminal=True,
        active_stage='gx1_native_ta_oof_prefix_preparation_20261201_001',
        current_research_id='gx1_native_ta_oof_prefix_preparation_20261201_001',
        oof_prefix_work={'status':'F2_PREPARATION_WITH_F1_COMPLETE',
            'source_design':gen4_design, 'F1_source_design':f1_design, 'F2_source_design':f2_design})

    def publish():
        plan_ref = write(repo/'configs/research'/(name+'.json'), plan)
        claim['plan'] = plan_ref
        claim['execution'].setdefault('plan', plan_ref)
        claim_ref = write(root/'CLAIM.json', claim)
        result.update(plan=plan_ref, claim=claim_ref)
        result_ref = write(root/'RESULT.json', result)
        terminal = {'status':'COMPLETE', 'exit_code':0, 'plan':plan_ref, 'claim':claim_ref,
            'result':result_ref, 'remaining_invocations':0, 'relaunch_allowed':False}
        binding = write(root/'TERMINAL.json', terminal)
        acceptance.update(plan=plan_ref, claim=claim_ref, result=result_ref, terminal=binding)
        gate.update(plan=plan_ref, acceptance=write(root.parent/(name+'_ACCEPTANCE.json'), acceptance))
        policy['current_work'].update(latest_terminal=binding, latest_native_result=result_ref)
        return binding, terminal

    publish()
    return policy, plan, claim, result, acceptance, gate, write, publish


@pytest.mark.parametrize('fold_id,kind', [('F1', kind) for kind in _OOF_CLOSED_PREFIXES]
    + [(fold, kind) for fold in ('F2', 'F3', 'F4') for kind in _OOF_CLOSED_PREFIXES if kind != 'data']
    + [(None, 'meta'), ('F3', 'readout'), ('F4', 'readout')])
def test_completed_oof_observes_all_exact_closed_kinds_without_payloads_or_authority(fixture, kind, fold_id):
    from scripts import collect_gx1_handover_readonly as reader
    policy, _, claim, _, _, _, _, publish = _completed_oof_fixture(fixture, kind, fold_id)
    binding, terminal = publish(); before = Path(binding['path']).read_bytes()
    assert 'run_id' not in claim and 'source_unchanged' not in terminal and 'test_data_used' not in terminal
    witness = reader.completed_technical_only_terminal_observation(policy, binding, terminal)
    assert witness['source_unchanged'] is True and witness['test_data_used'] is False
    assert witness['run_authority'] is False and witness['original_terminal_unchanged'] is True
    assert 'OOF RESULT.bookends.sources' in witness['source_witness']
    assert Path(binding['path']).read_bytes() == before


@pytest.mark.parametrize('fold_id,kind', [('F1', 'o2'), ('F2', 'o2'), (None, 'meta'), ('F3', 'readout'), ('F4', 'o2')])
def test_completed_oof_current_status_uses_result_witness_without_changing_terminal(fixture, monkeypatch, fold_id, kind):
    policy, _, _, _, _, _, _, publish = _completed_oof_fixture(fixture, kind, fold_id)
    binding, terminal = publish(); before = Path(binding['path']).read_bytes()
    (fixture/'NEXT_RUN_POLICY.json').write_text(json.dumps(policy))
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly._current_processes', lambda _: [])
    monkeypatch.setattr('scripts.collect_gx1_handover_readonly.next_run_readiness',
        lambda _: {'decision':'BLOCKED', 'blocked_reasons':['legacy_scope']})
    observed = current_status(fixture)
    assert observed['latest_terminal_receipt'] == terminal
    assert observed['latest_terminal_observation_witness']['run_authority'] is False
    assert observed['latest_terminal_observation_witness']['source_unchanged'] is True
    assert observed['latest_terminal_observation_witness']['test_data_used'] is False
    assert Path(binding['path']).read_bytes() == before


@pytest.mark.parametrize('fault', ['acceptance_sha','acceptance_terminal','acceptance_result','acceptance_kind',
    'counts_attestation','gate_open','gate_kind','gate_role','gate_design','development_VAL_open','plan_schema',
    'plan_kind','plan_role','plan_TEST','plan_calibration','claim_plan','claim_execution_plan','claim_execution_kind',
    'claim_execution_role','claim_execution_root','claim_preflight','source_bookend','TEST','firewall','forbidden',
    'hardware','terminal_source_conflict','terminal_TEST_conflict','result_kind','remaining_bool','exit_bool','result_sha'])
def test_completed_oof_rejects_tampered_or_open_witnesses(fixture, fault):
    from scripts import collect_gx1_handover_readonly as reader
    policy, plan, claim, result, acceptance, gate, write, publish = _completed_oof_fixture(fixture)
    wrong = {'path':'/wrong/ref.json', 'sha256':'f'*64}
    if fault == 'acceptance_kind': acceptance['kind'] = 'c2'
    elif fault == 'counts_attestation': acceptance['exact_operation_counts'] = False
    elif fault == 'gate_open': gate['optimizer_authorized'] = True
    elif fault == 'gate_kind': gate['kind'] = 'c2'
    elif fault == 'gate_role': gate['role'] = 'technical_fit'
    elif fault == 'gate_design': gate['source_design'] = wrong
    elif fault == 'development_VAL_open': gate['development_VAL_authorized'] = True
    elif fault == 'plan_schema': plan['schema_version'] = 'other'
    elif fault == 'plan_kind': plan['kind'] = 'c2'
    elif fault == 'plan_role': plan['role'] = 'technical_fit'
    elif fault == 'plan_TEST': plan['TEST_read_allowed'] = True
    elif fault == 'plan_calibration': plan['calibration_fit_authorized'] = True
    elif fault == 'claim_execution_plan': claim['execution']['plan'] = wrong
    elif fault == 'claim_execution_kind': claim['execution']['kind'] = 'c2'
    elif fault == 'claim_execution_role': claim['execution']['role'] = 'technical_fit'
    elif fault == 'claim_execution_root': claim['execution']['output_root'] = '/wrong/root'
    elif fault == 'claim_preflight': claim['execution']['preflight'] = True
    elif fault == 'source_bookend': result['bookends']['sources'] = False
    elif fault == 'TEST': result['test_data_used'] = True
    elif fault == 'firewall': result['firewall_denied_attempts'] = 1
    elif fault == 'forbidden': result['forbidden_attempts'] = {'TEST':1}
    elif fault == 'hardware': acceptance['hardware']['accepted'] = False
    elif fault == 'result_kind': result['kind'] = 'c2'
    elif fault == 'remaining_bool': gate['remaining_invocations'] = False
    binding, terminal = publish()
    if fault == 'acceptance_sha': Path(gate['acceptance']['path']).write_text('{}')
    elif fault in ('acceptance_terminal', 'acceptance_result'):
        acceptance['terminal' if fault == 'acceptance_terminal' else 'result'] = wrong
        gate['acceptance'] = write(Path(gate['acceptance']['path']), acceptance)
    elif fault == 'claim_plan':
        claim['plan'] = wrong; terminal['claim'] = write(Path(terminal['claim']['path']), claim)
    elif fault == 'terminal_source_conflict': terminal['source_unchanged'] = False
    elif fault == 'terminal_TEST_conflict': terminal['test_data_used'] = True
    elif fault == 'exit_bool': terminal['exit_code'] = False
    elif fault == 'result_sha': Path(terminal['result']['path']).write_text('{}')
    with pytest.raises(ValueError):
        reader.completed_technical_only_terminal_observation(policy, binding, terminal)


@pytest.mark.parametrize('fold_id', ['F1', 'F2', 'F3', 'F4', None])
@pytest.mark.parametrize('fault', ['missing_design', 'wrong_fold_design', 'design_hash', 'design_bytes', 'plan_design'])
def test_completed_oof_requires_own_fold_policy_design_and_exact_hash(fixture, fold_id, fault):
    from scripts import collect_gx1_handover_readonly as reader
    policy, plan, _, _, _, _, _, publish = _completed_oof_fixture(fixture, kind='meta' if fold_id is None else 'o2', fold_id=fold_id)
    work = policy['current_work']['oof_prefix_work']
    key = {'F1':'F1_source_design', 'F2':'F2_source_design', 'F3':'source_design', 'F4':'source_design', None:'source_design'}[fold_id]
    if fault == 'missing_design': del work[key]
    elif fault == 'wrong_fold_design': work[key] = work['source_design' if fold_id in ('F1', 'F2') else 'F1_source_design']
    elif fault == 'design_hash': work[key] = dict(work[key], sha256='0'*64)
    elif fault == 'design_bytes': Path(work[key]['path']).write_text('{}')
    elif fault == 'plan_design': plan['source_design'] = work['source_design' if fold_id in ('F1', 'F2') else 'F1_source_design']
    binding, terminal = publish()
    with pytest.raises(ValueError):
        reader.completed_technical_only_terminal_observation(policy, binding, terminal)


@pytest.mark.parametrize('fold_id', ['F0', 'F5'])
def test_completed_oof_unsupported_folds_are_not_recognized(fixture, fold_id):
    from scripts import collect_gx1_handover_readonly as reader
    policy, _, _, _, _, _, _, publish = _completed_oof_fixture(fixture)
    binding, terminal = publish()
    binding = dict(binding, path=binding['path'].replace('_F1_', '_' + fold_id + '_'))
    assert reader.completed_technical_only_terminal_observation(policy, binding, terminal) is None


@pytest.mark.parametrize('expected_fold', ['F2', 'F3', 'F4'])
@pytest.mark.parametrize('fold_id', [None, 'F1', 'F5'])
def test_completed_oof_plan_must_identify_own_fold(fixture, fold_id, expected_fold):
    from scripts import collect_gx1_handover_readonly as reader
    policy, plan, _, _, _, _, _, publish = _completed_oof_fixture(fixture, fold_id=expected_fold)
    if fold_id is None: del plan['fold_id']
    else: plan['fold_id'] = fold_id
    binding, terminal = publish()
    with pytest.raises(ValueError, match='CURRENT_TECHNICAL_OOF_ACCEPTANCE'):
        reader.completed_technical_only_terminal_observation(policy, binding, terminal)


@pytest.mark.parametrize('fold_id,kind', [(None, 'meta'), ('F3', 'readout'), ('F4', 'readout')])
@pytest.mark.parametrize('fault', ['plan_role', 'gate_role', 'execution_role', 'plan_calibration', 'open_calibration_gate', 'plan_fold', 'missing_fold'])
def test_completed_oof_meta_readout_require_exact_closed_roles_and_fold(fixture, fold_id, kind, fault):
    from scripts import collect_gx1_handover_readonly as reader
    policy, plan, claim, _, _, gate, _, publish = _completed_oof_fixture(fixture, kind, fold_id)
    if fault == 'plan_role': plan['role'] = 'scientific_fit'
    elif fault == 'gate_role': gate['role'] = 'scientific_fit'
    elif fault == 'execution_role': claim['execution']['role'] = 'scientific_fit'
    elif fault == 'plan_calibration': plan['calibration_fit_authorized'] = kind != 'meta'
    elif fault == 'open_calibration_gate': gate['calibration_fit_authorized'] = True
    elif fault == 'plan_fold': plan['fold_id'] = 'F1'
    elif fault == 'missing_fold': del plan['fold_id']
    binding, terminal = publish()
    with pytest.raises(ValueError, match='CURRENT_TECHNICAL_OOF_ACCEPTANCE'):
        reader.completed_technical_only_terminal_observation(policy, binding, terminal)


@pytest.mark.parametrize('token,sequence', [('META_FIT', '002'), ('F1_READOUT', '001'), ('F2_READOUT', '001'), ('F3_DATA', '001'), ('F4_DATA', '001')])
def test_completed_oof_rejects_undeclared_META_sequence_and_readout_folds(fixture, token, sequence):
    from scripts import collect_gx1_handover_readonly as reader
    policy, _, _, _, _, _, _, publish = _completed_oof_fixture(fixture)
    binding, terminal = publish()
    path = Path(binding['path'])
    binding = dict(binding, path=str(path.parent.parent / ('NATIVE_TA_OOF_' + token + '_20261201_' + sequence) / 'TERMINAL.json'))
    assert reader.completed_technical_only_terminal_observation(policy, binding, terminal) is None

def _completed_matched_saved_qa_fixture(repo):
    path, policy = _policy(repo)
    name = 'M5_MATCHED_SAVED_QA_20261206_002'; stage = name.lower()
    evidence = repo.parent/'runs'; root = evidence/name
    def write(file, value):
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_text(json.dumps(value,sort_keys=True))
        return {'path':str(file),'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
    def payload(file):
        return {'path':str(file),'sha256':'a'*64}
    def headers(targets=False):
        keys = ('issue_ns','source_rows','target_atr','target_mask','target_available_ns') if targets else (
            'issue_ns','source_rows','m5_low_adverse_mean_atr','m5_low_adverse_prediction_valid')
        return {k:{'dtype':'|b1' if 'mask' in k or 'valid' in k else '<i8' if k in
            ('issue_ns','source_rows','target_available_ns') else '<f8' if targets else '<f4',
            'shape':[70579], 'sha256':'b'*64}for k in keys}
    source_owners = {'gx1/source_'+str(i)+'.py':'c'*64 for i in range(273)}
    design = write(evidence/'design.json', {'scope':'matched_source_design'})
    common = {'design':design,'fit_statistics':write(evidence/'fit_statistics.json',{}),
        'task_contract':write(evidence/'task_contract.json',{}),
        'fit_certificate':write(evidence/'fit_certificate.json',{'array_headers':headers(True)}),
        'score_certificate':write(evidence/'score_certificate.json',{'array_headers':headers(True)})}
    inputs = dict(common); array_headers = {}
    for pop in ('fit','score'):
        inputs[pop+'_targets'] = payload(evidence/'DATA'/(pop.upper()+'_TARGETS.npz'))
        array_headers[pop+'_targets'] = headers(True)
    parents = {}
    for arm,science_name in (('old','M5_LOW_ADVERSE_SCI_20261205_001'),('new','M5_LOW_ADVERSE_SCI_20261206_001')):
        science_root = evidence/science_name
        science_inputs = {'design':design,'fit_arrays':inputs['fit_targets'],'score_arrays':inputs['score_targets'],
            'fit_statistics':common['fit_statistics'],'task_contract':common['task_contract'],
            'target_certificate':common['fit_certificate'],'score_target_certificate':common['score_certificate']}
        science_plan = {'name':science_name,'role':'scientific','output_root':str(science_root),
            'TEST_read_allowed':False,'inputs':science_inputs,
            'source_owners':source_owners if arm=='new' else {}}
        plan_ref = write(evidence/(science_name+'_PLAN.json'),science_plan)
        science_result = {'complete':True,'plan':plan_ref,'TEST_accessed':False,
            'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,'readouts':{}}
        for pop in ('fit','score'):
            leaf = 'FIT_PASS002' if pop=='fit' else 'SCORE_PREDICTIONS'
            prediction = {'arrays':payload(science_root/(leaf+'.npz')),'array_headers':headers()}
            score = write(science_root/(leaf+'_SCORE.json'),{'prediction':prediction})
            out = {'prediction':prediction,'score':score}
            if pop=='fit':science_result['readouts']['FIT_PASS002']=out
            else:science_result['SCORE']=out
            inputs[arm+'_'+pop+'_prediction']=prediction['arrays']
            inputs[arm+'_'+pop+'_score']=score
            array_headers[arm+'_'+pop+'_prediction']=headers()
        inputs[arm+'_plan']=plan_ref
        inputs[arm+'_result']=write(science_root/'RESULT.json',science_result)
        policy[science_name.lower()]={'status':'CLOSED_CONSUMED_COMPLETE','plan':plan_ref,'result':inputs[arm+'_result']}
        parents[arm]=science_result
    for pop in ('fit','score'):
        inputs['old_'+pop+'_diagnostic']=write(evidence/(pop+'_diagnostic.json'),
            {'input_array_headers':{'prediction':headers(),'targets':headers(True)}})
    operator_path=evidence/'gx1_m5_matched_saved_qa_20261206_002.py'
    operator_path.write_text('# immutable synthetic operator\n')
    operator={'path':str(operator_path),'sha256':hashlib.sha256(operator_path.read_bytes()).hexdigest()}
    limits=dict.fromkeys(('NN_forwards','model_constructions','optimizer_constructions','optimizer_updates',
        'backward_calls','model_fits','normalization_fits','target_statistics_fits','prior_fits','calibration_fits',
        'HPO_trials','TEST_rows','feature_archive_decodes','PT_decodes'),0)
    limits.update(NPZ_archive_decodes=6,NPZ_arrays_decoded=26,NPZ_file_SHA_checks=12)
    plan={'schema_version':'gx1_m5_matched_saved_qa_v1_plan','name':name,'stage':stage,
        'output_root':str(root),'max_invocations':1,'training_authorized':False,'TEST_authorized':False,
        'execution_authorized_by_plan_alone':False,'limits':dict(limits),'source_owners':source_owners,
        'operator':operator,'inputs':inputs,'array_headers':array_headers,
        'execution':{'class':'audit','existing_guard':'require_capped_cpu_audit_execution','memory':'4G','swap':'512M'}}
    claim={'operator':operator,'execution':{'class':'audit','execution_mode':'cpu_audit',
        'memory_max':4*1024**3,'memory_high':4*1024**3,'swap':512*1024**2,'numerical_threads':1}}
    result={'schema_version':'gx1_m5_matched_saved_qa_v1_result','status':'COMPLETE','counts':dict(limits),
        'source273_unchanged':True,'operator_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,
        'no_NN_model_fits_or_selection':True,'old_positive_control_comparisons':16,'payload_denied_attempts':0,
        'direction_io_firewall':{'denied_attempts':0}}
    gate={'status':'CLOSED_CONSUMED_COMPLETE','max_invocations':1,'claimed_invocations':1,
        'completed_invocations':1,'remaining_invocations':0,'execution_authorized':False,
        'training_authorized':False,'TEST_authorized':False,'relaunch_authorized':False}
    policy[stage]=gate
    def publish(extra=None):
        plan_ref=write(evidence/(name+'_PLAN.json'),plan);claim['plan']=plan_ref
        claim_ref=write(root/'CLAIM.json',claim);result.update(plan=plan_ref,claim=claim_ref)
        result_ref=write(root/'RESULT.json',result)
        terminal={'status':'COMPLETE','exit_code':0,'plan':plan_ref,'claim':claim_ref,'result':result_ref}
        terminal.update(extra or {});binding=write(root/'TERMINAL.json',terminal)
        gate.update(plan=plan_ref,claim=claim_ref,result=result_ref,terminal=binding,operator=operator)
        policy['current_work'].update(latest_terminal=binding,terminal_exit_code=0,source_unchanged_at_terminal=None)
        path.write_text(json.dumps(policy))
        return binding,terminal
    publish()
    return policy,plan,claim,result,gate,parents,write,publish


def test_completed_matched_saved_qa_preserves_terminal_unknown_source_without_payload(fixture,monkeypatch):
    from scripts import collect_gx1_handover_readonly as reader
    policy,_,_,_,_,_,_,publish=_completed_matched_saved_qa_fixture(fixture)
    binding,terminal=publish();before=Path(binding['path']).read_bytes()
    original=reader._regular_file
    def metadata_only(path,*,label):
        assert Path(path).suffix in ('.json','.py')
        return original(path,label=label)
    monkeypatch.setattr(reader,'_regular_file',metadata_only)
    witness=reader.completed_matched_saved_qa_terminal_observation(policy,binding,terminal)
    assert witness['source_unchanged']is None and witness['test_data_used']is False
    assert witness['source273_result_witness']['value']is True
    assert witness['run_authority']is False and witness['original_terminal_unchanged']is True
    assert 'source_unchanged'not in terminal and 'test_data_used'not in terminal
    assert Path(binding['path']).read_bytes()==before


def test_completed_matched_saved_qa_current_status_routes_after_existing_observers(fixture,monkeypatch):
    from scripts import collect_gx1_handover_readonly as reader
    _,_,_,_,_,_,_,publish=_completed_matched_saved_qa_fixture(fixture)
    binding,terminal=publish()
    monkeypatch.setattr(reader,'_current_processes',lambda _:[])
    monkeypatch.setattr(reader,'next_run_readiness',lambda _:{'decision':'BLOCKED','blocked_reasons':['no_admission']})
    observed=reader.current_status(fixture)
    assert observed['latest_terminal_receipt']==terminal
    assert observed['latest_terminal_observation_witness']['source_unchanged']is None
    assert observed['latest_terminal_observation_witness']['source273_result_witness']['value']is True
    assert observed['next_run']['decision']=='BLOCKED'
    earlier={'source_unchanged':None,'test_data_used':False,'run_authority':False}
    monkeypatch.setattr(reader,'completed_all_tf_replay_observation',lambda *_:earlier)
    monkeypatch.setattr(reader,'completed_matched_saved_qa_terminal_observation',
        lambda *_:(_ for _ in ()).throw(AssertionError('later observer must not run')))
    assert reader.current_status(fixture)['latest_terminal_observation_witness']==earlier


@pytest.mark.parametrize('fault',['gate_open','budget_bool','plan_schema','plan_TEST','plan_training',
    'plan_counts','result_counts','TEST_count','NN_count','PT_count','features_count','fit_count','update_count',
    'controls','source_bookend','operator_bookend','policy_bookend','input_bookend','payload_denied','firewall_denied',
    'terminal_TEST','result_TEST','claim_plan','claim_operator','cap','source273','payload_ref','array_headers',
    'parent_TEST','parent_ref','gate_ref','result_sha','operator_sha'])
def test_completed_matched_saved_qa_rejects_forged_or_open_witnesses(fixture,fault):
    from scripts import collect_gx1_handover_readonly as reader
    policy,plan,claim,result,gate,parents,write,publish=_completed_matched_saved_qa_fixture(fixture)
    if fault=='gate_open':gate['execution_authorized']=True
    elif fault=='budget_bool':gate['remaining_invocations']=False
    elif fault=='plan_schema':plan['schema_version']='other'
    elif fault=='plan_TEST':plan['TEST_authorized']=True
    elif fault=='plan_training':plan['training_authorized']=True
    elif fault=='plan_counts':plan['limits']['NPZ_arrays_decoded']=25
    elif fault=='result_counts':result['counts']['NPZ_file_SHA_checks']=11
    elif fault in ('TEST_count','NN_count','PT_count','features_count','fit_count','update_count'):
        key={'TEST_count':'TEST_rows','NN_count':'NN_forwards','PT_count':'PT_decodes',
             'features_count':'feature_archive_decodes','fit_count':'model_fits','update_count':'optimizer_updates'}[fault]
        result['counts'][key]=1
    elif fault=='controls':result['old_positive_control_comparisons']=15
    elif fault.endswith('_bookend'):
        result[{'source_bookend':'source273_unchanged','operator_bookend':'operator_unchanged',
                'policy_bookend':'policy_unchanged','input_bookend':'all_input_bookends'}[fault]]=False
    elif fault=='payload_denied':result['payload_denied_attempts']=1
    elif fault=='firewall_denied':result['direction_io_firewall']['denied_attempts']=1
    elif fault=='result_TEST':result['test_data_used']=True
    elif fault=='cap':claim['execution']['memory_max']=8*1024**3
    elif fault=='source273':plan['source_owners']={}
    elif fault=='payload_ref':plan['inputs']['new_fit_prediction']={'path':'/outside/FEATURE_INPUTS.npz','sha256':'a'*64}
    elif fault=='array_headers':plan['array_headers']['new_fit_prediction']={}
    elif fault=='parent_TEST':
        parents['new']['TEST_accessed']=True
        changed=write(Path(plan['inputs']['new_result']['path']),parents['new'])
        plan['inputs']['new_result']=changed;policy['m5_low_adverse_sci_20261206_001']['result']=changed
    elif fault=='parent_ref':plan['inputs']['new_result']=dict(plan['inputs']['new_result'],sha256='0'*64)
    binding,terminal=publish({'test_data_used':True}if fault=='terminal_TEST'else None)
    if fault=='claim_plan':
        claim['plan']={'path':'/outside/PLAN.json','sha256':'a'*64}
        terminal['claim']=write(Path(terminal['claim']['path']),claim)
    elif fault=='claim_operator':
        claim['operator']={'path':'/outside/operator.py','sha256':'a'*64}
        terminal['claim']=write(Path(terminal['claim']['path']),claim)
    elif fault=='gate_ref':gate['terminal']=dict(binding,sha256='0'*64)
    elif fault=='result_sha':Path(terminal['result']['path']).write_text('{}')
    elif fault=='operator_sha':Path(plan['operator']['path']).write_text('# changed')
    with pytest.raises(ValueError):
        reader.completed_matched_saved_qa_terminal_observation(policy,binding,terminal)


@pytest.mark.parametrize('name',['M5_MATCHED_SAVED_QA_20261206_001','M5_MATCHED_SAVED_QA_20261206_003',
                               'M5_MATCHED_SAVED_QA_20261207_002'])
def test_completed_matched_saved_qa_unsupported_names_have_no_observation(fixture,name):
    from scripts import collect_gx1_handover_readonly as reader
    policy,_,_,_,_,_,_,publish=_completed_matched_saved_qa_fixture(fixture)
    binding,terminal=publish();binding=dict(binding,path=str(Path(binding['path']).parent.parent/name/'TERMINAL.json'))
    assert reader.completed_matched_saved_qa_terminal_observation(policy,binding,terminal)is None
