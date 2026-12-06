"""One-use full-native M5 orchestration; root owns policy and launches."""
from __future__ import annotations

_DIRECTION_FIREWALL = None
if __name__ == '__main__':
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    _DIRECTION_FIREWALL = install_native_m5_direction_io_firewall()

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from unittest.mock import patch

import numpy as np

from gx1.audit import native_m5_price_path_research_v1 as base
from gx1.audit import native_m5_full_direction_study_v1 as old
from gx1.audit import native_m5_direction_path_readout_v1 as ancestry
from gx1.audit import native_future_state_oof_prefix_data_v1 as data
from gx1.audit import native_m5_low_adverse_data_v1 as data_owner
from gx1.audit import native_m5_low_adverse_runtime_v1 as runtime_owner
from gx1.audit import native_m5_low_adverse_metrics_v1 as metrics
from gx1.contracts import native_m5_low_adverse_execution_v1 as execution_owner
from gx1.contracts import native_m5_low_adverse_targets_v1 as targets
from gx1.models import native_m5_low_adverse_mean_v1 as means

SCHEMA = execution_owner.SCHEMA
PROFILE = execution_owner.PROFILE
MODEL_FUNCTION = execution_owner.MODEL_FUNCTION
SELF = 'gx1/audit/native_m5_low_adverse_study_v1.py'
SELF_TEST = 'tests/test_native_m5_low_adverse_study_v1.py'
EVIDENCE = data_owner.EVIDENCE
DESIGN = data_owner.DESIGN
ADDENDUM = {'path': str(EVIDENCE/'M5_LOW_ADVERSE_DESIGN_ADDENDUM_20261205_001.json'),
    'sha256': '17eca8c23b3f0705f8a9de9403f78cb34be438ca606a89ad622462288d1126c6'}
WORK = data_owner.WORK
ABLATION_SCOPE = {'path': str(EVIDENCE/'M5_MATCHED_LOWER_SUPERVISION_SCOPE_20261206_001.json'),
    'sha256': '2cb645317254da727117fbe974e9ad139aa8996545c3b948dc7ad1aef1990d02'}
ABLATION_DESIGN = {'path': str(EVIDENCE/'M5_MATCHED_LOWER_SUPERVISION_DESIGN_20261206_001_V002.json'),
    'sha256': '2fe390a740175954cbb45f30df6aab33e7ddb1593ba4a6a33fd8ae9f0082016b'}
ABLATION_OWNER_PARENT = {'path': str(EVIDENCE/'M5_FINAL_TRAIN96_GRADIENT_20261206_002_PLAN.json'),
    'sha256': '9b52a5980c12e1135c9020ed57482f4e2e95542e69ff4c925f69762eb0470de7'}
ABLATION_NEW_OWNERS = {'gx1/audit/native_m5_low_adverse_no_direct_lower_loss_v1.py',
    'tests/test_native_m5_low_adverse_no_direct_lower_loss_v1.py'}


def _loss_variant(design, name, role):
    if design == ABLATION_DESIGN:
        tag = 'SCI' if role == 'scientific' else role.upper()
        need(name == 'M5_LOW_ADVERSE_' + tag + '_20261206_001', 'EXACT_ABLATION_ROLE_NAME')
        return means.LOSS_VARIANT_NO_DIRECT_LOWER
    need(design == DESIGN, 'DESIGN')
    return None

PARENT_KEYS = (*ancestry.PARENT_KEYS, 'SOURCE_receipt', 'SOURCE_manifest')
REQUIRED_SOURCE_OWNERS = data_owner.REQUIRED_SOURCE_OWNERS | {SELF, SELF_TEST,
    'gx1/audit/native_m5_low_adverse_runtime_v1.py', 'tests/test_native_m5_low_adverse_runtime_v1.py',
    'gx1/audit/native_m5_low_adverse_metrics_v1.py', 'tests/test_native_m5_low_adverse_metrics_v1.py',
    'gx1/models/native_m5_low_adverse_mean_v1.py', 'tests/test_native_m5_low_adverse_mean_v1.py',
    'gx1/contracts/native_m5_low_adverse_execution_v1.py', 'tests/test_native_m5_low_adverse_execution_v1.py',
    'gx1/audit/native_future_state_training_v1.py', 'gx1/audit/qualify_native_m5_full_gc_direction_v1.py',
    'gx1/contracts/native_m5_direction_io_firewall_v1.py',
    'scripts/gx1_capped_run.sh', 'scripts/gx1_guarded_trainer_exec.sh'}


def need(ok, reason):
    if not bool(ok): raise RuntimeError('M5_LOW_ADVERSE_STUDY_' + reason)


@contextmanager
def metadata_only():
    def forbidden(*args, **kwargs): raise RuntimeError('M5_LOW_ADVERSE_METADATA_NUMERICAL_WORK_FORBIDDEN')
    with old.metadata_only(), patch.object(runtime_owner, 'run_role', forbidden), \
         patch.object(means, 'build_model', forbidden), patch.object(data, 'load_context', forbidden), \
         patch.object(data, 'packet', forbidden), patch.object(targets, 'fit_statistics', forbidden):
        yield


def required_parent_roles(role):
    need(role in execution_owner.ROLES, 'ROLE')
    return {'initial': {'data'}, 'warm': {'data', 'initial'},
        'cold': {'data', 'initial', 'warm'}, 'scientific': {'data', 'initial', 'warm', 'cold'}}[role]


def source_compatibility(parent, current, *, role, loss_variant=None):
    if loss_variant is not None:
        need(loss_variant == means.LOSS_VARIANT_NO_DIRECT_LOWER, 'LOSS_VARIANT')
        if role == 'data':
            need(type(parent) is dict and len(parent) == 240 and type(current) is dict
                and len(current) == 273 and set(parent) <= set(current), 'ABLATION_DATA_SOURCE_SET')
            shell = 'scripts/gx1_capped_run.sh'
            metadata_extensions = {shell, 'gx1/contracts/native_m5_low_adverse_execution_v1.py',
                'tests/test_native_m5_low_adverse_execution_v1.py'}
            need(all(current[k] == v for k, v in parent.items() if k not in metadata_extensions),
                'UNCHANGED237_DATA_NUMERICAL_SOURCES')
            source = (base.REPO/shell).read_text()
            projected = execution_owner._ablation_source_before(source)
            need(hashlib.sha256(source.encode()).hexdigest() == current[shell]
                and hashlib.sha256(projected.encode()).hexdigest() == parent[shell], 'EXACT_DATA_CAP_SOURCE_BRIDGE')
            return {'parent_source_count': 240, 'unchanged_data_sources': 237, 'exact_metadata_extension_owners': sorted(metadata_extensions),
                'explicit_historical_capped_projection_bitexact': True,
                'new_loss_does_not_modify_original_target_data_or_normalization_owners': True}
    need(type(parent) is dict and type(current) is dict and set(parent) <= set(current)
        and all(current[k] == v for k, v in parent.items()), 'PARENT_SOURCE_BYTES')
    need(role == 'data' or parent == current, 'FRESH_SAME_FUNCTION_SOURCE')
    return {'all_parent_source_bytes_preserved': True, 'parent_source_count': len(parent),
        'additional_child_source_paths': sorted(set(current) - set(parent)),
        'commit_equality_required': False, 'scope': 'additive_worker_or_proof_commits_do_not_change_existing_source_bytes'}


def _scope(policy, design):
    if design.get('schema_version') == 'gx1_M5_matched_lower_supervision_ablation_design_v1':
        node = policy['current_work'][WORK]['next_M5_matched_loss_ablation_design']
        need(node.get('design') == ABLATION_DESIGN
            and node.get('scope_authorization') == design.get('scope_authorization') == ABLATION_SCOPE
            and node.get('source_preparation_authorized') is True
            and node.get('training_authorized') is False and node.get('TEST_authorized') is False
            and node.get('max_new_scientific_fits_if_control_match_verified') == 1, 'OWN_ABLATION_SCOPE')
        return node
    node = policy['current_work'][WORK]['next_M5_primary_protocol']
    need(node.get('design') == DESIGN and node.get('design_addendum') == ADDENDUM
        and node.get('scope_authorization') == design['scope_authorization']
        and node.get('source_data_preparation_authorized') is True
        and node.get('test_training_authorized_after_qualification') is True
        and node.get('training_authorized') is False and node.get('TEST_authorized') is False
        and type(node.get('candidate_count_maximum')) is int and node['candidate_count_maximum'] == 1, 'OWN_SCOPE')
    return node


def _backup(documents, inputs, prefix, label, plan_ref):
    receipt = documents[prefix + '_' + label + '_receipt']; manifest = documents[prefix + '_' + label + '_manifest']
    ref = inputs[prefix + '_' + label + '_manifest']
    need(receipt.get('label') == label and receipt.get('plan') == manifest.get('plan') == plan_ref
        and receipt.get('manifest_sha256') == ref['sha256']
        and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
        and type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files']),
        'PARENT_' + label + '_PHYSICAL')
    pairs = {(v['path'], v['sha256']) for v in manifest['files']}
    need((plan_ref['path'], plan_ref['sha256']) in pairs, 'PARENT_' + label + '_PLAN_MEMBER')
    return pairs


def _parent(role, refs, policy, current_sources, *, loss_variant=None):
    need(type(refs) is dict and set(refs) == set(PARENT_KEYS), 'PARENT_REFS:' + role)
    prefix = 'parent_' + role
    inputs = {prefix + '_' + k: targets._ref(v) for k, v in refs.items()}
    documents = {k: base.read(v) for k, v in inputs.items()}
    p, result, terminal, claim = (documents[prefix + '_' + k] for k in ('plan', 'result', 'terminal', 'claim'))
    gate = policy[p['stage']]
    need(p.get('role') == role and gate.get('status') == 'CLOSED_CONSUMED_COMPLETE'
        and all(gate.get(k) == refs[k] for k in ('plan', 'claim', 'result', 'terminal'))
        and all(type(gate.get(k)) is int and gate[k] == v for k, v in
            {'claimed_invocations': 1, 'completed_invocations': 1, 'remaining_invocations': 0}.items())
        and gate.get('SOURCE_backup_verified') is gate.get('FINAL_backup_verified') is True
        and all(gate[label + '_backup'] == {k: refs[label + '_' + k] for k in ('receipt', 'manifest')}
            for label in ('SOURCE', 'FINAL'))
        and claim['plan'] == result['plan'] == terminal['plan'] == refs['plan']
        and result['claim'] == terminal['claim'] == refs['claim'] and terminal['result'] == refs['result']
        and terminal.get('status') == 'COMPLETE' and terminal.get('exit_code') == 0
        and terminal.get('test_data_used') is False and result.get('complete') is True
        and all(result.get(k) is True for k in ('source_unchanged', 'policy_unchanged', 'all_input_bookends')),
        'CLOSED_PARENT:' + role)
    parents = {role: {k: prefix + '_' + k for k in ancestry.PARENT_KEYS}}
    ancestry.validate_parents({'inputs': inputs, 'parents': parents}, policy, documents)
    _backup(documents, inputs, prefix, 'SOURCE', refs['plan'])
    final_pairs = _backup(documents, inputs, prefix, 'FINAL', refs['plan'])
    compatibility = source_compatibility(p['source_owners'], current_sources, role=role,
        **({'loss_variant': loss_variant} if loss_variant is not None else {}))
    if role != 'data':
        need(p.get('schema_version') == SCHEMA and p.get('model_function') == MODEL_FUNCTION
            and p.get('profile') == PROFILE and result.get('model_function') == MODEL_FUNCTION
            and result.get('counts') == p['limits'], 'NATIVE_PARENT_FUNCTION_COUNTS:' + role)
    else:
        need(p.get('schema_version') == data_owner.SCHEMA + '_plan'
            and p.get('kind') == 'native_m5_low_adverse_data' and result.get('counts') == p['limits']
            and result.get('target_statistics_fits') == 1 and result.get('SCORE_target_statistics_fits') == 0
            and result.get('CUDA_initialized') is False and result.get('NN_model_authority') is False, 'DATA_PARENT')
    return inputs, parents[role], documents, p, result, final_pairs, compatibility


def _data_facts(parent, parent_plan, final_pairs, design, *, loss_variant=None):
    mapping = {'fit_arrays': 'fit_arrays', 'score_arrays': 'score_arrays', 'task_contract': 'task_contract',
        'target_certificate': 'FIT_target_certificate', 'score_target_certificate': 'SCORE_target_certificate',
        'fit_statistics': 'FIT_statistics', 'full_axis_proof': 'full_axis_proof',
        'exact_state_window_join': 'exact_state_window_join'}
    inputs = {key: parent[value] for key, value in mapping.items()}
    need(all((v['path'], v['sha256']) in final_pairs for v in inputs.values()), 'DATA_FINAL_OUTPUT_MEMBERS')
    m = data.metadata(parent_plan['inputs']['fold_manifest']); fold = m['manifest_value']
    inputs.update(fold_manifest=parent_plan['inputs']['fold_manifest'], normalization=fold['normalization'],
        input_binding=fold['input_binding_ref'], source_snapshot=fold['source_snapshot'])
    inputs['feature_archive'] = base.read(inputs['source_snapshot'])['archive']
    for pop in ('fit', 'score'):
        inputs['native_' + pop + '_arrays'] = fold[pop]['arrays']
        inputs['native_' + pop + '_certificate'] = fold[pop]['certificate']
    docs = {key: base.read(value) for key, value in inputs.items() if Path(value['path']).suffix == '.json'}
    task, cert, stats = targets.require_model_data(docs['task_contract'], docs['target_certificate'], docs['fit_statistics'])
    proof = docs['full_axis_proof']; join = docs['exact_state_window_join']; score = docs['score_target_certificate']
    targets._require_certificate(score, task, 'SCORE')
    need(proof['plan'] == parent['plan'] and join['plan'] == parent['plan']
        and all(proof[result_key] == inputs[key] for key, result_key in mapping.items() if key != 'full_axis_proof')
        and all(proof.get(k) is True for k in ('original_inputs_unchanged', 'all_issue_axis_preserved'))
        and proof.get('input_normalization_refit') is proof.get('SCORE_statistics') is False
        and proof.get('target_statistics_fits') == 1 and join.get('training_filter') is False
        and join.get('state_targets_changed') is False and task['design_ref'] == DESIGN,
        'DATA_AXIS_PROOF')
    for pop, c in (('fit', cert), ('score', score)):
        axis = design[pop.upper()]; native = fold[pop]; saved = proof['populations'][pop]
        need(c['rows'] == native['rows'] == axis['rows'] == saved['rows']
            and c['lower_ns'] == native['lower_ns'] == axis['lower_ns']
            and c['upper_ns'] == native['upper_ns'] == axis['upper_ns']
            and c['known_counts'] == axis['expected_known_counts'] == saved['known_counts']
            and c['unknown_counts'] == saved['unknown_counts']
            and all(c[k] == native[k] == saved[k] for k in ('issue_ns_sha256', 'source_rows_sha256')),
            'DATA_OWN_FULL_AXIS:' + pop)
    need(task['rows'] == 70579 and score['rows'] == 70881 and task['batch_rows'] == 96
        and cert['known_counts'] == [70311]*7 and score['known_counts'] == [70614]*7
        and m['normalization']['fit_population']['issue_rows'] == 70579
        and m['normalization']['fit_population']['cutoff_ns'] == task['fit_cutoff_ns']
        and fold['input_binding']['input_normalization_sha256'] == m['normalization']['contract_sha256'], 'OWN_F1_STATISTICS')
    first = stats['prefit_batch_support']['known_counts_by_batch'][0]
    contact_lower_bound = max(0, first[0] + first[1] - 96)
    need(contact_lower_bound >= 2, 'FIRST_CONTACT_TWO_GENUINE_ROWS_PROVEN')
    contract = means.contract(input_normalization=m['normalization'], input_binding=fold['input_binding'],
        architecture=design['backbone_architecture'], task_contract=task, target_certificate=cert, fit_statistics=stats,
        **({'loss_variant': loss_variant} if loss_variant is not None else {}))
    metadata = {'model_contract': contract, 'FIT_rows': task['rows'], 'SCORE_rows': score['rows'],
        'target_names': list(targets.TARGET_NAMES), 'FIT_known_counts': cert['known_counts'],
        'SCORE_known_counts': score['known_counts'], 'first_contact_all7known_lower_bound': contact_lower_bound,
        'normalization_contract_sha256': m['normalization']['contract_sha256'],
        'input_binding_contract_sha256': fold['input_binding']['contract_sha256'],
        'expected_months': {p: [str(np.datetime64(design[p.upper()]['lower_ns'], 'ns').astype('datetime64[Y]'))
            + '-' + f'{month:02d}' for month in range(1, 13)] for p in ('fit', 'score')}}
    return inputs, metadata


def _warm_contact(result):
    witness = result['contact_witness']; head = witness['head_mask_witness']; routes = witness['routes']
    need(witness.get('full10_model_optimizer_RNG_modes_preserved') is True and witness.get('optimizer_updates') == 0
        and len(routes) == 88 and all(v.get('forward_calls') == 1 and v.get('autograd_connected') is True
            and v.get('nonzero_gradient_cells', 0) > 0 and np.isfinite(v.get('gradient_L2', np.nan))
            and v['gradient_L2'] > 0 for v in routes.values())
        and witness['gradient_witness']['encoder_data_gradient_L2'] > 0
        and all(head.get(k) == v for k, v in {'unique_hidden_rows': 2, 'head_only_forward_calls': 1,
            'autograd_calls': 3, 'probe_row_visits': 6, 'known_cell_visits': 28, 'unknown_cell_visits': 14}.items())
        and set(head['cases']) == {'all_known', 'terminal_then_path', 'path_then_terminal'}, 'WARM_GENUINE_CONTACT')
    for name, case in head['cases'].items():
        need(case.get('unknown_direct_gradient_exact_zero') is True
            and case.get('actual_Linear_parameter_known_row_gradient_oracle') is True
            and case.get('known_counts') == [2 if name == 'all_known' else 1]*7, 'WARM_HEAD_MASK_CASE')


def _outputs(role):
    names = ['CLAIM.json', 'RESULT.json', 'TERMINAL.json']
    if role == 'initial': return names + ['INITIAL_PREDICTIONS.npz', 'INITIAL_PREDICTIONS_SCORE.json', 'INITIAL.pt', 'FACTORY_REFERENCE.json']
    if role == 'warm': checkpoints = ['CURSOR001', 'REFERENCE_CURSOR002']; names += ['GENUINE_CONTACT_AFTER_TWO_UPDATES.json']
    elif role == 'cold': checkpoints = ['REPLAYED_CURSOR002']
    else:
        checkpoints = ['CURSOR' + str(n).zfill(6) for n in range(256, 1472, 256)] + ['FINAL001472']
        names += [label + suffix for label in ('FIT_PASS001', 'FIT_PASS002', 'SCORE_PREDICTIONS') for suffix in ('.npz', '_SCORE.json')]
    return names + [label + suffix for label in checkpoints for suffix in ('.pt', '_RECEIPT.json')]


def _limits(role, recipe):
    limits = runtime_owner.role_limits(role, fit_rows=70579, score_rows=70881, recipe=recipe)
    for k, v in execution_owner.required_limits(role).items():
        need(k not in limits or limits[k] == v, 'GUARD_RUNTIME_COUNTER_AGREEMENT:' + k)
        limits[k] = v
    populations = 2 if role == 'scientific' else 1
    limits.update(context_loads=populations, feature_archive_decodes=1,
        native_target_archive_decodes=populations, native_target_arrays_decoded=15*populations,
        own_target_archive_decodes=populations, own_target_arrays_decoded=5*populations,
        state_exact_window_joins=limits['score_calls'])
    return limits


def build_plan(*, name, role, source_owners, runtime, parents=None, design=DESIGN):
    label = 'SCI' if role == 'scientific' else role.upper()
    loss_variant = _loss_variant(design, name, role)
    need(role in execution_owner.ROLES and type(name) is str
        and re.fullmatch('M5_LOW_ADVERSE_' + label + r'_[0-9]{8}_(?!000)[0-9]{3}', name) is not None, 'ROLE_NAME')
    need(type(source_owners) is dict and REQUIRED_SOURCE_OWNERS <= set(source_owners)
        and all(type(k) is str and not Path(k).is_absolute() and '..' not in Path(k).parts
            and targets._hash(v) and base.sha(base.REPO/k) == v for k, v in source_owners.items())
        and type(runtime) is dict, 'SOURCE_RUNTIME_DESIGN')
    with metadata_only():
        experiment = base.read(design); policy = json.loads(base.POLICY.read_text()); node = _scope(policy, experiment)
        spec = base.read(DESIGN) if loss_variant is not None else experiment
        addendum = base.read(ADDENDUM); procedure = base.read(spec['recipe_source'])
        if loss_variant is not None:
            owner_parent = base.read(ABLATION_OWNER_PARENT)
            need(set(source_owners) == set(owner_parent['source_owners']) | ABLATION_NEW_OWNERS
                and len(source_owners) == 273
                and experiment['objective_identity'] == loss_variant
                and experiment['unchanged']['recipe'] == spec['recipe']
                and experiment['unchanged']['architecture'] == spec['backbone_architecture'],
                'EXACT_MATCHED_ABLATION_DESIGN_OWNERS')
        need(spec['model_function'] == MODEL_FUNCTION and spec['target_names'] == list(targets.TARGET_NAMES)
            and spec['recipe'] == procedure['recipe'] and spec['backbone_architecture'] == procedure['architecture']
            and addendum['design'] == DESIGN and addendum['loss_only_probe_rows'] == 6
            and addendum['unique_genuine_hidden_rows'] == 2 and addendum['native_forward_added'] is False
            and addendum['optimizer_updates_added'] == 0, 'ADOPTED_DESIGN_RECIPE_ADDENDUM')
        if parents is None:
            need(role == 'initial', 'EXPLICIT_NATIVE_PARENTS')
            gate = policy[node['jobs']['data']['stage']]
            parents = {'data': {**{k: gate[k] for k in ('plan', 'claim', 'result', 'terminal')},
                **{label+'_'+k: gate[label+'_backup'][k] for label in ('SOURCE', 'FINAL') for k in ('receipt', 'manifest')}}}
        need(type(parents) is dict and set(parents) == required_parent_roles(role), 'EXACT_PARENT_ROLES')
        inputs = {}; parent_map = {}; parent_results = {}; compatibility = {}; parent_plans = {}; data_final = None
        for parent_role, refs in parents.items():
            added, keys, docs, pp, rr, members, bridge = _parent(parent_role, refs, policy, source_owners,
                **({'loss_variant': loss_variant} if loss_variant is not None else {}))
            inputs.update(added); parent_map[parent_role] = keys; parent_results[parent_role] = rr
            parent_plans[parent_role] = pp; compatibility[parent_role] = bridge
            if parent_role == 'data': data_final = members
        # Historical witnesses are complete before current design/proof refs are appended.
        added, metadata = _data_facts(parent_results['data'], parent_plans['data'], data_final, spec,
            **({'loss_variant': loss_variant} if loss_variant is not None else {}))
        inputs.update(added, design=design, design_addendum=design if loss_variant is not None else ADDENDUM,
            scope_authorization=experiment['scope_authorization'], procedure=spec['recipe_source'])
        if loss_variant is not None:
            from gx1.audit.native_m5_low_adverse_frozen_eval_v1 import _closed
            control_jobs = policy['current_work'][WORK]['next_M5_primary_protocol']['jobs']
            controls = {}
            for control_role in ('initial', 'scientific'):
                refs, cp, cr, pairs = _closed(policy, control_jobs[control_role], 'matched_control_' + control_role)
                inputs.update(refs); controls[control_role] = (cp, cr)
            control_plan, control_result = controls['scientific']
            original = control_plan['factory']; original_spec = original['model_contract']
            projected_spec = dict(metadata['model_contract'])
            for key in ('loss_variant', 'training_objective', 'lower_output_role', 'contract_sha256'):
                projected_spec.pop(key, None)
            projected_spec['loss'] = original_spec['loss']
            need(projected_spec == {k:v for k,v in original_spec.items() if k != 'contract_sha256'}
                and control_plan['recipe'] == spec['recipe']
                and control_plan['architecture'] == spec['backbone_architecture']
                and control_result['counts']['optimizer_updates'] == 1472,
                'MATCHED_ORIGINAL_FORWARD_FACTORY_RECIPE')
            inputs.update(original_model_design=DESIGN, original_model_addendum=ADDENDUM,
                matched_control_factory_reference=controls['initial'][1]['factory_reference'])
            for key, ref in execution_owner.ABLATION_SOURCE_BRIDGE_REFS.items():
                inputs[key] = ref
            metadata['matched_control_factory'] = {'model_contract_sha256': original_spec['contract_sha256'],
                'factory_state': original['factory_state'], 'outside': original['outside']}
            metadata['loss_variant'] = loss_variant
        factory = restore = None
        if role != 'initial':
            initial = parent_results['initial']; factory = base.read(initial['factory_reference'])
            need(factory.get('initial_only') is True and factory['model_contract'] == metadata['model_contract']
                and factory.get('actual_F32_factory_decode_exact') is True and factory['FIT_rows'] == 70579
                and initial['counts']['optimizer_updates'] == 0, 'OWN_WHOLE_INITIAL_FACTORY')
            inputs.update(factory_reference=initial['factory_reference'], initial_score=initial['initial_score'])
            for parent_role in set(parents) - {'data', 'initial'}:
                need(parent_plans[parent_role]['metadata']['model_contract'] == metadata['model_contract']
                    and parent_plans[parent_role]['inputs']['initial_score'] == initial['initial_score']
                    and parent_plans[parent_role]['inputs']['factory_reference'] == initial['factory_reference'], 'SAME_INITIAL_LINEAGE')
            if role in ('cold', 'scientific'): _warm_contact(parent_results['warm'])
            if role == 'cold':
                warm = parent_results['warm']; first = warm['checkpoints']['CURSOR001']; reference = warm['checkpoints']['REFERENCE_CURSOR002']
                inputs.update(restore_checkpoint=first['checkpoint'], restore_receipt=first['receipt'], reference_receipt=reference['receipt'])
                restore = {'origin': parents['warm']['plan'], 'checkpoint': first['checkpoint'],
                    'receipt': base.read(first['receipt']), 'reference_receipt': base.read(reference['receipt'])}
            if role == 'scientific':
                parity = parent_results['cold']['cold_parity']
                need(all(parity.get(k) is True for k in ('fresh_process', 'full10_bitexact', 'outside_bitexact')), 'COLD_FULL10_REQUIRED')
        shell = execution_owner.source_projection((base.REPO/'scripts/gx1_capped_run.sh').read_text(),
            **({'loss_variant': loss_variant} if loss_variant is not None else {}))
        metadata.update(runtime=runtime, legacy_shell_projection_sha256=hashlib.sha256(shell.encode()).hexdigest())
        payloads = ['feature_archive', 'native_fit_arrays', 'fit_arrays']
        if role == 'scientific': payloads += ['native_score_arrays', 'score_arrays']
        if role == 'cold': payloads += ['restore_checkpoint']
        plan = {'schema_version': SCHEMA, 'kind': MODEL_FUNCTION, 'model_function': MODEL_FUNCTION, 'profile': PROFILE,
            'role': role, 'name': name, 'stage': name.lower(), 'output_root': str(EVIDENCE/name),
            'source_commit': base.git('rev-parse', 'HEAD'), 'source_owners': dict(source_owners),
            'inputs': inputs, 'parents': parent_map, 'parent_source_compatibility': compatibility,
            'architecture': spec['backbone_architecture'], 'recipe': spec['recipe'], 'metadata': metadata,
            'payload_keys': payloads, 'payload_stat': {k: old.payload_stat(inputs[k]) for k in payloads},
            'output_names': _outputs(role), 'limits': _limits(role, spec['recipe']),
            'execution': execution_owner.execution_profile(role), 'max_invocations': 1,
            'training_authorized': role != 'initial', 'scientific_fit_authorized': role == 'scientific',
            'main_fit_authorized': False, 'full_epoch_authorized': False, 'model_or_threshold_selection_authorized': False,
            'M1_used': False, 'GC_used': False, 'TEST_read_allowed': False,
            'Entry_Exit_broker_orders_spending_promotion_authority': False}
        if factory is not None: plan['factory'] = factory
        if restore is not None: plan['restore'] = restore
        return plan


def validate_gate(policy, plan, binding, *, admitted):
    training = admitted and plan['role'] != 'initial'
    need(all(policy.get(k) is (training if k in ('training_enabled', 'native_training_enabled') else False)
        for k in base.CLOSED_FLAGS), 'GLOBAL_FLAGS')
    node = _scope(policy, base.read(plan['inputs']['design'])); gate = policy.get(plan['stage'], {})
    job = node.get('jobs', {}).get(plan['role'], {})
    need(job.get('stage') == plan['stage'] and job.get('plan') == binding
        and node.get('source_qualification', {}).get(SCHEMA) == gate.get('source_qualification'), 'SCOPE_JOB_QUALIFICATION')
    need(gate.get('status') == ('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
        and gate.get('execution_authorized') is admitted and gate.get('training_authorized') is training
        and gate.get('scientific_fit_authorized') is (admitted and plan['role'] == 'scientific')
        and all(gate.get(k) is False for k in ('relaunch_authorized', 'TEST_authorized'))
        and gate.get('plan') == binding and all(type(gate.get(k)) is int and gate[k] == v for k, v in
            {'max_invocations': 1, 'claimed_invocations': 0, 'completed_invocations': 0, 'remaining_invocations': int(admitted)}.items()),
        'ONE_USE_GATE')
    qualified = base.read(gate['source_qualification'])
    need(qualified.get('status') == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
        and qualified.get('source_owner_scopes', {}).get(SCHEMA) == plan['source_owners'], 'SOURCE_QUALIFICATION')
    if admitted:
        work = policy['current_work'][WORK]
        need(work.get('active_stage') == plan['stage'] and work.get('active_plan') == binding
            and work.get('prepared_plan') is None and gate.get('SOURCE_backup_verified') is True, 'ACTIVE_SOURCE_OWNER')
        refs = gate['SOURCE_backup']; receipt, manifest = (base.read(refs[k]) for k in ('receipt', 'manifest'))
        need(receipt.get('label') == 'SOURCE' and receipt.get('plan') == manifest.get('plan') == binding
            and receipt.get('manifest_sha256') == refs['manifest']['sha256']
            and all(receipt.get(k) is True for k in ('separate_mac_disk', 'F_FULLFSYNC', 'independent_member_readback'))
            and type(receipt.get('members_verified')) is int and receipt['members_verified'] == len(manifest['files']), 'SOURCE_PHYSICAL')
        members = {(v['path'], v['sha256']) for v in manifest['files']}
        required = [binding, gate['source_qualification']] + [v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json']
        required += [{'path': str(base.REPO/k), 'sha256': v} for k, v in plan['source_owners'].items()]
        need(all((v['path'], v['sha256']) in members for v in required), 'SOURCE_MEMBERS')


def payload_guard(plan):
    paths = [plan['inputs'][k]['path'] for k in plan['payload_keys']]
    paths += [str(Path(plan['output_root'])/name) for name in plan['output_names'] if Path(name).suffix in ('.npz', '.pt')]
    state = {'allowed_array_paths': sorted(paths), 'denied_attempts': 0, 'unbound_model_payloads_authorized': False}
    def check(event, args):
        if event != 'open' or not args or isinstance(args[0], int): return
        try: path = os.fsdecode(os.fspath(args[0]))
        except TypeError: return
        if Path(path).suffix.lower() in ('.npz', '.npy', '.pt', '.parquet', '.safetensors') and path not in paths:
            state['denied_attempts'] += 1
            raise PermissionError('M5_LOW_ADVERSE_UNBOUND_PAYLOAD:' + path)
    sys.addaudithook(check)
    return state


def inspect(path, sha256, *, admitted):
    import torch
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    need(Path.cwd().resolve() == base.REPO and base.git('branch', '--show-current') == 'work/gx1-current', 'CURRENT')
    binding = {'path': str(path), 'sha256': sha256}
    with metadata_only():
        p = base.read(binding); root = Path(p['output_root'])
        need(p.get('schema_version') == SCHEMA and p.get('kind') == p.get('model_function') == MODEL_FUNCTION
            and p.get('profile') == PROFILE and p['source_commit'] == base.git('rev-parse', 'HEAD')
            and Path(path) == EVIDENCE/(p['name']+'_PLAN.json') and root == EVIDENCE/p['name']
            and root.resolve() == root and not root.exists() and not root.is_symlink(), 'EXACT_FRESH_PLAN')
        dirty = set(base.git('diff', '--name-only').splitlines()) | set(base.git('diff', '--cached', '--name-only').splitlines())
        need(dirty <= {'CURRENT_HANDOVER.md', 'NEXT_RUN_POLICY.json'}
            and all(base.sha(base.REPO/k) == v for k, v in p['source_owners'].items()), 'FROZEN_SOURCE')
        pref = base.ref(base.POLICY); policy = base.read(pref); validate_gate(policy, p, binding, admitted=admitted)
        parents = {role: {k: p['inputs'][key] for k, key in names.items()} for role, names in p['parents'].items()}
        # SOURCE refs are retained in the parent input namespace, not FINAL-only ancestry maps.
        for role in parents:
            parents[role].update({k: p['inputs']['parent_'+role+'_'+k] for k in ('SOURCE_receipt', 'SOURCE_manifest')})
        rebuilt = build_plan(name=p['name'], role=p['role'], source_owners=p['source_owners'],
            runtime=p['metadata']['runtime'], parents=parents, design=p['inputs']['design'])
        need(p == rebuilt and not torch.cuda.is_initialized(), 'CANONICAL_METADATA_NO_CUDA')
    live = core.collect_future_cuda_runtime_metadata(); core.future_cuda_runtime_matches(p['metadata']['runtime'], live)
    return {'plan': binding, 'plan_value': p, 'policy': pref, 'output_root': str(root), 'preflight': not admitted,
        'live_runtime': live, 'payload_guard': payload_guard(p)}


def context_loader(plan):
    def load(population, counts, shared_ctx=None):
        need(population in ('fit', 'score') and (population == 'fit' or plan['role'] == 'scientific'), 'CONTEXT_SCOPE')
        ctx = data.load_context(plan['inputs']['fold_manifest'], population=population,
            shared_provider=shared_ctx['provider'] if shared_ctx is not None else None)
        counts['context_loads'] += 1; counts['feature_archive_decodes'] += ctx['feature_archive_decodes']
        counts['native_target_archive_decodes'] += ctx['target_archive_decodes']
        counts['native_target_arrays_decoded'] += sum(isinstance(v, np.ndarray) for v in ctx['truth'].values()) + 1
        cert = base.read(plan['inputs']['target_certificate' if population == 'fit' else 'score_target_certificate'])
        target = old.decode_npz(plan['inputs'][population+'_arrays'], cert['array_headers'])
        counts['own_target_archive_decodes'] += 1; counts['own_target_arrays_decoded'] += len(target)
        task, stats = base.read(plan['inputs']['task_contract']), base.read(plan['inputs']['fit_statistics'])
        targets.require_model_data(task, base.read(plan['inputs']['target_certificate']), stats)
        targets._domain(target, lower_ns=ctx['lower_ns'], upper_ns=ctx['fold_upper_ns'])
        need(ctx['rows'] == cert['rows'] and np.array_equal(target['issue_ns'], ctx['truth']['issue_ns'])
            and np.array_equal(target['source_rows'], ctx['source_rows'])
            and ctx['normalization']['contract_sha256'] == plan['metadata']['normalization_contract_sha256']
            and ctx['input_binding']['contract_sha256'] == plan['metadata']['input_binding_contract_sha256'], 'GENUINE_TARGET_INPUT_JOIN')
        for value in target.values(): value.flags.writeable = False
        ctx.update(task_contract=task, target_certificate=cert)
        return ctx, target, stats
    return load


def score_callback(plan, counts):
    def score(packet, target, statistics, ctx):
        result = metrics.score(packet, target, statistics, native_state=ctx['truth'], native_source_rows=ctx['source_rows'],
            expected_months=plan['metadata']['expected_months'][ctx['population']])
        counts['state_exact_window_joins'] += 1
        return result
    return score


def run(path, sha256, *, preflight=False):
    need(type(_DIRECTION_FIREWALL) is dict and _DIRECTION_FIREWALL.get('denied_attempts') == 0,
        'NATIVE_DIRECTION_FIREWALL_REQUIRED')
    bound = inspect(path, sha256, admitted=not preflight)
    plan, binding, pref, guard = (bound[k] for k in ('plan_value', 'plan', 'policy', 'payload_guard'))
    execution = execution_owner.require_execution(path, sha256, plan['role'], bound_metadata=bound)
    need(execution.get('actual_start_verified_before_NN') is True, 'ACTUAL_START_REQUIRED_BEFORE_NN')
    if preflight: return {'status': 'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL', 'plan': binding,
        'execution': execution, 'direction_io_firewall': _DIRECTION_FIREWALL}
    root = Path(plan['output_root']); root.mkdir()
    claim = base.publish_json(root, 'CLAIM.json', {'plan': binding, 'policy': pref, 'pid': os.getpid(),
        'observed_utc': datetime.now(timezone.utc).isoformat(), 'execution': execution})
    def timeout(_signum, _frame): raise TimeoutError('M5_LOW_ADVERSE_NATIVE_DEADLINE')
    previous = signal.signal(signal.SIGALRM, timeout); signal.alarm(plan['execution']['internal_seconds']); started = time.monotonic()
    try:
        counts = dict.fromkeys(plan['limits'], 0)
        report = runtime_owner.run_role(plan, binding, root, context_loader=context_loader(plan),
            score_fn=score_callback(plan, counts), counts=counts)
        need(report.get('complete') is True and counts == plan['limits'], 'ACTUAL_ALL_COUNTS')
        need(base.ref(base.POLICY) == pref and all(base.sha(base.REPO/k) == v for k, v in plan['source_owners'].items()), 'SOURCE_POLICY_BOOKENDS')
        need(all(old.payload_stat(plan['inputs'][k]) == v for k, v in plan['payload_stat'].items())
            and all(base.ref(plan['inputs'][k]['path']) == plan['inputs'][k] for k in plan['payload_keys'])
            and all(base.ref(v['path']) == v for v in plan['inputs'].values() if Path(v['path']).suffix == '.json')
            and guard['denied_attempts'] == _DIRECTION_FIREWALL['denied_attempts'] == 0, 'INPUT_BOOKENDS')
        need({p.name for p in root.iterdir()} == set(plan['output_names']) - {'RESULT.json', 'TERMINAL.json'}, 'EXACT_OUTPUTS')
        result = base.publish_json(root, 'RESULT.json', {**report, 'plan': binding, 'claim': claim,
            'elapsed_seconds': time.monotonic()-started, 'execution': execution, 'payload_guard': guard,
            'direction_io_firewall': _DIRECTION_FIREWALL,
            'source_unchanged': True, 'policy_unchanged': True, 'all_input_bookends': True,
            'TEST_accessed': False, 'M1_used': False, 'GC_used': False, 'Entry_authority': False})
        terminal = {'status': 'COMPLETE', 'exit_code': 0, 'plan': binding, 'claim': claim, 'result': result,
            'test_data_used': False, 'direction_io_firewall': _DIRECTION_FIREWALL}
        base.publish_json(root, 'TERMINAL.json', terminal); return terminal
    except BaseException as exc:
        base.publish_json(root, 'TERMINAL.json', {'status': 'FAILED_CONSUMED', 'exit_code': 1, 'plan': binding,
            'claim': claim, 'error_type': type(exc).__name__, 'error': str(exc), 'test_data_used': False,
            'direction_io_firewall': _DIRECTION_FIREWALL})
        raise
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, previous)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--plan-json', type=Path, required=True); parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--preflight', action='store_true'); args = parser.parse_args()
    print(json.dumps(run(args.plan_json, args.plan_sha256, preflight=args.preflight), allow_nan=False))


if __name__ == '__main__': main()
