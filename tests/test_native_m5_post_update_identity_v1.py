"""Metadata-only identity refresh regressions; no native query or readiness run."""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


E = Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
OLD = E / 'gx1_first_side_host_inventory_20261208_001.py'
NEW = E / 'gx1_first_side_host_inventory_20261209_001.py'
QUALIFIER = E / 'gx1_post_update_identity_qualification_20261209_001.py'
PROOF = E / 'M5_DYNAMIC_STATE_TRANSITION_POST_UPDATE_IDENTITY_20261209_001.json'


def _literal(tree, name):
    return next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign)
                and any(isinstance(v, ast.Name) and v.id == name for v in n.targets))


def _identity_owner():
    spec = importlib.util.spec_from_file_location('gx1_identity_metadata_only', QUALIFIER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _file_case():
    prior = {'path': r'C:\Windows\System32\lsass.exe',
             'publisher': 'Microsoft Windows', 'sha256': '1' * 64}
    actual = {'status': 'OBSERVED_FILE', 'signature_status': 'Valid',
              'publisher': 'Microsoft Windows', 'sha256': '2' * 64,
              'image': {'path': prior['path']}}
    return prior, actual


def test_fresh_same_registered_signed_file_updates_hash_without_mutation():
    owner = _identity_owner()
    prior, actual = _file_case()
    original = copy.deepcopy((prior, actual))
    result = owner.file_binding(actual, prior, copy.deepcopy(actual))
    assert result == {**prior, 'sha256': actual['sha256']}
    assert (prior, actual) == original


@pytest.mark.parametrize('bad', [
    {'status': 'UNKNOWN_FILE'},
    {'signature_status': 'NotSigned'},
    {'publisher': 'OpenAI, L.L.C.'},
    {'image': {'path': r'C:\Other\lsass.exe'}},
    {'sha256': 'short'},
])
def test_same_name_never_substitutes_for_exact_signed_file(bad):
    owner = _identity_owner()
    prior, actual = _file_case()
    actual.update(bad)
    with pytest.raises(ValueError, match='SIGNED_EXISTING_FILE_IDENTITY'):
        owner.file_binding(actual, prior)


def test_changed_between_observed_baseline_and_fresh_query_remains_unqualified():
    owner = _identity_owner()
    prior, actual = _file_case()
    baseline = {**actual, 'sha256': '3' * 64}
    with pytest.raises(ValueError, match='BASELINE_TO_FRESH_FILE_STABLE'):
        owner.file_binding(actual, prior, baseline)


def test_whole_collector_except_identity_bindings_and_self_is_identical():
    old, new = ast.parse(OLD.read_text()), ast.parse(NEW.read_text())
    def remainder(tree):
        return ast.dump(ast.Module(body=[n for n in tree.body
            if not (isinstance(n, ast.Assign)
                    and any(isinstance(v, ast.Name) and v.id in ('SELF', 'WINDOWS_BINDINGS')
                            for v in n.targets))], type_ignores=[]), include_attributes=False)
    assert remainder(old) == remainder(new)
    assert _literal(old, 'WINDOWS') == _literal(new, 'WINDOWS')
    assert _literal(old, 'LINUX') == _literal(new, 'LINUX')


def test_only_existing_file_hashes_exact_codex_path_and_evidence_change():
    before = _literal(ast.parse(OLD.read_text()), 'WINDOWS_BINDINGS')
    after = _literal(ast.parse(NEW.read_text()), 'WINDOWS_BINDINGS')
    assert after['evidence'][:len(before['evidence'])] == before['evidence']
    assert len(after['evidence']) == len(before['evidence']) + 3
    def diffs(a, b, path=()):
        assert type(a) is type(b)
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            return [p for k in a for p in diffs(a[k], b[k], path + (k,))]
        if isinstance(a, list):
            assert len(a) == len(b)
            return [p for i, (x, y) in enumerate(zip(a, b))
                    for p in diffs(x, y, path + (i,))]
        return [] if a == b else [path]
    a, b = copy.deepcopy(before), copy.deepcopy(after)
    a.pop('evidence'); b.pop('evidence')
    changed = diffs(a, b)
    assert changed
    for path in changed:
        allowed = (
            (len(path) == 3 and path[0] == 'process_roles' and path[-1] == 'sha256')
            or path == ('WSL_parent', 'sha256')
            or path in (('Codex_service', 'image', 'path'), ('Codex_service', 'image', 'sha256'))
            or (len(path) == 3 and path[:2] in (('AppXSvc', 'image'), ('AppXSvc', 'DLL'))
                and path[-1] == 'sha256')
            or (len(path) == 4 and path[0] == 'custom_tasks'
                and path[-2:] == ('execute', 'sha256'))
            or (len(path) == 6 and path[0] == 'queued_tasks'
                and path[2] == 'actions' and path[-2:] == ('file', 'sha256'))
            or (len(path) == 8 and path[0] == 'queued_tasks'
                and path[2] == 'actions' and path[4] == 'servers'
                and path[-2:] == ('file', 'sha256'))
        )
        assert allowed, path
    assert after['Codex_service']['service_name'] == before['Codex_service']['service_name']
    assert after['Codex_service']['image']['publisher'] == before['Codex_service']['image']['publisher']


def test_genuine_proof_is_identity_only_complete_and_sources_are_immutable():
    proof = json.loads(PROOF.read_text())
    assert proof['status'] == 'QUALIFIED_EXISTING_IDENTITIES_ONLY'
    assert proof['unresolved'] == []
    assert proof['classification_logic_changed'] is False
    assert proof['name_allowlist_expanded'] is False
    assert proof['readiness_clearance'] is False
    assert proof['identity_only_not_idle_clearance'] is True
    assert type(proof['process_or_task_changes']) is int and proof['process_or_task_changes'] == 0
    assert type(proof['reboot_dispatched']) is int and proof['reboot_dispatched'] == 0
    assert len(proof['changes']) == 28
    for key in ('source', 'collector_basis', 'baseline_observation', 'reused_identity_primitives'):
        binding = proof[key]
        assert hashlib.sha256(Path(binding['path']).read_bytes()).hexdigest() == binding['sha256']
    source = proof['source']
    assert source['path'] == str(QUALIFIER)
    new_binding = _literal(ast.parse(NEW.read_text()), 'WINDOWS_BINDINGS')
    for binding in new_binding['evidence']:
        assert hashlib.sha256(Path(binding['path']).read_bytes()).hexdigest() == binding['sha256']
    assert {'path': str(PROOF), 'sha256': hashlib.sha256(PROOF.read_bytes()).hexdigest()} in new_binding['evidence']
    assert proof['native_query']['AppXSvc_identity']['status'] == 'OBSERVED_SCM_SERVICE_AND_REGISTERED_DLL'
    codex = next(row for row in proof['native_query']['processes']
                 if row.get('name') == new_binding['Codex_service']['process_name'])
    service = next(s for s in codex['services']
                   if s['name'] == new_binding['Codex_service']['service_name'])
    assert service['state'] == 'Running' and service['start_identity'] == 'LocalSystem'
    assert service['process_image_matches_service'] is True
    assert service['service_image']['sha256'] == codex['actual_image']['sha256']
