"""Physical003 identity/evidence binding only; no collector, inspect or reboot."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

E=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
R=Path('/home/andre2/src/GX1_CURRENT')
OLD={
 'gx1_dynamic_state_transition_physical_reboot_20261209_002.py':'2c699043f3dd82f8d8bd56809841ee67af77b9c06fccaf7b2945557c6d1fb447',
 'M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_SOURCE_SCOPE_20261209_002.json':'fe38f532c7f251633b08e8ea4e7f4a5257651a44078bb38d32cbab9ccd44f605',
 'gx1_first_side_host_inventory_20261208_001.py':'e8a962b0aa795768e59fb296befdc801bbf231d544fcf5e0b3c3613e6a346364',
 'M5_DYNAMIC_STATE_TRANSITION_TRAINING_SOURCE_20261209_002_SCOPE.json':'d349ffa1068e66b55ef47f57ae3fac68f8cc9ea0be7f1b0f82cd5065e8358e42',
 'M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_SOURCE_20261209_002_SCOPE.json':'d1e5c98d6fcad35c024d9c34091d657c72a26336f424d2f3fd207c42bd7d44b4',
 'M5_DYNAMIC_STATE_TRANSITION_CAMPAIGN_BACKUP_SOURCE_SCOPE_20261209_002.json':'1c23a16fb58dab4846f3134033782923da7e178f7cf6a151c2b8371862654c89',
 'gx1_dynamic_state_transition_campaign_backup_20261209_002.py':'de21242ee029a0b1ff072f644dfdca37733f8d43c8a461198a229c6f0fe8e711',
 'M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_BACKUP_SOURCE_SCOPE_20261209_002.json':'6755c01a922e5757bf8c5afcbeed0616503ebaed5071f0e2092803453f948f65',
 'gx1_dynamic_state_transition_frozen_dev_backup_20261209_002.py':'63b73dd877696c9b91ff860d424d5b19021489559d4ce456eb5e9bc491cded42',
}
NEW={
 'gx1_dynamic_state_transition_physical_reboot_20261209_003.py':'3a592f18542bd8ad3090f5b96b48340122bc71abb9da01338d800d6172c773a8',
 'M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_SOURCE_SCOPE_20261209_003.json':'9f8ea83b064047ac160e741539d0bd765ad801f1ecf0d0f695b22c7700dafeb8',
 'gx1_first_side_host_inventory_20261209_001.py':'12a30d4718a2ab7d61c779ed3f66c1ce11b522372380e614e0646b4c5b17ead3',
 'M5_DYNAMIC_STATE_TRANSITION_POST_UPDATE_IDENTITY_20261209_001.json':'214f00f384d30ae8e001b1b720be1acc2665033a6120a2ee6e4afd282cd5cfe7',
}
HELPER='gx1_dynamic_state_transition_physical_reboot_20261209_003.py'
SCOPE='M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_SOURCE_SCOPE_20261209_003.json'
COLLECTOR='gx1_first_side_host_inventory_20261209_001.py'
PROOF='M5_DYNAMIC_STATE_TRANSITION_POST_UPDATE_IDENTITY_20261209_001.json'


def typed(name):return {'path':str(E/name),'sha256':(OLD|NEW)[name]}


def read_ref(ref):
    p=Path(ref['path']);assert set(ref)=={'path','sha256'}and p.is_absolute()and '..'not in p.parts
    assert p.is_file()and not p.is_symlink()and p.resolve()==p
    raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()==ref['sha256'];return raw


def read(name):return read_ref(typed(name))


def doc(name):return json.loads(read(name))


def bindings():
    return next(ast.literal_eval(n.value)for n in ast.parse(read(COLLECTOR)).body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name)and t.id=='WINDOWS_BINDINGS'for t in n.targets))


@pytest.mark.parametrize('name',list(OLD))
def test_previous_physical_and_indirect_training_DEV_artifacts_unchanged(name):
    read(name)


def test_previous_rollover_test_remains_original_passed_source():
    p=R/'tests/test_native_m5_dynamic_initial003_rollover_v1.py'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='525be61b2d9c846c3557e0959b45b49a2b207294dfcc22c33c63d036834d1754'


def test_all_physical_functions_keep_existing_idle_and_dispatch_guards():
    functions=lambda raw:{n.name:ast.dump(n,include_attributes=False)for n in ast.parse(raw).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    assert functions(read('gx1_dynamic_state_transition_physical_reboot_20261209_002.py'))==functions(read(HELPER))
    assert {'assess','dispatch','verify','policy_idle','inspected'}<=set(functions(read(HELPER)))


def test_scope_changes_only_helper_collector_and_explicit_evidence_identity():
    old=doc('M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_SOURCE_SCOPE_20261209_002.json');expected=copy.deepcopy(old)
    expected.update(name='M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_SOURCE_20261209_003',
        private_helper_authorized=str(E/HELPER),collector_source=typed(COLLECTOR),collector_identity_proof=typed(PROOF))
    proof=doc(PROOF);refs=bindings()['evidence']+[v for v in proof.values()if type(v)is dict and set(v)=={'path','sha256'}]
    by_path={}
    for ref in refs:
        assert ref['path']not in by_path or by_path[ref['path']]==ref['sha256'];by_path[ref['path']]=ref['sha256']
    expected['evidence']=[{'path':p,'sha256':by_path[p]}for p in sorted(by_path)]
    assert doc(SCOPE)==expected


def test_all_declared_identity_evidence_is_hash_bound_metadata_and_SOURCE_visible():
    scope=doc(SCOPE);evidence=scope['evidence']
    assert len(evidence)==len({v['path']for v in evidence})==10
    assert typed(PROOF)in evidence and typed('gx1_first_side_host_inventory_20261208_001.py')in evidence
    assert all(v in evidence for v in bindings()['evidence'])
    for ref in evidence:
        assert Path(ref['path']).suffix in('.json','.py','.sh','.ps1');read_ref(ref)
    # Existing strict consumer explicitly closes top-level `evidence` refs.
    from gx1.contracts.native_m5_first_hit_opportunity_execution_v1 import _first_side_reboot_direct_refs
    closure=_first_side_reboot_direct_refs(scope)
    assert all(v in closure for v in evidence)and typed(COLLECTOR)in closure and typed(PROOF)in closure


def test_identity_proof_is_not_readiness_clearance_or_new_allowlist():
    proof=doc(PROOF)
    assert proof['status']=='QUALIFIED_EXISTING_IDENTITIES_ONLY'and proof['unresolved']==[]and len(proof['changes'])==28
    assert proof['classification_logic_changed']is proof['name_allowlist_expanded']is proof['readiness_clearance']is False
    assert proof['identity_only_not_idle_clearance']is True
    expected=hashlib.sha256(json.dumps({k:v for k,v in proof.items()if k!='contract_sha256'},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    assert proof['contract_sha256']==expected


def test_new_private_helper_pins_collector_and_existing_INITIAL003_training_identity():
    read(HELPER);spec=importlib.util.spec_from_file_location('gx1_physical003_metadata_only',E/HELPER)
    owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)
    assert owner.SCOPE==typed(SCOPE)and owner.COLLECTOR==E/COLLECTOR and owner.COLLECTOR_SHA==NEW[COLLECTOR]
    assert owner.TRAIN_SCOPE==typed('M5_DYNAMIC_STATE_TRANSITION_TRAINING_SOURCE_20261209_002_SCOPE.json')
    assert owner.NAMES['initial']=='M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261209_003'
    scope=doc(SCOPE)
    assert scope['physical_reboot_already_user_authorized']is scope['actual_reboot_or_training_authority_granted_by_this_scope']is False
    assert scope['execution_authorized']is scope['training_authorized']is scope['TEST_authorized']is False
