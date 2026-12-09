"""INITIAL003 identity rollover only; metadata/AST, never jobs or payloads."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

E=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
INITIAL='M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261209_003'
MODEL_SHA='ade320ef2e5188b5f16b15d8582889ff6a548ed451f9805636046372ffd9a276'
OLD={
 'gx1_dynamic_state_transition_campaign_backup_20261209_001.py':'7e7c01f5a6098a804f526b7b37bd0a63657ce59c5375871319e5815fcf8ce6fe',
 'gx1_dynamic_state_transition_physical_reboot_20261209_001.py':'9bca48e8c827168f6fce98f4184008454601b10e16a8e1da9435e8d78f91c401',
 'gx1_dynamic_state_transition_frozen_dev_backup_20261209_001.py':'66929e3090282519e813598045923a5ee1d073261f8d12bf4a6d17493ba9dbda',
 'M5_DYNAMIC_STATE_TRANSITION_TRAINING_SOURCE_20261209_001_SCOPE.json':'1f0229b596762957cea3265b5cff515214bcc128e9ac3090dd95d7c287ca66e5',
 'M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_SOURCE_20261209_001_SCOPE.json':'04392fb5e58058a31489d5a47eea4cdfae628fc2cb73d3675a6f094af733cfb6',
 'M5_DYNAMIC_STATE_TRANSITION_CAMPAIGN_BACKUP_SOURCE_SCOPE_20261209_001.json':'0da657b1d3e62d0ec52d6b411f56f9cfa0bafeb6e36d170b0ec0b372058817e0',
 'M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_SOURCE_SCOPE_20261209_001.json':'2550c45c1ac29d7e37e9b2dc275a1dceba68553c82005e3bca635001af4a7d7f',
 'M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_BACKUP_SOURCE_SCOPE_20261209_001.json':'8560bf8e2fdd86c60e8be6d14ac828bedfe03c91b6e26f0a6e1ed06dbf50ffd2',
 'M5_DYNAMIC_STATE_TRANSITION_SOURCE_20261208_001_SCOPE.json':'f9e502723acc9a8dc6cef41a34f08806ce39c91957576f4201d23a92fb97c44b',
 'M5_DYNAMIC_STATE_TRANSITION_CAMPAIGN_INITIAL_SOURCE_20261209_001_QUALIFICATION.json':'a69a61a27dc57a5bbc624bd85b25b9094c1af01ccdde7811e5f81425153e1123',
 'M5_DYNAMIC_STATE_TRANSITION_CAMPAIGN_TRAINING_SOURCE_20261209_001_QUALIFICATION.json':'c74078ca19b430e5d2bd0a68d1f413fe0fc289da9b844f9f69e522011fa3e60b',
 'M5_DYNAMIC_STATE_TRANSITION_CAMPAIGN_FROZEN_DEV_SOURCE_20261209_001_QUALIFICATION.json':'bbf9c8b333b237e70ce157a7836e1417da6dd531d64713caa37341b4e1c75183',
}
NEW={
 'gx1_dynamic_state_transition_campaign_backup_20261209_002.py':'de21242ee029a0b1ff072f644dfdca37733f8d43c8a461198a229c6f0fe8e711',
 'gx1_dynamic_state_transition_physical_reboot_20261209_002.py':'2c699043f3dd82f8d8bd56809841ee67af77b9c06fccaf7b2945557c6d1fb447',
 'gx1_dynamic_state_transition_frozen_dev_backup_20261209_002.py':'63b73dd877696c9b91ff860d424d5b19021489559d4ce456eb5e9bc491cded42',
 'M5_DYNAMIC_STATE_TRANSITION_TRAINING_SOURCE_20261209_002_SCOPE.json':'d349ffa1068e66b55ef47f57ae3fac68f8cc9ea0be7f1b0f82cd5065e8358e42',
 'M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_SOURCE_20261209_002_SCOPE.json':'d1e5c98d6fcad35c024d9c34091d657c72a26336f424d2f3fd207c42bd7d44b4',
 'M5_DYNAMIC_STATE_TRANSITION_CAMPAIGN_BACKUP_SOURCE_SCOPE_20261209_002.json':'1c23a16fb58dab4846f3134033782923da7e178f7cf6a151c2b8371862654c89',
 'M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_SOURCE_SCOPE_20261209_002.json':'fe38f532c7f251633b08e8ea4e7f4a5257651a44078bb38d32cbab9ccd44f605',
 'M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_BACKUP_SOURCE_SCOPE_20261209_002.json':'6755c01a922e5757bf8c5afcbeed0616503ebaed5071f0e2092803453f948f65',
}


def read(name):
    p=E/name;raw=p.read_bytes();expected=(OLD|NEW)[name]
    assert p.is_file()and not p.is_symlink()and p.resolve()==p
    assert hashlib.sha256(raw).hexdigest()==expected
    return raw


def doc(name):return json.loads(read(name))


def ref(name):return {'path':str(E/name),'sha256':(OLD|NEW)[name]}


def module(name):
    read(name);spec=importlib.util.spec_from_file_location('gx1_initial003_'+name[:-3],E/name)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


@pytest.mark.parametrize('name',list(OLD))
def test_all_original_helpers_scopes_and_Q_are_byte_unchanged(name):
    read(name)


@pytest.mark.parametrize('stem',['campaign_backup','physical_reboot','frozen_dev_backup'])
def test_new_helpers_reuse_every_original_function_AST(stem):
    old='gx1_dynamic_state_transition_'+stem+'_20261209_001.py';new=old.replace('_001.py','_002.py')
    functions=lambda raw:{n.name:ast.dump(n,include_attributes=False)for n in ast.parse(raw).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    assert functions(read(old))==functions(read(new))
    assert b'M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261209_002'not in read(new)


@pytest.mark.parametrize('kind',['training','DEV','campaign','physical','DEV_backup'])
def test_new_scopes_change_only_exact_identity_and_bound_refs(kind):
    names={
        'training':'M5_DYNAMIC_STATE_TRANSITION_TRAINING_SOURCE_20261209_001_SCOPE.json',
        'DEV':'M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_SOURCE_20261209_001_SCOPE.json',
        'campaign':'M5_DYNAMIC_STATE_TRANSITION_CAMPAIGN_BACKUP_SOURCE_SCOPE_20261209_001.json',
        'physical':'M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_SOURCE_SCOPE_20261209_001.json',
        'DEV_backup':'M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_BACKUP_SOURCE_SCOPE_20261209_001.json'}
    old=names[kind];new=old.replace('20261209_001','20261209_002');expected=copy.deepcopy(doc(old))
    training=ref('M5_DYNAMIC_STATE_TRANSITION_TRAINING_SOURCE_20261209_002_SCOPE.json')
    campaign=ref('gx1_dynamic_state_transition_campaign_backup_20261209_002.py')
    if kind=='training':
        expected['name']='M5_DYNAMIC_STATE_TRANSITION_TRAINING_SOURCE_20261209_002';expected['own_INITIAL']['name']=INITIAL
    elif kind=='DEV':
        expected['name']='M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_SOURCE_20261209_002';expected['own_INITIAL']['name']=INITIAL;expected['training_source_scope']=training
    elif kind=='campaign':
        expected['private_operator_path']=campaign['path'];expected['names']['initial']=INITIAL;expected['training_scope']=training
        expected['physical_parent_closure']=expected['physical_parent_closure'].replace('INITIAL002','INITIAL003')
    elif kind=='physical':
        expected['name']='M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_SOURCE_20261209_002'
        expected['private_helper_authorized']=str(E/'gx1_dynamic_state_transition_physical_reboot_20261209_002.py')
        expected['private_backup_operator_authorized']=campaign['path'];expected['training_scope']=training
        expected['names']['initial']=INITIAL;expected['initial_maintenance_pending_exception']['target_name']=INITIAL
    else:
        expected['private_operator_path']=str(E/'gx1_dynamic_state_transition_frozen_dev_backup_20261209_002.py')
        expected['execution_scope']=ref('M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_SOURCE_20261209_002_SCOPE.json')
        expected['frozen_provenance'][2]=campaign;expected['parent_preservation']=expected['parent_preservation'].replace('INITIAL002','INITIAL003')
    assert doc(new)==expected
    assert expected['source_preparation_authorized']is True
    assert expected['training_authorized']is expected['TEST_authorized']is False


def reboot_case(role):
    owner=module('gx1_dynamic_state_transition_physical_reboot_20261209_002.py')
    scope=doc('M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_SOURCE_SCOPE_20261209_002.json')
    authority,schema=owner.target_scope(role);parent=json.loads(Path(authority['path']).read_bytes())
    label={'initial':'INITIAL','warm':'WARM','cold':'COLD','scientific':'SCI'}[role]
    c={'schema_version':'gx1_dynamic_state_transition_physical_reboot_configuration_v1','scope_authorization':owner.SCOPE,
        'role':role,'target_name':owner.NAMES[role],'max_observation_age_seconds':60,
        'run_id':'M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_'+label+'_20261209_099',
        'source_commit':'synthetic_metadata','helper_source':ref('gx1_dynamic_state_transition_physical_reboot_20261209_002.py')}
    q={'scope_authorization':authority,'private_operators':{'physical_reboot_operator':c['helper_source']},
        'source_owner_scopes':{schema:{'qualified_owner.py':'a'*64}},'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':c['source_commit']}
    return owner,c,scope,parent,q


@pytest.mark.parametrize('role',['initial','warm','cold','scientific'])
def test_new_reboot_role_scope_uses_initial003_without_authority_expansion(role):
    owner,c,scope,parent,q=reboot_case(role)
    assert owner.require_target_configuration(c,scope,parent,q)=={'qualified_owner.py':'a'*64}
    assert owner.NAMES['initial']==INITIAL and scope['physical_reboot_already_user_authorized']is False
    assert scope['execution_authorized']is scope['training_authorized']is False


@pytest.mark.parametrize('substitution',['consumed_initial002','retired_training_scope'])
def test_old_baseline_or_old_training_authority_cannot_substitute(substitution):
    owner,c,scope,parent,q=reboot_case('initial'if substitution=='consumed_initial002'else'warm')
    if substitution=='consumed_initial002':c['target_name']='M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261209_002'
    else:q['scope_authorization']=ref('M5_DYNAMIC_STATE_TRANSITION_TRAINING_SOURCE_20261209_001_SCOPE.json')
    with pytest.raises(ValueError):owner.require_target_configuration(c,scope,parent,q)


def test_same_model_genuine_inputs_and_existing_task_schemas_are_reused():
    campaign=module('gx1_dynamic_state_transition_campaign_backup_20261209_002.py')
    reboot=module('gx1_dynamic_state_transition_physical_reboot_20261209_002.py')
    dev=module('gx1_dynamic_state_transition_frozen_dev_backup_20261209_002.py')
    data=doc('M5_DYNAMIC_STATE_TRANSITION_SOURCE_20261208_001_SCOPE.json')
    assert campaign.MODEL_SHA==reboot.MODEL_SHA==dev.MODEL_SHA==MODEL_SHA
    assert campaign.DATA_SCOPE==reboot.DATA_SCOPE==ref('M5_DYNAMIC_STATE_TRANSITION_SOURCE_20261208_001_SCOPE.json')
    assert 'INITIAL_2026'not in json.dumps(data)and data['source_preparation_authorized']is True
    assert campaign.NAMES['initial']==reboot.NAMES['initial']==dev.INITIAL_NAME==INITIAL
    assert {k:v for k,v in campaign.NAMES.items()if k!='initial'}=={k:v for k,v in reboot.NAMES.items()if k!='initial'}
    assert dev.SCI_NAME==campaign.NAMES['scientific']and dev.SCOPE==ref('M5_DYNAMIC_STATE_TRANSITION_FROZEN_DEV_SOURCE_20261209_002_SCOPE.json')
    assert dev.PROVENANCE[2]==ref('gx1_dynamic_state_transition_campaign_backup_20261209_002.py')
    assert campaign.INITIAL_SCHEMA==reboot.DYNAMIC_SCHEMA==dev.BASE_SCHEMA=='gx1_native_m5_dynamic_state_transition_v1_plan'
    assert campaign.TRAINING_SCHEMA==reboot.TRAIN_SCHEMA==dev.TRAIN_SCHEMA=='gx1_native_m5_dynamic_state_transition_training_v1_plan'
