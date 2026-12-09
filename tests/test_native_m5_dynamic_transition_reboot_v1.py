"""Synthetic metadata only; no collector, native command, inventory or model work."""
import copy
import importlib.util
from datetime import datetime,timedelta,timezone
from pathlib import Path
from types import SimpleNamespace
import pytest

SOURCE=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/gx1_dynamic_state_transition_physical_reboot_20261209_001.py')
spec=importlib.util.spec_from_file_location('gx1_dynamic_physical_reboot_test_owner',SOURCE)
owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)


def ref(path):return {'path':str(path),'sha256':'a'*64}


def configuration(role='initial'):
    label={'initial':'INITIAL','warm':'WARM','cold':'COLD','scientific':'SCI'}[role]
    c={'role':role,'target_name':owner.NAMES[role],'source_commit':'HEAD','source_qualification':ref(owner.E/'SOURCE_Q.json'),
        'scope_authorization':owner.SCOPE,'schema_version':'gx1_dynamic_state_transition_physical_reboot_configuration_v1',
        'run_id':'M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_'+label+'_20261209_001','max_observation_age_seconds':60,
        'helper_source':ref(owner.SELF),'collector_source':{'path':str(owner.COLLECTOR),'sha256':owner.COLLECTOR_SHA},
        '_binding':ref(owner.E/'CONFIGURATION.json'),'physical_reboot_authorized':False,'_sources':[],'_evidence':[],'_cap':{}}
    scope={'source_preparation_authorized':True,'private_helper_authorized':str(owner.SELF),'physical_reboot_already_user_authorized':False,
        **dict.fromkeys(('actual_reboot_or_training_authority_granted_by_this_scope','execution_authorized','training_authorized','TEST_authorized'),False),
        'data_scope':owner.DATA_SCOPE,'training_scope':owner.TRAIN_SCOPE,'model_function':owner.MODEL,'model_contract_sha256':owner.MODEL_SHA,
        'names':owner.NAMES,'roles':list(owner.NAMES),'receipt_schema':'gx1_dynamic_state_transition_physical_reboot_receipt_v1',
        'private_backup_operator_authorized':str(owner.BACKUP_HELPER),'backup_authority_schema':owner.BACKUP_AUTHORITY_SCHEMA,
        'reused_helper':owner.REUSED_HELPER,'reused_first_side_helper':owner.REUSED_FIRST_SIDE_HELPER}
    parent={'model_function':owner.MODEL}
    if role!='initial':parent.update(names={k:v for k,v in owner.NAMES.items()if k!='initial'},model_contract_sha256=owner.MODEL_SHA,
        own_INITIAL={'name':owner.NAMES['initial']},data_scope_authorization=owner.DATA_SCOPE)
    authority,schema=owner.target_scope(role)
    q={'scope_authorization':authority,'private_operators':{'physical_reboot_operator':c['helper_source']},
        'source_owner_scopes':{schema:{'qualified_owner.py':'a'*64}},'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':'HEAD'}
    return c,scope,parent,q


def observation(c,pending=False):
    now=owner.now();process={'classification':'known_system','identity_proven':True,'identity_evidence':['actual_path+starttime'],'pid':1}
    distro=lambda name,boot:{'name':name,'wsl_boot_id':boot,'root_visibility':True,'processes':[copy.deepcopy(process)],
        'lock_holders':[],'non_system_writers':[],'read_errors':[],'package_state':{'active_transactions':[]}}
    return {'schema_version':'gx1_first_side_host_inventory_v1','source':c['collector_source'],'source_bookend':c['collector_source'],
        'observed_utc':now,'completed_utc':now,'complete':True,'classification':{'unknowns':[],'active_workloads':[]},
        'windows':{'errors':[],'running_WSL_distros':['Ubuntu-22.04','OtherDistro'],'processes':[copy.deepcopy(process)],
            'updates_installers':{'CBS_reboot_pending':pending,'WU_reboot_pending':pending,'reboot_in_progress':False,'active_installers':[]},
            'physical_windows_boot_id':14,'windows_boot_utc':now,'boot_event':{'provider':'Microsoft-Windows-Kernel-General','event_id':12,'record_id':10,'time_created_utc':now}},
        'linux':{'errors':[],'distros':[distro('Ubuntu-22.04','11111111-1111-1111-1111-111111111111'),distro('OtherDistro','22222222-2222-2222-2222-222222222222')]}}


@pytest.mark.parametrize('role',list(owner.NAMES))
def test_exact_role_scope_identity_without_future_plan_references(role):
    c,scope,parent,q=configuration(role)
    assert owner.require_target_configuration(c,scope,parent,q)=={'qualified_owner.py':'a'*64}
    assert owner.target_scope(role)==((owner.DATA_SCOPE,owner.DYNAMIC_SCHEMA)if role=='initial'else(owner.TRAIN_SCOPE,owner.TRAIN_SCHEMA))
    assert 'plan'not in c and c['physical_reboot_authorized']is False


@pytest.mark.parametrize('fault',['old_initial','unknown_role','wrong_target','wrong_namespace','source_authorizes_reboot',
    'wrong_Q_scope','wrong_Q_operator','wrong_model','wrong_parent_initial'])
def test_scope_configuration_rejects_role_or_authority_substitution(fault):
    c,scope,parent,q=configuration('warm')
    if fault=='old_initial':c.update(role='initial',target_name='M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261209_001')
    elif fault=='unknown_role':c['role']='data'
    elif fault=='wrong_target':c['target_name']=owner.NAMES['cold']
    elif fault=='wrong_namespace':c['run_id']=c['run_id'].replace('_WARM_','_SCI_')
    elif fault=='source_authorizes_reboot':scope['physical_reboot_already_user_authorized']=True
    elif fault=='wrong_Q_scope':q['scope_authorization']=owner.DATA_SCOPE
    elif fault=='wrong_Q_operator':q['private_operators']['physical_reboot_operator']=owner.REUSED_HELPER
    elif fault=='wrong_model':scope['model_contract_sha256']='b'*64
    elif fault=='wrong_parent_initial':parent['own_INITIAL']['name']='M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261209_001'
    with pytest.raises(ValueError):owner.require_target_configuration(c,scope,parent,q)


@pytest.mark.parametrize('role',list(owner.NAMES))
@pytest.mark.parametrize('kind',['pre','post'])
def test_CBS_WU_exception_is_initial_pre_only_and_does_not_change_observations(role,kind):
    c,*_=configuration(role);o=observation(c,True);before=copy.deepcopy(o)
    blocks,_,_=owner.assess(c,o,kind)
    assert ('update_or_installer_state'not in blocks)==(role=='initial'and kind=='pre')
    assert o==before and o['windows']['updates_installers']['CBS_reboot_pending']is True


@pytest.mark.parametrize('fault',['installer','rebooting','nonboolean_pending','unknown','workload','unknown_process',
    'unproven_process','missing_distro','root_visibility','lock','writer','package_transaction','incomplete'])
def test_initial_maintenance_never_clears_other_whole_host_blockers(fault):
    c,*_=configuration();o=observation(c,True);u=o['windows']['updates_installers'];d=o['linux']['distros'][1]
    if fault=='installer':u['active_installers']=['actual_installer']
    elif fault=='rebooting':u['reboot_in_progress']=True
    elif fault=='nonboolean_pending':u['CBS_reboot_pending']=None
    elif fault=='unknown':o['classification']['unknowns']=['unknown_actual_row']
    elif fault=='workload':o['classification']['active_workloads']=['ChatGPT/Codex_or_other_active_workload']
    elif fault=='unknown_process':o['windows']['processes'][0]['classification']='unknown'
    elif fault=='unproven_process':d['processes'][0]['identity_proven']=False
    elif fault=='missing_distro':o['linux']['distros'].pop()
    elif fault=='root_visibility':d['root_visibility']=False
    elif fault=='lock':d['lock_holders']=['held_lock']
    elif fault=='writer':d['non_system_writers']=['writer']
    elif fault=='package_transaction':d['package_state']['active_transactions']=['dpkg']
    elif fault=='incomplete':o['complete']=False
    if fault=='missing_distro':
        with pytest.raises(ValueError,match='ALL_RUNNING_DISTROS_OBSERVED'):owner.assess(c,o,'pre')
    else:assert owner.assess(c,o,'pre')[0]


def test_dispatch_needs_root_config_before_any_effect(monkeypatch):
    c,*_=configuration()
    def forbidden(*args,**kwargs):raise AssertionError('no_effect_before_root_authority')
    for name in('inspected','dispatch_observation','publish'):monkeypatch.setattr(owner,name,forbidden)
    monkeypatch.setattr(owner.subprocess,'run',forbidden)
    with pytest.raises(ValueError,match='ROOT_EXACT_DISPATCH_AUTHORITY'):owner.dispatch(c,ref(owner.E/'PRE.json'))


def test_dispatch_records_intent_before_single_nonforce_command_and_never_retries(monkeypatch,tmp_path):
    c,*_=configuration();c.update(physical_reboot_authorized=True,_root=tmp_path);o=observation(c,True)
    _,boot,event=owner.assess(c,o,'pre');pre={'boot':boot,'boot_event':event};events=[]
    monkeypatch.setattr(owner,'inspected',lambda *args:pre)
    monkeypatch.setattr(owner,'policy_idle',lambda *args:None);monkeypatch.setattr(owner,'bookends',lambda *args:None)
    monkeypatch.setattr(owner,'dispatch_observation',lambda *args:ref(owner.E/'OBS.json'))
    monkeypatch.setattr(owner,'inspect',lambda *args:(ref(owner.E/'DISPATCH_PRE.json'),True))
    monkeypatch.setattr(owner,'read',lambda *args:o);monkeypatch.setattr(owner,'live_boot',lambda *args:(boot,event))
    def publish(c,leaf,value):
        events.append(('publish',leaf));(tmp_path/leaf).write_text('durable_synthetic_receipt');return ref(tmp_path/leaf)
    def command(args,**kwargs):events.append(('command',args));return SimpleNamespace(returncode=0,stdout='',stderr='')
    monkeypatch.setattr(owner,'publish',publish);monkeypatch.setattr(owner.subprocess,'run',command)
    assert owner.dispatch(c,ref(owner.E/'PRE.json'))[1]is True
    assert events==[('publish','INTENT.json'),('command',['/mnt/c/Windows/System32/shutdown.exe','/r','/t','0']),('publish','DISPATCH.json')]
    with pytest.raises(ValueError,match='UNUSED_DISPATCH_NAMESPACE'):owner.dispatch(c,ref(owner.E/'PRE.json'))
    assert len([v for v in events if v[0]=='command'])==1


@pytest.mark.parametrize('role',list(owner.NAMES))
def test_verify_uses_role_schema_scope_and_strict_postboot_proof(monkeypatch,role):
    c,*_=configuration(role);now=owner.now();prior=(datetime.now(timezone.utc)-timedelta(minutes=3)).isoformat().replace('+00:00','Z')
    before={'physical_windows_boot_id':14,'windows_boot_utc':prior,'wsl_boot_id':'11111111-1111-1111-1111-111111111111'}
    after={'physical_windows_boot_id':15,'windows_boot_utc':now,'wsl_boot_id':'22222222-2222-2222-2222-222222222222'}
    event=lambda record,time:{'provider':'Microsoft-Windows-Kernel-General','event_id':12,'record_id':record,'time_created_utc':time}
    pre={'boot':before,'boot_event':event(10,prior),'initial_maintenance_pending_exception':role=='initial'}
    post={'boot':after,'boot_event':event(11,now),'initial_maintenance_pending_exception':False,'observed_utc':now}
    pre_ref,dispatch_ref,post_ref,proof_ref,plan_ref,intent_ref=[ref(owner.E/(k+'.json'))for k in('PRE','DISPATCH','POST','PROOF','PLAN','INTENT')]
    runtime={'observed_utc':now,'source_commit':'HEAD','cuda_initialized':False,'no_model_or_checkpoint_opened':True,
        'physical_windows_boot_id':15,'wsl_boot_id':after['wsl_boot_id'],'gpu':{'uuid':'actual_gpu_uuid'}}
    model=owner.seal({'model_function':owner.MODEL,'synthetic_metadata_fixture':True});monkeypatch.setattr(owner,'MODEL_SHA',model['contract_sha256'])
    plan={'role':role,'name':owner.NAMES[role],'schema_version':owner.target_scope(role)[1],'model_function':owner.MODEL,
        'source_commit':'HEAD','source_qualification':c['source_qualification'],'inputs':{'scope_authorization':owner.target_scope(role)[0]},
        'metadata':{'model_contract':model,'runtime':runtime}}
    base={**owner.identity(c),'configuration':c['_binding'],'helper_source':c['helper_source'],'pre_inspection':pre_ref,
        'command':owner.COMMAND,'force':False,'retry_authorized':False,'before':before}
    dispatch={**base,'intent':intent_ref,'physical_reboots_dispatched':1,'returncode':0}
    proof={'runtime':runtime,'windows_boot_utc':now,'power_proof':{'observed_utc':now,'gpu_uuid':'actual_gpu_uuid',
        'exact_power_verified_before_NN':True,'target_power_limit_w':200}}
    docs={dispatch_ref['path']:dispatch,intent_ref['path']:base,proof_ref['path']:proof,plan_ref['path']:plan}
    monkeypatch.setattr(owner,'inspected',lambda _c,_r,kind:pre if kind=='pre'else post)
    monkeypatch.setattr(owner,'read',lambda r,*args:docs[r['path']]);monkeypatch.setattr(owner,'live_boot',lambda _c:(after,post['boot_event']))
    monkeypatch.setattr(owner,'policy_idle',lambda *args:None);monkeypatch.setattr(owner,'bookends',lambda *args:None)
    monkeypatch.setattr(owner,'publish',lambda c,leaf,value:(leaf,value))
    # Mocked reads still supply sealed dispatch/intent documents as real read does.
    docs[dispatch_ref['path']]=owner.seal(dispatch);docs[intent_ref['path']]=owner.seal(base)
    output,ok=owner.verify(c,pre_ref,dispatch_ref,post_ref,proof_ref,plan_ref)
    assert ok and output[0]=='RECEIPT.json'and output[1]['schema_version']=='gx1_dynamic_state_transition_physical_reboot_receipt_v1'
    plan['inputs']['scope_authorization']=owner.TRAIN_SCOPE if role=='initial'else owner.DATA_SCOPE
    with pytest.raises(ValueError,match='POSTBOOT_EXACT_PLAN'):owner.verify(c,pre_ref,dispatch_ref,post_ref,proof_ref,plan_ref)


@pytest.mark.parametrize('fault',[*owner.FLAGS,'active_plan','active_stage','other_prepared'])
def test_policy_idle_preserves_all_closed_flags_and_no_active_plan(monkeypatch,fault):
    c,*_=configuration();work={'active_plan':None,'active_stage':None,'prepared_plan':None}
    policy={**dict.fromkeys(owner.FLAGS,False),'current_work':{'direction_low_adverse_work':work}}
    monkeypatch.setattr(owner,'ref',lambda p:ref(p));monkeypatch.setattr(owner,'read',lambda *args:policy)
    owner.policy_idle(c)
    if fault in owner.FLAGS:policy[fault]=True
    elif fault=='other_prepared':work['prepared_plan']=ref(owner.E/'UNRELATED_PLAN.json')
    else:work[fault]='active'
    with pytest.raises(ValueError,match='POLICY_NO_ACTIVE_AUTHORITY'):owner.policy_idle(c)
