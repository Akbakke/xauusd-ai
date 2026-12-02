"""Focused authority/cache tests. Synthetic inputs are not real-data qualification."""
import copy
import hashlib
import numpy as np
import pytest
from gx1.audit import native_m5_price_path_study_campaign_v1 as c
from gx1.audit import native_m5_price_path_model_study_v1 as w
from gx1.models import native_m5_price_path_research_v1 as m


def gate_fixture(monkeypatch,role='warm',admitted=True):
    plan={'stage':'s','role':role,'source_owners':{'x':'a'*64}}
    binding={'path':'/p','sha256':'b'*64};training=admitted and role in c.TRAINING_ROLES
    p={k:(training if k in ('training_enabled','native_training_enabled') else False) for k in c.owner.CLOSED_FLAGS}
    p['s']={'status':'ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED','execution_authorized':admitted,
        'training_authorized':training,'plan':binding,'remaining_invocations':int(admitted),'max_invocations':1,
        'claimed_invocations':0,'completed_invocations':0,'relaunch_authorized':False,'TEST_authorized':False,
        'source_qualification':{'path':'/q','sha256':'c'*64}}
    monkeypatch.setattr(c.owner,'read',lambda ref:{'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_owners':plan['source_owners']})
    return plan,binding,p


@pytest.mark.parametrize('role',c.ROLES)
def test_exact_roles_open_training_only_for_updates(monkeypatch,role):
    plan,binding,p=gate_fixture(monkeypatch,role);c.validate_gate(p,plan,binding,admitted=True)
    p['training_enabled']=not p['training_enabled']
    with pytest.raises(ValueError,match='GLOBAL_FLAG'):c.validate_gate(p,plan,binding,admitted=True)


@pytest.mark.parametrize('field,value',[('remaining_invocations',True),('max_invocations',True),
    ('claimed_invocations',False),('completed_invocations',False),('remaining_invocations',2),
    ('relaunch_authorized',True),('TEST_authorized',True),('training_authorized',False)])
def test_authority_is_strict_one_use(monkeypatch,field,value):
    plan,binding,p=gate_fixture(monkeypatch);p['s'][field]=value
    with pytest.raises(ValueError,match='EXACT_GATE'):c.validate_gate(p,plan,binding,admitted=True)


def test_preflight_keeps_training_closed(monkeypatch):
    plan,binding,p=gate_fixture(monkeypatch,admitted=False);c.validate_gate(p,plan,binding,admitted=False)
    p['native_training_enabled']=True
    with pytest.raises(ValueError,match='GLOBAL_FLAG'):c.validate_gate(p,plan,binding,admitted=False)


def test_source_qualification_cannot_admit_changed_source(monkeypatch):
    plan,binding,p=gate_fixture(monkeypatch)
    monkeypatch.setattr(c.owner,'read',lambda ref:{'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_owners':{}})
    with pytest.raises(ValueError,match='QUALIFIED_SOURCE'):c.validate_gate(p,plan,binding,admitted=True)


def test_one_shared_view_owner_and_exact_name():
    assert c.name_for('F4','tcn','features',1)=='STUDY_F4_TCN_FEATURES_001'
    with pytest.raises(ValueError):c.name_for('F4','patch','features',1)
    with pytest.raises(ValueError):c.name_for('F4','tcn','features',True)


def test_cached_view_replays_every_feature_category_and_rejects_wrong_normalization(tmp_path,monkeypatch):
    contract=m.contract();norm='a'*64;identity={'identity_sha256':'b'*64};prepared={'identity':identity,
        'view':contract,'normalization':{'contract_sha256':norm},'populations':{},'feature_gathers':0,'feature_rows':0}
    bindings={};qualification={'identity':identity,'full_population_checked':True,'populations':{}}
    expected={}
    for pop,n in (('fit',97),('score',4)):
        seq=np.arange(n*np.prod(contract['sequence_shape']),dtype=np.float32).reshape(n,*contract['sequence_shape'])
        category=(np.arange(n)%4).astype(np.int64)[:,None];static=np.eye(4,dtype=np.float32)[category[:,0]]
        flat=np.concatenate((seq.reshape(n,-1),static),axis=1);expected[pop]=(seq,static,flat,category)
        bindings[pop]={}
        for key,array in (('flat',flat),('category',category)):
            path=tmp_path/(pop+'_'+key+'.npy');np.save(path,array);bindings[pop][key]=c.owner.ref(path)
        qualification['populations'][pop]={'shape':list(flat.shape),'flat_array_sha256':hashlib.sha256(flat.tobytes()).hexdigest()}
        prepared['populations'][pop]={'rows':np.arange(n,dtype=np.int64)}
    monkeypatch.setattr(w,'read',lambda ref:qualification)
    w.attach_qualified_views(prepared,{'path':'/q','sha256':'c'*64},bindings)
    for pop,(seq,static,flat,category) in expected.items():
        rows=np.array([0,len(flat)-1],np.int64);actual=w._reader(prepared,pop)(rows)
        assert np.array_equal(actual['flat_f32'],flat[rows]) and np.array_equal(actual['sequence_f32'],seq[rows])
        assert np.array_equal(actual['static_cat_i64'],category[rows])
    prepared['normalization']['contract_sha256']='d'*64
    # Identity must bind the original normalization, not a separately supplied cache.
    qualification['identity']={'identity_sha256':'e'*64}
    with pytest.raises(ValueError,match='CACHED_VIEW_IDENTITY'):w.attach_qualified_views(prepared,{},bindings)


def test_all_transitive_typed_refs_are_flat_and_deduplicated():
    ref={'path':'/home/andre2/x','sha256':'a'*64};out={}
    c._refs({'a':ref,'b':[{'z':ref}]},out,'x');assert list(out.values())==[ref]
    with pytest.raises(ValueError,match='INPUT_ROOT'):c._refs({'path':'/tmp/x','sha256':'b'*64},{},'x')


def test_cli_installs_native_io_firewall_before_payload_entry():
    import subprocess,sys
    code="""import runpy,sys
sys.argv=['study','--help']
try:runpy.run_module('gx1.audit.native_m5_price_path_study_campaign_v1',run_name='__main__')
except SystemExit as e:assert e.code==0
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
state=install_native_m5_direction_io_firewall();assert state['denied_attempts']==0
try:open('/tmp/native_M1_forbidden_payload.bin','rb')
except PermissionError:pass
else:raise AssertionError('M1 reached IO')
assert state['denied_attempts']==1
print('CLI_GUARD_PASS')
"""
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert 'CLI_GUARD_PASS' in result.stdout


def test_parent_final_must_include_used_checkpoint(tmp_path,monkeypatch):
    import json
    name='STUDY_F1_TCN_WARM_001';run=tmp_path/name;run.mkdir()
    def write(path,value):
        path.write_text(json.dumps(value));return c.owner.ref(path)
    child=run/'CHECKPOINT.pt';child.write_bytes(b'own_checkpoint');child_ref=c.owner.ref(child)
    result={'stage':'stage','source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,
        'checkpoint':child_ref,'clean_process_io_firewall':{'denied_attempts':0,'denied_operations':{}}}
    result_ref=write(run/'RESULT.json',result)
    terminal_ref=write(run/'TERMINAL.json',{'status':'COMPLETE','exit_code':0,'test_data_used':False,'result':result_ref})
    entries=[{**binding,'bytes':1} for binding in (result_ref,terminal_ref)]
    manifest_ref=write(tmp_path/'manifest.json',{'files':entries})
    receipt={'label':'FINAL','separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True,
        'manifest_sha256':manifest_ref['sha256']};receipt_ref=write(tmp_path/'receipt.json',receipt)
    gate={'status':'CLOSED_CONSUMED_COMPLETE','claimed_invocations':1,'completed_invocations':1,
        'remaining_invocations':0,'execution_authorized':False,'terminal':terminal_ref,'FINAL_backup_verified':True,
        'FINAL_backup':{'receipt':receipt_ref,'manifest':manifest_ref}}
    policy=tmp_path/'policy.json';write(policy,{'stage':gate})
    monkeypatch.setattr(c.owner,'EVIDENCE',tmp_path);monkeypatch.setattr(c.owner,'POLICY',policy)
    monkeypatch.setattr(c,'_refs',lambda value,out,prefix:out.update(child=child_ref))
    with pytest.raises(ValueError,match='PHYSICAL_PARENT_CONTENTS'):c._complete(name)
    entries.append({**child_ref,'bytes':child.stat().st_size})
    manifest_ref=write(tmp_path/'manifest.json',{'files':entries});receipt['manifest_sha256']=manifest_ref['sha256']
    gate['FINAL_backup']={'receipt':write(tmp_path/'receipt.json',receipt),'manifest':manifest_ref};write(policy,{'stage':gate})
    assert c._complete(name)[2]['checkpoint']==child_ref
    terminal=__import__('json').loads((run/'TERMINAL.json').read_text());terminal['test_data_used']=True
    gate['terminal']=write(run/'TERMINAL.json',terminal);write(policy,{'stage':gate})
    with pytest.raises(ValueError,match='CLOSED_COMPLETE_PARENT'):c._complete(name)
