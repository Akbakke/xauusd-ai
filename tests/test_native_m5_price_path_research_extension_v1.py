"""Synthetic authority and budget checks, never genuine research measurements."""
import copy
import json
import math
import subprocess
import sys
import numpy as np
import pytest
from gx1.audit import native_m5_price_path_research_extension_v1 as x


def gate(monkeypatch,kind='survival_tcn',role='warm',admitted=True):
    authorized=kind in x.NEURAL_KINDS and role in x.TRAINING_ROLES
    p={'kind':kind,'role':role,'training_authorized':authorized,'stage':'s','worker':'worker','source_owners':{'a':'b'*64}}
    binding={'path':'/p','sha256':'c'*64};training=authorized and admitted
    policy={k:(training if k in('training_enabled','native_training_enabled')else False)for k in x.base.CLOSED_FLAGS}
    policy['s']={'status':'ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED','execution_authorized':admitted,
        'training_authorized':training,'plan':binding,'remaining_invocations':int(admitted),'max_invocations':1,
        'claimed_invocations':0,'completed_invocations':0,'relaunch_authorized':False,'TEST_authorized':False,
        'source_qualification':{'path':'/q','sha256':'d'*64}}
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_owner_scopes':{'worker':p['source_owners']}}
    monkeypatch.setattr(x.base,'read',lambda ref:q)
    return p,binding,policy,q


@pytest.mark.parametrize('kind,role', [('survival_tcn','warm'),('survival_tcn','initial'),('past_autoencoder','scientific'),
    ('frozen_probe','cold'),('episode','context'),('episode','readout')])
def test_exact_training_scope(monkeypatch,kind,role):
    p,b,policy,_=gate(monkeypatch,kind,role);x.validate_gate(policy,p,b,admitted=True)
    policy['training_enabled']=not policy['training_enabled']
    with pytest.raises(ValueError,match='GLOBAL_FLAG'):x.validate_gate(policy,p,b,admitted=True)


@pytest.mark.parametrize('field,value',[('remaining_invocations',True),('max_invocations',True),('claimed_invocations',False),
    ('completed_invocations',False),('relaunch_authorized',True),('TEST_authorized',True),('remaining_invocations',2)])
def test_one_use_gate_rejects_bool_counters_and_broader_authority(monkeypatch,field,value):
    p,b,policy,_=gate(monkeypatch);policy['s'][field]=value
    with pytest.raises(ValueError,match='EXACT_GATE'):x.validate_gate(policy,p,b,admitted=True)


def test_preflight_training_remains_closed(monkeypatch):
    p,b,policy,_=gate(monkeypatch,admitted=False);x.validate_gate(policy,p,b,admitted=False)
    policy['native_training_enabled']=True
    with pytest.raises(ValueError,match='GLOBAL_FLAG'):x.validate_gate(policy,p,b,admitted=False)


def test_qualified_scope_cannot_be_borrowed_from_another_worker(monkeypatch):
    p,b,policy,q=gate(monkeypatch);q['source_owner_scopes']={'other':p['source_owners']}
    with pytest.raises(ValueError,match='QUALIFIED_WORKER_SCOPE'):x.validate_gate(policy,p,b,admitted=True)


def test_coordinates_preserve_episode_probe_modes_and_explicit_frozen_primitive():
    a=x.coordinates('F1','episode','probe',1,'context_only')
    b=x.coordinates('F1','episode','probe',1,'readout','STUDY_F1_TCN_SCIENTIFIC_001')
    assert a!=b
    with pytest.raises(ValueError):x.coordinates('F1','episode','scientific',1)
    with pytest.raises(ValueError):x.coordinates('F1','episode','readout',1,None,'STUDY_F2_TCN_SCIENTIFIC_001')
    with pytest.raises(ValueError):x.coordinates('F1','survival_tcn','probe',True)
    with pytest.raises(ValueError):x.coordinates('F1','episode','probe',1)


def test_whole_fit_budget_requires_genuine_positive_measurement():
    manifest={'fit':{'rows':1000},'score':{'rows':500}}
    parents={'probe':{'probe_compute_seconds':10.,'probe_rows':100}}
    seconds,basis=x._budget('initial','survival_tcn',parents,manifest,None)
    assert seconds==1000 and basis['whole_FIT_rows']==1000
    parents['warm']={'technical_timing':[{'compute_seconds':2.},{'compute_seconds':4.}]}
    assert x._budget('scientific','survival_tcn',parents,manifest,None)[0]==1338
    assert x._budget('scientific','past_autoencoder',parents,manifest,None)[0]==1288
    for bad in (0.,float('inf'),float('nan'),True):
        parents['probe']['probe_compute_seconds']=bad
        with pytest.raises(ValueError):x._budget('initial','survival_tcn',parents,manifest,None)


def test_episode_readout_budget_uses_full_issues_and_measured_leg_count():
    manifest={'score':{'rows':70000}}
    p={'readout_completed':True,'readout':{'readout_completed':True,'full_episode_readout_completed':False,
       'timing':{'association_seconds':.25},'complete_leg_denominator':192,'full_complete_leg_denominator':20000,
       'issues_evaluated':70000,'all_certified_SCORE_issues':True}}
    seconds,basis=x._budget('readout','episode',{'probe':p},manifest,None)
    assert seconds==927 and basis['full_items']==20000
    p['readout']['issues_evaluated']=96
    with pytest.raises(ValueError,match='SAME_FULL_ISSUE_COUNT'):x._budget('readout','episode',{'probe':p},manifest,None)
    p['readout_completed']=False
    with pytest.raises(ValueError,match='GENUINE_READOUT_PROBE'):x._budget('readout','episode',{'probe':p},manifest,None)


def test_past_only_guard_rejects_target_payload_without_installing_in_parent(tmp_path):
    fit=tmp_path/'FIT.npy';cat=tmp_path/'CATEGORY.npy';fit.write_bytes(b'past');cat.write_bytes(b'categories')
    p={'kind':'past_autoencoder','output_root':str(tmp_path/'out'),'inputs':{'fit_flat_view':{'path':str(fit)},'fit_category_view':{'path':str(cat)}}}
    code="""import json,sys
from gx1.audit import native_m5_price_path_research_extension_v1 as x
p=json.loads(sys.argv[1]);state=x._ae_guard(p)
for key in ('fit_flat_view','fit_category_view'):
 with open(p['inputs'][key]['path'],'rb') as f:assert f.read()
assert state['denied_attempts']==0
try:open('/tmp/FUTURE_TARGETS.npz','rb')
except PermissionError:pass
else:raise AssertionError('target payload reached IO')
assert state['denied_attempts']==1
print('PAST_ONLY_GUARD_PASS')
"""
    result=subprocess.run([sys.executable,'-c',code,json.dumps(p)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert 'PAST_ONLY_GUARD_PASS'in result.stdout


def test_private_array_artifact_rejects_pickle_objects(tmp_path,monkeypatch):
    monkeypatch.setattr(x.matched,'publish_outputs',lambda root,report:report)
    with pytest.raises(ValueError,match='PRIVATE_ARRAY_TYPES'):
        x._publish(tmp_path,{'private_arrays':{'EPISODE_CONTEXT':{'x':np.array([{}],object)}}})


def test_worker_projection_withholds_extra_payloads_but_preserves_authority_plan():
    from types import SimpleNamespace
    module=SimpleNamespace(AE_INPUTS={'fit_flat_view'},PROBE_INPUTS={'fit_flat_view','fit_population_certificate'})
    plan={'kind':'past_autoencoder','role':'probe','inputs':{'fit_flat_view':{'path':'/fit.npy'},
        'future_target':{'path':'/Y.npz'},'features_parent_result':{'path':'/parent.json'}}}
    projected=x.worker_plan(plan,module)
    assert set(projected['inputs'])=={'fit_flat_view'} and 'future_target'in plan['inputs']
    assert projected is not plan
    plan['kind']='survival_tcn';assert x.worker_plan(plan,module)is plan
    plan['kind']='frozen_probe'
    with pytest.raises(ValueError,match='WORKER_REQUIRED_INPUTS'):x.worker_plan(plan,module)


def test_non_neural_role_cannot_borrow_training_even_with_open_flags(monkeypatch):
    p,b,policy,_=gate(monkeypatch,'episode','readout')
    p['training_authorized']=True;policy['training_enabled']=policy['native_training_enabled']=True
    policy['s']['training_authorized']=True
    with pytest.raises(ValueError,match='ROLE_TRAINING_AUTHORITY'):x.validate_gate(policy,p,b,admitted=True)


def test_completed_parent_requires_its_exact_plan_in_both_physical_receipts(tmp_path,monkeypatch):
    def ref(name):return {'path':'/home/andre2/'+name+'.json','sha256':'a'*64}
    t,r,p,c,fr,fm=[ref(v)for v in ('terminal','result','plan','claim','receipt','manifest')]
    owner={'source.py':'b'*64};plan={'stage':'s','source_owners':owner}
    report={'plan':p,'claim':c};terminal={'plan':p,'claim':c}
    gate={'plan':p,'claim':c,'result':r,'training_authorized':False,'relaunch_authorized':False,'TEST_authorized':False}
    policy=tmp_path/'policy.json';policy.write_text(json.dumps({'s':gate}))
    values={t['path']:terminal,p['path']:plan,c['path']:{'plan':p},fr['path']:{'plan':ref('wrong')},
        fm['path']:{'plan':p,'files':[p,c]},str(x.BASE_QUALIFICATION):{'source_owners':owner}}
    monkeypatch.setattr(x.matched,'_complete',lambda name:(t,r,report,{'receipt':fr,'manifest':fm}))
    monkeypatch.setattr(x.base,'read',lambda binding:values[binding['path']])
    monkeypatch.setattr(x.base,'ref',lambda path:{'path':str(path),'sha256':'a'*64})
    monkeypatch.setattr(x.base,'POLICY',policy)
    with pytest.raises(ValueError,match='PARENT_PLAN_BOUND_FINAL'):x.closed('parent')
    values[fr['path']]['plan']=p
    assert x.closed('parent')[1]==report
    values[c['path']]['plan']=ref('other')
    with pytest.raises(ValueError,match='PARENT_PLAN_CLAIM_AUTHORITY'):x.closed('parent')
