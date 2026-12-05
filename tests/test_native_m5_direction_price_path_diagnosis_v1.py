"""Worker protocol only: synthetic temporary arrays, no real payload/model/job."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

from gx1.audit import native_m5_direction_price_path_diagnosis_v1 as w


def ref(path):
    return {'path':str(path),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def arrays_fixture(tmp_path):
    inputs={};headers={};inventory={}
    for key in w.PAYLOADS:
        score=key in ('prediction_score','score_targets','score_state')
        start=int(np.datetime64('2022-01-01' if score else '2021-01-01','ns').astype(np.int64))
        issue=start+np.arange(5,dtype=np.int64)*300_000_000_000
        a={'issue_ns':issue,'source_rows':np.arange(5,dtype=np.int64)+100}
        if key.startswith('prediction_'):
            a.update(m5_low_adverse_mean_atr=np.ones((5,7),np.float32),m5_low_adverse_prediction_valid=np.ones((5,7),bool))
        elif key.endswith('_targets'):
            y=np.ones((5,7),np.float64);mask=np.ones((5,7),bool);y[0,0]=np.nan;mask[0,0]=False
            available=np.repeat((issue+300_000_000_000)[:,None],7,axis=1);available[0,0]=-1
            a.update(target_atr=y,target_mask=mask,target_available_ns=available)
        else:
            a.update(target_start_ns=np.repeat(issue[:,None],5,axis=1),validity_ns=np.repeat((issue+300_000_000_000)[:,None],5,axis=1))
            a.update({k:np.ones((5,5),bool) for k in ('mature','activity_known','activity','side_known','side_up')})
        path=tmp_path/(key+'.npz');np.savez_compressed(path,**a);inputs[key]=ref(path)
        headers[key]=w.targets._headers(a);inventory[key]=list(a)
    stats=tmp_path/'STATS.json';stats.write_text('{}');inputs['fit_statistics']=ref(stats)
    limits=dict.fromkeys(['model_constructions','NN_forwards','backward_calls','optimizer_constructions','optimizer_updates',
        'model_fits','calibration_fits','normalization_fits','target_statistics_fits','prior_fits','raw_feature_materializations',
        'TEST_rows','classifier_fits','HPO_trials','feature_gathers','checkpoint_loads','output_NPZ_writes'],0)
    limits.update(input_container_decodes=7,input_fields_decoded=40,file_SHA_bookends=0,
        prediction_archives_decoded=3,prediction_fields_decoded=12,target_archives_decoded=2,target_fields_decoded=10,
        state_archives_decoded=2,state_fields_decoded=18,prediction_row_visits=15,unique_target_state_rows=10,
        diagnosis_calls=3,population_reports_written=3,summary_reports_written=1)
    return {'inputs':inputs,'metadata':{'array_headers':headers,'archive_inventory':inventory,'descriptive_quantiles':[0.,.5,.9,.95,.99,1.]},'limits':limits}


def test_decode_once_preserves_F32_F64_unknown_and_never_hashes_file(monkeypatch,tmp_path):
    p=arrays_fixture(tmp_path)
    def forbidden(*_):raise AssertionError('decode must not duplicate file-hash bookends')
    monkeypatch.setattr(w.base,'ref',forbidden)
    a=w.decode_once(p,'fit_targets');b=w.decode_once(p,'prediction_pass1')
    assert a['target_atr'].dtype==np.float64 and np.isnan(a['target_atr'][0,0])
    assert a['target_available_ns'][0,0]==-1 and b['m5_low_adverse_mean_atr'].dtype==np.float32
    assert all(not v.flags.writeable for v in list(a.values())+list(b.values()))


@pytest.mark.parametrize('change',['inventory','dtype','shape','hash'])
def test_decode_rejects_unauthenticated_headers(tmp_path,change):
    p=arrays_fixture(tmp_path);h=p['metadata']['array_headers']['prediction_pass1']['m5_low_adverse_mean_atr']
    if change=='inventory':p['metadata']['archive_inventory']['prediction_pass1'].append('unbound')
    elif change=='dtype':h['dtype']='<f8'
    elif change=='shape':h['shape']=[4,7]
    else:h['sha256']='0'*64
    with pytest.raises(RuntimeError):w.decode_once(p,'prediction_pass1')


def test_three_reports_reuse_identical_FIT_target_and_state_objects(monkeypatch,tmp_path):
    p=arrays_fixture(tmp_path);root=tmp_path/'out';root.mkdir();calls=[]
    name='gx1.audit.native_m5_direction_price_path_diagnosis_metrics_v1';module=ModuleType(name)
    def diagnose(pred,target,stats,**kw):
        assert not pred['m5_low_adverse_mean_atr'].flags.writeable
        assert kw['design']['reference']==w.DESIGN and len(kw['expected_months'])==12
        calls.append((id(target),id(kw['native_state']),len(pred['issue_ns'])))
        return {'schema_version':'synthetic_only','pooled':{},'per_UTC_month':{}}
    module.diagnose=diagnose;monkeypatch.setitem(sys.modules,name,module)
    original=w.read_json;monkeypatch.setattr(w,'read_json',lambda r:{} if r==w.DESIGN else original(r))
    result=w.analyze(p,{'path':'/synthetic/PLAN.json','sha256':'a'*64},root,dict.fromkeys(p['limits'],0))
    assert calls[0][:2]==calls[1][:2] and calls[1][0]!=calls[2][0]
    assert result['counts']==p['limits'] and set(result['reports'])==set(w.POPULATIONS)
    assert {f.suffix for f in root.iterdir()}=={'.json'}


def gate_fixture(monkeypatch,admitted):
    binding={'path':'/synthetic/PLAN.json','sha256':'a'*64};q={'path':'/synthetic/Q.json','sha256':'b'*64}
    owners={w.SELF:'c'*64};plan={'stage':w.NAME.lower(),'source_owners':owners,'inputs':{'design':w.DESIGN,'scope':w.SCOPE}}
    auth={'qualified_one_use_CPU_saved_output_diagnosis_authorized':True,'source_and_JSON_audit_authorized':True,
        **dict.fromkeys(('training_authorized','TEST_authorized','model_or_optimizer_construction_authorized',
          'NN_forward_backward_update_authorized','new_fit_calibration_or_target_statistics_fit_authorized',
          'new_threshold_cohort_feature_TF_or_checkpoint_selection_authorized'),False)}
    source={'receipt':{'path':'/synthetic/SOURCE_RECEIPT.json','sha256':'d'*64},'manifest':{'path':'/synthetic/SOURCE_MANIFEST.json','sha256':'e'*64}}
    gate={'status':'ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED','execution_authorized':admitted,
        'plan':binding,'training_authorized':False,'relaunch_authorized':False,'TEST_authorized':False,
        'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted),
        'source_qualification':q,'SOURCE_backup_verified':True,'SOURCE_backup':source}
    node={'design':w.DESIGN,'scope_authorization':w.SCOPE,'training_authorized':False,'TEST_authorized':False,
        'source_qualification':{w.SCHEMA:q},'jobs':{'diagnostic':{'stage':plan['stage'],'plan':binding}}}
    work={w.NODE:node,'active_stage':plan['stage'],'active_plan':binding,'prepared_plan':None}
    policy={**dict.fromkeys(w.base.CLOSED_FLAGS,False),plan['stage']:gate,'current_work':{w.WORK:work}}
    files=[binding,q,w.DESIGN,w.SCOPE,{'path':str(w.base.REPO/w.SELF),'sha256':owners[w.SELF]}]
    docs={w.SCOPE['path']:auth,q['path']:{'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_owner_scopes':{w.SCHEMA:owners}},
        source['receipt']['path']:{'label':'SOURCE','plan':binding,'manifest_sha256':source['manifest']['sha256'],
            'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True,'members_verified':len(files)},
        source['manifest']['path']:{'plan':binding,'files':files}}
    monkeypatch.setattr(w,'read_json',lambda r:docs[r['path']])
    return policy,plan,binding,docs


@pytest.mark.parametrize('admitted',[False,True])
def test_exact_diagnostic_gate_only_grants_execution(monkeypatch,admitted):
    p,plan,binding,_=gate_fixture(monkeypatch,admitted);w.validate_gate(p,plan,binding,admitted=admitted)


@pytest.mark.parametrize('change',['global','scopefit','job','qscope','counterbool','training','physical','member'])
def test_bad_scope_or_backup_denies_analysis(monkeypatch,change):
    p,plan,binding,docs=gate_fixture(monkeypatch,True);g=p[plan['stage']];n=p['current_work'][w.WORK][w.NODE]
    if change=='global':p[w.base.CLOSED_FLAGS[0]]=True
    elif change=='scopefit':docs[w.SCOPE['path']]['new_fit_calibration_or_target_statistics_fit_authorized']=True
    elif change=='job':n['jobs']['diagnostic']['plan']={}
    elif change=='qscope':docs[g['source_qualification']['path']]['source_owner_scopes']={}
    elif change=='counterbool':g['remaining_invocations']=True
    elif change=='training':g['training_authorized']=True
    elif change=='physical':docs[g['SOURCE_backup']['receipt']['path']]['independent_member_readback']=False
    else:docs[g['SOURCE_backup']['manifest']['path']]['files'].pop()
    with pytest.raises(RuntimeError):w.validate_gate(p,plan,binding,admitted=True)


def test_binary_guard_counts_reads_and_rejects_model_output_or_writes(monkeypatch):
    callbacks=[];monkeypatch.setattr(w.sys,'addaudithook',callbacks.append)
    plan={'inputs':{k:{'path':'/synthetic/'+k+'.npz'} for k in w.PAYLOADS}}
    state=w.payload_guard(plan);hook=callbacks[0]
    for _ in range(3):
        for v in plan['inputs'].values():hook('open',(v['path'],'r',0))
    assert state['NPZ_open_calls']==21 and all(n==3 for n in state['open_calls_by_path'].values())
    for path,mode,flags in [('/unbound/model.pt','r',0),('/unbound/out.npz','w',0),(plan['inputs'][w.PAYLOADS[0]]['path'],'w',0)]:
        with pytest.raises(PermissionError):hook('open',(path,mode,flags))
    assert state['denied_attempts']==3


def test_metadata_and_actual_model_api_denials_require_no_model(monkeypatch):
    import torch
    for metadata in (True,False):
        with w.forbid_model_work(metadata=metadata):
            for call in (lambda:torch.load('/forbidden.pt'),lambda:torch.nn.Module(),lambda:torch.optim.Optimizer([],{}),lambda:torch.cuda._lazy_init()):
                with pytest.raises(RuntimeError):call()
            if metadata:
                with pytest.raises(RuntimeError):np.load('/forbidden.npy')
    assert not torch.cuda.is_initialized()


def test_preflight_returns_before_claim_or_decode(monkeypatch):
    monkeypatch.setattr(w,'_DIRECTION_FIREWALL',{'denied_attempts':0})
    monkeypatch.setattr(w,'execution_proof',lambda:{'synthetic':True})
    monkeypatch.setattr(w,'inspect',lambda *a,**k:({}, {'path':'/synthetic/plan'}, {}, {'denied_attempts':0}))
    def forbidden(*a,**k):raise AssertionError('preflight decode or publication')
    monkeypatch.setattr(w,'analyze',forbidden);monkeypatch.setattr(w.base,'publish_json',forbidden)
    assert w.run('/synthetic/plan','a'*64,preflight=True)['status']=='PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL'


def test_entry_named_firewall_precedes_numpy_and_worker_imports():
    tree=ast.parse(Path(w.__file__).read_text());nodes=list(tree.body)
    firewall=next(i for i,n in enumerate(nodes) if isinstance(n,ast.If) and isinstance(n.test,ast.Compare))
    numpy=next(i for i,n in enumerate(nodes) if isinstance(n,ast.Import) and any(a.name=='numpy' for a in n.names))
    assert firewall<numpy
    with pytest.raises(RuntimeError,match='JSON_ONLY_METADATA'):w.read_json({'path':'/forbidden/input.npz','sha256':'a'*64})
