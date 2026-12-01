"""Focused CPU metadata/lifecycle checks; no real model, CUDA or payload runs."""
import copy,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from gx1.audit import native_frozen_pool_qualification_v1 as q

def publish(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(value if type(value)is bytes else(json.dumps(value,sort_keys=True)+'\n').encode())
    return q.ref(path)

@pytest.mark.parametrize('kind',['cpu_review','native_parity'])
def test_exact_limits_zero_training_and_no_bool_counters(kind):
    v=q.limits(kind)
    assert all(type(x)is int and x>=0 for x in v.values())
    assert all(v[k]==0 for k in ('optimizer_steps','backward_calls','checkpoint_writes','calibration_fits','normalization_fits','prior_fits','TEST_rows','GC_rows','M1_rows'))
    assert v['target_archive_loads']==2 and v['truth_fields_decoded']==28 and v['logit_archive_loads']==4
    assert v['TRAIN_context_rows']==354550 and v['development_VAL_context_rows']==34934
    if kind=='cpu_review':
        assert v['model_constructions']==v['optimizer_constructions']==v['checkpoint_loads']==v['neural_forwards']==v['feature_cache_payload_loads']==v['feature_packet_gathers']==0
        assert v['review_calls']==2 and v['OOF_count_calls']==1
    else:
        assert v['model_constructions']==v['optimizer_constructions']==v['checkpoint_loads']==v['model_restores']==2
        assert v['neural_forwards']==v['backbone_forwards']==v['readout_forwards']==20
        assert v['TRAIN_forward_rows']==1004 and v['development_VAL_forward_rows']==760
        assert v['feature_cache_payload_loads']==1 and v['feature_packet_gathers']==10
        assert v['review_calls']==v['OOF_count_calls']==0

@pytest.mark.parametrize('kind',['cpu_review','native_parity'])
@pytest.mark.parametrize('admitted',[False,True])
def test_gate_is_exact_evaluation_only(kind,admitted):
    g=q.gate_plan({'path':'/synthetic/p.json','sha256':'a'*64},kind,admitted)
    assert g['kind']==kind and g['execution_authorized']is admitted and g['evaluation_authorized']is admitted
    assert type(g['remaining_invocations'])is int and g['remaining_invocations']==int(admitted)
    assert all(g[k]is False for k in ('training_authorized','optimizer_authorized','main_fit_authorized','calibration_fit_authorized','test_authorized','spending_authorized','relaunch_allowed'))

@pytest.mark.parametrize('value',[0,1,None,'true'])
def test_untyped_admission_rejected(value):
    with pytest.raises(ValueError):q.gate_plan({},'cpu_review',value)

@pytest.mark.parametrize('value',[None,True,'other'])
def test_unknown_kind_rejected(value):
    with pytest.raises(ValueError):q.limits(value)

def test_actual_past_metadata_build_is_payload_free_and_plan_is_compact(monkeypatch):
    d=q.read(q.DESIGN);base=q.read(d['inputs']['candidate_source_plan'])
    monkeypatch.setattr(q,'source_qualification',lambda binding:(d,{'source_owners':{}}))
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('metadata decoded NPZ'))
    p=q.build_plan(base['metadata']['runtime'],{'path':'/synthetic/q.json','sha256':'a'*64},'cpu_review')
    assert p['target_contract']==d['target_contract'] and p['kind']=='cpu_review'
    assert set(p['producers'])=={'candidate','control'}
    for name,values in p['producers'].items():
        assert set(('envelope','producer_plan','original_plan','generic_receipt','campaign_state','checkpoint'))<=set(values)
        assert p['inputs'][name+'_checkpoint']==values['checkpoint']
    assert 'physical_metadata'not in p and 'trajectory'not in p['metadata']
    assert 'logical_original_batch_ids'not in json.dumps(p)
    assert len(json.dumps(p))<100000
    assert p['limits']==q.limits('cpu_review')
    assert p['native_forward_protocols']==d['native_forward_protocols']=={'TRAIN':{'grouped':True,'equal_tf':True},'VAL':{'grouped':True,'equal_tf':False}}

def test_actual_six_owner_source_bridge_is_minimal():
    b=q.operational_source_bridge()
    assert b['guards']['old_routes_preserved']is True
    assert len(b['metrics'])==2 and all(x['old_bytes_prefix_exact']is True for x in b['metrics'].values())
    assert b['atomic_put']['only_put_AST_changed']is True

@pytest.fixture
def source_fixture(tmp_path,monkeypatch):
    repo=tmp_path/'repo';e=tmp_path/'e';repo.mkdir();monkeypatch.setattr(q,'REPO',repo);monkeypatch.setattr(q,'E',e)
    changed=q.GUARDS|q.METRICS|{'scripts/gx1_native_ta_campaign_ops.py'}
    names=set(changed)|{'gx1/audit/old_%03d.py'%i for i in range(182-len(changed))}
    owners={};before={}
    for name in sorted(names|q.NEW_OWNERS):
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# '+name+'\n');owners[name]=q.ref(p)['sha256']
        if name in changed:before[name]=publish(e/'SOURCE_BEFORE'/name,p.read_bytes())
    prior=publish(e/'prior.json',{'source_owners':{n:owners[n]for n in names}})
    design=publish(e/'design.json',{'previous_source_qualification':prior,'before_source':before})
    monkeypatch.setattr(q,'DESIGN',design);bridge={'synthetic_minimal_bridge':True};monkeypatch.setattr(q,'operational_source_bridge',lambda:bridge)
    receipt=publish(e/'tests.json',{'actual_fixture':True})
    value={'schema_version':q.SOURCE_SCHEMA,'status':'PASS_SOURCE_ONLY','source_design':design,'previous_source_qualification':prior,
        'source_owners':owners,'operational_source_bridge':bridge,'focused_tests':{'passed':1,'failed':0,'exit_code':0,'receipts':[receipt]}}
    return SimpleNamespace(value=value,publish=lambda:publish(e/'SOURCE_QUALIFICATION.json',value))

def test_source_exact_182_plus_8_inventory(source_fixture):
    x=source_fixture;assert len(q.source_qualification(x.publish())[1]['source_owners'])==190

@pytest.mark.parametrize('fault',['missing_new_test','changed_old','extra_owner','wrong_bridge','bool_passed','bad_receipt','wrong_schema'])
def test_source_qualification_rejects_unqualified_change(source_fixture,fault):
    x=source_fixture
    if fault=='missing_new_test':x.value['source_owners'].pop('tests/test_native_frozen_pool_qualification_v1.py')
    elif fault=='changed_old':x.value['source_owners']['gx1/audit/old_000.py']='0'*64
    elif fault=='extra_owner':x.value['source_owners']['gx1/unqualified.py']='0'*64
    elif fault=='wrong_bridge':x.value['operational_source_bridge']={}
    elif fault=='bool_passed':x.value['focused_tests']['passed']=True
    elif fault=='bad_receipt':x.value['focused_tests']['receipts'][0]['sha256']='0'*64
    else:x.value['schema_version']='wrong'
    with pytest.raises(ValueError):q.source_qualification(x.publish())

def inspect_fixture(tmp_path,monkeypatch,kind='cpu_review',admitted=False):
    repo=tmp_path/'repo';e=tmp_path/'E';runs=tmp_path/'runs';repo.mkdir();e.mkdir();runs.mkdir()
    monkeypatch.chdir(repo)
    inputs={k:publish(tmp_path/'payloads'/(k+'.npz'),b'synthetic fixture bytes; never decoded')for k in('TRAIN_logits','old_TRAIN_logits','VAL_logits','old_VAL_logits','target_arrays','development_VAL_targets')}
    monkeypatch.setattr(q,'REPO',repo);monkeypatch.setattr(q,'E',e);monkeypatch.setattr(q,'RUNS',runs);monkeypatch.setattr(q.o,'POLICY',repo/'NEXT_RUN_POLICY.json')
    name=q.KINDS[kind];path=repo/'configs/research'/(name+'.json')
    plan={'kind':kind,'run_id':name,'stage':name.lower(),'output_root':str(runs/name),'metadata':{'runtime':{}},'source_commit':'HEAD',
        'source_qualification':{'path':'/synthetic/q.json','sha256':'b'*64},'source_owners':{},'inputs':inputs,'metadata_input_roles':[],'payload_stat':{},
        'native_forward_protocols':{'TRAIN':{'grouped':True,'equal_tf':True},'VAL':{'grouped':True,'equal_tf':False}},
        'limits':q.limits(kind),'execution':{'internal_seconds':5}}
    binding=publish(path,plan)
    monkeypatch.setattr(q,'build_plan',lambda *a:copy.deepcopy(plan))
    monkeypatch.setattr(q.subprocess,'check_output',lambda args,**kw:'work/gx1-current'if'--show-current'in args else'HEAD')
    monkeypatch.setattr(q.core,'collect_future_cuda_runtime_metadata',lambda:{'live':True})
    monkeypatch.setattr(q.core,'future_cuda_runtime_matches',lambda before,after:None)
    proof={'status':'PASS_ACTUAL_BUILDER_METADATA_ONLY','kind':kind,'plan_sha256':binding['sha256'],
        'forbidden_attempt_counts':dict.fromkeys(q.ZERO_TRAPS,0),'plan_published':False,'ROOT_created':False,'CLAIM_created':False}
    pref=publish(e/('ACTUAL_METADATA_PROOF_'+kind+'.json'),proof);gate=q.gate_plan(binding,kind,admitted);gate['actual_metadata_proof']=pref
    policy={k:False for k in q.GLOBAL_FLAGS};policy.update(current_work={'active_stage':e.name.lower(),'current_research_id':e.name.lower()})
    policy[plan['stage']]=gate
    if admitted:
        logs={k:publish(e/(k+'.log'),b'synthetic\n')for k in ('hardware_guard_log','stdio_log','launch_log')}
        raw={'status':'PREFLIGHT_NATIVE_FROZEN_POOL_QUALIFICATION_METADATA_ONLY','kind':kind,'plan':binding,
            'models':0,'optimizers':0,'payloads_decoded':0,'calibration_fits':0,'CUDA_initialized':False,'CLAIM_created':False}
        gate['preflight']=publish(e/'preflight.json',{'status':'PASS_METADATA_ONLY','canonical_outer_exit0':True,'preflight':raw,
            'hardware':{'accepted':True,'stop_or_fatal':False,'child_exit_code':0},**logs})
        gate['source_backup']=publish(e/'backup.json',{'label':'SOURCE','run_id':name})
        monkeypatch.setattr(q.cold,'require_backup',lambda *a: {'label':'SOURCE','run_id':name})
    def commit(snapshot=admitted):
        publish(q.o.POLICY,policy)
        if snapshot:publish(e/(name+'_ADMITTED_POLICY.json'),Path(q.o.POLICY).read_bytes())
    commit()
    return SimpleNamespace(plan=plan,binding=binding,policy=policy,gate=gate,proof=proof,commit=commit,
        run=lambda:q.inspect(plan_path=binding['path'],plan_sha256=binding['sha256'],admitted=admitted),e=e,runs=runs,name=name)

@pytest.mark.parametrize('kind',['cpu_review','native_parity'])
@pytest.mark.parametrize('admitted',[False,True])
def test_exact_metadata_inspect_and_distinct_path_snapshot(tmp_path,monkeypatch,kind,admitted):
    x=inspect_fixture(tmp_path,monkeypatch,kind,admitted);got=x.run()
    assert got['plan']==x.binding and got['preflight']is(not admitted)and got['role']=='evaluation'
    assert not(x.runs/x.name).exists()
    if admitted:assert str(x.e/(x.name+'_ADMITTED_POLICY.json'))!=str(q.o.POLICY)

@pytest.mark.parametrize('fault',['global_flag','other_route','bool_remaining','proof_plan','proof_trap','proof_ROOT','snapshot','no_preflight','HEAD'])
def test_inspect_rejects_before_root_or_payload(tmp_path,monkeypatch,fault):
    x=inspect_fixture(tmp_path,monkeypatch,admitted=True)
    if fault=='global_flag':x.policy[q.GLOBAL_FLAGS[0]]=True
    elif fault=='other_route':x.policy['native_unqualified']={'execution_authorized':True,'remaining_invocations':1}
    elif fault=='bool_remaining':x.gate['remaining_invocations']=True
    elif fault.startswith('proof_'):
        if fault=='proof_plan':x.proof['plan_sha256']='0'*64
        elif fault=='proof_trap':x.proof['forbidden_attempt_counts']['NPZ_payload_decodes']=1
        else:x.proof['ROOT_created']=True
        x.gate['actual_metadata_proof']=publish(x.e/('ACTUAL_METADATA_PROOF_cpu_review.json'),x.proof)
    elif fault=='no_preflight':x.gate['preflight']=publish(x.e/'bad_pre.json',{})
    elif fault=='HEAD':monkeypatch.setattr(q.subprocess,'check_output',lambda args,**kw:'work/gx1-current'if'--show-current'in args else'OTHER')
    x.commit()
    if fault=='snapshot':(x.e/(x.name+'_ADMITTED_POLICY.json')).write_bytes(b'changed\n')
    with pytest.raises((ValueError,KeyError)):x.run()
    assert not(x.runs/x.name).exists()

def test_preflight_refuses_existing_output(tmp_path,monkeypatch):
    x=inspect_fixture(tmp_path,monkeypatch);(x.runs/x.name).mkdir()
    with pytest.raises(ValueError,match='FRESH_CANONICAL'):x.run()

@pytest.mark.parametrize('fault',[None,'helper_failure','forbidden_step','bad_bookend','counts'])
def test_lifecycle_preserves_exact_result_terminal_and_failure_evidence(tmp_path,monkeypatch,fault):
    import torch
    from gx1.contracts import gx1_capped_execution_v1 as guard
    from gx1.audit import native_frozen_pool_reporting_v1 as reporting
    x=inspect_fixture(tmp_path,monkeypatch,admitted=True)
    observed={'plan':x.binding,'plan_value':x.plan,'output_root':x.plan['output_root'],'policy':q.ref(q.o.POLICY),'live_runtime':{'live':True}}
    monkeypatch.setattr(q,'inspect',lambda **kw:observed)
    monkeypatch.setattr(guard,'require_native_frozen_pool_qualification_execution',lambda **kw:{'kind':'cpu_review'})
    monkeypatch.setattr(q.o,'development_publish',lambda root,name,value:publish(Path(root)/name,value))
    monkeypatch.setattr(q.core,'future_cpu_process_identity',lambda:{'synthetic_process':True})
    monkeypatch.setattr(q.sys,'addaudithook',lambda hook:None)
    monkeypatch.setattr(q.signal,'setitimer',lambda *a:None)
    monkeypatch.setattr(q,'install_native_m5_direction_io_firewall',lambda:{'denied_attempts':0})
    monkeypatch.setattr(q.core.common,'firewall_state',lambda:{'denied_attempts':0})
    checks=dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'),True)
    if fault=='bad_bookend':checks['sources']=False
    monkeypatch.setattr(q.campaign,'bookends',lambda *a:(checks,{}))
    def review(plan,root,counts):
        if fault=='helper_failure':raise RuntimeError('ACTUAL_HELPER_FAILURE')
        if fault=='forbidden_step':torch.optim.AdamW.step(None)
        counts.update(q.limits('cpu_review'))
        if fault=='counts':counts['neural_forwards']=True
        return {'report':publish(Path(root)/'SYNTHETIC_REPORT.json',{'synthetic_only':True})}
    monkeypatch.setattr(reporting,'review',review)
    if fault is None:q.run(x.binding['path'],x.binding['sha256'])
    else:
        with pytest.raises(RuntimeError):q.run(x.binding['path'],x.binding['sha256'])
    root=x.runs/x.name;result=q.read(q.ref(root/'RESULT.json'));terminal=q.read(q.ref(root/'TERMINAL.json'))
    assert terminal['result']==q.ref(root/'RESULT.json')and terminal['remaining_invocations']==0 and terminal['relaunch_allowed']is False
    assert result['kind']=='cpu_review'and result['test_data_used']is False
    if fault is None:assert result['status']=='COMPLETE_NATIVE_FROZEN_POOL_QUALIFICATION'and terminal['exit_code']==0 and result['error']is None
    else:
        assert result['status']=='FAILED_CONSUMED'and terminal['exit_code']==1 and result['error']
        if fault=='forbidden_step':assert result['forbidden_attempts']=={'optimizer_step':1}
        if fault=='helper_failure':assert'ACTUAL_HELPER_FAILURE'in result['error']

def test_original_plan_uses_its_own_FINAL_and_preserved_interrupted_gate(monkeypatch):
    d=q.read(q.DESIGN);policy=q.read(q.ref(q.o.POLICY));real=q.cold.require_backup;calls=[]
    def observed(binding,required,owners):
        calls.append((binding,required,owners))
        return real(binding,required,owners)
    monkeypatch.setattr(q.cold,'require_backup',observed)
    for name,key in [('control','old_checkpoint_envelope'),('candidate','base_checkpoint_envelope')]:
        refs,_=q._producer(d['inputs'][key],d['inputs'][name+'_source_plan'],policy)
        original=q.read(refs['original_plan']);gate=policy[original['stage']]
        assert gate['status']=='CLOSED_CONSUMED_FAILED_INTERRUPTED'
        assert refs['original_physical_FINAL']==gate['final_backup']
        separate=[x for x in calls if x[0]==refs['original_physical_FINAL']]
        assert separate and separate[-1][1]==[refs['original_plan']]and separate[-1][2]==original['source_owners']
        resumed=[x for x in calls if x[0]==refs['physical_FINAL']][-1]
        assert refs['original_plan']not in resumed[1]and refs['original_physical_FINAL']not in resumed[1]and refs['physical_FINAL']not in resumed[1]

@pytest.mark.parametrize('name,key',[('control','old_checkpoint_envelope'),('candidate','base_checkpoint_envelope')])
def test_missing_original_FINAL_coverage_is_not_waived(monkeypatch,name,key):
    d=q.read(q.DESIGN);policy=q.read(q.ref(q.o.POLICY));env=q.read(d['inputs'][key])
    original=q.read(env['original_plan']);binding=policy[original['stage']]['final_backup'];real=q.cold.require_backup
    def absent(b,required,owners):
        if b==binding:raise ValueError('MISSING_ORIGINAL_PLAN_IN_FINAL')
        return real(b,required,owners)
    monkeypatch.setattr(q.cold,'require_backup',absent)
    with pytest.raises(ValueError,match='MISSING_ORIGINAL_PLAN_IN_FINAL'):
        q._producer(d['inputs'][key],d['inputs'][name+'_source_plan'],policy)
