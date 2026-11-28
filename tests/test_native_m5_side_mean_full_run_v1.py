"""Metadata negatives and lifecycle fakes; no arrays, models or CUDA work."""
import copy,json,sys
from pathlib import Path
import pytest
from gx1.audit import native_future_state_m5_side_mean_full_run_v1 as r


def binding(name='proof'):
    return {'path':'/tmp/'+name+'.json','sha256':'a'*64}


def test_execution_identity_full_counts_and_checkpoint_coverage():
    d=r.read(r.DESIGN)
    assert d['experiment_id']==r.NAME and d['stage']==r.STAGE and d['plan']['canonical_plan_path']==str(r.PLAN)
    assert d['plan']['flag']==r.FLAG and d['plan']['execution_profile']==r.PROFILE and d['plan']['admitted_policy_snapshot_path']==str(r.SNAP)
    c=r.operation_limits();assert len(c)==25 and c['optimizer_steps']==c['observer_records']==3694
    assert c['model_forwards']==c['backbone_forwards']==c['readout_forwards']==5079 and c['scoring_forwards']==1385
    assert c['checkpoint_writes']==c['checkpoint_prepublication_loads']==c['checkpoint_readbacks']==c['checkpoint_receipt_writes']==17
    assert c['checkpoint_loads']==c['model_restores']==c['CONTROL_VAL_TEST_rows']==0
    assert len(r.CHECKPOINT_NAMES)==len(r.CHECKPOINT_CURSORS)==17 and r.CHECKPOINT_CURSORS[-2:]==[3694,3694]
    assert r.CHECKPOINT_NAMES[-2:]==['PRE_EVAL3694.pt','FINAL3694.pt']
    assert d['execution']['outer_seconds']==12000 and d['execution']['internal_seconds']==11970


@pytest.mark.parametrize('admitted',[False,True])
def test_typed_main_gate_and_flags(admitted):
    refs={'known_by_use_data_clearance':binding(),'source_qualification':binding('q')};g=r.gate(binding('plan'),admitted,**refs)
    assert r.require_gate(g,binding('plan'),admitted,**refs)==g and g['main_fit_authorized']is admitted
    for key,value in [('remaining_invocations',admitted),('optimizer_authorized',int(admitted)),('main_fit_authorized',int(admitted)),('relaunch_allowed',True),('lane','technical_tail')]:
        bad=copy.deepcopy(g);bad[key]=value
        with pytest.raises(ValueError,match='TYPED_GATE'):r.require_gate(bad,binding('plan'),admitted,**refs)
    flags=copy.deepcopy(r.read(r.DESIGN)['lifecycle']['admitted_global_flags'if admitted else'prepared_global_flags']);r.validate_flags(flags,admitted)
    flags['full_val_allowed']=True
    with pytest.raises(ValueError,match='EXACT_MODE_TRAINING_AUTHORITY'):r.validate_flags(flags,admitted)


def test_missing_clearance_fails_before_any_metadata_or_output(monkeypatch,tmp_path):
    calls=[];monkeypatch.setattr(r,'read',lambda *a:calls.append(a));monkeypatch.setattr(r,'ROOT',tmp_path/'absent')
    with pytest.raises(ValueError,match='DATA_CLEARANCE_REQUIRED'):r.build_plan({})
    assert calls==[] and not r.ROOT.exists()


@pytest.mark.parametrize('field,value',[('status','UNKNOWN'),('known_by_use_qualified',1),('known_by_use_qualified',False),('data_scope_waiver_granted',True),('physical_input_identity',{'other':True}),('source_snapshot',{'other':True})])
def test_actual_clearance_rejects_unknown_waiver_or_other_inputs(monkeypatch,field,value):
    proof={'status':'PASS','known_by_use_qualified':True,'data_scope_waiver_granted':False,'physical_input_identity':{'physical':True},'source_snapshot':{'source':True}};proof[field]=value;monkeypatch.setattr(r,'read',lambda x:proof)
    with pytest.raises(ValueError,match='DATA_CLEARANCE_NOT_WAIVER'):r.require_data_clearance(binding(),{'physical':True},{'source':True})


def test_clearance_requires_exact_json_reference(monkeypatch):
    proof={'status':'PASS','known_by_use_qualified':True,'data_scope_waiver_granted':False,'physical_input_identity':{},'source_snapshot':{}};seen=[];monkeypatch.setattr(r,'read',lambda x:seen.append(x)or proof)
    assert r.require_data_clearance(binding(),{},{})==proof and seen==[binding()]
    for bad in [None,{'path':'/tmp/a.pt','sha256':'a'*64},{'path':'relative.json','sha256':'a'*64},{'path':'/tmp/a.json','sha256':'G'*64}]:
        with pytest.raises(ValueError,match='DATA_CLEARANCE_REQUIRED'):r.require_data_clearance(bad,{},{})


@pytest.fixture
def source_q(monkeypatch):
    d=r.read(r.DESIGN);original=d['source']['original_125_source_owners'];owners=copy.deepcopy(original);owners.update({n:'d'*64 for n in d['source']['new_paths']});changed=r.backend.SELF;owners[changed]='e'*64
    q={'status':'PASS_SOURCE_ONLY_NOT_MAIN_READY','design':r.DESIGN,'source_design':r.backend.DESIGN,'source_owners':owners,'original_125_source_owners':original,'qualified_source_overrides':{changed:{'before_sha256':original[changed],'after_sha256':owners[changed]}},'focused_tests':{'exit_code':0,'passed':1,'failed':0},'forbidden_attempt_counts':dict.fromkeys(r.FORBIDDEN_KEYS,0),'all6_flags_false':True,'no_new_plan_or_NATIVE_admission':True}
    def refs(path):
        if Path(path)==r.SOURCE_QUALIFICATION_PATH:return binding('q')
        return {'path':str(path),'sha256':owners[str(Path(path).relative_to(r.REPO))]}
    monkeypatch.setattr(r,'ref',refs);monkeypatch.setattr(r,'read',lambda b:q)
    return d,q


def test_source_q_requires_exact_current129_and_only_observed_overrides(source_q):
    d,q=source_q;ref,actual=r.source_qualification(d);assert ref==binding('q')and actual==q
    q['source_owners'][r.SELF]='f'*64
    assert r.source_qualification(d)[1]['source_owners'][r.SELF]=='f'*64
    q['qualified_source_overrides']={}
    with pytest.raises(ValueError,match='QUALIFIED_CURRENT129'):r.source_qualification(d)


@pytest.mark.parametrize('mutation',['extra_old_change','bad_trap','missing_trap','failed_test','false_scope'])
def test_source_q_rejects_unqualified_or_native_activity(source_q,mutation):
    d,q=source_q
    if mutation=='extra_old_change':
        key=next(k for k in d['source']['original_125_source_owners']if k not in d['source']['permitted_old_changes']);q['source_owners'][key]='f'*64;q['qualified_source_overrides'][key]={'before_sha256':d['source']['original_125_source_owners'][key],'after_sha256':'f'*64}
    elif mutation=='bad_trap':q['forbidden_attempt_counts']['Module_constructions']=1
    elif mutation=='missing_trap':q['forbidden_attempt_counts'].pop('PT_checkpoint_decodes')
    elif mutation=='failed_test':q['focused_tests']['failed']=1
    else:q['no_new_plan_or_NATIVE_admission']=False
    with pytest.raises(ValueError,match='QUALIFIED_CURRENT129'):r.source_qualification(d)


@pytest.fixture
def builder(monkeypatch):
    d=r.read(r.DESIGN);parent=r.read(d['basis']['own_full_INITIAL_plan']);clock=r.read(r.read(d['basis']['full_clock_seal'])['qualified_clock_plan'])['schedule'];owners=copy.deepcopy(d['source']['original_125_source_owners']);owners.update({n:'d'*64 for n in d['source']['new_paths']});v={'parent':parent,'source_owners':owners,'schedule':clock,'physical_metadata':parent['physical_metadata'],'model_contract':parent['model_contract'],'physical_input_identity':parent['physical_input_identity'],'initial_receipt':{'model_state_sha256':'fresh','rng_sha256':'rng'},'main_source_qualification':binding('q'),'known_by_use_data_clearance':binding(),'refs':{r.PREFIX+'design':r.DESIGN,r.PREFIX+'source_qualification':binding('q'),r.PREFIX+'known_by_use_data_clearance':binding()}}
    head='f'*40;runtime={'source_commit':head,'gpu':{'fake':True},'library_versions':{'fake':True}}
    monkeypatch.setattr(r,'final_metadata',lambda clearance:copy.deepcopy(v));monkeypatch.setattr(r,'ref',lambda path:{'path':str(path),'sha256':owners[str(Path(path).relative_to(r.REPO))]});monkeypatch.setattr(r.subprocess,'check_output',lambda args,**kw:head+'\n'if args[1]=='rev-parse'else b'frozen guards');monkeypatch.setattr(r.core,'future_cuda_require_runtime',lambda x:None);monkeypatch.setattr(r.train,'runtime_compatible',lambda *a:None);monkeypatch.setattr(r.guard,'native_v3_m5_side_mean_full_train_guard_source_bridge',lambda old,**kw:{'old':old,**kw},raising=False)
    return v,runtime


def test_builder_keeps_every_full_row_and_only_own_payloads(builder):
    v,runtime=builder;p=r.build_plan(runtime,known_by_use_data_clearance=binding())
    assert p['lane']=='main'and p['schema_version']==r.backend.SCHEMA and p['schedule']==v['schedule']and p['schedule']['rows']==354550
    assert p['schedule']['logical_batches']==3694 and p['schedule']['batch_rows']==96 and p['schedule']['drop_last']is False and p['schedule']['shuffle']is False
    assert p['ending_cursor']==3694 and p['starting_cursor']==0 and p['checkpoint_names']==r.CHECKPOINT_NAMES
    assert p['metadata']['trajectory']['lane']=='main'and p['metadata']['trajectory']['source_owners']==p['source_owners']and len(p['source_owners'])==129
    assert p['physical_metadata']['runtime']==runtime and p['initial_score']==r.read(r.DESIGN)['basis']['own_full_INITIAL_whole_score']
    assert p['known_by_use_data_clearance']==binding()and p['main_source_qualification']==binding('q')
    payloads={k:v for k,v in p['inputs'].items()if Path(v['path']).suffix in r.PAYLOAD_SUFFIXES};assert set(payloads)=={'feature_archive','target_arrays'}
    allowed=r.payload_allowlist(p,r.ROOT);assert len(allowed)==20 and str(r.ROOT/'PRE_EVAL3694.pt')in allowed and str(r.ROOT/'FINAL3694_LOGITS.npz')in allowed
    assert str(Path(r.read(r.DESIGN)['basis']['completed_tail002_checkpoint']['path']))not in allowed


def test_builder_rejects_runtime_head_or_source_drift(builder,monkeypatch):
    _,runtime=builder;bad=copy.deepcopy(runtime);bad['source_commit']='0'*40
    with pytest.raises(ValueError,match='FROZEN_HEAD_RUNTIME'):r.build_plan(bad,known_by_use_data_clearance=binding())
    original=r.ref
    monkeypatch.setattr(r,'ref',lambda path:{**original(path),'sha256':'0'*64})
    with pytest.raises(ValueError,match='CURRENT_SOURCE_HASHES'):r.build_plan(runtime,known_by_use_data_clearance=binding())


@pytest.mark.parametrize('argv_style',['canonical','reordered'])
def test_preflight_cli_only_metadata_no_claim(monkeypatch,tmp_path,capsys,argv_style):
    root=tmp_path/'absent';monkeypatch.setattr(r,'ROOT',root);monkeypatch.setattr(r.guard,'require_native_v3_m5_side_mean_full_train_execution',lambda **kw:{'preflight':True},raising=False);monkeypatch.setattr(r,'inspect',lambda *a:({'physical_input_identity':{}},binding('plan'),binding('policy'),{}))
    import torch
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    args=[r.FLAG,'a'*64,'--preflight']if argv_style=='canonical'else['--preflight',r.FLAG,'a'*64];monkeypatch.setattr(sys,'argv',['module',*args])
    if argv_style=='reordered':
        with pytest.raises(ValueError,match='EXACT_CLI'):r.main()
    else:
        r.main();v=json.loads(capsys.readouterr().out);assert v['models']==v['optimizers']==v['payloads_decoded']==0 and v['CUDA_initialized']is v['CLAIM_created']is False
    assert not root.exists()


@pytest.fixture
def workflow(monkeypatch,tmp_path):
    root=tmp_path/'run';p={'limits':r.operation_limits(),'execution':{'internal_seconds':11970}};calls=[]
    monkeypatch.setattr(r,'ROOT',root);monkeypatch.setattr(r.guard,'require_native_v3_m5_side_mean_full_train_execution',lambda **kw:{'exact':True},raising=False);monkeypatch.setattr(r,'inspect',lambda *a:(p,binding('plan'),binding('policy'),{'physical_windows_boot_id':'boot','wsl_boot_id':'wsl'}));monkeypatch.setattr(r,'snapshot',lambda *a:binding('snapshot'));monkeypatch.setattr(r.core,'future_cpu_process_identity',lambda:{'pid':'fake'});monkeypatch.setattr(r,'install_payload_checks',lambda *a:calls.append('IO'));monkeypatch.setattr(r.o,'recovery_check_inputs',lambda *a,**kw:calls.append('inputs'));monkeypatch.setattr(r.core.common,'firewall_state',lambda:{'denied_attempts':0});monkeypatch.setattr(r,'bookends',lambda *a:({k:True for k in('plan','sources','inputs','policy','boots','HEAD')},{}));monkeypatch.setattr(r.signal,'getsignal',lambda *a:None);monkeypatch.setattr(r.signal,'signal',lambda *a:None);monkeypatch.setattr(r.signal,'setitimer',lambda *a:None)
    def physical(*a,**kw):
        assert kw=={'m5_side_mean_scope':'main'};calls.append('backend');r.o.development_publish(root,'STATE_INVARIANTS.json',{'status':'PASS','counts':p['limits']});return {'counts':p['limits']}
    monkeypatch.setattr(r.o,'physical_all_tf',physical);return root,p,calls


def test_run_delegates_full_main_once_and_closes_terminal(workflow):
    root,p,calls=workflow;out=r.run('a'*64);result=r.read(out['result']);term=r.read(out['terminal']);assert calls==['IO','inputs','backend']and result['status']==r.STATUS_COMPLETE and result['report']['counts']==p['limits']and term['exit_code']==0 and term['remaining_invocations']==0 and term['relaunch_allowed']is False


def test_run_metadata_failure_preserves_unknown_partial_state(workflow,monkeypatch):
    root,_,_=workflow
    def fail(*a,**kw):raise RuntimeError('SYNTHETIC_BEFORE_CONTEXT')
    monkeypatch.setattr(r.o,'physical_all_tf',fail)
    with pytest.raises(RuntimeError,match='SYNTHETIC_BEFORE_CONTEXT'):r.run('a'*64)
    state=r.read(r.ref(root/'STATE_INVARIANTS.json'));result=r.read(r.ref(root/'RESULT.json'));assert state['state_available']is False and state['counts']is state['full_final_state_proof']is None and result['status']=='FAILED_CONSUMED'and result['report']is None
