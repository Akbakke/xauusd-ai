"""Metadata and lifecycle fakes only; the qualified numerical backend is reused."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import pytest
from gx1.audit import native_future_state_m5_side_mean_full_tail_v1 as r


def test_fixed_execution_identity_and_qualified_backend_bytes():
    design=r.read(r.DESIGN)
    assert r.NAME==design['experiment_id']and r.STAGE==design['stage']
    assert str(r.PLAN)==design['plan']['canonical_plan_path']and str(r.SNAP)==design['plan']['admitted_policy_snapshot_path']
    assert r.SNAP==r.E/(r.NAME+'_ADMITTED_POLICY.json')
    assert r.FLAG==design['plan']['flag']and r.PROFILE==design['plan']['execution_profile']
    for name in(r.backend.SELF,r.o.SELF):assert r.ref(r.REPO/name)['sha256']==design['source']['accepted_122_source_owners'][name]
    assert r.operation_limits()==r.backend.operation_limits('technical_tail')and len(r.operation_limits())==25
    assert r.operation_limits()['model_forwards']==r.operation_limits()['optimizer_steps']==2
    assert r.operation_limits()['scoring_forwards']==r.operation_limits()['checkpoint_loads']==r.operation_limits()['model_restores']==0


@pytest.mark.parametrize('admitted',[False,True])
def test_gate_types_and_no_main_authority(admitted):
    binding={'path':str(r.PLAN),'sha256':'a'*64};gate=r.gate(binding,admitted)
    assert r.require_gate(gate,binding,admitted)==gate
    assert gate['lane']=='technical_tail'and gate['source_design']==r.backend.DESIGN and gate['design']==r.DESIGN
    for key,value in [('remaining_invocations',admitted),('optimizer_authorized',int(admitted)),('relaunch_allowed',True),('lane','main')]:
        bad=copy.deepcopy(gate);bad[key]=value
        with pytest.raises(ValueError,match='TYPED_GATE'):r.require_gate(bad,binding,admitted)
    flags={k:False for k in('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave')}
    flags.update(training_enabled=admitted,native_training_enabled=admitted);r.validate_flags(flags,admitted)
    flags['native_launch_authorized']=True
    with pytest.raises(ValueError,match='EXACT_MODE_TRAINING_AUTHORITY'):r.validate_flags(flags,admitted)


def test_schedule_is_first_and_final_full_batch_not_cohort_or_full_pass():
    canonical=r.train.seal({'rows':354550,'logical_batches':3694,'batches_per_pass':3694,'batch_rows':96,'passes':1,'drop_last':False,'shuffle':False,'optimizer_updates':3694,'skipped_batches':0,'batch_source_rows_sha256':[str(i)for i in range(3694)],'batch_issue_ns_sha256':['issue'+str(i)for i in range(3694)],'update_flags':[True]*3694})
    before=copy.deepcopy(canonical);schedule=r.tail_schedule(canonical)
    assert canonical==before and schedule['batch_source_rows_sha256']==['0','3693']and schedule['batch_issue_ns_sha256']==['issue0','issue3693']
    assert schedule['selected_full_batch_indices']==[0,3693]and schedule['logical_batches']==2
    assert r.train.position(schedule,2)=={'logical_cursor':2,'completed_passes':0,'next_batch_in_pass':2,'optimizer_updates':2,'skipped_batches':0}
    bad=copy.deepcopy(canonical);bad['rows']=20727
    with pytest.raises(ValueError,match='FULL_CLOCK_SEAL'):r.tail_schedule(bad)


@pytest.fixture
def builder(monkeypatch):
    design=r.read(r.DESIGN);initial=r.read(design['basis']['own_full_INITIAL_plan']);owners=copy.deepcopy(design['source']['accepted_122_source_owners']);value={'parent':initial,'source_owners':owners,'schedule':r.tail_schedule(r.read(r.read(design['basis']['full_clock_seal'])['qualified_clock_plan'])['schedule']),'physical_metadata':initial['physical_metadata'],'model_contract':initial['model_contract'],'physical_input_identity':initial['physical_input_identity'],'initial_receipt':{'model_state_sha256':'fresh','rng_sha256':'rng'},'refs':{r.PREFIX+'design':r.DESIGN}}
    head='f'*40;runtime={'source_commit':head,'gpu':{'name':'fake-compatible'},'library_versions':{'torch':'fake'}}
    monkeypatch.setattr(r,'final_metadata',lambda:copy.deepcopy(value))
    def digest(path):
        name=str(path)
        if name.startswith(str(r.REPO)+'/'):
            relative=str(Path(name).relative_to(r.REPO))
            return {'path':name,'sha256':('e'*64 if relative in r.o.GUARDS else owners.get(relative,'d'*64))}
        raise AssertionError('unexpected source ref '+name)
    monkeypatch.setattr(r,'ref',digest)
    monkeypatch.setattr(r.subprocess,'check_output',lambda args,**kwargs:head+'\n'if args[1]=='rev-parse'else b'frozen guard source')
    monkeypatch.setattr(r.core,'future_cuda_require_runtime',lambda runtime:None)
    monkeypatch.setattr(r.train,'runtime_compatible',lambda old,current:None)
    monkeypatch.setattr(r.guard,'native_v3_m5_side_mean_full_tail_guard_source_bridge',lambda old,**kwargs:{'old':old,'producer_commit':kwargs['producer_commit']},raising=False)
    return value,runtime,owners


def test_build_plan_fixed_backend_shape_and_only_active_payloads(builder):
    value,runtime,_=builder;plan=r.build_plan(runtime)
    assert plan['schema_version']==r.backend.SCHEMA and plan['lane']=='technical_tail'
    assert plan['run_id']==r.NAME and plan['source_design']==r.backend.DESIGN and plan['design']==r.DESIGN
    assert len(plan['source_owners'])==125 and set(plan['metadata'])=={'runtime','trajectory','target_contract'}
    assert plan['metadata']['trajectory']['schedule']==plan['schedule']and plan['schedule']['selected_full_batch_indices']==[0,3693]
    assert plan['initial_score']==r.read(r.DESIGN)['basis']['own_full_INITIAL_whole_score']
    assert plan['checkpoint_names']==['POST_TAIL002.pt']and plan['technical_weights_never_MAIN_initializer']is True
    assert plan['physical_metadata']['runtime']==runtime and plan['model_contract']==value['parent']['model_contract']
    payloads={k:v for k,v in plan['inputs'].items()if Path(v['path']).suffix in('.npz','.pt','.parquet','.npy')}
    assert set(payloads)=={'feature_archive','target_arrays'}
    assert r.payload_allowlist(plan,r.ROOT)=={str(Path(v['path']).resolve())for v in payloads.values()}|{str(r.ROOT/'POST_TAIL002.pt')}
    assert not any('PASS2' in Path(p).name or 'INITIAL.pt' in p for p in r.payload_allowlist(plan,r.ROOT))


def test_build_plan_rejects_head_and_undeclared_source_change(builder,monkeypatch):
    _,runtime,_=builder;bad=copy.deepcopy(runtime);bad['source_commit']='0'*40
    with pytest.raises(ValueError,match='FROZEN_HEAD_RUNTIME'):r.build_plan(bad)
    previous=r.ref
    def changed(path):
        value=previous(path)
        if str(path)==str(r.REPO/r.backend.SELF):value['sha256']='0'*64
        return value
    monkeypatch.setattr(r,'ref',changed)
    with pytest.raises(ValueError,match='UNCHANGED_SOURCE'):r.build_plan(runtime)


@pytest.mark.parametrize('argv_style',['canonical','reordered'])
def test_canonical_preflight_cli_creates_no_claim(monkeypatch,tmp_path,capsys,argv_style):
    binding={'path':str(r.PLAN),'sha256':'a'*64};plan={'physical_input_identity':{'actual':'qualified'}};root=tmp_path/'absent';monkeypatch.setattr(r,'ROOT',root);monkeypatch.setattr(r.guard,'require_native_v3_m5_side_mean_full_tail_execution',lambda **kwargs:{'preflight':True},raising=False);monkeypatch.setattr(r,'inspect',lambda sha,admitted:(plan,binding,{'path':'policy','sha256':'b'*64},{}))
    import torch
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    argv=[r.FLAG,binding['sha256'],'--preflight']if argv_style=='canonical'else['--preflight',r.FLAG,binding['sha256']];monkeypatch.setattr(sys,'argv',['module',*argv])
    if argv_style=='reordered':
        with pytest.raises(ValueError,match='EXACT_CLI'):r.main()
    else:
        r.main();value=json.loads(capsys.readouterr().out);assert value['status']==r.STATUS_PREFLIGHT and value['models']==value['optimizers']==value['payloads_decoded']==0 and value['CUDA_initialized']is value['CLAIM_created']is False
    assert not root.exists()


@pytest.fixture
def workflow(monkeypatch,tmp_path):
    root=tmp_path/'run';binding={'path':str(r.PLAN),'sha256':'a'*64};pref={'path':'policy','sha256':'b'*64};live={'physical_windows_boot_id':'boot','wsl_boot_id':'wsl'};plan={'limits':r.operation_limits(),'execution':{'internal_seconds':1770}};calls=[]
    monkeypatch.setattr(r,'ROOT',root);monkeypatch.setattr(r.guard,'require_native_v3_m5_side_mean_full_tail_execution',lambda **kwargs:{'exact':True},raising=False);monkeypatch.setattr(r,'inspect',lambda sha,admitted:(plan,binding,pref,live));monkeypatch.setattr(r,'snapshot',lambda *args:{'path':str(r.SNAP),'sha256':'b'*64});monkeypatch.setattr(r.core,'future_cpu_process_identity',lambda:{'pid':'synthetic'});monkeypatch.setattr(r,'install_payload_checks',lambda *args:calls.append('IO guards'));monkeypatch.setattr(r.o,'recovery_check_inputs',lambda *args,**kwargs:calls.append('input checks'));monkeypatch.setattr(r.core.common,'firewall_state',lambda:{'denied_attempts':0});monkeypatch.setattr(r,'bookends',lambda *args:({k:True for k in('plan','sources','inputs','policy','boots','HEAD')},{'check_errors':{}}));monkeypatch.setattr(r.signal,'getsignal',lambda sig:None);monkeypatch.setattr(r.signal,'signal',lambda *args:None);monkeypatch.setattr(r.signal,'setitimer',lambda *args:None)
    def physical(plan,binding,pref,live,**kwargs):
        assert kwargs=={'m5_side_mean_scope':'technical_tail'};calls.append('backend');r.o.development_publish(root,'STATE_INVARIANTS.json',{'status':'PASS','counts':plan['limits']});return {'counts':plan['limits'],'technical_weights_never_initializer':True}
    monkeypatch.setattr(r.o,'physical_all_tf',physical)
    return root,plan,calls


def test_run_delegates_once_and_publishes_complete(workflow):
    root,plan,calls=workflow;out=r.run('a'*64);result=r.read(out['result']);terminal=r.read(out['terminal'])
    assert calls==['IO guards','input checks','backend']and result['status']==r.STATUS_COMPLETE and result['report']['counts']==plan['limits']
    assert all(result['bookends'].values())and result['error']is None and terminal['exit_code']==0
    assert terminal['remaining_invocations']==0 and terminal['relaunch_allowed']is False
    assert r.read(result['state_invariants'])['status']=='PASS'


@pytest.mark.parametrize('existing_state',[False,True])
def test_prefactory_failure_unknown_state_or_preserved_backend_state(workflow,monkeypatch,existing_state):
    root,_,calls=workflow;original={}
    def failed(*args,**kwargs):
        if existing_state:original['ref']=r.o.development_publish(root,'STATE_INVARIANTS.json',{'status':'FAILED_CONSUMED','counts':{'model_constructions':1},'error':'backend original'})
        raise ValueError('factory blocked')
    monkeypatch.setattr(r.o,'physical_all_tf',failed)
    with pytest.raises(RuntimeError,match='ValueError:factory blocked'):r.run('a'*64)
    result=json.loads((root/'RESULT.json').read_text());state=r.read(result['state_invariants']);terminal=json.loads((root/'TERMINAL.json').read_text())
    assert result['error']=='ValueError:factory blocked'and terminal['status']=='FAILED_CONSUMED'and result['report']is None
    if existing_state:assert result['state_invariants']==original['ref']and state['counts']=={'model_constructions':1}
    else:assert state['state_available']is False and state['counts']is state['model_constructions']is state['optimizer_constructions']is state['full_final_state_proof']is None and state['original_error']==result['error']
    assert calls==['IO guards','input checks']


def test_secondary_state_failure_keeps_original_result_and_terminal(workflow,monkeypatch):
    root,_,_=workflow
    def failed(*args,**kwargs):raise ValueError('original context failure')
    def state_failed(*args):raise OSError('state publication failed')
    monkeypatch.setattr(r.o,'physical_all_tf',failed);monkeypatch.setattr(r,'ensure_failure_state',state_failed)
    with pytest.raises(RuntimeError,match='ValueError:original context failure'):r.run('a'*64)
    result=json.loads((root/'RESULT.json').read_text());assert result['error']=='ValueError:original context failure'and result['state_publication_error']['type']=='OSError'
    assert json.loads((root/'TERMINAL.json').read_text())['status']=='FAILED_CONSUMED'


def test_bookend_failure_cannot_become_complete(workflow,monkeypatch):
    root,_,_=workflow;monkeypatch.setattr(r,'bookends',lambda *args:({'plan':True,'sources':True,'inputs':False,'policy':True,'boots':True,'HEAD':True},{'check_errors':{'inputs':{'message':'snapshot changed'}}}))
    with pytest.raises(RuntimeError,match='BOOKEND_FAILED'):r.run('a'*64)
    result=json.loads((root/'RESULT.json').read_text());assert result['status']=='FAILED_CONSUMED'and result['bookend_evidence']['check_errors']['inputs']['message']=='snapshot changed'


def test_runtime_fix_overrides_are_exact_declared_metadata_changes():
    design=r.read(r.DESIGN);source=design['source'];fix=r.read(design['basis']['runtime_fix_source_qualification']);original=source['original_122_source_owners'];accepted=source['accepted_122_source_owners'];overrides=source['qualified_runtime_metadata_overrides']
    assert len(original)==len(accepted)==122 and set(overrides)=={r.backend.SELF,r.backend.TEST}
    assert {n for n in original if original[n]!=accepted[n]}==set(overrides)
    assert fix['source_owners']=={n:p['after_sha256']for n,p in overrides.items()}
    for name,proof in overrides.items():assert original[name]==proof['before_sha256']and accepted[name]==proof['after_sha256']==r.ref(r.REPO/name)['sha256']
    assert source['unchanged_original_non_guard_count']==118 and source['accepted_current_non_guard_count']==120


@pytest.fixture
def closed001(monkeypatch,tmp_path):
    design=r.read(r.DESIGN);basis=design['basis'];roles=('consumed001_plan','consumed001_result','consumed001_terminal','consumed001_claim','consumed001_STATE','consumed001_acceptance','consumed001_failure_runtime_review','runtime_fix_source_qualification');values={role:r.read(basis[role])for role in roles};backup=r.read(basis['consumed001_final_backup']);policy=r.read(r.ref(r.o.POLICY));oldroot=values['consumed001_plan']['output_root'];fakeroot=tmp_path/'consumed001';fakeroot.mkdir()
    for name in('CLAIM.json','RESULT.json','STATE_INVARIANTS.json','TERMINAL.json'):(fakeroot/name).write_text('{}')
    def relocate(value):return json.loads(json.dumps(value).replace(oldroot,str(fakeroot)))
    design=relocate(design);values=relocate(values);policy=relocate(policy);basis=design['basis'];mapping={basis[role]['path']:value for role,value in values.items()};mapping[str(r.o.POLICY)]=policy;dead=[]
    monkeypatch.setattr(r,'read',lambda reference:copy.deepcopy(mapping[reference['path']]))
    monkeypatch.setattr(r,'ref',lambda path:{'path':str(path),'sha256':'f'*64})
    monkeypatch.setattr(r.core,'future_cpu_parent_stopped',lambda identity:dead.append(identity))
    def require_backup(binding,required,owners):
        assert binding==basis['consumed001_final_backup']and len(required)==5 and len(owners)==125
        return copy.deepcopy(backup)
    monkeypatch.setattr(r.cold,'require_backup',require_backup)
    return design,values,policy,backup,fakeroot,dead


def test_closed001_preservation_authenticates_unknown_state_and_metadata_fix(closed001):
    design,values,_,backup,_,dead=closed001;proof=r.require_closed001(design)
    assert proof['runtime_fix']==values['runtime_fix_source_qualification']
    assert proof['refs']=={r.PREFIX+'consumed001_final_manifest':backup['manifest']}
    assert dead==[values['consumed001_claim']['process_identity']]
    assert values['consumed001_STATE']['counts']is None


@pytest.mark.parametrize('mutation',['bool_remaining','reopen','report','bookend','guess_counts','checkpoint','backup393','fix_attempt','extra_PT'])
def test_closed001_rejects_scope_or_preservation_gaps(closed001,mutation):
    design,values,policy,backup,root,_=closed001;closed=policy[values['consumed001_plan']['stage']]
    if mutation=='bool_remaining':closed['remaining_invocations']=False
    elif mutation=='reopen':closed['optimizer_authorized']=True
    elif mutation=='report':values['consumed001_result']['report']={}
    elif mutation=='bookend':values['consumed001_result']['bookends']['inputs']=False
    elif mutation=='guess_counts':values['consumed001_STATE']['counts']={}
    elif mutation=='checkpoint':values['consumed001_failure_runtime_review']['checkpoint_produced']=True
    elif mutation=='backup393':backup['members_verified']=393
    elif mutation=='fix_attempt':values['runtime_fix_source_qualification']['forbidden_attempt_counts']['model_constructions']=1
    else:(root/'POST_TAIL002.pt').write_text('synthetic forbidden output')
    with pytest.raises(ValueError,match='M5_FULL_TAIL_'):r.require_closed001(design)
