"""Synthetic metadata/admission/lifecycle tests; no genuine payload or NN work."""
from pathlib import Path
from types import SimpleNamespace
import copy,json
import numpy as np
import pytest
from gx1.audit import native_future_state_oof_campaign_v1 as q


def publish(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    raw=value if isinstance(value,bytes)else(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    with p.open('xb')as f:f.write(raw)
    return q.ref(p)


def configure(tmp_path,monkeypatch,kind='data',admitted=False):
    repo=tmp_path/'repo';repo.mkdir(parents=True);runs=tmp_path/'RUNS';runs.mkdir();prep=tmp_path/'PREP';prep.mkdir()
    monkeypatch.setattr(q,'REPO',repo);monkeypatch.setattr(q,'RUNS',runs);monkeypatch.setattr(q,'E',prep);monkeypatch.chdir(repo)
    prefixes={k:'NATIVE_TEST_OOF_'+k.upper()for k in q.KINDS}
    meta=publish(prep/'META.json',{'synthetic':True});payload=publish(prep/'SOURCE.npz',b'synthetic-unread')
    inputs={k:meta for k in('OOF_plan','OOF_count_helper','OOF_draft','dataset','native_manifest','procedure','source_snapshot')}
    inputs.update(feature_archive=payload,target_arrays=payload)
    d={'stage':'synthetic_oof_stage','run_prefixes':prefixes,'run_date':'20261201','first_sequence':1,'inputs':inputs,
       'source_scope':meta,'recipe':{'seed':1},'architecture':{},'target_contract':{}}
    design=publish(prep/'SOURCE_DESIGN.json',d);monkeypatch.setattr(q,'DESIGN',design)
    policy_path=repo/'NEXT_RUN_POLICY.json';monkeypatch.setattr(q.o,'POLICY',policy_path)
    qualifier=publish(prep/'SOURCE_QUALIFICATION.json',{'synthetic_only':True})
    head='d'*40;name=q.run_name(kind);root=runs/name
    runtime={'source_commit':head,'library_versions':{},'gpu':{}}
    p={'schema_version':'gx1_native_ta_oof_campaign_plan_v1','kind':kind,'run_id':name,'stage':name.lower(),
       'role':q.role(kind),'output_root':str(root),'source_design':design,'source_qualification':qualifier,
       'source_commit':head,'source_owners':{},'parent':None,'inputs':inputs,'metadata':{'runtime':runtime},
       'metadata_input_roles':[k for k,b in inputs.items()if Path(b['path']).suffix!='.npz'],
       'payload_stat':{k:{'size':Path(b['path']).stat().st_size,'mtime_ns':Path(b['path']).stat().st_mtime_ns}
                       for k,b in inputs.items()if Path(b['path']).suffix=='.npz'},
       'execution':{'internal_seconds':30},'limits':{'synthetic_counter':1},'archive_names':[]}
    binding=publish(repo/'configs/research'/(name+'.json'),p)
    proof=publish(prep/(name+'_ACTUAL_METADATA_PROOF.json'),{'status':'PASS_ACTUAL_BUILDER_METADATA_ONLY',
        'kind':kind,'run_id':name,'plan_sha256':binding['sha256'],'forbidden_attempt_counts':dict.fromkeys(q.ZERO_TRAPS,0),
        'plan_published':False,'ROOT_created':False,'CLAIM_created':False})
    g={**q.gate_plan(binding,kind,admitted), 'actual_metadata_proof':proof}
    if admitted:
        logs={k:publish(prep/(k+'.log'),b'synthetic-log')for k in('hardware_guard_log','stdio_log','launch_log')}
        pre={'status':'PASS_METADATA_ONLY','canonical_outer_exit0':True,
             'preflight':{'status':q.PREFLIGHT,'kind':kind,'role':q.role(kind),'plan':binding,
               **dict.fromkeys(('models','optimizers','payloads_decoded','normalization_fits','prior_fits','calibration_fits'),0),
               'CUDA_initialized':False,'CLAIM_created':False},
             'hardware':{'accepted':True,'stop_or_fatal':False,'child_exit_code':0},**logs}
        g['preflight']=publish(prep/'PREFLIGHT.json',pre);g['source_backup']=meta
    policy={'current_work':{'active_stage':d['stage'],'current_research_id':d['stage']},
            **q.global_flags(kind,admitted),p['stage']:g}
    publish(policy_path,policy)
    if admitted:publish(prep/(name+'_ADMITTED_POLICY.json'),policy_path.read_bytes())
    monkeypatch.setattr(q,'build_plan',lambda *a,**kw:copy.deepcopy(p))
    monkeypatch.setattr(q.subprocess,'check_output',lambda args,**kw:('work/gx1-current\n'if args[:3]==['git','branch','--show-current']else head+'\n'))
    monkeypatch.setattr(q.core,'collect_future_cuda_runtime_metadata',lambda:runtime)
    monkeypatch.setattr(q.core,'future_cuda_runtime_matches',lambda *a:True)
    backups=[]
    monkeypatch.setattr(q.cold,'require_backup',lambda b,required,owners:(backups.append(required)or{'run_id':name,'label':'SOURCE'}))
    return SimpleNamespace(repo=repo,runs=runs,prep=prep,d=d,p=p,binding=binding,policy=policy,policy_path=policy_path,
        name=name,root=root,qualifier=qualifier,meta=meta,runtime=runtime,backups=backups)


def rewrite(path,value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


@pytest.mark.parametrize('kind',q.KINDS)
@pytest.mark.parametrize('admitted',[False,True])
def test_all_eight_roles_and_distinct_path_snapshot_inspect(tmp_path,monkeypatch,kind,admitted):
    x=configure(tmp_path,monkeypatch,kind,admitted)
    value=q.inspect(plan_path=x.binding['path'],plan_sha256=x.binding['sha256'],admitted=admitted)
    assert value['role']==q.role(kind)and value['preflight']is(not admitted)
    assert value['plan']==x.binding and value['output_root']==str(x.root)
    if admitted:
        snapshot=q.ref(x.prep/(x.name+'_ADMITTED_POLICY.json'));policy=q.ref(x.policy_path)
        assert snapshot['path']!=policy['path']and snapshot['sha256']==policy['sha256']
        assert x.policy[x.p['stage']]['actual_metadata_proof']in x.backups[0]


@pytest.mark.parametrize('kind',q.KINDS)
def test_exact_flags_and_typed_one_use_gate(kind):
    for admitted in(False,True):
        flags=q.global_flags(kind,admitted);fit=admitted and kind not in('data','initial')
        assert flags['training_enabled']is fit and flags['native_training_enabled']is fit
        assert flags['native_launch_authorized']is fit
        assert flags['full_epoch_training_allowed']is(admitted and kind in('c1','c2','o1','o2'))
        assert flags['full_val_allowed']is flags['exit_training_and_evaluation_this_wave']is False
        g=q.gate_plan({'path':'/p.json','sha256':'a'*64},kind,admitted)
        assert type(g['remaining_invocations'])is int and g['remaining_invocations']==int(admitted)
        assert g['development_VAL_authorized']is g['calibration_fit_authorized']is g['relaunch_allowed']is False
    with pytest.raises(ValueError):q.gate_plan({},kind,1)


@pytest.mark.parametrize('fault',['snapshot','flags','other_route','proof_nonzero','proof_bool','proof_plan','ROOT','HEAD','payload'])
def test_inspect_rejects_concrete_metadata_mutations(tmp_path,monkeypatch,fault):
    x=configure(tmp_path,monkeypatch,'warm',True)
    if fault=='snapshot':(x.prep/(x.name+'_ADMITTED_POLICY.json')).write_text('{}\n')
    if fault=='flags':
        x.policy['full_val_allowed']=True;rewrite(x.policy_path,x.policy)
    if fault=='other_route':
        x.policy['native_other']={'execution_authorized':True,'remaining_invocations':1};rewrite(x.policy_path,x.policy)
    if fault.startswith('proof_'):
        b=x.policy[x.p['stage']]['actual_metadata_proof'];v=q.read(b)
        if fault=='proof_nonzero':v['forbidden_attempt_counts']['NPZ_payload_decodes']=1
        if fault=='proof_bool':v['forbidden_attempt_counts']['NPZ_payload_decodes']=False
        if fault=='proof_plan':v['plan_sha256']='0'*64
        rewrite(b['path'],v);x.policy[x.p['stage']]['actual_metadata_proof']=q.ref(b['path']);rewrite(x.policy_path,x.policy)
        (x.prep/(x.name+'_ADMITTED_POLICY.json')).write_bytes(x.policy_path.read_bytes())
    if fault=='ROOT':x.root.mkdir()
    if fault=='HEAD':monkeypatch.setattr(q.subprocess,'check_output',lambda args,**kw:'work/gx1-current\n'if args[:3]==['git','branch','--show-current']else'0'*40+'\n')
    if fault=='payload':Path(x.p['inputs']['feature_archive']['path']).write_bytes(b'changed')
    with pytest.raises((ValueError,AssertionError)):q.inspect(plan_path=x.binding['path'],plan_sha256=x.binding['sha256'],admitted=True)


def test_names_reject_zero_sequence_and_undeclared_route(tmp_path,monkeypatch):
    x=configure(tmp_path,monkeypatch)
    for kind in q.KINDS:
        assert q.kind_for_run_id(q.run_name(kind,2))==kind
    for value in(0,True,1000):
        with pytest.raises(ValueError):q.run_name('data',value)
    with pytest.raises(ValueError):q.kind_for_run_id('NATIVE_OTHER_20261201_001')


@pytest.mark.parametrize('kind',['data','initial'])
def test_completed_kind_blocks_new_run_only_with_same_design(tmp_path,monkeypatch,kind):
    x=configure(tmp_path,monkeypatch,kind)
    x.policy['native_old_data']={'kind':kind,'source_design':q.DESIGN,'status':'CLOSED_CONSUMED_COMPLETE','plan':x.binding}
    rewrite(x.policy_path,x.policy)
    q._reject_completed_kind(kind,x.name)
    with pytest.raises(ValueError,match='COMPLETED_KIND'):q._reject_completed_kind(kind,q.run_name(kind,2))
    x.policy['native_old_data']['source_design']={'path':'/other.json','sha256':'0'*64};rewrite(x.policy_path,x.policy)
    q._reject_completed_kind(kind,q.run_name(kind,2))


def test_technical_schedule_proves_selected_pass_boundary(tmp_path,monkeypatch):
    x=configure(tmp_path,monkeypatch)
    canonical={'known_activity_by_batch':[5,3],'batch_source_rows_sha256':['a'*64,'b'*64],
               'batch_issue_ns_sha256':['c'*64,'d'*64],'contract_sha256':'e'*64}
    p={'kind':'warm','canonical_schedule':canonical,'batch_order':[0,1,0],
       'fold_metadata':{'manifest_value':{'fit':{'rows':115,'source_rows_sha256':'f'*64,'issue_ns_sha256':'a'*64}}},
       'fold_manifest':x.meta,'model_contract':{},'metadata':{'target_contract':{},'runtime':x.runtime},
       'architecture':{},'recipe':{},'initial_reference':x.meta}
    trajectory=q._trajectory(p,{'source_owners':{}});schedule=trajectory['schedule']
    assert schedule['passes']==2 and schedule['batches_per_pass']==2 and schedule['logical_batches']==3
    assert schedule['technical_selected_batches_not_scientific_pass']is True
    assert q.train.position(schedule,2)=={'logical_cursor':2,'completed_passes':1,'next_batch_in_pass':0,'optimizer_updates':2,'skipped_batches':0}


def test_actual_data_builder_is_metadata_only(tmp_path,monkeypatch):
    import torch
    x=configure(tmp_path,monkeypatch);monkeypatch.undo()
    # Reconfigure while retaining the real builder, not the inspection fixture stub.
    real_builder=q.build_plan
    x=configure(tmp_path/'second',monkeypatch)
    monkeypatch.setattr(q,'source_qualification',lambda b:(x.d,{'source_owners':{},'source_design':q.DESIGN}))
    monkeypatch.setattr(q,'execution',lambda kind,fold_id='F1':{'internal_seconds':30})
    def forbidden(*args,**kwargs):raise AssertionError('METADATA_CALLED_PAYLOAD_OR_MODEL')
    monkeypatch.setattr(np,'load',forbidden);monkeypatch.setattr(torch,'load',forbidden)
    monkeypatch.setattr(torch.cuda,'_lazy_init',forbidden);monkeypatch.setattr(torch.nn.Module,'__init__',forbidden)
    result=real_builder(x.runtime,x.qualifier,'data')
    assert result['kind']=='data'and result['role']=='producer'
    assert result['limits']['normalization_fits']==result['limits']['prior_fits']==4
    assert result['limits']['model_constructions']==result['limits']['optimizer_steps']==0
    assert len(result['archive_names'])==8 and not x.root.exists()


@pytest.mark.parametrize('fault',[None,'helper','forbidden','bookend','counts'])
def test_lifecycle_keeps_exact_result_terminal_and_consumed_failures(tmp_path,monkeypatch,fault):
    import torch
    from gx1.contracts import gx1_capped_execution_v1 as guard
    from gx1.audit import native_future_state_oof_prefix_data_v1 as data
    x=configure(tmp_path,monkeypatch,'data',True)
    seen={'plan':x.binding,'plan_value':x.p,'output_root':str(x.root),'policy':q.ref(x.policy_path),'live_runtime':x.runtime}
    monkeypatch.setattr(q,'inspect',lambda **kw:seen)
    monkeypatch.setattr(guard,'require_native_ta_oof_campaign_execution',lambda **kw:{'kind':'data'})
    monkeypatch.setattr(q.o,'development_publish',lambda root,name,v:publish(Path(root)/name,v))
    monkeypatch.setattr(q.core,'future_cpu_process_identity',lambda:{'synthetic':True})
    monkeypatch.setattr(q.sys,'addaudithook',lambda hook:None);monkeypatch.setattr(q.signal,'setitimer',lambda *a:None)
    monkeypatch.setattr(q,'install_native_m5_direction_io_firewall',lambda:{'denied_attempts':0})
    monkeypatch.setattr(q.core.common,'firewall_state',lambda:{'denied_attempts':0})
    checks=dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'),True)
    if fault=='bookend':checks['inputs']=False
    monkeypatch.setattr(q.campaign,'bookends',lambda *a:(checks,{}))
    def materialize(plan,root,counts):
        if fault=='helper':raise RuntimeError('SYNTHETIC_HELPER_FAILURE')
        if fault=='forbidden':torch.optim.AdamW.step(None)
        counts.update(plan['limits'])
        if fault=='counts':counts['synthetic_counter']=True
        return {'folds':{},'counts':dict(counts)}
    monkeypatch.setattr(data,'materialize',materialize)
    if fault is None:q.run(x.binding['path'],x.binding['sha256'])
    else:
        with pytest.raises(RuntimeError):q.run(x.binding['path'],x.binding['sha256'])
    result=q.read(q.ref(x.root/'RESULT.json'));terminal=q.read(q.ref(x.root/'TERMINAL.json'))
    assert terminal['result']==q.ref(x.root/'RESULT.json')and terminal['remaining_invocations']==0 and terminal['relaunch_allowed']is False
    if fault is None:assert result['status']==q.COMPLETE and terminal['exit_code']==0
    else:
        assert result['status']=='FAILED_CONSUMED'and terminal['exit_code']==1
        if fault=='helper':assert'SYNTHETIC_HELPER_FAILURE'in result['error']
        if fault=='forbidden':assert result['forbidden_attempts']=={'optimizer_step':1}


@pytest.fixture
def allocator_generation(tmp_path,monkeypatch):
    """Authenticate real source-only before-images; never load market/model data."""
    old=q.read(q.OLD_SOURCE_QUALIFICATION)
    # The old allocator proof remains scoped to its authenticated Q002 bytes.
    # A later fold generation must not be mistaken for the old current source.
    owners=q.read(q.F2_PREVIOUS_QUALIFICATION)['source_owners']
    before=q.read(q.F2_DESIGN)['before_source'][q.ALLOCATOR_RUNTIME]
    raw=Path(before['path']).read_bytes();assert q.ref(before['path'])==before
    runtime=tmp_path/q.ALLOCATOR_RUNTIME;runtime.parent.mkdir(parents=True);runtime.write_bytes(raw)
    monkeypatch.setattr(q,'REPO',tmp_path)
    bridge=q.allocator_generation_bridge(owners)
    qualified={'source_owners':owners,'source_design':q.DESIGN,'generation_previous_qualification':q.OLD_SOURCE_QUALIFICATION,
               'allocator_generation_bridge':bridge}
    binding={'path':str(q.E/'SOURCE_QUALIFICATION_002.json'),'sha256':'a'*64}
    return SimpleNamespace(old=old,owners=owners,bridge=bridge,q=qualified,binding=binding)


def test_actual_allocator_generation_has_only_four_bound_deltas(allocator_generation):
    x=allocator_generation
    assert set(x.bridge['changed_owners'])==q.ALLOCATOR_CHANGED_OWNERS
    assert x.bridge['unchanged_owner_count']==197 and x.bridge['runtime_reverse_byte_exact']is True
    assert x.bridge['removed_exact_boundary_blocks']==2
    assert x.bridge['old_source_qualification']==q.OLD_SOURCE_QUALIFICATION
    assert x.bridge['source_capture']==q.ALLOCATOR_SOURCE_CAPTURE


@pytest.mark.parametrize('kind',q.ALLOCATOR_PARENT_KINDS)
def test_exact_old_data_initial_warm_sources_reused_without_refit(allocator_generation,kind):
    x=allocator_generation
    parent={'kind':kind,'source_design':q.DESIGN,'source_qualification':q.OLD_SOURCE_QUALIFICATION,
            'source_owners':x.old['source_owners']}
    assert q.parent_source_compatible(parent,x.binding,x.q)is True
    assert parent['source_qualification']==q.OLD_SOURCE_QUALIFICATION # never rewritten as generation002


@pytest.mark.parametrize('kind',['cold','c1','c2','o1','o2'])
def test_generation_compatibility_does_not_grandfather_other_jobs(allocator_generation,kind):
    x=allocator_generation
    parent={'kind':kind,'source_design':q.DESIGN,'source_qualification':q.OLD_SOURCE_QUALIFICATION,
            'source_owners':x.old['source_owners']}
    with pytest.raises(ValueError,match='EXACT_ALLOCATOR_COMPATIBILITY'):
        q.parent_source_compatible(parent,x.binding,x.q)


@pytest.mark.parametrize('fault',['another_owner','inventory','runtime_outside_blocks','runtime_inside_block'])
def test_allocator_bridge_rejects_any_unqualified_source_change(tmp_path,monkeypatch,allocator_generation,fault):
    x=allocator_generation;owners=copy.deepcopy(x.owners)
    if fault=='another_owner':
        name=next(n for n in owners if n not in q.ALLOCATOR_CHANGED_OWNERS);owners[name]='0'*64
    if fault=='inventory':owners['unqualified_extra.py']='0'*64
    if fault.startswith('runtime_'):
        raw=(q.REPO/q.ALLOCATOR_RUNTIME).read_bytes();fake=tmp_path/q.ALLOCATOR_RUNTIME;fake.parent.mkdir(parents=True,exist_ok=True)
        if fault=='runtime_outside_blocks':raw+=b'\n# unqualified change outside allocator blocks\n'
        else:raw=raw.replace(b'allocator_before=train.release_phase_allocator_cache(',b'allocator_before=unqualified_other_operation(',1)
        fake.write_bytes(raw);owners[q.ALLOCATOR_RUNTIME]=q.ref(fake)['sha256'];monkeypatch.setattr(q,'REPO',tmp_path)
    with pytest.raises(ValueError,match='OOF_ALLOCATOR_'):q.allocator_generation_bridge(owners)


@pytest.mark.parametrize('fault',['owners','design'])
def test_old_parent_requires_exact_original_owners_and_design(allocator_generation,fault):
    x=allocator_generation
    parent={'kind':'warm','source_design':q.DESIGN,'source_qualification':q.OLD_SOURCE_QUALIFICATION,
            'source_owners':copy.deepcopy(x.old['source_owners'])}
    if fault=='owners':parent['source_owners'][q.ALLOCATOR_RUNTIME]='0'*64
    else:parent['source_design']={'path':'/other/source-design.json','sha256':q.DESIGN['sha256']}
    with pytest.raises(ValueError):q.parent_source_compatible(parent,x.binding,x.q)


def test_new_generation_parent_still_requires_exact_current_owners(allocator_generation):
    x=allocator_generation
    parent={'kind':'cold','source_design':q.DESIGN,'source_qualification':x.binding,'source_owners':x.owners}
    assert q.parent_source_compatible(parent,x.binding,x.q)is True
    parent['source_owners']=x.old['source_owners']
    with pytest.raises(ValueError):q.parent_source_compatible(parent,x.binding,x.q)


def test_actual_f2_run_names_and_only_qualified_fold_dispatch():
    d=q.read(q.F2_DESIGN)
    assert d['fold_id']=='F2'and d['run_prefixes']==q.run_prefixes('F2')
    for kind in d['run_prefixes']:
        name=q.run_name(kind,fold_id='F2')
        assert q.fold_for_run_id(name)=='F2'and q.kind_for_run_id(name)==kind
        assert q.design_for_run_id(name)==q.F2_DESIGN
        assert q.gate_plan({'path':'/synthetic/p.json','sha256':'a'*64},kind,fold_id='F2')['source_design']==q.F2_DESIGN
    for fold in('F3','F4','F0'):
        with pytest.raises(ValueError):q.design_for_fold(fold)
        with pytest.raises(ValueError):q.kind_for_run_id('NATIVE_TA_OOF_'+fold+'_INITIAL_20261201_001')
    with pytest.raises(ValueError):q.run_name('data',fold_id='F2')
    with pytest.raises(ValueError):q.execution('data','F2')


@pytest.mark.parametrize('fault',[None,'wrong_parent','wrong_fold','wrong_tail'])
def test_actual_f2_initial_builder_reads_bound_metadata_without_payloads(tmp_path,monkeypatch,fault):
    import torch
    from gx1.audit import native_future_state_oof_prefix_data_v1 as data
    d=q.read(q.F2_DESIGN);old=q.read(q.F2_PREVIOUS_QUALIFICATION)
    data_result=d['inputs']['data_result'];fold=q.read(data_result)['report']['folds']['F2']
    genuine=data.metadata(fold)
    def forbidden(*args,**kwargs):raise AssertionError('F2_METADATA_DECODED_PAYLOAD_OR_MODEL')
    monkeypatch.setattr(np,'load',forbidden);monkeypatch.setattr(torch,'load',forbidden)
    monkeypatch.setattr(torch.cuda,'_lazy_init',forbidden);monkeypatch.setattr(torch.nn.Module,'__init__',forbidden)
    monkeypatch.setattr(q,'source_qualification',lambda binding:(d,{'source_design':q.F2_DESIGN,'source_owners':old['source_owners']}))
    previous={'refs':{},'result':{'report':{'folds':{'F2':fold}}}}
    monkeypatch.setattr(q,'_ancestors',lambda *args:({'data':data_result},previous))
    if fault in('wrong_fold','wrong_tail'):
        changed=copy.deepcopy(genuine)
        if fault=='wrong_fold':changed['manifest_value']['fold_id']='F1'
        else:changed['manifest_value']['fit']['geometry']['tail_rows']=19
        monkeypatch.setattr(q,'_fold_metadata',lambda binding:changed)
    runtime={'source_commit':'a'*40,'library_versions':{},'gpu':{}}
    qualifier=publish(tmp_path/'SYNTHETIC_SOURCE_QUALIFICATION.json',{'synthetic_qualifier_only':True})
    parent=data_result if fault!='wrong_parent'else q.OLD_SOURCE_QUALIFICATION
    if fault:
        with pytest.raises(ValueError):q.build_plan(runtime,qualifier,'initial',parent=parent)
    else:
        p=q.build_plan(runtime,qualifier,'initial',parent=parent)
        assert p['fold_id']=='F2'and p['source_design']==q.F2_DESIGN and p['fold_manifest']==fold
        assert p['fold_metadata']==genuine and p['limits']['model_forwards']==553
        assert p['limits']['optimizer_steps']==p['limits']['checkpoint_loads']==0
        assert p['limits']['TRAIN_forward_rows']==141460
        assert p['execution']==q.execution('initial','F2')
        assert not Path(p['output_root']).exists()


@pytest.mark.parametrize('kind',['initial','warm','cold','c1','c2','o1','o2'])
def test_f2_transition_never_reuses_f1_neural_weights(kind):
    old=q.read(q.OLD_SOURCE_QUALIFICATION)
    parent={'kind':kind,'source_design':q.DESIGN,'source_qualification':q.OLD_SOURCE_QUALIFICATION,
            'source_owners':old['source_owners']}
    qualified={'source_design':q.F2_DESIGN,'source_owners':old['source_owners']}
    with pytest.raises(ValueError,match='ONLY_ORIGINAL_DATA_REUSE'):
        q.parent_source_compatible(parent,{'path':'/synthetic/Q003.json','sha256':'c'*64},qualified)
    parent['kind']='data'
    assert q.parent_source_compatible(parent,{'path':'/synthetic/Q003.json','sha256':'c'*64},qualified)


@pytest.mark.parametrize('fault',[None,'another_owner','extra_owner','missing_delta','before_hash'])
def test_actual_f2_generation_bridge_accepts_only_seven_declared_deltas(monkeypatch,fault):
    previous=q.read(q.F2_PREVIOUS_QUALIFICATION)
    owners={n:q.ref(q.REPO/n)['sha256']for n in previous['source_owners']}
    if fault=='another_owner':
        name=next(n for n in owners if n not in q.read(q.F2_DESIGN)['before_source'])
        owners[name]='0'*64
    if fault=='extra_owner':owners['unqualified_owner.py']='0'*64
    if fault=='missing_delta':
        name=next(iter(q.read(q.F2_DESIGN)['before_source']))
        owners[name]=previous['source_owners'][name]
    if fault=='before_hash':
        real_read=q.read;changed=copy.deepcopy(real_read(q.F2_DESIGN))
        name=next(iter(changed['before_source']));changed['before_source'][name]['sha256']='0'*64
        monkeypatch.setattr(q,'read',lambda binding:changed if binding==q.F2_DESIGN else real_read(binding))
    if fault:
        with pytest.raises(ValueError,match='OOF_F2_'):q.f2_generation_bridge(owners)
    else:
        bridge=q.f2_generation_bridge(owners)
        assert bridge['unchanged_owner_count']==194 and len(bridge['changed_owners'])==7
        assert bridge['previous_source_qualification']==q.F2_PREVIOUS_QUALIFICATION
        assert bridge['source_design']==q.F2_DESIGN
