"""Fresh INITIAL metadata, exact gather, immutable identity view and bounded IO."""
import copy
import json

import numpy as np
import pytest
import torch

from gx1.audit import native_future_state_m5_side_mean_initial_v1 as r


def _contracts():
    old={'contract_sha256':'1'*64,'objective_contract_sha256':'2'*64,'readout':{'contract_sha256':'3'*64}}
    new={'contract_sha256':'4'*64,'objective_contract_sha256':'5'*64,'readout':{'contract_sha256':'6'*64}}
    identity=lambda sha:torch.tensor(list(bytes.fromhex(sha)),dtype=torch.uint8)
    state={'future_state_model_sha256':identity(new['contract_sha256']),
        'readout.future_state_objective_sha256':identity(new['objective_contract_sha256']),
        'readout.future_state_readout_sha256':identity(new['readout']['contract_sha256']),
        'readout.future_state_prior_sha256':identity('7'*64),
        'backbone.weight':torch.arange(6,dtype=torch.float32).reshape(2,3)}
    return state,old,new


def test_legacy_state_view_changes_only_three_declared_identity_values_without_copying_parameters():
    state,old,new=_contracts();before={k:v.clone()for k,v in state.items()};view=r.legacy_state_view(state,old,new)
    assert set(view)==set(state)
    assert {k for k in view if not torch.equal(view[k],state[k])}=={
        'future_state_model_sha256','readout.future_state_objective_sha256','readout.future_state_readout_sha256'}
    assert all(torch.equal(state[k],v)for k,v in before.items())
    assert view['backbone.weight'] is state['backbone.weight']
    assert view['readout.future_state_prior_sha256'] is state['readout.future_state_prior_sha256']
    assert bytes(view['future_state_model_sha256'].tolist()).hex()==old['contract_sha256']
    assert bytes(view['readout.future_state_objective_sha256'].tolist()).hex()==old['objective_contract_sha256']
    assert bytes(view['readout.future_state_readout_sha256'].tolist()).hex()==old['readout']['contract_sha256']


@pytest.mark.parametrize('defect',['wrong_identity','missing','dtype','shape'])
def test_legacy_state_view_rejects_wrong_candidate_identity(defect):
    state,old,new=_contracts()
    if defect=='wrong_identity':state['future_state_model_sha256'][0]^=1
    elif defect=='missing':del state['future_state_model_sha256']
    elif defect=='dtype':state['future_state_model_sha256']=state['future_state_model_sha256'].int()
    else:state['future_state_model_sha256']=state['future_state_model_sha256'][:31]
    with pytest.raises(ValueError,match='IDENTITY_ONLY_VIEW'):r.legacy_state_view(state,old,new)


def _gather_fixture(monkeypatch):
    # Provider-global positions are deliberately not zero-based full-output rows.
    positions=np.asarray([100,103,108,111,119,130],np.int64);ranks=np.asarray([0,2,5],np.int64)
    issues=np.asarray([10,20,30,40,50,60],np.int64);source=positions+900
    selection={'selected_ranks_sha256':r.core.digest(ranks)}
    clock={'manifest':selection,'selected_positions':positions[ranks],
        'selected_source_rows':source[ranks],'selected_issue_ns':issues[ranks]}
    context={'provider':object(),'positions':positions,'source_rows':source,
        'truth':{'issue_ns':issues,'sentinel':np.arange(6)},'target_contract':{'synthetic':True}}
    monkeypatch.setattr(r.train,'select_study_clock_rows',lambda context:clock)
    monkeypatch.setattr(r.train,'slice_provider_hlc_truth',lambda truth,take,**kw:{k:v[take]for k,v in truth.items()})
    return context,selection,clock,ranks


def test_cohort_gather_uses_authenticated_full_ranks_not_global_provider_ids(monkeypatch):
    context,selection,clock,ranks=_gather_fixture(monkeypatch)
    cohort,actual=r.cohort_from_full(context,selection)
    np.testing.assert_array_equal(actual,ranks)
    np.testing.assert_array_equal(cohort['truth']['issue_ns'],clock['selected_issue_ns'])
    np.testing.assert_array_equal(cohort['source_rows'],clock['selected_source_rows'])
    # Both primitive F32 arrays preserve bits when gathered from actual outputs.
    values=np.arange(30,dtype=np.float32).reshape(6,5);values[0,0]=-0.
    selected=values[actual].copy()
    assert selected.tobytes()==values[[0,2,5]].tobytes()
    assert np.signbit(selected[0,0])


@pytest.mark.parametrize('defect',['positions','issues','source','ranks_sha','manifest'])
def test_cohort_gather_rejects_membership_or_axis_mismatch(monkeypatch,defect):
    context,selection,clock,_=_gather_fixture(monkeypatch)
    if defect=='positions':clock['selected_positions']=np.asarray([100,109,130],np.int64)
    elif defect=='issues':clock['selected_issue_ns']=clock['selected_issue_ns'][::-1]
    elif defect=='source':clock['selected_source_rows']=clock['selected_source_rows'][::-1]
    elif defect=='ranks_sha':selection['selected_ranks_sha256']='0'*64
    else:clock['manifest']={**selection,'unexpected':True}
    with pytest.raises(ValueError,match='COHORT_JOIN|CLOCK_SELECTION'):r.cohort_from_full(context,selection)


def test_initial_limits_count_only_one_full_pass_no_optimizer_or_old_checkpoint():
    limits=r.operation_limits();assert len(limits)==26
    assert limits['model_forwards']==limits['backbone_forwards']==limits['readout_forwards']==1385
    assert (limits['full_TRAIN_rows_forwarded'],limits['cohort_rows_gathered'])==(354550,20727)
    assert (1385-1)*256+246==354550
    assert all(limits[k]==0 for k in('optimizer_constructions','optimizer_steps','checkpoint_loads',
        'model_restores','backward_calls','autograd_calls','prior_fits','normalization_fits','CONTROL_VAL_TEST_rows'))
    assert limits['checkpoint_writes']==limits['checkpoint_prepublication_loads']==limits['checkpoint_readbacks']==limits['checkpoint_receipt_writes']==1
    assert limits['logit_archive_writes']==limits['logit_archive_readbacks']==2
    assert limits['truth_fields_decoded']==14
    assert r.initial_owner.SEG_EXECUTION['outer_seconds']==3600
    assert r.initial_owner.SEG_EXECUTION['internal_seconds']==3570


@pytest.mark.parametrize('admitted',[False,True])
def test_typed_gate_is_execution_only_and_keeps_optimizer_closed(admitted):
    binding={'path':str(r.PLAN),'sha256':'a'*64};gate=r.gate(binding,admitted)
    assert r.require_gate(gate,binding,admitted)==gate
    assert gate['execution_authorized']is admitted and gate['remaining_invocations']==int(admitted)
    for key in('training_authorized','optimizer_authorized','test_authorized','spending_authorized','relaunch_allowed'):assert gate[key]is False
    for key,value in [('remaining_invocations',True),('optimizer_authorized',True),('training_authorized',1)]:
        with pytest.raises(ValueError,match='TYPED_GATE'):r.require_gate({**gate,key:value},binding,admitted)


def test_payload_allowlist_excludes_all_historical_checkpoint_and_logits_roles(tmp_path):
    plan={'inputs':{'feature_archive':{'path':str(tmp_path/'features.npz')},
        'target_arrays':{'path':str(tmp_path/'targets.npz')},
        'baseline_checkpoint':{'path':str(tmp_path/'old.pt')},
        'old_logits':{'path':str(tmp_path/'old.npz')}}}
    root=tmp_path/'new';allowed=r.payload_allowlist(plan,root)
    assert allowed=={str(tmp_path/'features.npz'),str(tmp_path/'targets.npz'),
        str(root/'INITIAL.pt'),str(root/'WHOLE_TRAIN_INITIAL_LOGITS.npz'),str(root/'COHORT_INITIAL_LOGITS.npz')}
    with pytest.raises(RuntimeError,match='PAYLOAD_PATH_FORBIDDEN'):
        r.o.development_io_audit(allowed,'open',(str(tmp_path/'old.pt'),'r',0))


@pytest.mark.parametrize('mutation',['model_state_sha256','RNG_sha256','named_modes','nonpersistent_buffers_sha256','grad_none'])
def test_immutable_gate_rejects_mutation_even_when_optimizer_absent(mutation):
    before={'model_state_sha256':'a','RNG_sha256':'b','named_modes':{'':True,'head':True},
        'nonpersistent_buffers_sha256':'c','grad_none':True,'optimizer_exists':False}
    assert all(r.require_same_state(before,copy.deepcopy(before)).values())
    after=copy.deepcopy(before)
    if mutation=='named_modes':after[mutation]['head']=False
    elif mutation=='grad_none':after[mutation]=False
    else:after[mutation]='changed'
    with pytest.raises(ValueError,match='IMMUTABLE_STATE'):r.require_same_state(before,after)


def test_canonical_main_preflight_exercises_exact_flag_and_zero_payload_shape(monkeypatch,capsys,tmp_path):
    binding={'path':str(r.PLAN),'sha256':'f'*64};calls=[]
    monkeypatch.setattr(r.sys,'argv',['initial','--v3-m5-side-mean-initial-plan-sha256','f'*64,'--preflight'])
    monkeypatch.setattr(r.guard,'require_native_v3_m5_side_mean_initial_execution',lambda **kw:calls.append(kw))
    monkeypatch.setattr(r,'inspect',lambda sha,admitted:({'physical_input_identity':{'candidate':True}},binding,{'path':'policy','sha256':'e'*64},{}))
    monkeypatch.setattr(r,'ROOT',tmp_path/'absent')
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    r.main();value=json.loads(capsys.readouterr().out)
    assert calls==[{'plan_sha256':'f'*64}]
    assert value['status']==r.STATUS_PREFLIGHT and value['plan']==binding
    assert value['models']==value['optimizers']==value['payloads_decoded']==0
    assert value['CUDA_initialized']is value['CLAIM_created']is False


def test_input_role_merge_rejects_collision_and_preserves_parent_binding():
    original={'dataset':{'path':'/dataset.json','sha256':'a'*64}}
    assert r.merge_inputs(original,{'m5_side_mean_initial_design':{'path':'/new.json','sha256':'b'*64}})['dataset']==original['dataset']
    with pytest.raises(ValueError):r.merge_inputs(original,{'dataset':{'path':'/wrong.json','sha256':'c'*64}})


def _metadata_fixture(monkeypatch):
    head='a'*40;old_runtime={'source_commit':'b'*40,'physical_windows_boot_id':'old','wsl_boot_id':'old',
        'gpu':{'name':'qualifiedGPU'},'library_versions':{'torch':'qualifiedVersion'}}
    runtime={**old_runtime,'source_commit':head,'physical_windows_boot_id':'fresh','wsl_boot_id':'fresh'}
    old={'inputs':{},'initial_reference':{'initial_only':True},'model_contract':{'legacy':True},'selection':{}}
    value={'metadata':{'runtime':old_runtime},'original_producer':{'plan':{'path':'/original.json','sha256':'d'*64}},
        'legacy_original':old,'recipe':{'train_batch_rows':96},'schedule':{},'model_contract':{},
        'training_objective':'M5_side_mean','training_objective_contract':{},
        'legacy_prior_and_score_objective_contract':{},'physical_input_identity':{}}
    source={'source_owners':{**{k:'e'*64 for k in r.o.GUARDS},**{'source'+str(i)+'.py':'e'*64 for i in range(102)}}}
    design={'scope':'synthetic INITIAL only'}
    monkeypatch.setattr(r,'final_metadata',lambda:value)
    monkeypatch.setattr(r,'read',lambda binding:source if binding==r.SOURCE_QUALIFICATION else design)
    monkeypatch.setattr(r,'ref',lambda path:{'path':str(path),'sha256':'e'*64})
    monkeypatch.setattr(r.subprocess,'check_output',lambda command,**kw:head+'\n'if kw.get('text')else b'oldguards')
    monkeypatch.setattr(r.guard,'native_v3_m5_side_mean_initial_guard_source_bridge',lambda *a,**kw:{'PASS':True})
    monkeypatch.setattr(r.core,'future_cuda_require_runtime',lambda runtime:None)
    return runtime


def test_metadata_plan_allows_fresh_head_and_boot_only_with_same_numerical_runtime(monkeypatch):
    runtime=_metadata_fixture(monkeypatch);plan=r.build_plan(runtime)
    assert plan['metadata']['runtime']==plan['physical_metadata']['runtime']==runtime
    assert plan['source_commit']==runtime['source_commit']
    assert plan['recipe']==r.initial_owner.SEG_RECIPE
    assert plan['recipe']['batch_rows']==256 and plan['training_recipe']['train_batch_rows']==96
    assert len(plan['source_owners'])==107 and plan['initial_reference']is None


@pytest.mark.parametrize('defect',['gpu','library_versions','source_commit'])
def test_metadata_plan_rejects_numerical_runtime_or_current_head_mismatch(monkeypatch,defect):
    runtime=_metadata_fixture(monkeypatch);runtime[defect]={'changed':True}if defect!='source_commit'else'c'*40
    with pytest.raises(ValueError,match='RUNTIME_COMPATIBILITY|FROZEN_SOURCE_RUNTIME'):r.build_plan(runtime)


@pytest.mark.parametrize('defect',[None,'model','rng','NP','mode','grad'])
def test_forward_state_checks_run_before_owner_cleanup_can_hide_rng_or_modes(monkeypatch,defect):
    marker={'rng':0};monkeypatch.setattr(r.core,'training_rng',lambda:dict(marker))
    model=torch.nn.Sequential(torch.nn.Linear(2,1),torch.nn.Dropout(.1))
    model.register_buffer('nonpersistent_probe',torch.tensor([1.]),persistent=False)
    before=r.capture_state(model);persistent=set(model.state_dict());model.eval()
    if defect=='model':
        with torch.no_grad():model[0].weight.add_(1)
    elif defect=='rng':marker['rng']=1
    elif defect=='NP':model.nonpersistent_probe.add_(1)
    elif defect=='mode':model[1].train(True)
    elif defect=='grad':model[0].weight.grad=torch.zeros_like(model[0].weight)
    with torch.no_grad():
        if defect is None:assert all(r.forward_state_checks(model,before,persistent,check_model=True).values())
        else:
            with pytest.raises(ValueError,match='PRE_CLEANUP_FORWARD_STATE'):
                r.forward_state_checks(model,before,persistent,check_model=True)
