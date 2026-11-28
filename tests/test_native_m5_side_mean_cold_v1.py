"""Thin own-candidate prefix/cold bindings; no real payloads or model execution."""
import copy,io,json
from pathlib import Path

import numpy as np
import pytest
import torch

from gx1.audit import native_future_state_m5_side_mean_cold_v1 as r


def _prefix_fixture():
    prefix={'original_first_pass_schedule_sha256':'a'*64,'take_indices':[0,1],
        'cohort_takes':[list(range(96)),list(range(96,192))],'logical_step_rows':[96,96],
        'cohort_take_state_sha256_by_logical_batch':['b'*64,'c'*64],'update_flags':[True,True]}
    schedule={'contract_sha256':'a'*64,'logical_batches':216,'batches_per_pass':216,'batch_rows':96,
        'rows':20727,'drop_last':False,'source_rows_sha256':'d'*64,'issue_ns_sha256':'e'*64,
        **{k:copy.deepcopy(prefix[k])+copy.deepcopy(prefix[k])*107 for k in('cohort_takes','logical_step_rows','cohort_take_state_sha256_by_logical_batch','update_flags')}}
    return {'schedule':schedule},{'technical_prefix':prefix}


def test_two_prefix_steps_preserve_first_pass_positions_and_do_not_claim_full_pass():
    parent,design=_prefix_fixture();before=copy.deepcopy(parent);schedule=r.technical_schedule(parent,design)
    assert parent==before and schedule['logical_batches']==schedule['optimizer_updates']==2
    assert schedule['batches_per_pass']==216 and schedule['batch_rows']==96
    assert schedule['cohort_takes']==design['technical_prefix']['cohort_takes']
    assert r.train.position(schedule,2)=={'logical_cursor':2,'completed_passes':0,
        'next_batch_in_pass':2,'optimizer_updates':2,'skipped_batches':0}
    assert schedule['original_first_pass_schedule_sha256']==parent['schedule']['contract_sha256']


@pytest.mark.parametrize('defect',['take','rows','update','hash','owner','fake_full_pass'])
def test_prefix_rejects_changed_membership_support_identity_or_full_pass_claim(defect):
    parent,design=_prefix_fixture()
    if defect=='take':parent['schedule']['cohort_takes'][1][0]=195
    elif defect=='rows':parent['schedule']['logical_step_rows'][0]=95
    elif defect=='update':parent['schedule']['update_flags'][1]=False
    elif defect=='hash':parent['schedule']['cohort_take_state_sha256_by_logical_batch'][0]='f'*64
    elif defect=='owner':parent['schedule']['contract_sha256']='f'*64
    else:parent['schedule']['batches_per_pass']=2
    with pytest.raises(ValueError,match='PREFIX'):r.technical_schedule(parent,design)


@pytest.mark.parametrize('lane',['reference','cold'])
def test_exact_published_25_limits_have_only_two_reference_or_one_cold_update(lane):
    limits=r.operation_limits(lane);assert len(limits)==25
    n=2 if lane=='reference'else 1
    assert limits['model_forwards']==limits['backbone_forwards']==limits['readout_forwards']==limits['backward_calls']==limits['optimizer_steps']==n
    assert limits['checkpoint_writes']==limits['checkpoint_prepublication_loads']==limits['checkpoint_readbacks']==limits['checkpoint_receipt_writes']==n
    assert limits['model_constructions']==limits['optimizer_constructions']==limits['feature_cache_payload_loads']==limits['target_archive_loads']==1
    assert limits['truth_fields_decoded']==14 and limits['checkpoint_loads']==limits['model_restores']==limits['observer_records']==int(lane=='cold')
    assert all(limits[k]==0 for k in('autograd_calls','scoring_forwards','logit_archive_writes','logit_archive_readbacks','prior_fits','normalization_fits','CONTROL_VAL_TEST_rows','skipped_batches'))
    limits['model_forwards']=999;assert r.operation_limits(lane)['model_forwards']==n


@pytest.mark.parametrize('admitted',[False,True])
def test_gate_and_global_flags_match_real_technical_update_authority(admitted):
    binding={'path':'/reference.json','sha256':'a'*64};value=r.gate(binding,'reference',admitted)
    assert r.require_gate(value,binding,'reference',admitted)==value
    assert value['execution_authorized']is value['training_authorized']is value['optimizer_authorized']is admitted
    assert value['remaining_invocations']==int(admitted)and value['relaunch_allowed']is value['test_authorized']is value['spending_authorized']is False
    policy={k:(admitted if k in('training_enabled','native_training_enabled')else False)for k in r.o.DEV_FLAGS}
    r.validate_flags(policy,admitted)
    for key in r.o.DEV_FLAGS:
        with pytest.raises(ValueError):r.validate_flags({**policy,key:not policy[key]},admitted)
    with pytest.raises(ValueError,match='TYPED_GATE'):r.require_gate({**value,'remaining_invocations':True},binding,'reference',admitted)


def _proof():
    return {key:'a'*64 for key in('trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores')}


@pytest.mark.parametrize('changed',list(_proof()))
def test_cold_replay_requires_all_ten_proofs_before_publication(changed):
    expected=_proof();assert r.require_replay_proof(copy.deepcopy(expected),expected)==expected
    actual={**expected,changed:'b'*64}
    with pytest.raises(ValueError,match='C2_ALL10_BEFORE_WRITE'):r.require_replay_proof(actual,expected)


@pytest.mark.parametrize('defect',['NP','persistent_buffer','mode','grad','parameter_names'])
def test_outside_full10_checks_catch_np_modes_grad_and_binding_mutation(defect):
    model=torch.nn.Sequential(torch.nn.Linear(2,1),torch.nn.Dropout(.1))
    model.register_buffer('np_probe',torch.tensor([1.]),persistent=False)
    model.register_buffer('fixed_probe',torch.tensor([2.]))
    before=r.outside_state(model)
    # Weight updates are legitimate; only the outside-full10 invariants stay fixed.
    with torch.no_grad():model[0].weight.add_(1)
    assert all(r.require_outside(before,r.outside_state(model)).values())
    if defect=='NP':model.np_probe.add_(1)
    elif defect=='persistent_buffer':model.fixed_probe.add_(1)
    elif defect=='mode':model[1].eval()
    elif defect=='grad':model[0].weight.grad=torch.zeros_like(model[0].weight)
    else:model.register_parameter('extra',torch.nn.Parameter(torch.ones(1)))
    with pytest.raises(ValueError,match='OUTSIDE_FULL10_MUTATION'):r.require_outside(before,r.outside_state(model))


@pytest.mark.parametrize('lane',['reference','cold'])
def test_decoder_paths_exclude_initial_checkpoint_and_reference_C2(lane,tmp_path):
    root=tmp_path/lane;inputs={'feature_archive':{'path':str(tmp_path/'features.npz')},
        'target_arrays':{'path':str(tmp_path/'truth.npz')},r.PREFIX+'own_INITIAL_checkpoint':{'path':str(tmp_path/'INITIAL.pt')},
        r.PREFIX+'reference_checkpoint':{'path':str(tmp_path/'R1_CURSOR001.pt')}}
    plan={'lane':lane,'inputs':inputs};allowed=r.payload_allowlist(plan,root)
    assert str(tmp_path/'INITIAL.pt')not in allowed and str(tmp_path/'R1_CURSOR002.pt')not in allowed
    assert (str(tmp_path/'R1_CURSOR001.pt')in allowed)is(lane=='cold')
    # Source/reference checks may byte-hash accepted INITIAL, while its decoder remains closed.
    r.o.development_io_audit(r.hash_allowlist(plan,root),'open',(str(tmp_path/'INITIAL.pt'),'r',0))
    seen=[];loader=lambda file,*a,**kw:seen.append(file)
    for forbidden in('INITIAL.pt','R1_CURSOR002.pt'):
        with pytest.raises(ValueError,match='CHECKPOINT_DECODE_FORBIDDEN'):
            r.checked_checkpoint_load(loader,allowed,tmp_path/forbidden,weights_only=True)
    r.checked_checkpoint_load(loader,allowed,io.BytesIO(b'owned new checkpoint'),weights_only=True)
    assert len(seen)==1
    with pytest.raises(ValueError):r.checked_checkpoint_load(loader,allowed,io.BytesIO(),weights_only=False)
    with pytest.raises(ValueError,match='NPZ_DECODE_FORBIDDEN'):
        r.checked_numpy_load(loader,{str(tmp_path/'features.npz')},tmp_path/'unrelated.npz',allow_pickle=False)
    assert r.checked_numpy_load(lambda *a,**kw:'ok',{str(tmp_path/'features.npz')},tmp_path/'features.npz',allow_pickle=False)=='ok'


@pytest.mark.parametrize('lane',['reference','cold'])
def test_canonical_preflight_cli_uses_lane_and_exact_new_flag(monkeypatch,capsys,tmp_path,lane):
    binding={'path':str(r.PLANS[lane]),'sha256':'f'*64};calls=[]
    monkeypatch.setattr(r.sys,'argv',['cold','--v3-m5-side-mean-cold-plan-sha256','f'*64,'--lane',lane,'--preflight'])
    monkeypatch.setattr(r.guard,'require_native_v3_m5_side_mean_cold_execution',lambda **kw:calls.append(kw))
    monkeypatch.setattr(r,'inspect',lambda sha,lane,admitted:({'physical_input_identity':{'new':True}},binding,{},{}))
    monkeypatch.setattr(r,'ROOTS',{lane:tmp_path/'absent'})
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    r.main();value=json.loads(capsys.readouterr().out)
    assert calls==[{'plan_sha256':'f'*64,'lane':lane}]
    assert value['status']==r.STATUS_PREFLIGHT and value['lane']==lane and value['plan']==binding
    assert value['models']==value['optimizers']==value['payloads_decoded']==0
    assert value['CUDA_initialized']is value['CLAIM_created']is False


def test_backup_requires_separate_fsynced_readback_and_exact_member_coverage(monkeypatch):
    binding={'path':'/backup.json','sha256':'a'*64};manifest={'path':'/manifest.json','sha256':'b'*64};required={'path':'/R1/CURSOR001.pt','sha256':'c'*64}
    backup={'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True,
        'manifest':manifest,'manifest_sha256':'b'*64,'members_verified':1}
    value={'files':[required]};monkeypatch.setattr(r,'read',lambda x:backup if x==binding else value)
    assert r.require_backup(binding,[required])==backup
    value['files'][0]={**required,'sha256':'d'*64}
    with pytest.raises(ValueError,match='BACKUP_COVERAGE'):r.require_backup(binding,[required])
    value['files'][0]=required;backup['F_FULLFSYNC']=False
    with pytest.raises(ValueError,match='PHYSICAL_BACKUP'):r.require_backup(binding,[required])


def test_new_prefixed_bindings_cannot_overwrite_inherited_roles():
    old={'recovery_design':{'path':'/legacy.json','sha256':'a'*64}}
    assert r.merge_inputs(old,{r.PREFIX+'design':r.DESIGN})['recovery_design']==old['recovery_design']
    with pytest.raises(ValueError):r.merge_inputs(old,{'recovery_design':{'path':'/wrong.json','sha256':'b'*64}})


def _cold_builder_fixture(monkeypatch,tmp_path):
    parent,design=_prefix_fixture();head='c'*40;runtime={'source_commit':head,'gpu':{'name':'sameGPU'},'library_versions':{'torch':'same'}}
    old_owners={**{name:'e'*64 for name in r.o.GUARDS},**{'unchanged'+str(i)+'.py':'e'*64 for i in range(105)}}
    parent.update(source_owners=old_owners,metadata={'runtime':{**runtime,'source_commit':'old'}},
        model_contract={'training_objective':'M5_side_mean'},physical_input_identity={'candidate':True},
        training_recipe={'seed':20260911,'train_batch_rows':96},physical_metadata={'target_contract':{'target':True}},
        training_objective_contract={'new':True},legacy_prior_and_score_objective_contract={'legacy':True},
        selection={'rows':20727},inputs={})
    basis={name:{'path':'/'+name+'.json','sha256':'d'*64}for name in('accepted_INITIAL_plan','own_INITIAL_receipt','own_cohort_INITIAL_score','own_INITIAL_checkpoint')};design['basis']=basis
    owners={**old_owners,**{name:'e'*64 for name in(r.SELF,r.TEST,r.GUARD_TEST)}}
    trajectory=r.technical_trajectory(parent,design,owners,runtime)
    cp1=tmp_path/'R1_CURSOR001.pt';cp1.write_bytes(b'unit header only; never decoded')
    reference={'plan':{'path':'/R1.json','sha256':'a'*64},'result':{'path':'/R1_RESULT.json','sha256':'b'*64},
        'terminal':{'path':'/R1_TERMINAL.json','sha256':'b'*64},'claim':{'path':'/R1_CLAIM.json','sha256':'b'*64},
        'admitted_policy_snapshot':{'path':'/R1_POLICY.json','sha256':'b'*64},'final_backup':{'path':'/R1_FINAL.json','sha256':'b'*64},
        'plan_value':{'source_commit':head,'source_owners':owners,'metadata':{'trajectory':trajectory},'design':r.DESIGN},
        'receipts':{'1':{'checkpoint':{'path':str(cp1),'sha256':'b'*64}}},
        'value':{'report':{'checkpoint_receipts':{k:{'path':'/R1_CURSOR00'+k+'.json','sha256':'b'*64}for k in('1','2')}}}}
    value={'initial_plan':parent,'initial_receipt':{'initial_only':True},'refs':{r.PREFIX+'design':r.DESIGN}}
    monkeypatch.setattr(r,'final_metadata',lambda:value);monkeypatch.setattr(r,'read',lambda ref:design)
    monkeypatch.setattr(r,'ref',lambda path:{'path':str(path),'sha256':'e'*64})
    monkeypatch.setattr(r.subprocess,'check_output',lambda command,**kw:head+'\n'if kw.get('text')else b'old guards')
    monkeypatch.setattr(r.core,'future_cuda_require_runtime',lambda current:None)
    monkeypatch.setattr(r.guard,'native_v3_m5_side_mean_cold_guard_source_bridge',lambda *a,**kw:{'PASS':True})
    monkeypatch.setattr(r,'closed_reference',lambda:reference)
    monkeypatch.setattr(r,'operation_limits',lambda lane:{'fixed':True})
    return runtime,reference


def test_cold_builder_copies_authentic_reference_trajectory_without_its_extra_inputs(monkeypatch,tmp_path):
    runtime,reference=_cold_builder_fixture(monkeypatch,tmp_path);plan=r.build_plan('cold',runtime)
    assert plan['metadata']['trajectory']==reference['plan_value']['metadata']['trajectory']
    assert plan['metadata']['trajectory']is not reference['plan_value']['metadata']['trajectory']
    assert plan['schedule']==plan['metadata']['trajectory']['schedule']
    assert plan['recipe']['train_batch_rows']==96 and plan['training_objective']=='M5_side_mean'
    assert plan['metadata']['target_contract']==plan['physical_metadata']['target_contract']
    assert plan['reference_plan']==reference['plan']
    assert r.PREFIX+'reference_checkpoint'in plan['inputs']
    assert 'inputs'not in plan['metadata']['trajectory']


@pytest.mark.parametrize('defect',['trajectory','source_generation'])
def test_cold_builder_rejects_changed_reference_trajectory_or_source_generation(monkeypatch,tmp_path,defect):
    runtime,reference=_cold_builder_fixture(monkeypatch,tmp_path)
    if defect=='trajectory':reference['plan_value']['metadata']['trajectory']={**reference['plan_value']['metadata']['trajectory'],'changed':True}
    else:reference['plan_value']['source_commit']='d'*40
    with pytest.raises(ValueError,match='FROZEN_REFERENCE_GENERATION'):r.build_plan('cold',runtime)
