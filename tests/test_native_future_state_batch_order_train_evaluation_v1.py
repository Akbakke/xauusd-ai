"""CPU/source proofs for a single completed ordered checkpoint's TRAIN-only readout."""
import copy,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from gx1.audit import native_future_state_batch_order_train_evaluation_v1 as r
from tests.test_native_m5_side_mean_campaign_engine_v1 import TinyCampaign,cpu_rng,typed
from tests.test_native_future_state_batch_order_campaign_v1 import make_harness,step


def test_actual_completed_plan_metadata_keeps_target_and_only_TRAIN_payloads(monkeypatch):
    d=r.read(r.DESIGN);e=r.read(d['checkpoint']);producer=r.read(e['execution_plan'])
    monkeypatch.setattr(r,'source_qualification',lambda b:(d,{'source_owners':{}}))
    monkeypatch.setattr(np,'load',lambda *a,**kw:pytest.fail('metadata decoded NPZ'))
    p=r.build_plan(producer['metadata']['runtime'],typed('q'))
    assert p['metadata']['target_contract']==producer['metadata']['target_contract']==p['physical_metadata']['target_contract']
    model=SimpleNamespace(training_objective='M5_side_mean',research_objective=p['model_contract'])
    assert r.core.future_cuda_training_objective_kwargs(model,p)=={'training_objective':'M5_side_mean'}
    assert set(p['payload_stat'])=={'feature_archive','target_arrays','checkpoint'}
    assert p['inputs']['target_arrays']==producer['inputs']['target_arrays']and 'development_VAL_targets'not in p['inputs']
    assert p['limits']['model_forwards']==1385 and p['limits']['target_archive_loads']==1 and p['limits']['truth_fields_decoded']==14
    assert p['limits']['development_VAL_context_rows']==p['limits']['development_VAL_forward_rows']==0
    assert p['archive_names']==['CANDIDATE_TRAIN_LOGITS.npz']and p['shared_feature_archive_contains_development_rows']is True
    assert p['campaign_continuation_authorized']is p['training_authorized']is p['optimizer_authorized']is p['calibration_fit_authorized']is False
    gate=r.gate_plan(typed('readonly'),admitted=True)
    assert gate['evaluation_authorized']is True and gate['development_VAL_authorized']is gate['training_authorized']is gate['optimizer_authorized']is gate['main_fit_authorized']is False


def test_actual_qualified_factory_helper_receives_complete_state(cpu_rng):
    h=TinyCampaign(cpu_rng);contract={'same_model':'tiny'};h.model.training_objective='M5_side_mean';h.model.research_objective=contract
    state={'technical_only':True,'plan':{'model_contract':contract},'initial_reference':{'model_state_sha256':r.core.state_sha(h.model.state_dict()),'rng_sha256':r.core.state_sha(r.core.training_rng())},
        'saved_initial_outside':r.engine.qualified.outside_state(h.model),'fresh':None,'observer':None}
    r.engine.qualified.require_fresh(h.model,h.optimizer,state)
    assert state['fresh']is not None and state['observer']is not None and not h.optimizer.state


@pytest.fixture
def ordered(cpu_rng):
    h=make_harness(cpu_rng);h.state['qualification_only']=False;step(h,0);step(h,1);cp=copy.deepcopy(h.make(2))
    envelope={'proof':r.train.checkpoint_proof(cp),'original_plan':h.original};checked={'envelope':envelope,'capsule':cp['scores']['campaign_state'],'state':h.state}
    p={'initial_score':h.initial_score,'metadata':{'trajectory':h.trajectory},'canonical_schedule':h.canonical,'batch_order':h.order}
    return SimpleNamespace(h=h,cp=cp,checked=checked,plan=p,t=cpu_rng)


def test_real_ordered_restore_then_no_grad_forward_preserves_all10(ordered):
    x=ordered;dest=TinyCampaign(x.t);proof=r.train.checkpoint_proof(x.cp)
    make=r.previous.restore_for_scoring(dest.model,dest.optimizer,x.cp,x.checked,x.plan,x.h.runtime,batch_order=x.h.order)
    dest.model.eval()
    with x.t.no_grad():out=dest.model(x.t.tensor([[1.,.5],[.5,1.]]))
    dest.model.train(True)
    assert out.shape==(2,1)and r.train.checkpoint_proof(make(2))==proof
    assert all(float(v['step'])==2 for v in dest.optimizer.state.values())


@pytest.mark.parametrize('fault',['missing_order','different_order','different_plan_order','wrong_prefix'])
def test_ordered_restore_rejects_binding_before_parameter_copy(ordered,fault):
    x=ordered;dest=TinyCampaign(x.t);before=r.core.state_sha(dest.model.state_dict());order=x.h.order;cp=copy.deepcopy(x.cp);p=copy.deepcopy(x.plan);checked=copy.deepcopy(x.checked)
    if fault=='missing_order':order=None
    elif fault=='different_order':order=copy.deepcopy(order);order['private_seed']+=1
    elif fault=='different_plan_order':p['batch_order']=None
    else:
        cp['steps'][0]['full_clock_binding']['full_batch_index']+=1;checked['envelope']['proof']=r.train.checkpoint_proof(cp)
    with pytest.raises(ValueError):r.previous.restore_for_scoring(dest.model,dest.optimizer,cp,checked,p,x.h.runtime,batch_order=order)
    assert r.core.state_sha(dest.model.state_dict())==before


def test_actual_three_owner_projection_preserves_shared_legacy_restore():
    proof=r.operational_source_bridge()
    assert proof['shared_restore']['default_legacy_reverse_byte_exact']is True
    assert proof['guard']['old_guard_routes_preserved']is True


def test_shared_restore_projection_rejects_other_numeric_owner_change(tmp_path,monkeypatch):
    name='gx1/audit/native_future_state_accuracy_bias_evaluation_v1.py';p=tmp_path/name;p.parent.mkdir(parents=True);p.write_text((r.REPO/name).read_text().replace('def evaluate(','def unqualified_evaluate(',1))
    monkeypatch.setattr(r,'REPO',tmp_path)
    with pytest.raises(ValueError,match='RESTORE_REVERSE_BYTE_EXACT'):r.operational_source_bridge()


def test_paired_archive_masks_are_evaluated_once_and_exclude_singleton(monkeypatch,tmp_path):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    n=3;known=np.ones((n,5),np.bool_);truth={'side_up':known,'activity':known,'issue_ns':np.arange(n,dtype=np.int64),'target_start_ns':np.zeros((n,5),np.int64)}
    context={'source_rows':np.arange(n,dtype=np.int64),'truth':truth,'target_contract':{}};calls=[]
    def masks(*a,**kw):calls.append(kw);return {'side':known,'activity':known,'singleton':known}
    monkeypatch.setattr(objective,'_native_future_state_truth',masks)
    outputs={k:np.zeros((n,5),np.float32)for k in('side_logits','activity_logits')}
    arrays,selected=r.previous.paired_arrays(context,outputs,123)
    assert len(calls)==1 and set(selected)=={'side','activity'}and arrays['side_mask']is known
    def publish(root,name,value):
        p=Path(root)/name;p.write_bytes(value);return r.ref(p)
    monkeypatch.setattr(r.o,'development_publish',publish);counts={'logit_archive_writes':0,'logit_archive_readbacks':0}
    b=r.o.development_logits(tmp_path,'CANDIDATE_TRAIN',truth['issue_ns'],arrays,counts)
    with np.load(b['path'],allow_pickle=False)as saved:
        assert set(saved.files)=={'issue_ns','source_rows','target_start_ns','side_logits','activity_logits','side_up','activity','side_mask','activity_mask'}
        assert np.array_equal(saved['side_mask'],known)
    assert counts=={'logit_archive_writes':1,'logit_archive_readbacks':1}


def publish(p,value):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,sort_keys=True)+'\n');return r.ref(p)


@pytest.fixture
def source_fixture(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();e=tmp_path/'e';monkeypatch.setattr(r,'REPO',repo);monkeypatch.setattr(r,'E',e)
    oldnames=['gx1/audit/native_future_state_accuracy_bias_evaluation_v1.py','gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','gx1/models/unchanged.py'];owners={};before={}
    for name in oldnames+sorted(r.NEW_OWNERS):
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# '+name+'\n');owners[name]=r.ref(p)['sha256']
    for name in oldnames[:3]:
        p=e/'SOURCE_BEFORE'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((repo/name).read_bytes());before[name]=r.ref(p)
    prior=publish(e/'prior.json',{'source_owners':{n:owners[n]for n in oldnames}});d=publish(e/'design.json',{'previous_source_qualification':prior,'before_source':before});monkeypatch.setattr(r,'DESIGN',d)
    bridge={'independent_exact_projection':True};monkeypatch.setattr(r,'operational_source_bridge',lambda:bridge)
    receipt=publish(e/'tests.json',{'passing':True});q={'schema_version':'gx1_native_ta_frozen_train_readout_source_qualification_v1','status':'PASS_SOURCE_ONLY','source_design':d,'previous_source_qualification':prior,
        'source_owners':owners,'operational_source_bridge':bridge,'focused_tests':{'passed':1,'failed':0,'exit_code':0,'receipts':[receipt]},'forbidden_attempt_counts':dict.fromkeys(r.previous.ZERO_TRAPS,0)}
    return SimpleNamespace(q=q,publish=lambda:publish(e/'SOURCE_QUALIFICATION.json',q))


def test_exact_source_qualification_inventory(source_fixture):
    x=source_fixture;assert r.source_qualification(x.publish())[1]==x.q


@pytest.mark.parametrize('fault',['missing_test','changed_model','wrong_hash','wrong_bridge','PTdecode','boolCUDA','failed_test'])
def test_source_qualification_rejects_unqualified_mutation_or_payload_attempt(source_fixture,fault):
    x=source_fixture
    if fault=='missing_test':x.q['source_owners'].pop('tests/test_native_future_state_batch_order_train_evaluation_v1.py')
    elif fault=='changed_model':x.q['source_owners']['gx1/models/unchanged.py']='0'*64
    elif fault=='wrong_hash':x.q['source_owners']['scripts/gx1_capped_run.sh']='0'*64
    elif fault=='wrong_bridge':x.q['operational_source_bridge']={}
    elif fault=='PTdecode':x.q['forbidden_attempt_counts']['PT_checkpoint_decodes']=1
    elif fault=='boolCUDA':x.q['forbidden_attempt_counts']['CUDA_initializations']=False
    else:x.q['focused_tests']['failed']=1
    with pytest.raises(ValueError):r.source_qualification(x.publish())

