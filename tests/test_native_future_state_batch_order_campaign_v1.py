"""Exact order, default-source parity, genuine CPU cold restore and same-forward reporting."""
import copy,hashlib,io,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from gx1.audit import native_future_state_batch_order_campaign_v1 as r
from tests.test_native_m5_side_mean_campaign_engine_v1 import TinyCampaign,cpu_rng,typed


def canonical():
    digest=lambda x:hashlib.sha256(str(x).encode()).hexdigest()
    return r.engine.train.seal({'rows':354550,'batches_per_pass':3694,'logical_batches':3694,'batch_rows':96,'passes':1,
        'drop_last':False,'shuffle':False,'update_flags':[True]*3694,
        'batch_source_rows_sha256':[digest(i)for i in range(3694)],'batch_issue_ns_sha256':[digest(i+3694)for i in range(3694)]})


def test_exact_private_P_repeated_keeps_global_RNG_membership_and_tail():
    c=canonical();before=r.core.state_sha(np.random.get_state());order=r.batch_order(c);ids=order['logical_original_batch_ids']
    assert r.engine.require_batch_order(order,c)==order and r.core.state_sha(np.random.get_state())==before
    assert ids[:3694]==ids[3694:]and sorted(ids[:3694])==list(range(3694))
    assert sum(min(96,354550-i*96)for i in ids[:3694])==354550
    assert ids[:3694].count(3693)==1 and min(96,354550-3693*96)==22
    assert ids[:3694]!=list(range(3694))


@pytest.mark.parametrize('fault',['duplicate','different_second_pass','wrong_seed','wrong_clock','bool_index','wrong_seal'])
def test_invalid_order_is_rejected_before_any_model_or_payload(fault,monkeypatch):
    c=canonical();order=r.batch_order(c);ids=order['logical_original_batch_ids']
    if fault=='duplicate':ids[0]=ids[1]
    elif fault=='different_second_pass':ids[3694:3696]=ids[3694:3696][::-1]
    elif fault=='wrong_seed':order['private_seed']+=1
    elif fault=='wrong_clock':order['canonical_schedule_sha256']='0'*64
    elif fault=='bool_index':ids[0]=True
    else:order['contract_sha256']='0'*64
    if fault!='wrong_seal':order=r.engine.train.seal({k:v for k,v in order.items()if k!='contract_sha256'})
    with pytest.raises(ValueError):r.engine.require_batch_order(order,c)


def test_engine_additive_source_reverses_to_real_qualified_before_bytes():
    d=r.read(r.DESIGN);name='gx1/audit/native_future_state_m5_side_mean_campaign_engine_v1.py'
    proof=r.engine.batch_order_engine_source_bridge(d['before_source'][name])
    assert proof['default_legacy_engine_reverse_byte_exact']is True and proof['inserted_blocks']==6
    assert proof['model_step_loss_optimizer_and_original_validation_unchanged']is True


def make_harness(t):
    h=TinyCampaign(t);h.canonical=canonical();h.order=r.batch_order(h.canonical)
    schedule=r.engine.campaign_schedule(h.canonical);schedule=r.engine.train.seal({**{k:v for k,v in schedule.items()if k!='contract_sha256'},'shuffle':True,'authorized_passes':2})
    h.trajectory=r.engine.train.seal({'schedule':schedule,'runtime_compatibility':h.runtime,'batch_order':h.order})
    h.state=r.engine.initial_state('tiny-order',qualification_only=True)
    r.engine.record_validation(h.state,.7,typed('baseline'),{'run_id':'tiny','name':'INITIAL.pt','cursor':0},baseline=True)
    def make(cursor):
        return r.engine.train.make_checkpoint(h.model,h.optimizer,trajectory=h.trajectory,original_plan_ref=h.original,lane='campaign',cursor=cursor,
            steps=copy.deepcopy(h.steps),scores={'INITIAL':h.initial_score,'campaign_state':r.engine.state_capsule(h.state)},producer_runtime=h.runtime)
    h.make=make
    return h


def step(h,j):
    t=h.torch;index=h.order['logical_original_batch_ids'][j];h.optimizer.zero_grad(set_to_none=True);h.model.train()
    x=t.tensor([[1.,.5],[.5,1.]])+index/3694
    loss=t.nn.functional.binary_cross_entropy_with_logits(h.model(x),t.ones((2,1)));loss.backward();h.optimizer.step();h.optimizer.zero_grad(set_to_none=True)
    binding={'logical_index':j,'full_batch_index':index,'rows':min(96,354550-index*96),'full_schedule_sha256':h.canonical['contract_sha256'],
        'source_rows_sha256':h.canonical['batch_source_rows_sha256'][index],'issue_ns_sha256':h.canonical['batch_issue_ns_sha256'][index]}
    h.steps.append({'logical_step':j+1,'skip_update':False,'full_clock_binding':binding})
    h.state.update(global_optimizer_updates=j+1,batch_in_epoch=j+1)


def test_genuine_dropout_AdamW_cold_next_ordered_batch_matches_all10(cpu_rng):
    h=make_harness(cpu_rng);step(h,0);c1=copy.deepcopy(h.make(1));stream=io.BytesIO();cpu_rng.save(c1,stream)
    saved=cpu_rng.load(io.BytesIO(stream.getvalue()),map_location='cpu',weights_only=True)
    step(h,1);expected=r.engine.train.checkpoint_proof(h.make(2));resumed=make_harness(cpu_rng)
    r.engine.validate_step_prefix(saved,h.canonical,batch_order=h.order)
    r.engine.train.strict_restore(resumed.model,resumed.optimizer,saved,trajectory=h.trajectory,original_plan_ref=h.original,
        expected_cursor=1,current_runtime=h.runtime,expected_state_proof=r.engine.train.checkpoint_proof(c1))
    resumed.state=r.engine.require_capsule(saved['scores']['campaign_state']);resumed.steps=copy.deepcopy(saved['steps']);step(resumed,1)
    assert r.engine.train.checkpoint_proof(resumed.make(2))==expected
    assert resumed.steps[-1]['full_clock_binding']['full_batch_index']==h.order['logical_original_batch_ids'][1]
    assert all(float(v['step'])==2 for v in resumed.optimizer.state.values())


def test_wrong_saved_physical_batch_prefix_rejected_before_parameter_copy(cpu_rng):
    h=make_harness(cpu_rng);step(h,0);cp=h.make(1);cp['steps'][0]['full_clock_binding']['full_batch_index']+=1
    before=r.core.state_sha(h.model.state_dict())
    with pytest.raises(ValueError,match='ORIGINAL_GLOBAL_PREFIX'):r.engine.validate_step_prefix(cp,h.canonical,batch_order=h.order)
    assert r.core.state_sha(h.model.state_dict())==before


def test_legacy_default_operation_budget_and_prefix_remain_available():
    c=canonical();ids=list(range(2));steps=[{'skip_update':False,'full_clock_binding':{'logical_index':j,'full_batch_index':j,'rows':96,
        'full_schedule_sha256':c['contract_sha256'],'source_rows_sha256':c['batch_source_rows_sha256'][j],'issue_ns_sha256':c['batch_issue_ns_sha256'][j]}}for j in ids]
    assert r.engine.validate_step_prefix({'steps':steps},c)is None
    p={'starting_cursor':0,'ending_cursor':2,'resume_phase':'BASELINE_VAL_PENDING','qualification_only':True,'qualification_VAL_rows':16,'parent_campaign_checkpoint':None}
    original=r.engine.operation_limits(p);reported=r.engine.operation_limits(p,validation_archive_count=1)
    assert {k:v for k,v in reported.items()if k not in('logit_archive_writes','logit_archive_readbacks')}=={k:v for k,v in original.items()if k not in('logit_archive_writes','logit_archive_readbacks')}
    assert original['logit_archive_writes']==0 and reported['logit_archive_writes']==reported['logit_archive_readbacks']==1


def test_actual_metadata_builds_only_bounded_reference_without_payloads(monkeypatch):
    d=r.read(r.DESIGN);base=r.read(d['parent_MAIN_plan']);runtime=base['metadata']['runtime'];q={'source_owners':{}}
    monkeypatch.setattr(r,'source_qualification',lambda binding:(d,q))
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('payload decode'))
    p=r.build_plan('qualification_reference',runtime,typed('q'),run_id='NATIVE_TA_BATCH_ORDER_QUAL_REFERENCE_20261130_002')
    assert p['starting_cursor']==0 and p['ending_cursor']==2 and p['qualification_only']is True
    assert p['limits']['model_forwards']==3 and p['limits']['optimizer_steps']==2 and p['limits']['checkpoint_writes']==3
    assert p['validation_archive_count']==0 and p['archive_names']==[]and p['authorized_optimizer_updates']==7388
    assert p['batch_order']==p['metadata']['trajectory']['batch_order']and p['campaign_contract']['shuffle']is True


@pytest.mark.parametrize('role',['epoch','resume'])
def test_MAIN_never_accepts_a_technical_checkpoint(monkeypatch,role):
    d=r.read(r.DESIGN);base=r.read(d['parent_MAIN_plan']);monkeypatch.setattr(r,'source_qualification',lambda binding:(d,{'source_owners':{}}))
    def reject(binding,*,production):
        assert production is True;raise ValueError('technical checkpoint forbidden')
    monkeypatch.setattr(r,'require_checkpoint',reject)
    with pytest.raises(ValueError,match='technical checkpoint forbidden'):
        r.build_plan(role,base['metadata']['runtime'],typed('q'),run_id='NATIVE_TA_BATCH_ORDER_'+role.upper()+'_20261130_001',parent_checkpoint=typed('technical'))


def test_same_forward_validation_callback_writes_real_paired_archive_and_preserves_all10(cpu_rng,monkeypatch,tmp_path):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    h=make_harness(cpu_rng);t=cpu_rng;n=3;known=np.ones((n,5),np.bool_)
    truth={'side_up':np.zeros((n,5),np.bool_),'activity':known,'issue_ns':np.arange(n,dtype=np.int64)*300000000000+1767225600000000000,'target_start_ns':np.zeros((n,5),np.int64)}
    context={'source_rows':np.arange(n,dtype=np.int64),'target_contract':{},'fold_upper_ns':1782864000000000000,'truth':truth,
        'prior':{'per_task':{task:{tf:{'probabilities':[.5,.5]}for tf in('M5','M15','H1','H4','D1')}for task in('side','activity')}}}
    owner=SimpleNamespace(packet=lambda ctx,take:{'features':{'x':t.tensor([[1.,.5],[.5,1.],[1.,1.]])[take]},'truth':truth})
    class Wrapper(t.nn.Module):
        def __init__(self,model):super().__init__();self.model=model
        def forward(self,x):
            z=self.model(x).expand(-1,5);return {'side_logits':z,'activity_logits':z}
    model=Wrapper(h.model);counts={'model_forwards':0,'scoring_forwards':0,'development_VAL_forward_rows':0,'logit_archive_writes':0,'logit_archive_readbacks':0}
    def forward(model,features):counts['model_forwards']+=1;return model(features['x']),None,None
    monkeypatch.setattr(r.core,'future_cuda_forward',forward);monkeypatch.setattr(objective,'_native_future_state_truth',lambda *a,**k:{'side':known,'activity':known,'singleton':known})
    monkeypatch.setattr(r.engine,'CONTRACT',{**r.engine.CONTRACT,'VAL_rows':n})
    def publish(root,name,value):
        p=Path(root)/name;p.write_bytes(value if type(value)is bytes else(json.dumps(value,sort_keys=True)+'\n').encode());return r.ref(p)
    monkeypatch.setattr(r.o,'development_publish',publish)
    make=lambda cursor:r.engine.train.make_checkpoint(model,h.optimizer,trajectory=h.trajectory,original_plan_ref=h.original,lane='campaign',cursor=0,steps=[],scores={},producer_runtime=h.runtime)
    before=r.engine.train.checkpoint_proof(make(0));value=r.validation_evaluator(model,context,owner,make_checkpoint=make,cursor=0,counts=counts,root=tmp_path,label='BASELINE')
    assert value['metric']>0 and counts['model_forwards']==counts['scoring_forwards']==1 and counts['logit_archive_writes']==counts['logit_archive_readbacks']==1
    assert r.engine.train.checkpoint_proof(make(0))==before
    with np.load(tmp_path/'BASELINE_VAL_LOGITS.npz',allow_pickle=False)as pairs:
        assert set(pairs.files)=={'issue_ns','source_rows','target_start_ns','side_logits','activity_logits','side_up','activity','side_mask','activity_mask'}
        assert pairs['side_logits'].shape==(3,5)and np.array_equal(pairs['side_mask'],known)
    report=json.loads((tmp_path/'BASELINE_PAIRED_METRICS.json').read_text());assert report['metrics']['conditional_side_metrics']['per_TF']['M5']['known_count']==3



@pytest.fixture
def actual_reference_metadata(monkeypatch):
    d=r.read(r.DESIGN);base=r.read(d['parent_MAIN_plan'])
    monkeypatch.setattr(r,'source_qualification',lambda binding:(d,{'source_owners':{}}))
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('payload decode'))
    p=r.build_plan('qualification_reference',base['metadata']['runtime'],typed('q'),run_id=d['qualification']['run_ids']['QUAL_REFERENCE'])
    return p,base


def test_actual_core_step_entry_binds_target_from_real_plan_before_any_forward(actual_reference_metadata,monkeypatch):
    p,base=actual_reference_metadata;calls=[]
    model=SimpleNamespace(training_objective='M5_side_mean',research_objective=p['model_contract'],train=lambda:calls.append('train'))
    optimizer=SimpleNamespace(zero_grad=lambda **kw:calls.append('zero_grad'))
    class ReachedActualForward(Exception):pass
    def forward(*a,**kw):
        calls.append('forward_boundary')
        assert p['metadata']['target_contract']==base['metadata']['target_contract']==p['physical_metadata']['target_contract']
        raise ReachedActualForward
    monkeypatch.setattr(r.core,'future_cuda_forward',forward)
    with pytest.raises(ReachedActualForward):r.core.future_cuda_step(model,optimizer,{'features':{},'truth':{}},p,{},0)
    assert calls==['zero_grad','train','forward_boundary']
    # Exact failed001 shape must fail before even zero_grad/forward, never pass via mocks.
    bad=copy.deepcopy(p);del bad['metadata']['target_contract'];calls.clear()
    with pytest.raises(KeyError,match='target_contract'):r.core.future_cuda_step(model,optimizer,{'features':{},'truth':{}},bad,{},0)
    assert calls==[]


def test_actual_step_observer_entry_receives_target_from_real_plan(actual_reference_metadata,cpu_rng,monkeypatch):
    from gx1.audit import native_future_state_step_observer_v1 as observed
    p,base=actual_reference_metadata;seen=[]
    model=SimpleNamespace(training_objective='M5_side_mean',research_objective=p['model_contract'])
    class ReachedActualMaskOwner(Exception):pass
    def masks(*a,**kw):
        seen.append(kw['target_contract']);assert kw['target_contract']==base['metadata']['target_contract'];raise ReachedActualMaskOwner
    monkeypatch.setattr(observed.objective,'_native_future_state_truth',masks)
    output={'side_logits':cpu_rng.zeros((2,5),dtype=cpu_rng.float32)}
    loss={'contract_sha256':p['model_contract']['objective_contract_sha256']}
    owner=observed.NativeFutureStateStepObserver()
    with pytest.raises(ReachedActualMaskOwner):owner('forward_loss',model=model,optimizer=None,index=0,output=output,truth={},loss=loss,plan=p)
    assert seen==[base['metadata']['target_contract']]and owner.reports==[]and owner._pending is None
    bad=copy.deepcopy(p);del bad['metadata']['target_contract'];seen.clear()
    with pytest.raises(KeyError,match='target_contract'):observed.NativeFutureStateStepObserver()('forward_loss',model=model,optimizer=None,index=0,output=output,truth={},loss=loss,plan=bad)
    assert seen==[]
