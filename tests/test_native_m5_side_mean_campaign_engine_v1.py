"""Campaign control contracts plus genuine tiny CPU AdamW/dropout cold parity."""
import copy,hashlib,io,random
from pathlib import Path
import numpy as np
import pytest
from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as r


def typed(name):return {'path':'/test/'+name,'sha256':hashlib.sha256(name.encode()).hexdigest()}


def fixture_state(*,epoch=1,batch=0,phase='TRAIN',bad=0,best=.5,best_epoch=0):
    state=r.initial_state('fixed-campaign')
    state.update(phase=phase,epoch=epoch,batch_in_epoch=batch,global_optimizer_updates=(epoch-1)*2+batch,
        completed_epochs=epoch if phase in({'EPOCH_COMPLETE'}|r.TERMINAL)else epoch-1,
        baseline_metric=.5,latest_metric=.5,best_metric=best,best_epoch=best_epoch,
        best_checkpoint={'locator':{'run_id':'origin','name':'INITIAL.pt'if best_epoch==0 else'EPOCH%03d_COMPLETE.pt'%best_epoch,
            'cursor':best_epoch*2},'receipt':typed('best')},bad_epochs=bad,
        VAL_history=[{'epoch':0,'metric':.5,'report':typed('baseline')}])
    return state


@pytest.mark.parametrize('metric,improved',[(.4998,True),(.4999,False),(.5,False),(.6,False)])
def test_predeclared_strict_min_delta_and_patience(metric,improved):
    state=fixture_state(batch=2,phase='VAL_PENDING',bad=2)
    locator={'run_id':'now','name':'EPOCH001_COMPLETE.pt','cursor':2}
    r.record_validation(state,metric,typed('epoch1'),locator,batches_per_epoch=2)
    assert state['bad_epochs']==(0 if improved else 3)
    assert state['phase']==('EPOCH_COMPLETE'if improved else'EARLY_STOP')
    assert state['best_epoch']==(1 if improved else 0)


@pytest.mark.parametrize('metric',[float('nan'),float('inf'),-1,True,None])
def test_nonfinite_or_untyped_val_does_not_advance_pending_state(metric):
    state=fixture_state(batch=2,phase='VAL_PENDING');before=copy.deepcopy(state)
    with pytest.raises(ValueError,match='FINITE_METRIC'):
        r.record_validation(state,metric,typed('epoch1'),{'run_id':'now','name':'EPOCH001_COMPLETE.pt','cursor':2},batches_per_epoch=2)
    assert state==before


def test_factory_baseline_is_real_initial_best_with_zero_bad_epochs():
    state=r.initial_state('fixed-campaign');published=[]
    def cp(name,s):published.append((name,r.state_capsule(s,batches_per_epoch=2)));return typed(name)
    result=r.execute_segment(state,ending_cursor=2,run_id='origin',step=lambda *a:None,
        validate=lambda baseline:{'metric':.5 if baseline else .6,'report':typed('baseline'if baseline else'epoch1')},
        checkpoint=cp,batches_per_epoch=2)
    assert published[0][0]=='INITIAL.pt'and published[0][1]['best_epoch']==0
    assert published[0][1]['bad_epochs']==0 and published[0][1]['best_checkpoint']['receipt']is None
    assert result['state']['best_checkpoint']['receipt']==typed('INITIAL.pt')
    assert result['state']['bad_epochs']==1 and result['state']['best_epoch']==0
    assert published[-2][1]['phase']=='VAL_PENDING'and published[-1][0]=='EPOCH001_COMPLETE.pt'


def test_pending_validation_recovery_has_zero_training_updates():
    state=fixture_state(batch=2,phase='VAL_PENDING');calls=[]
    result=r.execute_segment(state,ending_cursor=2,run_id='resume',
        step=lambda *a:pytest.fail('VAL_PENDING resumed a TRAIN step'),
        validate=lambda baseline:calls.append(baseline)or{'metric':.49,'report':typed('epoch1')},
        checkpoint=lambda name,s:typed(name),batches_per_epoch=2)
    assert calls==[False]and result['state']['global_optimizer_updates']==2 and result['state']['best_epoch']==1


@pytest.mark.parametrize('phase',['EARLY_STOP','MAX_EPOCHS'])
def test_terminal_campaign_never_starts_another_segment(phase):
    state=fixture_state(epoch=30 if phase=='MAX_EPOCHS'else 3,batch=2,phase=phase,bad=0 if phase=='MAX_EPOCHS'else 3)
    with pytest.raises(ValueError,match='NOT_TERMINAL'):
        r.execute_segment(state,ending_cursor=state['global_optimizer_updates'],run_id='bad',
            step=lambda *a:pytest.fail('terminal TRAIN'),validate=lambda *a:pytest.fail('terminal VAL'),
            checkpoint=lambda *a:pytest.fail('terminal CP'),batches_per_epoch=2)


def test_thirtieth_epoch_stops_without_thirty_first_even_when_improving():
    state=fixture_state(epoch=30,batch=2,phase='VAL_PENDING')
    r.record_validation(state,.4,typed('epoch30'),{'run_id':'last','name':'EPOCH030_COMPLETE.pt','cursor':60},batches_per_epoch=2)
    assert state['phase']=='MAX_EPOCHS'and state['completed_epochs']==30 and state['global_optimizer_updates']==60


@pytest.mark.parametrize('key,value',[('global_optimizer_updates',True),('epoch',0),('batch_in_epoch',3),('completed_epochs',9)])
def test_wrong_or_bool_cursor_state_is_rejected(key,value):
    state=fixture_state();state[key]=value
    with pytest.raises(ValueError,match='CAMPAIGN_'):r.validate_state(state,batches_per_epoch=2)


def test_prefix_qualification_does_not_claim_a_completed_epoch_or_repeat_val():
    state=fixture_state();state['qualification_only']=True;called=[]
    result=r.execute_segment(state,ending_cursor=1,run_id='technical',qualification_only=True,
        step=lambda *a:called.append(a),validate=lambda *a:pytest.fail('prefix VAL'),
        checkpoint=lambda name,s:typed(name),batches_per_epoch=2)
    assert called==[(0,0)]and result['status']=='TECHNICAL_PREFIX_COMPLETE'
    assert result['state']['completed_epochs']==0 and result['state']['phase']=='TRAIN'


def test_binding_validator_is_required_before_payload_model_or_context():
    with pytest.raises(ValueError,match='BINDING_VALIDATOR_REQUIRED'):
        r.run_segment({}, {}, {},root=Path('/not-created'),validation_owner=None)


@pytest.fixture
def cpu_rng(monkeypatch):
    import torch
    # Generic production checkpoint owner uses exactly its genuine CPU RNG keys.
    # Explicit empty CUDA topology prevents any CUDA initialization in this test.
    monkeypatch.setattr(torch.cuda,'device_count',lambda:0)
    monkeypatch.setattr(torch.cuda,'get_rng_state_all',lambda:[])
    monkeypatch.setattr(torch.cuda,'set_rng_state_all',lambda states:None if states==[]else pytest.fail('CUDA state'))
    monkeypatch.setattr(torch.cuda,'manual_seed_all',lambda *a:None)
    monkeypatch.setattr(torch.cuda,'_lazy_init',lambda:pytest.fail('CUDA initialized by CPU proof'))
    monkeypatch.setattr(r.core,'future_cuda_require_runtime',lambda runtime:None)
    random.seed(71);np.random.seed(71);torch.manual_seed(71)
    return torch


class TinyCampaign:
    def __init__(self,torch):
        self.torch=torch
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.backbone=torch.nn.Sequential(torch.nn.Linear(2,3),torch.nn.Dropout(.2))
                self.readout=torch.nn.Linear(3,1);self.register_buffer('identity',torch.tensor([7.]))
                torch.nn.init.zeros_(self.readout.weight);torch.nn.init.zeros_(self.readout.bias)
            def forward(self,x):return self.readout(self.backbone(x))
        self.model=Model();self.optimizer=torch.optim.AdamW(self.model.parameters(),lr=.01,weight_decay=.0001)
        self.state=r.initial_state('tiny-fixed-campaign');self.steps=[];self.saved={};self.events=[]
        self.original=typed('original-campaign.json');self.initial_score=typed('own-initial-TRAIN.json')
        schedule=r.train.seal({'logical_batches':60,'batches_per_pass':2,'passes':30,'update_flags':[True]*60})
        self.trajectory=r.train.seal({'schedule':schedule,'runtime_compatibility':{'gpu':{},'library_versions':{}}})
        self.runtime={'gpu':{},'library_versions':{}}
    def make(self,cursor):
        return r.train.make_checkpoint(self.model,self.optimizer,trajectory=self.trajectory,original_plan_ref=self.original,
            lane='campaign',cursor=cursor,steps=copy.deepcopy(self.steps),
            scores={'INITIAL':self.initial_score,'campaign_state':r.state_capsule(self.state,batches_per_epoch=2)},
            producer_runtime=self.runtime)
    def step(self,index,batch):
        t=self.torch;self.optimizer.zero_grad(set_to_none=True);self.model.train()
        x=t.tensor([[1.,.5],[.5,1.]])+batch*.1
        loss=t.nn.functional.binary_cross_entropy_with_logits(self.model(x),t.ones((2,1)))
        loss.backward();self.optimizer.step();self.optimizer.zero_grad(set_to_none=True)
        self.steps.append(r.compact_step({'logical_step':index+1,'loss':float(loss.detach()),'skip_update':False,
            'full_clock_binding':{'logical_index':index,'full_batch_index':batch,'rows':2,
                'full_schedule_sha256':'1'*64,'source_rows_sha256':str(batch)*64,'issue_ns_sha256':str(batch)*64}}))
        self.events.append(('step',index,batch))
    def validate(self,baseline):
        t=self.torch;cursor=self.state['global_optimizer_updates']
        before=r.train.checkpoint_proof(self.make(cursor));self.model.eval()
        with t.no_grad():
            # TRAIN pushes UP; this held-out toy deliberately prefers DOWN.
            logits=self.model(t.tensor([[1.,.5],[.5,1.]]))
            metric=float(t.nn.functional.binary_cross_entropy_with_logits(logits,t.zeros((2,1))))
        self.model.train()
        assert r.train.checkpoint_proof(self.make(cursor))==before
        self.events.append(('VAL',baseline,metric))
        epoch=0 if baseline else self.state['epoch']
        return {'metric':metric,'report':typed('fixed-evaluation-epoch-%d.json'%epoch)}
    def checkpoint(self,name,state):
        cp=self.make(state['global_optimizer_updates']);before=r.train.checkpoint_proof(cp)
        stream=io.BytesIO();self.torch.save(cp,stream)
        loaded=self.torch.load(io.BytesIO(stream.getvalue()),map_location='cpu',weights_only=True)
        assert r.train.checkpoint_proof(loaded)==before
        locator={'run_id':'same-logical-campaign','name':name,'cursor':state['global_optimizer_updates']}
        envelope={'schema_version':'gx1_native_m5_campaign_checkpoint_receipt_v1',
            'phase':state['phase'],'proof':before,'qualification_only':False,'locator':locator,
            'campaign_state_sha256':cp['scores']['campaign_state']['contract_sha256']}
        receipt=typed(name+'_CAMPAIGN.json');self.saved[name]=(loaded,envelope,receipt)
        self.events.append(('checkpoint',name,state['phase']))
        return receipt
    def segment(self):
        return r.execute_segment(self.state,ending_cursor=self.state['epoch']*2+(2 if self.state['phase']=='EPOCH_COMPLETE'else 0),
            run_id='same-logical-campaign',step=self.step,validate=self.validate,checkpoint=self.checkpoint,batches_per_epoch=2)
    def restore(self,saved):
        cp,envelope,receipt=saved;cursor=cp['position']['logical_cursor']
        state=r.require_campaign_checkpoint(cp,envelope,cp['scores']['campaign_state'],trajectory=self.trajectory,
            original_binding=self.original,initial_score=self.initial_score,expected_cursor=cursor,batches_per_epoch=2)
        r.train.strict_restore(self.model,self.optimizer,cp,trajectory=self.trajectory,original_plan_ref=self.original,
            expected_cursor=cursor,current_runtime=self.runtime,expected_state_proof=envelope['proof'])
        self.state=state;self.steps=copy.deepcopy(cp['steps'])
        assert r.train.checkpoint_proof(self.make(cursor))==envelope['proof']
        r.authenticate_selected_checkpoint(self.state,envelope['locator'],receipt)


def test_tiny_real_adamw_dropout_cold_resume_matches_early_stop_boundary_all10(cpu_rng):
    continuous=TinyCampaign(cpu_rng);continuous.segment()
    checkpoint=continuous.saved['EPOCH001_COMPLETE.pt']
    continuous.segment();expected=continuous.segment()
    proof=r.train.checkpoint_proof(continuous.make(6));expected_steps=copy.deepcopy(continuous.steps)
    resumed=TinyCampaign(cpu_rng);resumed.restore(checkpoint)
    assert resumed.state['completed_epochs']==1 and resumed.state['best_epoch']==0 and resumed.state['bad_epochs']==1
    resumed.segment();actual=resumed.segment()
    assert actual==expected
    assert resumed.state['phase']=='EARLY_STOP'and resumed.state['bad_epochs']==3 and resumed.state['best_epoch']==0
    assert resumed.steps==expected_steps and r.train.checkpoint_proof(resumed.make(6))==proof
    assert all(float(slot['step'])==6 for slot in resumed.optimizer.state.values())
    assert not cpu_rng.cuda.is_initialized()


def test_tiny_val_pending_resume_replays_validation_then_same_full10(cpu_rng):
    reference=TinyCampaign(cpu_rng);reference.segment();saved=reference.saved['EPOCH001_PRE_VAL.pt']
    expected=r.train.checkpoint_proof(reference.make(2));resumed=TinyCampaign(cpu_rng);resumed.restore(saved)
    assert resumed.state['phase']=='VAL_PENDING'
    result=resumed.segment()
    assert not any(e[0]=='step'for e in resumed.events)
    assert result['state']==reference.state and r.train.checkpoint_proof(resumed.make(2))==expected


@pytest.mark.parametrize('kind',['capsule','proof','terminal','qualification'])
def test_campaign_checkpoint_wrong_state_or_technical_promotion_rejected_before_copy(cpu_rng,kind):
    harness=TinyCampaign(cpu_rng);harness.segment();cp,envelope,receipt=copy.deepcopy(harness.saved['EPOCH001_COMPLETE.pt'])
    capsule=cp['scores']['campaign_state']
    if kind=='capsule':capsule['bad_epochs']=999
    elif kind=='proof':envelope['proof']['optimizer_state']='0'*64
    elif kind=='terminal':
        body={k:v for k,v in capsule.items()if k!='contract_sha256'};body.update(phase='EARLY_STOP',bad_epochs=3)
        capsule=r.train.seal(body);cp['scores']['campaign_state']=capsule
        envelope.update(phase='EARLY_STOP',campaign_state_sha256=capsule['contract_sha256'],proof=r.train.checkpoint_proof(cp))
    else:envelope['qualification_only']=True
    with pytest.raises(ValueError,match='CAMPAIGN_'):
        r.require_campaign_checkpoint(cp,envelope,capsule,trajectory=harness.trajectory,original_binding=harness.original,
            initial_score=harness.initial_score,expected_cursor=2,batches_per_epoch=2)


@pytest.mark.parametrize('mutation',[None,'RNG','buffer','optimizer'])
def test_real_cpu_val_forward_preserves_modes_rng_buffers_and_optimizer_or_rejects(cpu_rng,monkeypatch,mutation):
    from types import SimpleNamespace
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    t=cpu_rng;h=TinyCampaign(t);counts={'model_forwards':0,'scoring_forwards':0,'development_VAL_forward_rows':0}
    truth={'side_up':np.zeros((3,5),np.bool_),'activity':np.ones((3,5),np.bool_)};known=np.zeros((3,5),np.bool_);known[[0,2],0]=True
    context={'source_rows':np.arange(3),'fold_upper_ns':1782864000000000000,'target_contract':{}}
    owner=SimpleNamespace(packet=lambda ctx,take:{'features':{'x':t.tensor([[1.,.5],[.5,1.],[1.,1.]])[take]},'truth':truth})
    monkeypatch.setattr(objective,'_native_future_state_truth',lambda *a,**k:{'side':known,'activity':np.ones((3,5),np.bool_)})
    def forward(model,features):
        counts['model_forwards']+=1;logit=model(features['x']).expand(-1,5)
        if mutation=='RNG':t.rand(1)
        if mutation=='buffer':model.identity.add_(1)
        if mutation=='optimizer':h.optimizer.param_groups[0]['lr']*=2
        return {'side_logits':logit,'activity_logits':logit},None,None
    monkeypatch.setattr(r.core,'future_cuda_forward',forward)
    monkeypatch.setattr(r.o,'development_publish',lambda root,name,value:typed(name))
    before_modes={n:m.training for n,m in h.model.named_modules()}
    if mutation:
        with pytest.raises(ValueError,match='PRE_CLEANUP_FORWARD_STATE|FULL10_UNCHANGED'):
            r.evaluate_validation(h.model,context,owner,make_checkpoint=h.make,cursor=0,counts=counts,
                root=Path('/synthetic'),label='baseline',qualification_rows=3)
    else:
        result=r.evaluate_validation(h.model,context,owner,make_checkpoint=h.make,cursor=0,counts=counts,
            root=Path('/synthetic'),label='baseline',qualification_rows=3)
        assert result['metric']==pytest.approx(float(t.nn.functional.binary_cross_entropy_with_logits(t.zeros(2),t.zeros(2))))
        assert counts=={'model_forwards':1,'scoring_forwards':1,'development_VAL_forward_rows':3}
        assert {n:m.training for n,m in h.model.named_modules()}==before_modes


def test_operation_budget_matches_independent_full_clock_arithmetic():
    fresh={'starting_cursor':0,'ending_cursor':3694,'resume_phase':'BASELINE_VAL_PENDING',
        'qualification_only':False,'parent_campaign_checkpoint':None}
    limits=r.operation_limits(fresh)
    assert limits['optimizer_steps']==3694 and limits['model_forwards']==3694+2*137
    assert limits['feature_cache_payload_loads']==1 and limits['target_archive_loads']==2
    assert limits['checkpoint_writes']==1+14+1+1
    assert limits['development_VAL_forward_rows']==2*34934 and limits['CONTROL_VAL_TEST_rows']==34934
    assert r.checkpoint_names(fresh)[0]=='INITIAL.pt'and r.checkpoint_names(fresh)[-1]=='EPOCH001_COMPLETE.pt'
    pending={**fresh,'starting_cursor':3694,'ending_cursor':3694,'resume_phase':'VAL_PENDING','parent_campaign_checkpoint':typed('parent')}
    limits=r.operation_limits(pending)
    assert limits['optimizer_steps']==0 and limits['model_forwards']==137 and limits['checkpoint_writes']==1
    assert limits['checkpoint_loads']==limits['model_restores']==1
    technical={**fresh,'starting_cursor':0,'ending_cursor':2,'qualification_only':True,'qualification_VAL_rows':16}
    limits=r.operation_limits(technical)
    assert limits['optimizer_steps']==2 and limits['model_forwards']==3 and limits['checkpoint_writes']==3
    assert r.checkpoint_names(technical)==['INITIAL.pt','CURSOR000001.pt','CURSOR000002.pt']


def test_compact_step_preserves_required_prefix_and_discards_diagnostics():
    binding={'logical_index':3,'full_batch_index':1,'rows':96,'full_schedule_sha256':'a'*64,
        'source_rows_sha256':'b'*64,'issue_ns_sha256':'c'*64}
    record={'logical_step':4,'skip_update':False,'full_clock_binding':binding,'loss':.5,'gradient_norm_pre_clip':1.2}
    compact=r.compact_step(record)
    assert compact=={'logical_step':4,'skip_update':False,'full_clock_binding':binding}
    assert compact['full_clock_binding']is not binding and 'loss'in record
