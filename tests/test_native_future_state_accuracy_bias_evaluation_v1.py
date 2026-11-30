"""CPU proof of fixed-checkpoint scoring; terminal campaign state never changes."""
import copy,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from gx1.audit import native_future_state_accuracy_bias_evaluation_v1 as r
from tests.test_native_m5_side_mean_campaign_engine_v1 import TinyCampaign,cpu_rng,typed


def publish(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,sort_keys=True)+'\n');return r.ref(path)


def test_actual_fresh_factory_helper_receives_complete_technical_binding(cpu_rng):
    h=TinyCampaign(cpu_rng);contract={'fixed':'tiny model'};h.model.research_objective=contract;h.model.training_objective='M5_side_mean'
    before=r.engine.qualified.outside_state(h.model);initial={'model_state_sha256':r.core.state_sha(h.model.state_dict()),'rng_sha256':r.core.state_sha(r.core.training_rng())}
    state={'technical_only':True,'plan':{'model_contract':contract},'initial_reference':initial,'saved_initial_outside':before,'fresh':None}
    assert r.engine.qualified.require_fresh(h.model,h.optimizer,state)==before
    assert state['observer']is not None and not h.optimizer.state


@pytest.fixture
def terminal(cpu_rng,monkeypatch):
    h=TinyCampaign(cpu_rng);h.segment();h.segment();h.segment();cp,envelope,_=h.saved['EPOCH003_COMPLETE.pt']
    assert cp['scores']['campaign_state']['phase']=='EARLY_STOP'
    envelope['original_plan']=h.original;checked={'envelope':envelope,'capsule':cp['scores']['campaign_state'],'state':h.state}
    plan={'initial_score':h.initial_score,'metadata':{'trajectory':h.trajectory},'canonical_schedule':{'toy_but_authenticated':True}}
    monkeypatch.setattr(r.engine,'validate_step_prefix',lambda actual,canonical:None if actual['steps']==cp['steps']and canonical==plan['canonical_schedule']else pytest.fail('wrong original prefix'))
    return SimpleNamespace(h=h,cp=cp,checked=checked,plan=plan,t=cpu_rng)


def test_terminal_EARLY_STOP_genuine_full10_restore_and_read_only_forward(terminal):
    x=terminal;fresh=TinyCampaign(x.t);proof=r.train.checkpoint_proof(x.cp);capsule=copy.deepcopy(x.cp['scores']['campaign_state'])
    make=r.restore_for_scoring(fresh.model,fresh.optimizer,x.cp,x.checked,x.plan,x.h.runtime)
    fresh.model.eval()
    with x.t.no_grad():output=fresh.model(x.t.tensor([[1.,.5],[.5,1.]]))
    fresh.model.train(True)
    assert output.shape==(2,1)and r.train.checkpoint_proof(make(6))==proof
    assert x.cp['scores']['campaign_state']==capsule and capsule['phase']=='EARLY_STOP'
    assert all(float(slot['step'])==6 for slot in fresh.optimizer.state.values())


@pytest.mark.parametrize('fault',['proof','origin','scores','cursor','technical','runtime'])
def test_restore_rejects_wrong_checkpoint_binding_without_scoring(terminal,fault):
    x=terminal;cp=copy.deepcopy(x.cp);checked=copy.deepcopy(x.checked);live=x.h.runtime;fresh=TinyCampaign(x.t)
    if fault=='proof':checked['envelope']['proof']['model_state']='0'*64
    elif fault=='origin':cp['producer']['original_plan']=typed('other-origin')
    elif fault=='scores':cp['scores']['INITIAL']=typed('wrong-score')
    elif fault=='cursor':cp['position']['logical_cursor']+=1
    elif fault=='technical':checked['state']['qualification_only']=True
    else:live={'gpu':{'uuid':'different'},'library_versions':{}}
    with pytest.raises((ValueError,RuntimeError)):r.restore_for_scoring(fresh.model,fresh.optimizer,cp,checked,x.plan,live)


@pytest.mark.parametrize('mutate',[None,'RNG','buffer','optimizer'])
def test_same_VAL_forwards_capture_pairs_and_reject_precleanup_state_mutation(cpu_rng,monkeypatch,tmp_path,mutate):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    t=cpu_rng;h=TinyCampaign(t);truth={'side_up':np.zeros((3,5),np.bool_),'activity':np.ones((3,5),np.bool_)}
    known=np.ones((3,5),np.bool_);context={'source_rows':np.arange(3,dtype=np.int64),'target_contract':{},'fold_upper_ns':1}
    owner=SimpleNamespace(packet=lambda ctx,take:{'features':{'x':t.tensor([[1.,.5],[.5,1.],[1.,1.]])[take]},'truth':truth})
    monkeypatch.setattr(objective,'_native_future_state_truth',lambda *a,**k:{'side':known,'activity':known,'singleton':known})
    counts={'model_forwards':0,'scoring_forwards':0,'development_VAL_forward_rows':0}
    def forward(model,features):
        counts['model_forwards']+=1;logits=model(features['x']).expand(-1,5)
        if mutate=='RNG':t.rand(1)
        if mutate=='buffer':model.identity.add_(1)
        if mutate=='optimizer':h.optimizer.param_groups[0]['lr']*=2
        return {'side_logits':logits,'activity_logits':logits},None,None
    # Capture must be attached to the exact model forward; retain the real owner loop.
    class Output(t.nn.Module):
        def __init__(self,model):super().__init__();self.model=model
        def forward(self,x):
            z=self.model(x).expand(-1,5);return {'side_logits':z,'activity_logits':z}
    wrapped=Output(h.model)
    def genuine_forward(model,features):
        counts['model_forwards']+=1;result=model(features['x'])
        if mutate=='RNG':t.rand(1)
        if mutate=='buffer':h.model.identity.add_(1)
        if mutate=='optimizer':h.optimizer.param_groups[0]['lr']*=2
        return result,None,None
    monkeypatch.setattr(r.core,'future_cuda_forward',genuine_forward)
    monkeypatch.setattr(r.engine,'CONTRACT',{**r.engine.CONTRACT,'VAL_rows':3})
    monkeypatch.setattr(r.o,'development_publish',lambda root,name,value:typed(name))
    make=lambda cursor:r.train.make_checkpoint(wrapped,h.optimizer,trajectory=h.trajectory,original_plan_ref=h.original,lane='campaign',cursor=0,steps=[],scores={},producer_runtime=h.runtime)
    if mutate is not None:
        with pytest.raises(ValueError):r.score_validation(wrapped,context,owner,make=make,cursor=0,counts=counts,root=tmp_path,label='CHECK')
    else:
        before=r.train.checkpoint_proof(make(0));report,outputs=r.score_validation(wrapped,context,owner,make=make,cursor=0,counts=counts,root=tmp_path,label='CHECK')
        assert set(outputs)=={'side_logits','activity_logits'}and all(v.shape==(3,5)and v.dtype==np.float32 for v in outputs.values())
        assert counts=={'model_forwards':1,'scoring_forwards':1,'development_VAL_forward_rows':3}
        assert report['report']==typed('CHECK_VAL.json')and report['metric']>0 and r.train.checkpoint_proof(make(0))==before


def test_actual_truth_shape_singleton_not_passed_to_binary_metrics(monkeypatch):
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    a=np.ones((2,5),np.bool_);truth={'side_up':a,'activity':a,'target_start_ns':np.zeros((2,5),np.int64)}
    monkeypatch.setattr(objective,'_native_future_state_truth',lambda *a,**k:{'side':a0,'activity':a0,'singleton':a0})
    a0=a;context={'truth':truth,'source_rows':np.arange(2,dtype=np.int64),'target_contract':{}}
    outputs={k:np.zeros((2,5),np.float32)for k in('side_logits','activity_logits')}
    arrays,masks=r.paired_arrays(context,outputs,1)
    assert set(masks)=={'side','activity'}and set(arrays)=={'side_logits','activity_logits','side_up','activity','side_mask','activity_mask','source_rows','target_start_ns'}
    assert masks['side']is a and arrays['side_mask']is a


@pytest.fixture
def preflight(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();e=tmp_path/'e';e.mkdir();monkeypatch.chdir(repo);monkeypatch.setattr(r,'REPO',repo);monkeypatch.setattr(r,'E',e)
    d=publish(e/'design.json',{'stage':'native_accuracy_preparation'});monkeypatch.setattr(r,'DESIGN',d)
    runtime={'source_commit':'f'*40};p={'run_id':r.RUN_ID,'stage':r.RUN_ID.lower(),'output_root':'/home/andre2/GX1_RUNS/'+r.RUN_ID,
        'metadata':{'runtime':runtime},'source_qualification':typed('q'),'source_commit':'f'*40,'metadata_input_roles':[],'payload_stat':{}}
    binding=publish(repo/'configs/research'/(r.RUN_ID+'.json'),p);policy=dict.fromkeys(r.campaign.GLOBAL_FLAGS,False)
    policy.update(current_work={'active_stage':'native_accuracy_preparation','current_research_id':'native_accuracy_preparation'});policy[p['stage']]=r.gate_plan(binding)
    policyfile=repo/'policy.json';publish(policyfile,policy);monkeypatch.setattr(r.o,'POLICY',policyfile)
    monkeypatch.setattr(r,'build_plan',lambda *a:p);monkeypatch.setattr(r.subprocess,'check_output',lambda args,**kw:'work/gx1-current\n'if args[-1]=='--show-current'else'f'*40+'\n')
    monkeypatch.setattr(r.core,'collect_future_cuda_runtime_metadata',lambda:runtime);monkeypatch.setattr(r.core,'future_cuda_runtime_matches',lambda a,b:None if a==b else pytest.fail('runtime'))
    return SimpleNamespace(p=p,binding=binding,policy=policy,policyfile=policyfile)


def test_metadata_preflight_keeps_all_training_flags_closed_and_creates_no_root(preflight):
    x=preflight;v=r.inspect(plan_path=x.binding['path'],plan_sha256=x.binding['sha256'])
    assert v['preflight']is True and v['plan']==x.binding and not Path(x.p['output_root']).exists()


@pytest.mark.parametrize('fault',['trainingflag','wronggate','unusedauthority','snapshot'])
def test_preflight_rejects_open_or_mismatched_authority(preflight,fault):
    x=preflight
    if fault=='trainingflag':x.policy[r.campaign.GLOBAL_FLAGS[0]]=True
    elif fault=='wronggate':x.policy[x.p['stage']]['plan']=typed('other')
    elif fault=='unusedauthority':x.policy['native_other']={'remaining_invocations':1,'execution_authorized':True}
    else:publish(r.E/(r.RUN_ID+'_ADMITTED_POLICY.json'),x.policy)
    publish(x.policyfile,x.policy)
    with pytest.raises(ValueError):r.inspect(plan_path=x.binding['path'],plan_sha256=x.binding['sha256'])



@pytest.fixture
def source_fixture(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();e=tmp_path/'e';monkeypatch.setattr(r,'REPO',repo);monkeypatch.setattr(r,'E',e)
    names=['scripts/gx1_capped_run.sh','gx1/contracts/gx1_capped_execution_v1.py','gx1/models/unchanged.py']
    owners={}
    for name in names+sorted(r.NEW_OWNERS):
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# '+name+'\n');owners[name]=r.ref(p)['sha256']
    prior=publish(e/'prior.json',{'source_owners':{n:owners[n]for n in names}});before={}
    for name in names[:2]:
        p=e/'SOURCE_BEFORE'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((repo/name).read_bytes());before[name]=r.ref(p)
    design=publish(e/'SOURCE_DESIGN.json',{'previous_source_qualification':prior,'before_source':before});monkeypatch.setattr(r,'DESIGN',design)
    bridge={'strict_source_projection':True};monkeypatch.setattr(r,'operational_source_bridge',lambda:bridge)
    receipt=publish(e/'test.json',{'actual':'focused proof'})
    q={'schema_version':'gx1_native_ta_accuracy_bias_source_qualification_v1','status':'PASS_SOURCE_ONLY','source_design':design,
        'previous_source_qualification':prior,'source_owners':owners,'operational_source_bridge':bridge,
        'focused_tests':{'passed':1,'failed':0,'exit_code':0,'receipts':[receipt]},'forbidden_attempt_counts':dict.fromkeys(r.ZERO_TRAPS,0)}
    return SimpleNamespace(e=e,q=q,publish=lambda:publish(e/'SOURCE_QUALIFICATION.json',q))


def test_source_qualification_accepts_only_exact_evaluation_inventory(source_fixture):
    x=source_fixture;d,q=r.source_qualification(x.publish());assert q==x.q and d['previous_source_qualification']==q['previous_source_qualification']


@pytest.mark.parametrize('fault',['missing_test','changed_model','wrong_hash','wrong_bridge','nonzero_PT','bool_CUDA','failed_test'])
def test_source_qualification_rejects_unqualified_change_or_payload_attempt(source_fixture,fault):
    x=source_fixture
    if fault=='missing_test':x.q['source_owners'].pop('tests/test_native_future_state_accuracy_bias_evaluation_v1.py')
    elif fault=='changed_model':x.q['source_owners']['gx1/models/unchanged.py']='0'*64
    elif fault=='wrong_hash':x.q['source_owners']['scripts/gx1_capped_run.sh']='0'*64
    elif fault=='wrong_bridge':x.q['operational_source_bridge']={}
    elif fault=='nonzero_PT':x.q['forbidden_attempt_counts']['PT_checkpoint_decodes']=1
    elif fault=='bool_CUDA':x.q['forbidden_attempt_counts']['CUDA_initializations']=False
    else:x.q['focused_tests']['failed']=1
    with pytest.raises(ValueError):r.source_qualification(x.publish())


def test_entrypoint_installs_existing_M1_firewall_before_feature_model_imports():
    import ast
    tree=ast.parse(Path(r.__file__).read_text())
    install_index=next(i for i,n in enumerate(tree.body)if isinstance(n,ast.If)and any(isinstance(x,ast.Call)and isinstance(x.func,ast.Name)and x.func.id=='install_native_m5_direction_io_firewall'for x in ast.walk(n)))
    model_import=next(i for i,n in enumerate(tree.body)if isinstance(n,ast.ImportFrom)and n.module=='gx1.audit')
    assert install_index<model_import


def test_real_run_finally_preserves_first_failure_and_actual_firewall_denials(monkeypatch,tmp_path):
    from gx1.contracts import gx1_capped_execution_v1 as guard
    root=tmp_path/'scoring';binding=typed('scoring-plan');p={'output_root':str(root),'execution':{'internal_seconds':10},'inputs':{}}
    observed={'plan_value':p,'plan':binding,'live_runtime':{},'policy':typed('policy')}
    monkeypatch.setattr(guard,'require_native_ta_accuracy_bias_evaluation_execution',lambda **kw:{'evaluation_authority_granted':True})
    monkeypatch.setattr(r,'inspect',lambda **kw:observed);monkeypatch.setattr(r.sys,'addaudithook',lambda hook:None)
    monkeypatch.setattr(r.o,'development_publish',lambda directory,name,value:publish(Path(directory)/name,value))
    monkeypatch.setattr(r.campaign,'bookends',lambda *a:(dict.fromkeys(('HEAD','boots','inputs','plan','policy','sources'),True),{}))
    monkeypatch.setattr(r,'install_native_m5_direction_io_firewall',lambda:{'denied_attempts':1})
    def fail(*a,**kw):raise PermissionError('FIRST_REAL_FAILURE')
    monkeypatch.setattr(r,'evaluate',fail)
    with pytest.raises(RuntimeError,match='FIRST_REAL_FAILURE'):r.run(binding['path'],binding['sha256'])
    result=json.loads((root/'RESULT.json').read_text());terminal=json.loads((root/'TERMINAL.json').read_text())
    assert result['status']=='FAILED_CONSUMED'and result['firewall_denied_attempts']==1
    assert result['error']=='PermissionError: FIRST_REAL_FAILURE'and terminal['status']=='FAILED_CONSUMED'and terminal['exit_code']==1
