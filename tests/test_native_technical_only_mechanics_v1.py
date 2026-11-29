"""Fixed two-step/one-step mechanics; fake IO/model, real clock/proof orchestration."""
import copy,io,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from gx1.audit import native_future_state_technical_only_mechanics_v1 as r


def _clock():
    rows=np.arange(354550,dtype=np.int64)*2+7
    issue=1609459200000000000+np.arange(354550,dtype=np.int64)*300000000000
    batches=r.core.all_score_batches(np.arange(354550,dtype=np.int64),96)
    c=r.train.seal({'schema_version':'fixture_full_clock','rows':354550,'batch_rows':96,
        'logical_batches':3694,'batches_per_pass':3694,'passes':1,'drop_last':False,'shuffle':False,
        'source_rows_sha256':r.core.digest(rows),'issue_ns_sha256':r.core.digest(issue),
        'batch_source_rows_sha256':[r.core.digest(rows[t])for t in batches],
        'batch_issue_ns_sha256':[r.core.digest(issue[t])for t in batches],'update_flags':[True]*3694})
    return {'source_rows':rows,'truth':{'issue_ns':issue}},c


def test_actual_full_clock_and_selected_last22_are_not_fabricated_prefix():
    context,c=_clock();b=r.validate_full_clock(context,c);s=r.technical_schedule(c)
    assert [len(b[i])for i in(0,3693)]==[96,22]and s['selected_full_batch_indices']==[0,3693]
    assert s['batch_source_rows_sha256']==[c['batch_source_rows_sha256'][i]for i in(0,3693)]
    assert r.train.position(s,2)=={'logical_cursor':2,'completed_passes':0,'next_batch_in_pass':2,
        'optimizer_updates':2,'skipped_batches':0}
    assert r.step_binding(c,1)['full_batch_index']==3693


@pytest.mark.parametrize('change',('middle_source','middle_issue','tail_hash','short_clock'))
def test_every_batch_is_checked_before_subset(change):
    context,c=_clock()
    if change=='middle_source':context['source_rows'][96*777]+=1
    elif change=='middle_issue':context['truth']['issue_ns'][96*777]+=1
    elif change=='tail_hash':c['batch_issue_ns_sha256'][-1]='f'*64
    else:context['source_rows']=context['source_rows'][:-1]
    with pytest.raises(ValueError,match='TA_MECH'):r.validate_full_clock(context,c)


@pytest.mark.parametrize('scope',r.SCOPES)
def test_fixed25_counts_and_no_learning_claim(scope):
    v=r.operation_limits(scope);n=2 if scope=='reference'else 1
    assert len(v)==25 and all(v[k]==n for k in('model_forwards','backbone_forwards','readout_forwards','backward_calls','optimizer_steps','checkpoint_writes','checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes'))
    assert v['observer_records']==v['checkpoint_loads']==v['model_restores']==int(scope=='cold')
    assert v['truth_fields_decoded']==14 and all(v[k]==0 for k in('CONTROL_VAL_TEST_rows','autograd_calls','scoring_forwards','logit_archive_writes','logit_archive_readbacks','prior_fits','normalization_fits','skipped_batches'))
    assert r.scope_contract(scope)['full_epoch']is False and r.scope_contract(scope)['technical_weights_never_MAIN_initializer']is True


@pytest.mark.parametrize('admitted',(False,True))
@pytest.mark.parametrize('scope',r.SCOPES)
def test_typed_gates_and_only_two_training_flags(monkeypatch,scope,admitted):
    d={'path':str(r.DESIGN_PATH),'sha256':'a'*64};monkeypatch.setattr(r,'execution_design',lambda scope:d)
    b={'path':str(r.PLANS[scope]),'sha256':'b'*64};g=r.gate(b,scope,admitted)
    assert r.require_gate(g,b,scope,admitted)==g and g['main_fit_authorized']is False
    p={k:(admitted if k in('training_enabled','native_training_enabled')else False)for k in r.o.DEV_FLAGS}
    r.validate_flags(p,admitted)
    with pytest.raises(ValueError):r.require_gate({**g,'remaining_invocations':True},b,scope,admitted)
    for k in r.o.DEV_FLAGS:
        with pytest.raises(ValueError):r.validate_flags({**p,k:not p[k]},admitted)


def test_absent_prospective_design_cannot_build_or_grant_model_authority(monkeypatch):
    monkeypatch.setattr(r,'read',lambda b:{})
    monkeypatch.setattr(r,'ref',lambda p:{'path':str(p),'sha256':'a'*64})
    with pytest.raises(ValueError,match='DESIGN_METADATA_NOT_READY'):r.execution_design('reference')


@pytest.mark.parametrize('scope',r.SCOPES)
def test_decoder_allowlist_excludes_initial_and_referenceC2(scope,tmp_path):
    p={'lane':scope,'inputs':{'feature_archive':{'path':str(tmp_path/'f.npz')},
        'target_arrays':{'path':str(tmp_path/'t.npz')},r.PREFIX+'reference_checkpoint1':{'path':str(tmp_path/'REF1.pt')},
        r.PREFIX+'reference_checkpoint2':{'path':str(tmp_path/'REF2.pt')},'INITIAL':{'path':str(tmp_path/'INITIAL.pt')}}}
    allowed=r.payload_allowlist(p,tmp_path/scope)
    assert str(tmp_path/'INITIAL.pt')not in allowed and str(tmp_path/'REF2.pt')not in allowed
    assert (str(tmp_path/'REF1.pt')in allowed)is(scope=='cold')
    for path in('INITIAL.pt','REF2.pt'):
        with pytest.raises(ValueError):r.checked_checkpoint_load(lambda *a,**k:None,allowed,tmp_path/path,weights_only=True)
    assert r.checked_checkpoint_load(lambda *a,**k:'own',allowed,io.BytesIO(),weights_only=True)=='own'


@pytest.mark.parametrize('key',('trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores'))
def test_replay_requires_all_ten_components(key):
    p={k:'a'*64 for k in('trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores')}
    assert r.require_replay_proof(p,copy.deepcopy(p))==p
    with pytest.raises(ValueError,match='C2_ALL10'):r.require_replay_proof({**p,key:'b'*64},p)


def _fake_flow(monkeypatch,tmp_path):
    context,c=_clock();objects={};rng=[0];models=[]
    monkeypatch.setattr(r.core,'state_sha',lambda x:r.train.seal({'value':x})['contract_sha256'])
    monkeypatch.setattr(r.core,'training_rng',lambda:{'fake_rng':rng[0]})
    monkeypatch.setattr(r.core,'future_cuda_seed_and_runtime',lambda p:rng.__setitem__(0,0))
    class Hooks:
        def __init__(self):self.hooks=[]
        def register_forward_pre_hook(self,hook):
            self.hooks.append(hook);return SimpleNamespace(remove=lambda:self.hooks.remove(hook))
    class Model(Hooks):
        def __init__(self):
            super().__init__();self.backbone=Hooks();self.readout=Hooks();self.value=0;self.training=True
            self.training_objective='M5_side_mean';self.research_objective={'candidate':'fresh_TA'};self.p=SimpleNamespace(grad=None)
        def parameters(self):return [self.p]
        def named_parameters(self):return [('p',self.p)]
        def named_buffers(self):return []
        def named_modules(self):return [('',self)]
        def state_dict(self):return {'weight':self.value}
    class Optimizer:
        def __init__(self,*a,**kw):self.state={}
        def state_dict(self):return copy.deepcopy({'state':self.state})
    def factory(**kw):
        m=Model();models.append(m);return m
    from gx1.contracts import market_state_ta_integrated_model_v1 as model_owner
    monkeypatch.setattr(model_owner,'build_native_future_state_model',factory)
    monkeypatch.setattr(torch.optim,'AdamW',Optimizer)
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda:0)
    def publish(root,name,value):
        path=str(root/name);objects[path]=copy.deepcopy(value);return {'path':path,'sha256':r.core.state_sha(value)}
    def read(b):return copy.deepcopy(objects[b['path']])
    monkeypatch.setattr(r,'read',read)
    monkeypatch.setattr(r,'ref',lambda path:{'path':str(path),'sha256':r.core.state_sha(objects[str(path)])})
    monkeypatch.setattr(r.o,'development_publish',publish)
    def checkpoint(root,name,cp,counts,binding):
        cpref=publish(root,name,cp)
        for k in('checkpoint_writes','checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes'):counts[k]+=1
        return publish(root,Path(name).stem+'.json',{'checkpoint':cpref,'proof':r.train.checkpoint_proof(cp),
            'producer_runtime':cp['producer']['runtime'],'producer_lane':cp['producer']['lane'],
            'original_plan':cp['producer']['original_plan'],'execution_plan':binding,
            'logical_cursor':cp['position']['logical_cursor'],'optimizer_updates':cp['position']['optimizer_updates']})
    monkeypatch.setattr(r.o,'development_checkpoint',checkpoint)
    monkeypatch.setattr(torch,'load',lambda path,**kw:read({'path':str(path)}))
    def restore(model,opt,cp,**kw):
        model.value=cp['model_state']['weight'];opt.state=copy.deepcopy(cp['optimizer_state']['state']);rng[0]=cp['rng_state']['fake_rng']
        return cp['position']
    monkeypatch.setattr(r.train,'strict_restore',restore)
    class Observer:
        def __init__(self):self._pending=None;self.reports=[]
    from gx1.audit import native_future_state_step_observer_v1 as observer_owner
    monkeypatch.setattr(observer_owner,'NativeFutureStateStepObserver',Observer)
    def step(model,opt,packet,plan,counts,index,observer=None):
        for obj in(model,model.backbone,model.readout):
            for hook in list(obj.hooks):hook()
        counts['optimizer_steps']+=1;counts['backward_calls']+=1;model.value+=1;opt.state['step']=model.value;rng[0]+=1
        if observer is not None:
            per={tf:{'activity_known':[21,19,10,0,0][j],'side_known':[11,9,10,0,0][j],
                'side_bias_gradient_denominator':11 if j==0 else 50,'bias_gradient_pre_clip':0,'bias_gradient_post_clip':0,
                'raw_side_bias_gradient_check':{'within_F32_bound':True}}for j,tf in enumerate(r.train.TF)}
            observer.reports.append({'rows':22,'A_b':50,'training_objective':'M5_side_mean','per_tf':per,
                'before_optimizer_step':{tf:{'AdamW':{'step':1}}for tf in r.train.TF},
                'after_optimizer_step':{tf:{'AdamW':{'step':2}}for tf in r.train.TF}})
        return {'logical_index':index,'rows':packet['rows'],'backbone_data_gradient_l2':int(index==1)}
    monkeypatch.setattr(r.core,'future_cuda_step',step)
    context.update(input_binding={'profile':'TA'},target_contract={'target':'V3'},truth_sha256='a'*64,normalization={},prior={})
    monkeypatch.setattr(r.o.adapter,'load_context',lambda meta:context)
    monkeypatch.setattr(r.o.adapter,'packet',lambda ctx,take:{'rows':len(take)})
    initial_state={'path':'/INITIAL_STATE.json','sha256':'b'*64};saved=r.outside_state(Model());objects[initial_state['path']]={'before':saved}
    base={'physical_metadata':{'input_binding':context['input_binding'],'target_contract':context['target_contract'],
        'truth_sha256':context['truth_sha256'],'architecture':{}},'canonical_schedule':c,
        'metadata':{'target_contract':context['target_contract'],'trajectory':r.train.seal({'schedule':r.technical_schedule(c)})},
        'initial_state':initial_state,'initial_reference':{'model_state_sha256':r.core.state_sha({'weight':0}),
            'rng_sha256':r.core.state_sha({'fake_rng':0})},'model_contract':{'candidate':'fresh_TA'},
        'recipe':{'optimizer':{}},'initial_score':{'path':'/INITIAL_SCORE.json','sha256':'c'*64},
        'execution':{'cuda_peak_reserved_bytes_max':100},'inputs':{}}
    binding={'path':'/REFERENCE.json','sha256':'d'*64}
    def reference():
        p={**copy.deepcopy(base),'lane':'reference','starting_cursor':0,'limits':r.operation_limits('reference')}
        return p,r.physical(p,binding,tmp_path/'reference',{'runtime':'fake'})
    def cold(report):
        cp1=read(report['checkpoint_receipts']['1'])['checkpoint']
        p={**copy.deepcopy(base),'lane':'cold','starting_cursor':1,'limits':r.operation_limits('cold'),
            'reference_plan':binding,'reference_cursor1_receipt':report['checkpoint_receipts']['1'],
            'reference_cursor2_receipt':report['checkpoint_receipts']['2'],
            'inputs':{r.PREFIX+'reference_checkpoint1':cp1}}
        return p,r.physical(p,{'path':'/COLD.json','sha256':'e'*64},tmp_path/'cold',{'runtime':'fake'})
    return SimpleNamespace(reference=reference,cold=cold,objects=objects,read=read,models=models,base=base)


def test_reference_two_updates_then_cold_tail_is_all10_bitexact_with_dynamic_modes(monkeypatch,tmp_path):
    f=_fake_flow(monkeypatch,tmp_path);rp,rr=f.reference();cp,cr=f.cold(rr)
    assert rr['counts']==r.operation_limits('reference')and cr['counts']==r.operation_limits('cold')
    assert rr['full_cursor2_proof']==cr['full_cursor2_proof']and cr['cold_replay_bit_exact']is True
    assert [r.read(x)['status']for x in(rr['state_invariants'],cr['state_invariants'])]==['PASS','PASS']
    assert len(r.read(cr['state_invariants'])['fresh']['named_modes'])==1
    assert r.read(cr['observations'])['logical_full_batch_indices']==[3693]
    assert len(r.read(rr['observations'])['reports'])==0 and len(r.read(cr['observations'])['reports'])==1
    assert rr['full_TRAIN_epoch_trained']is cr['full_TRAIN_epoch_trained']is False


def test_restore_failure_remains_original_when_STATE_publication_also_fails(monkeypatch,tmp_path):
    f=_fake_flow(monkeypatch,tmp_path);_,rr=f.reference()
    monkeypatch.setattr(r.train,'strict_restore',lambda *a,**kw:(_ for _ in()).throw(ValueError('ORIGINAL_RESTORE_FAILURE')))
    publish=r.o.development_publish
    def fail(root,name,value):
        if name=='STATE_INVARIANTS.json':raise RuntimeError('SECONDARY_STATE_FAILURE')
        return publish(root,name,value)
    monkeypatch.setattr(r.o,'development_publish',fail)
    with pytest.raises(ValueError,match='ORIGINAL_RESTORE_FAILURE'):f.cold(rr)


@pytest.mark.parametrize('scope',r.SCOPES)
def test_exact_metadata_preflight_cli(monkeypatch,capsys,tmp_path,scope):
    b={'path':str(r.PLANS[scope]),'sha256':'f'*64};calls=[]
    monkeypatch.setattr(r.sys,'argv',['mechanics',r.FLAG,'f'*64,'--mode',scope,'--preflight'])
    monkeypatch.setattr(r.guard,'require_native_v3_m5_technical_only_mechanics_execution',lambda **kw:calls.append(kw))
    monkeypatch.setattr(r,'inspect',lambda sha,scope,admitted:({'physical_input_identity':{'TA':True}},b,{},{}))
    monkeypatch.setattr(r,'ROOTS',{scope:tmp_path/'absent'})
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    r.main();value=json.loads(capsys.readouterr().out)
    assert calls==[{'plan_sha256':'f'*64,'scope':scope}]
    assert value['models']==value['optimizers']==value['payloads_decoded']==0 and value['CUDA_initialized']is value['CLAIM_created']is False


def _genuine_training_recipe():
    return {'seed':20260911,'train_batch_rows':96,'eval_batch_rows':256,'passes':1,
        'gradient_clip_norm':1.0,'checkpoint_every_optimizer_updates':256,'scheduler':None,
        'optimizer':{'amsgrad':False,'betas':[.9,.999],'capturable':False,'differentiable':False,
            'eps':1e-8,'foreach':None,'fused':None,'lr':.0001,'maximize':False,'weight_decay':.0001},
        'allocator_phase_policy':{'boundaries':'score_to_train_train_to_score_score_to_final_diagnostics_and_changed_diagnostic_shape',
            'function':'release_phase_allocator_cache','peak_reset':False,'per_step':False,'unused_cache_only':True}}


def _recipe_builder(monkeypatch):
    _,canonical=_clock();head='a'*40;recipe=_genuine_training_recipe()
    runtime={'source_commit':head,'gpu':{'same':True},'library_versions':{'same':True}}
    basis={k:{'path':'/fixture/'+k+'.json','sha256':'b'*64}for k in
        ('accepted_INITIAL_plan','own_INITIAL_receipt','own_full_INITIAL_score','own_INITIAL_STATE','INITIAL_final_backup')}
    dr={'path':str(r.DESIGN_PATH),'sha256':'c'*64};physical={'target_contract':{'target':'V3'},'runtime':copy.deepcopy(runtime)}
    parent={'metadata':{'runtime':copy.deepcopy(runtime)},'physical_metadata':physical,
        'recipe':{'seed':recipe['seed'],'batch_rows':256,'no_optimization':True},
        'training_recipe':copy.deepcopy(recipe),'model_contract':{'fresh_TA':True},
        'physical_input_identity':{'input':'TA'},'feature_execution_profile':{'TA':True},'inputs':{}}
    v={'parent':parent,'training_recipe':copy.deepcopy(recipe),'design':{'basis':basis,'recipe':copy.deepcopy(recipe)},'design_ref':dr,
        'canonical':canonical,'source_owners':{n:'e'*64 for n in r.o.GUARDS},'refs':{},
        'source_qualification':{'path':'/fixture/q.json','sha256':'f'*64},
        'scope_clearance':{'path':'/fixture/scope.json','sha256':'f'*64},'initial_reference':{}}
    monkeypatch.setattr(r,'final_metadata',lambda scope:v)
    monkeypatch.setattr(r,'ref',lambda path:{'path':str(path),'sha256':'e'*64})
    monkeypatch.setattr(r.subprocess,'check_output',lambda *a,**kw:head+'\n'if kw.get('text')else b'old guard bytes')
    monkeypatch.setattr(r.core,'future_cuda_require_runtime',lambda runtime:None)
    monkeypatch.setattr(r.guard,'native_v3_m5_technical_only_mechanics_guard_source_bridge',lambda *a,**kw:{'PASS':True})
    return runtime,v


def test_production_builder_uses_bound_training_recipe_and_preserves_initial_forward_recipe(monkeypatch):
    runtime,v=_recipe_builder(monkeypatch);before=copy.deepcopy(v['parent']);p=r.build_plan('reference',runtime)
    assert p['recipe']==p['metadata']['trajectory']['recipe']==_genuine_training_recipe()
    assert p['recipe']!=v['parent']['recipe']and v['parent']==before
    assert p['recipe']['train_batch_rows']==96 and p['recipe']['optimizer']['lr']==.0001
    assert p['recipe']['seed']==v['parent']['recipe']['seed']


@pytest.mark.parametrize('defect',('SEG_as_training','missing_optimizer','missing_training','wrong_seed','changed_optimizer'))
def test_production_builder_rejects_forward_only_or_unbound_training_recipe(monkeypatch,defect):
    runtime,v=_recipe_builder(monkeypatch);parent=v['parent']
    if defect=='SEG_as_training':parent['training_recipe']=copy.deepcopy(parent['recipe'])
    elif defect=='missing_optimizer':del parent['training_recipe']['optimizer']
    elif defect=='missing_training':del parent['training_recipe']
    elif defect=='wrong_seed':parent['training_recipe']['seed']+=1
    else:parent['training_recipe']['optimizer']['lr']*=2
    with pytest.raises(ValueError,match='BOUND_TRAINING_RECIPE_NOT_INITIAL_FORWARD_ONLY'):
        r.build_plan('reference',runtime)
