"""PureTA INITIAL metadata and zero-update lifecycle; no real model or payload IO."""
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import pytest
from gx1.audit import native_future_state_technical_only_initial_v1 as r


def fixture(monkeypatch):
    from gx1.features import entry_specialist_feature_groups_v1 as groups
    from gx1.contracts import market_state_ta_integrated_model_v1 as model_owner
    profile={'name':r.FEATURE_PROFILE,'contract_sha256':'a'*64};parent={'TRAIN_issue_ns_sha256':'i','TRAIN_rows':354550,'architecture':{},'dataset':{'path':'/tmp/dataset.json','sha256':'1'*64},'native_manifest':{},'prior':{'path':'/tmp/prior.json','sha256':'2'*64},'target_contract':{'contract_sha256':'t'},'truth_sha256':'truth','input_binding':{},'input_binding_ref':{},'normalization':{},'runtime':{'gpu':{},'library_versions':{}},'source_snapshot':{}}
    binding={'execution_profile':profile,'contract_sha256':'b','input_normalization_sha256':'n'};physical=copy.deepcopy(parent);physical.update(input_binding=binding,input_binding_ref={'path':'/tmp/binding.json','sha256':'3'*64},normalization={'path':'/tmp/norm.json','sha256':'4'*64},source_snapshot={'kind':'new_technical_cache'})
    scope={'status':'PASS_TECHNICAL_ONLY_SCOPE','execution_profile':profile,'source_snapshot':physical['source_snapshot'],'input_binding_sha256':'b','normalization_sha256':'n','TRAIN_rows':354550,'external_macro_fields_consumed':0,'GC_consumed':False,'M1_consumed':False,'own_XAU_D1_fields4_native_derived':True,'previous_macro_known_by_use_status':'UNKNOWN_PRESERVED_NOT_APPLICABLE_TO_EXCLUDED_FIELDS'}
    refs={};values={}
    def virtual(path,value):
        b={'path':str(path),'sha256':hashlib.sha256(repr(value).encode()).hexdigest()};refs[str(path)]=b;values[str(path)]=value;return b
    parent_ref=virtual('/tmp/parent.json',{'physical_metadata':parent});sr=virtual('/tmp/scope.json',scope);prep={'status':'COMPLETE_TECHNICAL_ONLY_PREPARATION','physical_metadata':physical,'inputs':{'feature_archive':{'path':'/tmp/features.npz','sha256':'5'*64},'target_arrays':{'path':'/tmp/targets.npz','sha256':'6'*64},'scope_clearance':sr},'scope_clearance':sr};pr=virtual(r.PREPARATION_MANIFEST_PATH,prep)
    design={'schema_version':'gx1_native_v3_m5_technical_only_initial_design_v1','status':'SOURCE_PREPARATION_ONLY_NO_NN_ADMISSION','experiment_id':r.NAME,'stage':r.STAGE,'preparation_manifest_path':str(r.PREPARATION_MANIFEST_PATH),'execution_profile':r.PROFILE,'feature_execution_profile':profile,'basis':{'physical_parent_plan':parent_ref}}
    dr=virtual('/tmp/design.json',design);monkeypatch.setattr(r,'DESIGN',dr);values[physical['input_binding_ref']['path']]=binding;values[physical['normalization']['path']]={'execution_profile':profile,'contract_sha256':'n'};values[parent['prior']['path']]={'prior':True}
    monkeypatch.setattr(r,'ref',lambda p:refs[str(p)]);monkeypatch.setattr(r,'read',lambda b:values[b['path']]);monkeypatch.setattr(groups,'compile_technical_only_entry_execution_profile',lambda:profile)
    calls=[]
    def contract(binding,**kwargs):calls.append((binding,kwargs));return {'contract_sha256':'own-model'}
    monkeypatch.setattr(model_owner,'native_future_state_model_contract',contract);qr={'path':'/tmp/q.json','sha256':'7'*64};monkeypatch.setattr(r,'source_metadata',lambda d:(qr,{}))
    return SimpleNamespace(parent=parent,physical=physical,scope=scope,prep=prep,design=design,values=values,profile=profile,calls=calls,call=r.final_metadata)


def test_metadata_uses_new_binding_and_own_model_contract_without_legacy_state(monkeypatch):
    f=fixture(monkeypatch);v=f.call();assert v['model_contract']['contract_sha256']=='own-model'and v['physical_input_identity']['normalization_ref']==f.physical['normalization']and v['physical_metadata']==f.physical
    assert f.calls[0][1]['training_objective']=='M5_side_mean'and f.calls[0][1]['backbone_gradient_policy']is None
    assert v['physical_input_identity']['payloads_decoded']==0


@pytest.mark.parametrize('bad',('macro_profile','old_norm','old_binding','unready','row_drop','target_change','source_snapshot','macro_consumed','bool_macro_zero','GC','M1','old_own4','fake_PIT_PASS','scope_profile','bad_scope_status','old_checkpoint_input'))
def test_metadata_rejects_wrong_profile_sources_or_scope_before_model(monkeypatch,bad):
    f=fixture(monkeypatch)
    if bad=='macro_profile':f.physical['input_binding']['execution_profile']={}
    elif bad=='old_norm':f.values[f.physical['normalization']['path']]['execution_profile']={}
    elif bad=='old_binding':f.values[f.physical['input_binding_ref']['path']]={}
    elif bad=='unready':f.prep['status']='PARTIAL'
    elif bad=='row_drop':f.physical['TRAIN_rows']=354549
    elif bad=='target_change':f.physical['truth_sha256']='changed'
    elif bad=='source_snapshot':f.scope['source_snapshot']={}
    elif bad=='macro_consumed':f.scope['external_macro_fields_consumed']=57
    elif bad=='bool_macro_zero':f.scope['external_macro_fields_consumed']=False
    elif bad=='GC':f.scope['GC_consumed']=True
    elif bad=='M1':f.scope['M1_consumed']=True
    elif bad=='old_own4':f.scope['own_XAU_D1_fields4_native_derived']=False
    elif bad=='fake_PIT_PASS':f.scope['previous_macro_known_by_use_status']='PASS'
    elif bad=='scope_profile':f.scope['execution_profile']={}
    elif bad=='bad_scope_status':f.scope['status']='PASS'
    elif bad=='old_checkpoint_input':f.prep['inputs']['old_checkpoint']={'path':'/tmp/old.pt','sha256':'8'*64}
    with pytest.raises((ValueError,KeyError)):f.call()


def test_limits_are_full_TRAIN_zero_update_and_one_own_archive():
    x=r.operation_limits();assert x['model_forwards']==x['backbone_forwards']==x['readout_forwards']==1385 and x['full_TRAIN_rows_forwarded']==354550 and x['truth_fields_decoded']==14
    assert x['logit_archive_writes']==x['logit_archive_readbacks']==x['checkpoint_writes']==x['checkpoint_prepublication_loads']==x['checkpoint_readbacks']==x['checkpoint_receipt_writes']==1
    assert all(x[k]==0 for k in('optimizer_constructions','optimizer_steps','backward_calls','autograd_calls','model_restores','checkpoint_loads','cohort_rows_gathered','normalization_fits','prior_fits','CONTROL_VAL_TEST_rows'))


@pytest.mark.parametrize('admitted',(False,True))
def test_gate_grants_only_one_native_forward_execution(admitted):
    b={'path':'/tmp/p.json','sha256':'1'*64};g=r.gate(b,admitted);assert r.require_gate(g,b,admitted)==g and g['execution_authorized']is admitted and g['remaining_invocations']==int(admitted)
    assert all(g[k]is False for k in('training_authorized','optimizer_authorized','main_fit_authorized','test_authorized','spending_authorized','relaunch_allowed'))


@pytest.mark.parametrize('key',('remaining_invocations','training_authorized','optimizer_authorized','main_fit_authorized','test_authorized','spending_authorized','relaunch_allowed'))
def test_gate_rejects_training_and_bool_invocation_count(key):
    b={'path':'/tmp/p.json','sha256':'1'*64};g=r.gate(b,True);g[key]=True
    with pytest.raises(ValueError):r.require_gate(g,b,True)


def test_payload_allowlist_contains_no_old_initializer_or_cohort(tmp_path):
    plan={'inputs':{'feature_archive':{'path':'/tmp/features.npz'},'target_arrays':{'path':'/tmp/targets.npz'}}};v=r.payload_allowlist(plan,tmp_path)
    assert v=={'/tmp/features.npz','/tmp/targets.npz',str(tmp_path/'INITIAL.pt'),str(tmp_path/'WHOLE_TRAIN_INITIAL_LOGITS.npz')}


def test_context_failure_has_honest_unavailable_state_and_preserves_error(monkeypatch,tmp_path):
    error=ValueError('context failed');published={}
    monkeypatch.setattr(r.o.adapter,'load_context',lambda m:(_ for _ in ()).throw(error))
    monkeypatch.setattr(r.o,'development_publish',lambda root,name,body:published.setdefault(name,body)or{})
    with pytest.raises(ValueError)as caught:r.physical({'limits':r.operation_limits(),'physical_metadata':{}},{},tmp_path,{})
    state=published['STATE_INVARIANTS.json'];assert caught.value is error and state['state_unavailable']and state['counts']is None and state['before']is state['after']is None and state['status']=='FAILED_CONSUMED'


def test_state_publication_failure_does_not_replace_original_error(monkeypatch,tmp_path):
    original=ValueError('original');monkeypatch.setattr(r.o.adapter,'load_context',lambda m:(_ for _ in ()).throw(original));monkeypatch.setattr(r.o,'development_publish',lambda*a:(_ for _ in ()).throw(RuntimeError('publish')))
    with pytest.raises(ValueError)as caught:r.physical({'limits':r.operation_limits(),'physical_metadata':{}},{},tmp_path,{})
    assert caught.value is original


def physical_fixture(monkeypatch,tmp_path,fail_before_cleanup=False):
    import numpy as np,torch
    from gx1.contracts import market_state_ta_integrated_model_v1 as model_owner
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    class Handle:
        def __init__(self,items,value):self.items=items;self.value=value
        def remove(self):self.items.remove(self.value)
    class Module:
        def __init__(self):self.pre=[];self.post=[];self.training=True
        def register_forward_pre_hook(self,hook):self.pre.append(hook);return Handle(self.pre,hook)
        def register_forward_hook(self,hook):self.post.append(hook);return Handle(self.post,hook)
        def state_dict(self):return {}
    class Array:
        def __init__(self,value):self.value=value
        def detach(self):return self
        def cpu(self):return self
        def numpy(self):return self.value
    model=Module();model.backbone=Module();model.readout=Module();model.training_objective='M5_side_mean';model.research_objective={'contract_sha256':'own'};context={'normalization':{},'input_binding':{},'prior':{},'target_contract':{},'truth':{'issue_ns':np.arange(354550,dtype=np.int64)}};plan={'limits':r.operation_limits(),'physical_metadata':{'architecture':{}},'model_contract':model.research_objective,'recipe':{'seed':1},'feature_execution_profile':{'name':r.FEATURE_PROFILE},'execution':{'cuda_peak_reserved_bytes_max':12884901888}};published={};error=ValueError('precleanup mutation');checks=[]
    def capture(m):return {'model_state_sha256':'newfactory','RNG_sha256':'newrng','named_modes':{'':m.training,'backbone':m.backbone.training,'readout':m.readout.training},'nonpersistent_buffers_sha256':'buffers','nonpersistent_buffer_names':[],'parameter_names_sha256':'names','grad_none':True,'optimizer_exists':False}
    monkeypatch.setattr(r.o.adapter,'load_context',lambda meta:context);monkeypatch.setattr(r.core,'future_cuda_seed_and_runtime',lambda meta:None);monkeypatch.setattr(model_owner,'build_native_future_state_model',lambda**kw:model);monkeypatch.setattr(r.owner,'capture_state',capture)
    def forward_checks(m,before,persistent,check_model=False):
        assert not torch.is_grad_enabled()and not m.training;checks.append(check_model)
        if fail_before_cleanup and check_model:raise error
        return {'precleanup':True}
    monkeypatch.setattr(r.owner,'forward_state_checks',forward_checks)
    def publish(root,name,body):
        published[name]=body;return {'path':str(root/name),'sha256':hashlib.sha256(name.encode()).hexdigest()}
    monkeypatch.setattr(r.o,'development_publish',publish);monkeypatch.setattr(r,'read',lambda b:published[Path(b['path']).name])
    def checkpoint(m,plan,binding,root,live,counts):
        for k in('checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes'):counts[k]+=1
        return publish(root,'INITIAL.json',{'own':True})
    monkeypatch.setattr(r.owner,'publish_initial',checkpoint)
    def score(m,c,*,batch_rows,device):
        assert batch_rows==256 and device=='cuda';batches=[]
        try:
            m.training=m.backbone.training=m.readout.training=False
            with torch.no_grad():
                for i in range(1385):
                    rows=min(256,354550-i*256);output={k:Array(np.zeros((rows,5),dtype=np.float32))for k in r.OUTPUT_KEYS}
                    for part in(m,m.backbone,m.readout):
                        for h in part.pre:h(part,())
                    for h in m.post:h(m,(),output)
                    batches.append({'rows':rows})
        finally:m.training=m.backbone.training=m.readout.training=True
        zeros=np.zeros((354550,5),dtype=np.float32);return {'rows':354550,'batch_count':1385,'batches':batches,'initial_prior_exact':True,'actual_NN_forward_rows':354550,'output_sha256':{k:r.core.digest(zeros)for k in r.OUTPUT_KEYS}}
    monkeypatch.setattr(r.o.adapter,'score_initial',score);monkeypatch.setattr(objective,'native_future_state_train_prior_logits',lambda*a,**kw:{k:Array(np.zeros((354550,5),dtype=np.float32))for k in r.OUTPUT_KEYS})
    def logits(root,name,issues,outputs,counts):
        assert len(issues)==354550 and all(v.shape==(354550,5)for v in outputs.values());counts['logit_archive_writes']+=1;counts['logit_archive_readbacks']+=1;return publish(root,name+'_LOGITS.npz',{'raw_own_outputs':True})
    monkeypatch.setattr(r.o,'development_logits',logits);monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda:0)
    return SimpleNamespace(plan=plan,model=model,published=published,error=error,checks=checks,call=lambda:r.physical(plan,{},tmp_path,{}))


def test_full_initial_fake_flow_retains_all_rows_and_no_optimizer_or_cohort(monkeypatch,tmp_path):
    f=physical_fixture(monkeypatch,tmp_path);v=f.call();assert v['counts']==r.operation_limits()and v['initial_reference']=={'own':True}and v['legacy_factory_parity_performed']is v['cohort_capture_performed']is False
    state=f.published['STATE_INVARIANTS.json'];assert state['status']=='PASS'and state['before']==state['after']and all(state['checks'].values())and len(state['forward_checks'])==1385 and f.checks==[False]*1384+[True]
    assert not f.model.pre and not f.model.post and not f.model.backbone.pre and not f.model.readout.pre


def test_precleanup_failure_preserves_own_checkpoint_and_original_error(monkeypatch,tmp_path):
    f=physical_fixture(monkeypatch,tmp_path,True)
    with pytest.raises(ValueError)as caught:f.call()
    assert caught.value is f.error and 'INITIAL.json'in f.published and 'WHOLE_TRAIN_INITIAL_LOGITS.npz'not in f.published and f.published['STATE_INVARIANTS.json']['status']=='FAILED_CONSUMED'
    assert f.published['STATE_INVARIANTS.json']['counts']['optimizer_steps']==0 and not f.model.post
