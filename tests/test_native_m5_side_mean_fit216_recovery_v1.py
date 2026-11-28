"""Optional durable boundary and exact observable replay; CPU fake flows only."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gx1.audit import native_future_state_m5_side_mean_fit216_recovery_v1 as r
from tests.test_native_m5_side_mean_fit216_v1 import _fake_flow,_schedule

HOOK='\n        # BEGIN GX1 M5 FIT216 PRE EVAL CHECKPOINT 20261128\n        if pre_eval_checkpoint is not None:pre_eval_checkpoint(model=model,optimizer=optimizer,make_checkpoint=make,counts=counts,step_boundaries=boundaries,observations=observations,stream_binding=stream_ref)\n        # END GX1 M5 FIT216 PRE EVAL CHECKPOINT 20261128\n        '


def test_engine_hook_reverts_byte_and_AST_exactly_to_original_numeric_owner():
    current=(r.REPO/r.engine.SELF).read_text();old=subprocess.check_output(['git','show',r.ANCHOR+':'+r.engine.SELF],cwd=r.REPO,text=True)
    assert current.count(HOOK)==current.count(',*,pre_eval_checkpoint=None')==1
    projected=current.replace(HOOK,'',1).replace(',*,pre_eval_checkpoint=None','',1)
    assert projected==old and ast.dump(ast.parse(projected))==ast.dump(ast.parse(old))


def _flow(monkeypatch,tmp_path,defect=None,mismatch=False):
    limits=r.operation_limits();plan,registry,saved,scored=_fake_flow(monkeypatch,tmp_path,defect)
    plan['limits']=limits;refs={k:{'path':'/old_'+k+'.json','sha256':'a'*64}for k in('observations','state','stream')};plan['observable_replay']={'references':refs}
    rows=plan['schedule']['logical_step_rows'];batches=[{'logical_index':i,'rows':n}for i,n in enumerate(rows)];stream={'contract_sha256':'stream','batches':batches};old_reports=[{'logical_index':i}for i in range(216)]
    if mismatch:old_reports[5]['logical_index']=999
    old_boundaries=[{'logical_index':i,'rows':n,'RNG_before':r.core.state_sha({'nonce':i}),'RNG_after':r.core.state_sha({'nonce':i+1}),'issue_mix_binding':{'index':i,'rows':n}}for i,n in enumerate(rows)]
    evidence={refs['observations']['path']:{'reports':old_reports},refs['state']['path']:{'step_boundaries':old_boundaries},refs['stream']['path']:stream};engine_read=r.engine.read;publish=r.o.development_publish
    monkeypatch.setattr(r,'read',lambda binding:evidence[binding['path']]if binding['path']in evidence else engine_read(binding))
    monkeypatch.setattr(r.o,'issue_mix_actual_stream',lambda context,proxy:copy.deepcopy(stream))
    def checkpoint(root,name,cp,counts,binding):
        assert name in('PRE_EVAL216.pt','FINAL216.pt');saved.append((name,copy.deepcopy(cp)))
        for k in('checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes'):counts[k]+=1
        return publish(root,Path(name).with_suffix('.json').name,{'checkpoint':{'path':str(root/name),'sha256':'a'*64},'proof':r.train.checkpoint_proof(cp),'logical_cursor':216})
    monkeypatch.setattr(r.o,'development_checkpoint',checkpoint)
    return plan,registry,saved,scored


def test_recovery_fake_flow_has_two_durable_checkpoints_and_same297_forwards(monkeypatch,tmp_path):
    plan,registry,saved,scored=_flow(monkeypatch,tmp_path);report=r.physical(plan,{'path':'/002.json','sha256':'b'*64},tmp_path,{})
    assert report['counts']==plan['limits']and [x[0]for x in saved]==['PRE_EVAL216.pt','FINAL216.pt']
    assert scored==[(str(tmp_path/'FINAL216'),'PASS1')]
    assert set(saved[0][1]['scores'])=={'INITIAL'}and set(saved[1][1]['scores'])=={'INITIAL','FINAL216'}
    assert set(report['checkpoint_receipts'])=={'PRE_EVAL216','216'}
    proof=registry[report['pre_eval_state_proof']['path']];assert proof['status']=='PASS'and proof['before_full10']==proof['after_full10']and all(proof['checks'].values())
    assert registry[report['observable_replay']['path']]['status']=='PASS'


def test_pre_eval_checkpoint_and_proof_survive_later_eval_failure(monkeypatch,tmp_path):
    plan,registry,saved,_=_flow(monkeypatch,tmp_path,defect='hidden_rng')
    with pytest.raises(ValueError):r.physical(plan,{'path':'/002.json','sha256':'b'*64},tmp_path,{})
    assert [x[0]for x in saved]==['PRE_EVAL216.pt']
    assert registry[str(tmp_path/'PRE_EVAL216_STATE_PROOF.json')]['status']=='PASS'
    assert registry[str(tmp_path/'TRAIN216_OBSERVABLE_REPLAY.json')]['status']=='PASS'
    assert registry[str(tmp_path/'STATE_INVARIANTS.json')]['status']=='FAILED_CONSUMED'


def test_replay_mismatch_is_rejected_only_after_durable_checkpoint_and_proof(monkeypatch,tmp_path):
    plan,registry,saved,scored=_flow(monkeypatch,tmp_path,mismatch=True)
    with pytest.raises(ValueError):r.physical(plan,{'path':'/002.json','sha256':'b'*64},tmp_path,{})
    assert [x[0]for x in saved]==['PRE_EVAL216.pt']and scored==[]
    assert registry[str(tmp_path/'PRE_EVAL216_STATE_PROOF.json')]['status']=='PASS'
    replay=registry[str(tmp_path/'TRAIN216_OBSERVABLE_REPLAY.json')]
    assert replay['status']=='FAILED_CONSUMED'and replay['checks']['all216_observer_reports_exact']is False
    assert replay['old_full10_recovered']is replay['old_full_trained_model_available']is False


def test_default_and_explicit_none_keep_original_one_checkpoint_flow(monkeypatch,tmp_path):
    evidence=[]
    for name,explicit in(('default',False),('none',True)):
        root=tmp_path/name;root.mkdir();plan,_,saved,_=_fake_flow(monkeypatch,root)
        report=r.engine.physical(plan,{'path':'/001.json','sha256':'b'*64},root,{},**({'pre_eval_checkpoint':None}if explicit else{}))
        assert [x[0]for x in saved]==['FINAL216.pt']and report['counts']['checkpoint_writes']==1
        evidence.append(r.train.checkpoint_proof(saved[0][1]))
    assert all(evidence[0][k]==evidence[1][k]for k in evidence[0]if k!='scores')


@pytest.mark.parametrize('mutation',[None,'IO','RNG','model','optimizer','NP','mode','grad'])
def test_callback_rejects_IO_or_state_mutation_without_cleanup_before_eval(monkeypatch,tmp_path,mutation):
    rng={'nonce':1};weight=torch.ones(1);fixed=torch.ones(1);np_values=[torch.tensor([float(i)])for i in range(60)];flags={'training':True};optimizer=SimpleNamespace(state={'moment':1});optimizer.state_dict=lambda:{'state':optimizer.state,'param_groups':[]}
    class Model:
        training=True;research_objective={}
        def state_dict(self):return {'weight':weight,'fixed':fixed}
        def named_buffers(self):return iter([('fixed',fixed),*[(str(i),v)for i,v in enumerate(np_values)]])
        def named_parameters(self):return iter([('weight',weight)])
        def parameters(self):return iter([weight])
        def named_modules(self):return iter((str(i),SimpleNamespace(training=flags['training']if i==1 else True))for i in range(625))
    model=Model();monkeypatch.setattr(r.core,'training_rng',lambda:dict(rng));schedule=_schedule();initial_score={'path':'/INITIAL.json','sha256':'a'*64};binding={'path':'/002.json','sha256':'b'*64};steps=[{'logical_step':i+1}for i in range(216)];scores={'INITIAL':initial_score}
    def make(cursor):return r.train.make_checkpoint(model,optimizer,trajectory={'schedule':schedule},original_plan_ref=binding,lane='fit',cursor=cursor,steps=steps,scores=scores,producer_runtime={})
    counts={k:0 for k in r.operation_limits()};saved=[];registry={};replay=[]
    def publish(root,name,value):registry[name]=value;return {'path':str(root/name),'sha256':'a'*64}
    def checkpoint(root,name,cp,counts,plan_ref):
        saved.append(copy.deepcopy(cp))
        for k in('checkpoint_writes','checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes'):counts[k]+=1
        if mutation=='IO':raise OSError('synthetic readback failure')
        if mutation=='RNG':rng['nonce']+=1
        elif mutation=='model':weight.add_(1)
        elif mutation=='optimizer':optimizer.state={'moment':2}
        elif mutation=='NP':np_values[1].add_(1)
        elif mutation=='mode':flags['training']=False
        elif mutation=='grad':weight.grad=torch.ones_like(weight)
        return {'path':str(root/'PRE_EVAL216.json'),'sha256':'a'*64}
    monkeypatch.setattr(r.o,'development_publish',publish);monkeypatch.setattr(r.o,'development_checkpoint',checkpoint);monkeypatch.setattr(r,'verify_observable_replay',lambda *a:replay.append('after-proof')or{'path':'/replay.json','sha256':'a'*64})
    args=dict(model=model,optimizer=optimizer,make_checkpoint=make,counts=counts,step_boundaries=[{}]*216,observations={},stream_binding={})
    if mutation is None:
        result=r.persist_before_eval({'initial_score':initial_score},binding,tmp_path,**args)
        assert replay==['after-proof']and registry['PRE_EVAL216_STATE_PROOF.json']['status']=='PASS'
        assert result['pre_eval_checkpoint']['path']==str(tmp_path/'PRE_EVAL216.json')
    else:
        with pytest.raises(ValueError,match='PRE_EVAL_IO_MUTATION'):r.persist_before_eval({'initial_score':initial_score},binding,tmp_path,**args)
        assert replay==[]and registry['PRE_EVAL216_STATE_PROOF.json']['status']=='FAILED_CONSUMED'
    assert len(saved)==1 and set(saved[0]['scores'])=={'INITIAL'}


@pytest.mark.parametrize('admitted',[False,True])
def test_exact_recovery_gate_has_independent_oneuse_authority(admitted):
    binding={'path':str(r.PLAN),'sha256':'a'*64};g=r.gate(binding,admitted)
    assert r.require_gate(g,binding,admitted)==g
    assert g['training_authorized']is g['optimizer_authorized']is g['execution_authorized']is admitted
    assert g['remaining_invocations']==int(admitted)
    with pytest.raises(ValueError):r.require_gate({**g,'remaining_invocations':True},binding,admitted)


def test_recovery_decode_paths_add_only_own_pre_eval_checkpoint(tmp_path):
    plan={'inputs':{'feature_archive':{'path':str(tmp_path/'features.npz')},'target_arrays':{'path':str(tmp_path/'targets.npz')},'old_INITIAL':{'path':str(tmp_path/'INITIAL.pt')}}}
    paths=r.payload_allowlist(plan,tmp_path)
    assert paths==r.engine.payload_allowlist(plan,tmp_path)|{str(tmp_path/'PRE_EVAL216.pt')}
    assert str(tmp_path/'INITIAL.pt')not in paths
    with pytest.raises(ValueError):r.cold.checked_checkpoint_load(lambda *a,**kw:None,{p for p in paths if p.endswith('.pt')},tmp_path/'INITIAL.pt',weights_only=True)


def test_standard_recovery_preflight_cli_has_no_lane_and_no_model_or_payload(monkeypatch,capsys,tmp_path):
    binding={'path':str(r.PLAN),'sha256':'a'*64};seen=[]
    monkeypatch.setattr(r.sys,'argv',['002','--v3-m5-side-mean-fit216-recovery-plan-sha256','a'*64,'--preflight'])
    monkeypatch.setattr(r.guard,'require_native_v3_m5_side_mean_fit216_recovery_execution',lambda **kw:seen.append(kw))
    monkeypatch.setattr(r,'inspect',lambda sha,admitted:({'physical_input_identity':{}},binding,{},{}));monkeypatch.setattr(r,'ROOT',tmp_path/'absent');monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    r.main();value=json.loads(capsys.readouterr().out)
    assert seen==[{'plan_sha256':'a'*64}]and value['status']==r.STATUS_PREFLIGHT
    assert value['models']==value['optimizers']==value['payloads_decoded']==0
    assert value['CUDA_initialized']is value['CLAIM_created']is False


def test_identity_rebind_preserves_all_execution_and_callback_bodies():
    old=ast.parse(subprocess.check_output(['git','show','31339c2b21db0d5898463d1a541bec09aeccdfb1:'+r.SELF],cwd=r.REPO,text=True));current=ast.parse((r.REPO/r.SELF).read_text());functions={n.name:n for n in current.body if isinstance(n,ast.FunctionDef)}
    assert r.NAME=='NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_003'and r.PLAN.name==r.NAME+'.json'and r.ROOT.name==r.NAME
    for before in old.body:
        if not isinstance(before,ast.FunctionDef):continue
        after=copy.deepcopy(functions[before.name])
        if before.name=='final_metadata':
            calls=[n for n in after.body if isinstance(n,ast.Expr)and isinstance(n.value,ast.Call)and isinstance(n.value.func,ast.Name)and n.value.func.id=='require_consumed002']
            assert len(calls)==1
            after.body.remove(calls[0])
        assert ast.dump(after)==ast.dump(before),before.name


def _consumed002_metadata(monkeypatch,tmp_path):
    limits=r.operation_limits();name='NATIVE_V3_M5_SIDE_MEAN_FIT216_20261128_002';root=tmp_path/name;root.mkdir();monkeypatch.setattr(r,'ROOT',tmp_path/r.NAME)
    names={'CLAIM.json','RESULT.json','TERMINAL.json','STATE_INVARIANTS.json','STREAM_BINDING.json'}
    for n in names:(root/n).write_text('{}')
    roles=('plan','result','terminal','claim','state','stream','acceptance','actual_review','host_witness','final_backup','final_binding');basis={'consumed002_'+k:{'path':'/saved002/'+k+'.json','sha256':'a'*64}for k in roles};basis.update(consumed001_plan={'path':'/001.json','sha256':'b'*64},previous_recovery_design002={'path':'/002design.json','sha256':'c'*64})
    design={'basis':basis,'source':{'identity_rebind_from_qualified_source_commit':'31339c2b21db0d5898463d1a541bec09aeccdfb1'},'model_contract':{'identity':'new'},'physical_input_identity':{'identity':'same'},'recipe':{'seed':20260911},'limits':limits,'schedule':{'contract_sha256':'schedule'}}
    previous={**{k:copy.deepcopy(design[k])for k in('model_contract','physical_input_identity','recipe','limits','schedule')},'stage':name.lower(),'output_root':str(root),'design':basis['previous_recovery_design002'],'source_commit':design['source']['identity_rebind_from_qualified_source_commit'],'source_reference_plan':basis['consumed001_plan'],'source_owners':{str(i):'d'*64 for i in range(116)}}
    gate={'status':'CLOSED_CONSUMED_FAILED_CONSUMED','remaining_invocations':0,**{k:False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed')},**{k:basis['consumed002_'+k]for k in('plan','acceptance','final_backup','final_binding')}};policy={name.lower():gate}
    result={'status':'FAILED_CONSUMED','report':None,'plan':basis['consumed002_plan'],'claim':basis['consumed002_claim'],'bookends':{k:True for k in('HEAD','boots','inputs','plan','policy','sources')}}
    claim={'plan':basis['consumed002_plan'],'remaining_invocations':0,'relaunch_allowed':False,'process_identity':{'pid':123,'start_ticks':456,'boot_id':'old'}}
    terminal={'status':'FAILED_CONSUMED','exit_code':1,'remaining_invocations':0,'relaunch_allowed':False,**{k:basis['consumed002_'+k]for k in('plan','result','claim')}}
    acceptance={'status':'FAILED_CONSUMED',**{k:basis['consumed002_'+k]for k in('plan','result','terminal','claim')},'actual_process_gone':True,'all_bookends_pass':True,'hardware_guard_accepted':False,'hardware_guard_log':{'path':'/guard.log','sha256':'e'*64}}
    counts={k:0 for k in limits};counts.update(model_constructions=1,optimizer_constructions=1,feature_cache_payload_loads=1,target_archive_loads=1,truth_fields_decoded=14,model_forwards=144,backbone_forwards=144,readout_forwards=144,backward_calls=143,optimizer_steps=143)
    state={'status':'FAILED_CONSUMED','counts':counts,'step_boundaries':[{}for _ in range(143)],'checks':{'grad_none':False,'completed':False},'model_optimizer_RNG_reloaded_as_cleanup':False,'final_full10_proof':None,'eval_invariants':None};stream={'batches':[{}for _ in range(216)]}
    actual={'status':'CONSUMED_HOST_MAINTENANCE_BEFORE_BOUNDARY','completed_training_updates':143,'model_forward_entries':144,'incomplete_step_index':143,'actual_counts':copy.deepcopy(counts),**{k:False for k in('final_grad_none','published_OBS','trained_checkpoint_available','trained_full10_available','final_logits_or_score_available','old_plan_relaunch_allowed')},**{k:True for k in('old001_first143_take_RNG_prefix_exact','complete_stream_exact001','actual_process_gone','all6bookends_PASS','all6globalflags_false')},'recorded_stop_reason':'host_maintenance_active',**{k:basis['consumed002_'+k]for k in('plan','result','terminal','acceptance')},'state_invariants':basis['consumed002_state'],'stream_binding':basis['consumed002_stream'],'host_maintenance_witness':basis['consumed002_host_witness'],'hardware_guard_log':acceptance['hardware_guard_log']}
    final={'status':'FAILED_ATTEMPT_PRESERVED','preservation_verification':'PASS',**{k:True for k in('all116_current_source_hashes_and_required_files_covered','all6globalflags_false','actual_process_gone')},'final_trained_checkpoint_available':False,'old_plan_relaunch_allowed':False,'archive_members_verified':423,**{k:basis['consumed002_'+k]for k in('plan','result','terminal','acceptance','actual_review','host_witness','final_backup')}}
    backup={'run_id':name,'label':'FINAL','members_verified':423,'candidate_checkpoint_produced':False};docs=dict(plan=previous,result=result,terminal=terminal,claim=claim,acceptance=acceptance,state=state,stream=stream,actual_review=actual,final_binding=final,host_witness={'maintenance_active':True},final_backup=backup);seen=[]
    monkeypatch.setattr(r,'read',lambda binding:docs[Path(binding['path']).stem]);monkeypatch.setattr(r.core,'future_cpu_parent_stopped',lambda identity:seen.append(('stopped',identity)))
    def require_backup(binding,required,owners):
        assert binding==basis['consumed002_final_backup']and owners==previous['source_owners']
        assert required==[basis['consumed002_'+k]for k in('plan','result','terminal','claim','state','stream','acceptance','actual_review','host_witness')]
        seen.append(('backup',binding));return backup
    monkeypatch.setattr(r.cold,'require_backup',require_backup)
    return design,policy,docs,seen,root


@pytest.mark.parametrize('defect',[None,'gate_open','report','counts','raw_ref','preservation','extra_artifact','backup_count','process_alive'])
def test_consumed002_metadata_requires_closed_partial_attempt_and_physical_preservation(monkeypatch,tmp_path,defect):
    design,policy,docs,seen,root=_consumed002_metadata(monkeypatch,tmp_path)
    if defect=='gate_open':next(iter(policy.values()))['remaining_invocations']=1
    elif defect=='report':docs['result']['report']={}
    elif defect=='counts':docs['state']['counts']['optimizer_steps']=144
    elif defect=='raw_ref':docs['actual_review']['state_invariants']={'path':'/different.json','sha256':'f'*64}
    elif defect=='preservation':docs['final_binding']['all116_current_source_hashes_and_required_files_covered']=False
    elif defect=='extra_artifact':(root/'PRE_EVAL216.pt').write_bytes(b'synthetic forbidden checkpoint')
    elif defect=='backup_count':docs['final_backup']['members_verified']=422
    elif defect=='process_alive':monkeypatch.setattr(r.core,'future_cpu_parent_stopped',lambda identity:(_ for _ in()).throw(ValueError('synthetic live predecessor')))
    if defect is None:
        r.require_consumed002(design,policy)
        assert [x[0]for x in seen]==['stopped','backup']
    else:
        with pytest.raises(ValueError):r.require_consumed002(design,policy)
