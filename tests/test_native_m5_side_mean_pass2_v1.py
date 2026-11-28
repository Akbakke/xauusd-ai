"""Fixed second-pass bindings, authentic restore and checkpoint-before-EVAL flow."""
import ast,copy,json,subprocess
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from gx1.audit import native_future_state_m5_side_mean_pass2_v1 as r
from tests.test_native_m5_side_mean_fit216_v1 import _fake_flow,_schedule,_review


class _DefaultProjection(ast.NodeTransformer):
    def visit_IfExp(self,node):
        if isinstance(node.test,ast.Name)and node.test.id=='pass2':return self.visit(node.orelse)
        return self.generic_visit(node)
    def visit_If(self,node):
        if isinstance(node.test,ast.Name)and node.test.id=='pass2':return [self.visit(n)for n in node.orelse]
        return self.generic_visit(node)
    def visit_Expr(self,node):
        if isinstance(node.value,ast.Call)and any(isinstance(a,ast.Constant)and a.value=='M5_SIDE_MEAN_PASS2_TYPED_OPT_IN'for a in node.value.args):return None
        return self.generic_visit(node)
    def visit_Dict(self,node):
        node=self.generic_visit(node);items=[(k,v)for k,v in zip(node.keys,node.values)if not(k is None and isinstance(v,ast.Dict)and not v.keys)];node.keys=[k for k,v in items];node.values=[v for k,v in items];return node


def test_default_engine_projects_to_qualified_parent_AST_and_other_functions_unchanged():
    old=ast.parse(subprocess.check_output(['git','show',r.ANCHOR+':'+r.engine.SELF],cwd=r.REPO,text=True));current=ast.parse((r.REPO/r.engine.SELF).read_text());before={n.name:n for n in old.body if isinstance(n,ast.FunctionDef)};after={n.name:n for n in current.body if isinstance(n,ast.FunctionDef)}
    assert set(before)==set(after)
    for name,node in after.items():
        if name=='physical':
            node=copy.deepcopy(node);index=[x.arg for x in node.args.kwonlyargs].index('pass2');assert isinstance(node.args.kw_defaults[index],ast.Constant)and node.args.kw_defaults[index].value is False;node.args.kwonlyargs.pop(index);node.args.kw_defaults.pop(index);node=_DefaultProjection().visit(node)
        assert ast.dump(node)==ast.dump(before[name]),name


def _schedule_pair():
    first=_schedule();first.pop('contract_sha256');first.update(cohort_take_state_sha256_by_logical_batch=['p'+str(i)for i in range(216)],raw_permutation_state_sha256_by_pass=['raw0'],actual_sorted_partition_stream_state_sha256_by_pass=['sorted0']);first=r.train.seal(first);sizes=[96]*216;sizes[212]=87;left=0;suffix=[]
    for size in sizes:suffix.append(list(range(left,left+size)));left+=size
    original=copy.deepcopy(first);original.pop('contract_sha256');original.update(logical_batches=432,optimizer_updates=432,passes=2)
    for key,values in [('cohort_takes',suffix),('logical_step_rows',sizes),('update_flags',[True]*216),('cohort_take_state_sha256_by_logical_batch',['s'+str(i)for i in range(216)])]:original[key]+=values
    original['raw_permutation_state_sha256_by_pass'].append('raw1');original['actual_sorted_partition_stream_state_sha256_by_pass'].append('sorted1');original=r.train.seal(original)
    design={'scope':{'starting_global_cursor':216,'locked_final_global_cursor':432},'order':{'parent216_schedule_sha256':first['contract_sha256'],'original432_schedule_sha256':original['contract_sha256'],'suffix_take_state_sha256':original['cohort_take_state_sha256_by_logical_batch'][216:],'suffix_rows':20727,'short_global_take_indices':[428],'short_batch_rows':87}}
    return {'schedule':first},{'schedule':original},design


@pytest.mark.parametrize('defect',[None,'membership','take_order','hash','short'])
def test_schedule_exact_prefix_second_pass_full_membership_and_short_take(defect):
    parent,original,design=_schedule_pair();saved=copy.deepcopy((parent,original));expected=r.continuation_schedule(parent,original,design)
    if defect=='membership':original['schedule']['cohort_takes'][216][0]=original['schedule']['cohort_takes'][216][1]
    elif defect=='take_order':original['schedule']['cohort_takes'][216].reverse()
    elif defect=='hash':design['order']['suffix_take_state_sha256'][0]='wrong'
    elif defect=='short':design['order']['short_global_take_indices']=[431]
    if defect is None:
        assert (parent,original)==saved
        for key in('cohort_takes','logical_step_rows','cohort_take_state_sha256_by_logical_batch','update_flags'):
            assert expected[key][:216]==parent['schedule'][key]and expected[key][216:]==original['schedule'][key][216:]
        assert expected['logical_step_rows'][428]==87 and expected['logical_step_rows'][-1]==96
    else:
        with pytest.raises(ValueError):r.continuation_schedule(parent,original,design)


def _flow(monkeypatch,tmp_path,defect=None):
    plan,registry,saved,_=_fake_flow(monkeypatch,tmp_path);from gx1.contracts import market_state_ta_integrated_model_v1 as model_owner
    model=model_owner.build_native_future_state_model();optimizer=torch.optim.AdamW(model.parameters());parent,original,design=_schedule_pair();limits=r.operation_limits();design['limits']=limits;schedule=r.continuation_schedule(parent,original,design);initial=plan['initial_score'];parent_score={'path':'/parent_score.json','sha256':'a'*64};parent_numeric={'path':'/parent_numeric.json','sha256':'b'*64};old_score={'path':'/original_PASS2.json','sha256':'c'*64};parent_ref={'path':'/parent.json','sha256':'d'*64};original_ref={'path':'/original432.json','sha256':'e'*64};steps=[{'logical_step':i+1,'issue_mix_binding':{'index':i,'rows':n}}for i,n in enumerate(parent['schedule']['logical_step_rows'])];scores={'INITIAL':initial,'FINAL216':parent_score};parent_proof={'steps':r.core.state_sha(steps),'scores':r.core.state_sha(scores)};rng={'nonce':0};np_state={'changed':False};seen=[];engine_read=r.engine.read;publish=r.o.development_publish;outside=r.engine.outside_state
    def read(binding):
        values={r.DESIGN['path']:design,parent_ref['path']:parent,original_ref['path']:original,parent_numeric['path']:{'review':_review(.75)},old_score['path']:{'review':_review(.6)}}
        return values[binding['path']]if binding['path']in values else engine_read(binding)
    monkeypatch.setattr(r,'read',read);monkeypatch.setattr(r.core,'training_rng',lambda:dict(rng));monkeypatch.setattr(r,'operation_limits',lambda:copy.deepcopy(limits))
    def outside_state(m):return {**outside(m),'grad_none':m.weight.grad is None,'nonpersistent_buffers_sha256':r.core.state_sha({'changed':True})if np_state['changed']else outside(m)['nonpersistent_buffers_sha256']}
    monkeypatch.setattr(r.engine,'outside_state',outside_state)
    plan.update(schema_version='gx1_native_v3_m5_side_mean_pass2_plan_v1',design=r.DESIGN,stage=r.STAGE,starting_cursor=216,ending_cursor=432,actual_phase='FINAL432',numeric_owner_phase='PASS2',training_objective='M5_side_mean',backbone_gradient_policy=None,pre_eval_checkpoint_enabled=True,limits=limits,schedule=schedule,parent_plan=parent_ref,original_producer_plan=original_ref,parent_score=parent_score,parent_numeric_score=parent_numeric,matched_original_PASS2=old_score);plan['metadata'].update(parent_receipt={'proof':parent_proof},trajectory={'schedule':schedule});plan['recipe']['passes']=2
    def restore(m,opt,p,live,counts,fresh):
        assert rng['nonce']==0 and not opt.state;seen.append('restore');rng['nonce']=216;opt.state={'updates':216};counts['checkpoint_loads']=counts['model_restores']=1;return copy.deepcopy(steps),copy.deepcopy(scores),{'authentic_parent_all10':True}
    monkeypatch.setattr(r,'restore_parent',restore)
    def step(m,opt,packet,p,counts,index,observer):
        assert p is plan and index==rng['nonce']==opt.state['updates']and 216<=index<432 and len(packet['take'])==schedule['logical_step_rows'][index];m.train();m.emit();seen.append(index)
        for key in('backward_calls','optimizer_steps'):counts[key]+=1
        m.weight.add_(.01);opt.state={'updates':index+1};rng['nonce']+=1;observer.reports.append({'logical_index':index});return {'logical_step':index+1,'loss':.5}
    monkeypatch.setattr(r.core,'future_cuda_step',step)
    def score(m,context,p,namespace,label,counts):
        assert label=='PASS2'and namespace.name=='FINAL432';seen.append('eval');before=rng['nonce']
        try:
            for i in range(81):
                m.eval()
                if defect=='eval_rng'and i==3:rng['nonce']+=1
                with torch.no_grad():m.emit()
        finally:m.train();rng['nonce']=before
        counts['logit_archive_writes']+=1;counts['logit_archive_readbacks']+=1;review=_review(.7);review.update(phase='PASS2',candidate_TRAIN_comparison_verdict='FAIL');return publish(namespace,'PASS2_SCORE.json',{'phase':'PASS2','review':review,'logits':{'path':str(namespace/'PASS2_LOGITS.npz'),'sha256':'f'*64}})
    monkeypatch.setattr(r.o,'development_score',score)
    def checkpoint(root,name,cp,counts,binding):
        assert name in('PRE_EVAL432.pt','FINAL432.pt')and cp['position']['logical_cursor']==432 and cp['steps'][:216]==steps;seen.append(name);saved.append((name,copy.deepcopy(cp)))
        for k in('checkpoint_prepublication_loads','checkpoint_readbacks','checkpoint_receipt_writes','checkpoint_writes'):counts[k]+=1
        if name=='PRE_EVAL432.pt':
            assert set(cp['scores'])=={'INITIAL','FINAL216'}
            if defect=='IO':raise OSError('synthetic IO failure')
            if defect=='RNG':rng['nonce']+=1
            elif defect=='model':m=model;m.weight.add_(1)
            elif defect=='optimizer':optimizer.state={'updates':999}
            elif defect=='NP':np_state['changed']=True
            elif defect=='mode':model.train(False)
            elif defect=='grad':model.weight.grad=torch.ones_like(model.weight)
        return publish(root,Path(name).with_suffix('.json').name,{'proof':r.train.checkpoint_proof(cp),'logical_cursor':432,'checkpoint':{'path':str(root/name),'sha256':'f'*64}})
    monkeypatch.setattr(r.o,'development_checkpoint',checkpoint)
    return plan,registry,saved,seen,steps


def test_pass2_fake_flow_restores216_then_only_suffix_two_checkpoints_and81_eval(monkeypatch,tmp_path):
    plan,registry,saved,seen,prefix=_flow(monkeypatch,tmp_path);report=r.physical(plan,{'path':'/child.json','sha256':'f'*64},tmp_path,{})
    assert seen[0]=='restore'and [i for i in seen if type(i)is int]==list(range(216,432))
    assert seen.index('PRE_EVAL432.pt')<seen.index('eval')<seen.index('FINAL432.pt')and report['counts']==plan['limits']
    assert len(saved)==2 and saved[-1][1]['steps'][:216]==prefix and len(saved[-1][1]['steps'])==432 and set(saved[-1][1]['scores'])=={'INITIAL','FINAL216','FINAL432'}
    assert set(report['checkpoint_receipts'])=={'432','PRE_EVAL432'}and report['original_start_proof']=={'authentic_parent_all10':True}
    assert registry[report['pre_eval_state_proof']['path']]['status']=='PASS'and registry[report['state_invariants']['path']]['status']=='PASS'
    assert [x['logical_index']for x in registry[report['observations']['path']]['reports']]==list(range(216,432))


@pytest.mark.parametrize('defect',['eval_rng','IO','RNG','model','optimizer','NP','mode','grad'])
def test_pre_eval432_is_preserved_and_mutations_reject_without_cleanup(monkeypatch,tmp_path,defect):
    plan,registry,saved,seen,_=_flow(monkeypatch,tmp_path,defect)
    with pytest.raises(ValueError):r.physical(plan,{'path':'/child.json','sha256':'f'*64},tmp_path,{})
    assert [name for name,cp in saved]==['PRE_EVAL432.pt']and registry[str(tmp_path/'PRE_EVAL432_STATE_PROOF.json')]['status']==('PASS'if defect=='eval_rng'else'FAILED_CONSUMED')
    assert ('eval'in seen)is(defect=='eval_rng')and registry[str(tmp_path/'STATE_INVARIANTS.json')]['model_optimizer_RNG_reloaded_as_cleanup']is False


@pytest.mark.parametrize('phase,review_phase,candidate,fixed',[('PASS1','PASS1','NOT_CANDIDATE_FIXED_PASS2','FAIL'),('PASS2','PASS2','PASS','FAIL'),('PASS2','PASS1','FAIL','FAIL')])
def test_score_publication_rejects_wrong_actual_phase_or_disagreeing_verdict_before_write(monkeypatch,tmp_path,phase,review_phase,candidate,fixed):
    monkeypatch.setattr(r.o,'development_publish',lambda *a:pytest.fail('publication before phase/verdict guard'))
    with pytest.raises(ValueError,match='ACTUAL_PHASE_VERDICT'):r.publish_scores({},tmp_path,{}, {'phase':phase,'review':{'phase':review_phase,'candidate_TRAIN_comparison_verdict':candidate,'fixed_phase_comparison_verdict':fixed}})


@pytest.mark.parametrize('admitted',[False,True])
def test_pass2_gate_is_independent_typed_one_use(admitted):
    binding={'path':str(r.PLAN),'sha256':'a'*64};g=r.gate(binding,admitted);assert r.require_gate(g,binding,admitted)==g and g['execution_authorized']is g['training_authorized']is g['optimizer_authorized']is admitted
    with pytest.raises(ValueError):r.require_gate({**g,'remaining_invocations':True},binding,admitted)


def test_only_parent_FINAL216_and_two_own_checkpoints_can_be_decoded(tmp_path):
    p={'parent_checkpoint':{'path':str(tmp_path/'parent'/'FINAL216.pt')},'inputs':{k:{'path':str(tmp_path/(k+'.npz'))}for k in('feature_archive','target_arrays')}};allowed=r.payload_allowlist(p,tmp_path)
    assert {Path(x).name for x in allowed if x.endswith('.pt')}=={'FINAL216.pt','PRE_EVAL432.pt','FINAL432.pt'}
    with pytest.raises(ValueError):r.cold.checked_checkpoint_load(lambda *a,**kw:None,{x for x in allowed if x.endswith('.pt')},tmp_path/'INITIAL.pt',weights_only=True)


def test_canonical_pass2_preflight_cli_has_zero_model_and_payload_activity(monkeypatch,capsys,tmp_path):
    binding={'path':str(r.PLAN),'sha256':'a'*64};seen=[];monkeypatch.setattr(r.sys,'argv',['pass2','--v3-m5-side-mean-pass2-plan-sha256','a'*64,'--preflight']);monkeypatch.setattr(r.guard,'require_native_v3_m5_side_mean_pass2_execution',lambda **kw:seen.append(kw));monkeypatch.setattr(r,'inspect',lambda sha,admitted:({'physical_input_identity':{}},binding,{},{}));monkeypatch.setattr(r,'ROOT',tmp_path/'absent');monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False);r.main();value=json.loads(capsys.readouterr().out)
    assert seen==[{'plan_sha256':'a'*64}]and value['status']==r.STATUS_PREFLIGHT and value['models']==value['optimizers']==value['payloads_decoded']==0 and value['CUDA_initialized']is value['CLAIM_created']is False


@pytest.mark.parametrize('defect',[None,'wrong_proof','child_trajectory'])
def test_real_strict_restore_uses_parent216_all10_before_child_and_never_mutates_parent(monkeypatch,defect):
    class Model(torch.nn.Module):
        def __init__(self,value):
            super().__init__();self.readout=torch.nn.Linear(1,1,bias=False);self.readout.weight.data.fill_(value);self.register_buffer('identity',torch.tensor([7],dtype=torch.uint8));self.research_objective={}
    rng={'torch_cuda':[],'nonce':216};monkeypatch.setattr(r.core,'training_rng',lambda:copy.deepcopy(rng))
    def restore_rng(value):rng.clear();rng.update(copy.deepcopy(value))
    monkeypatch.setattr(r.core,'restore_training_rng',restore_rng);parent_model=Model(.75);parent_optimizer=torch.optim.AdamW(parent_model.parameters(),lr=.0001);parameter=next(parent_model.parameters());parent_optimizer.state[parameter]={'step':torch.tensor(216.,dtype=torch.float32),'exp_avg':torch.full_like(parameter,.2),'exp_avg_sq':torch.full_like(parameter,.04)}
    trajectory={'schedule':_schedule(),'runtime_compatibility':{'gpu':{'name':'synthetic'},'library_versions':{'torch':'synthetic'}}};parent_ref={'path':'/authentic_parent.json','sha256':'a'*64};cp_ref={'path':'/authentic_FINAL216.pt','sha256':'b'*64};state_ref={'path':'/parent_state.json','sha256':'c'*64};initial={'path':'/INITIAL.json','sha256':'d'*64};score={'path':'/FINAL216_SCORE.json','sha256':'e'*64};steps=[{'logical_step':i+1}for i in range(216)];scores={'INITIAL':initial,'FINAL216':score};checkpoint=copy.deepcopy(r.train.make_checkpoint(parent_model,parent_optimizer,trajectory=trajectory,original_plan_ref=parent_ref,lane='fit',cursor=216,steps=steps,scores=scores,producer_runtime={}));proof=r.train.checkpoint_proof(checkpoint);parent_hash=r.core.state_sha(checkpoint);receipt={'checkpoint':cp_ref,'producer_runtime':{},'proof':copy.deepcopy(proof)}
    model=Model(1.);optimizer=torch.optim.AdamW(model.parameters(),lr=.0001);fresh=r.engine.outside_state(model);child={'schedule':{'logical_batches':432},'child':True};parent={'metadata':{'trajectory':trajectory}};plan={'parent_plan':parent_ref,'parent_checkpoint':cp_ref,'parent_score':score,'initial_score':initial,'metadata':{'parent_receipt':receipt,'trajectory':child},'inputs':{r.PREFIX+'parent_state':state_ref}};counts={k:0 for k in r.operation_limits()};seen=[]
    if defect=='wrong_proof':receipt['proof']['steps']='f'*64
    elif defect=='child_trajectory':parent['metadata']['trajectory']=child
    monkeypatch.setattr(r,'read',lambda binding:parent if binding==parent_ref else{'final':fresh});monkeypatch.setattr(r,'ref',lambda path:cp_ref);monkeypatch.setattr(torch,'load',lambda *a,**kw:copy.deepcopy(checkpoint));monkeypatch.setattr(r.train,'runtime_compatible',lambda expected,current,**kw:None);strict=r.train.strict_restore;make=r.train.make_checkpoint
    def strict_restore(*args,**kwargs):
        assert float(model.readout.weight.detach())==1. and kwargs['original_plan_ref']==parent_ref and kwargs['expected_cursor']==216
        assert kwargs['expected_state_proof']==receipt['proof'];seen.append('strict_parent');return strict(*args,**kwargs)
    def make_checkpoint(*args,**kwargs):
        assert seen==['strict_parent']and kwargs['trajectory']is trajectory and kwargs['original_plan_ref']==parent_ref and kwargs['cursor']==216;seen.append('parent_all10');return make(*args,**kwargs)
    monkeypatch.setattr(r.train,'strict_restore',strict_restore);monkeypatch.setattr(r.train,'make_checkpoint',make_checkpoint)
    if defect is None:
        restored_steps,restored_scores,restored_proof=r.restore_parent(model,optimizer,plan,{},counts,fresh)
        assert seen==['strict_parent','parent_all10']and restored_proof==proof and float(model.readout.weight.detach())==.75
        assert float(optimizer.state[next(model.parameters())]['step'])==216. and counts['checkpoint_loads']==counts['model_restores']==1
        restored_steps[0]['logical_step']=-1;restored_scores.clear()
    else:
        with pytest.raises(ValueError):r.restore_parent(model,optimizer,plan,{},counts,fresh)
        assert float(model.readout.weight.detach())==1. and not optimizer.state and 'parent_all10'not in seen
    assert r.core.state_sha(checkpoint)==parent_hash and checkpoint['steps'][0]['logical_step']==1 and set(checkpoint['scores'])=={'INITIAL','FINAL216'}and plan['metadata']['trajectory']is child


def test_identity_rebind_only_adds_unclaimed_rejection_metadata_to_existing_owner():
    old=ast.parse(subprocess.check_output(['git','show','6ab147dac6abbbc5637146c757a7de572339a56e:'+r.SELF],cwd=r.REPO,text=True));current=ast.parse((r.REPO/r.SELF).read_text());functions={n.name:n for n in current.body if isinstance(n,ast.FunctionDef)}
    assert r.NAME=='NATIVE_V3_M5_SIDE_MEAN_PASS2_20261128_002'and r.PLAN.name==r.NAME+'.json'and r.ROOT.name==r.NAME
    for before in old.body:
        if not isinstance(before,ast.FunctionDef):continue
        after=copy.deepcopy(functions[before.name])
        if before.name=='final_metadata':
            added=[n for n in after.body if isinstance(n,ast.Assign)and isinstance(n.value,ast.Call)and isinstance(n.value.func,ast.Name)and n.value.func.id=='require_rejected001'];assert len(added)==1;after.body.remove(added[0])
            refs=next(n.value for n in after.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='refs'for t in n.targets));indices=[i for i,(k,v)in enumerate(zip(refs.keys,refs.values))if k is None and isinstance(v,ast.Name)and v.id=='rejected_refs'];assert len(indices)==1;refs.keys.pop(indices[0]);refs.values.pop(indices[0])
        assert ast.dump(after)==ast.dump(before),before.name


def _rejected001_metadata(monkeypatch,tmp_path):
    name='NATIVE_V3_M5_SIDE_MEAN_PASS2_20261128_001';plan_ref={'path':'/unclaimed001.json','sha256':'a'*64};rejection_ref={'path':'/rejected001.json','sha256':'b'*64};old_design={'path':'/design001.json','sha256':'c'*64};saved_ref={'path':'/prepared001.json','sha256':'d'*64};log_ref={'path':'/prepare001.log','sha256':'e'*64};basis={'unclaimed_rejected001_plan':plan_ref,'unclaimed_rejected001_guard_rejection':rejection_ref,**{k:{'path':'/'+k+'.json','sha256':'f'*64}for k in('completed_own216_plan','completed_own216_FINAL_receipt','completed_own216_FINAL_checkpoint','matched_original_PASS2','original432_plan')}};design={'basis':basis,'model_contract':{'candidate':True},'physical_input_identity':{'same':True},'recipe':{'passes':2},'limits':{},'execution':{}};oldroot=tmp_path/name;oldsnapshot=tmp_path/'V3_M5_SIDE_MEAN_PASS2_ADMITTED_POLICY_20261128_001.json';monkeypatch.setattr(r,'ROOT',tmp_path/r.NAME);monkeypatch.setattr(r,'SNAP',tmp_path/'V3_M5_SIDE_MEAN_PASS2_ADMITTED_POLICY_20261128_002.json')
    previous={**{k:copy.deepcopy(design[k])for k in('model_contract','physical_input_identity','recipe','limits','execution')},'stage':name.lower(),'output_root':str(oldroot),'schema_version':'gx1_native_v3_m5_side_mean_pass2_plan_v1','source_owners':{r.engine.SELF:'95617170bb0a08ef150e247bc110871ec4bbd8b205387c158f0285c5bbc9a55b',**{'owner'+str(i):'0'*64 for i in range(118)}},'source_commit':'qualified001','parent_plan':basis['completed_own216_plan'],'parent_receipt':basis['completed_own216_FINAL_receipt'],'parent_checkpoint':basis['completed_own216_FINAL_checkpoint'],'matched_original_PASS2':basis['matched_original_PASS2'],'design':old_design}
    gate={'remaining_invocations':0,**{k:False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed')},'plan':plan_ref,'design':old_design};closed={**gate,'status':'CLOSED_UNCLAIMED_GUARD_REJECTED','guard_rejection':rejection_ref};saved={name.lower():{**gate,'status':'PREPARED_CLOSED_NOT_ADMITTED'},**{k:False for k in('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave')}};policy={name.lower():closed}
    rejection={'policy_at_rejection':saved_ref,'source_commit':'qualified001','status':'CLOSED_UNCLAIMED_GUARD_REJECTED','plan':plan_ref,'design':old_design,'remaining_invocations':0,**{k:False for k in('relaunch_allowed','ROOT_exists','CLAIM_exists','NN_run_entrypoint_called','admitted_policy_snapshot_exists','model_target_loss_recipe_changes')},'published_plan_preserved_without_rewrite':True,'original432_plan':basis['original432_plan'],'observed_schema':{'lane':'fit','phase_present':False},'prepare_log':log_ref};docs={plan_ref['path']:previous,rejection_ref['path']:rejection,saved_ref['path']:saved};monkeypatch.setattr(r,'read',lambda binding:docs[binding['path']]);monkeypatch.setattr(r,'ref',lambda path:log_ref);return design,policy,rejection,oldroot,oldsnapshot,log_ref


@pytest.mark.parametrize('defect',[None,'open_gate','claimed','root','snapshot','phase_only','log'])
def test_rejected001_metadata_requires_closed_unclaimed_identity_and_absent_artifacts(monkeypatch,tmp_path,defect):
    design,policy,rejection,oldroot,oldsnapshot,log_ref=_rejected001_metadata(monkeypatch,tmp_path);original={'lane':'fit'}
    if defect=='open_gate':next(iter(policy.values()))['remaining_invocations']=1
    elif defect=='claimed':rejection['CLAIM_exists']=True
    elif defect=='root':oldroot.mkdir()
    elif defect=='snapshot':oldsnapshot.write_text('{}')
    elif defect=='phase_only':original={'phase':'fit'}
    elif defect=='log':monkeypatch.setattr(r,'ref',lambda path:{**log_ref,'sha256':'0'*64})
    if defect is None:
        refs=r.require_rejected001(design,policy,original)
        assert refs=={r.PREFIX+'rejected001_policy_at_rejection':rejection['policy_at_rejection'],r.PREFIX+'rejected001_prepare_log':log_ref}
    else:
        with pytest.raises(ValueError):r.require_rejected001(design,policy,original)
