"""Synthetic Gram/state/mode checks; no native model or checkpoint execution."""
import ast,copy,json,math
from pathlib import Path
import pytest
from gx1.audit import native_future_state_m5_shared_objective_gradient_v1 as g


def gram_inputs(vectors,support=None):
    support=support or {};tasks={t:{'support':support.get(t,1),'shared_group_l2':{'group':math.sqrt(math.fsum(x*x for x in vectors[t]))}}for t in g.TASKS};pairs={}
    for i,a in enumerate(g.TASKS):
        for b in g.TASKS[i+1:]:pairs[a+'__'+b]={'status':'UNKNOWN_TASK_SUPPORT'}if not tasks[a]['support']or not tasks[b]['support']else{'status':'SUPPORTED','raw_data_gradients':{'left_task':a,'right_task':b,'cross_dot':math.fsum(x*y for x,y in zip(vectors[a],vectors[b])),'left_dot_pair_sum':123456.,'raw_pair_sum_opposes_left':True}}
    return tasks,pairs


def vectors():return {t:[0.,0.]for t in g.TASKS}


def test_allten_and_other_norms_use_full_gram_not_pair_flags_or_repeated_diagonals():
    v=vectors();v['side.M5']=[1.,0.];v['activity.M5']=[.25,0.];v['side.M15']=[-2.,0.];tasks,pairs=gram_inputs(v);r=g.all_ten_from_gram(tasks,pairs,'group',2,1)
    assert r['all_ten']['m5_side_dot_sum']==pytest.approx(-.75)and r['all_ten']['sum_norm_squared']==pytest.approx(.75**2)and r['all_ten']['cosine']==pytest.approx(-1.)and r['all_ten']['status']=='OPPOSES_M5_SIDE'
    assert r['m5_side_squared_norm']==1. and r['m5_side_dot_M5_activity']==.25 and r['m5_side_dot_other_eight']==-2.
    assert r['other_eight']['sum_norm_squared']==4. and r['other_nine']['sum_norm_squared']==pytest.approx(1.75**2)
    for p in pairs.values():p['raw_data_gradients']['left_dot_pair_sum']=-1e99;p['raw_data_gradients']['raw_pair_sum_opposes_left']=False
    assert g.all_ten_from_gram(tasks,pairs,'group',2,1)==r
    assert json.loads(g.o.development_json_bytes(r))['precision']['native_joint_backward_measured']is False


@pytest.mark.parametrize('kind',['zero','cancelled','uncertain_dot','unsupported'])
def test_zero_norm_cancellation_and_missing_task_support_stay_UNKNOWN(kind):
    v=vectors();support={}
    if kind=='cancelled':v['side.M5']=[1.,0.];v['activity.M5']=[-1.,0.]
    if kind=='uncertain_dot':v['side.M5']=[1.,0.];v['activity.M5']=[-1.+1e-15,1.]
    if kind=='unsupported':support['side.M5']=0;v['activity.M5']=[1.,1.]
    tasks,pairs=gram_inputs(v,support);r=g.all_ten_from_gram(tasks,pairs,'group',2,1);assert r['all_ten']['status'].startswith('UNKNOWN')and r['all_ten']['cosine']is None and r['all_ten']['raw_sum_opposes_M5_side']is None
    if kind=='uncertain_dot':assert r['all_ten']['status']=='UNKNOWN_DOT_WITHIN_F64_MARGIN'
    if kind=='unsupported':assert r['unsupported_tasks']==['side.M5']


@pytest.mark.parametrize('bad',['NaN','missing_pair','Cauchy','negative_norm','unsupported_nonzero'])
def test_invalid_gram_measurements_fail_instead_of_clamping_or_serializing_nonfinite(bad):
    v=vectors();v['side.M5']=[1.,0.];v['activity.M5']=[0.,1.];tasks,pairs=gram_inputs(v)
    if bad=='NaN':pairs['activity.M5__side.M5']['raw_data_gradients']['cross_dot']=math.nan
    if bad=='missing_pair':pairs.pop(next(iter(pairs)))
    if bad=='Cauchy':pairs['activity.M5__side.M5']['raw_data_gradients']['cross_dot']=2.
    if bad=='unsupported_nonzero':tasks['side.M5']['support']=0
    if bad=='negative_norm':
        v={t:[0.,0.,0.]for t in g.TASKS};active=('activity.M5','activity.M15','side.M5')
        for i,t in enumerate(active):v[t][i]=1.
        tasks,pairs=gram_inputs(v)
        for a,b in(('activity.M5','activity.M15'),('activity.M5','side.M5'),('activity.M15','side.M5')):pairs[a+'__'+b]['raw_data_gradients']['cross_dot']=-.9
    with pytest.raises(ValueError,match='M5_SHARED_GRADIENT_'):g.all_ten_from_gram(tasks,pairs,'group',3,1)


def test_F64_measurement_margin_scales_with_coordinates_and_covers_sqrt_square_roundoff():
    v=vectors();v['side.M5']=[1.,1.];tasks,pairs=gram_inputs(v);small=g.all_ten_from_gram(tasks,pairs,'group',2,1);large=g.all_ten_from_gram(tasks,pairs,'group',1000000,1000)
    assert abs(small['m5_side_squared_norm']-2.)<=small['gram_F64_measurement_margin']['side.M5']['side.M5']
    assert large['all_ten']['dot_F64_margin']>small['all_ten']['dot_F64_margin']and small['precision']['unit_roundoff_F64']==2.**-53 and small['precision']['native_joint_backward_measured']is False


def snapshot(training=False,rng='a'):
    proof={k:'a'*64 for k in('trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores')};proof['rng_state']=rng*64;return {'proof':proof,'modes':{'':training,'backbone':training,'readout':training},'grad_none':True,'nonpersistent_buffers_sha256':'c'*64}


def kernel(training,before='a',after='a'):
    return {'model_training':training,'equal_tf':False,'grad_enabled':True,'RNG_before_forward_sha256':before*64,'RNG_after_forward_sha256':after*64,'RNG_after_autograd_sha256':after*64}


@pytest.mark.parametrize('training',[False,True])
def test_gradient_mode_requires_grad_and_disables_saved_no_grad_equalTF_path(training):
    assert g.require_gradient_mode({'':training,'child':training},training,True,False)


@pytest.mark.parametrize('bad',['no_grad','equal_tf','mixed_mode','integer_mode'])
def test_wrong_actual_mode_or_equalTF_scope_is_rejected(bad):
    modes={'':True,'child':True};training=True;grad=True;equal=False
    if bad=='no_grad':grad=False
    if bad=='equal_tf':equal=True
    if bad=='mixed_mode':modes['child']=False
    if bad=='integer_mode':training=1
    with pytest.raises(ValueError,match='ACTUAL_MODE_GRAD_EQUAL_TF'):g.require_gradient_mode(modes,training,grad,equal)


@pytest.mark.parametrize('bad',['model_state','optimizer_state','trajectory','position','scores','steps','modes','NPbuffer','grad'])
def test_observation_catches_immutable_mutation_before_mode_RNG_cleanup(bad):
    before=snapshot();after=copy.deepcopy(before)
    if bad in before['proof']:after['proof'][bad]='b'*64
    if bad=='modes':after['modes']['readout']=True
    if bad=='NPbuffer':after['nonpersistent_buffers_sha256']='b'*64
    if bad=='grad':after['grad_none']=False
    with pytest.raises(ValueError,match='PRECLEANUP_IMMUTABLE_MUTATION'):g.require_immutable(before,after,before['proof'],'c'*64)


@pytest.mark.parametrize('case',['EVAL','TRAIN','EVAL_advanced','TRAIN_not_advanced','autograd_draw'])
def test_RNG_contract_separates_forward_draws_from_ten_autograd_calls(case):
    training=case.startswith('TRAIN')or case=='autograd_draw';before=snapshot(training);after=snapshot(training,'b'if training else'a');k=kernel(training,'a','b'if training else'a')
    if case=='EVAL_advanced':after['proof']['rng_state']='b'*64;k=kernel(False,'a','b')
    if case=='TRAIN_not_advanced':after['proof']['rng_state']='a'*64;k=kernel(True,'a','a')
    if case=='autograd_draw':k['RNG_after_autograd_sha256']='d'*64
    if case in('EVAL','TRAIN'):assert all(g.require_observation_state(before,after,before['proof'],'c'*64,training,k).values())
    else:
        with pytest.raises(ValueError,match='MODE_OR_RNG_CONTRACT'):g.require_observation_state(before,after,before['proof'],'c'*64,training,k)


def test_original_ten_term_autograd_and_pairwise_numerical_loops_are_AST_identical():
    old=ast.parse(Path(g.o.__file__).read_text());new=ast.parse(Path(g.__file__).read_text());oldprobe=next(n for n in old.body if isinstance(n,ast.FunctionDef)and n.name=='direction_gradient_probe');newprobe=next(n for n in new.body if isinstance(n,ast.FunctionDef)and n.name=='gradient_kernel')
    for expression in('enumerate(tasks)','groups.items()'):
        a=next(n for n in ast.walk(oldprobe)if isinstance(n,ast.For)and ast.unparse(n.iter)==expression);b=next(n for n in ast.walk(newprobe)if isinstance(n,ast.For)and ast.unparse(n.iter)==expression);assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
    calls=[n for n in ast.walk(newprobe)if isinstance(n,ast.Call)];forward=next(n for n in calls if ast.unparse(n.func)=='core.future_cuda_forward');assert [(k.arg,ast.literal_eval(k.value))for k in forward.keywords]==[('equal_tf',False)]
    assert not any(ast.unparse(n.func).endswith(('.train','.eval','.restore_training_rng','.zero_grad','.backward','.step'))for n in calls)


@pytest.mark.parametrize('admitted',[False,True])
def test_typed_gate_never_authorizes_training_and_budget_remains_six_ten_task_observations(admitted):
    binding={'path':'/new/plan.json','sha256':'a'*64};gate=g.gate(binding,admitted);assert g.require_gate(gate,binding,admitted)==gate and gate['training_authorized']is gate['test_authorized']is gate['spending_authorized']is False
    gate['remaining_invocations']=bool(admitted)
    with pytest.raises(ValueError,match='TYPED_GATE'):g.require_gate(gate,binding,admitted)
    limits=g.operation_limits();assert len(limits)==24 and limits['gradient_observations']==limits['model_forwards']==6 and limits['autograd_calls']==60 and limits['checkpoint_loads']==limits['authentic_checkpoint_prechecks']==limits['model_restores']==1 and all(limits[k]==0 for k in('optimizer_steps','backward_calls','checkpoint_writes','logit_archive_writes','normalization_fits','prior_fits'))


def test_IO_allows_only_authentic_input_payloads_and_no_new_array_or_checkpoint_outputs(tmp_path):
    plan={'inputs':{'cp':{'path':'/original/FINAL1080.pt','sha256':'a'*64},'json':{'path':'/original/receipt.json','sha256':'b'*64}}};allowed=g.payload_allowlist(plan,tmp_path);assert allowed=={'/original/FINAL1080.pt'};g.o.development_io_audit(allowed,'open',('/original/FINAL1080.pt','rb',0))
    for name in('FINAL1080.pt','LOGITS.npz'):
        with pytest.raises(RuntimeError,match='PAYLOAD_PATH_FORBIDDEN'):g.o.development_io_audit(allowed,'open',(str(tmp_path/name),'rb',0))


@pytest.mark.parametrize('bad',['mode','RNG'])
def test_precleanup_rejects_unallowed_modes_or_rng_even_if_later_full10_could_be_restored(bad):
    state=snapshot(True,'b');expected=snapshot(True)['proof'];modes=copy.deepcopy(state['modes']);invariants=[{'checks':{'immutable':True,'RNG':True}}for _ in range(6)]
    if bad=='mode':state['modes']['readout']=False
    else:state['proof']['rng_state']='d'*64
    checks=g.precleanup_checks(state,expected,'c'*64,modes,True,'b'*64,invariants);assert not all(checks.values())
    assert checks['all_six_observation_checks_pass']is True and (checks['declared_named_modes']is False if bad=='mode'else checks['RNG_matches_last_verified_observation']is False)


def test_canonical_main_preflight_argument_attribute_and_metadata_shape(monkeypatch,capsys,tmp_path):
    import sys,torch
    sha='a'*64;binding={'path':'/new/plan.json','sha256':sha};policy={'path':'/new/policy.json','sha256':'b'*64};calls=[]
    monkeypatch.setattr(sys,'argv',['program','--v3-m5-shared-objective-gradient-plan-sha256',sha,'--preflight']);monkeypatch.setattr(g,'ROOT',tmp_path/'uncreated')
    monkeypatch.setattr(g.guard,'require_native_v3_m5_shared_objective_gradient_execution',lambda **kw:calls.append(kw));monkeypatch.setattr(g,'inspect',lambda value,admitted:({'physical_input_identity':{'fresh':True}},binding,policy,{}));monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    g.main();value=json.loads(capsys.readouterr().out);assert value['status']==g.STATUS_PREFLIGHT and value['plan']==binding and value['models']==value['payloads_decoded']==0 and value['CUDA_initialized']is value['CLAIM_created']is False and calls==[{'plan_sha256':sha}]
    monkeypatch.setattr(sys,'argv',['program','--v3-frozen-block-attribution-plan-sha256',sha,'--preflight'])
    with pytest.raises(SystemExit)as exc:g.main()
    assert exc.value.code==2
