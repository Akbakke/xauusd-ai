"""Synthetic metadata, arithmetic, tiny CPU parity and consumed-failure tests only."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from gx1.audit import measure_native_future_state_throughput_v1 as o


def binding(name='plan.json'):
    return {'path':'/synthetic/'+name,'sha256':'a'*64}


def test_frozen_schedule_counts_are_actual_forward_and_backward_geometry():
    parity=sum(384//b for b in (64,96))
    train=2+sum(384//b for b in o.TRAIN_ORDER)
    evaluate=2+sum((384+b-1)//b for b in o.EVAL_ORDER)
    assert (parity,train,evaluate)==(10,22,18)
    assert o.LIMITS['model_forwards']==o.LIMITS['backbone_forwards']==50==parity+train+evaluate
    assert o.LIMITS['backward_calls']==32==parity+train and o.LIMITS['gradient_clip_calls']==22
    assert o.LIMITS['measurement_writes']==11 and o.LIMITS['allocator_boundary_calls']==14
    assert all(o.LIMITS[k]==0 for k in ('optimizer_steps','normalization_fits','prior_fits','autograd_calls','CONTROL_rows_scored','TEST_rows'))
    assert o.LIMITS['checkpoint_loads']==o.LIMITS['model_state_restores']==1


def test_support_weighted_numerator_is_not_an_average_of_microbatch_means():
    x=torch.tensor(2.,requires_grad=True)
    first={'loss_sums':{'activity':torch.stack([x,x*2]),'side':torch.stack([x*3])}}
    second={'loss_sums':{'activity':torch.stack([x*4]),'side':torch.stack([x*5])}}
    total=o.weighted_numerator(first,9)+o.weighted_numerator(second,9)
    total.backward()
    assert float(total)==pytest.approx(30/9) and float(x.grad)==pytest.approx(15/9)
    assert float(total)!=pytest.approx(((12/2)+(18/7))/2)
    with pytest.raises(ValueError,match='GLOBAL_KNOWN'):o.weighted_numerator(first,0)


@pytest.mark.parametrize('bad',['/sealed/TEST.py','../escape.py','gx1/unexpected.npz'])
def test_exact_source_inventory_rejects_before_any_hash(monkeypatch,bad):
    owners=dict.fromkeys(o.SOURCE_PATHS,'a'*64);owners[bad]='b'*64
    monkeypatch.setattr(o.c,'sha',lambda *a:pytest.fail('unvalidated source was hashed'))
    with pytest.raises(ValueError,match='SOURCE_SET'):o.source_inventory(owners)


def test_parent_inventory_is_checked_before_numeric_hash_and_guard_bridge(monkeypatch):
    monkeypatch.setattr(o.c,'future_cuda_source_inventory',lambda v:(_ for _ in()).throw(ValueError('old inventory')))
    monkeypatch.setattr(o.c,'sha',lambda *a:pytest.fail('hash before old inventory'))
    with pytest.raises(ValueError,match='old inventory'):o.source_bridge({'/sealed/weights.pt':'a'*64})


def test_unexpected_input_roles_cannot_read_any_parent_or_payload(monkeypatch):
    monkeypatch.setattr(o,'read',lambda *a:pytest.fail('parent opened before exact roles'))
    with pytest.raises(ValueError,match='INPUT_ROLES'):o.metadata({'checkpoint':binding('weights.pt')})


@pytest.mark.parametrize('suffix',['.pt','.npz','.parquet'])
def test_json_reader_never_hashes_payload(monkeypatch,suffix):
    monkeypatch.setattr(o.c,'read',lambda *a:pytest.fail('payload hashed or read'))
    with pytest.raises(ValueError,match='JSON_REFERENCE'):o.read(binding('forbidden'+suffix))


def test_first384_is_input_chronology_only():
    rows=np.arange(1000,5000,dtype=np.int64)
    actual=o.selected_rows({'rows':rows,'truth':{'activity_known':np.zeros((4000,5),bool)}})
    np.testing.assert_array_equal(actual,rows[:384])
    with pytest.raises(ValueError,match='FIRST384'):o.selected_rows({'rows':rows[:383]})


def test_selection_uses_only_two_completed_fixed_passes_and_throughput():
    records=[]
    for b,seconds in ((64,2.),(96,1.)):
        records.extend([{'mode':'train','batch_rows':b,'rows':384,'wall_seconds':seconds,
            'completed_under_limits':True,'fake_accuracy':0. if b==96 else 1.}for _ in range(2)])
    records.append({'mode':'train','batch_rows':256,'rows':384,'wall_seconds':.001,'completed_under_limits':False})
    assert o.select_fastest(records,'train')['batch_rows']==96
    assert o.select_fastest(records,'train')['observed_rows_per_second']==384
    with pytest.raises(ValueError,match='NO_COMPLETED'):o.select_fastest(records[:1],'train')


def test_gradient_parity_rejects_vacuous_body_and_unused_parameter_drift():
    zero={'backbone.weight':np.zeros((2,2),np.float32)}
    with pytest.raises(ValueError,match='NONVACUOUS'):o.compare_gradients(zero,zero)
    real={'backbone.weight':np.ones((2,2),np.float32),'readout.unused':None}
    assert o.compare_gradients(real,real)['parameters_compared']==1
    with pytest.raises(ValueError,match='UNUSED_PARAMETER'):o.compare_gradients(real,{**real,'readout.unused':np.zeros(1,np.float32)})


def _inspect_fixture(monkeypatch,tmp_path):
    pr=binding();policy_ref=binding('policy.json')
    plan={'source_owners':dict.fromkeys(o.SOURCE_PATHS,'a'*64),'inputs':{},'source_base_commit':'a'*40,
        'metadata':{'runtime':{'synthetic':'runtime'}}}
    monkeypatch.setattr(o,'ROOT',tmp_path/'fresh')
    gate=o.gate_expected(pr,admitted=False)
    policy={k:False for k in ('training_enabled','native_training_enabled','native_launch_authorized','full_epoch_training_allowed','full_val_allowed')}
    policy[o.PARENT]={'goal_status':'ACTIVE','large_training_qualified':False,o.GATE:gate}
    monkeypatch.setattr(o,'PLAN',Path(pr['path']));monkeypatch.setattr(o,'read',lambda r:plan if r==pr else policy)
    monkeypatch.setattr(o,'build_plan',lambda **kw:plan);monkeypatch.setattr(o.c,'ref',lambda path:policy_ref)
    monkeypatch.setattr(o.subprocess,'check_output',lambda args,**kw:'work/gx1-current\n'if 'branch'in args else 'a'*40+'\n')
    monkeypatch.setattr(o.c,'collect_future_cuda_runtime_metadata',lambda:{'synthetic':'runtime'})
    monkeypatch.setattr(o.c,'future_cuda_runtime_matches',lambda a,b:None)
    return plan,policy,pr


def test_preflight_is_closed_exact_source_and_one_use_before_payload(monkeypatch,tmp_path):
    plan,policy,pr=_inspect_fixture(monkeypatch,tmp_path)
    monkeypatch.setattr(torch,'load',lambda *a,**kw:pytest.fail('preflight opened checkpoint'))
    monkeypatch.setattr(np,'load',lambda *a,**kw:pytest.fail('preflight opened arrays'))
    assert o.inspect('a'*64,admitted=False)[0]is plan
    policy['training_enabled']=True
    with pytest.raises(ValueError,match='TRAIN_FLAGS'):o.inspect('a'*64,admitted=False)
    policy['training_enabled']=False;policy[o.PARENT][o.GATE]['remaining_invocations']=False
    with pytest.raises(ValueError,match='ONEUSE'):o.inspect('a'*64,admitted=False)
    plan['source_owners']['/sealed/weights.pt']='b'*64
    with pytest.raises(ValueError,match='SOURCE_SET'):o.inspect('a'*64,admitted=False)


def test_packet_has_exact_bound256_and_never_passes_truth_forward():
    calls=[]
    class Provider:
        source_row=np.arange(400,dtype=np.int64)
        def gather(self,rows,*,max_rows):
            calls.append((len(rows),max_rows));return {'seq_x':np.ones((len(rows),5,2),np.float32)}
    context={'provider':Provider(),'rows':np.arange(400,dtype=np.int64),'truth':{'issue_ns':np.arange(400)}}
    p=o.packet(context,np.arange(256,dtype=np.int64));assert calls==[(256,256)]
    assert set(p['features'])=={'seq_x'}and set(p['truth'])=={'issue_ns'}
    with pytest.raises(ValueError,match='MAX256'):o.packet(context,np.arange(257,dtype=np.int64))


def _tiny_context(monkeypatch):
    from tests.test_native_future_state_cpu_mechanics_v1 import packet
    plan,prior,packets,old,opt=packet();target=plan['metadata']['target_contract'];rows=np.arange(384,dtype=np.int64)
    tick=300_000_000_000;issues=(rows+1)*tick;dur=np.array([target['tf_duration_ns'][tf]for tf in target['timeframes']],np.int64)
    origin=np.array([target['tf_origin_ns'][tf]for tf in target['timeframes']],np.int64)
    starts=((issues[:,None]-origin+dur-1)//dur)*dur+origin;known=np.ones((384,5),bool)
    active=np.broadcast_to((rows%3!=0)[:,None],known.shape).copy();side=active&np.broadcast_to((rows%5!=0)[:,None],known.shape)
    truth={'issue_ns':issues,'target_start_ns':starts,'validity_ns':starts+dur,'target_present':known.copy(),
        'mature':known.copy(),'nominal_complete':known.copy(),'state_window_complete':known.copy(),
        'partial_range_active':np.zeros_like(known),'activity_known':known.copy(),'activity':active,
        'side_known':side,'side_up':side&np.broadcast_to((rows%2==0)[:,None],known.shape)}
    values=np.linspace(-1,1,384*5*2,dtype=np.float32).reshape(384,5,2)
    class Provider:
        source_row=rows
        def gather(self,selected,*,max_rows):return {'seq_x':values[selected]}
    class Body(nn.Module):
        def __init__(self):super().__init__();self.linear=nn.Linear(2,2);self.dropout=nn.Dropout(.05)
        def forward(self,**features):return {'entry_q_timeframe_hidden':self.dropout(self.linear(features['seq_x']))}
    class Model(nn.Module):
        def __init__(self):super().__init__();self.backbone=Body();self.readout=old.readout
        def forward(self,**features):return self.readout(self.backbone(**features)['entry_q_timeframe_hidden'])
    model=Model()
    with torch.no_grad():
        for head in [*model.readout.activity_heads.values(),*model.readout.side_heads.values()]:head.weight.fill_(.03)
    monkeypatch.setattr(o.c,'restore_training_rng',o.c.future_cpu_restore_rng)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda:1024)
    def forward(m,features,*,equal_tf=False):
        return m(**features),None,{'batch_eval_active':equal_tf,'scope_enabled':equal_tf,
            'grad_enabled':torch.is_grad_enabled(),'model_training':m.training}
    monkeypatch.setattr(o.c,'future_cuda_forward',forward)
    return model,{'provider':Provider(),'rows':rows,'truth':truth,'target_contract':target},o.c.future_cpu_rng()


def test_actual_tiny_eval_grad_cross_batch_parity_is_nonvacuous_and_read_only(monkeypatch):
    model,context,rng=_tiny_context(monkeypatch);before=o.c.state_sha(model.state_dict());counts=dict.fromkeys(o.LIMITS,0)
    reference=None;support=None
    for batch in (64,96):
        record,arrays,grads=o._cohort(model,context,context['rows'],batch,'parity',counts,rng)
        if reference is None:reference=(arrays,grads);support=record['support']
        assert o.compare_arrays(reference[0],arrays)
        assert o.compare_gradients(reference[1],grads)['all_qualified']
        assert record['support']==support and record['global_known_activity_cells']==1920
    assert counts['backward_calls']==10 and counts['gradient_clip_calls']==0
    assert o.c.state_sha(model.state_dict())==before and all(p.grad is None for p in model.parameters())
    assert o.c.state_sha(o.c.future_cpu_rng())==o.c.state_sha(rng)


def test_actual_tiny_train_timing_and_eval_modes_never_step_or_mutate_weights(monkeypatch):
    model,context,rng=_tiny_context(monkeypatch);counts=dict.fromkeys(o.LIMITS,0);before=o.c.state_sha(model.state_dict())
    monkeypatch.setattr(torch.optim.AdamW,'step',lambda *a,**kw:pytest.fail('benchmark optimizer update'))
    train,_,_=o._cohort(model,context,context['rows'],96,'train',counts,rng)
    evaluate,arrays,_=o._cohort(model,context,context['rows'],256,'eval',counts,rng)
    assert train['rows']==evaluate['rows']==384 and counts['backward_calls']==counts['gradient_clip_calls']==4
    assert evaluate['activation']['batch_eval_active']and not evaluate['activation']['grad_enabled']
    assert arrays['timeframe_hidden'].shape==(384,5,2)and o.c.state_sha(model.state_dict())==before


def _run_fixture(monkeypatch,tmp_path):
    from gx1.contracts import gx1_capped_execution_v1 as guard
    root=tmp_path/'out';monkeypatch.setattr(o,'ROOT',root);pr=binding();policy=binding('policy.json')
    live={'wsl_boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'physical_windows_boot_id':701}
    refs={k:binding(k+'.json')for k in ('source_snapshot','normalization','input_binding_ref','prior','dataset','native_manifest')}
    plan={'inputs':{},'metadata':{'function':refs,'donor_checkpoint':binding('cursor3.pt')}}
    proof={'plan':pr,'output_root':str(root),'outer_seconds':1800,'internal_seconds':1770}
    monkeypatch.setattr(guard,'require_native_future_state_throughput_execution',lambda **kw:proof)
    monkeypatch.setattr(o,'inspect',lambda *a,**kw:(plan,pr,policy,live));monkeypatch.setattr(o,'bookend',lambda *a:True)
    monkeypatch.setattr(o.c,'physical_windows_boot_id',lambda:701)
    return root,plan,pr


def test_preclaim_rejection_leaves_no_claim_or_output(monkeypatch,tmp_path):
    root,plan,pr=_run_fixture(monkeypatch,tmp_path)
    def blocked(*a,**kw):raise ValueError('preclaim gate')
    monkeypatch.setattr(o,'inspect',blocked)
    with pytest.raises(ValueError,match='preclaim gate'):o.run('a'*64)
    assert not root.exists()


def test_OOM_failure_consumes_once_preserves_completed_measurement_and_resets_timer(monkeypatch,tmp_path):
    root,plan,pr=_run_fixture(monkeypatch,tmp_path);calls=[]
    def fail(plan,pr,counts,artifacts,progress):
        calls.append(True);progress['stage']='parity_B96';counts['model_forwards']=1
        artifacts.append(o.publish('EVAL_B64_PASS001.json',{'completed':'synthetic'}))
        raise torch.cuda.OutOfMemoryError('synthetic allocation rejection')
    monkeypatch.setattr(o,'physical',fail)
    with pytest.raises(torch.cuda.OutOfMemoryError):o.run('a'*64)
    terminal=json.loads((root/'TERMINAL.json').read_text())
    assert calls==[True]and terminal['status']=='FAILED_CONSUMED'and terminal['remaining_invocations']==0
    assert terminal['relaunch_allowed']is False and terminal['training_authorized']is False
    assert terminal['failed_stage']=='parity_B96'and len(terminal['completed_measurements'])==1
    assert (root/'CLAIM.json').is_file()and (root/'EVAL_B64_PASS001.json').is_file()and not(root/'RESULT.json').exists()
    assert o.signal.getitimer(o.signal.ITIMER_REAL)==(0.,0.)


def test_cli_metadata_preflight_is_fixed_and_never_decodes(monkeypatch,capsys):
    import sys
    monkeypatch.setattr(o,'inspect',lambda *a,**kw:({},binding(),binding('policy.json'),{'observed_utc':'synthetic'}))
    monkeypatch.setattr(torch,'load',lambda *a,**kw:pytest.fail('preflight checkpoint'))
    monkeypatch.setattr(np,'load',lambda *a,**kw:pytest.fail('preflight array'))
    monkeypatch.setattr(sys,'argv',['leaf','--plan-sha256','a'*64,'--preflight']);o.main()
    assert json.loads(capsys.readouterr().out)['claim_created']is False
    monkeypatch.setattr(sys,'argv',['leaf','--preflight','--plan-sha256','a'*64])
    with pytest.raises(ValueError,match='EXACT_CLI'):o.main()


def _consumer_fixture(monkeypatch):
    report={'counts':dict(o.LIMITS),'optimizer_steps':0,'whole_TRAIN_INITIAL_replaced':False,
        'production_recipe_selected':False,'selection_criterion':'max_observed_rows_per_second_qualified_under_limits_only',
        'allocator_policy':'allocator_cold_at_measurement_phase_boundary','allocator_boundaries':[{}for _ in range(14)],
        'timing_excludes_allocator_cleanup':True,'unqualified_training_batch_rows':[128],'B128_production_candidate':False}
    table={};plan={'stage':o.STAGE,'limits':dict(o.LIMITS),'metadata':{'function':{'same':'current'},'source_bridge':{},'runtime':{}}}
    for mode,batches in (('train',(64,96)),('eval',(64,256))):
        report[mode]={}
        for batch in batches:
            seconds=2. if batch==64 else 1.;refs=[]
            for i in (1,2):
                r=binding(mode+str(batch)+'_'+str(i)+'.json');refs.append(r)
                table[r['path']]={'mode':mode,'batch_rows':batch,'rows':384,'completed_under_limits':True,'wall_seconds':seconds}
            proof=binding(mode+str(batch)+'_proof.json')
            table[proof['path']]={'batch_rows':batch,'rows':384,'gradients':{'all_qualified':True,'nonzero_backbone_coordinates':1},
                'arrays':{'hidden':{'qualified':True}},'numerical_parity':{'hidden':{'qualified':True}}}
            report[mode][str(batch)]={'qualified':True,'measured_rows':768,'elapsed_seconds':2*seconds,
                'rows_per_second':384/seconds,'peak_reserved_bytes':1024,'measurement_refs':refs,'parity_ref':proof}
        report['selected_'+mode+'_batch_rows']=min(batches,key=lambda b:(-report[mode][str(b)]['rows_per_second'],b))
    result={'stage':o.STAGE,'plan':binding('plan.json'),'report':report};terminal={'stage':o.STAGE}
    table['/synthetic/plan.json']=plan
    monkeypatch.setattr(o.c,'future_cuda_complete',lambda *args:(result,terminal))
    monkeypatch.setattr(o,'read',lambda r:table[r['path']])
    return report,table


def test_JSON_only_consumer_validates_zero_updates_all_configs_roles_and_parity(monkeypatch):
    report,table=_consumer_fixture(monkeypatch)
    result=o.require_throughput_result(binding('result.json'),binding('terminal.json'))
    assert result['train_batch_rows']==96 and result['eval_batch_rows']==256
    report['optimizer_steps']=1
    with pytest.raises(ValueError,match='ZERO_UPDATE'):o.require_throughput_result(binding(),binding())
    report['optimizer_steps']=0;table['/synthetic/train96_proof.json']['gradients']['all_qualified']=False
    with pytest.raises(ValueError,match='TRAIN_PARITY'):o.require_throughput_result(binding(),binding())


def test_fixed003_allocator_policy_is_postclaim_and_outside_measurement_timer():
    import ast
    source=Path(o.__file__).read_text();tree=ast.parse(source)
    assert o.STAGE.endswith('_003')and o.GATE=='throughput_003'
    assert o.PLAN.name=='NATIVE_FUTURE_STATE_THROUGHPUT_20261121_003.json'
    assert o.ROOT.name=='NATIVE_FUTURE_STATE_THROUGHPUT_20261121_003'
    assert len(o.SOURCE_PATHS)==64
    assert 'gx1/audit/native_future_state_training_v1.py'in o.SOURCE_PATHS
    physical=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='physical')
    measure=next(n for n in ast.walk(physical)if isinstance(n,ast.FunctionDef)and n.name=='measure')
    calls=[n for n in ast.walk(measure)if isinstance(n,ast.Call)]
    release=next(n for n in calls if isinstance(n.func,ast.Name)and n.func.id=='release_phase_allocator_cache')
    cohort=next(n for n in calls if isinstance(n.func,ast.Name)and n.func.id=='_cohort')
    diagnostic=next(n for n in calls if isinstance(n.func,ast.Name)and n.func.id=='print')
    assert release.lineno<diagnostic.lineno<cohort.lineno
    assert any(k.arg=='flush'and isinstance(k.value,ast.Constant)and k.value.value is True for k in diagnostic.keywords)
    assert not any(isinstance(n,ast.ImportFrom)and n.module=='gx1.audit.native_future_state_training_v1'for n in tree.body)
    assert not any(isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr in('empty_cache','reset_peak_memory_stats')for n in ast.walk(tree))


def test_003_rejects_old_B128_candidate_scope_before_forward(monkeypatch):
    monkeypatch.setattr(o.c,'restore_training_rng',lambda *a:pytest.fail('old scope reached CUDA/RNG phase'))
    with pytest.raises(ValueError,match='MEASUREMENT_GEOMETRY'):
        o._cohort(None,None,None,128,'train',{},None)
    records=[{'mode':'train','batch_rows':128,'rows':384,'wall_seconds':1.,'completed_under_limits':True}]*2
    with pytest.raises(ValueError,match='CANDIDATE_SCOPE'):o.select_fastest(records,'train')
    monkeypatch.setattr(o.c,'publish',lambda *a:pytest.fail('old scope output was published'))
    for name in ('TRAIN_B128_PASS001.json','BATCH_PARITY_B128.json'):
        with pytest.raises(ValueError,match='OUTPUT_NAME'):o.publish(name,{})


def test_003_consumer_rejects_old_three_training_candidates(monkeypatch):
    report,table=_consumer_fixture(monkeypatch)
    report['train']['128']=copy.deepcopy(report['train']['96'])
    with pytest.raises(ValueError,match='COMPLETE_CANDIDATES'):
        o.require_throughput_result(binding('result.json'),binding('terminal.json'))

# BEGIN GX1 CURRENT TA PERFORMANCE TESTS 20261129 001
def test_current_ta_performance_counts_include_genuine_updates_and_all_IO():
    limits=o.current_ta_performance_limits()
    assert limits['model_forwards']==limits['backbone_forwards']==limits['readout_forwards']==16
    assert limits['optimizer_steps']==limits['backward_calls']==limits['observer_records']==9
    assert limits['scoring_forwards']==7
    assert all(limits[k]==17 for k in('checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_loads','checkpoint_receipt_writes'))
    assert all(limits[k]==0 for k in('checkpoint_loads','model_restores','normalization_fits','prior_fits','CONTROL_VAL_TEST_rows'))


def _current_ta_synthetic_axis():
    count=70910
    return np.concatenate([np.datetime64(str(year)+'-01-01T00:05','ns').astype(np.int64)
        +np.arange(count,dtype=np.int64)*300_000_000_000 for year in range(2021,2026)])


def test_current_ta_selection_uses_entire_year_batches_and_real_tails_not_labels():
    issues=_current_ta_synthetic_axis();source=np.arange(len(issues),dtype=np.int64)
    batches=o.c.all_score_batches(source,96)
    canonical={'rows':354550,'batch_issue_ns_sha256':[o.c.digest(issues[t])for t in batches],
        'batch_source_rows_sha256':[o.c.digest(source[t])for t in batches]}
    selected=o.current_ta_performance_selection(issues,source,canonical)
    assert selected['training_order'][:2]==[0,1] and len(selected['training_order'])==9
    for width,tail in(('96',22),('256',246)):
        cells=selected[width]
        assert len(cells['selected_indices'])==6 and cells['bindings'][-1]['rows']==tail
        assert sum(cells['canonical_full_batches_by_issue_year'].values())==(3693 if width=='96' else 1384)
        for year,j in zip(range(2021,2026),cells['selected_indices'][:5]):
            observed=issues[cells['batches'][j]].astype('datetime64[ns]').astype('datetime64[Y]').astype(np.int64)+1970
            assert np.all(observed==year)
    canonical['batch_issue_ns_sha256'][-1]='0'*64
    with pytest.raises(ValueError,match='ALL_CLOCK_HASHES'):o.current_ta_performance_selection(issues,source,canonical)


def test_current_ta_projection_weights_actual_clock_counts_and_keeps_limitations():
    train=[{'rows':96,'issue_year':y,'wall_seconds':float(y-2020)}for y in range(2021,2026)]
    train.append({'rows':22,'issue_year':2025,'wall_seconds':.2})
    evaluate=[{'rows':256,'issue_year':y,'wall_seconds':float(y-2020)/2}for y in range(2021,2026)]
    evaluate.append({'rows':246,'issue_year':2025,'wall_seconds':.45})
    cp=[{'wall_seconds':.1}for _ in range(17)]
    counts={'96':dict(zip(map(str,range(2021,2026)),[1000,900,800,600,393])),
        '256':dict(zip(map(str,range(2021,2026)),[400,350,300,200,134]))}
    result=o.current_ta_performance_projection(train,evaluate,cp,10.,counts)
    expected=sum(r['wall_seconds']*counts['96'][str(r['issue_year'])]for r in train[:-1])+.2
    assert result['TRAIN_seconds_estimate']==pytest.approx(expected)
    assert result['17_checkpoint_IO_sample_seconds']==pytest.approx(1.7)
    assert result['observed_full_batch_minmax_extrapolation_seconds'][0]<result['total_seconds_estimate']<result['observed_full_batch_minmax_extrapolation_seconds'][1]
    assert 'not measured whole epoch' in result['scope']
    with pytest.raises(ValueError,match='PROJECTION_MEASUREMENTS'):
        o.current_ta_performance_projection(train[:-1],evaluate,cp,10.,counts)


def test_current_ta_metadata_rejects_numerical_drift_before_current_source_IO(monkeypatch):
    protocol={'parent_MAIN_plan':binding('parent.json'),'parent_source_owners':{'gx1/contracts/model.py':'a'*64}}
    parent={'source_owners':protocol['parent_source_owners']}
    q={'status':'PASS_SOURCE_ONLY','protocol':o.CTP_PROTOCOL,'parent_MAIN_plan':protocol['parent_MAIN_plan'],
        'permitted_parent_changes':list(o.CTP_CHANGED),'focused_tests':{'passed':1,'failed':0,'exit_code':0},
        'source_owners':{'gx1/contracts/model.py':'b'*64}}
    qref={'path':str(o.CTP_E/'SOURCE_QUALIFICATION.json'),'sha256':'c'*64}
    monkeypatch.setattr(o,'current_ta_performance_protocol',lambda:protocol)
    monkeypatch.setattr(o,'read',lambda r:parent if r==protocol['parent_MAIN_plan'] else q)
    monkeypatch.setattr(o.c,'ref',lambda *_:pytest.fail('source IO before numerical drift refusal'))
    with pytest.raises(ValueError,match='NUMERICAL_SOURCE_UNCHANGED'):o.current_ta_performance_metadata(qref)


def test_current_ta_source_bridge_preserves_exact_legacy_owner_and_tests():
    bridge=o.current_ta_performance_source_bridge()
    assert set(bridge)=={'gx1/audit/measure_native_future_state_throughput_v1.py','tests/test_native_future_state_throughput_v1.py'}
    assert all(v['before_sha256']!=v['after_sha256']for v in bridge.values())


@pytest.mark.parametrize('flag',list(o.CTP_FLAGS))
def test_current_ta_admission_cannot_inherit_open_flags(monkeypatch,flag):
    policy=dict.fromkeys(o.CTP_FLAGS,False);policy[flag]=True
    with pytest.raises(ValueError,match='GLOBAL_FLAGS'):o.current_ta_performance_validate_flags(policy,False,'trial')


def test_current_ta_other_trial_and_legacy_lanes_must_be_closed():
    policy={k:j<3 for j,k in enumerate(o.CTP_FLAGS)}
    policy['native_old']={'remaining_invocations':1,'execution_authorized':True}
    with pytest.raises(ValueError,match='OLD_ROUTES_CLOSED'):o.current_ta_performance_validate_flags(policy,True,'trial')
    policy['native_old']={'remaining_invocations':0,'execution_authorized':False,
        'lane_gates':{'old':{'remaining_invocations':1,'execution_authorized':True}}}
    with pytest.raises(ValueError,match='OLD_LANES_CLOSED'):o.current_ta_performance_validate_flags(policy,True,'trial')


@pytest.fixture
def current_ta_lifecycle(monkeypatch,tmp_path):
    from gx1.audit import native_provider_hlc_learning_v1 as owner
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import native_future_state_m5_side_mean_cold_v1 as cold
    from gx1.contracts import market_state_ta_integrated_model_v1 as models
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    torch.manual_seed(19)
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__();self.backbone=nn.Linear(1,1);self.readout=nn.Linear(1,10)
            self.research_objective={'tiny':'current'};self.training_objective='M5_side_mean'
        def forward(self,seq_x):
            z=self.readout(self.backbone(seq_x))
            return {'activity_logits':z[:,:5],'side_logits':z[:,5:]}
    model=Tiny();rng=[0];events=[]
    monkeypatch.setattr(o.c,'training_rng',lambda:{'rng':rng[0]})
    issues=_current_ta_synthetic_axis();source=np.arange(len(issues),dtype=np.int64)
    context={'truth':{'issue_ns':issues},'source_rows':source,'normalization':{},'input_binding':{},
        'prior':{},'target_contract':{}}
    selected={'96':{'selected_indices':[0,739,1478,2216,2955,3693],
        'batches':o.c.all_score_batches(source,96),'bindings':[],
        'canonical_full_batches_by_issue_year':dict(zip(map(str,range(2021,2026)),[739,739,738,739,738]))},
        '256':{'selected_indices':[0,278,555,831,1109,1384],
        'batches':o.c.all_score_batches(source,256),'bindings':[],
        'canonical_full_batches_by_issue_year':dict(zip(map(str,range(2021,2026)),[277,277,277,277,276]))}}
    # Compute first full batch in each year instead of guessing membership in the lifecycle fake.
    years=issues.astype('datetime64[ns]').astype('datetime64[Y]').astype(np.int64)+1970
    for key in('96','256'):
        width=int(key);bs=selected[key]['batches']
        selected[key]['selected_indices']=[next(j for j,t in enumerate(bs)if len(t)==width and np.all(years[t]==y))for y in range(2021,2026)]+[len(bs)-1]
        selected[key]['bindings']=[{'batch_index':j,'rows':len(bs[j])}for j in selected[key]['selected_indices']]
        selected[key]['canonical_full_batches_by_issue_year']={str(y):int(sum(len(t)==width and years[t[0]]==y for t in bs))for y in range(2021,2026)}
    selected['training_order']=[0,1,*selected['96']['selected_indices'],0]
    monkeypatch.setattr(o,'current_ta_performance_selection',lambda *_:selected)
    monkeypatch.setattr(owner.adapter,'load_context',lambda _:context)
    def packet(ctx,take):
        events.append(('packet',len(take)))
        return {'features':{'seq_x':torch.ones((len(take),1))},'truth':{'issue_ns':issues[take]}}
    monkeypatch.setattr(owner.adapter,'packet',packet)
    monkeypatch.setattr(models,'build_native_future_state_model',lambda **_:model)
    monkeypatch.setattr(o.c,'future_cuda_seed_and_runtime',lambda _:None)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda:0)
    monkeypatch.setattr(train,'release_phase_allocator_cache',lambda *a,**k:{'label':k['label'],'applied':False})
    def forward(model,features,**kwargs):
        events.append(('forward',model.training))
        return model(**features),None,{'synthetic':True}
    monkeypatch.setattr(o.c,'future_cuda_forward',forward)
    def step(model,optimizer,packet,plan,counts,index,observer):
        model.train();optimizer.zero_grad(set_to_none=True);out,_,_=forward(model,packet['features'])
        loss=out['activity_logits'].mean()+out['side_logits'].mean();loss.backward();optimizer.step()
        optimizer.zero_grad(set_to_none=True);rng[0]+=1;counts['backward_calls']+=1;counts['optimizer_steps']+=1
        observer.reports.append({'logical_index':index});observer._pending=None
        return {'logical_step':index+1,'loss':float(loss.detach())}
    monkeypatch.setattr(o.c,'future_cuda_step',step)
    monkeypatch.setattr(objective,'native_future_state_loss',lambda **kw:{'count':len(kw['truth']['issue_ns'])*5,'loss':torch.tensor(0.)})
    class Profile:
        def __enter__(self):return self
        def __exit__(self,*_):return False
        def export_chrome_trace(self,p):Path(p).write_text('{}')
        def key_averages(self):return [SimpleNamespace(key='tiny',count=1,cpu_time_total=1.,self_cpu_time_total=1.,device_time_total=0.)]
    monkeypatch.setattr(torch.profiler,'profile',lambda **_:Profile())
    fresh=cold.outside_state(model);initial={'model_state_sha256':o.c.state_sha(model.state_dict()),'rng_sha256':o.c.state_sha({'rng':0})}
    plan={'limits':o.current_ta_performance_limits(),'physical_metadata':{'architecture':{}},'canonical_schedule':{},
        'recipe':{'optimizer':{'lr':.001}},'initial_reference':initial,'initial_state':binding('state.json'),
        'model_contract':model.research_objective,'parent_MAIN_plan':binding('parent.json'),'physical_input_identity':{},
        'initial_score':binding('initial_score.json'),'schedule':{},'power_w':200,'metadata':{'target_contract':{}},
        'execution':{'cuda_peak_reserved_bytes_max':12884901888}}
    # Actual INITIAL002 STATE.before contains model/RNG/optimizer metadata beyond
    # cold.outside_state's comparable fields. Preserve that superset in this fake.
    saved_initial={**fresh,'model_state_sha256':initial['model_state_sha256'],
        'RNG_sha256':initial['rng_sha256'],'optimizer_exists':False}
    original_read=o.read
    monkeypatch.setattr(o,'read',lambda b:{'before':saved_initial}if b==plan['initial_state']else original_read(b))
    root=tmp_path/'run';root.mkdir()
    live={'gpu':{'id':'tiny'},'library_versions':{'torch':'tiny'}}
    return SimpleNamespace(run=lambda:o.current_ta_performance_physical(plan,binding(),root,live),
        events=events,root=root,model=model,owner=owner,plan=plan,saved_initial=saved_initial)


def test_current_ta_lifecycle_has_exact_counts_and_no_CP_forwards(current_ta_lifecycle):
    f=current_ta_lifecycle
    assert {'model_state_sha256','RNG_sha256','optimizer_exists'}<=set(f.saved_initial)
    result=f.run()
    assert result['counts']==o.current_ta_performance_limits()
    assert len(result['checkpoint_IO_samples'])==17
    assert len([v for v in f.events if v[0]=='forward'])==16
    assert len(result['unprofiled_training'])==len(result['unprofiled_evaluation'])==6
    assert result['unprofiled_training'][-1]['rows']==22 and result['unprofiled_evaluation'][-1]['rows']==246
    assert result['technical_checkpoint_never_MAIN_initializer']is True and result['full_epoch_trained']is False
    assert json.loads((f.root/'STATE_INVARIANTS.json').read_text())['completed']is True
    assert f.model.training is True and all(p.grad is None for p in f.model.parameters())


@pytest.mark.parametrize('state_publication_fails',[False,True])
def test_current_ta_checkpoint_failure_preserves_actual_error_and_partial_evidence(current_ta_lifecycle,monkeypatch,state_publication_fails):
    f=current_ta_lifecycle
    monkeypatch.setattr(f.owner,'development_checkpoint',lambda *_:(_ for _ in()).throw(ValueError('ACTUAL_IO_FAILURE')))
    original=f.owner.development_publish
    if state_publication_fails:
        def publish(root,name,value):
            if name=='STATE_INVARIANTS.json':raise RuntimeError('SECONDARY_STATE_FAILURE')
            return original(root,name,value)
        monkeypatch.setattr(f.owner,'development_publish',publish)
    with pytest.raises(ValueError,match='ACTUAL_IO_FAILURE'):f.run()
    assert not any(e[0]=='forward'for e in f.events)
    if not state_publication_fails:
        state=json.loads((f.root/'STATE_INVARIANTS.json').read_text())
        assert state['completed']is False and state['optimizer_steps_completed']==0


def test_current_ta_dispatch_rejects_equals_form_and_mixed_legacy_before_guard(monkeypatch):
    monkeypatch.setattr('sys.argv',['owner',o.CTP_FLAG+'='+'a'*64])
    with pytest.raises(ValueError,match='EXACT_CLI'):o.current_ta_performance_dispatch()


@pytest.mark.parametrize('fault',['binding','normalization','model'])
def test_current_ta_actual_bound_identity_is_recomputed_without_model_or_payload(monkeypatch,fault):
    from gx1.contracts import market_state_ta_integrated_model_v1 as model_owner
    bound={'contract_sha256':'binding','input_normalization_sha256':'normalization','execution_profile':{'name':'TA'}}
    norm={'contract_sha256':'normalization','execution_profile':bound['execution_profile']}
    physical={'input_binding_ref':binding('input.json'),'normalization':binding('norm.json'),
        'prior':binding('prior.json'),'input_binding':copy.deepcopy(bound),'architecture':{},'target_contract':{}}
    model={'contract_sha256':'model'}
    parent={'physical_metadata':physical,'model_contract':model,'initial_reference':{'model_contract_sha256':'model'}}
    values={physical['input_binding_ref']['path']:bound,physical['normalization']['path']:norm,physical['prior']['path']:{}}
    monkeypatch.setattr(o,'read',lambda b:values[b['path']])
    calls=[]
    def recompute(actual,**kwargs):
        calls.append((actual,kwargs));return model
    monkeypatch.setattr(model_owner,'native_future_state_model_contract',recompute)
    assert o.current_ta_performance_input_identity(parent)==model
    assert calls[0][1]['training_objective']=='M5_side_mean'and calls[0][1]['backbone_gradient_policy']is None
    if fault=='binding':physical['input_binding']={'wrong':True}
    elif fault=='normalization':norm['contract_sha256']='changed'
    else:parent['model_contract']={'contract_sha256':'changed'}
    with pytest.raises(ValueError,match='IDENTITY'):o.current_ta_performance_input_identity(parent)


def test_current_ta_protocol004_requires_the_fixed_global_wrapper_in_source_qualification(monkeypatch):
    assert o.CTP_E.name=='GX1_NATIVE_TA_PERFORMANCE_QUALIFICATION_20261129_004'
    assert o.CTP_PROTOCOL['sha256']=='049146f8bb16ac0d765643b47145d11ae65ff3a610f08be4546e958af68e4f07'
    original={'gx1/contracts/model.py':'a'*64}
    protocol={'parent_MAIN_plan':binding('parent.json'),'parent_source_owners':original}
    parent={'source_owners':original}
    owners={**original,**dict.fromkeys(('gx1/contracts/local_power_benchmark_v1.py','scripts/windows/GX1-PowerBenchmarkScope.ps1',
        'scripts/windows/GX1-GpuPowerAndIdleGuard.ps1','tests/test_local_power_benchmark_scope.py',
        'tests/test_native_ta_performance_execution_guard_v1.py'),'b'*64)}
    q={'status':'PASS_SOURCE_ONLY','protocol':o.CTP_PROTOCOL,'parent_MAIN_plan':protocol['parent_MAIN_plan'],
        'permitted_parent_changes':list(o.CTP_CHANGED),'focused_tests':{'passed':1,'failed':0,'exit_code':0},
        'source_owners':owners}
    qref={'path':str(o.CTP_E/'SOURCE_QUALIFICATION.json'),'sha256':'c'*64}
    monkeypatch.setattr(o,'current_ta_performance_protocol',lambda:protocol)
    monkeypatch.setattr(o,'read',lambda r:parent if r==protocol['parent_MAIN_plan']else q)
    monkeypatch.setattr(o.c,'ref',lambda *_:pytest.fail('source IO before required wrapper refusal'))
    with pytest.raises(ValueError,match='POWER_SOURCE_DEPENDENCIES'):o.current_ta_performance_metadata(qref)
# END GX1 CURRENT TA PERFORMANCE TESTS 20261129 001
