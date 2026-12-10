"""CPU metadata/tiny tensor/stub INITIAL guards; no native factory or payload."""
import contextlib,copy,hashlib,json,types,unittest
from pathlib import Path
from unittest.mock import patch,Mock
import numpy as np
import torch
from gx1.audit import native_m5_first_hit_opportunity_study_v1 as worker
from gx1.audit import native_m5_full_direction_study_v1 as old
from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as targets
from gx1.models import native_m5_first_hit_opportunity_v1 as first_hit
R=Path('/home/andre2/src/GX1_CURRENT')
E=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
def ref(path):return {'path':str(path),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}
def fake_ref(path):return {'path':str(path),'sha256':'1'*64}
def sealed(value):return {**value,'contract_sha256':hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
def tiny(n=4):
    h=2;event=np.zeros((n,2),np.int16);event[0]=[1,2];event[1]=[2,1];end=np.full((n,2),2,np.int16);end[:2]=event[:2];end[3]=[0,1]
    if n>4:end[-2:]=0
    marks=np.full((n,2,2),np.nan,np.float64);marks[event>0]=[1.,2.]
    target={'issue_ns':1609715100000000000+np.arange(n,dtype=np.int64)*300000000000,'source_rows':100+10*np.arange(n,dtype=np.int64),
        'risk_end_lead':end,'event_lead':event,'first_observed_positive_lead':event.copy(),'risk_mark_atr':marks,
        'risk_mark_available_ns':np.full((n,2),-1,np.int64),'risk_prefix_available_ns':np.full((n,2),-1,np.int64),'censor_code':np.full((n,2),2,np.int8)}
    opened=np.ones((n,h),bool);lead=np.arange(1,h+1)[None,:,None];exposure=(lead<=end[:,None,:]).sum(axis=0);events=np.stack([(event==j+1).sum(axis=0)for j in range(h)])
    probability=events/exposure;means=np.broadcast_to([1.,2.],(h,2,2)).copy();rms=np.broadcast_to([1.,2.],(2,2)).copy()
    stats=sealed({'status':'QUALIFIED','rows':n,'nominal_batch_rows':96,'global_trajectory_denominator':2*n,'horizon_minutes':[5,10],
        'side_order':['UP','DOWN'],'mark_order':['lower','upper'],'hazard_exposure_counts':exposure.tolist(),'event_counts':events.tolist(),
        'hazard_probability_float64':probability.tolist(),'mark_mean_atr_float64':means.tolist(),'global_mark_rms_atr_float64':rms.tolist()})
    return target,opened,stats
class Stub(torch.nn.Module):
    def __init__(self,stats):
        super().__init__();self.weight=torch.nn.Parameter(torch.zeros(()));self.child=torch.nn.Dropout(.1)
        p=np.asarray(stats['hazard_probability_float64']);latent=np.stack((np.log(p/(1-p)),np.ones_like(p),np.ones_like(p)),axis=-1)
        self.register_buffer('first_hit_initial_latent_bias',torch.as_tensor(latent,dtype=torch.float32));self.register_buffer('first_hit_initial_mark_mean_atr',torch.tensor(stats['mark_mean_atr_float64'],dtype=torch.float32))
        self.research_objective={'horizon_minutes':stats['horizon_minutes']};self.child.eval()
    def forward(self,**features):
        n=len(next(iter(features.values())));z=self.first_hit_initial_latent_bias[...,0][None].expand(n,-1,-1);marks=self.first_hit_initial_mark_mean_atr[None].expand(n,-1,-1,-1)
        return {worker.LOGIT_KEY:z,worker.MARK_KEY:marks,worker.VALID_KEY:torch.ones_like(z,dtype=torch.bool)}
    def trainable_named_parameters(self):return list(self.named_parameters())
def state(model):
    h=hashlib.sha256()
    for key,value in model.state_dict().items():h.update(key.encode());h.update(value.cpu().numpy().tobytes())
    return {'state':h.hexdigest(),'full_RNG':hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),'modes':{k:m.training for k,m in model.named_modules()},'grad_none':all(p.grad is None for p in model.parameters())}
def out(logits,marks):return {worker.LOGIT_KEY:logits,worker.MARK_KEY:marks,worker.VALID_KEY:torch.ones_like(logits,dtype=torch.bool)}
def metadata():
    scope=worker.base.read(worker.SCOPE);reuse=scope['reuse'];historical=worker.base.read(reuse['historical_INITIAL_recipe_and_mechanics_only']);root=E/scope['proposed_fresh_name'];binding=fake_ref(E/(root.name+'_PLAN.json'))
    inputs={'scope_authorization':worker.SCOPE,'data_result':reuse['data_result'],'data_terminal':ref(Path(reuse['data_result']['path']).parent/'TERMINAL.json'),
        'data_qualification':reuse['data_outputs']['data_qualification'],'target_arrays':reuse['data_outputs']['first_hit_targets'],
        **{k:reuse['data_outputs'][k]for k in('target_certificate','task_contract','fit_statistics')},
        **{k:reuse[k]for k in('feature_snapshot','feature_archive','normalization','input_binding')},'recipe_reference':reuse['historical_INITIAL_recipe_and_mechanics_only']}
    docs={k:worker.base.read(v)for k,v in inputs.items()if Path(v['path']).suffix=='.json'}
    required={worker.SELF,'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py','gx1/contracts/native_m5_first_hit_opportunity_targets_v1.py','gx1/models/native_m5_first_hit_opportunity_v1.py','gx1/audit/native_m5_horizon_path_study_v1.py','gx1/audit/native_m5_full_direction_study_v1.py','gx1/audit/build_native_m5_ta_feature_cache_v1.py','gx1/contracts/immutable_event_authority_v1.py','gx1/contracts/native_m5_direction_io_firewall_v1.py','gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh'}|set(scope['frozen_sources'])
    owners={k:ref(R/k)['sha256']for k in required};spec=first_hit.contract(input_normalization=docs['normalization'],input_binding=docs['input_binding'],architecture=reuse['architecture'],task_contract=docs['task_contract'],target_certificate=docs['target_certificate'],fit_statistics=docs['fit_statistics'])
    plan={'schema_version':worker.SCHEMA,'name':root.name,'stage':root.name.lower(),'role':'initial','model_function':scope['proposed_kind_and_model_function'],'kind':scope['proposed_kind_and_model_function'],'profile':scope['proposed_profile'],'output_root':str(root),'inputs':inputs,'source_commit':worker.base.git('rev-parse','HEAD'),'source_owners':owners,'source_owner_count':len(owners),'operator':ref(R/worker.SELF),'source_qualification':fake_ref(E/'SYNTHETIC_INITIAL_SOURCE_Q.json'),'execution':scope['future_INITIAL_envelope'],'limits':scope['future_INITIAL_limits'],'output_names':sorted(scope['future_INITIAL_outputs']),'max_invocations':1,'recipe':reuse['recipe'],'architecture':reuse['architecture'],
        'metadata':{'model_contract':spec,'runtime':{'synthetic':True},'batch_support':docs['fit_statistics']['batch_support']},'existing_input_physical_backup':{**historical['existing_input_physical_backup'],'first_hit_DATA_FINAL':reuse['data_preservation']['FINAL']},**{k:False for k in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized','TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority')}}
    plan['physical_io']=worker.execution.physical_io(plan)
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','operator':plan['operator'],'source_commit':plan['source_commit'],'scope_authorization':worker.SCOPE,'source_owner_scopes':{worker.SCHEMA:owners}}
    node={'scope_authorization':worker.SCOPE,'source_preparation_authorized':True,'source_qualification':plan['source_qualification'],'jobs':{'initial':{'stage':plan['stage'],'plan':binding}}}
    gate={'status':'PREPARED_NOT_ADMITTED','plan':binding,'source_qualification':plan['source_qualification'],'execution_authorized':False,**{k:False for k in('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','relaunch_authorized','TEST_authorized')},'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':0}
    work={'multi_hour_path_alignment':{'first_hit_learning_task':{'initial_baseline':node}}};policy={**{k:False for k in worker.FLAGS},'current_work':{'direction_low_adverse_work':work},plan['stage']:gate}
    return scope,plan,binding,docs,q,policy
class FirstHitInitialWorkerTests(unittest.TestCase):
    def test_consumed_INITIAL_stale_source_rejected_before_payload_or_factory(self):
        scope,plan,binding,docs,q,policy=metadata();original=worker.base.read;pref=fake_ref(worker.base.POLICY);original_ref=worker.base.ref
        def read(v):
            if v==plan['source_qualification']:return q
            if v==pref:return policy
            return original(v)
        def git(*args):return 'work/gx1-current'if args==('branch','--show-current')else plan['source_commit']if args==('rev-parse','HEAD')else''
        with patch.object(worker.execution,'launch_facts',return_value={'output_root':plan['output_root']}),patch.object(worker.execution,'read_plan',return_value=plan),patch.object(worker.previous,'payload_guard',return_value={'physical_payload_opens':{}}),patch.object(worker.previous,'_physical_backups'),patch.object(worker.base,'git',side_effect=git),patch.object(worker.base,'read',side_effect=read),patch.object(worker.base,'ref',side_effect=lambda path:pref if Path(path)==worker.base.POLICY else original_ref(path)),patch('gx1.audit.qualify_native_m5_full_gc_direction_v1.collect_future_cuda_runtime_metadata',return_value=plan['metadata']['runtime']),patch('gx1.audit.qualify_native_m5_full_gc_direction_v1.future_cuda_runtime_matches'),patch.object(first_hit,'build_model')as factory:
            with patch.object(old,'decode_npz')as decode:
                with self.assertRaisesRegex(ValueError,'FROZEN_REUSED_OWNERS'):worker.inspect(Path(binding['path']),binding['sha256'],admitted=False)
                factory.assert_not_called();decode.assert_not_called()
    def test_literal_role_existing_node_job_Q_and_zero_update_gate(self):
        _,plan,binding,_,q,policy=metadata()
        with patch.object(worker.base,'read',return_value=q),patch.object(worker.previous,'_physical_backups'):
            worker.validate_gate(policy,plan,binding,admitted=False)
            gate=policy[plan['stage']];gate.update(status='ADMITTED_ONE_USE',execution_authorized=True,remaining_invocations=1,SOURCE_backup_verified=True,SOURCE_backup={});work=policy['current_work']['direction_low_adverse_work'];work.update(active_stage=plan['stage'],active_plan=binding,prepared_plan=None);worker.validate_gate(policy,plan,binding,admitted=True)
            for key,value in(('role','warm'),('source_commit','0'*40)):
                bad=copy.deepcopy(plan);bad[key]=value
                with self.assertRaises(ValueError):worker.validate_gate(policy,bad,binding,admitted=True)
            gate['training_authorized']=True
            with self.assertRaises(ValueError):worker.validate_gate(policy,plan,binding,admitted=True)
    def test_batch_support_preserves_closed_slots_unknown_and_partial_tail(self):
        target,opened,_=tiny(98);opened[2,1]=False;packet=worker.batch_support(target,opened)
        self.assertEqual((packet['batches'],packet['tail_rows']),(2,2));self.assertEqual(packet['any_risk_by_batch'],[True,False]);self.assertEqual(packet['risk_cells_by_batch'][1],0);self.assertEqual(packet['exact_events_by_batch'],[4,0])
        before=target['risk_end_lead'].copy();worker.batch_support(target,opened);np.testing.assert_array_equal(target['risk_end_lead'],before)
    def test_context_compact_nine_once_and_distinct_provider_source_axis(self):
        target,opened,stats=tiny();stats=copy.deepcopy(stats);stats['batch_support']=worker.batch_support(target,opened);binding={'genuine':True};provider=types.SimpleNamespace(issue_ns=target['issue_ns'].copy(),source_row=target['source_rows'].copy(),input_ready=np.ones(4,bool),input_binding=lambda norm:binding)
        plan={'inputs':{'feature_snapshot':{},'target_arrays':{}},'metadata':{'batch_support':stats['batch_support']}};docs={'target_certificate':{'array_headers':{}},'task_contract':{'horizon_minutes':[5,10]},'normalization':{},'input_binding':binding,'fit_statistics':stats};counts=dict.fromkeys(('feature_archive_decodes','feature_arrays_decoded','context_loads','target_archive_decodes','target_arrays_decoded'),0)
        with patch('gx1.audit.build_native_m5_ta_feature_cache_v1.load_snapshot',return_value=provider),patch.object(old,'decode_npz',return_value=target),patch.object(targets,'validate_arrays',return_value=4)as validate,patch.object(targets,'declared_open_mask',return_value=opened):
            ctx=worker._context(plan,docs,counts);validate.assert_called_once();self.assertEqual(counts['target_arrays_decoded'],9);self.assertTrue(all(not a.flags.writeable for a in ctx['target'].values()));self.assertEqual(set(ctx['target']),set(targets.TARGET_KEYS));provider.source_row=np.arange(4)
            with self.assertRaisesRegex(ValueError,'PROVIDER_COMPACT_JOIN'):worker._context(plan,docs,dict.fromkeys(counts,0))
    def test_three_output_forward_shapes_and_no_future_label_arguments(self):
        target,opened,stats=tiny();model=Stub(stats);gathers=[];keys={'k'+str(i)for i in range(9)}
        def gather(rows,max_rows):gathers.append(rows.copy());return {k:np.zeros((len(rows),1),np.float32)for k in keys}
        ctx={'provider':types.SimpleNamespace(gather=gather),'target':target,'input_binding':{}};counts={'provider_packet_gathers':0,'NN_forwards':0,'forward_rows':0}
        with patch('gx1.contracts.market_state_ta_integrated_model_v1._native_bar_feature_keys',return_value=keys),patch('gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer.model_finite_check_scope',return_value=contextlib.nullcontext()):
            packet=worker._forward(model,ctx,np.arange(4),counts);self.assertEqual(packet[worker.MARK_KEY].shape,(4,2,2,2));np.testing.assert_array_equal(gathers[0],target['source_rows']);self.assertEqual(counts['forward_rows'],4)
            original=model.forward
            def broken(**features):
                value=original(**features);value[worker.VALID_KEY]=torch.zeros_like(value[worker.VALID_KEY]);return value
            with patch.object(model,'forward',side_effect=broken):
                with self.assertRaisesRegex(ValueError,'RAW_FORWARD'):worker._forward(model,ctx,np.arange(4),counts)
    def test_component_sums_closed_form_own_2N_and_UNKNOWN(self):
        target,opened,stats=tiny();packet=out(torch.zeros(4,2,2),torch.tensor([0.,1.]).expand(4,2,2,2));total=worker._score_accumulator(2)
        part=worker._components(packet,target,np.arange(4),stats,opened);worker._add_components(total,part);report=worker._score_report(total,target,stats);model=report['references']['model_F32'];self.assertAlmostEqual(model['numerator'],11*math_log_two()+2.5,places=12);self.assertAlmostEqual(model['objective'],(11*math_log_two()+2.5)/8,places=12);self.assertEqual(model['raw_mark_squared_sums'],[[2.,2.],[2.,2.]]);self.assertEqual(report['references']['frozen_TRAIN_F64_constant']['raw_mark_squared_sums'],[[0.,0.],[0.,0.]])
        partition=worker._score_accumulator(2)
        for take in(np.arange(3),np.array([3])):worker._add_components(partition,worker._components({k:v[take]for k,v in packet.items()},target,take,stats,opened))
        self.assertAlmostEqual(worker._score_report(partition,target,stats)['references']['model_F32']['objective'],model['objective'],places=12);self.assertTrue(np.isnan(target['risk_mark_atr'][2:]).all())
    def test_all_null_loss_and_closed_event_rejected(self):
        target,opened,stats=tiny();target['risk_end_lead']=np.zeros((4,2),np.int16);target['event_lead']=np.zeros((4,2),np.int16);target['risk_mark_atr']=np.full((4,2,2),np.nan);packet=out(torch.zeros(4,2,2),torch.ones(4,2,2,2));part=worker._components(packet,target,np.arange(4),stats,opened);self.assertIsNone(part['loss']);self.assertTrue(part['all_null_batch']);self.assertEqual(int(part['hazard_exposure_counts'].sum()),0)
        target,opened,stats=tiny();opened[0,0]=False
        with self.assertRaisesRegex(ValueError,'EVENT_REQUIRES_OPEN'):worker._components(packet,target,np.arange(4),stats,opened)
    def test_B96_readout_tail_factory_parity_state_modes_and_finite_five(self):
        target,opened,stats=tiny(98);model=Stub(stats);ctx={'target':target,'declared_open':opened,'statistics':stats,'rows':98};counts={k:0 for k in worker.execution.role_limits()};visits=[];published={};before=state(model)
        def forward(model,ctx,take,counts):visits.append(take.copy());counts['NN_forwards']+=1;counts['provider_packet_gathers']+=1;counts['forward_rows']+=len(take);return model(dummy=torch.zeros(len(take),1))
        def publish(root,name,prediction):published.update(prediction);return {'arrays':fake_ref(root/name),'array_headers':{}}
        with patch.object(worker,'_forward',side_effect=forward),patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={'frozen':'same'}),patch.object(old,'_publish_qualification_npz',side_effect=publish):
            report=worker._readout(model,ctx,counts,Path('/synthetic'));self.assertEqual([len(v)for v in visits],[96,2]);self.assertEqual(state(model),before);self.assertEqual(counts['NN_forwards'],2);self.assertEqual(report['metrics']['evaluation_all_null_batches'],1);self.assertEqual(set(published),{'issue_ns','source_rows',worker.LOGIT_KEY,worker.MARK_KEY,worker.VALID_KEY});self.assertTrue(all(np.isfinite(v).all()for v in published.values()));np.testing.assert_array_equal(published['source_rows'],target['source_rows'])
    def test_readout_wrong_factory_output_rejected_and_modes_restored(self):
        target,opened,stats=tiny();model=Stub(stats);before=state(model);ctx={'target':target,'declared_open':opened,'statistics':stats,'rows':4}
        packet=model(dummy=torch.zeros(4,1));packet[worker.LOGIT_KEY]=packet[worker.LOGIT_KEY]+.01
        with patch.object(worker,'_forward',return_value=packet),patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={}),patch.object(old,'_publish_qualification_npz')as publish:
            with self.assertRaisesRegex(ValueError,'DEVICE_F32_FACTORY'):worker._readout(model,ctx,{k:0 for k in worker.execution.role_limits()},Path('/synthetic'))
            self.assertEqual(state(model),before);publish.assert_not_called()
    def test_stub_fresh_factory_capsule_restore_no_optimizer_or_old_weights(self):
        target,opened,stats=tiny();model=Stub(stats);ctx={'target':target,'declared_open':opened,'statistics':stats,'rows':4,'normalization':{},'input_binding':{}};plan={'role':'initial','architecture':{},'metadata':{'model_contract':model.research_objective}};docs={'task_contract':{},'target_certificate':{},'fit_statistics':{}};counts={k:0 for k in worker.execution.role_limits()};saved={}
        def publish(path,value):saved['capsule']=value;return fake_ref(path)
        with patch.object(worker,'_context',return_value=ctx),patch('gx1.audit.qualify_native_m5_full_gc_direction_v1.future_cuda_seed_and_runtime',return_value={}),patch.object(first_hit,'build_model',return_value=model)as factory,patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={}),patch.object(worker,'_readout',return_value={}),patch('gx1.audit.qualify_native_m5_full_gc_direction_v1.training_rng',return_value={'CPU':torch.get_rng_state()}),patch('gx1.audit.qualify_native_m5_full_gc_direction_v1.publish_checkpoint',side_effect=publish),patch.object(torch,'load',side_effect=lambda *a,**kw:saved['capsule']):
            report=worker.execute(plan,fake_ref('/synthetic/PLAN.json'),Path('/synthetic'),docs,counts);self.assertFalse(report['old_weights_loaded']);self.assertFalse(report['training_performed']);self.assertIsNone(saved['capsule']['optimizer_state']);self.assertEqual(saved['capsule']['optimizer_updates'],0);self.assertEqual(saved['capsule']['authority'],'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER');self.assertEqual(counts['model_restores'],1);self.assertEqual(counts['optimizer_constructions'],0);self.assertEqual(counts['NN_forwards'],0);factory.assert_called_once()
            bad={**plan,'role':'warm'}
            with self.assertRaisesRegex(ValueError,'NO_TRAINING_ROLE'):worker.execute(bad,{},Path('/synthetic'),docs,counts)
    def test_preflight_returns_before_claim_context_factory_or_directory(self):
        plan={'role':'initial'};bound={'plan_value':plan,'output_root':'/synthetic/must_not_exist','plan':fake_ref('/synthetic/PLAN.json')}
        with patch.object(worker,'_FIREWALL',{'denied_attempts':0}),patch.object(worker,'inspect',return_value=bound),patch.object(worker.execution,'require_execution',return_value={}),patch.object(worker,'execute')as execute,patch.object(worker.base,'publish_json')as publish,patch.object(Path,'mkdir')as mkdir:
            report=worker.run(Path('/synthetic/PLAN.json'),'1'*64,preflight=True);self.assertEqual(report['status'],'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL');execute.assert_not_called();publish.assert_not_called();mkdir.assert_not_called()
def math_log_two():return float(np.log(2.))

# Training-only qualification: CPU toy tensors/AdamW/in-memory checkpoints, never native data/model.
import ast
from gx1.audit import native_future_state_training_v1 as train
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core

def training_metadata(role='warm'):
    _,plan,_,_,_,_=metadata();scope=worker.base.read(worker.TRAINING_SCOPE);initial_plan=worker.base.read(scope['own_INITIAL']['plan'])
    plan.update(schema_version=worker.TRAINING_SCHEMA,role=role,name=worker.TRAINING_NAMES[role],stage=worker.TRAINING_NAMES[role].lower(),
        profile=scope['proposed_profile'],output_root=str(E/worker.TRAINING_NAMES[role]),recipe=scope['recipe'],architecture=scope['architecture'],
        training_authorized=True,scientific_fit_authorized=role=='scientific',bounded_optimizer_updates_authorized=role in('warm','cold'))
    plan['inputs'].update(scope_authorization=worker.TRAINING_SCOPE,recipe_reference=scope['own_INITIAL']['plan'],initial_result=scope['own_INITIAL']['result'],initial_terminal=scope['own_INITIAL']['terminal'])
    docs={k:worker.base.read(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'}
    for key in set(scope['immutable_math_owners'])|{'gx1/audit/native_future_state_training_v1.py','gx1/audit/qualify_native_m5_full_gc_direction_v1.py'}:plan['source_owners'][key]=ref(R/key)['sha256']
    plan['source_owner_count']=len(plan['source_owners']);plan['operator']=ref(R/worker.SELF);plan['source_qualification']=fake_ref(E/'SYNTHETIC_TRAINING_Q.json')
    support=plan['metadata']['batch_support'];plan['limits']=worker.execution.training_role_limits(role,plan['recipe'],support['any_risk_by_batch']);plan['output_names']=worker.execution.training_output_names(role,plan['recipe']);plan['execution']=worker.execution.training_execution_profile(role)
    plan['existing_input_physical_backup']={**initial_plan['existing_input_physical_backup'],'own_INITIAL_FINAL':scope['own_INITIAL']['physical_preservation']['FINAL']}
    if role=='cold':
        for key in('restore_plan','restore_result','restore_terminal','restore_receipt','reference_receipt'):plan['inputs'][key]=fake_ref(E/(key+'.json'))
        plan['inputs']['restore_checkpoint']=fake_ref(E/'CURSOR001.pt')
    elif role=='scientific':
        for key in worker.TRAINING_SCI_INPUTS:plan['inputs'][key]=fake_ref(E/(key+'.json'))
    plan['physical_io']=worker.execution.training_physical_io(plan);binding=fake_ref(E/(plan['name']+'_PLAN.json'))
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','operator':plan['operator'],'source_commit':plan['source_commit'],'scope_authorization':worker.TRAINING_SCOPE,'source_owner_scopes':{worker.TRAINING_SCHEMA:plan['source_owners']}}
    node={'scope_authorization':worker.TRAINING_SCOPE,'source_preparation_authorized':True,'source_qualification':plan['source_qualification'],'jobs':{role:{'stage':plan['stage'],'plan':binding}}}
    gate={'status':'PREPARED_NOT_ADMITTED','plan':binding,'source_qualification':plan['source_qualification'],'execution_authorized':False,'training_authorized':False,'bounded_optimizer_updates_authorized':False,'scientific_fit_authorized':False,'TEST_authorized':False,'relaunch_authorized':False,'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':0}
    work={'multi_hour_path_alignment':{'first_hit_learning_task':{'training_campaign':node}}};policy={**{k:False for k in worker.FLAGS},'current_work':{'direction_low_adverse_work':work},plan['stage']:gate}
    return scope,plan,binding,docs,q,policy

class TrainingToy(torch.nn.Module):
    def __init__(self,stats):
        super().__init__();self.backbone=torch.nn.Module();self.backbone.encoder=torch.nn.Linear(1,2);h=len(stats['horizon_minutes']);self.readout=torch.nn.Linear(2,h*2*3);self.research_objective={'horizon_minutes':stats['horizon_minutes']}
        p=np.asarray(stats['hazard_probability_float64']);bias=np.stack((np.log(p/(1-p)),np.ones_like(p),np.zeros_like(p)),axis=-1)
        with torch.no_grad():self.readout.weight.zero_();self.readout.bias.copy_(torch.as_tensor(bias.reshape(-1),dtype=torch.float32))
    def forward(self,x):
        raw=self.readout(self.backbone.encoder(x)).reshape(len(x),len(self.research_objective['horizon_minutes']),2,3);z,marks=first_hit.decode_latents(raw)
        return out(z,marks)
    def trainable_named_parameters(self):return list(self.named_parameters())
    def trainable_parameters(self):return list(self.parameters())

def toy_context(n=4):
    target,opened,stats=tiny(n);return {'target':target,'declared_open':opened,'statistics':stats,'rows':n,'x':torch.arange(1,n+1,dtype=torch.float32)[:,None]/10}
def toy_forward(model,ctx,take,counts):
    counts['NN_forwards']+=1;counts['provider_packet_gathers']+=1;counts['forward_rows']+=len(take);return model(ctx['x'][take])
def toy_optimizer(model):return torch.optim.AdamW(model.trainable_parameters(),**worker.base.read(worker.TRAINING_SCOPE)['recipe']['optimizer'])
def training_counts():return {key:0 for key in worker.execution.role_limits()}

def technical_chain(plan,docs):
    docs=copy.deepcopy(docs);factory=docs['initial_result']['factory'];spec=plan['metadata']['model_contract'];support=plan['metadata']['batch_support'];proof={k:'2'*64 for k in('trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores')}
    trajectory={'schema_version':worker.TRAINING_SCHEMA+'_trajectory','model_function':worker.execution.MODEL_FUNCTION,'model_contract':spec,'recipe':plan['recipe'],'source_owners':plan['source_owners'],
        'data_refs':{k:plan['inputs'][k]for k in('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics')},'TRAIN_issue_ns_sha256':docs['task_contract']['issue_ns_sha256'],'TRAIN_source_rows_sha256':docs['task_contract']['source_rows_sha256'],'optimizer_parameter_names':factory['optimizer_parameter_names'],'schedule':worker._training_schedule({**plan,'role':'warm'})}
    receipts=[]
    for key,cursor,parent in(('warm_restore_receipt',1,{'pid':1}),('warm_reference_receipt',2,{'pid':1}),('cold_replay_receipt',2,{'pid':2})):
        checkpoint=fake_ref(E/(key+'.pt'));receipt={'plan':plan['inputs']['warm_plan'],'checkpoint':checkpoint,'proof':copy.deepcopy(proof),'cursor':cursor,'cursor_semantics':'selected_qualification_batch_count_not_scientific_TRAIN_prefix','selected_canonical_batches':[0,3693],'outside':factory['outside'],'parent_process':parent};docs[key]=receipt;receipts.append(receipt)
    for role in('warm','cold'):
        prior=copy.deepcopy(plan);prior.update(role=role,name=worker.TRAINING_NAMES[role],limits=worker.execution.training_role_limits(role,plan['recipe'],support['any_risk_by_batch']));prior['inputs']={k:plan['inputs'][k]for k in worker.TRAINING_CORE_INPUTS}
        if role=='cold':prior['inputs'].update({k:plan['inputs'][v]for k,v in(('restore_plan','warm_plan'),('restore_result','warm_result'),('restore_terminal','warm_terminal'),('restore_receipt','warm_restore_receipt'),('reference_receipt','warm_reference_receipt'))});prior['inputs']['restore_checkpoint']=receipts[0]['checkpoint']
        docs[role+'_plan']=prior;result={'schema_version':worker.TRAINING_SCHEMA+'_result','role':role,'plan':plan['inputs'][role+'_plan'],'claim':fake_ref(E/(role+'_CLAIM.json')),'complete':True,'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,'test_data_used':False,'SCORE_rows':0,'factory':factory,'old_weights_loaded':False,'trajectory':trajectory,'counts':prior['limits'],'payload_guard':{'denied_attempts':0},'direction_io_firewall':{'denied_attempts':0}}
        slots={'CURSOR001':('warm_restore_receipt',receipts[0]),'REFERENCE_CURSOR002':('warm_reference_receipt',receipts[1])}if role=='warm'else{'REPLAYED_CURSOR002':('cold_replay_receipt',receipts[2])}
        result['checkpoints']={name:{'receipt':plan['inputs'][key],'checkpoint':receipt['checkpoint'],'receipt_document':receipt}for name,(key,receipt)in slots.items()}
        if role=='warm':result['gradient_contact']={'probe_has_risk':True,'all_direct_gradients_finite':True,'outside_support_direct_gradients_zero':True,'readout_weight_gradient_norm2':np.zeros((48,2,3)).tolist(),'hazard_exposure_counts':np.ones((48,2),int).tolist(),'event_counts':np.zeros((48,2),int).tolist(),'parameter_gradient_witness':{'encoder_data_gradient_L2':1.}}
        else:result.update(restored_full10_proof=proof,cold_parity={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True})
        docs[role+'_result']=result;docs[role+'_terminal']={'status':'COMPLETE','exit_code':0,'source_unchanged':True,'test_data_used':False,'plan':result['plan'],'result':plan['inputs'][role+'_result'],'claim':result['claim']}
    return docs

class TrainingWorkerTests(unittest.TestCase):
    def test_authenticated_producer_legacy_bodies_and_single_final_entrypoint_stub(self):
        import subprocess
        producer='b13f01ac0'
        historical=subprocess.check_output(['git','show',producer+':'+worker.SELF],cwd=R,text=True)
        prefix=historical.split('\n# BEGIN exact first-hit training extension;')[0]
        self.assertEqual(hashlib.sha256((prefix+"if __name__=='__main__':main()\n").encode()).hexdigest(),'7791d6d8a166a317ea27f7cffbd5259221aaa76fcc125a53d8761f290de4f709')
        historical_tests=subprocess.check_output(['git','show',producer+':tests/test_native_m5_first_hit_opportunity_study_v1.py'],cwd=R,text=True)
        self.assertEqual(hashlib.sha256(historical_tests.split('\n# Training-only qualification:')[0].encode()).hexdigest(),'5a221947c6d76d42554f30cc560ec7425b9195fb798d03289df4d3fa5f6f50b2')
        source=(R/worker.SELF).read_text();tree=ast.parse(source);oldtree=ast.parse(historical)
        current={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
        previous={n.name:n for n in oldtree.body if isinstance(n,ast.FunctionDef)}
        # Remove only the explicit early candidate dispatch; retained legacy bodies must match producer AST.
        for name in('_forward','_readout','_training_readout','_training_gradient_probe'):
            node=copy.deepcopy(current[name]);guards=[n for n in node.body if isinstance(n,ast.If)and any(
                isinstance(x,ast.Name)and x.id=='_first_side_model'or isinstance(x,ast.Constant)and x.value=='first_side'
                for x in ast.walk(n.test))]
            self.assertEqual(len(guards),1);node.body.remove(guards[0])
            joint=[n for n in node.body if isinstance(n,ast.If)and any(
                isinstance(x,ast.Name)and x.id=='_joint_model'or isinstance(x,ast.Constant)and x.value=='joint'
                for x in ast.walk(n.test))]
            self.assertEqual(len(joint),int(name in('_forward','_readout','_training_gradient_probe')))
            for branch in joint:node.body.remove(branch)
            self.assertEqual(ast.dump(node,include_attributes=False),ast.dump(previous[name],include_attributes=False),name)
        guards=[n for n in tree.body if isinstance(n,ast.If)and any(isinstance(x,ast.Call)and isinstance(x.func,ast.Name)and x.func.id=='main'for x in ast.walk(n))]
        self.assertEqual(len(guards),1);self.assertGreater(guards[0].lineno,max(n.lineno for n in tree.body if isinstance(n,ast.FunctionDef)))
        calls=[];exec(compile(ast.Module(body=guards,type_ignores=[]),'<entrypoint-stub>','exec'),{'__name__':'__main__','main':lambda:calls.append(1)});self.assertEqual(calls,[1])
    def test_INITIAL_dispatch_still_delegates_without_training_authority(self):
        with patch.object(worker,'_initial_execute',return_value='INITIAL')as method:self.assertEqual(worker.execute({'schema_version':worker.SCHEMA},{},Path('/synthetic'),{},{}),'INITIAL');method.assert_called_once()
        with patch.object(worker,'_initial_run',return_value='INITIAL')as method:self.assertEqual(worker.run(Path('/synthetic/INITIAL_PLAN.json'),'1'*64,preflight=True),'INITIAL');method.assert_called_once()
    def test_consumed_WARM_stale_math_source_rejected_before_payload_or_factory(self):
        _,plan,binding,docs,q,policy=training_metadata();original=worker.base.read;original_ref=worker.base.ref;pref=fake_ref(worker.base.POLICY)
        def read(v):return q if v==plan['source_qualification']else policy if v==pref else original(v)
        def git(*args):return 'work/gx1-current'if args==('branch','--show-current')else plan['source_commit']if args==('rev-parse','HEAD')else''
        with patch.object(worker.execution,'training_launch_facts',return_value={'output_root':plan['output_root']}),patch.object(worker.execution,'read_plan',return_value=plan),patch.object(worker.previous,'payload_guard',return_value={'physical_payload_opens':{}}),patch.object(worker.previous,'_physical_backups'),patch.object(worker.base,'git',side_effect=git),patch.object(worker.base,'read',side_effect=read),patch.object(worker.base,'ref',side_effect=lambda p:pref if Path(p)==worker.base.POLICY else original_ref(p)),patch.object(core,'collect_future_cuda_runtime_metadata',return_value=plan['metadata']['runtime']),patch.object(core,'future_cuda_runtime_matches'),patch.object(first_hit,'build_model')as factory:
            with patch.object(old,'decode_npz')as decode:
                with self.assertRaisesRegex(ValueError,'TRAINING_SCOPE_IDENTITY_IMMUTABLE_MATH'):worker._inspect_training(Path(binding['path']),binding['sha256'],admitted=False)
                factory.assert_not_called();decode.assert_not_called()
    def test_training_scope_role_gate_and_declared_chronological_schedule(self):
        _,plan,binding,_,q,policy=training_metadata()
        with patch.object(worker.base,'read',return_value=q),patch.object(worker.previous,'_physical_backups'):
            worker._training_gate(policy,plan,binding,admitted=False);gate=policy[plan['stage']];gate.update(status='ADMITTED_ONE_USE',execution_authorized=True,training_authorized=True,bounded_optimizer_updates_authorized=True,remaining_invocations=1,SOURCE_backup_verified=True,SOURCE_backup={});policy['training_enabled']=policy['native_training_enabled']=True;policy['current_work']['direction_low_adverse_work'].update(active_stage=plan['stage'],active_plan=binding,prepared_plan=None);worker._training_gate(policy,plan,binding,admitted=True)
            gate['scientific_fit_authorized']=True
            with self.assertRaises(ValueError):worker._training_gate(policy,plan,binding,admitted=True)
        schedule=worker._training_schedule(plan);self.assertEqual(schedule['qualification_batch_order'],[0,3693]);self.assertEqual(schedule['logical_batches'],2);science=worker._training_schedule({**plan,'role':'scientific'});self.assertEqual(science['qualification_batch_order'],[]);self.assertEqual(science['logical_batches'],3694)
    def test_training_step_supported_then_null_consumes_cursor_without_update(self):
        torch.manual_seed(7);ctx=toy_context();model=TrainingToy(ctx['statistics']);optimizer=toy_optimizer(model);counts=training_counts();worker.training_step(model,optimizer,ctx,np.arange(4),counts,logical=0,canonical=0,forward=toy_forward);self.assertEqual(counts['optimizer_updates'],1);self.assertTrue(all(p.grad is None for p in model.parameters()))
        before=core.state_sha(model.state_dict()),core.state_sha(optimizer.state_dict());null=copy.deepcopy(ctx);null['target']['risk_end_lead'][:]=0;null['target']['event_lead'][:]=0;null['target']['risk_mark_atr'][:]=np.nan
        packet=worker.training_step(model,optimizer,null,np.arange(4),counts,logical=1,canonical=1,forward=toy_forward);self.assertFalse(packet['optimizer_update_applied']);self.assertEqual(counts['logical_batches_consumed'],2);self.assertEqual(counts['optimizer_updates'],1);self.assertEqual(counts['all_null_batches'],1);self.assertEqual(before,(core.state_sha(model.state_dict()),core.state_sha(optimizer.state_dict())))
    def test_training_probe_tuple_decoded_masks_and_zero_gap_latent_allowed(self):
        torch.manual_seed(7);ctx=toy_context();model=TrainingToy(ctx['statistics']);optimizer=toy_optimizer(model);counts=training_counts()
        for j in range(2):worker.training_step(model,optimizer,ctx,np.arange(4),counts,logical=j,canonical=j,forward=toy_forward)
        before=state(model),core.state_sha(optimizer.state_dict());oldgrad=torch.autograd.grad
        with patch.object(worker,'_forward',side_effect=toy_forward),patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={}),patch.object(torch.autograd,'grad',wraps=oldgrad)as grad:report=worker._training_gradient_probe(model,optimizer,ctx,counts)
        self.assertEqual(grad.call_count,1);self.assertEqual(len(grad.call_args.args[1]),2);self.assertTrue(report['outside_support_direct_gradients_zero']);self.assertEqual(report['direct_coordinate_order'],['hazard_logit','decoded_lower','decoded_upper']);self.assertEqual(report['latent_coordinate_order'],['hazard_logit','lower_latent','gap_latent']);self.assertTrue((np.asarray(report['readout_weight_gradient_norm2'])[...,2]==0).all());self.assertGreater(np.asarray(report['nonzero_direct_gradient_counts'])[...,2].sum(),0);self.assertGreater(report['parameter_gradient_witness']['encoder_data_gradient_L2'],0);self.assertEqual(before,(state(model),core.state_sha(optimizer.state_dict())));self.assertEqual(counts['direct_loss_autograd_calls'],1);self.assertEqual(counts['backward_calls'],3)
    def test_training_null_probe_does_not_invent_autograd_or_contact(self):
        ctx=toy_context();ctx['target']['risk_end_lead'][:]=0;ctx['target']['event_lead'][:]=0;ctx['target']['risk_mark_atr'][:]=np.nan;model=TrainingToy(ctx['statistics']);optimizer=toy_optimizer(model);counts=training_counts()
        with patch.object(worker,'_forward',side_effect=toy_forward),patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={}):report=worker._training_gradient_probe(model,optimizer,ctx,counts)
        self.assertFalse(report['probe_has_risk']);self.assertEqual(report['parameter_gradient_witness']['encoder_data_gradient_L2'],0);self.assertEqual(counts['gradient_probe_calls'],1);self.assertEqual((counts['direct_loss_autograd_calls'],counts['backward_calls']),(0,0))
    def test_training_perH_mark_comparison_closes_and_uses_own_INITIAL_F32(self):
        target,opened,stats=tiny();initial_packet=Stub(stats)(dummy=torch.zeros(4,1));baseline_total=worker._score_accumulator(2);worker._add_components(baseline_total,worker._components(initial_packet,target,np.arange(4),stats,opened));initial={'factory':{'model_contract':{'factory_decoded_mark_mean_atr_float32':stats['mark_mean_atr_float64']}},'readout':{'metrics':worker._score_report(baseline_total,target,stats),'actual_device_raw_logits_and_marks_match_factory_exactly':True}}
        packet=out(torch.zeros(4,2,2),torch.tensor([0.,1.]).expand(4,2,2,2));total=worker._score_accumulator(2);worker._add_components(total,worker._components(packet,target,np.arange(4),stats,opened));diag={'model_F32':np.zeros((2,2,2)),'own_INITIAL_F32':np.zeros((2,2,2)),'event_counts':np.zeros((2,2),int)};worker._training_mark_diagnostics(packet,target,np.arange(4),np.asarray(stats['mark_mean_atr_float64']),diag)
        report=worker._training_score_comparison(worker._score_report(total,target,stats),initial,diag,stats,fake_ref('/synthetic/INITIAL_RESULT.json'));self.assertTrue(all(v['within_bound']for v in report['own_INITIAL_comparison']['global_mark_SSE_closures']));self.assertEqual(np.asarray(report['own_INITIAL_comparison']['per_horizon_mark_SSE']['model_F32']['raw_mark_squared_sums']).shape,(2,2,2));self.assertFalse(report['own_INITIAL_comparison']['scientific_gain_condition']);diag['model_F32'][0,0,0]+=1
        with self.assertRaisesRegex(ValueError,'GLOBAL_CLOSURE'):worker._training_score_comparison(worker._score_report(total,target,stats),initial,diag,stats,{})
    def test_training_final_readout_B96_tail_and_trained_outputs_not_factory(self):
        target,opened,stats=tiny(98);model=Stub(stats);ctx={'target':target,'declared_open':opened,'statistics':stats,'rows':98};initial_total=worker._score_accumulator(2)
        for left in range(0,98,96):take=np.arange(left,min(left+96,98));worker._add_components(initial_total,worker._components(model(dummy=torch.zeros(len(take),1)),target,take,stats,opened))
        initial={'factory':{'model_contract':{'factory_decoded_mark_mean_atr_float32':stats['mark_mean_atr_float64']}},'readout':{'metrics':worker._score_report(initial_total,target,stats),'actual_device_raw_logits_and_marks_match_factory_exactly':True}};visits=[];published={};counts=training_counts()
        def forward(model,ctx,take,counts):visits.append(take.copy());value=toy_forward_wrapper(model,len(take));value[worker.LOGIT_KEY]=value[worker.LOGIT_KEY]+.1;value[worker.MARK_KEY]=value[worker.MARK_KEY]+.25;return value
        def publish(root,name,prediction):published.update(name=name,arrays=prediction);return {'arrays':fake_ref(root/name),'array_headers':{}}
        with patch.object(worker,'_forward',side_effect=forward),patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={}),patch.object(old,'_publish_qualification_npz',side_effect=publish):report=worker._training_readout(model,ctx,counts,Path('/synthetic'),initial,{})
        self.assertEqual([len(v)for v in visits],[96,2]);self.assertEqual(published['name'],'TRAIN_FINAL.npz');self.assertFalse(report['factory_output_equality_required']);self.assertTrue(all(np.isfinite(v).all()for v in published['arrays'].values()));self.assertEqual(report['metrics']['references']['model_F32']['denominator'],196)
    def test_training_CPU_full10_restore_replays_same_next_step(self):
        torch.manual_seed(7);ctx=toy_context();model=TrainingToy(ctx['statistics']);optimizer=toy_optimizer(model);counts=training_counts();names=[n for n,_ in model.trainable_named_parameters()];schedule={'logical_batches':2,'batches_per_pass':2,'update_flags':[True,True]};trajectory={'schedule':schedule,'optimizer_parameter_names':names,'runtime_compatibility':{}};origin=fake_ref('/synthetic/WARM_PLAN.json')
        def rng():return {'torch_cpu':torch.get_rng_state(),'torch_cuda':[]}
        def restore(value):torch.set_rng_state(value['torch_cpu'])
        with patch.object(core,'training_rng',side_effect=rng),patch.object(core,'restore_training_rng',side_effect=restore),patch.object(train,'runtime_compatible',return_value={}):
            first=worker.training_step(model,optimizer,ctx,np.arange(2),counts,logical=0,canonical=0,forward=toy_forward);checkpoint=copy.deepcopy(train.make_checkpoint(model,optimizer,trajectory=trajectory,original_plan_ref=origin,lane='qualification',cursor=1,steps=[first],scores={},producer_runtime={},optimizer_parameter_names=names));proof=train.checkpoint_proof(checkpoint)
            second=worker.training_step(model,optimizer,ctx,np.arange(2,4),counts,logical=1,canonical=1,forward=toy_forward);reference=copy.deepcopy(train.make_checkpoint(model,optimizer,trajectory=trajectory,original_plan_ref=origin,lane='qualification',cursor=2,steps=[first,second],scores={},producer_runtime={},optimizer_parameter_names=names))
            fresh=TrainingToy(ctx['statistics']);fresh_optimizer=toy_optimizer(fresh)
            with self.assertRaises(ValueError):train.strict_restore(fresh,fresh_optimizer,checkpoint,trajectory=trajectory,original_plan_ref=fake_ref('/synthetic/WRONG.json'),expected_cursor=1,current_runtime={},expected_state_proof=proof,optimizer_parameter_names=names)
            train.strict_restore(fresh,fresh_optimizer,checkpoint,trajectory=trajectory,original_plan_ref=origin,expected_cursor=1,current_runtime={},expected_state_proof=proof,optimizer_parameter_names=names);replayed=worker.training_step(fresh,fresh_optimizer,ctx,np.arange(2,4),training_counts(),logical=1,canonical=1,forward=toy_forward);actual=train.make_checkpoint(fresh,fresh_optimizer,trajectory=trajectory,original_plan_ref=origin,lane='qualification',cursor=2,steps=[first,replayed],scores={},producer_runtime={},optimizer_parameter_names=names);self.assertEqual(train.checkpoint_proof(actual),train.checkpoint_proof(reference))
    def test_training_SCI_requires_own_chain_and_positive_aggregate_not_rows(self):
        _,plan,_,docs,_,_=training_metadata('scientific');docs=technical_chain(plan,docs);refs=worker._training_scientific_prerequisites(plan,docs,plan['metadata']['model_contract']);self.assertEqual(len(refs),12)
        bad=copy.deepcopy(docs);bad['warm_result']['gradient_contact']['parameter_gradient_witness']['encoder_data_gradient_L2']=0
        with self.assertRaisesRegex(ValueError,'POSITIVE_AGGREGATE'):worker._training_scientific_prerequisites(plan,bad,plan['metadata']['model_contract'])
        bad=copy.deepcopy(docs);bad['cold_replay_receipt']['proof']['rng_state']='3'*64
        with self.assertRaises(ValueError):worker._training_scientific_prerequisites(plan,bad,plan['metadata']['model_contract'])
    def test_training_preflight_returns_before_claim_or_factory(self):
        plan={'role':'warm'};bound={'plan_value':plan,'output_root':'/synthetic/must_not_exist','plan':fake_ref('/synthetic/WARM_PLAN.json')}
        with patch.object(worker,'_FIREWALL',{'denied_attempts':0}),patch.object(worker,'_inspect_training',return_value=bound),patch.object(worker.execution,'require_training_execution',return_value={}),patch.object(worker,'_execute_training')as execute,patch.object(worker.base,'publish_json')as publish,patch.object(Path,'mkdir')as mkdir:
            result=worker._run_training(Path('/synthetic/WARM_PLAN.json'),'1'*64,preflight=True);self.assertEqual(result['status'],'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL');execute.assert_not_called();publish.assert_not_called();mkdir.assert_not_called()

def toy_forward_wrapper(model,n):return model(dummy=torch.zeros(n,1))


def first_side_tiny(n=4):
    positive=np.zeros((n,48),bool);known=np.zeros_like(positive);positive[0]=True;known[:2]=True
    stats=sealed({'schema_version':targets.FIRST_SIDE_SCHEMA+'_FIT_statistics','status':'QUALIFIED','rows':n,
        'nominal_batch_rows':96,'global_known_first_cells':96,'horizon_minutes':list(range(5,241,5)),
        'known_counts':[2]*48,'UP_counts':[1]*48,'DOWN_counts':[1]*48,'probability_UP_float64':[.5]*48,
        'factory_logits_float32':[0.]*48,'horizon_class_or_utility_weights':False})
    target={'issue_ns':np.arange(n,dtype=np.int64),'source_rows':100+np.arange(n,dtype=np.int64)}
    return target,(positive,known),stats


class FirstSideIntegrationTests(unittest.TestCase):
    def test_known_support_preserves_unknown_and_partial_tail(self):
        known=np.zeros((98,48),bool);known[0]=True;known[-1,:3]=True
        packet=worker.first_side_batch_support(known)
        self.assertEqual(packet,{'nominal_batch_rows':96,'batches':2,'tail_rows':2,'any_first_side_by_batch':[True,True],'known_first_cells_by_batch':[48,3]})
        known[-1]=False;self.assertEqual(worker.first_side_batch_support(known)['any_first_side_by_batch'],[True,False])

    def test_all48_scores_known_same_cohort_closed_form_and_ties(self):
        _,(positive,known),stats=first_side_tiny();z=np.zeros((4,48),np.float32);z[2:]=1000
        report=worker.first_side_scores(z,positive,known,stats)
        self.assertEqual(report['horizon_minutes'],list(range(5,241,5)));self.assertTrue(report['conditional_side_only']);self.assertFalse(report['FLAT_quality_proven'])
        for ref in report['references'].values():
            self.assertEqual(ref['known_counts'],[2]*48);self.assertEqual(ref['AUC'],[.5]*48)
            np.testing.assert_allclose(ref['conditional_NLL'],np.log(2),rtol=0,atol=1e-15)
            np.testing.assert_array_equal(ref['Brier'],[.25]*48);self.assertAlmostEqual(ref['objective'],np.log(2),places=14)
        self.assertEqual(worker.first_side_auc([0.,1.,1.,2.],[False,False,True,True]),.875)
        self.assertIsNone(worker.first_side_auc([1.,2.],[True,True]))
        positive[2,0]=True
        with self.assertRaisesRegex(ValueError,'SCORE_AXES'):worker.first_side_scores(z,positive,known,stats)

    def test_masked_loss_scale_and_zero_direct_unknown_gradient(self):
        target,supervision,stats=first_side_tiny();z=torch.zeros((4,48),dtype=torch.float32,requires_grad=True)
        packet=worker._components({worker.FIRST_SIDE_LOGIT_KEY:z},target,np.arange(4),stats,supervision)
        self.assertAlmostEqual(float(packet['loss']),4/96*np.log(2),places=14);packet['loss'].backward()
        self.assertTrue(torch.equal(z.grad[2:],torch.zeros_like(z.grad[2:])));self.assertTrue(bool((z.grad[:2]!=0).all()))
        empty=tuple(np.zeros_like(v)for v in supervision)
        packet=worker._components({worker.FIRST_SIDE_LOGIT_KEY:z},target,np.arange(4),stats,empty)
        self.assertIsNone(packet['loss']);self.assertFalse(packet['optimizer_step_allowed']);self.assertTrue(packet['all_null_batch'])

    def test_DATA_reuses_original_compact_only_and_publishes_JSON(self):
        source=fake_ref('/synthetic/original.npz');task={'rows':4,'horizon_minutes':list(range(5,241,5))};cert={'array_headers':{},'supervision_headers':{}}
        stats={'status':'QUALIFIED','batch_support':{}};docs={'ledger_task':{},'ledger_certificate':{'array_headers':{}},'normalization':{},'input_binding':{}}
        plan={'inputs':{'target_arrays':source,'normalization':fake_ref('/synthetic/norm.json'),'input_binding':fake_ref('/synthetic/binding.json')}}
        counts=dict.fromkeys(worker.execution.FIRST_SIDE_DATA_LIMITS,0);published=[]
        def publish(root,name,value):published.append((name,value));return fake_ref(root/name)
        with patch.object(targets,'define_first_side_task',return_value=task),patch.object(targets,'make_first_side_target_certificate',return_value=cert),patch.object(targets,'fit_first_side_statistics',return_value=stats),patch.object(targets,'require_first_side_model_data'),patch.object(old,'decode_npz',return_value={})as decode,patch.object(worker.base,'publish_json',side_effect=publish),patch.object(first_hit,'build_first_side_model')as factory,patch.object(old,'_publish_qualification_npz')as archive:
            result=worker._execute_first_side_data(plan,docs,Path('/synthetic'),counts)
        decode.assert_called_once_with(source,{});factory.assert_not_called();archive.assert_not_called()
        self.assertEqual(result['outputs']['first_hit_targets'],source);self.assertEqual(counts,worker.execution.FIRST_SIDE_DATA_LIMITS)
        self.assertEqual({name for name,_ in published},{'TASK_CONTRACT.json','TARGET_CERTIFICATE.json','FIT_STATISTICS.json','DATA_QUALIFICATION.json'})
        q=dict(published)['DATA_QUALIFICATION.json'];self.assertTrue(q['existing_compact_archive_reused']);self.assertEqual(q['new_target_NPZ_writes'],0)

    def test_first_side_factory_readout_tail_and_four_prediction_arrays(self):
        target,supervision,stats=first_side_tiny(98)
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.weight=torch.nn.Parameter(torch.zeros(()));self.register_buffer('first_side_initial_logits',torch.zeros(48))
                self.research_objective={'model_function':worker.execution.FIRST_SIDE_MODEL_FUNCTION,'horizon_minutes':list(range(5,241,5))}
        model=Model();ctx={'target':target,'declared_open':supervision,'statistics':stats,'rows':98,'first_side':True};counts=dict.fromkeys(worker.execution.role_limits(),0);visits=[];published={}
        def forward(model,ctx,take,counts):
            visits.append(len(take));z=model.first_side_initial_logits[None].expand(len(take),48)
            return {worker.FIRST_SIDE_LOGIT_KEY:z,worker.FIRST_SIDE_VALID_KEY:torch.ones_like(z,dtype=torch.bool)}
        with patch.object(worker,'_forward',side_effect=forward),patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={}),patch.object(old,'_publish_qualification_npz',side_effect=lambda root,name,prediction:published.update(prediction)or fake_ref(root/name)):
            result=worker._readout(model,ctx,counts,Path('/synthetic'));self.assertEqual(visits,[96,2]);self.assertTrue(result['actual_device_raw_logits_match_factory_exactly'])
        self.assertEqual(set(published),{'issue_ns','source_rows',worker.FIRST_SIDE_LOGIT_KEY,worker.FIRST_SIDE_VALID_KEY});self.assertEqual(published[worker.FIRST_SIDE_LOGIT_KEY].shape,(98,48))

    def test_shared_qualification_schedule_uses_candidate_known_support(self):
        support={'batches':3694,'tail_rows':22,'any_first_side_by_batch':[True]*3694};support['any_first_side_by_batch'][-1]=False
        plan={'model_function':worker.execution.FIRST_SIDE_MODEL_FUNCTION,'role':'warm','metadata':{'batch_support':support}}
        self.assertEqual(worker._training_schedule(plan)['qualification_batch_order'],[0,3693]);self.assertEqual(worker._training_schedule(plan)['update_flags'],[True,False])
        plan['role']='scientific';self.assertEqual(worker._training_schedule(plan)['logical_batches'],3694)

    def test_candidate_DATA_gate_is_independent_and_never_training(self):
        binding=fake_ref('/synthetic/PLAN.json');qref=fake_ref('/synthetic/Q.json');stage='synthetic_first_side_data'
        plan={'role':'data','schema_version':worker.execution.FIRST_SIDE_SCHEMAS['data'],'model_function':worker.execution.FIRST_SIDE_MODEL_FUNCTION,
            'stage':stage,'source_qualification':qref,'source_commit':'a'*40,'operator':fake_ref('/synthetic/operator.py'),'source_owners':{},'inputs':copy.deepcopy(worker.execution.FIRST_SIDE_SCOPE_DEPENDENCIES)}
        node={'integration_scope_authorization':worker.execution.FIRST_SIDE_SCOPE,'source_preparation_authorized':True,
            'source_qualification':qref,'jobs':{'data':{'stage':stage,'plan':binding}}}
        gate={'status':'PREPARED_NOT_ADMITTED','plan':binding,'source_qualification':qref,'execution_authorized':False,
            'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':0,
            **{k:False for k in('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized')}}
        work={'next_first_side_candidate':node};policy={**{k:False for k in worker.FLAGS},'current_work':{'direction_low_adverse_work':work},stage:gate}
        q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','operator':plan['operator'],'source_commit':plan['source_commit'],
            'scope_authorization':worker.execution.FIRST_SIDE_SCOPE,'source_owner_scopes':{plan['schema_version']:{}}}
        with patch.object(worker.base,'read',return_value=q),patch.object(worker.previous,'_physical_backups')as backups:
            worker.validate_gate(policy,plan,binding,admitted=False)
            gate.update(status='ADMITTED_ONE_USE',execution_authorized=True,remaining_invocations=1,SOURCE_backup_verified=True,SOURCE_backup={})
            work.update(active_stage=stage,active_plan=binding,prepared_plan=None);worker.validate_gate(policy,plan,binding,admitted=True)
            preserved=backups.call_args.args[1]
            for dependency in worker.execution.FIRST_SIDE_SCOPE_DEPENDENCIES.values():self.assertIn(dependency,preserved)
            gate['training_authorized']=True
            with self.assertRaisesRegex(ValueError,'FIRST_SIDE_ONE_USE'):worker.validate_gate(policy,plan,binding,admitted=True)

    def test_candidate_uses_canonical_auc_owner_and_requires_its_source(self):
        score=np.array([0.,1.]);label=np.array([False,True])
        with patch('gx1.audit.native_future_state_accuracy_bias_metrics_v1.exact_auc',return_value=.75)as auc:
            self.assertEqual(worker.first_side_auc(score,label),.75);auc.assert_called_once()
            np.testing.assert_array_equal(auc.call_args.args[0],score);np.testing.assert_array_equal(auc.call_args.args[1],label)
        _,plan,_,_,_,_=metadata();name='gx1/audit/native_future_state_accuracy_bias_metrics_v1.py'
        plan['model_function']=worker.execution.FIRST_SIDE_MODEL_FUNCTION;plan['source_owners'].pop(name,None);plan['source_owner_count']=len(plan['source_owners'])
        with self.assertRaisesRegex(ValueError,'SOURCE_OWNER_SET'):worker._source(plan)
        plan['source_owners'][name]=ref(R/name)['sha256'];plan['source_owner_count']=len(plan['source_owners']);worker._source(plan)

    def test_candidate_DATA_and_model_inputs_pin_original_reuse_refs(self):
        reuse=worker.base.read(worker.SCOPE)['reuse']
        for role in('data','initial','warm'):
            keys=('normalization','input_binding')if role=='data'else('feature_snapshot','feature_archive','normalization','input_binding')
            inputs={k:copy.deepcopy(reuse[k])for k in keys}
            if role=='data':inputs.update(ledger_result=reuse['data_result'],ledger_task=reuse['data_outputs']['task_contract'],ledger_certificate=reuse['data_outputs']['target_certificate'],target_arrays=reuse['data_outputs']['first_hit_targets'])
            if role=='initial':inputs['recipe_reference']=reuse['historical_INITIAL_recipe_and_mechanics_only']
            plan={'role':role,'inputs':inputs,'recipe':copy.deepcopy(reuse['recipe']),'architecture':copy.deepcopy(reuse['architecture'])}
            worker.require_first_side_reused_inputs(plan,reuse)
            for key in keys:
                bad=copy.deepcopy(plan);bad['inputs'][key]['sha256']='f'*64
                with self.assertRaisesRegex(ValueError,'EXACT_ORIGINAL_INPUTS'):worker.require_first_side_reused_inputs(bad,reuse)
            if role=='data':
                bad=copy.deepcopy(plan);bad['inputs']['ledger_task']={'path':'/synthetic/new.json','sha256':'f'*64}
                with self.assertRaisesRegex(ValueError,'EXACT_ORIGINAL_LEDGER'):worker.require_first_side_reused_inputs(bad,reuse)
            else:
                bad=copy.deepcopy(plan);bad['recipe']['seed']+=1
                with self.assertRaisesRegex(ValueError,'EXACT_ORIGINAL_RECIPE_ARCHITECTURE'):worker.require_first_side_reused_inputs(bad,reuse)

    def test_candidate_completed_INITIAL_and_WARM_claim_bookends_before_factory(self):
        for role in('initial','warm'):
            result={'complete':True,'role':role,'claim':fake_ref('/synthetic/claim.json'),'test_data_used':False,
                **{k:True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged')}}
            terminal={'status':'COMPLETE','exit_code':0,'claim':result['claim'],'test_data_used':False}
            with patch.object(first_hit,'build_first_side_model')as factory:
                worker.require_first_side_completed_chain(result,terminal)
                for field in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged','test_data_used'):
                    bad=copy.deepcopy(result);bad[field]=field=='test_data_used'
                    with self.assertRaisesRegex(ValueError,'COMPLETED_CLAIM_AND_BOOKENDS'):worker.require_first_side_completed_chain(bad,terminal)
                bad=copy.deepcopy(terminal);bad['claim']=fake_ref('/synthetic/foreign_claim.json')
                with self.assertRaisesRegex(ValueError,'COMPLETED_CLAIM_AND_BOOKENDS'):worker.require_first_side_completed_chain(result,bad)
                factory.assert_not_called()


class FixedFirstSideBatchOrderWorkerTests(unittest.TestCase):
    @staticmethod
    def case():
        from tests.test_native_m5_first_hit_opportunity_execution_v1 import batch_order_test_case
        return batch_order_test_case()

    def test_schedule_uses_owned_vector_and_legacy_technical_remains_selected(self):
        plan,_=self.case();schedule=worker._training_schedule(plan);self.assertEqual(schedule['canonical_batch_order'],plan['training_order_identity']['canonical_batch_order']);self.assertEqual(schedule['scope'],worker.execution.BATCH_ORDER_VISIT_SCOPE)
        self.assertEqual(len(schedule['update_flags']),3694);self.assertTrue(all(schedule['update_flags']))
        legacy=copy.deepcopy(plan);legacy['name']=worker.execution.FIRST_SIDE_NAMES['warm'];legacy['role']='warm';legacy.pop('training_order_identity')
        old=worker._training_schedule(legacy);self.assertEqual(old['qualification_batch_order'],[0,3693]);self.assertNotIn('training_order_identity',old)

    def test_actual_training_visits_match_schedule_without_native_model(self):
        from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
        from gx1.audit import native_future_state_training_v1 as train
        plan,_=self.case();visits=[];checkpoints=[];ctx={'rows':354550,'normalization':{},'input_binding':{},'target':{'issue_ns':np.arange(354550,dtype=np.int64),'source_rows':np.arange(354550,dtype=np.int64)}}
        model=types.SimpleNamespace(research_objective=plan['metadata']['model_contract'],trainable_named_parameters=lambda:[],trainable_parameters=lambda:[],train=lambda _:None)
        factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':model.research_objective,'factory_state':{},'outside':{},'optimizer_parameter_names':[]}
        docs={'task_contract':{},'target_certificate':{},'fit_statistics':{},'initial_result':{'factory':factory},'_batch_order_mechanics_reuse':{'synthetic':True}}
        def step(_m,_o,_c,take,_counts,*,logical,canonical):
            self.assertEqual(int(take[0]),canonical*96);visits.append(canonical)
            return {'logical_index':logical,'canonical_batch':canonical,'rows':len(take),'optimizer_update_applied':True}
        def checkpoint(_m,_o,trajectory,_origin,cursor,steps,*_args):
            self.assertEqual([v['canonical_batch']for v in steps],trajectory['schedule']['canonical_batch_order'][:cursor]);checkpoints.append(cursor);return {}
        with patch.object(worker,'_context',return_value=ctx),patch.object(core,'future_cuda_seed_and_runtime',return_value={}),patch.object(first_hit,'build_first_side_model',return_value=model),patch.object(worker,'_state',return_value={}),patch.object(worker,'_outside',return_value={}),patch.object(torch.optim,'AdamW',return_value=object()),patch.object(worker,'training_step',side_effect=step),patch.object(worker.previous,'_checkpoint',side_effect=checkpoint),patch.object(train,'release_phase_allocator_cache'),patch.object(worker,'_training_readout',return_value={}):
            result=worker._execute_training(plan,fake_ref('/tmp/new_plan.json'),Path('/tmp/no-publication'),docs,dict.fromkeys(worker.execution.INITIAL_LIMITS,0))
        self.assertEqual(visits,worker._training_schedule(plan)['canonical_batch_order']);self.assertEqual(len(set(visits)),3694);self.assertEqual(checkpoints,list(range(256,3694,256))+[3694]);self.assertTrue(result['one_epoch_completed'])

    def test_new_gate_isolated_and_exact_one_use_flags(self):
        plan,scope=self.case();binding=fake_ref('/tmp/new_plan.json');qref=plan['source_qualification'];stage=plan['stage'];node={'scope_authorization':worker.execution.BATCH_ORDER_SCOPE,'source_preparation_authorized':True,'source_qualification':qref,'jobs':{'scientific':{'stage':stage,'plan':binding}}}
        q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','operator':plan['operator'],'source_commit':plan['source_commit'],'scope_authorization':worker.execution.BATCH_ORDER_SCOPE,'source_owner_scopes':{plan['schema_version']:plan['source_owners']}}
        for admitted in(False,True):
            p={k:(admitted if k in('training_enabled','native_training_enabled')else False)for k in worker.FLAGS};p[stage]={'status':'ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED','plan':binding,'source_qualification':qref,'execution_authorized':admitted,'training_authorized':admitted,'scientific_fit_authorized':admitted,'bounded_optimizer_updates_authorized':False,'TEST_authorized':False,'relaunch_authorized':False,'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted),'SOURCE_backup_verified':True,'SOURCE_backup':{}}
            p['current_work']={'direction_low_adverse_work':{'next_first_side_candidate':{'jobs':{'old':'untouched'},'batch_order_candidate':node},'active_stage':stage,'active_plan':binding,'prepared_plan':None}}
            with patch.object(worker.execution,'batch_order_source_qualification',return_value={'scope':scope}),patch.object(worker.base,'read',return_value=q),patch.object(worker.previous,'_physical_backups'):
                worker._first_side_gate(p,plan,binding,admitted=admitted)
                for key in('bounded_optimizer_updates_authorized','TEST_authorized','relaunch_authorized'):
                    bad=copy.deepcopy(p);bad[stage][key]=True
                    with self.assertRaises(ValueError):worker._first_side_gate(bad,plan,binding,admitted=admitted)
                bad=copy.deepcopy(p);bad[stage]['claimed_invocations']=True
                with self.assertRaises(ValueError):worker._first_side_gate(bad,plan,binding,admitted=admitted)


def batch_order_historical_docs(plan,scope):
    factory={'optimizer_parameter_names':[],'outside':{},'model_contract':plan['metadata']['model_contract']}
    docs={'scope_authorization':scope,'initial_result':{'factory':factory},'task_contract':{'issue_ns_sha256':'1'*64,'source_rows_sha256':'2'*64}}
    proof={k:'3'*64 for k in('trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores')};receipts=[]
    for key,cursor,parent in(('warm_restore_receipt',1,1),('warm_reference_receipt',2,1),('cold_replay_receipt',2,2)):
        receipt={'plan':plan['inputs']['warm_plan'],'checkpoint':fake_ref('/tmp/'+key+'.pt'),'proof':copy.deepcopy(proof),'cursor':cursor,'cursor_semantics':'selected_qualification_batch_count_not_scientific_TRAIN_prefix','selected_canonical_batches':[0,3693],'outside':{},'parent_process':{'pid':parent}}
        docs[key]=receipt;receipts.append(receipt)
    for role in('warm','cold'):
        prior=copy.deepcopy(plan);prior.update(role=role,name=worker.execution.FIRST_SIDE_NAMES[role],source_owners=copy.deepcopy(scope['baseline_source_owners']));prior.pop('training_order_identity');prior['inputs']['scope_authorization']=scope['original_integration_scope'];prior['limits']=worker.execution.training_role_limits(role,plan['recipe'],plan['metadata']['batch_support']['any_first_side_by_batch'])
        if role=='cold':
            prior['inputs'].update({k:plan['inputs'][v]for k,v in(('restore_plan','warm_plan'),('restore_result','warm_result'),('restore_terminal','warm_terminal'),('restore_receipt','warm_restore_receipt'),('reference_receipt','warm_reference_receipt'))});prior['inputs']['restore_checkpoint']=receipts[0]['checkpoint']
        trajectory={'schema_version':plan['schema_version']+'_trajectory','model_function':worker.execution.FIRST_SIDE_MODEL_FUNCTION,'model_contract':plan['metadata']['model_contract'],'recipe':plan['recipe'],'source_owners':copy.deepcopy(scope['baseline_source_owners']),'data_refs':{k:plan['inputs'][k]for k in('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics')},'TRAIN_issue_ns_sha256':docs['task_contract']['issue_ns_sha256'],'TRAIN_source_rows_sha256':docs['task_contract']['source_rows_sha256'],'optimizer_parameter_names':[],'schedule':worker._training_schedule(prior)}
        result={'role':role,'plan':plan['inputs'][role+'_plan'],'claim':fake_ref('/tmp/'+role+'_CLAIM.json'),'complete':True,'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,'factory':factory,'old_weights_loaded':False,'test_data_used':False,'counts':prior['limits'],'payload_guard':{'denied_attempts':0},'direction_io_firewall':{'denied_attempts':0},'trajectory':trajectory}
        slots={'CURSOR001':('warm_restore_receipt',receipts[0]),'REFERENCE_CURSOR002':('warm_reference_receipt',receipts[1])}if role=='warm'else{'REPLAYED_CURSOR002':('cold_replay_receipt',receipts[2])}
        result['checkpoints']={name:{'receipt':plan['inputs'][key],'checkpoint':receipt['checkpoint'],'receipt_document':receipt}for name,(key,receipt)in slots.items()}
        if role=='warm':result['gradient_contact']={'probe_has_risk':True,'all_direct_gradients_finite':True,'outside_support_direct_gradients_zero':True,'readout_weight_gradient_norm2':[0.]*48,'known_counts':[1]*48,'parameter_gradient_witness':{'encoder_data_gradient_L2':1.}}
        else:result.update(restored_full10_proof=copy.deepcopy(proof),cold_parity={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True})
        docs[role+'_plan']=prior;docs[role+'_result']=result;docs[role+'_terminal']={'status':'COMPLETE','exit_code':0,'source_unchanged':True,'test_data_used':False,'plan':result['plan'],'claim':result['claim'],'result':plan['inputs'][role+'_result']}
    return docs

class FixedFirstSideHistoricalReuseTests(unittest.TestCase):
    def test_authentic_historical_maps_scopes_and_mechanics_remain_unmodified(self):
        plan,scope=FixedFirstSideBatchOrderWorkerTests.case();docs=batch_order_historical_docs(plan,scope);before=copy.deepcopy(docs)
        with patch.object(worker.execution,'_first_side_reboot_read',return_value={}):
            required=worker._training_scientific_prerequisites(plan,docs,plan['metadata']['model_contract'])
        self.assertEqual(docs['warm_plan'],before['warm_plan']);self.assertEqual(docs['cold_result'],before['cold_result']);self.assertNotEqual(docs['warm_plan']['source_owners'],plan['source_owners']);self.assertEqual(len(docs['_batch_order_mechanics_reuse']['qualified_source_owner_differences']),10)
        self.assertEqual(sum(Path(r['path']).suffix=='.pt'for r in required),3);self.assertFalse(docs['_batch_order_mechanics_reuse']['technical_evidence_is_scientific_prefix'])

    def test_reuse_rejects_relabelled_sources_scopes_prefix_or_full10(self):
        for fault in('source_relabel','scope_relabel','scientific_prefix','full10','gradient'):
            with self.subTest(fault=fault):
                plan,scope=FixedFirstSideBatchOrderWorkerTests.case();docs=batch_order_historical_docs(plan,scope)
                if fault=='source_relabel':docs['warm_plan']['source_owners']=copy.deepcopy(plan['source_owners'])
                elif fault=='scope_relabel':docs['warm_plan']['inputs']['scope_authorization']=worker.execution.BATCH_ORDER_SCOPE
                elif fault=='scientific_prefix':docs['warm_result']['trajectory']['schedule']=worker._training_schedule(plan)
                elif fault=='full10':docs['cold_result']['restored_full10_proof']['steps']='f'*64
                else:docs['warm_result']['gradient_contact']['parameter_gradient_witness']['encoder_data_gradient_L2']=0.
                with patch.object(worker.execution,'_first_side_reboot_read',return_value={}):
                    with self.assertRaises(ValueError):worker._training_scientific_prerequisites(plan,docs,plan['metadata']['model_contract'])

# Joint worker tests use only declared synthetic packets/stubs; no native model or payload.
def joint_tiny(n=98):
    issue=1609715100000000000+np.arange(n,dtype=np.int64)*300000000000;source=100+10*np.arange(n,dtype=np.int64)
    known=np.ones((n,5),bool);known[-2:]=False;active=known.copy();active[::3]=False
    side=active.copy();side[::2]=False;up=side.copy();up[::3]=False
    truth={'issue_ns':issue,'activity_known':known,'activity':active,'state_hlc_observed':known.copy(),
        'side_known':side,'side_up':up}
    for key in('mature','nominal_complete','partial_range_active','provider_hlc_observed','state_window_complete','target_present'):
        truth[key]=np.zeros((n,5),bool)
    truth['target_start_ns']=np.broadcast_to(issue[:,None],(n,5)).copy();truth['validity_ns']=truth['target_start_ns'].copy()
    mask=np.ones((n,5,7),bool);mask[-2:]=False;mask[0,4,1:]=False
    y=np.broadcast_to(np.array([-1.,-2.,1.,3.,-4.,2.,5.]),(n,5,7)).copy();y[~mask]=np.nan
    target={'issue_ns':issue,'source_rows':source,'target_atr':y,'target_mask':mask,
        'target_available_ns':np.where(mask,issue[:,None,None]+np.array([5,15,60,240,1440])[None,:,None]*60_000_000_000,-1),
        'state_truth':truth}
    masks={'A':known,'C':known&active&truth['state_hlc_observed'],'S':side}
    stats={'rows':n,'state_factory_logits_float32':{k:[0.]*5 for k in('A','C','S')},
        'factory_decoded_mean_atr_float32':np.tile([-1.,-2.,1.,3.,-4.,2.,5.],(5,1)).tolist(),
        'fit_mean_atr_float64':np.tile([-1.,-2.,1.,3.,-4.,2.,5.],(5,1)).tolist(),
        'fit_rms_atr_float64':np.ones((5,7)).tolist(),'state_probability_float64':{k:[.5]*5 for k in('A','C','S')},
        'state_known_counts':{k:v.sum(axis=0).tolist()for k,v in masks.items()},
        'known_counts':mask.sum(axis=0).tolist(),'unknown_counts':(~mask).sum(axis=0).tolist(),
        'global_TRAIN_M':int(known.sum()+mask.sum())}
    return target,stats


class JointStub(torch.nn.Module):
    def __init__(self,stats):
        super().__init__();self.weight=torch.nn.Parameter(torch.zeros(()));self.child=torch.nn.Dropout(.1);self.child.eval()
        self.register_buffer('joint_state_factory_logits',torch.tensor([stats['state_factory_logits_float32'][k]for k in('A','C','S')],dtype=torch.float32))
        self.register_buffer('joint_factory_mean_atr',torch.tensor(stats['factory_decoded_mean_atr_float32'],dtype=torch.float32))
        self.research_objective={'model_function':worker.execution.JOINT_MODEL_FUNCTION,'horizon_minutes':[5,15,60,240,1440]}
    def forward(self,**features):
        n=len(next(iter(features.values())));path=self.joint_factory_mean_atr[None].expand(n,-1,-1)
        return {**{k:self.joint_state_factory_logits[j][None].expand(n,-1)for j,k in enumerate(worker.JOINT_OUTPUT_KEYS[:3])},
            'joint_path_mean_atr':path,'joint_path_prediction_valid':torch.ones_like(path,dtype=torch.bool)}
    def trainable_named_parameters(self):return list(self.named_parameters())


class JointDataInitialWorkerTests(unittest.TestCase):
    def test_joint_support_uses_existing_prefit_shape_all_masks_and_tail(self):
        target,_=joint_tiny();before={k:v.copy()for k,v in target.items()if isinstance(v,np.ndarray)}
        support=worker.joint_batch_support(target)
        self.assertEqual(set(support),{'rows','batch_rows','batches','tail_rows','state_known_counts_by_batch','continuous_known_counts_by_batch','any_known_by_batch','all_batches_any_known'})
        self.assertEqual((support['rows'],support['batch_rows'],support['batches'],support['tail_rows']),(98,96,2,2))
        self.assertEqual(support['any_known_by_batch'],[True,False]);self.assertFalse(support['all_batches_any_known'])
        self.assertEqual(support['state_known_counts_by_batch']['A'],[[96]*5,[0]*5]);self.assertEqual(support['continuous_known_counts_by_batch'][0][4],[96,95,95,95,95,95,95])
        for k,v in before.items():np.testing.assert_array_equal(v,target[k])
    def test_data_guard_accepts_only_own_two_reads_and_immutable_stage(self):
        hooks=[];plan={'inputs':{'state_arrays':fake_ref('/synthetic/STATE.npz'),'raw_arrays':fake_ref('/synthetic/RAW.npz')},'output_root':'/synthetic/new'}
        with patch('sys.addaudithook',side_effect=hooks.append):guard=worker._joint_data_guard(plan)
        audit=hooks[0]
        with self.assertRaises(PermissionError):audit('open',('/synthetic/STATE.npz','rb',0))
        guard['enabled']=True
        for name in('STATE','RAW'):audit('open',('/synthetic/'+name+'.npz','rb',0))
        import os
        flags=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0)
        audit('open',('/synthetic/new/.JOINT_TARGETS.npz.staging.'+'a'*32,None,flags))
        self.assertEqual(guard['physical_payload_opens'],{'/synthetic/STATE.npz':1,'/synthetic/RAW.npz':1,'/synthetic/new/JOINT_TARGETS.npz':1})
        for path,mode in(('/synthetic/RAW.npz','wb'),('/synthetic/OTHER.npz','rb'),('/synthetic/new/JOINT_TARGETS.npz','wb'),('/synthetic/new/.JOINT_TARGETS.npz.other','rb')):
            with self.assertRaises(PermissionError):audit('open',(path,mode,0))
    def test_joint19_publisher_preserves_UNKNOWN_nan_and_exact_bytes(self):
        import tempfile
        target,_=joint_tiny(4);arrays={k:v for k,v in target.items()if k!='state_truth'}
        arrays.update({'state__'+k:v for k,v in target['state_truth'].items()})
        headers={k:{'shape':list(v.shape),'dtype':v.dtype.str,'sha256':worker.base.digest(v)}for k,v in arrays.items()}
        self.assertEqual(len(arrays),19)
        with tempfile.TemporaryDirectory(prefix='gx1-joint19-synthetic-')as tmp:
            root=Path(tmp);saved=worker._publish_joint_targets(root,arrays,headers)
            self.assertEqual(saved['array_headers'],headers)
            with np.load(saved['arrays']['path'],allow_pickle=False)as archived:self.assertTrue(np.isnan(archived['target_atr'][-1]).all())
            loaded=old.decode_npz(saved['arrays'],headers)
            self.assertEqual({k:worker.base.digest(v)for k,v in loaded.items()},{k:h['sha256']for k,h in headers.items()})
        bad=copy.deepcopy(headers);bad['target_atr']['sha256']='0'*64
        with patch('gx1.contracts.immutable_event_authority_v1._publish_bytes')as publish:
            with self.assertRaisesRegex(ValueError,'PREPUBLICATION_19_HEADERS'):worker._publish_joint_targets(Path('/synthetic'),arrays,bad)
            publish.assert_not_called()
    def test_joint_context_decodes19_once_exact_provider_join_and_support(self):
        from gx1.contracts import native_m5_low_adverse_targets_v1 as joint
        target,stats=joint_tiny();task={'rows':98};cert={'array_headers':{}};stats['prefit_batch_support']=worker.joint_batch_support(target);stats['state_prior']={'contract_sha256':'2'*64}
        flat={k:v for k,v in target.items()if isinstance(v,np.ndarray)};binding={'genuine':True}
        provider=types.SimpleNamespace(issue_ns=target['issue_ns'],source_row=target['source_rows'].copy(),input_ready=np.ones(98,bool),input_binding=lambda norm:binding)
        docs={'task_contract':task,'target_certificate':cert,'fit_statistics':stats,'normalization':{},'input_binding':binding}
        plan={'inputs':{'feature_snapshot':{},'target_arrays':{}},'metadata':{'batch_support':stats['prefit_batch_support']}}
        keys=('feature_archive_decodes','feature_arrays_decoded','context_loads','target_archive_decodes','target_arrays_decoded');counts=dict.fromkeys(keys,0)
        with patch.object(joint,'require_joint_model_data',return_value=(task,cert,stats)),patch.object(joint,'unflatten_joint_targets',return_value=target),patch.object(joint,'make_joint_target_certificate',return_value=cert),patch('gx1.audit.build_native_m5_ta_feature_cache_v1.load_snapshot',return_value=provider),patch.object(old,'decode_npz',return_value=flat)as decode:
            ctx=worker._joint_context(plan,docs,counts);self.assertTrue(ctx['joint']);self.assertEqual(counts['target_arrays_decoded'],19);self.assertEqual(counts['feature_arrays_decoded'],27);decode.assert_called_once();self.assertTrue(all(not v.flags.writeable for v in flat.values()))
            provider.source_row=np.arange(98)
            with self.assertRaisesRegex(ValueError,'JOINT_EXACT_PROVIDER_JOIN'):worker._joint_context(plan,docs,dict.fromkeys(keys,0))
    def test_joint_forward_uses_same_nine_genuine_inputs_no_future_masks(self):
        target,stats=joint_tiny(4);model=JointStub(stats);keys={'k'+str(i)for i in range(9)};gathers=[]
        def gather(rows,max_rows):gathers.append(rows.copy());return {k:np.zeros((len(rows),1),np.float32)for k in keys}
        ctx={'provider':types.SimpleNamespace(gather=gather),'target':target,'input_binding':{}}
        counts=dict.fromkeys(('provider_packet_gathers','NN_forwards','forward_rows'),0)
        with patch('gx1.contracts.market_state_ta_integrated_model_v1._native_bar_feature_keys',return_value=keys),patch('gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer.model_finite_check_scope',return_value=contextlib.nullcontext()):
            value=worker._forward(model,ctx,np.arange(4),counts);self.assertEqual(set(value),set(worker.JOINT_OUTPUT_KEYS));np.testing.assert_array_equal(gathers[0],target['source_rows']);self.assertEqual(counts['forward_rows'],4)
        for key in worker.JOINT_OUTPUT_KEYS:
            value=model(dummy=torch.zeros(4,1));value[key]=value[key][...,:1]
            with self.assertRaisesRegex(ValueError,'JOINT_RAW_FORWARD'):worker._joint_forward_output(value,4,torch.device('cpu'))
    def test_full_population_score_routes_frozen_F64_without_refit_or_batch_AUC(self):
        target,stats=joint_tiny();task={'fit_cutoff_ns':1,'observation_contracts':{},'timeframes':['M5','M15','H1','H4','D1']};model=JointStub(stats)
        prediction={k:v.numpy()for k,v in model(dummy=torch.zeros(98,1)).items()};calls=[]
        def score(**kw):
            calls.append(kw);self.assertIs(kw['truth'],target['state_truth']);self.assertIs(kw['target_known'],target['target_mask']);self.assertEqual(len(kw['model_output']['activity_logits']),98)
            return {'denominator':stats['global_TRAIN_M'],'per_tf':{tf:{'binary':{k:{'known_count':stats['state_known_counts'][k][j]}for k in('A','C','S')},'continuous':[{'known_count':v}for v in stats['known_counts'][j]]}for j,tf in enumerate(task['timeframes'])}}
        with patch('gx1.contracts.market_state_ta_integrated_objective_v1.joint_state_path_score_sums',side_effect=score):report=worker.joint_initial_scores(prediction,target,stats,task)
        self.assertEqual(len(calls),2);self.assertEqual(calls[0]['model_output']['activity_logits'].dtype,torch.float32);self.assertEqual(calls[1]['model_output']['activity_logits'].dtype,torch.float64)
        self.assertIs(report['references']['model_F32'],report['references']['own_INITIAL_F32']);self.assertEqual(report['global_TRAIN_M'],stats['global_TRAIN_M']);self.assertFalse(report['generalization_or_economic_edge_proven'])
    def test_joint_readout_B96_tail_full_factory_modes_and_all_seven_arrays(self):
        target,stats=joint_tiny();model=JointStub(stats);ctx={'joint':True,'rows':98,'target':target,'statistics':stats,'task':{}};before=state(model);visits=[];published={}
        def forward(model,ctx,take,counts):
            visits.append(take.copy());counts['NN_forwards']+=1;counts['provider_packet_gathers']+=1;counts['forward_rows']+=len(take);return model(dummy=torch.zeros(len(take),1))
        def publish(root,name,prediction):published.update(prediction);return {'arrays':fake_ref(root/name),'array_headers':{}}
        counts={k:0 for k in worker.execution.joint_limits('initial')}
        with patch.object(worker,'_forward',side_effect=forward),patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={}),patch.object(worker,'joint_initial_scores',return_value={'full_population':True})as score,patch.object(old,'_publish_qualification_npz',side_effect=publish):
            report=worker._readout(model,ctx,counts,Path('/synthetic'));self.assertEqual([len(v)for v in visits],[96,2]);self.assertEqual(counts['score_calls'],1);self.assertEqual(state(model),before);self.assertEqual(set(published),{'issue_ns','source_rows',*worker.JOINT_OUTPUT_KEYS});self.assertTrue(report['actual_device_50_outputs_match_factory_exactly']);score.assert_called_once()
    def test_wrong_joint_factory_fails_before_publication_and_restores_modes(self):
        target,stats=joint_tiny(4);model=JointStub(stats);ctx={'joint':True,'rows':4,'target':target,'statistics':stats,'task':{}};before=state(model);value=model(dummy=torch.zeros(4,1));value['side_logits']=value['side_logits']+.01
        with patch.object(worker,'_forward',return_value=value),patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={}),patch.object(old,'_publish_qualification_npz')as publish:
            with self.assertRaisesRegex(ValueError,'JOINT_ACTUAL_DEVICE_F32_FACTORY'):worker._readout(model,ctx,{k:0 for k in worker.execution.joint_limits('initial')},Path('/synthetic'))
            publish.assert_not_called();self.assertEqual(state(model),before)
    def test_joint_fresh_factory_reuses_checkpoint_loop_without_legacy_builder(self):
        from gx1.models import native_m5_low_adverse_mean_v1 as joint
        target,stats=joint_tiny(4);model=JointStub(stats);ctx={'joint':True,'rows':4,'target':target,'statistics':stats,'normalization':{},'input_binding':{}}
        plan={'role':'initial','name':worker.execution.JOINT_NAMES['initial'],'kind':worker.execution.JOINT_MODEL_FUNCTION,'profile':worker.execution.joint_profile('initial'),'model_function':worker.execution.JOINT_MODEL_FUNCTION,'schema_version':worker.execution.JOINT_SCHEMAS['initial'],'architecture':{},'metadata':{'model_contract':model.research_objective}};docs={'task_contract':{},'target_certificate':{},'fit_statistics':{}};counts={k:0 for k in worker.execution.joint_limits('initial')};saved={}
        def publish(path,value):saved['capsule']=value;return fake_ref(path)
        with patch.object(worker,'_context',return_value=ctx),patch.object(core,'future_cuda_seed_and_runtime',return_value={}),patch.object(joint,'build_joint_model',return_value=model)as factory,patch.object(first_hit,'build_model')as legacy,patch.object(first_hit,'build_first_side_model')as firstside,patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={}),patch.object(worker,'_readout',return_value={}),patch.object(core,'training_rng',return_value={'CPU':torch.get_rng_state()}),patch.object(core,'publish_checkpoint',side_effect=publish),patch.object(torch,'load',side_effect=lambda *a,**kw:saved['capsule']):
            report=worker.execute(plan,fake_ref('/synthetic/PLAN.json'),Path('/synthetic'),docs,counts);factory.assert_called_once();legacy.assert_not_called();firstside.assert_not_called();self.assertFalse(report['old_weights_loaded']);self.assertFalse(report['training_performed']);self.assertIsNone(saved['capsule']['optimizer_state']);self.assertEqual(saved['capsule']['optimizer_updates'],0);self.assertEqual(counts['model_restores'],1)
    def test_exact_joint_data_and_initial_preflight_return_before_claim_or_model(self):
        for role,name in worker.execution.JOINT_NAMES.items():
            plan={'role':role};bound={'plan_value':plan,'output_root':'/synthetic/'+name,'plan':fake_ref('/synthetic/'+name+'_PLAN.json')}
            with patch.object(worker,'_FIREWALL',{'denied_attempts':0}),patch.object(worker,'inspect',return_value=bound),patch.object(worker.execution,'require_execution',return_value={}),patch.object(worker,'execute')as execute,patch.object(worker.base,'publish_json')as publish,patch.object(Path,'mkdir')as mkdir:
                value=worker.run(Path(bound['plan']['path']),'1'*64,preflight=True);self.assertEqual(value['status'],'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL');execute.assert_not_called();publish.assert_not_called();mkdir.assert_not_called()
    def test_joint_DATA_projects_once_copies_qualified_metadata_without_fitting(self):
        from gx1.audit import native_m5_first_hit_direction_audit_v1 as audited
        from gx1.contracts import native_m5_low_adverse_targets_v1 as joint
        target,stats=joint_tiny(4);stats['prefit_batch_support']=worker.joint_batch_support(target);stats['state_prior']={'contract_sha256':'2'*64}
        task={'rows':4,'horizon_minutes':[5,15,60,240,1440]};cert={'array_headers':{}};flat={'synthetic':True};root=Path('/synthetic')
        plan={'inputs':{k:fake_ref('/synthetic/'+k+('.npz'if k.endswith('_arrays')else'.json'))for k in('state_arrays','raw_arrays','statistics_result','normalization','input_binding')},'metadata':{'batch_support':stats['prefit_batch_support']}}
        docs={'HLC_dataset':{'array_headers':{}},'raw_headers':{}};counts={k:0 for k in worker.execution.joint_limits('data')};published={}
        def load(binding,headers,keys,counts):counts['NPZ_file_SHA_checks']+=1;counts['NPZ_archive_decodes']+=1;counts['NPZ_arrays_decoded']+=len(keys);return {'synthetic_source':binding}
        def publish(root,name,value):published[name]=copy.deepcopy(value);return fake_ref(root/name)
        with patch.object(worker,'_joint_metadata',return_value=(task,cert,stats)),patch.object(audited,'load_arrays',side_effect=load)as decoded,patch.object(joint,'project_joint_fit_targets',return_value=target)as project,patch.object(joint,'make_joint_target_certificate',return_value=cert),patch.object(joint,'flatten_joint_targets',return_value=flat),patch.object(joint,'fit_joint_statistics')as fit,patch('gx1.contracts.market_state_ta_integrated_objective_v1.fit_native_future_state_train_prior')as prior,patch.object(worker,'_publish_joint_targets',return_value={'arrays':fake_ref(root/'JOINT_TARGETS.npz'),'array_headers':{}}),patch.object(worker.base,'publish_json',side_effect=publish),patch.object(worker.base,'read',side_effect=lambda ref:published[Path(ref['path']).name]):
            report=worker._execute_joint_data(plan,docs,root,counts);project.assert_called_once();self.assertEqual(decoded.call_count,2);fit.assert_not_called();prior.assert_not_called()
            self.assertEqual(published['FIT_STATISTICS.json'],stats);self.assertEqual(published['TASK_CONTRACT.json'],task);self.assertEqual(published['TARGET_CERTIFICATE.json'],cert);self.assertEqual(counts['NPZ_arrays_decoded'],25);self.assertEqual(counts['target_arrays_readback'],19);self.assertEqual(counts['target_statistics_fits'],0)
            self.assertEqual(published['DATA_QUALIFICATION.json']['output_ref'],report['outputs']['joint_targets']);self.assertEqual(published['DATA_QUALIFICATION.json']['batch_support'],stats['prefit_batch_support'])
            with patch.object(joint,'make_joint_target_certificate',return_value={'wrong':True}),patch.object(worker,'_publish_joint_targets')as save:
                with self.assertRaisesRegex(ValueError,'JOINT_PROJECTED_CERTIFICATE_EXACT'):worker._execute_joint_data(plan,docs,root,{k:0 for k in counts})
                save.assert_not_called()
    def test_joint_gate_requires_exact_new_child_job_Q_and_zero_update_flags(self):
        binding=fake_ref('/synthetic/PLAN.json');plan={'role':'initial','stage':'joint_initial','operator':fake_ref('/synthetic/worker.py'),'source_commit':'a'*40,'source_qualification':fake_ref('/synthetic/Q.json'),'source_owners':{'gx1/owner.py':'2'*64},'inputs':{'scope_authorization':worker.execution.JOINT_SCOPE}}
        q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','operator':plan['operator'],'source_commit':plan['source_commit'],'scope_authorization':worker.execution.JOINT_SCOPE,'source_owner_scopes':{worker.execution.JOINT_SCHEMAS['initial']:plan['source_owners']}}
        gate={'status':'PREPARED_NOT_ADMITTED','plan':binding,'source_qualification':plan['source_qualification'],'execution_authorized':False,'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':0,**{k:False for k in('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized')}}
        node={'scope_authorization':worker.execution.JOINT_SCOPE,'source_preparation_authorized':True,'source_qualification':plan['source_qualification'],'jobs':{'initial':{'stage':plan['stage'],'plan':binding}}}
        work={'joint_state_path_candidate':{'data_initial_dispatch':node}};policy={**{k:False for k in worker.FLAGS},'current_work':{'direction_low_adverse_work':work},plan['stage']:gate}
        with patch.object(worker.execution,'is_joint',return_value=True),patch.object(worker.base,'read',return_value=q),patch.object(worker.previous,'_physical_backups')as backup:
            worker._joint_gate(policy,plan,binding,admitted=False)
            for key in worker.FLAGS:
                bad=copy.deepcopy(policy);bad[key]=True
                with self.assertRaisesRegex(ValueError,'JOINT_ROLE_FLAGS'):worker._joint_gate(bad,plan,binding,admitted=False)
            gate.update(status='ADMITTED_ONE_USE',execution_authorized=True,remaining_invocations=1,SOURCE_backup_verified=True,SOURCE_backup={});work.update(active_stage=plan['stage'],active_plan=binding,prepared_plan=None)
            worker._joint_gate(policy,plan,binding,admitted=True);backup.assert_called_once()
            gate['training_authorized']=True
            with self.assertRaisesRegex(ValueError,'JOINT_ZERO_UPDATE_ONE_USE'):worker._joint_gate(policy,plan,binding,admitted=True)
    def test_joint_initial_ownDATA_claim_and_output_mismatches_precede_model_contract(self):
        from gx1.models import native_m5_low_adverse_mean_v1 as joint
        target,stats=joint_tiny(4);task={'rows':4,'horizon_minutes':[5,15,60,240,1440]};cert={'array_headers':{}};stats['state_prior']={'contract_sha256':'2'*64};support=worker.joint_batch_support(target)
        names=('scope_authorization','statistics_result','statistics_review','design','data_result','data_terminal','data_qualification','target_arrays','target_certificate','task_contract','fit_statistics','feature_snapshot','feature_archive','normalization','input_binding','recipe_reference')
        inputs={k:fake_ref('/synthetic/'+k+('.npz'if k in('target_arrays','feature_archive')else'.json'))for k in names}
        binding=fake_ref('/synthetic/'+worker.execution.JOINT_NAMES['initial']+'_PLAN.json');spec={'model_function':worker.execution.JOINT_MODEL_FUNCTION}
        plan={'role':'initial','inputs':inputs,'source_commit':'a'*40,'metadata':{'batch_support':support,'model_contract':spec,'runtime':{}},'architecture':{},'existing_input_physical_backup':{}}
        claim=fake_ref('/synthetic/data/CLAIM.json');data={'complete':True,'data_qualified':True,'model_ready':True,'test_data_used':False,'role':'data','schema_version':worker.execution.JOINT_SCHEMAS['data']+'_result','plan':fake_ref(worker.execution.EVIDENCE/(worker.execution.JOINT_NAMES['data']+'_PLAN.json')),'claim':claim,**{k:True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged')},'outputs':{'joint_targets':inputs['target_arrays'],**{k:inputs[k]for k in('task_contract','target_certificate','fit_statistics','data_qualification')}}}
        terminal={'status':'COMPLETE','exit_code':0,'test_data_used':False,'result':inputs['data_result'],'plan':data['plan'],'claim':claim}
        q={'schema_version':worker.execution.JOINT_SCHEMAS['data']+'_data_qualification',**{k:True for k in('model_ready','data_qualified','all_issue_axis_and_UNKNOWN_preserved','reused_metadata_byte_exact')},'target_statistics_fits':0,'prior_fits':0,'input_normalization_refit':False,'future_target_metadata_as_forward_input':False,'output_ref':inputs['target_arrays'],'output_array_headers':{},'statistics_result':inputs['statistics_result'],'rows':4,'horizon_minutes':task['horizon_minutes'],'input_normalization':inputs['normalization'],'input_binding':inputs['input_binding'],'batch_support':support,'state_prior_sha256':'2'*64,**{k:inputs[k]for k in('task_contract','target_certificate','fit_statistics')}}
        docs={k:{}for k in names if k not in('target_arrays','feature_archive')};docs.update(task_contract=task,target_certificate=cert,fit_statistics=stats,data_result=data,data_terminal=terminal,data_qualification=q,recipe_reference={'inputs':{k:inputs[k]for k in('feature_snapshot','feature_archive')}},feature_snapshot={'archive':inputs['feature_archive'],'arrays':list(range(27))})
        pref=fake_ref(worker.base.POLICY)
        def read(ref):return {}if ref==pref else docs[next(k for k,v in inputs.items()if v==ref)]
        def git(*args):return 'work/gx1-current'if args==('branch','--show-current')else'a'*40 if args==('rev-parse','HEAD')else''
        with patch.object(worker.execution,'joint_launch_facts',return_value={'output_root':'/synthetic/new'}),patch.object(worker.execution,'read_plan',return_value=plan),patch.object(worker.previous,'payload_guard',return_value={'physical_payload_opens':{}}),patch.object(worker.base,'git',side_effect=git),patch.object(worker,'_source'),patch.object(worker.base,'read',side_effect=read),patch.object(worker.base,'ref',return_value=pref),patch.object(worker,'_joint_metadata',return_value=(task,cert,stats)),patch.object(joint,'joint_contract',return_value=spec)as contract,patch.object(worker.previous,'_physical_backups'),patch.object(worker,'_joint_gate'),patch.object(core,'collect_future_cuda_runtime_metadata',return_value={}),patch.object(core,'future_cuda_runtime_matches'),patch.object(old,'decode_npz')as decode:
            worker._inspect_joint(Path(binding['path']),binding['sha256'],admitted=False);self.assertEqual(contract.call_count,1);decode.assert_not_called()
            changes=[(terminal,'claim',fake_ref('/wrong/CLAIM.json')),(data,'source_qualification_unchanged',False),(q,'output_ref',fake_ref('/wrong/JOINT_TARGETS.npz')),(q,'task_contract',fake_ref('/wrong/TASK.json'))]
            for obj,key,value in changes:
                original=obj[key];obj[key]=value;contract.reset_mock()
                try:
                    with self.assertRaises(ValueError):worker._inspect_joint(Path(binding['path']),binding['sha256'],admitted=False)
                    contract.assert_not_called();decode.assert_not_called()
                finally:obj[key]=original

    def test_joint_initial_scores_real_canonical_scorer_and_existing_valid_packet(self):
        from tests.test_native_m5_low_adverse_targets_v1 import _joint_qualified
        task,cert,stats,target,_,_=_joint_qualified(n=8);n=task['rows']
        prediction={key:np.broadcast_to(np.asarray(stats['state_factory_logits_float32'][name],np.float32),(n,5)).copy()
            for key,name in zip(worker.JOINT_OUTPUT_KEYS[:3],('A','C','S'))}
        prediction['joint_path_mean_atr']=np.broadcast_to(np.asarray(stats['factory_decoded_mean_atr_float32'],np.float32),(n,5,7)).copy()
        prediction['joint_path_prediction_valid']=np.ones((n,5,7),bool)
        report=worker.joint_initial_scores(prediction,target,stats,task)
        self.assertEqual(report['global_TRAIN_M'],stats['global_TRAIN_M'])
        self.assertEqual(report['references']['model_F32'],report['references']['own_INITIAL_F32'])
        for reference in('model_F32','frozen_TRAIN_F64'):
            score=report['references'][reference];self.assertEqual(score['denominator'],stats['global_TRAIN_M']);self.assertTrue(np.isfinite(score['objective']))
            self.assertEqual(score['observation_contract_sha256'],task['observation_contracts']['TRAIN']['contract_sha256'])
            for j,tf in enumerate(task['timeframes']):
                for key in('A','C','S'):self.assertEqual(score['per_tf'][tf]['binary'][key]['known_count'],stats['state_known_counts'][key][j])
                self.assertEqual([cell['known_count']for cell in score['per_tf'][tf]['continuous']],stats['known_counts'][j])
                self.assertEqual(score['per_tf'][tf]['geometry4']['count'],n)

# CPU-only joint mechanics use the existing valid synthetic packet and a tiny head graph.
class JointTrainingToy(torch.nn.Module):
    def __init__(self,stats):
        super().__init__();self.backbone=torch.nn.Module();self.backbone.encoder=torch.nn.Linear(1,3)
        self.readout=torch.nn.Module();self.readout.state=torch.nn.Module()
        tfs=('M5','M15','H1','H4','D1')
        self.readout.state.activity_heads=torch.nn.ModuleDict({tf:torch.nn.Linear(3,1)for tf in tfs})
        self.readout.state.side_heads=torch.nn.ModuleDict({tf:torch.nn.Linear(3,1)for tf in tfs})
        self.readout.certification=torch.nn.ModuleDict({tf:torch.nn.Linear(3,1)for tf in tfs})
        self.readout.path=torch.nn.ModuleDict({tf:torch.nn.Linear(3,7)for tf in tfs})
        self.register_buffer('joint_fit_rms_atr',torch.tensor(stats['fit_rms_atr_float64'],dtype=torch.float64))
        self.register_buffer('joint_known_counts',torch.tensor(stats['known_counts'],dtype=torch.int64))
        self.register_buffer('joint_state_known_counts',torch.tensor([stats['state_known_counts'][k]for k in('A','C','S')],dtype=torch.int64))
        self.register_buffer('prescales',torch.tensor(stats['factory_latent_prescales_float32'],dtype=torch.float32))
        self.research_objective={'model_function':worker.execution.JOINT_MODEL_FUNCTION,'horizon_minutes':[5,15,60,240,1440],'contract_sha256':'c'*64}
        with torch.no_grad():
            for j,tf in enumerate(tfs):
                for key,group in(('A',self.readout.state.activity_heads),('C',self.readout.certification),('S',self.readout.state.side_heads)):
                    group[tf].weight.zero_();group[tf].bias.copy_(torch.tensor([stats['state_factory_logits_float32'][key][j]],dtype=torch.float32))
                self.readout.path[tf].weight.zero_();self.readout.path[tf].bias.copy_(torch.tensor(stats['factory_dimensionless_bias_float32'][j],dtype=torch.float32))
    def forward(self,x):
        from gx1.models.native_m5_low_adverse_mean_v1 import decode_latents
        hidden=self.backbone.encoder(x);tfs=('M5','M15','H1','H4','D1')
        result={key:torch.cat([group[tf](hidden)for tf in tfs],dim=1)for key,group in
            (('activity_logits',self.readout.state.activity_heads),('certifiability_logits',self.readout.certification),('side_logits',self.readout.state.side_heads))}
        result['joint_path_mean_atr']=torch.stack([decode_latents(self.readout.path[tf](hidden)*self.prescales[j])for j,tf in enumerate(tfs)],dim=1)
        result['joint_path_prediction_valid']=torch.ones_like(result['joint_path_mean_atr'],dtype=torch.bool);return result
    def trainable_named_parameters(self):return list(self.named_parameters())
    def trainable_parameters(self):return list(self.parameters())


def joint_training_context():
    from tests.test_native_m5_low_adverse_targets_v1 import _joint_qualified
    def unknown(raw):raw['terminal_observed'][0,2]=False;raw['path_observed'][1,3]=False;raw['scale_known'][2,4]=False
    task,cert,stats,target,_,_=_joint_qualified(raw_change=unknown)
    return {'joint':True,'target':target,'task':task,'statistics':stats,'rows':task['rows'],
        'normalization':{},'input_binding':{},'x':torch.arange(1,task['rows']+1,dtype=torch.float32)[:,None]/100}


def joint_null_context(ctx):
    ctx=copy.deepcopy(ctx);truth=ctx['target']['state_truth']
    for key,value in truth.items():
        if isinstance(value,np.ndarray):
            value.flags.writeable=True
            if value.dtype==np.bool_:value[:]=False
            elif key in('target_start_ns','validity_ns'):value[:]=-1
    for key in('target_atr','target_mask','target_available_ns'):ctx['target'][key].flags.writeable=True
    ctx['target']['target_atr'][:]=np.nan;ctx['target']['target_mask'][:]=False;ctx['target']['target_available_ns'][:]=-1
    return ctx


def joint_training_counts(role='warm'):
    return dict.fromkeys(worker.execution.TRAINING_CURRENT_LIMITS[role],0)


def joint_training_plan(role,ctx,model):
    return {'model_function':worker.execution.JOINT_MODEL_FUNCTION,'schema_version':worker.execution.JOINT_TRAINING_SCHEMA,
        'role':role,'name':worker.execution.JOINT_TRAINING_NAMES[role],'recipe':worker.execution.RECIPE,'architecture':{},
        'source_owners':{'synthetic.py':'a'*64},'metadata':{'model_contract':model.research_objective,
            'batch_support':ctx['statistics']['prefit_batch_support'],'runtime':{'library_versions':{},'gpu':{}}},
        'inputs':{k:fake_ref('/synthetic/'+k+'.json')for k in('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics','initial_result')}}


class JointWarmColdWorkerTests(unittest.TestCase):
    def test_joint_schedule_first_and_tail_only_and_no_scientific_role(self):
        ctx=joint_training_context();model=JointTrainingToy(ctx['statistics'])
        for role in('warm','cold'):
            plan=joint_training_plan(role,ctx,model);schedule=worker._training_schedule(plan)
            self.assertEqual(schedule['qualification_batch_order'],[0,2]);self.assertEqual(schedule['logical_batches'],2);self.assertEqual(schedule['tail_rows'],22);self.assertEqual(schedule['update_flags'],[True,True])
            trajectory=worker._training_trajectory(plan,model,ctx);self.assertEqual(trajectory['schema_version'],worker.execution.JOINT_TRAINING_SCHEMA+'_trajectory');self.assertEqual(trajectory['TRAIN_issue_ns_sha256'],worker.base.digest(ctx['target']['issue_ns']))
        with self.assertRaises(ValueError):worker._joint_training_schedule({**plan,'role':'scientific'})
    def test_real_joint_loss_immutable_constants_fixed_M_tail_and_wholly_unknown_skip(self):
        torch.manual_seed(7);ctx=joint_training_context();model=JointTrainingToy(ctx['statistics']);ctx['joint_loss_context']=worker._joint_loss_context(model,ctx)
        self.assertIs(ctx['joint_loss_context']['fit_rms_atr'],model.joint_fit_rms_atr);self.assertIs(ctx['joint_loss_context']['train_state_known_counts'],model.joint_state_known_counts)
        optimizer=torch.optim.AdamW(model.trainable_parameters(),**worker.execution.RECIPE['optimizer']);counts=joint_training_counts()
        for logical,take in enumerate((np.arange(96),np.arange(192,214))):
            record=worker.training_step(model,optimizer,ctx,take,counts,logical=logical,canonical=(0,2)[logical],forward=toy_forward)
            numerator=sum(sum(v)for v in record['state_loss_sums'].values())+float(np.asarray(record['normalized_squared_sums']).sum())
            self.assertAlmostEqual(record['loss'],(214/96)*numerator/ctx['statistics']['global_TRAIN_M'],places=12)
            self.assertEqual(record['frozen_TRAIN_M'],ctx['statistics']['global_TRAIN_M']);self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual((counts['optimizer_updates'],counts['backward_calls']),(2,2))
        null=joint_null_context(ctx);before=(state(model),core.state_sha(optimizer.state_dict()))
        with patch.object(optimizer,'step',wraps=optimizer.step)as step,patch('torch.nn.utils.clip_grad_norm_')as clip:
            record=worker.training_step(model,optimizer,null,np.arange(22),counts,logical=2,canonical=2,forward=toy_forward);step.assert_not_called();clip.assert_not_called()
        self.assertFalse(record['optimizer_update_applied']);self.assertEqual(counts['all_null_batches'],1);self.assertEqual(before,(state(model),core.state_sha(optimizer.state_dict())))
    def test_joint_probe_real_loss_all50_oracle_offmask_zero_and_nonmutation(self):
        torch.manual_seed(7);ctx=joint_training_context();model=JointTrainingToy(ctx['statistics']);ctx['joint_loss_context']=worker._joint_loss_context(model,ctx);optimizer=torch.optim.AdamW(model.trainable_parameters(),**worker.execution.RECIPE['optimizer']);counts=joint_training_counts()
        for i,take in enumerate((np.arange(96),np.arange(192,214))):worker.training_step(model,optimizer,ctx,take,counts,logical=i,canonical=(0,2)[i],forward=toy_forward)
        before=(state(model),core.state_sha(optimizer.state_dict()))
        with patch.object(worker,'_forward',side_effect=toy_forward),patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={}):report=worker._training_gradient_probe(model,optimizer,ctx,counts)
        self.assertEqual(before,(state(model),core.state_sha(optimizer.state_dict())));self.assertTrue(report['outside_support_direct_gradients_zero']);self.assertTrue(all(v['within_F32_roundoff_bound']for v in report['F64_derivative_oracle']))
        self.assertEqual(np.asarray(report['nonzero_direct_gradient_counts']['joint_path_mean_atr']).shape,(5,7));self.assertEqual(set(report['readout_weight_gradient_norm2']),{'A','C','S','path_q'})
        self.assertGreater(report['parameter_gradient_witness']['encoder_data_gradient_L2'],0);self.assertEqual((counts['NN_forwards'],counts['forward_rows'],counts['backward_calls'],counts['direct_loss_autograd_calls']),(3,214,3,1))
    def test_probe_rejects_injected_offmask_gradient_and_wrong_loss_derivative(self):
        torch.manual_seed(7);ctx=joint_training_context();model=JointTrainingToy(ctx['statistics']);ctx['joint_loss_context']=worker._joint_loss_context(model,ctx);optimizer=torch.optim.AdamW(model.trainable_parameters(),**worker.execution.RECIPE['optimizer']);counts=joint_training_counts()
        for i,take in enumerate((np.arange(96),np.arange(192,214))):worker.training_step(model,optimizer,ctx,take,counts,logical=i,canonical=i,forward=toy_forward)
        real=worker._joint_components;before=(state(model),core.state_sha(optimizer.state_dict()))
        for mode,reason in(('offmask','JOINT_FINITE_OFFMASK'),('scaled','JOINT_F64_DIRECT_DERIVATIVE_ORACLE')):
            def poison(out,context,take):
                packet=real(out,context,take)
                if mode=='offmask':packet['loss']=packet['loss']+out['certifiability_logits'][0,0]
                else:packet['loss']=2*packet['loss']
                return packet
            with patch.object(worker,'_forward',side_effect=toy_forward),patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={}),patch.object(worker,'_joint_components',side_effect=poison):
                with self.assertRaisesRegex(ValueError,reason):worker._training_gradient_probe(model,optimizer,ctx,joint_training_counts())
            self.assertEqual(before,(state(model),core.state_sha(optimizer.state_dict())))
    def test_null_joint_probe_does_not_invent_backward_or_encoder_contact(self):
        ctx=joint_training_context();model=JointTrainingToy(ctx['statistics']);ctx['joint_loss_context']=worker._joint_loss_context(model,ctx);null=joint_null_context(ctx);optimizer=torch.optim.AdamW(model.trainable_parameters(),**worker.execution.RECIPE['optimizer']);counts=joint_training_counts()
        with patch.object(worker,'_forward',side_effect=toy_forward),patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={}):report=worker._training_gradient_probe(model,optimizer,null,counts)
        self.assertFalse(report['probe_has_risk']);self.assertEqual(report['parameter_gradient_witness']['encoder_data_gradient_L2'],0);self.assertEqual((counts['backward_calls'],counts['direct_loss_autograd_calls']),(0,0))
    def test_common_execute_fresh_factory_and_own_cold_full10_next_tail_bitexact(self):
        from gx1.models import native_m5_low_adverse_mean_v1 as joint
        ctx=joint_training_context();torch.manual_seed(7);template=JointTrainingToy(ctx['statistics']);plan=joint_training_plan('warm',ctx,template);names=[n for n,_ in template.trainable_named_parameters()]
        factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':template.research_objective,'factory_state':state(template),'outside':{},'optimizer_parameter_names':names}
        docs={'initial_result':{'factory':factory},'task_contract':{},'target_certificate':{},'fit_statistics':{}};saved={};origin=fake_ref('/synthetic/WARM_PLAN.json')
        def seed(plan):torch.manual_seed(7);return {}
        def build(**kw):return JointTrainingToy(ctx['statistics'])
        def rng():return {'torch_cpu':torch.get_rng_state(),'torch_cuda':[]}
        def restore_rng(v):torch.set_rng_state(v['torch_cpu'])
        def checkpoint(model,optimizer,trajectory,origin,cursor,steps,scores,runtime,root,name,counts):
            value=copy.deepcopy(train.make_checkpoint(model,optimizer,trajectory=trajectory,original_plan_ref=origin,lane='qualification',cursor=cursor,steps=copy.deepcopy(steps),scores=scores,producer_runtime=runtime,optimizer_parameter_names=names));saved[name]=value
            receipt={'plan':origin,'checkpoint':fake_ref(root/(name+'.pt')),'cursor':cursor,'proof':train.checkpoint_proof(value),'outside':{},'parent_process':{'pid':101}}
            for key in('checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips'):counts[key]+=1
            return {'checkpoint':receipt['checkpoint'],'receipt':fake_ref(root/(name+'_RECEIPT.json')),'receipt_document':receipt}
        with patch.object(worker,'_context',return_value=ctx),patch.object(core,'future_cuda_seed_and_runtime',side_effect=seed),patch.object(joint,'build_joint_model',side_effect=build)as builder,patch.object(first_hit,'build_model')as legacy,patch.object(first_hit,'build_first_side_model')as side,patch.object(worker,'_forward',side_effect=toy_forward),patch.object(worker,'_state',side_effect=state),patch.object(worker,'_outside',return_value={}),patch.object(core,'training_rng',side_effect=rng),patch.object(core,'restore_training_rng',side_effect=restore_rng),patch.object(train,'runtime_compatible',return_value=True),patch.object(worker.previous,'_checkpoint',side_effect=checkpoint),patch.object(core,'require_checkpoint_parent_stopped'),patch.object(core,'checkpoint_process_identity',return_value={'pid':202}):
            warm_counts=joint_training_counts();warm=worker._execute_training(plan,origin,Path('/synthetic/warm'),docs,warm_counts)
            self.assertEqual([v['rows']for v in warm['steps']],[96,22]);self.assertEqual(set(warm['checkpoints']),{'CURSOR001','REFERENCE_CURSOR002'});self.assertEqual((warm_counts['optimizer_updates'],warm_counts['NN_forwards']),(2,3));self.assertEqual(builder.call_count,1);legacy.assert_not_called();side.assert_not_called()
            cold=joint_training_plan('cold',ctx,template);cold['inputs'].update(restore_plan=origin,restore_checkpoint=warm['checkpoints']['CURSOR001']['checkpoint']);cold_docs={**docs,'restore_receipt':warm['checkpoints']['CURSOR001']['receipt_document'],'reference_receipt':warm['checkpoints']['REFERENCE_CURSOR002']['receipt_document']}
            with patch.object(worker.base,'ref',return_value=cold['inputs']['restore_checkpoint']),patch.object(torch,'load',return_value=copy.deepcopy(saved['CURSOR001'])):
                cold_counts=joint_training_counts('cold');replay=worker._execute_training(cold,fake_ref('/synthetic/COLD_PLAN.json'),Path('/synthetic/cold'),cold_docs,cold_counts)
            self.assertEqual(train.checkpoint_proof(saved['REFERENCE_CURSOR002']),train.checkpoint_proof(saved['REPLAYED_CURSOR002']));self.assertTrue(replay['cold_parity']['full10_bitexact']);self.assertEqual((cold_counts['optimizer_updates'],cold_counts['NN_forwards'],cold_counts['forward_rows'],cold_counts['model_restores']),(1,1,22,1));self.assertFalse(replay['old_weights_loaded'])
            bad=copy.deepcopy(docs);bad['initial_result']['factory']['authority']='WRONG'
            with patch.object(torch.optim,'AdamW')as optimizer:
                with self.assertRaisesRegex(ValueError,'FRESH_FACTORY_EQUAL_OWN_INITIAL'):worker._execute_training(plan,origin,Path('/synthetic/bad'),bad,joint_training_counts())
                optimizer.assert_not_called()
    def test_joint_training_preflight_consumes_no_factory_claim_or_payload(self):
        for role,name in worker.execution.JOINT_TRAINING_NAMES.items():
            plan={'role':role};bound={'plan_value':plan,'output_root':'/synthetic/'+name,'plan':fake_ref('/synthetic/'+name+'_PLAN.json')}
            with patch.object(worker,'_FIREWALL',{'denied_attempts':0}),patch.object(worker,'_inspect_training',return_value=bound),patch.object(worker.execution,'require_training_execution',return_value={}),patch.object(worker,'_execute_training')as execute,patch.object(worker.base,'publish_json')as publish,patch.object(Path,'mkdir')as mkdir:
                report=worker.run(Path(bound['plan']['path']),'1'*64,preflight=True);self.assertEqual(report['status'],'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL');execute.assert_not_called();publish.assert_not_called();mkdir.assert_not_called()
    def test_joint_own_INITIAL_metadata_and_cold_receipt_chain_fail_before_payload(self):
        scope=worker.base.read(worker.execution.JOINT_TRAINING_SCOPE);initial_plan=worker.base.read(scope['own_INITIAL']['plan']);initial=worker.base.read(scope['own_INITIAL']['result']);terminal=worker.base.read(scope['own_INITIAL']['terminal']);spec=initial_plan['metadata']['model_contract']
        plan=copy.deepcopy(initial_plan);plan.update(role='warm',name=worker.execution.JOINT_TRAINING_NAMES['warm'],schema_version=worker.execution.JOINT_TRAINING_SCHEMA)
        plan['inputs'].update(scope_authorization=worker.execution.JOINT_TRAINING_SCOPE,recipe_reference=scope['own_INITIAL']['plan'],initial_result=scope['own_INITIAL']['result'],initial_terminal=scope['own_INITIAL']['terminal']);plan['existing_input_physical_backup']['own_INITIAL_FINAL']=scope['own_INITIAL']['physical_preservation']['FINAL']
        docs={'scope_authorization':scope,'recipe_reference':initial_plan,'initial_result':initial,'initial_terminal':terminal}
        with patch.object(old,'decode_npz')as decode:
            self.assertEqual(worker._joint_training_prerequisites(plan,docs,spec),[plan['inputs']['initial_result'],plan['inputs']['initial_terminal']]);decode.assert_not_called()
            for key,value in(('claim',fake_ref('/wrong/CLAIM.json')),('result',fake_ref('/wrong/RESULT.json'))):
                bad=copy.deepcopy(docs);bad['initial_terminal'][key]=value
                with self.assertRaisesRegex(ValueError,'JOINT_TRAINING_QUALIFIED_INITIAL'):worker._joint_training_prerequisites(plan,bad,spec)
            bad=copy.deepcopy(docs);bad['initial_result']['readout']['actual_device_50_outputs_match_factory_exactly']=False
            with self.assertRaisesRegex(ValueError,'JOINT_TRAINING_QUALIFIED_INITIAL'):worker._joint_training_prerequisites(plan,bad,spec)
            warm=copy.deepcopy(plan);cold=copy.deepcopy(plan);cold.update(role='cold',name=worker.execution.JOINT_TRAINING_NAMES['cold']);root=Path('/synthetic/ownWARM');origin=fake_ref(root/'PLAN.json')
            cold['inputs'].update({k:fake_ref(root/name)for k,name in(('restore_plan','PLAN.json'),('restore_result','RESULT.json'),('restore_terminal','TERMINAL.json'),('restore_receipt','CURSOR001_RECEIPT.json'),('reference_receipt','REFERENCE_CURSOR002_RECEIPT.json'),('restore_checkpoint','CURSOR001.pt'))})
            cr={'plan':origin,'cursor':1,'checkpoint':cold['inputs']['restore_checkpoint']};rr={'plan':origin,'cursor':2,'checkpoint':fake_ref(root/'REFERENCE_CURSOR002.pt')}
            wr={'role':'warm','complete':True,'test_data_used':False,'training_performed':True,'old_weights_loaded':False,'factory':initial['factory'],'plan':origin,'claim':fake_ref(root/'CLAIM.json'),'counts':{'optimizer_updates':2},**{k:True for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged')},'checkpoints':{'CURSOR001':{'checkpoint':cr['checkpoint'],'receipt':cold['inputs']['restore_receipt']},'REFERENCE_CURSOR002':{'checkpoint':rr['checkpoint'],'receipt':cold['inputs']['reference_receipt']}}}
            wt={'status':'COMPLETE','exit_code':0,'test_data_used':False,'plan':origin,'claim':wr['claim'],'result':cold['inputs']['restore_result']}
            cold_docs={**docs,'restore_plan':warm,'restore_result':wr,'restore_terminal':wt,'restore_receipt':cr,'reference_receipt':rr}
            self.assertEqual(len(worker._joint_training_prerequisites(cold,cold_docs,spec)),3)
            for obj,key,value in((wt,'claim',fake_ref('/wrong/CLAIM.json')),(rr,'cursor',1),(rr,'checkpoint',fake_ref('/wrong/CURSOR.pt')),(wr,'factory',{})):
                oldvalue=obj[key];obj[key]=value
                try:
                    with self.assertRaisesRegex(ValueError,'JOINT_COLD_OWN_WARM_FULL10_LINEAGE'):worker._joint_training_prerequisites(cold,cold_docs,spec)
                finally:obj[key]=oldvalue
            decode.assert_not_called()


def test_direction_full_day_worker_identity_uses_real_execution_owner():
    from gx1.contracts import native_m5_first_hit_opportunity_execution_v1 as execution
    assert worker.DIRECTION_PATH_SCOPE is execution.DIRECTION_PATH_SCOPE
    assert worker.DIRECTION_PATH_NAMES is execution.DIRECTION_PATH_NAMES
    assert worker.DIRECTION_PATH_SCHEMA==execution.DIRECTION_PATH_SCHEMA=='gx1_native_m5_direction_full_day_v1_plan'
    assert worker.DIRECTION_PATH_MODEL_FUNCTION==execution.DIRECTION_PATH_MODEL_FUNCTION=='native_m5_direction_full_day'
    assert Path(worker.DIRECTION_PATH_SCOPE['path']).name=='M5_DIRECTION_FULL_DAY_SOURCE_20261210_001_SCOPE.json'
    assert worker.DIRECTION_PATH_NAMES=={'data':'M5_DIRECTION_FULL_DAY_DATA_20261210_001',
        'initial':'M5_DIRECTION_FULL_DAY_INITIAL_20261210_001'}
