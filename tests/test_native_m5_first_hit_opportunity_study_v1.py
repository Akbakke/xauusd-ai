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
    def test_actual_metadata_contract_preflight_without_payload_or_factory(self):
        scope,plan,binding,docs,q,policy=metadata();original=worker.base.read;pref=fake_ref(worker.base.POLICY);original_ref=worker.base.ref
        def read(v):
            if v==plan['source_qualification']:return q
            if v==pref:return policy
            return original(v)
        def git(*args):return 'work/gx1-current'if args==('branch','--show-current')else plan['source_commit']if args==('rev-parse','HEAD')else''
        with patch.object(worker.execution,'launch_facts',return_value={'output_root':plan['output_root']}),patch.object(worker.execution,'read_plan',return_value=plan),patch.object(worker.previous,'payload_guard',return_value={'physical_payload_opens':{}}),patch.object(worker.previous,'_physical_backups'),patch.object(worker.base,'git',side_effect=git),patch.object(worker.base,'read',side_effect=read),patch.object(worker.base,'ref',side_effect=lambda path:pref if Path(path)==worker.base.POLICY else original_ref(path)),patch('gx1.audit.qualify_native_m5_full_gc_direction_v1.collect_future_cuda_runtime_metadata',return_value=plan['metadata']['runtime']),patch('gx1.audit.qualify_native_m5_full_gc_direction_v1.future_cuda_runtime_matches'),patch.object(first_hit,'build_model')as factory:
            bound=worker.inspect(Path(binding['path']),binding['sha256'],admitted=False);self.assertTrue(bound['preflight']);self.assertEqual(bound['documents']['target_certificate']['array_headers'],docs['target_certificate']['array_headers']);factory.assert_not_called()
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
    def test_INITIAL_reconstruction_and_single_final_entrypoint_stub(self):
        source=(R/worker.SELF).read_text();prefix=source.split('\n# BEGIN exact first-hit training extension;')[0];restored=prefix+"if __name__=='__main__':main()\n";self.assertEqual(hashlib.sha256(restored.encode()).hexdigest(),'7791d6d8a166a317ea27f7cffbd5259221aaa76fcc125a53d8761f290de4f709')
        initial_tests=Path(__file__).read_text().split('\n# Training-only qualification:')[0];self.assertEqual(hashlib.sha256(initial_tests.encode()).hexdigest(),'5a221947c6d76d42554f30cc560ec7425b9195fb798d03289df4d3fa5f6f50b2')
        tree=ast.parse(source);guards=[n for n in tree.body if isinstance(n,ast.If)and any(isinstance(x,ast.Call)and isinstance(x.func,ast.Name)and x.func.id=='main'for x in ast.walk(n))];self.assertEqual(len(guards),1);self.assertGreater(guards[0].lineno,max(n.lineno for n in tree.body if isinstance(n,ast.FunctionDef)));calls=[];exec(compile(ast.Module(body=guards,type_ignores=[]),'<entrypoint-stub>','exec'),{'__name__':'__main__','main':lambda:calls.append(1)});self.assertEqual(calls,[1])
    def test_INITIAL_dispatch_still_delegates_without_training_authority(self):
        with patch.object(worker,'_initial_execute',return_value='INITIAL')as method:self.assertEqual(worker.execute({'schema_version':worker.SCHEMA},{},Path('/synthetic'),{},{}),'INITIAL');method.assert_called_once()
        with patch.object(worker,'_initial_run',return_value='INITIAL')as method:self.assertEqual(worker.run(Path('/synthetic/INITIAL_PLAN.json'),'1'*64,preflight=True),'INITIAL');method.assert_called_once()
    def test_training_actual_JSON_WARM_contract_no_payload_or_factory(self):
        _,plan,binding,docs,q,policy=training_metadata();original=worker.base.read;original_ref=worker.base.ref;pref=fake_ref(worker.base.POLICY)
        def read(v):return q if v==plan['source_qualification']else policy if v==pref else original(v)
        def git(*args):return 'work/gx1-current'if args==('branch','--show-current')else plan['source_commit']if args==('rev-parse','HEAD')else''
        with patch.object(worker.execution,'training_launch_facts',return_value={'output_root':plan['output_root']}),patch.object(worker.execution,'read_plan',return_value=plan),patch.object(worker.previous,'payload_guard',return_value={'physical_payload_opens':{}}),patch.object(worker.previous,'_physical_backups'),patch.object(worker.base,'git',side_effect=git),patch.object(worker.base,'read',side_effect=read),patch.object(worker.base,'ref',side_effect=lambda p:pref if Path(p)==worker.base.POLICY else original_ref(p)),patch.object(core,'collect_future_cuda_runtime_metadata',return_value=plan['metadata']['runtime']),patch.object(core,'future_cuda_runtime_matches'),patch.object(first_hit,'build_model')as factory:
            result=worker._inspect_training(Path(binding['path']),binding['sha256'],admitted=False);self.assertTrue(result['preflight']);self.assertEqual(len(plan['inputs']),15);factory.assert_not_called()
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
