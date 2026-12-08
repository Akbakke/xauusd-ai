"""Focused synthetic June worker tests; no genuine blobs/native model or CUDA."""
import ast,copy,hashlib,json,os,sys,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from gx1.audit import native_m5_first_hit_opportunity_frozen_eval_v1 as worker
from gx1.contracts import native_m5_first_hit_opportunity_frozen_eval_v1 as contract


def counts(role='data'):return dict.fromkeys(contract.role_limits(role,6024),0)
def tr(path):return {'path':str(path),'sha256':'1'*64}


def runtime_metadata_fixture(core):
    return {'schema_version':'gx1_native_future_state_cuda_runtime_proof_v1','status':'VERIFIED_IDLE_RUNTIME_CURRENT_BOOT',
        'observed_utc':'2026-12-07T00:00:00+00:00','source_commit':'a'*40,'wsl_boot_id':'synthetic-boot','physical_windows_boot_id':1,
        'library_versions':{'python':'synthetic','numpy':'synthetic','torch':'synthetic','torch_cuda':'synthetic','cudnn':1},
        'gpu':{'index':0,'uuid':core.FUTURE_CUDA_GPU_UUID,'name':'synthetic GPU','driver_version':'synthetic','total_memory_bytes':core.LARGER_VRAM_MAX+1},
        'idle':{'gpu_compute_processes':[],'current_project_model_processes':[]},'cuda_initialized':False,'no_model_or_checkpoint_opened':True}


def provider_fixture():
    from gx1.contracts import market_state_native_m5_feature_inputs_v1 as features
    from gx1.features import htf_features as htf
    n=2000;base=contract.LOWER_NS;tick=300_000_000_000;issue=base+np.arange(n,dtype=np.int64)*tick
    p=types.SimpleNamespace(issue_ns=issue,source_row=np.arange(n,dtype=np.int64),input_ready=np.ones(n,bool),tf_tails={},tf_times={},tf_source_rows={},tf_values={})
    p.surfaces={'signal':np.zeros((n,1),np.float32),'ctx_cont':np.zeros((n,1),np.float32),'ctx_cat':np.zeros((n,1),np.int64)}
    p._feature_positions=lambda x:np.asarray(x);p.input_binding=lambda norm:{'synthetic':True}
    p.readiness_report=lambda rows:{'input_not_ready':0,'failed_conditions':{'all':0}}
    p.support_report=lambda rows:{'surfaces':{'signal':{'physical_rows':len(rows),'observed_counts':[len(rows)]}}}
    for tf in features.TIMEFRAMES:
        p.tf_tails[tf]=np.arange(n,dtype=np.int64);p.tf_times[tf]=issue-int(htf.MULTI_TF_SHIFT[tf].value);p.tf_source_rows[tf]=np.arange(n,dtype=np.int64);p.tf_values[tf]=np.zeros((n,1),np.float32)
    norm={'ctx_cat':{'field_names':['state'],'domains':{'state':[0,1]}},'surfaces':{k:{}for k in('signal','ctx_cont',*('mtf_'+tf.lower()for tf in features.TIMEFRAMES))}}
    rows=np.array([1800,1801],np.int64);return p,issue[rows],rows,norm


class JuneFrozenWorkerTests(unittest.TestCase):
    def test_data_fresh_process_import_guard(self):
        with patch.object(worker.sys,'modules',{'torch':object()}):
            with self.assertRaisesRegex(RuntimeError,'DATA_FRESH_PROCESS_NO_TORCH'):worker._data_import_guard()
        hooks=[]
        with patch.object(worker.sys,'modules',{}),patch.object(worker.sys,'addaudithook',side_effect=hooks.append):worker._data_import_guard()
        hooks[0]('import',('numpy',))
        with self.assertRaises(PermissionError):hooks[0]('import',('torch',))

    def test_exact_provider_join_full_five_windows_and_frozen_domains(self):
        target='gx1.contracts.entry_model_native_input_normalization_v1.apply_surface_normalization'
        p,issue,rows,norm=provider_fixture()
        with patch(target)as apply:proof=worker._qualify_provider(p,issue,rows,norm,{'synthetic':True});self.assertTrue(apply.called)
        self.assertEqual(set(proof['causal_windows']),{'M5','M15','H1','H4','D1'});self.assertEqual(proof['rows'],2)
        for fault in('source_axis','not_ready','future_tail','nonconsecutive','category'):
            p,issue,rows,norm=provider_fixture()
            if fault=='source_axis':p.source_row[1800]+=1
            elif fault=='not_ready':p.input_ready[1800]=False
            elif fault=='future_tail':p.tf_times['H1'][1800]+=300_000_000_000
            elif fault=='nonconsecutive':p.tf_source_rows['H4'][1800]+=1
            else:p.surfaces['ctx_cat'][1800]=2
            with self.subTest(fault=fault),patch(target),self.assertRaises(RuntimeError):worker._qualify_provider(p,issue,rows,norm,{'synthetic':True})

    def test_native_loader_reads_exact64_without_future_fields_and_restores_numpy(self):
        from gx1.audit import native_m5_price_path_research_v1 as base
        fields=worker.RAW_FIELDS|{'future_'+str(i)for i in range(12)};arrays={k:np.arange(2,dtype=np.int64)for k in fields};shapes={k:[2]for k in fields}
        class Archive:
            files=list(fields)
            def __getitem__(self,key):return arrays[key]
            def close(self):pass
        original=lambda *a,**k:Archive()
        plan={'inputs':{'raw_tape':tr('/synthetic/raw.npz')}};docs={'raw_result':{'report':{'array_shapes':shapes,'source_first_bar_ns':1}},'raw_plan':{'source_spec':{'issue_start_ns':1}}}
        def load(plan):
            with worker.np.load('/synthetic/raw.npz',allow_pickle=False)as a:
                for key in sorted(worker.RAW_FIELDS):
                    if not key.endswith('_row')or key=='source_row':a[key]
            return 'tape'
        with patch.object(worker.np,'load',original),patch.object(base,'load_tape',side_effect=load):
            c=counts();self.assertEqual(worker._load_tape(plan,docs,c),'tape');self.assertIs(worker.np.load,original);self.assertEqual(c['raw_arrays_decoded'],64)
        def fail(plan):raise RuntimeError('stop')
        with patch.object(worker.np,'load',original),patch.object(base,'load_tape',side_effect=fail):
            with self.assertRaisesRegex(RuntimeError,'stop'):worker._load_tape(plan,docs,counts())
            self.assertIs(worker.np.load,original)

    def test_all_registered_June_issues_are_required_without_readiness_filter(self):
        from gx1.contracts import native_m5_horizon_path_targets_v1 as horizons
        plan={'inputs':{}};docs={'raw_result':{'report':{'fact_period_rows':{'reused_development_VAL_2026_06':6024}}},'normalization':{},'input_binding':{}}
        for n in(6023,6024):
            tape=types.SimpleNamespace(issue_ns=contract.LOWER_NS+np.arange(n,dtype=np.int64)*300_000_000_000,source_row=np.arange(n,dtype=np.int64))
            with patch.object(worker,'_load_provider',return_value=object()),patch.object(worker,'_load_tape',return_value=tape),patch.object(worker,'_qualify_provider',return_value={})as qualify,patch.object(horizons,'gather_horizon_path',side_effect=RuntimeError('ALL6024_REACHED'))as gather:
                with self.assertRaisesRegex(RuntimeError,'ALL6024_REACHED'if n==6024 else'ALL_REGISTERED_JUNE_MEMBERSHIP_NO_FILTER'):worker.materialize(plan,Path('/synthetic'),docs,counts())
                self.assertEqual(qualify.call_count,int(n==6024));self.assertEqual(gather.call_count,int(n==6024))
                if n==6024:self.assertEqual(len(gather.call_args.args[1]),6024)

    def test_nan_safe_target_publication_is_single_derive_compatible_in_memory(self):
        from gx1.contracts import immutable_event_authority_v1 as immutable
        values={'issue_ns':np.array([1],np.int64),'unknown':np.array([np.nan],np.float64)};saved={};original=np.load;root=Path('/synthetic')
        def publish(path,raw):saved[str(path)]=raw
        def reference(path):return {'path':str(path),'sha256':hashlib.sha256(saved[str(path)]).hexdigest()}
        def load(path,*args,**kwargs):return original(worker.io.BytesIO(saved[str(path)])if isinstance(path,Path)else path,*args,**kwargs)
        with patch.object(immutable,'_publish_bytes',side_effect=publish),patch.object(worker,'ref',side_effect=reference),patch.object(worker.np,'load',side_effect=load):
            c=counts();binding=worker._publish_target_npz(root,'DEV_JUNE_TARGETS.npz',values,c)
        self.assertEqual(binding,reference(root/'DEV_JUNE_TARGETS.npz'));self.assertTrue(np.isnan(values['unknown'][0]));self.assertEqual([c[k]for k in('target_archive_writes','target_archive_readbacks','target_prepublication_validations')],[1,1,1])

    def test_payload_firewall_preclaim_input_write_and_own_staging(self):
        plan={'role':'data','output_root':'/synthetic/root','inputs':{'feature_archive':tr('/synthetic/features.npz'),'raw_tape':tr('/synthetic/raw.npz')},'output_names':['DEV_JUNE_TARGETS.npz']};hooks=[]
        with patch.object(worker.sys,'addaudithook',side_effect=hooks.append):guard=worker.payload_guard(plan)
        audit=hooks[0]
        with self.assertRaises(PermissionError):audit('open',('/synthetic/raw.npz','r',0))
        guard['enabled']=True;audit('open',('/synthetic/raw.npz','r',0))
        with self.assertRaises(PermissionError):audit('open',('/synthetic/raw.npz','wb',os.O_WRONLY))
        with self.assertRaises(PermissionError):audit('open',('/synthetic/other.npz','r',0))
        flags=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0)
        audit('open',('/synthetic/root/.DEV_JUNE_TARGETS.npz.staging.'+'a'*32,None,flags));self.assertEqual(guard['physical_payload_opens']['/synthetic/root/DEV_JUNE_TARGETS.npz'],1)

    def test_model_only_full10_restore_cpu_toy_has_no_optimizer_and_preserves_modes(self):
        import torch
        from gx1.audit import native_future_state_training_v1 as train
        from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
        from gx1.audit import native_m5_first_hit_opportunity_study_v1 as first
        class Tiny(torch.nn.Module):
            def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.tensor([1.]));self.register_buffer('fixed',torch.tensor([3.]))
            def trainable_named_parameters(self):return self.named_parameters()
        runtime=runtime_metadata_fixture(core)
        model=Tiny();state={k:v.detach().clone()for k,v in model.state_dict().items()};state['weight'].fill_(2.);trajectory={'schedule':{'synthetic':True},'runtime_compatibility':{k:runtime[k]for k in('library_versions','gpu')},'optimizer_parameter_names':['weight']};binding=tr('/synthetic/SCI_PLAN.json')
        checkpoint={'schema_version':'gx1_native_future_state_training_checkpoint_v1','trajectory':trajectory,'producer':{'original_plan':binding},'position':{'cursor':3694},'model_state':state,'optimizer_state':{},'scheduler_state':None,'rng_state':{},'training':True,'optimizer_parameter_names':['weight'],'steps':[None]*3694,'scores':{}}
        proof=train.checkpoint_proof(checkpoint);docs={'checkpoint_receipt':{'proof':proof,'outside':{'same':True}}};plan={'inputs':{'parent_scientific_plan':binding,'checkpoint':tr('/synthetic/FINAL003694.pt'),'target_extraction_compatibility':tr('/synthetic/proof.json')}}
        with patch.object(worker,'_checkpoint_trajectory',return_value=trajectory),patch.object(train,'position',return_value={'cursor':3694}),patch.object(core,'training_rng',return_value={}),patch.object(first,'_outside',return_value={'same':True}),patch.object(torch.optim,'AdamW',side_effect=AssertionError('NO_OPTIMIZER')):
            result=worker.restore_frozen(model,checkpoint,plan,docs,runtime);self.assertFalse(result['optimizer_constructed_or_restored']);self.assertTrue(model.training);self.assertEqual(model.weight.item(),2.);self.assertEqual(train.checkpoint_proof(checkpoint),proof)
            bad=copy.deepcopy(checkpoint);bad['optimizer_state']={'corruption':1}
            with self.assertRaisesRegex(RuntimeError,'AUTHENTIC_ALL10_BEFORE_MODEL_COPY'):worker.restore_frozen(model,bad,plan,docs,runtime)
            with patch.object(model,'load_state_dict',side_effect=AssertionError('NO_MODEL_COPY_BEFORE_REAL_SCHEMA')):
                with self.assertRaisesRegex(ValueError,'FUTURE_CUDA_RUNTIME_SCHEMA'):worker.restore_frozen(model,checkpoint,plan,docs,{'device':'cuda:0','gpu':runtime['gpu']})

    def test_frozen_caller_routes_full_metadata_to_real_validator_before_forward(self):
        import torch
        from gx1.audit import native_future_state_training_v1 as train
        from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
        from gx1.audit import native_m5_first_hit_opportunity_study_v1 as first
        from gx1.models import native_m5_first_hit_opportunity_v1 as model_owner
        runtime=runtime_metadata_fixture(core);original={k:runtime[k]for k in('library_versions','gpu')}
        active={'CUBLAS_WORKSPACE_CONFIG':':4096:8','deterministic_algorithms':True,'cudnn_deterministic':True,
            'cudnn_benchmark':False,'matmul_allow_tf32':False,'cudnn_allow_tf32':False,'autocast':False,
            'parameter_dtype':'float32','device':'cuda:0','gpu':runtime['gpu'],'cuda_usable_memory_bytes':runtime['gpu']['total_memory_bytes']}
        with self.assertRaisesRegex(ValueError,'FUTURE_CUDA_RUNTIME_SCHEMA'):train.runtime_compatible(original,active)
        class BeforeForward(Exception):pass
        model=types.SimpleNamespace(research_objective={'synthetic':'contract'},trainable_named_parameters=lambda:iter(()))
        factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':model.research_objective,
            'factory_state':{'fixture':True},'outside':{'same':True},'optimizer_parameter_names':[]}
        checkpoint={'in_memory_only':True};binding=tr('/synthetic/FINAL003694.pt')
        plan={'metadata':{'runtime':runtime},'inputs':{'checkpoint':binding},'architecture':{}}
        docs={k:{}for k in('normalization','input_binding','task_contract','target_certificate','fit_statistics')}
        docs.update(initial_result={'factory':factory},checkpoint_receipt={'parent_process':{}})
        def validate_then_stop(model_arg,checkpoint_arg,plan_arg,docs_arg,current_runtime):
            self.assertIs(checkpoint_arg,checkpoint);train.runtime_compatible(original,current_runtime)
            self.assertIs(current_runtime,runtime);raise BeforeForward()
        before=torch.cuda.is_initialized();c=counts('frozen')
        with patch.object(worker,'qualify_context',return_value=({},{})),patch.object(core,'future_cuda_seed_and_runtime',return_value=active),patch.object(model_owner,'build_model',return_value=model),patch.object(first,'_state',return_value={'fixture':True}),patch.object(first,'_outside',return_value={'same':True}),patch.object(core,'require_checkpoint_parent_stopped'),patch.object(worker,'ref',return_value=binding),patch.object(torch,'load',return_value=checkpoint),patch.object(worker,'restore_frozen',side_effect=validate_then_stop)as restore,patch.object(first,'_forward',side_effect=AssertionError('NO_FORWARD')),patch.object(worker,'publish',side_effect=AssertionError('NO_PUBLICATION')):
            with self.assertRaises(BeforeForward):worker.frozen_inference(plan,Path('/synthetic'),docs,c)
        self.assertEqual(restore.call_count,1);self.assertEqual(c['NN_forwards'],0);self.assertEqual(c['optimizer_updates'],0)
        self.assertEqual(torch.cuda.is_initialized(),before)

    def test_each_actual_DEV_batch_support_checked_before_TRAIN_loss_SUMS(self):
        from gx1.audit import native_m5_first_hit_opportunity_study_v1 as first
        target={'risk_end_lead':np.array([[1,1]],np.int16),'event_lead':np.array([[1,1]],np.int16)};stats={'hazard_exposure_counts':[[1,1]for _ in range(48)],'event_counts':[[1,1]for _ in range(48)]};ctx={'target':target,'statistics':stats,'declared_open':np.ones((1,48),bool)}
        with patch.object(first,'_components',return_value='SUMS')as components:self.assertEqual(worker._batch_components({},ctx,np.array([0])),'SUMS');self.assertEqual(components.call_count,1)
        stats['event_counts'][0][0]=0
        with patch.object(first,'_components',side_effect=AssertionError('must reject first')):
            with self.assertRaisesRegex(RuntimeError,'EACH_ACTUAL_DEV_BATCH_WITHIN_FROZEN_TRAIN_SUPPORT'):worker._batch_components({},ctx,np.array([0]))

    def test_normative_development_node_and_each_literal_role_gate(self):
        self.assertEqual(worker.NODE,'development_control')
        for role in('data','frozen'):
            stage=contract.NAMES[role].lower();binding=tr('/synthetic/PLAN.json');q=tr('/synthetic/Q.json');plan={'role':role,'stage':stage,'source_qualification':q,'operator':tr('/synthetic/worker.py'),'source_commit':'a'*40,'source_owners':{'worker':'1'*64}}
            qdoc={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','operator':plan['operator'],'source_commit':plan['source_commit'],'scope_authorization':worker.SCOPE,'source_owner_scopes':{worker.SCHEMA:plan['source_owners']}}
            gate={'status':'PREPARED_NOT_ADMITTED','plan':binding,'source_qualification':q,'execution_authorized':False,'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':0};gate.update({k:False for k in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized','TEST_authorized','relaunch_authorized')})
            node={'scope_authorization':worker.SCOPE,'source_preparation_authorized':True,'source_qualification':q,'jobs':{role:{'role':role,'stage':stage,'plan':binding}}};policy={k:False for k in worker.FLAGS};policy[stage]=gate;policy['current_work']={'direction_low_adverse_work':{'multi_hour_path_alignment':{'first_hit_learning_task':{worker.NODE:node}}}}
            with patch.object(worker,'_read',return_value=qdoc):
                worker.validate_gate(policy,plan,binding,admitted=False);node['jobs'][role]['role']='initial'
                with self.assertRaisesRegex(RuntimeError,'NORMATIVE_SCOPE_ROLE_JOB'):worker.validate_gate(policy,plan,binding,admitted=False)

    def test_preflight_has_no_claim_payload_model_or_output(self):
        for role in('data','frozen'):
            bound={'plan_value':{'role':role},'plan':tr('/synthetic/PLAN.json')}
            with patch.object(worker,'_DIRECTION_FIREWALL',{'denied_attempts':0}),patch.object(worker,'inspect',return_value=bound),patch.object(contract,'require_execution',return_value={}),patch.object(worker,'publish',side_effect=AssertionError('NO_PUBLISH')):
                result=worker.run('/synthetic/PLAN.json','1'*64,preflight=True);self.assertEqual(result['status'],'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL')

    def test_actual_JSON_DATA_contract_and_original_checkpoint_compatibility_metadata_only(self):
        scope=worker._read(worker.SCOPE);t=scope['TRAIN_and_INITIAL_refs'];p=scope['parent_scientific'];inputs={'scope_authorization':worker.SCOPE,**{k:t[k]for k in('task_contract','target_certificate','fit_statistics','recipe_reference','initial_result','initial_terminal')},**scope['feature_inputs'],
            'parent_scientific_plan':p['plan'],'parent_scientific_terminal':p['terminal'],'parent_scientific_review':p['integrated_review'],'checkpoint_receipt':p['checkpoint_receipt'],
            'raw_plan':scope['raw_source']['configuration'],'raw_result':scope['raw_source']['report'],'raw_tape':scope['raw_source']['archive_ref_copied_without_open_or_hash'],
            'target_extraction_compatibility':{'path':str(worker.EVIDENCE/'M5_FIRST_HIT_DEV_PREFIX_LEDGER_MECHANICAL_EXTRACTION_PROOF_20261207_001.json'),'sha256':'a0a1c818661817d2fedd8b8e34cd7e7edd53d323cd39df602baa979f9f6e70c7'}}
        original_read=worker._read;pending=original_read(inputs['target_extraction_compatibility']);compat=copy.deepcopy(pending);focused=tr(worker.EVIDENCE/'SYNTHETIC_IN_MEMORY_FOCUSED_RECEIPT.json')
        compat.update(status='PASS_MECHANICAL_EXTRACTION_AND_FOCUSED_TRAIN_PARITY',tests_executed=True,focused_parity_methods_passed=5,focused_test_receipt=focused)
        inputs['target_extraction_compatibility']=tr(worker.EVIDENCE/'SYNTHETIC_IN_MEMORY_QUALIFIED_COMPATIBILITY.json')
        owners=copy.deepcopy(p['original_source_owners'])
        for key in('current_target_owner','current_test_owner'):owners[str(Path(compat[key]['path']).relative_to(worker.REPO))]=compat[key]['sha256']
        owners[worker.SELF]=hashlib.sha256(Path(worker.__file__).read_bytes()).hexdigest();bookends={compat[k]['path']:compat[k]['sha256']for k in('current_target_owner','current_test_owner')}
        receipt={'exit_code':0,'source_unchanged':True,'source_before':bookends,'source_after':bookends}
        def read(ref):
            if ref==inputs['target_extraction_compatibility']:return compat
            if ref==focused:return receipt
            return original_read(ref)
        backups={**scope['existing_parent_physical_backups'],'own_SCI_FINAL':p['FINAL'],'original_raw_FINAL':worker.RAW_PARENT};plan=worker.build_plan(role='data',inputs=inputs,source_owners=owners,source_qualification=tr(worker.EVIDENCE/'SYNTHETIC_IN_MEMORY_Q.json'),existing_input_physical_backup=backups,source_commit=scope['source_commit_at_preparation'])
        with patch.object(worker,'_read',side_effect=read):
            docs=worker._documents(plan);self.assertEqual(docs['task_contract']['rows'],354550);self.assertEqual(plan['metadata']['rows'],6024);self.assertEqual(plan['physical_io']['total_payload_opens'],13)
            bad=copy.deepcopy(docs);bad['target_extraction_compatibility']['all_other_definitions_byte_identical']=False
            with self.assertRaisesRegex(RuntimeError,'MECHANICAL_TARGET_COMPATIBILITY'):worker._compatibility(plan,bad)
        bad=copy.deepcopy(docs);bad['target_extraction_compatibility']=pending
        with patch.object(worker,'_read',side_effect=AssertionError('PENDING_MUST_REJECT_BEFORE_RECEIPT_OR_PAYLOAD')):
            with self.assertRaisesRegex(RuntimeError,'FOCUSED_TRAIN_PARITY_REQUIRED'):worker._compatibility(plan,bad)

    def test_single_final_main_guard_and_no_old_F1_2023_cursor_assumptions(self):
        text=Path(worker.__file__).read_text();tree=ast.parse(text);calls=[n for n in ast.walk(tree)if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id=='main']
        self.assertEqual(len(calls),1);self.assertEqual(tree.body[-1].body[0].value.func.id,'main');self.assertNotIn('1472',text);self.assertNotIn('EVAL2023',text)



def first_side_gate_fixture():
    plan={'name':contract.FIRST_SIDE_NAME,'schema_version':contract.FIRST_SIDE_SCHEMA,'model_function':contract.FIRST_SIDE_MODEL,
        'role':'frozen','stage':contract.FIRST_SIDE_NAME.lower(),'source_qualification':tr('/synthetic/Q.json'),
        'operator':tr('/synthetic/worker.py'),'source_commit':'a'*40,'source_owners':{'synthetic':'1'*64},'inputs':{}}
    binding=tr('/synthetic/PLAN.json');gate={'status':'PREPARED_NOT_ADMITTED','plan':binding,'source_qualification':plan['source_qualification'],
        'execution_authorized':False,'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':0}
    gate.update({k:False for k in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized','TEST_authorized','relaunch_authorized')})
    node={'scope_authorization':contract.FIRST_SIDE_SCOPE,'source_preparation_authorized':True,'source_qualification':plan['source_qualification'],'jobs':{'frozen':{'role':'frozen','stage':plan['stage'],'plan':binding}}}
    policy={k:False for k in worker.FLAGS};policy[plan['stage']]=gate;policy['current_work']={'direction_low_adverse_work':{'next_first_side_candidate':{'development_control':node}}}
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','operator':plan['operator'],'source_commit':plan['source_commit'],'scope_authorization':contract.FIRST_SIDE_SCOPE,
        'source_owner_scopes':{contract.FIRST_SIDE_SCHEMA:plan['source_owners']},'private_numerical_kernel':contract.FIRST_SIDE_KERNEL}
    return plan,binding,policy,q


def first_side_axis_fixture():
    inputs={k:tr('/synthetic/'+k+('.npz'if k in('eval_arrays','feature_archive')else'.json'))for k in('eval_arrays','eval_certificate','eval_contract','feature_snapshot','feature_archive','normalization','input_binding')}
    plan={'inputs':inputs};headers={k:{'shape':[6024],'dtype':'<i8','sha256':v*64}for k,v in(('issue_ns','a'),('source_rows','b'))}
    opref=tr(worker.EVIDENCE/'M5_FIRST_HIT_FIRST_SIDE_AUDIT_20261207_001_PLAN.json')
    op={'name':'M5_FIRST_HIT_FIRST_SIDE_AUDIT_20261207_001','inputs':{'dev_targets':inputs['eval_arrays'],'dev_certificate':inputs['eval_certificate'],'dev_evaluation_contract':inputs['eval_contract'],
        **{k:tr('/synthetic/'+k+('.npz'if k=='dev_prediction'else'.json'))for k in('dev_plan','dev_result','dev_terminal','dev_prediction')}}}
    old={'plan':opref,'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,'training_performed':False,'test_data_used':False,'NN_forwards':0,'fits':0,'model_imports':0}
    prior={'name':contract.NAMES['frozen'],'schema_version':contract.SCHEMA,'model_function':contract.MODEL_FUNCTION,'inputs':{k:inputs[k]for k in('feature_snapshot','feature_archive','normalization','input_binding')}}
    report={'complete':True,'role':'frozen','plan':op['inputs']['dev_plan'],'claim':tr('/synthetic/claim.json'),'prediction':{'arrays':op['inputs']['dev_prediction'],'array_headers':headers}}
    terminal={'status':'COMPLETE','exit_code':0,'plan':report['plan'],'result':op['inputs']['dev_result'],'claim':report['claim']}
    docs={'old_first_side_result':old,'eval_certificate':{'array_headers':copy.deepcopy(headers)},'eval_contract':{k+'_sha256':v['sha256']for k,v in headers.items()}}
    values={opref['path']:op,op['inputs']['dev_plan']['path']:prior,op['inputs']['dev_result']['path']:report,op['inputs']['dev_terminal']['path']:terminal}
    return plan,docs,values,report


def first_side_SCI_fixture():
    owners={'synthetic.py':'a'*64};scope={'scientific_plan':contract.FIRST_SIDE_SCI_PLAN,'scientific_result':contract.FIRST_SIDE_SCI_RESULT,
        'frozen_checkpoint':contract.FIRST_SIDE_CHECKPOINT,'immutable_owners':{},'owners_before':{'synthetic.py':{'sha256':'a'*64}}}
    plan={'inputs':{'parent_scientific_plan':contract.FIRST_SIDE_SCI_PLAN,'parent_scientific_result':contract.FIRST_SIDE_SCI_RESULT,'checkpoint':contract.FIRST_SIDE_CHECKPOINT}}
    limits={'optimizer_updates':3694,'logical_batches_consumed':3694,'NN_forwards':7388,'checkpoint_writes':15}
    prior={'role':'scientific','name':'M5_FIRST_SIDE_CONDITIONAL_SCI_20261207_001','model_function':contract.FIRST_SIDE_MODEL,'source_owners':owners,'limits':limits}
    result={'role':'scientific','complete':True,'training_performed':True,'old_weights_loaded':False,'test_data_used':False,'counts':limits,
        'plan':contract.FIRST_SIDE_SCI_PLAN,'claim':tr('/synthetic/claim.json'),'factory':{'outside':{'synthetic':True}},'checkpoints':{}}
    for k in('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged','one_epoch_completed'):result[k]=True
    values={}
    for name in contract.old_execution.training_checkpoint_names('scientific'):
        cp=contract.FIRST_SIDE_CHECKPOINT.copy()if name=='FINAL003694'else tr(Path(contract.FIRST_SIDE_CHECKPOINT['path']).parent/(name+'.pt'));rr=tr(Path(cp['path']).with_name(name+'_RECEIPT.json'))
        doc={'checkpoint':cp,'plan':contract.FIRST_SIDE_SCI_PLAN,'cursor':int(name[-6:]),'cursor_semantics':'complete_consecutive_TRAIN_prefix','selected_canonical_batches':[],
            'outside':result['factory']['outside'],'proof':{k:'a'*64 for k in worker.FULL10}}
        result['checkpoints'][name]={'checkpoint':cp,'receipt':rr,'receipt_document':doc};values[rr['path']]=doc
    final=result['checkpoints']['FINAL003694'];plan['inputs']['checkpoint_receipt']=final['receipt']
    terminal={'status':'COMPLETE','exit_code':0,'source_unchanged':True,'test_data_used':False,'plan':contract.FIRST_SIDE_SCI_PLAN,'result':contract.FIRST_SIDE_SCI_RESULT,'claim':result['claim']}
    docs={'parent_scientific_plan':prior,'parent_scientific_result':result,'parent_scientific_terminal':terminal,'checkpoint_receipt':final['receipt_document']}
    return plan,docs,scope,values


class FirstSideJuneWorkerTests(unittest.TestCase):
    def test_first_side_public_run_dispatch_has_no_legacy_alias(self):
        path=contract.EVIDENCE/(contract.FIRST_SIDE_NAME+'_PLAN.json')
        with patch.object(worker,'_first_side_run',return_value={'new':True})as new,patch.object(worker,'inspect',side_effect=AssertionError('NO_OLD_BRANCH')):
            self.assertEqual(worker.run(path,'a'*64,preflight=True),{'new':True});new.assert_called_once_with(path,'a'*64,preflight=True)
    def test_first_side_preflight_never_claims_loads_kernel_or_creates_output(self):
        bound={'plan_value':{'role':'frozen'},'plan':tr('/synthetic/PLAN.json')}
        with patch.object(worker,'_DIRECTION_FIREWALL',{'denied_attempts':0}),patch.object(worker,'_first_side_inspect',return_value=bound),patch.object(contract,'first_side_require_execution',return_value={}),patch.object(worker,'publish',side_effect=AssertionError('NO_PUBLICATION')),patch.object(worker,'_first_side_kernel',side_effect=AssertionError('NO_KERNEL')),patch.object(Path,'mkdir',side_effect=AssertionError('NO_ROOT')):
            self.assertEqual(worker.run(contract.EVIDENCE/(contract.FIRST_SIDE_NAME+'_PLAN.json'),'a'*64,preflight=True)['status'],'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL')
    def test_first_side_new_node_closed_flags_and_strict_one_use(self):
        plan,binding,p,q=first_side_gate_fixture()
        with patch.object(worker,'_read',return_value=q):worker._first_side_validate_gate(p,plan,binding,admitted=False)
        for key in worker.FLAGS:
            broken=copy.deepcopy(p);broken[key]=True
            with self.subTest(flag=key),patch.object(worker,'_read',return_value=q),self.assertRaisesRegex(RuntimeError,'ALL_GLOBAL_FLAGS'):worker._first_side_validate_gate(broken,plan,binding,admitted=False)
        for key,value in(('max_invocations',True),('remaining_invocations',1),('training_authorized',True),('scientific_fit_authorized',True)):
            broken=copy.deepcopy(p);broken[plan['stage']][key]=value
            with self.subTest(gate=key),patch.object(worker,'_read',return_value=q),self.assertRaisesRegex(RuntimeError,'ZERO_UPDATE_ONE_USE'):worker._first_side_validate_gate(broken,plan,binding,admitted=False)
    def test_first_side_q_requires_pinned_private_kernel(self):
        plan,binding,p,q=first_side_gate_fixture();q['private_numerical_kernel']={**contract.FIRST_SIDE_KERNEL,'sha256':'0'*64}
        with patch.object(worker,'_read',return_value=q),self.assertRaisesRegex(RuntimeError,'FIRST_SIDE_SOURCE_Q'):worker._first_side_validate_gate(p,plan,binding,admitted=False)
    def test_first_side_payload_guard_denies_old_predictions_and_preclaim_PT(self):
        plan={'role':'frozen','output_root':'/synthetic/new','inputs':{'feature_archive':tr('/synthetic/feature.npz'),'eval_arrays':tr('/synthetic/ledger.npz'),'checkpoint':tr('/synthetic/FINAL003694.pt')},'output_names':['DEV_JUNE.npz']};hooks=[]
        with patch.object(worker.sys,'addaudithook',side_effect=hooks.append):guard=worker.payload_guard(plan)
        audit=hooks[0]
        with self.assertRaises(PermissionError):audit('open',('/synthetic/FINAL003694.pt','rb',0))
        guard['enabled']=True;audit('open',('/synthetic/FINAL003694.pt','rb',0))
        with self.assertRaises(PermissionError):audit('open',('/synthetic/old_prediction.npz','rb',0))
        with self.assertRaises(PermissionError):audit('open',('/synthetic/ledger.npz','wb',os.O_WRONLY))
    def test_first_side_kernel_SHA_rejected_before_import(self):
        with patch.object(worker,'ref',return_value={**contract.FIRST_SIDE_KERNEL,'sha256':'0'*64}),patch('importlib.util.spec_from_file_location',side_effect=AssertionError('NO_IMPORT')),self.assertRaisesRegex(RuntimeError,'PINNED_PRIVATE_KERNEL'):worker._first_side_kernel()
    def test_first_side_old_comparison_requires_both_exact_axis_SHAs(self):
        plan,docs,values,report=first_side_axis_fixture()
        with patch.object(worker,'_read',side_effect=lambda r:values[r['path']]):self.assertEqual(len(worker._first_side_comparison_axes(plan,docs)),4)
        for key in('issue_ns','source_rows'):
            p,d,v,r=first_side_axis_fixture();r['prediction']['array_headers'][key]['sha256']='c'*64
            with self.subTest(axis=key),patch.object(worker,'_read',side_effect=lambda ref:v[ref['path']]),self.assertRaisesRegex(RuntimeError,'OLD_CURRENT_JUNE_AXIS'):worker._first_side_comparison_axes(p,d)
    def test_first_side_SCI_authenticates_all15_JSON_receipts_before_kernel(self):
        plan,docs,scope,values=first_side_SCI_fixture();seen=[]
        def read(r):seen.append(r['path']);return values[r['path']]
        with patch.object(worker,'_read',side_effect=read):self.assertEqual(len(worker._first_side_scientific_chain(plan,docs,scope)),15)
        self.assertEqual(len(seen),15);self.assertTrue(all(Path(p).suffix=='.json'for p in seen))
    def test_first_side_wrong_SCI_final_receipt_or_PT_is_rejected(self):
        for fault in('checkpoint','checkpoint_receipt'):
            plan,docs,scope,values=first_side_SCI_fixture()
            plan['inputs'][fault]={**plan['inputs'][fault],'sha256':'0'*64}
            with self.subTest(fault=fault),patch.object(worker,'_read',side_effect=lambda r:values[r['path']]),self.assertRaisesRegex(RuntimeError,'OWN_SCI_PARENT|EXACT_FINAL_RECEIPT_AND_PT'):worker._first_side_scientific_chain(plan,docs,scope)



def permuted_first_side_SCI_fixture():
    import random
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    plan,docs,scope,values=first_side_SCI_fixture();b=contract.first_side_binding(contract.PERMUTED_FIRST_SIDE_NAME)
    plan.update(name=b['name'],inputs={**plan['inputs'],'parent_scientific_plan':b['scientific_plan'],'parent_scientific_result':b['scientific_result'],'checkpoint':b['checkpoint'],'initial_result':tr('/synthetic/INITIAL_RESULT.json')})
    interior=list(range(1,3693));random.Random(20260911).shuffle(interior);order=[0]+interior+[3693]
    identity={'schema_version':contract.old_execution.BATCH_ORDER_SCHEMA,'name':contract.old_execution.BATCH_ORDER_NAME,'algorithm':'python_random_Random_shuffle_interior_v1','seed':20260911,'rows':354550,'batch_rows':96,'batches':3694,'tail_rows':22,'fixed_first_batch':0,'fixed_last_batch':3693,'canonical_batch_order':order,'canonical_batch_order_sha256':contract.old_execution.BATCH_ORDER_VECTOR_SHA}
    identity['contract_sha256']=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    prior=docs['parent_scientific_plan'];prior.update(name=contract.old_execution.BATCH_ORDER_NAME,schema_version=contract.old_execution.FIRST_SIDE_SCHEMAS['training'],recipe=copy.deepcopy(contract.old_execution.RECIPE),inputs={'scope_authorization':contract.old_execution.BATCH_ORDER_SCOPE},training_order_identity=identity,metadata={'model_contract':{'contract_sha256':contract.FIRST_SIDE_MODEL_SHA}})
    scope.update(scientific_plan=b['scientific_plan'],scientific_result=b['scientific_result'],scientific_final_checkpoint=b['checkpoint'],scientific_source_owners=copy.deepcopy(prior['source_owners']),parent_batch_order_scope=contract.old_execution.BATCH_ORDER_SCOPE,training_order_identity=identity)
    result=docs['parent_scientific_result'];result['plan']=b['scientific_plan'];result['steps']=[{'logical_index':i,'canonical_batch':k,'rows':22 if k==3693 else 96,'optimizer_update_applied':True}for i,k in enumerate(order)]
    schedule={'batch_rows':96,'batches_per_pass':3694,'tail_rows':22,'logical_batches':3694,'update_flags':[True]*3694,'passes':1,'qualification_batch_order':[],'scope':contract.old_execution.BATCH_ORDER_VISIT_SCOPE,'training_order_identity':identity,'canonical_batch_order':order}
    result['trajectory']={'source_owners':prior['source_owners'],'recipe':prior['recipe'],'model_function':contract.FIRST_SIDE_MODEL,'model_contract':prior['metadata']['model_contract'],'schedule':schedule,'optimizer_parameter_names':[]}
    result['checkpoints']={};values={}
    for name in contract.old_execution.training_checkpoint_names('scientific'):
        cp=b['checkpoint'].copy()if name=='FINAL003694'else tr(Path(b['checkpoint']['path']).parent/(name+'.pt'));rr=tr(Path(cp['path']).with_name(name+'_RECEIPT.json'));cursor=int(name[-6:])
        metadata={'trajectory':result['trajectory'],'position':train.position(schedule,cursor),'steps':result['steps'][:cursor],'scores':{'INITIAL':plan['inputs']['initial_result']},'scheduler_state':None,'training':True,'optimizer_parameter_names':[]};proof={k:core.state_sha(v)for k,v in metadata.items()};proof.update({k:'a'*64 for k in worker.FULL10-set(proof)})
        value={'checkpoint':cp,'plan':b['scientific_plan'],'cursor':cursor,'cursor_semantics':contract.old_execution.BATCH_ORDER_CURSOR,'selected_canonical_batches':[],'consumed_canonical_batches':order[:cursor],'outside':result['factory']['outside'],'proof':proof}
        result['checkpoints'][name]={'checkpoint':cp,'receipt':rr,'receipt_document':value};values[rr['path']]=value
    final=result['checkpoints']['FINAL003694'];plan['inputs']['checkpoint_receipt']=final['receipt'];docs['checkpoint_receipt']=final['receipt_document'];docs['parent_scientific_terminal'].update(plan=b['scientific_plan'],result=b['scientific_result'])
    return plan,docs,scope,values

class PermutedFirstSideJuneWorkerTests(unittest.TestCase):
    def test_004_dispatch_and_preflight_have_no_kernel_claim_or_output(self):
        path=contract.EVIDENCE/(contract.PERMUTED_FIRST_SIDE_NAME+'_PLAN.json')
        with patch.object(worker,'_first_side_run',return_value={'new':True})as run:
            self.assertEqual(worker.run(path,'a'*64,preflight=True),{'new':True});run.assert_called_once_with(path,'a'*64,preflight=True)
        bound={'plan_value':{'name':contract.PERMUTED_FIRST_SIDE_NAME,'role':'frozen'},'plan':tr('/synthetic/PLAN.json')}
        with patch.object(worker,'_DIRECTION_FIREWALL',{'denied_attempts':0}),patch.object(worker,'_first_side_inspect',return_value=bound),patch.object(contract,'first_side_require_execution',return_value={}),patch.object(worker,'publish',side_effect=AssertionError('NO_PUBLICATION')),patch.object(worker,'_first_side_kernel',side_effect=AssertionError('NO_KERNEL')),patch.object(Path,'mkdir',side_effect=AssertionError('NO_OUTPUT')):
            self.assertEqual(worker._first_side_run(path,'a'*64,preflight=True)['status'],'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL')
    def test_004_gate_has_one_batch_candidate_owner_and_all6_closed(self):
        plan,binding,p,q=first_side_gate_fixture();b=contract.first_side_binding(contract.PERMUTED_FIRST_SIDE_NAME);old=copy.deepcopy(p['current_work']['direction_low_adverse_work']['next_first_side_candidate']['development_control']);old_stage=plan['stage']
        plan.update(name=b['name'],stage=b['name'].lower());p[plan['stage']]=p.pop(old_stage);node=copy.deepcopy(old);node['scope_authorization']=b['scope'];node['jobs']['frozen']['stage']=plan['stage'];parent=p['current_work']['direction_low_adverse_work']['next_first_side_candidate'];parent['development_control']=old;parent['batch_order_candidate']={'development_control':node};q.update(scope_authorization=b['scope'],private_numerical_kernel=b['kernel'])
        with patch.object(worker,'_read',return_value=q):worker._first_side_validate_gate(p,plan,binding,admitted=False)
        self.assertEqual(parent['development_control'],old)
        for key in worker.FLAGS:
            bad=copy.deepcopy(p);bad[key]=True
            with self.subTest(flag=key),patch.object(worker,'_read',return_value=q),self.assertRaises(RuntimeError):worker._first_side_validate_gate(bad,plan,binding,admitted=False)
        q['private_numerical_kernel']=contract.FIRST_SIDE_KERNEL
        with patch.object(worker,'_read',return_value=q),self.assertRaises(RuntimeError):worker._first_side_validate_gate(p,plan,binding,admitted=False)
    def test_004_authenticates_full15_declared_prefix_and_metadata_full10(self):
        plan,docs,scope,values=permuted_first_side_SCI_fixture();seen=[]
        with patch.object(worker,'_read',side_effect=lambda r:(seen.append(r['path']),values[r['path']])[1]):refs=worker._first_side_scientific_chain(plan,docs,scope)
        self.assertEqual(len(refs),15);self.assertEqual(len(seen),15);self.assertTrue(all(Path(v).suffix=='.json'for v in seen));self.assertEqual(docs['parent_scientific_result']['trajectory']['source_owners'],scope['scientific_source_owners'])
    def test_004_rejects_wrong_prefix_position_steps_or_producer_map(self):
        for fault in('prefix','position_proof','step_proof','step_visit','producer_map','chronological_receipt','checkpoint','checkpoint_receipt'):
            plan,docs,scope,values=permuted_first_side_SCI_fixture();slot=docs['parent_scientific_result']['checkpoints']['CURSOR000256'];value=slot['receipt_document']
            if fault=='prefix':value['consumed_canonical_batches'][1],value['consumed_canonical_batches'][2]=value['consumed_canonical_batches'][2],value['consumed_canonical_batches'][1]
            elif fault=='position_proof':value['proof']['position']='0'*64
            elif fault=='step_proof':value['proof']['steps']='0'*64
            elif fault=='step_visit':docs['parent_scientific_result']['steps'][1]['canonical_batch']=0
            elif fault=='producer_map':docs['parent_scientific_result']['trajectory']['source_owners']={'synthetic.py':'f'*64}
            elif fault=='chronological_receipt':value['cursor_semantics']='complete_consecutive_TRAIN_prefix'
            else:plan['inputs'][fault]={**plan['inputs'][fault],'sha256':'0'*64}
            with self.subTest(fault=fault),patch.object(worker,'_read',side_effect=lambda r:values[r['path']]),self.assertRaises(RuntimeError):worker._first_side_scientific_chain(plan,docs,scope)
    def test_004_scope_rejects_protected_owner_change_or_producer_relabelling(self):
        b=contract.first_side_binding(contract.PERMUTED_FIRST_SIDE_NAME);keys=['eval_'+str(i)+'.py'for i in range(4)];original={k:'a'*64 for k in keys+['protected_'+str(i)+'.py'for i in range(292)]};current={k:('b'*64 if k in keys else v)for k,v in original.items()}
        scope={'schema_version':'gx1_first_side_batch_order_dev_june_source_scope_v1','name':b['name'],'source_preparation_authorized':True,'synthetic_CPU_tests_authorized':True,**{k:False for k in('training_authorized','TEST_authorized','actual_payload_reads_authorized','NN_genuine_forwards_authorized')},'new_private_kernel_path':b['kernel']['path'],'scientific_source_owners':original,'owners_before':{k:{'sha256':'a'*64}for k in keys},'immutable_owners':{k:{'sha256':'a'*64}for k in original if k not in keys}}
        for fault in('protected','relabel'):
            p={'name':b['name'],'source_owners':copy.deepcopy(current)};s=copy.deepcopy(scope)
            if fault=='protected':p['source_owners']['protected_0.py']='c'*64
            else:s['scientific_source_owners']=copy.deepcopy(current)
            with self.subTest(fault=fault),self.assertRaisesRegex(RuntimeError,'ONLY_FOUR_EVAL_OWNER_DELTAS'):worker._permuted_first_side_scope(p,{'scope_authorization':s})
    def test_kernel002_preserves585_score_inference_and_model_copy_tail(self):
        original=Path(contract.FIRST_SIDE_KERNEL['path']).read_text();updated=Path(contract.PERMUTED_FIRST_SIDE_KERNEL['path']).read_text();self.assertEqual(hashlib.sha256(original.encode()).hexdigest(),contract.FIRST_SIDE_KERNEL['sha256']);self.assertEqual(hashlib.sha256(updated.encode()).hexdigest(),contract.PERMUTED_FIRST_SIDE_KERNEL['sha256'])
        def functions(text):return {n.name:ast.get_source_segment(text,n)for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
        old,new=functions(original),functions(updated);self.assertEqual(set(old),set(new))
        for key in old:
            if key!='restore_model_only':self.assertEqual(old[key],new[key],key)
        marker='    expected_state=model.state_dict();';self.assertEqual(old['restore_model_only'].split(marker)[1],new['restore_model_only'].split(marker)[1])

if __name__=='__main__':unittest.main()
